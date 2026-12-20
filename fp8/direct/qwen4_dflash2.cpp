// SPDX-License-Identifier: Apache-2.0
// Standalone Bare-Metal Direct-SCAL Qwen4-35B-A3B-Dflash2 5-Layer Speculative Drafter Implementation.
#include "qwen4_dflash2.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <stdlib.h>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace qwen4_direct {

using namespace ep4_direct;

namespace {

inline uint32_t f32_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    return u;
}

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

inline uint32_t act(uint32_t work, uint32_t tpcs = 24u) {
    return std::min(work, tpcs);
}

inline double now_us() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::micro>(clk::now().time_since_epoch()).count();
}

// Decode-V4 batched DFlash2 kernel handles + 4-way LRU slot-set cache state (no .hpp edit needed!)
struct DfV4State {
    uint64_t isa_qk_batch = 0;
    uint64_t isa_oq_batch = 0;
    uint64_t isa_tk_batch = 0;
    bool ready = false;
    uint32_t mask = 7u;
    std::unordered_map<uint64_t, uint64_t> ctx_lru;
    std::unordered_map<uint64_t, uint64_t> draft_lru;
    uint64_t lru_clock = 0;
};

std::mutex g_df_v4_mu;
std::unordered_map<const Qwen4DFlash2Engine*, DfV4State> g_df_v4_states;

inline DfV4State& df_v4_state(const Qwen4DFlash2Engine* self) {
    std::lock_guard<std::mutex> lk(g_df_v4_mu);
    return g_df_v4_states[self];
}

inline DirectTpcTensor t1(uint64_t a, DType dt, uint32_t d0) {
    DirectTpcTensor t{};
    t.addr = a; t.dtype = dt; t.dims = 1; t.sizes[0] = d0;
    return t;
}
inline DirectTpcTensor t2(uint64_t a, DType dt, uint32_t d0, uint32_t d1) {
    DirectTpcTensor t{};
    t.addr = a; t.dtype = dt; t.dims = 2; t.sizes[0] = d0; t.sizes[1] = d1;
    return t;
}
inline DirectTpcTensor t3(uint64_t a, DType dt, uint32_t d0, uint32_t d1, uint32_t d2) {
    DirectTpcTensor t{};
    t.addr = a; t.dtype = dt; t.dims = 3; t.sizes[0] = d0; t.sizes[1] = d1; t.sizes[2] = d2;
    return t;
}
inline DirectTpcTensor t4(uint64_t a, DType dt, uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3) {
    DirectTpcTensor t{};
    t.addr = a; t.dtype = dt; t.dims = 4;
    t.sizes[0] = d0; t.sizes[1] = d1; t.sizes[2] = d2; t.sizes[3] = d3;
    return t;
}
inline DirectTpcTensor t5(uint64_t a, DType dt, uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3, uint32_t d4) {
    DirectTpcTensor t{};
    t.addr = a; t.dtype = dt; t.dims = 5;
    t.sizes[0] = d0; t.sizes[1] = d1; t.sizes[2] = d2; t.sizes[3] = d3; t.sizes[4] = d4;
    return t;
}

// DFlash2 V8 Zero-DMA Coherent PCIe Host IO Arena offsets (128 KiB, 256-byte aligned)
constexpr uint64_t kPcieIoBytes    = 128ull * 1024ull;
constexpr uint64_t kOffC1BlockIds  = 0x00000ull;  // I32[8]         (256 B)
constexpr uint64_t kOffC1DraftMeta = 0x00100ull;  // I32[4]         (256 B)
constexpr uint64_t kOffC1CtxPos    = 0x00200ull;  // I32[512]       (2048 B)
constexpr uint64_t kOffC1CandVals  = 0x00A00ull;  // F32[16, 7]     (512 B)
constexpr uint64_t kOffC1CandIds   = 0x00C00ull;  // I32[16, 7]     (512 B)
constexpr uint64_t kOffC1SelH      = 0x00E00ull;  // BF16[256, 7]   (3584 B)
constexpr uint64_t kOffBBlockIds   = 0x02000ull;  // I32[128]       (512 B)
constexpr uint64_t kOffBLaneMeta   = 0x02200ull;  // I32[64, 16]    (4096 B)
constexpr uint64_t kOffBCtxPos     = 0x03200ull;  // I32[128]       (512 B)
constexpr uint64_t kOffBCtxSlots   = 0x03400ull;  // I32[16]        (256 B)
constexpr uint64_t kOffBCandVals   = 0x04000ull;  // F32[16, 128]   (8192 B)
constexpr uint64_t kOffBCandIds    = 0x06000ull;  // I32[16, 128]   (8192 B)
constexpr uint64_t kOffBSelH       = 0x08000ull;  // BF16[256, 128] (65536 B)

inline uint32_t pick_body_mme_R(uint32_t R_need, const std::unordered_map<uint32_t, MmeTemplate>& m) {
    static constexpr std::array<uint32_t, 9> kBodyRs = {8u, 12u, 16u, 24u, 32u, 48u, 64u, 96u, 128u};
    for (uint32_t r : kBodyRs) {
        if (r >= R_need && m.find(r) != m.end()) return r;
    }
    throw std::runtime_error("Qwen4DFlash2Engine: no body MME template for R=" + std::to_string(R_need));
}

inline uint32_t pick_head_mme_R(uint32_t R_need, const std::unordered_map<uint32_t, MmeTemplate>& m) {
    static constexpr std::array<uint32_t, 10> kHeadRs = {6u, 12u, 16u, 24u, 32u, 48u, 56u, 64u, 112u, 128u};
    for (uint32_t r : kHeadRs) {
        if (r >= R_need && m.find(r) != m.end()) return r;
    }
    throw std::runtime_error("Qwen4DFlash2Engine: no head MME template for R=" + std::to_string(R_need));
}

inline uint32_t pick_bgemm_G(uint32_t G_need, uint32_t Q) {
    static constexpr std::array<uint32_t, 11> kGsQ32 = {2u, 4u, 6u, 8u, 10u, 12u, 14u, 16u, 20u, 24u, 32u};
    static constexpr std::array<uint32_t, 9>  kGsQ64 = {4u, 6u, 8u, 10u, 12u, 14u, 16u, 24u, 32u};
    if (Q == 32u) {
        for (uint32_t g : kGsQ32) if (g >= G_need) return g;
    } else {
        for (uint32_t g : kGsQ64) if (g >= G_need) return g;
    }
    return 32u;
}

inline int df_v8_commit_mode() {
    static const int mode = []() {
        const char* ev = std::getenv("QWEN4_DF_V8_COMMIT_MODE");
        return (ev && ev[0]) ? std::atoi(ev) : 0;  // default 0: emit_fn runs on TPC from t=0 hiding 100% of LM_0..3 MME!
    }();
    return mode;
}

void build_neox_rope_tables(uint32_t max_seq, double theta, std::vector<float>& cos_out, std::vector<float>& sin_out) {
    constexpr uint32_t kHalf = DFlash2Dims::kHeadDim / 2;  // 64
    cos_out.resize(size_t(max_seq) * kHalf);
    sin_out.resize(size_t(max_seq) * kHalf);
    std::array<double, kHalf> inv{};
    for (uint32_t p = 0; p < kHalf; ++p) {
        inv[p] = 1.0 / std::pow(theta, double(2 * p) / double(DFlash2Dims::kHeadDim));
    }
    for (uint32_t pos = 0; pos < max_seq; ++pos) {
        for (uint32_t p = 0; p < kHalf; ++p) {
            const double ang = double(pos) * inv[p];
            cos_out[size_t(pos) * kHalf + p] = float(std::cos(ang));
            sin_out[size_t(pos) * kHalf + p] = float(std::sin(ang));
        }
    }
}

struct SramBumpLocal {
    uint64_t base = 0;
    uint64_t cur  = 0;
    uint64_t peak = 0;
    static constexpr uint64_t kCap = 46ull * 1024ull * 1024ull;  // 46 MiB safe budget (< 48 MiB)

    explicit SramBumpLocal(uint64_t sram_base) : base(sram_base + 0x10000ull), cur(0), peak(0) {}
    uint64_t alloc(uint64_t bytes) {
        cur = (cur + 255ull) & ~255ull;
        const uint64_t sz = (std::max<uint64_t>(bytes, 256ull) + 255ull) & ~255ull;
        const uint64_t addr = base + cur;
        cur += sz;
        if (cur > peak) peak = cur;
        if (peak > kCap) throw std::runtime_error("Qwen4DFlash2Engine: SRAM scratch overflow");
        return addr;
    }
};

}  // namespace

uint64_t Qwen4DFlash2Engine::hbm_alloc(uint64_t bytes, uint64_t align) {
    hbm_cur_ = (hbm_cur_ + align - 1ull) & ~(align - 1ull);
    const uint64_t padded = (std::max<uint64_t>(bytes, 256ull) + align - 1ull) & ~(align - 1ull);
    if (hbm_cur_ + padded > hbm_arena_.size()) {
        throw std::runtime_error("Qwen4DFlash2Engine: HBM arena OOM");
    }
    const uint64_t addr = hbm_arena_.addr() + hbm_cur_;
    hbm_cur_ += padded;
    return addr;
}

uint64_t Qwen4DFlash2Engine::upload_tensor(const Ep4wLoader& pack, const std::string& name) {
    const auto* e = pack.find_entry(name);
    if (!e) throw std::runtime_error("Qwen4DFlash2Engine: missing tensor '" + name + "'");
    const uint64_t addr = hbm_alloc(e->nbytes);
    rt_.upload_sync(pack.host_ptr(name), addr, e->nbytes);
    return addr;
}

DFlash2ProjAddr Qwen4DFlash2Engine::upload_proj(const Ep4wLoader& pack, const std::string& prefix) {
    DFlash2ProjAddr p{};
    if (cfg_.use_fp8_layers) {
        p.w     = upload_tensor(pack, prefix + ".w");
        p.s     = upload_tensor(pack, prefix + ".s");
        p.s_int = upload_tensor(pack, prefix + ".s_int");
    } else {
        p.bf16 = upload_tensor(pack, prefix + ".bf16");
    }
    return p;
}

Qwen4DFlash2Engine::Qwen4DFlash2Engine(DirectRuntime& rt, const Ep4wLoader& df_pack, const DFlash2Config& cfg)
    : rt_(rt), cfg_(cfg) {
    if (cfg_.external_embed_tokens_bf16 == 0) {
        throw std::invalid_argument("Qwen4DFlash2Engine: external_embed_tokens_bf16 must be non-null");
    }
    if (cfg_.use_fp8_lm_head) {
        if (cfg_.external_lm_head_f8_w == 0 || cfg_.external_lm_head_f8_s_int == 0) {
            throw std::invalid_argument("Qwen4DFlash2Engine: FP8 lm_head pointers must be non-null");
        }
    } else {
        if (cfg_.external_lm_head_bf16 == 0) {
            throw std::invalid_argument("Qwen4DFlash2Engine: BF16 lm_head pointer must be non-null");
        }
    }
    if (cfg_.split_kv_parts < 1u || cfg_.split_kv_parts > 8u) {
        throw std::invalid_argument("Qwen4DFlash2Engine: split_kv_parts must be in 1..8");
    }

    // 1. Load Host-RAM CandidateSelector codebooks (254 MiB in Host RAM -> ZERO HBM wasted!)
    {
        const auto* ep = df_pack.find_entry("df.sel.pred_cb.bf16");
        const auto* es = df_pack.find_entry("df.sel.succ_cb.bf16");
        if (!ep || !es) {
            throw std::runtime_error("Qwen4DFlash2Engine: missing df.sel.{pred,succ}_cb.bf16");
        }
        h_pred_cb_.resize(ep->nbytes / 2);
        h_succ_cb_.resize(es->nbytes / 2);
        df_pack.pread_entry(*ep, h_pred_cb_.data());
        df_pack.pread_entry(*es, h_succ_cb_.data());
    }

    // 2. Allocate intra-plan Gaudi2 SRAM scratch (< 17 MiB / 48 MiB)
    {
        SramBumpLocal b(rt_.sram_base());
        constexpr uint32_t H = DFlash2Dims::kHidden;
        constexpr uint32_t I = DFlash2Dims::kInter;
        constexpr uint32_t B = DFlash2Dims::kBlockSize;
        constexpr uint32_t Cmax = 512u;

        // Context update scratch (~12.5 MiB)
        s_ctx_f8_     = b.alloc(uint64_t(Cmax) * DFlash2Dims::kTapDim);
        s_ctx_sx_     = b.alloc(uint64_t(Cmax) * 4ull);
        s_fc_raw_     = b.alloc(uint64_t(Cmax) * H * 2ull);
        s_ctx_h_bf16_ = b.alloc(uint64_t(Cmax) * H * 2ull);
        s_ctx_h_f8_   = b.alloc(uint64_t(Cmax) * H);
        s_ctx_h_sx_   = b.alloc(uint64_t(Cmax) * 4ull);
        s_kv5_raw_    = b.alloc(uint64_t(Cmax) * 2560ull * 2ull);

        // Draft block + head scratch (~4.3 MiB)
        s_x_bf16_     = b.alloc(uint64_t(B) * H * 2ull);
        s_x_f8_       = b.alloc(uint64_t(B) * H);
        s_x_sx_       = b.alloc(uint64_t(B) * 4ull);
        s_coeffs_     = b.alloc(uint64_t(B) * DFlash2Dims::kConvProjDim * 2ull);
        s_conv_bf16_  = b.alloc(uint64_t(B) * H * 2ull);
        s_conv_f8_    = b.alloc(uint64_t(B) * H);
        s_conv_sx_    = b.alloc(uint64_t(B) * 4ull);
        s_qkv_raw_    = b.alloc(uint64_t(B) * DFlash2Dims::kQKVDim * 2ull);
        s_q_blk_      = b.alloc(uint64_t(B) * 16ull * 128ull * 2ull);
        s_k_blk_      = b.alloc(uint64_t(B) * 2ull * 128ull * 2ull);
        s_v_blk_      = b.alloc(uint64_t(B) * 2ull * 128ull * 2ull);
        s_part_o_     = b.alloc(16ull * cfg_.split_kv_parts * 8ull * 128ull * 4ull);
        s_part_m_     = b.alloc(16ull * cfg_.split_kv_parts * 8ull * 4ull);
        s_part_l_     = b.alloc(16ull * cfg_.split_kv_parts * 8ull * 4ull);
        // MME SWA-2048 zero-copy ring attention scratch (+1.63 MiB -> total ~18.5 MiB / 46 MiB SRAM)
        s_mme_sc_     = b.alloc(128ull * DFlash2Dims::kSwaWindow * 4ull);
        s_mme_pr_     = b.alloc(128ull * DFlash2Dims::kSwaWindow * 2ull);
        s_mme_octx_   = b.alloc(128ull * 128ull * 4ull);
        s_mme_oblk_   = b.alloc(128ull * 128ull * 4ull);
        s_mme_invl_   = b.alloc(128ull * 4ull);
        s_o_bf16_     = b.alloc(uint64_t(B) * H * 2ull);
        s_o_f8_       = b.alloc(uint64_t(B) * H);
        s_o_sx_       = b.alloc(uint64_t(B) * 4ull);
        s_o_raw_      = b.alloc(uint64_t(B) * H * 2ull);
        s_o_conv_     = b.alloc(uint64_t(B) * H * 2ull);
        s_gu_raw_     = b.alloc(uint64_t(B) * (2ull * I) * 2ull);
        s_mlp_bf16_   = b.alloc(uint64_t(B) * I * 2ull);
        s_mlp_f8_     = b.alloc(uint64_t(B) * I);
        s_mlp_sx_     = b.alloc(uint64_t(B) * 4ull);
        s_m_raw_      = b.alloc(uint64_t(B) * H * 2ull);
        s_m_conv_     = b.alloc(uint64_t(B) * H * 2ull);
        s_h_final_f8_ = b.alloc(uint64_t(B) * H);
        s_h_final_sx_ = b.alloc(uint64_t(B) * 4ull);
        d_h_res_      = b.alloc(uint64_t(B) * H * 2ull);  // P3: SRAM-resident residual stream (eliminates 10 HBM roundtrips!)
        d_h_final_    = b.alloc(uint64_t(B) * H * 2ull);  // P3: SRAM-resident final norm hidden (eliminates 2 HBM roundtrips!)
        s_logits_     = b.alloc(uint64_t(DFlash2Dims::kDraftSteps) * DFlash2Dims::kVocab * 2ull);
        s_part_vals_  = b.alloc(uint64_t(DFlash2Dims::kDraftSteps) * 24ull * 64ull * 4ull);
        s_part_ids_   = b.alloc(uint64_t(DFlash2Dims::kDraftSteps) * 24ull * 64ull * 4ull);

        // Batched Multi-Slot DFlash2 V8 SRAM scratch (`B <= 16, R <= 128`, strictly < 0x1FC0000 = 31.75 MiB!):
        //   - During Batched Draft Body, C=1 / ctx SRAM buffers (`[0x10000 .. ~19.1 MiB]`) are 100% dead!
        //     So batched Body scratch starts right at `sram_base + 0x10000` (~10.1 MiB for Rb=128).
        //   - SWA 3D-BGEMM scratch uses `[sb_swa_base_ .. kHeadSramOff)` (~19.4 MiB, 0 overlap with Body!).
        //   - Head-live buffers (`sb_h_final_*`, `sb_part_*` = 2.07 MiB) live at `[kHeadSramOff .. 31.70 MiB]`
        //     (strictly < 31.75 MiB guard < 31.85 MiB `mtp_pos_slots` & Decode V6 SRAM Pinning!).
        //   - During Head (`batch_head_plan`), `[0x10000 .. kHeadSramOff)` = 29.5625 MiB free for 4-Tile Full-SRAM
        //     LM-Head (4-bank zero-barrier for Rd <= 56; 2-bank ping-pong for Rd = 57..112)!
        if (cfg_.max_slots > 1u) {
            SramBumpLocal bb(rt_.sram_base());
            constexpr uint64_t Rb = uint64_t(kMaxBatchLanes) * uint64_t(B);  // 128 rows
            sb_h_res_      = bb.alloc(Rb * H * 2ull);
            sb_x_bf16_     = bb.alloc(Rb * H * 2ull);
            sb_coeffs_     = bb.alloc(Rb * DFlash2Dims::kConvProjDim * 2ull);
            sb_conv_bf16_  = bb.alloc(Rb * H * 2ull);
            sb_conv_f8_    = bb.alloc(Rb * H);
            sb_conv_sx_    = bb.alloc(uint64_t(kMaxBatchLanes) * 256ull);
            sb_qkv_raw_    = bb.alloc(Rb * DFlash2Dims::kQKVDim * 2ull);
            sb_q_blk_      = bb.alloc(Rb * 16ull * 128ull * 2ull);
            sb_k_blk_      = bb.alloc(Rb * 2ull * 128ull * 2ull);
            sb_v_blk_      = bb.alloc(Rb * 2ull * 128ull * 2ull);
            sb_o_bf16_     = bb.alloc(Rb * H * 2ull);
            sb_o_f8_       = bb.alloc(Rb * H);
            sb_o_sx_       = bb.alloc(uint64_t(kMaxBatchLanes) * 256ull);
            sb_o_raw_      = bb.alloc(Rb * H * 2ull);
            sb_gu_raw_     = bb.alloc(Rb * (2ull * I) * 2ull);
            sb_mlp_bf16_   = bb.alloc(Rb * I * 2ull);
            sb_mlp_f8_     = bb.alloc(Rb * I);
            sb_mlp_sx_     = bb.alloc(uint64_t(kMaxBatchLanes) * 256ull);
            sb_m_raw_      = bb.alloc(Rb * H * 2ull);

            constexpr uint64_t kHeadSramOff = 0x1DA0000ull;  // 29.625 MiB (leaves 2.125 MiB head-live < 31.75 MiB!)
            sb_swa_base_  = (bb.base + bb.cur + 255ull) & ~255ull;
            sb_swa_limit_ = rt_.sram_base() + kHeadSramOff;
            if (sb_swa_base_ > sb_swa_limit_) {
                throw std::runtime_error("Qwen4DFlash2Engine: batched body SRAM exceeds 29.625 MiB head-live base");
            }
            uint64_t hcur = rt_.sram_base() + kHeadSramOff;
            auto halloc = [&](uint64_t bytes) -> uint64_t {
                hcur = (hcur + 255ull) & ~255ull;
                const uint64_t sz = (std::max<uint64_t>(bytes, 256ull) + 255ull) & ~255ull;
                const uint64_t addr = hcur;
                hcur += sz;
                return addr;
            };
            sb_h_final_    = halloc(Rb * H * 2ull);
            sb_h_final_f8_ = halloc(Rb * H);
            sb_h_final_sx_ = halloc(uint64_t(kMaxBatchLanes) * 256ull);
            sb_part_vals_  = halloc(uint64_t(kMaxBatchLanes) * uint64_t(DFlash2Dims::kDraftSteps) * 24ull * 64ull * 4ull);
            sb_part_ids_   = halloc(uint64_t(kMaxBatchLanes) * uint64_t(DFlash2Dims::kDraftSteps) * 24ull * 64ull * 4ull);
            if (hcur - rt_.sram_base() > 0x1FC0000ull) {  // strictly below 31.75 MiB (< 31.85 MiB mtp_pos_slots!)
                throw std::runtime_error("Qwen4DFlash2Engine: head-live SRAM exceeds 31.75 MiB Decode V6 pin guard");
            }
            if (hcur - b.base > b.peak) b.peak = hcur - b.base;
        }
        sram_peak_ = b.peak;
    }

    // 3. Load TPC kernels (all < 32 KiB .text, LUT-free)
    isa_rmsnorm_conv_ = rt_.load_tpc_elf(cfg_.tpc_dir + "/qwen4_df_rmsnorm_conv.o");
    isa_qknorm_rope_  = rt_.load_tpc_elf(cfg_.tpc_dir + "/qwen4_df_qknorm_rope.o");
    isa_attn_direct_  = rt_.load_tpc_elf(cfg_.tpc_dir + "/qwen4_df_attn_direct.o");
    isa_attn_split_   = rt_.load_tpc_elf(cfg_.tpc_dir + "/qwen4_df_attn_split.o");
    isa_attn_merge_   = rt_.load_tpc_elf(cfg_.tpc_dir + "/qwen4_df_attn_merge.o");
    isa_swiglu_       = rt_.load_tpc_elf(cfg_.tpc_dir + "/qwen4_df_swiglu.o");
    isa_topk16_       = rt_.load_tpc_elf(cfg_.tpc_dir + "/qwen4_df_topk16.o");

    // 4. Load MME templates
    const std::string ldt = cfg_.use_fp8_layers ? "_f8" : "_bf16";
    for (uint32_t R : kCtxBuckets) {
        const std::string rs = "_R" + std::to_string(R);
        m_fc_[R]  = MmeTemplate::load_dir(cfg_.desc_dir + "/df_fc"  + ldt + rs);
        m_kv5_[R] = MmeTemplate::load_dir(cfg_.desc_dir + "/df_kv5" + ldt + rs);
    }
    m_conv_proj_ = MmeTemplate::load_dir(cfg_.desc_dir + "/df_conv_proj_bf16_R8");
    m_qkv_       = MmeTemplate::load_dir(cfg_.desc_dir + "/df_qkv" + ldt + "_R8");
    m_o_         = MmeTemplate::load_dir(cfg_.desc_dir + "/df_o"   + ldt + "_R8");
    m_w13_       = MmeTemplate::load_dir(cfg_.desc_dir + "/df_w13" + ldt + "_R8");
    m_w2_        = MmeTemplate::load_dir(cfg_.desc_dir + "/df_w2"  + ldt + "_R8");
    m_sel_proj_  = MmeTemplate::load_dir(cfg_.desc_dir + "/df_sel_proj_bf16_R7");
    m_lm_full_   = MmeTemplate::load_dir(cfg_.desc_dir + "/df_lm_full" + (cfg_.use_fp8_lm_head ? "_f8" : "_bf16") + "_R7");

    // 4b. Auto-detect & load Phase 6B MME SWA-2048 fast-path kernels & descriptors (auto-fallback to TPC split-3 if missing)
    if (cfg_.enable_mme_swa) {
        namespace fs = std::filesystem;
        const std::string p_sm = cfg_.opt_tpc_dir + "/opt_df_mme_sm_blk.o";
        const std::string p_oq = cfg_.opt_tpc_dir + "/opt_df_mme_o_quant.o";
        const std::string d_qk256  = cfg_.opt_desc_dir + "/df_gqa_qk_b1_W256";
        const std::string d_pv256  = cfg_.opt_desc_dir + "/df_gqa_pv_b1_W256";
        const std::string d_qk512  = cfg_.opt_desc_dir + "/df_gqa_qk_b1_W512";
        const std::string d_pv512  = cfg_.opt_desc_dir + "/df_gqa_pv_b1_W512";
        const std::string d_qk1024 = cfg_.opt_desc_dir + "/df_gqa_qk_b1_W1024";
        const std::string d_pv1024 = cfg_.opt_desc_dir + "/df_gqa_pv_b1_W1024";
        const std::string d_qk2048 = cfg_.opt_desc_dir + "/df_gqa_qk_b2_W2048";
        const std::string d_pv2048 = cfg_.opt_desc_dir + "/df_gqa_pv_b2_W2048";
        if (fs::exists(p_sm) && fs::exists(p_oq) &&
            fs::is_directory(d_qk512) && fs::is_directory(d_pv512) &&
            fs::is_directory(d_qk1024) && fs::is_directory(d_pv1024) &&
            fs::is_directory(d_qk2048) && fs::is_directory(d_pv2048)) {
            isa_mme_sm_blk_  = rt_.load_tpc_elf(p_sm);
            isa_mme_o_quant_ = rt_.load_tpc_elf(p_oq);
            if (fs::is_directory(d_qk256) && fs::is_directory(d_pv256)) {
                m_gqa_qk_256_ = MmeTemplate::load_dir(d_qk256);
                m_gqa_pv_256_ = MmeTemplate::load_dir(d_pv256);
                mme_swa_b2_ready_ = true;  // W=256 bucket ready
            }
            m_gqa_qk_512_    = MmeTemplate::load_dir(d_qk512);
            m_gqa_pv_512_    = MmeTemplate::load_dir(d_pv512);
            m_gqa_qk_1024_   = MmeTemplate::load_dir(d_qk1024);
            m_gqa_pv_1024_   = MmeTemplate::load_dir(d_pv1024);
            m_gqa_qk_2048_   = MmeTemplate::load_dir(d_qk2048);
            m_gqa_pv_2048_   = MmeTemplate::load_dir(d_pv2048);
            mme_swa_ready_   = true;
        }
    }

    // 4c. Auto-detect & load Phase P3 fused conv+res+norm, 24-TPC qknorm_rope & 4-tile pipelined VPU Top-16 fast-path!
    {
        namespace fs = std::filesystem;
        const std::string p_crn = cfg_.opt_tpc_dir + "/opt_df_conv_res_norm.o";
        const std::string p_tkf = cfg_.opt_tpc_dir + "/opt_df_topk16_fast.o";
        const std::string p_qkf = cfg_.opt_tpc_dir + "/opt_df_qknorm_rope.o";
        const std::string d_lmt = cfg_.desc_dir + "/df_lm_t62080" + (cfg_.use_fp8_lm_head ? "_f8" : "_bf16") + "_R7";
        if (fs::exists(p_crn) && fs::exists(p_tkf)) {
            isa_conv_res_norm_ = rt_.load_tpc_elf(p_crn);
            isa_topk16_fast_   = rt_.load_tpc_elf(p_tkf);
            if (fs::exists(p_qkf)) {
                isa_qknorm_rope_fast_ = rt_.load_tpc_elf(p_qkf);
            }
            fast_p3_ready_     = true;
            if (fs::is_directory(d_lmt)) {
                m_lm_t62080_    = MmeTemplate::load_dir(d_lmt);
                lm_tiled_ready_ = true;
            }
        }
        // Auto-detect batched multi-slot DFlash2 MME templates (Body R in {8..128}, Head R in {6..128})
        if (cfg_.max_slots > 1u && fast_p3_ready_) {
            const std::string lmdt = cfg_.use_fp8_lm_head ? "_f8" : "_bf16";
            bool all_ok = true;
            for (uint32_t Rb : {16u, 32u, 64u}) {
                const std::string rs = "_R" + std::to_string(Rb);
                if (!fs::is_directory(cfg_.desc_dir + "/df_conv_proj_bf16" + rs) ||
                    !fs::is_directory(cfg_.desc_dir + "/df_qkv" + ldt + rs) ||
                    !fs::is_directory(cfg_.desc_dir + "/df_o" + ldt + rs) ||
                    !fs::is_directory(cfg_.desc_dir + "/df_w13" + ldt + rs) ||
                    !fs::is_directory(cfg_.desc_dir + "/df_w2" + ldt + rs) ||
                    !fs::is_directory(cfg_.desc_dir + "/df_sel_proj_bf16" + rs) ||
                    !fs::is_directory(cfg_.desc_dir + "/df_lm_full" + lmdt + rs)) {
                    all_ok = false;
                    break;
                }
            }
            if (all_ok) {
                for (uint32_t Rb : {8u, 12u, 16u, 24u, 32u, 48u, 64u, 96u, 128u}) {
                    const std::string rs = "_R" + std::to_string(Rb);
                    if (fs::is_directory(cfg_.desc_dir + "/df_conv_proj_bf16" + rs) &&
                        fs::is_directory(cfg_.desc_dir + "/df_qkv" + ldt + rs) &&
                        fs::is_directory(cfg_.desc_dir + "/df_o" + ldt + rs) &&
                        fs::is_directory(cfg_.desc_dir + "/df_w13" + ldt + rs) &&
                        fs::is_directory(cfg_.desc_dir + "/df_w2" + ldt + rs)) {
                        m_conv_proj_b_[Rb] = MmeTemplate::load_dir(cfg_.desc_dir + "/df_conv_proj_bf16" + rs);
                        m_qkv_b_[Rb]       = MmeTemplate::load_dir(cfg_.desc_dir + "/df_qkv" + ldt + rs);
                        m_o_b_[Rb]         = MmeTemplate::load_dir(cfg_.desc_dir + "/df_o" + ldt + rs);
                        m_w13_b_[Rb]       = MmeTemplate::load_dir(cfg_.desc_dir + "/df_w13" + ldt + rs);
                        m_w2_b_[Rb]        = MmeTemplate::load_dir(cfg_.desc_dir + "/df_w2" + ldt + rs);
                    }
                }
                for (uint32_t Rh : {6u, 12u, 16u, 24u, 32u, 48u, 56u, 64u, 112u, 128u}) {
                    const std::string rs = "_R" + std::to_string(Rh);
                    if (fs::is_directory(cfg_.desc_dir + "/df_sel_proj_bf16" + rs)) {
                        m_sel_proj_b_[Rh] = MmeTemplate::load_dir(cfg_.desc_dir + "/df_sel_proj_bf16" + rs);
                    }
                    if (fs::is_directory(cfg_.desc_dir + "/df_lm_full" + lmdt + rs)) {
                        m_lm_full_b_[Rh] = MmeTemplate::load_dir(cfg_.desc_dir + "/df_lm_full" + lmdt + rs);
                    }
                    if (fs::is_directory(cfg_.desc_dir + "/df_lm_t62080" + lmdt + rs)) {
                        m_lm_t62080_b_[Rh] = MmeTemplate::load_dir(cfg_.desc_dir + "/df_lm_t62080" + lmdt + rs);
                    }
                }
                lm_tiled_batch_ready_ = (m_lm_t62080_b_.count(16u) && m_lm_t62080_b_.count(32u) && m_lm_t62080_b_.count(64u));
                batch_ready_ = true;
            }
        }
        // Auto-detect Decode-V4 + V8 single-launch 24-TPC batched DFlash2 kernels!
        {
            const char* sw_ev = std::getenv("QWEN4_DF_V8_SWIGLU_LUT");
            const bool sw_en = (sw_ev && sw_ev[0]) ? (std::atoi(sw_ev) != 0) : false;
            const std::string p_swl = cfg_.opt_tpc_dir + "/opt_df_v8_swiglu_lut.o";
            if (sw_en && fs::exists(p_swl)) {
                isa_v8_swiglu_lut_ = rt_.load_tpc_elf(p_swl);
            }

            auto& v4 = df_v4_state(this);
            v4 = DfV4State{};
            const char* ev = std::getenv("QWEN4_DEC_V4_DF");
            const bool en = (!ev || !ev[0]) ? true : (std::atoi(ev) != 0);
            if (en && batch_ready_) {
                const std::string p_qk = cfg_.opt_tpc_dir + "/opt_dec_v4_df_qknorm_batch.o";
                const std::string p_oq = cfg_.opt_tpc_dir + "/opt_dec_v4_df_o_quant_batch.o";
                const std::string p_tk = cfg_.opt_tpc_dir + "/opt_dec_v4_df_topk16_batch.o";
                if (fs::exists(p_qk) && fs::exists(p_oq) && fs::exists(p_tk)) {
                    v4.isa_qk_batch = rt_.load_tpc_elf(p_qk);
                    v4.isa_oq_batch = rt_.load_tpc_elf(p_oq);
                    v4.isa_tk_batch = rt_.load_tpc_elf(p_tk);
                    const char* mev = std::getenv("QWEN4_DEC_V4_DF_MASK");
                    v4.mask = (mev && mev[0]) ? uint32_t(std::atoi(mev)) : 7u;
                    v4.ready = true;
                }
            }
            const char* v8_ev = std::getenv("QWEN4_DF_V8");
            const bool v8_en = (!v8_ev || !v8_ev[0]) ? true : (std::atoi(v8_ev) != 0);
            if (v8_en && batch_ready_ && v4.ready) {
                const std::string p_cs = cfg_.opt_tpc_dir + "/opt_df_v8_ctx_scatter_batch.o";
                const std::string p_sg = cfg_.opt_tpc_dir + "/opt_df_v8_swa_gather.o";
                const std::string p_sm = cfg_.opt_tpc_dir + "/opt_df_v8_mme_sm_blk_batch.o";
                const std::string p_ad = cfg_.opt_tpc_dir + "/opt_df_v8_attn_direct_batch.o";
                const std::string d_bg = cfg_.desc_dir + "/df_bgemm_qk_G16_Q32_W256";
                if (fs::exists(p_cs) && fs::exists(p_sg) && fs::exists(p_sm) && fs::exists(p_ad) && fs::is_directory(d_bg)) {
                    isa_v8_ctx_scatter_   = rt_.load_tpc_elf(p_cs);
                    isa_v8_swa_gather_    = rt_.load_tpc_elf(p_sg);
                    isa_v8_mme_sm_batch_  = rt_.load_tpc_elf(p_sm);
                    isa_v8_attn_direct_b_ = rt_.load_tpc_elf(p_ad);
                    v8_batch_ready_       = true;
                }
            }
        }
    }

    // 5. Allocate compact HBM arena (+ 10 MiB/slot KV cache & RoPE tables + 144 MiB batch scratch for B<=16)
    const uint32_t n_slots = std::max<uint32_t>(1u, cfg_.max_slots);
    cfg_.max_slots = n_slots;
    slot_ctx_len_.assign(n_slots, 0u);
    active_slot_ = 0u;
    const uint64_t rope_bytes = uint64_t(cfg_.max_rope_seq) * 64ull * 4ull * 2ull;
    const uint64_t kv_pool_bytes = uint64_t(n_slots) * 2ull * kSlotKvHalfBytes;  // 10 MiB/slot
    const uint64_t batch_hbm_bytes = batch_ready_ ? (148ull * 1024ull * 1024ull) : 0ull;
    const uint64_t arena_bytes = (cfg_.use_fp8_layers ? 360ull : 660ull) * 1024ull * 1024ull +
                                 kv_pool_bytes + rope_bytes + batch_hbm_bytes;
    hbm_arena_ = DeviceMem(rt_.device_id(), arena_bytes);

    // 6. Upload DFlash2 weights to HBM
    w_fc_          = upload_proj(df_pack, "df.fc");
    w_hidden_norm_ = upload_tensor(df_pack, "df.hidden_norm");
    w_final_norm_  = upload_tensor(df_pack, "df.norm");
    w_sel_hproj_   = upload_tensor(df_pack, "df.sel.hidden_proj.bf16");

    // Stack all 5 layers' kv_proj [512, 2048] -> [2560, 2048] and k_norm [128] -> [128, 5] for 1-shot ctx KV update!
    {
        if (cfg_.use_fp8_layers) {
            const uint64_t one_w = 512ull * 2048ull;
            const uint64_t one_s = 512ull * 4ull;
            w_kv5_.w = hbm_alloc(5ull * one_w);
            w_kv5_.s = hbm_alloc(5ull * one_s);
            for (uint32_t li = 0; li < 5u; ++li) {
                const std::string p = "df.L" + std::to_string(li) + ".kv_proj";
                rt_.upload_sync(df_pack.host_ptr(p + ".w"), w_kv5_.w + li * one_w, one_w);
                rt_.upload_sync(df_pack.host_ptr(p + ".s"), w_kv5_.s + li * one_s, one_s);
            }
        } else {
            const uint64_t one_b = 512ull * 2048ull * 2ull;
            w_kv5_.bf16 = hbm_alloc(5ull * one_b);
            for (uint32_t li = 0; li < 5u; ++li) {
                const std::string p = "df.L" + std::to_string(li) + ".kv_proj.bf16";
                rt_.upload_sync(df_pack.host_ptr(p), w_kv5_.bf16 + li * one_b, one_b);
            }
        }
        w_k_norm5_ = hbm_alloc(5ull * 128ull * 4ull);
        for (uint32_t li = 0; li < 5u; ++li) {
            const std::string p = "df.L" + std::to_string(li) + ".k_norm";
            rt_.upload_sync(df_pack.host_ptr(p), w_k_norm5_ + li * 128ull * 4ull, 128ull * 4ull);
        }
    }

    for (uint32_t li = 0; li < 5u; ++li) {
        const std::string p = "df.L" + std::to_string(li) + ".";
        auto& lw = layers_[li];
        lw.in_norm        = upload_tensor(df_pack, p + "in_norm");
        lw.post_norm      = upload_tensor(df_pack, p + "post_norm");
        lw.attn_conv_base = upload_tensor(df_pack, p + "attn_conv.base.bf16");
        lw.attn_conv_proj = upload_tensor(df_pack, p + "attn_conv.proj.bf16");
        lw.mlp_conv_base  = upload_tensor(df_pack, p + "mlp_conv.base.bf16");
        lw.mlp_conv_proj  = upload_tensor(df_pack, p + "mlp_conv.proj.bf16");
        lw.qkv_proj       = upload_proj(df_pack, p + "qkv_proj");
        lw.q_norm         = upload_tensor(df_pack, p + "q_norm");
        lw.k_norm         = upload_tensor(df_pack, p + "k_norm");
        lw.o_proj         = upload_proj(df_pack, p + "o_proj");
        lw.mlp_w13        = upload_proj(df_pack, p + "mlp_w13");
        lw.mlp_w2         = upload_proj(df_pack, p + "mlp_w2");
    }

    // 7. Allocate persistent per-slot HBM KV caches (10 MiB/slot x max_slots), RoPE tables, and I/O buffers
    const uint64_t kv_half_pool = uint64_t(cfg_.max_slots) * kSlotKvHalfBytes;
    d_k_cache_ = hbm_alloc(kv_half_pool);
    d_v_cache_ = hbm_alloc(kv_half_pool);

    std::vector<float> cos_tab, sin_tab;
    build_neox_rope_tables(cfg_.max_rope_seq, DFlash2Dims::kRopeTheta, cos_tab, sin_tab);
    d_cos_ = hbm_alloc(cos_tab.size() * 4ull);
    d_sin_ = hbm_alloc(sin_tab.size() * 4ull);
    rt_.upload_sync(cos_tab.data(), d_cos_, cos_tab.size() * 4ull);
    rt_.upload_sync(sin_tab.data(), d_sin_, sin_tab.size() * 4ull);

    d_ctx_in_        = hbm_alloc(512ull * DFlash2Dims::kTapDim * 2ull);
    d_dummy_         = hbm_alloc(4096ull);

    // DFlash2 V8 Zero-DMA Coherent PCIe Host IO Arena (eliminates sync DMA uploads & downloads!)
    {
        const char* pev = std::getenv("QWEN4_DF_V8_PCIE_IO");
        const bool pcie_en = (!pev || !pev[0]) ? true : (std::atoi(pev) != 0);
        if (pcie_en && ::posix_memalign(&pcie_io_raw_, 4096u, kPcieIoBytes) == 0 && pcie_io_raw_ != nullptr) {
            std::memset(pcie_io_raw_, 0, kPcieIoBytes);
            try {
                pcie_io_va_ = rt_.map_host_pcie(pcie_io_raw_, kPcieIoBytes);
            } catch (...) {
                pcie_io_va_ = 0ull;
            }
            if (pcie_io_va_ != 0ull) {
                pcie_io_enabled_ = true;
            } else {
                std::free(pcie_io_raw_);
                pcie_io_raw_ = nullptr;
            }
        }
    }

    if (pcie_io_enabled_) {
        d_step_meta_buf_ = pcie_io_va_ + kOffC1BlockIds;
        d_block_ids_     = pcie_io_va_ + kOffC1BlockIds;
        d_draft_meta_    = pcie_io_va_ + kOffC1DraftMeta;
        d_ctx_pos_       = pcie_io_va_ + kOffC1CtxPos;
        d_out_bundle_    = pcie_io_va_ + kOffC1CandVals;
        d_out_cand_vals_ = pcie_io_va_ + kOffC1CandVals;
        d_out_cand_ids_  = pcie_io_va_ + kOffC1CandIds;
        d_out_sel_h_     = pcie_io_va_ + kOffC1SelH;
    } else {
        d_ctx_pos_       = hbm_alloc(512ull * 4ull);
        d_step_meta_buf_ = hbm_alloc(512ull);
        d_block_ids_     = d_step_meta_buf_;
        d_draft_meta_    = d_step_meta_buf_ + 256ull;
        d_out_bundle_    = hbm_alloc(4608ull);  // [0]: vals 448B; [512]: ids 448B; [1024]: sel_h 3584B
        d_out_cand_vals_ = d_out_bundle_ + 0ull;
        d_out_cand_ids_  = d_out_bundle_ + 512ull;
        d_out_sel_h_     = d_out_bundle_ + 1024ull;
    }

    if (batch_ready_) {
        d_batch_logits_  = hbm_alloc(128ull * uint64_t(DFlash2Dims::kVocab) * 2ull);  // 60.63 MiB (B=16 BLK=8 fallback)
        d_batch_swa_hbm_ = hbm_alloc(80ull * 1024ull * 1024ull);  // 80 MiB spill (KV 32M + scores 32M + probs 16M)
        if (pcie_io_enabled_) {
            d_batch_meta_buf_  = pcie_io_va_ + kOffBBlockIds;
            d_batch_lane_meta_ = pcie_io_va_ + kOffBLaneMeta;
            d_batch_ctx_pos_   = pcie_io_va_ + kOffBCtxPos;
            d_batch_ctx_slots_ = pcie_io_va_ + kOffBCtxSlots;
            d_batch_out_buf_   = pcie_io_va_ + kOffBCandVals;
            d_batch_cand_vals_ = pcie_io_va_ + kOffBCandVals;
            d_batch_cand_ids_  = pcie_io_va_ + kOffBCandIds;
            d_batch_sel_h_     = pcie_io_va_ + kOffBSelH;
        } else {
            d_batch_meta_buf_  = hbm_alloc(512ull + uint64_t(kMaxBatchLanes) * 512ull);
            d_batch_lane_meta_ = d_batch_meta_buf_ + 512ull;
            d_batch_ctx_pos_   = d_ctx_pos_;
            d_batch_ctx_slots_ = hbm_alloc(256ull);
            d_batch_out_buf_   = hbm_alloc(81920ull);  // [0..8191]: vals; [8192..16383]: ids; [16384..81919]: sel_h
            d_batch_cand_vals_ = d_batch_out_buf_ + 0ull;
            d_batch_cand_ids_  = d_batch_out_buf_ + 8192ull;
            d_batch_sel_h_     = d_batch_out_buf_ + 16384ull;
        }
    }

    // 8. Build hardware-chained DirectPlans
    build_ctx_plans();
    build_draft_plans();
}

Qwen4DFlash2Engine::~Qwen4DFlash2Engine() {
    if (pcie_io_va_ != 0ull) {
        rt_.unmap_host_pcie(pcie_io_va_);
        pcie_io_va_ = 0ull;
    }
    if (pcie_io_raw_ != nullptr) {
        std::free(pcie_io_raw_);
        pcie_io_raw_ = nullptr;
    }
    {
        std::lock_guard<std::mutex> lk(g_df_v4_mu);
        g_df_v4_states.erase(this);
    }
}

const MmeTemplate& Qwen4DFlash2Engine::get_or_load_bgemm_template(bool is_pv, uint32_t G, uint32_t Q, uint32_t W) {
    const uint64_t key = (is_pv ? (1ull << 48) : 0ull) | (uint64_t(G) << 32) | (uint64_t(Q) << 16) | uint64_t(W);
    auto it = m_bgemm_cache_.find(key);
    if (it != m_bgemm_cache_.end()) return it->second;
    const std::string dir = cfg_.desc_dir + "/df_bgemm_" + (is_pv ? "pv" : "qk") +
                            "_G" + std::to_string(G) + "_Q" + std::to_string(Q) + "_W" + std::to_string(W);
    auto [ins, _] = m_bgemm_cache_.emplace(key, MmeTemplate::load_dir(dir));
    return ins->second;
}

void Qwen4DFlash2Engine::build_ctx_plans() {
    constexpr uint32_t H = DFlash2Dims::kHidden;
    const uint32_t eps_u  = f32_bits(DFlash2Dims::kRmsNormEps);
    const uint32_t invh_u = f32_bits(1.0f / float(H));

    for (uint32_t R : kCtxBuckets) {
        auto plan = std::make_unique<DirectPlan>(rt_);
        if (cfg_.max_slots > 1u) plan->set_host_code(true);
        int sob = 0;
        const uint32_t act_R = act(R);
        const auto& m_fc  = m_fc_.at(R);
        const auto& m_kv5 = m_kv5_.at(R);

        if (cfg_.use_fp8_layers) {
            // Stage 0: Quantize d_ctx_in_ [10240, R] -> s_ctx_f8_ + s_ctx_sx_ (Mode 1)
            const int s_q = sob++;
            std::array<DirectTpcTensor, 10> qt = {
                t2(d_ctx_in_, DType::BF16, DFlash2Dims::kTapDim, R),
                t1(d_dummy_,  DType::F32, 64),
                t1(d_dummy_,  DType::F32, 64),
                t1(d_dummy_,  DType::F32, 64),
                t1(d_dummy_,  DType::F32, 64),
                t1(d_dummy_,  DType::F32, 64),
                t1(d_dummy_,  DType::F32, 64),
                t2(s_ctx_f8_, DType::F8,  DFlash2Dims::kTapDim, R),
                t2(s_ctx_sx_, DType::F32, 1, R),
                t1(d_dummy_,  DType::F32, 64),
            };
            std::array<uint32_t, 4> qs = {eps_u, invh_u, 0u, 1u};
            plan->add_tpc(isa_rmsnorm_conv_, qt, qs, R, 24, -1, 0, s_q);

            // Stage 1: df.fc FP8 MME -> s_fc_raw_ [2048, R]
            const int s_fc = sob++;
            plan->add_mme(m_fc, s_ctx_f8_, w_fc_.w, s_fc_raw_, 0, s_q, act_R, s_fc);

            // Stage 2: Mode 0 fused FP8 dequant + unshifted df.hidden_norm + FP8 quant -> s_ctx_h_f8_, s_ctx_h_sx_
            const int s_hn = sob++;
            std::array<DirectTpcTensor, 10> nt = {
                t2(s_fc_raw_,      DType::BF16, H, R),
                t1(d_dummy_,       DType::F32,  64),
                t1(w_hidden_norm_, DType::F32,  H),
                t2(s_ctx_sx_,      DType::F32,  1, R),
                t1(w_fc_.s_int,    DType::F32,  H),
                t1(d_dummy_,       DType::F32,  64),
                t2(s_ctx_h_bf16_,  DType::BF16, H, R),
                t2(s_ctx_h_f8_,    DType::F8,   H, R),
                t2(s_ctx_h_sx_,    DType::F32,  1, R),
                t1(d_dummy_,       DType::F32,  64),
            };
            // mode=0 | fold_dq(4) | do_fp8(32)
            std::array<uint32_t, 4> ns = {eps_u, invh_u, 0u, 0u | 4u | 32u};
            plan->add_tpc(isa_rmsnorm_conv_, nt, ns, R, 24, s_fc, m_fc.signal_count, s_hn);

            // Stage 3: Stacked 5-layer df.kv5 FP8 MME -> s_kv5_raw_ [2560, R]
            const int s_kv = sob++;
            plan->add_mme(m_kv5, s_ctx_h_f8_, w_kv5_.w, s_kv5_raw_, 0, s_hn, act_R, s_kv);

            // Stage 4: Fused FP8 dequant + k_norm + NeoX full RoPE-128 + SWA-2048 ring scatter (all 5 layers!)
            std::array<DirectTpcTensor, 11> kt = {
                t2(s_kv5_raw_,  DType::BF16, 2560, R),
                t1(d_dummy_,    DType::F32,  128),
                t2(w_k_norm5_,  DType::F32,  128, 5),
                t2(s_ctx_h_sx_, DType::F32,  1, R),
                t1(w_kv5_.s,    DType::F32,  2560),
                t2(d_cos_,      DType::F32,  64, cfg_.max_rope_seq),
                t2(d_sin_,      DType::F32,  64, cfg_.max_rope_seq),
                t1(d_ctx_pos_,  DType::I32,  R),
                t1(d_dummy_,    DType::F32,  64),
                t4(d_k_cache_,  DType::BF16, 128, DFlash2Dims::kSwaWindow, 2, 5),
                t4(d_v_cache_,  DType::BF16, 128, DFlash2Dims::kSwaWindow, 2, 5),
            };
            // mode=0 (ctx_kv) | fold_dq(2)
            std::array<uint32_t, 4> ks = {eps_u, 5u, 0u, 2u};
            const std::array<int, 11> ktags = {-1, -1, -1, -1, -1, -1, -1, -1, -1, 100, 101};
            plan->add_tpc(isa_qknorm_rope_, kt, ks, R * 5u, 24, s_kv, m_kv5.signal_count, -1, 0xf, ktags);
        } else {
            // BF16 Context KV Path
            const int s_fc = sob++;
            plan->add_mme(m_fc, d_ctx_in_, w_fc_.bf16, s_fc_raw_, 0, -1, 0, s_fc);

            const int s_hn = sob++;
            std::array<DirectTpcTensor, 10> nt = {
                t2(s_fc_raw_,      DType::BF16, H, R),
                t1(d_dummy_,       DType::F32,  64),
                t1(w_hidden_norm_, DType::F32,  H),
                t1(d_dummy_,       DType::F32,  64),
                t1(d_dummy_,       DType::F32,  64),
                t1(d_dummy_,       DType::F32,  64),
                t2(s_ctx_h_bf16_,  DType::BF16, H, R),
                t1(d_dummy_,       DType::F32,  64),
                t1(d_dummy_,       DType::F32,  64),
                t1(d_dummy_,       DType::F32,  64),
            };
            // mode=0 | write_bf16(16)
            std::array<uint32_t, 4> ns = {eps_u, invh_u, 0u, 16u};
            plan->add_tpc(isa_rmsnorm_conv_, nt, ns, R, 24, s_fc, m_fc.signal_count, s_hn);

            const int s_kv = sob++;
            plan->add_mme(m_kv5, s_ctx_h_bf16_, w_kv5_.bf16, s_kv5_raw_, 0, s_hn, act_R, s_kv);

            std::array<DirectTpcTensor, 11> kt = {
                t2(s_kv5_raw_,  DType::BF16, 2560, R),
                t1(d_dummy_,    DType::F32,  128),
                t2(w_k_norm5_,  DType::F32,  128, 5),
                t1(d_dummy_,    DType::F32,  64),
                t1(d_dummy_,    DType::F32,  64),
                t2(d_cos_,      DType::F32,  64, cfg_.max_rope_seq),
                t2(d_sin_,      DType::F32,  64, cfg_.max_rope_seq),
                t1(d_ctx_pos_,  DType::I32,  R),
                t1(d_dummy_,    DType::F32,  64),
                t4(d_k_cache_,  DType::BF16, 128, DFlash2Dims::kSwaWindow, 2, 5),
                t4(d_v_cache_,  DType::BF16, 128, DFlash2Dims::kSwaWindow, 2, 5),
            };
            std::array<uint32_t, 4> ks = {eps_u, 5u, 0u, 0u};
            const std::array<int, 11> ktags = {-1, -1, -1, -1, -1, -1, -1, -1, -1, 100, 101};
            plan->add_tpc(isa_qknorm_rope_, kt, ks, R * 5u, 24, s_kv, m_kv5.signal_count, -1, 0xf, ktags);
        }

        plan->prepare();
        plan_bound_slot_[plan.get()] = 0u;
        plans_ctx_[R] = std::move(plan);
    }
}

void Qwen4DFlash2Engine::append_layer_stages(DirectPlan& plan,
                                             uint32_t li,
                                             bool use_split_attn,
                                             uint32_t mme_swa_W,
                                             int& sob,
                                             int& prev_sob,
                                             uint32_t& prev_target,
                                             bool end_plan_at_l4) {
    constexpr uint32_t H = DFlash2Dims::kHidden;
    constexpr uint32_t I = DFlash2Dims::kInter;
    constexpr uint32_t B = DFlash2Dims::kBlockSize;
    const auto& lw = layers_[li];
    const uint32_t eps_u   = f32_bits(DFlash2Dims::kRmsNormEps);
    const uint32_t invh_u  = f32_bits(1.0f / float(H));
    const uint32_t scale_u = f32_bits(1.0f / std::sqrt(float(DFlash2Dims::kHeadDim)));
    const bool fp8 = cfg_.use_fp8_layers;
    const bool add_prev = (li > 0u);

    // 1. [Residual add from prev MLP] + Unshifted in_norm -> s_x_bf16_ [2048, 8]
    //    (When `fast_p3_ready_`, already fused into Stage 0 [embed+L0_norm] or prev layer's final conv+res+norm!)
    int s_in = prev_sob;
    uint32_t in_target = prev_target;
    if (!fast_p3_ready_) {
        s_in = sob++;
        in_target = B;
        std::array<DirectTpcTensor, 10> nt = {
            t2(add_prev ? s_m_conv_ : d_h_res_, DType::BF16, H, B),
            t2(d_h_res_,   DType::BF16, H, B),
            t1(lw.in_norm, DType::F32,  H),
            t1(d_dummy_,   DType::F32,  64),
            t1(d_dummy_,   DType::F32,  64),
            t2(d_h_res_,   DType::BF16, H, B),
            t2(s_x_bf16_,  DType::BF16, H, B),
            t1(d_dummy_,   DType::F32,  64),
            t1(d_dummy_,   DType::F32,  64),
            t1(d_dummy_,   DType::F32,  64),
        };
        const uint32_t fl = 0u | (add_prev ? 8u : 0u) | 16u;  // mode=0, optional add_res, write_bf16
        std::array<uint32_t, 4> ns = {eps_u, invh_u, 0u, fl};
        plan.add_tpc(isa_rmsnorm_conv_, nt, ns, B, 8, prev_sob, prev_target, s_in);
    }

    // 2. attn_conv.proj (BF16 MME [8, 2048] x [512, 2048]^T -> s_coeffs_ [512, 8])
    const int s_acp = sob++;
    plan.add_mme(m_conv_proj_, s_x_bf16_, lw.attn_conv_proj, s_coeffs_, 0, s_in, in_target, s_acp);

    // 3. attn_conv.prepare (side=0, writes s_conv_bf16_ or s_conv_f8_ + s_conv_sx_)
    const int s_ac0 = sob++;
    if (fast_p3_ready_) {
        std::array<DirectTpcTensor, 12> ft = {
            t2(s_x_bf16_,         DType::BF16, H, B),
            t2(s_coeffs_,         DType::BF16, DFlash2Dims::kConvProjDim, B),
            t3(lw.attn_conv_base, DType::BF16, H, 2, 2),
            t1(d_dummy_,          DType::F32,  64),
            t1(d_dummy_,          DType::F32,  64),
            t1(d_dummy_,          DType::F32,  64),
            t1(d_dummy_,          DType::F32,  64),
            t1(d_dummy_,          DType::F32,  64),
            t2(s_conv_bf16_,      DType::BF16, H, B),
            t2(s_conv_f8_,        DType::F8,   H, B),
            t2(s_conv_sx_,        DType::F32,  1, B),
            t1(d_dummy_,          DType::F32,  64),
        };
        const uint32_t fl = 2u | (fp8 ? 16u : 8u);  // mode=2 (fast conv_prep) | do_fp8(16) / write_bf16(8)
        std::array<uint32_t, 3> fs = {eps_u, invh_u, fl};
        plan.add_tpc(isa_conv_res_norm_, ft, fs, B, 8, s_acp, m_conv_proj_.signal_count, s_ac0);
    } else {
        std::array<DirectTpcTensor, 10> ct = {
            t2(s_x_bf16_,        DType::BF16, H, B),
            t2(s_coeffs_,        DType::BF16, DFlash2Dims::kConvProjDim, B),
            t3(lw.attn_conv_base, DType::BF16, H, 2, 2),
            t1(d_dummy_,         DType::F32,  64),
            t1(d_dummy_,         DType::F32,  64),
            t1(d_dummy_,         DType::F32,  64),
            t2(s_conv_bf16_,     DType::BF16, H, B),
            t2(s_conv_f8_,       DType::F8,   H, B),
            t2(s_conv_sx_,       DType::F32,  1, B),
            t1(d_dummy_,         DType::F32,  64),
        };
        const uint32_t fl = 2u | (fp8 ? 32u : 16u);
        std::array<uint32_t, 4> cs = {eps_u, invh_u, 0u /*side=0*/, fl};
        plan.add_tpc(isa_rmsnorm_conv_, ct, cs, B, 8, s_acp, m_conv_proj_.signal_count, s_ac0);
    }

    // 4. qkv_proj MME -> s_qkv_raw_ [2560, 8]
    const int s_qkv = sob++;
    if (fp8) plan.add_mme(m_qkv_, s_conv_f8_,   lw.qkv_proj.w,    s_qkv_raw_, 0, s_ac0, B, s_qkv);
    else     plan.add_mme(m_qkv_, s_conv_bf16_, lw.qkv_proj.bf16, s_qkv_raw_, 0, s_ac0, B, s_qkv);

    // 5. Draft QK-Norm + NeoX full RoPE-128 (24-TPC balanced dual-head when fast_p3_ready_, else 16-TPC)
    const int s_qk = sob++;
    const uint32_t qk_sig_cnt = (fast_p3_ready_ && isa_qknorm_rope_fast_) ? 24u : 16u;
    {
        std::array<DirectTpcTensor, 11> qt = {
            t2(s_qkv_raw_,     DType::BF16, DFlash2Dims::kQKVDim, B),
            t1(lw.q_norm,      DType::F32,  128),
            t1(lw.k_norm,      DType::F32,  128),
            t2(s_conv_sx_,     DType::F32,  1, B),
            t1(fp8 ? lw.qkv_proj.s : lw.q_norm, DType::F32, DFlash2Dims::kQKVDim),
            t2(d_cos_,         DType::F32,  64, cfg_.max_rope_seq),
            t2(d_sin_,         DType::F32,  64, cfg_.max_rope_seq),
            t1(d_draft_meta_,  DType::I32,  4),
            t4(s_q_blk_,       DType::BF16, 128, 8, B, 2),
            t3(s_k_blk_,       DType::BF16, 128, B, 2),
            t3(s_v_blk_,       DType::BF16, 128, B, 2),
        };
        if (fast_p3_ready_ && isa_qknorm_rope_fast_) {
            std::array<uint32_t, 2> qs = {eps_u, fp8 ? 1u : 0u};
            plan.add_tpc(isa_qknorm_rope_fast_, qt, qs, 24u, 24, s_qkv, m_qkv_.signal_count, s_qk);
        } else {
            const uint32_t fl = 1u | (fp8 ? 2u : 0u);  // mode=1 (draft_qkv) | optional fold_dq
            std::array<uint32_t, 4> qs = {eps_u, 1u, 0u, fl};
            plan.add_tpc(isa_qknorm_rope_, qt, qs, 16u, 16, s_qkv, m_qkv_.signal_count, s_qk);
        }
    }

    // 6. Block-8 FlashGQA over SWA-2048 ring ctx_kv[li] + draft (s_k_blk_, s_v_blk_) -> s_o_bf16_ / (s_o_f8_, s_o_sx_)
    const uint64_t layer_kv_off = uint64_t(li) * 2ull * DFlash2Dims::kSwaWindow * DFlash2Dims::kHeadDim * 2ull;
    const uint64_t k_ctx_li = d_k_cache_ + layer_kv_off;
    const uint64_t v_ctx_li = d_v_cache_ + layer_kv_off;
    std::array<DirectTpcTensor, 12> at = {
        t4(s_q_blk_,      DType::BF16, 128, 8, B, 2),
        t3(k_ctx_li,      DType::BF16, 128, DFlash2Dims::kSwaWindow, 2),
        t3(v_ctx_li,      DType::BF16, 128, DFlash2Dims::kSwaWindow, 2),
        t3(s_k_blk_,      DType::BF16, 128, B, 2),
        t3(s_v_blk_,      DType::BF16, 128, B, 2),
        t1(d_draft_meta_, DType::I32,  4),
        t2(s_o_bf16_,     DType::BF16, H, B),
        t2(s_o_f8_,       DType::F8,   H, B),
        t2(s_o_sx_,       DType::F32,  1, B),
        t4(s_part_o_,     DType::F32,  128, 8, cfg_.split_kv_parts, 16),
        t3(s_part_m_,     DType::F32,  8, cfg_.split_kv_parts, 16),
        t3(s_part_l_,     DType::F32,  8, cfg_.split_kv_parts, 16),
    };
    const int tag_k0 = 200 + int(li) * 4 + 0;
    const int tag_k1 = 200 + int(li) * 4 + 1;
    const int tag_v0 = 200 + int(li) * 4 + 2;
    const int tag_v1 = 200 + int(li) * 4 + 3;
    const std::array<int, 12> at_tags = {-1, tag_k0, tag_v0, -1, -1, -1, -1, -1, -1, -1, -1, -1};
    const uint32_t afl = fp8 ? 2u : 1u;  // bit0=write_bf16, bit1=do_fp8
    int s_attn = -1;
    if (mme_swa_W > 0u) {
        // Phase 6B zero-copy MME SWA-2048 FlashGQA (W in {512, 1024} via add_mme_pair; W=2048 via batched B=2 add_mme)
        constexpr uint64_t kv_kh_stride = uint64_t(DFlash2Dims::kSwaWindow) * DFlash2Dims::kHeadDim * 2ull;
        constexpr uint64_t q_kh_stride  = 64ull * DFlash2Dims::kHeadDim * 2ull;

        const int s_mqk = sob++;
        uint32_t sig_mqk = 0u;
        if (mme_swa_W == 2048u) {
            plan.add_mme(m_gqa_qk_2048_, s_q_blk_, k_ctx_li, s_mme_sc_, 0, s_qk, qk_sig_cnt, s_mqk,
                         {-1, tag_k0, -1, -1});
            sig_mqk = m_gqa_qk_2048_.signal_count;
        } else {
            const auto& tm = (mme_swa_W == 256u) ? m_gqa_qk_256_
                           : ((mme_swa_W == 512u) ? m_gqa_qk_512_ : m_gqa_qk_1024_);
            plan.add_mme_pair(tm, s_q_blk_, k_ctx_li, s_mme_sc_,
                              s_q_blk_ + q_kh_stride, k_ctx_li + kv_kh_stride,
                              s_mme_sc_ + 64ull * uint64_t(mme_swa_W) * 4ull,
                              s_qk, qk_sig_cnt, s_mqk,
                              {-1, tag_k0, -1, -1}, {-1, tag_k1, -1, -1});
            sig_mqk = tm.signal_count * 2u;
        }

        const int s_msm = sob++;
        {
            std::array<DirectTpcTensor, 8> smt = {
                t2(s_mme_sc_,     DType::F32,  mme_swa_W, 128),
                t4(s_q_blk_,      DType::BF16, 128, 8, B, 2),
                t3(s_k_blk_,      DType::BF16, 128, B, 2),
                t3(s_v_blk_,      DType::BF16, 128, B, 2),
                t1(d_draft_meta_, DType::I32,  4),
                t2(s_mme_pr_,     DType::BF16, mme_swa_W, 128),
                t2(s_mme_oblk_,   DType::F32,  128, 128),
                t1(s_mme_invl_,   DType::F32,  128),
            };
            std::array<uint32_t, 1> smr = {scale_u};
            plan.add_tpc(isa_mme_sm_blk_, smt, smr, 64u, 24, s_mqk, sig_mqk, s_msm);
        }

        const int s_mpv = sob++;
        uint32_t sig_mpv = 0u;
        if (mme_swa_W == 2048u) {
            plan.add_mme(m_gqa_pv_2048_, s_mme_pr_, v_ctx_li, s_mme_octx_, 0, s_msm, 24u, s_mpv,
                         {-1, tag_v0, -1, -1});
            sig_mpv = m_gqa_pv_2048_.signal_count;
        } else {
            const auto& tm = (mme_swa_W == 256u) ? m_gqa_pv_256_
                           : ((mme_swa_W == 512u) ? m_gqa_pv_512_ : m_gqa_pv_1024_);
            plan.add_mme_pair(tm, s_mme_pr_, v_ctx_li, s_mme_octx_,
                              s_mme_pr_ + 64ull * uint64_t(mme_swa_W) * 2ull, v_ctx_li + kv_kh_stride,
                              s_mme_octx_ + 64ull * 128ull * 4ull,
                              s_msm, 24u, s_mpv,
                              {-1, tag_v0, -1, -1}, {-1, tag_v1, -1, -1});
            sig_mpv = tm.signal_count * 2u;
        }

        s_attn = sob++;
        {
            std::array<DirectTpcTensor, 6> oqt = {
                t2(s_mme_octx_, DType::F32,  128, 128),
                t2(s_mme_oblk_, DType::F32,  128, 128),
                t1(s_mme_invl_, DType::F32,  128),
                t2(s_o_bf16_,   DType::BF16, H, B),
                t2(s_o_f8_,     DType::F8,   H, B),
                t2(s_o_sx_,     DType::F32,  1, B),
            };
            std::array<uint32_t, 1> oqr = {afl};
            plan.add_tpc(isa_mme_o_quant_, oqt, oqr, B, 8, s_mpv, sig_mpv, s_attn);
        }
    } else if (!use_split_attn) {
        s_attn = sob++;
        std::array<uint32_t, 3> as = {scale_u, 1u, afl};
        plan.add_tpc(isa_attn_direct_, at, as, B, 8, s_qk, qk_sig_cnt, s_attn, 0xf, at_tags);
    } else {
        const int s_sp = sob++;
        const uint32_t work = 16u * cfg_.split_kv_parts;
        std::array<uint32_t, 3> as_sp = {scale_u, cfg_.split_kv_parts, 0u};
        plan.add_tpc(isa_attn_split_, at, as_sp, work, 24, s_qk, qk_sig_cnt, s_sp, 0xf, at_tags);

        s_attn = sob++;
        std::array<uint32_t, 3> as_mg = {scale_u, cfg_.split_kv_parts, afl};
        plan.add_tpc(isa_attn_merge_, at, as_mg, B, 8, s_sp, act(work), s_attn, 0xf, at_tags);
    }

    // 7. o_proj MME -> s_o_raw_ [2048, 8]
    const int s_op = sob++;
    if (fp8) plan.add_mme(m_o_, s_o_f8_,   lw.o_proj.w,    s_o_raw_, 0, s_attn, B, s_op);
    else     plan.add_mme(m_o_, s_o_bf16_, lw.o_proj.bf16, s_o_raw_, 0, s_attn, B, s_op);

    // 8+9. attn_conv.finish (side=1, fused FP8 dequant) + Residual add + Unshifted post_norm -> s_x_bf16_ [2048, 8]
    const int s_pn = sob++;
    if (fast_p3_ready_) {
        std::array<DirectTpcTensor, 12> ft = {
            t2(s_o_raw_,          DType::BF16, H, B),
            t2(s_coeffs_,         DType::BF16, DFlash2Dims::kConvProjDim, B),
            t3(lw.attn_conv_base, DType::BF16, H, 2, 2),
            t2(s_o_sx_,           DType::F32,  1, B),
            t1(fp8 ? lw.o_proj.s_int : lw.post_norm, DType::F32, H),
            t2(d_h_res_,          DType::BF16, H, B),
            t1(lw.post_norm,      DType::F32,  H),
            t2(d_h_res_,          DType::BF16, H, B),
            t2(s_x_bf16_,         DType::BF16, H, B),
            t1(d_dummy_,          DType::F32,  64),
            t1(d_dummy_,          DType::F32,  64),
            t1(d_dummy_,          DType::F32,  64),
        };
        const uint32_t fl = 0u | (fp8 ? 4u : 0u) | 8u;  // mode=0 (conv+res+norm), bit2=fold_dq, bit3=write_bf16
        std::array<uint32_t, 3> fs = {eps_u, invh_u, fl};
        plan.add_tpc(isa_conv_res_norm_, ft, fs, B, 8, s_op, m_o_.signal_count, s_pn);
    } else {
        const int s_ac1 = sob++;
        {
            std::array<DirectTpcTensor, 10> ct = {
                t2(s_o_raw_,          DType::BF16, H, B),
                t2(s_coeffs_,         DType::BF16, DFlash2Dims::kConvProjDim, B),
                t3(lw.attn_conv_base, DType::BF16, H, 2, 2),
                t2(s_o_sx_,           DType::F32,  1, B),
                t1(fp8 ? lw.o_proj.s_int : lw.in_norm, DType::F32, H),
                t1(d_dummy_,          DType::F32,  64),
                t2(s_o_conv_,         DType::BF16, H, B),
                t1(d_dummy_,          DType::F32,  64),
                t1(d_dummy_,          DType::F32,  64),
                t1(d_dummy_,          DType::F32,  64),
            };
            const uint32_t fl = 2u | (fp8 ? 4u : 0u) | 16u;  // mode=2, optional fold_dq, write_bf16
            std::array<uint32_t, 4> cs = {eps_u, invh_u, 1u /*side=1*/, fl};
            plan.add_tpc(isa_rmsnorm_conv_, ct, cs, B, 8, s_op, m_o_.signal_count, s_ac1);
        }

        // 9. Residual add (d_h_res_ += s_o_conv_) + Unshifted post_norm -> s_x_bf16_ [2048, 8]
        {
            std::array<DirectTpcTensor, 10> nt = {
                t2(s_o_conv_,    DType::BF16, H, B),
                t2(d_h_res_,     DType::BF16, H, B),
                t1(lw.post_norm, DType::F32,  H),
                t1(d_dummy_,     DType::F32,  64),
                t1(d_dummy_,     DType::F32,  64),
                t2(d_h_res_,     DType::BF16, H, B),
                t2(s_x_bf16_,    DType::BF16, H, B),
                t1(d_dummy_,     DType::F32,  64),
                t1(d_dummy_,     DType::F32,  64),
                t1(d_dummy_,     DType::F32,  64),
            };
            std::array<uint32_t, 4> ns = {eps_u, invh_u, 0u, 0u | 8u | 16u};
            plan.add_tpc(isa_rmsnorm_conv_, nt, ns, B, 8, s_ac1, B, s_pn);
        }
    }

    // 10. mlp_conv.proj (BF16 MME [8, 2048] x [512, 2048]^T -> s_coeffs_ [512, 8])
    const int s_mcp = sob++;
    plan.add_mme(m_conv_proj_, s_x_bf16_, lw.mlp_conv_proj, s_coeffs_, 0, s_pn, B, s_mcp);

    // 11. mlp_conv.prepare (side=0, writes s_conv_bf16_ or s_conv_f8_ + s_conv_sx_)
    const int s_mc0 = sob++;
    if (fast_p3_ready_) {
        std::array<DirectTpcTensor, 12> ft = {
            t2(s_x_bf16_,        DType::BF16, H, B),
            t2(s_coeffs_,        DType::BF16, DFlash2Dims::kConvProjDim, B),
            t3(lw.mlp_conv_base, DType::BF16, H, 2, 2),
            t1(d_dummy_,         DType::F32,  64),
            t1(d_dummy_,         DType::F32,  64),
            t1(d_dummy_,         DType::F32,  64),
            t1(d_dummy_,         DType::F32,  64),
            t1(d_dummy_,         DType::F32,  64),
            t2(s_conv_bf16_,     DType::BF16, H, B),
            t2(s_conv_f8_,       DType::F8,   H, B),
            t2(s_conv_sx_,       DType::F32,  1, B),
            t1(d_dummy_,         DType::F32,  64),
        };
        const uint32_t fl = 2u | (fp8 ? 16u : 8u);  // mode=2 (fast conv_prep) | do_fp8(16) / write_bf16(8)
        std::array<uint32_t, 3> fs = {eps_u, invh_u, fl};
        plan.add_tpc(isa_conv_res_norm_, ft, fs, B, 8, s_mcp, m_conv_proj_.signal_count, s_mc0);
    } else {
        std::array<DirectTpcTensor, 10> ct = {
            t2(s_x_bf16_,        DType::BF16, H, B),
            t2(s_coeffs_,        DType::BF16, DFlash2Dims::kConvProjDim, B),
            t3(lw.mlp_conv_base, DType::BF16, H, 2, 2),
            t1(d_dummy_,         DType::F32,  64),
            t1(d_dummy_,         DType::F32,  64),
            t1(d_dummy_,         DType::F32,  64),
            t2(s_conv_bf16_,     DType::BF16, H, B),
            t2(s_conv_f8_,       DType::F8,   H, B),
            t2(s_conv_sx_,       DType::F32,  1, B),
            t1(d_dummy_,         DType::F32,  64),
        };
        const uint32_t fl = 2u | (fp8 ? 32u : 16u);
        std::array<uint32_t, 4> cs = {eps_u, invh_u, 0u /*side=0*/, fl};
        plan.add_tpc(isa_rmsnorm_conv_, ct, cs, B, 8, s_mcp, m_conv_proj_.signal_count, s_mc0);
    }

    // 12. mlp_w13 MME -> s_gu_raw_ [12288, 8]
    const int s_w13 = sob++;
    if (fp8) plan.add_mme(m_w13_, s_conv_f8_,   lw.mlp_w13.w,    s_gu_raw_, 0, s_mc0, B, s_w13);
    else     plan.add_mme(m_w13_, s_conv_bf16_, lw.mlp_w13.bf16, s_gu_raw_, 0, s_mc0, B, s_w13);

    // 13. Fused SwiGLU (I=6144) + Optional FP8 dequant + BF16/FP8 quant -> s_mlp_bf16_ / (s_mlp_f8_, s_mlp_sx_)
    const int s_sw = sob++;
    {
        std::array<DirectTpcTensor, 6> st = {
            t2(s_gu_raw_,   DType::BF16, 2u * I, B),
            t2(s_conv_sx_,  DType::F32,  1, B),
            t1(fp8 ? lw.mlp_w13.s_int : lw.post_norm, DType::F32, 2u * I),
            t2(s_mlp_bf16_, DType::BF16, I, B),
            t2(s_mlp_f8_,   DType::F8,   I, B),
            t2(s_mlp_sx_,   DType::F32,  1, B),
        };
        const uint32_t fl = fp8 ? (1u | 4u) : 2u;  // bit0=fold_dq, bit1=write_bf16, bit2=do_fp8
        std::array<uint32_t, 3> ss = {0u, 0u, fl};
        const uint64_t sw_isa = isa_v8_swiglu_lut_ ? isa_v8_swiglu_lut_ : isa_swiglu_;
        plan.add_tpc(sw_isa, st, ss, B, 8, s_w13, m_w13_.signal_count, s_sw);
    }

    // 14. mlp_w2 MME -> s_m_raw_ [2048, 8]
    const int s_w2 = sob++;
    if (fp8) plan.add_mme(m_w2_, s_mlp_f8_,   lw.mlp_w2.w,    s_m_raw_, 0, s_sw, B, s_w2);
    else     plan.add_mme(m_w2_, s_mlp_bf16_, lw.mlp_w2.bf16, s_m_raw_, 0, s_sw, B, s_w2);

    // 15. mlp_conv.finish (side=1, fused FP8 dequant of mlp_w2) [+ fused res_add + next_in_norm / final_norm!]
    //     When `fast_p3_ready_`: ALL 5 layers + Head fit in ONE SINGLE DirectPlan (zero p0->p1 chain barrier!)
    //     Otherwise: p0 covers L0..L2 (ends on li == 2); p1 covers L3..L4 + Head!
    const bool end_of_p0 = fast_p3_ready_ ? (end_plan_at_l4 && li == 4u) : (li == 2u);
    const int s_mc1 = end_of_p0 ? -1 : sob++;
    if (fast_p3_ready_) {
        const bool is_last_layer = (li == 4u);
        const uint64_t next_nw   = is_last_layer ? w_final_norm_ : layers_[li + 1u].in_norm;
        const uint64_t out_b_dst = is_last_layer ? d_h_final_    : s_x_bf16_;
        const bool do_f8_out     = is_last_layer && cfg_.use_fp8_lm_head;
        std::array<DirectTpcTensor, 12> ft = {
            t2(s_m_raw_,         DType::BF16, H, B),
            t2(s_coeffs_,        DType::BF16, DFlash2Dims::kConvProjDim, B),
            t3(lw.mlp_conv_base, DType::BF16, H, 2, 2),
            t2(s_mlp_sx_,        DType::F32,  1, B),
            t1(fp8 ? lw.mlp_w2.s_int : lw.post_norm, DType::F32, H),
            t2(d_h_res_,         DType::BF16, H, B),
            t1(next_nw,          DType::F32,  H),
            t2(d_h_res_,         DType::BF16, H, B),
            t2(out_b_dst,        DType::BF16, H, B),
            t2(s_h_final_f8_,    DType::F8,   H, B),
            t2(s_h_final_sx_,    DType::F32,  1, B),
            t1(d_dummy_,         DType::F32,  64),
        };
        const uint32_t fl = 0u | (fp8 ? 4u : 0u) | 8u | (do_f8_out ? 16u : 0u);  // mode=0 | fold_dq(4) | bf16(8) | fp8(16)
        std::array<uint32_t, 3> fs = {eps_u, invh_u, fl};
        plan.add_tpc(isa_conv_res_norm_, ft, fs, B, 8, s_w2, m_w2_.signal_count, s_mc1);
    } else {
        std::array<DirectTpcTensor, 10> ct = {
            t2(s_m_raw_,         DType::BF16, H, B),
            t2(s_coeffs_,        DType::BF16, DFlash2Dims::kConvProjDim, B),
            t3(lw.mlp_conv_base, DType::BF16, H, 2, 2),
            t2(s_mlp_sx_,        DType::F32,  1, B),
            t1(fp8 ? lw.mlp_w2.s_int : lw.post_norm, DType::F32, H),
            t1(d_dummy_,         DType::F32,  64),
            t2(s_m_conv_,        DType::BF16, H, B),
            t1(d_dummy_,         DType::F32,  64),
            t1(d_dummy_,         DType::F32,  64),
            t1(d_dummy_,         DType::F32,  64),
        };
        const uint32_t fl = 2u | (fp8 ? 4u : 0u) | 16u;
        std::array<uint32_t, 4> cs = {eps_u, invh_u, 1u /*side=1*/, fl};
        plan.add_tpc(isa_rmsnorm_conv_, ct, cs, B, 8, s_w2, m_w2_.signal_count, s_mc1);
    }

    prev_sob    = s_mc1;
    prev_target = B;
}

void Qwen4DFlash2Engine::build_draft_plans() {
    constexpr uint32_t H = DFlash2Dims::kHidden;
    constexpr uint32_t B = DFlash2Dims::kBlockSize;
    constexpr uint32_t D = DFlash2Dims::kDraftSteps;  // 7
    const uint32_t eps_u  = f32_bits(DFlash2Dims::kRmsNormEps);
    const uint32_t invh_u = f32_bits(1.0f / float(H));

    auto build_pair = [&](bool use_split,
                          uint32_t mme_swa_W,
                          std::unique_ptr<DirectPlan>& p0_out,
                          std::unique_ptr<DirectPlan>& p1_out) {
        const bool single_plan = fast_p3_ready_;
        const uint32_t p0_end_li = single_plan ? 5u : 3u;

        // ---- Part 0: Embed Gather (+ fused L0 in_norm when P3) + Layers 0..p0_end_li-1 [+ Head if single_plan!] ----
        p0_out = std::make_unique<DirectPlan>(rt_);
        if (cfg_.max_slots > 1u) p0_out->set_host_code(true);
        int sob = 0;
        int prev_sob = -1;
        uint32_t prev_target = 0;
        {
            const int s_emb = sob++;
            if (fast_p3_ready_) {
                // P3 Mode 1: Fused Embed Gather + L0 Unshifted in_norm -> d_h_res_ (SRAM), s_x_bf16_ (SRAM)
                std::array<DirectTpcTensor, 12> et = {
                    t2(cfg_.external_embed_tokens_bf16, DType::BF16, H, DFlash2Dims::kVocab),
                    t1(d_block_ids_,      DType::I32,  B),
                    t1(d_dummy_,          DType::F32,  64),
                    t1(d_dummy_,          DType::F32,  64),
                    t1(d_dummy_,          DType::F32,  64),
                    t1(d_dummy_,          DType::F32,  64),
                    t1(layers_[0].in_norm, DType::F32, H),
                    t2(d_h_res_,          DType::BF16, H, B),
                    t2(s_x_bf16_,         DType::BF16, H, B),
                    t1(d_dummy_,          DType::F32,  64),
                    t1(d_dummy_,          DType::F32,  64),
                    t1(d_dummy_,          DType::F32,  64),
                };
                std::array<uint32_t, 3> es = {eps_u, invh_u, 1u | 8u};  // mode=1 (embed+norm) | write_bf16(8)
                p0_out->add_tpc(isa_conv_res_norm_, et, es, B, 8, -1, 0, s_emb);
            } else {
                // Stage 0: Embed gather (embed_tokens [2048, V], block_ids [8] -> d_h_res_ [2048, 8])
                std::array<DirectTpcTensor, 10> et = {
                    t2(cfg_.external_embed_tokens_bf16, DType::BF16, H, DFlash2Dims::kVocab),
                    t1(d_block_ids_, DType::I32,  B),
                    t1(d_dummy_,     DType::F32,  64),
                    t1(d_dummy_,     DType::F32,  64),
                    t1(d_dummy_,     DType::F32,  64),
                    t2(d_h_res_,     DType::BF16, H, B),
                    t1(d_dummy_,     DType::F32,  64),
                    t1(d_dummy_,     DType::F32,  64),
                    t1(d_dummy_,     DType::F32,  64),
                    t1(d_dummy_,     DType::F32,  64),
                };
                std::array<uint32_t, 4> es = {0u, 0u, 0u, 3u};  // Mode 3: embed gather
                p0_out->add_tpc(isa_rmsnorm_conv_, et, es, B, 8, -1, 0, s_emb);
            }

            prev_sob = s_emb;
            prev_target = B;
            for (uint32_t li = 0; li < p0_end_li; ++li) {
                append_layer_stages(*p0_out, li, use_split, mme_swa_W, sob, prev_sob, prev_target);
            }
            if (!single_plan) {
                p0_out->prepare();
                plan_bound_slot_[p0_out.get()] = 0u;
            }
        }

        // ---- Head (appended directly to p0_out when single_plan, else in p1_out after L3..L4!) ----
        DirectPlan* head_plan = nullptr;
        if (single_plan) {
            p1_out.reset();
            head_plan = p0_out.get();
        } else {
            p1_out = std::make_unique<DirectPlan>(rt_);
            if (cfg_.max_slots > 1u) p1_out->set_host_code(true);
            head_plan = p1_out.get();
            sob = 0;
            prev_sob = -1;
            prev_target = 0;
            for (uint32_t li = p0_end_li; li < 5u; ++li) {
                append_layer_stages(*head_plan, li, use_split, mme_swa_W, sob, prev_sob, prev_target);
            }
        }
        {
            int s_fn = prev_sob;
            if (!fast_p3_ready_) {
                // Legacy unfused Final residual add + Unshifted df.norm
                s_fn = sob++;
                std::array<DirectTpcTensor, 10> nt = {
                    t2(s_m_conv_,     DType::BF16, H, B),
                    t2(d_h_res_,      DType::BF16, H, B),
                    t1(w_final_norm_, DType::F32,  H),
                    t1(d_dummy_,      DType::F32,  64),
                    t1(d_dummy_,      DType::F32,  64),
                    t2(d_h_res_,      DType::BF16, H, B),
                    t2(d_h_final_,    DType::BF16, H, B),
                    t2(s_h_final_f8_, DType::F8,   H, B),
                    t2(s_h_final_sx_, DType::F32,  1, B),
                    t1(d_dummy_,      DType::F32,  64),
                };
                const uint32_t fl = 0u | 8u | 16u | (cfg_.use_fp8_lm_head ? 32u : 0u);
                std::array<uint32_t, 4> ns = {eps_u, invh_u, 0u, fl};
                head_plan->add_tpc(isa_rmsnorm_conv_, nt, ns, B, 8, prev_sob, prev_target, s_fn);
            }

            if (fast_p3_ready_ && lm_tiled_ready_) {
                // P3 4-Stage Pipelined LM Head (`df_lm_t62080`, 4 x 62,080 = 248,320) || Fast 1-Level Top-16
                // + Selector Hidden Proj overlapped in MME FIFO behind Tile 3 while Tile 3 Top-16 runs on TPCs!
                constexpr uint64_t kTileV = 62080ull;
                constexpr uint64_t kLogitTileBytes = kTileV * uint64_t(D) * 2ull;  // 869,120 B (exact 256B aligned)
                int s_lm[4] = {sob++, sob++, sob++, sob++};
                const int s_tk_all = sob++;

                // Queue 4 contiguous MME LM-head tiles + m_sel_proj_ in FIFO order (zero MME bubble!)
                for (uint32_t t = 0; t < 4u; ++t) {
                    const uint64_t log_dst = s_logits_ + uint64_t(t) * kLogitTileBytes;
                    const int w_sob = (t == 0u) ? s_fn : -1;
                    const uint32_t w_tgt = (t == 0u) ? B : 0u;
                    if (cfg_.use_fp8_lm_head) {
                        const uint64_t w_t = cfg_.external_lm_head_f8_w + uint64_t(t) * kTileV * uint64_t(H);
                        head_plan->add_mme(m_lm_t62080_, s_h_final_f8_ + uint64_t(H), w_t, log_dst,
                                           0, w_sob, w_tgt, s_lm[t]);
                    } else {
                        const uint64_t w_t = cfg_.external_lm_head_bf16 + uint64_t(t) * kTileV * uint64_t(H) * 2ull;
                        head_plan->add_mme(m_lm_t62080_, d_h_final_ + uint64_t(H) * 2ull, w_t, log_dst,
                                           0, w_sob, w_tgt, s_lm[t]);
                    }
                }
                // Selector hidden_proj runs immediately after Tile 3 MME, 100% hidden under Tile 3 Top-16 TPCs!
                head_plan->add_mme(m_sel_proj_, d_h_final_ + uint64_t(H) * 2ull, w_sel_hproj_, d_out_sel_h_,
                                   0, -1, 0u, s_tk_all);

                // 4 overlapped Top-16 Stage 1 tiles (6 parts x 7 rows = 42 items on 24 TPCs; Tiles 0..2 100% hidden!)
                const uint32_t tk_fl = cfg_.use_fp8_lm_head ? 2u : 0u;
                for (uint32_t t = 0; t < 4u; ++t) {
                    const uint64_t log_src = s_logits_ + uint64_t(t) * kLogitTileBytes;
                    const uint64_t sw_src  = cfg_.use_fp8_lm_head
                        ? (cfg_.external_lm_head_f8_s_int + uint64_t(t) * kTileV * 4ull)
                        : w_final_norm_;
                    std::array<DirectTpcTensor, 6> t1_arr = {
                        t2(log_src,       DType::BF16, uint32_t(kTileV), D),
                        t2(s_h_final_sx_, DType::F32,  1, B),
                        t1(sw_src,        DType::F32,  uint32_t(kTileV)),
                        t3(s_part_vals_,  DType::I32,  64, 24, D),
                        t3(s_part_ids_,   DType::I32,  64, 24, D),
                        t1(d_dummy_,      DType::F32,  64),
                    };
                    const uint32_t p0_sr = uint32_t(t * kTileV);
                    const uint32_t p1_sr = (6u << 16) | ((t * 6u) << 8) | 1u;
                    std::array<uint32_t, 3> s1_arr = {p0_sr, p1_sr, tk_fl};
                    head_plan->add_tpc(isa_topk16_fast_, t1_arr, s1_arr, D * 6u, 24,
                                       s_lm[t], m_lm_t62080_.signal_count, s_tk_all);
                }

                // Pure-VPU 6-Vector Top-16 Stage 2 Merge (7 TPCs, ~4.9 us!) -> waits on all 4 tiles + sel_proj!
                {
                    std::array<DirectTpcTensor, 6> t2_arr = {
                        t3(s_part_vals_,     DType::F32, 64, 24, D),
                        t3(s_part_ids_,      DType::I32, 64, 24, D),
                        t1(d_dummy_,         DType::F32, 64),
                        t2(d_out_cand_vals_, DType::F32, 16, D),
                        t2(d_out_cand_ids_,  DType::I32, 16, D),
                        t1(d_dummy_,         DType::F32, 64),
                    };
                    std::array<uint32_t, 3> s2_arr = {24u, 0u, 1u};
                    const uint32_t wait_tot = 4u * 24u + m_sel_proj_.signal_count;
                    head_plan->add_tpc(isa_topk16_fast_, t2_arr, s2_arr, D, 7, s_tk_all, wait_tot, -1);
                }
            } else {
                // Fallback non-tiled head (still removes s_sel -> s_lm serialization and uses fast VPU Top-16 if loaded!)
                const int s_lm = sob++;
                const int s_tk1 = sob++;
                if (cfg_.use_fp8_lm_head) {
                    head_plan->add_mme(m_lm_full_, s_h_final_f8_ + uint64_t(H), cfg_.external_lm_head_f8_w, s_logits_,
                                       0, s_fn, B, s_lm);
                } else {
                    head_plan->add_mme(m_lm_full_, d_h_final_ + uint64_t(H) * 2ull, cfg_.external_lm_head_bf16, s_logits_,
                                       0, s_fn, B, s_lm);
                }
                head_plan->add_mme(m_sel_proj_, d_h_final_ + uint64_t(H) * 2ull, w_sel_hproj_, d_out_sel_h_,
                                   0, -1, 0u, s_tk1);

                const uint64_t tk_isa = fast_p3_ready_ ? isa_topk16_fast_ : isa_topk16_;
                {
                    std::array<DirectTpcTensor, 6> t1_arr = {
                        t2(s_logits_,     DType::BF16, DFlash2Dims::kVocab, D),
                        t2(s_h_final_sx_, DType::F32,  1, B),
                        t1(cfg_.use_fp8_lm_head ? cfg_.external_lm_head_f8_s_int : w_final_norm_,
                           DType::F32, DFlash2Dims::kVocab),
                        t3(s_part_vals_,  DType::I32,  64, 24, D),
                        t3(s_part_ids_,   DType::I32,  64, 24, D),
                        t1(d_dummy_,      DType::F32,  64),
                    };
                    const uint32_t p1_sr = (24u << 16) | 1u;
                    const uint32_t fl = cfg_.use_fp8_lm_head ? 2u : 0u;
                    std::array<uint32_t, 3> s1_arr = {0u, p1_sr, fl};
                    head_plan->add_tpc(tk_isa, t1_arr, s1_arr, D * 24u, 24, s_lm, m_lm_full_.signal_count, s_tk1);
                }
                {
                    std::array<DirectTpcTensor, 6> t2_arr = {
                        t3(s_part_vals_,     DType::F32, 64, 24, D),
                        t3(s_part_ids_,      DType::I32, 64, 24, D),
                        t1(d_dummy_,         DType::F32, 64),
                        t2(d_out_cand_vals_, DType::F32, 16, D),
                        t2(d_out_cand_ids_,  DType::I32, 16, D),
                        t1(d_dummy_,         DType::F32, 64),
                    };
                    std::array<uint32_t, 3> s2_arr = {24u, 0u, 1u};
                    head_plan->add_tpc(tk_isa, t2_arr, s2_arr, D, 7, s_tk1, 24u + m_sel_proj_.signal_count, -1);
                }
            }
            head_plan->prepare();
            plan_bound_slot_[head_plan] = 0u;
        }
    };

    build_pair(false, 0u, plan_draft_direct_p0_, plan_draft_direct_p1_);
    if (mme_swa_ready_) {
        if (mme_swa_b2_ready_) {
            build_pair(false, 256u, plan_draft_mme256_p0_, plan_draft_mme256_p1_);
        }
        build_pair(false, 512u,  plan_draft_mme512_p0_,  plan_draft_mme512_p1_);
        build_pair(false, 1024u, plan_draft_mme1024_p0_, plan_draft_mme1024_p1_);
        build_pair(false, 2048u, plan_draft_mme2048_p0_, plan_draft_mme2048_p1_);
    } else {
        build_pair(true, 0u, plan_draft_split_p0_, plan_draft_split_p1_);
    }
}

void Qwen4DFlash2Engine::attach_deferred_commit(uint64_t commit_key,
                                                uint32_t commit_B,
                                                CommitEmitFn emit_fn,
                                                std::function<void()> flush_fn) {
    if (deferred_commit_active_) {
        flush_deferred_commit();
    }
    deferred_commit_active_ = true;
    deferred_commit_key_    = commit_key;
    deferred_commit_B_      = commit_B;
    deferred_commit_emit_   = std::move(emit_fn);
    deferred_commit_flush_  = std::move(flush_fn);
}

void Qwen4DFlash2Engine::flush_deferred_commit() {
    if (!deferred_commit_active_) return;
    auto fn = std::move(deferred_commit_flush_);
    deferred_commit_active_ = false;
    deferred_commit_key_    = 0;
    deferred_commit_B_      = 0;
    deferred_commit_emit_   = {};
    deferred_commit_flush_  = {};
    if (fn) fn();
}

ep4_direct::DirectPlan* Qwen4DFlash2Engine::get_or_build_c1_body_plan(bool use_split_attn, uint32_t mme_swa_W) {
    const uint64_t key = (use_split_attn ? (1ull << 32) : 0ull) | uint64_t(mme_swa_W);
    auto it = c1_body_plans_.find(key);
    if (it != c1_body_plans_.end()) return it->second.get();

    constexpr uint32_t H = DFlash2Dims::kHidden;
    constexpr uint32_t B = DFlash2Dims::kBlockSize;
    const uint32_t eps_u  = f32_bits(DFlash2Dims::kRmsNormEps);
    const uint32_t invh_u = f32_bits(1.0f / float(H));

    auto p0 = std::make_unique<DirectPlan>(rt_);
    if (cfg_.max_slots > 1u) p0->set_host_code(true);
    int sob = 0;
    const int s_emb = sob++;
    {
        std::array<DirectTpcTensor, 12> et = {
            t2(cfg_.external_embed_tokens_bf16, DType::BF16, H, DFlash2Dims::kVocab),
            t1(d_block_ids_,       DType::I32,  B),
            t1(d_dummy_,           DType::F32,  64),
            t1(d_dummy_,           DType::F32,  64),
            t1(d_dummy_,           DType::F32,  64),
            t1(d_dummy_,           DType::F32,  64),
            t1(layers_[0].in_norm, DType::F32,  H),
            t2(d_h_res_,           DType::BF16, H, B),
            t2(s_x_bf16_,          DType::BF16, H, B),
            t1(d_dummy_,           DType::F32,  64),
            t1(d_dummy_,           DType::F32,  64),
            t1(d_dummy_,           DType::F32,  64),
        };
        std::array<uint32_t, 3> es = {eps_u, invh_u, 1u | 8u};
        p0->add_tpc(isa_conv_res_norm_, et, es, B, 8, -1, 0, s_emb);
    }
    int prev_sob = s_emb;
    uint32_t prev_target = B;
    for (uint32_t li = 0u; li < 5u; ++li) {
        append_layer_stages(*p0, li, use_split_attn, mme_swa_W, sob, prev_sob, prev_target, /*end_plan_at_l4=*/true);
    }
    p0->prepare();
    plan_bound_slot_[p0.get()] = 0u;
    auto* raw = p0.get();
    c1_body_plans_.emplace(key, std::move(p0));
    return raw;
}

ep4_direct::DirectPlan* Qwen4DFlash2Engine::get_or_build_c1_head_commit_plan(
    uint64_t commit_key, const CommitEmitFn& emit_fn) {
    auto it = c1_head_commit_plans_.find(commit_key);
    if (it != c1_head_commit_plans_.end()) return it->second.get();

    constexpr uint32_t H = DFlash2Dims::kHidden;
    constexpr uint32_t B = DFlash2Dims::kBlockSize;
    constexpr uint32_t D = DFlash2Dims::kDraftSteps;
    auto hp = std::make_unique<DirectPlan>(rt_);
    int sob = 0;

    if (fast_p3_ready_ && lm_tiled_ready_) {
        constexpr uint64_t kTileV = 62080ull;
        constexpr uint64_t kLogitTileBytes = kTileV * uint64_t(D) * 2ull;
        int s_lm[4] = {sob++, sob++, sob++, sob++};
        const int s_tk_all = sob++;

        // Queue 4 contiguous MME LM-head tiles + m_sel_proj_ starting immediately at t=0!
        for (uint32_t t = 0; t < 4u; ++t) {
            const uint64_t log_dst = s_logits_ + uint64_t(t) * kLogitTileBytes;
            if (cfg_.use_fp8_lm_head) {
                const uint64_t w_t = cfg_.external_lm_head_f8_w + uint64_t(t) * kTileV * uint64_t(H);
                hp->add_mme(m_lm_t62080_, s_h_final_f8_ + uint64_t(H), w_t, log_dst, 0, -1, 0u, s_lm[t]);
            } else {
                const uint64_t w_t = cfg_.external_lm_head_bf16 + uint64_t(t) * kTileV * uint64_t(H) * 2ull;
                hp->add_mme(m_lm_t62080_, d_h_final_ + uint64_t(H) * 2ull, w_t, log_dst, 0, -1, 0u, s_lm[t]);
            }
        }
        hp->add_mme(m_sel_proj_, d_h_final_ + uint64_t(H) * 2ull, w_sel_hproj_, d_out_sel_h_, 0, -1, 0u, s_tk_all);

        const int cmode = df_v8_commit_mode();
        if (cmode == 0) {
            emit_fn(*hp, sob);
        }

        // 4 Top-16 Stage 1 tiles (queued BEFORE emit_fn in V8 so Tiles 0..2 overlap 100% behind LM_1..3!)
        const uint32_t tk_fl = cfg_.use_fp8_lm_head ? 2u : 0u;
        for (uint32_t t = 0; t < 4u; ++t) {
            const uint64_t log_src = s_logits_ + uint64_t(t) * kLogitTileBytes;
            const uint64_t sw_src  = cfg_.use_fp8_lm_head
                ? (cfg_.external_lm_head_f8_s_int + uint64_t(t) * kTileV * 4ull)
                : w_final_norm_;
            std::array<DirectTpcTensor, 6> t1_arr = {
                t2(log_src,       DType::BF16, uint32_t(kTileV), D),
                t2(s_h_final_sx_, DType::F32,  1, B),
                t1(sw_src,        DType::F32,  uint32_t(kTileV)),
                t3(s_part_vals_,  DType::I32,  64, 24, D),
                t3(s_part_ids_,   DType::I32,  64, 24, D),
                t1(d_dummy_,      DType::F32,  64),
            };
            const uint32_t p0_sr = uint32_t(t * kTileV);
            const uint32_t p1_sr = (6u << 16) | ((t * 6u) << 8) | 1u;
            std::array<uint32_t, 3> s1_arr = {p0_sr, p1_sr, tk_fl};
            hp->add_tpc(isa_topk16_fast_, t1_arr, s1_arr, D * 6u, 24,
                        s_lm[t], m_lm_t62080_.signal_count, s_tk_all);
        }
        {
            std::array<DirectTpcTensor, 6> t2_arr = {
                t3(s_part_vals_,     DType::F32, 64, 24, D),
                t3(s_part_ids_,      DType::I32, 64, 24, D),
                t1(d_dummy_,         DType::F32, 64),
                t2(d_out_cand_vals_, DType::F32, 16, D),
                t2(d_out_cand_ids_,  DType::I32, 16, D),
                t1(d_dummy_,         DType::F32, 64),
            };
            std::array<uint32_t, 3> s2_arr = {24u, 0u, 1u};
            const uint32_t wait_tot = 4u * 24u + m_sel_proj_.signal_count;
            hp->add_tpc(isa_topk16_fast_, t2_arr, s2_arr, D, 7, s_tk_all, wait_tot, -1);
        }
        if (cmode != 0) {
            emit_fn(*hp, sob);
        }
    } else {
        const int s_lm  = sob++;
        const int s_tk1 = sob++;
        if (cfg_.use_fp8_lm_head) {
            hp->add_mme(m_lm_full_, s_h_final_f8_ + uint64_t(H), cfg_.external_lm_head_f8_w, s_logits_, 0, -1, 0u, s_lm);
        } else {
            hp->add_mme(m_lm_full_, d_h_final_ + uint64_t(H) * 2ull, cfg_.external_lm_head_bf16, s_logits_, 0, -1, 0u, s_lm);
        }
        hp->add_mme(m_sel_proj_, d_h_final_ + uint64_t(H) * 2ull, w_sel_hproj_, d_out_sel_h_, 0, -1, 0u, s_tk1);
        emit_fn(*hp, sob);
        const uint64_t tk_isa = fast_p3_ready_ ? isa_topk16_fast_ : isa_topk16_;
        {
            std::array<DirectTpcTensor, 6> t1_arr = {
                t2(s_logits_,     DType::BF16, DFlash2Dims::kVocab, D),
                t2(s_h_final_sx_, DType::F32,  1, B),
                t1(cfg_.use_fp8_lm_head ? cfg_.external_lm_head_f8_s_int : w_final_norm_,
                   DType::F32, DFlash2Dims::kVocab),
                t3(s_part_vals_,  DType::I32,  64, 24, D),
                t3(s_part_ids_,   DType::I32,  64, 24, D),
                t1(d_dummy_,      DType::F32,  64),
            };
            const uint32_t p1_sr = (24u << 16) | 1u;
            const uint32_t fl = cfg_.use_fp8_lm_head ? 2u : 0u;
            std::array<uint32_t, 3> s1_arr = {0u, p1_sr, fl};
            hp->add_tpc(tk_isa, t1_arr, s1_arr, D * 24u, 24, s_lm, m_lm_full_.signal_count, s_tk1);
        }
        {
            std::array<DirectTpcTensor, 6> t2_arr = {
                t3(s_part_vals_,     DType::F32, 64, 24, D),
                t3(s_part_ids_,      DType::I32, 64, 24, D),
                t1(d_dummy_,         DType::F32, 64),
                t2(d_out_cand_vals_, DType::F32, 16, D),
                t2(d_out_cand_ids_,  DType::I32, 16, D),
                t1(d_dummy_,         DType::F32, 64),
            };
            std::array<uint32_t, 3> s2_arr = {24u, 0u, 1u};
            hp->add_tpc(tk_isa, t2_arr, s2_arr, D, 7, s_tk1, 24u + m_sel_proj_.signal_count, -1);
        }
    }
    hp->prepare();
    auto* raw = hp.get();
    c1_head_commit_plans_.emplace(commit_key, std::move(hp));
    return raw;
}

ep4_direct::DirectPlan* Qwen4DFlash2Engine::get_or_build_batch_commit_only_plan(
    uint64_t commit_key, const CommitEmitFn& emit_fn) {
    auto it = batch_commit_only_plans_.find(commit_key);
    if (it != batch_commit_only_plans_.end()) return it->second.get();
    auto cp = std::make_unique<DirectPlan>(rt_);
    emit_fn(*cp, 0);
    cp->prepare();
    auto* raw = cp.get();
    batch_commit_only_plans_.emplace(commit_key, std::move(cp));
    return raw;
}

ep4_direct::DirectPlan* Qwen4DFlash2Engine::get_or_build_batch_head_plan(uint32_t B, uint32_t blk_sz) {
    const uint64_t key = (uint64_t(blk_sz) << 16) | uint64_t(B);
    auto it = batch_head_plans_.find(key);
    if (it != batch_head_plans_.end()) return it->second.get();
    return get_or_build_batch_head_commit_plan(B, blk_sz, 0ull, CommitEmitFn{}, /*commit_mode=*/-1);
}

ep4_direct::DirectPlan* Qwen4DFlash2Engine::get_or_build_batch_head_commit_plan(
    uint32_t B, uint32_t blk_sz, uint64_t commit_key, const CommitEmitFn& emit_fn, int commit_mode) {
    const bool has_commit = (commit_mode >= 0 && bool(emit_fn));
    const uint64_t key = has_commit
        ? ((uint64_t(commit_mode & 3) << 56) | (uint64_t(blk_sz) << 52) | (uint64_t(B) << 44) |
           (commit_key & 0x00000FFFFFFFFFFFull))
        : ((uint64_t(blk_sz) << 16) | uint64_t(B));
    if (has_commit) {
        auto it = batch_head_commit_plans_.find(key);
        if (it != batch_head_commit_plans_.end()) return it->second.get();
    } else {
        auto it = batch_head_plans_.find(key);
        if (it != batch_head_plans_.end()) return it->second.get();
    }

    const auto& v4 = df_v4_state(this);
    const bool use_v4 = v4.ready;
    const bool use_v4_tk = use_v4 && ((v4.mask & 4u) != 0u);
    const uint32_t D = blk_sz - 1u;  // 3 for BLK=4, 7 for BLK=8
    constexpr uint32_t V = DFlash2Dims::kVocab;
    constexpr uint64_t H = DFlash2Dims::kHidden;
    const uint32_t tot_rows = B * D;
    const bool compacted = v8_batch_ready_;  // L4 wrote exact compacted `tot_rows` (no anchor rows!)
    const uint32_t R_in = compacted ? tot_rows : (B * blk_sz);
    const uint32_t R_head = pick_head_mme_R(R_in, m_sel_proj_b_);
    const auto& m_sel = m_sel_proj_b_.at(R_head);
    const bool use_hbm_ecb = []() {
        const char* ev = std::getenv("QWEN4_DF_BATCH_HBM_ECB");
        return (!ev || !ev[0]) ? true : (std::atoi(ev) != 0);
    }();
    static const bool v7_tiled_lm_en = []() {
        const char* ev = std::getenv("QWEN4_DEC_V7_DF_TILED_LM");
        return (!ev || !ev[0]) ? true : (std::atoi(ev) != 0);
    }();
    const bool use_v7_tiled_lm = use_v4_tk && lm_tiled_batch_ready_ && v7_tiled_lm_en &&
                                 (m_lm_t62080_b_.find(R_head) != m_lm_t62080_b_.end());

    auto hp = std::make_unique<DirectPlan>(rt_);
    if (!use_hbm_ecb) hp->set_host_code(true);
    int sob = 0;

    const uint32_t tk_fl = cfg_.use_fp8_lm_head ? 2u : 0u;
    if (use_v7_tiled_lm) {
        // DFlash2 V8: 4-Tile Full-SRAM Batched LM-Head (4-bank zero-barrier for R_head <= 56; 2-bank ping-pong for 64..112!)
        constexpr uint64_t kTileV = 62080ull;
        const auto& m_lm_t = m_lm_t62080_b_.at(R_head);
        const uint64_t tile_bytes = uint64_t(R_head) * kTileV * 2ull;
        const uint64_t sram_tile_base = rt_.sram_base() + 0x10000ull;
        const uint64_t avail_sram = sb_h_final_ - sram_tile_base;
        const bool fit_4bank = (4ull * tile_bytes <= avail_sram);
        const bool fit_2bank = (2ull * tile_bytes <= avail_sram);
        if (!fit_2bank) {
            throw std::runtime_error("Qwen4DFlash2Engine: 2-bank SRAM LM-head exceeds sb_h_final_ for R_head=" +
                                     std::to_string(R_head));
        }

        int s_lm[4] = {sob++, sob++, sob++, sob++};
        int s_tk_bank[2] = {-1, -1};
        if (!fit_4bank) {
            s_tk_bank[0] = sob++;
            s_tk_bank[1] = sob++;
        }
        const int s_tk_all = sob++;
        const uint32_t work_tile = 6u * tot_rows;
        const uint32_t tpcs_tile = std::min(24u, work_tile);

        auto emit_lm_tile = [&](uint32_t t, int w_sob, uint32_t w_tgt) {
            const uint32_t bank = fit_4bank ? t : (t & 1u);
            const uint64_t log_dst = sram_tile_base + uint64_t(bank) * tile_bytes;
            if (cfg_.use_fp8_lm_head) {
                const uint64_t w_t = cfg_.external_lm_head_f8_w + uint64_t(t) * kTileV * H;
                hp->add_mme(m_lm_t, sb_h_final_f8_, w_t, log_dst, 0, w_sob, w_tgt, s_lm[t]);
            } else {
                const uint64_t w_t = cfg_.external_lm_head_bf16 + uint64_t(t) * kTileV * H * 2ull;
                hp->add_mme(m_lm_t, sb_h_final_, w_t, log_dst, 0, w_sob, w_tgt, s_lm[t]);
            }
        };
        auto emit_tk_tile = [&](uint32_t t, int sig_s) {
            const uint32_t bank = fit_4bank ? t : (t & 1u);
            const uint64_t log_src = sram_tile_base + uint64_t(bank) * tile_bytes;
            const uint64_t sw_src  = cfg_.use_fp8_lm_head
                ? (cfg_.external_lm_head_f8_s_int + uint64_t(t) * kTileV * 4ull)
                : w_final_norm_;
            std::array<DirectTpcTensor, 6> t1_arr = {
                t2(log_src,        DType::BF16, uint32_t(kTileV), R_in),
                t2(sb_h_final_sx_, DType::F32,  1, R_in),
                t1(sw_src,         DType::F32,  uint32_t(kTileV)),
                t3(sb_part_vals_,  DType::I32,  64, 24, tot_rows),
                t3(sb_part_ids_,   DType::I32,  64, 24, tot_rows),
                t1(d_dummy_,       DType::I32,  1024),
            };
            const uint32_t p1 = compacted
                ? (((t * 6u) << 24) | (6u << 16))
                : (((t * 6u) << 24) | (6u << 16) | (blk_sz << 8) | 1u);
            const uint32_t fl = tk_fl | (t << 2);
            std::array<uint32_t, 3> s1_arr = {tot_rows, p1, fl};
            hp->add_tpc(v4.isa_tk_batch, t1_arr, s1_arr, work_tile, tpcs_tile,
                        s_lm[t], m_lm_t.signal_count, sig_s);
        };

        if (fit_4bank) {
            for (uint32_t t = 0u; t < 4u; ++t) emit_lm_tile(t, -1, 0u);
            hp->add_mme(m_sel, sb_h_final_, w_sel_hproj_, d_batch_sel_h_, 0, -1, 0u, s_tk_all);
            if (has_commit && commit_mode == 0) emit_fn(*hp, sob);
            for (uint32_t t = 0u; t < 4u; ++t) emit_tk_tile(t, s_tk_all);
            const uint32_t wait_tk2 = 4u * tpcs_tile + m_sel.signal_count;
            std::array<DirectTpcTensor, 6> t2_arr = {
                t3(sb_part_vals_,      DType::F32, 64, 24, tot_rows),
                t3(sb_part_ids_,       DType::F32, 64, 24, tot_rows),
                t1(d_dummy_,           DType::F32, 64),
                t2(d_batch_cand_vals_, DType::F32, 16, tot_rows),
                t2(d_batch_cand_ids_,  DType::I32, 16, tot_rows),
                t1(d_dummy_,           DType::F32, 64),
            };
            std::array<uint32_t, 3> s2_arr = {24u, 0u, 1u};
            hp->add_tpc(v4.isa_tk_batch, t2_arr, s2_arr, tot_rows, std::min(24u, tot_rows), s_tk_all, wait_tk2, -1);
            if (has_commit && commit_mode == 1) emit_fn(*hp, sob);
        } else {
            // 2-bank ping-pong SRAM LM-head (covers B=9..16 BLK=8, R_head=64..112 in full SRAM!)
            // Emit in DAG dependency order so DirectPlan SOB validation sees tk_tile(0/1) before lm_tile(2/3).
            emit_lm_tile(0u, -1, 0u);
            emit_lm_tile(1u, -1, 0u);
            if (has_commit && commit_mode == 0) emit_fn(*hp, sob);
            emit_tk_tile(0u, s_tk_bank[0]);
            emit_tk_tile(1u, s_tk_bank[1]);
            emit_lm_tile(2u, s_tk_bank[0], tpcs_tile);
            emit_lm_tile(3u, s_tk_bank[1], tpcs_tile);
            hp->add_mme(m_sel, sb_h_final_, w_sel_hproj_, d_batch_sel_h_, 0, -1, 0u, s_tk_all);
            emit_tk_tile(2u, s_tk_all);
            emit_tk_tile(3u, s_tk_all);
            const uint32_t wait_tk2 = 2u * tpcs_tile + m_sel.signal_count;
            std::array<DirectTpcTensor, 6> t2_arr = {
                t3(sb_part_vals_,      DType::F32, 64, 24, tot_rows),
                t3(sb_part_ids_,       DType::F32, 64, 24, tot_rows),
                t1(d_dummy_,           DType::F32, 64),
                t2(d_batch_cand_vals_, DType::F32, 16, tot_rows),
                t2(d_batch_cand_ids_,  DType::I32, 16, tot_rows),
                t1(d_dummy_,           DType::F32, 64),
            };
            std::array<uint32_t, 3> s2_arr = {24u, 0u, 1u};
            hp->add_tpc(v4.isa_tk_batch, t2_arr, s2_arr, tot_rows, std::min(24u, tot_rows), s_tk_all, wait_tk2, -1);
            if (has_commit && commit_mode == 1) emit_fn(*hp, sob);
        }
    } else {
        const auto& m_lm = m_lm_full_b_.at(R_head);
        const int s_lm  = sob++;
        const int s_tk1 = sob++;

        if (cfg_.use_fp8_lm_head) {
            hp->add_mme(m_lm, sb_h_final_f8_, cfg_.external_lm_head_f8_w, d_batch_logits_, 0, -1, 0u, s_lm);
        } else {
            hp->add_mme(m_lm, sb_h_final_, cfg_.external_lm_head_bf16, d_batch_logits_, 0, -1, 0u, s_lm);
        }
        hp->add_mme(m_sel, sb_h_final_, w_sel_hproj_, d_batch_sel_h_, 0, -1, 0u, s_tk1);
        if (has_commit && commit_mode == 0) emit_fn(*hp, sob);

        if (use_v4_tk) {
            std::array<DirectTpcTensor, 6> t1_arr = {
                t2(d_batch_logits_, DType::BF16, V, R_in),
                t2(sb_h_final_sx_,  DType::F32,  1, R_in),
                t1(cfg_.use_fp8_lm_head ? cfg_.external_lm_head_f8_s_int : w_final_norm_, DType::F32, V),
                t3(sb_part_vals_,   DType::I32,  64, 24, tot_rows),
                t3(sb_part_ids_,    DType::I32,  64, 24, tot_rows),
                t1(d_dummy_,        DType::I32,  1024),
            };
            const uint32_t p1 = compacted ? 0u : ((blk_sz << 8) | 1u);
            std::array<uint32_t, 3> s1_arr = {tot_rows, p1, tk_fl};
            hp->add_tpc(v4.isa_tk_batch, t1_arr, s1_arr, 24u * tot_rows, 24u, s_lm, m_lm.signal_count, s_tk1);

            const uint32_t wait_tk2 = 24u + m_sel.signal_count;
            std::array<DirectTpcTensor, 6> t2_arr = {
                t3(sb_part_vals_,      DType::F32, 64, 24, tot_rows),
                t3(sb_part_ids_,       DType::F32, 64, 24, tot_rows),
                t1(d_dummy_,           DType::F32, 64),
                t2(d_batch_cand_vals_, DType::F32, 16, tot_rows),
                t2(d_batch_cand_ids_,  DType::I32, 16, tot_rows),
                t1(d_dummy_,           DType::F32, 64),
            };
            std::array<uint32_t, 3> s2_arr = {24u, 0u, 1u};
            hp->add_tpc(v4.isa_tk_batch, t2_arr, s2_arr, tot_rows, std::min(24u, tot_rows), s_tk1, wait_tk2, -1);
        } else {
            const uint64_t kPartBytes = uint64_t(D) * 24ull * 64ull * 4ull;
            const uint32_t p1_sr = (24u << 16) | 1u;
            for (uint32_t bi = 0u; bi < B; ++bi) {
                const uint64_t log_b = d_batch_logits_ + uint64_t(bi * blk_sz + 1u) * uint64_t(V) * 2ull;
                const uint64_t sx_b  = sb_h_final_sx_ + uint64_t(bi) * (use_v4 ? (uint64_t(blk_sz) * 4ull) : 256ull);
                std::array<DirectTpcTensor, 6> t1_arr = {
                    t2(log_b,                                     DType::BF16, V, D),
                    t2(sx_b,                                      DType::F32,  1, blk_sz),
                    t1(cfg_.use_fp8_lm_head ? cfg_.external_lm_head_f8_s_int : w_final_norm_, DType::F32, V),
                    t3(sb_part_vals_ + uint64_t(bi) * kPartBytes, DType::I32, 64, 24, D),
                    t3(sb_part_ids_  + uint64_t(bi) * kPartBytes, DType::I32, 64, 24, D),
                    t1(d_dummy_,                                  DType::F32, 64),
                };
                std::array<uint32_t, 3> s1_arr = {0u, p1_sr, tk_fl};
                hp->add_tpc(isa_topk16_fast_, t1_arr, s1_arr, D * 24u, 24,
                            (bi == 0u) ? s_lm : -1, (bi == 0u) ? m_lm.signal_count : 0u, s_tk1);
            }
            const uint32_t wait_tk2 = B * 24u + m_sel.signal_count;
            std::array<DirectTpcTensor, 6> t2_arr = {
                t3(sb_part_vals_,      DType::F32, 64, 24, tot_rows),
                t3(sb_part_ids_,       DType::F32, 64, 24, tot_rows),
                t1(d_dummy_,           DType::F32, 64),
                t2(d_batch_cand_vals_, DType::F32, 16, tot_rows),
                t2(d_batch_cand_ids_,  DType::I32, 16, tot_rows),
                t1(d_dummy_,           DType::F32, 64),
            };
            std::array<uint32_t, 3> s2_arr = {24u, 0u, 1u};
            hp->add_tpc(isa_topk16_fast_, t2_arr, s2_arr, tot_rows, std::min(24u, tot_rows), s_tk1, wait_tk2, -1);
        }
        if (has_commit && commit_mode == 1) emit_fn(*hp, sob);
    }

    hp->prepare();
    auto* raw = hp.get();
    if (has_commit) {
        batch_head_commit_plans_.emplace(key, std::move(hp));
    } else {
        batch_head_plans_.emplace(key, std::move(hp));
    }
    return raw;
}

void Qwen4DFlash2Engine::select_slot(uint32_t slot_id) {
    if (slot_id >= slot_ctx_len_.size()) {
        throw std::out_of_range("Qwen4DFlash2Engine::select_slot: slot_id out of range");
    }
    if (slot_id != active_slot_) {
        flush_pending_ctx();
        active_slot_ = slot_id;
    }
}

void Qwen4DFlash2Engine::bind_ctx_plan_slot(DirectPlan* plan, uint32_t slot_id) {
    if (!plan || cfg_.max_slots <= 1u) return;
    auto it = plan_bound_slot_.find(plan);
    if (it != plan_bound_slot_.end() && it->second == slot_id) return;
    plan->patch_addr(100, slot_k_addr(slot_id));
    plan->patch_addr(101, slot_v_addr(slot_id));
    plan_bound_slot_[plan] = slot_id;
}

void Qwen4DFlash2Engine::bind_draft_plan_slot(DirectPlan* plan, uint32_t slot_id) {
    if (!plan || cfg_.max_slots <= 1u) return;
    auto it = plan_bound_slot_.find(plan);
    if (it != plan_bound_slot_.end() && it->second == slot_id) return;
    constexpr uint64_t kv_layer_stride = 2ull * uint64_t(DFlash2Dims::kSwaWindow) * DFlash2Dims::kHeadDim * 2ull;
    constexpr uint64_t kv_kh_stride    = uint64_t(DFlash2Dims::kSwaWindow) * DFlash2Dims::kHeadDim * 2ull;
    const uint64_t kb = slot_k_addr(slot_id);
    const uint64_t vb = slot_v_addr(slot_id);
    for (uint32_t li = 0; li < DFlash2Dims::kNumLayers; ++li) {
        const uint64_t k_li = kb + uint64_t(li) * kv_layer_stride;
        const uint64_t v_li = vb + uint64_t(li) * kv_layer_stride;
        const int base_tag = 200 + int(li) * 4;
        plan->patch_addr(base_tag + 0, k_li);
        plan->patch_addr(base_tag + 1, k_li + kv_kh_stride);
        plan->patch_addr(base_tag + 2, v_li);
        plan->patch_addr(base_tag + 3, v_li + kv_kh_stride);
    }
    plan_bound_slot_[plan] = slot_id;
}

double Qwen4DFlash2Engine::update_context_kv(uint64_t d_target_hidden_10240, uint32_t T_ctx, uint32_t ctx_start_pos) {
    if (T_ctx == 0u) return 0.0;

    // P3 Zero-Conflict ARC-Chain Fusion: when enabled & called with `d_ctx_in_` and `T_ctx in 1..8`
    // (the exact decode round path in `Qwen4ModelEngine::dflash2_update_and_draft`), defer `plans_ctx_[T_ctx]`
    // so `draft_step()` executes `{p_ctx, p0, p1}` in ONE upload + ONE hardware-chained `run_chain`!
    if (fuse_ctx_with_draft_ && !skip_next_draft_step_ &&
        d_target_hidden_10240 == d_ctx_in_ && T_ctx >= 1u && T_ctx <= 8u) {
        pending_ctx_T_   = T_ctx;
        pending_ctx_pos_ = ctx_start_pos;
        slot_ctx_len_[active_slot_] = ctx_start_pos + T_ctx;
        return 0.0;
    }

    pending_ctx_T_ = 0u;
    double gpu_us = 0.0;
    uint32_t done = 0;
    std::array<int32_t, 512> pos_buf{};

    while (done < T_ctx) {
        const uint32_t rem = T_ctx - done;
        // Pick largest exact bucket <= rem (kCtxBuckets contains 1..8 and powers of 2 up to 512 -> ZERO padding!)
        uint32_t chunk = 1u;
        for (uint32_t b : kCtxBuckets) {
            if (b <= rem) chunk = b;
        }

        const uint64_t src_addr = d_target_hidden_10240 + uint64_t(done) * DFlash2Dims::kTapDim * 2ull;
        const uint64_t chunk_bytes = uint64_t(chunk) * DFlash2Dims::kTapDim * 2ull;
        if (src_addr != d_ctx_in_) {
            rt_.copy_sync(src_addr, d_ctx_in_, chunk_bytes);
        }
        for (uint32_t i = 0; i < chunk; ++i) {
            pos_buf[i] = int32_t(ctx_start_pos + done + i);
        }
        if (done == 0u && next_pre_plan_ != nullptr) {
            DirectPlan* pre_p = next_pre_plan_;
            const uint64_t up_dst = next_pre_up_dst_;
            const uint64_t up_sz  = next_pre_up_bytes_;
            next_pre_plan_ = nullptr;
            next_pre_up_dst_ = 0;
            next_pre_up_bytes_ = 0;
            if (pcie_io_enabled_) {
                std::memcpy(static_cast<uint8_t*>(pcie_io_raw_) + kOffC1CtxPos, pos_buf.data(), size_t(chunk) * 4u);
                __sync_synchronize();
                if (up_sz > 0ull) rt_.upload_sync(next_pre_up_buf_.data(), up_dst, up_sz);
            } else if (up_sz > 0ull) {
                const std::array<DirectRuntime::UploadSpan, 2> ups = {{
                    {next_pre_up_buf_.data(), up_dst, up_sz},
                    {pos_buf.data(),          d_ctx_pos_, uint64_t(chunk) * 4ull},
                }};
                rt_.upload_batch_sync(ups);
            } else {
                rt_.upload_sync(pos_buf.data(), d_ctx_pos_, uint64_t(chunk) * 4ull);
            }
            auto* cp = plans_ctx_.at(chunk).get();
            bind_ctx_plan_slot(cp, active_slot_);
            std::array<DirectPlan*, 2> c2 = {pre_p, cp};
            gpu_us += rt_.run_chain(c2);
        } else {
            if (pcie_io_enabled_) {
                std::memcpy(static_cast<uint8_t*>(pcie_io_raw_) + kOffC1CtxPos, pos_buf.data(), size_t(chunk) * 4u);
                __sync_synchronize();
            } else {
                rt_.upload_sync(pos_buf.data(), d_ctx_pos_, uint64_t(chunk) * 4ull);
            }
            auto* cp = plans_ctx_.at(chunk).get();
            bind_ctx_plan_slot(cp, active_slot_);
            gpu_us += cp->run();
        }
        done += chunk;
    }

    slot_ctx_len_[active_slot_] = ctx_start_pos + T_ctx;
    return gpu_us;
}

double Qwen4DFlash2Engine::update_context_kv_host(const uint16_t* h_target_hidden_10240,
                                                 uint32_t T_ctx,
                                                 uint32_t ctx_start_pos,
                                                 double* out_upload_us) {
    if (T_ctx == 0u) {
        if (out_upload_us) *out_upload_us = 0.0;
        return 0.0;
    }
    double up_us = 0.0;
    double gpu_us = 0.0;
    uint32_t done = 0;
    std::array<int32_t, 512> pos_buf{};

    while (done < T_ctx) {
        const uint32_t rem = T_ctx - done;
        uint32_t chunk = 1u;
        for (uint32_t b : kCtxBuckets) {
            if (b <= rem) chunk = b;
        }
        for (uint32_t i = 0; i < chunk; ++i) {
            pos_buf[i] = int32_t(ctx_start_pos + done + i);
        }
        const uint16_t* src_ptr = h_target_hidden_10240 + size_t(done) * DFlash2Dims::kTapDim;
        const double t0 = now_us();
        if (pcie_io_enabled_) {
            std::memcpy(static_cast<uint8_t*>(pcie_io_raw_) + kOffC1CtxPos, pos_buf.data(), size_t(chunk) * 4u);
            __sync_synchronize();
            rt_.upload_sync(src_ptr, d_ctx_in_, uint64_t(chunk) * DFlash2Dims::kTapDim * 2ull);
        } else {
            std::array<DirectRuntime::UploadSpan, 2> ups = {{
                {src_ptr,        d_ctx_in_,  uint64_t(chunk) * DFlash2Dims::kTapDim * 2ull},
                {pos_buf.data(), d_ctx_pos_, uint64_t(chunk) * 4ull},
            }};
            rt_.upload_batch_sync(ups);
        }
        up_us += now_us() - t0;

        auto* cp = plans_ctx_.at(chunk).get();
        bind_ctx_plan_slot(cp, active_slot_);
        gpu_us += cp->run();
        done += chunk;
    }

    slot_ctx_len_[active_slot_] = ctx_start_pos + T_ctx;
    if (out_upload_us) *out_upload_us = up_us;
    return gpu_us;
}

void Qwen4DFlash2Engine::run_candidate_selector_greedy(int32_t anchor_token_id,
                                                       const int32_t* cand_ids_7x16,
                                                       const float* unary_logits_7x16,
                                                       const uint16_t* sel_h_bf16_7x256,
                                                       std::array<int32_t, 7>& out_draft_ids,
                                                       float* out_top1_probs_7) const {
    run_selector_greedy_n(anchor_token_id, cand_ids_7x16, unary_logits_7x16, sel_h_bf16_7x256,
                          DFlash2Dims::kDraftSteps, out_draft_ids, out_top1_probs_7);
}

void Qwen4DFlash2Engine::run_selector_greedy_n(int32_t anchor_token_id,
                                               const int32_t* cand_ids_7x16,
                                               const float* unary_logits_7x16,
                                               const uint16_t* sel_h_bf16_7x256,
                                               uint32_t n_steps,
                                               std::array<int32_t, 7>& out_draft_ids,
                                               float* out_top1_probs_7) const {
    constexpr uint32_t R = DFlash2Dims::kSelectorRank;  // 256
    constexpr uint32_t K = DFlash2Dims::kSelectorTopK;  // 16
    const uint32_t steps = std::min(n_steps, DFlash2Dims::kDraftSteps);
    const int32_t V_cb = int32_t(h_pred_cb_.size() / R);
    int32_t prev_tok = (anchor_token_id >= 0 && anchor_token_id < V_cb) ? anchor_token_id : 0;
    alignas(64) float ph[R];
    alignas(64) float scores16[K];

    for (uint32_t step = 0; step < steps; ++step) {
        const uint16_t* p_row = h_pred_cb_.data() + size_t(prev_tok) * R;
        const uint16_t* h_row = sel_h_bf16_7x256 + size_t(step) * R;
        for (uint32_t r = 0; r < R; ++r) {
            // Exact BF16-rounded elementwise product matching PyTorch `predecessors * hidden`
            ph[r] = bf16_to_f32(f32_to_bf16_rne(bf16_to_f32(p_row[r]) * bf16_to_f32(h_row[r])));
        }
        uint32_t best_c = 0;
        float best_sc = -3.402823466e38f;
        const int32_t* cids = cand_ids_7x16 + step * K;
        const float* ulogs  = unary_logits_7x16 + step * K;
        for (uint32_t c = 0; c < K; ++c) {
            if (cids[c] < 0 || cids[c] >= V_cb) {
                scores16[c] = -3.402823466e38f;
                continue;
            }
            const uint16_t* s_row = h_succ_cb_.data() + size_t(cids[c]) * R;
            float dot = 0.0f;
#if defined(__AVX2__) && defined(__FMA__)
            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            for (uint32_t r = 0; r < R; r += 16) {
                const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s_row + r));
                const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s_row + r + 8));
                const __m256 s0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b0), 16));
                const __m256 s1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b1), 16));
                acc0 = _mm256_fmadd_ps(_mm256_load_ps(ph + r),     s0, acc0);
                acc1 = _mm256_fmadd_ps(_mm256_load_ps(ph + r + 8), s1, acc1);
            }
            const __m256 sum8 = _mm256_add_ps(acc0, acc1);
            const __m128 lo4 = _mm256_castps256_ps128(sum8);
            const __m128 hi4 = _mm256_extractf128_ps(sum8, 1);
            __m128 s4 = _mm_add_ps(lo4, hi4);
            s4 = _mm_hadd_ps(s4, s4);
            s4 = _mm_hadd_ps(s4, s4);
            dot = _mm_cvtss_f32(s4);
#else
            for (uint32_t r = 0; r < R; ++r) {
                dot += ph[r] * bf16_to_f32(s_row[r]);
            }
#endif
            const float sc = ulogs[c] + dot;
            scores16[c] = sc;
            if (sc > best_sc) {
                best_sc = sc;
                best_c = c;
            }
        }
        if (out_top1_probs_7 != nullptr) {
            float sum_exp = 0.0f;
            for (uint32_t c = 0; c < K; ++c) {
                if (scores16[c] > -1e30f) {
                    const float d = scores16[c] - best_sc;
                    if (d > -30.0f) sum_exp += std::exp(d);
                }
            }
            out_top1_probs_7[step] = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
        }
        const int32_t chosen = (cids[best_c] >= 0 && cids[best_c] < V_cb) ? cids[best_c] : 0;
        out_draft_ids[step] = chosen;
        prev_tok = chosen;
    }
    for (uint32_t step = steps; step < DFlash2Dims::kDraftSteps; ++step) {
        out_draft_ids[step] = 0;
        if (out_top1_probs_7 != nullptr) out_top1_probs_7[step] = 0.0f;
    }
}

void Qwen4DFlash2Engine::compute_selector_edge_scores(int32_t anchor_token_id,
                                                      const int32_t* cand_ids_7x16,
                                                      const float* unary_logits_7x16,
                                                      const uint16_t* sel_h_bf16_7x256,
                                                      float* out_scores_7x16x16) const {
    constexpr uint32_t R = DFlash2Dims::kSelectorRank;
    constexpr uint32_t K = DFlash2Dims::kSelectorTopK;
    const int32_t V_cb = int32_t(h_pred_cb_.size() / R);
    alignas(64) float ph[R];

    for (uint32_t step = 0; step < DFlash2Dims::kDraftSteps; ++step) {
        const uint16_t* h_row = sel_h_bf16_7x256 + size_t(step) * R;
        const int32_t* cids   = cand_ids_7x16 + step * K;
        const float* ulogs    = unary_logits_7x16 + step * K;
        for (uint32_t p = 0; p < K; ++p) {
            const int32_t raw_prev = (step == 0u) ? anchor_token_id : cand_ids_7x16[(step - 1u) * K + p];
            const int32_t prev_tok = (raw_prev >= 0 && raw_prev < V_cb) ? raw_prev : 0;
            const uint16_t* p_row = h_pred_cb_.data() + size_t(prev_tok) * R;
            for (uint32_t r = 0; r < R; ++r) {
                ph[r] = bf16_to_f32(f32_to_bf16_rne(bf16_to_f32(p_row[r]) * bf16_to_f32(h_row[r])));
            }
            for (uint32_t c = 0; c < K; ++c) {
                if (cids[c] < 0 || cids[c] >= V_cb) {
                    out_scores_7x16x16[(step * K + p) * K + c] = -3.402823466e38f;
                    continue;
                }
                const uint16_t* s_row = h_succ_cb_.data() + size_t(cids[c]) * R;
                float dot = 0.0f;
                for (uint32_t r = 0; r < R; ++r) {
                    dot += ph[r] * bf16_to_f32(s_row[r]);
                }
                out_scores_7x16x16[(step * K + p) * K + c] = ulogs[c] + dot;
            }
        }
    }
}

void Qwen4DFlash2Engine::set_draft_sampling(const DFlash2DraftSampling& ds,
                                            std::span<const int32_t> history_tokens) {
    draft_sampling_ = ds;
    draft_history_set_.clear();
    if (ds.enabled && ds.temperature > 0.0f &&
        (ds.presence_penalty != 0.0f || ds.repetition_penalty != 1.0f) && !history_tokens.empty()) {
        draft_history_set_.reserve(history_tokens.size() * 2u);
        for (int32_t tid : history_tokens) draft_history_set_.insert(tid);
    }
}

void Qwen4DFlash2Engine::clear_draft_sampling() noexcept {
    draft_sampling_ = DFlash2DraftSampling{};
    draft_history_set_.clear();
    has_last_draft_dists_ = false;
}

void Qwen4DFlash2Engine::run_candidate_selector_stochastic(
    int32_t anchor_token_id,
    const int32_t* cand_ids_7x16,
    const float* unary_logits_7x16,
    const uint16_t* sel_h_bf16_7x256,
    const DFlash2DraftSampling& ds,
    const std::unordered_set<int32_t>* base_history_set,
    std::array<int32_t, 7>& out_draft_ids,
    std::array<SparseProbDist, 7>& out_draft_dists,
    float* out_top1_probs_7) const {
    constexpr uint32_t R = DFlash2Dims::kSelectorRank;  // 256
    constexpr uint32_t K = DFlash2Dims::kSelectorTopK;  // 16
    constexpr uint64_t kSaltDraftSample = 0xD1A542019E3779B9ull;

    const float eff_scale = (ds.temp_scale > 0.0f) ? ds.temp_scale : 1.00f;
    SamplingParams qsp{};
    qsp.temperature        = ds.temperature * eff_scale;
    qsp.top_p              = ds.top_p;
    qsp.top_k              = ds.top_k;
    qsp.min_p              = ds.min_p;
    qsp.presence_penalty   = 0.0f;  // applied explicitly below with zero-alloc rolling check
    qsp.repetition_penalty = 1.0f;
    qsp.seed               = ds.seed;

    const int32_t V_cb = int32_t(h_pred_cb_.size() / R);
    const bool has_pen = (ds.presence_penalty != 0.0f || ds.repetition_penalty != 1.0f);
    int32_t prev_tok = (anchor_token_id >= 0 && anchor_token_id < V_cb) ? anchor_token_id : 0;
    alignas(64) float ph[R];
    alignas(64) float scores16[K];

    for (uint32_t step = 0; step < DFlash2Dims::kDraftSteps; ++step) {
        const uint16_t* p_row = h_pred_cb_.data() + size_t(prev_tok) * R;
        const uint16_t* h_row = sel_h_bf16_7x256 + size_t(step) * R;
        for (uint32_t r = 0; r < R; ++r) {
            ph[r] = bf16_to_f32(f32_to_bf16_rne(bf16_to_f32(p_row[r]) * bf16_to_f32(h_row[r])));
        }
        const int32_t* cids = cand_ids_7x16 + step * K;
        const float* ulogs  = unary_logits_7x16 + step * K;
        for (uint32_t c = 0; c < K; ++c) {
            if (cids[c] < 0 || cids[c] >= V_cb) {
                scores16[c] = -3.402823466e38f;
                continue;
            }
            const uint16_t* s_row = h_succ_cb_.data() + size_t(cids[c]) * R;
            float dot = 0.0f;
#if defined(__AVX2__) && defined(__FMA__)
            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            for (uint32_t r = 0; r < R; r += 16) {
                const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s_row + r));
                const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s_row + r + 8));
                const __m256 s0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b0), 16));
                const __m256 s1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b1), 16));
                acc0 = _mm256_fmadd_ps(_mm256_load_ps(ph + r),     s0, acc0);
                acc1 = _mm256_fmadd_ps(_mm256_load_ps(ph + r + 8), s1, acc1);
            }
            const __m256 sum8 = _mm256_add_ps(acc0, acc1);
            const __m128 lo4 = _mm256_castps256_ps128(sum8);
            const __m128 hi4 = _mm256_extractf128_ps(sum8, 1);
            __m128 s4 = _mm_add_ps(lo4, hi4);
            s4 = _mm_hadd_ps(s4, s4);
            s4 = _mm_hadd_ps(s4, s4);
            dot = _mm_cvtss_f32(s4);
#else
            for (uint32_t r = 0; r < R; ++r) {
                dot += ph[r] * bf16_to_f32(s_row[r]);
            }
#endif
            float sc = ulogs[c] + dot;
            if (has_pen) {
                bool in_hist = (base_history_set != nullptr && base_history_set->count(cids[c]) > 0u);
                if (!in_hist) {
                    for (uint32_t j = 0; j < step; ++j) {
                        if (out_draft_ids[j] == cids[c]) {
                            in_hist = true;
                            break;
                        }
                    }
                }
                if (in_hist) {
                    if (ds.repetition_penalty != 1.0f) {
                        sc = (sc > 0.0f) ? (sc / ds.repetition_penalty) : (sc * ds.repetition_penalty);
                    }
                    if (ds.presence_penalty != 0.0f) {
                        sc -= ds.presence_penalty;
                    }
                }
            }
            scores16[c] = sc;
        }

        SparseProbDist q_dist = build_filtered_dist_topk(cids, scores16, int(K), qsp, {}, /*penalties_already_applied=*/true);
        if (out_top1_probs_7 != nullptr) {
            float pmax = 0.0f;
            for (const auto& e : q_dist.entries) {
                if (float(e.prob) > pmax) pmax = float(e.prob);
            }
            out_top1_probs_7[step] = pmax;
        }
        q_dist.sort_by_id();
        const double u = deterministic_uniform01(ds.seed, ds.step_salt * 16ull + uint64_t(step), kSaltDraftSample);
        const int32_t raw_chosen = q_dist.sample(u);
        const int32_t chosen     = (raw_chosen >= 0 && raw_chosen < V_cb) ? raw_chosen : 0;
        out_draft_dists[step] = std::move(q_dist);
        out_draft_ids[step]   = chosen;
        prev_tok              = chosen;
    }
}

DFlash2Timings Qwen4DFlash2Engine::draft_step_with_probs(int32_t anchor_token_id,
                                                         uint32_t ctx_len,
                                                         const DFlash2DraftSampling& ds,
                                                         std::span<const int32_t> history_tokens,
                                                         std::array<int32_t, 7>& out_draft_ids,
                                                         std::array<SparseProbDist, 7>& out_draft_dists,
                                                         DFlash2StepDebug* dbg) {
    const DFlash2DraftSampling prev_ds = draft_sampling_;
    const bool prev_has = has_last_draft_dists_;
    DFlash2DraftSampling active_ds = ds;
    active_ds.enabled = (ds.temperature > 0.0f);
    set_draft_sampling(active_ds, history_tokens);
    DFlash2Timings tm = draft_step(anchor_token_id, ctx_len, out_draft_ids, dbg);
    if (has_last_draft_dists_) {
        out_draft_dists = last_draft_dists_;
    } else {
        for (size_t i = 0; i < 7; ++i) {
            out_draft_dists[i].entries = {{out_draft_ids[i], 1.0}};
            out_draft_dists[i].argmax_id = out_draft_ids[i];
            out_draft_dists[i].sorted_by_id = true;
        }
    }
    draft_sampling_ = prev_ds;
    has_last_draft_dists_ = prev_has;
    return tm;
}

DFlash2Timings Qwen4DFlash2Engine::draft_step(int32_t anchor_token_id,
                                              uint32_t ctx_len,
                                              std::array<int32_t, 7>& out_draft_ids,
                                              DFlash2StepDebug* dbg) {
    DFlash2Timings tm{};
    if (skip_next_draft_step_) {
        skip_next_draft_step_ = false;
        out_draft_ids.fill(0);
        has_last_draft_dists_ = false;
        has_last_top1_probs_  = false;
        flush_deferred_commit();
        return tm;
    }
    const double t_start = now_us();

    // 1. Pack & upload tiny 272-byte metadata bundle (+ optional pending ctx_pos in ONE upload_batch_sync!)
    alignas(64) uint8_t meta_pkt[272];
    std::memset(meta_pkt, 0, sizeof(meta_pkt));
    auto* bids = reinterpret_cast<int32_t*>(meta_pkt);
    bids[0] = anchor_token_id;
    for (uint32_t i = 1; i < DFlash2Dims::kBlockSize; ++i) bids[i] = DFlash2Dims::kMaskTokenId;
    auto* dm = reinterpret_cast<int32_t*>(meta_pkt + 256);
    dm[0] = int32_t(ctx_len);
    dm[1] = int32_t(ctx_len);  // rope_base_pos
    dm[2] = cfg_.causal ? 1 : 0;
    dm[3] = int32_t(DFlash2Dims::kSwaWindow);

    const uint32_t p_ctx_T   = pending_ctx_T_;
    const uint32_t p_ctx_pos = pending_ctx_pos_;
    pending_ctx_T_ = 0u;
    DirectPlan* pre_p      = next_pre_plan_;
    const uint64_t pre_dst = next_pre_up_dst_;
    const uint64_t pre_sz  = next_pre_up_bytes_;
    next_pre_plan_     = nullptr;
    next_pre_up_dst_   = 0;
    next_pre_up_bytes_ = 0;
    std::array<int32_t, 8> pos_buf{};
    {
        const double t0 = now_us();
        if (pcie_io_enabled_) {
            auto* pbase = static_cast<uint8_t*>(pcie_io_raw_);
            std::memcpy(pbase + kOffC1BlockIds, meta_pkt, sizeof(meta_pkt));
            if (p_ctx_T > 0u) {
                auto* dst_pos = reinterpret_cast<int32_t*>(pbase + kOffC1CtxPos);
                for (uint32_t i = 0; i < p_ctx_T; ++i) dst_pos[i] = int32_t(p_ctx_pos + i);
            }
            __sync_synchronize();
            if (pre_p != nullptr && pre_sz > 0ull) {
                rt_.upload_sync(next_pre_up_buf_.data(), pre_dst, pre_sz);
            }
        } else {
            std::array<DirectRuntime::UploadSpan, 3> ups{};
            size_t n_ups = 0;
            if (pre_p != nullptr && pre_sz > 0ull) {
                ups[n_ups++] = {next_pre_up_buf_.data(), pre_dst, pre_sz};
            }
            if (p_ctx_T > 0u) {
                for (uint32_t i = 0; i < p_ctx_T; ++i) pos_buf[i] = int32_t(p_ctx_pos + i);
                ups[n_ups++] = {pos_buf.data(), d_ctx_pos_, uint64_t(p_ctx_T) * 4ull};
            }
            ups[n_ups++] = {meta_pkt, d_step_meta_buf_, sizeof(meta_pkt)};
            if (n_ups == 1u) {
                rt_.upload_sync(ups[0].host_src, ups[0].dev_dst, ups[0].bytes);
            } else {
                rt_.upload_batch_sync(std::span<const DirectRuntime::UploadSpan>(ups.data(), n_ups));
            }
        }
        tm.draft_upload_us = now_us() - t0;
    }

    // 2. Run [optional ctx_kv +] 5-layer DFlash2 + pipelined Head in ONE hardware-chained run_chain!
    bool use_split_sel = false;
    uint32_t swa_W_sel = 0u;
    DirectPlan* p0 = plan_draft_direct_p0_.get();
    DirectPlan* p1 = plan_draft_direct_p1_.get();
    if (mme_swa_ready_ && ctx_len > cfg_.mme_swa_thresh) {
        if (mme_swa_b2_ready_ && ctx_len <= 256u) {
            swa_W_sel = 256u;
            p0 = plan_draft_mme256_p0_.get();
            p1 = plan_draft_mme256_p1_.get();
        } else if (ctx_len <= 512u) {
            swa_W_sel = 512u;
            p0 = plan_draft_mme512_p0_.get();
            p1 = plan_draft_mme512_p1_.get();
        } else if (ctx_len <= 1024u) {
            swa_W_sel = 1024u;
            p0 = plan_draft_mme1024_p0_.get();
            p1 = plan_draft_mme1024_p1_.get();
        } else {
            swa_W_sel = 2048u;
            p0 = plan_draft_mme2048_p0_.get();
            p1 = plan_draft_mme2048_p1_.get();
        }
    } else if (!mme_swa_ready_ && ctx_len > cfg_.split_kv_thresh) {
        use_split_sel = true;
        p0 = plan_draft_split_p0_.get();
        p1 = plan_draft_split_p1_.get();
    }

    if (deferred_commit_active_) {
        if (deferred_commit_B_ == 1u && fast_p3_ready_) {
            const uint64_t ck = deferred_commit_key_;
            auto emit_fn = std::move(deferred_commit_emit_);
            deferred_commit_active_ = false;
            deferred_commit_key_    = 0;
            deferred_commit_B_      = 0;
            deferred_commit_emit_   = {};
            deferred_commit_flush_  = {};
            p0 = get_or_build_c1_body_plan(use_split_sel, swa_W_sel);
            p1 = get_or_build_c1_head_commit_plan(ck, emit_fn);
            bind_draft_plan_slot(p0, active_slot_);
            // p1 (`c1_head_commit_plan`) is slot-independent!
        } else {
            flush_deferred_commit();
            bind_draft_plan_slot(p0, active_slot_);
            if (p1) bind_draft_plan_slot(p1, active_slot_);
        }
    } else {
        bind_draft_plan_slot(p0, active_slot_);
        if (p1) bind_draft_plan_slot(p1, active_slot_);
    }
    {
        std::array<DirectPlan*, 4> ch{};
        size_t nc = 0;
        if (pre_p) ch[nc++] = pre_p;
        if (p_ctx_T > 0u) {
            auto* cp = plans_ctx_.at(p_ctx_T).get();
            bind_ctx_plan_slot(cp, active_slot_);
            ch[nc++] = cp;
        }
        ch[nc++] = p0;
        if (p1) ch[nc++] = p1;
        if (nc == 1u) {
            tm.draft_gpu_us = ch[0]->run();
        } else {
            tm.draft_gpu_us = rt_.run_chain(std::span<DirectPlan* const>(ch.data(), nc));
        }
    }

    // 3. Read output bundle (ZERO-DMA coherent PCIe read when enabled, else 4.6 KiB download!)
    alignas(64) uint8_t out_pkt[4608];
    const float* cand_vals = nullptr;
    const int32_t* cand_ids = nullptr;
    const uint16_t* sel_h = nullptr;
    {
        const double t0 = now_us();
        if (pcie_io_enabled_) {
            __sync_synchronize();
            const auto* pbase = static_cast<const uint8_t*>(pcie_io_raw_);
            cand_vals = reinterpret_cast<const float*>(pbase + kOffC1CandVals);
            cand_ids  = reinterpret_cast<const int32_t*>(pbase + kOffC1CandIds);
            sel_h     = reinterpret_cast<const uint16_t*>(pbase + kOffC1SelH);
        } else {
            rt_.download_sync(d_out_bundle_, out_pkt, sizeof(out_pkt));
            cand_vals = reinterpret_cast<const float*>(out_pkt + 0);
            cand_ids  = reinterpret_cast<const int32_t*>(out_pkt + 512);
            sel_h     = reinterpret_cast<const uint16_t*>(out_pkt + 1024);
        }
        tm.draft_dl_us = now_us() - t0;
    }

    // 4. Host-RAM CandidateSelector left-to-right walk:
    //    - Greedy bit-exact (< 7 us) when stochastic sampling is disabled or T <= 0
    //    - Stochastic Top-16 conditional sampler (< 12 us) populating `last_draft_dists_` when T > 0!
    {
        const double t0 = now_us();
        if (draft_sampling_.enabled && draft_sampling_.temperature > 0.0f) {
            run_candidate_selector_stochastic(
                anchor_token_id, cand_ids, cand_vals, sel_h, draft_sampling_,
                draft_history_set_.empty() ? nullptr : &draft_history_set_,
                out_draft_ids, last_draft_dists_, last_top1_probs_.data());
            has_last_draft_dists_ = true;
            has_last_top1_probs_  = true;
            draft_sampling_.step_salt += 1ull;
        } else {
            run_candidate_selector_greedy(anchor_token_id, cand_ids, cand_vals, sel_h,
                                          out_draft_ids, last_top1_probs_.data());
            has_last_draft_dists_ = false;
            has_last_top1_probs_  = true;
        }
        tm.selector_cpu_us = now_us() - t0;
    }

    if (dbg) {
        std::memcpy(dbg->candidate_ids.data(), cand_ids, sizeof(dbg->candidate_ids));
        std::memcpy(dbg->unary_logits.data(), cand_vals, sizeof(dbg->unary_logits));
        std::memcpy(dbg->selector_hidden_bf16.data(), sel_h, sizeof(dbg->selector_hidden_bf16));
        if (dbg->capture_hidden) {
            dbg->final_norm_hidden_bf16.resize(size_t(DFlash2Dims::kBlockSize) * DFlash2Dims::kHidden);
            rt_.download_sync(d_h_final_, dbg->final_norm_hidden_bf16.data(),
                              dbg->final_norm_hidden_bf16.size() * 2ull);
        }
    }

    tm.total_draft_us = now_us() - t_start;
    return tm;
}

DFlash2Timings Qwen4DFlash2Engine::update_and_draft_chained(uint64_t d_target_hidden_10240,
                                                            uint32_t T_ctx,
                                                            uint32_t ctx_start_pos,
                                                            int32_t anchor_token_id,
                                                            std::array<int32_t, 7>& out_draft_ids,
                                                            DFlash2StepDebug* dbg) {
    if (skip_next_draft_step_) {
        skip_next_draft_step_ = false;
        DFlash2Timings tm{};
        out_draft_ids.fill(0);
        has_last_draft_dists_ = false;
        has_last_top1_probs_  = false;
        if (T_ctx > 0u) {
            tm.ctx_gpu_us = update_context_kv(d_target_hidden_10240, T_ctx, ctx_start_pos);
        }
        flush_deferred_commit();
        return tm;
    }
    if (T_ctx >= 1u && T_ctx <= 8u) {
        if (d_target_hidden_10240 != d_ctx_in_) {
            rt_.copy_sync(d_target_hidden_10240, d_ctx_in_, uint64_t(T_ctx) * DFlash2Dims::kTapDim * 2ull);
        }
        pending_ctx_T_   = T_ctx;
        pending_ctx_pos_ = ctx_start_pos;
        slot_ctx_len_[active_slot_] = ctx_start_pos + T_ctx;
        return draft_step(anchor_token_id, slot_ctx_len_[active_slot_], out_draft_ids, dbg);
    }
    const double c_us = update_context_kv(d_target_hidden_10240, T_ctx, ctx_start_pos);
    DFlash2Timings tm = draft_step(anchor_token_id, slot_ctx_len_[active_slot_], out_draft_ids, dbg);
    tm.ctx_gpu_us = c_us;
    return tm;
}

void Qwen4DFlash2Engine::flush_pending_ctx() {
    if (pending_ctx_T_ == 0u) return;
    const uint32_t T = pending_ctx_T_;
    const uint32_t start_pos = pending_ctx_pos_;
    pending_ctx_T_ = 0u;
    pending_ctx_pos_ = 0u;
    DirectPlan* pre_p      = next_pre_plan_;
    const uint64_t pre_dst = next_pre_up_dst_;
    const uint64_t pre_sz  = next_pre_up_bytes_;
    next_pre_plan_     = nullptr;
    next_pre_up_dst_   = 0;
    next_pre_up_bytes_ = 0;
    std::array<int32_t, 8> pos_buf{};
    for (uint32_t i = 0; i < T; ++i) {
        pos_buf[i] = int32_t(start_pos + i);
    }
    if (pcie_io_enabled_) {
        std::memcpy(static_cast<uint8_t*>(pcie_io_raw_) + kOffC1CtxPos, pos_buf.data(), size_t(T) * 4u);
        __sync_synchronize();
        if (pre_p != nullptr && pre_sz > 0ull) {
            rt_.upload_sync(next_pre_up_buf_.data(), pre_dst, pre_sz);
        }
    } else if (pre_p != nullptr && pre_sz > 0ull) {
        const std::array<DirectRuntime::UploadSpan, 2> ups = {{
            {next_pre_up_buf_.data(), pre_dst, pre_sz},
            {pos_buf.data(),          d_ctx_pos_, uint64_t(T) * 4ull},
        }};
        rt_.upload_batch_sync(ups);
    } else {
        rt_.upload_sync(pos_buf.data(), d_ctx_pos_, uint64_t(T) * 4ull);
    }
    auto* cp = plans_ctx_.at(T).get();
    bind_ctx_plan_slot(cp, active_slot_);
    if (pre_p != nullptr) {
        std::array<DirectPlan*, 2> c2 = {pre_p, cp};
        (void)rt_.run_chain(c2);
    } else {
        cp->run();
    }
}

uint64_t Qwen4DFlash2Engine::ctx_snapshot_bytes(uint32_t ctx_len) noexcept {
    if (ctx_len == 0u) return 0ull;
    const uint64_t eff_len = std::min<uint64_t>(ctx_len, DFlash2Dims::kSwaWindow);
    return 2ull * uint64_t(DFlash2Dims::kNumLayers) * uint64_t(DFlash2Dims::kNumKVHeads) *
           eff_len * uint64_t(DFlash2Dims::kHeadDim) * 2ull;
}

uint64_t Qwen4DFlash2Engine::export_ctx_snapshot(void* dst_buf,
                                                 uint64_t dst_cap,
                                                 uint32_t& out_ctx_len,
                                                 bool non_temporal) {
    flush_deferred_commit();
    flush_pending_ctx();
    const uint32_t cur_len = slot_ctx_len_[active_slot_];
    const uint64_t kb = slot_k_addr(active_slot_);
    const uint64_t vb = slot_v_addr(active_slot_);
    out_ctx_len = cur_len;
    const uint64_t need = ctx_snapshot_bytes(cur_len);
    if (need == 0ull) return 0ull;
    if (!dst_buf || dst_cap < need) {
        throw std::runtime_error("Qwen4DFlash2Engine::export_ctx_snapshot: buffer too small");
    }

    auto* out = static_cast<uint8_t*>(dst_buf);
    std::vector<ep4_direct::DirectRuntime::DownloadSpan> ops;
    if (cur_len >= DFlash2Dims::kSwaWindow) {
        const uint64_t half = need / 2ull;
        ops.reserve(2);
        ops.push_back({kb, out, half});
        ops.push_back({vb, out + half, half});
    } else {
        constexpr uint64_t kRowBytes = uint64_t(DFlash2Dims::kHeadDim) * 2ull;         // 256 B
        constexpr uint64_t kHeadStride = uint64_t(DFlash2Dims::kSwaWindow) * kRowBytes; // 512 KiB
        const uint64_t slice_bytes = uint64_t(cur_len) * kRowBytes;
        ops.reserve(2u * DFlash2Dims::kNumLayers * DFlash2Dims::kNumKVHeads);
        uint64_t off = 0ull;
        for (uint32_t li = 0; li < DFlash2Dims::kNumLayers; ++li) {
            for (uint32_t h = 0; h < DFlash2Dims::kNumKVHeads; ++h) {
                const uint64_t dev_off = (uint64_t(li) * DFlash2Dims::kNumKVHeads + h) * kHeadStride;
                ops.push_back({kb + dev_off, out + off, slice_bytes});
                off += slice_bytes;
            }
        }
        for (uint32_t li = 0; li < DFlash2Dims::kNumLayers; ++li) {
            for (uint32_t h = 0; h < DFlash2Dims::kNumKVHeads; ++h) {
                const uint64_t dev_off = (uint64_t(li) * DFlash2Dims::kNumKVHeads + h) * kHeadStride;
                ops.push_back({vb + dev_off, out + off, slice_bytes});
                off += slice_bytes;
            }
        }
    }
    rt_.download_batch_stream_sync(ops, non_temporal);
    return need;
}

void Qwen4DFlash2Engine::import_ctx_snapshot(const void* src_buf,
                                             uint64_t src_bytes,
                                             uint32_t restored_ctx_len) {
    flush_deferred_commit();
    pending_ctx_T_ = 0u;
    pending_ctx_pos_ = 0u;
    has_last_draft_dists_ = false;
    skip_next_draft_step_ = false;

    const uint64_t need = ctx_snapshot_bytes(restored_ctx_len);
    if (src_bytes != need) {
        throw std::runtime_error("Qwen4DFlash2Engine::import_ctx_snapshot: size mismatch");
    }
    if (need == 0ull) {
        slot_ctx_len_[active_slot_] = 0u;
        return;
    }
    if (!src_buf) {
        throw std::runtime_error("Qwen4DFlash2Engine::import_ctx_snapshot: null src_buf");
    }

    const uint64_t kb = slot_k_addr(active_slot_);
    const uint64_t vb = slot_v_addr(active_slot_);
    const auto* in = static_cast<const uint8_t*>(src_buf);
    std::vector<ep4_direct::DirectRuntime::UploadSpan> ops;
    if (restored_ctx_len >= DFlash2Dims::kSwaWindow) {
        const uint64_t half = need / 2ull;
        ops.reserve(2);
        ops.push_back({in, kb, half});
        ops.push_back({in + half, vb, half});
    } else {
        constexpr uint64_t kRowBytes = uint64_t(DFlash2Dims::kHeadDim) * 2ull;
        constexpr uint64_t kHeadStride = uint64_t(DFlash2Dims::kSwaWindow) * kRowBytes;
        const uint64_t slice_bytes = uint64_t(restored_ctx_len) * kRowBytes;
        ops.reserve(2u * DFlash2Dims::kNumLayers * DFlash2Dims::kNumKVHeads);
        uint64_t off = 0ull;
        for (uint32_t li = 0; li < DFlash2Dims::kNumLayers; ++li) {
            for (uint32_t h = 0; h < DFlash2Dims::kNumKVHeads; ++h) {
                const uint64_t dev_off = (uint64_t(li) * DFlash2Dims::kNumKVHeads + h) * kHeadStride;
                ops.push_back({in + off, kb + dev_off, slice_bytes});
                off += slice_bytes;
            }
        }
        for (uint32_t li = 0; li < DFlash2Dims::kNumLayers; ++li) {
            for (uint32_t h = 0; h < DFlash2Dims::kNumKVHeads; ++h) {
                const uint64_t dev_off = (uint64_t(li) * DFlash2Dims::kNumKVHeads + h) * kHeadStride;
                ops.push_back({in + off, vb + dev_off, slice_bytes});
                off += slice_bytes;
            }
        }
    }
    rt_.upload_batch_stream_sync(ops);
    slot_ctx_len_[active_slot_] = restored_ctx_len;
}

// =============================================================================
// True Batched Multi-Slot DFlash2 V8 (`B = 2..16`, `BLK in {4, 8}`, 3D BGEMM SWA, Zero-DMA PCIe IO!)
// =============================================================================

Qwen4DFlash2Engine::BatchCtxPlanEntry& Qwen4DFlash2Engine::get_or_build_batch_ctx_plan(uint32_t B, uint32_t ctx_stride_packed) {
    const uint32_t way        = v8_batch_ready_ ? 0u : ((ctx_stride_packed >> 16) & 0xffu);
    const uint32_t ctx_stride = ctx_stride_packed & 0xffffu;
    const uint64_t key        = (uint64_t(way) << 32) | (uint64_t(B) << 16) | uint64_t(ctx_stride);
    auto it = batch_ctx_plans_.find(key);
    if (it != batch_ctx_plans_.end()) return it->second;

    const uint32_t R_raw = B * ctx_stride;
    uint32_t R_mme = 128u;
    for (uint32_t bk : kCtxBuckets) {
        if (bk >= R_raw) { R_mme = bk; break; }
    }

    constexpr uint32_t H = DFlash2Dims::kHidden;
    const uint32_t eps_u  = f32_bits(DFlash2Dims::kRmsNormEps);
    const uint32_t invh_u = f32_bits(1.0f / float(H));
    const uint32_t act_R  = act(R_mme);
    const auto& m_fc  = m_fc_.at(R_mme);
    const auto& m_kv5 = m_kv5_.at(R_mme);

    auto plan = std::make_unique<DirectPlan>(rt_);
    const bool use_hbm_ecb = []() {
        const char* ev = std::getenv("QWEN4_DF_BATCH_HBM_ECB");
        return (!ev || !ev[0]) ? true : (std::atoi(ev) != 0);
    }();
    if (!use_hbm_ecb) plan->set_host_code(true);
    int sob = 0;

    int s_kv = -1;
    if (cfg_.use_fp8_layers) {
        const int s_q = sob++;
        std::array<DirectTpcTensor, 10> qt = {
            t2(d_ctx_in_, DType::BF16, DFlash2Dims::kTapDim, R_mme),
            t1(d_dummy_,  DType::F32, 64),
            t1(d_dummy_,  DType::F32, 64),
            t1(d_dummy_,  DType::F32, 64),
            t1(d_dummy_,  DType::F32, 64),
            t1(d_dummy_,  DType::F32, 64),
            t1(d_dummy_,  DType::F32, 64),
            t2(s_ctx_f8_, DType::F8,  DFlash2Dims::kTapDim, R_mme),
            t2(s_ctx_sx_, DType::F32, 1, R_mme),
            t1(d_dummy_,  DType::F32, 64),
        };
        std::array<uint32_t, 4> qs = {eps_u, invh_u, 0u, 1u};
        plan->add_tpc(isa_rmsnorm_conv_, qt, qs, R_mme, 24, -1, 0, s_q);

        const int s_fc = sob++;
        plan->add_mme(m_fc, s_ctx_f8_, w_fc_.w, s_fc_raw_, 0, s_q, act_R, s_fc);

        const int s_hn = sob++;
        std::array<DirectTpcTensor, 10> nt = {
            t2(s_fc_raw_,      DType::BF16, H, R_mme),
            t1(d_dummy_,       DType::F32,  64),
            t1(w_hidden_norm_, DType::F32,  H),
            t2(s_ctx_sx_,      DType::F32,  1, R_mme),
            t1(w_fc_.s_int,    DType::F32,  H),
            t1(d_dummy_,       DType::F32,  64),
            t2(s_ctx_h_bf16_,  DType::BF16, H, R_mme),
            t2(s_ctx_h_f8_,    DType::F8,   H, R_mme),
            t2(s_ctx_h_sx_,    DType::F32,  1, R_mme),
            t1(d_dummy_,       DType::F32,  64),
        };
        std::array<uint32_t, 4> ns = {eps_u, invh_u, 0u, 0u | 4u | 32u};
        plan->add_tpc(isa_rmsnorm_conv_, nt, ns, R_mme, 24, s_fc, m_fc.signal_count, s_hn);

        s_kv = sob++;
        plan->add_mme(m_kv5, s_ctx_h_f8_, w_kv5_.w, s_kv5_raw_, 0, s_hn, act_R, s_kv);
    } else {
        const int s_fc = sob++;
        plan->add_mme(m_fc, d_ctx_in_, w_fc_.bf16, s_fc_raw_, 0, -1, 0, s_fc);

        const int s_hn = sob++;
        std::array<DirectTpcTensor, 10> nt = {
            t2(s_fc_raw_,      DType::BF16, H, R_mme),
            t1(d_dummy_,       DType::F32,  64),
            t1(w_hidden_norm_, DType::F32,  H),
            t1(d_dummy_,       DType::F32,  64),
            t1(d_dummy_,       DType::F32,  64),
            t1(d_dummy_,       DType::F32,  64),
            t2(s_ctx_h_bf16_,  DType::BF16, H, R_mme),
            t1(d_dummy_,       DType::F32,  64),
            t1(d_dummy_,       DType::F32,  64),
            t1(d_dummy_,       DType::F32,  64),
        };
        std::array<uint32_t, 4> ns = {eps_u, invh_u, 0u, 16u};
        plan->add_tpc(isa_rmsnorm_conv_, nt, ns, R_mme, 24, s_fc, m_fc.signal_count, s_hn);

        s_kv = sob++;
        plan->add_mme(m_kv5, s_ctx_h_bf16_, w_kv5_.bf16, s_kv5_raw_, 0, s_hn, act_R, s_kv);
    }

    BatchCtxPlanEntry entry{};
    if (v8_batch_ready_) {
        // V8: ONE single 24-TPC slot-independent 5D scatter across ALL B lanes & 5 layers (ZERO address patching!)
        std::array<DirectTpcTensor, 10> kt = {
            t2(s_kv5_raw_,                                DType::BF16, 2560, R_raw),
            t2(w_k_norm5_,                                DType::F32,  128, 5),
            t2(cfg_.use_fp8_layers ? s_ctx_h_sx_ : d_dummy_, DType::F32, 1, R_raw),
            t1(cfg_.use_fp8_layers ? w_kv5_.s    : d_dummy_, DType::F32, 2560),
            t2(d_cos_,                                    DType::F32,  64, cfg_.max_rope_seq),
            t2(d_sin_,                                    DType::F32,  64, cfg_.max_rope_seq),
            t1(d_batch_ctx_pos_,                          DType::I32,  R_raw),
            t1(d_batch_ctx_slots_,                        DType::I32,  B),
            t5(d_k_cache_, DType::BF16, 128, DFlash2Dims::kSwaWindow, 2, 5, cfg_.max_slots),
            t5(d_v_cache_, DType::BF16, 128, DFlash2Dims::kSwaWindow, 2, 5, cfg_.max_slots),
        };
        std::array<uint32_t, 3> ks = {eps_u, ctx_stride, cfg_.use_fp8_layers ? 1u : 0u};
        plan->add_tpc(isa_v8_ctx_scatter_, kt, ks, R_raw * 5u, 24u, s_kv, m_kv5.signal_count, -1);
        entry.slot_independent = true;
    } else {
        for (uint32_t bi = 0u; bi < B; ++bi) {
            const uint64_t kv5_b = s_kv5_raw_      + uint64_t(bi) * uint64_t(ctx_stride) * 2560ull * 2ull;
            const uint64_t sx_b  = s_ctx_h_sx_     + uint64_t(bi) * uint64_t(ctx_stride) * 4ull;
            const uint64_t pos_b = d_batch_ctx_pos_ + uint64_t(bi) * uint64_t(ctx_stride) * 4ull;
            std::array<DirectTpcTensor, 11> kt = {
                t2(kv5_b,       DType::BF16, 2560, ctx_stride),
                t1(d_dummy_,    DType::F32,  128),
                t2(w_k_norm5_,  DType::F32,  128, 5),
                t2(cfg_.use_fp8_layers ? sx_b : d_dummy_, DType::F32, 1, ctx_stride),
                t1(cfg_.use_fp8_layers ? w_kv5_.s : d_dummy_, DType::F32, 2560),
                t2(d_cos_,      DType::F32,  64, cfg_.max_rope_seq),
                t2(d_sin_,      DType::F32,  64, cfg_.max_rope_seq),
                t1(pos_b,       DType::I32,  ctx_stride),
                t1(d_dummy_,    DType::F32,  64),
                t4(d_k_cache_,  DType::BF16, 128, DFlash2Dims::kSwaWindow, 2, 5),
                t4(d_v_cache_,  DType::BF16, 128, DFlash2Dims::kSwaWindow, 2, 5),
            };
            std::array<uint32_t, 4> ks = {eps_u, 5u, 0u, cfg_.use_fp8_layers ? 2u : 0u};
            const int tag_k = 100 + int(bi) * 2;
            const int tag_v = 101 + int(bi) * 2;
            const std::array<int, 11> ktags = {-1, -1, -1, -1, -1, -1, -1, -1, -1, tag_k, tag_v};
            plan->add_tpc(isa_qknorm_rope_, kt, ks, ctx_stride * 5u, 24,
                          (bi == 0u) ? s_kv : -1, (bi == 0u) ? m_kv5.signal_count : 0u, -1, 0xf, ktags);
        }
        entry.slot_independent = false;
    }

    plan->prepare();
    if (use_hbm_ecb && !entry.slot_independent) plan->pin_shadow();
    entry.plan = std::move(plan);
    entry.bound_valid = false;
    auto [ins_it, _] = batch_ctx_plans_.emplace(key, std::move(entry));
    return ins_it->second;
}

Qwen4DFlash2Engine::BatchDraftChainEntry& Qwen4DFlash2Engine::get_or_build_batch_draft_chain(uint32_t B,
                                                                                              uint32_t blk_sz,
                                                                                              uint32_t mme_swa_W_packed) {
    const uint32_t way       = v8_batch_ready_ ? 0u : ((mme_swa_W_packed >> 16) & 0xffu);
    const uint32_t mme_swa_W = mme_swa_W_packed & 0xffffu;
    const uint64_t key       = (uint64_t(way) << 40) | (uint64_t(blk_sz) << 32) |
                               (uint64_t(B) << 16) | uint64_t(mme_swa_W);
    auto it = batch_draft_chains_.find(key);
    if (it != batch_draft_chains_.end()) return it->second;

    const auto& v4 = df_v4_state(this);
    const bool use_v4 = v4.ready;
    const bool use_v8 = v8_batch_ready_;
    const bool is_blk4 = (blk_sz == 4u);
    const uint32_t D = blk_sz - 1u;  // 3 for BLK=4, 7 for BLK=8

    constexpr uint32_t H = DFlash2Dims::kHidden;
    constexpr uint32_t I = DFlash2Dims::kInter;
    constexpr uint32_t V = DFlash2Dims::kVocab;
    const uint32_t R_blk   = B * blk_sz;
    const uint32_t Rd      = B * D;
    const uint32_t tpc_R   = act(R_blk);
    const uint32_t tpc_Rd  = act(Rd);
    const uint32_t R_mme   = pick_body_mme_R(R_blk, m_qkv_b_);
    const uint32_t eps_u   = f32_bits(DFlash2Dims::kRmsNormEps);
    const uint32_t invh_u  = f32_bits(1.0f / float(H));
    const uint32_t scale_u = f32_bits(1.0f / std::sqrt(float(DFlash2Dims::kHeadDim)));
    const bool fp8         = cfg_.use_fp8_layers;
    const uint64_t sw_isa  = isa_v8_swiglu_lut_ ? isa_v8_swiglu_lut_ : isa_swiglu_;
    const uint32_t blk4_crn_bit = is_blk4 ? 32u : 0u;

    const auto& m_cp  = m_conv_proj_b_.at(R_mme);
    const auto& m_qkv = m_qkv_b_.at(R_mme);
    const auto& m_o   = m_o_b_.at(R_mme);
    const auto& m_w13 = m_w13_b_.at(R_mme);
    const auto& m_w2  = m_w2_b_.at(R_mme);

    BatchDraftChainEntry entry{};
    entry.slot_independent = use_v8;
    const bool use_hbm_ecb = []() {
        const char* ev = std::getenv("QWEN4_DF_BATCH_HBM_ECB");
        return (!ev || !ev[0]) ? true : (std::atoi(ev) != 0);
    }();

    // DFlash2 V8 Plan Packing:
    //   - Short ctx (`mme_swa_W == 0`): 1 single 5-layer DirectPlan (L0..L4, 30*24=720 <= 920 TPC mons!).
    //   - SWA ctx (`mme_swa_W > 0`, 3D BGEMM): 2 DirectPlans (L0..L2: 648 <= 920 mons; L3..L4: 432 <= 920 mons!).
    std::vector<std::pair<uint32_t, uint32_t>> plan_ranges;
    if (mme_swa_W == 0u) {
        plan_ranges = {{0u, 5u}};
    } else {
        plan_ranges = {{0u, 3u}, {3u, 5u}};
    }
    entry.num_body_plans = uint8_t(plan_ranges.size());

    // Pre-compute 3D BGEMM SWA buffer layout (greedy SRAM placement strictly < sb_swa_limit_, HBM spill if needed)
    uint32_t G_swa = 0u, Q_swa = 0u, gat_work = 0u, gat_tpcs = 0u;
    uint64_t swa_kg = 0, swa_vg = 0, swa_sc = 0, swa_pr = 0, swa_octx = 0, swa_oblk = 0, swa_invl = 0;
    const MmeTemplate* m_bg_qk = nullptr;
    const MmeTemplate* m_bg_pv = nullptr;
    if (use_v8 && mme_swa_W > 0u) {
        Q_swa = 8u * blk_sz;                 // 32 (BLK=4) or 64 (BLK=8)
        G_swa = pick_bgemm_G(2u * B, Q_swa); // >= 2*B
        m_bg_qk = &get_or_load_bgemm_template(false, G_swa, Q_swa, mme_swa_W);
        m_bg_pv = &get_or_load_bgemm_template(true,  G_swa, Q_swa, mme_swa_W);
        gat_work = B * (mme_swa_W >> 5);
        gat_tpcs = std::min(24u, gat_work);

        auto align256 = [](uint64_t x) { return (x + 255ull) & ~255ull; };
        const uint64_t o_bytes    = align256(uint64_t(G_swa) * uint64_t(Q_swa) * 128ull * 4ull);
        const uint64_t invl_bytes = align256(uint64_t(G_swa) * uint64_t(Q_swa) * 4ull);
        const uint64_t sc_bytes   = align256(uint64_t(G_swa) * uint64_t(Q_swa) * uint64_t(mme_swa_W) * 4ull);
        const uint64_t pr_bytes   = align256(uint64_t(G_swa) * uint64_t(Q_swa) * uint64_t(mme_swa_W) * 2ull);
        const uint64_t kv_bytes   = align256(uint64_t(G_swa) * uint64_t(mme_swa_W) * 128ull * 2ull);

        uint64_t scur = sb_swa_base_;
        uint64_t hcur = d_batch_swa_hbm_;
        auto salloc = [&](uint64_t bytes) -> uint64_t {
            const uint64_t a = scur;
            scur += bytes;
            return a;
        };
        auto halloc_swa = [&](uint64_t bytes) -> uint64_t {
            const uint64_t a = hcur;
            hcur += bytes;
            if (hcur > d_batch_swa_hbm_ + 80ull * 1024ull * 1024ull) {
                throw std::runtime_error("Qwen4DFlash2Engine: batched SWA HBM spill overflow");
            }
            return a;
        };

        // 1. o_ctx, o_blk, invl (<= 2.02 MiB -> always fits in SRAM!)
        swa_octx = salloc(o_bytes);
        swa_oblk = salloc(o_bytes);
        swa_invl = salloc(invl_bytes);
        // 2. scores_ctx + probs_ctx (put both in SRAM if they fit; else keep probs_ctx in SRAM and spill scores_ctx)
        if (scur + sc_bytes + pr_bytes <= sb_swa_limit_) {
            swa_sc = salloc(sc_bytes);
            swa_pr = salloc(pr_bytes);
        } else if (scur + pr_bytes <= sb_swa_limit_) {
            swa_pr = salloc(pr_bytes);
            swa_sc = halloc_swa(sc_bytes);
        } else {
            swa_sc = halloc_swa(sc_bytes);
            swa_pr = halloc_swa(pr_bytes);
        }
        // 3. gathered K/V (put both in SRAM if they fit; else spill to HBM — still 100% overlapped behind MME!)
        if (scur + 2ull * kv_bytes <= sb_swa_limit_) {
            swa_kg = salloc(kv_bytes);
            swa_vg = salloc(kv_bytes);
        } else {
            swa_kg = halloc_swa(kv_bytes);
            swa_vg = halloc_swa(kv_bytes);
        }
    }

    for (size_t pi = 0; pi < plan_ranges.size(); ++pi) {
        const uint32_t l_beg = plan_ranges[pi].first;
        const uint32_t l_end = plan_ranges[pi].second;
        auto plan = std::make_unique<DirectPlan>(rt_);
        if (!use_hbm_ecb) plan->set_host_code(true);
        int sob = 0;
        int prev_sob = -1;
        uint32_t prev_target = 0u;
        int next_gat_join_sob = -1;

        for (uint32_t li = l_beg; li < l_end; ++li) {
            entry.layer_owner[li] = uint8_t(pi);
            const auto& lw = layers_[li];

            int s_in = prev_sob;
            uint32_t in_tgt = prev_target;
            if (li == 0u) {
                s_in = sob++;
                in_tgt = tpc_R;
                std::array<DirectTpcTensor, 12> et = {
                    t2(cfg_.external_embed_tokens_bf16, DType::BF16, H, V),
                    t1(d_batch_meta_buf_,               DType::I32,  R_blk),
                    t1(d_dummy_,                        DType::F32,  64),
                    t1(d_dummy_,                        DType::F32,  64),
                    t1(d_dummy_,                        DType::F32,  64),
                    t1(d_dummy_,                        DType::F32,  64),
                    t1(layers_[0].in_norm,              DType::F32,  H),
                    t2(sb_h_res_,                       DType::BF16, H, R_blk),
                    t2(sb_x_bf16_,                      DType::BF16, H, R_blk),
                    t1(d_dummy_,                        DType::F32,  64),
                    t1(d_dummy_,                        DType::F32,  64),
                    t1(d_dummy_,                        DType::F32,  64),
                };
                std::array<uint32_t, 3> es = {eps_u, invh_u, 1u | 8u};
                plan->add_tpc(isa_conv_res_norm_, et, es, R_blk, tpc_R, -1, 0, s_in);
            }

            // 1. attn_conv.proj (ONE batched MME across all B lanes!)
            const int s_acp = sob++;
            plan->add_mme(m_cp, sb_x_bf16_, lw.attn_conv_proj, sb_coeffs_, 0, s_in, in_tgt, s_acp);

            // 2. attn_conv.prepare (ONE 24-TPC launch across all B*BLK rows!)
            const int s_ac0 = sob++;
            {
                std::array<DirectTpcTensor, 12> ft = {
                    t2(sb_x_bf16_,        DType::BF16, H, R_blk),
                    t2(sb_coeffs_,        DType::BF16, DFlash2Dims::kConvProjDim, R_blk),
                    t3(lw.attn_conv_base, DType::BF16, H, 2, 2),
                    t1(d_dummy_,          DType::F32, 64),
                    t1(d_dummy_,          DType::F32, 64),
                    t1(d_dummy_,          DType::F32, 64),
                    t1(d_dummy_,          DType::F32, 64),
                    t1(d_dummy_,          DType::F32, 64),
                    t2(sb_conv_bf16_,     DType::BF16, H, R_blk),
                    t2(sb_conv_f8_,       DType::F8,   H, R_blk),
                    t2(sb_conv_sx_,       DType::F32,  1, R_blk),
                    t1(d_dummy_,          DType::F32, 64),
                };
                const uint32_t fl = 2u | (fp8 ? 16u : 8u) | blk4_crn_bit;
                std::array<uint32_t, 3> fs = {eps_u, invh_u, fl};
                plan->add_tpc(isa_conv_res_norm_, ft, fs, R_blk, tpc_R, s_acp, m_cp.signal_count, s_ac0);
            }

            // 3. qkv_proj (ONE batched MME across all B lanes!)
            const int s_qkv = sob++;
            if (fp8) plan->add_mme(m_qkv, sb_conv_f8_,   lw.qkv_proj.w,    sb_qkv_raw_, 0, s_ac0, tpc_R, s_qkv);
            else     plan->add_mme(m_qkv, sb_conv_bf16_, lw.qkv_proj.bf16, sb_qkv_raw_, 0, s_ac0, tpc_R, s_qkv);

            // 3b. V8: For first layer in this plan (`li == l_beg`), overlap SWA K/V gather behind `qkv_proj` MME!
            int s_qk = -1;
            uint32_t qk_total_sig = 0u;
            if (use_v8 && mme_swa_W > 0u) {
                if (li == l_beg) {
                    s_qk = sob++;
                    std::array<DirectTpcTensor, 5> gt = {
                        t5(d_k_cache_,        DType::BF16, 128, DFlash2Dims::kSwaWindow, 2, 5, cfg_.max_slots),
                        t5(d_v_cache_,        DType::BF16, 128, DFlash2Dims::kSwaWindow, 2, 5, cfg_.max_slots),
                        t2(d_batch_lane_meta_, DType::I32, 64, B),
                        t4(swa_kg,            DType::BF16, 128, mme_swa_W, 2, B),
                        t4(swa_vg,            DType::BF16, 128, mme_swa_W, 2, B),
                    };
                    std::array<uint32_t, 1> gs = {li};
                    plan->add_tpc(isa_v8_swa_gather_, gt, gs, gat_work, gat_tpcs, s_ac0, tpc_R, s_qk);
                } else {
                    s_qk = next_gat_join_sob;  // swa_gather(li) ALREADY ran overlapped behind mlp_w13(li-1)!
                }
                qk_total_sig = gat_tpcs + 24u;
            } else {
                s_qk = sob++;
                qk_total_sig = 24u;
            }

            // 4. Draft QK-Norm + RoPE (ONE 24-TPC launch across all B lanes; supports BLK=4 & BLK=8!)
            {
                const uint32_t qk_items = B * (is_blk4 ? 12u : 24u);
                const uint32_t qk_tpcs  = std::min(24u, qk_items);
                if (use_v8 && mme_swa_W > 0u) qk_total_sig = gat_tpcs + qk_tpcs;
                else                          qk_total_sig = qk_tpcs;
                std::array<DirectTpcTensor, 11> qt = {
                    t2(sb_qkv_raw_,                     DType::BF16, DFlash2Dims::kQKVDim, R_blk),
                    t1(lw.q_norm,                       DType::F32,  128),
                    t1(lw.k_norm,                       DType::F32,  128),
                    t2(sb_conv_sx_,                     DType::F32,  1, R_blk),
                    t1(fp8 ? lw.qkv_proj.s : lw.q_norm, DType::F32,  DFlash2Dims::kQKVDim),
                    t2(d_cos_,                          DType::F32,  64, cfg_.max_rope_seq),
                    t2(d_sin_,                          DType::F32,  64, cfg_.max_rope_seq),
                    t2(d_batch_lane_meta_,              DType::I32,  64, B),
                    t4(sb_q_blk_,                       DType::BF16, 128, 8, 2u * blk_sz, B),
                    t4(sb_k_blk_,                       DType::BF16, 128, blk_sz, 2, B),
                    t4(sb_v_blk_,                       DType::BF16, 128, blk_sz, 2, B),
                };
                std::array<uint32_t, 2> qs = {eps_u, (fp8 ? 1u : 0u) | (is_blk4 ? 2u : 0u)};
                plan->add_tpc(v4.isa_qk_batch, qt, qs, qk_items, qk_tpcs, s_qkv, m_qkv.signal_count, s_qk);
            }

            // 5. Batched SWA-2048 FlashGQA
            const uint32_t afl = fp8 ? 2u : 1u;
            int s_attn = sob++;
            uint32_t attn_tgt = tpc_R;

            if (use_v8 && mme_swa_W == 0u) {
                // V8 Short Context (`max_ctx <= 32`): ONE 24-TPC slot-independent batched direct FlashGQA!
                std::array<DirectTpcTensor, 9> at = {
                    t4(sb_q_blk_,          DType::BF16, 128, 8, 2u * blk_sz, B),
                    t5(d_k_cache_,         DType::BF16, 128, DFlash2Dims::kSwaWindow, 2, 5, cfg_.max_slots),
                    t5(d_v_cache_,         DType::BF16, 128, DFlash2Dims::kSwaWindow, 2, 5, cfg_.max_slots),
                    t4(sb_k_blk_,          DType::BF16, 128, blk_sz, 2, B),
                    t4(sb_v_blk_,          DType::BF16, 128, blk_sz, 2, B),
                    t2(d_batch_lane_meta_, DType::I32,  64, B),
                    t2(sb_o_bf16_,         DType::BF16, H, R_blk),
                    t2(sb_o_f8_,           DType::F8,   H, R_blk),
                    t2(sb_o_sx_,           DType::F32,  1, R_blk),
                };
                std::array<uint32_t, 3> as = {scale_u, li, afl | (is_blk4 ? 4u : 0u)};
                plan->add_tpc(isa_v8_attn_direct_b_, at, as, R_blk, tpc_R, s_qk, qk_total_sig, s_attn);
            } else if (use_v8 && mme_swa_W > 0u) {
                // V8 3D Batched BGEMM SWA: ONE bgemm_qk -> ONE 24-TPC sm_blk_batch -> ONE bgemm_pv -> ONE 24-TPC o_quant!
                const int s_mqk = sob++;
                plan->add_mme(*m_bg_qk, sb_q_blk_, swa_kg, swa_sc, 0, s_qk, qk_total_sig, s_mqk);

                const int s_msm = sob++;
                const uint32_t sm_items = (2u * B) * (4u * blk_sz);
                const uint32_t sm_tpcs  = std::min(24u, sm_items);
                {
                    std::array<DirectTpcTensor, 8> smt = {
                        t3(swa_sc,             DType::F32,  mme_swa_W, Q_swa, 2u * B),
                        t4(sb_q_blk_,          DType::BF16, 128, 8, 2u * blk_sz, B),
                        t4(sb_k_blk_,          DType::BF16, 128, blk_sz, 2, B),
                        t4(sb_v_blk_,          DType::BF16, 128, blk_sz, 2, B),
                        t2(d_batch_lane_meta_, DType::I32,  64, B),
                        t3(swa_pr,             DType::BF16, mme_swa_W, Q_swa, 2u * B),
                        t3(swa_oblk,           DType::F32,  128, Q_swa, 2u * B),
                        t2(swa_invl,           DType::F32,  Q_swa, 2u * B),
                    };
                    std::array<uint32_t, 2> smr = {scale_u, is_blk4 ? 1u : 0u};
                    plan->add_tpc(isa_v8_mme_sm_batch_, smt, smr, sm_items, sm_tpcs, s_mqk, m_bg_qk->signal_count, s_msm);
                }

                const int s_mpv = sob++;
                plan->add_mme(*m_bg_pv, swa_pr, swa_vg, swa_octx, 0, s_msm, sm_tpcs, s_mpv);

                {
                    std::array<DirectTpcTensor, 6> oqt = {
                        t3(swa_octx,   DType::F32,  128, Q_swa, 2u * B),
                        t3(swa_oblk,   DType::F32,  128, Q_swa, 2u * B),
                        t2(swa_invl,   DType::F32,  Q_swa, 2u * B),
                        t2(sb_o_bf16_, DType::BF16, H, R_blk),
                        t2(sb_o_f8_,   DType::F8,   H, R_blk),
                        t2(sb_o_sx_,   DType::F32,  1, R_blk),
                    };
                    std::array<uint32_t, 1> oqr = {afl | (is_blk4 ? 4u : 0u) | 8u /*use_bgemm*/};
                    plan->add_tpc(v4.isa_oq_batch, oqt, oqr, R_blk, tpc_R, s_mpv, m_bg_pv->signal_count, s_attn);
                }
            } else {
                // Fallback V7 per-lane SWA path (when QWEN4_DF_V8=0, B<=8, BLK=8)
                const uint64_t layer_kv_off = uint64_t(li) * 2ull * DFlash2Dims::kSwaWindow * DFlash2Dims::kHeadDim * 2ull;
                const uint64_t k_ctx_li = d_k_cache_ + layer_kv_off;
                const uint64_t v_ctx_li = d_v_cache_ + layer_kv_off;
                if (mme_swa_W == 0u) {
                    attn_tgt = B * blk_sz;
                    for (uint32_t bi = 0u; bi < B; ++bi) {
                        const int tag_k0 = 200 + int(li * kMaxBatchLanes + bi) * 4 + 0;
                        const int tag_v0 = 200 + int(li * kMaxBatchLanes + bi) * 4 + 2;
                        const uint64_t qb_b   = sb_q_blk_ + uint64_t(bi) * blk_sz * 16ull * 128ull * 2ull;
                        const uint64_t kb_b   = sb_k_blk_ + uint64_t(bi) * blk_sz * 2ull * 128ull * 2ull;
                        const uint64_t vb_b   = sb_v_blk_ + uint64_t(bi) * blk_sz * 2ull * 128ull * 2ull;
                        const uint64_t meta_b = d_batch_lane_meta_ + uint64_t(bi) * 256ull;
                        std::array<DirectTpcTensor, 12> at = {
                            t4(qb_b,     DType::BF16, 128, 8, blk_sz, 2),
                            t3(k_ctx_li, DType::BF16, 128, DFlash2Dims::kSwaWindow, 2),
                            t3(v_ctx_li, DType::BF16, 128, DFlash2Dims::kSwaWindow, 2),
                            t3(kb_b,     DType::BF16, 128, blk_sz, 2),
                            t3(vb_b,     DType::BF16, 128, blk_sz, 2),
                            t1(meta_b,   DType::I32,  4),
                            t2(sb_o_bf16_ + uint64_t(bi) * blk_sz * H * 2ull, DType::BF16, H, blk_sz),
                            t2(sb_o_f8_   + uint64_t(bi) * blk_sz * H,        DType::F8,   H, blk_sz),
                            t2(sb_o_sx_   + uint64_t(bi) * 256ull,            DType::F32,  1, blk_sz),
                            t4(s_part_o_, DType::F32, 128, 8, cfg_.split_kv_parts, 16),
                            t3(s_part_m_, DType::F32, 8, cfg_.split_kv_parts, 16),
                            t3(s_part_l_, DType::F32, 8, cfg_.split_kv_parts, 16),
                        };
                        const std::array<int, 12> at_tags = {-1, tag_k0, tag_v0, -1, -1, -1, -1, -1, -1, -1, -1, -1};
                        std::array<uint32_t, 3> as = {scale_u, 1u, afl};
                        plan->add_tpc(isa_attn_direct_, at, as, blk_sz, 8,
                                      (bi == 0u) ? s_qk : -1, (bi == 0u) ? qk_total_sig : 0u, s_attn, 0xf, at_tags);
                    }
                } else {
                    constexpr uint64_t kv_kh_stride = uint64_t(DFlash2Dims::kSwaWindow) * DFlash2Dims::kHeadDim * 2ull;
                    constexpr uint64_t q_kh_stride  = 64ull * DFlash2Dims::kHeadDim * 2ull;
                    const std::array<uint64_t, 2> b_sc = {sb_swa_base_, sb_swa_base_ + 1048576ull};
                    const std::array<uint64_t, 2> b_pr = {sb_swa_base_ + 2097152ull, sb_swa_base_ + 2621440ull};
                    const uint64_t octx_base = sb_swa_base_ + 3145728ull;
                    const uint64_t oblk_base = sb_swa_base_ + 4194304ull;
                    const uint64_t invl_base = sb_swa_base_ + 5242880ull;
                    std::array<int, kMaxBatchLanes> s_mqk{};
                    std::array<uint32_t, kMaxBatchLanes> sig_mqk{};
                    std::array<int, kMaxBatchLanes> s_msm{};
                    const int s_pv_last = sob++;
                    uint32_t pv_last_tgt = 0u;
                    auto emit_qk = [&](uint32_t bi, int ws, uint32_t wt) {
                        const uint32_t j = bi & 1u;
                        const int tag_k0 = 200 + int(li * kMaxBatchLanes + bi) * 4 + 0;
                        const int tag_k1 = 200 + int(li * kMaxBatchLanes + bi) * 4 + 1;
                        const uint64_t qb_b = sb_q_blk_ + uint64_t(bi) * blk_sz * 16ull * 128ull * 2ull;
                        s_mqk[bi] = sob++;
                        if (mme_swa_W == 2048u) {
                            plan->add_mme(m_gqa_qk_2048_, qb_b, k_ctx_li, b_sc[j], 0, ws, wt, s_mqk[bi],
                                          {-1, tag_k0, -1, -1});
                            sig_mqk[bi] = m_gqa_qk_2048_.signal_count;
                        } else {
                            const auto& tm = (mme_swa_W == 256u) ? m_gqa_qk_256_
                                           : ((mme_swa_W == 512u) ? m_gqa_qk_512_ : m_gqa_qk_1024_);
                            plan->add_mme_pair(tm, qb_b, k_ctx_li, b_sc[j],
                                               qb_b + q_kh_stride, k_ctx_li + kv_kh_stride,
                                               b_sc[j] + 64ull * uint64_t(mme_swa_W) * 4ull,
                                               ws, wt, s_mqk[bi],
                                               {-1, tag_k0, -1, -1}, {-1, tag_k1, -1, -1});
                            sig_mqk[bi] = tm.signal_count * 2u;
                        }
                    };
                    auto emit_sm = [&](uint32_t bi) {
                        const uint32_t j = bi & 1u;
                        const uint64_t qb_b   = sb_q_blk_ + uint64_t(bi) * blk_sz * 16ull * 128ull * 2ull;
                        const uint64_t kb_b   = sb_k_blk_ + uint64_t(bi) * blk_sz * 2ull * 128ull * 2ull;
                        const uint64_t vb_b   = sb_v_blk_ + uint64_t(bi) * blk_sz * 2ull * 128ull * 2ull;
                        const uint64_t meta_b = d_batch_lane_meta_ + uint64_t(bi) * 256ull;
                        const uint64_t ob_b   = oblk_base + uint64_t(bi) * 65536ull;
                        const uint64_t il_b   = invl_base + uint64_t(bi) * 512ull;
                        s_msm[bi] = sob++;
                        std::array<DirectTpcTensor, 8> smt = {
                            t2(b_sc[j], DType::F32,  mme_swa_W, 128),
                            t4(qb_b,    DType::BF16, 128, 8, blk_sz, 2),
                            t3(kb_b,    DType::BF16, 128, blk_sz, 2),
                            t3(vb_b,    DType::BF16, 128, blk_sz, 2),
                            t1(meta_b,  DType::I32,  4),
                            t2(b_pr[j], DType::BF16, mme_swa_W, 128),
                            t2(ob_b,    DType::F32,  128, 128),
                            t1(il_b,    DType::F32,  128),
                        };
                        std::array<uint32_t, 1> smr = {scale_u};
                        plan->add_tpc(isa_mme_sm_blk_, smt, smr, 64u, 24, s_mqk[bi], sig_mqk[bi], s_msm[bi]);
                    };
                    auto emit_pv = [&](uint32_t bi) {
                        const uint32_t j = bi & 1u;
                        const int tag_v0 = 200 + int(li * kMaxBatchLanes + bi) * 4 + 2;
                        const int tag_v1 = 200 + int(li * kMaxBatchLanes + bi) * 4 + 3;
                        const uint64_t oc_b = octx_base + uint64_t(bi) * 65536ull;
                        uint32_t pv_sig = 0u;
                        if (mme_swa_W == 2048u) {
                            plan->add_mme(m_gqa_pv_2048_, b_pr[j], v_ctx_li, oc_b, 0, s_msm[bi], 24u, s_pv_last,
                                          {-1, tag_v0, -1, -1});
                            pv_sig = m_gqa_pv_2048_.signal_count;
                        } else {
                            const auto& tm = (mme_swa_W == 256u) ? m_gqa_pv_256_
                                           : ((mme_swa_W == 512u) ? m_gqa_pv_512_ : m_gqa_pv_1024_);
                            plan->add_mme_pair(tm, b_pr[j], v_ctx_li, oc_b,
                                               b_pr[j] + 64ull * uint64_t(mme_swa_W) * 2ull, v_ctx_li + kv_kh_stride,
                                               oc_b + 64ull * 128ull * 4ull,
                                               s_msm[bi], 24u, s_pv_last,
                                               {-1, tag_v0, -1, -1}, {-1, tag_v1, -1, -1});
                            pv_sig = tm.signal_count * 2u;
                        }
                        pv_last_tgt += pv_sig;
                    };
                    emit_qk(0u, s_qk, qk_total_sig);
                    if (B > 1u) emit_qk(1u, -1, 0u);
                    for (uint32_t bi = 0u; bi < B; ++bi) {
                        emit_sm(bi);
                        emit_pv(bi);
                        if (bi + 2u < B) emit_qk(bi + 2u, -1, 0u);
                    }
                    std::array<DirectTpcTensor, 6> oqt = {
                        t3(octx_base,  DType::F32,  128, 128, B),
                        t3(oblk_base,  DType::F32,  128, 128, B),
                        t2(invl_base,  DType::F32,  128, B),
                        t2(sb_o_bf16_, DType::BF16, H, R_blk),
                        t2(sb_o_f8_,   DType::F8,   H, R_blk),
                        t2(sb_o_sx_,   DType::F32,  1, R_blk),
                    };
                    std::array<uint32_t, 1> oqr = {afl};
                    plan->add_tpc(v4.isa_oq_batch, oqt, oqr, R_blk, tpc_R, s_pv_last, pv_last_tgt, s_attn);
                }
            }

            // 6. o_proj (ONE batched MME!)
            const int s_op = sob++;
            if (fp8) plan->add_mme(m_o, sb_o_f8_,   lw.o_proj.w,    sb_o_raw_, 0, s_attn, attn_tgt, s_op);
            else     plan->add_mme(m_o, sb_o_bf16_, lw.o_proj.bf16, sb_o_raw_, 0, s_attn, attn_tgt, s_op);

            // 7. attn_conv.finish + res + post_norm (ONE 24-TPC launch!)
            const int s_pn = sob++;
            const bool pn_single = use_v8 || (use_v4 && (mme_swa_W > 0u));
            const uint32_t pn_tgt = pn_single ? tpc_R : (B * blk_sz);
            if (pn_single) {
                std::array<DirectTpcTensor, 12> ft = {
                    t2(sb_o_raw_,         DType::BF16, H, R_blk),
                    t2(sb_coeffs_,        DType::BF16, DFlash2Dims::kConvProjDim, R_blk),
                    t3(lw.attn_conv_base, DType::BF16, H, 2, 2),
                    t2(sb_o_sx_,          DType::F32,  1, R_blk),
                    t1(fp8 ? lw.o_proj.s_int : lw.post_norm, DType::F32, H),
                    t2(sb_h_res_,         DType::BF16, H, R_blk),
                    t1(lw.post_norm,      DType::F32,  H),
                    t2(sb_h_res_,         DType::BF16, H, R_blk),
                    t2(sb_x_bf16_,        DType::BF16, H, R_blk),
                    t1(d_dummy_,          DType::F32,  64),
                    t1(d_dummy_,          DType::F32,  64),
                    t1(d_dummy_,          DType::F32,  64),
                };
                const uint32_t fl = 0u | (fp8 ? 4u : 0u) | 8u | blk4_crn_bit;
                std::array<uint32_t, 3> fs = {eps_u, invh_u, fl};
                plan->add_tpc(isa_conv_res_norm_, ft, fs, R_blk, tpc_R, s_op, m_o.signal_count, s_pn);
            } else {
                for (uint32_t bi = 0u; bi < B; ++bi) {
                    const uint64_t hr_b = sb_h_res_ + uint64_t(bi) * blk_sz * H * 2ull;
                    std::array<DirectTpcTensor, 12> ft = {
                        t2(sb_o_raw_  + uint64_t(bi) * blk_sz * H * 2ull,                         DType::BF16, H, blk_sz),
                        t2(sb_coeffs_ + uint64_t(bi) * blk_sz * DFlash2Dims::kConvProjDim * 2ull, DType::BF16, DFlash2Dims::kConvProjDim, blk_sz),
                        t3(lw.attn_conv_base,                                                      DType::BF16, H, 2, 2),
                        t2(sb_o_sx_   + uint64_t(bi) * 256ull,                                    DType::F32,  1, blk_sz),
                        t1(fp8 ? lw.o_proj.s_int : lw.post_norm,                                  DType::F32,  H),
                        t2(hr_b,                                                                   DType::BF16, H, blk_sz),
                        t1(lw.post_norm,                                                           DType::F32,  H),
                        t2(hr_b,                                                                   DType::BF16, H, blk_sz),
                        t2(sb_x_bf16_ + uint64_t(bi) * blk_sz * H * 2ull,                         DType::BF16, H, blk_sz),
                        t1(d_dummy_,  DType::F32, 64),
                        t1(d_dummy_,  DType::F32, 64),
                        t1(d_dummy_,  DType::F32, 64),
                    };
                    const uint32_t fl = 0u | (fp8 ? 4u : 0u) | 8u;
                    std::array<uint32_t, 3> fs = {eps_u, invh_u, fl};
                    plan->add_tpc(isa_conv_res_norm_, ft, fs, blk_sz, 8,
                                  (bi == 0u) ? s_op : -1, (bi == 0u) ? m_o.signal_count : 0u, s_pn);
                }
            }

            // 8. mlp_conv.proj (ONE batched MME!)
            const int s_mcp = sob++;
            plan->add_mme(m_cp, sb_x_bf16_, lw.mlp_conv_proj, sb_coeffs_, 0, s_pn, pn_tgt, s_mcp);

            // 9. mlp_conv.prepare (ONE 24-TPC launch!)
            const int s_mc0 = sob++;
            {
                std::array<DirectTpcTensor, 12> ft = {
                    t2(sb_x_bf16_,       DType::BF16, H, R_blk),
                    t2(sb_coeffs_,       DType::BF16, DFlash2Dims::kConvProjDim, R_blk),
                    t3(lw.mlp_conv_base, DType::BF16, H, 2, 2),
                    t1(d_dummy_,         DType::F32, 64),
                    t1(d_dummy_,         DType::F32, 64),
                    t1(d_dummy_,         DType::F32, 64),
                    t1(d_dummy_,         DType::F32, 64),
                    t1(d_dummy_,         DType::F32, 64),
                    t2(sb_conv_bf16_,    DType::BF16, H, R_blk),
                    t2(sb_conv_f8_,      DType::F8,   H, R_blk),
                    t2(sb_conv_sx_,      DType::F32,  1, R_blk),
                    t1(d_dummy_,         DType::F32, 64),
                };
                const uint32_t fl = 2u | (fp8 ? 16u : 8u) | blk4_crn_bit;
                std::array<uint32_t, 3> fs = {eps_u, invh_u, fl};
                plan->add_tpc(isa_conv_res_norm_, ft, fs, R_blk, tpc_R, s_mcp, m_cp.signal_count, s_mc0);
            }

            // 10. mlp_w13 (ONE batched MME!)
            const int s_w13 = sob++;
            if (fp8) plan->add_mme(m_w13, sb_conv_f8_,   lw.mlp_w13.w,    sb_gu_raw_, 0, s_mc0, tpc_R, s_w13);
            else     plan->add_mme(m_w13, sb_conv_bf16_, lw.mlp_w13.bf16, sb_gu_raw_, 0, s_mc0, tpc_R, s_w13);

            // 10b. V8: Prefetch NEXT layer's SWA K/V (`li + 1`) overlapped behind `mlp_w13(li)` MME!
            if (use_v8 && mme_swa_W > 0u && (li + 1u) < l_end) {
                next_gat_join_sob = sob++;
                std::array<DirectTpcTensor, 5> gt = {
                    t5(d_k_cache_,         DType::BF16, 128, DFlash2Dims::kSwaWindow, 2, 5, cfg_.max_slots),
                    t5(d_v_cache_,         DType::BF16, 128, DFlash2Dims::kSwaWindow, 2, 5, cfg_.max_slots),
                    t2(d_batch_lane_meta_, DType::I32,  64, B),
                    t4(swa_kg,             DType::BF16, 128, mme_swa_W, 2, B),
                    t4(swa_vg,             DType::BF16, 128, mme_swa_W, 2, B),
                };
                std::array<uint32_t, 1> gs = {li + 1u};
                plan->add_tpc(isa_v8_swa_gather_, gt, gs, gat_work, gat_tpcs, s_mc0, tpc_R, next_gat_join_sob);
            }

            // 11. SwiGLU (V8 6-op LUT or F32 fallback, ONE 24-TPC launch!)
            const int s_sw = sob++;
            {
                std::array<DirectTpcTensor, 6> st = {
                    t2(sb_gu_raw_,   DType::BF16, 2u * I, R_blk),
                    t2(sb_conv_sx_,  DType::F32,  1, R_blk),
                    t1(fp8 ? lw.mlp_w13.s_int : lw.post_norm, DType::F32, 2u * I),
                    t2(sb_mlp_bf16_, DType::BF16, I, R_blk),
                    t2(sb_mlp_f8_,   DType::F8,   I, R_blk),
                    t2(sb_mlp_sx_,   DType::F32,  1, R_blk),
                };
                const uint32_t fl = fp8 ? (1u | 4u) : 2u;
                std::array<uint32_t, 3> ss = {0u, 0u, fl};
                plan->add_tpc(sw_isa, st, ss, R_blk, tpc_R, s_w13, m_w13.signal_count, s_sw);
            }

            // 12. mlp_w2 (ONE batched MME!)
            const int s_w2 = sob++;
            if (fp8) plan->add_mme(m_w2, sb_mlp_f8_,   lw.mlp_w2.w,    sb_m_raw_, 0, s_sw, tpc_R, s_w2);
            else     plan->add_mme(m_w2, sb_mlp_bf16_, lw.mlp_w2.bf16, sb_m_raw_, 0, s_sw, tpc_R, s_w2);

            // 13. mlp_conv.finish + res + next_in_norm (or COMPACTED final_norm on L4!)
            const bool is_last         = (li == 4u);
            const bool is_last_in_plan = (li + 1u == l_end);
            const int  s_layer_out     = is_last_in_plan ? -1 : sob++;
            const uint64_t next_nw = is_last ? w_final_norm_ : layers_[li + 1u].in_norm;
            const bool do_f8_out   = is_last && cfg_.use_fp8_lm_head;
            const bool do_compact  = use_v8 && is_last;
            const uint32_t out_rows = do_compact ? Rd : R_blk;
            const uint32_t out_tpcs = do_compact ? tpc_Rd : tpc_R;
            {
                std::array<DirectTpcTensor, 12> ft = {
                    t2(sb_m_raw_,      DType::BF16, H, R_blk),
                    t2(sb_coeffs_,     DType::BF16, DFlash2Dims::kConvProjDim, R_blk),
                    t3(lw.mlp_conv_base, DType::BF16, H, 2, 2),
                    t2(sb_mlp_sx_,     DType::F32,  1, R_blk),
                    t1(fp8 ? lw.mlp_w2.s_int : lw.post_norm, DType::F32, H),
                    t2(sb_h_res_,      DType::BF16, H, R_blk),
                    t1(next_nw,        DType::F32,  H),
                    t2(sb_h_res_,      DType::BF16, H, R_blk),
                    t2(is_last ? sb_h_final_ : sb_x_bf16_, DType::BF16, H, out_rows),
                    t2(sb_h_final_f8_, DType::F8,   H, out_rows),
                    t2(sb_h_final_sx_, DType::F32,  1, out_rows),
                    t1(d_dummy_,       DType::F32,  64),
                };
                const uint32_t fl = 0u | (fp8 ? 4u : 0u) | 8u | (do_f8_out ? 16u : 0u) |
                                    blk4_crn_bit | (do_compact ? 64u : 0u);
                std::array<uint32_t, 3> fs = {eps_u, invh_u, fl};
                plan->add_tpc(isa_conv_res_norm_, ft, fs, out_rows, out_tpcs, s_w2, m_w2.signal_count, s_layer_out);
                prev_sob    = s_layer_out;
                prev_target = out_tpcs;
            }
        }

        plan->prepare();
        if (use_hbm_ecb && !entry.slot_independent) plan->pin_shadow();
        entry.layer_plans[pi] = std::move(plan);
    }

    // Ensure shared head plan exists for (B, blk_sz)
    (void)get_or_build_batch_head_plan(B, blk_sz);

    entry.bound_valid = false;
    auto [ins_it, _] = batch_draft_chains_.emplace(key, std::move(entry));
    return ins_it->second;
}

double Qwen4DFlash2Engine::batch_update_and_draft(std::span<const DFlash2BatchLaneReq> reqs,
                                                  uint32_t ctx_stride,
                                                  std::vector<DFlash2BatchLaneOut>& outs) {
    const double t_start = now_us();
    const size_t B_sz = reqs.size();
    outs.assign(B_sz, DFlash2BatchLaneOut{});
    if (B_sz == 0u) return 0.0;

    flush_pending_ctx();
    if (!batch_ready_ || B_sz < 2u || B_sz > kMaxBatchLanes) {
        throw std::logic_error("Qwen4DFlash2Engine::batch_update_and_draft: unsupported batch size or batch_ready=false");
    }

    const uint32_t B = uint32_t(B_sz);
    bool any_ctx   = false;
    bool any_draft = false;
    uint32_t max_ctx_len = 0u;
    uint32_t max_draft_k = 0u;
    for (uint32_t bi = 0u; bi < B; ++bi) {
        const auto& r = reqs[bi];
        if (r.slot_id >= slot_ctx_len_.size()) {
            throw std::out_of_range("batch_update_and_draft: slot_id out of range");
        }
        if (r.n_accepted > 0u) {
            any_ctx = true;
            slot_ctx_len_[r.slot_id] = r.ctx_start_pos + r.n_accepted;
        }
        if (!r.skip_draft) {
            any_draft = true;
            max_ctx_len = std::max(max_ctx_len, slot_ctx_len_[r.slot_id]);
            const uint32_t dk = (r.draft_k > 0u) ? std::min(r.draft_k, 7u) : 7u;
            max_draft_k = std::max(max_draft_k, dk);
        }
    }
    if (!any_ctx && !any_draft) {
        flush_deferred_commit();
        return now_us() - t_start;
    }
    if (any_ctx && (ctx_stride == 0u || ctx_stride > 8u)) {
        throw std::invalid_argument("batch_update_and_draft: invalid ctx_stride");
    }

    // DFlash2 V8 Adaptive BLK=4 (`D=3`) when all active lanes need <= 3 draft tokens (100% bit-exact under causal=true!)
    static const int force_blk_env = []() {
        const char* ev = std::getenv("QWEN4_DF_FORCE_BLK");
        return (ev && ev[0]) ? std::atoi(ev) : 0;
    }();
    bool use_blk4 = false;
    if (v8_batch_ready_ && cfg_.causal) {
        if (force_blk_env == 4)      use_blk4 = true;
        else if (force_blk_env == 8) use_blk4 = false;
        else                         use_blk4 = (max_draft_k > 0u && max_draft_k <= 3u);
    }
    const uint32_t blk_sz = use_blk4 ? 4u : 8u;
    const uint32_t D      = blk_sz - 1u;  // 3 or 7

    // 1. Pack & write metadata directly into PCIe-mapped host RAM (ZERO DMA!) or upload in fallback mode
    std::array<int32_t, kMaxBatchLanes * 8u> ctx_pos_buf{};
    std::array<int32_t, kMaxBatchLanes>      ctx_slots_buf{};
    if (any_ctx) {
        ctx_pos_buf.fill(-1);
        for (uint32_t bi = 0u; bi < B; ++bi) {
            const auto& r = reqs[bi];
            ctx_slots_buf[bi] = int32_t(r.slot_id);
            for (uint32_t t = 0u; t < r.n_accepted; ++t) {
                ctx_pos_buf[bi * ctx_stride + t] = int32_t(r.ctx_start_pos + t);
            }
        }
    }

    alignas(64) std::array<int32_t, kMaxBatchLanes * 8u> bids_buf{};
    alignas(64) std::array<int32_t, kMaxBatchLanes * 64u> lane_meta_buf{};
    if (any_draft) {
        for (uint32_t bi = 0u; bi < B; ++bi) {
            const auto& r = reqs[bi];
            int32_t* bids = bids_buf.data() + size_t(bi) * blk_sz;
            bids[0] = r.skip_draft ? 0 : r.anchor_token_id;
            for (uint32_t i = 1u; i < blk_sz; ++i) bids[i] = DFlash2Dims::kMaskTokenId;
            int32_t* dm = lane_meta_buf.data() + size_t(bi) * 64u;
            const uint32_t clen = slot_ctx_len_[r.slot_id];
            dm[0] = int32_t(clen);
            dm[1] = int32_t(clen);
            dm[2] = cfg_.causal ? 1 : 0;
            dm[3] = int32_t(DFlash2Dims::kSwaWindow);
            dm[4] = int32_t(r.slot_id);
        }
    }

    DirectPlan* pre_p      = next_pre_plan_;
    const uint64_t pre_dst = next_pre_up_dst_;
    const uint64_t pre_sz  = next_pre_up_bytes_;
    next_pre_plan_     = nullptr;
    next_pre_up_dst_   = 0;
    next_pre_up_bytes_ = 0;

    if (pcie_io_enabled_) {
        auto* pbase = static_cast<uint8_t*>(pcie_io_raw_);
        if (any_ctx) {
            std::memcpy(pbase + kOffBCtxPos,   ctx_pos_buf.data(),   size_t(B) * size_t(ctx_stride) * 4u);
            std::memcpy(pbase + kOffBCtxSlots, ctx_slots_buf.data(), size_t(B) * 4u);
        }
        if (any_draft) {
            std::memcpy(pbase + kOffBBlockIds, bids_buf.data(),      size_t(B) * size_t(blk_sz) * 4u);
            std::memcpy(pbase + kOffBLaneMeta, lane_meta_buf.data(), size_t(B) * 256u);
        }
        __sync_synchronize();
        if (pre_p != nullptr && pre_sz > 0ull) {
            rt_.upload_sync(next_pre_up_buf_.data(), pre_dst, pre_sz);
        }
    } else {
        std::array<DirectRuntime::UploadSpan, 5> ups{};
        size_t n_ups = 0;
        if (pre_p != nullptr && pre_sz > 0ull) {
            ups[n_ups++] = {next_pre_up_buf_.data(), pre_dst, pre_sz};
        }
        if (any_ctx) {
            ups[n_ups++] = {ctx_pos_buf.data(),   d_batch_ctx_pos_,   uint64_t(B) * uint64_t(ctx_stride) * 4ull};
            ups[n_ups++] = {ctx_slots_buf.data(), d_batch_ctx_slots_, uint64_t(B) * 4ull};
        }
        if (any_draft) {
            ups[n_ups++] = {bids_buf.data(),      d_batch_meta_buf_,  uint64_t(B) * uint64_t(blk_sz) * 4ull};
            ups[n_ups++] = {lane_meta_buf.data(), d_batch_lane_meta_, uint64_t(B) * 256ull};
        }
        if (n_ups == 1u) {
            rt_.upload_sync(ups[0].host_src, ups[0].dev_dst, ups[0].bytes);
        } else if (n_ups > 1u) {
            rt_.upload_batch_sync(std::span<const DirectRuntime::UploadSpan>(ups.data(), n_ups));
        }
    }

    // 2. Assemble GPU plan chain (V8 plans are 100% slot-independent -> ZERO patching, ZERO LRU misses!)
    auto& v4 = df_v4_state(this);
    constexpr uint32_t kLruWays = 4u;  // Raised 1 -> 4 for all B in fallback path!
    std::vector<DirectPlan*> chain;
    std::vector<DirectPlan*> dirty_plans;
    chain.reserve(8);
    dirty_plans.reserve(6);
    if (pre_p != nullptr) chain.push_back(pre_p);

    if (any_ctx) {
        if (v8_batch_ready_) {
            auto& ce = get_or_build_batch_ctx_plan(B, ctx_stride);
            chain.push_back(ce.plan.get());
        } else {
            uint32_t best_way = 0u;
            bool hit = false;
            uint32_t free_way = kLruWays;
            uint64_t oldest_tick = UINT64_MAX;
            for (uint32_t w = 0u; w < kLruWays; ++w) {
                const uint64_t k = (uint64_t(w) << 32) | (uint64_t(B) << 16) | uint64_t(ctx_stride);
                auto it = batch_ctx_plans_.find(k);
                if (it == batch_ctx_plans_.end()) {
                    if (free_way == kLruWays) free_way = w;
                    continue;
                }
                bool same = it->second.bound_valid;
                for (uint32_t bi = 0u; bi < B && same; ++bi) {
                    if (it->second.bound_slots[bi] != reqs[bi].slot_id) same = false;
                }
                if (same) { best_way = w; hit = true; break; }
                const uint64_t tk = v4.ctx_lru[k];
                if (tk < oldest_tick) { oldest_tick = tk; best_way = w; }
            }
            if (!hit && free_way < kLruWays) best_way = free_way;
            auto& ce = get_or_build_batch_ctx_plan(B, (best_way << 16) | ctx_stride);
            v4.ctx_lru[(uint64_t(best_way) << 32) | (uint64_t(B) << 16) | uint64_t(ctx_stride)] = ++v4.lru_clock;
            if (!hit) {
                for (uint32_t bi = 0u; bi < B; ++bi) {
                    const uint32_t sid = reqs[bi].slot_id;
                    ce.plan->patch_addr(100 + int(bi) * 2, slot_k_addr(sid));
                    ce.plan->patch_addr(101 + int(bi) * 2, slot_v_addr(sid));
                    ce.bound_slots[bi] = sid;
                }
                ce.bound_valid = true;
                dirty_plans.push_back(ce.plan.get());
            }
            chain.push_back(ce.plan.get());
        }
    }

    DirectPlan* async_commit_plan = nullptr;
    if (any_draft) {
        static const uint32_t batch_swa_thresh = [this]() {
            const char* ev = std::getenv("QWEN4_DF_BATCH_SWA_THRESH");
            return (ev && ev[0]) ? uint32_t(std::atoi(ev)) : cfg_.mme_swa_thresh;
        }();
        uint32_t mme_swa_W = 0u;
        if (mme_swa_ready_ && max_ctx_len > batch_swa_thresh) {
            if (mme_swa_b2_ready_ && max_ctx_len <= 256u) mme_swa_W = 256u;
            else if (max_ctx_len <= 512u)                 mme_swa_W = 512u;
            else if (max_ctx_len <= 1024u)                mme_swa_W = 1024u;
            else                                          mme_swa_W = 2048u;
        }
        if (v8_batch_ready_) {
            auto& de = get_or_build_batch_draft_chain(B, blk_sz, mme_swa_W);
            for (uint32_t pi = 0u; pi < de.num_body_plans; ++pi) chain.push_back(de.layer_plans[pi].get());
        } else {
            uint32_t best_way = 0u;
            bool hit = false;
            uint32_t free_way = kLruWays;
            uint64_t oldest_tick = UINT64_MAX;
            for (uint32_t w = 0u; w < kLruWays; ++w) {
                const uint64_t k = (uint64_t(w) << 40) | (uint64_t(blk_sz) << 32) |
                                   (uint64_t(B) << 16) | uint64_t(mme_swa_W);
                auto it = batch_draft_chains_.find(k);
                if (it == batch_draft_chains_.end()) {
                    if (free_way == kLruWays) free_way = w;
                    continue;
                }
                bool same = it->second.bound_valid;
                for (uint32_t bi = 0u; bi < B && same; ++bi) {
                    if (it->second.bound_slots[bi] != reqs[bi].slot_id) same = false;
                }
                if (same) { best_way = w; hit = true; break; }
                const uint64_t tk = v4.draft_lru[k];
                if (tk < oldest_tick) { oldest_tick = tk; best_way = w; }
            }
            if (!hit && free_way < kLruWays) best_way = free_way;
            auto& de = get_or_build_batch_draft_chain(B, blk_sz, (best_way << 16) | mme_swa_W);
            v4.draft_lru[(uint64_t(best_way) << 40) | (uint64_t(blk_sz) << 32) |
                         (uint64_t(B) << 16) | uint64_t(mme_swa_W)] = ++v4.lru_clock;
            if (!hit) {
                constexpr uint64_t kv_layer_stride = 2ull * uint64_t(DFlash2Dims::kSwaWindow) * DFlash2Dims::kHeadDim * 2ull;
                constexpr uint64_t kv_kh_stride    = uint64_t(DFlash2Dims::kSwaWindow) * DFlash2Dims::kHeadDim * 2ull;
                for (uint32_t li = 0u; li < 5u; ++li) {
                    auto* lp = de.layer_plans[de.layer_owner[li]].get();
                    for (uint32_t bi = 0u; bi < B; ++bi) {
                        const uint32_t sid = reqs[bi].slot_id;
                        const uint64_t k_li = slot_k_addr(sid) + uint64_t(li) * kv_layer_stride;
                        const uint64_t v_li = slot_v_addr(sid) + uint64_t(li) * kv_layer_stride;
                        const int bt = 200 + int(li * kMaxBatchLanes + bi) * 4;
                        lp->patch_addr(bt + 0, k_li);
                        lp->patch_addr(bt + 2, v_li);
                        if (mme_swa_W > 0u && mme_swa_W < 2048u) {
                            lp->patch_addr(bt + 1, k_li + kv_kh_stride);
                            lp->patch_addr(bt + 3, v_li + kv_kh_stride);
                        }
                    }
                }
                for (uint32_t pi = 0u; pi < de.num_body_plans; ++pi) dirty_plans.push_back(de.layer_plans[pi].get());
                for (uint32_t bi = 0u; bi < B; ++bi) de.bound_slots[bi] = reqs[bi].slot_id;
                de.bound_valid = true;
            }
            for (uint32_t pi = 0u; pi < de.num_body_plans; ++pi) chain.push_back(de.layer_plans[pi].get());
        }

        DirectPlan* hp_use = get_or_build_batch_head_plan(B, blk_sz);
        if (deferred_commit_active_) {
            if (deferred_commit_B_ >= 2u) {
                const uint64_t ck = deferred_commit_key_;
                auto emit_fn = std::move(deferred_commit_emit_);
                deferred_commit_active_ = false;
                deferred_commit_key_    = 0;
                deferred_commit_B_      = 0;
                deferred_commit_emit_   = {};
                deferred_commit_flush_  = {};
                const int cmode = df_v8_commit_mode();
                if (cmode == 2 && pcie_io_enabled_) {
                    // Mode 2: Run p_head (LM + Top16 -> PCIe RAM) chained on-device to p_commit,
                    // wake host right after p_head so CPU CandidateSelector runs 100% overlapped behind GPU p_commit!
                    async_commit_plan = get_or_build_batch_commit_only_plan(ck, emit_fn);
                } else {
                    hp_use = get_or_build_batch_head_commit_plan(B, blk_sz, ck, emit_fn, cmode == 0 ? 0 : 1);
                }
            } else {
                flush_deferred_commit();
            }
        }
        chain.push_back(hp_use);
    } else if (deferred_commit_active_) {
        flush_deferred_commit();
    }

    if (!dirty_plans.empty()) {
        __sync_synchronize();
        rt_.flush_patches(dirty_plans);
    }

    static const int df_prof = []() {
        const char* ev = std::getenv("QWEN4_DF_V8_PROF");
        return (ev && ev[0]) ? std::atoi(ev) : 0;
    }();
    const double t_gpu0 = now_us();
    uint64_t pending_commit_cr = 0ull;
    std::array<double, 8> plan_us{};
    if (df_prof >= 2 && async_commit_plan == nullptr) {
        for (size_t ci = 0; ci < chain.size() && ci < 8u; ++ci) {
            plan_us[ci] = chain[ci]->run();
        }
    } else if (async_commit_plan != nullptr) {
        uint64_t head_cr = 0ull;
        for (DirectPlan* p : chain) {
            head_cr += p->submit_async(/*chain_next=*/true);
        }
        pending_commit_cr = async_commit_plan->submit_async(/*chain_next=*/false);
        rt_.wait_async(head_cr);
    } else {
        (void)rt_.run_chain(chain);
    }
    const double t_gpu1 = now_us();

    if (!any_draft) {
        if (pending_commit_cr > 0ull) rt_.wait_async(pending_commit_cr);
        return now_us() - t_start;
    }

    // 3. Read outputs directly from PCIe Host RAM (ZERO DMA!) or download in fallback mode
    alignas(64) uint8_t out_pkt[81920];
    const float* all_cand_vals = nullptr;
    const int32_t* all_cand_ids = nullptr;
    const uint16_t* all_sel_h = nullptr;
    const bool compacted = v8_batch_ready_;
    if (pcie_io_enabled_) {
        __sync_synchronize();
        const auto* pbase = static_cast<const uint8_t*>(pcie_io_raw_);
        all_cand_vals = reinterpret_cast<const float*>(pbase + kOffBCandVals);
        all_cand_ids  = reinterpret_cast<const int32_t*>(pbase + kOffBCandIds);
        all_sel_h     = reinterpret_cast<const uint16_t*>(pbase + kOffBSelH);
    } else {
        const uint64_t sel_rows = compacted ? (uint64_t(B) * uint64_t(D)) : (uint64_t(B) * uint64_t(blk_sz));
        const uint64_t dl_bytes = 16384ull + sel_rows * uint64_t(DFlash2Dims::kSelectorRank) * 2ull;
        rt_.download_sync(d_batch_out_buf_, out_pkt, dl_bytes);
        all_cand_vals = reinterpret_cast<const float*>(out_pkt + 0ull);
        all_cand_ids  = reinterpret_cast<const int32_t*>(out_pkt + 8192ull);
        all_sel_h     = reinterpret_cast<const uint16_t*>(out_pkt + 16384ull);
    }

    // Zero-alloc reusable 31 KiB presence bitset
    thread_local std::array<uint32_t, 7760> tl_hbits{};
    thread_local std::vector<uint32_t>      tl_htouched;
    const size_t kCandLaneElems = size_t(D) * size_t(DFlash2Dims::kSelectorTopK);

    for (uint32_t bi = 0u; bi < B; ++bi) {
        const auto& r = reqs[bi];
        if (r.skip_draft) continue;
        const float*    cand_vals = all_cand_vals + size_t(bi) * kCandLaneElems;
        const int32_t*  cand_ids  = all_cand_ids  + size_t(bi) * kCandLaneElems;
        const uint16_t* sel_h     = all_sel_h +
            size_t(compacted ? (bi * D) : (bi * blk_sz + 1u)) * size_t(DFlash2Dims::kSelectorRank);

        if (r.sampling.enabled && r.sampling.temperature > 0.0f) {
            const bool need_h = (r.sampling.presence_penalty != 0.0f || r.sampling.repetition_penalty != 1.0f) &&
                                !r.history_tokens.empty();
            if (need_h) {
                tl_htouched.clear();
                for (int32_t tid : r.history_tokens) {
                    if (tid >= 0 && uint32_t(tid) < DFlash2Dims::kVocab) {
                        const uint32_t w = uint32_t(tid) >> 5;
                        const uint32_t m = 1u << (uint32_t(tid) & 31u);
                        if (tl_hbits[w] == 0u) tl_htouched.push_back(w);
                        tl_hbits[w] |= m;
                    }
                }
            }
            {
                constexpr uint32_t R = DFlash2Dims::kSelectorRank;
                constexpr uint32_t K = DFlash2Dims::kSelectorTopK;
                constexpr uint64_t kSaltDraftSample = 0xD1A542019E3779B9ull;
                const auto& ds = r.sampling;
                const float eff_scale = (ds.temp_scale > 0.0f) ? ds.temp_scale : 1.00f;
                SamplingParams qsp{};
                qsp.temperature        = ds.temperature * eff_scale;
                qsp.top_p              = ds.top_p;
                qsp.top_k              = ds.top_k;
                qsp.min_p              = ds.min_p;
                qsp.presence_penalty   = 0.0f;
                qsp.repetition_penalty = 1.0f;
                qsp.seed               = ds.seed;
                const int32_t V_cb = int32_t(h_pred_cb_.size() / R);
                const bool has_pen = (ds.presence_penalty != 0.0f || ds.repetition_penalty != 1.0f);
                int32_t prev_tok = (r.anchor_token_id >= 0 && r.anchor_token_id < V_cb) ? r.anchor_token_id : 0;
                alignas(64) float ph[R];
                alignas(64) float scores16[K];
                auto& out_dids   = outs[bi].draft_ids;
                auto& out_ddists = outs[bi].draft_dists;

                for (uint32_t step = 0u; step < D; ++step) {
                    const uint16_t* p_row = h_pred_cb_.data() + size_t(prev_tok) * R;
                    const uint16_t* h_row = sel_h + size_t(step) * R;
                    for (uint32_t ri = 0; ri < R; ++ri) {
                        ph[ri] = bf16_to_f32(f32_to_bf16_rne(bf16_to_f32(p_row[ri]) * bf16_to_f32(h_row[ri])));
                    }
                    const int32_t* cids = cand_ids + step * K;
                    const float* ulogs  = cand_vals + step * K;
                    for (uint32_t c = 0; c < K; ++c) {
                        const int32_t cid = cids[c];
                        if (cid < 0 || cid >= V_cb) {
                            scores16[c] = -3.402823466e38f;
                            continue;
                        }
                        const uint16_t* s_row = h_succ_cb_.data() + size_t(cid) * R;
                        float dot = 0.0f;
#if defined(__AVX2__) && defined(__FMA__)
                        __m256 acc0 = _mm256_setzero_ps();
                        __m256 acc1 = _mm256_setzero_ps();
                        for (uint32_t ri = 0; ri < R; ri += 16) {
                            const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s_row + ri));
                            const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s_row + ri + 8));
                            const __m256 s0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b0), 16));
                            const __m256 s1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b1), 16));
                            acc0 = _mm256_fmadd_ps(_mm256_load_ps(ph + ri),     s0, acc0);
                            acc1 = _mm256_fmadd_ps(_mm256_load_ps(ph + ri + 8), s1, acc1);
                        }
                        const __m256 sum8 = _mm256_add_ps(acc0, acc1);
                        const __m128 lo4 = _mm256_castps256_ps128(sum8);
                        const __m128 hi4 = _mm256_extractf128_ps(sum8, 1);
                        __m128 s4 = _mm_add_ps(lo4, hi4);
                        s4 = _mm_hadd_ps(s4, s4);
                        s4 = _mm_hadd_ps(s4, s4);
                        dot = _mm_cvtss_f32(s4);
#else
                        for (uint32_t ri = 0; ri < R; ++ri) dot += ph[ri] * bf16_to_f32(s_row[ri]);
#endif
                        float sc = ulogs[c] + dot;
                        if (has_pen) {
                            bool in_hist = need_h && (uint32_t(cid) < DFlash2Dims::kVocab) &&
                                           ((tl_hbits[uint32_t(cid) >> 5] & (1u << (uint32_t(cid) & 31u))) != 0u);
                            if (!in_hist) {
                                for (uint32_t j = 0; j < step; ++j) {
                                    if (out_dids[j] == cid) { in_hist = true; break; }
                                }
                            }
                            if (in_hist) {
                                if (ds.repetition_penalty != 1.0f) {
                                    sc = (sc > 0.0f) ? (sc / ds.repetition_penalty) : (sc * ds.repetition_penalty);
                                }
                                if (ds.presence_penalty != 0.0f) {
                                    sc -= ds.presence_penalty;
                                }
                            }
                        }
                        scores16[c] = sc;
                    }
                    SparseProbDist q_dist = build_filtered_dist_topk(cids, scores16, int(K), qsp, {}, true);
                    float pmax = 0.0f;
                    for (const auto& e : q_dist.entries) {
                        if (float(e.prob) > pmax) pmax = float(e.prob);
                    }
                    outs[bi].top1_prob[step] = pmax;
                    q_dist.sort_by_id();
                    const double u = deterministic_uniform01(ds.seed, ds.step_salt * 16ull + uint64_t(step), kSaltDraftSample);
                    const int32_t raw_chosen = q_dist.sample(u);
                    const int32_t chosen     = (raw_chosen >= 0 && raw_chosen < V_cb) ? raw_chosen : 0;
                    out_ddists[step] = std::move(q_dist);
                    out_dids[step]   = chosen;
                    prev_tok         = chosen;
                }
                for (uint32_t step = D; step < DFlash2Dims::kDraftSteps; ++step) {
                    out_dids[step] = 0;
                    outs[bi].top1_prob[step] = 0.0f;
                }
            }
            if (need_h) {
                for (uint32_t w : tl_htouched) tl_hbits[w] = 0u;
                tl_htouched.clear();
            }
            outs[bi].has_draft_dists = true;
            outs[bi].has_top1_prob   = true;
        } else {
            run_selector_greedy_n(r.anchor_token_id, cand_ids, cand_vals, sel_h, D,
                                  outs[bi].draft_ids, outs[bi].top1_prob.data());
            outs[bi].has_draft_dists = false;
            outs[bi].has_top1_prob   = true;
        }
    }

    if (pending_commit_cr > 0ull) {
        rt_.wait_async(pending_commit_cr);
    }
    const double t_end = now_us();
    if (df_prof >= 1) {
        static uint32_t prof_n = 0u;
        if ((++prof_n % 16u) == 0u || df_prof >= 3) {
            std::fprintf(stderr, "[DF_V8_PROF] B=%u blk=%u ctx_s=%u max_ctx=%u npl=%zu prep=%.1fus gpu=%.1fus sel=%.1fus tot=%.1fus",
                         B, blk_sz, ctx_stride, max_ctx_len, chain.size(),
                         t_gpu0 - t_start, t_gpu1 - t_gpu0, t_end - t_gpu1, t_end - t_start);
            if (df_prof >= 2) {
                std::fprintf(stderr, " plans=[");
                for (size_t ci = 0; ci < chain.size() && ci < 8u; ++ci) {
                    std::fprintf(stderr, "%s%.1f", ci ? "," : "", plan_us[ci]);
                }
                std::fprintf(stderr, "]");
            }
            std::fprintf(stderr, "\n");
        }
    }
    return t_end - t_start;
}

}  // namespace qwen4_direct
