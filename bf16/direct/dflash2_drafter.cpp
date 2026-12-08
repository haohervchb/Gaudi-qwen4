// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Qwen4-35B-A3B DFlash2 (`DFlash2DraftModel`) Speculative Drafter Implementation.
#include "dflash2_drafter.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <vector>
#if defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace qwen4_direct {

using namespace ep4_direct;

namespace {

static constexpr int kTagIngestHcat   = 1001;
static constexpr int kTagIngestPos    = 1002;
static constexpr int kTagIngestKCache = 1003;
static constexpr int kTagIngestVCache = 1004;
static constexpr int kTagDraftPos     = 2001;
static constexpr int kTagBatchIngTap  = 3001;

static constexpr std::array<uint32_t, 16> kCtxBuckets = {
    2048, 1024, 512, 256, 128, 64, 32, 16, 8, 7, 6, 5, 4, 3, 2, 1
};

inline uint32_t f32_bits(float v) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    return u;
}

inline float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = uint32_t(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t f32_to_bf16_rne(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

#if defined(__AVX512F__)
inline __m512 bf16x16_to_f32_avx512(const uint16_t* p) noexcept {
    const __m256i h = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    const __m512i w = _mm512_slli_epi32(_mm512_cvtepu16_epi32(h), 16);
    return _mm512_castsi512_ps(w);
}

inline void mul_bf16_rne_f32_256_avx512(const uint16_t* a, const uint16_t* z, float* out_az) noexcept {
    const __m512i c_7fff = _mm512_set1_epi32(0x7fff);
    const __m512i c_1 = _mm512_set1_epi32(1);
    const __m512i c_mask = _mm512_set1_epi32(int(0xffff0000u));
    for (int d = 0; d < 256; d += 16) {
        const __m512 prod = _mm512_mul_ps(bf16x16_to_f32_avx512(a + d), bf16x16_to_f32_avx512(z + d));
        const __m512i u = _mm512_castps_si512(prod);
        const __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(u, 16), c_1);
        const __m512i rounded = _mm512_and_si512(_mm512_add_epi32(_mm512_add_epi32(u, c_7fff), lsb), c_mask);
        _mm512_store_ps(out_az + d, _mm512_castsi512_ps(rounded));
    }
}

inline float dot_f32_bf16_256_avx512(const float* az, const uint16_t* b) noexcept {
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    __m512 acc2 = _mm512_setzero_ps();
    __m512 acc3 = _mm512_setzero_ps();
    for (int d = 0; d < 256; d += 64) {
        acc0 = _mm512_fmadd_ps(_mm512_load_ps(az + d +  0), bf16x16_to_f32_avx512(b + d +  0), acc0);
        acc1 = _mm512_fmadd_ps(_mm512_load_ps(az + d + 16), bf16x16_to_f32_avx512(b + d + 16), acc1);
        acc2 = _mm512_fmadd_ps(_mm512_load_ps(az + d + 32), bf16x16_to_f32_avx512(b + d + 32), acc2);
        acc3 = _mm512_fmadd_ps(_mm512_load_ps(az + d + 48), bf16x16_to_f32_avx512(b + d + 48), acc3);
    }
    const __m512 s = _mm512_add_ps(_mm512_add_ps(acc0, acc1), _mm512_add_ps(acc2, acc3));
    return _mm512_reduce_add_ps(s);
}
#endif

inline DirectTpcTensor mk_t(uint64_t addr, DType dt, uint32_t d0,
                            uint32_t d1 = 1, uint32_t d2 = 1, uint32_t d3 = 1) {
    DirectTpcTensor t{};
    t.addr = addr;
    t.dtype = dt;
    t.dims = (d3 > 1) ? 4u : ((d2 > 1) ? 3u : ((d1 > 1) ? 2u : 1u));
    if (t.dims < 2u && d1 >= 1u) t.dims = 2u;
    t.sizes[0] = d0;
    t.sizes[1] = d1;
    t.sizes[2] = d2;
    t.sizes[3] = d3;
    t.sizes[4] = 1;
    return t;
}

inline DirectTpcTensor mk_t5(uint64_t addr, DType dt,
                             uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3, uint32_t d4) {
    DirectTpcTensor t{};
    t.addr = addr;
    t.dtype = dt;
    t.dims = 5u;
    t.sizes[0] = d0;
    t.sizes[1] = d1;
    t.sizes[2] = d2;
    t.sizes[3] = d3;
    t.sizes[4] = d4;
    return t;
}

inline uint32_t max_native_batch_for_k(uint32_t K_block) noexcept {
    if (K_block == 2u) return DFlash2Dims::kMaxNativeB_K2;
    if (K_block == 3u) return DFlash2Dims::kMaxNativeB_K3;
    if (K_block == 4u) return DFlash2Dims::kMaxNativeB_K4;
    return DFlash2Dims::kMaxNativeB_K6;
}

inline uint32_t choose_batch_gqa_splits(uint32_t B, uint32_t K_block) noexcept {
    if (B > 8u) return 1u;  // B>=9 already launches >=18..64 base items across 24 TPCs!
    if (K_block == 2u || K_block == 3u || K_block == 4u) {
        switch (B) {
            case 1: return 6u;
            case 2: return 6u;
            case 3: return 4u;
            case 4: return 3u;
            case 5: return 7u;
            case 6: return 4u;
            case 7: return 5u;
            case 8: return 3u;
            default: return 1u;
        }
    }
    // K_block == 6 (q_groups = 2, 4 * B base items)
    switch (B) {
        case 1: return 6u;
        case 2: return 3u;
        case 3: return 2u;
        case 4: return 3u;
        case 5: return 6u;
        case 6: return 2u;
        case 7: return 6u;
        case 8: return 3u;
        default: return 1u;
    }
}

inline uint32_t choose_batch_topk_parts_per_slice(uint32_t Rd) noexcept {
    if (Rd <= 6u)  return 4u;
    if (Rd <= 12u) return 2u;
    return 1u;
}

inline uint64_t splitmix64(uint64_t& x) noexcept {
    uint64_t z = (x += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

}  // namespace

DFlash2Drafter::DFlash2Drafter() = default;

DFlash2Drafter::~DFlash2Drafter() {
    if (rt_ && io_batch_pcie_va_ != 0ull) {
        rt_->unmap_host_pcie(io_batch_pcie_va_);
        io_batch_pcie_va_ = 0ull;
    }
    if (io_batch_raw_) {
        std::free(io_batch_raw_);
        io_batch_raw_ = nullptr;
    }
    if (rt_ && io_pcie_va_ != 0ull) {
        rt_->unmap_host_pcie(io_pcie_va_);
        io_pcie_va_ = 0ull;
    }
    if (io_raw_) {
        std::free(io_raw_);
        io_raw_ = nullptr;
    }
}

void DFlash2Drafter::init(DirectRuntime& rt,
                          uint64_t lm_head_hbm,
                          const uint16_t* embed_host,
                          const DFlash2InitOpts& opts) {
    if (lm_head_hbm == 0ull || !embed_host) {
        throw std::invalid_argument("DFlash2Drafter::init: null lm_head_hbm or embed_host");
    }
    if (opts.kv_cap < 2048u || (opts.kv_cap & (opts.kv_cap - 1u)) != 0u) {
        throw std::invalid_argument("DFlash2Drafter::init: kv_cap must be power of 2 >= 2048");
    }
    if (opts.max_slots == 0u || opts.max_slots > DFlash2Dims::kMaxSlots) {
        throw std::invalid_argument("DFlash2Drafter::init: max_slots must be in [1..64]");
    }

    rt_ = &rt;
    lm_head_hbm_ = lm_head_hbm;
    embed_host_ = embed_host;
    kv_cap_ = opts.kv_cap;
    kv_mask_ = kv_cap_ - 1u;
    // Exact 2048 sliding window requires 2048 + 7 = 2055 live ring slots; lean kv_cap=2048 uses 2040 to prevent wrap collision!
    win_size_ = (kv_cap_ >= 2056u) ? DFlash2Dims::kSlidingWin : (kv_cap_ - 8u);
    max_pos_ = opts.max_pos;
    max_slots_ = opts.max_slots;
    use_host_code_ = opts.use_host_code;
    batch_mme_dir_ = opts.batch_mme_dir;
    cur_ctx_len_ = 0;
    ctx_len_.fill(0);

    const auto t0 = std::chrono::steady_clock::now();
    load_weights_and_tables(opts);
    allocate_buffers(opts);
    load_kernels_and_mme(opts);
    build_ingest_plans(opts.use_host_code);
    build_draft_plans(opts.use_host_code);

    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (opts.verbose) {
        std::printf(
            "[DFlash2Drafter] Ready in %.1f ms | weights=%.2f MiB HBM (host codebooks=242.5 MiB, 0 HBM) "
            "| state=%.2f MiB HBM | SRAM=%.2f MiB | kv_cap=%u win=%u max_pos=%u max_slots=%u | 1-plan stages(dir=%zu, split=%zu) host_code=%d\n",
            ms,
            double(gpu_weights_bytes_) / (1024.0 * 1024.0),
            double(state_hbm_.size()) / (1024.0 * 1024.0),
            double(sram_peak_bytes_) / (1024.0 * 1024.0),
            kv_cap_, win_size_, max_pos_, max_slots_,
            draft_plan_direct_->stage_count(),
            draft_plan_split_->stage_count(),
            int(draft_plan_split_->is_host_code()));
        std::fflush(stdout);
    }
}

void DFlash2Drafter::load_weights_and_tables(const DFlash2InitOpts& opts) {
    pack_ = std::make_unique<Ep4wLoader>(opts.ep4w_path, true);
    const auto* pred_e = pack_->find_entry("sel_pred_cb");
    const auto* succ_e = pack_->find_entry("sel_succ_cb");
    if (!pred_e || !succ_e) {
        throw std::runtime_error("DFlash2Drafter: missing sel_pred_cb / sel_succ_cb in " + opts.ep4w_path);
    }
    gpu_weights_bytes_ = pred_e->offset;
    if (gpu_weights_bytes_ == 0ull || (gpu_weights_bytes_ % kEp4wAlign) != 0ull) {
        throw std::runtime_error("DFlash2Drafter: invalid gpu_weights_bytes");
    }

    // Allocate single contiguous HBM weight arena (~511.45 MiB) and stream from mmap via pinned chunks
    weights_hbm_ = DeviceMem(rt_->device_id(), gpu_weights_bytes_);
    const uint64_t base = weights_hbm_.addr();

    const auto* fc_e = pack_->find_entry("fc");
    if (!fc_e || fc_e->offset != 0ull) {
        throw std::runtime_error("DFlash2Drafter: expected 'fc' at offset 0");
    }
    const uint8_t* mmap_base = static_cast<const uint8_t*>(pack_->host_ptr("fc"));
    constexpr uint64_t kChunk = 32ull * 1024ull * 1024ull;
    HostMem stage(rt_->device_id(), std::min(kChunk, gpu_weights_bytes_));
    for (uint64_t off = 0; off < gpu_weights_bytes_; off += kChunk) {
        const uint64_t n = std::min(kChunk, gpu_weights_bytes_ - off);
        std::memcpy(stage.data(), mmap_base + off, n);
        rt_->upload_pinned_sync(stage, base + off, n);
    }

    auto need_gpu = [&](const std::string& name) -> uint64_t {
        const auto* e = pack_->find_entry(name);
        if (!e) throw std::runtime_error("DFlash2Drafter: missing tensor " + name);
        if (e->offset + e->nbytes > gpu_weights_bytes_) {
            throw std::runtime_error("DFlash2Drafter: tensor " + name + " outside GPU region");
        }
        return base + e->offset;
    };

    w_fc_          = need_gpu("fc");
    w_hidden_norm_ = need_gpu("hidden_norm");
    w_norm_        = need_gpu("norm");
    w_sel_hp_      = need_gpu("sel_hp");
    for (uint32_t l = 0; l < DFlash2Dims::kNumLayers; ++l) {
        const std::string p = "l" + std::to_string(l) + ".";
        auto& w = lw_[l];
        w.in_norm        = need_gpu(p + "in_norm");
        w.post_norm      = need_gpu(p + "post_norm");
        w.attn_conv_base = need_gpu(p + "attn_conv_base");
        w.attn_conv_kp   = need_gpu(p + "attn_conv_kp");
        w.mlp_conv_base  = need_gpu(p + "mlp_conv_base");
        w.mlp_conv_kp    = need_gpu(p + "mlp_conv_kp");
        w.q_proj         = need_gpu(p + "q_proj");
        w.kv_proj        = need_gpu(p + "kv_proj");
        w.o_proj         = need_gpu(p + "o_proj");
        w.q_norm         = need_gpu(p + "q_norm");
        w.k_norm         = need_gpu(p + "k_norm");
        w.gate_up        = need_gpu(p + "gate_up");
        w.down           = need_gpu(p + "down");
    }

    // Zero-copy host-mmap pointers for candidate_selector codebooks (0 HBM!)
    sel_pred_cb_host_ = static_cast<const uint16_t*>(pack_->host_ptr("sel_pred_cb"));
    sel_succ_cb_host_ = static_cast<const uint16_t*>(pack_->host_ptr("sel_succ_cb"));
}

void DFlash2Drafter::allocate_buffers(const DFlash2InitOpts& opts) {
    // ---- 1. HBM state arena: RoPE cos/sin + contiguous [max_slots, 5, 2, kv_cap, 128] KV pool + packed 5L weights + scratch ----
    const uint64_t rope_tab_bytes   = uint64_t(max_pos_) * 64ull * sizeof(float);
    kv_layer_bytes_                 = uint64_t(DFlash2Dims::kHkv) * kv_cap_ * DFlash2Dims::kHeadDim * 2ull;
    kv_5l_bytes_                    = uint64_t(DFlash2Dims::kNumLayers) * kv_layer_bytes_;
    const uint64_t kv_pool_bytes    = uint64_t(max_slots_) * kv_5l_bytes_;
    const uint64_t ctx_c_bytes      = 2048ull * DFlash2Dims::kH * 2ull;
    const uint64_t ctx_kv_bytes     = 512ull * DFlash2Dims::kKvProjDim * 2ull;
    const uint64_t ctx_kv_5l_bytes  = 2048ull * (DFlash2Dims::kNumLayers * DFlash2Dims::kKvProjDim) * 2ull;
    const uint64_t w_kv_5l_bytes    = uint64_t(DFlash2Dims::kNumLayers) * DFlash2Dims::kKvProjDim * DFlash2Dims::kH * 2ull;
    const uint64_t w_knorm_5l_bytes = uint64_t(DFlash2Dims::kNumLayers) * DFlash2Dims::kHeadDim * sizeof(float);

    uint64_t off = 0;
    auto bump_hbm = [&](uint64_t bytes) -> uint64_t {
        off = align_up(off, 4096ull);
        const uint64_t r = off;
        off += align_up(bytes, 4096ull);
        return r;
    };

    const uint64_t off_cos        = bump_hbm(rope_tab_bytes);
    const uint64_t off_sin        = bump_hbm(rope_tab_bytes);
    const uint64_t off_k_5l       = bump_hbm(kv_pool_bytes);
    const uint64_t off_v_5l       = bump_hbm(kv_pool_bytes);
    const uint64_t off_ctx_c_raw  = bump_hbm(ctx_c_bytes);
    const uint64_t off_ctx_c_norm = bump_hbm(ctx_c_bytes);
    const uint64_t off_ctx_kv_raw = bump_hbm(ctx_kv_bytes);
    const uint64_t off_ctx_kv_5l  = bump_hbm(ctx_kv_5l_bytes);
    const uint64_t off_w_kv_5l    = bump_hbm(w_kv_5l_bytes);
    const uint64_t off_w_knorm_5l = bump_hbm(w_knorm_5l_bytes);
    uint64_t off_b_mme_k_hbm = 0ull;
    uint64_t off_b_mme_v_hbm = 0ull;
    if (max_slots_ > DFlash2Dims::kSramKvMaxB) {
        const uint64_t max_G_hbm = 2ull * std::min<uint64_t>(max_slots_, DFlash2Dims::kMaxNativeB_K2);
        const uint64_t gath_bytes = max_G_hbm * 2176ull * DFlash2Dims::kHeadDim * 2ull;  // <= 34.0 MiB each
        off_b_mme_k_hbm = bump_hbm(gath_bytes);
        off_b_mme_v_hbm = bump_hbm(gath_bytes);
    }

    state_hbm_ = DeviceMem(rt_->device_id(), off);
    const uint64_t sb = state_hbm_.addr();
    cos_tab_hbm_ = sb + off_cos;
    sin_tab_hbm_ = sb + off_sin;
    k_cache_5l_  = sb + off_k_5l;
    v_cache_5l_  = sb + off_v_5l;
    for (uint32_t l = 0; l < DFlash2Dims::kNumLayers; ++l) {
        k_cache_hbm_[l] = k_cache_5l_ + uint64_t(l) * kv_layer_bytes_;
        v_cache_hbm_[l] = v_cache_5l_ + uint64_t(l) * kv_layer_bytes_;
    }
    ctx_c_raw_hbm_  = sb + off_ctx_c_raw;
    ctx_c_norm_hbm_ = sb + off_ctx_c_norm;
    ctx_kv_raw_hbm_ = sb + off_ctx_kv_raw;
    ctx_kv_5l_hbm_  = sb + off_ctx_kv_5l;
    w_kv_proj_5l_   = sb + off_w_kv_5l;
    w_k_norm_5l_    = sb + off_w_knorm_5l;
    if (max_slots_ > DFlash2Dims::kSramKvMaxB) {
        b_mme_k_gath_hbm_ = sb + off_b_mme_k_hbm;
        b_mme_v_gath_hbm_ = sb + off_b_mme_v_hbm;
    }

    // Pack 5-layer kv_proj [2560, 2048] BF16 and k_norm [5, 128] F32 from mmap for 1-MME + 1-TPC ingest!
    {
        const uint64_t kv_1l_bytes = uint64_t(DFlash2Dims::kKvProjDim) * DFlash2Dims::kH * 2ull;
        const uint64_t kn_1l_bytes = uint64_t(DFlash2Dims::kHeadDim) * sizeof(float);
        std::vector<uint8_t> kv5_host(w_kv_5l_bytes);
        std::vector<uint8_t> kn5_host(w_knorm_5l_bytes);
        for (uint32_t l = 0; l < DFlash2Dims::kNumLayers; ++l) {
            const std::string p = "l" + std::to_string(l) + ".";
            std::memcpy(kv5_host.data() + uint64_t(l) * kv_1l_bytes, pack_->host_ptr(p + "kv_proj"), kv_1l_bytes);
            std::memcpy(kn5_host.data() + uint64_t(l) * kn_1l_bytes, pack_->host_ptr(p + "k_norm"),  kn_1l_bytes);
        }
        rt_->upload_sync(kv5_host.data(), w_kv_proj_5l_, w_kv_5l_bytes);
        rt_->upload_sync(kn5_host.data(), w_k_norm_5l_,  w_knorm_5l_bytes);
    }

    // Precompute exact FP32 NeoX-128 RoPE cos/sin table [max_pos, 64] and upload once!
    std::vector<float> inv_freq(64);
    for (int d = 0; d < 64; ++d) {
        inv_freq[d] = 1.0f / std::pow(DFlash2Dims::kRopeTheta, float(2 * d) / 128.0f);
    }
    std::vector<float> cos_host(size_t(max_pos_) * 64);
    std::vector<float> sin_host(size_t(max_pos_) * 64);
    for (uint32_t p = 0; p < max_pos_; ++p) {
        const float pf = float(p);
        float* cp = cos_host.data() + size_t(p) * 64;
        float* sp = sin_host.data() + size_t(p) * 64;
        for (int d = 0; d < 64; ++d) {
            const float ang = pf * inv_freq[d];
            cp[d] = std::cos(ang);
            sp[d] = std::sin(ang);
        }
    }
    rt_->upload_sync(cos_host.data(), cos_tab_hbm_, rope_tab_bytes);
    rt_->upload_sync(sin_host.data(), sin_tab_hbm_, rope_tab_bytes);

    // ---- 2. PCIe-mapped 64 KiB host IO arena (embed_blk + top16_vals + top16_idx) ----
    io_bytes_ = 65536ull;
    if (posix_memalign(&io_raw_, 4096, io_bytes_) != 0 || !io_raw_) {
        throw std::runtime_error("DFlash2Drafter: posix_memalign failed for io_raw_");
    }
    std::memset(io_raw_, 0, io_bytes_);
    io_pcie_va_ = rt_->map_host_pcie(io_raw_, io_bytes_);
    if (io_pcie_va_ == 0ull) {
        throw std::runtime_error("DFlash2Drafter: map_host_pcie failed");
    }

    auto* base_b = static_cast<uint8_t*>(io_raw_);
    embed_blk_host_  = reinterpret_cast<uint16_t*>(base_b + 0);
    top16_vals_host_ = reinterpret_cast<float*>(base_b + 32768);
    top16_idx_host_  = reinterpret_cast<int32_t*>(base_b + 36864);
    z_proj_host_     = reinterpret_cast<uint16_t*>(base_b + 40960);
    embed_blk_va_    = io_pcie_va_ + 0;
    top16_vals_va_   = io_pcie_va_ + 32768;
    top16_idx_va_    = io_pcie_va_ + 36864;
    z_proj_va_       = io_pcie_va_ + 40960;

    // Pre-fill rows 1..7 of embed_blk with <|MASK|> token (248077) ONCE!
    const uint16_t* mask_emb = embed_host_ + size_t(DFlash2Dims::kMaskTokenId) * DFlash2Dims::kH;
    for (uint32_t j = 1; j < DFlash2Dims::kBlockSize; ++j) {
        std::memcpy(embed_blk_host_ + size_t(j) * DFlash2Dims::kH, mask_emb, DFlash2Dims::kH * sizeof(uint16_t));
    }

    // ---- 3. SRAM layout (~4.4 MiB out of 48 MiB) ----
    SramBump sram(rt_->sram_base(), opts.sram_offset);
    x_sram_               = sram.alloc("df2_x",         8ull * 2048 * 2);
    r_sram_               = sram.alloc("df2_r",         8ull * 2048 * 2);
    h_sram_               = sram.alloc("df2_h",         8ull * 2048 * 2);
    h2_sram_              = sram.alloc("df2_h2",        8ull * 2048 * 2);
    delta_sram_           = sram.alloc("df2_delta",     8ull * 512 * 2);
    q_raw_sram_           = sram.alloc("df2_q_raw",     8ull * 2048 * 2);
    kv_raw_sram_          = sram.alloc("df2_kv_raw",    8ull * 512 * 2);
    q_rot_sram_           = sram.alloc("df2_q_rot",     8ull * 16 * 128 * 2);
    part_o_sram_          = sram.alloc("df2_part_o",    128ull * DFlash2Dims::kGqaSplits * DFlash2Dims::kHq * 8ull * 4ull);
    part_m_sram_          = sram.alloc("df2_part_m",    uint64_t(DFlash2Dims::kGqaSplits) * DFlash2Dims::kHq * 8ull * 4ull);
    part_l_sram_          = sram.alloc("df2_part_l",    uint64_t(DFlash2Dims::kGqaSplits) * DFlash2Dims::kHq * 8ull * 4ull);
    attn_out_sram_        = sram.alloc("df2_attn_out",  8ull * 2048 * 2);
    gate_up_sram_         = sram.alloc("df2_gate_up",   8ull * 12288 * 2);
    swiglu_sram_          = sram.alloc("df2_swiglu",    8ull * 6144 * 2);
    logits_sram_          = sram.alloc("df2_logits",    7ull * DFlash2Dims::kVocab * 2);
    top16_part_vals_sram_ = sram.alloc("df2_tk_pvals",  7ull * DFlash2Dims::kTopkParts * 16 * 4);
    top16_part_idx_sram_  = sram.alloc("df2_tk_pidx",   7ull * DFlash2Dims::kTopkParts * 16 * 4);
    mme_q_grp_sram_       = sram.alloc("df2_mme_q",     2ull * 64 * 128 * 2);
    mme_k_gath_sram_      = sram.alloc("df2_mme_k",     2ull * 2176 * 128 * 2);
    mme_v_gath_sram_      = sram.alloc("df2_mme_v",     2ull * 2176 * 128 * 2);
    mme_s_sram_           = sram.alloc("df2_mme_s",     2ull * 64 * 2176 * 4);
    mme_p_sram_           = sram.alloc("df2_mme_p",     2ull * 64 * 2176 * 2);
    mme_pv_sram_          = sram.alloc("df2_mme_pv",    2ull * 64 * 128 * 4);
    mme_m_sram_           = sram.alloc("df2_mme_m",     2ull * 64 * 4);
    mme_l_sram_           = sram.alloc("df2_mme_l",     2ull * 64 * 4);
    sram.assert_fits();
    sram_peak_bytes_ = sram.peak;

    // ---- 4. Batched PCIe IO arena & time-multiplexed SRAM (ONLY when max_slots_ > 1!) ----
    if (max_slots_ > 1u) {
        io_batch_bytes_ = 2097152ull;  // 2.0 MiB page-aligned PCIe host IO arena (K=2/3/4/6 up to B=64/32/32/16!)
        if (posix_memalign(&io_batch_raw_, 4096, io_batch_bytes_) != 0 || !io_batch_raw_) {
            throw std::runtime_error("DFlash2Drafter: posix_memalign failed for io_batch_raw_");
        }
        std::memset(io_batch_raw_, 0, io_batch_bytes_);
        io_batch_pcie_va_ = rt_->map_host_pcie(io_batch_raw_, io_batch_bytes_);
        if (io_batch_pcie_va_ == 0ull) {
            throw std::runtime_error("DFlash2Drafter: map_host_pcie failed for io_batch_raw_");
        }
        auto* bb = static_cast<uint8_t*>(io_batch_raw_);
        constexpr uint64_t kOffEmbK2   = 0ull;        // 128 * 2048 * 2 = 524288 (B<=64, K=2)
        constexpr uint64_t kOffEmbK3   = 524288ull;   //  96 * 2048 * 2 = 393216 (B<=32, K=3)
        constexpr uint64_t kOffEmbK4   = 917504ull;   // 128 * 2048 * 2 = 524288 (B<=32, K=4)
        constexpr uint64_t kOffEmbK6   = 1441792ull;  //  96 * 2048 * 2 = 393216 (B<=16, K=6)
        constexpr uint64_t kOffMeta    = 1835008ull;  // 6 * 128 * 4 = 3072 (4 KiB slot)
        constexpr uint64_t kOffTkVals  = 1839104ull;  // 96 * 16 * 4 = 6144 (8 KiB slot)
        constexpr uint64_t kOffTkIdx   = 1847296ull;  // 96 * 16 * 4 = 6144 (8 KiB slot)
        constexpr uint64_t kOffZProj   = 1855488ull;  // 96 * 256 * 2 = 49152 (ends at 1904640 <= 2097152)
        b_embed_k2_host_   = reinterpret_cast<uint16_t*>(bb + kOffEmbK2);
        b_embed_k3_host_   = reinterpret_cast<uint16_t*>(bb + kOffEmbK3);
        b_embed_k4_host_   = reinterpret_cast<uint16_t*>(bb + kOffEmbK4);
        b_embed_k6_host_   = reinterpret_cast<uint16_t*>(bb + kOffEmbK6);
        b_meta_host_       = reinterpret_cast<int32_t*>(bb + kOffMeta);
        b_top16_vals_host_ = reinterpret_cast<float*>(bb + kOffTkVals);
        b_top16_idx_host_  = reinterpret_cast<int32_t*>(bb + kOffTkIdx);
        b_z_proj_host_     = reinterpret_cast<uint16_t*>(bb + kOffZProj);
        b_embed_k2_va_     = io_batch_pcie_va_ + kOffEmbK2;
        b_embed_k3_va_     = io_batch_pcie_va_ + kOffEmbK3;
        b_embed_k4_va_     = io_batch_pcie_va_ + kOffEmbK4;
        b_embed_k6_va_     = io_batch_pcie_va_ + kOffEmbK6;
        b_meta_va_         = io_batch_pcie_va_ + kOffMeta;
        b_top16_vals_va_   = io_batch_pcie_va_ + kOffTkVals;
        b_top16_idx_va_    = io_batch_pcie_va_ + kOffTkIdx;
        b_z_proj_va_       = io_batch_pcie_va_ + kOffZProj;

        // Pre-fill ALL non-anchor rows (local_j >= 1) with <|MASK|> ONCE for K=2, K=3, K=4, and K=6!
        for (uint32_t b = 0; b < DFlash2Dims::kMaxNativeB_K2; ++b) {
            std::memcpy(b_embed_k2_host_ + size_t(b * 2u + 1u) * DFlash2Dims::kH,
                        mask_emb, DFlash2Dims::kH * sizeof(uint16_t));
        }
        for (uint32_t b = 0; b < DFlash2Dims::kMaxNativeB_K3; ++b) {
            for (uint32_t j = 1; j < 3u; ++j) {
                std::memcpy(b_embed_k3_host_ + size_t(b * 3u + j) * DFlash2Dims::kH,
                            mask_emb, DFlash2Dims::kH * sizeof(uint16_t));
            }
        }
        for (uint32_t b = 0; b < DFlash2Dims::kMaxNativeB_K4; ++b) {
            for (uint32_t j = 1; j < 4u; ++j) {
                std::memcpy(b_embed_k4_host_ + size_t(b * 4u + j) * DFlash2Dims::kH,
                            mask_emb, DFlash2Dims::kH * sizeof(uint16_t));
            }
        }
        for (uint32_t b = 0; b < DFlash2Dims::kMaxNativeB_K6; ++b) {
            for (uint32_t j = 1; j < 6u; ++j) {
                std::memcpy(b_embed_k6_host_ + size_t(b * 6u + j) * DFlash2Dims::kH,
                            mask_emb, DFlash2Dims::kH * sizeof(uint16_t));
            }
        }

        const uint64_t nb_k2  = std::min<uint64_t>(max_slots_, DFlash2Dims::kMaxNativeB_K2);
        const uint64_t nb_k3  = std::min<uint64_t>(max_slots_, DFlash2Dims::kMaxNativeB_K3);
        const uint64_t nb_k4  = std::min<uint64_t>(max_slots_, DFlash2Dims::kMaxNativeB_K4);
        const uint64_t nb_k6  = std::min<uint64_t>(max_slots_, DFlash2Dims::kMaxNativeB_K6);
        const uint64_t max_R  = std::max({nb_k2 * 2ull, nb_k3 * 3ull, nb_k4 * 4ull, nb_k6 * 6ull});
        const uint64_t max_Rd = std::max({nb_k2 * 1ull, nb_k3 * 2ull, nb_k4 * 3ull, nb_k6 * 5ull});
        const uint64_t max_G_sram = std::min<uint64_t>(max_slots_, DFlash2Dims::kSramKvMaxB) * 2ull;
        SramBump sram_b(rt_->sram_base(), opts.sram_offset);
        b_x_sram_           = sram_b.alloc("df2b_x",        max_R * 2048ull * 2ull);
        b_r_sram_           = sram_b.alloc("df2b_r",        max_R * 2048ull * 2ull);
        b_h_sram_           = sram_b.alloc("df2b_h",        max_R * 2048ull * 2ull);
        b_h2_sram_          = sram_b.alloc("df2b_h2",       max_R * 2048ull * 2ull);
        b_h_draft_sram_     = sram_b.alloc("df2b_hdraft",   max_Rd * 2048ull * 2ull);
        b_delta_sram_       = sram_b.alloc("df2b_delta",    max_R * 512ull * 2ull);
        b_q_raw_sram_       = sram_b.alloc("df2b_q_raw",    max_R * 2048ull * 2ull);
        b_kv_raw_sram_      = sram_b.alloc("df2b_kv_raw",   max_R * 512ull * 2ull);
        b_q_rot_sram_       = sram_b.alloc("df2b_q_rot",    max_R * 16ull * 128ull * 2ull);
        b_attn_out_sram_    = sram_b.alloc("df2b_attn_out", max_R * 2048ull * 2ull);
        b_gate_up_sram_     = sram_b.alloc("df2b_gate_up",  max_R * 12288ull * 2ull);
        b_swiglu_sram_      = sram_b.alloc("df2b_swiglu",   max_R * 6144ull * 2ull);

        // Time-multiplexed sub-pools starting right after persistent layer scratch (9.625 MiB @ R=128):
        //   (a) TPC Split-KV partial buffers (used only in ForceSplit, <= 12.3 MiB)
        //   (b) Batched MME BGEMM attention buffers for B <= 8 (ALL in SRAM, peak ~36.8 MiB << 48 MiB!)
        //   (c) Batched MME BGEMM attention buffers for B >  8 (K/V in HBM, Q/S/P/PV/L in SRAM, peak ~36.6 MiB << 48 MiB!)
        //   (d) Double-buffered 2-slice lm_head logits + top-16 partials (AFTER Layer 4, peak ~21.4 MiB << 48 MiB!)
        const uint64_t after_layers_off = sram_b.peak;

        const uint64_t max_gs_r = std::max<uint64_t>(7ull * std::min<uint64_t>(max_slots_, 8ull) * 6ull, max_R);
        SramBump sram_sp(rt_->sram_base(), after_layers_off);
        b_part_o_sram_      = sram_sp.alloc("df2b_part_o",   128ull * 16ull * max_gs_r * 4ull);
        b_part_m_sram_      = sram_sp.alloc("df2b_part_m",   16ull * max_gs_r * 4ull);
        b_part_l_sram_      = sram_sp.alloc("df2b_part_l",   16ull * max_gs_r * 4ull);
        sram_sp.assert_fits();

        SramBump sram_mme(rt_->sram_base(), after_layers_off);
        b_mme_q_grp_sram_   = sram_mme.alloc("df2b_mme_q",   max_G_sram * 48ull * 128ull * 2ull);
        b_mme_k_gath_sram_  = sram_mme.alloc("df2b_mme_k",   max_G_sram * 2176ull * 128ull * 2ull);
        b_mme_v_gath_sram_  = sram_mme.alloc("df2b_mme_v",   max_G_sram * 2176ull * 128ull * 2ull);
        b_mme_s_sram_       = sram_mme.alloc("df2b_mme_s",   max_G_sram * 48ull * 2176ull * 4ull);
        b_mme_p_sram_       = sram_mme.alloc("df2b_mme_p",   max_G_sram * 48ull * 2176ull * 2ull);
        b_mme_pv_sram_      = sram_mme.alloc("df2b_mme_pv",  max_G_sram * 48ull * 128ull * 4ull);
        b_mme_l_sram_       = sram_mme.alloc("df2b_mme_l",   max_G_sram * 48ull * 4ull);
        sram_mme.assert_fits();

        uint64_t mme_big_peak = 0ull;
        if (max_slots_ > DFlash2Dims::kSramKvMaxB) {
            // For B > 8: K=2 (B<=64 -> 2*B*16 <= 2048), K=3 (B<=32 -> 1536), K=4 (B<=32 -> 2048), K=6 (B<=16 -> 1536)
            const uint64_t max_GQ_big = std::max({nb_k2 * 32ull, nb_k3 * 48ull, nb_k4 * 64ull, nb_k6 * 96ull});
            SramBump sram_big(rt_->sram_base(), after_layers_off);
            b_mme_q_grp_big_sram_ = sram_big.alloc("df2b_mme_q_big",  max_GQ_big * 128ull * 2ull);
            b_mme_s_big_sram_     = sram_big.alloc("df2b_mme_s_big",  max_GQ_big * 2176ull * 4ull);
            b_mme_p_big_sram_     = sram_big.alloc("df2b_mme_p_big",  max_GQ_big * 2176ull * 2ull);
            b_mme_pv_big_sram_    = sram_big.alloc("df2b_mme_pv_big", max_GQ_big * 128ull * 4ull);
            b_mme_l_big_sram_     = sram_big.alloc("df2b_mme_l_big",  max_GQ_big * 4ull);
            sram_big.assert_fits();
            mme_big_peak = sram_big.peak;
        }

        SramBump sram_head(rt_->sram_base(), after_layers_off);
        b_logits_sram_      = sram_head.alloc("df2b_logits",   2ull * max_Rd * DFlash2Dims::kLmSliceCols * 2ull);
        b_top16_pvals_sram_ = sram_head.alloc("df2b_tk_pvals", max_Rd * 32ull * 16ull * 4ull);
        b_top16_pidx_sram_  = sram_head.alloc("df2b_tk_pidx",  max_Rd * 32ull * 16ull * 4ull);
        sram_head.assert_fits();

        SramBump sram_ing(rt_->sram_base(), opts.sram_offset);
        b_ing_tap_sram_    = sram_ing.alloc("df2b_ing_tap",   uint64_t(DFlash2Dims::kMaxBatchIngR) * DFlash2Dims::kTapCatH * 2ull);
        b_ing_c_raw_sram_  = sram_ing.alloc("df2b_ing_craw",  uint64_t(DFlash2Dims::kMaxBatchIngR) * DFlash2Dims::kH * 2ull);
        b_ing_c_norm_sram_ = sram_ing.alloc("df2b_ing_cnorm", uint64_t(DFlash2Dims::kMaxBatchIngR) * DFlash2Dims::kH * 2ull);
        b_ing_kv_5l_sram_  = sram_ing.alloc("df2b_ing_kv5l",  uint64_t(DFlash2Dims::kMaxBatchIngR) * (DFlash2Dims::kNumLayers * DFlash2Dims::kKvProjDim) * 2ull);
        sram_ing.assert_fits();

        sram_peak_bytes_ = std::max({sram_peak_bytes_, sram_sp.peak, sram_mme.peak, mme_big_peak, sram_head.peak, sram_ing.peak});
    }
}

void DFlash2Drafter::load_kernels_and_mme(const DFlash2InitOpts& opts) {
    const std::string& kd = opts.kernel_dir;
    isa_rmsnorm_1c_        = rt_->load_tpc_elf(kd + "/df2_rmsnorm_1c.o");
    isa_grouped_conv_      = rt_->load_tpc_elf(kd + "/df2_grouped_conv.o");
    isa_qknorm_neox128_kv_ = rt_->load_tpc_elf(kd + "/df2_qknorm_neox128_kv.o");
    isa_flash_gqa_d128_    = rt_->load_tpc_elf(kd + "/df2_flash_gqa_d128.o");
    isa_swiglu_6144_       = rt_->load_tpc_elf(kd + "/df2_swiglu_6144.o");
    isa_vocab_top16_       = rt_->load_tpc_elf(kd + "/df2_vocab_top16.o");
    isa_conv_fin_res_norm_ = rt_->load_tpc_elf(kd + "/df2_conv_fin_res_norm.o");
    isa_flash_gqa_split_   = rt_->load_tpc_elf(kd + "/df2_flash_gqa_split.o");
    isa_flash_gqa_merge_   = rt_->load_tpc_elf(kd + "/df2_flash_gqa_merge.o");
    isa_mme_gather_d128_   = rt_->load_tpc_elf(kd + "/df2_mme_gather_d128.o");
    isa_mme_softmax_d128_  = rt_->load_tpc_elf(kd + "/df2_mme_softmax_d128.o");
    isa_mme_finalize_d128_ = rt_->load_tpc_elf(kd + "/df2_mme_finalize_d128.o");
    isa_kp_conv_s0_        = rt_->load_tpc_elf(kd + "/df2_kp_conv_s0.o");
    isa_kp_s1_             = rt_->load_tpc_elf(kd + "/df2_kp_s1.o");
    isa_qknorm_mme16_      = rt_->load_tpc_elf(kd + "/df2_qknorm_mme16.o");
    isa_ingest_knorm_5l_   = rt_->load_tpc_elf(kd + "/df2_ingest_knorm_5l.o");

    const std::string& md = opts.mme_dir;
    for (uint32_t R : kCtxBuckets) {
        const std::string rs = "_R" + std::to_string(R);
        mme_fc_[R]         = MmeTemplate::load_dir(md + "/fc" + rs);
        if (R <= 512u) mme_kv_proj_[R] = MmeTemplate::load_dir(md + "/kv_proj" + rs);
        mme_kv_proj_5l_[R] = MmeTemplate::load_dir(md + "/kv_proj_5L" + rs);
    }
    mme_kp_r8_         = MmeTemplate::load_dir(md + "/kp_R8");
    mme_qo_r8_         = MmeTemplate::load_dir(md + "/qo_R8");
    mme_gate_up_r8_    = MmeTemplate::load_dir(md + "/gate_up_R8");
    mme_down_r8_       = MmeTemplate::load_dir(md + "/down_R8");
    mme_sel_hp_r7_     = MmeTemplate::load_dir(md + "/sel_hp_R7");
    mme_lm_head_s8_r7_ = MmeTemplate::load_dir(md + "/lm_head_s8_R7");
    mme_qk_512_        = MmeTemplate::load_dir(md + "/df2_qk_f32_Q8_K512");
    mme_pv_512_        = MmeTemplate::load_dir(md + "/df2_pv_f32_Q8_K512");
    mme_qk_1024_       = MmeTemplate::load_dir(md + "/df2_qk_f32_Q8_K1024");
    mme_pv_1024_       = MmeTemplate::load_dir(md + "/df2_pv_f32_Q8_K1024");
    mme_qk_2176_       = MmeTemplate::load_dir(md + "/df2_qk_f32_Q8_K2176");
    mme_pv_2176_       = MmeTemplate::load_dir(md + "/df2_pv_f32_Q8_K2176");

    if (max_slots_ > 1u) {
        const std::string& bkd = opts.batch_kernel_dir;
        isa_b_grouped_conv_      = rt_->load_tpc_elf(bkd + "/df2_batch_grouped_conv.o");
        isa_b_conv_fin_res_norm_ = rt_->load_tpc_elf(bkd + "/df2_batch_conv_fin_res_norm.o");
        isa_b_qknorm_rope_       = rt_->load_tpc_elf(bkd + "/df2_batch_qknorm_rope.o");
        isa_b_attn_split_        = rt_->load_tpc_elf(bkd + "/df2_batch_attn_split.o");
        isa_b_attn_merge_        = rt_->load_tpc_elf(bkd + "/df2_batch_attn_merge.o");
        isa_b_tap_gather_        = rt_->load_tpc_elf(bkd + "/df2_batch_tap_gather.o");
        isa_b_ingest_knorm_5l_   = rt_->load_tpc_elf(bkd + "/df2_batch_ingest_knorm_5l.o");
        isa_b_vocab_top16_       = rt_->load_tpc_elf(bkd + "/df2_batch_vocab_top16.o");
        isa_b_mme_gather_        = rt_->load_tpc_elf(bkd + "/df2_batch_mme_gather.o");
        isa_b_qknorm_mme_        = rt_->load_tpc_elf(bkd + "/df2_batch_qknorm_mme.o");
        isa_b_mme_softmax_       = rt_->load_tpc_elf(bkd + "/df2_batch_mme_softmax.o");
        isa_b_mme_finalize_      = rt_->load_tpc_elf(bkd + "/df2_batch_mme_finalize.o");
    }
}

void DFlash2Drafter::build_ingest_plans(bool use_host_code) {
    for (uint32_t R : kCtxBuckets) {
        auto plan = std::make_unique<DirectPlan>(*rt_);
        plan->set_host_code(use_host_code);

        const auto& fc_t  = mme_fc_.at(R);
        const auto& kv5_t = mme_kv_proj_5l_.at(R);
        const uint32_t tpc_r  = std::min(R, 24u);
        const uint32_t tpc_8r = std::min(8u * R, 24u);

        // Stage 0: fc MME [R, 10240] x [2048, 10240]^T -> ctx_c_raw [R, 2048]
        plan->add_mme(fc_t, /*a=*/0ull, w_fc_, ctx_c_raw_hbm_, 0ull,
                      /*wait=*/-1, 0u, /*sig=*/0, {kTagIngestHcat, -1, -1, -1});

        // Stage 1: hidden_norm (1-centered, flags=0) -> ctx_c_norm [2048, R]
        {
            const std::array<DirectTpcTensor, 5> ts = {
                mk_t(ctx_c_raw_hbm_,  DType::BF16, 2048, R),
                mk_t(ctx_c_raw_hbm_,  DType::BF16, 2048, R),  // dummy unread
                mk_t(w_hidden_norm_,  DType::F32,  2048, 1),
                mk_t(ctx_c_norm_hbm_, DType::BF16, 2048, R),
                mk_t(ctx_c_norm_hbm_, DType::BF16, 2048, R),  // dummy unwritten
            };
            const std::array<uint32_t, 2> srfs = {f32_bits(DFlash2Dims::kRmsEps), 0u};
            plan->add_tpc(isa_rmsnorm_1c_, ts, srfs, R, tpc_r,
                          /*wait=*/0, fc_t.signal_count, /*sig=*/1, 0xf, {}, {}, 0);
        }

        // Stage 2: Fused 5-layer kv_proj MME [R, 2048] x [2560, 2048]^T -> ctx_kv_5l_hbm_ [R, 2560]
        plan->add_mme(kv5_t, ctx_c_norm_hbm_, w_kv_proj_5l_, ctx_kv_5l_hbm_, 0ull,
                      /*wait=*/1, tpc_r, /*sig=*/2);

        // Stage 3: Fused 5-layer K-norm + NeoX-128 RoPE + ring KV scatter into k_cache_5l_ / v_cache_5l_!
        {
            const std::array<DirectTpcTensor, 6> ts = {
                mk_t(ctx_kv_5l_hbm_, DType::BF16, 2560, R),
                mk_t(w_k_norm_5l_,   DType::F32,  128, DFlash2Dims::kNumLayers),
                mk_t(cos_tab_hbm_,   DType::F32,  64, max_pos_),
                mk_t(sin_tab_hbm_,   DType::F32,  64, max_pos_),
                mk_t(k_cache_5l_,    DType::BF16, 128, kv_cap_, 2, DFlash2Dims::kNumLayers),
                mk_t(v_cache_5l_,    DType::BF16, 128, kv_cap_, 2, DFlash2Dims::kNumLayers),
            };
            const std::array<uint32_t, 3> srfs = {
                f32_bits(DFlash2Dims::kRmsEps),
                0u,       // pos_start (patched via kTagIngestPos!)
                kv_mask_,
            };
            const std::array<int, 6> t_tags   = {-1, -1, -1, -1, kTagIngestKCache, kTagIngestVCache};
            const std::array<int, 3> srf_tags = {-1, kTagIngestPos, -1};
            plan->add_tpc(isa_ingest_knorm_5l_, ts, srfs, 8u * R, tpc_8r,
                          /*wait=*/2, kv5_t.signal_count, /*sig=*/-1, 0xf, t_tags, srf_tags, 0);
        }

        plan->prepare();
        if (!plan->is_host_code()) plan->pin_shadow();
        ingest_plans_[R] = std::move(plan);
    }
}

std::unique_ptr<DirectPlan> DFlash2Drafter::build_single_draft_plan(bool use_split_kv, bool use_host_code, uint32_t mme_ck) {
    constexpr uint32_t B  = DFlash2Dims::kBlockSize;          // 8
    constexpr uint32_t R7 = DFlash2Dims::kDraftTokens;        // 7
    constexpr uint32_t S  = DFlash2Dims::kLmSlices;           // 8
    constexpr uint32_t SC = DFlash2Dims::kLmSliceCols;        // 31040
    constexpr uint32_t PS = DFlash2Dims::kTopkPartsPerSlice;  // 3
    constexpr uint32_t P  = DFlash2Dims::kTopkParts;          // 24
    constexpr uint32_t M  = P * DFlash2Dims::kSelTopK;        // 384
    constexpr uint32_t GS = DFlash2Dims::kGqaSplits;          // 6
    const auto& kv8 = mme_kv_proj_.at(B);

    auto plan = std::make_unique<DirectPlan>(*rt_);
    plan->set_host_code(use_host_code);

    int next_sob = 0;
    int prev_sob = -1;
    uint32_t prev_tgt = 0u;

    // Layer 0 input_layernorm on PCIe-mapped embed_blk_va_ -> h_sram_ (wait_sob = -1 -> 0 monitors!)
    {
        const int sob_in = next_sob++;
        const std::array<DirectTpcTensor, 5> ts = {
            mk_t(embed_blk_va_,  DType::BF16, 2048, B),
            mk_t(x_sram_,        DType::BF16, 2048, B),  // dummy unread
            mk_t(lw_[0].in_norm, DType::F32,  2048, 1),
            mk_t(h_sram_,        DType::BF16, 2048, B),
            mk_t(x_sram_,        DType::BF16, 2048, B),  // dummy unwritten
        };
        const std::array<uint32_t, 2> srfs = {f32_bits(DFlash2Dims::kRmsEps), 0u};
        plan->add_tpc(isa_rmsnorm_1c_, ts, srfs, B, 8u, -1, 0u, sob_in, 0xf, {}, {}, 0);
        prev_sob = sob_in;
        prev_tgt = 8u;
    }

    // All 5 transformer layers packed sequentially into THIS SINGLE DirectPlan!
    for (uint32_t l = 0; l < DFlash2Dims::kNumLayers; ++l) {
        const auto& w = lw_[l];
        const uint64_t x_res_va = (l == 0u) ? embed_blk_va_ : x_sram_;

        // 1+2. FUSED attention_conv.kp(side=0) + grouped_conv(side=0): h_sram_ -> h2_sram_ (16 TPCs, 0 MME!)
        const int sob_cp1 = next_sob++;
        {
            const std::array<DirectTpcTensor, 4> ts = {
                mk_t(h_sram_,          DType::BF16, 2048, B),
                mk_t(w.attn_conv_kp,   DType::BF16, 2048, DFlash2Dims::kConvKpDim),
                mk_t(w.attn_conv_base, DType::F32,  2048, 2, 2),
                mk_t(h2_sram_,         DType::BF16, 2048, B),
            };
            plan->add_tpc(isa_kp_conv_s0_, ts, {}, 16u, 16u, prev_sob, prev_tgt, sob_cp1, 0xf, {}, {}, 0);
        }

        // 3 & 4. q_proj + kv_proj MMEs back-to-back (+ overlapped layer-0 context KV gather on idle TPCs!)
        const int sob_qkv = next_sob++;
        plan->add_mme(mme_qo_r8_, h2_sram_, w.q_proj,  q_raw_sram_,  0ull, sob_cp1, 16u, sob_qkv);
        plan->add_mme(kv8,        h2_sram_, w.kv_proj, kv_raw_sram_, 0ull, -1, 0u, sob_qkv);
        uint32_t qkv_sig = mme_qo_r8_.signal_count + kv8.signal_count;
        if (l == 0u && mme_ck != 0u) {
            const std::array<DirectTpcTensor, 6> ts = {
                mk_t(q_rot_sram_,     DType::BF16, 128, 16, B),       // unused in ctx_only
                mk_t(k_cache_hbm_[0], DType::BF16, 128, kv_cap_, 2),
                mk_t(v_cache_hbm_[0], DType::BF16, 128, kv_cap_, 2),
                mk_t(mme_q_grp_sram_, DType::BF16, 128, 8, B, 2),     // unused in ctx_only
                mk_t(mme_k_gath_sram_,DType::BF16, 128, mme_ck, 2),
                mk_t(mme_v_gath_sram_,DType::BF16, 128, mme_ck, 2),
            };
            const std::array<uint32_t, 4> srfs = {0u, kv_mask_, win_size_, 1u}; // ctx_only=1
            const std::array<int, 4> srf_tags = {kTagDraftPos, -1, -1, -1};
            plan->add_tpc(isa_mme_gather_d128_, ts, srfs, mme_ck, 24u, sob_cp1, 16u, sob_qkv, 0xf, {}, srf_tags, 0);
            qkv_sig += 24u;
        }

        // 5. q_norm + k_norm + full 128-dim NeoX RoPE + ring KV scatter
        //    For MME attention: 16-TPC MME-direct writes mme_q_grp_sram_ + dual-scatters draft KV to SRAM gather!
        const int sob_qk = next_sob++;
        uint32_t qk_sig = 8u;
        if (mme_ck != 0u) {
            const std::array<DirectTpcTensor, 11> ts = {
                mk_t(q_raw_sram_,     DType::BF16, 2048, B),
                mk_t(kv_raw_sram_,    DType::BF16, 512, B),
                mk_t(w.q_norm,        DType::F32,  128, 1),
                mk_t(w.k_norm,        DType::F32,  128, 1),
                mk_t(cos_tab_hbm_,    DType::F32,  64, max_pos_),
                mk_t(sin_tab_hbm_,    DType::F32,  64, max_pos_),
                mk_t(mme_q_grp_sram_, DType::BF16, 128, 8, B, 2),
                mk_t(k_cache_hbm_[l], DType::BF16, 128, kv_cap_, 2),
                mk_t(v_cache_hbm_[l], DType::BF16, 128, kv_cap_, 2),
                mk_t(mme_k_gath_sram_,DType::BF16, 128, mme_ck, 2),
                mk_t(mme_v_gath_sram_,DType::BF16, 128, mme_ck, 2),
            };
            const std::array<uint32_t, 3> srfs = {
                f32_bits(DFlash2Dims::kRmsEps),
                0u,  // pos_L (patched!)
                kv_mask_,
            };
            const std::array<int, 3> srf_tags = {-1, kTagDraftPos, -1};
            plan->add_tpc(isa_qknorm_mme16_, ts, srfs, 16u, 16u, sob_qkv, qkv_sig, sob_qk, 0xf, {}, srf_tags, 0);
            qk_sig = 16u;
        } else {
            const std::array<DirectTpcTensor, 9> ts = {
                mk_t(q_raw_sram_,     DType::BF16, 2048, B),
                mk_t(kv_raw_sram_,    DType::BF16, 512, B),
                mk_t(w.q_norm,        DType::F32,  128, 1),
                mk_t(w.k_norm,        DType::F32,  128, 1),
                mk_t(cos_tab_hbm_,    DType::F32,  64, max_pos_),
                mk_t(sin_tab_hbm_,    DType::F32,  64, max_pos_),
                mk_t(q_rot_sram_,     DType::BF16, 128, 16, B),
                mk_t(k_cache_hbm_[l], DType::BF16, 128, kv_cap_, 2),
                mk_t(v_cache_hbm_[l], DType::BF16, 128, kv_cap_, 2),
            };
            const std::array<uint32_t, 4> srfs = {
                f32_bits(DFlash2Dims::kRmsEps),
                0u,  // pos_L (patched!)
                kv_mask_,
                1u,  // do_q = 1
            };
            const std::array<int, 4> srf_tags = {-1, kTagDraftPos, -1, -1};
            plan->add_tpc(isa_qknorm_neox128_kv_, ts, srfs, B, 8u, sob_qkv, qkv_sig, sob_qk, 0xf, {}, srf_tags, 0);
        }

        // 6. Causal sliding-window FlashGQA D=128 (Direct 16-TPC, 24-TPC Split-KV, OR zero-tail MME Q8_K{512,1024,2176}!)
        int att_sob = -1;
        uint32_t att_tgt = 0u;
        if (mme_ck != 0u) {
            const MmeTemplate& mqk = (mme_ck == 512u) ? mme_qk_512_ : ((mme_ck == 1024u) ? mme_qk_1024_ : mme_qk_2176_);
            const MmeTemplate& mpv = (mme_ck == 512u) ? mme_pv_512_ : ((mme_ck == 1024u) ? mme_pv_1024_ : mme_pv_2176_);

            // Gather was ALREADY overlapped behind prev gate_up (or l=0 qkv) & draft KV written by qknorm_mme16!
            const int sob_mqk = next_sob++;
            plan->add_mme(mqk, mme_q_grp_sram_, mme_k_gath_sram_, mme_s_sram_, 0ull, sob_qk, qk_sig, sob_mqk);

            const int sob_sm = next_sob++;
            {
                const std::array<DirectTpcTensor, 4> ts = {
                    mk_t(mme_s_sram_, DType::F32,  mme_ck, 64, 2),
                    mk_t(mme_p_sram_, DType::BF16, mme_ck, 64, 2),
                    mk_t(mme_m_sram_, DType::F32,  1, 64, 2),
                    mk_t(mme_l_sram_, DType::F32,  1, 64, 2),
                };
                const std::array<uint32_t, 3> srfs = {f32_bits(DFlash2Dims::kAttnScale), 0u, win_size_};
                const std::array<int, 3> srf_tags = {-1, kTagDraftPos, -1};
                plan->add_tpc(isa_mme_softmax_d128_, ts, srfs, 64u, 24u, sob_mqk, mqk.signal_count, sob_sm, 0xf, {}, srf_tags, 0);
            }
            const int sob_mpv = next_sob++;
            plan->add_mme(mpv, mme_p_sram_, mme_v_gath_sram_, mme_pv_sram_, 0ull, sob_sm, 24u, sob_mpv);

            const int sob_fin = next_sob++;
            {
                const std::array<DirectTpcTensor, 7> ts = {
                    mk_t(mme_pv_sram_,    DType::F32,  128, 64, 2),
                    mk_t(mme_m_sram_,     DType::F32,  1, 64, 2),
                    mk_t(mme_l_sram_,     DType::F32,  1, 64, 2),
                    mk_t(q_rot_sram_,     DType::BF16, 128, 16, B),
                    mk_t(k_cache_hbm_[l], DType::BF16, 128, kv_cap_, 2),
                    mk_t(v_cache_hbm_[l], DType::BF16, 128, kv_cap_, 2),
                    mk_t(attn_out_sram_,  DType::BF16, 2048, B),
                };
                const std::array<uint32_t, 5> srfs = {
                    f32_bits(DFlash2Dims::kAttnScale), 0u, kv_mask_, win_size_, mme_ck
                };
                const std::array<int, 5> srf_tags = {-1, kTagDraftPos, -1, -1, -1};
                plan->add_tpc(isa_mme_finalize_d128_, ts, srfs, 16u, 16u, sob_mpv, mpv.signal_count, sob_fin, 0xf, {}, srf_tags, 0);
            }
            att_sob = sob_fin;
            att_tgt = 16u;
        } else if (!use_split_kv) {
            const int sob_att = next_sob++;
            const std::array<DirectTpcTensor, 4> ts = {
                mk_t(q_rot_sram_,     DType::BF16, 128, 16, B),
                mk_t(k_cache_hbm_[l], DType::BF16, 128, kv_cap_, 2),
                mk_t(v_cache_hbm_[l], DType::BF16, 128, kv_cap_, 2),
                mk_t(attn_out_sram_,  DType::BF16, 2048, B),
            };
            const std::array<uint32_t, 4> srfs = {
                f32_bits(DFlash2Dims::kAttnScale),
                0u,  // pos_L (patched!)
                kv_mask_,
                win_size_,
            };
            const std::array<int, 4> srf_tags = {-1, kTagDraftPos, -1, -1};
            plan->add_tpc(isa_flash_gqa_d128_, ts, srfs, 16u, 16u, sob_qk, 8u, sob_att, 0xf, {}, srf_tags, 0);
            att_sob = sob_att;
            att_tgt = 16u;
        } else {
            const int sob_sp = next_sob++;
            {
                const std::array<DirectTpcTensor, 6> ts = {
                    mk_t(q_rot_sram_,     DType::BF16, 128, 16, B),
                    mk_t(k_cache_hbm_[l], DType::BF16, 128, kv_cap_, 2),
                    mk_t(v_cache_hbm_[l], DType::BF16, 128, kv_cap_, 2),
                    mk_t(part_o_sram_,    DType::F32,  128, GS, 16, B),
                    mk_t(part_m_sram_,    DType::F32,  GS,  16, B),
                    mk_t(part_l_sram_,    DType::F32,  GS,  16, B),
                };
                const std::array<uint32_t, 4> srfs = {
                    f32_bits(DFlash2Dims::kAttnScale),
                    0u,  // pos_L (patched!)
                    kv_mask_,
                    win_size_,
                };
                const std::array<int, 4> srf_tags = {-1, kTagDraftPos, -1, -1};
                plan->add_tpc(isa_flash_gqa_split_, ts, srfs, 24u, 24u, sob_qk, 8u, sob_sp, 0xf, {}, srf_tags, 0);
            }
            const int sob_mg = next_sob++;
            {
                const std::array<DirectTpcTensor, 4> ts = {
                    mk_t(part_o_sram_,   DType::F32,  128, GS, 16, B),
                    mk_t(part_m_sram_,   DType::F32,  GS,  16, B),
                    mk_t(part_l_sram_,   DType::F32,  GS,  16, B),
                    mk_t(attn_out_sram_, DType::BF16, 2048, B),
                };
                const std::array<uint32_t, 1> srfs = {GS};
                plan->add_tpc(isa_flash_gqa_merge_, ts, srfs, 16u, 16u, sob_sp, 24u, sob_mg, 0xf, {}, {}, 0);
            }
            att_sob = sob_mg;
            att_tgt = 16u;
        }

        // 7. o_proj MME -> h2_sram_ || OVERLAPPED attention_conv.kp(side=1) on 16 idle TPCs -> delta_sram_[256..511]!
        const int sob_op = next_sob++;
        plan->add_mme(mme_qo_r8_, attn_out_sram_, w.o_proj, h2_sram_, 0ull, att_sob, att_tgt, sob_op);
        {
            const std::array<DirectTpcTensor, 3> ts = {
                mk_t(h_sram_,        DType::BF16, 2048, B),
                mk_t(w.attn_conv_kp, DType::BF16, 2048, DFlash2Dims::kConvKpDim),
                mk_t(delta_sram_,    DType::BF16, 512, B),
            };
            plan->add_tpc(isa_kp_s1_, ts, {}, 16u, 16u, att_sob, att_tgt, sob_op, 0xf, {}, {}, 0);
        }
        const uint32_t op_sig = mme_qo_r8_.signal_count + 16u;

        // 8. Fused attention_conv.finish (side=1) + residual add (r_sram_) + post_attention_layernorm (h_sram_)
        const int sob_anorm = next_sob++;
        {
            const std::array<DirectTpcTensor, 7> ts = {
                mk_t(h2_sram_,         DType::BF16, 2048, B),
                mk_t(w.attn_conv_base, DType::F32,  2048, 2, 2),
                mk_t(delta_sram_,      DType::BF16, 512, B),
                mk_t(x_res_va,         DType::BF16, 2048, B),
                mk_t(w.post_norm,      DType::F32,  2048, 1),
                mk_t(h_sram_,          DType::BF16, 2048, B),
                mk_t(r_sram_,          DType::BF16, 2048, B),
            };
            const std::array<uint32_t, 1> srfs = {f32_bits(DFlash2Dims::kRmsEps)};
            plan->add_tpc(isa_conv_fin_res_norm_, ts, srfs, B, 8u, sob_op, op_sig, sob_anorm, 0xf, {}, {}, 0);
        }

        // 9+10. FUSED mlp_conv.kp(side=0) + grouped_conv(side=0): h_sram_ -> h2_sram_ (16 TPCs, 0 MME!)
        const int sob_cp2 = next_sob++;
        {
            const std::array<DirectTpcTensor, 4> ts = {
                mk_t(h_sram_,         DType::BF16, 2048, B),
                mk_t(w.mlp_conv_kp,   DType::BF16, 2048, DFlash2Dims::kConvKpDim),
                mk_t(w.mlp_conv_base, DType::F32,  2048, 2, 2),
                mk_t(h2_sram_,        DType::BF16, 2048, B),
            };
            plan->add_tpc(isa_kp_conv_s0_, ts, {}, 16u, 16u, sob_anorm, 8u, sob_cp2, 0xf, {}, {}, 0);
        }

        // 11. gate_up MME (24.9 us) || OVERLAPPED mlp_conv.kp(side=1) (16 TPCs) + next-layer ctx KV gather (24 TPCs)!
        const int sob_gu = next_sob++;
        plan->add_mme(mme_gate_up_r8_, h2_sram_, w.gate_up, gate_up_sram_, 0ull, sob_cp2, 16u, sob_gu);
        uint32_t gu_sig = mme_gate_up_r8_.signal_count;
        if (mme_ck != 0u && l + 1u < DFlash2Dims::kNumLayers) {
            const int sob_kp2_s1 = next_sob++;
            {
                const std::array<DirectTpcTensor, 3> ts = {
                    mk_t(h_sram_,       DType::BF16, 2048, B),
                    mk_t(w.mlp_conv_kp, DType::BF16, 2048, DFlash2Dims::kConvKpDim),
                    mk_t(delta_sram_,   DType::BF16, 512, B),
                };
                plan->add_tpc(isa_kp_s1_, ts, {}, 16u, 16u, sob_cp2, 16u, sob_kp2_s1, 0xf, {}, {}, 0);
            }
            {
                const std::array<DirectTpcTensor, 6> ts = {
                    mk_t(q_rot_sram_,          DType::BF16, 128, 16, B),       // unused in ctx_only
                    mk_t(k_cache_hbm_[l + 1u], DType::BF16, 128, kv_cap_, 2),
                    mk_t(v_cache_hbm_[l + 1u], DType::BF16, 128, kv_cap_, 2),
                    mk_t(mme_q_grp_sram_,      DType::BF16, 128, 8, B, 2),     // unused in ctx_only
                    mk_t(mme_k_gath_sram_,     DType::BF16, 128, mme_ck, 2),
                    mk_t(mme_v_gath_sram_,     DType::BF16, 128, mme_ck, 2),
                };
                const std::array<uint32_t, 4> srfs = {0u, kv_mask_, win_size_, 1u}; // ctx_only=1
                const std::array<int, 4> srf_tags = {kTagDraftPos, -1, -1, -1};
                plan->add_tpc(isa_mme_gather_d128_, ts, srfs, mme_ck, 24u, sob_kp2_s1, 16u, sob_gu, 0xf, {}, srf_tags, 0);
            }
            gu_sig += 24u;
        } else {
            const std::array<DirectTpcTensor, 3> ts = {
                mk_t(h_sram_,       DType::BF16, 2048, B),
                mk_t(w.mlp_conv_kp, DType::BF16, 2048, DFlash2Dims::kConvKpDim),
                mk_t(delta_sram_,   DType::BF16, 512, B),
            };
            plan->add_tpc(isa_kp_s1_, ts, {}, 16u, 16u, sob_cp2, 16u, sob_gu, 0xf, {}, {}, 0);
            gu_sig += 16u;
        }

        // 12. SwiGLU 6144 (24 TPCs = 8 rows x 3 slices) -> swiglu_sram_
        const int sob_sw = next_sob++;
        {
            const std::array<DirectTpcTensor, 2> ts = {
                mk_t(gate_up_sram_, DType::BF16, DFlash2Dims::kGateUpDim, B),
                mk_t(swiglu_sram_,  DType::BF16, DFlash2Dims::kInter, B),
            };
            const std::array<uint32_t, 1> srfs = {3u};  // n_slices = 3
            plan->add_tpc(isa_swiglu_6144_, ts, srfs, 24u, 24u, sob_gu, gu_sig, sob_sw, 0xf, {}, {}, 0);
        }

        // 13. down_proj MME -> h2_sram_ (distinct from h_sram_!)
        const int sob_dn = next_sob++;
        plan->add_mme(mme_down_r8_, swiglu_sram_, w.down, h2_sram_, 0ull, sob_sw, 24u, sob_dn);

        // 14. Fused mlp_conv.finish (side=1) + residual add (x_sram_) + next in_norm (or final norm!) -> h_sram_
        const int sob_mnorm = next_sob++;
        {
            const uint64_t next_norm_va = (l + 1u < DFlash2Dims::kNumLayers) ? lw_[l + 1u].in_norm : w_norm_;
            const std::array<DirectTpcTensor, 7> ts = {
                mk_t(h2_sram_,        DType::BF16, 2048, B),
                mk_t(w.mlp_conv_base, DType::F32,  2048, 2, 2),
                mk_t(delta_sram_,     DType::BF16, 512, B),
                mk_t(r_sram_,         DType::BF16, 2048, B),
                mk_t(next_norm_va,    DType::F32,  2048, 1),
                mk_t(h_sram_,         DType::BF16, 2048, B),
                mk_t(x_sram_,         DType::BF16, 2048, B),
            };
            const std::array<uint32_t, 1> srfs = {f32_bits(DFlash2Dims::kRmsEps)};
            plan->add_tpc(isa_conv_fin_res_norm_, ts, srfs, B, 8u, sob_dn, mme_down_r8_.signal_count, sob_mnorm, 0xf, {}, {}, 0);
        }

        prev_sob = sob_mnorm;
        prev_tgt = 8u;
    }

    // ---- Head: 8-slice pipelined lm_head_s8_R7 + overlapped sel_hp_R7 (-> PCIe!) + Radix-2 SQZ top-16 ----
    {
        const uint64_t h_final7_va = h_sram_ + uint64_t(DFlash2Dims::kH) * 2ull;  // discard slot 0!
        constexpr uint64_t kSliceWBytes = uint64_t(SC) * DFlash2Dims::kH * 2ull;
        constexpr uint64_t kSliceOBytes = uint64_t(R7) * SC * 2ull;

        const int sob_lm_base = next_sob;
        next_sob += int(S);
        const int sob_tk_s0 = next_sob++;

        // ONE continuous MME stage: Slices 0..7 -> sel_hp_R7 (0 MME bubbles!)
        for (uint32_t s = 0; s < S; ++s) {
            plan->add_mme(mme_lm_head_s8_r7_,
                          h_final7_va,
                          lm_head_hbm_ + uint64_t(s) * kSliceWBytes,
                          logits_sram_ + uint64_t(s) * kSliceOBytes,
                          0ull,
                          (s == 0u) ? prev_sob : -1,
                          (s == 0u) ? prev_tgt : 0u,
                          sob_lm_base + int(s));
        }
        plan->add_mme(mme_sel_hp_r7_, h_final7_va, w_sel_hp_, z_proj_va_, 0ull, -1, 0u, -1);

        // Stage 0 (8 pipelined dispatches x 21 TPCs = 81 vecs/TPC -> ~11 us exposed on final slice!)
        for (uint32_t s = 0; s < S; ++s) {
            const std::array<DirectTpcTensor, 4> ts = {
                mk_t(logits_sram_ + uint64_t(s) * kSliceOBytes, DType::BF16, SC, R7),
                mk_t(top16_part_idx_sram_,                      DType::I32,  DFlash2Dims::kSelTopK, P, R7),
                mk_t(top16_part_vals_sram_,                     DType::F32,  DFlash2Dims::kSelTopK, P, R7),
                mk_t(top16_part_idx_sram_,                      DType::I32,  DFlash2Dims::kSelTopK, P, R7),
            };
            const std::array<uint32_t, 4> srfs = {0u, PS, s * SC, s * PS};
            plan->add_tpc(isa_vocab_top16_, ts, srfs, R7 * PS, R7 * PS,
                          sob_lm_base + int(s), mme_lm_head_s8_r7_.signal_count, sob_tk_s0, 0xf, {}, {}, 0);
        }

        // Stage 1: 7-TPC exact merge (M=384 -> 16) straight to PCIe-mapped HostMem, signals done_sob (-1)!
        {
            const std::array<DirectTpcTensor, 4> ts = {
                mk_t(top16_part_vals_sram_, DType::F32, M, R7),
                mk_t(top16_part_idx_sram_,  DType::I32, M, R7),
                mk_t(top16_vals_va_,        DType::F32, DFlash2Dims::kSelTopK, R7),
                mk_t(top16_idx_va_,         DType::I32, DFlash2Dims::kSelTopK, R7),
            };
            const std::array<uint32_t, 4> srfs = {1u, P, 0u, 0u};
            plan->add_tpc(isa_vocab_top16_, ts, srfs, R7, R7, sob_tk_s0, S * R7 * PS, -1, 0xf, {}, {}, 0);
        }
    }

    plan->prepare();
    if (!plan->is_host_code()) plan->pin_shadow();
    return plan;
}

void DFlash2Drafter::build_draft_plans(bool use_host_code) {
    draft_plan_direct_   = build_single_draft_plan(/*use_split_kv=*/false, use_host_code, 0u);
    draft_plan_split_    = build_single_draft_plan(/*use_split_kv=*/true,  use_host_code, 0u);
    draft_plan_mme_512_  = build_single_draft_plan(/*use_split_kv=*/false, use_host_code, 512u);
    draft_plan_mme_1024_ = build_single_draft_plan(/*use_split_kv=*/false, use_host_code, 1024u);
    draft_plan_mme_2176_ = build_single_draft_plan(/*use_split_kv=*/false, use_host_code, 2176u);
}

DirectPlan* DFlash2Drafter::select_draft_plan(int pos_L, bool* out_used_split) const noexcept {
    auto pick_mme = [&](int p) -> DirectPlan* {
        // C=1 MME qknorm_mme16 hardcodes win=2048; for lean kv_cap=2048 (win=2040), use Split-KV once sliding starts!
        if (kv_cap_ < 2056u && p >= int(win_size_)) return draft_plan_split_.get();
        if (p + 8 <= 512)  return draft_plan_mme_512_.get();
        if (p + 8 <= 1024) return draft_plan_mme_1024_.get();
        return draft_plan_mme_2176_.get();
    };
    if (attn_mode_ == DFlash2AttnMode::ForceMme) {
        if (out_used_split) *out_used_split = true;
        return pick_mme(pos_L);
    }
    if (attn_mode_ == DFlash2AttnMode::ForceSplit) {
        if (out_used_split) *out_used_split = true;
        return draft_plan_split_.get();
    }
    if (attn_mode_ == DFlash2AttnMode::ForceDirect) {
        if (out_used_split) *out_used_split = false;
        return draft_plan_direct_.get();
    }
    // Auto: Direct for short ctx (< split_kv_threshold_), MME Q8_K{512,1024,2048} for medium/long ctx!
    if (pos_L < split_kv_threshold_) {
        if (out_used_split) *out_used_split = false;
        return draft_plan_direct_.get();
    }
    if (out_used_split) *out_used_split = true;
    return pick_mme(pos_L);
}

size_t DFlash2Drafter::draft_plan_stage_count(bool split_kv) const noexcept {
    const auto& p = split_kv ? draft_plan_split_ : draft_plan_direct_;
    return p ? p->stage_count() : 0u;
}

bool DFlash2Drafter::draft_plan_is_host_code() const noexcept {
    return draft_plan_split_ && draft_plan_split_->is_host_code();
}

void DFlash2Drafter::reset_slot(uint32_t slot) noexcept {
    if (slot < max_slots_) {
        ctx_len_[slot] = 0;
        if (slot == 0u) cur_ctx_len_ = 0;
    }
}

void DFlash2Drafter::rollback_slot(uint32_t slot, int new_ctx_len) noexcept {
    if (slot < max_slots_) {
        const int clamped = std::max(0, std::min(ctx_len_[slot], new_ctx_len));
        ctx_len_[slot] = clamped;
        if (slot == 0u) cur_ctx_len_ = clamped;
    }
}

int DFlash2Drafter::ctx_len(uint32_t slot) const noexcept {
    return (slot < max_slots_) ? ctx_len_[slot] : 0;
}

uint64_t DFlash2Drafter::k_cache_addr(int layer, uint32_t slot) const noexcept {
    return k_cache_5l_ + uint64_t(slot) * kv_5l_bytes_ + uint64_t(layer) * kv_layer_bytes_;
}

uint64_t DFlash2Drafter::v_cache_addr(int layer, uint32_t slot) const noexcept {
    return v_cache_5l_ + uint64_t(slot) * kv_5l_bytes_ + uint64_t(layer) * kv_layer_bytes_;
}

double DFlash2Drafter::ingest_context(uint64_t h_cat_hbm, int pos_start, int n_toks) {
    return ingest_context_slot(0u, h_cat_hbm, pos_start, n_toks);
}

double DFlash2Drafter::ingest_context_slot(uint32_t slot, uint64_t h_cat_hbm, int pos_start, int n_toks) {
    if (slot >= max_slots_) {
        throw std::out_of_range("DFlash2Drafter::ingest_context_slot: slot out of range");
    }
    if (n_toks <= 0) return 0.0;
    const auto t0 = std::chrono::steady_clock::now();

    const uint64_t k_slot_va = k_cache_5l_ + uint64_t(slot) * kv_5l_bytes_;
    const uint64_t v_slot_va = v_cache_5l_ + uint64_t(slot) * kv_5l_bytes_;

    std::vector<DirectPlan*> chain;
    chain.reserve(16);
    auto flush_chain = [&]() {
        if (chain.empty()) return;
        bool need_flush = false;
        for (DirectPlan* p : chain) if (!p->is_host_code()) need_flush = true;
        if (need_flush) rt_->flush_patches(chain);
        (void)rt_->run_chain(chain);
        chain.clear();
    };

    int done = 0;
    while (done < n_toks) {
        const int rem = n_toks - done;
        uint32_t chunk = 1u;
        for (uint32_t b : kCtxBuckets) {
            if (int(b) <= rem) {
                chunk = b;
                break;
            }
        }
        DirectPlan* pl = ingest_plans_.at(chunk).get();
        if (std::find(chain.begin(), chain.end(), pl) != chain.end()) {
            flush_chain();
        }
        const uint64_t cur_h_cat = h_cat_hbm + uint64_t(done) * DFlash2Dims::kTapCatH * 2ull;
        const int cur_pos = pos_start + done;
        pl->patch_addr(kTagIngestHcat, cur_h_cat);
        pl->patch_addr(kTagIngestKCache, k_slot_va);
        pl->patch_addr(kTagIngestVCache, v_slot_va);
        pl->patch_srf(kTagIngestPos, static_cast<uint32_t>(cur_pos));
        chain.push_back(pl);
        done += int(chunk);
    }
    flush_chain();

    if (pos_start + n_toks > ctx_len_[slot]) {
        ctx_len_[slot] = pos_start + n_toks;
        if (slot == 0u) cur_ctx_len_ = ctx_len_[0];
    }
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

double DFlash2Drafter::ingest_context_batch(uint32_t B,
                                            const uint32_t* slot_ids,
                                            const uint64_t* h_cat_hbms,
                                            const int* pos_starts,
                                            const int* n_toks) {
    if (B == 0u) return 0.0;
    if (!slot_ids || !h_cat_hbms || !pos_starts || !n_toks) {
        throw std::invalid_argument("DFlash2Drafter::ingest_context_batch: null pointer");
    }
    for (uint32_t b = 0; b < B; ++b) {
        if (slot_ids[b] >= max_slots_) {
            throw std::out_of_range("DFlash2Drafter::ingest_context_batch: slot out of range");
        }
    }
    const auto t0 = std::chrono::steady_clock::now();

    std::vector<DirectPlan*> chain;
    chain.reserve(16);
    auto flush_chain = [&]() {
        if (chain.empty()) return;
        bool need_flush = false;
        for (DirectPlan* p : chain) if (!p->is_host_code()) need_flush = true;
        if (need_flush) rt_->flush_patches(chain);
        (void)rt_->run_chain(chain);
        chain.clear();
    };

    for (uint32_t b = 0; b < B; ++b) {
        const int nt = n_toks[b];
        if (nt <= 0) continue;
        const uint32_t slot = slot_ids[b];
        const uint64_t k_slot_va = k_cache_5l_ + uint64_t(slot) * kv_5l_bytes_;
        const uint64_t v_slot_va = v_cache_5l_ + uint64_t(slot) * kv_5l_bytes_;
        int done = 0;
        while (done < nt) {
            const int rem = nt - done;
            uint32_t chunk = 1u;
            for (uint32_t bkt : kCtxBuckets) {
                if (int(bkt) <= rem) {
                    chunk = bkt;
                    break;
                }
            }
            DirectPlan* pl = ingest_plans_.at(chunk).get();
            if (std::find(chain.begin(), chain.end(), pl) != chain.end()) {
                flush_chain();
            }
            const uint64_t cur_h_cat = h_cat_hbms[b] + uint64_t(done) * DFlash2Dims::kTapCatH * 2ull;
            const int cur_pos = pos_starts[b] + done;
            pl->patch_addr(kTagIngestHcat, cur_h_cat);
            pl->patch_addr(kTagIngestKCache, k_slot_va);
            pl->patch_addr(kTagIngestVCache, v_slot_va);
            pl->patch_srf(kTagIngestPos, static_cast<uint32_t>(cur_pos));
            chain.push_back(pl);
            done += int(chunk);
        }
        if (pos_starts[b] + nt > ctx_len_[slot]) {
            ctx_len_[slot] = pos_starts[b] + nt;
            if (slot == 0u) cur_ctx_len_ = ctx_len_[0];
        }
    }
    flush_chain();

    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void DFlash2Drafter::run_candidate_selector(int32_t anchor_tok,
                                            const float* top16_vals_7x16,
                                            const int32_t* top16_idx_7x16,
                                            const uint16_t* z_proj_7x256_bf16,
                                            int32_t out_draft_7[7],
                                            float temperature,
                                            float top_p,
                                            uint64_t* rng_state) const {
    run_candidate_selector_n(anchor_tok, top16_vals_7x16, top16_idx_7x16, z_proj_7x256_bf16,
                             DFlash2Dims::kDraftTokens, out_draft_7, temperature, top_p, rng_state);
}

void DFlash2Drafter::run_candidate_selector_n(int32_t anchor_tok,
                                              const float* top16_vals_nx16,
                                              const int32_t* top16_idx_nx16,
                                              const uint16_t* z_proj_nx256_bf16,
                                              uint32_t n_draft,
                                              int32_t* out_draft_n,
                                              float temperature,
                                              float top_p,
                                              uint64_t* rng_state) const {
    constexpr int R = DFlash2Dims::kSelRank;   // 256
    constexpr int K = DFlash2Dims::kSelTopK;   // 16
    uint64_t local_rng = rng_state ? *rng_state : 0x9e3779b97f4a7c15ull;

    int32_t prev_tok = anchor_tok;
    alignas(64) float az[R];
    float scores[K];

    // Software-prefetch all n_draft x 16 candidate successor codebook rows (512 B each) + initial predecessor row!
    {
        const char* p0 = reinterpret_cast<const char*>(sel_pred_cb_host_ + size_t(anchor_tok) * R);
        for (int cl = 0; cl < 512; cl += 64) __builtin_prefetch(p0 + cl, 0, 1);
        for (int i = 0; i < int(n_draft) * K; ++i) {
            const char* b0 = reinterpret_cast<const char*>(sel_succ_cb_host_ + size_t(top16_idx_nx16[i]) * R);
            __builtin_prefetch(b0 +   0, 0, 1);
            __builtin_prefetch(b0 +  64, 0, 1);
            __builtin_prefetch(b0 + 128, 0, 1);
            __builtin_prefetch(b0 + 192, 0, 1);
            __builtin_prefetch(b0 + 256, 0, 1);
            __builtin_prefetch(b0 + 320, 0, 1);
            __builtin_prefetch(b0 + 384, 0, 1);
            __builtin_prefetch(b0 + 448, 0, 1);
        }
    }

    for (uint32_t e = 0; e < n_draft; ++e) {
        const uint16_t* a_row = sel_pred_cb_host_ + size_t(prev_tok) * R;
        const uint16_t* z_row = z_proj_nx256_bf16 + size_t(e) * R;
#if defined(__AVX512F__)
        mul_bf16_rne_f32_256_avx512(a_row, z_row, az);
#else
        for (int d = 0; d < R; ++d) {
            const uint16_t p_bf = f32_to_bf16_rne(bf16_to_f32(a_row[d]) * bf16_to_f32(z_row[d]));
            az[d] = bf16_to_f32(p_bf);
        }
#endif

        const float* u_row = top16_vals_nx16 + size_t(e) * K;
        const int32_t* c_row = top16_idx_nx16 + size_t(e) * K;

        int best_c = 0;
        float best_s = -1.0e38f;
        for (int c = 0; c < K; ++c) {
            const uint16_t* b_row = sel_succ_cb_host_ + size_t(c_row[c]) * R;
#if defined(__AVX512F__)
            const float dot = dot_f32_bf16_256_avx512(az, b_row);
#else
            float dot = 0.0f;
            for (int d = 0; d < R; ++d) {
                dot += az[d] * bf16_to_f32(b_row[d]);
            }
#endif
            const float s = u_row[c] + dot;
            scores[c] = s;
            if (s > best_s) {
                best_s = s;
                best_c = c;
            }
        }

        if (temperature > 0.0f) {
            const float inv_t = 1.0f / temperature;
            float probs[K];
            float sum_p = 0.0f;
            for (int c = 0; c < K; ++c) {
                probs[c] = std::exp((scores[c] - best_s) * inv_t);
                sum_p += probs[c];
            }
            const float inv_sum = 1.0f / std::max(sum_p, 1.0e-30f);
            for (int c = 0; c < K; ++c) probs[c] *= inv_sum;

            std::array<int, K> order{};
            std::iota(order.begin(), order.end(), 0);
            if (top_p < 1.0f) {
                std::sort(order.begin(), order.end(), [&](int a, int b) { return probs[a] > probs[b]; });
                float cum = 0.0f;
                int keep = 0;
                for (int i = 0; i < K; ++i) {
                    cum += probs[order[i]];
                    keep = i + 1;
                    if (cum >= top_p) break;
                }
                float renorm = 0.0f;
                for (int i = 0; i < keep; ++i) renorm += probs[order[i]];
                const float r_u = float(splitmix64(local_rng) >> 40) * (1.0f / 16777216.0f) * renorm;
                float acc = 0.0f;
                best_c = order[keep - 1];
                for (int i = 0; i < keep; ++i) {
                    acc += probs[order[i]];
                    if (r_u <= acc) { best_c = order[i]; break; }
                }
            } else {
                const float r_u = float(splitmix64(local_rng) >> 40) * (1.0f / 16777216.0f);
                float acc = 0.0f;
                best_c = K - 1;
                for (int c = 0; c < K; ++c) {
                    acc += probs[c];
                    if (r_u <= acc) { best_c = c; break; }
                }
            }
        }

        const int32_t chosen = c_row[best_c];
        out_draft_n[e] = chosen;
        prev_tok = chosen;
    }

    if (rng_state) *rng_state = local_rng;
}

double DFlash2Drafter::draft_block(int32_t anchor_tok,
                                   int pos_L,
                                   int32_t out_draft_7[7],
                                   float temperature,
                                   float top_p,
                                   uint64_t* rng_state,
                                   DFlash2DraftStats* stats) {
    const auto t0 = std::chrono::steady_clock::now();

    // 1. Write only slot 0 (anchor_tok, 4 KiB) into PCIe-mapped embed_blk_host_ (slots 1..7 pre-filled with <|MASK|>!)
    std::memcpy(embed_blk_host_,
                embed_host_ + size_t(anchor_tok) * DFlash2Dims::kH,
                DFlash2Dims::kH * sizeof(uint16_t));

    // 2. Patch pos_L in ONE single `host_code` DirectPlan (0 PDMA upload!)
    bool used_split = false;
    DirectPlan* pl = select_draft_plan(pos_L, &used_split);
    pl->patch_srf(kTagDraftPos, static_cast<uint32_t>(pos_L));
    if (!pl->is_host_code()) {
        rt_->flush_patches({&pl, 1});
    }

    // 3. Execute ALL 5 layers + 4-slice pipelined lm_head + overlapped sel_hp (-> PCIe!) + top-16 (-> PCIe!)
    //    in ONE single `DirectPlan::run()` (0 mid-draft host syncs, 0 PDMA downloads!)
    const double dev_us = pl->run();

    // 4. Run ~5 us AVX-512 CPU candidate_selector walk (reads top16_vals, top16_idx, AND z_proj straight from PCIe HostMem!)
    const auto ts0 = std::chrono::steady_clock::now();
    run_candidate_selector(anchor_tok, top16_vals_host_, top16_idx_host_, z_proj_host_,
                           out_draft_7, temperature, top_p, rng_state);
    const auto t1 = std::chrono::steady_clock::now();

    const double total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (stats) {
        stats->total_ms    = total_ms;
        stats->device_ms   = dev_us * 1.0e-3;
        stats->download_us = 0.0;
        stats->selector_us = std::chrono::duration<double, std::micro>(t1 - ts0).count();
        stats->used_split  = used_split;
    }
    return total_ms;
}

double DFlash2Drafter::ingest_and_draft(uint64_t h_cat_hbm,
                                        int pos_start,
                                        int n_toks,
                                        int32_t anchor_tok,
                                        int32_t out_draft_7[7],
                                        float temperature,
                                        float top_p,
                                        uint64_t* rng_state,
                                        DFlash2DraftStats* stats) {
    if (n_toks <= 0) {
        return draft_block(anchor_tok, pos_start, out_draft_7, temperature, top_p, rng_state, stats);
    }
    const auto t0 = std::chrono::steady_clock::now();

    // 1. Write slot 0 (anchor_tok, 4 KiB) into PCIe-mapped embed_blk_host_
    std::memcpy(embed_blk_host_,
                embed_host_ + size_t(anchor_tok) * DFlash2Dims::kH,
                DFlash2Dims::kH * sizeof(uint16_t));

    // 2. Decompose n_toks into bucket chunks; run leading chunks (if n_toks > 1 bucket) then
    //    hardware-chain {last_ingest_plan, active_draft_plan} in ONE single SCAL `run_chain`!
    const int pos_L = pos_start + n_toks;
    bool used_split = false;
    DirectPlan* draft_pl = select_draft_plan(pos_L, &used_split);
    draft_pl->patch_srf(kTagDraftPos, static_cast<uint32_t>(pos_L));

    double dev_us = 0.0;
    std::vector<DirectPlan*> chain;
    chain.reserve(16);
    auto flush_chain = [&]() {
        if (chain.empty()) return;
        bool need_flush = false;
        for (DirectPlan* p : chain) if (!p->is_host_code()) need_flush = true;
        if (need_flush) rt_->flush_patches(chain);
        dev_us += rt_->run_chain(chain);
        chain.clear();
    };
    int done = 0;
    while (done < n_toks) {
        const int rem = n_toks - done;
        uint32_t chunk = 1u;
        for (uint32_t b : kCtxBuckets) {
            if (int(b) <= rem) {
                chunk = b;
                break;
            }
        }
        DirectPlan* ing_pl = ingest_plans_.at(chunk).get();
        if (std::find(chain.begin(), chain.end(), ing_pl) != chain.end()) {
            flush_chain();
        }
        const uint64_t cur_h_cat = h_cat_hbm + uint64_t(done) * DFlash2Dims::kTapCatH * 2ull;
        const int cur_pos = pos_start + done;
        ing_pl->patch_addr(kTagIngestHcat, cur_h_cat);
        ing_pl->patch_addr(kTagIngestKCache, k_cache_5l_);
        ing_pl->patch_addr(kTagIngestVCache, v_cache_5l_);
        ing_pl->patch_srf(kTagIngestPos, static_cast<uint32_t>(cur_pos));
        chain.push_back(ing_pl);
        done += int(chunk);
    }
    chain.push_back(draft_pl);
    flush_chain();

    if (pos_L > ctx_len_[0]) {
        ctx_len_[0] = pos_L;
        cur_ctx_len_ = pos_L;
    }

    // 3. Run ~5 us AVX-512 CPU candidate_selector walk
    const auto ts0 = std::chrono::steady_clock::now();
    run_candidate_selector(anchor_tok, top16_vals_host_, top16_idx_host_, z_proj_host_,
                           out_draft_7, temperature, top_p, rng_state);
    const auto t1 = std::chrono::steady_clock::now();

    const double total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (stats) {
        stats->total_ms    = total_ms;
        stats->device_ms   = dev_us * 1.0e-3;
        stats->download_us = 0.0;
        stats->selector_us = std::chrono::duration<double, std::micro>(t1 - ts0).count();
        stats->used_split  = used_split;
    }
    return total_ms;
}

// =============================================================================
// True C=64 Multi-Slot Batched Drafting & Batched Ingest+Draft Implementation
// =============================================================================

const MmeTemplate& DFlash2Drafter::load_batch_mme(const std::string& name) {
    auto it = batch_mme_cache_.find(name);
    if (it != batch_mme_cache_.end()) return it->second;
    auto res = batch_mme_cache_.emplace(name, MmeTemplate::load_dir(batch_mme_dir_ + "/" + name));
    return res.first->second;
}

DirectPlan* DFlash2Drafter::get_or_build_batch_draft_plan(uint32_t B, uint32_t K_block, uint32_t mme_ck) {
    const uint32_t key = (B << 20) | (K_block << 16) | mme_ck;
    auto it = batch_draft_plans_.find(key);
    if (it != batch_draft_plans_.end()) return it->second.get();

    const uint32_t R  = B * K_block;
    const uint32_t Rd = B * (K_block - 1u);
    const std::string rs  = "_R" + std::to_string(R);
    const std::string rds = "_R" + std::to_string(Rd);

    const MmeTemplate& kp_t     = load_batch_mme("kp" + rs);
    const MmeTemplate& qo_t     = load_batch_mme("qo" + rs);
    const MmeTemplate& kv_t     = load_batch_mme("kv_proj" + rs);
    const MmeTemplate& gu_t     = load_batch_mme("gate_up" + rs);
    const MmeTemplate& dn_t     = load_batch_mme("down" + rs);
    const MmeTemplate& sel_t    = load_batch_mme("sel_hp" + rds);
    const MmeTemplate& lm_s8_t  = load_batch_mme("lm_head_s8" + rds);

    const MmeTemplate* mqk_p = nullptr;
    const MmeTemplate* mpv_p = nullptr;
    if (mme_ck != 0u) {
        const std::string suf = "_B" + std::to_string(B) + "_K" + std::to_string(K_block) + "_C" + std::to_string(mme_ck);
        mqk_p = &load_batch_mme("bgemm_qk" + suf);
        mpv_p = &load_batch_mme("bgemm_pv" + suf);
    }

    const uint32_t tpc_r    = std::min(R, 24u);
    const uint32_t tpc_2r   = std::min(2u * R, 24u);
    const uint32_t GS       = choose_batch_gqa_splits(B, K_block);
    const uint32_t q_grps   = (K_block == 6u) ? 2u : 1u;
    const uint32_t att_n    = B * 2u * q_grps * GS;
    const uint32_t tpc_att  = std::min(att_n, 24u);
    const uint32_t sw_sl    = (R >= 24u) ? 1u : ((R >= 12u) ? 2u : 3u);
    const uint32_t sw_n     = R * sw_sl;
    const uint32_t tpc_sw   = std::min(sw_n, 24u);
    const uint32_t gath_n   = (mme_ck != 0u) ? (B * (mme_ck >> 4)) : 0u;
    const uint32_t tpc_gath = std::min(gath_n, 24u);
    const uint32_t sm_n     = B * 2u * (4u * K_block);
    const uint32_t tpc_sm   = std::min(sm_n, 24u);
    const uint64_t embed_va = (K_block == 2u) ? b_embed_k2_va_
                            : ((K_block == 3u) ? b_embed_k3_va_
                            : ((K_block == 4u) ? b_embed_k4_va_ : b_embed_k6_va_));

    // B <= 8 keeps ALL MME attention buffers in SRAM; B > 8 places K/V gather in HBM & Q/S/P/PV/L in SRAM!
    const bool use_hbm_kv = (B > DFlash2Dims::kSramKvMaxB);
    const uint64_t mme_q_va  = use_hbm_kv ? b_mme_q_grp_big_sram_ : b_mme_q_grp_sram_;
    const uint64_t mme_k_va  = use_hbm_kv ? b_mme_k_gath_hbm_     : b_mme_k_gath_sram_;
    const uint64_t mme_v_va  = use_hbm_kv ? b_mme_v_gath_hbm_     : b_mme_v_gath_sram_;
    const uint64_t mme_s_va  = use_hbm_kv ? b_mme_s_big_sram_     : b_mme_s_sram_;
    const uint64_t mme_p_va  = use_hbm_kv ? b_mme_p_big_sram_     : b_mme_p_sram_;
    const uint64_t mme_pv_va = use_hbm_kv ? b_mme_pv_big_sram_    : b_mme_pv_sram_;
    const uint64_t mme_l_va  = use_hbm_kv ? b_mme_l_big_sram_     : b_mme_l_sram_;

    auto plan = std::make_unique<DirectPlan>(*rt_);
    plan->set_host_code(use_host_code_);

    int next_sob = 0;
    int prev_sob = -1;
    uint32_t prev_tgt = 0u;

    // Layer 0 input_layernorm on PCIe-mapped embed -> b_h_sram_
    {
        const int sob_in = next_sob++;
        const std::array<DirectTpcTensor, 5> ts = {
            mk_t(embed_va,       DType::BF16, 2048, R),
            mk_t(b_x_sram_,      DType::BF16, 2048, R),
            mk_t(lw_[0].in_norm, DType::F32,  2048, 1),
            mk_t(b_h_sram_,      DType::BF16, 2048, R),
            mk_t(b_x_sram_,      DType::BF16, 2048, R),
        };
        const std::array<uint32_t, 2> srfs = {f32_bits(DFlash2Dims::kRmsEps), 0u};
        plan->add_tpc(isa_rmsnorm_1c_, ts, srfs, R, tpc_r, -1, 0u, sob_in, 0xf, {}, {}, 0);
        prev_sob = sob_in;
        prev_tgt = tpc_r;
    }

    // All 5 layers packed sequentially into ONE single DirectPlan (0 mid-draft host syncs!)
    for (uint32_t l = 0; l < DFlash2Dims::kNumLayers; ++l) {
        const auto& w = lw_[l];
        const uint64_t x_res_va = (l == 0u) ? embed_va : b_x_sram_;

        // 1. attention_conv.kp MME (computes BOTH side=0 & side=1 into b_delta_sram_ in 1 call!)
        const int sob_kp1 = next_sob++;
        plan->add_mme(kp_t, b_h_sram_, w.attn_conv_kp, b_delta_sram_, 0ull, prev_sob, prev_tgt, sob_kp1);

        // 2. attention_conv.prepare (side=0, respects K_block slot boundaries!)
        const int sob_c1 = next_sob++;
        {
            const std::array<DirectTpcTensor, 4> ts = {
                mk_t(b_h_sram_,        DType::BF16, 2048, R),
                mk_t(w.attn_conv_base, DType::F32,  2048, 2, 2),
                mk_t(b_delta_sram_,    DType::BF16, 512, R),
                mk_t(b_h2_sram_,       DType::BF16, 2048, R),
            };
            const std::array<uint32_t, 2> srfs = {0u, K_block};
            plan->add_tpc(isa_b_grouped_conv_, ts, srfs, 2u * R, tpc_2r, sob_kp1, kp_t.signal_count, sob_c1, 0xf, {}, {}, 0);
        }

        // 3 & 4. q_proj + kv_proj MMEs back-to-back (+ overlapped Layer-0 MME KV gather on idle 24 TPCs!)
        const int sob_qkv = next_sob++;
        plan->add_mme(qo_t, b_h2_sram_, w.q_proj,  b_q_raw_sram_,  0ull, sob_c1, tpc_2r, sob_qkv);
        plan->add_mme(kv_t, b_h2_sram_, w.kv_proj, b_kv_raw_sram_, 0ull, -1, 0u, sob_qkv);
        uint32_t qkv_sig = qo_t.signal_count + kv_t.signal_count;
        if (l == 0u && mme_ck != 0u) {
            const std::array<DirectTpcTensor, 5> ts = {
                mk_t5(k_cache_5l_, DType::BF16, 128, kv_cap_, 2, DFlash2Dims::kNumLayers, max_slots_),
                mk_t5(v_cache_5l_, DType::BF16, 128, kv_cap_, 2, DFlash2Dims::kNumLayers, max_slots_),
                mk_t(b_meta_va_,   DType::I32,  128, 6),
                mk_t(mme_k_va,     DType::BF16, 128, mme_ck, 2, B),
                mk_t(mme_v_va,     DType::BF16, 128, mme_ck, 2, B),
            };
            const std::array<uint32_t, 5> srfs = {kv_mask_, win_size_, B, K_block, 0u};
            plan->add_tpc(isa_b_mme_gather_, ts, srfs, gath_n, tpc_gath, sob_c1, tpc_2r, sob_qkv, 0xf, {}, {}, 0);
            qkv_sig += tpc_gath;
        }

        // 5 & 6. Per-slot QK-Norm+RoPE + Attention (Batched MME BGEMM OR TPC Split-KV!)
        int att_sob = -1;
        uint32_t att_tgt = 0u;
        if (mme_ck != 0u) {
            // 5. MME-direct QK-Norm + NeoX-128 RoPE + dual scatter (5D ring pool + 4D MME gather!)
            const int sob_qk = next_sob++;
            {
                const std::array<DirectTpcTensor, 12> ts = {
                    mk_t(b_q_raw_sram_,  DType::BF16, 2048, R),
                    mk_t(b_kv_raw_sram_, DType::BF16, 512, R),
                    mk_t(w.q_norm,       DType::F32,  128, 1),
                    mk_t(w.k_norm,       DType::F32,  128, 1),
                    mk_t(cos_tab_hbm_,   DType::F32,  64, max_pos_),
                    mk_t(sin_tab_hbm_,   DType::F32,  64, max_pos_),
                    mk_t(b_meta_va_,     DType::I32,  128, 6),
                    mk_t5(mme_q_va,      DType::BF16, 128, 8, K_block, 2, B),
                    mk_t5(k_cache_5l_,   DType::BF16, 128, kv_cap_, 2, DFlash2Dims::kNumLayers, max_slots_),
                    mk_t5(v_cache_5l_,   DType::BF16, 128, kv_cap_, 2, DFlash2Dims::kNumLayers, max_slots_),
                    mk_t(mme_k_va,       DType::BF16, 128, mme_ck, 2, B),
                    mk_t(mme_v_va,       DType::BF16, 128, mme_ck, 2, B),
                };
                const std::array<uint32_t, 5> srfs = {
                    f32_bits(DFlash2Dims::kRmsEps), kv_mask_, win_size_, K_block, l
                };
                plan->add_tpc(isa_b_qknorm_mme_, ts, srfs, 2u * R, tpc_2r, sob_qkv, qkv_sig, sob_qk, 0xf, {}, {}, 0);
            }

            // 6a. Batched MME QK BGEMM [2*B, 8*K, 128] x [2*B, Ck, 128]^T -> mme_s_va F32
            const int sob_mqk = next_sob++;
            plan->add_mme(*mqk_p, mme_q_va, mme_k_va, mme_s_va, 0ull, sob_qk, tpc_2r, sob_mqk);

            // 6b. 24-TPC balanced causal + sliding-window softmax -> mme_p_va BF16, mme_l_va F32
            const int sob_sm = next_sob++;
            {
                const std::array<DirectTpcTensor, 4> ts = {
                    mk_t(mme_s_va,   DType::F32,  mme_ck, 8u * K_block, 2u * B),
                    mk_t(b_meta_va_, DType::I32,  128, 6),
                    mk_t(mme_p_va,   DType::BF16, mme_ck, 8u * K_block, 2u * B),
                    mk_t(mme_l_va,   DType::F32,  1, 8u * K_block, 2u * B),
                };
                const std::array<uint32_t, 4> srfs = {
                    f32_bits(DFlash2Dims::kAttnScale), win_size_, B, K_block
                };
                plan->add_tpc(isa_b_mme_softmax_, ts, srfs, sm_n, tpc_sm, sob_mqk, mqk_p->signal_count, sob_sm, 0xf, {}, {}, 0);
            }

            // 6c. Batched MME PV BGEMM [2*B, 8*K, Ck] x [2*B, Ck, 128] -> mme_pv_va F32
            const int sob_mpv = next_sob++;
            plan->add_mme(*mpv_p, mme_p_va, mme_v_va, mme_pv_va, 0ull, sob_sm, tpc_sm, sob_mpv);

            // 6d. 24-TPC zero-tail finalize -> b_attn_out_sram_ [2048, R] BF16
            const int sob_fin = next_sob++;
            {
                const std::array<DirectTpcTensor, 3> ts = {
                    mk_t(mme_pv_va,        DType::F32,  128, 8u * K_block, 2u * B),
                    mk_t(mme_l_va,         DType::F32,  1, 8u * K_block, 2u * B),
                    mk_t(b_attn_out_sram_, DType::BF16, 2048, R),
                };
                const std::array<uint32_t, 1> srfs = {K_block};
                plan->add_tpc(isa_b_mme_finalize_, ts, srfs, 2u * R, tpc_2r, sob_mpv, mpv_p->signal_count, sob_fin, 0xf, {}, {}, 0);
            }
            att_sob = sob_fin;
            att_tgt = tpc_2r;
        } else {
            const int sob_qk = next_sob++;
            {
                const std::array<DirectTpcTensor, 10> ts = {
                    mk_t(b_q_raw_sram_,  DType::BF16, 2048, R),
                    mk_t(b_kv_raw_sram_, DType::BF16, 512, R),
                    mk_t(w.q_norm,       DType::F32,  128, 1),
                    mk_t(w.k_norm,       DType::F32,  128, 1),
                    mk_t(cos_tab_hbm_,   DType::F32,  64, max_pos_),
                    mk_t(sin_tab_hbm_,   DType::F32,  64, max_pos_),
                    mk_t(b_meta_va_,     DType::I32,  128, 6),
                    mk_t(b_q_rot_sram_,  DType::BF16, 128, 16, R),
                    mk_t5(k_cache_5l_,   DType::BF16, 128, kv_cap_, 2, DFlash2Dims::kNumLayers, max_slots_),
                    mk_t5(v_cache_5l_,   DType::BF16, 128, kv_cap_, 2, DFlash2Dims::kNumLayers, max_slots_),
                };
                const std::array<uint32_t, 4> srfs = {f32_bits(DFlash2Dims::kRmsEps), kv_mask_, K_block, l};
                plan->add_tpc(isa_b_qknorm_rope_, ts, srfs, R, tpc_r, sob_qkv, qkv_sig, sob_qk, 0xf, {}, {}, 0);
            }
            const int sob_sp = next_sob++;
            {
                const std::array<DirectTpcTensor, 7> ts = {
                    mk_t(b_q_rot_sram_,  DType::BF16, 128, 16, R),
                    mk_t5(k_cache_5l_,   DType::BF16, 128, kv_cap_, 2, DFlash2Dims::kNumLayers, max_slots_),
                    mk_t5(v_cache_5l_,   DType::BF16, 128, kv_cap_, 2, DFlash2Dims::kNumLayers, max_slots_),
                    mk_t(b_meta_va_,     DType::I32,  128, 6),
                    mk_t(b_part_o_sram_, DType::F32,  128, GS, 16, R),
                    mk_t(b_part_m_sram_, DType::F32,  GS, 16, R),
                    mk_t(b_part_l_sram_, DType::F32,  GS, 16, R),
                };
                const std::array<uint32_t, 7> srfs = {
                    f32_bits(DFlash2Dims::kAttnScale), kv_mask_, win_size_, B, K_block, GS, l
                };
                plan->add_tpc(isa_b_attn_split_, ts, srfs, att_n, tpc_att, sob_qk, tpc_r, sob_sp, 0xf, {}, {}, 0);
            }
            const int sob_mg = next_sob++;
            {
                const std::array<DirectTpcTensor, 4> ts = {
                    mk_t(b_part_o_sram_,   DType::F32,  128, GS, 16, R),
                    mk_t(b_part_m_sram_,   DType::F32,  GS, 16, R),
                    mk_t(b_part_l_sram_,   DType::F32,  GS, 16, R),
                    mk_t(b_attn_out_sram_, DType::BF16, 2048, R),
                };
                const std::array<uint32_t, 1> srfs = {GS};
                plan->add_tpc(isa_b_attn_merge_, ts, srfs, 2u * R, tpc_2r, sob_sp, tpc_att, sob_mg, 0xf, {}, {}, 0);
            }
            att_sob = sob_mg;
            att_tgt = tpc_2r;
        }

        // 7. o_proj MME -> b_h2_sram_
        const int sob_op = next_sob++;
        plan->add_mme(qo_t, b_attn_out_sram_, w.o_proj, b_h2_sram_, 0ull, att_sob, att_tgt, sob_op);

        // 8. Fused attention_conv.finish(side=1) + residual add (b_r_sram_) + post_norm (b_h_sram_)
        const int sob_anorm = next_sob++;
        {
            const std::array<DirectTpcTensor, 7> ts = {
                mk_t(b_h2_sram_,       DType::BF16, 2048, R),
                mk_t(w.attn_conv_base, DType::F32,  2048, 2, 2),
                mk_t(b_delta_sram_,    DType::BF16, 512, R),
                mk_t(x_res_va,         DType::BF16, 2048, R),
                mk_t(w.post_norm,      DType::F32,  2048, 1),
                mk_t(b_h_sram_,        DType::BF16, 2048, R),
                mk_t(b_r_sram_,        DType::BF16, 2048, R),
            };
            const std::array<uint32_t, 3> srfs = {f32_bits(DFlash2Dims::kRmsEps), K_block, 0u};
            plan->add_tpc(isa_b_conv_fin_res_norm_, ts, srfs, R, tpc_r, sob_op, qo_t.signal_count, sob_anorm, 0xf, {}, {}, 0);
        }

        // 9. mlp_conv.kp MME (computes BOTH side=0 & side=1 into b_delta_sram_!)
        const int sob_kp2 = next_sob++;
        plan->add_mme(kp_t, b_h_sram_, w.mlp_conv_kp, b_delta_sram_, 0ull, sob_anorm, tpc_r, sob_kp2);

        // 10. mlp_conv.prepare (side=0, respects K_block slot boundaries!)
        const int sob_c2 = next_sob++;
        {
            const std::array<DirectTpcTensor, 4> ts = {
                mk_t(b_h_sram_,       DType::BF16, 2048, R),
                mk_t(w.mlp_conv_base, DType::F32,  2048, 2, 2),
                mk_t(b_delta_sram_,   DType::BF16, 512, R),
                mk_t(b_h2_sram_,      DType::BF16, 2048, R),
            };
            const std::array<uint32_t, 2> srfs = {0u, K_block};
            plan->add_tpc(isa_b_grouped_conv_, ts, srfs, 2u * R, tpc_2r, sob_kp2, kp_t.signal_count, sob_c2, 0xf, {}, {}, 0);
        }

        // 11. gate_up MME || OVERLAPPED next-layer (l+1) MME KV gather on 24 idle TPCs!
        const int sob_gu = next_sob++;
        plan->add_mme(gu_t, b_h2_sram_, w.gate_up, b_gate_up_sram_, 0ull, sob_c2, tpc_2r, sob_gu);
        uint32_t gu_sig = gu_t.signal_count;
        if (mme_ck != 0u && l + 1u < DFlash2Dims::kNumLayers) {
            const std::array<DirectTpcTensor, 5> ts = {
                mk_t5(k_cache_5l_, DType::BF16, 128, kv_cap_, 2, DFlash2Dims::kNumLayers, max_slots_),
                mk_t5(v_cache_5l_, DType::BF16, 128, kv_cap_, 2, DFlash2Dims::kNumLayers, max_slots_),
                mk_t(b_meta_va_,   DType::I32,  128, 6),
                mk_t(mme_k_va,     DType::BF16, 128, mme_ck, 2, B),
                mk_t(mme_v_va,     DType::BF16, 128, mme_ck, 2, B),
            };
            const std::array<uint32_t, 5> srfs = {kv_mask_, win_size_, B, K_block, l + 1u};
            plan->add_tpc(isa_b_mme_gather_, ts, srfs, gath_n, tpc_gath, sob_c2, tpc_2r, sob_gu, 0xf, {}, {}, 0);
            gu_sig += tpc_gath;
        }

        // 12. SwiGLU 6144 (reuses df2_swiglu_6144.o directly!)
        const int sob_sw = next_sob++;
        {
            const std::array<DirectTpcTensor, 2> ts = {
                mk_t(b_gate_up_sram_, DType::BF16, DFlash2Dims::kGateUpDim, R),
                mk_t(b_swiglu_sram_,  DType::BF16, DFlash2Dims::kInter, R),
            };
            const std::array<uint32_t, 1> srfs = {sw_sl};
            plan->add_tpc(isa_swiglu_6144_, ts, srfs, sw_n, tpc_sw, sob_gu, gu_sig, sob_sw, 0xf, {}, {}, 0);
        }

        // 13. down_proj MME -> b_h2_sram_
        const int sob_dn = next_sob++;
        plan->add_mme(dn_t, b_swiglu_sram_, w.down, b_h2_sram_, 0ull, sob_sw, tpc_sw, sob_dn);

        // 14. Fused mlp_conv.finish(side=1) + res add + next in_norm (or final norm + compact draft rows!)
        const bool is_last = (l + 1u == DFlash2Dims::kNumLayers);
        const int sob_mnorm = next_sob++;
        {
            const uint64_t next_norm_va = is_last ? w_norm_ : lw_[l + 1u].in_norm;
            const uint64_t out0_va      = is_last ? b_h_draft_sram_ : b_h_sram_;
            const uint32_t out0_rows    = is_last ? Rd : R;
            const std::array<DirectTpcTensor, 7> ts = {
                mk_t(b_h2_sram_,      DType::BF16, 2048, R),
                mk_t(w.mlp_conv_base, DType::F32,  2048, 2, 2),
                mk_t(b_delta_sram_,   DType::BF16, 512, R),
                mk_t(b_r_sram_,       DType::BF16, 2048, R),
                mk_t(next_norm_va,    DType::F32,  2048, 1),
                mk_t(out0_va,         DType::BF16, 2048, out0_rows),
                mk_t(b_x_sram_,       DType::BF16, 2048, R),
            };
            const std::array<uint32_t, 3> srfs = {f32_bits(DFlash2Dims::kRmsEps), K_block, is_last ? 1u : 0u};
            plan->add_tpc(isa_b_conv_fin_res_norm_, ts, srfs, R, tpc_r, sob_dn, dn_t.signal_count, sob_mnorm, 0xf, {}, {}, 0);
        }

        prev_sob = sob_mnorm;
        prev_tgt = tpc_r;
    }

    // ---- Head: Double-buffered 2-slice x 8-step lm_head_s8_R{Rd} + overlapped sel_hp_R{Rd} + Radix-2 SQZ top-16 ----
    {
        constexpr uint32_t S  = DFlash2Dims::kLmSlices;     // 8
        constexpr uint32_t SC = DFlash2Dims::kLmSliceCols;  // 31040
        const uint32_t PS     = choose_batch_topk_parts_per_slice(Rd);
        const uint32_t P      = S * PS;
        const uint32_t M      = P * DFlash2Dims::kSelTopK;
        const uint32_t s0_n   = Rd * PS;
        const uint32_t tpc_s0 = std::min(s0_n, 24u);
        const uint32_t tpc_s1 = std::min(Rd, 24u);

        const uint64_t slice_w_bytes = uint64_t(SC) * DFlash2Dims::kH * 2ull;
        const uint64_t slice_o_bytes = uint64_t(Rd) * SC * 2ull;

        const int sob_lm[2]  = {next_sob++, next_sob++};
        const int sob_war[2] = {next_sob++, next_sob++};
        const int sob_tk_done = next_sob++;
        uint32_t acc_lm[2]   = {0u, 0u};
        uint32_t acc_war[2]  = {0u, 0u};

        // Double-buffered ping-pong MME(s) <-> TPC(s) over 2 SRAM logit slots (s & 1), 100% WAR-safe!
        //   Even chain: MME(0)->TPC(0)->MME(2)->TPC(2)->MME(4)->TPC(4)->MME(6)->TPC(6)->sob_tk_done
        //   Odd  chain: MME(1)->TPC(1)->MME(3)->TPC(3)->MME(5)->TPC(5)->MME(7)->TPC(7)->sob_tk_done
        for (uint32_t s = 0; s < S; ++s) {
            const uint32_t buf = s & 1u;
            const uint64_t buf_va = b_logits_sram_ + uint64_t(buf) * slice_o_bytes;
            const int m_wsob      = (s < 2u) ? prev_sob : sob_war[buf];
            const uint32_t m_wtgt = (s < 2u) ? prev_tgt : acc_war[buf];
            plan->add_mme(lm_s8_t,
                          b_h_draft_sram_,
                          lm_head_hbm_ + uint64_t(s) * slice_w_bytes,
                          buf_va,
                          0ull,
                          m_wsob,
                          m_wtgt,
                          sob_lm[buf]);
            acc_lm[buf] += lm_s8_t.signal_count;

            const std::array<DirectTpcTensor, 4> ts = {
                mk_t(buf_va,              DType::BF16, SC, Rd),
                mk_t(b_top16_pidx_sram_,  DType::I32,  DFlash2Dims::kSelTopK, P, Rd),
                mk_t(b_top16_pvals_sram_, DType::F32,  DFlash2Dims::kSelTopK, P, Rd),
                mk_t(b_top16_pidx_sram_,  DType::I32,  DFlash2Dims::kSelTopK, P, Rd),
            };
            const std::array<uint32_t, 4> srfs = {0u, PS, s * SC, s * PS};
            const int t_ssob = (s + 2u < S) ? sob_war[buf] : sob_tk_done;
            plan->add_tpc(isa_b_vocab_top16_, ts, srfs, s0_n, tpc_s0,
                          sob_lm[buf], acc_lm[buf], t_ssob, 0xf, {}, {}, 0);
            if (s + 2u < S) acc_war[buf] += tpc_s0;
        }
        plan->add_mme(sel_t, b_h_draft_sram_, w_sel_hp_, b_z_proj_va_, 0ull, -1, 0u, -1);

        // Stage 1: Exact merge [M, Rd] -> [16, Rd] straight to PCIe HostMem, signals done_sob (-1)!
        {
            const std::array<DirectTpcTensor, 4> ts = {
                mk_t(b_top16_pvals_sram_, DType::F32, M, Rd),
                mk_t(b_top16_pidx_sram_,  DType::I32, M, Rd),
                mk_t(b_top16_vals_va_,    DType::F32, DFlash2Dims::kSelTopK, Rd),
                mk_t(b_top16_idx_va_,     DType::I32, DFlash2Dims::kSelTopK, Rd),
            };
            const std::array<uint32_t, 4> srfs = {1u, P, 0u, 0u};
            plan->add_tpc(isa_b_vocab_top16_, ts, srfs, Rd, tpc_s1, sob_tk_done, 2u * tpc_s0, -1, 0xf, {}, {}, 0);
        }
    }

    plan->prepare();
    if (!plan->is_host_code()) plan->pin_shadow();
    DirectPlan* raw = plan.get();
    batch_draft_plans_.emplace(key, std::move(plan));
    return raw;
}

DirectPlan* DFlash2Drafter::get_or_build_batch_ingest_plan(uint32_t R_ing) {
    auto it = batch_ingest_plans_.find(R_ing);
    if (it != batch_ingest_plans_.end()) return it->second.get();

    const auto& fc_t  = mme_fc_.at(R_ing);
    const auto& kv5_t = mme_kv_proj_5l_.at(R_ing);
    const uint32_t tpc_g  = std::min(4u * R_ing, 24u);
    const uint32_t tpc_r  = std::min(R_ing, 24u);
    const uint32_t tpc_8r = std::min(8u * R_ing, 24u);

    auto plan = std::make_unique<DirectPlan>(*rt_);
    plan->set_host_code(use_host_code_);

    // Stage 0: Gather N_ing accepted Tap-A rows from tap_dev_addr -> b_ing_tap_sram_ [10240, R_ing]
    {
        const std::array<DirectTpcTensor, 3> ts = {
            mk_t(0ull,            DType::BF16, DFlash2Dims::kTapCatH, 4096u),
            mk_t(b_meta_va_,      DType::I32,  128, 6),
            mk_t(b_ing_tap_sram_, DType::BF16, DFlash2Dims::kTapCatH, R_ing),
        };
        const std::array<int, 3> t_tags = {kTagBatchIngTap, -1, -1};
        plan->add_tpc(isa_b_tap_gather_, ts, {}, 4u * R_ing, tpc_g, -1, 0u, 0, 0xf, t_tags, {}, 0);
    }

    // Stage 1: fc MME [R_ing, 10240] x [2048, 10240]^T -> b_ing_c_raw_sram_ [R_ing, 2048]
    plan->add_mme(fc_t, b_ing_tap_sram_, w_fc_, b_ing_c_raw_sram_, 0ull, 0, tpc_g, 1);

    // Stage 2: hidden_norm (1-centered, flags=0) -> b_ing_c_norm_sram_ [2048, R_ing]
    {
        const std::array<DirectTpcTensor, 5> ts = {
            mk_t(b_ing_c_raw_sram_,  DType::BF16, 2048, R_ing),
            mk_t(b_ing_c_raw_sram_,  DType::BF16, 2048, R_ing),
            mk_t(w_hidden_norm_,     DType::F32,  2048, 1),
            mk_t(b_ing_c_norm_sram_, DType::BF16, 2048, R_ing),
            mk_t(b_ing_c_norm_sram_, DType::BF16, 2048, R_ing),
        };
        const std::array<uint32_t, 2> srfs = {f32_bits(DFlash2Dims::kRmsEps), 0u};
        plan->add_tpc(isa_rmsnorm_1c_, ts, srfs, R_ing, tpc_r, 1, fc_t.signal_count, 2, 0xf, {}, {}, 0);
    }

    // Stage 3: Fused 5-layer kv_proj MME -> b_ing_kv_5l_sram_ [R_ing, 2560]
    plan->add_mme(kv5_t, b_ing_c_norm_sram_, w_kv_proj_5l_, b_ing_kv_5l_sram_, 0ull, 2, tpc_r, 3);

    // Stage 4: Fused 5-layer K-norm + NeoX-128 RoPE + 5D KV pool scatter (skips r >= n_valid!)
    {
        const std::array<DirectTpcTensor, 7> ts = {
            mk_t(b_ing_kv_5l_sram_, DType::BF16, 2560, R_ing),
            mk_t(w_k_norm_5l_,      DType::F32,  128, DFlash2Dims::kNumLayers),
            mk_t(cos_tab_hbm_,      DType::F32,  64, max_pos_),
            mk_t(sin_tab_hbm_,      DType::F32,  64, max_pos_),
            mk_t(b_meta_va_,        DType::I32,  128, 6),
            mk_t5(k_cache_5l_,      DType::BF16, 128, kv_cap_, 2, DFlash2Dims::kNumLayers, max_slots_),
            mk_t5(v_cache_5l_,      DType::BF16, 128, kv_cap_, 2, DFlash2Dims::kNumLayers, max_slots_),
        };
        const std::array<uint32_t, 2> srfs = {f32_bits(DFlash2Dims::kRmsEps), kv_mask_};
        plan->add_tpc(isa_b_ingest_knorm_5l_, ts, srfs, 8u * R_ing, tpc_8r,
                      3, kv5_t.signal_count, -1, 0xf, {}, {}, 0);
    }

    plan->prepare();
    if (!plan->is_host_code()) plan->pin_shadow();
    DirectPlan* raw = plan.get();
    batch_ingest_plans_.emplace(R_ing, std::move(plan));
    return raw;
}

void DFlash2Drafter::warmup_batch_plans(uint32_t K_block) {
    if (max_slots_ <= 1u) {
        throw std::logic_error("DFlash2Drafter::warmup_batch_plans requires opts.max_slots > 1");
    }
    if (K_block != 2u && K_block != 3u && K_block != 4u && K_block != 6u) {
        throw std::invalid_argument("DFlash2Drafter::warmup_batch_plans: K_block must be 2, 3, 4, or 6");
    }
    const uint32_t max_b = std::min(max_slots_, max_native_batch_for_k(K_block));
    for (uint32_t B = 1u; B <= max_b; ++B) {
        (void)get_or_build_batch_draft_plan(B, K_block, 512u);
        (void)get_or_build_batch_draft_plan(B, K_block, 2176u);
    }
    for (uint32_t r_ing : {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 16u, 32u, 64u, 128u}) {
        (void)get_or_build_batch_ingest_plan(r_ing);
    }
}

double DFlash2Drafter::draft_batch_native(uint32_t B,
                                          const uint32_t* slot_ids,
                                          const int32_t* anchor_tokens,
                                          const int* pos_starts,
                                          uint32_t K_block,
                                          int32_t* out_drafts,
                                          const float* temperatures,
                                          const float* top_ps,
                                          uint64_t* rng_states,
                                          double* out_dev_us,
                                          double* out_sel_us) {
    const auto t0 = std::chrono::steady_clock::now();

    // 1. Copy B anchor embeddings (B * 4 KiB) & populate PCIe metadata (0 PDMA!)
    uint16_t* emb_dst = (K_block == 2u) ? b_embed_k2_host_
                      : ((K_block == 3u) ? b_embed_k3_host_
                      : ((K_block == 4u) ? b_embed_k4_host_ : b_embed_k6_host_));
    int max_pos_L = 0;
    for (uint32_t b = 0; b < B; ++b) {
        std::memcpy(emb_dst + size_t(b * K_block) * DFlash2Dims::kH,
                    embed_host_ + size_t(anchor_tokens[b]) * DFlash2Dims::kH,
                    DFlash2Dims::kH * sizeof(uint16_t));
        b_meta_host_[0 * 128 + b] = static_cast<int32_t>(slot_ids[b]);
        b_meta_host_[1 * 128 + b] = static_cast<int32_t>(pos_starts[b]);
        if (pos_starts[b] > max_pos_L) max_pos_L = pos_starts[b];
    }
    b_meta_host_[5 * 128 + 1] = static_cast<int32_t>((262144u + B - 1u) / B);  // exact shift-18 reciprocal!
    std::atomic_thread_fence(std::memory_order_release);

    // 2. Select MME BGEMM (Ck=512 or 2176, fastest!) or TPC Split-KV (ForceSplit) & run ONE DirectPlan!
    const uint32_t mme_ck = (attn_mode_ == DFlash2AttnMode::ForceSplit)
        ? 0u
        : ((max_pos_L + int(K_block) <= 512) ? 512u : 2176u);
    DirectPlan* pl = get_or_build_batch_draft_plan(B, K_block, mme_ck);
    const double dev_us = pl->run();

    // 3. Run AVX-512 CPU candidate_selector walk for each of the B streams
    const auto ts0 = std::chrono::steady_clock::now();
    const uint32_t n_draft = K_block - 1u;
    for (uint32_t b = 0; b < B; ++b) {
        const float temp = temperatures ? temperatures[b] : 0.0f;
        const float tp   = top_ps       ? top_ps[b]       : 1.0f;
        uint64_t*   rng  = rng_states   ? (rng_states + b) : nullptr;
        run_candidate_selector_n(anchor_tokens[b],
                                 b_top16_vals_host_ + size_t(b * n_draft) * DFlash2Dims::kSelTopK,
                                 b_top16_idx_host_  + size_t(b * n_draft) * DFlash2Dims::kSelTopK,
                                 b_z_proj_host_     + size_t(b * n_draft) * DFlash2Dims::kSelRank,
                                 n_draft,
                                 out_drafts + size_t(b * n_draft),
                                 temp, tp, rng);
    }
    const auto t1 = std::chrono::steady_clock::now();

    if (out_dev_us) *out_dev_us += dev_us;
    if (out_sel_us) *out_sel_us += std::chrono::duration<double, std::micro>(t1 - ts0).count();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

double DFlash2Drafter::draft_batch(uint32_t B,
                                   const uint32_t* slot_ids,
                                   const int32_t* anchor_tokens,
                                   const int* pos_starts,
                                   uint32_t K_block,
                                   int32_t* out_drafts,
                                   const float* temperatures,
                                   const float* top_ps,
                                   uint64_t* rng_states,
                                   DFlash2DraftStats* stats) {
    if (max_slots_ <= 1u) {
        throw std::logic_error("DFlash2Drafter::draft_batch requires init with opts.max_slots > 1");
    }
    if (B == 0u || B > max_slots_ || !slot_ids || !anchor_tokens || !pos_starts || !out_drafts) {
        throw std::invalid_argument("DFlash2Drafter::draft_batch: invalid arguments");
    }
    if (K_block != 2u && K_block != 3u && K_block != 4u && K_block != 6u) {
        throw std::invalid_argument("DFlash2Drafter::draft_batch: K_block must be 2, 3, 4, or 6");
    }
    for (uint32_t b = 0; b < B; ++b) {
        if (slot_ids[b] >= max_slots_) {
            throw std::out_of_range("DFlash2Drafter::draft_batch: slot_id >= max_slots");
        }
    }

    const auto t0 = std::chrono::steady_clock::now();
    double dev_us = 0.0;
    double sel_us = 0.0;
    const uint32_t max_nb = max_native_batch_for_k(K_block);
    const uint32_t n_draft = K_block - 1u;

    if (B <= max_nb) {
        (void)draft_batch_native(B, slot_ids, anchor_tokens, pos_starts, K_block, out_drafts,
                                 temperatures, top_ps, rng_states, &dev_us, &sel_us);
    } else {
        // Balanced micro-batch auto-chunking (e.g. B=32 K=4 -> 16+16; B=64 K=2 -> 32+32!)
        const uint32_t n_chunks = (B + max_nb - 1u) / max_nb;
        const uint32_t base_c   = B / n_chunks;
        const uint32_t rem_c    = B % n_chunks;
        uint32_t off = 0u;
        for (uint32_t c = 0; c < n_chunks; ++c) {
            const uint32_t cb = base_c + ((c < rem_c) ? 1u : 0u);
            (void)draft_batch_native(cb,
                                     slot_ids + off,
                                     anchor_tokens + off,
                                     pos_starts + off,
                                     K_block,
                                     out_drafts + size_t(off) * n_draft,
                                     temperatures ? (temperatures + off) : nullptr,
                                     top_ps       ? (top_ps + off)       : nullptr,
                                     rng_states   ? (rng_states + off)   : nullptr,
                                     &dev_us, &sel_us);
            off += cb;
        }
    }

    const double total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (stats) {
        stats->total_ms    = total_ms;
        stats->device_ms   = dev_us * 1.0e-3;
        stats->download_us = 0.0;
        stats->selector_us = sel_us;
        stats->used_split  = true;
    }
    return total_ms;
}

double DFlash2Drafter::ingest_and_draft_batch_native(uint32_t B,
                                                     const uint32_t* slot_ids,
                                                     uint64_t tap_dev_addr,
                                                     uint32_t tap_row_stride,
                                                     const int* ing_pos_starts,
                                                     const uint32_t* acc_counts,
                                                     const int32_t* anchor_tokens,
                                                     uint32_t K_block,
                                                     int32_t* out_drafts,
                                                     const float* temperatures,
                                                     const float* top_ps,
                                                     uint64_t* rng_states,
                                                     double* out_dev_us,
                                                     double* out_sel_us) {
    const auto t0 = std::chrono::steady_clock::now();

    auto pick_r_ing = [](uint32_t n) -> uint32_t {
        for (uint32_t bkt : {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 16u, 32u, 64u, 128u}) {
            if (bkt >= n) return bkt;
        }
        return 128u;
    };

    // 1. Collect all accepted Tap-A tokens for this native batch (usually <= 128 -> single fused run_chain!).
    //    If total accepted tokens > 128 (rare high-acceptance spike), flush leading 128-token ingest chunks first.
    uint32_t n_ing = 0u;
    double dev_us = 0.0;
    for (uint32_t b = 0; b < B; ++b) {
        const uint32_t acc_b = acc_counts[b];
        for (uint32_t t = 0; t < acc_b; ++t) {
            if (n_ing == DFlash2Dims::kMaxBatchIngR) {
                b_meta_host_[5 * 128 + 0] = static_cast<int32_t>(n_ing);
                std::atomic_thread_fence(std::memory_order_release);
                DirectPlan* ing_pl = get_or_build_batch_ingest_plan(DFlash2Dims::kMaxBatchIngR);
                ing_pl->patch_addr(kTagBatchIngTap, tap_dev_addr);
                if (!ing_pl->is_host_code()) rt_->flush_patches({&ing_pl, 1});
                dev_us += ing_pl->run();
                n_ing = 0u;
            }
            b_meta_host_[2 * 128 + n_ing] = static_cast<int32_t>(b * tap_row_stride + t);
            b_meta_host_[3 * 128 + n_ing] = static_cast<int32_t>(slot_ids[b]);
            b_meta_host_[4 * 128 + n_ing] = static_cast<int32_t>(ing_pos_starts[b] + int(t));
            ++n_ing;
        }
    }

    // 2. Populate draft metadata, exact shift-18 reciprocal, and anchor embeddings!
    int max_pos_L = 0;
    uint16_t* emb_dst = (K_block == 2u) ? b_embed_k2_host_
                      : ((K_block == 3u) ? b_embed_k3_host_
                      : ((K_block == 4u) ? b_embed_k4_host_ : b_embed_k6_host_));
    for (uint32_t b = 0; b < B; ++b) {
        const int draft_pos_b = ing_pos_starts[b] + int(acc_counts[b]);
        if (draft_pos_b > max_pos_L) max_pos_L = draft_pos_b;
        b_meta_host_[0 * 128 + b] = static_cast<int32_t>(slot_ids[b]);
        b_meta_host_[1 * 128 + b] = static_cast<int32_t>(draft_pos_b);
        std::memcpy(emb_dst + size_t(b * K_block) * DFlash2Dims::kH,
                    embed_host_ + size_t(anchor_tokens[b]) * DFlash2Dims::kH,
                    DFlash2Dims::kH * sizeof(uint16_t));
        if (draft_pos_b > ctx_len_[slot_ids[b]]) {
            ctx_len_[slot_ids[b]] = draft_pos_b;
            if (slot_ids[b] == 0u) cur_ctx_len_ = draft_pos_b;
        }
    }
    b_meta_host_[5 * 128 + 0] = static_cast<int32_t>(n_ing);
    b_meta_host_[5 * 128 + 1] = static_cast<int32_t>((262144u + B - 1u) / B);
    std::atomic_thread_fence(std::memory_order_release);

    // 3. Hardware-chain {batch_ingest_plan(R_ing), batch_draft_plan(B, K_block, mme_ck)} in ONE SCAL run_chain!
    const uint32_t mme_ck = (attn_mode_ == DFlash2AttnMode::ForceSplit)
        ? 0u
        : ((max_pos_L + int(K_block) <= 512) ? 512u : 2176u);
    DirectPlan* draft_pl = get_or_build_batch_draft_plan(B, K_block, mme_ck);
    if (n_ing == 0u) {
        dev_us += draft_pl->run();
    } else {
        const uint32_t r_ing = pick_r_ing(n_ing);
        DirectPlan* ing_pl = get_or_build_batch_ingest_plan(r_ing);
        ing_pl->patch_addr(kTagBatchIngTap, tap_dev_addr);
        std::array<DirectPlan*, 2> chain = {ing_pl, draft_pl};
        if (!ing_pl->is_host_code() || !draft_pl->is_host_code()) {
            rt_->flush_patches(chain);
        }
        dev_us += rt_->run_chain(chain);
    }

    // 4. Run AVX-512 CPU candidate_selector walk for all B streams
    const auto ts0 = std::chrono::steady_clock::now();
    const uint32_t n_draft = K_block - 1u;
    for (uint32_t b = 0; b < B; ++b) {
        const float temp = temperatures ? temperatures[b] : 0.0f;
        const float tp   = top_ps       ? top_ps[b]       : 1.0f;
        uint64_t*   rng  = rng_states   ? (rng_states + b) : nullptr;
        run_candidate_selector_n(anchor_tokens[b],
                                 b_top16_vals_host_ + size_t(b * n_draft) * DFlash2Dims::kSelTopK,
                                 b_top16_idx_host_  + size_t(b * n_draft) * DFlash2Dims::kSelTopK,
                                 b_z_proj_host_     + size_t(b * n_draft) * DFlash2Dims::kSelRank,
                                 n_draft,
                                 out_drafts + size_t(b * n_draft),
                                 temp, tp, rng);
    }
    const auto t1 = std::chrono::steady_clock::now();

    if (out_dev_us) *out_dev_us += dev_us;
    if (out_sel_us) *out_sel_us += std::chrono::duration<double, std::micro>(t1 - ts0).count();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

double DFlash2Drafter::ingest_and_draft_batch(uint32_t B,
                                              const uint32_t* slot_ids,
                                              uint64_t tap_dev_addr,
                                              uint32_t tap_row_stride,
                                              const int* ing_pos_starts,
                                              const uint32_t* acc_counts,
                                              const int32_t* anchor_tokens,
                                              uint32_t K_block,
                                              int32_t* out_drafts,
                                              const float* temperatures,
                                              const float* top_ps,
                                              uint64_t* rng_states,
                                              DFlash2DraftStats* stats) {
    if (max_slots_ <= 1u) {
        throw std::logic_error("DFlash2Drafter::ingest_and_draft_batch requires init with opts.max_slots > 1");
    }
    if (B == 0u || B > max_slots_ || !slot_ids || !ing_pos_starts || !acc_counts || !anchor_tokens || !out_drafts) {
        throw std::invalid_argument("DFlash2Drafter::ingest_and_draft_batch: invalid arguments");
    }
    if (K_block != 2u && K_block != 3u && K_block != 4u && K_block != 6u) {
        throw std::invalid_argument("DFlash2Drafter::ingest_and_draft_batch: K_block must be 2, 3, 4, or 6");
    }
    for (uint32_t b = 0; b < B; ++b) {
        if (slot_ids[b] >= max_slots_) {
            throw std::out_of_range("DFlash2Drafter::ingest_and_draft_batch: slot_id >= max_slots");
        }
    }

    const auto t0 = std::chrono::steady_clock::now();
    double dev_us = 0.0;
    double sel_us = 0.0;
    const uint32_t max_nb = max_native_batch_for_k(K_block);
    const uint32_t n_draft = K_block - 1u;
    const uint64_t tap_slot_bytes = uint64_t(tap_row_stride) * DFlash2Dims::kTapCatH * 2ull;

    if (B <= max_nb) {
        (void)ingest_and_draft_batch_native(B, slot_ids, tap_dev_addr, tap_row_stride,
                                            ing_pos_starts, acc_counts, anchor_tokens, K_block, out_drafts,
                                            temperatures, top_ps, rng_states, &dev_us, &sel_us);
    } else {
        const uint32_t n_chunks = (B + max_nb - 1u) / max_nb;
        const uint32_t base_c   = B / n_chunks;
        const uint32_t rem_c    = B % n_chunks;
        uint32_t off = 0u;
        for (uint32_t c = 0; c < n_chunks; ++c) {
            const uint32_t cb = base_c + ((c < rem_c) ? 1u : 0u);
            (void)ingest_and_draft_batch_native(cb,
                                                slot_ids + off,
                                                tap_dev_addr + uint64_t(off) * tap_slot_bytes,
                                                tap_row_stride,
                                                ing_pos_starts + off,
                                                acc_counts + off,
                                                anchor_tokens + off,
                                                K_block,
                                                out_drafts + size_t(off) * n_draft,
                                                temperatures ? (temperatures + off) : nullptr,
                                                top_ps       ? (top_ps + off)       : nullptr,
                                                rng_states   ? (rng_states + off)   : nullptr,
                                                &dev_us, &sel_us);
            off += cb;
        }
    }

    const double total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (stats) {
        stats->total_ms    = total_ms;
        stats->device_ms   = dev_us * 1.0e-3;
        stats->download_us = 0.0;
        stats->selector_us = sel_us;
        stats->used_split  = true;
    }
    return total_ms;
}

}  // namespace qwen4_direct
