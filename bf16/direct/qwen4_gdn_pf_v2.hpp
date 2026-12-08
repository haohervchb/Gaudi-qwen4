// SPDX-License-Identifier: Apache-2.0
// Reusable Direct-SCAL Qwen4-35B-A3B GDN Prefill v2.1 (Chunkwise-128, Chunk-Parallel Zero-Spill Conv+SiLU+L2,
// 2-Wide Packed 32x32 Exact Inverse + MME Block-Doubling 32->64->128, 100% On-Chip SRAM Phase 1 @ R=512,
// Overlapped prep_qk/prep_qkd + Double-Buffered Overlapped Chunks).
//
// Supports R = 512 (N = 4 chunks) and R = 1024 (N = 8 chunks), with three precision modes:
//   - Precision::F32          : All MME in FP32->FP32 (S_relL2 ~ 1.1e-5, out_relL2 ~ 5.7e-4, cos=1.000000!)
//   - Precision::HybridF32St  : F32 state path (S_relL2 ~ 1.1e-5) + BF16 qS/qkv
//   - Precision::FastBF16     : Exact F32 dbl32/dbl64/ws, BF16 kkt/qkt/lu/qS/qkv/kvn
#pragma once

#include "direct_runtime.hpp"
#include "qwen4_paths.hpp"
#include "qwen4_dims.hpp"
#include <array>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace qwen4_bf16 {

class Qwen4GdnPrefillV2 {
public:
    enum class Precision {
        F32 = 0,          // Exact FP32 MME everywhere (fastest AND highest accuracy on Gaudi2!)
        HybridF32St = 1,  // Exact FP32 state path + BF16 qS/qkv
        FastBF16 = 2,     // Exact FP32 dbl32/dbl64/ws + BF16 kkt/qkt/lu/qS/qkv/kvn
    };

    struct PatchTags {
        int conv_w    = -1;  // [8192, 4] F32
        int conv_b    = -1;  // [8192] F32 (only if has_bias)
        int hist_in   = -1;  // [8192, 3] BF16
        int hist_out  = -1;  // [8192, 3] BF16 (MUST NOT share tag/alias hist_in when N>1: TPCs 18..23 write ch=N-1 while TPCs 0..5 read ch=0!)
        int neg_exp_a = -1;  // [32] F32
        int dt_bias   = -1;  // [32] F32
        int norm_w    = -1;  // [128] F32
        int state_in  = -1;  // [128, 128, 32] F32
        int state_out = -1;  // [128, 128, 32] F32 (may share tag with state_in)
    };

    struct IOAddrs {
        uint64_t qkv_raw   = 0;  // [8192, R] BF16
        uint64_t conv_w    = 0;  // [8192, 4] F32
        uint64_t conv_b    = 0;  // [8192] F32 (or dummy)
        uint64_t hist_in   = 0;  // [8192, 3] BF16
        uint64_t hist_out  = 0;  // [8192, 3] BF16 (MUST NOT alias hist_in when N>1! Use ping-pong tmp buf)
        uint64_t ab_in     = 0;  // [64, R] F32 (or BF16 if ab_is_bf16)
        uint64_t neg_exp_a = 0;  // [32] F32
        uint64_t dt_bias   = 0;  // [32] F32
        uint64_t z_in      = 0;  // [4096, R] BF16
        uint64_t norm_w    = 0;  // [128] F32
        uint64_t state_in  = 0;  // [128, 128, 32] F32
        uint64_t state_out = 0;  // [128, 128, 32] F32 (may alias state_in)
        uint64_t out_bf16  = 0;  // [4096, R] BF16
        uint64_t dummy     = 0;  // >= 256 B dummy HBM
    };

    struct Options {
        uint32_t R          = 512;  // 512 (N=4) or 1024 (N=8)
        Precision precision = Precision::F32;
        bool is_reset       = false;
        bool has_bias       = false;
        bool ab_is_bf16     = false;
        bool use_silu_gate  = false;  // Qwen4 uses sigmoid (false)
        bool ab_precomputed = false;  // If true, caller already ran append_ab_gcum into sram_work_base!
        float l2_eps        = 1e-6f;
        float norm_eps      = 1e-6f;
    };

    static uint64_t required_hbm_scratch_bytes(uint32_t R) {
        const uint64_t N = R / 128u;
        const uint64_t chunk_32_f32 = 32ull * 128ull * 128ull * 4ull;  // 2 MiB
        const uint64_t chunk_16_f32 = 16ull * 128ull * 128ull * 4ull;  // 1 MiB
        uint64_t need = 5ull * N * chunk_32_f32;  // U, W, q_exp, k_dec, qk_decay
        if (N > 4u) {
            need += 3ull * N * chunk_32_f32 + 2ull * N * chunk_16_f32;  // L_inv, vb, kbe, qs, kn
        }
        return need + 4096ull;
    }

    static constexpr uint64_t kRequiredSramBytes = 40ull * 1024ull * 1024ull;

    Qwen4GdnPrefillV2(ep4_direct::DirectRuntime& rt,
                      const std::string& kernels_dir = qwen4_direct::bf16_path("kernels/build"),
                      const std::string& descs_dir   = qwen4_direct::bf16_path("direct/mme_descs_gdnv2"))
        : rt_(rt) {
        isa_ab_gcum_      = rt_.load_tpc_elf(kernels_dir + "/qwen4_gdn_pf_v2_ab_gcum.o");
        isa_conv_l2_f32_  = rt_.load_tpc_elf(kernels_dir + "/qwen4_gdn_pf_v2_conv_l2_f32.o");
        isa_conv_l2_bf16_ = rt_.load_tpc_elf(kernels_dir + "/qwen4_gdn_pf_v2_conv_l2_bf16.o");
        isa_tril32_       = rt_.load_tpc_elf(kernels_dir + "/qwen4_gdn_pf_v2_tril32.o");
        isa_pack_         = rt_.load_tpc_elf(kernels_dir + "/qwen4_gdn_pf_v2_pack.o");
        isa_prep_f32_     = rt_.load_tpc_elf(kernels_dir + "/qwen4_gdn_pf_v2_prep_f32.o");
        isa_prep_bf16_    = rt_.load_tpc_elf(kernels_dir + "/qwen4_gdn_pf_v2_prep_bf16.o");
        isa_comb_         = rt_.load_tpc_elf(kernels_dir + "/qwen4_gdn_pf_v2_comb.o");

        auto ld = [&](const std::string& name) {
            return ep4_direct::MmeTemplate::load_dir(descs_dir + "/" + name);
        };
        m_kkt_f32_B64_    = ld("gdn128_kkt_f32_B64");
        m_kkt_f32_B128_   = ld("gdn128_kkt_f32_B128");
        m_dbl32_f32_B256_ = ld("gdn128_dbl32_f32_B256");
        m_dbl32_f32_B512_ = ld("gdn128_dbl32_f32_B512");
        m_dbl64_f32_B128_ = ld("gdn128_dbl64_f32_B128");
        m_dbl64_f32_B256_ = ld("gdn128_dbl64_f32_B256");
        m_lu_f32_B128_    = ld("gdn128_lu_f32_B128");
        m_lu_f32_B256_    = ld("gdn128_lu_f32_B256");
        m_ws_f32_B32_     = ld("gdn128_ws_f32_B32");
        m_kvn_f32_B32_    = ld("gdn128_kvn_f32_B32");

        m_kkt_bf16_B64_   = ld("gdn128_kkt_bf16_f32_B64");
        m_kkt_bf16_B128_  = ld("gdn128_kkt_bf16_f32_B128");
        m_lu_bf16_B128_   = ld("gdn128_lu_bf16_f32_B128");
        m_lu_bf16_B256_   = ld("gdn128_lu_bf16_f32_B256");
        m_ws_bf16_B32_    = ld("gdn128_ws_bf16_f32_B32");
        m_kvn_bf16_B32_   = ld("gdn128_kvn_bf16_f32_B32");
    }

    // Optional pre-launch of ab_gcum (e.g., overlapped behind `in_proj_qkv` in full model -> 0 us exposed!).
    // Writes s_gcum, s_beta, s_bexp into the first 3 * (N * 16 KiB) bytes at `sram_work_base`.
    void append_ab_gcum(ep4_direct::DirectPlan& pl,
                        const IOAddrs& io,
                        uint64_t sram_work_base,
                        const Options& opt,
                        int wait_sob = -1,
                        uint32_t wait_target = 0,
                        int sig_sob = -1,
                        const PatchTags* tags_ptr = nullptr) const {
        const PatchTags tags = tags_ptr ? *tags_ptr : PatchTags{};
        using ep4_direct::DType;
        using ep4_direct::DirectTpcTensor;
        const uint32_t N = opt.R / 128u;
        const uint64_t sz_gc = uint64_t(N) * 32ull * 128ull * 4ull;
        const uint64_t s_gcum = (sram_work_base + 255ull) & ~255ull;
        const uint64_t s_beta = (s_gcum + sz_gc + 255ull) & ~255ull;
        const uint64_t s_bexp = (s_beta + sz_gc + 255ull) & ~255ull;
        auto t1 = [](uint64_t a, DType dt, uint32_t d0) {
            DirectTpcTensor t{}; t.addr = a; t.dtype = dt; t.dims = 1; t.sizes[0] = d0; return t;
        };
        auto t2 = [](uint64_t a, DType dt, uint32_t d0, uint32_t d1) {
            DirectTpcTensor t{}; t.addr = a; t.dtype = dt; t.dims = 2; t.sizes[0] = d0; t.sizes[1] = d1; return t;
        };
        auto t3 = [](uint64_t a, DType dt, uint32_t d0, uint32_t d1, uint32_t d2) {
            DirectTpcTensor t{}; t.addr = a; t.dtype = dt; t.dims = 3;
            t.sizes[0] = d0; t.sizes[1] = d1; t.sizes[2] = d2; return t;
        };
        const DirectTpcTensor dum = t1(io.dummy, DType::F32, 64);
        std::array<DirectTpcTensor, 16> ta = {
            t2(io.ab_in, opt.ab_is_bf16 ? DType::BF16 : DType::F32, 64, opt.R),
            t1(io.neg_exp_a, DType::F32, 32),
            t1(io.dt_bias,   DType::F32, 32),
            dum, dum, dum, dum, dum, dum,
            t3(s_gcum, DType::F32, 128, 32, N),
            t3(s_beta, DType::F32, 128, 32, N),
            t3(s_bexp, DType::F32, 128, 32, N),
            dum, dum, dum, dum,
        };
        std::array<int, 16> pt = {-1, tags.neg_exp_a, tags.dt_bias, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
        uint32_t l2_u = 0, nm_u = 0;
        std::memcpy(&l2_u, &opt.l2_eps, 4);
        std::memcpy(&nm_u, &opt.norm_eps, 4);
        const uint32_t fl = 4u | (opt.ab_is_bf16 ? 32u : 0u);
        std::array<uint32_t, 4> sr = {l2_u, nm_u, N, fl};
        pl.add_tpc(isa_ab_gcum_, ta, sr, 32u * N, 24u, wait_sob, wait_target, sig_sob, 0xf, pt);
    }

    // Append the complete GDN Prefill v2.1 core into `pl`.
    // Returns `{final_sob, final_target}`.
    std::pair<int, uint32_t> append_gdn_core(ep4_direct::DirectPlan& pl,
                                             const IOAddrs& io,
                                             uint64_t sram_work_base,
                                             uint64_t hbm_scratch_base,
                                             const Options& opt,
                                             int& sob,
                                             int wait_sob = -1,
                                             uint32_t wait_target = 0,
                                             int terminal_sig_sob = -1,
                                             const PatchTags* tags_ptr = nullptr) const {
        const PatchTags tags = tags_ptr ? *tags_ptr : PatchTags{};
        using ep4_direct::DType;
        using ep4_direct::DirectTpcTensor;
        if (opt.R != 512u && opt.R != 1024u) {
            throw std::runtime_error("Qwen4GdnPrefillV2: R must be 512 or 1024");
        }
        const uint32_t N = opt.R / 128u;
        const bool is_bf16_all = (opt.precision == Precision::FastBF16);
        const bool is_hybrid   = (opt.precision == Precision::HybridF32St);

        const bool qk_bf16     = is_bf16_all;
        const bool vk_bf16     = is_bf16_all;
        const bool linv_bf16   = is_bf16_all;
        const bool q_out_bf16  = (is_bf16_all || is_hybrid);
        const bool k_out_bf16  = is_bf16_all;
        const bool vnew_bf16   = is_bf16_all;
        const bool vnew_dual   = is_hybrid;
        const bool need_s_bf16 = (is_bf16_all || is_hybrid);

        const DType dt_qk   = qk_bf16    ? DType::BF16 : DType::F32;
        const DType dt_vk   = vk_bf16    ? DType::BF16 : DType::F32;
        const DType dt_linv = linv_bf16  ? DType::BF16 : DType::F32;
        const DType dt_qexp = q_out_bf16 ? DType::BF16 : DType::F32;
        const DType dt_kdec = k_out_bf16 ? DType::BF16 : DType::F32;
        const DType dt_qkd  = q_out_bf16 ? DType::BF16 : DType::F32;
        const DType dt_vnew = vnew_bf16  ? DType::BF16 : DType::F32;

        const auto& m_kkt   = (N == 4u) ? (qk_bf16   ? m_kkt_bf16_B64_  : m_kkt_f32_B64_)
                                        : (qk_bf16   ? m_kkt_bf16_B128_ : m_kkt_f32_B128_);
        const auto& m_dbl32 = (N == 4u) ? m_dbl32_f32_B256_ : m_dbl32_f32_B512_;
        const auto& m_dbl64 = (N == 4u) ? m_dbl64_f32_B128_ : m_dbl64_f32_B256_;
        const auto& m_lu    = (N == 4u) ? (linv_bf16 ? m_lu_bf16_B128_  : m_lu_f32_B128_)
                                        : (linv_bf16 ? m_lu_bf16_B256_  : m_lu_f32_B256_);
        const auto& m_ws    = m_ws_f32_B32_;
        const auto& m_qS    = q_out_bf16 ? m_ws_bf16_B32_  : m_ws_f32_B32_;
        const auto& m_qkv   = q_out_bf16 ? m_ws_bf16_B32_  : m_ws_f32_B32_;
        const auto& m_kvn   = k_out_bf16 ? m_kvn_bf16_B32_ : m_kvn_f32_B32_;

        auto align256 = [](uint64_t v) { return (v + 255ull) & ~255ull; };
        auto t1 = [](uint64_t a, DType dt, uint32_t d0) {
            DirectTpcTensor t{}; t.addr = a; t.dtype = dt; t.dims = 1; t.sizes[0] = d0; return t;
        };
        auto t2 = [](uint64_t a, DType dt, uint32_t d0, uint32_t d1) {
            DirectTpcTensor t{}; t.addr = a; t.dtype = dt; t.dims = 2; t.sizes[0] = d0; t.sizes[1] = d1; return t;
        };
        auto t3 = [](uint64_t a, DType dt, uint32_t d0, uint32_t d1, uint32_t d2) {
            DirectTpcTensor t{}; t.addr = a; t.dtype = dt; t.dims = 3;
            t.sizes[0] = d0; t.sizes[1] = d1; t.sizes[2] = d2; return t;
        };
        auto t4 = [](uint64_t a, DType dt, uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3) {
            DirectTpcTensor t{}; t.addr = a; t.dtype = dt; t.dims = 4;
            t.sizes[0] = d0; t.sizes[1] = d1; t.sizes[2] = d2; t.sizes[3] = d3; return t;
        };
        const DirectTpcTensor dum = t1(io.dummy, DType::F32, 64);

        // ---- Deterministic SRAM + HBM workspace allocation (strictly <= 40.0 MiB SRAM!) ----
        const uint64_t sz_16_f32  = uint64_t(N) * 16ull * 128ull * 128ull * 4ull;
        const uint64_t sz_16_qk   = uint64_t(N) * 16ull * 128ull * 128ull * (qk_bf16 ? 2ull : 4ull);
        const uint64_t sz_32_f32  = uint64_t(N) * 32ull * 128ull * 128ull * 4ull;
        const uint64_t sz_32_vk   = uint64_t(N) * 32ull * 128ull * 128ull * (vk_bf16 ? 2ull : 4ull);
        const uint64_t sz_32_linv = uint64_t(N) * 32ull * 128ull * 128ull * (linv_bf16 ? 2ull : 4ull);
        const uint64_t sz_32_qexp = uint64_t(N) * 32ull * 128ull * 128ull * (q_out_bf16 ? 2ull : 4ull);
        const uint64_t sz_32_kdec = uint64_t(N) * 32ull * 128ull * 128ull * (k_out_bf16 ? 2ull : 4ull);
        const uint64_t sz_32_qkd  = uint64_t(N) * 32ull * 128ull * 128ull * (q_out_bf16 ? 2ull : 4ull);
        const uint64_t sz_d32     = uint64_t(N) * 64ull * 32ull * 32ull * 4ull;   // 1 MiB (N=4) / 2 MiB (N=8)
        const uint64_t sz_d64     = uint64_t(N) * 32ull * 64ull * 64ull * 4ull;   // 2 MiB (N=4) / 4 MiB (N=8)
        const uint64_t sz_gc      = uint64_t(N) * 32ull * 128ull * 4ull;          // 64 KiB / 128 KiB

        uint64_t s_cur = align256(sram_work_base);
        auto s_alloc = [&](uint64_t bytes) {
            uint64_t p = s_cur;
            s_cur = align256(s_cur + bytes);
            return p;
        };
        uint64_t h_cur = align256(hbm_scratch_base);
        auto h_alloc = [&](uint64_t bytes) {
            uint64_t p = h_cur;
            h_cur = align256(h_cur + bytes);
            return p;
        };

        // Persistent across Phase 1 & Phase 2 (exact layout matching append_ab_gcum!)
        const uint64_t s_gcum = s_alloc(sz_gc);
        const uint64_t s_beta = s_alloc(sz_gc);
        const uint64_t s_bexp = s_alloc(sz_gc);
        const uint64_t s_phase_base = s_cur;

        // Phase 1 layout: at N=4 (R=512), 100% of Phase 1 tensors including L_inv F32 live in SRAM (peak 39.2 MiB)!
        const uint64_t p_vb   = (N == 4u) ? s_alloc(sz_32_vk) : h_alloc(sz_32_vk);
        const uint64_t p_kbe  = (N == 4u) ? s_alloc(sz_32_vk) : h_alloc(sz_32_vk);
        const uint64_t p_qs   = (N == 4u) ? s_alloc(sz_16_qk) : h_alloc(sz_16_qk);
        const uint64_t p_kn   = (N == 4u) ? s_alloc(sz_16_qk) : h_alloc(sz_16_qk);
        const uint64_t s_kkt  = s_alloc(sz_16_f32);  // DEAD after tril32 -> reused by T32, Off32, D64_0, Off64!
        const uint64_t s_qkt  = s_alloc(sz_16_f32);  // DEAD after prep_qkd!
        const uint64_t s_d32e = s_alloc(sz_d32);     // DEAD after pack64 -> reused (with s_d32o) by T64!
        const uint64_t s_d32o = s_alloc(sz_d32);
        const uint64_t s_a32  = s_alloc(sz_d32);
        const uint64_t s_a64  = s_alloc(sz_d64);
        const uint64_t s_d64_1 = s_alloc(sz_d64);

        // Exact zero-overlap lifetime aliases inside dead Phase 1 SRAM buffers
        const uint64_t s_t32   = s_kkt;
        const uint64_t s_off32 = s_kkt + sz_d32;
        const uint64_t s_d64_0 = s_kkt + 2ull * sz_d32;
        const uint64_t s_t64   = s_d32e;  // spans s_d32e + s_d32o (= 2*sz_d32 == sz_d64)
        const uint64_t s_off64 = s_kkt;   // spans s_t32 + s_off32 (= 2*sz_d32 == sz_d64)

        // L_inv: at N=4, reuses dead [p_qs, p_kn] (= 2 * sz_16_qk == sz_32_linv) strictly AFTER prep_qk!
        const uint64_t p_linv = (N == 4u) ? p_qs : h_alloc(sz_32_linv);
        const uint64_t s_p1_end = s_cur;

        // Phase 1 -> Phase 2 handoff buffers in HBM
        const uint64_t d_U    = h_alloc(sz_32_f32);
        const uint64_t d_W    = h_alloc(sz_32_f32);
        const uint64_t d_qexp = h_alloc(sz_32_qexp);
        const uint64_t d_kdec = h_alloc(sz_32_kdec);
        const uint64_t d_qkd  = h_alloc(sz_32_qkd);

        // Phase 2 layout (reuses SRAM starting at s_phase_base! Total ~18.2 MiB!)
        s_cur = s_phase_base;
        constexpr uint64_t ch_f32_bytes  = 32ull * 128ull * 128ull * 4ull;
        constexpr uint64_t ch_bf16_bytes = 32ull * 128ull * 128ull * 2ull;
        const uint64_t s_S_f32     = s_alloc(ch_f32_bytes);
        const uint64_t s_S_bf16    = s_alloc(ch_bf16_bytes);
        const uint64_t s_ws        = s_alloc(ch_f32_bytes);
        const uint64_t s_vnew_f32  = s_alloc(ch_f32_bytes);
        const uint64_t s_vnew_bf16 = s_alloc(ch_bf16_bytes);
        const uint64_t s_kvn       = s_alloc(ch_f32_bytes);
        const uint64_t s_qS[2]     = {s_alloc(ch_f32_bytes), s_alloc(ch_f32_bytes)};
        const uint64_t s_qkv[2]    = {s_alloc(ch_f32_bytes), s_alloc(ch_f32_bytes)};
        const uint64_t s_p2_end    = s_cur;

        const uint64_t peak_sram = (s_p1_end > s_p2_end ? s_p1_end : s_p2_end) - sram_work_base;
        if (peak_sram > kRequiredSramBytes) {
            throw std::runtime_error("Qwen4GdnPrefillV2: SRAM budget exceeded: " + std::to_string(peak_sram));
        }

        uint32_t l2_eps_u = 0, norm_eps_u = 0;
        std::memcpy(&l2_eps_u,   &opt.l2_eps,   4);
        std::memcpy(&norm_eps_u, &opt.norm_eps, 4);

        // ==================== PHASE 1 (100% Monotonic-Fence & Overlapped!) ====================
        const int s_conv  = sob++;
        const int s_kkt_s = sob++;
        const int s_tril  = sob++;
        const int s_t32_s = sob++;
        const int s_o32_s = sob++;
        const int s_p64_s = sob++;
        const int s_t64_s = sob++;
        const int s_o64_s = sob++;
        const int s_p128  = sob++;
        const int s_uw    = sob++;

        // 0. Tiny ab_gcum (grid = 32*N) -> s_gcum, s_beta, s_bexp in SRAM (skipped if precomputed!)
        int conv_wait_sob = wait_sob;
        uint32_t conv_wait_tgt = wait_target;
        if (!opt.ab_precomputed) {
            append_ab_gcum(pl, io, sram_work_base, opt, wait_sob, wait_target, -1, tags_ptr);
            conv_wait_sob = -1;
            conv_wait_tgt = 0u;
        }

        // 1. Chunk-parallel zero-spill conv_l2 (grid = 64*N) -> SRAM @ N=4!
        {
            std::array<DirectTpcTensor, 16> tc = {
                t2(io.qkv_raw, DType::BF16, 8192, opt.R),
                t2(io.conv_w,  DType::F32,  8192, 4),
                t2(io.hist_in, DType::BF16, 8192, 3),
                t3(s_beta,     DType::F32,  128, 32, N),
                t3(s_bexp,     DType::F32,  128, 32, N),
                t1(io.conv_b,  DType::F32,  8192),
                dum, dum, dum,
                t4(p_qs,   dt_qk, 128, 128, 16, N),
                t4(p_kn,   dt_qk, 128, 128, 16, N),
                t4(p_vb,   dt_vk, 128, 128, 32, N),
                t4(p_kbe,  dt_vk, 128, 128, 32, N),
                t2(io.hist_out, DType::BF16, 8192, 3),
                dum, dum,
            };
            std::array<int, 16> pt = {
                -1, tags.conv_w, tags.hist_in, -1, -1, tags.conv_b,
                -1, -1, -1, -1, -1, -1, -1, tags.hist_out, -1, -1
            };
            uint32_t fl = 0u;
            if (opt.has_bias) fl |= 32u;
            if (qk_bf16)      fl |= 64u;
            if (vk_bf16)      fl |= 128u;
            if (opt.is_reset) fl |= 256u;
            std::array<uint32_t, 4> sr = {l2_eps_u, norm_eps_u, N, fl};
            const uint64_t conv_isa = (qk_bf16 || vk_bf16) ? isa_conv_l2_bf16_ : isa_conv_l2_f32_;
            pl.add_tpc(conv_isa, tc, sr, 64u * N, 24u, conv_wait_sob, conv_wait_tgt, s_conv, 0xf, pt);
        }

        // 2. MME kkt (signals s_kkt_s immediately so tril32 overlaps qkt!) + qkt (runs before dbl32!)
        pl.add_mme(m_kkt, p_kn, p_kn, s_kkt, 0, s_conv, 24u, s_kkt_s);
        pl.add_mme(m_kkt, p_qs, p_kn, s_qkt, 0, -1,     0u,  -1);

        // 3. TPC tril32 (grid = 64*N, 8 KiB VLM) — overlaps MME qkt!
        {
            std::array<DirectTpcTensor, 16> tt = {
                t4(s_kkt,  DType::F32, 128, 128, 16, N),
                t3(s_gcum, DType::F32, 128, 32, N),
                t3(s_beta, DType::F32, 128, 32, N),
                dum, dum, dum, dum, dum, dum,
                t3(s_d32e, DType::F32, 32, 32, 64u * N),
                t3(s_d32o, DType::F32, 32, 32, 64u * N),
                t3(s_a32,  DType::F32, 32, 32, 64u * N),
                t3(s_a64,  DType::F32, 64, 64, 32u * N),
                dum, dum, dum,
            };
            std::array<uint32_t, 4> sr = {l2_eps_u, norm_eps_u, N, 1u};
            pl.add_tpc(isa_tril32_, tt, sr, 64u * N, 24u, s_kkt_s, m_kkt.signal_count, s_tril);
        }

        // 4. MME Level-1 doubling (32->64)  ||  TPC prep_qk (q_exp + k_dec, 0 us exposed!)
        pl.add_mme(m_dbl32, s_a32,  s_d32e, s_t32,   0, s_tril,  24u,                  s_t32_s);
        pl.add_mme(m_dbl32, s_d32o, s_t32,  s_off32, 0, s_t32_s, m_dbl32.signal_count, s_o32_s);
        {
            std::array<DirectTpcTensor, 16> tp = {
                t4(p_qs,   dt_qk,      128, 128, 16, N),
                t4(p_kn,   dt_qk,      128, 128, 16, N),
                dum,
                t3(s_gcum, DType::F32, 128, 32,  N),
                dum, dum, dum, dum, dum,
                t4(d_qexp, dt_qexp, 128, 128, 32, N),
                t4(d_kdec, dt_kdec, 128, 128, 32, N),
                dum, dum, dum, dum, dum,
            };
            uint32_t fl = 2u | (2u << 3);  // mode=2, sub=2 (prep_qk)
            if (qk_bf16)    fl |= 32u;
            if (q_out_bf16) fl |= 64u;
            if (k_out_bf16) fl |= 128u;
            std::array<uint32_t, 4> sr = {l2_eps_u, norm_eps_u, N, fl};
            const uint64_t prep_isa = (qk_bf16 || q_out_bf16 || k_out_bf16) ? isa_prep_bf16_ : isa_prep_f32_;
            pl.add_tpc(prep_isa, tp, sr, 64u * N, 24u, -1, 0u, -1);
        }

        // 5. TPC pack64 (waits monotonically on s_o32_s -> prep_qk is already done!)
        {
            std::array<DirectTpcTensor, 16> tp = {
                t3(s_d32e,  DType::F32, 32, 32, 64u * N),
                t3(s_d32o,  DType::F32, 32, 32, 64u * N),
                t3(s_off32, DType::F32, 32, 32, 64u * N),
                dum, dum, dum, dum, dum, dum,
                t3(s_d64_0, DType::F32, 64, 64, 32u * N),
                t3(s_d64_1, DType::F32, 64, 64, 32u * N),
                dum, dum, dum, dum, dum,
            };
            std::array<uint32_t, 4> sr = {l2_eps_u, norm_eps_u, N, 2u | (0u << 3)};
            pl.add_tpc(isa_pack_, tp, sr, 64u * N, 24u, s_o32_s, m_dbl32.signal_count, s_p64_s);
        }

        // 6. MME Level-2 doubling (64->128)
        pl.add_mme(m_dbl64, s_a64,   s_d64_0, s_t64,   0, s_p64_s, 24u,                  s_t64_s);
        pl.add_mme(m_dbl64, s_d64_1, s_t64,   s_off64, 0, s_t64_s, m_dbl64.signal_count, s_o64_s);

        // 7. TPC pack128: assemble L_inv [128,128,32*N] -> SRAM @ N=4 (reusing dead p_qs+p_kn!)
        {
            std::array<DirectTpcTensor, 16> tp = {
                t3(s_d64_0, DType::F32, 64, 64, 32u * N),
                t3(s_d64_1, DType::F32, 64, 64, 32u * N),
                t3(s_off64, DType::F32, 64, 64, 32u * N),
                dum, dum, dum, dum, dum, dum,
                t3(p_linv,  dt_linv, 128, 128, 32u * N),
                dum, dum, dum, dum, dum, dum,
            };
            const uint32_t fl = 2u | (1u << 3) | (linv_bf16 ? 32u : 0u);
            std::array<uint32_t, 4> sr = {l2_eps_u, norm_eps_u, N, fl};
            pl.add_tpc(isa_pack_, tp, sr, 64u * N, 24u, s_o64_s, m_dbl64.signal_count, s_p128);
        }

        // 8. MME U = L_inv @ v_beta, W = L_inv @ k_beta_exp (BOTH in SRAM @ N=4!) || TPC prep_qkd (100% hidden!)
        pl.add_mme(m_lu, p_linv, p_vb,  d_U, 0, s_p128, 24u, s_uw);
        pl.add_mme(m_lu, p_linv, p_kbe, d_W, 0, -1,     0u,  s_uw);
        {
            std::array<DirectTpcTensor, 16> tp = {
                dum, dum,
                t4(s_qkt,  DType::F32, 128, 128, 16, N),
                t3(s_gcum, DType::F32, 128, 32,  N),
                dum, dum, dum, dum, dum,
                dum, dum,
                t4(d_qkd,  dt_qkd,     128, 128, 32, N),
                dum, dum, dum, dum,
            };
            uint32_t fl = 2u | (3u << 3) | (q_out_bf16 ? 32u : 0u);  // mode=2, sub=3 (prep_qkd)
            std::array<uint32_t, 4> sr = {l2_eps_u, norm_eps_u, N, fl};
            const uint64_t prep_isa = q_out_bf16 ? isa_prep_bf16_ : isa_prep_f32_;
            const uint32_t qkd_grid = q_out_bf16 ? (64u * N) : (96u * N);
            pl.add_tpc(prep_isa, tp, sr, qkd_grid, 24u, -1, 0u, s_uw);
        }

        uint32_t uw_tgt = 2u * m_lu.signal_count + 24u;

        int p2_start_sob = s_uw;
        uint32_t p2_start_tgt = uw_tgt;
        if (need_s_bf16 && !opt.is_reset) {
            const int s_cs = sob++;
            std::array<DirectTpcTensor, 16> tcs = {
                dum, dum, t3(io.state_in, DType::F32, 128, 128, 32), dum, dum, dum, dum, dum, dum,
                dum, dum, dum, t3(s_S_bf16, DType::BF16, 128, 128, 32), dum, dum, dum,
            };
            std::array<int, 16> pt = {-1, -1, tags.state_in, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
            std::array<uint32_t, 4> sr = {l2_eps_u, norm_eps_u, 0u, 3u | (3u << 3)};
            pl.add_tpc(isa_comb_, tcs, sr, 256u, 24u, s_uw, uw_tgt, s_cs, 0xf, pt);
            p2_start_sob = s_cs;
            p2_start_tgt = 24u;
        }

        // ==================== PHASE 2: N Double-Buffered Overlapped Chunks ====================
        const uint64_t ch_qexp_bytes = q_out_bf16 ? ch_bf16_bytes : ch_f32_bytes;
        const uint64_t ch_kdec_bytes = k_out_bf16 ? ch_bf16_bytes : ch_f32_bytes;
        const uint64_t ch_qkd_bytes  = q_out_bf16 ? ch_bf16_bytes : ch_f32_bytes;
        const uint32_t silu_bit      = opt.use_silu_gate ? 256u : 0u;

        int prev_st_sob = p2_start_sob;
        uint32_t prev_st_tgt = p2_start_tgt;
        bool prev_was_reset = false;
        int last_qready_sob = -1;
        uint32_t last_qready_tgt = 0u;

        for (uint32_t ch = 0; ch < N; ++ch) {
            const uint32_t buf = ch & 1u;
            const uint64_t U_ch    = d_U    + uint64_t(ch) * ch_f32_bytes;
            const uint64_t W_ch    = d_W    + uint64_t(ch) * ch_f32_bytes;
            const uint64_t qexp_ch = d_qexp + uint64_t(ch) * ch_qexp_bytes;
            const uint64_t kdec_ch = d_kdec + uint64_t(ch) * ch_kdec_bytes;
            const uint64_t qkd_ch  = d_qkd  + uint64_t(ch) * ch_qkd_bytes;

            const bool ch_is_reset = (ch == 0u && opt.is_reset);
            const bool is_last     = (ch + 1u == N);
            const uint64_t S_in_f32  = (ch == 0u) ? io.state_in  : s_S_f32;
            const int S_in_tag       = (ch == 0u) ? tags.state_in : -1;
            const uint64_t S_out_f32 = is_last ? io.state_out : s_S_f32;
            const int S_out_tag      = is_last ? tags.state_out : -1;
            const bool emit_s_bf16   = need_s_bf16 && !is_last;

            const int s_kvn_s = sob++;
            const int s_st_s  = sob++;
            uint32_t st_tgt   = 24u;

            uint64_t vnew_for_kvn = s_vnew_f32;
            uint64_t vnew_for_qkv = (vnew_bf16 || vnew_dual) ? s_vnew_bf16 : s_vnew_f32;
            if (vnew_bf16) vnew_for_kvn = s_vnew_bf16;

            int kvn_wait_sob = -1;
            uint32_t kvn_wait_tgt = 0u;

            if (ch_is_reset) {
                if (vnew_bf16 || vnew_dual) {
                    const int s_vn = sob++;
                    std::array<DirectTpcTensor, 16> tv = {
                        t3(U_ch, DType::F32, 128, 128, 32), dum, dum, dum, dum, dum, dum, dum, dum,
                        t3(vnew_bf16 ? s_vnew_bf16 : s_vnew_f32, dt_vnew, 128, 128, 32),
                        dum, dum,
                        t3(s_vnew_bf16, DType::BF16, 128, 128, 32),
                        dum, dum, dum,
                    };
                    uint32_t fl = 3u | (0u << 3) | 32u;  // sub=0 (v_new), reset=1
                    if (vnew_bf16) fl |= 64u;
                    if (vnew_dual) fl |= 128u;
                    std::array<uint32_t, 4> sr = {l2_eps_u, norm_eps_u, ch, fl};
                    pl.add_tpc(isa_comb_, tv, sr, 256u, 24u, prev_st_sob, prev_st_tgt, s_vn);
                    kvn_wait_sob = s_vn;
                    kvn_wait_tgt = 24u;
                } else {
                    vnew_for_kvn = U_ch;
                    vnew_for_qkv = U_ch;
                    kvn_wait_sob = prev_st_sob;
                    kvn_wait_tgt = prev_st_tgt;
                }
            } else {
                const int s_ws_s = sob++;
                const int s_vn   = sob++;
                pl.add_mme(m_ws, W_ch, S_in_f32, s_ws, 0,
                           prev_st_sob, prev_st_tgt, s_ws_s, {-1, S_in_tag, -1, -1});

                const uint64_t S_for_qS = q_out_bf16 ? s_S_bf16 : S_in_f32;
                const int S_for_qS_tag  = q_out_bf16 ? -1 : S_in_tag;
                const int qs_sig = is_last ? s_st_s : -1;
                if (is_last) st_tgt += m_qS.signal_count;
                pl.add_mme(m_qS, qexp_ch, S_for_qS, s_qS[buf], 0,
                           -1, 0u, qs_sig, {-1, S_for_qS_tag, -1, -1});

                // TPC v_new(ch) overlaps MME qS(ch)
                {
                    std::array<DirectTpcTensor, 16> tv = {
                        t3(U_ch, DType::F32, 128, 128, 32),
                        t3(s_ws, DType::F32, 128, 128, 32),
                        dum, dum, dum, dum, dum, dum, dum,
                        t3(vnew_bf16 ? s_vnew_bf16 : s_vnew_f32, dt_vnew, 128, 128, 32),
                        dum, dum,
                        t3(s_vnew_bf16, DType::BF16, 128, 128, 32),
                        dum, dum, dum,
                    };
                    uint32_t fl = 3u | (0u << 3);
                    if (vnew_bf16) fl |= 64u;
                    if (vnew_dual) fl |= 128u;
                    std::array<uint32_t, 4> sr = {l2_eps_u, norm_eps_u, ch, fl};
                    pl.add_tpc(isa_comb_, tv, sr, 256u, 24u, s_ws_s, m_ws.signal_count, s_vn);
                }
                kvn_wait_sob = s_vn;
                kvn_wait_tgt = 24u;
            }

            // MME kvn(ch) then qkv(ch)
            pl.add_mme(m_kvn, kdec_ch, vnew_for_kvn, s_kvn, 0, kvn_wait_sob, kvn_wait_tgt, s_kvn_s);
            const int qkv_sig = is_last ? s_st_s : -1;
            if (is_last) st_tgt += m_qkv.signal_count;
            pl.add_mme(m_qkv, qkd_ch, vnew_for_qkv, s_qkv[buf], 0, -1, 0u, qkv_sig);

            // Overlap TPC out_norm(ch - 1) while MME runs kvn(ch) (strictly monotonic: wait_sob = -1!)
            if (ch >= 1u) {
                const uint32_t pbuf = (ch - 1u) & 1u;
                std::array<DirectTpcTensor, 16> to = {
                    dum, dum, dum, dum, dum,
                    t3(s_qS[pbuf],  DType::F32, 128, 128, 32),
                    t3(s_qkv[pbuf], DType::F32, 128, 128, 32),
                    t2(io.z_in,     DType::BF16, 4096, opt.R),
                    t1(io.norm_w,   DType::F32, 128),
                    dum, dum,
                    t2(io.out_bf16, DType::BF16, 4096, opt.R),
                    dum, dum, dum, dum,
                };
                std::array<int, 16> pt = {-1, -1, -1, -1, -1, -1, -1, -1, tags.norm_w, -1, -1, -1, -1, -1, -1, -1};
                const uint32_t fl = 3u | (2u << 3) | (prev_was_reset ? 32u : 0u) | silu_bit;
                std::array<uint32_t, 4> sr = {l2_eps_u, norm_eps_u, ch - 1u, fl};
                pl.add_tpc(isa_comb_, to, sr, 256u, 24u, -1, 0u, s_st_s, 0xf, pt);
                st_tgt += 24u;
            }

            // TPC S_update(ch) overlaps MME qkv(ch)
            {
                std::array<DirectTpcTensor, 16> ts = {
                    dum, dum,
                    t3(S_in_f32, DType::F32, 128, 128, 32),
                    t3(s_gcum,   DType::F32, 128, 32,  N),
                    t3(s_kvn,    DType::F32, 128, 128, 32),
                    dum, dum, dum, dum, dum,
                    t3(S_out_f32, DType::F32,  128, 128, 32),
                    dum,
                    t3(s_S_bf16,  DType::BF16, 128, 128, 32),
                    dum, dum, dum,
                };
                std::array<int, 16> pt = {-1, -1, S_in_tag, -1, -1, -1, -1, -1, -1, -1, S_out_tag, -1, -1, -1, -1, -1};
                const uint32_t fl = 3u | (1u << 3) | (ch_is_reset ? 32u : 0u) | (emit_s_bf16 ? 128u : 0u);
                std::array<uint32_t, 4> sr = {l2_eps_u, norm_eps_u, ch, fl};
                pl.add_tpc(isa_comb_, ts, sr, 256u, 24u, s_kvn_s, m_kvn.signal_count, s_st_s, 0xf, pt);
            }

            prev_was_reset = ch_is_reset;
            if (is_last) {
                last_qready_sob = s_st_s;
                last_qready_tgt = st_tgt;
            } else {
                prev_st_sob = s_st_s;
                prev_st_tgt = st_tgt;
            }
        }

        // Final out_norm(N - 1)
        {
            const uint32_t lch  = N - 1u;
            const uint32_t lbuf = lch & 1u;
            std::array<DirectTpcTensor, 16> to = {
                dum, dum, dum, dum, dum,
                t3(s_qS[lbuf],  DType::F32, 128, 128, 32),
                t3(s_qkv[lbuf], DType::F32, 128, 128, 32),
                t2(io.z_in,     DType::BF16, 4096, opt.R),
                t1(io.norm_w,   DType::F32, 128),
                dum, dum,
                t2(io.out_bf16, DType::BF16, 4096, opt.R),
                dum, dum, dum, dum,
            };
            std::array<int, 16> pt = {-1, -1, -1, -1, -1, -1, -1, -1, tags.norm_w, -1, -1, -1, -1, -1, -1, -1};
            const uint32_t fl = 3u | (2u << 3) | (prev_was_reset ? 32u : 0u) | silu_bit;
            std::array<uint32_t, 4> sr = {l2_eps_u, norm_eps_u, lch, fl};
            pl.add_tpc(isa_comb_, to, sr, 256u, 24u, last_qready_sob, last_qready_tgt, terminal_sig_sob, 0xf, pt);
        }

        if (terminal_sig_sob < 0) return {-1, 0u};
        return {terminal_sig_sob, 24u};
    }

    // Accessors for standalone per-stage micro-profiling
    uint64_t isa_ab_gcum() const { return isa_ab_gcum_; }
    uint64_t isa_conv_l2(bool bf16 = false) const { return bf16 ? isa_conv_l2_bf16_ : isa_conv_l2_f32_; }
    uint64_t isa_tril32()  const { return isa_tril32_; }
    uint64_t isa_pack()    const { return isa_pack_; }
    uint64_t isa_prep(bool bf16 = false) const { return bf16 ? isa_prep_bf16_ : isa_prep_f32_; }
    uint64_t isa_comb()    const { return isa_comb_; }
    const ep4_direct::MmeTemplate& mme_kkt(uint32_t N, bool bf16) const {
        return (N == 4u) ? (bf16 ? m_kkt_bf16_B64_ : m_kkt_f32_B64_) : (bf16 ? m_kkt_bf16_B128_ : m_kkt_f32_B128_);
    }
    const ep4_direct::MmeTemplate& mme_dbl32(uint32_t N) const { return (N == 4u) ? m_dbl32_f32_B256_ : m_dbl32_f32_B512_; }
    const ep4_direct::MmeTemplate& mme_dbl64(uint32_t N) const { return (N == 4u) ? m_dbl64_f32_B128_ : m_dbl64_f32_B256_; }
    const ep4_direct::MmeTemplate& mme_lu(uint32_t N, bool bf16) const {
        return (N == 4u) ? (bf16 ? m_lu_bf16_B128_ : m_lu_f32_B128_) : (bf16 ? m_lu_bf16_B256_ : m_lu_f32_B256_);
    }
    const ep4_direct::MmeTemplate& mme_ws(bool bf16)  const { return bf16 ? m_ws_bf16_B32_  : m_ws_f32_B32_; }
    const ep4_direct::MmeTemplate& mme_kvn(bool bf16) const { return bf16 ? m_kvn_bf16_B32_ : m_kvn_f32_B32_; }

private:
    ep4_direct::DirectRuntime& rt_;
    uint64_t isa_ab_gcum_      = 0;
    uint64_t isa_conv_l2_f32_  = 0;
    uint64_t isa_conv_l2_bf16_ = 0;
    uint64_t isa_tril32_       = 0;
    uint64_t isa_pack_         = 0;
    uint64_t isa_prep_f32_     = 0;
    uint64_t isa_prep_bf16_    = 0;
    uint64_t isa_comb_         = 0;

    ep4_direct::MmeTemplate m_kkt_f32_B64_, m_kkt_f32_B128_;
    ep4_direct::MmeTemplate m_dbl32_f32_B256_, m_dbl32_f32_B512_;
    ep4_direct::MmeTemplate m_dbl64_f32_B128_, m_dbl64_f32_B256_;
    ep4_direct::MmeTemplate m_lu_f32_B128_, m_lu_f32_B256_;
    ep4_direct::MmeTemplate m_ws_f32_B32_, m_kvn_f32_B32_;
    ep4_direct::MmeTemplate m_kkt_bf16_B64_, m_kkt_bf16_B128_;
    ep4_direct::MmeTemplate m_lu_bf16_B128_, m_lu_bf16_B256_;
    ep4_direct::MmeTemplate m_ws_bf16_B32_, m_kvn_bf16_B32_;
};

}  // namespace qwen4_bf16
