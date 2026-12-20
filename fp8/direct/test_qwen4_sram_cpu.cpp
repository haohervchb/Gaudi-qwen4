// SPDX-License-Identifier: Apache-2.0
// 100% CPU-only self-test verifying Qwen4-35B-A3B-FP8 architecture constants, layer indexing,
// forbidden-card rejection guard, and 48 MiB Gaudi2 decode & prefill SRAM layouts (zero overlap!).
#include "qwen4_sram.hpp"

#include <cstdio>
#include <stdexcept>
#include <vector>

int main() {
    using namespace qwen4_direct;
    constexpr uint64_t kFakeSramBase = 0x1000000000ull;

    std::printf("=== Qwen4-35B-A3B-FP8 48 MiB Gaudi2 SRAM Layout & Geometry Self-Test (100%% CPU-only) ===\n");

    // 1. Decode SRAM layouts: T in {1, 4, 5, 6, 8, 16, 32, 64}
    std::printf("\n--- Decode / Speculative-Verify SRAM Layouts ---\n");
    for (uint32_t T : {1u, 4u, 5u, 6u, 8u, 16u, 32u, 64u}) {
        const auto dec = Qwen4DecodeSramLayout::build(kFakeSramBase, T);
        std::printf("  %s  [OK]\n", dec.report().c_str());
        // Verify 10-tile LM head variant too
        const auto dec10 = Qwen4DecodeSramLayout::build(kFakeSramBase, T, 2048u, Qwen4Dims::LM_HEAD_TILE_10);
        if (dec10.total_peak > Qwen4Dims::GAUDI2_SRAM_BYTES) {
            std::fprintf(stderr, "ERROR: Decode T=%u LM_TILE_10 overflow!\n", T);
            return 1;
        }
    }

    // 2. Prefill SRAM layouts: T in {128, 256, 512, 1024, 2048} for both (C=64, Mmax=256) and (C=128, Mmax=128)
    std::printf("\n--- Prefill SRAM Layouts (C=64/Mmax=256 & C=128/Mmax=128) ---\n");
    for (uint32_t T : {128u, 256u, 512u, 1024u, 2048u}) {
        const auto pf64 = Qwen4PrefillSramLayout::build(kFakeSramBase, T, 64u, 256u);
        std::printf("  %s  [OK]\n", pf64.report().c_str());
        const auto pf128 = Qwen4PrefillSramLayout::build(kFakeSramBase, T, 128u, 128u);
        std::printf("  %s  [OK]\n", pf128.report().c_str());
    }

    // 3. Negative overlap test: verify assert_no_overlap() actually catches overlapping regions!
    {
        bool caught = false;
        try {
            std::vector<SramRegion> bad = {
                {"buf_a", "neg_test", kFakeSramBase + 0x10000ull, 4096ull},
                {"buf_b", "neg_test", kFakeSramBase + 0x10800ull, 4096ull},
            };
            assert_no_overlap(bad, kFakeSramBase + 0x10000ull,
                              Qwen4Dims::GAUDI2_SRAM_BYTES - 0x10000ull, "NegOverlapTest");
        } catch (const std::runtime_error&) {
            caught = true;
        }
        if (!caught) {
            std::fprintf(stderr, "ERROR: assert_no_overlap failed to catch deliberate overlap!\n");
            return 1;
        }
    }

    // 4. Verify 3:1 hybrid GDN (30) / QSA Full-Attn (10) layer indexing & PLE layer
    int n_gdn = 0, n_full = 0, n_ple = 0;
    for (int l = 0; l < int(NUM_LAYERS); ++l) {
        if (is_ple_layer(l)) {
            if (l != 1) {
                std::fprintf(stderr, "ERROR: unexpected PLE layer %d (expected 1)\n", l);
                return 1;
            }
            ++n_ple;
        }
        if (is_full_attn_layer(l)) {
            if (full_attn_idx(l) != n_full) {
                std::fprintf(stderr, "ERROR: full_attn_idx(%d)=%d != %d\n", l, full_attn_idx(l), n_full);
                return 1;
            }
            ++n_full;
        } else {
            if (gdn_layer_idx(l) != n_gdn) {
                std::fprintf(stderr, "ERROR: gdn_layer_idx(%d)=%d != %d\n", l, gdn_layer_idx(l), n_gdn);
                return 1;
            }
            ++n_gdn;
        }
    }
    if (n_gdn != 30 || n_full != 10 || n_ple != 1) {
        std::fprintf(stderr, "ERROR: expected 30 GDN / 10 QSA / 1 PLE, got %d / %d / %d\n", n_gdn, n_full, n_ple);
        return 1;
    }
    std::printf("\n  [Hybrid 3:1 check] 30 GDN (idx 0..29) + 10 QSA (L3,L7,...,L39; idx 0..9) + PLE@L1  [OK]\n");

    // 5. Pure CPU-only card guard negative test (NEVER acquires any allowed card!)
    ::unsetenv("QWEN4_ALLOWED_MODULES");
    for (int invalid : {-1, 8, 99}) {
        bool rejected = false;
        try {
            auto g = acquire_safe_gaudi_card(invalid);
            (void)g;
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        if (!rejected) {
            std::fprintf(stderr, "ERROR: acquire_safe_gaudi_card(%d) did not reject invalid module!\n", invalid);
            return 1;
        }
    }
    for (int mod = 0; mod < 8; ++mod) {
        if (!is_allowed_gaudi_module(mod)) {
            std::fprintf(stderr, "ERROR: is_allowed_gaudi_module(%d) returned false by default!\n", mod);
            return 1;
        }
    }
    ::setenv("QWEN4_ALLOWED_MODULES", "0,2,3,5", 1);
    for (int forbidden : {1, 4, 6, 7}) {
        bool rejected = false;
        try {
            auto g = acquire_safe_gaudi_card(forbidden);
            (void)g;
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        if (!rejected) {
            std::fprintf(stderr, "ERROR: QWEN4_ALLOWED_MODULES did not reject module %d!\n", forbidden);
            return 1;
        }
    }
    for (int allowed : {0, 2, 3, 5}) {
        if (!is_allowed_gaudi_module(allowed)) {
            std::fprintf(stderr, "ERROR: QWEN4_ALLOWED_MODULES rejected allowed module %d!\n", allowed);
            return 1;
        }
    }
    ::unsetenv("QWEN4_ALLOWED_MODULES");
    std::printf("  [Card Guard check] Default 0..7 + QWEN4_ALLOWED_MODULES filtering + invalid rejection [OK]\n");
    std::printf("\n[PASS] All Qwen4-35B-A3B-FP8 SRAM layouts, geometry invariants, and guards verified!\n");
    return 0;
}
