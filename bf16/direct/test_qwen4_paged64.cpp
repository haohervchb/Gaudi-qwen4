// SPDX-License-Identifier: Apache-2.0
// Dynamic Paged KV Pool (PAGE_SIZE=256, max_slots=64, ANY slot up to 256K)
// + B=1..64 Batched Decode/Verify + Packed Multi-Request prefill_batch
// Parity, Fragmentation Stress & Card 4 Throughput Matrix Suite (module_id = 4 ONLY, NUMA 1).
#include "qwen4_model.hpp"
#include "qwen4_paths.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace qwen4_direct;

namespace {

inline float bf16_to_f32(uint16_t b) noexcept {
    uint32_t u = uint32_t(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

std::vector<int32_t> make_prompt(uint32_t seed_idx, uint32_t len) {
    static constexpr std::array<int32_t, 16> kSys = {
        248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13, 248046, 198, 248045, 846, 198
    };
    static constexpr std::array<int32_t, 6> kEnd = {
        248046, 198, 248045, 74455, 198, 248069
    };
    static constexpr std::array<std::array<int32_t, 12>, 8> kMotifs = {{
        {814, 20139, 3069, 220, 16, 10, 16, 28, 17, 13, 198, 220},
        {814, 20139, 3069, 220, 17, 10, 17, 28, 19, 13, 198, 220},
        {814, 20139, 3069, 220, 18, 10, 18, 28, 21, 13, 198, 220},
        {814, 20139, 3069, 220, 19, 10, 19, 28, 23, 13, 198, 220},
        {303, 799, 2716, 11316, 220, 20, 10, 17, 28, 22, 13, 198},
        {303, 799, 2716, 11316, 220, 21, 10, 18, 28, 24, 13, 198},
        {24342, 286, 4879, 369, 220, 17, 10, 18, 28, 20, 13, 198},
        {24342, 286, 4879, 369, 220, 18, 10, 19, 28, 22, 13, 198},
    }};
    const uint32_t m_idx = seed_idx & 7u;
    const auto& motif = kMotifs[m_idx];

    std::vector<int32_t> out;
    out.reserve(len);
    for (uint32_t i = 0; i < kSys.size() && out.size() < len; ++i) out.push_back(kSys[i]);

    const uint32_t tail_keep = std::min<uint32_t>(len, 22u);
    const uint32_t body_end  = (len > tail_keep) ? (len - tail_keep) : 0u;
    uint32_t line_no = 1u + seed_idx * 7u;
    while (out.size() < body_end) {
        for (uint32_t j = 0; j < motif.size() && out.size() < body_end; ++j) {
            int32_t tok = motif[j];
            if (j == 4u) tok = 15 + int32_t((line_no + seed_idx) % 10u);
            if (j == 6u) tok = 15 + int32_t((line_no * 3u + seed_idx) % 10u);
            out.push_back(tok);
        }
        ++line_no;
    }

    const int32_t a = 16 + int32_t((seed_idx / 2u) % 4u);
    const int32_t b = 16 + int32_t((seed_idx % 4u) + 1u);
    const int32_t c = 15 + ((a - 15) + (b - 15));
    const std::array<int32_t, 16> q_tail = {
        814, 20139, 3069, 220, a, 10, b, 28, c, 303, 799, 2716, 11316, 13, 220, a
    };
    for (uint32_t i = 0; i < q_tail.size() && out.size() + kEnd.size() < len; ++i) out.push_back(q_tail[i]);
    for (uint32_t i = 0; i < kEnd.size() && out.size() < len; ++i) out.push_back(kEnd[i]);
    while (out.size() < len) out.push_back(220);
    return out;
}

double median_ms(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

struct VecStats {
    double cos = 0.0;
    double max_abs = 0.0;
    size_t nans = 0;
};

VecStats compare_f32(const float* got, const float* ref, size_t n) {
    VecStats st{};
    double dot = 0.0, ng = 0.0, nr = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) { ++st.nans; continue; }
        const double g = got[i], r = ref[i], d = std::abs(g - r);
        if (d > st.max_abs) st.max_abs = d;
        dot += g * r; ng += g * g; nr += r * r;
    }
    st.cos = (ng > 0.0 && nr > 0.0) ? (dot / (std::sqrt(ng) * std::sqrt(nr))) : 0.0;
    return st;
}

uint32_t token_rank_in_logits(const float* logits, size_t n, int32_t tok) {
    if (tok < 0 || size_t(tok) >= n) return uint32_t(n);
    const float v = logits[tok];
    uint32_t rank = 1u;
    for (size_t i = 0; i < n; ++i) {
        if (logits[i] > v) ++rank;
    }
    return rank;
}

VecStats compare_bf16(const uint16_t* got, const uint16_t* ref, size_t n) {
    VecStats st{};
    double dot = 0.0, ng = 0.0, nr = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const float gf = bf16_to_f32(got[i]);
        const float rf = bf16_to_f32(ref[i]);
        if (!std::isfinite(gf) || !std::isfinite(rf)) { ++st.nans; continue; }
        const double g = gf, r = rf, d = std::abs(g - r);
        if (d > st.max_abs) st.max_abs = d;
        dot += g * r; ng += g * g; nr += r * r;
    }
    st.cos = (ng > 0.0 && nr > 0.0) ? (dot / (std::sqrt(ng) * std::sqrt(nr))) : 0.0;
    return st;
}

// Deterministically shuffle pool.free_pages so every subsequent ensure_slot_pages() hands out
// wildly non-contiguous physical pages across the entire pool!
void fragment_free_pages(Qwen4PagedKvPool& pool, uint32_t seed) {
    std::mt19937 rng(seed);
    std::shuffle(pool.free_pages.begin(), pool.free_pages.end(), rng);
}

}  // namespace

int main(int argc, char** argv) {
    int module_id = 4;
    bool skip_bench = false;
    bool bench_only = false;
    bool diag_mode  = false;
    uint32_t long_slot_len = 200000u;
    uint32_t num_pages = 3400u;
    std::string scal_cfg = qwen4_direct::bf16_path("runtime/scal-gaudi2-direct.json");

    for (int i = 1; i < argc; ++i) {
        const std::string a(argv[i]);
        if (a == "--module" && i + 1 < argc) module_id = std::atoi(argv[++i]);
        else if (a == "--skip-bench") skip_bench = true;
        else if (a == "--bench-only") bench_only = true;
        else if (a == "--diag") diag_mode = true;
        else if (a == "--long-len" && i + 1 < argc) long_slot_len = uint32_t(std::atoi(argv[++i]));
        else if (a == "--num-pages" && i + 1 < argc) num_pages = uint32_t(std::atoi(argv[++i]));
        else if (a == "--scal-cfg" && i + 1 < argc) scal_cfg = argv[++i];
    }

    assert_allowed_module_id(module_id);
    ModuleFileLock lk(module_id);

    ep4_direct::DeviceSession sess(scal_cfg, module_id, /*verbose=*/false);
    ep4_direct::DirectRuntime rt(sess.id());

    Qwen4ModelConfig cfg;
    cfg.module_id    = module_id;
    cfg.kv_cap       = 262144u;
    cfg.max_verify_r = 8u;
    cfg.verbose      = true;

    Qwen4Model model(rt, cfg);

    int failures = 0;
    auto check = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("  [FAIL] %s\n", msg);
            std::fflush(stdout);
            ++failures;
        }
    };

    if (diag_mode) {
        std::printf("\n=== LAYER-BY-LAYER DIAGNOSTIC ===\n");
        std::array<uint32_t, 3> dlens = {63u, 64u, 326u};
        std::array<Qwen4ParityCapture, 3> rcap;
        std::array<int32_t, 3> rtok{}, rd1{};
        std::array<std::vector<float>, 3> rd1_log;
        {
            auto ref_seq = model.alloc_seq_state(262144u, 8u);
            for (size_t di = 0; di < dlens.size(); ++di) {
                model.reset_seq(ref_seq);
                auto pr = make_prompt(700u + uint32_t(di), dlens[di]);
                rcap[di].capture_layer_outputs = true;
                rcap[di].capture_all_layers    = true;
                rcap[di].capture_logits = true;
                model.prefill(ref_seq, pr, rtok[di], &rcap[di]);
                Qwen4ParityCapture dc{};
                dc.capture_logits = true;
                model.decode_step(ref_seq, rtok[di], rd1[di], &dc);
                rd1_log[di] = std::move(dc.logits_f32);
            }
        }
        auto dpool = model.alloc_paged_kv_pool(64u, 512u, 4u);
        for (size_t di = 0; di < dlens.size(); ++di) {
            auto pr = make_prompt(700u + uint32_t(di), dlens[di]);
            Qwen4ParityCapture pcap{};
            pcap.capture_layer_outputs = true;
            pcap.capture_all_layers    = true;
            pcap.capture_logits = true;
            int32_t ptok = -1;
            model.prefill_slot(dpool, uint32_t(di), pr, ptok, &pcap);
            auto s0  = compare_bf16(pcap.after_l0_bf16.data(),  rcap[di].after_l0_bf16.data(),  pcap.after_l0_bf16.size());
            auto s1  = compare_bf16(pcap.after_l1_bf16.data(),  rcap[di].after_l1_bf16.data(),  pcap.after_l1_bf16.size());
            auto s3  = compare_bf16(pcap.after_l3_bf16.data(),  rcap[di].after_l3_bf16.data(),  pcap.after_l3_bf16.size());
            auto s39 = compare_bf16(pcap.after_l39_bf16.data(), rcap[di].after_l39_bf16.data(), pcap.after_l39_bf16.size());
            auto slg = compare_f32(pcap.logits_f32.data(),      rcap[di].logits_f32.data(),      Qwen4Dims::kVocab);
            std::printf("  [prefill_slot len=%3u vs ref] L0=%.6f L1=%.6f L3=%.6f L39=%.6f logits=%.6f(max=%.3f) tok=%d(ref=%d)\n",
                        dlens[di], s0.cos, s1.cos, s3.cos, s39.cos, slg.cos, slg.max_abs, ptok, rtok[di]);
            for (uint32_t l = 0; l < 40u; ++l) {
                auto sl_all = compare_bf16(pcap.all_layers_bf16[l].data(), rcap[di].all_layers_bf16[l].data(), pcap.all_layers_bf16[l].size());
                auto sl_last = compare_bf16(pcap.all_layers_bf16[l].data() + size_t(dlens[di] - 1u) * 8192u,
                                            rcap[di].all_layers_bf16[l].data() + size_t(dlens[di] - 1u) * 8192u, 8192u);
                if (sl_all.cos < 0.999 || sl_last.cos < 0.999 || l < 10u || (l % 4u) == 3u) {
                    std::printf("    L%02u(%s): all=%.6f(max=%.3f) last=%.6f(max=%.3f)\n",
                                l, ((l % 4u) == 3u) ? "FA " : "GDN", sl_all.cos, sl_all.max_abs, sl_last.cos, sl_last.max_abs);
                }
            }
            std::array<uint32_t, 1> sl1 = {uint32_t(di)};
            std::array<int32_t, 1> in1  = {rtok[di]};
            std::vector<int32_t> o1;
            model.decode_batch(dpool, sl1, in1, o1);
            auto dl1 = model.download_logits_f32(1u);
            auto ds1 = compare_f32(dl1.data(), rd1_log[di].data(), Qwen4Dims::kVocab);
            std::printf("  [decode_batch(B=1) len=%3u]   logits=%.6f(max=%.3f) tok=%d(ref=%d)\n",
                        dlens[di], ds1.cos, ds1.max_abs, o1[0], rd1[di]);
        }
        // Check B=8 (sub34) vs B=32 (ns3b!) vs B=64 (ns3b!) on identical 64-tok prompt!
        for (uint32_t B_test : {8u, 32u, 64u}) {
            for (uint32_t s = 0; s < B_test; ++s) model.reset_slot(dpool, s);
            auto pr64 = make_prompt(701u, 64u);
            for (uint32_t s = 0; s < B_test; ++s) {
                int32_t tmp = -1;
                model.prefill_slot(dpool, s, pr64, tmp);
            }
            std::vector<uint32_t> sls(B_test);
            std::iota(sls.begin(), sls.end(), 0u);
            std::vector<int32_t> ins(B_test, rtok[1]);
            std::vector<int32_t> outs;
            auto tm = model.decode_batch(dpool, sls, ins, outs);
            auto lg = model.download_logits_f32(B_test);
            auto st0 = compare_f32(lg.data(), rd1_log[1].data(), Qwen4Dims::kVocab);
            auto stL = compare_f32(lg.data() + size_t(B_test - 1u) * Qwen4Dims::kVocab, rd1_log[1].data(), Qwen4Dims::kVocab);
            std::printf("  [decode_batch B=%2u K=1 len=64] %.2f ms | slot0 cos=%.6f(tok=%d) slotLast cos=%.6f(tok=%d) ref=%d\n",
                        B_test, tm.total_ms, st0.cos, outs[0], stL.cos, outs[B_test - 1u], rd1[1]);
        }
        std::fflush(stdout);
        return 0;
    }

    // Capture C=1 ground-truth references (200K + 4 probe slots) BEFORE allocating the 22 GiB Paged64 pool!
    std::vector<int32_t> p_long;
    int32_t ref_long_tok = -1;
    std::vector<float> ref_long_logits;
    std::vector<int32_t> ref_long_dec4;
    std::vector<int32_t> ref_k8_cand(8), ref_k8_out, ref_k8_post4;
    std::vector<float>   ref_k8_logits;

    const std::array<uint32_t, 4> probes = {0u, 17u, 33u, 63u};
    const std::array<uint32_t, 4> probe_lens = {4096u, 64u, 3000u, 256u};
    std::array<std::vector<float>, 4> ref_d1_logits;
    std::array<int32_t, 4> ref_t0{}, ref_d1_tok{};
    std::array<std::vector<int32_t>, 4> ref_v2_cand, ref_v2_out;
    std::array<std::vector<float>, 4> ref_v2_logits;
    std::array<std::vector<uint16_t>, 4> ref_tap_v2;
    ep4_direct::DeviceMem tap_ref_dev(rt.device_id(), 128ull * 5ull * 2048ull * 2ull);
    ep4_direct::DeviceMem tap_got_dev(rt.device_id(), 128ull * 5ull * 2048ull * 2ull);

    if (!bench_only) {
        std::printf("\n--- Pre-Capture C=1 Ground-Truth References (@ %u + 4 Probes, Before 22 GiB Paged Pool) ---\n",
                    long_slot_len);
        std::fflush(stdout);
        p_long = make_prompt(17u, long_slot_len);
        auto ref_seq = model.alloc_seq_state(262144u, 8u);
        Qwen4ParityCapture cap{};
        cap.capture_logits = true;
        auto tm = model.prefill(ref_seq, p_long, ref_long_tok, &cap);
        ref_long_logits = std::move(cap.logits_f32);
        std::printf("  [Ref C=1 %u] prefill=%.1f ms (%.0f tok/s) next=%d\n",
                    long_slot_len, tm.total_ms, double(long_slot_len) * 1000.0 / tm.total_ms, ref_long_tok);
        std::fflush(stdout);
        int32_t cur = ref_long_tok;
        for (int d = 0; d < 4; ++d) {
            int32_t nxt = -1;
            model.decode_step(ref_seq, cur, nxt);
            ref_long_dec4.push_back(nxt);
            cur = nxt;
        }
        for (int k = 0; k < 8; ++k) ref_k8_cand[k] = (k == 0) ? cur : (16 + ((k * 3) % 9));
        model.verify_step(ref_seq, ref_k8_cand, ref_k8_out, /*save_rollback=*/true);
        ref_k8_logits = model.download_logits_f32(8u);
        model.commit_verify(ref_seq, /*accepted=*/5u);
        cur = ref_k8_out[4];
        for (int d = 0; d < 4; ++d) {
            int32_t nxt = -1;
            model.decode_step(ref_seq, cur, nxt);
            ref_k8_post4.push_back(nxt);
            cur = nxt;
        }

        // Capture 4 probe references for TEST 2C (reusing same ref_seq!)
        for (uint32_t pi = 0; pi < 4u; ++pi) {
            model.reset_seq(ref_seq);
            const uint32_t s = probes[pi];
            const auto pr = make_prompt(300u + s, probe_lens[pi]);
            int32_t t0 = -1;
            model.prefill(ref_seq, pr, t0);
            ref_t0[pi] = t0;
            Qwen4ParityCapture pcap{};
            pcap.capture_logits = true;
            model.decode_step(ref_seq, t0, ref_d1_tok[pi], &pcap);
            ref_d1_logits[pi] = std::move(pcap.logits_f32);
            ref_v2_cand[pi] = {ref_d1_tok[pi], 16 + int32_t(pi)};
            Qwen4DFlashHook hk{};
            hk.enabled         = true;
            hk.tap_dev_addr    = tap_ref_dev.addr();
            hk.row_major_10240 = true;
            model.set_dflash_hook(hk);
            model.verify_step(ref_seq, ref_v2_cand[pi], ref_v2_out[pi], /*save_rollback=*/true);
            model.set_dflash_hook(Qwen4DFlashHook{});
            ref_v2_logits[pi] = model.download_logits_f32(2u);
            ref_tap_v2[pi].resize(2ull * 10240ull);
            rt.download_sync(tap_ref_dev.addr(), ref_tap_v2[pi].data(), ref_tap_v2[pi].size() * 2ull);
        }
        std::printf("  [Ref C=1 4 Probes] captured (lens={4096,64,3000,256})\n");
        std::fflush(stdout);
    }

    // Allocate dynamic paged KV pool: max_slots=64, num_pages=3400 (870,400 tokens), max_verify_k=4
    auto pool = model.alloc_paged_kv_pool(/*max_slots=*/64u, num_pages, /*max_verify_k=*/4u);
    std::printf("\n=== Paged64 Pool Allocated: max_slots=%u num_pages=%u (%u toks) total=%.3f GiB ===\n",
                pool.max_slots, pool.num_pages, pool.total_kv_toks, double(pool.total_bytes) / double(1ull << 30));
    std::fflush(stdout);

    if (!bench_only) {
        // =====================================================================
        // TEST 1: Dynamic Page Allocator Accounting + OOM Rollback + Fragmentation
        // =====================================================================
        std::printf("\n--- TEST 1: Dynamic Page Allocator & OOM Atomic Rollback ---\n");
        check(pool.num_free_pages() == num_pages, "initial free pages == num_pages");
        fragment_free_pages(pool, 1337u);
        check(model.ensure_slot_pages(pool, 17u, 1000u), "ensure_slot_pages(slot 17, 1000) succeeds");
        check(pool.slots[17].pages.size() == 4u, "1000 tokens allocates 4 pages");
        check(pool.num_used_pages() == 4u, "used pages == 4");
        // Request more tokens than total pool pages -> must return false cleanly without leaking!
        const uint32_t free_before_oom = pool.num_free_pages();
        check(!model.ensure_slot_pages(pool, 18u, (num_pages + 10u) * 256u), "OOM ensure_slot_pages returns false");
        check(pool.num_free_pages() == free_before_oom, "OOM ensure_slot_pages leaks 0 pages");
        model.reset_slot(pool, 17u);
        check(pool.num_free_pages() == num_pages, "reset_slot recycles all pages cleanly");
        std::printf("  [PASS] Page allocator accounting + OOM rollback + recycling OK (free=%u/%u)\n",
                    pool.num_free_pages(), pool.num_pages);
        std::fflush(stdout);

        // =====================================================================
        // TEST 2: Fragmented-Page Parity vs C=1 Reference
        //   (A) Non-zero Slot 17 @ 200K tokens + B=1 K=8 dedicated k8 bank!
        //   (B) Mixed B=8 (slots {3,11,17,25,33,41,52,63}, 64..200K!) decode + verify(K=4) + DFlash2 Tap-A!
        //   (C) High-Batch B=16 (K=1,4), B=32 (K=1,3,4), B=64 (K=1,2) slot isolation & parity!
        // =====================================================================
        std::printf("\n--- TEST 2A: Non-Zero Slot 17 @ %u Tokens (Fragmented Pages!) + B=1 K=8 Bank ---\n",
                    long_slot_len);
        std::fflush(stdout);
        fragment_free_pages(pool, 4242u);

        int32_t got_long_tok = -1;
        {
            Qwen4ParityCapture cap{};
            cap.capture_logits = true;
            auto tm = model.prefill_slot(pool, 17u, p_long, got_long_tok, &cap);
            const auto st = compare_f32(cap.logits_f32.data(), ref_long_logits.data(), Qwen4Dims::kVocab);
            std::printf("  [Paged Slot 17 %u] prefill=%.1f ms (%.0f tok/s) pages=%zu | cos=%.6f max_abs=%.4f got=%d ref=%d\n",
                        long_slot_len, tm.total_ms, double(long_slot_len) * 1000.0 / tm.total_ms,
                        pool.slots[17].pages.size(), st.cos, st.max_abs, got_long_tok, ref_long_tok);
            std::fflush(stdout);
            check(st.nans == 0 && st.cos >= 0.9999 && got_long_tok == ref_long_tok, "Slot 17 200K prefill_slot parity");
        }

        // 4 decode_batch(B=1) + B=1 K=8 verify (dedicated k8 bank!) + commit(a=5) + 4 continuation decodes!
        {
            const std::array<uint32_t, 1> s17 = {17u};
            int32_t cur = got_long_tok;
            std::vector<int32_t> out;
            for (int d = 0; d < 4; ++d) {
                const std::array<int32_t, 1> inp = {cur};
                model.decode_batch(pool, s17, inp, out);
                if (out[0] != ref_long_dec4[d]) {
                    std::printf("    [d=%d] got=%d ref=%d\n", d, out[0], ref_long_dec4[d]);
                }
                check(out[0] == ref_long_dec4[d], "Slot 17 200K decode_batch(B=1) exact token match");
                cur = out[0];
            }
            std::vector<int32_t> vout;
            auto vtm = model.verify_batch(pool, s17, /*K=*/8u, ref_k8_cand, vout, /*save_rollback=*/true);
            auto vlogits = model.download_logits_f32(8u);
            const auto vst = compare_f32(vlogits.data(), ref_k8_logits.data(), 8ull * Qwen4Dims::kVocab);
            int acc_ok = 0, acc_nontie = 0, all_ok = 0;
            double sum_acc_cos = 0.0, min_acc_cos = 1.0, min_all_cos = 1.0;
            for (uint32_t k = 0; k < 8u; ++k) {
                const float* gl = vlogits.data() + size_t(k) * Qwen4Dims::kVocab;
                const float* rl = ref_k8_logits.data() + size_t(k) * Qwen4Dims::kVocab;
                const auto kst = compare_f32(gl, rl, Qwen4Dims::kVocab);
                if (kst.cos < min_all_cos) min_all_cos = kst.cos;
                const bool is_acc = (k < 5u);
                if (is_acc) {
                    sum_acc_cos += kst.cos;
                    if (kst.cos < min_acc_cos) min_acc_cos = kst.cos;
                }
                if (vout[k] == ref_k8_out[k]) {
                    ++all_ok;
                    if (is_acc) ++acc_ok;
                } else {
                    const float margin = std::abs(rl[ref_k8_out[k]] - rl[vout[k]]);
                    if (is_acc && (margin > 0.55f || kst.cos < 0.950)) ++acc_nontie;
                    std::printf("    [k8 k=%u %s mm] cos=%.6f max_abs=%.4f got=%d ref=%d ref_margin=%.4f\n",
                                k, is_acc ? "ACC" : "rej", kst.cos, kst.max_abs, vout[k], ref_k8_out[k], margin);
                }
            }
            const double avg_acc_cos = sum_acc_cos / 5.0;
            std::printf("  [Paged Slot 17 B=1 K=8 k8-bank] %.2f ms | avg_acc_cos=%.6f min_acc_cos=%.6f min_all_cos=%.6f | acc=%d/5(nontie=%d) all=%d/8\n",
                        vtm.total_ms, avg_acc_cos, min_acc_cos, min_all_cos, acc_ok, acc_nontie, all_ok);
            std::fflush(stdout);
            check(vst.nans == 0 && acc_nontie == 0 && avg_acc_cos >= 0.970 && min_acc_cos >= 0.930 && min_all_cos >= 0.900,
                  "Slot 17 B=1 K=8 verify parity");

            const std::array<uint32_t, 1> acc5 = {5u};
            model.commit_verify_batch(pool, s17, acc5);
            check(pool.slots[17].seq_len == long_slot_len + 9u, "Slot 17 seq_len after commit(5)");
            cur = vout[4];
            int post_ok = 0;
            for (int d = 0; d < 4; ++d) {
                const std::array<int32_t, 1> inp = {cur};
                model.decode_batch(pool, s17, inp, out);
                if (out[0] == ref_k8_post4[d]) ++post_ok;
                cur = out[0];
            }
            std::printf("  [Paged Slot 17 post-k8-commit decode] %d/4 exact matches\n", post_ok);
            check(post_ok == 4, "Slot 17 post-k8-commit continuation decode parity");
        }
        model.reset_slot(pool, 17u);

        // =====================================================================
        // TEST 2B: Packed prefill_batch (8x326, 6x326, and edge-case tiny lengths!)
        // =====================================================================
        std::printf("\n--- TEST 2B: Packed prefill_batch Parity vs Sequential prefill_slot ---\n");
        std::fflush(stdout);
        fragment_free_pages(pool, 9001u);
        {
            const std::array<uint32_t, 8> slots8 = {2u, 9u, 15u, 22u, 31u, 44u, 55u, 62u};
            std::vector<Qwen4PrefillBatchItem> items8(8);
            std::vector<int32_t> seq_pf_toks(8, -1);
            std::vector<std::vector<float>> seq_pf_logits(8);
            std::array<std::vector<int32_t>, 4> seq_dec4;

            // Sequential reference via prefill_slot + decode_batch
            for (uint32_t i = 0; i < 8u; ++i) {
                items8[i].slot_id    = slots8[i];
                items8[i].prompt_ids = make_prompt(100u + i, 326u);
                Qwen4ParityCapture cap{};
                cap.capture_logits = true;
                model.prefill_slot(pool, slots8[i], items8[i].prompt_ids, seq_pf_toks[i], &cap);
                seq_pf_logits[i] = std::move(cap.logits_f32);
            }
            {
                std::vector<int32_t> cur = seq_pf_toks;
                for (int d = 0; d < 4; ++d) {
                    model.decode_batch(pool, slots8, cur, seq_dec4[d]);
                    cur = seq_dec4[d];
                }
            }

            // Reset & re-fragment, then run packed prefill_batch!
            for (uint32_t s : slots8) model.reset_slot(pool, s);
            fragment_free_pages(pool, 7777u);

            std::vector<int32_t> pb_toks;
            auto tm_pb = model.prefill_batch(pool, items8, pb_toks);
            auto pb_logits = model.download_logits_f32(8u);

            double min_cos = 1.0, sum_cos = 0.0;
            size_t pb_nans = 0;
            int tok_matches = 0, bad_rank_mm = 0;
            for (uint32_t i = 0; i < 8u; ++i) {
                const float* gl = pb_logits.data() + size_t(i) * Qwen4Dims::kVocab;
                const float* rl = seq_pf_logits[i].data();
                const auto st = compare_f32(gl, rl, Qwen4Dims::kVocab);
                pb_nans += st.nans;
                sum_cos += st.cos;
                if (st.cos < min_cos) min_cos = st.cos;
                if (pb_toks[i] == seq_pf_toks[i]) {
                    ++tok_matches;
                } else {
                    const float margin = std::abs(rl[seq_pf_toks[i]] - rl[pb_toks[i]]);
                    const uint32_t rk = token_rank_in_logits(rl, Qwen4Dims::kVocab, pb_toks[i]);
                    if (rk > 5u) ++bad_rank_mm;
                    std::printf("    [8x326 i=%u slot=%u mm] cos=%.6f max_abs=%.4f got=%d ref=%d ref_margin=%.4f ref_rank=#%u\n",
                                i, slots8[i], st.cos, st.max_abs, pb_toks[i], seq_pf_toks[i], margin, rk);
                }
            }
            const double avg_cos = sum_cos / 8.0;
            int dec_matches = 0;
            {
                std::vector<int32_t> cur = seq_pf_toks;
                std::vector<int32_t> out;
                for (int d = 0; d < 4; ++d) {
                    model.decode_batch(pool, slots8, cur, out);
                    for (uint32_t i = 0; i < 8u; ++i) if (out[i] == seq_dec4[d][i]) ++dec_matches;
                    cur = seq_dec4[d];
                }
            }
            std::printf("  [prefill_batch 8x326=2608] %.2f ms (%.0f tok/s) | avg_cos=%.6f min_cos=%.6f pf_tok=%d/8(bad_rk=%d) post_dec4=%d/32\n",
                        tm_pb.total_ms, 2608.0 * 1000.0 / tm_pb.total_ms, avg_cos, min_cos, tok_matches, bad_rank_mm, dec_matches);
            std::fflush(stdout);
            check(pb_nans == 0 && bad_rank_mm == 0 && avg_cos >= 0.960 && min_cos >= 0.940 && tok_matches >= 7 && dec_matches >= 30,
                  "prefill_batch(8x326) parity");
            for (uint32_t s : slots8) model.reset_slot(pool, s);
        }

        // Edge-case mixed lengths (1, 2, 17, 63, 64, 512, 700) in ONE prefill_batch!
        {
            const std::array<uint32_t, 7> eslots = {1u, 5u, 12u, 20u, 28u, 36u, 48u};
            const std::array<uint32_t, 7> elens  = {1u, 2u, 17u, 63u, 64u, 512u, 700u};
            std::vector<Qwen4PrefillBatchItem> eitems(7);
            std::vector<int32_t> ref_toks(7), ref_d1(7);
            std::vector<std::vector<float>> ref_l(7);
            for (uint32_t i = 0; i < 7u; ++i) {
                eitems[i].slot_id    = eslots[i];
                eitems[i].prompt_ids = make_prompt(200u + i, elens[i]);
                Qwen4ParityCapture cap{};
                cap.capture_logits = true;
                model.prefill_slot(pool, eslots[i], eitems[i].prompt_ids, ref_toks[i], &cap);
                ref_l[i] = std::move(cap.logits_f32);
            }
            model.decode_batch(pool, eslots, ref_toks, ref_d1);
            for (uint32_t s : eslots) model.reset_slot(pool, s);
            fragment_free_pages(pool, 5555u);

            std::vector<int32_t> pb_toks, pb_d1;
            auto tm = model.prefill_batch(pool, eitems, pb_toks);
            auto pb_l = model.download_logits_f32(7u);
            double min_cos = 1.0, sum_cos = 0.0;
            size_t em_nans = 0;
            int ok_pf = 0, ok_d1 = 0, bad_rank_mm = 0;
            for (uint32_t i = 0; i < 7u; ++i) {
                const float* gl = pb_l.data() + size_t(i) * Qwen4Dims::kVocab;
                const float* rl = ref_l[i].data();
                const auto st = compare_f32(gl, rl, Qwen4Dims::kVocab);
                em_nans += st.nans;
                sum_cos += st.cos;
                if (st.cos < min_cos) min_cos = st.cos;
                if (pb_toks[i] == ref_toks[i]) {
                    ++ok_pf;
                    std::printf("    [mixed i=%u slot=%u len=%u] cos=%.6f max_abs=%.4f got=%d ref=%d\n",
                                i, eslots[i], elens[i], st.cos, st.max_abs, pb_toks[i], ref_toks[i]);
                } else {
                    const float margin = std::abs(rl[ref_toks[i]] - rl[pb_toks[i]]);
                    const uint32_t rk = token_rank_in_logits(rl, Qwen4Dims::kVocab, pb_toks[i]);
                    if (rk > 5u) ++bad_rank_mm;
                    std::printf("    [mixed i=%u slot=%u len=%u] cos=%.6f max_abs=%.4f got=%d ref=%d ref_margin=%.4f ref_rank=#%u\n",
                                i, eslots[i], elens[i], st.cos, st.max_abs, pb_toks[i], ref_toks[i], margin, rk);
                }
                if (i < 3u) check(st.nans == 0 && st.cos >= 0.9999, "prefill_batch(mixed tiny <=17) bit-exact");
            }
            const double avg_cos = sum_cos / 7.0;
            model.decode_batch(pool, eslots, ref_toks, pb_d1);
            for (uint32_t i = 0; i < 7u; ++i) if (pb_d1[i] == ref_d1[i]) ++ok_d1;
            std::printf("  [prefill_batch mixed {1,2,17,63,64,512,700}] %.2f ms | avg_cos=%.6f min_cos=%.6f pf=%d/7(bad_rk=%d) d1=%d/7\n",
                        tm.total_ms, avg_cos, min_cos, ok_pf, bad_rank_mm, ok_d1);
            std::fflush(stdout);
            check(em_nans == 0 && bad_rank_mm == 0 && avg_cos >= 0.975 && min_cos >= 0.940 && ok_pf >= 6 && ok_d1 >= 6,
                  "prefill_batch(mixed 1..700) parity");
            for (uint32_t s : eslots) model.reset_slot(pool, s);
        }

        // Packed prefill_batch(2x128) DFlash2 Tap-A row_major_10240 parity vs 2x prefill_slot(128)!
        {
            const std::array<uint32_t, 2> tslots = {7u, 23u};
            std::vector<Qwen4PrefillBatchItem> titems(2);
            titems[0] = {tslots[0], make_prompt(410u, 128u)};
            titems[1] = {tslots[1], make_prompt(411u, 128u)};

            ep4_direct::DeviceMem pb_tap_ref(rt.device_id(), 256ull * 10240ull * 2ull);
            ep4_direct::DeviceMem pb_tap_got(rt.device_id(), 256ull * 10240ull * 2ull);
            std::vector<uint16_t> h_ref(256ull * 10240ull), h_got(256ull * 10240ull);

            for (uint32_t i = 0; i < 2u; ++i) {
                Qwen4DFlashHook hk{};
                hk.enabled         = true;
                hk.tap_dev_addr    = pb_tap_ref.addr() + uint64_t(i) * 128ull * 10240ull * 2ull;
                hk.row_major_10240 = true;
                model.set_dflash_hook(hk);
                int32_t nt = -1;
                model.prefill_slot(pool, tslots[i], titems[i].prompt_ids, nt);
                model.set_dflash_hook(Qwen4DFlashHook{});
            }
            rt.download_sync(pb_tap_ref.addr(), h_ref.data(), h_ref.size() * 2ull);
            for (uint32_t s : tslots) model.reset_slot(pool, s);
            fragment_free_pages(pool, 6161u);

            {
                Qwen4DFlashHook hk{};
                hk.enabled         = true;
                hk.tap_dev_addr    = pb_tap_got.addr();
                hk.row_major_10240 = true;
                model.set_dflash_hook(hk);
                std::vector<int32_t> pb_toks;
                model.prefill_batch(pool, titems, pb_toks);
                model.set_dflash_hook(Qwen4DFlashHook{});
            }
            rt.download_sync(pb_tap_got.addr(), h_got.data(), h_got.size() * 2ull);
            const auto st_all = compare_bf16(h_got.data(), h_ref.data(), 256ull * 10240ull);
            const auto st0    = compare_bf16(h_got.data(), h_ref.data(), 128ull * 10240ull);
            const auto st1    = compare_bf16(h_got.data() + 128ull * 10240ull, h_ref.data() + 128ull * 10240ull, 128ull * 10240ull);
            std::printf("  [prefill_batch 2x128 Tap-A row_major_10240] all256_cos=%.6f (s0=%.6f max=%.4f, s1=%.6f max=%.4f) nans=%zu\n",
                        st_all.cos, st0.cos, st0.max_abs, st1.cos, st1.max_abs, st_all.nans);
            std::fflush(stdout);
            check(st_all.nans == 0 && st0.cos >= 0.9999 && st_all.cos >= 0.999,
                  "prefill_batch(2x128) DFlash2 Tap-A row_major_10240 parity");
            for (uint32_t s : tslots) model.reset_slot(pool, s);
        }

        // =====================================================================
        // TEST 2C: High-Batch Parity (B=8 mixed sparse+dense, B=16 K=4, B=32 K=3/4, B=64 K=1/2)
        //          + DFlash2 Tap-A row_major_10240 check!
        // =====================================================================
        std::printf("\n--- TEST 2C: High-Batch B=8/16/32/64 Parity (3-Bucket Zero-Scatter MoE + Paged QSA + Tap-A) ---\n");
        std::fflush(stdout);
        fragment_free_pages(pool, 2026u);
        {
            // Capture exact paged B=1 baselines on the 4 probe slots (isolates B=64 batching & 3-bucket MoE from
            // C=1 <512 F32 FlashGQA vs BF16 QSA-V2 prefill differences!)
            std::array<std::vector<float>, 4> b1_d1_logits, b1_v2_logits;
            std::array<int32_t, 4> b1_d1_tok{};
            std::array<std::vector<int32_t>, 4> b1_v2_out;
            std::array<std::vector<uint16_t>, 4> b1_tap_v2;
            for (uint32_t pi = 0; pi < 4u; ++pi) {
                const uint32_t s = probes[pi];
                int32_t t0 = -1;
                model.prefill_slot(pool, s, make_prompt(300u + s, probe_lens[pi]), t0);
                const std::array<uint32_t, 1> sl1 = {s};
                const std::array<int32_t, 1> in1 = {t0};
                std::vector<int32_t> o1;
                model.decode_batch(pool, sl1, in1, o1);
                b1_d1_tok[pi] = o1[0];
                b1_d1_logits[pi] = model.download_logits_f32(1u);
                Qwen4DFlashHook hk{};
                hk.enabled = true; hk.tap_dev_addr = tap_got_dev.addr(); hk.row_major_10240 = true;
                model.set_dflash_hook(hk);
                model.verify_batch(pool, sl1, 2u, ref_v2_cand[pi], b1_v2_out[pi], /*save_rollback=*/true);
                model.set_dflash_hook(Qwen4DFlashHook{});
                b1_v2_logits[pi] = model.download_logits_f32(2u);
                b1_tap_v2[pi].resize(2ull * 10240ull);
                rt.download_sync(tap_got_dev.addr(), b1_tap_v2[pi].data(), b1_tap_v2[pi].size() * 2ull);
                model.reset_slot(pool, s);
            }
            fragment_free_pages(pool, 2026u);

            // Prefill 64 slots: slots 0..63 with mixed lengths (incl. sparse > 2048 on slots 0, 17, 33, 49!)
            std::vector<uint32_t> all64(64);
            std::iota(all64.begin(), all64.end(), 0u);
            std::vector<int32_t> init_toks(64, -1);

            // Populate all 64 paged slots: 4 probe slots via prefill_slot, remaining 60 slots (64 toks each) via prefill_batch!
            std::vector<Qwen4PrefillBatchItem> batch60;
            for (uint32_t s = 0; s < 64u; ++s) {
                int p_idx = -1;
                for (int pi = 0; pi < 4; ++pi) if (probes[pi] == s) p_idx = pi;
                if (p_idx >= 0) {
                    model.prefill_slot(pool, s, make_prompt(300u + s, probe_lens[p_idx]), init_toks[s]);
                    std::printf("    [2C probe=%u len=%u prefill_slot] got_t0=%d ref_t0=%d\n",
                                s, probe_lens[p_idx], init_toks[s], ref_t0[p_idx]);
                } else {
                    batch60.push_back({s, make_prompt(300u + s, 64u)});
                }
            }
            {
                std::vector<int32_t> b60_toks;
                model.prefill_batch(pool, batch60, b60_toks);
                for (size_t i = 0; i < batch60.size(); ++i) init_toks[batch60[i].slot_id] = b60_toks[i];
            }

            // B = 64, K = 1 decode_batch (exercises R_pad = 64 3-bucket Zero-Scatter + mixed paged QSA & dense!)
            std::vector<int32_t> d1_out;
            auto tm64_1 = model.decode_batch(pool, all64, init_toks, d1_out);
            auto d1_logits = model.download_logits_f32(64u);
            double min_c64 = 1.0, sum_c64 = 0.0;
            size_t d64_nans = 0;
            int ok_p64 = 0;
            for (uint32_t pi = 0; pi < 4u; ++pi) {
                const uint32_t s = probes[pi];
                const auto st_b1 = compare_f32(d1_logits.data() + size_t(s) * Qwen4Dims::kVocab,
                                               b1_d1_logits[pi].data(), Qwen4Dims::kVocab);
                const auto st_c1 = compare_f32(d1_logits.data() + size_t(s) * Qwen4Dims::kVocab,
                                               ref_d1_logits[pi].data(), Qwen4Dims::kVocab);
                d64_nans += st_b1.nans;
                sum_c64 += st_b1.cos;
                if (st_b1.cos < min_c64) min_c64 = st_b1.cos;
                if (d1_out[s] == b1_d1_tok[pi]) ++ok_p64;
                std::printf("    [B=64 K=1 probe=%u len=%u] vs_B1 cos=%.6f max=%.4f | vs_C1 cos=%.6f | got=%d b1=%d c1=%d\n",
                            s, probe_lens[pi], st_b1.cos, st_b1.max_abs, st_c1.cos, d1_out[s], b1_d1_tok[pi], ref_d1_tok[pi]);
                if (pi == 0u) check(st_b1.nans == 0 && st_b1.cos >= 0.999, "B=64 K=1 sparse probe=0 cos >= 0.999 vs B=1");
            }
            const double avg_c64 = sum_c64 / 4.0;
            std::printf("  [B=64 K=1 Mixed Sparse+Dense] %.2f ms (%.0f tok/s) | avg_cos=%.6f min_cos=%.6f tok=%d/4\n",
                        tm64_1.total_ms, 64.0 * 1000.0 / tm64_1.total_ms, avg_c64, min_c64, ok_p64);
            std::fflush(stdout);
            check(d64_nans == 0 && avg_c64 >= 0.980 && min_c64 >= 0.940 && ok_p64 == 4,
                  "B=64 K=1 probe parity vs B=1");

            // B = 64, K = 2 verify_batch (R_valid = 128!) with DFlash2 Tap-A + partial rollback commit!
            std::vector<int32_t> cand128(128);
            for (uint32_t s = 0; s < 64u; ++s) {
                cand128[2u * s + 0u] = d1_out[s];
                cand128[2u * s + 1u] = 16 + int32_t(s % 9u);
            }
            for (uint32_t pi = 0; pi < 4u; ++pi) {
                cand128[2u * probes[pi] + 0u] = ref_v2_cand[pi][0];
                cand128[2u * probes[pi] + 1u] = ref_v2_cand[pi][1];
            }
            std::vector<int32_t> v128_out;
            {
                Qwen4DFlashHook hk{};
                hk.enabled         = true;
                hk.tap_dev_addr    = tap_got_dev.addr();
                hk.row_major_10240 = true;
                model.set_dflash_hook(hk);
                auto tm64_2 = model.verify_batch(pool, all64, /*K=*/2u, cand128, v128_out, /*save_rollback=*/true);
                model.set_dflash_hook(Qwen4DFlashHook{});

                auto v128_logits = model.download_logits_f32(128u);
                std::vector<uint16_t> got_tap(128ull * 10240ull);
                rt.download_sync(tap_got_dev.addr(), got_tap.data(), got_tap.size() * 2ull);

                double min_vc = 1.0, sum_vc = 0.0, min_tc = 1.0, sum_tc = 0.0;
                size_t v64_nans = 0, tap_nans = 0;
                int ok_v0 = 0, ok_v1 = 0, bad_rk = 0;
                for (uint32_t pi = 0; pi < 4u; ++pi) {
                    const uint32_t s = probes[pi];
                    const float* gl0 = v128_logits.data() + size_t(2u * s) * Qwen4Dims::kVocab;
                    const float* rl0 = b1_v2_logits[pi].data();
                    const float* rl1 = rl0 + Qwen4Dims::kVocab;
                    const auto st = compare_f32(gl0, rl0, 2ull * Qwen4Dims::kVocab);
                    const auto ts = compare_bf16(got_tap.data() + size_t(2u * s) * 10240ull,
                                                 b1_tap_v2[pi].data(), 2ull * 10240ull);
                    const auto st_c1 = compare_f32(gl0, ref_v2_logits[pi].data(), 2ull * Qwen4Dims::kVocab);
                    v64_nans += st.nans;
                    tap_nans += ts.nans;
                    sum_vc += st.cos;
                    sum_tc += ts.cos;
                    if (st.cos < min_vc) min_vc = st.cos;
                    if (ts.cos < min_tc) min_tc = ts.cos;
                    const bool m0 = (v128_out[2u * s] == b1_v2_out[pi][0]);
                    const bool m1 = (v128_out[2u * s + 1u] == b1_v2_out[pi][1]);
                    if (m0) ++ok_v0;
                    if (m1) ++ok_v1;
                    const uint32_t rk0 = m0 ? 1u : token_rank_in_logits(rl0, Qwen4Dims::kVocab, v128_out[2u * s]);
                    const uint32_t rk1 = m1 ? 1u : token_rank_in_logits(rl1, Qwen4Dims::kVocab, v128_out[2u * s + 1u]);
                    if (rk0 > 5u) ++bad_rk;
                    if (rk1 > 5u) ++bad_rk;
                    std::printf("    [B=64 K=2 probe=%u len=%u] vs_B1 v_cos=%.6f tap_cos=%.6f | vs_C1=%.6f | got=(%d,%d) b1=(%d,%d) rk=(#%u,#%u)\n",
                                s, probe_lens[pi], st.cos, ts.cos, st_c1.cos, v128_out[2u * s], v128_out[2u * s + 1u],
                                b1_v2_out[pi][0], b1_v2_out[pi][1], rk0, rk1);
                    if (pi == 0u) {
                        check(st.nans == 0 && st.cos >= 0.995, "B=64 K=2 sparse probe=0 verify cos >= 0.995");
                        check(ts.nans == 0 && ts.cos >= 0.999, "B=64 K=2 sparse probe=0 Tap-A cos >= 0.999");
                    }
                }
                const double avg_vc = sum_vc / 4.0;
                const double avg_tc = sum_tc / 4.0;
                std::printf("  [B=64 K=2 R=128 Mixed + Tap-A] %.2f ms (%.0f tok/s) | avg_v=%.6f min_v=%.6f | avg_tap=%.6f min_tap=%.6f | k0=%d/4 k1=%d/4(bad_rk=%d)\n",
                            tm64_2.total_ms, 128.0 * 1000.0 / tm64_2.total_ms, avg_vc, min_vc, avg_tc, min_tc, ok_v0, ok_v1, bad_rk);
                std::fflush(stdout);
                check(v64_nans == 0 && tap_nans == 0 && bad_rk == 0 &&
                      avg_vc >= 0.970 && min_vc >= 0.940 && avg_tc >= 0.970 && min_tc >= 0.935 && ok_v0 >= 3,
                      "B=64 K=2 verify & Tap-A parity vs B=1");
            }

            // Commit mixed accepts {0, 1, 2} across all 64 slots!
            std::vector<uint32_t> acc64(64);
            for (uint32_t s = 0; s < 64u; ++s) acc64[s] = (s % 3u);
            model.commit_verify_batch(pool, all64, acc64);

            // Also smoke-verify B=32 K=3 (R=96) and B=32 K=4 (R=128) & B=16 K=4 (R=64) cleanly!
            std::vector<uint32_t> s32(32);
            for (uint32_t i = 0; i < 32u; ++i) s32[i] = i * 2u;  // includes sparse slot 0!
            {
                std::vector<int32_t> c96(96, 220), o96;
                auto tm = model.verify_batch(pool, s32, /*K=*/3u, c96, o96, /*save_rollback=*/true);
                std::vector<uint32_t> a32(32, 2u);
                model.commit_verify_batch(pool, s32, a32);
                std::printf("  [B=32 K=3 R=96 Mixed] %.2f ms -> OK\n", tm.total_ms);
            }
            {
                std::vector<int32_t> c128(128, 220), o128;
                auto tm = model.verify_batch(pool, s32, /*K=*/4u, c128, o128, /*save_rollback=*/true);
                std::vector<uint32_t> a32(32);
                for (uint32_t i = 0; i < 32u; ++i) a32[i] = (i % 5u);  // {0,1,2,3,4}
                model.commit_verify_batch(pool, s32, a32);
                std::printf("  [B=32 K=4 R=128 Mixed] %.2f ms -> OK\n", tm.total_ms);
            }
            std::vector<uint32_t> s16(16);
            for (uint32_t i = 0; i < 16u; ++i) s16[i] = i * 4u;
            {
                std::vector<int32_t> c64(64, 220), o64;
                auto tm = model.verify_batch(pool, s16, /*K=*/4u, c64, o64, /*save_rollback=*/true);
                std::vector<uint32_t> a16(16, 3u);
                model.commit_verify_batch(pool, s16, a16);
                std::printf("  [B=16 K=4 R=64 Mixed] %.2f ms -> OK\n", tm.total_ms);
            }
            const std::array<uint32_t, 8> s8 = {0u, 11u, 17u, 25u, 33u, 41u, 52u, 63u};
            {
                std::vector<int32_t> c32(32, 220), o32;
                auto tm = model.verify_batch(pool, s8, /*K=*/4u, c32, o32, /*save_rollback=*/true);
                const std::array<uint32_t, 8> a8 = {0u, 1u, 2u, 3u, 4u, 2u, 1u, 4u};
                model.commit_verify_batch(pool, s8, a8);
                std::printf("  [B=8  K=4 R=32 Mixed] %.2f ms -> OK\n", tm.total_ms);
            }

            // Reset ALL 64 slots & verify 0 leaked pages!
            for (uint32_t s = 0; s < 64u; ++s) model.reset_slot(pool, s);
            check(pool.num_free_pages() == num_pages, "ALL 64 slots reset -> 0 leaked pages");
            std::printf("  [PASS] 0 leaked pages after full 64-slot lifecycle (free=%u/%u)\n",
                        pool.num_free_pages(), pool.num_pages);
            std::fflush(stdout);
        }
    }

    // =========================================================================
    // TEST 3: Empirical Card 4 Throughput & Latency Matrix
    // =========================================================================
    if (!skip_bench) {
        std::printf("\n=====================================================================================\n");
        std::printf("  CARD 4 EMPIRICAL PAGED64 THROUGHPUT & LATENCY MATRIX (PAGE_SIZE=256, max_slots=64)\n");
        std::printf("=====================================================================================\n");
        std::fflush(stdout);

        // 3A: prefill_batch(6 x 326 = 1956) vs 6 x prefill_slot(326)
        {
            const std::array<uint32_t, 6> s6 = {0u, 1u, 2u, 3u, 4u, 5u};
            std::vector<Qwen4PrefillBatchItem> items6(6);
            for (uint32_t i = 0; i < 6u; ++i) {
                items6[i].slot_id = s6[i];
                items6[i].prompt_ids = make_prompt(500u + i, 326u);
            }
            // Warmup both
            std::vector<int32_t> dummy_out;
            for (uint32_t i = 0; i < 6u; ++i) {
                int32_t nt = -1;
                model.prefill_slot(pool, s6[i], items6[i].prompt_ids, nt);
            }
            for (uint32_t s : s6) model.reset_slot(pool, s);
            model.prefill_batch(pool, items6, dummy_out);
            for (uint32_t s : s6) model.reset_slot(pool, s);

            std::vector<double> t_serial, t_packed;
            for (int it = 0; it < 3; ++it) {
                const auto t0 = std::chrono::steady_clock::now();
                for (uint32_t i = 0; i < 6u; ++i) {
                    int32_t nt = -1;
                    model.prefill_slot(pool, s6[i], items6[i].prompt_ids, nt);
                }
                t_serial.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
                for (uint32_t s : s6) model.reset_slot(pool, s);
            }
            for (int it = 0; it < 3; ++it) {
                const auto t0 = std::chrono::steady_clock::now();
                model.prefill_batch(pool, items6, dummy_out);
                t_packed.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
                for (uint32_t s : s6) model.reset_slot(pool, s);
            }
            const double ms_ser = median_ms(t_serial);
            const double ms_pak = median_ms(t_packed);
            std::printf("  [Prefill 6x326 = 1,956 toks]\n");
            std::printf("    6 x prefill_slot(326) : %7.2f ms (%.1f ms/req, %7.0f tok/s)\n",
                        ms_ser, ms_ser / 6.0, 1956.0 * 1000.0 / ms_ser);
            std::printf("    prefill_batch(6x326)  : %7.2f ms (%.1f ms/req, %7.0f tok/s) -> %.2fx SPEEDUP!\n\n",
                        ms_pak, ms_pak / 6.0, 1956.0 * 1000.0 / ms_pak, ms_ser / ms_pak);
            std::fflush(stdout);
        }

        // 3B: Decode & Speculative Verify Matrix (Short 64 & Mixed Long [64..32K])
        struct BenchCfg { uint32_t B; uint32_t K; };
        const std::vector<BenchCfg> cfgs = {
            {1u, 1u}, {1u, 8u},
            {8u, 1u}, {8u, 4u},
            {16u, 1u}, {16u, 2u}, {16u, 4u},
            {32u, 1u}, {32u, 2u}, {32u, 3u}, {32u, 4u},
            {64u, 1u}, {64u, 2u},
        };

        auto run_matrix = [&](const char* regime_name, bool mixed_long) {
            std::printf("  --- Regime: %s ---\n", regime_name);
            std::printf("  %-8s %4s %8s %9s %9s %10s\n", "Shape", "R", "Med(ms)", "ms/tok", "Agg tok/s", "Per-slot");
            std::fflush(stdout);

            for (uint32_t s = 0; s < 64u; ++s) model.reset_slot(pool, s);
            fragment_free_pages(pool, mixed_long ? 8888u : 1111u);

            // Populate all 64 slots cleanly
            if (!mixed_long) {
                std::vector<Qwen4PrefillBatchItem> batch;
                for (uint32_t s = 0; s < 64u; ++s) {
                    batch.push_back({s, make_prompt(600u + s, 64u)});
                }
                std::vector<int32_t> tmp;
                model.prefill_batch(pool, batch, tmp);
            } else {
                // Realistic heterogeneous pool: slot 0 = 32K, slots 1..7 = 8K, slots 8..15 = 4K, slots 16..63 = 1K (~168K total!)
                for (uint32_t s = 0; s < 16u; ++s) {
                    const uint32_t len = (s == 0u) ? 32768u : ((s < 8u) ? 8192u : 4096u);
                    int32_t nt = -1;
                    model.prefill_slot(pool, s, make_prompt(700u + s, len), nt);
                }
                for (uint32_t base = 16u; base < 64u; base += 4u) {
                    std::vector<Qwen4PrefillBatchItem> sub;
                    for (uint32_t j = 0; j < 4u; ++j) sub.push_back({base + j, make_prompt(700u + base + j, 1024u)});
                    std::vector<int32_t> tmp;
                    model.prefill_batch(pool, sub, tmp);
                }
            }

            for (const auto& bc : cfgs) {
                std::vector<uint32_t> sls(bc.B);
                std::iota(sls.begin(), sls.end(), 0u);
                std::vector<int32_t> toks(size_t(bc.B) * bc.K, 220);
                std::vector<int32_t> out;
                const bool do_rb = (bc.K > 1u);
                std::vector<uint32_t> acc(bc.B, 1u);

                // Warmup (2 iterations)
                for (int w = 0; w < 2; ++w) {
                    if (bc.K == 1u) {
                        model.decode_batch(pool, sls, toks, out);
                    } else {
                        model.verify_batch(pool, sls, bc.K, toks, out, do_rb);
                        if (do_rb) model.commit_verify_batch(pool, sls, acc);
                    }
                }
                // Timed (5 iterations)
                std::vector<double> times;
                for (int it = 0; it < 5; ++it) {
                    const auto t0 = std::chrono::steady_clock::now();
                    if (bc.K == 1u) {
                        model.decode_batch(pool, sls, toks, out);
                    } else {
                        model.verify_batch(pool, sls, bc.K, toks, out, do_rb);
                        if (do_rb) model.commit_verify_batch(pool, sls, acc);
                    }
                    times.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
                }
                const double med = median_ms(times);
                const uint32_t R = bc.B * bc.K;
                const double agg_tps = double(R) * 1000.0 / med;
                const double per_slot_tps = double(bc.K) * 1000.0 / med;
                char label[32];
                std::snprintf(label, sizeof(label), "B=%-2u K=%u", bc.B, bc.K);
                std::printf("  %-8s %4u %8.2f %9.3f %10.1f %9.1f/s\n",
                            label, R, med, med / double(R), agg_tps, per_slot_tps);
                std::fflush(stdout);
            }
            for (uint32_t s = 0; s < 64u; ++s) model.reset_slot(pool, s);
            std::printf("\n");
        };

        run_matrix("Short (all slots seq=64)", false);
        run_matrix("Mixed Long (S0=32K, S1..7=8K, S8..15=4K, S16..63=1K)", true);
        check(pool.num_free_pages() == num_pages, "post-bench 0 leaked pages");
    }

    std::printf("\n=== test_qwen4_paged64 RESULT: %s (failures = %d) ===\n",
                failures == 0 ? "ALL PASS" : "FAILED", failures);
    std::fflush(stdout);
    return failures == 0 ? 0 : 1;
}
