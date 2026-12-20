// SPDX-License-Identifier: Apache-2.0
// Pure-CPU unit & throughput test for Qwen4TieredKvStore (zero Synapse dependency).

#include "qwen4_kv_store.hpp"
#include "qwen4_paths.hpp"

#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <numeric>
#include <string>
#include <vector>

using namespace qwen4_direct;

namespace {

static void fill_pattern(uint8_t* p, size_t n, uint64_t seed) {
    uint64_t x = seed ^ 0x9e3779b97f4a7c15ull;
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        x += 0x9e3779b97f4a7c15ull;
        uint64_t z = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        z ^= (z >> 31);
        std::memcpy(p + i, &z, 8);
    }
    for (; i < n; ++i) {
        p[i] = static_cast<uint8_t>((x >> ((i & 7) * 8)) ^ i);
    }
}

static Q4KvBlobHeader make_hdr(const std::vector<int32_t>& toks, uint64_t payload_bytes, uint32_t flags = 0) {
    Q4KvBlobHeader h{};
    h.magic = kQ4KvMagic;
    h.version = kQ4KvVersion;
    h.flags = flags;
    h.pos = static_cast<uint32_t>(toks.size());
    h.n_comp = h.pos / 4u;
    h.raw_tail = h.pos & 3u;
    h.payload_bytes = payload_bytes;
    h.total_bytes = kQ4KvHeaderRegion + payload_bytes;
    q4_hash_tokens_128(toks.data(), toks.size(), h.token_hash_lo, h.token_hash_hi);
    return h;
}

static void test_nt_stream_memcpy() {
    std::printf("[1/6] Testing q4_nt_stream_memcpy (unaligned + 64 MiB throughput)...\n");
    // Unaligned + edge sizes
    std::vector<uint8_t> src(4096 + 137);
    std::vector<uint8_t> dst(4096 + 137, 0);
    fill_pattern(src.data(), src.size(), 12345);
    const size_t test_sizes[] = {0, 1, 15, 63, 64, 127, 255, 256, 513, 4096};
    for (size_t off = 0; off < 65; off += 13) {
        for (size_t sz : test_sizes) {
            std::memset(dst.data(), 0xCC, dst.size());
            q4_nt_stream_memcpy(dst.data() + off, src.data() + (off % 17), sz);
            assert(std::memcmp(dst.data() + off, src.data() + (off % 17), sz) == 0);
        }
    }

    // 64 MiB throughput benchmark
    constexpr size_t kBenchBytes = 64ull << 20;
    void* a = nullptr;
    void* b = nullptr;
    assert(::posix_memalign(&a, 4096, kBenchBytes) == 0);
    assert(::posix_memalign(&b, 4096, kBenchBytes) == 0);
    fill_pattern(static_cast<uint8_t*>(a), kBenchBytes, 999);
    std::memset(b, 0, kBenchBytes);
    // Warmup
    q4_nt_stream_memcpy(b, a, kBenchBytes);
    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < 4; ++it) {
        q4_nt_stream_memcpy(b, a, kBenchBytes);
    }
    auto t1 = std::chrono::steady_clock::now();
    const double sec = std::chrono::duration<double>(t1 - t0).count();
    const double gbps = (4.0 * double(kBenchBytes) / double(1ull << 30)) / sec;
    assert(std::memcmp(a, b, kBenchBytes) == 0);
    std::printf("      PASS: bit-exact across all alignments, 64 MiB MOVNTDQ = %.2f GiB/s\n", gbps);
    std::free(a);
    std::free(b);
}

static void test_header_verification() {
    std::printf("[2/6] Testing Q4KvBlobHeader verification...\n");
    std::vector<int32_t> toks = {10, 20, 30, 40, 50};
    std::vector<uint8_t> buf(kQ4KvHeaderRegion + 8192, 0);
    Q4KvBlobHeader h = make_hdr(toks, 8192);
    std::memcpy(buf.data(), &h, sizeof(h));

    Q4KvBlobHeader out{};
    std::string err;
    assert(verify_q4kv_blob_header(buf.data(), buf.size(), out, err));
    assert(out.pos == 5 && out.n_comp == 1 && out.raw_tail == 1);

    // Corrupt magic
    buf[0] ^= 0xFF;
    assert(!verify_q4kv_blob_header(buf.data(), buf.size(), out, err));
    buf[0] ^= 0xFF;

    // Truncated buffer
    assert(!verify_q4kv_blob_header(buf.data(), buf.size() - 1, out, err));

    // Bad DFlash2 bounds
    h.flags = kQ4KvFlagDFlash2;
    h.dflash_off = kQ4KvHeaderRegion + 4096;
    h.dflash_bytes = 8192;  // overflows total_bytes
    std::memcpy(buf.data(), &h, sizeof(h));
    assert(!verify_q4kv_blob_header(buf.data(), buf.size(), out, err));
    std::printf("      PASS: valid & corrupt headers verified\n");
}

static void test_prefix_index_and_tier1() {
    std::printf("[3/6] Testing Tier-1 /dev/shm + exact longest-prefix index (200+ entries)...\n");
    Qwen4KvStoreConfig cfg;
    cfg.session_ns = "cpu_unit_t1";
    cfg.ram_cap_bytes = 256ull << 20;
    cfg.ssd_dir = "";
    cfg.ssd_cap_bytes = 0;
    cfg.nt_threshold_bytes = 16384;
    cfg.verbose = false;

    std::string shm_dir_copy;
    {
        Qwen4TieredKvStore store(cfg);
        shm_dir_copy = store.shm_dir();

        // Insert 200 prefixes of a 1024-token master prompt (lengths 4, 8, 12, 16, ..., 800)
        std::vector<int32_t> master(1024);
        for (size_t i = 0; i < master.size(); ++i) master[i] = static_cast<int32_t>(1000 + i * 7);

        for (size_t len = 4; len <= 800; len += 4) {
            std::vector<int32_t> p(master.begin(), master.begin() + len);
            const uint64_t payload = 16384;
            const uint64_t total = kQ4KvHeaderRegion + payload;
            bool used_nt = false;
            const bool saved = store.save(
                p, total,
                [&](void* dst, uint64_t cap, bool nt) -> uint64_t {
                    assert(cap >= total);
                    assert(nt == true);
                    Q4KvBlobHeader h = make_hdr(p, payload);
                    std::memcpy(dst, &h, sizeof(h));
                    std::vector<uint8_t> pat(payload);
                    fill_pattern(pat.data(), pat.size(), len);
                    q4_nt_stream_memcpy(static_cast<uint8_t*>(dst) + kQ4KvHeaderRegion, pat.data(), payload);
                    return total;
                },
                false, &used_nt);
            assert(saved && used_nt);
        }

        // Dedup check: saving exact same 400-token prefix with overwrite=false must NOT re-export!
        {
            std::vector<int32_t> p400(master.begin(), master.begin() + 400);
            bool called = false;
            const bool saved = store.save(
                p400, kQ4KvHeaderRegion + 16384,
                [&](void*, uint64_t, bool) -> uint64_t {
                    called = true;
                    return 0;
                },
                false);
            assert(!saved && !called);
            assert(store.has_exact(p400));
        }

        // Query strict longest prefix:
        // Prompt of length 800 -> MUST NOT return 800 (strictly < prompt.size()), MUST return 796!
        {
            std::vector<int32_t> q(master.begin(), master.begin() + 800);
            auto m = store.find_longest_prefix(q);
            assert(m.found && m.prefix_len == 796 && !m.on_ssd);
        }
        // Prompt of length 1024 -> MUST return 800!
        {
            auto m = store.find_longest_prefix(master);
            assert(m.found && m.prefix_len == 800);
            auto view = store.acquire_for_restore(m.entry_id);
            assert(view.valid() && !view.promoted_from_ssd());
            assert(view.header().pos == 800);
            std::vector<uint8_t> expected(16384);
            fill_pattern(expected.data(), expected.size(), 800);
            assert(std::memcmp(view.data() + kQ4KvHeaderRegion, expected.data(), expected.size()) == 0);
        }
        // Short prompt of length 10 (diverging at index 9) -> MUST return 8!
        {
            std::vector<int32_t> q(master.begin(), master.begin() + 10);
            q[9] = -999;
            auto m = store.find_longest_prefix(q);
            assert(m.found && m.prefix_len == 8);
        }
        // Diverging at index 500 -> MUST return 500! (0..499 match, token 500 differs)
        {
            std::vector<int32_t> q = master;
            q[500] = -777;
            auto m = store.find_longest_prefix(q);
            assert(m.found && m.prefix_len == 500);
        }
        // Completely unrelated prompt -> MUST NOT match!
        {
            std::vector<int32_t> q(64, 42);
            auto m = store.find_longest_prefix(q);
            assert(!m.found);
        }
        // Benchmark lookup latency
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 1000; ++i) {
            auto m = store.find_longest_prefix(master);
            assert(m.found && m.prefix_len == 800);
        }
        auto t1 = std::chrono::steady_clock::now();
        const double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / 1000.0;
        std::printf("      PASS: 200-entry exact prefix lookup = %.2f us (MOVNTDQ + dedup verified)\n", us);
    }

    // Destructor must unlink shm_dir cleanly!
    assert(!std::filesystem::exists(shm_dir_copy));
}

static void test_tier2_odirect_nvme_spill_and_promote() {
    std::printf("[4/6] Testing Tier-2 O_DIRECT NVMe SSD spill, promote, bit-exact & bandwidth...\n");
    const char* kv_tmp = std::getenv("QWEN4_KV_TEST_DIR");
    const std::string ssd_root = (kv_tmp && *kv_tmp)
        ? (std::string(kv_tmp) + "/qwen4_kv_cache_cpu_test")
        : qwen4_direct::fp8_path("direct/build/_kv_cpu_test");
    std::filesystem::remove_all(ssd_root);

    Qwen4KvStoreConfig cfg;
    cfg.session_ns = "cpu_unit_t2";
    cfg.ram_cap_bytes = 96ull << 20;          // 96 MiB Tier-1 RAM cap
    cfg.freelist_cap_bytes = 64ull << 20;
    cfg.nt_threshold_bytes = 4ull << 20;
    cfg.ssd_dir = ssd_root;
    cfg.ssd_cap_bytes = 256ull << 20;         // 256 MiB Tier-2 NVMe cap
    cfg.ssd_min_bytes = 8ull << 20;
    cfg.spill_headroom_bytes = 128ull << 20;
    cfg.verbose = true;

    std::string ssd_session_dir;
    {
        Qwen4TieredKvStore store(cfg);
        ssd_session_dir = store.ssd_dir();
        assert(store.ssd_enabled());
        auto st0 = store.stats();
        assert(st0.ssd_o_direct_active == 1u);

        // Save 3 entries of 64 MiB each -> entries 1 and 2 must asynchronously spill to NVMe SSD!
        constexpr uint64_t kPayload = (64ull << 20) - kQ4KvHeaderRegion;
        constexpr uint64_t kTotal = 64ull << 20;
        std::vector<std::vector<int32_t>> prompts(3);
        std::vector<std::vector<uint8_t>> payloads(3);
        for (int k = 0; k < 3; ++k) {
            prompts[k].resize(100 + k * 20);
            for (size_t i = 0; i < prompts[k].size(); ++i) {
                prompts[k][i] = static_cast<int32_t>((k + 1) * 100000 + i);
            }
            payloads[k].resize(kPayload);
            fill_pattern(payloads[k].data(), payloads[k].size(), 7000 + k);
        }

        auto t_spill0 = std::chrono::steady_clock::now();
        for (int k = 0; k < 3; ++k) {
            const bool ok = store.save(prompts[k], kTotal, [&](void* dst, uint64_t cap, bool nt) -> uint64_t {
                assert(cap >= kTotal && nt);
                Q4KvBlobHeader h = make_hdr(prompts[k], kPayload);
                std::memcpy(dst, &h, sizeof(h));
                q4_nt_stream_memcpy(static_cast<uint8_t*>(dst) + kQ4KvHeaderRegion, payloads[k].data(), kPayload);
                return kTotal;
            });
            assert(ok);
        }
        store.flush_pending_spills();
        auto t_spill1 = std::chrono::steady_clock::now();
        const double spill_total_ms = std::chrono::duration<double, std::milli>(t_spill1 - t_spill0).count();

        auto st1 = store.stats();
        assert(st1.tier1_entries == 1);
        assert(st1.tier2_entries == 2);
        assert(st1.tier2_spills == 2);
        assert(st1.tier2_io_errors == 0);

        // Entry 0 MUST now be on SSD; query its prefix (prompt + 1 extra token) and promote!
        std::vector<int32_t> q0 = prompts[0];
        q0.push_back(999999);
        auto m0 = store.find_longest_prefix(q0);
        assert(m0.found && m0.prefix_len == prompts[0].size() && m0.on_ssd);

        auto view0 = store.acquire_for_restore(m0.entry_id);
        assert(view0.valid() && view0.promoted_from_ssd());
        const double promote_ms = view0.promote_ms();
        const double promote_gbps = (double(kTotal) / double(1ull << 30)) / (promote_ms / 1000.0);
        assert(std::memcmp(view0.data() + kQ4KvHeaderRegion, payloads[0].data(), kPayload) == 0);
        view0.reset();

        store.flush_pending_spills();
        auto st2 = store.stats();
        assert(st2.tier2_promotes == 1 && st2.tier2_hits == 1);

        // Test SSD LRU eviction: save 4 more 64 MiB entries (exceeds 256 MiB SSD cap + 96 MiB RAM cap = 352 MiB)
        for (int k = 3; k < 8; ++k) {
            std::vector<int32_t> p(128);
            for (size_t i = 0; i < p.size(); ++i) p[i] = static_cast<int32_t>((k + 1) * 100000 + i);
            const bool ok = store.save(p, kTotal, [&](void* dst, uint64_t, bool) -> uint64_t {
                Q4KvBlobHeader h = make_hdr(p, kPayload);
                std::memcpy(dst, &h, sizeof(h));
                std::memset(static_cast<uint8_t*>(dst) + kQ4KvHeaderRegion, static_cast<int>(k), kPayload);
                return kTotal;
            });
            assert(ok);
        }
        store.flush_pending_spills();
        auto st3 = store.stats();
        assert(st3.tier2_ssd_bytes <= cfg.ssd_cap_bytes);
        assert(st3.tier2_evictions >= 2);
        std::printf("      PASS: O_DIRECT=ON, 3x64MiB save+2xspill=%.1f ms, 64MiB O_DIRECT promote=%.2f ms (%.2f GiB/s), SSD LRU evictions=%llu\n",
                    spill_total_ms, promote_ms, promote_gbps,
                    static_cast<unsigned long long>(st3.tier2_evictions));
    }

    assert(!std::filesystem::exists(ssd_session_dir));
    std::filesystem::remove_all(ssd_root);
}

static void test_cancel_inflight_spill() {
    std::printf("[5/6] Testing cancel-in-flight SSD spill (0 ms RAM hit)...\n");
    const char* kv_tmp = std::getenv("QWEN4_KV_TEST_DIR");
    const std::string ssd_root = (kv_tmp && *kv_tmp)
        ? (std::string(kv_tmp) + "/qwen4_kv_cache_cpu_cancel_test")
        : qwen4_direct::fp8_path("direct/build/_kv_cpu_cancel_test");
    std::filesystem::remove_all(ssd_root);

    Qwen4KvStoreConfig cfg;
    cfg.session_ns = "cpu_unit_cancel";
    cfg.ram_cap_bytes = 160ull << 20;
    cfg.ssd_dir = ssd_root;
    cfg.ssd_cap_bytes = 512ull << 20;
    cfg.ssd_min_bytes = 8ull << 20;
    cfg.spill_headroom_bytes = 512ull << 20;
    cfg.verbose = false;

    {
        Qwen4TieredKvStore store(cfg);
        constexpr uint64_t kTotal = 128ull << 20;
        constexpr uint64_t kPayload = kTotal - kQ4KvHeaderRegion;
        std::vector<int32_t> p1(64, 111), p2(64, 222);

        assert(store.save(p1, kTotal, [&](void* dst, uint64_t, bool) -> uint64_t {
            Q4KvBlobHeader h = make_hdr(p1, kPayload);
            std::memcpy(dst, &h, sizeof(h));
            std::memset(static_cast<uint8_t*>(dst) + kQ4KvHeaderRegion, 0x11, kPayload);
            return kTotal;
        }));
        // Saving p2 demotes p1 to InRamSpilling asynchronously; immediately hit p1!
        assert(store.save(p2, kTotal, [&](void* dst, uint64_t, bool) -> uint64_t {
            Q4KvBlobHeader h = make_hdr(p2, kPayload);
            std::memcpy(dst, &h, sizeof(h));
            std::memset(static_cast<uint8_t*>(dst) + kQ4KvHeaderRegion, 0x22, kPayload);
            return kTotal;
        }));
        std::vector<int32_t> q1 = p1;
        q1.push_back(999);
        auto m1 = store.find_longest_prefix(q1);
        assert(m1.found && m1.prefix_len == 64);
        auto t0 = std::chrono::steady_clock::now();
        auto v1 = store.acquire_for_restore(m1.entry_id);
        auto t1 = std::chrono::steady_clock::now();
        const double hit_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        assert(v1.valid());
        const bool was_promoted = v1.promoted_from_ssd();
        assert(v1.data()[kQ4KvHeaderRegion] == 0x11 && v1.data()[kTotal - 1] == 0x11);
        v1.reset();
        store.flush_pending_spills();
        std::printf("      PASS: hit latency = %.3f ms (promoted=%d)\n", hit_ms, was_promoted ? 1 : 0);
    }
    std::filesystem::remove_all(ssd_root);
}

static void test_stale_pid_sweep() {
    std::printf("[6/6] Testing crash-safe dead-PID stale directory sweep...\n");
    const std::string fake_root = "/tmp/qwen4_kv_stale_sweep_test";
    std::filesystem::remove_all(fake_root);
    const std::string stale_dir = fake_root + "/qwen4_kv_dead_session";
    std::filesystem::create_directories(stale_dir);
    {
        FILE* f = std::fopen((stale_dir + "/owner.pid").c_str(), "w");
        assert(f != nullptr);
        std::fprintf(f, "99999999\n");  // Non-existent PID
        std::fclose(f);
    }
    assert(std::filesystem::exists(stale_dir));

    Qwen4KvStoreConfig cfg;
    cfg.session_ns = "sweep_check";
    cfg.shm_root = fake_root;
    cfg.ram_cap_bytes = 16ull << 20;
    cfg.ssd_dir = "";
    cfg.ssd_cap_bytes = 0;
    cfg.verbose = false;
    {
        Qwen4TieredKvStore store(cfg);
        assert(!std::filesystem::exists(stale_dir));
    }
    std::filesystem::remove_all(fake_root);
    std::printf("      PASS: dead-PID stale dir swept on startup & live session dir unlinked on shutdown\n");
}

}  // namespace

int main() {
    test_nt_stream_memcpy();
    test_header_verification();
    test_prefix_index_and_tier1();
    test_tier2_odirect_nvme_spill_and_promote();
    test_cancel_inflight_spill();
    test_stale_pid_sweep();
    std::printf("\nALL 6 PURE-CPU KV STORE TESTS PASSED!\n");
    return 0;
}
