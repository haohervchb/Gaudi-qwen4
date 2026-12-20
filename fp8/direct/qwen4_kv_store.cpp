// SPDX-License-Identifier: Apache-2.0
// DSv4.1-Style Tiered Host-RAM (MOVNTDQ /dev/shm) + Async O_DIRECT NVMe SSD Prefix KV Store for Qwen4-35B-A3B-FP8.

#include "qwen4_kv_store.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <filesystem>
#include <signal.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace qwen4_direct {

namespace {

inline uint64_t round_up_4k(uint64_t n) noexcept {
    return (n + 4095ull) & ~4095ull;
}

inline uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

bool pid_is_alive(pid_t pid) noexcept {
    if (pid <= 1) return false;
    if (::kill(pid, 0) == 0) return true;
    return errno == EPERM;
}

std::string make_default_session_ns() {
    const auto now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::system_clock::now().time_since_epoch())
                            .count();
    char buf[96];
    std::snprintf(buf, sizeof(buf), "p%d_%lld",
                  static_cast<int>(::getpid()),
                  static_cast<long long>(now_ms));
    return std::string(buf);
}

bool prefault_shm_slab(void* ptr, uint64_t bytes, const std::atomic<bool>* abort_flag = nullptr) noexcept {
    if (!ptr || bytes == 0ull) return true;
    if (abort_flag && abort_flag->load(std::memory_order_acquire)) return false;
    // NOTE: Do NOT call MADV_HUGEPAGE here! On Linux hosts with THP defrag=[madvise] and large page cache,
    // MADV_HUGEPAGE forces synchronous direct compaction (1.2-1.7 GiB/s) vs 9-10+ GiB/s for standard 4K pages!
    auto* base = static_cast<uint8_t*>(ptr);
    if (bytes < (16ull << 20)) {
        for (uint64_t i = 0ull; i < bytes; i += 4096ull) {
            if ((i & ((1ull << 22) - 1ull)) == 0ull && abort_flag && abort_flag->load(std::memory_order_acquire)) {
                return false;
            }
            base[i] = 0u;
        }
        return true;
    }
    constexpr int kThr = 8;
    const uint64_t step = round_up_4k((bytes + kThr - 1) / kThr);
    std::atomic<bool> aborted{false};
    std::vector<std::thread> ts;
    ts.reserve(kThr);
    for (int t = 0; t < kThr; ++t) {
        const uint64_t off = uint64_t(t) * step;
        if (off >= bytes) break;
        const uint64_t end = std::min<uint64_t>(off + step, bytes);
        ts.emplace_back([base, off, end, abort_flag, &aborted]() noexcept {
            volatile uint8_t* p = base;
            for (uint64_t i = off; i < end; i += 4096ull) {
                if ((i & ((1ull << 22) - 1ull)) == 0ull && abort_flag && abort_flag->load(std::memory_order_acquire)) {
                    aborted.store(true, std::memory_order_relaxed);
                    return;
                }
                p[i] = 0u;
            }
        });
    }
    for (auto& th : ts) th.join();
    return !aborted.load(std::memory_order_relaxed);
}

#if defined(__x86_64__) || defined(_M_X64)

__attribute__((target("avx512f")))
void nt_stream_avx512(uint8_t* dst, const uint8_t* src, size_t bytes) noexcept {
    size_t i = 0;
    for (; i + 256 <= bytes; i += 256) {
        __m512i v0 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + i + 0));
        __m512i v1 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + i + 64));
        __m512i v2 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + i + 128));
        __m512i v3 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + i + 192));
        _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + i + 0), v0);
        _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + i + 64), v1);
        _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + i + 128), v2);
        _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + i + 192), v3);
    }
    for (; i + 64 <= bytes; i += 64) {
        __m512i v0 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + i));
        _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + i), v0);
    }
    if (i < bytes) {
        std::memcpy(dst + i, src + i, bytes - i);
    }
    _mm_sfence();
}

__attribute__((target("avx2")))
void nt_stream_avx2(uint8_t* dst, const uint8_t* src, size_t bytes) noexcept {
    size_t i = 0;
    for (; i + 128 <= bytes; i += 128) {
        __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 0));
        __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32));
        __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 64));
        __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 96));
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 0), v0);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 32), v1);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 64), v2);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 96), v3);
    }
    for (; i + 32 <= bytes; i += 32) {
        __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i), v0);
    }
    if (i < bytes) {
        std::memcpy(dst + i, src + i, bytes - i);
    }
    _mm_sfence();
}

void nt_stream_sse2(uint8_t* dst, const uint8_t* src, size_t bytes) noexcept {
    size_t i = 0;
    for (; i + 64 <= bytes; i += 64) {
        __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 0));
        __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 16));
        __m128i v2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 32));
        __m128i v3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 48));
        _mm_stream_si128(reinterpret_cast<__m128i*>(dst + i + 0), v0);
        _mm_stream_si128(reinterpret_cast<__m128i*>(dst + i + 16), v1);
        _mm_stream_si128(reinterpret_cast<__m128i*>(dst + i + 32), v2);
        _mm_stream_si128(reinterpret_cast<__m128i*>(dst + i + 48), v3);
    }
    for (; i + 16 <= bytes; i += 16) {
        __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        _mm_stream_si128(reinterpret_cast<__m128i*>(dst + i), v0);
    }
    if (i < bytes) {
        std::memcpy(dst + i, src + i, bytes - i);
    }
    _mm_sfence();
}

int detect_nt_isa() noexcept {
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f")) return 2;
    if (__builtin_cpu_supports("avx2")) return 1;
    return 0;
}

#endif  // __x86_64__

}  // namespace

// =============================================================================
// Free Utility Functions
// =============================================================================

bool verify_q4kv_blob_header(const void* buf, uint64_t buf_bytes, Q4KvBlobHeader& out_hdr, std::string& out_err) noexcept {
    if (!buf || buf_bytes < sizeof(Q4KvBlobHeader)) {
        out_err = "buffer smaller than Q4KvBlobHeader";
        return false;
    }
    std::memcpy(&out_hdr, buf, sizeof(Q4KvBlobHeader));
    if (out_hdr.magic != kQ4KvMagic) {
        out_err = "bad Q4KV magic";
        return false;
    }
    if (out_hdr.version != kQ4KvVersion) {
        out_err = "unsupported Q4KV version";
        return false;
    }
    if (out_hdr.total_bytes < kQ4KvHeaderRegion ||
        out_hdr.total_bytes != kQ4KvHeaderRegion + out_hdr.payload_bytes) {
        out_err = "inconsistent header total_bytes/payload_bytes";
        return false;
    }
    if (out_hdr.total_bytes > buf_bytes) {
        out_err = "blob total_bytes exceeds mapped buffer";
        return false;
    }
    if (out_hdr.n_comp != (out_hdr.pos / 4u) || out_hdr.raw_tail != (out_hdr.pos & 3u)) {
        out_err = "inconsistent pos/n_comp/raw_tail";
        return false;
    }
    if ((out_hdr.flags & kQ4KvFlagDFlash2) != 0u) {
        if (out_hdr.dflash_off < kQ4KvHeaderRegion ||
            out_hdr.dflash_off > out_hdr.total_bytes ||
            out_hdr.dflash_bytes > out_hdr.total_bytes - out_hdr.dflash_off) {
            out_err = "dflash2 section out of bounds";
            return false;
        }
    }
    if ((out_hdr.flags & kQ4KvFlagMtpKv) != 0u) {
        if (out_hdr.mtp_off < kQ4KvHeaderRegion ||
            out_hdr.mtp_off > out_hdr.total_bytes ||
            out_hdr.mtp_bytes > out_hdr.total_bytes - out_hdr.mtp_off) {
            out_err = "mtp section out of bounds";
            return false;
        }
    }
    out_err.clear();
    return true;
}

void q4_hash_tokens_128(const int32_t* tokens, size_t n, uint64_t& out_lo, uint64_t& out_hi) noexcept {
    uint64_t h0 = 0x243f6a8885a308d3ull ^ splitmix64(static_cast<uint64_t>(n));
    uint64_t h1 = 0x13198a2e03707344ull ^ splitmix64(static_cast<uint64_t>(n) * 0x9e3779b97f4a7c15ull);
    size_t i = 0;
    for (; i + 1 < n; i += 2) {
        const uint64_t w = (static_cast<uint64_t>(static_cast<uint32_t>(tokens[i])) |
                            (static_cast<uint64_t>(static_cast<uint32_t>(tokens[i + 1])) << 32));
        h0 = splitmix64(h0 ^ w);
        h1 = splitmix64(h1 ^ (w * 0xd6e8feb86659fd93ull) ^ (h0 >> 17));
    }
    if (i < n) {
        const uint64_t w = static_cast<uint64_t>(static_cast<uint32_t>(tokens[i])) | 0x8000000000000000ull;
        h0 = splitmix64(h0 ^ w);
        h1 = splitmix64(h1 ^ (w * 0xa5a3564e27f8862dull) ^ (h0 >> 13));
    }
    out_lo = splitmix64(h0 ^ (h1 >> 29));
    out_hi = splitmix64(h1 ^ (h0 >> 31));
}

void q4_nt_stream_memcpy(void* dst, const void* src, size_t bytes) noexcept {
    if (bytes == 0 || !dst || !src) return;
#if defined(__x86_64__) || defined(_M_X64)
    if (bytes < 256) {
        std::memcpy(dst, src, bytes);
        return;
    }
    auto* d = static_cast<uint8_t*>(dst);
    const auto* s = static_cast<const uint8_t*>(src);
    const uintptr_t mis = reinterpret_cast<uintptr_t>(d) & 63u;
    if (mis != 0) {
        const size_t head = 64u - static_cast<size_t>(mis);
        std::memcpy(d, s, head);
        d += head;
        s += head;
        bytes -= head;
    }
    static const int kIsa = detect_nt_isa();
    if (kIsa == 2) {
        nt_stream_avx512(d, s, bytes);
    } else if (kIsa == 1) {
        nt_stream_avx2(d, s, bytes);
    } else {
        nt_stream_sse2(d, s, bytes);
    }
#else
    std::memcpy(dst, src, bytes);
#endif
}

// =============================================================================
// PinnedReadView
// =============================================================================

Qwen4TieredKvStore::PinnedReadView::PinnedReadView(PinnedReadView&& o) noexcept
    : owner_(o.owner_),
      entry_id_(o.entry_id_),
      data_(o.data_),
      blob_bytes_(o.blob_bytes_),
      file_bytes_(o.file_bytes_),
      promoted_from_ssd_(o.promoted_from_ssd_),
      promote_ms_(o.promote_ms_),
      hdr_(o.hdr_) {
    o.owner_ = nullptr;
    o.entry_id_ = 0;
    o.data_ = nullptr;
    o.blob_bytes_ = 0;
    o.file_bytes_ = 0;
    o.promoted_from_ssd_ = false;
    o.promote_ms_ = 0.0;
}

Qwen4TieredKvStore::PinnedReadView& Qwen4TieredKvStore::PinnedReadView::operator=(PinnedReadView&& o) noexcept {
    if (this != &o) {
        reset();
        owner_ = o.owner_;
        entry_id_ = o.entry_id_;
        data_ = o.data_;
        blob_bytes_ = o.blob_bytes_;
        file_bytes_ = o.file_bytes_;
        promoted_from_ssd_ = o.promoted_from_ssd_;
        promote_ms_ = o.promote_ms_;
        hdr_ = o.hdr_;
        o.owner_ = nullptr;
        o.entry_id_ = 0;
        o.data_ = nullptr;
        o.blob_bytes_ = 0;
        o.file_bytes_ = 0;
        o.promoted_from_ssd_ = false;
        o.promote_ms_ = 0.0;
    }
    return *this;
}

void Qwen4TieredKvStore::PinnedReadView::reset() noexcept {
    if (owner_ != nullptr && entry_id_ != 0ull) {
        owner_->unpin_entry(entry_id_);
    }
    owner_ = nullptr;
    entry_id_ = 0ull;
    data_ = nullptr;
    blob_bytes_ = 0ull;
    file_bytes_ = 0ull;
    promoted_from_ssd_ = false;
    promote_ms_ = 0.0;
}

// =============================================================================
// Qwen4TieredKvStore Helpers
// =============================================================================

uint64_t Qwen4TieredKvStore::hash_bucket_prefix(const int32_t* tokens, size_t n) noexcept {
    uint64_t lo = 0, hi = 0;
    q4_hash_tokens_128(tokens, n, lo, hi);
    return lo ^ (hi * 0x9e3779b97f4a7c15ull);
}

std::string Qwen4TieredKvStore::slab_shm_path(uint64_t slab_id) const {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "/slab_%010llu.q4kv", static_cast<unsigned long long>(slab_id));
    return shm_dir_ + buf;
}

std::string Qwen4TieredKvStore::slab_ssd_path(uint64_t slab_id) const {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "/slab_%010llu.q4kv", static_cast<unsigned long long>(slab_id));
    return ssd_dir_ + buf;
}

void Qwen4TieredKvStore::sweep_stale_sessions(const std::string& root_dir, const std::string& prefix) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!fs::exists(root_dir, ec) || !fs::is_directory(root_dir, ec)) return;
    for (const auto& entry : fs::directory_iterator(root_dir, ec)) {
        if (ec) break;
        if (!entry.is_directory(ec)) continue;
        const std::string name = entry.path().filename().string();
        if (name.rfind(prefix, 0) != 0) continue;
        const fs::path pid_path = entry.path() / "owner.pid";
        bool stale = false;
        if (fs::exists(pid_path, ec)) {
            FILE* f = std::fopen(pid_path.c_str(), "r");
            if (f) {
                long pid_val = 0;
                if (std::fscanf(f, "%ld", &pid_val) == 1) {
                    if (!pid_is_alive(static_cast<pid_t>(pid_val))) {
                        stale = true;
                    }
                }
                std::fclose(f);
            }
        }
        if (stale) {
            std::error_code rm_ec;
            fs::remove_all(entry.path(), rm_ec);
        }
    }
}

bool Qwen4TieredKvStore::write_pid_file(const std::string& dir) {
    const std::string p = dir + "/owner.pid";
    FILE* f = std::fopen(p.c_str(), "w");
    if (!f) return false;
    std::fprintf(f, "%d\n", static_cast<int>(::getpid()));
    std::fclose(f);
    return true;
}

// =============================================================================
// Constructor / Destructor
// =============================================================================

Qwen4TieredKvStore::Qwen4TieredKvStore(const Qwen4KvStoreConfig& cfg) : cfg_(cfg) {
    namespace fs = std::filesystem;
    if (cfg_.session_ns.empty()) {
        cfg_.session_ns = make_default_session_ns();
    }
    const std::string dir_prefix = "qwen4_kv_";

    // Tier-1 /dev/shm setup + crash-safe stale sweep
    sweep_stale_sessions(cfg_.shm_root, dir_prefix);
    shm_dir_ = cfg_.shm_root + "/" + dir_prefix + cfg_.session_ns;
    {
        std::error_code ec;
        fs::create_directories(shm_dir_, ec);
        if (ec) {
            std::fprintf(stderr, "[kv_store] WARNING: failed to create shm_dir %s: %s\n",
                         shm_dir_.c_str(), ec.message().c_str());
        } else {
            write_pid_file(shm_dir_);
        }
    }

    // Tier-2 NVMe SSD setup + crash-safe stale sweep + O_DIRECT probe
    if (!cfg_.ssd_dir.empty() && cfg_.ssd_cap_bytes > 0) {
        std::error_code ec;
        fs::create_directories(cfg_.ssd_dir, ec);
        if (!ec) {
            sweep_stale_sessions(cfg_.ssd_dir, dir_prefix);
            ssd_dir_ = cfg_.ssd_dir + "/" + dir_prefix + cfg_.session_ns;
            fs::create_directories(ssd_dir_, ec);
        }
        if (!ec) {
            write_pid_file(ssd_dir_);
            ssd_enabled_ = true;

            // Probe O_DIRECT directly against an mmap'd /dev/shm page to confirm zero-copy DMA works!
            const std::string probe_ssd = ssd_dir_ + "/.odirect_probe";
            const std::string probe_shm = shm_dir_ + "/.odirect_probe_shm";
            int shm_fd = ::open(probe_shm.c_str(), O_CREAT | O_RDWR | O_TRUNC, 0600);
            void* shm_ptr = MAP_FAILED;
            if (shm_fd >= 0 && ::ftruncate(shm_fd, kPageAlign) == 0) {
                shm_ptr = ::mmap(nullptr, kPageAlign, PROT_READ | PROT_WRITE, MAP_SHARED, shm_fd, 0);
            }
            if (shm_ptr != MAP_FAILED) {
                std::memset(shm_ptr, 0x5A, kPageAlign);
                int fd = ::open(probe_ssd.c_str(), O_CREAT | O_RDWR | O_TRUNC | O_DIRECT, 0600);
                if (fd >= 0) {
                    const ssize_t w = ::pwrite(fd, shm_ptr, kPageAlign, 0);
                    const ssize_t r = (w == static_cast<ssize_t>(kPageAlign))
                                          ? ::pread(fd, shm_ptr, kPageAlign, 0)
                                          : -1;
                    ::close(fd);
                    if (w == static_cast<ssize_t>(kPageAlign) && r == static_cast<ssize_t>(kPageAlign)) {
                        ssd_o_direct_active_.store(1u, std::memory_order_relaxed);
                    }
                }
                ::munmap(shm_ptr, kPageAlign);
            }
            if (shm_fd >= 0) ::close(shm_fd);
            ::unlink(probe_shm.c_str());
            ::unlink(probe_ssd.c_str());

            flusher_thread_ = std::thread(&Qwen4TieredKvStore::flusher_loop, this);
        } else {
            std::fprintf(stderr, "[kv_store] WARNING: Tier-2 SSD disabled (failed to create %s: %s)\n",
                         cfg_.ssd_dir.c_str(), ec.message().c_str());
            ssd_enabled_ = false;
        }
    }

    if (cfg_.verbose) {
        std::fprintf(stderr,
                     "[kv_store] Init: Tier-1 RAM=%.1f GiB (%s, MOVNTDQ >= %.1f MiB), "
                     "Tier-2 SSD=%s (%.1f GiB, O_DIRECT=%s, dir=%s)\n",
                     static_cast<double>(cfg_.ram_cap_bytes) / double(1ull << 30),
                     shm_dir_.c_str(),
                     static_cast<double>(cfg_.nt_threshold_bytes) / double(1ull << 20),
                     ssd_enabled_ ? "ON" : "OFF",
                     static_cast<double>(cfg_.ssd_cap_bytes) / double(1ull << 30),
                     ssd_o_direct_active_.load() ? "ON" : "FALLBACK",
                     ssd_enabled_ ? ssd_dir_.c_str() : "disabled");
    }
}

Qwen4TieredKvStore::~Qwen4TieredKvStore() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_flusher_ = true;
        for (auto& kv : entries_) {
            kv.second->cancel_spill.store(1u, std::memory_order_release);
        }
        cv_flusher_.notify_all();
    }
    if (flusher_thread_.joinable()) {
        flusher_thread_.join();
    }

    Qwen4KvStoreStats st{};
    {
        std::lock_guard<std::mutex> lk(mu_);
        st.tier1_hits = tier1_hits_;
        st.tier2_spills = tier2_spills_;
        st.tier2_promotes = tier2_promotes_;
        st.tier2_hits = tier2_hits_;
        st.nt_stream_bytes = nt_stream_bytes_;

        for (auto& kv : entries_) {
            Entry& e = *kv.second;
            if (e.ram_slab.ptr != nullptr) {
                destroy_slab_now(e.ram_slab);
            }
            if (e.ssd_slab_id != 0ull) {
                ::unlink(slab_ssd_path(e.ssd_slab_id).c_str());
            }
        }
        entries_.clear();
        exact_index_.clear();
        prefix_buckets_.clear();
        short_entries_.clear();
        ram_lru_.clear();
        ram_lru_pos_.clear();
        ssd_lru_.clear();
        ssd_lru_pos_.clear();
        for (auto& slab : free_slabs_) {
            destroy_slab_now(slab);
        }
        free_slabs_.clear();
        freelist_bytes_ = 0ull;
    }

    namespace fs = std::filesystem;
    std::error_code ec;
    if (!shm_dir_.empty()) fs::remove_all(shm_dir_, ec);
    if (!ssd_dir_.empty()) fs::remove_all(ssd_dir_, ec);

    if (cfg_.verbose) {
        std::fprintf(stderr,
                     "[kv_store] Shutdown: t1_hits=%llu t2_hits=%llu spills=%llu promotes=%llu nt_written=%.2f GiB\n",
                     static_cast<unsigned long long>(st.tier1_hits),
                     static_cast<unsigned long long>(st.tier2_hits),
                     static_cast<unsigned long long>(st.tier2_spills),
                     static_cast<unsigned long long>(st.tier2_promotes),
                     static_cast<double>(st.nt_stream_bytes) / double(1ull << 30));
    }
}

// =============================================================================
// `/dev/shm` Slab Allocation & Recycling
// =============================================================================

void Qwen4TieredKvStore::destroy_slab_now(SlabMapping& slab) noexcept {
    if (slab.ptr != nullptr && slab.ptr != MAP_FAILED && slab.file_bytes > 0) {
        ::munmap(slab.ptr, slab.file_bytes);
    }
    if (slab.fd >= 0) {
        ::close(slab.fd);
        if (slab.slab_id != 0ull) {
            ::unlink(slab_shm_path(slab.slab_id).c_str());
        }
    }
    slab = SlabMapping{};
}

Qwen4TieredKvStore::SlabMapping Qwen4TieredKvStore::acquire_shm_slab_locked(uint64_t file_bytes) {
    file_bytes = std::max<uint64_t>(kPageAlign, round_up_4k(file_bytes));

    // Look for a recycled pre-faulted freelist slab that fits without excessive waste
    // (wider tolerance + coarse bucket allocation avoids 4K page-fault stalls on varying prompt lengths!).
    const uint64_t max_acceptable = (cfg_.ram_cap_bytes >= (256ull << 20))
                                        ? (file_bytes + (file_bytes >> 1) + (64ull << 20))
                                        : (file_bytes + (file_bytes >> 3) + (4ull << 20));
    size_t best_idx = free_slabs_.size();
    uint64_t best_sz = UINT64_MAX;
    for (size_t i = 0; i < free_slabs_.size(); ++i) {
        const uint64_t sz = free_slabs_[i].file_bytes;
        if (sz >= file_bytes && sz <= max_acceptable && sz < best_sz) {
            best_sz = sz;
            best_idx = i;
            if (sz == file_bytes) break;
        }
    }
    if (best_idx < free_slabs_.size()) {
        SlabMapping slab = free_slabs_[best_idx];
        free_slabs_[best_idx] = free_slabs_.back();
        free_slabs_.pop_back();
        freelist_bytes_ -= slab.file_bytes;
        return slab;
    }

    // Coarse-bucket large anonymous THP slabs (>= 16 MiB) so subsequent variable-length KV_SAVEs reuse
    // pre-faulted mappings at 10-13 GiB/s instead of re-faulting cold pages every request!
    uint64_t alloc_bytes = file_bytes;
    if (cfg_.ram_cap_bytes >= (256ull << 20)) {
        uint64_t gran = 0ull;
        if (file_bytes >= (16ull << 20) && file_bytes < (128ull << 20)) gran = 16ull << 20;
        else if (file_bytes >= (128ull << 20) && file_bytes < (512ull << 20)) gran = 64ull << 20;
        else if (file_bytes >= (512ull << 20) && file_bytes < (2048ull << 20)) gran = 128ull << 20;
        else if (file_bytes >= (2048ull << 20)) gran = 256ull << 20;
        if (gran > 0ull) {
            const uint64_t rounded = ((file_bytes + gran - 1ull) / gran) * gran;
            if (rounded <= cfg_.ram_cap_bytes) alloc_bytes = rounded;
        }
    }

    // Allocate a 4K-aligned anonymous Host-RAM slab WITHOUT MADV_HUGEPAGE:
    // avoids synchronous Linux THP direct compaction stalls on hosts with large page cache (5-7x faster
    // cold prefault: ~9-10 GiB/s vs ~1.5 GiB/s) while remaining 100% O_DIRECT-compatible!
    const uint64_t slab_id = next_slab_id_++;
    void* ptr = ::mmap(nullptr, alloc_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (ptr == MAP_FAILED) {
        std::fprintf(stderr, "[kv_store] ERROR: mmap(ANON, %llu) failed: %s\n",
                     static_cast<unsigned long long>(alloc_bytes), std::strerror(errno));
        return SlabMapping{};
    }
    SlabMapping slab;
    slab.slab_id = slab_id;
    slab.fd = -1;
    slab.ptr = ptr;
    slab.file_bytes = alloc_bytes;
    slab.prefaulted = false;
    return slab;
}

void Qwen4TieredKvStore::release_shm_slab_locked(SlabMapping& slab) {
    if (slab.ptr == nullptr) return;
    if (slab.file_bytes <= cfg_.freelist_cap_bytes &&
        freelist_bytes_ + slab.file_bytes <= cfg_.freelist_cap_bytes) {
        freelist_bytes_ += slab.file_bytes;
        free_slabs_.push_back(slab);
        slab = SlabMapping{};
        return;
    }
    destroy_slab_now(slab);
}

// =============================================================================
// Index, LRU & Eviction Helpers (caller holds `mu_`)
// =============================================================================

void Qwen4TieredKvStore::erase_index_locked(const Entry& e) {
    auto it_ex = exact_index_.find(e.key);
    if (it_ex != exact_index_.end() && it_ex->second == e.entry_id) {
        exact_index_.erase(it_ex);
    }
    if (e.tokens.size() >= kBucketPrefixN) {
        auto it_b = prefix_buckets_.find(e.bucket_h);
        if (it_b != prefix_buckets_.end()) {
            auto& vec = it_b->second;
            vec.erase(std::remove(vec.begin(), vec.end(), e.entry_id), vec.end());
            if (vec.empty()) prefix_buckets_.erase(it_b);
        }
    } else {
        short_entries_.erase(std::remove(short_entries_.begin(), short_entries_.end(), e.entry_id),
                             short_entries_.end());
    }
}

void Qwen4TieredKvStore::remove_from_lrus_locked(uint64_t entry_id) {
    auto it_r = ram_lru_pos_.find(entry_id);
    if (it_r != ram_lru_pos_.end()) {
        ram_lru_.erase(it_r->second);
        ram_lru_pos_.erase(it_r);
    }
    auto it_s = ssd_lru_pos_.find(entry_id);
    if (it_s != ssd_lru_pos_.end()) {
        ssd_lru_.erase(it_s->second);
        ssd_lru_pos_.erase(it_s);
    }
}

void Qwen4TieredKvStore::drop_entry_locked(uint64_t entry_id, std::unique_lock<std::mutex>& lk) {
    while (true) {
        auto it = entries_.find(entry_id);
        if (it == entries_.end()) return;
        Entry* e = it->second.get();
        if (e->pin_count > 0) return;  // Cannot drop a pinned entry

        if (e->state == EntryState::Promoting) {
            cv_spill_done_.wait(lk);
            continue;
        }
        if (active_spill_entry_id_ == entry_id) {
            e->cancel_spill.store(1u, std::memory_order_release);
            cv_spill_done_.wait(lk);
            continue;
        }
        if (e->state == EntryState::InRamSpilling) {
            e->cancel_spill.store(1u, std::memory_order_release);
        }

        erase_index_locked(*e);
        remove_from_lrus_locked(entry_id);

        if (e->state == EntryState::InRam || e->state == EntryState::InRamSpilling) {
            if (e->ram_slab.ptr != nullptr) {
                tier1_ram_bytes_ -= e->ram_slab.file_bytes;
                release_shm_slab_locked(e->ram_slab);
            }
            if (tier1_entries_ > 0) tier1_entries_ -= 1;
        } else if (e->state == EntryState::OnSsd) {
            if (e->ssd_slab_id != 0ull) {
                ::unlink(slab_ssd_path(e->ssd_slab_id).c_str());
                e->ssd_slab_id = 0ull;
            }
            tier2_ssd_bytes_ -= e->file_bytes;
            if (tier2_entries_ > 0) tier2_entries_ -= 1;
            tier2_evictions_ += 1;
        }

        e->state = EntryState::Dead;
        entries_.erase(it);
        return;
    }
}

void Qwen4TieredKvStore::ensure_ssd_headroom_locked(uint64_t need_bytes, uint64_t protected_entry_id) {
    if (!ssd_enabled_) return;
    while (tier2_ssd_bytes_ + need_bytes > cfg_.ssd_cap_bytes && !ssd_lru_.empty()) {
        uint64_t victim_id = 0ull;
        for (uint64_t eid : ssd_lru_) {
            if (eid == protected_entry_id) continue;
            auto it = entries_.find(eid);
            if (it == entries_.end()) continue;
            if (it->second->state == EntryState::OnSsd && it->second->pin_count == 0) {
                victim_id = eid;
                break;
            }
        }
        if (victim_id == 0ull) break;
        auto it = entries_.find(victim_id);
        Entry& e = *it->second;
        erase_index_locked(e);
        remove_from_lrus_locked(victim_id);
        if (e.ssd_slab_id != 0ull) {
            ::unlink(slab_ssd_path(e.ssd_slab_id).c_str());
            e.ssd_slab_id = 0ull;
        }
        tier2_ssd_bytes_ -= e.file_bytes;
        if (tier2_entries_ > 0) tier2_entries_ -= 1;
        tier2_evictions_ += 1;
        e.state = EntryState::Dead;
        entries_.erase(it);
    }
}

bool Qwen4TieredKvStore::ensure_ram_headroom_locked(uint64_t need_bytes,
                                                    uint64_t protected_entry_id,
                                                    std::unique_lock<std::mutex>& lk) {
    const uint64_t max_phys_ram = cfg_.ram_cap_bytes + (ssd_enabled_ ? cfg_.spill_headroom_bytes : 0ull);

    auto has_reusable_free_slab = [&](uint64_t want) -> bool {
        if (want == 0ull) return false;
        const uint64_t max_ok = (cfg_.ram_cap_bytes >= (256ull << 20))
                                    ? (want + (want >> 1) + (64ull << 20))
                                    : (want + (want >> 3) + (4ull << 20));
        for (const auto& sl : free_slabs_) {
            if (sl.file_bytes >= want && sl.file_bytes <= max_ok) return true;
        }
        return false;
    };

    // Step 1: Trim freelist slabs if physical `/dev/shm` usage would exceed max_phys_ram (without discarding a reusable match).
    while (!free_slabs_.empty()) {
        const uint64_t extra = has_reusable_free_slab(need_bytes) ? 0ull : need_bytes;
        if (tier1_ram_bytes_ + freelist_bytes_ + extra <= max_phys_ram) break;
        SlabMapping slab = free_slabs_.back();
        free_slabs_.pop_back();
        freelist_bytes_ -= slab.file_bytes;
        destroy_slab_now(slab);
    }

    // Step 2: Demote (async spill to NVMe SSD) or evict LRU `InRam` entries until active non-spilling RAM fits cap.
    while (true) {
        const uint64_t active_ram = (tier1_ram_bytes_ > in_flight_spill_bytes_)
                                        ? (tier1_ram_bytes_ - in_flight_spill_bytes_)
                                        : 0ull;
        if (active_ram + need_bytes <= cfg_.ram_cap_bytes) break;

        uint64_t victim_id = 0ull;
        for (uint64_t eid : ram_lru_) {
            if (eid == protected_entry_id) continue;
            auto it = entries_.find(eid);
            if (it == entries_.end()) continue;
            if (it->second->state == EntryState::InRam && it->second->pin_count == 0) {
                victim_id = eid;
                break;
            }
        }
        if (victim_id == 0ull) break;

        auto it = entries_.find(victim_id);
        Entry* e = it->second.get();
        const bool spill_queue_ok = !cfg_.non_blocking_spill ||
                                    (in_flight_spill_bytes_ + e->ram_slab.file_bytes <= cfg_.spill_headroom_bytes);
        const bool can_spill = ssd_enabled_ && spill_queue_ok &&
                               e->file_bytes >= cfg_.ssd_min_bytes &&
                               e->file_bytes <= cfg_.ssd_cap_bytes;
        if (can_spill) {
            remove_from_lrus_locked(victim_id);
            e->state = EntryState::InRamSpilling;
            e->cancel_spill.store(0u, std::memory_order_release);
            SpillJob job;
            job.entry_id = e->entry_id;
            job.slab_id = e->ram_slab.slab_id;
            job.file_bytes = e->file_bytes;
            job.ram_slab_bytes = e->ram_slab.file_bytes;
            job.src_ptr = e->ram_slab.ptr;
            spill_queue_.push_back(job);
            in_flight_spill_bytes_ += job.ram_slab_bytes;
            cv_flusher_.notify_one();
        } else {
            drop_entry_locked(victim_id, lk);
        }
    }

    // Step 3: Enforce `max_phys_ram` bound.
    // In `non_blocking_spill` mode (production server!), NEVER stall the GPU worker thread on slow/full NVMe I/O!
    // Instead, immediately cancel & drop queued (non-active) spills or cold RAM entries in < 0.1 ms.
    if (cfg_.non_blocking_spill) {
        while (tier1_ram_bytes_ + need_bytes > max_phys_ram && !spill_queue_.empty()) {
            const SpillJob job = spill_queue_.front();
            spill_queue_.pop_front();
            in_flight_spill_bytes_ = (in_flight_spill_bytes_ > job.ram_slab_bytes)
                                         ? (in_flight_spill_bytes_ - job.ram_slab_bytes)
                                         : 0ull;
            if (job.entry_id != protected_entry_id && job.entry_id != active_spill_entry_id_) {
                auto it = entries_.find(job.entry_id);
                if (it != entries_.end() && it->second->pin_count == 0 &&
                    it->second->state == EntryState::InRamSpilling) {
                    drop_entry_locked(job.entry_id, lk);
                }
            }
        }
        while (tier1_ram_bytes_ + need_bytes > max_phys_ram) {
            uint64_t victim_id = 0ull;
            for (uint64_t eid : ram_lru_) {
                if (eid == protected_entry_id) continue;
                auto it = entries_.find(eid);
                if (it != entries_.end() && it->second->state == EntryState::InRam && it->second->pin_count == 0) {
                    victim_id = eid;
                    break;
                }
            }
            if (victim_id == 0ull) break;
            drop_entry_locked(victim_id, lk);
        }
    } else {
        while (in_flight_spill_bytes_ > 0 &&
               tier1_ram_bytes_ + need_bytes > max_phys_ram &&
               !stop_flusher_) {
            cv_spill_done_.wait(lk);
        }
    }

    // Trim freelist again after spills/drops may have returned slabs to freelist.
    while (!free_slabs_.empty()) {
        const uint64_t extra = has_reusable_free_slab(need_bytes) ? 0ull : need_bytes;
        if (tier1_ram_bytes_ + freelist_bytes_ + extra <= max_phys_ram) break;
        SlabMapping slab = free_slabs_.back();
        free_slabs_.pop_back();
        freelist_bytes_ -= slab.file_bytes;
        destroy_slab_now(slab);
    }

    return (!cfg_.non_blocking_spill) || (tier1_ram_bytes_ + need_bytes <= max_phys_ram);
}

void Qwen4TieredKvStore::unpin_entry(uint64_t entry_id) noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = entries_.find(entry_id);
    if (it == entries_.end()) return;
    if (it->second->pin_count > 0) {
        it->second->pin_count -= 1;
    }
}

// =============================================================================
// O_DIRECT NVMe SSD I/O & Background Flusher Thread
// =============================================================================

bool Qwen4TieredKvStore::write_ssd_file_odirect(const std::string& dst_path,
                                                const void* src_ptr,
                                                uint64_t file_bytes,
                                                const std::atomic<uint32_t>& cancel_flag,
                                                bool& out_cancelled) {
    out_cancelled = false;
    const bool try_direct = (ssd_o_direct_active_.load(std::memory_order_relaxed) != 0u) &&
                            ((file_bytes & (kPageAlign - 1ull)) == 0ull) &&
                            ((reinterpret_cast<uintptr_t>(src_ptr) & (kPageAlign - 1ull)) == 0ull);
    int flags = O_CREAT | O_WRONLY | O_TRUNC | (try_direct ? O_DIRECT : 0);
    int fd = ::open(dst_path.c_str(), flags, 0600);
    bool direct_used = try_direct;
    if (fd < 0 && try_direct) {
        direct_used = false;
        fd = ::open(dst_path.c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0600);
    }
    if (fd < 0) return false;

    const auto* base = static_cast<const uint8_t*>(src_ptr);
    bool ok = true;

    // Parallel QD=4 O_DIRECT pwrite for slabs >= 32 MiB (~2.6+ GiB/s NVMe write!)
    if (direct_used && file_bytes >= (32ull << 20)) {
        constexpr int kThr = 4;
        constexpr size_t kChunk = 16ull << 20;
        const uint64_t slice = round_up_4k((file_bytes + kThr - 1) / kThr);
        std::atomic<bool> any_err{false};
        std::atomic<bool> any_cancel{false};
        std::vector<std::thread> ts;
        ts.reserve(kThr);
        for (int t = 0; t < kThr; ++t) {
            const uint64_t start = uint64_t(t) * slice;
            if (start >= file_bytes) break;
            const uint64_t end = std::min<uint64_t>(start + slice, file_bytes);
            ts.emplace_back([&, start, end]() {
                uint64_t off = start;
                while (off < end) {
                    if (cancel_flag.load(std::memory_order_acquire) != 0u) {
                        any_cancel.store(true, std::memory_order_relaxed);
                        return;
                    }
                    if (any_err.load(std::memory_order_relaxed)) return;
                    const size_t chunk = static_cast<size_t>(std::min<uint64_t>(kChunk, end - off));
                    const ssize_t n = ::pwrite(fd, base + off, chunk, static_cast<off_t>(off));
                    if (n < 0) {
                        if (errno == EINTR) continue;
                        any_err.store(true, std::memory_order_relaxed);
                        return;
                    }
                    if (n == 0) {
                        any_err.store(true, std::memory_order_relaxed);
                        return;
                    }
                    off += static_cast<uint64_t>(n);
                }
            });
        }
        for (auto& th : ts) th.join();
        out_cancelled = any_cancel.load(std::memory_order_relaxed);
        ok = !any_err.load(std::memory_order_relaxed) && !out_cancelled;
        ::close(fd);
        return ok;
    }

    uint64_t off = 0ull;
    while (off < file_bytes) {
        if (cancel_flag.load(std::memory_order_acquire) != 0u) {
            out_cancelled = true;
            ok = false;
            break;
        }
        const size_t chunk = static_cast<size_t>(std::min<uint64_t>(kDirectIoChunk, file_bytes - off));
        const ssize_t n = ::pwrite(fd, base + off, chunk, static_cast<off_t>(off));
        if (n < 0) {
            if (errno == EINTR) continue;
            if (direct_used && errno == EINVAL) {
                // Retry transparently without O_DIRECT if filesystem rejected alignment
                ::close(fd);
                direct_used = false;
                ssd_o_direct_active_.store(0u, std::memory_order_relaxed);
                fd = ::open(dst_path.c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0600);
                if (fd < 0) return false;
                off = 0ull;
                continue;
            }
            ok = false;
            break;
        }
        if (n == 0) {
            ok = false;
            break;
        }
        off += static_cast<uint64_t>(n);
    }
    if (!direct_used && ok) {
        ::posix_fadvise(fd, 0, static_cast<off_t>(file_bytes), POSIX_FADV_DONTNEED);
    }
    ::close(fd);
    return ok && !out_cancelled;
}

bool Qwen4TieredKvStore::read_ssd_file_odirect(const std::string& src_path, void* dst_ptr, uint64_t file_bytes) {
    const bool try_direct = (ssd_o_direct_active_.load(std::memory_order_relaxed) != 0u) &&
                            ((file_bytes & (kPageAlign - 1ull)) == 0ull) &&
                            ((reinterpret_cast<uintptr_t>(dst_ptr) & (kPageAlign - 1ull)) == 0ull);
    int flags = O_RDONLY | (try_direct ? O_DIRECT : 0);
    int fd = ::open(src_path.c_str(), flags);
    bool direct_used = try_direct;
    if (fd < 0 && try_direct) {
        direct_used = false;
        fd = ::open(src_path.c_str(), O_RDONLY);
    }
    if (fd < 0) return false;

    auto* base = static_cast<uint8_t*>(dst_ptr);
    bool ok = true;

    // Parallel QD=4 O_DIRECT pread for slabs >= 32 MiB (~3.1+ GiB/s NVMe read!)
    if (direct_used && file_bytes >= (32ull << 20)) {
        constexpr int kThr = 4;
        constexpr size_t kChunk = 16ull << 20;
        const uint64_t slice = round_up_4k((file_bytes + kThr - 1) / kThr);
        std::atomic<bool> any_err{false};
        std::vector<std::thread> ts;
        ts.reserve(kThr);
        for (int t = 0; t < kThr; ++t) {
            const uint64_t start = uint64_t(t) * slice;
            if (start >= file_bytes) break;
            const uint64_t end = std::min<uint64_t>(start + slice, file_bytes);
            ts.emplace_back([&, start, end]() {
                uint64_t off = start;
                while (off < end) {
                    if (any_err.load(std::memory_order_relaxed)) return;
                    const size_t chunk = static_cast<size_t>(std::min<uint64_t>(kChunk, end - off));
                    const ssize_t n = ::pread(fd, base + off, chunk, static_cast<off_t>(off));
                    if (n < 0) {
                        if (errno == EINTR) continue;
                        any_err.store(true, std::memory_order_relaxed);
                        return;
                    }
                    if (n == 0) {
                        any_err.store(true, std::memory_order_relaxed);
                        return;
                    }
                    off += static_cast<uint64_t>(n);
                }
            });
        }
        for (auto& th : ts) th.join();
        ok = !any_err.load(std::memory_order_relaxed);
        ::close(fd);
        return ok;
    }

    uint64_t off = 0ull;
    while (off < file_bytes) {
        const size_t chunk = static_cast<size_t>(std::min<uint64_t>(kDirectIoChunk, file_bytes - off));
        const ssize_t n = ::pread(fd, base + off, chunk, static_cast<off_t>(off));
        if (n < 0) {
            if (errno == EINTR) continue;
            if (direct_used && errno == EINVAL) {
                ::close(fd);
                direct_used = false;
                ssd_o_direct_active_.store(0u, std::memory_order_relaxed);
                fd = ::open(src_path.c_str(), O_RDONLY);
                if (fd < 0) return false;
                off = 0ull;
                continue;
            }
            ok = false;
            break;
        }
        if (n == 0) {
            ok = false;
            break;
        }
        off += static_cast<uint64_t>(n);
    }
    if (!direct_used && ok) {
        ::posix_fadvise(fd, 0, static_cast<off_t>(file_bytes), POSIX_FADV_DONTNEED);
    }
    ::close(fd);
    return ok;
}

void Qwen4TieredKvStore::flusher_loop() {
    std::unique_lock<std::mutex> lk(mu_);
    while (true) {
        cv_flusher_.wait(lk, [&]() { return stop_flusher_ || !spill_queue_.empty(); });
        if (stop_flusher_ && spill_queue_.empty()) break;
        if (spill_queue_.empty()) continue;

        const SpillJob job = spill_queue_.front();
        spill_queue_.pop_front();

        auto it = entries_.find(job.entry_id);
        if (stop_flusher_ ||
            it == entries_.end() ||
            it->second->state != EntryState::InRamSpilling ||
            it->second->ram_slab.slab_id != job.slab_id ||
            it->second->cancel_spill.load(std::memory_order_acquire) != 0u) {
            in_flight_spill_bytes_ = (in_flight_spill_bytes_ > job.ram_slab_bytes)
                                         ? (in_flight_spill_bytes_ - job.ram_slab_bytes)
                                         : 0ull;
            cv_spill_done_.notify_all();
            continue;
        }

        Entry* e = it->second.get();
        const uint64_t ram_slab_bytes = job.ram_slab_bytes;
        const std::string dst_path = slab_ssd_path(job.slab_id);
        const std::string tmp_path = dst_path + ".tmp";
        active_spill_entry_id_ = job.entry_id;

        lk.unlock();

        bool cancelled = false;
        const bool write_ok = write_ssd_file_odirect(tmp_path, job.src_ptr, job.file_bytes,
                                                     e->cancel_spill, cancelled);
        bool published = false;
        if (write_ok && !cancelled) {
            if (::rename(tmp_path.c_str(), dst_path.c_str()) == 0) {
                published = true;
            } else {
                ::unlink(tmp_path.c_str());
            }
        } else {
            ::unlink(tmp_path.c_str());
        }

        lk.lock();
        active_spill_entry_id_ = 0ull;
        in_flight_spill_bytes_ = (in_flight_spill_bytes_ > ram_slab_bytes)
                                     ? (in_flight_spill_bytes_ - ram_slab_bytes)
                                     : 0ull;

        auto it2 = entries_.find(job.entry_id);
        const bool still_spilling = (it2 != entries_.end()) &&
                                    (it2->second->state == EntryState::InRamSpilling) &&
                                    (it2->second->ram_slab.slab_id == job.slab_id) &&
                                    (it2->second->pin_count == 0u) &&
                                    (it2->second->cancel_spill.load(std::memory_order_acquire) == 0u);

        if (published && still_spilling && !stop_flusher_) {
            Entry& ent = *it2->second;
            ent.state = EntryState::OnSsd;
            ent.ssd_slab_id = job.slab_id;
            tier1_ram_bytes_ = (tier1_ram_bytes_ > ent.ram_slab.file_bytes)
                                   ? (tier1_ram_bytes_ - ent.ram_slab.file_bytes)
                                   : 0ull;
            if (tier1_entries_ > 0) tier1_entries_ -= 1;
            release_shm_slab_locked(ent.ram_slab);

            tier2_ssd_bytes_ += ent.file_bytes;
            tier2_entries_ += 1;
            tier2_spills_ += 1;
            ssd_lru_.push_back(ent.entry_id);
            ssd_lru_pos_[ent.entry_id] = std::prev(ssd_lru_.end());
            ensure_ssd_headroom_locked(0ull, ent.entry_id);
        } else {
            if (published) {
                ::unlink(dst_path.c_str());
            }
            if (it2 != entries_.end() && it2->second->state == EntryState::InRamSpilling) {
                if (!write_ok && !cancelled) {
                    tier2_io_errors_ += 1;
                }
                // Restore back into `InRam` LRU (oldest position if IO failed)
                Entry& ent = *it2->second;
                ent.state = EntryState::InRam;
                if (ram_lru_pos_.find(ent.entry_id) == ram_lru_pos_.end()) {
                    ram_lru_.push_front(ent.entry_id);
                    ram_lru_pos_[ent.entry_id] = ram_lru_.begin();
                }
            }
        }
        cv_spill_done_.notify_all();
    }
}

// =============================================================================
// Public API: save / has_exact / find_longest_prefix / acquire_for_restore / evict
// =============================================================================

bool Qwen4TieredKvStore::save(std::span<const int32_t> tokens,
                              uint64_t need_bytes,
                              const ExportFn& export_fn,
                              bool overwrite,
                              bool* out_used_nt,
                              const std::atomic<bool>* abort_flag) {
    if (out_used_nt) *out_used_nt = false;
    if (tokens.empty() || need_bytes == 0ull || !export_fn || cfg_.ram_cap_bytes == 0ull) {
        return false;
    }
    if (abort_flag && abort_flag->load(std::memory_order_acquire)) {
        return false;
    }

    const uint64_t file_bytes = std::max<uint64_t>(kPageAlign, round_up_4k(need_bytes));
    if (file_bytes > cfg_.ram_cap_bytes) {
        // Entry larger than entire Tier-1 RAM cap: cannot stage in Tier-1 RAM.
        return false;
    }

    Key128 key{};
    q4_hash_tokens_128(tokens.data(), tokens.size(), key.lo, key.hi);

    SlabMapping slab{};
    {
        std::unique_lock<std::mutex> lk(mu_);
        auto it_ex = exact_index_.find(key);
        if (it_ex != exact_index_.end()) {
            auto it_e = entries_.find(it_ex->second);
            if (it_e != entries_.end() &&
                it_e->second->tokens.size() == tokens.size() &&
                std::memcmp(it_e->second->tokens.data(), tokens.data(), tokens.size() * sizeof(int32_t)) == 0) {
                if (!overwrite) {
                    // Touch LRU without re-exporting!
                    if (it_e->second->state == EntryState::InRam) {
                        auto it_p = ram_lru_pos_.find(it_e->first);
                        if (it_p != ram_lru_pos_.end()) {
                            ram_lru_.splice(ram_lru_.end(), ram_lru_, it_p->second);
                        }
                    }
                    return false;
                }
                if (it_e->second->pin_count == 0) {
                    drop_entry_locked(it_e->first, lk);
                } else {
                    return false;
                }
            }
        }

        if (!ensure_ram_headroom_locked(file_bytes, 0ull, lk)) return false;
        slab = acquire_shm_slab_locked(file_bytes);
        if (slab.ptr == nullptr) return false;
        // Reserve physical RAM accounting while unlocked export runs
        tier1_ram_bytes_ += slab.file_bytes;
    }

    const bool use_nt = (need_bytes >= cfg_.nt_threshold_bytes);
    if (out_used_nt) *out_used_nt = use_nt;

    // Parallel pre-fault brand-new slabs BEFORE MOVNTDQ export (0 ms on recycled freelist slabs; preemptible if abort_flag set!)
    if (!slab.prefaulted) {
        if (!prefault_shm_slab(slab.ptr, file_bytes, abort_flag)) {
            std::lock_guard<std::mutex> lk(mu_);
            tier1_ram_bytes_ = (tier1_ram_bytes_ > slab.file_bytes) ? (tier1_ram_bytes_ - slab.file_bytes) : 0ull;
            release_shm_slab_locked(slab);
            return false;
        }
        slab.prefaulted = true;
    }
    if (abort_flag && abort_flag->load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(mu_);
        tier1_ram_bytes_ = (tier1_ram_bytes_ > slab.file_bytes) ? (tier1_ram_bytes_ - slab.file_bytes) : 0ull;
        release_shm_slab_locked(slab);
        return false;
    }

    uint64_t written = 0ull;
    try {
        written = export_fn(slab.ptr, slab.file_bytes, use_nt);
    } catch (...) {
        written = 0ull;
    }

    if (written != need_bytes) {
        std::lock_guard<std::mutex> lk(mu_);
        tier1_ram_bytes_ = (tier1_ram_bytes_ > slab.file_bytes) ? (tier1_ram_bytes_ - slab.file_bytes) : 0ull;
        release_shm_slab_locked(slab);
        return false;
    }

    // Zero-pad tail to 4K alignment for clean deterministic O_DIRECT writes
    if (file_bytes > need_bytes) {
        std::memset(static_cast<uint8_t*>(slab.ptr) + need_bytes, 0, file_bytes - need_bytes);
    }

    Q4KvBlobHeader hdr{};
    std::string herr;
    if (need_bytes >= sizeof(Q4KvBlobHeader)) {
        if (!verify_q4kv_blob_header(slab.ptr, need_bytes, hdr, herr)) {
            std::fprintf(stderr, "[kv_store] ERROR: exported blob failed header verification: %s\n", herr.c_str());
            std::lock_guard<std::mutex> lk(mu_);
            tier1_ram_bytes_ = (tier1_ram_bytes_ > slab.file_bytes) ? (tier1_ram_bytes_ - slab.file_bytes) : 0ull;
            release_shm_slab_locked(slab);
            return false;
        }
    }

    {
        std::unique_lock<std::mutex> lk(mu_);
        // Re-check race against concurrent save with identical key
        auto it_ex = exact_index_.find(key);
        if (it_ex != exact_index_.end()) {
            auto it_e = entries_.find(it_ex->second);
            if (it_e != entries_.end() &&
                it_e->second->tokens.size() == tokens.size() &&
                std::memcmp(it_e->second->tokens.data(), tokens.data(), tokens.size() * sizeof(int32_t)) == 0) {
                if (!overwrite || it_e->second->pin_count > 0) {
                    tier1_ram_bytes_ = (tier1_ram_bytes_ > slab.file_bytes) ? (tier1_ram_bytes_ - slab.file_bytes) : 0ull;
                    release_shm_slab_locked(slab);
                    return false;
                }
                drop_entry_locked(it_e->first, lk);
            }
        }

        auto ent = std::make_unique<Entry>();
        ent->entry_id = next_entry_id_++;
        ent->key = key;
        ent->tokens.assign(tokens.begin(), tokens.end());
        ent->bucket_h = (ent->tokens.size() >= kBucketPrefixN)
                            ? hash_bucket_prefix(ent->tokens.data(), kBucketPrefixN)
                            : 0ull;
        ent->state = EntryState::InRam;
        ent->blob_bytes = need_bytes;
        ent->file_bytes = file_bytes;
        ent->ram_slab = slab;
        ent->hdr = hdr;

        const uint64_t eid = ent->entry_id;
        exact_index_[key] = eid;
        if (ent->tokens.size() >= kBucketPrefixN) {
            prefix_buckets_[ent->bucket_h].push_back(eid);
        } else {
            short_entries_.push_back(eid);
        }
        ram_lru_.push_back(eid);
        ram_lru_pos_[eid] = std::prev(ram_lru_.end());
        entries_.emplace(eid, std::move(ent));
        tier1_entries_ += 1;
        if (use_nt) nt_stream_bytes_ += need_bytes;
    }

    return true;
}

bool Qwen4TieredKvStore::has_exact(std::span<const int32_t> tokens) const {
    if (tokens.empty()) return false;
    Key128 key{};
    q4_hash_tokens_128(tokens.data(), tokens.size(), key.lo, key.hi);
    std::lock_guard<std::mutex> lk(mu_);
    auto it_ex = exact_index_.find(key);
    if (it_ex == exact_index_.end()) return false;
    auto it_e = entries_.find(it_ex->second);
    if (it_e == entries_.end() || it_e->second->state == EntryState::Dead) return false;
    const auto& t = it_e->second->tokens;
    return t.size() == tokens.size() &&
           std::memcmp(t.data(), tokens.data(), tokens.size() * sizeof(int32_t)) == 0;
}

Qwen4PrefixMatch Qwen4TieredKvStore::find_longest_prefix(std::span<const int32_t> prompt_ids,
                                                         size_t max_prefix_len) const {
    Qwen4PrefixMatch best{};
    if (prompt_ids.size() <= 1) return best;
    const size_t limit = (max_prefix_len > 0 && max_prefix_len < prompt_ids.size())
                             ? max_prefix_len
                             : (prompt_ids.size() - 1);
    if (limit == 0) return best;

    std::lock_guard<std::mutex> lk(mu_);

    auto consider = [&](uint64_t eid) {
        auto it = entries_.find(eid);
        if (it == entries_.end()) return;
        const Entry& e = *it->second;
        if (e.state == EntryState::Dead) return;
        const size_t len = e.tokens.size();
        if (len == 0 || len > limit || len <= best.prefix_len) return;
        // Fast 3-point rejection before full exact memcmp
        if (e.tokens[0] != prompt_ids[0] ||
            e.tokens[len >> 1] != prompt_ids[len >> 1] ||
            e.tokens[len - 1] != prompt_ids[len - 1]) {
            return;
        }
        if (std::memcmp(e.tokens.data(), prompt_ids.data(), len * sizeof(int32_t)) != 0) {
            return;
        }
        best.found = true;
        best.entry_id = e.entry_id;
        best.prefix_len = len;
        best.blob_bytes = e.blob_bytes;
        best.on_ssd = (e.state == EntryState::OnSsd || e.state == EntryState::Promoting);
        best.has_dflash2 = ((e.hdr.flags & kQ4KvFlagDFlash2) != 0u);
        best.has_mtp = ((e.hdr.flags & kQ4KvFlagMtpKv) != 0u);
        best.mtp_expected_next_tok = e.hdr.mtp_expected_next_tok;
    };

    if (prompt_ids.size() >= kBucketPrefixN) {
        const uint64_t bh = hash_bucket_prefix(prompt_ids.data(), kBucketPrefixN);
        auto it_b = prefix_buckets_.find(bh);
        if (it_b != prefix_buckets_.end()) {
            for (uint64_t eid : it_b->second) {
                consider(eid);
            }
        }
    }
    if (best.prefix_len < kBucketPrefixN) {
        for (uint64_t eid : short_entries_) {
            consider(eid);
        }
    }
    return best;
}

Qwen4TieredKvStore::PinnedReadView Qwen4TieredKvStore::acquire_for_restore(uint64_t entry_id) {
    PinnedReadView view{};
    if (entry_id == 0ull) return view;

    std::unique_lock<std::mutex> lk(mu_);
    while (true) {
        auto it = entries_.find(entry_id);
        if (it == entries_.end()) return view;
        Entry* e = it->second.get();

        if (e->state == EntryState::Dead) return view;

        if (e->state == EntryState::Promoting) {
            cv_spill_done_.wait(lk);
            continue;
        }

        // Fast path 1: Already in Tier-1 RAM -> 0 ms zero-copy pin!
        if (e->state == EntryState::InRam) {
            e->pin_count += 1;
            tier1_hits_ += 1;
            auto it_p = ram_lru_pos_.find(entry_id);
            if (it_p != ram_lru_pos_.end()) {
                ram_lru_.splice(ram_lru_.end(), ram_lru_, it_p->second);
            }
            view.owner_ = this;
            view.entry_id_ = e->entry_id;
            view.data_ = static_cast<const uint8_t*>(e->ram_slab.ptr);
            view.blob_bytes_ = e->blob_bytes;
            view.file_bytes_ = e->file_bytes;
            view.promoted_from_ssd_ = false;
            view.promote_ms_ = 0.0;
            view.hdr_ = e->hdr;
            return view;
        }

        // Fast path 2: Currently spilling to NVMe -> cancel spill immediately -> 0 ms RAM hit!
        if (e->state == EntryState::InRamSpilling) {
            e->cancel_spill.store(1u, std::memory_order_release);
            e->state = EntryState::InRam;
            e->pin_count += 1;
            tier1_hits_ += 1;
            if (ram_lru_pos_.find(entry_id) == ram_lru_pos_.end()) {
                ram_lru_.push_back(entry_id);
                ram_lru_pos_[entry_id] = std::prev(ram_lru_.end());
            }
            view.owner_ = this;
            view.entry_id_ = e->entry_id;
            view.data_ = static_cast<const uint8_t*>(e->ram_slab.ptr);
            view.blob_bytes_ = e->blob_bytes;
            view.file_bytes_ = e->file_bytes;
            view.promoted_from_ssd_ = false;
            view.promote_ms_ = 0.0;
            view.hdr_ = e->hdr;
            return view;
        }

        // Tier-2 path: On NVMe SSD -> promote via O_DIRECT pread into Tier-1 RAM!
        if (e->state == EntryState::OnSsd) {
            const uint64_t file_bytes = e->file_bytes;
            const uint64_t ssd_slab_id = e->ssd_slab_id;
            const std::string src_path = slab_ssd_path(ssd_slab_id);

            remove_from_lrus_locked(entry_id);
            e->state = EntryState::Promoting;
            e->pin_count += 1;  // Keep entry alive during unlocked pread

            ensure_ram_headroom_locked(file_bytes, entry_id, lk);
            SlabMapping slab = acquire_shm_slab_locked(file_bytes);
            if (slab.ptr == nullptr) {
                e->pin_count -= 1;
                e->state = EntryState::OnSsd;
                ssd_lru_.push_back(entry_id);
                ssd_lru_pos_[entry_id] = std::prev(ssd_lru_.end());
                cv_spill_done_.notify_all();
                return view;
            }
            tier1_ram_bytes_ += slab.file_bytes;

            lk.unlock();

            const auto t0 = std::chrono::steady_clock::now();
            // Parallel pre-fault brand-new `/dev/shm` slab BEFORE QD=4 O_DIRECT pread (0 ms on recycled slabs!)
            if (!slab.prefaulted) {
                prefault_shm_slab(slab.ptr, file_bytes);
                slab.prefaulted = true;
            }
            const bool read_ok = read_ssd_file_odirect(src_path, slab.ptr, file_bytes);
            const auto t1 = std::chrono::steady_clock::now();
            const double promote_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

            Q4KvBlobHeader verified_hdr{};
            std::string herr;
            bool hdr_ok = read_ok;
            if (hdr_ok && e->blob_bytes >= sizeof(Q4KvBlobHeader)) {
                hdr_ok = verify_q4kv_blob_header(slab.ptr, e->blob_bytes, verified_hdr, herr);
            }

            lk.lock();

            if (!hdr_ok) {
                tier2_io_errors_ += 1;
                tier1_ram_bytes_ = (tier1_ram_bytes_ > slab.file_bytes) ? (tier1_ram_bytes_ - slab.file_bytes) : 0ull;
                release_shm_slab_locked(slab);
                // Entry on SSD is corrupt or missing: remove permanently
                ::unlink(src_path.c_str());
                erase_index_locked(*e);
                tier2_ssd_bytes_ = (tier2_ssd_bytes_ > e->file_bytes) ? (tier2_ssd_bytes_ - e->file_bytes) : 0ull;
                if (tier2_entries_ > 0) tier2_entries_ -= 1;
                e->ssd_slab_id = 0ull;
                e->pin_count -= 1;
                e->state = EntryState::Dead;
                entries_.erase(entry_id);
                cv_spill_done_.notify_all();
                return view;
            }

            // Success! Unlink SSD copy, transition entry to Tier-1 `InRam` (still pinned for caller).
            ::unlink(src_path.c_str());
            tier2_ssd_bytes_ = (tier2_ssd_bytes_ > e->file_bytes) ? (tier2_ssd_bytes_ - e->file_bytes) : 0ull;
            if (tier2_entries_ > 0) tier2_entries_ -= 1;
            e->ssd_slab_id = 0ull;
            e->ram_slab = slab;
            if (e->blob_bytes >= sizeof(Q4KvBlobHeader)) e->hdr = verified_hdr;
            e->state = EntryState::InRam;
            tier1_entries_ += 1;
            tier2_promotes_ += 1;
            tier2_hits_ += 1;
            ram_lru_.push_back(entry_id);
            ram_lru_pos_[entry_id] = std::prev(ram_lru_.end());
            cv_spill_done_.notify_all();

            view.owner_ = this;
            view.entry_id_ = e->entry_id;
            view.data_ = static_cast<const uint8_t*>(e->ram_slab.ptr);
            view.blob_bytes_ = e->blob_bytes;
            view.file_bytes_ = e->file_bytes;
            view.promoted_from_ssd_ = true;
            view.promote_ms_ = promote_ms;
            view.hdr_ = e->hdr;
            return view;
        }
    }
}

void Qwen4TieredKvStore::record_restore_ms(double ms) noexcept {
    last_restore_ms_.store(ms, std::memory_order_relaxed);
}

bool Qwen4TieredKvStore::evict(uint64_t entry_id) {
    std::unique_lock<std::mutex> lk(mu_);
    auto it = entries_.find(entry_id);
    if (it == entries_.end() || it->second->pin_count > 0) return false;
    drop_entry_locked(entry_id, lk);
    return entries_.find(entry_id) == entries_.end();
}

void Qwen4TieredKvStore::flush_pending_spills() {
    std::unique_lock<std::mutex> lk(mu_);
    cv_spill_done_.wait(lk, [&]() {
        return stop_flusher_ || (spill_queue_.empty() && active_spill_entry_id_ == 0ull);
    });
}

Qwen4KvStoreStats Qwen4TieredKvStore::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    Qwen4KvStoreStats st{};
    st.tier1_ram_bytes = tier1_ram_bytes_;
    st.tier1_ram_cap_bytes = cfg_.ram_cap_bytes;
    st.tier1_entries = tier1_entries_;
    st.tier1_freelist_bytes = freelist_bytes_;
    st.tier1_hits = tier1_hits_;
    st.tier2_ssd_bytes = tier2_ssd_bytes_;
    st.tier2_ssd_cap_bytes = ssd_enabled_ ? cfg_.ssd_cap_bytes : 0ull;
    st.tier2_entries = tier2_entries_;
    st.tier2_spills = tier2_spills_;
    st.tier2_promotes = tier2_promotes_;
    st.tier2_hits = tier2_hits_;
    st.tier2_evictions = tier2_evictions_;
    st.tier2_io_errors = tier2_io_errors_;
    st.nt_stream_bytes = nt_stream_bytes_;
    st.ssd_o_direct_active = ssd_o_direct_active_.load(std::memory_order_relaxed);
    st.last_restore_ms = last_restore_ms_.load(std::memory_order_relaxed);
    return st;
}

}  // namespace qwen4_direct
