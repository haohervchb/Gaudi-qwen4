// SPDX-License-Identifier: Apache-2.0
// DSv4.1-Style Tiered Host-RAM (MOVNTDQ /dev/shm) + Async O_DIRECT NVMe SSD Prefix KV Store for Qwen4-35B-A3B-FP8.
//
// Architecture (100% Pure-CPU POSIX + AVX-512/AVX2/SSE2, zero Synapse dependency):
//   - Binary Blob Format (`Q4KV0001`, 128B header + 4096B-aligned payload):
//       Stores exact Qwen4 slot state at committed token length L:
//         10x QSA K/V [0..L), 10x QSA comp_k [0..L/4), 10x QSA raw_k tail [L&~3..L),
//         30x GDN rec (F32 60 MiB OR BF16 30 MiB), 30x GDN conv, 1x PLE conv + PLE host ctx,
//         optional DFlash2 SWA-2048 context KV (<= 10 MiB), optional MTP KV.
//   - Tier 1 (Host RAM in `/dev/shm/qwen4_kv_<ns>/`, default 64 GiB):
//       Uses non-temporal streaming stores (`VMOVNTDQ`/`MOVNTDQ`) for blobs >= 4 MiB so cold multi-GB KV saves
//       NEVER evict the hot 19.07 GiB Host-RAM PLE n-gram table from CPU caches. Reuses a freelist of `/dev/shm`
//       slabs to avoid repeated ftruncate/page-fault stalls.
//   - Tier 2 (Ephemeral O_DIRECT NVMe SSD in `<ssd_dir>/qwen4_kv_<ns>/`, default 128 GiB):
//       Background flusher thread asynchronously demotes LRU Tier-1 slabs >= 8 MiB via O_DIRECT pwrite in 64 MiB
//       aligned chunks (0 bytes Linux page-cache pollution!) and frees the `/dev/shm` slab. On a Tier-2 hit,
//       promotes via O_DIRECT pread (~3-5 GB/s) into Tier-1 RAM (or cancels any in-flight spill for 0 ms hit!).
//   - Crash-safe: writes `owner.pid`, sweeps dead-PID stale `qwen4_kv_*` dirs on startup, unlinks on shutdown.
//   - Exact Longest-Prefix Index: finds exact longest strict prefix `0 < L_hit < prompt_ids.size()` in < 50 us.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace qwen4_direct {

// =============================================================================
// Q4KV0001 Binary Snapshot Blob Header (128 bytes; payload starts at offset 4096)
// =============================================================================

inline constexpr uint64_t kQ4KvMagic           = 0x31303030564B3451ull;  // "Q4KV0001"
inline constexpr uint32_t kQ4KvVersion         = 1u;
inline constexpr uint64_t kQ4KvHeaderRegion    = 4096ull;                // 4 KiB aligned for O_DIRECT & MOVNTDQ

inline constexpr uint32_t kQ4KvFlagGdnBf16     = 1u << 0;  // GDN rec stored as BF16 (30 MiB) instead of F32 (60 MiB)
inline constexpr uint32_t kQ4KvFlagDFlash2     = 1u << 1;  // DFlash2 SWA-2048 KV payload included at `dflash_off`
inline constexpr uint32_t kQ4KvFlagMtpKv       = 1u << 2;  // MTP QSA KV + cur_mh payload included at `mtp_off`
inline constexpr uint32_t kQ4KvFlagMockBlob    = 1u << 3;  // Lightweight mock snapshot (pure-CPU --mock mode)
inline constexpr uint32_t kQ4KvFlagFp8Kv       = 1u << 4;  // QSA K/V (& MTP K/V) stored as Direct Zero-Scale FP8 (1B/elem)

struct alignas(64) Q4KvBlobHeader {
    uint64_t magic                 = kQ4KvMagic;
    uint32_t version               = kQ4KvVersion;
    uint32_t flags                 = 0u;
    uint32_t pos                   = 0u;   // exact committed token count L
    uint32_t n_comp                = 0u;   // L / 4
    uint32_t raw_tail              = 0u;   // L & 3
    uint32_t dflash_ctx_len        = 0u;   // DFlash2 logical ctx_len (0 iff !(flags & kQ4KvFlagDFlash2))
    uint32_t mtp_kv_pos            = 0u;   // MTP kv_pos (0 iff !(flags & kQ4KvFlagMtpKv))
    int32_t  mtp_expected_next_tok = -1;
    int32_t  ple_ctx0              = 248044;
    int32_t  ple_ctx1              = 248044;
    uint64_t payload_bytes         = 0ull; // logical bytes after 4096B header region
    uint64_t total_bytes           = 0ull; // 4096 + payload_bytes (unpadded logical blob size)
    uint64_t token_hash_lo         = 0ull; // 128-bit fingerprint of tokens[0..pos)
    uint64_t token_hash_hi         = 0ull;
    uint64_t dflash_off            = 0ull; // offset of DFlash2 KV section from byte 0 (4096B aligned)
    uint64_t dflash_bytes          = 0ull; // byte size of DFlash2 KV section
    uint64_t mtp_off               = 0ull; // offset of MTP KV section from byte 0 (4096B aligned)
    uint64_t mtp_bytes             = 0ull; // byte size of MTP KV section
    uint64_t reserved[2]           = {0ull, 0ull};
};
static_assert(sizeof(Q4KvBlobHeader) == 128, "Q4KvBlobHeader must be 128 bytes");

// Verify a Q4KV0001 blob header in memory (magic, version, total_bytes <= buf_bytes, section bounds).
bool verify_q4kv_blob_header(const void* buf, uint64_t buf_bytes, Q4KvBlobHeader& out_hdr, std::string& out_err) noexcept;

// Fast deterministic 128-bit fingerprint of a token sequence.
void q4_hash_tokens_128(const int32_t* tokens, size_t n, uint64_t& out_lo, uint64_t& out_hi) noexcept;

// Runtime-dispatched non-temporal streaming memcpy (AVX-512 VMOVNTDQ / AVX2 / SSE2 MOVNTDQ + sfence).
void q4_nt_stream_memcpy(void* dst, const void* src, size_t bytes) noexcept;

// =============================================================================
// Tiered RAM + NVMe SSD Prefix KV Store (`Qwen4TieredKvStore`)
// =============================================================================

struct Qwen4KvStoreConfig {
    std::string session_ns;                              // Unique namespace (auto-generated pid+ts if empty)
    std::string shm_root            = "/dev/shm";        // Tier-1 volatile RAM mount
    uint64_t    ram_cap_bytes       = 64ull << 30;       // Tier-1 RAM cap (default 64 GiB)
    uint64_t    freelist_cap_bytes  = 8ull << 30;        // Max recycled `/dev/shm` freelist bytes
    uint64_t    nt_threshold_bytes  = 4ull << 20;        // Use MOVNTDQ streaming writes for blobs >= 4 MiB
    std::string ssd_dir             = "";                // Tier-2 NVMe root (empty = disabled)
    uint64_t    ssd_cap_bytes       = 0ull;              // Tier-2 NVMe cap (0 = disabled unless configured)
    uint64_t    ssd_min_bytes       = 8ull << 20;        // Min slab size eligible for SSD spill (default 8 MiB)
    uint64_t    spill_headroom_bytes = 16ull << 30;      // Max async in-flight spilling RAM bytes before backpressure
    bool        non_blocking_spill  = false;             // If true, drop cold LRU RAM/queued spills instead of blocking on slow SSD
    bool        verbose             = true;
};

struct Qwen4KvStoreStats {
    uint64_t tier1_ram_bytes      = 0;
    uint64_t tier1_ram_cap_bytes  = 0;
    uint64_t tier1_entries        = 0;
    uint64_t tier1_freelist_bytes = 0;
    uint64_t tier1_hits           = 0;
    uint64_t tier2_ssd_bytes      = 0;
    uint64_t tier2_ssd_cap_bytes  = 0;
    uint64_t tier2_entries        = 0;
    uint64_t tier2_spills         = 0;
    uint64_t tier2_promotes       = 0;
    uint64_t tier2_hits           = 0;
    uint64_t tier2_evictions      = 0;
    uint64_t tier2_io_errors      = 0;
    uint64_t nt_stream_bytes      = 0;
    uint32_t ssd_o_direct_active  = 0;
    double   last_restore_ms      = 0.0;
};

struct Qwen4PrefixMatch {
    bool     found                 = false;
    uint64_t entry_id              = 0ull;
    size_t   prefix_len            = 0;
    uint64_t blob_bytes            = 0ull;
    bool     on_ssd                = false;
    bool     has_dflash2           = false;
    bool     has_mtp               = false;
    int32_t  mtp_expected_next_tok = -1;
};

class Qwen4TieredKvStore {
public:
    // RAII pinned zero-copy read view into Tier-1 `/dev/shm` RAM.
    // While alive, the backing entry & `/dev/shm` slab cannot be spilled, evicted, or unmapped!
    class PinnedReadView {
    public:
        PinnedReadView() = default;
        ~PinnedReadView() { reset(); }
        PinnedReadView(const PinnedReadView&) = delete;
        PinnedReadView& operator=(const PinnedReadView&) = delete;
        PinnedReadView(PinnedReadView&& o) noexcept;
        PinnedReadView& operator=(PinnedReadView&& o) noexcept;

        void reset() noexcept;

        bool           valid() const noexcept { return data_ != nullptr; }
        const uint8_t* data() const noexcept { return data_; }
        uint64_t       blob_bytes() const noexcept { return blob_bytes_; }
        uint64_t       file_bytes() const noexcept { return file_bytes_; }
        bool           promoted_from_ssd() const noexcept { return promoted_from_ssd_; }
        double         promote_ms() const noexcept { return promote_ms_; }
        const Q4KvBlobHeader& header() const noexcept { return hdr_; }

    private:
        friend class Qwen4TieredKvStore;
        Qwen4TieredKvStore* owner_             = nullptr;
        uint64_t            entry_id_          = 0ull;
        const uint8_t*      data_              = nullptr;
        uint64_t            blob_bytes_        = 0ull;
        uint64_t            file_bytes_        = 0ull;
        bool                promoted_from_ssd_ = false;
        double              promote_ms_        = 0.0;
        Q4KvBlobHeader      hdr_{};
    };

    // Export callback invoked with a 4096B-aligned writable `/dev/shm` mapping of capacity >= `need_bytes`.
    // Must return the exact number of logical bytes written (must equal `need_bytes`).
    using ExportFn = std::function<uint64_t(void* dst_buf, uint64_t dst_cap, bool non_temporal)>;

    explicit Qwen4TieredKvStore(const Qwen4KvStoreConfig& cfg);
    ~Qwen4TieredKvStore();

    Qwen4TieredKvStore(const Qwen4TieredKvStore&) = delete;
    Qwen4TieredKvStore& operator=(const Qwen4TieredKvStore&) = delete;

    // Save a KV snapshot for exact token sequence `tokens[0..n)`.
    // If an entry with the exact same `tokens` already exists:
    //   - if `overwrite == false`, touches LRU and returns false without re-exporting!
    //   - if `overwrite == true`, replaces it atomically.
    // Returns true iff a new snapshot was exported & stored.
    bool save(std::span<const int32_t> tokens,
              uint64_t need_bytes,
              const ExportFn& export_fn,
              bool overwrite = false,
              bool* out_used_nt = nullptr,
              const std::atomic<bool>* abort_flag = nullptr);

    // Check if an exact entry for `tokens` is currently resident in Tier-1 RAM or Tier-2 SSD.
    bool has_exact(std::span<const int32_t> tokens) const;

    // Find the longest strictly-shorter cached prefix (`0 < prefix_len < prompt_ids.size()`,
    // and optionally `<= max_prefix_len` if non-zero). Thread-safe, O(1) bucketed + exact memcmp!
    Qwen4PrefixMatch find_longest_prefix(std::span<const int32_t> prompt_ids,
                                         size_t max_prefix_len = 0) const;

    // Pin an entry in Tier-1 RAM for zero-copy restore!
    //   - If `InRam`: instant zero-copy view (`tier1_hits++`).
    //   - If `InRamSpilling`: cancels in-flight SSD spill immediately (`0 ms` hit, `tier1_hits++`).
    //   - If `OnSsd`: promotes via `O_DIRECT` pread into Tier-1 RAM (`tier2_promotes++`, `tier2_hits++`).
    // Returns an invalid view (`!view.valid()`) if the entry was evicted or failed verification.
    PinnedReadView acquire_for_restore(uint64_t entry_id);

    // Record restore latency telemetry (called by server after H2D import finishes).
    void record_restore_ms(double ms) noexcept;

    // Permanently evict an entry by ID (from Tier-1 RAM or Tier-2 SSD).
    bool evict(uint64_t entry_id);

    // Block until all queued/in-flight Tier-2 NVMe SSD spills finish (useful for tests & telemetry).
    void flush_pending_spills();

    Qwen4KvStoreStats stats() const;
    const std::string& shm_dir() const noexcept { return shm_dir_; }
    const std::string& ssd_dir() const noexcept { return ssd_dir_; }
    bool ssd_enabled() const noexcept { return ssd_enabled_; }

private:
    static constexpr uint64_t kPageAlign      = 4096ull;
    static constexpr size_t   kDirectIoChunk  = 64ull << 20;  // 64 MiB O_DIRECT chunk
    static constexpr size_t   kBucketPrefixN  = 16u;          // First-16-token bucket key for fast prefix scan

    enum class EntryState : uint32_t {
        InRam         = 0,
        InRamSpilling = 1,
        OnSsd         = 2,
        Promoting     = 3,
        Dead          = 4,
    };

    struct Key128 {
        uint64_t lo = 0;
        uint64_t hi = 0;
        bool operator==(const Key128& o) const noexcept { return lo == o.lo && hi == o.hi; }
    };
    struct Key128Hash {
        size_t operator()(const Key128& k) const noexcept {
            return static_cast<size_t>(k.lo ^ (k.hi * 0x9e3779b97f4a7c15ull));
        }
    };

    struct SlabMapping {
        uint64_t slab_id    = 0ull;
        int      fd         = -1;
        void*    ptr        = nullptr;
        uint64_t file_bytes = 0ull;
        bool     prefaulted = false;
    };

    struct Entry {
        uint64_t              entry_id   = 0ull;
        Key128                key{};
        uint64_t              bucket_h   = 0ull;
        std::vector<int32_t>  tokens;
        EntryState            state      = EntryState::InRam;
        std::atomic<uint32_t> cancel_spill{0u};
        uint32_t              pin_count  = 0u;
        uint64_t              blob_bytes = 0ull;
        uint64_t              file_bytes = 0ull;
        uint64_t              ssd_slab_id = 0ull;
        SlabMapping           ram_slab{};
        Q4KvBlobHeader        hdr{};
    };

    struct SpillJob {
        uint64_t entry_id       = 0ull;
        uint64_t slab_id        = 0ull;
        uint64_t file_bytes     = 0ull;
        uint64_t ram_slab_bytes = 0ull;
        const void* src_ptr     = nullptr;  // stays mapped & alive until spill completes or is cancelled!
    };

    std::string slab_shm_path(uint64_t slab_id) const;
    std::string slab_ssd_path(uint64_t slab_id) const;

    static uint64_t hash_bucket_prefix(const int32_t* tokens, size_t n) noexcept;
    static void sweep_stale_sessions(const std::string& root_dir, const std::string& prefix);
    static bool write_pid_file(const std::string& dir);

    // Slab allocation / recycling (must hold `mu_`)
    SlabMapping acquire_shm_slab_locked(uint64_t file_bytes);
    void release_shm_slab_locked(SlabMapping& slab);
    void destroy_slab_now(SlabMapping& slab) noexcept;

    // LRU & eviction helpers (must hold `mu_`)
    void unpin_entry(uint64_t entry_id) noexcept;
    void erase_index_locked(const Entry& e);
    void remove_from_lrus_locked(uint64_t entry_id);
    void drop_entry_locked(uint64_t entry_id, std::unique_lock<std::mutex>& lk);
    bool ensure_ram_headroom_locked(uint64_t need_bytes, uint64_t protected_entry_id, std::unique_lock<std::mutex>& lk);
    void ensure_ssd_headroom_locked(uint64_t need_bytes, uint64_t protected_entry_id);

    // Background Tier-2 O_DIRECT NVMe SSD flusher
    void flusher_loop();
    bool write_ssd_file_odirect(const std::string& dst_path,
                                const void* src_ptr,
                                uint64_t file_bytes,
                                const std::atomic<uint32_t>& cancel_flag,
                                bool& out_cancelled);
    bool read_ssd_file_odirect(const std::string& src_path, void* dst_ptr, uint64_t file_bytes);

    Qwen4KvStoreConfig cfg_;
    std::string shm_dir_;
    std::string ssd_dir_;
    bool ssd_enabled_ = false;
    std::atomic<uint32_t> ssd_o_direct_active_{0u};

    mutable std::mutex mu_;
    std::condition_variable cv_flusher_;
    std::condition_variable cv_spill_done_;
    bool stop_flusher_ = false;
    std::thread flusher_thread_;

    uint64_t next_entry_id_ = 1ull;
    uint64_t next_slab_id_  = 1ull;

    std::unordered_map<uint64_t, std::unique_ptr<Entry>> entries_;
    std::unordered_map<Key128, uint64_t, Key128Hash> exact_index_;
    std::unordered_map<uint64_t, std::vector<uint64_t>> prefix_buckets_;
    std::vector<uint64_t> short_entries_;  // entries with tokens.size() < kBucketPrefixN

    // LRU lists storing `entry_id` (front = oldest/LRU, back = newest/MRU)
    std::list<uint64_t> ram_lru_;
    std::unordered_map<uint64_t, std::list<uint64_t>::iterator> ram_lru_pos_;
    std::list<uint64_t> ssd_lru_;
    std::unordered_map<uint64_t, std::list<uint64_t>::iterator> ssd_lru_pos_;

    // Freelist of pre-faulted `/dev/shm` slabs (kept mapped for instant reuse!)
    std::vector<SlabMapping> free_slabs_;
    uint64_t freelist_bytes_ = 0ull;

    // Async Tier-2 spill queue
    std::deque<SpillJob> spill_queue_;
    uint64_t in_flight_spill_bytes_ = 0ull;
    uint64_t active_spill_entry_id_ = 0ull;

    // Live telemetry counters
    uint64_t tier1_ram_bytes_   = 0ull;
    uint64_t tier1_entries_     = 0ull;
    uint64_t tier1_hits_        = 0ull;
    uint64_t tier2_ssd_bytes_   = 0ull;
    uint64_t tier2_entries_     = 0ull;
    uint64_t tier2_spills_      = 0ull;
    uint64_t tier2_promotes_    = 0ull;
    uint64_t tier2_hits_        = 0ull;
    uint64_t tier2_evictions_   = 0ull;
    uint64_t tier2_io_errors_   = 0ull;
    uint64_t nt_stream_bytes_   = 0ull;
    std::atomic<double> last_restore_ms_{0.0};
};

}  // namespace qwen4_direct
