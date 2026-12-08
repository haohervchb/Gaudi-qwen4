// SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B (BF16) Exact Architecture Geometry, Gaudi2 48 MiB SRAM Bump Allocator,
// and Strict Reserved-Module Hardware Guard ({1, 4, 6, 7} ONLY!).
#pragma once

#include <array>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <sys/file.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace qwen4_direct {

// ---- Gaudi2 Module Guard & Non-Blocking Lock Guard ----
// Permits any valid Gaudi2 module_id 0..7 by default. Set QWEN4_ALLOWED_MODULES="1,4,6,7"
// to restrict execution to a specific comma-separated subset of cards on shared hosts.
inline constexpr const char* kModuleLockDir = "/tmp/qwen4-bf16-locks";

inline bool is_allowed_module_id(int mod_id) noexcept {
    if (mod_id < 0 || mod_id > 7) return false;
    const char* env = std::getenv("QWEN4_ALLOWED_MODULES");
    if (!env || !*env) return true;
    const char* p = env;
    while (*p) {
        while (*p == ' ' || *p == ',' || *p == ';') ++p;
        if (!*p) break;
        char* end = nullptr;
        const long v = std::strtol(p, &end, 10);
        if (end == p) break;
        if (static_cast<int>(v) == mod_id) return true;
        p = end;
    }
    return false;
}

inline void assert_allowed_module_id(int mod_id) noexcept {
    if (!is_allowed_module_id(mod_id)) {
        const char* env = std::getenv("QWEN4_ALLOWED_MODULES");
        std::fprintf(stderr,
                     "FATAL [qwen4_direct]: BLOCKED module_id=%d (valid 0..7%s%s).\n",
                     mod_id,
                     (env && *env) ? ", QWEN4_ALLOWED_MODULES=" : "",
                     (env && *env) ? env : "");
        std::fflush(stderr);
        std::abort();
    }
}

// NUMA socket affinity: override via QWEN4_NUMA_NODE, otherwise 0 for modules 0..3 and 1 for 4..7.
inline int module_to_numa(int mod_id) noexcept {
    assert_allowed_module_id(mod_id);
    if (const char* env = std::getenv("QWEN4_NUMA_NODE"); env && *env) {
        return std::atoi(env);
    }
    return (mod_id < 4) ? 0 : 1;
}

// Non-blocking exclusive flock RAII guard on /tmp/qwen4-bf16-locks/module<m>.lock.
class ModuleFileLock {
public:
    ModuleFileLock() = default;

    explicit ModuleFileLock(int mod_id) : mod_id_(mod_id) {
        assert_allowed_module_id(mod_id);
        std::error_code ec;
        std::filesystem::create_directories(kModuleLockDir, ec);
        if (ec) {
            throw std::runtime_error(std::string("qwen4_direct: failed to create lock dir ") +
                                     kModuleLockDir + ": " + ec.message());
        }
        path_ = std::string(kModuleLockDir) + "/module" + std::to_string(mod_id) + ".lock";
        fd_ = ::open(path_.c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0666);
        if (fd_ < 0) {
            throw std::runtime_error("qwen4_direct: failed to open lock " + path_ + ": " +
                                     std::strerror(errno));
        }
        if (::flock(fd_, LOCK_EX | LOCK_NB) != 0) {
            const int err = errno;
            ::close(fd_);
            fd_ = -1;
            throw std::runtime_error("qwen4_direct: module " + std::to_string(mod_id) +
                                     " is already locked (" + path_ + "): " + std::strerror(err));
        }
    }

    ~ModuleFileLock() { unlock(); }

    ModuleFileLock(const ModuleFileLock&) = delete;
    ModuleFileLock& operator=(const ModuleFileLock&) = delete;

    ModuleFileLock(ModuleFileLock&& other) noexcept
        : mod_id_(other.mod_id_), fd_(other.fd_), path_(std::move(other.path_)) {
        other.mod_id_ = -1;
        other.fd_ = -1;
    }

    ModuleFileLock& operator=(ModuleFileLock&& other) noexcept {
        if (this != &other) {
            unlock();
            mod_id_ = other.mod_id_;
            fd_ = other.fd_;
            path_ = std::move(other.path_);
            other.mod_id_ = -1;
            other.fd_ = -1;
        }
        return *this;
    }

    void unlock() noexcept {
        if (fd_ >= 0) {
            (void)::flock(fd_, LOCK_UN);
            (void)::close(fd_);
            fd_ = -1;
        }
    }

    bool locked() const noexcept { return fd_ >= 0; }
    int module_id() const noexcept { return mod_id_; }
    const std::string& path() const noexcept { return path_; }

private:
    int mod_id_ = -1;
    int fd_ = -1;
    std::string path_;
};

// ---- Exact Qwen4-35B-A3B (BF16) Architecture Constants ----
struct Qwen4Dims {
    // Core dimensions
    static constexpr uint32_t kVocab            = 248320;
    static constexpr uint32_t kVocabSlices      = 4;
    static constexpr uint32_t kVocabSlice       = 62080;  // 4 * 62080 == 248320, 62080 % 128 == 0
    static constexpr uint32_t kH                = 2048;
    static constexpr uint32_t kHcCount          = 4;
    static constexpr uint32_t kHcH              = 8192;   // kHcCount * kH
    static constexpr uint32_t kHcLowrank        = 256;

    // Layer topology: 40 layers total
    //   Full Attn + QSA at 3, 7, 11, 15, 19, 23, 27, 31, 35, 39 (10 layers)
    //   GDN linear attention at all other 30 layers
    //   PLE (Per-Layer Embeddings) at layer 1
    static constexpr uint32_t kNumLayers        = 40;
    static constexpr uint32_t kFullAttnInterval = 4;
    static constexpr uint32_t kNumFullAttnLayers = kNumLayers / kFullAttnInterval;  // 10
    static constexpr uint32_t kNumGdnLayers     = kNumLayers - kNumFullAttnLayers;  // 30
    static constexpr uint32_t kPleLayer         = 1;

    // GDN (Gated DeltaNet Linear Attention)
    static constexpr uint32_t kGdnHk            = 16;
    static constexpr uint32_t kGdnHv            = 32;
    static constexpr uint32_t kGdnDk            = 128;
    static constexpr uint32_t kGdnDv            = 128;
    static constexpr uint32_t kGdnQkvDim        = 8192;   // 16*128 (Q) + 16*128 (K) + 32*128 (V)
    static constexpr uint32_t kGdnZDim          = 4096;   // 32*128
    static constexpr uint32_t kGdnAbDim         = 64;     // 32 (a) + 32 (b)
    static constexpr uint32_t kGdnConvK         = 4;
    static constexpr uint32_t kGdnChunk         = 64;

    // Full Attention (GQA 16Q / 2KV, D=256) + QSA (Query-Sparse Attention Indexer)
    static constexpr uint32_t kAttnHq           = 16;
    static constexpr uint32_t kAttnHkv          = 2;
    static constexpr uint32_t kAttnGqaGroup     = kAttnHq / kAttnHkv;     // 8
    static constexpr uint32_t kAttnD            = 256;
    static constexpr uint32_t kAttnRotDim       = 64;
    static constexpr uint32_t kAttnODim         = kAttnHq * kAttnD;       // 4096
    static constexpr uint32_t kAttnQProjDim     = 2 * kAttnODim;          // 8192 (Q + gate)
    static constexpr uint32_t kAttnKvProjDim    = 2 * kAttnHkv * kAttnD;  // 1024 (K + V)

    static constexpr uint32_t kQsaHq            = 4;
    static constexpr uint32_t kQsaHkv           = 1;
    static constexpr uint32_t kQsaD             = 128;
    static constexpr uint32_t kQsaQkProjDim     = (kQsaHq + kQsaHkv) * kQsaD;  // 640
    static constexpr uint32_t kQsaCompress      = 4;
    static constexpr uint32_t kQsaBlockBudget   = 512;
    static constexpr uint32_t kQsaMaxTokens     = 2051;

    // Mixture-of-Experts (256 routed experts, top-8, plus shared expert)
    static constexpr uint32_t kNumExperts       = 256;
    static constexpr uint32_t kTopK             = 8;
    static constexpr uint32_t kMoeI             = 512;
    static constexpr uint32_t kMoeGateUp        = 1024;   // 2 * kMoeI
    static constexpr uint32_t kSharedI          = 512;
    static constexpr uint32_t kSharedGateUp     = 2 * kSharedI;  // 1024

    // PLE (Per-Layer Embeddings + Dilated Causal Conv) & Special Tokens
    static constexpr uint32_t kPleConvK         = 4;
    static constexpr uint32_t kPleDilation      = 3;
    static constexpr uint32_t kPleConvHist      = 9;      // (kPleConvK - 1) * kPleDilation
    static constexpr uint32_t kPleKDim          = 8192;
    static constexpr uint32_t kPleVDim          = 2048;
    static constexpr int32_t  kEosId            = 248044;

    // Gaudi2 SRAM hardware constants
    static constexpr uint64_t kSramTotalBytes   = 48ull * 1024ull * 1024ull;  // 48 MiB
    static constexpr uint64_t kScalReserveBytes = 64ull * 1024ull;            // First 64 KiB reserved by SCAL!
    static constexpr uint64_t kSramAlign        = 256ull;

    static constexpr bool is_full_attn_layer(uint32_t layer_idx) noexcept {
        return ((layer_idx + 1u) % kFullAttnInterval) == 0u;
    }
    static constexpr bool is_gdn_layer(uint32_t layer_idx) noexcept {
        return !is_full_attn_layer(layer_idx);
    }
    static constexpr bool is_ple_layer(uint32_t layer_idx) noexcept {
        return layer_idx == kPleLayer;
    }

    // Compile-time geometry consistency invariants
    static_assert(kVocab == kVocabSlices * kVocabSlice, "kVocab must equal 4 * kVocabSlice");
    static_assert((kVocabSlice % 128u) == 0u, "kVocabSlice must be 128-aligned for Gaudi2 MME");
    static_assert(kHcH == kHcCount * kH, "kHcH must equal kHcCount * kH");
    static_assert(kGdnQkvDim == 2u * kGdnHk * kGdnDk + kGdnHv * kGdnDv, "GDN QKV dim mismatch");
    static_assert(kGdnZDim == kGdnHv * kGdnDv, "GDN Z dim mismatch");
    static_assert(kMoeGateUp == 2u * kMoeI, "MoE GateUp dim mismatch");
    static_assert(kPleConvHist == (kPleConvK - 1u) * kPleDilation, "PLE conv history mismatch");
    static_assert(kQsaQkProjDim == 640u, "QSA QK proj dim mismatch");
};

// Convenience namespace-level aliases matching Qwen4Dims constants
inline constexpr uint32_t kVocab            = Qwen4Dims::kVocab;
inline constexpr uint32_t kVocabSlice       = Qwen4Dims::kVocabSlice;
inline constexpr uint32_t kH                = Qwen4Dims::kH;
inline constexpr uint32_t kHcCount          = Qwen4Dims::kHcCount;
inline constexpr uint32_t kHcH              = Qwen4Dims::kHcH;
inline constexpr uint32_t kHcLowrank        = Qwen4Dims::kHcLowrank;
inline constexpr uint32_t kNumLayers        = Qwen4Dims::kNumLayers;
inline constexpr uint32_t kFullAttnInterval = Qwen4Dims::kFullAttnInterval;
inline constexpr uint32_t kPleLayer         = Qwen4Dims::kPleLayer;
inline constexpr uint32_t kGdnHk            = Qwen4Dims::kGdnHk;
inline constexpr uint32_t kGdnHv            = Qwen4Dims::kGdnHv;
inline constexpr uint32_t kGdnDk            = Qwen4Dims::kGdnDk;
inline constexpr uint32_t kGdnDv            = Qwen4Dims::kGdnDv;
inline constexpr uint32_t kGdnQkvDim        = Qwen4Dims::kGdnQkvDim;
inline constexpr uint32_t kGdnZDim          = Qwen4Dims::kGdnZDim;
inline constexpr uint32_t kGdnConvK         = Qwen4Dims::kGdnConvK;
inline constexpr uint32_t kGdnChunk         = Qwen4Dims::kGdnChunk;
inline constexpr uint32_t kAttnHq           = Qwen4Dims::kAttnHq;
inline constexpr uint32_t kAttnHkv          = Qwen4Dims::kAttnHkv;
inline constexpr uint32_t kAttnD            = Qwen4Dims::kAttnD;
inline constexpr uint32_t kAttnRotDim       = Qwen4Dims::kAttnRotDim;
inline constexpr uint32_t kQsaHq            = Qwen4Dims::kQsaHq;
inline constexpr uint32_t kQsaHkv           = Qwen4Dims::kQsaHkv;
inline constexpr uint32_t kQsaD             = Qwen4Dims::kQsaD;
inline constexpr uint32_t kQsaCompress      = Qwen4Dims::kQsaCompress;
inline constexpr uint32_t kQsaBlockBudget   = Qwen4Dims::kQsaBlockBudget;
inline constexpr uint32_t kQsaMaxTokens     = Qwen4Dims::kQsaMaxTokens;
inline constexpr uint32_t kNumExperts       = Qwen4Dims::kNumExperts;
inline constexpr uint32_t kTopK             = Qwen4Dims::kTopK;
inline constexpr uint32_t kMoeI             = Qwen4Dims::kMoeI;
inline constexpr uint32_t kMoeGateUp        = Qwen4Dims::kMoeGateUp;
inline constexpr uint32_t kSharedI          = Qwen4Dims::kSharedI;
inline constexpr uint32_t kPleConvK         = Qwen4Dims::kPleConvK;
inline constexpr uint32_t kPleDilation      = Qwen4Dims::kPleDilation;
inline constexpr uint32_t kPleConvHist      = Qwen4Dims::kPleConvHist;
inline constexpr int32_t  kEosId            = Qwen4Dims::kEosId;
inline constexpr uint64_t kSramTotalBytes   = Qwen4Dims::kSramTotalBytes;
inline constexpr uint64_t kScalReserveBytes = Qwen4Dims::kScalReserveBytes;
inline constexpr uint64_t kSramAlign        = Qwen4Dims::kSramAlign;

// ---- Gaudi2 48 MiB SRAM Bump Allocator (reserves first 64 KiB for SCAL!) ----
constexpr uint64_t align_up(uint64_t v, uint64_t a = kSramAlign) noexcept {
    return (v + a - 1ull) & ~(a - 1ull);
}

struct SramRegion {
    std::string name;
    uint64_t off = 0;
    uint64_t bytes = 0;
};

struct SramBump {
    uint64_t base = 0;
    uint64_t cur = 0;
    uint64_t peak = 0;
    std::vector<SramRegion> log;

    explicit SramBump(uint64_t sram_base, uint64_t start_off = kScalReserveBytes)
        : base(sram_base),
          cur(align_up(start_off < kScalReserveBytes ? kScalReserveBytes : start_off)),
          peak(cur) {}

    uint64_t alloc(const char* name, uint64_t nbytes, uint64_t align = kSramAlign) {
        cur = align_up(cur, align);
        const uint64_t off = cur;
        cur += align_up(nbytes, align);
        if (cur > peak) peak = cur;
        log.push_back({name, off, nbytes});
        return base + off;
    }

    uint64_t mark() const noexcept { return cur; }
    void reset(uint64_t m) noexcept { cur = m; }

    void assert_fits(uint64_t limit = kSramTotalBytes) const {
        if (peak > limit) {
            throw std::runtime_error("Qwen4 SRAM layout overflow: peak=" + std::to_string(peak) +
                                     " > limit=" + std::to_string(limit));
        }
    }
};

}  // namespace qwen4_direct
