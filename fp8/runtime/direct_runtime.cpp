// SPDX-License-Identifier: Apache-2.0
// Direct Gaudi2 MME + TPC + SRAM runtime via Synapse's SCAL instance.
// Adapted from GaudiInfer (src/direct_mme.cpp) and verified patterns in gaudi2-mme-programming (MIT).
#include "direct_runtime.hpp"

#include <hlthunk.h>
#include <synapse_api.h>
#include <synapse_types.h>
#include "gaudi2/gaudi2.h"
#include "gaudi2/gaudi2_packets.h"

#include "gaudi2_direct/hcl/gaudi2_arc_sched_packets.h"
#include "gaudi2_direct/hcl/scal.h"
#include "gaudi2_direct/synapseai-core/gaudi2/asic_reg/gaudi2_blocks.h"
#include "gaudi2_direct/synapseai-core/gaudi2/gaudi2_tpc_descriptor.h"

#include <algorithm>
#include <chrono>
#include <csignal>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <elf.h>
#include <filesystem>
#include <fstream>
#include <map>
#include <unordered_map>
#include <regex>
#include <stdexcept>
#include <thread>
#include <utility>
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

namespace ep4_direct {

namespace {
inline void rt_cpu_relax() noexcept {
#if defined(__x86_64__) || defined(__i386__)
    _mm_pause();
#else
    std::this_thread::yield();
#endif
}

#if defined(__x86_64__)
__attribute__((target("avx512f")))
void nt_copy_avx512(uint8_t* dst, const uint8_t* src, size_t n) noexcept {
    // Align dst to 64 bytes
    const uintptr_t mis = reinterpret_cast<uintptr_t>(dst) & 63u;
    if (mis != 0u) {
        const size_t head = std::min(n, size_t(64u - mis));
        std::memcpy(dst, src, head);
        dst += head;
        src += head;
        n -= head;
    }
    while (n >= 256u) {
        const __m512i v0 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + 0));
        const __m512i v1 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + 64));
        const __m512i v2 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + 128));
        const __m512i v3 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + 192));
        _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + 0), v0);
        _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + 64), v1);
        _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + 128), v2);
        _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + 192), v3);
        dst += 256u;
        src += 256u;
        n -= 256u;
    }
    while (n >= 64u) {
        const __m512i v = _mm512_loadu_si512(reinterpret_cast<const void*>(src));
        _mm512_stream_si512(reinterpret_cast<__m512i*>(dst), v);
        dst += 64u;
        src += 64u;
        n -= 64u;
    }
    if (n > 0u) {
        std::memcpy(dst, src, n);
    }
}

void nt_copy_sse2(uint8_t* dst, const uint8_t* src, size_t n) noexcept {
    const uintptr_t mis = reinterpret_cast<uintptr_t>(dst) & 15u;
    if (mis != 0u) {
        const size_t head = std::min(n, size_t(16u - mis));
        std::memcpy(dst, src, head);
        dst += head;
        src += head;
        n -= head;
    }
    while (n >= 64u) {
        const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 0));
        const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 16));
        const __m128i v2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 32));
        const __m128i v3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 48));
        _mm_stream_si128(reinterpret_cast<__m128i*>(dst + 0), v0);
        _mm_stream_si128(reinterpret_cast<__m128i*>(dst + 16), v1);
        _mm_stream_si128(reinterpret_cast<__m128i*>(dst + 32), v2);
        _mm_stream_si128(reinterpret_cast<__m128i*>(dst + 48), v3);
        dst += 64u;
        src += 64u;
        n -= 64u;
    }
    if (n > 0u) {
        std::memcpy(dst, src, n);
    }
}
#endif

void sync_stream_low_latency(synStreamHandle stream, const char* op) {
    static const uint64_t kSpinUs = []() -> uint64_t {
        const char* env = std::getenv("EP4_DIRECT_DMA_SPIN_US");
        if (!env || !*env) return 2000u;
        char* end = nullptr;
        const unsigned long long v = std::strtoull(env, &end, 10);
        return (end && end != env) ? static_cast<uint64_t>(v) : 2000u;
    }();
    if (kSpinUs > 0u) {
        synStatus st = synStreamQuery(stream);
        if (st == synSuccess) return;
        if (st != synBusy) syn_check(st, op);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::microseconds(kSpinUs);
        uint32_t iters = 0u;
        while (true) {
            rt_cpu_relax();
            st = synStreamQuery(stream);
            if (st == synSuccess) return;
            if (st != synBusy) syn_check(st, op);
            if ((++iters & 63u) == 0u && std::chrono::steady_clock::now() >= deadline) break;
        }
    }
    syn_check(synStreamSynchronize(stream), op);
}
}  // namespace

void syn_check(synStatus status, const char* operation) {
    if (status == synSuccess) return;
    char description[256] = {};
    (void)synStatusGetBriefDescription(status, description, sizeof(description));
    throw std::runtime_error(std::string(operation) + ": " + description +
                             " (Synapse status " + std::to_string(int(status)) + ")");
}

uint64_t dtype_bytes(DType type) {
    switch (type) {
        case DType::F32:
        case DType::I32:
            return 4;
        case DType::BF16:
        case DType::F16:
        case DType::I16:
            return 2;
        case DType::F8:
        case DType::I8:
        case DType::U8:
            return 1;
        case DType::I64:
            return 8;
    }
    throw std::invalid_argument("ep4_direct: unknown dtype");
}

synDataType sdk_type(DType type) {
    switch (type) {
        case DType::F32:  return syn_type_single;
        case DType::BF16: return syn_type_bf16;
        case DType::F16:  return syn_type_fp16;
        case DType::F8:   return syn_type_fp8_143;
        case DType::I32:  return syn_type_int32;
        case DType::I64:  return syn_type_int64;
        case DType::I16:  return syn_type_int16;
        case DType::I8:   return syn_type_int8;
        case DType::U8:   return syn_type_uint8;
    }
    throw std::invalid_argument("ep4_direct: unknown dtype");
}

const char* dtype_name(DType type) {
    switch (type) {
        case DType::F32:  return "f32";
        case DType::BF16: return "bf16";
        case DType::F16:  return "f16";
        case DType::F8:   return "f8";
        case DType::I32:  return "i32";
        case DType::I64:  return "i64";
        case DType::I16:  return "i16";
        case DType::I8:   return "i8";
        case DType::U8:   return "u8";
    }
    return "?";
}

// ----------------------------------------------------------------------------- RAII Helpers

void DirectRuntime::configure_scal_env(const std::string& scal_cfg_path, bool enable_hccl) {
    if (!scal_cfg_path.empty()) {
        setenv("SCAL_CONFIG_FILE_PATH", scal_cfg_path.c_str(), 1);
        setenv("SCAL_CFG_FILE_PATH", scal_cfg_path.c_str(), 1);
    }
    if (enable_hccl) {
        setenv("INIT_HCCL_ON_ACQUIRE", "true", 1);
    }
    if (!std::getenv("HABANA_SCAL_BIN_PATH") && std::filesystem::is_directory("/opt/habanalabs/engines_fw")) {
        setenv("HABANA_SCAL_BIN_PATH", "/opt/habanalabs/engines_fw", 0);
    }
    if (!std::getenv("GC_KERNEL_PATH") && std::filesystem::is_regular_file("/usr/lib/habanalabs/libtpc_kernels.so")) {
        setenv("GC_KERNEL_PATH", "/usr/lib/habanalabs/libtpc_kernels.so", 0);
    }
    // Silence Synapse synStreamQuery(synBusy) error-log spam (~60 MB/s + 5-21 ms log-rotation stalls
    // during sync_stream_low_latency spinning) while preserving any explicit caller override.
    if (!std::getenv("LOG_LEVEL_SYN_API")) {
        setenv("LOG_LEVEL_SYN_API", "5", 0);
    }
    if (!std::getenv("LOG_LEVEL_SYN_STREAM")) {
        setenv("LOG_LEVEL_SYN_STREAM", "5", 0);
    }
}

DeviceSession::DeviceSession(const std::string& scal_cfg_path, int module_id, bool enable_hccl) {
    DirectRuntime::configure_scal_env(scal_cfg_path, enable_hccl);
    // Preserve process SIGINT/SIGTERM dispositions: libSynapse.so overwrites them inside synInitialize().
    struct sigaction saved_sigint{};
    struct sigaction saved_sigterm{};
    const bool have_sigint  = (::sigaction(SIGINT,  nullptr, &saved_sigint)  == 0);
    const bool have_sigterm = (::sigaction(SIGTERM, nullptr, &saved_sigterm) == 0);
    syn_check(synInitialize(), "synInitialize");
    if (have_sigint)  (void)::sigaction(SIGINT,  &saved_sigint,  nullptr);
    if (have_sigterm) (void)::sigaction(SIGTERM, &saved_sigterm, nullptr);
    initialized_ = true;
    try {
        int resolved_mod = module_id;
        if (resolved_mod < 0) {
            if (const char* env_mod = std::getenv("HLS_MODULE_ID"); env_mod && *env_mod) {
                resolved_mod = std::stoi(env_mod);
            }
        }
        auto acquire_with_retry = [&](auto&& fn, const char* op_name) {
            constexpr int kMaxAttempts = 40;
            synStatus st = synFail;
            for (int attempt = 0; attempt < kMaxAttempts; ++attempt) {
                st = fn();
                if (st == synSuccess) {
                    if (attempt > 0) {
                        std::fprintf(stderr,
                                     "[ep4_direct] %s succeeded after %d transient retries (%d ms)\n",
                                     op_name, attempt, attempt * 25);
                    }
                    return;
                }
                if (st != synBusy && st != synDeviceAlreadyAcquired) {
                    break;
                }
                if (attempt + 1 < kMaxAttempts) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(25));
                }
            }
            syn_check(st, op_name);
        };
        if (resolved_mod >= 0) {
            acquire_with_retry(
                [&]() { return synDeviceAcquireByModuleId(&dev_id_, static_cast<synModuleId>(resolved_mod)); },
                "synDeviceAcquireByModuleId");
        } else {
            acquire_with_retry(
                [&]() { return synDeviceAcquireByDeviceType(&dev_id_, synDeviceGaudi2); },
                "synDeviceAcquireByDeviceType(Gaudi2)");
        }
        acquired_ = true;
    } catch (...) {
        (void)synDestroy();
        initialized_ = false;
        throw;
    }
}

DeviceSession::~DeviceSession() {
    struct sigaction saved_sigint{};
    struct sigaction saved_sigterm{};
    const bool have_sigint  = (::sigaction(SIGINT,  nullptr, &saved_sigint)  == 0);
    const bool have_sigterm = (::sigaction(SIGTERM, nullptr, &saved_sigterm) == 0);
    if (acquired_) {
        (void)synDeviceSynchronize(dev_id_);
        (void)synDeviceRelease(dev_id_);
    }
    if (initialized_) {
        (void)synDestroy();
    }
    if (have_sigint)  (void)::sigaction(SIGINT,  &saved_sigint,  nullptr);
    if (have_sigterm) (void)::sigaction(SIGTERM, &saved_sigterm, nullptr);
}

void DeviceSession::synchronize() const {
    syn_check(synDeviceSynchronize(dev_id_), "synDeviceSynchronize");
}

DeviceMem::DeviceMem(synDeviceId dev_id, uint64_t bytes) : dev_id_(dev_id), bytes_(bytes) {
    if (bytes > 0) {
        syn_check(synDeviceMalloc(dev_id_, bytes, 0, 0, &addr_), "synDeviceMalloc");
    }
}

DeviceMem::~DeviceMem() { reset(); }

void DeviceMem::reset() noexcept {
    if (addr_) {
        (void)synDeviceSynchronize(dev_id_);
        (void)synDeviceFree(dev_id_, addr_, 0);
    }
    addr_ = 0;
    bytes_ = 0;
}

DeviceMem::DeviceMem(DeviceMem&& other) noexcept
    : dev_id_(other.dev_id_),
      addr_(std::exchange(other.addr_, 0)),
      bytes_(std::exchange(other.bytes_, 0)) {}

DeviceMem& DeviceMem::operator=(DeviceMem&& other) noexcept {
    if (this != &other) {
        reset();
        dev_id_ = other.dev_id_;
        addr_ = std::exchange(other.addr_, 0);
        bytes_ = std::exchange(other.bytes_, 0);
    }
    return *this;
}

HostMem::HostMem(synDeviceId dev_id, uint64_t bytes) : dev_id_(dev_id), bytes_(bytes) {
    syn_check(synHostMalloc(dev_id_, bytes ? bytes : 1, 0, &data_), "synHostMalloc");
}

HostMem::~HostMem() { reset(); }

void HostMem::reset() noexcept {
    if (data_) {
        (void)synHostFree(dev_id_, data_, 0);
    }
    data_ = nullptr;
    bytes_ = 0;
}

HostMem::HostMem(HostMem&& other) noexcept
    : dev_id_(other.dev_id_),
      data_(std::exchange(other.data_, nullptr)),
      bytes_(std::exchange(other.bytes_, 0)) {}

HostMem& HostMem::operator=(HostMem&& other) noexcept {
    if (this != &other) {
        reset();
        dev_id_ = other.dev_id_;
        data_ = std::exchange(other.data_, nullptr);
        bytes_ = std::exchange(other.bytes_, 0);
    }
    return *this;
}

// ----------------------------------------------------------------------------- QMAN / ELF / MME Parser

namespace {

constexpr uint32_t kRateLimiter = 0x040404u;
constexpr uint32_t kOwnRing = DirectRuntime::RingOccupancyTracker::kDefaultRingBytes;
constexpr uint32_t kOwnBudget = kOwnRing - DirectRuntime::RingOccupancyTracker::kDefaultGuardBytes;
constexpr uint64_t kMme0FenceAddr = 0x1000007ffc0ca2dcull;
constexpr uint64_t kMme2FenceAddr = 0x1000007ffc4ca2dcull;

constexpr uint64_t tpc_fence_addr(uint32_t index) noexcept {
    return DirectRuntime::tpc_fence_addr_lut(index);
}

// Inline stack buffer for hot submission chains (0 heap allocs for chains <= 64 plans).
struct SmallPlanBuf {
    static constexpr size_t kInlineCap = 64u;
    DirectPlan* inline_buf[kInlineCap]{};
    std::vector<DirectPlan*> heap_buf;
    size_t count = 0u;

    void push_back(DirectPlan* p) {
        if (heap_buf.empty() && count < kInlineCap) {
            inline_buf[count++] = p;
        } else {
            if (heap_buf.empty()) {
                heap_buf.reserve(kInlineCap * 2u);
                heap_buf.insert(heap_buf.end(), inline_buf, inline_buf + count);
            }
            heap_buf.push_back(p);
            ++count;
        }
    }
    bool empty() const noexcept { return count == 0u; }
    size_t size() const noexcept { return count; }
    DirectPlan* const* data() const noexcept { return heap_buf.empty() ? inline_buf : heap_buf.data(); }
    DirectPlan* operator[](size_t i) const noexcept { return data()[i]; }
    DirectPlan* back() const noexcept { return data()[count - 1u]; }
    std::span<DirectPlan* const> span() const noexcept { return {data(), count}; }
};

uint32_t tpc_hw_dtype(DType dt) {
    switch (dt) {
        case DType::I8:   return 0;
        case DType::I16:  return 1;
        case DType::I32:  return 2;
        case DType::U8:   return 3;
        case DType::BF16: return 6;
        case DType::F32:  return 7;
        case DType::F16:  return 8;
        case DType::F8:   return 10;  // verified from compiled Gaudi2 recipe (0x11f0a)
        default:
            throw std::invalid_argument("ep4_direct: unsupported TPC dtype");
    }
}

void push_reg(std::vector<char>& raw, uint16_t addr, uint32_t val, bool eng_barrier = false) {
    const size_t off = raw.size();
    raw.resize(off + sizeof(packet_wreg32), 0);
    auto* p = reinterpret_cast<packet_wreg32*>(raw.data() + off);
    p->opcode = PACKET_WREG_32;
    p->msg_barrier = 1;
    p->reg_offset = addr;
    p->value = val;
    p->eng_barrier = eng_barrier ? 1 : 0;
}

void push_regs_bulk(std::vector<char>& raw, uint16_t addr, const uint32_t* words, uint32_t count, bool eng_barrier) {
    uint32_t i = 0;
    if ((addr & 7) == 4 && count >= 3) {
        push_reg(raw, addr, words[0], eng_barrier);
        i = 1;
    }
    if (((addr + i * 4) & 7) == 0 && count - i >= 2) {
        const uint32_t pairs = (count - i) / 2;
        const size_t off = raw.size();
        raw.resize(off + sizeof(packet_wreg_bulk) + size_t(pairs) * 8, 0);
        auto* p = reinterpret_cast<packet_wreg_bulk*>(raw.data() + off);
        p->size64 = pairs;
        p->opcode = PACKET_WREG_BULK;
        p->msg_barrier = 1;
        p->eng_barrier = eng_barrier ? 1 : 0;
        p->reg_offset = uint16_t(addr + i * 4);
        std::memcpy(raw.data() + off + sizeof(packet_wreg_bulk), words + i, size_t(pairs) * 8);
        i += pairs * 2;
    }
    for (; i < count; ++i) {
        push_reg(raw, uint16_t(addr + i * 4), words[i], i == 0 && eng_barrier);
    }
}

int64_t find_reg_payload(const std::vector<char>& raw, size_t from, uint32_t reg) {
    for (size_t off = from; off + 8 <= raw.size();) {
        const auto* p = reinterpret_cast<const packet_wreg32*>(raw.data() + off);
        if (p->opcode == PACKET_WREG_BULK) {
            const auto* b = reinterpret_cast<const packet_wreg_bulk*>(p);
            const uint32_t first = b->reg_offset;
            const uint32_t n = b->size64 * 2u;
            if (reg >= first && reg < first + n * 4u) return int64_t(off + 8 + (reg - first));
            off += 8 + size_t(b->size64) * 8;
            continue;
        }
        if (p->opcode == PACKET_WREG_32 && p->reg_offset == reg) {
            return int64_t(off + offsetof(packet_wreg32, value));
        }
        off += 8;
    }
    return -1;
}

void push_fence(std::vector<char>& raw, uint32_t id = 3) {
    const size_t off = raw.size();
    raw.resize(off + sizeof(packet_fence), 0);
    auto* f = reinterpret_cast<packet_fence*>(raw.data() + off);
    f->opcode = PACKET_FENCE;
    f->msg_barrier = 1;
    f->id = id;
    f->target_val = 1;
    f->dec_val = 1;
}

void push_finish(std::vector<char>& raw, bool eng_barrier = true) {
    const size_t off = raw.size();
    raw.resize(off + sizeof(packet_nop), 0);
    auto* p = reinterpret_cast<packet_nop*>(raw.data() + off);
    p->opcode = PACKET_NOP;
    p->eng_barrier = eng_barrier ? 1 : 0;
    p->msg_barrier = 1;
    p->swtc = 1;
}

bool validate_static_program(const std::vector<char>& raw, uint32_t group) {
    if (raw.empty() || (raw.size() % 8) != 0 || raw.size() > 8191) return false;
    for (size_t off = 0; off < raw.size(); off += 8) {
        const auto* p = reinterpret_cast<const packet_wreg32*>(raw.data() + off);
        if (p->opcode == PACKET_WREG_BULK) {
            const auto* b = reinterpret_cast<const packet_wreg_bulk*>(p);
            const uint32_t first = b->reg_offset;
            const uint32_t last = first + b->size64 * 8u - 4u;
            const bool allowed = (group == SCAL_MME_COMPUTE_GROUP)
                                     ? (first >= 0xb008 && last <= 0xb2dc)
                                     : (first >= 0xb5dc && last < 0xb5dc + sizeof(gaudi2::Gaudi2TpcDesc));
            if (!allowed || !b->size64 || !b->msg_barrier || b->swtc || off + 8 + size_t(b->size64) * 8 > raw.size()) {
                return false;
            }
            off += size_t(b->size64) * 8;
            continue;
        }
        if (p->opcode == PACKET_WREG_32) {
            const uint32_t reg = p->reg_offset;
            const bool allowed = (group == SCAL_MME_COMPUTE_GROUP)
                                     ? ((reg >= 0xb008 && reg <= 0xb2dc) || reg == 0xb004)
                                     : ((reg >= 0xb5dc && reg < 0xb5dc + sizeof(gaudi2::Gaudi2TpcDesc)) ||
                                        reg == 0xbd94 || reg == 0xbd98 ||
                                        reg == 0xbda0 || reg == 0xbda4);
            if (!allowed || !p->msg_barrier || p->swtc) return false;
        } else if (p->opcode == PACKET_FENCE) {
            const auto* f = reinterpret_cast<const packet_fence*>(p);
            if ((f->id != 3 && !(f->id == 2 && group == SCAL_MME_COMPUTE_GROUP)) ||
                f->target_val != 1 || f->dec_val != 1) {
                return false;
            }
        } else if (p->opcode == PACKET_NOP) {
            const auto* n = reinterpret_cast<const packet_nop*>(p);
            if (off + 8 != raw.size() || !n->swtc) return false;
        } else {
            return false;
        }
    }
    return reinterpret_cast<const packet_nop*>(raw.data() + raw.size() - 8)->opcode == PACKET_NOP;
}

struct TpcElfBinary {
    std::vector<char> text;
    bool small_vlm = false;  // true when .tpc_metadata[4] != 0 (uses 64 KiB HW LUT + 16 KiB Small-VLM)
};

TpcElfBinary extract_elf_binary(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("ep4_direct: cannot open TPC object " + path);
    std::vector<char> buf((std::istreambuf_iterator<char>(f)), {});
    if (buf.size() < EI_NIDENT || std::memcmp(buf.data(), ELFMAG, SELFMAG) != 0) {
        throw std::runtime_error("ep4_direct: not an ELF file " + path);
    }
    TpcElfBinary res;
    bool found_text = false;
    if (buf[EI_CLASS] == ELFCLASS32) {
        if (buf.size() < sizeof(Elf32_Ehdr)) throw std::runtime_error("ep4_direct: truncated ELF32 " + path);
        const auto* eh = reinterpret_cast<const Elf32_Ehdr*>(buf.data());
        const auto* shs = reinterpret_cast<const Elf32_Shdr*>(buf.data() + eh->e_shoff);
        const char* shstr = buf.data() + shs[eh->e_shstrndx].sh_offset;
        for (uint16_t i = 0; i < eh->e_shnum; ++i) {
            const char* name = shstr + shs[i].sh_name;
            if (std::strcmp(name, ".text") == 0) {
                if (shs[i].sh_offset + shs[i].sh_size > buf.size()) {
                    throw std::runtime_error("ep4_direct: invalid .text bounds in " + path);
                }
                res.text.assign(buf.begin() + shs[i].sh_offset, buf.begin() + shs[i].sh_offset + shs[i].sh_size);
                found_text = true;
            } else if (std::strcmp(name, ".tpc_metadata") == 0) {
                if (shs[i].sh_size >= 5 && shs[i].sh_offset + shs[i].sh_size <= buf.size()) {
                    res.small_vlm = (static_cast<uint8_t>(buf[shs[i].sh_offset + 4]) != 0);
                }
            }
        }
    } else if (buf[EI_CLASS] == ELFCLASS64) {
        if (buf.size() < sizeof(Elf64_Ehdr)) throw std::runtime_error("ep4_direct: truncated ELF64 " + path);
        const auto* eh = reinterpret_cast<const Elf64_Ehdr*>(buf.data());
        const auto* shs = reinterpret_cast<const Elf64_Shdr*>(buf.data() + eh->e_shoff);
        const char* shstr = buf.data() + shs[eh->e_shstrndx].sh_offset;
        for (uint16_t i = 0; i < eh->e_shnum; ++i) {
            const char* name = shstr + shs[i].sh_name;
            if (std::strcmp(name, ".text") == 0) {
                if (shs[i].sh_offset + shs[i].sh_size > buf.size()) {
                    throw std::runtime_error("ep4_direct: invalid .text bounds in " + path);
                }
                res.text.assign(buf.begin() + shs[i].sh_offset, buf.begin() + shs[i].sh_offset + shs[i].sh_size);
                found_text = true;
            } else if (std::strcmp(name, ".tpc_metadata") == 0) {
                if (shs[i].sh_size >= 5 && shs[i].sh_offset + shs[i].sh_size <= buf.size()) {
                    res.small_vlm = (static_cast<uint8_t>(buf[shs[i].sh_offset + 4]) != 0);
                }
            }
        }
    } else {
        throw std::runtime_error("ep4_direct: unsupported ELF class in " + path);
    }
    if (!found_text) throw std::runtime_error("ep4_direct: .text section not found in " + path);
    return res;
}

std::array<uint32_t, 182> parse_mme_desc_text(const std::string& text) {
    std::array<uint32_t, 182> words{};
    auto set = [&](uint32_t off, uint32_t val) { words[(off - 8) / 4] = val; };

    auto slice = [&](const char* start, const char* end) -> std::string {
        const auto p0 = text.find(start);
        if (p0 == std::string::npos) throw std::runtime_error(std::string("mme_desc: missing ") + start);
        const auto p1 = text.find(end, p0 + std::strlen(start));
        if (p1 == std::string::npos) throw std::runtime_error(std::string("mme_desc: missing ") + end);
        return text.substr(p0 + std::strlen(start), p1 - (p0 + std::strlen(start)));
    };

    const struct {
        const char* s;
        const char* e;
        uint32_t off;
        uint32_t cnt;
    } sections[] = {
        {"Brains:", "Header:", 0x28, 2},
        {"Header:", "Ctrl:", 0x30, 2},
        {"Ctrl:", "Tensor: tensorA", 0x38, 2},
        {"Tensor: tensorA", "Tensor: tensorB", 0x40, 22},
        {"Tensor: tensorB", "Tensor: tensorCout", 0x98, 22},
        {"Tensor: tensorCout", "SyncObject:", 0xF0, 22},
        {"SyncObject:", "AguIn:", 0x148, 5},
    };
    const std::regex dw_re(R"(dw\[(\d+)\]\s*:\s*0x([0-9a-fA-F]+))");
    for (const auto& sec : sections) {
        const std::string blk = slice(sec.s, sec.e);
        uint32_t got = 0;
        for (std::sregex_iterator it(blk.begin(), blk.end(), dw_re), end; it != end; ++it) {
            const uint32_t idx = std::stoul((*it)[1]);
            const uint32_t val = uint32_t(std::stoull((*it)[2], nullptr, 16));
            if (idx >= sec.cnt) throw std::runtime_error("mme_desc: dw index out of range");
            set(sec.off + idx * 4, val);
            ++got;
        }
        if (got != sec.cnt) throw std::runtime_error(std::string("mme_desc: incomplete section ") + sec.s);
    }

    auto parse_agu = [&](const char* tag, uint32_t base, uint32_t cnt) {
        const std::regex agu_re(std::string(tag) + R"(\[(\d+)\]\[(MASTER|SLAVE)\]:\s*\[([^\]]+)\])");
        uint32_t got = 0;
        for (std::sregex_iterator it(text.begin(), text.end(), agu_re), end; it != end; ++it) {
            const uint32_t i = std::stoul((*it)[1]);
            const bool slave = (*it)[2] == "SLAVE";
            const std::string arr = (*it)[3];
            uint32_t j = 0;
            size_t pos = 0;
            while (pos < arr.size() && j < 5) {
                while (pos < arr.size() && (arr[pos] == ' ' || arr[pos] == ',')) ++pos;
                size_t next = arr.find(',', pos);
                if (next == std::string::npos) next = arr.size();
                const int64_t v = std::stoll(arr.substr(pos, next - pos));
                set(base + i * 40 + (slave ? 20u : 0u) + j * 4, uint32_t(v));
                pos = next + 1;
                ++j;
            }
            if (j != 5) throw std::runtime_error("mme_desc: AGU entry != 5 values");
            ++got;
        }
        if (got != cnt * 2) throw std::runtime_error(std::string("mme_desc: incomplete ") + tag);
    };
    parse_agu("aguIn", 0x15C, 5);
    parse_agu("aguOut", 0x22C, 2);

    auto find_hex = [&](const std::string& s, const std::string& pat) -> uint32_t {
        std::smatch m;
        if (!std::regex_search(s, m, std::regex(pat))) throw std::runtime_error("mme_desc: missing " + pat);
        return uint32_t(std::stoull(m[1], nullptr, 16));
    };
    set(0x224, find_hex(text, R"(spatialSizeMinus1A\s*:\s*0x([0-9a-fA-F]+))"));
    set(0x228, find_hex(text, R"(spatialSizeMinus1B\s*:\s*0x([0-9a-fA-F]+))"));
    set(0x27C, find_hex(text, R"(spatialSizeMinus1Cout\s*:\s*0x([0-9a-fA-F]+))"));

    const std::string conv = slice("Conv:", "OuterLoop:");
    set(0x280, find_hex(conv, R"(dw\[0\]:\s*0x([0-9a-fA-F]+))"));
    uint32_t h[4] = {};
    const std::regex w_re(R"(w\[([1-4])\]:\s*0x([0-9a-fA-F]+))");
    for (std::sregex_iterator it(conv.begin(), conv.end(), w_re), end; it != end; ++it) {
        h[std::stoul((*it)[1]) - 1] = uint32_t(std::stoull((*it)[2], nullptr, 16));
    }
    set(0x284, h[0] | (h[1] << 16));
    set(0x288, h[2] | (h[3] << 16));

    const std::string outer = slice("OuterLoop:", "numIterationsMinus1");
    set(0x28C, find_hex(outer, R"(dw:\s*0x([0-9a-fA-F]+))"));
    set(0x290, find_hex(text, R"(numIterationsMinus1\s*:\s*0x([0-9a-fA-F]+))"));

    const std::string rep = slice("SBRepeat:", "Fp8Bias:");
    set(0x294, find_hex(rep, R"(dw:\s*0x([0-9a-fA-F]+))"));

    const std::string bias = slice("Fp8Bias:", "AxiUserData:");
    const uint32_t ba = find_hex(bias, R"(a:\s*0x([0-9a-fA-F]+))");
    const uint32_t bb = find_hex(bias, R"(b:\s*0x([0-9a-fA-F]+))");
    const uint32_t bo = find_hex(bias, R"(out:\s*0x([0-9a-fA-F]+))");
    set(0x298, (ba & 0xfu) | ((bb & 0xfu) << 4) | ((bo & 0xfu) << 8));
    set(0x29C, kRateLimiter);

    // Zero base addresses and so0Addr (patched at plan build time).
    for (uint32_t off : {0x08u, 0x0cu, 0x10u, 0x14u, 0x18u, 0x1cu, 0x20u, 0x24u, 0x14cu}) set(off, 0);
    return words;
}

double now_us() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::micro>(clock::now().time_since_epoch()).count();
}

}  // namespace

MmeTemplate MmeTemplate::load_dir(const std::string& dir) {
    namespace fs = std::filesystem;
    MmeTemplate t;
    const std::regex fn_re(R"(act_(\d+)_mme_descriptor_dump_(\d+)\.txt$)");

    auto scan = [&](const fs::path& p) {
        if (!fs::is_directory(p)) return;
        for (const auto& entry : fs::directory_iterator(p)) {
            if (!entry.is_regular_file()) continue;
            const std::string name = entry.path().filename().string();
            std::smatch m;
            if (!std::regex_search(name, m, fn_re)) continue;
            std::ifstream f(entry.path());
            std::string text((std::istreambuf_iterator<char>(f)), {});
            MmeDesc d;
            d.act = uint32_t(std::stoul(m[1]));
            d.engine = uint32_t(std::stoul(m[2]));
            d.words = parse_mme_desc_text(text);
            if (d.signals()) ++t.signal_count;
            t.engine_mask |= (1u << d.engine);
            t.descs.push_back(d);
        }
    };

    scan(fs::path(dir));
    if (t.descs.empty()) {
        scan(fs::path(dir) / "mme_debug");
    }
    std::sort(t.descs.begin(), t.descs.end(), [](const MmeDesc& a, const MmeDesc& b) {
        return a.act != b.act ? a.act < b.act : a.engine < b.engine;
    });
    if (t.descs.empty()) {
        throw std::runtime_error("ep4_direct: no MME descriptors found in " + dir);
    }
    return t;
}

// ----------------------------------------------------------------------------- DirectRuntime

struct PreparedEcb {
    uint64_t meta_core_addr = 0;
    uint64_t code_dev_addr = 0;
    uint32_t group = 0;
    uint32_t code_off = 0;
    uint32_t code_size = 0;
    std::vector<uint32_t> engine_offsets;
    std::vector<char> shadow;
    bool dirty = false;
};

struct DirectRuntime::Impl {
    synDeviceId dev_id = 0;
    int fd = -1;
    uint64_t sram_base = 0;
    uint64_t sram_size = 0;

    scal_handle_t scal = nullptr;
    scal_stream_handle_t stream = nullptr;
    scal_host_fence_counter_handle_t fence = nullptr;
    scal_pool_handle_t host_pool = nullptr;
    scal_pool_handle_t hbm_pool = nullptr;
    scal_pool_handle_t bin_pool = nullptr;
    size_t hbm_pool_used_bytes = 0;
    size_t hbm_pool_plans = 0;

    // Phase M: 4 MiB HBM / 2 MiB Host slab sub-allocators eliminate SCAL buddy fragmentation (~2x -> 1.0x),
    // unlocking >220 MiB usable ECB space inside the 256 MiB hbm_shared pool & cutting ~1800 pool allocs to ~35.
    struct PoolSlab {
        scal_buffer_handle_t handle = nullptr;
        uint64_t raw_dev_addr = 0;
        uint64_t dev_addr = 0;
        uint64_t core_addr = 0;
        void* raw_host_addr = nullptr;
        void* host_addr = nullptr;
        size_t cap = 0;
        size_t used = 0;
        bool is_syn_hbm = false;
        bool is_pcie_host = false;
    };
    static constexpr size_t kCodeSlabBytes = 4u << 20;
    static constexpr size_t kMetaSlabBytes = 2u << 20;
    std::vector<PoolSlab> code_slabs;
    std::vector<PoolSlab> host_code_slabs;
    std::vector<PoolSlab> meta_slabs;

    static bool crosses_4g(uint64_t addr, size_t len) noexcept {
        return len > 0 && ((addr >> 32) != ((addr + len - 1ull) >> 32));
    }

    static bool fit_slab_no_4g_cross(uint64_t aligned_va, size_t cap, size_t req,
                                     uint64_t& use_base, size_t& use_cap) noexcept {
        if (!crosses_4g(aligned_va, cap)) {
            if (cap < req) return false;
            use_base = aligned_va;
            use_cap = cap;
            return true;
        }
        const uint64_t boundary = (aligned_va & ~0xffffffffull) + (1ull << 32);
        const size_t pre_cap = static_cast<size_t>(boundary - aligned_va);
        const size_t suf_cap = static_cast<size_t>((aligned_va + cap) - boundary);
        if (pre_cap >= suf_cap && pre_cap >= req) {
            use_base = aligned_va;
            use_cap = pre_cap;
            return true;
        }
        if (suf_cap >= req) {
            use_base = boundary;
            use_cap = suf_cap;
            return true;
        }
        if (pre_cap >= req) {
            use_base = aligned_va;
            use_cap = pre_cap;
            return true;
        }
        return false;
    }

    int alloc_host_code_slice(size_t bytes, void*& out_host_addr, uint64_t& out_dev_addr) {
        out_host_addr = nullptr;
        out_dev_addr = 0;
        const size_t sz = (bytes + 255ull) & ~255ull;
        if (sz == 0) return -1;
        static const int host_ecb_mode = []() {
            const char* e = std::getenv("EP4_DIRECT_HOST_ECB_MODE");
            return (e && *e) ? std::atoi(e) : 1;  // 1 = hlthunk host RAM (never starves SCAL host_pool for meta_slabs!)
        }();
        if (!host_code_slabs.empty()) {
            auto& sl = host_code_slabs.back();
            const uint64_t cand = sl.dev_addr + sl.used;
            if (sl.used + sz <= sl.cap && !crosses_4g(cand, sz)) {
                out_host_addr = static_cast<char*>(sl.host_addr) + sl.used;
                out_dev_addr = cand;
                sl.used += sz;
                return 0;
            }
        }
        const size_t slab_bytes = std::max<size_t>(kCodeSlabBytes, sz);
        if (host_ecb_mode == 0 && slab_bytes <= kCodeSlabBytes) {
            PoolSlab sl{};
            if (scal_allocate_aligned_buffer(host_pool, kCodeSlabBytes, 256, &sl.handle) == 0) {
                scal_buffer_info_t ci{};
                uint64_t use_base = 0;
                size_t use_cap = 0;
                if (scal_buffer_get_info(sl.handle, &ci) == 0 && ci.host_address != nullptr &&
                    ci.device_address != 0 && (ci.device_address % 256ull) == 0ull &&
                    fit_slab_no_4g_cross(ci.device_address, kCodeSlabBytes, sz, use_base, use_cap)) {
                    const size_t shift = static_cast<size_t>(use_base - ci.device_address);
                    sl.dev_addr = use_base;
                    sl.host_addr = static_cast<char*>(ci.host_address) + shift;
                    sl.cap = use_cap;
                    sl.used = sz;
                    out_host_addr = sl.host_addr;
                    out_dev_addr = sl.dev_addr;
                    host_code_slabs.push_back(sl);
                    return 0;
                }
                (void)scal_free_buffer(sl.handle);
                sl.handle = nullptr;
            }
        }
        // Fallback (or EP4_DIRECT_HOST_ECB_MODE=1): 4 KiB-aligned host RAM mapped directly into Gaudi2 MMU via hlthunk!
        if (fd >= 0) {
            const size_t map_bytes = (std::max<size_t>(kCodeSlabBytes, sz * 2ull) + 4095ull) & ~4095ull;
            void* raw_host = nullptr;
            if (::posix_memalign(&raw_host, 4096u, map_bytes) == 0 && raw_host != nullptr) {
                std::memset(raw_host, 0, map_bytes);
                const uint64_t raw_va = hlthunk_host_memory_map(fd, raw_host, 0ull, map_bytes);
                if (raw_va != 0ull) {
                    const uint64_t aligned_va = (raw_va + 255ull) & ~255ull;
                    const size_t pad = static_cast<size_t>(aligned_va - raw_va);
                    uint64_t use_base = 0;
                    size_t use_cap = 0;
                    if (map_bytes > pad &&
                        fit_slab_no_4g_cross(aligned_va, map_bytes - pad, sz, use_base, use_cap)) {
                        const size_t shift = static_cast<size_t>(use_base - raw_va);
                        PoolSlab sl{};
                        sl.raw_dev_addr = raw_va;
                        sl.dev_addr = use_base;
                        sl.raw_host_addr = raw_host;
                        sl.host_addr = static_cast<char*>(raw_host) + shift;
                        sl.cap = use_cap;
                        sl.used = sz;
                        sl.is_pcie_host = true;
                        out_host_addr = sl.host_addr;
                        out_dev_addr = sl.dev_addr;
                        host_code_slabs.push_back(sl);
                        return 0;
                    }
                    (void)hlthunk_memory_unmap(fd, raw_va);
                }
                std::free(raw_host);
            }
        }
        return -1;
    }

    int alloc_code_slice(size_t bytes, uint64_t& out_dev_addr, scal_buffer_handle_t& out_own) {
        out_dev_addr = 0;
        out_own = nullptr;
        const size_t sz = (bytes + 255ull) & ~255ull;
        static const bool prefer_syn = []() {
            const char* e = std::getenv("EP4_DIRECT_ECB_SYN_HBM");
            return e && *e && std::strcmp(e, "0") != 0;
        }();
        // Gaudi2 Engine ARC `process_static_desc_v2` adds 32-bit `addr_offset` to `recipe_base_lo[0]`
        // WITHOUT carrying into `CQ_PTR_HI_4`, so NO ECB slice may ever straddle a 4 GiB boundary!
        if (sz > 0 && sz <= kCodeSlabBytes) {
            if (!code_slabs.empty()) {
                auto& sl = code_slabs.back();
                const uint64_t cand = sl.dev_addr + sl.used;
                if (sl.used + sz <= sl.cap && !crosses_4g(cand, sz)) {
                    out_dev_addr = cand;
                    sl.used += sz;
                    return 0;
                }
            }
            PoolSlab sl{};
            if (!prefer_syn && scal_allocate_aligned_buffer(hbm_pool, kCodeSlabBytes, 256, &sl.handle) == 0) {
                scal_buffer_info_t ci{};
                uint64_t use_base = 0;
                size_t use_cap = 0;
                if (scal_buffer_get_info(sl.handle, &ci) == 0 && ci.device_address != 0 &&
                    fit_slab_no_4g_cross(ci.device_address, kCodeSlabBytes, sz, use_base, use_cap)) {
                    sl.dev_addr = use_base;
                    sl.cap = use_cap;
                    sl.used = sz;
                    out_dev_addr = sl.dev_addr;
                    code_slabs.push_back(sl);
                    return 0;
                }
                (void)scal_free_buffer(sl.handle);
                sl.handle = nullptr;
            }
            // Fallback (or explicit EP4_DIRECT_ECB_SYN_HBM=1): full 64-bit HBM VA via synDeviceMalloc!
            // Engine LowerQM CQ_PTR_LO_4/HI_4 (UPDATE_RECIPE_BASE_V2) fetches ECBs from any mapped HBM VA.
            // Over-allocate by 256 B for 256B alignment and split if the slab straddles a 4 GiB boundary.
            const size_t syn_req = std::max<size_t>(kCodeSlabBytes, sz * 2ull);
            uint64_t raw_va = 0;
            if (synDeviceMalloc(dev_id, syn_req + 256ull, 0, 0, &raw_va) == synSuccess && raw_va != 0) {
                const uint64_t aligned_va = (raw_va + 255ull) & ~255ull;
                uint64_t use_base = 0;
                size_t use_cap = 0;
                if (fit_slab_no_4g_cross(aligned_va, syn_req, sz, use_base, use_cap)) {
                    sl.raw_dev_addr = raw_va;
                    sl.dev_addr = use_base;
                    sl.cap = use_cap;
                    sl.used = sz;
                    sl.is_syn_hbm = true;
                    out_dev_addr = sl.dev_addr;
                    code_slabs.push_back(sl);
                    return 0;
                }
                (void)synDeviceFree(dev_id, raw_va, 0);
            }
        }
        const int rc = scal_allocate_aligned_buffer(hbm_pool, sz, 256, &out_own);
        if (rc == 0) {
            scal_buffer_info_t ci{};
            if (scal_buffer_get_info(out_own, &ci) == 0 && ci.device_address != 0 &&
                !crosses_4g(ci.device_address, sz)) {
                out_dev_addr = ci.device_address;
                return 0;
            }
            (void)scal_free_buffer(out_own);
            out_own = nullptr;
        }
        // Oversized (>kCodeSlabBytes) or 4G-straddling fallback via dedicated synDeviceMalloc
        if (sz > 0) {
            const size_t syn_req = sz * 2ull;
            uint64_t raw_va = 0;
            if (synDeviceMalloc(dev_id, syn_req + 256ull, 0, 0, &raw_va) == synSuccess && raw_va != 0) {
                const uint64_t aligned_va = (raw_va + 255ull) & ~255ull;
                uint64_t use_base = 0;
                size_t use_cap = 0;
                if (fit_slab_no_4g_cross(aligned_va, syn_req, sz, use_base, use_cap)) {
                    PoolSlab sl{};
                    sl.raw_dev_addr = raw_va;
                    sl.dev_addr = use_base;
                    sl.cap = use_cap;
                    sl.used = sz;
                    sl.is_syn_hbm = true;
                    out_dev_addr = sl.dev_addr;
                    code_slabs.push_back(sl);
                    return 0;
                }
                (void)synDeviceFree(dev_id, raw_va, 0);
            }
        }
        return rc ? rc : -1;
    }

    int alloc_meta_slice(size_t bytes, void*& out_host_addr, uint64_t& out_core_addr, scal_buffer_handle_t& out_own) {
        out_host_addr = nullptr;
        out_core_addr = 0;
        out_own = nullptr;
        const size_t sz = (bytes + 255ull) & ~255ull;
        if (sz > 0 && sz <= kMetaSlabBytes) {
            if (!meta_slabs.empty() && meta_slabs.back().used + sz <= meta_slabs.back().cap) {
                auto& sl = meta_slabs.back();
                out_host_addr = static_cast<char*>(sl.host_addr) + sl.used;
                out_core_addr = sl.core_addr + sl.used;
                sl.used += sz;
                return 0;
            }
            PoolSlab sl{};
            if (scal_allocate_aligned_buffer(host_pool, kMetaSlabBytes, 256, &sl.handle) == 0) {
                scal_buffer_info_t mi{};
                if (scal_buffer_get_info(sl.handle, &mi) == 0 && mi.host_address && mi.core_address &&
                    (mi.core_address % 256) == 0) {
                    sl.host_addr = mi.host_address;
                    sl.core_addr = mi.core_address;
                    sl.cap = kMetaSlabBytes;
                    sl.used = sz;
                    out_host_addr = sl.host_addr;
                    out_core_addr = sl.core_addr;
                    meta_slabs.push_back(sl);
                    return 0;
                }
                (void)scal_free_buffer(sl.handle);
            }
        }
        const int rc = scal_allocate_aligned_buffer(host_pool, sz, 256, &out_own);
        if (rc) return rc;
        scal_buffer_info_t mi{};
        if (scal_buffer_get_info(out_own, &mi) || !mi.host_address || !mi.core_address ||
            (mi.core_address % 256) != 0) {
            (void)scal_free_buffer(out_own);
            out_own = nullptr;
            return -1;
        }
        out_host_addr = mi.host_address;
        out_core_addr = mi.core_address;
        return 0;
    }
    scal_buffer_handle_t cmd_buf = nullptr;
    void* commands = nullptr;
    volatile const uint64_t* host_counter = nullptr;
    const uint64_t* host_request_counter = nullptr;

    uint32_t pi = 0;
    uint32_t run_start = 0;
    DirectRuntime::RingOccupancyTracker ring_tracker{};
    uint32_t sub_align = 1;
    uint32_t cmd_align = 64;
    uint32_t host_sob = 0;
    uint32_t sob_base = 0, sob_count = 0;
    uint32_t mon_base = 0, mon_count = 0;
    uint64_t sched_dccm_mq = 0;
    uint64_t host_sob_addr64 = 0;
    uint32_t chain_sob = 0;
    uint32_t chain_mon_fence = 0;
    uint32_t chain_mon_host = 0;
    uint32_t chain_mon_both = 0;
    static constexpr uint32_t kChainFenceId = 63;
    bool chain_enabled = false;

    // Phase L Batch 5C: Opt-in SM3 Long-SOB HCL external-CQ -> compute ARC fence[63] wait state
    bool ext_cq_wait_enabled = false;
    std::string ext_cq_name;
    scal_comp_group_handle_t ext_cq = nullptr;
    uint32_t ext_long_so_sm = 0;
    uint32_t ext_long_so_index = 0;
    uint64_t ext_sm_base = 0;
    uint32_t ext_mon_id = 0;
    uint64_t ext_dummy_sob_addr64 = 0;
    std::array<uint32_t, 3> ext_last_arm_hi{0u, 0u, 0u};

    std::array<uint64_t, 2048> mon_cfg{};
    std::array<uint8_t, 2048> mon_wr{};
    bool mon_rearm_only = true;

    std::map<std::string, uint64_t> isa_cache;
    std::map<uint64_t, bool> isa_small_vlm;
    std::map<uint64_t, size_t> isa_text_size;
    scal_buffer_handle_t isa_pack_buf = nullptr;
    uint64_t isa_pack_base = 0;
    size_t isa_pack_cap = 0;
    size_t isa_pack_used = 0;
    bool icache_dirty = false;
    uint64_t icache_flush_isa = 0;
    std::unique_ptr<DirectPlan> icache_flush_plan;
    synStreamHandle patch_stream = nullptr;
    void* patch_stage = nullptr;
    size_t patch_stage_cap = 0;
    std::vector<uint64_t> copy_srcs;
    std::vector<uint64_t> copy_sizes;
    std::vector<uint64_t> copy_dsts;

    synStreamHandle async_patch_stream = nullptr;
    void* async_patch_stage = nullptr;
    size_t async_patch_stage_cap = 0;
    std::vector<uint64_t> async_copy_srcs;
    std::vector<uint64_t> async_copy_sizes;
    std::vector<uint64_t> async_copy_dsts;
    std::vector<DirectPlan*> async_overflow_plans;
    bool async_patch_pending = false;

    // Bounded 2 x 8 MiB pinned ring for streaming large KV41 export/import without ballooning patch_stage!
    static constexpr size_t kKvStreamSlotBytes = 8u << 20;
    std::array<void*, 2> kv_stream_buf{nullptr, nullptr};
    std::array<synStreamHandle, 2> kv_stream{nullptr, nullptr};

    ~Impl() {
        icache_flush_plan.reset();
        for (int i = 0; i < 2; ++i) {
            if (kv_stream[i]) {
                (void)synStreamSynchronize(kv_stream[i]);
                (void)synStreamDestroy(kv_stream[i]);
            }
            if (kv_stream_buf[i]) (void)synHostFree(dev_id, kv_stream_buf[i], 0);
        }
        if (async_patch_stream) {
            if (async_patch_pending) (void)synStreamSynchronize(async_patch_stream);
            (void)synStreamDestroy(async_patch_stream);
        }
        if (async_patch_stage) (void)synHostFree(dev_id, async_patch_stage, 0);
        if (patch_stream) (void)synStreamDestroy(patch_stream);
        if (patch_stage) (void)synHostFree(dev_id, patch_stage, 0);
        for (auto& sl : code_slabs) {
            if (sl.is_syn_hbm) {
                if (sl.raw_dev_addr) (void)synDeviceFree(dev_id, sl.raw_dev_addr, 0);
            } else if (sl.handle) {
                (void)scal_free_buffer(sl.handle);
            }
        }
        for (auto& sl : host_code_slabs) {
            if (sl.is_pcie_host) {
                if (sl.raw_dev_addr && fd >= 0) (void)hlthunk_memory_unmap(fd, sl.raw_dev_addr);
                if (sl.raw_host_addr) std::free(sl.raw_host_addr);
            } else if (sl.handle) {
                (void)scal_free_buffer(sl.handle);
            }
        }
        for (auto& sl : meta_slabs) {
            if (sl.handle) (void)scal_free_buffer(sl.handle);
        }
    }

    void ensure_kv_stream_ring() {
        for (int i = 0; i < 2; ++i) {
            if (!kv_stream[i]) {
                syn_check(synStreamCreateGeneric(&kv_stream[i], dev_id, 0), "ep4_direct kv stream");
            }
            if (!kv_stream_buf[i]) {
                syn_check(synHostMalloc(dev_id, kKvStreamSlotBytes, 0, &kv_stream_buf[i]),
                          "ep4_direct kv stream pinned buf");
            }
        }
    }

    void ensure_patch_buf(size_t bytes) {
        if (!patch_stream) syn_check(synStreamCreateGeneric(&patch_stream, dev_id, 0), "ep4_direct patch stream");
        if (bytes > patch_stage_cap) {
            if (patch_stage) (void)synHostFree(dev_id, patch_stage, 0);
            patch_stage_cap = std::max<size_t>(bytes, 256u << 10);
            syn_check(synHostMalloc(dev_id, patch_stage_cap, 0, &patch_stage), "ep4_direct patch stage");
        }
    }

    void ensure_async_patch_buf(size_t bytes) {
        if (!async_patch_stream) {
            syn_check(synStreamCreateGeneric(&async_patch_stream, dev_id, 0), "ep4_direct async patch stream");
        }
        if (async_patch_pending) {
            sync_stream_low_latency(async_patch_stream, "ep4_direct prev async patch sync");
            async_patch_pending = false;
        }
        if (bytes > async_patch_stage_cap) {
            if (async_patch_stage) (void)synHostFree(dev_id, async_patch_stage, 0);
            async_patch_stage_cap = std::max<size_t>(bytes, 256u << 10);
            syn_check(synHostMalloc(dev_id, async_patch_stage_cap, 0, &async_patch_stage),
                      "ep4_direct async patch stage");
        }
    }

    void begin() { run_start = pi; }
    char* slot() { return static_cast<char*>(commands) + (pi & (kOwnRing - 1)); }
    uint32_t ring_free_bytes() const noexcept { return ring_tracker.free_bytes(pi, run_start); }

    void reserve(uint32_t bytes) {
        const uint32_t rem = cmd_align - (pi % cmd_align);
        const uint32_t pad = rem < bytes ? rem : 0;
        if (!ring_tracker.can_reserve(pi, run_start, pad + bytes)) {
            const uint32_t used_after = ring_tracker.used_bytes(pi, run_start) + pad + bytes;
            throw std::runtime_error("ep4_direct: SCAL command ring overflow (used=" + std::to_string(used_after) +
                                     " > " + std::to_string(kOwnBudget) +
                                     ", inflight=" + std::to_string(ring_tracker.count) + ")");
        }
        if (pad) {
            auto* nop = reinterpret_cast<sched_arc_cmd_nop_t*>(slot());
            nop->opcode = SCHED_COMPUTE_ARC_CMD_NOP;
            nop->padding_count = pad / 4 - 1;
            pi += pad;
        }
    }

    void append(const void* data, uint32_t bytes) {
        if (bytes > cmd_align || (bytes % 4) != 0) throw std::runtime_error("ep4_direct: bad SCAL cmd size");
        reserve(bytes);
        std::memcpy(slot(), data, bytes);
        pi += bytes;
    }

    void lbw(uint64_t addr, uint32_t val) {
        sched_arc_cmd_lbw_write_t w{};
        w.opcode = SCHED_COMPUTE_ARC_CMD_LBW_WRITE;
        w.dst_addr = uint32_t(addr);
        w.src_data = val;
        append(&w, sizeof(w));
    }

    void fence_wait(uint32_t fence_id, uint32_t target = 1) {
        sched_arc_cmd_fence_wait_t w{};
        w.opcode = SCHED_COMPUTE_ARC_CMD_FENCE_WAIT;
        w.fence_id = fence_id;
        w.target = target;
        append(&w, sizeof(w));
    }

    void cfg_chain_monitor_1(uint32_t monitor, uint32_t sob, uint64_t dst, uint32_t payload) {
        const uint64_t base = mmDCORE2_SYNC_MNGR_OBJS_BASE;
        packet_msg_short f{};
        f.mon_config_register.msb_sid = (sob / 8) >> 8;
        lbw(base + 0x10000 + monitor * 4, f.value);
        lbw(base + 0x8000 + monitor * 4, uint32_t(dst));
        lbw(base + 0xa000 + monitor * 4, uint32_t(dst >> 32));
        lbw(base + 0xc000 + monitor * 4, payload);
    }

    void cfg_chain_monitor_2(uint32_t monitor,
                             uint32_t sob,
                             uint64_t dst0,
                             uint32_t pay0,
                             uint64_t dst1,
                             uint32_t pay1) {
        const uint64_t base = mmDCORE2_SYNC_MNGR_OBJS_BASE;
        const uint64_t dsts[2] = {dst0, dst1};
        const uint32_t pays[2] = {pay0, pay1};
        for (uint32_t i = 0; i < 2; ++i) {
            packet_msg_short f{};
            f.mon_config_register.msb_sid = (sob / 8) >> 8;
            f.mon_config_register.wr_num = i ? 0 : 1;
            const uint32_t m = monitor + i;
            lbw(base + 0x10000 + m * 4, f.value);
            lbw(base + 0x8000 + m * 4, uint32_t(dsts[i]));
            lbw(base + 0xa000 + m * 4, uint32_t(dsts[i] >> 32));
            lbw(base + 0xc000 + m * 4, pays[i]);
        }
    }

    void arm_only(uint32_t monitor, uint32_t sob, uint32_t target) {
        const uint64_t base = mmDCORE2_SYNC_MNGR_OBJS_BASE;
        packet_msg_short f{};
        f.mon_arm_register.sync_group_id = sob / 8;
        f.mon_arm_register.mask = ~(1u << (sob & 7));
        f.mon_arm_register.mode = 0;  // >= target
        f.mon_arm_register.sync_value = target;
        lbw(base + 0xe000 + monitor * 4, f.value);
    }

    void submit(uint32_t host_credits = 1u) {
        if (!ring_tracker.push_submit(run_start, pi, host_credits)) {
            throw std::runtime_error("ep4_direct: too many concurrent in-flight SCAL submissions");
        }
        __sync_synchronize();
        const int rc = scal_stream_submit(stream, pi & (kOwnRing - 1), sub_align);
        if (rc) throw std::runtime_error("ep4_direct: scal_stream_submit failed rc=" + std::to_string(rc));
    }

    void wait_fence(uint64_t credits, uint64_t timeout_us = 2000000) {
        static const uint64_t kFenceSpinUs = []() -> uint64_t {
            const char* env = std::getenv("EP4_DIRECT_FENCE_SPIN_US");
            if (!env || !*env) return 1000u;
            char* end = nullptr;
            const unsigned long long v = std::strtoull(env, &end, 10);
            return (end && end != env) ? static_cast<uint64_t>(v) : 1000u;
        }();
        // Bounded user-space spin on the monotonic HW host_counter before calling into SCAL.
        // We ALWAYS call scal_host_fence_counter_wait afterwards so SCAL cleanly debits
        // host_request_counter (taking SCAL's instant already-satisfied path when complete).
        if (kFenceSpinUs > 0u && credits > 0u && host_counter != nullptr && host_request_counter != nullptr) {
            const uint64_t target = (*host_request_counter) + credits;
            if (*host_counter < target) {
                const uint64_t cap_us = std::min<uint64_t>(kFenceSpinUs, timeout_us);
                const auto deadline = std::chrono::steady_clock::now() + std::chrono::microseconds(cap_us);
                uint32_t iters = 0u;
                while (*host_counter < target) {
                    rt_cpu_relax();
                    if ((++iters & 63u) == 0u && std::chrono::steady_clock::now() >= deadline) break;
                }
            }
        }
        const int rc = scal_host_fence_counter_wait(fence, credits, timeout_us);
        if (rc) {
            const uint64_t cur = host_counter ? *host_counter : 0;
            throw std::runtime_error("ep4_direct: scal_host_fence_counter_wait failed rc=" + std::to_string(rc) +
                                     " (want=" + std::to_string(credits) + ", host_ctr=" + std::to_string(cur) + ")");
        }
        ring_tracker.pop_credits(credits);
    }

    void arm_monitor(uint32_t monitor, uint32_t sob, uint32_t target, uint64_t dst) {
        const uint64_t base = mmDCORE2_SYNC_MNGR_OBJS_BASE;
        packet_msg_short f{};
        const uint32_t sl = monitor % 2048;
        const uint64_t key = dst ^ (uint64_t((sob / 8) >> 8) << 1) ^ 1ull;
        if (!mon_rearm_only || mon_cfg[sl] != key || mon_wr[sl] != 0) {
            f.mon_config_register.msb_sid = (sob / 8) >> 8;
            lbw(base + 0x10000 + monitor * 4, f.value);
            lbw(base + 0x8000 + monitor * 4, uint32_t(dst));
            lbw(base + 0xa000 + monitor * 4, uint32_t(dst >> 32));
            lbw(base + 0xc000 + monitor * 4, 1);
            mon_cfg[sl] = key;
            mon_wr[sl] = 0;
        }
        f.value = 0;
        f.mon_arm_register.sync_group_id = sob / 8;
        f.mon_arm_register.mask = ~(1u << (sob & 7));
        f.mon_arm_register.mode = 0;
        f.mon_arm_register.sync_value = target;
        lbw(base + 0xe000 + monitor * 4, f.value);
    }

    void arm_monitor_multi(uint32_t monitor, uint32_t count, uint32_t sob, uint32_t target, const uint64_t* dsts) {
        const uint64_t base = mmDCORE2_SYNC_MNGR_OBJS_BASE;
        packet_msg_short f{};
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t m = monitor + i, sl = m % 2048;
            const uint8_t wr = i ? 0 : uint8_t(count - 1);
            const uint64_t key = dsts[i] ^ (uint64_t((sob / 8) >> 8) << 1) ^ 1ull;
            if (mon_rearm_only && mon_cfg[sl] == key && mon_wr[sl] == wr) continue;
            f.value = 0;
            f.mon_config_register.msb_sid = (sob / 8) >> 8;
            f.mon_config_register.wr_num = wr;
            lbw(base + 0x10000 + m * 4, f.value);
            lbw(base + 0x8000 + m * 4, uint32_t(dsts[i]));
            lbw(base + 0xa000 + m * 4, uint32_t(dsts[i] >> 32));
            lbw(base + 0xc000 + m * 4, 1);
            mon_cfg[sl] = key;
            mon_wr[sl] = wr;
        }
        f.value = 0;
        f.mon_arm_register.sync_group_id = sob / 8;
        f.mon_arm_register.mask = ~(1u << (sob & 7));
        f.mon_arm_register.mode = 0;
        f.mon_arm_register.sync_value = target;
        lbw(base + 0xe000 + monitor * 4, f.value);
    }

    void queue_ecb(const PreparedEcb& job) {
        struct {
            sched_arc_cmd_update_recipe_base_v2_t command;
            uint64_t address;
        } update{};
        update.command.opcode = SCHED_COMPUTE_ARC_CMD_UPDATE_RECIPE_BASE_V2;
        update.command.num_recipe_addrs = 1;
        update.command.num_engine_group_type = 1;
        // Gaudi2 compute Engine ARC firmware (compute.c: process_update_recipe_base_v2) ONLY
        // updates static_cq_addr_hi when recipe_base_index == 0, then unconditionally writes
        // static_cq_addr_hi to LowerQM CQ_PTR_HI_4. Using index 6 alone on a clean device leaves
        // CQ_PTR_HI_4 == 0 (PMMU fault on 0x00000000_<lo>). Synapse itself always sends indices
        // {0,1,2,7} on every RecipeLauncher::scalEnqueue, so index 0 is safe in all modes.
        update.command.recipe_base_index0 = 0;
        update.command.engine_group_type[0] = job.group;
        update.address = job.code_dev_addr;
        append(&update, sizeof(update));

        sched_arc_cmd_dispatch_compute_ecb_list_t dispatch{};
        dispatch.opcode = SCHED_COMPUTE_ARC_CMD_DISPATCH_COMPUTE_ECB_LIST_V3;
        dispatch.engine_group_type = job.group;
        dispatch.cmpt_stream_index = 3;
        dispatch.single_static_chunk = 1;
        dispatch.single_dynamic_chunk = 1;
        dispatch.static_ecb_list_offset = 1;
        dispatch.dynamic_ecb_list_addr_256 = job.meta_core_addr >> 8;
        append(&dispatch, sizeof(dispatch));
    }

    static void build_ecb_bytes(uint32_t group,
                                const std::vector<std::vector<char>>& programs,
                                std::vector<char>& combined,
                                std::vector<uint32_t>& offsets) {
        const uint32_t engines = uint32_t(programs.size());
        if (!engines || engines > 30) throw std::runtime_error("ep4_direct: bad engine count");
        offsets.clear();
        combined.clear();
        for (const auto& raw : programs) {
            if (!validate_static_program(raw, group)) {
                throw std::runtime_error("ep4_direct: static QMAN program validation failed");
            }
            combined.resize((combined.size() + 63) & ~size_t(63), 0);
            offsets.push_back(uint32_t(combined.size()));
            combined.insert(combined.end(), raw.begin(), raw.end());
        }
        combined.resize((combined.size() + 255) & ~size_t(255), 0);
    }

    static void fill_ecb_meta(void* meta_dst,
                              const std::vector<std::vector<char>>& programs,
                              const std::vector<uint32_t>& offsets) {
        const uint32_t engines = uint32_t(programs.size());
        std::memset(meta_dst, 0, 512);
        for (uint32_t part = 0; part < 2; ++part) {
            auto* sz = reinterpret_cast<eng_arc_cmd_list_size_t*>(static_cast<char*>(meta_dst) + 256 * part);
            sz->cmd_type = ECB_CMD_LIST_SIZE;
            sz->topology_start = 1;
            sz->list_size = 256;
        }
        auto* dyn = reinterpret_cast<eng_arc_cmd_nop_t*>(static_cast<char*>(meta_dst) + 4);
        dyn->cmd_type = ECB_CMD_NOP;
        dyn->switch_cq = 1;
        dyn->yield = 1;
        dyn->padding = 62;

        auto* entries = reinterpret_cast<eng_arc_cmd_static_desc_v2_t*>(static_cast<char*>(meta_dst) + 260);
        for (uint32_t i = 0; i < engines; ++i) {
            entries[i].cmd_type = ECB_CMD_STATIC_DESC_V2;
            entries[i].cpu_index = i;
            entries[i].addr_index = 0;
            entries[i].size = uint32_t(programs[i].size());
            entries[i].addr_offset = offsets[i];
            entries[i].yield = (i == engines - 1) ? 1 : 0;
        }
        const uint32_t used = 4 + engines * uint32_t(sizeof(*entries));
        auto* pad = reinterpret_cast<eng_arc_cmd_nop_t*>(static_cast<char*>(meta_dst) + 256 + used);
        pad->cmd_type = ECB_CMD_NOP;
        pad->padding = (256 - used) / 4 - 1;
    }

    void upload_and_verify(const std::vector<char>& all_code, uint64_t dst_dev_addr) {
        ensure_patch_buf(all_code.size());
        std::memcpy(patch_stage, all_code.data(), all_code.size());
        syn_check(synMemCopyAsync(patch_stream, reinterpret_cast<uintptr_t>(patch_stage), all_code.size(),
                                  dst_dev_addr, HOST_TO_DRAM),
                  "ep4_direct upload plan ECBs");
        syn_check(synStreamSynchronize(patch_stream), "ep4_direct sync upload plan ECBs");

        static const bool verify_rb =
            (std::getenv("EP4_DIRECT_VERIFY_ECB") != nullptr) || (std::getenv("G2E_DIRECT_VERIFY_ECB") != nullptr);
        if (verify_rb) {
            std::memset(patch_stage, 0, all_code.size());
            syn_check(synMemCopyAsync(patch_stream, dst_dev_addr, all_code.size(),
                                      reinterpret_cast<uintptr_t>(patch_stage), DRAM_TO_HOST),
                      "ep4_direct readback plan ECBs");
            syn_check(synStreamSynchronize(patch_stream), "ep4_direct sync readback plan ECBs");
            if (std::memcmp(patch_stage, all_code.data(), all_code.size()) != 0) {
                throw std::runtime_error("ep4_direct: plan ECB readback verification mismatch");
            }
        }
    }
};

DirectRuntime::DirectRuntime(synDeviceId dev_id) : impl_(std::make_unique<Impl>()) {
    auto& s = *impl_;
    s.dev_id = dev_id;
    synDeviceInfoV2 info{};
    syn_check(synDeviceGetInfoV2(s.dev_id, &info), "ep4_direct synDeviceGetInfoV2");
    s.fd = int(info.fd);
    s.sram_base = info.sramBaseAddress;
    s.sram_size = info.sramSize;

    if (scal_get_handle_from_fd(s.fd, &s.scal) || !s.scal) {
        throw std::runtime_error("ep4_direct: scal_get_handle_from_fd failed");
    }
    if (scal_get_stream_handle_by_name(s.scal, "mme_attention0", &s.stream)) {
        throw std::runtime_error(
            "ep4_direct: stream 'mme_attention0' not found (set SCAL_CONFIG_FILE_PATH=ep4/direct/scal-ep4-direct.json)");
    }
    if (scal_get_pool_handle_by_name(s.scal, "host_shared", &s.host_pool) ||
        scal_get_pool_handle_by_name(s.scal, "hbm_shared", &s.hbm_pool) ||
        scal_get_pool_handle_by_name(s.scal, "hbm_binary", &s.bin_pool)) {
        throw std::runtime_error("ep4_direct: missing SCAL memory pools (host_shared/hbm_shared/hbm_binary)");
    }
    if (scal_allocate_buffer(s.host_pool, kOwnRing, &s.cmd_buf)) {
        throw std::runtime_error("ep4_direct: cannot allocate 256 KiB command buffer");
    }
    scal_buffer_info_t mem{};
    if (scal_buffer_get_info(s.cmd_buf, &mem) || !mem.host_address) {
        throw std::runtime_error("ep4_direct: cmd_buf info failed");
    }
    std::memset(mem.host_address, 0, kOwnRing);
    if (scal_stream_set_commands_buffer(s.stream, s.cmd_buf)) {
        throw std::runtime_error("ep4_direct: scal_stream_set_commands_buffer failed");
    }

    struct {
        scal_stream_info_t info;
        unsigned char pad[512];
    } st{};
    if (scal_stream_get_info(s.stream, &st.info)) {
        throw std::runtime_error("ep4_direct: scal_stream_get_info failed");
    }
    s.sub_align = st.info.submission_alignment;
    s.cmd_align = st.info.command_alignment;
    s.commands = mem.host_address;

    if (scal_get_host_fence_counter_handle_by_name(s.scal, "mme_attention_fence0", &s.fence)) {
        throw std::runtime_error("ep4_direct: fence 'mme_attention_fence0' not found");
    }
    struct {
        scal_host_fence_counter_info_t info;
        unsigned char pad[512];
    } fi{};
    if (scal_host_fence_counter_get_info(s.fence, &fi.info) || fi.info.sm != 2) {
        throw std::runtime_error("ep4_direct: bad host fence info");
    }
    s.host_sob = fi.info.so_index;
    s.host_counter = fi.info.ctr;
    s.host_request_counter = fi.info.request_counter;

    scal_so_pool_handle_t sos = nullptr;
    scal_monitor_pool_handle_t mons = nullptr;
    if (scal_get_so_pool_handle_by_name(s.scal, "mme_attention_sos", &sos) ||
        scal_get_so_monitor_handle_by_name(s.scal, "mme_attention_monitors", &mons)) {
        throw std::runtime_error("ep4_direct: private SOB/monitor pools not found");
    }
    struct {
        scal_so_pool_info info;
        char pad[512];
    } si{};
    struct {
        scal_monitor_pool_info info;
        char pad[512];
    } mi{};
    if (scal_so_pool_get_info(sos, &si.info) || scal_monitor_pool_get_info(mons, &mi.info)) {
        throw std::runtime_error("ep4_direct: SOB/monitor pool info failed");
    }
    if (si.info.smIndex != 2 || mi.info.smIndex != 2 || si.info.size < 8 || mi.info.size < 64) {
        throw std::runtime_error("ep4_direct: unexpected SOB/monitor pool geometry");
    }
    s.sob_base = si.info.baseIdx;
    s.sob_count = si.info.size;
    s.mon_base = mi.info.baseIdx;
    s.mon_count = mi.info.size;
    s.host_sob_addr64 = (kMme0FenceAddr & ~0x3fffffffull) | (uint32_t(mmDCORE2_SYNC_MNGR_OBJS_BASE + s.host_sob * 4));
    s.chain_sob = s.sob_base + s.sob_count - 1;
    s.chain_mon_fence = s.mon_base + s.mon_count - 4;
    s.chain_mon_host = s.mon_base + s.mon_count - 3;
    s.chain_mon_both = s.mon_base + s.mon_count - 2;

    // 2-iteration NOP+SOB warmup (validates SCAL stream + host fence counter immediately).
    const uint32_t cbytes = s.sub_align < 16 ? 16 : s.sub_align;
    for (uint32_t run = 0; run < 2; ++run) {
        s.run_start = run * cbytes;
        auto* nop = reinterpret_cast<sched_arc_cmd_nop_t*>(static_cast<char*>(s.commands) + run * cbytes);
        nop->opcode = SCHED_COMPUTE_ARC_CMD_NOP;
        nop->padding_count = 0;
        auto* mk = reinterpret_cast<sched_arc_cmd_lbw_write_t*>(reinterpret_cast<char*>(nop) + 4);
        mk->opcode = SCHED_COMPUTE_ARC_CMD_LBW_WRITE;
        mk->dst_addr = uint32_t(mmDCORE2_SYNC_MNGR_OBJS_BASE + s.host_sob * 4);
        mk->src_data = 0x80000001u;
        if (cbytes > 16) {
            auto* pad = reinterpret_cast<sched_arc_cmd_nop_t*>(reinterpret_cast<char*>(nop) + 16);
            pad->opcode = SCHED_COMPUTE_ARC_CMD_NOP;
            pad->padding_count = (cbytes - 16) / 4 - 1;
        }
        s.pi = (run + 1) * cbytes;
        s.submit(1u);
        s.wait_fence(1);
    }
    s.run_start = s.pi;

    // Probe and pre-configure on-device SOB -> Scheduler ARC MON_EXP_FENCE_UPDATE -> FENCE_WAIT(63) chaining.
    const bool disable_chain =
        (std::getenv("EP4_DIRECT_NO_CHAIN") != nullptr) || (std::getenv("G2E_DIRECT_NO_CHAIN") != nullptr);
    if (!disable_chain && s.sob_count >= 16 && s.mon_count >= 1024 && st.info.scheduler_handle) {
        scal_control_core_info_t ci{};
        if (scal_control_core_get_info(st.info.scheduler_handle, &ci) == SCAL_SUCCESS &&
            ci.dccm_message_queue_address != 0) {
            s.sched_dccm_mq = ci.dccm_message_queue_address;
            sched_mon_exp_fence_t fmsg{};
            fmsg.opcode = MON_EXP_FENCE_UPDATE;
            fmsg.fence_id = Impl::kChainFenceId;
            const uint64_t base = mmDCORE2_SYNC_MNGR_OBJS_BASE;
            s.begin();
            s.cfg_chain_monitor_1(s.chain_mon_fence, s.chain_sob, s.sched_dccm_mq, fmsg.raw);
            s.cfg_chain_monitor_1(s.chain_mon_host, s.chain_sob, s.host_sob_addr64, 0x80000001u);
            s.cfg_chain_monitor_2(s.chain_mon_both, s.chain_sob, s.sched_dccm_mq, fmsg.raw,
                                  s.host_sob_addr64, 0x80000001u);
            // Self-test: chain_sob -> mon_fence -> FENCE_WAIT(63) -> chain_sob -> mon_both -> FENCE_WAIT(63) -> mon_host
            s.lbw(base + s.chain_sob * 4, 0);
            s.arm_only(s.chain_mon_fence, s.chain_sob, 1);
            s.lbw(base + s.chain_sob * 4, 0x80000001u);
            s.fence_wait(Impl::kChainFenceId, 1);
            s.lbw(base + s.chain_sob * 4, 0);
            s.arm_only(s.chain_mon_both, s.chain_sob, 1);
            s.lbw(base + s.chain_sob * 4, 0x80000001u);
            s.fence_wait(Impl::kChainFenceId, 1);
            s.lbw(base + s.chain_sob * 4, 0);
            s.arm_only(s.chain_mon_host, s.chain_sob, 1);
            s.lbw(base + s.chain_sob * 4, 0x80000001u);
            s.submit(2u);
            s.wait_fence(2, 500000);
            s.chain_enabled = true;
        }
    }
}

DirectRuntime::~DirectRuntime() = default;

synDeviceId DirectRuntime::device_id() const { return impl_->dev_id; }
int DirectRuntime::fd() const { return impl_->fd; }
uint64_t DirectRuntime::sram_base() const { return impl_->sram_base; }
uint64_t DirectRuntime::sram_size() const { return impl_->sram_size; }
uint32_t DirectRuntime::sob_base() const { return impl_->sob_base; }
uint32_t DirectRuntime::sob_count() const { return impl_->sob_count; }
uint32_t DirectRuntime::monitor_base() const { return impl_->mon_base; }
uint32_t DirectRuntime::monitor_count() const { return impl_->mon_count; }
uint32_t DirectRuntime::host_sob() const { return impl_->host_sob; }
bool DirectRuntime::chain_enabled() const { return impl_->chain_enabled; }
size_t DirectRuntime::hbm_pool_used_bytes() const { return impl_->hbm_pool_used_bytes; }
size_t DirectRuntime::hbm_pool_plans() const { return impl_->hbm_pool_plans; }
uint32_t DirectRuntime::ring_capacity_bytes() const { return impl_->ring_tracker.ring_bytes; }
uint32_t DirectRuntime::ring_high_water_bytes() const { return impl_->ring_tracker.high_water; }

DirectRuntime::LongSobMonitorWords DirectRuntime::encode_long_sob_monitor(uint32_t long_so_index,
                                                                          uint64_t target_ctr) {
    LongSobMonitorWords out{};
    packet_msg_short cfg{};
    cfg.mon_config_register.long_sob = 1u;
    cfg.mon_config_register.wr_num = 1u;  // Gaudi2 H6-3342 W/A: long monitor MUST fire >= 2 payloads!
    cfg.mon_config_register.msb_sid = (long_so_index / 8u) >> 8;
    cfg.mon_config_register.long_high_group = ((long_so_index & 7u) >= 4u) ? 1u : 0u;
    out.mon_config = cfg.value;

    // Match official Gaudi2 HclGraphSyncGaudi2::createMonArm(/*longMon=*/true):
    //   mask = 0 for all 4 chained long-SOB monitor words; sid = (long_so_index >> 3) & 0xff on word 0, 0 on words 1..3.
    for (uint32_t i = 0; i < 4u; ++i) {
        packet_msg_short arm{};
        arm.mon_arm_register.sync_group_id = (i == 0u) ? ((long_so_index / 8u) & 0xffu) : 0u;
        arm.mon_arm_register.mask = 0u;
        arm.mon_arm_register.mode = 0u;  // >= target
        arm.mon_arm_register.sync_value = static_cast<uint32_t>((target_ctr >> (15u * i)) & 0x7fffu);
        out.mon_arm[i] = arm.value;
    }
    return out;
}

bool DirectRuntime::init_hcl_dev_wait(const char* cq_name) {
    auto& s = *impl_;
    if (s.ext_cq_wait_enabled) return true;
    if (!s.chain_enabled || !s.scal || s.sched_dccm_mq == 0 || s.sob_count < 16) return false;

    // Prefer our dedicated private SM3 monitor pool (`mme_attention_ext_monitors` [1620..1636)) so DirectRuntime
    // NEVER shares monitors with SCAL's internal `wait_on_device_monitors` [1580..1620)!
    scal_monitor_pool_handle_t mph = nullptr;
    if (scal_get_so_monitor_handle_by_name(s.scal, "mme_attention_ext_monitors", &mph) != 0 || !mph) {
        if (scal_get_so_monitor_handle_by_name(s.scal, "wait_on_device_monitors", &mph) != 0 || !mph) {
            return false;
        }
    }
    struct {
        scal_monitor_pool_info info;
        char pad[512];
    } mp{};
    if (scal_monitor_pool_get_info(mph, &mp.info) != 0 || mp.info.size < 4u) {
        return false;
    }
    const uint32_t mon_id = (mp.info.baseIdx + mp.info.size - 4u) & ~3u;
    if (mon_id < mp.info.baseIdx || mon_id + 4u > mp.info.baseIdx + mp.info.size) {
        return false;
    }

    const char* default_cqs[] = {
        "network_completion_queue_external_00",
        "network_completion_queue_external_10",
        "network_completion_queue_external_20",
        "network_completion_queue_external_30",
        "network_completion_queue_external_0",
        "network_completion_queue_external_1",
        "network_completion_queue_external_2",
        "network_completion_queue_external_3",
    };
    std::vector<const char*> candidates;
    if (cq_name && *cq_name) {
        candidates.push_back(cq_name);
    } else {
        for (const char* n : default_cqs) candidates.push_back(n);
    }

    scal_comp_group_handle_t chosen_cg = nullptr;
    scal_completion_group_infoV3_t chosen_ci{};
    const char* chosen_name = nullptr;
    bool chosen_active = false;

    for (const char* name : candidates) {
        scal_comp_group_handle_t cg = nullptr;
        if (scal_get_completion_group_handle_by_name(s.scal, name, &cg) != 0 || !cg) continue;
        scal_completion_group_infoV3_t ci{};
        if (scal_completion_group_get_infoV3(cg, &ci) != 0) continue;
        if (ci.long_so_sm != mp.info.smIndex || ci.long_so_sm_base_addr == 0 || (ci.long_so_index & 3u) != 0u) {
            continue;
        }
        uint64_t exp_ctr = 0;
        (void)scal_completion_group_get_expected_ctr(cg, &exp_ctr);
        const bool is_active = (exp_ctr > 0 || ci.current_value > 0);
        if (!chosen_cg || (is_active && !chosen_active)) {
            chosen_cg = cg;
            chosen_ci = ci;
            chosen_name = name;
            chosen_active = is_active;
        }
    }
    if (!chosen_cg || !chosen_name) return false;

    // Pre-configure SM3 4-monitor long-SOB slot (mon_id + 0..3) with Gaudi2 H6-3342 2-payload workaround:
    //   payload 0 (mon_id + 0): MON_EXP_FENCE_UPDATE(kChainFenceId=63) -> compute scheduler ARC DCCM MQ
    //   payload 1 (mon_id + 1): dummy write 0 -> SCAL's dedicated `sos_pool_long_monitor_wa` (SM0 SOB 8184,
    //                           matching Synapse ScalMonitorBase — never aliases any DirectPlan SOB!).
    uint64_t dummy_addr64 = 0ull;
    scal_so_pool_handle_t wa_so_pool = nullptr;
    if (scal_get_so_pool_handle_by_name(s.scal, "sos_pool_long_monitor_wa", &wa_so_pool) == 0 && wa_so_pool) {
        struct {
            scal_so_pool_info info;
            char pad[512];
        } wi{};
        if (scal_so_pool_get_info(wa_so_pool, &wi.info) == 0) {
            uint64_t wa_sm_base = 0ull;
            switch (wi.info.dcoreIndex) {
                case 0u: wa_sm_base = mmDCORE0_SYNC_MNGR_OBJS_BASE; break;
                case 1u: wa_sm_base = mmDCORE1_SYNC_MNGR_OBJS_BASE; break;
                case 2u: wa_sm_base = mmDCORE2_SYNC_MNGR_OBJS_BASE; break;
                case 3u: wa_sm_base = mmDCORE3_SYNC_MNGR_OBJS_BASE; break;
                default: break;
            }
            if (wa_sm_base != 0ull) {
                dummy_addr64 = (kMme0FenceAddr & ~0x3fffffffull) | uint32_t(wa_sm_base + wi.info.baseIdx * 4u);
            }
        }
    }
    if (dummy_addr64 == 0ull) {
        const uint32_t dummy_sob = s.sob_base + s.sob_count - 2u;
        dummy_addr64 = (kMme0FenceAddr & ~0x3fffffffull) | uint32_t(mmDCORE2_SYNC_MNGR_OBJS_BASE + dummy_sob * 4u);
    }
    const auto lmw = encode_long_sob_monitor(chosen_ci.long_so_index, 0ull);
    sched_mon_exp_fence_t fmsg{};
    fmsg.opcode = MON_EXP_FENCE_UPDATE;
    fmsg.fence_id = Impl::kChainFenceId;

    const uint64_t sm3 = chosen_ci.long_so_sm_base_addr;
    s.begin();
    s.lbw(sm3 + 0x10000 + (mon_id + 0u) * 4u, lmw.mon_config);
    s.lbw(sm3 + 0x8000 + (mon_id + 0u) * 4u, uint32_t(s.sched_dccm_mq));
    s.lbw(sm3 + 0xa000 + (mon_id + 0u) * 4u, uint32_t(s.sched_dccm_mq >> 32));
    s.lbw(sm3 + 0xc000 + (mon_id + 0u) * 4u, fmsg.raw);
    s.lbw(sm3 + 0x10000 + (mon_id + 1u) * 4u, 0u);
    s.lbw(sm3 + 0x8000 + (mon_id + 1u) * 4u, uint32_t(dummy_addr64));
    s.lbw(sm3 + 0xa000 + (mon_id + 1u) * 4u, uint32_t(dummy_addr64 >> 32));
    s.lbw(sm3 + 0xc000 + (mon_id + 1u) * 4u, 0u);
    s.lbw(sm3 + 0x10000 + (mon_id + 2u) * 4u, 0u);
    s.lbw(sm3 + 0x10000 + (mon_id + 3u) * 4u, 0u);
    for (uint32_t i = 1u; i <= 3u; ++i) {
        s.lbw(sm3 + 0xe000 + (mon_id + i) * 4u, 0u);
    }
    s.lbw(mmDCORE2_SYNC_MNGR_OBJS_BASE + s.host_sob * 4u, 0x80000001u);
    s.submit(1u);
    s.wait_fence(1, 500000);

    s.ext_cq_wait_enabled = true;
    s.ext_cq_name = chosen_name;
    s.ext_cq = chosen_cg;
    s.ext_long_so_sm = chosen_ci.long_so_sm;
    s.ext_long_so_index = chosen_ci.long_so_index;
    s.ext_sm_base = sm3;
    s.ext_mon_id = mon_id;
    s.ext_dummy_sob_addr64 = dummy_addr64;
    s.ext_last_arm_hi = {0u, 0u, 0u};
    return true;
}

bool DirectRuntime::hcl_dev_wait_enabled() const { return impl_->ext_cq_wait_enabled; }
const char* DirectRuntime::hcl_dev_wait_cq_name() const { return impl_->ext_cq_name.c_str(); }

uint64_t DirectRuntime::hcl_ext_cq_expected_ctr() const {
    auto& s = *impl_;
    if (!s.ext_cq_wait_enabled || !s.ext_cq) {
        throw std::runtime_error("ep4_direct: hcl_ext_cq_expected_ctr called before init_hcl_dev_wait()");
    }
    uint64_t val = 0;
    const int rc = scal_completion_group_get_expected_ctr(s.ext_cq, &val);
    if (rc != 0) {
        throw std::runtime_error("ep4_direct: scal_completion_group_get_expected_ctr failed rc=" + std::to_string(rc));
    }
    return val;
}

uint64_t DirectRuntime::hcl_ext_cq_current_ctr() const {
    auto& s = *impl_;
    if (!s.ext_cq_wait_enabled || !s.ext_cq) return 0ull;
    scal_completion_group_infoV3_t ci{};
    if (scal_completion_group_get_infoV3(s.ext_cq, &ci) != 0) return 0ull;
    return ci.current_value;
}

uint64_t DirectRuntime::map_host_pcie(void* host_ptr, uint64_t bytes) const {
    if (!host_ptr || bytes == 0ull) return 0ull;
    return hlthunk_host_memory_map(impl_->fd, host_ptr, 0ull, bytes);
}

void DirectRuntime::unmap_host_pcie(uint64_t dev_va) const noexcept {
    if (dev_va != 0ull && impl_ && impl_->fd >= 0) {
        (void)hlthunk_memory_unmap(impl_->fd, dev_va);
    }
}

bool DirectRuntime::inspect_tpc_elf_small_vlm(const std::string& obj_path) {
    return extract_elf_binary(obj_path).small_vlm;
}

bool DirectRuntime::isa_uses_small_vlm(uint64_t isa) const {
    auto it = impl_->isa_small_vlm.find(isa);
    return it != impl_->isa_small_vlm.end() && it->second;
}

size_t DirectRuntime::isa_text_bytes(uint64_t isa) const {
    auto it = impl_->isa_text_size.find(isa);
    return it != impl_->isa_text_size.end() ? it->second : 0u;
}

void DirectRuntime::set_icache_flush_isa(uint64_t isa) {
    auto& s = *impl_;
    if (isa == 0ull || s.icache_flush_isa == isa) return;
    s.icache_flush_isa = isa;
    auto pl = std::make_unique<DirectPlan>(*this, 0);
    DirectTpcTensor dummy{};
    dummy.addr = isa;
    dummy.dtype = DType::I32;
    dummy.sizes[0] = 64u;
    dummy.sizes[1] = 1u;
    dummy.sizes[2] = 1u;
    dummy.sizes[3] = 1u;
    dummy.sizes[4] = 1u;
    const std::array<DirectTpcTensor, 1> ts = {dummy};
    pl->add_tpc(isa, ts, {}, 24u, 24u, -1, 0u, -1, 0x10fu, {}, {}, 0);
    pl->prepare();
    s.icache_flush_plan = std::move(pl);
    s.icache_dirty = true;
}

bool DirectRuntime::has_icache_flush_isa() const {
    return impl_->icache_flush_isa != 0ull && impl_->icache_flush_plan != nullptr;
}

void DirectRuntime::flush_icache_if_dirty() {
    auto& s = *impl_;
    if (!s.icache_dirty || !s.icache_flush_plan) return;
    s.icache_dirty = false;
    (void)s.icache_flush_plan->run();
}

uint64_t DirectRuntime::load_tpc_elf(const std::string& obj_path) {
    auto& s = *impl_;
    if (auto it = s.isa_cache.find(obj_path); it != s.isa_cache.end()) return it->second;
    const auto elf = extract_elf_binary(obj_path);
    const auto& isa = elf.text;
    if (isa.empty() || isa.size() > 262144) {
        throw std::runtime_error("ep4_direct: TPC ISA size out of range: " + std::to_string(isa.size()));
    }
    static const bool pack_isa = []() {
        const char* e = std::getenv("EP4_DIRECT_TPC_ICACHE_PREFETCH");
        return !(e && *e && std::strcmp(e, "0") == 0);
    }();
    uint64_t dev_addr = 0;
    size_t upload_sz = 0;
    if (pack_isa) {
        const size_t stride = (isa.size() + 255u) & ~size_t(255u);
        constexpr size_t kTailPad = 65536u;
        constexpr size_t kArenaCap = 8u << 20;  // 8 MiB contiguous bin_pool ISA arena (+64 KiB safe prefetch tail)
        if (!s.isa_pack_buf || s.isa_pack_used + stride + kTailPad > s.isa_pack_cap) {
            scal_buffer_handle_t buf = nullptr;
            if (scal_allocate_aligned_buffer(s.bin_pool, uint64_t(kArenaCap), 65536, &buf)) {
                throw std::runtime_error("ep4_direct: hbm_binary packed arena alloc failed");
            }
            scal_buffer_info_t bi{};
            if (scal_buffer_get_info(buf, &bi) || !bi.device_address) {
                throw std::runtime_error("ep4_direct: hbm_binary packed arena info failed");
            }
            s.isa_pack_buf = buf;
            s.isa_pack_base = bi.device_address;
            s.isa_pack_cap = kArenaCap;
            s.isa_pack_used = 0;
            // Zero the entire packed ISA arena (including 64 KiB prefetch tail) once at allocation!
            constexpr size_t kZeroChunk = 1u << 20;
            s.ensure_patch_buf(kZeroChunk);
            std::memset(s.patch_stage, 0, kZeroChunk);
            for (size_t off = 0; off < kArenaCap; off += kZeroChunk) {
                syn_check(synMemCopyAsync(s.patch_stream, reinterpret_cast<uintptr_t>(s.patch_stage),
                                          kZeroChunk, s.isa_pack_base + off, HOST_TO_DRAM),
                          "ep4_direct zero packed ISA arena");
            }
            syn_check(synStreamSynchronize(s.patch_stream), "ep4_direct sync zero packed ISA arena");
        }
        dev_addr = s.isa_pack_base + s.isa_pack_used;
        s.isa_pack_used += stride;
        upload_sz = stride;
    } else {
        const size_t alloc_sz = std::max<size_t>(65536, (isa.size() + 65535) & ~size_t(65535));
        scal_buffer_handle_t buf = nullptr;
        if (scal_allocate_aligned_buffer(s.bin_pool, uint64_t(alloc_sz), 8192, &buf)) {
            throw std::runtime_error("ep4_direct: hbm_binary alloc failed");
        }
        scal_buffer_info_t bi{};
        if (scal_buffer_get_info(buf, &bi) || !bi.device_address) {
            throw std::runtime_error("ep4_direct: hbm_binary info failed");
        }
        dev_addr = bi.device_address;
        upload_sz = alloc_sz;
    }
    void* host = nullptr;
    synStreamHandle upload = nullptr;
    syn_check(synHostMalloc(s.dev_id, upload_sz, 0, &host), "ep4_direct isa synHostMalloc");
    syn_check(synStreamCreateGeneric(&upload, s.dev_id, 0), "ep4_direct isa synStreamCreateGeneric");
    std::memset(host, 0, upload_sz);
    std::memcpy(host, isa.data(), isa.size());
    syn_check(synMemCopyAsync(upload, reinterpret_cast<uintptr_t>(host), upload_sz, dev_addr, HOST_TO_DRAM),
              "ep4_direct upload TPC ISA");
    syn_check(synStreamSynchronize(upload), "ep4_direct sync TPC ISA");
    (void)synStreamDestroy(upload);
    (void)synHostFree(s.dev_id, host, 0);
    s.isa_cache[obj_path] = dev_addr;
    s.isa_small_vlm[dev_addr] = elf.small_vlm;
    s.isa_text_size[dev_addr] = isa.size();
    s.icache_dirty = true;
    return dev_addr;
}

void DirectRuntime::copy_sync(uint64_t src, uint64_t dst, uint64_t bytes) const {
    if (!bytes || src == dst) return;
    auto& s = *impl_;
    s.ensure_patch_buf(0);
    syn_check(synMemCopyAsync(s.patch_stream, src, bytes, dst, DRAM_TO_DRAM), "ep4_direct copy D2D");
    sync_stream_low_latency(s.patch_stream, "ep4_direct copy sync");
}

void DirectRuntime::copy_batch_sync(std::span<const CopySpan> ops) const {
    if (ops.empty()) return;
    auto& s = *impl_;
    s.ensure_patch_buf(0);
    s.copy_srcs.clear();
    s.copy_sizes.clear();
    s.copy_dsts.clear();
    s.copy_srcs.reserve(ops.size());
    s.copy_sizes.reserve(ops.size());
    s.copy_dsts.reserve(ops.size());
    for (const auto& op : ops) {
        if (!op.bytes || op.src == op.dst) continue;
        s.copy_srcs.push_back(op.src);
        s.copy_sizes.push_back(op.bytes);
        s.copy_dsts.push_back(op.dst);
    }
    if (s.copy_srcs.empty()) return;
    if (s.copy_srcs.size() == 1u) {
        syn_check(synMemCopyAsync(s.patch_stream, s.copy_srcs[0], s.copy_sizes[0], s.copy_dsts[0], DRAM_TO_DRAM),
                  "ep4_direct copy_batch_sync");
    } else {
        syn_check(synMemCopyAsyncMultiple(s.patch_stream,
                                          s.copy_srcs.data(),
                                          s.copy_sizes.data(),
                                          s.copy_dsts.data(),
                                          DRAM_TO_DRAM,
                                          static_cast<uint64_t>(s.copy_srcs.size())),
                  "ep4_direct copy_batch_sync multi");
    }
    sync_stream_low_latency(s.patch_stream, "ep4_direct copy_batch_sync sync");
}

void DirectRuntime::upload_sync(const void* host_src, uint64_t dev_dst, uint64_t bytes) {
    if (!bytes) return;
    auto& s = *impl_;
    s.ensure_patch_buf(bytes);
    std::memcpy(s.patch_stage, host_src, bytes);
    syn_check(synMemCopyAsync(s.patch_stream, reinterpret_cast<uintptr_t>(s.patch_stage), bytes, dev_dst, HOST_TO_DRAM),
              "ep4_direct upload_sync");
    sync_stream_low_latency(s.patch_stream, "ep4_direct upload_sync sync");
}

void DirectRuntime::download_sync(uint64_t dev_src, void* host_dst, uint64_t bytes) {
    if (!bytes) return;
    auto& s = *impl_;
    s.ensure_patch_buf(bytes);
    syn_check(synMemCopyAsync(s.patch_stream, dev_src, bytes, reinterpret_cast<uintptr_t>(s.patch_stage), DRAM_TO_HOST),
              "ep4_direct download_sync");
    sync_stream_low_latency(s.patch_stream, "ep4_direct download_sync sync");
    std::memcpy(host_dst, s.patch_stage, bytes);
}

void DirectRuntime::upload_pinned_sync(const HostMem& host_src, uint64_t dev_dst, uint64_t bytes) {
    upload_pinned_offset_sync(host_src, 0ull, dev_dst, bytes);
}

void DirectRuntime::upload_pinned_offset_sync(const HostMem& host_src,
                                              uint64_t host_off,
                                              uint64_t dev_dst,
                                              uint64_t bytes) {
    if (!bytes) return;
    if (!host_src.data() || host_off > host_src.size() || bytes > host_src.size() - host_off) {
        throw std::invalid_argument("ep4_direct upload_pinned_offset_sync: host_src too small");
    }
    auto& s = *impl_;
    s.ensure_patch_buf(0);
    syn_check(synMemCopyAsync(s.patch_stream,
                              reinterpret_cast<uintptr_t>(host_src.data()) + host_off,
                              bytes,
                              dev_dst,
                              HOST_TO_DRAM),
              "ep4_direct upload_pinned_offset_sync");
    sync_stream_low_latency(s.patch_stream, "ep4_direct upload_pinned_offset_sync sync");
}

void DirectRuntime::upload_pinned_batch_sync(std::span<const UploadSpan> pinned_ops) {
    auto& s = *impl_;
    s.ensure_patch_buf(0);
    s.copy_srcs.clear();
    s.copy_sizes.clear();
    s.copy_dsts.clear();
    s.copy_srcs.reserve(pinned_ops.size());
    s.copy_sizes.reserve(pinned_ops.size());
    s.copy_dsts.reserve(pinned_ops.size());
    for (const auto& op : pinned_ops) {
        if (!op.bytes || !op.host_src) continue;
        s.copy_srcs.push_back(reinterpret_cast<uintptr_t>(op.host_src));
        s.copy_sizes.push_back(op.bytes);
        s.copy_dsts.push_back(op.dev_dst);
    }
    if (s.copy_srcs.empty()) return;
    if (s.copy_srcs.size() == 1u) {
        syn_check(synMemCopyAsync(s.patch_stream, s.copy_srcs[0], s.copy_sizes[0], s.copy_dsts[0], HOST_TO_DRAM),
                  "ep4_direct upload_pinned_batch_sync");
    } else {
        syn_check(synMemCopyAsyncMultiple(s.patch_stream,
                                          s.copy_srcs.data(),
                                          s.copy_sizes.data(),
                                          s.copy_dsts.data(),
                                          HOST_TO_DRAM,
                                          static_cast<uint64_t>(s.copy_srcs.size())),
                  "ep4_direct upload_pinned_batch_sync multi");
    }
    sync_stream_low_latency(s.patch_stream, "ep4_direct upload_pinned_batch_sync sync");
}

void DirectRuntime::download_pinned_sync(uint64_t dev_src, HostMem& host_dst, uint64_t bytes) {
    if (!bytes) return;
    if (!host_dst.data() || bytes > host_dst.size()) {
        throw std::invalid_argument("ep4_direct download_pinned_sync: host_dst too small");
    }
    auto& s = *impl_;
    s.ensure_patch_buf(0);
    syn_check(synMemCopyAsync(s.patch_stream, dev_src, bytes, reinterpret_cast<uintptr_t>(host_dst.data()), DRAM_TO_HOST),
              "ep4_direct download_pinned_sync");
    sync_stream_low_latency(s.patch_stream, "ep4_direct download_pinned_sync sync");
}

void DirectRuntime::download_pinned_batch_sync(std::span<const DownloadSpan> pinned_ops) {
    auto& s = *impl_;
    s.ensure_patch_buf(0);
    s.copy_srcs.clear();
    s.copy_sizes.clear();
    s.copy_dsts.clear();
    s.copy_srcs.reserve(pinned_ops.size());
    s.copy_sizes.reserve(pinned_ops.size());
    s.copy_dsts.reserve(pinned_ops.size());
    for (const auto& op : pinned_ops) {
        if (!op.bytes || !op.host_dst) continue;
        s.copy_srcs.push_back(op.dev_src);
        s.copy_sizes.push_back(op.bytes);
        s.copy_dsts.push_back(reinterpret_cast<uintptr_t>(op.host_dst));
    }
    if (s.copy_srcs.empty()) return;
    if (s.copy_srcs.size() == 1u) {
        syn_check(synMemCopyAsync(s.patch_stream, s.copy_srcs[0], s.copy_sizes[0], s.copy_dsts[0], DRAM_TO_HOST),
                  "ep4_direct download_pinned_batch_sync");
    } else {
        syn_check(synMemCopyAsyncMultiple(s.patch_stream,
                                          s.copy_srcs.data(),
                                          s.copy_sizes.data(),
                                          s.copy_dsts.data(),
                                          DRAM_TO_HOST,
                                          static_cast<uint64_t>(s.copy_srcs.size())),
                  "ep4_direct download_pinned_batch_sync multi");
    }
    sync_stream_low_latency(s.patch_stream, "ep4_direct download_pinned_batch_sync sync");
}

void DirectRuntime::upload_batch_sync(std::span<const UploadSpan> ops) {
    size_t total = 0;
    size_t count = 0;
    for (const auto& op : ops) {
        if (op.bytes && op.host_src) {
            total += (static_cast<size_t>(op.bytes) + 63u) & ~size_t(63u);
            ++count;
        }
    }
    if (!total) return;
    auto& s = *impl_;
    s.ensure_patch_buf(total);
    s.copy_srcs.clear();
    s.copy_sizes.clear();
    s.copy_dsts.clear();
    s.copy_srcs.reserve(count);
    s.copy_sizes.reserve(count);
    s.copy_dsts.reserve(count);
    size_t off = 0;
    for (const auto& op : ops) {
        if (!op.bytes || !op.host_src) continue;
        std::memcpy(static_cast<char*>(s.patch_stage) + off, op.host_src, static_cast<size_t>(op.bytes));
        s.copy_srcs.push_back(reinterpret_cast<uintptr_t>(s.patch_stage) + off);
        s.copy_sizes.push_back(op.bytes);
        s.copy_dsts.push_back(op.dev_dst);
        off += (static_cast<size_t>(op.bytes) + 63u) & ~size_t(63u);
    }
    if (s.copy_srcs.size() == 1u) {
        syn_check(synMemCopyAsync(s.patch_stream, s.copy_srcs[0], s.copy_sizes[0], s.copy_dsts[0], HOST_TO_DRAM),
                  "ep4_direct upload_batch_sync");
    } else {
        syn_check(synMemCopyAsyncMultiple(s.patch_stream,
                                          s.copy_srcs.data(),
                                          s.copy_sizes.data(),
                                          s.copy_dsts.data(),
                                          HOST_TO_DRAM,
                                          static_cast<uint64_t>(s.copy_srcs.size())),
                  "ep4_direct upload_batch_sync multi");
    }
    sync_stream_low_latency(s.patch_stream, "ep4_direct upload_batch_sync sync");
}

void DirectRuntime::download_batch_sync(std::span<const DownloadSpan> ops) {
    size_t total = 0;
    size_t count = 0;
    for (const auto& op : ops) {
        if (op.bytes && op.host_dst) {
            total += (static_cast<size_t>(op.bytes) + 63u) & ~size_t(63u);
            ++count;
        }
    }
    if (!total) return;
    auto& s = *impl_;
    s.ensure_patch_buf(total);
    s.copy_srcs.clear();
    s.copy_sizes.clear();
    s.copy_dsts.clear();
    s.copy_srcs.reserve(count);
    s.copy_sizes.reserve(count);
    s.copy_dsts.reserve(count);
    size_t off = 0;
    for (const auto& op : ops) {
        if (!op.bytes || !op.host_dst) continue;
        s.copy_srcs.push_back(op.dev_src);
        s.copy_sizes.push_back(op.bytes);
        s.copy_dsts.push_back(reinterpret_cast<uintptr_t>(s.patch_stage) + off);
        off += (static_cast<size_t>(op.bytes) + 63u) & ~size_t(63u);
    }
    if (s.copy_srcs.size() == 1u) {
        syn_check(synMemCopyAsync(s.patch_stream, s.copy_srcs[0], s.copy_sizes[0], s.copy_dsts[0], DRAM_TO_HOST),
                  "ep4_direct download_batch_sync");
    } else {
        syn_check(synMemCopyAsyncMultiple(s.patch_stream,
                                          s.copy_srcs.data(),
                                          s.copy_sizes.data(),
                                          s.copy_dsts.data(),
                                          DRAM_TO_HOST,
                                          static_cast<uint64_t>(s.copy_srcs.size())),
                  "ep4_direct download_batch_sync multi");
    }
    sync_stream_low_latency(s.patch_stream, "ep4_direct download_batch_sync sync");
    off = 0;
    for (const auto& op : ops) {
        if (!op.bytes || !op.host_dst) continue;
        std::memcpy(op.host_dst, static_cast<const char*>(s.patch_stage) + off, static_cast<size_t>(op.bytes));
        off += (static_cast<size_t>(op.bytes) + 63u) & ~size_t(63u);
    }
}

void DirectRuntime::upload_batch_stream_sync(std::span<const UploadSpan> ops) {
    auto& s = *impl_;
    s.ensure_kv_stream_ring();
    constexpr size_t kCap = Impl::kKvStreamSlotBytes;

    std::array<bool, 2> in_flight{false, false};
    std::array<std::vector<uint64_t>, 2> srcs, sizes, dsts;
    int slot = 0;
    size_t cur_off = 0;

    auto flush_slot = [&]() {
        if (srcs[slot].empty()) return;
        if (srcs[slot].size() == 1u) {
            syn_check(synMemCopyAsync(s.kv_stream[slot], srcs[slot][0], sizes[slot][0], dsts[slot][0], HOST_TO_DRAM),
                      "ep4_direct upload_batch_stream_sync");
        } else {
            syn_check(synMemCopyAsyncMultiple(s.kv_stream[slot],
                                              srcs[slot].data(),
                                              sizes[slot].data(),
                                              dsts[slot].data(),
                                              HOST_TO_DRAM,
                                              static_cast<uint64_t>(srcs[slot].size())),
                      "ep4_direct upload_batch_stream_sync multi");
        }
        in_flight[slot] = true;
        slot ^= 1;
        if (in_flight[slot]) {
            sync_stream_low_latency(s.kv_stream[slot], "ep4_direct upload_batch_stream_sync sync");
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
            if (cur_off >= kCap) flush_slot();
            const size_t avail = kCap - cur_off;
            const size_t chunk = static_cast<size_t>(std::min<uint64_t>(rem, avail));
            std::memcpy(static_cast<uint8_t*>(s.kv_stream_buf[slot]) + cur_off, ptr, chunk);
            srcs[slot].push_back(reinterpret_cast<uintptr_t>(s.kv_stream_buf[slot]) + cur_off);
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
            sync_stream_low_latency(s.kv_stream[i], "ep4_direct upload_batch_stream_sync drain");
            in_flight[i] = false;
        }
    }
}

void DirectRuntime::nt_stream_memcpy(void* dst, const void* src, size_t bytes) noexcept {
    if (!dst || !src || bytes == 0u) return;
#if defined(__x86_64__)
    if (bytes < 4096u) {
        std::memcpy(dst, src, bytes);
        return;
    }
    static const bool has_avx512 = []() noexcept {
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx512f") != 0;
    }();
    auto* d = static_cast<uint8_t*>(dst);
    const auto* s = static_cast<const uint8_t*>(src);
    if (has_avx512) {
        nt_copy_avx512(d, s, bytes);
    } else {
        nt_copy_sse2(d, s, bytes);
    }
    _mm_sfence();
#else
    std::memcpy(dst, src, bytes);
#endif
}

void DirectRuntime::download_batch_stream_sync(std::span<const DownloadSpan> ops, bool non_temporal) {
    auto& s = *impl_;
    s.ensure_kv_stream_ring();
    constexpr size_t kCap = Impl::kKvStreamSlotBytes;

    struct PendingCopy {
        void* host_dst = nullptr;
        size_t buf_off = 0;
        size_t bytes = 0;
    };
    std::array<bool, 2> in_flight{false, false};
    std::array<std::vector<uint64_t>, 2> srcs, sizes, dsts;
    std::array<std::vector<PendingCopy>, 2> pending;
    int slot = 0;
    size_t cur_off = 0;

    auto drain_slot = [&](int idx) {
        if (!in_flight[idx]) return;
        sync_stream_low_latency(s.kv_stream[idx], "ep4_direct download_batch_stream_sync sync");
        in_flight[idx] = false;
        const auto* base = static_cast<const uint8_t*>(s.kv_stream_buf[idx]);
        if (non_temporal) {
            for (const auto& pc : pending[idx]) {
                nt_stream_memcpy(pc.host_dst, base + pc.buf_off, pc.bytes);
            }
        } else {
            for (const auto& pc : pending[idx]) {
                std::memcpy(pc.host_dst, base + pc.buf_off, pc.bytes);
            }
        }
        pending[idx].clear();
    };

    auto flush_slot = [&]() {
        if (srcs[slot].empty()) return;
        if (srcs[slot].size() == 1u) {
            syn_check(synMemCopyAsync(s.kv_stream[slot], srcs[slot][0], sizes[slot][0], dsts[slot][0], DRAM_TO_HOST),
                      "ep4_direct download_batch_stream_sync");
        } else {
            syn_check(synMemCopyAsyncMultiple(s.kv_stream[slot],
                                              srcs[slot].data(),
                                              sizes[slot].data(),
                                              dsts[slot].data(),
                                              DRAM_TO_HOST,
                                              static_cast<uint64_t>(srcs[slot].size())),
                      "ep4_direct download_batch_stream_sync multi");
        }
        in_flight[slot] = true;
        slot ^= 1;
        drain_slot(slot);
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
            if (cur_off >= kCap) flush_slot();
            const size_t avail = kCap - cur_off;
            const size_t chunk = static_cast<size_t>(std::min<uint64_t>(rem, avail));
            srcs[slot].push_back(src);
            sizes[slot].push_back(chunk);
            dsts[slot].push_back(reinterpret_cast<uintptr_t>(s.kv_stream_buf[slot]) + cur_off);
            pending[slot].push_back({ptr, cur_off, chunk});
            cur_off = (cur_off + chunk + 63u) & ~size_t(63u);
            ptr += chunk;
            src += chunk;
            rem -= chunk;
            if (rem > 0) flush_slot();
        }
    }
    flush_slot();
    drain_slot(0);
    drain_slot(1);
}

std::vector<float> DirectRuntime::interleave_f32_scales(std::span<const float> src) {
    if ((src.size() % 64) != 0) {
        throw std::invalid_argument("ep4_direct::interleave_f32_scales: size must be multiple of 64");
    }
    std::vector<float> out(src.size());
    const size_t full = src.size() & ~size_t(127);
    for (size_t base = 0; base < full; base += 128) {
        for (size_t k = 0; k < 64; ++k) {
            out[base + k] = src[base + 2 * k];
            out[base + 64 + k] = src[base + 2 * k + 1];
        }
    }
    // Preserve linear trailing 64-element half-chunk (e.g., TP4 I=576 = 4*128 + 64) for SW_LINEAR tail loads.
    for (size_t i = full; i < src.size(); ++i) {
        out[i] = src[i];
    }
    return out;
}

// ----------------------------------------------------------------------------- DirectPlan

struct DirectPlan::Impl {
    DirectRuntime& rt;
    struct PatchLoc {
        uint32_t stage = 0;
        uint32_t chunk = 0;
        uint32_t engine = 0;
        uint32_t off_lo = 0;
        uint32_t off_hi = 0;
    };
    struct SrfPatchLoc {
        uint32_t stage = 0;
        uint32_t chunk = 0;
        uint32_t engine = 0;
        uint32_t off = 0;
    };
    struct Stage {
        uint32_t group = 0;  // SCAL_MME_COMPUTE_GROUP or SCAL_TPC_COMPUTE_GROUP
        std::vector<std::vector<std::vector<char>>> chunks;
        std::vector<std::vector<char>> cur;
        uint32_t cnt[2] = {0, 0};
        bool fence_added[2] = {false, false};
        int wait_sob = -1;
        uint32_t wait_target = 0;
        uint32_t engine_mask = 0;
        uint32_t mon_first = 0;
        std::vector<PreparedEcb> ecbs;

        void flush_mme_chunk() {
            if (!cnt[0] && !cnt[1]) return;
            for (uint32_t e = 0; e < 2; ++e) push_finish(cur[e], false);
            chunks.push_back(std::move(cur));
            cur.assign(2, {});
            cnt[0] = cnt[1] = 0;
        }
    };
    std::vector<Stage> stages;
    std::map<int, std::vector<PatchLoc>> patches;
    std::map<int, std::vector<SrfPatchLoc>> srf_patches;
    uint32_t max_sob_used = 0;
    uint32_t host_credits = 0;
    std::array<uint32_t, 128> sob_emitted{};
    std::array<uint64_t, 24> last_tpc_isa{};
    std::array<uint64_t, 24> last_icache_win{};
    std::array<uint64_t, 24> last_icache_win_end{};
    // Split monitor pools so MME and TPC monitors never collide across different plans (100% mon_cfg cache hits):
    //   MME monitors: [0 .. 99]     (50 MME stages x 2 engines -> covers 1-plan k=48 FP8-MoE!)
    //   TPC monitors: [100 .. 1019] (920 TPC monitors: 38x24=912, 46x20=920, 50x18=900; 1020..1023 chain)
    static constexpr uint32_t kMmeMonLimit = 100;
    uint32_t next_mme_mon = 0;
    uint32_t next_tpc_mon = kMmeMonLimit;
    scal_buffer_handle_t plan_meta = nullptr;
    scal_buffer_handle_t plan_code = nullptr;
    size_t plan_code_bytes = 0;
    uint64_t code_dev_base = 0;
    void* pinned_shadow = nullptr;
    size_t pinned_shadow_bytes = 0;
    DirectRuntime::FlatPatchTable flat_patches;
    std::vector<std::pair<uint32_t, uint32_t>> pinned_patch_spans;  // coalesced (off, size) of patchable ECBs only!
    uint32_t max_cmd_bytes = 0u;
    bool host_code = false;
    bool host_code_active = false;
    bool prepared = false;
    bool any_dirty = false;
    std::vector<PreparedEcb*> dirty_ecbs;

    void populate_flat_patches(std::vector<std::pair<uint32_t, uint32_t>>* out_raw_spans) {
        flat_patches.clear();
        if (!patches.empty()) {
            // std::map keys are sorted: begin()->first is min_tag, rbegin()->first is max_tag.
            flat_patches.init_range(patches.begin()->first, patches.rbegin()->first);
        }
        for (const auto& [tag, locs] : patches) {
            auto& dst = flat_patches.bucket(tag);
            dst.reserve(locs.size());
            for (const auto& loc : locs) {
                const auto& ecb = stages[loc.stage].ecbs[loc.chunk];
                const uint32_t base_off = ecb.code_off + ecb.engine_offsets[loc.engine];
                dst.push_back({base_off + loc.off_lo, base_off + loc.off_hi});
                if (out_raw_spans) {
                    out_raw_spans->push_back({ecb.code_off, ecb.code_off + ecb.code_size});
                }
            }
        }
    }

    void record_wait(int wait_sob, uint32_t wait_target, const char* kind) {
        if (wait_sob < 0) return;
        if (uint32_t(wait_sob) >= sob_emitted.size()) {
            throw std::logic_error(std::string("ep4_direct: ") + kind + " wait_sob out of range: " +
                                   std::to_string(wait_sob));
        }
        max_sob_used = std::max(max_sob_used, uint32_t(wait_sob) + 1);
        if (wait_target == 0 || wait_target > sob_emitted[wait_sob]) {
            throw std::logic_error(std::string("ep4_direct: ") + kind + " SOB wait mismatch on sob=" +
                                   std::to_string(wait_sob) + " (wait_target=" + std::to_string(wait_target) +
                                   ", emitted_so_far=" + std::to_string(sob_emitted[wait_sob]) + ")");
        }
    }

    void record_signal(int sig_sob, uint32_t credits, const char* kind) {
        if (credits == 0) {
            throw std::logic_error(std::string("ep4_direct: ") + kind + " emits 0 credits");
        }
        if (sig_sob < 0) {
            host_credits += credits;
        } else {
            if (uint32_t(sig_sob) >= sob_emitted.size()) {
                throw std::logic_error(std::string("ep4_direct: ") + kind + " sig_sob out of range: " +
                                       std::to_string(sig_sob));
            }
            max_sob_used = std::max(max_sob_used, uint32_t(sig_sob) + 1);
            sob_emitted[sig_sob] += credits;
        }
    }

    explicit Impl(DirectRuntime& r, uint32_t /*init_mon*/) : rt(r) {}
    ~Impl() {
        if (pinned_shadow) {
            if (!host_code_active) (void)synHostFree(rt.impl().dev_id, pinned_shadow, 0);
            pinned_shadow = nullptr;
        }
        if (plan_code) {
            (void)scal_free_buffer(plan_code);
        }
        if (plan_code_bytes > 0) {
            auto& s = rt.impl();
            if (s.hbm_pool_used_bytes >= plan_code_bytes) s.hbm_pool_used_bytes -= plan_code_bytes;
            if (s.hbm_pool_plans > 0) --s.hbm_pool_plans;
        }
        if (plan_meta) (void)scal_free_buffer(plan_meta);
    }
};

DirectPlan::DirectPlan(DirectRuntime& rt, uint32_t init_mon) : impl_(std::make_unique<Impl>(rt, init_mon)) {}
DirectPlan::~DirectPlan() = default;

void DirectPlan::set_host_code(bool en) {
    if (impl_->prepared) throw std::logic_error("ep4_direct: set_host_code after prepare()");
    impl_->host_code = en;
}

bool DirectPlan::is_host_code() const { return impl_->host_code_active; }

uint32_t DirectPlan::host_credits() const { return impl_->host_credits; }
size_t DirectPlan::stage_count() const { return impl_->stages.size(); }
uint32_t DirectPlan::max_cmd_bytes() const { return impl_->max_cmd_bytes; }

void DirectPlan::add_mme(const MmeTemplate& tmpl,
                         uint64_t a,
                         uint64_t b,
                         uint64_t c0,
                         uint64_t c1,
                         int wait_sob,
                         uint32_t wait_target,
                         int sig_sob,
                         std::array<int, 4> patch_tags) {
    auto& p = *impl_;
    if (p.prepared) throw std::logic_error("ep4_direct: plan already prepared");
    if ((a == 0ull && patch_tags[0] < 0) || (b == 0ull && patch_tags[1] < 0) || (c0 == 0ull && patch_tags[2] < 0)) {
        throw std::logic_error("ep4_direct: add_mme null unpatched operand address (a=" + std::to_string(a) +
                               ", b=" + std::to_string(b) + ", c0=" + std::to_string(c0) + ")");
    }
    const uint32_t done_sob = p.rt.impl().chain_enabled ? p.rt.impl().chain_sob : p.rt.host_sob();
    const uint32_t sob_idx = sig_sob < 0 ? done_sob : (p.rt.sob_base() + uint32_t(sig_sob));
    p.record_wait(wait_sob, wait_target, "add_mme");
    p.record_signal(sig_sob, tmpl.signal_count, "add_mme");

    const bool append_prev = (wait_sob < 0 && !p.stages.empty() &&
                              p.stages.back().group == SCAL_MME_COMPUTE_GROUP &&
                              p.stages.back().engine_mask == tmpl.engine_mask);
    if (!append_prev) {
        Impl::Stage st;
        st.group = SCAL_MME_COMPUTE_GROUP;
        st.cur.assign(2, {});
        st.wait_sob = wait_sob;
        st.wait_target = wait_target;
        st.engine_mask = tmpl.engine_mask;
        if (wait_sob >= 0) {
            st.mon_first = p.next_mme_mon;
            p.next_mme_mon += 2;
        }
        p.stages.push_back(std::move(st));
    }
    const uint32_t stage_idx = uint32_t(p.stages.size() - 1);
    auto& st = p.stages.back();

    static const bool shadow_preload = []() {
        const char* e = std::getenv("EP4_DIRECT_SHADOW_PRELOAD");
        if (!e || !e[0] || std::strcmp(e, "0") == 0 || std::strcmp(e, "tpc") == 0) return false;
        return true;
    }();
    for (const auto& d : tmpl.descs) {
        if (d.engine > 1) throw std::runtime_error("ep4_direct: invalid MME engine index");
        // Never split a K-accumulation chain (accumEn == 1, Header.dw[0] bit 7 at offset 0x30) across ECB chunks
        // unless a single chain itself exceeds 9 activations (8 KiB static ECB limit).
        const bool is_accum = (d.words[(0x30u - 8u) / 4u] & (1u << 7)) != 0u;
        if ((st.cnt[d.engine] >= 8 && !is_accum) || st.cnt[d.engine] >= 9) st.flush_mme_chunk();
        const bool need_fence = (st.wait_sob >= 0 && !st.fence_added[d.engine]);
        if (need_fence && !shadow_preload) {
            push_fence(st.cur[d.engine], 3);
            st.fence_added[d.engine] = true;
        }
        const uint32_t chunk_idx = uint32_t(st.chunks.size());
        const size_t scan_from = st.cur[d.engine].size();
        auto w = d.words;
        auto set = [&](uint32_t off, uint32_t val) { w[(off - 8) / 4] = val; };
        set(0x08, uint32_t(c1));
        set(0x0c, uint32_t(c1 >> 32));
        set(0x10, uint32_t(c0));
        set(0x14, uint32_t(c0 >> 32));
        set(0x18, uint32_t(a));
        set(0x1c, uint32_t(a >> 32));
        set(0x20, uint32_t(b));
        set(0x24, uint32_t(b >> 32));
        set(0x14c, uint32_t(mmDCORE2_SYNC_MNGR_OBJS_BASE + sob_idx * 4));
        push_regs_bulk(st.cur[d.engine], 0xb008, w.data(), 182, false);

        auto rec_mme = [&](int tag, uint32_t reg_lo) {
            if (tag < 0) return;
            const int64_t lo = find_reg_payload(st.cur[d.engine], scan_from, reg_lo);
            const int64_t hi = find_reg_payload(st.cur[d.engine], scan_from, reg_lo + 4);
            if (lo < 0 || hi < 0) throw std::runtime_error("ep4_direct: MME patch reg not found");
            p.patches[tag].push_back({stage_idx, chunk_idx, d.engine, uint32_t(lo), uint32_t(hi)});
        };
        rec_mme(patch_tags[0], 0xb018);
        rec_mme(patch_tags[1], 0xb020);
        rec_mme(patch_tags[2], 0xb010);
        rec_mme(patch_tags[3], 0xb008);
        if (need_fence && shadow_preload) {
            push_fence(st.cur[d.engine], 3);
            st.fence_added[d.engine] = true;
        }
        push_reg(st.cur[d.engine], 0xb004, 0x3ff, false);
        ++st.cnt[d.engine];
    }
}

void DirectPlan::add_mme_pair(const MmeTemplate& tmpl,
                              uint64_t a0,
                              uint64_t b0,
                              uint64_t c0,
                              uint64_t a1,
                              uint64_t b1,
                              uint64_t c1,
                              int wait_sob,
                              uint32_t wait_target,
                              int sig_sob,
                              std::array<int, 4> patch0,
                              std::array<int, 4> patch1) {
    auto& p = *impl_;
    if (p.prepared) throw std::logic_error("ep4_direct: plan already prepared");
    if ((a0 == 0ull && patch0[0] < 0) || (b0 == 0ull && patch0[1] < 0) || (c0 == 0ull && patch0[2] < 0) ||
        (a1 == 0ull && patch1[0] < 0) || (b1 == 0ull && patch1[1] < 0) || (c1 == 0ull && patch1[2] < 0)) {
        throw std::logic_error("ep4_direct: add_mme_pair null unpatched operand address");
    }
    // Emit ALL descriptors of `tmpl` on MME engine 0 for (a0, b0, c0) and on MME engine 1 for (a1, b1, c1).
    // Gaudi2 MME descriptors are engine-agnostic (differing only in tile offsets), so multi-engine templates
    // (e.g. woa_1g N=1024 split across engine 0 cols 0..511 and engine 1 cols 512..1023) execute all tiles
    // of group 0 on DCORE0_MME_0 in parallel with all tiles of group 1 on DCORE2_MME_0!
    const uint32_t pair_signals = tmpl.signal_count * 2u;
    const uint32_t done_sob = p.rt.impl().chain_enabled ? p.rt.impl().chain_sob : p.rt.host_sob();
    const uint32_t sob_idx = sig_sob < 0 ? done_sob : (p.rt.sob_base() + uint32_t(sig_sob));
    p.record_wait(wait_sob, wait_target, "add_mme_pair");
    p.record_signal(sig_sob, pair_signals, "add_mme_pair");

    constexpr uint32_t kBothMask = 3u;
    const bool append_prev = (wait_sob < 0 && !p.stages.empty() &&
                              p.stages.back().group == SCAL_MME_COMPUTE_GROUP &&
                              p.stages.back().engine_mask == kBothMask);
    if (!append_prev) {
        Impl::Stage st;
        st.group = SCAL_MME_COMPUTE_GROUP;
        st.cur.assign(2, {});
        st.wait_sob = wait_sob;
        st.wait_target = wait_target;
        st.engine_mask = kBothMask;
        if (wait_sob >= 0) {
            st.mon_first = p.next_mme_mon;
            p.next_mme_mon += 2;
        }
        p.stages.push_back(std::move(st));
    }
    const uint32_t stage_idx = uint32_t(p.stages.size() - 1);
    auto& st = p.stages.back();

    static const bool shadow_preload = []() {
        const char* e = std::getenv("EP4_DIRECT_SHADOW_PRELOAD");
        if (!e || !e[0] || std::strcmp(e, "0") == 0 || std::strcmp(e, "tpc") == 0) return false;
        return true;
    }();
    for (const auto& d : tmpl.descs) {
        const bool is_accum = (d.words[(0x30u - 8u) / 4u] & (1u << 7)) != 0u;
        if (((st.cnt[0] >= 8 || st.cnt[1] >= 8) && !is_accum) || st.cnt[0] >= 9 || st.cnt[1] >= 9) {
            st.flush_mme_chunk();
        }
        auto emit_one = [&](uint32_t eng, uint64_t a, uint64_t b, uint64_t c, const std::array<int, 4>& pt) {
            const bool need_fence = (st.wait_sob >= 0 && !st.fence_added[eng]);
            if (need_fence && !shadow_preload) {
                push_fence(st.cur[eng], 3);
                st.fence_added[eng] = true;
            }
            const uint32_t chunk_idx = uint32_t(st.chunks.size());
            const size_t scan_from = st.cur[eng].size();
            auto w = d.words;
            auto set = [&](uint32_t off, uint32_t val) { w[(off - 8) / 4] = val; };
            set(0x08, 0);
            set(0x0c, 0);
            set(0x10, uint32_t(c));
            set(0x14, uint32_t(c >> 32));
            set(0x18, uint32_t(a));
            set(0x1c, uint32_t(a >> 32));
            set(0x20, uint32_t(b));
            set(0x24, uint32_t(b >> 32));
            set(0x14c, uint32_t(mmDCORE2_SYNC_MNGR_OBJS_BASE + sob_idx * 4));
            push_regs_bulk(st.cur[eng], 0xb008, w.data(), 182, false);
            auto rec_mme = [&](int tag, uint32_t reg_lo) {
                if (tag < 0) return;
                const int64_t lo = find_reg_payload(st.cur[eng], scan_from, reg_lo);
                const int64_t hi = find_reg_payload(st.cur[eng], scan_from, reg_lo + 4);
                if (lo < 0 || hi < 0) throw std::runtime_error("ep4_direct: MME pair patch reg not found");
                p.patches[tag].push_back({stage_idx, chunk_idx, eng, uint32_t(lo), uint32_t(hi)});
            };
            rec_mme(pt[0], 0xb018);
            rec_mme(pt[1], 0xb020);
            rec_mme(pt[2], 0xb010);
            rec_mme(pt[3], 0xb008);
            if (need_fence && shadow_preload) {
                push_fence(st.cur[eng], 3);
                st.fence_added[eng] = true;
            }
            push_reg(st.cur[eng], 0xb004, 0x3ff, false);
            ++st.cnt[eng];
        };
        emit_one(0, a0, b0, c0, patch0);
        emit_one(1, a1, b1, c1, patch1);
    }
}

void DirectPlan::add_tpc_grid(uint64_t isa,
                              std::span<const DirectTpcTensor> tensors,
                              std::span<const uint32_t> srfs,
                              std::array<uint32_t, 5> grid_sizes,
                              uint32_t split_dim,
                              uint32_t tpcs,
                              int wait_sob,
                              uint32_t wait_target,
                              int sig_sob,
                              uint32_t tpc_cmd,
                              std::span<const int> tensor_patch_tags,
                              uint32_t split_base,
                              std::span<const int> srf_patch_tags,
                              int small_vlm) {
    auto& p = *impl_;
    if (p.prepared) throw std::logic_error("ep4_direct: plan already prepared");
    if (tensors.empty() || tensors.size() > 16 || srfs.size() > 32 || split_dim >= 5 || !grid_sizes[split_dim] ||
        !tpcs || tpcs > 24 || (!tensor_patch_tags.empty() && tensor_patch_tags.size() != tensors.size()) ||
        (!srf_patch_tags.empty() && srf_patch_tags.size() != srfs.size())) {
        throw std::invalid_argument("ep4_direct: bad TPC parameters");
    }
    if (isa == 0ull) {
        throw std::logic_error("ep4_direct: add_tpc_grid null ISA address");
    }
    for (size_t ti = 0; ti < tensors.size(); ++ti) {
        const bool is_patched = !tensor_patch_tags.empty() && tensor_patch_tags[ti] >= 0;
        if (tensors[ti].addr == 0ull && !is_patched) {
            throw std::logic_error("ep4_direct: add_tpc_grid null unpatched tensor address at index " +
                                   std::to_string(ti));
        }
    }
    const uint32_t total_work = grid_sizes[split_dim];
    const uint32_t active_tpcs = std::min(tpcs, total_work);
    const uint32_t done_sob = p.rt.impl().chain_enabled ? p.rt.impl().chain_sob : p.rt.host_sob();
    const uint32_t sob_idx = sig_sob < 0 ? done_sob : (p.rt.sob_base() + uint32_t(sig_sob));
    p.record_wait(wait_sob, wait_target, "add_tpc_grid");
    p.record_signal(sig_sob, active_tpcs, "add_tpc_grid");

    const uint32_t stage_idx = uint32_t(p.stages.size());
    Impl::Stage st;
    st.group = SCAL_TPC_COMPUTE_GROUP;
    st.wait_sob = wait_sob;
    st.wait_target = wait_target;
    st.engine_mask = active_tpcs;
    const uint32_t mon_tpcs = (active_tpcs <= 16u) ? 16u : 24u;
    if (wait_sob >= 0) {
        st.mon_first = p.next_tpc_mon;
        // Prefer uniform 24-monitor stride whenever the SM2 monitor pool supports 50 full 24-TPC stages
        // (e.g., scal-ep4-direct.json provides 1424 monitors -> 1320 TPC monitors >= 50 * 24 = 1200),
        // giving 100% mon_cfg cache alignment across mixed 16-TPC and 24-TPC plans.
        // Fall back to legacy 16-packing above slot 388 only on smaller 1024-monitor pools.
        const auto& s_mon = p.rt.impl();
        const uint32_t avail_mons = s_mon.chain_enabled ? (s_mon.mon_count - 4u) : s_mon.mon_count;
        const bool uniform_24_stride = (avail_mons >= DirectPlan::Impl::kMmeMonLimit + 50u * 24u);
        const uint32_t step =
            (!uniform_24_stride && mon_tpcs == 16u && p.next_tpc_mon >= DirectPlan::Impl::kMmeMonLimit + 12u * 24u)
                ? 16u
                : 24u;
        p.next_tpc_mon += step;
    }

    // EP4_DIRECT_SHADOW_PRELOAD modes:
    //   0   : disabled
    //   1   : MME + TPC shadow register preloading.
    //         For TPC: always preloads all tensor descriptors (`m_tensors`, ~96..192 regs) ahead of push_fence(3)
    //         (and `m_so + m_desc` too when the I-cache window is already covered). Whenever `do_prefetch` is
    //         needed, `UploadKernelsAddr` (`icache_base_*` + `tpc_cmd = pref_bit`) stays strictly AFTER
    //         push_fence(3), followed by `m_so + m_desc` (~48 non-EB regs >> 13-reg Gaudi2 prefetch pad rule),
    //         avoiding the Gaudi2 in-flight I-cache prefetch vs FENCE(3) hardware race while keeping full speedup.
    //   mme : MME-only shadow preload.
    static const bool shadow_preload = []() {
        const char* e = std::getenv("EP4_DIRECT_SHADOW_PRELOAD");
        if (!e || !e[0] || std::strcmp(e, "0") == 0 || std::strcmp(e, "mme") == 0) return false;
        return true;
    }();
    const uint32_t t0_reg = uint16_t(0xb000 + offsetof(gaudi2::block_tpc, qm_tensor_0));
    std::vector<std::vector<char>> progs(24);
    for (uint32_t i = 0; i < 24; ++i) {
        if (i < active_tpcs) {
            const uint32_t first = total_work * i / active_tpcs;
            const uint32_t work = total_work * (i + 1) / active_tpcs - first;
            gaudi2::Gaudi2TpcDesc desc{};
            for (size_t ti = 0; ti < tensors.size(); ++ti) {
                const auto& in = tensors[ti];
                auto& t = desc.m_tensors[ti];
                t.base_addr_low._raw = uint32_t(in.addr);
                t.base_addr_high._raw = uint32_t(in.addr >> 32);
                t.padding_value._raw = in.padding;
                t.tensor_config.data_type = tpc_hw_dtype(in.dtype);
                t.tensor_config.valid_dim_mask = 0x1f;
                t.tensor_config.last_dim = in.dims > 0 ? (in.dims - 1) : 0;
                uint32_t st0 = in.strides[0] ? in.strides[0] : 1u;
                uint32_t st1 = in.strides[1] ? in.strides[1] : st0 * in.sizes[0];
                uint32_t st2 = in.strides[2] ? in.strides[2] : st1 * in.sizes[1];
                uint32_t st3 = in.strides[3] ? in.strides[3] : st2 * in.sizes[2];
                uint32_t st4 = in.strides[4] ? in.strides[4] : st3 * in.sizes[3];
                t.dim_0_size.v = in.sizes[0];
                t.dim_0_stride.v = st0;
                t.dim_1_size.v = in.sizes[1];
                t.dim_1_stride.v = st1;
                t.dim_2_size.v = in.sizes[2];
                t.dim_2_stride.v = st2;
                t.dim_3_size.v = in.sizes[3];
                t.dim_3_stride.v = st3;
                t.dim_4_size.v = in.sizes[4];
                t.dim_4_stride.v = st4;
            }
            desc.m_so.message._raw = 0x80000001u;
            desc.m_so.addr.v = uint32_t(mmDCORE2_SYNC_MNGR_OBJS_BASE + sob_idx * 4);
            auto& d = desc.m_desc;
            d.kernel_base_address_low._raw = uint32_t(isa);
            d.kernel_base_address_high._raw = uint32_t(isa >> 32);
            uint32_t base[5] = {0, 0, 0, 0, 0};
            uint32_t sz[5] = {grid_sizes[0], grid_sizes[1], grid_sizes[2], grid_sizes[3], grid_sizes[4]};
            base[split_dim] = split_base + first;
            sz[split_dim] = work;
            d.tid_base_dim_0.v = base[0];
            d.tid_size_dim_0.v = sz[0];
            d.tid_base_dim_1.v = base[1];
            d.tid_size_dim_1.v = sz[1];
            d.tid_base_dim_2.v = base[2];
            d.tid_size_dim_2.v = sz[2];
            d.tid_base_dim_3.v = base[3];
            d.tid_size_dim_3.v = sz[3];
            d.tid_base_dim_4.v = base[4];
            d.tid_size_dim_4.v = sz[4];
            for (size_t k = 0; k < srfs.size(); ++k) d.srf[k].v = srfs[k];
            d.kernel_config.aso_evict_l0 = 1;
            d.kernel_config.num_valid_srfs = 32;
            d.kernel_config.rd_rate_limit_rst_token = 8;
            d.kernel_config.wr_rate_limit_rst_token = 6;
            d.kernel_config.irf_32bit_compatibility = 1;
            const bool use_small_vlm = (small_vlm >= 0) ? (small_vlm != 0) : p.rt.isa_uses_small_vlm(isa);
            d.kernel_config.small_vlm = use_small_vlm ? 1u : 0u;

            static const bool icache_prefetch_en = []() {
                const char* e = std::getenv("EP4_DIRECT_TPC_ICACHE_PREFETCH");
                return !(e && *e && std::strcmp(e, "0") == 0);
            }();
            const size_t isa_sz = p.rt.isa_text_bytes(isa);
            const bool force_full_inv = (tpc_cmd == 0x10fu);
            const uint32_t base_cmd = force_full_inv ? 0x0fu : tpc_cmd;
            uint32_t eff_cmd = (p.last_tpc_isa[i] == isa && !force_full_inv) ? (base_cmd & ~1u) : base_cmd;
            bool do_prefetch = false;
            const uint64_t aligned_win = isa & ~0x1fffull;  // Gaudi2HalReader::getPrefetchAlignmentMask() = 0xffffe000
            uint32_t pref_bit = 0x10u;                      // icache_prefetch_64kb
            if (icache_prefetch_en && !force_full_inv && p.rt.has_icache_flush_isa()) {
                // Hardware-exact windowed UploadKernelsAddr (32 KiB matching Gaudi2 I$ when kernel fits, else 64 KiB)
                // + data-cache invalidation (base_cmd & ~0x1u = dcache|lcache|tcache = 0x0e, skipping ONLY icache_invalidate)
                // guarded by one-time 24-TPC direct_icache_flush boot barrier.
                eff_cmd = base_cmd & ~0x1u;
                const uint64_t win = p.last_icache_win[i];
                const uint64_t win_end = p.last_icache_win_end[i];
                const bool covered = (win != 0ull && isa >= win && (isa + isa_sz) <= win_end);
                if (!covered) {
                    do_prefetch = true;
                    const bool fits_32k = (isa_sz <= 32768u && (isa + isa_sz) <= (aligned_win + 32768ull));
                    pref_bit = fits_32k ? 0x20u : 0x10u;
                    p.last_icache_win[i] = aligned_win;
                    p.last_icache_win_end[i] = aligned_win + (fits_32k ? 32768ull : 65536ull);
                }
            }
            p.last_tpc_isa[i] = isa;

            const bool preload_this = shadow_preload && (wait_sob >= 0);
            const auto* t_words = reinterpret_cast<const uint32_t*>(&desc.m_tensors[0]);
            const uint32_t t_cnt = uint32_t(tensors.size() * sizeof(desc.m_tensors[0]) / 4);
            const auto* tail_words = reinterpret_cast<const uint32_t*>(&desc.m_so);
            const uint32_t tail_off =
                uint32_t(offsetof(gaudi2::block_tpc, qm_tensor_0) + offsetof(gaudi2::Gaudi2TpcDesc, m_so));
            const uint32_t tail_cnt = uint32_t((sizeof(desc.m_so) + sizeof(desc.m_desc)) / 4);
            static_assert((sizeof(desc.m_so) + sizeof(desc.m_desc)) / 4 >= 32u,
                          "TPC tail_words must provide >= 13 non-EB pad writes after UploadKernelsAddr");

            size_t tail_scan = 0;
            if (preload_this) {
                // Preload all tensor descriptors (~96..192 regs) ahead of push_fence(3) with eng_barrier=true
                // so the previous TPC kernel on this engine has retired before shadow regs are updated.
                push_regs_bulk(progs[i], t0_reg, t_words, t_cnt, true);
                if (!do_prefetch) {
                    tail_scan = progs[i].size();
                    push_regs_bulk(progs[i], uint16_t(0xb000 + tail_off), tail_words, tail_cnt, false);
                }
                push_fence(progs[i], 3);
                if (do_prefetch) {
                    // Hardware-exact UploadKernelsAddr strictly AFTER push_fence(3), padded by tail_words (~48 regs >> 13).
                    push_reg(progs[i], uint16_t(0xb000 + offsetof(gaudi2::block_tpc, icache_base_adderess_low)),
                             uint32_t(aligned_win), false);
                    push_reg(progs[i], uint16_t(0xb000 + offsetof(gaudi2::block_tpc, icache_base_adderess_high)),
                             uint32_t(aligned_win >> 32), false);
                    push_reg(progs[i], uint16_t(0xb000 + offsetof(gaudi2::block_tpc, tpc_cmd)), pref_bit, true);
                    tail_scan = progs[i].size();
                    push_regs_bulk(progs[i], uint16_t(0xb000 + tail_off), tail_words, tail_cnt, false);
                }
            } else {
                if (wait_sob >= 0) push_fence(progs[i], 3);
                if (do_prefetch) {
                    // Hardware-exact gaudi2::UploadKernelsAddr BEFORE descriptor writes (~180 regs >> 13 EB pads!):
                    // Never ORs 0x10 with cache invalidation bits; uses 8 KiB-aligned base address!
                    push_reg(progs[i], uint16_t(0xb000 + offsetof(gaudi2::block_tpc, icache_base_adderess_low)),
                             uint32_t(aligned_win), false);
                    push_reg(progs[i], uint16_t(0xb000 + offsetof(gaudi2::block_tpc, icache_base_adderess_high)),
                             uint32_t(aligned_win >> 32), false);
                    push_reg(progs[i], uint16_t(0xb000 + offsetof(gaudi2::block_tpc, tpc_cmd)), pref_bit, true);
                }
                push_regs_bulk(progs[i], t0_reg, t_words, t_cnt, !do_prefetch);
                tail_scan = progs[i].size();
                push_regs_bulk(progs[i], uint16_t(0xb000 + tail_off), tail_words, tail_cnt, false);
            }

            if (!srf_patch_tags.empty()) {
                const uint32_t srf0_reg = uint32_t(0xb000 + offsetof(gaudi2::block_tpc, qm_tensor_0) +
                                                   offsetof(gaudi2::Gaudi2TpcDesc, m_desc) +
                                                   offsetof(gaudi2::block_tpc_non_tensor_descriptor, srf));
                for (size_t k = 0; k < srfs.size(); ++k) {
                    if (srf_patch_tags[k] >= 0) {
                        const int64_t off = find_reg_payload(progs[i], tail_scan, srf0_reg + uint32_t(k * 4));
                        if (off < 0) throw std::runtime_error("ep4_direct: TPC SRF patch reg not found");
                        p.srf_patches[srf_patch_tags[k]].push_back({stage_idx, 0, i, uint32_t(off)});
                    }
                }
            }
            push_reg(progs[i], uint16_t(0xb000 + offsetof(gaudi2::block_tpc, tpc_cmd)), eff_cmd, true);
            push_reg(progs[i], uint16_t(0xb000 + offsetof(gaudi2::block_tpc, tpc_execute)), 1, false);
        } else if (i < mon_tpcs) {
            if (wait_sob >= 0) push_fence(progs[i], 3);
        }
        push_finish(progs[i], true);
    }

    if (!tensor_patch_tags.empty()) {
        for (size_t ti = 0; ti < tensors.size(); ++ti) {
            if (tensor_patch_tags[ti] >= 0) {
                const uint32_t reg_lo = t0_reg + uint32_t(ti * sizeof(gaudi2::block_tpc_tensor));
                for (uint32_t eng = 0; eng < active_tpcs; ++eng) {
                    const int64_t lo = find_reg_payload(progs[eng], 0, reg_lo);
                    const int64_t hi = find_reg_payload(progs[eng], 0, reg_lo + 4);
                    if (lo < 0 || hi < 0) throw std::runtime_error("ep4_direct: TPC patch reg not found");
                    p.patches[tensor_patch_tags[ti]].push_back({stage_idx, 0, eng, uint32_t(lo), uint32_t(hi)});
                }
            }
        }
    }
    st.chunks.push_back(std::move(progs));
    p.stages.push_back(std::move(st));
}

void DirectPlan::add_tpc(uint64_t isa,
                         std::span<const DirectTpcTensor> tensors,
                         std::span<const uint32_t> srfs,
                         uint32_t rows,
                         uint32_t tpcs,
                         int wait_sob,
                         uint32_t wait_target,
                         int sig_sob,
                         uint32_t tpc_cmd,
                         std::span<const int> tensor_patch_tags,
                         std::span<const int> srf_patch_tags,
                         int small_vlm) {
    add_tpc_grid(isa, tensors, srfs, {1, rows, 1, 1, 1}, 1, tpcs, wait_sob, wait_target, sig_sob, tpc_cmd,
                 tensor_patch_tags, 0, srf_patch_tags, small_vlm);
}

void DirectPlan::patch_addr(int tag, uint64_t addr) {
    auto& p = *impl_;
    if (!p.prepared) throw std::logic_error("ep4_direct: patch_addr before prepare()");
    const uint32_t lo = uint32_t(addr);
    const uint32_t hi = uint32_t(addr >> 32);
    if (p.pinned_shadow) {
        const auto* locs = p.flat_patches.find(tag);
        if (!locs) return;
        if (addr == 0ull) {
            throw std::logic_error("ep4_direct: patch_addr(tag=" + std::to_string(tag) + ") called with null address");
        }
        char* base = static_cast<char*>(p.pinned_shadow);
        if (p.pinned_shadow_bytes >= 8u && *reinterpret_cast<const uint64_t*>(base) == 0ull) {
            const char* rk = std::getenv("RANK");
            std::fprintf(stderr,
                         "[ep4_direct][GUARD] ZERO pinned_shadow in patch_addr! rank=%s host_code=%d tag=%d host=%p dev=0x%llx sz=0x%zx\n",
                         rk ? rk : "?", int(p.host_code_active), tag, p.pinned_shadow,
                         static_cast<unsigned long long>(p.code_dev_base), p.pinned_shadow_bytes);
            std::fflush(stderr);
            throw std::runtime_error("ep4_direct: corrupted zero pinned_shadow detected in patch_addr");
        }
        for (const auto& loc : *locs) {
            std::memcpy(base + loc.off_lo, &lo, 4);
            std::memcpy(base + loc.off_hi, &hi, 4);
        }
        if (!p.host_code_active) p.any_dirty = true;
        return;
    }
    auto it = p.patches.find(tag);
    if (it == p.patches.end()) return;
    if (addr == 0ull) {
        throw std::logic_error("ep4_direct: patch_addr(tag=" + std::to_string(tag) + ") called with null address");
    }
    for (const auto& loc : it->second) {
        auto& ecb = p.stages[loc.stage].ecbs[loc.chunk];
        const size_t base_off = size_t(ecb.engine_offsets[loc.engine]);
        std::memcpy(ecb.shadow.data() + base_off + loc.off_lo, &lo, 4);
        std::memcpy(ecb.shadow.data() + base_off + loc.off_hi, &hi, 4);
        if (!ecb.dirty) {
            ecb.dirty = true;
            p.dirty_ecbs.push_back(&ecb);
        }
    }
    p.any_dirty = true;
}

void DirectPlan::patch_srf(int tag, uint32_t val) {
    auto& p = *impl_;
    if (!p.prepared) throw std::logic_error("ep4_direct: patch_srf before prepare()");
    auto it = p.srf_patches.find(tag);
    if (it == p.srf_patches.end()) return;
    for (const auto& loc : it->second) {
        auto& ecb = p.stages[loc.stage].ecbs[loc.chunk];
        const size_t base_off = size_t(ecb.engine_offsets[loc.engine]);
        if (p.pinned_shadow) {
            std::memcpy(static_cast<char*>(p.pinned_shadow) + ecb.code_off + base_off + loc.off, &val, 4);
        } else {
            std::memcpy(ecb.shadow.data() + base_off + loc.off, &val, 4);
            if (!ecb.dirty) {
                ecb.dirty = true;
                p.dirty_ecbs.push_back(&ecb);
            }
        }
    }
    if (!p.host_code_active) p.any_dirty = true;
}

void DirectPlan::pin_shadow() {
    auto& p = *impl_;
    if (!p.prepared) throw std::logic_error("ep4_direct: pin_shadow before prepare()");
    if (p.pinned_shadow || p.pinned_shadow_bytes == 0) return;
    auto& s = p.rt.impl();
    syn_check(synHostMalloc(s.dev_id, p.pinned_shadow_bytes, 0, &p.pinned_shadow), "ep4_direct pin_shadow malloc");
    for (auto& st : p.stages) {
        for (auto& ecb : st.ecbs) {
            if (ecb.shadow.size() != ecb.code_size) {
                throw std::runtime_error("ep4_direct: pin_shadow ecb.shadow size mismatch");
            }
            std::memcpy(static_cast<char*>(p.pinned_shadow) + ecb.code_off, ecb.shadow.data(), ecb.code_size);
            std::vector<char>().swap(ecb.shadow);
            ecb.dirty = false;
        }
    }
    if (p.pinned_shadow_bytes >= 8u && *reinterpret_cast<const uint64_t*>(p.pinned_shadow) == 0ull) {
        throw std::runtime_error("ep4_direct: pin_shadow produced zero header");
    }
    p.dirty_ecbs.clear();
    std::vector<std::pair<uint32_t, uint32_t>> raw_spans;
    p.populate_flat_patches(&raw_spans);
    for (const auto& [tag, locs] : p.srf_patches) {
        (void)tag;
        for (const auto& loc : locs) {
            const auto& ecb = p.stages[loc.stage].ecbs[loc.chunk];
            raw_spans.push_back({ecb.code_off, ecb.code_off + ecb.code_size});
        }
    }
    p.pinned_patch_spans.clear();
    if (!raw_spans.empty()) {
        std::sort(raw_spans.begin(), raw_spans.end());
        uint32_t cur_s = raw_spans[0].first;
        uint32_t cur_e = raw_spans[0].second;
        for (size_t i = 1; i < raw_spans.size(); ++i) {
            if (raw_spans[i].first <= cur_e + 2048u) {
                cur_e = std::max(cur_e, raw_spans[i].second);
            } else {
                p.pinned_patch_spans.push_back({cur_s, cur_e - cur_s});
                cur_s = raw_spans[i].first;
                cur_e = raw_spans[i].second;
            }
        }
        p.pinned_patch_spans.push_back({cur_s, cur_e - cur_s});
    }
}

void DirectPlan::prepare() {
    auto& p = *impl_;
    if (p.prepared) return;
    auto& s = p.rt.impl();
    const uint32_t max_sobs = s.chain_enabled ? (s.sob_count - 2u) : s.sob_count;
    const uint32_t max_mons = s.chain_enabled ? (s.mon_count - 4u) : s.mon_count;
    if (p.max_sob_used > max_sobs) {
        throw std::runtime_error("ep4_direct: plan exceeds private SOB pool (" + std::to_string(p.max_sob_used) + ")");
    }
    if (p.next_tpc_mon > max_mons) {
        // Fallback re-pack for high-stage multi-layer plans (e.g., Qwen4 4-layer superblocks):
        // preserves uniform 24-stride on all plans <= max_mons, while recovering tight 16-TPC packing
        // without changing per-stage `mon_tpcs` (every fenced TPC engine still gets its exact monitor).
        auto repack_tpc_mons = [&](uint32_t pack_from_slot) -> uint32_t {
            uint32_t cur = DirectPlan::Impl::kMmeMonLimit;
            for (auto& st : p.stages) {
                if (st.group == SCAL_MME_COMPUTE_GROUP || st.wait_sob < 0) continue;
                const uint32_t mon_tpcs = (st.engine_mask <= 16u) ? 16u : 24u;
                st.mon_first = cur;
                cur += (mon_tpcs == 16u && cur >= pack_from_slot) ? 16u : 24u;
            }
            return cur;
        };
        p.next_tpc_mon = repack_tpc_mons(DirectPlan::Impl::kMmeMonLimit + 12u * 24u);
        if (p.next_tpc_mon > max_mons) {
            p.next_tpc_mon = repack_tpc_mons(DirectPlan::Impl::kMmeMonLimit);
        }
    }
    if (p.next_mme_mon > DirectPlan::Impl::kMmeMonLimit || p.next_tpc_mon > max_mons) {
        throw std::runtime_error("ep4_direct: plan exceeds private monitor pool (mme=" +
                                 std::to_string(p.next_mme_mon) + ", tpc=" + std::to_string(p.next_tpc_mon) + ")");
    }
    if (p.host_credits == 0) {
        throw std::runtime_error("ep4_direct: plan has no stage signaling host SOB");
    }
    for (size_t si = 0; si < p.stages.size(); ++si) {
        const auto& st = p.stages[si];
        if (st.wait_sob >= 0) {
            const uint32_t em =
                (uint32_t(st.wait_sob) < p.sob_emitted.size()) ? p.sob_emitted[st.wait_sob] : 0u;
            if (st.wait_target == 0 || st.wait_target > em) {
                throw std::logic_error("ep4_direct: prepare() SOB deadlock check failed at stage " +
                                       std::to_string(si) + " sob=" + std::to_string(st.wait_sob) +
                                       " wait=" + std::to_string(st.wait_target) +
                                       " emitted=" + std::to_string(em));
            }
        }
    }

    size_t num_ecbs = 0;
    size_t total_code = 0;
    for (auto& st : p.stages) {
        if (st.group == SCAL_MME_COMPUTE_GROUP) st.flush_mme_chunk();
        st.ecbs.reserve(st.chunks.size());
        for (const auto& ch : st.chunks) {
            PreparedEcb ecb{};
            ecb.group = st.group;
            DirectRuntime::Impl::build_ecb_bytes(st.group, ch, ecb.shadow, ecb.engine_offsets);
            total_code += ecb.shadow.size();
            ++num_ecbs;
            st.ecbs.push_back(std::move(ecb));
        }
    }
    void* meta_host_base = nullptr;
    uint64_t meta_core_base = 0;
    void* code_host_base = nullptr;
    uint64_t code_dev_base = 0;
    const int rc_h = s.alloc_meta_slice(num_ecbs * 512, meta_host_base, meta_core_base, p.plan_meta);
    int rc_d = 0;
    if (!rc_h) {
        if (p.host_code && s.alloc_host_code_slice(total_code, code_host_base, code_dev_base) == 0 &&
            code_host_base != nullptr && code_dev_base != 0) {
            p.host_code_active = true;
        } else {
            rc_d = s.alloc_code_slice(total_code, code_dev_base, p.plan_code);
        }
    }
    if (rc_h || rc_d) {
        throw std::runtime_error("ep4_direct: plan alloc failed (rc_host=" + std::to_string(rc_h) +
                                 ", rc_hbm=" + std::to_string(rc_d) + ", ecbs=" + std::to_string(num_ecbs) +
                                 ", bytes=" + std::to_string(total_code) +
                                 ", used_mib=" + std::to_string(s.hbm_pool_used_bytes / (1024ull * 1024ull)) +
                                 ", plans=" + std::to_string(s.hbm_pool_plans) + ")");
    }
    if (!p.host_code_active) {
        p.plan_code_bytes = (total_code + 255ull) & ~255ull;
        s.hbm_pool_used_bytes += p.plan_code_bytes;
        ++s.hbm_pool_plans;
    } else {
        p.plan_code_bytes = 0;
    }
    p.pinned_shadow_bytes = total_code;
    p.code_dev_base = code_dev_base;

    if (p.host_code_active) {
        size_t ecb_idx = 0, code_off = 0;
        for (auto& st : p.stages) {
            for (size_t k = 0; k < st.ecbs.size(); ++k) {
                auto& ecb = st.ecbs[k];
                ecb.meta_core_addr = meta_core_base + ecb_idx * 512ull;
                ecb.code_dev_addr = code_dev_base + code_off;
                ecb.code_off = static_cast<uint32_t>(code_off);
                ecb.code_size = static_cast<uint32_t>(ecb.shadow.size());
                if (DirectRuntime::Impl::crosses_4g(ecb.code_dev_addr, ecb.code_size)) {
                    throw std::runtime_error("ep4_direct: internal error: host ECB crosses 4 GiB boundary");
                }
                DirectRuntime::Impl::fill_ecb_meta(static_cast<char*>(meta_host_base) + ecb_idx * 512ull,
                                                   st.chunks[k], ecb.engine_offsets);
                std::memcpy(static_cast<char*>(code_host_base) + code_off, ecb.shadow.data(), ecb.shadow.size());
                std::vector<char>().swap(ecb.shadow);
                ecb.dirty = false;
                code_off += ecb.code_size;
                ++ecb_idx;
            }
            st.chunks.clear();
        }
        p.pinned_shadow = code_host_base;
        p.dirty_ecbs.clear();
        p.populate_flat_patches(nullptr);
        __sync_synchronize();
    } else {
        std::vector<char> all_code(total_code, 0);
        size_t ecb_idx = 0, code_off = 0;
        for (auto& st : p.stages) {
            for (size_t k = 0; k < st.ecbs.size(); ++k) {
                auto& ecb = st.ecbs[k];
                ecb.meta_core_addr = meta_core_base + ecb_idx * 512ull;
                ecb.code_dev_addr = code_dev_base + code_off;
                ecb.code_off = static_cast<uint32_t>(code_off);
                ecb.code_size = static_cast<uint32_t>(ecb.shadow.size());
                if (DirectRuntime::Impl::crosses_4g(ecb.code_dev_addr, ecb.code_size)) {
                    throw std::runtime_error("ep4_direct: internal error: ECB crosses 4 GiB boundary");
                }
                DirectRuntime::Impl::fill_ecb_meta(static_cast<char*>(meta_host_base) + ecb_idx * 512ull,
                                                   st.chunks[k], ecb.engine_offsets);
                std::memcpy(all_code.data() + code_off, ecb.shadow.data(), ecb.shadow.size());
                code_off += ecb.shadow.size();
                ++ecb_idx;
            }
            st.chunks.clear();
        }
        s.upload_and_verify(all_code, code_dev_base);
    }
    // Precompute exact worst-case command-ring upper bound once at prepare() time
    // (guaranteed >= calc_plan_cmd_bytes(s, p, ..., false) for any mon_cfg cache state).
    uint32_t mme_wait_engines = 0u;
    uint32_t tpc_wait_16 = 0u;
    uint32_t tpc_wait_24 = 0u;
    uint32_t total_ecbs = 0u;
    for (const auto& st : p.stages) {
        if (st.wait_sob >= 0) {
            if (st.group == SCAL_MME_COMPUTE_GROUP) {
                if (st.engine_mask & 1u) ++mme_wait_engines;
                if (st.engine_mask & 2u) ++mme_wait_engines;
            } else {
                if (st.engine_mask <= 16u) ++tpc_wait_16;
                else ++tpc_wait_24;
            }
        }
        total_ecbs += static_cast<uint32_t>(st.ecbs.size());
    }
    p.max_cmd_bytes = DirectRuntime::calc_cmd_bytes_upper_bound(
        p.max_sob_used, mme_wait_engines, tpc_wait_16, tpc_wait_24,
        total_ecbs, static_cast<uint32_t>(p.stages.size()));
    p.prepared = true;

    // Pre-configure monitor static payload/config registers in lightweight LBW batches.
    const uint64_t base = mmDCORE2_SYNC_MNGR_OBJS_BASE;
    uint32_t batch_lbws = 0;
    s.begin();
    auto flush_cfg = [&] {
        if (!batch_lbws) return;
        s.lbw(base + s.host_sob * 4, 0x80000001u);
        s.submit(1u);
        s.wait_fence(1);
        s.begin();
        batch_lbws = 0;
    };
    for (const auto& st : p.stages) {
        if (st.wait_sob < 0) continue;
        const uint32_t sob = s.sob_base + uint32_t(st.wait_sob);
        if (st.group == SCAL_MME_COMPUTE_GROUP) {
            uint32_t m = s.mon_base + st.mon_first;
            auto cfg_one = [&](uint64_t dst) {
                if (batch_lbws > 2500) flush_cfg();
                const uint32_t sl = m % 2048;
                const uint64_t key = dst ^ (uint64_t((sob / 8) >> 8) << 1) ^ 1ull;
                if (s.mon_cfg[sl] != key || s.mon_wr[sl] != 0) {
                    packet_msg_short f{};
                    f.mon_config_register.msb_sid = (sob / 8) >> 8;
                    s.lbw(base + 0x10000 + m * 4, f.value);
                    s.lbw(base + 0x8000 + m * 4, uint32_t(dst));
                    s.lbw(base + 0xa000 + m * 4, uint32_t(dst >> 32));
                    s.lbw(base + 0xc000 + m * 4, 1);
                    s.mon_cfg[sl] = key;
                    s.mon_wr[sl] = 0;
                    batch_lbws += 4;
                }
                ++m;
            };
            if (st.engine_mask & 1u) cfg_one(kMme0FenceAddr);
            if (st.engine_mask & 2u) cfg_one(kMme2FenceAddr);
        } else {
            const uint32_t mon_tpcs = (st.engine_mask <= 16u) ? 16u : 24u;
            for (uint32_t i = 0; i < mon_tpcs; i += 4) {
                if (batch_lbws > 2500) flush_cfg();
                constexpr uint32_t cnt = 4u;
                for (uint32_t j = 0; j < cnt; ++j) {
                    const uint32_t m = s.mon_base + st.mon_first + i + j, sl = m % 2048;
                    const uint64_t dst = tpc_fence_addr(i + j);
                    const uint8_t wr = j ? 0 : uint8_t(cnt - 1);
                    const uint64_t key = dst ^ (uint64_t((sob / 8) >> 8) << 1) ^ 1ull;
                    if (s.mon_cfg[sl] == key && s.mon_wr[sl] == wr) continue;
                    packet_msg_short f{};
                    f.mon_config_register.msb_sid = (sob / 8) >> 8;
                    f.mon_config_register.wr_num = wr;
                    s.lbw(base + 0x10000 + m * 4, f.value);
                    s.lbw(base + 0x8000 + m * 4, uint32_t(dst));
                    s.lbw(base + 0xa000 + m * 4, uint32_t(dst >> 32));
                    s.lbw(base + 0xc000 + m * 4, 1);
                    s.mon_cfg[sl] = key;
                    s.mon_wr[sl] = wr;
                    batch_lbws += 4;
                }
            }
        }
    }
    flush_cfg();
}

static void emit_plan_stages(DirectRuntime::Impl& s, const DirectPlan::Impl& p) {
    const uint64_t base = mmDCORE2_SYNC_MNGR_OBJS_BASE;
    for (uint32_t i = 0; i < p.max_sob_used; ++i) s.lbw(base + (s.sob_base + i) * 4, 0);
    for (const auto& st : p.stages) {
        if (st.wait_sob >= 0) {
            const uint32_t sob = s.sob_base + uint32_t(st.wait_sob);
            if (st.group == SCAL_MME_COMPUTE_GROUP) {
                uint32_t m = s.mon_base + st.mon_first;
                if (st.engine_mask & 1u) s.arm_monitor(m++, sob, st.wait_target, kMme0FenceAddr);
                if (st.engine_mask & 2u) s.arm_monitor(m++, sob, st.wait_target, kMme2FenceAddr);
            } else {
                const uint32_t mon_tpcs = (st.engine_mask <= 16u) ? 16u : 24u;
                for (uint32_t i = 0; i < mon_tpcs; i += 4) {
                    s.arm_monitor_multi(s.mon_base + st.mon_first + i, 4, sob, st.wait_target,
                                        &DirectRuntime::kTpcFenceAddr[i]);
                }
            }
        }
        for (const auto& ecb : st.ecbs) s.queue_ecb(ecb);
    }
}

static uint32_t calc_plan_cmd_bytes(const DirectRuntime::Impl& s,
                                    const DirectPlan::Impl& p,
                                    uint32_t* out_misses = nullptr,
                                    bool assume_all_misses = false) {
    uint32_t lbws = p.max_sob_used + 2u;  // chain_sob clear + chain_mon arm + plan SOB clears
    uint32_t ecbs = 0u;
    uint32_t misses = 0u;
    for (const auto& st : p.stages) {
        if (st.wait_sob >= 0) {
            const uint32_t sob = s.sob_base + uint32_t(st.wait_sob);
            if (st.group == SCAL_MME_COMPUTE_GROUP) {
                uint32_t m = s.mon_base + st.mon_first;
                auto count_mme = [&](uint64_t dst) {
                    ++lbws;  // arm LBW
                    const uint32_t sl = m % 2048u;
                    const uint64_t key = dst ^ (uint64_t((sob / 8u) >> 8) << 1) ^ 1ull;
                    if (assume_all_misses || !s.mon_rearm_only || s.mon_cfg[sl] != key || s.mon_wr[sl] != 0u) {
                        lbws += 4u;
                        ++misses;
                    }
                    ++m;
                };
                if (st.engine_mask & 1u) count_mme(kMme0FenceAddr);
                if (st.engine_mask & 2u) count_mme(kMme2FenceAddr);
            } else {
                const uint32_t mon_tpcs = (st.engine_mask <= 16u) ? 16u : 24u;
                for (uint32_t i = 0; i < mon_tpcs; i += 4u) {
                    ++lbws;  // group arm LBW
                    for (uint32_t j = 0; j < 4u; ++j) {
                        const uint32_t m = s.mon_base + st.mon_first + i + j;
                        const uint32_t sl = m % 2048u;
                        const uint8_t wr = j ? 0u : 3u;
                        const uint64_t dst = tpc_fence_addr(i + j);
                        const uint64_t key = dst ^ (uint64_t((sob / 8u) >> 8) << 1) ^ 1ull;
                        if (assume_all_misses || !s.mon_rearm_only || s.mon_cfg[sl] != key || s.mon_wr[sl] != wr) {
                            lbws += 4u;
                            ++misses;
                        }
                    }
                }
            }
        }
        ecbs += static_cast<uint32_t>(st.ecbs.size());
    }
    if (out_misses) *out_misses = misses;
    // Strict upper bound including 64-byte line-boundary NOP padding:
    // each LBW = 12 B (<= 16 B amortized + 16 B per stage transition),
    // each ECB = update (16 B, <= 28 B w/ pad) + dispatch (12 B, <= 20 B w/ pad) <= 64 B,
    // plus 128 B slack for fence_wait and boundary alignment.
    return lbws * 16u + ecbs * 64u + static_cast<uint32_t>(p.stages.size()) * 16u + 128u;
}

uint64_t DirectPlan::submit_async(bool chain_next) {
    auto& p = *impl_;
    if (!p.prepared) prepare();
    p.rt.flush_icache_if_dirty();
    auto& s = p.rt.impl();
    if (p.any_dirty) {
        DirectPlan* self = this;
        p.rt.flush_patches(std::span<DirectPlan* const>(&self, 1));
    }
    const uint64_t base = mmDCORE2_SYNC_MNGR_OBJS_BASE;
    s.begin();
    if (s.chain_enabled) {
        s.lbw(base + s.chain_sob * 4, 0);
        s.arm_only(chain_next ? s.chain_mon_both : s.chain_mon_host, s.chain_sob, p.host_credits);
    }
    emit_plan_stages(s, p);
    if (s.chain_enabled && chain_next) {
        s.fence_wait(DirectRuntime::Impl::kChainFenceId, 1);
    }
    const uint32_t cr = s.chain_enabled ? 1u : p.host_credits;
    s.submit(cr);
    return cr;
}

void DirectRuntime::wait_async(uint64_t credits) {
    if (credits > 0) impl_->wait_fence(credits);
}

double DirectPlan::run() {
    auto& p = *impl_;
    if (!p.prepared) prepare();
    p.rt.flush_icache_if_dirty();
    auto& s = p.rt.impl();
    if (p.any_dirty) {
        DirectPlan* self = this;
        p.rt.flush_patches(std::span<DirectPlan* const>(&self, 1));
    }
    const uint64_t base = mmDCORE2_SYNC_MNGR_OBJS_BASE;
    s.begin();
    if (s.chain_enabled) {
        s.lbw(base + s.chain_sob * 4, 0);
        s.arm_only(s.chain_mon_host, s.chain_sob, p.host_credits);
    }
    emit_plan_stages(s, p);
    const double t0 = now_us();
    const uint32_t cr = s.chain_enabled ? 1u : p.host_credits;
    s.submit(cr);
    s.wait_fence(cr);
    return now_us() - t0;
}

double DirectRuntime::run_chain(std::span<DirectPlan* const> plans, uint64_t extra_in_flight) {
    flush_icache_if_dirty();
    auto& s = *impl_;
    if (plans.empty()) {
        if (extra_in_flight > 0u) s.wait_fence(extra_in_flight);
        return 0.0;
    }
    if (!s.chain_enabled) {
        if (extra_in_flight > 0u) s.wait_fence(extra_in_flight);
        double tot = 0.0;
        for (DirectPlan* pl : plans) {
            if (pl) tot += pl->run();
        }
        return tot;
    }
    if (plans.size() == 1 && extra_in_flight == 0u) {
        return plans[0] ? plans[0]->run() : 0.0;
    }
    bool any_dirty = false;
    for (DirectPlan* pl : plans) {
        if (!pl) continue;
        if (!pl->impl().prepared) pl->prepare();
        if (pl->impl().any_dirty) any_dirty = true;
    }
    if (any_dirty) flush_patches(plans);

    SmallPlanBuf active;
    for (DirectPlan* pl : plans) {
        if (pl) active.push_back(pl);
    }
    if (active.empty()) {
        if (extra_in_flight > 0u) s.wait_fence(extra_in_flight);
        return 0.0;
    }

    // Pipelined 64 KiB chunks inside the 256 KiB ring, with O(1) max_cmd_bytes fast check
    // + exact mon_cfg-aware fallback and ring-occupancy draining (up to 3 chunks in flight).
    constexpr uint32_t kChunkBudget = 65536u;
    constexpr uint32_t kMaxInflightChunks = 3u;
    const uint64_t base = mmDCORE2_SYNC_MNGR_OBJS_BASE;
    const double t0 = now_us();
    uint32_t in_flight = static_cast<uint32_t>(extra_in_flight);
    if (in_flight >= kMaxInflightChunks) {
        s.wait_fence(in_flight - (kMaxInflightChunks - 1u));
        in_flight = kMaxInflightChunks - 1u;
    }
    s.begin();
    uint32_t chunk_start_pi = s.pi;
    uint32_t chunk_free_budget = s.ring_free_bytes() > 256u ? (s.ring_free_bytes() - 256u) : 0u;

    for (size_t i = 0; i < active.size(); ++i) {
        auto& p = active[i]->impl();
        const bool is_final = (i + 1 == active.size());
        const uint32_t cur_chunk = s.pi - chunk_start_pi;
        if (cur_chunk == 0u) {
            if (in_flight > 0u && s.ring_free_bytes() < p.max_cmd_bytes + 256u) {
                const uint32_t need_this_exact = calc_plan_cmd_bytes(s, p, nullptr, false);
                while (in_flight > 0u && s.ring_free_bytes() < need_this_exact + 256u) {
                    s.wait_fence(1);
                    --in_flight;
                }
            }
            chunk_free_budget = s.ring_free_bytes() > 256u ? (s.ring_free_bytes() - 256u) : 0u;
        }
        const uint32_t max_chunk_now = std::min(kChunkBudget, chunk_free_budget);
        bool is_chunk_end = false;
        if (!is_final && (cur_chunk + p.max_cmd_bytes + active[i + 1]->impl().max_cmd_bytes > max_chunk_now)) {
            uint32_t misses_this = 0u;
            const uint32_t need_this = calc_plan_cmd_bytes(s, p, &misses_this, false);
            const uint32_t need_next = calc_plan_cmd_bytes(s, active[i + 1]->impl(), nullptr, misses_this > 0u);
            is_chunk_end = (cur_chunk + need_this + need_next > max_chunk_now);
        }

        s.lbw(base + s.chain_sob * 4, 0);
        const uint32_t cmon = is_final ? s.chain_mon_host : (is_chunk_end ? s.chain_mon_both : s.chain_mon_fence);
        s.arm_only(cmon, s.chain_sob, p.host_credits);
        emit_plan_stages(s, p);
        if (!is_final) s.fence_wait(Impl::kChainFenceId, 1);

        if (is_final || is_chunk_end) {
            s.submit(1u);
            ++in_flight;
            s.begin();
            chunk_start_pi = s.pi;
            if (!is_final && in_flight >= kMaxInflightChunks) {
                s.wait_fence(1);
                --in_flight;
            }
            chunk_free_budget = s.ring_free_bytes() > 256u ? (s.ring_free_bytes() - 256u) : 0u;
        }
    }
    if (in_flight > 0) s.wait_fence(in_flight);
    return now_us() - t0;
}

uint64_t DirectRuntime::submit_chain_async(std::span<DirectPlan* const> plans) {
    auto& s = *impl_;
    if (plans.empty()) return 0ull;
    SmallPlanBuf active;
    bool any_dirty = false;
    for (DirectPlan* pl : plans) {
        if (!pl) continue;
        if (!pl->impl().prepared) pl->prepare();
        if (pl->impl().any_dirty) any_dirty = true;
        active.push_back(pl);
    }
    if (active.empty()) return 0ull;
    if (any_dirty) flush_patches(active.span());
    if (!s.chain_enabled || active.size() == 1u) {
        for (size_t i = 0; i + 1u < active.size(); ++i) (void)active[i]->run();
        return active.back()->submit_async();
    }

    constexpr uint32_t kChunkBudget = 65536u;
    constexpr uint32_t kMaxInflightChunks = 3u;
    const uint64_t base = mmDCORE2_SYNC_MNGR_OBJS_BASE;
    uint32_t in_flight = 0;
    s.begin();
    uint32_t chunk_start_pi = s.pi;
    uint32_t chunk_free_budget = s.ring_free_bytes() > 256u ? (s.ring_free_bytes() - 256u) : 0u;

    for (size_t i = 0; i < active.size(); ++i) {
        auto& p = active[i]->impl();
        const bool is_final = (i + 1u == active.size());
        const uint32_t cur_chunk = s.pi - chunk_start_pi;
        if (cur_chunk == 0u) {
            if (in_flight > 0u && s.ring_free_bytes() < p.max_cmd_bytes + 256u) {
                const uint32_t need_this_exact = calc_plan_cmd_bytes(s, p, nullptr, false);
                while (in_flight > 0u && s.ring_free_bytes() < need_this_exact + 256u) {
                    s.wait_fence(1);
                    --in_flight;
                }
            }
            chunk_free_budget = s.ring_free_bytes() > 256u ? (s.ring_free_bytes() - 256u) : 0u;
        }
        const uint32_t max_chunk_now = std::min(kChunkBudget, chunk_free_budget);
        bool is_chunk_end = false;
        if (!is_final && (cur_chunk + p.max_cmd_bytes + active[i + 1u]->impl().max_cmd_bytes > max_chunk_now)) {
            uint32_t misses_this = 0u;
            const uint32_t need_this = calc_plan_cmd_bytes(s, p, &misses_this, false);
            const uint32_t need_next = calc_plan_cmd_bytes(s, active[i + 1u]->impl(), nullptr, misses_this > 0u);
            is_chunk_end = (cur_chunk + need_this + need_next > max_chunk_now);
        }

        s.lbw(base + s.chain_sob * 4, 0);
        const uint32_t cmon = is_final ? s.chain_mon_host : (is_chunk_end ? s.chain_mon_both : s.chain_mon_fence);
        s.arm_only(cmon, s.chain_sob, p.host_credits);
        emit_plan_stages(s, p);
        if (!is_final) s.fence_wait(Impl::kChainFenceId, 1);

        if (is_final || is_chunk_end) {
            s.submit(1u);
            ++in_flight;
            if (!is_final) {
                s.begin();
                chunk_start_pi = s.pi;
                if (in_flight >= kMaxInflightChunks) {
                    s.wait_fence(1);
                    --in_flight;
                }
                chunk_free_budget = s.ring_free_bytes() > 256u ? (s.ring_free_bytes() - 256u) : 0u;
            }
        }
    }
    if (in_flight > 1) {
        s.wait_fence(in_flight - 1);
        in_flight = 1;
    }
    return in_flight;
}

double DirectRuntime::run_chain_with_hcl_wait(std::span<DirectPlan* const> pre_plans,
                                              uint64_t hcl_target_ctr,
                                              std::span<DirectPlan* const> post_plans) {
    const double t0 = now_us();
    const uint64_t in_flight = submit_chain_with_hcl_wait_async(pre_plans, hcl_target_ctr, post_plans);
    if (in_flight > 0u) wait_async(in_flight);
    return now_us() - t0;
}

uint64_t DirectRuntime::submit_chain_with_hcl_wait_async(std::span<DirectPlan* const> pre_plans,
                                                         uint64_t hcl_target_ctr,
                                                         std::span<DirectPlan* const> post_plans,
                                                         bool chain_next) {
    flush_icache_if_dirty();
    auto& s = *impl_;
    if (!s.chain_enabled || !s.ext_cq_wait_enabled) {
        throw std::runtime_error("ep4_direct: submit_chain_with_hcl_wait_async requires chain_enabled + init_hcl_dev_wait()");
    }

    SmallPlanBuf pre_active;
    SmallPlanBuf post_active;
    SmallPlanBuf all_plans;
    bool any_dirty = false;
    for (DirectPlan* pl : pre_plans) {
        if (!pl) continue;
        if (!pl->impl().prepared) pl->prepare();
        if (pl->impl().any_dirty) any_dirty = true;
        pre_active.push_back(pl);
        all_plans.push_back(pl);
    }
    for (DirectPlan* pl : post_plans) {
        if (!pl) continue;
        if (!pl->impl().prepared) pl->prepare();
        if (pl->impl().any_dirty) any_dirty = true;
        post_active.push_back(pl);
        all_plans.push_back(pl);
    }
    if (any_dirty) flush_patches(all_plans.span());

    constexpr uint32_t kChunkBudget = 65536u;
    constexpr uint32_t kMaxInflightChunks = 3u;
    const uint64_t base2 = mmDCORE2_SYNC_MNGR_OBJS_BASE;
    const auto lmw = encode_long_sob_monitor(s.ext_long_so_index, hcl_target_ctr);
    uint32_t in_flight = 0;
    s.begin();
    uint32_t chunk_start_pi = s.pi;
    uint32_t chunk_free_budget = s.ring_free_bytes() > 256u ? (s.ring_free_bytes() - 256u) : 0u;

    // 1. Optional pre_plans (e.g., mHC proj+Sinkhorn overlapped with in-flight HCL collective!)
    for (size_t i = 0; i < pre_active.size(); ++i) {
        auto& p = pre_active[i]->impl();
        const uint32_t cur_chunk = s.pi - chunk_start_pi;
        if (cur_chunk == 0u) {
            if (in_flight > 0u && s.ring_free_bytes() < p.max_cmd_bytes + 256u) {
                const uint32_t need_this_exact = calc_plan_cmd_bytes(s, p, nullptr, false);
                while (in_flight > 0u && s.ring_free_bytes() < need_this_exact + 256u) {
                    s.wait_fence(1);
                    --in_flight;
                }
            }
            chunk_free_budget = s.ring_free_bytes() > 256u ? (s.ring_free_bytes() - 256u) : 0u;
        }
        const uint32_t next_max =
            (i + 1u < pre_active.size())
                ? pre_active[i + 1u]->impl().max_cmd_bytes
                : (128u + (post_active.empty() ? 0u : post_active[0]->impl().max_cmd_bytes));
        const uint32_t max_chunk_now = std::min(kChunkBudget, chunk_free_budget);
        bool is_chunk_end = false;
        if (cur_chunk + p.max_cmd_bytes + next_max > max_chunk_now) {
            uint32_t misses_this = 0u;
            const uint32_t need_this = calc_plan_cmd_bytes(s, p, &misses_this, false);
            const uint32_t need_next =
                (i + 1u < pre_active.size())
                    ? calc_plan_cmd_bytes(s, pre_active[i + 1u]->impl(), nullptr, misses_this > 0u)
                    : (128u + (post_active.empty()
                                   ? 0u
                                   : calc_plan_cmd_bytes(s, post_active[0]->impl(), nullptr, misses_this > 0u)));
            is_chunk_end = (cur_chunk + need_this + need_next > max_chunk_now);
        }

        s.lbw(base2 + s.chain_sob * 4, 0);
        s.arm_only(is_chunk_end ? s.chain_mon_both : s.chain_mon_fence, s.chain_sob, p.host_credits);
        emit_plan_stages(s, p);
        s.fence_wait(Impl::kChainFenceId, 1);

        if (is_chunk_end) {
            s.submit(1u);
            ++in_flight;
            s.begin();
            chunk_start_pi = s.pi;
            if (in_flight >= kMaxInflightChunks) {
                s.wait_fence(1);
                --in_flight;
            }
            chunk_free_budget = s.ring_free_bytes() > 256u ? (s.ring_free_bytes() - 256u) : 0u;
        }
    }

    // 2. Hardware-side SM3 60-bit Long-SOB wait on HCL external CQ >= hcl_target_ctr -> FENCE_WAIT(63)!
    //    Per Synapse ScalMonitorBase & HCL HclGraphSyncGen2Arch: only rewrite upper 15-bit words (3..1) when
    //    their value changes, and always write mon_id+0 last to arm the 60-bit long monitor.
    if (s.pi - chunk_start_pi == 0u) {
        const uint32_t max_mon_and_first = 128u + (post_active.empty() ? 0u : post_active[0]->impl().max_cmd_bytes);
        if (in_flight > 0u && s.ring_free_bytes() < max_mon_and_first + 256u) {
            const uint32_t need_mon_and_first =
                128u + (post_active.empty() ? 0u : calc_plan_cmd_bytes(s, post_active[0]->impl(), nullptr, false));
            while (in_flight > 0u && s.ring_free_bytes() < need_mon_and_first + 256u) {
                s.wait_fence(1);
                --in_flight;
            }
        }
        chunk_free_budget = s.ring_free_bytes() > 256u ? (s.ring_free_bytes() - 256u) : 0u;
    }
    for (int i = 3; i >= 1; --i) {
        const uint32_t w = lmw.mon_arm[static_cast<size_t>(i)];
        if (w != s.ext_last_arm_hi[static_cast<size_t>(i - 1)]) {
            s.lbw(s.ext_sm_base + 0xe000 + (s.ext_mon_id + uint32_t(i)) * 4u, w);
            s.ext_last_arm_hi[static_cast<size_t>(i - 1)] = w;
        }
    }
    s.lbw(s.ext_sm_base + 0xe000 + s.ext_mon_id * 4u, lmw.mon_arm[0]);
    s.fence_wait(Impl::kChainFenceId, 1);

    if (post_active.empty()) {
        s.lbw(base2 + s.host_sob * 4u, 0x80000001u);
        s.submit(1u);
        ++in_flight;
    } else {
        // 3. Immediately dispatch post_plans on-device with ZERO host sync or launch roundtrip!
        for (size_t i = 0; i < post_active.size(); ++i) {
            auto& p = post_active[i]->impl();
            const bool is_final = (i + 1 == post_active.size());
            const uint32_t cur_chunk = s.pi - chunk_start_pi;
            if (cur_chunk == 0u) {
                if (in_flight > 0u && s.ring_free_bytes() < p.max_cmd_bytes + 256u) {
                    const uint32_t need_this_exact = calc_plan_cmd_bytes(s, p, nullptr, false);
                    while (in_flight > 0u && s.ring_free_bytes() < need_this_exact + 256u) {
                        s.wait_fence(1);
                        --in_flight;
                    }
                }
                chunk_free_budget = s.ring_free_bytes() > 256u ? (s.ring_free_bytes() - 256u) : 0u;
            }
            const uint32_t max_chunk_now = std::min(kChunkBudget, chunk_free_budget);
            bool is_chunk_end = false;
            if (!is_final && (cur_chunk + p.max_cmd_bytes + post_active[i + 1]->impl().max_cmd_bytes > max_chunk_now)) {
                uint32_t misses_this = 0u;
                const uint32_t need_this = calc_plan_cmd_bytes(s, p, &misses_this, false);
                const uint32_t need_next = calc_plan_cmd_bytes(s, post_active[i + 1]->impl(), nullptr, misses_this > 0u);
                is_chunk_end = (cur_chunk + need_this + need_next > max_chunk_now);
            }

            s.lbw(base2 + s.chain_sob * 4, 0);
            const uint32_t cmon =
                is_final ? (chain_next ? s.chain_mon_both : s.chain_mon_host)
                         : (is_chunk_end ? s.chain_mon_both : s.chain_mon_fence);
            s.arm_only(cmon, s.chain_sob, p.host_credits);
            emit_plan_stages(s, p);
            if (!is_final || chain_next) s.fence_wait(Impl::kChainFenceId, 1);

            if (is_final || is_chunk_end) {
                s.submit(1u);
                ++in_flight;
                if (!is_final) {
                    s.begin();
                    chunk_start_pi = s.pi;
                    if (in_flight >= kMaxInflightChunks) {
                        s.wait_fence(1);
                        --in_flight;
                    }
                    chunk_free_budget = s.ring_free_bytes() > 256u ? (s.ring_free_bytes() - 256u) : 0u;
                }
            }
        }
    }
    if (in_flight > 1) {
        s.wait_fence(in_flight - 1);
        in_flight = 1;
    }
    return in_flight;
}

void DirectRuntime::flush_patches(std::span<DirectPlan* const> plans) {
    flush_patches_and_upload(plans, 0, nullptr, 0);
}

void DirectRuntime::reserve_async_patch_stage(size_t bytes) {
    impl_->ensure_async_patch_buf(bytes);
}

void DirectRuntime::stage_patches_async(std::span<DirectPlan* const> plans) {
    auto& s = *impl_;
    s.async_copy_srcs.clear();
    s.async_copy_sizes.clear();
    s.async_copy_dsts.clear();
    s.async_overflow_plans.clear();

    // Fast Zero-Copy Path for plans with pinned_shadow (ZERO memcpy! 1 contiguous DMA directly from pinned shadow!)
    // + Coalesced staging path for unpinned plans.
    struct DirtyRun {
        DirectPlan::Impl* p = nullptr;
        size_t first_idx = 0;
        size_t last_idx = 0;
        uint64_t dst_addr = 0;
        size_t span_bytes = 0;
    };
    std::vector<DirtyRun> runs;
    size_t total = 0u;
    for (DirectPlan* pl : plans) {
        if (!pl) continue;
        auto& p = pl->impl();
        if (!p.any_dirty) continue;
        if (p.pinned_shadow) {
            const auto base_src = reinterpret_cast<uintptr_t>(p.pinned_shadow);
            for (const auto& sp : p.pinned_patch_spans) {
                if (sp.second >= 8u && *reinterpret_cast<const uint64_t*>(base_src + sp.first) == 0ull) {
                    const char* rk = std::getenv("RANK");
                    std::fprintf(stderr,
                                 "[ep4_direct][GUARD] ZERO pinned_shadow in stage_patches_async! rank=%s host=%p off=0x%x sz=0x%x dev=0x%llx\n",
                                 rk ? rk : "?", p.pinned_shadow, sp.first, sp.second,
                                 static_cast<unsigned long long>(p.code_dev_base));
                    std::fflush(stderr);
                    throw std::runtime_error("ep4_direct: corrupted zero pinned_shadow detected in stage_patches_async");
                }
                s.async_copy_srcs.push_back(base_src + sp.first);
                s.async_copy_sizes.push_back(sp.second);
                s.async_copy_dsts.push_back(p.code_dev_base + sp.first);
            }
            p.any_dirty = false;
            continue;
        }
        if (p.dirty_ecbs.empty()) {
            p.any_dirty = false;
            continue;
        }
        size_t idx = 0;
        bool in_run = false;
        DirtyRun cur{};
        size_t gap_bytes = 0u;
        for (const auto& st : p.stages) {
            for (const auto& ecb : st.ecbs) {
                if (ecb.dirty) {
                    if (!in_run) {
                        cur = {&p, idx, idx, ecb.code_dev_addr, ecb.shadow.size()};
                        in_run = true;
                        gap_bytes = 0u;
                    } else if (cur.dst_addr + cur.span_bytes + gap_bytes == ecb.code_dev_addr && gap_bytes <= 8192u) {
                        cur.last_idx = idx;
                        cur.span_bytes += gap_bytes + ecb.shadow.size();
                        gap_bytes = 0u;
                    } else {
                        runs.push_back(cur);
                        total += (cur.span_bytes + 63u) & ~size_t(63u);
                        cur = {&p, idx, idx, ecb.code_dev_addr, ecb.shadow.size()};
                        gap_bytes = 0u;
                    }
                } else if (in_run) {
                    if (cur.dst_addr + cur.span_bytes + gap_bytes == ecb.code_dev_addr &&
                        gap_bytes + ecb.shadow.size() <= 8192u) {
                        gap_bytes += ecb.shadow.size();
                    } else {
                        runs.push_back(cur);
                        total += (cur.span_bytes + 63u) & ~size_t(63u);
                        in_run = false;
                        gap_bytes = 0u;
                    }
                }
                ++idx;
            }
        }
        if (in_run) {
            runs.push_back(cur);
            total += (cur.span_bytes + 63u) & ~size_t(63u);
        }
    }
    if (!total) {
        for (DirectPlan* pl : plans) {
            if (!pl) continue;
            if (!pl->impl().pinned_shadow) {
                pl->impl().dirty_ecbs.clear();
                pl->impl().any_dirty = false;
            }
        }
        return;
    }
    if (!s.async_patch_stage || total > s.async_patch_stage_cap) {
        // Fallback: defer resize + copy to main-thread submit_staged_patches_async().
        s.async_overflow_plans.assign(plans.begin(), plans.end());
        return;
    }
    s.async_copy_srcs.reserve(runs.size());
    s.async_copy_sizes.reserve(runs.size());
    s.async_copy_dsts.reserve(runs.size());
    size_t off = 0;
    size_t r_idx = 0;
    for (DirectPlan* pl : plans) {
        if (!pl) continue;
        auto& p = pl->impl();
        if (!p.any_dirty) continue;
        size_t idx = 0;
        for (auto& st : p.stages) {
            for (auto& ecb : st.ecbs) {
                if (r_idx < runs.size() && runs[r_idx].p == &p && idx == runs[r_idx].first_idx) {
                    const size_t span_start_off = off;
                    const size_t end_i = runs[r_idx].last_idx;
                    // Copy this contiguous dirty run
                    size_t run_off = off;
                    std::memcpy(static_cast<char*>(s.async_patch_stage) + run_off, ecb.shadow.data(), ecb.shadow.size());
                    run_off += ecb.shadow.size();
                    ecb.dirty = false;
                    if (idx == end_i) {
                        s.async_copy_srcs.push_back(reinterpret_cast<uintptr_t>(s.async_patch_stage) + span_start_off);
                        s.async_copy_sizes.push_back(runs[r_idx].span_bytes);
                        s.async_copy_dsts.push_back(runs[r_idx].dst_addr);
                        off = (run_off + 63u) & ~size_t(63u);
                        ++r_idx;
                    } else {
                        off = run_off;
                    }
                } else if (r_idx < runs.size() && runs[r_idx].p == &p && idx > runs[r_idx].first_idx &&
                           idx <= runs[r_idx].last_idx) {
                    std::memcpy(static_cast<char*>(s.async_patch_stage) + off, ecb.shadow.data(), ecb.shadow.size());
                    off += ecb.shadow.size();
                    ecb.dirty = false;
                    if (idx == runs[r_idx].last_idx) {
                        const size_t span_start_off = off - runs[r_idx].span_bytes;
                        s.async_copy_srcs.push_back(reinterpret_cast<uintptr_t>(s.async_patch_stage) + span_start_off);
                        s.async_copy_sizes.push_back(runs[r_idx].span_bytes);
                        s.async_copy_dsts.push_back(runs[r_idx].dst_addr);
                        off = (off + 63u) & ~size_t(63u);
                        ++r_idx;
                    }
                }
                ++idx;
            }
        }
        p.dirty_ecbs.clear();
        p.any_dirty = false;
    }
}

void DirectRuntime::submit_staged_patches_async() {
    auto& s = *impl_;
    if (!s.async_overflow_plans.empty()) {
        std::vector<DirectPlan*> ov = std::move(s.async_overflow_plans);
        s.async_overflow_plans.clear();
        flush_patches_async(ov);
        return;
    }
    if (s.async_copy_srcs.empty()) return;
    if (!s.async_patch_stream) {
        syn_check(synStreamCreateGeneric(&s.async_patch_stream, s.dev_id, 0), "ep4_direct async patch stream");
    }
    if (s.async_copy_srcs.size() == 1u) {
        syn_check(synMemCopyAsync(s.async_patch_stream, s.async_copy_srcs[0], s.async_copy_sizes[0],
                                  s.async_copy_dsts[0], HOST_TO_DRAM),
                  "ep4_direct async patch upload");
    } else {
        syn_check(synMemCopyAsyncMultiple(s.async_patch_stream,
                                          s.async_copy_srcs.data(),
                                          s.async_copy_sizes.data(),
                                          s.async_copy_dsts.data(),
                                          HOST_TO_DRAM,
                                          static_cast<uint64_t>(s.async_copy_srcs.size())),
                  "ep4_direct async patch upload multi");
    }
    s.async_patch_pending = true;
}

void DirectRuntime::flush_patches_async(std::span<DirectPlan* const> plans) {
    auto& s = *impl_;
    size_t total = 0u;
    size_t pinned_count = 0u;
    for (DirectPlan* pl : plans) {
        if (!pl) continue;
        auto& p = pl->impl();
        if (!p.any_dirty) continue;
        if (p.pinned_shadow) {
            pinned_count += p.pinned_patch_spans.size();
            continue;
        }
        for (PreparedEcb* ecb : p.dirty_ecbs) total += (ecb->shadow.size() + 63u) & ~size_t(63u);
    }
    if (!total && !pinned_count) {
        for (DirectPlan* pl : plans) {
            if (!pl) continue;
            pl->impl().dirty_ecbs.clear();
            pl->impl().any_dirty = false;
        }
        return;
    }
    if (total) s.ensure_async_patch_buf(total);
    stage_patches_async(plans);
    submit_staged_patches_async();
}

void DirectRuntime::sync_patches() {
    auto& s = *impl_;
    if (s.async_patch_pending && s.async_patch_stream) {
        sync_stream_low_latency(s.async_patch_stream, "ep4_direct async patch sync");
        s.async_patch_pending = false;
    }
}

void DirectRuntime::flush_patches_and_upload(std::span<DirectPlan* const> plans,
                                             uint64_t dst_addr,
                                             const void* src,
                                             size_t bytes) {
    auto& s = *impl_;
    size_t total = (bytes && src) ? ((bytes + 63u) & ~size_t(63u)) : 0u;
    size_t count = (bytes && src) ? 1u : 0u;
    size_t pinned_count = 0u;
    for (DirectPlan* pl : plans) {
        if (!pl) continue;
        auto& p = pl->impl();
        if (!p.any_dirty) continue;
        if (p.pinned_shadow) {
            pinned_count += p.pinned_patch_spans.size();
            continue;
        }
        for (PreparedEcb* ecb : p.dirty_ecbs) {
            total += (ecb->shadow.size() + 63u) & ~size_t(63u);
            ++count;
        }
    }
    if (!total && !pinned_count) {
        for (DirectPlan* pl : plans) {
            if (!pl) continue;
            pl->impl().dirty_ecbs.clear();
            pl->impl().any_dirty = false;
        }
        return;
    }
    if (total) s.ensure_patch_buf(total);
    s.copy_srcs.clear();
    s.copy_sizes.clear();
    s.copy_dsts.clear();
    s.copy_srcs.reserve(count + pinned_count);
    s.copy_sizes.reserve(count + pinned_count);
    s.copy_dsts.reserve(count + pinned_count);
    size_t off = 0;
    if (bytes && src) {
        std::memcpy(static_cast<char*>(s.patch_stage), src, bytes);
        s.copy_srcs.push_back(reinterpret_cast<uintptr_t>(s.patch_stage));
        s.copy_sizes.push_back(bytes);
        s.copy_dsts.push_back(dst_addr);
        off += (bytes + 63u) & ~size_t(63u);
    }
    for (DirectPlan* pl : plans) {
        if (!pl) continue;
        auto& p = pl->impl();
        if (!p.any_dirty) continue;
        if (p.pinned_shadow) {
            const auto base_src = reinterpret_cast<uintptr_t>(p.pinned_shadow);
            for (const auto& sp : p.pinned_patch_spans) {
                if (!p.host_code_active && sp.second >= 8u &&
                    *reinterpret_cast<const uint64_t*>(base_src + sp.first) == 0ull) {
                    const char* rk = std::getenv("RANK");
                    std::fprintf(stderr,
                                 "[ep4_direct][GUARD] ZERO pinned_shadow in flush_patches! rank=%s host=%p off=0x%x sz=0x%x dev=0x%llx\n",
                                 rk ? rk : "?", p.pinned_shadow, sp.first, sp.second,
                                 static_cast<unsigned long long>(p.code_dev_base));
                    std::fflush(stderr);
                    throw std::runtime_error("ep4_direct: corrupted zero pinned_shadow detected before PDMA");
                }
                s.copy_srcs.push_back(base_src + sp.first);
                s.copy_sizes.push_back(sp.second);
                s.copy_dsts.push_back(p.code_dev_base + sp.first);
            }
            p.any_dirty = false;
            continue;
        }
        for (PreparedEcb* ecb : p.dirty_ecbs) {
            const size_t sz = ecb->shadow.size();
            std::memcpy(static_cast<char*>(s.patch_stage) + off, ecb->shadow.data(), sz);
            s.copy_srcs.push_back(reinterpret_cast<uintptr_t>(s.patch_stage) + off);
            s.copy_sizes.push_back(sz);
            s.copy_dsts.push_back(ecb->code_dev_addr);
            off += (sz + 63u) & ~size_t(63u);
            ecb->dirty = false;
        }
        p.dirty_ecbs.clear();
        p.any_dirty = false;
    }
    if (s.copy_srcs.size() == 1u) {
        syn_check(synMemCopyAsync(s.patch_stream, s.copy_srcs[0], s.copy_sizes[0], s.copy_dsts[0], HOST_TO_DRAM),
                  "ep4_direct batch patch upload");
    } else {
        syn_check(synMemCopyAsyncMultiple(s.patch_stream,
                                          s.copy_srcs.data(),
                                          s.copy_sizes.data(),
                                          s.copy_dsts.data(),
                                          HOST_TO_DRAM,
                                          static_cast<uint64_t>(s.copy_srcs.size())),
                  "ep4_direct batch patch upload multi");
    }
    sync_stream_low_latency(s.patch_stream, "ep4_direct batch patch sync");
}

}  // namespace ep4_direct
