// SPDX-License-Identifier: Apache-2.0
// Direct Gaudi2 MME + TPC + SRAM execution runtime via Synapse's SCAL instance (zero graph compiler overhead).
// Adapted from GaudiInfer (direct_mme.hpp/cpp) for standalone or embedded DeepSeek-V4.1-Flash TP4+EP4 execution.
// Requires SCAL_CONFIG_FILE_PATH (and SCAL_CFG_FILE_PATH) pointing to scal-ep4-direct.json BEFORE synInitialize().
#pragma once

#include <synapse_api.h>
#include <synapse_types.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace ep4_direct {

// Throws std::runtime_error with the SDK's description when `status` is not synSuccess.
void syn_check(synStatus status, const char* operation);

enum class DType : uint8_t { F32, BF16, F16, F8, I32, I64, I16, I8, U8 };

uint64_t dtype_bytes(DType type);
synDataType sdk_type(DType type);
const char* dtype_name(DType type);

// Standalone RAII Synapse session for standalone binaries & benchmarks.
// DirectRuntime itself only requires a synDeviceId, so it also embeds cleanly inside PyTorch/custom processes.
class DeviceSession {
public:
    // If scal_cfg_path is non-empty, configures SCAL_CONFIG_FILE_PATH + SCAL_CFG_FILE_PATH before synInitialize().
    // If enable_hccl is true, sets INIT_HCCL_ON_ACQUIRE=true before synInitialize().
    // If module_id >= 0 (or HLS_MODULE_ID env var is set), acquires that exact module via synDeviceAcquireByModuleId.
    explicit DeviceSession(const std::string& scal_cfg_path = "",
                           int module_id = -1,
                           bool enable_hccl = false);
    ~DeviceSession();
    DeviceSession(const DeviceSession&) = delete;
    DeviceSession& operator=(const DeviceSession&) = delete;

    synDeviceId id() const { return dev_id_; }
    void synchronize() const;

private:
    synDeviceId dev_id_ = 0;
    bool acquired_ = false;
    bool initialized_ = false;
};

// RAII HBM device allocation (128-byte aligned by Synapse).
class DeviceMem {
public:
    DeviceMem() = default;
    DeviceMem(synDeviceId dev_id, uint64_t bytes);
    ~DeviceMem();
    DeviceMem(const DeviceMem&) = delete;
    DeviceMem& operator=(const DeviceMem&) = delete;
    DeviceMem(DeviceMem&& other) noexcept;
    DeviceMem& operator=(DeviceMem&& other) noexcept;

    uint64_t addr() const { return addr_; }
    uint64_t size() const { return bytes_; }
    void reset() noexcept;

private:
    synDeviceId dev_id_ = 0;
    uint64_t addr_ = 0;
    uint64_t bytes_ = 0;
};

// RAII pinned, device-mapped host buffer.
class HostMem {
public:
    HostMem() = default;
    HostMem(synDeviceId dev_id, uint64_t bytes);
    ~HostMem();
    HostMem(const HostMem&) = delete;
    HostMem& operator=(const HostMem&) = delete;
    HostMem(HostMem&& other) noexcept;
    HostMem& operator=(HostMem&& other) noexcept;

    void* data() const { return data_; }
    template <class T>
    T* as() const {
        return static_cast<T*>(data_);
    }
    uint64_t size() const { return bytes_; }
    void reset() noexcept;

private:
    synDeviceId dev_id_ = 0;
    void* data_ = nullptr;
    uint64_t bytes_ = 0;
};

struct MmeDesc {
    uint32_t act = 0;
    uint32_t engine = 0;  // 0: DCORE0_MME_0, 1: DCORE2_MME_0
    std::array<uint32_t, 182> words{};
    bool signals() const { return ((words[(0x148 - 8) / 4] >> 6) & 1u) != 0; }
};

struct MmeTemplate {
    std::vector<MmeDesc> descs;
    uint32_t signal_count = 0;  // number of descriptors with signalEn0 == 1
    uint32_t engine_mask = 0;   // bit 0: engine 0 used, bit 1: engine 1 used

    // Parse all act_*_mme_descriptor_dump_*.txt in `dir` (or `dir/mme_debug` if present).
    static MmeTemplate load_dir(const std::string& dir);
};

// Hardware TPC tensor descriptor parameters (dim 0 fastest, matching Gaudi2TpcDesc).
struct DirectTpcTensor {
    uint64_t addr = 0;
    DType dtype = DType::BF16;
    uint32_t dims = 2;  // 1..5
    uint32_t sizes[5] = {1, 1, 1, 1, 1};
    uint32_t strides[5] = {0, 0, 0, 0, 0};  // 0 => compact row-major from sizes[]
    uint32_t padding = 0;
};

class DirectPlan;

// Process-wide SCAL direct-dispatch context borrowing an already-acquired Synapse device.
class DirectRuntime {
public:
    // Helper to configure SCAL_CONFIG_FILE_PATH / SCAL_CFG_FILE_PATH / INIT_HCCL_ON_ACQUIRE before synInitialize().
    static void configure_scal_env(const std::string& scal_cfg_path, bool enable_hccl = false);

    explicit DirectRuntime(synDeviceId dev_id);
    ~DirectRuntime();
    DirectRuntime(const DirectRuntime&) = delete;
    DirectRuntime& operator=(const DirectRuntime&) = delete;

    synDeviceId device_id() const;
    int fd() const;
    uint64_t sram_base() const;
    uint64_t sram_size() const;
    uint32_t sob_base() const;
    uint32_t sob_count() const;
    uint32_t monitor_base() const;
    uint32_t monitor_count() const;
    uint32_t host_sob() const;
    bool chain_enabled() const;
    size_t hbm_pool_used_bytes() const;
    size_t hbm_pool_plans() const;

    // Extract .text from a tpc-clang ELF32/ELF64 .o file and upload into SCAL hbm_binary (cached).
    // Automatically inspects `.tpc_metadata[4]` to detect HW-LUT kernels requiring kernel_config.small_vlm = 1!
    uint64_t load_tpc_elf(const std::string& obj_path);
    bool isa_uses_small_vlm(uint64_t isa) const;
    size_t isa_text_bytes(uint64_t isa) const;
    void set_icache_flush_isa(uint64_t isa);
    bool has_icache_flush_isa() const;
    void flush_icache_if_dirty();
    static bool inspect_tpc_elf_small_vlm(const std::string& obj_path);

    // Synchronous HBM <-> SRAM / HBM <-> HBM copy (reuses persistent copy stream).
    void copy_sync(uint64_t src, uint64_t dst, uint64_t bytes) const;
    struct CopySpan {
        uint64_t src = 0;
        uint64_t dst = 0;
        uint64_t bytes = 0;
    };
    void copy_batch_sync(std::span<const CopySpan> ops) const;

    // Batched Host <-> Device staging span descriptors.
    struct UploadSpan {
        const void* host_src = nullptr;
        uint64_t dev_dst = 0;
        uint64_t bytes = 0;
    };
    struct DownloadSpan {
        uint64_t dev_src = 0;
        void* host_dst = nullptr;
        uint64_t bytes = 0;
    };

    // Synchronous Host -> Device (HBM or SRAM) and Device -> Host copies using reusable pinned staging buffer.
    void upload_sync(const void* host_src, uint64_t dev_dst, uint64_t bytes);
    void download_sync(uint64_t dev_src, void* host_dst, uint64_t bytes);
    // Zero-copy pinned HostMem <-> Device DMA (avoids bounce memcpy & host page faults on multi-MB transfers).
    void upload_pinned_sync(const HostMem& host_src, uint64_t dev_dst, uint64_t bytes);
    void upload_pinned_offset_sync(const HostMem& host_src, uint64_t host_off, uint64_t dev_dst, uint64_t bytes);
    void upload_pinned_batch_sync(std::span<const UploadSpan> pinned_ops);
    void download_pinned_sync(uint64_t dev_src, HostMem& host_dst, uint64_t bytes);
    void download_pinned_batch_sync(std::span<const DownloadSpan> pinned_ops);
    void upload_batch_sync(std::span<const UploadSpan> ops);
    void download_batch_sync(std::span<const DownloadSpan> ops);
    // Bounded-footprint streaming pinned ring DMA (<= 16 MiB ping-pong pinned buffer, ideal for 100-512 MiB KV41!).
    // When `non_temporal=true`, uses AVX-512/SSE2 non-temporal streaming stores (VMOVNTDQ/MOVNTDQ + sfence)
    // so multi-GB cold KV writes bypass CPU/2LM DDR4 caches and never evict hot Engram or active decode buffers.
    void upload_batch_stream_sync(std::span<const UploadSpan> ops);
    void download_batch_stream_sync(std::span<const DownloadSpan> ops, bool non_temporal = false);

    // Portable non-temporal streaming copy (VMOVNTDQ on AVX-512, MOVNTDQ on SSE2) + sfence.
    static void nt_stream_memcpy(void* dst, const void* src, size_t bytes) noexcept;

    // Upload all dirty patched ECBs across multiple DirectPlans in ONE batched PDMA sync.
    void flush_patches(std::span<DirectPlan* const> plans);

    // Asynchronous ECB patch upload on a dedicated PDMA stream (overlaps compute/HCCL!) + sync barrier.
    void reserve_async_patch_stage(size_t bytes);
    // Pure-CPU shadow staging (zero Synapse calls — safe on a dedicated worker thread when stage is pre-reserved!).
    void stage_patches_async(std::span<DirectPlan* const> plans);
    // Main-thread non-blocking PDMA submission for plans previously staged by stage_patches_async().
    void submit_staged_patches_async();
    void flush_patches_async(std::span<DirectPlan* const> plans);
    void sync_patches();

    // Same as flush_patches, plus one extra HBM upload (e.g., control block) in the same PDMA sync.
    void flush_patches_and_upload(std::span<DirectPlan* const> plans,
                                  uint64_t dst_addr,
                                  const void* src,
                                  size_t bytes);

    // Execute prepared DirectPlans back-to-back on-device via SM2 SOB -> Scheduler ARC MON_EXP_FENCE_UPDATE ->
    // FENCE_WAIT(63) pipelined 256 KiB command ring. Returns total elapsed us.
    // If `extra_in_flight > 0`, retires that many preceding chained async submissions (from submit_async(true)
    // or submit_chain_with_hcl_wait_async(..., true)) together with `plans` with 0.0 us host-GPU drain bubble!
    double run_chain(std::span<DirectPlan* const> plans, uint64_t extra_in_flight = 0);

    // Submit a sequence of prepared plans asynchronously in ONE hardware-chained SCAL submission; wait via wait_async().
    uint64_t submit_chain_async(std::span<DirectPlan* const> plans);

    // Pure-CPU Gaudi2 60-bit Long-SOB monitor encoding (includes H6-3342 2-payload workaround).
    struct LongSobMonitorWords {
        uint32_t mon_config = 0;           // MON_CONFIG for mon_id + 0 (long_sob=1, wr_num=1)
        std::array<uint32_t, 4> mon_arm{}; // MON_ARM[0..3] (emit in reverse order i=3,2,1,0!)
    };
    static LongSobMonitorWords encode_long_sob_monitor(uint32_t long_so_index, uint64_t target_ctr);

    // Pure-CPU exact SCAL command-ring occupancy tracker (shared by DirectRuntime::Impl and CPU unit tests).
    struct RingOccupancyTracker {
        static constexpr uint32_t kDefaultRingBytes = 262144u;
        static constexpr uint32_t kDefaultGuardBytes = 1024u;
        static constexpr uint32_t kMaxInflight = 64u;
        struct Entry {
            uint32_t start_pi = 0u;
            uint32_t end_pi = 0u;
            uint32_t rem_credits = 0u;
        };
        uint32_t ring_bytes = kDefaultRingBytes;
        uint32_t guard_bytes = kDefaultGuardBytes;
        std::array<Entry, kMaxInflight> queue{};
        uint32_t head = 0u;
        uint32_t count = 0u;
        uint32_t high_water = 0u;

        uint32_t oldest_unretired_pi(uint32_t cur_run_start) const noexcept {
            return (count > 0u) ? queue[head].start_pi : cur_run_start;
        }
        uint32_t used_bytes(uint32_t cur_pi, uint32_t cur_run_start) const noexcept {
            return cur_pi - oldest_unretired_pi(cur_run_start);
        }
        uint32_t free_bytes(uint32_t cur_pi, uint32_t cur_run_start) const noexcept {
            const uint32_t used = used_bytes(cur_pi, cur_run_start);
            const uint32_t limit = (ring_bytes > guard_bytes) ? (ring_bytes - guard_bytes) : 0u;
            return (used < limit) ? (limit - used) : 0u;
        }
        bool can_reserve(uint32_t cur_pi, uint32_t cur_run_start, uint32_t pad_plus_bytes) noexcept {
            const uint32_t after = used_bytes(cur_pi, cur_run_start) + pad_plus_bytes;
            const uint32_t limit = (ring_bytes > guard_bytes) ? (ring_bytes - guard_bytes) : 0u;
            if (after > limit) return false;
            if (after > high_water) high_water = after;
            return true;
        }
        bool push_submit(uint32_t start_pi, uint32_t end_pi, uint32_t credits) noexcept {
            if (credits == 0u) return true;
            if (count >= kMaxInflight) return false;
            queue[(head + count) % kMaxInflight] = {start_pi, end_pi, credits};
            ++count;
            return true;
        }
        void pop_credits(uint64_t credits) noexcept {
            uint64_t rem = credits;
            while (rem > 0u && count > 0u) {
                auto& f = queue[head];
                if (rem >= f.rem_credits) {
                    rem -= f.rem_credits;
                    head = (head + 1u) % kMaxInflight;
                    --count;
                } else {
                    f.rem_credits -= static_cast<uint32_t>(rem);
                    rem = 0u;
                }
            }
        }
    };
    uint32_t ring_capacity_bytes() const;
    uint32_t ring_high_water_bytes() const;

    // Precomputed 24-entry Gaudi2 TPC fence address LUT (eliminates div/mod 6 on hot submission path).
    // Matches: 0x1000007ffc00a2dcull + uint64_t(i / 6) * 0x200000ull + uint64_t(i % 6) * 0x10000ull.
    static constexpr std::array<uint64_t, 24> kTpcFenceAddr = {
        0x1000007ffc00a2dcull, 0x1000007ffc01a2dcull, 0x1000007ffc02a2dcull,
        0x1000007ffc03a2dcull, 0x1000007ffc04a2dcull, 0x1000007ffc05a2dcull,
        0x1000007ffc20a2dcull, 0x1000007ffc21a2dcull, 0x1000007ffc22a2dcull,
        0x1000007ffc23a2dcull, 0x1000007ffc24a2dcull, 0x1000007ffc25a2dcull,
        0x1000007ffc40a2dcull, 0x1000007ffc41a2dcull, 0x1000007ffc42a2dcull,
        0x1000007ffc43a2dcull, 0x1000007ffc44a2dcull, 0x1000007ffc45a2dcull,
        0x1000007ffc60a2dcull, 0x1000007ffc61a2dcull, 0x1000007ffc62a2dcull,
        0x1000007ffc63a2dcull, 0x1000007ffc64a2dcull, 0x1000007ffc65a2dcull,
    };
    static constexpr uint64_t tpc_fence_addr_lut(uint32_t idx) noexcept {
        return kTpcFenceAddr[idx];
    }

    // Pure-CPU conservative command-ring byte upper bound matching DirectPlan::prepare() / calc_plan_cmd_bytes().
    static constexpr uint32_t calc_cmd_bytes_upper_bound(uint32_t max_sob_used,
                                                         uint32_t mme_wait_engines,
                                                         uint32_t tpc_wait_16_stages,
                                                         uint32_t tpc_wait_24_stages,
                                                         uint32_t total_ecbs,
                                                         uint32_t num_stages) noexcept {
        const uint32_t lbws = (max_sob_used + 2u) +
                              mme_wait_engines * 5u +
                              tpc_wait_16_stages * (4u + 16u * 4u) +
                              tpc_wait_24_stages * (6u + 24u * 4u);
        return lbws * 16u + total_ecbs * 64u + num_stages * 16u + 128u;
    }

    // O(1) flat array-indexed patch table (replaces std::unordered_map on the hot patch_addr() path),
    // with automatic sparse overflow map fallback for negative or wide-span tags.
    struct FlatAddrPatch {
        uint32_t off_lo = 0;
        uint32_t off_hi = 0;
    };
    struct FlatPatchTable {
        static constexpr int64_t kMaxDenseSpan = 4096;
        int base_tag = 0;
        std::vector<std::vector<FlatAddrPatch>> dense;
        std::unordered_map<int, std::vector<FlatAddrPatch>> overflow;

        void clear() {
            base_tag = 0;
            dense.clear();
            overflow.clear();
        }
        void init_range(int min_tag, int max_tag) {
            clear();
            if (max_tag >= min_tag &&
                (static_cast<int64_t>(max_tag) - static_cast<int64_t>(min_tag)) < kMaxDenseSpan) {
                base_tag = min_tag;
                dense.resize(static_cast<size_t>(max_tag - min_tag) + 1u);
            }
        }
        std::vector<FlatAddrPatch>& bucket(int tag) {
            if (!dense.empty() && tag >= base_tag) {
                const size_t idx = static_cast<size_t>(static_cast<int64_t>(tag) - static_cast<int64_t>(base_tag));
                if (idx < dense.size()) return dense[idx];
            }
            return overflow[tag];
        }
        const std::vector<FlatAddrPatch>* find(int tag) const noexcept {
            if (!dense.empty() && tag >= base_tag) {
                const size_t idx = static_cast<size_t>(static_cast<int64_t>(tag) - static_cast<int64_t>(base_tag));
                if (idx < dense.size()) {
                    const auto& v = dense[idx];
                    return v.empty() ? nullptr : &v;
                }
            }
            if (overflow.empty()) return nullptr;
            auto it = overflow.find(tag);
            return (it == overflow.end() || it->second.empty()) ? nullptr : &it->second;
        }
    };

    // Phase L Batch 5C: Opt-in device-side HCL external-CQ -> compute ARC wait (SM3 long_sob monitor -> fence[63]).
    // Probes `cq_name` (or auto-discovers active `network_completion_queue_external_*`) and pre-configures
    // 4-aligned monitors in private `mme_attention_ext_monitors` (falling back to `wait_on_device_monitors`)
    // with Gaudi2 H6-3342 2-payload workaround (`sos_pool_long_monitor_wa`).
    bool init_hcl_dev_wait(const char* cq_name = nullptr);
    bool hcl_dev_wait_enabled() const;
    const char* hcl_dev_wait_cq_name() const;
    uint64_t hcl_ext_cq_expected_ctr() const;
    uint64_t hcl_ext_cq_current_ctr() const;

    // Execute `pre_plans`, arm SM3 long_sob monitor waiting for HCL external-CQ >= hcl_target_ctr -> FENCE_WAIT(63),
    // then immediately execute `post_plans` in ONE hardware-pipelined SCAL submission! Returns elapsed us.
    double run_chain_with_hcl_wait(std::span<DirectPlan* const> pre_plans,
                                   uint64_t hcl_target_ctr,
                                   std::span<DirectPlan* const> post_plans);

    // Async variant of run_chain_with_hcl_wait: returns fence credit handle to wait via wait_async() or
    // chain into run_chain(next, cr) when `chain_next == true`.
    uint64_t submit_chain_with_hcl_wait_async(std::span<DirectPlan* const> pre_plans,
                                              uint64_t hcl_target_ctr,
                                              std::span<DirectPlan* const> post_plans,
                                              bool chain_next = false);

    // Wait for an asynchronously submitted DirectPlan (credit count returned by DirectPlan::submit_async()).
    void wait_async(uint64_t credits);

    // Phase I: Map/unmap a page-aligned host memory region directly into Gaudi2's MMU (coherent PCIe TPC LD/ST!).
    uint64_t map_host_pcie(void* host_ptr, uint64_t bytes) const;
    void unmap_host_pcie(uint64_t dev_va) const noexcept;

    // Pre-interleave an F32 weight scale vector [N] (N multiple of 64):
    //   - Every full 128-element chunk holds [even 64, odd 64], matching v_convert_bf16_to_f32_all_b lane order.
    //   - Any trailing 64-element half-chunk (e.g. TP4 shared_w13 I=576 = 4*128 + 64) stays linear for SW_LINEAR tail.
    static std::vector<float> interleave_f32_scales(std::span<const float> src);

    struct Impl;
    Impl& impl() { return *impl_; }
    const Impl& impl() const { return *impl_; }

private:
    std::unique_ptr<Impl> impl_;
};

// A prepared sequence of MME and 24-TPC stages synchronized entirely in hardware via SM2 SOBs + monitors.
class DirectPlan {
public:
    explicit DirectPlan(DirectRuntime& rt, uint32_t init_mon = 0);
    ~DirectPlan();
    DirectPlan(const DirectPlan&) = delete;
    DirectPlan& operator=(const DirectPlan&) = delete;

    // Append an MME stage. If wait_sob >= 0, active engines wait on fence3 until sob_base + wait_sob >= wait_target.
    // All signaling descriptors increment sob_base + sig_sob (or chain/host SOB if sig_sob < 0).
    // Optional patch_tags {a, b, c0, c1}: tag >= 0 records dynamic 64-bit address patch locations.
    void add_mme(const MmeTemplate& tmpl,
                 uint64_t a,
                 uint64_t b,
                 uint64_t c0,
                 uint64_t c1 = 0,
                 int wait_sob = -1,
                 uint32_t wait_target = 0,
                 int sig_sob = -1,
                 std::array<int, 4> patch_tags = {-1, -1, -1, -1});

    // Run two independent single-engine GEMMs in parallel (engine 0 uses (a0,b0,c0), engine 1 uses (a1,b1,c1)),
    // replicating tmpl's engine-0 descriptor(s) onto both MME engines. Signals sig_sob twice per engine-0 signal.
    void add_mme_pair(const MmeTemplate& tmpl,
                      uint64_t a0,
                      uint64_t b0,
                      uint64_t c0,
                      uint64_t a1,
                      uint64_t b1,
                      uint64_t c1,
                      int wait_sob = -1,
                      uint32_t wait_target = 0,
                      int sig_sob = -1,
                      std::array<int, 4> patch0 = {-1, -1, -1, -1},
                      std::array<int, 4> patch1 = {-1, -1, -1, -1});

    // Append a 24-TPC stage splitting `grid_sizes[split_dim]` (starting at `split_base`) across `tpcs` engines.
    // `small_vlm`: -1 = auto-detect from ELF `.tpc_metadata[4]` (1 for HW-LUT kernels like direct_fp4_rgemv /
    // direct_engram_decode, 0 for LUT-free kernels), 0 = force Large-VLM (80 KiB), 1 = force Small-VLM (16 KiB + LUT).
    void add_tpc_grid(uint64_t isa,
                      std::span<const DirectTpcTensor> tensors,
                      std::span<const uint32_t> srfs,
                      std::array<uint32_t, 5> grid_sizes,
                      uint32_t split_dim,
                      uint32_t tpcs = 24,
                      int wait_sob = -1,
                      uint32_t wait_target = 0,
                      int sig_sob = -1,
                      uint32_t tpc_cmd = 0xf,
                      std::span<const int> tensor_patch_tags = {},
                      uint32_t split_base = 0,
                      std::span<const int> srf_patch_tags = {},
                      int small_vlm = -1);

    // Convenience wrapper splitting `rows` across `tpcs` engines along tid_dim_1 (tid_dim_0 = 1).
    void add_tpc(uint64_t isa,
                 std::span<const DirectTpcTensor> tensors,
                 std::span<const uint32_t> srfs,
                 uint32_t rows,
                 uint32_t tpcs = 24,
                 int wait_sob = -1,
                 uint32_t wait_target = 0,
                 int sig_sob = -1,
                 uint32_t tpc_cmd = 0xf,
                 std::span<const int> tensor_patch_tags = {},
                 std::span<const int> srf_patch_tags = {},
                 int small_vlm = -1);

    // Place this plan's static ECBs in device-mapped host RAM (`host_shared` / PCIe-mapped) so
    // patch_addr()/patch_srf() write directly in-place with ZERO PDMA upload & ZERO stream sync!
    // Must be called before prepare(). Automatically falls back to HBM if host-mapping is unavailable.
    void set_host_code(bool en);
    bool is_host_code() const;

    // Validate every QMAN packet, upload ECBs to hbm_shared (with optional readback check), and pre-configure monitors.
    void prepare();

    // Migrate ECB shadow into contiguous synHostMalloc pinned DMA memory for zero-copy async patching (0 memcpy!).
    void pin_shadow();

    // Retarget all MME/TPC descriptor base addresses tagged with `tag` directly inside ECB shadows.
    void patch_addr(int tag, uint64_t addr);
    void patch_hbm_addr(int tag, uint64_t addr) { patch_addr(tag, addr); }

    // Retarget all 32-bit TPC SRF values tagged with `tag` directly inside ECB shadows.
    void patch_srf(int tag, uint32_t val);

    // Execute the full prepared plan in ONE SCAL submission and wait for completion. Returns elapsed us.
    double run();

    // Submit the prepared plan asynchronously on the SCAL stream (non-blocking; pair with rt.wait_async(credits)).
    uint64_t submit_async(bool chain_next = false);

    uint32_t host_credits() const;
    size_t stage_count() const;
    uint32_t max_cmd_bytes() const;

    struct Impl;
    Impl& impl() { return *impl_; }
    const Impl& impl() const { return *impl_; }

private:
    std::unique_ptr<Impl> impl_;
};

}  // namespace ep4_direct
