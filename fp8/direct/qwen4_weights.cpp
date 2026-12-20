// SPDX-License-Identifier: Apache-2.0
// Implementation of Qwen4-35B-A3B-FP8 Selective Weight Loader, Typed HBM Views,
// On-Demand MME Descriptor Cache, and Compiled TPC Kernel Bank (+ L1I Flush).

#include "qwen4_weights.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <errno.h>
#include <exception>
#include <fcntl.h>
#include <filesystem>
#include <mutex>
#include <stdexcept>
#include <string_view>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_set>

namespace qwen4_direct {

namespace {

using ep4_direct::DType;
using ep4_direct::DirectPlan;
using ep4_direct::DirectRuntime;
using ep4_direct::DirectTpcTensor;
using ep4_direct::DeviceMem;
using ep4_direct::Ep4wLoader;
using ep4_direct::Ep4wTensorEntry;
using ep4_direct::HostMem;
using ep4_direct::MmeTemplate;
using ep4_direct::TensorView;

inline uint64_t align_up_u64(uint64_t x, uint64_t a) noexcept {
    return (x + (a - 1u)) & ~(a - 1u);
}

inline void syn_check_local(synStatus st, const char* what) {
    if (st != synSuccess) {
        throw std::runtime_error(std::string(what) + " failed: synStatus=" + std::to_string(static_cast<int>(st)));
    }
}

void pread_full(int fd, uint8_t* dst, uint64_t nbytes, uint64_t file_off) {
    uint64_t done = 0;
    while (done < nbytes) {
        const ssize_t r = ::pread(fd,
                                  dst + done,
                                  static_cast<size_t>(std::min<uint64_t>(nbytes - done, uint64_t(1ull << 30))),
                                  static_cast<off_t>(file_off + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error("qwen4_weights: pread failed (errno=" + std::to_string(errno) + ")");
        }
        if (r == 0) {
            throw std::runtime_error("qwen4_weights: unexpected EOF during pread");
        }
        done += static_cast<uint64_t>(r);
    }
}

// 4-thread parallel page-aligned pread pool (matches Ep4wLoader's high-throughput SSD reader).
class PreadPool {
public:
    explicit PreadPool(int n_threads = 4) : n_threads_(std::max(1, n_threads)) {
        workers_.reserve(static_cast<size_t>(n_threads_));
        for (int i = 0; i < n_threads_; ++i) {
            workers_.emplace_back([this, i]() { worker_loop(i); });
        }
    }

    ~PreadPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++gen_;
        }
        cv_start_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
    }

    void read_parallel(int fd, void* dst, uint64_t len, uint64_t file_off) {
        if (len == 0) return;
        if (n_threads_ <= 1 || len < (4ull << 20)) {
            pread_full(fd, static_cast<uint8_t*>(dst), len, file_off);
            return;
        }
        std::unique_lock<std::mutex> lk(mu_);
        cur_fd_ = fd;
        cur_dst_ = static_cast<uint8_t*>(dst);
        cur_len_ = len;
        cur_off_ = file_off;
        err_ = nullptr;
        remaining_ = n_threads_;
        ++gen_;
        lk.unlock();
        cv_start_.notify_all();

        lk.lock();
        cv_done_.wait(lk, [this]() { return remaining_ == 0; });
        std::exception_ptr e = err_;
        lk.unlock();
        if (e) std::rethrow_exception(e);
    }

private:
    void worker_loop(int tid) {
        uint64_t seen_gen = 0;
        for (;;) {
            int fd = -1;
            uint8_t* dst = nullptr;
            uint64_t len = 0;
            uint64_t off = 0;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_start_.wait(lk, [this, seen_gen]() { return gen_ != seen_gen; });
                seen_gen = gen_;
                if (stop_) return;
                fd = cur_fd_;
                dst = cur_dst_;
                len = cur_len_;
                off = cur_off_;
            }

            const uint64_t pages = (len + 4095ull) / 4096ull;
            const uint64_t p0 = (pages * static_cast<uint64_t>(tid)) / static_cast<uint64_t>(n_threads_);
            const uint64_t p1 = (pages * static_cast<uint64_t>(tid + 1)) / static_cast<uint64_t>(n_threads_);
            const uint64_t b0 = std::min<uint64_t>(len, p0 * 4096ull);
            const uint64_t b1 = std::min<uint64_t>(len, p1 * 4096ull);

            std::exception_ptr local_err;
            if (b1 > b0) {
                try {
                    pread_full(fd, dst + b0, b1 - b0, off + b0);
                } catch (...) {
                    local_err = std::current_exception();
                }
            }

            {
                std::lock_guard<std::mutex> lk(mu_);
                if (local_err && !err_) err_ = local_err;
                if (--remaining_ == 0) cv_done_.notify_one();
            }
        }
    }

    int n_threads_ = 4;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    uint64_t gen_ = 0;
    int remaining_ = 0;
    bool stop_ = false;
    int cur_fd_ = -1;
    uint8_t* cur_dst_ = nullptr;
    uint64_t cur_len_ = 0;
    uint64_t cur_off_ = 0;
    std::exception_ptr err_;
};

bool ends_with(std::string_view s, std::string_view suf) noexcept {
    return s.size() >= suf.size() && s.substr(s.size() - suf.size()) == suf;
}

bool starts_with(std::string_view s, std::string_view pre) noexcept {
    return s.size() >= pre.size() && s.substr(0, pre.size()) == pre;
}

// Parse backbone layer prefix "L<id>." -> true & sets layer_id.
bool parse_layer_prefix(std::string_view name, uint32_t& layer_id) noexcept {
    if (name.size() < 3 || name[0] != 'L') return false;
    size_t i = 1;
    uint32_t val = 0;
    while (i < name.size() && name[i] >= '0' && name[i] <= '9') {
        val = val * 10u + static_cast<uint32_t>(name[i] - '0');
        ++i;
    }
    if (i == 1 || i >= name.size() || name[i] != '.') return false;
    layer_id = val;
    return true;
}

// Identify dual-dtype dense projections (excluding lm_head and always-FP8 routed moe.w13 / moe.w2).
// Returns true if `name` is one of {proj.bf16, proj.w, proj.s, proj.s_int} for a dual-dtype dense projection.
bool classify_dual_dense(std::string_view name,
                         std::string& proj_base,
                         bool& is_bf16_tensor,
                         bool& is_fp8_tensor,
                         bool& is_core_fp8_proj) {
    is_bf16_tensor = false;
    is_fp8_tensor = false;
    is_core_fp8_proj = false;

    std::string_view base;
    if (ends_with(name, ".bf16")) {
        base = name.substr(0, name.size() - 5);
        is_bf16_tensor = true;
    } else if (ends_with(name, ".w")) {
        base = name.substr(0, name.size() - 2);
        is_fp8_tensor = true;
    } else if (ends_with(name, ".s")) {
        base = name.substr(0, name.size() - 2);
        is_fp8_tensor = true;
    } else if (ends_with(name, ".s_int")) {
        base = name.substr(0, name.size() - 6);
        is_fp8_tensor = true;
    } else {
        return false;
    }

    // Routed MoE experts are always FP8 (never dual-dtype dense).
    if (ends_with(base, ".moe.w13") || ends_with(base, ".moe.w2")) {
        return false;
    }

    // Core bandwidth-heavy projections chosen for FP8 under `dense_fp8_core`.
    static constexpr std::array<std::string_view, 3> kCoreProjs = {
        ".gdn.qkvz",
        ".qsa.qkv",
        ".moe.sh_w13",
    };
    for (auto suf : kCoreProjs) {
        if (ends_with(base, suf)) {
            proj_base = std::string(base);
            is_core_fp8_proj = true;
            return true;
        }
    }

    // Remaining dual-dtype dense projections.
    static constexpr std::array<std::string_view, 11> kOtherDualProjs = {
        "final_hc.down",
        "final_hc.up",
        ".attn_hc.down",
        ".attn_hc.up",
        ".mlp_hc.down",
        ".mlp_hc.up",
        ".ple.key_proj",
        ".ple.value_proj",
        ".gdn.out",
        ".qsa.o",
        ".moe.sh_w2",
    };
    for (auto suf : kOtherDualProjs) {
        if (base == suf || ends_with(base, suf)) {
            proj_base = std::string(base);
            is_core_fp8_proj = false;
            return true;
        }
    }
    return false;
}

bool should_load_tensor(const Ep4wLoader& loader,
                        const Ep4wTensorEntry& e,
                        const Qwen4WeightMode& mode,
                        const std::unordered_set<uint32_t>& layer_allow) {
    const std::string_view name = e.name;

    // 1. MTP scope filter
    if (starts_with(name, "mtp.")) {
        if (!mode.load_mtp) return false;
    }

    // 2. Backbone layer filter
    uint32_t lid = 0;
    if (parse_layer_prefix(name, lid)) {
        if (!layer_allow.empty() && layer_allow.find(lid) == layer_allow.end()) {
            return false;
        }
    }

    // 3. lm_head selective loading
    if (name == "lm_head.bf16") {
        if (mode.load_both_dense || mode.load_lm_head_bf16) return true;
        // Fallback if pack only contains bf16 lm_head
        return !loader.has("lm_head.w");
    }
    if (name == "lm_head.w" || name == "lm_head.s" || name == "lm_head.s_int") {
        if (mode.load_both_dense || mode.load_lm_head_fp8) return true;
        // Fallback if pack only contains fp8 lm_head
        return !loader.has("lm_head.bf16");
    }

    // 4. Dual-dtype dense projections
    std::string proj_base;
    bool is_bf16 = false;
    bool is_fp8 = false;
    bool is_core = false;
    if (classify_dual_dense(name, proj_base, is_bf16, is_fp8, is_core)) {
        bool want_bf16 = false;
        bool want_fp8 = false;
        if (mode.load_both_dense) {
            want_bf16 = true;
            want_fp8 = true;
        } else if (mode.dense_bf16_all) {
            want_bf16 = true;
            want_fp8 = false;
        } else if (mode.dense_fp8_all) {
            want_bf16 = false;
            want_fp8 = true;
        } else {
            // dense_fp8_core (default)
            want_bf16 = !is_core;
            want_fp8 = is_core;
            if (mode.load_fast_decode_fp8) {
                // Keep BF16 for prefill & sh_w13 fast decode, while also loading FP8 for Phase 6C decode ops:
                if (ends_with(proj_base, ".moe.sh_w13") ||
                    ends_with(proj_base, ".gdn.out") ||
                    ends_with(proj_base, ".qsa.o") ||
                    ends_with(proj_base, ".attn_hc.down") ||
                    ends_with(proj_base, ".mlp_hc.down")) {
                    want_bf16 = true;
                    want_fp8  = true;
                }
            }
        }

        // Graceful fallback if the .ep4w file was packed in single-dtype mode
        const bool has_bf16 = loader.has(proj_base + ".bf16");
        const bool has_fp8 = loader.has(proj_base + ".w");
        if (want_bf16 && !has_bf16 && has_fp8) want_fp8 = true;
        if (want_fp8 && !has_fp8 && has_bf16) want_bf16 = true;

        if (is_bf16) return want_bf16;
        if (is_fp8) return want_fp8;
    }

    // 5. All other tensors (embed_tokens, norms, conv1d, ab, neg_exp_A, dt_bias, router,
    //    idx_qk, sh_gate, routed moe.w13/w2, inj, ple metadata, mtp.fc_emb/fc_hid): always load.
    return true;
}

TensorView lookup_view(const std::unordered_map<std::string, TensorView>& by_name, const std::string& key) {
    auto it = by_name.find(key);
    return it == by_name.end() ? TensorView{} : it->second;
}

Qwen4ProjView bind_proj(const std::unordered_map<std::string, TensorView>& by_name, const std::string& base) {
    Qwen4ProjView p;
    p.bf16  = lookup_view(by_name, base + ".bf16");
    p.w     = lookup_view(by_name, base + ".w");
    p.s     = lookup_view(by_name, base + ".s");
    p.s_int = lookup_view(by_name, base + ".s_int");
    return p;
}

Qwen4HcWeights bind_hc(const std::unordered_map<std::string, TensorView>& by_name,
                       const std::string& base,
                       bool with_inj) {
    Qwen4HcWeights hc;
    hc.norm = lookup_view(by_name, base + ".norm");
    hc.down = bind_proj(by_name, base + ".down");
    hc.up   = bind_proj(by_name, base + ".up");
    if (with_inj) {
        hc.inj = lookup_view(by_name, base + ".inj.bf16");
    }
    return hc;
}

Qwen4MoeWeights bind_moe(const std::unordered_map<std::string, TensorView>& by_name, const std::string& base) {
    Qwen4MoeWeights m;
    m.router    = lookup_view(by_name, base + ".router.bf16");
    m.sh_w13    = bind_proj(by_name, base + ".sh_w13");
    m.sh_w2     = bind_proj(by_name, base + ".sh_w2");
    m.sh_gate   = lookup_view(by_name, base + ".sh_gate");
    m.w13_w     = lookup_view(by_name, base + ".w13.w");
    m.w13_s     = lookup_view(by_name, base + ".w13.s");
    m.w13_s_int = lookup_view(by_name, base + ".w13.s_int");
    m.w2_w      = lookup_view(by_name, base + ".w2.w");
    m.w2_s      = lookup_view(by_name, base + ".w2.s");
    m.w2_s_int  = lookup_view(by_name, base + ".w2.s_int");
    return m;
}

Qwen4QsaWeights bind_qsa(const std::unordered_map<std::string, TensorView>& by_name, const std::string& base) {
    Qwen4QsaWeights q;
    q.qkv        = bind_proj(by_name, base + ".qkv");
    q.o          = bind_proj(by_name, base + ".o");
    q.q_norm     = lookup_view(by_name, base + ".q_norm");
    q.k_norm     = lookup_view(by_name, base + ".k_norm");
    q.idx_qk     = lookup_view(by_name, base + ".idx_qk.bf16");
    q.idx_q_norm = lookup_view(by_name, base + ".idx_q_norm");
    q.idx_k_norm = lookup_view(by_name, base + ".idx_k_norm");
    return q;
}

Qwen4GdnWeights bind_gdn(const std::unordered_map<std::string, TensorView>& by_name, const std::string& base) {
    Qwen4GdnWeights g;
    g.qkvz      = bind_proj(by_name, base + ".qkvz");
    g.ab        = lookup_view(by_name, base + ".ab.bf16");
    g.conv1d    = lookup_view(by_name, base + ".conv1d.bf16");
    g.neg_exp_A = lookup_view(by_name, base + ".neg_exp_A");
    g.dt_bias   = lookup_view(by_name, base + ".dt_bias");
    g.norm      = lookup_view(by_name, base + ".norm");
    g.out       = bind_proj(by_name, base + ".out");
    return g;
}

Qwen4PleWeights bind_ple(const Ep4wLoader& loader,
                         const std::unordered_map<std::string, TensorView>& by_name,
                         const std::string& base) {
    Qwen4PleWeights p;
    p.key_proj          = bind_proj(by_name, base + ".key_proj");
    p.value_proj        = bind_proj(by_name, base + ".value_proj");
    p.norm_key          = lookup_view(by_name, base + ".norm_key");
    p.norm_query        = lookup_view(by_name, base + ".norm_query");
    p.norm_conv         = lookup_view(by_name, base + ".norm_conv");
    p.conv1d            = lookup_view(by_name, base + ".conv1d.bf16");
    p.layer_multipliers = lookup_view(by_name, base + ".layer_multipliers");
    p.ngram_vocab_sizes = lookup_view(by_name, base + ".ngram_vocab_sizes");
    p.ngram_offsets     = lookup_view(by_name, base + ".ngram_offsets");
    p.ngram_scale       = lookup_view(by_name, base + ".ngram_scale");

    auto copy_i64 = [&](const std::string& key, std::vector<int64_t>& dst) {
        if (const auto* e = loader.find_entry(key); e && e->nbytes >= sizeof(int64_t)) {
            const size_t n = static_cast<size_t>(e->nbytes / sizeof(int64_t));
            dst.resize(n);
            std::memcpy(dst.data(), loader.host_ptr(key), n * sizeof(int64_t));
        }
    };
    copy_i64(base + ".layer_multipliers", p.h_layer_multipliers);
    copy_i64(base + ".ngram_vocab_sizes", p.h_ngram_vocab_sizes);
    copy_i64(base + ".ngram_offsets", p.h_ngram_offsets);
    if (const auto* e = loader.find_entry(base + ".ngram_scale"); e && e->nbytes >= sizeof(float)) {
        std::memcpy(&p.h_ngram_scale, loader.host_ptr(base + ".ngram_scale"), sizeof(float));
    }
    return p;
}

Qwen4LayerWeights bind_layer(const Ep4wLoader& loader,
                             const std::unordered_map<std::string, TensorView>& by_name,
                             uint32_t layer_id,
                             const std::string& prefix) {
    Qwen4LayerWeights lw;
    lw.layer_id = layer_id;
    lw.attn_hc  = bind_hc(by_name, prefix + ".attn_hc", true);
    lw.mlp_hc   = bind_hc(by_name, prefix + ".mlp_hc", true);
    lw.moe      = bind_moe(by_name, prefix + ".moe");

    const bool has_qsa = by_name.find(prefix + ".qsa.q_norm") != by_name.end();
    const bool has_gdn = by_name.find(prefix + ".gdn.norm") != by_name.end();
    lw.is_qsa = has_qsa || (!has_gdn && (layer_id % 4u == 3u));
    if (lw.is_qsa) {
        lw.qsa = bind_qsa(by_name, prefix + ".qsa");
    } else {
        lw.gdn = bind_gdn(by_name, prefix + ".gdn");
    }

    if (by_name.find(prefix + ".ple.conv1d.bf16") != by_name.end()) {
        lw.has_ple = true;
        lw.ple = bind_ple(loader, by_name, prefix + ".ple");
    }

    lw.loaded = lw.attn_hc.valid() || lw.mlp_hc.valid() || lw.moe.valid() ||
                lw.qsa.valid() || lw.gdn.valid();
    return lw;
}

}  // namespace

// =============================================================================
// HBM Weight Loader
// =============================================================================

Qwen4HbmResident load_qwen4_weights_to_hbm(synDeviceId dev_id,
                                           const Ep4wLoader& loader,
                                           const Qwen4WeightMode& mode) {
    const auto t0 = std::chrono::steady_clock::now();

    std::unordered_set<uint32_t> layer_allow(mode.layer_filter.begin(), mode.layer_filter.end());

    const auto& all_tensors = loader.manifest().tensors;
    std::vector<const Ep4wTensorEntry*> selected;
    selected.reserve(all_tensors.size());
    size_t skipped = 0;

    for (const auto& e : all_tensors) {
        if (should_load_tensor(loader, e, mode, layer_allow)) {
            selected.push_back(&e);
        } else {
            ++skipped;
        }
    }
    if (selected.empty()) {
        throw std::runtime_error("qwen4_weights: no tensors selected from '" + loader.path() + "'");
    }

    // Preserve ascending file offset order to maximize contiguous run coalescing & SSD sequentiality.
    std::sort(selected.begin(), selected.end(),
              [](const Ep4wTensorEntry* a, const Ep4wTensorEntry* b) { return a->offset < b->offset; });

    constexpr uint64_t kAlign = ep4_direct::kEp4wAlign;  // 4096 B
    std::vector<uint64_t> dst_offs(selected.size(), 0);
    uint64_t packed_total = 0;
    for (size_t i = 0; i < selected.size(); ++i) {
        dst_offs[i] = packed_total;
        packed_total = align_up_u64(packed_total + selected[i]->nbytes, kAlign);
    }

    // Coalesce adjacent entries that are contiguous both on disk and in the packed HBM arena.
    struct CopyRun {
        uint64_t file_rel_off = 0;  // relative to header.data_offset
        uint64_t dst_off = 0;       // relative to hbm_arena.addr()
        uint64_t len = 0;
    };
    const uint64_t file_data_off = loader.header().data_offset;
    const uint64_t file_data_nbytes = loader.header().data_nbytes;

    std::vector<CopyRun> runs;
    runs.reserve(selected.size());
    size_t idx = 0;
    while (idx < selected.size()) {
        const uint64_t run_file_start = selected[idx]->offset;
        const uint64_t run_dst_start = dst_offs[idx];
        size_t end = idx;
        while (end + 1 < selected.size()) {
            const uint64_t cur_file_end = align_up_u64(selected[end]->offset + selected[end]->nbytes, kAlign);
            const uint64_t cur_dst_end  = dst_offs[end + 1];
            const uint64_t next_file_start = selected[end + 1]->offset;
            if (cur_file_end == next_file_start &&
                (next_file_start - run_file_start) == (cur_dst_end - run_dst_start)) {
                ++end;
            } else {
                break;
            }
        }
        const uint64_t raw_len = (selected[end]->offset + selected[end]->nbytes) - run_file_start;
        const uint64_t aligned_len = std::min<uint64_t>(align_up_u64(raw_len, kAlign),
                                                        file_data_nbytes - run_file_start);
        runs.push_back(CopyRun{run_file_start, run_dst_start, aligned_len});
        idx = end + 1;
    }

    // Allocate single contiguous 4096-aligned HBM arena.
    Qwen4HbmResident res;
    res.hbm_arena = DeviceMem(dev_id, static_cast<size_t>(packed_total));
    const uint64_t dst_base = res.hbm_arena.addr();

    // Open read-only fd for zero-page-fault parallel pread overlapped with async H2D DMA.
    int fd = ::open(loader.path().c_str(), O_RDONLY);
    if (fd < 0) {
        throw std::runtime_error("qwen4_weights: failed to open '" + loader.path() + "' for pread");
    }
    (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);

    const uint64_t stage_sz = std::min<uint64_t>(
        std::max<uint64_t>(4ull << 20, uint64_t(mode.staging_chunk_mib) << 20),
        std::max<uint64_t>(kAlign, packed_total));

    HostMem stage[2] = {HostMem(dev_id, static_cast<size_t>(stage_sz)),
                        HostMem(dev_id, static_cast<size_t>(stage_sz))};
    PreadPool pread_pool(4);

    synStreamHandle h2d_stream = nullptr;
    synEventHandle ev[2] = {nullptr, nullptr};
    bool ev_pending[2] = {false, false};

    try {
        syn_check_local(synStreamCreateGeneric(&h2d_stream, dev_id, 0), "qwen4_weights: synStreamCreateGeneric");
        syn_check_local(synEventCreate(&ev[0], dev_id, 0), "qwen4_weights: synEventCreate[0]");
        syn_check_local(synEventCreate(&ev[1], dev_id, 0), "qwen4_weights: synEventCreate[1]");

        int buf = 0;
        for (const auto& run : runs) {
            for (uint64_t pos = 0; pos < run.len; pos += stage_sz) {
                const uint64_t chunk = std::min<uint64_t>(stage_sz, run.len - pos);
                if (ev_pending[buf]) {
                    syn_check_local(synEventSynchronize(ev[buf]), "qwen4_weights: synEventSynchronize");
                    ev_pending[buf] = false;
                }
                pread_pool.read_parallel(fd, stage[buf].data(), chunk, file_data_off + run.file_rel_off + pos);
                syn_check_local(synMemCopyAsync(h2d_stream,
                                                reinterpret_cast<uint64_t>(stage[buf].data()),
                                                chunk,
                                                dst_base + run.dst_off + pos,
                                                HOST_TO_DRAM),
                                "qwen4_weights: synMemCopyAsync");
                syn_check_local(synEventRecord(ev[buf], h2d_stream), "qwen4_weights: synEventRecord");
                ev_pending[buf] = true;
                buf ^= 1;
            }
        }
        syn_check_local(synStreamSynchronize(h2d_stream), "qwen4_weights: synStreamSynchronize");
    } catch (...) {
        if (ev[0]) (void)synEventDestroy(ev[0]);
        if (ev[1]) (void)synEventDestroy(ev[1]);
        if (h2d_stream) (void)synStreamDestroy(h2d_stream);
        ::close(fd);
        throw;
    }

    (void)synEventDestroy(ev[0]);
    (void)synEventDestroy(ev[1]);
    (void)synStreamDestroy(h2d_stream);
    ::close(fd);

    // Populate generic name->TensorView lookup map.
    auto& w = res.weights;
    w.by_name.reserve(selected.size() * 2);
    uint32_t max_layer_id = NUM_LAYERS > 0 ? (NUM_LAYERS - 1u) : 0u;
    std::unordered_set<uint32_t> seen_layers;
    bool seen_mtp = false;

    for (size_t i = 0; i < selected.size(); ++i) {
        const auto& e = *selected[i];
        TensorView tv;
        tv.addr   = dst_base + dst_offs[i];
        tv.nbytes = e.nbytes;
        tv.dtype  = e.dtype;
        tv.shape  = e.shape;
        w.by_name.emplace(e.name, std::move(tv));

        uint32_t lid = 0;
        if (parse_layer_prefix(e.name, lid)) {
            seen_layers.insert(lid);
            if (lid > max_layer_id) max_layer_id = lid;
        } else if (starts_with(e.name, "mtp.")) {
            seen_mtp = true;
        }
    }

    // Bind top-level views.
    w.embed_tokens = lookup_view(w.by_name, "embed_tokens.bf16");
    w.lm_head      = bind_proj(w.by_name, "lm_head");
    w.final_hc     = bind_hc(w.by_name, "final_hc", false);

    // Bind backbone layers (always sized to >= 40 so layers[i] indexing is direct).
    w.layers.resize(static_cast<size_t>(max_layer_id) + 1u);
    for (uint32_t i = 0; i < w.layers.size(); ++i) {
        w.layers[i].layer_id = i;
        w.layers[i].is_qsa = (i % 4u == 3u);
    }
    size_t loaded_layer_count = 0;
    for (uint32_t lid : seen_layers) {
        w.layers[lid] = bind_layer(loader, w.by_name, lid, "L" + std::to_string(lid));
        if (w.layers[lid].loaded) ++loaded_layer_count;
    }

    // Bind MTP header + mtp.L0.
    if (seen_mtp) {
        w.mtp.pre_fc_norm_emb = lookup_view(w.by_name, "mtp.pre_fc_norm_emb");
        w.mtp.pre_fc_norm_hid = lookup_view(w.by_name, "mtp.pre_fc_norm_hid");
        w.mtp.fc_emb          = lookup_view(w.by_name, "mtp.fc_emb.bf16");
        w.mtp.fc_hid          = lookup_view(w.by_name, "mtp.fc_hid.bf16");
        w.mtp.final_hc        = bind_hc(w.by_name, "mtp.final_hc", false);
        w.mtp.layer           = bind_layer(loader, w.by_name, 0u, "mtp.L0");
        w.mtp.layer.is_qsa    = true;
        w.mtp.loaded          = w.mtp.layer.loaded || w.mtp.fc_emb.valid();
    }

    const double elapsed_s = std::max(1e-6, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    res.stats.path            = loader.path();
    res.stats.total_bytes     = packed_total;
    res.stats.pack_data_bytes = file_data_nbytes;
    res.stats.total_gib       = double(packed_total) / double(1ull << 30);
    res.stats.elapsed_s       = elapsed_s;
    res.stats.effective_gbps  = (double(packed_total) / 1e9) / elapsed_s;
    res.stats.tensors_loaded  = selected.size();
    res.stats.tensors_skipped = skipped;
    res.stats.layers_loaded   = loaded_layer_count;
    res.stats.mtp_loaded      = w.mtp.loaded;

    if (mode.verbose) {
        const char* mode_tag = mode.load_both_dense ? "both_dense"
                             : mode.dense_bf16_all  ? "dense_bf16_all"
                             : mode.dense_fp8_all   ? "dense_fp8_all"
                                                    : "dense_fp8_core";
        std::printf("[qwen4_weights] mode=%s loaded %.3f / %.3f GiB (%zu tensors, %zu skipped, %zu runs, "
                    "%zu layers, mtp=%d) in %.3f s (%.2f GB/s)\n",
                    mode_tag,
                    res.stats.total_gib,
                    double(file_data_nbytes) / double(1ull << 30),
                    res.stats.tensors_loaded,
                    res.stats.tensors_skipped,
                    runs.size(),
                    res.stats.layers_loaded,
                    res.stats.mtp_loaded ? 1 : 0,
                    res.stats.elapsed_s,
                    res.stats.effective_gbps);
        std::fflush(stdout);
    }

    return res;
}

Qwen4HbmResident load_qwen4_weights_to_hbm(synDeviceId dev_id,
                                           const std::string& ep4w_path,
                                           const Qwen4WeightMode& mode) {
    Ep4wLoader loader(ep4w_path, /*sequential_hint=*/true);
    return load_qwen4_weights_to_hbm(dev_id, loader, mode);
}

// =============================================================================
// On-Demand MME Descriptor Cache
// =============================================================================

const MmeTemplate& MmeCache::get(const std::string& name) {
    if (auto it = cache_.find(name); it != cache_.end()) {
        return it->second;
    }
    const std::string dir = desc_dir_ + "/" + name;
    if (!std::filesystem::is_directory(dir)) {
        throw std::runtime_error("MmeCache: descriptor directory not found: " + dir);
    }
    auto tmpl = MmeTemplate::load_dir(dir);
    auto [it, ok] = cache_.emplace(name, std::move(tmpl));
    return it->second;
}

bool MmeCache::has(const std::string& name) const {
    if (cache_.find(name) != cache_.end()) return true;
    return std::filesystem::is_directory(desc_dir_ + "/" + name);
}

// =============================================================================
// Compiled Qwen4 TPC Kernel Bank + Hardware L1I Flush
// =============================================================================

uint64_t Qwen4KernelBank::get(const std::string& stem) const {
    auto it = by_name.find(stem);
    return it == by_name.end() ? 0ull : it->second;
}

uint64_t Qwen4KernelBank::require(const std::string& stem) const {
    const uint64_t isa = get(stem);
    if (isa == 0ull) {
        throw std::runtime_error("Qwen4KernelBank: required kernel not loaded: " + stem);
    }
    return isa;
}

void Qwen4KernelBank::flush_icache(DirectRuntime& rt) const {
    if (icache_flush == 0ull) return;
    if (!rt.has_icache_flush_isa()) {
        rt.set_icache_flush_isa(icache_flush);
    }
    // Always execute a full 24-TPC hardware L1I flush when explicitly requested.
    DirectPlan pl(rt, 0);
    DirectTpcTensor dummy{};
    dummy.addr = icache_flush;
    dummy.dtype = DType::I32;
    dummy.dims = 2;
    dummy.sizes[0] = 64u;
    dummy.sizes[1] = 1u;
    const std::array<DirectTpcTensor, 1> ts = {dummy};
    pl.add_tpc(icache_flush, ts, {}, 24u, 24u, -1, 0u, -1, 0x10fu, {}, {}, 0);
    pl.prepare();
    (void)pl.run();
}

Qwen4KernelBank Qwen4KernelBank::load(DirectRuntime& rt,
                                      const std::string& tpc_dir,
                                      const std::string& flush_elf,
                                      bool run_icache_flush,
                                      const std::string& opt_tpc_dir) {
    Qwen4KernelBank bank;
    bank.tpc_dir = tpc_dir;
    bank.flush_elf_path = flush_elf;

    namespace fs = std::filesystem;
    if (!flush_elf.empty() && fs::is_regular_file(flush_elf)) {
        bank.icache_flush = rt.load_tpc_elf(flush_elf);
        rt.set_icache_flush_isa(bank.icache_flush);
    }

    if (!fs::is_directory(tpc_dir)) {
        throw std::runtime_error("Qwen4KernelBank: tpc_dir not found: " + tpc_dir);
    }

    std::vector<fs::path> objs;
    for (const auto& entry : fs::directory_iterator(tpc_dir)) {
        if (entry.is_regular_file() && entry.path().extension() == ".o") {
            objs.push_back(entry.path());
        }
    }
    std::sort(objs.begin(), objs.end());

    for (const auto& p : objs) {
        const std::string stem = p.stem().string();
        const uint64_t isa = rt.load_tpc_elf(p.string());
        bank.by_name.emplace(stem, isa);
    }

    // Optionally load Phase 6C Wave-2 `opt_dec_*.o` kernels from `opt_tpc_dir` (or sibling `../build_opt`).
    const fs::path opt_dir = opt_tpc_dir.empty()
        ? (fs::path(tpc_dir).parent_path() / "build_opt")
        : fs::path(opt_tpc_dir);
    if (fs::is_directory(opt_dir)) {
        std::vector<fs::path> opt_objs;
        for (const auto& entry : fs::directory_iterator(opt_dir)) {
            if (entry.is_regular_file() && entry.path().extension() == ".o") {
                const std::string stem = entry.path().stem().string();
                if (starts_with(stem, "opt_dec_")) {
                    opt_objs.push_back(entry.path());
                }
            }
        }
        std::sort(opt_objs.begin(), opt_objs.end());
        for (const auto& p : opt_objs) {
            const std::string stem = p.stem().string();
            const uint64_t isa = rt.load_tpc_elf(p.string());
            bank.by_name[stem] = isa;
        }
    }

    // Populate typed shortcut handles (0 if a track's kernel isn't compiled yet).
    bank.hc_embed_init        = bank.get("qwen4_hc_embed_init");
    bank.hc_combine_norm      = bank.get("qwen4_hc_combine_norm");
    bank.hc_silu_div4         = bank.get("qwen4_hc_silu_div4");
    bank.hc_mix_quant         = bank.get("qwen4_hc_mix_quant");
    bank.hc_inj_alpha         = bank.get("qwen4_hc_inj_alpha");
    bank.ple_decode           = bank.get("qwen4_ple_decode");
    bank.ple_prefill          = bank.get("qwen4_ple_prefill");
    bank.norm_quant_f8        = bank.get("qwen4_norm_quant_f8");
    bank.norm_scaled_argmax   = bank.get("qwen4_norm_scaled_argmax");

    bank.gdn_conv_dec         = bank.get("qwen4_gdn_conv_dec");
    bank.gdn_conv_prefill     = bank.get("qwen4_gdn_conv_prefill");
    bank.gdn_scan_dec         = bank.get("qwen4_gdn_scan_dec");
    bank.gdn_scan_dec_bf16    = bank.get("qwen4_gdn_scan_dec_bf16");
    bank.gdn_wy_inv64         = bank.get("qwen4_gdn_wy_inv64");
    bank.gdn_wy_inv128        = bank.get("qwen4_gdn_wy_inv128");
    bank.gdn_wy_post          = bank.get("qwen4_gdn_wy_post");

    bank.qsa_pre              = bank.get("qwen4_qsa_pre");
    bank.qsa_idx_reduce       = bank.get("qwen4_qsa_idx_reduce");
    bank.qsa_indexer          = bank.get("qwen4_qsa_indexer");
    bank.qsa_kv_gather        = bank.get("qwen4_qsa_kv_gather");
    bank.qsa_attn_dec_direct  = bank.get("qwen4_qsa_attn_dec_direct");
    bank.qsa_attn_dec_split   = bank.get("qwen4_qsa_attn_dec_split");
    bank.qsa_attn_dec_merge   = bank.get("qwen4_qsa_attn_dec_merge");
    bank.qsa_attn_prefill_sm  = bank.get("qwen4_qsa_attn_prefill_sm");
    bank.qsa_attn_prefill_pv  = bank.get("qwen4_qsa_attn_prefill_pv");

    bank.moe_route            = bank.get("qwen4_moe_route");
    bank.moe_route_prefill    = bank.get("qwen4_moe_route_prefill");
    bank.moe_gemv_w13_swiglu  = bank.get("qwen4_moe_gemv_w13_swiglu");
    bank.moe_gemv_fp8         = bank.get("qwen4_moe_gemv_fp8");
    bank.moe_swiglu_quant     = bank.get("qwen4_moe_swiglu_quant");
    bank.moe_combine          = bank.get("qwen4_moe_combine");
    bank.moe_mme_gather       = bank.get("qwen4_moe_mme_gather");
    bank.moe_mme_swsc         = bank.get("qwen4_moe_mme_swsc");
    bank.moe_mme_fin          = bank.get("qwen4_moe_mme_fin");
    bank.moe_mme_ops          = bank.get("qwen4_moe_mme_ops");
    bank.mtp_pre_norm         = bank.get("qwen4_mtp_pre_norm");
    bank.mtp_add_bcast        = bank.get("qwen4_mtp_add_bcast");
    bank.mtp_ops              = bank.get("qwen4_mtp_ops");

    bank.opt_dec_hc_comb_norm      = bank.get("opt_dec_hc_comb_norm");
    bank.opt_dec_hc_mix_quant      = bank.get("opt_dec_hc_mix_quant");
    bank.opt_dec_gdn_scan_bf16_q8  = bank.get("opt_dec_gdn_scan_bf16_q8");
    bank.opt_dec_gdn_commit_bf16   = bank.get("opt_dec_gdn_commit_bf16");
    bank.opt_dec_qsa_pre           = bank.get("opt_dec_qsa_pre");
    bank.opt_dec_qsa_attn_q8       = bank.get("opt_dec_qsa_attn_q8");
    bank.opt_dec_moe_route         = bank.get("opt_dec_moe_route");
    bank.opt_dec_moe_route_p1      = bank.get("opt_dec_moe_route_p1");
    bank.opt_dec_moe_route_lpt     = bank.get("opt_dec_moe_route_lpt");
    bank.opt_dec_moe_gemv_w13_half = bank.get("opt_dec_moe_gemv_w13_half");
    bank.opt_dec_moe_gemv_w2_b256  = bank.get("opt_dec_moe_gemv_w2_b256");
    bank.opt_dec_moe_comb_hc_norm  = bank.get("opt_dec_moe_comb_hc_norm");

    if (run_icache_flush && bank.icache_flush != 0ull) {
        bank.flush_icache(rt);
    }

    return bank;
}

}  // namespace qwen4_direct
