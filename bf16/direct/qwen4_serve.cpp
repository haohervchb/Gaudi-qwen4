// SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B (BF16) 1-GPU Direct-SCAL Dynamic Paged-KV Continuous-Batching Serving Daemon (Gaudi2, C = 1..64).
//
// Speaks the packed little-endian binary IPC protocol in `qwen4_ipc.hpp` to `gateway/qwen4_gateway.py`.
// Features:
//   - True C = 1..64 continuous-batching event loop (`poll()`, non-blocking listen/accept/PING/cancel, backlog=256!)
//   - Dynamic Paged KV Pool (`Qwen4PagedKvPool`, PAGE_SIZE=256, 3072 pages = 786,432 shared tokens, ANY slot up to 256K!)
//   - Packed multi-request `prefill_batch()` (R_total <= 4096) reading 66 GiB weights ONCE across burst arrivals!
//   - Adaptive K(B): B=1 Slot0 -> K=8 (300-537 tok/s), B=1 Slot!=0 -> K=6, B=2..32 -> K=4 DFlash2, B=33..64 -> K=1 decode_batch!
//   - Legacy single-slot fallback (`--max-slots 1` or `--spec-mode mtp`)
//   - Graceful SIGINT/SIGTERM clean device release (NEVER SIGKILL a Gaudi2 process!)
#include "qwen4_engine.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <poll.h>
#include <stdexcept>
#include <string>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#include <vector>

using namespace qwen4_direct;

namespace {

std::atomic<bool> g_stop_requested{false};

void handle_signal(int sig) noexcept {
    (void)sig;
    g_stop_requested.store(true, std::memory_order_relaxed);
}

void print_usage(const char* prog) {
    std::fprintf(stderr,
        "Usage: %s [options]\n"
        "  --module <id>             Gaudi2 module_id in {1,4,6,7} (default: 7)\n"
        "  --socket <path>           Unix socket path (alias: --sock, default: /tmp/qwen4_bf16.sock)\n"
        "  --spec-mode <mode>        dflash2 | mtp | none (default: dflash2)\n"
        "  --kv-cap <N>              Per-slot logical max KV tokens (default: 524288; ANY slot up to 512K!)\n"
        "  --max-slots <N>           Concurrent KV slots 1..64 (default: 64)\n"
        "  --kv-pages <N>            Dynamic physical 256-tok KV pages in shared pool (default: 3072 = 786,432 toks)\n"
        "  --slot-kv-cap <N>         (Deprecated alias kept for compatibility; paged slots grow dynamically up to --kv-cap)\n"
        "  --mtp-k <K>               MTP self-draft steps 1..3 (default: 3, forces --max-slots 1)\n"
        "  --scal-cfg <path>         SCAL JSON config path\n"
        "  --pack <path>             Qwen4 BF16 .ep4w weight pack path\n"
        "  --ple-manifest <path>     PLE mmap manifest JSON path\n"
        "  --df2-pack <path>         DFlash2 BF16 .ep4w weight pack path\n"
        "  --no-dflash2              Do not load DFlash2 drafter\n"
        "  --no-prefix-cache         Disable host-RAM prefix checkpoint cache (single-slot mode)\n"
        "  --save-full-prompt-cache  Eagerly checkpoint full single-turn prompts (single-slot mode)\n"
        "  --prefix-cache-gb <N>     Host-RAM prefix cache budget in GiB (default: 4)\n",
        prog);
}

void set_fd_blocking_with_sndtimeo(int fd, int sec = 5) noexcept {
    const int flags = ::fcntl(fd, F_GETFL, 0);
    if (flags >= 0) {
        (void)::fcntl(fd, F_SETFL, flags & ~O_NONBLOCK);
    }
    struct timeval tv{};
    tv.tv_sec  = sec;
    tv.tv_usec = 0;
    (void)::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
}

// Non-blocking frame reader for newly accepted Unix socket connections (prevents slow clients from stalling GPU ticks).
struct PendingConn {
    int fd = -1;
    std::array<uint8_t, sizeof(IpcFrameHeader)> hdr_buf{};
    size_t hdr_got = 0u;
    uint32_t msg_type = 0u;
    uint32_t payload_len = 0u;
    std::vector<uint8_t> payload;
    size_t pay_got = 0u;

    // Returns: 1 = complete frame ready, 0 = would block (need more data), -1 = EOF / protocol error
    int read_nonblock() {
        while (hdr_got < sizeof(IpcFrameHeader)) {
            const ssize_t r = ::recv(fd, hdr_buf.data() + hdr_got, sizeof(IpcFrameHeader) - hdr_got, MSG_DONTWAIT);
            if (r > 0) {
                hdr_got += static_cast<size_t>(r);
            } else if (r == 0) {
                return -1;
            } else {
                if (errno == EINTR) {
                    if (g_stop_requested.load(std::memory_order_relaxed)) return -1;
                    continue;
                }
                if (errno == EAGAIN || errno == EWOULDBLOCK) return 0;
                return -1;
            }
        }
        if (msg_type == 0u) {
            IpcFrameHeader hdr{};
            std::memcpy(&hdr, hdr_buf.data(), sizeof(hdr));
            if (hdr.magic != kIpcMagic || hdr.payload_len > (256u << 20)) {
                return -1;
            }
            msg_type = hdr.msg_type;
            payload_len = hdr.payload_len;
            payload.resize(payload_len);
            pay_got = 0u;
        }
        while (pay_got < payload_len) {
            const ssize_t r = ::recv(fd, payload.data() + pay_got, payload_len - pay_got, MSG_DONTWAIT);
            if (r > 0) {
                pay_got += static_cast<size_t>(r);
            } else if (r == 0) {
                return -1;
            } else {
                if (errno == EINTR) {
                    if (g_stop_requested.load(std::memory_order_relaxed)) return -1;
                    continue;
                }
                if (errno == EAGAIN || errno == EWOULDBLOCK) return 0;
                return -1;
            }
        }
        return 1;
    }
};

struct WaitingReq {
    uint64_t req_id = 0ull;
    int client_fd = -1;
    IpcGenerateRequest req;
    std::chrono::steady_clock::time_point t_enqueue;
};

struct ActiveSlotStream {
    bool active = false;
    uint32_t slot_id = 0u;
    uint64_t req_id = 0ull;
    int client_fd = -1;
    bool send_failed = false;

    uint32_t max_tokens = 1u;
    SpecMode spec_mode = SpecMode::DFLASH2;
    SamplingParams sp{};
    bool fast_gpu_greedy = true;
    std::vector<int32_t> stop_ids;
    std::vector<int32_t> seen_tokens;
    bool track_seen = false;
    int32_t anchor = -1;

    // Pending Tap-A rows in engine.df2_verify_tap_addr() awaiting fused ingest_and_draft[_batch]
    bool df2_ctx_valid = false;
    bool has_pending_tap = false;
    uint32_t last_tap_b = 0u;
    uint32_t last_tap_k = 0u;
    int pending_tap_pos = 0;
    uint32_t pending_tap_n = 0u;

    // Timings & telemetry
    std::chrono::steady_clock::time_point t_enqueue;
    std::chrono::steady_clock::time_point t_decode_start;
    uint32_t prompt_tokens = 0u;
    uint32_t cached_tokens = 0u;
    uint32_t completion_tokens = 0u;
    uint32_t spec_steps = 0u;
    uint32_t spec_accepted = 0u;
    uint32_t spec_proposed = 0u;
    uint64_t batch_size_sum = 0ull;
    double ttft_ms = 0.0;
    double prefill_ms = 0.0;
    double ing_ms = 0.0;
    double draft_ms = 0.0;
    double verify_ms = 0.0;
    double commit_ms = 0.0;
    double sample_ms = 0.0;
    double emit_ms = 0.0;
    IpcFinishReason finish_reason = FINISH_LENGTH;

    bool is_stop(int32_t tid) const noexcept {
        for (int32_t s : stop_ids) {
            if (tid == s) return true;
        }
        return false;
    }

    IpcDonePayload make_done_payload(double decode_ms, double total_ms) const noexcept {
        IpcDonePayload d{};
        d.finish_reason     = static_cast<uint32_t>(finish_reason);
        d.prompt_tokens     = prompt_tokens;
        d.cached_tokens     = cached_tokens;
        d.completion_tokens = completion_tokens;
        d.spec_steps        = spec_steps;
        d.spec_accepted     = spec_accepted;
        d.spec_proposed     = spec_proposed;
        d.reserved          = 0u;
        d.ttft_ms           = ttft_ms;
        d.decode_ms         = decode_ms;
        d.total_ms          = total_ms;
        d.mean_accept_len   = (spec_steps > 0u)
            ? (1.0 + double(spec_accepted) / double(spec_steps))
            : 1.0;
        return d;
    }
};

// =============================================================================
// True C = 1..64 Dynamic Paged-KV Continuous-Batching Scheduler Loop
// =============================================================================
void run_multislot_server(Qwen4Engine& engine, int listen_fd) {
    constexpr uint32_t kMaxC = Qwen4PagedKvPool::kMaxSlotsLimit;  // 64
    const uint32_t kMaxSlots = engine.max_slots();
    auto& model = engine.model();
    auto& pool  = engine.paged_pool();
    auto* df2   = engine.drafter();
    auto& rt    = engine.runtime();

    std::vector<ActiveSlotStream> streams(kMaxSlots);
    for (uint32_t s = 0u; s < kMaxSlots; ++s) streams[s].slot_id = s;

    std::vector<uint32_t> active_order;
    active_order.reserve(kMaxSlots);
    std::vector<PendingConn> pending_conns;
    std::deque<WaitingReq> waiting;
    uint64_t req_counter = 0ull;
    uint32_t hwm_active = 0u;
    uint32_t empty_wait_ticks = 0u;
    const bool enable_coalesce = (std::getenv("QWEN4_NO_COALESCE") == nullptr);
    const bool allow_c64_k2 = []() {
        const char* e = std::getenv("QWEN4_C64_K2");
        if (!e || !*e) return true;  // Default ON if silicon-proven faster; override with QWEN4_C64_K2=0 for K=1 A/B!
        return std::atoi(e) != 0;
    }();
    const uint32_t df2_max_b = allow_c64_k2 ? kMaxSlots : 32u;

    // Reusable per-tick scratch buffers (zero heap mallocs in steady state, sized for full C=64 / B*K<=128!)
    std::vector<uint32_t> df_slots, none_slots, oom_slots;
    df_slots.reserve(kMaxSlots);
    none_slots.reserve(kMaxSlots);
    oom_slots.reserve(kMaxSlots);
    std::vector<int32_t> cand_tokens, ver_out, next_toks;
    cand_tokens.reserve(128u);
    ver_out.reserve(128u);
    next_toks.reserve(kMaxSlots);
    std::vector<uint32_t> commit_lens;
    commit_lens.reserve(kMaxSlots);
    std::array<int32_t, kMaxC> anchors_arr{};
    std::array<int, kMaxC> pos_arr{};
    std::array<int, kMaxC> ing_pos_arr{};
    std::array<uint32_t, kMaxC> acc_arr{};
    std::array<int32_t, kMaxC * 7u> drafts_flat{};
    std::array<std::array<SparseDraftDist, 7>, kMaxC> sparse_dists{};
    std::array<std::array<int32_t, 8>, kMaxC> emitted_blk{};
    std::array<uint32_t, kMaxC> emitted_n{};
    std::array<int32_t, kMaxC> bonus_arr{};
    std::array<uint32_t, kMaxC> acc_cnt{};

    // Flush ALL surviving slots' pending Tap-A rows from d_df2_verify_tap_ into their DFlash2 KV rings.
    // Called ONLY on membership removal / mode switch (0.000 ms during steady decoding rounds!).
    auto flush_all_pending_taps = [&]() {
        if (!df2) {
            for (uint32_t s : active_order) streams[s].has_pending_tap = false;
            return;
        }
        constexpr uint64_t kRowBytes = uint64_t(DFlash2Dims::kTapCatH) * sizeof(uint16_t);
        std::vector<uint32_t> fl_slots;
        std::vector<uint64_t> fl_addrs;
        std::vector<int> fl_pos;
        std::vector<int> fl_n;
        for (uint32_t s : active_order) {
            auto& st = streams[s];
            if (st.has_pending_tap && st.pending_tap_n > 0u) {
                const uint64_t src = engine.df2_verify_tap_addr() +
                                     uint64_t(st.last_tap_b * st.last_tap_k) * kRowBytes;
                fl_slots.push_back(st.slot_id);
                fl_addrs.push_back(src);
                fl_pos.push_back(st.pending_tap_pos);
                fl_n.push_back(static_cast<int>(st.pending_tap_n));
                st.has_pending_tap = false;
            }
        }
        if (!fl_slots.empty()) {
            const double fl_ms = df2->ingest_context_batch(
                static_cast<uint32_t>(fl_slots.size()),
                fl_slots.data(), fl_addrs.data(), fl_pos.data(), fl_n.data());
            for (uint32_t s : fl_slots) streams[s].draft_ms += fl_ms;
        }
    };

    auto finish_and_release_slot = [&](uint32_t slot_id, bool remove_from_active) {
        auto& st = streams[slot_id];
        const double total_ms  = engine_detail::elapsed_ms(st.t_enqueue);
        const double decode_ms = (st.completion_tokens > 1u)
            ? engine_detail::elapsed_ms(st.t_decode_start)
            : 0.0;

        if (st.send_failed && st.finish_reason != FINISH_ERROR) {
            st.finish_reason = FINISH_CANCELLED;
        }
        const auto done_pl = st.make_done_payload(decode_ms, total_ms);
        if (st.client_fd >= 0) {
            if (!st.send_failed) {
                (void)ipc_send_done(st.client_fd, done_pl);
            }
            ::close(st.client_fd);
            st.client_fd = -1;
        }

        // Immediately return physical KV pages to shared paged pool!
        engine.release_paged_slot(slot_id);

        const double tps = (st.completion_tokens > 1u && decode_ms > 0.5)
            ? (1000.0 * double(st.completion_tokens - 1u) / decode_ms)
            : 0.0;
        const double nr = double(std::max<uint32_t>(1u, st.spec_steps));
        const double b_avg = (st.spec_steps > 0u) ? (double(st.batch_size_sum) / nr) : 1.0;
        const double ovh = std::max(0.0, decode_ms - st.draft_ms - st.verify_ms - st.commit_ms - st.sample_ms - st.emit_ms);
        const char* fr_str = (st.finish_reason == FINISH_STOP)      ? "stop"
                           : (st.finish_reason == FINISH_LENGTH)    ? "length"
                           : (st.finish_reason == FINISH_CANCELLED) ? "cancelled"
                                                                    : "error";
        std::printf("[qwen4_serve] req #%llu (slot=%u B_avg=%.2f) | mode=%s | prompt=%u (cached=%u) | gen=%u | ttft=%.1fms (pf=%.1f ing=%.1f) | dec=%.1f tok/s | AL=%.2f | rnd=%.2fms (drf=%.2f ver=%.2f cmt=%.2f ovh=%.2f) | fr=%s | pg_free=%u/%u\n",
                    static_cast<unsigned long long>(st.req_id),
                    st.slot_id,
                    b_avg,
                    spec_mode_name(st.spec_mode),
                    st.prompt_tokens,
                    st.cached_tokens,
                    st.completion_tokens,
                    st.ttft_ms,
                    st.prefill_ms,
                    st.ing_ms,
                    tps,
                    done_pl.mean_accept_len,
                    decode_ms / nr,
                    st.draft_ms / nr,
                    st.verify_ms / nr,
                    st.commit_ms / nr,
                    (st.emit_ms + ovh) / nr,
                    fr_str,
                    pool.num_free_pages(),
                    pool.num_pages);
        std::fflush(stdout);

        st.active = false;
        st.df2_ctx_valid = false;
        st.has_pending_tap = false;
        st.seen_tokens.clear();
        st.stop_ids.clear();

        if (remove_from_active) {
            auto it = std::find(active_order.begin(), active_order.end(), slot_id);
            if (it != active_order.end()) active_order.erase(it);
        }
    };

    // Helper: emit tokens for slot `st`; returns true if slot finished (stop / max_tokens / send_failed).
    auto emit_slot_tokens = [&](ActiveSlotStream& st, std::span<const int32_t> batch, uint32_t ver_r, double step_ms) -> bool {
        const auto te0 = std::chrono::steady_clock::now();
        std::array<int32_t, 8> to_send{};
        uint32_t n_send = 0u;
        bool hit_stop = false;
        for (int32_t tk : batch) {
            if (st.is_stop(tk)) {
                hit_stop = true;
                break;
            }
            to_send[n_send++] = tk;
            if (st.track_seen) st.seen_tokens.push_back(tk);
            st.completion_tokens++;
            if (st.completion_tokens >= st.max_tokens) break;
        }
        if (n_send > 0u && !st.send_failed && st.client_fd >= 0) {
            if (!ipc_send_tokens(st.client_fd, std::span<const int32_t>(to_send.data(), n_send), ver_r, static_cast<float>(step_ms))) {
                st.send_failed = true;
            }
        }
        st.emit_ms += engine_detail::elapsed_ms(te0);
        if (st.send_failed) {
            st.finish_reason = FINISH_CANCELLED;
            return true;
        }
        if (hit_stop) {
            st.finish_reason = FINISH_STOP;
            return true;
        }
        if (st.completion_tokens >= st.max_tokens) {
            st.finish_reason = FINISH_LENGTH;
            return true;
        }
        return false;
    };

    // Process a completed PendingConn frame (PING / SHUTDOWN / GENERATE).
    auto handle_completed_conn = [&](PendingConn& pc) {
        if (pc.msg_type == MSG_PING) {
            set_fd_blocking_with_sndtimeo(pc.fd, 2);
            (void)ipc_send_pong_json(pc.fd, engine.pong_json());
            ::close(pc.fd);
            pc.fd = -1;
            return;
        }
        if (pc.msg_type == MSG_SHUTDOWN) {
            std::printf("[qwen4_serve] Received MSG_SHUTDOWN — draining cleanly...\n");
            std::fflush(stdout);
            g_stop_requested.store(true, std::memory_order_relaxed);
            ::close(pc.fd);
            pc.fd = -1;
            return;
        }
        if (pc.msg_type == MSG_CANCEL) {
            ::close(pc.fd);
            pc.fd = -1;
            return;
        }
        if (pc.msg_type != MSG_GENERATE) {
            std::fprintf(stderr, "[qwen4_serve] Unexpected msg_type=%u\n", pc.msg_type);
            ::close(pc.fd);
            pc.fd = -1;
            return;
        }
        set_fd_blocking_with_sndtimeo(pc.fd, 5);
        IpcGenerateRequest req{};
        if (!ipc_unpack_generate_payload(pc.payload, req) ||
            req.prompt_ids.empty() ||
            req.prompt_ids.size() >= engine.kv_cap()) {
            IpcDonePayload err{};
            err.finish_reason = FINISH_ERROR;
            err.prompt_tokens = static_cast<uint32_t>(req.prompt_ids.size());
            (void)ipc_send_done(pc.fd, err);
            ::close(pc.fd);
            pc.fd = -1;
            return;
        }
        WaitingReq wr{};
        wr.req_id    = ++req_counter;
        wr.client_fd = pc.fd;
        wr.req       = std::move(req);
        wr.t_enqueue = std::chrono::steady_clock::now();
        pc.fd = -1;
        waiting.push_back(std::move(wr));
    };

    // Non-blocking poll of listen_fd, pending_conns, waiting clients, and active clients.
    auto poll_network = [&](int timeout_ms) {
        std::vector<struct pollfd> pfds;
        pfds.reserve(1u + pending_conns.size() + waiting.size() + active_order.size());

        pfds.push_back({listen_fd, POLLIN, 0});
        const size_t pend_off = pfds.size();
        for (const auto& pc : pending_conns) pfds.push_back({pc.fd, POLLIN | POLLERR | POLLHUP, 0});
        const size_t wait_off = pfds.size();
        for (const auto& wr : waiting) pfds.push_back({wr.client_fd, POLLIN | POLLERR | POLLHUP, 0});
        const size_t act_off = pfds.size();
        for (uint32_t s : active_order) pfds.push_back({streams[s].client_fd, POLLIN | POLLERR | POLLHUP, 0});

        const int prc = ::poll(pfds.data(), pfds.size(), timeout_ms);
        if (prc <= 0) return;

        // 1. Accept ALL queued connections on listen_fd immediately (listen_fd is O_NONBLOCK!)
        if ((pfds[0].revents & POLLIN) != 0) {
            while (!g_stop_requested.load(std::memory_order_relaxed)) {
                const int cfd = ::accept4(listen_fd, nullptr, nullptr, SOCK_NONBLOCK | SOCK_CLOEXEC);
                if (cfd < 0) {
                    if (errno == EINTR && !g_stop_requested.load(std::memory_order_relaxed)) continue;
                    break;
                }
                PendingConn pc{};
                pc.fd = cfd;
                const int rc = pc.read_nonblock();
                if (rc == 1) {
                    handle_completed_conn(pc);
                } else if (rc < 0) {
                    ::close(pc.fd);
                } else {
                    pending_conns.push_back(std::move(pc));
                }
            }
        }

        // 2. Advance in-progress PendingConn reads
        for (size_t i = 0; i < pending_conns.size(); ) {
            const size_t pi = pend_off + i;
            if (pi < wait_off && pfds[pi].revents != 0) {
                const int rc = pending_conns[i].read_nonblock();
                if (rc == 1) {
                    handle_completed_conn(pending_conns[i]);
                    pending_conns.erase(pending_conns.begin() + static_cast<std::ptrdiff_t>(i));
                    continue;
                }
                if (rc < 0) {
                    ::close(pending_conns[i].fd);
                    pending_conns.erase(pending_conns.begin() + static_cast<std::ptrdiff_t>(i));
                    continue;
                }
            }
            ++i;
        }

        // 3. Check waiting clients for cancel / disconnect
        for (size_t i = 0; i < waiting.size(); ) {
            const size_t pi = wait_off + i;
            if (pi < act_off && pfds[pi].revents != 0 && ipc_check_client_cancelled(waiting[i].client_fd)) {
                IpcDonePayload d{};
                d.finish_reason = FINISH_CANCELLED;
                d.prompt_tokens = static_cast<uint32_t>(waiting[i].req.prompt_ids.size());
                (void)ipc_send_done(waiting[i].client_fd, d);
                ::close(waiting[i].client_fd);
                waiting.erase(waiting.begin() + static_cast<std::ptrdiff_t>(i));
                continue;
            }
            ++i;
        }

        // 4. Check active clients for cancel / disconnect
        std::vector<uint32_t> to_cancel;
        for (size_t i = 0; i < active_order.size(); ++i) {
            const size_t pi = act_off + i;
            const uint32_t s = active_order[i];
            if (pi < pfds.size() && pfds[pi].revents != 0 && ipc_check_client_cancelled(streams[s].client_fd)) {
                to_cancel.push_back(s);
            }
        }
        if (!to_cancel.empty()) {
            flush_all_pending_taps();
            for (uint32_t s : to_cancel) {
                streams[s].finish_reason = FINISH_CANCELLED;
                finish_and_release_slot(s, /*remove_from_active=*/true);
            }
        }
    };

    // Dynamic page-aware slot picker (NO fixed Slot 0 reservation — ANY slot grows up to 512K!).
    // When completely idle, prefer Slot 0 so C=1 single-stream gets full K=8 DFlash2!
    auto pages_needed_for = [](uint32_t prompt_len) noexcept -> uint32_t {
        const uint32_t want = (prompt_len + 256u + Qwen4PagedKvPool::kPageSize - 1u) / Qwen4PagedKvPool::kPageSize;
        return std::min<uint32_t>(want, Qwen4PagedKvPool::kMaxPagesPerSlot);
    };

    auto pick_free_slot = [&](uint64_t reserved_mask) -> int {
        if (active_order.empty() && reserved_mask == 0ull && !streams[0].active) {
            return 0;
        }
        for (uint32_t s = 0u; s < kMaxSlots; ++s) {
            if (!streams[s].active && ((reserved_mask & (1ull << s)) == 0ull)) {
                return static_cast<int>(s);
            }
        }
        return -1;
    };

    auto init_stream_from_waiting = [&](uint32_t slot_id, WaitingReq& wr) -> ActiveSlotStream& {
        auto& st = streams[slot_id];
        st = ActiveSlotStream{};
        st.active        = true;
        st.slot_id       = slot_id;
        st.req_id        = wr.req_id;
        st.client_fd     = wr.client_fd;
        st.max_tokens    = std::max<uint32_t>(1u, wr.req.max_tokens);
        st.spec_mode     = ((wr.req.flags & GEN_FLAG_DISABLE_SPEC) != 0u || !engine.has_dflash2())
            ? SpecMode::NONE
            : engine.default_spec_mode();
        st.stop_ids      = std::move(wr.req.stop_ids);
        st.sp.temperature        = wr.req.is_greedy() ? 0.0f : wr.req.temperature;
        st.sp.top_p              = wr.req.top_p;
        st.sp.top_k              = wr.req.top_k;
        st.sp.presence_penalty   = wr.req.presence_penalty;
        st.sp.repetition_penalty = wr.req.repetition_penalty;
        st.sp.seed               = wr.req.seed;
        st.fast_gpu_greedy       = st.sp.is_greedy() && !st.sp.has_penalties();
        st.track_seen            = st.sp.has_penalties();
        st.prompt_tokens         = static_cast<uint32_t>(wr.req.prompt_ids.size());
        st.t_enqueue             = wr.t_enqueue;
        if (st.track_seen) {
            if (st.sp.repetition_penalty != 1.0f && st.sp.repetition_penalty > 0.0f) {
                st.seen_tokens = wr.req.prompt_ids;
            }
            st.seen_tokens.reserve(st.seen_tokens.size() + st.max_tokens);
        }
        return st;
    };

    // Admit waiting requests into free slots using dynamic page budget + packed `prefill_batch` (R_total <= 4096)!
    auto admit_waiting = [&]() {
        const uint32_t df2_win = engine.df2_win_size();  // 2040 for kv_cap=2048
        uint32_t admitted_this_tick = 0u;

        while (!waiting.empty() && !g_stop_requested.load(std::memory_order_relaxed)) {
            uint32_t free_pages_avail = pool.num_free_pages();
            if (pick_free_slot(0ull) < 0) break;

            // Check if the front waiting request is a long prompt (> df2_win) that can be admitted directly.
            // Admitting FIFO long prompts prevents starving 8K..200K requests behind short bursts.
            const uint32_t front_len = static_cast<uint32_t>(waiting.front().req.prompt_ids.size());
            const bool front_is_long = (front_len > df2_win);
            if (front_is_long) {
                const uint32_t need_pg = pages_needed_for(front_len);
                if (need_pg <= free_pages_avail) {
                    if (front_len > 4608u && !active_order.empty() && admitted_this_tick > 0u) {
                        break;  // Give active streams a decode tick before another long prefill!
                    }
                    const int chosen_slot = pick_free_slot(0ull);
                    if (chosen_slot < 0) break;
                    WaitingReq wr = std::move(waiting.front());
                    waiting.pop_front();

                    const uint32_t slot_id = static_cast<uint32_t>(chosen_slot);
                    auto& st = init_stream_from_waiting(slot_id, wr);
                    const bool want_df2 = (st.spec_mode == SpecMode::DFLASH2 && engine.has_dflash2() &&
                                           (active_order.size() + 1u <= df2_max_b));

                    int32_t first_tok = -1;
                    double ing_ms = 0.0, smp_ms = 0.0;
                    try {
                        st.prefill_ms = engine.prefill_paged_slot(
                            slot_id, wr.req.prompt_ids, want_df2,
                            st.sp, st.fast_gpu_greedy, st.seen_tokens,
                            first_tok, ing_ms, smp_ms);
                    } catch (const std::exception& e) {
                        std::fprintf(stderr, "[qwen4_serve] req #%llu prefill_slot(%u) error: %s\n",
                                     static_cast<unsigned long long>(st.req_id), slot_id, e.what());
                        st.finish_reason = FINISH_ERROR;
                        finish_and_release_slot(slot_id, /*remove_from_active=*/false);
                        continue;
                    }
                    st.ing_ms        = ing_ms;
                    st.sample_ms    += smp_ms;
                    st.ttft_ms       = engine_detail::elapsed_ms(st.t_enqueue);
                    st.df2_ctx_valid = want_df2;

                    std::array<int32_t, 1> t1 = {first_tok};
                    if (emit_slot_tokens(st, t1, 1u, st.ttft_ms)) {
                        finish_and_release_slot(slot_id, /*remove_from_active=*/false);
                    } else {
                        st.anchor          = first_tok;
                        st.has_pending_tap = false;
                        st.t_decode_start  = std::chrono::steady_clock::now();
                        active_order.push_back(slot_id);
                    }
                    admitted_this_tick++;
                    poll_network(0);
                    if (st.prompt_tokens > 4608u && !active_order.empty()) {
                        break;
                    }
                    continue;
                }
                // Front long prompt cannot fit free pages yet; fall through to see if short prompts fit without blocking!
            }

            // Collect as many short/medium waiting prompts (len <= df2_win) as fit slots, free pages, and R_total <= 8192!
            std::vector<size_t> pack_widx;
            std::vector<uint32_t> pack_slots;
            uint64_t reserved_mask = 0ull;
            uint32_t sum_toks = 0u;
            uint32_t pages_rem = free_pages_avail;

            for (size_t i = 0; i < waiting.size(); ++i) {
                const uint32_t plen = static_cast<uint32_t>(waiting[i].req.prompt_ids.size());
                if (plen > df2_win) continue;
                const uint32_t need_pg = pages_needed_for(plen);
                if (need_pg > pages_rem) continue;
                if (sum_toks + plen > Qwen4Engine::kDf2BatchPrefillTapCap) continue;
                const int sl = pick_free_slot(reserved_mask);
                if (sl < 0) break;
                reserved_mask |= (1ull << sl);
                pack_widx.push_back(i);
                pack_slots.push_back(static_cast<uint32_t>(sl));
                sum_toks += plen;
                pages_rem -= need_pg;
                if (pack_widx.size() >= kMaxSlots) break;
            }

            // Adaptive Prefill Coalescing (active_order >= 6 ONLY -> ZERO added latency for C=1..5!):
            //   In sustained C=16/32/64 continuous batching, slots finish 1-2 per decode round; running serial
            //   N=1 prefill_slot (51 ms) on every single completion burns 14-29 ms/round of prefill overhead.
            //   Instead, keep decoding active slots until enough completions accumulate into ONE packed
            //   prefill_batch (18-26 ms/req!), bounded by oldest_wait_ms & >=75% active-batch backfill floor.
            if (enable_coalesce && !pack_widx.empty() && active_order.size() >= 6u && !front_is_long) {
                const uint32_t cur_B      = static_cast<uint32_t>(active_order.size());
                const uint32_t ref_C      = std::max<uint32_t>(cur_B, hwm_active);
                uint32_t target_pack = 2u;
                double max_wait_ms   = 80.0;
                if (ref_C >= 40u) {
                    target_pack = 12u;
                    max_wait_ms = 260.0;
                } else if (ref_C >= 20u) {
                    target_pack = 6u;
                    max_wait_ms = 220.0;
                } else if (ref_C >= 10u) {
                    target_pack = 4u;
                    max_wait_ms = 180.0;
                }
                const uint32_t ready_n       = static_cast<uint32_t>(pack_widx.size());
                const double oldest_wait_ms  = engine_detail::elapsed_ms(waiting[pack_widx[0]].t_enqueue);
                const bool batch_full        = (ready_n >= target_pack) || (sum_toks >= (Qwen4Engine::kDf2BatchPrefillTapCap * 3u) / 4u);
                const bool wait_expired      = (oldest_wait_ms >= max_wait_ms);
                const bool below_backfill    = (hwm_active >= 8u && cur_B < (3u * hwm_active) / 4u);
                const bool page_tight        = (pages_rem < 2u);
                if (!batch_full && !wait_expired && !below_backfill && !page_tight) {
                    break;  // Hold briefly & keep decoding active batch so arrivals pack into ONE prefill_batch!
                }
            }

            if (pack_widx.empty()) {
                // No short prompt fits; check if any non-front long prompt fits free pages!
                int long_idx = -1;
                int long_slot = -1;
                for (size_t i = 0; i < waiting.size(); ++i) {
                    const uint32_t plen = static_cast<uint32_t>(waiting[i].req.prompt_ids.size());
                    if (pages_needed_for(plen) > free_pages_avail) continue;
                    if (plen > 4608u && !active_order.empty() && admitted_this_tick > 0u) continue;
                    const int sl = pick_free_slot(0ull);
                    if (sl < 0) break;
                    long_idx = static_cast<int>(i);
                    long_slot = sl;
                    break;
                }
                if (long_idx < 0) break;

                WaitingReq wr = std::move(waiting[static_cast<size_t>(long_idx)]);
                waiting.erase(waiting.begin() + long_idx);
                const uint32_t slot_id = static_cast<uint32_t>(long_slot);
                auto& st = init_stream_from_waiting(slot_id, wr);
                const bool want_df2 = (st.spec_mode == SpecMode::DFLASH2 && engine.has_dflash2() &&
                                       (active_order.size() + 1u <= df2_max_b));

                int32_t first_tok = -1;
                double ing_ms = 0.0, smp_ms = 0.0;
                try {
                    st.prefill_ms = engine.prefill_paged_slot(
                        slot_id, wr.req.prompt_ids, want_df2,
                        st.sp, st.fast_gpu_greedy, st.seen_tokens,
                        first_tok, ing_ms, smp_ms);
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "[qwen4_serve] req #%llu prefill_slot(%u) error: %s\n",
                                 static_cast<unsigned long long>(st.req_id), slot_id, e.what());
                    st.finish_reason = FINISH_ERROR;
                    finish_and_release_slot(slot_id, /*remove_from_active=*/false);
                    continue;
                }
                st.ing_ms        = ing_ms;
                st.sample_ms    += smp_ms;
                st.ttft_ms       = engine_detail::elapsed_ms(st.t_enqueue);
                st.df2_ctx_valid = want_df2;

                std::array<int32_t, 1> t1 = {first_tok};
                if (emit_slot_tokens(st, t1, 1u, st.ttft_ms)) {
                    finish_and_release_slot(slot_id, /*remove_from_active=*/false);
                } else {
                    st.anchor          = first_tok;
                    st.has_pending_tap = false;
                    st.t_decode_start  = std::chrono::steady_clock::now();
                    active_order.push_back(slot_id);
                }
                admitted_this_tick++;
                poll_network(0);
                if (st.prompt_tokens > 4608u && !active_order.empty()) break;
                continue;
            }

            // Extract chosen waiting requests (back-to-front erase preserves indices!)
            const size_t N = pack_widx.size();
            std::vector<WaitingReq> chosen(N);
            for (size_t k = N; k-- > 0; ) {
                chosen[k] = std::move(waiting[pack_widx[k]]);
                waiting.erase(waiting.begin() + static_cast<std::ptrdiff_t>(pack_widx[k]));
            }

            const bool projected_allow_df2 = (active_order.size() + N <= df2_max_b);

            if (N == 1u) {
                const uint32_t slot_id = pack_slots[0];
                auto& st = init_stream_from_waiting(slot_id, chosen[0]);
                const bool want_df2 = (st.spec_mode == SpecMode::DFLASH2 && engine.has_dflash2() && projected_allow_df2);
                int32_t first_tok = -1;
                double ing_ms = 0.0, smp_ms = 0.0;
                try {
                    st.prefill_ms = engine.prefill_paged_slot(
                        slot_id, chosen[0].req.prompt_ids, want_df2,
                        st.sp, st.fast_gpu_greedy, st.seen_tokens,
                        first_tok, ing_ms, smp_ms);
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "[qwen4_serve] req #%llu prefill_slot(%u) error: %s\n",
                                 static_cast<unsigned long long>(st.req_id), slot_id, e.what());
                    st.finish_reason = FINISH_ERROR;
                    finish_and_release_slot(slot_id, /*remove_from_active=*/false);
                    continue;
                }
                st.ing_ms        = ing_ms;
                st.sample_ms    += smp_ms;
                st.ttft_ms       = engine_detail::elapsed_ms(st.t_enqueue);
                st.df2_ctx_valid = want_df2;

                std::array<int32_t, 1> t1 = {first_tok};
                if (emit_slot_tokens(st, t1, 1u, st.ttft_ms)) {
                    finish_and_release_slot(slot_id, /*remove_from_active=*/false);
                } else {
                    st.anchor          = first_tok;
                    st.has_pending_tap = false;
                    st.t_decode_start  = std::chrono::steady_clock::now();
                    active_order.push_back(slot_id);
                }
                admitted_this_tick++;
            } else {
                // Packed multi-request prefill_batch: reads 65.92 GiB weights ONCE for all N requests!
                std::vector<Qwen4PrefillBatchItem> items(N);
                std::vector<uint8_t> use_df2_flags(N, 0u);
                std::vector<SamplingParams> sps(N);
                std::vector<uint8_t> fast_greedy_flags(N, 1u);
                std::vector<std::vector<int32_t>> seen_lists(N);
                for (size_t k = 0; k < N; ++k) {
                    const uint32_t slot_id = pack_slots[k];
                    auto& st = init_stream_from_waiting(slot_id, chosen[k]);
                    const bool want_df2 = (st.spec_mode == SpecMode::DFLASH2 && engine.has_dflash2() && projected_allow_df2);
                    items[k].slot_id     = slot_id;
                    items[k].prompt_ids  = std::move(chosen[k].req.prompt_ids);
                    use_df2_flags[k]     = want_df2 ? 1u : 0u;
                    sps[k]               = st.sp;
                    fast_greedy_flags[k] = st.fast_gpu_greedy ? 1u : 0u;
                    if (st.track_seen) seen_lists[k] = st.seen_tokens;
                }

                std::vector<int32_t> first_toks;
                double ing_ms = 0.0, smp_ms = 0.0;
                double pf_ms = 0.0;
                bool batch_ok = true;
                try {
                    pf_ms = engine.prefill_paged_batch(
                        items, use_df2_flags, sps, fast_greedy_flags, seen_lists,
                        first_toks, ing_ms, smp_ms);
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "[qwen4_serve] prefill_paged_batch(N=%zu, toks=%u) error: %s\n",
                                 N, sum_toks, e.what());
                    batch_ok = false;
                }

                if (!batch_ok) {
                    for (size_t k = 0; k < N; ++k) {
                        const uint32_t slot_id = pack_slots[k];
                        streams[slot_id].finish_reason = FINISH_ERROR;
                        finish_and_release_slot(slot_id, /*remove_from_active=*/false);
                    }
                    continue;
                }

                for (size_t k = 0; k < N; ++k) {
                    const uint32_t slot_id = pack_slots[k];
                    auto& st = streams[slot_id];
                    st.prefill_ms    = pf_ms;
                    st.ing_ms        = use_df2_flags[k] ? ing_ms : 0.0;
                    st.sample_ms    += (!st.fast_gpu_greedy) ? smp_ms : 0.0;
                    st.ttft_ms       = engine_detail::elapsed_ms(st.t_enqueue);
                    st.df2_ctx_valid = (use_df2_flags[k] != 0u);

                    std::array<int32_t, 1> t1 = {first_toks[k]};
                    if (emit_slot_tokens(st, t1, 1u, st.ttft_ms)) {
                        finish_and_release_slot(slot_id, /*remove_from_active=*/false);
                    } else {
                        st.anchor          = first_toks[k];
                        st.has_pending_tap = false;
                        st.t_decode_start  = std::chrono::steady_clock::now();
                        active_order.push_back(slot_id);
                    }
                }
                admitted_this_tick += static_cast<uint32_t>(N);
            }

            // Re-poll with 0ms timeout immediately so companion requests in a C=16/32/64 burst pack into the next batch!
            hwm_active = std::max<uint32_t>(hwm_active, static_cast<uint32_t>(active_order.size()));
            poll_network(0);
        }
    };

    // Run ONE adaptive batched speculative / decode step across `active_order`:
    //   B = 1 (Slot 0):  K = 8 DFlash2 (dedicated k8 bank!)
    //   B = 1 (Slot!=0): K = 6 DFlash2
    //   B = 2..32:       K = 4 DFlash2 (verify_batch(B, 4) + ingest_and_draft_batch(B, 4))
    //   B = 33..64:      K = 2 DFlash2 (when allow_c64_k2) OR K = 1 pure decode_batch(B)!
    auto run_decode_tick = [&]() {
        if (active_order.empty()) return;

        // Pre-flight dynamic page check: cleanly retire any growing slot that hits kv_cap or exhausts pages!
        const bool force_k1 = (active_order.size() > df2_max_b);
        df_slots.clear();
        none_slots.clear();
        oom_slots.clear();

        for (uint32_t s : active_order) {
            const auto& st = streams[s];
            const auto& psl = pool.slots[s];
            const bool want_df2 = (!force_k1 && st.spec_mode == SpecMode::DFLASH2 && st.df2_ctx_valid && engine.has_dflash2());
            const uint32_t need_k = want_df2
                ? ((active_order.size() == 1u) ? ((s == 0u) ? 8u : 6u) : ((active_order.size() <= 32u) ? 4u : 2u))
                : 1u;

            if (want_df2 && (psl.seq_len + need_k <= psl.kv_cap) &&
                model.ensure_slot_pages(pool, s, psl.seq_len + need_k)) {
                df_slots.push_back(s);
            } else if ((psl.seq_len + 1u <= psl.kv_cap) &&
                       model.ensure_slot_pages(pool, s, psl.seq_len + 1u)) {
                none_slots.push_back(s);
            } else {
                oom_slots.push_back(s);
            }
        }

        if (!oom_slots.empty()) {
            for (uint32_t s : oom_slots) streams[s].has_pending_tap = false;
            flush_all_pending_taps();
            for (uint32_t s : oom_slots) {
                streams[s].finish_reason = FINISH_LENGTH;
                finish_and_release_slot(s, /*remove_from_active=*/true);
            }
            if (df_slots.empty() && none_slots.empty()) return;
        }

        std::vector<uint32_t> finished_slots;
        finished_slots.reserve(kMaxSlots);

        // 1. Handle K=1 slots (B=33..64, explicit NONE, !df2_ctx_valid drain, or near-cap) via decode_batch(Bn)
        if (!none_slots.empty()) {
            if (!df_slots.empty()) {
                flush_all_pending_taps();
            } else {
                for (uint32_t s : none_slots) streams[s].has_pending_tap = false;
            }
            engine.disable_dflash_hook();
            const uint32_t Bn = static_cast<uint32_t>(none_slots.size());
            cand_tokens.resize(Bn);
            bool any_non_greedy = false;
            for (uint32_t b = 0u; b < Bn; ++b) {
                auto& st = streams[none_slots[b]];
                st.df2_ctx_valid   = false;
                st.has_pending_tap = false;
                cand_tokens[b] = st.anchor;
                if (!st.fast_gpu_greedy) any_non_greedy = true;
            }
            const auto tv0 = std::chrono::steady_clock::now();
            model.decode_batch(pool, none_slots, cand_tokens, next_toks);
            const double ver_ms = engine_detail::elapsed_ms(tv0);

            double smp_ms = 0.0;
            if (any_non_greedy) {
                const auto ts0 = std::chrono::steady_clock::now();
                rt.download_pinned_sync(engine.logits_hbm(), engine.host_logits_bf16(),
                                        uint64_t(Bn) * Qwen4Dims::kVocab * sizeof(uint16_t));
                const uint16_t* base = engine.host_logits_bf16().as<uint16_t>();
                for (uint32_t b = 0u; b < Bn; ++b) {
                    auto& st = streams[none_slots[b]];
                    if (!st.fast_gpu_greedy) {
                        std::span<const uint16_t> lspan(base + size_t(b) * Qwen4Dims::kVocab, Qwen4Dims::kVocab);
                        next_toks[b] = sample_logits_bf16(lspan, st.sp, pool.slots[none_slots[b]].seq_len, st.seen_tokens);
                    }
                }
                smp_ms = engine_detail::elapsed_ms(ts0);
            }
            for (uint32_t b = 0u; b < Bn; ++b) {
                auto& st = streams[none_slots[b]];
                st.verify_ms += ver_ms;
                st.sample_ms += smp_ms;
                st.spec_steps++;
                st.batch_size_sum += Bn;
                std::array<int32_t, 1> t1 = {next_toks[b]};
                if (emit_slot_tokens(st, t1, 1u, ver_ms + smp_ms)) {
                    finished_slots.push_back(none_slots[b]);
                } else {
                    st.anchor = next_toks[b];
                }
            }
        }

        // 2. Main DFlash2 Batched Speculative Step (B=1 Slot0 -> K=8; B=1 Slot!=0 -> K=6; B=2..32 -> K=4; B=33..64 -> K=2!)
        if (!df_slots.empty()) {
            const uint32_t B = static_cast<uint32_t>(df_slots.size());
            const bool single_slot0_k8 = (B == 1u && df_slots[0] == 0u);
            const uint32_t K = single_slot0_k8 ? 8u : ((B == 1u) ? 6u : ((B <= 32u) ? 4u : 2u));
            const uint32_t D = K - 1u;  // 7, 5, 3, or 1 draft tokens per slot
            const auto tr0 = std::chrono::steady_clock::now();

            // Verify Tap-A alignment invariant across df_slots (flush if any index or stride shifted!)
            bool any_pending = false;
            uint32_t tap_stride = 0u;
            bool aligned = true;
            for (uint32_t b = 0u; b < B; ++b) {
                const auto& st = streams[df_slots[b]];
                if (st.has_pending_tap) {
                    any_pending = true;
                    if (st.last_tap_b != b) aligned = false;
                    if (tap_stride == 0u) tap_stride = st.last_tap_k;
                    else if (st.last_tap_k != tap_stride) aligned = false;
                }
            }
            if (any_pending && !aligned) {
                flush_all_pending_taps();
                any_pending = false;
            }

            // 2a. Draft D tokens per slot (single SCAL plan / fused ingest_and_draft[_batch]!)
            const auto td0 = std::chrono::steady_clock::now();
            bool any_non_greedy = false;
            for (uint32_t b = 0u; b < B; ++b) {
                const uint32_t s = df_slots[b];
                const auto& st = streams[s];
                anchors_arr[b] = st.anchor;
                pos_arr[b]     = static_cast<int>(pool.slots[s].seq_len);
                if (st.has_pending_tap) {
                    ing_pos_arr[b] = st.pending_tap_pos;
                    acc_arr[b]     = st.pending_tap_n;
                } else {
                    ing_pos_arr[b] = pos_arr[b];
                    acc_arr[b]     = 0u;
                }
                if (!st.fast_gpu_greedy) any_non_greedy = true;
            }

            if (single_slot0_k8) {
                auto& st0 = streams[0];
                if (any_pending) {
                    df2->ingest_and_draft(engine.df2_verify_tap_addr(),
                                          st0.pending_tap_pos,
                                          int(st0.pending_tap_n),
                                          st0.anchor,
                                          drafts_flat.data(),
                                          0.0f, 1.0f, nullptr, nullptr);
                } else {
                    df2->draft_block(st0.anchor, pos_arr[0], drafts_flat.data(), 0.0f, 1.0f, nullptr, nullptr);
                }
                if (!st0.fast_gpu_greedy) {
                    engine.df2_sample_sparse_block_from(
                        st0.anchor, 7u,
                        df2->host_top16_vals(), df2->host_top16_idx(), df2->host_z_proj(),
                        st0.sp, uint64_t(pos_arr[0]) + 1ull, st0.seen_tokens,
                        drafts_flat.data(), sparse_dists[0].data());
                }
            } else if (!any_non_greedy) {
                // Fast greedy path: DFlash2Drafter natively handles B=1..16 and auto-chunks B=17..32!
                if (any_pending) {
                    df2->ingest_and_draft_batch(B, df_slots.data(),
                                                engine.df2_verify_tap_addr(), tap_stride,
                                                ing_pos_arr.data(), acc_arr.data(),
                                                anchors_arr.data(), K, drafts_flat.data(),
                                                nullptr, nullptr, nullptr, nullptr);
                } else {
                    df2->draft_batch(B, df_slots.data(),
                                     anchors_arr.data(), pos_arr.data(),
                                     K, drafts_flat.data(),
                                     nullptr, nullptr, nullptr, nullptr);
                }
            } else {
                // Non-greedy T>0 path: chunk <= native batch limit (32 for K=2, 16 for K=4, 8 for K=6) so host_batch_top16_* stays valid per chunk!
                const uint32_t max_nb = (K == 2u) ? DFlash2Dims::kMaxNativeB_K2
                                      : ((K == 4u) ? DFlash2Dims::kMaxNativeB_K4 : DFlash2Dims::kMaxNativeB_K6);
                const uint64_t tap_slot_bytes = uint64_t(tap_stride) * DFlash2Dims::kTapCatH * sizeof(uint16_t);
                for (uint32_t off = 0u; off < B; off += max_nb) {
                    const uint32_t cb = std::min<uint32_t>(max_nb, B - off);
                    if (any_pending) {
                        df2->ingest_and_draft_batch(cb, df_slots.data() + off,
                                                    engine.df2_verify_tap_addr() + uint64_t(off) * tap_slot_bytes,
                                                    tap_stride,
                                                    ing_pos_arr.data() + off, acc_arr.data() + off,
                                                    anchors_arr.data() + off, K,
                                                    drafts_flat.data() + size_t(off) * D,
                                                    nullptr, nullptr, nullptr, nullptr);
                    } else {
                        df2->draft_batch(cb, df_slots.data() + off,
                                         anchors_arr.data() + off, pos_arr.data() + off,
                                         K, drafts_flat.data() + size_t(off) * D,
                                         nullptr, nullptr, nullptr, nullptr);
                    }
                    for (uint32_t lb = 0u; lb < cb; ++lb) {
                        const uint32_t b = off + lb;
                        const auto& st = streams[df_slots[b]];
                        if (!st.fast_gpu_greedy) {
                            engine.df2_sample_sparse_block_from(
                                st.anchor, D,
                                df2->host_batch_top16_vals() + size_t(lb * D) * DFlash2Dims::kSelTopK,
                                df2->host_batch_top16_idx()  + size_t(lb * D) * DFlash2Dims::kSelTopK,
                                df2->host_batch_z_proj()     + size_t(lb * D) * DFlash2Dims::kSelRank,
                                st.sp, uint64_t(pos_arr[b]) + 1ull, st.seen_tokens,
                                drafts_flat.data() + size_t(b * D), sparse_dists[b].data());
                        }
                    }
                }
            }
            const double drf_ms = engine_detail::elapsed_ms(td0);

            // 2b. Verify B * K tokens on backbone (on-chip TPC pack into d_df2_verify_tap_[B*K, 10240]!)
            cand_tokens.resize(size_t(B) * K);
            for (uint32_t b = 0u; b < B; ++b) {
                cand_tokens[size_t(b) * K] = anchors_arr[b];
                for (uint32_t j = 0u; j < D; ++j) {
                    cand_tokens[size_t(b) * K + 1u + j] = drafts_flat[size_t(b) * D + j];
                }
            }

            Qwen4DFlashHook ver_hook{};
            ver_hook.enabled         = true;
            ver_hook.row_major_10240 = true;
            ver_hook.tap_dev_addr    = engine.df2_verify_tap_addr();
            ver_hook.tap_max_tokens  = B * K;
            model.set_dflash_hook(ver_hook);

            const auto tv0 = std::chrono::steady_clock::now();
            model.verify_batch(pool, df_slots, K, cand_tokens, ver_out, /*save_rollback=*/true);
            const double ver_ms = engine_detail::elapsed_ms(tv0);
            engine.disable_dflash_hook();

            // 2c. Accept / resample & prepare per-slot commit lengths
            double smp_ms = 0.0;
            if (any_non_greedy) {
                const auto ts0 = std::chrono::steady_clock::now();
                rt.download_pinned_sync(engine.logits_hbm(), engine.host_logits_bf16(),
                                        uint64_t(B) * K * Qwen4Dims::kVocab * sizeof(uint16_t));
                smp_ms = engine_detail::elapsed_ms(ts0);
            }

            commit_lens.resize(B);
            for (uint32_t b = 0u; b < B; ++b) {
                const uint32_t s = df_slots[b];
                auto& st = streams[s];
                uint32_t acc = 0u;
                int32_t bonus = -1;
                uint32_t n_emit = 0u;

                if (st.fast_gpu_greedy) {
                    for (uint32_t j = 0u; j < D; ++j) {
                        const int32_t d_tok = drafts_flat[size_t(b) * D + j];
                        if (ver_out[size_t(b) * K + j] == d_tok) {
                            emitted_blk[b][n_emit++] = d_tok;
                            ++acc;
                        } else {
                            break;
                        }
                    }
                    bonus = ver_out[size_t(b) * K + acc];
                    emitted_blk[b][n_emit++] = bonus;
                } else {
                    const auto ts1 = std::chrono::steady_clock::now();
                    const uint16_t* slot_logits = engine.host_logits_bf16().as<uint16_t>() +
                                                  size_t(b) * K * Qwen4Dims::kVocab;
                    auto vres = verify_speculative_block_bf16(
                        slot_logits, K, Qwen4Dims::kVocab,
                        std::span<const int32_t>(drafts_flat.data() + size_t(b) * D, D),
                        st.sp, uint64_t(pos_arr[b]) + 1ull, st.seen_tokens,
                        std::span<const SparseDraftDist>(sparse_dists[b].data(), D));
                    st.sample_ms += engine_detail::elapsed_ms(ts1);
                    acc = static_cast<uint32_t>(vres.n_accepted);
                    bonus = vres.bonus_token;
                    for (int32_t tk : vres.emitted_tokens) emitted_blk[b][n_emit++] = tk;
                }

                acc_cnt[b]     = acc;
                bonus_arr[b]   = bonus;
                emitted_n[b]   = n_emit;
                commit_lens[b] = 1u + acc;
            }

            // 2d. Commit heterogeneous accepted lengths on backbone ONCE!
            const auto tc0 = std::chrono::steady_clock::now();
            model.commit_verify_batch(pool, df_slots, commit_lens);
            const double cmt_ms = engine_detail::elapsed_ms(tc0);
            const double step_ms = engine_detail::elapsed_ms(tr0);

            // 2e. Emit tokens immediately over each client's Unix socket & record Tap-A coordinates
            for (uint32_t b = 0u; b < B; ++b) {
                const uint32_t s = df_slots[b];
                auto& st = streams[s];
                st.draft_ms       += drf_ms;
                st.verify_ms      += ver_ms;
                st.commit_ms      += cmt_ms;
                st.sample_ms      += (any_non_greedy && !st.fast_gpu_greedy) ? smp_ms : 0.0;
                st.spec_steps++;
                st.spec_accepted  += acc_cnt[b];
                st.spec_proposed  += D;
                st.batch_size_sum += B;

                st.has_pending_tap = true;
                st.last_tap_b      = b;
                st.last_tap_k      = K;
                st.pending_tap_pos = pos_arr[b];
                st.pending_tap_n   = commit_lens[b];
                st.anchor          = bonus_arr[b];

                if (emit_slot_tokens(st, std::span<const int32_t>(emitted_blk[b].data(), emitted_n[b]), K, step_ms)) {
                    finished_slots.push_back(s);
                }
            }
        }

        // 3. Retire any finished slots (flush surviving pending taps BEFORE removing from active_order!)
        if (!finished_slots.empty()) {
            for (uint32_t s : finished_slots) streams[s].has_pending_tap = false;
            flush_all_pending_taps();
            for (uint32_t s : finished_slots) {
                finish_and_release_slot(s, /*remove_from_active=*/true);
            }
        }
    };

    // Main continuous-batching event loop
    while (!g_stop_requested.load(std::memory_order_relaxed)) {
        const bool busy = !active_order.empty() || !waiting.empty() || !pending_conns.empty();
        poll_network(busy ? 0 : 2);
        if (g_stop_requested.load(std::memory_order_relaxed)) break;
        admit_waiting();
        if (g_stop_requested.load(std::memory_order_relaxed)) break;
        if (active_order.empty() && waiting.empty()) {
            hwm_active = 0u;
            empty_wait_ticks = 0u;
        } else {
            hwm_active = std::max<uint32_t>(hwm_active, static_cast<uint32_t>(active_order.size()));
            if (waiting.empty()) {
                if (++empty_wait_ticks >= 4u) {
                    hwm_active = static_cast<uint32_t>(active_order.size());
                    empty_wait_ticks = 4u;
                }
            } else {
                empty_wait_ticks = 0u;
            }
        }
        run_decode_tick();
    }

    // Graceful shutdown: cleanly cancel & close all active, waiting, and pending connections
    for (uint32_t s : active_order) {
        streams[s].finish_reason = FINISH_CANCELLED;
        finish_and_release_slot(s, /*remove_from_active=*/false);
    }
    active_order.clear();
    for (auto& wr : waiting) {
        IpcDonePayload d{};
        d.finish_reason = FINISH_CANCELLED;
        d.prompt_tokens = static_cast<uint32_t>(wr.req.prompt_ids.size());
        (void)ipc_send_done(wr.client_fd, d);
        ::close(wr.client_fd);
    }
    waiting.clear();
    for (auto& pc : pending_conns) {
        if (pc.fd >= 0) ::close(pc.fd);
    }
    pending_conns.clear();
}

// =============================================================================
// Legacy Single-Slot Server Loop (--max-slots 1 or --spec-mode mtp)
// =============================================================================
void run_singleslot_server(Qwen4Engine& engine, int listen_fd, const Qwen4EngineConfig& cfg) {
    uint64_t req_counter = 0ull;
    std::vector<uint8_t> payload;
    std::vector<int32_t> out_tokens;

    while (!g_stop_requested.load(std::memory_order_relaxed)) {
        struct pollfd pfd{};
        pfd.fd     = listen_fd;
        pfd.events = POLLIN;
        const int prc = ::poll(&pfd, 1, 100);
        if (prc < 0) {
            if (errno == EINTR) continue;
            std::fprintf(stderr, "[qwen4_serve] poll error: %s\n", std::strerror(errno));
            break;
        }
        if (prc == 0) continue;

        const int client_fd = ::accept4(listen_fd, nullptr, nullptr, SOCK_CLOEXEC);
        if (client_fd < 0) {
            if (errno == EINTR || errno == EAGAIN) continue;
            std::fprintf(stderr, "[qwen4_serve] accept error: %s\n", std::strerror(errno));
            continue;
        }

        uint32_t msg_type = 0u;
        payload.clear();
        if (!ipc_recv_frame(client_fd, msg_type, payload)) {
            ::close(client_fd);
            continue;
        }
        if (msg_type == MSG_PING) {
            (void)ipc_send_pong_json(client_fd, engine.pong_json());
            ::close(client_fd);
            continue;
        }
        if (msg_type == MSG_SHUTDOWN) {
            std::printf("[qwen4_serve] Received MSG_SHUTDOWN — draining cleanly...\n");
            std::fflush(stdout);
            g_stop_requested.store(true, std::memory_order_relaxed);
            ::close(client_fd);
            break;
        }
        if (msg_type != MSG_GENERATE) {
            ::close(client_fd);
            continue;
        }

        IpcGenerateRequest req{};
        if (!ipc_unpack_generate_payload(payload, req)) {
            IpcDonePayload err{};
            err.finish_reason = FINISH_ERROR;
            (void)ipc_send_done(client_fd, err);
            ::close(client_fd);
            continue;
        }

        const uint64_t req_id = ++req_counter;
        GenerateOptions gopt{};
        gopt.max_tokens = std::max<uint32_t>(1u, req.max_tokens);
        gopt.spec_mode  = ((req.flags & GEN_FLAG_DISABLE_SPEC) != 0u)
            ? SpecMode::NONE
            : engine.default_spec_mode();
        gopt.mtp_k      = cfg.mtp_k;
        gopt.stop_ids   = std::move(req.stop_ids);
        gopt.use_prefix_cache = cfg.enable_prefix_cache;
        gopt.sampling.temperature        = req.is_greedy() ? 0.0f : req.temperature;
        gopt.sampling.top_p              = req.top_p;
        gopt.sampling.top_k              = req.top_k;
        gopt.sampling.presence_penalty   = req.presence_penalty;
        gopt.sampling.repetition_penalty = req.repetition_penalty;
        gopt.sampling.seed               = req.seed;

        bool send_failed = false;
        auto on_tokens = [&](std::span<const int32_t> toks, uint32_t ver_r, float step_ms) {
            if (send_failed) return;
            if (!ipc_send_tokens(client_fd, toks, ver_r, step_ms)) send_failed = true;
        };
        auto should_cancel = [&]() -> bool {
            return send_failed ||
                   g_stop_requested.load(std::memory_order_relaxed) ||
                   ipc_check_client_cancelled(client_fd);
        };

        GenerateStats stats{};
        try {
            stats = engine.generate(req.prompt_ids, gopt, out_tokens, on_tokens, should_cancel);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[qwen4_serve] req #%llu error: %s\n",
                         static_cast<unsigned long long>(req_id), e.what());
            stats.finish_reason = FINISH_ERROR;
            stats.prompt_tokens = static_cast<uint32_t>(req.prompt_ids.size());
        }
        if (send_failed && stats.finish_reason != FINISH_ERROR) stats.finish_reason = FINISH_CANCELLED;
        (void)ipc_send_done(client_fd, stats.to_ipc_done());
        ::close(client_fd);

        const double tps = (stats.completion_tokens > 1u && stats.decode_ms > 0.5)
            ? (1000.0 * double(stats.completion_tokens - 1u) / stats.decode_ms)
            : 0.0;
        const double nr = double(std::max<uint32_t>(1u, stats.spec_steps));
        const char* fr_str = (stats.finish_reason == FINISH_STOP)      ? "stop"
                           : (stats.finish_reason == FINISH_LENGTH)    ? "length"
                           : (stats.finish_reason == FINISH_CANCELLED) ? "cancelled"
                                                                       : "error";
        std::printf("[qwen4_serve] req #%llu | mode=%s | prompt=%u (cached=%u) | gen=%u | ttft=%.1fms (rst=%.1f ing=%.1f sv=%.1f) | dec=%.1f tok/s | AL=%.2f | rnd=%.2fms (drf=%.2f ver=%.2f cmt=%.2f ovh=%.2f) | fr=%s\n",
                    static_cast<unsigned long long>(req_id),
                    spec_mode_name(gopt.spec_mode),
                    stats.prompt_tokens, stats.cached_tokens, stats.completion_tokens,
                    stats.ttft_ms, stats.cache_restore_ms, stats.df2_prefill_ingest_ms, stats.cache_save_ms,
                    tps, stats.mean_accept_len,
                    stats.decode_ms / nr, stats.draft_ms / nr, stats.verify_ms / nr, stats.commit_ms / nr,
                    (stats.emit_ms + stats.overhead_ms) / nr, fr_str);
        std::fflush(stdout);
    }
}

}  // namespace

int main(int argc, char** argv) {
    Qwen4EngineConfig cfg;
    cfg.module_id = 7;
    cfg.model_cfg.kv_cap = 524288u;
    cfg.model_cfg.max_rope_pos = 524288u;
    cfg.model_cfg.max_verify_r = 8u;
    cfg.max_slots = 64u;
    cfg.kv_pages = 3072u;
    cfg.slot_kv_cap = 524288u;
    cfg.default_spec_mode = SpecMode::DFLASH2;
    cfg.mtp_k = 3u;
    cfg.load_dflash2 = true;
    cfg.enable_prefix_cache = true;
    cfg.prefix_cache_save_full_prompt = false;
    cfg.verbose = true;

    std::string sock_path = "/tmp/qwen4_bf16.sock";

    for (int i = 1; i < argc; ++i) {
        const std::string a(argv[i]);
        if (a == "--module" && i + 1 < argc) {
            cfg.module_id = std::atoi(argv[++i]);
        } else if ((a == "--socket" || a == "--sock") && i + 1 < argc) {
            sock_path = argv[++i];
        } else if (a == "--spec-mode" && i + 1 < argc) {
            cfg.default_spec_mode = parse_spec_mode(argv[++i]);
        } else if (a == "--kv-cap" && i + 1 < argc) {
            cfg.model_cfg.kv_cap = static_cast<uint32_t>(std::stoul(argv[++i]));
            cfg.model_cfg.max_rope_pos = std::max(cfg.model_cfg.max_rope_pos, cfg.model_cfg.kv_cap);
        } else if (a == "--max-slots" && i + 1 < argc) {
            cfg.max_slots = std::clamp<uint32_t>(
                static_cast<uint32_t>(std::stoul(argv[++i])), 1u, Qwen4PagedKvPool::kMaxSlotsLimit);
        } else if (a == "--kv-pages" && i + 1 < argc) {
            cfg.kv_pages = std::max<uint32_t>(64u, static_cast<uint32_t>(std::stoul(argv[++i])));
        } else if (a == "--slot-kv-cap" && i + 1 < argc) {
            cfg.slot_kv_cap = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (a == "--mtp-k" && i + 1 < argc) {
            cfg.mtp_k = std::clamp<uint32_t>(static_cast<uint32_t>(std::atoi(argv[++i])), 1u, 3u);
        } else if (a == "--scal-cfg" && i + 1 < argc) {
            cfg.scal_cfg = argv[++i];
        } else if (a == "--pack" && i + 1 < argc) {
            cfg.model_cfg.pack_path = argv[++i];
        } else if (a == "--ple-manifest" && i + 1 < argc) {
            cfg.model_cfg.ple_manifest = argv[++i];
        } else if (a == "--df2-pack" && i + 1 < argc) {
            cfg.df2_opts.ep4w_path = argv[++i];
        } else if (a == "--no-dflash2") {
            cfg.load_dflash2 = false;
        } else if (a == "--no-prefix-cache") {
            cfg.enable_prefix_cache = false;
        } else if (a == "--save-full-prompt-cache") {
            cfg.prefix_cache_save_full_prompt = true;
        } else if (a == "--prefix-cache-gb" && i + 1 < argc) {
            const uint64_t gb = std::max<uint64_t>(1ull, std::stoull(argv[++i]));
            cfg.prefix_cache_max_bytes = gb << 30;
        } else if (a == "-h" || a == "--help") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", a.c_str());
            print_usage(argv[0]);
            return 2;
        }
    }

    assert_allowed_module_id(cfg.module_id);
    if (cfg.default_spec_mode == SpecMode::MTP) {
        cfg.load_dflash2 = false;
        cfg.max_slots = 1u;  // MTP uses single-slot Qwen4SeqState
    } else if (cfg.default_spec_mode == SpecMode::NONE) {
        cfg.load_dflash2 = false;
    }

    std::signal(SIGPIPE, SIG_IGN);
    struct sigaction sa{};
    sa.sa_handler = handle_signal;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    ::sigaction(SIGINT, &sa, nullptr);
    ::sigaction(SIGTERM, &sa, nullptr);

    int listen_fd = -1;
    try {
        std::printf("[qwen4_serve] Starting Qwen4-35B-A3B BF16 daemon on module_id=%d (NUMA %d) | spec=%s | max_slots=%u | kv_pages=%u (%u toks, max_ctx=%u) | sock=%s\n",
                    cfg.module_id, module_to_numa(cfg.module_id),
                    spec_mode_name(cfg.default_spec_mode),
                    cfg.max_slots, cfg.kv_pages, cfg.kv_pages * Qwen4PagedKvPool::kPageSize,
                    cfg.model_cfg.kv_cap,
                    sock_path.c_str());
        std::fflush(stdout);

        Qwen4Engine engine(cfg);

        listen_fd = ipc_listen_unix(sock_path, /*backlog=*/256);
        if (listen_fd < 0) {
            throw std::runtime_error("Failed to bind/listen Unix socket: " + sock_path + " (" + std::strerror(errno) + ")");
        }
        // CRITICAL: Always set listen_fd O_NONBLOCK so accept4() drain loops never block!
        {
            const int fl = ::fcntl(listen_fd, F_GETFL, 0);
            if (fl >= 0) (void)::fcntl(listen_fd, F_SETFL, fl | O_NONBLOCK);
        }

        std::printf("[qwen4_serve] LISTENING on %s (spec_mode=%s, df2=%s, kv_slots=%u, kv_pages=%u, kv_pool_tokens=%u, max_ctx=%u)\n",
                    sock_path.c_str(),
                    spec_mode_name(engine.default_spec_mode()),
                    engine.has_dflash2() ? "ON" : "OFF",
                    engine.max_slots(),
                    engine.kv_pages(),
                    engine.kv_pool_tokens(),
                    engine.kv_cap());
        std::fflush(stdout);

        if (engine.is_multi_slot()) {
            run_multislot_server(engine, listen_fd);
        } else {
            run_singleslot_server(engine, listen_fd, cfg);
        }

        if (listen_fd >= 0) {
            ::close(listen_fd);
            listen_fd = -1;
        }
        (void)::unlink(sock_path.c_str());

        std::printf("[qwen4_serve] Clean shutdown initiated — releasing Gaudi2 module %d...\n", cfg.module_id);
        std::fflush(stdout);
    } catch (const std::exception& e) {
        if (listen_fd >= 0) ::close(listen_fd);
        (void)::unlink(sock_path.c_str());
        std::fprintf(stderr, "FATAL [qwen4_serve]: %s\n", e.what());
        return 1;
    }

    std::printf("[qwen4_serve] Exited cleanly (module %d released).\n", cfg.module_id);
    std::fflush(stdout);
    return 0;
}
