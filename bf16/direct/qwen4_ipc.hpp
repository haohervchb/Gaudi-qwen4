// SPDX-License-Identifier: Apache-2.0
// Header-only C++20 binary IPC protocol over Unix domain socket for Qwen4-35B-A3B (BF16).
// All wire headers are packed little-endian structs matching Python `struct` formats byte-for-byte.
#pragma once

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include <poll.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

namespace qwen4_direct {

// ---- Protocol Constants ----
inline constexpr uint32_t kIpcMagic = 0x51574E34u;  // "QWN4"
inline constexpr uint32_t kIpcMaxPayloadBytes = 64u << 20;  // 64 MiB safety cap

enum IpcMsgType : uint32_t {
    MSG_PING     = 1u,   // empty -> daemon replies MSG_PONG with UTF-8 JSON metadata
    MSG_PONG     = 2u,   // UTF-8 JSON: {model_name, precision, spec_mode, max_ctx, kv_slots}
    MSG_GENERATE = 3u,   // GenerateHeader (44 B) + int32[n_prompt] + int32[n_stop]
    MSG_CANCEL   = 4u,   // empty; sent by gateway on client disconnect
    MSG_SHUTDOWN = 5u,   // empty; graceful daemon shutdown
    MSG_TOKENS   = 10u,  // TokensHeader (12 B) + int32[n_toks]
    MSG_DONE     = 11u,  // DonePayload (64 B)
};

enum IpcGenFlags : uint32_t {
    GEN_FLAG_NONE         = 0u,
    GEN_FLAG_GREEDY       = 1u << 0,  // bit0 = greedy argmax decoding
    GEN_FLAG_DISABLE_SPEC = 1u << 1,  // bit1 = force non-speculative decode (optional)
};

enum IpcFinishReason : uint32_t {
    FINISH_STOP      = 0u,
    FINISH_LENGTH    = 1u,
    FINISH_CANCELLED = 2u,
    FINISH_ERROR     = 3u,
};

// ---- Packed Wire Structs (Little-Endian, exact match to Python `struct`) ----
#pragma pack(push, 1)

// Frame header: Python `<3I` (12 bytes)
struct IpcFrameHeader {
    uint32_t magic       = kIpcMagic;
    uint32_t msg_type    = 0u;
    uint32_t payload_len = 0u;
};

// MSG_GENERATE header: Python `<4I5fQ` (44 bytes)
// Followed immediately on wire by:
//   int32_t prompt_ids[n_prompt]
//   int32_t stop_ids[n_stop]
struct IpcGenerateHeader {
    uint32_t n_prompt           = 0u;
    uint32_t max_tokens         = 0u;
    uint32_t n_stop             = 0u;
    uint32_t flags              = 0u;      // bit0 = greedy (GEN_FLAG_GREEDY)
    float    temperature        = 0.0f;
    float    top_p              = 0.95f;
    float    top_k              = 20.0f;   // top_k as float32 (`<4I5fQ`); <= 0 disables top_k
    float    presence_penalty   = 0.0f;
    float    repetition_penalty = 1.0f;
    uint64_t seed               = 42ull;
};

// MSG_TOKENS header: Python `<2If` (12 bytes)
// Followed immediately on wire by:
//   int32_t tok_ids[n_toks]
struct IpcTokensHeader {
    uint32_t n_toks  = 0u;
    uint32_t ver_r   = 1u;
    float    step_ms = 0.0f;
};

// MSG_DONE payload: Python `<8I4d` (64 bytes)
struct IpcDonePayload {
    uint32_t finish_reason     = FINISH_STOP;  // 0=stop, 1=length, 2=cancelled, 3=error
    uint32_t prompt_tokens     = 0u;
    uint32_t cached_tokens     = 0u;
    uint32_t completion_tokens = 0u;
    uint32_t spec_steps        = 0u;
    uint32_t spec_accepted     = 0u;
    uint32_t spec_proposed     = 0u;
    uint32_t reserved          = 0u;
    double   ttft_ms           = 0.0;
    double   decode_ms         = 0.0;
    double   total_ms          = 0.0;
    double   mean_accept_len   = 0.0;
};

#pragma pack(pop)

static_assert(sizeof(IpcFrameHeader) == 12u, "IpcFrameHeader must be 12 bytes (<3I)");
static_assert(sizeof(IpcGenerateHeader) == 44u, "IpcGenerateHeader must be 44 bytes (<4I5fQ)");
static_assert(sizeof(IpcTokensHeader) == 12u, "IpcTokensHeader must be 12 bytes (<2If)");
static_assert(sizeof(IpcDonePayload) == 64u, "IpcDonePayload must be 64 bytes (<8I4d)");

// ---- Convenient Unpacked Host Structs ----
struct IpcPongMetadata {
    std::string model_name = "Qwen4-35B-A3B";
    std::string precision  = "bf16";
    std::string spec_mode  = "dflash2";  // "dflash2" | "mtp" | "none"
    uint32_t    max_ctx    = 131072u;
    uint32_t    kv_slots   = 1u;
    bool        ready      = true;
};

struct IpcGenerateRequest {
    uint32_t max_tokens         = 256u;
    uint32_t flags              = 0u;
    float    temperature        = 0.0f;
    float    top_p              = 0.95f;
    int32_t  top_k              = 20;
    float    presence_penalty   = 0.0f;
    float    repetition_penalty = 1.0f;
    uint64_t seed               = 42ull;
    std::vector<int32_t> prompt_ids;
    std::vector<int32_t> stop_ids;

    bool is_greedy() const noexcept {
        return ((flags & GEN_FLAG_GREEDY) != 0u) || (temperature <= 1.0e-6f);
    }
};

struct IpcTokensMessage {
    uint32_t ver_r   = 1u;
    float    step_ms = 0.0f;
    std::vector<int32_t> tok_ids;
};

// ---- JSON Serialization Helper for MSG_PONG ----
inline std::string ipc_escape_json_string(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 4u);
    for (unsigned char c : s) {
        switch (c) {
            case '\"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

inline std::string ipc_format_pong_json(const IpcPongMetadata& meta) {
    std::ostringstream oss;
    oss << "{\"ready\":" << (meta.ready ? "true" : "false")
        << ",\"model_name\":\"" << ipc_escape_json_string(meta.model_name) << "\""
        << ",\"precision\":\"" << ipc_escape_json_string(meta.precision) << "\""
        << ",\"spec_mode\":\"" << ipc_escape_json_string(meta.spec_mode) << "\""
        << ",\"max_ctx\":" << meta.max_ctx
        << ",\"kv_slots\":" << meta.kv_slots
        << "}";
    return oss.str();
}

// ---- Payload Pack / Unpack Helpers (strictly UB-free via memcpy) ----
inline std::vector<uint8_t> ipc_pack_generate_payload(const IpcGenerateRequest& req) {
    IpcGenerateHeader hdr{};
    hdr.n_prompt           = static_cast<uint32_t>(req.prompt_ids.size());
    hdr.max_tokens         = req.max_tokens;
    hdr.n_stop             = static_cast<uint32_t>(req.stop_ids.size());
    hdr.flags              = req.flags;
    hdr.temperature        = req.temperature;
    hdr.top_p              = req.top_p;
    hdr.top_k              = static_cast<float>(req.top_k);
    hdr.presence_penalty   = req.presence_penalty;
    hdr.repetition_penalty = req.repetition_penalty;
    hdr.seed               = req.seed;

    const size_t prompt_bytes = req.prompt_ids.size() * sizeof(int32_t);
    const size_t stop_bytes   = req.stop_ids.size() * sizeof(int32_t);
    std::vector<uint8_t> buf(sizeof(IpcGenerateHeader) + prompt_bytes + stop_bytes);
    std::memcpy(buf.data(), &hdr, sizeof(hdr));
    if (prompt_bytes > 0u) {
        std::memcpy(buf.data() + sizeof(hdr), req.prompt_ids.data(), prompt_bytes);
    }
    if (stop_bytes > 0u) {
        std::memcpy(buf.data() + sizeof(hdr) + prompt_bytes, req.stop_ids.data(), stop_bytes);
    }
    return buf;
}

inline bool ipc_unpack_generate_payload(std::span<const uint8_t> payload, IpcGenerateRequest& out) {
    if (payload.size() < sizeof(IpcGenerateHeader)) return false;
    IpcGenerateHeader hdr{};
    std::memcpy(&hdr, payload.data(), sizeof(hdr));

    const uint64_t n_prompt = hdr.n_prompt;
    const uint64_t n_stop   = hdr.n_stop;
    const uint64_t expected = sizeof(IpcGenerateHeader) + (n_prompt + n_stop) * sizeof(int32_t);
    if (payload.size() != expected) return false;

    out.max_tokens         = hdr.max_tokens;
    out.flags              = hdr.flags;
    out.temperature        = hdr.temperature;
    out.top_p              = hdr.top_p;
    out.top_k              = (hdr.top_k > 0.0f) ? static_cast<int32_t>(hdr.top_k + 0.5f) : 0;
    out.presence_penalty   = hdr.presence_penalty;
    out.repetition_penalty = hdr.repetition_penalty;
    out.seed               = hdr.seed;

    out.prompt_ids.resize(static_cast<size_t>(n_prompt));
    if (n_prompt > 0u) {
        std::memcpy(out.prompt_ids.data(), payload.data() + sizeof(hdr), n_prompt * sizeof(int32_t));
    }
    out.stop_ids.resize(static_cast<size_t>(n_stop));
    if (n_stop > 0u) {
        std::memcpy(out.stop_ids.data(),
                    payload.data() + sizeof(hdr) + n_prompt * sizeof(int32_t),
                    n_stop * sizeof(int32_t));
    }
    return true;
}

inline std::vector<uint8_t> ipc_pack_tokens_payload(std::span<const int32_t> tok_ids,
                                                    uint32_t ver_r,
                                                    float step_ms) {
    IpcTokensHeader hdr{};
    hdr.n_toks  = static_cast<uint32_t>(tok_ids.size());
    hdr.ver_r   = ver_r;
    hdr.step_ms = step_ms;

    const size_t tok_bytes = tok_ids.size() * sizeof(int32_t);
    std::vector<uint8_t> buf(sizeof(hdr) + tok_bytes);
    std::memcpy(buf.data(), &hdr, sizeof(hdr));
    if (tok_bytes > 0u) {
        std::memcpy(buf.data() + sizeof(hdr), tok_ids.data(), tok_bytes);
    }
    return buf;
}

inline bool ipc_unpack_tokens_payload(std::span<const uint8_t> payload, IpcTokensMessage& out) {
    if (payload.size() < sizeof(IpcTokensHeader)) return false;
    IpcTokensHeader hdr{};
    std::memcpy(&hdr, payload.data(), sizeof(hdr));

    const uint64_t expected = sizeof(IpcTokensHeader) + uint64_t(hdr.n_toks) * sizeof(int32_t);
    if (payload.size() != expected) return false;

    out.ver_r   = hdr.ver_r;
    out.step_ms = hdr.step_ms;
    out.tok_ids.resize(hdr.n_toks);
    if (hdr.n_toks > 0u) {
        std::memcpy(out.tok_ids.data(), payload.data() + sizeof(hdr), size_t(hdr.n_toks) * sizeof(int32_t));
    }
    return true;
}

inline bool ipc_unpack_done_payload(std::span<const uint8_t> payload, IpcDonePayload& out) {
    if (payload.size() < sizeof(IpcDonePayload)) return false;
    std::memcpy(&out, payload.data(), sizeof(out));
    return true;
}

// ---- Low-Level Socket I/O & Framing Helpers ----
inline bool ipc_send_all(int fd, const void* buf, size_t n) noexcept {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    while (n > 0u) {
        const ssize_t w = ::send(fd, p, n, MSG_NOSIGNAL);
        if (w <= 0) {
            if (w < 0 && errno == EINTR) continue;
            return false;
        }
        p += static_cast<size_t>(w);
        n -= static_cast<size_t>(w);
    }
    return true;
}

inline bool ipc_recv_all(int fd, void* buf, size_t n) noexcept {
    uint8_t* p = static_cast<uint8_t*>(buf);
    while (n > 0u) {
        const ssize_t r = ::recv(fd, p, n, 0);
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            return false;
        }
        p += static_cast<size_t>(r);
        n -= static_cast<size_t>(r);
    }
    return true;
}

inline bool ipc_send_frame(int fd, uint32_t msg_type, const void* payload = nullptr, uint32_t len = 0u) noexcept {
    IpcFrameHeader hdr{kIpcMagic, msg_type, len};
    if (!ipc_send_all(fd, &hdr, sizeof(hdr))) return false;
    if (len > 0u && payload != nullptr && !ipc_send_all(fd, payload, len)) return false;
    return true;
}

inline bool ipc_send_frame(int fd, uint32_t msg_type, std::span<const uint8_t> payload) noexcept {
    if (payload.size() > std::numeric_limits<uint32_t>::max()) return false;
    return ipc_send_frame(fd, msg_type, payload.data(), static_cast<uint32_t>(payload.size()));
}

inline bool ipc_send_frame(int fd, uint32_t msg_type, std::string_view payload) noexcept {
    if (payload.size() > std::numeric_limits<uint32_t>::max()) return false;
    return ipc_send_frame(fd, msg_type, payload.data(), static_cast<uint32_t>(payload.size()));
}

inline bool ipc_recv_frame(int fd, uint32_t& out_type, std::vector<uint8_t>& out_payload) {
    IpcFrameHeader hdr{};
    if (!ipc_recv_all(fd, &hdr, sizeof(hdr))) return false;
    if (hdr.magic != kIpcMagic || hdr.payload_len > kIpcMaxPayloadBytes) return false;
    out_type = hdr.msg_type;
    out_payload.resize(hdr.payload_len);
    if (hdr.payload_len > 0u && !ipc_recv_all(fd, out_payload.data(), hdr.payload_len)) return false;
    return true;
}

// ---- High-Level Typed Frame Senders ----
inline bool ipc_send_ping(int fd) noexcept {
    return ipc_send_frame(fd, MSG_PING, nullptr, 0u);
}

inline bool ipc_send_pong_json(int fd, std::string_view json_str) noexcept {
    return ipc_send_frame(fd, MSG_PONG, json_str);
}

inline bool ipc_send_pong(int fd, const IpcPongMetadata& meta) {
    const std::string json_str = ipc_format_pong_json(meta);
    return ipc_send_pong_json(fd, json_str);
}

inline bool ipc_send_generate(int fd, const IpcGenerateRequest& req) {
    const std::vector<uint8_t> payload = ipc_pack_generate_payload(req);
    return ipc_send_frame(fd, MSG_GENERATE, payload);
}

inline bool ipc_send_cancel(int fd) noexcept {
    return ipc_send_frame(fd, MSG_CANCEL, nullptr, 0u);
}

inline bool ipc_send_tokens(int fd, std::span<const int32_t> tok_ids, uint32_t ver_r, float step_ms) {
    const std::vector<uint8_t> payload = ipc_pack_tokens_payload(tok_ids, ver_r, step_ms);
    return ipc_send_frame(fd, MSG_TOKENS, payload);
}

inline bool ipc_send_done(int fd, const IpcDonePayload& done) noexcept {
    return ipc_send_frame(fd, MSG_DONE, &done, static_cast<uint32_t>(sizeof(done)));
}

// Non-blocking check whether client sent MSG_CANCEL or closed its socket.
// If MSG_CANCEL is waiting, consumes the frame and returns true.
inline bool ipc_check_client_cancelled(int client_fd) {
    if (client_fd < 0) return false;
    struct pollfd pfd{};
    pfd.fd     = client_fd;
    pfd.events = POLLIN | POLLERR | POLLHUP;
    const int rc = ::poll(&pfd, 1, 0);
    if (rc <= 0) return false;
    if ((pfd.revents & (POLLERR | POLLHUP)) != 0) return true;
    if ((pfd.revents & POLLIN) != 0) {
        IpcFrameHeader hdr{};
        const ssize_t r = ::recv(client_fd, &hdr, sizeof(hdr), MSG_PEEK | MSG_DONTWAIT);
        if (r == 0) return true;  // clean EOF
        if (r == static_cast<ssize_t>(sizeof(hdr)) && hdr.magic == kIpcMagic && hdr.msg_type == MSG_CANCEL) {
            uint32_t t = 0u;
            std::vector<uint8_t> tmp;
            (void)ipc_recv_frame(client_fd, t, tmp);
            return true;
        }
    }
    return false;
}

// ---- Unix Domain Socket Setup Helpers ----
inline int ipc_listen_unix(const std::string& sock_path, int backlog = 64) noexcept {
    if (sock_path.empty() || sock_path.size() >= sizeof(sockaddr_un::sun_path)) return -1;
    (void)::unlink(sock_path.c_str());
    const int fd = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0) return -1;

    struct sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    std::memcpy(addr.sun_path, sock_path.c_str(), sock_path.size() + 1u);
    if (::bind(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
        ::close(fd);
        return -1;
    }
    if (::listen(fd, backlog) != 0) {
        ::close(fd);
        (void)::unlink(sock_path.c_str());
        return -1;
    }
    return fd;
}

inline int ipc_connect_unix(const std::string& sock_path) noexcept {
    if (sock_path.empty() || sock_path.size() >= sizeof(sockaddr_un::sun_path)) return -1;
    const int fd = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0) return -1;

    struct sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    std::memcpy(addr.sun_path, sock_path.c_str(), sock_path.size() + 1u);
    if (::connect(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
        ::close(fd);
        return -1;
    }
    return fd;
}

}  // namespace qwen4_direct
