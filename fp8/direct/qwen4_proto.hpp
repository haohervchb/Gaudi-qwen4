// SPDX-License-Identifier: Apache-2.0
// Shared Unix-Domain Socket Binary Framing Protocol for 1-GPU Direct-SCAL Qwen4-35B-A3B-FP8 Server (`qwen4_serve`)
// and PyTorch-Free HTTP/SSE Gateway (`qwen4/gateway/qwen4_gateway.py`).
//
// Wire Format (little-endian, strictly packed, zero implicit padding):
//   Frame Header (12 bytes, Python "<3I"):
//     [0..3]   uint32 magic       = 0x51573431 ("QW41")
//     [4..7]   uint32 msg_type    (MsgType)
//     [8..11]  uint32 payload_len (bytes following header)
//
//   MSG_PING     (1):  0 bytes
//   MSG_PONG     (2):  UTF-8 JSON telemetry payload:
//                      {model, spec_mode, ctx_cap, active_slots, prefill_tps, decode_tps, mean_al, hbm_used_mb}
//   MSG_GENERATE (3):  GenerateHeader (56 bytes, Python "<Q4I2fi3fQ")
//                      + int32 prompt_ids[n_prompt]
//                      + int32 stop_ids[n_stop]
//   MSG_CANCEL   (4):  uint64 req_id (8 bytes, Python "<Q")
//   MSG_SHUTDOWN (5):  0 bytes
//   MSG_TOKENS   (10): TokensHeader (20 bytes, Python "<Q2If")
//                      + int32 token_ids[n_tokens]
//   MSG_DONE     (11): DoneHeader (36 bytes, Python "<Q3I3fI")
//                      + char err_msg[err_len] (UTF-8, not NUL-terminated)
#ifndef QWEN4_DIRECT_QWEN4_PROTO_HPP
#define QWEN4_DIRECT_QWEN4_PROTO_HPP

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <poll.h>
#include <span>
#include <string>
#include <string_view>
#include <sys/socket.h>
#include <vector>

namespace qwen4_direct {

static constexpr uint32_t kProtoMagic         = 0x51573431u;  // "QW41"
static constexpr uint32_t kMaxProtoPayloadLen = 32u << 20;    // 32 MiB safety cap (~8M prompt tokens)

// Exact Qwen4-35B-A3B-FP8 control token IDs (verified from tokenizer_config.json)
static constexpr int32_t kTokEndOfText = 248044;  // <|endoftext|>
static constexpr int32_t kTokImStart   = 248045;  // <|im_start|>
static constexpr int32_t kTokImEnd     = 248046;  // <|im_end|>
static constexpr int32_t kTokToolOpen  = 248058;  // <tool_call>
static constexpr int32_t kTokToolClose = 248059;  // </tool_call>
static constexpr int32_t kTokThinkOpen = 248068;  // <think>
static constexpr int32_t kTokThinkClose= 248069;  // </think>

enum MsgType : uint32_t {
    MSG_PING     = 1u,
    MSG_PONG     = 2u,
    MSG_GENERATE = 3u,
    MSG_CANCEL   = 4u,
    MSG_SHUTDOWN = 5u,
    MSG_TOKENS   = 10u,
    MSG_DONE     = 11u,
};

enum FinishReason : uint32_t {
    FINISH_STOP   = 0u,
    FINISH_LENGTH = 1u,
    FINISH_CANCEL = 2u,
    FINISH_ERROR  = 3u,
};

enum GenerateFlags : uint32_t {
    GEN_FLAG_NONE       = 0u,
    GEN_FLAG_IGNORE_EOS = 1u << 0,
};

// ---- Packed Wire Headers ----

struct __attribute__((packed)) FrameHeader {
    uint32_t magic       = kProtoMagic;
    uint32_t msg_type    = 0u;
    uint32_t payload_len = 0u;
};
static_assert(sizeof(FrameHeader) == 12u, "FrameHeader must be exactly 12 bytes (<3I)");

struct __attribute__((packed)) GenerateHeader {
    uint64_t req_id             = 0ull;
    uint32_t max_tokens         = 0u;
    uint32_t n_prompt           = 0u;
    uint32_t n_stop             = 0u;
    uint32_t flags              = 0u;    // bit 0 = ignore_eos
    float    temperature        = 1.0f;
    float    top_p              = 0.95f;
    int32_t  top_k              = 20;
    float    min_p              = 0.0f;
    float    presence_penalty   = 0.0f;
    float    repetition_penalty = 1.0f;
    uint64_t seed               = 0ull;
};
static_assert(sizeof(GenerateHeader) == 56u, "GenerateHeader must be exactly 56 bytes (<Q4I2fi3fQ)");

struct __attribute__((packed)) CancelPayload {
    uint64_t req_id = 0ull;
};
static_assert(sizeof(CancelPayload) == 8u, "CancelPayload must be exactly 8 bytes (<Q)");

struct __attribute__((packed)) TokensHeader {
    uint64_t req_id       = 0ull;
    uint32_t n_tokens     = 0u;
    uint32_t step_drafted = 0u;
    float    step_ms      = 0.0f;
};
static_assert(sizeof(TokensHeader) == 20u, "TokensHeader must be exactly 20 bytes (<Q2If)");

struct __attribute__((packed)) DoneHeader {
    uint64_t req_id            = 0ull;
    uint32_t finish_reason     = FINISH_STOP;
    uint32_t prompt_tokens     = 0u;
    uint32_t completion_tokens = 0u;
    float    ttft_ms           = 0.0f;
    float    decode_ms         = 0.0f;
    float    mean_al           = 1.0f;
    uint32_t err_len           = 0u;
};
static_assert(sizeof(DoneHeader) == 36u, "DoneHeader must be exactly 36 bytes (<Q3I3fI)");

// ---- Decoded High-Level Messages ----

struct GenerateRequest {
    uint64_t req_id             = 0ull;
    uint32_t max_tokens         = 256u;
    uint32_t flags              = GEN_FLAG_NONE;
    float    temperature        = 1.0f;
    float    top_p              = 0.95f;
    int32_t  top_k              = 20;
    float    min_p              = 0.0f;
    float    presence_penalty   = 0.0f;
    float    repetition_penalty = 1.0f;
    uint64_t seed               = 0ull;
    std::vector<int32_t> prompt_ids;
    std::vector<int32_t> stop_ids;

    bool ignore_eos() const noexcept { return (flags & GEN_FLAG_IGNORE_EOS) != 0u; }
};

struct TokensMessage {
    uint64_t req_id       = 0ull;
    uint32_t step_drafted = 0u;
    float    step_ms      = 0.0f;
    std::vector<int32_t> token_ids;
};

struct DoneMessage {
    uint64_t req_id            = 0ull;
    uint32_t finish_reason     = FINISH_STOP;
    uint32_t prompt_tokens     = 0u;
    uint32_t completion_tokens = 0u;
    float    ttft_ms           = 0.0f;
    float    decode_ms         = 0.0f;
    float    mean_al           = 1.0f;
    std::string err_msg;
};

// ---- Pure-CPU Payload Serialization / Deserialization ----

inline std::vector<uint8_t> encode_generate(const GenerateRequest& req) {
    GenerateHeader hdr{};
    hdr.req_id             = req.req_id;
    hdr.max_tokens         = req.max_tokens;
    hdr.n_prompt           = static_cast<uint32_t>(req.prompt_ids.size());
    hdr.n_stop             = static_cast<uint32_t>(req.stop_ids.size());
    hdr.flags              = req.flags;
    hdr.temperature        = req.temperature;
    hdr.top_p              = req.top_p;
    hdr.top_k              = req.top_k;
    hdr.min_p              = req.min_p;
    hdr.presence_penalty   = req.presence_penalty;
    hdr.repetition_penalty = req.repetition_penalty;
    hdr.seed               = req.seed;

    const size_t prompt_bytes = req.prompt_ids.size() * sizeof(int32_t);
    const size_t stop_bytes   = req.stop_ids.size() * sizeof(int32_t);
    std::vector<uint8_t> out(sizeof(GenerateHeader) + prompt_bytes + stop_bytes);
    std::memcpy(out.data(), &hdr, sizeof(GenerateHeader));
    if (prompt_bytes > 0u) {
        std::memcpy(out.data() + sizeof(GenerateHeader), req.prompt_ids.data(), prompt_bytes);
    }
    if (stop_bytes > 0u) {
        std::memcpy(out.data() + sizeof(GenerateHeader) + prompt_bytes, req.stop_ids.data(), stop_bytes);
    }
    return out;
}

inline bool decode_generate(std::span<const uint8_t> payload, GenerateRequest& out) {
    if (payload.size() < sizeof(GenerateHeader)) return false;
    GenerateHeader hdr{};
    std::memcpy(&hdr, payload.data(), sizeof(GenerateHeader));
    const uint64_t need = uint64_t(sizeof(GenerateHeader))
                        + uint64_t(hdr.n_prompt) * sizeof(int32_t)
                        + uint64_t(hdr.n_stop) * sizeof(int32_t);
    if (payload.size() != need) return false;

    out.req_id             = hdr.req_id;
    out.max_tokens         = hdr.max_tokens;
    out.flags              = hdr.flags;
    out.temperature        = hdr.temperature;
    out.top_p              = hdr.top_p;
    out.top_k              = hdr.top_k;
    out.min_p              = hdr.min_p;
    out.presence_penalty   = hdr.presence_penalty;
    out.repetition_penalty = hdr.repetition_penalty;
    out.seed               = hdr.seed;

    out.prompt_ids.resize(hdr.n_prompt);
    if (hdr.n_prompt > 0u) {
        std::memcpy(out.prompt_ids.data(), payload.data() + sizeof(GenerateHeader),
                    size_t(hdr.n_prompt) * sizeof(int32_t));
    }
    out.stop_ids.resize(hdr.n_stop);
    if (hdr.n_stop > 0u) {
        std::memcpy(out.stop_ids.data(),
                    payload.data() + sizeof(GenerateHeader) + size_t(hdr.n_prompt) * sizeof(int32_t),
                    size_t(hdr.n_stop) * sizeof(int32_t));
    }
    return true;
}

inline std::vector<uint8_t> encode_cancel(uint64_t req_id) {
    CancelPayload p{req_id};
    std::vector<uint8_t> out(sizeof(CancelPayload));
    std::memcpy(out.data(), &p, sizeof(CancelPayload));
    return out;
}

inline bool decode_cancel(std::span<const uint8_t> payload, uint64_t& out_req_id) {
    if (payload.size() != sizeof(CancelPayload)) return false;
    CancelPayload p{};
    std::memcpy(&p, payload.data(), sizeof(CancelPayload));
    out_req_id = p.req_id;
    return true;
}

inline std::vector<uint8_t> encode_tokens(uint64_t req_id,
                                          std::span<const int32_t> token_ids,
                                          uint32_t step_drafted,
                                          float step_ms) {
    TokensHeader hdr{};
    hdr.req_id       = req_id;
    hdr.n_tokens     = static_cast<uint32_t>(token_ids.size());
    hdr.step_drafted = step_drafted;
    hdr.step_ms      = step_ms;

    const size_t tok_bytes = token_ids.size() * sizeof(int32_t);
    std::vector<uint8_t> out(sizeof(TokensHeader) + tok_bytes);
    std::memcpy(out.data(), &hdr, sizeof(TokensHeader));
    if (tok_bytes > 0u) {
        std::memcpy(out.data() + sizeof(TokensHeader), token_ids.data(), tok_bytes);
    }
    return out;
}

inline bool decode_tokens(std::span<const uint8_t> payload, TokensMessage& out) {
    if (payload.size() < sizeof(TokensHeader)) return false;
    TokensHeader hdr{};
    std::memcpy(&hdr, payload.data(), sizeof(TokensHeader));
    const uint64_t need = uint64_t(sizeof(TokensHeader)) + uint64_t(hdr.n_tokens) * sizeof(int32_t);
    if (payload.size() != need) return false;

    out.req_id       = hdr.req_id;
    out.step_drafted = hdr.step_drafted;
    out.step_ms      = hdr.step_ms;
    out.token_ids.resize(hdr.n_tokens);
    if (hdr.n_tokens > 0u) {
        std::memcpy(out.token_ids.data(), payload.data() + sizeof(TokensHeader),
                    size_t(hdr.n_tokens) * sizeof(int32_t));
    }
    return true;
}

inline std::vector<uint8_t> encode_done(const DoneMessage& msg) {
    DoneHeader hdr{};
    hdr.req_id            = msg.req_id;
    hdr.finish_reason     = msg.finish_reason;
    hdr.prompt_tokens     = msg.prompt_tokens;
    hdr.completion_tokens = msg.completion_tokens;
    hdr.ttft_ms           = msg.ttft_ms;
    hdr.decode_ms         = msg.decode_ms;
    hdr.mean_al           = msg.mean_al;
    hdr.err_len           = static_cast<uint32_t>(msg.err_msg.size());

    std::vector<uint8_t> out(sizeof(DoneHeader) + msg.err_msg.size());
    std::memcpy(out.data(), &hdr, sizeof(DoneHeader));
    if (!msg.err_msg.empty()) {
        std::memcpy(out.data() + sizeof(DoneHeader), msg.err_msg.data(), msg.err_msg.size());
    }
    return out;
}

inline bool decode_done(std::span<const uint8_t> payload, DoneMessage& out) {
    if (payload.size() < sizeof(DoneHeader)) return false;
    DoneHeader hdr{};
    std::memcpy(&hdr, payload.data(), sizeof(DoneHeader));
    const uint64_t need = uint64_t(sizeof(DoneHeader)) + uint64_t(hdr.err_len);
    if (payload.size() != need) return false;

    out.req_id            = hdr.req_id;
    out.finish_reason     = hdr.finish_reason;
    out.prompt_tokens     = hdr.prompt_tokens;
    out.completion_tokens = hdr.completion_tokens;
    out.ttft_ms           = hdr.ttft_ms;
    out.decode_ms         = hdr.decode_ms;
    out.mean_al           = hdr.mean_al;
    out.err_msg.assign(reinterpret_cast<const char*>(payload.data() + sizeof(DoneHeader)), hdr.err_len);
    return true;
}

// ---- Blocking / Non-Blocking POSIX Socket Framing Helpers ----

inline bool proto_send_all(int fd, const void* buf, size_t n) {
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

inline bool proto_recv_all(int fd, void* buf, size_t n) {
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

inline bool proto_send_frame(int fd, uint32_t msg_type, const void* payload = nullptr, uint32_t len = 0u) {
    FrameHeader hdr{kProtoMagic, msg_type, len};
    if (!proto_send_all(fd, &hdr, sizeof(hdr))) return false;
    if (len > 0u && payload != nullptr && !proto_send_all(fd, payload, len)) return false;
    return true;
}

inline bool proto_send_frame(int fd, uint32_t msg_type, std::span<const uint8_t> payload) {
    return proto_send_frame(fd, msg_type, payload.data(), static_cast<uint32_t>(payload.size()));
}

inline bool proto_send_pong_json(int fd, std::string_view json_utf8) {
    return proto_send_frame(fd, MSG_PONG, json_utf8.data(), static_cast<uint32_t>(json_utf8.size()));
}

inline bool proto_send_tokens(int fd,
                              uint64_t req_id,
                              std::span<const int32_t> token_ids,
                              uint32_t step_drafted,
                              float step_ms) {
    const auto buf = encode_tokens(req_id, token_ids, step_drafted, step_ms);
    return proto_send_frame(fd, MSG_TOKENS, buf);
}

inline bool proto_send_done(int fd, const DoneMessage& msg) {
    const auto buf = encode_done(msg);
    return proto_send_frame(fd, MSG_DONE, buf);
}

inline bool proto_recv_frame(int fd, uint32_t& out_type, std::vector<uint8_t>& out_payload) {
    FrameHeader hdr{};
    if (!proto_recv_all(fd, &hdr, sizeof(hdr))) return false;
    if (hdr.magic != kProtoMagic || hdr.payload_len > kMaxProtoPayloadLen) return false;
    out_type = hdr.msg_type;
    out_payload.resize(hdr.payload_len);
    if (hdr.payload_len > 0u && !proto_recv_all(fd, out_payload.data(), hdr.payload_len)) return false;
    return true;
}

// Non-blocking poll for client disconnect or MSG_CANCEL on an active generation socket.
// If MSG_CANCEL is received and `out_cancel_req_id` is non-null, writes the cancelled req_id.
inline bool proto_check_cancelled(int client_fd, uint64_t* out_cancel_req_id = nullptr) {
    if (client_fd < 0) return false;
    struct pollfd pfd{};
    pfd.fd = client_fd;
    pfd.events = POLLIN | POLLERR | POLLHUP;
    const int rc = ::poll(&pfd, 1, 0);
    if (rc <= 0) return false;
    if ((pfd.revents & (POLLERR | POLLHUP)) != 0) return true;
    if ((pfd.revents & POLLIN) != 0) {
        FrameHeader hdr{};
        const ssize_t r = ::recv(client_fd, &hdr, sizeof(hdr), MSG_PEEK | MSG_DONTWAIT);
        if (r == 0) return true;  // clean EOF
        if (r == static_cast<ssize_t>(sizeof(hdr)) && hdr.magic == kProtoMagic && hdr.msg_type == MSG_CANCEL) {
            uint32_t mt = 0u;
            std::vector<uint8_t> tmp;
            if (proto_recv_frame(client_fd, mt, tmp)) {
                uint64_t cid = 0ull;
                if (decode_cancel(tmp, cid) && out_cancel_req_id != nullptr) {
                    *out_cancel_req_id = cid;
                }
            }
            return true;
        }
    }
    return false;
}

}  // namespace qwen4_direct

#endif  // QWEN4_DIRECT_QWEN4_PROTO_HPP
