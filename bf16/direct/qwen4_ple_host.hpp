// SPDX-License-Identifier: Apache-2.0
// Header-only zero-copy host PLE (Per-Layer Embedding) n-gram lookup table for Qwen4-35B-A3B.
//
// Reads `ple_mmap_manifest.json`, mmap()s the 11 underlying HuggingFace safetensors files
// (MAP_SHARED, PROT_READ) that contain the 128 BF16 `ngram_embedding.shard_{0..127}.weight`
// tables (40.96 GB total, zero disk duplication!), and exposes EOS-aware bigram/trigram XOR
// hashing + 16x128 BF16 row gathering matching PyTorch `Qwen4ExpTextNGramEmbedding` bit-for-bit.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <utility>
#include <variant>
#include <vector>

namespace qwen4_bf16 {

// Streaming per-sequence PLE token history: holds the last 2 raw token IDs
// (`prev2[0] = t_{i-2}`, `prev2[1] = t_{i-1}`), initialized to `{eos_token_id, eos_token_id}`.
// Matches PyTorch `Qwen4ExpTextNGramEmbedding` `conv_states[2]` (context_len = 2).
struct PleSeqState {
    int64_t prev2[2] = {248044, 248044};

    void reset(int64_t eos_token_id = 248044) noexcept {
        prev2[0] = eos_token_id;
        prev2[1] = eos_token_id;
    }
};

namespace ple_detail {

struct JsonVal {
    using Object = std::map<std::string, JsonVal>;
    using Array = std::vector<JsonVal>;
    std::variant<std::nullptr_t, bool, int64_t, double, std::string, Array, Object> v = nullptr;

    bool is_string() const { return std::holds_alternative<std::string>(v); }
    bool is_array() const { return std::holds_alternative<Array>(v); }
    bool is_object() const { return std::holds_alternative<Object>(v); }
    bool is_int() const { return std::holds_alternative<int64_t>(v); }

    const std::string& as_str() const { return std::get<std::string>(v); }
    const Array& as_arr() const { return std::get<Array>(v); }
    const Object& as_obj() const { return std::get<Object>(v); }

    int64_t as_i64() const {
        if (const auto* p = std::get_if<int64_t>(&v)) return *p;
        if (const auto* d = std::get_if<double>(&v)) return static_cast<int64_t>(*d);
        throw std::runtime_error("qwen4_ple_host: expected integer in manifest JSON");
    }

    const JsonVal& require(const std::string& key) const {
        if (!is_object()) {
            throw std::runtime_error("qwen4_ple_host: expected JSON object while looking up '" + key + "'");
        }
        const auto& obj = as_obj();
        auto it = obj.find(key);
        if (it == obj.end()) {
            throw std::runtime_error("qwen4_ple_host: missing required JSON key '" + key + "'");
        }
        return it->second;
    }
};

class JsonParser {
public:
    JsonParser(const char* data, size_t len) : p_(data), end_(data + len) {}

    JsonVal parse() {
        skip_ws();
        JsonVal val = parse_value();
        skip_ws();
        if (p_ != end_) {
            throw std::runtime_error("qwen4_ple_host: trailing bytes after manifest JSON");
        }
        return val;
    }

private:
    const char* p_;
    const char* end_;

    void skip_ws() {
        while (p_ < end_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\n' || *p_ == '\r')) ++p_;
    }

    char peek() const {
        if (p_ >= end_) throw std::runtime_error("qwen4_ple_host: unexpected EOF in manifest JSON");
        return *p_;
    }

    char take() {
        char c = peek();
        ++p_;
        return c;
    }

    JsonVal parse_value() {
        skip_ws();
        const char c = peek();
        if (c == '{') return parse_object();
        if (c == '[') return parse_array();
        if (c == '"') return JsonVal{parse_string()};
        if (c == 't' || c == 'f') return parse_bool();
        if (c == 'n') return parse_null();
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number();
        throw std::runtime_error(std::string("qwen4_ple_host: unexpected JSON token '") + c + "'");
    }

    JsonVal parse_object() {
        take();
        JsonVal::Object obj;
        skip_ws();
        if (peek() == '}') {
            take();
            return JsonVal{std::move(obj)};
        }
        while (true) {
            skip_ws();
            if (peek() != '"') throw std::runtime_error("qwen4_ple_host: expected string key in JSON object");
            std::string key = parse_string();
            skip_ws();
            if (take() != ':') throw std::runtime_error("qwen4_ple_host: expected ':' in JSON object");
            JsonVal val = parse_value();
            obj.emplace(std::move(key), std::move(val));
            skip_ws();
            const char sep = take();
            if (sep == '}') break;
            if (sep != ',') throw std::runtime_error("qwen4_ple_host: expected ',' or '}' in JSON object");
        }
        return JsonVal{std::move(obj)};
    }

    JsonVal parse_array() {
        take();
        JsonVal::Array arr;
        skip_ws();
        if (peek() == ']') {
            take();
            return JsonVal{std::move(arr)};
        }
        while (true) {
            arr.push_back(parse_value());
            skip_ws();
            const char sep = take();
            if (sep == ']') break;
            if (sep != ',') throw std::runtime_error("qwen4_ple_host: expected ',' or ']' in JSON array");
        }
        return JsonVal{std::move(arr)};
    }

    std::string parse_string() {
        if (take() != '"') throw std::runtime_error("qwen4_ple_host: expected '\"'");
        std::string out;
        while (p_ < end_) {
            const char c = *p_++;
            if (c == '"') return out;
            if (c != '\\') {
                out.push_back(c);
                continue;
            }
            if (p_ >= end_) throw std::runtime_error("qwen4_ple_host: truncated escape in JSON string");
            const char e = *p_++;
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    if (end_ - p_ < 4) throw std::runtime_error("qwen4_ple_host: truncated \\u escape");
                    uint32_t cp = 0;
                    for (int i = 0; i < 4; ++i) {
                        const char h = *p_++;
                        cp <<= 4;
                        if (h >= '0' && h <= '9') cp |= uint32_t(h - '0');
                        else if (h >= 'a' && h <= 'f') cp |= uint32_t(h - 'a' + 10);
                        else if (h >= 'A' && h <= 'F') cp |= uint32_t(h - 'A' + 10);
                        else throw std::runtime_error("qwen4_ple_host: invalid hex in \\u escape");
                    }
                    if (cp < 0x80) {
                        out.push_back(static_cast<char>(cp));
                    } else if (cp < 0x800) {
                        out.push_back(static_cast<char>(0xc0 | (cp >> 6)));
                        out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
                    } else {
                        out.push_back(static_cast<char>(0xe0 | (cp >> 12)));
                        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f)));
                        out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
                    }
                    break;
                }
                default:
                    throw std::runtime_error(std::string("qwen4_ple_host: unsupported JSON escape \\") + e);
            }
        }
        throw std::runtime_error("qwen4_ple_host: unterminated JSON string");
    }

    JsonVal parse_bool() {
        if (end_ - p_ >= 4 && std::memcmp(p_, "true", 4) == 0) {
            p_ += 4;
            return JsonVal{true};
        }
        if (end_ - p_ >= 5 && std::memcmp(p_, "false", 5) == 0) {
            p_ += 5;
            return JsonVal{false};
        }
        throw std::runtime_error("qwen4_ple_host: invalid boolean literal");
    }

    JsonVal parse_null() {
        if (end_ - p_ >= 4 && std::memcmp(p_, "null", 4) == 0) {
            p_ += 4;
            return JsonVal{nullptr};
        }
        throw std::runtime_error("qwen4_ple_host: invalid null literal");
    }

    JsonVal parse_number() {
        const char* start = p_;
        if (*p_ == '-') ++p_;
        bool is_float = false;
        while (p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_;
        if (p_ < end_ && *p_ == '.') {
            is_float = true;
            ++p_;
            while (p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_;
        }
        if (p_ < end_ && (*p_ == 'e' || *p_ == 'E')) {
            is_float = true;
            ++p_;
            if (p_ < end_ && (*p_ == '+' || *p_ == '-')) ++p_;
            while (p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_;
        }
        std::string s(start, static_cast<size_t>(p_ - start));
        if (is_float) return JsonVal{std::stod(s)};
        return JsonVal{static_cast<int64_t>(std::stoll(s))};
    }
};

}  // namespace ple_detail

class Qwen4PleHostTable {
public:
    static constexpr int kNumShards = 128;
    static constexpr int kNgramSize = 3;
    static constexpr int kHeadsPerNgram = 8;
    static constexpr int kNgramHeads = (kNgramSize - 1) * kHeadsPerNgram;  // 16
    static constexpr int kHeadDim = 128;
    static constexpr int kEmbedDim = kNgramHeads * kHeadDim;  // 2048
    static constexpr size_t kRowBytes = static_cast<size_t>(kHeadDim) * sizeof(uint16_t);  // 256 B

    Qwen4PleHostTable() = default;

    explicit Qwen4PleHostTable(const std::string& manifest_path, bool random_hint = true) {
        load(manifest_path, random_hint);
    }

    ~Qwen4PleHostTable() { close(); }

    Qwen4PleHostTable(const Qwen4PleHostTable&) = delete;
    Qwen4PleHostTable& operator=(const Qwen4PleHostTable&) = delete;

    Qwen4PleHostTable(Qwen4PleHostTable&& other) noexcept { move_from(std::move(other)); }
    Qwen4PleHostTable& operator=(Qwen4PleHostTable&& other) noexcept {
        if (this != &other) {
            close();
            move_from(std::move(other));
        }
        return *this;
    }

    void load(const std::string& manifest_path, bool random_hint = true) {
        close();

        std::ifstream ifs(manifest_path, std::ios::binary);
        if (!ifs) {
            throw std::runtime_error("qwen4_ple_host: failed to open manifest '" + manifest_path + "'");
        }
        std::ostringstream oss;
        oss << ifs.rdbuf();
        const std::string content = oss.str();

        ple_detail::JsonVal root = ple_detail::JsonParser(content.data(), content.size()).parse();
        if (!root.is_object()) {
            throw std::runtime_error("qwen4_ple_host: manifest root is not a JSON object");
        }

        const std::string fmt = root.require("format").as_str();
        if (fmt != "qwen4_ple_mmap_v1") {
            throw std::runtime_error("qwen4_ple_host: unsupported manifest format '" + fmt + "'");
        }

        const int64_t num_shards = root.require("num_shards").as_i64();
        const int64_t ngram_size = root.require("ngram_size").as_i64();
        const int64_t heads_per_ngram = root.require("heads_per_ngram").as_i64();
        const int64_t ngram_heads = root.require("ngram_heads").as_i64();
        const int64_t head_dim = root.require("head_dim").as_i64();

        if (num_shards != kNumShards) {
            throw std::runtime_error("qwen4_ple_host: expected 128 shards, got " + std::to_string(num_shards));
        }
        if (ngram_size != kNgramSize || heads_per_ngram != kHeadsPerNgram || ngram_heads != kNgramHeads) {
            throw std::runtime_error("qwen4_ple_host: unsupported ngram configuration");
        }
        if (head_dim != kHeadDim) {
            throw std::runtime_error("qwen4_ple_host: expected head_dim=128, got " + std::to_string(head_dim));
        }

        eos_token_id_ = root.require("eos_token_id").as_i64();
        vocab_size_ = root.require("vocab_size").as_i64();
        shard_rows_ = root.require("shard_rows").as_i64();
        if (shard_rows_ <= 0 || vocab_size_ <= 0) {
            throw std::runtime_error("qwen4_ple_host: invalid shard_rows or vocab_size");
        }

        const auto& mults_arr = root.require("layer_multipliers").as_arr();
        const auto& sizes_arr = root.require("ngram_heads_vocab_sizes").as_arr();
        const auto& offs_arr = root.require("ngram_heads_offsets").as_arr();
        if (mults_arr.size() != kNgramSize || sizes_arr.size() != kNgramHeads || offs_arr.size() != kNgramHeads) {
            throw std::runtime_error("qwen4_ple_host: invalid multiplier/vocab_size/offset array lengths");
        }
        for (int i = 0; i < kNgramSize; ++i) {
            layer_multipliers_[i] = mults_arr[i].as_i64();
            if (layer_multipliers_[i] <= 0) {
                throw std::runtime_error("qwen4_ple_host: non-positive layer_multiplier");
            }
            // Verify signed 64-bit non-overflow for all valid token IDs in [0, vocab_size_).
            const __int128 max_prod =
                static_cast<__int128>(vocab_size_ - 1) * static_cast<__int128>(layer_multipliers_[i]);
            if (max_prod >= static_cast<__int128>(std::numeric_limits<int64_t>::max())) {
                throw std::runtime_error("qwen4_ple_host: multiplier overflows signed int64 for vocab_size");
            }
        }

        const uint64_t total_rows = static_cast<uint64_t>(kNumShards) * static_cast<uint64_t>(shard_rows_);
        for (int h = 0; h < kNgramHeads; ++h) {
            head_vocab_sizes_[h] = sizes_arr[h].as_i64();
            head_offsets_[h] = offs_arr[h].as_i64();
            if (head_vocab_sizes_[h] <= 0 || head_offsets_[h] < 0) {
                throw std::runtime_error("qwen4_ple_host: invalid head vocab_size or offset");
            }
            if (static_cast<uint64_t>(head_offsets_[h]) + static_cast<uint64_t>(head_vocab_sizes_[h]) > total_rows) {
                throw std::runtime_error("qwen4_ple_host: head range exceeds total shard rows");
            }
        }

        // Open and mmap each unique safetensors file once (MAP_SHARED, PROT_READ).
        const auto& files_arr = root.require("files").as_arr();
        if (files_arr.empty()) {
            throw std::runtime_error("qwen4_ple_host: manifest has empty 'files' array");
        }

        try {
            mapped_files_.reserve(files_arr.size());
            for (const auto& fv : files_arr) {
                const std::string& fpath = fv.as_str();
                int fd = ::open(fpath.c_str(), O_RDONLY);
                if (fd < 0) {
                    throw std::runtime_error("qwen4_ple_host: open('" + fpath + "') failed errno=" +
                                             std::to_string(errno));
                }
                struct stat st{};
                if (::fstat(fd, &st) != 0) {
                    const int e = errno;
                    (void)::close(fd);
                    throw std::runtime_error("qwen4_ple_host: fstat('" + fpath + "') failed errno=" +
                                             std::to_string(e));
                }
                const uint64_t fsize = static_cast<uint64_t>(st.st_size);
                if (random_hint) {
                    (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
                }
                void* base = ::mmap(nullptr, static_cast<size_t>(fsize), PROT_READ, MAP_SHARED, fd, 0);
                if (base == MAP_FAILED) {
                    const int e = errno;
                    (void)::close(fd);
                    throw std::runtime_error("qwen4_ple_host: mmap('" + fpath + "') failed errno=" +
                                             std::to_string(e));
                }
                if (random_hint) {
                    (void)::madvise(base, static_cast<size_t>(fsize), MADV_RANDOM);
                }
                mapped_files_.push_back(MappedFile{fpath, fd, base, fsize});
            }

            const auto& shards_arr = root.require("shards").as_arr();
            if (shards_arr.size() != kNumShards) {
                throw std::runtime_error("qwen4_ple_host: expected 128 shard entries, got " +
                                         std::to_string(shards_arr.size()));
            }
            const uint64_t expected_shard_bytes = static_cast<uint64_t>(shard_rows_) * kRowBytes;
            std::array<bool, kNumShards> seen{};
            for (const auto& sv : shards_arr) {
                const int64_t sid = sv.require("shard_id").as_i64();
                const int64_t fidx = sv.require("file_idx").as_i64();
                const int64_t byte_off = sv.require("byte_offset").as_i64();
                const int64_t nbytes = sv.require("nbytes").as_i64();
                const int64_t rows = sv.require("rows").as_i64();
                const int64_t dim = sv.require("head_dim").as_i64();

                if (sid < 0 || sid >= kNumShards || seen[static_cast<size_t>(sid)]) {
                    throw std::runtime_error("qwen4_ple_host: invalid or duplicate shard_id " + std::to_string(sid));
                }
                if (fidx < 0 || static_cast<size_t>(fidx) >= mapped_files_.size()) {
                    throw std::runtime_error("qwen4_ple_host: invalid file_idx for shard " + std::to_string(sid));
                }
                if (rows != shard_rows_ || dim != kHeadDim || static_cast<uint64_t>(nbytes) != expected_shard_bytes) {
                    throw std::runtime_error("qwen4_ple_host: shard shape/size mismatch at shard " +
                                             std::to_string(sid));
                }
                const auto& mf = mapped_files_[static_cast<size_t>(fidx)];
                if (byte_off < 0 || static_cast<uint64_t>(byte_off) + static_cast<uint64_t>(nbytes) > mf.size) {
                    throw std::runtime_error("qwen4_ple_host: shard " + std::to_string(sid) +
                                             " byte range exceeds file size");
                }
                shard_ptrs_[static_cast<size_t>(sid)] =
                    static_cast<const uint8_t*>(mf.base) + static_cast<uint64_t>(byte_off);
                seen[static_cast<size_t>(sid)] = true;
            }
            for (int s = 0; s < kNumShards; ++s) {
                if (!seen[static_cast<size_t>(s)]) {
                    throw std::runtime_error("qwen4_ple_host: missing shard " + std::to_string(s));
                }
            }
            manifest_path_ = manifest_path;
            loaded_ = true;
        } catch (...) {
            close();
            throw;
        }
    }

    void close() noexcept {
        for (auto& mf : mapped_files_) {
            if (mf.base && mf.base != MAP_FAILED) {
                (void)::munmap(mf.base, static_cast<size_t>(mf.size));
                mf.base = nullptr;
            }
            if (mf.fd >= 0) {
                (void)::close(mf.fd);
                mf.fd = -1;
            }
        }
        mapped_files_.clear();
        shard_ptrs_.fill(nullptr);
        loaded_ = false;
    }

    // Sequentially warm all mapped PLE safetensors files into OS page cache + fault process PTEs.
    // Eliminates synchronous 4 KiB random NVMe major page faults (~0.5-1.1 ms/tok) during serving!
    // Uses mincore() to skip pread() on chunks already in RAM (warm restart takes ~0.3-0.5 s).
    // Opt-out via QWEN4_NO_PLE_PREWARM=1.
    void prewarm_page_cache(bool verbose = false) const {
        if (!loaded_ || mapped_files_.empty()) return;
        if (std::getenv("QWEN4_NO_PLE_PREWARM") != nullptr) return;

        const auto t0 = std::chrono::steady_clock::now();
        const long ps_l = ::sysconf(_SC_PAGESIZE);
        const size_t page_sz = (ps_l > 0) ? static_cast<size_t>(ps_l) : 4096u;
        constexpr size_t kChunkBytes = 4ull << 20;  // 4 MiB sequential NVMe read chunks

        const size_t n_files = mapped_files_.size();
        const size_t n_threads = std::min<size_t>(n_files, 8u);
        std::atomic<size_t> next_file{0u};
        std::atomic<uint64_t> total_bytes{0u};
        std::atomic<uint64_t> fetched_bytes{0u};
        std::atomic<uint64_t> pte_sink{0u};

        auto worker = [&]() {
            std::vector<uint8_t> io_buf;
            std::vector<unsigned char> mc_vec;
            uint64_t local_sink = 0u;
            for (;;) {
                const size_t fi = next_file.fetch_add(1u, std::memory_order_relaxed);
                if (fi >= n_files) break;
                const auto& mf = mapped_files_[fi];
                if (!mf.base || mf.size == 0u) continue;
                total_bytes.fetch_add(mf.size, std::memory_order_relaxed);

                const size_t n_pages = (static_cast<size_t>(mf.size) + page_sz - 1u) / page_sz;
                mc_vec.resize(n_pages);
                const bool have_mc = (::mincore(mf.base, static_cast<size_t>(mf.size), mc_vec.data()) == 0);

                // Check if any page in this file is missing from Linux page cache
                bool any_missing = !have_mc;
                if (have_mc) {
                    for (size_t p = 0u; p < n_pages; ++p) {
                        if ((mc_vec[p] & 1u) == 0u) { any_missing = true; break; }
                    }
                }

                if (any_missing && mf.fd >= 0) {
                    (void)::posix_fadvise(mf.fd, 0, 0, POSIX_FADV_SEQUENTIAL);
                    if (io_buf.size() < kChunkBytes) io_buf.resize(kChunkBytes);
                    for (uint64_t off = 0u; off < mf.size; off += kChunkBytes) {
                        const size_t len = static_cast<size_t>(std::min<uint64_t>(kChunkBytes, mf.size - off));
                        bool chunk_miss = !have_mc;
                        if (have_mc) {
                            const size_t p0 = static_cast<size_t>(off / page_sz);
                            const size_t p1 = std::min<size_t>(n_pages, (static_cast<size_t>(off) + len + page_sz - 1u) / page_sz);
                            for (size_t p = p0; p < p1; ++p) {
                                if ((mc_vec[p] & 1u) == 0u) { chunk_miss = true; break; }
                            }
                        }
                        if (!chunk_miss) continue;
                        size_t done = 0u;
                        while (done < len) {
                            const ssize_t r = ::pread(mf.fd, io_buf.data() + done, len - done,
                                                      static_cast<off_t>(off + done));
                            if (r <= 0) break;
                            done += static_cast<size_t>(r);
                        }
                        fetched_bytes.fetch_add(done, std::memory_order_relaxed);
                    }
                    (void)::posix_fadvise(mf.fd, 0, 0, POSIX_FADV_RANDOM);
                }

                // Touch 1 byte per 4 KiB page to fault all PTEs into this process's page table (0 minor faults!)
                const volatile uint8_t* ptr = static_cast<const volatile uint8_t*>(mf.base);
                for (uint64_t off = 0u; off < mf.size; off += page_sz) {
                    local_sink += ptr[off];
                }
            }
            pte_sink.fetch_add(local_sink, std::memory_order_relaxed);
        };

        std::vector<std::thread> threads;
        threads.reserve(n_threads);
        for (size_t t = 0u; t < n_threads; ++t) threads.emplace_back(worker);
        for (auto& th : threads) th.join();

        if (verbose || std::getenv("QWEN4_LOG_PREWARM") != nullptr) {
            const double ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            std::printf("[Qwen4PleHost] prewarm_page_cache: %.2f GiB total (fetched %.2f GiB NVMe, 100%% PTEs) in %.1f ms (sink=%llu)\n",
                        double(total_bytes.load()) / double(1ull << 30),
                        double(fetched_bytes.load()) / double(1ull << 30),
                        ms,
                        static_cast<unsigned long long>(pte_sink.load() & 0xffull));
            std::fflush(stdout);
        }
    }

    bool loaded() const noexcept { return loaded_; }
    const std::string& manifest_path() const noexcept { return manifest_path_; }
    int64_t eos_token_id() const noexcept { return eos_token_id_; }
    int64_t vocab_size() const noexcept { return vocab_size_; }
    int64_t shard_rows() const noexcept { return shard_rows_; }
    int64_t head_dim() const noexcept { return kHeadDim; }
    int64_t embed_dim() const noexcept { return kEmbedDim; }
    size_t num_mapped_files() const noexcept { return mapped_files_.size(); }
    const std::array<int64_t, kNgramSize>& layer_multipliers() const noexcept { return layer_multipliers_; }
    const std::array<int64_t, kNgramHeads>& head_vocab_sizes() const noexcept { return head_vocab_sizes_; }
    const std::array<int64_t, kNgramHeads>& head_offsets() const noexcept { return head_offsets_; }

    PleSeqState make_initial_state() const noexcept {
        return PleSeqState{{eos_token_id_, eos_token_id_}};
    }

    // Compute the 16 global embedding row indices for `token_id`, updating `st` in place.
    // Exact match to PyTorch `Qwen4ExpTextNGramEmbedding` (`_shift_right_ignore_eos` + XOR hash + `torch.remainder`):
    //   s0 = token_id
    //   s1 = st.prev2[1]
    //   s2 = (st.prev2[1] == eos) ? eos : st.prev2[0]
    //   h2 = (s0 * m0) ^ (s1 * m1)           -> heads 0..7
    //   h3 = (s0 * m0) ^ (s1 * m1) ^ (s2 * m2) -> heads 8..15
    //   row[h] = (h_n mod vocab_size[h]) + offset[h]
    inline void compute_rows_step(int32_t token_id,
                                  PleSeqState& st,
                                  uint64_t out_global_rows[kNgramHeads]) const noexcept {
        const int64_t eos = eos_token_id_;
        const int64_t s0 = static_cast<int64_t>(token_id);
        const int64_t s1 = st.prev2[1];
        const int64_t s2 = (st.prev2[1] == eos) ? eos : st.prev2[0];

        st.prev2[0] = st.prev2[1];
        st.prev2[1] = s0;

        // For all valid token IDs in [0, 248320): s_k * m_k <= 5.886e18 < 2^63 - 1,
        // so sign bit is always 0 and uint64 == non-negative int64.
        // Unsigned multiplication avoids any C++ signed-overflow UB; Euclidean remainder
        // matches PyTorch `torch.remainder` even for arbitrary out-of-range int64 inputs.
        const uint64_t p0 = static_cast<uint64_t>(s0) * static_cast<uint64_t>(layer_multipliers_[0]);
        const uint64_t p1 = static_cast<uint64_t>(s1) * static_cast<uint64_t>(layer_multipliers_[1]);
        const uint64_t p2 = static_cast<uint64_t>(s2) * static_cast<uint64_t>(layer_multipliers_[2]);

        const int64_t h2 = static_cast<int64_t>(p0 ^ p1);
        const int64_t h3 = static_cast<int64_t>((p0 ^ p1) ^ p2);

        for (int h = 0; h < kHeadsPerNgram; ++h) {
            const int64_t vs = head_vocab_sizes_[static_cast<size_t>(h)];
            int64_t r = h2 % vs;
            if (r < 0) r += vs;
            out_global_rows[h] = static_cast<uint64_t>(r + head_offsets_[static_cast<size_t>(h)]);
        }
        for (int h = kHeadsPerNgram; h < kNgramHeads; ++h) {
            const int64_t vs = head_vocab_sizes_[static_cast<size_t>(h)];
            int64_t r = h3 % vs;
            if (r < 0) r += vs;
            out_global_rows[h] = static_cast<uint64_t>(r + head_offsets_[static_cast<size_t>(h)]);
        }
    }

    // Gather `n_toks` x 2048 BF16 PLE vectors into `out_bf16[n_toks * 2048]` and advance `st`.
    void lookup_tokens(const int32_t* token_ids,
                       int n_toks,
                       PleSeqState& st,
                       uint16_t* out_bf16) const {
        if (n_toks <= 0) return;
        if (!loaded_) {
            throw std::runtime_error("qwen4_ple_host: lookup_tokens called on unloaded table");
        }

        const uint64_t srows = static_cast<uint64_t>(shard_rows_);
        uint64_t rows[kNgramHeads];
        const uint8_t* src_ptrs[kNgramHeads];

        for (int t = 0; t < n_toks; ++t) {
            compute_rows_step(token_ids[t], st, rows);

            // Resolve all 16 shard pointers and issue hardware prefetches before copying
            // so random DRAM cache-line fetches overlap in parallel.
            for (int h = 0; h < kNgramHeads; ++h) {
                const uint64_t r = rows[h];
                const uint64_t shard = r / srows;
                const uint64_t local = r - shard * srows;
                const uint8_t* src = shard_ptrs_[static_cast<size_t>(shard)] + local * kRowBytes;
                src_ptrs[h] = src;
#if defined(__GNUC__) || defined(__clang__)
                __builtin_prefetch(src, 0, 0);
                __builtin_prefetch(src + 64, 0, 0);
                __builtin_prefetch(src + 128, 0, 0);
                __builtin_prefetch(src + 192, 0, 0);
#endif
            }

            uint16_t* dst_tok = out_bf16 + static_cast<size_t>(t) * static_cast<size_t>(kEmbedDim);
            for (int h = 0; h < kNgramHeads; ++h) {
                std::memcpy(dst_tok + static_cast<size_t>(h) * static_cast<size_t>(kHeadDim),
                            src_ptrs[h],
                            kRowBytes);
            }
        }
    }

    // Convenience single-token decode helper.
    void lookup_one(int32_t token_id, PleSeqState& st, uint16_t* out_bf16) const {
        lookup_tokens(&token_id, 1, st, out_bf16);
    }

    // Non-mutating lookup (passes state by value — useful for speculative/MTP candidate evaluation).
    void lookup_tokens_peek(const int32_t* token_ids,
                            int n_toks,
                            PleSeqState st_copy,
                            uint16_t* out_bf16) const {
        lookup_tokens(token_ids, n_toks, st_copy, out_bf16);
    }

private:
    struct MappedFile {
        std::string path;
        int fd = -1;
        void* base = nullptr;
        uint64_t size = 0;
    };

    void move_from(Qwen4PleHostTable&& other) noexcept {
        manifest_path_ = std::move(other.manifest_path_);
        mapped_files_ = std::move(other.mapped_files_);
        shard_ptrs_ = other.shard_ptrs_;
        eos_token_id_ = other.eos_token_id_;
        vocab_size_ = other.vocab_size_;
        shard_rows_ = other.shard_rows_;
        layer_multipliers_ = other.layer_multipliers_;
        head_vocab_sizes_ = other.head_vocab_sizes_;
        head_offsets_ = other.head_offsets_;
        loaded_ = other.loaded_;

        other.shard_ptrs_.fill(nullptr);
        other.loaded_ = false;
    }

    std::string manifest_path_;
    std::vector<MappedFile> mapped_files_;
    std::array<const uint8_t*, kNumShards> shard_ptrs_{};
    int64_t eos_token_id_ = 248044;
    int64_t vocab_size_ = 248320;
    int64_t shard_rows_ = 1250028;
    std::array<int64_t, kNgramSize> layer_multipliers_{};
    std::array<int64_t, kNgramHeads> head_vocab_sizes_{};
    std::array<int64_t, kNgramHeads> head_offsets_{};
    bool loaded_ = false;
};

}  // namespace qwen4_bf16
