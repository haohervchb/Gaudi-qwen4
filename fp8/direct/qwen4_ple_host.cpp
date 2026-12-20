// SPDX-License-Identifier: Apache-2.0
// Production Host-RAM PLE (Position-Learning Enhancement) N-gram Table Lookup Module
// for Qwen4-35B-A3B-FP8 (100% CPU-only C++20, AVX-512VBMI LUT + Reusable Worker Pool).
#include "qwen4_ple_host.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <variant>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace qwen4_direct {

namespace {

// ---------------------------------------------------------------------------
// Minimal zero-dependency RFC-8259 JSON parser (for `ple_ngram_meta.json`)
// ---------------------------------------------------------------------------
struct JsonVal {
    using Array  = std::vector<JsonVal>;
    using Object = std::map<std::string, JsonVal>;
    std::variant<std::nullptr_t, bool, int64_t, double, std::string, Array, Object> v = nullptr;

    bool is_string() const { return std::holds_alternative<std::string>(v); }
    bool is_array()  const { return std::holds_alternative<Array>(v); }
    bool is_object() const { return std::holds_alternative<Object>(v); }

    const std::string& as_str() const { return std::get<std::string>(v); }
    const Array&       as_arr() const { return std::get<Array>(v); }
    const Object&      as_obj() const { return std::get<Object>(v); }

    int64_t as_i64(int64_t def = 0) const {
        if (auto* p = std::get_if<int64_t>(&v)) return *p;
        if (auto* d = std::get_if<double>(&v)) return static_cast<int64_t>(*d);
        return def;
    }
    double as_f64(double def = 0.0) const {
        if (auto* d = std::get_if<double>(&v)) return *d;
        if (auto* p = std::get_if<int64_t>(&v)) return static_cast<double>(*p);
        return def;
    }

    const JsonVal* get(const std::string& key) const {
        if (!is_object()) return nullptr;
        const auto& o = as_obj();
        auto it = o.find(key);
        return it == o.end() ? nullptr : &it->second;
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
            throw std::runtime_error("qwen4_ple_host: trailing bytes in JSON metadata");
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
        if (p_ >= end_) throw std::runtime_error("qwen4_ple_host: unexpected EOF in JSON");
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
        if (c == 't') { expect("true");  return JsonVal{true}; }
        if (c == 'f') { expect("false"); return JsonVal{false}; }
        if (c == 'n') { expect("null");  return JsonVal{nullptr}; }
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number();
        throw std::runtime_error(std::string("qwen4_ple_host: unexpected JSON token '") + c + "'");
    }

    void expect(const char* lit) {
        while (*lit) {
            if (take() != *lit++) throw std::runtime_error("qwen4_ple_host: invalid JSON literal");
        }
    }

    JsonVal parse_object() {
        take();
        JsonVal::Object obj;
        skip_ws();
        if (peek() == '}') { take(); return JsonVal{std::move(obj)}; }
        while (true) {
            skip_ws();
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
        if (peek() == ']') { take(); return JsonVal{std::move(arr)}; }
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
            if (c == '\\') {
                if (p_ >= end_) throw std::runtime_error("qwen4_ple_host: truncated escape");
                const char e = *p_++;
                switch (e) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    default:   out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("qwen4_ple_host: unterminated string");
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
        std::string num_str(start, static_cast<size_t>(p_ - start));
        if (is_float) return JsonVal{std::stod(num_str)};
        return JsonVal{static_cast<int64_t>(std::stoll(num_str))};
    }
};

// ---------------------------------------------------------------------------
// AVX-512VBMI 128-byte OCP FP8 -> 128 x uint16 BF16 LUT Kernel (18 insns/row)
// ---------------------------------------------------------------------------
#if defined(__x86_64__)
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vbmi")))
inline void convert_row_128_avx512vbmi(const uint8_t* __restrict src128,
                                       uint16_t* __restrict dst128,
                                       const uint8_t* __restrict lut_lo_128,
                                       const uint8_t* __restrict lut_hi_128) noexcept {
    const __m512i lo0 = _mm512_load_si512(reinterpret_cast<const void*>(lut_lo_128));
    const __m512i lo1 = _mm512_load_si512(reinterpret_cast<const void*>(lut_lo_128 + 64));
    const __m512i hi0 = _mm512_load_si512(reinterpret_cast<const void*>(lut_hi_128));
    const __m512i hi1 = _mm512_load_si512(reinterpret_cast<const void*>(lut_hi_128 + 64));
    const __m512i v_sign80 = _mm512_set1_epi8(static_cast<char>(0x80u));
    const __m512i v_ff     = _mm512_set1_epi8(static_cast<char>(0xFFu));
    const __m512i perm0    = _mm512_setr_epi64(0, 1, 8, 9, 2, 3, 10, 11);
    const __m512i perm1    = _mm512_setr_epi64(4, 5, 12, 13, 6, 7, 14, 15);

    auto convert64 = [&](const uint8_t* s, uint16_t* d) {
        const __m512i v   = _mm512_loadu_si512(reinterpret_cast<const void*>(s));
        // vpermi2b uses only low 7 bits of index `v` (bit 7 ignored -> indexes [0..127])
        const __m512i lo  = _mm512_permutex2var_epi8(lo0, v, lo1);
        const __m512i hi_m = _mm512_permutex2var_epi8(hi0, v, hi1);
        // Propagate sign bit (0x80) into BF16 high byte, except for 0xFF (NaN -> 0x0000).
        // Since lut_hi_128_ has bit 7 == 0 for every entry, adding 0x80 == ORing 0x80!
        const __mmask64 set_sign = static_cast<__mmask64>(_mm512_movepi8_mask(v) & _mm512_cmpneq_epi8_mask(v, v_ff));
        const __m512i hi = _mm512_mask_add_epi8(hi_m, set_sign, hi_m, v_sign80);

        const __m512i u_lo = _mm512_unpacklo_epi8(lo, hi);
        const __m512i u_hi = _mm512_unpackhi_epi8(lo, hi);
        const __m512i out0 = _mm512_permutex2var_epi64(u_lo, perm0, u_hi);
        const __m512i out1 = _mm512_permutex2var_epi64(u_lo, perm1, u_hi);
        _mm512_storeu_si512(reinterpret_cast<void*>(d), out0);
        _mm512_storeu_si512(reinterpret_cast<void*>(d + 32), out1);
    };

    convert64(src128, dst128);
    convert64(src128 + 64, dst128 + 64);
}
#endif

inline void convert_row_128_scalar(const uint8_t* __restrict src128,
                                   uint16_t* __restrict dst128,
                                   const uint16_t* __restrict lut256) noexcept {
    for (int j = 0; j < kPleHeadDim; j += 8) {
        dst128[j + 0] = lut256[src128[j + 0]];
        dst128[j + 1] = lut256[src128[j + 1]];
        dst128[j + 2] = lut256[src128[j + 2]];
        dst128[j + 3] = lut256[src128[j + 3]];
        dst128[j + 4] = lut256[src128[j + 4]];
        dst128[j + 5] = lut256[src128[j + 5]];
        dst128[j + 6] = lut256[src128[j + 6]];
        dst128[j + 7] = lut256[src128[j + 7]];
    }
}

inline void prefetch_row_128(const uint8_t* p) noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_prefetch(reinterpret_cast<const char*>(p), _MM_HINT_T0);
    _mm_prefetch(reinterpret_cast<const char*>(p + 64), _MM_HINT_T0);
#else
    __builtin_prefetch(p, 0, 3);
    __builtin_prefetch(p + 64, 0, 3);
#endif
}

}  // namespace

// ---------------------------------------------------------------------------
// Reusable Worker Pool (0% idle CPU, caller acts as worker 0)
// ---------------------------------------------------------------------------
struct Qwen4PleHost::WorkerPool {
    explicit WorkerPool(int total_threads) {
        total_threads = std::max(1, std::min(total_threads, 32));
        n_total_ = total_threads;
        const int n_bg = total_threads - 1;
        workers_.reserve(static_cast<size_t>(n_bg));
        for (int w = 1; w <= n_bg; ++w) {
            workers_.emplace_back([this, w]() { worker_loop(w); });
        }
    }

    ~WorkerPool() {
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

    int max_threads() const noexcept { return n_total_; }

    // Runs `fn(worker_id, n_active)` across `n_active` threads (caller runs worker 0).
    // Serialized via `dispatch_mu_` so concurrent callers remain safe.
    void run(int requested_threads, std::function<void(int, int)> fn) {
        const int n_active = std::max(1, std::min(requested_threads > 0 ? requested_threads : n_total_, n_total_));
        if (n_active == 1) {
            fn(0, 1);
            return;
        }
        std::lock_guard<std::mutex> dlk(dispatch_mu_);
        {
            std::lock_guard<std::mutex> lk(mu_);
            task_ = &fn;
            active_threads_ = n_active;
            pending_bg_.store(n_active - 1, std::memory_order_relaxed);
            ++gen_;
        }
        cv_start_.notify_all();

        // Caller executes slice 0
        fn(0, n_active);

        // Wait for background workers (brief spin then CV wait)
        for (int spin = 0; spin < 2000; ++spin) {
            if (pending_bg_.load(std::memory_order_acquire) == 0) return;
#if defined(__x86_64__) || defined(_M_X64)
            _mm_pause();
#endif
        }
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&]() { return pending_bg_.load(std::memory_order_acquire) == 0; });
    }

private:
    void worker_loop(int worker_id) {
        uint64_t seen_gen = 0;
        while (true) {
            std::function<void(int, int)>* fn = nullptr;
            int n_active = 0;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_start_.wait(lk, [&]() { return gen_ != seen_gen; });
                seen_gen = gen_;
                if (stop_) return;
                n_active = active_threads_;
                fn = task_;
            }
            if (worker_id < n_active) {
                (*fn)(worker_id, n_active);
                if (pending_bg_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    std::lock_guard<std::mutex> lk(mu_);
                    cv_done_.notify_one();
                }
            }
        }
    }

    int n_total_ = 1;
    std::vector<std::thread> workers_;
    std::mutex dispatch_mu_;
    std::mutex mu_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    std::atomic<int> pending_bg_{0};
    uint64_t gen_ = 0;
    int active_threads_ = 1;
    bool stop_ = false;
    std::function<void(int, int)>* task_ = nullptr;
};

// ---------------------------------------------------------------------------
// Qwen4PleHost Implementation
// ---------------------------------------------------------------------------
Qwen4PleHost::Qwen4PleHost(const std::string& meta_json_path,
                           const std::string& bin_path,
                           int pool_threads,
                           bool madvise_willneed) {
    // 1. Read & parse ple_ngram_meta.json
    std::ifstream ifs(meta_json_path, std::ios::binary);
    if (!ifs) {
        throw std::runtime_error("Qwen4PleHost: failed to open metadata JSON: " + meta_json_path);
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    const std::string json_text = oss.str();
    JsonVal root = JsonParser(json_text.data(), json_text.size()).parse();
    if (!root.is_object()) {
        throw std::runtime_error("Qwen4PleHost: metadata root must be a JSON object");
    }

    auto require_arr = [&](const char* key, size_t expected_len) -> const JsonVal::Array& {
        const JsonVal* v = root.get(key);
        if (!v || !v->is_array() || v->as_arr().size() != expected_len) {
            throw std::runtime_error(std::string("Qwen4PleHost: missing or bad array '") + key + "'");
        }
        return v->as_arr();
    };

    const auto& mult_arr = require_arr("layer_multipliers", kPleNgramSize);
    for (int i = 0; i < kPleNgramSize; ++i) multipliers_[i] = mult_arr[i].as_i64();

    const auto& vs_arr = require_arr("ngram_heads_vocab_sizes", kPleNumHeads);
    for (int i = 0; i < kPleNumHeads; ++i) {
        vocab_sizes_[i] = vs_arr[i].as_i64();
        if (vocab_sizes_[i] <= 0) {
            throw std::runtime_error("Qwen4PleHost: non-positive vocab size");
        }
    }

    const auto& off_arr = require_arr("ngram_heads_offsets", kPleNumHeads);
    for (int i = 0; i < kPleNumHeads; ++i) offsets_[i] = off_arr[i].as_i64();

    const auto& lut_arr = require_arr("lut_bf16_u16", 256);
    for (int b = 0; b < 256; ++b) {
        lut_bf16_[b] = static_cast<uint16_t>(lut_arr[b].as_i64());
    }

    const int head_dim = static_cast<int>(root.get("head_dim") ? root.get("head_dim")->as_i64(kPleHeadDim) : kPleHeadDim);
    if (head_dim != kPleHeadDim) {
        throw std::runtime_error("Qwen4PleHost: unsupported head_dim=" + std::to_string(head_dim));
    }
    total_rows_ = root.get("total_rows") ? root.get("total_rows")->as_i64(0) : 0;
    total_bytes_ = static_cast<uint64_t>(root.get("total_bytes") ? root.get("total_bytes")->as_i64(0) : 0);
    if (total_rows_ <= 0 || total_bytes_ != static_cast<uint64_t>(total_rows_) * kPleHeadDim) {
        throw std::runtime_error("Qwen4PleHost: invalid total_rows/total_bytes in metadata");
    }
    if (const JsonVal* eos_v = root.get("eos_token_id")) {
        eos_token_id_ = static_cast<int32_t>(eos_v->as_i64(kPleEosTokenId));
    }
    if (const JsonVal* ws_v = root.get("weight_scale")) {
        weight_scale_ = static_cast<float>(ws_v->as_f64(0.0));
    }

    // Verify all hashed indices are strictly in-bounds [0, total_rows_)
    for (int h = 0; h < kPleNumHeads; ++h) {
        if (offsets_[h] < 0 || offsets_[h] + vocab_sizes_[h] > total_rows_) {
            throw std::runtime_error("Qwen4PleHost: head " + std::to_string(h) + " range exceeds total_rows");
        }
    }

    // Prepare split lo/hi 128-entry LUT for AVX-512VBMI if sign-symmetric (always true for OCP E4M3 * scale)
    bool sym = (lut_bf16_[0x7F] == 0u && lut_bf16_[0xFF] == 0u);
    for (int b = 0; b < 128; ++b) {
        const uint16_t val = lut_bf16_[b];
        lut_lo_128_[b] = static_cast<uint8_t>(val & 0xFFu);
        lut_hi_128_[b] = static_cast<uint8_t>((val >> 8) & 0xFFu);
        if (b != 0x7F && sym) {
            if ((val & 0x8000u) != 0u || lut_bf16_[b | 0x80] != static_cast<uint16_t>(val | 0x8000u)) {
                sym = false;
            }
        }
    }
#if defined(__x86_64__)
    use_avx512vbmi_ = sym && __builtin_cpu_supports("avx512vbmi") && __builtin_cpu_supports("avx512bw");
#else
    use_avx512vbmi_ = false;
#endif

    // 2. Resolve binary path & mmap
    std::string resolved_bin = bin_path;
    if (resolved_bin.empty()) {
        if (const JsonVal* bp = root.get("binary_path"); bp && bp->is_string() && !bp->as_str().empty()) {
            resolved_bin = bp->as_str();
        } else if (const JsonVal* bf = root.get("binary_file"); bf && bf->is_string() && !bf->as_str().empty()) {
            resolved_bin = (std::filesystem::path(meta_json_path).parent_path() / bf->as_str()).string();
        } else {
            throw std::runtime_error("Qwen4PleHost: cannot resolve PLE binary path");
        }
    }

    fd_ = ::open(resolved_bin.c_str(), O_RDONLY);
    if (fd_ < 0) {
        throw std::runtime_error("Qwen4PleHost: failed to open PLE binary: " + resolved_bin);
    }
    struct stat st {};
    if (::fstat(fd_, &st) != 0 || static_cast<uint64_t>(st.st_size) != total_bytes_) {
        const uint64_t actual = (st.st_size >= 0) ? static_cast<uint64_t>(st.st_size) : 0ull;
        ::close(fd_);
        fd_ = -1;
        throw std::runtime_error("Qwen4PleHost: PLE binary size mismatch (" + std::to_string(actual) +
                                 " != " + std::to_string(total_bytes_) + ")");
    }

    void* ptr = ::mmap(nullptr, total_bytes_, PROT_READ, MAP_SHARED, fd_, 0);
    if (ptr == MAP_FAILED) {
        ::close(fd_);
        fd_ = -1;
        throw std::runtime_error("Qwen4PleHost: mmap failed for " + resolved_bin);
    }
    mapped_ = static_cast<const uint8_t*>(ptr);

    // Disable 128 KiB kernel readahead for random 128B row lookups
    (void)::madvise(ptr, total_bytes_, MADV_RANDOM);
    if (madvise_willneed) {
        (void)::madvise(ptr, total_bytes_, MADV_WILLNEED);
    }

    pool_ = std::make_unique<WorkerPool>(pool_threads);
}

Qwen4PleHost::~Qwen4PleHost() {
    pool_.reset();
    if (mapped_ != nullptr) {
        (void)::munmap(const_cast<uint8_t*>(mapped_), total_bytes_);
        mapped_ = nullptr;
    }
    if (fd_ >= 0) {
        (void)::close(fd_);
        fd_ = -1;
    }
}

void Qwen4PleHost::hash_token_16(int32_t c0,
                                 int32_t c1,
                                 int32_t c2,
                                 int64_t out_ids[kPleNumHeads]) const noexcept {
    // Exact EOS-clamped bigram + trigram SplitMix64 hash matching `qwen4_ref.py:602-649`.
    // For shift=1: if c1 == EOS, shifted[1] is already EOS.
    // For shift=2: if c1 == EOS, pos_in_seg == 0 < 2 -> clamped to EOS;
    //              if c1 != EOS and c2 == EOS, c2 is already EOS.
    const int64_t t0 = static_cast<int64_t>(c0);
    const int64_t t1 = static_cast<int64_t>(c1);
    const int64_t t2 = (c1 == eos_token_id_) ? static_cast<int64_t>(eos_token_id_)
                                             : static_cast<int64_t>(c2);

    const uint64_t p0 = static_cast<uint64_t>(t0) * static_cast<uint64_t>(multipliers_[0]);
    const uint64_t p1 = static_cast<uint64_t>(t1) * static_cast<uint64_t>(multipliers_[1]);
    const uint64_t p2 = static_cast<uint64_t>(t2) * static_cast<uint64_t>(multipliers_[2]);

    const int64_t mixed_bi  = static_cast<int64_t>(p0 ^ p1);
    const int64_t mixed_tri = static_cast<int64_t>(p0 ^ p1 ^ p2);

    for (int h = 0; h < kPleHeadsPerNgram; ++h) {
        const int64_t v = vocab_sizes_[h];
        int64_t r = mixed_bi % v;
        if (r < 0) r += v;
        out_ids[h] = r + offsets_[h];
    }
    for (int h = kPleHeadsPerNgram; h < kPleNumHeads; ++h) {
        const int64_t v = vocab_sizes_[h];
        int64_t r = mixed_tri % v;
        if (r < 0) r += v;
        out_ids[h] = r + offsets_[h];
    }
}

void Qwen4PleHost::convert_row_128(const uint8_t* __restrict src128,
                                   uint16_t* __restrict dst128) const noexcept {
#if defined(__x86_64__)
    if (use_avx512vbmi_) {
        convert_row_128_avx512vbmi(src128, dst128, lut_lo_128_.data(), lut_hi_128_.data());
        return;
    }
#endif
    convert_row_128_scalar(src128, dst128, lut_bf16_.data());
}

void Qwen4PleHost::compute_ngram_ids(const int32_t* token_ids,
                                     int T,
                                     const int32_t prev_ctx[2],
                                     int64_t* out_ids_t16,
                                     int32_t next_ctx[2]) const {
    const int32_t init0 = prev_ctx ? prev_ctx[0] : eos_token_id_;
    const int32_t init1 = prev_ctx ? prev_ctx[1] : eos_token_id_;

    if (T <= 0) {
        if (next_ctx) {
            next_ctx[0] = init0;
            next_ctx[1] = init1;
        }
        return;
    }

    for (int t = 0; t < T; ++t) {
        const int32_t c0 = token_ids[t];
        const int32_t c1 = (t >= 1) ? token_ids[t - 1] : init1;
        const int32_t c2 = (t >= 2) ? token_ids[t - 2] : ((t == 1) ? init1 : init0);
        hash_token_16(c0, c1, c2, out_ids_t16 + static_cast<size_t>(t) * kPleNumHeads);
    }

    if (next_ctx) {
        if (T == 1) {
            next_ctx[0] = init1;
            next_ctx[1] = token_ids[0];
        } else {
            next_ctx[0] = token_ids[T - 2];
            next_ctx[1] = token_ids[T - 1];
        }
    }
}

void Qwen4PleHost::gather_range_single(const int32_t* token_ids,
                                       int /*T*/,
                                       const int32_t init_ctx[2],
                                       int t_begin,
                                       int t_end,
                                       uint16_t* out_e_ple_bf16) const noexcept {
    const int n = t_end - t_begin;
    if (n <= 0) return;

    auto get_ctx_triple = [&](int t, int32_t& c0, int32_t& c1, int32_t& c2) noexcept {
        c0 = token_ids[t];
        c1 = (t >= 1) ? token_ids[t - 1] : init_ctx[1];
        c2 = (t >= 2) ? token_ids[t - 2] : ((t == 1) ? init_ctx[1] : init_ctx[0]);
    };

    // Fast path for tiny batches (T <= 4): hash & prefetch ALL heads upfront for maximum MLP.
    if (n <= 4) {
        int64_t ids[4 * kPleNumHeads];
        for (int i = 0; i < n; ++i) {
            int32_t c0, c1, c2;
            get_ctx_triple(t_begin + i, c0, c1, c2);
            int64_t* id_row = ids + i * kPleNumHeads;
            hash_token_16(c0, c1, c2, id_row);
            for (int h = 0; h < kPleNumHeads; ++h) {
                prefetch_row_128(mapped_ + static_cast<size_t>(id_row[h]) * kPleHeadDim);
            }
        }
        for (int i = 0; i < n; ++i) {
            const int64_t* id_row = ids + i * kPleNumHeads;
            uint16_t* dst_tok = out_e_ple_bf16 + static_cast<size_t>(t_begin + i) * kPleEmbedDim;
            for (int h = 0; h < kPleNumHeads; ++h) {
                const uint8_t* src = mapped_ + static_cast<size_t>(id_row[h]) * kPleHeadDim;
                convert_row_128(src, dst_tok + h * kPleHeadDim);
            }
        }
        return;
    }

    // Pipelined sliding-window prefetch (2 tokens = 32 rows = 64 cache lines ahead)
    // saturates Ice Lake LFBs without evicting prefetched lines from L1!
    constexpr int kLead = 2;
    int64_t ring_ids[kLead + 1][kPleNumHeads];

    auto hash_and_prefetch = [&](int idx) noexcept {
        int32_t c0, c1, c2;
        get_ctx_triple(t_begin + idx, c0, c1, c2);
        int64_t* id_row = ring_ids[idx % (kLead + 1)];
        hash_token_16(c0, c1, c2, id_row);
        for (int h = 0; h < kPleNumHeads; ++h) {
            prefetch_row_128(mapped_ + static_cast<size_t>(id_row[h]) * kPleHeadDim);
        }
    };

    const int prime = std::min(kLead, n);
    for (int i = 0; i < prime; ++i) {
        hash_and_prefetch(i);
    }

    for (int i = 0; i < n; ++i) {
        if (i + kLead < n) {
            hash_and_prefetch(i + kLead);
        }
        const int64_t* id_row = ring_ids[i % (kLead + 1)];
        uint16_t* dst_tok = out_e_ple_bf16 + static_cast<size_t>(t_begin + i) * kPleEmbedDim;
        for (int h = 0; h < kPleNumHeads; ++h) {
            const uint8_t* src = mapped_ + static_cast<size_t>(id_row[h]) * kPleHeadDim;
            convert_row_128(src, dst_tok + h * kPleHeadDim);
        }
    }
}

void Qwen4PleHost::gather_ids_range_single(const int64_t* ids_t16,
                                           int t_begin,
                                           int t_end,
                                           uint16_t* out_e_ple_bf16) const noexcept {
    const int n = t_end - t_begin;
    if (n <= 0) return;

    constexpr int kLead = 2;
    const int prime = std::min(kLead, n);
    for (int i = 0; i < prime; ++i) {
        const int64_t* id_row = ids_t16 + static_cast<size_t>(t_begin + i) * kPleNumHeads;
        for (int h = 0; h < kPleNumHeads; ++h) {
            prefetch_row_128(mapped_ + static_cast<size_t>(id_row[h]) * kPleHeadDim);
        }
    }
    for (int i = 0; i < n; ++i) {
        if (i + kLead < n) {
            const int64_t* pf_row = ids_t16 + static_cast<size_t>(t_begin + i + kLead) * kPleNumHeads;
            for (int h = 0; h < kPleNumHeads; ++h) {
                prefetch_row_128(mapped_ + static_cast<size_t>(pf_row[h]) * kPleHeadDim);
            }
        }
        const int64_t* id_row = ids_t16 + static_cast<size_t>(t_begin + i) * kPleNumHeads;
        uint16_t* dst_tok = out_e_ple_bf16 + static_cast<size_t>(t_begin + i) * kPleEmbedDim;
        for (int h = 0; h < kPleNumHeads; ++h) {
            const uint8_t* src = mapped_ + static_cast<size_t>(id_row[h]) * kPleHeadDim;
            convert_row_128(src, dst_tok + h * kPleHeadDim);
        }
    }
}

void Qwen4PleHost::gather_bf16(const int32_t* token_ids,
                               int T,
                               const int32_t prev_ctx[2],
                               uint16_t* out_e_ple_bf16,
                               int32_t next_ctx[2],
                               int num_threads) const {
    // Copy prev_ctx locally first so `prev_ctx == next_ctx` aliasing is completely safe.
    const int32_t init_ctx[2] = {
        prev_ctx ? prev_ctx[0] : eos_token_id_,
        prev_ctx ? prev_ctx[1] : eos_token_id_,
    };

    if (T <= 0) {
        if (next_ctx) {
            next_ctx[0] = init_ctx[0];
            next_ctx[1] = init_ctx[1];
        }
        return;
    }

    if (T <= 16 || num_threads == 1 || !pool_ || pool_->max_threads() <= 1) {
        gather_range_single(token_ids, T, init_ctx, 0, T, out_e_ple_bf16);
    } else {
        const int max_useful = std::max(1, (T + 15) / 16);
        const int req = (num_threads > 0) ? std::min(num_threads, max_useful)
                                          : std::min(pool_->max_threads(), max_useful);
        pool_->run(req, [&](int wid, int n_active) {
            const int beg = (T * wid) / n_active;
            const int end = (T * (wid + 1)) / n_active;
            gather_range_single(token_ids, T, init_ctx, beg, end, out_e_ple_bf16);
        });
    }

    if (next_ctx) {
        if (T == 1) {
            next_ctx[0] = init_ctx[1];
            next_ctx[1] = token_ids[0];
        } else {
            next_ctx[0] = token_ids[T - 2];
            next_ctx[1] = token_ids[T - 1];
        }
    }
}

void Qwen4PleHost::gather_from_ids_bf16(const int64_t* ids_t16,
                                        int T,
                                        uint16_t* out_e_ple_bf16,
                                        int num_threads) const {
    if (T <= 0) return;
    if (T <= 16 || num_threads == 1 || !pool_ || pool_->max_threads() <= 1) {
        gather_ids_range_single(ids_t16, 0, T, out_e_ple_bf16);
    } else {
        const int max_useful = std::max(1, (T + 15) / 16);
        const int req = (num_threads > 0) ? std::min(num_threads, max_useful)
                                          : std::min(pool_->max_threads(), max_useful);
        pool_->run(req, [&](int wid, int n_active) {
            const int beg = (T * wid) / n_active;
            const int end = (T * (wid + 1)) / n_active;
            gather_ids_range_single(ids_t16, beg, end, out_e_ple_bf16);
        });
    }
}

}  // namespace qwen4_direct
