// SPDX-License-Identifier: Apache-2.0
// Zero-copy mmap reader for pre-packed 4096-byte aligned binary weight files (magic "EP4W0001", v1).
#include "ep4w_loader.hpp"

#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <variant>

namespace ep4_direct {

namespace {

// ----------------------------------------------------------------------------- Minimal Zero-Dependency JSON Parser

struct JsonVal {
    using Object = std::map<std::string, JsonVal>;
    using Array = std::vector<JsonVal>;
    std::variant<std::nullptr_t, bool, int64_t, double, std::string, Array, Object> v = nullptr;

    bool is_string() const { return std::holds_alternative<std::string>(v); }
    bool is_array() const { return std::holds_alternative<Array>(v); }
    bool is_object() const { return std::holds_alternative<Object>(v); }

    const std::string& as_str() const { return std::get<std::string>(v); }
    const Array& as_arr() const { return std::get<Array>(v); }
    const Object& as_obj() const { return std::get<Object>(v); }

    int64_t as_i64(int64_t def = 0) const {
        if (auto* p = std::get_if<int64_t>(&v)) return *p;
        if (auto* d = std::get_if<double>(&v)) return static_cast<int64_t>(*d);
        return def;
    }
    uint64_t as_u64(uint64_t def = 0) const {
        const int64_t x = as_i64(-1);
        return x >= 0 ? static_cast<uint64_t>(x) : def;
    }

    const JsonVal* get(const std::string& key) const {
        if (!is_object()) return nullptr;
        const auto& obj = as_obj();
        auto it = obj.find(key);
        return it == obj.end() ? nullptr : &it->second;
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
            throw std::runtime_error("ep4w_loader: trailing bytes after JSON manifest");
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
        if (p_ >= end_) throw std::runtime_error("ep4w_loader: unexpected EOF in JSON manifest");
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
        throw std::runtime_error(std::string("ep4w_loader: unexpected JSON token '") + c + "'");
    }

    JsonVal parse_object() {
        take();  // '{'
        JsonVal::Object obj;
        skip_ws();
        if (peek() == '}') {
            take();
            return JsonVal{std::move(obj)};
        }
        while (true) {
            skip_ws();
            if (peek() != '"') throw std::runtime_error("ep4w_loader: expected string key in JSON object");
            std::string key = parse_string();
            skip_ws();
            if (take() != ':') throw std::runtime_error("ep4w_loader: expected ':' in JSON object");
            JsonVal val = parse_value();
            obj.emplace(std::move(key), std::move(val));
            skip_ws();
            const char sep = take();
            if (sep == '}') break;
            if (sep != ',') throw std::runtime_error("ep4w_loader: expected ',' or '}' in JSON object");
        }
        return JsonVal{std::move(obj)};
    }

    JsonVal parse_array() {
        take();  // '['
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
            if (sep != ',') throw std::runtime_error("ep4w_loader: expected ',' or ']' in JSON array");
        }
        return JsonVal{std::move(arr)};
    }

    std::string parse_string() {
        if (take() != '"') throw std::runtime_error("ep4w_loader: expected '\"'");
        std::string out;
        while (p_ < end_) {
            const char c = *p_++;
            if (c == '"') return out;
            if (c != '\\') {
                out.push_back(c);
                continue;
            }
            if (p_ >= end_) throw std::runtime_error("ep4w_loader: truncated string escape in JSON");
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
                    if (end_ - p_ < 4) throw std::runtime_error("ep4w_loader: truncated \\u escape");
                    uint32_t cp = 0;
                    for (int i = 0; i < 4; ++i) {
                        char h = *p_++;
                        cp <<= 4;
                        if (h >= '0' && h <= '9') cp |= uint32_t(h - '0');
                        else if (h >= 'a' && h <= 'f') cp |= uint32_t(h - 'a' + 10);
                        else if (h >= 'A' && h <= 'F') cp |= uint32_t(h - 'A' + 10);
                        else throw std::runtime_error("ep4w_loader: invalid hex in \\u escape");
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
                    throw std::runtime_error(std::string("ep4w_loader: bad JSON escape \\") + e);
            }
        }
        throw std::runtime_error("ep4w_loader: unterminated JSON string");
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
        throw std::runtime_error("ep4w_loader: invalid boolean literal in JSON");
    }

    JsonVal parse_null() {
        if (end_ - p_ >= 4 && std::memcmp(p_, "null", 4) == 0) {
            p_ += 4;
            return JsonVal{nullptr};
        }
        throw std::runtime_error("ep4w_loader: invalid null literal in JSON");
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

DType parse_ep4w_dtype(const std::string& dt) {
    if (dt == "u8" || dt == "uint8") return DType::U8;
    if (dt == "bf16" || dt == "bfloat16") return DType::BF16;
    if (dt == "f16" || dt == "float16") return DType::F16;
    if (dt == "f32" || dt == "float32") return DType::F32;
    if (dt == "i32" || dt == "int32") return DType::I32;
    if (dt == "i64" || dt == "int64") return DType::I64;
    if (dt == "i16" || dt == "int16") return DType::I16;
    if (dt == "i8" || dt == "int8") return DType::I8;
    throw std::runtime_error("ep4w_loader: unsupported dtype '" + dt + "'");
}

std::vector<int64_t> parse_shape_arr(const JsonVal* v) {
    std::vector<int64_t> out;
    if (!v || !v->is_array()) return out;
    out.reserve(v->as_arr().size());
    for (const auto& elem : v->as_arr()) out.push_back(elem.as_i64());
    return out;
}

std::string get_str(const JsonVal& obj, const std::string& key, const std::string& def = "") {
    const auto* v = obj.get(key);
    return (v && v->is_string()) ? v->as_str() : def;
}

uint32_t get_u32(const JsonVal& obj, const std::string& key, uint32_t def = 0) {
    const auto* v = obj.get(key);
    return v ? static_cast<uint32_t>(v->as_u64(def)) : def;
}

uint64_t get_u64(const JsonVal& obj, const std::string& key, uint64_t def = 0) {
    const auto* v = obj.get(key);
    return v ? v->as_u64(def) : def;
}

void pread_full(int fd, void* dst, uint64_t len, uint64_t file_off) {
    auto* p = static_cast<uint8_t*>(dst);
    uint64_t done = 0;
    while (done < len) {
        const ssize_t n = ::pread(fd, p + done, static_cast<size_t>(len - done), static_cast<off_t>(file_off + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error(std::string("ep4w_loader: pread failed: ") + std::strerror(errno));
        }
        if (n == 0) {
            throw std::runtime_error("ep4w_loader: unexpected EOF during pread");
        }
        done += static_cast<uint64_t>(n);
    }
}

}  // namespace

// ----------------------------------------------------------------------------- Ep4wLoader Implementation

Ep4wLoader::Ep4wLoader(const std::string& path, bool sequential_hint) : path_(path) {
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        throw std::runtime_error("ep4w_loader: failed to open '" + path + "'");
    }
    struct stat st{};
    if (::fstat(fd_, &st) != 0) {
        close_mmap();
        throw std::runtime_error("ep4w_loader: fstat failed for '" + path + "'");
    }
    file_size_ = static_cast<uint64_t>(st.st_size);
    if (file_size_ < kEp4wHeaderSize) {
        close_mmap();
        throw std::runtime_error("ep4w_loader: file too small (< 64 B): '" + path + "'");
    }
    if (sequential_hint) {
        (void)::posix_fadvise(fd_, 0, 0, POSIX_FADV_SEQUENTIAL);
    }

    mapped_ = ::mmap(nullptr, static_cast<size_t>(file_size_), PROT_READ, MAP_PRIVATE, fd_, 0);
    if (mapped_ == MAP_FAILED) {
        mapped_ = nullptr;
        close_mmap();
        throw std::runtime_error("ep4w_loader: mmap failed for '" + path + "'");
    }
    if (sequential_hint) {
        (void)::madvise(mapped_, static_cast<size_t>(file_size_), MADV_SEQUENTIAL);
    }

    std::memcpy(&header_, mapped_, sizeof(Ep4wHeader));
    if (std::memcmp(header_.magic, kEp4wMagic, sizeof(kEp4wMagic)) != 0) {
        close_mmap();
        throw std::runtime_error("ep4w_loader: invalid magic in '" + path + "' (expected EP4W0001)");
    }
    if (header_.version != kEp4wVersion) {
        close_mmap();
        throw std::runtime_error("ep4w_loader: unsupported version " + std::to_string(header_.version));
    }
    if (header_.manifest_offset != kEp4wHeaderSize) {
        close_mmap();
        throw std::runtime_error("ep4w_loader: unexpected manifest_offset " + std::to_string(header_.manifest_offset));
    }
    if (header_.manifest_offset + header_.manifest_len > header_.data_offset ||
        header_.data_offset > file_size_ ||
        header_.data_offset + header_.data_nbytes > file_size_) {
        close_mmap();
        throw std::runtime_error("ep4w_loader: corrupt header offsets in '" + path + "'");
    }
    if ((header_.data_offset % kEp4wAlign) != 0) {
        close_mmap();
        throw std::runtime_error("ep4w_loader: data_offset not 4096-byte aligned");
    }

    const char* json_ptr = static_cast<const char*>(mapped_) + header_.manifest_offset;
    JsonVal root = JsonParser(json_ptr, static_cast<size_t>(header_.manifest_len)).parse();
    if (!root.is_object()) {
        close_mmap();
        throw std::runtime_error("ep4w_loader: manifest root is not a JSON object");
    }

    manifest_.format = get_str(root, "format", "ep4w-1");
    manifest_.version = get_u32(root, "version", header_.version);
    manifest_.rank = get_u32(root, "rank", header_.rank);
    manifest_.world_size = get_u32(root, "world_size", header_.world_size);
    manifest_.align = get_u64(root, "align", kEp4wAlign);
    manifest_.data_offset = get_u64(root, "data_offset", header_.data_offset);
    manifest_.data_nbytes = get_u64(root, "data_nbytes", header_.data_nbytes);

    const auto* tensors_val = root.get("tensors");
    if (!tensors_val || !tensors_val->is_array()) {
        close_mmap();
        throw std::runtime_error("ep4w_loader: manifest missing 'tensors' array");
    }

    manifest_.tensors.reserve(tensors_val->as_arr().size());
    index_.reserve(tensors_val->as_arr().size() * 2);

    for (const auto& item : tensors_val->as_arr()) {
        if (!item.is_object()) continue;
        Ep4wTensorEntry e;
        e.name = get_str(item, "name");
        e.dtype_str = get_str(item, "dtype");
        e.dtype = parse_ep4w_dtype(e.dtype_str);
        e.shape = parse_shape_arr(item.get("shape"));
        e.offset = get_u64(item, "offset", 0);
        e.nbytes = get_u64(item, "nbytes", 0);

        if (e.name.empty()) {
            close_mmap();
            throw std::runtime_error("ep4w_loader: tensor entry with empty name");
        }
        if ((e.offset % manifest_.align) != 0) {
            close_mmap();
            throw std::runtime_error("ep4w_loader: tensor '" + e.name + "' offset not aligned to " +
                                     std::to_string(manifest_.align));
        }
        if (e.offset + e.nbytes > header_.data_nbytes) {
            close_mmap();
            throw std::runtime_error("ep4w_loader: tensor '" + e.name + "' exceeds data_nbytes");
        }
        const uint64_t expected_bytes = e.numel() * dtype_bytes(e.dtype);
        if (!e.shape.empty() && expected_bytes != e.nbytes) {
            close_mmap();
            throw std::runtime_error("ep4w_loader: tensor '" + e.name + "' nbytes=" + std::to_string(e.nbytes) +
                                     " != prod(shape)*elem_size=" + std::to_string(expected_bytes));
        }

        index_[e.name] = manifest_.tensors.size();
        manifest_.tensors.push_back(std::move(e));
    }
}

Ep4wLoader::~Ep4wLoader() { close_mmap(); }

void Ep4wLoader::close_mmap() noexcept {
    if (mapped_) {
        (void)::munmap(mapped_, static_cast<size_t>(file_size_));
        mapped_ = nullptr;
    }
    if (fd_ >= 0) {
        (void)::close(fd_);
        fd_ = -1;
    }
}

bool Ep4wLoader::has(const std::string& name) const { return index_.find(name) != index_.end(); }

const Ep4wTensorEntry* Ep4wLoader::find_entry(const std::string& name) const {
    auto it = index_.find(name);
    return it == index_.end() ? nullptr : &manifest_.tensors[it->second];
}

const void* Ep4wLoader::host_ptr(const std::string& name) const {
    const auto* e = find_entry(name);
    if (!e) throw std::runtime_error("ep4w_loader: missing tensor '" + name + "'");
    return static_cast<const uint8_t*>(mapped_) + header_.data_offset + e->offset;
}

void Ep4wLoader::pread_entry(const Ep4wTensorEntry& entry, void* dst) const {
    if (entry.nbytes == 0) return;
    pread_full(fd_, dst, entry.nbytes, header_.data_offset + entry.offset);
}

}  // namespace ep4_direct
