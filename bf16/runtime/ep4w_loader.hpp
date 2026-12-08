// SPDX-License-Identifier: Apache-2.0
// Zero-copy mmap reader for pre-packed 4096-byte aligned binary weight files (magic "EP4W0001", v1).
#pragma once

#include "direct_runtime.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace ep4_direct {

static constexpr char kEp4wMagic[8] = {'E', 'P', '4', 'W', '0', '0', '0', '1'};
static constexpr uint32_t kEp4wVersion = 1;
static constexpr uint64_t kEp4wHeaderSize = 64;
static constexpr uint64_t kEp4wAlign = 4096;

struct Ep4wHeader {
    char magic[8];
    uint64_t manifest_offset;
    uint64_t manifest_len;
    uint64_t data_offset;
    uint64_t data_nbytes;
    uint32_t version;
    uint32_t flags;
    uint32_t rank;
    uint32_t world_size;
    uint64_t reserved;
};
static_assert(sizeof(Ep4wHeader) == 64, "Ep4wHeader must be exactly 64 bytes");

struct Ep4wTensorEntry {
    std::string name;
    std::string dtype_str;
    DType dtype = DType::U8;
    std::vector<int64_t> shape;
    uint64_t offset = 0;  // relative to header.data_offset, 4096-byte aligned
    uint64_t nbytes = 0;

    uint64_t numel() const {
        if (shape.empty()) return 0;
        uint64_t n = 1;
        for (int64_t d : shape) n *= static_cast<uint64_t>(d);
        return n;
    }
};

struct Ep4wManifest {
    std::string format;
    uint32_t version = 1;
    uint32_t rank = 0;
    uint32_t world_size = 1;
    uint64_t align = 4096;
    uint64_t data_offset = 0;
    uint64_t data_nbytes = 0;
    std::vector<Ep4wTensorEntry> tensors;
};

class Ep4wLoader {
public:
    explicit Ep4wLoader(const std::string& path, bool sequential_hint = true);
    ~Ep4wLoader();
    Ep4wLoader(const Ep4wLoader&) = delete;
    Ep4wLoader& operator=(const Ep4wLoader&) = delete;

    const std::string& path() const { return path_; }
    const Ep4wHeader& header() const { return header_; }
    const Ep4wManifest& manifest() const { return manifest_; }
    uint64_t file_size() const { return file_size_; }

    bool has(const std::string& name) const;
    const Ep4wTensorEntry* find_entry(const std::string& name) const;
    // Zero-copy pointer into mmap payload for `name` (valid while Ep4wLoader lives).
    const void* host_ptr(const std::string& name) const;
    // Direct pread() into caller buffer (zero mmap page faults).
    void pread_entry(const Ep4wTensorEntry& entry, void* dst) const;

private:
    std::string path_;
    int fd_ = -1;
    void* mapped_ = nullptr;
    uint64_t file_size_ = 0;
    Ep4wHeader header_{};
    Ep4wManifest manifest_{};
    std::unordered_map<std::string, size_t> index_;

    void close_mmap() noexcept;
};

}  // namespace ep4_direct
