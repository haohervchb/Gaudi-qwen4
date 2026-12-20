// SPDX-License-Identifier: Apache-2.0
// Gaudi2 Card Allowlist + Non-Blocking Flock + hl-smi Free-Memory Guard for Qwen4-35B-A3B-FP8.
//
// By default allows any valid Gaudi2 module_id in [0..7].
// On shared multi-card hosts, set QWEN4_ALLOWED_MODULES="0,1" (comma-separated) to restrict modules.
#pragma once

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <sys/file.h>
#include <unistd.h>
#include <utility>

namespace qwen4_direct {

static constexpr int64_t kMaxIdleCardMemMiB = 1024;

inline bool is_allowed_gaudi_module(int module_id) noexcept {
    if (module_id < 0 || module_id > 7) return false;
    const char* allow = std::getenv("QWEN4_ALLOWED_MODULES");
    if (!allow || !*allow) return true;
    const char* p = allow;
    while (*p) {
        while (*p == ' ' || *p == ',' || *p == '\t') ++p;
        if (!*p) break;
        char* end = nullptr;
        const long v = std::strtol(p, &end, 10);
        if (end == p) {
            while (*p && *p != ',') ++p;
            continue;
        }
        if (v == static_cast<long>(module_id)) return true;
        p = end;
    }
    return false;
}

class SafeGaudiCardGuard {
public:
    SafeGaudiCardGuard() = default;

    SafeGaudiCardGuard(int module_id, int fd, std::string lock_path, int64_t mem_used_mib) noexcept
        : module_id_(module_id), fd_(fd), lock_path_(std::move(lock_path)), mem_used_mib_(mem_used_mib) {}

    ~SafeGaudiCardGuard() { release(); }

    SafeGaudiCardGuard(const SafeGaudiCardGuard&) = delete;
    SafeGaudiCardGuard& operator=(const SafeGaudiCardGuard&) = delete;

    SafeGaudiCardGuard(SafeGaudiCardGuard&& other) noexcept
        : module_id_(other.module_id_),
          fd_(other.fd_),
          lock_path_(std::move(other.lock_path_)),
          mem_used_mib_(other.mem_used_mib_) {
        other.module_id_ = -1;
        other.fd_ = -1;
        other.mem_used_mib_ = -1;
    }

    SafeGaudiCardGuard& operator=(SafeGaudiCardGuard&& other) noexcept {
        if (this != &other) {
            release();
            module_id_ = other.module_id_;
            fd_ = other.fd_;
            lock_path_ = std::move(other.lock_path_);
            mem_used_mib_ = other.mem_used_mib_;
            other.module_id_ = -1;
            other.fd_ = -1;
            other.mem_used_mib_ = -1;
        }
        return *this;
    }

    void release() noexcept {
        if (fd_ >= 0) {
            (void)::flock(fd_, LOCK_UN);
            (void)::close(fd_);
            fd_ = -1;
        }
    }

    bool valid() const noexcept { return fd_ >= 0; }
    int module_id() const noexcept { return module_id_; }
    const std::string& lock_path() const noexcept { return lock_path_; }
    int64_t mem_used_mib() const noexcept { return mem_used_mib_; }

private:
    friend SafeGaudiCardGuard acquire_safe_gaudi_card(int module_id);
    int module_id_ = -1;
    int fd_ = -1;
    std::string lock_path_;
    int64_t mem_used_mib_ = -1;
};

// Validates module_id in [0..7] (and optional QWEN4_ALLOWED_MODULES), acquires non-blocking flock on
// /tmp/qwen4-gaudi-module-locks/gaudi-module<m>.lock, verifies hl-smi memory.used <= 1024 MiB,
// sets HABANA_VISIBLE_MODULES=<m> and HLS_MODULE_ID=<m>, and returns an RAII lock guard.
inline SafeGaudiCardGuard acquire_safe_gaudi_card(int module_id) {
    if (!is_allowed_gaudi_module(module_id)) {
        const char* allow = std::getenv("QWEN4_ALLOWED_MODULES");
        throw std::invalid_argument(
            "BLOCKED: module_id=" + std::to_string(module_id) +
            " is not allowed (valid range 0..7" +
            ((allow && *allow) ? (", QWEN4_ALLOWED_MODULES=" + std::string(allow)) : "") + ").");
    }

    const std::filesystem::path lock_dir("/tmp/qwen4-gaudi-module-locks");
    std::filesystem::create_directories(lock_dir);
    const std::string lock_path = (lock_dir / ("gaudi-module" + std::to_string(module_id) + ".lock")).string();

    const int fd = ::open(lock_path.c_str(), O_CREAT | O_RDWR, 0666);
    if (fd < 0) {
        throw std::runtime_error("acquire_safe_gaudi_card: failed to open lock file " + lock_path);
    }
    if (::flock(fd, LOCK_EX | LOCK_NB) != 0) {
        ::close(fd);
        throw std::runtime_error(
            "acquire_safe_gaudi_card: Gaudi2 module " + std::to_string(module_id) +
            " is already locked by another process (" + lock_path + ")");
    }

    // Wrap immediately in RAII guard so any error below releases the flock cleanly.
    SafeGaudiCardGuard guard(module_id, fd, lock_path, -1);

    // Check hl-smi memory.used <= 1024 MiB for this module_id before exposing it.
    FILE* pipe = ::popen("hl-smi -Q module_id,memory.used --format=csv,noheader,nounits 2>/dev/null", "r");
    if (!pipe) {
        throw std::runtime_error("acquire_safe_gaudi_card: failed to run hl-smi");
    }
    int64_t mem_used_mib = -1;
    char line[256];
    while (std::fgets(line, sizeof(line), pipe) != nullptr) {
        int mod = -1;
        long long mem = -1;
        if (std::sscanf(line, " %d , %lld", &mod, &mem) == 2 && mod == module_id) {
            mem_used_mib = static_cast<int64_t>(mem);
        }
    }
    const int rc = ::pclose(pipe);
    if (rc != 0 || mem_used_mib < 0) {
        throw std::runtime_error(
            "acquire_safe_gaudi_card: hl-smi failed or did not report module_id=" + std::to_string(module_id));
    }
    if (mem_used_mib > kMaxIdleCardMemMiB) {
        throw std::runtime_error(
            "acquire_safe_gaudi_card: Gaudi2 module " + std::to_string(module_id) +
            " is busy! hl-smi reports memory.used=" + std::to_string(mem_used_mib) +
            " MiB > " + std::to_string(kMaxIdleCardMemMiB) + " MiB limit.");
    }

    const std::string mod_str = std::to_string(module_id);
    if (::setenv("HABANA_VISIBLE_MODULES", mod_str.c_str(), 1) != 0 ||
        ::setenv("HLS_MODULE_ID", mod_str.c_str(), 1) != 0) {
        throw std::runtime_error("acquire_safe_gaudi_card: setenv failed for module_id=" + mod_str);
    }

    guard.mem_used_mib_ = mem_used_mib;
    return guard;
}

}  // namespace qwen4_direct
