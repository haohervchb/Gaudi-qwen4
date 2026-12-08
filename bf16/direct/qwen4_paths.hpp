// SPDX-License-Identifier: Apache-2.0
// Portable runtime path resolution for Gaudi-qwen4/bf16 (zero hardcoded user paths!).
#pragma once

#include <cstdlib>
#include <filesystem>
#include <string>
#include <unistd.h>

namespace qwen4_direct {

inline std::string bf16_root() {
    if (const char* env = std::getenv("QWEN4_BF16_ROOT"); env && *env) {
        return std::string(env);
    }
    char exe[4096]{};
    const ssize_t n = ::readlink("/proc/self/exe", exe, sizeof(exe) - 1);
    if (n > 0) {
        exe[n] = '\0';
        std::filesystem::path p = std::filesystem::path(exe).parent_path();
        for (int i = 0; i < 6 && !p.empty(); ++i) {
            if (std::filesystem::exists(p / "runtime" / "scal-gaudi2-direct.json")) {
                return p.string();
            }
            if (std::filesystem::exists(p / "bf16" / "runtime" / "scal-gaudi2-direct.json")) {
                return (p / "bf16").string();
            }
            p = p.parent_path();
        }
    }
#ifdef QWEN4_BF16_DEFAULT_ROOT
    return std::string(QWEN4_BF16_DEFAULT_ROOT);
#else
    return ".";
#endif
}

inline std::string bf16_path(const std::string& rel) {
    return (std::filesystem::path(bf16_root()) / rel).string();
}

inline std::string packs_dir() {
    if (const char* env = std::getenv("QWEN4_PACK_DIR"); env && *env) {
        return std::string(env);
    }
    const std::filesystem::path local_packs = std::filesystem::path(bf16_root()) / "packs";
    if (std::filesystem::exists(local_packs)) return local_packs.string();
    if (const char* home = std::getenv("HOME"); home && *home) {
        const std::filesystem::path home_packs = std::filesystem::path(home) / "qwen4_bf16_packs";
        if (std::filesystem::exists(home_packs)) return home_packs.string();
    }
    return local_packs.string();
}

inline std::string pack_path(const std::string& filename) {
    return (std::filesystem::path(packs_dir()) / filename).string();
}

}  // namespace qwen4_direct
