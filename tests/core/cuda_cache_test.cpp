// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// cuda_code_cache: defaults CUDA_CACHE_MAXSIZE to 4 GiB when unset and preserves a user-set value (CPU only).
#include "strata/core/runtime.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

bool clear_env(const char* name) {
#if defined(_WIN32)
    return _putenv_s(name, "") == 0;
#else
    return unsetenv(name) == 0;
#endif
}

bool set_env(const char* name, const char* value) {
#if defined(_WIN32)
    return _putenv_s(name, value) == 0;
#else
    return setenv(name, value, 1) == 0;
#endif
}

}  // namespace

int main() {
    if (!clear_env("CUDA_CACHE_MAXSIZE")) {
        std::printf("failed to unset CUDA_CACHE_MAXSIZE\n");
        return 1;
    }
    strata::core::cuda_code_cache();
    const char* got = std::getenv("CUDA_CACHE_MAXSIZE");
    if (got == nullptr || std::strcmp(got, "4294967296") != 0) {
        std::printf("expected default 4294967296, got %s\n", got != nullptr ? got : "<null>");
        return 1;
    }

    for (const char* kept : {"536870912", "0"}) {
        if (!set_env("CUDA_CACHE_MAXSIZE", kept)) {
            std::printf("failed to set CUDA_CACHE_MAXSIZE=%s\n", kept);
            return 1;
        }
        strata::core::cuda_code_cache();
        got = std::getenv("CUDA_CACHE_MAXSIZE");
        if (got == nullptr || std::strcmp(got, kept) != 0) {
            std::printf("expected preserved %s, got %s\n", kept, got != nullptr ? got : "<null>");
            return 1;
        }
    }

    std::printf("SUMMARY cuda_cache default=4294967296 preserved=2 passed\n");
    return 0;
}
