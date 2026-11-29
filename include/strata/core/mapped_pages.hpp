// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// Give the pages of a copied-out range of a read-only file mapping back to the OS (GGUF / pack loaders).
//
// A GGUF is mmapped read-only and tensors are copied out of the mapping (trunk weights, VRAM upload buffers,
// host expert arenas). The mapped pages otherwise stay in the process's resident set alongside the copies,
// doubling peak RSS. Dropping the whole pages inside an already-copied range removes them from the process
// (they stay in the OS page cache, reclaimable, and fault back in if read again).
// XESTRATA_KEEP_MAPPED_PAGES=1 turns this off.
#pragma once

#include "strata/platform/env.hpp"

#include <cstddef>
#include <cstdint>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace strata::core {

inline bool keep_mapped_pages() {
    static const bool keep = [] {
        const char* e = strata::env_get("KEEP_MAPPED_PAGES");
        return e != nullptr && e[0] == '1';
    }();
    return keep;
}

// Only whole pages inside [p, p + n) are released (rounded inward, so a neighbour's page that is still to be read is never dropped).
// Returns the number of bytes handed back (0 when off, too small, or the OS call failed).
inline size_t release_mapped_pages(const void* p, size_t n) noexcept {
    if (!p || n == 0 || keep_mapped_pages()) return 0;
#ifdef _WIN32
    constexpr uintptr_t kPage = 4096;
#else
    static const uintptr_t kPage = [] {
        const long ps = sysconf(_SC_PAGESIZE);
        return ps > 4096 ? static_cast<uintptr_t>(ps) : uintptr_t{4096};
    }();
#endif
    const uintptr_t b = (reinterpret_cast<uintptr_t>(p) + kPage - 1) & ~(kPage - 1);
    const uintptr_t e = (reinterpret_cast<uintptr_t>(p) + n) & ~(kPage - 1);
    if (e <= b) return 0;
#ifdef _WIN32
    // VirtualUnlock on pages that are not locked trims them from the working set (and reports ERROR_NOT_LOCKED, which is expected here).
    VirtualUnlock(reinterpret_cast<void*>(b), static_cast<SIZE_T>(e - b));
    return static_cast<size_t>(e - b);
#else
    return madvise(reinterpret_cast<void*>(b), static_cast<size_t>(e - b), MADV_DONTNEED) == 0 ? static_cast<size_t>(e - b) : 0;
#endif
}

}  // namespace strata::core
