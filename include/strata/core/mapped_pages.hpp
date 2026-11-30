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

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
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

/// Whether buffered file-tier self-mmap resident pages are counted as reclaimable in RAM budget calculations
/// (XESTRATA_SELF_MMAP_RECLAIM_CREDIT=0 disables; enabled by default).
inline bool self_mmap_reclaim_credit_enabled() noexcept {
    static const bool enabled = [] {
        const char* e = strata::env_get("SELF_MMAP_RECLAIM_CREDIT");
        return e == nullptr || e[0] != '0';
    }();
    return enabled;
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

/// Estimates resident (reclaimable, unlocked) bytes inside a read-only file mapping [p, p + n).
/// Uses full mincore for ranges <= 4 MiB on Linux and strided sampling (default 256 KiB) for multi-GB mappings so
/// probing a 30+ GiB file takes only a few milliseconds. Locked pages are excluded on Windows (K32QueryWorkingSetEx).
inline size_t probe_resident_mapped_bytes(const void* p, size_t n, size_t stride = 256u << 10) noexcept {
    if (p == nullptr || n == 0) return 0;
#ifdef _WIN32
    constexpr size_t kPage = 4096;
    const size_t step = stride < kPage ? kPage : ((stride + kPage - 1) / kPage * kPage);
    const uint64_t count = (static_cast<uint64_t>(n) + step - 1) / step;
    if (count == 0 || count > (0x7fffffffull / sizeof(PSAPI_WORKING_SET_EX_INFORMATION))) return 0;
    // x64 has one calling convention, so omit WINAPI (which expands to __stdcall and warns in SYCL device passes)
    using QueryWsExFn = BOOL(*)(HANDLE, PVOID, DWORD);
    static const QueryWsExFn query_ws_ex = [] {
        HMODULE k32 = GetModuleHandleA("kernel32.dll");
        return k32 != nullptr ? reinterpret_cast<QueryWsExFn>(reinterpret_cast<void*>(GetProcAddress(k32, "K32QueryWorkingSetEx")))
                              : nullptr;
    }();
    if (query_ws_ex == nullptr) return 0;
    std::vector<PSAPI_WORKING_SET_EX_INFORMATION> ws(static_cast<size_t>(count));
    const uintptr_t base_addr = reinterpret_cast<uintptr_t>(p);
    for (uint64_t i = 0; i < count; ++i) {
        ws[static_cast<size_t>(i)].VirtualAddress =
            reinterpret_cast<PVOID>((base_addr + static_cast<uintptr_t>(i * step)) & ~static_cast<uintptr_t>(kPage - 1));
    }
    if (!query_ws_ex(GetCurrentProcess(), ws.data(),
                     static_cast<DWORD>(count * sizeof(PSAPI_WORKING_SET_EX_INFORMATION)))) {
        return 0;
    }
    uint64_t valid = 0;
    for (const auto& entry : ws) {
        if (entry.VirtualAttributes.Valid && !entry.VirtualAttributes.Locked) ++valid;
    }
    const uint64_t est = valid * static_cast<uint64_t>(step);
    return static_cast<size_t>(std::min<uint64_t>(n, est));
#else
    static const size_t kPage = [] {
        const long ps = sysconf(_SC_PAGESIZE);
        return ps > 4096 ? static_cast<size_t>(ps) : size_t{4096};
    }();
    const uintptr_t base_addr = reinterpret_cast<uintptr_t>(p);
    const uintptr_t aligned_start = base_addr & ~(static_cast<uintptr_t>(kPage) - 1);
    const uintptr_t aligned_end = (base_addr + n + kPage - 1) & ~(static_cast<uintptr_t>(kPage) - 1);
    if (aligned_end <= aligned_start) return 0;
    const size_t span = static_cast<size_t>(aligned_end - aligned_start);
#if defined(__linux__)
    // Read /proc/self/smaps for VMAs overlapping [aligned_start, aligned_end): gives exact process-mapped Rss minus
    // Locked bytes, so MADV_DONTNEED (release_mapped_pages) immediately drops the count to 0 and mlocked pages are
    // never credited as reclaimable.
    if (std::FILE* f = std::fopen("/proc/self/smaps", "r")) {
        char line[512];
        bool in_vma = false;
        uint64_t vma_rss = 0;
        uint64_t vma_locked = 0;
        uint64_t vma_overlap = 0;
        uint64_t vma_len = 0;
        uint64_t total = 0;
        auto flush_vma = [&]() {
            if (!in_vma || vma_len == 0) return;
            const uint64_t evictable = vma_rss > vma_locked ? vma_rss - vma_locked : 0;
            if (vma_overlap >= vma_len) {
                total += evictable;
            } else {
                // Proportional estimate when only part of a VMA is requested.
                total += static_cast<uint64_t>((static_cast<double>(evictable) * static_cast<double>(vma_overlap)) /
                                               static_cast<double>(vma_len));
            }
            in_vma = false;
            vma_rss = vma_locked = vma_overlap = vma_len = 0;
        };
        while (std::fgets(line, sizeof line, f) != nullptr) {
            // VMA header lines start with hex address range "start-end perms ...".
            char* dash = nullptr;
            const unsigned long long s = std::strtoull(line, &dash, 16);
            if (dash != line && *dash == '-') {
                flush_vma();
                char* after = nullptr;
                const unsigned long long e = std::strtoull(dash + 1, &after, 16);
                if (after != dash + 1 && *after == ' ' && e > s) {
                    const uintptr_t ov_s = std::max<uintptr_t>(aligned_start, static_cast<uintptr_t>(s));
                    const uintptr_t ov_e = std::min<uintptr_t>(aligned_end, static_cast<uintptr_t>(e));
                    if (ov_e > ov_s) {
                        in_vma = true;
                        vma_overlap = static_cast<uint64_t>(ov_e - ov_s);
                        vma_len = static_cast<uint64_t>(e - s);
                    }
                }
            } else if (in_vma) {
                if (std::strncmp(line, "Rss:", 4) == 0) {
                    vma_rss = static_cast<uint64_t>(std::strtoull(line + 4, nullptr, 10)) * 1024ull;
                } else if (std::strncmp(line, "Locked:", 7) == 0) {
                    vma_locked = static_cast<uint64_t>(std::strtoull(line + 7, nullptr, 10)) * 1024ull;
                }
            }
        }
        flush_vma();
        std::fclose(f);
        (void) stride;
        return static_cast<size_t>(std::min<uint64_t>(n, total));
    }
#endif
    const size_t step = stride < kPage ? kPage : ((stride + kPage - 1) / kPage * kPage);
    if (span <= (size_t{4} << 20) || step <= kPage) {
        const size_t pages = span / kPage;
        std::vector<unsigned char> vec(pages, 0);
        if (mincore(reinterpret_cast<void*>(aligned_start), span, vec.data()) != 0) return 0;
        size_t resident = 0;
        for (unsigned char v : vec) resident += (v & 1u);
        return std::min<size_t>(n, resident * kPage);
    }
    size_t sampled_resident = 0;
    for (size_t off = 0; off < span; off += step) {
        unsigned char v = 0;
        if (mincore(reinterpret_cast<void*>(aligned_start + off), kPage, &v) == 0 && (v & 1u) != 0)
            ++sampled_resident;
    }
    return std::min<size_t>(n, sampled_resident * step);
#endif
}

namespace detail {
struct ReclaimableMappingRegistry {
    std::mutex mu;
    std::vector<std::pair<const void*, size_t>> entries;
};

inline ReclaimableMappingRegistry& reclaimable_mappings() {
    static ReclaimableMappingRegistry reg;
    return reg;
}
}  // namespace detail

/// Registers a read-only buffered file-tier mapping whose resident pages are reclaimable on demand.
inline void register_reclaimable_mapping(const void* base, size_t bytes) {
    if (base == nullptr || bytes == 0) return;
    auto& reg = detail::reclaimable_mappings();
    std::lock_guard<std::mutex> lk(reg.mu);
    for (auto& e : reg.entries) {
        if (e.first == base) {
            e.second = bytes;
            return;
        }
    }
    reg.entries.emplace_back(base, bytes);
}

/// Unregisters a buffered file-tier mapping before it is unmapped or switched to unbuffered I/O.
inline void unregister_reclaimable_mapping(const void* base) {
    if (base == nullptr) return;
    auto& reg = detail::reclaimable_mappings();
    std::lock_guard<std::mutex> lk(reg.mu);
    reg.entries.erase(
        std::remove_if(reg.entries.begin(), reg.entries.end(),
                       [base](const std::pair<const void*, size_t>& e) { return e.first == base; }),
        reg.entries.end());
}

/// Total resident reclaimable bytes currently held across all registered buffered file-tier self-mmaps.
/// Returns 0 when XESTRATA_SELF_MMAP_RECLAIM_CREDIT=0.
inline uint64_t reclaimable_self_mapped_bytes() noexcept {
    if (!self_mmap_reclaim_credit_enabled()) return 0;
    std::vector<std::pair<const void*, size_t>> snap;
    {
        auto& reg = detail::reclaimable_mappings();
        std::lock_guard<std::mutex> lk(reg.mu);
        snap = reg.entries;
    }
    uint64_t total = 0;
    for (const auto& [ptr, bytes] : snap) {
        const size_t r = probe_resident_mapped_bytes(ptr, bytes);
        total += static_cast<uint64_t>(r);
    }
    return total;
}

/// Releases resident pages across all registered buffered file-tier self-mmaps back to the OS.
inline size_t release_all_reclaimable_mappings() noexcept {
    std::vector<std::pair<const void*, size_t>> snap;
    {
        auto& reg = detail::reclaimable_mappings();
        std::lock_guard<std::mutex> lk(reg.mu);
        snap = reg.entries;
    }
    size_t total = 0;
    for (const auto& [ptr, bytes] : snap) total += release_mapped_pages(ptr, bytes);
    return total;
}

}  // namespace strata::core
