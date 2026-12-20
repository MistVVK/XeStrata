// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 Edge0
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT AND Apache-2.0
// XeStrata adapted Edge0's latent_cpu_run for its expert pool without the diagnostics.
// src/core/expert_source.cpp - the adapter.  See the header for the three clauses of the contract.
#include "strata/core/expert_source.hpp"
#include "strata/core/auto_pick.hpp"
#include "strata/core/conversation_memory.hpp"
#include "strata/core/foresight_swap.hpp"
#include "strata/core/mapped_pages.hpp"
#include "strata/core/remote_experts.hpp"

#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/artifact/gguf_reader.hpp"

#include "strata/core/pinned.hpp"
#include "strata/core/device.hpp"
#include "strata/core/hip_arena.hpp"
#include "strata/platform/aux_cpus.hpp"
#include "strata/platform/memory.hpp"
#include "strata/platform/thread_name.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/quantize_act.hpp"
#include "strata/kernels/s2_expert_grouped.hpp"
#include "strata/kernels/window_limits.hpp"
#include "strata/kernels/cpu/kq_avx2.hpp"
#include "strata/kernels/cpu/latent_rows.hpp"
#include "strata/kernels/cpu/iq_avx2.hpp"
#include "strata/core/latent.hpp"

#include "strata/core/gpu.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/runtime.hpp"
#include "strata/platform/env.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <filesystem>
#include <sstream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX   // std::numeric_limits<T>::max() below
#endif
#include <windows.h>
#include <io.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#if defined(__linux__)
#include <linux/aio_abi.h>
#include <sys/syscall.h>
#endif
#endif

// a 64-bit seek (as in pinned.cu): the 32-bit `fseek` wraps past 4 GiB, and the spelling differs per platform
#ifndef STRATA_FSEEK64
#if defined(_WIN32)
#define STRATA_FSEEK64(f, o) _fseeki64((f), (long long) (o), SEEK_SET)
#else
#define STRATA_FSEEK64(f, o) fseeko((f), (off_t) (o), SEEK_SET)
#endif
#endif

namespace strata::core {

namespace detail {

bool cgroup_available_bytes(uint64_t limit, const CgroupMemoryStat& stat, uint64_t& bytes) {
    bytes = 0;
    if (!stat.valid) return false;

    // memory.stat's counters can race memory.current, so bound them to charged usage first.  The whole clean page
    // cache is reclaimable, as MemAvailable counts active file pages too, less what the kernel keeps (upstream
    // 82c80ac4d: a container whose own reads left active cache was judged short of RAM, 1.2 GiB available instead of
    // about 11 in a 32 GiB group).
    uint64_t reclaimable = std::min(std::max(stat.file, stat.inactive_file), stat.current);
    reclaimable = stat.file_dirty >= reclaimable ? 0 : reclaimable - stat.file_dirty;
    reclaimable = stat.file_writeback >= reclaimable ? 0 : reclaimable - stat.file_writeback;
    reclaimable -= std::min(reclaimable / 2, limit / 64);

    // Reclaiming clean file pages reduces usage; saturating subtraction also handles a transient over-limit read.
    const uint64_t usage_after_reclaim = stat.current - reclaimable;
    bytes = usage_after_reclaim < limit ? limit - usage_after_reclaim : 0;
    return true;
}

bool make_cache_complement_plan(
    int64_t n_layers, int64_t n_expert, const std::vector<uint64_t>& blob_sizes,
    const std::vector<std::pair<int32_t, int32_t>>& primary_gpu_pairs,
    const std::vector<std::pair<int32_t, int32_t>>& additional_gpu_pairs,
    std::vector<uint64_t>& offsets, uint64_t& bytes, std::string& err) {
    offsets.clear();
    bytes = 0;
    err.clear();
    if (n_layers <= 0 || n_expert <= 0) {
        err = "FileExpertSource: invalid geometry for the cache complement plan";
        return false;
    }
    if ((uint64_t) n_layers > (uint64_t) std::numeric_limits<size_t>::max() / (uint64_t) n_expert) {
        err = "FileExpertSource: cache complement index table is too large";
        return false;
    }
    const size_t count = (size_t) n_layers * (size_t) n_expert;
    if (blob_sizes.size() != count) {
        err = "FileExpertSource: cache complement size table does not match the geometry";
        return false;
    }
    std::vector<uint8_t> omitted(count, 0);
    auto mark_pairs = [&](const std::vector<std::pair<int32_t, int32_t>>& pairs, uint8_t bit,
                          const char* label) -> bool {
        for (const auto& pair : pairs) {
            if (pair.first < 0 || pair.second < 0 || pair.first >= n_layers || pair.second >= n_expert) {
                err = std::string("FileExpertSource: ") + label + " pair is outside the expert geometry";
                return false;
            }
            const size_t index = (size_t) pair.first * (size_t) n_expert + (size_t) pair.second;
            if ((omitted[index] & bit) != 0) {
                err = std::string("FileExpertSource: duplicate ") + label + " pair in the cache complement plan";
                return false;
            }
            if (bit == 2 && (omitted[index] & 1) != 0) {
                err = "FileExpertSource: the primary and additional GPU expert tiers overlap";
                return false;
            }
            omitted[index] |= bit;
        }
        return true;
    };
    if (!mark_pairs(primary_gpu_pairs, 1, "primary GPU") ||
        !mark_pairs(additional_gpu_pairs, 2, "additional GPU")) return false;
    for (uint64_t blob_bytes : blob_sizes) {
        if (blob_bytes == 0) {
            err = "FileExpertSource: cache complement layer has zero-sized expert blobs";
            return false;
        }
    }

    offsets.assign(count, kNoCacheComplement);
    for (int64_t layer = 0; layer < n_layers; ++layer) {
        for (int64_t expert = 0; expert < n_expert; ++expert) {
            const size_t index = (size_t) layer * (size_t) n_expert + (size_t) expert;
            if (omitted[index] != 0) continue;
            const uint64_t blob_bytes = blob_sizes[index];
            if (bytes > std::numeric_limits<uint64_t>::max() - blob_bytes) {
                offsets.clear();
                bytes = 0;
                err = "FileExpertSource: cache complement size overflows";
                return false;
            }
            offsets[index] = bytes;
            bytes += blob_bytes;
        }
    }
    if (bytes > (uint64_t) std::numeric_limits<size_t>::max()) {
        offsets.clear();
        bytes = 0;
        err = "FileExpertSource: cache complement exceeds the host address space";
        return false;
    }
    return true;
}

const uint8_t* cache_complement_blob_or_fallback(
    size_t index, const std::vector<uint64_t>& offsets, const uint8_t* complement_host,
    const uint8_t* mapped_fallback) {
    if (complement_host != nullptr && index < offsets.size() && offsets[index] != kNoCacheComplement)
        return complement_host + (size_t) offsets[index];
    return mapped_fallback;
}

int64_t choose_resident_keep_from(const std::vector<uint64_t>& slot_bytes, uint64_t base_bytes, uint64_t budget,
                                  int64_t lend_from) {
    if (base_bytes > budget) return -1;
    const int64_t slots = (int64_t) slot_bytes.size();
    if (lend_from < 0 || lend_from > slots) lend_from = slots;   // no lend region: only the experts no slot holds
    int64_t keep = slots;
    uint64_t bytes = base_bytes;
    while (keep > lend_from) {
        const uint64_t b = slot_bytes[(size_t) keep - 1];
        if (b > budget - bytes) break;
        bytes += b;
        --keep;
    }
    return keep;
}

int64_t append_stage_lend_regions(int64_t n_layers, int64_t n_expert, const std::vector<uint64_t>& blob_sizes,
                                  std::vector<uint64_t>& offsets, uint64_t& bytes, uint64_t cap_bytes,
                                  const std::vector<std::vector<std::pair<int32_t, int32_t>>>& regions,
                                  std::string& err) {
    const size_t blobs = (size_t) (n_layers * n_expert);
    if (n_layers <= 0 || n_expert <= 0 || blob_sizes.size() != blobs || offsets.size() != blobs || bytes > cap_bytes) {
        err = "append_stage_lend_regions: the plan does not match the geometry";
        return -1;
    }
    std::vector<std::pair<int32_t, int32_t>> sorted;
    for (const auto& region : regions) {   // the whole request is checked before the plan is touched
        for (const auto& pair : region)
            if (pair.first < 0 || pair.first >= n_layers || pair.second < 0 || pair.second >= n_expert) {
                err = "append_stage_lend_regions: a lend-region expert is outside the model";
                return -1;
            }
        sorted = region;
        std::sort(sorted.begin(), sorted.end());
        if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end()) {
            err = "append_stage_lend_regions: a stage's lend region repeats an expert";
            return -1;
        }
    }
    int64_t kept = 0;
    for (const auto& region : regions) {
        for (const auto& pair : region) {
            const size_t index = (size_t) pair.first * (size_t) n_expert + (size_t) pair.second;
            if (offsets[index] != kNoCacheComplement) continue;   // already in the copy
            const uint64_t b = blob_sizes[index];
            if (b > cap_bytes - bytes) break;                     // this stage's rest keeps the file fallback
            offsets[index] = bytes;
            bytes += b;
            ++kept;
        }
    }
    return kept;
}

int split_lend_reserve_percent(const char* env, std::string* why) {
    auto say = [&](const std::string& s) { if (why != nullptr) *why = s; };
    if (env != nullptr && env[0] != '\0') {
        const std::string v(env);
        if (v == "full") { say("XESTRATA_SPLIT_LEND_RESERVE=full"); return 100; }
        if (v != "auto") {
            char* end = nullptr;
            const long n = std::strtol(env, &end, 10);
            if (end != env && *end == '\0' && n >= 0 && n <= 100) {
                say(std::string("XESTRATA_SPLIT_LEND_RESERVE=") + v);
                return (int) n;
            }
        }
    }
    say("the whole reservation (#6583), the default");
    return 100;
}

bool exchange_cache_complement(std::vector<uint64_t>& offsets, size_t in, size_t out) {
    if (in == out || in >= offsets.size() || out >= offsets.size() || offsets[in] == kNoCacheComplement ||
        offsets[out] != kNoCacheComplement) return false;
    offsets[out] = offsets[in];
    offsets[in] = kNoCacheComplement;
    return true;
}

bool wait_for_ram(uint64_t need, double max_wait_s, double step_s, double note_s,
                  const std::function<bool(uint64_t&)>& sample, const std::function<void(double)>& sleep,
                  const std::function<void(double, uint64_t)>& progress, double& waited, uint64_t& available) {
    waited = 0.0;
    if (!sample(available)) return false;
    double next_note = 0.0;
    while (available < need && waited < max_wait_s) {
        if (progress && waited >= next_note) {
            progress(waited, available);
            next_note = waited + note_s;
        }
        sleep(step_s);
        waited += step_s;
        if (!sample(available)) return false;
    }
    return available >= need;
}

}  // namespace detail

namespace {

// A whole file mapped read-only: the descriptor is the C runtime's on both systems, the view MapViewOfFile's on
// Windows and mmap's elsewhere.
#if defined(_WIN32)
int open_read_only(const std::string& path) { return ::_open(path.c_str(), _O_RDONLY | _O_BINARY | _O_NOINHERIT); }
bool file_bytes(int fd, uint64_t& bytes) {
    struct _stat64 st{};
    if (::_fstat64(fd, &st) != 0 || st.st_size < 0) return false;
    bytes = (uint64_t) st.st_size;
    return true;
}
const uint8_t* map_read_only(int fd, uint64_t bytes) {
    HANDLE mapping = CreateFileMappingW((HANDLE) ::_get_osfhandle(fd), nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (mapping == nullptr) return nullptr;
    void* view = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, (SIZE_T) bytes);
    CloseHandle(mapping);   // the view keeps the mapping
    if (view != nullptr) strata::core::register_reclaimable_mapping(view, (size_t) bytes);
    return (const uint8_t*) view;
}
void unmap_read_only(const uint8_t* view, uint64_t) {
    strata::core::unregister_reclaimable_mapping(view);
    UnmapViewOfFile(view);
}
void close_file(int fd) { ::_close(fd); }
#else
int open_read_only(const std::string& path) { return ::open(path.c_str(), O_RDONLY); }
bool file_bytes(int fd, uint64_t& bytes) {
    struct stat st{};
    if (fstat(fd, &st) != 0 || st.st_size < 0) return false;
    bytes = (uint64_t) st.st_size;
    return true;
}
const uint8_t* map_read_only(int fd, uint64_t bytes) {
    void* view = mmap(nullptr, (size_t) bytes, PROT_READ, MAP_SHARED, fd, 0);
    if (view == MAP_FAILED) return nullptr;
    strata::core::register_reclaimable_mapping(view, (size_t) bytes);
    return (const uint8_t*) view;
}
void unmap_read_only(const uint8_t* view, uint64_t bytes) {
    strata::core::unregister_reclaimable_mapping(view);
    munmap((void*) view, (size_t) bytes);
}
void close_file(int fd) { ::close(fd); }
#endif

#if defined(__linux__)
bool read_cgroup_memory_stat(const std::filesystem::path& path, uint64_t current,
                             detail::CgroupMemoryStat& stat) {
    std::ifstream input(path / "memory.stat");
    if (!input) return false;

    bool inactive_file = false, file_dirty = false, file_writeback = false, file = false;
    std::string line;
    while (std::getline(input, line)) {
        std::istringstream fields(line);
        std::string key;
        uint64_t value = 0;
        if (!(fields >> key >> value)) return false;
        fields >> std::ws;
        if (!fields.eof()) return false;

        if (key == "inactive_file") {
            if (inactive_file) return false;
            inactive_file = true;
            stat.inactive_file = value;
        } else if (key == "file_dirty") {
            if (file_dirty) return false;
            file_dirty = true;
            stat.file_dirty = value;
        } else if (key == "file_writeback") {
            if (file_writeback) return false;
            file_writeback = true;
            stat.file_writeback = value;
        } else if (key == "file") {   // optional (every v2 kernel has it)
            if (file) return false;
            file = true;
            stat.file = value;
        }
    }
    if (!input.eof() || !inactive_file || !file_dirty || !file_writeback) return false;
    stat.current = current;
    stat.valid = true;
    return true;
}
#endif

}  // namespace

namespace detail {

bool host_available_memory(HostMemory& m, const std::string& meminfo, const std::string& self_cgroup,
                           const std::string& cgroup_root) {
    m = HostMemory{};
#if defined(_WIN32)
    (void) meminfo; (void) self_cgroup; (void) cgroup_root;
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    if (!GlobalMemoryStatusEx(&status)) return false;
    // Windows GlobalMemoryStatusEx::ullAvailPhys counts free + standby pages, excluding this process's own unlocked
    // buffered-mmap working-set pages. Credit resident reclaimable buffered mappings capped by total physical RAM.
    m.reclaimable_self_mmap = strata::core::reclaimable_self_mapped_bytes();
    const uint64_t avail = (uint64_t) status.ullAvailPhys;
    const uint64_t total = (uint64_t) status.ullTotalPhys;
    m.available = total > 0 ? std::min<uint64_t>(total, avail + m.reclaimable_self_mmap) : (avail + m.reclaimable_self_mmap);
    return m.available > 0;
#else
    // MemAvailable includes reclaimable page cache, unlike _SC_AVPHYS_PAGES.
    std::ifstream info(meminfo);
    std::string line;
    uint64_t bytes = 0;
    std::optional<uint64_t> mem_total;   // a limit below it is a container's (its /proc/meminfo is the host's)
    while (std::getline(info, line)) {
        std::istringstream fields(line);
        std::string key, unit;
        uint64_t value = 0;
        if (fields >> key >> value >> unit && key == "MemAvailable:" && unit == "kB" &&
            value <= std::numeric_limits<uint64_t>::max() / 1024) bytes = value * 1024;
        else if (key == "MemTotal:" && unit == "kB" && value <= std::numeric_limits<uint64_t>::max() / 1024) mem_total = value * 1024;
    }
    if (bytes == 0) return false;
    const bool inactive_only = strata::core::mem_credit_inactive_only(strata::env_get("MEM_CREDIT_INACTIVE"));
    // Account for the tightest cgroup ancestor limit when its normal mount is visible.
    // This is a point-in-time guard, not a reservation against concurrent allocations.
    std::ifstream groups(self_cgroup);
    if (!groups) return false;
    const std::filesystem::path root(cgroup_root);
    bool v2 = false;
    std::string v1_path;   // the memory controller's group (cgroup v1), when there is no v2 line
    while (std::getline(groups, line)) {
        if (line.rfind("0::/", 0) != 0) {
            // v1: "N:controller[,controller]:/path"
            const size_t c1 = line.find(':'), c2 = c1 == std::string::npos ? c1 : line.find(':', c1 + 1);
            if (c2 == std::string::npos) continue;
            std::istringstream ctl(line.substr(c1 + 1, c2 - c1 - 1));
            for (std::string c; std::getline(ctl, c, ',');)
                if (c == "memory") v1_path = line.substr(c2 + 1);
            continue;
        }
        auto path = (root / line.substr(4)).lexically_normal();
        if (path.string().rfind(root.string(), 0) != 0 || !std::filesystem::is_directory(path)) return false;
        v2 = true;
        while (path.string().rfind(root.string(), 0) == 0) {
            std::ifstream limit_file(path / "memory.max"), current_file(path / "memory.current");
            std::string limit;
            uint64_t current = 0;
            const bool readable = bool(limit_file >> limit) && bool(current_file >> current);
            // The host's root cgroup has no memory.max; ordinary child groups must expose their limits.
            if (!readable && !(path == root && !std::filesystem::exists(path / "memory.max") &&
                               std::filesystem::exists(path / "cgroup.controllers"))) return false;
            if (readable && limit != "max") {
                try {
                    size_t consumed = 0;
                    const uint64_t cap = std::stoull(limit, &consumed);
                    if (consumed != limit.size()) return false;
                    CgroupMemoryStat stat;
                    if (!read_cgroup_memory_stat(path, current, stat)) return false;
                    uint64_t cgroup_available = 0;
                    if (!cgroup_available_bytes(cap, stat, cgroup_available)) return false;
                    // a container's limit: the memory guard's file-list credit (no shmem, no locked pages), this margin kept
                    std::ifstream stat_file(path / "memory.stat");
                    std::ostringstream stat_text;
                    if (stat_file) stat_text << stat_file.rdbuf();
                    const strata::core::ArenaCgroupRoom room =
                        strata::core::arena_cgroup_room(cap, current, stat_text.str(), mem_total, inactive_only);
                    if (room.applies) cgroup_available = room.room;
                    bytes = std::min(bytes, cgroup_available);
                    m.cgroup_limit = std::min(m.cgroup_limit, cap);
                } catch (...) { return false; }
            }
            if (path == root) break;
            path = path.parent_path();
        }
    }
    if (!v2 && !v1_path.empty()) {
        // #633: cgroup v1 (older Docker hosts, RHEL 7/8): the memory controller's group and its ancestors.  An
        // unlimited group says a number near 2^63 (rounded to its page size); a group whose files are not
        // visible (no mount in this namespace) is skipped - MemAvailable alone, as with no cgroup at all.
        const std::filesystem::path mroot = root / "memory";
        auto path = (mroot / v1_path.substr(v1_path.rfind('/', 0) == 0 ? 1 : 0)).lexically_normal();
        while (path.string().rfind(mroot.string(), 0) == 0) {
            std::ifstream limit_file(path / "memory.limit_in_bytes"), usage_file(path / "memory.usage_in_bytes");
            uint64_t cap = 0, usage = 0;
            if (limit_file >> cap && usage_file >> usage && cap < (1ull << 62)) {
                bytes = std::min(bytes, usage < cap ? cap - usage : 0);
                m.cgroup_limit = std::min(m.cgroup_limit, cap);
            }
            if (path == mroot) break;
            path = path.parent_path();
        }
    }
    m.reclaimable_self_mmap = strata::core::reclaimable_self_mapped_bytes();
    m.available = bytes;
    return true;
#endif
}

bool resident_pin_fits(uint64_t copy, uint64_t in_place, uint64_t headroom, uint64_t available, std::string& why) {
    const double gib = 1073741824.0;
    const uint64_t left = available > copy ? available - copy : 0;
    const bool fits = available > 0 && left >= headroom && left - headroom >= in_place;
    char b[512];
    std::snprintf(b, sizeof b,
                  fits ? "the %.2f GiB RAM copy is page-locked: of %.2f GiB available, %.2f GiB stays beside it for the "
                         "%.2f GiB still read from the model's files and the %.0f GiB headroom"
                       : "the %.2f GiB RAM copy stays pageable (#11): of %.2f GiB available, %.2f GiB stays beside it, "
                         "less than the %.2f GiB still read from the model's files and the %.0f GiB headroom (memory "
                         "page-locked there faulted the GPU's copies when the files paged; XESTRATA_RESIDENT_PIN=1 locks it "
                         "anyway)",
                  (double) copy / gib, (double) available / gib, (double) left / gib, (double) in_place / gib,
                  (double) headroom / gib);
    why = b;
    return fits;
}

namespace {
// -1: not set yet, read from STRATA_RAM_RESERVE_MIB at the first ram_reserve_bytes
std::atomic<int64_t> g_ram_reserve{-1};
}  // namespace

uint64_t ram_reserve_bytes() {
    int64_t v = g_ram_reserve.load();
    if (v < 0) {
        const char* e = strata::env_get("RAM_RESERVE_MIB");
        const long long mib = e != nullptr ? std::strtoll(e, nullptr, 10) : 0;
        int64_t expected = -1;
        g_ram_reserve.compare_exchange_strong(expected, mib > 0 ? (int64_t) mib << 20 : 0);
        v = g_ram_reserve.load();
    }
    return (uint64_t) v;
}

void set_ram_reserve_bytes(uint64_t bytes) { g_ram_reserve.store((int64_t) bytes); }

uint64_t ram_headroom(uint64_t headroom) {
    const char* ov = strata::env_get("RAM_HEADROOM_MIB");
    if (ov != nullptr && ov[0] != '\0') {
        const long long mib = std::strtoll(ov, nullptr, 10);
        if (mib > 0) headroom = (uint64_t) mib << 20;
    }
    return std::max(headroom, ram_reserve_bytes());
}

std::string page_cache_hint(const std::string& meminfo_text) {
    const auto kib = [&](const char* key) -> uint64_t {
        std::istringstream in(meminfo_text);
        std::string line;
        const std::string want = std::string(key) + ":";
        while (std::getline(in, line)) {
            std::istringstream f(line);
            std::string k;
            uint64_t v = 0;
            if (f >> k >> v && k == want) return v;
        }
        return 0;
    };
    const uint64_t cache = (kib("Cached") + kib("Buffers")) * 1024;
    if (cache < (1ull << 30)) return "";
    char msg[420];
    std::snprintf(msg, sizeof msg,
                  "; %.1f GiB of the RAM is file cache (earlier runs' model files, which Linux gives back on demand - "
                  "'free' showing little is normal). If the start still fails, free it with: "
                  "sync; echo 1 | sudo tee /proc/sys/vm/drop_caches   (or start the server with "
                  "XESTRATA_DROP_CACHE_ON_EXIT=1 so it releases its model files when it stops)",
                  (double) cache / 1073741824.0);
    return msg;
}

}  // namespace detail

namespace {

bool available_memory_bytes(uint64_t& bytes) {
    detail::HostMemory m;
    if (!detail::host_available_memory(m)) return false;
    bytes = m.available;
    return bytes > 0;
}

}  // namespace

// ================================ THE FILE-BACKED SOURCE ================================

FileExpertSource::~FileExpertSource() {
#if defined(_WIN32)
    // The per-thread verify handles close with their threads; nothing to close here on purpose.
    if (verify_on_.load(std::memory_order_relaxed))
        std::fprintf(stderr, "xestrata nan879-verify: total blobs compared %llu, mismatches %llu, unstable channel reads %llu, mmap arbitrations %llu\n",
                     (unsigned long long) verify_blob_n_.load(), (unsigned long long) verify_bad_n_.load(),
                     (unsigned long long) verify_channel_n_.load(), (unsigned long long) verify_arb_n_.load());
#endif
    close();
}

namespace {
void close_direct_handle(void* d) {
#if defined(_WIN32)
    if (d != nullptr) CloseHandle((HANDLE) d);
#elif defined(__linux__)
    const int fd = (int) (intptr_t) d;
    if (fd >= 0) ::close(fd);
#else
    (void) d;
#endif
}

#if !defined(_WIN32)
// XESTRATA_EXPERTS_SEQ_READAHEAD=1 (Linux, opt-in, read once; upstream #5561): marks mapped expert files
// MADV_SEQUENTIAL at open so cold-cache prompt turns read the drive's read-ahead window instead of 4 KiB faults.
void advise_mapped_experts(const void* view, size_t bytes, const std::string& path) {
#if defined(__linux__)
    static const bool on = [] {
        const char* v = strata::env_get("EXPERTS_SEQ_READAHEAD");
        return v != nullptr && v[0] == '1';
    }();
    if (!on || view == nullptr || bytes == 0) return;
    const int rc = madvise(const_cast<void*>(view), bytes, MADV_SEQUENTIAL);
    std::fprintf(stderr, "FileExpertSource: XESTRATA_EXPERTS_SEQ_READAHEAD=1: %s is read with sequential read-ahead%s\n",
                 path.c_str(), rc == 0 ? "" : " (madvise failed: the default read-ahead stays)");
#else
    (void) view; (void) bytes; (void) path;
#endif
}
#endif

bool file_tier_unbuffered_decide(uint64_t arena_bytes, uint64_t read_bytes, std::string& why) {
    if (const char* env = strata::env_get("UNBUFFERED_LOAD"); env != nullptr && env[0] != '\0') {
        const bool on = std::strtol(env, nullptr, 10) != 0;
        why = std::string("XESTRATA_UNBUFFERED_LOAD=") + env;
        return on;
    }
    uint64_t avail = 0;
    if (!available_memory_bytes(avail) || avail == 0) {
        why = "available RAM unknown; reading through the file cache";
        return false;
    }
    const uint64_t need = arena_bytes + read_bytes + (4ull << 30);
    const bool ub = read_bytes > 0 && avail < need;
    char buf[220];
    std::snprintf(buf, sizeof buf, "%.2f GiB available, %.2f GiB RAM copy + %.2f GiB file tier -> %s",
                  (double) avail / 1073741824.0, (double) arena_bytes / 1073741824.0,
                  (double) read_bytes / 1073741824.0, ub ? "unbuffered" : "through the file cache");
    why = buf;
    return ub;
}
}  // namespace

#if defined(__linux__)
namespace {
/// Bytes of [p, p + n) whose pages are in the page cache (mincore, page-granular); 0 when the call fails.
uint64_t resident_in(const uint8_t* p, uint64_t n) {
    if (n == 0) return 0;
    static thread_local std::vector<unsigned char> vec;
    const uintptr_t a = (uintptr_t) p & ~(uintptr_t) 4095, e = ((uintptr_t) p + (uintptr_t) n + 4095) & ~(uintptr_t) 4095;
    vec.resize((size_t) ((e - a) / 4096));
    if (mincore((void*) a, (size_t) (e - a), vec.data()) != 0) return 0;
    uint64_t pages = 0;
    for (unsigned char c : vec) pages += c & 1;
    return std::min<uint64_t>(n, pages * 4096);
}
/// A cheap residency probe: the first, last and two inner pages; the bytes of the range when all four are cached, else 0.
uint64_t resident_sampled(const uint8_t* p, uint64_t n) {
    if (n == 0) return 0;
    const uintptr_t a = (uintptr_t) p & ~(uintptr_t) 4095, e = ((uintptr_t) p + (uintptr_t) n - 1) & ~(uintptr_t) 4095;
    const uintptr_t pages = (e - a) / 4096;
    const uintptr_t at[4] = {a, a + (pages / 3) * 4096, a + (pages * 2 / 3) * 4096, e};
    for (uintptr_t x : at) {
        unsigned char v = 0;
        if (mincore((void*) x, 4096, &v) != 0 || (v & 1) == 0) return 0;
    }
    return n;
}
/// The whole range with pread (a short read continues); false on an error or an end of file.
bool pread_full(int fd, uint8_t* dst, uint64_t n, uint64_t off) {
    uint64_t done = 0;
    while (done < n) {
        const ssize_t r = ::pread(fd, dst + done, (size_t) (n - done), (off_t) (off + done));
        if (r < 0) { if (errno == EINTR) continue; return false; }
        if (r == 0) return false;
        done += (uint64_t) r;
    }
    return true;
}
/// The room the page cache has for the experts: in a memory-limited cgroup (v2; the tightest limit of the group and its
/// ancestors) the limit less what is not page cache (the group's memory.current less its "file" pages); otherwise
/// MemAvailable (free + reclaimable cache).  0 when unknown.
uint64_t gate_cache_room() {
    auto read_u64 = [](const std::string& path, uint64_t& v) {
        std::ifstream f(path);
        std::string s;
        if (!(f >> s) || s == "max") return false;
        v = std::strtoull(s.c_str(), nullptr, 10);
        return v > 0;
    };
    std::string rel;
    {
        std::ifstream g("/proc/self/cgroup");
        std::string line;
        while (std::getline(g, line))
            if (line.rfind("0::", 0) == 0) { rel = line.substr(3); break; }
    }
    uint64_t best = 0;
    if (!rel.empty()) {
        const std::string base = "/sys/fs/cgroup";
        for (std::string at = rel;;) {
            const std::string dir = base + (at == "/" ? std::string() : at);
            uint64_t mx = 0, cur = 0, file = 0;
            if (read_u64(dir + "/memory.max", mx) && read_u64(dir + "/memory.current", cur)) {
                std::ifstream st(dir + "/memory.stat");
                std::string k;
                uint64_t v = 0;
                while (st >> k >> v)
                    if (k == "file") { file = v; break; }
                const uint64_t used = cur > file ? cur - file : 0;
                const uint64_t room = mx > used ? mx - used : 0;
                if (best == 0 || room < best) best = room;
            }
            if (at.empty() || at == "/") break;
            const size_t cut = at.find_last_of('/');
            at = cut == 0 || cut == std::string::npos ? std::string("/") : at.substr(0, cut);
        }
    }
    if (best > 0) return best;
    std::ifstream info("/proc/meminfo");
    std::string key, unit;
    uint64_t value = 0;
    while (info >> key >> value >> unit)
        if (key == "MemAvailable:") return value * 1024;
    return 0;
}
}  // namespace
#endif

int FileExpertSource::spans(int64_t layer, int64_t expert, Span* out) const {
    if (layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return 0;
    if (!role_ptr_.empty()) {
        uint64_t at = 0;
        int ns = 0;
        for (int r = 0; r < 3; ++r) {
            const size_t i = (size_t) (3 * layer + r);
            const uint64_t per = role_bytes_[i];
            if (per == 0 || role_ptr_[i] == nullptr) continue;
            const uint8_t* p = role_ptr_[i] + (size_t) ((uint64_t) expert * role_stride_[i]);
            const size_t f = (size_t) role_file_[i];
            out[ns++] = {p, per, f < io_fds_.size() ? io_fds_[f] : -1, (uint64_t) (p - maps_[f].base), at};
            at += per;
        }
        return ns;
    }
    const uint8_t* b = mapped_blob(layer, expert);
    if (b == nullptr) return 0;
    const uint64_t bytes = strata::kernels::cpu::expert_layout().blob_bytes(layer, expert);
    out[0] = {b, bytes, io_fds_.empty() ? -1 : io_fds_[0], (uint64_t) (b - base_), 0};
    return 1;
}

uint64_t FileExpertSource::cached_bytes(int64_t layer, int64_t expert, uint64_t& total, bool exact) const {
    total = 0;
#if defined(__linux__)
    Span sp[3];
    const int ns = spans(layer, expert, sp);
    uint64_t res = 0;
    for (int i = 0; i < ns; ++i) {
        total += sp[i].n;
        res += exact ? resident_in(sp[i].p, sp[i].n) : resident_sampled(sp[i].p, sp[i].n);
    }
    return res;
#else
    (void) layer; (void) expert; (void) exact;
    return 0;
#endif
}

uint64_t FileExpertSource::expert_bytes() const {
    if (strata::kernels::cpu::expert_layout().mixed()) return strata::kernels::cpu::expert_layout().total;
    uint64_t total = 0;
    for (uint64_t b : layer_blob_bytes_) total += b * (uint64_t) n_expert_;
    return total;
}

double FileExpertSource::cache_room_ratio() const {
#if defined(__linux__)
    const uint64_t total = expert_bytes(), room = gate_cache_room();
    return total == 0 || room == 0 ? 0.0 : (double) room / (double) total;
#else
    return 0.0;
#endif
}

FileExpertSource::IoCounters FileExpertSource::io_counters() const {
    IoCounters c;
    c.cached_bytes = io_cached_.load(std::memory_order_relaxed);
    c.uncached_bytes = io_uncached_.load(std::memory_order_relaxed);
    c.pread_bytes = io_pread_bytes_.load(std::memory_order_relaxed);
    c.pread_us = io_pread_us_.load(std::memory_order_relaxed);
    c.pread_n = io_pread_n_.load(std::memory_order_relaxed);
    c.pf_jobs = io_pf_jobs_.load(std::memory_order_relaxed);
    c.pf_demand = io_pf_demand_.load(std::memory_order_relaxed);
    c.pf_read_blobs = io_pf_blobs_.load(std::memory_order_relaxed);
    c.pf_resident_skips = io_pf_skips_.load(std::memory_order_relaxed);
    c.pf_dropped = io_pf_dropped_.load(std::memory_order_relaxed);
    c.pf_late = io_pf_late_.load(std::memory_order_relaxed);
    c.pf_rej_conf = io_pf_rej_conf_.load(std::memory_order_relaxed);
    c.pf_rej_budget = io_pf_rej_budget_.load(std::memory_order_relaxed);
    c.pf_used = io_pf_used_.load(std::memory_order_relaxed);
    c.pf_unused = io_pf_unused_.load(std::memory_order_relaxed);
    c.pf_bytes = io_pf_bytes_.load(std::memory_order_relaxed);
    c.pf_used_bytes = io_pf_used_bytes_.load(std::memory_order_relaxed);
    c.crit_us = io_crit_us_.load(std::memory_order_relaxed);
    c.crit_n = io_crit_n_.load(std::memory_order_relaxed);
    return c;
}

uint64_t FileExpertSource::io_budget_now() const {
    if (io_budget_fixed_ > 0) return io_budget_fixed_;
    if (io_bw_ <= 0.0 || io_win_us_ <= 0.0) return 256ull << 20;
    const double b = io_bw_ * (double) std::max(1, io_threads_) * io_win_us_ * io_budget_frac_ * io_scale_;
    return (uint64_t) std::max(16.0 * 1048576.0, b);
}

void FileExpertSource::io_window_tick() {
    const auto now = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> lk(io_mu_);
    if (io_win_t0_.time_since_epoch().count() != 0) {
        const double us = std::chrono::duration<double, std::micro>(now - io_win_t0_).count();
        io_win_us_ = io_win_us_ <= 0.0 ? us : 0.8 * io_win_us_ + 0.2 * us;
    }
    io_win_t0_ = now;
    io_win_bytes_ = 0;
    const uint64_t pf = io_pf_bytes_.load(std::memory_order_relaxed), used = io_pf_used_bytes_.load(std::memory_order_relaxed);
    const uint64_t dpf = pf - io_prev_pf_, du = used - io_prev_used_;
    io_prev_pf_ = pf;
    io_prev_used_ = used;
    if (io_target_ > 0.0 && dpf > 0) {
        const double u = std::min(1.0, (double) du / (double) dpf);
        io_useful_ = io_useful_ < 0.0 ? u : 0.8 * io_useful_ + 0.2 * u;
        io_scale_ = io_useful_ < io_target_ ? std::max(0.05, io_scale_ * 0.7) : std::min(1.0, io_scale_ * 1.1);
    }
}

void FileExpertSource::warm_scored(int64_t layer, const int64_t* experts, const float* conf, int64_t n, int ahead) {
    if (!io_sched_ || !io_pf_ || !direct_.empty() || !io_ahead_ || !gate_open()) { warm(layer, experts, n); return; }
    if (n <= 0 || layer < 0 || layer >= n_layers_) return;
    const uint64_t deadline = io_epoch_.load(std::memory_order_relaxed) + (uint64_t) std::max(1, ahead);
    bool any = false;
    {
        std::lock_guard<std::mutex> lk(io_mu_);
        const uint64_t budget = io_budget_now();
        for (int64_t j = 0; j < n; ++j) {
            const int64_t e = experts[j];
            if (e < 0 || e >= n_expert_) continue;
            const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) e;
            if (complement_ready_ && resident_blob(index) != nullptr) continue;
            warm_count_.fetch_add(1, std::memory_order_relaxed);
            const uint64_t bytes = strata::kernels::cpu::expert_layout().blob_bytes(layer, e);
            const double pressure = std::min(1.0, (double) io_q_bytes_ / (double) std::max<uint64_t>(1, budget));
            const double bar = (double) io_minconf_ + (1.0 - (double) io_minconf_) * pressure;
            const float c = conf != nullptr ? conf[j] : 1.0f;
            if ((double) c < bar) { io_pf_rej_conf_.fetch_add(1, std::memory_order_relaxed); continue; }
            if (io_win_bytes_ + bytes > budget) { io_pf_rej_budget_.fetch_add(1, std::memory_order_relaxed); continue; }
            bool dup = false;
            for (const IoJob& q : io_jobs_)
                if (q.layer == (int32_t) layer && q.expert == (int32_t) e) { dup = true; break; }
            if (dup) continue;
            io_jobs_.push_back({(int32_t) layer, (int32_t) e, c, deadline, bytes});
            io_q_bytes_ += bytes;
            io_win_bytes_ += bytes;
            any = true;
        }
    }
    if (any) io_cv_.notify_all();
}

void FileExpertSource::set_io_prefetch(bool on, int threads) {
    io_stop();
    gate_on_ = false;
#if defined(__linux__)
    if (!on) return;
    if (base_ == nullptr || !direct_.empty()) return;   // unbuffered readers batch their own reads
    std::vector<std::string> paths = paths_;
    if (paths.empty()) {
        if (bin_path_.empty()) return;
        paths.push_back(bin_path_);
    }
    std::vector<int> fds;
    for (const std::string& path : paths) {
        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            for (int f : fds) ::close(f);
            return;
        }
        (void) posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);   // read exactly the range asked for, no read-ahead beyond it
        fds.push_back(fd);
    }
    io_fds_ = std::move(fds);
    {
        std::lock_guard<std::mutex> lk(stage_mu_);
        for (uint64_t b : layer_blob_bytes_) stage_blob_ = std::max(stage_blob_, b);
    }
    if (!warm_stamp_) warm_stamp_.reset(new std::atomic<uint32_t>[(size_t) (n_layers_ * n_expert_)]());
    io_threads_ = threads > 0 ? threads : 8;
    if (const char* v = strata::env_get("IO_PF_AHEAD")) io_ahead_ = std::strtol(v, nullptr, 10) != 0;
    {
        const char* v = strata::env_get("IO_PF_STAGE");
        io_fill_ = role_ptr_.empty() && !(v != nullptr && std::strtol(v, nullptr, 10) != 0);
    }
    if (const char* v = strata::env_get("IO_PF_SCHED")) io_sched_ = std::strtol(v, nullptr, 10) != 0;
    if (const char* m = strata::env_get("IO_PF_MINCONF")) io_minconf_ = (float) std::clamp(std::strtod(m, nullptr), 0.0, 1.0);
    if (const char* m = strata::env_get("IO_PF_BUDGET_MB")) io_budget_fixed_ = (uint64_t) std::max(0.0, std::strtod(m, nullptr) * 1048576.0);
    if (const char* m = strata::env_get("IO_PF_BUDGET_FRAC")) io_budget_frac_ = std::clamp(std::strtod(m, nullptr), 0.01, 4.0);
    if (const char* m = strata::env_get("IO_PF_TARGET")) io_target_ = std::clamp(std::strtod(m, nullptr), 0.0, 1.0);
    gate_on_ = true;                // the decode gate comes with io prefetch; XESTRATA_IO_PF_GATE=0 turns it off
    if (const char* m = strata::env_get("IO_PF_GATE"); m != nullptr && m[0] != '\0') gate_on_ = std::strtol(m, nullptr, 10) != 0;
    if (const char* m = strata::env_get("IO_PF_GATE_LO")) gate_lo_ = std::clamp(std::strtod(m, nullptr), 0.0, 1.0);
    if (const char* m = strata::env_get("IO_PF_GATE_HI")) gate_hi_ = std::clamp(std::strtod(m, nullptr), gate_lo_, 1.0);
    if (const char* m = strata::env_get("IO_PF_GATE_USEFUL")) gate_min_useful_ = std::clamp(std::strtod(m, nullptr), 0.0, 1.0);
    if (!pf_mark_) {
        pf_mark_.reset(new std::atomic<uint8_t>[(size_t) (n_layers_ * n_expert_)]);
        for (int64_t i = 0; i < n_layers_ * n_expert_; ++i) pf_mark_[(size_t) i].store(0, std::memory_order_relaxed);
    }
    io_pf_ = true;
    io_stats_ = true;
    io_quit_ = false;
    for (int i = 0; i < io_threads_; ++i) io_workers_.emplace_back([this] { io_worker(); });
#else
    (void) on; (void) threads;
    (void) io_threads_; (void) gate_lo_; (void) gate_hi_; (void) gate_min_useful_;   // the Linux path's settings
#endif
}

void FileExpertSource::io_stop() {
    {
        std::lock_guard<std::mutex> lk(io_mu_);
        io_quit_ = true;
        io_q_.clear();
        io_jobs_.clear();
        io_q_bytes_ = 0;
    }
    io_cv_.notify_all();
    for (std::thread& t : io_workers_)
        if (t.joinable()) t.join();
    io_workers_.clear();
#if defined(__linux__)
    for (int f : io_fds_) ::close(f);
#endif
    io_fds_.clear();
    io_pf_ = false;
    io_quit_ = false;
}

void FileExpertSource::io_enqueue(int64_t layer, int64_t expert, bool ahead) {
    {
        std::lock_guard<std::mutex> lk(io_mu_);
        if (io_q_.size() >= 512) {   // the predictions run ahead of the reads: the oldest are the stalest
            io_q_.pop_front();
            io_pf_dropped_.fetch_add(1, std::memory_order_relaxed);
        }
        io_q_.emplace_back((int32_t) layer, (int32_t) expert | (ahead ? kIoAhead : 0));
    }
    io_cv_.notify_one();
}

// An I/O thread: takes a (layer, expert) (demand io_q_ first, then scored io_jobs_ by earliest deadline / highest
// confidence), and skips it when its pages are cached or it is already staged.
void FileExpertSource::io_worker() {
    strata::platform::name_this_thread("xs-io");
    strata::aux_cpus::pin_io_thread();
    for (;;) {
        int32_t layer = 0, expert = 0;
        bool ahead = true;
        {
            std::unique_lock<std::mutex> lk(io_mu_);
            io_cv_.wait(lk, [&] { return io_quit_ || !io_q_.empty() || !io_jobs_.empty(); });
            if (io_quit_) return;
            if (io_sched_ && io_q_.empty() && !io_jobs_.empty()) {
                const uint64_t now = io_epoch_.load(std::memory_order_relaxed);
                for (size_t i = 0; i < io_jobs_.size();) {
                    if (io_jobs_[i].deadline <= now) {
                        io_q_bytes_ -= std::min(io_q_bytes_, io_jobs_[i].bytes);
                        io_jobs_[i] = io_jobs_.back();
                        io_jobs_.pop_back();
                        io_pf_late_.fetch_add(1, std::memory_order_relaxed);
                        continue;
                    }
                    ++i;
                }
                size_t best = io_jobs_.size();
                for (size_t i = 0; i < io_jobs_.size(); ++i)
                    if (best == io_jobs_.size() || io_jobs_[i].deadline < io_jobs_[best].deadline ||
                        (io_jobs_[i].deadline == io_jobs_[best].deadline && io_jobs_[i].conf > io_jobs_[best].conf))
                        best = i;
                if (best == io_jobs_.size()) continue;
                layer = io_jobs_[best].layer;
                expert = io_jobs_[best].expert;
                io_q_bytes_ -= std::min(io_q_bytes_, io_jobs_[best].bytes);
                io_jobs_[best] = io_jobs_.back();
                io_jobs_.pop_back();
            } else {
                if (io_q_.empty()) continue;
                layer = io_q_.back().first;   // the newest first: it is the layer that comes next
                expert = io_q_.back().second & ~kIoAhead;
                ahead = (io_q_.back().second & kIoAhead) != 0;
                io_q_.pop_back();
            }
        }
        io_pf_jobs_.fetch_add(1, std::memory_order_relaxed);
        const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
        if (complement_ready_ && resident_blob(index) != nullptr) continue;
        if (!override_.empty() && override_[index] != nullptr) continue;
        const auto tjob = std::chrono::steady_clock::now();
        auto note_rate = [&](uint64_t b) {
            if (b == 0) return;
            const double us = std::max(1.0, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tjob).count());
            io_pf_bytes_.fetch_add(b, std::memory_order_relaxed);
            std::lock_guard<std::mutex> lk(io_mu_);
            const double r = (double) b / us;
            io_bw_ = io_bw_ <= 0.0 ? r : 0.9 * io_bw_ + 0.1 * r;
        };
#if defined(__linux__)
        if (io_fill_) {
            static thread_local std::vector<uint8_t> scratch;
            Span sp[3];
            const int ns = spans(layer, expert, sp);
            uint64_t got = 0;
            for (int i = 0; i < ns; ++i) {
                if (sp[i].fd < 0 || resident_sampled(sp[i].p, sp[i].n) >= sp[i].n) continue;
                if (scratch.size() < sp[i].n) scratch.resize((size_t) sp[i].n);
                const auto t0 = std::chrono::steady_clock::now();
                if (pread_full(sp[i].fd, scratch.data(), sp[i].n, sp[i].off)) {
                    io_pread_bytes_.fetch_add(sp[i].n, std::memory_order_relaxed);
                    io_pread_us_.fetch_add((uint64_t) std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count(),
                                           std::memory_order_relaxed);
                    io_pread_n_.fetch_add(1, std::memory_order_relaxed);
                    got += sp[i].n;
                }
            }
            if (got > 0) {
                io_pf_blobs_.fetch_add(1, std::memory_order_relaxed);
                note_rate(got);
                if (pf_mark_ && ahead) pf_mark_[index].store(1, std::memory_order_relaxed);   // scored at the demand
            } else {
                io_pf_skips_.fetch_add(1, std::memory_order_relaxed);
            }
            continue;
        }
#endif
        uint64_t total = 0;
        if (cached_bytes(layer, expert, total, false) >= total) {
            io_pf_skips_.fetch_add(1, std::memory_order_relaxed);
            continue;
        }
        size_t v = 0;
        bool fill = false;
        uint8_t* dst = nullptr;
        {
            std::lock_guard<std::mutex> lk(stage_mu_);
            if (stage_blob_ == 0) continue;
            const bool have = claim_stage((int64_t) layer * n_expert_ + expert, v, fill, /*ahead=*/true);
            if (have || !fill) continue;   // already staged or being read, or no buffer
            stage_pf_[v] = ahead ? 1 : 0;
            dst = stage_buf_[v].get();
        }
        const bool ok = copy_from_files(layer, expert, dst);
        io_pf_blobs_.fetch_add(1, std::memory_order_relaxed);
        if (ok) {
            const uint64_t bb = strata::kernels::cpu::expert_layout().blob_bytes(layer, expert);
            file_read_bytes_.fetch_add(bb, std::memory_order_relaxed);
            note_rate(bb);
        }
        {
            std::lock_guard<std::mutex> lk(stage_mu_);
            stage_busy_[v] = 0;
            if (!ok) {
                stage_of_.erase(stage_key_[v]);
                stage_key_[v] = -1;
                stage_pf_[v] = 0;
            }
        }
        stage_cv_.notify_all();
    }
}

// The decode gate: whether this thread reads for the decode (the dispatch's thread, and the fetch threads it starts).
namespace { thread_local bool tl_decode = false; }
FileExpertSource::DecodeScope::DecodeScope() : prev(tl_decode) { tl_decode = true; }
FileExpertSource::DecodeScope::~DecodeScope() { tl_decode = prev; }
bool FileExpertSource::in_decode() { return tl_decode; }

// Once a decode window: the share of the window's demand bytes the page cache held (an EWMA, reported only).
void FileExpertSource::gate_tick() {
    if (!gate_on_) return;
    const uint64_t c = gate_c_.load(std::memory_order_relaxed), u = gate_u_.load(std::memory_order_relaxed);
    const uint64_t dc = c - gate_prev_c_, du = u - gate_prev_u_;
    gate_prev_c_ = c;
    gate_prev_u_ = u;
    if (!gate_open_.load(std::memory_order_relaxed)) ++gate_closed_w_;
    if (dc + du < (64ull << 20)) return;   // too few bytes read this window to judge
    const double h = (double) dc / (double) (dc + du);
    gate_ewma_ = gate_ewma_ < 0.0 ? h : 0.8 * gate_ewma_ + 0.2 * h;
}

// Every 16 decode windows: the page cache's room for the experts, and whether the read-ahead pays (the share of its
// bytes a layer then used, 64 MB at least read ahead to judge).  Upstream measured a closed gate's case: an 18 GiB RAM
// tier read 2.5 GB ahead in a run, 0% used, and decoded 9..16% slower with the read-ahead than without.  Closed for not
// paying, the gate opens again for a probe every 256 windows.
void FileExpertSource::gate_capacity() {
#if defined(__linux__)
    if (!gate_on_ || (gate_win_++ % 16) != 0) return;
    const uint64_t total = expert_bytes(), room = gate_cache_room();
    if (total == 0 || room == 0) return;   // unknown: the state stays
    gate_ratio_ = (double) room / (double) total;
    const uint64_t pf = io_pf_bytes_.load(std::memory_order_relaxed), used = io_pf_used_bytes_.load(std::memory_order_relaxed);
    const uint64_t dpf = pf - gate_prev_pf_, dused = used - gate_prev_used_;
    gate_prev_pf_ = pf;
    gate_prev_used_ = used;
    if (dpf >= (64ull << 20)) gate_useful_ = (double) dused / (double) dpf;
    const bool open = gate_open_.load(std::memory_order_relaxed);
    // A benefit-only closure must still get its periodic probe in the hysteresis band (#4538, #4537).
    // Only a real capacity closure needs the high watermark before reopening.
    const bool room_ok = (open || gate_useless_) ? gate_ratio_ >= gate_lo_ : gate_ratio_ > gate_hi_;
    bool want = room_ok;
    if (room_ok && open && gate_win_ > 16 && (dpf < (128ull << 20) || gate_useful_ < gate_min_useful_)) {
        want = false;
        gate_useless_ = true;
        gate_useless_since_ = gate_win_;
    } else if (room_ok && !open && gate_useless_) {
        want = gate_win_ - gate_useless_since_ >= 256;   // the probe
        if (want) gate_useless_ = false;
    }
    if (!room_ok) gate_useless_ = false;
    if (want != open) { gate_open_.store(want, std::memory_order_relaxed); ++gate_flips_; }
#endif
}


bool FileExpertSource::open(const std::string& pack_dir, int64_t n_layers, int64_t n_expert, std::string& err) {
    close();
    if (n_layers <= 0 || n_expert <= 0) { err = "FileExpertSource: the geometry is empty"; return false; }
    const auto& layout = strata::kernels::cpu::expert_layout();
    if (layout.n_layers != n_layers || layout.n_expert != n_expert) {
        err = "FileExpertSource: the requested geometry does not match the loaded expert layout";
        return false;
    }
    if ((uint64_t) n_layers > (uint64_t) std::numeric_limits<int64_t>::max() / (uint64_t) n_expert) {
        err = "FileExpertSource: the expert count overflows";
        return false;
    }
    const uint64_t blob_count = (uint64_t) n_layers * (uint64_t) n_expert;
    if (blob_count > (uint64_t) std::numeric_limits<int64_t>::max() ||
        (uint64_t) n_layers > (uint64_t) std::numeric_limits<size_t>::max()) {
        err = "FileExpertSource: the expert count overflows";
        return false;
    }

    std::vector<uint64_t> layer_offsets((size_t) n_layers), layer_blob_bytes((size_t) n_layers);
    const uint64_t want = layout.total;
    if (want == 0 || want > (uint64_t) std::numeric_limits<size_t>::max()) {
        err = "FileExpertSource: the loaded expert layout has an invalid size";
        return false;
    }
    if (!layout.native) {
        if (blob_count > std::numeric_limits<uint64_t>::max() / (uint64_t) strata::kernels::cpu::BLOB) {
            err = "FileExpertSource: the canonical expert size overflows";
            return false;
        }
        const uint64_t canonical_size = blob_count * (uint64_t) strata::kernels::cpu::BLOB;
        if (want != canonical_size) {
            err = "FileExpertSource: the canonical expert layout has an inconsistent size";
            return false;
        }
        const uint64_t bytes = (uint64_t) strata::kernels::cpu::BLOB;
        const uint64_t layer_bytes = (uint64_t) n_expert * bytes;
        for (int64_t layer = 0; layer < n_layers; ++layer) {
            layer_offsets[(size_t) layer] = (uint64_t) layer * layer_bytes;
            layer_blob_bytes[(size_t) layer] = bytes;
        }
    } else {
        if (layout.offset.size() != (size_t) n_layers || layout.bytes.size() != (size_t) n_layers ||
            layout.fmt.size() != (size_t) n_layers) {
            err = "FileExpertSource: the native expert layout is incomplete";
            return false;
        }
        uint64_t at = 0;
        for (int64_t layer = 0; layer < n_layers; ++layer) {
            const size_t i = (size_t) layer;
            const uint64_t bytes = (uint64_t) layout.fmt[i].bytes;
            if (layout.offset[i] != at || bytes == 0 || layout.bytes[i] != bytes ||
                bytes > std::numeric_limits<uint64_t>::max() / (uint64_t) n_expert) {
                err = "FileExpertSource: the native expert layout is invalid at layer " + std::to_string(layer);
                return false;
            }
            const uint64_t layer_bytes = layout.layer_bytes(layer);
            if (at > want || layer_bytes > want - at) {
                err = "FileExpertSource: the native expert layout exceeds its declared size at layer " +
                      std::to_string(layer);
                return false;
            }
            layer_offsets[i] = layout.offset[i];
            layer_blob_bytes[i] = bytes;
            at += layer_bytes;
        }
        if (at != want) {
            err = "FileExpertSource: the native expert layout has an inconsistent size";
            return false;
        }
    }
    const std::string path = pack_dir + (layout.mixed() ? "/experts.v2.bin" : "/experts.bin");
    if (layout.native && !layout.mixed() && !gguf_.empty() && !std::filesystem::exists(path)) {
        // CS-T: no experts.bin - the model's GGUF shards, read in place
        blobs_ = (int64_t) blob_count;
        n_layers_ = n_layers;
        n_expert_ = n_expert;
        layer_offsets_ = std::move(layer_offsets);
        layer_blob_bytes_ = std::move(layer_blob_bytes);
        if (!open_gguf(err)) { close(); return false; }
        record_inputs(path, gguf_, layout, true);
        return true;
    }

    const int fd = open_read_only(path);
    if (fd < 0) { err = "FileExpertSource: cannot open " + path; return false; }
    uint64_t have = 0;
    if (!file_bytes(fd, have)) { close_file(fd); err = "FileExpertSource: cannot stat " + path; return false; }
    if (have != want) {
        char buf[400];
        std::snprintf(buf, sizeof buf,
                      "FileExpertSource: %s is %llu B but the loaded expert layout requires %llu B - this is not "
                      "the pack this geometry came from",
                      path.c_str(), (unsigned long long) have, (unsigned long long) want);
        close_file(fd);
        err = buf;
        return false;
    }
    const uint8_t* view = map_read_only(fd, want);
    if (view == nullptr) { close_file(fd); err = "FileExpertSource: mmap failed on " + path; return false; }
#if !defined(_WIN32)
    advise_mapped_experts(view, (size_t) want, path);
#endif
    fd_ = fd;
    bin_path_ = path;
    paths_.assign(1, path);
    base_ = view;
    blobs_ = (int64_t) blob_count;
    n_layers_ = n_layers;
    n_expert_ = n_expert;
    mapped_bytes_ = want;
    layer_offsets_ = std::move(layer_offsets);
    layer_blob_bytes_ = std::move(layer_blob_bytes);
    open_verify_handles();
    record_inputs(path, gguf_, layout, false);
    return true;
}

bool FileExpertSource::register_on(int device, std::string& err) {
    if (registered_on(device) || (!complement_ready_ && xstage_ == nullptr)) return true;
    // layer_devices: a part in the device's own host USM needs no registration, and another maker's part holds
    // layers this device does not run
    const bool by_device = !complement_chunks_.empty() && complement_chunks_[0].owner >= 0;
    std::vector<std::pair<void*, size_t>> blocks;
    if (!complement_chunks_.empty()) {
        for (const ComplementChunk& c : complement_chunks_)
            if (!by_device || (c.owner != device && strata::gpu::same_backend(c.owner, device)))
                blocks.emplace_back(c.host, (size_t) (c.end - c.start));
    } else if (complement_arena_ != nullptr && complement_bytes_ > 0)
        blocks.emplace_back(complement_arena_, (size_t) complement_bytes_);
    // the exchange buffers: another maker's host USM is not registered here, and their copies stay pageable
    if (xstage_ != nullptr && xstage_cap_ > 0 && !(xstage_pinned_ && !strata::gpu::same_backend(xstage_dev_, device)))
        blocks.emplace_back(xstage_, (size_t) xstage_cap_ * (size_t) xstage_blob_);
    std::vector<void*> regs;
    for (const auto& [p, n] : blocks) {
        if (!strata::gpu::host_register_on(device, p, n)) {
            for (void* r : regs) strata::gpu::host_unregister_on(device, r);
            err = std::string("registering the RAM copy on GPU ") + std::to_string(device) + ": " +
                  strata::gpu::last_error();
            return false;
        }
        regs.push_back(p);
    }
    stage_reg_.emplace_back(device, std::move(regs));
    return true;
}

bool FileExpertSource::pin_by_device(std::vector<uint64_t>& offsets, std::vector<ComplementChunk>& chunks,
                                     std::string& note) const {
    if (layer_dev_.empty()) return false;
    const int here = current_device();
    auto owner_of = [&](size_t i) {
        const size_t l = i / (size_t) n_expert_;
        return l < layer_dev_.size() && layer_dev_[l] >= 0 ? layer_dev_[l] : here;
    };
    std::vector<int> owners;
    for (size_t i = 0; i < offsets.size(); ++i)
        if (offsets[i] != kNoComplement && std::find(owners.begin(), owners.end(), owner_of(i)) == owners.end())
            owners.push_back(owner_of(i));
    if (owners.size() < 2) return false;
    std::vector<size_t> order;   // the blobs in their offsets' order, which each device's part keeps
    for (size_t i = 0; i < offsets.size(); ++i)
        if (offsets[i] != kNoComplement) order.push_back(i);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return offsets[a] < offsets[b]; });
    std::vector<uint64_t> packed(offsets.size(), kNoComplement);
    std::vector<ComplementChunk> got;
    uint64_t at = 0;
    bool ok = true;
    for (size_t k = 0; k < owners.size() && ok; ++k) {
        const uint64_t start = at;
        for (const size_t i : order)
            if (owner_of(i) == owners[k]) {
                packed[i] = at;
                at += strata::kernels::cpu::expert_layout().blob_bytes((int64_t) (i / (size_t) n_expert_),
                                                                        (int64_t) (i % (size_t) n_expert_));
            }
        const OnDevice on(owners[k]);
        void* h = nullptr;
        void* d = nullptr;
        const uint64_t chunk_bytes = at - start;
        const int hip_mode = hip_arena::active() ? hip_arena::choose((size_t) chunk_bytes) : hip_arena::kCoherent;
        std::string guard_why;
        ok = guarded_pin_alloc(
            owners[k], chunk_bytes,
            [&] {
                return hip_mode != hip_arena::kCoherent ? hip_arena::alloc(&h, (size_t) chunk_bytes, hip_mode)
                                                        : strata::gpu::alloc_host(&h, (size_t) chunk_bytes);
            },
            guard_why);
        if (h != nullptr) got.push_back({start, at, (uint8_t*) h, nullptr, owners[k]});
        ok = ok && strata::gpu::device_pointer(&d, h) && d != nullptr;
        if (ok) got.back().device = (const uint8_t*) d;
        else if (!guard_why.empty()) note = guard_why;
    }
    if (!ok) {
        std::fprintf(stderr, "FileExpertSource: a part of the page-locked copy for GPU %d was refused (%s): one copy\n",
                     got.empty() ? owners[0] : got.back().owner,
                     note.empty() ? strata::gpu::last_error() : note.c_str());
        for (const ComplementChunk& c : got) {
            (void) strata::gpu::free(c.host);
            note_pin_released(c.end - c.start);
        }
        return false;
    }
    chunks.swap(got);
    offsets.swap(packed);
    note = "page-locked and mapped, one part per GPU's runtime (" + std::to_string(chunks.size()) +
           ": each GPU's layers in its own host USM)";
    return true;
}

bool FileExpertSource::registered_on(int device) const {
    for (const auto& o : stage_reg_)
        if (o.first == device) return true;
    return false;
}

void FileExpertSource::close() {
    destroy_cold_pools();
    io_stop();
    ram_stop();
    if (complement_arena_ || xstage_) strata::gpu::device_sync();
    for (auto& o : stage_reg_) {   // before the memory goes, and after that GPU's copies from it
        const OnDevice on(o.first);
        (void) strata::gpu::device_sync();
        for (void* p : o.second) strata::gpu::host_unregister_on(o.first, p);
    }
    stage_reg_.clear();
    inputs_.clear();
    if (!complement_chunks_.empty()) {
        for (const ComplementChunk& c : complement_chunks_) {
            (void) strata::gpu::free(c.host);
            note_pin_released(c.end - c.start);
        }
        complement_chunks_.clear();
    } else if (complement_arena_ != nullptr) {
        if (complement_pinned_ && !complement_partial_) {
            (void) strata::gpu::free(complement_arena_);
            note_pin_released(complement_bytes_);
        } else {
            if (complement_partial_) (void) strata::gpu::host_unregister(complement_arena_);
            if (complement_locked_ > 0)
                strata::platform::unlock_resident((uint8_t*) complement_arena_ + complement_lock_off_, complement_locked_);
            std::free(complement_arena_);
        }
    }
    if (xstage_ != nullptr) {
        if (xstage_pinned_) (void) strata::gpu::free(xstage_);
        else std::free(xstage_);
    }
    xstage_ = nullptr;
    xstage_pinned_ = false;
    xstage_cap_ = 0;
    xstage_blob_ = 0;
    override_.clear();
    staged_.clear();
    exchange_storage_.clear();
    exchanges_ = 0;
    file_reads_.store(0);
    complement_arena_ = nullptr;
    complement_host_ = nullptr;
    complement_device_ = nullptr;
    complement_bytes_ = 0;
    complement_offsets_.clear();
    complement_pinned_ = false;
    complement_partial_ = false;
    complement_pin_limit_ = 0;
    complement_lock_off_ = 0;
    complement_ready_ = false;
    complement_locked_ = 0;
    complement_lent_slots_ = 0;
    if (!maps_.empty()) {
        for (Map& m : maps_) {
            if (!m.closed && m.base != nullptr) unmap_read_only(m.base, m.bytes);
            if (m.fd >= 0) close_file(m.fd);
        }
        maps_.clear();
        base_ = nullptr;   // one of the views above
    }
    role_ptr_.clear();
    role_bytes_.clear();
    role_stride_.clear();
    role_file_.clear();
    paths_.clear();
    for (void* d : direct_) close_direct_handle(d);
    direct_.clear();
    direct_sector_ = 4096;
    startup_ub_ = false;
    {
        std::lock_guard<std::mutex> lk(stage_mu_);
        stage_buf_.clear();
        stage_key_.clear();
        stage_epoch_.clear();
        stage_used_.clear();
        stage_busy_.clear();
        stage_pf_.clear();
        stage_of_.clear();
        stage_blob_ = 0;
        stage_seq_ = 0;
        epoch_ = 0;
        last_layer_ = -1;
        stage_grew_ = false;
    }
    ram_reads_.store(0);
    warm_stamp_.reset();
    warm_hits_.store(0);
    warm_count_.store(0);
    pf_mark_.reset();
    zc_keys_.clear();
    zc_count_.store(0);
    bin_path_.clear();
    io_fill_ = false;
    io_stats_ = false;
    io_ahead_ = true;
    io_sched_ = false;
    io_bw_ = 0.0;
    io_win_us_ = 0.0;
    io_useful_ = -1.0;
    io_scale_ = 1.0;
    io_win_t0_ = {};
    io_q_bytes_ = io_win_bytes_ = io_prev_pf_ = io_prev_used_ = 0;
    io_epoch_.store(0);
    io_pf_late_.store(0);
    io_pf_rej_conf_.store(0);
    io_pf_rej_budget_.store(0);
    io_cached_.store(0); io_uncached_.store(0); io_pread_bytes_.store(0); io_pread_us_.store(0); io_pread_n_.store(0);
    io_pf_jobs_.store(0); io_pf_demand_.store(0); io_pf_blobs_.store(0); io_pf_skips_.store(0); io_pf_dropped_.store(0);
    io_pf_used_.store(0); io_pf_unused_.store(0); io_pf_bytes_.store(0); io_pf_used_bytes_.store(0);
    io_crit_us_.store(0); io_crit_n_.store(0);
    gate_on_ = false;
    gate_open_.store(true);
    gate_c_.store(0); gate_u_.store(0);
    gate_prev_c_ = gate_prev_u_ = gate_prev_pf_ = gate_prev_used_ = 0;
    gate_win_ = gate_useless_since_ = gate_closed_w_ = gate_flips_ = 0;
    gate_ewma_ = gate_ratio_ = -1.0;
    gate_useful_ = 1.0;
    gate_useless_ = false;
    file_read_bytes_.store(0);
    file_blob_bytes_.store(0);
    file_us_.store(0);
    if (!unmapped_ && base_ != nullptr) unmap_read_only(base_, mapped_bytes_);
    if (fd_ >= 0) close_file(fd_);
    unmapped_ = false;
    fd_ = -1;
    base_ = nullptr;
    blobs_ = 0;
    n_layers_ = 0;
    n_expert_ = 0;
    mapped_bytes_ = 0;
    layer_offsets_.clear();
    layer_blob_bytes_.clear();
    reads_ = 0;
}


bool ExpertSource::copy_blob(int64_t layer, int64_t expert, uint8_t* dst) {
    const uint8_t* b = blob(layer, expert);
    if (b == nullptr || dst == nullptr) return false;
    std::memcpy(dst, b, (size_t) strata::kernels::cpu::expert_layout().blob_bytes(layer, expert));
    return true;
}

// ================================ CS-T: THE GGUF SHARDS IN PLACE ================================
//
// A native pack without experts.bin: every file native_experts.txt names is mapped (MapViewOfFile / mmap, no
// flag - the same retention argument as experts.bin above), and an expert's blob [gate rows | up rows | down rows]
// is three slices of three tensors, possibly in two shards (UD-Q4_K_XL's layer 11).  Nothing is read at open; a
// blob is assembled when it is asked for (`blob`, into a small pool of buffers) or copied where it is needed
// (`copy_blob`: the RAM copy, the prompt path's pinned stager buffers).
bool FileExpertSource::open_gguf(std::string& err) {
    const auto& lay = strata::kernels::cpu::expert_layout();
    if (!check_experts_gguf(gguf_, lay, err)) { err = "FileExpertSource: " + err; return false; }
    const size_t cut = gguf_.find_last_of("/\\");
    const std::string dir = cut == std::string::npos ? std::string() : gguf_.substr(0, cut + 1);
    std::map<std::string, size_t> index;
    role_ptr_.assign((size_t) (3 * n_layers_), nullptr);
    role_bytes_.assign((size_t) (3 * n_layers_), 0);
    role_stride_.assign((size_t) (3 * n_layers_), 0);
    role_file_.assign((size_t) (3 * n_layers_), 0);
    for (int64_t l = 0; l < n_layers_; ++l) {
        const auto& fm = lay.fmt[(size_t) l];
        const bool fused_gu = (size_t) l < lay.gguf_fused_gu.size() && lay.gguf_fused_gu[(size_t) l] != 0;
        const uint64_t down_bytes = (fm.tail_off != 0 ? fm.tail_off : lay.bytes[(size_t) l]) - fm.down_off;
        const uint64_t per[3] = {fm.up_off, fm.down_off - fm.up_off, down_bytes};
        const uint64_t stride[3] = {fused_gu ? fm.down_off : per[0], fused_gu ? fm.down_off : per[1], per[2]};
        for (int r = 0; r < 3; ++r) {
            if (!fm.has_gate && r == 0) continue;
            const size_t i = (size_t) (3 * l + r);
            const std::string path = lay.gguf_file.size() > i && !lay.gguf_file[i].empty() ? dir + lay.gguf_file[i]
                                                                                            : gguf_;
            auto it = index.find(path);
            if (it == index.end()) {
                Map m;
                const int fd = open_read_only(path);
                uint64_t size = 0;
                if (fd < 0 || !file_bytes(fd, size) || size == 0) {
                    if (fd >= 0) close_file(fd);
                    err = "FileExpertSource: cannot open " + path;
                    return false;
                }
                const uint8_t* view = map_read_only(fd, size);
                if (view == nullptr) { close_file(fd); err = "FileExpertSource: cannot map " + path; return false; }
#if !defined(_WIN32)
                advise_mapped_experts(view, (size_t) size, path);
#endif
                m.fd = fd;
                m.bytes = size;
                m.base = view;
                maps_.push_back(m);
                paths_.push_back(path);
                it = index.emplace(path, maps_.size() - 1).first;
            }
            const Map& m = maps_[it->second];
            role_file_[i] = (int) it->second;
            const uint64_t at = lay.gguf_off[i];
            const uint64_t span_end = n_expert_ > 0 ? (uint64_t) (n_expert_ - 1) * stride[r] + per[r] : 0;
            if (at > m.bytes || span_end > m.bytes - at) {   // check_experts_gguf proved it; the mapping must agree
                err = "FileExpertSource: an expert span runs past the end of " + path;
                return false;
            }
            role_ptr_[i] = m.base + (size_t) at;
            role_bytes_[i] = per[r];
            role_stride_[i] = stride[r];
        }
    }
    base_ = maps_.front().base;       // "opened"; mapped_blob answers nullptr in this mode
    warm_stamp_.reset(new std::atomic<uint32_t>[(size_t) (n_layers_ * n_expert_)]());
    for (uint64_t b : layer_blob_bytes_) stage_blob_ = std::max(stage_blob_, b);
    open_verify_handles();
    return true;
}

bool FileExpertSource::copy_from_files(int64_t layer, int64_t expert, uint8_t* dst) const {
    if (dst == nullptr || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return false;
    if (!direct_.empty()) {   // #286: from the drive; a failed read falls back to the mapping below
        const Fill f{0, layer, expert, dst};
        if (read_direct(&f, 1)) {
            verify_blob(layer, expert, dst);
            return true;
        }
    }
#if defined(__linux__)
    if (io_stats_) {   // what the page cache held of the blob (and, in the decode, for the gate)
        Span sp[3];
        const int ns = spans(layer, expert, sp);
        for (int i = 0; i < ns; ++i) {
            const uint64_t res = resident_in(sp[i].p, sp[i].n);
            io_cached_.fetch_add(res, std::memory_order_relaxed);
            io_uncached_.fetch_add(sp[i].n - res, std::memory_order_relaxed);
            if (gate_on_ && tl_decode) {
                gate_c_.fetch_add(res, std::memory_order_relaxed);
                gate_u_.fetch_add(sp[i].n - res, std::memory_order_relaxed);
            }
        }
    }
#endif
    if (!role_ptr_.empty()) {
        uint64_t at = 0;
        for (int r = 0; r < 3; ++r) {
            const size_t i = (size_t) (3 * layer + r);
            const uint64_t per = role_bytes_[i];
            if (per == 0 || role_ptr_[i] == nullptr) continue;
            const uint8_t* src = role_ptr_[i] + (size_t) ((uint64_t) expert * role_stride_[i]);
#if !defined(_WIN32)
            // read, not copied from the mapping: a slice of megabytes in one request instead of a fault a page (the
            // resident copy of GLM-5.3-Flash's 88 GiB from the drive: 0.65 GB/s through the mapping, 2026-10-19)
            // with the I/O path on, through its own descriptor: POSIX_FADV_RANDOM reads exactly the slice, where the
            // mapping's descriptor would read ahead past it (and that read-ahead advice is the mapping's as well)
            const Map& m = maps_[(size_t) role_file_[i]];
            const int fd = (size_t) role_file_[i] < io_fds_.size() ? io_fds_[(size_t) role_file_[i]] : m.fd;
            if (fd >= 0) {
                uint64_t done = 0;
                while (done < per) {
                    const ssize_t n = ::pread(fd, dst + at + done, (size_t) (per - done),
                                              (off_t) ((uint64_t) (src - m.base) + done));
                    if (n <= 0) break;
                    done += (uint64_t) n;
                }
                if (done == per) { at += per; continue; }
            }
#endif
            std::memcpy(dst + at, src, (size_t) per);
            strata::core::release_mapped_pages(src, (size_t) per);
            at += per;
        }
        const auto& lay = strata::kernels::cpu::expert_layout();
        const auto& fm = lay.fmt[(size_t) layer];
        if (fm.tail_off != 0) {
            const size_t idx = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
            std::array<float, 4> tail = {1.0f, 1.0f, 1.0f, 0.0f};
            if (idx < lay.gguf_nvfp4_tails.size()) tail = lay.gguf_nvfp4_tails[idx];
            std::memcpy(dst + fm.tail_off, tail.data(), sizeof(tail));
        }
        return true;
    }
    const uint8_t* b = mapped_blob(layer, expert);
    if (b == nullptr) return false;
    const size_t bytes = (size_t) strata::kernels::cpu::expert_layout().blob_bytes(layer, expert);
    std::memcpy(dst, b, bytes);
    strata::core::release_mapped_pages(b, bytes);
    return true;
}

// A blob assembled from the three role slices.  The buffer of a (layer, expert) is reused for another only once
// its blob has not been asked for during `kStageAge` layers (begin_layer) or 256 assemblies, whichever comes
// first, and never while it is being filled: the pool computes a layer's misses before it starts the next, and a
// fill (the GPU cache at startup, an adaptive swap, a helper GPU) copies the blob right away.
//
// `claim_stage` finds or reserves the buffer of `key` (stage_mu_ held): true when the blob is already there (or
// being filled by another thread - the caller then waits), false when the caller must fill buffer `v`.
bool FileExpertSource::claim_stage(int64_t key, size_t& v, bool& fill, bool ahead) {
    constexpr uint64_t kStageSeq = 256;
    const uint64_t seq = ++stage_seq_;
    auto it = stage_of_.find(key);
    fill = false;
    if (it != stage_of_.end()) {
        v = it->second;
        stage_epoch_[v] = epoch_;
        stage_used_[v] = seq;
        if (!ahead && stage_pf_[v]) {   // a layer asked for what was read ahead
            stage_pf_[v] = 0;
            io_pf_used_.fetch_add(1, std::memory_order_relaxed);
            io_pf_used_bytes_.fetch_add(strata::kernels::cpu::expert_layout().blob_bytes(key / n_expert_, key % n_expert_),
                                        std::memory_order_relaxed);
        }
        return true;
    }
    v = stage_buf_.size();
    uint64_t oldest = std::numeric_limits<uint64_t>::max();
    for (size_t i = 0; i < stage_buf_.size(); ++i)
        if (!stage_busy_[i] && (stage_epoch_[i] + kStageAge <= epoch_ || stage_used_[i] + kStageSeq <= seq) &&
            stage_used_[i] < oldest) {
            oldest = stage_used_[i];
            v = i;
        }
    if (v == stage_buf_.size()) {
        if (stage_blob_ == 0) return false;   // upstream 34cf13848e: never allocate a 0-byte stage buffer
        stage_buf_.emplace_back(new (std::nothrow) uint8_t[(size_t) stage_blob_]);
        if (!stage_buf_.back()) { stage_buf_.pop_back(); return false; }
        stage_key_.push_back(-1);
        stage_epoch_.push_back(0);
        stage_used_.push_back(0);
        stage_busy_.push_back(0);
        stage_pf_.push_back(0);
        if (stage_buf_.size() == 512 && !stage_grew_) {
            stage_grew_ = true;
            std::fprintf(stderr, "FileExpertSource: %zu blobs assembled from the GGUF are in use at once (%.2f GiB)\n",
                         stage_buf_.size(), (double) stage_buf_.size() * (double) stage_blob_ / 1073741824.0);
        }
    } else {
        stage_of_.erase(stage_key_[v]);
        if (stage_pf_[v]) { stage_pf_[v] = 0; io_pf_unused_.fetch_add(1, std::memory_order_relaxed); }   // never asked for
    }
    stage_key_[v] = key;
    stage_epoch_[v] = epoch_;
    stage_used_[v] = seq;
    stage_busy_[v] = 1;
    stage_of_[key] = v;
    fill = true;
    return false;
}

// Fills buffer `v` (reserved by claim_stage) outside the lock, then publishes it.
bool FileExpertSource::fill_stage(size_t v, int64_t layer, int64_t expert, uint8_t* dst) {
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = copy_from_files(layer, expert, dst);
    publish_stage(v, layer, expert, ok, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
    return ok;
}

void FileExpertSource::publish_stage(size_t v, int64_t layer, int64_t expert, bool ok, double us) {
    file_us_.fetch_add((uint64_t) us, std::memory_order_relaxed);
    if (ok) {
        file_read_bytes_.fetch_add(strata::kernels::cpu::expert_layout().blob_bytes(layer, expert), std::memory_order_relaxed);
        file_blob_bytes_.fetch_add(strata::kernels::cpu::expert_layout().blob_bytes(layer, expert), std::memory_order_relaxed);
    }
    {
        std::lock_guard<std::mutex> lk(stage_mu_);
        stage_busy_[v] = 0;
        if (!ok) {
            stage_of_.erase(stage_key_[v]);
            stage_key_[v] = -1;
        }
    }
    stage_cv_.notify_all();
}

const uint8_t* FileExpertSource::staged_blob(int64_t layer, int64_t expert) {
    const int64_t key = layer * n_expert_ + expert;
    size_t v = 0;
    bool fill = false;
    uint8_t* dst = nullptr;
    const auto t0 = std::chrono::steady_clock::now();
    auto crit = [&] {
        if (!io_pf_) return;
        io_crit_us_.fetch_add((uint64_t) std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count(),
                              std::memory_order_relaxed);
        io_crit_n_.fetch_add(1, std::memory_order_relaxed);
    };
    {
        std::unique_lock<std::mutex> lk(stage_mu_);
        const bool have = claim_stage(key, v, fill);
        if (!have && !fill) return nullptr;
        dst = stage_buf_[v].get();
        if (have) {
            // another thread (a prefetch, a read ahead, the adaptive tier) is filling it: wait for that
            stage_cv_.wait(lk, [&] { return !stage_busy_[v] || stage_key_[v] != key; });
            if (stage_key_[v] != key) return nullptr;   // its fill failed
            lk.unlock();
            crit();
            return dst;
        }
    }
    const bool ok = fill_stage(v, layer, expert, dst);
    crit();
    return ok ? dst : nullptr;
}

void FileExpertSource::prefetch(int64_t layer, const int64_t* experts, int64_t n) {
    if (n <= 0 || layer < 0 || layer >= n_layers_) return;
    if (io_fill_ && io_pf_ && direct_.empty()) {   // experts.bin: the layer's uncached blobs go to the I/O threads; the
        for (int64_t i = 0; i < n; ++i) {          // kernels that reach one before it lands wait on its pages
            const int64_t e = experts[i];
            if (e < 0 || e >= n_expert_) continue;
            const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) e;
            if (pf_mark_ && pf_mark_[index].exchange(0, std::memory_order_relaxed)) {   // read ahead, now asked for
                io_pf_used_.fetch_add(1, std::memory_order_relaxed);
                io_pf_used_bytes_.fetch_add(strata::kernels::cpu::expert_layout().blob_bytes(layer, e), std::memory_order_relaxed);
            }
            if (complement_ready_ && resident_blob(index) != nullptr) continue;
            if (!override_.empty() && override_[index] != nullptr) continue;
            uint64_t total = 0;
            if (cached_bytes(layer, e, total, false) >= total) continue;
            io_pf_demand_.fetch_add(1, std::memory_order_relaxed);
            io_enqueue(layer, e, false);
        }
        return;
    }
    if (!staged()) return;
    std::vector<Fill> todo;
    const auto t0 = std::chrono::steady_clock::now();
    claim_todo(layer, experts, n, todo, false);
    fill_many(todo);
    if (io_pf_ && !todo.empty()) {
        io_crit_us_.fetch_add((uint64_t) std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count(),
                              std::memory_order_relaxed);
        io_crit_n_.fetch_add(1, std::memory_order_relaxed);
    }
}

void FileExpertSource::claim_todo(int64_t layer, const int64_t* experts, int64_t n, std::vector<Fill>& todo, bool zc) {
    // zero-copy (upstream 149, STRATA_COLD_OVERLAP=4): the GGUF in place, mapped and buffered - an expert the page
    // cache holds whole is computed from the mapping (its three tensors' rows), not assembled into a stage buffer
    // first.  Decided here, before the lock.
    zc_keys_.clear();
    std::vector<char> zc_ok;
    const auto& lay = strata::kernels::cpu::expert_layout();
    if (zc && !role_ptr_.empty() && direct_.empty() && lay.native && lay.fmt[(size_t) layer].tail_off == 0) {
        zc_ok.assign((size_t) n, 0);
        for (int64_t i = 0; i < n; ++i) {
            const int64_t e = experts[i];
            if (e < 0 || e >= n_expert_) continue;
            const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) e;
            if (complement_ready_ && resident_blob(index) != nullptr) continue;   // in the RAM copy
            if (!override_.empty() && override_[index] != nullptr) continue;
            uint64_t total = 0;
            const uint64_t c = cached_bytes(layer, e, total, true);
            zc_ok[(size_t) i] = total > 0 && c >= total ? 1 : 0;   // no residency query (not Linux): never
        }
    }
    std::lock_guard<std::mutex> lk(stage_mu_);
    for (int64_t i = 0; i < n; ++i) {
        const int64_t e = experts[i];
        if (e < 0 || e >= n_expert_) continue;
        const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) e;
        if (complement_ready_ && resident_blob(index) != nullptr)
            continue;                                     // in the RAM copy
        if (!override_.empty() && override_[index] != nullptr) continue;
        if (!zc_ok.empty() && zc_ok[(size_t) i] && stage_of_.find(layer * n_expert_ + e) == stage_of_.end()) {
            zc_keys_.push_back(layer * n_expert_ + e);   // read from the mapping by the kernels themselves
            continue;
        }
        size_t v = 0;
        bool fill = false;
        if (!claim_stage(layer * n_expert_ + e, v, fill) && fill) {
            todo.push_back({v, layer, e, stage_buf_[v].get()});
            if (warm_stamp_) {
                const uint32_t s = warm_stamp_[index].load(std::memory_order_relaxed);
                if (s != 0 && (uint64_t) s + 3 >= epoch_ + 1) warm_hits_.fetch_add(1, std::memory_order_relaxed);
            }
        }
    }
}

int64_t FileExpertSource::prefetch_begin(int64_t layer, const int64_t* experts, int64_t n) {
    if (n <= 0 || layer < 0 || layer >= n_layers_) return 0;
    if (!staged() || (io_fill_ && io_pf_)) {
        prefetch(layer, experts, n);
        return 0;
    }
    std::vector<Fill> todo;
    const auto t0 = std::chrono::steady_clock::now();
    claim_todo(layer, experts, n, todo, true);
    fill_many(todo);
    if (io_pf_ && !todo.empty()) {
        io_crit_us_.fetch_add((uint64_t) std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count(),
                              std::memory_order_relaxed);
        io_crit_n_.fetch_add(1, std::memory_order_relaxed);
    }
    return 0;
}

bool FileExpertSource::zc_roles(int64_t layer, int64_t expert, const uint8_t** p) {
    const int64_t key = layer * n_expert_ + expert;
    if (std::find(zc_keys_.begin(), zc_keys_.end(), key) == zc_keys_.end()) return false;
    for (int r = 0; r < 3; ++r) {
        const size_t i = (size_t) (3 * layer + r);
        p[r] = role_ptr_[i] != nullptr ? role_ptr_[i] + (size_t) ((uint64_t) expert * role_stride_[i]) : nullptr;
    }
    const uint64_t bytes = layer_blob_bytes_[(size_t) layer];
    file_read_bytes_.fetch_add(bytes, std::memory_order_relaxed);
    if (complement_ready_) file_reads_.fetch_add(1, std::memory_order_relaxed);
    ++reads_;
    zc_count_.fetch_add(1, std::memory_order_relaxed);
    if (io_stats_) io_cached_.fetch_add(bytes, std::memory_order_relaxed);
    if (gate_on_ && tl_decode) gate_c_.fetch_add(bytes, std::memory_order_relaxed);
    return true;
}

void FileExpertSource::prefetch_pairs(const std::pair<int32_t, int32_t>* pairs, int64_t n) {
    if (direct_.empty() || pairs == nullptr || n <= 0) return;   // unbuffered only: the mapped fill stays as it was
    std::vector<Fill> todo;
    {
        std::lock_guard<std::mutex> lk(stage_mu_);
        for (int64_t i = 0; i < std::min<int64_t>(n, 64); ++i) {
            const int64_t l = pairs[i].first, e = pairs[i].second;
            if (l < 0 || e < 0 || l >= n_layers_ || e >= n_expert_) continue;
            size_t v = 0;
            bool fill = false;
            if (!claim_stage(l * n_expert_ + e, v, fill) && fill) todo.push_back({v, l, e, stage_buf_[v].get()});
        }
    }
    fill_many(todo);
}

bool FileExpertSource::advise_pairs(const std::pair<int32_t, int32_t>* pairs, int64_t n) const {
    if (base_ == nullptr || !direct_.empty() || !strata::platform::read_ahead_enabled()) return false;
    if (pairs == nullptr || n <= 0) return true;
    std::vector<std::pair<const void*, uint64_t>> ranges;
    ranges.reserve((size_t) n * (role_ptr_.empty() ? 1u : 3u));
    for (int64_t i = 0; i < n; ++i) {
        const int64_t l = pairs[i].first, e = pairs[i].second;
        if (l < 0 || e < 0 || l >= n_layers_ || e >= n_expert_) continue;
        if (role_ptr_.empty()) {   // experts.bin: the blob is one contiguous range
            if (const uint8_t* b = mapped_blob(l, e))
                ranges.emplace_back(b, strata::kernels::cpu::expert_layout().blob_bytes(l, e));
            continue;
        }
        for (int r = 0; r < 3; ++r) {
            const size_t k = (size_t) (3 * l + r);
            if (role_ptr_[k] != nullptr && role_bytes_[k] > 0)
                ranges.emplace_back(role_ptr_[k] + (size_t) ((uint64_t) e * role_stride_[k]), role_bytes_[k]);
        }
    }
    if (!ranges.empty()) strata::platform::advise_willneed_ranges(ranges.data(), ranges.size());
    return true;
}

void FileExpertSource::fill_many(const std::vector<Fill>& todo) {
    if (todo.empty()) return;
    if (!direct_.empty()) {
        // #286: overlapped batches - every role window of 16 blobs in flight at once; a big batch (the profile
        // fill) on up to 4 threads, a decode layer's few misses on this one
        std::atomic<size_t> next{0};
        auto work = [&] {
            for (size_t at; (at = next.fetch_add(16)) < todo.size();) {
                const size_t k = std::min<size_t>(16, todo.size() - at);
                const auto t0 = std::chrono::steady_clock::now();
                const bool ok = read_direct(todo.data() + at, k);
                if (ok)
                    for (size_t j = at; j < at + k; ++j) verify_blob(todo[j].layer, todo[j].e, todo[j].dst);
                const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                for (size_t i = at; i < at + k; ++i) {
                    const Fill& f = todo[i];
                    // a failed batch: each blob again on its own (copy_from_files falls back to the mapping)
                    if (ok) publish_stage(f.v, f.layer, f.e, true, us / (double) k);
                    else (void) fill_stage(f.v, f.layer, f.e, f.dst);
                }
            }
        };
        const size_t nt = std::min<size_t>(4, (todo.size() + 15) / 16);
        std::vector<std::thread> th;
        for (size_t t = 1; t < nt; ++t) th.emplace_back(work);
        work();
        for (auto& t : th) t.join();
        return;
    }
    // the page faults of a mapped read are one outstanding request each: several threads keep the SSD's queue full
    std::atomic<size_t> next{0};
    const bool dec = tl_decode;   // the decode gate counts the reads of the threads a decode layer starts
    auto work = [&] {
        tl_decode = dec;
        for (size_t i; (i = next.fetch_add(1)) < todo.size();)
            (void) fill_stage(todo[i].v, todo[i].layer, todo[i].e, todo[i].dst);
    };
    const size_t nt = std::min<size_t>(todo.size(), (size_t) fetch_threads_);
    std::vector<std::thread> th;
    for (size_t t = 1; t < nt; ++t) th.emplace_back(work);
    work();
    for (auto& t : th) t.join();
}

bool FileExpertSource::open_direct(std::string& why) {
#if defined(_WIN32)
    direct_sector_ = 4096;
    for (const std::string& path : paths_) {
        const int wide = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
        std::vector<wchar_t> w((size_t) (wide > 0 ? wide : 1), L'\0');
        if (wide > 0) MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, w.data(), wide);
        HANDLE h = CreateFileW(w.data(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                               FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
        if (h == INVALID_HANDLE_VALUE) {
            why += "; cannot open " + path + " unbuffered (error " + std::to_string((unsigned long long) GetLastError()) +
                   "), read through the file cache";
            for (void* d : direct_) close_direct_handle(d);
            direct_.clear();
            return false;
        }
        FILE_STORAGE_INFO fsi{};
        if (GetFileInformationByHandleEx(h, FileStorageInfo, &fsi, sizeof(fsi))) {
            uint64_t need = std::max<uint64_t>({4096ull, fsi.LogicalBytesPerSector, fsi.PhysicalBytesPerSectorForAtomicity});
            if (need > (1ull << 20)) need = (1ull << 20);
            uint64_t p2 = 4096ull;
            while (p2 < need) p2 <<= 1;
            direct_sector_ = std::max(direct_sector_, p2);
        }
        direct_.push_back(h);
    }
    if (role_ptr_.empty()) {
        std::lock_guard<std::mutex> lk(stage_mu_);
        for (uint64_t b : layer_blob_bytes_) stage_blob_ = std::max(stage_blob_, b);
    }
    return true;
#elif defined(__linux__)
    direct_sector_ = 4096;
    for (const std::string& path : paths_) {
        const int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
        if (fd < 0) {
            why += "; cannot open " + path + " with O_DIRECT (" + std::strerror(errno) + "), read through the file cache";
            for (void* d : direct_) close_direct_handle(d);
            direct_.clear();
            return false;
        }
#if defined(STATX_DIOALIGN)
        struct statx sx{};
        if (statx(fd, "", AT_EMPTY_PATH, STATX_DIOALIGN, &sx) == 0 && (sx.stx_mask & STATX_DIOALIGN) != 0) {
            uint64_t need = std::max<uint64_t>({4096ull, sx.stx_dio_mem_align, sx.stx_dio_offset_align});
            if (need > (1ull << 20)) need = (1ull << 20);
            uint64_t p2 = 4096ull;
            while (p2 < need) p2 <<= 1;
            direct_sector_ = std::max(direct_sector_, p2);
        }
#endif
        direct_.push_back((void*) (intptr_t) fd);
    }
    if (role_ptr_.empty()) {
        std::lock_guard<std::mutex> lk(stage_mu_);
        for (uint64_t b : layer_blob_bytes_) stage_blob_ = std::max(stage_blob_, b);
    }
    // Switching to unbuffered direct I/O means this source no longer reads through its buffered mmap views.
    if (!maps_.empty()) {
        for (const Map& m : maps_)
            if (m.base != nullptr) strata::core::unregister_reclaimable_mapping(m.base);
    } else if (base_ != nullptr) {
        strata::core::unregister_reclaimable_mapping(base_);
    }
    return true;
#else
    (void) why;
    return false;
#endif
}

uint64_t FileExpertSource::reclaimable_mapped_bytes() const {
    if (!direct_.empty() || unmapped_) return 0;
    uint64_t total = 0;
    if (maps_.empty()) {
        if (base_ != nullptr && mapped_bytes_ > 0)
            total += static_cast<uint64_t>(strata::core::probe_resident_mapped_bytes(base_, static_cast<size_t>(mapped_bytes_)));
    } else {
        for (const Map& m : maps_) {
            if (!m.closed && m.base != nullptr && m.bytes > 0)
                total += static_cast<uint64_t>(strata::core::probe_resident_mapped_bytes(m.base, static_cast<size_t>(m.bytes)));
        }
    }
    return total;
}

bool FileExpertSource::set_unbuffered(uint64_t ram_bytes, std::string& why, bool force) {
#if defined(_WIN32) || defined(__linux__)
    if (base_ == nullptr || paths_.empty() || !direct_.empty()) {
        why = !direct_.empty() ? "already unbuffered" : "no expert files open";
        return !direct_.empty();
    }
    if (force) {
        if (!open_direct(why)) return false;
        why = "forced direct unbuffered reads";
        return true;
    }
    const uint64_t experts = expert_bytes();
    const uint64_t arena = std::min(ram_bytes, experts);
    if (!file_tier_unbuffered_decide(arena, experts - arena, why)) return false;
    return open_direct(why);
#else
    (void) ram_bytes; (void) force;
    why = "through the file cache (no unbuffered reads on this platform)";
    return false;
#endif
}

bool FileExpertSource::begin_startup_unbuffered(std::string& why) {
#if defined(_WIN32)
    if (const char* v = strata::env_get("STARTUP_UNBUFFERED"); v != nullptr && v[0] != '\0' && std::strtol(v, nullptr, 10) == 0) {
        why = "XESTRATA_STARTUP_UNBUFFERED=0";
        return false;
    }
    if (base_ == nullptr || unmapped_ || startup_ub_ || paths_.empty() || layer_blob_bytes_.empty()) {
        why = "not open or already unmapped";
        return false;
    }
    if (!direct_.empty()) { why = "the file tier reads unbuffered already"; return false; }
    const auto t0 = std::chrono::steady_clock::now();
    const auto& lay = strata::kernels::cpu::expert_layout();
    std::vector<uint8_t> ref((size_t) lay.blob_bytes(0, 0));
    if (!role_ptr_.empty()) {
        uint64_t at = 0;
        for (int r = 0; r < 3; ++r) {
            const size_t i = (size_t) r;
            const uint64_t per = role_bytes_[i];
            if (per == 0 || role_ptr_[i] == nullptr) continue;
            std::memcpy(ref.data() + at, role_ptr_[i], (size_t) per);
            at += per;
        }
        const auto& fm = lay.fmt[0];
        if (fm.tail_off != 0) {
            std::array<float, 4> tail = {1.0f, 1.0f, 1.0f, 0.0f};
            if (!lay.gguf_nvfp4_tails.empty()) tail = lay.gguf_nvfp4_tails[0];
            std::memcpy(ref.data() + fm.tail_off, tail.data(), sizeof(tail));
        }
    } else {
        const uint8_t* m = mapped_blob(0, 0);
        if (m == nullptr) { why = "the first blob is not mapped"; return false; }
        std::memcpy(ref.data(), m, ref.size());
    }
    if (!maps_.empty()) {
        for (Map& m : maps_) {
            if (!m.closed && m.base != nullptr) unmap_read_only(m.base, m.bytes);
            m.closed = true;   // m.base stays for offset arithmetic until map_view remaps
            if (m.fd >= 0) { close_file(m.fd); m.fd = -1; }
        }
    } else {
        unmap_read_only(base_, mapped_bytes_);
        if (fd_ >= 0) { close_file(fd_); fd_ = -1; }
    }
    unmapped_ = true;
    std::string fail;
    if (open_direct(fail)) {
        std::vector<uint8_t> probe(ref.size());
        const Fill f{0, 0, 0, probe.data()};
        if (read_direct(&f, 1) && std::memcmp(probe.data(), ref.data(), ref.size()) == 0) {
            startup_ub_ = true;
            startup_blob_bytes_ = file_blob_bytes_.load();
            startup_us_ = file_us_.load();
            char note[96];
            std::snprintf(note, sizeof note, "the view closed until the RAM copy is built; %.0f ms",
                          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            why = note;
            return true;
        }
        fail = "an unbuffered read of the first blob failed or differed from the mapping";
        for (void* d : direct_) close_direct_handle(d);
        direct_.clear();
        if (role_ptr_.empty()) {
            // experts.bin: stage buffers were only for unbuffered startup; GGUF in place keeps its pool size (34cf13848e)
            std::lock_guard<std::mutex> lk(stage_mu_);
            stage_blob_ = 0;
        }
    }
    std::string again;
    why = map_view(again) ? fail : fail + "; " + again;
    return false;
#else
    why = "Windows only";
    return false;
#endif
}

bool FileExpertSource::end_startup_unbuffered(std::string& why) {
    if (!startup_ub_) return true;
    startup_ub_ = false;
    if (!map_view(why)) {
        why += ": the file tier reads it unbuffered";
        return false;
    }
    for (void* d : direct_) close_direct_handle(d);
    direct_.clear();
    release_startup_stage();
    file_blob_bytes_.store(startup_blob_bytes_);
    file_us_.store(startup_us_);
    return true;
}

// The stage-pool step of end_startup_unbuffered (upstream 34cf13848e): experts.bin hands out its mapping so the
// startup stage buffers go, whereas GGUF in place keeps its pool and stage_blob_ for the rest of the run.
void FileExpertSource::release_startup_stage() {
    if (!role_ptr_.empty()) return;
    std::lock_guard<std::mutex> lk(stage_mu_);
    stage_buf_.clear();
    stage_key_.clear();
    stage_epoch_.clear();
    stage_used_.clear();
    stage_busy_.clear();
    stage_pf_.clear();
    stage_of_.clear();
    stage_blob_ = 0;
}

bool FileExpertSource::map_view(std::string& why) {
#if defined(_WIN32)
    if (!maps_.empty()) {
        for (size_t fi = 0; fi < maps_.size(); ++fi) {
            Map& gm = maps_[fi];
            if (!gm.closed) continue;
            const std::string& path = paths_[fi];
            const int fd = open_read_only(path);
            uint64_t sz = 0;
            const bool same = fd >= 0 && file_bytes(fd, sz) && sz == gm.bytes;
            const uint8_t* view = same ? map_read_only(fd, gm.bytes) : nullptr;
            if (view == nullptr) {
                why = fd >= 0 && !same ? (path + " changed size since it was opened")
                                       : (path + " could not be mapped again");
                if (fd >= 0) close_file(fd);
                return false;
            }
            for (size_t i = 0; i < role_file_.size(); ++i) {
                if ((size_t) role_file_[i] == fi) {
                    const uint64_t off = (uint64_t) (role_ptr_[i] - gm.base);
                    role_ptr_[i] = view + off;
                }
            }
            gm.base = view;
            gm.fd = fd;
            gm.closed = false;
        }
        base_ = maps_.front().base;
        unmapped_ = false;
        return true;
    }
    const std::string& path = paths_.front();
    const int fd = open_read_only(path);
    uint64_t sz = 0;
    const bool same = fd >= 0 && file_bytes(fd, sz) && sz == mapped_bytes_;
    const uint8_t* view = same ? map_read_only(fd, mapped_bytes_) : nullptr;
    if (view == nullptr) {
        why = fd >= 0 && !same ? std::string("experts.bin changed size since it was opened")
                               : std::string("experts.bin could not be mapped again");
        if (fd >= 0) close_file(fd);
        return false;
    }
    fd_ = fd;
    base_ = view;
    unmapped_ = false;
    return true;
#else
    why = "Windows only";
    return false;
#endif
}

bool FileExpertSource::read_direct(const Fill* fills, size_t n) const {
    if (fills == nullptr || n == 0 || direct_.empty()) return false;
#if defined(_WIN32)
    constexpr uint64_t kGap = 1ull << 20, kMerge = 32ull << 20;
    const uint64_t kSector = direct_sector_ >= 4096 ? direct_sector_ : 4096ull;
    const auto& lay = strata::kernels::cpu::expert_layout();
    struct Window { int file; uint64_t a0, size, skip, n, at; uint8_t* dst; size_t req; uint64_t in_req; };
    struct Req { HANDLE h; uint64_t a0, size, pos; };
    struct Scratch {
        uint8_t* buf = nullptr;
        size_t cap = 0;
        std::vector<HANDLE> ev;
        std::vector<OVERLAPPED> ov;
        std::vector<Window> win;
        std::vector<size_t> order;
        std::vector<Req> req;
        std::vector<DWORD> got;
        ~Scratch() {
            if (buf != nullptr) VirtualFree(buf, 0, MEM_RELEASE);
            for (HANDLE e : ev) CloseHandle(e);
        }
    };
    thread_local Scratch sc;
    sc.win.clear();
    for (size_t k = 0; k < n; ++k) {
        const Fill& f = fills[k];
        if (f.dst == nullptr || f.layer < 0 || f.e < 0 || f.layer >= n_layers_ || f.e >= n_expert_) return false;
        if (role_ptr_.empty()) {
            const uint64_t per = lay.blob_bytes(f.layer, f.e);
            const uint64_t off = lay.mixed() ? lay.blob_offset(f.layer, f.e)
                                             : layer_offsets_[(size_t) f.layer] + (uint64_t) f.e * per;
            const uint64_t a0 = off / kSector * kSector, a1 = (off + per + kSector - 1) / kSector * kSector;
            sc.win.push_back({0, a0, a1 - a0, off - a0, per, 0, f.dst, 0, 0});
            continue;
        }
        uint64_t at = 0;
        for (int r = 0; r < 3; ++r) {
            const size_t i = (size_t) (3 * f.layer + r);
            const uint64_t per = role_bytes_[i];
            if (per == 0 || role_ptr_[i] == nullptr) continue;
            const Map& m = maps_[(size_t) role_file_[i]];
            const uint64_t off = (uint64_t) (role_ptr_[i] - m.base) + (uint64_t) f.e * role_stride_[i];
            const uint64_t a0 = off / kSector * kSector, a1 = (off + per + kSector - 1) / kSector * kSector;
            sc.win.push_back({role_file_[i], a0, a1 - a0, off - a0, per, at, f.dst, 0, 0});
            at += per;
        }
    }
    sc.order.resize(sc.win.size());
    for (size_t w = 0; w < sc.win.size(); ++w) sc.order[w] = w;
    std::sort(sc.order.begin(), sc.order.end(), [&](size_t a, size_t b) {
        return sc.win[a].file != sc.win[b].file ? sc.win[a].file < sc.win[b].file : sc.win[a].a0 < sc.win[b].a0;
    });
    sc.req.clear();
    uint64_t total = 0;
    int last_file = -1;
    for (size_t w : sc.order) {
        Window& x = sc.win[w];
        if (!sc.req.empty() && x.file == last_file) {
            Req& q = sc.req.back();
            const uint64_t end = q.a0 + q.size, xend = x.a0 + x.size;
            if (x.a0 <= end + kGap && std::max(end, xend) - q.a0 <= kMerge) {
                if (xend > end) {
                    total += xend - end;
                    q.size = xend - q.a0;
                }
                x.req = sc.req.size() - 1;
                x.in_req = x.a0 - q.a0;
                continue;
            }
        }
        sc.req.push_back({(HANDLE) direct_[(size_t) x.file], x.a0, x.size, total});
        total += x.size;
        last_file = x.file;
        x.req = sc.req.size() - 1;
        x.in_req = 0;
    }
    if (total > sc.cap) {
        if (sc.buf != nullptr) VirtualFree(sc.buf, 0, MEM_RELEASE);
        sc.cap = (size_t) ((total + (1u << 20) - 1) >> 20 << 20);
        sc.buf = (uint8_t*) VirtualAlloc(nullptr, sc.cap, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        if (sc.buf == nullptr) { sc.cap = 0; return false; }
    }
    while (sc.ev.size() < sc.req.size()) {
        HANDLE e = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        if (e == nullptr) return false;
        sc.ev.push_back(e);
    }
    sc.ov.assign(sc.req.size(), OVERLAPPED{});
    size_t issued = 0;
    bool ok = true;
    for (size_t q = 0; q < sc.req.size(); ++q) {
        const Req& r = sc.req[q];
        OVERLAPPED& o = sc.ov[q];
        o.Offset = (DWORD) r.a0;
        o.OffsetHigh = (DWORD) (r.a0 >> 32);
        o.hEvent = sc.ev[q];
        if (!ReadFile(r.h, sc.buf + r.pos, (DWORD) r.size, nullptr, &o) && GetLastError() != ERROR_IO_PENDING) {
            ok = false;
            break;
        }
        ++issued;
    }
    std::vector<DWORD>& got = sc.got;
    got.assign(sc.req.size(), 0);
    for (size_t q = 0; q < issued; ++q)
        if (!GetOverlappedResult(sc.req[q].h, &sc.ov[q], &got[q], TRUE)) ok = false;
    if (!ok || issued < sc.req.size()) return false;
    for (const Window& x : sc.win) {
        if ((uint64_t) got[x.req] < x.in_req + x.skip + x.n) return false;
        std::memcpy(x.dst + x.at, sc.buf + sc.req[x.req].pos + x.in_req + x.skip, (size_t) x.n);
    }
    if (!role_ptr_.empty()) {
        for (size_t k = 0; k < n; ++k) {
            const Fill& f = fills[k];
            const auto& fm = lay.fmt[(size_t) f.layer];
            if (fm.tail_off != 0) {
                const size_t idx = (size_t) f.layer * (size_t) n_expert_ + (size_t) f.e;
                std::array<float, 4> tail = {1.0f, 1.0f, 1.0f, 0.0f};
                if (idx < lay.gguf_nvfp4_tails.size()) tail = lay.gguf_nvfp4_tails[idx];
                std::memcpy(f.dst + fm.tail_off, tail.data(), sizeof(tail));
            }
        }
    }
    return true;
#elif defined(__linux__)
    constexpr uint64_t kMerge = 32ull << 20;
    const uint64_t kSector = direct_sector_ >= 4096 ? direct_sector_ : 4096ull;
    constexpr long kDepth = 256;
    const auto& lay = strata::kernels::cpu::expert_layout();
    struct Window { int file; uint64_t a0, size, skip, n, at; uint8_t* dst; size_t req; uint64_t in_req; };
    struct Req { int fd; uint64_t a0, size, pos; };
    struct Scratch {
        uint8_t* buf = nullptr;
        size_t cap = 0;
        aio_context_t ctx = 0;
        std::vector<Window> win;
        std::vector<size_t> order;
        std::vector<Req> req;
        std::vector<int64_t> got;
        std::vector<iocb> cb;
        std::vector<iocb*> cbp;
        std::vector<io_event> ev;
        ~Scratch() {
            std::free(buf);
            if (ctx != 0) (void) syscall(SYS_io_destroy, ctx);
        }
    };
    thread_local Scratch sc;
    if (sc.ctx == 0 && syscall(SYS_io_setup, kDepth, &sc.ctx) != 0) {
        sc.ctx = 0;
        return false;
    }
    sc.win.clear();
    for (size_t k = 0; k < n; ++k) {
        const Fill& f = fills[k];
        if (f.dst == nullptr || f.layer < 0 || f.e < 0 || f.layer >= n_layers_ || f.e >= n_expert_) return false;
        if (role_ptr_.empty()) {
            const uint64_t per = lay.blob_bytes(f.layer, f.e);
            const uint64_t off = lay.mixed() ? lay.blob_offset(f.layer, f.e)
                                             : layer_offsets_[(size_t) f.layer] + (uint64_t) f.e * per;
            const uint64_t a0 = off / kSector * kSector, a1 = (off + per + kSector - 1) / kSector * kSector;
            sc.win.push_back({0, a0, a1 - a0, off - a0, per, 0, f.dst, 0, 0});
            continue;
        }
        uint64_t at = 0;
        for (int r = 0; r < 3; ++r) {
            const size_t i = (size_t) (3 * f.layer + r);
            const uint64_t per = role_bytes_[i];
            if (per == 0 || role_ptr_[i] == nullptr) continue;
            const Map& m = maps_[(size_t) role_file_[i]];
            const uint64_t off = (uint64_t) (role_ptr_[i] - m.base) + (uint64_t) f.e * role_stride_[i];
            const uint64_t a0 = off / kSector * kSector, a1 = (off + per + kSector - 1) / kSector * kSector;
            sc.win.push_back({role_file_[i], a0, a1 - a0, off - a0, per, at, f.dst, 0, 0});
            at += per;
        }
    }
    sc.order.resize(sc.win.size());
    for (size_t w = 0; w < sc.win.size(); ++w) sc.order[w] = w;
    std::sort(sc.order.begin(), sc.order.end(), [&](size_t a, size_t b) {
        return sc.win[a].file != sc.win[b].file ? sc.win[a].file < sc.win[b].file : sc.win[a].a0 < sc.win[b].a0;
    });
    sc.req.clear();
    uint64_t total = 0;
    int last_file = -1;
    for (size_t w : sc.order) {
        Window& x = sc.win[w];
        if (!sc.req.empty() && x.file == last_file) {
            Req& q = sc.req.back();
            const uint64_t end = q.a0 + q.size, xend = x.a0 + x.size;
            if (x.a0 <= end && std::max(end, xend) - q.a0 <= kMerge) {
                if (xend > end) {
                    total += xend - end;
                    q.size = xend - q.a0;
                }
                x.req = sc.req.size() - 1;
                x.in_req = x.a0 - q.a0;
                continue;
            }
        }
        sc.req.push_back({(int) (intptr_t) direct_[(size_t) x.file], x.a0, x.size, total});
        total += x.size;
        last_file = x.file;
        x.req = sc.req.size() - 1;
        x.in_req = 0;
    }
    if (total > sc.cap) {
        std::free(sc.buf);
        sc.cap = (size_t) ((total + (1u << 20) - 1) >> 20 << 20);
        void* p = nullptr;
        sc.buf = posix_memalign(&p, (size_t) kSector, sc.cap) == 0 ? (uint8_t*) p : nullptr;
        if (sc.buf == nullptr) { sc.cap = 0; return false; }
    }
    sc.got.assign(sc.req.size(), -1);
    sc.cb.resize(std::min<size_t>(sc.req.size(), (size_t) kDepth));
    sc.cbp.resize(sc.cb.size());
    sc.ev.resize(sc.cb.size());
    bool ok = true;
    for (size_t w0 = 0; ok && w0 < sc.req.size(); w0 += (size_t) kDepth) {
        const size_t wn = std::min<size_t>((size_t) kDepth, sc.req.size() - w0);
        for (size_t j = 0; j < wn; ++j) {
            const Req& r = sc.req[w0 + j];
            iocb& c = sc.cb[j];
            std::memset(&c, 0, sizeof c);
            c.aio_lio_opcode = IOCB_CMD_PREAD;
            c.aio_fildes = (uint32_t) r.fd;
            c.aio_buf = (uint64_t) (uintptr_t) (sc.buf + r.pos);
            c.aio_nbytes = r.size;
            c.aio_offset = (int64_t) r.a0;
            c.aio_data = (uint64_t) (w0 + j);
            sc.cbp[j] = &c;
        }
        size_t queued = 0;
        while (queued < wn) {
            const long r = syscall(SYS_io_submit, sc.ctx, (long) (wn - queued), sc.cbp.data() + queued);
            if (r > 0) { queued += (size_t) r; continue; }
            if (r < 0 && errno == EINTR) continue;
            ok = false;
            break;
        }
        for (size_t done = 0; done < queued;) {
            const long r = syscall(SYS_io_getevents, sc.ctx, 1L, (long) (queued - done), sc.ev.data(), nullptr);
            if (r < 0) {
                if (errno == EINTR) continue;
                (void) syscall(SYS_io_destroy, sc.ctx);
                sc.ctx = 0;
                return false;
            }
            for (long i = 0; i < r; ++i) {
                const size_t idx = (size_t) sc.ev[(size_t) i].data;
                if (idx < sc.got.size()) sc.got[idx] = sc.ev[(size_t) i].res;
                if (sc.ev[(size_t) i].res < 0) ok = false;
            }
            done += (size_t) r;
        }
    }
    if (!ok) return false;
    for (const Window& x : sc.win) {
        if (sc.got[x.req] < 0 || (uint64_t) sc.got[x.req] < x.in_req + x.skip + x.n) return false;
        std::memcpy(x.dst + x.at, sc.buf + sc.req[x.req].pos + x.in_req + x.skip, (size_t) x.n);
    }
    if (!role_ptr_.empty()) {
        for (size_t k = 0; k < n; ++k) {
            const Fill& f = fills[k];
            const auto& fm = lay.fmt[(size_t) f.layer];
            if (fm.tail_off != 0) {
                const size_t idx = (size_t) f.layer * (size_t) n_expert_ + (size_t) f.e;
                std::array<float, 4> tail = {1.0f, 1.0f, 1.0f, 0.0f};
                if (idx < lay.gguf_nvfp4_tails.size()) tail = lay.gguf_nvfp4_tails[idx];
                std::memcpy(f.dst + fm.tail_off, tail.data(), sizeof(tail));
            }
        }
    }
    return true;
#else
    return false;
#endif
}

// Windows direct-read diagnostic (upstream #6166, opt-in XESTRATA_BLOB_VERIFY=1): re-reads each read_direct blob
// twice through an independent synchronous buffered handle and arbitrates confirmed mismatches against an mmap view.
void FileExpertSource::open_verify_handles() {
#if defined(_WIN32)
    const char* v = strata::env_get("BLOB_VERIFY");
    if (v == nullptr || v[0] == '\0' || v[0] == '0') return;
    verify_on_.store(true, std::memory_order_relaxed);
    const char* d = strata::env_get("BLOB_VERIFY_DELAY_SEC");
    if (d != nullptr && *d != '\0') verify_delay_ms_ = (int64_t) std::strtoll(d, nullptr, 10) * 1000;
    verify_t0_ = std::chrono::steady_clock::now();
    std::fprintf(stderr,
                 "xestrata nan879-verify: ON (XESTRATA_BLOB_VERIFY=1): %zu shard file(s), per-thread synchronous handles; every read_direct blob is re-read and compared%s\n",
                 paths_.size(),
                 verify_delay_ms_ > 0 ? "; verification holds off for the startup fill (XESTRATA_BLOB_VERIFY_DELAY_SEC)" : "");
#endif
}

void FileExpertSource::verify_blob(int64_t layer, int64_t expert, const uint8_t* dst) const {
    if (!verify_on_.load(std::memory_order_relaxed)) return;
    if (role_ptr_.empty() || expert < 0 || expert >= n_expert_ || layer < 0 || layer >= n_layers_) return;
    if (verify_delay_ms_ > 0 &&
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - verify_t0_).count() <
            verify_delay_ms_)
        return;
#if defined(_WIN32)
    thread_local std::vector<uint8_t> tmp, tmp2;
    const uint64_t blob = strata::kernels::cpu::expert_layout().blob_bytes(layer, expert);
    verify_blob_n_.fetch_add(1, std::memory_order_relaxed);
    uint64_t at = 0;
    for (int r = 0; r < 3; ++r) {
        const size_t i = (size_t) (3 * layer + r);
        const uint64_t per = role_bytes_[i];
        if (per == 0 || role_ptr_[i] == nullptr) continue;
        const size_t fi = (size_t) role_file_[i];
        if (fi >= paths_.size()) return;
        const uint64_t off = (uint64_t) (role_ptr_[i] - maps_[fi].base) + (uint64_t) expert * role_stride_[i];
        if (tmp.size() < (size_t) per) { tmp.resize((size_t) per); tmp2.resize((size_t) per); }
        std::memset(tmp.data(), 0, (size_t) per);
        std::memset(tmp2.data(), 0, (size_t) per);
        thread_local std::vector<HANDLE> tls;
        if (tls.size() < paths_.size()) tls.resize(paths_.size(), nullptr);
        HANDLE h = tls[fi];
        if (h == nullptr) {
            const int wwide = MultiByteToWideChar(CP_UTF8, 0, paths_[fi].c_str(), -1, nullptr, 0);
            std::vector<wchar_t> wpath((size_t) (wwide > 0 ? wwide : 1));
            if (wwide > 0) MultiByteToWideChar(CP_UTF8, 0, paths_[fi].c_str(), -1, wpath.data(), wwide);
            h = CreateFileW(wpath.data(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
            if (h == INVALID_HANDLE_VALUE) h = nullptr;
            tls[fi] = h;
        }
        if (h == nullptr) return;
        const auto read_fail = [layer, expert, r, off, per](const char* what, DWORD err, DWORD got, DWORD want) {
            std::fprintf(stderr,
                         "xestrata nan879-verify: BUFFERED READ FAILED (%s, error %lu, got %lu of %lu) layer %lld expert %lld role %d off %llu per %llu\n",
                         what, (unsigned long) err, (unsigned long) got, (unsigned long) want,
                         (long long) layer, (long long) expert, r, (unsigned long long) off,
                         (unsigned long long) per);
        };
        auto read_span = [h, off, per, &read_fail](std::vector<uint8_t>& buf) {
            LARGE_INTEGER pos;
            pos.QuadPart = (LONGLONG) off;
            if (SetFilePointerEx(h, pos, nullptr, FILE_BEGIN) == 0) {
                read_fail("seek", GetLastError(), 0, 0);
                return false;
            }
            uint64_t done = 0;
            while (done < per) {
                const DWORD chunk = (DWORD) std::min<uint64_t>(per - done, 4ull << 20);
                DWORD got = 0;
                if (!ReadFile(h, buf.data() + done, chunk, &got, nullptr)) {
                    read_fail("read", GetLastError(), got, chunk);
                    return false;
                }
                if (got != chunk) {
                    read_fail("short", 0, got, chunk);
                    return false;
                }
                done += got;
            }
            return true;
        };
        const bool ok1 = read_span(tmp);
        const bool ok2 = ok1 ? read_span(tmp2) : false;
        if (!ok1 || !ok2) {
            verify_bad_n_.fetch_add(1, std::memory_order_relaxed);
            std::fprintf(stderr,
                         "xestrata nan879-verify: BUFFERED READ FAILED layer %lld expert %lld role %d off %llu per %llu\n",
                         (long long) layer, (long long) expert, r, (unsigned long long) off,
                         (unsigned long long) per);
            return;
        }
        if (std::memcmp(tmp.data(), tmp2.data(), (size_t) per) != 0) {
            verify_channel_n_.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        const uint8_t* a = dst + at;
        for (uint64_t k = 0; k < per; ++k) {
            if (a[k] != tmp[k]) {
                verify_bad_n_.fetch_add(1, std::memory_order_relaxed);
                const uint64_t logged = verify_bad_logged_.fetch_add(1, std::memory_order_relaxed);
                if (logged < 200) {
                    const uint64_t lo = k >= 16 ? k - 16 : 0;
                    const uint64_t hi = std::min<uint64_t>(per, k + 16);
                    char hx[3][200] = {"", "", ""};
                    for (uint64_t j = lo, w = 0; j < hi && w + 3 < sizeof hx[0]; ++j, w += 3) {
                        std::snprintf(hx[0] + w, 4, "%02x ", a[j]);
                        std::snprintf(hx[1] + w, 4, "%02x ", tmp[j]);
                        std::snprintf(hx[2] + w, 4, "%02x ", tmp2[j]);
                    }
                    std::fprintf(stderr,
                                 "xestrata nan879-verify: MISMATCH layer %lld expert %lld role %d shard %s off %llu first-diff +%llu: direct 0x%02x buffered 0x%02x\n"
                                 "  direct   [%llu..%llu): %s\n  buffered [%llu..%llu): %s\n  buffered2[%llu..%llu): %s (blob %llu, byte %llu of %llu, logged %llu)\n",
                                 (long long) layer, (long long) expert, r, paths_[fi].c_str(),
                                 (unsigned long long) off, (unsigned long long) k, a[k], tmp[k],
                                 (unsigned long long) lo, (unsigned long long) hi, hx[0],
                                 (unsigned long long) lo, (unsigned long long) hi, hx[1],
                                 (unsigned long long) lo, (unsigned long long) hi, hx[2],
                                 (unsigned long long) blob, (unsigned long long) (at + k),
                                 (unsigned long long) blob, (unsigned long long) logged);
                }
                if (verify_arb_n_.load(std::memory_order_relaxed) < 50) {
                    verify_arb_n_.fetch_add(1, std::memory_order_relaxed);
                    auto first_diff = [](const uint8_t* x, const uint8_t* y, uint64_t n) {
                        for (uint64_t i = 0; i < n; ++i)
                            if (x[i] != y[i]) return i;
                        return n;
                    };
                    const int wwide = MultiByteToWideChar(CP_UTF8, 0, paths_[fi].c_str(), -1, nullptr, 0);
                    std::vector<wchar_t> wpath((size_t) (wwide > 0 ? wwide : 1));
                    if (wwide > 0) MultiByteToWideChar(CP_UTF8, 0, paths_[fi].c_str(), -1, wpath.data(), wwide);
                    HANDLE mf = CreateFileW(wpath.data(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                            nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
                    if (mf == INVALID_HANDLE_VALUE) {
                        std::fprintf(stderr, "xestrata nan879-verify: ARBITRATION open failed (error %lu)\n",
                                     GetLastError());
                        return;
                    }
                    HANDLE sec = CreateFileMappingW(mf, nullptr, PAGE_READONLY, 0, 0, nullptr);
                    const uint64_t mb = off & ~(uint64_t) 0xFFFF;
                    uint8_t* vbase = sec != nullptr
                                         ? (uint8_t*) MapViewOfFile(sec, FILE_MAP_READ, (DWORD) ((mb >> 32) & 0xFFFFFFFFu),
                                                                    (DWORD) (mb & 0xFFFFFFFFu), (SIZE_T) (per + (off - mb)))
                                         : nullptr;
                    if (vbase != nullptr) {
                        const uint8_t* mv = vbase + (off - mb);
                        const uint64_t d_diff = first_diff(a, mv, per);
                        const uint64_t b_diff = first_diff(tmp.data(), mv, per);
                        const char* verdict = d_diff < per && b_diff == per
                                                  ? "DIRECT CORRUPT (mmap agrees with the buffered re-read, not with read_direct)"
                                                  : b_diff < per && d_diff == per
                                                        ? "CHANNEL ANOMALY (mmap agrees with read_direct; the buffered re-read returned foreign bytes)"
                                                        : "mmap differs from BOTH read_direct and the buffered re-read";
                        char hxm[100] = "";
                        const uint64_t xd = d_diff < per ? d_diff : 0;
                        for (uint64_t j = xd, w = 0; j < per && w + 3 < sizeof hxm; ++j, w += 3)
                            std::snprintf(hxm + w, 4, "%02x ", mv[j]);
                        std::fprintf(stderr,
                                     "xestrata nan879-verify: ARBITRATION layer %lld expert %lld role %d off %llu per %llu: "
                                     "direct-vs-mmap first diff +%llu, buffered-vs-mmap first diff +%llu -> %s\n"
                                     "  mmap[%llu..%llu): %s\n",
                                     (long long) layer, (long long) expert, r, (unsigned long long) off,
                                     (unsigned long long) per, (unsigned long long) d_diff,
                                     (unsigned long long) b_diff, verdict,
                                     (unsigned long long) xd, (unsigned long long) std::min<uint64_t>(per, xd + 32), hxm);
                        UnmapViewOfFile((void*) vbase);
                    } else {
                        std::fprintf(stderr, "xestrata nan879-verify: ARBITRATION map failed (error %lu)\n",
                                     GetLastError());
                    }
                    if (sec != nullptr) CloseHandle(sec);
                    CloseHandle(mf);
                }
                return;
            }
        }
        at += per;
    }
#else
    (void) dst;
#endif
}

void FileExpertSource::warm(int64_t layer, const int64_t* experts, int64_t n) {
    if ((role_ptr_.empty() && !io_pf_) || n <= 0 || layer < 0 || layer >= n_layers_) return;
    uint32_t stamp;
    {
        std::lock_guard<std::mutex> lk(stage_mu_);
        stamp = (uint32_t) epoch_ + 1;
    }
    for (int64_t j = 0; j < n; ++j) {
        const int64_t e = experts[j];
        if (e < 0 || e >= n_expert_) continue;
        const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) e;
        if (complement_ready_ && index < complement_offsets_.size() && complement_offsets_[index] != kNoComplement)
            continue;                                                    // in the RAM copy
        if (warm_stamp_) warm_stamp_[index].store(stamp, std::memory_order_relaxed);
        warm_count_.fetch_add(1, std::memory_order_relaxed);
        if (io_pf_ && direct_.empty() && gate_open()) {   // read it ahead on the I/O threads (instead of an madvise hint)
            if (io_ahead_) io_enqueue(layer, e, true);
            continue;
        }
        if (role_ptr_.empty()) continue;
        for (int r = 0; r < 3; ++r) {
            const size_t i = (size_t) (3 * layer + r);
            if (role_ptr_[i] != nullptr && role_bytes_[i] > 0)
                strata::platform::advise_willneed(role_ptr_[i] + (size_t) ((uint64_t) e * role_stride_[i]), role_bytes_[i]);
        }
    }
}

RouterLookahead::~RouterLookahead() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        quit_ = true;
    }
    cv_.notify_all();
    if (thread_.joinable()) thread_.join();
}

void RouterLookahead::set_foresight(ForesightSwap* fs) {
    for (;;) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (fs != nullptr || !busy_) { fs_ = fs; return; }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

bool RouterLookahead::start(std::vector<std::vector<uint16_t>> routers, int64_t n_embd, int64_t n_expert, int k,
                            ExpertSource* src, std::string& err, bool allow_cold_source) {
    if (src == nullptr || (!allow_cold_source && !src->warms())) { err = "RouterLookahead: the expert source does not warm"; return false; }
    if (n_embd % 8 != 0) { err = "RouterLookahead: n_embd is not a multiple of 8"; return false; }
    for (const auto& r : routers)
        if (r.size() != (size_t) (n_embd * n_expert)) { err = "RouterLookahead: a router of another shape"; return false; }
    routers_ = std::move(routers);
    n_embd_ = n_embd;
    n_expert_ = n_expert;
    k_ = k < 1 ? 1 : k > (int) n_expert ? (int) n_expert : k;
    src_ = src;
    x_.assign((size_t) (8 * n_embd), 0.f);
    thread_ = std::thread([this] {
        strata::platform::name_this_thread("xs-lookahead");
        strata::aux_cpus::pin_io_thread();
        run();
    });
    return true;
}

void RouterLookahead::submit(int64_t layer, const float* x, int64_t n_tok, const int32_t* host_res) {
    if (layer + 1 >= (int64_t) routers_.size() || n_tok <= 0 || x == nullptr) return;
    {
        std::lock_guard<std::mutex> lk(mu_);
        // Zero-drop latest-submission overwrite: even when busy_ is true, overwrite the pending staging slot
        // (worker runs from work_x_ / work_res_) so the freshest L+1/L+2 prediction is never dropped.
        if (pending_) skipped_.fetch_add(1, std::memory_order_relaxed);
        n_tok_ = std::min<int64_t>(n_tok, 8);
        std::memcpy(x_.data(), x, (size_t) (n_tok_ * n_embd_) * sizeof(float));
        layer_ = layer + 1;
        has_res_ = host_res != nullptr;
        if (has_res_) {
            const int64_t l1 = std::min<int64_t>(layer_ + depth_, (int64_t) routers_.size());
            res_.assign(host_res + (size_t) (layer_ * n_expert_), host_res + (size_t) (l1 * n_expert_));
        }
        sub_gen_ = gen_.load(std::memory_order_relaxed);
        pending_ = true;
    }
    cv_.notify_one();
}

void RouterLookahead::run() {
    std::vector<float> logits((size_t) (8 * n_expert_));
    std::vector<int32_t> order((size_t) n_expert_);
    std::vector<int64_t> want;
    std::vector<float> wconf;
    for (;;) {
        int64_t layer = -1, nt = 0;
        const int32_t* host_res = nullptr;
        ForesightSwap* fs = nullptr;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return quit_ || pending_; });
            if (quit_) return;
            pending_ = false;
            busy_ = true;
            layer = layer_;
            nt = n_tok_;
            work_x_.assign(x_.data(), x_.data() + (size_t) (nt * n_embd_));
            if (has_res_) {
                work_res_ = res_;
                host_res = work_res_.data();
            }
            fs = fs_;
            (void) sub_gen_;
        }
        const auto t0 = std::chrono::steady_clock::now();
        const int64_t layer0 = layer;
        const int depth = src_ != nullptr && !src_->read_ahead_open() ? 1 : depth_;
        for (int dj = 0; dj < depth && layer0 + dj < (int64_t) routers_.size(); ++dj) {
            layer = layer0 + dj;
            want.clear();
            wconf.clear();
            const bool scored = src_->wants_scores();
            if (strata::kernels::cpu::cpu_avx2_ok()) {
                strata::kernels::cpu::bf16_rows_dot_multi(routers_[(size_t) layer].data(), (int) n_expert_, (int) n_embd_,
                                                          work_x_.data(), (int) nt, logits.data());
            } else {
                const uint16_t* rw = routers_[(size_t) layer].data();
                for (int64_t r = 0; r < n_expert_; ++r) {
                    const uint16_t* wr = rw + (size_t) r * (size_t) n_embd_;
                    for (int64_t t = 0; t < nt; ++t) {
                        const float* xr = work_x_.data() + (size_t) t * (size_t) n_embd_;
                        float acc = 0.0f;
                        for (int64_t c = 0; c < n_embd_; ++c) {
                            const uint32_t bits = (uint32_t) wr[c] << 16;
                            float wf = 0.0f;
                            std::memcpy(&wf, &bits, sizeof wf);
                            acc += wf * xr[c];
                        }
                        logits[(size_t) t * (size_t) n_expert_ + (size_t) r] = acc;
                    }
                }
            }
            for (int64_t t = 0; t < nt; ++t) {
                const float* lt = logits.data() + (size_t) (t * n_expert_);
                for (int64_t e = 0; e < n_expert_; ++e) order[(size_t) e] = (int32_t) e;
                std::partial_sort(order.begin(), order.begin() + k_, order.end(),
                                  [&](int32_t a, int32_t b) { return lt[(size_t) a] > lt[(size_t) b]; });
                for (int j = 0; j < k_; ++j) {
                    const int64_t e = order[(size_t) j];
                    if (host_res != nullptr && host_res[(size_t) ((layer - layer0) * n_expert_ + e)] >= 0) continue;
                    const auto it = std::find(want.begin(), want.end(), e);
                    const float c = (float) (k_ - j) / (float) k_ * (dj == 0 ? 1.0f : std::pow(0.5f, (float) dj));
                    if (it == want.end()) { want.push_back(e); wconf.push_back(c); }
                    else if (scored && c > wconf[(size_t) (it - want.begin())]) wconf[(size_t) (it - want.begin())] = c;
                }
            }
            if (scored) src_->warm_scored(layer, want.data(), wconf.data(), (int64_t) want.size(), dj + 1);
            else src_->warm(layer, want.data(), (int64_t) want.size());
            if (fs != nullptr && dj == 0)
                for (const int64_t e : want) fs->predict(src_, layer, (int32_t) e);
            predicted_.fetch_add((int64_t) want.size(), std::memory_order_relaxed);
        }
        busy_us_.fetch_add((uint64_t) std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count(),
                           std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(mu_);
            busy_ = false;
        }
    }
}

void FileExpertSource::begin_layer(int64_t layer, const int32_t* ids, int64_t k) {
    (void) ids;
    (void) k;
    if (!staged() && !io_pf_) return;
    bool new_window = false;
    {
        std::lock_guard<std::mutex> lk(stage_mu_);
        if (layer != last_layer_) {
            ++epoch_;
            new_window = layer < last_layer_;
            last_layer_ = layer;
            io_epoch_.store(epoch_, std::memory_order_relaxed);
        }
    }
    if (new_window && io_sched_) io_window_tick();
    if (new_window && gate_on_ && tl_decode) { gate_capacity(); gate_tick(); }
}

bool FileExpertSource::transient(int64_t layer, int64_t expert) const {
    if (!staged() || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return false;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    if (complement_ready_ && resident_blob(index) != nullptr)
        return false;
    return override_.empty() || override_[index] == nullptr;
}

double FileExpertSource::cached_share(int64_t samples) const {
#if defined(__linux__)
    if (role_ptr_.empty() || samples <= 0 || n_layers_ <= 0 || n_expert_ <= 0) return -1.0;
    // an even spread over the (layer, expert) grid, every page of each of the expert's three slices through mincore
    const int64_t total = (int64_t) n_layers_ * (int64_t) n_expert_;
    const int64_t n = std::min<int64_t>(samples, total);
    uint64_t pages = 0, resident = 0;
    std::vector<unsigned char> vec;
    for (int64_t s = 0; s < n; ++s) {
        const int64_t idx = std::min<int64_t>(total - 1, (s * total) / n + (s * 7919) % std::max<int64_t>(1, total / n));
        const int64_t layer = idx / n_expert_, expert = idx % n_expert_;
        if (!transient(layer, expert)) continue;
        for (int r = 0; r < 3; ++r) {
            const size_t i = (size_t) (3 * layer + r);
            if (role_ptr_[i] == nullptr || role_bytes_[i] == 0) continue;
            const uint8_t* p = role_ptr_[i] + (size_t) ((uint64_t) expert * role_stride_[i]);
            const uintptr_t pg = 4096, a = (uintptr_t) p & ~(pg - 1);
            const size_t len = (size_t) ((uintptr_t) p + role_bytes_[i] - a), np = (len + pg - 1) / pg;
            vec.assign(np, 0);
            if (mincore((void*) a, len, vec.data()) != 0) return -1.0;
            pages += np;
            for (unsigned char v : vec) resident += v & 1;
        }
    }
    return pages ? (double) resident / (double) pages : -1.0;
#else
    (void) samples;
    return -1.0;   // no cheap residency query for a file mapping here: the caller keeps its SSD assumption
#endif
}

bool FileExpertSource::copy_blob(int64_t layer, int64_t expert, uint8_t* dst) {
    if (base_ == nullptr || dst == nullptr || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_)
        return false;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    const uint64_t bytes = strata::kernels::cpu::expert_layout().blob_bytes(layer, expert);
    if (complement_ready_) {
        const uint8_t* held =
            resident_blob(index);
        if (held == nullptr && !override_.empty()) held = override_[index];
        if (held != nullptr) {
            std::memcpy(dst, held, (size_t) bytes);
            return true;
        }
    }
    const auto t0 = std::chrono::steady_clock::now();
    if (!copy_from_files(layer, expert, dst)) return false;
    file_us_.fetch_add((uint64_t) std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count(),
                       std::memory_order_relaxed);
    file_read_bytes_.fetch_add(bytes, std::memory_order_relaxed);
    return true;
}

uint64_t FileExpertSource::drop_cached_pages(const std::function<bool(int64_t, int64_t)>& keep) {
    if (!direct_.empty()) return 0;   // unbuffered reads: no page cache to give back
    uint64_t released = 0;
#if defined(__linux__)
    const uint64_t page = (uint64_t) sysconf(_SC_PAGESIZE);
    // the whole pages of [p, p + n): a page that also holds a neighbouring blob stays (that neighbour may be kept)
    auto drop = [&](const uint8_t* p, uint64_t n, int fd, uint64_t off) {
        if (p == nullptr) return;
        const size_t got = strata::core::release_mapped_pages(p, (size_t) n);
        if (got == 0) return;
        const uint64_t a = ((uint64_t) (uintptr_t) p + page - 1) & ~(page - 1);
        if (fd >= 0) (void) posix_fadvise(fd, (off_t) (off + (a - (uint64_t) (uintptr_t) p)), (off_t) got, POSIX_FADV_DONTNEED);
        released += got;
    };
#else
    auto drop = [&](const uint8_t* p, uint64_t n, int, uint64_t) {
        if (p == nullptr) return;
        released += strata::core::release_mapped_pages(p, (size_t) n);
    };
#endif
    const auto& layout = strata::kernels::cpu::expert_layout();
    for (int64_t l = 0; l < n_layers_; ++l)
        for (int64_t e = 0; e < n_expert_; ++e) {
            if (keep && keep(l, e)) continue;
            if (!role_ptr_.empty()) {   // the GGUF in place: the three role slices
                for (int r = 0; r < 3; ++r) {
                    const size_t i = (size_t) (3 * l + r);
                    if (i >= role_ptr_.size() || role_ptr_[i] == nullptr) continue;
                    const uint64_t per = role_bytes_[i];
                    const uint8_t* p = role_ptr_[i] + (size_t) ((uint64_t) e * role_stride_[i]);
                    const size_t f = (size_t) role_file_[i];
                    if (f >= maps_.size() || maps_[f].base == nullptr) continue;
#if defined(__linux__)
                    drop(p, per, maps_[f].fd, (uint64_t) (p - maps_[f].base));
#else
                    drop(p, per, -1, 0);
#endif
                }
            } else if (const uint8_t* b = mapped_blob(l, e)) {   // experts.bin
                const uint64_t n = layout.mixed() ? layout.blob_bytes(l, e) : layer_blob_bytes_[(size_t) l];
#if defined(__linux__)
                drop(b, n, fd_, (uint64_t) (b - base_));
#else
                drop(b, n, -1, 0);
#endif
            }
        }
    return released;
}

const uint8_t* FileExpertSource::mapped_blob(int64_t layer, int64_t expert) const {
    if (!role_ptr_.empty()) return nullptr;   // the GGUF in place: no contiguous blob in any file
    if (base_ == nullptr || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return nullptr;
    const auto& layout = strata::kernels::cpu::expert_layout();
    if (layout.mixed()) {
        const uint64_t offset = layout.blob_offset(layer, expert), bytes = layout.blob_bytes(layer, expert);
        if (offset > mapped_bytes_ || bytes > mapped_bytes_ - offset) return nullptr;
        return base_ + (size_t) offset;
    }
    const size_t i = (size_t) layer;
    if (i >= layer_offsets_.size() || i >= layer_blob_bytes_.size()) return nullptr;
    const uint64_t blob_bytes = layer_blob_bytes_[i];
    if (blob_bytes == 0 || (uint64_t) expert > std::numeric_limits<uint64_t>::max() / blob_bytes) return nullptr;
    const uint64_t expert_offset = (uint64_t) expert * blob_bytes;
    const uint64_t layer_offset = layer_offsets_[i];
    if (layer_offset > mapped_bytes_ || expert_offset > mapped_bytes_ - layer_offset) return nullptr;
    const uint64_t offset = layer_offset + expert_offset;
    if (blob_bytes > mapped_bytes_ - offset) return nullptr;
    return base_ + (size_t) offset;
}

bool FileExpertSource::pin_cache_complement(
    const ExpertCache& cache, std::string& err, Pin pin,
    const std::vector<std::pair<int32_t, int32_t>>& additional_gpu_pairs, int64_t lend_from_slot,
    uint64_t headroom_bytes, uint64_t budget_bytes, const std::vector<std::pair<int32_t, int32_t>>* rank) {
    err.clear();
    if (!cache.valid()) { err = "FileExpertSource: the GPU expert cache is not open"; return false; }
    if (cache.fills() != cache.resident()) {
        err = "FileExpertSource: the GPU expert cache is not fully filled";
        return false;
    }
    // The GPU cache's experts and their slots
    std::vector<std::pair<int32_t, int32_t>> primary_gpu_pairs;
    std::vector<int32_t> pair_slot;
    primary_gpu_pairs.reserve((size_t) cache.resident());
    pair_slot.reserve((size_t) cache.resident());
    for (int64_t layer = 0; layer < n_layers_; ++layer) {
        for (int64_t expert = 0; expert < n_expert_; ++expert) {
            const int32_t slot = cache.slot_of(layer, expert);
            if (slot == kNotResident) continue;
            primary_gpu_pairs.emplace_back((int32_t) layer, (int32_t) expert);
            pair_slot.push_back(slot);
        }
    }
    return pin_complement(cache.slots(), primary_gpu_pairs, pair_slot, err, pin, additional_gpu_pairs, lend_from_slot,
                          headroom_bytes, budget_bytes, rank);
}

bool FileExpertSource::pin_complement(
    int64_t n_slots, const std::vector<std::pair<int32_t, int32_t>>& primary_gpu_pairs,
    const std::vector<int32_t>& pair_slot, std::string& err, Pin pin,
    const std::vector<std::pair<int32_t, int32_t>>& additional_gpu_pairs, int64_t lend_from_slot,
    uint64_t headroom_bytes, uint64_t budget_bytes, const std::vector<std::pair<int32_t, int32_t>>* rank) {
    err.clear();
    const auto pin_t0 = std::chrono::steady_clock::now();
    if (base_ == nullptr) { err = "FileExpertSource: open the mapped experts before pinning a complement"; return false; }
    if (complement_ready_) { err = "FileExpertSource: the cache complement is already pinned"; return false; }
    if (primary_gpu_pairs.size() != pair_slot.size()) {
        err = "FileExpertSource: a slot for each GPU expert";
        return false;
    }
    if ((n_slots > 0 || !primary_gpu_pairs.empty() || !additional_gpu_pairs.empty()) && !strata::gpu::device_sync()) {
        err = std::string("FileExpertSource: GPU expert cache is not ready: ") + strata::gpu::last_error();
        return false;
    }

    // Integrated GPUs share physical DRAM with the host: creating a separate resident/pinned expert RAM tier beside
    // GPU buffers double-counts the same physical pool and can hang the GPU.  Suppress automatically from hardware
    // capability (`integrated_gpu`), never by vendor or product name.
    bool is_igpu = false;
    try {
        is_igpu = device_info(current_device()).integrated;
    } catch (const std::exception&) {
        is_igpu = false;
    }
    if (is_igpu) {
        std::fprintf(stderr, "FileExpertSource: integrated GPU detected (unified host memory); suppressing expert RAM "
                             "tier to avoid double-counting physical DRAM with GPU buffers\n");
        err = "expert RAM tier is disabled on integrated GPUs (unified host memory)";
        return false;
    }

    const auto& layout = strata::kernels::cpu::expert_layout();
    std::vector<uint64_t> blob_sizes((size_t) blobs_);
    for (int64_t l = 0; l < n_layers_; ++l)
        for (int64_t e = 0; e < n_expert_; ++e)
            blob_sizes[(size_t) l * (size_t) n_expert_ + (size_t) e] = layout.blob_bytes(l, e);

    // the bytes each slot's expert takes here (for the lend region below)
    std::vector<uint64_t> slot_bytes((size_t) std::max<int64_t>(n_slots, 0), 0);
    std::vector<uint64_t> offsets;
    uint64_t bytes = 0;
    if (!detail::make_cache_complement_plan(n_layers_, n_expert_, blob_sizes, primary_gpu_pairs,
                                            additional_gpu_pairs, offsets, bytes, err)) return false;
    for (size_t i = 0; i < pair_slot.size(); ++i)
        if (pair_slot[i] >= 0 && pair_slot[i] < n_slots)
            slot_bytes[(size_t) pair_slot[i]] = layout.blob_bytes(primary_gpu_pairs[i].first, primary_gpu_pairs[i].second);
    const bool what_fits = budget_bytes == kResidentWhatFits;   // #467: the soft mode's second try
    const int64_t lend_asked = lend_from_slot;   // #11: the lent slots whose experts stay on the files are read again
    int64_t budget_lent = 0, budget_lendable = 0;   // the lend region's slots kept by a budget (below), and its size
    uint64_t budget_physical = 0;   // #403: the RAM reading a budget was sized from (0: no budget)
    if (budget_bytes > 0) {
        // CS-T: a RAM budget.  The complement's experts in `rank` order (the expert profile, hottest first) while
        // they fit, the rest left on the mapped files; clamped to what the RAM has room for.
        uint64_t physical = 0;
        if (!available_memory_bytes(physical)) {
            err = "FileExpertSource: cannot determine available RAM for --resident-budget-gib";
            return false;
        }
        budget_physical = physical;
        const uint64_t room = physical > headroom_bytes ? physical - headroom_bytes : 0;
        if (budget_bytes > room) {
            // #403: 256 MiB under the room, so the engine's own allocations after this reading still leave the
            // headroom (a budget clamped to exactly the room failed the safety check below on a reading a few MB
            // lower).  An unclamped budget is unchanged.
            const uint64_t margin = 256ull << 20;
            const uint64_t clamped = room > margin ? room - margin : 0;
            if (what_fits)
                std::fprintf(stderr, "FileExpertSource: RAM room for the complement: %.2f GiB (%.2f GiB available "
                                     "minus %.0f GiB headroom and a 0.25 GiB margin)\n",
                             (double) clamped / 1073741824.0, (double) physical / 1073741824.0,
                             (double) headroom_bytes / 1073741824.0);
            else
                std::fprintf(stderr, "FileExpertSource: --resident-budget-gib %.2f is more than the RAM has room for "
                                     "(%.2f GiB available minus %.0f GiB headroom and a 0.25 GiB margin): %.2f GiB\n",
                             (double) budget_bytes / 1073741824.0, (double) physical / 1073741824.0,
                             (double) headroom_bytes / 1073741824.0, (double) clamped / 1073741824.0);
            budget_bytes = clamped;
        }
        std::vector<uint64_t> ranked(offsets.size(), kNoComplement);
        uint64_t at = 0;
        int64_t held = 0;
        int64_t wanted = 0;   // the ranked experts no GPU holds
        if (rank != nullptr)
            for (const auto& pr : *rank) {
                if (pr.first < 0 || pr.second < 0 || pr.first >= n_layers_ || pr.second >= n_expert_) continue;
                const size_t i = (size_t) pr.first * (size_t) n_expert_ + (size_t) pr.second;
                if (offsets[i] == kNoComplement || ranked[i] != kNoComplement) continue;   // on a GPU, or twice
                ++wanted;
                const uint64_t b = layout.blob_bytes(pr.first, pr.second);
                if (b > budget_bytes - at) continue;
                ranked[i] = at;
                at += b;
                ++held;
            }
        // #467: none of them fits - the caller's plain mmap fallback, not an empty copy.  None to keep (the GPUs of a
        // layer split hold every ranked expert) is not that: the copy goes on empty, and keeps the stages' lend regions.
        if (what_fits && wanted > 0 && held == 0) {
            err = "FileExpertSource: the RAM has no room for any expert of the complement";
            return false;
        }
        std::fprintf(stderr, "FileExpertSource: RAM budget %.2f GiB: %lld of the %.2f GiB of experts the GPU cache does "
                             "not hold, by profile rank; the rest are read from the files\n",
                     (double) budget_bytes / 1073741824.0, (long long) held, (double) bytes / 1073741824.0);
        // The prompt path's lend region under a budget.  Until now a budget turned the loan off (`lend_from_slot = -1`
        // below), so every lent slot's expert was read from the pack during every prompt chunk and again when the slot
        // was refilled after the prompt - even with room left in the budget.  Measured on an RX 6900 XT 16 GB with
        // --resident-budget-gib 71 and UD-Q4_K_XL: the copy kept all 63.47 GiB of the experts outside the cache, 7.5
        // GiB of the budget stayed unused, and every agent turn read 0.5-2.6 GB of the 1,231 lent slots' experts (3.6
        // GiB) from the GGUF (a fresh 17K-token prompt 24 GB).  As the unbudgeted path does, take the lend region's
        // experts from the last slot down (the order the borrowing takes them) while they fit in what the budget has
        // left; the ones past it keep the file fallback, and `rank` keeps its precedence (the hottest experts first).
        if (lend_from_slot >= 0 && lend_from_slot < n_slots && additional_gpu_pairs.empty()) {
            budget_lendable = n_slots - lend_from_slot;
            std::vector<size_t> order;   // the pairs in the lend region, highest slot first
            for (size_t i = 0; i < primary_gpu_pairs.size(); ++i)
                if (pair_slot[i] >= lend_from_slot && pair_slot[i] < n_slots) order.push_back(i);
            std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return pair_slot[a] > pair_slot[b]; });
            const uint64_t at0 = at;
            for (size_t i : order) {
                const auto& pr = primary_gpu_pairs[i];
                const size_t idx = (size_t) pr.first * (size_t) n_expert_ + (size_t) pr.second;
                const uint64_t b = layout.blob_bytes(pr.first, pr.second);
                if (b > budget_bytes - at) break;   // a contiguous tail of the region: a short prompt lends only the last few
                if (ranked[idx] != kNoComplement) continue;
                ranked[idx] = at;
                at += b;
                ++budget_lent;
            }
            std::fprintf(stderr, "FileExpertSource: the prompt path's lend region: %lld of its %lld slots keep their experts "
                                 "in RAM too (%.2f GiB of the budget's remaining %.2f GiB)\n",
                         (long long) budget_lent, (long long) budget_lendable, (double) (at - at0) / 1073741824.0,
                         (double) (budget_bytes - at0) / 1073741824.0);
        }
        offsets.swap(ranked);
        bytes = at;
        lend_from_slot = -1;
    }

    const bool lend = lend_from_slot >= 0 && lend_from_slot < n_slots && additional_gpu_pairs.empty();
    uint64_t budget = std::numeric_limits<uint64_t>::max();
    uint64_t physical = budget_physical;
    if (bytes > 0 || lend) {
        // #403: with a budget, the reading it was sized from - a second reading a few MB lower (the engine's own
        // allocations, the file cache) failed a budget the first one had clamped.  (A budget turns `lend` off.)
        if (physical == 0 && !available_memory_bytes(physical)) {
            err = "FileExpertSource: cannot determine available RAM for the resident-memory safety check";
            return false;
        }
        budget = physical > headroom_bytes ? physical - headroom_bytes : 0;
        if (bytes > budget) {
            char message[320];
            std::snprintf(message, sizeof message,
                          "FileExpertSource: resident complement %.2f GiB exceeds available RAM (%.2f GiB) minus the "
                          "%.0f GiB safety headroom",
                          (double) bytes / 1073741824.0, (double) physical / 1073741824.0,
                          (double) headroom_bytes / 1073741824.0);
            err = message;
#if defined(__linux__)
            if (std::ifstream mi("/proc/meminfo"); mi) {
                std::stringstream mt;
                mt << mi.rdbuf();
                err += detail::page_cache_hint(mt.str());
            }
#endif
            return false;
        }
    }
    // The prompt path's lend region: its slots' experts are streamed from here during a prompt and copied back into
    // their slots after it, so the ones that fit are kept here too (from the last slot down: a short prompt lends
    // only the last few).  The rest keep the mapped-file fallback.
    int64_t keep_from = n_slots;
    if (lend) {
        keep_from = detail::choose_resident_keep_from(slot_bytes, bytes, budget, lend_from_slot);
        if (keep_from < 0) keep_from = n_slots;
        if (keep_from < n_slots) {
            std::vector<std::pair<int32_t, int32_t>> core;
            core.reserve(primary_gpu_pairs.size());
            for (size_t i = 0; i < primary_gpu_pairs.size(); ++i)
                if (pair_slot[i] < keep_from) core.push_back(primary_gpu_pairs[i]);
            if (!detail::make_cache_complement_plan(n_layers_, n_expert_, blob_sizes, core,
                                                    additional_gpu_pairs, offsets, bytes, err)) return false;
        }
    }

    // A layer split: every stage's lend region (`stage_lend_regions`, set before the call).  The prompt path borrows
    // the tail slots of every part's cache, and with `additional_gpu_pairs` the single lend region above is off, so
    // without this the borrowed experts sat in neither VRAM nor RAM during a prompt and came back through page faults
    // from the mapped files (upstream aea9dc3e, an RTX 2000 Ada + 5060 Ti, 17/48 split, IQ3_S, one 73K-token prompt:
    // 3.7 GiB read from the NVMe, against 1.1 GiB in the arena mode, and 1.5 s of a 3.9 s chunk on host staging).
    // The regions walk each stage's highest slots first, as the borrowing does; the whole copy, complement and
    // regions together, stays within one budget, and experts past it keep the file fallback they had.
    int64_t stage_lent = 0;
    uint64_t stage_lent_bytes = 0;
    if (!stage_lend_regions_.empty()) {
        std::string lend_why;
        const int lend_percent = detail::split_lend_reserve_percent(strata::env_get("SPLIT_LEND_RESERVE"), &lend_why);
        if (lend_percent != 100)
            std::fprintf(stderr, "FileExpertSource: the stage lend reservation takes %d%% of the lend regions: %s\n",
                         lend_percent, lend_why.c_str());
        if (lend_percent > 0) {
            if (budget == std::numeric_limits<uint64_t>::max()) {   // #403: the one reading, taken now
                if (physical == 0 && !available_memory_bytes(physical)) {
                    err = "FileExpertSource: cannot determine available RAM for the stage lend regions";
                    return false;
                }
                budget = physical > headroom_bytes ? physical - headroom_bytes : 0;
            }
            uint64_t cap = budget;   // a RAM budget (--resident-budget-gib) caps the whole copy, regions included
            if (budget_bytes > 0 && budget_bytes != kResidentWhatFits && budget_bytes < cap) cap = budget_bytes;
            const uint64_t before = bytes;
            if (lend_percent < 100) {
                std::vector<std::vector<std::pair<int32_t, int32_t>>> first(stage_lend_regions_.size());
                for (size_t r = 0; r < stage_lend_regions_.size(); ++r) {
                    const auto& region = stage_lend_regions_[r];
                    const size_t cut = std::min((region.size() * (size_t) lend_percent + 99) / 100, region.size());
                    first[r].assign(region.begin(), region.begin() + (std::ptrdiff_t) cut);
                }
                stage_lent = detail::append_stage_lend_regions(n_layers_, n_expert_, blob_sizes, offsets, bytes, cap,
                                                               first, err);
            } else {
                stage_lent = detail::append_stage_lend_regions(n_layers_, n_expert_, blob_sizes, offsets, bytes, cap,
                                                               stage_lend_regions_, err);
            }
            if (stage_lent < 0) return false;
            stage_lent_bytes = bytes - before;
        }
    }
    // #11: page-locked only when the RAM beside the copy holds what is still read from the files - the experts neither
    // on a GPU nor in the copy, and the prompt's lent slots' experts the copy does not keep
    bool lock = pin == Pin::on;
    if (pin == Pin::automatic && bytes > 0) {
        std::vector<char> on_gpu((size_t) (n_layers_ * n_expert_), 0);
        using Pairs = std::vector<std::pair<int32_t, int32_t>>;
        for (const Pairs* pairs : {static_cast<const Pairs*>(&primary_gpu_pairs), &additional_gpu_pairs})
            for (const auto& [l, e] : *pairs)
                if (l >= 0 && e >= 0 && l < n_layers_ && e < n_expert_) on_gpu[(size_t) l * (size_t) n_expert_ + (size_t) e] = 1;
        uint64_t in_place = 0;
        for (size_t i = 0; i < on_gpu.size(); ++i)
            if (!on_gpu[i] && offsets[i] == kNoComplement) in_place += blob_sizes[i];
        if (lend_asked >= 0)
            for (size_t i = 0; i < primary_gpu_pairs.size(); ++i) {
                const auto [l, e] = primary_gpu_pairs[i];
                if (pair_slot[i] >= lend_asked && offsets[(size_t) l * (size_t) n_expert_ + (size_t) e] == kNoComplement)
                    in_place += layout.blob_bytes(l, e);
            }
        if (physical == 0 && !available_memory_bytes(physical)) physical = 0;
        const uint64_t cma = strata::platform::cma_free_bytes();   // not for pinned pages (upstream #3698)
        std::string why;
        lock = detail::resident_pin_fits(bytes, in_place, headroom_bytes, physical > cma ? physical - cma : 0, why);
        std::fprintf(stderr, "FileExpertSource: %s\n", why.c_str());
    }

    void* arena = nullptr;
    const uint8_t* host = nullptr;
    const uint8_t* device = nullptr;
    bool pinned_ok = false;
    uint64_t locked = 0;
    uint64_t partial_pin = 0;   ///< CS-T: a registered prefix of a locked arena
    uint64_t lock_off = 0;      ///< where the working-set lock starts (after the registered prefix)
    std::string note;
    std::vector<ComplementChunk> chunks;   ///< the arena in parts when one allocation was refused
    bool heap = false;                     ///< the arena is std::malloc's (the pageable copy)
    auto release = [&]() {
        if (arena == nullptr) return;
        if (heap) {
            if (partial_pin > 0) (void) strata::gpu::host_unregister(arena);
            if (locked > 0) strata::platform::unlock_resident((uint8_t*) arena + lock_off, locked);
            std::free(arena);
        } else if (!chunks.empty()) {
            for (const ComplementChunk& c : chunks) {
                (void) strata::gpu::free(c.host);
                note_pin_released(c.end - c.start);
            }
            chunks.clear();
        } else {
            (void) strata::gpu::free(arena);
            note_pin_released(bytes);
        }
        arena = nullptr;
    };
    if (bytes > 0) {
        std::fprintf(stderr, "FileExpertSource: allocating %.2f GiB %s cache complement\n",
                     (double) bytes / 1073741824.0, lock ? "page-locked" : "pageable resident");
        std::fflush(stderr);
        if (lock) {
            // #38, upstream #3681, #24: release our own reclaimable file mappings and reclaim clean OS page cache in
            // bounded steps before page-locking so the driver receives free pages without stalling in direct reclaim.
            (void) strata::core::release_all_reclaimable_mappings();
            (void) strata::platform::prepare_ram_for_pin(bytes + (2ull << 30), headroom_bytes);
            const bool by_device = pin_by_device(offsets, chunks, note);
            const int hip_mode = !by_device && hip_arena::active() ? hip_arena::choose((size_t) bytes)
                                                                   : hip_arena::kCoherent;
            int hip_taken = hip_arena::kCoherent;
            std::string guard_why;
            const bool allocated =
                !by_device && guarded_pin_alloc(
                                  current_device(), bytes,
                                  [&] {
                                      return hip_mode != hip_arena::kCoherent
                                                 ? hip_arena::alloc(&arena, (size_t) bytes, hip_mode, &hip_taken)
                                                 : strata::gpu::alloc_host(&arena, (size_t) bytes);
                                  },
                                  guard_why);
            if (by_device) {
                pinned_ok = true;
            } else if (allocated == true) {
                void* alias = nullptr;
                const bool aliased = strata::gpu::device_pointer(&alias, arena);
                if (aliased == true && alias != nullptr) {
                    device = (const uint8_t*) alias;
                    pinned_ok = true;
                    note = hip_taken != hip_arena::kCoherent
                               ? std::string("page-locked and mapped (HIP ") + hip_arena::mode_name(hip_taken) + ")"
                               : std::string("page-locked and mapped");
                } else {
                    note = std::string("no device alias (") + strata::gpu::last_error() + ")";

                    (void) strata::gpu::free(arena);
                    note_pin_released(bytes);
                    arena = nullptr;
                }
            } else {
                // Refused: a single host allocation has a ceiling below the RAM (the B70's Level Zero took 30 GiB and
                // refused 32, 2026-10-11), so the same bytes in parts, each page-locked and mapped, cut between
                // blobs; the experts stay where the PCIe share reads them.  Only when the parts are refused too: try
                // staged page-fault + binary-search prefix registration (PIN_BISECT) on ordinary memory so the hottest
                // prefix stays pinned for fast DMA while the tail stays resident pageable.
                note = std::string("page-locking refused (") +
                       (guard_why.empty() ? std::string(strata::gpu::last_error()) : guard_why) + ")";
                arena = nullptr;
                std::vector<std::pair<uint64_t, uint64_t>> blobs;   // (offset, bytes), in arena order
                for (size_t i = 0; i < offsets.size(); ++i)
                    if (offsets[i] != kNoComplement)
                        blobs.emplace_back(offsets[i], blob_sizes[i]);
                std::sort(blobs.begin(), blobs.end());
                const char* parts_env = strata::env_get("PIN_PARTS");   // 0: one allocation or none (A/B)
                const int max_parts = parts_env != nullptr ? (int) std::strtol(parts_env, nullptr, 10) : 32;
                int parts_hip_taken = hip_arena::kCoherent;
                for (int parts = 2; parts <= max_parts && chunks.empty(); ++parts) {
                    std::vector<ComplementChunk> got;
                    uint64_t start = 0;
                    bool ok = true;
                    int round_hip = hip_arena::kCoherent;
                    for (size_t b = 0; b <= blobs.size() && ok; ++b) {
                        const uint64_t at = b < blobs.size() ? blobs[b].first : bytes;
                        const bool cut = b == blobs.size() ||
                                         at - start >= (bytes + (uint64_t) parts - 1) / (uint64_t) parts;
                        if (!cut || at == start) continue;
                        ComplementChunk c{start, at, nullptr, nullptr};
                        void* h = nullptr;
                        void* d = nullptr;
                        const uint64_t piece_b = at - start;
                        std::string piece_why;
                        ok = guarded_pin_alloc(
                            current_device(), piece_b,
                            [&] {
                                if (hip_mode != hip_arena::kCoherent) {
                                    int t = hip_arena::kCoherent;
                                    const bool got_hip = hip_arena::alloc(&h, (size_t) piece_b, hip_mode, &t);
                                    if (got_hip && t != hip_arena::kCoherent) round_hip = t;
                                    return got_hip;
                                }
                                return strata::gpu::alloc_host(&h, (size_t) piece_b);
                            },
                            piece_why);
                        if (ok) c.host = (uint8_t*) h;
                        ok = ok && strata::gpu::device_pointer(&d, h) && d != nullptr;
                        if (h != nullptr) got.push_back(c);
                        if (ok) got.back().device = (const uint8_t*) d;
                        start = at;
                    }
                    if (ok) {
                        chunks.swap(got);
                        parts_hip_taken = round_hip;
                    } else {
                        for (const ComplementChunk& c : got) {
                            (void) strata::gpu::free(c.host);
                            note_pin_released(c.end - c.start);
                        }
                    }
                }
                if (!chunks.empty()) {
                    pinned_ok = true;
                    note = "page-locked and mapped in " + std::to_string(chunks.size()) + " parts" +
                           (parts_hip_taken != hip_arena::kCoherent
                                ? std::string(" (HIP ") + hip_arena::mode_name(parts_hip_taken) + ")"
                                : std::string()) +
                           " (one " + std::to_string(bytes) + "-byte allocation refused)";
                } else {
                    // Staged/paced page-fault + binary-search prefix registration (XESTRATA_PIN_BISECT=0 disables).
                    const char* bisect_env = strata::env_get("PIN_BISECT");
                    const bool bisect_on = bisect_env == nullptr || bisect_env[0] != '0';
                    if (bisect_on && !blobs.empty()) {
                        void* staged = std::malloc((size_t) bytes);
                        if (staged != nullptr) {
                            arena = staged;
                            heap = true;
                            constexpr uint64_t kStep = 1ull << 30;
                            constexpr uint64_t kPage = 4096;
                            uint64_t touched = 0;
                            while (touched < bytes) {
                                const uint64_t step = std::min<uint64_t>(kStep, bytes - touched);
                                uint64_t avail_now = 0;
                                if (available_memory_bytes(avail_now) &&
                                    (avail_now <= headroom_bytes || avail_now - headroom_bytes < step)) {
                                    break;
                                }
                                for (uint64_t at = touched; at < touched + step; at += kPage)
                                    static_cast<volatile uint8_t*>(arena)[at] = 0;
                                touched += step;
                            }
                            uint64_t cap = touched;
                            if (const char* cap_env = strata::env_get("PARTIAL_PIN_GIB");
                                cap_env != nullptr && cap_env[0] != '\0') {
                                const double gib = std::strtod(cap_env, nullptr);
                                if (gib > 0.0) cap = std::min<uint64_t>(cap, (uint64_t) (gib * 1073741824.0));
                            }
                            auto align_blob = [&](uint64_t limit) -> uint64_t {
                                uint64_t end = 0;
                                for (const auto& [off, sz] : blobs) {
                                    if (off + sz > limit) break;
                                    end = off + sz;
                                }
                                return end;
                            };
                            uint64_t hi = align_blob(cap);
                            if (hi > 0) {
                                if (strata::gpu::host_register(arena, (size_t) hi)) {
                                    partial_pin = hi;
                                } else {
                                    uint64_t lo = 0;
                                    uint64_t top = hi;
                                    for (int probe = 0; probe < 6 && top > lo + (256ull << 20); ++probe) {
                                        const uint64_t mid = align_blob(lo + (top - lo) / 2);
                                        if (mid <= lo || mid >= top) break;
                                        if (strata::gpu::host_register(arena, (size_t) mid)) {
                                            strata::gpu::host_unregister(arena);
                                            lo = mid;
                                        } else {
                                            top = mid;
                                        }
                                    }
                                    if (lo > 0 && strata::gpu::host_register(arena, (size_t) lo)) partial_pin = lo;
                                }
                            }
                            if (partial_pin > 0) {
                                device = strata::gpu::kernels_read_registered() ? (const uint8_t*) arena : nullptr;
                                char pbuf[192];
                                std::snprintf(pbuf, sizeof pbuf,
                                              "staged partial pin: %.2f of %.2f GiB registered (hottest prefix)",
                                              (double) partial_pin / 1073741824.0, (double) bytes / 1073741824.0);
                                note = pbuf;
                            }
                        }
                    }
                }
            }
        }
        if (!chunks.empty()) {
            arena = chunks[0].host;
            device = chunks[0].device;
        } else if (arena == nullptr) {
            arena = std::malloc((size_t) bytes);
            if (arena == nullptr) {
                err = "FileExpertSource: pageable resident complement allocation failed";
                return false;
            }
            heap = true;
        }
        host = (const uint8_t*) arena;
    }

    // Copied layer by layer on a few threads: the page faults of the mapped file are the cost, and they overlap.
#if !defined(_WIN32)
    const long page_size = sysconf(_SC_PAGESIZE);
    if (page_size <= 0) {
        err = "FileExpertSource: cannot determine page size for mapped-page release";
        release();
        return false;
    }
#endif
    std::atomic<int64_t> next_layer{0}, layers_done{0};
    std::atomic<uint64_t> copied{0};
    std::atomic<bool> failed{false};
    std::mutex fail_mu;
    const auto copy_t0 = std::chrono::steady_clock::now();
    std::string fail_msg;
    auto fail = [&](const std::string& m) {
        std::lock_guard<std::mutex> lock(fail_mu);
        if (fail_msg.empty()) fail_msg = m;
        failed.store(true);
    };
    auto worker = [&]() {
        for (;;) {
            const int64_t layer = next_layer.fetch_add(1);
            if (layer >= n_layers_ || failed.load()) return;
            std::vector<Fill> batch;   // #286, unbuffered: 32 blobs' reads in flight at once, merged where near
            auto flush = [&]() {
                if (batch.empty()) return true;
                bool ok = read_direct(batch.data(), batch.size());
                for (size_t i = 0; !ok && i < batch.size(); ++i)
                    if (!copy_from_files(batch[i].layer, batch[i].e, batch[i].dst)) return false;
                for (const Fill& f : batch) copied.fetch_add(layout.blob_bytes(f.layer, f.e));
                batch.clear();
                return true;
            };
            if (direct_.empty()) {   // mapped reads: ask for the layer's blobs before copying them
                std::vector<std::pair<int32_t, int32_t>> ahead;
                for (int64_t expert = 0; expert < n_expert_; ++expert)
                    if (offsets[(size_t) layer * (size_t) n_expert_ + (size_t) expert] != kNoComplement)
                        ahead.emplace_back((int32_t) layer, (int32_t) expert);
                (void) advise_pairs(ahead.data(), (int64_t) ahead.size());
            }
            for (int64_t expert = 0; expert < n_expert_; ++expert) {
                const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
                const uint64_t offset = offsets[index];
                const uint64_t blob_bytes = layout.blob_bytes(layer, expert);
                if (offset == kNoComplement) continue;
                if (offset > bytes || blob_bytes > bytes - offset) {
                    fail("FileExpertSource: invalid blob bounds while building the cache complement");
                    return;
                }
                uint8_t* dst = chunks.empty() ? (uint8_t*) host + (size_t) offset : chunk_at(chunks, offset);
                if (!direct_.empty()) {
                    batch.push_back({0, layer, expert, dst});
                    if (batch.size() == 32 && !flush()) {
                        fail("FileExpertSource: an expert could not be read while building the cache complement");
                        return;
                    }
                    continue;
                }
                if (!copy_from_files(layer, expert, dst)) {
                    fail("FileExpertSource: invalid blob bounds while building the cache complement");
                    return;
                }
                copied.fetch_add(blob_bytes);
            }
            if (!flush()) {
                fail("FileExpertSource: an expert could not be read while building the cache complement");
                return;
            }
#if !defined(_WIN32)
            // a copied layer's pages handed back; Windows leaves them to its memory manager, as upstream does
            if (role_ptr_.empty()) {   // experts.bin; the GGUF in place leaves its pages to the OS
            const uint64_t layer_offset = layer_offsets_[(size_t) layer];
            const uint64_t layer_bytes = layout.layer_bytes(layer);
            const uint64_t layer_end = layer_offset + layer_bytes;
            const uint64_t page = (uint64_t) page_size;
            const uint64_t advice_start = layer_offset - layer_offset % page;
            const uint64_t end_remainder = layer_end % page;
            const uint64_t extra = end_remainder == 0 ? 0 : page - end_remainder;
            const uint64_t advice_end = extra > mapped_bytes_ - layer_end ? mapped_bytes_ : layer_end + extra;
            if (advice_end > advice_start &&
                madvise((void*) (base_ + (size_t) advice_start), (size_t) (advice_end - advice_start), MADV_DONTNEED) != 0) {
                fail("FileExpertSource: madvise could not release mapped expert layer " + std::to_string(layer));
                return;
            }
            if (posix_fadvise(fd_, (off_t) layer_offset, (off_t) layer_bytes, POSIX_FADV_DONTNEED) != 0) {
                fail("FileExpertSource: posix_fadvise could not release expert layer " + std::to_string(layer));
                return;
            }
            }
#endif
            const int64_t done = layers_done.fetch_add(1) + 1;
            if (done % 8 == 0 || done == n_layers_)
                std::fprintf(stderr, "FileExpertSource: copied cache complement through layer %lld/%lld (%.2f GiB, %.0f s)\n",
                             (long long) done, (long long) n_layers_, (double) copied.load() / 1073741824.0,
                             std::chrono::duration<double>(std::chrono::steady_clock::now() - copy_t0).count());
        }
    };
    {
        const int threads = (int) std::max<int64_t>(1, std::min<int64_t>(6, n_layers_));
        std::vector<std::thread> pool;
        for (int i = 1; i < threads; ++i) pool.emplace_back(worker);
        worker();
        for (auto& t : pool) t.join();
    }
    std::fflush(stderr);
    if (failed.load()) {
        err = fail_msg;
        release();
        return false;
    }

#if !defined(_WIN32)
    // #103 (follow-up to #42): on Linux Level Zero (xe/i915), kernel compaction can relocate an unlocked pageable
    // std::malloc RAM copy while the copy engine reads it, causing BCS CAT errors.  Lock it in place when
    // vm.compact_unevictable_allowed=0 (matching PinnedArena::hold_in_place); otherwise note why it stays movable.
    if (heap && bytes > 0 && locked == 0 && partial_pin == 0 && strata::gpu::backend_is_level_zero()) {
        int cua = -1;
        if (std::FILE* f = std::fopen("/proc/sys/vm/compact_unevictable_allowed", "r")) {
            char buf[32] = {};
            if (std::fgets(buf, sizeof buf, f) != nullptr) {
                char* end = nullptr;
                const long v = std::strtol(buf, &end, 10);
                if (end != buf) cua = (int) v;
            }
            std::fclose(f);
        }
        if (cua == 0) {
            const strata::platform::LockResult lr = strata::platform::lock_resident(arena, bytes);
            if (lr.ok && lr.locked_bytes > 0) {
                locked = lr.locked_bytes;
                lock_off = 0;
                note += std::string(note.empty() ? "" : "; ") +
                        "locked in RAM, where compaction leaves it (vm.compact_unevictable_allowed=0)";
            } else {
                note += std::string(note.empty() ? "" : "; ") +
                        "memory compaction can move the pageable copy (" + lr.note +
                        "; RLIMIT_MEMLOCK for it locks it in place, #103)";
            }
        } else {
            note += std::string(note.empty() ? "" : "; ") +
                    "memory compaction can move the pageable copy (vm.compact_unevictable_allowed=" +
                    std::to_string(cua) + "; set 0 with RLIMIT_MEMLOCK to lock it in place, #103)";
        }
    }
#endif

    complement_arena_ = arena;
    complement_chunks_ = std::move(chunks);
    complement_host_ = host;
    complement_device_ = device;
    complement_bytes_ = bytes;
    complement_offsets_ = std::move(offsets);
    complement_pinned_ = (pinned_ok || partial_pin > 0) && bytes > 0;
    complement_pin_limit_ = pinned_ok ? bytes : partial_pin;
    complement_partial_ = !pinned_ok && partial_pin > 0;
    complement_locked_ = locked;
    complement_lock_off_ = lock_off;
    complement_lent_slots_ = lend ? n_slots - keep_from : budget_lent;   // a budget keeps its own tail of the region
    complement_lent_slots_ += stage_lent;   // and the split stages' regions: the pairs the copy kept of them
    complement_ready_ = true;
    std::fprintf(stderr, "FileExpertSource: %s cache complement ready: resident %.2f GiB, pinned %.2f GiB in %.0f s%s%s\n",
                 complement_pinned_ ? "mapped pinned" : "pageable resident",
                 (double) resident_bytes() / 1073741824.0, (double) pinned_bytes() / 1073741824.0,
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - pin_t0).count(),
                 note.empty() ? "" : "; ", note.c_str());
    const int64_t lendable_all = lend ? n_slots - lend_from_slot : budget_lendable;   // 0: no lend region at all
    if (lendable_all > 0)
        std::fprintf(stderr, "FileExpertSource: %lld of the prompt path's %lld lendable slots keep their experts in RAM "
                             "too%s\n", (long long) (lend ? n_slots - keep_from : budget_lent), (long long) lendable_all,
                     (lend ? n_slots - keep_from : budget_lent) < lendable_all
                         ? " (the others are read from the file when lent: not enough RAM for them)" : "");
    if (lendable_all > 0 && (lend ? n_slots - keep_from : budget_lent) < lendable_all) {
        // below full coverage the uncovered experts are read from the files during a long prompt, which routes
        // through nearly all of them, so the reads repeat (upstream 14d9d2e1, f780961c, #1389: 18% uncovered cost 26%
        // of the prompt speed on a gfx1100; short prompts barely touch them).  A warning, not a refusal.
        const long long lendable = (long long) lendable_all;
        const long long missing = lendable - (long long) (lend ? n_slots - keep_from : budget_lent);
        std::fprintf(stderr, "FileExpertSource: WARNING: %lld of %lld lendable slots (%.0f%%) will read their experts "
                             "from the files during a long prompt; expect a slower prompt read on 50K+ token prompts "
                             "(one measurement: 18%% uncovered cost 26%%).  %s and restart; the line above should read "
                             "N of N\n",
                     missing, lendable, 100.0 * (double) missing / (double) std::max<long long>(1, lendable),
                     lend ? "Free RAM" : "Raise --resident-budget-gib (the lend region comes after the ranked experts)");
    }
    if (!stage_lend_regions_.empty()) {
        int64_t offered = 0;
        for (const auto& region : stage_lend_regions_) offered += (int64_t) region.size();
        std::fprintf(stderr, "FileExpertSource: the split stages lend %lld slots to the prompt path: %lld keep their "
                             "experts in RAM too (%.2f GiB)%s\n",
                     (long long) offered, (long long) stage_lent, (double) stage_lent_bytes / 1073741824.0,
                     stage_lent < offered ? " (the rest are read from the file when lent: not enough RAM for them)" : "");
    }
    if (!additional_gpu_pairs.empty()) {
        std::fprintf(stderr, "FileExpertSource: %zu verified additional-GPU experts remain on the mmap fallback\n",
                     additional_gpu_pairs.size());
    }
    std::fflush(stderr);
    return true;
}

int64_t FileExpertSource::resident_count() const {
    return (int64_t) std::count_if(complement_offsets_.begin(), complement_offsets_.end(),
                                  [](uint64_t off) { return off != kNoComplement; });
}

bool FileExpertSource::has_resident(int64_t layer, int64_t expert) const {
    if (!complement_ready_ || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return false;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    return resident_blob(index) != nullptr;
}

bool FileExpertSource::reserve_exchanges(int64_t n, std::string& err, int64_t bounce) {
    err.clear();
    if (n <= xstage_cap_) return true;
    if (!staged_.empty()) { err = "FileExpertSource: exchange buffers are in use"; return false; }
    if (exchange_storage_.active()) {   // the first allocation may now hold live resident experts
        err = "FileExpertSource: reserve the most exchange buffers before the rotation is on";
        return false;
    }
    uint64_t blob = 0;
    for (const uint64_t b : layer_blob_bytes_) blob = std::max(blob, b);
    if (blob == 0 || n <= 0) { err = "FileExpertSource: no expert geometry for the exchange buffers"; return false; }
    if (xstage_ != nullptr) {
        if (xstage_pinned_) (void) strata::gpu::free(xstage_);
        else std::free(xstage_);
        xstage_ = nullptr;
        xstage_cap_ = 0;
    }
    if ((uint64_t) n > std::numeric_limits<size_t>::max() / blob) {
        err = "FileExpertSource: the exchange buffers' size overflows";
        return false;
    }
    // STRATA_EXCHANGE_ROTATE=0/1 fixes it; unset/auto takes it for a pack whose layers differ in block size (the case
    // it is for: B70, IQ3_XXS, decode +1.4% at +1.20 GiB of page-locked RAM) when the RAM has room for the extra
    // spares and a GiB more.  A pack of one block size needs no spares of every size: the one buffer is the same.
    bounce = std::max<int64_t>(0, std::min(bounce, n));
    const uint64_t rotate_total =
        detail::ExchangeStorage::exchange_bytes_needed(layer_blob_bytes_, (size_t) n, (size_t) bounce);
    int rotate_want = strata::env_auto("EXCHANGE_ROTATE");
    if (rotate_want < 0) {
        const bool ram_adapt_req = strata::env_auto("RAM_ADAPT") == 1 || strata::env_auto("RAM_ADAPT2") == 1;
        uint64_t first = 0, extra = 0;
        bool mixed = false;
        for (const uint64_t b : layer_blob_bytes_)
            if (b != 0) {
                if (first == 0) first = b;
                else if (b != first) mixed = true;
            }
        const uint64_t plain_total = (uint64_t) n * blob;
        extra = rotate_total > plain_total ? rotate_total - plain_total : 0;
        uint64_t have = 0;
        if (detail::HostMemory hm; detail::host_available_memory(hm)) have = hm.available;
        const bool room = extra == 0 ? true : (have == 0 || have >= extra + (1ull << 30));
        rotate_want = (!ram_adapt_req && room) ? 1 : 0;
        if (mixed)
            std::fprintf(stderr, "xestrata: the exchange buffer rotation: %s (the pack's layers differ in block size: "
                                 "%.2f GiB more page-locked RAM, %.2f GiB available; XESTRATA_EXCHANGE_ROTATE=0/1 picks "
                                 "one)\n", rotate_want == 1 ? "on" : "off",
                         (double) extra / 1073741824.0, (double) have / 1073741824.0);
    }
    // Mixed experts need different-sized destinations; the ownership rotation has only per-layer sizes.
    const bool requested = rotate_want == 1 && !strata::kernels::cpu::expert_layout().mixed();
    const bool eligible = requested && rotate_total != 0 && rotate_total <= std::numeric_limits<size_t>::max() &&
                          complement_pinned_ && !complement_partial_ &&
                          complement_host_ != nullptr && complement_device_ != nullptr && complement_bytes_ > 0 &&
                          complement_chunks_.empty();
    const size_t total = eligible ? (size_t) rotate_total : (size_t) n * (size_t) blob;
    void* p = nullptr;
    if (strata::gpu::alloc_host(&p, total) == true && p != nullptr) {
        xstage_pinned_ = true;
        xstage_dev_ = current_device();
    } else {

        p = std::malloc(total);
        xstage_pinned_ = false;
        if (p == nullptr) { err = "FileExpertSource: cannot allocate the exchange buffers"; return false; }
    }
    xstage_ = (uint8_t*) p;
    xstage_cap_ = n;
    xstage_blob_ = blob;
    if (requested) {
        std::string reason = "it needs a fully page-locked RAM copy in one part";
        void* device = nullptr;   // host USM: the device reads it at the same address
        if (eligible && xstage_pinned_ && strata::gpu::device_pointer(&device, p) && device != nullptr) {
            try {
                std::vector<uint64_t> sizes(complement_offsets_.size(), 0);
                for (size_t i = 0; i < sizes.size(); ++i) {
                    const size_t layer = n_expert_ > 0 ? i / (size_t) n_expert_ : 0;
                    sizes[i] = layer < layer_blob_bytes_.size() ? layer_blob_bytes_[layer] : 0;
                }
                if (exchange_storage_.initialize_sized(complement_offsets_, sizes, (uint8_t*) complement_host_,
                                                       complement_device_, complement_bytes_, xstage_,
                                                       (const uint8_t*) device, (uint64_t) total, (size_t) n,
                                                       (size_t) bounce, reason))
                    std::fprintf(stderr, "FileExpertSource: exchange buffer rotation on: %lld buffers in %zu block "
                                         "sizes (largest %llu bytes, %.2f GiB page-locked); no host copy at a commit\n",
                                 (long long) n, exchange_storage_.block_sizes(), (unsigned long long) blob,
                                 (double) total / 1073741824.0);
            } catch (const std::bad_alloc&) { reason = "its tables could not be allocated"; }
        } else if (eligible) {
            reason = "the exchange buffers could not be page-locked";
        }
        if (!exchange_storage_.active())
            std::fprintf(stderr, "FileExpertSource: exchange buffer rotation is off (%s): the copying exchanges\n",
                         reason.c_str());
    }
    return true;
}

uint8_t* FileExpertSource::exchange_buffer(int64_t q, int64_t layer) const {
    if (xstage_ == nullptr || q < 0 || q >= xstage_cap_) return nullptr;
    if (exchange_storage_.active())
        return layer >= 0 && layer < n_layers_
                   ? exchange_storage_.spare((size_t) q, (size_t) layer_blob_bytes_[(size_t) layer]).host
                   : exchange_storage_.spare((size_t) q).host;
    return xstage_ + (size_t) q * (size_t) xstage_blob_;
}

bool FileExpertSource::stage_exchange(int64_t layer, int64_t in, int64_t out, int64_t q) {
    if (out < 0 || out >= n_expert_ || !has_resident(layer, in) || has_resident(layer, out) ||
        exchange_buffer(q, layer) == nullptr)
        return false;
    const size_t i_in = (size_t) layer * (size_t) n_expert_ + (size_t) in;
    const size_t i_out = (size_t) layer * (size_t) n_expert_ + (size_t) out;
    if (override_.empty()) override_.assign((size_t) blobs_, nullptr);
    if (override_[i_out] != nullptr) return false;
    for (const Exchange& x : staged_)
        if (x.in == i_in || x.q == q) return false;
    const uint64_t bytes = strata::kernels::cpu::expert_layout().blob_bytes(layer, out);
    // Rotation commits through its ownership table; only the copy path uses a complement offset.
    const uint64_t at = exchange_storage_.active() ? 0 :
        strata::kernels::cpu::expert_layout().mixed() ? replacement_offset(i_in, bytes) : complement_offsets_[i_in];
    if (at == kNoComplement) return false;
    override_[i_out] = exchange_buffer(q, layer);
    staged_.push_back({i_in, i_out, q, bytes, at});
    return true;
}

int64_t FileExpertSource::commit_exchanges() {
    fs_hold_staged(true);
    int64_t n = 0;
    for (const Exchange& x : staged_) {
        const uint8_t* src = override_[x.out];
        if (exchange_storage_.active()) {
            if (!exchange_storage_.commit(x.in, x.out, (size_t) x.q, src, (size_t) x.bytes)) {
                // admitting the GPU swap after a failed RAM ownership update would lose an expert
                std::fprintf(stderr, "FileExpertSource: invalid exchange rotation commit; refusing corrupt residency\n");
                std::abort();
            }
            ++n;
            override_[x.out] = nullptr;
            continue;
        }
        const uint64_t at = x.at;
        if (src != nullptr && at != kNoComplement && at <= complement_bytes_ && x.bytes <= complement_bytes_ - at &&
            complement_host_ != nullptr) {
            std::memcpy(complement_at(at), src, (size_t) x.bytes);
            complement_offsets_[x.in] = kNoComplement;
            complement_offsets_[x.out] = at;
            ++n;
        }
        override_[x.out] = nullptr;
    }
    fs_hold_staged(false);
    staged_.clear();
    exchanges_ += n;
    return n;
}

void FileExpertSource::resolve_cold_budget() {
    if (cold_budget_resolved_) return;
    cold_budget_resolved_ = true;
    cold_budget_bytes_ = 0;
    if (!complement_ready_ || complement_bytes_ == 0) return;
    const char* env = strata::env_get("COLD_BACKUP_MIB");
    uint64_t want = 0;
    if (env != nullptr && *env != '\0' && std::strcmp(env, "auto") != 0) {
        char* end = nullptr;
        const long long mib = std::strtoll(env, &end, 10);
        if (end == env || mib <= 0) return;
        want = static_cast<uint64_t>(mib) << 20;
    } else {
        want = std::min<uint64_t>(1024ull << 20, complement_bytes_ / 2);
        detail::HostMemory hm;
        constexpr uint64_t kHeadroom = 8ull << 30;
        if (detail::host_available_memory(hm)) {
            if (hm.available <= kHeadroom) want = 0;
            else want = std::min<uint64_t>(want, hm.available - kHeadroom);
        }
    }
    uint64_t max_blob = 0;
    for (const uint64_t b : layer_blob_bytes_) max_blob = std::max(max_blob, b);
    if (max_blob == 0 || want < max_blob) return;
    cold_budget_bytes_ = want;
}

FileExpertSource::ColdDevicePool* FileExpertSource::ensure_cold_pool(int dev, size_t stride) {
    resolve_cold_budget();
    if (cold_budget_bytes_ == 0 || stride == 0) return nullptr;
    const int key = dev < 0 ? 0 : dev;
    auto it = cold_pools_.find(key);
    if (it != cold_pools_.end()) return it->second.get();
    const uint64_t remaining = cold_budget_bytes_ > cold_pool_bytes_ ? (cold_budget_bytes_ - cold_pool_bytes_) : 0;
    size_t n_slots = static_cast<size_t>(remaining / stride);
    if (n_slots == 0) return nullptr;
    // Cap per-device slot count so multi-GPU splits share the cold-backup budget fairly and keep lookup small.
    constexpr size_t kMaxSlotsPerDev = 256;
    if (n_slots > kMaxSlotsPerDev) n_slots = kMaxSlotsPerDev;
    auto pool = std::make_unique<ColdDevicePool>();
    pool->dev = dev;
    pool->slot_stride = stride;
    pool->arena_bytes = n_slots * stride;
    const OnDevice on(dev);
    pool->bg_stream = strata::gpu::stream_create();
    if (pool->bg_stream == nullptr) return nullptr;
    void* mem = nullptr;
    if (strata::gpu::alloc_host(&mem, pool->arena_bytes) && mem != nullptr) {
        pool->arena = static_cast<uint8_t*>(mem);
        pool->pinned = true;
    } else {
        pool->arena = static_cast<uint8_t*>(std::malloc(pool->arena_bytes));
        pool->pinned = false;
    }
    if (pool->arena == nullptr) {
        strata::gpu::stream_destroy(pool->bg_stream);
        return nullptr;
    }
    pool->slots.resize(n_slots);
    bool ev_ok = true;
    for (size_t i = 0; i < n_slots; ++i) {
        pool->slots[i].host_ptr = pool->arena + i * stride;
        if (!strata::gpu::event_create(&pool->slots[i].ready_ev, false)) {
            ev_ok = false;
            break;
        }
    }
    if (!ev_ok) {
        for (ColdBackupSlot& sl : pool->slots) {
            if (sl.ready_ev != nullptr) strata::gpu::event_destroy(sl.ready_ev);
        }
        if (pool->pinned) (void) strata::gpu::free(pool->arena);
        else std::free(pool->arena);
        strata::gpu::stream_destroy(pool->bg_stream);
        return nullptr;
    }
    cold_pool_bytes_ += pool->arena_bytes;
    ColdDevicePool* raw = pool.get();
    cold_pools_.emplace(key, std::move(pool));
    std::fprintf(stderr,
                 "FileExpertSource: cold-expert D2H backup pool on GPU %d: %zu slots (%.1f MiB %s)\n",
                 key, n_slots, static_cast<double>(raw->arena_bytes) / 1048576.0,
                 raw->pinned ? "page-locked" : "pageable");
    return raw;
}

void FileExpertSource::destroy_cold_pools() {
    std::lock_guard<std::mutex> lk(cold_mu_);
    for (auto& [key, pool] : cold_pools_) {
        (void) key;
        if (!pool) continue;
        const OnDevice on(pool->dev);
        if (pool->bg_stream != nullptr) (void) strata::gpu::stream_sync(pool->bg_stream);
        for (ColdBackupSlot& sl : pool->slots) {
            if (sl.ready_ev != nullptr) strata::gpu::event_destroy(sl.ready_ev);
        }
        if (pool->arena != nullptr) {
            if (pool->pinned) (void) strata::gpu::free(pool->arena);
            else std::free(pool->arena);
        }
        if (pool->bg_stream != nullptr) strata::gpu::stream_destroy(pool->bg_stream);
    }
    cold_pools_.clear();
    cold_pool_bytes_ = 0;
    cold_budget_bytes_ = 0;
    cold_budget_resolved_ = false;
}

void FileExpertSource::stage_cold_backups(const float* usage, const int32_t* host_res, int64_t n_layers,
                                          int64_t n_expert, int64_t max_stage,
                                          const std::function<ColdHome(int32_t)>& locate) {
    if (!complement_ready_ || usage == nullptr || host_res == nullptr || n_layers <= 0 || n_expert <= 0 ||
        max_stage <= 0 || !locate) {
        return;
    }
    const auto& lay = strata::kernels::cpu::expert_layout();
    if (lay.mixed() && !exchange_storage_.active()) return;
    uint64_t max_blob = 0;
    for (const uint64_t b : layer_blob_bytes_) max_blob = std::max(max_blob, b);
    if (max_blob == 0) return;

    std::lock_guard<std::mutex> lk(cold_mu_);
    if (cold_corrupted_.load(std::memory_order_acquire)) return;
    resolve_cold_budget();
    if (cold_budget_bytes_ == 0) return;

    struct Cand {
        float score;
        int32_t layer;
        int32_t expert;
        int32_t gpu_slot;
        ColdHome home;
    };
    std::vector<Cand> cands;
    cands.reserve(static_cast<size_t>(max_stage) * 4u);
    for (int64_t l = 0; l < n_layers; ++l) {
        const ColdHome home = locate(static_cast<int32_t>(l));
        if (home.cache == nullptr) continue;
        const int key = home.dev < 0 ? 0 : home.dev;
        const auto pit = cold_pools_.find(key);
        const ColdDevicePool* existing = pit != cold_pools_.end() ? pit->second.get() : nullptr;
        const size_t base = static_cast<size_t>(l * n_expert);
        for (int64_t e = 0; e < n_expert; ++e) {
            const int32_t slot = host_res[base + static_cast<size_t>(e)];
            if (slot < 0) continue;
            if (has_resident(l, e)) continue;
            if (existing != nullptr) {
                const auto sit = existing->by_gpu_slot.find(slot);
                if (sit != existing->by_gpu_slot.end()) {
                    const ColdBackupSlot& b = existing->slots[sit->second];
                    if (b.layer == static_cast<int32_t>(l) && b.expert == static_cast<int32_t>(e)) continue;
                }
            }
            cands.push_back({usage[base + static_cast<size_t>(e)], static_cast<int32_t>(l),
                             static_cast<int32_t>(e), slot, home});
        }
    }
    if (cands.empty()) return;
    const size_t k = std::min<size_t>(static_cast<size_t>(max_stage), cands.size());
    std::partial_sort(cands.begin(), cands.begin() + static_cast<ptrdiff_t>(k), cands.end(),
                      [](const Cand& a, const Cand& b) {
                          if (a.score != b.score) return a.score < b.score;
                          if (a.layer != b.layer) return a.layer < b.layer;
                          return a.expert < b.expert;
                      });
    for (size_t i = 0; i < k; ++i) {
        const Cand& c = cands[i];
        ColdDevicePool* pool = ensure_cold_pool(c.home.dev, static_cast<size_t>(max_blob));
        if (pool == nullptr || pool->slots.empty()) continue;
        if (pool->by_gpu_slot.find(c.gpu_slot) != pool->by_gpu_slot.end()) continue;
        // Prefer an empty slot; else evict the oldest completed slot (never blocking on an in-flight slot).
        size_t victim = pool->slots.size();
        uint64_t oldest = UINT64_MAX;
        for (size_t si = 0; si < pool->slots.size(); ++si) {
            ColdBackupSlot& sl = pool->slots[si];
            if (sl.in_flight && strata::gpu::event_query(sl.ready_ev)) sl.in_flight = false;
            if (sl.gpu_slot < 0 && !sl.in_flight) {
                victim = si;
                break;
            }
            if (!sl.in_flight && sl.stamp < oldest) {
                oldest = sl.stamp;
                victim = si;
            }
        }
        if (victim >= pool->slots.size()) continue;
        ColdBackupSlot& dst = pool->slots[victim];
        if (dst.gpu_slot >= 0) pool->by_gpu_slot.erase(dst.gpu_slot);
        const size_t nbytes = static_cast<size_t>(lay.blob_bytes(c.layer, c.expert));
        if (nbytes == 0 || nbytes > pool->slot_stride) {
            dst.layer = dst.expert = dst.gpu_slot = -1;
            dst.bytes = 0;
            continue;
        }
        const OnDevice on(pool->dev);
        if (!strata::gpu::copy_async(dst.host_ptr, c.home.cache->device_slot(c.gpu_slot), nbytes, pool->bg_stream)) {
            dst.layer = dst.expert = dst.gpu_slot = -1;
            dst.bytes = 0;
            dst.in_flight = false;
            continue;
        }
        pool->bg_dirty = true;
        if (!strata::gpu::event_record(dst.ready_ev, pool->bg_stream)) {
            const bool drained = (pool->bg_stream != nullptr) && strata::gpu::stream_sync(pool->bg_stream);
            if (drained) {
                pool->bg_dirty = false;
                dst.layer = dst.expert = dst.gpu_slot = -1;
                dst.bytes = 0;
                dst.in_flight = false;
                continue;
            }
            // Background D2H was submitted and cannot be proven finished: pin slot ownership and stop staging.
            dst.layer = c.layer;
            dst.expert = c.expert;
            dst.gpu_slot = c.gpu_slot;
            dst.bytes = nbytes;
            dst.stamp = ++cold_stamp_;
            dst.in_flight = true;
            pool->by_gpu_slot[c.gpu_slot] = victim;
            cold_corrupted_.store(true, std::memory_order_release);
            break;
        }
        dst.layer = c.layer;
        dst.expert = c.expert;
        dst.gpu_slot = c.gpu_slot;
        dst.bytes = nbytes;
        dst.stamp = ++cold_stamp_;
        dst.in_flight = true;
        pool->by_gpu_slot[c.gpu_slot] = victim;
        cold_staged_.fetch_add(1, std::memory_order_relaxed);
    }
}

FileExpertSource::ColdBackupStatus FileExpertSource::consume_cold_backup(
    int32_t layer, int32_t out_expert, int dev, int32_t gpu_slot, int64_t q, size_t bytes) {
    if (cold_corrupted_.load(std::memory_order_acquire)) return ColdBackupStatus::SyncFailed;
    if (gpu_slot < 0 || bytes == 0) return ColdBackupStatus::Miss;
    uint8_t* xbuf = exchange_buffer(q, layer);
    std::lock_guard<std::mutex> lk(cold_mu_);
    if (cold_corrupted_.load(std::memory_order_acquire)) return ColdBackupStatus::SyncFailed;
    const int key = dev < 0 ? 0 : dev;
    auto pit = cold_pools_.find(key);
    if (pit == cold_pools_.end() || !pit->second) return ColdBackupStatus::Miss;
    ColdDevicePool& pool = *pit->second;
    auto sit = pool.by_gpu_slot.find(gpu_slot);
    if (sit == pool.by_gpu_slot.end()) return ColdBackupStatus::Miss;
    ColdBackupSlot& sl = pool.slots[sit->second];
    const bool match = (sl.layer == layer && sl.expert == out_expert && sl.bytes == bytes);
    bool sync_ok = true;
    if (sl.in_flight) {
        if (!strata::gpu::event_query(sl.ready_ev)) {
            const OnDevice on(pool.dev);
            sync_ok = strata::gpu::event_sync(sl.ready_ev);
            if (!sync_ok && pool.bg_stream != nullptr) {
                sync_ok = strata::gpu::stream_sync(pool.bg_stream);
                if (sync_ok) pool.bg_dirty = false;
            }
        }
        if (sync_ok) sl.in_flight = false;
    }
    if (!sync_ok) {
        cold_corrupted_.store(true, std::memory_order_release);
        return ColdBackupStatus::SyncFailed;
    }
    pool.by_gpu_slot.erase(sit);
    if (match && xbuf != nullptr) {
        std::memcpy(xbuf, sl.host_ptr, bytes);
        cold_hits_.fetch_add(1, std::memory_order_relaxed);
    }
    sl.layer = sl.expert = sl.gpu_slot = -1;
    sl.bytes = 0;
    return (match && xbuf != nullptr) ? ColdBackupStatus::Hit : ColdBackupStatus::Miss;
}

bool FileExpertSource::invalidate_cold_slot(int dev, int32_t gpu_slot) {
    if (cold_corrupted_.load(std::memory_order_acquire)) return false;
    if (gpu_slot < 0) return true;
    std::lock_guard<std::mutex> lk(cold_mu_);
    if (cold_corrupted_.load(std::memory_order_acquire)) return false;
    const int key = dev < 0 ? 0 : dev;
    auto pit = cold_pools_.find(key);
    if (pit == cold_pools_.end() || !pit->second) return true;
    ColdDevicePool& pool = *pit->second;
    auto sit = pool.by_gpu_slot.find(gpu_slot);
    if (sit == pool.by_gpu_slot.end()) return true;
    ColdBackupSlot& sl = pool.slots[sit->second];
    if (sl.in_flight) {
        bool sync_ok = strata::gpu::event_query(sl.ready_ev);
        if (!sync_ok) {
            const OnDevice on(pool.dev);
            sync_ok = strata::gpu::event_sync(sl.ready_ev);
            if (!sync_ok && pool.bg_stream != nullptr) {
                sync_ok = strata::gpu::stream_sync(pool.bg_stream);
                if (sync_ok) pool.bg_dirty = false;
            }
        }
        if (!sync_ok) {
            cold_corrupted_.store(true, std::memory_order_release);
            return false;
        }
        sl.in_flight = false;
    }
    pool.by_gpu_slot.erase(sit);
    sl.layer = sl.expert = sl.gpu_slot = -1;
    sl.bytes = 0;
    return true;
}

bool FileExpertSource::sync_and_clear_cold_backups() {
    std::lock_guard<std::mutex> lk(cold_mu_);
    bool all_synced = !cold_corrupted_.load(std::memory_order_acquire);
    for (auto& [key, pool] : cold_pools_) {
        (void) key;
        if (!pool) continue;
        bool any_flight = pool->bg_dirty;
        for (const ColdBackupSlot& sl : pool->slots) {
            if (sl.in_flight) {
                any_flight = true;
                break;
            }
        }
        bool synced = true;
        if (any_flight && pool->bg_stream != nullptr) {
            const OnDevice on(pool->dev);
            synced = strata::gpu::stream_sync(pool->bg_stream);
            if (synced) pool->bg_dirty = false;
        }
        if (!synced) {
            cold_corrupted_.store(true, std::memory_order_release);
            all_synced = false;
            continue;
        }
        pool->by_gpu_slot.clear();
        for (ColdBackupSlot& sl : pool->slots) {
            sl.layer = sl.expert = sl.gpu_slot = -1;
            sl.bytes = 0;
            sl.in_flight = false;
        }
    }
    return all_synced;
}

uint64_t FileExpertSource::replacement_offset(size_t outgoing, uint64_t bytes) const {
    const uint64_t old = complement_offsets_[outgoing];
    if (old == kNoComplement || bytes == 0) return kNoComplement;
    uint64_t begin = 0, end = complement_bytes_;
    if (!complement_chunks_.empty()) {
        const ComplementChunk* c = chunk_of(complement_chunks_, old);
        begin = c->start;
        end = c->end;
    }
    const auto& lay = strata::kernels::cpu::expert_layout();
    const int64_t l = (int64_t) (outgoing / (size_t) n_expert_);
    const int64_t e = (int64_t) (outgoing % (size_t) n_expert_);
    if (bytes <= lay.blob_bytes(l, e)) return old;
    std::vector<std::pair<uint64_t, uint64_t>> used;
    for (size_t i = 0; i < complement_offsets_.size(); ++i) {
        const uint64_t at = complement_offsets_[i];
        if (i == outgoing || at == kNoComplement || at < begin || at >= end) continue;
        const uint64_t len = lay.blob_bytes((int64_t) (i / (size_t) n_expert_), (int64_t) (i % (size_t) n_expert_));
        if (len > end - at) return kNoComplement;
        used.emplace_back(at, at + len);
    }
    for (const Exchange& x : staged_) {
        if (x.at >= begin && x.at < end) used.emplace_back(x.at, x.at + x.bytes);
    }
    std::sort(used.begin(), used.end());
    uint64_t cursor = begin;
    for (const auto& span : used) {
        if (span.first > cursor && bytes <= span.first - cursor) return cursor;
        cursor = std::max(cursor, span.second);
    }
    return bytes <= end - cursor ? cursor : kNoComplement;
}

void FileExpertSource::fs_hold_staged(bool hold) const {
    ForesightSwap* fs = fs_swap_.load(std::memory_order_acquire);
    if (fs == nullptr || n_expert_ <= 0) return;
    for (const Exchange& x : staged_) {
        const int64_t l_in = (int64_t) (x.in / (size_t) n_expert_), e_in = (int64_t) (x.in % (size_t) n_expert_);
        const int64_t l_out = (int64_t) (x.out / (size_t) n_expert_), e_out = (int64_t) (x.out % (size_t) n_expert_);
        if (hold) { fs->hold(l_in, (int32_t) e_in); fs->hold(l_out, (int32_t) e_out); }
        else { fs->unhold(l_in, (int32_t) e_in); fs->unhold(l_out, (int32_t) e_out); }
    }
}

bool FileExpertSource::install_resident(int64_t layer, int64_t in, int64_t out, const uint8_t* src) {
    if (!complement_ready_ || complement_host_ == nullptr || exchange_storage_.active() || !staged_.empty() ||
        layer < 0 || layer >= n_layers_ || in < 0 || out < 0 || in >= n_expert_ || out >= n_expert_ || in == out ||
        src == nullptr)
        return false;
    const size_t i_in = (size_t) layer * (size_t) n_expert_ + (size_t) in;
    const size_t i_out = (size_t) layer * (size_t) n_expert_ + (size_t) out;
    if (i_in >= complement_offsets_.size() || i_out >= complement_offsets_.size()) return false;
    if (!override_.empty() && (override_[i_in] != nullptr || override_[i_out] != nullptr)) return false;
    const uint64_t bytes = strata::kernels::cpu::expert_layout().blob_bytes(layer, in);
    if (complement_offsets_[i_out] == kNoComplement || complement_offsets_[i_in] != kNoComplement) return false;
    const uint64_t at = replacement_offset(i_out, bytes);
    if (at == kNoComplement) return false;
    ForesightSwap* fs = fs_swap_.load(std::memory_order_acquire);
    if (fs != nullptr) fs->hold(layer, (int32_t) out);
    std::memcpy(complement_at(at), src, (size_t) bytes);
    complement_offsets_[i_out] = kNoComplement;
    complement_offsets_[i_in] = at;
    if (fs != nullptr) fs->unhold(layer, (int32_t) out);
    ++ram_adapts_;
    return true;
}

bool FileExpertSource::replace_resident(int64_t layer, int64_t in, int64_t out) {
    if (!complement_ready_ || complement_host_ == nullptr || exchange_storage_.active() || !staged_.empty() ||
        layer < 0 || layer >= n_layers_ || in < 0 || out < 0 || in >= n_expert_ || out >= n_expert_ || in == out)
        return false;
    const size_t i_in = (size_t) layer * (size_t) n_expert_ + (size_t) in;
    const size_t i_out = (size_t) layer * (size_t) n_expert_ + (size_t) out;
    if (i_in >= complement_offsets_.size() || i_out >= complement_offsets_.size()) return false;
    if (!override_.empty() && (override_[i_in] != nullptr || override_[i_out] != nullptr)) return false;
    const uint64_t bytes = strata::kernels::cpu::expert_layout().blob_bytes(layer, in);
    if (complement_offsets_[i_out] == kNoComplement || complement_offsets_[i_in] != kNoComplement) return false;
    if (replacement_offset(i_out, bytes) == kNoComplement) return false;
    if (ram_adapt_buf_.size() < (size_t) bytes) ram_adapt_buf_.resize((size_t) bytes);
    const auto t0 = std::chrono::steady_clock::now();
    if (!copy_from_files(layer, in, ram_adapt_buf_.data())) return false;
    file_us_.fetch_add((uint64_t) std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count(),
                       std::memory_order_relaxed);
    file_read_bytes_.fetch_add(bytes, std::memory_order_relaxed);
    return install_resident(layer, in, out, ram_adapt_buf_.data());
}

bool FileExpertSource::replace_resident_staged(int64_t layer, int64_t in, int64_t out) {
    if (!complement_ready_ || complement_host_ == nullptr || exchange_storage_.active() || !staged_.empty() ||
        layer < 0 || layer >= n_layers_ || in < 0 || out < 0 || in >= n_expert_ || out >= n_expert_ || in == out)
        return false;
    const size_t i_in = (size_t) layer * (size_t) n_expert_ + (size_t) in;
    const size_t i_out = (size_t) layer * (size_t) n_expert_ + (size_t) out;
    if (i_in >= complement_offsets_.size() || i_out >= complement_offsets_.size()) return false;
    if (!override_.empty() && (override_[i_in] != nullptr || override_[i_out] != nullptr)) return false;
    const uint64_t bytes = strata::kernels::cpu::expert_layout().blob_bytes(layer, in);
    if (complement_offsets_[i_out] == kNoComplement || complement_offsets_[i_in] != kNoComplement ||
        bytes > stage_blob_) return false;
    const uint64_t at = replacement_offset(i_out, bytes);
    if (at == kNoComplement) return false;
    ForesightSwap* fs = fs_swap_.load(std::memory_order_acquire);
    if (fs != nullptr) fs->hold(layer, (int32_t) out);
    bool moved = false;
    {
        // held across the copy: claim_stage cannot hand the buffer to another blob meanwhile
        std::lock_guard<std::mutex> lk(stage_mu_);
        const auto it = stage_of_.find((int64_t) i_in);
        if (it != stage_of_.end() && !stage_busy_[it->second] && stage_key_[it->second] == (int64_t) i_in) {
            std::memcpy(complement_at(at), stage_buf_[it->second].get(), (size_t) bytes);
            complement_offsets_[i_out] = kNoComplement;
            complement_offsets_[i_in] = at;
            moved = true;
        }
    }
    if (fs != nullptr) fs->unhold(layer, (int32_t) out);
    if (moved) { ++ram_adapts_; ++ram_staged_; }
    return moved;
}

bool FileExpertSource::ram_stage(int64_t layer, int64_t in, int64_t out) {
    if (!complement_ready_ || complement_host_ == nullptr || layer < 0 || layer >= n_layers_ || in < 0 || out < 0 ||
        in >= n_expert_ || out >= n_expert_ || in == out)
        return false;
    {
        std::lock_guard<std::mutex> lk(ram_mu_);
        static const size_t cap = [] {
            const char* v = strata::env_get("RAM_ADAPT_QUEUE");
            return v != nullptr ? (size_t) std::max<long>(1, std::strtol(v, nullptr, 10)) : (size_t) 64;
        }();
        if (ram_jobs_.size() >= cap) return false;
        for (const auto& j : ram_jobs_)
            if (j->layer == layer && (j->in == in || j->out == out || j->in == out || j->out == in)) return false;
        auto j = std::make_unique<RamJob>();
        j->layer = layer; j->in = in; j->out = out; j->state = 0;
        ram_jobs_.push_back(std::move(j));
        if (!ram_thread_.joinable()) {
            ram_quit_ = false;
            ram_thread_ = std::thread([this] { ram_worker(); });
        }
    }
    ram_cv_.notify_one();
    return true;
}

bool FileExpertSource::ram_queued(int64_t layer, int64_t expert) const {
    std::lock_guard<std::mutex> lk(ram_mu_);
    for (const auto& j : ram_jobs_)
        if (j->layer == layer && (j->in == expert || j->out == expert)) return true;
    return false;
}

void FileExpertSource::ram_worker() {
    strata::platform::name_this_thread("xs-ram");
    strata::aux_cpus::pin_io_thread();
    for (;;) {
        RamJob* job = nullptr;
        {
            std::unique_lock<std::mutex> lk(ram_mu_);
            ram_cv_.wait(lk, [&] {
                if (ram_quit_) return true;
                for (const auto& j : ram_jobs_)
                    if (j->state == 0) return true;
                return false;
            });
            if (ram_quit_) return;
            for (const auto& j : ram_jobs_)
                if (j->state == 0) { job = j.get(); break; }
            job->state = 1;
        }
        const uint64_t bytes = strata::kernels::cpu::expert_layout().blob_bytes(job->layer, job->in);
        job->buf.resize((size_t) bytes);
        const auto t0 = std::chrono::steady_clock::now();
        const bool ok = copy_from_files(job->layer, job->in, job->buf.data());
        file_us_.fetch_add((uint64_t) std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count(),
                           std::memory_order_relaxed);
        if (ok) {
            file_read_bytes_.fetch_add(bytes, std::memory_order_relaxed);
            ram_staged_reads_.fetch_add(1, std::memory_order_relaxed);
        }
        std::lock_guard<std::mutex> lk(ram_mu_);
        job->state = ok ? 2 : 3;
    }
}

int64_t FileExpertSource::ram_install(const int32_t* host_res, int64_t n_expert) {
    std::vector<std::unique_ptr<RamJob>> done;
    {
        std::lock_guard<std::mutex> lk(ram_mu_);
        for (auto it = ram_jobs_.begin(); it != ram_jobs_.end();) {
            if ((*it)->state >= 2) { done.push_back(std::move(*it)); it = ram_jobs_.erase(it); }
            else ++it;
        }
    }
    int64_t n = 0;
    for (const auto& j : done) {
        if (j->state != 2) { ram_install_skips_.fetch_add(1, std::memory_order_relaxed); continue; }
        if (host_res != nullptr && (host_res[(size_t) (j->layer * n_expert + j->in)] >= 0 ||
                                    host_res[(size_t) (j->layer * n_expert + j->out)] >= 0)) {
            ram_install_gpu_.fetch_add(1, std::memory_order_relaxed);
            continue;
        }
        if (install_resident(j->layer, j->in, j->out, j->buf.data())) ++n;
        else ram_install_skips_.fetch_add(1, std::memory_order_relaxed);
    }
    return n;
}

void FileExpertSource::ram_stop() {
    {
        std::lock_guard<std::mutex> lk(ram_mu_);
        ram_quit_ = true;
    }
    ram_cv_.notify_all();
    if (ram_thread_.joinable()) ram_thread_.join();
    std::lock_guard<std::mutex> lk(ram_mu_);
    ram_jobs_.clear();
    ram_quit_ = false;
}

int FileExpertSource::tier_of(int64_t layer, int64_t expert) const {
    if (layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return 2;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    if (complement_ready_ && resident_blob(index) != nullptr) return 0;
#if defined(__linux__)
    uint64_t total = 0;
    const uint64_t c = cached_bytes(layer, expert, total, false);
    return total > 0 && c >= total ? 1 : 2;
#else
    return 2;
#endif
}

void FileExpertSource::commit_copies() {
    fs_hold_staged(true);
    if (exchange_storage_.active()) return;   // STRATA_EXCHANGE_ROTATE: ownership moves in commit_flip, nothing to copy
    for (const Exchange& x : staged_) {
        const uint8_t* src = override_.empty() ? nullptr : override_[x.out];
        const uint64_t at = x.at;
        if (src != nullptr && at != kNoComplement && at <= complement_bytes_ && x.bytes <= complement_bytes_ - at &&
            complement_host_ != nullptr)
            std::memcpy(complement_at(at), src, (size_t) x.bytes);
    }
}

int64_t FileExpertSource::commit_flip() {
    int64_t n = 0;
    fs_hold_staged(true);
    for (const Exchange& x : staged_) {
        const uint8_t* src = override_[x.out];
        if (exchange_storage_.active()) {   // STRATA_EXCHANGE_ROTATE: the same ownership transfer as commit_exchanges
            if (!exchange_storage_.commit(x.in, x.out, (size_t) x.q, src, (size_t) x.bytes)) {
                std::fprintf(stderr, "FileExpertSource: invalid exchange rotation commit; refusing corrupt residency\n");
                std::abort();
            }
            ++n;
            override_[x.out] = nullptr;
            continue;
        }
        const uint64_t at = x.at;
        // the same test as commit_copies: an exchange whose bytes were copied is the one that flips
        if (src != nullptr && at != kNoComplement && at <= complement_bytes_ && x.bytes <= complement_bytes_ - at &&
            complement_host_ != nullptr) {
            complement_offsets_[x.in] = kNoComplement;
            complement_offsets_[x.out] = at;
            ++n;
        }
        override_[x.out] = nullptr;
    }
    fs_hold_staged(false);
    staged_.clear();
    exchanges_ += n;
    return n;
}

const uint8_t* FileExpertSource::resident_blob(int64_t layer, int64_t expert) const {
    if (!complement_ready_ || complement_host_ == nullptr || layer < 0 || expert < 0 || layer >= n_layers_ ||
        expert >= n_expert_) return nullptr;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    if (index >= complement_offsets_.size()) return nullptr;
    return resident_blob(index);   // through the rotation's ownership table when STRATA_EXCHANGE_ROTATE is on
}

const uint8_t* FileExpertSource::resident_blob(size_t index) const {
    if (exchange_storage_.active()) return exchange_storage_.resident(index).host;
    if (!complement_chunks_.empty())
        return index < complement_offsets_.size() && complement_offsets_[index] != kNoComplement
                   ? complement_at(complement_offsets_[index]) : nullptr;
    return detail::cache_complement_blob_or_fallback(index, complement_offsets_, complement_host_, nullptr);
}

const uint8_t* FileExpertSource::blob(int64_t layer, int64_t expert) {
    if (base_ == nullptr || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return nullptr;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    const uint8_t* result = nullptr;
    bool from_files = true;
    if (complement_ready_) {
        result = resident_blob(index);
        if (result != nullptr) {
            ram_reads_.fetch_add(1, std::memory_order_relaxed);
            from_files = false;
        } else if (!override_.empty() && override_[index] != nullptr) {
            result = override_[index];
            from_files = false;
        }
    }
    if (from_files) {
        if (staged()) {
            result = staged_blob(layer, expert);          // counts its bytes
        } else {
            result = mapped_blob(layer, expert);
            if (result != nullptr) {
                file_read_bytes_.fetch_add(strata::kernels::cpu::expert_layout().blob_bytes(layer, expert), std::memory_order_relaxed);
#if defined(__linux__)
                if (io_stats_) {   // what the page cache held when the kernels were handed the mapping
                    uint64_t total = 0;
                    const uint64_t c = cached_bytes(layer, expert, total, false);
                    io_cached_.fetch_add(c, std::memory_order_relaxed);
                    io_uncached_.fetch_add(total - c, std::memory_order_relaxed);
                    if (gate_on_ && tl_decode) {
                        gate_c_.fetch_add(c, std::memory_order_relaxed);
                        gate_u_.fetch_add(total - c, std::memory_order_relaxed);
                    }
                }
#endif
            }
        }
        if (complement_ready_ && result != nullptr) file_reads_.fetch_add(1, std::memory_order_relaxed);
    }
    if (result != nullptr) ++reads_;
    return result;
}

bool FileExpertSource::pinned(int64_t layer, int64_t expert) const {
    if (!complement_ready_ || !complement_pinned_ || complement_host_ == nullptr || layer < 0 || expert < 0 ||
        layer >= n_layers_ || expert >= n_expert_) return false;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    if (exchange_storage_.active()) return exchange_storage_.resident(index).host != nullptr;
    if (index >= complement_offsets_.size() || complement_offsets_[index] == kNoComplement) return false;
    // a partial pin (CS-T): only the registered prefix
    return !complement_partial_ ||
           complement_offsets_[index] + strata::kernels::cpu::expert_layout().blob_bytes(layer, expert) <= complement_pin_limit_;
}

const uint8_t* FileExpertSource::device_alias(int64_t layer, int64_t expert) const {
    if (!pinned(layer, expert) || complement_device_ == nullptr) return nullptr;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    if (exchange_storage_.active()) return exchange_storage_.resident(index).device;
    if (!complement_chunks_.empty()) {
        const uint64_t off = complement_offsets_[index];
        const ComplementChunk& c = *chunk_of(complement_chunks_, off);
        return c.device + (size_t) (off - c.start);
    }
    return complement_device_ + (size_t) complement_offsets_[index];
}

bool FileExpertSource::pcie_layer(int64_t layer) const {
    if (complement_ready_ && complement_pinned_ && complement_device_ != nullptr)
        return layer >= 0 && layer < n_layers_;
    return device_alias(layer, 0) != nullptr;
}

uint64_t FileExpertSource::unpin_under_pressure(uint64_t target_bytes, std::string& out_note) {
    sync_and_clear_cold_backups();
    out_note.clear();
    if (!complement_ready_ || !complement_pinned_) return 0;
    if (complement_partial_ && complement_arena_ != nullptr) {
        (void) strata::gpu::device_sync();
        for (auto& o : stage_reg_) {
            const OnDevice on(o.first);
            (void) strata::gpu::device_sync();
            for (void* p : o.second) strata::gpu::host_unregister_on(o.first, p);
        }
        stage_reg_.clear();
        strata::gpu::host_unregister(complement_arena_);
        const uint64_t freed = complement_pin_limit_;
        complement_partial_ = false;
        complement_pinned_ = false;
        complement_pin_limit_ = 0;
        complement_device_ = nullptr;
        if (complement_locked_ > 0) {
            strata::platform::unlock_resident(static_cast<uint8_t*>(complement_arena_) + complement_lock_off_,
                                              complement_locked_);
            complement_locked_ = 0;
            complement_lock_off_ = 0;
        }
        char buf[128];
        std::snprintf(buf, sizeof buf, "unregistered %.2f GiB partial complement prefix (kept pageable in RAM)",
                      static_cast<double>(freed) / 1073741824.0);
        out_note = buf;
        return freed;
    }
    // Multi-chunk host USM complement: drop coldest tail chunks back to file reads when files remain open.
    if (!complement_chunks_.empty() && (!unmapped_ || !direct_.empty()) && !exchange_storage_.active()) {
        (void) strata::gpu::device_sync();
        for (auto& o : stage_reg_) {
            const OnDevice on(o.first);
            (void) strata::gpu::device_sync();
            for (void* p : o.second) strata::gpu::host_unregister_on(o.first, p);
        }
        stage_reg_.clear();
        uint64_t freed = 0;
        size_t dropped = 0;
        while (!complement_chunks_.empty() && (target_bytes == 0 || freed < target_bytes)) {
            const ComplementChunk c = complement_chunks_.back();
            complement_chunks_.pop_back();
            for (uint64_t& off : complement_offsets_) {
                if (off != kNoComplement && off >= c.start && off < c.end) off = kNoComplement;
            }
            if (c.host != nullptr) (void) strata::gpu::free(c.host);
            freed += c.end - c.start;
            ++dropped;
        }
        complement_bytes_ = complement_bytes_ > freed ? complement_bytes_ - freed : 0;
        complement_pin_limit_ = complement_bytes_;
        if (complement_chunks_.empty()) {
            complement_arena_ = nullptr;
            complement_host_ = nullptr;
            complement_device_ = nullptr;
            complement_pinned_ = false;
            complement_ready_ = false;
        }
        if (freed > 0) {
            char buf[160];
            std::snprintf(buf, sizeof buf, "released %zu cold pinned complement chunk(s) (%.2f GiB back to OS; %.2f GiB remains)",
                          dropped, static_cast<double>(freed) / 1073741824.0,
                          static_cast<double>(complement_bytes_) / 1073741824.0);
            out_note = buf;
        }
        return freed;
    }
    return 0;
}

// ================================ THE ADAPTER ================================

void expert_pool_dispatch(void* user, const float* x_f, const int32_t* ids, const float* weights, int64_t n_embd,
                          int64_t k, float* out) {
    ExpertDispatch& d = *(ExpertDispatch*) user;
    if (d.failed) return;   // a previous layer already failed; do not make it worse
    d.helper_reduce_active = false;
    if (d.helper_tok_out != nullptr && n_embd > 0) {
        std::memset(d.helper_tok_out, 0, (size_t) n_embd * sizeof(float));
    }

    using namespace strata::kernels::cpu;
    // Clause 3: the blob's internal offsets are compile-time constants, so a mismatched geometry does not
    // produce a wrong answer - it produces a walk off the end of the blob into the next expert's bytes, which
    // is finite and plausible.  Refuse, name the number, and let the driver report it.
    if (n_embd != H) {
        d.failed = true;
        d.fail = "the expert kernel is compiled for a 2560-wide activation";
        d.fail_layer = d.layers;
        return;
    }
    if (expert_layout().native) {
        // plan v0.3 P6: a native pack runs its experts in verify windows only (the driver guarantees it)
        d.failed = true;
        d.fail = "the single-token expert path does not take a native (IQ) pack";
        d.fail_layer = d.layers;
        return;
    }
    if (k > (int64_t) d.jobs.size()) d.jobs.resize((size_t) k);

    d.src->begin_layer(d.layers, ids, k);

    // Clause 1: rebuilt from `x_f` on EVERY call.  `x_f` is mapped pinned memory whose address never changes,
    // so anything cached against it would be layer 0's activation reused 48 times.
    act_quant_q8_1(x_f, H, d.act);

    const bool graph_hits = d.host_res != nullptr;
    const bool use_hits = graph_hits || (d.hits_ready() && d.decided);
    int64_t njobs = 0;

    uint8_t remote_owned_slot[32] = {};
    bool reduce_active = false;
    if (d.remote_count > 0) {
        int32_t kind[32];
        if (k > 32) {
            d.failed = true; d.fail = "remote experts: routing width exceeds 32"; return;
        }
        for (int64_t i = 0; i < k; ++i)
            kind[i] = ids[i] == -1 ? -2 : (use_hits && ids[i] >= 0 && ids[i] < d.n_expert && (graph_hits
                ? d.host_res[(size_t) d.layers * (size_t) d.n_expert + (size_t) ids[i]] >= 0
                : d.is_hit[(size_t) i] != 0) ? 0 : -1);
        const float* const reduce_w = (d.helper_tok_out != nullptr && weights != nullptr) ? weights : nullptr;
        static thread_local std::string remote_error;
        for (int r = 0; r < d.remote_count; ++r) {
            if (!d.remote[r]->begin(d.layers, x_f, ids, 1, k, kind, d.host_res, remote_error, reduce_w)) {
                d.failed = true; d.fail = remote_error.c_str(); d.fail_layer = d.layers; return;
            }
            if (d.remote[r]->reduce_mode()) reduce_active = true;
            for (int64_t i = 0; i < k; ++i) {
                if (d.remote[r]->owns(i)) {
                    remote_owned_slot[(size_t) i] = 1;
                    kind[(size_t) i] = 2;   // exclude from subsequent helpers
                }
            }
        }
    }

    for (int64_t i = 0; i < k; ++i) {
        const int64_t e = ids[i];
        if (e == -1) {   // CED-MoE deferred sentinel: 0 blob read, 0 CPU compute
            std::memset(out + (size_t) i * (size_t) n_embd, 0, (size_t) n_embd * sizeof(float));
            ++d.tail_skipped;
            continue;
        }
        if (e < 0 || e >= d.n_expert) {
            d.failed = true;
            d.fail = "a routed expert id is out of range";
            d.fail_layer = d.layers;
            d.fail_expert = e;
            return;
        }
        // A hit's row was zeroed by `Launch` and belongs to the GPU; the pool must not touch it.
        if (use_hits && (graph_hits ? d.host_res[(size_t) d.layers * (size_t) d.n_expert + (size_t) e] >= 0
                                    : d.is_hit[(size_t) i] != 0)) {
            if (graph_hits) ++d.cache_hits;
            std::memset(out + (size_t) i * (size_t) n_embd, 0, (size_t) n_embd * sizeof(float));
            continue;
        }
        if (graph_hits) ++d.cache_refused;   // token graph: a miss (nothing is admitted during a token)

        if (i < 32 && remote_owned_slot[(size_t) i] != 0) {
            std::memset(out + (size_t) i * (size_t) n_embd, 0, (size_t) n_embd * sizeof(float));
            continue;
        }

        const uint8_t* b = d.src->blob(d.layers, e);
        if (b == nullptr) {
            // The one failure the loop cannot see.  Leaving `out` at its previous contents would feed the NEXT
            // layer a stale expert vector, which `moe_combine` would weight and add - the token would still be
            // finite and would still be wrong, 48 layers deep.
            d.failed = true;
            d.fail = "the expert source could not produce a blob";
            d.fail_layer = d.layers;
            d.fail_expert = e;
            ++d.missing;
            return;
        }

        // `njobs` indexes the JOB ARRAY and `i` indexes the OUTPUT - they are the same only when nothing is a
        // hit, and using one for the other is how a hit's row would get two experts summed into it.
        ExpertJob& j = d.jobs[(size_t) njobs++];
        j.blob = b;
        j.act = &d.act;             // SHARED across the batch: one conversion serves all ten experts
        j.out = out + (size_t) i * (size_t) n_embd;
        j.weight = 1.0f;            // clause 2: a diagnostic field, NOT the router weight
        j.slot = (int) i;
    }

    // Plan v0.3 P4: rows of every expert across all threads (bitwise the same as `run`).
    if (d.split_rows) d.pool->run_split(d.jobs.data(), (int) njobs);
    else d.pool->run(d.jobs.data(), (int) njobs);
    d.helper_reduce_active = reduce_active;
    if (d.remote_count > 0) {
        static thread_local std::string remote_error;
        if (reduce_active && d.helper_tok_out != nullptr) {
            int order[3] = {0, 1, 2};
            std::string pci[3];
            for (int r = 0; r < d.remote_count; ++r) {
                const int dev = d.remote[r]->device();
                pci[r] = dev >= 0 ? device_info(dev).pci : std::string();
            }
            std::sort(order, order + d.remote_count, [&](int a, int b) {
                if (pci[a] != pci[b]) return pci[a] < pci[b];
                const int da = d.remote[a]->device(), db = d.remote[b]->device();
                return da != db ? da < db : a < b;
            });
            bool acc = false;
            for (int idx = 0; idx < d.remote_count; ++idx) {
                const int r = order[idx];
                if (d.remote[r]->reduce_mode()) {
                    if (!d.remote[r]->finish_reduced(d.helper_tok_out, acc, remote_error)) {
                        d.failed = true; d.fail = remote_error.c_str(); d.fail_layer = d.layers; return;
                    }
                    acc = true;
                } else if (!d.remote[r]->finish(out, remote_error)) {
                    d.failed = true; d.fail = remote_error.c_str(); d.fail_layer = d.layers; return;
                }
            }
        } else {
            for (int r = 0; r < d.remote_count; ++r)
                if (!d.remote[r]->finish(out, remote_error)) {
                    d.failed = true; d.fail = remote_error.c_str(); d.fail_layer = d.layers; return;
                }
        }
    }
    ++d.layers;
    d.experts += k;
}

namespace {
// the verify window's per-entry tables in `expert_pool_dispatch_multi` (`kind`, `distinct`, `first_of`) are fixed
// arrays of this many entries: a window's rows (kWindowMaxT) of the model's 10 routed experts must fit, and a larger k
// is refused at run time rather than written past them (upstream 64cfe3c; 256 for the 16-row window, 9d3c8c366)
constexpr int64_t kMaxWindowEntries = 256;
static_assert((int64_t) strata::kernels::kWindowMaxT * 10 <= kMaxWindowEntries,
              "a verify window's entries overflow the tables");
}  // namespace

namespace {
// The CPU side's calibration calls: up to 8 experts a call, taken in turn from 64 of one layer that are in RAM
// (pinned: blob() reads no file) and not in VRAM, one token each, in the layer's native format.  64 experts are past
// any CPU cache (8 were not: their calls ran 3x faster than a decode's), so the calls read memory as a decode does.
// `layer` < 0 picks the first such layer.
struct CpuCalJobs {
    static constexpr int kCall = 8, kRing = 64;
    strata::kernels::cpu::NativeFmt f{};
    std::vector<float> x, out;
    strata::kernels::cpu::NativeAct act;
    const uint8_t* ring[kRing] = {};
    const strata::kernels::cpu::NativeFmt* formats[kRing] = {};
    int cursor = 0;
    strata::kernels::cpu::ExpertJobMulti jobs[kCall];
    void next(int k) {   // the next k experts of the ring into jobs[0, k)
        for (int j = 0; j < k; ++j) {
            jobs[j].blob = ring[cursor];
            jobs[j].fmt = formats[cursor];
            cursor = (cursor + 1) % kRing;
        }
    }
};
// one token's activation for every job of a call, in the layer's format `f`
void cpu_cal_token(CpuCalJobs& cj, const strata::kernels::cpu::NativeFmt& f) {
    using namespace strata::kernels::cpu;
    cj.f = f;
    const int64_t H = cj.f.n_embd;
    cj.x.assign((size_t) H, 0.0f);
    cj.out.assign((size_t) CpuCalJobs::kCall * (size_t) H, 0.0f);
    for (int64_t i = 0; i < H; ++i) cj.x[(size_t) i] = 0.01f * (float) ((i * 37) % 101 - 50);
    native_quant_act(cj.f, cj.x.data(), cj.act.bytes);
    for (int j = 0; j < CpuCalJobs::kCall; ++j) {
        cj.jobs[j] = ExpertJobMulti{};
        cj.jobs[j].nt = 1;
        cj.jobs[j].nact[0] = cj.act.bytes;
        cj.jobs[j].out[0] = cj.out.data() + (size_t) j * (size_t) H;
    }
}
bool cpu_cal_jobs(ExpertDispatch& d, int64_t n_layers, int64_t& layer, CpuCalJobs& cj, std::string& why) {
    using namespace strata::kernels::cpu;
    const ExpertLayout& lay = expert_layout();
    if (!lay.native) { why = "not a native pack"; return false; }
    if (d.pool == nullptr || d.src == nullptr || d.host_res == nullptr) { why = "no CPU pool or residency table"; return false; }
    const int64_t l0 = layer >= 0 ? layer : 0, l1 = layer >= 0 ? layer + 1 : n_layers;
    layer = -1;
    for (int64_t l = l0; l < l1 && layer < 0; ++l) {
        int n = 0;
        for (int64_t e = 0; e < d.n_expert && n < CpuCalJobs::kRing; ++e)
            if (d.host_res[(size_t) l * (size_t) d.n_expert + (size_t) e] < 0 && d.src->pinned(l, e)) {
                const uint8_t* b = d.src->blob(l, e);
                if (b != nullptr) {
                    cj.ring[n] = b;
                    cj.formats[n] = lay.mixed() ? &lay.format(l, e) : nullptr;
                    ++n;
                }
            }
        if (n == CpuCalJobs::kRing) layer = l;
    }
    if (layer < 0) { why = "no layer has 64 experts in RAM outside VRAM"; return false; }
    cpu_cal_token(cj, lay.fmt[(size_t) layer]);
    return true;
}
// 1 and 8 of cj's experts a call on `pool`: the first call's time and each further expert's
bool cpu_cal_time(strata::kernels::cpu::ExpertPool& pool, CpuCalJobs& cj, double& c0, double& c, std::string& why) {
    constexpr int kCall = CpuCalJobs::kCall;
    // three rounds, each after 100 ms of calls that keep the clocks up (an idle CPU takes tens of ms to raise them; a
    // decode keeps them up): 1 and 8 experts a call in turns, 32 calls each, the median; the lowest round.  One round's
    // mean read an expert 4-8x slow in 2 of 32 starts on the RX 9060 XT's machine (0.18 and 0.39 against 0.05 ms, the
    // same beside the link: the whole round slow), and the split then sent the missed experts over PCIe for most of a
    // 256-token decode
    const auto now = [] { return std::chrono::steady_clock::now(); };
    double ms[2] = {1e30, 1e30};
    for (int round = 0; round < 3; ++round) {
        for (const auto t0 = now(); now() - t0 < std::chrono::milliseconds(100);) {
            cj.next(kCall);
            pool.run_split_multi_native(cj.f, cj.jobs, kCall);
        }
        double one[2][32];
        for (int rep = 0; rep < 32; ++rep)
            for (int w = 0; w < 2; ++w) {
                const int k = w == 0 ? 1 : kCall;
                cj.next(k);
                const auto t0 = now();
                pool.run_split_multi_native(cj.f, cj.jobs, k);
                one[w][rep] = std::chrono::duration<double, std::milli>(now() - t0).count();
            }
        for (int w = 0; w < 2; ++w) {
            std::nth_element(one[w], one[w] + 16, one[w] + 32);
            ms[w] = std::min(ms[w], one[w][16]);
        }
    }
    c = (ms[1] - ms[0]) / (kCall - 1);
    c0 = std::max(0.0, ms[0] - c);
    if (!(c > 0.0)) { why = "the CPU times did not grow with the experts"; return false; }
    return true;
}
}  // namespace

bool measure_cpu_expert_ms(ExpertDispatch& d, int64_t n_layers, double& c0, double& c, int64_t& layer, std::string& why) {
    CpuCalJobs cj;
    if (!cpu_cal_jobs(d, n_layers, layer, cj, why)) return false;
    return cpu_cal_time(*d.pool, cj, c0, c, why);
}

bool measure_cpu_expert_ms_unloaded(strata::kernels::cpu::ExpertPool& pool, int64_t layer, double& c, double& bytes,
                                    std::string& why) {
    using namespace strata::kernels::cpu;
    const ExpertLayout& lay = expert_layout();
    if (!lay.native || layer < 0 || layer >= (int64_t) lay.fmt.size() || lay.n_expert <= 0) {
        why = "not a native pack";
        return false;
    }
    // 64 stand-ins, as many as the loaded measurement takes from the layer (past the CPU's caches together): the
    // layer's first experts' formats and sizes with arbitrary bytes, written so that every page is its own, and a
    // cache line more than each takes
    CpuCalJobs cj;
    std::vector<std::vector<uint64_t>> blobs((size_t) CpuCalJobs::kRing);
    uint64_t x = 0x9e3779b97f4a7c15ull;
    bytes = 0.0;
    for (int n = 0; n < CpuCalJobs::kRing; ++n) {
        const int64_t e = n % lay.n_expert;
        const uint64_t b = lay.blob_bytes(layer, e);
        blobs[(size_t) n].resize((size_t) (b + 64 + 7) / 8);
        for (uint64_t& v : blobs[(size_t) n]) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; v = x; }
        cj.ring[n] = reinterpret_cast<const uint8_t*>(blobs[(size_t) n].data());
        cj.formats[n] = lay.mixed() ? &lay.format(layer, e) : nullptr;
        bytes += (double) b / CpuCalJobs::kRing;
    }
    cpu_cal_token(cj, lay.fmt[(size_t) layer]);
    double c0 = 0.0;
    return cpu_cal_time(pool, cj, c0, c, why);
}

bool measure_cpu_expert_one_ms(ExpertDispatch& d, int64_t n_layers, double& c, int64_t& layer, std::string& why) {
    CpuCalJobs cj;
    if (!cpu_cal_jobs(d, n_layers, layer, cj, why)) return false;
    const auto now = [] { return std::chrono::steady_clock::now(); };
    // 30 ms of calls keep the clocks up (an idle CPU takes tens of ms to raise them); then 32 calls of one expert, the
    // median - the decode's own calls, one expert at a time, as a miss is
    for (const auto t0 = now(); now() - t0 < std::chrono::milliseconds(30);) {
        cj.next(1);
        d.pool->run_split_multi_native(cj.f, cj.jobs, 1);
    }
    double one[32];
    for (int rep = 0; rep < 32; ++rep) {
        cj.next(1);
        const auto t0 = now();
        d.pool->run_split_multi_native(cj.f, cj.jobs, 1);
        one[rep] = std::chrono::duration<double, std::milli>(now() - t0).count();
    }
    std::nth_element(one, one + 16, one + 32);
    c = one[16];
    if (!(c > 0.0)) { why = "the CPU's one-expert calls took no time"; return false; }
    return true;
}

bool ExpertDispatch::fetch_can(int64_t layer) const {
    return fetch_admit > 0 && res_mut != nullptr && !usage.empty() && plan != nullptr && plan->dst2 != nullptr &&
           plan->pcie_mode == 2 && src != nullptr && src->pcie_layer(layer) && remote_count == 0 &&
           configured_helper_count == 0 &&
           cache_base != nullptr && (cache_blob > 0 || cache_slot_off != nullptr) &&
           !strata::kernels::cpu::expert_layout().mixed();
}

int pcie_split_m(const PcieSplitTimes& t, bool overlap, int f, int h) {
    if (f <= 0) return 0;
    const double hits = h > 0 ? t.q0 + t.q * h : 0.0;
    auto cost = [&](int m) {
        const int k = f - m;
        const bool both = m > 0 && k > 0;
        const double fetch = m > 0 ? (both ? t.pb0 + t.pb * m : t.p0 + t.p * m) : 0.0;
        const double after = m > 0 ? (h > 0 ? t.q * m : t.q0 + t.q * m) : 0.0;   // the fetched experts' compute
        const double gpu = (overlap ? std::max(hits, fetch) : hits + fetch) + after;
        const double cpu = k > 0 ? (both ? t.cb0 + t.cb * k : t.c0 + t.c * k) : 0.0;
        return std::max(gpu, cpu);
    };
    const double all_cpu = cost(0);
    double best = all_cpu;
    int pick = 0;
    for (int m = 1; m <= f; ++m)
        if (const double c = cost(m); c < best) { best = c; pick = m; }
    return best <= 0.9 * all_cpu ? pick : 0;
}

namespace {
// The split's CPU times come from start-up calls of one token an expert, alone on the pool.  A decode's calls ran
// slower than those times gave: 1.7x on the RX 9060 XT (0.049 against ~0.085 ms an expert; decode 41 tok/s against
// upstream's 45 at a fixed share), and 3.5x beside a busy host, where the split gave the CPU nearly every missed expert
// (26 against 40 tok/s).  The decode's own pool calls are set against the times the split read for them, and the CPU's
// times are scaled by the ratio when it is off by more than 15%: after 512 calls with experts on the CPU, then 1,024 and
// 2,048 more, three updates at most (as upstream's PcieAuto refines its share), by up to 8x an update (4x left a
// start-up reading 8x slow at 2x after the first update).  STRATA_PCIE_SPLIT_REFINE=0: the start-up times stay.
void refine_split(ExpertDispatch& d, bool both, int experts, double ms) {
    static const bool on = [] {
        const char* v = strata::env_get("PCIE_SPLIT_REFINE");
        return v == nullptr || std::strtol(v, nullptr, 10) != 0;
    }();
    ExpertDispatch::SplitRefine& r = d.split_refine;
    if (!on || r.updates >= 3) return;
    PcieSplitTimes& t = *d.pcie_split;
    r.ms += ms;
    r.ms_model += both ? t.cb0 + t.cb * experts : t.c0 + t.c * experts;
    ++r.calls;
    r.experts += experts;
    if (r.calls < (int64_t) 512 << r.updates || r.experts < 300) return;
    const double ratio = r.ms_model > 0.0 ? r.ms / r.ms_model : 1.0;
    ++r.updates;
    r = ExpertDispatch::SplitRefine{0.0, 0.0, 0, 0, r.updates};
    if (!(ratio > 0.0) || (ratio >= 1.0 / 1.15 && ratio <= 1.15)) return;
    const double f = std::min(2.5, std::max(0.25, ratio));
    t.c0 *= f;
    t.c *= f;
    t.cb0 *= f;
    t.cb *= f;
    std::fprintf(stderr, "xestrata: PCIe split: the decode's CPU pool calls took %.2fx the start-up times; an expert on "
                         "the CPU is now %.3f ms (%.3f beside the link), update %d of 3\n", ratio, t.c, t.cb, r.updates);
}

// STRATA_ROUTE_TAIL_SKIP: the rank from which a missed expert that every token of the window routes that low is
// skipped (upstream b4e3407b).  Unset or "auto" is 0 here until the serve start-up (generate.cpp) activates
// kAutoTailSkipRank + kAutoTailSkipPolicy where the rule allows; "0" or "off" leaves it off; "1".."9" sets that rank.
std::atomic<int> g_tail_skip_rank{-1};   // -1: not resolved yet
std::mutex g_tail_policy_mu;
TailSkipPolicy g_tail_policy;
}  // namespace
int tail_skip_rank() {
    int r = g_tail_skip_rank.load(std::memory_order_relaxed);
    if (r < 0) {
        const char* v = strata::env_get("ROUTE_TAIL_SKIP");
        r = v != nullptr ? (int) std::strtol(v, nullptr, 10) : 0;
        r = r > 0 && r < 10 ? r : 0;
        g_tail_skip_rank.store(r, std::memory_order_relaxed);
    }
    return r;
}
void set_tail_skip_rank(int r) { g_tail_skip_rank.store(r > 0 && r < 10 ? r : 0, std::memory_order_relaxed); }
TailSkipPolicy tail_skip_policy() {
    std::lock_guard<std::mutex> lock(g_tail_policy_mu);
    return g_tail_policy;
}
void set_tail_skip_policy(const TailSkipPolicy& p) {
    std::lock_guard<std::mutex> lock(g_tail_policy_mu);
    g_tail_policy = p;
}
bool tail_skip_auto() {
    const char* v = strata::env_get("ROUTE_TAIL_SKIP");
    return v == nullptr || v[0] == '\0' || std::strcmp(v, "auto") == 0;
}

void expert_pool_count(ExpertDispatch& d, const int32_t* ids, int64_t n_tok, int64_t k) {
    if (!d.usage.empty() && d.usage_by_window && !d.route_rec.empty() && d.layers < d.route_rec_layers &&
        n_tok <= d.route_rec_t) {
        int32_t* rec = d.route_rec.data() + (size_t) d.layers * (size_t) (d.route_rec_t * k);
        std::copy(ids, ids + n_tok * k, rec);
    } else if (!d.usage.empty() && (!d.usage_by_window || !d.route_rec.empty())) {
        for (int64_t i = 0; i < n_tok * k; ++i)
            if (ids[i] >= 0 && ids[i] < d.n_expert) d.usage[(size_t) d.layers * (size_t) d.n_expert + (size_t) ids[i]] += 1.0f;
    }
}

// ---- latent MoE: the CPU share's expert arithmetic (Edge0).  The window's D stage ran on the GPU; its rows
// (f32 and their Q8_0 image) are in mapped memory behind the xlseq doorbell.  Per CPU entry: the A blob on the
// pool's native row phases (the activation is the D row of the entry's token and group), then h's q8_1 image.
// The U either goes to the GPU (the hq rows into the mapped out buffer, XESTRATA_LATENT_U_GPU) or runs here on
// the pool's workers.  Written after edge0-strata's latent_cpu_run, without its diagnostics.
static void latent_cpu_run(ExpertDispatch& d, const int32_t* ids, int64_t n_tok, int64_t k, const int32_t* kind,
                           float* out) {
    using namespace strata::kernels::cpu;
    const int64_t l = d.layers;
    const NativeFmt& f = expert_layout().fmt[(size_t) l];
    const int64_t ELL = d.lat_ELL, H = d.lat_H;
    const int G = d.lat_G, E = d.lat_E;
    const int32_t* labels = d.lat_labels + (size_t) l * (size_t) E;
    const size_t hq_row = (size_t) (ELL / 32) * 36;
    static thread_local std::vector<int64_t> ent_i;
    static thread_local std::vector<int> ent_t, ent_e, ent_g;
    ent_i.clear(); ent_t.clear(); ent_e.clear(); ent_g.clear();
    for (int64_t i = 0; i < n_tok * k; ++i) {
        if (kind[i] != -1) continue;
        const int32_t e = ids[i];
        if (e < 0 || e >= E) {
            d.failed = true; d.fail = "a routed expert id is out of range"; d.fail_layer = l; d.fail_expert = e;
            return;
        }
        const int g = labels[e];
        if (g < 0 || g >= G) {
            d.failed = true; d.fail = "latent: a bad group label"; d.fail_layer = l; d.fail_expert = e;
            return;
        }
        ent_i.push_back(i); ent_t.push_back((int) (i / k)); ent_e.push_back(e); ent_g.push_back(g);
    }
    if (ent_t.empty()) return;
    if (d.lat_xlseq != nullptr) {   // the D stage's doorbell: layer l's rows are in when it reaches l + 1
        const uint32_t want = (uint32_t) (l + 1);
        const auto t0 = std::chrono::steady_clock::now();
        while (*(volatile const uint32_t*) d.lat_xlseq < want) {
            if (std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() > 20000.0) {
                d.failed = true; d.fail = "latent CPU share: the D rows never arrived for this layer";
                d.fail_layer = l;
                return;
            }
            std::this_thread::yield();
        }
        std::atomic_thread_fence(std::memory_order_seq_cst);
    }
    const float* xl = d.lat_xl;
    if (xl == nullptr) {
        d.failed = true; d.fail = "latent CPU share: no D result for this window"; d.fail_layer = l;
        return;
    }
    // the activations: the GPU-made Q8_0 rows where the layer's own activation format is Q8_0; a Q3_K layer
    // reads Q8_K (292 B a 256), which the host quantizes from the f32 rows - the GPU rows are Q8_0 only, and
    // misreading them would bleed the row stride into the next row
    NativeFmt f_nr = f;
    f_nr.had_gu = false;   // no rotation: the D output is the blob's own basis
    const size_t act_row = f.act_bytes;
    const size_t act_q8_0_row = (size_t) (ELL / 32) * 34;
    const bool act_gpu = d.lat_act0 != nullptr && act_row == act_q8_0_row;
    static thread_local std::vector<uint8_t> act;
    act.assign(ent_t.size() * act_row, 0);
    if (act_gpu) {
        for (size_t j = 0; j < ent_t.size(); ++j)
            std::memcpy(act.data() + j * act_row,
                        d.lat_act0 + (((size_t) ent_t[j] + (size_t) d.lat_tb) * G + ent_g[j]) * act_row, act_row);
    } else {
        for (size_t j = 0; j < ent_t.size(); ++j)
            native_quant_act(f_nr, xl + (((size_t) ent_t[j] + (size_t) d.lat_tb) * G + ent_g[j]) * ELL,
                             act.data() + j * act_row);
    }
    // A: one job per expert, its entries together, on the pool's native row phases
    static thread_local std::vector<float> lh;
    static thread_local std::vector<ExpertJobMulti> jobs;
    static thread_local std::vector<char> taken;
    lh.assign(ent_t.size() * (size_t) ELL, 0.f);
    jobs.clear();
    taken.assign(ent_t.size(), 0);
    for (size_t i0 = 0; i0 < ent_t.size(); ++i0) {
        if (taken[i0]) continue;
        const int e = ent_e[i0];
        ExpertJobMulti jb{};
        jb.blob = d.src->blob(l, e);
        if (jb.blob == nullptr) {
            d.failed = true; d.fail = "the expert source could not produce a blob"; d.fail_layer = l;
            d.fail_expert = e; ++d.missing;
            return;
        }
        for (size_t i = i0; i < ent_t.size() && jb.nt < MAXT; ++i) {
            if (taken[i] || ent_e[i] != e) continue;
            taken[i] = 1;
            jb.nact[jb.nt] = act.data() + i * act_row;
            jb.out[jb.nt] = lh.data() + i * (size_t) ELL;
            ++jb.nt;
        }
        jobs.push_back(jb);
    }
    d.pool->run_split_multi_native(f_nr, jobs.data(), (int) jobs.size());
    // h -> q8_1 (the engine's rule, the same bits the GPU's quantize_q8_1 (Canon) writes)
    static thread_local std::vector<uint8_t> hq;
    hq.resize(ent_t.size() * hq_row);
    for (size_t j = 0; j < ent_t.size(); ++j)
        latent_quant_q8_1_rows(lh.data() + j * (size_t) ELL, 1, ELL, hq.data() + j * hq_row);
    if (d.lat_u_gpu) {
        // the GPU computes U from these rows: the mapped out buffer holds them in routing order; a skipped
        // entry's row is zero (its U product is zero), the GPU's own rows' hq is not read
        uint8_t* lhq = reinterpret_cast<uint8_t*>(out);
        std::memset(lhq, 0, (size_t) n_tok * k * hq_row);
        for (size_t j = 0; j < ent_t.size(); ++j)
            std::memcpy(lhq + (size_t) ent_i[j] * hq_row, hq.data() + j * hq_row, hq_row);
        d.multi_entries += (int64_t) ent_t.size();
        return;
    }
    // U on the pool's workers: one entry a task, its group's H rows against its q8_1 row of h
    if (d.lat_dense == nullptr) {
        d.failed = true; d.fail = "latent CPU share: no D/U file for the CPU U"; d.fail_layer = l;
        return;
    }
    const uint8_t* U = d.lat_dense->u(l);
    const size_t u_row = d.lat_dense->u_row_bytes();
    const int fmt = d.lat_fmt;
    // the pool's workers run the tasks below: they read this thread's rows through pointers, not by the
    // thread_local names (a worker's own vectors are empty: U on the CPU crashed on SIGSEGV, RX 9060 XT 2026-11-16)
    const int* const g_of = ent_g.data();
    const int64_t* const i_of = ent_i.data();
    const uint8_t* const hq_rows = hq.data();
    if (fmt == 8) {
        // Q8_0 U rides the existing Q8_0 row product (q80_256_rows: AVX2, AVX-VNNI by cpu_avxvnni_ok), h as Q8_0
        const size_t q8_row = (size_t) (ELL / 32) * 34;
        static thread_local std::vector<uint8_t> hq8;
        hq8.resize(ent_t.size() * q8_row);
        for (size_t j = 0; j < ent_t.size(); ++j)
            native_quant_q8_0(lh.data() + j * (size_t) ELL, hq8.data() + j * q8_row, ELL);
        const uint8_t* const hq8_rows = hq8.data();
        d.pool->run((int) ent_t.size(), [&](int j) {
            const void* act[1] = {hq8_rows + (size_t) j * q8_row};
            float* o[1] = {out + (size_t) i_of[j] * H};
            q80_256_rows(U + (size_t) g_of[j] * H * u_row, u_row, (int) H, act, 1, o, 0, (int) H);
        });
    } else {
        // Q4_0 U: the existing CPU row family has no Q4_0 product, so the latent kernel (AVX2/VNNI/AVX-512 VNNI)
        d.pool->run((int) ent_t.size(), [&](int j) {
            latent_u_row(U + (size_t) g_of[j] * H * u_row, (int) H, (int) ELL, fmt, hq_rows + (size_t) j * hq_row,
                         out + (size_t) i_of[j] * H);
        });
    }
    d.multi_entries += (int64_t) ent_t.size();
}

void expert_pool_dispatch_multi(ExpertDispatch& d, const float* x_f, const int32_t* ids, int64_t n_tok, int64_t k,
                                float* out) {
    using namespace strata::kernels::cpu;
    auto fail_dispatch = [&](const char* msg, int64_t expert = -1) {
        d.failed = true;
        d.fail = msg;
        d.fail_layer = d.layers;
        if (expert >= 0) d.fail_expert = expert;
        if (d.plan != nullptr && d.plan->pool_failed != nullptr) {
            *d.plan->pool_failed = true;
            if (d.plan->pool_fail != nullptr) *d.plan->pool_fail = msg;
        }
    };
    if (d.failed) {
        if (d.plan != nullptr && d.plan->pool_failed != nullptr) {
            *d.plan->pool_failed = true;
            if (d.plan->pool_fail != nullptr) *d.plan->pool_fail = d.fail;
        }
        return;
    }
    d.helper_reduce_active = false;
    // (a window of more than MAXT tokens: an expert's tokens go to jobs of at most MAXT, as the CPU kernels take)
    if (n_tok < 1 || n_tok > strata::kernels::kWindowMaxT) {
        fail_dispatch("a verify window has more tokens than the expert pool takes");
        return;
    }
    if (k < 1 || k > kMaxWindowEntries / n_tok) {
        fail_dispatch("a verify window routes more entries than the expert pool's window tables hold");
        return;
    }
    if (d.lookahead) d.lookahead->submit(d.layers, x_f, n_tok, d.host_res);
    if ((int64_t) d.act_multi.size() < n_tok) d.act_multi.resize((size_t) std::max<int64_t>(MAXT, n_tok));
    const ExpertLayout& lay = expert_layout();
    const bool native = lay.native;
    // the activation width: a native layer's own (models other than Qwen3.8), else the S2 kernels' compiled H
    const int64_t W = native ? lay.fmt[(size_t) d.layers].n_embd : (int64_t) H;
    float* const h_tok_out = d.helper_tok_out != nullptr
                                 ? d.helper_tok_out
                                 : (d.plan != nullptr ? d.plan->helper_tok_out : nullptr);
    if (h_tok_out != nullptr && W > 0) {
        std::memset(h_tok_out, 0, (size_t) n_tok * (size_t) W * sizeof(float));
    }
    if (native && d.nact_multi.size() < (size_t) std::max<int64_t>(MAXT, n_tok))
        d.nact_multi.resize((size_t) std::max<int64_t>(MAXT, n_tok));
    if (d.job_of.size() != (size_t) d.n_expert) d.job_of.assign((size_t) d.n_expert, (int16_t) -1);
    if (d.jobs_multi.size() < (size_t) (n_tok * k)) d.jobs_multi.resize((size_t) (std::max<int64_t>(MAXT, n_tok) * k));
    static const bool ptrace = strata::env_get("POOL_TRACE") != nullptr;
    auto pt = [&](const char* what, long long a = -1) {
        if (ptrace) { std::fprintf(stderr, "pool trace: layer %lld %s %lld\n", (long long) d.layers, what, a); std::fflush(stderr); }
    };
    const auto c0 = std::chrono::steady_clock::now();
    pt("begin");
    const FileExpertSource::DecodeScope decode_scope;   // the file tier's decode gate: this thread reads for the decode
    // zero-copy (upstream 149, STRATA_COLD_OVERLAP=4): unset, on where the source's Linux file-tier defaults apply
    static const int cold_env = [] {
        const char* v = strata::env_get("COLD_OVERLAP");
        return v == nullptr || v[0] == '\0' ? -1 : (std::strtol(v, nullptr, 10) == 4 ? 4 : 0);
    }();
    d.cold_mode = cold_env >= 0 ? cold_env : (d.src->linux_file_defaults() ? 4 : 0);
    d.src->begin_layer(d.layers, ids, n_tok * k);
    pt("begun");
    expert_pool_count(d, ids, n_tok, k);
    // ---- plan v0.3 P6: the GPU's share, decided and published FIRST so the GPU starts while the CPU works.
    // Distinct experts in routing order; resident ones and the last pcie_num/256 of the missed ones go to the GPU.
    const int64_t n = n_tok * k;
    int32_t kind[kMaxWindowEntries];       // per entry: -1 CPU, 0 VRAM, 1 PCIe, 2 a helper GPU, -2 skipped
    uint8_t remote_owned_slot[kMaxWindowEntries];
    std::fill_n(kind, kMaxWindowEntries, -1);
    std::fill_n(remote_owned_slot, kMaxWindowEntries, (uint8_t) 0);
    bool reduce_active = false;
    const float* const reduce_w = (h_tok_out != nullptr && d.route_w != nullptr) ? d.route_w : nullptr;
    int split_m = -1;                      // the measured split's PCIe count for this layer (-1: no split)
    if (d.plan != nullptr && n <= kMaxWindowEntries && n <= d.plan->cap) {
        int64_t distinct[kMaxWindowEntries], first_of[kMaxWindowEntries];
        int nd = 0, nmiss = 0;
        // a helper GPU (RemoteExperts) holding the expert computes it in its own VRAM once begin() claims the row: like
        // the peer tier's, such an expert is no miss of this plan and never part of the PCIe share, which would read it
        // over the primary's link instead (2x RX 6900 XT, IQ3_S, --remote-expert-opt with the probed share 0.39: ~4
        // helper experts per layer-window moved to PCIe, 59 ms per window against 34 ms)
        auto helper_holds = [&](int32_t e) {
            for (int r = 0; r < d.remote_count; ++r)
                if (d.remote[r]->holds(d.layers, e)) return true;
            return false;
        };
        for (int64_t i = 0; i < n; ++i) {
            if (ids[i] == -1) {   // CED-MoE deferred sentinel: skip GPU/PCIe/CPU
                first_of[i] = -1;
                kind[i] = -2;
                continue;
            }
            first_of[i] = i;
            for (int64_t j = 0; j < i; ++j)
                if (ids[j] == ids[i]) { first_of[i] = first_of[j]; break; }
            if (first_of[i] == i) {
                distinct[nd++] = i;
                const int32_t e = ids[i];
                if (e >= 0 && e < d.n_expert && d.host_res[(size_t) d.layers * (size_t) d.n_expert + (size_t) e] < 0 &&
                    !helper_holds(e)) ++nmiss;
            }
        }
        // STRATA_ROUTE_TAIL_SKIP=R (upstream 65268d99; opt-in, changes the output): a missed expert routed at rank >= R
        // (the smallest weights of the top-k) contributes zero to that token, without renormalisation (the others keep
        // the weight the router gave them); one that EVERY token of the window routes that low is neither copied nor
        // computed.  Less PCIe and CPU work.  Per entry, not per expert: upstream zeroed a token's low-ranked expert
        // only when no other token of the window needed it, so a token's output depended on the window's other rows
        // (window-invariant output, #152).  An expert a helper GPU holds is computed there, as a resident one is on
        // this GPU, and the misses it does not hold are skipped as without it: a helper used to turn the skip off, and
        // the CPU then computed more rows than without the helper (#53: decode 15% slower, 2x RTX 4070 Ti, no P2P).
        const int tail_rank = tail_skip_rank();
        // STRATA_DISK_SKIP_FROM=R (Project Maya's STRATA_GLM_DISK_SKIP_FROM, #109; opt-in, changes the output): the
        // same for a missed expert the RAM copy does not hold either, read from the model file (`transient`), routed at
        // rank >= R by every token of the window: the SSD is not waited for.  Maya also skips such an expert by its
        // route weight; the dispatch has the ids only, so the rank alone here
        static const int disk_rank = [] {
            const char* v = strata::env_get("DISK_SKIP_FROM");
            return v != nullptr ? std::max(0, (int) std::strtol(v, nullptr, 10)) : 0;
        }();
        bool skip_d[kMaxWindowEntries];
        bool entry_skip[kMaxWindowEntries];
        for (int q = 0; q < nd; ++q) skip_d[q] = false;
        for (int64_t i = 0; i < n; ++i) entry_skip[i] = false;
        if ((tail_rank > 0 && tail_rank < k) || (disk_rank > 0 && disk_rank < k)) {
            const TailSkipPolicy pol = tail_skip_policy();
            const bool tail_layer_ok = tail_rank > 0 && tail_rank < k &&
                !(pol.edge_layers > 0 && d.total_layers > (int64_t) 2 * pol.edge_layers &&
                  (d.layers < pol.edge_layers || d.layers >= d.total_layers - pol.edge_layers));
            for (int64_t t = 0; t < n_tok; ++t) {
                float skipped_w = 0.0f;
                for (int64_t r = k - 1; r >= 0; --r) {
                    const int64_t i = t * k + r;
                    const int32_t e = ids[i];
                    if (e < 0 || e >= d.n_expert) continue;
                    if (d.host_res[(size_t) d.layers * (size_t) d.n_expert + (size_t) e] >= 0) continue;   // resident
                    if (helper_holds(e)) continue;
                    const bool disk = disk_rank > 0 && r >= disk_rank && d.src->transient(d.layers, e);
                    bool tail = false;
                    if (tail_layer_ok && r >= tail_rank) {
                        const float w = d.route_w != nullptr ? d.route_w[i] : 0.0f;
                        if ((pol.max_w <= 0.0f || w <= pol.max_w) &&
                            (pol.max_sum <= 0.0f || skipped_w + w <= pol.max_sum)) {
                            tail = true;
                            skipped_w += w;
                        }
                    }
                    if (tail || disk) entry_skip[i] = true;
                }
            }
            for (int q = 0; q < nd; ++q) {
                const int64_t i0 = distinct[q];
                const int32_t e = ids[i0];
                if (e < 0 || e >= d.n_expert) continue;
                if (d.host_res[(size_t) d.layers * (size_t) d.n_expert + (size_t) e] >= 0) continue;
                if (helper_holds(e)) continue;
                bool all_skipped = true;
                for (int64_t i = i0; i < n; ++i)
                    if (first_of[i] == i0 && !entry_skip[i]) { all_skipped = false; break; }
                if (!all_skipped) continue;
                skip_d[q] = true;
                --nmiss;
                ++d.tail_experts;
            }
        }
        // STRATA_FREE_MISSES=1 (measuring only, the output is wrong; after nextsycl's NS_FREE_MISSES): a missed expert
        // is computed on the GPU from the slot of a resident expert of the layer instead of fetched or computed on the
        // CPU, so a run times the decode as if every expert were in VRAM - the bound the CPU / PCIe split works toward
        static const bool free_misses = [] {
            const char* v = strata::env_get("FREE_MISSES");
            return v != nullptr && std::strtol(v, nullptr, 10) != 0;
        }();
        int32_t standin = -1;
        if (free_misses && d.remote_count == 0) {
            for (int32_t e = 0; e < d.n_expert && standin < 0; ++e)
                standin = d.host_res[(size_t) d.layers * (size_t) d.n_expert + (size_t) e];
            if (standin >= 0) nmiss = 0;
        }
        // the layer's RAM can be read over PCIe (its first expert may be in VRAM, outside a RAM copy of the others)
        const bool pcie_ok = d.pcie_num > 0 && d.src->pcie_layer(d.layers);
        // from the times measured at start (pcie_split_m); else the share pcie_num/256
        int m = !pcie_ok ? 0
                : d.pcie_split != nullptr ? pcie_split_m(*d.pcie_split, d.pcie_overlap, nmiss, std::max(0, nd - nmiss))
                                          : (nmiss * d.pcie_num) >> 8;
        // STRATA_PCIE_MIN1 (upstream ab6bce05): the share pcie_num/256 rounds to 0 at 1-2 misses a layer, so the PCIe
        // lane idles on the typical decode step; with two misses or more one goes over PCIe (the last in routing
        // order; only where its blob is pinned, as the fetch below checks).  Not with the measured split, which has
        // its own floor.  0/1 fixes it; unset/auto takes the start's timing (pcie_min1_worth).
        if (pcie_min1_on() && pcie_ok && d.pcie_split == nullptr && m < 1 && nmiss >= 2) m = 1;
        if (pcie_ok && d.pcie_split != nullptr) split_m = m;
        int miss_rank = 0, groups = 0, entries = 0, fetches = 0;
        GpuPlanSink& P = *d.plan;
        const uint8_t* dma_src[64];
        size_t dma_bytes[64];
        int64_t pcie_i0[64];
        // XESTRATA_ADAPT_FETCH: select the layer's hottest misses and copy admission-qualified ones straight into
        // evicted VRAM cache slots (dst2) while computing them on the GPU, avoiding redundant adaptive-tier copies.
        const bool fetch_on = pcie_ok && d.fetch_can(d.layers);
        const float* use = d.usage.empty() ? nullptr : d.usage.data() + (size_t) d.layers * (size_t) d.n_expert;
        const size_t lb = (size_t) d.layers * (size_t) d.n_expert;
        bool pick[kMaxWindowEntries];
        int32_t admit_vic[kMaxWindowEntries];
        if (fetch_on) {
            if (d.fetch_mark.size() != (size_t) d.n_expert) d.fetch_mark.assign((size_t) d.n_expert, 0);
            for (int64_t i = 0; i < n; ++i)
                if (ids[i] >= 0 && ids[i] < d.n_expert) d.fetch_mark[(size_t) ids[i]] = 1;
            int mq[kMaxWindowEntries], nm = 0;
            for (int q = 0; q < nd; ++q) {
                pick[q] = false;
                admit_vic[q] = -1;
                const int32_t e = ids[distinct[q]];
                if (!skip_d[q] && e >= 0 && e < d.n_expert && d.host_res[lb + (size_t) e] < 0 &&
                    d.src->pinned(d.layers, e))
                    mq[nm++] = q;
            }
            std::stable_sort(mq, mq + nm, [&](int a, int b) { return use[ids[distinct[a]]] > use[ids[distinct[b]]]; });
            const int cap_a = std::min<int>({d.fetch_admit_cap, nm, (int) P.staging_cap, 64});
            int32_t vic[64];
            int nv = 0;
            if (cap_a > 0) {
                for (int32_t e = 0; e < (int32_t) d.n_expert; ++e) {
                    if (d.res_mut[lb + (size_t) e] < 0 || d.fetch_mark[(size_t) e] != 0) continue;
                    if (nv < cap_a) vic[nv++] = e;
                    else if (use[e] < use[vic[nv - 1]]) vic[nv - 1] = e;
                    else continue;
                    for (int j = nv - 1; j > 0 && use[vic[j]] < use[vic[j - 1]]; --j) std::swap(vic[j], vic[j - 1]);
                }
            }
            int admit_n = 0;
            for (int j = 0; j < cap_a && j < nv; ++j) {
                const int q = mq[j];
                const int32_t e = ids[distinct[q]], v = vic[j];
                if (use[e] < d.fetch_min || use[e] < use[v] + d.fetch_margin) break;
                admit_vic[q] = v;
                ++admit_n;
            }
            const int m_eff = std::max(m, admit_n);
            for (int j = 0; j < m_eff && j < nm; ++j) pick[mq[j]] = true;
            for (int64_t i = 0; i < n; ++i)
                if (ids[i] >= 0 && ids[i] < d.n_expert) d.fetch_mark[(size_t) ids[i]] = 0;
            if ((size_t) d.layers < d.fetch_avail.size()) d.fetch_avail[(size_t) d.layers] = 1;
        }
        int32_t pcie_vic[64];
        for (int q = 0; q < nd; ++q) {
            const int64_t i0 = distinct[q];
            const int32_t e = ids[i0];
            if (skip_d[q]) {                       // STRATA_ROUTE_TAIL_SKIP: neither copied nor computed
                for (int64_t i = i0; i < n; ++i)
                    if (first_of[i] == i0) kind[i] = -2;
                continue;
            }
            int kd = -1;
            unsigned long long ptr = 0;
            if (e >= 0 && e < d.n_expert) {
                int32_t slot = d.host_res[(size_t) d.layers * (size_t) d.n_expert + (size_t) e];
                if (slot < 0) slot = standin;   // STRATA_FREE_MISSES
                if (slot >= 0) {
                    kd = 0;
                    ptr = (unsigned long long) (d.cache_base + (d.cache_slot_off ? (size_t) d.cache_slot_off[slot]
                                                                                 : (size_t) slot * (size_t) d.cache_blob));
                } else if (helper_holds(e)) {
                    // left to the helper: kind -1 until RemoteExperts::begin() claims the row (see above)
                } else if (d.fs != nullptr && d.fs->take(d.layers, e, ptr)) {
                    kd = 0;   // Foresight: a landed swap-space slot holds it - a GPU group like a hit
                } else {
                    if (d.fs != nullptr) d.fs->note_miss(d.src, d.layers, e);
                    if ((fetch_on ? pick[q] : miss_rank >= nmiss - m) && fetches < P.staging_cap && fetches < 64) {
                        // pinned() first: blob() is a file read with the GGUF in place (upstream cacffa9)
                        const uint8_t* src = d.src->pinned(d.layers, e) ? d.src->blob(d.layers, e) : nullptr;
                        if (src != nullptr) {
                            kd = 1;
                            dma_src[fetches] = src;
                            dma_bytes[fetches] = (size_t) lay.blob_bytes(d.layers, e);
                            pcie_i0[fetches] = i0;
                            pcie_vic[fetches] = fetch_on ? admit_vic[q] : -1;
                            ++fetches;
                        }
                    }
                    ++miss_rank;
                }
            }
            // a tail entry of a missed expert (above); STRATA_DISK_SKIP_FROM's of one read from the file, per entry too
            for (int64_t i = i0; i < n; ++i)
                if (first_of[i] == i0)
                    kind[i] = entry_skip[i] ? -2 : kd;
            if (kd != 0) continue;                 // the VRAM groups first; the PCIe groups below
            P.ptr[groups] = ptr;
            P.start[groups] = entries;
            for (int64_t i = i0; i < n; ++i)
                if (first_of[i] == i0) {
                    P.dst[entries] = (int32_t) i;
                    P.tok[entries] = (int32_t) (i / k);
                    ++entries;
                }
            ++groups;
        }
        P.start[groups] = entries;
        const uint64_t bb = lay.mixed() ? lay.max_blob : lay.blob_bytes(d.layers);
        for (int q = 0; q < fetches; ++q) {       // the PCIe groups: staging slot q, entries after the VRAM ones
            const int64_t i0 = pcie_i0[q];
            P.ptr2[q] = P.pcie_mode != 0 ? (unsigned long long) d.src->device_alias(d.layers, ids[i0])
                                 : P.staging + (unsigned long long) q * (unsigned long long) bb;
            P.start2[q] = entries;
            for (int64_t i = i0; i < n; ++i)
                if (first_of[i] == i0 && kind[i] == 1) {
                    P.dst[entries] = (int32_t) i;
                    P.tok[entries] = (int32_t) (i / k);
                    ++entries;
                }
            ++d.pcie_experts;
        }
        if (P.dst2 != nullptr) {
            for (int q = 0; q < fetches; ++q) {
                P.dst2[q] = 0ull;
                if (fetch_on && pcie_vic[q] >= 0) {
                    const int32_t v = pcie_vic[q];
                    const int32_t e = ids[pcie_i0[q]];
                    const int32_t slot = d.res_mut[lb + (size_t) v];
                    if (slot >= 0) {
                        P.dst2[q] = (unsigned long long) (d.cache_base +
                                                          (d.cache_slot_off ? (size_t) d.cache_slot_off[slot]
                                                                            : (size_t) slot * (size_t) d.cache_blob));
                        d.res_mut[lb + (size_t) v] = -1;
                        d.res_mut[lb + (size_t) e] = slot;
                        ++d.fetch_admitted;
                        d.res_dirty = true;
                    }
                }
            }
        }
        int rem_zero = 0;
        if (d.remote_count > 0) {
            static thread_local std::string remote_error;
            for (int r = 0; r < d.remote_count; ++r) {
                if (!d.remote[r]->begin(d.layers, x_f, ids, n_tok, k, kind, d.host_res, remote_error, reduce_w)) {
                    fail_dispatch(remote_error.c_str());
                    return;
                }
                if (d.remote[r]->reduce_mode()) reduce_active = true;
                for (int64_t i = 0; i < n; ++i) {
                    if (d.remote[r]->owns(i)) {
                        remote_owned_slot[(size_t) i] = 1;
                        kind[i] = 2;
                    }
                }
            }
            if (reduce_active) {
                // Append helper-owned reduction rows after P.dst[0..entries) so copy_rows_from_mapped zeroes them on
                // device without PCIe reads from ymiss while moe_hit_add/combine still read only [0..counts[1]).
                for (int64_t i = 0; i < n; ++i) {
                    if (remote_owned_slot[(size_t) i] != 0 && entries + rem_zero < P.cap) {
                        P.dst[entries + rem_zero] = (int32_t) i;
                        ++rem_zero;
                    }
                }
            }
        }
        P.start2[fetches] = entries;
        P.counts[0] = groups;
        P.counts[1] = entries;
        P.counts[2] = fetches;
        P.counts[3] = rem_zero;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        pt("publish", fetches);
        if (P.publish) P.publish(P.ctx);
        pt("fetch", fetches);
        if (P.fetch) P.fetch(P.ctx, dma_src, P.pcie_mode != 0 ? 0 : fetches, dma_bytes, (size_t) bb);   // beside the CPU's work
    } else {
        for (int64_t i = 0; i < n; ++i) {
            const int32_t e = ids[i];
            kind[i] = e == -1 ? -2 : ((e >= 0 && e < d.n_expert && d.host_res != nullptr &&
                       d.host_res[(size_t) d.layers * (size_t) d.n_expert + (size_t) e] >= 0) ? 0 : -1);
        }
        if (d.remote_count > 0) {
            static thread_local std::string remote_error;
            for (int r = 0; r < d.remote_count; ++r) {
                if (!d.remote[r]->begin(d.layers, x_f, ids, n_tok, k, kind, d.host_res, remote_error, reduce_w)) {
                    fail_dispatch(remote_error.c_str());
                    return;
                }
                if (d.remote[r]->reduce_mode()) reduce_active = true;
                for (int64_t i = 0; i < n; ++i) {
                    if (d.remote[r]->owns(i)) {
                        remote_owned_slot[(size_t) i] = 1;
                        kind[i] = 2;
                    }
                }
            }
        }
    }
    // the verify window's copy_rows_from_mapped zeroes the rows the GPU computed itself (STRATA_DEC_BATCH, the
    // default); STRATA_VERIFY_DEVICE_PLAN's copy_or_zero_from_mapped copies every row, so there the host still zeroes
    // them.  A layer with no row for the CPU quantizes no activation and fetches nothing (upstream a36be1db)
    static const bool dec_batch = [] {
        const char* v = strata::env_get("DEC_BATCH");
        return v == nullptr || std::strtol(v, nullptr, 10) != 0;
    }();
    static const bool device_plan = [] {
        return strata::core::pick_from_env("VERIFY_DEVICE_PLAN") == strata::core::Pick::On;
    }();
    const bool gpu_zeroes_hits = d.plan != nullptr && n <= kMaxWindowEntries && n <= d.plan->cap && dec_batch &&
                                 (!device_plan || d.configured_helper_count > 0 || d.remote_count > 0);
    const bool any_cpu = std::any_of(kind, kind + n, [](int32_t v) { return v == -1; });   // -2: skipped, no work
    // ---- the latent MoE (Edge0): the CPU share runs the A blobs over the window's D rows (the GPU computed D
    // and published them through the doorbell), then the U on the GPU from its q8_1 rows of h, or here.
    if (d.latent && any_cpu) {
        if (d.remote_count > 0) {
            fail_dispatch("the latent MoE does not support helper GPUs");
            return;
        }
        static thread_local std::vector<int64_t> lmiss;
        static thread_local std::vector<uint8_t> lmiss_mark;
        lmiss.clear();
        if (lmiss_mark.size() < (size_t) d.n_expert) lmiss_mark.assign((size_t) d.n_expert, 0);
        for (int64_t i = 0; i < n; ++i)
            if (kind[i] == -1) {
                const int32_t e = ids[i];
                if (e < 0 || e >= d.n_expert || lmiss_mark[(size_t) e]) continue;
                lmiss_mark[(size_t) e] = 1;
                lmiss.push_back(e);
            }
        if (!lmiss.empty()) d.src->prefetch(d.layers, lmiss.data(), (int64_t) lmiss.size());
        for (const int64_t e : lmiss) lmiss_mark[(size_t) e] = 0;
        if (!d.lat_u_gpu) {   // the H-wide rows: a skipped entry contributes zero, the GPU's rows are zeroed here
            for (int64_t i = 0; i < n; ++i)
                if (kind[i] == -2 || kind[i] >= 0)
                    std::memset(out + (size_t) i * d.lat_H, 0, (size_t) d.lat_H * sizeof(float));
        }
        latent_cpu_run(d, ids, n_tok, k, kind, out);
        if (d.failed) {
            fail_dispatch(d.fail);
            return;
        }
        for (int64_t i = 0; i < n; ++i) {
            const int64_t e = ids[i];
            if (e >= 0 && e < d.n_expert) d.job_of[(size_t) e] = -1;
        }
        d.multi_misses += (int64_t) lmiss.size();
        ++d.layers;
        d.experts += n_tok * k;
        return;
    }
    const auto c1 = std::chrono::steady_clock::now();
    if (!any_cpu) {
    } else if (native) {
        for (int64_t t = 0; t < n_tok; ++t)
            native_quant_act(lay.fmt[(size_t) d.layers], x_f + (size_t) t * W, d.nact_multi[(size_t) t].bytes);
    } else {
        for (int64_t t = 0; t < n_tok; ++t) act_quant_q8_1(x_f + (size_t) t * W, (int) W, d.act_multi[(size_t) t]);
    }
    const auto c2 = std::chrono::steady_clock::now();
    if (any_cpu) {   // the experts the CPU computes, fetched together (the GGUF in place reads them on several threads)
        static thread_local std::vector<int64_t> miss;
        miss.clear();
        for (int64_t i = 0; i < n_tok * k; ++i)
            if (kind[i] == -1 && ids[i] >= 0 && ids[i] < d.n_expert &&
                std::find(miss.begin(), miss.end(), (int64_t) ids[i]) == miss.end())
                miss.push_back(ids[i]);
        if (d.cold_mode == 4 && native) (void) d.src->prefetch_begin(d.layers, miss.data(), (int64_t) miss.size());
        else d.src->prefetch(d.layers, miss.data(), (int64_t) miss.size());
    }
    if (d.cold_mode == 4 && d.zc_fmt.size() < d.jobs_multi.size()) d.zc_fmt.resize(d.jobs_multi.size());   // jobs keep pointers
    int njobs = 0;
    for (int64_t t = 0; t < n_tok; ++t)
        for (int64_t j = 0; j < k; ++j) {
            const int64_t i = t * k + j;
            const int64_t e = ids[i];
            float* row = out + (size_t) i * W;
            if (kind[i] == -2) {            // STRATA_ROUTE_TAIL_SKIP or CED-MoE deferred sentinel (-1): contributes zero
                std::memset(row, 0, (size_t) W * sizeof(float));
                ++d.tail_skipped;
                continue;
            }
            if (e < 0 || e >= d.n_expert) {
                fail_dispatch("a routed expert id is out of range", e);
                return;
            }
            if (kind[i] >= 0 || remote_owned_slot[(size_t) i] != 0) {   // CUDA0, PCIe, or a remote result
                if (kind[i] == 0) ++d.cache_hits;
                else ++d.offload_entries;                       // #588: PCIe or another GPU
                const bool gpu_zeroes_this =
                    gpu_zeroes_hits && (kind[i] <= 1 || (remote_owned_slot[(size_t) i] != 0 && reduce_active));
                if (!gpu_zeroes_this) std::memset(row, 0, (size_t) W * sizeof(float));
                continue;
            }
            ++d.cache_refused;
            int16_t& jo = d.job_of[(size_t) e];
            // #45: a job takes MAXT tokens, and an id routed twice within a token (the same expert in two of its k
            // slots) can give one expert more: a ninth wrote past act/out/nact into fmt and the pool's per-job arrays,
            // and the CPU pool faulted.  The expert gets another job then (jobs_multi has n_tok * k of them); so does
            // an expert that more than MAXT rows of a wider window route to (each token's rows are its own: the split
            // changes no value, the blob is read once more).
            if (jo >= 0 && d.jobs_multi[(size_t) jo].nt >= MAXT) {
                static std::atomic<bool> said{false};
                if (n_tok <= MAXT && !said.exchange(true))
                    std::fprintf(stderr, "xestrata: expert %lld of layer %lld is routed more than %d times in a window "
                                         "of %lld tokens (an id repeated within a token); it is computed in two "
                                         "jobs (#45, said once)\n",
                                 (long long) e, (long long) d.layers, MAXT, (long long) n_tok);
                jo = -1;
            }
            if (jo < 0) {
                const uint8_t* zp[3] = {nullptr, nullptr, nullptr};
                const bool zc = d.cold_mode == 4 && native && d.src->zc_roles(d.layers, e, zp);
                const uint8_t* b = zc ? zp[0] : d.src->blob(d.layers, e);
                if (b == nullptr) {
                    ++d.missing;
                    fail_dispatch("the expert source could not produce a blob", e);
                    return;
                }
                jo = (int16_t) njobs++;
                ExpertJobMulti& nj = d.jobs_multi[(size_t) jo];
                nj.blob = b;
                nj.nt = 0;
                nj.fmt = native && lay.mixed() ? &lay.format(d.layers, e) : nullptr;
                if (zc) {   // the gate rows are the blob; up and down at their distance in the mapping
                    strata::kernels::cpu::NativeFmt& f = d.zc_fmt[(size_t) jo];
                    f = lay.fmt[(size_t) d.layers];
                    f.up_off = (size_t) ((uintptr_t) zp[1] - (uintptr_t) zp[0]);     // modular: the tensors' order
                    f.down_off = (size_t) ((uintptr_t) zp[2] - (uintptr_t) zp[0]);   // in the file does not matter
                    nj.fmt = &f;
                    ++d.cold_zc;
                }
            }
            ExpertJobMulti& jb = d.jobs_multi[(size_t) jo];
            jb.act[jb.nt] = native ? nullptr : &d.act_multi[(size_t) t];
            jb.nact[jb.nt] = native ? d.nact_multi[(size_t) t].bytes : nullptr;
            jb.out[jb.nt] = row;
            ++jb.nt;
            ++d.multi_entries;
        }
    const auto c3 = std::chrono::steady_clock::now();
    pt("run", njobs);
    if (njobs > 0) {
        if (native) d.pool->run_split_multi_native(lay.fmt[(size_t) d.layers], d.jobs_multi.data(), njobs);
        else d.pool->run_split_multi(d.jobs_multi.data(), njobs);
    }
    d.helper_reduce_active = reduce_active;
    if (d.remote_count > 0) {
        static thread_local std::string remote_error;
        if (reduce_active && h_tok_out != nullptr) {
            int order[3] = {0, 1, 2};
            std::string pci[3];
            for (int r = 0; r < d.remote_count; ++r) {
                const int dev = d.remote[r]->device();
                pci[r] = dev >= 0 ? device_info(dev).pci : std::string();
            }
            std::sort(order, order + d.remote_count, [&](int a, int b) {
                if (pci[a] != pci[b]) return pci[a] < pci[b];
                const int da = d.remote[a]->device(), db = d.remote[b]->device();
                return da != db ? da < db : a < b;
            });
            bool acc = false;
            for (int idx = 0; idx < d.remote_count; ++idx) {
                const int r = order[idx];
                if (d.remote[r]->reduce_mode()) {
                    if (!d.remote[r]->finish_reduced(h_tok_out, acc, remote_error)) {
                        fail_dispatch(remote_error.c_str());
                        return;
                    }
                    acc = true;
                } else if (!d.remote[r]->finish(out, remote_error)) {
                    fail_dispatch(remote_error.c_str());
                    return;
                }
            }
        } else {
            for (int r = 0; r < d.remote_count; ++r)
                if (!d.remote[r]->finish(out, remote_error)) {
                    fail_dispatch(remote_error.c_str());
                    return;
                }
        }
    }
    const auto c4 = std::chrono::steady_clock::now();
    pt("ran");
    auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    d.ms_plan += ms(c0, c1);
    d.ms_actq += ms(c1, c2);
    d.ms_jobs += ms(c2, c3);
    d.ms_run += ms(c3, c4);
    if (split_m >= 0 && njobs > 0 && d.remote_count == 0) refine_split(d, split_m > 0, njobs, ms(c3, c4));
    for (int64_t i = 0; i < n_tok * k; ++i) {
        const int64_t e = ids[i];
        if (e >= 0 && e < d.n_expert) d.job_of[(size_t) e] = -1;
    }
    d.multi_misses += njobs;
    ++d.layers;
    d.experts += n_tok * k;
}

void expert_hit_run(void* user, void* stream, HitPhase phase, const int32_t* ids, int64_t k) {
    ExpertDispatch& d = *(ExpertDispatch*) user;
    if (d.failed) return;
    strata::gpu::Stream cs = stream;

    if (phase == HitPhase::Launch) {
        d.decided = false;
        d.hit_pending = false;
        if (!d.hits_ready() || ids == nullptr || k <= 0) return;
        if ((int64_t) d.is_hit.size() < k) d.is_hit.resize((size_t) k);

        // ================================ THE DECISION, ONCE, ON THIS LAYER'S IDS ================================
        //
        // Every routed expert is asked of the cache.  Resident -> the GPU computes it.  Not resident -> it is
        // admitted and filled if there is room (which makes it a hit on THIS call, because the fill and the
        // kernel are on one stream in that order), and otherwise it stays a miss for the CPU.
        d.n_hits = 0;
        for (int64_t i = 0; i < k; ++i) {
            const int64_t e = ids[i];
            d.is_hit[(size_t) i] = 0;
            if (e < 0 || e >= d.n_expert) continue;   // out of range: the pool refuses it, with a message
            int32_t slot = d.cache->slot_of(d.layers, e);
            if (slot == kNotResident) {
                const int32_t cand = d.cache->admit(d.layers, e);
                if (cand == kNotResident) {
                    ++d.cache_refused;
                    continue;
                }
                // `blob` is asked ONLY for an expert about to be filled, so the source's read counter stays a
                // count of distinct experts moved rather than of looks.
                const uint8_t* b = d.src->blob(d.layers, e);
                std::string ferr;
                if (b == nullptr || !d.cache->fill_slot(cand, b, cs, ferr, (int64_t) strata::kernels::cpu::expert_layout().blob_bytes(d.layers))) {
                    d.failed = true;
                    d.fail = "the expert cache could not fill a slot";
                    d.fail_layer = d.layers;
                    d.fail_expert = e;
                    return;
                }
                ++d.cache_admitted;
                slot = cand;
            } else {
                ++d.cache_hits;
            }
            d.is_hit[(size_t) i] = 1;
            d.h_slot[(size_t) d.n_hits] = slot;
            d.h_dst[(size_t) d.n_hits] = (int32_t) i;
            ++d.n_hits;
        }
        d.decided = true;
        if (d.n_hits <= 0) return;   // nothing resident yet: no GPU work, and nothing for `Combine` to add

        const size_t list_bytes = (size_t) d.n_hits * sizeof(int32_t);
        // `hit_out` is ZEROED rather than overwritten: the kernel writes only the rows this layer's hits own,
        // so a row that was a hit last layer and a miss this one would still hold last layer's expert and
        // `add_inplace` would sum it in.  Finite, plausible, wrong.
        if (!strata::gpu::memset_async(d.hit_out, 0, (size_t) d.parts_elems * sizeof(float), cs) ||
            !strata::gpu::copy_async(d.d_slot, d.h_slot.data(), list_bytes, cs) ||
            !strata::gpu::copy_async(d.d_dst, d.h_dst.data(), list_bytes, cs)) {
            d.hit_fail = "the hit list could not be staged";
            d.failed = true;
            d.fail = d.hit_fail;
            return;
        }
        // The activation is quantized HERE rather than reused from `s.moe.x_q8_0`, which `post[l-1]` wrote from
        // the PREVIOUS layer's `mixed`.  `pre[l]` has since overwritten `mixed`, so that buffer is a layer stale
        // - and a stale activation produces a perfectly finite expert for the wrong input.
        // **R4.2h: THE SCALED QUANTIZER, SO A HIT REPRODUCES A MISS.**  The CPU pool quantizes this same
        // activation with `act_quant_q8_1` and multiplies by the fp32 `ActQ::scale`; `quantize_q8_0` writes
        // an fp16 `d` instead, and `bench/micro/act_quant_parity.cu` measured **80 of 80 chunks differing by
        // up to 4.761e-04 relative**.  `quantize_q8_0_scaled` adopts the CPU's rule and scale, and the kernel
        // takes the fp32 array.  Falling back to the old path would silently reintroduce the divergence, so
        // the scales are required here rather than optional.
        if (d.x_q8_0_hit_scale == nullptr) {
            d.failed = true;
            d.fail = "the hit path has no fp32 activation scales (R4.2h)";
            return;
        }
        strata::kernels::quantize_q8_0_scaled(d.mixed, d.x_q8_0_hit, d.x_q8_0_hit_scale, strata::kernels::cpu::H,
                                              cs);
        if (d.hit_cpu_order)
            strata::kernels::moe_hit_grouped_s2_cpu_order(d.cache_base, d.d_slot, d.d_dst, d.n_hits,
                d.cache_blob, d.x_q8_0_hit, d.hit_scratch, d.hit_out, cs, d.x_q8_0_hit_scale);
        else
            strata::kernels::moe_hit_grouped_s2(d.cache_base, d.d_slot, d.d_dst, d.n_hits, d.cache_blob,
                d.x_q8_0_hit, d.hit_scratch, d.hit_out, cs, d.x_q8_0_hit_scale);
        d.hit_pending = true;
        if (d.hit_done != nullptr) strata::gpu::event_record((strata::gpu::Event*) d.hit_done, cs);
        // The A/B arm: ONE driver entry here, and nothing else changes.  If the work was waiting for the host
        // to enter the driver, this is what lets it start while the pool runs.
        if (d.hit_poke && d.hit_done != nullptr) (void) strata::gpu::event_query((strata::gpu::Event*) d.hit_done);
        return;
    }

    // Combine: `parts += hit_out`, stream-ordered after the misses were copied into `parts`.
    if (!d.hit_pending) return;
    d.hit_pending = false;
    // Did the GPU get the hit work done while the CPU was in the pool?  This query is itself a driver entry,
    // so it is the LAST chance to observe a late start: a NOT-READY here means the work had not finished by the
    // time the pool returned, and with no poke in front of it that can only be because it began after.
    if (d.hit_done != nullptr) {
        if (strata::gpu::event_query((strata::gpu::Event*) d.hit_done)) ++d.hit_ready;
        else ++d.hit_late;
    }
    strata::kernels::add_inplace(d.parts_out, d.hit_out, d.parts_elems, cs);
}

// ================================ THE RESIDENT ARENA (R2.1) ================================

namespace {

void hash_u64(uint64_t& h, uint64_t v) {
    h = fnv1a64(reinterpret_cast<const uint8_t*>(&v), sizeof v, h);
}

void hash_text(uint64_t& h, const std::string& s) {
    h = fnv1a64((const uint8_t*) s.data(), (uint64_t) s.size(), h);
}

bool hash_small_file(const std::filesystem::path& path, uint64_t& h, std::string& err) {
    hash_text(h, path.filename().string());
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        hash_u64(h, 0);
        return true;
    }
    hash_u64(h, 1);
    std::vector<uint8_t> buf(64u << 10);
    for (;;) {
        f.read((char*) buf.data(), (std::streamsize) buf.size());
        const std::streamsize n = f.gcount();
        if (n > 0) h = fnv1a64(buf.data(), (uint64_t) n, h);
        if (f.eof()) break;
        if (!f) {
            err = "ArenaExpertSource: cannot hash pack metadata " + path.string();
            return false;
        }
    }
    return true;
}

bool hash_sampled_file(const std::filesystem::path& path, uint64_t& h, std::string& err) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        err = "ArenaExpertSource: cannot sample pack source " + path.string();
        return false;
    }
    const std::streamoff end = f.tellg();
    if (end < 0) {
        err = "ArenaExpertSource: cannot size pack source " + path.string();
        return false;
    }
    const uint64_t bytes = (uint64_t) end;
    hash_text(h, path.filename().string());
    hash_u64(h, bytes);
    constexpr uint64_t sample = 64u << 10;
    const uint64_t starts[3] = {0, bytes / 2, bytes > sample ? bytes - sample : 0};
    std::vector<uint8_t> buf((size_t) std::min<uint64_t>(sample, bytes));
    for (uint64_t off : starts) {
        if (buf.empty()) break;
        const uint64_t at = std::min<uint64_t>(off, bytes - (uint64_t) buf.size());
        f.clear();
        f.seekg((std::streamoff) at);
        f.read((char*) buf.data(), (std::streamsize) buf.size());
        if ((size_t) f.gcount() != buf.size()) {
            err = "ArenaExpertSource: short read while hashing pack source " + path.string();
            return false;
        }
        hash_u64(h, at);
        h = fnv1a64(buf.data(), (uint64_t) buf.size(), h);
    }
    return true;
}

bool shared_arena_pack_hash(const std::string& pack_dir, const std::string& experts_path,
                            const std::string& gguf, const strata::kernels::cpu::ExpertLayout& lay,
                            uint64_t& out, std::string& err) {
    uint64_t h = 1469598103934665603ull;
    hash_text(h, "strata-shared-expert-arena-pack-v1");
    hash_u64(h, (uint64_t) lay.n_layers);
    hash_u64(h, (uint64_t) lay.n_expert);
    hash_u64(h, lay.total);
    hash_u64(h, lay.max_blob);
    hash_u64(h, lay.native ? 1 : 0);

    const std::filesystem::path pack(pack_dir);
    for (const char* name : {"manifest.json", "index.txt", "native_experts.txt"}) {
        if (!hash_small_file(pack / name, h, err)) return false;
    }

    if (lay.mixed())
        for (const char* name : {"experts_k.txt", "r1q2.txt", "hadamard.txt"})
            if (!hash_small_file(pack / name, h, err)) return false;

    if (std::filesystem::exists(experts_path)) {
        if (!hash_sampled_file(experts_path, h, err)) return false;
    } else if (!gguf.empty()) {
        // Native packs may read experts straight from one or more GGUF shards.  Sample every distinct source
        // file named by native_experts.txt; this keeps the fingerprint cheap while still tying it to the model
        // bytes rather than only to an equal-size layout.
        const std::filesystem::path first(gguf);
        std::vector<std::filesystem::path> sources{first};
        for (const std::string& name : lay.gguf_file) {
            if (name.empty()) continue;
            const std::filesystem::path p = first.parent_path() / name;
            if (std::find(sources.begin(), sources.end(), p) == sources.end()) sources.push_back(p);
        }
        for (const auto& p : sources) {
            if (!hash_sampled_file(p, h, err)) return false;
        }
    }

    out = h == 0 ? 1 : h;
    return true;
}

}  // namespace

namespace {
/// The GGUF file that holds role `r` (0 gate, 1 up, 2 down) of layer `l`: a name beside the --native shard
/// (native_experts.txt v3 per layer, v4 per role), or the --native shard itself.
std::string expert_gguf_file(const std::string& gguf, const strata::kernels::cpu::ExpertLayout& lay, int64_t l, int r) {
    const size_t i = (size_t) (3 * l + r);
    if (lay.gguf_file.size() <= i || lay.gguf_file[i].empty()) return gguf;
    const size_t cut = gguf.find_last_of("/\\");
    return (cut == std::string::npos ? std::string() : gguf.substr(0, cut + 1)) + lay.gguf_file[i];
}
}  // namespace

void ExpertSource::record_inputs(const std::string& pack_experts, const std::string& gguf,
                                 const strata::kernels::cpu::ExpertLayout& lay, bool from_gguf) {
    static const char* roles[3] = {"gate", "up", "down"};
    inputs_.clear();
    if (!from_gguf) { inputs_.push_back({"pack experts.bin", pack_experts}); return; }
    // the same resolution open_gguf / load_experts_gguf use: every (layer, role) tensor and the file it is read from
    for (int64_t l = 0; l < lay.n_layers; ++l)
        for (int r = 0; r < 3; ++r) {
            if (r == 0 && l < (int64_t) lay.fmt.size() && !lay.fmt[(size_t) l].has_gate) continue;
            inputs_.push_back({"expert blk." + std::to_string(lay.block_of(l)) + ".ffn_" + roles[r],
                               expert_gguf_file(gguf, lay, l, r)});
        }
}

bool expert_layout_from_gguf(const std::string& gguf, const std::vector<int64_t>& moe_blocks, int64_t n_expert,
                             int64_t n_embd, int64_t n_ff, std::string& err, bool folded_ok) {
    using namespace strata::kernels::cpu;
    static const char* roles[3] = {"gate", "up", "down"};
    if (moe_blocks.empty() || n_expert <= 0 || n_embd <= 0 || n_ff <= 0) {
        err = "experts from the GGUF: the geometry is empty";
        return false;
    }
    try {
        const strata::GgufModel model = strata::GgufModel::open(gguf);
        if (!folded_ok && model.shard(0).metadata().count("prism.hadamard.version")) {   // APR: hadamard.txt comes with a pack only
            err = "experts from the GGUF: its experts are Hadamard-folded (prism.hadamard); make a pack with "
                  "tools/iq_pack.py";
            return false;
        }
        const int64_t n_layers = (int64_t) moe_blocks.size();
        ExpertLayout L;
        L.native = true;
        L.n_layers = n_layers;
        L.n_expert = n_expert;
        L.fmt.resize((size_t) n_layers);
        L.offset.assign((size_t) n_layers, 0);
        L.bytes.assign((size_t) n_layers, 0);
        L.gguf_off.assign((size_t) (3 * n_layers), 0);
        L.gguf_file.assign((size_t) (3 * n_layers), std::string());
        L.gguf_fused_gu.assign((size_t) n_layers, 0);
        L.block = moe_blocks;
        L.max_blob = 0;
        bool any_tail = false;
        std::vector<std::array<float, 4>> tails((size_t) n_layers * (size_t) n_expert, {1.0f, 1.0f, 1.0f, 0.0f});
        auto read_scales = [&](const std::string& sname, std::vector<float>& dst) -> bool {
            size_t sh = 0;
            const strata::TensorInfo* st = model.find(sname, &sh);
            if (st == nullptr || !model.in_bounds(*st, sh) || st->elements() != (uint64_t) n_expert) return false;
            dst.resize((size_t) n_expert);
            const uint8_t* sp = model.shard(sh).tensor_data(*st);
            if (st->type == 0) {
                std::memcpy(dst.data(), sp, (size_t) n_expert * sizeof(float));
                return true;
            }
            return native_row_to_float((int) st->type, sp, dst.data(), n_expert);
        };
        uint64_t at = 0;
        for (int64_t l = 0; l < n_layers; ++l) {
            const std::string bp = "blk." + std::to_string(moe_blocks[(size_t) l]) + ".";
            const strata::TensorInfo* t[3] = {};
            size_t shard[3] = {};
            bool fused_gu = false;
            bool has_gate = true;
            t[0] = model.find(bp + "ffn_gate_exps.weight", &shard[0]);
            t[1] = model.find(bp + "ffn_up_exps.weight", &shard[1]);
            t[2] = model.find(bp + "ffn_down_exps.weight", &shard[2]);
            if (t[0] == nullptr && t[1] == nullptr) {
                t[0] = model.find(bp + "ffn_gate_up_exps.weight", &shard[0]);
                if (t[0] != nullptr) {
                    fused_gu = true;
                    t[1] = t[0];
                    shard[1] = shard[0];
                }
            } else if (t[0] == nullptr && t[1] != nullptr) {
                has_gate = false;
            }
            if (fused_gu) {
                if (t[0]->shape.size() != 3 || t[0]->shape[0] != (uint64_t) n_embd ||
                    t[0]->shape[1] != (uint64_t) (2 * n_ff) || t[0]->shape[2] != (uint64_t) n_expert ||
                    !model.in_bounds(*t[0], shard[0])) {
                    err = "experts from the GGUF: " + bp + "ffn_gate_up_exps.weight has unexpected shape or is truncated";
                    return false;
                }
                if (t[2] == nullptr || t[2]->shape.size() != 3 || t[2]->shape[0] != (uint64_t) n_ff ||
                    t[2]->shape[1] != (uint64_t) n_embd || t[2]->shape[2] != (uint64_t) n_expert ||
                    !model.in_bounds(*t[2], shard[2])) {
                    err = "experts from the GGUF: " + bp + "ffn_down_exps.weight is missing or has unexpected shape";
                    return false;
                }
            } else {
                for (int r = has_gate ? 0 : 1; r < 3; ++r) {
                    const std::string name = bp + "ffn_" + roles[r] + "_exps.weight";
                    const uint64_t cols = (uint64_t) (r < 2 ? n_embd : n_ff), rows = (uint64_t) (r < 2 ? n_ff : n_embd);
                    if (t[r] == nullptr || t[r]->shape.size() != 3 || t[r]->shape[0] != cols || t[r]->shape[1] != rows ||
                        t[r]->shape[2] != (uint64_t) n_expert) {
                        err = "experts from the GGUF: " + name + " is missing or not [" + std::to_string(cols) + ", " +
                              std::to_string(rows) + ", " + std::to_string(n_expert) + "]";
                        return false;
                    }
                    if (!model.in_bounds(*t[r], shard[r])) {
                        err = "experts from the GGUF: " + name + " runs past the end of its file (a truncated shard?)";
                        return false;
                    }
                }
            }
            // gate and up may differ in type (native_mixed_gu), as long as they read the same activation
            NativeFmt& f = L.fmt[(size_t) l];
            const int gu_type = (int) (has_gate ? t[0]->type : t[1]->type);
            if (!native_fmt(gu_type, (int) t[2]->type, n_embd, n_ff, f, err, (int) t[1]->type, has_gate)) {
                std::string where = "experts from the GGUF: block ";
                where += std::to_string(moe_blocks[(size_t) l]);
                where += ": ";
                err.insert(0, where);
                return false;
            }
            const uint64_t down_bytes = (f.tail_off != 0 ? f.tail_off : f.bytes) - f.down_off;
            const uint64_t per[3] = {f.up_off, f.up_row * (uint64_t) n_ff, down_bytes};
            L.gguf_fused_gu[(size_t) l] = fused_gu ? 1 : 0;
            for (int r = 0; r < 3; ++r) {
                if (!has_gate && r == 0) continue;
                const uint64_t want_total = (fused_gu && r < 2 ? 2 * per[r] : per[r]) * (uint64_t) n_expert;
                if (strata::tensor_payload_bytes(*t[r]) != want_total) {
                    err = "experts from the GGUF: block " + std::to_string(moe_blocks[(size_t) l]) + "'s " + roles[r] +
                          " tensor has unexpected byte length";
                    return false;
                }
                const strata::GgufFile& file = model.shard(shard[r]);
                L.gguf_off[(size_t) (3 * l + r)] = file.data_start() + t[r]->offset + (fused_gu && r == 1 ? per[0] : 0);
                const std::string& path = file.path();
                const size_t cut = path.find_last_of("/\\");
                L.gguf_file[(size_t) (3 * l + r)] = cut == std::string::npos ? path : path.substr(cut + 1);
            }
            if (f.tail_off != 0) {
                any_tail = true;
                std::vector<float> sg, su, sd;
                if (fused_gu) {
                    if (read_scales(bp + "ffn_gate_up_exps.scale", sg)) su = sg;
                } else {
                    if (has_gate) (void) read_scales(bp + "ffn_gate_exps.scale", sg);
                    (void) read_scales(bp + "ffn_up_exps.scale", su);
                }
                (void) read_scales(bp + "ffn_down_exps.scale", sd);
                for (int64_t e = 0; e < n_expert; ++e) {
                    auto& tl = tails[(size_t) l * (size_t) n_expert + (size_t) e];
                    if ((size_t) e < sg.size()) tl[0] = sg[(size_t) e];
                    if ((size_t) e < su.size()) tl[1] = su[(size_t) e];
                    if ((size_t) e < sd.size()) tl[2] = sd[(size_t) e];
                }
            }
            L.offset[(size_t) l] = at;
            L.bytes[(size_t) l] = f.bytes;
            L.max_blob = std::max<uint64_t>(L.max_blob, f.bytes);
            at += (uint64_t) f.bytes * (uint64_t) n_expert;
        }
        if (any_tail) L.gguf_nvfp4_tails = std::move(tails);
        L.total = at;
        expert_layout_set(L);
        return true;
    } catch (const std::exception& e) {
        err = std::string("experts from the GGUF: ") + e.what();
        return false;
    }
}

std::vector<std::string> native_layer_problems(bool mixed_gu, bool allow_r1q2) {
    using namespace strata::kernels::cpu;
    std::vector<std::string> out;
    const ExpertLayout& lay = expert_layout();
    for (int64_t l = 0; lay.native && l < (int64_t) lay.fmt.size(); ++l) {
        const NativeFmt& f = lay.fmt[(size_t) l];
        // Qwen3.8's window and prompt paths take the mixed R1Q2 format; PlainModel does not yet.
        if (lay.mixed() && allow_r1q2 && f.r1q2) continue;
        const std::string at = "MoE layer " + std::to_string(l) + " (block " + std::to_string(lay.block_of(l)) + ")";
        const int up = f.up_type >= 0 ? f.up_type : f.gu_type;
        if (!mixed_gu && native_mixed_gu(f)) {
            out.push_back(at + " has gate and up of different types (" + strata::ggml_type_name((uint32_t) f.gu_type) +
                          ", " + strata::ggml_type_name((uint32_t) up) + "), which this engine's experts do not take");
        } else if (!strata::kernels::native_expert_supported(f.gu_type, f.d_type, f.n_embd, f.n_ff, f.up_type)) {
            out.push_back(at + "'s experts are " + strata::ggml_type_name((uint32_t) f.gu_type) + "/" +
                          strata::ggml_type_name((uint32_t) up) + "/" + strata::ggml_type_name((uint32_t) f.d_type) +
                          " (gate/up/down), which this engine has no GPU kernels for");
        }
    }
    return out;
}

bool check_experts_gguf(const std::string& gguf, const strata::kernels::cpu::ExpertLayout& lay, std::string& err) {
    static const char* roles[3] = {"gate", "up", "down"};
    if (lay.gguf_off.size() != (size_t) (3 * lay.n_layers)) {
        err = "native_experts.txt has no GGUF offsets (a pack older than v2): repack it with tools/iq_pack.py";
        return false;
    }
    try {
        std::map<std::string, std::unique_ptr<strata::GgufFile>> files;
        for (int64_t l = 0; l < lay.n_layers; ++l) {
            const auto& fm = lay.fmt[(size_t) l];
            const uint64_t blob = lay.bytes[(size_t) l];
            const bool fused = (size_t) l < lay.gguf_fused_gu.size() && lay.gguf_fused_gu[(size_t) l] != 0;
            const uint64_t down_bytes = (fm.tail_off != 0 ? fm.tail_off : blob) - fm.down_off;
            const uint64_t per[3] = {fm.up_off, fm.down_off - fm.up_off, down_bytes};
            for (int r = 0; r < 3; ++r) {
                if ((fused && r == 1) || (!fm.has_gate && r == 0)) continue;
                const std::string path = expert_gguf_file(gguf, lay, l, r);
                auto& f = files[path];
                if (!f) f = std::make_unique<strata::GgufFile>(path);
                const std::string name = (fused && r == 0)
                    ? ("blk." + std::to_string(lay.block_of(l)) + ".ffn_gate_up_exps.weight")
                    : ("blk." + std::to_string(lay.block_of(l)) + ".ffn_" + roles[r] + "_exps.weight");
                const strata::TensorInfo* t = f->find(name);
                // up may be of a type of its own (native_mixed_gu: Ornith-1.5's GSQ-RCO files)
                const uint64_t want_type = (uint64_t) (r == 0 ? fm.gu_type
                                                       : r == 1 ? (fm.up_type >= 0 ? fm.up_type : fm.gu_type)
                                                                : fm.d_type);
                // GGUF order: dim 0 is the row (the input), dim 1 the rows, dim 2 the experts
                const uint64_t cols = (uint64_t) (r < 2 ? fm.n_embd : fm.n_ff);
                const uint64_t rows = (uint64_t) (r < 2 ? (fused ? 2 * fm.n_ff : fm.n_ff) : fm.n_embd);
                const uint64_t stride = fused && r == 0 ? fm.down_off : per[r];
                const uint64_t bytes = stride * (uint64_t) lay.n_expert;
                const uint64_t payload = f->file_size() - f->data_start();
                std::string why;
                if (t == nullptr) why = "is not in it";
                else if (t->type != want_type)
                    why = std::string("is ") + t->type_name() + ", the pack says type " + std::to_string(want_type);
                else if (t->shape.size() != 3 || t->shape[0] != cols || t->shape[1] != rows ||
                         t->shape[2] != (uint64_t) lay.n_expert)
                    why = "is not [" + std::to_string(cols) + ", " + std::to_string(rows) + ", " +
                          std::to_string(lay.n_expert) + "]";
                else if (strata::tensor_payload_bytes(*t) != bytes)
                    why = "is not " + std::to_string(stride) + " B per expert";
                else if (f->data_start() + t->offset != lay.gguf_off[(size_t) (3 * l + r)])
                    why = "starts at byte " + std::to_string(f->data_start() + t->offset) + ", the pack says " +
                          std::to_string(lay.gguf_off[(size_t) (3 * l + r)]);
                else if (t->offset > payload || bytes > payload - t->offset)
                    why = "runs past the end of the file (a truncated shard?)";
                if (!why.empty()) {
                    err = "the pack's native_experts.txt does not match the model: ";
                    err += name; err += " in "; err += path; err += " "; err += why;
                    err += " - repack with tools/iq_pack.py from this model's shards";
                    return false;
                }
            }
        }
        return true;
    } catch (const std::exception& e) {
        err = std::string("native experts from the GGUF: ") + e.what();
        return false;
    }
}

// Plan v0.3 P6: the arena from the model's shard 1.  Each layer's gate, up and down tensors hold the 512 experts
// one after another; they are read in chunks and each expert's slice lands at its place in the blob
// [gate rows | up rows | down rows] - the layout tools/iq_pack.py would have written to experts.bin.
LoadStats load_experts_gguf(const std::string& gguf, const std::vector<uint8_t*>& layer_dst,
                            const strata::kernels::cpu::ExpertLayout& lay, int threads) {
    LoadStats st;
    st.layers = (uint64_t) lay.n_layers;
    const auto t0 = std::chrono::steady_clock::now();
    std::atomic<int64_t> next{0};
    std::atomic<bool> bad{false};
    // a layer's tensors may sit in other shards of the model (native_experts.txt v3/v4): names beside `gguf`
    const size_t cut = gguf.find_last_of("/\\");
    const std::string dir = cut == std::string::npos ? std::string() : gguf.substr(0, cut + 1);
    auto file_of = [&](int64_t l, int r) -> std::string {
        if (lay.gguf_file.empty() || lay.gguf_file[(size_t) (3 * l + r)].empty()) return gguf;
        return dir + lay.gguf_file[(size_t) (3 * l + r)];
    };
    auto worker = [&]() {
        std::ifstream f;
        std::string open_name;
        std::vector<uint8_t> buf;
        for (;;) {
            const int64_t l = next.fetch_add(1);
            if (l >= lay.n_layers || bad) break;
            const auto& fm = lay.fmt[(size_t) l];
            const uint64_t blob = lay.bytes[(size_t) l];
            const bool fused = (size_t) l < lay.gguf_fused_gu.size() && lay.gguf_fused_gu[(size_t) l] != 0;
            const uint64_t down_bytes = (fm.tail_off != 0 ? fm.tail_off : blob) - fm.down_off;
            const uint64_t per[3] = {fused ? fm.down_off : fm.up_off, fm.down_off - fm.up_off, down_bytes};
            const uint64_t at[3] = {0, fm.up_off, fm.down_off};
            for (int r = 0; r < 3; ++r) {
                if ((fused && r == 1) || (!fm.has_gate && r == 0)) continue;
                const std::string name = file_of(l, r);
                if (name != open_name) {
                    f.close();
                    f.clear();
                    f.open(name, std::ios::binary);
                    if (!f) { bad = true; return; }
                    open_name = name;
                }
                const uint64_t src = lay.gguf_off[(size_t) (3 * l + r)];
                const uint64_t total = per[r] * (uint64_t) lay.n_expert;
                const uint64_t chunk = per[r] * 16;           // 16 experts per read
                buf.resize((size_t) chunk);
                for (uint64_t done = 0; done < total; done += chunk) {
                    const uint64_t n = std::min<uint64_t>(chunk, total - done);
                    f.seekg((std::streamoff) (src + done));
                    f.read((char*) buf.data(), (std::streamsize) n);
                    if ((uint64_t) f.gcount() != n) { bad = true; return; }
                    for (uint64_t k = 0; k < n / per[r]; ++k) {
                        const uint64_t e = done / per[r] + k;
                        std::memcpy(layer_dst[(size_t) l] + (lay.blob_offset(l, (int64_t) e) - lay.layer_offset(l)) + at[r],
                                    buf.data() + k * per[r], (size_t) per[r]);
                    }
                }
            }
            if (fm.tail_off != 0 && !lay.gguf_nvfp4_tails.empty()) {
                for (int64_t e = 0; e < lay.n_expert; ++e) {
                    const size_t idx = (size_t) l * (size_t) lay.n_expert + (size_t) e;
                    if (idx < lay.gguf_nvfp4_tails.size())
                        std::memcpy(layer_dst[(size_t) l] + (lay.blob_offset(l, e) - lay.layer_offset(l)) + fm.tail_off,
                                    lay.gguf_nvfp4_tails[idx].data(), 16);
                }
            }
        }
    };
    std::vector<std::thread> pool;
    for (int i = 1; i < threads; ++i) pool.emplace_back(worker);
    worker();
    for (auto& t : pool) t.join();
    if (bad) {
        st.seconds = -1.0;
        st.ok = false;
        st.error = "short read or unreadable shard while reading the experts from the GGUF";
        return st;
    }
    st.bytes = lay.total;
    st.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return st;
}

namespace {
// A shared arena an earlier engine left with units dropped (PinnedArena::mark_shared_dropped): only the experts whose
// bit is set in `missing` (layer * n_expert + expert) read again, from experts.bin (`path`, in the arena's layout) or
// from the GGUF's gate, up and down tensors (`gguf`), a run of adjacent experts at a time.  st.bytes: what was read.
LoadStats load_expert_units(const std::string& path, const std::string& gguf, bool from_gguf,
                            const std::vector<uint8_t*>& layer_dst, const strata::kernels::cpu::ExpertLayout& lay,
                            const std::vector<uint8_t>& missing, int threads) {
    LoadStats st;
    st.layers = (uint64_t) lay.n_layers;
    const auto t0 = std::chrono::steady_clock::now();
    auto dropped = [&](int64_t l, int64_t e) {
        const uint64_t u = (uint64_t) (l * lay.n_expert + e);
        return u / 8 < missing.size() && (missing[u / 8] >> (u % 8) & 1) != 0;
    };
    const size_t cut = gguf.find_last_of("/\\");
    const std::string dir = cut == std::string::npos ? std::string() : gguf.substr(0, cut + 1);
    auto file_of = [&](int64_t l, int r) -> std::string {
        if (!from_gguf) return path;
        if (lay.gguf_file.empty() || lay.gguf_file[(size_t) (3 * l + r)].empty()) return gguf;
        return dir + lay.gguf_file[(size_t) (3 * l + r)];
    };
    std::atomic<int64_t> next{0};
    std::atomic<bool> bad{false};
    std::atomic<uint64_t> bytes{0};
    auto worker = [&]() {
        std::ifstream f;
        std::string open_name;
        std::vector<uint8_t> buf;
        auto read_at = [&](const std::string& name, uint64_t off, uint64_t n) {
            if (name != open_name) {
                f.close();
                f.clear();
                f.open(name, std::ios::binary);
                open_name = f ? name : std::string();
            }
            buf.resize((size_t) n);
            f.seekg((std::streamoff) off);
            f.read((char*) buf.data(), (std::streamsize) n);
            return (bool) f && (uint64_t) f.gcount() == n;
        };
        for (;;) {
            const int64_t l = next.fetch_add(1);
            if (l >= lay.n_layers || bad) break;
            const uint64_t blob = lay.blob_bytes(l);
            uint8_t* dst = layer_dst[(size_t) l];
            for (int64_t e0 = 0; e0 < lay.n_expert;) {
                if (!dropped(l, e0)) { ++e0; continue; }
                int64_t e1 = e0 + 1;
                while (e1 < lay.n_expert && dropped(l, e1)) ++e1;
                const uint64_t n = (uint64_t) (e1 - e0);
                if (!from_gguf) {
                    const uint64_t first = lay.blob_offset(l, e0);
                    const uint64_t end = e1 == lay.n_expert ? lay.layer_offset(l) + lay.layer_bytes(l) : lay.blob_offset(l, e1);
                    const uint64_t run_bytes = end - first;
                    if (!read_at(path, first, run_bytes)) { bad = true; return; }
                    std::memcpy(dst + (first - lay.layer_offset(l)), buf.data(), (size_t) run_bytes);
                } else {
                    const auto& fm = lay.fmt[(size_t) l];
                    const bool fused = (size_t) l < lay.gguf_fused_gu.size() && lay.gguf_fused_gu[(size_t) l] != 0;
                    const uint64_t down_bytes = (fm.tail_off != 0 ? fm.tail_off : blob) - fm.down_off;
                    const uint64_t per[3] = {fused ? fm.down_off : fm.up_off, fm.down_off - fm.up_off, down_bytes};
                    const uint64_t at[3] = {0, fm.up_off, fm.down_off};
                    for (int r = 0; r < 3; ++r) {
                        if ((fused && r == 1) || (!fm.has_gate && r == 0)) continue;
                        if (!read_at(file_of(l, r), lay.gguf_off[(size_t) (3 * l + r)] + (uint64_t) e0 * per[r],
                                     n * per[r])) { bad = true; return; }
                        for (uint64_t k = 0; k < n; ++k)
                            std::memcpy(dst + (lay.blob_offset(l, e0 + (int64_t) k) - lay.layer_offset(l)) + at[r],
                                        buf.data() + k * per[r], (size_t) per[r]);
                    }
                    if (fm.tail_off != 0 && !lay.gguf_nvfp4_tails.empty()) {
                        for (uint64_t k = 0; k < n; ++k) {
                            const size_t idx = (size_t) l * (size_t) lay.n_expert + (size_t) (e0 + (int64_t) k);
                            if (idx < lay.gguf_nvfp4_tails.size())
                                std::memcpy(dst + (lay.blob_offset(l, e0 + (int64_t) k) - lay.layer_offset(l)) + fm.tail_off,
                                            lay.gguf_nvfp4_tails[idx].data(), 16);
                        }
                    }
                }
                bytes += from_gguf ? n * blob :
                    (e1 == lay.n_expert ? lay.layer_offset(l) + lay.layer_bytes(l) : lay.blob_offset(l, e1)) -
                        lay.blob_offset(l, e0);
                e0 = e1;
            }
        }
    };
    std::vector<std::thread> pool;
    for (int i = 1; i < threads; ++i) pool.emplace_back(worker);
    worker();
    for (auto& t : pool) t.join();
    if (bad) {
        st.ok = false;
        st.error = "short read or unreadable file while reading the dropped experts again";
        return st;
    }
    st.bytes = bytes.load();
    st.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return st;
}
}  // namespace

LoadStats load_experts_gguf(const std::string& gguf, uint8_t* dst,
                            const strata::kernels::cpu::ExpertLayout& lay, int threads) {
    std::vector<uint8_t*> layers;
    layers.reserve((size_t) lay.n_layers);
    for (int64_t l = 0; l < lay.n_layers; ++l) layers.push_back(dst + lay.layer_offset(l));
    return load_experts_gguf(gguf, layers, lay, threads);
}

ArenaExpertSource::~ArenaExpertSource() { close(); }

bool ArenaExpertSource::register_on(int device, std::string& err) {
    return arena_ == nullptr || static_cast<PinnedArena*>(arena_)->register_on(device, err);
}

void ArenaExpertSource::hold_registration(int device) {
    if (arena_ != nullptr) static_cast<PinnedArena*>(arena_)->hold_registration(device);
}

bool ArenaExpertSource::registered_on(int device) const {
    return arena_ != nullptr && static_cast<PinnedArena*>(arena_)->registered_on(device);
}

namespace {
// XESTRATA_ARENA_HOST_USM=auto: a 16 MiB arena built both ways, copied to the device in turn; host USM is taken only
// when its copies are 2% faster (a tie keeps the mapping: the OS can take a mapping's pages back, host USM's not).  Host USM is the form GPU kernels read on a runtime whose registration is for
// copies only (Level Zero's), but its memory is the GPU driver's, which the OS cannot take back when RAM runs short
// (issue #10), so it is not taken for a "may be needed".
bool arena_host_usm_faster() {
    // Heterogeneous runtimes (e.g. Level Zero + CUDA) cannot cross-register another driver's host USM allocation;
    // keep the standard registered mmap mapping so every GPU can register it (mirrors PinnedArena::to_host_usm).
    const auto cur_be = Runtime::get().device().get_backend();
    for (int d = 0; d < Runtime::count(); ++d) {
        if (Runtime::at(d).device().get_backend() != cur_be) {
            static bool said = false;
            if (!said) {
                said = true;
                std::fprintf(stderr, "xestrata: the expert arena: mixed GPU runtimes present: keeping the registered "
                                     "mapping so every GPU can register it\n");
            }
            return false;
        }
    }
    static const bool picked = [] {
        constexpr uint64_t kProbe = 16ull << 20;
        const std::vector<uint64_t> bounds{0, kProbe};
        std::unique_ptr<PinnedArena> mapped, host;
        try {
            mapped = std::make_unique<PinnedArena>(kProbe, bounds, (uint64_t) 0, false);
            host = std::make_unique<PinnedArena>(kProbe, bounds, (uint64_t) 0, true);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "xestrata: the expert arena: the host USM timing: %s: the registered mapping\n", e.what());
            return false;
        }
        void* dst = nullptr;
        if (!strata::gpu::alloc_device(&dst, (size_t) kProbe)) {
            std::fprintf(stderr, "xestrata: the expert arena: the host USM timing: no device memory for 16 MiB\n");
            return false;
        }
        auto one = [dst](PinnedArena& a) {
            double best = 1e30;
            for (int i = 0; i < 5; ++i) {
                const auto t0 = std::chrono::steady_clock::now();
                const bool ok = strata::gpu::copy_async(dst, a.at(0), (size_t) kProbe, nullptr) &&
                                strata::gpu::stream_sync(nullptr);
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                if (!ok) return -1.0;
                best = std::min(best, ms);
            }
            return best;
        };
        const double m = one(*mapped), h = one(*host);
        strata::gpu::free(dst);
        if (m < 0 || h < 0) {
            std::fprintf(stderr, "xestrata: the expert arena: the host USM timing failed (%s): the registered mapping\n",
                         strata::gpu::last_error());
            return false;
        }
        const bool on = h < m * 0.98;   // a tie keeps the mapping: the OS can take its pages back, host USM's not
        std::fprintf(stderr, "xestrata: the expert arena, 16 MiB to the device: the registered mapping %.2f ms, host USM "
                             "%.2f ms: %s (XESTRATA_ARENA_HOST_USM=0/1 picks one)\n", m, h,
                     on ? "host USM" : "the registered mapping");
        return on;
    }();
    return picked;
}
}  // namespace

bool ArenaExpertSource::open(const std::string& pack_dir, int64_t n_layers, int64_t n_expert, int threads,
                             std::string& err, const std::string& shared_arena_file) {
    close();
    // plan v0.3 P6: the layout (canonical, or a native pack's per-layer blobs) was loaded by the driver
    const strata::kernels::cpu::ExpertLayout& lay = strata::kernels::cpu::expert_layout();
    if (lay.n_layers != n_layers || lay.n_expert != n_expert) {
        err = "ArenaExpertSource: the expert layout was loaded for a different geometry";
        return false;
    }
    const std::string path = pack_dir + (lay.mixed() ? "/experts.v2.bin" : "/experts.bin");
    const int64_t blob = (int64_t) lay.max_blob;
    const uint64_t want = lay.total;

    // plan v0.3 P6: no experts.bin in a native pack -> the experts come straight from the GGUF
    const bool from_gguf = !std::ifstream(path, std::ios::binary) && lay.native && !lay.mixed() &&
                           !lay.gguf_off.empty() && !gguf_.empty();
    // SIZE CHECK BEFORE THE ALLOCATION, not after.  A wrong pack should name the two numbers rather than spend
    // 34 GB and a minute of loading first.
    if (!from_gguf) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) { err = "ArenaExpertSource: cannot open " + path; return false; }
        const uint64_t got = (uint64_t) f.tellg();
        if (got != want && got != want + (uint64_t) blob) {   // + one blob: STRATA_ARENA_MMAP's padded file
            char buf[400];
            std::snprintf(buf, sizeof buf,
                          "ArenaExpertSource: %s is %llu B but %lld layers x %lld experts (blobs up to %lld B) "
                          "make %llu B - this is not the pack this geometry came from",
                          path.c_str(), (unsigned long long) got, (long long) n_layers, (long long) n_expert,
                          (long long) blob, (unsigned long long) want);
            err = buf;
            return false;
        }
    }

    // STRATA_ARENA_MMAP (a small-RAM machine whose GPUs hold most experts): the arena is the pack's experts.bin
    // mapped READ-ONLY - not locked, not pinned.  The page cache keeps what the CPU pool and the prompt path
    // actually read (the experts no VRAM cache holds) and gives back the rest under memory pressure; a page
    // dropped is re-read from the file, so a result never depends on what is resident.  The GPUs then get no
    // mapped alias: run with --pcie-frac 0.  The first start writes experts.bin (arena layout, padded by one blob
    // so a whole-slot copy may start at any expert), later ones map it.
    // Unset/auto: the map when the packed file is there and the RAM has no room for the arena plus 2 GiB (the memory
    // case it is for).  The file itself is written only when asked: 34 GB once, more than a start may spend on it.
#if defined(_WIN32)
    const int arena_mmap_want = 0;   // POSIX mmap/madvise: Linux only for now
#else
    const int arena_mmap_want = strata::env_auto("ARENA_MMAP");
    uint64_t map_file_bytes = 0;
    {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (f) map_file_bytes = (uint64_t) f.tellg();
    }
    const bool map_file = map_file_bytes == want + (uint64_t) blob;
    bool arena_mmap = arena_mmap_want == 1;
    if (arena_mmap_want < 0) {
        uint64_t have = 0;
        detail::HostMemory hm;
        if (detail::host_available_memory(hm)) have = hm.available;
        const bool low = have != 0 && have < want + (uint64_t) blob + (2ull << 30);
        arena_mmap = map_file && low;
        if (map_file)
            std::fprintf(stderr, "xestrata: the expert arena: %s from %s (%.2f GiB available for a %.2f GiB arena; "
                                 "XESTRATA_ARENA_MMAP=0/1 picks one)\n",
                         arena_mmap ? "mapped read-only" : "read into RAM", path.c_str(), (double) have / 1073741824.0,
                         (double) (want + (uint64_t) blob) / 1073741824.0);
    }
    if (arena_mmap) {
        const uint64_t file_bytes = want + (uint64_t) blob;
        const uint64_t have = map_file_bytes;
        if (have == file_bytes) {
            const int fd = ::open(path.c_str(), O_RDONLY);
            void* v = fd >= 0 ? mmap(nullptr, (size_t) file_bytes, PROT_READ, MAP_SHARED, fd, 0) : MAP_FAILED;
            if (fd >= 0) ::close(fd);
            if (v == MAP_FAILED) { err = "ArenaExpertSource: mmap of " + path + " failed"; return false; }
            map_ = v;
            map_bytes_ = file_bytes;
            base_ = (const uint8_t*) v;
            pinned_bytes_ = 0;
            dev_slice_.clear();
            slice_bytes_ = 0;
            blobs_ = n_layers * n_expert;
            n_expert_ = n_expert;
            reads_ = 0;
            note_ = "mapped read-only from " + path + " (XESTRATA_ARENA_MMAP: not locked, not pinned)";
            gib_per_s_ = 0.0;
            load_seconds_ = load_read_s_ = load_copy_s_ = 0.0;
            record_inputs(path, gguf_, lay, from_gguf);   // session files: the mapped experts.bin is a model input
            return true;
        }
    }
#endif
    // #633: THE RAM BEFORE THE ALLOCATION.  On Linux the arena is an anonymous mapping that succeeds whatever the host
    // has; its pages are committed as the load writes them, so a container whose memory limit is below the arena was
    // killed by the OOM killer part-way through the load, without a message.  A hard cgroup limit below it is
    // certain to end that way: refused, with the numbers.  Less RAM available than the arena (another program, an
    // engine still exiting) is only a warning - the OS may make room - per the recommend-not-force rule.
    ram_warning_.clear();
    // (a shared arena, --shared-expert-arena, may already be in RAM for another engine: not checked)
    if (detail::HostMemory hm; shared_arena_file.empty() && detail::host_available_memory(hm)) {
        const uint64_t need = want + (uint64_t) blob;
        // A cgroup limit below the arena itself.  The callers judge the limit with the arena's headroom and take the
        // low-RAM start when it does not fit (generate.cpp, plain_model.cpp); a start that asks for the arena anyway
        // (XESTRATA_ARENA_LOW_RAM=keep, a shared arena another engine filled) is refused here, as before, rather than
        // killed by the cgroup OOM killer part-way through the load.
        const double gib = 1073741824.0;
        char buf[512];
        if (hm.cgroup_limit < need) {
            std::snprintf(buf, sizeof buf,
                          "ArenaExpertSource: the expert arena needs %.2f GiB of RAM but this process's memory limit "
                          "(cgroup memory.max / memory.limit_in_bytes) is %.2f GiB: it would be killed while loading. "
                          "Raise the container's limit, or run with less RAM: --mmap-experts with "
                          "--resident-budget-gib N keeps only the hottest experts in RAM",
                          (double) need / gib, (double) hm.cgroup_limit / gib);
            err = buf;
            return false;
        }
        if (hm.available < need) {
            // upstream 07d5ecfac (#4051): the shortfall is often an engine that was still exiting, a few seconds from
            // giving its RAM back: wait for it, not for ever, and say so.  STRATA_ARENA_RAM_WAIT_S changes the seconds
            // (0 loads at once).  The load then goes on either way - it only warns.
            double wait_s = 20.0;
            if (const char* w = strata::env_get("ARENA_RAM_WAIT_S"); w != nullptr && w[0] != '\0') {
                char* end = nullptr;
                const double v = std::strtod(w, &end);
                if (end != w && *end == '\0' && v >= 0.0 && v <= 3600.0) wait_s = v;
            }
            double waited = 0.0;
            uint64_t avail = hm.available;
            if (wait_s > 0.0) {
                const bool came = detail::wait_for_ram(
                    need, wait_s, 0.25, 5.0,
                    [](uint64_t& a) {
                        detail::HostMemory h;
                        if (!detail::host_available_memory(h)) return false;
                        a = h.available;
                        return true;
                    },
                    [](double s) { std::this_thread::sleep_for(std::chrono::duration<double>(s)); },
                    [&](double w, uint64_t a) {
                        std::fprintf(stderr, "xestrata generate: the expert arena needs %.2f GiB of RAM and %.2f GiB is "
                                             "available; waiting up to %.0f s for it (another engine still exiting?) - "
                                             "%.0f s so far (XESTRATA_ARENA_RAM_WAIT_S changes this)\n",
                                     (double) need / gib, (double) a / gib, wait_s, w);
                    },
                    waited, avail);
                if (came)
                    std::fprintf(stderr, "xestrata generate: %.2f GiB of RAM is available now (after %.1f s): loading the "
                                         "expert arena\n", (double) avail / gib, waited);
                hm.available = avail;
            }
            if (hm.available < need) {
                std::snprintf(buf, sizeof buf,
                              "the expert arena needs %.2f GiB of RAM but %.2f GiB is available (%.2f GiB short%s): the "
                              "load may swap or be stopped by the OS%s. Close other programs, or run with less RAM: "
                              "--mmap-experts with --resident-budget-gib N",
                              (double) need / gib, (double) hm.available / gib, (double) (need - hm.available) / gib,
                              waited > 0.0 ? ", after waiting" : "",
                              hm.available < need / 2 ? " - with this little room the whole machine can stall in "
                                                        "memory reclaim until it is restarted; on Linux a systemd "
                                                        "MemoryHigh= below the RAM keeps one program from taking all "
                                                        "of it" : "");
                ram_warning_ = buf;
            }
        }
    }

    // The registrations for device copies end at expert starts, so no expert straddles two: a layer larger than the
    // device's largest allocation is cut inside (IQ3_XXS's on the RX 9060 XT; a copy across two registrations failed
    // there with an invalid value).  The arena is one blob longer than the file: a copy of a whole VRAM slot (the
    // largest blob) may then start at any expert.
    std::vector<uint64_t> bounds, loff, lbytes, cuts;
    for (int64_t l = 0; l < n_layers; ++l) {
        bounds.push_back(lay.layer_offset(l));
        loff.push_back(lay.layer_offset(l));
        lbytes.push_back(lay.layer_bytes(l));
        for (int64_t e = 0; e < n_expert; ++e) cuts.push_back(lay.blob_offset(l, e));
    }
    bounds.push_back(want);
    cuts.push_back(want);
    // STRATA_ARENA_HOST_USM=1: every layer in its own host USM block, which GPU kernels can read (the PCIe share).
    // Without it the one registered mapping, moved into host USM later only when the measured split reads experts
    // over PCIe and the runtime's registration is for copies only (Level Zero's): make_kernel_readable.  Unset/auto:
    // the faster container for a copy to the device, timed once (above); a shared arena stays a mapping.
    const int host_usm_want = strata::env_auto("ARENA_HOST_USM");
    const bool host_usm = host_usm_want >= 0 ? host_usm_want == 1
                                            : shared_arena_file.empty() && arena_host_usm_faster();
    if (!shared_arena_file.empty() && host_usm) {
        err = "shared arena cannot use layer-separated host USM"; return false;
    }
    uint64_t pack_hash = 0;
    if (!shared_arena_file.empty() && !shared_arena_pack_hash(pack_dir, path, gguf_, lay, pack_hash, err)) return false;
    // Release any reclaimable self-mmap pages and clean OS page cache before pinning the expert arena.
    (void) strata::core::release_all_reclaimable_mappings();
    (void) strata::platform::prepare_ram_for_pin(want + (2ull << 30));
    PinnedArena* a = nullptr;
    try {
        a = shared_arena_file.empty()
            ? new PinnedArena(want + (uint64_t) blob, bounds, (uint64_t) blob, host_usm, cuts)
            : new PinnedArena(want + (uint64_t) blob, bounds, 0, shared_arena_file, pack_hash, cuts);
    } catch (const std::exception& e) {
        // a runtime without the registration (intel/llvm's CUDA adapter has no urUSMImportExp) takes host USM
        if (!shared_arena_file.empty() || (host_usm && host_usm_want >= 0)) {
            err = std::string("ArenaExpertSource: ") + e.what();
            return false;
        }
        const bool alternate_usm = !host_usm;
        std::fprintf(stderr, "xestrata: %s; the expert arena tries %s instead\n", e.what(),
                     alternate_usm ? "host USM" : "registered mapping");
        try {
            a = new PinnedArena(want + (uint64_t) blob, bounds, (uint64_t) blob, alternate_usm, cuts);
        } catch (const std::exception& e2) {
            err = std::string("ArenaExpertSource: ") + e.what() + "; alternate arena: " + e2.what();
            return false;
        }
    }
    if (!a->valid()) {
        delete a;
        err = "ArenaExpertSource: the arena could not be reserved (" + std::to_string(want) + " B)";
        return false;
    }
    std::vector<uint8_t*> ldst;
    ldst.reserve((size_t) n_layers);
    for (int64_t l = 0; l < n_layers; ++l) ldst.push_back(a->at(lay.layer_offset(l)));
    LoadStats st;
    uint64_t reloaded = 0;
    try {
        const bool fill = a->begin_shared_population();
        if (fill && !a->shared_missing().empty()) {
            // an engine before this one dropped its coldest experts from the shared arena (drop_cold): those alone
            st = load_expert_units(path, gguf_, from_gguf, ldst, lay, a->shared_missing(), threads);
            reloaded = st.bytes;
            if (st.ok) { st.bytes = want; a->publish_shared(); }
        } else if (fill) {
            st = from_gguf ? load_experts_gguf(gguf_, ldst, lay, threads)
                           : load_experts_ranges(path, ldst, loff, lbytes, threads, /*chunk=*/8u << 20);
            if (st.ok && st.bytes == want) a->publish_shared();
        } else { st.bytes = want; st.layers = (uint64_t) n_layers; }
    } catch (const std::exception& e) {
        delete a; err = std::string("ArenaExpertSource: ") + e.what(); return false;
    }
    if (!st.ok) {
        delete a;
        err = "ArenaExpertSource: the expert load was refused: " + (st.error.empty() ? std::string("unknown") : st.error);
        return false;
    }
    if (st.bytes != want) {
        delete a;
        err = "ArenaExpertSource: the load read " + std::to_string(st.bytes) + " B of " + std::to_string(want);
        return false;
    }
    // the first start asked for: write experts.bin for the mapped starts after this one - only when the drive has room
    // for it and 2 GiB more (a full drive fails other writes too); otherwise this start says so and runs pinned as
    // before
    std::error_code space_ec;
    const bool write_map_file = arena_mmap_want == 1 && from_gguf;
    const uint64_t free_disk = write_map_file ? (uint64_t) std::filesystem::space(
        std::filesystem::path(path).parent_path(), space_ec).available : 0;
    const bool room = !space_ec && free_disk >= want + (uint64_t) blob + (2ull << 30);
    if (write_map_file && !room)
        std::fprintf(stderr, "xestrata generate: XESTRATA_ARENA_MMAP: NOT writing %s - %.1f GiB free on that drive, it needs "
                             "%.1f GiB plus 2 GiB to spare; this start keeps the arena in RAM\n", path.c_str(),
                     (double) free_disk / 1073741824.0, (double) (want + (uint64_t) blob) / 1073741824.0);
    if (write_map_file && room) {
        const std::string tmp = path + ".tmp";
        std::FILE* f = std::fopen(tmp.c_str(), "wb");
        bool ok = f != nullptr && std::fwrite(a->data(), 1, (size_t) want, f) == (size_t) want;
        if (ok) {
            std::vector<uint8_t> pad((size_t) blob, 0);
            ok = std::fwrite(pad.data(), 1, pad.size(), f) == pad.size();
        }
        if (f) ok = std::fclose(f) == 0 && ok;
        if (ok) ok = std::rename(tmp.c_str(), path.c_str()) == 0;
        if (!ok) std::remove(tmp.c_str());
        std::fprintf(stderr, "xestrata generate: XESTRATA_ARENA_MMAP: %s %s (the next start maps it)\n",
                     ok ? "wrote" : "could NOT write", path.c_str());
    }
    a->hold_in_place();   // filled: locking or pinning it now does not zero it before the load (#42)
    arena_ = a;
    base_ = a->data();
    pinned_bytes_ = a->registered_bytes;
    // plan v0.3 P6: device aliases of the mapped registration, for the PCIe share of the misses
    dev_slice_.clear();
    slice_bytes_ = a->slice_bytes;
    // Windows: CUDA gives registered memory a device address of its own, not the host's (the RTX 3050 Laptop read the
    // host address and faulted), so a registration there is for copies only, as Level Zero's: make_kernel_readable
    // moves the arena into host USM when the PCIe share needs it.  Host USM is the same address on both sides.
#if defined(_WIN32)
    if (a->registered_bytes > 0 && !a->layer_base.empty()) {
#else
    if (a->registered_bytes > 0) {
#endif
        std::vector<uint64_t> starts = a->slice_bytes > 0 ? a->slice_starts : std::vector<uint64_t>{0};
        for (uint64_t off : starts) {
            void* d = nullptr;
            if (!strata::gpu::device_pointer(&d, (void*) a->at(off))) {
                dev_slice_.clear();
                break;
            }
            dev_slice_.push_back((const uint8_t*) d);
        }
    }
    blobs_ = n_layers * n_expert;
    n_expert_ = n_expert;
    reads_ = 0;
    note_ = a->note;
    if (reloaded > 0) {
        char buf[200];
        std::snprintf(buf, sizeof buf, "; the rest was in the shared arena: %.2f GiB of experts an engine before this one "
                                       "dropped read again in %.1f s", (double) reloaded / 1073741824.0, st.seconds);
        note_ += buf;
    }
    gib_per_s_ = st.gib_per_second();
    load_seconds_ = st.seconds;
    load_read_s_ = st.read_seconds;
    load_copy_s_ = st.copy_seconds;
    record_inputs(path, gguf_, lay, from_gguf);
    return true;
}

bool ArenaExpertSource::drop_cold(uint64_t want_bytes, const std::vector<std::pair<int32_t, int32_t>>& ranked,
                                  std::vector<std::pair<uint64_t, uint64_t>>& ranges, uint64_t& dropped,
                                  std::string& err) {
    ranges.clear();
    dropped = 0;
    if (arena_ == nullptr) { err = "the experts are not in an arena"; return false; }
    const strata::kernels::cpu::ExpertLayout& lay = strata::kernels::cpu::expert_layout();
    const int64_t units = lay.n_layers * lay.n_expert;
    // the coldest first: the pairs the profile does not rank (the last layer first), then the ranked ones from the end
    std::vector<uint8_t> seen((size_t) units, 0);
    for (const auto& [l, e] : ranked)
        if (l >= 0 && l < lay.n_layers && e >= 0 && e < lay.n_expert) seen[(size_t) (l * lay.n_expert + e)] = 1;
    std::vector<int64_t> order;
    order.reserve((size_t) units);
    for (int64_t u = units - 1; u >= 0; --u)
        if (!seen[(size_t) u]) order.push_back(u);
    for (auto it = ranked.rbegin(); it != ranked.rend(); ++it)
        if (it->first >= 0 && it->first < lay.n_layers && it->second >= 0 && it->second < lay.n_expert) {
            const int64_t u = (int64_t) it->first * lay.n_expert + it->second;
            if (seen[(size_t) u] == 1) { seen[(size_t) u] = 2; order.push_back(u); }
        }
    std::vector<uint8_t> bits((size_t) ((units + 7) / 8), 0);
    for (int64_t u : order) {
        if (dropped >= want_bytes) break;
        bits[(size_t) (u / 8)] |= (uint8_t) (1u << (u % 8));
        dropped += lay.blob_bytes(u / lay.n_expert, u % lay.n_expert);
    }
    if (dropped == 0) return true;
    auto* a = (PinnedArena*) arena_;
    if (!a->mark_shared_dropped(bits, err)) { dropped = 0; return false; }
    // the file's ranges, adjacent experts as one (the server punches them out of the file once this engine ended)
    const uint64_t head = PinnedArena::shared_header_bytes();
    for (int64_t u = 0; u < units; ++u) {
        if (!(bits[(size_t) (u / 8)] >> (u % 8) & 1)) continue;
        const int64_t l = u / lay.n_expert, e = u % lay.n_expert;
        const uint64_t off = head + lay.blob_offset(l, e), n = lay.blob_bytes(l, e);
        if (!ranges.empty() && ranges.back().first + ranges.back().second == off) ranges.back().second += n;
        else ranges.emplace_back(off, n);
    }
    return true;
}

bool arena_drop_command(ArenaExpertSource& arena, const std::string& line,
                        const std::vector<std::pair<int32_t, int32_t>>& ranked, std::string& answer, std::string& err) {
    const std::string head = "ARENA DROP ";
    char* end = nullptr;
    const long long mib = line.rfind(head, 0) == 0 ? std::strtoll(line.c_str() + head.size(), &end, 10) : -1;
    if (mib < 0 || end == nullptr || *end != ' ' || end[1] == '\0') {
        err = "expected: ARENA DROP <mib> <file>";
        return false;
    }
    const std::string file = end + 1;
    std::vector<std::pair<uint64_t, uint64_t>> ranges;
    uint64_t dropped = 0;
    if (!arena.drop_cold((uint64_t) mib << 20, ranked, ranges, dropped, err)) return false;
    std::ofstream out(file, std::ios::trunc);
    for (const auto& [off, n] : ranges) out << off << ' ' << n << '\n';
    out.close();
    if (!out) { err = "ARENA DROP: cannot write " + file; return false; }
    answer = "ARENA dropped_mib=" + std::to_string(dropped >> 20) + " ranges=" + std::to_string(ranges.size());
    return true;
}

void ArenaExpertSource::close() {
#if !defined(_WIN32)
    if (map_ != nullptr) munmap(map_, (size_t) map_bytes_);
#endif
    map_ = nullptr;
    map_bytes_ = 0;
    inputs_.clear();
    if (arena_ != nullptr) {
        delete (PinnedArena*) arena_;
        arena_ = nullptr;
    }
    base_ = nullptr;
    blobs_ = 0;
    n_expert_ = 0;
}

uint64_t ArenaExpertSource::unpin_under_pressure(uint64_t target_bytes, std::string& out_note) {
    out_note.clear();
    if (arena_ == nullptr) return 0;
    auto* a = static_cast<PinnedArena*>(arena_);
    const uint64_t freed = a->unpin_tail(target_bytes, out_note);
    if (freed > 0) pinned_bytes_ = a->registered_bytes;
    return freed;
}

uint64_t maybe_unpin_on_ram_pressure(ExpertSource* src, uint64_t need_bytes, std::string& note) {
    note.clear();
    if (src == nullptr) return 0;
    static const uint64_t low_water = [] {
        const char* e = strata::env_get("RAM_UNPIN_LOW_MIB");
        if (e != nullptr && e[0] != '\0') {
            const long long v = std::strtoll(e, nullptr, 10);
            return v > 0 ? static_cast<uint64_t>(v) << 20 : uint64_t{0};
        }
        return uint64_t{2048} << 20;
    }();
    if (low_water == 0) return 0;
    detail::HostMemory hm;
    if (!detail::host_available_memory(hm) || hm.available == 0) return 0;
    const uint64_t threshold = low_water + need_bytes;
    if (hm.available >= threshold) return 0;
    const uint64_t want = threshold - hm.available;
    return src->unpin_under_pressure(want, note);
}

bool startup_retry_enabled() {
    static const bool on = [] {
        const char* e = strata::env_get("STARTUP_RETRY");
        return e == nullptr || e[0] != '0';
    }();
    return on;
}

void ArenaExpertSource::prefetch(int64_t layer, int64_t expert) {
#if defined(_WIN32)
    (void) layer; (void) expert;
#else
    if (map_ == nullptr || layer < 0 || expert < 0 || expert >= n_expert_) return;
    const auto& lay = strata::kernels::cpu::expert_layout();
    if (layer >= lay.n_layers) return;
    const uint64_t off = lay.blob_offset(layer, expert) & ~(uint64_t) 4095;
    const uint64_t end = lay.blob_offset(layer, expert) + lay.blob_bytes(layer, expert);
    madvise((uint8_t*) map_ + off, (size_t) (end - off), MADV_WILLNEED);
#endif
}

// Only the pages wholly inside the blob: a page shared with a neighbour the CPU may still read stays.  MADV_DONTNEED
// unmaps them from this process; they stay in the page cache as clean, unmapped pages - the first the kernel takes
// back under pressure, and a minor fault away when the CPU needs the expert again (an adaptive swap evicts it).
// Dropping them from the cache too (POSIX_FADV_DONTNEED) made every eviction a re-read from the disk: ~200 major
// faults a second in decode, +8 ms a window.  The memory the arena used to hold was never the cache itself but
// ROCclr's pin-in-place locks on it (see main) - locked pages are the ones the kernel cannot take back.
uint64_t ArenaExpertSource::release(int64_t layer, int64_t expert) {
    if (map_ == nullptr || layer < 0 || expert < 0 || expert >= n_expert_) return 0;
    const auto& lay = strata::kernels::cpu::expert_layout();
    if (layer >= lay.n_layers) return 0;
    return (uint64_t) strata::core::release_mapped_pages(
        static_cast<const uint8_t*>(map_) + lay.blob_offset(layer, expert), (size_t) lay.blob_bytes(layer, expert));
}

bool ArenaExpertSource::pinned(int64_t layer, int64_t expert) const {
    if (base_ == nullptr || layer < 0 || expert < 0 || expert >= n_expert_) return false;
    const auto& lay = strata::kernels::cpu::expert_layout();
    return layer < lay.n_layers && lay.blob_offset(layer, expert) + lay.blob_bytes(layer, expert) <= pinned_bytes_;
}

bool ArenaExpertSource::make_kernel_readable(std::string& err) {
    if (!dev_slice_.empty()) return true;
    if (arena_ == nullptr) { err = "the arena is a file mapping"; return false; }
    auto* a = static_cast<PinnedArena*>(arena_);
    // issue #10: the RAM available before each layer moves (UINT64_MAX when it cannot be read)
    const auto ram = [] {
        detail::HostMemory hm;
        return detail::host_available_memory(hm) ? hm.available : UINT64_MAX;
    };
    if (!a->to_host_usm(strata::kernels::cpu::expert_layout().max_blob, err, ram)) return false;
    base_ = a->data();
    pinned_bytes_ = a->registered_bytes;
    slice_bytes_ = a->slice_bytes;
    for (uint64_t off : a->slice_starts) {
        void* d = nullptr;
        if (!strata::gpu::device_pointer(&d, (void*) a->at(off))) {
            dev_slice_.clear();
            err = "the host USM blocks have no device address";
            return false;
        }
        dev_slice_.push_back((const uint8_t*) d);
    }
    note_ = a->note;
    return true;
}

const uint8_t* ArenaExpertSource::device_alias(int64_t layer, int64_t expert) const {
    if (dev_slice_.empty() || !pinned(layer, expert)) return nullptr;
    const auto& lay = strata::kernels::cpu::expert_layout();
    if (slice_bytes_ == 0) return dev_slice_[0] + lay.blob_offset(layer, expert);
    // one registration slice per layer
    if ((size_t) layer >= dev_slice_.size()) return nullptr;
    return dev_slice_[(size_t) layer] + lay.blob_offset(layer, expert) - lay.layer_offset(layer);
}

const uint8_t* ArenaExpertSource::blob(int64_t layer, int64_t expert) {
    if (base_ == nullptr) return nullptr;
    if (layer < 0 || expert < 0 || expert >= n_expert_) return nullptr;
    const int64_t idx = layer * n_expert_ + expert;
    if (idx < 0 || idx >= blobs_) return nullptr;
    ++reads_;
    // Pointer arithmetic into resident memory.  No fault, no copy, no mapping - which is the entire point of
    // this class over `FileExpertSource`.
    const uint64_t off = strata::kernels::cpu::expert_layout().blob_offset(layer, expert);
    return arena_ != nullptr ? ((const PinnedArena*) arena_)->at(off) : base_ + off;   // else STRATA_ARENA_MMAP's map
}

const uint8_t* ArenaExpertSource::blob_at(int64_t layer, int64_t expert) const {
    if (base_ == nullptr || layer < 0 || expert < 0 || expert >= n_expert_) return nullptr;
    const int64_t idx = layer * n_expert_ + expert;
    if (idx < 0 || idx >= blobs_) return nullptr;
    const uint64_t off = strata::kernels::cpu::expert_layout().blob_offset(layer, expert);
    return arena_ != nullptr ? ((const PinnedArena*) arena_)->at(off) : base_ + off;
}

// ================================ FORESIGHT SWAP SPACE (XESTRATA_FS_SLOTS) ================================

bool ForesightSwap::init(int slots_per_layer, int64_t layers, int64_t experts, const std::vector<int>& card_of_layer,
                         const std::vector<int>& devices, std::string& err) {
    if (slots_per_layer <= 0 || slots_per_layer > 1024 || layers <= 0 || layers > 4096 ||
        experts <= 0 || experts > 65536) {
        err = "ForesightSwap: invalid dimensions";
        return false;
    }
    slots = slots_per_layer;
    n_layers = layers;
    n_expert = experts;
    const size_t ns = static_cast<size_t>(layers) * static_cast<size_t>(slots_per_layer);
    if (ns == 0 || ns > size_t{4096} * 1024u) {
        err = "ForesightSwap: slot count out of bounds";
        return false;
    }
    slot.reset(new Slot[ns]);
    where.assign((size_t) (layers * experts), -1);
    miss_cnt.assign((size_t) (layers * experts), 0);
    miss_at.assign((size_t) (layers * experts), 0);
    layer_card = card_of_layer;
    layer_dev.resize((size_t) layers);
    card_dev = devices;
    card_stream.assign(devices.size(), nullptr);
    card_mem.assign(devices.size(), nullptr);
    card_round.assign(devices.size(), ~0ull);
    card_used.assign(devices.size(), 0);
    const auto& lay = strata::kernels::cpu::expert_layout();
    for (size_t c = 0; c < devices.size(); ++c) {
        uint64_t bytes = 0;
        for (int64_t l = 0; l < layers; ++l) {
            if (card_of_layer[(size_t) l] != (int) c) continue;
            const uint64_t bb = lay.mixed() ? lay.max_blob : (uint64_t) lay.blob_bytes(l);
            bytes += (uint64_t) slots * bb;
        }
        if (bytes == 0) continue;
        const OnDevice on(devices[c]);
        card_mem[c] = strata::gpu::alloc_device((size_t) bytes);
        card_stream[c] = card_mem[c] != nullptr ? strata::gpu::stream_create_copy() : nullptr;
        if (card_mem[c] == nullptr || card_stream[c] == nullptr) {
            err = "cannot allocate " + std::to_string(bytes >> 20) + " MiB on GPU " + std::to_string(devices[c]) +
                  " (raise --vram-reserve-mib by about that much)";
            return false;
        }
        uint64_t off = 0;
        for (int64_t l = 0; l < layers; ++l) {
            if (card_of_layer[(size_t) l] != (int) c) continue;
            layer_dev[(size_t) l] = devices[c];
            const uint64_t bb = lay.mixed() ? lay.max_blob : (uint64_t) lay.blob_bytes(l);
            for (int s2 = 0; s2 < slots; ++s2) {
                Slot& sl = slot[(size_t) (l * slots + s2)];
                sl.dptr = (unsigned long long) ((uint8_t*) card_mem[c] + off);
                sl.slot_bytes = bb;
                sl.bytes = bb;
                if (!strata::gpu::event_create(&sl.ev, false)) {
                    err = "cannot create the copy events";
                    return false;
                }
                off += bb;
            }
        }
    }
    filler_ = std::thread([this] { fill_loop(); });
    return true;
}

ForesightSwap::~ForesightSwap() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    cv_.notify_all();
    if (filler_.joinable()) filler_.join();
    if (slot) {
        for (int64_t i = 0; i < n_layers * slots; ++i) {
            if (slot[(size_t) i].ev != nullptr) {
                const OnDevice on(layer_dev[(size_t) (i / slots)]);
                strata::gpu::event_destroy(slot[(size_t) i].ev);
                slot[(size_t) i].ev = nullptr;
            }
        }
    }
    for (size_t c = 0; c < card_dev.size(); ++c) {
        const OnDevice on(card_dev[c]);
        if (card_stream[c] != nullptr) (void) strata::gpu::stream_sync(card_stream[c]);
        if (card_mem[c] != nullptr) strata::gpu::free(card_mem[c]);
        if (card_stream[c] != nullptr) strata::gpu::stream_destroy(card_stream[c]);
    }
}

void ForesightSwap::fill_loop() {
    strata::platform::name_this_thread("xs-fsfill");
    strata::aux_cpus::pin_io_thread();
    for (;;) {
        int64_t idx = -1;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return stop_ || !queue_.empty(); });
            if (stop_) return;
            idx = queue_.front();
            queue_.pop_front();
        }
        Slot& sl = slot[(size_t) idx];
        const int64_t l = idx / slots;
        const OnDevice on(layer_dev[(size_t) l]);
        strata::gpu::Stream s = card_stream[(size_t) layer_card[(size_t) l]];
        if (!strata::gpu::copy_async((void*) sl.dptr, sl.src, (size_t) sl.bytes, s, "foresight swap", (int) l) ||
            !strata::gpu::event_record(sl.ev, s)) {
            if (!failed.exchange(true))
                std::fprintf(stderr, "xestrata serve: foresight swap: a copy failed (%s) - swap space off\n",
                             strata::gpu::last_error());
            continue;
        }
        sl.issued.store(true, std::memory_order_release);
    }
}

bool ForesightSwap::take(int64_t layer, int32_t expert, unsigned long long& ptr) {
    std::lock_guard<std::mutex> smu_lk(smu_);
    const int s = where[(size_t) (layer * n_expert + expert)];
    if (s < 0) return false;
    Slot& sl = slot[(size_t) (layer * slots + s)];
    if (!sl.ready) {
        if (!sl.loading || !sl.issued.load(std::memory_order_acquire)) { ++pending; return false; }
        const strata::gpu::Status q = strata::gpu::event_status(sl.ev);
        if (q != strata::gpu::Status::Done) {
            ++pending;
            return false;
        }
        sl.ready = true;
        sl.loading = false;
        if (verify) {
            std::vector<uint8_t> back((size_t) sl.bytes);
            const OnDevice on(layer_dev[(size_t) layer]);
            const bool same = strata::gpu::copy(back.data(), (const void*) sl.dptr, (size_t) sl.bytes) &&
                              std::memcmp(back.data(), sl.src, (size_t) sl.bytes) == 0;
            if (same) ++verify_ok;
            else {
                ++verify_bad;
                sl.ready = false;
                where[(size_t) (layer * n_expert + expert)] = -1;
                sl.expert = -1;
                return false;
            }
        }
    }
    sl.last_ref = completed.load(std::memory_order_acquire);
    ptr = sl.dptr;
    ++hits;
    return true;
}

void ForesightSwap::hold(int64_t layer, int32_t expert) {
    if (layer < 0 || layer >= n_layers || expert < 0 || expert >= n_expert) return;
    std::lock_guard<std::mutex> smu_lk(smu_);
    const size_t key = (size_t) (layer * n_expert + expert);
    const int s = where[key];
    where[key] = kHeld;
    if (s < 0) return;
    Slot& sl = slot[(size_t) (layer * slots + s)];
    sl.expert = kDropped;
    sl.ready = false;
    ++dropped;
}

void ForesightSwap::unhold(int64_t layer, int32_t expert) {
    if (layer < 0 || layer >= n_layers || expert < 0 || expert >= n_expert) return;
    std::lock_guard<std::mutex> smu_lk(smu_);
    int16_t& w = where[(size_t) (layer * n_expert + expert)];
    if (w == kHeld) w = -1;
}

void ForesightSwap::note_miss(ExpertSource* src, int64_t layer, int32_t expert) {
    std::lock_guard<std::mutex> smu_lk(smu_);
    request_locked(src, layer, expert, false);
}

void ForesightSwap::predict(ExpertSource* src, int64_t layer, int32_t expert) {
    if (layer < 0 || layer >= n_layers || expert < 0 || expert >= n_expert) return;
    std::lock_guard<std::mutex> smu_lk(smu_);
    request_locked(src, layer, expert, true);
}

void ForesightSwap::request_locked(ExpertSource* src, int64_t layer, int32_t expert, bool predicted_copy) {
    if (failed.load(std::memory_order_relaxed)) return;
    const size_t key = (size_t) (layer * n_expert + expert);
    if (where[key] != -1) return;
    const uint64_t now = completed.load(std::memory_order_acquire);
    if (admit > 1 && !predicted_copy) {
        if (now > miss_at[key] + 4) miss_cnt[key] = 0;
        miss_at[key] = now;
        if (miss_cnt[key] < 255) ++miss_cnt[key];
        if (miss_cnt[key] < admit) return;
    }
    const int c = layer_card[(size_t) layer];
    if (card_round[(size_t) c] != now) { card_round[(size_t) c] = now; card_used[(size_t) c] = 0; }
    if (card_used[(size_t) c] >= budget) { ++over_budget; return; }
    if (src == nullptr || !src->pinned(layer, expert)) return;
    const uint8_t* b = src->blob(layer, expert);
    if (b == nullptr) return;
    const uint64_t copy_bytes = strata::kernels::cpu::expert_layout().blob_bytes(layer, expert);
    int best = -1;
    uint64_t best_ref = ~0ull;
    for (int s = 0; s < slots; ++s) {
        Slot& sl = slot[(size_t) (layer * slots + s)];
        if (sl.loading) {
            if (sl.last_ref + (uint64_t) depth > now || !sl.issued.load(std::memory_order_acquire)) continue;
            if (strata::gpu::event_status(sl.ev) != strata::gpu::Status::Done) continue;
            sl.loading = false;
            sl.ready = true;
        }
        if (sl.expert == -1) { best = s; break; }
        if (sl.last_ref + (uint64_t) depth > now) continue;
        if (sl.last_ref < best_ref) { best_ref = sl.last_ref; best = s; }
    }
    if (best < 0) { ++busy; return; }
    Slot& sl = slot[(size_t) (layer * slots + best)];
    if (copy_bytes > sl.slot_bytes) return;
    if (sl.expert >= 0) where[(size_t) (layer * n_expert + sl.expert)] = -1;
    sl.expert = expert;
    sl.ready = false;
    sl.loading = true;
    sl.issued.store(false, std::memory_order_relaxed);
    sl.src = b;
    sl.bytes = copy_bytes;
    sl.last_ref = now;
    where[key] = (int16_t) best;
    ++card_used[(size_t) c];
    ++copies;
    if (predicted_copy) ++predicted;
    {
        std::lock_guard<std::mutex> lk(mu_);
        queue_.push_back(layer * slots + best);
    }
    cv_.notify_one();
}

std::string ForesightSwap::report() const {
    std::lock_guard<std::mutex> smu_lk(smu_);
    char buf[320];
    std::snprintf(buf, sizeof buf, "foresight swap: %llu experts served from the swap space, %llu copies (%llu from the "
                                   "router look-ahead), %llu not landed yet, %llu no free slot, %llu over budget",
                  (unsigned long long) hits, (unsigned long long) copies, (unsigned long long) predicted,
                  (unsigned long long) pending, (unsigned long long) busy, (unsigned long long) over_budget);
    std::string r = buf;
    if (dropped > 0) r += ", " + std::to_string(dropped) + " dropped by exchanges";
    if (verify) r += ", verified " + std::to_string(verify_ok) + " ok / " + std::to_string(verify_bad) + " BAD";
    return r;
}

ForesightSwap* foresight_swap_from_env(int64_t layers, int64_t experts, const std::vector<int>& card_of_layer,
                                       const std::vector<int>& devices) {
    const char* v = strata::env_get("FS_SLOTS");
    const int slots = v != nullptr ? (int) std::strtol(v, nullptr, 10) : 0;
    if (slots <= 0) return nullptr;
    const char* dp = strata::env_get("VERIFY_DEVICE_PLAN");
    const char* dh = strata::env_get("VERIFY_DEVICE_HITS");
    if ((dp != nullptr && std::strtol(dp, nullptr, 10) != 0) || (dh != nullptr && std::strtol(dh, nullptr, 10) != 0)) {
        std::fprintf(stderr, "xestrata serve: foresight swap: off beside XESTRATA_VERIFY_DEVICE_PLAN/HITS (the device "
                             "would plan resident layers without the host)\n");
        return nullptr;
    }
    auto* f = new ForesightSwap();
    auto env_int = [](const char* name, int def, int lo) {
        const char* e = strata::env_get(name);
        const int x = e != nullptr ? (int) std::strtol(e, nullptr, 10) : def;
        return x < lo ? lo : x;
    };
    f->budget = env_int("FS_BUDGET", 32, 1);
    f->admit = env_int("FS_ADMIT", 1, 1);
    f->depth = env_int("FS_DEPTH", 4, 2);
    f->verify = env_int("FS_VERIFY", 0, 0) != 0;
    std::string err;
    if (!f->init(std::min(slots, 64), layers, experts, card_of_layer, devices, err)) {
        std::fprintf(stderr, "xestrata serve: foresight swap: %s - swap space off\n", err.c_str());
        delete f;
        return nullptr;
    }
    std::fprintf(stderr, "xestrata serve: foresight swap: %d slots per layer on %zu card(s), up to %d copies per card and "
                         "window, admit after %d miss(es), reuse after %d windows\n",
                 f->slots, devices.size(), f->budget, f->admit, f->depth);
    return f;
}

}  // namespace strata::core
