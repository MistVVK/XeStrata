// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/platform/memory.cpp - see include/strata/platform/memory.hpp.
#include "strata/platform/memory.hpp"
#include "strata/platform/env.hpp"

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <winternl.h>
#include <d3dkmthk.h>
#include <dxgi1_4.h>
#include "strata/platform/working_set.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <system_error>
#else
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <sstream>
#include <system_error>
#include <thread>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <unistd.h>
#endif

namespace strata::platform {

namespace {
struct MemSpan {
    uintptr_t begin = 0;
    uintptr_t end = 0;
};

std::vector<MemSpan> merge_page_spans(const std::pair<const void*, uint64_t>* ranges, size_t count, uintptr_t page) {
    std::vector<MemSpan> iv;
    iv.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        if (ranges[i].first == nullptr || ranges[i].second == 0) continue;
        const uintptr_t addr = reinterpret_cast<uintptr_t>(ranges[i].first);
        const uintptr_t b = addr & ~(page - 1);
        const uintptr_t len = (uintptr_t) ranges[i].second;
        if (len > std::numeric_limits<uintptr_t>::max() - addr) continue;
        const uintptr_t raw_e = addr + len;
        const uintptr_t e = (raw_e > std::numeric_limits<uintptr_t>::max() - (page - 1))
                                ? (raw_e & ~(page - 1))
                                : ((raw_e + page - 1) & ~(page - 1));
        if (e > b) iv.push_back({b, e});
    }
    std::sort(iv.begin(), iv.end(), [](const MemSpan& a, const MemSpan& b) {
        return a.begin != b.begin ? a.begin < b.begin : a.end < b.end;
    });
    std::vector<MemSpan> out;
    out.reserve(iv.size());
    for (const MemSpan& s : iv) {
        if (!out.empty() && s.begin <= out.back().end) out.back().end = std::max(out.back().end, s.end);
        else out.push_back(s);
    }
    return out;
}
}  // namespace

#if defined(_WIN32)
namespace {
// Enables one privilege in this process's token (assigned privileges start disabled on interactive tokens).
void enable_privilege(LPCWSTR name) {
    HANDLE tok = nullptr;
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY, &tok)) return;
    TOKEN_PRIVILEGES tp{};
    tp.PrivilegeCount = 1;
    if (LookupPrivilegeValueW(nullptr, name, &tp.Privileges[0].Luid)) {
        tp.Privileges[0].Attributes = SE_PRIVILEGE_ENABLED;
        (void) AdjustTokenPrivileges(tok, FALSE, &tp, 0, nullptr, nullptr);
    }
    CloseHandle(tok);
}

// One process-wide ledger for the hard working-set minimum so released regions return their room instead of
// monotonically growing the minimum across every park/restore.
struct WorkingSetQuota {
    std::mutex mu;
    bool read = false;
    bool usable = false;
    std::string read_note;
    SIZE_T max0 = 0;
    DWORD flags0 = 0;
    WorkingSetLedger ledger;
};

WorkingSetQuota& working_set_quota() {
    static WorkingSetQuota* q = new WorkingSetQuota;   // outlives static destructors that unlock resident buffers
    return *q;
}

// Applies the ledger's minimum as a hard minimum while any region is held (soft maximum so the process can grow
// past it), restoring the process's original flags once held bytes return to zero. Caller holds `q.mu`.
std::string apply_working_set(WorkingSetQuota& q, uint64_t previous) {
    const uint64_t min_ws = q.ledger.minimum();
    const uint64_t min_plus = min_ws > (std::numeric_limits<uint64_t>::max)() - WorkingSetLedger::kSlack
                                  ? (std::numeric_limits<uint64_t>::max)()
                                  : min_ws + WorkingSetLedger::kSlack;
    const SIZE_T max_ws = (std::max)(q.max0, static_cast<SIZE_T>(min_plus));
    const DWORD flags =
        q.ledger.held() == 0 ? q.flags0 : (QUOTA_LIMITS_HARDWS_MIN_ENABLE | QUOTA_LIMITS_HARDWS_MAX_DISABLE);
    if (SetProcessWorkingSetSizeEx(GetCurrentProcess(), static_cast<SIZE_T>(min_ws), max_ws, flags)) return {};
    q.ledger.refused(previous);
    return "SetProcessWorkingSetSizeEx(" + std::to_string((unsigned long long) (min_ws >> 20)) +
           " MiB) failed (error " + std::to_string(GetLastError()) + ")";
}

std::string hold_working_set(uint64_t bytes) {
    WorkingSetQuota& q = working_set_quota();
    std::lock_guard<std::mutex> lk(q.mu);
    if (!q.read) {
        q.read = true;
        enable_privilege(L"SeIncreaseWorkingSetPrivilege");
        enable_privilege(L"SeLockMemoryPrivilege");
        SIZE_T min_ws = 0;
        q.usable = GetProcessWorkingSetSizeEx(GetCurrentProcess(), &min_ws, &q.max0, &q.flags0) != 0;
        if (q.usable) q.ledger = WorkingSetLedger(static_cast<uint64_t>(min_ws));
        else q.read_note = "GetProcessWorkingSetSizeEx failed (error " + std::to_string(GetLastError()) + ")";
    }
    if (!q.usable) return q.read_note;
    const uint64_t previous = q.ledger.minimum();
    return q.ledger.hold(bytes) ? apply_working_set(q, previous) : std::string();
}

void release_working_set(uint64_t bytes) {
    if (bytes == 0) return;
    WorkingSetQuota& q = working_set_quota();
    std::lock_guard<std::mutex> lk(q.mu);
    if (!q.usable) return;
    const uint64_t previous = q.ledger.minimum();
    if (q.ledger.release(bytes)) (void) apply_working_set(q, previous);
}
}  // namespace

LockResult lock_resident(void* p, uint64_t bytes) {
    LockResult r;
    if (p == nullptr || bytes == 0) { r.note = "nothing to lock"; return r; }
    // Locked pages count against the minimum working set; if raising the quota fails, try VirtualLock anyway so
    // whatever the existing quota covers can still be locked.
    const std::string quota_note = hold_working_set(bytes);
    const uint64_t chunk = 1ull << 30;
    uint8_t* base = static_cast<uint8_t*>(p);
    for (uint64_t off = 0; off < bytes; off += chunk) {
        const uint64_t n = bytes - off < chunk ? bytes - off : chunk;
        if (!VirtualLock(base + off, static_cast<SIZE_T>(n))) {
            r.note = (quota_note.empty() ? "" : quota_note + "; ") + "VirtualLock stopped at " +
                     std::to_string((unsigned long long) (off >> 20)) + " of " +
                     std::to_string((unsigned long long) (bytes >> 20)) + " MiB (error " +
                     std::to_string(GetLastError()) + ")";
            r.ok = off > 0;
            release_working_set(bytes - r.locked_bytes);
            return r;
        }
        r.locked_bytes = off + n;
    }
    r.ok = true;
    const std::string locked = std::to_string((unsigned long long) (bytes >> 20)) + " MiB";
    r.note = quota_note.empty() ? "locked " + locked + " via working-set minimum + VirtualLock"
                                : quota_note + "; locked " + locked + " with the quota already in place";
    return r;
}

void unlock_resident(void* p, uint64_t bytes) {
    if (p == nullptr || bytes == 0) return;
    const uint64_t chunk = 1ull << 30;
    for (uint64_t off = 0; off < bytes; off += chunk)
        VirtualUnlock(static_cast<uint8_t*>(p) + off, static_cast<SIZE_T>(bytes - off < chunk ? bytes - off : chunk));
    release_working_set(bytes);
}

bool gpu_shared_memory_budget(const void* luid, uint64_t& budget, uint64_t& usage, std::string& why) {
    budget = usage = 0;
    // dxgi.dll is loaded when asked, not linked: a start that never needs this keeps the imports it had
    HMODULE dxgi = LoadLibraryA("dxgi.dll");
    if (dxgi == nullptr) { why = "dxgi.dll not found"; return false; }
    using CreateFactory = HRESULT(WINAPI*)(REFIID, void**);
    const auto create = (CreateFactory) (void*) GetProcAddress(dxgi, "CreateDXGIFactory1");
    IDXGIFactory1* factory = nullptr;
    if (create == nullptr || FAILED(create(__uuidof(IDXGIFactory1), (void**) &factory)) || factory == nullptr) {
        why = "CreateDXGIFactory1 failed";
        FreeLibrary(dxgi);
        return false;
    }
    bool ok = false;
    why = "no DXGI adapter has the GPU's LUID";
    for (UINT i = 0; !ok; ++i) {
        IDXGIAdapter1* a = nullptr;
        if (factory->EnumAdapters1(i, &a) == DXGI_ERROR_NOT_FOUND || a == nullptr) break;
        DXGI_ADAPTER_DESC1 d{};
        if (SUCCEEDED(a->GetDesc1(&d)) && std::memcmp(&d.AdapterLuid, luid, sizeof d.AdapterLuid) == 0) {
            IDXGIAdapter3* a3 = nullptr;
            DXGI_QUERY_VIDEO_MEMORY_INFO info{};
            if (SUCCEEDED(a->QueryInterface(__uuidof(IDXGIAdapter3), (void**) &a3)) && a3 != nullptr &&
                SUCCEEDED(a3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &info))) {
                budget = info.Budget;
                usage = info.CurrentUsage;
                ok = budget > 0;
                why = ok ? "" : "the adapter reports no shared-memory budget";
            } else {
                why = "QueryVideoMemoryInfo failed";
            }
            if (a3 != nullptr) a3->Release();
            a->Release();
            break;
        }
        a->Release();
    }
    factory->Release();
    FreeLibrary(dxgi);
    return ok;
}

namespace {
// The DXGI adapter at the PCI address `pci`, or null (and `why`).  Kept for the process's life.
IDXGIAdapter3* adapter_at(const std::string& pci, std::string& why) {
    // the adapters found once, by their PCI addresses; dxgi.dll and gdi32.dll are loaded when first asked, not linked
    static std::mutex mu;
    static std::map<std::string, IDXGIAdapter3*> found;
    static bool listed = false;
    static std::string list_why;
    std::lock_guard<std::mutex> lock(mu);
    if (!listed) {
        listed = true;
        HMODULE dxgi = LoadLibraryA("dxgi.dll"), gdi = LoadLibraryA("gdi32.dll");
        using CreateFactory = HRESULT(WINAPI*)(REFIID, void**);
        using OpenFromLuid = NTSTATUS(APIENTRY*)(D3DKMT_OPENADAPTERFROMLUID*);
        using QueryInfo = NTSTATUS(APIENTRY*)(const D3DKMT_QUERYADAPTERINFO*);
        using Close = NTSTATUS(APIENTRY*)(const D3DKMT_CLOSEADAPTER*);
        const auto create = dxgi ? (CreateFactory) (void*) GetProcAddress(dxgi, "CreateDXGIFactory1") : nullptr;
        const auto open = gdi ? (OpenFromLuid) (void*) GetProcAddress(gdi, "D3DKMTOpenAdapterFromLuid") : nullptr;
        const auto query = gdi ? (QueryInfo) (void*) GetProcAddress(gdi, "D3DKMTQueryAdapterInfo") : nullptr;
        const auto close = gdi ? (Close) (void*) GetProcAddress(gdi, "D3DKMTCloseAdapter") : nullptr;
        IDXGIFactory1* factory = nullptr;
        if (create == nullptr || open == nullptr || query == nullptr || close == nullptr ||
            FAILED(create(__uuidof(IDXGIFactory1), (void**) &factory)) || factory == nullptr) {
            list_why = "DXGI or D3DKMT not available";
        } else {
            for (UINT i = 0;; ++i) {
                IDXGIAdapter1* a = nullptr;
                if (factory->EnumAdapters1(i, &a) == DXGI_ERROR_NOT_FOUND || a == nullptr) break;
                DXGI_ADAPTER_DESC1 d{};
                D3DKMT_OPENADAPTERFROMLUID o{};
                IDXGIAdapter3* a3 = nullptr;
                if (SUCCEEDED(a->GetDesc1(&d)) && (o.AdapterLuid = d.AdapterLuid, open(&o) >= 0)) {
                    D3DKMT_ADAPTERADDRESS addr{};
                    D3DKMT_QUERYADAPTERINFO q{};
                    q.hAdapter = o.hAdapter;
                    q.Type = KMTQAITYPE_ADAPTERADDRESS;
                    q.pPrivateDriverData = &addr;
                    q.PrivateDriverDataSize = sizeof addr;
                    const bool known = query(&q) >= 0;
                    D3DKMT_CLOSEADAPTER c{};
                    c.hAdapter = o.hAdapter;
                    close(&c);
                    char key[32];
                    std::snprintf(key, sizeof key, "0000:%02x:%02x.%x", addr.BusNumber, addr.DeviceNumber,
                                  addr.FunctionNumber);
                    if (known && !found.count(key) &&
                        SUCCEEDED(a->QueryInterface(__uuidof(IDXGIAdapter3), (void**) &a3)) && a3 != nullptr)
                        found[key] = a3;   // kept for the process's life
                }
                a->Release();
            }
            factory->Release();
            list_why = "no DXGI adapter at that PCI address";
        }
    }
    const auto it = found.find(pci);
    if (it == found.end()) { why = list_why; return nullptr; }
    return it->second;
}

bool segment_budget(const std::string& pci, DXGI_MEMORY_SEGMENT_GROUP group, uint64_t& budget, uint64_t& usage,
                    std::string& why) {
    budget = usage = 0;
    IDXGIAdapter3* a = adapter_at(pci, why);
    if (a == nullptr) return false;
    DXGI_QUERY_VIDEO_MEMORY_INFO info{};
    if (FAILED(a->QueryVideoMemoryInfo(0, group, &info)) || info.Budget == 0) {
        why = group == DXGI_MEMORY_SEGMENT_GROUP_LOCAL ? "QueryVideoMemoryInfo gave no local budget"
                                                       : "QueryVideoMemoryInfo gave no non-local budget";
        return false;
    }
    budget = info.Budget;
    usage = info.CurrentUsage;
    return true;
}
}  // namespace

bool gpu_local_memory_budget(const std::string& pci, uint64_t& budget, uint64_t& usage, std::string& why) {
    return segment_budget(pci, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, budget, usage, why);
}

bool gpu_nonlocal_memory_budget(const std::string& pci, uint64_t& budget, uint64_t& usage, std::string& why) {
    return segment_budget(pci, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, budget, usage, why);
}

uint64_t total_physical_memory() {
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof ms;
    return GlobalMemoryStatusEx(&ms) ? (uint64_t) ms.ullTotalPhys : 0;
}

namespace {
using PrefetchVirtualMemoryFn = BOOL(WINAPI*)(HANDLE, ULONG_PTR, PWIN32_MEMORY_RANGE_ENTRY, ULONG);
PrefetchVirtualMemoryFn resolve_prefetch_vm() {
    static const PrefetchVirtualMemoryFn fn = [] {
        HMODULE k32 = GetModuleHandleW(L"kernel32.dll");
        return k32 ? reinterpret_cast<PrefetchVirtualMemoryFn>(
                         reinterpret_cast<void*>(GetProcAddress(k32, "PrefetchVirtualMemory")))
                   : nullptr;
    }();
    return fn;
}
}  // namespace

bool read_ahead_enabled() {
    static const bool on = [] {
        const char* v = strata::env_get("READ_AHEAD");
        if (v != nullptr && std::strtol(v, nullptr, 10) == 0) return false;
        return resolve_prefetch_vm() != nullptr;
    }();
    return on;
}
void advise_willneed_ranges(const std::pair<const void*, uint64_t>* ranges, size_t count) {
    if (ranges == nullptr || count == 0 || !read_ahead_enabled()) return;
    const PrefetchVirtualMemoryFn fn = resolve_prefetch_vm();
    if (fn == nullptr) return;
    const std::vector<MemSpan> merged = merge_page_spans(ranges, count, 4096);
    if (merged.empty()) return;
    std::vector<WIN32_MEMORY_RANGE_ENTRY> entries;
    entries.reserve(merged.size());
    for (const MemSpan& s : merged) {
        WIN32_MEMORY_RANGE_ENTRY e{};
        e.VirtualAddress = reinterpret_cast<PVOID>(s.begin);
        e.NumberOfBytes = static_cast<SIZE_T>(s.end - s.begin);
        entries.push_back(e);
    }
    HANDLE self = GetCurrentProcess();
    for (size_t i = 0; i < entries.size(); i += 4096) {
        const ULONG_PTR n = static_cast<ULONG_PTR>(std::min<size_t>(4096, entries.size() - i));
        (void) fn(self, n, entries.data() + i, 0);
    }
}
void advise_willneed(const void* p, uint64_t bytes) {
    if (p == nullptr || bytes == 0) return;
    const std::pair<const void*, uint64_t> one{p, bytes};
    advise_willneed_ranges(&one, 1);
}
void advise_willneed(int, uint64_t, uint64_t) {}
void drop_file_cache(const std::string&) {}
bool free_and_cached(uint64_t&, uint64_t&) { return false; }
uint64_t cma_free_bytes() { return 0; }
void make_free_ram(uint64_t) {}
uint64_t prepare_ram_for_pin(uint64_t, uint64_t) {
    const char* env = strata::env_get("STARTUP_RAM_EVICT");
    if (env != nullptr && env[0] == '0') return 0;
    // Trim only this process's unlocked working-set pages (never touches other processes).
    SetProcessWorkingSetSizeEx(GetCurrentProcess(), static_cast<SIZE_T>(-1), static_cast<SIZE_T>(-1), 0);
    return 0;
}
double settle_page_migration(double, double, double, double& peak) { peak = 0.0; return 0.0; }
#else
LockResult lock_resident(void* p, uint64_t bytes) {
    LockResult r;
    if (p == nullptr || bytes == 0) { r.note = "nothing to lock"; return r; }
    // Chunked so a refusal preserves the exact locked prefix; raise the soft RLIMIT_MEMLOCK to the hard limit once on
    // first refusal so only a hard limit below the region needs operator intervention.
    const uint64_t chunk = 256ull << 20;
    bool raised = false;
    for (uint64_t off = 0; off < bytes; off += chunk) {
        const uint64_t n = bytes - off < chunk ? bytes - off : chunk;
        int rc = mlock(static_cast<uint8_t*>(p) + off, static_cast<size_t>(n));
        if (rc != 0 && (errno == ENOMEM || errno == EPERM) && !raised) {
            raised = true;
            struct rlimit rl {};
            if (getrlimit(RLIMIT_MEMLOCK, &rl) == 0 && rl.rlim_cur != RLIM_INFINITY && rl.rlim_cur < rl.rlim_max) {
                rl.rlim_cur = rl.rlim_max;
                if (setrlimit(RLIMIT_MEMLOCK, &rl) == 0)
                    rc = mlock(static_cast<uint8_t*>(p) + off, static_cast<size_t>(n));
            }
        }
        if (rc != 0) {
            const int err = errno;
            r.ok = off > 0;
            std::ostringstream o;
            o << "mlock locked " << (r.locked_bytes >> 20) << " of " << (bytes >> 20) << " MiB: ";
            struct rlimit rl {};
            auto mib = [](rlim_t v) {
                return v == RLIM_INFINITY ? std::string("unlimited")
                                          : std::to_string((unsigned long long) (v >> 20)) + " MiB";
            };
            if ((err == ENOMEM || err == EPERM) && getrlimit(RLIMIT_MEMLOCK, &rl) == 0 && rl.rlim_cur != RLIM_INFINITY)
                o << "RLIMIT_MEMLOCK is " << mib(rl.rlim_cur) << " (hard " << mib(rl.rlim_max)
                  << "); raise it with `ulimit -l unlimited`, systemd LimitMEMLOCK=infinity, or memlock in "
                     "/etc/security/limits.conf";
            else
                o << std::strerror(err);
            r.note = o.str();
            return r;
        }
        r.locked_bytes = off + n;
    }
    r.ok = true;
    r.note = raised ? "mlock, soft limit raised to the hard limit" : "mlock";
    return r;
}

void unlock_resident(void* p, uint64_t bytes) {
    if (p != nullptr && bytes != 0) munlock(p, bytes);
}

bool gpu_shared_memory_budget(const void*, uint64_t& budget, uint64_t& usage, std::string& why) {
    budget = usage = 0;
    why = "DXGI is Windows-only";
    return false;
}

bool gpu_local_memory_budget(const std::string&, uint64_t& budget, uint64_t& usage, std::string& why) {
    budget = usage = 0;
    why = "DXGI is Windows-only";
    return false;
}

bool gpu_nonlocal_memory_budget(const std::string&, uint64_t& budget, uint64_t& usage, std::string& why) {
    budget = usage = 0;
    why = "DXGI is Windows-only";
    return false;
}

uint64_t total_physical_memory() {
    const long pages = sysconf(_SC_PHYS_PAGES), page = sysconf(_SC_PAGE_SIZE);
    return pages > 0 && page > 0 ? (uint64_t) pages * (uint64_t) page : 0;
}

namespace {
constexpr uint64_t kAdviseStep = 128ull << 10;
}

bool read_ahead_enabled() {
    static const bool on = [] {
        const char* v = strata::env_get("READ_AHEAD");
        return v == nullptr || std::strtol(v, nullptr, 10) != 0;
    }();
    return on;
}

void advise_willneed(const void* p, uint64_t bytes) {
    if (p == nullptr || bytes == 0 || !read_ahead_enabled()) return;
    const long ps = sysconf(_SC_PAGE_SIZE);
    const uintptr_t pg = ps > 0 ? (uintptr_t) ps : 4096, end = (uintptr_t) p + bytes;
    for (uintptr_t a = (uintptr_t) p & ~(pg - 1); a < end; a += kAdviseStep)
        (void) madvise((void*) a, (size_t) std::min<uintptr_t>(kAdviseStep, end - a), MADV_WILLNEED);
}

void advise_willneed_ranges(const std::pair<const void*, uint64_t>* ranges, size_t count) {
    if (ranges == nullptr || count == 0 || !read_ahead_enabled()) return;
    const long ps = sysconf(_SC_PAGE_SIZE);
    const uintptr_t pg = ps > 0 ? (uintptr_t) ps : 4096;
    const std::vector<MemSpan> merged = merge_page_spans(ranges, count, pg);
    for (const MemSpan& s : merged) {
        for (uintptr_t a = s.begin; a < s.end; a += kAdviseStep)
            (void) madvise(reinterpret_cast<void*>(a), (size_t) std::min<uintptr_t>(kAdviseStep, s.end - a),
                           MADV_WILLNEED);
    }
}

void advise_willneed(int fd, uint64_t offset, uint64_t bytes) {
    if (fd < 0 || !read_ahead_enabled()) return;
    for (uint64_t at = 0; at < bytes; at += kAdviseStep)
        (void) posix_fadvise(fd, (off_t) (offset + at), (off_t) std::min(kAdviseStep, bytes - at), POSIX_FADV_WILLNEED);
}

void drop_file_cache(const std::string& path) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return;
    (void) posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    ::close(fd);
}

namespace {
// /proc/meminfo's value of `key` ("MemFree:"), in bytes; false when it is not there
bool meminfo(const char* key, uint64_t& bytes) {
    std::FILE* f = std::fopen("/proc/meminfo", "r");
    if (f == nullptr) return false;
    char line[256];
    bool found = false;
    const size_t n = std::strlen(key);
    while (!found && std::fgets(line, sizeof line, f) != nullptr)
        if (std::strncmp(line, key, n) == 0) {
            bytes = (uint64_t) std::strtoull(line + n, nullptr, 10) << 10;
            found = true;
        }
    std::fclose(f);
    return found;
}
}  // namespace

bool free_and_cached(uint64_t& free, uint64_t& cached) {
    return meminfo("MemFree:", free) && meminfo("Cached:", cached);
}

uint64_t cma_free_bytes() {
    uint64_t b = 0;
    return meminfo("CmaFree:", b) ? b : 0;
}

void make_free_ram(uint64_t bytes) {
    uint64_t mem_free = 0, avail = 0;
    if (!meminfo("MemFree:", mem_free) || !meminfo("MemAvailable:", avail)) return;
    if (mem_free >= bytes || avail <= mem_free + (1ull << 30)) return;
    const uint64_t take = std::min<uint64_t>(bytes - mem_free, avail - mem_free - (1ull << 30));
    void* p = mmap(nullptr, (size_t) take, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) return;
    const long ps = sysconf(_SC_PAGE_SIZE);
    for (uint64_t at = 0; at < take; at += ps > 0 ? (uint64_t) ps : 4096) static_cast<volatile char*>(p)[at] = 0;
    munmap(p, (size_t) take);
}

uint64_t prepare_ram_for_pin(uint64_t want_bytes, uint64_t reserve_bytes) {
    const char* env = strata::env_get("STARTUP_RAM_EVICT");
    if (env != nullptr && env[0] == '0') return 0;
    uint64_t mem_free = 0, avail = 0;
    if (!meminfo("MemFree:", mem_free) || !meminfo("MemAvailable:", avail)) return 0;
    const uint64_t floor_res = std::max<uint64_t>(reserve_bytes, 1ull << 30);
    if (mem_free >= want_bytes || avail <= mem_free + floor_res) return 0;
    const uint64_t goal = std::min<uint64_t>(want_bytes - mem_free, avail - mem_free - floor_res);
    const long ps = sysconf(_SC_PAGE_SIZE);
    const uint64_t page = ps > 0 ? static_cast<uint64_t>(ps) : 4096;
    constexpr uint64_t kStep = 256ull << 20;
    uint64_t reclaimed = 0;
    while (reclaimed < goal) {
        uint64_t cur_free = 0, cur_avail = 0;
        if (!meminfo("MemFree:", cur_free) || !meminfo("MemAvailable:", cur_avail)) break;
        if (cur_free >= want_bytes || cur_avail <= cur_free + floor_res) break;
        const uint64_t room = std::min<uint64_t>(goal - reclaimed, cur_avail - cur_free - floor_res);
        const uint64_t step = std::min<uint64_t>(kStep, room);
        if (step < page) break;
        void* p = mmap(nullptr, static_cast<size_t>(step), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) break;
        for (uint64_t at = 0; at < step; at += page) static_cast<volatile char*>(p)[at] = 0;
        munmap(p, static_cast<size_t>(step));
        reclaimed += step;
    }
    return reclaimed;
}

namespace {
bool pgmigrate_success(uint64_t& n) {
    std::FILE* f = std::fopen("/proc/vmstat", "r");
    if (f == nullptr) return false;
    char line[256];
    bool found = false;
    while (!found && std::fgets(line, sizeof line, f) != nullptr)
        if (std::strncmp(line, "pgmigrate_success ", 18) == 0) {
            n = (uint64_t) std::strtoull(line + 18, nullptr, 10);
            found = true;
        }
    std::fclose(f);
    return found;
}
}  // namespace

double settle_page_migration(double cap_s, double quiet_s, double quiet_rate, double& peak) {
    peak = 0.0;
    uint64_t last = 0;
    if (cap_s <= 0.0 || !pgmigrate_success(last)) return 0.0;
    using Clock = std::chrono::steady_clock;
    const Clock::time_point t0 = Clock::now();
    Clock::time_point tl = t0;
    double calm = 0.0;
    for (;;) {
        std::this_thread::sleep_for(std::chrono::milliseconds(250));
        uint64_t cur = 0;
        if (!pgmigrate_success(cur)) break;
        const Clock::time_point now = Clock::now();
        const double dt = std::max(std::chrono::duration<double>(now - tl).count(), 1e-3);
        const double rate = (double) (cur - last) / dt;
        peak = std::max(peak, rate);
        calm = rate < quiet_rate ? calm + dt : 0.0;
        last = cur;
        tl = now;
        const double waited = std::chrono::duration<double>(now - t0).count();
        if (calm >= quiet_s || waited >= cap_s) return waited;
    }
    return std::chrono::duration<double>(Clock::now() - t0).count();
}
#endif

bool under_wsl() {
#if defined(__linux__)
    static const bool wsl = [] {
        std::string rel;
        if (std::FILE* f = std::fopen("/proc/sys/kernel/osrelease", "r")) {
            char line[256] = {0};
            if (std::fgets(line, sizeof line, f) != nullptr) rel = line;
            std::fclose(f);
        }
        return rel.find("microsoft") != std::string::npos || rel.find("Microsoft") != std::string::npos;
    }();
    return wsl;
#else
    return false;
#endif
}

void settle_before_ready() {
    // A large load leaves the kernel compacting host memory as the engine comes up, and memory registered for the GPU
    // (the expert arena's user pointers) is what it migrates: the xe driver invalidated and bound such a mapping again
    // 83K-134K times under low free RAM (B70, 2026-10-22), and Paiton saw such pools stall the GPU for seconds after its
    // server was ready (two R9700).  The first requests land after it.  The rate and the quiet time are Paiton's launcher's
    // (10,000 pages a second for 5 s, here 2 s), not measured here; they count host pages, no GPU's.
    // STRATA_SETTLE_S: the most it waits (default 30, 0: not at all).
    static const double cap = [] {
        const char* v = strata::env_get("SETTLE_S");
        return v != nullptr ? std::strtod(v, nullptr) : 30.0;
    }();
    double peak = 0.0;
    const double waited = settle_page_migration(cap, 2.0, 10000.0, peak);
    if (waited > 0.0)
        std::fprintf(stderr, "xestrata: host page migration settled in %.1f s (peak %.0f pages/s; XESTRATA_SETTLE_S=0: no wait)\n",
                     waited, peak);
}

namespace {
#if defined(_WIN32)
struct LockerBackgroundMode {
    bool background = false;
    bool below = false;
    int prior = 0;
    LockerBackgroundMode() {
        if (SetThreadPriority(GetCurrentThread(), THREAD_MODE_BACKGROUND_BEGIN)) {
            background = true;
        } else {
            prior = GetThreadPriority(GetCurrentThread());
            below = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL) != 0;
        }
    }
    ~LockerBackgroundMode() {
        if (background) SetThreadPriority(GetCurrentThread(), THREAD_MODE_BACKGROUND_END);
        else if (below) SetThreadPriority(GetCurrentThread(), prior);
    }
};

struct AsyncWsReservation {
    uint64_t reserved = 0;
    uint64_t locked = 0;
    explicit AsyncWsReservation(uint64_t bytes) : reserved(bytes) {
        if (bytes > 0) (void) hold_working_set(bytes);
    }
    ~AsyncWsReservation() {
        if (reserved > locked) release_working_set(reserved - locked);
    }
};

bool lock_one_span(const void* p, uint64_t n) {
    return VirtualLock(const_cast<void*>(p), static_cast<SIZE_T>(n)) != 0;
}
#else
struct LockerBackgroundMode {};
struct AsyncWsReservation {
    uint64_t locked = 0;
    explicit AsyncWsReservation(uint64_t) {}
};
bool lock_one_span(const void* p, uint64_t n) { return mlock(p, static_cast<size_t>(n)) == 0; }
#endif
}  // namespace

AsyncMemoryLocker::~AsyncMemoryLocker() { unlock_all(); }

bool AsyncMemoryLocker::wait_runnable() {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [this] { return !paused_.load(std::memory_order_relaxed) || stop_.load(std::memory_order_relaxed); });
    return !stop_.load(std::memory_order_relaxed);
}

void AsyncMemoryLocker::set_paused(bool paused) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        paused_.store(paused, std::memory_order_release);
    }
    if (!paused) cv_.notify_all();
}

void AsyncMemoryLocker::stop() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_.store(true, std::memory_order_release);
        paused_.store(false, std::memory_order_release);
    }
    cv_.notify_all();
    if (thread_.joinable()) thread_.join();
}

void AsyncMemoryLocker::unlock_all() {
    stop();
    for (const auto& l : locks_) unlock_resident(const_cast<void*>(l.first), l.second);
    locks_.clear();
    locked_bytes_.store(0, std::memory_order_release);
    ranges_locked_.store(0, std::memory_order_release);
}

bool AsyncMemoryLocker::start(const std::vector<std::pair<const void*, uint64_t>>& ranges, uint64_t budget_bytes) {
    bool was_paused = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        was_paused = paused_.load(std::memory_order_relaxed);
    }
    unlock_all();
    if (budget_bytes == 0 || ranges.empty()) {
        done_.store(true, std::memory_order_release);
        return true;
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        paused_.store(was_paused, std::memory_order_release);
        stop_.store(false, std::memory_order_release);
    }
    done_.store(false, std::memory_order_release);
    std::vector<std::pair<const void*, uint64_t>> copy = ranges;
    try {
        thread_ = std::thread([this, r = std::move(copy), budget_bytes]() {
            worker_entry(r, budget_bytes);
        });
    } catch (const std::system_error&) {
        worker_entry(copy, budget_bytes);
    }
    return true;
}

void AsyncMemoryLocker::worker_entry(const std::vector<std::pair<const void*, uint64_t>>& ranges,
                                     uint64_t budget_bytes) {
    try {
        [[maybe_unused]] LockerBackgroundMode bg;
        if (!wait_runnable()) {
            done_.store(true, std::memory_order_release);
            return;
        }
        std::vector<std::pair<const void*, uint64_t>> picked;
        uint64_t sum = 0;
        for (const auto& r : ranges) {
            if (sum >= budget_bytes) break;
            if (r.first == nullptr || r.second == 0) continue;
            const uint64_t take = std::min(r.second, budget_bytes - sum);
            picked.emplace_back(r.first, take);
            sum += take;
        }
        if (picked.empty()) {
            done_.store(true, std::memory_order_release);
            return;
        }
#if defined(_WIN32)
        constexpr uintptr_t kPage = 4096;
#else
        const long ps = sysconf(_SC_PAGE_SIZE);
        const uintptr_t kPage = ps > 0 ? static_cast<uintptr_t>(ps) : 4096;
#endif
        const std::vector<MemSpan> merged = merge_page_spans(picked.data(), picked.size(), kPage);
        uint64_t total_req = 0;
        for (const MemSpan& s : merged) total_req += static_cast<uint64_t>(s.end - s.begin);
        if (!wait_runnable()) {
            done_.store(true, std::memory_order_release);
            return;
        }
        AsyncWsReservation ws_res(total_req);

        constexpr uint64_t kSubChunk = 4ull << 20;
        std::vector<std::pair<const void*, uint64_t>> subs;
        for (const MemSpan& s : merged) {
            const uint64_t span_len = static_cast<uint64_t>(s.end - s.begin);
            for (uint64_t o = 0; o < span_len; o += kSubChunk) {
                const uint64_t n = std::min(kSubChunk, span_len - o);
                subs.emplace_back(reinterpret_cast<const void*>(s.begin + o), n);
            }
        }
        constexpr size_t kBatchMax = 8;
        constexpr uint64_t kBatchBytes = 8ull << 20;
        size_t i = 0;
        bool refused = false;
        while (i < subs.size() && !refused) {
            if (!wait_runnable()) break;
            size_t j = i;
            uint64_t bsum = 0;
            while (j < subs.size() && (j - i) < kBatchMax && (j == i || bsum + subs[j].second <= kBatchBytes)) {
                bsum += subs[j].second;
                ++j;
            }
            advise_willneed_ranges(subs.data() + i, j - i);
            if (!wait_runnable()) break;
            bool stopped = false;
            for (size_t k = i; k < j; ++k) {
                if (!wait_runnable()) { stopped = true; break; }
                if (!lock_one_span(subs[k].first, subs[k].second)) { refused = true; break; }
                ws_res.locked += subs[k].second;
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    locks_.push_back(subs[k]);
                }
                locked_bytes_.fetch_add(subs[k].second, std::memory_order_acq_rel);
                ranges_locked_.fetch_add(1, std::memory_order_acq_rel);
            }
            if (stopped) break;
            i = j;
        }
    } catch (...) {
        // An allocation failure stops background pinning; already-locked spans stay tracked in locks_.
        stop_.store(true, std::memory_order_release);
    }
    done_.store(true, std::memory_order_release);
}

}  // namespace strata::platform
