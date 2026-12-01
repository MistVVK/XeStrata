// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/core/watchdog.cpp - see watchdog.hpp.  Moved from generate.cpp, the wording unchanged.

#include "strata/core/watchdog.hpp"
#include "strata/core/watchdog_limits.hpp"

#include "strata/core/gpu.hpp"
#include "strata/core/gpu_pause_time.hpp"
#include "strata/core/stream_watch.hpp"
#include "strata/core/vram_profile.hpp"
#include "strata/platform/aux_cpus.hpp"
#include "strata/platform/env.hpp"
#include "strata/platform/thread_name.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <psapi.h>
#include <tlhelp32.h>
#include <dbghelp.h>
#else
#include <unistd.h>
#endif

namespace strata::core {

// ---- issue #31: what the watchdog prints before it stops a stalled engine
MemSample mem_sample() {
    MemSample m;
#if defined(_WIN32)
    PROCESS_MEMORY_COUNTERS pmc{};
    if (K32GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof pmc)) {
        m.faults = pmc.PageFaultCount;
        m.rss_mib = pmc.WorkingSetSize >> 20;
        m.commit_mib = pmc.PagefileUsage >> 20;
    }
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof ms;
    if (GlobalMemoryStatusEx(&ms)) m.avail_mib = ms.ullAvailPhys >> 20;
#else
    if (std::FILE* f = std::fopen("/proc/self/stat", "r")) {
        char buf[4096];
        const size_t n = std::fread(buf, 1, sizeof buf - 1, f);
        buf[n] = 0;
        std::fclose(f);
        const char* s = std::strrchr(buf, ')');   // fields after the command name: 3 state ... 12 majflt
        for (int field = 2; s && field < 12; ++field) s = std::strchr(s + 1, ' ');
        if (s) m.faults = std::strtoull(s + 1, nullptr, 10);
    }
    auto kb = [](const char* path, const char* key) -> unsigned long long {
        unsigned long long v = 0;
        if (std::FILE* f = std::fopen(path, "r")) {
            char line[256];
            const size_t kl = std::strlen(key);
            while (std::fgets(line, sizeof line, f))
                if (std::strncmp(line, key, kl) == 0) { v = std::strtoull(line + kl, nullptr, 10); break; }
            std::fclose(f);
        }
        return v;
    };
    m.rss_mib = kb("/proc/self/status", "VmRSS:") >> 10;
    m.commit_mib = kb("/proc/self/status", "VmSwap:") >> 10;
    m.avail_mib = kb("/proc/meminfo", "MemAvailable:") >> 10;
#endif
    return m;
}

namespace {

// upstream #1407: the file tier's activity as the OS counts it (Linux: major page faults and bytes read from storage). The
// watchdog treats a growing count as "the step is slow, not stuck": a prompt layer whose experts are re-read from the
// pack (low RAM, mmap experts) can take minutes while the heartbeat stands still. Zero where unavailable.  #59:
// Windows counts no hard faults for a process alone, so there it is all its page faults (the experts mapped from the
// pack come in as faults, not as reads) and the MiB its reads brought in: a stuck engine's host makes almost none, and
// a busy one is still bounded by the allowance (XESTRATA_WATCHDOG_IO_S).
uint64_t file_tier_activity() {
#if defined(_WIN32)
    uint64_t total = 0;
    PROCESS_MEMORY_COUNTERS pmc{};
    if (K32GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof pmc)) total += pmc.PageFaultCount;
    IO_COUNTERS io{};
    if (GetProcessIoCounters(GetCurrentProcess(), &io)) total += io.ReadTransferCount >> 20;   // MiB
    return total;
#elif defined(__linux__)
    uint64_t total = 0;
    if (FILE* f = std::fopen("/proc/self/stat", "r")) {
        char buf[1024] = {};
        const size_t n = std::fread(buf, 1, sizeof(buf) - 1, f);
        std::fclose(f);
        const char* p = std::strrchr(buf, ')');
        if (p != nullptr && n > 0) {
            // after "(comm)": state ppid pgrp session tty tpgid flags minflt cminflt majflt
            const char* q = p + 1;
            for (int field = 0; field < 9 && q != nullptr; ++field) q = std::strchr(q + 1, ' ');
            char* end = nullptr;
            const unsigned long long majflt = q != nullptr ? std::strtoull(q, &end, 10) : 0;
            if (q != nullptr && end != q) total += majflt;
        }
    }
    if (FILE* f = std::fopen("/proc/self/io", "r")) {
        char line[256];
        while (std::fgets(line, sizeof(line), f) != nullptr) {
            static const char key[] = "read_bytes:";
            if (std::strncmp(line, key, sizeof key - 1) != 0) continue;
            char* end = nullptr;
            const unsigned long long v = std::strtoull(line + sizeof key - 1, &end, 10);
            if (end != line + sizeof key - 1) total += v >> 20;   // MiB
        }
        std::fclose(f);
    }
    return total;
#else
    return 0;
#endif
}

#if !defined(_WIN32)
// upstream #605: the engine's threads in uninterruptible sleep (state D - almost always waiting for the disk), and where
// (wchan): 16 threads in blk_io_schedule is a disk that cannot keep up, not a deadlock in the engine
void disk_wait_threads(std::FILE* f) {
    std::map<std::string, int> where;
    int waiting = 0, threads = 0, in_driver = 0;
    std::error_code ec;
    for (const auto& e : std::filesystem::directory_iterator("/proc/self/task", ec)) {
        ++threads;
        std::ifstream st(e.path() / "stat");
        std::string line;
        std::getline(st, line);
        const size_t rp = line.rfind(')');
        if (rp == std::string::npos || rp + 2 >= line.size() || line[rp + 2] != 'D') continue;
        ++waiting;
        std::ifstream w(e.path() / "wchan");
        std::string wc;
        std::getline(w, wc);
        // #44: a GPU driver's call (xe_vm_bind_ioctl) waits in state D too, and is not the drive
        if (wc.rfind("xe_", 0) == 0 || wc.rfind("drm_", 0) == 0 || wc.rfind("i915_", 0) == 0 || wc.rfind("amdgpu_", 0) == 0)
            ++in_driver;
        ++where[wc.empty() || wc == "0" ? "?" : wc];
    }
    if (threads == 0) return;
    std::string list;
    for (const auto& [name, n] : where) list += (list.empty() ? " (" : ", ") + name + " x" + std::to_string(n);
    if (!list.empty()) list += ")";
    std::fprintf(f, "  threads in uninterruptible sleep (state D): %d of %d%s%s%s\n", waiting, threads, list.c_str(),
                 waiting > in_driver ? " - the engine is waiting for the drive: a rotational or failing disk with "
                                       "--ple-io direct (#605: --ple-io ram), or a drive too slow for the reads asked of "
                                       "it" : "",
                 in_driver > 0 ? " - in the GPU driver: the driver itself is slow or stuck (dmesg says more)" : "");
}
#endif

// Upstream #2065: the VRAM free when the current request began (-1 before the first); the stall report prints it, as a
// card too full is one cause of a window that never finishes (the driver moves GPU memory to system RAM).  No line is
// drawn: the expert cache fills the card by design, leaving 400-450 MiB free on the RTX 4070 and the B70, below
// upstream's 512 MiB warning.
std::atomic<int64_t> g_req_vram_free_mib{-1};

// AMD on Linux: the driver's paused-GPU counter (ms) when the current request began; -1 before the first request,
// when the counter is not available, and in every other build.  Read once per request, never per step.
std::atomic<int64_t> g_req_gpu_pause_ms{-1};

int64_t gpu_pause_now() {
#if defined(STRATA_USE_HIP) && defined(__linux__)
    return gpu_pause_ms_self();
#else
    return -1;
#endif
}

}  // namespace

#if defined(_WIN32)
// XESTRATA_STALL_STACKS=1: the call stack of every other thread, in the stall report (upstream dbf6a6bb6).  The other
// threads are suspended while their stacks are unwound with the unwind tables (RtlLookupFunctionEntry /
// RtlVirtualUnwind: no heap, no loader lock, no stdio), into static storage; the threads run again before anything is
// looked up or printed.  The engine's own module's frames are then named from its PDB (dbghelp, when the PDB lies
// beside the exe); other modules are printed as module+offset.
namespace stall_stacks {
constexpr int kMaxThreads = 256, kMaxFrames = 32, kMaxMods = 128;
struct Mod { uint64_t base; uint64_t size; char name[64]; };
struct Stack { DWORD tid; int n; uint64_t pc[kMaxFrames]; };
static Mod g_mods[kMaxMods];
static Stack g_stacks[kMaxThreads];
static int g_nmods = 0, g_nstacks = 0;

static void collect() {
    g_nmods = g_nstacks = 0;
    HMODULE hm[kMaxMods];
    DWORD need = 0;
    if (K32EnumProcessModules(GetCurrentProcess(), hm, sizeof hm, &need)) {
        const int n = std::min<int>(kMaxMods, (int) (need / sizeof(HMODULE)));
        for (int i = 0; i < n; ++i) {
            MODULEINFO mi{};
            char path[MAX_PATH] = {};
            if (!K32GetModuleInformation(GetCurrentProcess(), hm[i], &mi, sizeof mi)) continue;
            K32GetModuleFileNameExA(GetCurrentProcess(), hm[i], path, MAX_PATH);
            const char* base = path;
            for (const char* p = path; *p; ++p)
                if (*p == '\\' || *p == '/') base = p + 1;
            Mod& m = g_mods[g_nmods++];
            m.base = (uint64_t) (uintptr_t) mi.lpBaseOfDll;
            m.size = mi.SizeOfImage;
            std::snprintf(m.name, sizeof m.name, "%s", base);
        }
    }
    const DWORD me = GetCurrentThreadId(), pid = GetCurrentProcessId();
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
    if (snap == INVALID_HANDLE_VALUE) return;
    THREADENTRY32 te{};
    te.dwSize = sizeof te;
    static DWORD tids[kMaxThreads];
    int nt = 0;
    if (Thread32First(snap, &te)) {
        do {
            if (te.th32OwnerProcessID == pid && te.th32ThreadID != me && nt < kMaxThreads) tids[nt++] = te.th32ThreadID;
        } while (Thread32Next(snap, &te));
    }
    CloseHandle(snap);
    for (int i = 0; i < nt; ++i) {
        HANDLE th = OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION, FALSE, tids[i]);
        if (th == nullptr) continue;
        if (SuspendThread(th) == (DWORD) -1) { CloseHandle(th); continue; }
        Stack& s = g_stacks[g_nstacks];
        s.tid = tids[i];
        s.n = 0;
        alignas(16) CONTEXT ctx;
        std::memset(&ctx, 0, sizeof ctx);
        ctx.ContextFlags = CONTEXT_FULL;
        if (GetThreadContext(th, &ctx)) {
            for (int k = 0; k < kMaxFrames && ctx.Rip != 0; ++k) {
                s.pc[s.n++] = ctx.Rip;
                DWORD64 base = 0;
                RUNTIME_FUNCTION* fe = RtlLookupFunctionEntry(ctx.Rip, &base, nullptr);
                if (fe == nullptr) {                       // a leaf: the return address is at the stack pointer
                    if (ctx.Rsp == 0) break;
                    ctx.Rip = *(const DWORD64*) ctx.Rsp;
                    ctx.Rsp += 8;
                } else {
                    PVOID hd = nullptr;
                    DWORD64 est = 0;
                    RtlVirtualUnwind(UNW_FLAG_NHANDLER, base, ctx.Rip, fe, &ctx, &hd, &est, nullptr);
                }
            }
            ++g_nstacks;
        }
        ResumeThread(th);
        CloseHandle(th);
    }
}

static void print(std::FILE* f) {
    // x64 has one calling convention, so no WINAPI; GetProcAddress's FARPROC goes through void* to the real type
    using SymInitializeFn = BOOL (*)(HANDLE, const char*, BOOL);
    using SymFromAddrFn = BOOL (*)(HANDLE, DWORD64, DWORD64*, SYMBOL_INFO*);
    using SymSetOptionsFn = DWORD (*)(DWORD);
    SymFromAddrFn sym_from = nullptr;
    if (HMODULE dbg = LoadLibraryA("dbghelp.dll")) {
        auto init = reinterpret_cast<SymInitializeFn>(reinterpret_cast<void*>(GetProcAddress(dbg, "SymInitialize")));
        auto setopt = reinterpret_cast<SymSetOptionsFn>(reinterpret_cast<void*>(GetProcAddress(dbg, "SymSetOptions")));
        sym_from = reinterpret_cast<SymFromAddrFn>(reinterpret_cast<void*>(GetProcAddress(dbg, "SymFromAddr")));
        if (setopt) setopt(0x2 /*SYMOPT_UNDNAME*/ | 0x10 /*SYMOPT_DEFERRED_LOADS*/ | 0x20000 /*SYMOPT_NO_PROMPTS*/);
        if (init == nullptr || !init(GetCurrentProcess(), nullptr, TRUE)) sym_from = nullptr;
    }
    const uint64_t own = (uint64_t) (uintptr_t) GetModuleHandleW(nullptr);   // this program's own frames get names
    std::fprintf(f, "  thread stacks (XESTRATA_STALL_STACKS=1; innermost first; this program's frames named from its "
                    "PDB when it is beside the exe):\n");
    for (int i = 0; i < g_nstacks; ++i) {
        const Stack& s = g_stacks[i];
        std::fprintf(f, "  thread %lu:\n", (unsigned long) s.tid);
        for (int k = 0; k < s.n; ++k) {
            const uint64_t pc = s.pc[k];
            const Mod* m = nullptr;
            for (int j = 0; j < g_nmods; ++j)
                if (pc >= g_mods[j].base && pc < g_mods[j].base + g_mods[j].size) { m = &g_mods[j]; break; }
            char nm[200] = {};
            if (m != nullptr && sym_from != nullptr && m->base == own) {
                alignas(8) char buf[sizeof(SYMBOL_INFO) + 160] = {};
                SYMBOL_INFO* si = reinterpret_cast<SYMBOL_INFO*>(buf);
                si->SizeOfStruct = sizeof(SYMBOL_INFO);
                si->MaxNameLen = 160;
                DWORD64 disp = 0;
                if (sym_from(GetCurrentProcess(), pc, &disp, si))
                    std::snprintf(nm, sizeof nm, " %s+0x%llx", si->Name, (unsigned long long) disp);
            }
            if (m != nullptr) std::fprintf(f, "    %s+0x%llx%s\n", m->name, (unsigned long long) (pc - m->base), nm);
            else std::fprintf(f, "    0x%llx\n", (unsigned long long) pc);
        }
    }
}
}  // namespace stall_stacks
#endif

std::string stage_text() {
    const Progress& p = progress();
    std::string s = std::string(p.where.load()) + " " + std::to_string((long long) p.detail.load());
    if (const int64_t c = p.chunk.load(); c >= 0) s += " of the prompt chunk from token " + std::to_string((long long) c);
    return s;
}

void watchdog_note_request_vram(int64_t free_mib) { g_req_vram_free_mib.store(free_mib); }

void watchdog_note_request_gpu_pause() { g_req_gpu_pause_ms.store(gpu_pause_now()); }

void stall_report(std::FILE* f, uint64_t layers_during) {
#if defined(_WIN32)
    const char* stacks = strata::env_get("STALL_STACKS");
    const bool want_stacks = stacks != nullptr && stacks[0] == '1';
    if (want_stacks) stall_stacks::collect();   // first: the stacks as they were when the stall was noticed
#endif
    Progress& p = progress();
    std::fprintf(f, "xestrata serve: stall report (engine %s): stage \"%s\" for %lld s; %llu layers served since the "
                    "last finished step (0 = stopped, more = slow)\n", STRATA_VERSION, stage_text().c_str(),
                 (long long) ((progress_now_ms() - p.since_ms.load()) / 1000),
                 (unsigned long long) layers_during);
    if (const int64_t vf = g_req_vram_free_mib.load(); vf >= 0)
        std::fprintf(f, "  VRAM free when this request began: %lld MiB (a card the driver must move memory off of is "
                        "a cause of a window that never finishes: a larger --vram-reserve-mib leaves room)\n",
                     (long long) vf);
#if defined(_WIN32)
    if (want_stacks) stall_stacks::print(f);   // as they were when the stall was noticed, not as they are now
#endif
    int64_t gpu_pause_before = -1;   // the GPU pause counter at the first pass, for the change over the 2 s
    for (int pass = 0; pass < 2; ++pass) {
        if (pass == 1) {
            std::this_thread::sleep_for(std::chrono::seconds(2));
            std::fprintf(f, "  2 s later:\n");
        }
        // upstream 711a7e937 (#5718 follow-up): the streams a host may be blocked on (the prompt path's), asked without
        // blocking - before the diags below, so "finished" here means the GPU was done and the waiting host was not woken
        strata::core::stream_watch().report(f, [](void* s, int, std::string& why) {
            switch (strata::gpu::stream_status((strata::gpu::Stream) s)) {
                case strata::gpu::Status::Done: return strata::core::StreamState::finished;
                case strata::gpu::Status::Pending: return strata::core::StreamState::working;
                default: why = strata::gpu::last_error(); return strata::core::StreamState::failed;
            }
        });
        if (auto fn = diag_pool_fn().load()) fn(f);
        if (auto fn = diag_verify_fn().load()) fn(f);
#if !defined(_WIN32)
        disk_wait_threads(f);
#endif
        if (auto fn = diag_pipeline_fn().load()) fn(f);
        const MemSample m = mem_sample();
        std::fprintf(f, "  memory: %llu MiB resident, %llu MiB %s, %llu MiB RAM available; %llu %s\n", m.rss_mib,
                     m.commit_mib,
                     "in swap", m.avail_mib, m.faults, "major page faults so far"
        );
        // AMD on Linux: how long the driver kept the GPU work paused (no line where the counter cannot be read)
        if (const int64_t now = gpu_pause_now(); now >= 0) {
            const std::string line = gpu_pause_stall_line(now, g_req_gpu_pause_ms.load(), gpu_pause_before);
            if (!line.empty()) std::fprintf(f, "%s\n", line.c_str());
            if (pass == 0) gpu_pause_before = now;
        }
        if (pass == 0) dump_launch_ring(f, 16);
        std::fflush(f);
    }
}

namespace {

constexpr size_t kLaunchRingSize = 64;
struct LaunchRingSlot {
    std::atomic<uint64_t> seq{0};
    int64_t ts_ms = 0;
    const char* name = nullptr;
    uint32_t g0 = 0, g1 = 0, g2 = 0;
    uint32_t l0 = 0, l1 = 0, l2 = 0;
    int32_t layer = -1;
    int32_t rows = -1;
    int32_t device = 0;
};
std::array<LaunchRingSlot, kLaunchRingSize> g_launch_ring;
std::atomic<uint64_t> g_launch_seq{0};

struct RegisteredDevice {
    bool valid = false;
    bool integrated = false;
    std::string name;
    std::string pci;
};
constexpr size_t kMaxRegDevices = 16;
std::mutex g_reg_dev_mu;
std::array<RegisteredDevice, kMaxRegDevices> g_reg_devices;

RegisteredDevice lookup_registered_device(int ordinal) {
    std::lock_guard<std::mutex> lock(g_reg_dev_mu);
    if (ordinal >= 0 && static_cast<size_t>(ordinal) < kMaxRegDevices &&
        g_reg_devices[static_cast<size_t>(ordinal)].valid) {
        return g_reg_devices[static_cast<size_t>(ordinal)];
    }
    for (const auto& d : g_reg_devices) {
        if (d.valid) return d;
    }
    return {};
}

std::string sanitize_pci_for_filename(const std::string& pci) {
    if (pci.empty() || pci == "?") return "unknown";
    std::string out;
    out.reserve(pci.size());
    for (char c : pci) {
        const unsigned char uc = static_cast<unsigned char>(c);
        if (std::isalnum(uc)) out.push_back(static_cast<char>(std::tolower(uc)));
        else out.push_back('_');
    }
    return out.empty() ? "unknown" : out;
}

std::filesystem::path hang_marker_dir() {
#if defined(_WIN32)
    if (const char* local = std::getenv("LOCALAPPDATA"); local != nullptr && *local != '\0')
        return std::filesystem::path(local) / "xestrata";
    if (const char* home = std::getenv("USERPROFILE"); home != nullptr && *home != '\0')
        return std::filesystem::path(home) / ".config" / "xestrata";
    return std::filesystem::temp_directory_path() / "xestrata";
#else
    if (const char* xdg = std::getenv("XDG_CONFIG_HOME"); xdg != nullptr && *xdg != '\0')
        return std::filesystem::path(xdg) / "xestrata";
    if (const char* home = std::getenv("HOME"); home != nullptr && *home != '\0')
        return std::filesystem::path(home) / ".config" / "xestrata";
    return std::filesystem::path("/tmp") / ("xestrata-" + std::to_string(static_cast<unsigned long>(getuid())));
#endif
}

std::string utc_now_iso8601() {
    const std::time_t now = std::time(nullptr);
    std::tm tm_utc{};
#if defined(_WIN32)
    gmtime_s(&tm_utc, &now);
#else
    gmtime_r(&now, &tm_utc);
#endif
    char buf[32] = {};
    std::strftime(buf, sizeof buf, "%Y-%m-%dT%H:%M:%SZ", &tm_utc);
    return buf;
}

std::string trim_copy(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

}  // namespace

void record_gpu_launch(const char* name, int32_t layer, int32_t rows,
                       uint32_t g0, uint32_t g1, uint32_t g2,
                       uint32_t l0, uint32_t l1, uint32_t l2,
                       int32_t device) noexcept {
    const uint64_t seq = g_launch_seq.fetch_add(1, std::memory_order_relaxed) + 1;
    LaunchRingSlot& slot = g_launch_ring[static_cast<size_t>((seq - 1) % kLaunchRingSize)];
    // Odd sequence number marks an in-progress write; even (2 * seq) marks a committed snapshot.
    slot.seq.store(seq * 2 - 1, std::memory_order_release);
    slot.ts_ms = progress_now_ms();
    slot.name = name != nullptr ? name : "<unnamed>";
    slot.g0 = g0;
    slot.g1 = g1;
    slot.g2 = g2;
    slot.l0 = l0;
    slot.l1 = l1;
    slot.l2 = l2;
    slot.layer = layer;
    slot.rows = rows;
    slot.device = device;
    slot.seq.store(seq * 2, std::memory_order_release);
}

LaunchRingEntry last_gpu_launch() noexcept {
    const uint64_t head = g_launch_seq.load(std::memory_order_acquire);
    if (head == 0) return {};
    const LaunchRingSlot& slot = g_launch_ring[static_cast<size_t>((head - 1) % kLaunchRingSize)];
    for (int tries = 0; tries < 4; ++tries) {
        const uint64_t s1 = slot.seq.load(std::memory_order_acquire);
        if (s1 == 0 || (s1 & 1u) != 0) continue;
        LaunchRingEntry e;
        e.seq = s1 / 2;
        e.ts_ms = slot.ts_ms;
        e.name = slot.name;
        e.g0 = slot.g0;
        e.g1 = slot.g1;
        e.g2 = slot.g2;
        e.l0 = slot.l0;
        e.l1 = slot.l1;
        e.l2 = slot.l2;
        e.layer = slot.layer;
        e.rows = slot.rows;
        e.device = slot.device;
        const uint64_t s2 = slot.seq.load(std::memory_order_acquire);
        if (s1 == s2) return e;
    }
    return {};
}

void dump_launch_ring(std::FILE* f, size_t max_entries) noexcept {
    if (f == nullptr) f = stderr;
    const uint64_t head = g_launch_seq.load(std::memory_order_acquire);
    if (head == 0) return;
    const size_t cap = std::min<size_t>(std::min<size_t>(max_entries, kLaunchRingSize), static_cast<size_t>(head));
    if (cap == 0) return;
    const uint64_t first = head - static_cast<uint64_t>(cap) + 1;
    const int64_t now_ms = progress_now_ms();
    std::fprintf(f, "  recent GPU launches (last %zu of %llu total, oldest first):\n",
                 cap, static_cast<unsigned long long>(head));
    for (uint64_t s = first; s <= head; ++s) {
        const LaunchRingSlot& slot = g_launch_ring[static_cast<size_t>((s - 1) % kLaunchRingSize)];
        const uint64_t v1 = slot.seq.load(std::memory_order_acquire);
        if (v1 != s * 2) continue;
        const char* nm = slot.name != nullptr ? slot.name : "<unnamed>";
        const int64_t age = now_ms >= slot.ts_ms ? (now_ms - slot.ts_ms) : 0;
        const int32_t layer = slot.layer;
        const int32_t rows = slot.rows;
        const int32_t dev = slot.device;
        const uint32_t g0 = slot.g0, g1 = slot.g1, g2 = slot.g2;
        const uint32_t l0 = slot.l0, l1 = slot.l1, l2 = slot.l2;
        if (slot.seq.load(std::memory_order_acquire) != v1) continue;
        std::fprintf(f, "    #%llu [-%lld ms] dev=%d %s layer=%d rows=%d",
                     static_cast<unsigned long long>(s), static_cast<long long>(age),
                     dev, nm, layer, rows);
        if (g0 != 0 || l0 != 0)
            std::fprintf(f, " grid=(%u,%u,%u) local=(%u,%u,%u)", g0, g1, g2, l0, l1, l2);
        std::fprintf(f, "\n");
    }
}

void watchdog_register_device(int ordinal, const std::string& name, const std::string& pci, bool integrated) {
    if (ordinal < 0 || static_cast<size_t>(ordinal) >= kMaxRegDevices) return;
    std::lock_guard<std::mutex> lock(g_reg_dev_mu);
    auto& slot = g_reg_devices[static_cast<size_t>(ordinal)];
    slot.valid = true;
    slot.integrated = integrated;
    slot.name = name;
    slot.pci = pci;
}

std::string hang_marker_path(const std::string& pci) {
    const std::filesystem::path p = hang_marker_dir() / ("gpu_hang_" + sanitize_pci_for_filename(pci) + ".txt");
    return p.string();
}

std::string current_boot_id() {
#if defined(_WIN32)
    const uint64_t up_s = GetTickCount64() / 1000ull;
    const int64_t now_s = static_cast<int64_t>(std::time(nullptr));
    const int64_t boot_s = now_s - static_cast<int64_t>(up_s);
    return std::to_string(static_cast<long long>(boot_s));
#else
    std::ifstream in("/proc/sys/kernel/random/boot_id");
    std::string id;
    if (std::getline(in, id)) {
        id = trim_copy(id);
        if (!id.empty()) return id;
    }
    return "unknown";
#endif
}

bool boot_ids_match(const std::string& recorded_boot, const std::string& current_boot) {
    if (recorded_boot.empty() || current_boot.empty() || recorded_boot == "unknown" || current_boot == "unknown")
        return false;
#if defined(_WIN32)
    char* e1 = nullptr;
    char* e2 = nullptr;
    const long long t1 = std::strtoll(recorded_boot.c_str(), &e1, 10);
    const long long t2 = std::strtoll(current_boot.c_str(), &e2, 10);
    if (e1 != recorded_boot.c_str() && *e1 == '\0' && e2 != current_boot.c_str() && *e2 == '\0') {
        const long long diff = t1 >= t2 ? (t1 - t2) : (t2 - t1);
        return diff <= 120;
    }
    return recorded_boot == current_boot;
#else
    return recorded_boot == current_boot;
#endif
}

bool write_hang_marker(const GpuHangMarker& m) {
    try {
        const std::filesystem::path target(hang_marker_path(m.pci));
        std::error_code ec;
        std::filesystem::create_directories(target.parent_path(), ec);
#if defined(_WIN32)
        const unsigned long pid = static_cast<unsigned long>(GetCurrentProcessId());
#else
        const unsigned long pid = static_cast<unsigned long>(getpid());
#endif
        const std::filesystem::path tmp = target.string() + ".tmp." + std::to_string(pid);
        std::FILE* f = std::fopen(tmp.string().c_str(), "wb");
        if (f == nullptr) return false;
        std::fprintf(f, "time=%s\n", m.time_utc.c_str());
        std::fprintf(f, "program=%s\n", m.program.c_str());
        std::fprintf(f, "kernel=%s\n", m.kernel.c_str());
        std::fprintf(f, "kind=%s\n", m.kind.c_str());
        std::fprintf(f, "gpu=%s\n", m.gpu.c_str());
        std::fprintf(f, "pci=%s\n", m.pci.c_str());
        std::fprintf(f, "integrated=%d\n", m.integrated ? 1 : 0);
        std::fprintf(f, "boot=%s\n", m.boot.c_str());
        std::fprintf(f, "grid=%s\n", m.grid.c_str());
        std::fprintf(f, "local=%s\n", m.local.c_str());
        std::fprintf(f, "layer=%d\n", m.layer);
        std::fprintf(f, "rows=%d\n", m.rows);
        std::fprintf(f, "elapsed_s=%lld\n", static_cast<long long>(m.elapsed_s));
        std::fprintf(f, "exit_code=%d\n", m.exit_code);
        const bool ok = std::fflush(f) == 0 && std::ferror(f) == 0;
        std::fclose(f);
        if (!ok) {
            std::filesystem::remove(tmp, ec);
            return false;
        }
        std::filesystem::rename(tmp, target, ec);
        if (ec) {
            std::filesystem::remove(target, ec);
            ec.clear();
            std::filesystem::rename(tmp, target, ec);
            if (ec) {
                std::filesystem::remove(tmp, ec);
                return false;
            }
        }
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

bool read_hang_marker(const std::string& pci, GpuHangMarker& out, bool* corrupt) {
    if (corrupt != nullptr) *corrupt = false;
    out = GpuHangMarker{};
    const std::filesystem::path target(hang_marker_path(pci));
    std::error_code ec;
    if (!std::filesystem::exists(target, ec) || ec) return false;
    std::ifstream in(target);
    if (!in) {
        if (corrupt != nullptr) *corrupt = true;
        return false;
    }
    std::string line;
    int fields = 0;
    while (std::getline(in, line)) {
        const size_t eq = line.find('=');
        if (eq == std::string::npos) continue;
        const std::string k = trim_copy(line.substr(0, eq));
        const std::string v = trim_copy(line.substr(eq + 1));
        if (k == "time") { out.time_utc = v; ++fields; }
        else if (k == "program") { out.program = v; ++fields; }
        else if (k == "kernel") { out.kernel = v; ++fields; }
        else if (k == "kind") { out.kind = v; ++fields; }
        else if (k == "gpu") { out.gpu = v; ++fields; }
        else if (k == "pci") { out.pci = v; ++fields; }
        else if (k == "integrated") { out.integrated = (v == "1" || v == "true"); ++fields; }
        else if (k == "boot") { out.boot = v; ++fields; }
        else if (k == "grid") { out.grid = v; ++fields; }
        else if (k == "local") { out.local = v; ++fields; }
        else if (k == "layer") { out.layer = static_cast<int32_t>(std::strtol(v.c_str(), nullptr, 10)); ++fields; }
        else if (k == "rows") { out.rows = static_cast<int32_t>(std::strtol(v.c_str(), nullptr, 10)); ++fields; }
        else if (k == "elapsed_s") { out.elapsed_s = std::strtoll(v.c_str(), nullptr, 10); ++fields; }
        else if (k == "exit_code") { out.exit_code = static_cast<int>(std::strtol(v.c_str(), nullptr, 10)); ++fields; }
    }
    if (fields == 0 || out.boot.empty()) {
        if (corrupt != nullptr) *corrupt = true;
        return false;
    }
    return true;
}

bool clear_hang_marker(const std::string& pci) {
    std::error_code ec;
    return std::filesystem::remove(hang_marker_path(pci), ec) && !ec;
}

int clear_all_hang_markers() {
    int removed = 0;
    std::error_code ec;
    const std::filesystem::path dir = hang_marker_dir();
    if (!std::filesystem::is_directory(dir, ec) || ec) return 0;
    for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
        const std::string name = entry.path().filename().string();
        if (name.rfind("gpu_hang_", 0) == 0 && name.size() > 4 && name.compare(name.size() - 4, 4, ".txt") == 0) {
            std::error_code rm_ec;
            if (std::filesystem::remove(entry.path(), rm_ec) && !rm_ec) ++removed;
        }
    }
    return removed;
}

bool ignore_hang_marker_env() {
    const char* v = strata::env_get("IGNORE_HANG");
    if (v == nullptr || *v == '\0') return false;
    return std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 || std::strcmp(v, "yes") == 0;
}

[[noreturn]] void gpu_fatal(int exit_code, const char* kind, const char* detail,
                            int device_ordinal, int64_t elapsed_s) {
    static std::atomic<bool> entered{false};
    if (entered.exchange(true, std::memory_order_acq_rel)) {
        std::_Exit(exit_code);
    }
    const RegisteredDevice dev = lookup_registered_device(device_ordinal);
    const LaunchRingEntry last = last_gpu_launch();
    // An integrated GPU shares system display memory: escalate hang exits to fatal (reboot required).
    const int eff_code = (dev.valid && dev.integrated && exit_code == kExitGpuRecoverable)
                             ? kExitGpuFatal
                             : exit_code;
    std::fprintf(stderr, "xestrata gpu-failsafe: FATAL (%s, exit %d) on GPU \"%s\" (pci=%s, integrated=%d): %s\n",
                 kind != nullptr ? kind : "gpu_fault", eff_code,
                 dev.valid ? dev.name.c_str() : "unknown",
                 dev.valid ? dev.pci.c_str() : "?",
                 dev.integrated ? 1 : 0,
                 detail != nullptr ? detail : "");
    dump_launch_ring(stderr, kLaunchRingSize);

    GpuHangMarker m;
    m.time_utc = utc_now_iso8601();
    m.program = "xestrata-engine";
    m.kernel = last.name != nullptr ? last.name : "none";
    m.kind = kind != nullptr ? kind : "gpu_fault";
    m.gpu = dev.valid ? dev.name : "unknown";
    m.pci = dev.valid ? dev.pci : "?";
    m.integrated = dev.integrated;
    m.boot = current_boot_id();
    char gbuf[64], lbuf[64];
    std::snprintf(gbuf, sizeof gbuf, "%u,%u,%u", last.g0, last.g1, last.g2);
    std::snprintf(lbuf, sizeof lbuf, "%u,%u,%u", last.l0, last.l1, last.l2);
    m.grid = gbuf;
    m.local = lbuf;
    m.layer = last.layer;
    m.rows = last.rows;
    m.elapsed_s = elapsed_s;
    m.exit_code = eff_code;
    if (write_hang_marker(m)) {
        std::fprintf(stderr, "xestrata gpu-failsafe: wrote hang marker %s\n", hang_marker_path(m.pci).c_str());
    }
    std::fflush(stdout);
    std::fflush(stderr);
    std::_Exit(eff_code);
}

void maybe_inject_gpu_fault_test(int device_ordinal) {
    const char* mode = strata::env_get("GPU_FAULT_TEST");
    if (mode == nullptr || *mode == '\0') return;
    if (std::strcmp(mode, "hang") == 0) {
        record_gpu_launch("fault_test_kernel", 0, 1, 64, 1, 1, 32, 1, 1, device_ordinal);
        gpu_fatal(kExitGpuRecoverable, "fault_test_hang",
                  "injected GPU hang via XESTRATA_GPU_FAULT_TEST=hang", device_ordinal, 0);
    }
    if (std::strcmp(mode, "lost") == 0) {
        record_gpu_launch("fault_test_kernel", 0, 1, 64, 1, 1, 32, 1, 1, device_ordinal);
        gpu_fatal(kExitGpuFatal, "fault_test_lost",
                  "injected GPU device-lost via XESTRATA_GPU_FAULT_TEST=lost", device_ordinal, 0);
    }
}

void start_serve_watchdog() {
    // issue #29: a request whose heartbeat (tokens, prompt chunks, verify windows) stops for this long is stuck on
    // a flag nobody will raise - end the engine with where it was, so the server starts it again instead of the
    // GPU spinning forever.  STRATA_WATCHDOG_S=0 turns it off.  Issue #31: before it does, it reports what every
    // part was doing (stall_report), so one occurrence says where the wait is.
    // #6861: parsed with strtol (watchdog_limits.hpp): out-of-range or non-numeric values fall back to the default
    bool ws_bad = false, wio_bad = false;
    const int limit = watchdog_seconds(strata::env_get("WATCHDOG_S"), 60, &ws_bad);
    // #1407: while the OS is still reading the file tier (major faults / bytes read advance), a silent step is
    // slow, not stuck; it gets up to XESTRATA_WATCHDOG_IO_S (default 10 x the limit) of such time. 0 = no allowance.
    // #44: so does a step whose layers still finish (a verify window's CPU experts at 18 s a layer on a host
    // that pages), within the same allowance.
    const int io_limit = watchdog_seconds(strata::env_get("WATCHDOG_IO_S"), limit * 10, &wio_bad);
    if (ws_bad || wio_bad)
        std::fprintf(stderr, "xestrata serve: %s%s is not a whole number of seconds (0 to 604800): using %d s%s\n",
                     ws_bad ? "XESTRATA_WATCHDOG_S" : "",
                     wio_bad ? (ws_bad ? " and XESTRATA_WATCHDOG_IO_S" : "XESTRATA_WATCHDOG_IO_S") : "",
                     ws_bad ? 60 : io_limit, ws_bad && wio_bad ? " (and 10 x that for the file tier)" : "");
    if (limit > 0)
        std::thread([limit, io_limit] {
            strata::platform::name_this_thread("xs-watchdog");
            strata::aux_cpus::pin_current_thread();
            Progress& p = progress();
            uint64_t last = p.beats.load(), ticks_at = p.ticks.load();
            auto since = std::chrono::steady_clock::now();
            auto io_since = since;
            uint64_t io_last = file_tier_activity();
            auto io_active_at = since;   // the last second the file tier was busy
            uint64_t ticks_seen = ticks_at;
            auto tick_at = since;        // the last second a layer finished
            bool io_noted = false, tick_noted = false;
            bool redo_released = false;
            for (;;) {
                std::this_thread::sleep_for(std::chrono::seconds(1));
                const auto now = std::chrono::steady_clock::now();
                const uint64_t b = p.beats.load();
                if (!p.busy.load() || b != last) {
                    last = b; ticks_at = ticks_seen = p.ticks.load(); since = io_since = io_active_at = tick_at = now;
                    io_noted = tick_noted = redo_released = false; io_last = file_tier_activity();
                    continue;
                }
                if (const uint64_t tk = p.ticks.load(); tk != ticks_seen) { ticks_seen = tk; tick_at = now; }
                {   // sampled every second, also during the first `limit` seconds, so a busy file tier is seen
                    const uint64_t a = file_tier_activity();
                    if (a >= io_last + 16) io_active_at = now;   // 16 = faults + MiB read in a second: busy
                    io_last = a;
                }
                if (now - since < std::chrono::seconds(limit)) continue;
                if (io_limit > limit && now - io_since < std::chrono::seconds(io_limit)) {
                    // a thrashing host has seconds with almost no reads (one thread waiting on one page while
                    // swap is written): busy within the last 10 s still counts as slow, not stuck (P2003, 46 GB)
                    if (now - io_active_at < std::chrono::seconds(10)) {
                        if (!io_noted) {
                            io_noted = true;
                            std::fprintf(stderr, "xestrata serve: no step finished for %d s, but the file tier is still being read "
                                                 "(slow storage or low RAM): waiting while it is, up to %d s in all (XESTRATA_WATCHDOG_IO_S) (#1407)\n",
                                         limit, io_limit);
                        }
                        continue;
                    }
                    // #44: a layer finished within the limit: slow, not stuck
                    if (now - tick_at < std::chrono::seconds(limit)) {
                        if (!tick_noted) {
                            tick_noted = true;
                            std::fprintf(stderr, "xestrata serve: no step finished for %d s, but its layers still "
                                                 "do (a slow host): waiting while they do, up to %d s in all "
                                                 "(XESTRATA_WATCHDOG_IO_S)\n", limit, io_limit);
                        }
                        continue;
                    }
                }
                // a blocking step's explicit allowance (session files): still within it, not yet stuck
                if (progress_now_ms() < p.allow_until_ms.load()) continue;
                const auto secs = [&](auto t) { return (long long) std::chrono::duration_cast<std::chrono::seconds>(now - t).count(); };
                // WINDOW_REDO (#19): on a stalled verify window, soft-release GPU waits once so the engine can recover
                // and retry the window instead of immediately aborting.
                const char* cur_where = p.where.load(std::memory_order_relaxed);
                if (window_redo_on() && !redo_released && cur_where != nullptr &&
                    std::strncmp(cur_where, "verify window", 13) == 0 && release_gpu_fn().load() != nullptr) {
                    redo_released = true;
                    since = now;
                    std::fprintf(stderr,
                                 "xestrata serve: verify window stalled for %lld s (%s) - soft-releasing GPU waits "
                                 "for WINDOW_REDO\n",
                                 secs(io_since), stage_text().c_str());
                    release_gpu_waits(stderr);
                    std::fflush(stderr);
                    continue;
                }
                // #44: how long it was, and why the allowance ended where there was one
                std::string why;
                if (io_limit > limit)
                    why = now - io_since >= std::chrono::seconds(io_limit)
                              ? "; the allowance of " + std::to_string(io_limit) + " s (XESTRATA_WATCHDOG_IO_S) is used up"
                              : "; no file-tier read for " + std::to_string(secs(io_active_at)) + " s and no layer "
                                "finished for " + std::to_string(secs(tick_at)) + " s";
                std::fprintf(stderr, "xestrata serve: no progress for %lld s during a request (%s)%s - stopping "
                                     "the engine so the server starts it again (issue #29)\n",
                             secs(since), stage_text().c_str(), why.c_str());
                stall_report(stderr, p.ticks.load() - ticks_at);
                release_gpu_waits(stderr);
                std::fflush(stderr);
                gpu_fatal(kExitGpuRecoverable, "watchdog_stall",
                          why.empty() ? "serve watchdog timeout" : why.c_str(), 0, secs(since));
            }
        }).detach();
}

}  // namespace strata::core
