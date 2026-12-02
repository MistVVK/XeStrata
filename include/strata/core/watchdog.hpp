// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// include/strata/core/watchdog.hpp - --serve's stall watchdog and what it prints (issue #29, #31), which only
// Qwen3.8-Flash-Next's engine had: the plain engine's serve starts the same one now, and its requests
// beat and tick the same Progress (progress.hpp).  The lines the server reads (PP) and the watchdog's wording are
// the same in every engine.
#pragma once

#include "strata/core/progress.hpp"

#include <cstdint>
#include <cstdio>
#include <string>

namespace strata::core {

/// the process's memory as the OS counts it (the stall report, the low-RAM diagnostics); faults: hard (Linux) /
/// all (Windows)
struct MemSample {
    unsigned long long faults = 0, rss_mib = 0, avail_mib = 0, commit_mib = 0;
};
MemSample mem_sample();

/// the stage the watchdog names: "<where> <detail>", and the prompt chunk a batched read is in (upstream 9631c96)
std::string stage_text();

/// What the watchdog prints before it stops a stalled engine: the stage and how long it has lasted, the VRAM free
/// when the request began, the diagnostics the engine registered (the expert pool, the verify window, the pipelined
/// loop), the threads waiting on the disk, the memory - twice, 2 s apart, so a moving count is seen.
void stall_report(std::FILE* f, uint64_t layers_during);

/// the VRAM free when the current request began (-1 before the first): a card too full is one cause of a window
/// that never finishes (the driver moves GPU memory to system RAM).  Upstream #2065.
void watchdog_note_request_vram(int64_t free_mib);

/// AMD on Linux: reads the driver's paused-GPU counter (strata/core/gpu_pause_time.hpp) now and keeps it for the
/// stall report; "not available" (-1) before the first request, where the counter cannot be read, and in every other
/// build.  Once per request, never per step.
void watchdog_note_request_gpu_pause();

/// A request whose heartbeat (tokens, prompt chunks, verify windows) stops for XESTRATA_WATCHDOG_S seconds (default
/// 60; 0 = off) is stuck on a flag nobody will raise - end the engine with where it was, so the server starts it
/// again instead of the GPU spinning forever.  While the OS is still reading the file tier, or the layers still
/// finish, the step is slow, not stuck: up to XESTRATA_WATCHDOG_IO_S (default 10 x the limit) of such time.
/// The thread is named xs-watchdog and pinned to the auxiliary CPUs.
void start_serve_watchdog();

/// Exit codes for GPU failsafe separation (consumed by serve/ and supervisors):
///   3: GPU hang / recoverable reset (Linux discrete GPUs run automatic Probe-and-Clear on next start)
///   4: GPU device-lost / unrecoverable fault or integrated-GPU hang (automatic restart halted; reboot or --clear-hang)
constexpr int kExitGpuRecoverable = 3;
constexpr int kExitGpuFatal = 4;

/// One entry in the lock-free 64-entry GPU launch ring buffer.
struct LaunchRingEntry {
    uint64_t seq = 0;
    int64_t ts_ms = 0;         ///< steady_clock ms (progress_now_ms)
    const char* name = nullptr;
    uint32_t g0 = 0, g1 = 0, g2 = 0;
    uint32_t l0 = 0, l1 = 0, l2 = 0;
    int32_t layer = -1;
    int32_t rows = -1;
    int32_t device = 0;
};

/// Record a GPU kernel/copy/graph launch into the fixed 64-entry ring buffer (`name` must have static storage).
void record_gpu_launch(const char* name, int32_t layer = -1, int32_t rows = -1,
                       uint32_t g0 = 0, uint32_t g1 = 0, uint32_t g2 = 0,
                       uint32_t l0 = 0, uint32_t l1 = 0, uint32_t l2 = 0,
                       int32_t device = -1) noexcept;

/// Return the most recently recorded launch entry (seq == 0 if none recorded yet).
LaunchRingEntry last_gpu_launch() noexcept;

/// Print the last `max_entries` (up to 64) recorded GPU launches to `f` (oldest-to-newest).
void dump_launch_ring(std::FILE* f, size_t max_entries = 16) noexcept;

/// Cache basic device identity when a Runtime opens so `gpu_fatal` never calls back into a wedged GPU driver.
void watchdog_register_device(int ordinal, const std::string& name, const std::string& pci, bool integrated);

/// Boot-scoped, per-PCI GPU hang marker contents.
struct GpuHangMarker {
    std::string time_utc;
    std::string program;
    std::string kernel;
    std::string kind;
    std::string gpu;
    std::string pci;
    bool integrated = false;
    std::string boot;
    std::string grid;
    std::string local;
    int32_t layer = -1;
    int32_t rows = -1;
    int64_t elapsed_s = 0;
    int exit_code = kExitGpuRecoverable;
};

/// Path to the per-PCI hang marker file under ~/.config/xestrata (or %LOCALAPPDATA%\xestrata on Windows).
std::string hang_marker_path(const std::string& pci);
/// Current boot identifier (Linux: /proc/sys/kernel/random/boot_id; Windows: approximate boot epoch in seconds).
std::string current_boot_id();
/// True when `recorded_boot` matches `current_boot` (exact UUID on Linux; within +/- 120 s on Windows).
bool boot_ids_match(const std::string& recorded_boot, const std::string& current_boot);
/// Atomically write the hang marker (temp file + rename). Returns false on I/O failure.
bool write_hang_marker(const GpuHangMarker& m);
/// Read and parse a per-PCI hang marker. Returns false when absent or unreadable (never locks out on corruption).
bool read_hang_marker(const std::string& pci, GpuHangMarker& out, bool* corrupt = nullptr);
/// Remove the hang marker for `pci` (returns true if a file was removed).
bool clear_hang_marker(const std::string& pci);
/// Remove all hang marker files in the marker directory (used by --clear-hang). Returns number of files removed.
int clear_all_hang_markers();

/// True when `XESTRATA_IGNORE_HANG=1` is set.
bool ignore_hang_marker_env();

/// Dump the 64-entry launch ring, write a boot-scoped per-PCI hang marker, flush stderr, and terminate immediately via
/// `_Exit(exit_code)` without unwinding destructors (which would re-hang a wedged GPU driver).
[[noreturn]] void gpu_fatal(int exit_code, const char* kind, const char* detail,
                            int device_ordinal = -1, int64_t elapsed_s = 0);

/// Optional fault-injection switch for safe failsafe verification without risking a real GPU hang:
/// `XESTRATA_GPU_FAULT_TEST=hang` triggers `gpu_fatal(3, ...)`; `=lost` triggers `gpu_fatal(4, ...)`.
void maybe_inject_gpu_fault_test(int device_ordinal = 0);

/// The watchdog watches a request from the scope's start to its end, whichever way it ends.
struct ProgressBusyScope {
    ProgressBusyScope() {
        progress().allow_until_ms.store(0);
        progress().busy.store(true);
        progress_at("request");
    }
    ~ProgressBusyScope() {
        progress().busy.store(false);
        progress().allow_until_ms.store(0);
        progress_at("idle");
    }
};

}  // namespace strata::core
