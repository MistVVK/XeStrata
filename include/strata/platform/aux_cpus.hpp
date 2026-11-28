// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// strata/platform/aux_cpus.hpp - where the engine's OTHER threads run.
//
// The pool pins its workers (one logical CPU per physical core) and the host thread pins itself to the pool's reserved
// core.  Every thread the host creates afterwards inherits the host's single CPU (the adaptive tier's job thread, the
// prefill helpers ...), and the threads the GPU runtime creates (Level Zero's, CUDA's, HIP's) float over every CPU, the pool
// workers' included.  Measured on a 16-worker box: while the adaptive tier was busy the host thread was preempted 5x
// as often and the per-layer wait for the host's flag was 60-155 us instead of 8.
//
// `--aux-cpus LIST|auto|off` (STRATA_AUX_CPUS) puts every thread that is neither a pool worker nor the host thread on
// a small set of CPUs no worker uses:
//   * threads the engine creates call `pin_current_thread()` first thing (a no-op while the feature is off);
//   * threads somebody else created (the GPU runtime's) are caught by `sweep()` over /proc/self/task, run after the
//     start-up and at every request.
// `auto` takes the SMT siblings of the host's core, then every CPU of a physical core no worker is pinned to.  It
// never takes a CPU that shares a core with a worker (that would steal the worker's cycles): with nothing spare the
// feature does nothing.  A list (`--aux-cpus 24,26`) is taken as given, minus the host's CPU and the workers' CPUs.
//
// Linux only (the other systems get empty functions).  Header-only on purpose: the callers sit in four libraries that
// do not link each other.  No output of the engine depends on where a thread runs.
#pragma once

#include "strata/platform/env.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <vector>

#if defined(__linux__)
#include <dirent.h>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace strata::aux_cpus {

/// One logical CPU the process may use and the physical core it belongs to (-1: unknown).
struct LogicalCpu {
    int cpu = -1;
    long pkg = -1;
    long core = -1;
};

/// "24,26,30-31" -> {24, 26, 30, 31} (sorted, no duplicates).  False for anything else (empty items, letters,
/// reversed ranges, negative numbers); `out` is then empty.
inline bool parse_cpu_list(const std::string& text, std::vector<int>& out) {
    out.clear();
    if (text.empty()) return false;
    size_t i = 0;
    auto number = [&](long& v) {
        if (i >= text.size() || text[i] < '0' || text[i] > '9') return false;
        v = 0;
        while (i < text.size() && text[i] >= '0' && text[i] <= '9') {
            v = v * 10 + (text[i] - '0');
            if (v > 100000) return false;
            ++i;
        }
        return true;
    };
    for (;;) {
        long lo = 0, hi = 0;
        if (!number(lo)) { out.clear(); return false; }
        hi = lo;
        if (i < text.size() && text[i] == '-') {
            ++i;
            if (!number(hi) || hi < lo) { out.clear(); return false; }
        }
        for (long c = lo; c <= hi; ++c) out.push_back((int) c);
        if (i == text.size()) break;
        if (text[i] != ',') { out.clear(); return false; }
        ++i;
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return true;
}

/// The CPUs `auto` gives to the aux threads, in order: the SMT siblings of the host's physical core first, then every
/// CPU of a physical core that has no worker and is not the host's.  A CPU that shares a core with a worker is never
/// returned, and neither is one whose core is unknown (no sysfs): it might be a worker's sibling.
inline std::vector<int> derive(const std::vector<LogicalCpu>& allowed, int host_cpu, const std::vector<int>& worker_cpus) {
    using Key = std::pair<long, long>;
    auto key_of = [&](int cpu, Key& k) {
        for (const LogicalCpu& c : allowed)
            if (c.cpu == cpu) { k = {c.pkg, c.core}; return c.pkg >= 0 && c.core >= 0; }
        return false;
    };
    std::vector<Key> worker_keys;
    for (int w : worker_cpus) {
        Key k;
        if (key_of(w, k)) worker_keys.push_back(k);
    }
    Key host_key;
    const bool host_known = host_cpu >= 0 && key_of(host_cpu, host_key);
    std::vector<int> siblings, free_cores;
    for (const LogicalCpu& c : allowed) {
        if (c.cpu == host_cpu || c.pkg < 0 || c.core < 0) continue;
        if (std::find(worker_cpus.begin(), worker_cpus.end(), c.cpu) != worker_cpus.end()) continue;
        const Key k{c.pkg, c.core};
        if (host_known && k == host_key) {
            siblings.push_back(c.cpu);
        } else if (std::find(worker_keys.begin(), worker_keys.end(), k) == worker_keys.end()) {
            free_cores.push_back(c.cpu);
        }
    }
    std::sort(siblings.begin(), siblings.end());
    std::sort(free_cores.begin(), free_cores.end());
    siblings.insert(siblings.end(), free_cores.begin(), free_cores.end());
    return siblings;
}

/// The CPUs `derive_io_smt` gives to I/O threads: the SMT sibling logical CPUs of the host core and the worker cores
/// (excluding the host CPU and the worker CPUs themselves), sorted; if the machine has no SMT siblings on those cores,
/// falls back to free cores that have no worker and are not the host's.  Pure topology, no vendor checks.
inline std::vector<int> derive_io_smt(const std::vector<LogicalCpu>& allowed, int host_cpu,
                                      const std::vector<int>& worker_cpus) {
    using Key = std::pair<long, long>;
    auto key_of = [&](int cpu, Key& k) {
        for (const LogicalCpu& c : allowed)
            if (c.cpu == cpu) { k = {c.pkg, c.core}; return c.pkg >= 0 && c.core >= 0; }
        return false;
    };
    std::vector<Key> busy_keys;
    if (host_cpu >= 0) {
        Key hk;
        if (key_of(host_cpu, hk)) busy_keys.push_back(hk);
    }
    for (int w : worker_cpus) {
        Key k;
        if (key_of(w, k)) busy_keys.push_back(k);
    }
    std::vector<int> smt_siblings, free_cores;
    for (const LogicalCpu& c : allowed) {
        if (c.cpu == host_cpu || c.pkg < 0 || c.core < 0) continue;
        if (std::find(worker_cpus.begin(), worker_cpus.end(), c.cpu) != worker_cpus.end()) continue;
        const Key k{c.pkg, c.core};
        if (std::find(busy_keys.begin(), busy_keys.end(), k) != busy_keys.end())
            smt_siblings.push_back(c.cpu);
        else
            free_cores.push_back(c.cpu);
    }
    std::sort(smt_siblings.begin(), smt_siblings.end());
    std::sort(free_cores.begin(), free_cores.end());
    return !smt_siblings.empty() ? smt_siblings : free_cores;
}

/// An explicit list, restricted to CPUs the process may use, without the host's CPU and the workers' CPUs.
inline std::vector<int> restrict_list(const std::vector<int>& list, const std::vector<LogicalCpu>& allowed, int host_cpu,
                                      const std::vector<int>& worker_cpus) {
    std::vector<int> out;
    for (int c : list) {
        if (c == host_cpu || std::find(worker_cpus.begin(), worker_cpus.end(), c) != worker_cpus.end()) continue;
        const bool ok = std::any_of(allowed.begin(), allowed.end(), [&](const LogicalCpu& a) { return a.cpu == c; });
        if (ok) out.push_back(c);
    }
    return out;
}

/// What `--aux-cpus` / STRATA_AUX_CPUS said.  `on`: placed from the start-up; `use_list`: the list, not `auto`.
struct Config {
    bool on = false;
    bool use_list = false;
    std::vector<int> list;
};

/// "" and "off": off at start (a request can still turn it on with `auto`); "auto"; or a CPU list.
inline bool parse_spec(const std::string& spec, Config& cfg, std::string& err) {
    cfg = Config{};
    if (spec.empty() || spec == "off") return true;
    if (spec == "auto") { cfg.on = true; return true; }
    if (!parse_cpu_list(spec, cfg.list)) {
        err = "--aux-cpus takes off, auto or a CPU list such as 24,26 or 24-27 (got '" + spec + "')";
        return false;
    }
    cfg.on = true;
    cfg.use_list = true;
    return true;
}

#if defined(__linux__)

namespace detail {

struct State {
    std::mutex mu;
    Config cfg;
    std::atomic<bool> enabled{false};
    std::atomic<bool> have_plan{false};
    std::atomic<bool> have_io_plan{false};
    std::vector<int> allowed;                     ///< the process's CPUs, snapshotted before any thread is pinned
    std::vector<int> plan;                        ///< the aux CPUs (empty: nothing to do)
    std::vector<int> io_plan;                     ///< SMT siblings for I/O threads (derive_io_smt)
    std::vector<int> workers;                     ///< the pool's CPUs: their threads are never touched
    cpu_set_t target;
    cpu_set_t io_target;
    std::set<int> owned;                          ///< tids of pool workers and host threads
    std::map<int, cpu_set_t> original;            ///< tid -> the mask it had before this module moved it
    State() { CPU_ZERO(&target); CPU_ZERO(&io_target); }
};

inline State& state() {
    static State s;
    return s;
}

inline int self_tid() { return (int) syscall(SYS_gettid); }

inline bool same_mask(const cpu_set_t& a, const cpu_set_t& b) { return CPU_EQUAL(&a, &b) != 0; }

/// Moves `tid` to the aux set.  Caller holds `mu`.  Returns true if the thread's mask changed.
inline bool move_locked(State& s, int tid) {
    cpu_set_t now;
    CPU_ZERO(&now);
    if (sched_getaffinity(tid, sizeof now, &now) != 0) return false;
    if (same_mask(now, s.target)) return false;
    if (CPU_COUNT(&now) == 1) {                    // pinned to one CPU of a worker by somebody: not ours
        for (int w : s.workers)
            if (CPU_ISSET(w, &now)) return false;
    }
    if (sched_setaffinity(tid, sizeof s.target, &s.target) != 0) return false;
    s.original.emplace(tid, now);                 // the first mask only: a second move keeps the real original
    return true;
}

inline bool alive(int tid) {
    char path[48];
    std::snprintf(path, sizeof path, "/proc/self/task/%d", tid);
    return access(path, F_OK) == 0;
}

inline std::vector<int> task_ids() {
    std::vector<int> ids;
    if (DIR* d = opendir("/proc/self/task")) {
        while (const dirent* e = readdir(d))
            if (e->d_name[0] >= '0' && e->d_name[0] <= '9') ids.push_back((int) std::strtol(e->d_name, nullptr, 10));
        closedir(d);
    }
    return ids;
}

/// Forgets the threads that have ended (their tids may come back for another thread).  Caller holds `mu`.
inline void purge_locked(State& s) {
    for (auto it = s.original.begin(); it != s.original.end();) it = alive(it->first) ? std::next(it) : s.original.erase(it);
    for (auto it = s.owned.begin(); it != s.owned.end();) it = alive(*it) ? std::next(it) : s.owned.erase(it);
}

}  // namespace detail

/// Reads the CPUs the calling thread may use and the spec.  Call once, early, on the thread that has not been pinned
/// yet (the engine's main thread, before the pool exists).  The main thread counts as the host.
inline bool configure(const std::string& spec, std::string& err) {
    detail::State& s = detail::state();
    Config cfg;
    if (!parse_spec(spec, cfg, err)) return false;
    std::lock_guard<std::mutex> lk(s.mu);
    s.cfg = cfg;
    s.allowed.clear();
    cpu_set_t now;
    CPU_ZERO(&now);
    if (sched_getaffinity(0, sizeof now, &now) == 0)
        for (int c = 0; c < CPU_SETSIZE; ++c)
            if (CPU_ISSET(c, &now)) s.allowed.push_back(c);
    s.owned.insert(detail::self_tid());
    return true;
}

/// The calling thread belongs to the pool or is the host: the sweep leaves it alone.
inline void note_owned_thread() {
    detail::State& s = detail::state();
    std::lock_guard<std::mutex> lk(s.mu);
    s.owned.insert(detail::self_tid());
}

/// Moves every thread of the process that is not owned to the aux set (or, with the feature off, does nothing).
/// Returns the number of threads whose placement changed.
inline int sweep() {
    detail::State& s = detail::state();
    if (!s.enabled.load(std::memory_order_acquire)) return 0;
    std::lock_guard<std::mutex> lk(s.mu);
    detail::purge_locked(s);
    int n = 0;
    for (int tid : detail::task_ids())
        if (s.owned.find(tid) == s.owned.end() && detail::move_locked(s, tid)) ++n;
    return n;
}

/// First thing a thread the engine creates does: it goes to the aux set while the feature is on.  Cheap when off.
inline void pin_current_thread() {
    detail::State& s = detail::state();
    if (!s.enabled.load(std::memory_order_acquire)) return;
    std::lock_guard<std::mutex> lk(s.mu);
    const int tid = detail::self_tid();
    if (s.owned.find(tid) == s.owned.end()) detail::move_locked(s, tid);
}

/// First thing a worker thread created by the pinned host thread does on Linux: a child thread inherits the host's
/// single-CPU mask, so without this it takes turns with the host on that one CPU even while `--aux-cpus` is off.
/// With `prefer_plan`, places the thread on the derived aux set (the host core's SMT sibling or any core with no pool
/// worker) when one exists, else widens to the process's allowed CPUs; without `prefer_plan`, widens to the allowed
/// CPUs (call before `pin_current_thread()` so `--aux-cpus` still applies and `restore()` keeps the wide mask).
inline void leave_host_cpu(bool prefer_plan = false) {
    detail::State& s = detail::state();
    cpu_set_t mask;
    CPU_ZERO(&mask);
    bool have = false;
    {
        std::lock_guard<std::mutex> lk(s.mu);
        if (prefer_plan && !s.plan.empty()) {
            mask = s.target;
            have = true;
        } else if (!s.allowed.empty()) {
            for (int c : s.allowed) CPU_SET(c, &mask);
            have = true;
        }
    }
    if (!have)
        for (int c = 0; c < CPU_SETSIZE; ++c) CPU_SET(c, &mask);
    (void) sched_setaffinity(0, sizeof mask, &mask);
}

/// First thing an I/O worker thread (DirectFile, cold-store expert reader, PLE reader) calls:
///   * always leaves the pinned host CPU so it never shares CPU 0 with the host when `--aux-cpus` is off;
///   * when XESTRATA_AUX_IO_SMT=1 and SMT sibling CPUs exist (derive_io_smt), pins the thread to that I/O set and
///     marks it owned so `sweep()` preserves its placement;
///   * otherwise delegates to `pin_current_thread()` so `--aux-cpus` applies as usual.
inline void pin_io_thread() {
    leave_host_cpu(false);
    static const bool io_smt = [] {
        const char* v = strata::env_get("AUX_IO_SMT");
        return v != nullptr && std::strtol(v, nullptr, 10) != 0;
    }();
    detail::State& s = detail::state();
    if (io_smt && s.have_io_plan.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(s.mu);
        if (!s.io_plan.empty() && sched_setaffinity(0, sizeof s.io_target, &s.io_target) == 0) {
            s.owned.insert(detail::self_tid());
            return;
        }
    }
    pin_current_thread();
}

/// Puts back the placement every moved thread had.  Returns how many were restored.
inline int restore() {
    detail::State& s = detail::state();
    std::lock_guard<std::mutex> lk(s.mu);
    int n = 0;
    for (const auto& [tid, mask] : s.original)
        if (detail::alive(tid) && sched_setaffinity(tid, sizeof mask, &mask) == 0) ++n;
    s.original.clear();
    return n;
}

/// Turns the placement on (sweeping at once) or off (restoring the moved threads).  A no-op without a plan.
inline void set_enabled(bool on) {
    detail::State& s = detail::state();
    if (on) {
        if (!s.have_plan.load(std::memory_order_acquire)) return;
        s.enabled.store(true, std::memory_order_release);
        (void) sweep();
    } else {
        s.enabled.store(false, std::memory_order_release);
        (void) restore();
    }
}

inline bool enabled() { return detail::state().enabled.load(std::memory_order_acquire); }

/// The aux CPUs of the plan ({} when there is none).
inline std::vector<int> plan() {
    detail::State& s = detail::state();
    std::lock_guard<std::mutex> lk(s.mu);
    return s.plan;
}

/// The I/O SMT CPUs of the plan ({} when there is none).
inline std::vector<int> io_plan() {
    detail::State& s = detail::state();
    std::lock_guard<std::mutex> lk(s.mu);
    return s.io_plan;
}

/// Reads sysfs for the cores of the process's CPUs.  `cpus` empty: every CPU `configure` saw.
inline std::vector<LogicalCpu> read_topology(const std::vector<int>& cpus) {
    auto read_id = [](int cpu, const char* what) -> long {
        char path[96];
        std::snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/topology/%s", cpu, what);
        long v = -1;
        std::ifstream f(path);
        std::string text;
        if (f >> text) {
            char* end = nullptr;
            const long r = std::strtol(text.c_str(), &end, 10);
            if (end != text.c_str()) v = r;
        }
        return v;
    };
    std::vector<LogicalCpu> out;
    out.reserve(cpus.size());
    for (int c : cpus) out.push_back({c, read_id(c, "physical_package_id"), read_id(c, "core_id")});
    return out;
}

/// Works the plan out once the pool exists: `host_cpu` is the CPU the host thread is pinned to (-1: unknown) and
/// `worker_cpus` the CPUs of the pool's workers.  With the start-up setting on, the placement starts now.  Returns one
/// line for the log.
inline std::string set_topology(int host_cpu, const std::vector<int>& worker_cpus) {
    detail::State& s = detail::state();
    std::vector<int> plan;
    std::string note;
    {
        std::lock_guard<std::mutex> lk(s.mu);
        const std::vector<LogicalCpu> allowed = read_topology(s.allowed);
        plan = s.cfg.use_list ? restrict_list(s.cfg.list, allowed, host_cpu, worker_cpus)
                              : derive(allowed, host_cpu, worker_cpus);
        s.plan = plan;
        s.io_plan = derive_io_smt(allowed, host_cpu, worker_cpus);
        s.workers = worker_cpus;
        CPU_ZERO(&s.target);
        for (int c : plan) CPU_SET(c, &s.target);
        CPU_ZERO(&s.io_target);
        for (int c : s.io_plan) CPU_SET(c, &s.io_target);
        s.have_plan.store(!plan.empty(), std::memory_order_release);
        s.have_io_plan.store(!s.io_plan.empty(), std::memory_order_release);
        for (size_t i = 0; i < plan.size(); ++i) note += (i ? "," : "") + std::to_string(plan[i]);
    }
    if (plan.empty()) note = "none spare (every CPU is the host's, a worker's or shares a core with a worker or has no known core)";
    if (s.cfg.on && !plan.empty()) set_enabled(true);
    long moved;
    {
        std::lock_guard<std::mutex> lk(s.mu);
        moved = (long) s.original.size();
    }
    return "xestrata aux cpus: threads that are neither pool workers nor the host go to CPUs " + note +
           (!s.cfg.on ? " (off at start; a request's aux_cpus=1 turns it on)"
            : plan.empty() ? " (nothing to do)" : " (on; " + std::to_string(moved) + " threads placed so far)");
}

#else  // not Linux: the same names, doing nothing

inline bool configure(const std::string& spec, std::string& err) {
    Config cfg;
    return parse_spec(spec, cfg, err);
}
inline void note_owned_thread() {}
inline int sweep() { return 0; }
inline void pin_current_thread() {}
inline void leave_host_cpu(bool = false) {}
inline void pin_io_thread() {}
inline int restore() { return 0; }
inline void set_enabled(bool) {}
inline bool enabled() { return false; }
inline std::vector<int> plan() { return {}; }
inline std::vector<int> io_plan() { return {}; }
inline std::string set_topology(int, const std::vector<int>&) { return "xestrata aux cpus: not available on this system"; }

#endif

}  // namespace strata::aux_cpus
