// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
//
// src/core/elastic_kv_ssd.cpp - shared 3-tier Elastic Global KV-SSD (VRAM -> Host RAM -> NVMe SSD) over strata::gpu::*.
#include "strata/core/elastic_kv_ssd.hpp"

#include "strata/core/expert_source.hpp"
#include "strata/kernels/loop_ops.hpp"
#include "strata/platform/env.hpp"
#include "strata/platform/memory.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>
#endif

namespace strata::core {

namespace {

bool env_truthy(const char* name) noexcept {
    const char* e = strata::env_get(name);
    return e != nullptr && (e[0] == '1' || e[0] == 't' || e[0] == 'T' || std::strcmp(e, "on") == 0);
}

}  // namespace

bool elastic_kv_ssd_enabled() noexcept {
    return env_truthy("ELASTIC_KV_SSD") || env_truthy("ELASTIC_1M");
}

uint64_t elastic_ram_cap_bytes() noexcept {
    const char* e = strata::env_get("ELASTIC_RAM_CAP_MB");
    if (e == nullptr || e[0] == '\0') return 0ull;
    const long long mb = std::strtoll(e, nullptr, 10);
    return mb > 0 ? (static_cast<uint64_t>(mb) << 20) : 0ull;
}

ProcMemStats query_proc_mem_stats() noexcept {
    ProcMemStats s{};
#if defined(_WIN32)
    PROCESS_MEMORY_COUNTERS pmc{};
    if (K32GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        s.vm_rss_bytes = static_cast<uint64_t>(pmc.WorkingSetSize);
        s.vm_hwm_bytes = static_cast<uint64_t>(pmc.PeakWorkingSetSize);
        s.rss_anon_bytes = static_cast<uint64_t>(pmc.PagefileUsage);
    }
#else
    auto parse_status_kb = [](const char* line, const char* prefix, size_t plen, uint64_t& dst) {
        if (std::strncmp(line, prefix, plen) != 0) return false;
        const char* p = line + plen;
        while (*p == ' ' || *p == '\t') ++p;
        char* end = nullptr;
        const unsigned long long kb = std::strtoull(p, &end, 10);
        if (end == p) return false;
        dst = static_cast<uint64_t>(kb) * 1024ull;
        return true;
    };
    if (FILE* f = std::fopen("/proc/self/status", "r")) {
        char line[256];
        while (std::fgets(line, sizeof(line), f)) {
            if (parse_status_kb(line, "VmRSS:", 6, s.vm_rss_bytes)) continue;
            if (parse_status_kb(line, "VmHWM:", 6, s.vm_hwm_bytes)) continue;
            if (parse_status_kb(line, "RssAnon:", 8, s.rss_anon_bytes)) continue;
            if (parse_status_kb(line, "RssFile:", 8, s.rss_file_bytes)) continue;
            (void) parse_status_kb(line, "RssShmem:", 9, s.rss_shmem_bytes);
        }
        std::fclose(f);
    }
#endif
    return s;
}

uint64_t elastic_avail_ram_bytes(uint64_t raw_avail) noexcept {
    uint64_t avail = raw_avail;
    detail::HostMemory hm;
    if (detail::host_available_memory(hm)) {
        const uint64_t cma = strata::platform::cma_free_bytes();
        const uint64_t usable = hm.available > cma ? (hm.available - cma) : 0ull;
        const uint64_t bounded = std::min(usable, hm.cgroup_limit);
        avail = avail == 0 ? bounded : std::min(avail, bounded);
    }
    const uint64_t cap = elastic_ram_cap_bytes();
    if (cap > 0) {
        const uint64_t used = query_proc_mem_stats().vm_rss_bytes;
        const uint64_t rem = cap > used ? (cap - used) : 0ull;
        avail = avail == 0 ? rem : std::min(avail, rem);
    }
    return avail;
}

ElasticKvSsd::~ElasticKvSsd() { free_all(); }

bool ElasticKvSsd::plan(const ElasticKvConfig& cfg, ElasticKvPlan& out, std::string& err) {
    free_all();
    err.clear();
    if (cfg.n_visits <= 0 || cfg.global_visits.empty() || cfg.n_head <= 0 || cfg.n_head_kv <= 0 || cfg.head_dim <= 0) {
        err = "ElasticKvSsd: invalid geometry";
        return false;
    }
    n_visits_ = cfg.n_visits;
    gv_to_visit_ = cfg.global_visits;
    n_gv_ = static_cast<int>(gv_to_visit_.size());
    visit_to_gv_.assign(static_cast<size_t>(n_visits_), -1);
    for (int gv = 0; gv < n_gv_; ++gv) {
        const int v = gv_to_visit_[static_cast<size_t>(gv)];
        if (v < 0 || v >= n_visits_) {
            err = "ElasticKvSsd: global visit index out of range";
            return false;
        }
        visit_to_gv_[static_cast<size_t>(v)] = gv;
    }
    max_slots_ = std::max(1, cfg.max_slots);
    max_ctx_ = std::max(256, cfg.max_ctx);
    n_head_ = cfg.n_head;
    n_head_kv_ = cfg.n_head_kv;
    head_dim_ = cfg.head_dim;

    // Tier 0 (VRAM): align to kPageTokens when spilling so Tier 2 pages never straddle tier boundaries.
    const int hot_cap = max_slots_ == 1 ? (cfg.vram_fit_ctx >= 10240 ? 10240 : 8192) : 4096;
    if (cfg.kv_offload_mode == 1) {
        dev_cap_ = 0;
    } else if (cfg.vram_fit_ctx >= max_ctx_) {
        dev_cap_ = std::max(256, std::min(max_ctx_, hot_cap));
    } else {
        const int fit_aligned = ((std::max(0, cfg.vram_fit_ctx) * 3 / 4) / kPageTokens) * kPageTokens;
        dev_cap_ = std::min(hot_cap, std::max(0, fit_aligned));
    }

    // Tier 1 (Host RAM): bounded by host available memory, cgroup limit, and optional XESTRATA_ELASTIC_KV_RAM_MB.
    const uint64_t avail = elastic_avail_ram_bytes(0);
    const size_t per_pos_all = static_cast<size_t>(n_gv_) * static_cast<size_t>(max_slots_) *
                               static_cast<size_t>(n_head_kv_) * static_cast<size_t>(head_dim_) * 4u;
    uint64_t kv_ram_budget = 0;
    if (const char* e = strata::env_get("ELASTIC_KV_RAM_MB"); e != nullptr && e[0] != '\0') {
        const long long mb = std::strtoll(e, nullptr, 10);
        kv_ram_budget = mb > 0 ? (static_cast<uint64_t>(mb) << 20) : 0ull;
    } else if (env_truthy("ELASTIC_KV_SSD_FORCE")) {
        kv_ram_budget = static_cast<uint64_t>(4 * kPageTokens) * static_cast<uint64_t>(per_pos_all);
    } else {
        const uint64_t cap_env = elastic_ram_cap_bytes();
        const uint64_t reserve = detail::ram_headroom(
            (cap_env > 0 && cap_env <= (16ull << 30)) ? (3584ull << 20) : (6144ull << 20));
        if (avail > reserve) kv_ram_budget = ((avail - reserve) * 3ull) / 4ull;
    }

    const int need_tail = std::max(0, max_ctx_ - dev_cap_);
    int t1_fit = per_pos_all > 0
                     ? static_cast<int>(std::min<uint64_t>(static_cast<uint64_t>(need_tail), kv_ram_budget / per_pos_all))
                     : need_tail;
    if (t1_fit < need_tail) t1_fit = (t1_fit / kPageTokens) * kPageTokens;
    tier1_max_ctx_ = std::max(0, t1_fit);
    tier1_alloc_ctx_ = 0;
    ssd_base_ = dev_cap_ + tier1_max_ctx_;
    alloc_ctx_ = dev_cap_;
    num_ssd_pages_ = max_ctx_ > ssd_base_ ? ((max_ctx_ - ssd_base_ + kPageTokens - 1) / kPageTokens) : 0;

    k_bytes_page_ = static_cast<size_t>(max_slots_) * static_cast<size_t>(kPageTokens) *
                    static_cast<size_t>(n_head_kv_) * static_cast<size_t>(head_dim_) * sizeof(uint16_t);
    const size_t raw_pb = k_bytes_page_ * 2u;
    page_bytes_ = ((raw_pb + kAlignBytes - 1u) / kAlignBytes) * kAlignBytes;

    tier0_k_.assign(static_cast<size_t>(n_gv_), nullptr);
    tier0_v_.assign(static_cast<size_t>(n_gv_), nullptr);
    tier1_k_.assign(static_cast<size_t>(n_gv_), nullptr);
    tier1_v_.assign(static_cast<size_t>(n_gv_), nullptr);
    write_buf_.assign(static_cast<size_t>(n_gv_), PageBuf{});
    slot_max_pos_.assign(static_cast<size_t>(max_slots_), 0);
    if (num_ssd_pages_ > 0) page_written_.assign(static_cast<size_t>(n_gv_) * static_cast<size_t>(num_ssd_pages_), 0u);
    enabled_ = true;

    out.dev_cap = dev_cap_;
    out.tier1_max_ctx = tier1_max_ctx_;
    out.ssd_base = ssd_base_;
    out.num_ssd_pages = num_ssd_pages_;
    out.page_bytes = page_bytes_;

    std::fprintf(stderr,
                 "xestrata elastic-kv: 3-tier plan (visits=%d, max_ctx=%d, slots=%d, avail_ram=%.2f GiB): "
                 "Tier0(VRAM)=%d tok, Tier1(RAM cap)=%d tok (%.2f GiB max), Tier2(NVMe SSD)=%d tok "
                 "(%d pages x %.2f MiB, ssd_base=%d)\n",
                 n_gv_, max_ctx_, max_slots_, static_cast<double>(avail) / 1073741824.0,
                 dev_cap_, tier1_max_ctx_,
                 static_cast<double>(static_cast<uint64_t>(tier1_max_ctx_) * per_pos_all) / 1073741824.0,
                 std::max(0, max_ctx_ - ssd_base_), num_ssd_pages_,
                 static_cast<double>(page_bytes_) / 1048576.0, ssd_base_);
    return true;
}

void ElasticKvSsd::attach_tier0(const std::vector<uint16_t*>& tier0_k, const std::vector<uint16_t*>& tier0_v) {
    if (static_cast<int>(tier0_k.size()) == n_gv_) tier0_k_ = tier0_k;
    if (static_cast<int>(tier0_v.size()) == n_gv_) tier0_v_ = tier0_v;
}

bool ElasticKvSsd::alloc_page_buf(PageBuf& pb) {
    pb = PageBuf{};
    const size_t alloc_sz = page_bytes_ + kAlignBytes;
    if (!strata::gpu::alloc_host(&pb.raw, alloc_sz) || pb.raw == nullptr) {
        pb.raw = nullptr;
        return false;
    }
    const uintptr_t h_addr = reinterpret_cast<uintptr_t>(pb.raw);
    const uintptr_t h_al = (h_addr + kAlignBytes - 1u) & ~(static_cast<uintptr_t>(kAlignBytes) - 1u);
    pb.h_base = reinterpret_cast<uint8_t*>(h_al);
    pb.kernel_readable = strata::gpu::kernels_read_host(pb.h_base);
    std::memset(pb.h_base, 0, page_bytes_);
    return true;
}

void ElasticKvSsd::free_page_buf(PageBuf& pb) {
    if (pb.raw != nullptr) {
        strata::gpu::free(pb.raw);
        pb.raw = nullptr;
    }
    pb.h_base = nullptr;
    pb.kernel_readable = false;
    pb.cur_gv = -1;
    pb.cur_page = -1;
    pb.dirty = false;
}

bool ElasticKvSsd::ensure_dev_stage(std::string& err) {
    if (dev_stage_k_ != nullptr && dev_stage_v_ != nullptr) return true;
    void* dk = nullptr;
    void* dv = nullptr;
    if (!strata::gpu::alloc_device(&dk, k_bytes_page_) || !strata::gpu::alloc_device(&dv, k_bytes_page_)) {
        if (dk != nullptr) strata::gpu::free(dk);
        if (dv != nullptr) strata::gpu::free(dv);
        err = "ElasticKvSsd: failed to allocate VRAM page staging buffer";
        return false;
    }
    dev_stage_k_ = static_cast<uint16_t*>(dk);
    dev_stage_v_ = static_cast<uint16_t*>(dv);
    return true;
}

bool ElasticKvSsd::ensure_decode_run_bufs(int M, std::string& err) {
    if (M <= run_cap_M_ && d_run_o_ != nullptr) return true;
    if (d_run_m_ != nullptr) { strata::gpu::free(d_run_m_); d_run_m_ = nullptr; }
    if (d_run_l_ != nullptr) { strata::gpu::free(d_run_l_); d_run_l_ = nullptr; }
    if (d_run_o_ != nullptr) { strata::gpu::free(d_run_o_); d_run_o_ = nullptr; }
    run_cap_M_ = 0;
    const int cap = std::max(M, 32);
    const size_t ml_b = static_cast<size_t>(cap) * static_cast<size_t>(n_head_) * sizeof(float);
    const size_t o_b = ml_b * static_cast<size_t>(head_dim_);
    void *dm = nullptr, *dl = nullptr, *do_p = nullptr;
    if (!strata::gpu::alloc_device(&dm, ml_b) || !strata::gpu::alloc_device(&dl, ml_b) ||
        !strata::gpu::alloc_device(&do_p, o_b)) {
        if (dm != nullptr) strata::gpu::free(dm);
        if (dl != nullptr) strata::gpu::free(dl);
        if (do_p != nullptr) strata::gpu::free(do_p);
        err = "ElasticKvSsd: failed to allocate online-softmax accumulators";
        return false;
    }
    d_run_m_ = static_cast<float*>(dm);
    d_run_l_ = static_cast<float*>(dl);
    d_run_o_ = static_cast<float*>(do_p);
    run_cap_M_ = cap;
    return true;
}

uint64_t ElasticKvSsd::page_file_offset(int gv, int page) const noexcept {
    return (static_cast<uint64_t>(gv) * static_cast<uint64_t>(num_ssd_pages_) + static_cast<uint64_t>(page)) *
           static_cast<uint64_t>(page_bytes_);
}

bool ElasticKvSsd::pw_get(int gv, int page) const {
    std::lock_guard<std::mutex> lk(pw_mu_);
    return page_written_[static_cast<size_t>(gv) * static_cast<size_t>(num_ssd_pages_) + static_cast<size_t>(page)] != 0;
}

void ElasticKvSsd::pw_set(int gv, int page) {
    std::lock_guard<std::mutex> lk(pw_mu_);
    page_written_[static_cast<size_t>(gv) * static_cast<size_t>(num_ssd_pages_) + static_cast<size_t>(page)] = 1u;
}

bool ElasticKvSsd::raw_write_page(int gv, int page, const uint8_t* src) noexcept {
    const uint64_t off = page_file_offset(gv, page);
    size_t done = 0;
#if defined(_WIN32)
    HANDLE hf = reinterpret_cast<HANDLE>(h_file_);
    HANDLE ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    bool ok = hf != nullptr;
    while (ok && done < page_bytes_) {
        OVERLAPPED ov{};
        const uint64_t cur = off + done;
        ov.Offset = static_cast<DWORD>(cur & 0xFFFFFFFFu);
        ov.OffsetHigh = static_cast<DWORD>(cur >> 32);
        ov.hEvent = ev;
        if (ev != nullptr) ResetEvent(ev);
        const DWORD chunk = static_cast<DWORD>(std::min<size_t>(page_bytes_ - done, 1u << 28));
        DWORD nw = 0;
        if (!WriteFile(hf, src + done, chunk, &nw, &ov)) {
            if (GetLastError() == ERROR_IO_PENDING) {
                if (!GetOverlappedResult(hf, &ov, &nw, TRUE) || nw == 0) { ok = false; break; }
            } else {
                ok = false;
                break;
            }
        }
        if (nw == 0) { ok = false; break; }
        done += nw;
    }
    if (ev != nullptr) CloseHandle(ev);
    if (!ok) return false;
#else
    const uint8_t* io_src = src;
    if (write_bounce_ != nullptr) {
        std::memcpy(write_bounce_, src, page_bytes_);
        io_src = write_bounce_;
    }
    while (done < page_bytes_) {
        const ssize_t n = ::pwrite(fd_, io_src + done, page_bytes_ - done, static_cast<off_t>(off + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        done += static_cast<size_t>(n);
    }
    if (!ssd_direct_) {
#if defined(POSIX_FADV_DONTNEED)
        (void) ::posix_fadvise(fd_, static_cast<off_t>(off), static_cast<off_t>(page_bytes_), POSIX_FADV_DONTNEED);
#endif
    }
#endif
    pw_set(gv, page);
    ssd_bytes_written_.fetch_add(page_bytes_, std::memory_order_relaxed);
    ssd_pages_written_.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool ElasticKvSsd::raw_read_page(int gv, int page, uint8_t* dst) noexcept {
    if (!pw_get(gv, page)) {
        std::memset(dst, 0, page_bytes_);
        return true;
    }
    const uint64_t off = page_file_offset(gv, page);
    size_t done = 0;
#if defined(_WIN32)
    HANDLE hf = reinterpret_cast<HANDLE>(h_file_);
    HANDLE ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    bool ok = hf != nullptr;
    while (ok && done < page_bytes_) {
        OVERLAPPED ov{};
        const uint64_t cur = off + done;
        ov.Offset = static_cast<DWORD>(cur & 0xFFFFFFFFu);
        ov.OffsetHigh = static_cast<DWORD>(cur >> 32);
        ov.hEvent = ev;
        if (ev != nullptr) ResetEvent(ev);
        const DWORD chunk = static_cast<DWORD>(std::min<size_t>(page_bytes_ - done, 1u << 28));
        DWORD nr = 0;
        if (!ReadFile(hf, dst + done, chunk, &nr, &ov)) {
            const DWORD le = GetLastError();
            if (le == ERROR_IO_PENDING) {
                if (!GetOverlappedResult(hf, &ov, &nr, TRUE)) {
                    if (GetLastError() == ERROR_HANDLE_EOF) break;
                    ok = false;
                    break;
                }
            } else if (le == ERROR_HANDLE_EOF) {
                break;
            } else {
                ok = false;
                break;
            }
        }
        if (nr == 0) break;
        done += nr;
    }
    if (ev != nullptr) CloseHandle(ev);
    if (!ok) return false;
#else
    uint8_t* io_dst = read_bounce_ != nullptr ? read_bounce_ : dst;
    while (done < page_bytes_) {
        const ssize_t n = ::pread(fd_, io_dst + done, page_bytes_ - done, static_cast<off_t>(off + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) break;
        done += static_cast<size_t>(n);
    }
    if (!ssd_direct_) {
#if defined(POSIX_FADV_DONTNEED)
        (void) ::posix_fadvise(fd_, static_cast<off_t>(off), static_cast<off_t>(page_bytes_), POSIX_FADV_DONTNEED);
#endif
    }
    if (done < page_bytes_) std::memset(io_dst + done, 0, page_bytes_ - done);
    if (read_bounce_ != nullptr) std::memcpy(dst, read_bounce_, page_bytes_);
    done = page_bytes_;
#endif
    if (done < page_bytes_) std::memset(dst + done, 0, page_bytes_ - done);
    ssd_bytes_read_.fetch_add(page_bytes_, std::memory_order_relaxed);
    ssd_pages_read_.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool ElasticKvSsd::ensure_ssd_open(std::string& err) {
    if (ssd_open_) return true;
    if (num_ssd_pages_ <= 0) {
        err = "ElasticKvSsd: Tier-2 SSD has 0 pages planned";
        return false;
    }

    std::string dir;
    if (const char* e = strata::env_get("ELASTIC_KV_SSD_DIR"); e != nullptr && e[0] != '\0') {
        dir = e;
    } else {
#if defined(_WIN32)
        wchar_t tmpw[MAX_PATH]{};
        const DWORD n = GetTempPathW(MAX_PATH, tmpw);
        if (n > 0 && n < MAX_PATH) {
            const int u8 = WideCharToMultiByte(CP_UTF8, 0, tmpw, -1, nullptr, 0, nullptr, nullptr);
            if (u8 > 1) {
                std::string tmp(static_cast<size_t>(u8 - 1), '\0');
                WideCharToMultiByte(CP_UTF8, 0, tmpw, -1, tmp.data(), u8, nullptr, nullptr);
                dir = tmp + "xestrata_kv_ssd";
            }
        }
        if (dir.empty()) dir = ".\\xestrata_kv_ssd";
#else
        dir = "/tmp/xestrata_kv_ssd-" + std::to_string(static_cast<unsigned long long>(::getuid()));
#endif
    }

#if defined(_WIN32)
    auto to_wide = [](const std::string& s) {
        const int wl = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
        std::vector<wchar_t> w(static_cast<size_t>(wl > 0 ? wl : 1), L'\0');
        if (wl > 0) MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, w.data(), wl);
        return w;
    };
    const auto wdir = to_wide(dir);
    CreateDirectoryW(wdir.data(), nullptr);
    static std::atomic<uint64_t> uid_gen{1};
    ssd_path_ = dir + "\\kv_tier2_" + std::to_string(GetCurrentProcessId()) + "_" +
                std::to_string(uid_gen.fetch_add(1)) + ".bin";
    const auto wpath = to_wide(ssd_path_);
    HANDLE hf = CreateFileW(wpath.data(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS,
                            FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE | FILE_FLAG_OVERLAPPED |
                                FILE_FLAG_NO_BUFFERING,
                            nullptr);
    if (hf != INVALID_HANDLE_VALUE) {
        ssd_direct_ = true;
    } else {
        hf = CreateFileW(wpath.data(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS,
                         FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE | FILE_FLAG_OVERLAPPED, nullptr);
        if (hf == INVALID_HANDLE_VALUE) {
            err = "ElasticKvSsd: cannot create Tier-2 file " + ssd_path_;
            return false;
        }
        ssd_direct_ = false;
    }
    h_file_ = reinterpret_cast<void*>(hf);
#else
    (void) ::mkdir(dir.c_str(), 0700);
    {
        struct stat sd{};
        if (::lstat(dir.c_str(), &sd) != 0 || !S_ISDIR(sd.st_mode) || sd.st_uid != ::geteuid() ||
            (sd.st_mode & 077) != 0) {
            err = "ElasticKvSsd: Tier-2 SSD directory " + dir +
                  " is not a private directory owned by this user; set XESTRATA_ELASTIC_KV_SSD_DIR";
            return false;
        }
        struct statvfs sv{};
        if (::statvfs(dir.c_str(), &sv) == 0) {
            const uint64_t avail = static_cast<uint64_t>(sv.f_bavail) * static_cast<uint64_t>(sv.f_frsize);
            const uint64_t need = static_cast<uint64_t>(n_gv_) * static_cast<uint64_t>(num_ssd_pages_) *
                                  static_cast<uint64_t>(page_bytes_);
            if (avail < need) {
                char msg[256];
                std::snprintf(msg, sizeof msg,
                              "ElasticKvSsd: Tier-2 SSD directory %s has %.1f GiB free, plan needs %.1f GiB",
                              dir.c_str(), static_cast<double>(avail) / 1073741824.0,
                              static_cast<double>(need) / 1073741824.0);
                err = msg;
                return false;
            }
        }
    }
    static std::atomic<uint64_t> uid_gen{1};
    ssd_path_ = dir + "/kv_tier2_" + std::to_string(::getpid()) + "_" + std::to_string(uid_gen.fetch_add(1)) + ".bin";
#if defined(O_DIRECT)
    fd_ = ::open(ssd_path_.c_str(), O_RDWR | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC | O_DIRECT, 0600);
    if (fd_ >= 0) {
        ssd_direct_ = true;
    } else {
        fd_ = ::open(ssd_path_.c_str(), O_RDWR | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
        ssd_direct_ = false;
    }
#else
    fd_ = ::open(ssd_path_.c_str(), O_RDWR | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    ssd_direct_ = false;
#endif
    if (fd_ < 0) {
        err = "ElasticKvSsd: cannot create Tier-2 file " + ssd_path_;
        return false;
    }
    (void) ::unlink(ssd_path_.c_str());
#endif

    for (int g = 0; g < n_gv_; ++g) {
        if (!alloc_page_buf(write_buf_[static_cast<size_t>(g)])) {
            free_ssd_only();
            err = "ElasticKvSsd: failed to allocate Tier-2 write staging buffer";
            return false;
        }
    }
    for (int b = 0; b < 2; ++b) {
        if (!alloc_page_buf(read_buf_[b]) || !strata::gpu::event_create(&ev_read_done_[b], false)) {
            free_ssd_only();
            err = "ElasticKvSsd: failed to allocate Tier-2 read staging buffer";
            return false;
        }
        read_ev_pending_[b] = false;
    }

#if !defined(_WIN32) && defined(O_DIRECT)
    // Probe O_DIRECT write compatibility at run time:
    //  - EFAULT occurs when driver-mapped host USM (e.g. Level Zero VM_PFNMAP) cannot be pinned by FOLL_PIN: probe
    //    aligned anonymous bounce buffers to keep true O_DIRECT with zero OS page-cache bloat.
    //  - Any other failure (e.g. EINVAL on overlayfs/tmpfs) falls back cleanly to buffered + POSIX_FADV_DONTNEED.
    if (ssd_direct_) {
        const ssize_t pw = ::pwrite(fd_, read_buf_[0].h_base, kAlignBytes, 0);
        if (pw < 0) {
            bool fallback_buffered = true;
            if (errno == EFAULT) {
                void* wb = nullptr;
                void* rb = nullptr;
                if (::posix_memalign(&wb, kAlignBytes, page_bytes_) == 0 &&
                    ::posix_memalign(&rb, kAlignBytes, page_bytes_) == 0 && wb != nullptr && rb != nullptr) {
                    std::memset(wb, 0, page_bytes_);
                    std::memset(rb, 0, page_bytes_);
                    const ssize_t pw2 = ::pwrite(fd_, rb, kAlignBytes, 0);
                    if (pw2 == static_cast<ssize_t>(kAlignBytes)) {
                        write_bounce_ = static_cast<uint8_t*>(wb);
                        read_bounce_ = static_cast<uint8_t*>(rb);
                        fallback_buffered = false;
                    } else {
                        std::free(wb);
                        std::free(rb);
                    }
                } else {
                    std::free(wb);
                    std::free(rb);
                }
            }
            if (fallback_buffered) {
                ::close(fd_);
                ssd_direct_ = false;
                fd_ = ::open(ssd_path_.c_str(), O_RDWR | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
                if (fd_ < 0) {
                    free_ssd_only();
                    err = "ElasticKvSsd: buffered fallback open failed for " + ssd_path_;
                    return false;
                }
                (void) ::unlink(ssd_path_.c_str());
            }
        }
    }
#endif

    io_stop_ = false;
    io_busy_ = false;
    io_req_.valid = false;
    io_thr_ = std::thread([this]() {
        for (;;) {
            AsyncReadReq rq{};
            {
                std::unique_lock<std::mutex> lk(io_mu_);
                io_cv_.wait(lk, [&]() { return io_stop_ || io_req_.valid; });
                if (io_stop_) break;
                rq = io_req_;
                io_req_.valid = false;
            }
            const bool ok = raw_read_page(rq.gv, rq.page, read_buf_[rq.buf_idx].h_base);
            {
                std::lock_guard<std::mutex> lk(io_mu_);
                read_buf_[rq.buf_idx].cur_gv = ok ? rq.gv : -1;
                read_buf_[rq.buf_idx].cur_page = ok ? rq.page : -1;
                io_ok_ = ok;
                io_busy_ = false;
            }
            io_cv_.notify_all();
        }
    });

    ssd_open_ = true;
#if defined(_WIN32)
    const int use_bounce = 0;
#else
    const int use_bounce = write_bounce_ != nullptr ? 1 : 0;
#endif
    std::fprintf(stderr,
                 "xestrata elastic-kv: Tier-2 NVMe SSD active: %s (direct=%d, bounce=%d, %d pages x %.2f MiB/visit, "
                 "staging=%.1f MiB pinned)\n",
                 ssd_path_.c_str(), static_cast<int>(ssd_direct_), use_bounce, num_ssd_pages_,
                 static_cast<double>(page_bytes_) / 1048576.0,
                 static_cast<double>(static_cast<size_t>(n_gv_ + 2) * page_bytes_) / 1048576.0);
    return true;
}

void ElasticKvSsd::wait_buf_gpu_done(int buf_idx) {
    if (buf_idx >= 0 && buf_idx < 2 && read_ev_pending_[buf_idx] && ev_read_done_[buf_idx] != nullptr) {
        (void) strata::gpu::event_sync(ev_read_done_[buf_idx]);
        read_ev_pending_[buf_idx] = false;
    }
}

void ElasticKvSsd::mark_buf_gpu_used(int buf_idx, strata::gpu::Stream cs) {
    if (buf_idx >= 0 && buf_idx < 2 && ev_read_done_[buf_idx] != nullptr) {
        if (strata::gpu::event_record(ev_read_done_[buf_idx], cs)) read_ev_pending_[buf_idx] = true;
    }
}

void ElasticKvSsd::submit_async_read(int buf_idx, int gv, int page) {
    (void) wait_async_read();
    wait_buf_gpu_done(buf_idx);
    std::lock_guard<std::mutex> lk(io_mu_);
    io_busy_ = true;
    io_req_ = {true, buf_idx, gv, page};
    io_cv_.notify_one();
}

bool ElasticKvSsd::wait_async_read() {
    std::unique_lock<std::mutex> lk(io_mu_);
    io_cv_.wait(lk, [&]() { return !io_busy_; });
    return io_ok_;
}

bool ElasticKvSsd::ensure_cap(int needed_pos, strata::gpu::Stream cs, bool& grew_tier1, std::string& err) {
    grew_tier1 = false;
    if (!enabled_) return true;
    if (needed_pos <= alloc_ctx_) return true;
    if (needed_pos > max_ctx_) {
        err = "ElasticKvSsd: position exceeds max_ctx";
        return false;
    }

    const int need_t1 = std::min(tier1_max_ctx_, std::max(0, needed_pos - dev_cap_));
    if (need_t1 > tier1_alloc_ctx_) {
        int want_t1;
        if (needed_pos > ssd_base_) {
            want_t1 = tier1_max_ctx_;
        } else {
            int step = std::max(16384, tier1_alloc_ctx_ > 0 ? tier1_alloc_ctx_ * 2 : 16384);
            if (step > tier1_alloc_ctx_ + 131072) step = tier1_alloc_ctx_ + 131072;
            want_t1 = std::min(tier1_max_ctx_, std::max(need_t1, step));
            if (want_t1 < tier1_max_ctx_) want_t1 = ((want_t1 + kPageTokens - 1) / kPageTokens) * kPageTokens;
            want_t1 = std::min(tier1_max_ctx_, want_t1);
        }

        if (!strata::gpu::stream_sync(cs)) {
            err = std::string("ElasticKvSsd: stream sync before Tier-1 grow: ") + strata::gpu::last_error();
            return false;
        }
        const int old_h = tier1_alloc_ctx_;
        const size_t kv_dim = static_cast<size_t>(n_head_kv_) * static_cast<size_t>(head_dim_);
        const size_t old_slot_el = static_cast<size_t>(old_h) * kv_dim;
        const size_t new_slot_el = static_cast<size_t>(want_t1) * kv_dim;
        const size_t new_bytes = static_cast<size_t>(max_slots_) * new_slot_el * sizeof(uint16_t);

        bool all_ok = true;
        bool readable = true;
        std::vector<uint16_t*> new_k(static_cast<size_t>(n_gv_), nullptr);
        std::vector<uint16_t*> new_v(static_cast<size_t>(n_gv_), nullptr);
        for (int gv = 0; gv < n_gv_; ++gv) {
            void* rk = nullptr;
            void* rv = nullptr;
            if (!strata::gpu::alloc_host(&rk, new_bytes) || !strata::gpu::alloc_host(&rv, new_bytes)) {
                if (rk != nullptr) strata::gpu::free(rk);
                if (rv != nullptr) strata::gpu::free(rv);
                all_ok = false;
                break;
            }
            new_k[static_cast<size_t>(gv)] = static_cast<uint16_t*>(rk);
            new_v[static_cast<size_t>(gv)] = static_cast<uint16_t*>(rv);
            readable = readable && strata::gpu::kernels_read_host(rk) && strata::gpu::kernels_read_host(rv);
            if (old_h > 0) {
                for (int sl = 0; sl < max_slots_; ++sl) {
                    std::memcpy(new_k[static_cast<size_t>(gv)] + static_cast<size_t>(sl) * new_slot_el,
                                tier1_k_[static_cast<size_t>(gv)] + static_cast<size_t>(sl) * old_slot_el,
                                old_slot_el * sizeof(uint16_t));
                    std::memcpy(new_v[static_cast<size_t>(gv)] + static_cast<size_t>(sl) * new_slot_el,
                                tier1_v_[static_cast<size_t>(gv)] + static_cast<size_t>(sl) * old_slot_el,
                                old_slot_el * sizeof(uint16_t));
                }
            }
            // Free old visit buffers immediately to keep transient RSS delta bounded to 1/n_gv!
            if (tier1_k_[static_cast<size_t>(gv)] != nullptr) strata::gpu::free(tier1_k_[static_cast<size_t>(gv)]);
            if (tier1_v_[static_cast<size_t>(gv)] != nullptr) strata::gpu::free(tier1_v_[static_cast<size_t>(gv)]);
            tier1_k_[static_cast<size_t>(gv)] = new_k[static_cast<size_t>(gv)];
            tier1_v_[static_cast<size_t>(gv)] = new_v[static_cast<size_t>(gv)];
        }
        if (all_ok) {
            tier1_alloc_ctx_ = want_t1;
            tier1_kernel_readable_ = readable;
            alloc_ctx_ = dev_cap_ + want_t1;
            grew_tier1 = true;
            const auto ms = query_proc_mem_stats();
            std::fprintf(stderr,
                         "xestrata elastic-kv: Tier-1 RAM grown: %d VRAM + %d RAM = %d tok (VmRSS=%.2f GiB, "
                         "VmHWM=%.2f GiB, direct_kernel=%d)\n",
                         dev_cap_, tier1_alloc_ctx_, alloc_ctx_,
                         static_cast<double>(ms.vm_rss_bytes) / 1073741824.0,
                         static_cast<double>(ms.vm_hwm_bytes) / 1073741824.0,
                         static_cast<int>(tier1_kernel_readable_));
        } else {
            // Seal Tier-1 at old_h (page-aligned) and fail over to Tier-2 NVMe SSD!
            // Note: earlier visits that already grew stay valid for positions [0, old_h) at stride want_t1; shrink them
            // back into old_h-strided buffers if old_h > 0, else release them cleanly.
            for (int gv = 0; gv < n_gv_; ++gv) {
                if (new_k[static_cast<size_t>(gv)] == nullptr) continue;
                if (old_h == 0) {
                    strata::gpu::free(tier1_k_[static_cast<size_t>(gv)]);
                    strata::gpu::free(tier1_v_[static_cast<size_t>(gv)]);
                    tier1_k_[static_cast<size_t>(gv)] = nullptr;
                    tier1_v_[static_cast<size_t>(gv)] = nullptr;
                } else {
                    for (int sl = 1; sl < max_slots_; ++sl) {
                        std::memmove(tier1_k_[static_cast<size_t>(gv)] + static_cast<size_t>(sl) * old_slot_el,
                                     tier1_k_[static_cast<size_t>(gv)] + static_cast<size_t>(sl) * new_slot_el,
                                     old_slot_el * sizeof(uint16_t));
                        std::memmove(tier1_v_[static_cast<size_t>(gv)] + static_cast<size_t>(sl) * old_slot_el,
                                     tier1_v_[static_cast<size_t>(gv)] + static_cast<size_t>(sl) * new_slot_el,
                                     old_slot_el * sizeof(uint16_t));
                    }
                }
            }
            tier1_max_ctx_ = (old_h / kPageTokens) * kPageTokens;
            ssd_base_ = dev_cap_ + tier1_max_ctx_;
            num_ssd_pages_ = max_ctx_ > ssd_base_ ? ((max_ctx_ - ssd_base_ + kPageTokens - 1) / kPageTokens) : 0;
            page_written_.assign(static_cast<size_t>(n_gv_) * static_cast<size_t>(num_ssd_pages_), 0u);
            grew_tier1 = true;
            std::fprintf(stderr,
                         "xestrata elastic-kv: Tier-1 RAM ceiling hit at %d tok; sealing Tier-1 & failing over to "
                         "Tier-2 NVMe SSD (ssd_base=%d)\n",
                         old_h, ssd_base_);
        }
    }

    if (needed_pos > ssd_base_) {
        if (!ensure_ssd_open(err)) return false;
        alloc_ctx_ = max_ctx_;
    }
    return needed_pos <= alloc_ctx_;
}

bool ElasticKvSsd::flush_write_buf(int gv, strata::gpu::Stream cs, std::string& err) {
    PageBuf& wb = write_buf_[static_cast<size_t>(gv)];
    if (!wb.dirty || wb.cur_page < 0) return true;
    if (!strata::gpu::stream_sync(cs)) {
        err = std::string("ElasticKvSsd: stream sync before page flush: ") + strata::gpu::last_error();
        return false;
    }
    if (!raw_write_page(gv, wb.cur_page, wb.h_base)) {
        err = "ElasticKvSsd: Tier-2 SSD write failed (visit " + std::to_string(gv) + ", page " +
              std::to_string(wb.cur_page) + ")";
        return false;
    }
    wb.dirty = false;
    return true;
}

bool ElasticKvSsd::bind_write_page(int gv, int pg, strata::gpu::Stream cs, std::string& err) {
    if (!ensure_ssd_open(err)) return false;
    PageBuf& wb = write_buf_[static_cast<size_t>(gv)];
    if (wb.cur_gv == gv && wb.cur_page == pg) return true;
    if (!flush_write_buf(gv, cs, err)) return false;
    if (pw_get(gv, pg)) {
        if (!raw_read_page(gv, pg, wb.h_base)) {
            err = "ElasticKvSsd: Tier-2 SSD read failed (visit " + std::to_string(gv) + ", page " +
                  std::to_string(pg) + ")";
            return false;
        }
    } else {
        std::memset(wb.h_base, 0, page_bytes_);
    }
    wb.cur_gv = gv;
    wb.cur_page = pg;
    return true;
}

bool ElasticKvSsd::store_batch(int visit, const float* k_in, const float* v_in, const int32_t* d_slot_ids,
                               const int32_t* d_pos, int p_min, int p_max, int M, float qk_clip, float eps,
                               strata::gpu::Stream cs, std::string& err) {
    const int gv = global_visit_index(visit);
    if (gv < 0 || M <= 0) return true;

    // 1. Tier 0 (VRAM): [0 .. dev_cap_)
    if (dev_cap_ > 0 && p_min < dev_cap_) {
        kernels::kv_clip_rms_store_f16_range(k_in, v_in, tier0_k_[static_cast<size_t>(gv)],
                                             tier0_v_[static_cast<size_t>(gv)], d_slot_ids, d_pos, M, n_head_kv_,
                                             head_dim_, qk_clip, eps, 0, dev_cap_, cs);
    }

    // 2. Tier 1 (Host RAM): [dev_cap_ .. dev_cap_ + tier1_alloc_ctx_)
    const int t1_end = dev_cap_ + tier1_alloc_ctx_;
    if (tier1_alloc_ctx_ > 0 && p_max >= dev_cap_ && p_min < t1_end) {
        uint16_t* hk = tier1_k_[static_cast<size_t>(gv)];
        uint16_t* hv = tier1_v_[static_cast<size_t>(gv)];
        if (tier1_kernel_readable_) {
            kernels::kv_clip_rms_store_f16_range(k_in, v_in, hk, hv, d_slot_ids, d_pos, M, n_head_kv_, head_dim_,
                                                 qk_clip, eps, dev_cap_, tier1_alloc_ctx_, cs);
        } else {
            if (!ensure_dev_stage(err)) return false;
            const size_t kv_dim = static_cast<size_t>(n_head_kv_) * static_cast<size_t>(head_dim_);
            const int lo = std::max(dev_cap_, p_min);
            const int hi = std::min(t1_end - 1, p_max);
            for (int pos0 = lo; pos0 <= hi; ) {
                const int len = std::min(kPageTokens, hi - pos0 + 1);
                const int l0 = pos0 - dev_cap_;
                const size_t copy_b = static_cast<size_t>(len) * kv_dim * sizeof(uint16_t);
                std::vector<strata::gpu::CopyOp> h2d_ops;
                h2d_ops.reserve(static_cast<size_t>(max_slots_) * 2);
                for (int sl = 0; sl < max_slots_; ++sl) {
                    const size_t h_off = (static_cast<size_t>(sl) * static_cast<size_t>(tier1_alloc_ctx_) +
                                          static_cast<size_t>(l0)) * kv_dim;
                    const size_t d_off = static_cast<size_t>(sl) * static_cast<size_t>(len) * kv_dim;
                    h2d_ops.push_back({dev_stage_k_ + d_off, hk + h_off, copy_b});
                    h2d_ops.push_back({dev_stage_v_ + d_off, hv + h_off, copy_b});
                }
                if (!strata::gpu::copy_batch_async(h2d_ops.data(), h2d_ops.size(), cs, "ElasticKvSsd Tier-1 H2D")) {
                    err = std::string("ElasticKvSsd: Tier-1 stage H2D: ") + strata::gpu::last_error();
                    return false;
                }
                kernels::kv_clip_rms_store_f16_range(k_in, v_in, dev_stage_k_, dev_stage_v_, d_slot_ids, d_pos, M,
                                                     n_head_kv_, head_dim_, qk_clip, eps, pos0, len, cs);
                std::vector<strata::gpu::CopyOp> d2h_ops;
                d2h_ops.reserve(static_cast<size_t>(max_slots_) * 2);
                for (int sl = 0; sl < max_slots_; ++sl) {
                    const size_t h_off = (static_cast<size_t>(sl) * static_cast<size_t>(tier1_alloc_ctx_) +
                                          static_cast<size_t>(l0)) * kv_dim;
                    const size_t d_off = static_cast<size_t>(sl) * static_cast<size_t>(len) * kv_dim;
                    d2h_ops.push_back({hk + h_off, dev_stage_k_ + d_off, copy_b});
                    d2h_ops.push_back({hv + h_off, dev_stage_v_ + d_off, copy_b});
                }
                if (!strata::gpu::copy_batch_async(d2h_ops.data(), d2h_ops.size(), cs, "ElasticKvSsd Tier-1 D2H")) {
                    err = std::string("ElasticKvSsd: Tier-1 stage D2H: ") + strata::gpu::last_error();
                    return false;
                }
                pos0 += len;
            }
        }
    }

    // 3. Tier 2 (NVMe SSD): [ssd_base_ .. max_ctx_)
    if (num_ssd_pages_ > 0 && p_max >= ssd_base_) {
        const int beg_pg = std::max(0, (std::max(p_min, ssd_base_) - ssd_base_) / kPageTokens);
        const int end_pg = std::min(num_ssd_pages_ - 1, (p_max - ssd_base_) / kPageTokens);
        for (int pg = beg_pg; pg <= end_pg; ++pg) {
            if (!bind_write_page(gv, pg, cs, err)) return false;
            const int pstart = ssd_base_ + pg * kPageTokens;
            PageBuf& wb = write_buf_[static_cast<size_t>(gv)];
            auto* pk = reinterpret_cast<uint16_t*>(wb.h_base);
            auto* pv = reinterpret_cast<uint16_t*>(wb.h_base + k_bytes_page_);
            if (wb.kernel_readable) {
                kernels::kv_clip_rms_store_f16_range(k_in, v_in, pk, pv, d_slot_ids, d_pos, M, n_head_kv_, head_dim_,
                                                     qk_clip, eps, pstart, kPageTokens, cs);
            } else {
                if (!ensure_dev_stage(err)) return false;
                if (!strata::gpu::copy_async(dev_stage_k_, pk, k_bytes_page_, cs) ||
                    !strata::gpu::copy_async(dev_stage_v_, pv, k_bytes_page_, cs)) {
                    err = std::string("ElasticKvSsd: Tier-2 write stage H2D: ") + strata::gpu::last_error();
                    return false;
                }
                kernels::kv_clip_rms_store_f16_range(k_in, v_in, dev_stage_k_, dev_stage_v_, d_slot_ids, d_pos, M,
                                                     n_head_kv_, head_dim_, qk_clip, eps, pstart, kPageTokens, cs);
                if (!strata::gpu::copy_async(pk, dev_stage_k_, k_bytes_page_, cs) ||
                    !strata::gpu::copy_async(pv, dev_stage_v_, k_bytes_page_, cs)) {
                    err = std::string("ElasticKvSsd: Tier-2 write stage D2H: ") + strata::gpu::last_error();
                    return false;
                }
            }
            wb.dirty = true;
            if (p_max >= pstart + kPageTokens - 1 && pg < end_pg) {
                if (!flush_write_buf(gv, cs, err)) return false;
            }
        }
    }
    return true;
}

bool ElasticKvSsd::attend_batch(int visit, const float* q_buf, const float* r_buf, const float* rel_proj_pad,
                                const float* sinks_buf, const float* gate_buf, const int32_t* d_slot_ids,
                                const int32_t* d_pos, int max_qpos, float* attn_out, int M,
                                const kernels::RelPosAttnShape& base_shape, strata::gpu::Stream cs,
                                std::string& err) {
    const int gv = global_visit_index(visit);
    if (gv < 0 || M <= 0) return true;
    if (!ensure_decode_run_bufs(M, err)) return false;

    const int committed_end = max_qpos + 1;
    const int n_active_ssd_pages =
        (ssd_open_ && committed_end > ssd_base_)
            ? std::min(num_ssd_pages_, (committed_end - ssd_base_ + kPageTokens - 1) / kPageTokens)
            : 0;

    int prefetched_buf = -1;
    int prefetched_pg = -1;
    auto kick_page = [&](int pg, int buf) {
        if (pg < 0 || pg >= n_active_ssd_pages) return;
        if (write_buf_[static_cast<size_t>(gv)].cur_gv == gv && write_buf_[static_cast<size_t>(gv)].cur_page == pg)
            return;
        submit_async_read(buf, gv, pg);
        prefetched_buf = buf;
        prefetched_pg = pg;
    };
    if (n_active_ssd_pages > 0) kick_page(0, 0);

    bool accum = false;

    // Pass 0: Tier 0 (VRAM) [0 .. dev_cap_) + learned sink
    {
        kernels::RelPosAttnShape sh = base_shape;
        sh.is_swa = 0;
        sh.kv_stride = dev_cap_;
        const int r_end = std::min(committed_end, dev_cap_);
        kernels::relpos_sink_gqa_attn_partial(
            q_buf, r_buf, rel_proj_pad, sinks_buf,
            dev_cap_ > 0 ? tier0_k_[static_cast<size_t>(gv)] : nullptr,
            dev_cap_ > 0 ? tier0_v_[static_cast<size_t>(gv)] : nullptr,
            d_slot_ids, d_pos, d_run_m_, d_run_l_, d_run_o_, M, sh, 0, r_end,
            /*include_sink=*/true, /*accumulate=*/false, cs);
        accum = true;
    }

    // Pass 1: Tier 1 (Host RAM) [dev_cap_ .. dev_cap_ + tier1_alloc_ctx_)
    const int t1_end = std::min(committed_end, dev_cap_ + tier1_alloc_ctx_);
    if (tier1_alloc_ctx_ > 0 && t1_end > dev_cap_) {
        uint16_t* hk = tier1_k_[static_cast<size_t>(gv)];
        uint16_t* hv = tier1_v_[static_cast<size_t>(gv)];
        if (tier1_kernel_readable_) {
            kernels::RelPosAttnShape sh = base_shape;
            sh.is_swa = 0;
            sh.kv_stride = tier1_alloc_ctx_;
            kernels::relpos_sink_gqa_attn_partial(
                q_buf, r_buf, rel_proj_pad, nullptr, hk, hv, d_slot_ids, d_pos, d_run_m_, d_run_l_, d_run_o_, M, sh,
                dev_cap_, t1_end, /*include_sink=*/false, /*accumulate=*/accum, cs);
        } else {
            if (!ensure_dev_stage(err)) return false;
            const size_t kv_dim = static_cast<size_t>(n_head_kv_) * static_cast<size_t>(head_dim_);
            for (int pos0 = dev_cap_; pos0 < t1_end; pos0 += kPageTokens) {
                const int len = std::min(kPageTokens, t1_end - pos0);
                const int l0 = pos0 - dev_cap_;
                const size_t copy_b = static_cast<size_t>(len) * kv_dim * sizeof(uint16_t);
                for (int sl = 0; sl < max_slots_; ++sl) {
                    const size_t h_off = (static_cast<size_t>(sl) * static_cast<size_t>(tier1_alloc_ctx_) +
                                          static_cast<size_t>(l0)) * kv_dim;
                    const size_t d_off = static_cast<size_t>(sl) * static_cast<size_t>(len) * kv_dim;
                    if (!strata::gpu::copy_async(dev_stage_k_ + d_off, hk + h_off, copy_b, cs) ||
                        !strata::gpu::copy_async(dev_stage_v_ + d_off, hv + h_off, copy_b, cs)) {
                        if (prefetched_pg >= 0) (void) wait_async_read();
                        err = std::string("ElasticKvSsd: Tier-1 read stage H2D: ") + strata::gpu::last_error();
                        return false;
                    }
                }
                kernels::RelPosAttnShape sh = base_shape;
                sh.is_swa = 0;
                sh.kv_stride = len;
                kernels::relpos_sink_gqa_attn_partial(
                    q_buf, r_buf, rel_proj_pad, nullptr, dev_stage_k_, dev_stage_v_, d_slot_ids, d_pos, d_run_m_,
                    d_run_l_, d_run_o_, M, sh, pos0, pos0 + len, /*include_sink=*/false, /*accumulate=*/accum, cs);
            }
        }
    }

    // Pass 2..P: Tier 2 (NVMe SSD) double-buffered with async background reader
    for (int pg = 0; pg < n_active_ssd_pages; ++pg) {
        const int pstart = ssd_base_ + pg * kPageTokens;
        const int pend = std::min(committed_end, pstart + kPageTokens);
        const PageBuf* src_pb = nullptr;
        bool used_read_buf = false;
        int use_buf = 0;
        if (write_buf_[static_cast<size_t>(gv)].cur_gv == gv && write_buf_[static_cast<size_t>(gv)].cur_page == pg) {
            src_pb = &write_buf_[static_cast<size_t>(gv)];
            if (prefetched_pg != pg + 1) kick_page(pg + 1, 0);
        } else {
            if (prefetched_pg == pg && prefetched_buf >= 0) {
                const bool ok = wait_async_read();
                use_buf = prefetched_buf;
                prefetched_pg = -1;
                if (!ok) {
                    err = "ElasticKvSsd: Tier-2 async SSD read failed (visit " + std::to_string(gv) + ", page " +
                          std::to_string(pg) + ")";
                    return false;
                }
            } else {
                if (prefetched_pg >= 0) (void) wait_async_read();
                prefetched_pg = -1;
                wait_buf_gpu_done(0);
                if (!raw_read_page(gv, pg, read_buf_[0].h_base)) {
                    err = "ElasticKvSsd: Tier-2 SSD read failed (visit " + std::to_string(gv) + ", page " +
                          std::to_string(pg) + ")";
                    return false;
                }
                read_buf_[0].cur_gv = gv;
                read_buf_[0].cur_page = pg;
                use_buf = 0;
            }
            src_pb = &read_buf_[use_buf];
            used_read_buf = true;
            kick_page(pg + 1, 1 - use_buf);
        }

        const auto* pk = reinterpret_cast<const uint16_t*>(src_pb->h_base);
        const auto* pv = reinterpret_cast<const uint16_t*>(src_pb->h_base + k_bytes_page_);
        kernels::RelPosAttnShape sh = base_shape;
        sh.is_swa = 0;
        sh.kv_stride = kPageTokens;
        if (src_pb->kernel_readable) {
            kernels::relpos_sink_gqa_attn_partial(
                q_buf, r_buf, rel_proj_pad, nullptr, pk, pv, d_slot_ids, d_pos, d_run_m_, d_run_l_, d_run_o_, M, sh,
                pstart, pend, /*include_sink=*/false, /*accumulate=*/true, cs);
            if (used_read_buf) mark_buf_gpu_used(use_buf, cs);
        } else {
            if (!ensure_dev_stage(err)) {
                if (prefetched_pg >= 0) (void) wait_async_read();
                return false;
            }
            if (!strata::gpu::copy_async(dev_stage_k_, pk, k_bytes_page_, cs) ||
                !strata::gpu::copy_async(dev_stage_v_, pv, k_bytes_page_, cs)) {
                if (prefetched_pg >= 0) (void) wait_async_read();
                err = std::string("ElasticKvSsd: Tier-2 read stage H2D: ") + strata::gpu::last_error();
                return false;
            }
            if (used_read_buf) mark_buf_gpu_used(use_buf, cs);
            kernels::relpos_sink_gqa_attn_partial(
                q_buf, r_buf, rel_proj_pad, nullptr, dev_stage_k_, dev_stage_v_, d_slot_ids, d_pos, d_run_m_, d_run_l_,
                d_run_o_, M, sh, pstart, pend, /*include_sink=*/false, /*accumulate=*/true, cs);
        }
    }
    if (prefetched_pg >= 0) (void) wait_async_read();

    kernels::relpos_sink_gqa_attn_finalize(d_run_l_, d_run_o_, gate_buf, attn_out, M, n_head_, head_dim_, cs);
    return true;
}

void ElasticKvSsd::reset_all() {
    if (!enabled_) return;
    std::fill(slot_max_pos_.begin(), slot_max_pos_.end(), 0);
    {
        std::lock_guard<std::mutex> lk(pw_mu_);
        std::fill(page_written_.begin(), page_written_.end(), 0u);
    }
    for (auto& wb : write_buf_) {
        wb.cur_gv = -1;
        wb.cur_page = -1;
        wb.dirty = false;
    }
}

void ElasticKvSsd::reset_slot(int slot) {
    if (!enabled_) return;
    if (slot >= 0 && slot < static_cast<int>(slot_max_pos_.size())) slot_max_pos_[static_cast<size_t>(slot)] = 0;
    if (max_slots_ == 1) reset_all();
}

void ElasticKvSsd::print_stats() const {
    if (!enabled_) return;
    const auto ms = query_proc_mem_stats();
    std::fprintf(stderr,
                 "xestrata elastic-kv: stats: ssd_read=%.2f MiB (%llu pages), ssd_written=%.2f MiB (%llu pages) | "
                 "VmRSS=%.2f GiB, VmHWM=%.2f GiB\n",
                 static_cast<double>(ssd_bytes_read_.load()) / 1048576.0,
                 static_cast<unsigned long long>(ssd_pages_read_.load()),
                 static_cast<double>(ssd_bytes_written_.load()) / 1048576.0,
                 static_cast<unsigned long long>(ssd_pages_written_.load()),
                 static_cast<double>(ms.vm_rss_bytes) / 1073741824.0,
                 static_cast<double>(ms.vm_hwm_bytes) / 1073741824.0);
}

void ElasticKvSsd::free_ssd_only() {
    if (io_thr_.joinable()) {
        {
            std::lock_guard<std::mutex> lk(io_mu_);
            io_stop_ = true;
        }
        io_cv_.notify_all();
        io_thr_.join();
    }
    for (int b = 0; b < 2; ++b) {
        wait_buf_gpu_done(b);
        if (ev_read_done_[b] != nullptr) {
            strata::gpu::event_destroy(ev_read_done_[b]);
            ev_read_done_[b] = nullptr;
        }
        read_ev_pending_[b] = false;
        free_page_buf(read_buf_[b]);
    }
    for (auto& wb : write_buf_) free_page_buf(wb);
#if defined(_WIN32)
    if (h_file_ != nullptr) {
        CloseHandle(reinterpret_cast<HANDLE>(h_file_));
        h_file_ = nullptr;
    }
#else
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    if (write_bounce_ != nullptr) {
        std::free(write_bounce_);
        write_bounce_ = nullptr;
    }
    if (read_bounce_ != nullptr) {
        std::free(read_bounce_);
        read_bounce_ = nullptr;
    }
#endif
    ssd_open_ = false;
    ssd_direct_ = false;
}

void ElasticKvSsd::free_all() {
    if (enabled_) print_stats();
    free_ssd_only();
    for (uint16_t* p : tier1_k_)
        if (p != nullptr) strata::gpu::free(p);
    for (uint16_t* p : tier1_v_)
        if (p != nullptr) strata::gpu::free(p);
    tier1_k_.clear();
    tier1_v_.clear();
    tier0_k_.clear();
    tier0_v_.clear();
    if (dev_stage_k_ != nullptr) { strata::gpu::free(dev_stage_k_); dev_stage_k_ = nullptr; }
    if (dev_stage_v_ != nullptr) { strata::gpu::free(dev_stage_v_); dev_stage_v_ = nullptr; }
    if (d_run_m_ != nullptr) { strata::gpu::free(d_run_m_); d_run_m_ = nullptr; }
    if (d_run_l_ != nullptr) { strata::gpu::free(d_run_l_); d_run_l_ = nullptr; }
    if (d_run_o_ != nullptr) { strata::gpu::free(d_run_o_); d_run_o_ = nullptr; }
    run_cap_M_ = 0;
    write_buf_.clear();
    page_written_.clear();
    slot_max_pos_.clear();
    gv_to_visit_.clear();
    visit_to_gv_.clear();
    tier1_alloc_ctx_ = 0;
    alloc_ctx_ = 0;
    enabled_ = false;
}

}  // namespace strata::core
