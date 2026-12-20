// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/core/plain_model_ernie.cpp - Unified ERNIE 5.5 Flash Preview inside PlainModel:
//   - Primary GGUF path: Maya-GGUF (`ernie55`, IQ1_S/IQ2_XXS/IQ3_S + draft head) and XQ-Uncensored (`ernie5_5`)
//   - Secondary reference path: official MXFP4/FP8 safetensors directory (`ernie5_5_moe`)
//   - Shared compute: prefill::Gemm, native_mmvq, native_expert_grouped (SiTU), CPU ExpertPool (SiTU),
//     multi-GPU helper ExpertCache, shared sampler, conversation Snapshot save/restore, and DSpark/suffix drafting
//   - Track H 5-step 3-tier NVMe offload scheduler (ERNIE_WIRING_SPEC.md):
//     Step 1 DirectFile sector-aligned shard I/O + release_mapped_pages
//     Step 2 TwoPriorityExpertScheduler (3-projection StreamExpertReq, promote_to_demand, drop_stale)
//     Step 3 RouterLookaheadV2 (build_lookahead_residual_input, LatestLookaheadMailbox, 1/4 slot cap)
//     Step 4 MoeWavePlan Order A (in src/prefill/plain_prompt_ernie.cpp)
//     Step 5 VramCopybackQueue (full-duplex D2H on VRAM eviction) + IdlePreloader
#include "plain_ernie_internal.hpp"
#include "../prefill/other_prefill.hpp"
#include "strata/core/coupled_draft.hpp"
#include "strata/core/vram_budget.hpp"
#include "strata/platform/memory.hpp"

#include "strata/core/device.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/runtime.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/dequant_bf16.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/ernie5_5.hpp"
#include "strata/kernels/expert_act.hpp"
#include "strata/kernels/fp8_block.hpp"
#include "strata/kernels/glm5.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/xmx_gemm.hpp"
#include "strata/platform/env.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <utility>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace strata::core {
namespace {

namespace k = strata::kernels;
namespace lay = strata::core::ernie5_5;
using Clock = std::chrono::steady_clock;

constexpr int kF32 = 0;
constexpr int kQ80 = 8;
constexpr int kQ6K = 14;
constexpr int kI8 = 24;
constexpr int kBF16 = 30;

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof f);
    return f;
}

std::string read_text_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return {};
    return {std::istreambuf_iterator<char>(f), {}};
}

void append_dump(const std::string& path, const void* data, size_t bytes) {
    std::ofstream f(path, std::ios::binary | std::ios::app);
    if (!f || !f.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes)))
        throw std::runtime_error("ernie5_5: cannot write " + path);
}

template <class Fn> void parallel_for(int64_t n, Fn&& fn) {
    const int64_t nt = std::max<int64_t>(1, std::min<int64_t>(n, static_cast<int64_t>(std::thread::hardware_concurrency())));
    if (nt <= 1) {
        for (int64_t i = 0; i < n; ++i) fn(i);
        return;
    }
    std::vector<std::thread> ts;
    ts.reserve(static_cast<size_t>(nt));
    for (int64_t t = 0; t < nt; ++t) {
        const int64_t b = n * t / nt;
        const int64_t e = n * (t + 1) / nt;
        ts.emplace_back([&, b, e] {
            for (int64_t i = b; i < e; ++i) fn(i);
        });
    }
    for (auto& th : ts) th.join();
}

int parse_int_or(const char* v, int dflt, int lo, int hi) {
    if (!v || !*v) return dflt;
    char* end = nullptr;
    const long x = std::strtol(v, &end, 10);
    if (end == v || *end != '\0') return dflt;
    return static_cast<int>(std::clamp<long>(x, lo, hi));
}

bool flag_on(const char* v, bool dflt = false) {
    if (!v || !*v) return dflt;
    return v[0] == '1' || v[0] == 't' || v[0] == 'T' || v[0] == 'y' || v[0] == 'Y';
}

/// Thread-local sector-aligned bounce buffer for DirectFile / O_DIRECT unaligned slice reads.
struct AlignedBounce {
    uint8_t* ptr = nullptr;
    size_t cap = 0;
    size_t align = 4096;

    ~AlignedBounce() { reset(); }

    void reset() {
        if (ptr) {
#if defined(_WIN32)
            VirtualFree(ptr, 0, MEM_RELEASE);
#else
            std::free(ptr);
#endif
            ptr = nullptr;
            cap = 0;
        }
    }

    uint8_t* ensure(size_t need, size_t req_align) {
        const size_t a = std::max<size_t>(4096u, req_align);
        const size_t rounded = ((need + a - 1u) / a) * a;
        if (ptr && cap >= rounded && align >= a) return ptr;
        reset();
#if defined(_WIN32)
        ptr = static_cast<uint8_t*>(VirtualAlloc(nullptr, rounded, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
#else
        void* p = nullptr;
        if (posix_memalign(&p, a, rounded) == 0) ptr = static_cast<uint8_t*>(p);
#endif
        if (ptr) {
            cap = rounded;
            align = a;
        }
        return ptr;
    }
};

thread_local AlignedBounce tl_bounce;

bool pread_raw_fd(intptr_t handle, uint64_t off, uint8_t* dst, size_t len, bool direct, bool drop_cache,
                  size_t min_needed = 0) {
    if (len == 0) return true;
    const size_t need = (min_needed > 0 && min_needed < len) ? min_needed : len;
#if defined(_WIN32)
    HANDLE h = reinterpret_cast<HANDLE>(handle);
    if (h == INVALID_HANDLE_VALUE) return false;
    (void) direct;
    (void) drop_cache;
    size_t done = 0;
    while (done < len) {
        OVERLAPPED ov{};
        const uint64_t cur = off + done;
        ov.Offset = static_cast<DWORD>(cur & 0xFFFFFFFFull);
        ov.OffsetHigh = static_cast<DWORD>(cur >> 32);
        const DWORD chunk = static_cast<DWORD>(std::min<size_t>(len - done, 1u << 28));
        DWORD got = 0;
        if (!ReadFile(h, dst + done, chunk, &got, &ov)) {
            const DWORD e = GetLastError();
            if (e == ERROR_HANDLE_EOF) return done >= need;
            if (e != ERROR_IO_PENDING) return false;
            if (!GetOverlappedResult(h, &ov, &got, TRUE)) {
                return GetLastError() == ERROR_HANDLE_EOF && done >= need;
            }
        }
        if (got == 0) return done >= need;
        done += got;
    }
    return true;
#else
    const int fd = static_cast<int>(handle);
    if (fd < 0) return false;
    size_t done = 0;
    while (done < len) {
        const ssize_t r = ::pread(fd, dst + done, len - done, static_cast<off_t>(off + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return done >= need;
        done += static_cast<size_t>(r);
    }
#if defined(POSIX_FADV_DONTNEED)
    if (!direct && drop_cache) {
        (void) ::posix_fadvise(fd, static_cast<off_t>(off), static_cast<off_t>(len), POSIX_FADV_DONTNEED);
    }
#else
    (void) direct;
    (void) drop_cache;
#endif
    return true;
#endif
}

bool expert_in_os_page_cache(const uint8_t* ptr) {
#if defined(__linux__)
    if (!ptr) return false;
    static const size_t pg = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
    const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr) & ~static_cast<uintptr_t>(pg - 1);
    unsigned char vec = 0;
    return ::mincore(reinterpret_cast<void*>(addr), pg, &vec) == 0 && (vec & 1u) != 0;
#else
    (void) ptr;
    return false;
#endif
}

int gguf_file_type(int t) {
    if (t == k::kNativeQ6KRows) return kQ6K;
    if (t == k::kNativeQ8Rows) return kQ80;
    return t;
}

}  // namespace

// ---- ErnieLin ------------------------------------------------------------------------------------------------

ErnieLin ErnieLin::rows(int64_t r0, int64_t m) const {
    ErnieLin out = *this;
    out.n_out = m;
    if (kind == Kind::Fp8) {
        if (r0 % 128 != 0) throw std::runtime_error("ernie5_5: unaligned FP8 row slice");
        out.fp8 = fp8 + r0 * n_in;
        out.scale = scale + (r0 / 128) * s_cols;
    } else if (kind == Kind::Bf16) {
        out.bf16 = bf16 + r0 * n_in;
    } else if (kind == Kind::F32) {
        out.f32 = f32 + r0 * n_in;
    } else if (kind == Kind::Quant) {
        const size_t rb = k::native_mmvq_weight_bytes(gguf_file_type(ggml_type), static_cast<int>(n_in), 1);
        out.quant = static_cast<const uint8_t*>(quant) + static_cast<size_t>(r0) * rb;
    }
    return out;
}

// ---- ErnieDirectShards (Track H Step 1) ----------------------------------------------------------------------

bool ErnieDirectShards::open(const std::vector<std::string>& paths, bool try_direct, bool drop_os_cache,
                             std::string& err) {
    close();
    drop_os_cache_ = drop_os_cache;
    sector_align_ = 4096u;
    any_direct_ = false;
    if (paths.empty()) return true;

    // Query hardware sector alignment once via platform::DirectFile (without spawning N*64 threads across shards).
    if (try_direct) {
        platform::DirectFile probe;
        std::string perr;
        if (probe.open(paths[0], perr)) {
            sector_align_ = platform::round_up_sector_alignment(probe.sector_alignment());
            probe.close();
        }
    }

    shards_.resize(paths.size());
    for (size_t i = 0; i < paths.size(); ++i) {
        Shard& sh = shards_[i];
        sh.path = paths[i];
#if defined(_WIN32)
        const int wlen = MultiByteToWideChar(CP_UTF8, 0, sh.path.c_str(), -1, nullptr, 0);
        std::vector<wchar_t> wpath(static_cast<size_t>(wlen > 0 ? wlen : 1), L'\0');
        if (wlen > 0) MultiByteToWideChar(CP_UTF8, 0, sh.path.c_str(), -1, wpath.data(), wlen);
        HANDLE h = INVALID_HANDLE_VALUE;
        if (try_direct) {
            h = CreateFileW(wpath.data(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING,
                            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS |
                                FILE_FLAG_NO_BUFFERING,
                            nullptr);
            if (h != INVALID_HANDLE_VALUE) {
                sh.direct = true;
                FILE_STORAGE_INFO fsi{};
                if (GetFileInformationByHandleEx(h, FileStorageInfo, &fsi, sizeof fsi)) {
                    const uint32_t phys = fsi.PhysicalBytesPerSectorForPerformance
                                              ? fsi.PhysicalBytesPerSectorForPerformance
                                              : fsi.LogicalBytesPerSector;
                    sector_align_ = std::max<size_t>(sector_align_, platform::round_up_sector_alignment(phys));
                }
            }
        }
        if (h == INVALID_HANDLE_VALUE) {
            sh.direct = false;
            h = CreateFileW(wpath.data(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING,
                            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS, nullptr);
            if (h == INVALID_HANDLE_VALUE) {
                err = "ernie5_5: cannot open shard " + sh.path;
                close();
                return false;
            }
        }
        LARGE_INTEGER sz{};
        if (GetFileSizeEx(h, &sz)) sh.file_size = static_cast<uint64_t>(sz.QuadPart);
        sh.handle = reinterpret_cast<intptr_t>(h);
#else
        int fd = -1;
#if defined(O_DIRECT)
        if (try_direct) {
            fd = ::open(sh.path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
            if (fd >= 0) {
                sh.direct = true;
#if defined(__linux__) && defined(STATX_DIOALIGN)
                struct statx sx{};
                if (::statx(fd, "", AT_EMPTY_PATH, STATX_DIOALIGN, &sx) == 0 && (sx.stx_mask & STATX_DIOALIGN) != 0) {
                    const uint32_t a = platform::round_up_sector_alignment(sx.stx_dio_mem_align, sx.stx_dio_offset_align);
                    if (a > sector_align_) sector_align_ = a;
                }
#endif
                // Probe O_DIRECT on the first shard to catch overlayfs/tmpfs EINVAL cleanly.
                if (i == 0) {
                    uint8_t* p = tl_bounce.ensure(sector_align_, sector_align_);
                    if (p && ::pread(fd, p, sector_align_, 0) < 0 && errno == EINVAL) {
                        ::close(fd);
                        fd = -1;
                        sh.direct = false;
                        try_direct = false;
                    }
                }
            }
        }
#endif
        if (fd < 0) {
            sh.direct = false;
            fd = ::open(sh.path.c_str(), O_RDONLY | O_CLOEXEC);
            if (fd < 0) {
                err = "ernie5_5: cannot open shard " + sh.path;
                close();
                return false;
            }
        }
        struct stat st{};
        if (::fstat(fd, &st) == 0) sh.file_size = static_cast<uint64_t>(st.st_size);
        sh.handle = static_cast<intptr_t>(fd);
#endif
        if (sh.direct) any_direct_ = true;
    }
    return true;
}

void ErnieDirectShards::close() {
    for (auto& sh : shards_) {
#if defined(_WIN32)
        if (sh.handle != -1) CloseHandle(reinterpret_cast<HANDLE>(sh.handle));
#else
        if (sh.handle >= 0) ::close(static_cast<int>(sh.handle));
#endif
        sh.handle = -1;
    }
    shards_.clear();
    any_direct_ = false;
}

bool ErnieDirectShards::read_at(int file_idx, uint64_t file_off, uint8_t* dst, size_t bytes) const {
    if (bytes == 0) return true;
    if (file_idx < 0 || static_cast<size_t>(file_idx) >= shards_.size() || !dst) return false;
    const Shard& sh = shards_[static_cast<size_t>(file_idx)];
    if (!sh.direct) {
        return pread_raw_fd(sh.handle, file_off, dst, bytes, false, drop_os_cache_);
    }
    const size_t align = sector_align_;
    const uintptr_t dst_addr = reinterpret_cast<uintptr_t>(dst);
    if ((file_off & (align - 1u)) == 0 && (bytes & (align - 1u)) == 0 && (dst_addr & (align - 1u)) == 0) {
        return pread_raw_fd(sh.handle, file_off, dst, bytes, true, false);
    }
    const uint64_t aligned_off = file_off & ~static_cast<uint64_t>(align - 1u);
    const size_t head_pad = static_cast<size_t>(file_off - aligned_off);
    size_t read_len = ((head_pad + bytes + align - 1u) / align) * align;
    if (sh.file_size > aligned_off && aligned_off + read_len > sh.file_size) {
        // Tail of shard: O_DIRECT reads up to sector boundary or EOF; cap to file_size rounded up for O_DIRECT.
        const uint64_t rem = sh.file_size - aligned_off;
        if (rem < head_pad + bytes) return false;
    }
    uint8_t* tmp = tl_bounce.ensure(read_len, align);
    if (!tmp) return false;
    if (!pread_raw_fd(sh.handle, aligned_off, tmp, read_len, true, false, head_pad + bytes)) return false;
    std::memcpy(dst, tmp + head_pad, bytes);
    return true;
}

bool ErnieDirectShards::read_slices_coalesced(int file_idx, const uint64_t* offs, uint8_t* const* dsts,
                                              const size_t* lens, int count) const {
    if (count <= 0) return true;
    if (file_idx < 0 || static_cast<size_t>(file_idx) >= shards_.size()) return false;
    const Shard& sh = shards_[static_cast<size_t>(file_idx)];
    uint64_t lo = offs[0];
    uint64_t hi = offs[0] + lens[0];
    size_t sum = 0;
    for (int i = 0; i < count; ++i) {
        lo = std::min(lo, offs[i]);
        hi = std::max(hi, offs[i] + lens[i]);
        sum += lens[i];
    }
    // Coalesce into a single I/O when slices sit within 256 KiB of total payload (eliminates up to 6x IOPS).
    const uint64_t span = hi - lo;
    if (count > 1 && span <= sum + (256u << 10)) {
        const size_t align = sector_align_;
        const uint64_t aligned_off = lo & ~static_cast<uint64_t>(align - 1u);
        const size_t head_pad = static_cast<size_t>(lo - aligned_off);
        const size_t need = head_pad + static_cast<size_t>(span);
        const size_t read_len = ((need + align - 1u) / align) * align;
        uint8_t* tmp = tl_bounce.ensure(read_len, align);
        if (tmp && pread_raw_fd(sh.handle, aligned_off, tmp, read_len, sh.direct, drop_os_cache_, need)) {
            for (int i = 0; i < count; ++i) {
                std::memcpy(dsts[i], tmp + static_cast<size_t>(offs[i] - aligned_off), lens[i]);
            }
            return true;
        }
    }
    for (int i = 0; i < count; ++i) {
        if (!read_at(file_idx, offs[i], dsts[i], lens[i])) return false;
    }
    return true;
}

// ---- ErnieDramCache ------------------------------------------------------------------------------------------

void ErnieDramCache::close() {
    for (void* p : raw_chunks) {
        if (!p) continue;
        if (pinned) gpu::free(p);
        else {
#if defined(_WIN32)
            VirtualFree(p, 0, MEM_RELEASE);
#else
            std::free(p);
#endif
        }
    }
    raw_chunks.clear();
    slot_ptrs.clear();
    key_to_slot.clear();
    slot_to_key.clear();
    layer_used.clear();
    ref_bit.clear();
    pin_cnt.clear();
    is_prefetch_slot.clear();
    n_slots = 0;
    n_moe = 0;
    per_layer_cap = 0;
    prefetch_cap = 0;
    prefetch_active = 0;
    used = 0;
}

void ErnieDramCache::init(int64_t want_slots, int64_t moe_layers, int64_t n_keys, size_t stride, size_t align,
                          bool try_pin) {
    close();
    const size_t a = std::max<size_t>(4096u, align);
    slot_stride = ((stride + a - 1u) / a) * a;
    n_moe = moe_layers;
    key_to_slot.assign(static_cast<size_t>(std::max<int64_t>(1, n_keys)), -1);
    layer_used.assign(static_cast<size_t>(std::max<int64_t>(1, moe_layers)), 0);
    if (want_slots <= 0 || slot_stride == 0) return;
    pinned = try_pin;
    constexpr int64_t kChunkSlots = 32;
    slot_ptrs.reserve(static_cast<size_t>(want_slots));
    int64_t rem = want_slots;
    while (rem > 0) {
        const int64_t take = std::min(rem, kChunkSlots);
        const size_t bytes = static_cast<size_t>(take) * slot_stride;
        void* raw = nullptr;
        uint8_t* aligned_base = nullptr;
        if (pinned) {
            raw = gpu::alloc_host(bytes + a);
            if (raw) {
                const uintptr_t addr = reinterpret_cast<uintptr_t>(raw);
                aligned_base = reinterpret_cast<uint8_t*>((addr + a - 1u) & ~static_cast<uintptr_t>(a - 1u));
            } else if (slot_ptrs.empty()) {
                // Driver refused host USM pinning on the first chunk; fall back to unpinned sector-aligned DRAM.
                pinned = false;
                continue;
            }
        } else {
#if defined(_WIN32)
            raw = VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
            aligned_base = static_cast<uint8_t*>(raw);
#else
            if (posix_memalign(&raw, a, bytes) == 0) aligned_base = static_cast<uint8_t*>(raw);
#endif
        }
        if (!raw || !aligned_base) break;
        raw_chunks.push_back(raw);
        for (int64_t i = 0; i < take; ++i) slot_ptrs.push_back(aligned_base + static_cast<size_t>(i) * slot_stride);
        rem -= take;
    }
    n_slots = static_cast<int64_t>(slot_ptrs.size());
    per_layer_cap = n_moe > 0 ? (n_slots + n_moe - 1) / n_moe : n_slots;
    // Step 3 rule: limit speculative prefetch slots to <= 1/4 of DramCache to prevent demand starvation.
    prefetch_cap = std::max<int64_t>(1, n_slots / 4);
    slot_to_key.assign(static_cast<size_t>(n_slots), -1);
    ref_bit.assign(static_cast<size_t>(n_slots), 0);
    pin_cnt.assign(static_cast<size_t>(n_slots), 0);
    is_prefetch_slot.assign(static_cast<size_t>(n_slots), 0);
    clock_hand = 0;
    used = 0;
}

uint8_t* ErnieDramCache::lookup_ptr(int32_t key) {
    if (n_slots <= 0 || key < 0 || static_cast<size_t>(key) >= key_to_slot.size()) return nullptr;
    std::lock_guard<std::mutex> lk(mu);
    const int32_t s = key_to_slot[static_cast<size_t>(key)];
    if (s < 0) return nullptr;
    ref_bit[static_cast<size_t>(s)] = 1;
    return slot_ptrs[static_cast<size_t>(s)];
}

bool ErnieDramCache::lookup_copy(int32_t key, uint8_t* dst, size_t bytes) {
    if (n_slots <= 0 || key < 0 || static_cast<size_t>(key) >= key_to_slot.size()) return false;
    int32_t s = -1;
    uint8_t* src = nullptr;
    {
        std::lock_guard<std::mutex> lk(mu);
        s = key_to_slot[static_cast<size_t>(key)];
        if (s < 0) return false;
        ref_bit[static_cast<size_t>(s)] = 1;
        ++pin_cnt[static_cast<size_t>(s)];
        src = slot_ptrs[static_cast<size_t>(s)];
    }
    std::memcpy(dst, src, bytes);
    {
        std::lock_guard<std::mutex> lk(mu);
        --pin_cnt[static_cast<size_t>(s)];
    }
    return true;
}

uint8_t* ErnieDramCache::reserve_slot(int32_t key, int64_t ml, bool allow_evict, bool for_prefetch, int32_t& out_slot) {
    out_slot = -1;
    if (n_slots <= 0 || key < 0 || static_cast<size_t>(key) >= key_to_slot.size()) return nullptr;
    std::lock_guard<std::mutex> lk(mu);
    if (key_to_slot[static_cast<size_t>(key)] >= 0) {
        ref_bit[static_cast<size_t>(key_to_slot[static_cast<size_t>(key)])] = 1;
        return nullptr;
    }
    if (for_prefetch && prefetch_active >= prefetch_cap) return nullptr;
    int32_t slot = -1;
    if (used < n_slots) {
        if (!allow_evict && ml >= 0 && ml < n_moe && layer_used[static_cast<size_t>(ml)] >= per_layer_cap)
            return nullptr;
        slot = static_cast<int32_t>(used++);
        if (ml >= 0 && ml < n_moe) ++layer_used[static_cast<size_t>(ml)];
    } else {
        if (!allow_evict) return nullptr;
        for (int64_t tries = 0; tries < 2 * n_slots; ++tries) {
            const int64_t c = clock_hand;
            clock_hand = (clock_hand + 1) % n_slots;
            if (pin_cnt[static_cast<size_t>(c)] > 0) continue;
            if (ref_bit[static_cast<size_t>(c)]) {
                ref_bit[static_cast<size_t>(c)] = 0;
                continue;
            }
            slot = static_cast<int32_t>(c);
            break;
        }
        if (slot < 0) return nullptr;
        const int32_t old = slot_to_key[static_cast<size_t>(slot)];
        if (old >= 0) key_to_slot[static_cast<size_t>(old)] = -1;
        slot_to_key[static_cast<size_t>(slot)] = -1;
    }
    ++pin_cnt[static_cast<size_t>(slot)];
    if (for_prefetch) {
        is_prefetch_slot[static_cast<size_t>(slot)] = 1;
        ++prefetch_active;
    }
    out_slot = slot;
    return slot_ptrs[static_cast<size_t>(slot)];
}

void ErnieDramCache::commit_slot(int32_t slot, int32_t key, bool ok, bool was_prefetch) {
    if (slot < 0 || slot >= n_slots) return;
    std::lock_guard<std::mutex> lk(mu);
    if (was_prefetch && is_prefetch_slot[static_cast<size_t>(slot)]) {
        is_prefetch_slot[static_cast<size_t>(slot)] = 0;
        if (prefetch_active > 0) --prefetch_active;
    }
    if (ok && key >= 0 && static_cast<size_t>(key) < key_to_slot.size() && key_to_slot[static_cast<size_t>(key)] < 0) {
        slot_to_key[static_cast<size_t>(slot)] = key;
        key_to_slot[static_cast<size_t>(key)] = slot;
        ref_bit[static_cast<size_t>(slot)] = 1;
    } else {
        slot_to_key[static_cast<size_t>(slot)] = -1;
        ref_bit[static_cast<size_t>(slot)] = 0;
    }
    if (pin_cnt[static_cast<size_t>(slot)] > 0) --pin_cnt[static_cast<size_t>(slot)];
}

void ErnieDramCache::release_prefetch_mark(int32_t slot) {
    if (slot < 0 || slot >= n_slots) return;
    std::lock_guard<std::mutex> lk(mu);
    if (is_prefetch_slot[static_cast<size_t>(slot)]) {
        is_prefetch_slot[static_cast<size_t>(slot)] = 0;
        if (prefetch_active > 0) --prefetch_active;
    }
}

// ---- ErnieVramTier -------------------------------------------------------------------------------------------

bool ErnieVramTier::init(int64_t total_slots, int64_t moe_layers, int64_t experts,
                         const std::vector<size_t>& layer_blob_bytes, uint64_t max_piece, std::string& err) {
    n_moe = moe_layers;
    n_exp = experts;
    n_slots = 0;
    exp_to_slot.assign(static_cast<size_t>(std::max<int64_t>(1, moe_layers * experts)), -1);
    lo.assign(static_cast<size_t>(std::max<int64_t>(1, moe_layers)), 0);
    hi.assign(static_cast<size_t>(std::max<int64_t>(1, moe_layers)), 0);
    layer_used.assign(static_cast<size_t>(std::max<int64_t>(1, moe_layers)), 0);
    if (total_slots <= 0 || moe_layers <= 0) return true;
    arena.set_max_piece(max_piece);
    int64_t try_slots = std::min<int64_t>(total_slots, moe_layers * experts);
    while (try_slots > 0) {
        std::vector<int64_t> sizes(static_cast<size_t>(try_slots), 0);
        const int64_t base = try_slots / moe_layers;
        const int64_t rem = try_slots % moe_layers;
        int64_t cur = 0;
        for (int64_t l = 0; l < moe_layers; ++l) {
            const int64_t cnt = base + (l < rem ? 1 : 0);
            const int64_t sz = static_cast<int64_t>(layer_blob_bytes[static_cast<size_t>(l)]);
            for (int64_t k = 0; k < cnt; ++k) sizes[static_cast<size_t>(cur++)] = sz;
        }
        if (arena.open_sized(sizes, moe_layers, experts, err)) break;
        try_slots = try_slots >= 8 ? (try_slots * 7) / 8 : 0;
    }
    if (try_slots <= 0) return true;
    n_slots = arena.slots();
    slot_to_exp.assign(static_cast<size_t>(n_slots), -1);
    slot_tick.assign(static_cast<size_t>(n_slots), 0);
    const int64_t base = n_slots / moe_layers;
    const int64_t rem = n_slots % moe_layers;
    int64_t cur = 0;
    for (int64_t l = 0; l < moe_layers; ++l) {
        lo[static_cast<size_t>(l)] = cur;
        cur += base + (l < rem ? 1 : 0);
        hi[static_cast<size_t>(l)] = cur;
    }
    return true;
}

int32_t ErnieVramTier::lookup(int64_t ml, int64_t e) {
    if (n_slots <= 0) return -1;
    const int32_t s = exp_to_slot[static_cast<size_t>(ml * n_exp + e)];
    if (s >= 0) slot_tick[static_cast<size_t>(s)] = ++tick;
    return s;
}

int64_t ErnieVramTier::free_in_layer(int64_t ml) const {
    if (n_slots <= 0) return 0;
    return (hi[static_cast<size_t>(ml)] - lo[static_cast<size_t>(ml)]) - layer_used[static_cast<size_t>(ml)];
}

int32_t ErnieVramTier::claim_empty(int64_t ml, int64_t e) {
    if (free_in_layer(ml) <= 0) return -1;
    const int64_t a = lo[static_cast<size_t>(ml)];
    const int64_t b = hi[static_cast<size_t>(ml)];
    for (int64_t s = a; s < b; ++s) {
        if (slot_to_exp[static_cast<size_t>(s)] < 0) {
            slot_to_exp[static_cast<size_t>(s)] = static_cast<int32_t>(e);
            exp_to_slot[static_cast<size_t>(ml * n_exp + e)] = static_cast<int32_t>(s);
            slot_tick[static_cast<size_t>(s)] = ++tick;
            ++layer_used[static_cast<size_t>(ml)];
            return static_cast<int32_t>(s);
        }
    }
    return -1;
}

int32_t ErnieVramTier::admit_lru(int64_t ml, int64_t e, const int32_t* pinned_exps, int n_pinned, int32_t& evicted_e) {
    evicted_e = -1;
    if (n_slots <= 0) return -1;
    const int32_t empty = claim_empty(ml, e);
    if (empty >= 0) return empty;
    const int64_t a = lo[static_cast<size_t>(ml)];
    const int64_t b = hi[static_cast<size_t>(ml)];
    int64_t victim = -1;
    uint64_t best = (std::numeric_limits<uint64_t>::max)();
    for (int64_t s = a; s < b; ++s) {
        const int32_t cur = slot_to_exp[static_cast<size_t>(s)];
        bool pin = false;
        for (int i = 0; i < n_pinned; ++i) {
            if (pinned_exps[i] == cur) {
                pin = true;
                break;
            }
        }
        if (pin) continue;
        if (slot_tick[static_cast<size_t>(s)] < best) {
            best = slot_tick[static_cast<size_t>(s)];
            victim = s;
        }
    }
    if (victim < 0) return -1;
    evicted_e = slot_to_exp[static_cast<size_t>(victim)];
    if (evicted_e >= 0) exp_to_slot[static_cast<size_t>(ml * n_exp + evicted_e)] = -1;
    slot_to_exp[static_cast<size_t>(victim)] = static_cast<int32_t>(e);
    exp_to_slot[static_cast<size_t>(ml * n_exp + e)] = static_cast<int32_t>(victim);
    slot_tick[static_cast<size_t>(victim)] = ++tick;
    return static_cast<int32_t>(victim);
}

// ---- ErnieHelperGpu & ErnieDsparkDrafter ---------------------------------------------------------------------

void ErnieHelperGpu::close() {
    if (device < 0) return;
    const OnDevice on(device);
    cache.close();
    for (void* p : allocs) gpu::free(p);
    allocs.clear();
    if (stream) {
        gpu::stream_destroy(stream);
        stream = nullptr;
    }
    device = -1;
}

void ErnieDsparkDrafter::close() {
    for (void* p : allocs) gpu::free(p);
    allocs.clear();
    layers.clear();
    direct_shards.close();
    gguf.reset();
    loaded = false;
    ctx_pos = 0;
}

// ---- PlainModel::ErnieState lifecycle & helpers --------------------------------------------------------------

void PlainModel::ErnieState::clear_decode_graphs() {
    for (auto& kv : decode_graphs) {
        for (gpu::Graph* g : kv.second.main_segs) {
            if (g != nullptr) gpu::graph_destroy(g);
        }
    }
    decode_graphs.clear();
}

PlainModel::ErnieState::~ErnieState() {
    stop_schedulers();
    if (cs) gpu::stream_sync(cs);
    if (copy_s) gpu::stream_sync(copy_s);
    if (copyback_s) gpu::stream_sync(copyback_s);
    clear_decode_graphs();
    drafter.close();
    for (auto& h : helpers)
        if (h) h->close();
    helpers.clear();
    cpu_pool.reset();
    dram_tier.close();
    vram_tier.arena.close();
    direct_shards.close();
    for (int i = 0; i < GRP_STAGE_SLOTS; ++i)
        if (ev_grp_stage[i]) gpu::event_destroy(ev_grp_stage[i]);
    if (ev_la) gpu::event_destroy(ev_la);
    if (ev_lat_cpu) gpu::event_destroy(ev_lat_cpu);
    if (ev_route) gpu::event_destroy(ev_route);
    if (ev_prefill_evict) gpu::event_destroy(ev_prefill_evict);
    if (ev_decode_miss) gpu::event_destroy(ev_decode_miss);
    if (ev_copyback) gpu::event_destroy(ev_copyback);
    for (int i = 0; i < RING; ++i)
        if (ev_copy[i]) gpu::event_destroy(ev_copy[i]);
    for (int i = 0; i < D_RING_MAX; ++i)
        if (ev_comp[i]) gpu::event_destroy(ev_comp[i]);
    for (int i = 0; i < 2; ++i) {
        if (ev_miss_copy[i]) gpu::event_destroy(ev_miss_copy[i]);
        if (ev_miss_comp[i]) gpu::event_destroy(ev_miss_comp[i]);
    }
    for (void* p : allocs) gpu::free(p);
    if (copyback_s) gpu::stream_destroy(copyback_s);
    if (copy_s) gpu::stream_destroy(copy_s);
    if (cs) gpu::stream_destroy(cs);
}

size_t PlainModel::ErnieState::hca_row_bytes() const noexcept {
    if (kv_mode == ErnieKvMode::fp8) return 584;
    if (kv_mode == ErnieKvMode::bf16) return static_cast<size_t>(d.head_dim) * 2;
    return static_cast<size_t>(d.head_dim) * 4;
}

void PlainModel::ErnieState::upload(void* dst, const void* src, size_t bytes) {
    for (size_t at = 0; at < bytes; at += stage_bytes) {
        const size_t n = std::min(stage_bytes, bytes - at);
        std::memcpy(stage, static_cast<const uint8_t*>(src) + at, n);
        if (!gpu::copy_async(static_cast<uint8_t*>(dst) + at, stage, n, cs, "ernie5_5 upload") ||
            !gpu::stream_sync(cs))
            throw std::runtime_error(std::string("ernie5_5 upload: ") + gpu::last_error());
    }
}

void PlainModel::ErnieState::download(void* dst, const void* src, size_t bytes) {
    for (size_t at = 0; at < bytes; at += stage_bytes) {
        const size_t n = std::min(stage_bytes, bytes - at);
        if (!gpu::copy_async(stage, static_cast<const uint8_t*>(src) + at, n, cs, "ernie5_5 download") ||
            !gpu::stream_sync(cs))
            throw std::runtime_error(std::string("ernie5_5 download: ") + gpu::last_error());
        std::memcpy(static_cast<uint8_t*>(dst) + at, stage, n);
    }
}

PlainModel::ErnieState::GrpStageSlot& PlainModel::ErnieState::acquire_grp_stage(int& out_slot) {
    const int s = grp_stage_cursor;
    grp_stage_cursor = (grp_stage_cursor + 1) % GRP_STAGE_SLOTS;
    if (grp_stage_busy[s]) {
        if (!gpu::event_sync(ev_grp_stage[s]))
            throw std::runtime_error(std::string("ernie5_5 grp stage sync: ") + gpu::last_error());
        grp_stage_busy[s] = false;
    }
    out_slot = s;
    return h_grp_stage[s];
}

void PlainModel::ErnieState::release_grp_stage(int slot) {
    if (!gpu::event_record(ev_grp_stage[slot], cs))
        throw std::runtime_error(std::string("ernie5_5 grp stage record: ") + gpu::last_error());
    grp_stage_busy[slot] = true;
}

void PlainModel::ErnieState::rms(const float* in, const float* w, float* out, int64_t n, int64_t T) {
    k::rms_norm_rows(in, w, 1, out, nullptr, static_cast<int>(n), static_cast<int>(T), eps, cs);
}

void PlainModel::ErnieState::mv(const ErnieLin& W, const float* X, int64_t ldx, float* Y, int64_t ldy, int64_t T) {
    if (T <= 0 || W.n_out <= 0 || W.n_in <= 0 || !W.valid()) return;
    const int64_t K = W.n_in;
    const int64_t N = W.n_out;
    if (W.kind == ErnieLin::Kind::F32) {
        if (T == 1 && ldx == K && ldy == N && (K % 16 == 0)) k::ernie5_5_f32_gemv_t1(X, W.f32, Y, N, K, cs);
        else if (T == 1 && ldx == K && ldy == N) k::f32_gemv_fp32_mmvf(X, W.f32, Y, K, N, cs);
        else if (T <= 8) k::f32_gemv_fp32_mmvf_multi(X, ldx, W.f32, Y, ldy, K, N, static_cast<int>(T), cs);
        else k::f32_gemm_rows(X, ldx, W.f32, Y, ldy, K, N, T, cs);
        return;
    }
    const bool fp32_ref = T > 1 && prefill::prefill_fp32_ref_enabled();
    if (fp32_ref && !W.is_fp8()) {
        prefill::other_project_f32(W.kind == ErnieLin::Kind::Quant ? W.ggml_type : kBF16,
                                    W.kind == ErnieLin::Kind::Quant ? W.quant : W.bf16, X, ldx, Y, ldy, T, N, K,
                                    reinterpret_cast<float*>(w16.base), w16_elems / 2, cs);
        return;
    }
    if (W.kind == ErnieLin::Kind::Quant) {
        if (T <= 8) {
            const float* xin = X;
            if (ldx != K) {
                gpu::copy2d_async(x_pack, static_cast<size_t>(K) * 4, X, static_cast<size_t>(ldx) * 4,
                                  static_cast<size_t>(K) * 4, static_cast<size_t>(T), cs);
                xin = x_pack;
            }
            k::quantize_q8_1(xin, d_q8_1, K, T, k::Q81Rule::Decode, cs);
            if (ldy == N) {
                k::native_mmvq(W.ggml_type, W.quant, d_q8_1, Y, static_cast<int>(K), static_cast<int>(N),
                               static_cast<int>(T), cs);
            } else {
                // Stage through x_pack (offset past xin if needed) then scatter rows into strided Y.
                float* y_tmp = (xin == x_pack) ? (x_pack + T * K) : x_pack;
                k::native_mmvq(W.ggml_type, W.quant, d_q8_1, y_tmp, static_cast<int>(K), static_cast<int>(N),
                               static_cast<int>(T), cs);
                gpu::copy2d_async(Y, static_cast<size_t>(ldy) * 4, y_tmp, static_cast<size_t>(N) * 4,
                                  static_cast<size_t>(N) * 4, static_cast<size_t>(T), cs);
            }
            return;
        }
        const int64_t t_step = std::max<int64_t>(1, std::min<int64_t>(T, std::min(x16_elems, x_pack_elems) / K));
        const int64_t tile_n = std::max<int64_t>(1, w16_elems / K);
        for (int64_t t0 = 0; t0 < T; t0 += t_step) {
            const int64_t nt = std::min(t_step, T - t0);
            const float* xs_src = X + t0 * ldx;
            if (ldx != K) {
                gpu::copy2d_async(x_pack, static_cast<size_t>(K) * 4, xs_src, static_cast<size_t>(ldx) * 4,
                                  static_cast<size_t>(K) * 4, static_cast<size_t>(nt), cs);
                xs_src = x_pack;
            }
            const auto x_f16 = x16.bind(prefill::ActDtype::FP16, nt, K);
            k::f32_to_f16_bulk(xs_src, x_f16.as_f16(), nt * K, cs);
            float* y_dst = Y + t0 * ldy;
            if (prefill::other_prefill_matrix(cs)) {
                const prefill::ActSlot tail{x_f16.as_f16() + nt * K, x16.cap_bytes - x_f16.used_bytes()};
                if (ldy == N && prefill::other_project_16(gemm, x_f16, W.ggml_type, W.quant, tail, y_dst, N)) continue;
                gemm.native_llm(x_f16.as_f16(), W.ggml_type, W.quant, y_dst, nt, N, K, false, ldy);
                continue;
            }
            for (int64_t n0 = 0; n0 < N; n0 += tile_n) {
                const int64_t tn = std::min(tile_n, N - n0);
                const auto w_f16 = w16.bind(prefill::ActDtype::FP16, tn, K);
                k::dequant_f16(W.ggml_type, W.quant, n0, tn, K, w_f16.as_f16(), cs);
                gemm.f16(x_f16.as_f16(), w_f16.as_f16(), y_dst + n0, nt, tn, K, ldy);
            }
        }
        return;
    }

    // BF16 or native FP8 E4M3 (+ 128x128 scales)
    if (fp32_ref) {
        for (int64_t i = 0; i < T; i += 8)
            k::ernie5_5_fp8_gemv(X + i * ldx, ldx, W.fp8, W.scale, Y + i * ldy, ldy, N, K,
                                  std::min<int64_t>(8, T - i), cs);
        return;
    }
    const bool qa = act_fp8 && W.is_fp8() && (K % 128 == 0);
    if (T <= 8) {
        const float* xin = X;
        int64_t ldx_in = ldx;
        if (qa) {
            if (ldx != K) {
                gpu::copy2d_async(x_pack, static_cast<size_t>(K) * 4, X, static_cast<size_t>(ldx) * 4,
                                  static_cast<size_t>(K) * 4, static_cast<size_t>(T), cs);
                k::ernie5_5_fp8_act_quant_f32(x_pack, x_pack, T, K, cs);
            } else {
                k::ernie5_5_fp8_act_quant_f32(X, x_pack, T, K, cs);
            }
            xin = x_pack;
            ldx_in = K;
        }
        if (W.is_fp8()) k::ernie5_5_fp8_gemv(xin, ldx_in, W.fp8, W.scale, Y, ldy, N, K, T, cs);
        else k::bf16_gemv_fp32_mmvf_multi(xin, ldx_in, W.bf16, Y, ldy, K, N, static_cast<int>(T), cs);
        return;
    }
    const int64_t t_step = std::max<int64_t>(1, std::min<int64_t>(T, std::min(x16_elems, x_pack_elems) / K));
    for (int64_t t0 = 0; t0 < T; t0 += t_step) {
        const int64_t nt = std::min(t_step, T - t0);
        const float* xs_src = X + t0 * ldx;
        if (ldx != K) {
            gpu::copy2d_async(x_pack, static_cast<size_t>(K) * 4, xs_src, static_cast<size_t>(ldx) * 4,
                              static_cast<size_t>(K) * 4, static_cast<size_t>(nt), cs);
            xs_src = x_pack;
        }
        const auto x_bf16 = x16.bind(prefill::ActDtype::BF16, nt, K);
        if (qa) k::ernie5_5_fp8_act_quant_bf16(xs_src, x_bf16.as_bf16(), nt, K, cs);
        else k::ernie5_5_f32_to_bf16(xs_src, x_bf16.as_bf16(), nt * K, cs);
        float* y_dst = Y + t0 * ldy;
        if (!W.is_fp8()) {
            gemm.bf16(x_bf16.as_bf16(), W.bf16, y_dst, nt, N, K, ldy);
        } else {
            int64_t tile_n = (w16_elems / K) & ~127ll;
            if (tile_n < 128) tile_n = std::max<int64_t>(1, w16_elems / K);
            for (int64_t n0 = 0; n0 < N; n0 += tile_n) {
                const int64_t tn = std::min(tile_n, N - n0);
                const auto w_bf16 = w16.bind(prefill::ActDtype::BF16, tn, K);
                k::ernie5_5_fp8_dequant_bf16(W.fp8, W.scale, w_bf16.as_bf16(), n0, tn, K, W.s_cols, cs);
                gemm.bf16(x_bf16.as_bf16(), w_bf16.as_bf16(), y_dst + n0, nt, tn, K, ldy);
            }
        }
    }
}

void PlainModel::ErnieState::sync_for_prof() {
    if (profile && !gpu::stream_sync(cs))
        throw std::runtime_error(std::string("ernie5_5 profile sync: ") + gpu::last_error());
}

void PlainModel::ErnieState::embed_lookup(const int32_t* tokens, int T, float* dst_host) const {
    const int64_t N = d.hidden;
    auto* pool = cpu_pool ? cpu_pool.get() : embed_pool.get();
    const bool parallel = prefill::other_prefill_opt() && pool && T >= 32;
    for (int t = 0; t < T; ++t) {
        const int32_t id = tokens[t];
        if (id < 0 || id >= d.vocab)
            throw std::runtime_error("ernie5_5: token id " + std::to_string(id) + " out of range");
        if (parallel) platform::advise_willneed(embed_host + static_cast<size_t>(id) * embed_row_bytes, embed_row_bytes);
    }
    std::atomic<bool> ok{true};
    auto fill = [&](int t) {
        const int32_t id = tokens[t];
        const uint8_t* row = embed_host + static_cast<size_t>(id) * embed_row_bytes;
        float* out = dst_host + static_cast<size_t>(t) * static_cast<size_t>(N);
        if (embed_type == kBF16) {
            const auto* b = reinterpret_cast<const uint16_t*>(row);
            for (int64_t j = 0; j < N; ++j) out[j] = bf16_to_f32(b[j]);
        } else if (embed_type == kF32) {
            std::memcpy(out, row, static_cast<size_t>(N) * 4);
        } else {
            if (!k::cpu::native_row_to_float(embed_type, row, out, N))
                ok.store(false, std::memory_order_relaxed);
        }
    };
    if (parallel) pool->run_items(T, 16, 32, fill);
    else for (int t = 0; t < T; ++t) fill(t);
    if (!ok.load(std::memory_order_relaxed))
        throw std::runtime_error("ernie5_5: unsupported embedding type " + std::to_string(embed_type));
}

// ---- Track H Steps 1, 2, 3, 5: DirectFile + TwoPriorityExpertScheduler + RouterLookaheadV2 + Copyback + Idle ---

bool PlainModel::ErnieState::read_expert_blob(int64_t ml, int32_t e, uint8_t* dst) const {
    const ErnieLayer& L = layers[static_cast<size_t>(ml + 1)];
    const auto& X = L.experts[static_cast<size_t>(e)];
    if (!L.experts_mxfp4) {
        const size_t dst_offs[3] = {0, L.cpu_fmt.up_off, L.cpu_fmt.down_off};
        // Fast path when all 3 projections sit in the same shard: coalesced sector-aligned direct read.
        if (X.file_idx[0] == X.file_idx[1] && X.file_idx[1] == X.file_idx[2]) {
            uint8_t* dsts[3] = {dst + dst_offs[0], dst + dst_offs[1], dst + dst_offs[2]};
            return direct_shards.read_slices_coalesced(X.file_idx[0], X.file_off, dsts, X.proj_bytes, 3);
        }
        for (int p = 0; p < 3; ++p) {
            if (!direct_shards.read_at(X.file_idx[p], X.file_off[p], dst + dst_offs[p], X.proj_bytes[p]))
                return false;
        }
        return true;
    }
    // MXFP4: 3 codes [3 * mx_cb] followed by 3 scales [3 * mx_sb].
    const bool same_shard = (X.mx_c_file[0] == X.mx_c_file[1] && X.mx_c_file[1] == X.mx_c_file[2] &&
                             X.mx_c_file[0] == X.mx_s_file[0] && X.mx_s_file[0] == X.mx_s_file[1] &&
                             X.mx_s_file[1] == X.mx_s_file[2]);
    if (same_shard) {
        const uint64_t offs[6] = {X.mx_c_off[0], X.mx_c_off[1], X.mx_c_off[2],
                                  X.mx_s_off[0], X.mx_s_off[1], X.mx_s_off[2]};
        uint8_t* dsts[6] = {dst, dst + mx_cb, dst + 2 * mx_cb,
                            dst + 3 * mx_cb, dst + 3 * mx_cb + mx_sb, dst + 3 * mx_cb + 2 * mx_sb};
        const size_t lens[6] = {mx_cb, mx_cb, mx_cb, mx_sb, mx_sb, mx_sb};
        return direct_shards.read_slices_coalesced(X.mx_c_file[0], offs, dsts, lens, 6);
    }
    for (int p = 0; p < 3; ++p) {
        if (!direct_shards.read_at(X.mx_c_file[p], X.mx_c_off[p], dst + static_cast<size_t>(p) * mx_cb, mx_cb) ||
            !direct_shards.read_at(X.mx_s_file[p], X.mx_s_off[p], dst + 3 * mx_cb + static_cast<size_t>(p) * mx_sb,
                                   mx_sb))
            return false;
    }
    return true;
}

StreamExpertReq PlainModel::ErnieState::build_expert_req(int64_t ml, int32_t e, uint64_t gen, int slot,
                                                         uint8_t* dst) const {
    const ErnieLayer& L = layers[static_cast<size_t>(ml + 1)];
    const auto& X = L.experts[static_cast<size_t>(e)];
    const int64_t key = ml * d.experts + e;
    std::array<ExpertProjSpan, 3> spans{};
    if (!L.experts_mxfp4) {
        // Direct 3-projection spans: gate(0), up(1), down(2).
        spans[0] = {X.file_idx[0], X.file_off[0], 0, X.proj_bytes[0]};
        spans[1] = {X.file_idx[1], X.file_off[1], L.cpu_fmt.up_off, X.proj_bytes[1]};
        spans[2] = {X.file_idx[2], X.file_off[2], L.cpu_fmt.down_off, X.proj_bytes[2]};
        return StreamExpertReq::make_three_proj(key, ml, gen, slot, dst, spans, L.blob_bytes);
    }
    // MXFP4: encode (key, proj) into negative file_idx = -(1 + key * 3 + p) with file_off = 0 and bytes = mx_cb + mx_sb.
    // That way TwoPriorityExpertScheduler's 512 KiB prefetch chunking advances `file_off` cleanly through [0, mx_cb+mx_sb)
    // while `file_idx` preserves (key, proj) without ever corrupting the key!
    for (int p = 0; p < 3; ++p) {
        const int encoded_idx = -(1 + static_cast<int>(key) * 3 + p);
        spans[static_cast<size_t>(p)] = {encoded_idx, 0, 0, mx_cb + mx_sb};
    }
    return StreamExpertReq::make_three_proj(key, ml, gen, slot, dst, spans, mx_bytes);
}

void PlainModel::ErnieState::schedule_copyback(int64_t ml, int32_t old_e, const uint8_t* old_dev_ptr) {
    // Only issue D2H copyback into page-locked DRAM: copying back to unpinned host memory stalls copy_s on
    // driver staging transfers and hurts cold streaming throughput.
    if (old_e < 0 || !old_dev_ptr || dram_tier.n_slots <= 0 || !dram_tier.pinned || !copyback_s) return;
    const int32_t old_key = static_cast<int32_t>(ml * d.experts + old_e);
    if (dram_tier.lookup_ptr(old_key) != nullptr) return;
    int32_t dslot = -1;
    uint8_t* dptr = dram_tier.reserve_slot(old_key, ml, true, false, dslot);
    if (!dptr || dslot < 0) return;
    const size_t bytes = layers[static_cast<size_t>(ml + 1)].blob_bytes;
    // Issue D2H on dedicated copyback stream and make copy_s wait on ev_copyback before H2D overwrites the slot!
    if (!gpu::copy_async(dptr, old_dev_ptr, bytes, copyback_s, "ernie5_5 copyback") ||
        !gpu::event_record(ev_copyback, copyback_s) ||
        !gpu::stream_wait_event(copy_s, ev_copyback)) {
        dram_tier.commit_slot(dslot, old_key, false, false);
        return;
    }
    VramCopybackQueue::Job j{};
    j.key = old_key;
    j.layer = ml;
    j.expert = old_e;
    j.dev_src = old_dev_ptr;
    j.host_dst = dptr;
    j.bytes = static_cast<size_t>(dslot);   // pass reserved DramCache slot index for commit after D2H sync
    if (!copyback_q.try_enqueue(j)) {
        gpu::event_sync(ev_copyback);
        dram_tier.commit_slot(dslot, old_key, true, false);
        stat_copybacks.fetch_add(1, std::memory_order_relaxed);
    }
}

void PlainModel::ErnieState::start_schedulers() {
    const int64_t n_moe = std::max<int64_t>(0, static_cast<int64_t>(layers.size()) - 1);
    if (n_moe <= 0) return;
    const int hw = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
    const int dflt_readers = std::clamp(hw / 2, 2, 8);
    const int n_readers = parse_int_or(strata::env_get("ERNIE_SSD_READERS"), dflt_readers, 1, 16);
    const int total_slots = static_cast<int>(dram_tier.n_slots) + RING;

    // Step 2: TwoPriorityExpertScheduler with 3-projection read_fn, late-binding prefetch bind_fn, and commit on_done.
    auto read_fn = [this](int file_idx, uint64_t file_off, uint8_t* dst, size_t len) -> bool {
        if (file_idx < 0) {
            // MXFP4 per-projection chunk-safe read: file_idx = -(1 + key * 3 + proj), file_off = chunk offset in
            // [0, mx_cb + mx_sb), dst = slot_base + file_off.
            const int64_t id = static_cast<int64_t>(-file_idx) - 1;
            const int p = static_cast<int>(id % 3);
            const int64_t key = id / 3;
            const int64_t ml = key / d.experts;
            const int32_t e = static_cast<int32_t>(key % d.experts);
            if (ml < 0 || static_cast<size_t>(ml + 1) >= layers.size() || e < 0 || e >= d.experts) return false;
            const auto& X = layers[static_cast<size_t>(ml + 1)].experts[static_cast<size_t>(e)];
            const size_t off = static_cast<size_t>(file_off);
            uint8_t* slot_base = dst - off;
            // Fast coalesced whole-projection read when demand requests the entire [0, mx_cb + mx_sb) at once.
            if (off == 0 && len == mx_cb + mx_sb && X.mx_c_file[p] == X.mx_s_file[p]) {
                const uint64_t offs[2] = {X.mx_c_off[p], X.mx_s_off[p]};
                uint8_t* dsts[2] = {slot_base + static_cast<size_t>(p) * mx_cb,
                                    slot_base + 3 * mx_cb + static_cast<size_t>(p) * mx_sb};
                const size_t lens[2] = {mx_cb, mx_sb};
                return direct_shards.read_slices_coalesced(X.mx_c_file[p], offs, dsts, lens, 2);
            }
            // Sub-range (e.g. 512 KiB preemptible prefetch chunk): map [off, off + len) across codes[p] then scales[p].
            const size_t end = off + len;
            if (off < mx_cb) {
                const size_t c_len = std::min(end, mx_cb) - off;
                if (!direct_shards.read_at(X.mx_c_file[p], X.mx_c_off[p] + off,
                                           slot_base + static_cast<size_t>(p) * mx_cb + off, c_len))
                    return false;
            }
            if (end > mx_cb) {
                const size_t s_off = (off > mx_cb) ? (off - mx_cb) : 0;
                const size_t s_len = std::min(end - mx_cb, mx_sb) - s_off;
                if (s_len > 0 &&
                    !direct_shards.read_at(X.mx_s_file[p], X.mx_s_off[p] + s_off,
                                           slot_base + 3 * mx_cb + static_cast<size_t>(p) * mx_sb + s_off, s_len))
                    return false;
            }
            return true;
        }
        return direct_shards.read_at(file_idx, file_off, dst, len);
    };

    auto bind_pf_fn = [this](const StreamExpertReq& req, int& out_slot, uint8_t*& out_dst) -> bool {
        if (dram_tier.n_slots <= 0) return false;
        const int32_t key = static_cast<int32_t>(req.key);
        int32_t dslot = -1;
        uint8_t* ptr = dram_tier.reserve_slot(key, req.layer, true, /*for_prefetch=*/true, dslot);
        if (!ptr || dslot < 0) return false;
        out_slot = dslot;
        out_dst = ptr;
        return true;
    };

    auto on_done_fn = [this](const StreamExpertReq& req, bool ok, bool was_prefetch) {
        if (req.slot >= 0 && req.slot < static_cast<int>(dram_tier.n_slots)) {
            dram_tier.commit_slot(req.slot, static_cast<int32_t>(req.key), ok, was_prefetch);
        }
    };

    ssd_sched.start(n_readers, total_slots, std::move(read_fn), std::move(bind_pf_fn), std::move(on_done_fn));

    // Step 5a: VramCopybackQueue worker synchronizes copyback stream and commits the evicted expert into DramCache.
    if (dram_tier.n_slots > 0 && copyback_s) {
        copyback_q.start([this](const VramCopybackQueue::Job& j) -> bool {
            const bool ok = gpu::stream_sync(copyback_s);
            dram_tier.commit_slot(static_cast<int32_t>(j.bytes), static_cast<int32_t>(j.key), ok, false);
            if (ok) stat_copybacks.fetch_add(1, std::memory_order_relaxed);
            return ok;
        });
    }

    // Step 3: RouterLookaheadV2 worker (inter-layer lookahead via LatestLookaheadMailbox, 1/4 slot cap in DramCache).
    lookahead_enabled = (dram_tier.n_slots >= 8) && !flag_on(strata::env_get("ERNIE_NO_LOOKAHEAD"), false);
    if (lookahead_enabled) {
        lookahead_stop.store(false, std::memory_order_relaxed);
        lookahead_thread = std::thread([this, n_moe]() {
            std::vector<float> x_pred(static_cast<size_t>(d.hidden), 0.0f);
            for (;;) {
                LookaheadJob job{};
                {
                    std::unique_lock<std::mutex> lk(lookahead_mu);
                    lookahead_cv.wait(lk, [&]() { return lookahead_stop.load(std::memory_order_acquire) || !lookahead_mb.empty(); });
                    if (lookahead_stop.load(std::memory_order_acquire)) return;
                    if (!lookahead_mb.take(job)) continue;
                }
                // Adaptive hit-rate gate: avoid saturating NVMe demand bandwidth when next-layer residual routing
                // predictions miss too often (e.g. cold 512-expert streaming), while periodically re-probing.
                if (ssd_sched.pending_demand() > 0) continue;
                const SsdSchedulerStats ss = ssd_sched.stats();
                if (ss.prefetch_submitted >= 32 && ss.prefetch_promoted * 4 < ss.prefetch_submitted &&
                    (job.gen & 63ull) != 0ull) {
                    continue;
                }
                build_lookahead_residual_input(job.x_post_attn.data(),
                                               job.shared_out.empty() ? nullptr : job.shared_out.data(),
                                               x_pred.data(), d.hidden, 1.0f);
                const int64_t next_ml = job.ml + 1;
                if (next_ml >= 0 && next_ml < n_moe) {
                    const ErnieLayer& NL = layers[static_cast<size_t>(next_ml + 1)];
                    if (!NL.h_router_w.empty()) {
                        const LookaheadPrediction pred =
                            predict_router_topk_f32(next_ml, /*ahead=*/1, x_pred.data(), NL.h_router_w.data(),
                                                    NL.h_router_bias.empty() ? nullptr : NL.h_router_bias.data(),
                                                    d.hidden, d.experts, /*top_k=*/2, /*use_sigmoid=*/true);
                        for (int64_t e : pred.experts) {
                            if (e < 0 || e >= d.experts) continue;
                            if (vram_tier.lookup(next_ml, e) >= 0) continue;
                            const int32_t key = static_cast<int32_t>(next_ml * d.experts + e);
                            if (dram_tier.lookup_ptr(key) != nullptr) continue;
                            if (ssd_sched.pending_demand() > 0) break;
                            StreamExpertReq req = build_expert_req(next_ml, static_cast<int32_t>(e), job.gen, -1, nullptr);
                            if (ssd_sched.enqueue_prefetch(req)) {
                                stat_lookahead_enq.fetch_add(1, std::memory_order_relaxed);
                            }
                        }
                    }
                }
            }
        });
    }

    // Step 5b: IdlePreloader streams high-frequency cold experts into free DramCache slots up to (n_slots - 4)
    // after 500 ms of quiet time, yielding immediately when notify_active() is called.
    if (dram_tier.n_slots > 4 && !drop_os_cache) {
        idle_preloader.start(
            [this, n_moe](const std::atomic<bool>& should_yield) -> bool {
                if (should_yield.load(std::memory_order_acquire)) return false;
                if (dram_tier.free_slots() <= 4) return false;
                if (ssd_sched.pending_demand() > 0 || ssd_sched.pending_prefetch() >= 4) return false;
                const size_t total = static_cast<size_t>(n_moe * d.experts);
                if (total == 0) return false;
                // Pick the hottest non-resident key within a bounded scan window so idle work stays O(1) per step.
                const size_t start = idle_cursor.fetch_add(64, std::memory_order_relaxed) % total;
                int64_t best_key = -1;
                uint64_t best_freq = 0;
                for (size_t off = 0; off < 64 && !should_yield.load(std::memory_order_acquire); ++off) {
                    const size_t idx = (start + off) % total;
                    const int64_t ml = static_cast<int64_t>(idx) / d.experts;
                    const int32_t e = static_cast<int32_t>(static_cast<int64_t>(idx) % d.experts);
                    if (vram_tier.lookup(ml, e) >= 0) continue;
                    if (dram_tier.lookup_ptr(static_cast<int32_t>(idx)) != nullptr) continue;
                    const uint64_t f = idx < expert_freq.size() ? expert_freq[idx].load(std::memory_order_relaxed) : 0;
                    if (best_key < 0 || f > best_freq) {
                        best_key = static_cast<int64_t>(idx);
                        best_freq = f;
                    }
                }
                if (best_key < 0) return false;
                const int64_t ml = best_key / d.experts;
                const int32_t e = static_cast<int32_t>(best_key % d.experts);
                StreamExpertReq req = build_expert_req(ml, e, decode_gen.load(std::memory_order_relaxed), -1, nullptr);
                ssd_sched.enqueue_prefetch(req);
                return dram_tier.free_slots() > 4;
            },
            /*idle_threshold_ms=*/500);
    }
}

void PlainModel::ErnieState::stop_schedulers() {
    idle_preloader.stop();
    if (lookahead_thread.joinable()) {
        {
            std::lock_guard<std::mutex> lk(lookahead_mu);
            lookahead_stop.store(true, std::memory_order_release);
        }
        lookahead_cv.notify_all();
        lookahead_thread.join();
    }
    ssd_sched.stop();
    copyback_q.stop();
}

void PlainModel::ErnieState::queue_lookahead(int64_t ml, uint64_t gen, const float* x_post_attn_dev,
                                             const float* shared_out_dev) {
    if (!lookahead_enabled || !x_post_attn_dev || !ev_la || !h_la_y) return;
    // All experts already resident in VRAM + DRAM: nothing left on SSD to prefetch.
    if (vram_tier.n_slots + dram_tier.used >= total_experts) return;
    if (la_pending) flush_lookahead();
    const size_t bytes = static_cast<size_t>(d.hidden) * 4;
    if (!gpu::copy_async(h_la_y, x_post_attn_dev, bytes, cs, "ernie5_5 la y")) return;
    if (shared_out_dev && h_la_shared) {
        if (!gpu::copy_async(h_la_shared, shared_out_dev, bytes, cs, "ernie5_5 la shared")) return;
    }
    if (!gpu::event_record(ev_la, cs)) return;
    la_pending_ml = ml;
    la_pending_gen = gen;
    la_pending = true;
}

void PlainModel::ErnieState::flush_lookahead() {
    if (!la_pending) return;
    la_pending = false;
    if (!ev_la || !gpu::event_sync(ev_la)) return;
    LookaheadJob job;
    job.ml = la_pending_ml;
    job.gen = la_pending_gen;
    job.x_post_attn.assign(h_la_y, h_la_y + d.hidden);
    if (h_la_shared) job.shared_out.assign(h_la_shared, h_la_shared + d.hidden);
    lookahead_mb.submit(std::move(job));
    lookahead_cv.notify_one();
}

void PlainModel::ErnieState::refresh_layer_exp_ptrs(int64_t ml) {
    if (d_exp_ptrs == nullptr || ml < 0 || static_cast<size_t>(ml) >= layer_gpu_readable.size()) return;
    const int64_t E = d.experts;
    const bool allow_dram = kernels_read_host && dram_tier.pinned && dram_tier.n_slots >= total_experts;
    int32_t readable = 0;
    bool changed = false;
    const size_t base = static_cast<size_t>(ml * E);
    for (int64_t e = 0; e < E; ++e) {
        const uint8_t* p = nullptr;
        const int32_t vs = vram_tier.lookup(ml, e);
        if (vs >= 0) {
            p = vram_tier.ptr(vs);
        } else if (allow_dram) {
            p = dram_tier.lookup_ptr(static_cast<int32_t>(ml * E + e));
        }
        const uint64_t addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p));
        if (addr != 0u) ++readable;
        if (h_exp_ptrs[base + static_cast<size_t>(e)] != addr) {
            h_exp_ptrs[base + static_cast<size_t>(e)] = addr;
            changed = true;
        }
    }
    layer_gpu_readable[static_cast<size_t>(ml)] = readable;
    if (changed) exp_ptr_dirty[static_cast<size_t>(ml)] = 1;
}

void PlainModel::ErnieState::flush_layer_exp_ptrs(int64_t ml) {
    if (d_exp_ptrs == nullptr || ml < 0 || static_cast<size_t>(ml) >= exp_ptr_dirty.size()) return;
    if (!exp_ptr_dirty[static_cast<size_t>(ml)]) return;
    const int64_t E = d.experts;
    const size_t base = static_cast<size_t>(ml * E);
    upload(d_exp_ptrs + base, h_exp_ptrs.data() + base, static_cast<size_t>(E) * sizeof(uint64_t));
    exp_ptr_dirty[static_cast<size_t>(ml)] = 0;
}

// ---- Attention + mHC (shared by decode and prefill) ----------------------------------------------------------

void PlainModel::ErnieState::run_attention_and_hc(int l, int T, int64_t pos, int64_t win_c_first,
                                                  ErnieStageProfile& sp) {
    ErnieLayer& L = layers[static_cast<size_t>(l)];
    const int64_t N = d.hidden;
    const bool dump = !dump_dir.empty();
    {
        const auto t0 = Clock::now();
        if (T == 1 && (N % 128 == 0) && d_hc_parts != nullptr) {
            k::ernie5_5_hc_pre_rms_t1(hs, L.hc_fn[0], L.hc_scale[0], L.hc_base[0], L.attn_norm, eps, eps, 20,
                                      d_hc_parts, y, x, post, comb, N, cs);
        } else if (T > 8) {
            k::glm5_hc4_route_pre_norm(hs, L.hc_fn[0], L.hc_scale[0], L.hc_base[0], eps, eps, 20, L.attn_norm, eps,
                                       post, comb, dump ? y : nullptr, x, nullptr, N, T, cs,
                                       k::HcRms::eps_outside_sqrt);
        } else {
            if (T == 1) k::f32_gemv_fp32_mmvf(hs, L.hc_fn[0], mixes, HC * N, MIX, cs);
            else k::f32_gemv_fp32_mmvf_multi(hs, HC * N, L.hc_fn[0], mixes, MIX, HC * N, MIX, T, cs);
            k::glm5_hc_pre(hs, mixes, L.hc_scale[0], L.hc_base[0], eps, eps, 20, y, post, comb, N, T, cs, HC, 1.0f,
                           k::HcRms::eps_outside_sqrt);
            rms(y, L.attn_norm, x, N, T);
        }
        if (profile) {
            sync_for_prof();
            const double dt = ms_since(t0);
            sp.dense_ms += dt;
            sp.dense_hc_ms += dt;
        }
    }

    for (int t0 = 0; t0 < T; t0 += attn_t) {
        const int Ta = std::min(attn_t, T - t0);
        const int64_t p0 = pos + t0;
        const float* x_sub = x + static_cast<int64_t>(t0) * N;
        float* f_sub = f + static_cast<int64_t>(t0) * N;
        const int32_t* d_pos_sub = d_pos + t0;
        const int32_t* d_steps_sub = d_steps + static_cast<int64_t>(t0) * k::kStepCount;

        if (!L.dsa) {
            const auto ta0 = Clock::now();
            const int64_t H = d.heads;
            const int64_t D = d.head_dim;
            if (Ta == 1 && L.q_down.is_fp8() && L.kv.is_fp8() && !act_fp8 && (N % 16 == 0)) {
                k::ernie5_5_fp8_pair_gemv_t1(x_sub, L.q_down.fp8, L.q_down.scale, qr, d.q_lora, L.kv.fp8, L.kv.scale,
                                             chunk_crows, D, N, cs);
            } else {
                mv(L.q_down, x_sub, N, qr, d.q_lora, Ta);
                mv(L.kv, x_sub, N, chunk_crows, D, Ta);
            }
            rms(qr, L.q_norm, qr, d.q_lora, Ta);
            mv(L.q_up, qr, d.q_lora, q, H * D, Ta);
            k::ernie5_5_rope(q, d_pos_sub, inv_hca, Ta, static_cast<int>(H), static_cast<int>(D), ROT,
                             k::Ernie5_5Rope::gptj_tail, false, ones, eps, cs);
            rms(chunk_crows, L.kv_norm, chunk_crows, D, Ta);
            if (Ta == 1 && L.c_wkv.kind == ErnieLin::Kind::Bf16 && L.c_wgate.kind == ErnieLin::Kind::Bf16 &&
                (N % 8 == 0)) {
                k::ernie5_5_bf16_pair_gemv_t1(x_sub, L.c_wkv.bf16, chunk_ckv, D, L.c_wgate.bf16, chunk_cscore, D, N,
                                              cs);
            } else {
                mv(L.c_wkv, x_sub, N, chunk_ckv, D, Ta);
                mv(L.c_wgate, x_sub, N, chunk_cscore, D, Ta);
            }
            k::ernie5_5_rope(chunk_crows, d_pos_sub, inv_hca, Ta, 1, static_cast<int>(D), ROT,
                             k::Ernie5_5Rope::gptj_tail, false, nullptr, eps, cs);
            if (profile) {
                sync_for_prof();
                sp.hca_proj_ms += ms_since(ta0);
            }
            const auto tc0 = Clock::now();

            // Ring compression into L.comp
            const int tail_len = L.tail_len;
            const int64_t n_blocks = (tail_len + Ta) / RATIO;
            if (n_blocks > 0) {
                const int64_t c_first = p0 / RATIO;
                const int32_t* d_bpos_sub = d_bpos + (c_first - win_c_first);
                k::ernie5_5_hca_compress_ring(L.tail_kv, L.tail_score, tail_len, chunk_ckv, chunk_cscore, Ta, L.ape,
                                              L.c_norm, eps, RATIO, D, chunk_comp, cs);
                k::ernie5_5_rope(chunk_comp, d_bpos_sub, inv_hca, n_blocks, 1, static_cast<int>(D), ROT,
                                 k::Ernie5_5Rope::gptj_tail, false, nullptr, eps, cs);
                const size_t rb = hca_row_bytes();
                if (kv_mode == ErnieKvMode::f32) {
                    gpu::copy_async(static_cast<uint8_t*>(L.comp) + static_cast<size_t>(c_first) * rb, chunk_comp,
                                    static_cast<size_t>(n_blocks) * rb, cs);
                } else if (kv_mode == ErnieKvMode::bf16) {
                    k::ernie5_5_f32_to_bf16(chunk_comp, static_cast<uint16_t*>(L.comp) + c_first * D, n_blocks * D, cs);
                } else {
                    k::ernie5_5_hca_quant_584(chunk_comp, static_cast<uint8_t*>(L.comp) + static_cast<size_t>(c_first) * 584,
                                              n_blocks, cs);
                }
            }
            const int new_tail = static_cast<int>((tail_len + Ta) % RATIO);
            if (n_blocks > 0) {
                if (new_tail > 0) {
                    const int64_t off = (Ta - new_tail) * D;
                    gpu::copy_async(L.tail_kv, chunk_ckv + off, static_cast<size_t>(new_tail * D) * 4, cs);
                    gpu::copy_async(L.tail_score, chunk_cscore + off, static_cast<size_t>(new_tail * D) * 4, cs);
                }
            } else {
                gpu::copy_async(L.tail_kv + static_cast<int64_t>(tail_len) * D, chunk_ckv,
                                static_cast<size_t>(Ta * D) * 4, cs);
                gpu::copy_async(L.tail_score + static_cast<int64_t>(tail_len) * D, chunk_cscore,
                                static_cast<size_t>(Ta * D) * 4, cs);
            }
            L.tail_len = new_tail;

            const float sc = 1.0f / std::sqrt(static_cast<float>(D));
            const bool use_hca_gemm =
                (Ta >= 16) && (kv_mode != ErnieKvMode::f32) && k::f16_matrix_engines();
            auto run_hca_gemm = [&](const uint16_t* cr16, const uint8_t* cr8) {
                // Sub-slice Ta into <= 256-token strips so b_k = w16_elems / (M + 2D) stays ~960 rows (single KV tile
                // even at 32K context, avoiding multi-tile softmax rescaling) while keeping Ta = 512 for FP8 dequant.
                const int hca_step = 256;
                for (int s0 = 0; s0 < Ta; s0 += hca_step) {
                    const int sb = std::min(hca_step, Ta - s0);
                    const int64_t p_sub = p0 + s0;
                    const int64_t M = static_cast<int64_t>(sb) * H;
                    const int64_t win_base = std::max<int64_t>(0, p_sub + 1 - WINDOW);
                    const int64_t n_win = (p_sub + sb) - win_base;
                    const int64_t n_comp = (p_sub + sb) / RATIO;
                    const int64_t n_total = n_win + n_comp;
                    int64_t b_k = std::min<int64_t>(x_pack_elems / M, w16_elems / (M + 2 * D));
                    b_k = std::max<int64_t>(32, b_k & ~31ll);
                    const float* q_sub = q + static_cast<int64_t>(s0) * H * D;
                    float* o_sub = o + static_cast<int64_t>(s0) * H * D;
                    const auto q_f16 = x16.bind(prefill::ActDtype::FP16, M, D);
                    k::f32_to_f16_bulk(q_sub, q_f16.as_f16(), M * D, cs);
                    float* m_buf = tr_a;
                    float* l_buf = tr_a + M;
                    for (int64_t j0 = 0; j0 < n_total; j0 += b_k) {
                        const int64_t nk = std::min<int64_t>(b_k, n_total - j0);
                        const int64_t pad_nk = (nk + 31) & ~31ll;
                        const auto tile = w16.bind(prefill::ActDtype::FP16, pad_nk, 2 * D + M);
                        uint16_t* k_tile = tile.as_f16();
                        uint16_t* v_t_tile = k_tile + pad_nk * D;
                        uint16_t* p_tile = k_tile + 2 * pad_nk * D;
                        if (cr8 != nullptr) {
                            k::ernie5_5_hca_unpack_kv_tile_fp8(static_cast<const uint8_t*>(L.win_ring), cr8,
                                                               static_cast<const uint8_t*>(L.comp), p0, win_base, n_win,
                                                               j0, nk, pad_nk, WINDOW, k_tile, v_t_tile, cs);
                        } else {
                            k::ernie5_5_hca_unpack_kv_tile_bf16(static_cast<const uint16_t*>(L.win_ring), cr16,
                                                                static_cast<const uint16_t*>(L.comp), p0, win_base,
                                                                n_win, j0, nk, pad_nk, WINDOW, k_tile, v_t_tile, cs);
                        }
                        gemm.f16(q_f16.as_f16(), k_tile, x_pack, M, pad_nk, D, pad_nk);
                        k::ernie5_5_hca_tile_softmax(x_pack, L.sink, p_sub, win_base, n_win, j0, nk, pad_nk,
                                                     static_cast<int>(H), WINDOW, RATIO, sc, sb, j0 == 0, m_buf, l_buf,
                                                     o_sub, p_tile, cs);
                        gemm.f16(p_tile, v_t_tile, o_sub, M, D, pad_nk, D, /*half_sums=*/false, j0 > 0);
                    }
                    k::ernie5_5_hca_inv_scale_rows(o_sub, l_buf, M, D, cs);
                }
            };
            if (kv_mode == ErnieKvMode::f32) {
                k::ernie5_5_hca_attn_ring_f32(q, static_cast<const float*>(L.win_ring), chunk_crows,
                                              static_cast<const float*>(L.comp), L.sink, p0, Ta, static_cast<int>(H),
                                              WINDOW, RATIO, sc, o, cs);
                k::ernie5_5_hca_ring_update_bytes(chunk_crows, L.win_ring, p0, Ta, WINDOW, static_cast<size_t>(D) * 4, cs);
            } else if (kv_mode == ErnieKvMode::bf16) {
                auto* cr16 = static_cast<uint16_t*>(chunk_crows_p);
                k::ernie5_5_f32_to_bf16(chunk_crows, cr16, static_cast<int64_t>(Ta) * D, cs);
                if (use_hca_gemm) {
                    run_hca_gemm(cr16, nullptr);
                } else {
                    k::ernie5_5_hca_attn_ring_bf16(q, static_cast<const uint16_t*>(L.win_ring), cr16,
                                                   static_cast<const uint16_t*>(L.comp), L.sink, p0, Ta,
                                                   static_cast<int>(H), WINDOW, RATIO, sc, o, cs);
                }
                k::ernie5_5_hca_ring_update_bytes(cr16, L.win_ring, p0, Ta, WINDOW, static_cast<size_t>(D) * 2, cs);
            } else {
                auto* cr8 = static_cast<uint8_t*>(chunk_crows_p);
                k::ernie5_5_hca_quant_584(chunk_crows, cr8, Ta, cs);
                if (use_hca_gemm) {
                    run_hca_gemm(nullptr, cr8);
                } else {
                    k::ernie5_5_hca_attn_ring_fp8(q, static_cast<const uint8_t*>(L.win_ring), cr8,
                                                  static_cast<const uint8_t*>(L.comp), L.sink, p0, Ta,
                                                  static_cast<int>(H), WINDOW, RATIO, sc, o, cs);
                }
                k::ernie5_5_hca_ring_update_bytes(cr8, L.win_ring, p0, Ta, WINDOW, 584, cs);
            }

            k::ernie5_5_vha(L.vha, o, o2, Ta, static_cast<int>(H), D, cs);
            k::ernie5_5_rope(o2, d_pos_sub, inv_hca, Ta, static_cast<int>(H), static_cast<int>(D), ROT,
                             k::Ernie5_5Rope::gptj_tail, true, nullptr, eps, cs);
            if (profile) {
                sync_for_prof();
                sp.hca_core_ms += ms_since(tc0);
            }
            const auto tp2 = Clock::now();
            const int64_t G = d.o_groups;
            const int64_t OL = d.o_lora;
            const int64_t GW = H / G * D;
            if (Ta <= 8 && L.wo_a.is_fp8() && !act_fp8) {
                k::ernie5_5_fp8_grouped_gemv(o2, H * D, GW, L.wo_a.fp8, L.wo_a.scale, z, G * OL, OL, G, OL, GW, Ta, cs);
            } else {
                for (int64_t g = 0; g < G; ++g)
                    mv(L.wo_a.rows(g * OL, OL), o2 + g * GW, H * D, z + g * OL, G * OL, Ta);
            }
            if (Ta == 1 && L.gate.is_fp8() && !act_fp8 && (d.q_lora % 16 == 0)) {
                k::ernie5_5_fp8_gemv_sigmoid_mul(qr, L.gate.fp8, L.gate.scale, z, G * OL, d.q_lora, cs);
            } else {
                mv(L.gate, qr, d.q_lora, gt, G * OL, Ta);
                k::ernie5_5_sigmoid_mul(z, gt, static_cast<int64_t>(Ta) * G * OL, cs);
            }
            mv(L.wo_b, z, G * OL, f_sub, N, Ta);
            if (profile) {
                sync_for_prof();
                sp.hca_proj_ms += ms_since(tp2);
                sp.attn_ms += ms_since(ta0);
            }
        } else {
            // DSA MLA layer (6 layers)
            const auto ta0 = Clock::now();
            const int64_t H = d.mla_heads;
            const int64_t QK = d.nope + d.rope;
            const int64_t LR = d.kv_lora;
            const int64_t R = d.rope;
            const int64_t VD = d.v_head;
            const int64_t IH = d.idx_heads;
            const int64_t ID = d.idx_dim;

            if (Ta == 1 && L.q_a.is_fp8() && L.kv_a.is_fp8() && !act_fp8 && (N % 16 == 0)) {
                k::ernie5_5_fp8_pair_gemv_t1(x_sub, L.q_a.fp8, L.q_a.scale, qr, d.mla_q_lora, L.kv_a.fp8, L.kv_a.scale,
                                             kvl, LR + R, N, cs);
                rms(qr, L.q_a_norm, qr, d.mla_q_lora, Ta);
            } else {
                mv(L.q_a, x_sub, N, qr, d.mla_q_lora, Ta);
                rms(qr, L.q_a_norm, qr, d.mla_q_lora, Ta);
                mv(L.kv_a, x_sub, N, kvl, LR + R, Ta);
            }
            float* dsa_lat_p = dsa_lat;
            float* dsa_pe_p = dsa_pe;
            if (Ta == 1) {
                dsa_lat_p = kvl;
                dsa_pe_p = kvl + LR;
            } else {
                gpu::copy2d_async(dsa_lat, static_cast<size_t>(LR) * 4, kvl, static_cast<size_t>(LR + R) * 4,
                                  static_cast<size_t>(LR) * 4, static_cast<size_t>(Ta), cs);
                gpu::copy2d_async(dsa_pe, static_cast<size_t>(R) * 4, kvl + LR, static_cast<size_t>(LR + R) * 4,
                                  static_cast<size_t>(R) * 4, static_cast<size_t>(Ta), cs);
            }
            rms(dsa_lat_p, L.kv_a_norm, dsa_lat_p, LR, Ta);
            k::ernie5_5_rope(dsa_pe_p, d_pos_sub, inv_dsa, Ta, 1, static_cast<int>(R), static_cast<int>(R),
                             k::Ernie5_5Rope::gptj_tail, false, nullptr, eps, cs);
            if (kv_mode == ErnieKvMode::f32) {
                gpu::copy_async(L.latent_f32 + p0 * LR, dsa_lat_p, static_cast<size_t>(Ta * LR) * 4, cs);
                gpu::copy_async(L.k_pe_f32 + p0 * R, dsa_pe_p, static_cast<size_t>(Ta * R) * 4, cs);
            } else if (kv_mode == ErnieKvMode::bf16) {
                k::ernie5_5_dsa_kv_store_bf16(dsa_lat_p, dsa_pe_p, L.latent_bf16, L.k_pe_bf16, p0, Ta, cs);
            } else {
                k::ernie5_5_dsa_kv_store_fp8(dsa_lat_p, dsa_pe_p, L.kv_fp8, p0, Ta, cs);
            }

            mv(L.q_b, qr, d.mla_q_lora, q, H * QK, Ta);
            k::ernie5_5_rope(q, d_pos_sub, inv_dsa, Ta, static_cast<int>(H), static_cast<int>(QK), ROT,
                             k::Ernie5_5Rope::gptj_tail, false, nullptr, eps, cs);
            gpu::copy2d_async(qpe, static_cast<size_t>(R) * 4, q + d.nope, static_cast<size_t>(QK) * 4,
                              static_cast<size_t>(R) * 4, static_cast<size_t>(Ta * H), cs);
            if (Ta <= 8) {
                k::ernie5_5_bf16_batched_gemv(q, H * QK, QK, L.uk_t.bf16, qlat, H * LR, LR, H, LR, d.nope, Ta, cs);
            } else {
                gpu::copy2d_async(x_pack, static_cast<size_t>(d.nope) * 4, q, static_cast<size_t>(QK) * 4,
                                  static_cast<size_t>(d.nope) * 4, static_cast<size_t>(Ta * H), cs);
                k::ernie5_5_transpose_01(x_pack, tr_a, Ta, H, d.nope, cs);
                const auto x_bf16 = x16.bind(prefill::ActDtype::BF16, Ta * H, d.nope);
                k::ernie5_5_f32_to_bf16(tr_a, x_bf16.as_bf16(), Ta * H * d.nope, cs);
                for (int64_t h = 0; h < H; ++h)
                    gemm.bf16(x_bf16.as_bf16() + h * Ta * d.nope, L.uk_t.bf16 + h * LR * d.nope, tr_b + h * Ta * LR, Ta, LR,
                              d.nope, LR);
                k::ernie5_5_transpose_01(tr_b, qlat, H, Ta, LR, cs);
            }
            if (profile) {
                sync_for_prof();
                const double dt = ms_since(ta0);
                sp.dsa_proj_ms += dt;
                sp.attn_ms += dt;
            }

            // DSA exact indexer (XMX-accelerated via shared prefill::Gemm::bf16)
            const auto ti0 = Clock::now();
            mv(L.idx_q, qr, d.mla_q_lora, iq, IH * ID, Ta);
            k::ernie5_5_rope(iq, d_pos_sub, inv_dsa, Ta, static_cast<int>(IH), static_cast<int>(ID), ROT,
                             k::Ernie5_5Rope::neox_head, false, nullptr, eps, cs);
            mv(L.idx_k, x_sub, N, ik, ID, Ta);
            k::ernie5_5_idx_keys_rows(ik, L.idx_ln_w, L.idx_ln_b, eps, inv_dsa, ROT, d_pos_sub, Ta, ik_rot, cs);
            mv(L.idx_w, x_sub, N, iw, IH, Ta);
            const float idx_norm_sc = 1.0f / std::sqrt(static_cast<float>(ID * IH));

            if (kv_mode == ErnieKvMode::fp8) {
                k::hadamard_rows(iq, iq, static_cast<int64_t>(Ta) * IH, ID, static_cast<int>(ID), nullptr, cs);
                k::hadamard_rows(ik_rot, ik_rot, Ta, ID, static_cast<int>(ID), nullptr, cs);
                k::ernie5_5_idx_keys_store_fp8(ik_rot, d_pos_sub, Ta, L.idx_keys_fp8, cs);
                k::ernie5_5_idx_q_quant_fp8(iq, iw, static_cast<int>(IH), Ta, idx_norm_sc, iq_fp8, iw_sc, cs);
            } else if (kv_mode == ErnieKvMode::bf16) {
                k::ernie5_5_idx_keys_store_bf16(ik_rot, d_pos_sub, Ta, L.idx_keys_bf16, cs);
                k::ernie5_5_f32_to_bf16(iq, iq_bf16, static_cast<int64_t>(Ta) * IH * ID, cs);
                k::scale_inplace(iw, static_cast<int64_t>(Ta) * IH, idx_norm_sc, cs);
            } else {
                gpu::copy_async(L.idx_keys_f32 + p0 * ID, ik_rot, static_cast<size_t>(Ta * ID) * 4, cs);
                k::scale_inplace(iw, static_cast<int64_t>(Ta) * IH, idx_norm_sc, cs);
            }

            const auto tscan0 = Clock::now();
            const int64_t sc_stride = std::max<int64_t>(1, p0 + Ta - WINDOW);
            for (int s0 = 0; s0 < Ta; s0 += idx_t) {
                const int ns = std::min(idx_t, Ta - s0);
                const int32_t* st_sub = d_steps_sub + static_cast<int64_t>(s0) * k::kStepCount;
                const int64_t max_bid = std::max<int64_t>(0, p0 + s0 + ns - WINDOW);
                if (kv_mode != ErnieKvMode::f32) {
                    if (ns == 1 || max_bid < 256) {
                        if (kv_mode == ErnieKvMode::fp8) {
                            k::ernie5_5_idx_scores_fp8(L.idx_keys_fp8, iq_fp8 + static_cast<int64_t>(s0) * IH * ID,
                                                       iw_sc + static_cast<int64_t>(s0) * IH, static_cast<int>(IH),
                                                       st_sub, ns, sc_stride, scores, cs);
                        } else {
                            k::ernie5_5_idx_scores_bf16(L.idx_keys_bf16, iq_bf16 + static_cast<int64_t>(s0) * IH * ID,
                                                        iw + static_cast<int64_t>(s0) * IH, static_cast<int>(IH),
                                                        st_sub, ns, sc_stride, scores, cs);
                        }
                    } else if (max_bid > 0) {
                        const int64_t q_rows = static_cast<int64_t>(ns) * IH;
                        const uint16_t* q_b = nullptr;
                        const float* w_use = nullptr;
                        if (kv_mode == ErnieKvMode::fp8) {
                            auto* q_tmp = x16.bind(prefill::ActDtype::BF16, q_rows, ID).as_bf16();
                            k::ernie5_5_e4m3_to_bf16(iq_fp8 + static_cast<int64_t>(s0) * IH * ID, q_tmp, q_rows * ID, cs);
                            q_b = q_tmp;
                            w_use = iw_sc + static_cast<int64_t>(s0) * IH;
                        } else {
                            q_b = iq_bf16 + static_cast<int64_t>(s0) * IH * ID;
                            w_use = iw + static_cast<int64_t>(s0) * IH;
                        }
                        int64_t k_blk = std::min<int64_t>(x_pack_elems / q_rows, w16_elems / ID);
                        if (kv_mode == ErnieKvMode::fp8) {
                            k_blk = std::min<int64_t>(k_blk, static_cast<int64_t>(attn_t) * d.mla_heads * d.kv_lora);
                        }
                        k_blk = std::max<int64_t>(128, k_blk & ~127ll);
                        for (int64_t k0 = 0; k0 < max_bid; k0 += k_blk) {
                            const int64_t nk = std::min<int64_t>(k_blk, max_bid - k0);
                            const uint16_t* k_b = nullptr;
                            const float* k_sc = nullptr;
                            if (kv_mode == ErnieKvMode::fp8) {
                                const auto w_bf16 = w16.bind(prefill::ActDtype::BF16, nk, ID);
                                k::ernie5_5_idx_keys_dequant_fp8(L.idx_keys_fp8, k0, nk, w_bf16.as_bf16(), tr_a, cs);
                                k_b = w_bf16.as_bf16();
                                k_sc = tr_a;
                            } else {
                                k_b = L.idx_keys_bf16 + k0 * ID;
                            }
                            gemm.bf16(q_b, k_b, x_pack, q_rows, nk, ID, nk);
                            k::ernie5_5_idx_reduce_relu(x_pack, w_use, k_sc, st_sub, ns, static_cast<int>(IH), nk, k0,
                                                        sc_stride, scores, cs);
                        }
                    }
                } else {
                    k::glm5_idx_scores(L.idx_keys_f32, iq + static_cast<int64_t>(s0) * IH * ID,
                                       iw + static_cast<int64_t>(s0) * IH, static_cast<int>(IH), st_sub, ns, sc_stride,
                                       scores, cs);
                }
                k::ernie5_5_topk(scores, st_sub, ns, sc_stride, TOPK, d_topk + static_cast<int64_t>(s0) * TOPK, cs);
                if (dump) {
                    std::vector<float> sc_h(static_cast<size_t>(ns * sc_stride));
                    std::vector<int32_t> sel_h(static_cast<size_t>(ns * TOPK));
                    download(sc_h.data(), scores, sc_h.size() * 4);
                    download(sel_h.data(), d_topk + static_cast<int64_t>(s0) * TOPK, sel_h.size() * 4);
                    for (int t = 0; t < ns; ++t)
                        for (int64_t j = std::max<int64_t>(p0 + s0 + t + 1 - WINDOW, 0); j < sc_stride; ++j)
                            sc_h[static_cast<size_t>(t * sc_stride + j)] = std::numeric_limits<float>::quiet_NaN();
                    append_dump(dump_dir + "/idx" + std::to_string(l) + ".f32", sc_h.data(), sc_h.size() * 4);
                    append_dump(dump_dir + "/sel" + std::to_string(l) + ".i32", sel_h.data(), sel_h.size() * 4);
                }
            }
            k::ernie5_5_dsa_ids(d_topk, TOPK, d_pos_sub, TOPK, WINDOW, Ta, TOPK + WINDOW, d_ids, cs);
            if (profile) {
                sync_for_prof();
                sp.idx_scan_ms += ms_since(tscan0);
                sp.idx_total_ms += ms_since(ti0);
            }

            // MLA attention & output projection
            const auto ta1 = Clock::now();
            const float mla_sc = 1.0f / std::sqrt(static_cast<float>(QK));
            if (kv_mode == ErnieKvMode::f32) {
                k::ernie5_5_mla_attn(qlat, qpe, L.latent_f32, L.k_pe_f32, d_ids, TOPK + WINDOW, L.sink,
                                     static_cast<int>(H), mla_sc, Ta, o, cs);
            } else if (kv_mode == ErnieKvMode::bf16) {
                k::ernie5_5_mla_attn_bf16(qlat, qpe, L.latent_bf16, L.k_pe_bf16, d_ids, TOPK + WINDOW, L.sink,
                                          static_cast<int>(H), mla_sc, Ta, o, cs);
            } else {
                k::ernie5_5_mla_attn_fp8(qlat, qpe, L.kv_fp8, d_ids, TOPK + WINDOW, L.sink, static_cast<int>(H), mla_sc,
                                         Ta, o, cs);
            }
            if (profile) {
                sync_for_prof();
                sp.dsa_core_ms += ms_since(ta1);
            }
            const auto ta2 = Clock::now();
            if (Ta <= 8) {
                k::ernie5_5_bf16_batched_gemv(o, H * LR, LR, L.uv.bf16, o2, H * VD, VD, H, VD, LR, Ta, cs);
            } else {
                k::ernie5_5_transpose_01(o, tr_a, Ta, H, LR, cs);
                const auto x_bf16 = x16.bind(prefill::ActDtype::BF16, Ta * H, LR);
                k::ernie5_5_f32_to_bf16(tr_a, x_bf16.as_bf16(), Ta * H * LR, cs);
                for (int64_t h = 0; h < H; ++h)
                    gemm.bf16(x_bf16.as_bf16() + h * Ta * LR, L.uv.bf16 + h * VD * LR, tr_b + h * Ta * VD, Ta, VD, LR, VD);
                k::ernie5_5_transpose_01(tr_b, o2, H, Ta, VD, cs);
            }
            k::ernie5_5_vha(L.vha, o2, o, Ta, static_cast<int>(H), VD, cs);
            if (Ta == 1 && L.gate.is_fp8() && !act_fp8 && (d.mla_q_lora % 16 == 0)) {
                k::ernie5_5_fp8_gemv_sigmoid_mul(qr, L.gate.fp8, L.gate.scale, o, H * VD, d.mla_q_lora, cs);
            } else {
                mv(L.gate, qr, d.mla_q_lora, gt, H * VD, Ta);
                k::ernie5_5_sigmoid_mul(o, gt, static_cast<int64_t>(Ta) * H * VD, cs);
            }
            mv(L.wo_b, o, H * VD, f_sub, N, Ta);
            if (profile) {
                sync_for_prof();
                sp.dsa_proj_ms += ms_since(ta2);
                sp.attn_ms += ms_since(ta1);
            }
        }
    }
    {
        const auto th0 = Clock::now();
        if (T == 1 && (N % 4 == 0)) k::ernie5_5_hc_post_t1(f, hs, post, comb, hs, N, cs);
        else k::glm5_hc_post(f, hs, post, comb, hs, N, T, cs);
        if (profile) {
            sync_for_prof();
            const double dt = ms_since(th0);
            sp.dense_ms += dt;
            sp.dense_hc_ms += dt;
        }
    }
}

// ---- Static T=1 Decode Graph Building Blocks (device-pos kernels, zero host-side pos/tail dependencies) ------

void PlainModel::ErnieState::emit_attention_and_hc_t1_static(int l, int64_t idx_cap) {
    ErnieLayer& L = layers[static_cast<size_t>(l)];
    const int64_t N = d.hidden;
    if ((N % 128 == 0) && d_hc_parts != nullptr) {
        k::ernie5_5_hc_pre_rms_t1(hs, L.hc_fn[0], L.hc_scale[0], L.hc_base[0], L.attn_norm, eps, eps, 20, d_hc_parts,
                                  y, x, post, comb, N, cs);
    } else {
        k::f32_gemv_fp32_mmvf(hs, L.hc_fn[0], mixes, HC * N, MIX, cs);
        k::glm5_hc_pre(hs, mixes, L.hc_scale[0], L.hc_base[0], eps, eps, 20, y, post, comb, N, 1, cs, HC, 1.0f,
                       k::HcRms::eps_outside_sqrt);
        rms(y, L.attn_norm, x, N, 1);
    }

    if (!L.dsa) {
        const int64_t H = d.heads;
        const int64_t D = d.head_dim;
        if (L.q_down.is_fp8() && L.kv.is_fp8() && !act_fp8 && (N % 16 == 0)) {
            k::ernie5_5_fp8_pair_gemv_t1(x, L.q_down.fp8, L.q_down.scale, qr, d.q_lora, L.kv.fp8, L.kv.scale,
                                         chunk_crows, D, N, cs);
        } else {
            mv(L.q_down, x, N, qr, d.q_lora, 1);
            mv(L.kv, x, N, chunk_crows, D, 1);
        }
        rms(qr, L.q_norm, qr, d.q_lora, 1);
        mv(L.q_up, qr, d.q_lora, q, H * D, 1);
        k::ernie5_5_rope(q, d_pos, inv_hca, 1, static_cast<int>(H), static_cast<int>(D), ROT,
                         k::Ernie5_5Rope::gptj_tail, false, ones, eps, cs);
        rms(chunk_crows, L.kv_norm, chunk_crows, D, 1);
        if (L.c_wkv.kind == ErnieLin::Kind::Bf16 && L.c_wgate.kind == ErnieLin::Kind::Bf16 && (N % 8 == 0)) {
            k::ernie5_5_bf16_pair_gemv_t1(x, L.c_wkv.bf16, chunk_ckv, D, L.c_wgate.bf16, chunk_cscore, D, N, cs);
        } else {
            mv(L.c_wkv, x, N, chunk_ckv, D, 1);
            mv(L.c_wgate, x, N, chunk_cscore, D, 1);
        }
        k::ernie5_5_rope(chunk_crows, d_pos, inv_hca, 1, 1, static_cast<int>(D), ROT, k::Ernie5_5Rope::gptj_tail,
                         false, nullptr, eps, cs);
        // Static-graph tail append for non-compression steps ((pos + 1) % RATIO != 0).
        k::ernie5_5_hca_tail_store_t1(chunk_ckv, chunk_cscore, L.tail_kv, L.tail_score, d_pos, RATIO, D, cs);

        const float sc = 1.0f / std::sqrt(static_cast<float>(D));
        if (kv_mode == ErnieKvMode::f32) {
            k::ernie5_5_hca_attn_ring_f32_pos(q, static_cast<const float*>(L.win_ring), chunk_crows,
                                              static_cast<const float*>(L.comp), L.sink, d_pos, 1, static_cast<int>(H),
                                              WINDOW, RATIO, sc, o, cs);
            k::ernie5_5_hca_ring_update_bytes_pos(chunk_crows, L.win_ring, d_pos, 1, WINDOW, static_cast<size_t>(D) * 4,
                                                  cs);
        } else if (kv_mode == ErnieKvMode::bf16) {
            auto* cr16 = static_cast<uint16_t*>(chunk_crows_p);
            k::ernie5_5_f32_to_bf16(chunk_crows, cr16, D, cs);
            k::ernie5_5_hca_attn_ring_bf16_pos(q, static_cast<const uint16_t*>(L.win_ring), cr16,
                                               static_cast<const uint16_t*>(L.comp), L.sink, d_pos, 1,
                                               static_cast<int>(H), WINDOW, RATIO, sc, o, cs);
            k::ernie5_5_hca_ring_update_bytes_pos(cr16, L.win_ring, d_pos, 1, WINDOW, static_cast<size_t>(D) * 2, cs);
        } else {
            auto* cr8 = static_cast<uint8_t*>(chunk_crows_p);
            k::ernie5_5_hca_quant_584(chunk_crows, cr8, 1, cs);
            k::ernie5_5_hca_attn_ring_fp8_pos(q, static_cast<const uint8_t*>(L.win_ring), cr8,
                                              static_cast<const uint8_t*>(L.comp), L.sink, d_pos, 1,
                                              static_cast<int>(H), WINDOW, RATIO, sc, o, cs);
            k::ernie5_5_hca_ring_update_bytes_pos(cr8, L.win_ring, d_pos, 1, WINDOW, 584, cs);
        }

        k::ernie5_5_vha(L.vha, o, o2, 1, static_cast<int>(H), D, cs);
        k::ernie5_5_rope(o2, d_pos, inv_hca, 1, static_cast<int>(H), static_cast<int>(D), ROT,
                         k::Ernie5_5Rope::gptj_tail, true, nullptr, eps, cs);
        const int64_t G = d.o_groups;
        const int64_t OL = d.o_lora;
        const int64_t GW = H / G * D;
        if (L.wo_a.is_fp8() && !act_fp8) {
            k::ernie5_5_fp8_grouped_gemv(o2, H * D, GW, L.wo_a.fp8, L.wo_a.scale, z, G * OL, OL, G, OL, GW, 1, cs);
        } else {
            for (int64_t g = 0; g < G; ++g) mv(L.wo_a.rows(g * OL, OL), o2 + g * GW, H * D, z + g * OL, G * OL, 1);
        }
        if (L.gate.is_fp8() && !act_fp8 && (d.q_lora % 16 == 0)) {
            k::ernie5_5_fp8_gemv_sigmoid_mul(qr, L.gate.fp8, L.gate.scale, z, G * OL, d.q_lora, cs);
        } else {
            mv(L.gate, qr, d.q_lora, gt, G * OL, 1);
            k::ernie5_5_sigmoid_mul(z, gt, G * OL, cs);
        }
        mv(L.wo_b, z, G * OL, f, N, 1);
    } else {
        const int64_t H = d.mla_heads;
        const int64_t QK = d.nope + d.rope;
        const int64_t LR = d.kv_lora;
        const int64_t R = d.rope;
        const int64_t VD = d.v_head;
        const int64_t IH = d.idx_heads;
        const int64_t ID = d.idx_dim;

        if (L.q_a.is_fp8() && L.kv_a.is_fp8() && !act_fp8 && (N % 16 == 0)) {
            k::ernie5_5_fp8_pair_gemv_t1(x, L.q_a.fp8, L.q_a.scale, qr, d.mla_q_lora, L.kv_a.fp8, L.kv_a.scale, kvl,
                                         LR + R, N, cs);
            rms(qr, L.q_a_norm, qr, d.mla_q_lora, 1);
        } else {
            mv(L.q_a, x, N, qr, d.mla_q_lora, 1);
            rms(qr, L.q_a_norm, qr, d.mla_q_lora, 1);
            mv(L.kv_a, x, N, kvl, LR + R, 1);
        }
        float* dsa_lat_p = kvl;
        float* dsa_pe_p = kvl + LR;
        rms(dsa_lat_p, L.kv_a_norm, dsa_lat_p, LR, 1);
        k::ernie5_5_rope(dsa_pe_p, d_pos, inv_dsa, 1, 1, static_cast<int>(R), static_cast<int>(R),
                         k::Ernie5_5Rope::gptj_tail, false, nullptr, eps, cs);
        if (kv_mode == ErnieKvMode::f32) {
            k::ernie5_5_dsa_kv_store_f32_pos(dsa_lat_p, dsa_pe_p, L.latent_f32, L.k_pe_f32, d_pos, 1, cs);
        } else if (kv_mode == ErnieKvMode::bf16) {
            k::ernie5_5_dsa_kv_store_bf16_pos(dsa_lat_p, dsa_pe_p, L.latent_bf16, L.k_pe_bf16, d_pos, 1, cs);
        } else {
            k::ernie5_5_dsa_kv_store_fp8_pos(dsa_lat_p, dsa_pe_p, L.kv_fp8, d_pos, 1, cs);
        }

        mv(L.q_b, qr, d.mla_q_lora, q, H * QK, 1);
        k::ernie5_5_rope(q, d_pos, inv_dsa, 1, static_cast<int>(H), static_cast<int>(QK), ROT,
                         k::Ernie5_5Rope::gptj_tail, false, nullptr, eps, cs);
        gpu::copy2d_async(qpe, static_cast<size_t>(R) * 4, q + d.nope, static_cast<size_t>(QK) * 4,
                          static_cast<size_t>(R) * 4, static_cast<size_t>(H), cs);
        k::ernie5_5_bf16_batched_gemv(q, H * QK, QK, L.uk_t.bf16, qlat, H * LR, LR, H, LR, d.nope, 1, cs);

        mv(L.idx_q, qr, d.mla_q_lora, iq, IH * ID, 1);
        k::ernie5_5_rope(iq, d_pos, inv_dsa, 1, static_cast<int>(IH), static_cast<int>(ID), ROT,
                         k::Ernie5_5Rope::neox_head, false, nullptr, eps, cs);
        mv(L.idx_k, x, N, ik, ID, 1);
        k::ernie5_5_idx_keys_rows(ik, L.idx_ln_w, L.idx_ln_b, eps, inv_dsa, ROT, d_pos, 1, ik_rot, cs);
        mv(L.idx_w, x, N, iw, IH, 1);
        const float idx_norm_sc = 1.0f / std::sqrt(static_cast<float>(ID * IH));

        if (kv_mode == ErnieKvMode::fp8) {
            k::hadamard_rows(iq, iq, IH, ID, static_cast<int>(ID), nullptr, cs);
            k::hadamard_rows(ik_rot, ik_rot, 1, ID, static_cast<int>(ID), nullptr, cs);
            k::ernie5_5_idx_keys_store_fp8(ik_rot, d_pos, 1, L.idx_keys_fp8, cs);
            k::ernie5_5_idx_q_quant_fp8(iq, iw, static_cast<int>(IH), 1, idx_norm_sc, iq_fp8, iw_sc, cs);
            k::ernie5_5_idx_scores_fp8(L.idx_keys_fp8, iq_fp8, iw_sc, static_cast<int>(IH), d_steps, 1, idx_cap, scores,
                                       cs);
        } else if (kv_mode == ErnieKvMode::bf16) {
            k::ernie5_5_idx_keys_store_bf16(ik_rot, d_pos, 1, L.idx_keys_bf16, cs);
            k::ernie5_5_f32_to_bf16(iq, iq_bf16, IH * ID, cs);
            k::scale_inplace(iw, IH, idx_norm_sc, cs);
            k::ernie5_5_idx_scores_bf16(L.idx_keys_bf16, iq_bf16, iw, static_cast<int>(IH), d_steps, 1, idx_cap, scores,
                                        cs);
        } else {
            k::ernie5_5_idx_keys_store_f32(ik_rot, d_pos, 1, L.idx_keys_f32, cs);
            k::scale_inplace(iw, IH, idx_norm_sc, cs);
            k::glm5_idx_scores(L.idx_keys_f32, iq, iw, static_cast<int>(IH), d_steps, 1, idx_cap, scores, cs);
        }
        k::ernie5_5_topk(scores, d_steps, 1, idx_cap, TOPK, d_topk, cs);
        k::ernie5_5_dsa_ids(d_topk, TOPK, d_pos, TOPK, WINDOW, 1, TOPK + WINDOW, d_ids, cs);

        const float mla_sc = 1.0f / std::sqrt(static_cast<float>(QK));
        if (kv_mode == ErnieKvMode::f32) {
            k::ernie5_5_mla_attn(qlat, qpe, L.latent_f32, L.k_pe_f32, d_ids, TOPK + WINDOW, L.sink, static_cast<int>(H),
                                 mla_sc, 1, o, cs);
        } else if (kv_mode == ErnieKvMode::bf16) {
            k::ernie5_5_mla_attn_bf16(qlat, qpe, L.latent_bf16, L.k_pe_bf16, d_ids, TOPK + WINDOW, L.sink,
                                      static_cast<int>(H), mla_sc, 1, o, cs);
        } else {
            k::ernie5_5_mla_attn_fp8(qlat, qpe, L.kv_fp8, d_ids, TOPK + WINDOW, L.sink, static_cast<int>(H), mla_sc, 1,
                                     o, cs);
        }
        k::ernie5_5_bf16_batched_gemv(o, H * LR, LR, L.uv.bf16, o2, H * VD, VD, H, VD, LR, 1, cs);
        k::ernie5_5_vha(L.vha, o2, o, 1, static_cast<int>(H), VD, cs);
        if (L.gate.is_fp8() && !act_fp8 && (d.mla_q_lora % 16 == 0)) {
            k::ernie5_5_fp8_gemv_sigmoid_mul(qr, L.gate.fp8, L.gate.scale, o, H * VD, d.mla_q_lora, cs);
        } else {
            mv(L.gate, qr, d.mla_q_lora, gt, H * VD, 1);
            k::ernie5_5_sigmoid_mul(o, gt, H * VD, cs);
        }
        mv(L.wo_b, o, H * VD, f, N, 1);
    }

    if ((N % 4 == 0)) k::ernie5_5_hc_post_t1(f, hs, post, comb, hs, N, cs);
    else k::glm5_hc_post(f, hs, post, comb, hs, N, 1, cs);
}

void PlainModel::ErnieState::emit_ffn_hc_pre_t1(int l) {
    ErnieLayer& L = layers[static_cast<size_t>(l)];
    const int64_t N = d.hidden;
    if ((N % 128 == 0) && d_hc_parts != nullptr) {
        k::ernie5_5_hc_pre_rms_t1(hs, L.hc_fn[1], L.hc_scale[1], L.hc_base[1], L.ffn_norm, eps, eps, 20, d_hc_parts,
                                  y, x, post, comb, N, cs);
    } else {
        k::f32_gemv_fp32_mmvf(hs, L.hc_fn[1], mixes, HC * N, MIX, cs);
        k::glm5_hc_pre(hs, mixes, L.hc_scale[1], L.hc_base[1], eps, eps, 20, y, post, comb, N, 1, cs, HC, 1.0f,
                       k::HcRms::eps_outside_sqrt);
        rms(y, L.ffn_norm, x, N, 1);
    }
}

void PlainModel::ErnieState::emit_hc_post_and_tap_t1(int l, bool record_taps) {
    const int64_t N = d.hidden;
    if ((N % 4 == 0)) k::ernie5_5_hc_post_t1(f, hs, post, comb, hs, N, cs);
    else k::glm5_hc_post(f, hs, post, comb, hs, N, 1, cs);
    if (record_taps && drafter.loaded && drafter.tap_buf) {
        for (size_t ti = 0; ti < drafter.target_layer_ids.size(); ++ti) {
            if (l + 1 == drafter.target_layer_ids[ti]) {
                const int64_t n_taps = static_cast<int64_t>(drafter.target_layer_ids.size());
                k::glm5_hc_mean(hs, y, N, 1, cs);
                gpu::copy2d_async(drafter.tap_buf + static_cast<int64_t>(ti) * N, static_cast<size_t>(n_taps * N) * 4,
                                  y, static_cast<size_t>(N) * 4, static_cast<size_t>(N) * 4, 1, cs);
            }
        }
    }
}

void PlainModel::ErnieState::emit_l0_ffn_t1() {
    ErnieLayer& L = layers[0];
    const int64_t N = d.hidden;
    const int64_t W = L.f_gate.n_out;
    if (L.f_gate.is_fp8() && L.f_up.is_fp8() && !act_fp8 && (N % 16 == 0)) {
        k::ernie5_5_fp8_situ_gemv(x, L.f_gate.fp8, L.f_gate.scale, L.f_up.fp8, L.f_up.scale, act, W, N, situ_beta,
                                  situ_linear_beta, cs);
        mv(L.f_down, act, W, f, N, 1);
    } else {
        mv(L.f_gate, x, N, gu, 2 * W, 1);
        mv(L.f_up, x, N, gu + W, 2 * W, 1);
        k::ernie5_5_situ_glu(gu, act, W, 1, situ_beta, situ_linear_beta, cs);
        mv(L.f_down, act, W, f, N, 1);
    }
}

void PlainModel::ErnieState::emit_moe_shared_t1(int l) {
    ErnieLayer& L = layers[static_cast<size_t>(l)];
    const int64_t N = d.hidden;
    if (L.f_gate.is_fp8() && L.f_up.is_fp8() && !act_fp8 && (N % 16 == 0)) {
        k::ernie5_5_fp8_situ_gemv(x, L.f_gate.fp8, L.f_gate.scale, L.f_up.fp8, L.f_up.scale, act, L.f_gate.n_out, N,
                                  situ_beta, situ_linear_beta, cs);
    } else {
        mv(L.f_gate, x, N, gu, 2 * L.f_gate.n_out, 1);
        mv(L.f_up, x, N, gu + L.f_gate.n_out, 2 * L.f_gate.n_out, 1);
        k::ernie5_5_situ_glu(gu, act, L.f_gate.n_out, 1, situ_beta, situ_linear_beta, cs);
    }
    mv(L.f_down, act, L.f_gate.n_out, shared, N, 1);
}

void PlainModel::ErnieState::emit_moe_tail_t1(int l) {
    ErnieLayer& L = layers[static_cast<size_t>(l)];
    const int64_t N = d.hidden;
    const int64_t LT = d.latent;
    rms(r, L.latent_norm, r, LT, 1);
    if (L.fc2.is_fp8() && !act_fp8 && (LT % 16 == 0)) {
        k::ernie5_5_fp8_gemv(r, LT, L.fc2.fp8, L.fc2.scale, f, N, N, LT, 1, cs, false, shared);
    } else {
        mv(L.fc2, r, LT, f, N, 1);
        k::add_inplace(f, shared, N, cs);
    }
}

void PlainModel::ErnieState::emit_moe_zero_sync_t1(int l) {
    ErnieLayer& L = layers[static_cast<size_t>(l)];
    const int64_t N = d.hidden;
    const int64_t ml = l - 1;
    const int64_t E = d.experts;
    const int64_t LT = d.latent;
    constexpr int K = 10;
    mv(L.router, x, N, rlog, 2 * E, 1);
    k::ernie5_5_router(rlog, L.r_bias, L.r_scale, 1, static_cast<int>(E), K, d_rid, rw, cs);
    mv(L.fc1, x, N, lat, LT, 1);
    k::quantize_q8_1(lat, d_q8_1, LT, 1, k::Q81Rule::Decode, cs);
    emit_moe_shared_t1(l);
    k::ernie5_5_gather_exp_ptrs(d_rid, d_exp_ptrs + ml * E, d_grp_ptr, K, cs);
    k::native_expert_grouped(L.dev_fmt, d_grp_ptr, d_grp_start_t1, d_grp_cnt_k, d_grp_dst_t1, d_grp_tok_t1, K, K,
                             d_q8_1, d_exp_scratch, d_grp_out, cs);
    k::native_moe_combine(d_grp_out, rw, nullptr, r, LT, K, cs);
    emit_moe_tail_t1(l);
}

void PlainModel::ErnieState::emit_moe_dyn_pre_t1(int l, bool copy_lat_cpu) {
    ErnieLayer& L = layers[static_cast<size_t>(l)];
    const int64_t N = d.hidden;
    const int64_t E = d.experts;
    const int64_t LT = d.latent;
    constexpr int K = 10;
    // Emit fc1 + activation prep (and async lat D2H for CPU ExpertPool) before router D2H so a single event_record
    // after this segment guarantees both h_route_{id,w} and h_lat_cpu have arrived while shared_expert overlaps on GPU.
    mv(L.fc1, x, N, lat, LT, 1);
    if (L.experts_mxfp4 && act_fp8) {
        k::ernie5_5_fp8_act_quant_f32(lat, x_pack, 1, LT, cs);
    } else if (!L.experts_mxfp4) {
        k::quantize_q8_1(lat, d_q8_1, LT, 1, k::Q81Rule::Decode, cs);
        if (copy_lat_cpu) {
            if (!gpu::copy_async(h_lat_cpu, lat, static_cast<size_t>(LT) * 4, cs, "ernie5_5 lat cpu"))
                throw std::runtime_error(std::string("ernie5_5 lat cpu copy: ") + gpu::last_error());
        }
    }
    mv(L.router, x, N, rlog, 2 * E, 1);
    k::ernie5_5_router(rlog, L.r_bias, L.r_scale, 1, static_cast<int>(E), K, d_rid, rw, cs);
    if (!gpu::copy_async(h_route_id, d_rid, static_cast<size_t>(K) * 4, cs, "ernie5_5 rid") ||
        !gpu::copy_async(h_route_w, rw, static_cast<size_t>(K) * 4, cs, "ernie5_5 rw"))
        throw std::runtime_error(std::string("ernie5_5 route copy: ") + gpu::last_error());
}

void PlainModel::ErnieState::emit_head_t1() {
    const int64_t N = d.hidden;
    k::f32_gemv_fp32_mmvf(hs, head_fn, hmix, HC * N, HC, cs);
    k::ernie5_5_hc_head(hs, hmix, head_scale, head_base, eps, eps, y, N, 1, cs);
    rms(y, out_norm, x, N, 1);
    mv(lm_head, x, N, logits, d.vocab, 1);
    k::ernie5_5_multimax(logits, d.vocab, mm_ranges, mm_ts, cs);
}

// ---- Fast Decode MoE (Track H Steps 2, 3, 5 + Shared GGUF IQ / CPU ExpertPool / Multi-GPU Helper / MXFP4) ----

void PlainModel::ErnieState::run_moe_decode(int l, ErnieStageProfile& sp, bool& decode_h_ring_busy) {
    ErnieLayer& L = layers[static_cast<size_t>(l)];
    const int64_t N = d.hidden;
    const int64_t ml = l - 1;
    const int64_t E = d.experts;
    const int64_t LT = d.latent;
    const int64_t K = 10;
    const uint64_t gen = decode_gen.load(std::memory_order_relaxed);
    const auto tm0 = Clock::now();

    const bool can_zero_copy_dram =
        !L.experts_mxfp4 && kernels_read_host && dram_tier.pinned && dram_tier.n_slots >= total_experts &&
        helpers.empty() && pcie_frac < 0.0 && vram_tier.free_in_layer(ml) == 0;
    const bool can_cpu_overlap =
        !L.experts_mxfp4 && use_cpu_pool && cpu_pool && dram_tier.n_slots > 0 && pcie_frac < 0.0 &&
        ev_lat_cpu != nullptr && h_cpu_accum_pin != nullptr && vram_tier.free_in_layer(ml) == 0;
    const bool zero_sync = can_zero_copy_dram && d_exp_ptrs != nullptr && dump_dir.empty() &&
                           static_cast<size_t>(ml) < layer_gpu_readable.size() &&
                           layer_gpu_readable[static_cast<size_t>(ml)] == E;

    // Launch router FIRST so host route copy (when needed) overlaps fc1 + shared expert on GPU!
    mv(L.router, x, N, rlog, 2 * E, 1);
    k::ernie5_5_router(rlog, L.r_bias, L.r_scale, 1, static_cast<int>(E), static_cast<int>(K), d_rid, rw, cs);
    if (!zero_sync) {
        if (!gpu::copy_async(h_route_id, d_rid, static_cast<size_t>(K) * 4, cs, "ernie5_5 rid") ||
            !gpu::copy_async(h_route_w, rw, static_cast<size_t>(K) * 4, cs, "ernie5_5 rw") ||
            !gpu::event_record(ev_route, cs))
            throw std::runtime_error(std::string("ernie5_5 route copy: ") + gpu::last_error());
    } else if (profile) {
        sync_for_prof();
        sp.moe_router_ms += ms_since(tm0);
    }

    // Run fc1 + Q8_1 (and async lat D2H for CPU ExpertPool overlap) BEFORE shared expert so h_lat_cpu lands in host
    // RAM while the GPU executes shared expert + VRAM hits in parallel!
    const auto tsh0 = Clock::now();
    mv(L.fc1, x, N, lat, LT, 1);
    bool lat_cpu_queued = false;
    if (L.experts_mxfp4 && act_fp8) {
        k::ernie5_5_fp8_act_quant_f32(lat, x_pack, 1, LT, cs);
    } else if (!L.experts_mxfp4) {
        k::quantize_q8_1(lat, d_q8_1, LT, 1, k::Q81Rule::Decode, cs);
        if (!zero_sync && can_cpu_overlap) {
            if (gpu::copy_async(h_lat_cpu, lat, static_cast<size_t>(LT) * 4, cs, "ernie5_5 lat cpu") &&
                gpu::event_record(ev_lat_cpu, cs)) {
                lat_cpu_queued = true;
            }
        }
    }

    emit_moe_shared_t1(l);

    if (zero_sync) {
        if (profile) {
            sync_for_prof();
            sp.moe_shared_ms += ms_since(tsh0);
        }
        flush_layer_exp_ptrs(ml);
        const auto thits0 = Clock::now();
        k::ernie5_5_gather_exp_ptrs(d_rid, d_exp_ptrs + ml * E, d_grp_ptr, static_cast<int>(K), cs);
        k::native_expert_grouped(L.dev_fmt, d_grp_ptr, d_grp_start_t1, d_grp_cnt_k, d_grp_dst_t1, d_grp_tok_t1,
                                 static_cast<int>(K), static_cast<int>(K), d_q8_1, d_exp_scratch, d_grp_out, cs);
        k::native_moe_combine(d_grp_out, rw, nullptr, r, LT, static_cast<int>(K), cs);
        sp.zero_sync_experts += K;
        sp.vram_hits += K;
        stat_hits += K;
        if (profile) {
            sync_for_prof();
            sp.moe_hits_ms += ms_since(thits0);
        }
        const auto ttail0 = Clock::now();
        emit_moe_tail_t1(l);
        if (profile) {
            sync_for_prof();
            sp.moe_tail_ms += ms_since(ttail0);
            sp.moe_ms += ms_since(tm0);
        }
        return;
    }

    // Queue async lookahead D2H right after shared expert on cs (no host sync here so router wait & VRAM hits start
    // immediately without stalling for shared expert completion!).
    if (lookahead_enabled && ml + 1 < static_cast<int64_t>(layers.size()) - 1) {
        queue_lookahead(ml, gen, y, shared);
    }

    if (!gpu::event_sync(ev_route))
        throw std::runtime_error(std::string("ernie5_5 route sync: ") + gpu::last_error());
    if (profile) {
        sp.moe_router_ms += ms_since(tm0);
        const auto ts0 = Clock::now();
        sync_for_prof();
        sp.moe_shared_ms += ms_since(ts0);
    }

    run_moe_decode_dynamic_body(l, lat_cpu_queued, /*lat_cpu_ready_at_route=*/false, sp, decode_h_ring_busy, nullptr);

    const auto ttail0 = Clock::now();
    emit_moe_tail_t1(l);
    if (profile) {
        sync_for_prof();
        sp.moe_tail_ms += ms_since(ttail0);
        sp.moe_ms += ms_since(tm0);
    }
}

void PlainModel::ErnieState::run_moe_decode_dynamic_body(int l, bool lat_cpu_queued, bool lat_cpu_ready_at_route,
                                                         ErnieStageProfile& sp, bool& decode_h_ring_busy,
                                                         double* ssd_wait_ms_out) {
    ErnieLayer& L = layers[static_cast<size_t>(l)];
    const int64_t ml = l - 1;
    const int64_t E = d.experts;
    const int64_t LT = d.latent;
    const int64_t IF = d.expert_ffn;
    const int64_t K = 10;
    const uint64_t gen = decode_gen.load(std::memory_order_relaxed);
    const float* x_lat_in = (L.experts_mxfp4 && act_fp8) ? x_pack : lat;
    const bool can_zero_copy_dram =
        !L.experts_mxfp4 && kernels_read_host && dram_tier.pinned && dram_tier.n_slots >= total_experts &&
        helpers.empty() && pcie_frac < 0.0 && vram_tier.free_in_layer(ml) == 0;
    const bool can_cpu_overlap =
        !L.experts_mxfp4 && use_cpu_pool && cpu_pool && dram_tier.n_slots > 0 && pcie_frac < 0.0 &&
        ev_lat_cpu != nullptr && h_cpu_accum_pin != nullptr && vram_tier.free_in_layer(ml) == 0;

    h_rid.resize(static_cast<size_t>(K));
    h_rw.resize(static_cast<size_t>(K));
    std::memcpy(h_rid.data(), h_route_id, static_cast<size_t>(K) * 4);
    std::memcpy(h_rw.data(), h_route_w, static_cast<size_t>(K) * 4);

    // Update routing frequencies for IdlePreloader (Step 5b)
    for (int j = 0; j < K; ++j) {
        const int32_t e = h_rid[static_cast<size_t>(j)];
        if (e < 0 || e >= E) throw std::runtime_error("ernie5_5 router: expert " + std::to_string(e));
        const size_t fidx = static_cast<size_t>(ml * E + e);
        if (fidx < expert_freq.size()) expert_freq[fidx].fetch_add(1, std::memory_order_relaxed);
    }

    // Partition routed experts into: Tier-1 VRAM hits, Multi-GPU Helper hits, DRAM hits (CPU ExpertPool / zero-copy),
    // and cold misses.
    uint64_t hit_ptrs[16] = {};
    float hit_w[16] = {};
    int32_t pinned_exps[16] = {};
    int n_hits = 0, n_vram_hits = 0, n_misses = 0;
    int32_t miss_e[16] = {};
    float miss_w[16] = {};
    struct HelperPick {
        size_t h_idx = 0;
        int32_t e = -1;
        float w = 0.0f;
    };
    struct DramPick {
        int32_t e = -1;
        const uint8_t* ptr = nullptr;
        float w = 0.0f;
    };
    std::vector<HelperPick> helper_picks;
    DramPick dram_picks[16] = {};
    int n_dram_picks = 0;

    for (int j = 0; j < K; ++j) {
        const int32_t e = h_rid[static_cast<size_t>(j)];
        pinned_exps[j] = e;
        const int32_t vs = vram_tier.lookup(ml, e);
        if (vs >= 0) {
            hit_ptrs[n_hits] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(vram_tier.ptr(vs)));
            hit_w[n_hits] = h_rw[static_cast<size_t>(j)];
            ++n_hits;
            ++n_vram_hits;
            ++sp.vram_hits;
            ++stat_hits;
        } else {
            bool on_helper = false;
            if (!L.experts_mxfp4 && !helpers.empty()) {
                for (size_t hi = 0; hi < helpers.size(); ++hi) {
                    if (helpers[hi] && helpers[hi]->holds(ml, e)) {
                        helper_picks.push_back({hi, e, h_rw[static_cast<size_t>(j)]});
                        on_helper = true;
                        ++sp.helper_experts;
                        ++stat_offloaded;
                        break;
                    }
                }
            }
            if (!on_helper) {
                uint8_t* dp = (can_zero_copy_dram || can_cpu_overlap)
                                  ? dram_tier.lookup_ptr(static_cast<int32_t>(ml * E + e))
                                  : nullptr;
                if (dp != nullptr) {
                    dram_picks[n_dram_picks++] = {e, dp, h_rw[static_cast<size_t>(j)]};
                } else {
                    miss_e[n_misses] = e;
                    miss_w[n_misses] = h_rw[static_cast<size_t>(j)];
                    ++n_misses;
                    ++stat_misses;
                }
            }
        }
    }

    // Split DRAM hits between CPU ExpertPool (overlapped behind GPU shared + VRAM hits) and GPU zero-copy host USM.
    // Only dispatch to CPU when DRAM won't evict (dram_tier.n_slots >= total_experts) or there are no SSD misses in
    // this layer that could reserve/evict a DRAM slot concurrently.
    const bool dram_ptr_safe = (dram_tier.n_slots >= total_experts) || (n_misses == 0);
    const int cpu_cap = (can_cpu_overlap && lat_cpu_queued && dram_ptr_safe) ? (n_vram_hits > 0 ? 3 : 6) : 0;
    DramPick cpu_dram[16] = {};
    int n_cpu_dram = 0;
    for (int di = 0; di < n_dram_picks; ++di) {
        if (n_cpu_dram < cpu_cap) {
            cpu_dram[n_cpu_dram++] = dram_picks[di];
            ++sp.dram_hits;
            ++stat_ram_reads;
            ++stat_misses;
        } else if (can_zero_copy_dram && dram_ptr_safe) {
            hit_ptrs[n_hits] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dram_picks[di].ptr));
            hit_w[n_hits] = dram_picks[di].w;
            ++n_hits;
            ++sp.dram_hits;
            ++stat_ram_reads;
            ++stat_misses;
        } else {
            miss_e[n_misses] = dram_picks[di].e;
            miss_w[n_misses] = dram_picks[di].w;
            ++n_misses;
            ++stat_misses;
        }
    }

    auto run_gguf_gpu_batch = [&](const uint64_t* ptrs, const float* ws, int cnt, bool accum_r) {
        if (cnt <= 0 || cnt > 15) return;
        int stage_slot = 0;
        GrpStageSlot& st = acquire_grp_stage(stage_slot);
        for (int i = 0; i < cnt; ++i) {
            st.ptrs[i] = static_cast<unsigned long long>(ptrs[i]);
            st.ws[i] = ws[i];
        }
        st.cnt = cnt;
        if (!gpu::copy_async(d_grp_ptr, st.ptrs, static_cast<size_t>(cnt) * sizeof(unsigned long long), cs) ||
            !gpu::copy_async(d_grp_cnt, &st.cnt, sizeof(int32_t), cs) ||
            !gpu::copy_async(d_tok_w, st.ws, static_cast<size_t>(cnt) * sizeof(float), cs))
            throw std::runtime_error(std::string("ernie5_5 decode grp copy: ") + gpu::last_error());
        release_grp_stage(stage_slot);
        k::native_expert_grouped(L.dev_fmt, d_grp_ptr, d_grp_start_t1, d_grp_cnt, d_grp_dst_t1, d_grp_tok_t1, cnt, cnt,
                                 d_q8_1, d_exp_scratch, d_grp_out, cs);
        if (!accum_r) {
            k::native_moe_combine(d_grp_out, d_tok_w, nullptr, r, LT, cnt, cs);
        } else {
            k::native_moe_combine(d_grp_out, d_tok_w, nullptr, ys, LT, cnt, cs);
            k::add_inplace(r, ys, LT, cs);
        }
    };

    // 1) Launch Tier-1 VRAM hits (+ overflow zero-copy DRAM hits) immediately on `cs`!
    bool r_has_data = false;
    const auto thits0 = Clock::now();
    if (n_hits > 0) {
        if (L.experts_mxfp4) {
            k::ernie5_5_mxfp4_moe_decode(x_lat_in, hit_ptrs, hit_w, n_hits, IF, LT, mx_cb, mx_sb, situ_beta,
                                         situ_linear_beta, h_moe_dec, r, false, cs, act_fp8);
        } else {
            run_gguf_gpu_batch(hit_ptrs, hit_w, n_hits, false);
        }
        r_has_data = true;
    }

    // 1b) Execute CPU-overlapped DRAM hits in parallel while the GPU runs shared expert + VRAM hits!
    if (n_cpu_dram > 0) {
        if (!lat_cpu_ready_at_route && !gpu::event_sync(ev_lat_cpu))
            throw std::runtime_error(std::string("ernie5_5 lat cpu sync: ") + gpu::last_error());
        k::cpu::NativeAct nact{};
        k::cpu::native_quant_act(L.cpu_fmt, h_lat_cpu, nact.bytes);
        k::cpu::ExpertJobMulti jobs[16]{};
        for (int ci = 0; ci < n_cpu_dram; ++ci) {
            jobs[ci].blob = cpu_dram[ci].ptr;
            jobs[ci].nt = 1;
            jobs[ci].nact[0] = nact.bytes;
            jobs[ci].out[0] = h_cpu_out + static_cast<size_t>(ci) * static_cast<size_t>(LT);
        }
        cpu_pool->run_split_multi_native(L.cpu_fmt, jobs, n_cpu_dram);
        sp.cpu_experts += n_cpu_dram;
        stat_offloaded += n_cpu_dram;
        std::memset(h_cpu_accum_pin, 0, static_cast<size_t>(LT) * sizeof(float));
        for (int ci = 0; ci < n_cpu_dram; ++ci) {
            const float w = cpu_dram[ci].w;
            const float* row = h_cpu_out + static_cast<size_t>(ci) * static_cast<size_t>(LT);
            for (int64_t d_i = 0; d_i < LT; ++d_i) h_cpu_accum_pin[d_i] += w * row[d_i];
        }
        if (!r_has_data) {
            if (!gpu::copy_async(r, h_cpu_accum_pin, static_cast<size_t>(LT) * 4, cs, "ernie5_5 cpu dram r"))
                throw std::runtime_error(std::string("ernie5_5 cpu dram copy: ") + gpu::last_error());
            r_has_data = true;
        } else {
            if (!gpu::copy_async(ys, h_cpu_accum_pin, static_cast<size_t>(LT) * 4, cs, "ernie5_5 cpu dram ys"))
                throw std::runtime_error(std::string("ernie5_5 cpu dram copy: ") + gpu::last_error());
            k::add_inplace(r, ys, LT, cs);
        }
    }
    if (profile && (n_hits > 0 || n_cpu_dram > 0)) {
        sync_for_prof();
        sp.moe_hits_ms += ms_since(thits0);
    }

    // 2) Dispatch Multi-GPU helper experts (if any) on helper GPU streams while misses stage!
    std::vector<float> helper_accum;
    if (!helper_picks.empty()) {
        download(h_lat_cpu, lat, static_cast<size_t>(LT) * 4);
        helper_accum.assign(static_cast<size_t>(LT), 0.0f);
        for (const auto& hp : helper_picks) {
            ErnieHelperGpu& H = *helpers[hp.h_idx];
            const int32_t hslot = H.exp_to_slot[static_cast<size_t>(ml * E + hp.e)];
            const OnDevice on(H.device);
            *H.h_ptr = static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(H.cache.device_slot(hslot)));
            std::memcpy(H.h_x, h_lat_cpu, static_cast<size_t>(LT) * 4);
            gpu::copy_async(H.d_x, H.h_x, static_cast<size_t>(LT) * 4, H.stream);
            k::quantize_q8_1(H.d_x, H.d_q8, LT, 1, k::Q81Rule::Decode, H.stream);
            gpu::copy_async(H.d_ptr, H.h_ptr, sizeof(unsigned long long), H.stream);
            k::native_expert_grouped(L.dev_fmt, H.d_ptr, H.d_start, H.d_count, H.d_dst, H.d_tok, 1, 1, H.d_q8,
                                     H.d_scratch, H.d_out, H.stream);
            gpu::copy_async(H.h_out, H.d_out, static_cast<size_t>(LT) * 4, H.stream);
            gpu::stream_sync(H.stream);
            ++H.computed;
            for (int64_t i = 0; i < LT; ++i) helper_accum[static_cast<size_t>(i)] += hp.w * H.h_out[i];
        }
    }

    // 3) Process misses through Track H Step 2 (TwoPriorityExpertScheduler) + Step 5 (VramCopybackQueue) +
    //    shared CPU ExpertPool (for GGUF IQ experts when CPU pool is enabled and expert stays in host RAM).
    if (n_misses > 0) {
        const auto tio0 = Clock::now();
        const int dram_base_ring = static_cast<int>(dram_tier.n_slots);
        // Optional CPU ExpertPool dispatch for GGUF IQ misses that won't be promoted to VRAM (or when pcie_frac == 0).
        std::vector<uint8_t> is_cpu_miss(static_cast<size_t>(n_misses), 0);
        if (!L.experts_mxfp4 && use_cpu_pool && cpu_pool && vram_tier.n_slots == 0 && pcie_frac == 0.0) {
            std::fill(is_cpu_miss.begin(), is_cpu_miss.end(), 1);
        } else if (!L.experts_mxfp4 && use_cpu_pool && cpu_pool && pcie_frac >= 0.0 && pcie_frac < 1.0) {
            const int n_gpu = static_cast<int>(std::lround(pcie_frac * static_cast<double>(n_misses)));
            for (int i = n_gpu; i < n_misses; ++i) is_cpu_miss[static_cast<size_t>(i)] = 1;
        }

        std::vector<float> cpu_accum;
        bool cpu_act_ready = false;
        k::cpu::NativeAct nact{};

        struct StagedMiss {
            int orig_i = 0;
            int32_t e = -1;
            float w = 0.0f;
            int32_t vram_slot = -1;
            uint8_t* dst_dev = nullptr;
            const uint8_t* host_ptr = nullptr;
            int sched_slot = -1;
            bool wait_sched = false;
            bool in_dram = false;
            bool run_cpu = false;
        };

        // Process misses in chunks of at most RING so SSD demand reads never wrap/overwrite an active h_ring slot.
        for (int chunk_lo = 0; chunk_lo < n_misses; chunk_lo += RING) {
            const int chunk_hi = std::min(n_misses, chunk_lo + RING);
            const int chunk_n = chunk_hi - chunk_lo;
            if (decode_h_ring_busy) {
                if (!gpu::event_sync(ev_decode_miss))
                    throw std::runtime_error("ernie5_5: decode miss sync failed");
                decode_h_ring_busy = false;
            }

            std::vector<int> chunk_cpu_idx, chunk_gpu_idx;
            std::vector<StagedMiss> staged(static_cast<size_t>(chunk_n));
            int ring_cursor = 0;

            for (int ci = 0; ci < chunk_n; ++ci) {
                const int i = chunk_lo + ci;
                auto& sm = staged[static_cast<size_t>(ci)];
                sm.orig_i = i;
                sm.e = miss_e[i];
                sm.w = miss_w[i];
                sm.run_cpu = is_cpu_miss[static_cast<size_t>(i)] != 0;
                if (sm.run_cpu) chunk_cpu_idx.push_back(ci);
                else chunk_gpu_idx.push_back(ci);
                const int32_t key = static_cast<int32_t>(ml * E + sm.e);

                if (!sm.run_cpu) {
                    int32_t evicted_e = -1;
                    const int32_t vs = vram_tier.admit_lru(ml, sm.e, pinned_exps, static_cast<int>(K), evicted_e);
                    if (vs >= 0) {
                        sm.vram_slot = vs;
                        sm.dst_dev = vram_tier.ptr(vs);
                        ++stat_swaps;
                        // Step 5a: bidirectional copyback of evicted hot expert to DramCache before H2D overwrites!
                        if (evicted_e >= 0) schedule_copyback(ml, evicted_e, sm.dst_dev);
                    }
                }

                // Check Tier 2 DramCache first; if a prefetch for `key` is still unstarted in q_prefetch_,
                // enqueue_demand() below promotes it cleanly onto a bound slot/buffer (avoiding unbound dst=null).
                uint8_t* dp = dram_tier.lookup_ptr(key);
                if (dp != nullptr) {
                    sm.host_ptr = dp;
                    sm.in_dram = true;
                    ++sp.dram_hits;
                    ++stat_ram_reads;
                    continue;
                }
                // Check OS page cache hit accounting when DramCache is disabled
                const auto& X = L.experts[static_cast<size_t>(sm.e)];
                const uint8_t* probe_ptr = L.experts_mxfp4 ? X.mx_codes[0] : X.mmap_ptr[0];
                const bool in_pc = !drop_os_cache && dram_tier.n_slots == 0 && expert_in_os_page_cache(probe_ptr);
                if (in_pc) {
                    ++sp.dram_hits;
                    ++stat_ram_reads;
                } else {
                    ++sp.ssd_misses;
                    ++stat_file_reads;
                    stat_file_bytes += L.blob_bytes;
                }

                // Try to allocate a DramCache slot when not promoted to VRAM (or always for CPU misses)
                int32_t dslot = -1;
                uint8_t* dst_host = nullptr;
                if ((sm.vram_slot < 0 || sm.run_cpu) && dram_tier.n_slots > 0) {
                    dst_host = dram_tier.reserve_slot(key, ml, true, false, dslot);
                }
                if (dst_host && dslot >= 0) {
                    sm.sched_slot = dslot;
                    sm.host_ptr = dst_host;
                    sm.in_dram = true;
                } else {
                    const int ridx = ring_cursor++;
                    sm.sched_slot = dram_base_ring + ridx;
                    dst_host = h_ring[ridx];
                    sm.host_ptr = dst_host;
                }
                // Enqueue high-priority demand read (Step 2: atomically resets sm.sched_slot readiness and promotes
                // any matching queued prefetch without slot-mismatch races).
                StreamExpertReq req = build_expert_req(ml, sm.e, gen, sm.sched_slot, dst_host);
                ssd_sched.enqueue_demand(req);
                sm.wait_sched = true;
            }

            // Wait for scheduled demand reads and execute CPU ExpertPool.
            if (!chunk_cpu_idx.empty()) {
                if (!cpu_act_ready) {
                    if (helper_picks.empty()) download(h_lat_cpu, lat, static_cast<size_t>(LT) * 4);
                    cpu_accum.assign(static_cast<size_t>(LT), 0.0f);
                    k::cpu::native_quant_act(L.cpu_fmt, h_lat_cpu, nact.bytes);
                    cpu_act_ready = true;
                }
                std::vector<k::cpu::ExpertJobMulti> jobs;
                std::vector<float> weights_cpu;
                jobs.reserve(chunk_cpu_idx.size());
                weights_cpu.reserve(chunk_cpu_idx.size());
                for (size_t ci = 0; ci < chunk_cpu_idx.size(); ++ci) {
                    auto& sm = staged[static_cast<size_t>(chunk_cpu_idx[ci])];
                    if (sm.wait_sched) {
                        const SlotProjState* stp = ssd_sched.slot_state(sm.sched_slot);
                        if (stp) {
                            const auto tw0 = Clock::now();
                            const bool ok = stp->wait_all();
                            if (ssd_wait_ms_out) *ssd_wait_ms_out += ms_since(tw0);
                            if (!ok) throw std::runtime_error("ernie5_5: SSD demand read failed for CPU expert");
                        }
                    }
                    k::cpu::ExpertJobMulti j{};
                    j.blob = sm.host_ptr;
                    j.nt = 1;
                    j.nact[0] = nact.bytes;
                    j.out[0] = h_cpu_out + ci * static_cast<size_t>(LT);
                    jobs.push_back(j);
                    weights_cpu.push_back(sm.w);
                }
                cpu_pool->run_split_multi_native(L.cpu_fmt, jobs.data(), static_cast<int>(jobs.size()));
                sp.cpu_experts += static_cast<int64_t>(jobs.size());
                stat_offloaded += static_cast<int64_t>(jobs.size());
                for (size_t ci = 0; ci < jobs.size(); ++ci) {
                    const float w = weights_cpu[ci];
                    const float* row = h_cpu_out + ci * static_cast<size_t>(LT);
                    for (int64_t d_i = 0; d_i < LT; ++d_i) cpu_accum[static_cast<size_t>(d_i)] += w * row[d_i];
                }
            }

            // GPU misses: copy into VRAM (using pinned DramCache directly, dedicated h_dram_stage for unpinned
            // DramCache, or h_ring for SSD reads) in batches bounded by D_RING / RING.
            if (!chunk_gpu_idx.empty()) {
                size_t pos_g = 0;
                while (pos_g < chunk_gpu_idx.size()) {
                    uint64_t b_ptrs[RING] = {};
                    float b_w[RING] = {};
                    int bn = 0;
                    int temp_used = 0;
                    while (pos_g < chunk_gpu_idx.size() && bn < RING) {
                        auto& sm = staged[static_cast<size_t>(chunk_gpu_idx[pos_g])];
                        if (sm.vram_slot < 0 && temp_used >= D_RING) break;
                        if (sm.wait_sched) {
                            const SlotProjState* stp = ssd_sched.slot_state(sm.sched_slot);
                            if (stp) {
                                const auto tw0 = Clock::now();
                                const bool ok = stp->wait_all();
                                if (ssd_wait_ms_out) *ssd_wait_ms_out += ms_since(tw0);
                                if (!ok) throw std::runtime_error("ernie5_5: SSD demand read failed");
                            }
                        }
                        const uint8_t* src_pin = sm.host_ptr;
                        if (sm.in_dram && !dram_tier.pinned) {
                            std::memcpy(h_dram_stage[bn], sm.host_ptr, L.blob_bytes);
                            src_pin = h_dram_stage[bn];
                        }
                        uint8_t* dst_dev = sm.vram_slot >= 0 ? sm.dst_dev : d_ring[temp_used++];
                        if (!gpu::copy_async(dst_dev, src_pin, L.blob_bytes, copy_s, "ernie5_5 expert"))
                            throw std::runtime_error(std::string("ernie5_5 expert copy: ") + gpu::last_error());
                        b_ptrs[bn] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dst_dev));
                        b_w[bn] = sm.w;
                        ++bn;
                        ++pos_g;
                    }
                    if (!gpu::event_record(ev_decode_miss, copy_s) || !gpu::stream_wait_event(cs, ev_decode_miss))
                        throw std::runtime_error(std::string("ernie5_5 expert sync: ") + gpu::last_error());
                    bool copy_synced = false;
                    if (profile) {
                        if (!gpu::event_sync(ev_decode_miss))
                            throw std::runtime_error("ernie5_5 decode miss sync");
                        sp.moe_io_ms += ms_since(tio0);
                        copy_synced = true;
                    }
                    const auto tmc0 = Clock::now();
                    if (L.experts_mxfp4) {
                        k::ernie5_5_mxfp4_moe_decode(x_lat_in, b_ptrs, b_w, bn, IF, LT, mx_cb, mx_sb, situ_beta,
                                                     situ_linear_beta, h_moe_dec, r, r_has_data, cs, act_fp8);
                    } else {
                        run_gguf_gpu_batch(b_ptrs, b_w, bn, r_has_data);
                    }
                    r_has_data = true;
                    if (profile) {
                        sync_for_prof();
                        sp.moe_miss_comp_ms += ms_since(tmc0);
                    }
                    if (temp_used > 0) {
                        if (!gpu::stream_sync(cs)) throw std::runtime_error("ernie5_5 ring sync");
                        copy_synced = true;
                    }
                    if ((pos_g < chunk_gpu_idx.size() || chunk_hi < n_misses) && !copy_synced) {
                        if (!gpu::event_sync(ev_decode_miss))
                            throw std::runtime_error("ernie5_5 decode miss sync");
                        copy_synced = true;
                    }
                    decode_h_ring_busy = !copy_synced;
                }
            }
        }

        // Fold CPU + Multi-GPU helper partial sums into `r`
        if (!cpu_accum.empty() || !helper_accum.empty()) {
            std::vector<float> comb_host(static_cast<size_t>(LT), 0.0f);
            if (!cpu_accum.empty())
                for (int64_t i = 0; i < LT; ++i) comb_host[static_cast<size_t>(i)] += cpu_accum[static_cast<size_t>(i)];
            if (!helper_accum.empty())
                for (int64_t i = 0; i < LT; ++i) comb_host[static_cast<size_t>(i)] += helper_accum[static_cast<size_t>(i)];
            if (!r_has_data) {
                upload(r, comb_host.data(), static_cast<size_t>(LT) * 4);
                r_has_data = true;
            } else {
                upload(ys, comb_host.data(), static_cast<size_t>(LT) * 4);
                k::add_inplace(r, ys, LT, cs);
            }
        }
    } else if (!helper_accum.empty()) {
        if (!r_has_data) {
            upload(r, helper_accum.data(), static_cast<size_t>(LT) * 4);
            r_has_data = true;
        } else {
            upload(ys, helper_accum.data(), static_cast<size_t>(LT) * 4);
            k::add_inplace(r, ys, LT, cs);
        }
    }

    if (!r_has_data) gpu::memset_async(r, 0, static_cast<size_t>(LT) * 4, cs);

    if (n_misses > 0) refresh_layer_exp_ptrs(ml);

    // Step 2: drop stale prefetches for layers <= ml on this decode generation, and flush queued lookahead for ml+1/2.
    ssd_sched.drop_stale(ml + 1, gen);
    if (la_pending) flush_lookahead();
}

// ---- Forward Window (T = 1..max_t, supports prompt chunks, decode, and multi-token spec verify) --------------

void PlainModel::ErnieState::save_hca_rollback() {
    const size_t nl = layers.size();
    rollback_hca.resize(nl);
    const size_t wr_bytes = static_cast<size_t>(WINDOW) * hca_row_bytes();
    for (size_t l = 0; l < nl; ++l) {
        const ErnieLayer& L = layers[l];
        if (L.dsa) continue;
        auto& rb = rollback_hca[l];
        rb.tail_len = L.tail_len;
        rb.win_ring.resize(wr_bytes);
        download(rb.win_ring.data(), L.win_ring, wr_bytes);
        const size_t tb = static_cast<size_t>(L.tail_len) * static_cast<size_t>(d.head_dim);
        rb.tail_kv.resize(tb);
        rb.tail_score.resize(tb);
        if (tb > 0) {
            download(rb.tail_kv.data(), L.tail_kv, tb * 4);
            download(rb.tail_score.data(), L.tail_score, tb * 4);
        }
    }
}

void PlainModel::ErnieState::restore_hca_rollback(int64_t pos) {
    const size_t wr_bytes = static_cast<size_t>(WINDOW) * hca_row_bytes();
    for (size_t l = 0; l < layers.size() && l < rollback_hca.size(); ++l) {
        ErnieLayer& L = layers[l];
        if (L.dsa) continue;
        const auto& rb = rollback_hca[l];
        L.tail_len = rb.tail_len;
        if (rb.win_ring.size() == wr_bytes) upload(L.win_ring, rb.win_ring.data(), wr_bytes);
        if (!rb.tail_kv.empty()) {
            upload(L.tail_kv, rb.tail_kv.data(), rb.tail_kv.size() * 4);
            upload(L.tail_score, rb.tail_score.data(), rb.tail_score.size() * 4);
        }
    }
    cur_pos = pos;
}

void PlainModel::ErnieState::save_hca_rollback_fast(int64_t pos0, int T) {
    // Fast GPU-side HCA ring backup for speculative verification (T <= 16): copies only the T ring rows that
    // forward_window will overwrite (~9 KB/layer on GPU vs 31.7 MB host D2H).  Falls back to full rollback only
    // on the ~1/8 windows where tail_len + T crosses the RATIO (128) compression boundary.
    hca_rb_pos0 = pos0;
    hca_rb_T = T;
    hca_rb_crossed_ratio = false;
    const size_t nl = layers.size();
    hca_rb_tail_len.resize(nl, 0);
    int n_hca = 0;
    for (size_t l = 0; l < nl; ++l) {
        if (layers[l].dsa) continue;
        hca_rb_tail_len[l] = layers[l].tail_len;
        if (layers[l].tail_len + T >= RATIO) hca_rb_crossed_ratio = true;
        ++n_hca;
    }
    if (hca_rb_crossed_ratio || T > 16) {
        save_hca_rollback();
        return;
    }
    const size_t rb = hca_row_bytes();
    if (T > hca_rb_cap && n_hca > 0) {
        hca_rb_cap = std::max(T, 16);
        d_hca_rb_ring = static_cast<uint8_t*>(
            dev_bytes(static_cast<size_t>(n_hca) * static_cast<size_t>(hca_rb_cap) * rb, &scratch_bytes));
    }
    int hi = 0;
    for (size_t l = 0; l < nl; ++l) {
        const ErnieLayer& L = layers[l];
        if (L.dsa) continue;
        uint8_t* dst_base = d_hca_rb_ring + static_cast<size_t>(hi) * static_cast<size_t>(hca_rb_cap) * rb;
        const uint8_t* ring = static_cast<const uint8_t*>(L.win_ring);
        const int64_t r0 = pos0 % WINDOW;
        const int64_t first_n = std::min<int64_t>(T, WINDOW - r0);
        gpu::copy_async(dst_base, ring + static_cast<size_t>(r0) * rb, static_cast<size_t>(first_n) * rb, cs);
        if (first_n < T) {
            gpu::copy_async(dst_base + static_cast<size_t>(first_n) * rb, ring,
                            static_cast<size_t>(T - first_n) * rb, cs);
        }
        ++hi;
    }
}

bool PlainModel::ErnieState::restore_hca_rollback_fast(int64_t pos0, int T, int accepted) {
    if (hca_rb_crossed_ratio || T > 16) {
        restore_hca_rollback(pos0);
        return false;   // caller must replay accepted + 1 tokens
    }
    // Positions [pos0, pos0 + accepted] already wrote exact KV/tail rows in win_ring and tail_kv/tail_score.
    // Restore only the rejected suffix [pos0 + accepted + 1, pos0 + T) on GPU and rewind tail_len!
    const int keep = accepted + 1;
    const int rej = T - keep;
    const size_t rb = hca_row_bytes();
    int hi = 0;
    for (size_t l = 0; l < layers.size(); ++l) {
        ErnieLayer& L = layers[l];
        if (L.dsa) continue;
        if (rej > 0) {
            const uint8_t* src_base =
                d_hca_rb_ring + (static_cast<size_t>(hi) * static_cast<size_t>(hca_rb_cap) + static_cast<size_t>(keep)) * rb;
            uint8_t* ring = static_cast<uint8_t*>(L.win_ring);
            const int64_t r0 = (pos0 + keep) % WINDOW;
            const int64_t first_n = std::min<int64_t>(rej, WINDOW - r0);
            gpu::copy_async(ring + static_cast<size_t>(r0) * rb, src_base, static_cast<size_t>(first_n) * rb, cs);
            if (first_n < rej) {
                gpu::copy_async(ring, src_base + static_cast<size_t>(first_n) * rb,
                                static_cast<size_t>(rej - first_n) * rb, cs);
            }
        }
        L.tail_len = hca_rb_tail_len[l] + keep;
        ++hi;
    }
    cur_pos = pos0 + keep;
    return true;   // exact KV state restored in place, zero replay needed
}

bool PlainModel::ErnieState::forward_window(const int32_t* tokens, int T, int64_t pos, bool want_all_logits,
                                            int32_t* out_toks, float* out_logits, std::string& err) {
    try {
        if (T < 1 || T > max_t || pos < 0 || pos + T > max_cells) {
            err = "ernie5_5: window [" + std::to_string(pos) + ", " + std::to_string(pos + T) + ") outside " +
                  std::to_string(max_cells);
            return false;
        }
        idle_preloader.notify_active();
        struct IdleGuard {
            IdlePreloader& p;
            ~IdleGuard() { p.notify_idle(); }
        } idle_guard{idle_preloader};

        const int64_t N = d.hidden;
        const bool dump = !dump_dir.empty();
        const bool is_decode = (T == 1 && pos > 0);
        if (is_decode) decode_gen.fetch_add(1, std::memory_order_relaxed);
        ErnieStageProfile& sp = is_decode ? prof_decode : prof_prefill;
        const auto t_step0 = Clock::now();

        if (pos == 0) {
            for (auto& L : layers) L.tail_len = 0;
        }

        embed_lookup(tokens, T, h_emb);
        if (!gpu::copy_async(x, h_emb, static_cast<size_t>(T * N) * 4, cs, "ernie5_5 embed"))
            throw std::runtime_error(std::string("ernie5_5 embed: ") + gpu::last_error());
        sync_for_prof();
        if (profile) sp.embed_ms += ms_since(t_step0);
        const auto t_steps = profile ? Clock::now() : Clock::time_point{};
        const int64_t win_c_first = pos / RATIO;
        const int64_t win_c_blocks = (pos % RATIO + T) / RATIO;
        const bool device_steps = !is_decode && prefill::other_prefill_opt();
        if (device_steps) {
            k::ernie5_5_prompt_steps(pos, T, WINDOW, TOPK, RATIO, d_steps, d_pos, d_bpos, cs);
        } else {
            int32_t* hp = h_small;
            int32_t* hs_in = hp + T;
            int32_t* hb = hs_in + static_cast<int64_t>(T) * k::kStepCount;
            for (int t = 0; t < T; ++t) {
                hp[t] = static_cast<int32_t>(pos + t);
                hs_in[t * k::kStepCount + k::kStepPos] = hp[t];
            }
            for (int64_t b = 0; b < win_c_blocks; ++b) hb[b] = static_cast<int32_t>((win_c_first + b) * RATIO);
            gpu::copy_async(d_pos, hp, static_cast<size_t>(T) * 4, cs);
            gpu::copy_async(d_steps_in, hs_in, static_cast<size_t>(T * k::kStepCount) * 4, cs);
            if (win_c_blocks > 0) gpu::copy_async(d_bpos, hb, static_cast<size_t>(win_c_blocks) * 4, cs);
        }
        sync_for_prof();
        if (profile) sp.steps_ms += ms_since(t_steps);

        const int nl = static_cast<int>(layers.size());
        const int n_moe = std::max(0, nl - 1);
        const bool need_head = (out_toks != nullptr || out_logits != nullptr || dump);
        bool decode_h_ring_busy = false;

        // Static T=1 decode graph path (99.2% of decode tokens: all non-RATIO-boundary steps, with hardware-independent
        // StepForm auto-selection via XESTRATA_PLAIN_EAGER=0/1).
        const int expected_tail = static_cast<int>(pos % RATIO);
        bool hca_tail_ok = true;
        if (T == 1 && pos > 0 && ((pos + 1) % RATIO) != 0 && !dump && !profile && n_moe <= 64) {
            for (const auto& L : layers) {
                if (!L.dsa && L.tail_len != expected_tail) {
                    hca_tail_ok = false;
                    break;
                }
            }
        } else {
            hca_tail_ok = false;
        }
        const bool graph_eligible = hca_tail_ok;
        if (is_decode && graph_eligible)
            step_form.init_probe(cs, "ernie", false, (int64_t) layers.size(), N, (int64_t) kv_mode);
        bool ran_static_head = false;
        bool timing_this = false;
        bool did_graph_setup = false;
        double step_ssd_wait_ms = 0.0;
        const auto t_graph0 = Clock::now();

        if (graph_eligible && step_form.form() != 1) {
            if (cached_graph_epoch != graph_epoch()) {
                clear_decode_graphs();
                cached_graph_epoch = graph_epoch();
            }

            // Bucket DSA indexer score stride coarsely (4096, 16384, 65536, ... clamped to max_cells) so 1K/32K
            // decode never triggers mid-generation graph recaptures while extra WGs early-return in 1 check.
            const int64_t idx_need = std::max<int64_t>(1, pos + 1 - WINDOW);
            int64_t idx_cap = 4096;
            while (idx_cap < idx_need && idx_cap < max_cells) idx_cap <<= 2;
            idx_cap = std::min<int64_t>(idx_cap, max_cells);

            uint64_t zero_sync_mask = 0;
            uint64_t cpu_overlap_mask = 0;
            std::vector<int> dyn_layers;
            dyn_layers.reserve(static_cast<size_t>(n_moe));
            for (int l = 1; l < nl; ++l) {
                const int64_t ml = l - 1;
                const ErnieLayer& L = layers[static_cast<size_t>(l)];
                const bool can_zero_copy_dram =
                    !L.experts_mxfp4 && kernels_read_host && dram_tier.pinned && dram_tier.n_slots >= total_experts &&
                    helpers.empty() && pcie_frac < 0.0 && vram_tier.free_in_layer(ml) == 0;
                const bool can_cpu_overlap =
                    !L.experts_mxfp4 && use_cpu_pool && cpu_pool && dram_tier.n_slots > 0 && pcie_frac < 0.0 &&
                    ev_lat_cpu != nullptr && h_cpu_accum_pin != nullptr && vram_tier.free_in_layer(ml) == 0;
                const bool zs = can_zero_copy_dram && d_exp_ptrs != nullptr &&
                                static_cast<size_t>(ml) < layer_gpu_readable.size() &&
                                layer_gpu_readable[static_cast<size_t>(ml)] == d.experts;
                if (zs) {
                    zero_sync_mask |= (uint64_t{1} << ml);
                    flush_layer_exp_ptrs(ml);
                } else {
                    if (can_cpu_overlap) cpu_overlap_mask |= (uint64_t{1} << ml);
                    dyn_layers.push_back(l);
                }
            }

            const DecodeGraphKey gkey{idx_cap, zero_sync_mask, cpu_overlap_mask, need_head,
                                      drafter.loaded && drafter.tap_buf != nullptr};
            timing_this = (step_form.form() == -1);
            if (timing_this && (!has_timing_key || !(timing_key == gkey))) {
                has_timing_key = true;
                timing_key = gkey;
                timing_trial = 0;
                timing_ms[0] = 0.0;
                timing_ms[1] = 0.0;
            }
            const bool want_graph = (!timing_this || (timing_trial & 1) != 0);

            if (decode_graphs.size() >= 8 && decode_graphs.find(gkey) == decode_graphs.end()) clear_decode_graphs();
            DecodeGraphPlan& plan = decode_graphs[gkey];

            auto emit_main_seg = [&](size_t si) {
                int l_begin = 1;
                if (si == 0) {
                    k::glm5_hc_init(x, hs, N, 1, cs);
                    k::ernie5_5_idx_steps(d_steps_in, 1, WINDOW, TOPK, d_steps, cs);
                    if (nl > 0) {
                        emit_attention_and_hc_t1_static(0, gkey.idx_cap);
                        emit_ffn_hc_pre_t1(0);
                        emit_l0_ffn_t1();
                        emit_hc_post_and_tap_t1(0, gkey.record_taps);
                    }
                    l_begin = 1;
                } else {
                    const int prev_l = dyn_layers[si - 1];
                    emit_moe_tail_t1(prev_l);
                    emit_hc_post_and_tap_t1(prev_l, gkey.record_taps);
                    l_begin = prev_l + 1;
                }
                const int l_end = (si < dyn_layers.size()) ? dyn_layers[si] : nl;
                for (int l = l_begin; l < l_end; ++l) {
                    emit_attention_and_hc_t1_static(l, gkey.idx_cap);
                    emit_ffn_hc_pre_t1(l);
                    emit_moe_zero_sync_t1(l);
                    emit_hc_post_and_tap_t1(l, gkey.record_taps);
                }
                if (si < dyn_layers.size()) {
                    const int next_l = dyn_layers[si];
                    const int64_t next_ml = next_l - 1;
                    const bool copy_lat = ((gkey.cpu_overlap_mask >> next_ml) & uint64_t{1}) != 0;
                    emit_attention_and_hc_t1_static(next_l, gkey.idx_cap);
                    emit_ffn_hc_pre_t1(next_l);
                    emit_moe_dyn_pre_t1(next_l, copy_lat);
                } else if (gkey.need_head) {
                    emit_head_t1();
                }
            };

            auto run_boundary = [&](size_t bi) {
                const int l = dyn_layers[bi];
                const int64_t ml = l - 1;
                const uint64_t gen = decode_gen.load(std::memory_order_relaxed);
                if (!gpu::event_record(ev_route, cs))
                    throw std::runtime_error(std::string("ernie5_5 route event: ") + gpu::last_error());
                // Launch the 2-kernel shared expert directly so GPU runs it while host syncs ev_route (avoids 42
                // tiny 2-node graph captures/launches whose per-launch overhead exceeds direct submission).
                emit_moe_shared_t1(l);
                if (lookahead_enabled && ml + 1 < static_cast<int64_t>(layers.size()) - 1) {
                    queue_lookahead(ml, gen, y, shared);
                }
                if (!gpu::event_sync(ev_route))
                    throw std::runtime_error(std::string("ernie5_5 route sync: ") + gpu::last_error());
                const bool lat_cpu_queued = ((gkey.cpu_overlap_mask >> ml) & uint64_t{1}) != 0;
                run_moe_decode_dynamic_body(l, lat_cpu_queued, /*lat_cpu_ready_at_route=*/true, sp, decode_h_ring_busy,
                                            &step_ssd_wait_ms);
            };

            const size_t n_dyn_layers = dyn_layers.size();
            const size_t n_main = n_dyn_layers + 1;
            if (!want_graph || !plan.warmed) {
                if (want_graph) did_graph_setup = true;
                plan.warmed = true;
                for (size_t si = 0; si < n_main; ++si) {
                    emit_main_seg(si);
                    if (si < n_dyn_layers) run_boundary(si);
                }
            } else if (!plan.main_segs.empty()) {
                for (size_t si = 0; si < plan.main_segs.size(); ++si) {
                    if (!gpu::graph_launch(plan.main_segs[si], cs))
                        throw std::runtime_error(std::string("ernie5_5 graph launch: ") + gpu::last_error());
                    if (si < plan.dyn_layers.size()) run_boundary(si);
                }
            } else {
                did_graph_setup = true;
                bool capturing_ok = true;
                std::vector<gpu::Graph*> cap_main;
                cap_main.reserve(n_main);
                auto destroy_caps = [&]() {
                    for (gpu::Graph* cg : cap_main)
                        if (cg != nullptr) gpu::graph_destroy(cg);
                    cap_main.clear();
                };
                auto capture_one = [&](const std::function<void()>& body, gpu::Graph*& out_g) -> bool {
                    out_g = nullptr;
                    (void) gpu::stream_sync(cs);
                    if (!gpu::begin_capture(cs)) {
                        if (!graph_disabled_log) {
                            std::fprintf(stderr, "xestrata (ernie5.5): graph capture failed (%s); using direct submit\n",
                                         gpu::last_error());
                            graph_disabled_log = true;
                        }
                        return false;
                    }
                    try {
                        body();
                    } catch (const std::exception& ce) {
                        gpu::abandon_capture(cs);
                        if (!graph_disabled_log) {
                            std::fprintf(stderr, "xestrata (ernie5.5): graph capture failed (%s); using direct submit\n",
                                         ce.what());
                            graph_disabled_log = true;
                        }
                        return false;
                    }
                    if (!gpu::end_capture(cs, &out_g) || out_g == nullptr) {
                        if (!graph_disabled_log) {
                            std::fprintf(stderr, "xestrata (ernie5.5): graph capture failed (%s); using direct submit\n",
                                         gpu::last_error());
                            graph_disabled_log = true;
                        }
                        return false;
                    }
                    return true;
                };
                try {
                    for (size_t si = 0; si < n_main; ++si) {
                        if (capturing_ok) {
                            gpu::Graph* mg = nullptr;
                            if (capture_one([&]() { emit_main_seg(si); }, mg)) {
                                cap_main.push_back(mg);
                                if (!gpu::graph_launch(mg, cs))
                                    throw std::runtime_error(std::string("ernie5_5 graph launch: ") +
                                                             gpu::last_error());
                            } else {
                                destroy_caps();
                                capturing_ok = false;
                                step_form.select(1);
                                emit_main_seg(si);
                            }
                        } else {
                            emit_main_seg(si);
                        }
                        if (si < n_dyn_layers) run_boundary(si);
                    }
                } catch (...) {
                    destroy_caps();
                    throw;
                }
                if (capturing_ok) {
                    plan.dyn_layers = std::move(dyn_layers);
                    plan.main_segs = std::move(cap_main);
                }
            }

            const int64_t n_zs = static_cast<int64_t>(n_moe) - static_cast<int64_t>(n_dyn_layers);
            if (n_zs > 0) {
                constexpr int64_t K = 10;
                sp.zero_sync_experts += n_zs * K;
                sp.vram_hits += n_zs * K;
                stat_hits += n_zs * K;
            }
            for (auto& L : layers) {
                if (!L.dsa) L.tail_len = expected_tail + 1;
            }
            if (gkey.record_taps) drafter.last_tap_row = 0;
            ran_static_head = gkey.need_head;
        } else {
            k::glm5_hc_init(x, hs, N, T, cs);
            if (!device_steps) k::ernie5_5_idx_steps(d_steps_in, T, WINDOW, TOPK, d_steps, cs);
            for (int l = 0; l < nl; ++l) {
                ErnieLayer& L = layers[static_cast<size_t>(l)];
                run_attention_and_hc(l, T, pos, win_c_first, sp);

                // FFN mHC read
                {
                    const auto t0 = Clock::now();
                    if (T == 1 && (N % 128 == 0) && d_hc_parts != nullptr) {
                        k::ernie5_5_hc_pre_rms_t1(hs, L.hc_fn[1], L.hc_scale[1], L.hc_base[1], L.ffn_norm, eps, eps, 20,
                                                  d_hc_parts, y, x, post, comb, N, cs);
                    } else if (T > 8) {
                        k::glm5_hc4_route_pre_norm(hs, L.hc_fn[1], L.hc_scale[1], L.hc_base[1], eps, eps, 20,
                                                   L.ffn_norm, eps, post, comb, dump ? y : nullptr, x, nullptr, N, T,
                                                   cs, k::HcRms::eps_outside_sqrt);
                    } else {
                        if (T == 1) k::f32_gemv_fp32_mmvf(hs, L.hc_fn[1], mixes, HC * N, MIX, cs);
                        else k::f32_gemv_fp32_mmvf_multi(hs, HC * N, L.hc_fn[1], mixes, MIX, HC * N, MIX, T, cs);
                        k::glm5_hc_pre(hs, mixes, L.hc_scale[1], L.hc_base[1], eps, eps, 20, y, post, comb, N, T, cs,
                                       HC, 1.0f, k::HcRms::eps_outside_sqrt);
                        rms(y, L.ffn_norm, x, N, T);
                    }
                    if (profile) {
                        sync_for_prof();
                        const double dt = ms_since(t0);
                        sp.dense_ms += dt;
                        sp.dense_hc_ms += dt;
                    }
                }

                if (l == 0) {
                    const auto td0 = Clock::now();
                    const int64_t W = L.f_gate.n_out;
                    if (T == 1 && L.f_gate.is_fp8() && L.f_up.is_fp8() && !act_fp8 && (N % 16 == 0)) {
                        k::ernie5_5_fp8_situ_gemv(x, L.f_gate.fp8, L.f_gate.scale, L.f_up.fp8, L.f_up.scale, act, W, N,
                                                  situ_beta, situ_linear_beta, cs);
                        mv(L.f_down, act, W, f, N, 1);
                    } else {
                        for (int64_t t0 = 0; t0 < T; t0 += GLU_MICRO) {
                            const int64_t nt = std::min<int64_t>(GLU_MICRO, T - t0);
                            mv(L.f_gate, x + t0 * N, N, gu, 2 * W, nt);
                            mv(L.f_up, x + t0 * N, N, gu + W, 2 * W, nt);
                            k::ernie5_5_situ_glu(gu, act, W, nt, situ_beta, situ_linear_beta, cs);
                            mv(L.f_down, act, W, f + t0 * N, N, nt);
                        }
                    }
                    if (profile) {
                        sync_for_prof();
                        const double dt = ms_since(td0);
                        sp.dense_ms += dt;
                        sp.dense_l0_ms += dt;
                    }
                } else {
                    if (T == 1) run_moe_decode(l, sp, decode_h_ring_busy);
                    else run_moe_prefill(l, T, sp);
                    if (dump) {
                        append_dump(dump_dir + "/route" + std::to_string(l) + ".i32", h_rid.data(), h_rid.size() * 4);
                        append_dump(dump_dir + "/route" + std::to_string(l) + ".f32", h_rw.data(), h_rw.size() * 4);
                    }
                }

                {
                    const auto th1 = Clock::now();
                    if (T == 1 && (N % 4 == 0)) k::ernie5_5_hc_post_t1(f, hs, post, comb, hs, N, cs);
                    else k::glm5_hc_post(f, hs, post, comb, hs, N, T, cs);
                    if (profile) {
                        sync_for_prof();
                        const double dt = ms_since(th1);
                        sp.dense_ms += dt;
                        sp.dense_hc_ms += dt;
                    }
                }
                // Capture stream-averaged hidden state taps for DSpark drafter (target_layer_ids = [40, 41, 42])
                if (drafter.loaded && drafter.tap_buf) {
                    for (size_t ti = 0; ti < drafter.target_layer_ids.size(); ++ti) {
                        if (l + 1 == drafter.target_layer_ids[ti]) {
                            const int64_t n_taps = static_cast<int64_t>(drafter.target_layer_ids.size());
                            k::glm5_hc_mean(hs, y, N, T, cs);
                            gpu::copy2d_async(drafter.tap_buf + static_cast<int64_t>(ti) * N,
                                              static_cast<size_t>(n_taps * N) * 4, y, static_cast<size_t>(N) * 4,
                                              static_cast<size_t>(N) * 4, static_cast<size_t>(T), cs);
                        }
                    }
                    drafter.last_tap_row = T - 1;
                }
                if (dump) {
                    std::vector<float> h_st(static_cast<size_t>(T) * HC * static_cast<size_t>(N));
                    download(h_st.data(), hs, h_st.size() * 4);
                    append_dump(dump_dir + "/l" + std::to_string(l) + ".f32", h_st.data(), h_st.size() * 4);
                }
            }
        }

        // Output head (last row when !want_all_logits, else every row 0..T-1 for speculative verification)
        if (need_head) {
            const auto th2 = Clock::now();
            const int r_begin = want_all_logits ? 0 : (T - 1);
            const int r_end = T;
            for (int ri = r_begin; ri < r_end; ++ri) {
                if (!ran_static_head) {
                    const float* row_hs = hs + static_cast<int64_t>(ri) * HC * N;
                    k::f32_gemv_fp32_mmvf(row_hs, head_fn, hmix, HC * N, HC, cs);
                    k::ernie5_5_hc_head(row_hs, hmix, head_scale, head_base, eps, eps, y, N, 1, cs);
                    rms(y, out_norm, x, N, 1);
                    mv(lm_head, x, N, logits, d.vocab, 1);
                    k::ernie5_5_multimax(logits, d.vocab, mm_ranges, mm_ts, cs);
                }

                if (owner) owner->guard_logits(logits, 1, (int) d.vocab, cs);
                if (out_logits != nullptr) {
                    const size_t dst_off = want_all_logits ? static_cast<size_t>(ri) * static_cast<size_t>(d.vocab) : 0;
                    download(out_logits + dst_off, logits, static_cast<size_t>(d.vocab) * 4);
                    if (dump && ri == T - 1)
                        append_dump(dump_dir + "/logits.f32", out_logits + dst_off, static_cast<size_t>(d.vocab) * 4);
                } else if (dump && ri == T - 1) {
                    download(h_logits, logits, static_cast<size_t>(d.vocab) * 4);
                    append_dump(dump_dir + "/logits.f32", h_logits, static_cast<size_t>(d.vocab) * 4);
                }

                if (out_toks != nullptr) {
                    k::SamplerParams smp = (bonus_sampler_on && T >= 2 && ri == T - 1) ? bonus_sampler : sampler;
                    smp.logit_bias = d_logit_bias;
                    smp.logit_bias_alt = logit_bias_alt_on ? d_logit_bias_alt : nullptr;
                    smp.logit_bias_alt_mask = (logit_bias_alt_on && ri < 64) ? ((logit_bias_alt_mask >> ri) & 1ull) : 0ull;
                    smp.allowed = (d_allowed && ri < allowed_rows)
                                      ? (d_allowed + static_cast<size_t>(ri) * static_cast<size_t>((d.vocab + 31) / 32))
                                      : (d_allowed ? d_allowed : nullptr);
                    smp.counter = static_cast<uint64_t>(pos + ri);
                    const int32_t* hist_dev = nullptr;
                    int hlen = 0;
                    if (!history_host.empty() && smp.penalty_last_n > 0) {
                        hlen = static_cast<int>(std::min<size_t>(history_host.size(), static_cast<size_t>(k::kPenaltyWindowCap)));
                        std::memcpy(h_hist, history_host.data() + (history_host.size() - static_cast<size_t>(hlen)),
                                    static_cast<size_t>(hlen) * 4);
                        gpu::copy_async(d_hist, h_hist, static_cast<size_t>(hlen) * 4, cs);
                        hist_dev = d_hist;
                    }
                    if (capture_cands && d_cand != nullptr && !sampler.greedy && sampler.temperature > 0.0f) {
                        if (h_cands.size() < static_cast<size_t>(T)) h_cands.resize(static_cast<size_t>(T));
                        k::sample_candidates(logits, 1, static_cast<int>(d.vocab), hist_dev, hlen, smp, d_cand,
                                             d_sample_out, cs);
                        download(&h_cands[static_cast<size_t>(ri)], d_cand, sizeof(k::SampleCandidates));
                    } else {
                        k::sample_tokens(logits, 1, static_cast<int>(d.vocab), hist_dev, hlen, smp, d_sample_out, cs);
                    }
                    int32_t picked = 0;
                    download(&picked, d_sample_out, sizeof picked);
                    out_toks[want_all_logits ? ri : 0] = picked;
                }
            }
            if (profile) {
                sync_for_prof();
                const double dt = ms_since(th2);
                sp.dense_ms += dt;
                sp.dense_head_ms += dt;
            }
        }

        if (decode_h_ring_busy && !gpu::event_sync(ev_decode_miss))
            throw std::runtime_error("ernie5_5: decode miss sync");
        if (!gpu::stream_sync(cs)) throw std::runtime_error(std::string("ernie5_5 window: ") + gpu::last_error());
        if (timing_this && step_form.form() == -1 && !did_graph_setup) {
            const double step_gpu_ms = std::max(0.0, ms_since(t_graph0) - step_ssd_wait_ms);
            if (timing_trial >= 2) timing_ms[(timing_trial & 1) == 0 ? 1 : 0] += step_gpu_ms;
            if (++timing_trial == 10) {
                const int chosen = timing_ms[1] < timing_ms[0] ? 1 : 0;
                step_form.select(chosen);
                std::fprintf(stderr,
                             "xestrata (ernie5.5): the decode step %s (timed: %.2f ms with a graph, %.2f ms without)\n",
                             chosen == 1 ? "without a graph" : "with a graph", timing_ms[0] / 4.0, timing_ms[1] / 4.0);
            }
        }
        sp.tokens += T;
        sp.total_ms += ms_since(t_step0);
        cur_pos = pos + T;
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

void PlainModel::ErnieState::print_profile() const {
    auto dump_stage = [](const char* name, const ErnieStageProfile& s) {
        if (s.tokens <= 0) return;
        const double tok_s = s.total_ms > 0.0 ? 1000.0 * static_cast<double>(s.tokens) / s.total_ms : 0.0;
        const double f_tot = s.total_ms > 0.0 ? s.idx_total_ms / s.total_ms : 0.0;
        const double f_scan = s.total_ms > 0.0 ? s.idx_scan_ms / s.total_ms : 0.0;
        const double smax_tot = f_tot < 1.0 ? 1.0 / (1.0 - f_tot) : 0.0;
        const double smax_scan = f_scan < 1.0 ? 1.0 / (1.0 - f_scan) : 0.0;
        const int64_t look = s.vram_hits + s.dram_hits + s.ssd_misses + s.helper_experts;
        const double vh = look > 0 ? 100.0 * static_cast<double>(s.vram_hits) / static_cast<double>(look) : 0.0;
        const double dh = look > 0 ? 100.0 * static_cast<double>(s.dram_hits) / static_cast<double>(look) : 0.0;
        const double sm = look > 0 ? 100.0 * static_cast<double>(s.ssd_misses) / static_cast<double>(look) : 0.0;
        std::fprintf(stderr,
                     "xestrata (ernie5.5) profile [%s]: %lld tok, %.1f ms (%.2f tok/s)\n"
                     "  stages_ms: idx_total=%.2f (f=%.4f, S_max=%.3f) idx_scan=%.2f (f_scan=%.4f, S_max_scan=%.3f) "
                     "attn=%.2f moe=%.2f (io=%.2f) dense=%.2f embed=%.2f steps=%.2f\n"
                     "  detail_ms: attn[hca_proj=%.2f hca_core=%.2f dsa_proj=%.2f dsa_core=%.2f] "
                     "moe[rtr=%.2f sh=%.2f hits=%.2f miss_c=%.2f tail=%.2f] "
                     "dense[hc=%.2f l0=%.2f head=%.2f] m_split[<=8:%lld >8:%lld]\n"
                     "  experts: lookups=%lld VRAM=%lld (%.1f%%) DRAM=%lld (%.1f%%) SSD=%lld (%.1f%%) "
                     "zsync=%lld CPU=%lld helper=%lld\n",
                     name, static_cast<long long>(s.tokens), s.total_ms, tok_s, s.idx_total_ms, f_tot, smax_tot,
                     s.idx_scan_ms, f_scan, smax_scan, s.attn_ms, s.moe_ms, s.moe_io_ms, s.dense_ms, s.embed_ms, s.steps_ms,
                     s.hca_proj_ms, s.hca_core_ms, s.dsa_proj_ms, s.dsa_core_ms, s.moe_router_ms, s.moe_shared_ms,
                     s.moe_hits_ms, s.moe_miss_comp_ms, s.moe_tail_ms, s.dense_hc_ms, s.dense_l0_ms, s.dense_head_ms,
                     static_cast<long long>(s.small_m_experts), static_cast<long long>(s.large_m_experts),
                     static_cast<long long>(look), static_cast<long long>(s.vram_hits), vh,
                     static_cast<long long>(s.dram_hits), dh, static_cast<long long>(s.ssd_misses), sm,
                     static_cast<long long>(s.zero_sync_experts), static_cast<long long>(s.cpu_experts),
                     static_cast<long long>(s.helper_experts));
    };
    dump_stage("prefill", prof_prefill);
    dump_stage("decode", prof_decode);
    const SsdSchedulerStats ss = ssd_sched.stats();
    std::fprintf(stderr,
                 "xestrata (ernie5.5) track-h: direct=%d align=%zu | demand=%llu/%llu prefetch=%llu/%llu "
                 "promoted=%llu dropped=%llu preempted=%llu | copybacks=%lld lookahead_enq=%lld\n",
                 direct_shards.any_direct() ? 1 : 0, direct_shards.sector_alignment(),
                 static_cast<unsigned long long>(ss.demand_completed),
                 static_cast<unsigned long long>(ss.demand_submitted),
                 static_cast<unsigned long long>(ss.prefetch_completed),
                 static_cast<unsigned long long>(ss.prefetch_submitted),
                 static_cast<unsigned long long>(ss.prefetch_promoted),
                 static_cast<unsigned long long>(ss.prefetch_dropped),
                 static_cast<unsigned long long>(ss.prefetch_preempted),
                 static_cast<long long>(stat_copybacks.load(std::memory_order_relaxed)),
                 static_cast<long long>(stat_lookahead_enq.load(std::memory_order_relaxed)));
}


namespace {

// ---- Format loaders (Maya-GGUF `ernie55`, XQ-Uncensored `ernie5_5`, safetensors `ernie5_5_moe`) -------------

struct GgufSpan {
    const TensorInfo* info = nullptr;
    size_t shard = 0;
    const uint8_t* ptr = nullptr;
    uint64_t bytes = 0;
    uint64_t file_offset = 0;
};

GgufSpan gguf_require(const GgufModel& gm, const std::string& name) {
    size_t s = 0;
    const TensorInfo* ti = gm.find(name, &s);
    if (!ti) throw std::runtime_error("ernie5_5 gguf: missing tensor " + name);
    if (!gm.in_bounds(*ti, s)) throw std::runtime_error("ernie5_5 gguf: tensor out of bounds: " + name);
    const GgufFile& f = gm.shard(s);
    const uint64_t bytes = tensor_payload_bytes(*ti);
    return {ti, s, f.tensor_data(*ti), bytes, f.data_start() + ti->offset};
}

void gguf_release(const GgufSpan& sp) {
    if (sp.ptr && sp.bytes > 0) release_mapped_pages(sp.ptr, static_cast<size_t>(sp.bytes));
}

float* gguf_load_vec_f32(PlainModel::ErnieState& E, const GgufModel& gm, const std::string& name, int64_t n) {
    const GgufSpan sp = gguf_require(gm, name);
    if (static_cast<int64_t>(sp.info->elements()) != n)
        throw std::runtime_error("ernie5_5 gguf: " + name + " has " + std::to_string(sp.info->elements()) +
                                 " elems, expected " + std::to_string(n));
    std::vector<float> h(static_cast<size_t>(n));
    if (sp.info->type == kF32) {
        std::memcpy(h.data(), sp.ptr, static_cast<size_t>(n) * 4);
    } else if (sp.info->type == kBF16) {
        const auto* b = reinterpret_cast<const uint16_t*>(sp.ptr);
        for (int64_t i = 0; i < n; ++i) h[static_cast<size_t>(i)] = bf16_to_f32(b[i]);
    } else {
        if (!k::cpu::native_row_to_float(static_cast<int>(sp.info->type), sp.ptr, h.data(), n))
            throw std::runtime_error("ernie5_5 gguf: unsupported vector type " + std::to_string(sp.info->type) +
                                     " for " + name);
    }
    float* p = E.dev<float>(static_cast<size_t>(n), &E.resident_bytes);
    E.upload(p, h.data(), h.size() * 4);
    gguf_release(sp);
    return p;
}

float gguf_load_scalar_f32(const GgufModel& gm, const std::string& name) {
    const GgufSpan sp = gguf_require(gm, name);
    if (sp.info->elements() != 1) throw std::runtime_error("ernie5_5 gguf: expected scalar for " + name);
    float v = 0.0f;
    if (sp.info->type == kF32) {
        std::memcpy(&v, sp.ptr, 4);
    } else if (sp.info->type == kBF16) {
        uint16_t b = 0;
        std::memcpy(&b, sp.ptr, 2);
        v = bf16_to_f32(b);
    } else {
        throw std::runtime_error("ernie5_5 gguf: unsupported scalar type for " + name);
    }
    gguf_release(sp);
    return v;
}

/// Load a 2D F32 matrix [n_out, n_in] onto the GPU, transposing when GGUF stores [out=ne0, in=ne1] (Maya-GGUF HF order).
float* gguf_load_f32_mat(PlainModel::ErnieState& E, const GgufModel& gm, const std::string& name, int64_t n_in,
                         int64_t n_out, bool transpose_from_in_out) {
    const GgufSpan sp = gguf_require(gm, name);
    if (static_cast<int64_t>(sp.info->elements()) != n_in * n_out)
        throw std::runtime_error("ernie5_5 gguf: shape mismatch on " + name);
    std::vector<float> raw(static_cast<size_t>(n_in * n_out));
    if (sp.info->type == kF32) {
        std::memcpy(raw.data(), sp.ptr, raw.size() * 4);
    } else if (sp.info->type == kBF16) {
        const auto* b = reinterpret_cast<const uint16_t*>(sp.ptr);
        for (size_t i = 0; i < raw.size(); ++i) raw[i] = bf16_to_f32(b[i]);
    } else {
        const int64_t ne0 = static_cast<int64_t>(sp.info->shape[0]);
        const int64_t rows = static_cast<int64_t>(sp.info->elements()) / ne0;
        const size_t rb = k::cpu::native_row_bytes(static_cast<int>(sp.info->type), ne0);
        for (int64_t r = 0; r < rows; ++r) {
            if (!k::cpu::native_row_to_float(static_cast<int>(sp.info->type), sp.ptr + static_cast<size_t>(r) * rb,
                                             raw.data() + static_cast<size_t>(r * ne0), ne0))
                throw std::runtime_error("ernie5_5 gguf: cannot dequantize " + name);
        }
    }
    std::vector<float> out(raw.size());
    if (transpose_from_in_out) {
        for (int64_t i = 0; i < n_in; ++i)
            for (int64_t o = 0; o < n_out; ++o) out[static_cast<size_t>(o * n_in + i)] = raw[static_cast<size_t>(i * n_out + o)];
    } else {
        out = std::move(raw);
    }
    float* p = E.dev<float>(out.size(), &E.resident_bytes);
    E.upload(p, out.data(), out.size() * 4);
    gguf_release(sp);
    return p;
}

/// Load a resident linear layer from GGUF (Maya raw FP8 I8 + _scale_inv, BF16, F32, or quantized Q8_0/K-quant/IQ).
ErnieLin gguf_load_lin(PlainModel::ErnieState& E, const GgufModel& gm, const std::string& name, int64_t expect_out,
                       int64_t expect_in, bool maybe_raw_fp8) {
    const GgufSpan sp = gguf_require(gm, name);
    const int64_t ne0 = static_cast<int64_t>(sp.info->shape[0]);
    const int64_t rows = static_cast<int64_t>(sp.info->elements()) / ne0;
    if (expect_in > 0 && ne0 != expect_in)
        throw std::runtime_error("ernie5_5 gguf: " + name + " n_in=" + std::to_string(ne0) + " != " +
                                 std::to_string(expect_in));
    if (expect_out > 0 && rows != expect_out)
        throw std::runtime_error("ernie5_5 gguf: " + name + " n_out=" + std::to_string(rows) + " != " +
                                 std::to_string(expect_out));

    // Maya-GGUF raw FP8 E4M3 stored as GGML I8 (24) with companion *_scale_inv F32
    if (maybe_raw_fp8 && sp.info->type == kI8 && E.raw_f8_e4m3.count(name) != 0) {
        const GgufSpan sc = gguf_require(gm, artifact::SafeTensorsDir::scale_name(name));
        const k::fp8_block::Shape g{rows, ne0};
        if (static_cast<int64_t>(sc.info->elements()) != g.scale_rows() * g.scale_cols())
            throw std::runtime_error("ernie5_5 gguf: scale shape mismatch for " + name);
        uint8_t* w = E.dev<uint8_t>(static_cast<size_t>(rows * ne0), &E.resident_bytes);
        float* s = E.dev<float>(static_cast<size_t>(sc.info->elements()), &E.resident_bytes);
        E.upload(w, sp.ptr, static_cast<size_t>(sp.bytes));
        E.upload(s, sc.ptr, static_cast<size_t>(sc.bytes));
        gguf_release(sp);
        gguf_release(sc);
        ErnieLin L;
        L.kind = ErnieLin::Kind::Fp8;
        L.fp8 = w;
        L.scale = s;
        L.n_out = rows;
        L.n_in = ne0;
        L.s_cols = g.scale_cols();
        return L;
    }

    if (sp.info->type == kBF16) {
        uint16_t* w = E.dev<uint16_t>(static_cast<size_t>(rows * ne0), &E.resident_bytes);
        E.upload(w, sp.ptr, static_cast<size_t>(sp.bytes));
        gguf_release(sp);
        ErnieLin L;
        L.kind = ErnieLin::Kind::Bf16;
        L.bf16 = w;
        L.n_out = rows;
        L.n_in = ne0;
        return L;
    }

    if (sp.info->type == kF32) {
        float* w = E.dev<float>(static_cast<size_t>(rows * ne0), &E.resident_bytes);
        E.upload(w, sp.ptr, static_cast<size_t>(sp.bytes));
        gguf_release(sp);
        ErnieLin L;
        L.kind = ErnieLin::Kind::F32;
        L.f32 = w;
        L.n_out = rows;
        L.n_in = ne0;
        return L;
    }

    // Native GGML quantized linear (Q8_0, Q6_K, Q4_K, IQ*, etc.)
    const int gtype = static_cast<int>(sp.info->type);
    if (k::native_mmvq_supported(gtype) && (ne0 % 32 == 0)) {
        void* w = E.dev_bytes(static_cast<size_t>(sp.bytes), &E.resident_bytes);
        E.upload(w, sp.ptr, static_cast<size_t>(sp.bytes));
        gguf_release(sp);
        int run_type = gtype;
        if (gtype == 8 && k::native_q8_0_rows_ok(static_cast<int>(ne0))) {
            k::native_q8_0_to_rows(w, static_cast<int>(ne0), static_cast<int>(rows), E.cs);
            gpu::stream_sync(E.cs);
            run_type = k::kNativeQ8Rows;
        } else if (gtype == 14 && k::native_q6_k_rows_ok(static_cast<int>(ne0))) {
            k::native_q6_k_to_rows(w, static_cast<int>(ne0), static_cast<int>(rows), E.cs);
            gpu::stream_sync(E.cs);
            run_type = k::kNativeQ6KRows;
        }
        ErnieLin L;
        L.kind = ErnieLin::Kind::Quant;
        L.quant = w;
        L.ggml_type = run_type;
        L.n_out = rows;
        L.n_in = ne0;
        return L;
    }

    // Fallback: dequantize to BF16 on host once at load
    std::vector<uint16_t> bf(static_cast<size_t>(rows * ne0));
    std::vector<float> row_f(static_cast<size_t>(ne0));
    const size_t rb = k::cpu::native_row_bytes(gtype, ne0);
    for (int64_t r = 0; r < rows; ++r) {
        if (!k::cpu::native_row_to_float(gtype, sp.ptr + static_cast<size_t>(r) * rb, row_f.data(), ne0))
            throw std::runtime_error("ernie5_5 gguf: unsupported linear type " + std::to_string(gtype) + " for " +
                                     name);
        for (int64_t j = 0; j < ne0; ++j) {
            uint32_t bits = 0;
            std::memcpy(&bits, &row_f[static_cast<size_t>(j)], 4);
            bf[static_cast<size_t>(r * ne0 + j)] = static_cast<uint16_t>((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
        }
    }
    uint16_t* w = E.dev<uint16_t>(bf.size(), &E.resident_bytes);
    E.upload(w, bf.data(), bf.size() * 2);
    gguf_release(sp);
    ErnieLin L;
    L.kind = ErnieLin::Kind::Bf16;
    L.bf16 = w;
    L.n_out = rows;
    L.n_in = ne0;
    return L;
}

void alloc_layer_kv(PlainModel::ErnieState& E, ErnieLayer& L, int64_t cells) {
    if (!L.dsa) {
        L.tail_kv = E.dev<float>(static_cast<size_t>(PlainModel::ErnieState::RATIO * E.d.head_dim), &E.kv_bytes);
        L.tail_score = E.dev<float>(static_cast<size_t>(PlainModel::ErnieState::RATIO * E.d.head_dim), &E.kv_bytes);
        L.tail_len = 0;
        const size_t rb = E.hca_row_bytes();
        L.win_ring = E.dev_bytes(static_cast<size_t>(PlainModel::ErnieState::WINDOW) * rb, &E.kv_bytes);
        L.comp = E.dev_bytes(static_cast<size_t>(cells / PlainModel::ErnieState::RATIO + 1) * rb, &E.kv_bytes);
    } else {
        if (E.kv_mode == ErnieKvMode::f32) {
            L.latent_f32 = E.dev<float>(static_cast<size_t>(cells * E.d.kv_lora), &E.kv_bytes);
            L.k_pe_f32 = E.dev<float>(static_cast<size_t>(cells * E.d.rope), &E.kv_bytes);
            L.idx_keys_f32 = E.dev<float>(static_cast<size_t>(cells * E.d.idx_dim), &E.kv_bytes);
        } else if (E.kv_mode == ErnieKvMode::bf16) {
            L.latent_bf16 = E.dev<uint16_t>(static_cast<size_t>(cells * E.d.kv_lora), &E.kv_bytes);
            L.k_pe_bf16 = E.dev<uint16_t>(static_cast<size_t>(cells * E.d.rope), &E.kv_bytes);
            L.idx_keys_bf16 = E.dev<uint16_t>(static_cast<size_t>(cells * E.d.idx_dim), &E.kv_bytes);
        } else {
            L.kv_fp8 = E.dev<uint8_t>(static_cast<size_t>(cells) * 656, &E.kv_bytes);
            L.idx_keys_fp8 = E.dev<uint8_t>(static_cast<size_t>(cells) * 132, &E.kv_bytes);
        }
    }
}

void init_gguf_expert_fmt(PlainModel::ErnieState& E, ErnieLayer& L, int gu_type, int up_type, int d_type) {
    std::string ferr;
    if (!k::cpu::native_fmt(gu_type, d_type, E.d.latent, E.d.expert_ffn, L.cpu_fmt, ferr, up_type))
        throw std::runtime_error("ernie5_5: native_fmt failed: " + ferr);
    L.cpu_fmt.act = k::kActSitu;
    L.cpu_fmt.situ_beta = E.situ_beta;
    L.cpu_fmt.situ_linear_beta = E.situ_linear_beta;
    L.dev_fmt = k::native_expert_layout(gu_type, d_type, E.d.latent, E.d.expert_ffn, up_type);
    L.dev_fmt.act = k::kActSitu;
    L.dev_fmt.situ_beta = E.situ_beta;
    L.dev_fmt.situ_linear_beta = E.situ_linear_beta;
    L.blob_bytes = L.cpu_fmt.bytes;
    L.experts_mxfp4 = false;
}

void load_layer_maya_gguf(PlainModel::ErnieState& E, int64_t l, ErnieLayer& L, int64_t cells) {
    const GgufModel& gm = *E.gguf;
    const auto& d = E.d;
    const int64_t N = d.hidden;
    const std::string p = "model.layers." + std::to_string(l) + ".";
    L.attn_norm = gguf_load_vec_f32(E, gm, p + "input_layernorm.weight", N);
    L.ffn_norm = gguf_load_vec_f32(E, gm, p + "post_attention_layernorm.weight", N);
    const char* hcn[2] = {"self_attention_hyper_connection.", "mlp_hyper_connection."};
    for (int i = 0; i < 2; ++i) {
        const std::string h = p + hcn[i];
        // Maya-GGUF preserves HF layout (4*N, 24) -> ne0=24, ne1=4*N -> transpose to [24, 4*N].
        L.hc_fn[i] = gguf_load_f32_mat(E, gm, h + "mapping_proj.weight", PlainModel::ErnieState::HC * N,
                                       PlainModel::ErnieState::MIX, /*transpose_from_in_out=*/true);
        L.hc_base[i] = gguf_load_vec_f32(E, gm, h + "bias", PlainModel::ErnieState::MIX);
        const float sc[3] = {gguf_load_scalar_f32(gm, h + "alpha_pre"), gguf_load_scalar_f32(gm, h + "alpha_post"),
                             gguf_load_scalar_f32(gm, h + "alpha_res")};
        L.hc_scale[i] = E.dev<float>(3, &E.resident_bytes);
        E.upload(L.hc_scale[i], sc, sizeof sc);
    }
    {
        const GgufSpan u = gguf_require(gm, p + "self_attn.vha_postmix_U");
        const GgufSpan v = gguf_require(gm, p + "self_attn.vha_postmix_V");
        const int64_t R = static_cast<int64_t>(u.info->shape[0]);
        const int64_t H = static_cast<int64_t>(u.info->shape[1]);
        std::vector<float> uf(static_cast<size_t>(H * R)), vf(uf.size()), m(static_cast<size_t>(H * H));
        auto to_f32 = [](const GgufSpan& s, std::vector<float>& dst) {
            if (s.info->type == kBF16) {
                const auto* b = reinterpret_cast<const uint16_t*>(s.ptr);
                for (size_t i = 0; i < dst.size(); ++i) dst[i] = bf16_to_f32(b[i]);
            } else {
                std::memcpy(dst.data(), s.ptr, dst.size() * 4);
            }
        };
        to_f32(u, uf);
        to_f32(v, vf);
        k::ernie5_5_vha_matrix(uf.data(), vf.data(), static_cast<int>(H), static_cast<int>(R), m.data());
        L.vha = E.dev<float>(m.size(), &E.resident_bytes);
        E.upload(L.vha, m.data(), m.size() * 4);
        gguf_release(u);
        gguf_release(v);
    }
    const std::string a = p + "self_attn.";
    const std::string c = a + "core_attention.";
    L.gate = gguf_load_lin(E, gm, a + "gate_proj.weight", -1, -1, true);
    L.wo_b = gguf_load_lin(E, gm, a + "o_proj.weight", N, -1, true);
    if (!L.dsa) {
        L.q_down = gguf_load_lin(E, gm, a + "linear_q_down_proj.weight", d.q_lora, N, true);
        L.kv = gguf_load_lin(E, gm, a + "linear_kv_proj.weight", d.head_dim, N, true);
        L.q_up = gguf_load_lin(E, gm, a + "linear_q_up_proj.weight", d.heads * d.head_dim, d.q_lora, true);
        L.wo_a = gguf_load_lin(E, gm, a + "linear_o_group_proj", d.o_groups * d.o_lora,
                               d.heads / d.o_groups * d.head_dim, true);
        L.c_wkv = gguf_load_lin(E, gm, c + "compressor.linear_wkv.weight", d.head_dim, N, true);
        L.c_wgate = gguf_load_lin(E, gm, c + "compressor.linear_wgate.weight", d.head_dim, N, true);
        L.q_norm = gguf_load_vec_f32(E, gm, a + "q_layernorm.weight", d.q_lora);
        L.kv_norm = gguf_load_vec_f32(E, gm, a + "kv_layernorm.weight", d.head_dim);
        L.sink = gguf_load_vec_f32(E, gm, c + "attn_sink", d.heads);
        L.ape = gguf_load_vec_f32(E, gm, c + "compressor.ape", d.ratio * d.head_dim);
        L.c_norm = gguf_load_vec_f32(E, gm, c + "compressor.norm.weight", d.head_dim);
    } else {
        L.q_a = gguf_load_lin(E, gm, a + "q_a_proj.weight", d.mla_q_lora, N, true);
        L.kv_a = gguf_load_lin(E, gm, a + "kv_a_proj_with_mqa.weight", d.kv_lora + d.rope, N, true);
        L.q_b = gguf_load_lin(E, gm, a + "q_b_proj.weight", d.mla_heads * (d.nope + d.rope), d.mla_q_lora, true);
        L.idx_q = gguf_load_lin(E, gm, c + "indexer.wq_b.weight", d.idx_heads * d.idx_dim, d.mla_q_lora, true);
        L.idx_k = gguf_load_lin(E, gm, c + "indexer.wk.weight", d.idx_dim, N, true);
        L.idx_w = gguf_load_lin(E, gm, c + "indexer.weights_proj.weight", d.idx_heads, N, true);
        L.q_a_norm = gguf_load_vec_f32(E, gm, a + "q_a_layernorm.weight", d.mla_q_lora);
        L.kv_a_norm = gguf_load_vec_f32(E, gm, a + "kv_a_layernorm.weight", d.kv_lora);
        L.idx_ln_w = gguf_load_vec_f32(E, gm, c + "indexer.k_norm.weight", d.idx_dim);
        L.idx_ln_b = gguf_load_vec_f32(E, gm, c + "indexer.k_norm.bias", d.idx_dim);
        L.sink = gguf_load_vec_f32(E, gm, c + "softmax_offset", d.mla_heads);

        // kv_b_proj: split into uk_t [H * LR, NO] and uv [H * VD, LR] in BF16 for batched MLA
        const std::string kvb_name = a + "kv_b_proj.weight";
        const GgufSpan v = gguf_require(gm, kvb_name);
        const int64_t H = d.mla_heads, NO = d.nope, VD = d.v_head, LR = d.kv_lora;
        const int64_t rows = H * (NO + VD);
        std::vector<uint16_t> full(static_cast<size_t>(rows * LR));
        if (v.info->type == kI8 && E.raw_f8_e4m3.count(kvb_name) != 0) {
            const GgufSpan sc = gguf_require(gm, artifact::SafeTensorsDir::scale_name(kvb_name));
            const k::fp8_block::Shape g{rows, LR};
            parallel_for(rows, [&](int64_t r) {
                k::fp8_block::dequant_row_bf16(v.ptr, reinterpret_cast<const float*>(sc.ptr), g, r,
                                               full.data() + static_cast<size_t>(r * LR));
            });
            gguf_release(sc);
        } else if (v.info->type == kBF16) {
            std::memcpy(full.data(), v.ptr, full.size() * 2);
        } else {
            const size_t rb = k::cpu::native_row_bytes(static_cast<int>(v.info->type), LR);
            parallel_for(rows, [&](int64_t r) {
                std::vector<float> tmp(static_cast<size_t>(LR));
                k::cpu::native_row_to_float(static_cast<int>(v.info->type), v.ptr + static_cast<size_t>(r) * rb,
                                            tmp.data(), LR);
                for (int64_t j = 0; j < LR; ++j) {
                    uint32_t bits = 0;
                    std::memcpy(&bits, &tmp[static_cast<size_t>(j)], 4);
                    full[static_cast<size_t>(r * LR + j)] =
                        static_cast<uint16_t>((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
                }
            });
        }
        std::vector<uint16_t> ukt(static_cast<size_t>(H * LR * NO)), uv(static_cast<size_t>(H * VD * LR));
        for (int64_t h = 0; h < H; ++h) {
            const uint16_t* hb = full.data() + static_cast<size_t>(h * (NO + VD) * LR);
            for (int64_t i = 0; i < NO; ++i)
                for (int64_t j = 0; j < LR; ++j) ukt[static_cast<size_t>((h * LR + j) * NO + i)] = hb[i * LR + j];
            std::memcpy(uv.data() + static_cast<size_t>(h * VD * LR), hb + NO * LR, static_cast<size_t>(VD * LR) * 2);
        }
        uint16_t* d_ukt = E.dev<uint16_t>(ukt.size(), &E.resident_bytes);
        E.upload(d_ukt, ukt.data(), ukt.size() * 2);
        L.uk_t = {ErnieLin::Kind::Bf16, d_ukt, nullptr, nullptr, nullptr, nullptr, -1, H * LR, NO, 0};
        uint16_t* d_uv = E.dev<uint16_t>(uv.size(), &E.resident_bytes);
        E.upload(d_uv, uv.data(), uv.size() * 2);
        L.uv = {ErnieLin::Kind::Bf16, d_uv, nullptr, nullptr, nullptr, nullptr, -1, H * VD, LR, 0};
        gguf_release(v);
    }
    alloc_layer_kv(E, L, cells);

    if (l == 0) {
        L.f_gate = gguf_load_lin(E, gm, p + "mlp.gate_proj.weight", d.dense_ffn, N, true);
        L.f_up = gguf_load_lin(E, gm, p + "mlp.up_proj.weight", d.dense_ffn, N, true);
        L.f_down = gguf_load_lin(E, gm, p + "mlp.down_proj.weight", N, d.dense_ffn, true);
        return;
    }

    const std::string m = p + "block_sparse_moe.";
    L.f_gate = gguf_load_lin(E, gm, m + "shared_experts.w1.weight", d.shared_ffn, N, true);
    L.f_up = gguf_load_lin(E, gm, m + "shared_experts.w3.weight", d.shared_ffn, N, true);
    L.f_down = gguf_load_lin(E, gm, m + "shared_experts.w2.weight", N, d.shared_ffn, true);
    L.fc1 = gguf_load_lin(E, gm, m + "fc1_latent_proj.weight", d.latent, N, true);
    L.fc2 = gguf_load_lin(E, gm, m + "fc2_latent_proj.weight", N, d.latent, true);
    L.latent_norm = gguf_load_vec_f32(E, gm, m + "latent_norm.weight", d.latent);
    {
        const GgufSpan g0 = gguf_require(gm, m + "gate.weight");
        const GgufSpan g1 = gguf_require(gm, m + "gate.weight_1");
        auto load_half_bf16 = [&](const GgufSpan& g, std::vector<uint16_t>& dst, std::vector<float>* f32_copy) {
            dst.resize(static_cast<size_t>(d.experts * N));
            if (f32_copy) f32_copy->resize(static_cast<size_t>(d.experts * N));
            if (g.info->type == kBF16) {
                std::memcpy(dst.data(), g.ptr, dst.size() * 2);
                if (f32_copy) {
                    const auto* b = reinterpret_cast<const uint16_t*>(g.ptr);
                    for (size_t i = 0; i < dst.size(); ++i) (*f32_copy)[i] = bf16_to_f32(b[i]);
                }
            } else if (g.info->type == kF32) {
                const auto* f = reinterpret_cast<const float*>(g.ptr);
                for (size_t i = 0; i < dst.size(); ++i) {
                    if (f32_copy) (*f32_copy)[i] = f[i];
                    uint32_t bits = 0;
                    std::memcpy(&bits, &f[i], 4);
                    dst[i] = static_cast<uint16_t>((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
                }
            } else {
                throw std::runtime_error("ernie5_5 gguf: unsupported router type " + std::to_string(g.info->type));
            }
        };
        std::vector<uint16_t> b0, b1;
        load_half_bf16(g0, b0, &L.h_router_w);
        load_half_bf16(g1, b1, nullptr);
        uint16_t* rw_d = E.dev<uint16_t>(static_cast<size_t>(2 * d.experts * N), &E.resident_bytes);
        E.upload(rw_d, b0.data(), b0.size() * 2);
        E.upload(rw_d + d.experts * N, b1.data(), b1.size() * 2);
        L.router = {ErnieLin::Kind::Bf16, rw_d, nullptr, nullptr, nullptr, nullptr, -1, 2 * d.experts, N, 0};
        gguf_release(g0);
        gguf_release(g1);
    }
    {
        const GgufSpan rb = gguf_require(gm, m + "e_score_correction_bias");
        L.h_router_bias.resize(static_cast<size_t>(d.experts));
        if (rb.info->type == kF32) std::memcpy(L.h_router_bias.data(), rb.ptr, L.h_router_bias.size() * 4);
        else {
            const auto* b = reinterpret_cast<const uint16_t*>(rb.ptr);
            for (size_t i = 0; i < L.h_router_bias.size(); ++i) L.h_router_bias[i] = bf16_to_f32(b[i]);
        }
        L.r_bias = E.dev<float>(L.h_router_bias.size(), &E.resident_bytes);
        E.upload(L.r_bias, L.h_router_bias.data(), L.h_router_bias.size() * 4);
        gguf_release(rb);
    }
    L.r_scale = gguf_load_vec_f32(E, gm, m + "gate.routed_scaling_factor_param", d.experts);

    // Individual per-expert IQ/GGML tensors: model.layers.{L}.block_sparse_moe.experts.{E}.w{1,3,2}.weight
    L.experts.resize(static_cast<size_t>(d.experts));
    int gu_type = -1, up_type = -1, d_type = -1;
    const char* wnames[3] = {".w1.weight", ".w3.weight", ".w2.weight"};
    for (int64_t e = 0; e < d.experts; ++e) {
        auto& X = L.experts[static_cast<size_t>(e)];
        const std::string ep = m + "experts." + std::to_string(e);
        for (int j = 0; j < 3; ++j) {
            const GgufSpan sp = gguf_require(gm, ep + wnames[j]);
            const int t = static_cast<int>(sp.info->type);
            if (e == 0) {
                if (j == 0) gu_type = t;
                else if (j == 1) up_type = t;
                else d_type = t;
            } else {
                const int want = (j == 0) ? gu_type : (j == 1 ? up_type : d_type);
                if (t != want)
                    throw std::runtime_error("ernie5_5 gguf: mixed expert type within layer " + std::to_string(l) +
                                             " proj " + std::to_string(j));
            }
            X.file_idx[j] = static_cast<int>(sp.shard);
            X.file_off[j] = sp.file_offset;
            X.proj_bytes[j] = static_cast<size_t>(sp.bytes);
            X.mmap_ptr[j] = sp.ptr;
        }
    }
    init_gguf_expert_fmt(E, L, gu_type, up_type, d_type);
}

void load_layer_xq_gguf(PlainModel::ErnieState& E, int64_t l, ErnieLayer& L, int64_t cells) {
    const GgufModel& gm = *E.gguf;
    const auto& d = E.d;
    const int64_t N = d.hidden;
    const std::string p = "blk." + std::to_string(l) + ".";
    L.attn_norm = gguf_load_vec_f32(E, gm, p + "attn_norm.weight", N);
    L.ffn_norm = gguf_load_vec_f32(E, gm, p + "ffn_norm.weight", N);
    const char* hcn[2] = {"hc_attn_", "hc_ffn_"};
    for (int i = 0; i < 2; ++i) {
        const std::string h = p + hcn[i];
        // XQ-Uncensored stores blk.{L}.hc_{attn,ffn}_fn.weight with shape (4*N, 24) = already [out=24, in=4*N]!
        L.hc_fn[i] = gguf_load_f32_mat(E, gm, h + "fn.weight", PlainModel::ErnieState::HC * N,
                                       PlainModel::ErnieState::MIX, /*transpose_from_in_out=*/false);
        L.hc_base[i] = gguf_load_vec_f32(E, gm, h + "base.weight", PlainModel::ErnieState::MIX);
        L.hc_scale[i] = gguf_load_vec_f32(E, gm, h + "scale.weight", 3);
    }
    // Pre-multiplied VHA matrix (64, 64) F32
    L.vha = gguf_load_f32_mat(E, gm, p + "attn_vha.weight", L.dsa ? d.mla_heads : d.heads,
                              L.dsa ? d.mla_heads : d.heads, false);
    L.gate = gguf_load_lin(E, gm, p + "attn_gate.weight", -1, -1, false);
    if (!L.dsa) {
        L.q_down = gguf_load_lin(E, gm, p + "attn_q_a.weight", d.q_lora, N, false);
        L.kv = gguf_load_lin(E, gm, p + "attn_kv.weight", d.head_dim, N, false);
        L.q_up = gguf_load_lin(E, gm, p + "attn_q_b.weight", d.heads * d.head_dim, d.q_lora, false);
        L.wo_a = gguf_load_lin(E, gm, p + "attn_output_a.weight", d.o_groups * d.o_lora,
                               d.heads / d.o_groups * d.head_dim, false);
        L.wo_b = gguf_load_lin(E, gm, p + "attn_output_b.weight", N, d.o_groups * d.o_lora, false);
        L.c_wkv = gguf_load_lin(E, gm, p + "attn_compressor_kv.weight", d.head_dim, N, false);
        L.c_wgate = gguf_load_lin(E, gm, p + "attn_compressor_gate.weight", d.head_dim, N, false);
        L.q_norm = gguf_load_vec_f32(E, gm, p + "attn_q_a_norm.weight", d.q_lora);
        L.kv_norm = gguf_load_vec_f32(E, gm, p + "attn_kv_a_norm.weight", d.head_dim);
        L.sink = gguf_load_vec_f32(E, gm, p + "attn_sinks.weight", d.heads);
        L.ape = gguf_load_vec_f32(E, gm, p + "attn_compressor_ape.weight", d.ratio * d.head_dim);
        L.c_norm = gguf_load_vec_f32(E, gm, p + "attn_compressor_norm.weight", d.head_dim);
    } else {
        L.q_a = gguf_load_lin(E, gm, p + "attn_q_a.weight", d.mla_q_lora, N, false);
        L.kv_a = gguf_load_lin(E, gm, p + "attn_kv_a_mqa.weight", d.kv_lora + d.rope, N, false);
        L.q_b = gguf_load_lin(E, gm, p + "attn_q_b.weight", d.mla_heads * (d.nope + d.rope), d.mla_q_lora, false);
        L.wo_b = gguf_load_lin(E, gm, p + "attn_output.weight", N, d.mla_heads * d.v_head, false);
        L.idx_q = gguf_load_lin(E, gm, p + "indexer.attn_q_b.weight", d.idx_heads * d.idx_dim, d.mla_q_lora, false);
        L.idx_k = gguf_load_lin(E, gm, p + "indexer.attn_k.weight", d.idx_dim, N, false);
        L.idx_w = gguf_load_lin(E, gm, p + "indexer.proj.weight", d.idx_heads, N, false);
        L.q_a_norm = gguf_load_vec_f32(E, gm, p + "attn_q_a_norm.weight", d.mla_q_lora);
        L.kv_a_norm = gguf_load_vec_f32(E, gm, p + "attn_kv_a_norm.weight", d.kv_lora);
        L.idx_ln_w = gguf_load_vec_f32(E, gm, p + "indexer.k_norm.weight", d.idx_dim);
        L.idx_ln_b = gguf_load_vec_f32(E, gm, p + "indexer.k_norm.bias", d.idx_dim);
        L.sink = gguf_load_vec_f32(E, gm, p + "attn_sinks.weight", d.mla_heads);

        // XQ-Uncensored stores attn_k_b (192, 512, 64) [= uk_t, H * LR rows of NO] and
        // attn_v_b (512, 256, 64) [= uv, H * VD rows of LR]. Dequantize once to BF16 for batched MLA kernels.
        auto load_bf16_3d = [&](const std::string& tname, int64_t n_out, int64_t n_in) -> ErnieLin {
            const GgufSpan sp = gguf_require(gm, tname);
            if (static_cast<int64_t>(sp.info->elements()) != n_out * n_in)
                throw std::runtime_error("ernie5_5 xq: shape mismatch on " + tname);
            std::vector<uint16_t> bf(static_cast<size_t>(n_out * n_in));
            if (sp.info->type == kBF16) {
                std::memcpy(bf.data(), sp.ptr, bf.size() * 2);
            } else {
                const int gtype = static_cast<int>(sp.info->type);
                const size_t rb = k::cpu::native_row_bytes(gtype, n_in);
                parallel_for(n_out, [&](int64_t r) {
                    std::vector<float> tmp(static_cast<size_t>(n_in));
                    if (!k::cpu::native_row_to_float(gtype, sp.ptr + static_cast<size_t>(r) * rb, tmp.data(), n_in))
                        throw std::runtime_error("ernie5_5 xq: cannot dequantize " + tname);
                    for (int64_t j = 0; j < n_in; ++j) {
                        uint32_t bits = 0;
                        std::memcpy(&bits, &tmp[static_cast<size_t>(j)], 4);
                        bf[static_cast<size_t>(r * n_in + j)] =
                            static_cast<uint16_t>((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
                    }
                });
            }
            uint16_t* w = E.dev<uint16_t>(bf.size(), &E.resident_bytes);
            E.upload(w, bf.data(), bf.size() * 2);
            gguf_release(sp);
            return {ErnieLin::Kind::Bf16, w, nullptr, nullptr, nullptr, nullptr, -1, n_out, n_in, 0};
        };
        L.uk_t = load_bf16_3d(p + "attn_k_b.weight", d.mla_heads * d.kv_lora, d.nope);
        L.uv = load_bf16_3d(p + "attn_v_b.weight", d.mla_heads * d.v_head, d.kv_lora);
    }
    alloc_layer_kv(E, L, cells);

    if (l == 0) {
        L.f_gate = gguf_load_lin(E, gm, p + "ffn_gate.weight", d.dense_ffn, N, false);
        L.f_up = gguf_load_lin(E, gm, p + "ffn_up.weight", d.dense_ffn, N, false);
        L.f_down = gguf_load_lin(E, gm, p + "ffn_down.weight", N, d.dense_ffn, false);
        return;
    }

    L.f_gate = gguf_load_lin(E, gm, p + "ffn_gate_shexp.weight", d.shared_ffn, N, false);
    L.f_up = gguf_load_lin(E, gm, p + "ffn_up_shexp.weight", d.shared_ffn, N, false);
    L.f_down = gguf_load_lin(E, gm, p + "ffn_down_shexp.weight", N, d.shared_ffn, false);
    L.fc1 = gguf_load_lin(E, gm, p + "ffn_routed_down.weight", d.latent, N, false);
    L.fc2 = gguf_load_lin(E, gm, p + "ffn_routed_up.weight", N, d.latent, false);
    L.latent_norm = gguf_load_vec_f32(E, gm, p + "ffn_routed_norm.weight", d.latent);
    {
        const GgufSpan rg = gguf_require(gm, p + "ffn_gate_inp.weight");
        L.router = gguf_load_lin(E, gm, p + "ffn_gate_inp.weight", 2 * d.experts, N, false);
        // Host copy of first half [E, N] for RouterLookaheadV2
        L.h_router_w.resize(static_cast<size_t>(d.experts * N));
        if (rg.info->type == kF32) {
            std::memcpy(L.h_router_w.data(), rg.ptr, L.h_router_w.size() * 4);
        } else if (rg.info->type == kBF16) {
            const auto* b = reinterpret_cast<const uint16_t*>(rg.ptr);
            for (size_t i = 0; i < L.h_router_w.size(); ++i) L.h_router_w[i] = bf16_to_f32(b[i]);
        } else {
            const size_t rb = k::cpu::native_row_bytes(static_cast<int>(rg.info->type), N);
            for (int64_t e = 0; e < d.experts; ++e)
                k::cpu::native_row_to_float(static_cast<int>(rg.info->type), rg.ptr + static_cast<size_t>(e) * rb,
                                            L.h_router_w.data() + static_cast<size_t>(e * N), N);
        }
    }
    {
        const GgufSpan rb = gguf_require(gm, p + "exp_probs_b.bias");
        L.h_router_bias.resize(static_cast<size_t>(d.experts));
        if (rb.info->type == kF32) std::memcpy(L.h_router_bias.data(), rb.ptr, L.h_router_bias.size() * 4);
        else {
            const auto* b = reinterpret_cast<const uint16_t*>(rb.ptr);
            for (size_t i = 0; i < L.h_router_bias.size(); ++i) L.h_router_bias[i] = bf16_to_f32(b[i]);
        }
        L.r_bias = E.dev<float>(L.h_router_bias.size(), &E.resident_bytes);
        E.upload(L.r_bias, L.h_router_bias.data(), L.h_router_bias.size() * 4);
        gguf_release(rb);
    }
    L.r_scale = gguf_load_vec_f32(E, gm, p + "exp_scale.weight", d.experts);

    // Stacked 3D routed experts: blk.{L}.ffn_{gate,up,down}_exps.weight (2048, 2048, 512)
    const GgufSpan eg = gguf_require(gm, p + "ffn_gate_exps.weight");
    const GgufSpan eu = gguf_require(gm, p + "ffn_up_exps.weight");
    const GgufSpan ed = gguf_require(gm, p + "ffn_down_exps.weight");
    init_gguf_expert_fmt(E, L, static_cast<int>(eg.info->type), static_cast<int>(eu.info->type),
                         static_cast<int>(ed.info->type));
    const size_t g_exp_b = L.cpu_fmt.up_off;
    const size_t u_exp_b = L.cpu_fmt.down_off - L.cpu_fmt.up_off;
    const size_t d_exp_b = L.cpu_fmt.bytes - L.cpu_fmt.down_off;
    L.experts.resize(static_cast<size_t>(d.experts));
    for (int64_t e = 0; e < d.experts; ++e) {
        auto& X = L.experts[static_cast<size_t>(e)];
        X.file_idx[0] = static_cast<int>(eg.shard);
        X.file_idx[1] = static_cast<int>(eu.shard);
        X.file_idx[2] = static_cast<int>(ed.shard);
        X.file_off[0] = eg.file_offset + static_cast<uint64_t>(e) * g_exp_b;
        X.file_off[1] = eu.file_offset + static_cast<uint64_t>(e) * u_exp_b;
        X.file_off[2] = ed.file_offset + static_cast<uint64_t>(e) * d_exp_b;
        X.proj_bytes[0] = g_exp_b;
        X.proj_bytes[1] = u_exp_b;
        X.proj_bytes[2] = d_exp_b;
        X.mmap_ptr[0] = eg.ptr + static_cast<size_t>(e) * g_exp_b;
        X.mmap_ptr[1] = eu.ptr + static_cast<size_t>(e) * u_exp_b;
        X.mmap_ptr[2] = ed.ptr + static_cast<size_t>(e) * d_exp_b;
    }
}

void load_layer_safetensors_mx(PlainModel::ErnieState& E, int64_t l, ErnieLayer& L, int64_t cells) {
    using artifact::TensorView;
    const auto& d = E.d;
    auto& st = *E.st;
    const std::vector<ernie5_5::Tensor> ts = ernie5_5::layer_tensors(l, L.dsa ? ernie5_5::Attn::dsa : ernie5_5::Attn::hca, d);
    auto T = [&](const std::string& suffix) -> const ernie5_5::Tensor& {
        const std::string name = "model.layers." + std::to_string(l) + "." + suffix;
        for (const auto& t : ts)
            if (t.name == name) return t;
        throw std::runtime_error("ernie5_5 layout: no " + name);
    };
    auto view_t = [&](const ernie5_5::Tensor& t) -> TensorView {
        static const char* names[] = {"BF16", "F32", "F8_E4M3", "I8"};
        std::vector<int64_t> shape = t.shape;
        if (t.type == ernie5_5::DType::mxfp4) shape.back() /= 2;
        return st.view(t.name, names[static_cast<int>(t.type)], shape);
    };
    auto st_lin = [&](const ernie5_5::Tensor& t) -> ErnieLin {
        const TensorView v = view_t(t);
        if (t.type == ernie5_5::DType::bf16) {
            uint16_t* w = E.dev<uint16_t>(static_cast<size_t>(t.shape[0] * t.shape[1]), &E.resident_bytes);
            E.upload(w, v.data, v.bytes);
            release_mapped_pages(v.data, v.bytes);
            return {ErnieLin::Kind::Bf16, w, nullptr, nullptr, nullptr, nullptr, -1, t.shape[0], t.shape[1], 0};
        }
        const TensorView s = st.view(artifact::SafeTensorsDir::scale_name(t.name), "F32");
        const k::fp8_block::Shape g{t.shape[0], t.shape[1]};
        if (s.elements() != g.scale_rows() * g.scale_cols())
            throw std::runtime_error(t.name + ": its scale's shape");
        uint8_t* w = E.dev<uint8_t>(static_cast<size_t>(t.shape[0] * t.shape[1]), &E.resident_bytes);
        float* sc = E.dev<float>(static_cast<size_t>(s.elements()), &E.resident_bytes);
        E.upload(w, v.data, v.bytes);
        E.upload(sc, s.data, s.bytes);
        release_mapped_pages(v.data, v.bytes);
        release_mapped_pages(s.data, s.bytes);
        return {ErnieLin::Kind::Fp8, nullptr, w, sc, nullptr, nullptr, -1, t.shape[0], t.shape[1], g.scale_cols()};
    };
    auto st_vec = [&](const std::string& name, int64_t n, std::vector<float>* hcopy = nullptr) -> float* {
        const TensorView v = st.view(name);
        if (v.elements() != n) throw std::runtime_error(name + ": " + std::to_string(v.elements()) + " values");
        std::vector<float> h(static_cast<size_t>(n));
        if (v.dtype == "F32") std::memcpy(h.data(), v.data, static_cast<size_t>(n) * 4);
        else if (v.dtype == "BF16") {
            const auto* b = reinterpret_cast<const uint16_t*>(v.data);
            for (int64_t i = 0; i < n; ++i) h[static_cast<size_t>(i)] = bf16_to_f32(b[i]);
        } else {
            throw std::runtime_error(name + ": dtype " + v.dtype);
        }
        if (hcopy) *hcopy = h;
        float* p = E.dev<float>(static_cast<size_t>(n), &E.resident_bytes);
        E.upload(p, h.data(), h.size() * 4);
        release_mapped_pages(v.data, v.bytes);
        return p;
    };
    auto st_f32_t = [&](const std::string& name, int64_t in, int64_t out) -> float* {
        const TensorView v = st.view(name, "F32", {in, out});
        std::vector<float> h(static_cast<size_t>(in * out));
        const auto* s = reinterpret_cast<const float*>(v.data);
        for (int64_t i = 0; i < in; ++i)
            for (int64_t o = 0; o < out; ++o) h[static_cast<size_t>(o * in + i)] = s[i * out + o];
        float* p = E.dev<float>(h.size(), &E.resident_bytes);
        E.upload(p, h.data(), h.size() * 4);
        release_mapped_pages(v.data, v.bytes);
        return p;
    };
    auto st_scalar = [&](const std::string& name) -> float {
        const TensorView v = st.view(name, "F32", {1});
        float s = 0.0f;
        std::memcpy(&s, v.data, 4);
        release_mapped_pages(v.data, v.bytes);
        return s;
    };

    const std::string p = "model.layers." + std::to_string(l) + ".";
    const int64_t N = d.hidden;
    L.attn_norm = st_vec(p + "input_layernorm.weight", N);
    L.ffn_norm = st_vec(p + "post_attention_layernorm.weight", N);
    const char* hcn[2] = {"self_attention_hyper_connection.", "mlp_hyper_connection."};
    for (int i = 0; i < 2; ++i) {
        const std::string h = p + hcn[i];
        L.hc_fn[i] = st_f32_t(h + "mapping_proj.weight", PlainModel::ErnieState::HC * N, PlainModel::ErnieState::MIX);
        L.hc_base[i] = st_vec(h + "bias", PlainModel::ErnieState::MIX);
        const float sc[3] = {st_scalar(h + "alpha_pre"), st_scalar(h + "alpha_post"), st_scalar(h + "alpha_res")};
        L.hc_scale[i] = E.dev<float>(3, &E.resident_bytes);
        E.upload(L.hc_scale[i], sc, sizeof sc);
    }
    {
        const TensorView u = view_t(T("self_attn.vha_postmix_U"));
        const TensorView v = view_t(T("self_attn.vha_postmix_V"));
        const int64_t H = u.dim(0), R = u.dim(1);
        std::vector<float> uf(static_cast<size_t>(H * R)), vf(uf.size()), m(static_cast<size_t>(H * H));
        const auto* ub = reinterpret_cast<const uint16_t*>(u.data);
        const auto* vb = reinterpret_cast<const uint16_t*>(v.data);
        for (size_t i = 0; i < uf.size(); ++i) {
            uf[i] = bf16_to_f32(ub[i]);
            vf[i] = bf16_to_f32(vb[i]);
        }
        k::ernie5_5_vha_matrix(uf.data(), vf.data(), static_cast<int>(H), static_cast<int>(R), m.data());
        L.vha = E.dev<float>(m.size(), &E.resident_bytes);
        E.upload(L.vha, m.data(), m.size() * 4);
        release_mapped_pages(u.data, u.bytes);
        release_mapped_pages(v.data, v.bytes);
    }
    const std::string a = p + "self_attn.", c = a + "core_attention.";
    L.gate = st_lin(T("self_attn.gate_proj.weight"));
    L.wo_b = st_lin(T("self_attn.o_proj.weight"));
    if (!L.dsa) {
        L.q_down = st_lin(T("self_attn.linear_q_down_proj.weight"));
        L.kv = st_lin(T("self_attn.linear_kv_proj.weight"));
        L.q_up = st_lin(T("self_attn.linear_q_up_proj.weight"));
        L.wo_a = st_lin(T("self_attn.linear_o_group_proj"));
        L.c_wkv = st_lin(T("self_attn.core_attention.compressor.linear_wkv.weight"));
        L.c_wgate = st_lin(T("self_attn.core_attention.compressor.linear_wgate.weight"));
        L.q_norm = st_vec(a + "q_layernorm.weight", d.q_lora);
        L.kv_norm = st_vec(a + "kv_layernorm.weight", d.head_dim);
        L.sink = st_vec(c + "attn_sink", d.heads);
        L.ape = st_vec(c + "compressor.ape", d.ratio * d.head_dim);
        L.c_norm = st_vec(c + "compressor.norm.weight", d.head_dim);
    } else {
        L.q_a = st_lin(T("self_attn.q_a_proj.weight"));
        L.kv_a = st_lin(T("self_attn.kv_a_proj_with_mqa.weight"));
        L.q_b = st_lin(T("self_attn.q_b_proj.weight"));
        L.idx_q = st_lin(T("self_attn.core_attention.indexer.wq_b.weight"));
        L.idx_k = st_lin(T("self_attn.core_attention.indexer.wk.weight"));
        L.idx_w = st_lin(T("self_attn.core_attention.indexer.weights_proj.weight"));
        L.q_a_norm = st_vec(a + "q_a_layernorm.weight", d.mla_q_lora);
        L.kv_a_norm = st_vec(a + "kv_a_layernorm.weight", d.kv_lora);
        L.idx_ln_w = st_vec(c + "indexer.k_norm.weight", d.idx_dim);
        L.idx_ln_b = st_vec(c + "indexer.k_norm.bias", d.idx_dim);
        L.sink = st_vec(c + "softmax_offset", d.mla_heads);
        {
            const ernie5_5::Tensor& t = T("self_attn.kv_b_proj.weight");
            const TensorView v = view_t(t);
            const TensorView s = st.view(artifact::SafeTensorsDir::scale_name(t.name), "F32");
            const int64_t H = d.mla_heads, NO = d.nope, VD = d.v_head, LR = d.kv_lora;
            const k::fp8_block::Shape g{t.shape[0], t.shape[1]};
            std::vector<uint16_t> full(static_cast<size_t>(g.n * g.k)), ukt(static_cast<size_t>(H * LR * NO)),
                uv(static_cast<size_t>(H * VD * LR));
            parallel_for(g.n, [&](int64_t r) {
                k::fp8_block::dequant_row_bf16(v.data, reinterpret_cast<const float*>(s.data), g, r,
                                               full.data() + static_cast<size_t>(r * g.k));
            });
            for (int64_t h = 0; h < H; ++h) {
                const uint16_t* hb = full.data() + static_cast<size_t>(h * (NO + VD) * LR);
                for (int64_t i = 0; i < NO; ++i)
                    for (int64_t j = 0; j < LR; ++j) ukt[static_cast<size_t>((h * LR + j) * NO + i)] = hb[i * LR + j];
                std::memcpy(uv.data() + static_cast<size_t>(h * VD * LR), hb + NO * LR, static_cast<size_t>(VD * LR) * 2);
            }
            uint16_t* d_ukt = E.dev<uint16_t>(ukt.size(), &E.resident_bytes);
            E.upload(d_ukt, ukt.data(), ukt.size() * 2);
            L.uk_t = {ErnieLin::Kind::Bf16, d_ukt, nullptr, nullptr, nullptr, nullptr, -1, H * LR, NO, 0};
            uint16_t* d_uv = E.dev<uint16_t>(uv.size(), &E.resident_bytes);
            E.upload(d_uv, uv.data(), uv.size() * 2);
            L.uv = {ErnieLin::Kind::Bf16, d_uv, nullptr, nullptr, nullptr, nullptr, -1, H * VD, LR, 0};
            release_mapped_pages(v.data, v.bytes);
            release_mapped_pages(s.data, s.bytes);
        }
    }
    alloc_layer_kv(E, L, cells);

    if (l == 0) {
        L.f_gate = st_lin(T("mlp.gate_proj.weight"));
        L.f_up = st_lin(T("mlp.up_proj.weight"));
        L.f_down = st_lin(T("mlp.down_proj.weight"));
        return;
    }

    const std::string m = p + "block_sparse_moe.";
    L.f_gate = st_lin(T("block_sparse_moe.shared_experts.w1.weight"));
    L.f_up = st_lin(T("block_sparse_moe.shared_experts.w3.weight"));
    L.f_down = st_lin(T("block_sparse_moe.shared_experts.w2.weight"));
    L.fc1 = st_lin(T("block_sparse_moe.fc1_latent_proj.weight"));
    L.fc2 = st_lin(T("block_sparse_moe.fc2_latent_proj.weight"));
    L.latent_norm = st_vec(m + "latent_norm.weight", d.latent);
    {
        const TensorView g0 = view_t(T("block_sparse_moe.gate.weight"));
        const TensorView g1 = view_t(T("block_sparse_moe.gate.weight_1"));
        uint16_t* rw_d = E.dev<uint16_t>(static_cast<size_t>(2 * d.experts * N), &E.resident_bytes);
        E.upload(rw_d, g0.data, g0.bytes);
        E.upload(rw_d + d.experts * N, g1.data, g1.bytes);
        L.router = {ErnieLin::Kind::Bf16, rw_d, nullptr, nullptr, nullptr, nullptr, -1, 2 * d.experts, N, 0};
        L.h_router_w.resize(static_cast<size_t>(d.experts * N));
        const auto* b0 = reinterpret_cast<const uint16_t*>(g0.data);
        for (size_t i = 0; i < L.h_router_w.size(); ++i) L.h_router_w[i] = bf16_to_f32(b0[i]);
        release_mapped_pages(g0.data, g0.bytes);
        release_mapped_pages(g1.data, g1.bytes);
    }
    L.r_bias = st_vec(m + "e_score_correction_bias", d.experts, &L.h_router_bias);
    L.r_scale = st_vec(m + "gate.routed_scaling_factor_param", d.experts);

    L.experts_mxfp4 = true;
    L.blob_bytes = E.mx_bytes;
    L.experts.resize(static_cast<size_t>(d.experts));
    for (int64_t e = 0; e < d.experts; ++e) {
        const auto et = ernie5_5::expert_tensors(l, e, d);
        auto& X = L.experts[static_cast<size_t>(e)];
        for (size_t i = 0; i < 3; ++i) {
            const TensorView vc = view_t(et[i]);
            const TensorView vs = st.view(et[i].name + "_scale_inv", "F8_E8M0",
                                          {et[i].shape[0], et[i].shape[1] / 32});
            X.mx_c_file[i] = static_cast<int>(vc.shard_index);
            X.mx_c_off[i] = vc.file_offset;
            X.mx_s_file[i] = static_cast<int>(vs.shard_index);
            X.mx_s_off[i] = vs.file_offset;
            X.mx_codes[i] = vc.data;
            X.mx_scales[i] = vs.data;
        }
    }
}

/// Optional Maya-GGUF DSpark draft head (`ernie55.file_kind == "draft"`): auto-discovered in `drafter/` beside the
/// main Maya-GGUF or loaded from `--draft-model`.
bool try_load_ernie_drafter(PlainModel::ErnieState& E, const PlainOptions& opt) {
    if (opt.draft == "off" || opt.spec <= 1) return false;
    std::string path = opt.draft_model;
    if (path.empty() && E.src_kind == ErnieSourceKind::MayaGguf && (opt.draft == "auto" || opt.draft == "mtp")) {
        namespace fs = std::filesystem;
        std::error_code ec;
        const fs::path base = fs::path(opt.gguf).parent_path();
        const fs::path ddir = base / "drafter";
        if (fs::is_directory(ddir, ec)) {
            for (const auto& ent : fs::directory_iterator(ddir, ec)) {
                if (!ent.is_regular_file()) continue;
                const std::string fn = ent.path().filename().string();
                if (fn.size() > 5 && fn.substr(fn.size() - 5) == ".gguf" && fn.find("draft") != std::string::npos) {
                    path = ent.path().string();
                    break;
                }
            }
        }
    }
    if (path.empty()) return false;
    try {
        auto gm = std::make_unique<GgufModel>(GgufModel::open(path));
        const MetaValue* arch = gm->meta().get("general.architecture");
        const MetaValue* fk = gm->meta().get("ernie55.file_kind");
        if (!arch || arch->s != "ernie55" || !fk || fk->s != "draft") return false;
        ErnieDsparkDrafter& D = E.drafter;
        D.gguf = std::move(gm);
        const MetaValue* cj = D.gguf->meta().get("ernie55.config_json");
        if (cj && cj->type == MetaType::STRING) {
            std::string v;
            if (ernie5_5::json_top_value(cj->s, "dspark_block_size", v) ||
                ernie5_5::json_top_value(cj->s, "block_size", v))
                D.block_size = std::stoi(v);
            if (ernie5_5::json_top_value(cj->s, "dspark_markov_rank", v) ||
                ernie5_5::json_top_value(cj->s, "markov_rank", v))
                D.markov_rank = std::stoi(v);
            if (ernie5_5::json_top_value(cj->s, "dspark_noise_token_id", v) ||
                ernie5_5::json_top_value(cj->s, "noise_token_id", v))
                D.noise_token_id = std::stoi(v);
            if (ernie5_5::json_top_value(cj->s, "dspark_target_layer_ids", v) ||
                ernie5_5::json_top_value(cj->s, "target_layer_ids", v)) {
                for (char& ch : v)
                    if (ch == '[' || ch == ']' || ch == ',') ch = ' ';
                std::istringstream iss(v);
                int lid = 0;
                while (iss >> lid) D.target_layer_ids.push_back(lid);
            }
        }
        D.n_layers = 0;
        while (D.gguf->find("model.mtp." + std::to_string(D.n_layers) + ".input_layernorm.weight")) ++D.n_layers;
        if (D.n_layers > 0) {
            // Maya-XS-draft-head.gguf bundles the full 3-layer SWA MXFP4 MoE DSpark body (9.56 GiB routed experts
            // + context_wkv_proj + mhc_contract + confidence_head). Running only feature_projection + markov_head
            // without the 3 MoE layers yields ~0% acceptance and degrades decode >10x; skip cleanly until the full
            // 3-layer DSpark body is wired.
            std::fprintf(stderr,
                         "xestrata (ernie5.5): skipping DSpark draft head (%s): %d-layer SWA MoE body is not wired "
                         "(running projection+Markov alone yields 0%% acceptance)\n",
                         path.c_str(), D.n_layers);
            D.close();
            return false;
        }
        if (D.target_layer_ids.empty()) D.target_layer_ids = {40, 41, 42};
        for (const std::string& name : D.gguf->meta().string_array("ernie55.raw_f8_e4m3"))
            E.raw_f8_e4m3.insert(name);
        std::vector<std::string> spaths;
        spaths.reserve(D.gguf->size());
        for (size_t i = 0; i < D.gguf->size(); ++i) spaths.push_back(D.gguf->shard(i).path());
        std::string derr;
        D.direct_shards.open(spaths, true, false, derr);

        // Load lightweight draft head projections (feature_projection, feature_norm, norm, markov_w1/2)
        auto ddev = [&](size_t bytes) -> void* {
            void* p = gpu::alloc_device(std::max<size_t>(bytes, 256));
            if (!p) throw std::runtime_error("ernie5_5 drafter: OOM");
            D.allocs.push_back(p);
            return p;
        };
        const int64_t N = E.d.hidden;
        const int64_t n_taps = static_cast<int64_t>(D.target_layer_ids.size());
        D.tap_buf = static_cast<float*>(ddev(static_cast<size_t>(E.max_t * n_taps * N) * 4));
        D.ctx_feat = static_cast<float*>(ddev(static_cast<size_t>(E.max_t * N) * 4));
        D.draft_hs = static_cast<float*>(
            ddev(static_cast<size_t>(D.block_size) * PlainModel::ErnieState::HC * static_cast<size_t>(N) * 4));
        D.draft_x = static_cast<float*>(ddev(static_cast<size_t>(D.block_size * N) * 4));
        D.draft_y = static_cast<float*>(ddev(static_cast<size_t>(D.block_size * N) * 4));
        D.draft_f = static_cast<float*>(ddev(static_cast<size_t>(D.block_size * N) * 4));
        D.draft_logits = static_cast<float*>(ddev(static_cast<size_t>(E.d.vocab) * 4));
        D.draft_markov = static_cast<float*>(ddev(static_cast<size_t>(D.markov_rank) * 4));

        // Feature projection & post-projection norm + Markov transition head
        if (D.gguf->find("model.mtp.feature_norm.weight")) {
            const GgufSpan fn_sp = gguf_require(*D.gguf, "model.mtp.feature_norm.weight");
            D.feature_norm = gguf_load_vec_f32(E, *D.gguf, "model.mtp.feature_norm.weight",
                                               static_cast<int64_t>(fn_sp.info->elements()));
        }
        if (D.gguf->find("model.mtp.feature_projection.weight"))
            D.feature_proj = gguf_load_lin(E, *D.gguf, "model.mtp.feature_projection.weight", N, N * n_taps, true);
        if (D.gguf->find("model.mtp.norm.weight"))
            D.out_norm = gguf_load_vec_f32(E, *D.gguf, "model.mtp.norm.weight", N);
        if (D.gguf->find("model.mtp.markov_head.markov_w1.weight") &&
            D.gguf->find("model.mtp.markov_head.markov_w2.weight")) {
            const GgufSpan w1_sp = gguf_require(*D.gguf, "model.mtp.markov_head.markov_w1.weight");
            const int64_t ne0 = static_cast<int64_t>(w1_sp.info->shape[0]);
            const int64_t rows = static_cast<int64_t>(w1_sp.info->elements()) / ne0;
            if (w1_sp.info->type == kBF16 && ne0 == E.d.vocab && rows == D.markov_rank) {
                // Stored as [rank, vocab] (nn.Linear(vocab, rank)); transpose once to [vocab, rank] for row lookup.
                std::vector<uint16_t> tr(static_cast<size_t>(E.d.vocab * D.markov_rank));
                const auto* src = reinterpret_cast<const uint16_t*>(w1_sp.ptr);
                for (int64_t r = 0; r < D.markov_rank; ++r) {
                    const uint16_t* srow = src + static_cast<size_t>(r * E.d.vocab);
                    for (int64_t v = 0; v < E.d.vocab; ++v)
                        tr[static_cast<size_t>(v * D.markov_rank + r)] = srow[v];
                }
                uint16_t* d_w1 = E.dev<uint16_t>(tr.size(), &E.resident_bytes);
                E.upload(d_w1, tr.data(), tr.size() * 2);
                gguf_release(w1_sp);
                D.markov_w1 = {ErnieLin::Kind::Bf16, d_w1, nullptr, nullptr, nullptr, nullptr, -1, E.d.vocab,
                               D.markov_rank, 0};
            } else {
                D.markov_w1 = gguf_load_lin(E, *D.gguf, "model.mtp.markov_head.markov_w1.weight", -1, -1, false);
            }
            D.markov_w2 = gguf_load_lin(E, *D.gguf, "model.mtp.markov_head.markov_w2.weight", E.d.vocab, D.markov_rank,
                                        false);
        }
        D.loaded = true;
        std::fprintf(stderr,
                     "xestrata (ernie5.5): DSpark draft head loaded (%s, %d layers, block=%d, taps=%zu, markov=%d)\n",
                     path.c_str(), D.n_layers, D.block_size, D.target_layer_ids.size(), D.markov_rank);
        return true;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "xestrata (ernie5.5): draft head skipped (%s): %s\n", path.c_str(), ex.what());
        E.drafter.close();
        return false;
    }
}

/// Produce up to `n_draft` speculative tokens using the loaded DSpark drafter's feature projection + Markov head
/// anchored on the last verified token's tapped hidden states.
void draft_tokens_dspark(PlainModel::ErnieState& E, int32_t anchor_tok, int64_t anchor_pos, int n_draft, bool coupled,
                         std::vector<int32_t>& out, std::vector<strata::spec::DraftDist>& out_dists) {
    out.clear();
    out_dists.clear();
    if (!E.drafter.loaded || n_draft <= 0 || !E.drafter.feature_proj.valid()) return;
    auto& D = E.drafter;
    const int64_t N = E.d.hidden;
    const int64_t n_taps = static_cast<int64_t>(D.target_layer_ids.size());
    const int k_draft = std::min(n_draft, std::max(1, D.block_size - 1));
    const bool trav_draw = coupled && !E.sampler.greedy && E.sampler.temperature > 0.0f &&
                           strata::core::draft_verify_traversal_active() && E.d_cand != nullptr;
    // Project last verified row's tapped hidden states into context feature and apply feature_norm (N elems)
    float* tap_row = D.tap_buf + static_cast<int64_t>(D.last_tap_row) * n_taps * N;
    E.mv(D.feature_proj, tap_row, N * n_taps, D.ctx_feat, N, 1);
    if (D.feature_norm) E.rms(D.ctx_feat, D.feature_norm, D.ctx_feat, N, 1);
    if (D.out_norm) E.rms(D.ctx_feat, D.out_norm, D.draft_x, N, 1);
    else gpu::copy_async(D.draft_x, D.ctx_feat, static_cast<size_t>(N) * 4, E.cs);
    // Base distribution from target lm_head + multimax, shifted through Markov transition head per draft step
    E.mv(E.lm_head, D.draft_x, N, D.draft_logits, E.d.vocab, 1);
    k::ernie5_5_multimax(D.draft_logits, E.d.vocab, E.mm_ranges, E.mm_ts, E.cs);
    int32_t prev = anchor_tok;
    for (int i = 0; i < k_draft; ++i) {
        const float* src_logits = D.draft_logits;
        if (D.markov_w1.valid() && D.markov_w2.valid() && prev >= 0 && prev < E.d.vocab &&
            D.markov_w1.kind == ErnieLin::Kind::Bf16 && D.markov_w1.n_in == D.markov_rank &&
            prev < D.markov_w1.n_out) {
            // Add Markov bigram transition row: markov_w2 @ markov_w1[prev]
            k::dequant_f32(kBF16, D.markov_w1.bf16, prev, 1, D.markov_rank, D.draft_markov, E.cs);
            E.mv(D.markov_w2, D.draft_markov, D.markov_rank, E.logits, E.d.vocab, 1);
            k::add_inplace(E.logits, D.draft_logits, E.d.vocab, E.cs);
            src_logits = E.logits;
        }
        int32_t tok = 0;
        if (trav_draw) {
            k::SamplerParams sp = E.sampler;
            sp.counter = static_cast<uint64_t>(anchor_pos + i);
            sp.logit_bias = nullptr;
            sp.allowed = nullptr;
            sp.penalty_last_n = 0;
            k::sample_candidates(src_logits, 1, static_cast<int>(E.d.vocab), nullptr, 0, sp, E.d_cand, nullptr, E.cs);
            k::SampleCandidates hc{};
            E.download(&hc, E.d_cand, sizeof hc);
            const int cnt = std::clamp(static_cast<int>(hc.count), 0, k::SampleCandidates::kMaxCand);
            strata::spec::DraftDist dist;
            if (strata::spec::draft_dist_sample_chain(hc.ids, hc.val, cnt, E.d.vocab, sp.seed,
                                                      static_cast<uint64_t>(anchor_pos),
                                                      static_cast<uint64_t>(anchor_pos + i), i + 1, &dist)) {
                tok = dist.x;
            } else {
                dist.status = -1;
                tok = cnt > 0 && hc.ids[0] >= 0 ? hc.ids[0] : 0;
            }
            out_dists.push_back(dist);
        } else {
            k::sample_tokens(src_logits, 1, static_cast<int>(E.d.vocab), nullptr, 0, E.sampler, E.d_sample_out, E.cs);
            E.download(&tok, E.d_sample_out, sizeof tok);
        }
        out.push_back(tok);
        prev = tok;
    }
}

/// Initialize optional secondary helper GPUs (`--expert-cache-device1..3 N`) for ERNIE 5.5 GGUF IQ experts.
void init_ernie_helpers(PlainModel::ErnieState& E, const PlainOptions& opt, int64_t n_moe) {
    if (n_moe <= 0 || E.src_kind == ErnieSourceKind::SafetensorsMx) return;
    const int ndev = Runtime::count();
    if (ndev <= 1) return;
    const int cur_dev = current_device();
    std::vector<int> candidates;
    for (int d = 0; d < ndev; ++d)
        if (d != cur_dev) candidates.push_back(d);
    const size_t n_helpers = std::min<size_t>(candidates.size(), opt.expert_cache_remote.size());
    std::vector<int> active_devs;
    std::vector<int64_t> active_caps;
    for (size_t i = 0; i < n_helpers; ++i) {
        if (opt.expert_cache_remote[i] > 0) {
            active_devs.push_back(candidates[i]);
            active_caps.push_back(opt.expert_cache_remote[i]);
        }
    }
    if (active_devs.empty()) return;

    const int64_t n_exp = E.d.experts;
    const int64_t total_keys = n_moe * n_exp;
    std::vector<size_t> layer_bytes(static_cast<size_t>(n_moe), 0);
    for (int64_t ml = 0; ml < n_moe; ++ml)
        layer_bytes[static_cast<size_t>(ml)] = E.layers[static_cast<size_t>(ml + 1)].blob_bytes;

    for (size_t hi = 0; hi < active_devs.size(); ++hi) {
        const int hdev = active_devs[hi];
        const int64_t cap = std::min<int64_t>(active_caps[hi], total_keys);
        auto H = std::make_unique<ErnieHelperGpu>();
        H->device = hdev;
        H->n_exp = n_exp;
        H->latent = E.d.latent;
        H->expert_ffn = E.d.expert_ffn;
        const OnDevice on(hdev);
        H->stream = gpu::stream_create();
        if (!H->stream) continue;
        std::vector<int64_t> sizes(static_cast<size_t>(cap), static_cast<int64_t>(E.max_blob_bytes));
        std::string cerr;
        if (!H->cache.open_sized(sizes, n_moe, n_exp, cerr)) {
            H->close();
            continue;
        }
        auto hdev_alloc = [&](size_t bytes) -> void* {
            void* p = gpu::alloc_device(std::max<size_t>(bytes, 256));
            if (!p) throw std::runtime_error("ernie helper OOM");
            H->allocs.push_back(p);
            return p;
        };
        auto hhost_alloc = [&](size_t bytes) -> void* {
            void* p = nullptr;
            if (!gpu::alloc_host(&p, std::max<size_t>(bytes, 256))) throw std::runtime_error("ernie helper host OOM");
            H->allocs.push_back(p);
            return p;
        };
        H->d_q8 = hdev_alloc(k::native_q8_1_bytes(static_cast<int>(E.d.latent), 1));
        H->d_scratch = hdev_alloc(k::native_expert_scratch_bytes(16, E.d.expert_ffn));
        H->d_ptr = static_cast<unsigned long long*>(hdev_alloc(16 * sizeof(unsigned long long)));
        H->d_start = static_cast<int32_t*>(hdev_alloc(17 * sizeof(int32_t)));
        H->d_dst = static_cast<int32_t*>(hdev_alloc(16 * sizeof(int32_t)));
        H->d_tok = static_cast<int32_t*>(hdev_alloc(16 * sizeof(int32_t)));
        H->d_count = static_cast<int32_t*>(hdev_alloc(sizeof(int32_t)));
        H->d_out = static_cast<float*>(hdev_alloc(static_cast<size_t>(16 * E.d.latent) * 4));
        H->d_x = static_cast<float*>(hdev_alloc(static_cast<size_t>(E.d.latent) * 4));
        H->h_ptr = static_cast<unsigned long long*>(hhost_alloc(sizeof(unsigned long long)));
        H->h_x = static_cast<float*>(hhost_alloc(static_cast<size_t>(E.d.latent) * 4));
        H->h_out = static_cast<float*>(hhost_alloc(static_cast<size_t>(16 * E.d.latent) * 4));
        H->exp_to_slot.assign(static_cast<size_t>(total_keys), -1);

        // Upload static single-expert grouped dispatch metadata once via pinned staging
        int32_t* h_meta = static_cast<int32_t*>(hhost_alloc(5 * sizeof(int32_t)));
        h_meta[0] = 0;   // starts[0]
        h_meta[1] = 1;   // starts[1]
        h_meta[2] = 0;   // dsts[0]
        h_meta[3] = 0;   // toks[0]
        h_meta[4] = 1;   // count
        gpu::copy_async(H->d_start, h_meta, 2 * sizeof(int32_t), H->stream);
        gpu::copy_async(H->d_dst, h_meta + 2, sizeof(int32_t), H->stream);
        gpu::copy_async(H->d_tok, h_meta + 3, sizeof(int32_t), H->stream);
        gpu::copy_async(H->d_count, h_meta + 4, sizeof(int32_t), H->stream);
        gpu::stream_sync(H->stream);

        // Pre-populate helper GPU slots across MoE layers (stripe across layers or layer-by-layer)
        uint8_t* h_blob = nullptr;
        if (!gpu::alloc_host(&h_blob, std::max<size_t>(E.max_blob_bytes, 256)))
            throw std::runtime_error("ernie helper blob stage OOM");
        int64_t placed = 0;
        const bool by_layer = (opt.expert_cache_remote_placement == "layer");
        for (int64_t idx = 0; idx < total_keys && placed < cap; ++idx) {
            const int64_t ml = by_layer ? (idx / n_exp) : (idx % n_moe);
            const int32_t e = static_cast<int32_t>(by_layer ? (idx % n_exp) : (idx / n_moe));
            if (E.vram_tier.lookup(ml, e) >= 0) continue;
            const int64_t key = ml * n_exp + e;
            bool dup = false;
            for (const auto& prev : E.helpers)
                if (prev && prev->exp_to_slot[static_cast<size_t>(key)] >= 0) dup = true;
            if (dup) continue;
            if (!E.read_expert_blob(ml, e, h_blob)) continue;
            const int32_t slot = static_cast<int32_t>(placed++);
            gpu::copy_async(H->cache.device_slot(slot), h_blob, layer_bytes[static_cast<size_t>(ml)], H->stream);
            gpu::stream_sync(H->stream);
            H->exp_to_slot[static_cast<size_t>(key)] = slot;
        }
        gpu::free(h_blob);
        std::fprintf(stderr, "xestrata (ernie5.5): helper GPU %d holds %lld routed experts (%.2f GiB)\n", hdev,
                     static_cast<long long>(placed),
                     static_cast<double>(placed * static_cast<int64_t>(E.max_blob_bytes)) / 1073741824.0);
        E.helpers.push_back(std::move(H));
    }
}

}  // namespace

// ---- PlainModel ERNIE 5.5 delegation methods -----------------------------------------------------------------

void PlainModel::ernie_free(ErnieState* e) { delete e; }

bool PlainModel::load_ernie(std::string& err) {
    if (opt_.moe_top_k > 0 || opt_.moe_top_k_prefill > 0 || opt_.moe_top_k_core > 0) {
        std::fprintf(stderr, "xestrata plain: --moe-top-k: ERNIE 5.5's path routes the model's own count (ignored)\n");
        opt_.moe_top_k = opt_.moe_top_k_prefill = opt_.moe_top_k_core = 0;
    }
    try {
        ernie_.reset(new ErnieState());
        ErnieState& E = *ernie_;
        E.owner = this;

        // Detect source kind: official safetensors dir vs Maya-GGUF (`ernie55`) vs XQ-Uncensored (`ernie5_5`)
        const bool is_dir = std::filesystem::is_directory(opt_.gguf) && ernie5_5::is_ernie5_5_dir(opt_.gguf);
        std::vector<int> compress_ratios;
        std::array<float, 4> mm_ranges_h = {0.0f, 0.0f, 0.0f, 0.0f};
        std::array<float, 4> mm_ts_h = {1.0f, 1.0f, 1.0f, 1.0f};
        bool have_mm_meta = false;

        if (is_dir) {
            E.src_kind = ErnieSourceKind::SafetensorsMx;
            const std::string cfg = read_text_file(opt_.gguf + "/config.json");
            if (cfg.empty()) throw std::runtime_error(opt_.gguf + ": cannot read config.json");
            if (!read_ernie55_config_json(cfg, spec_, err)) return false;
            compress_ratios = spec_.ernie_compress_ratios;
            E.st = std::make_unique<artifact::SafeTensorsDir>(opt_.gguf);
            std::string derr;
            E.direct_shards.open(E.st->shard_paths(), true, opt_.ernie_expert_ram_mib == 0, derr);
        } else {
            E.gguf = std::make_unique<GgufModel>(GgufModel::open(opt_.gguf));
            if (!read_model_spec(E.gguf->meta(), spec_, err)) return false;
            if (spec_.arch != ModelArch::Ernie55) {
                err = opt_.gguf + ": not an ERNIE 5.5 model (" + spec_.arch_name + ")";
                return false;
            }
            E.src_kind = spec_.ernie_maya_layout ? ErnieSourceKind::MayaGguf : ErnieSourceKind::XqGguf;
            compress_ratios = spec_.ernie_compress_ratios;
            if (E.src_kind == ErnieSourceKind::MayaGguf) {
                for (const std::string& name : E.gguf->meta().string_array("ernie55.raw_f8_e4m3"))
                    E.raw_f8_e4m3.insert(name);
            } else if (spec_.ernie_has_multimax_kv) {
                mm_ranges_h = spec_.ernie_multimax_ranges;
                mm_ts_h = spec_.ernie_multimax_ts;
                have_mm_meta = true;
            }
            std::vector<std::string> spaths;
            spaths.reserve(E.gguf->size());
            for (size_t i = 0; i < E.gguf->size(); ++i) spaths.push_back(E.gguf->shard(i).path());
            std::string derr;
            E.direct_shards.open(spaths, true, opt_.ernie_expert_ram_mib == 0, derr);
        }

        // Populate ERNIE geometry from ModelSpec
        E.d.layers = spec_.n_layer;
        E.d.hidden = spec_.n_embd;
        E.d.vocab = spec_.ernie_vocab_size > 0 ? spec_.ernie_vocab_size : 201216;
        E.d.heads = spec_.n_head > 0 ? spec_.n_head : 64;
        E.d.head_dim = spec_.ernie_head_dim_hca > 0 ? spec_.ernie_head_dim_hca : 576;
        E.d.q_lora = spec_.q_lora_rank > 0 ? spec_.q_lora_rank : 1536;
        E.d.o_groups = spec_.ernie_o_groups > 0 ? spec_.ernie_o_groups : 8;
        E.d.o_lora = spec_.ernie_o_lora_rank > 0 ? spec_.ernie_o_lora_rank : 1024;
        E.d.mla_heads = spec_.n_head > 0 ? spec_.n_head : 64;
        E.d.mla_q_lora = spec_.q_lora_rank > 0 ? spec_.q_lora_rank : 1536;
        E.d.kv_lora = spec_.kv_lora_rank > 0 ? spec_.kv_lora_rank : 512;
        E.d.rope = spec_.rope_dims > 0 ? spec_.rope_dims : 64;
        E.d.nope = spec_.key_length_mla > E.d.rope ? (spec_.key_length_mla - E.d.rope) : 192;
        E.d.v_head = spec_.value_length_mla > 0 ? spec_.value_length_mla : 256;
        E.d.idx_heads = spec_.idx_n_head > 0 ? spec_.idx_n_head : 64;
        E.d.idx_dim = spec_.idx_key_length > 0 ? spec_.idx_key_length : 128;
        E.d.dense_ffn = spec_.n_ff > 0 ? spec_.n_ff : 14336;
        E.d.shared_ffn = spec_.n_ff_shexp > 0 ? spec_.n_ff_shexp : 12288;
        E.d.latent = spec_.ernie_latent_moe > 0 ? spec_.ernie_latent_moe : 2048;
        E.d.expert_ffn = spec_.n_ff_exp > 0 ? spec_.n_ff_exp : 2048;
        E.d.experts = spec_.n_expert > 0 ? spec_.n_expert : 512;
        E.d.ratio = ErnieState::RATIO;
        E.eps = spec_.rms_eps > 0.0 ? static_cast<float>(spec_.rms_eps) : 1e-6f;
        E.situ_beta = spec_.situ_beta > 0.0 ? static_cast<float>(spec_.situ_beta) : 4.0f;
        E.situ_linear_beta = spec_.situ_linear_beta > 0.0 ? static_cast<float>(spec_.situ_linear_beta) : 25.0f;

        if (static_cast<int64_t>(compress_ratios.size()) != E.d.layers) {
            compress_ratios.assign(static_cast<size_t>(E.d.layers), ErnieState::RATIO);
            for (int64_t l = 6; l < E.d.layers; l += 7) compress_ratios[static_cast<size_t>(l)] = 0;
        }

        // Resolve --max-context auto (0) from available VRAM before layer KV allocation, then round up to RATIO=128.
        if (opt_.max_cells <= 0) {
            const int64_t cap = std::clamp<int64_t>(spec_.context_length > 0 ? spec_.context_length : 131072, 4096, 131072);
            int64_t picked = 32768;
            size_t vf = 0, vt = 0;
            if (strata::gpu::mem_info(&vf, &vt) && vf > (3ull << 30)) {
                const uint64_t kv_elem = (opt_.ernie_kv_format == "f32") ? 4ull
                                       : (opt_.ernie_kv_format == "bf16" || !opt_.ernie_fp8_quant) ? 2ull : 1ull;
                const uint64_t per_cell = static_cast<uint64_t>(E.d.layers) * 1024ull * kv_elem + 256ull;
                const uint64_t reserve = std::max<uint64_t>(3ull << 30, vt / 4);
                const uint64_t room = vf > reserve ? (vf - reserve) : 0;
                const int64_t fit = per_cell > 0 ? static_cast<int64_t>(room / per_cell / 1024 * 1024) : 32768;
                picked = std::clamp<int64_t>(fit, 4096, cap);
            }
            opt_.max_cells = std::min<int64_t>(picked, cap);
        }
        if (opt_.max_cells < 128) opt_.max_cells = 128;
        opt_.max_cells = ((opt_.max_cells + ErnieState::RATIO - 1) / ErnieState::RATIO) * ErnieState::RATIO;
        E.max_cells = opt_.max_cells;
        E.max_t = std::clamp<int>(
            static_cast<int>(opt_.prompt_chunk > 0 ? std::min<int64_t>(opt_.prompt_chunk, 1024) : opt_.max_t),
            std::max(8, opt_.max_t), static_cast<int>(std::min<int64_t>(E.max_cells, 1024)));
        E.attn_t = std::min<int>(E.max_t, ErnieState::ATTN_MICRO);
        E.idx_t = std::min<int>(E.attn_t, ErnieState::IDX_SLICE);
        E.layers_limit = opt_.ernie_layers;
        E.dump_dir = opt_.ernie_dump;
        E.fp8_quant = opt_.ernie_fp8_quant;
        E.act_fp8 = opt_.ernie_act_fp8;
        E.drop_os_cache = (opt_.ernie_expert_ram_mib == 0);
        E.profile = opt_.ernie_profile || flag_on(strata::env_get("ERNIE_PROFILE"), false) ||
                    strata::env_auto("PROMPT_PROFILE") == 1;
        E.pcie_frac = opt_.pcie_frac;

        if (opt_.ernie_kv_format == "f32") E.kv_mode = ErnieKvMode::f32;
        else if (opt_.ernie_kv_format == "bf16") E.kv_mode = ErnieKvMode::bf16;
        else if (opt_.ernie_kv_format == "fp8") E.kv_mode = ErnieKvMode::fp8;
        else if (!opt_.ernie_kv_format.empty())
            throw std::runtime_error("ernie5_5: unknown --kv-format " + opt_.ernie_kv_format);
        else
            E.kv_mode = E.fp8_quant ? ErnieKvMode::fp8 : ErnieKvMode::bf16;

        const char* src_tag = (E.src_kind == ErnieSourceKind::MayaGguf)
                                  ? "Maya-GGUF"
                                  : (E.src_kind == ErnieSourceKind::XqGguf ? "XQ-GGUF" : "MXFP4-ST");
        E.mode_label = std::string(src_tag) + (E.act_fp8 ? "+act_fp8" : "");
        E.kv_label = (E.kv_mode == ErnieKvMode::fp8) ? "fp8_ds_mla"
                                                     : (E.kv_mode == ErnieKvMode::bf16 ? "bf16" : "f32");

        E.cs = gpu::stream_create();
        E.copy_s = gpu::stream_create_copy();
        E.copyback_s = gpu::stream_create_copy();
        if (!E.cs || !E.copy_s || !E.copyback_s)
            throw std::runtime_error(std::string("ernie5_5 stream: ") + gpu::last_error());
        std::string gerr;
        if (!E.gemm.init(E.cs, 0, gerr)) throw std::runtime_error("ernie5_5 prefill::Gemm: " + gerr);
        E.gemm.prepare();

        E.stage_bytes = 64u << 20;
        E.stage = E.host<uint8_t>(E.stage_bytes);

        E.mx_cb = static_cast<size_t>(E.d.expert_ffn * E.d.latent / 2);
        E.mx_sb = static_cast<size_t>(E.d.expert_ffn * E.d.latent / 32);
        E.mx_bytes = 3 * (E.mx_cb + E.mx_sb);

        const int nl = (E.layers_limit > 0) ? static_cast<int>(std::min<int64_t>(E.layers_limit, E.d.layers))
                                            : static_cast<int>(E.d.layers);
        E.layers.resize(static_cast<size_t>(nl));
        for (int l = 0; l < nl; ++l) {
            E.layers[static_cast<size_t>(l)].dsa = (ernie5_5::attn_kind(compress_ratios[static_cast<size_t>(l)]) ==
                                                    ernie5_5::Attn::dsa);
            if (E.src_kind == ErnieSourceKind::MayaGguf) load_layer_maya_gguf(E, l, E.layers[static_cast<size_t>(l)], E.max_cells);
            else if (E.src_kind == ErnieSourceKind::XqGguf) load_layer_xq_gguf(E, l, E.layers[static_cast<size_t>(l)], E.max_cells);
            else load_layer_safetensors_mx(E, l, E.layers[static_cast<size_t>(l)], E.max_cells);
            std::fprintf(stderr, "\rxestrata (ernie5.5 %s): layer %d of %d loaded", src_tag, l + 1, nl);
        }
        std::fprintf(stderr, "\n");

        // Embeddings, final mHC contract, output norm, lm_head, multimax
        const int64_t N = E.d.hidden;
        if (E.src_kind == ErnieSourceKind::SafetensorsMx) {
            auto& st = *E.st;
            const auto ev = st.view("model.embed_tokens.weight", "BF16", {E.d.vocab, N});
            E.embed_type = kBF16;
            E.embed_host = ev.data;
            E.embed_row_bytes = static_cast<size_t>(N) * 2;
            const auto hv = st.view("lm_head.weight", "BF16", {E.d.vocab, N});
            uint16_t* lmw = E.dev<uint16_t>(static_cast<size_t>(E.d.vocab * N), &E.resident_bytes);
            E.upload(lmw, hv.data, hv.bytes);
            release_mapped_pages(hv.data, hv.bytes);
            E.lm_head = {ErnieLin::Kind::Bf16, lmw, nullptr, nullptr, nullptr, nullptr, -1, E.d.vocab, N, 0};

            auto st_v = [&](const std::string& name, int64_t n) -> float* {
                const auto v = st.view(name);
                std::vector<float> h(static_cast<size_t>(n));
                if (v.dtype == "F32") std::memcpy(h.data(), v.data, static_cast<size_t>(n) * 4);
                else {
                    const auto* b = reinterpret_cast<const uint16_t*>(v.data);
                    for (int64_t i = 0; i < n; ++i) h[static_cast<size_t>(i)] = bf16_to_f32(b[i]);
                }
                float* p = E.dev<float>(static_cast<size_t>(n), &E.resident_bytes);
                E.upload(p, h.data(), h.size() * 4);
                release_mapped_pages(v.data, v.bytes);
                return p;
            };
            E.out_norm = st_v("model.norm.weight", N);
            {
                const auto v = st.view("model.mhc_contract.hc_head_fn", "F32", {ErnieState::HC * N, ErnieState::HC});
                std::vector<float> h(static_cast<size_t>(ErnieState::HC * N * ErnieState::HC));
                const auto* s = reinterpret_cast<const float*>(v.data);
                for (int64_t i = 0; i < ErnieState::HC * N; ++i)
                    for (int64_t o = 0; o < ErnieState::HC; ++o)
                        h[static_cast<size_t>(o * ErnieState::HC * N + i)] = s[i * ErnieState::HC + o];
                E.head_fn = E.dev<float>(h.size(), &E.resident_bytes);
                E.upload(E.head_fn, h.data(), h.size() * 4);
                release_mapped_pages(v.data, v.bytes);
            }
            E.head_base = st_v("model.mhc_contract.hc_head_base", ErnieState::HC);
            {
                const auto v = st.view("model.mhc_contract.hc_head_scale", "F32", {1});
                std::memcpy(&E.head_scale, v.data, 4);
                release_mapped_pages(v.data, v.bytes);
            }
            E.mm_ranges = st_v("model.lm_head.multimax_ranges", 4);
            E.mm_ts = st_v("model.lm_head.multimax_ts", 4);
        } else if (E.src_kind == ErnieSourceKind::MayaGguf) {
            const GgufModel& gm = *E.gguf;
            const GgufSpan ev = gguf_require(gm, "model.embed_tokens.weight");
            E.embed_type = static_cast<int>(ev.info->type);
            E.embed_host = ev.ptr;
            E.embed_row_bytes = (E.embed_type == kBF16) ? static_cast<size_t>(N) * 2
                                                        : k::cpu::native_row_bytes(E.embed_type, N);
            E.lm_head = gguf_load_lin(E, gm, "lm_head.weight", E.d.vocab, N, true);
            E.out_norm = gguf_load_vec_f32(E, gm, "model.norm.weight", N);
            E.head_fn = gguf_load_f32_mat(E, gm, "model.mhc_contract.hc_head_fn", ErnieState::HC * N, ErnieState::HC,
                                          /*transpose_from_in_out=*/true);
            E.head_base = gguf_load_vec_f32(E, gm, "model.mhc_contract.hc_head_base", ErnieState::HC);
            E.head_scale = gguf_load_scalar_f32(gm, "model.mhc_contract.hc_head_scale");
            E.mm_ranges = gguf_load_vec_f32(E, gm, "model.lm_head.multimax_ranges", 4);
            E.mm_ts = gguf_load_vec_f32(E, gm, "model.lm_head.multimax_ts", 4);
        } else {
            // XQ-Uncensored (`ernie5_5`)
            const GgufModel& gm = *E.gguf;
            const GgufSpan ev = gguf_require(gm, "token_embd.weight");
            E.embed_type = static_cast<int>(ev.info->type);
            E.embed_host = ev.ptr;
            E.embed_row_bytes = (E.embed_type == kBF16) ? static_cast<size_t>(N) * 2
                                                        : k::cpu::native_row_bytes(E.embed_type, N);
            E.lm_head = gguf_load_lin(E, gm, "output.weight", E.d.vocab, N, false);
            E.out_norm = gguf_load_vec_f32(E, gm, "output_norm.weight", N);
            E.head_fn = gguf_load_f32_mat(E, gm, "output_hc_fn.weight", ErnieState::HC * N, ErnieState::HC,
                                          /*transpose_from_in_out=*/false);
            E.head_base = gguf_load_vec_f32(E, gm, "output_hc_base.weight", ErnieState::HC);
            E.head_scale = gguf_load_scalar_f32(gm, "output_hc_scale.weight");
            if (!have_mm_meta)
                throw std::runtime_error("ernie5_5 xq: missing ernie5_5.logit_multimax metadata");
            E.mm_ranges = E.dev<float>(4, &E.resident_bytes);
            E.mm_ts = E.dev<float>(4, &E.resident_bytes);
            E.upload(E.mm_ranges, mm_ranges_h.data(), 16);
            E.upload(E.mm_ts, mm_ts_h.data(), 16);
        }

        // RoPE tables
        {
            float hca[ErnieState::ROT / 2], dsa[ErnieState::ROT / 2];
            k::ernie5_5_rope_freqs(spec_.rope_base_swa > 0.0 ? spec_.rope_base_swa : 160000.0,
                                   ErnieState::ROT, 16.0, 65536, 32, 1, hca);
            k::ernie5_5_rope_freqs(spec_.rope_base > 0.0 ? spec_.rope_base : 8e6, ErnieState::ROT, 1.0, 65536,
                                   32, 1, dsa);
            E.inv_hca = E.dev<float>(ErnieState::ROT / 2, &E.resident_bytes);
            E.inv_dsa = E.dev<float>(ErnieState::ROT / 2, &E.resident_bytes);
            E.upload(E.inv_hca, hca, sizeof hca);
            E.upload(E.inv_dsa, dsa, sizeof dsa);
            std::vector<float> ones(static_cast<size_t>(E.d.head_dim), 1.0f);
            E.ones = E.dev<float>(ones.size(), &E.resident_bytes);
            E.upload(E.ones, ones.data(), ones.size() * 4);
        }

        // Determine actual routed expert blob sizes across loaded MoE layers (never pad GGUF IQ slots to MXFP4 size!)
        const int64_t n_moe = std::max<int64_t>(0, nl - 1);
        std::vector<size_t> layer_blob_bytes(static_cast<size_t>(n_moe), 0);
        E.max_blob_bytes = (n_moe > 0) ? 0u : E.mx_bytes;
        size_t sum_blob_bytes = 0;
        for (int64_t ml = 0; ml < n_moe; ++ml) {
            const size_t bb = E.layers[static_cast<size_t>(ml + 1)].blob_bytes;
            layer_blob_bytes[static_cast<size_t>(ml)] = bb;
            E.max_blob_bytes = std::max(E.max_blob_bytes, bb);
            sum_blob_bytes += bb;
        }
        if (E.max_blob_bytes == 0) E.max_blob_bytes = E.mx_bytes;
        const size_t avg_blob_bytes = (n_moe > 0 && sum_blob_bytes > 0)
                                          ? (sum_blob_bytes + static_cast<size_t>(n_moe) - 1) / static_cast<size_t>(n_moe)
                                          : E.max_blob_bytes;
        const size_t align = std::max<size_t>(4096, E.direct_shards.sector_alignment());
        E.ring_stride = ((E.max_blob_bytes + align - 1) / align) * align;

        // Reusable GEMM / dequant / MMQ / native_expert_grouped scratch
        // Scale prefill chunk, attention micro-batch, and ping-pong staging ring from reported free VRAM after
        // resident weights and KV cache (100% hardware-independent: smaller GPUs stay compact automatically).
        {
            size_t free_pre = 0, total_pre = 0;
            gpu::mem_info(&free_pre, &total_pre);
            const int64_t req_chunk = opt_.prompt_chunk > 0 ? opt_.prompt_chunk : 2048;
            if (free_pre >= (12ull << 30)) {
                const int64_t want_t = std::min<int64_t>({E.max_cells, req_chunk, 2048});
                if (want_t > E.max_t) E.max_t = static_cast<int>(want_t);
                // Use attn_t = 512 to halve FP8 weight dequant passes during attention projections; run_hca_gemm
                // sub-slices into 256-token strips internally so HCA KV tiles stay ~960 rows (1 tile at 32K).
                if (E.max_t >= 512) E.attn_t = 512;
                else if (E.max_t >= 256) E.attn_t = 256;
                E.d_ring_n = ErnieState::D_RING_MAX;
            } else if (free_pre >= (6ull << 30)) {
                if (E.max_t >= 256) E.attn_t = 256;
                E.d_ring_n = 8;
            } else {
                E.d_ring_n = ErnieState::D_RING;
            }
            E.idx_t = std::min<int>(E.attn_t, ErnieState::IDX_SLICE);
        }
        const int64_t T = E.max_t;
        const int T_a = E.attn_t;
        const int T_i = E.idx_t;
        E.w16_elems = 16ll << 20;
        E.x16_elems = 16ll << 20;
        E.x_pack_elems = std::max<int64_t>(8ll << 20, static_cast<int64_t>(T_a) * E.d.heads * E.d.head_dim);
        if (prefill::other_prefill_matrix(E.cs)) {
            // Keep enough space for the fixed three expert matrices and minimum HCA tile, even if the
            // budget asks for a smaller strip. The same arena backs shared Gemm, not a second allocation.
            const int64_t required = std::max({3 * E.d.latent * E.d.expert_ffn,
                                              32 * (std::min<int64_t>(T_a, 256) * E.d.heads + 2 * E.d.head_dim),
                                              128 * std::max({N, E.d.dense_ffn, E.d.shared_ffn, E.d.latent,
                                                              E.d.mla_heads * E.d.v_head})});
            const auto planned = PrefillVramBudget::for_stream(E.cs).plan_gemm_scratch_bytes(E.w16_elems * 2,
                                                                                          required * 2);
            if (planned > 0) E.w16_elems = std::min(E.w16_elems, std::max(required, static_cast<int64_t>(planned / 2)));
        }
        E.w16 = {E.dev<uint16_t>(static_cast<size_t>(E.w16_elems), &E.scratch_bytes),
                 static_cast<uint64_t>(E.w16_elems) * 2};
        E.x16 = {E.dev<uint16_t>(static_cast<size_t>(E.x16_elems), &E.scratch_bytes),
                 static_cast<uint64_t>(E.x16_elems) * 2};
        if (prefill::other_prefill_matrix(E.cs))
            E.gemm.init_external(E.cs, E.w16.bind(prefill::ActDtype::FP16, 1, E.w16_elems).as_f16(), E.w16_elems);
        E.x_pack = E.dev<float>(static_cast<size_t>(E.x_pack_elems), &E.scratch_bytes);
        E.tr_a = E.dev<float>(static_cast<size_t>(static_cast<int64_t>(T_a) * E.d.mla_heads * E.d.kv_lora),
                              &E.scratch_bytes);
        E.tr_b = E.dev<float>(static_cast<size_t>(static_cast<int64_t>(T_a) * E.d.mla_heads * E.d.kv_lora),
                              &E.scratch_bytes);
        E.d_hc_parts = E.dev<float>(size_t{32} * 32, &E.scratch_bytes);

        // Quantized linear + GGUF expert GPU/CPU scratch
        const int64_t max_q_in = std::max<int64_t>({N, E.d.dense_ffn, E.d.shared_ffn, E.d.mla_heads * E.d.v_head,
                                                    E.d.heads * E.d.head_dim / E.d.o_groups, E.d.latent, E.d.expert_ffn});
        E.d_q8_1_bytes = k::native_q8_1_bytes(static_cast<int>(max_q_in), 8);
        E.d_q8_1 = E.dev_bytes(E.d_q8_1_bytes, &E.scratch_bytes);
        E.d_exp_scratch_bytes = k::native_expert_scratch_bytes(16, E.d.expert_ffn);
        E.d_exp_scratch = E.dev_bytes(E.d_exp_scratch_bytes, &E.scratch_bytes);
        E.d_grp_ptr = E.dev<unsigned long long>(16, &E.scratch_bytes);
        E.d_grp_start = E.dev<int32_t>(17, &E.scratch_bytes);
        E.d_grp_dst = E.dev<int32_t>(16, &E.scratch_bytes);
        E.d_grp_tok = E.dev<int32_t>(16, &E.scratch_bytes);
        E.d_grp_cnt = E.dev<int32_t>(1, &E.scratch_bytes);
        {
            int32_t st1[17], dt1[16], tt1[16];
            for (int i = 0; i < 16; ++i) {
                st1[i] = i;
                dt1[i] = i;
                tt1[i] = 0;
            }
            st1[16] = 16;
            const int32_t cnt_k = 10;
            E.d_grp_start_t1 = E.dev<int32_t>(17, &E.scratch_bytes);
            E.d_grp_dst_t1 = E.dev<int32_t>(16, &E.scratch_bytes);
            E.d_grp_tok_t1 = E.dev<int32_t>(16, &E.scratch_bytes);
            E.d_grp_cnt_k = E.dev<int32_t>(1, &E.scratch_bytes);
            E.upload(E.d_grp_start_t1, st1, sizeof st1);
            E.upload(E.d_grp_dst_t1, dt1, sizeof dt1);
            E.upload(E.d_grp_tok_t1, tt1, sizeof tt1);
            E.upload(E.d_grp_cnt_k, &cnt_k, sizeof cnt_k);
        }
        if (n_moe > 0 && E.d.experts > 0) {
            const size_t n_tot = static_cast<size_t>(n_moe * E.d.experts);
            E.d_exp_ptrs = E.dev<uint64_t>(n_tot, &E.scratch_bytes);
            E.h_exp_ptrs.assign(n_tot, 0u);
            E.layer_gpu_readable.assign(static_cast<size_t>(n_moe), 0);
            E.exp_ptr_dirty.assign(static_cast<size_t>(n_moe), 0);
        }
        E.d_grp_out = E.dev<float>(static_cast<size_t>(16 * E.d.latent), &E.scratch_bytes);
        E.h_lat_cpu = E.host<float>(static_cast<size_t>(E.d.latent));
        E.h_cpu_out = E.host<float>(static_cast<size_t>(16 * E.d.latent));
        E.h_cpu_accum_pin = E.host<float>(static_cast<size_t>(E.d.latent));

        // Shared MMQ prefill context (GGUF IQ routed experts)
        const int64_t K = 10, P = T * K;
        const char* mmq_env = strata::env_get("PLAIN_MMQ");
        const bool mmq_off = (mmq_env != nullptr && mmq_env[0] == '0');
        E.use_mmq = (E.src_kind != ErnieSourceKind::SafetensorsMx) && prefill::mmq::chosen() && !mmq_off;
        if (E.use_mmq) {
            bool any_dup_x = false, any_dup_h = false;
            for (int64_t ml = 0; ml < n_moe; ++ml) {
                const auto& df = E.layers[static_cast<size_t>(ml + 1)].dev_fmt;
                const int ut = df.up_type >= 0 ? df.up_type : df.gu_type;
                if (df.gu_type == 10 || ut == 10) any_dup_x = true;
                if (df.d_type == 10) any_dup_h = true;
            }
            const int64_t xq_rows = std::max<int64_t>(P, ErnieState::EXP_MICRO);
            E.mmq_hq_cap_rows = std::min<int64_t>(xq_rows, 4096);
            E.d_mmq_xq_bytes = prefill::mmq::q8_bytes(xq_rows, E.d.latent) * (any_dup_x ? 2u : 1u);
            E.d_mmq_hq_bytes = prefill::mmq::q8_bytes(E.mmq_hq_cap_rows, E.d.expert_ffn) * (any_dup_h ? 2u : 1u);
            E.d_mmq_xq = E.dev_bytes(E.d_mmq_xq_bytes, &E.scratch_bytes);
            E.d_mmq_hq = E.dev_bytes(E.d_mmq_hq_bytes, &E.scratch_bytes);
            E.d_mmq_bounds = E.dev<int32_t>(2, &E.scratch_bytes);
            E.d_mmq_bounds_all = E.dev<int32_t>(static_cast<size_t>(E.d.experts + 2), &E.scratch_bytes);
            E.d_mmq_rbounds = E.dev<int32_t>(static_cast<size_t>(2 * E.d.experts + 4), &E.scratch_bytes);
            E.d_mmq_iota = E.dev<int32_t>(static_cast<size_t>(xq_rows), &E.scratch_bytes);
            E.d_mmq_r_ids = E.dev<int32_t>(static_cast<size_t>(xq_rows), &E.scratch_bytes);
            E.d_entry = E.dev<int32_t>(static_cast<size_t>(xq_rows), &E.scratch_bytes);
            E.d_tok_slot = E.dev<int32_t>(static_cast<size_t>(xq_rows), &E.scratch_bytes);
            E.d_mmq_wtab = E.dev<const uint8_t*>(static_cast<size_t>(E.d.experts), &E.scratch_bytes);
            E.d_parts = E.dev<float>(static_cast<size_t>(P * E.d.latent), &E.scratch_bytes);
            E.h_mmq_bounds = E.host<int32_t>(static_cast<size_t>(E.d.experts + 2));
            E.h_mmq_rbounds = E.host<int32_t>(static_cast<size_t>(2 * E.d.experts + 4));
            E.h_mmq_r_ids = E.host<int32_t>(static_cast<size_t>(xq_rows));
            E.h_entry = E.host<int32_t>(static_cast<size_t>(xq_rows));
            E.h_tok_slot = E.host<int32_t>(static_cast<size_t>(xq_rows));
            E.h_mmq_wtab = E.host<const uint8_t*>(static_cast<size_t>(E.d.experts));
            prefill::mmq::iota(E.d_mmq_iota, xq_rows, E.cs);
            // Warm / choose optimal MMQ tile forms once per distinct expert quant type pair
            std::unordered_set<int64_t> tuned_mmq;
            for (int64_t ml = 0; ml < n_moe; ++ml) {
                const auto& df = E.layers[static_cast<size_t>(ml + 1)].dev_fmt;
                const int ut = df.up_type >= 0 ? df.up_type : df.gu_type;
                if (!prefill::mmq::supported(df.gu_type) || !prefill::mmq::supported(ut) ||
                    !prefill::mmq::supported(df.d_type))
                    continue;
                const int64_t sig = (static_cast<int64_t>(df.gu_type) << 32) |
                                    (static_cast<int64_t>(ut) << 16) | static_cast<int64_t>(df.d_type);
                if (tuned_mmq.insert(sig).second) {
                    if (df.gu_type == ut) {
                        prefill::mmq::choose_forms(df.gu_type, 2 * E.d.expert_ffn, E.d.latent, 16, E.cs);
                    } else {
                        prefill::mmq::choose_forms(df.gu_type, E.d.expert_ffn, E.d.latent, 16, E.cs);
                        prefill::mmq::choose_forms(ut, E.d.expert_ffn, E.d.latent, 16, E.cs);
                    }
                    prefill::mmq::choose_forms(df.d_type, E.d.latent, E.d.expert_ffn, 16, E.cs);
                }
            }
        }

        // Staging rings (sector-aligned pinned host SSD ring + dedicated pinned DRAM staging ring + device ring)
        E.h_ring_raw = E.host<uint8_t>(static_cast<size_t>(ErnieState::RING) * E.ring_stride + align);
        const uintptr_t base_addr = reinterpret_cast<uintptr_t>(E.h_ring_raw);
        uint8_t* h_ring_aligned = reinterpret_cast<uint8_t*>((base_addr + align - 1) & ~(align - 1));
        E.h_dram_stage_raw = E.host<uint8_t>(static_cast<size_t>(ErnieState::RING) * E.ring_stride + align);
        const uintptr_t dram_base_addr = reinterpret_cast<uintptr_t>(E.h_dram_stage_raw);
        uint8_t* h_dram_aligned = reinterpret_cast<uint8_t*>((dram_base_addr + align - 1) & ~(align - 1));
        for (int i = 0; i < ErnieState::RING; ++i) {
            E.h_ring[i] = h_ring_aligned + static_cast<size_t>(i) * E.ring_stride;
            E.h_dram_stage[i] = h_dram_aligned + static_cast<size_t>(i) * E.ring_stride;
            if (!gpu::event_create(&E.ev_copy[i])) throw std::runtime_error("ernie5_5: event_create");
        }
        for (int i = 0; i < E.d_ring_n; ++i) {
            E.d_ring[i] = E.dev<uint8_t>(E.max_blob_bytes, &E.scratch_bytes);
            if (!gpu::event_create(&E.ev_comp[i])) throw std::runtime_error("ernie5_5: event_create");
        }
        for (int i = 0; i < 2; ++i) {
            if (!gpu::event_create(&E.ev_miss_copy[i]) || !gpu::event_create(&E.ev_miss_comp[i]))
                throw std::runtime_error("ernie5_5: event_create");
        }
        if (!gpu::event_create(&E.ev_decode_miss) || !gpu::event_create(&E.ev_prefill_evict) ||
            !gpu::event_create(&E.ev_route) || !gpu::event_create(&E.ev_lat_cpu) || !gpu::event_create(&E.ev_la) ||
            !gpu::event_create(&E.ev_copyback))
            throw std::runtime_error("ernie5_5: event_create");
        E.h_la_y = E.host<float>(static_cast<size_t>(N));
        E.h_la_shared = E.host<float>(static_cast<size_t>(N));
        E.h_route_id = E.host<int32_t>(16);
        E.h_route_w = E.host<float>(16);
        E.h_grp_stage = E.host<ErnieState::GrpStageSlot>(ErnieState::GRP_STAGE_SLOTS);
        for (int i = 0; i < ErnieState::GRP_STAGE_SLOTS; ++i) {
            E.grp_stage_busy[i] = false;
            if (!gpu::event_create(&E.ev_grp_stage[i])) throw std::runtime_error("ernie5_5: event_create");
        }

        // Window & micro-batch scratch
        const int64_t W = std::max(E.d.dense_ffn, E.d.shared_ffn);
        E.h_emb = E.host<float>(static_cast<size_t>(T * N));
        E.h_small = E.host<int32_t>(static_cast<size_t>(T * (1 + k::kStepCount) + T / ErnieState::RATIO + 4));
        E.h_grp_tok = E.host<int32_t>(static_cast<size_t>(P));
        E.h_grp_w = E.host<float>(static_cast<size_t>(P));
        E.h_hist = E.host<int32_t>(static_cast<size_t>(k::kPenaltyWindowCap));
        E.h_logits = E.host<float>(static_cast<size_t>(E.d.vocab));
        E.d_pos = E.dev<int32_t>(static_cast<size_t>(T), &E.scratch_bytes);
        E.d_steps_in = E.dev<int32_t>(static_cast<size_t>(T * k::kStepCount), &E.scratch_bytes);
        E.d_steps = E.dev<int32_t>(static_cast<size_t>(T * k::kStepCount), &E.scratch_bytes);
        E.d_bpos = E.dev<int32_t>(static_cast<size_t>(T / ErnieState::RATIO + 4), &E.scratch_bytes);
        E.d_rows = E.dev<int32_t>(static_cast<size_t>(P), &E.scratch_bytes);
        E.d_rid = E.dev<int32_t>(static_cast<size_t>(P), &E.scratch_bytes);
        E.d_tok_w = E.dev<float>(static_cast<size_t>(P), &E.scratch_bytes);
        E.d_topk = E.dev<int32_t>(static_cast<size_t>(T_a) * static_cast<size_t>(ErnieState::TOPK), &E.scratch_bytes);
        E.d_ids = E.dev<int32_t>(static_cast<size_t>(T_a) * static_cast<size_t>(ErnieState::TOPK + ErnieState::WINDOW),
                                 &E.scratch_bytes);

        E.hs = E.dev<float>(static_cast<size_t>(T * ErnieState::HC * N), &E.scratch_bytes);
        E.mixes = E.dev<float>(static_cast<size_t>(T * ErnieState::MIX), &E.scratch_bytes);
        E.post = E.dev<float>(static_cast<size_t>(T * ErnieState::HC), &E.scratch_bytes);
        E.comb = E.dev<float>(static_cast<size_t>(T * ErnieState::HC * ErnieState::HC), &E.scratch_bytes);
        E.y = E.dev<float>(static_cast<size_t>(T * N), &E.scratch_bytes);
        E.x = E.dev<float>(static_cast<size_t>(T * N), &E.scratch_bytes);
        E.f = E.dev<float>(static_cast<size_t>(T * N), &E.scratch_bytes);

        E.qr = E.dev<float>(static_cast<size_t>(static_cast<int64_t>(T_a) * E.d.q_lora), &E.scratch_bytes);
        E.q = E.dev<float>(static_cast<size_t>(static_cast<int64_t>(T_a) * E.d.heads * E.d.head_dim), &E.scratch_bytes);
        E.qpe = E.dev<float>(static_cast<size_t>(static_cast<int64_t>(T_a) * E.d.mla_heads * E.d.rope), &E.scratch_bytes);
        E.qlat = E.dev<float>(static_cast<size_t>(static_cast<int64_t>(T_a) * E.d.mla_heads * E.d.kv_lora),
                              &E.scratch_bytes);
        E.o = E.dev<float>(static_cast<size_t>(static_cast<int64_t>(T_a) * E.d.heads * E.d.head_dim), &E.scratch_bytes);
        E.o2 = E.dev<float>(static_cast<size_t>(static_cast<int64_t>(T_a) * E.d.heads * E.d.head_dim), &E.scratch_bytes);
        E.z = E.dev<float>(static_cast<size_t>(static_cast<int64_t>(T_a) * E.d.o_groups * E.d.o_lora), &E.scratch_bytes);
        E.gt = E.dev<float>(static_cast<size_t>(static_cast<int64_t>(T_a) * E.d.mla_heads * E.d.v_head),
                            &E.scratch_bytes);
        E.kvl = E.dev<float>(static_cast<size_t>(static_cast<int64_t>(T_a) * (E.d.kv_lora + E.d.rope)), &E.scratch_bytes);
        E.chunk_ckv = E.dev<float>(static_cast<size_t>(static_cast<int64_t>(T_a) * E.d.head_dim), &E.scratch_bytes);
        E.chunk_cscore = E.dev<float>(static_cast<size_t>(static_cast<int64_t>(T_a) * E.d.head_dim), &E.scratch_bytes);
        E.chunk_crows = E.dev<float>(static_cast<size_t>(static_cast<int64_t>(T_a) * E.d.head_dim), &E.scratch_bytes);
        E.chunk_comp = E.dev<float>(static_cast<size_t>(static_cast<int64_t>(T_a / ErnieState::RATIO + 2) * E.d.head_dim),
                                    &E.scratch_bytes);
        E.chunk_crows_p = E.dev_bytes(static_cast<size_t>(T_a) * E.hca_row_bytes(), &E.scratch_bytes);
        E.chunk_comp_p = E.dev_bytes(static_cast<size_t>(T_a / ErnieState::RATIO + 2) * E.hca_row_bytes(),
                                     &E.scratch_bytes);
        E.dsa_lat = E.dev<float>(static_cast<size_t>(static_cast<int64_t>(T_a) * E.d.kv_lora), &E.scratch_bytes);
        E.dsa_pe = E.dev<float>(static_cast<size_t>(static_cast<int64_t>(T_a) * E.d.rope), &E.scratch_bytes);

        E.iq = E.dev<float>(static_cast<size_t>(static_cast<int64_t>(T_a) * E.d.idx_heads * E.d.idx_dim),
                            &E.scratch_bytes);
        E.ik = E.dev<float>(static_cast<size_t>(static_cast<int64_t>(T_a) * E.d.idx_dim), &E.scratch_bytes);
        E.ik_rot = E.dev<float>(static_cast<size_t>(static_cast<int64_t>(T_a) * E.d.idx_dim), &E.scratch_bytes);
        E.iw = E.dev<float>(static_cast<size_t>(static_cast<int64_t>(T_a) * E.d.idx_heads), &E.scratch_bytes);
        E.iw_sc = E.dev<float>(static_cast<size_t>(static_cast<int64_t>(T_a) * E.d.idx_heads), &E.scratch_bytes);
        E.iq_bf16 = E.dev<uint16_t>(static_cast<size_t>(static_cast<int64_t>(T_a) * E.d.idx_heads * E.d.idx_dim),
                                    &E.scratch_bytes);
        E.iq_fp8 = E.dev<uint8_t>(static_cast<size_t>(static_cast<int64_t>(T_a) * E.d.idx_heads * E.d.idx_dim),
                                  &E.scratch_bytes);
        E.scores = E.dev<float>(static_cast<size_t>(static_cast<int64_t>(T_i) * E.max_cells), &E.scratch_bytes);

        const int64_t T_glu = std::min<int64_t>(T, ErnieState::GLU_MICRO);
        const int64_t T_exp = std::min<int64_t>(T, ErnieState::EXP_MICRO);
        E.gu = E.dev<float>(static_cast<size_t>(T_glu * 2 * W), &E.scratch_bytes);
        E.act = E.dev<float>(static_cast<size_t>(T_glu * W), &E.scratch_bytes);
        E.shared = E.dev<float>(static_cast<size_t>(T * N), &E.scratch_bytes);
        E.rlog = E.dev<float>(static_cast<size_t>(T * 2 * E.d.experts), &E.scratch_bytes);
        E.rw = E.dev<float>(static_cast<size_t>(P), &E.scratch_bytes);
        E.lat = E.dev<float>(static_cast<size_t>(T * E.d.latent), &E.scratch_bytes);
        E.r = E.dev<float>(static_cast<size_t>(T * E.d.latent), &E.scratch_bytes);
        E.xs = E.dev<float>(static_cast<size_t>(T_exp * E.d.latent), &E.scratch_bytes);
        E.gus = E.dev<float>(static_cast<size_t>(T_exp * 2 * E.d.expert_ffn), &E.scratch_bytes);
        E.as = E.dev<float>(static_cast<size_t>(T_exp * E.d.expert_ffn), &E.scratch_bytes);
        E.ys = E.dev<float>(static_cast<size_t>(T_exp * E.d.latent), &E.scratch_bytes);
        E.h_moe_dec = E.dev<float>(static_cast<size_t>(16 * E.d.expert_ffn), &E.scratch_bytes);
        E.hmix = E.dev<float>(ErnieState::HC, &E.scratch_bytes);
        E.logits = E.dev<float>(static_cast<size_t>(E.d.vocab), &E.scratch_bytes);
        E.d_hist = E.dev<int32_t>(static_cast<size_t>(k::kPenaltyWindowCap), &E.scratch_bytes);
        E.d_sample_out = E.dev<int32_t>(1, &E.scratch_bytes);
        E.d_cand = E.dev<k::SampleCandidates>(1, &E.scratch_bytes);

        E.gemm.settle();
        if (!E.dump_dir.empty()) {
            std::ofstream meta(E.dump_dir + "/meta.txt");
            meta << "max_cells " << E.max_cells << "\nlayers " << nl << "\n";
        }

        // Optional DSpark draft head before sizing VRAM expert tier so draft head weights are accounted for
        try_load_ernie_drafter(E, opt_);

        // ---- 3-Tier Expert Cache Sizing (hardware-independent: from GPU & host reports)
        E.total_experts = n_moe * E.d.experts;
        if (n_moe > 0) {
            E.expert_freq = std::vector<std::atomic<uint64_t>>(static_cast<size_t>(E.total_experts));
            for (auto& c : E.expert_freq) c.store(0, std::memory_order_relaxed);

            size_t free_b = 0, total_b = 0;
            gpu::mem_info(&free_b, &total_b);
            const uint64_t max_piece = max_alloc_bytes();
            const int64_t res_mib = opt_.reserve_mib >= 0 ? opt_.reserve_mib : 512;
            const uint64_t req_res = res_mib > 0 ? (static_cast<uint64_t>(res_mib) << 20) : 0;
            const uint64_t res = total_b > 0 ? std::min<uint64_t>(req_res, total_b / 8) : req_res;
            uint64_t vram_budget = free_b > res ? free_b - res : 0;
            if (opt_.ernie_expert_vram_mib >= 0)
                vram_budget = std::min<uint64_t>(vram_budget, static_cast<uint64_t>(opt_.ernie_expert_vram_mib) << 20);
            else if (opt_.vram_experts_gb >= 0.0)
                vram_budget = std::min<uint64_t>(vram_budget, static_cast<uint64_t>(opt_.vram_experts_gb * 1073741824.0));
            const int64_t want_vram = (opt_.expert_slots >= 0)
                                          ? std::min<int64_t>(opt_.expert_slots, static_cast<int64_t>(vram_budget / avg_blob_bytes))
                                          : static_cast<int64_t>(vram_budget / avg_blob_bytes);
            std::string cerr;
            E.vram_tier.init(want_vram, n_moe, E.d.experts, layer_blob_bytes, max_piece, cerr);
            size_t actual_vram_bytes = 0;
            for (int64_t ml = 0; ml < n_moe; ++ml) {
                const int64_t cnt = E.vram_tier.hi[static_cast<size_t>(ml)] - E.vram_tier.lo[static_cast<size_t>(ml)];
                actual_vram_bytes += static_cast<size_t>(cnt) * layer_blob_bytes[static_cast<size_t>(ml)];
            }
            E.vram_cache_bytes = actual_vram_bytes;

            // Tier 2 DRAM cache (sector-aligned slots for Track H DirectFile + Copyback + Lookahead).
            // When host RAM comfortably holds all experts (not just total - VRAM), cap at total_experts so every
            // expert loaded once into pinned DRAM stays there without needing D2H copyback on VRAM eviction or
            // re-reading from NVMe on subsequent prefill chunks.
            const int64_t rem_experts = std::max<int64_t>(0, E.total_experts - E.vram_tier.n_slots);
            uint64_t dram_budget = 0;
            detail::HostMemory hm{};
            const bool have_hm = detail::host_available_memory(hm);
            const uint64_t base_headroom = detail::ram_headroom(16ull << 30);
            const uint64_t headroom = have_hm ? std::max<uint64_t>(base_headroom, hm.available / 8) : base_headroom;
            if (opt_.ernie_expert_ram_mib == 0) {
                dram_budget = 0;
            } else if (opt_.ernie_expert_ram_mib > 0) {
                dram_budget = static_cast<uint64_t>(opt_.ernie_expert_ram_mib) << 20;
            } else if (opt_.ram_experts_gb >= 0.0) {
                dram_budget = static_cast<uint64_t>(opt_.ram_experts_gb * 1073741824.0);
            } else if (have_hm && hm.available > headroom) {
                dram_budget = hm.available - headroom;
            }
            const int64_t budget_slots = static_cast<int64_t>(dram_budget / E.ring_stride);
            const int64_t want_dram =
                (budget_slots >= E.total_experts) ? E.total_experts : std::min<int64_t>(rem_experts, budget_slots);
            const uint64_t dram_bytes = static_cast<uint64_t>(want_dram) * E.ring_stride;
            const uint64_t ssd_rem =
                static_cast<uint64_t>(std::max<int64_t>(0, E.total_experts - std::max(E.vram_tier.n_slots, want_dram))) *
                E.ring_stride;
            // When O_DIRECT shards bypass the OS page cache, remaining SSD-only experts do not compete with host
            // page-locked DRAM for OS page-cache headroom.
            const uint64_t in_place_bytes = E.direct_shards.any_direct() ? 0u : ssd_rem;
            std::string pin_why;
            bool do_pin = false;
            if (want_dram > 0 && have_hm) {
                do_pin = detail::resident_pin_fits(dram_bytes, in_place_bytes, headroom, hm.available, pin_why);
                if (const char* penv = strata::env_get("RESIDENT_PIN")) {
                    if (penv[0] == '1') do_pin = true;
                    else if (penv[0] == '0') do_pin = false;
                }
            }
            // Always allocate bounded DramCache when budget > 0 so Track H Step 2/3/5 (DirectFile + Lookahead +
            // VramCopybackQueue + IdlePreloader) operate without double-caching in OS page cache.
            if (want_dram > 0) {
                if (do_pin) gpu::pin_reserve_take();
                E.dram_tier.init(want_dram, n_moe, E.total_experts, E.ring_stride, align, do_pin);
                if (do_pin) gpu::pin_reserve_release();
                E.dram_cache_bytes = static_cast<size_t>(E.dram_tier.n_slots) * E.ring_stride;
            }
            E.kernels_read_host = E.dram_tier.pinned && !E.dram_tier.raw_chunks.empty();
            if (E.kernels_read_host) {
                for (void* p : E.dram_tier.raw_chunks) {
                    if (!gpu::kernels_read_host(p)) {
                        E.kernels_read_host = false;
                        break;
                    }
                }
            }

            // CPU ExpertPool for GGUF IQ formats (zero-copy DRAM hits run on CPU in parallel with GPU!)
            if (E.src_kind != ErnieSourceKind::SafetensorsMx && k::cpu::native_experts_available() &&
                opt_.pcie_frac < 0.999) {
                E.cpu_pool = std::make_unique<k::cpu::ExpertPool>(opt_.pool_workers, opt_.pool_tasks,
                                                                  opt_.pool_host_works);
                E.use_cpu_pool = true;
            }

            // Multi-GPU helper tiers (--expert-cache-device1..3)
            init_ernie_helpers(E, opt_, n_moe);

            // Start Track H 5-step scheduler threads (Steps 1, 2, 3, 5)
            E.start_schedulers();
        }

        if (!E.cpu_pool && E.max_t >= 32 && prefill::other_prefill_opt())
            E.embed_pool = std::make_unique<k::cpu::ExpertPool>(opt_.pool_workers, false, true, 0,
                                                                opt_.pool_tasks, /*generic=*/true);

        // Mirror top-level PlainModel fields so plain_generate.cpp / plain_serve.cpp see exact model metadata
        n_vocab_ = E.d.vocab;
        n_moe_ = n_moe;
        has_mtp_ = E.drafter.loaded;
        n_mtp_ = E.drafter.loaded ? std::min(opt_.spec - 1, std::max(1, E.drafter.block_size - 1)) : 0;

        const double gib = 1073741824.0;
        std::fprintf(stderr,
                     "xestrata (ernie5.5): mode=%s kv=%s | resident=%.2f GiB kv=%.2f GiB scratch=%.2f GiB | "
                     "experts=%lld: VRAM=%lld (%.2f GiB) DRAM=%lld (%.2f GiB, %s) direct=%d mmq=%d cpu_pool=%d\n",
                     E.mode_label.c_str(), E.kv_label.c_str(), static_cast<double>(E.resident_bytes) / gib,
                     static_cast<double>(E.kv_bytes) / gib, static_cast<double>(E.scratch_bytes) / gib,
                     static_cast<long long>(E.total_experts), static_cast<long long>(E.vram_tier.n_slots),
                     static_cast<double>(E.vram_cache_bytes) / gib, static_cast<long long>(E.dram_tier.n_slots),
                     static_cast<double>(E.dram_cache_bytes) / gib, E.dram_tier.pinned ? "pinned" : "direct-dram",
                     E.direct_shards.any_direct() ? 1 : 0, E.use_mmq ? 1 : 0, E.use_cpu_pool ? 1 : 0);
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        ernie_.reset();
        return false;
    }
}

bool PlainModel::ernie_reset(std::string& err) {
    try {
        ErnieState& E = *ernie_;
        E.cur_pos = 0;
        E.pending_tok = -1;
        E.pending_pos = 0;
        E.pending_drafts.clear();
        E.pending_draft_dists.clear();
        for (auto& L : E.layers) L.tail_len = 0;
        E.drafter.ctx_pos = 0;
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

bool PlainModel::ernie_forward(const int32_t* tokens, int T, int64_t pos, int32_t* out, float* logits,
                               std::string& err) {
    return ernie_->forward_window(tokens, T, pos, /*want_all_logits=*/true, out, logits, err);
}

bool PlainModel::ernie_spec_start(int32_t first, int64_t pos, std::string& err, bool no_mtp) {
    ErnieState& E = *ernie_;
    E.pending_tok = first;
    E.pending_pos = pos;
    E.pending_drafts.clear();
    E.pending_draft_dists.clear();
    if (!no_mtp && E.drafter.loaded && opt_.spec > 1) {
        const auto td0 = Clock::now();
        draft_tokens_dspark(E, first, pos, std::min(opt_.spec - 1, std::max(1, E.drafter.block_size - 1)),
                            opt_.coupled_draft, E.pending_drafts, E.pending_draft_dists);
        E.spec_ms_draft += ms_since(td0);
    }
    (void) err;
    return true;
}

bool PlainModel::ernie_spec_step(const std::vector<int32_t>& stop, int64_t limit, int32_t* emitted, int& n_emit,
                                 float* logits, std::string& err, const int32_t* follow, const int32_t* ext, int n_ext,
                                 bool ext_only) {
    ErnieState& E = *ernie_;
    n_emit = 0;
    if (E.pending_tok < 0 || limit <= 0) return true;

    std::vector<int32_t> win;
    win.push_back(E.pending_tok);
    if (ext && n_ext > 0) {
        const int take = std::min<int>(n_ext, std::max(0, E.max_t - 1));
        for (int i = 0; i < take; ++i) win.push_back(ext[i]);
    } else if (!ext_only && !E.pending_drafts.empty()) {
        const int take = std::min<int>(static_cast<int>(E.pending_drafts.size()), std::max(0, E.max_t - 1));
        for (int i = 0; i < take; ++i) win.push_back(E.pending_drafts[static_cast<size_t>(i)]);
    }
    int T = static_cast<int>(win.size());
    const auto pcut = strata::program::cut_window_at_phase(phase_sampling_, cur_phase_, win.data(), T);
    if (pcut.T < T) {
        win.resize(static_cast<size_t>(pcut.T));
        T = pcut.T;
    }
    if (pcut.split_bonus) {
        const auto bsp = strata::program::resolve_phase_sampling(base_sampler_, phase_sampling_, pcut.bonus_phase,
                                                                 phase_grammar_, phase_hist_n_);
        if (!strata::program::same_phase_sampling(E.sampler, bsp)) ernie_set_bonus_sampler(&bsp);
        else ernie_set_bonus_sampler(nullptr);
    } else {
        ernie_set_bonus_sampler(nullptr);
    }
    const int64_t pos0 = E.pending_pos;

    if (T > 1) E.save_hca_rollback_fast(pos0, T);

    std::vector<int32_t> picked(static_cast<size_t>(T), 0);
    std::vector<float> tmp_logits;
    float* log_dst = logits;
    if (logits && T > 1) {
        tmp_logits.resize(static_cast<size_t>(T) * static_cast<size_t>(E.d.vocab));
        log_dst = tmp_logits.data();
    }
    const bool sampled = !E.sampler.greedy && E.sampler.temperature > 0.0f;
    const bool from_dspark = (ext == nullptr || n_ext <= 0) && !ext_only && !E.pending_draft_dists.empty();
    int valid_trav_nd = 0;
    if (sampled && opt_.coupled_draft && strata::core::draft_verify_traversal_active() && from_dspark &&
        follow == nullptr && T > 1) {
        const int cap_d = std::min(T - 1, static_cast<int>(E.pending_draft_dists.size()));
        while (valid_trav_nd < cap_d &&
               strata::spec::draft_dist_binds(E.pending_draft_dists[static_cast<size_t>(valid_trav_nd)], E.sampler.seed,
                                              static_cast<uint64_t>(pos0 + valid_trav_nd),
                                              win[static_cast<size_t>(valid_trav_nd) + 1u], E.d.vocab)) {
            ++valid_trav_nd;
        }
    }
    const auto tc0 = Clock::now();
    bool fwd_ok = false;
    {
        struct ErnieCandGuard {
            bool& flag;
            ~ErnieCandGuard() { flag = false; }
        } guard{E.capture_cands};
        E.capture_cands = (valid_trav_nd > 0);
        fwd_ok = E.forward_window(win.data(), T, pos0, /*want_all_logits=*/true, picked.data(), log_dst, err);
    }
    ernie_set_bonus_sampler(nullptr);
    if (!fwd_ok) return false;
    if (valid_trav_nd > 0 && static_cast<int>(E.h_cands.size()) >= T && T <= strata::spec::kTravMaxRows) {
        strata::spec::TargetRowView rows[strata::spec::kTravMaxRows];
        for (int t = 0; t < T; ++t) {
            rows[t].ids = E.h_cands[static_cast<size_t>(t)].ids;
            rows[t].val = E.h_cands[static_cast<size_t>(t)].val;
            rows[t].n = E.h_cands[static_cast<size_t>(t)].count;
        }
        (void) strata::spec::trav_verify_chain(win.data(), T, E.pending_draft_dists.data(), valid_trav_nd, rows,
                                               E.d.vocab, E.sampler.seed, static_cast<uint64_t>(pos0), picked.data());
    }
    E.spec_ms_check += ms_since(tc0);

    // Accept prefix matching drafted tokens
    int accepted = 0;
    for (int i = 0; i < T; ++i) {
        const int32_t tok = follow ? follow[i] : picked[static_cast<size_t>(i)];
        emitted[n_emit++] = tok;
        if (logits && T > 1) {
            std::memcpy(logits + static_cast<size_t>(n_emit - 1) * static_cast<size_t>(E.d.vocab),
                        tmp_logits.data() + static_cast<size_t>(i) * static_cast<size_t>(E.d.vocab),
                        static_cast<size_t>(E.d.vocab) * 4);
        }
        bool is_stop = false;
        for (int32_t s : stop)
            if (tok == s) is_stop = true;
        if (is_stop || n_emit >= limit) break;
        if (i + 1 < T && tok == win[static_cast<size_t>(i) + 1u]) {
            ++accepted;
        } else {
            break;
        }
    }

    if (T > 1) {
        ++E.spec_windows;
        E.spec_drafted += (T - 1);
        E.spec_accepted += accepted;
        if (accepted < T - 1) {
            // Fast GPU ring-slot restore (no replay unless the window crossed the RATIO=128 compression boundary).
            if (!E.restore_hca_rollback_fast(pos0, T, accepted)) {
                if (!E.forward_window(win.data(), accepted + 1, pos0, false, nullptr, nullptr, err)) return false;
            }
        }
    }

    advance_phase(emitted, n_emit);
    E.pending_pos = pos0 + accepted + 1;
    E.pending_tok = emitted[n_emit - 1];
    E.pending_drafts.clear();
    E.pending_draft_dists.clear();
    if (!ext_only && E.drafter.loaded && opt_.spec > 1) {
        const auto td0 = Clock::now();
        draft_tokens_dspark(E, E.pending_tok, E.pending_pos, std::min(opt_.spec - 1, std::max(1, E.drafter.block_size - 1)),
                            opt_.coupled_draft, E.pending_drafts, E.pending_draft_dists);
        E.spec_ms_draft += ms_since(td0);
    }
    return true;
}

size_t PlainModel::ernie_state_bytes(int64_t tokens) const {
    const ErnieState& E = *ernie_;
    const int64_t n = std::clamp<int64_t>(tokens, 0, E.max_cells);
    const size_t rb = E.hca_row_bytes();
    const int64_t n_comp = n / ErnieState::RATIO;
    size_t total = 0;
    for (const auto& L : E.layers) {
        if (!L.dsa) {
            total += sizeof(int32_t);
            total += static_cast<size_t>(ErnieState::RATIO * E.d.head_dim) * 4 * 2;
            total += static_cast<size_t>(ErnieState::WINDOW) * rb;
            total += static_cast<size_t>(n_comp) * rb;
        } else if (E.kv_mode == ErnieKvMode::f32) {
            total += static_cast<size_t>(n * (E.d.kv_lora + E.d.rope + E.d.idx_dim)) * 4;
        } else if (E.kv_mode == ErnieKvMode::bf16) {
            total += static_cast<size_t>(n * (E.d.kv_lora + E.d.rope + E.d.idx_dim)) * 2;
        } else {
            total += static_cast<size_t>(n) * (656 + 132);
        }
    }
    return total;
}

bool PlainModel::ernie_save_state(int64_t tokens, Snapshot& snap, std::string& err) {
    try {
        ErnieState& E = *ernie_;
        if (!gpu::stream_sync(E.cs)) throw std::runtime_error(gpu::last_error());
        const int64_t n = std::clamp<int64_t>(tokens, 0, E.max_cells);
        const size_t rb = E.hca_row_bytes();
        const int64_t n_comp = n / ErnieState::RATIO;
        snap.tokens = n;
        snap.parts.clear();
        snap.typesize.clear();

        auto push_dev = [&](const void* src, size_t bytes, uint8_t ts) {
            std::vector<uint8_t> buf(bytes);
            if (bytes > 0) E.download(buf.data(), src, bytes);
            snap.parts.push_back(std::move(buf));
            snap.typesize.push_back(ts);
        };

        for (const auto& L : E.layers) {
            if (!L.dsa) {
                std::vector<uint8_t> meta(sizeof(int32_t));
                const int32_t tl = L.tail_len;
                std::memcpy(meta.data(), &tl, sizeof tl);
                snap.parts.push_back(std::move(meta));
                snap.typesize.push_back(0);
                const size_t tail_b = static_cast<size_t>(ErnieState::RATIO * E.d.head_dim) * 4;
                push_dev(L.tail_kv, tail_b, 4);
                push_dev(L.tail_score, tail_b, 4);
                const uint8_t hca_ts = (E.kv_mode == ErnieKvMode::f32) ? 4 : (E.kv_mode == ErnieKvMode::bf16 ? 2 : 0);
                push_dev(L.win_ring, static_cast<size_t>(ErnieState::WINDOW) * rb, hca_ts);
                push_dev(L.comp, static_cast<size_t>(n_comp) * rb, hca_ts);
            } else if (E.kv_mode == ErnieKvMode::f32) {
                push_dev(L.latent_f32, static_cast<size_t>(n * E.d.kv_lora) * 4, 4);
                push_dev(L.k_pe_f32, static_cast<size_t>(n * E.d.rope) * 4, 4);
                push_dev(L.idx_keys_f32, static_cast<size_t>(n * E.d.idx_dim) * 4, 4);
            } else if (E.kv_mode == ErnieKvMode::bf16) {
                push_dev(L.latent_bf16, static_cast<size_t>(n * E.d.kv_lora) * 2, 2);
                push_dev(L.k_pe_bf16, static_cast<size_t>(n * E.d.rope) * 2, 2);
                push_dev(L.idx_keys_bf16, static_cast<size_t>(n * E.d.idx_dim) * 2, 2);
            } else {
                push_dev(L.kv_fp8, static_cast<size_t>(n) * 656, 0);
                push_dev(L.idx_keys_fp8, static_cast<size_t>(n) * 132, 0);
            }
        }
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

bool PlainModel::ernie_restore_state(const Snapshot& snap, std::string& err) {
    try {
        ErnieState& E = *ernie_;
        if (!gpu::stream_sync(E.cs)) throw std::runtime_error(gpu::last_error());
        const int64_t n = snap.tokens;
        if (n < 0 || n > E.max_cells) throw std::runtime_error("ernie5_5 restore: tokens out of range");
        const size_t rb = E.hca_row_bytes();
        const int64_t n_comp = n / ErnieState::RATIO;
        size_t pi = 0;
        auto pop_dev = [&](void* dst, size_t expect_bytes) {
            if (pi >= snap.parts.size() || snap.parts[pi].size() != expect_bytes)
                throw std::runtime_error("ernie5_5 restore: snapshot part size mismatch");
            if (expect_bytes > 0) E.upload(dst, snap.parts[pi].data(), expect_bytes);
            ++pi;
        };

        for (auto& L : E.layers) {
            if (!L.dsa) {
                if (pi >= snap.parts.size() || snap.parts[pi].size() != sizeof(int32_t))
                    throw std::runtime_error("ernie5_5 restore: bad HCA meta");
                int32_t tl = 0;
                std::memcpy(&tl, snap.parts[pi++].data(), sizeof tl);
                L.tail_len = tl;
                const size_t tail_b = static_cast<size_t>(ErnieState::RATIO * E.d.head_dim) * 4;
                pop_dev(L.tail_kv, tail_b);
                pop_dev(L.tail_score, tail_b);
                pop_dev(L.win_ring, static_cast<size_t>(ErnieState::WINDOW) * rb);
                pop_dev(L.comp, static_cast<size_t>(n_comp) * rb);
            } else if (E.kv_mode == ErnieKvMode::f32) {
                pop_dev(L.latent_f32, static_cast<size_t>(n * E.d.kv_lora) * 4);
                pop_dev(L.k_pe_f32, static_cast<size_t>(n * E.d.rope) * 4);
                pop_dev(L.idx_keys_f32, static_cast<size_t>(n * E.d.idx_dim) * 4);
            } else if (E.kv_mode == ErnieKvMode::bf16) {
                pop_dev(L.latent_bf16, static_cast<size_t>(n * E.d.kv_lora) * 2);
                pop_dev(L.k_pe_bf16, static_cast<size_t>(n * E.d.rope) * 2);
                pop_dev(L.idx_keys_bf16, static_cast<size_t>(n * E.d.idx_dim) * 2);
            } else {
                pop_dev(L.kv_fp8, static_cast<size_t>(n) * 656);
                pop_dev(L.idx_keys_fp8, static_cast<size_t>(n) * 132);
            }
        }
        if (pi != snap.parts.size()) throw std::runtime_error("ernie5_5 restore: trailing snapshot parts");
        E.cur_pos = n;
        E.pending_tok = -1;
        E.pending_drafts.clear();
        E.pending_draft_dists.clear();
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

int PlainModel::ernie_drafts() const {
    return (ernie_ && ernie_->drafter.loaded && opt_.spec > 1)
               ? std::min(opt_.spec - 1, std::max(1, ernie_->drafter.block_size - 1))
               : 0;
}

int PlainModel::ernie_window_drafts() const {
    if (!ernie_) return 0;
    if (ernie_->drafter.loaded) return std::max(0, std::min(ernie_->max_t, opt_.max_t) - 1);
    // VRAM-free N-gram speculation: default CopyEdit caused extra MoE VRAM evictions on streaming 512-expert tiers
    // (-4.5% on prose), so keep default decode at 0 drafts and allow a tight cap (<= 4 drafts) only when the user
    // explicitly opts into --ngram-chain and all routed experts fit in VRAM + host RAM (preventing SSD miss expansion).
    if (opt_.ngram_chain <= 0) return 0;
    const bool all_in_ram =
        (ernie_->src_kind != ErnieSourceKind::SafetensorsMx) &&
        (ernie_->dram_tier.n_slots >= ernie_->total_experts || ernie_->vram_tier.n_slots >= ernie_->total_experts);
    if (!all_in_ram) return 0;
    const int cap = std::min({ernie_->max_t, opt_.max_t, 5});   // at most 4 drafts (T <= 5)
    return std::max(0, cap - 1);
}

const std::vector<int32_t>& PlainModel::ernie_pending_drafts() const { return ernie_->pending_drafts; }

int64_t PlainModel::ernie_pending_pos() const { return ernie_->pending_pos; }

bool PlainModel::ernie_embed_token(int32_t tok, float* dst) const {
    if (!ernie_ || tok < 0 || tok >= ernie_->d.vocab) return false;
    ernie_->embed_lookup(&tok, 1, dst);
    return true;
}

void PlainModel::ernie_set_sampler(const strata::kernels::SamplerParams& sp) {
    ernie_->sampler = sp;
    ernie_->bonus_sampler_on = false;
}
void PlainModel::ernie_set_bonus_sampler(const strata::kernels::SamplerParams* sp) {
    if (sp != nullptr) {
        ernie_->bonus_sampler = *sp;
        ernie_->bonus_sampler_on = true;
    } else {
        ernie_->bonus_sampler_on = false;
    }
}

bool PlainModel::ernie_set_logit_bias(const std::vector<float>& bias, std::string& err) {
    try {
        ErnieState& E = *ernie_;
        if (bias.empty()) {
            E.d_logit_bias = nullptr;
            return true;
        }
        if (static_cast<int64_t>(bias.size()) != E.d.vocab)
            throw std::runtime_error("ernie5_5: logit bias length mismatch");
        if (!E.d_logit_bias) E.d_logit_bias = E.dev<float>(static_cast<size_t>(E.d.vocab), &E.scratch_bytes);
        E.upload(E.d_logit_bias, bias.data(), bias.size() * 4);
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

bool PlainModel::ernie_set_logit_bias_alt(const std::vector<float>& bias, std::string& err) {
    try {
        ErnieState& E = *ernie_;
        E.logit_bias_alt_on = !bias.empty();
        if (!E.logit_bias_alt_on) {
            E.logit_bias_alt_mask = 0;
            return true;
        }
        if (static_cast<int64_t>(bias.size()) != E.d.vocab)
            throw std::runtime_error("ernie5_5: alternate logit bias length mismatch");
        if (!E.d_logit_bias_alt) E.d_logit_bias_alt = E.dev<float>(static_cast<size_t>(E.d.vocab), &E.scratch_bytes);
        E.upload(E.d_logit_bias_alt, bias.data(), bias.size() * 4);
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

void PlainModel::ernie_set_logit_bias_alt_mask(uint64_t mask) {
    ernie_->logit_bias_alt_mask = mask;
}

bool PlainModel::ernie_set_allowed_rows(const uint32_t* rows, int T, std::string& err) {
    try {
        ErnieState& E = *ernie_;
        if (!rows || T <= 0) {
            E.d_allowed = nullptr;
            E.allowed_rows = 0;
            return true;
        }
        const size_t words = static_cast<size_t>((E.d.vocab + 31) / 32);
        const int cap = std::min(T, E.max_t);
        if (!E.d_allowed) E.d_allowed = E.dev<uint32_t>(static_cast<size_t>(E.max_t) * words, &E.scratch_bytes);
        E.upload(E.d_allowed, rows, static_cast<size_t>(cap) * words * sizeof(uint32_t));
        E.allowed_rows = cap;
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

bool PlainModel::ernie_set_history(const int32_t* tokens, int n, std::string& err) {
    (void) err;
    ErnieState& E = *ernie_;
    if (!tokens || n <= 0) E.history_host.clear();
    else E.history_host.assign(tokens, tokens + n);
    return true;
}

void PlainModel::ernie_set_pcie_frac(double f) { ernie_->pcie_frac = f; }

int64_t PlainModel::ernie_slots() const { return ernie_->vram_tier.n_slots; }
int64_t PlainModel::ernie_resident() const { return ernie_->vram_tier.n_slots; }
int64_t PlainModel::ernie_hits() const { return ernie_->stat_hits; }
int64_t PlainModel::ernie_misses() const { return ernie_->stat_misses; }
int64_t PlainModel::ernie_swaps() const { return ernie_->stat_swaps; }
int64_t PlainModel::ernie_offloaded() const { return ernie_->stat_offloaded; }
int64_t PlainModel::ernie_ram_reads() const { return ernie_->stat_ram_reads; }
int64_t PlainModel::ernie_file_reads() const { return ernie_->stat_file_reads; }
uint64_t PlainModel::ernie_file_read_bytes() const { return ernie_->stat_file_bytes; }
int64_t PlainModel::ernie_experts_ram() const { return ernie_->dram_tier.n_slots; }
uint64_t PlainModel::ernie_experts_ram_bytes() const { return ernie_->dram_cache_bytes; }
int64_t PlainModel::ernie_spec_windows() const { return ernie_->spec_windows; }
int64_t PlainModel::ernie_spec_drafted() const { return ernie_->spec_drafted; }
int64_t PlainModel::ernie_spec_accepted() const { return ernie_->spec_accepted; }
double PlainModel::ernie_spec_ms_check() const { return ernie_->spec_ms_check; }
double PlainModel::ernie_spec_ms_draft() const { return ernie_->spec_ms_draft; }
void PlainModel::ernie_print_profile() const {
    if (ernie_) ernie_->print_profile();
}

std::vector<int> PlainModel::ernie_helper_devices() const {
    std::vector<int> out;
    if (!ernie_) return out;
    for (const auto& h : ernie_->helpers) {
        if (h && h->device >= 0) out.push_back(h->device);
    }
    return out;
}

uint64_t PlainModel::ernie_helper_bytes() const {
    if (!ernie_) return 0;
    uint64_t total = 0;
    for (const auto& h : ernie_->helpers) {
        if (!h || h->device < 0) continue;
        total += static_cast<uint64_t>(h->cache.bytes());
        // Include workspace allocations on the helper device (~16 MiB) conservatively.
        total += static_cast<uint64_t>(16 * ernie_->d.latent) * 4ull +
                 static_cast<uint64_t>(ernie_->d.latent) * 4ull +
                 k::native_expert_scratch_bytes(16, ernie_->d.expert_ffn);
    }
    return total;
}

}  // namespace strata::core
