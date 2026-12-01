// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// include/strata/core/pinned.hpp - P2.S1: the host arena the expert weights live in.
//
// The expert weights do not fit in VRAM, so they stay in host memory: the CPU pool computes the missed experts
// from it and the copy engine streams the rest.  That makes this arena the engine's real working set, and it
// must say which backing it got, because the options differ in TLB reach and in copy bandwidth:
//
//   * LARGE PAGES (2 MB) - transparent huge pages via `madvise(MADV_HUGEPAGE)`.  34 GB at 4 KB pages is 8.3 million
//     TLB entries, which does not fit in any TLB.  THP needs no hugetlbfs pool to be reserved by the user.
//   * NORMAL PAGES - correct, and it must be REPORTED rather than silently accepted: an unregistered 4 KB-page
//     source copied at 4.3 GB/s against 14.4 GB/s on the B70's x8 link (the 2026-09-30-b70 record).
//
// The arena is ONE mapping registered for device copies, not host USM: the Level Zero driver refuses a single USM
// allocation above the device's max_mem_alloc_size (the VRAM size, 32.5 GB on the B70), which every model but the
// Coder exceeds, while registering an ordinary 51 GB mapping works and copies at the same rate as host USM.
#pragma once

#include "strata/core/on_device.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace strata::core {

/// LAYER SPLIT: the later GPUs that register the arena for copies too (PinnedArena::register_on), named before it is
/// made: its pieces are cut to the smallest largest allocation of these and the current device.
void arena_copy_devices(const std::vector<int>& devices);

/// Pure OS/GPU-independent non-local (WDDM shared) pinned-memory headroom calculation.
/// Under Windows WDDM, shared pinned host memory in a multi-GPU split (`is_split && n_gpus > 1`) is charged against
/// every GPU's non-local budget, so each GPU's effective ceiling is `budget / n_gpus`.
/// `in_use`: OS-reported non-local usage; `known_mapped`: this process's known pinned/staging bytes.
uint64_t nonlocal_pin_room(uint64_t budget, uint64_t in_use, uint64_t known_mapped,
                           int n_gpus, bool is_split) noexcept;

/// Whether an incremental pinned allocation of `piece_bytes` fits inside `top = budget / (is_split ? n_gpus : 1)`
/// with reserve `min(4 GiB, top / 10)`.  Returns true when `budget == 0` (no non-local OS cap, e.g. Linux).
bool nonlocal_may_take(uint64_t budget, uint64_t in_use, uint64_t known_mapped,
                       uint64_t piece_bytes, int n_gpus, bool is_split) noexcept;

/// Process-wide atomic non-local budget check + pinned allocation guard (serializes concurrent multi-GPU tier growth
/// under a single mutex so N threads cannot simultaneously pass the budget check and overrun WDDM by N chunks).
/// Re-reads the OS non-local budget on Windows, checks `nonlocal_may_take`, invokes `alloc_fn()`, and accounts for
/// `piece_bytes` on success.  On failure, sets `why` and returns false.
bool guarded_pin_alloc(int device, uint64_t piece_bytes, const std::function<bool()>& alloc_fn, std::string& why);

/// Decrement process-wide tracked pinned bytes when an allocation guarded by `guarded_pin_alloc` is freed.
void note_pin_released(uint64_t bytes) noexcept;

/// The bytes this process may still page-lock for engine device `device` (-1: the current one), registered for its
/// copies or host USM.
/// Windows (WDDM) charges them to the GPU's shared (non-local) memory budget, about half the RAM (and `budget / N`
/// across an N-GPU split), and past it refused the later device allocations (upstream #243: 28 GiB on a 63 GB PC;
/// #36, a 40 GiB arena on 64 GB that failed with OUT_OF_RESOURCES at the first prompt, looks the same): computed via
/// `nonlocal_pin_room`, or half the RAM through the same formula when DXGI does not say.  UINT64_MAX elsewhere (the
/// RAM checks decide).  `why` names the source.
uint64_t pin_room(int device, std::string& why);

enum class PageBacking { LargePages, NormalPages };

struct PinnedArena {
    void* base = nullptr;
    uint64_t capacity = 0;
    PageBacking backing = PageBacking::NormalPages;
    std::string note;              // why the backing is what it is, for the startup print
    uint64_t locked_bytes = 0;     // mlocked bytes (hold_in_place); registration does not use mlock
    uint64_t registered_bytes = 0; // bytes registered for device copies (the whole arena, or the constructor throws)
    uint64_t slice_bytes = 0;      // 0: one registration covers the arena
    int registered_slices = 0;

    PinnedArena() = default;
    // Throws DeviceError when the mapping or its registration fails.
    explicit PinnedArena(uint64_t bytes, uint64_t slice = 0);
    /// The same, its registrations for device copies ending only at `cuts` (offsets) where it must be split.
    PinnedArena(uint64_t bytes, uint64_t slice, const std::vector<uint64_t>& cuts);
    // The native pack loader's layer boundaries (`bounds`: each layer's start, then the end).  The mapping is
    // registered in pieces that end at `cuts` (the layer starts when empty) when it is larger than the device's
    // largest allocation, or, with `host_usm`, every layer is its own host USM block of its bytes plus `pad`: pinned
    // and readable by GPU kernels at the same address (a registered mapping is for copies only, and one host USM
    // block may not exceed max_mem_alloc_size).  The layers are then not adjacent: address them with `at`.
    PinnedArena(uint64_t bytes, const std::vector<uint64_t>& bounds, uint64_t pad = 0, bool host_usm = false,
                const std::vector<uint64_t>& cuts = {});
    PinnedArena(uint64_t bytes, const std::vector<uint64_t>& bounds, uint64_t max_pinned_bytes,
                const std::string& shared_file, uint64_t pack_hash, const std::vector<uint64_t>& cuts = {});
    /// Holds the shared file's population lock until publish_shared() or destruction. False: already complete.
    /// True with shared_missing() not empty: only those units (mark_shared_dropped's) are to be loaded again.
    bool begin_shared_population();
    void publish_shared();
    /// The units (one bit each, 1: not in the arena) begin_shared_population found dropped; empty: load it all.
    const std::vector<uint8_t>& shared_missing() const { return shared_missing_; }
    /// Records in the shared file's header that the units set in `bits` are no longer in the arena (the server takes
    /// their pages away once this engine has ended), so the next engine that maps it loads only those.  False (and
    /// `err`) without a shared file, or when `bits` does not fit the header.
    bool mark_shared_dropped(const std::vector<uint8_t>& bits, std::string& err);
    /// Where the arena starts in the shared file (its header before it).
    static uint64_t shared_header_bytes();
    /// Whether the shared arena `file` (a path, or on Windows "section:<name>", a page-file-backed section the server
    /// holds) holds an arena already: an engine filled it, or dropped part of it.  False: new and empty, or absent.
    static bool shared_filled(const std::string& file);
    std::vector<uint64_t> slice_starts;
    ~PinnedArena();
    PinnedArena(const PinnedArena&) = delete;
    PinnedArena& operator=(const PinnedArena&) = delete;

    /// Registers the arena for device copies on engine device `device` too (a layer split's later GPU): registered
    /// with one GPU's context only, it is pageable memory to the others, and a CUDA GPU copied from it at a fraction
    /// of the rate, blocking the host.  Released by the destructor.  False (and `err`) when the device refuses; the
    /// copies are then correct, only slower.
    bool register_on(int device, std::string& err);
    /// register_on's registration on `device` is kept (a layer split's later GPU, which copies from the arena for as
    /// long as the engine runs): to_host_usm refuses where that GPU is of another runtime
    void hold_registration(int device) { held_.push_back(device); }
    /// Whether register_on registered it on engine device `device` (and it is still so).
    bool registered_on(int device) const {
        for (const auto& o : other_reg_)
            if (o.first == device) return true;
        return false;
    }

    /// The one registered mapping (a private one with layer bounds) moved into host USM blocks, one per layer of its
    /// bytes plus `pad`, as the `host_usm` constructor makes them: GPU kernels can then read it (a registration for
    /// copies does not give that on every runtime).  A layer at a time, each layer's pages given back once copied, so
    /// the arena is never held twice.  False (and `err`) with the mapping and its registrations as they were.
    /// `ram_available` (issue #10): the RAM available now, read before each layer; a layer moves only while it leaves
    /// STRATA_HOST_USM_RESERVE_MIB (default 1024) of it.
    bool to_host_usm(uint64_t pad, std::string& err, const std::function<uint64_t()>& ram_available = {});
    /// #42: keeps the filled mapping's pages where they are while a Level Zero GPU has it registered for copies (an xe
    /// or i915 userptr): memory compaction moving one page made the driver map the whole registration again for the
    /// GPU, and with the IOMMU translating that ran past the driver's limit and faulted the copy engine.  Locked in RAM
    /// where vm.compact_unevictable_allowed is 0, else (a private mapping) pinned with io_uring's fixed buffers; a
    /// shared mapping (memfd) is moved even when pinned.  Says which in `note` (when `say`); Linux only.
    void hold_in_place(bool say = true);
    /// Dynamic unpin under RAM pressure: drains GPU queues, releases hold_in_place(), and unregisters tail registration
    /// pieces (`target_bytes` desired, 0 = all registered pieces) on single-mapping arenas. Unregistered pieces remain
    /// valid and readable (copied pageable, slightly slower). Returns bytes unregistered.
    uint64_t unpin_tail(uint64_t target_bytes, std::string& out_note);
    bool valid() const { return base != nullptr; }
    uint8_t* data() const { return (uint8_t*) base; }   // one mapping only: null for host USM blocks
    /// The byte at arena offset `off` (one mapping, or the host USM block of the layer that holds it).
    uint8_t* at(uint64_t off) const;
    std::vector<uint8_t*> layer_base;   // host USM blocks, one per layer (empty: one mapping)

private:
    void unmap(bool file_view);   // the mapping, if any; `file_view`: it maps the shared backing file
    bool release_hold();          // hold_in_place's lock or pins, gone; true when there was one
#if !defined(_WIN32)
    int pin_ring_ = -1;           // the io_uring whose fixed buffers pin the mapping (hold_in_place)
#endif
    int shared_fd_ = -1;
    bool shared_locked_ = false;
    std::vector<uint8_t> shared_missing_;
    // Windows' "section:<name>": a page-file-backed section the server made (serve/server.py's KeptArena), mapped
    // with its header; the header is read and written in the view, under a named mutex
    bool section_ = false;
#if defined(_WIN32)
    void* section_lock_ = nullptr;
#endif
    bool shared() const { return shared_fd_ >= 0 || section_; }
    bool header_io(void* p, uint64_t n, uint64_t off, bool write);
    void header_lock();
    void header_unlock();
    std::vector<uint64_t> bounds_;
    void* map_ = nullptr;          // the mapping `base` is aligned inside
    size_t map_bytes_ = 0;
    std::vector<void*> reg_;       // the starts of the mapping's registrations for device copies
    std::vector<std::pair<void*, size_t>> pieces_;   // what is registered (or host USM) on the first device
    std::vector<std::pair<int, std::vector<void*>>> other_reg_;   // register_on: a device, its registrations
    // the GPU whose runtime made the arena: its registrations, its host USM and their release are that runtime's,
    // whichever GPU is current when a later stage calls in (to_host_usm, the destructor)
    int owner_ = current_device();
    std::vector<int> held_;   // hold_registration's devices
};

struct LoadStats {
    double seconds = 0.0;
    // Loader fix: the two halves of `seconds`, both SUMMED OVER THE READER THREADS rather than wall clock, so
    // either can exceed `seconds` when the threads overlap.  They exist to separate the read from the copy and
    // the hash: an 8 MiB chunk that reaches the disk as ~2048 4 KiB reads spends its time in the first one.
    double read_seconds = 0.0;                  // inside the read call only: no seek, no copy, no hash
    double copy_seconds = 0.0;                  // memcpy + FNV-1a
    // A short read is not a slow load, it is a WRONG one: the caller must refuse the pack rather than run
    // on an arena whose tail was never written.  `seconds` alone cannot say that (it is -1.0 on failure, but
    // the caller's own check is on the REQUESTED byte count, which a refused read does not change).
    bool ok = true;                             // false: the load failed, see `error`
    std::string error;                          // why it failed, for the caller's message
    uint64_t bytes = 0;
    uint64_t layers = 0;
    std::vector<uint64_t> layer_checksums;      // one FNV-1a per layer
    double gib_per_second() const { return seconds > 0 ? (double) bytes / (1024.0 * 1024 * 1024) / seconds : 0.0; }
    // Aggregate rate of the readers WHILE THEY WERE INSIDE THE READ CALL: `bytes` over the mean per-thread
    // read time.  `gib_per_second()` above divides the same bytes by the wall clock of the whole loop, which
    // also contains the copy and the hash, so the two differ by how much of the loop was not I/O.
    double read_gib_per_second(int threads) const {
        if (read_seconds <= 0.0 || threads < 1) return 0.0;
        return (double) bytes / (1024.0 * 1024 * 1024) / (read_seconds / (double) threads);
    }
};

// Load `layers` layers of the expert arena into `dst` with `threads` readers, `chunk` bytes at a time.
// Each thread opens its own FILE* and seeks, avoiding a lock around a shared file position.
// Reads use fread() in chunks, then copy and hash each layer.
LoadStats load_experts(const std::string& path, uint8_t* dst, uint64_t blob_bytes, uint64_t blobs_per_layer,
                       uint64_t layers, int threads, uint64_t chunk);
/// Plan v0.3 P6: the same with one byte range per layer (`layer_off[L]`, `layer_bytes[L]` of the file), each
/// written to `layer_dst[L]`.
LoadStats load_experts_ranges(const std::string& path, const std::vector<uint8_t*>& layer_dst,
                              const std::vector<uint64_t>& layer_off, const std::vector<uint64_t>& layer_bytes,
                              int threads, uint64_t chunk);

// FNV-1a 64.  Per layer, so a corrupt or short read names WHICH layer rather than just failing a whole-file
// comparison - the same reason the Phase 1 tools report the first differing element.
uint64_t fnv1a64(const uint8_t* p, uint64_t n, uint64_t seed = 1469598103934665603ull);

// ---- the expert stream -----------------------------------------------------
//
// THIS IS THE NUMBER THE OBJECTIVE DEPENDS ON.  With one expert per stream, the design's own arithmetic is:
//
//     per token: E = 663.6 MB of expert weights, of which only the MISSES cross the bus
//     miss fraction (1 - h) x 663.6 MB / measured bandwidth = milliseconds per token
//
// So `h` (the VRAM hit rate, ~0.167 by design) is only worth anything if a per-expert transfer can actually
// reach the bus's bandwidth.  A 1,382,400-byte copy is SMALL, and if small copies run at a fraction of large
// ones then the architecture's central constant is wrong and no kernel optimisation can fix it.  That is what
// this measures: the same total bytes at several granularities, so the difference is visible.
struct StreamStats {
    double seconds = 0.0;
    uint64_t bytes = 0;
    uint64_t chunk = 0;
    double gib_per_second() const { return seconds > 0 ? (double) bytes / (1024.0 * 1024 * 1024) / seconds : 0.0; }
};

// Copy `bytes` from pinned host memory at `src` to a device buffer of `chunk` bytes, in `chunk`-sized
// transfers, `iters` times.  The destination is REUSED, so this measures the bus and not allocation.
StreamStats stream_bandwidth(const uint8_t* src, uint64_t bytes, uint64_t chunk, int iters);

}  // namespace strata::core
