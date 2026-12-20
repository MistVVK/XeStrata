// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// include/strata/core/expert_cache.hpp - R4: the VRAM-resident expert tier.
//
// **WHY THIS EXISTS, IN ONE PARAGRAPH.** The CPU expert pool is the engine's largest single cost: measured,
// **663.6 MB of expert bytes per token at ~40 GB/s = 16.2 ms**, on a token of ~53 ms, and `test_expert_pool`
// says the pipeline hides **1.055 ms of 19.035** - the CPU work is 96% exposed because the residual chain is
// strictly serial. The only way past it is to stop reading those bytes: put some of the 48 x 512 experts in
// VRAM and let the GPU compute them, so the CPU reads only the misses.
//
// **THE DESIGN IS SIZED AGAINST MEASUREMENTS, NOT AGAINST THE PLAN'S ASSUMPTIONS.**
//
//   * `h_expert` at 4,105 slots, **ten-fold leave-one-out: 0.6447 [0.6110, 0.6750]** (`tools/routing_kfold.py`).
//     The 0.6573 the README published is in-sample and 0.4720 measured a single-prompt CORPUS, not the metric.
//   * VRAM, measured on a live run rather than at startup: **6414 MiB free** with the engine at steady state,
//     against **5413 MiB** for 4,105 slots. It fits, with ~1 GB spare. `strata-device`'s planner agrees and says
//     FITS, but the planner runs before the dense arena exists, so the live figure is the one that counts.
//   * `h_layer` held-out is **0.0456** - only 4.6% of (layer, token) pairs have all ten experts resident - so
//     this cannot be a per-layer grouped kernel and the three-way split is not an optimisation.
//
// **WHAT THIS FILE IS TODAY.** It is the SLOT STORAGE and the RESIDENCY TABLE: it allocates the VRAM, fills it
// from the host arena or the mapped experts, and answers `(layer, expert) -> slot or -1`. The hit kernel and the
// hit/miss split are wired in both engines (`expert_hit_run`, `src/core/hit_hook.hpp`). Sizing is capacity-led
// in both: the engine asks the device for what is free after the weights, session and K/V, keeps the reserve
// `core::vram_room` reports, and takes the slots that fit; the expert source's RAM or the file supplies the
// copies. Both engines default to this auto tier; `--expert-cache 0` is the explicit off. A profile is an
// optional ranked head start. Without one, the adaptive tier in `expert_tier.hpp` fills the slots from the
// routing the run actually sees, so no profile has to be made by hand.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "strata/core/vmm.hpp"

namespace strata::gpu { struct VmemSegment; }

namespace strata::core {

/// Where one expert's VRAM lives, or -1.  `int32_t` and not a bool because the slot index is what the kernel
/// needs, and a table that has to be re-derived from a bitmask is a table that will be re-derived differently
/// in the two places that use it.
inline constexpr int32_t kNotResident = -1;

/// **THE STATIC RESIDENCY PLAN, READ BACK FROM THE FILE `tools/make_profile.py` WROTE.**
///
/// `profile.bin` is `STRP`, then `version, n_layers, n_expert, slots, n_ranked`, then `n_ranked` `(layer,
/// expert)` pairs ranked by descending routing frequency, then a `n_layers x n_expert` rank table. A `FREQ` trailer may supply a layer-major uint32 routing histogram.
///
/// **WHY A PROFILE AND NOT THE COMPULSORY-MISS POLICY THIS ENGINE ALREADY HAD.**  Compulsory-miss fills with
/// the first `S` DISTINCT experts the run happens to route, which on this workload is whatever the prompt
/// touched first - it measured `h = 0.4864`.  A profile ranked by frequency over a whole trace is what the
/// plan's `0.6447` refers to, and the CPU's half of the drain is linear in `h`, so the gap is worth about
/// 4 ms of drain.  The point of reading it from a file is that a profile built on ONE prompt can be scored on
/// ANOTHER, which is the only way to know whether it transfers.
///
/// Only the ranking determines placement, including in files with a routing histogram.
bool read_expert_profile(const std::string& path, int64_t n_layers, int64_t n_expert,
                         std::vector<std::pair<int32_t, int32_t>>& ranked, int64_t& slots, std::string& err);

/// #477 (--expert-profile-save): what the adaptive tier learned, as a profile ranking EVERY (layer, expert) pair -
/// the experts resident in VRAM now first (where the swaps left the cache), then the rest; within each, by `heat`
/// (the routing the adaptive tier counted since the start, descending), then by `prior` (the profile the engine
/// started from: an expert this run never routed keeps its old place), then by index.  A start from it begins
/// where this one ended; one with more slots adds the hottest of the rest, one with fewer keeps the hottest.
/// `resident` and `heat`: n_layers x n_expert entries (`heat` may be empty: no counts, the prior decides).
std::vector<std::pair<int32_t, int32_t>> rank_learned_profile(int64_t n_layers, int64_t n_expert,
                                                              const std::vector<uint8_t>& resident,
                                                              const std::vector<double>& heat,
                                                              const std::vector<std::pair<int32_t, int32_t>>& prior);

/// #477: writes `ranked` in tools/make_profile.py's format, byte for byte: `STRP`, `1, n_layers, n_expert,
/// n_ranked, n_ranked` (uint32), the pairs (uint16 layer, uint16 expert), then the n_layers x n_expert int32 table
/// of each pair's rank (-1: not ranked). With `heat`, append the optional `FREQ` histogram for offline use.
/// Atomically: a `<path>.tmp` beside it, renamed over `path` once complete,
/// so a reader (the next start) never sees half a file.  False with `err` when it could not be written.
bool write_expert_profile(const std::string& path, int64_t n_layers, int64_t n_expert,
                          const std::vector<std::pair<int32_t, int32_t>>& ranked, std::string& err,
                          const std::vector<double>* heat = nullptr);

bool lend_prompt_refill_enabled();

/// Whether `(layer, expert)` has a non-transient RAM copy in `source` so a temporarily borrowed VRAM slot can be
/// refilled from RAM without disk I/O or data loss.
bool expert_ram_backed(const class ExpertSource& source, int64_t layer, int64_t expert);

/// One reserved slot and the index (layer * experts + expert) of the expert it displaced.
using LendSlot = std::pair<int32_t, int32_t>;
/// Keep the original per-layer slot budget. Replace only when a hotter, nonresident expert fits and has RAM backing.
void plan_lend_refill(std::vector<LendSlot>& lent, const std::vector<int64_t>& routed,
                      const std::vector<int64_t>& seen, const std::vector<int32_t>& resident, int64_t experts,
                      const class ExpertCache& cache, const class ExpertSource& source);

class ExpertCache {
public:
    ExpertCache() = default;
    ~ExpertCache();
    ExpertCache(const ExpertCache&) = delete;
    ExpertCache& operator=(const ExpertCache&) = delete;

    /// Allocates `n_slots * blob_bytes` of DEVICE memory and a `n_layers * n_expert` residency table, and
    /// **CHECKS THE ALLOCATION AGAINST WHAT THE CARD ACTUALLY HAS** rather than assuming the planner was right.
    /// A cache that silently allocates less than it was asked for would report a hit rate for slots it does
    /// not have, which is the shape of error this project keeps paying for.
    bool open(int64_t n_slots, int64_t n_layers, int64_t n_expert, int64_t blob_bytes, std::string& err);
    /// Plan v0.3 P6: slots of the given sizes, back to back (a native pack's blobs differ per layer, and a
    /// profile-filled tier never moves an expert to another layer's slot, so each slot keeps its first size).
    bool open_sized(const std::vector<int64_t>& slot_bytes, int64_t n_layers, int64_t n_expert, std::string& err);
    /// Byte offset of each slot in the arena (null for uniform slots).  Allocated in pieces (set_max_piece), the
    /// offsets are each slot's address relative to slot 0's, so they wrap between pieces: only the slots of one piece
    /// lie back to back.
    const uint64_t* slot_offsets() const { return off_.empty() ? nullptr : off_.data(); }
    /// Before `open_sized`: the largest single allocation the device takes (its max_mem_alloc_size; 0, the default:
    /// one allocation whatever its size).  A larger arena is allocated in pieces of at most this, in slot order, the
    /// last piece the largest (the UHD 770 took an allocation past its 4 GiB without an error and read and wrote the
    /// bytes past 4 GiB wrongly).  Not with segments or VMM.
    void set_max_piece(uint64_t bytes) { piece_max_ = bytes; }
    /// The first slot of the last piece (0: one allocation): the slots from it to the end lie back to back.
    int64_t last_piece_first() const { return last_piece_first_; }
    /// Before `open`/`open_sized`: skip the initial full-arena memset(0) when the caller will immediately check
    /// VRAM with `zero_arena()` or fill the slots from a startup profile (leaving any unfilled slots zeroed via
    /// `zero_slot`).  Default false, so existing callers keep a zeroed arena on return from `open`.
    void set_skip_initial_zero(bool skip) { skip_initial_zero_ = skip; }
    bool skip_initial_zero() const { return skip_initial_zero_; }
    /// Zeroes a single slot (fail-safe for slots left unfilled when `set_skip_initial_zero(true)` was active).
    bool zero_slot(int32_t slot);
    /// Zeroes the whole arena as its layout needs: one allocation (and a virtual-memory range) in one memset, the
    /// pieces each their own - they are not adjacent, and `alloc_pieces` has already zeroed them as it took them
    /// unless `set_skip_initial_zero(true)` deferred zeroing.
    bool zero_arena();
    void close();
    /// Release all cache device buffers in one batch after caller-verified stream sync (v5 §3.4).
    bool close_synced(int device);

    bool valid() const { return base_ != nullptr; }
    /// The slots usable now: all of them, unless `shrink` gave the tail's VRAM back (#533) - then the ones wholly
    /// inside the VRAM still backed, always a prefix.  The prompt path's loan (the last slots) and every report follow
    /// this; `full_slots()` is what `open` allocated.
    int64_t slots() const { return live_slots_; }
    int64_t full_slots() const { return slots_; }
    /// Slots actually claimed.  Not the same as `slots()` - the cache does not evict, so a run that routes
    /// fewer distinct experts than there are slots leaves the rest empty.
    int64_t resident() const { return per_layer_ ? admitted_ : next_free_; }
    /// The bytes of `slots()` (all of the arena unless shrunk); `full_bytes()`: of every slot.
    int64_t bytes() const { return slot_end(live_slots_); }
    int64_t full_bytes() const { return slot_end(slots_); }

    /// **#533: HOT VRAM RESIZE, OPT-IN (--vram-elastic).**  With a segment size set before `open`/`open_sized`, the
    /// arena is one reserved address range backed by physical segments of that size (strata::gpu's virtual memory)
    /// instead of one allocation, so `shrink` can give the tail's VRAM back to the driver - for another program - and
    /// `grow` can take it again, while every slot keeps its address (the captured graphs, the verify plans and the
    /// prompt path's loan hold addresses into it).  0 (the default): one allocation, as always.  The slots past
    /// `slots()` after a shrink must hold no resident expert and no loan: the CALLER evicts them first.
    void set_segment_bytes(int64_t seg_bytes) { seg_req_ = seg_bytes > 0 ? seg_bytes : 0; }
    bool segmented() const { return !segs_.empty(); }
    /// Tier 2 / Tier 3 segmented USM pieces (e.g. 256 MiB per piece, optional contiguous tail for prefill borrow).
    void set_usm_elastic(uint64_t piece_bytes, uint64_t tail_min_bytes = 0) {
        usm_piece_req_ = piece_bytes;
        usm_tail_min_req_ = tail_min_bytes;
    }
    bool usm_elastic() const { return !usm_pieces_.empty(); }
    uint64_t off_epoch() const { return off_epoch_; }
    int64_t usm_piece0_end() const { return usm_pieces_.empty() ? 0 : usm_pieces_[0].hi; }
    int64_t usm_freeable_bytes(int64_t slot_lo, int64_t slot_hi) const;
    int64_t usm_unmapped_bytes(int64_t slot_lo, int64_t slot_hi) const;
    int64_t usm_unmap_range(int64_t slot_lo, int64_t slot_hi);
    int64_t usm_remap_range(int64_t slot_lo, int64_t slot_hi, int64_t max_bytes = INT64_MAX);
    bool usm_slot_mapped(int64_t slot) const;
    void collect_usm_borrow_pieces(int64_t first_slot,
                                   std::vector<std::pair<uint8_t*, uint64_t>>& out) const;
    /// Collects contiguous device memory spans covering `[first_slot, live_slots_)` across all ExpertCache layouts:
    /// Tier 2/3 USM elastic pieces, set_max_piece / best-effort split pieces, Tier 1 VMM, and single contiguous arenas.
    void collect_borrow_pieces(int64_t first_slot,
                               std::vector<std::pair<uint8_t*, uint64_t>>& out) const;
    /// Segmented, and the runtime gives an unmapped segment's VRAM back to the device, as `open` saw it with its last
    /// segment: some keep it in the process until the whole range goes (ROCm 7.1 and 7.2's HIP did; 10.1's gives it
    /// back), and then `shrink` refuses - nothing it unmaps would reach another program.
    bool elastic() const { return (segmented() && returns_vram_) || usm_elastic(); }
    int64_t segment_bytes() const { return seg_; }
    /// Bytes of the arena backed by VRAM now (a whole number of segments; the arena when not segmented).
    int64_t mapped_bytes() const;
    /// Unmaps every segment past the first `keep_bytes` (rounded UP to a segment boundary): `slots()` becomes the
    /// slots wholly inside what stays.  Waits for the device first.  False with `err` when not segmented.
    bool shrink(int64_t keep_bytes, std::string& err);
    /// Maps segments again up to `want_bytes` (rounded DOWN to a segment, at most the arena).  Stops at the first
    /// segment the device cannot back (false, `err`: what was mapped by then stays).  The new slots are empty until
    /// the caller fills them.
    bool grow(int64_t want_bytes, std::string& err);
    /// The number of leading slots that fit wholly inside the first `bytes` bytes.
    int64_t slots_within(int64_t bytes) const;
    /// The bytes the first `n` slots span.
    int64_t bytes_of(int64_t n) const { return slot_end(n < 0 ? 0 : n > slots_ ? slots_ : n); }
    double gib() const { return (double) bytes() / 1073741824.0; }

    /// `(layer, expert)` -> slot index, or `kNotResident`.  Bounds-checked: a bad layer or expert returns
    /// `kNotResident` rather than reading whatever is adjacent in the table.
    int32_t slot_of(int64_t layer, int64_t expert) const;
    /// Claims the next free slot for `(layer, expert)`.  Returns the slot, or `kNotResident` when the cache is
    /// full - **it never evicts**, because eviction policy is a measured question (`R4.1`'s LFU-decay vs LRU
    /// sweep) and a placeholder policy would set the hit rate that everything downstream is then sized against.
    int32_t admit(int64_t layer, int64_t expert);
    /// Update the bootstrap table used by single-token decode after a synchronous refill.
    void replace_resident(int32_t out, int32_t in, int32_t slot);

    /// **R4.2g: GIVE EACH LAYER ITS OWN SLOTS.  ROUND 328 MEASURED WHY THE GLOBAL FORM CANNOT WORK.**
    ///
    /// `admit`'s original policy hands out slots in ARRIVAL ORDER from one counter shared by every layer
    /// (`if (next_free_ >= slots_) return kNotResident;`).  A position looks at 10 experts in each of 48
    /// layers, so the first `n_slots` distinct (layer, expert) pairs are **about 26 layers of POSITION 0** -
    /// the cache fills entirely inside the first position it ever sees and never changes again, so hits are
    /// confined to those few layers for the rest of the run.
    ///
    /// Measured, `--expert-cache 256`: **1781 of 60000 = 2.97%**.  `Memory/cache_allocation.py` scores the
    /// same run's routing and says **8 slots per layer is worth 21.4%** and 64 is worth **70.4%**.  The cache
    /// was never short of capacity - it was handing all of it to two layers.
    ///
    /// With this on, layer `l` may only use slots `[l*q, (l+1)*q)` where `q = slots()/n_layers`, the last
    /// layer taking the remainder.  **EVICTION IS STILL ABSENT** - the property the comment above calls
    /// deliberate is preserved exactly; only WHICH slot a layer may take changes.  Default off, so every
    /// caller that predates this flag is bit-for-bit unaffected.
    void set_per_layer_admission(bool on) { per_layer_ = on; }
    bool per_layer_admission() const { return per_layer_; }
    /// The slot range layer `l` may admit into under per-layer admission.  Exposed so a test can check it.
    void layer_slot_range(int64_t layer, int64_t& lo, int64_t& hi) const;

    /// The device address of one slot.
    uint8_t* device_slot(int32_t slot);
    const uint8_t* device_slot(int32_t slot) const;

    /// Copies `(layer, expert)`'s blob from `host_blob` into `slot` on `stream`.  Asynchronous: the caller
    /// orders it.  Returns false if the indices are out of range rather than reading past the arena.
    /// `bytes` (plan v0.3 P6): the blob's own size when it is smaller than the slot (a native pack); 0 = the slot.
    bool fill_slot(int32_t slot, const uint8_t* host_blob, void* stream, std::string& err, int64_t bytes = 0);

    /// **THE SAME COPY, BUT BLOCKING, AND THE PROFILE FILL NEEDS IT.**  `fill_slot` is asynchronous because on
    /// the token path the fill and the kernel that reads it are ordered by one stream and waiting would be a
    /// synchronisation per layer.  At STARTUP there is no such ordering to lean on: the source is pageable host
    /// memory, `verify_slot` reads the slot back on the LEGACY stream, and a legacy-stream copy is not ordered
    /// against a `cudaStreamNonBlocking` one.  The first version used the async form and `verify_slot` refused
    /// the whole run with "slot 0 differs from the arena at byte 0" - which is the check doing its job.
    bool fill_slot_blocking(int32_t slot, const uint8_t* host_blob, std::string& err, int64_t bytes = 0);
    /// perf-review D-4: `fill_slot_blocking`'s copy on the same (legacy) stream, but queued: many slots are refilled
    /// with one `sync_queued` at the end instead of a wait per slot. Same ordering against earlier work, same bytes.
    bool fill_slot_queued(int32_t slot, const uint8_t* host_blob, std::string& err, int64_t bytes = 0);
    struct BatchFill {
        int32_t slot = -1;
        const uint8_t* host_blob = nullptr;
        int64_t bytes = 0;
    };
    /// Queues a batch of independent slot fills on the default stream through `gpu::copy_batch_async` (CUDA 13+
    /// batched DMA where available, individual `copy_async` elsewhere); callers finish with `sync_queued`.
    bool fill_slots_queued_batch(const std::vector<BatchFill>& items, std::string& err);
    bool sync_queued(std::string& err);

    /// Reads `slot` back to the host and compares it to `host_blob`, byte for byte.  **THE ONLY THING THAT SAYS
    /// THE CACHE HOLDS THE EXPERT IT CLAIMS TO.**  A slot table that is right about indices and wrong about
    /// bytes produces a plausible token, which is exactly the failure this project has paid for most often.
    bool verify_slot(int32_t slot, const uint8_t* host_blob, std::string& err, int64_t bytes = 0);

    /// Slots filled so far, for the startup report.
    int64_t fills() const { return fills_; }

    /// The elastic K/V (--kv-grow): the arena in a VMM range (vmm.hpp) instead of one allocation, so the K/V can take
    /// single chunks of it and give them back. Applies to the next `open`; ignored where VMM is not available.
    static void set_vmm(bool enabled);
    /// The arena's range (null: one allocation).
    VmmRange* vmm_range() { return vmm_.get(); }
    /// Byte offset of slot `s` in the arena (s == slots(): the end).
    uint64_t slot_offset(int64_t s) const { return off_.empty() ? (uint64_t) s * (uint64_t) blob_ : off_[(size_t) s]; }
    /// Usable bytes in one slot, including when its backing allocations are separate pieces.
    uint64_t slot_capacity(int64_t s) const { return (uint64_t) (slot_end(s + 1) - slot_end(s)); }

private:
    int64_t slot_end(int64_t n) const {
        return !size_off_.empty() ? (int64_t) size_off_[(size_t) n] : off_.empty() ? n * blob_ : (int64_t) off_[(size_t) n];
    }
    /// Resolve a copy length against the selected slot, not the largest slot in a sized cache.
    bool slot_copy_size(int32_t slot, int64_t bytes, size_t& n, std::string& err) const;
    struct UsmPiece {
        void* ptr = nullptr;
        int64_t lo = 0;
        int64_t hi = 0;
        uint64_t bytes = 0;
    };
    bool open_segmented(uint64_t want, std::string& err);
    bool open_usm_elastic(const std::vector<uint64_t>& size_off, std::string& err);
    bool open_pieces(const std::vector<uint64_t>& size_off, std::string& err);
    /// The piece allocations of `open_pieces` with the piece size given (not `piece_max_`).  `best_effort`: the first
    /// piece the device refuses ends the arena and the pieces before it stay (`fitted` out: the slots they cover);
    /// false (and `err`) when not even the first piece was taken.  Zero otherwise, as `open_pieces`.
    bool alloc_pieces(const std::vector<uint64_t>& size_off, uint64_t piece_max, bool best_effort, int64_t* fitted,
                      std::string& err);
    void start_tables(int64_t n_slots, int64_t n_layers, int64_t n_expert, int64_t blob_bytes);
    uint64_t piece_max_ = 0;              ///< set_max_piece
    uint64_t usm_piece_req_ = 0;          ///< set_usm_elastic: target USM piece size in bytes
    uint64_t usm_tail_min_req_ = 0;       ///< set_usm_elastic: contiguous tail bytes kept for prompt borrow
    std::vector<UsmPiece> usm_pieces_;    ///< Tier 2/3 USM pieces (piece 0 owns base_)
    uint64_t off_epoch_ = 0;              ///< incremented whenever USM piece reallocation updates off_
    bool skip_initial_zero_ = false;      ///< set_skip_initial_zero
    bool alloc_refused_ = false;          ///< the last open()'s failure was the allocation, not the pre-check
    std::vector<void*> pieces_;           ///< the pieces after the first (base_), when allocated in pieces
    std::vector<std::pair<int64_t, int64_t>> piece_ranges_;   ///< [lo, hi) slot ranges per piece in alloc_pieces
    std::vector<uint64_t> size_off_;      ///< in pieces: each slot's offset by size (off_ holds the addresses)
    int64_t last_piece_first_ = 0;
    void release_segmented();
    uint8_t* base_ = nullptr;
    int64_t live_slots_ = 0;              ///< #533: slots() - all of them unless shrunk
    int64_t seg_req_ = 0;                 ///< #533: the segment size asked for (0: one allocation)
    int64_t seg_ = 0;                     ///< #533: the segment size used (a multiple of the granularity)
    uint64_t reserved_ = 0;               ///< #533: the reserved address range's size
    std::vector<strata::gpu::VmemSegment*> segs_;   ///< #533: each segment's memory (null: unmapped)
    std::vector<int64_t> seg_size_;       ///< #533: each segment's size (the last one may be shorter)
    int64_t mapped_segs_ = 0;             ///< #533: segments [0, mapped_segs_) are backed
    bool returns_vram_ = true;            ///< #533: an unmapped segment's VRAM went back to the device (open's check)
    std::unique_ptr<VmmRange> vmm_;       ///< the arena's range when it is in virtual memory (set_vmm, --kv-grow)
    std::vector<int32_t> residency_;   ///< [n_layers * n_expert] -> slot or kNotResident
    int64_t slots_ = 0;
    int64_t n_layers_ = 0;
    int64_t n_expert_ = 0;
    int64_t blob_ = 0;
    int64_t next_free_ = 0;
    int64_t fills_ = 0;
    /// R4.2g.  `per_layer_` off (the default) leaves `next_free_` as the only admission counter, so the
    /// pre-existing path is untouched.
    bool per_layer_ = false;
    std::vector<int32_t> layer_next_;   ///< [n_layers] -> that layer's next free slot
    std::vector<uint64_t> off_;         ///< plan v0.3 P6: slot offsets (slots + 1 entries) when sized
    int64_t admitted_ = 0;
};

}  // namespace strata::core
