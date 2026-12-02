// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// include/strata/core/vmm.hpp - virtual memory for the elastic K/V (--kv-grow, upstream 9e3dbfe7): an address range
// reserved once, whose physical memory is mapped and unmapped in chunks of the device's granularity.  The K/V pools
// grow with the context by taking chunks the expert cache gives up, and neither moves: every captured graph and stored
// pointer stays valid.  Over strata::gpu's chunk calls (sycl_ext_oneapi_virtual_mem: gpu.hpp names the adapters).
#pragma once

#include <cstdint>
#include <vector>

namespace strata::core {

/// A physical chunk: strata::gpu's segment (its pointer); 0 = none.
using VmmChunk = unsigned long long;

/// The current device has it and maps a range again right (gpu::vmem_usable, checked the first time this is asked).
bool vmm_available();
/// The chunk size (0 when not available).
uint64_t vmm_granularity();
/// The device's own granularity is a chunk already (2 MiB or more): its virtual memory maps pages as large as an
/// ordinary allocation's.  The elastic K/V's default (generate.cpp).
bool vmm_large_pages();
/// A new physical chunk on the current device (0: out of memory), and its release.
VmmChunk vmm_chunk_new();
void vmm_chunk_free(VmmChunk h);

class VmmRange {
public:
    VmmRange() = default;
    ~VmmRange() { release(); }
    VmmRange(const VmmRange&) = delete;
    VmmRange& operator=(const VmmRange&) = delete;

    /// Reserves `bytes` (rounded up to whole chunks) of addresses, nothing mapped.
    bool reserve(uint64_t bytes, bool expert_home = false);
    bool home_pinned() const { return home_pinned_; }
    /// Drop an evicted chunk. Its physical allocation is not lent to another range.
    bool discard(int64_t i);
    /// Unmaps and frees every chunk, then the addresses.
    void release();
    uint8_t* base() const { return (uint8_t*) (uintptr_t) base_; }
    int64_t chunks() const { return (int64_t) h_.size(); }
    bool mapped(int64_t i) const { return i >= 0 && i < chunks() && h_[(std::size_t) i] != 0; }
    int64_t mapped_count() const;
    /// Maps chunks [lo, hi) that are not mapped yet, each to `take()` or, when that returns 0, to a new chunk.
    /// Readable and writable when it returns; false: out of memory (what was mapped stays mapped).
    template <class Take> bool map_range(int64_t lo, int64_t hi, const Take& take);
    /// Unmaps chunk i for lending (0 when unmapped or home-pinned).
    VmmChunk unmap(int64_t i);

private:
    VmmChunk detach(int64_t i);
    bool map_one(int64_t i, VmmChunk h);
    bool set_access(int64_t lo, int64_t hi);
    /// Readable and writable [lo, hi) (all newly mapped); when that fails they are unmapped and freed again, so no
    /// chunk counts as mapped without access.
    bool commit_run(int64_t lo, int64_t hi);
    unsigned long long base_ = 0;
    bool home_pinned_ = false;
    std::vector<VmmChunk> h_;   // per chunk: its physical chunk, 0 = unmapped
};

template <class Take> bool VmmRange::map_range(int64_t lo, int64_t hi, const Take& take) {
    lo = lo < 0 ? 0 : lo;
    hi = hi > chunks() ? chunks() : hi;
    int64_t run = -1;   // access is set once per run of newly mapped chunks (it costs as much as the map)
    for (int64_t i = lo; i < hi; ++i) {
        if (mapped(i)) {
            if (run >= 0 && !commit_run(run, i)) return false;
            run = -1;
            continue;
        }
        VmmChunk h = take();
        if (h == 0) h = vmm_chunk_new();
        if (h == 0 || !map_one(i, h)) {
            if (h != 0) vmm_chunk_free(h);
            if (run >= 0) commit_run(run, i);
            return false;
        }
        if (run < 0) run = i;
    }
    return run < 0 || commit_run(run, hi);
}

}  // namespace strata::core
