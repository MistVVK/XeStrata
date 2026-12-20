// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/core/expert_cache.cpp - R4's slot storage and residency table.  Read the header first.
#include "strata/core/expert_cache.hpp"
#include "strata/core/device.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/core/gpu.hpp"
#include "strata/platform/env.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <numeric>
#include <thread>
#include <utility>
#include <cstring>

namespace strata::core {

bool read_expert_profile(const std::string& path, int64_t n_layers, int64_t n_expert,
                         std::vector<std::pair<int32_t, int32_t>>& ranked, int64_t& slots, std::string& err) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) {
        err = "read_expert_profile: cannot open " + path;
        return false;
    }
    char magic[4] = {0, 0, 0, 0};
    uint32_t hdr[5] = {0, 0, 0, 0, 0};
    if (std::fread(magic, 1, 4, f) != 4 || std::fread(hdr, 4, 5, f) != 5) {
        std::fclose(f);
        err = "read_expert_profile: " + path + " is too short to hold a header";
        return false;
    }
    if (std::memcmp(magic, "STRP", 4) != 0) {
        std::fclose(f);
        err = "read_expert_profile: " + path + " does not start with STRP";
        return false;
    }
    const uint32_t version = hdr[0], nl = hdr[1], ne = hdr[2], want = hdr[3], n_ranked = hdr[4];
    // the version comes first: the fields after it are only known to be these in a version 1 file, so a later
    // format is refused by its number rather than read as if it were this one
    if (version != 1) {
        std::fclose(f);
        char buf[256];
        std::snprintf(buf, sizeof buf,
                      "read_expert_profile: %s is a version %u profile but this engine reads version 1 - it was "
                      "written by a different release's tools/make_profile.py or --expert-profile-save",
                      path.c_str(), version);
        err = buf;
        return false;
    }
    if ((int64_t) nl != n_layers || (int64_t) ne != n_expert) {
        std::fclose(f);
        char buf[256];
        std::snprintf(buf, sizeof buf,
                      "read_expert_profile: %s is %ux%u but this model is %lldx%lld - it is a profile for a "
                      "different artifact", path.c_str(), nl, ne, (long long) n_layers, (long long) n_expert);
        err = buf;
        return false;
    }
    if (n_ranked > want) {
        std::fclose(f);
        err = "read_expert_profile: the header claims more ranked pairs than slots";
        return false;
    }
    ranked.assign(n_ranked, {0, 0});
    std::vector<uint16_t> raw((size_t) n_ranked * 2);
    if (n_ranked > 0 && std::fread(raw.data(), 2, (size_t) n_ranked * 2, f) != (size_t) n_ranked * 2) {
        std::fclose(f);
        err = "read_expert_profile: the ranked list is truncated";
        return false;
    }
    std::fclose(f);
    for (uint32_t i = 0; i < n_ranked; ++i) {
        const int32_t l = (int32_t) raw[(size_t) i * 2], e = (int32_t) raw[(size_t) i * 2 + 1];
        if (l < 0 || l >= n_layers || e < 0 || e >= n_expert) {
            char buf[256];
            std::snprintf(buf, sizeof buf, "read_expert_profile: pair %u is (layer %d, expert %d), out of range",
                          i, l, e);
            err = buf;
            return false;
        }
        ranked[(size_t) i] = {l, e};
    }
    slots = (int64_t) want;
    return true;
}

std::vector<std::pair<int32_t, int32_t>> rank_learned_profile(int64_t n_layers, int64_t n_expert,
                                                              const std::vector<uint8_t>& resident,
                                                              const std::vector<double>& heat,
                                                              const std::vector<std::pair<int32_t, int32_t>>& prior) {
    const size_t n = (size_t) (n_layers * n_expert);
    std::vector<int64_t> prior_rank(n, INT64_MAX);
    for (size_t r = 0; r < prior.size(); ++r) {
        const auto [l, e] = prior[r];
        if (l >= 0 && l < n_layers && e >= 0 && e < n_expert) {
            int64_t& pr = prior_rank[(size_t) (l * n_expert + e)];
            if (pr == INT64_MAX) pr = (int64_t) r;
        }
    }
    std::vector<int64_t> order(n);
    for (size_t i = 0; i < n; ++i) order[i] = (int64_t) i;
    auto res = [&](int64_t i) { return (size_t) i < resident.size() && resident[(size_t) i] != 0; };
    auto ht = [&](int64_t i) { return (size_t) i < heat.size() ? heat[(size_t) i] : 0.0; };
    std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
        if (res(a) != res(b)) return res(a);
        if (ht(a) != ht(b)) return ht(a) > ht(b);
        if (prior_rank[(size_t) a] != prior_rank[(size_t) b]) return prior_rank[(size_t) a] < prior_rank[(size_t) b];
        return a < b;
    });
    std::vector<std::pair<int32_t, int32_t>> ranked(n);
    for (size_t r = 0; r < n; ++r)
        ranked[r] = {(int32_t) (order[r] / n_expert), (int32_t) (order[r] % n_expert)};
    return ranked;
}

bool write_expert_profile(const std::string& path, int64_t n_layers, int64_t n_expert,
                          const std::vector<std::pair<int32_t, int32_t>>& ranked, std::string& err, const std::vector<double>* heat) {
    if (n_layers <= 0 || n_expert <= 0 || n_layers > 65535 || n_expert > 65535) {
        err = "write_expert_profile: the model's layout does not fit the format";
        return false;
    }
    std::vector<int32_t> table((size_t) (n_layers * n_expert), -1);
    std::vector<uint16_t> pairs;
    pairs.reserve(ranked.size() * 2);
    for (size_t r = 0; r < ranked.size(); ++r) {
        const auto [l, e] = ranked[r];
        if (l < 0 || l >= n_layers || e < 0 || e >= n_expert) {
            err = "write_expert_profile: a ranked pair is out of range";
            return false;
        }
        table[(size_t) (l * n_expert + e)] = (int32_t) r;
        pairs.push_back((uint16_t) l);
        pairs.push_back((uint16_t) e);
    }
    const uint32_t hdr[5] = {1u, (uint32_t) n_layers, (uint32_t) n_expert, (uint32_t) ranked.size(),
                             (uint32_t) ranked.size()};
    const std::string tmp = path + ".tmp";
    std::FILE* f = std::fopen(tmp.c_str(), "wb");
    if (f == nullptr) {
        err = "write_expert_profile: cannot create " + tmp;
        return false;
    }
    // the format is little-endian (make_profile.py's "<"): so is every machine this engine runs on
    bool ok = std::fwrite("STRP", 1, 4, f) == 4 && std::fwrite(hdr, 4, 5, f) == 5 &&
              (pairs.empty() || std::fwrite(pairs.data(), 2, pairs.size(), f) == pairs.size()) &&
              std::fwrite(table.data(), 4, table.size(), f) == table.size();
    if (ok && heat != nullptr && heat->size() == table.size()) {
        std::vector<uint32_t> counts(heat->size());
        for (size_t i = 0; i < counts.size(); ++i)
            counts[i] = (uint32_t) std::clamp((*heat)[i], 0.0, (double) UINT32_MAX);
        ok = std::fwrite("FREQ", 1, 4, f) == 4 &&
             std::fwrite(counts.data(), sizeof(uint32_t), counts.size(), f) == counts.size();
    }
    ok = (std::fclose(f) == 0) && ok;
    std::error_code ec;
    if (ok) std::filesystem::rename(tmp, path, ec);   // replaces an existing file (MoveFileEx / rename(2))
    if (!ok || ec) {
        std::filesystem::remove(tmp, ec);
        err = "write_expert_profile: cannot write " + path;
        return false;
    }
    return true;
}

bool lend_prompt_refill_enabled() {
    static const bool enabled = [] {
        const char* v = strata::env_get("LEND_PROMPT_REFILL");
        return v == nullptr || std::strcmp(v, "0") != 0;
    }();
    return enabled;
}

bool expert_ram_backed(const ExpertSource& source, int64_t layer, int64_t expert) {
    if (const auto* file = dynamic_cast<const FileExpertSource*>(&source))
        return file->resident_blob(layer, expert) != nullptr;
    return !source.transient(layer, expert);
}

void plan_lend_refill(std::vector<LendSlot>& lent, const std::vector<int64_t>& routed,
                      const std::vector<int64_t>& seen, const std::vector<int32_t>& resident, int64_t experts,
                      const ExpertCache& cache, const ExpertSource& source) {
    if (!lend_prompt_refill_enabled() || lent.empty() || routed.size() != resident.size()) return;
    auto count = [&](size_t i) { return routed[i] - (seen.size() == routed.size() ? seen[i] : 0); };
    const auto& layout = kernels::cpu::expert_layout();
    std::vector<uint8_t> occupied(resident.size(), 0);
    for (const auto& item : lent) occupied[(size_t) item.first] = 1;
    // Coldest displaced experts first. Keep their slots as-is on ties or without new routing observations.
    std::vector<size_t> order(lent.size());
    std::iota(order.begin(), order.end(), size_t{0});
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return count((size_t) lent[a].first) < count((size_t) lent[b].first);
    });
    std::vector<std::vector<int32_t>> candidates(resident.size() / (size_t) experts);
    for (size_t i = 0; i < resident.size(); ++i) {
        if (resident[i] >= 0 || occupied[i] || count(i) <= 0) continue;
        candidates[i / (size_t) experts].push_back((int32_t) i);
    }
    for (auto& row : candidates)
        std::stable_sort(row.begin(), row.end(), [&](int32_t a, int32_t b) { return count(a) > count(b); });
    for (size_t j : order) {
        auto& [i, slot] = lent[j];
        const int64_t l = i / experts;
        if (!expert_ram_backed(source, l, i % experts)) continue;
        for (int32_t in : candidates[(size_t) l]) {
            if (count(in) <= count(i)) break;
            // Do not turn either a refill or the displaced expert into an SSD read.
            if (occupied[(size_t) in] || layout.blob_bytes(l, in % experts) > cache.slot_capacity(slot) ||
                !expert_ram_backed(source, l, in % experts)) continue;
            occupied[(size_t) in] = 1;
            i = in;
            break;
        }
    }
}

ExpertCache::~ExpertCache() { close(); }

// ---- #533: the segmented arena (--vram-elastic): one address range for the whole arena, backed by physical
// segments, the tail's segments unmapped and mapped again later.  Nothing here runs unless a segment size was set.
bool ExpertCache::open_segmented(uint64_t want, std::string& err) {
    if (!strata::gpu::vmem_usable()) {
        err = "ExpertCache: --vram-elastic needs virtual memory (sycl_ext_oneapi_virtual_mem), which this GPU's "
              "runtime does not offer or does not map again right";
        return false;
    }
    const uint64_t gran = (uint64_t) strata::gpu::vmem_granularity();
    if (gran == 0) {
        err = std::string("ExpertCache: cannot read the allocation granularity: ") + strata::gpu::last_error();
        return false;
    }
    // a whole number of 2 MiB pages as well: Level Zero reports 64 KiB but refused a 0.49 GiB segment of 64 KiB
    // pages (UR_RESULT_ERROR_INVALID_VALUE, the B70), and CUDA's granularity is 2 MiB
    const uint64_t g = std::lcm(gran, (uint64_t) 2 << 20);
    // the segments all of one size, as many as the size asked for gives: HIP refused access to a segment shorter than
    // the ones mapped before it (hipMemSetAccess: invalid argument, the RX 9060 XT on ROCm 7.1, 2026-11-02; segments
    // of one size, from 2 MiB to 1 GiB, were taken).  What it adds to the arena is under a granule a segment.
    const uint64_t asked = std::max<uint64_t>(((uint64_t) seg_req_ + g - 1) / g * g, g);
    const uint64_t n_seg = std::max<uint64_t>((want + asked - 1) / asked, 1);
    seg_ = (int64_t) (((want + n_seg - 1) / n_seg + g - 1) / g * g);
    const uint64_t total = n_seg * (uint64_t) seg_;
    void* va = strata::gpu::vmem_reserve((size_t) total);
    if (va == nullptr) {
        err = std::string("ExpertCache: cannot reserve the segmented cache's address range: ") + strata::gpu::last_error();
        return false;
    }
    base_ = static_cast<uint8_t*>(va);
    reserved_ = total;
    for (uint64_t at = 0; at < total; at += (uint64_t) seg_) {
        segs_.push_back(nullptr);
        seg_size_.push_back((int64_t) std::min<uint64_t>((uint64_t) seg_, total - at));
    }
    for (size_t i = 0; i < segs_.size(); ++i) {
        segs_[i] = strata::gpu::vmem_map(base_ + (size_t) i * (size_t) seg_, (size_t) seg_size_[i]);
        if (segs_[i] == nullptr) {
            char buf[240];
            std::snprintf(buf, sizeof buf, "ExpertCache: device allocation failed: segment %zu of %zu (%.2f GiB) of "
                          "the segmented cache could not be backed: %s", i + 1, segs_.size(),
                          (double) seg_size_[i] / 1073741824.0, strata::gpu::last_error());
            err = buf;
            release_segmented();
            return false;
        }
        mapped_segs_ = (int64_t) i + 1;
    }
    // whether the runtime gives an unmapped segment's VRAM back, not only keeps it for this process (ROCm 7.1 and
    // 7.2's HIP kept it until the whole range was freed, 2026-11-02): the last segment unmapped, with the device's
    // free memory read before and after (gpu::vmem_unmap_returns), and mapped again.
    returns_vram_ = true;
    size_t free_b = 0, total_b = 0;
    if (segs_.size() >= 2 && strata::gpu::device_sync() && strata::gpu::mem_info(&free_b, &total_b)) {
        const size_t last = segs_.size() - 1;
        bool back = false;
        strata::gpu::vmem_unmap_returns(base_ + last * (size_t) seg_, (size_t) seg_size_[last], segs_[last], &back);
        segs_[last] = nullptr;
        mapped_segs_ = (int64_t) last;
        returns_vram_ = back;
        for (int tries = 0; tries < 50 && segs_[last] == nullptr; ++tries) {
            segs_[last] = strata::gpu::vmem_map(base_ + last * (size_t) seg_, (size_t) seg_size_[last]);
            if (segs_[last] == nullptr) std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        if (segs_[last] == nullptr) {
            err = std::string("ExpertCache: the segmented cache's last segment could not be mapped again: ") +
                  strata::gpu::last_error();
            release_segmented();
            return false;
        }
        mapped_segs_ = (int64_t) segs_.size();
    }
    return true;
}

void ExpertCache::release_segmented() {
    if (base_ != nullptr) strata::gpu::device_sync();
    for (size_t i = 0; i < segs_.size(); ++i)
        if (segs_[i] != nullptr) strata::gpu::vmem_unmap(base_ + (size_t) i * (size_t) seg_, (size_t) seg_size_[i], segs_[i]);
    if (base_ != nullptr && reserved_ > 0) strata::gpu::vmem_free(base_, (size_t) reserved_);
    segs_.clear();
    seg_size_.clear();
    mapped_segs_ = 0;
    reserved_ = 0;
    base_ = nullptr;
}

int64_t ExpertCache::mapped_bytes() const {
    if (!usm_pieces_.empty()) {
        int64_t b = 0;
        for (const UsmPiece& p : usm_pieces_)
            if (p.ptr != nullptr) b += (int64_t) p.bytes;
        return b;
    }
    if (segs_.empty()) return base_ != nullptr ? full_bytes() : 0;
    int64_t b = 0;
    for (int64_t i = 0; i < mapped_segs_; ++i) b += seg_size_[(size_t) i];
    return b;
}

int64_t ExpertCache::slots_within(int64_t bytes) const {
    if (bytes >= full_bytes()) return slots_;
    if (bytes <= 0) return 0;
    const auto& cum = !size_off_.empty() ? size_off_ : off_;
    if (cum.empty()) return blob_ > 0 ? bytes / blob_ : 0;
    // cum[i + 1] is slot i's end: count the slots whose end is at most `bytes`
    return (int64_t) (std::upper_bound(cum.begin() + 1, cum.end(), (uint64_t) bytes) - (cum.begin() + 1));
}

bool ExpertCache::shrink(int64_t keep_bytes, std::string& err) {
    if (!usm_pieces_.empty()) {
        int64_t keep = 1;
        int64_t at = (int64_t) usm_pieces_[0].bytes;
        while (keep < (int64_t) usm_pieces_.size() && usm_pieces_[(size_t) keep].ptr != nullptr && at < keep_bytes) {
            at += (int64_t) usm_pieces_[(size_t) keep].bytes;
            ++keep;
        }
        int64_t cur = 0;
        while (cur < (int64_t) usm_pieces_.size() && usm_pieces_[(size_t) cur].ptr != nullptr) ++cur;
        if (keep >= cur) return true;
        if (!strata::gpu::device_sync()) {
            err = std::string("the device failed before the cache shrank: ") + strata::gpu::last_error();
            return false;
        }
        for (int64_t i = cur - 1; i >= keep; --i) {
            if (usm_pieces_[(size_t) i].ptr != nullptr) {
                strata::gpu::free(usm_pieces_[(size_t) i].ptr);
                usm_pieces_[(size_t) i].ptr = nullptr;
            }
        }
        live_slots_ = usm_pieces_[(size_t) (keep - 1)].hi;
        last_piece_first_ = keep > 1 ? usm_pieces_[(size_t) (keep - 1)].lo : 0;
        return true;
    }
    if (segs_.empty()) {
        err = "the expert cache is not segmented (the engine needs --vram-elastic)";
        return false;
    }
    if (!returns_vram_) {
        err = "this GPU's runtime keeps the VRAM of an unmapped segment in the process (it does not reach another "
              "program): the expert cache cannot give VRAM back";
        return false;
    }
    int64_t keep = 0, at = 0;   // the segments [0, keep) hold the first keep_bytes
    while (keep < (int64_t) segs_.size() && at < keep_bytes) at += seg_size_[(size_t) keep++];
    if (keep >= mapped_segs_) return true;
    if (!strata::gpu::device_sync()) {
        err = std::string("the device failed before the cache shrank: ") + strata::gpu::last_error();
        return false;
    }
    for (int64_t i = mapped_segs_ - 1; i >= keep; --i) {
        strata::gpu::vmem_unmap(base_ + (size_t) i * (size_t) seg_, (size_t) seg_size_[(size_t) i], segs_[(size_t) i]);
        segs_[(size_t) i] = nullptr;
        mapped_segs_ = i;
    }
    live_slots_ = slots_within(mapped_bytes());
    return true;
}

bool ExpertCache::grow(int64_t want_bytes, std::string& err) {
    if (!usm_pieces_.empty()) {
        int64_t cur = 0;
        while (cur < (int64_t) usm_pieces_.size() && usm_pieces_[(size_t) cur].ptr != nullptr) ++cur;
        int64_t at = cur > 0 ? bytes_of(usm_pieces_[(size_t) (cur - 1)].hi) : 0;
        bool changed = false;
        while (cur < (int64_t) usm_pieces_.size() && at + (int64_t) usm_pieces_[(size_t) cur].bytes <= want_bytes) {
            UsmPiece& up = usm_pieces_[(size_t) cur];
            void* p = nullptr;
            if (!strata::gpu::alloc_device(&p, (size_t) up.bytes) ||
                !strata::gpu::memset(p, 0, (size_t) up.bytes)) {
                if (p != nullptr) strata::gpu::free(p);
                err = std::string("the device has no memory for another expert-cache piece: ") +
                      strata::gpu::last_error();
                live_slots_ = cur > 0 ? usm_pieces_[(size_t) (cur - 1)].hi : 0;
                last_piece_first_ = cur > 1 ? usm_pieces_[(size_t) (cur - 1)].lo : 0;
                if (changed) ++off_epoch_;
                return false;
            }
            up.ptr = p;
            const uint64_t rel = (uint64_t) (uintptr_t) p - (uint64_t) (uintptr_t) base_;
            for (int64_t s = up.lo; s < up.hi; ++s)
                off_[(size_t) s] = rel + (size_off_[(size_t) s] - size_off_[(size_t) up.lo]);
            if (up.hi == slots_)
                off_[(size_t) slots_] = rel + (size_off_[(size_t) slots_] - size_off_[(size_t) up.lo]);
            changed = true;
            at += (int64_t) up.bytes;
            ++cur;
        }
        if (cur > 0) {
            live_slots_ = usm_pieces_[(size_t) (cur - 1)].hi;
            last_piece_first_ = cur > 1 ? usm_pieces_[(size_t) (cur - 1)].lo : 0;
        }
        if (changed) ++off_epoch_;
        return true;
    }
    if (segs_.empty()) {
        err = "the expert cache is not segmented (the engine needs --vram-elastic)";
        return false;
    }
    int64_t at = mapped_bytes();
    while (mapped_segs_ < (int64_t) segs_.size() && at + seg_size_[(size_t) mapped_segs_] <= want_bytes) {
        const size_t i = (size_t) mapped_segs_;
        segs_[i] = strata::gpu::vmem_map(base_ + i * (size_t) seg_, (size_t) seg_size_[i]);
        if (segs_[i] == nullptr) {
            err = std::string("the device has no memory for another expert-cache segment: ") + strata::gpu::last_error();
            live_slots_ = slots_within(mapped_bytes());
            return false;
        }
        at += seg_size_[i];
        ++mapped_segs_;
    }
    live_slots_ = slots_within(mapped_bytes());
    return true;
}


namespace {
bool g_cache_vmm = false;   // set_vmm

// upstream e008709d (#5708): a failed free-memory query is not a full card.  The size checks below go on without the
// figure, so say once why (a "0 MiB free" would read as a measurement).
void note_free_query_error(const char* where) {
    static std::atomic<bool> said{false};
    if (!said.exchange(true))
        std::fprintf(stderr, "xestrata: the GPU's free memory could not be read (%s); the expert cache is sized at %s without that check\n",
                     strata::gpu::last_error(), where);
}

// STRATA_TEST_ALLOC_FAIL=N: the first N single allocations of the cache fail as a refused allocation does, so the
// piece fallback and its give-up can be tested without a driver in that state (the B70's xe, 2026-10-22: 25.5 GiB
// refused with 26.4 GiB reported free, every retry after it refused).
bool fake_alloc_fail() {
    static const char* const kEnv = "TEST_ALLOC_FAIL", *const kSet = "XESTRATA_TEST_ALLOC_FAIL";
    const char* v = strata::env_get(kEnv);
    char* end = nullptr;
    const long n = v != nullptr ? std::strtol(v, &end, 10) : 0;
    if (n <= 0 || end == v) return false;
    char one[8] = "1";
    std::snprintf(one, sizeof one, "%ld", n - 1);   // counts down, so a test can stage several cases
#if defined(_WIN32)
    _putenv_s(kSet, one);
#else
    ::setenv(kSet, one, 1);
#endif
    return true;
}

// STRATA_TEST_PIECE_FAIL=N: the first N piece allocations from the second piece on fail (never the first: a refusal
// of it leaves no prefix to keep, the same give-up as no piece at all).
bool fake_piece_fail(bool first) {
    if (first) return false;
    static const char* const kEnv = "TEST_PIECE_FAIL", *const kSet = "XESTRATA_TEST_PIECE_FAIL";
    const char* v = strata::env_get(kEnv);
    char* end = nullptr;
    const long n = v != nullptr ? std::strtol(v, &end, 10) : 0;
    if (n <= 0 || end == v) return false;
    char one[8];
    std::snprintf(one, sizeof one, "%ld", n - 1);
#if defined(_WIN32)
    _putenv_s(kSet, one);
#else
    ::setenv(kSet, one, 1);
#endif
    return true;
}
}  // namespace

void ExpertCache::set_vmm(bool enabled) { g_cache_vmm = enabled; }

bool ExpertCache::open(int64_t n_slots, int64_t n_layers, int64_t n_expert, int64_t blob_bytes,
                       std::string& err) {
    close();
    if (n_slots <= 0) {
        err = "ExpertCache: n_slots must be positive";
        return false;
    }
    if (n_layers <= 0 || n_expert <= 0 || blob_bytes <= 0) {
        err = "ExpertCache: n_layers, n_expert and blob_bytes must all be positive";
        return false;
    }

    const uint64_t want = (uint64_t) n_slots * (uint64_t) blob_bytes;
    alloc_refused_ = false;

    // ---- **THE ALLOCATION IS CHECKED AGAINST THE CARD, NOT AGAINST THE REQUEST.**
    //
    // `cudaMalloc` failing is the easy case. The one that matters is a machine where the weights already own
    // most of VRAM: the cache then takes what is left and `slots()` would report the number ASKED FOR while
    // `device_slot()` walks off the end. So the free-VRAM figure is read and compared BEFORE the allocation,
    // and the two numbers are named in the refusal.
    size_t free_b = 0, total_b = 0;
    if (!strata::gpu::mem_info(&free_b, &total_b)) note_free_query_error("open");
    else {
        if ((uint64_t) free_b < want) {
            err = "ExpertCache: " + std::to_string(n_slots) + " slots of " +
                  std::to_string((long long) (blob_bytes >> 20)) + " MiB = " +
                  std::to_string((long long) (want >> 20)) + " MiB, but only " +
                  std::to_string((long long) (free_b >> 20)) + " MiB of VRAM is free (" +
                  std::to_string((long long) ((total_b - free_b) >> 20)) + " MiB of " +
                  std::to_string((long long) (total_b >> 20)) + " MiB total). Lower --expert-cache.";
            return false;
        }
    }

    if (seg_req_ > 0) {   // #533: --vram-elastic: physical segments behind one address range (zeroed below)
        if (!open_segmented(want, err)) return false;
    } else if (usm_piece_req_ > 0 && blob_bytes > 1 && !(g_cache_vmm && vmm_available())) {
        std::vector<uint64_t> off((size_t) n_slots + 1, 0);
        for (size_t i = 0; i < (size_t) n_slots; ++i) off[i + 1] = off[i] + (uint64_t) blob_bytes;
        if (!open_usm_elastic(off, err)) return false;
        start_tables(n_slots, n_layers, n_expert, blob_bytes);
        return true;
    } else if (g_cache_vmm && vmm_available()) {
        // the elastic K/V: every chunk mapped now; the K/V may later take some of them (and give them back)
        auto r = std::make_unique<VmmRange>();
        if (!r->reserve(want, /*expert_home=*/true) || !r->map_range(0, r->chunks(), [] { return (VmmChunk) 0; })) {
            char buf[256];
            std::snprintf(buf, sizeof buf, "ExpertCache: mapping %.2f GiB of VRAM failed: out of memory",
                          (double) want / 1073741824.0);
            err = buf;
            return false;
        }
        base_ = r->base();
        vmm_ = std::move(r);
    } else {
        void* taken = nullptr;
        bool got = strata::gpu::alloc_device(&taken, (size_t) want);
        if (got && fake_alloc_fail()) {
            strata::gpu::free(taken);
            taken = nullptr;
            got = false;
        }
        if (!got) {
            alloc_refused_ = true;
            // The one allocation was refused.  A driver can refuse one large allocation while smaller ones fit, and
            // a refused allocation leaves its bytes counted as used, so every smaller whole-arena retry is refused by
            // the check above (the B70's xe driver, 2026-10-22: 25.5 GiB refused with 26.4 GiB reported free, then
            // eight retries, all refused).  Take the cache in pieces instead - an eighth of it at most each - and
            // keep the prefix the device gives; `blob_bytes > 1` keeps open_sized's byte-sized route out (it builds
            // its own pieces from the real slot table).
            const uint64_t piece = std::min(std::max<uint64_t>(want / 8, 256u << 20), max_alloc_bytes());
            int64_t fitted = 0;
            if (want > piece && blob_bytes > 1) {
                std::vector<uint64_t> off((size_t) n_slots + 1, 0);
                for (size_t i = 0; i < (size_t) n_slots; ++i) off[i + 1] = off[i] + (uint64_t) blob_bytes;
                if (alloc_pieces(off, piece, true, &fitted, err)) {
                    std::fprintf(stderr, "xestrata: expert cache: the one allocation of %lld MiB was refused; %lld slots "
                                         "(%lld MiB) taken in pieces instead\n",
                                 (long long) (want >> 20), (long long) fitted,
                                 (long long) (slot_end(fitted) >> 20));
                    start_tables(fitted, n_layers, n_expert, blob_bytes);
                    return true;
                }
            }
            base_ = nullptr;
            err = "ExpertCache: device allocation of " + std::to_string((long long) (want >> 20)) + " MiB failed: " +
                  strata::gpu::last_error();
            return false;
        }
        base_ = static_cast<uint8_t*>(taken);
    }
    // Zeroed so a slot read before it is filled is a DETERMINISTIC wrong answer rather than whatever the
    // allocator handed back.  A stale block of a previous process's memory would still sum to finite floats.
    if (!skip_initial_zero_) {
        if (!strata::gpu::memset(base_, 0, (size_t) want)) {
            err = std::string("ExpertCache: zeroing the slot arena failed: ") + strata::gpu::last_error();
            close();
            return false;
        }
    }

    start_tables(n_slots, n_layers, n_expert, blob_bytes);
    return true;
}

void ExpertCache::start_tables(int64_t n_slots, int64_t n_layers, int64_t n_expert, int64_t blob_bytes) {
    residency_.assign((size_t) (n_layers * n_expert), kNotResident);
    slots_ = n_slots;
    live_slots_ = n_slots;
    n_layers_ = n_layers;
    n_expert_ = n_expert;
    blob_ = blob_bytes;
    next_free_ = 0;
    fills_ = 0;
    admitted_ = 0;
    // R4.2g: each layer starts at the bottom of its own range.  Built here rather than lazily so `admit`
    // stays allocation-free on the token path.
    layer_next_.assign((size_t) (n_layers > 0 ? n_layers : 0), 0);
    for (int64_t l = 0; l < n_layers; ++l) {
        int64_t lo = 0, hi = 0;
        layer_slot_range(l, lo, hi);
        layer_next_[(size_t) l] = (int32_t) lo;
    }
}

// set_max_piece: the slots in runs of at most piece_max_ bytes, taken from the end so the last run (the prompt path's
// loan) is the largest; each run one allocation.  off_ gets each slot's address relative to slot 0's (modulo 2^64:
// the kernels add it to slot 0's address), size_off_ the offsets by size for bytes().
bool ExpertCache::alloc_pieces(const std::vector<uint64_t>& size_off, uint64_t piece_max, bool best_effort,
                               int64_t* fitted, std::string& err) {
    const size_t n = size_off.size() - 1;
    const uint64_t want = size_off.back();
    if (!best_effort) {
        size_t free_b = 0, total_b = 0;
        if (!strata::gpu::mem_info(&free_b, &total_b)) note_free_query_error("alloc_pieces");
        else if ((uint64_t) free_b < want) {
            err = "ExpertCache: " + std::to_string((long long) (want >> 20)) + " MiB of slots, but only " +
                  std::to_string((long long) (free_b >> 20)) + " MiB of VRAM is free";
            return false;
        }
    }
    std::vector<size_t> first;   // each run's first slot, from the last run back
    for (size_t end = n; end > 0;) {
        size_t b = end;
        while (b > 0 && size_off[end] - size_off[b - 1] <= piece_max) --b;
        if (b == end) { err = "ExpertCache: a slot is larger than the device's largest allocation"; return false; }
        first.push_back(b);
        end = b;
    }
    std::reverse(first.begin(), first.end());
    std::vector<uint64_t> addr(n + 1, 0);
    size_t done = 0;   // pieces actually allocated (a best-effort stop leaves the tail unallocated)
    for (size_t r = 0; r < first.size(); ++r) {
        const size_t lo = first[r], hi = r + 1 < first.size() ? first[r + 1] : n;
        const uint64_t bytes = size_off[hi] - size_off[lo];
        void* p = nullptr;
        bool got = strata::gpu::alloc_device(&p, (size_t) bytes);
        if (got && fake_piece_fail(r == 0)) {
            strata::gpu::free(p);
            p = nullptr;
            got = false;
        }
        if (!got || (!skip_initial_zero_ && !strata::gpu::memset(p, 0, (size_t) bytes))) {
            if (p != nullptr) strata::gpu::free(p);
            // best effort: the pieces before this one stay, the slots they cover are the cache
            if (best_effort && r > 0) {
                if (fitted != nullptr) *fitted = (int64_t) first[r];
                break;
            }
            err = "ExpertCache: device allocation of " + std::to_string((long long) (bytes >> 20)) + " MiB (a piece of " +
                  std::to_string((long long) (want >> 20)) + " MiB) failed: " + strata::gpu::last_error();
            close();
            return false;
        }
        if (r == 0) base_ = static_cast<uint8_t*>(p);
        else pieces_.push_back(p);
        piece_ranges_.emplace_back((int64_t) lo, (int64_t) hi);
        const uint64_t at = (uint64_t) (uintptr_t) p - (uint64_t) (uintptr_t) base_;
        for (size_t i = lo; i <= hi; ++i) addr[i] = at + (size_off[i] - size_off[lo]);
        if (best_effort && fitted != nullptr) *fitted = (int64_t) hi;   // slots [0, hi) are covered
        ++done;
    }
    if (best_effort && fitted != nullptr && *fitted <= 0) {
        err = "ExpertCache: not even one piece of the cache could be allocated";
        close();
        return false;
    }
    // the last ALLOCATED piece's first slot: the slots from it lie back to back (a best-effort stop takes pieces
    // [0, done), and `first.back()` would name an unallocated one)
    last_piece_first_ = done > 1 ? (int64_t) first[done - 1] : 0;
    off_ = std::move(addr);
    size_off_ = size_off;
    return true;
}

bool ExpertCache::open_usm_elastic(const std::vector<uint64_t>& size_off, std::string& err) {
    const size_t n = size_off.size() - 1;
    if (n == 0) { err = "ExpertCache: no slots"; return false; }
    const uint64_t want = size_off.back();
    size_t free_b = 0, total_b = 0;
    if (!strata::gpu::mem_info(&free_b, &total_b)) note_free_query_error("open_usm_elastic");
    else if ((uint64_t) free_b < want) {
        err = "ExpertCache: " + std::to_string((long long) (want >> 20)) + " MiB of slots, but only " +
              std::to_string((long long) (free_b >> 20)) + " MiB of VRAM is free";
        return false;
    }
    const uint64_t dev_cap = max_alloc_bytes();
    const uint64_t p_cap = std::min<uint64_t>(std::max<uint64_t>(usm_piece_req_, 64ull << 20), dev_cap);
    size_t mid_end = n;
    bool have_tail = false;
    if (usm_tail_min_req_ > 0 && n >= 2) {
        const uint64_t tail_cap = std::min<uint64_t>(usm_tail_min_req_, dev_cap);
        size_t b = n;
        while (b > 1 && size_off[n] - size_off[b - 1] <= dev_cap && size_off[n] - size_off[b] < tail_cap) --b;
        if (b < n && size_off[n] - size_off[b] <= dev_cap) {
            mid_end = b;
            have_tail = true;
        }
    }
    std::vector<UsmPiece> plan;
    for (size_t lo = 0; lo < mid_end;) {
        size_t hi = lo;
        while (hi < mid_end && size_off[hi + 1] - size_off[lo] <= p_cap) ++hi;
        if (hi == lo) {
            if (size_off[lo + 1] - size_off[lo] > dev_cap) {
                err = "ExpertCache: a slot is larger than the device's largest allocation";
                return false;
            }
            hi = lo + 1;
        }
        plan.push_back(UsmPiece{nullptr, (int64_t) lo, (int64_t) hi, size_off[hi] - size_off[lo]});
        lo = hi;
    }
    if (have_tail) {
        plan.push_back(UsmPiece{nullptr, (int64_t) mid_end, (int64_t) n, size_off[n] - size_off[mid_end]});
    }
    std::vector<uint64_t> addr(n + 1, 0);
    for (size_t r = 0; r < plan.size(); ++r) {
        UsmPiece& up = plan[r];
        void* p = nullptr;
        bool got = strata::gpu::alloc_device(&p, (size_t) up.bytes);
        if (got && fake_piece_fail(r == 0)) {
            strata::gpu::free(p);
            p = nullptr;
            got = false;
        }
        if (!got || (!skip_initial_zero_ && !strata::gpu::memset(p, 0, (size_t) up.bytes))) {
            if (p != nullptr) strata::gpu::free(p);
            for (size_t j = 0; j < r; ++j)
                if (plan[j].ptr != nullptr) strata::gpu::free(plan[j].ptr);
            base_ = nullptr;
            err = "ExpertCache: device allocation of " + std::to_string((long long) (up.bytes >> 20)) +
                  " MiB (a piece of " + std::to_string((long long) (want >> 20)) + " MiB) failed: " +
                  strata::gpu::last_error();
            return false;
        }
        up.ptr = p;
        if (r == 0) base_ = static_cast<uint8_t*>(p);
        const uint64_t rel = (uint64_t) (uintptr_t) p - (uint64_t) (uintptr_t) base_;
        for (int64_t s = up.lo; s < up.hi; ++s)
            addr[(size_t) s] = rel + (size_off[(size_t) s] - size_off[(size_t) up.lo]);
        if (r + 1 == plan.size())
            addr[n] = rel + (size_off[n] - size_off[(size_t) up.lo]);
    }
    usm_pieces_ = std::move(plan);
    last_piece_first_ = usm_pieces_.size() > 1 ? usm_pieces_.back().lo : 0;
    off_ = std::move(addr);
    size_off_ = size_off;
    off_epoch_ = 1;
    return true;
}

int64_t ExpertCache::usm_freeable_bytes(int64_t slot_lo, int64_t slot_hi) const {
    int64_t b = 0;
    for (size_t r = 1; r < usm_pieces_.size(); ++r) {
        const UsmPiece& up = usm_pieces_[r];
        if (up.ptr != nullptr && up.lo >= slot_lo && up.hi <= slot_hi) b += (int64_t) up.bytes;
    }
    return b;
}

int64_t ExpertCache::usm_unmapped_bytes(int64_t slot_lo, int64_t slot_hi) const {
    int64_t b = 0;
    for (size_t r = 1; r < usm_pieces_.size(); ++r) {
        const UsmPiece& up = usm_pieces_[r];
        if (up.ptr == nullptr && up.lo >= slot_lo && up.hi <= slot_hi) b += (int64_t) up.bytes;
    }
    return b;
}

int64_t ExpertCache::usm_unmap_range(int64_t slot_lo, int64_t slot_hi) {
    int64_t freed = 0;
    for (size_t r = 1; r < usm_pieces_.size(); ++r) {
        UsmPiece& up = usm_pieces_[r];
        if (up.ptr != nullptr && up.lo >= slot_lo && up.hi <= slot_hi) {
            strata::gpu::free(up.ptr);
            up.ptr = nullptr;
            freed += (int64_t) up.bytes;
        }
    }
    return freed;
}

int64_t ExpertCache::usm_remap_range(int64_t slot_lo, int64_t slot_hi, int64_t max_bytes) {
    int64_t added = 0;
    bool changed = false;
    for (size_t r = 1; r < usm_pieces_.size(); ++r) {
        UsmPiece& up = usm_pieces_[r];
        if (up.ptr != nullptr || up.lo < slot_lo || up.hi > slot_hi) continue;
        if (added >= max_bytes) break;
        void* p = nullptr;
        if (!strata::gpu::alloc_device(&p, (size_t) up.bytes) ||
            !strata::gpu::memset(p, 0, (size_t) up.bytes)) {
            if (p != nullptr) strata::gpu::free(p);
            break;
        }
        up.ptr = p;
        const uint64_t rel = (uint64_t) (uintptr_t) p - (uint64_t) (uintptr_t) base_;
        for (int64_t s = up.lo; s < up.hi; ++s)
            off_[(size_t) s] = rel + (size_off_[(size_t) s] - size_off_[(size_t) up.lo]);
        if (up.hi == slots_)
            off_[(size_t) slots_] = rel + (size_off_[(size_t) slots_] - size_off_[(size_t) up.lo]);
        added += (int64_t) up.bytes;
        changed = true;
    }
    if (changed) ++off_epoch_;
    return added;
}

bool ExpertCache::usm_slot_mapped(int64_t slot) const {
    if (usm_pieces_.empty()) return slot >= 0 && slot < live_slots_;
    for (const UsmPiece& up : usm_pieces_) {
        if (slot >= up.lo && slot < up.hi) return up.ptr != nullptr;
    }
    return false;
}

void ExpertCache::collect_usm_borrow_pieces(int64_t first_slot,
                                            std::vector<std::pair<uint8_t*, uint64_t>>& out) const {
    out.clear();
    if (first_slot < 0) first_slot = 0;
    for (const UsmPiece& up : usm_pieces_) {
        if (up.ptr == nullptr || up.hi <= first_slot || up.lo >= live_slots_) continue;
        const int64_t s0 = std::max<int64_t>(up.lo, first_slot);
        const int64_t s1 = std::min<int64_t>(up.hi, live_slots_);
        if (s1 > s0) {
            out.emplace_back(const_cast<uint8_t*>(device_slot((int32_t) s0)),
                             size_off_[(size_t) s1] - size_off_[(size_t) s0]);
        }
    }
}

void ExpertCache::collect_borrow_pieces(int64_t first_slot,
                                        std::vector<std::pair<uint8_t*, uint64_t>>& out) const {
    out.clear();
    if (base_ == nullptr || live_slots_ <= 0) return;
    if (first_slot < 0) first_slot = 0;
    if (first_slot >= live_slots_) return;
    if (!usm_pieces_.empty()) {
        collect_usm_borrow_pieces(first_slot, out);
        return;
    }
    if (!piece_ranges_.empty()) {
        for (const auto& [lo, hi] : piece_ranges_) {
            if (hi <= first_slot || lo >= live_slots_) continue;
            const int64_t s0 = std::max<int64_t>(lo, first_slot);
            const int64_t s1 = std::min<int64_t>(hi, live_slots_);
            if (s1 > s0) {
                out.emplace_back(const_cast<uint8_t*>(device_slot((int32_t) s0)),
                                 (uint64_t) (slot_end(s1) - slot_end(s0)));
            }
        }
        return;
    }
    const int64_t bytes = slot_end(live_slots_) - slot_end(first_slot);
    if (bytes > 0) out.emplace_back(const_cast<uint8_t*>(device_slot((int32_t) first_slot)), (uint64_t) bytes);
}

bool ExpertCache::open_pieces(const std::vector<uint64_t>& size_off, std::string& err) {
    return alloc_pieces(size_off, piece_max_, false, nullptr, err);
}

bool ExpertCache::zero_slot(int32_t slot) {
    uint8_t* dst = device_slot(slot);
    if (dst == nullptr) return false;
    const int64_t n = slot_end((int64_t) slot + 1) - slot_end((int64_t) slot);
    if (n <= 0) return true;
    return strata::gpu::memset(dst, 0, (size_t) n);
}

bool ExpertCache::zero_arena() {
    if (base_ == nullptr) return true;
    if (!usm_pieces_.empty()) {
        if (skip_initial_zero_) {
            for (const UsmPiece& up : usm_pieces_)
                if (up.ptr != nullptr && !strata::gpu::memset(up.ptr, 0, (size_t) up.bytes)) return false;
        }
        return true;
    }
    if (!pieces_.empty()) {
        if (skip_initial_zero_) {
            for (int32_t s = 0; s < (int32_t) live_slots_; ++s)
                if (!zero_slot(s)) return false;
        }
        return true;   // already zeroed piece by piece when skip_initial_zero_ is false
    }
    return strata::gpu::memset(base_, 0, (size_t) std::max<int64_t>(mapped_bytes(), 0));
}

bool ExpertCache::open_sized(const std::vector<int64_t>& slot_bytes, int64_t n_layers, int64_t n_expert,
                             std::string& err) {
    if (slot_bytes.empty()) { err = "ExpertCache: no slots"; return false; }
    int64_t mx = 0;
    std::vector<uint64_t> off(slot_bytes.size() + 1, 0);
    for (size_t i = 0; i < slot_bytes.size(); ++i) {
        // 256-byte aligned slots, so every blob starts where the kernels' vector loads expect it
        off[i + 1] = off[i] + ((uint64_t) slot_bytes[i] + 255) / 256 * 256;
        mx = slot_bytes[i] > mx ? slot_bytes[i] : mx;
    }
    if (usm_piece_req_ > 0 && seg_req_ == 0 && !(g_cache_vmm && vmm_available())) {
        close();
        if (!open_usm_elastic(off, err)) return false;
        start_tables((int64_t) slot_bytes.size(), n_layers, n_expert, mx);
        return true;
    }
    if (piece_max_ > 0 && off.back() > piece_max_ && seg_req_ == 0 && !(g_cache_vmm && vmm_available())) {
        close();
        if (!open_pieces(off, err)) return false;
        start_tables((int64_t) slot_bytes.size(), n_layers, n_expert, mx);
        // start_tables seeded the cursors on these slots: nothing below to redo
        return true;
    }
    // one allocation of the summed size, through the uniform path's checks: n "slots" of 1 byte
    if (!open((int64_t) off.back(), n_layers, n_expert, 1, err)) {
        // The one allocation was refused (see open()'s pieces fallback - `alloc_refused_` says the allocation, not
        // the pre-check, was what failed): try the same arena in pieces of an eighth (at least 256 MiB, at most the
        // device's largest allocation), keeping the prefix the device gives.
        const uint64_t want = off.back();
        const uint64_t piece = std::min(std::max<uint64_t>(want / 8, 256u << 20), max_alloc_bytes());
        int64_t fitted = 0;
        if (alloc_refused_ && want > piece && alloc_pieces(off, piece, true, &fitted, err)) {
            std::fprintf(stderr, "xestrata: expert cache: the one allocation of %lld MiB was refused; %lld slots "
                                 "(%lld MiB) taken in pieces instead\n",
                         (long long) (want >> 20), (long long) fitted, (long long) (slot_end(fitted) >> 20));
            start_tables(fitted, n_layers, n_expert, mx);   // seeds the layers' cursors on these slots (#369)
            return true;
        }
        return false;
    }
    slots_ = (int64_t) slot_bytes.size();
    live_slots_ = slots_;
    blob_ = mx;
    off_ = std::move(off);
    // #369: each layer's cursor at the bottom of its own range, as open() seeds it - open() above ran on byte-sized
    // "slots", so its seeds are not slot indices
    layer_next_.assign((size_t) (n_layers > 0 ? n_layers : 0), 0);
    for (int64_t l = 0; l < n_layers; ++l) {
        int64_t lo = 0, hi = 0;
        layer_slot_range(l, lo, hi);
        layer_next_[(size_t) l] = (int32_t) lo;
    }
    return true;
}

void ExpertCache::close() {
    off_.clear();
    size_off_.clear();
    last_piece_first_ = 0;
    if (!usm_pieces_.empty()) {
        for (UsmPiece& up : usm_pieces_)
            if (up.ptr != nullptr) strata::gpu::free(up.ptr);
        usm_pieces_.clear();
        base_ = nullptr;
    }
    for (void* p : pieces_) strata::gpu::free(p);
    pieces_.clear();
    piece_ranges_.clear();
    if (!segs_.empty()) {
        release_segmented();
    } else if (vmm_) {
        vmm_.reset();   // unmaps and frees every chunk it still holds
        base_ = nullptr;
    } else if (base_ != nullptr) {
        strata::gpu::free(base_);
        base_ = nullptr;
    }
    residency_.clear();
    slots_ = 0;
    live_slots_ = 0;
    n_layers_ = 0;
    n_expert_ = 0;
    blob_ = 0;
    next_free_ = 0;
    fills_ = 0;
    admitted_ = 0;
    layer_next_.clear();
}

bool ExpertCache::close_synced(int device) {
    off_.clear();
    size_off_.clear();
    last_piece_first_ = 0;
    std::vector<const void*> ptrs;
    if (!usm_pieces_.empty()) {
        for (UsmPiece& up : usm_pieces_)
            if (up.ptr != nullptr) ptrs.push_back(up.ptr);
        usm_pieces_.clear();
        base_ = nullptr;
    }
    for (void* p : pieces_)
        if (p != nullptr) ptrs.push_back(p);
    pieces_.clear();
    piece_ranges_.clear();
    if (!segs_.empty()) {
        release_segmented();
    } else if (vmm_) {
        vmm_.reset();
        base_ = nullptr;
    } else if (base_ != nullptr) {
        ptrs.push_back(base_);
        base_ = nullptr;
    }
    if (!ptrs.empty()) {
        strata::gpu::free_batch_synced(device, ptrs.data(), ptrs.size());
    }
    residency_.clear();
    slots_ = 0;
    live_slots_ = 0;
    n_layers_ = 0;
    n_expert_ = 0;
    blob_ = 0;
    next_free_ = 0;
    fills_ = 0;
    admitted_ = 0;
    layer_next_.clear();
    return true;
}

/// R4.2g.  Layer `l` owns `[l*q, (l+1)*q)` with `q = slots_ / n_layers_`; the LAST layer takes whatever is
/// left over, so the ranges always cover `0..slots_` exactly and no slot is orphaned by the division.
void ExpertCache::layer_slot_range(int64_t layer, int64_t& lo, int64_t& hi) const {
    lo = 0;
    hi = 0;
    if (n_layers_ <= 0 || slots_ <= 0 || layer < 0 || layer >= n_layers_) return;
    const int64_t q = slots_ / n_layers_;
    lo = layer * q;
    hi = (layer == n_layers_ - 1) ? slots_ : (layer + 1) * q;
}

int32_t ExpertCache::slot_of(int64_t layer, int64_t expert) const {
    if (layer < 0 || layer >= n_layers_ || expert < 0 || expert >= n_expert_) return kNotResident;
    return residency_[(size_t) (layer * n_expert_ + expert)];
}

int32_t ExpertCache::admit(int64_t layer, int64_t expert) {
    if (layer < 0 || layer >= n_layers_ || expert < 0 || expert >= n_expert_) return kNotResident;
    const size_t at = (size_t) (layer * n_expert_ + expert);
    if (residency_[at] != kNotResident) return residency_[at];
    // R4.2g: THE PER-LAYER PATH.  Same "no eviction" rule, but the ceiling is this layer's own range rather
    // than one counter shared by all 48 - which is what confined the measured hit rate to 2.97%.
    if (per_layer_) {
        if (layer_next_.empty()) return kNotResident;
        int64_t lo = 0, hi = 0;
        layer_slot_range(layer, lo, hi);
        if ((int64_t) layer_next_[(size_t) layer] >= hi) return kNotResident;   // this layer's quota is full
        residency_[at] = layer_next_[(size_t) layer]++;
        ++admitted_;
        return residency_[at];
    }
    if (next_free_ >= live_slots_) return kNotResident;   // full: no eviction, deliberately - see the header
    residency_[at] = (int32_t) next_free_;
    return (int32_t) next_free_++;
}

void ExpertCache::replace_resident(int32_t out, int32_t in, int32_t slot) {
    if (out != in && residency_[(size_t) out] == slot && residency_[(size_t) in] == kNotResident) {
        residency_[(size_t) out] = kNotResident;
        residency_[(size_t) in] = slot;
    }
}

uint8_t* ExpertCache::device_slot(int32_t slot) {
    if (slot < 0 || slot >= slots_) return nullptr;
    if (!off_.empty()) return base_ + off_[(size_t) slot];
    return base_ + (size_t) slot * (size_t) blob_;
}

const uint8_t* ExpertCache::device_slot(int32_t slot) const {
    if (slot < 0 || slot >= slots_) return nullptr;
    if (!off_.empty()) return base_ + off_[(size_t) slot];
    return base_ + (size_t) slot * (size_t) blob_;
}

bool ExpertCache::slot_copy_size(int32_t slot, int64_t bytes, size_t& n, std::string& err) const {
    if (slot < 0 || slot >= slots_) {
        err = "ExpertCache: slot outside the arena";
        return false;
    }
    const int64_t capacity = slot_end((int64_t) slot + 1) - slot_end(slot);
    if (bytes < 0 || bytes > capacity) {
        err = "ExpertCache: requested bytes exceed the selected slot";
        return false;
    }
    n = (size_t) (bytes > 0 ? bytes : capacity);
    return true;
}

bool ExpertCache::fill_slot(int32_t slot, const uint8_t* host_blob, void* stream, std::string& err, int64_t bytes) {
    size_t n = 0;
    if (!slot_copy_size(slot, bytes, n, err)) return false;
    uint8_t* dst = device_slot(slot);
    if (dst == nullptr) {
        err = "ExpertCache::fill_slot: slot " + std::to_string(slot) + " is outside 0.." +
              std::to_string(slots_ - 1);
        return false;
    }
    if (host_blob == nullptr) {
        err = "ExpertCache::fill_slot: the host blob is null";
        return false;
    }
    const bool e = strata::gpu::copy_async(dst, host_blob, n, stream);
    if (!e) {
        err = std::string("ExpertCache::fill_slot: ") + strata::gpu::last_error();
        return false;
    }
    ++fills_;
    return true;
}

bool ExpertCache::fill_slot_blocking(int32_t slot, const uint8_t* host_blob, std::string& err, int64_t bytes) {
    size_t n = 0;
    if (!slot_copy_size(slot, bytes, n, err)) return false;
    uint8_t* dst = device_slot(slot);
    if (dst == nullptr) {
        err = "ExpertCache::fill_slot_blocking: slot outside the arena";
        return false;
    }
    if (host_blob == nullptr) {
        err = "ExpertCache::fill_slot_blocking: the host blob is null";
        return false;
    }
    const bool e = strata::gpu::copy(dst, host_blob, n);
    if (!e) {
        err = std::string("ExpertCache::fill_slot_blocking: ") + strata::gpu::last_error();
        return false;
    }
    ++fills_;
    return true;
}

bool ExpertCache::fill_slot_queued(int32_t slot, const uint8_t* host_blob, std::string& err, int64_t bytes) {
    size_t n = 0;
    if (!slot_copy_size(slot, bytes, n, err)) return false;
    uint8_t* dst = device_slot(slot);
    if (dst == nullptr || host_blob == nullptr) {
        err = dst == nullptr ? "ExpertCache::fill_slot_queued: slot outside the arena"
                             : "ExpertCache::fill_slot_queued: the host blob is null";
        return false;
    }
    const bool e = strata::gpu::copy_async(dst, host_blob, n, 0);
    if (!e) {
        err = std::string("ExpertCache::fill_slot_queued: ") + strata::gpu::last_error();
        return false;
    }
    ++fills_;
    return true;
}

bool ExpertCache::fill_slots_queued_batch(const std::vector<BatchFill>& items, std::string& err) {
    if (items.empty()) return true;
    std::vector<strata::gpu::CopyOp> ops;
    ops.reserve(items.size());
    for (const BatchFill& it : items) {
        size_t n = 0;
        if (!slot_copy_size(it.slot, it.bytes, n, err)) return false;
        uint8_t* dst = device_slot(it.slot);
        if (dst == nullptr || it.host_blob == nullptr) {
            err = dst == nullptr ? "ExpertCache::fill_slots_queued_batch: slot outside the arena"
                                 : "ExpertCache::fill_slots_queued_batch: the host blob is null";
            return false;
        }
        ops.push_back(strata::gpu::CopyOp{dst, it.host_blob, n});
    }
    if (!strata::gpu::copy_batch_async(ops.data(), ops.size(), nullptr, "ExpertCache batch fill")) {
        err = std::string("ExpertCache::fill_slots_queued_batch: ") + strata::gpu::last_error();
        return false;
    }
    fills_ += static_cast<int64_t>(ops.size());
    return true;
}

bool ExpertCache::sync_queued(std::string& err) {
    const bool e = strata::gpu::stream_sync(0);
    if (!e) {
        err = std::string("ExpertCache::sync_queued: ") + strata::gpu::last_error();
        return false;
    }
    return true;
}

bool ExpertCache::verify_slot(int32_t slot, const uint8_t* host_blob, std::string& err, int64_t bytes) {
    size_t nb = 0;
    if (!slot_copy_size(slot, bytes, nb, err) || host_blob == nullptr) {
        if (host_blob == nullptr) err = "ExpertCache::verify_slot: the host blob is null";
        return false;
    }
    const uint8_t* src = device_slot(slot);
    if (src == nullptr) {
        err = "ExpertCache::verify_slot: slot outside the arena";
        return false;
    }
    // `cudaMemcpy` and not `cudaMemcpyAsync`: this is a startup check, and a check that can be read before it
    // has happened is not a check.  It also synchronises the fills queued before it, which is what makes the
    // comparison meaningful.
    std::vector<uint8_t> got((size_t) nb);
    const bool e = strata::gpu::copy(got.data(), src, (size_t) nb);
    if (!e) {
        err = std::string("ExpertCache::verify_slot: ") + strata::gpu::last_error();
        return false;
    }
    if (std::memcmp(got.data(), host_blob, (size_t) nb) != 0) {
        size_t first = 0;
        while (first < (size_t) nb && got[first] == host_blob[first]) ++first;
        char buf[256];
        std::snprintf(buf, sizeof buf,
                      "ExpertCache::verify_slot: slot %d differs from the arena at byte %llu (of %lld)",
                      (int) slot, (unsigned long long) first, (long long) nb);
        err = buf;
        return false;
    }
    return true;
}

}  // namespace strata::core
