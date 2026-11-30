// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/core/draft_head.cpp - see include/strata/core/draft_head.hpp.
#include "strata/core/draft_head.hpp"

#include "strata/core/gpu.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/draft_head.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/platform/env.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <thread>
#include <vector>

namespace strata::core {
namespace k = strata::kernels;

namespace {

// The candidates taken again: 16 kept the rerank at 4-5 us of a draft step on the B70 and the RTX 4070, and the
// top-k at 22-58 us (32: 39-126, 64: 74-222; records/2026-10-26-plan/d1).  STRATA_DRAFT_INT2_K sets it (1..64).
int candidates() {
    static const int k = [] {
        const char* v = strata::env_get("DRAFT_INT2_K");
        const int n = v != nullptr ? (int) std::strtol(v, nullptr, 10) : 16;
        return std::clamp(n, 1, k::kTopKMax);
    }();
    return k;
}

}  // namespace

namespace {

// #474 (upstream f2aaba1): what to change when the draft head's token subset does not fit the VRAM left - a smaller
// subset that setup ships (data/draft_vocab_*.bin; their token counts below), and how to pick it.  Text only, after
// the failure: nothing changes for a start that fits.
void draft_head_hint(const char* who, int64_t n_tokens, int64_t row_bytes) {
    size_t free_b = 0, total_b = 0;
    const bool have_free = gpu::mem_info(&free_b, &total_b);
    auto mib = [&](int64_t n) { return (double) (n * row_bytes) / 1048576.0; };
    std::string free_s;
    if (have_free) {
        char b[64];
        std::snprintf(b, sizeof(b), " and %.0f MiB is free", (double) free_b / 1048576.0);
        free_s = b;
    }
    std::fprintf(stderr, "%s: the draft head over %lld tokens needs %.0f MiB of VRAM%s.\n", who, (long long) n_tokens,
                 mib(n_tokens), free_s.c_str());
    struct Subset { const char* name; int64_t tokens; const char* what; };
    static const Subset smaller[] = {{"cyrillic", 58963, "English, code and the Cyrillic script"},
                                     {"en", 40525, "English and code"}};
    std::string opts;
    for (const Subset& s : smaller)
        if (s.tokens < n_tokens) {
            char b[160];
            std::snprintf(b, sizeof(b), "%s--draft-vocab %s (%s, ~%.0f MiB)", opts.empty() ? "" : " or ", s.name,
                          s.what, mib(s.tokens));
            opts += b;
        }
    if (!opts.empty())
        std::fprintf(stderr, "%s: hint: a smaller draft vocabulary needs less VRAM: %s. Run ./setup.sh once "
                             "with it (./setup.sh --draft-vocab en) and the model keeps it (\"draft_vocab\" in its "
                             "xestrata-*.json config); or a smaller --context in setup.\n",
                     who, opts.c_str());
    else
        std::fprintf(stderr, "%s: hint: this is already the smallest shipped draft vocabulary: a smaller "
                             "--context (or closing what else uses the GPU) leaves it room.\n", who);
}

}  // namespace

DraftSubset::~DraftSubset() {
    if (mapping_ != nullptr) gpu::vmem_unmap(rows_, mapping_bytes_, mapping_);
    if (mapping_bytes_ != 0 && rows_ != nullptr) gpu::vmem_free(rows_, mapping_bytes_);
    else if (rows_ != nullptr) gpu::free(rows_);
    if (saved_rows_ != nullptr) gpu::free(saved_rows_);
    if (d_ids_ != nullptr) gpu::free(d_ids_);
}

int64_t DraftSubset::file_tokens(const std::string& path) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) return 0;
    std::fseek(f, 0, SEEK_END);
    const long size = std::ftell(f);
    std::fclose(f);
    return size >= 4 && size % 4 == 0 ? size / 4 : 0;
}

bool DraftSubset::load(const std::string& path, int64_t n_vocab, const void* head_rows, size_t row_bytes, void* stream,
                       const char* who, std::string& err, bool virtual_rows) {
    ids_.clear();
    if (std::FILE* f = std::fopen(path.c_str(), "rb")) {
        int32_t v = 0;
        while (std::fread(&v, sizeof v, 1, f) == 1)
            if (v >= 0 && v < n_vocab) ids_.push_back(v);
        std::fclose(f);
    }
    if (ids_.empty() || row_bytes == 0) {
        std::fprintf(stderr, "%s: %s: no draft tokens read; the drafts use the whole head\n", who, path.c_str());
        ids_.clear();
        return true;
    }
    const int64_t n = (int64_t) ids_.size();
    if (!gpu::alloc_device(&d_ids_, ids_.size() * 4)) {
        err = std::string(who) + ": the draft vocabulary does not fit";
        return false;
    }
    const size_t row_size = (size_t) n * row_bytes;
    if (virtual_rows) {
        const size_t gran = gpu::vmem_granularity();
        if (gran == 0) { err = std::string(who) + ": virtual memory granularity"; return false; }
        const size_t page = std::lcm(gran, size_t(2) << 20);
        mapping_bytes_ = ((row_size + page - 1) / page) * page;
        rows_ = static_cast<uint8_t*>(gpu::vmem_reserve(mapping_bytes_));
        if (rows_ != nullptr) mapping_ = gpu::vmem_map(rows_, mapping_bytes_);
    } else {
        rows_ = static_cast<uint8_t*>(gpu::alloc_device(row_size));
    }
    if (rows_ == nullptr || (virtual_rows && mapping_ == nullptr)) {
        err = std::string(who) + ": the draft head does not fit: " + gpu::last_error();
        draft_head_hint(who, n, (int64_t) row_bytes);
        return false;
    }
    if (!gpu::copy(d_ids_, ids_.data(), ids_.size() * 4)) {
        err = std::string(who) + ": the draft head's tokens";
        return false;
    }
    k::gather_rows(static_cast<const uint8_t*>(head_rows), (int64_t) row_bytes, d_ids_, n, rows_, stream);
    if (!(stream != nullptr ? gpu::stream_sync(stream) : gpu::device_sync())) {
        err = std::string(who) + ": the draft head's rows";
        return false;
    }
    bytes_ = (uint64_t) n * row_bytes + ids_.size() * 4;
    std::fprintf(stderr, "%s: draft head over %lld tokens (%.1f MiB)\n", who, (long long) n,
                 (double) ((uint64_t) n * row_bytes) / 1048576.0);
    return true;
}

bool DraftSubset::park(std::string& err, bool* returned) {
    if (mapping_ == nullptr) { err = "draft head: not mapped"; return false; }
    if (saved_rows_ == nullptr && !gpu::alloc_host(&saved_rows_, mapping_bytes_)) {
        err = "draft head: pinned memory allocation failed"; return false;
    }
    if (!gpu::copy(saved_rows_, rows_, mapping_bytes_) || !gpu::device_sync()) {
        err = "draft head: copy to host failed"; return false;
    }
    if (!(returned != nullptr ? gpu::vmem_unmap_returns(rows_, mapping_bytes_, mapping_, returned)
                              : gpu::vmem_unmap(rows_, mapping_bytes_, mapping_))) {
        err = std::string("draft head: unmap failed: ") + gpu::last_error(); return false;
    }
    mapping_ = nullptr;
    return true;
}

bool DraftSubset::restore(std::string& err) {
    if (mapping_ != nullptr || saved_rows_ == nullptr) { err = "draft head: not parked"; return false; }
    mapping_ = gpu::vmem_map(rows_, mapping_bytes_);
    if (mapping_ == nullptr || !gpu::copy(rows_, saved_rows_, mapping_bytes_) || !gpu::device_sync()) {
        err = "draft head: restore failed"; return false;
    }
    return true;
}

DraftHeadInt2::~DraftHeadInt2() {
    for (const void* p : {(const void*) codes_, (const void*) cand_, (const void*) cand_rows_, (const void*) cand_y_,
                          (const void*) scratch_})
        if (p != nullptr) gpu::free(p);
}

bool DraftHeadInt2::build(int type, int64_t n_rows, int n_in, const std::function<const uint8_t*(int64_t)>& row,
                          size_t exact_row_bytes, std::string& err) {
    if (n_rows <= 0 || n_in <= 0 || n_in % k::kInt2Group != 0) {
        err = "the draft head's rows are not whole groups of 128";
        return false;
    }
    if (k::cpu::native_row_bytes(type, n_in) == 0) {
        err = "the draft head's type has no host dequantizer";
        return false;
    }
    const size_t rb = k::int2_row_bytes(n_in);
    std::vector<uint8_t> host((size_t) n_rows * rb);
    // the rows to floats (ggml's dequantizer) and to the int2 form, on a few threads
    std::atomic<int64_t> next{0};
    std::atomic<bool> bad{false};
    const int threads = (int) std::clamp<unsigned>(std::thread::hardware_concurrency() / 2, 1u, 16u);
    std::vector<std::thread> pool;
    pool.reserve((size_t) threads);
    for (int t = 0; t < threads; ++t)
        pool.emplace_back([&] {
            std::vector<float> f((size_t) n_in);
            constexpr int64_t kStep = 256;
            for (int64_t r0 = next.fetch_add(kStep); r0 < n_rows && !bad; r0 = next.fetch_add(kStep))
                for (int64_t r = r0; r < std::min(n_rows, r0 + kStep); ++r) {
                    if (!k::cpu::native_row_to_float(type, row(r), f.data(), n_in)) { bad = true; break; }
                    k::int2_pack_rows(f.data(), 1, n_in, host.data() + (size_t) r * rb);
                }
        });
    for (auto& th : pool) th.join();
    if (bad) {
        err = "the draft head's rows could not be dequantized";
        return false;
    }
    k_ = candidates();
    const size_t scratch = k::topk_scratch_bytes(n_rows, k_);
    scratch_ = gpu::alloc_device(scratch);
    if (scratch_ == nullptr || !gpu::alloc_device(&codes_, host.size()) || !gpu::alloc_device(&cand_, (size_t) k_ * 4) ||
        !gpu::alloc_device(&cand_rows_, (size_t) k_ * exact_row_bytes) || !gpu::alloc_device(&cand_y_, (size_t) k_ * 4) ||
        !gpu::copy(codes_, host.data(), host.size())) {
        err = "no VRAM for the draft head's int2 copy";
        return false;
    }
    bytes_ = host.size() + (size_t) k_ * (8 + exact_row_bytes) + scratch;
    n_rows_ = n_rows;
    n_in_ = n_in;
    exact_row_bytes_ = exact_row_bytes;
    return true;
}

void DraftHeadInt2::logits(const float* x, const uint8_t* head_rows, const Exact& exact, float* out, void* stream,
                           const int32_t* pos) const {
    k::int2_gemv(codes_, x, out, n_in_, n_rows_, stream);
    k::topk(out, n_rows_, k_, cand_, scratch_, stream);
    k::gather_rows(head_rows, (int64_t) exact_row_bytes_, cand_, k_, cand_rows_, stream);
    exact(cand_rows_, k_, cand_y_, stream);
    // From kPadFrom tokens of context the coarse products only pick the candidates: left in the softmax, their error
    // raised its sum and lowered every draft probability, and at long contexts (flatter distributions, more of the
    // sum in the rest of the vocabulary) the drafts stopped early: RTX 4070, 64K serve, 0.45 drafts a token against
    // 0.76 with the head as it is, 56.5 -> 71.8 tok/s with the rest at a probability of 0; RX 9060 XT 64K t07
    // 51.5 -> 56.7.  Shorter, the rest left out made the draft probabilities too high: RX 9060 XT 32K greedy 149 -> 136
    // of ~214 drafts accepted (-5%), t07 1K and 32K 5-16% slower; the RTX 4070 the same either way.  Measured at 1K,
    // 32K and 64K only: the bound sits between 32K and 64K.
    k::int2_pad_from(pos, kPadFrom, out, n_rows_, stream);
    k::scatter_values(cand_y_, cand_, k_, out, stream);
}

bool DraftHeadInt2::choose(const float* x, const uint8_t* head_rows, const Exact& exact,
                           const std::function<void(float*, void*)>& full, float* out, void* stream, const char* who) {
    if (const char* v = strata::env_get("DRAFT_INT2"); v != nullptr && v[0] != 0)
        return std::strtol(v, nullptr, 10) != 0;
    auto time_us = [&](const std::function<void()>& f) {
        constexpr int kWarm = 50, kReps = 50;   // the GPU's clock ramps from idle (LOCAL.md: B70 400 -> 2800 MHz)
        for (int i = 0; i < kWarm; ++i) f();
        gpu::stream_sync(stream);
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < kReps; ++i) f();
        gpu::stream_sync(stream);
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / kReps;
    };
    const double a = time_us([&] { full(out, stream); });
    const double b = time_us([&] { logits(x, head_rows, exact, out, stream); });
    const bool on = b < a;
    std::fprintf(stderr, "%s: the drafts' head over %lld tokens: %.0f us a step as it is, %.0f us at 2 bits with %d "
                         "taken again: %s\n", who, (long long) n_rows_, a, b, k_, on ? "2 bits" : "as it is");
    return on;
}

DraftShortlist::~DraftShortlist() {
    if (rows_ != nullptr) gpu::free(rows_);
    if (d_ids_ != nullptr) gpu::free(d_ids_);
    if (h_ids_ != nullptr) gpu::free(h_ids_);
}

int64_t DraftShortlist::env_cap() {
    const char* v = strata::env_get("MTP_SHORTLIST");
    if (v == nullptr || v[0] == 0) return -1;
    char* end = nullptr;
    const long long parsed = std::strtoll(v, &end, 10);
    if (end == v) return -1;
    return parsed <= 0 ? 0 : (int64_t) parsed;
}

float DraftShortlist::fallback_prob_threshold() {
    const char* v = strata::env_get("MTP_SHORTLIST_FALLBACK_P");
    if (v == nullptr || v[0] == 0) return 0.35f;
    char* end = nullptr;
    const float parsed = std::strtof(v, &end);
    if (end == v) return 0.35f;
    return std::clamp(parsed, 0.0f, 1.0f);
}

bool DraftShortlist::init(int64_t n_vocab, const void* head_rows, size_t row_bytes, void* stream, const char* who,
                          std::string& err, int64_t cap) {
    err.clear();
    if (head_rows == nullptr || row_bytes == 0 || n_vocab < kMinCap * 2) return false;
    const int64_t env = env_cap();
    if (env == 0) return false;
    int64_t target = cap > 0 ? cap : (env > 0 ? env : kDefaultCap);
    if (env < 0 && cap <= 0 && n_vocab < kMinVocab) return false;
    target = std::min(target, n_vocab / 2);
    if (target < kMinCap) return false;

    // Respect device VRAM headroom so smaller GPUs shrink or skip the shortlist cleanly.
    size_t free_b = 0, total_b = 0;
    if (gpu::mem_info(&free_b, &total_b) && free_b > 0) {
        constexpr size_t kMinLeave = size_t(256) << 20;
        if (free_b <= kMinLeave) return false;
        const size_t budget = std::min(free_b - kMinLeave, free_b / 6);
        const int64_t max_rows = (int64_t) (budget / (row_bytes + sizeof(int32_t)));
        if (max_rows < kMinCap) return false;
        target = std::min(target, max_rows);
    }
    // Round down to a multiple of 64 for aligned GEMV row tiling.
    target = (target / 64) * 64;
    if (target < kMinCap) return false;

    const int64_t dyn = std::max<int64_t>(256, ((target / 4) / 64) * 64);
    const int64_t base = target - dyn;
    if (base < 1024 || dyn < 256) return false;

    const size_t rows_bytes = (size_t) target * row_bytes;
    const size_t ids_bytes = (size_t) target * sizeof(int32_t);
    if (!gpu::alloc_device(&rows_, rows_bytes) || !gpu::alloc_device(&d_ids_, ids_bytes) ||
        !gpu::alloc_host(&h_ids_, ids_bytes)) {
        if (rows_ != nullptr) { gpu::free(rows_); rows_ = nullptr; }
        if (d_ids_ != nullptr) { gpu::free(d_ids_); d_ids_ = nullptr; }
        if (h_ids_ != nullptr) { gpu::free(h_ids_); h_ids_ = nullptr; }
        err = std::string(who) + ": shortlist allocation failed";
        return false;
    }
    n_vocab_ = n_vocab;
    cap_ = target;
    base_cap_ = base;
    dyn_cap_ = dyn;
    dyn_cursor_ = 0;
    row_bytes_ = row_bytes;
    ids_.resize((size_t) cap_);
    slot_of_.assign((size_t) n_vocab_, -1);
    // Reserve the trailing 256 static slots for high-ID special/control tokens [n_vocab - 256 .. n_vocab)
    // (chat delimiters, thinking tags, EOS) while keeping [0 .. base_cap - 256) for frequent BPE merges.
    const int64_t tail_special = (n_vocab_ > cap_ + 256 && base_cap_ >= 1024) ? 256 : 0;
    const int64_t low_base = base_cap_ - tail_special;
    for (int64_t i = 0; i < low_base; ++i) {
        ids_[(size_t) i] = (int32_t) i;
        h_ids_[i] = (int32_t) i;
        slot_of_[(size_t) i] = (int32_t) i;
    }
    for (int64_t i = 0; i < tail_special; ++i) {
        const int64_t slot = low_base + i;
        const int32_t tok = (int32_t) (n_vocab_ - tail_special + i);
        ids_[(size_t) slot] = tok;
        h_ids_[slot] = tok;
        slot_of_[(size_t) tok] = (int32_t) slot;
    }
    for (int64_t i = 0; i < dyn_cap_; ++i) {
        const int64_t slot = base_cap_ + i;
        const int32_t tok = (int32_t) (low_base + i);
        ids_[(size_t) slot] = tok;
        h_ids_[slot] = tok;
        slot_of_[(size_t) tok] = (int32_t) slot;
    }
    if (!gpu::copy(d_ids_, h_ids_, ids_bytes)) {
        err = std::string(who) + ": shortlist id copy failed";
        return false;
    }
    k::gather_rows(static_cast<const uint8_t*>(head_rows), (int64_t) row_bytes_, d_ids_, cap_, rows_, stream);
    if (!(stream != nullptr ? gpu::stream_sync(stream) : gpu::device_sync())) {
        err = std::string(who) + ": shortlist initial gather failed";
        return false;
    }
    bytes_ = rows_bytes + ids_bytes;
    active_ = true;
    return true;
}

bool DraftShortlist::choose(const std::function<void(float*, void*)>& short_proj,
                            const std::function<void(float*, void*)>& full_proj,
                            float* out, void* stream, const char* who) {
    if (!built()) return false;
    const int64_t env = env_cap();
    if (env == 0) {
        active_ = false;
        return false;
    }
    auto time_us = [&](const std::function<void()>& f) {
        constexpr int kWarm = 25, kReps = 40;
        for (int i = 0; i < kWarm; ++i) f();
        gpu::stream_sync(stream);
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < kReps; ++i) f();
        gpu::stream_sync(stream);
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / kReps;
    };
    const double full_us = time_us([&] { full_proj(out, stream); });
    const double short_us = time_us([&] { short_proj(out, stream); });
    // Only auto-enable when the shortlist saves a meaningful absolute latency per draft step (>= 800 us) in addition
    // to a relative reduction: on already-fast heads (e.g. GigaChat4 332 us on B70), saving 0.3 ms/step cannot offset
    // even a small shortlist miss rate.
    const bool on = env > 0 ? true : (short_us < full_us * 0.75 && (full_us - short_us) >= 800.0);
    active_ = on;
    std::fprintf(stderr, "%s: draft shortlist (%lld/%lld tokens, %lld+%lld, %.1f MiB): %.0f us vs %.0f us full: %s\n",
                 who, (long long) cap_, (long long) n_vocab_, (long long) base_cap_, (long long) dyn_cap_,
                 (double) bytes_ / 1048576.0, short_us, full_us, on ? "on" : "off");
    return on;
}

void DraftShortlist::sync_range(int64_t slot0, int64_t len, const void* head_rows, void* stream) {
    if (len <= 0 || head_rows == nullptr) return;
    if (stream != nullptr) {
        (void) gpu::copy_async(d_ids_ + slot0, h_ids_ + slot0, (size_t) len * sizeof(int32_t), stream);
    } else {
        (void) gpu::copy(d_ids_ + slot0, h_ids_ + slot0, (size_t) len * sizeof(int32_t));
    }
    k::gather_rows(static_cast<const uint8_t*>(head_rows), (int64_t) row_bytes_, d_ids_ + slot0, len,
                   rows_ + (size_t) slot0 * row_bytes_, stream);
}

void DraftShortlist::seed_tokens(const int32_t* tokens, int64_t n, const void* head_rows, void* stream) {
    if (!active() || tokens == nullptr || n <= 0 || head_rows == nullptr) return;
    // Collect up to dyn_cap_ distinct tokens outside the static base range, favoring recency (scan from tail).
    std::vector<int32_t> fresh;
    fresh.reserve((size_t) std::min<int64_t>(n, dyn_cap_));
    std::vector<uint8_t> seen((size_t) n_vocab_, 0);
    for (int64_t i = n - 1; i >= 0 && (int64_t) fresh.size() < dyn_cap_; --i) {
        const int32_t tok = tokens[i];
        if (tok < 0 || tok >= n_vocab_ || slot_of_[(size_t) tok] >= 0 || seen[(size_t) tok] != 0) continue;
        seen[(size_t) tok] = 1;
        fresh.push_back(tok);
    }
    if (fresh.empty()) return;
    std::reverse(fresh.begin(), fresh.end());

    // Place fresh tokens starting at base_cap_, keeping remaining dynamic slots filled with initial base+i tokens
    // or prior entries that do not collide.
    int64_t changed = 0;
    for (int32_t tok : fresh) {
        if (slot_of_[(size_t) tok] >= 0) continue;
        const int64_t slot = base_cap_ + dyn_cursor_;
        const int32_t old = ids_[(size_t) slot];
        if (old >= 0 && old < n_vocab_ && slot_of_[(size_t) old] == slot) slot_of_[(size_t) old] = -1;
        ids_[(size_t) slot] = tok;
        h_ids_[slot] = tok;
        slot_of_[(size_t) tok] = (int32_t) slot;
        dyn_cursor_ = (dyn_cursor_ + 1) % dyn_cap_;
        ++changed;
    }
    if (changed == 0) return;
    const int64_t start = (dyn_cursor_ - changed + dyn_cap_) % dyn_cap_;
    const int64_t first_len = std::min(changed, dyn_cap_ - start);
    sync_range(base_cap_ + start, first_len, head_rows, stream);
    if (first_len < changed) sync_range(base_cap_, changed - first_len, head_rows, stream);
}

void DraftShortlist::observe_tokens(const int32_t* tokens, int64_t n, const void* head_rows, void* stream) {
    if (!active() || tokens == nullptr || n <= 0 || head_rows == nullptr) return;
    int64_t changed = 0;
    for (int64_t i = 0; i < n && changed < dyn_cap_; ++i) {
        const int32_t tok = tokens[i];
        if (tok < 0 || tok >= n_vocab_ || slot_of_[(size_t) tok] >= 0) continue;
        const int64_t slot = base_cap_ + dyn_cursor_;
        const int32_t old = ids_[(size_t) slot];
        if (old >= 0 && old < n_vocab_ && slot_of_[(size_t) old] == slot) slot_of_[(size_t) old] = -1;
        ids_[(size_t) slot] = tok;
        h_ids_[slot] = tok;
        slot_of_[(size_t) tok] = (int32_t) slot;
        dyn_cursor_ = (dyn_cursor_ + 1) % dyn_cap_;
        ++changed;
    }
    if (changed == 0) return;
    const int64_t start = (dyn_cursor_ - changed + dyn_cap_) % dyn_cap_;
    const int64_t first_len = std::min(changed, dyn_cap_ - start);
    sync_range(base_cap_ + start, first_len, head_rows, stream);
    if (first_len < changed) sync_range(base_cap_, changed - first_len, head_rows, stream);
}

}  // namespace strata::core
