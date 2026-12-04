// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/core/draft_head.cpp - see include/strata/core/draft_head.hpp.
#include "strata/core/draft_head.hpp"

#include "strata/core/gpu.hpp"
#include "strata/core/runtime.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/draft_head.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/platform/env.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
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

namespace {

// Signed float -> IEEE 754 binary16 round-to-nearest-even (matches device sycl::half).
uint16_t float_to_fp16_rne(float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof bits);
    const uint16_t sign = (uint16_t) ((bits >> 16) & 0x8000u);
    const int exp = (int) ((bits >> 23) & 0xffu) - 127;
    const uint32_t frac = bits & 0x7fffffu;
    if (exp == 128) return (uint16_t) (sign | 0x7c00u | (frac != 0u ? 0x0200u : 0u));
    if (exp > 15) return (uint16_t) (sign | 0x7bffu);
    if (exp < -25) return sign;
    if (exp < -14) {
        const uint32_t mant = 0x800000u | frac;
        const int shift = -14 - exp + 13;
        const uint32_t half_bit = 1u << (shift - 1);
        const uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t h = mant >> shift;
        if (rem > half_bit || (rem == half_bit && (h & 1u) != 0u)) ++h;
        return (uint16_t) (sign | h);
    }
    uint32_t h = ((uint32_t) (exp + 15) << 10) | (frac >> 13);
    const uint32_t rem = frac & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u) != 0u)) ++h;
    return (uint16_t) (sign | std::min<uint32_t>(h, 0x7bffu));
}

float fp16_to_float(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t frac = h & 0x3ffu;
    uint32_t bits = 0;
    if (exp == 0u) {
        if (frac == 0u) {
            bits = sign;
        } else {
            uint32_t m = frac;
            int e = -14;
            while ((m & 0x400u) == 0u) { m <<= 1; --e; }
            m &= 0x3ffu;
            bits = sign | ((uint32_t) (e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7f800000u | (frac << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (frac << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof out);
    return out;
}

// Nonnegative float -> IEEE 754 binary16 rounded toward +infinity (never underestimates an upper bound).
uint16_t float_to_fp16_ceil(float v) {
    if (!(v > 0.0f)) return std::isnan(v) ? (uint16_t) 0x7c00u : (uint16_t) 0u;
    if (v > 65504.0f || !std::isfinite(v)) return (uint16_t) 0x7c00u;
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof bits);
    const int exp = (int) ((bits >> 23) & 0xffu) - 127;
    const uint32_t frac = bits & 0x7fffffu;
    if (exp < -24) return (uint16_t) 1u;  // smallest positive subnormal >= v
    if (exp < -14) {
        // Subnormal binary16: value = (1 + frac/2^23) * 2^exp; shift = -14 - exp (1..10)
        const int shift = -14 - exp;
        const uint32_t mant = 0x800000u | frac;
        const int rshift = shift + 13;
        uint32_t h = mant >> rshift;
        if ((mant & ((1u << rshift) - 1u)) != 0u) ++h;
        return (uint16_t) h;
    }
    uint32_t h = ((uint32_t) (exp + 15) << 10) | (frac >> 13);
    if ((frac & 0x1fffu) != 0u) ++h;
    return (uint16_t) std::min<uint32_t>(h, 0x7c00u);
}

// Re-orthogonalized Modified Gram-Schmidt on `cols` column vectors of length `dim` (stored column-major [cols][dim]).
void orthonormalize_basis(std::vector<float>& cols_data, int cols, int dim) {
    for (int c = 0; c < cols; ++c) {
        float* vc = cols_data.data() + (size_t) c * (size_t) dim;
        for (int pass = 0; pass < 2; ++pass) {
            for (int p = 0; p < c; ++p) {
                const float* vp = cols_data.data() + (size_t) p * (size_t) dim;
                double dot = 0.0;
                for (int j = 0; j < dim; ++j) dot += (double) vc[j] * (double) vp[j];
                const float fdot = (float) dot;
                for (int j = 0; j < dim; ++j) vc[j] -= fdot * vp[j];
            }
        }
        double norm2 = 0.0;
        for (int j = 0; j < dim; ++j) norm2 += (double) vc[j] * (double) vc[j];
        if (norm2 < 1e-12) {
            // Degenerate/rank-deficient input: seed with an orthogonal unit coordinate vector.
            std::fill(vc, vc + dim, 0.0f);
            vc[c % dim] = 1.0f;
            for (int p = 0; p < c; ++p) {
                const float* vp = cols_data.data() + (size_t) p * (size_t) dim;
                double dot = 0.0;
                for (int j = 0; j < dim; ++j) dot += (double) vc[j] * (double) vp[j];
                const float fdot = (float) dot;
                for (int j = 0; j < dim; ++j) vc[j] -= fdot * vp[j];
            }
            norm2 = 0.0;
            for (int j = 0; j < dim; ++j) norm2 += (double) vc[j] * (double) vc[j];
        }
        const float inv = norm2 > 0.0 ? (float) (1.0 / std::sqrt(norm2)) : 0.0f;
        for (int j = 0; j < dim; ++j) vc[j] *= inv;
    }
}

uint64_t splitmix64_next(uint64_t& state) {
    state += 0x9e3779b97f4a7c15ull;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

}  // namespace

DraftHeadSketch::~DraftHeadSketch() {
    const void* ptrs[] = {codes_i1_, scales_i1_, basis_, codes_, scales_, res_norm_f16_, err_norm_f16_, q_, norms_,
                          stratum_scores_, cand_, cand_rows_, cand_y_, part_bounds_, certified_};
    for (const void* p : ptrs)
        if (p != nullptr) gpu::free(p);
}

int DraftHeadSketch::env_mode() {
    const char* v = strata::env_get("DRAFT_SKETCH");
    if (v == nullptr || v[0] == 0) return -1;
    char* end = nullptr;
    const long parsed = std::strtol(v, &end, 10);
    if (end == v) return -1;
    return parsed != 0 ? 1 : 0;
}

int DraftHeadSketch::derive_per_stratum(int64_t n_rows) {
    if (const char* v = strata::env_get("DRAFT_SKETCH_K"); v != nullptr && v[0] != 0) {
        const int parsed = (int) std::strtol(v, nullptr, 10);
        const int max_per = (int) std::min<int64_t>(k::kSketchPerStratumMax, std::max<int64_t>(1, n_rows / k::kSketchStrata));
        return std::clamp(parsed, 1, std::max(1, max_per));
    }
    if (n_rows >= kMinVocab) {
        if (n_rows <= 262144) return k::kSketchPerStratumDefault;  // 64 * 40 = 2,560 candidates
        const int scaled = (int) ((n_rows / 4096) + 1);
        return std::clamp(scaled, k::kSketchPerStratumDefault, k::kSketchPerStratumMax);
    }
    const int auto_k = (int) (n_rows / ((int64_t) k::kSketchStrata * 4));
    return std::clamp(auto_k, 4, k::kSketchPerStratumDefault);
}

uint64_t DraftHeadSketch::estimate_bytes(int64_t n_rows, int n_in, size_t exact_row_bytes) {
    if (n_rows <= 0 || n_in <= 0) return 0;
    const int64_t stride = (n_rows + k::kSketchStrata - 1) / k::kSketchStrata;
    const uint64_t total_slots = (uint64_t) k::kSketchStrata * (uint64_t) stride;
    const uint64_t n_cand = (uint64_t) k::kSketchStrata * (uint64_t) derive_per_stratum(n_rows);
    const uint64_t common = total_slots * (sizeof(uint16_t) + sizeof(float)) +
                            n_cand * (sizeof(int32_t) + exact_row_bytes + sizeof(float)) + 4096;
    if (n_in % k::kSketchI1Group == 0) {
        const uint64_t row_bytes = (uint64_t) (n_in / 8) + (uint64_t) (n_in / k::kSketchI1Group) * 4;
        return total_slots * row_bytes + common;
    }
    const int rank = std::min(k::kSketchRank, n_in);
    return (uint64_t) rank * (uint64_t) n_in * sizeof(float) +
           total_slots * ((uint64_t) rank + sizeof(float) + sizeof(uint16_t)) + common;
}

bool DraftHeadSketch::build(int type, int64_t n_rows, int n_in, const std::function<const uint8_t*(int64_t)>& row,
                            size_t exact_row_bytes, std::string& err) {
    if (n_rows < k::kSketchStrata || n_in < 16 || exact_row_bytes == 0) {
        err = "the draft sketch head shape is out of range";
        return false;
    }
    if (k::cpu::native_row_bytes(type, n_in) == 0) {
        err = "the draft sketch head's type has no host dequantizer";
        return false;
    }
    const int kp = derive_per_stratum(n_rows);
    const int n_cand = k::kSketchStrata * kp;
    const int64_t stride = (n_rows + k::kSketchStrata - 1) / k::kSketchStrata;
    const size_t total_slots = (size_t) k::kSketchStrata * (size_t) stride;

    // Respect device VRAM headroom before building.
    const uint64_t need_bytes = estimate_bytes(n_rows, n_in, exact_row_bytes);
    size_t free_b = 0, total_b = 0;
    if (gpu::mem_info(&free_b, &total_b) && free_b > 0) {
        constexpr size_t kMinLeave = size_t(128) << 20;
        if (free_b <= kMinLeave || need_bytes > free_b - kMinLeave) {
            err = "no VRAM headroom for the draft sketch head";
            return false;
        }
    }

    const int threads = (int) std::clamp<unsigned>(std::thread::hardware_concurrency() / 2, 1u, 16u);
    const size_t scores_bytes = total_slots * sizeof(float);
    const size_t cand_bytes = (size_t) n_cand * sizeof(int32_t);
    const size_t cand_rows_bytes = (size_t) n_cand * exact_row_bytes;
    const size_t cand_y_bytes = (size_t) n_cand * sizeof(float);
    const size_t norms_f16_bytes = total_slots * sizeof(uint16_t);

    if (n_in % k::kSketchI1Group == 0) {
        // Primary path: full-dimension 1-bit sign+scale sketch in `id mod 64` stratum-major layout.
        // Preserves cosine similarity ~0.80 across all n_in dimensions while halving Stage-1 bandwidth vs 2-bit.
        const int n_hw = n_in / 16;
        const int n_groups = n_in / k::kSketchI1Group;
        std::vector<uint16_t> h_codes(total_slots * (size_t) n_hw, 0);
        std::vector<uint16_t> h_scales(total_slots * (size_t) (n_groups * 2), 0);
        std::vector<uint16_t> h_res(total_slots, 0);
        {
            std::atomic<int64_t> next{0};
            std::atomic<bool> bad{false};
            std::vector<std::thread> pool;
            pool.reserve((size_t) threads);
            for (int t = 0; t < threads; ++t)
                pool.emplace_back([&] {
                    std::vector<float> f((size_t) n_in);
                    constexpr int64_t kStep = 256;
                    for (int64_t r0 = next.fetch_add(kStep); r0 < n_rows && !bad; r0 = next.fetch_add(kStep)) {
                        const int64_t r1 = std::min(n_rows, r0 + kStep);
                        for (int64_t r = r0; r < r1; ++r) {
                            if (!k::cpu::native_row_to_float(type, row(r), f.data(), n_in)) { bad = true; break; }
                            const int64_t p = r & (k::kSketchStrata - 1);
                            const int64_t idx = r / k::kSketchStrata;
                            const size_t slot = (size_t) (p * stride + idx);
                            uint16_t* dst_c = h_codes.data() + slot * (size_t) n_hw;
                            uint16_t* dst_s = h_scales.data() + slot * (size_t) (n_groups * 2);
                            double err2 = 0.0;
                            for (int g = 0; g < n_groups; ++g) {
                                const float* fg = f.data() + (size_t) g * k::kSketchI1Group;
                                float sum = 0.0f;
                                for (int i = 0; i < k::kSketchI1Group; ++i) sum += fg[i];
                                const float mean = sum * (1.0f / (float) k::kSketchI1Group);
                                float abs_sum = 0.0f;
                                for (int i = 0; i < k::kSketchI1Group; ++i) abs_sum += std::fabs(fg[i] - mean);
                                const float scale = abs_sum * (1.0f / (float) k::kSketchI1Group);
                                const uint16_t hm = float_to_fp16_rne(mean);
                                const uint16_t hs = float_to_fp16_rne(scale);
                                dst_s[(size_t) g * 2 + 0] = hm;
                                dst_s[(size_t) g * 2 + 1] = hs;
                                const float fm = fp16_to_float(hm);
                                const float fs = fp16_to_float(hs);
                                for (int hw = 0; hw < 8; ++hw) {
                                    uint16_t bits = 0;
                                    const float* xw = fg + (size_t) hw * 16;
                                    for (int b = 0; b < 16; ++b) {
                                        const bool pos_bit = xw[b] >= mean;
                                        if (pos_bit) bits |= (uint16_t) (1u << b);
                                        const double diff = (double) xw[b] - (double) (fm + (pos_bit ? fs : -fs));
                                        err2 += diff * diff;
                                    }
                                    dst_c[(size_t) g * 8 + (size_t) hw] = bits;
                                }
                            }
                            h_res[slot] = float_to_fp16_ceil((float) std::sqrt(std::max(0.0, err2)));
                        }
                    }
                });
            for (auto& th : pool) th.join();
            if (bad) {
                err = "the draft sketch head's rows could not be dequantized";
                return false;
            }
        }
        const size_t codes_bytes = h_codes.size() * sizeof(uint16_t);
        const size_t scales_bytes = h_scales.size() * sizeof(uint16_t);
        const bool alloc_ok =
            gpu::alloc_device(&codes_i1_, codes_bytes) && gpu::alloc_device(&scales_i1_, scales_bytes) &&
            gpu::alloc_device(&res_norm_f16_, norms_f16_bytes) && gpu::alloc_device(&norms_, 2 * sizeof(float)) &&
            gpu::alloc_device(&stratum_scores_, scores_bytes) && gpu::alloc_device(&cand_, cand_bytes) &&
            gpu::alloc_device(&cand_rows_, cand_rows_bytes) && gpu::alloc_device(&cand_y_, cand_y_bytes) &&
            gpu::alloc_device(&part_bounds_, (size_t) k::kSketchStrata * sizeof(float)) &&
            gpu::alloc_device(&certified_, sizeof(int32_t)) &&
            gpu::copy(codes_i1_, h_codes.data(), codes_bytes) &&
            gpu::copy(scales_i1_, h_scales.data(), scales_bytes) &&
            gpu::copy(res_norm_f16_, h_res.data(), norms_f16_bytes);
        if (!alloc_ok) {
            err = "no VRAM for the draft sketch head";
            return false;
        }
        bytes_ = codes_bytes + scales_bytes + norms_f16_bytes + 2 * sizeof(float) + scores_bytes + cand_bytes +
                 cand_rows_bytes + cand_y_bytes + (size_t) k::kSketchStrata * sizeof(float) + sizeof(int32_t);
        n_rows_ = n_rows;
        stride_ = stride;
        n_in_ = n_in;
        rank_ = 0;
        k_per_stratum_ = kp;
        n_cand_ = n_cand;
        exact_row_bytes_ = exact_row_bytes;
        use_i1_ = true;
        return true;
    }

    const int rank = std::min(k::kSketchRank, n_in);

    // Fallback when n_in % 128 != 0: randomized range finder -> orthonormal rank-64 INT8 stratified sketch.
    const int64_t n_sample = std::min<int64_t>(n_rows, 4096);
    const int over = std::min(n_in, rank + 8);
    std::vector<float> sample_rows((size_t) n_sample * (size_t) n_in);
    {
        std::atomic<int64_t> next{0};
        std::atomic<bool> bad{false};
        std::vector<std::thread> pool;
        pool.reserve((size_t) threads);
        for (int t = 0; t < threads; ++t)
            pool.emplace_back([&] {
                constexpr int64_t kChunk = 64;
                for (int64_t s0 = next.fetch_add(kChunk); s0 < n_sample && !bad; s0 = next.fetch_add(kChunk)) {
                    const int64_t s1 = std::min(n_sample, s0 + kChunk);
                    for (int64_t s = s0; s < s1; ++s) {
                        const int64_t r = (s * n_rows) / n_sample;
                        if (!k::cpu::native_row_to_float(type, row(r), sample_rows.data() + (size_t) s * (size_t) n_in, n_in)) {
                            bad = true;
                            break;
                        }
                    }
                }
            });
        for (auto& th : pool) th.join();
        if (bad) {
            err = "the draft sketch head could not dequantize sample rows";
            return false;
        }
    }

    std::vector<float> q_basis((size_t) over * (size_t) n_in);
    {
        uint64_t rng = 0x5845535452415441ull ^ (uint64_t) n_rows ^ ((uint64_t) n_in << 24);
        const float inv_s = 1.0f / std::sqrt((float) n_in);
        for (size_t i = 0; i < q_basis.size(); ++i)
            q_basis[i] = (splitmix64_next(rng) & 1u) != 0u ? inv_s : -inv_s;
    }
    orthonormalize_basis(q_basis, over, n_in);

    std::vector<float> y_mat((size_t) n_sample * (size_t) over);
    for (int iter = 0; iter < 2; ++iter) {
        // Y[s, l] = dot(sample_rows[s], q_basis[l])
        {
            std::atomic<int64_t> next{0};
            std::vector<std::thread> pool;
            pool.reserve((size_t) threads);
            for (int t = 0; t < threads; ++t)
                pool.emplace_back([&] {
                    constexpr int64_t kChunk = 32;
                    for (int64_t s0 = next.fetch_add(kChunk); s0 < n_sample; s0 = next.fetch_add(kChunk)) {
                        const int64_t s1 = std::min(n_sample, s0 + kChunk);
                        for (int64_t s = s0; s < s1; ++s) {
                            const float* w = sample_rows.data() + (size_t) s * (size_t) n_in;
                            float* ys = y_mat.data() + (size_t) s * (size_t) over;
                            for (int l = 0; l < over; ++l) {
                                const float* ql = q_basis.data() + (size_t) l * (size_t) n_in;
                                float acc = 0.0f;
                                for (int j = 0; j < n_in; ++j) acc += w[j] * ql[j];
                                ys[l] = acc;
                            }
                        }
                    }
                });
            for (auto& th : pool) th.join();
        }
        // Z[l, j] = sum_s Y[s, l] * sample_rows[s, j]
        std::fill(q_basis.begin(), q_basis.end(), 0.0f);
        {
            std::atomic<int> next_l{0};
            std::vector<std::thread> pool;
            pool.reserve((size_t) threads);
            for (int t = 0; t < threads; ++t)
                pool.emplace_back([&] {
                    for (int l = next_l.fetch_add(1); l < over; l = next_l.fetch_add(1)) {
                        float* zl = q_basis.data() + (size_t) l * (size_t) n_in;
                        for (int64_t s = 0; s < n_sample; ++s) {
                            const float coeff = y_mat[(size_t) s * (size_t) over + (size_t) l];
                            const float* w = sample_rows.data() + (size_t) s * (size_t) n_in;
                            for (int j = 0; j < n_in; ++j) zl[j] += coeff * w[j];
                        }
                    }
                });
            for (auto& th : pool) th.join();
        }
        orthonormalize_basis(q_basis, over, n_in);
    }
    sample_rows.clear();
    sample_rows.shrink_to_fit();
    y_mat.clear();
    y_mat.shrink_to_fit();

    std::vector<float> h_basis(q_basis.begin(), q_basis.begin() + (std::ptrdiff_t) ((size_t) rank * (size_t) n_in));

    // Stage B: Project all vocabulary rows into stratum-major INT8 sketch + FP16 Cauchy-Schwarz residual norms.
    std::vector<int8_t> h_codes(total_slots * (size_t) rank, 0);
    std::vector<float> h_scales(total_slots, 0.0f);
    std::vector<uint16_t> h_res(total_slots, 0);
    std::vector<uint16_t> h_err(total_slots, 0);
    {
        std::atomic<int64_t> next{0};
        std::atomic<bool> bad{false};
        std::vector<std::thread> pool;
        pool.reserve((size_t) threads);
        for (int t = 0; t < threads; ++t)
            pool.emplace_back([&] {
                std::vector<float> f((size_t) n_in);
                std::vector<float> proj((size_t) rank);
                constexpr int64_t kStep = 256;
                for (int64_t r0 = next.fetch_add(kStep); r0 < n_rows && !bad; r0 = next.fetch_add(kStep)) {
                    const int64_t r1 = std::min(n_rows, r0 + kStep);
                    for (int64_t r = r0; r < r1; ++r) {
                        if (!k::cpu::native_row_to_float(type, row(r), f.data(), n_in)) { bad = true; break; }
                        double f_norm2 = 0.0;
                        for (int j = 0; j < n_in; ++j) f_norm2 += (double) f[(size_t) j] * (double) f[(size_t) j];
                        int kk = 0;
                        for (; kk + 3 < rank; kk += 4) {
                            const size_t ku = (size_t) kk;
                            const float* b0 = h_basis.data() + (ku + 0) * (size_t) n_in;
                            const float* b1 = h_basis.data() + (ku + 1) * (size_t) n_in;
                            const float* b2 = h_basis.data() + (ku + 2) * (size_t) n_in;
                            const float* b3 = h_basis.data() + (ku + 3) * (size_t) n_in;
                            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                            for (int j = 0; j < n_in; ++j) {
                                const float fj = f[(size_t) j];
                                a0 += b0[j] * fj;
                                a1 += b1[j] * fj;
                                a2 += b2[j] * fj;
                                a3 += b3[j] * fj;
                            }
                            proj[ku + 0] = a0;
                            proj[ku + 1] = a1;
                            proj[ku + 2] = a2;
                            proj[ku + 3] = a3;
                        }
                        for (; kk < rank; ++kk) {
                            const float* bk = h_basis.data() + (size_t) kk * (size_t) n_in;
                            float ak = 0.0f;
                            for (int j = 0; j < n_in; ++j) ak += bk[j] * f[(size_t) j];
                            proj[(size_t) kk] = ak;
                        }
                        float max_abs = 0.0f;
                        double a_norm2 = 0.0;
                        for (int k_i = 0; k_i < rank; ++k_i) {
                            const float v = proj[(size_t) k_i];
                            max_abs = std::max(max_abs, std::fabs(v));
                            a_norm2 += (double) v * (double) v;
                        }
                        const int64_t p = r & (k::kSketchStrata - 1);
                        const int64_t idx = r / k::kSketchStrata;
                        const size_t slot = (size_t) (p * stride + idx);
                        const float sc = max_abs > 0.0f ? (max_abs / 127.0f) : 0.0f;
                        const float inv_sc = sc > 0.0f ? (127.0f / max_abs) : 0.0f;
                        h_scales[slot] = sc;
                        int8_t* dst = h_codes.data() + slot * (size_t) rank;
                        double err2 = 0.0;
                        for (int k_i = 0; k_i < rank; ++k_i) {
                            const int qv = sc > 0.0f ? std::clamp((int) std::lround(proj[(size_t) k_i] * inv_sc), -127, 127) : 0;
                            dst[k_i] = (int8_t) qv;
                            const double diff = (double) proj[(size_t) k_i] - (double) qv * (double) sc;
                            err2 += diff * diff;
                        }
                        const float res_n = (float) std::sqrt(std::max(0.0, f_norm2 - a_norm2));
                        const float err_n = (float) std::sqrt(std::max(0.0, err2));
                        h_res[slot] = float_to_fp16_ceil(res_n);
                        h_err[slot] = float_to_fp16_ceil(err_n);
                    }
                }
            });
        for (auto& th : pool) th.join();
        if (bad) {
            err = "the draft sketch head's rows could not be dequantized";
            return false;
        }
    }

    // Stage C: Device allocations and uploads (low-rank fallback).
    const size_t basis_bytes = h_basis.size() * sizeof(float);
    const size_t codes_bytes = h_codes.size() * sizeof(int8_t);
    const size_t scales_bytes = h_scales.size() * sizeof(float);
    const bool alloc_ok =
        gpu::alloc_device(&basis_, basis_bytes) && gpu::alloc_device(&codes_, codes_bytes) &&
        gpu::alloc_device(&scales_, scales_bytes) && gpu::alloc_device(&res_norm_f16_, norms_f16_bytes) &&
        gpu::alloc_device(&err_norm_f16_, norms_f16_bytes) && gpu::alloc_device(&q_, (size_t) rank * sizeof(float)) &&
        gpu::alloc_device(&norms_, 2 * sizeof(float)) && gpu::alloc_device(&stratum_scores_, scores_bytes) &&
        gpu::alloc_device(&cand_, cand_bytes) && gpu::alloc_device(&cand_rows_, cand_rows_bytes) &&
        gpu::alloc_device(&cand_y_, cand_y_bytes) &&
        gpu::alloc_device(&part_bounds_, (size_t) k::kSketchStrata * sizeof(float)) &&
        gpu::alloc_device(&certified_, sizeof(int32_t)) &&
        gpu::copy(basis_, h_basis.data(), basis_bytes) && gpu::copy(codes_, h_codes.data(), codes_bytes) &&
        gpu::copy(scales_, h_scales.data(), scales_bytes) && gpu::copy(res_norm_f16_, h_res.data(), norms_f16_bytes) &&
        gpu::copy(err_norm_f16_, h_err.data(), norms_f16_bytes);
    if (!alloc_ok) {
        err = "no VRAM for the draft sketch head";
        return false;
    }
    bytes_ = basis_bytes + codes_bytes + scales_bytes + 2 * norms_f16_bytes + (size_t) rank * sizeof(float) +
             2 * sizeof(float) + scores_bytes + cand_bytes + cand_rows_bytes + cand_y_bytes +
             (size_t) k::kSketchStrata * sizeof(float) + sizeof(int32_t);
    n_rows_ = n_rows;
    stride_ = stride;
    n_in_ = n_in;
    rank_ = rank;
    k_per_stratum_ = kp;
    n_cand_ = n_cand;
    exact_row_bytes_ = exact_row_bytes;
    use_i1_ = false;
    return true;
}

void DraftHeadSketch::greedy_pick(const float* x, const uint8_t* head_rows, const Exact& exact,
                                  const int32_t* vocab_map, int32_t* out_id, float* out_prob, void* stream,
                                  bool compute_bounds) const {
    if (use_i1_) {
        if (compute_bounds) k::sketch_input_norm(x, norms_, n_in_, stream);
        k::sketch_gemv_i1(codes_i1_, scales_i1_, x, stratum_scores_, n_in_, n_rows_, stride_, stream);
    } else {
        k::sketch_project(basis_, x, q_, compute_bounds ? norms_ : nullptr, rank_, n_in_, stream);
        k::sketch_gemv_i8(codes_, scales_, q_, stratum_scores_, rank_, n_rows_, stride_, stream);
    }
    k::sketch_stratified_topk(stratum_scores_, compute_bounds ? res_norm_f16_ : nullptr,
                              compute_bounds ? err_norm_f16_ : nullptr, compute_bounds ? norms_ : nullptr, n_rows_,
                              stride_, k_per_stratum_, cand_, compute_bounds ? part_bounds_ : nullptr, stream);
    k::gather_rows(head_rows, (int64_t) exact_row_bytes_, cand_, n_cand_, cand_rows_, stream);
    exact(cand_rows_, n_cand_, cand_y_, stream);
    k::sketch_exact_argmax_prob(cand_y_, cand_, vocab_map, n_cand_, compute_bounds ? part_bounds_ : nullptr,
                                k::kSketchStrata, out_id, out_prob, compute_bounds ? certified_ : nullptr, stream);
}

void DraftHeadSketch::logits(const float* x, const uint8_t* head_rows, const Exact& exact, float* out, void* stream,
                             const int32_t* pos) const {
    if (use_i1_) {
        k::sketch_gemv_i1(codes_i1_, scales_i1_, x, stratum_scores_, n_in_, n_rows_, stride_, stream);
    } else {
        k::sketch_project(basis_, x, q_, nullptr, rank_, n_in_, stream);
        k::sketch_gemv_i8(codes_, scales_, q_, stratum_scores_, rank_, n_rows_, stride_, stream);
    }
    k::sketch_stratified_topk(stratum_scores_, nullptr, nullptr, nullptr, n_rows_, stride_, k_per_stratum_, cand_,
                              nullptr, stream);
    k::gather_rows(head_rows, (int64_t) exact_row_bytes_, cand_, n_cand_, cand_rows_, stream);
    exact(cand_rows_, n_cand_, cand_y_, stream);
    k::sketch_scatter_stratum_scores(stratum_scores_, n_rows_, stride_, out, stream);
    k::int2_pad_from(pos, DraftHeadInt2::kPadFrom, out, n_rows_, stream);
    k::scatter_values(cand_y_, cand_, n_cand_, out, stream);
}

bool DraftHeadSketch::exact_greedy_verified(const float* x, const uint8_t* head_rows, const Exact& exact,
                                            const std::function<void(int32_t*, float*, void*)>& full_greedy,
                                            const int32_t* vocab_map, int32_t* out_id, float* out_prob, void* stream,
                                            bool* used_fallback) const {
    if (CertifiedGreedyHead::enabled() && cert_head_ != nullptr && cert_head_->built()) {
        return cert_head_->exact_greedy_verified(x, head_rows, exact, full_greedy, vocab_map, out_id, out_prob, stream,
                                                 used_fallback);
    }
    if (!built()) {
        if (used_fallback != nullptr) *used_fallback = true;
        full_greedy(out_id, out_prob, stream);
        return stream != nullptr ? gpu::stream_sync(stream) : gpu::device_sync();
    }
    greedy_pick(x, head_rows, exact, vocab_map, out_id, out_prob, stream, /*compute_bounds=*/true);
    int32_t cert = 0;
    if (!gpu::copy_async(&cert, certified_, sizeof cert, stream) ||
        !(stream != nullptr ? gpu::stream_sync(stream) : gpu::device_sync())) {
        return false;
    }
    if (cert != 0) {
        if (used_fallback != nullptr) *used_fallback = false;
        return true;
    }
    if (used_fallback != nullptr) *used_fallback = true;
    full_greedy(out_id, out_prob, stream);
    return stream != nullptr ? gpu::stream_sync(stream) : gpu::device_sync();
}

bool DraftHeadSketch::choose(const float* x, const uint8_t* head_rows, const Exact& exact,
                             const std::function<void(int32_t*, float*, void*)>& full_greedy, const int32_t* vocab_map,
                             int32_t* out_id, float* out_prob, void* stream, const char* who) {
    if (!built()) return false;
    const int mode = env_mode();
    if (mode == 0) return false;
    const char* kind = use_i1_ ? "1-bit full-dim" : "rank-64";
    if (mode == 1) {
        std::fprintf(stderr, "%s: draft sketch head over %lld tokens (%s, %d stratified candidates, %.1f MiB): forced on\n",
                     who, (long long) n_rows_, kind, n_cand_, (double) bytes_ / 1048576.0);
        return true;
    }
    auto time_us = [&](const std::function<void()>& f) {
        constexpr int kWarm = 50, kReps = 50;  // ramp GPU clock from idle (LOCAL.md: B70 400 -> 2800 MHz)
        for (int i = 0; i < kWarm; ++i) f();
        gpu::stream_sync(stream);
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < kReps; ++i) f();
        gpu::stream_sync(stream);
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / kReps;
    };
    const double full_us = time_us([&] { full_greedy(out_id, out_prob, stream); });
    const double sketch_us = time_us([&] { greedy_pick(x, head_rows, exact, vocab_map, out_id, out_prob, stream, false); });
    const bool on = sketch_us < full_us * 0.90;
    std::fprintf(stderr,
                 "%s: draft sketch head over %lld tokens (%s, %d stratified candidates, %.1f MiB): %.0f us vs %.0f us full: %s\n",
                 who, (long long) n_rows_, kind, n_cand_, (double) bytes_ / 1048576.0, sketch_us, full_us,
                 on ? "sketch" : "as it is");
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

namespace {

size_t head_row_bytes_for_type(int type, int n_in) {
    if (n_in <= 0) return 0;
    if (type == k::kNativeQ8Rows) return (n_in % 64) == 0 ? static_cast<size_t>(n_in / 32) * 34 : 0;
    if (type == k::kNativeQ6KRows) return (n_in % 512) == 0 ? static_cast<size_t>(n_in / 256) * 210 : 0;
    return k::cpu::native_row_bytes(type, n_in);
}

// Host dequantizer covering both standard GGUF types (via native_row_to_float) and XeStrata's split-row head layouts
// (kNativeQ8Rows and kNativeQ6KRows from native_mmvq.hpp / dequant_bf16.cpp).
bool head_row_to_float(int type, const uint8_t* src, float* dst, int n_in) {
    if (src == nullptr || dst == nullptr || n_in <= 0) return false;
    if (type == k::kNativeQ8Rows) {
        if ((n_in % 64) != 0) return false;
        const int nb = n_in / 32;
        const auto* qs = reinterpret_cast<const int8_t*>(src);
        const uint8_t* dp = src + static_cast<size_t>(n_in);
        for (int b = 0; b < nb; ++b) {
            const uint16_t dh =
                static_cast<uint16_t>(static_cast<uint32_t>(dp[static_cast<size_t>(b) * 2]) |
                                      (static_cast<uint32_t>(dp[static_cast<size_t>(b) * 2 + 1]) << 8));
            const float d = fp16_to_float(dh);
            const int8_t* qb = qs + static_cast<size_t>(b) * 32;
            float* ob = dst + static_cast<size_t>(b) * 32;
            for (int j = 0; j < 32; ++j) ob[j] = d * static_cast<float>(qb[j]);
        }
        return true;
    }
    if (type == k::kNativeQ6KRows) {
        if ((n_in % 512) != 0) return false;
        const size_t bpr = static_cast<size_t>(n_in) / 256;
        for (size_t blk = 0; blk < bpr; ++blk) {
            const uint8_t* dp = src + bpr * 208 + blk * 2;
            const uint16_t dh = static_cast<uint16_t>(static_cast<uint32_t>(dp[0]) | (static_cast<uint32_t>(dp[1]) << 8));
            const float d = fp16_to_float(dh);
            for (int n = 0; n < 2; ++n) {
                const uint8_t* ql = src + blk * 128 + static_cast<size_t>(n) * 64;
                const uint8_t* qh = src + bpr * 128 + blk * 64 + static_cast<size_t>(n) * 32;
                const auto* sc = reinterpret_cast<const int8_t*>(src + bpr * 192 + blk * 16) + static_cast<size_t>(n) * 8;
                for (int qu = 0; qu < 4; ++qu) {
                    float* ob = dst + blk * 256 + static_cast<size_t>(n * 128 + qu * 32);
                    for (int l = 0; l < 32; ++l) {
                        const int is = l / 16;
                        int q = 0;
                        if (qu == 0) q = (ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4);
                        else if (qu == 1) q = (ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4);
                        else if (qu == 2) q = (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4);
                        else q = (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4);
                        ob[l] = d * static_cast<float>(sc[is + 2 * qu]) * static_cast<float>(q - 32);
                    }
                }
            }
        }
        return true;
    }
    return k::cpu::native_row_to_float(type, src, dst, n_in);
}

// Conservative upper bound on ||H w_v - w_hat_v||_2 for each row in [col0, col0 + cnt) packed by int4_pack_rows.
void compute_int4_row_errors(const float* rows, int64_t col0, int64_t cnt, int n_in, int64_t stride_n,
                             const int8_t* signs, const uint32_t* q_pack, const uint16_t* u_pack, const float* d_row,
                             float* row_err_out) {
    std::vector<float> w_rot(static_cast<size_t>(n_in));
    const int n_kb = n_in / 64;
    for (int64_t i = 0; i < cnt; ++i) {
        const int64_t col = col0 + i;
        std::memcpy(w_rot.data(), rows + static_cast<size_t>(i) * static_cast<size_t>(n_in),
                    static_cast<size_t>(n_in) * sizeof(float));
        k::int4_hadamard_row(w_rot.data(), n_in, signs);
        const double d = static_cast<double>(d_row[col]);
        double err2 = 0.0;
        for (int kb = 0; kb < n_kb; ++kb) {
            const uint32_t u4 =
                static_cast<uint32_t>(u_pack[static_cast<size_t>(kb) * static_cast<size_t>(stride_n) +
                                             static_cast<size_t>(col)]);
            for (int g4 = 0; g4 < 4; ++g4) {
                const int g = kb * 4 + g4;
                const double ug = static_cast<double>(((u4 >> (4 * g4)) & 0xFu) + 1u);
                const double sc = d * ug;
                const uint32_t wa = q_pack[static_cast<size_t>(g * 2 + 0) * static_cast<size_t>(stride_n) +
                                           static_cast<size_t>(col)];
                const uint32_t wb = q_pack[static_cast<size_t>(g * 2 + 1) * static_cast<size_t>(stride_n) +
                                           static_cast<size_t>(col)];
                const int q[16] = {
                    static_cast<int>(wa & 0xFu) - 8,         static_cast<int>((wa >> 8) & 0xFu) - 8,
                    static_cast<int>((wa >> 16) & 0xFu) - 8, static_cast<int>((wa >> 24) & 0xFu) - 8,
                    static_cast<int>((wa >> 4) & 0xFu) - 8,  static_cast<int>((wa >> 12) & 0xFu) - 8,
                    static_cast<int>((wa >> 20) & 0xFu) - 8, static_cast<int>((wa >> 28) & 0xFu) - 8,
                    static_cast<int>(wb & 0xFu) - 8,         static_cast<int>((wb >> 8) & 0xFu) - 8,
                    static_cast<int>((wb >> 16) & 0xFu) - 8, static_cast<int>((wb >> 24) & 0xFu) - 8,
                    static_cast<int>((wb >> 4) & 0xFu) - 8,  static_cast<int>((wb >> 12) & 0xFu) - 8,
                    static_cast<int>((wb >> 20) & 0xFu) - 8, static_cast<int>((wb >> 28) & 0xFu) - 8,
                };
                const float* wg = w_rot.data() + static_cast<size_t>(g) * 16;
                for (int j = 0; j < 16; ++j) {
                    const double diff = static_cast<double>(wg[j]) - sc * static_cast<double>(q[j]);
                    err2 += diff * diff;
                }
            }
        }
        float err = static_cast<float>(std::sqrt(std::max(0.0, err2)));
        if (std::isfinite(err) && err > 0.0f) {
            // Round up by 1 ULP to guarantee a strict upper bound in FP32.
            err = std::nextafter(err, std::numeric_limits<float>::infinity());
        }
        row_err_out[col] = err;
    }
}

bool ab_cert_head_enabled() noexcept {
    if (const char* all = strata::env_get("AB_ALL"); all != nullptr && all[0] != '\0') {
        if (std::strtol(all, nullptr, 10) == 0) return false;
    }
    if (const char* v = strata::env_get("AB_CERT_HEAD"); v != nullptr && v[0] != '\0') {
        return std::strtol(v, nullptr, 10) != 0;
    }
    return true;
}

int cert_choose_wg(const sycl::device& dev) {
    const size_t limit = std::min(dev.get_info<sycl::info::device::max_work_group_size>(),
                                  dev.get_info<sycl::info::device::max_work_item_sizes<1>>()[0]);
    int wg = 1;
    while (static_cast<size_t>(wg) * 2 <= limit && wg < 256) wg *= 2;
    return wg;
}

}  // namespace

DraftHeadInt4::~DraftHeadInt4() { release_device(); }

void DraftHeadInt4::release_device() {
    for (const void* p : {static_cast<const void*>(q_pack_), static_cast<const void*>(u_pack_),
                          static_cast<const void*>(d_row_), static_cast<const void*>(signs_),
                          static_cast<const void*>(row_err_)}) {
        if (p != nullptr) gpu::free(p);
    }
    q_pack_ = nullptr;
    u_pack_ = nullptr;
    d_row_ = nullptr;
    signs_ = nullptr;
    row_err_ = nullptr;
    bytes_ = 0;
    n_rows_ = 0;
    stride_n_ = 0;
    n_in_ = 0;
    had_block_ = 0;
}

int DraftHeadInt4::env_mode() {
    const char* v = strata::env_get("DRAFT_INT4");
    if (v == nullptr || v[0] == '\0') return -1;
    std::string s(v);
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (s == "auto") return -1;
    if (s == "0" || s == "off" || s == "false" || s == "no") return 0;
    if (s == "1" || s == "on" || s == "true" || s == "yes") return 1;
    return -1;
}

bool DraftHeadInt4::type_supported(int type, int n_in) {
    return k::int4_had_block(n_in) > 0 && head_row_bytes_for_type(type, n_in) > 0;
}

bool DraftHeadInt4::auto_beneficial(int type, int n_in) {
    if (!type_supported(type, n_in)) return false;
    const size_t orig_rb = head_row_bytes_for_type(type, n_in);
    const size_t int4_rb =
        static_cast<size_t>(n_in / 2) + static_cast<size_t>(n_in / 32) + sizeof(float);
    // Only auto-select when the source head row is at least 1.2x larger than INT4-G16 (~4.26 bpw):
    // covers F32/F16/BF16/Q8_0/Q6_K/Q5_1/Q5_K/Q5_0 while leaving already-compact <=4.5 bpw heads untouched.
    return orig_rb * 10 >= int4_rb * 12;
}

uint64_t DraftHeadInt4::estimate_bytes(int64_t n_rows, int n_in) {
    if (n_rows <= 0 || k::int4_had_block(n_in) == 0) return 0;
    const uint64_t stride = static_cast<uint64_t>(k::int4_col_stride(n_rows));
    const uint64_t q_b = static_cast<uint64_t>(n_in / 8) * stride * sizeof(uint32_t);
    const uint64_t u_b = static_cast<uint64_t>(n_in / 64) * stride * sizeof(uint16_t);
    const uint64_t d_b = static_cast<uint64_t>(n_rows) * sizeof(float);
    const uint64_t s_b = static_cast<uint64_t>(n_in) * sizeof(int8_t);
    return q_b + u_b + d_b + s_b;
}

bool DraftHeadInt4::build(int type, int64_t n_rows, int n_in, const std::function<const uint8_t*(int64_t)>& row,
                          std::string& err) {
    return build_impl(type, n_rows, n_in, row, /*compute_row_err=*/false, err);
}

bool DraftHeadInt4::build_with_error(int type, int64_t n_rows, int n_in,
                                     const std::function<const uint8_t*(int64_t)>& row, std::string& err) {
    return build_impl(type, n_rows, n_in, row, /*compute_row_err=*/true, err);
}

bool DraftHeadInt4::build_impl(int type, int64_t n_rows, int n_in, const std::function<const uint8_t*(int64_t)>& row,
                               bool compute_row_err, std::string& err) {
    release_device();
    const int had_blk = k::int4_had_block(n_in);
    if (n_rows <= 0 || had_blk == 0) {
        err = "the INT4-G16 draft head requires n_rows > 0 and n_in divisible by 128 or 64";
        return false;
    }
    if (!type_supported(type, n_in)) {
        err = "the INT4-G16 draft head's source type has no host dequantizer";
        return false;
    }
    const uint64_t need_bytes =
        estimate_bytes(n_rows, n_in) + (compute_row_err ? static_cast<uint64_t>(n_rows) * sizeof(float) : 0u);
    if (env_mode() != 1) {
        size_t free_b = 0, total_b = 0;
        if (gpu::mem_info(&free_b, &total_b) && free_b > 0) {
            constexpr size_t kMinLeave = size_t(128) << 20;
            if (free_b <= kMinLeave || need_bytes > free_b - kMinLeave) {
                err = "no VRAM headroom for the INT4-G16 draft head";
                return false;
            }
        }
    }

    const int64_t stride_n = k::int4_col_stride(n_rows);
    std::vector<int8_t> h_signs(static_cast<size_t>(n_in));
    k::int4_make_signs(n_in, h_signs.data());
    std::vector<uint32_t> h_q(static_cast<size_t>(n_in / 8) * static_cast<size_t>(stride_n), 0u);
    std::vector<uint16_t> h_u(static_cast<size_t>(n_in / 64) * static_cast<size_t>(stride_n), 0u);
    std::vector<float> h_d(static_cast<size_t>(n_rows), 0.0f);
    std::vector<float> h_err(compute_row_err ? static_cast<size_t>(n_rows) : 0u, 0.0f);

    std::atomic<int64_t> next{0};
    std::atomic<bool> bad{false};
    const int threads = static_cast<int>(std::clamp<unsigned>(std::thread::hardware_concurrency() / 2, 1u, 16u));
    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(threads));
    for (int t = 0; t < threads; ++t) {
        pool.emplace_back([&] {
            constexpr int64_t kStep = 64;  // multiple of 64 columns -> cache-line disjoint slices in h_q / h_u
            std::vector<float> buf(static_cast<size_t>(kStep) * static_cast<size_t>(n_in));
            for (int64_t r0 = next.fetch_add(kStep); r0 < n_rows && !bad; r0 = next.fetch_add(kStep)) {
                const int64_t cnt = std::min(kStep, n_rows - r0);
                for (int64_t i = 0; i < cnt; ++i) {
                    if (!head_row_to_float(type, row(r0 + i),
                                           buf.data() + static_cast<size_t>(i) * static_cast<size_t>(n_in), n_in)) {
                        bad = true;
                        break;
                    }
                }
                if (bad) break;
                k::int4_pack_rows(buf.data(), r0, cnt, n_in, stride_n, h_signs.data(), h_q.data(), h_u.data(),
                                  h_d.data());
                if (compute_row_err) {
                    compute_int4_row_errors(buf.data(), r0, cnt, n_in, stride_n, h_signs.data(), h_q.data(), h_u.data(),
                                            h_d.data(), h_err.data());
                }
            }
        });
    }
    for (auto& th : pool) th.join();
    if (bad) {
        err = "the INT4-G16 draft head's rows could not be dequantized";
        return false;
    }

    const size_t q_bytes = h_q.size() * sizeof(uint32_t);
    const size_t u_bytes = h_u.size() * sizeof(uint16_t);
    const size_t d_bytes = h_d.size() * sizeof(float);
    const size_t s_bytes = h_signs.size() * sizeof(int8_t);
    const size_t err_bytes = h_err.size() * sizeof(float);
    if (!gpu::alloc_device(&q_pack_, q_bytes) || !gpu::alloc_device(&u_pack_, u_bytes) ||
        !gpu::alloc_device(&d_row_, d_bytes) || !gpu::alloc_device(&signs_, s_bytes) ||
        (compute_row_err && !gpu::alloc_device(&row_err_, err_bytes)) ||
        !gpu::copy(q_pack_, h_q.data(), q_bytes) || !gpu::copy(u_pack_, h_u.data(), u_bytes) ||
        !gpu::copy(d_row_, h_d.data(), d_bytes) || !gpu::copy(signs_, h_signs.data(), s_bytes) ||
        (compute_row_err && !gpu::copy(row_err_, h_err.data(), err_bytes))) {
        release_device();
        err = "no VRAM for the INT4-G16 draft head";
        return false;
    }
    bytes_ = static_cast<uint64_t>(q_bytes + u_bytes + d_bytes + s_bytes + err_bytes);
    n_rows_ = n_rows;
    stride_n_ = stride_n;
    n_in_ = n_in;
    had_block_ = had_blk;
    return true;
}

bool DraftHeadInt4::build_from_device(int type, const void* head_rows_dev, size_t row_bytes, int64_t n_rows, int n_in,
                                      const int32_t* subset_ids_dev, void* stream, std::string& err) {
    return build_from_device_impl(type, head_rows_dev, row_bytes, n_rows, n_in, subset_ids_dev,
                                  /*compute_row_err=*/false, stream, err);
}

bool DraftHeadInt4::build_from_device_with_error(int type, const void* head_rows_dev, size_t row_bytes, int64_t n_rows,
                                                 int n_in, const int32_t* subset_ids_dev, void* stream,
                                                 std::string& err) {
    return build_from_device_impl(type, head_rows_dev, row_bytes, n_rows, n_in, subset_ids_dev,
                                  /*compute_row_err=*/true, stream, err);
}

bool DraftHeadInt4::build_from_device_impl(int type, const void* head_rows_dev, size_t row_bytes, int64_t n_rows,
                                           int n_in, const int32_t* subset_ids_dev, bool compute_row_err, void* stream,
                                           std::string& err) {
    release_device();
    const int had_blk = k::int4_had_block(n_in);
    if (head_rows_dev == nullptr || n_rows <= 0 || had_blk == 0) {
        err = "the INT4-G16 draft head requires valid device rows and n_in divisible by 128 or 64";
        return false;
    }
    if (!type_supported(type, n_in)) {
        err = "the INT4-G16 draft head's source type has no host dequantizer";
        return false;
    }
    const size_t expected_rb = head_row_bytes_for_type(type, n_in);
    if (row_bytes == 0) row_bytes = expected_rb;
    if (row_bytes < expected_rb) {
        err = "the INT4-G16 draft head's row stride is smaller than its type's row size";
        return false;
    }
    const uint64_t need_bytes =
        estimate_bytes(n_rows, n_in) + (compute_row_err ? static_cast<uint64_t>(n_rows) * sizeof(float) : 0u);
    if (env_mode() != 1) {
        size_t free_b = 0, total_b = 0;
        if (gpu::mem_info(&free_b, &total_b) && free_b > 0) {
            constexpr size_t kMinLeave = size_t(128) << 20;
            if (free_b <= kMinLeave || need_bytes > free_b - kMinLeave) {
                err = "no VRAM headroom for the INT4-G16 draft head";
                return false;
            }
        }
    }

    // Stream rows off the GPU in bounded chunks through pinned host USM so Level Zero D2H stays fast without
    // allocating a full-precision copy of the head in RAM or VRAM.
    constexpr int64_t kChunkRows = 4096;
    const int64_t chunk_cap = std::min(kChunkRows, n_rows);
    const size_t chunk_bytes = static_cast<size_t>(chunk_cap) * row_bytes;
    uint8_t* h_chunk = nullptr;
    uint8_t* d_chunk = nullptr;
    struct StagingGuard {
        uint8_t*& h;
        uint8_t*& d;
        ~StagingGuard() {
            if (d != nullptr) { gpu::free(d); d = nullptr; }
            if (h != nullptr) { gpu::free(h); h = nullptr; }
        }
    } guard{h_chunk, d_chunk};

    if (!gpu::alloc_host(&h_chunk, chunk_bytes)) {
        err = "no pinned host memory for INT4-G16 draft head staging";
        return false;
    }
    if (subset_ids_dev != nullptr && !gpu::alloc_device(&d_chunk, chunk_bytes)) {
        err = "no VRAM for INT4-G16 draft head gather staging";
        return false;
    }

    const int64_t stride_n = k::int4_col_stride(n_rows);
    std::vector<int8_t> h_signs(static_cast<size_t>(n_in));
    k::int4_make_signs(n_in, h_signs.data());
    std::vector<uint32_t> h_q(static_cast<size_t>(n_in / 8) * static_cast<size_t>(stride_n), 0u);
    std::vector<uint16_t> h_u(static_cast<size_t>(n_in / 64) * static_cast<size_t>(stride_n), 0u);
    std::vector<float> h_d(static_cast<size_t>(n_rows), 0.0f);
    std::vector<float> h_err(compute_row_err ? static_cast<size_t>(n_rows) : 0u, 0.0f);

    const auto* dev_base = static_cast<const uint8_t*>(head_rows_dev);
    const int threads = static_cast<int>(std::clamp<unsigned>(std::thread::hardware_concurrency() / 2, 1u, 16u));

    if (subset_ids_dev == nullptr && stream != nullptr && !gpu::stream_sync(stream)) {
        err = "failed to synchronize stream before INT4-G16 draft head copy";
        return false;
    }

    for (int64_t c0 = 0; c0 < n_rows; c0 += chunk_cap) {
        const int64_t cnt = std::min(chunk_cap, n_rows - c0);
        const size_t copy_bytes = static_cast<size_t>(cnt) * row_bytes;
        if (subset_ids_dev != nullptr) {
            k::gather_rows(dev_base, static_cast<int64_t>(row_bytes), subset_ids_dev + c0, cnt, d_chunk, stream);
            if (!(stream != nullptr ? gpu::stream_sync(stream) : gpu::device_sync()) ||
                !gpu::copy(h_chunk, d_chunk, copy_bytes)) {
                err = "failed to gather draft head rows for INT4-G16 quantization";
                return false;
            }
        } else {
            if (!gpu::copy(h_chunk, dev_base + static_cast<size_t>(c0) * row_bytes, copy_bytes)) {
                err = "failed to copy draft head rows for INT4-G16 quantization";
                return false;
            }
        }

        std::atomic<int64_t> next{0};
        std::atomic<bool> bad{false};
        std::vector<std::thread> pool;
        pool.reserve(static_cast<size_t>(threads));
        for (int t = 0; t < threads; ++t) {
            pool.emplace_back([&] {
                constexpr int64_t kStep = 64;
                std::vector<float> buf(static_cast<size_t>(kStep) * static_cast<size_t>(n_in));
                for (int64_t l0 = next.fetch_add(kStep); l0 < cnt && !bad; l0 = next.fetch_add(kStep)) {
                    const int64_t n_sub = std::min(kStep, cnt - l0);
                    for (int64_t i = 0; i < n_sub; ++i) {
                        const uint8_t* src = h_chunk + static_cast<size_t>(l0 + i) * row_bytes;
                        if (!head_row_to_float(type, src,
                                               buf.data() + static_cast<size_t>(i) * static_cast<size_t>(n_in), n_in)) {
                            bad = true;
                            break;
                        }
                    }
                    if (bad) break;
                    k::int4_pack_rows(buf.data(), c0 + l0, n_sub, n_in, stride_n, h_signs.data(), h_q.data(),
                                      h_u.data(), h_d.data());
                    if (compute_row_err) {
                        compute_int4_row_errors(buf.data(), c0 + l0, n_sub, n_in, stride_n, h_signs.data(), h_q.data(),
                                                h_u.data(), h_d.data(), h_err.data());
                    }
                }
            });
        }
        for (auto& th : pool) th.join();
        if (bad) {
            err = "the INT4-G16 draft head's rows could not be dequantized";
            return false;
        }
    }

    // Free staging buffers before final device allocation so peak VRAM stays bounded.
    if (d_chunk != nullptr) { gpu::free(d_chunk); d_chunk = nullptr; }
    if (h_chunk != nullptr) { gpu::free(h_chunk); h_chunk = nullptr; }

    const size_t q_bytes = h_q.size() * sizeof(uint32_t);
    const size_t u_bytes = h_u.size() * sizeof(uint16_t);
    const size_t d_bytes = h_d.size() * sizeof(float);
    const size_t s_bytes = h_signs.size() * sizeof(int8_t);
    const size_t err_bytes = h_err.size() * sizeof(float);
    if (!gpu::alloc_device(&q_pack_, q_bytes) || !gpu::alloc_device(&u_pack_, u_bytes) ||
        !gpu::alloc_device(&d_row_, d_bytes) || !gpu::alloc_device(&signs_, s_bytes) ||
        (compute_row_err && !gpu::alloc_device(&row_err_, err_bytes)) ||
        !gpu::copy(q_pack_, h_q.data(), q_bytes) || !gpu::copy(u_pack_, h_u.data(), u_bytes) ||
        !gpu::copy(d_row_, h_d.data(), d_bytes) || !gpu::copy(signs_, h_signs.data(), s_bytes) ||
        (compute_row_err && !gpu::copy(row_err_, h_err.data(), err_bytes))) {
        release_device();
        err = "no VRAM for the INT4-G16 draft head";
        return false;
    }
    bytes_ = static_cast<uint64_t>(q_bytes + u_bytes + d_bytes + s_bytes + err_bytes);
    n_rows_ = n_rows;
    stride_n_ = stride_n;
    n_in_ = n_in;
    had_block_ = had_blk;
    return true;
}

void DraftHeadInt4::logits(const float* x, int n_batch, float* out, void* stream) const {
    if (!built() || n_batch <= 0) return;
    k::int4_gemm(q_pack_, u_pack_, d_row_, signs_, x, out, n_in_, n_rows_, stride_n_, n_batch, stream);
}

bool DraftHeadInt4::choose(const float* x, int n_batch, const std::function<void(float*, void*)>& full, float* out,
                           void* stream, const char* who, bool replaces_copy, uint64_t orig_bytes) {
    if (!built() || n_batch <= 0) return false;
    const int mode = env_mode();
    if (mode == 0) return false;
    if (mode == 1) {
        std::fprintf(stderr, "%s: INT4-G16 (Had%d) draft head over %lld tokens (%.1f MiB): forced on\n", who,
                     had_block_, (long long) n_rows_, static_cast<double>(bytes_) / 1048576.0);
        return true;
    }
    auto sync = [&] {
        if (stream != nullptr) gpu::stream_sync(stream);
        else gpu::device_sync();
    };
    // Warm both paths interleaved before timing so GPU frequency ramps identically for both candidates
    // (LOCAL.md: B70 ramps from 400 -> 2800 MHz under load).
    for (int i = 0; i < 20; ++i) {
        full(out, stream);
        logits(x, n_batch, out, stream);
    }
    sync();
    auto time_us = [&](const std::function<void()>& f) {
        constexpr int kReps = 40;
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < kReps; ++i) f();
        sync();
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / kReps;
    };
    const double full_a = time_us([&] { full(out, stream); });
    const double int4_a = time_us([&] { logits(x, n_batch, out, stream); });
    const double int4_b = time_us([&] { logits(x, n_batch, out, stream); });
    const double full_b = time_us([&] { full(out, stream); });
    const double full_us = std::min(full_a, full_b);
    const double int4_us = std::min(int4_a, int4_b);
    bool on = false;
    if (replaces_copy) {
        // When replacing a dedicated full-precision subset copy, keep INT4-G16 if faster or if it cuts VRAM >= 2x
        // without slowing down by more than 5%.
        const bool big_vram_win = orig_bytes >= bytes_ * 2;
        on = big_vram_win ? (int4_us <= full_us * 1.05) : (int4_us < full_us);
    } else {
        on = int4_us < full_us * 0.95;
    }
    if (replaces_copy && orig_bytes > 0) {
        std::fprintf(stderr,
                     "%s: INT4-G16 (Had%d) draft head over %lld tokens x %d rows (%.1f vs %.1f MiB): %.0f us vs %.0f us "
                     "native: %s\n",
                     who, had_block_, (long long) n_rows_, n_batch, static_cast<double>(bytes_) / 1048576.0,
                     static_cast<double>(orig_bytes) / 1048576.0, int4_us, full_us, on ? "INT4-G16" : "as it is");
    } else {
        std::fprintf(stderr,
                     "%s: INT4-G16 (Had%d) draft head over %lld tokens x %d rows (%.1f MiB): %.0f us vs %.0f us "
                     "native: %s\n",
                     who, had_block_, (long long) n_rows_, n_batch, static_cast<double>(bytes_) / 1048576.0, int4_us,
                     full_us, on ? "INT4-G16" : "as it is");
    }
    return on;
}

// ---------------------------------------------------------------------------------------------------- CertifiedGreedyHead

CertifiedGreedyHead::~CertifiedGreedyHead() { release_scratch(); }

bool CertifiedGreedyHead::enabled() noexcept { return ab_cert_head_enabled(); }

uint64_t CertifiedGreedyHead::estimate_bytes(int64_t n_rows, int n_in, size_t exact_row_bytes, int max_cand) {
    if (n_rows <= 0 || k::int4_had_block(n_in) == 0 || exact_row_bytes == 0) return 0;
    const int mc = std::clamp(max_cand, 1, kMaxCandidatesLimit);
    const uint64_t proxy_b = DraftHeadInt4::estimate_bytes(n_rows, n_in) + static_cast<uint64_t>(n_rows) * sizeof(float);
    const uint64_t scores_b = static_cast<uint64_t>(n_rows) * sizeof(float);
    const uint64_t cand_b =
        static_cast<uint64_t>(mc) * (sizeof(int32_t) + exact_row_bytes + sizeof(float)) + 256 * sizeof(float) + 64;
    return proxy_b + scores_b + cand_b;
}

void CertifiedGreedyHead::release_scratch() {
    for (const void* p : {static_cast<const void*>(proxy_scores_), static_cast<const void*>(x_norm_),
                          static_cast<const void*>(part_tau_), static_cast<const void*>(tau_),
                          static_cast<const void*>(cand_ids_), static_cast<const void*>(cand_rows_),
                          static_cast<const void*>(cand_y_), static_cast<const void*>(cand_count_),
                          static_cast<const void*>(overflow_), static_cast<const void*>(certified_)}) {
        if (p != nullptr) gpu::free(p);
    }
    proxy_scores_ = nullptr;
    x_norm_ = nullptr;
    part_tau_ = nullptr;
    tau_ = nullptr;
    cand_ids_ = nullptr;
    cand_rows_ = nullptr;
    cand_y_ = nullptr;
    cand_count_ = nullptr;
    overflow_ = nullptr;
    certified_ = nullptr;
    max_cand_ = 0;
    n_part_ = 0;
    exact_row_bytes_ = 0;
    bytes_ = 0;
}

bool CertifiedGreedyHead::alloc_scratch(size_t exact_row_bytes, int max_cand, std::string& err) {
    release_scratch();
    const int64_t n_rows = int4_.num_rows();
    if (n_rows <= 0 || exact_row_bytes == 0) {
        err = "certified greedy head: invalid shape";
        return false;
    }
    const int mc = static_cast<int>(std::min<int64_t>(std::clamp(max_cand, 1, kMaxCandidatesLimit), n_rows));
    const int n_part = static_cast<int>(std::clamp<int64_t>((n_rows + 1023) / 1024, 1, 256));
    const size_t scores_b = static_cast<size_t>(n_rows) * sizeof(float);
    const size_t part_b = static_cast<size_t>(n_part) * sizeof(float);
    const size_t ids_b = static_cast<size_t>(mc) * sizeof(int32_t);
    const size_t rows_b = static_cast<size_t>(mc) * exact_row_bytes;
    const size_t y_b = static_cast<size_t>(mc) * sizeof(float);

    if (!gpu::alloc_device(&proxy_scores_, scores_b) || !gpu::alloc_device(&x_norm_, sizeof(float)) ||
        !gpu::alloc_device(&part_tau_, part_b) || !gpu::alloc_device(&tau_, sizeof(float)) ||
        !gpu::alloc_device(&cand_ids_, ids_b) || !gpu::alloc_device(&cand_rows_, rows_b) ||
        !gpu::alloc_device(&cand_y_, y_b) || !gpu::alloc_device(&cand_count_, sizeof(uint32_t)) ||
        !gpu::alloc_device(&overflow_, sizeof(int32_t)) || !gpu::alloc_device(&certified_, sizeof(int32_t))) {
        release_scratch();
        err = "no VRAM for certified greedy head scratch";
        return false;
    }
    max_cand_ = mc;
    n_part_ = n_part;
    exact_row_bytes_ = exact_row_bytes;
    bytes_ = int4_.bytes() + static_cast<uint64_t>(scores_b + part_b + ids_b + rows_b + y_b + 2 * sizeof(float) +
                                                   sizeof(uint32_t) + 2 * sizeof(int32_t));
    return true;
}

bool CertifiedGreedyHead::build(int type, int64_t n_rows, int n_in, const std::function<const uint8_t*(int64_t)>& row,
                                size_t exact_row_bytes, std::string& err, int max_cand) {
    release_scratch();
    if (!int4_.build_with_error(type, n_rows, n_in, row, err)) return false;
    return alloc_scratch(exact_row_bytes, max_cand, err);
}

bool CertifiedGreedyHead::build_from_device(int type, const void* head_rows_dev, size_t row_bytes, int64_t n_rows,
                                            int n_in, const int32_t* subset_ids_dev, size_t exact_row_bytes,
                                            void* stream, std::string& err, int max_cand) {
    release_scratch();
    if (!int4_.build_from_device_with_error(type, head_rows_dev, row_bytes, n_rows, n_in, subset_ids_dev, stream, err))
        return false;
    return alloc_scratch(exact_row_bytes, max_cand, err);
}

void CertifiedGreedyHead::greedy_try_device(const float* x, const uint8_t* head_rows, const Exact& exact,
                                            const int32_t* vocab_map, int32_t* out_id, float* out_prob,
                                            void* stream) const {
    if (!built() || x == nullptr || head_rows == nullptr) return;
    auto& q = Runtime::get().stream(stream);
    const int wg = cert_choose_wg(q.get_device());
    const int64_t n_rows = int4_.num_rows();
    const int n_in = int4_.n_in();
    // Conservative IEEE-754 FP32 ULP multiplier: (1 + k * 2^-23) covering FWHT + dot accumulation + bound algebra.
    constexpr float kUlp23 = 1.1920928955078125e-7f;  // 2^-23
    const float ulp_eps = static_cast<float>(n_in + 32) * kUlp23;
    const float ulp_mul = 1.0f + ulp_eps;
    const float norm_ulp_mul = 1.0f + static_cast<float>(n_in + 16) * kUlp23;

    // Stage 0: conservative upper bound on ||x||_2.
    float* d_xnorm = x_norm_;
    q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(wg), static_cast<size_t>(wg)), [=](sycl::nd_item<1> it) {
        const int lid = static_cast<int>(it.get_local_id(0));
        float sum = 0.0f;
        for (int i = lid; i < n_in; i += wg) {
            const float v = x[i];
            sum = sycl::fma(v, v, sum);
        }
        const float tot = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>());
        if (lid == 0) {
            d_xnorm[0] = sycl::isfinite(tot) ? (sycl::sqrt(sycl::fmax(0.0f, tot)) * norm_ulp_mul)
                                             : std::numeric_limits<float>::infinity();
        }
    });

    // Stage 1: 4-bit proxy logits for the entire vocabulary (M=1 FP32-activation fused path).
    int4_.logits(x, 1, proxy_scores_, stream);

    // Stage 2a: partial max of conservative lower bounds L_v = s_v - (row_err[v] * ||x||_2 * (1 + k*2^-23) + |s_v| * k*2^-23).
    const float* d_scores = proxy_scores_;
    const float* d_row_err = int4_.row_err_device();
    float* d_part_tau = part_tau_;
    const int n_part = n_part_;
    q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n_part) * static_cast<size_t>(wg), static_cast<size_t>(wg)),
                   [=](sycl::nd_item<1> it) {
                       const int gid = static_cast<int>(it.get_group(0));
                       const int lid = static_cast<int>(it.get_local_id(0));
                       const float xn = d_xnorm[0];
                       float best = -std::numeric_limits<float>::infinity();
                       const int64_t stride = static_cast<int64_t>(n_part) * static_cast<int64_t>(wg);
                       for (int64_t v = static_cast<int64_t>(gid) * wg + lid; v < n_rows; v += stride) {
                           const float s = d_scores[v];
                           const float rad = d_row_err[v] * xn * ulp_mul + sycl::fabs(s) * ulp_eps;
                           const float lb = s - rad;
                           if (sycl::isfinite(lb) && lb > best) best = lb;
                       }
                       const float gbest = sycl::reduce_over_group(it.get_group(), best, sycl::maximum<float>());
                       if (lid == 0) d_part_tau[gid] = gbest;
                   });

    // Stage 2b: final tau reduction + reset of device-side counters/flags (zero extra memset launches).
    float* d_tau = tau_;
    uint32_t* d_cnt = cand_count_;
    int32_t* d_ovf = overflow_;
    int32_t* d_cert = certified_;
    q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(wg), static_cast<size_t>(wg)), [=](sycl::nd_item<1> it) {
        const int lid = static_cast<int>(it.get_local_id(0));
        float best = -std::numeric_limits<float>::infinity();
        for (int i = lid; i < n_part; i += wg) {
            const float v = d_part_tau[i];
            if (v > best) best = v;
        }
        const float tau_val = sycl::reduce_over_group(it.get_group(), best, sycl::maximum<float>());
        if (lid == 0) {
            d_tau[0] = tau_val;
            d_cnt[0] = 0u;
            const bool ok = sycl::isfinite(d_xnorm[0]) && sycl::isfinite(tau_val);
            d_ovf[0] = ok ? 0 : 1;
            d_cert[0] = 0;
        }
    });

    // Stage 3: dynamic candidate compaction via portable SYCL sub-group ballot.
    // Only tokens whose conservative upper bound U_v >= tau can beat or tie the tentative top-1.
    int32_t* d_cids = cand_ids_;
    const int max_cand = max_cand_;
    const size_t compact_groups = static_cast<size_t>((n_rows + wg - 1) / wg);
    q.parallel_for(sycl::nd_range<1>(compact_groups * static_cast<size_t>(wg), static_cast<size_t>(wg)),
                   [=](sycl::nd_item<1> it) {
                       const int64_t v = static_cast<int64_t>(it.get_global_id(0));
                       const bool valid = v < n_rows;
                       const float xn = d_xnorm[0];
                       const float tau_val = d_tau[0];
                       bool keep = false;
                       if (valid) {
                           const float s = d_scores[v];
                           const float rad = d_row_err[v] * xn * ulp_mul + sycl::fabs(s) * ulp_eps;
                           const float ub = s + rad;
                           keep = !sycl::isfinite(ub) || !sycl::isfinite(tau_val) || ub >= tau_val;
                       }
                       const sycl::sub_group sg = it.get_sub_group();
                       const auto mask = sycl::ext::oneapi::group_ballot(sg, keep);
                       const uint32_t sg_cnt = static_cast<uint32_t>(mask.count());
                       if (sg_cnt > 0u) {
                           const uint32_t rank =
                               sycl::exclusive_scan_over_group(sg, keep ? 1u : 0u, sycl::plus<uint32_t>());
                           uint32_t base = 0u;
                           if (sg.leader()) {
                               sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                                sycl::access::address_space::global_space>
                                   cnt_ref(*d_cnt);
                               base = cnt_ref.fetch_add(sg_cnt);
                           }
                           base = sycl::group_broadcast(sg, base);
                           if (keep) {
                               const uint32_t pos = base + rank;
                               if (pos < static_cast<uint32_t>(max_cand)) {
                                   d_cids[pos] = static_cast<int32_t>(v);
                               } else {
                                   *d_ovf = 1;
                               }
                           }
                       }
                   });

    // Stage 4a: pad unused candidate slots with a valid token ID so fixed-size gather_rows + exact() remain graph-safe.
    const size_t pad_groups = static_cast<size_t>((max_cand + wg - 1) / wg);
    q.parallel_for(sycl::nd_range<1>(pad_groups * static_cast<size_t>(wg), static_cast<size_t>(wg)),
                   [=](sycl::nd_item<1> it) {
                       const int i = static_cast<int>(it.get_global_id(0));
                       const uint32_t cnt = d_cnt[0];
                       if (i == 0 && cnt == 0u) *d_ovf = 1;
                       if (i < max_cand && static_cast<uint32_t>(i) >= cnt) {
                           d_cids[i] = cnt > 0u ? d_cids[0] : 0;
                       }
                   });

    // Stage 4b: gather and evaluate only the fixed-upper-bound candidate rows with the exact target LM head.
    k::gather_rows(head_rows, static_cast<int64_t>(exact_row_bytes_), cand_ids_, max_cand_, cand_rows_, stream);
    exact(cand_rows_, max_cand_, cand_y_, stream);

    // Stage 4c: exact argmax (lowest token ID breaks ties) + softmax probability over valid candidates [0..cnt).
    const float* d_cy = cand_y_;
    q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(wg), static_cast<size_t>(wg)), [=](sycl::nd_item<1> it) {
        const int lid = static_cast<int>(it.get_local_id(0));
        const auto grp = it.get_group();
        const uint32_t raw_cnt = d_cnt[0];
        const int ovf = d_ovf[0];
        const int n_valid =
            (ovf == 0 && raw_cnt > 0u && raw_cnt <= static_cast<uint32_t>(max_cand)) ? static_cast<int>(raw_cnt) : 0;

        float best = -std::numeric_limits<float>::infinity();
        int32_t best_id = std::numeric_limits<int32_t>::max();
        for (int i = lid; i < n_valid; i += wg) {
            const float val = d_cy[i];
            const int32_t id = d_cids[i];
            if (val > best || (val == best && id < best_id)) {
                best = val;
                best_id = id;
            }
        }
        const float gmax = sycl::reduce_over_group(grp, best, sycl::maximum<float>());
        const int32_t winner = sycl::reduce_over_group(
            grp, (best == gmax && best_id != std::numeric_limits<int32_t>::max()) ? best_id
                                                                                  : std::numeric_limits<int32_t>::max(),
            sycl::minimum<int32_t>());

        float exp_sum = 0.0f;
        if (n_valid > 0 && sycl::isfinite(gmax)) {
            for (int i = lid; i < n_valid; i += wg) exp_sum += sycl::exp(d_cy[i] - gmax);
        }
        const float gsum = sycl::reduce_over_group(grp, exp_sum, sycl::plus<float>());

        if (lid == 0) {
            if (n_valid > 0 && sycl::isfinite(gmax) && winner != std::numeric_limits<int32_t>::max()) {
                if (out_id != nullptr) *out_id = vocab_map != nullptr ? vocab_map[winner] : winner;
                if (out_prob != nullptr) *out_prob = gsum > 0.0f ? (1.0f / gsum) : 1.0f;
                *d_cert = 1;
            } else {
                *d_cert = 0;
                *d_ovf = 1;
            }
        }
    });
}

void CertifiedGreedyHead::select_fallback_device(const int32_t* fallback_id, const float* fallback_prob,
                                                 int32_t* out_id, float* out_prob, void* stream) const {
    if (!built()) return;
    auto& q = Runtime::get().stream(stream);
    const int32_t* d_cert = certified_;
    q.single_task([=]() {
        if (*d_cert == 0) {
            if (out_id != nullptr && fallback_id != nullptr) *out_id = *fallback_id;
            if (out_prob != nullptr && fallback_prob != nullptr) *out_prob = *fallback_prob;
        }
    });
}

bool CertifiedGreedyHead::exact_greedy_verified(const float* x, const uint8_t* head_rows, const Exact& exact,
                                                const std::function<void(int32_t*, float*, void*)>& full_greedy,
                                                const int32_t* vocab_map, int32_t* out_id, float* out_prob,
                                                void* stream, bool* used_fallback) const {
    if (!enabled() || !built()) {
        if (used_fallback != nullptr) *used_fallback = true;
        full_greedy(out_id, out_prob, stream);
        return stream != nullptr ? gpu::stream_sync(stream) : gpu::device_sync();
    }
    greedy_try_device(x, head_rows, exact, vocab_map, out_id, out_prob, stream);
    int32_t cert = 0;
    if (!gpu::copy_async(&cert, certified_, sizeof cert, stream) ||
        !(stream != nullptr ? gpu::stream_sync(stream) : gpu::device_sync())) {
        return false;
    }
    if (cert != 0) {
        if (used_fallback != nullptr) *used_fallback = false;
        return true;
    }
    if (used_fallback != nullptr) *used_fallback = true;
    full_greedy(out_id, out_prob, stream);
    return stream != nullptr ? gpu::stream_sync(stream) : gpu::device_sync();
}

}  // namespace strata::core
