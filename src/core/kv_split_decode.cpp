// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//
// src/core/kv_split_decode.cpp - simultaneous GPU+CPU split KV decode (--kv-vram N).
#include "strata/core/kv_split_decode.hpp"

#include "strata/core/on_device.hpp"
#include "strata/kernels/kv_i4r.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/platform/env.hpp"

#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace strata::core {
namespace {

constexpr int64_t kCpuChunk = 256;

// Exact IEEE-754 binary16 -> binary32 conversion (all normals, subnormals, zeros, infinities, NaNs).
float fp16_bits_to_f32(uint16_t h) noexcept {
    const uint32_t sign = (uint32_t(h) & 0x8000u) << 16;
    const uint32_t exp = (uint32_t(h) >> 10) & 0x1Fu;
    const uint32_t mant = uint32_t(h) & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            bits = sign | (uint32_t(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

const float* fp16_lut() noexcept {
    static const std::array<float, 65536> table = [] {
        std::array<float, 65536> t{};
        for (uint32_t i = 0; i < 65536u; ++i) t[i] = fp16_bits_to_f32(static_cast<uint16_t>(i));
        return t;
    }();
    return table.data();
}

int host_kv_format(const strata::kernels::KvHostPools& h) noexcept {
    if (h.k_i4r != nullptr)
        return h.i4r_bits == 6 ? strata::kernels::kKvI6r
             : h.i4r_bits == 5 ? strata::kernels::kKvK5v4
                               : strata::kernels::kKvI4r;
    if (h.k_q4 != nullptr) return strata::kernels::kKvQ4;
    if (h.k_q != nullptr && h.v_q4 != nullptr) return strata::kernels::kKvHybrid;
    if (h.k_q != nullptr) return strata::kernels::kKvInt8;
    return strata::kernels::kKvF16;
}

inline void decode_row_f16(const uint16_t* pool, int64_t row, int64_t hd, const float* lut, float* dst) noexcept {
    const uint16_t* src = pool + row * hd;
    for (int64_t d = 0; d < hd; ++d) dst[d] = lut[src[d]];
}

inline void decode_row_i8(const int8_t* codes_pool, const uint16_t* scale_pool, int64_t row, int64_t hd,
                          const float* lut, float* dst) noexcept {
    constexpr int64_t kGrp = strata::kernels::KV_Q8_GROUP;
    const int8_t* codes = codes_pool + row * hd;
    const uint16_t* scales = scale_pool + row * (hd / kGrp);
    for (int64_t g = 0; g < hd / kGrp; ++g) {
        const float sc = lut[scales[g]];
        const int8_t* c = codes + g * kGrp;
        float* o = dst + g * kGrp;
        for (int64_t j = 0; j < kGrp; ++j) o[j] = static_cast<float>(c[j]) * sc;
    }
}

inline void decode_row_q4(const uint8_t* q4_pool, int64_t row, int64_t hd, const float* lut, float* dst) noexcept {
    constexpr int64_t kBlk = strata::kernels::QK4_0;
    const int64_t nb = hd / kBlk;
    const int64_t row_bytes = nb * static_cast<int64_t>(sizeof(strata::kernels::block_q4_0));
    const auto* blks = reinterpret_cast<const strata::kernels::block_q4_0*>(q4_pool + row * row_bytes);
    for (int64_t b = 0; b < nb; ++b) {
        const float sc = lut[blks[b].d];
        const uint8_t* qs = blks[b].qs;
        float* o = dst + b * kBlk;
        for (int64_t j = 0; j < 16; ++j) {
            const uint8_t byte = qs[j];
            o[j] = static_cast<float>(static_cast<int>(byte & 0x0Fu) - 8) * sc;
            o[j + 16] = static_cast<float>(static_cast<int>(byte >> 4) - 8) * sc;
        }
    }
}

inline void decode_row_i4r(const uint8_t* pool, int bits, bool is_v, int64_t row, int64_t hd, const float* lut,
                           float* dst) noexcept {
    const int64_t row_bytes =
        static_cast<int64_t>(strata::kernels::kv_i4r_plane_bytes_per_head(static_cast<int>(hd), bits, is_v));
    const uint8_t* r = pool + row * row_bytes;
    if (bits == 5) {
        uint64_t hdr = 0;
        std::memcpy(&hdr, r + (is_v ? hd / 2 : hd / 2 + hd / 8), sizeof(hdr));
        const int mode = static_cast<int>((hdr >> 15) & 1u);
        const float s_vec = lut[static_cast<uint16_t>(hdr & 0x7FFFu)];
        for (int64_t d = 0; d < hd; ++d) {
            const uint32_t rg = static_cast<uint32_t>((hdr >> (16 + 6 * (d >> 5))) & 63u);
            const float s_g = s_vec * (static_cast<float>(rg) * (1.0f / 63.0f));
            uint32_t u = (static_cast<uint32_t>(r[d >> 1]) >> ((d & 1) * 4)) & 15u;
            if (!is_v) u |= ((static_cast<uint32_t>(r[hd / 2 + (d >> 3)]) >> (d & 7)) & 1u) << 4;
            dst[d] = strata::kernels::k5v4_level(is_v ? 4 : 5, mode, static_cast<int>(u)) * s_g;
        }
        return;
    }
    uint16_t sbits = 0;
    std::memcpy(&sbits, r + hd * bits / 8, sizeof(sbits));
    const float sc = lut[sbits];
    const uint8_t* hi = r + hd / 2;
    for (int64_t d = 0; d < hd; ++d) {
        uint32_t u = (static_cast<uint32_t>(r[d >> 1]) >> ((d & 1) * 4)) & 15u;
        if (bits == 6) {
            const int64_t hb = 4 * (d >> 4) + ((d & 7) >> 1);
            const int hs = static_cast<int>(4 * ((d >> 3) & 1) + 2 * (d & 1));
            u |= ((static_cast<uint32_t>(hi[hb]) >> hs) & 3u) << 4;
            dst[d] = (static_cast<float>(u ^ 32u) - 31.5f) * sc;
        } else {
            dst[d] = (static_cast<float>(u ^ 8u) - 7.5f) * sc;
        }
    }
}

inline void decode_k_row(const strata::kernels::KvHostPools& h, int fmt, int64_t row, int64_t hd, const float* lut,
                         float* dst) noexcept {
    if (fmt == strata::kernels::kKvF16) decode_row_f16(h.k_pool, row, hd, lut, dst);
    else if (fmt == strata::kernels::kKvI4r) decode_row_i4r(h.k_i4r, 4, false, row, hd, lut, dst);
    else if (fmt == strata::kernels::kKvK5v4) decode_row_i4r(h.k_i4r, 5, false, row, hd, lut, dst);
    else if (fmt == strata::kernels::kKvI6r) decode_row_i4r(h.k_i4r, 6, false, row, hd, lut, dst);
    else if (fmt == strata::kernels::kKvQ4) decode_row_q4(h.k_q4, row, hd, lut, dst);
    else decode_row_i8(h.k_q, h.k_scale, row, hd, lut, dst);
}

inline void decode_v_row(const strata::kernels::KvHostPools& h, int fmt, int64_t row, int64_t hd, const float* lut,
                         float* dst) noexcept {
    if (fmt == strata::kernels::kKvF16) decode_row_f16(h.v_pool, row, hd, lut, dst);
    else if (fmt == strata::kernels::kKvI4r) decode_row_i4r(h.v_i4r, 4, true, row, hd, lut, dst);
    else if (fmt == strata::kernels::kKvK5v4) decode_row_i4r(h.v_i4r, 5, true, row, hd, lut, dst);
    else if (fmt == strata::kernels::kKvI6r) decode_row_i4r(h.v_i4r, 6, true, row, hd, lut, dst);
    else if (fmt == strata::kernels::kKvInt8) decode_row_i8(h.v_q, h.v_scale, row, hd, lut, dst);
    else decode_row_q4(h.v_q4, row, hd, lut, dst);
}

inline float dot_f32(const float* a, const float* b, int64_t n) noexcept {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    int64_t d = 0;
    for (; d + 4 <= n; d += 4) {
        s0 += a[d] * b[d];
        s1 += a[d + 1] * b[d + 1];
        s2 += a[d + 2] * b[d + 2];
        s3 += a[d + 3] * b[d + 3];
    }
    float s = (s0 + s1) + (s2 + s3);
    for (; d < n; ++d) s += a[d] * b[d];
    return s;
}

inline void accumulate_cell(const float* q_grp, const float* k_row, const float* v_row, int64_t g, int64_t hd,
                            float scale, float* o_grp, float* m_grp, float* l_grp) noexcept {
    for (int64_t hl = 0; hl < g; ++hl) {
        const float* qh = q_grp + hl * hd;
        const float score = dot_f32(qh, k_row, hd) * scale;
        const float m_old = m_grp[hl];
        float* oh = o_grp + hl * hd;
        if (m_old == -FLT_MAX) {
            m_grp[hl] = score;
            l_grp[hl] = 1.0f;
            for (int64_t d = 0; d < hd; ++d) oh[d] = v_row[d];
        } else if (score > m_old) {
            const float alpha = std::exp(m_old - score);
            m_grp[hl] = score;
            l_grp[hl] = std::fma(l_grp[hl], alpha, 1.0f);
            for (int64_t d = 0; d < hd; ++d) oh[d] = std::fma(oh[d], alpha, v_row[d]);
        } else {
            const float w = std::exp(score - m_old);
            l_grp[hl] += w;
            for (int64_t d = 0; d < hd; ++d) oh[d] = std::fma(v_row[d], w, oh[d]);
        }
    }
}

}  // namespace

int kv_split_cpu_threads() noexcept {
    if (const char* e = strata::env_get("KV_SPLIT_THREADS")) {
        const long v = std::strtol(e, nullptr, 10);
        if (v > 0) return static_cast<int>(std::clamp<long>(v, 1, 64));
    }
    const unsigned hw = std::thread::hardware_concurrency();
    if (hw <= 2u) return 1;
    return static_cast<int>(std::clamp<unsigned>(hw / 2u, 2u, 16u));
}

KvSplitDecode::~KvSplitDecode() { free_all(); }

void KvSplitDecode::stop_workers() {
    if (workers_.empty()) return;
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    cv_work_.notify_all();
    for (auto& t : workers_)
        if (t.joinable()) t.join();
    workers_.clear();
    stop_ = false;
}

void KvSplitDecode::ensure_workers() {
    if (!workers_.empty()) return;
    const int n_threads = kv_split_cpu_threads();
    if (n_threads <= 1) return;
    const int n_bg = n_threads - 1;
    workers_.reserve(static_cast<size_t>(n_bg));
    for (int i = 0; i < n_bg; ++i) {
        workers_.emplace_back([this] {
            uint64_t seen = 0;
            for (;;) {
                std::unique_lock<std::mutex> lk(mu_);
                cv_work_.wait(lk, [&] { return stop_ || gen_ != seen; });
                if (stop_) return;
                seen = gen_;
                const auto* fn = cur_fn_;
                const int64_t total = total_items_;
                lk.unlock();

                for (;;) {
                    const int64_t idx = next_item_.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= total) break;
                    (*fn)(idx);
                }

                lk.lock();
                if (--active_workers_ == 0) cv_done_.notify_one();
            }
        });
    }
}

void KvSplitDecode::parallel_for(int64_t count, const std::function<void(int64_t)>& fn) {
    if (count <= 0) return;
    if (count == 1) {
        fn(0);
        return;
    }
    ensure_workers();
    if (workers_.empty()) {
        for (int64_t i = 0; i < count; ++i) fn(i);
        return;
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        cur_fn_ = &fn;
        total_items_ = count;
        next_item_.store(0, std::memory_order_relaxed);
        active_workers_ = static_cast<int>(workers_.size());
        ++gen_;
    }
    cv_work_.notify_all();
    for (;;) {
        const int64_t idx = next_item_.fetch_add(1, std::memory_order_relaxed);
        if (idx >= count) break;
        fn(idx);
    }
    std::unique_lock<std::mutex> lk(mu_);
    cv_done_.wait(lk, [&] { return active_workers_ == 0; });
    cur_fn_ = nullptr;
}

void KvSplitDecode::free_all() {
    stop_workers();
    if (device_ >= 0) {
        const OnDevice od(device_);
        if (ev_q_ready_ != nullptr) { strata::gpu::event_destroy(ev_q_ready_); ev_q_ready_ = nullptr; }
        for (void* p : {static_cast<void*>(h_q_), static_cast<void*>(h_cpu_o_), static_cast<void*>(h_cpu_m_),
                        static_cast<void*>(h_cpu_l_), static_cast<void*>(h_ids_), static_cast<void*>(h_steps_)})
            if (p != nullptr) strata::gpu::free(p);
        for (void* p : {static_cast<void*>(d_gpu_o_), static_cast<void*>(d_gpu_m_), static_cast<void*>(d_gpu_l_),
                        static_cast<void*>(d_cpu_o_), static_cast<void*>(d_cpu_m_), static_cast<void*>(d_cpu_l_)})
            if (p != nullptr) strata::gpu::free(p);
    }
    h_q_ = h_cpu_o_ = h_cpu_m_ = h_cpu_l_ = nullptr;
    h_ids_ = h_steps_ = nullptr;
    d_gpu_o_ = d_gpu_m_ = d_gpu_l_ = nullptr;
    d_cpu_o_ = d_cpu_m_ = d_cpu_l_ = nullptr;
    device_ = -1;
    cap_q_ = cap_nh_ = cap_hd_ = cap_ids_ = 0;
    chunk_ws_.clear();
}

bool KvSplitDecode::ensure_buffers(int64_t n_q, int64_t n_head, int64_t head_dim, int64_t cap, std::string& err) {
    const int cur_dev = current_device();
    if (device_ == cur_dev && n_q <= cap_q_ && n_head <= cap_nh_ && head_dim <= cap_hd_ && cap <= cap_ids_ &&
        ev_q_ready_ != nullptr) {
        return true;
    }
    free_all();
    device_ = cur_dev;
    cap_q_ = std::max<int64_t>(n_q, 1);
    cap_nh_ = std::max<int64_t>(n_head, 1);
    cap_hd_ = std::max<int64_t>(head_dim, 1);
    cap_ids_ = std::max<int64_t>(cap, 1);

    const size_t q_bytes = static_cast<size_t>(cap_q_ * cap_nh_ * cap_hd_) * sizeof(float);
    const size_t ml_bytes = static_cast<size_t>(cap_q_ * cap_nh_) * sizeof(float);
    const size_t ids_bytes = static_cast<size_t>(cap_q_ * cap_ids_) * sizeof(int32_t);
    const size_t step_bytes = static_cast<size_t>(cap_q_ * strata::kernels::kStepCount) * sizeof(int32_t);

    auto ah = [](auto*& ptr, size_t bytes) {
        void* p = nullptr;
        if (!strata::gpu::alloc_host(&p, bytes)) return false;
        ptr = static_cast<std::remove_reference_t<decltype(ptr)>>(p);
        return true;
    };
    auto ad = [](auto*& ptr, size_t bytes) {
        void* p = nullptr;
        if (!strata::gpu::alloc_device(&p, bytes)) return false;
        ptr = static_cast<std::remove_reference_t<decltype(ptr)>>(p);
        return true;
    };

    const bool ok = strata::gpu::event_create(&ev_q_ready_) &&
                    ah(h_q_, q_bytes) && ah(h_cpu_o_, q_bytes) && ah(h_cpu_m_, ml_bytes) && ah(h_cpu_l_, ml_bytes) &&
                    ah(h_ids_, ids_bytes) && ah(h_steps_, step_bytes) &&
                    ad(d_gpu_o_, q_bytes) && ad(d_gpu_m_, ml_bytes) && ad(d_gpu_l_, ml_bytes) &&
                    ad(d_cpu_o_, q_bytes) && ad(d_cpu_m_, ml_bytes) && ad(d_cpu_l_, ml_bytes);
    if (!ok) {
        err = std::string("kv_split_decode: staging allocation failed: ") + strata::gpu::last_error();
        free_all();
        return false;
    }
    return true;
}

void KvSplitDecode::compute_cpu_partial(const float* h_q, const strata::kernels::KvHostPools& host,
                                        const int32_t* h_ids, const int32_t* h_steps, int64_t cap,
                                        const strata::kernels::QsaShapes& s, int64_t n_q, int64_t window,
                                        int32_t resident, bool sparse, float* out_o, float* out_m, float* out_l) {
    const int64_t nh = s.n_head;
    const int64_t nkv = s.n_head_kv;
    const int64_t hd = s.head_dim;
    const int64_t ps = s.page_size;
    const int64_t g = nh / nkv;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    const int fmt = host_kv_format(host);
    const float* lut = fp16_lut();

    // Initialize outputs to empty partial (-FLT_MAX, 0, 0).
    for (int64_t i = 0; i < n_q * nh; ++i) {
        out_m[i] = -FLT_MAX;
        out_l[i] = 0.0f;
    }
    std::memset(out_o, 0, static_cast<size_t>(n_q * nh * hd) * sizeof(float));

    if (!host.present() || n_q <= 0 || nkv <= 0 || hd <= 0 || ps <= 0) return;

    if (sparse) {
        if (h_ids == nullptr) return;
        const int64_t tasks = n_q * nkv;
        parallel_for(tasks, [&](int64_t item) {
            const int64_t z = item / nkv;
            const int64_t kvh = item % nkv;
            const int32_t* step = h_steps + z * strata::kernels::kStepCount;
            const int64_t n_kv = step[strata::kernels::kStepNKv];
            const int64_t n_ids = step[strata::kernels::kStepWidth];
            const int64_t cut = n_kv - static_cast<int64_t>(resident);
            if (cut <= 0 || n_ids <= 0) return;

            const int32_t* ids = h_ids + z * cap;
            const float* q_grp = h_q + (z * nh + kvh * g) * hd;
            float* o_grp = out_o + (z * nh + kvh * g) * hd;
            float* m_grp = out_m + z * nh + kvh * g;
            float* l_grp = out_l + z * nh + kvh * g;

            std::vector<float> k_buf(static_cast<size_t>(hd));
            std::vector<float> v_buf(static_cast<size_t>(hd));
            for (int64_t i = 0; i < n_ids; ++i) {
                const int32_t cell = ids[i];
                if (cell < 0 || cell >= cut) continue;
                const int64_t row = ((static_cast<int64_t>(cell) / ps) * nkv + kvh) * ps + (cell % ps);
                decode_k_row(host, fmt, row, hd, lut, k_buf.data());
                decode_v_row(host, fmt, row, hd, lut, v_buf.data());
                accumulate_cell(q_grp, k_buf.data(), v_buf.data(), g, hd, scale, o_grp, m_grp, l_grp);
            }
        });
        return;
    }

    // Dense path: partition [lo, host_end) into deterministic kCpuChunk-cell blocks across threads.
    struct QuerySpan {
        int64_t lo = 0;
        int64_t hi = 0;
        int64_t n_chunks = 0;
        int64_t chunk_base = 0;
    };
    std::vector<QuerySpan> spans(static_cast<size_t>(n_q));
    int64_t total_chunks = 0;
    for (int64_t z = 0; z < n_q; ++z) {
        const int64_t n_kv = h_steps[z * strata::kernels::kStepCount + strata::kernels::kStepNKv];
        const int64_t lo = window > 0 ? std::max<int64_t>(0, n_kv - window) : 0;
        const int64_t hi = std::max<int64_t>(lo, n_kv - static_cast<int64_t>(resident));
        const int64_t n_cells = hi - lo;
        const int64_t nc = n_cells > 0 ? (n_cells + kCpuChunk - 1) / kCpuChunk : 0;
        spans[static_cast<size_t>(z)] = {lo, hi, nc, total_chunks};
        total_chunks += nc;
    }
    if (total_chunks == 0) return;

    const int64_t total_slots = total_chunks * nkv;
    if (static_cast<int64_t>(chunk_ws_.size()) < total_slots) chunk_ws_.resize(static_cast<size_t>(total_slots));
    for (int64_t idx = 0; idx < total_slots; ++idx) {
        auto& ws = chunk_ws_[static_cast<size_t>(idx)];
        if (static_cast<int64_t>(ws.o.size()) != g * hd) ws.o.resize(static_cast<size_t>(g * hd));
        if (static_cast<int64_t>(ws.m.size()) != g) ws.m.resize(static_cast<size_t>(g));
        if (static_cast<int64_t>(ws.l.size()) != g) ws.l.resize(static_cast<size_t>(g));
    }

    // Map linear item -> (z, kvh, local_chunk).
    parallel_for(total_slots, [&](int64_t item) {
        const int64_t chunk_global = item / nkv;
        const int64_t kvh = item % nkv;
        int64_t z = 0;
        while (z + 1 < n_q && chunk_global >= spans[static_cast<size_t>(z)].chunk_base +
                                                  spans[static_cast<size_t>(z)].n_chunks) {
            ++z;
        }
        const QuerySpan& sp = spans[static_cast<size_t>(z)];
        const int64_t local_c = chunk_global - sp.chunk_base;
        const int64_t c0 = sp.lo + local_c * kCpuChunk;
        const int64_t c1 = std::min(sp.hi, c0 + kCpuChunk);

        auto& ws = chunk_ws_[static_cast<size_t>(item)];
        std::fill(ws.m.begin(), ws.m.end(), -FLT_MAX);
        std::fill(ws.l.begin(), ws.l.end(), 0.0f);
        std::fill(ws.o.begin(), ws.o.end(), 0.0f);

        const float* q_grp = h_q + (z * nh + kvh * g) * hd;
        std::vector<float> k_buf(static_cast<size_t>(hd));
        std::vector<float> v_buf(static_cast<size_t>(hd));
        for (int64_t cell = c0; cell < c1; ++cell) {
            const int64_t row = ((cell / ps) * nkv + kvh) * ps + (cell % ps);
            decode_k_row(host, fmt, row, hd, lut, k_buf.data());
            decode_v_row(host, fmt, row, hd, lut, v_buf.data());
            accumulate_cell(q_grp, k_buf.data(), v_buf.data(), g, hd, scale, ws.o.data(), ws.m.data(), ws.l.data());
        }
    });

    // Deterministic ascending chunk reduction per (z, kvh).
    for (int64_t z = 0; z < n_q; ++z) {
        const QuerySpan& sp = spans[static_cast<size_t>(z)];
        if (sp.n_chunks == 0) continue;
        for (int64_t kvh = 0; kvh < nkv; ++kvh) {
            float* o_grp = out_o + (z * nh + kvh * g) * hd;
            float* m_grp = out_m + z * nh + kvh * g;
            float* l_grp = out_l + z * nh + kvh * g;
            for (int64_t hl = 0; hl < g; ++hl) {
                float M = -FLT_MAX;
                for (int64_t c = 0; c < sp.n_chunks; ++c) {
                    const auto& ws = chunk_ws_[static_cast<size_t>((sp.chunk_base + c) * nkv + kvh)];
                    M = std::fmax(M, ws.m[static_cast<size_t>(hl)]);
                }
                if (M == -FLT_MAX) continue;
                float L = 0.0f;
                float* oh = o_grp + hl * hd;
                for (int64_t c = 0; c < sp.n_chunks; ++c) {
                    const auto& ws = chunk_ws_[static_cast<size_t>((sp.chunk_base + c) * nkv + kvh)];
                    const float mc = ws.m[static_cast<size_t>(hl)];
                    if (mc == -FLT_MAX) continue;
                    const float w = std::exp(mc - M);
                    L = std::fma(ws.l[static_cast<size_t>(hl)], w, L);
                    const float* src = ws.o.data() + hl * hd;
                    for (int64_t d = 0; d < hd; ++d) oh[d] = std::fma(src[d], w, oh[d]);
                }
                m_grp[hl] = M;
                l_grp[hl] = L;
            }
        }
    }
}

bool KvSplitDecode::attend_dense(const float* q_dev, const strata::kernels::QsaAttnPools& pools,
                                 const int32_t* steps_dev, const int32_t* steps_host, int64_t max_cells,
                                 const strata::kernels::QsaShapes& s, float* scratch_dev, float* attn_dev,
                                 int64_t n_q, int64_t window, strata::gpu::Stream cs, std::string& err) {
    if (n_q <= 0) return true;
    if (!pools.host.present() || pools.resident <= 0) {
        strata::kernels::qsa_dense_attn_batch(q_dev, pools, steps_dev, max_cells, s, scratch_dev, attn_dev, n_q, cs,
                                              window);
        return true;
    }

    // Check whether any query overflows the VRAM ring.
    const int32_t* h_st = steps_host;
    if (h_st == nullptr) {
        if (!ensure_buffers(n_q, s.n_head, s.head_dim, 1, err)) return false;
        if (!strata::gpu::copy_async(h_steps_, steps_dev,
                                     static_cast<size_t>(n_q * strata::kernels::kStepCount) * sizeof(int32_t), cs) ||
            !strata::gpu::stream_sync(cs)) {
            err = std::string("kv_split_decode: reading step records: ") + strata::gpu::last_error();
            return false;
        }
        h_st = h_steps_;
    }

    int64_t host_cells = 0;
    for (int64_t z = 0; z < n_q; ++z) {
        const int64_t n_kv = h_st[z * strata::kernels::kStepCount + strata::kernels::kStepNKv];
        const int64_t lo = window > 0 ? std::max<int64_t>(0, n_kv - window) : 0;
        const int64_t hi = std::max<int64_t>(lo, n_kv - static_cast<int64_t>(pools.resident));
        host_cells += (hi - lo);
    }
    if (host_cells <= 0) {
        // Every visible cell fits in VRAM: pure GPU path with zero host round-trip.
        strata::kernels::qsa_dense_attn_batch(q_dev, pools, steps_dev, max_cells, s, scratch_dev, attn_dev, n_q, cs,
                                              window);
        return true;
    }

    if (!ensure_buffers(n_q, s.n_head, s.head_dim, 1, err)) return false;

    const size_t q_bytes = static_cast<size_t>(n_q * s.n_head * s.head_dim) * sizeof(float);
    const size_t ml_bytes = static_cast<size_t>(n_q * s.n_head) * sizeof(float);

    // 1. Download tiny Q vector asynchronously and record ev_q_ready_ before GPU VRAM partial launches.
    if (!strata::gpu::copy_async(h_q_, q_dev, q_bytes, cs) || !strata::gpu::event_record(ev_q_ready_, cs)) {
        err = std::string("kv_split_decode: Q download failed: ") + strata::gpu::last_error();
        return false;
    }

    // 2. Launch GPU VRAM-only partial attention over the trailing `vram_window` cells (zero PCIe KV traffic).
    const int64_t vram_window = window > 0 ? std::min<int64_t>(window, pools.resident) : pools.resident;
    strata::kernels::QsaAttnPools vram_pools = pools;
    vram_pools.vram_only = true;
    strata::kernels::qsa_dense_attn_partial_batch(q_dev, vram_pools, steps_dev, max_cells, s, scratch_dev, d_gpu_o_,
                                                  d_gpu_m_, d_gpu_l_, n_q, cs, vram_window);

    // 3. Wait ONLY for the tiny Q download while GPU runs VRAM partial attention, then run CPU parallel partial.
    if (!strata::gpu::event_sync(ev_q_ready_)) {
        err = std::string("kv_split_decode: Q ready sync failed: ") + strata::gpu::last_error();
        return false;
    }
    compute_cpu_partial(h_q_, pools.host, nullptr, h_st, 0, s, n_q, window, pools.resident, /*sparse=*/false, h_cpu_o_,
                        h_cpu_m_, h_cpu_l_);

    // 4. Upload CPU partial (o, m, l) and finalize exact log-sum-exp merge on GPU stream `cs`.
    if (!strata::gpu::copy_async(d_cpu_o_, h_cpu_o_, q_bytes, cs) ||
        !strata::gpu::copy_async(d_cpu_m_, h_cpu_m_, ml_bytes, cs) ||
        !strata::gpu::copy_async(d_cpu_l_, h_cpu_l_, ml_bytes, cs)) {
        err = std::string("kv_split_decode: CPU partial upload failed: ") + strata::gpu::last_error();
        return false;
    }
    strata::kernels::qsa_attn_partial_finalize(d_gpu_o_, d_gpu_m_, d_gpu_l_, d_cpu_o_, d_cpu_m_, d_cpu_l_, attn_dev,
                                               s.n_head, s.head_dim, n_q, cs);
    ++split_calls_;
    cpu_cells_total_ += static_cast<uint64_t>(host_cells);
    return true;
}

bool KvSplitDecode::attend_sparse(const float* q_dev, const strata::kernels::QsaAttnPools& pools,
                                  const int32_t* ids_dev, const int32_t* steps_dev, const int32_t* steps_host,
                                  int64_t cap, const strata::kernels::QsaShapes& s, float* scratch_dev,
                                  float* attn_dev, int64_t n_q, strata::gpu::Stream cs, std::string& err) {
    if (n_q <= 0) return true;
    if (!pools.host.present() || pools.resident <= 0 || ids_dev == nullptr) {
        strata::kernels::qsa_decode_attn_batch(q_dev, pools, ids_dev, steps_dev, cap, s, scratch_dev, attn_dev, n_q,
                                               cs);
        return true;
    }

    const int32_t* h_st = steps_host;
    if (h_st != nullptr) {
        bool any_over = false;
        for (int64_t z = 0; z < n_q; ++z) {
            if (h_st[z * strata::kernels::kStepCount + strata::kernels::kStepNKv] > pools.resident) {
                any_over = true;
                break;
            }
        }
        if (!any_over) {
            strata::kernels::qsa_decode_attn_batch(q_dev, pools, ids_dev, steps_dev, cap, s, scratch_dev, attn_dev, n_q,
                                                   cs);
            return true;
        }
    }

    if (!ensure_buffers(n_q, s.n_head, s.head_dim, cap, err)) return false;

    const size_t q_bytes = static_cast<size_t>(n_q * s.n_head * s.head_dim) * sizeof(float);
    const size_t ml_bytes = static_cast<size_t>(n_q * s.n_head) * sizeof(float);
    const size_t ids_bytes = static_cast<size_t>(n_q * cap) * sizeof(int32_t);
    const size_t step_bytes = static_cast<size_t>(n_q * strata::kernels::kStepCount) * sizeof(int32_t);

    // 1. Download Q, selected IDs, and steps (if needed) asynchronously before GPU partial attention.
    bool ok = strata::gpu::copy_async(h_q_, q_dev, q_bytes, cs) &&
              strata::gpu::copy_async(h_ids_, ids_dev, ids_bytes, cs);
    if (ok && h_st == nullptr) {
        ok = strata::gpu::copy_async(h_steps_, steps_dev, step_bytes, cs);
        h_st = h_steps_;
    }
    if (!ok || !strata::gpu::event_record(ev_q_ready_, cs)) {
        err = std::string("kv_split_decode: sparse Q/IDs download failed: ") + strata::gpu::last_error();
        return false;
    }

    // 2. Launch GPU VRAM-only partial attention (skips cells < n_kv - resident).
    strata::kernels::QsaAttnPools vram_pools = pools;
    vram_pools.sparse_host = true;
    vram_pools.vram_only = true;
    strata::kernels::qsa_decode_attn_partial_batch(q_dev, vram_pools, ids_dev, steps_dev, cap, s, scratch_dev, d_gpu_o_,
                                                   d_gpu_m_, d_gpu_l_, n_q, cs);

    // 3. Synchronize Q/IDs ready, compute CPU partial over host-only selected cells concurrently with GPU.
    if (!strata::gpu::event_sync(ev_q_ready_)) {
        err = std::string("kv_split_decode: sparse Q/IDs sync failed: ") + strata::gpu::last_error();
        return false;
    }
    int64_t host_cells = 0;
    for (int64_t z = 0; z < n_q; ++z) {
        const int32_t* st = h_st + z * strata::kernels::kStepCount;
        const int64_t cut = st[strata::kernels::kStepNKv] - static_cast<int64_t>(pools.resident);
        if (cut <= 0) continue;
        const int64_t nw = st[strata::kernels::kStepWidth];
        const int32_t* ids = h_ids_ + z * cap;
        for (int64_t i = 0; i < nw; ++i) host_cells += (ids[i] >= 0 && ids[i] < cut);
    }
    compute_cpu_partial(h_q_, pools.host, h_ids_, h_st, cap, s, n_q, 0, pools.resident, /*sparse=*/true, h_cpu_o_,
                        h_cpu_m_, h_cpu_l_);

    // 4. Upload CPU partial and merge with GPU partial via log-sum-exp finalize.
    if (!strata::gpu::copy_async(d_cpu_o_, h_cpu_o_, q_bytes, cs) ||
        !strata::gpu::copy_async(d_cpu_m_, h_cpu_m_, ml_bytes, cs) ||
        !strata::gpu::copy_async(d_cpu_l_, h_cpu_l_, ml_bytes, cs)) {
        err = std::string("kv_split_decode: sparse CPU partial upload failed: ") + strata::gpu::last_error();
        return false;
    }
    strata::kernels::qsa_attn_partial_finalize(d_gpu_o_, d_gpu_m_, d_gpu_l_, d_cpu_o_, d_cpu_m_, d_cpu_l_, attn_dev,
                                               s.n_head, s.head_dim, n_q, cs);
    ++split_calls_;
    cpu_cells_total_ += static_cast<uint64_t>(host_cells);
    return true;
}

}  // namespace strata::core
