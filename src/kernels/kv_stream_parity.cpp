// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 ruc1j
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/kernels/kv_stream_parity.cpp - KV streaming (kv_stream.hpp) against a fully resident pool (GPU, no model).
//
// Decodes a synthetic sequence twice: into a fully resident pool with the identity page table, and into a streamed
// layer (host copy + a small VRAM slot pool that must evict constantly). Every few cells a batch of 1-8 queries
// with selections shaped like the indexer's (whole 4-cell blocks, a partial threshold block, the tail block, half of
// them recent) is attended in both; `kv_stream_resolve` runs before the streamed attention. Checks:
//   1. the attention outputs are BITWISE equal (the streamed readers see exactly the resident values);
//   2. the residency map is consistent after every call (slot_block and page_table invert each other);
//   3. no call overflowed, and the hit/miss counters add up;
//   4. a ring (the MTP drafter's layout) restored from the host copy reads the same values as the resident pool.
// INT8, FP16, Q4_0 (PR #21) and hybrid K8V4 pools; K8V4's appends are the engine's folded calls (layer.cpp), its host
// copy written through kv_hybrid_k_half / kv_hybrid_v_half.
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"

#include "parity_device.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <random>
#include <set>
#include <vector>

namespace k = strata::kernels;

namespace {
int g_fail = 0;
template <typename T> T* dalloc(size_t n) {
    T* p = nullptr;
    p = static_cast<decltype(p)>(strata::parity::alloc_bytes(n * sizeof(T) + 64));
    { std::vector<unsigned char> z_(n * sizeof(T) + 64, (unsigned char) (0)); strata::parity::copy_bytes_in(p, z_.data(), n * sizeof(T) + 64); }
    return p;
}
template <typename T> T* halloc(size_t n) {   // host memory kernels address directly: host USM, one pointer
    void* h = strata::parity::alloc_host_bytes(n * sizeof(T) + 64);
    std::memset(h, 0, n * sizeof(T) + 64);
    return (T*) h;
}

struct Pools {   // one K/V pool set of `pages` pages
    k::KvHostPools p;   // reused as a plain pointer bundle
    void alloc(int64_t pages, const k::QsaShapes& s, int fmt, bool host) {
        const size_t rows = (size_t) pages * s.n_head_kv * s.page_size;
        if (fmt == k::kKvHybrid) {
            const size_t b = rows * k::kv_q4_bytes_per_head((int) s.head_dim);
            p.k_q = host ? halloc<int8_t>(rows * s.head_dim) : dalloc<int8_t>(rows * s.head_dim);
            p.k_scale = host ? halloc<uint16_t>(rows * 4) : dalloc<uint16_t>(rows * 4);
            p.v_q4 = host ? halloc<uint8_t>(b) : dalloc<uint8_t>(b);
        } else if (fmt == k::kKvQ4) {
            const size_t b = rows * k::kv_q4_bytes_per_head((int) s.head_dim);
            p.k_q4 = host ? halloc<uint8_t>(b) : dalloc<uint8_t>(b);
            p.v_q4 = host ? halloc<uint8_t>(b) : dalloc<uint8_t>(b);
        } else if (fmt == k::kKvInt8) {
            p.k_q = host ? halloc<int8_t>(rows * s.head_dim) : dalloc<int8_t>(rows * s.head_dim);
            p.v_q = host ? halloc<int8_t>(rows * s.head_dim) : dalloc<int8_t>(rows * s.head_dim);
            p.k_scale = host ? halloc<uint16_t>(rows * 4) : dalloc<uint16_t>(rows * 4);
            p.v_scale = host ? halloc<uint16_t>(rows * 4) : dalloc<uint16_t>(rows * 4);
        } else {
            p.k_pool = host ? halloc<uint16_t>(rows * s.head_dim) : dalloc<uint16_t>(rows * s.head_dim);
            p.v_pool = host ? halloc<uint16_t>(rows * s.head_dim) : dalloc<uint16_t>(rows * s.head_dim);
        }
    }
    k::QsaAttnPools attn(const int32_t* table) const {
        k::QsaAttnPools a;
        a.k_pool = p.k_pool; a.v_pool = p.v_pool; a.k_q = p.k_q; a.v_q = p.v_q; a.k_scale = p.k_scale;
        a.v_scale = p.v_scale; a.k_q4 = p.k_q4; a.v_q4 = p.v_q4; a.page_table = table;
        return a;
    }
};

void append(const Pools& pl, const int32_t* table, const int32_t* step, const float* kc, const float* vc,
            const k::QsaShapes& s, int fmt, const k::KvHostPools* host) {
    if (fmt == k::kKvHybrid) {   // exactly as qsa_layer: each half folded onto its own pool, host copy by halves
        const k::KvHostPools hk = host ? k::kv_hybrid_k_half(*host) : k::KvHostPools{},
                             hv = host ? k::kv_hybrid_v_half(*host) : k::KvHostPools{};
        k::kv_append_q8_step(pl.p.k_q, pl.p.k_q, pl.p.k_scale, pl.p.k_scale, table, step, kc, kc, s, nullptr,
                             host ? &hk : nullptr);
        k::kv_append_q4_step(pl.p.v_q4, pl.p.v_q4, table, step, vc, vc, s, nullptr, host ? &hv : nullptr);
    } else if (fmt == k::kKvQ4) k::kv_append_q4_step(pl.p.k_q4, pl.p.v_q4, table, step, kc, vc, s, nullptr, host);
    else if (fmt == k::kKvInt8) k::kv_append_q8_step(pl.p.k_q, pl.p.v_q, pl.p.k_scale, pl.p.v_scale, table, step, kc, vc, s, nullptr, host);
    else k::kv_append_step(pl.p.k_pool, pl.p.v_pool, table, step, kc, vc, s, nullptr, host);
}

// A selection like qsa_block_topk's: ascending cells, whole blocks, the tail block's cells, and one partial block.
std::vector<int32_t> selection(int64_t n_kv, int64_t width, std::mt19937& rng) {
    std::vector<int32_t> ids;
    if (n_kv <= width) {
        for (int64_t c = 0; c < n_kv; ++c) ids.push_back((int32_t) c);
        return ids;
    }
    const int64_t n_bid = n_kv / 4, tail = n_kv - n_bid * 4;
    std::set<int64_t> blocks;
    const int64_t want_full = (width - tail) / 4, part = (width - tail) % 4;
    std::uniform_int_distribution<int64_t> any(0, n_bid - 1), recent(std::max<int64_t>(0, n_bid - 2048), n_bid - 1);
    while ((int64_t) blocks.size() < want_full + (part ? 1 : 0)) blocks.insert(rng() % 2 ? recent(rng) : any(rng));
    int64_t partial_block = part ? *std::next(blocks.begin(), (long) (rng() % blocks.size())) : -1;
    for (int64_t b : blocks) {
        const int64_t take = b == partial_block ? part : 4;
        for (int64_t i = 0; i < take; ++i) ids.push_back((int32_t) (b * 4 + i));
    }
    for (int64_t c = n_bid * 4; c < n_kv; ++c) ids.push_back((int32_t) c);
    std::sort(ids.begin(), ids.end());
    return ids;
}

bool run(int fmt) {
    const char* name = fmt == k::kKvHybrid ? "k8v4" : fmt == k::kKvQ4 ? "q4_0" : fmt == k::kKvInt8 ? "int8" : "fp16";
    k::QsaShapes s = k::qsa_real_shapes();
    // must evict: slots < blocks.  The 4828 slots are 19312 cells; 24000 cells (6000 blocks) go past them and evict
    // (the misses are checked below), and each cell is an append and its copies, CTest's time
    const int64_t N = 24000, n_blocks = (N + 3) / 4, n_slots = 8 * 516 + 700;
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s), NQ = 8;
    const int64_t H = s.n_head_kv, D = s.head_dim, NH = s.n_head;
    std::mt19937 rng(7 + 4 * fmt);
    std::normal_distribution<float> nd(0.f, 1.f);

    Pools ref, slots, host;
    ref.alloc(n_blocks, s, fmt, false);
    slots.alloc(n_slots, s, fmt, false);
    host.alloc(n_blocks, s, fmt, true);
    int32_t* ident = dalloc<int32_t>(n_blocks);
    {
        std::vector<int32_t> t(n_blocks);
        for (int64_t i = 0; i < n_blocks; ++i) t[i] = (int32_t) i;
        strata::parity::copy_bytes_in(ident, t.data(), n_blocks * 4);
    }
    k::KvStreamMap m;
    m.page_table = dalloc<int32_t>(n_blocks);
    m.slot_block = dalloc<int32_t>(n_slots); m.slot_stamp = dalloc<int32_t>(n_slots); m.slot_ref = dalloc<int32_t>(n_slots);
    m.miss_block = dalloc<int32_t>(n_slots); m.miss_slot = dalloc<int32_t>(n_slots);
    m.ctl = dalloc<int32_t>(k::kKvCtlInts);
    m.n_blocks = n_blocks; m.n_slots = n_slots;
    k::kv_stream_reset(m, nullptr);

    float* kc = dalloc<float>(H * D);
    float* vc = dalloc<float>(H * D);
    int32_t* step = dalloc<int32_t>(k::kStepCount);
    int32_t* steps = dalloc<int32_t>(NQ * k::kStepCount);
    int32_t* ids = dalloc<int32_t>(NQ * cap);
    float* q = dalloc<float>(NQ * NH * D);
    const uint64_t scr = k::qsa_decode_attn_scratch_floats(cap, s);
    float* scratch = dalloc<float>(NQ * scr);
    float* out_ref = dalloc<float>(NQ * NH * D);
    float* out_str = dalloc<float>(NQ * NH * D);
    // XeStrata-890M: the merge launch with the gate and the q8_1 image as its tail (qsa_decode_attn_gate_q8_batch)
    // against the three launches it replaces
    const size_t xq_bytes = (size_t) NQ * NH * D / 32 * 36;
    float* q_full = dalloc<float>(NQ * NH * 2 * D);
    float* gated = dalloc<float>(NQ * NH * D);
    uint8_t* xq_ref = dalloc<uint8_t>(xq_bytes);
    uint8_t* xq_one = dalloc<uint8_t>(xq_bytes);
    std::vector<float> hqf((size_t) NQ * NH * 2 * D);
    std::vector<uint8_t> xa(xq_bytes), xb(xq_bytes);
    std::vector<float> hk(H * D), hv(H * D), hq(NQ * NH * D), a((size_t) NQ * NH * D), b2((size_t) NQ * NH * D);
    std::vector<int32_t> pt(n_blocks), sb(n_slots);

    int batches = 0, bad = 0;
    for (int64_t pos = 0; pos < N; ++pos) {
        for (auto& x : hk) x = nd(rng) * ((pos % 17 == 0) ? 30.f : 1.f);
        for (auto& x : hv) x = nd(rng);
        const int32_t st[4] = {(int32_t) pos, (int32_t) (pos + 1), (int32_t) ((pos + 1) / 4), 0};
        strata::parity::copy_bytes_in(kc, hk.data(), hk.size() * 4);
        strata::parity::copy_bytes_in(vc, hv.data(), hv.size() * 4);
        strata::parity::copy_bytes_in(step, st, sizeof(st));
        append(ref, ident, step, kc, vc, s, fmt, nullptr);
        append(slots, m.page_table, step, kc, vc, s, fmt, &host.p);
        if (pos % 131 != 130 && pos != N - 1) continue;
        // a batch: n_q queries at the last n_q positions (as a verify window), each with its own selection
        const int n_q = 1 + (int) (rng() % NQ);
        std::vector<int32_t> hids((size_t) NQ * cap, 0), hst(NQ * 4, 0);
        for (int t = 0; t < n_q; ++t) {
            const int64_t p = std::max<int64_t>(0, pos - (n_q - 1 - t)), n_kv = p + 1;
            const int64_t width = std::min<int64_t>(n_kv, cap);
            const std::vector<int32_t> sel = selection(n_kv, width, rng);
            if ((int64_t) sel.size() != width) { std::fprintf(stderr, "selection size %zu != %lld\n", sel.size(), (long long) width); return false; }
            std::copy(sel.begin(), sel.end(), hids.begin() + (ptrdiff_t) ((size_t) t * cap));
            hst[t * 4 + 0] = (int32_t) p; hst[t * 4 + 1] = (int32_t) n_kv; hst[t * 4 + 2] = (int32_t) (n_kv / 4);
            hst[t * 4 + 3] = (int32_t) width;
        }
        for (auto& x : hq) x = nd(rng);
        strata::parity::copy_bytes_in(ids, hids.data(), hids.size() * 4);
        strata::parity::copy_bytes_in(steps, hst.data(), hst.size() * 4);
        strata::parity::copy_bytes_in(q, hq.data(), hq.size() * 4);
        k::qsa_decode_attn_batch(q, ref.attn(ident), ids, steps, cap, s, scratch, out_ref, n_q, nullptr);
        k::kv_stream_resolve(m, slots.attn(m.page_table), host.p, fmt, ids, steps, n_q, cap, s, nullptr);
        k::qsa_decode_attn_batch(q, slots.attn(m.page_table), ids, steps, cap, s, scratch, out_str, n_q, nullptr);
        strata::parity::sync();
        strata::parity::copy_bytes_out(a.data(), out_ref, (size_t) n_q * NH * D * 4);
        strata::parity::copy_bytes_out(b2.data(), out_str, (size_t) n_q * NH * D * 4);
        if (std::memcmp(a.data(), b2.data(), (size_t) n_q * NH * D * 4) != 0) {
            if (bad++ < 5) std::fprintf(stderr, "  %s pos %lld n_q %d: streamed attention differs\n", name, (long long) pos, n_q);
        }
        // the gate and the q8_1 image: three launches against the one
        {
            for (auto& x : hqf) x = 2.0f * nd(rng);
            const size_t nb = (size_t) n_q * NH * D / 32 * 36;
            const std::vector<uint8_t> junk(xq_bytes, 0x5A);
            strata::parity::copy_bytes_in(q_full, hqf.data(), hqf.size() * 4);
            strata::parity::copy_bytes_in(xq_ref, junk.data(), xq_bytes);
            strata::parity::copy_bytes_in(xq_one, junk.data(), xq_bytes);
            void* st = strata::parity::stream();
            k::native_qsa_gate_apply(out_ref, q_full, gated, (int) (n_q * NH), (int) D, st);
            k::quantize_q8_1(gated, xq_ref, (int) (NH * D), n_q, k::Q81Rule::Decode, st);
            k::qsa_decode_attn_gate_q8_batch(q, ref.attn(ident), ids, steps, cap, s, scratch, q_full, xq_one, n_q, st);
            strata::parity::sync();
            strata::parity::copy_bytes_out(xa.data(), xq_ref, nb);
            strata::parity::copy_bytes_out(xb.data(), xq_one, nb);
            if (std::memcmp(xa.data(), xb.data(), nb) != 0) {
                if (bad++ < 5)
                    std::fprintf(stderr, "  %s pos %lld n_q %d: the merge launch's gated q8_1 image differs from the three "
                                         "launches'\n", name, (long long) pos, n_q);
            }
        }
        // the map inverts itself
        strata::parity::copy_bytes_out(pt.data(), m.page_table, n_blocks * 4);
        strata::parity::copy_bytes_out(sb.data(), m.slot_block, n_slots * 4);
        for (int64_t bk = 0; bk < n_blocks; ++bk) {
            if (pt[bk] < -1 || pt[bk] >= n_slots || (pt[bk] >= 0 && sb[pt[bk]] != bk)) {
                if (bad++ < 5) std::fprintf(stderr, "  map broken at block %lld (table %d)\n", (long long) bk, pt[bk]);
                break;
            }
        }
        for (int64_t sl = 0; sl < n_slots; ++sl)
            if (sb[sl] >= 0 && pt[sb[sl]] != sl) { if (bad++ < 5) std::fprintf(stderr, "  slot %lld not in the table\n", (long long) sl); break; }
        ++batches;
    }
    const k::KvStreamCounters c = k::kv_stream_counters(m);
    std::printf("  %s: %d batches, %llu block lookups, %llu misses (%.1f%% hit), overflow %d, %d failures\n",
                name, batches, (unsigned long long) c.lookups, (unsigned long long) c.misses,
                c.lookups ? 100.0 * (double) (c.lookups - c.misses) / (double) c.lookups : 0.0, (int) c.overflow, bad);
    if (c.overflow || c.calls != (uint64_t) batches || c.misses == 0 || c.misses >= c.lookups) ++bad;

    // 4. a ring over the same host copy: blocks [b1 - R, b1) restored, read through `b % R`
    {
        const int64_t R = 1500, b1 = n_blocks, b0 = b1 - R;
        Pools ring;
        ring.alloc(R, s, fmt, false);
        int32_t* rt = dalloc<int32_t>(n_blocks);
        k::kv_ring_table(rt, n_blocks, R, nullptr);
        k::kv_ring_restore(ring.attn(rt), host.p, fmt, b0, b1, R, s, nullptr);
        const int64_t width = cap;
        std::vector<int32_t> hids((size_t) cap), hst = {(int32_t) (N - 1), (int32_t) N, (int32_t) (N / 4), (int32_t) width};
        for (int64_t i = 0; i < width; ++i) hids[i] = (int32_t) (N - width + i);   // the window's last cells
        strata::parity::copy_bytes_in(ids, hids.data(), hids.size() * 4);
        strata::parity::copy_bytes_in(steps, hst.data(), 16);
        k::qsa_decode_attn_batch(q, ref.attn(ident), ids, steps, cap, s, scratch, out_ref, 1, nullptr);
        k::qsa_decode_attn_batch(q, ring.attn(rt), ids, steps, cap, s, scratch, out_str, 1, nullptr);
        strata::parity::sync();
        strata::parity::copy_bytes_out(a.data(), out_ref, (size_t) NH * D * 4);
        strata::parity::copy_bytes_out(b2.data(), out_str, (size_t) NH * D * 4);
        const bool ok = std::memcmp(a.data(), b2.data(), (size_t) NH * D * 4) == 0;
        std::printf("  %s ring restore: %s\n", name, ok ? "identical" : "DIFFERS");
        if (!ok) ++bad;
    }
    return bad == 0;
}

// The plain engine's streamed dense attention (--kv-resident): the last R cells a layer in a VRAM ring, the older
// cells read from the host copy over PCIe (qsa_dense_attn's host path), against a fully resident identity pool.
// Every cell is read each token (no selection), so the ring needs no resolve: the kernel reads a cell below
// n_kv - R from the host, the rest through the ring table. Bitwise equal outputs, every KV format.
bool run_dense(int fmt) {
    const char* name = fmt == k::kKvHybrid ? "k8v4" : fmt == k::kKvQ4 ? "q4_0" : fmt == k::kKvInt8 ? "int8" : "fp16";
    k::QsaShapes s = k::qsa_real_shapes();
    s.n_head = 16; s.n_head_kv = 2;   // Ornith-1.5's full attention (8 query heads a KV head), a dense shape
    const int64_t N = 20000, ps = s.page_size, n_blocks = (N + ps - 1) / ps;
    const int64_t R = 4096, max_t = 16, ring_slots = (R + max_t + ps - 1) / ps;   // the ring holds R + a window
    const int64_t H = s.n_head_kv, D = s.head_dim, NH = s.n_head, NQ = 8;
    std::mt19937 rng(11 + 4 * fmt);
    std::normal_distribution<float> nd(0.f, 1.f);

    Pools ref, ring, host;
    ref.alloc(n_blocks, s, fmt, false);
    ring.alloc(ring_slots, s, fmt, false);
    host.alloc(n_blocks, s, fmt, true);
    int32_t* ident = dalloc<int32_t>(n_blocks);
    {
        std::vector<int32_t> t(n_blocks);
        for (int64_t i = 0; i < n_blocks; ++i) t[i] = (int32_t) i;
        strata::parity::copy_bytes_in(ident, t.data(), n_blocks * 4);
    }
    int32_t* rt = dalloc<int32_t>(n_blocks);
    k::kv_ring_table(rt, n_blocks, ring_slots, nullptr);

    float* kc = dalloc<float>(H * D);
    float* vc = dalloc<float>(H * D);
    int32_t* step = dalloc<int32_t>(k::kStepCount);
    int32_t* steps = dalloc<int32_t>(NQ * k::kStepCount);
    float* q = dalloc<float>(NQ * NH * D);
    const uint64_t scr = k::qsa_decode_attn_scratch_floats(N, s);
    float* scratch = dalloc<float>(NQ * scr);
    float* out_ref = dalloc<float>(NQ * NH * D);
    float* out_str = dalloc<float>(NQ * NH * D);
    std::vector<float> hk(H * D), hv(H * D), hq(NQ * NH * D), a((size_t) NQ * NH * D), b2((size_t) NQ * NH * D);

    int checks = 0, bad = 0;
    for (int64_t pos = 0; pos < N; ++pos) {
        for (auto& x : hk) x = nd(rng) * ((pos % 17 == 0) ? 30.f : 1.f);
        for (auto& x : hv) x = nd(rng);
        const int32_t st[4] = {(int32_t) pos, (int32_t) (pos + 1), (int32_t) ((pos + 1) / ps), 0};
        strata::parity::copy_bytes_in(kc, hk.data(), hk.size() * 4);
        strata::parity::copy_bytes_in(vc, hv.data(), hv.size() * 4);
        strata::parity::copy_bytes_in(step, st, sizeof(st));
        append(ref, ident, step, kc, vc, s, fmt, nullptr);
        append(ring, rt, step, kc, vc, s, fmt, &host.p);
        if (pos % 997 != 996 && pos != N - 1) continue;
        const int n_q = 1 + (int) (rng() % NQ);   // a window's rows at the last n_q positions
        std::vector<int32_t> hst(NQ * 4, 0);
        for (int t = 0; t < n_q; ++t) {
            const int64_t p = std::max<int64_t>(0, pos - (n_q - 1 - t));
            hst[t * 4 + 0] = (int32_t) p; hst[t * 4 + 1] = (int32_t) (p + 1);
            hst[t * 4 + 2] = (int32_t) ((p + 1) / ps); hst[t * 4 + 3] = 0;
        }
        for (auto& x : hq) x = nd(rng);
        strata::parity::copy_bytes_in(steps, hst.data(), hst.size() * 4);
        strata::parity::copy_bytes_in(q, hq.data(), hq.size() * 4);
        k::QsaAttnPools sp = ring.attn(rt);
        sp.host = host.p; sp.resident = (int32_t) R;
        k::qsa_dense_attn_batch(q, ref.attn(ident), steps, N, s, scratch, out_ref, n_q, nullptr, 0);
        k::qsa_dense_attn_batch(q, sp, steps, N, s, scratch, out_str, n_q, nullptr, 0);
        strata::parity::sync();
        strata::parity::copy_bytes_out(a.data(), out_ref, (size_t) n_q * NH * D * 4);
        strata::parity::copy_bytes_out(b2.data(), out_str, (size_t) n_q * NH * D * 4);
        if (std::memcmp(a.data(), b2.data(), (size_t) n_q * NH * D * 4) != 0) {
            if (bad++ < 5) std::fprintf(stderr, "  %s dense pos %lld n_q %d: streamed attention differs\n",
                                        name, (long long) pos, n_q);
        }
        // Sparse selections in the plain engine read old cells from the host and the recent cells from the ring.
        constexpr int CAP = 256;
        std::vector<int32_t> selected((size_t) n_q * CAP);
        for (int t = 0; t < n_q; ++t) {
            const int cells = hst[t * 4 + 1], width = std::min(cells, CAP);
            hst[t * 4 + 3] = width;
            for (int j = 0; j < width; ++j)
                selected[(size_t) t * CAP + j] = width == 1 ? 0 : (int32_t) ((int64_t) j * (cells - 1) / (width - 1));
        }
        int32_t* dids = dalloc<int32_t>((size_t) n_q * CAP);
        strata::parity::copy_bytes_in(dids, selected.data(), selected.size() * 4);
        strata::parity::copy_bytes_in(steps, hst.data(), hst.size() * 4);
        sp.sparse_host = true;
        k::qsa_decode_attn_batch(q, ref.attn(ident), dids, steps, CAP, s, scratch, out_ref, n_q, nullptr);
        k::qsa_decode_attn_batch(q, sp, dids, steps, CAP, s, scratch, out_str, n_q, nullptr);
        strata::parity::sync();
        strata::parity::copy_bytes_out(a.data(), out_ref, (size_t) n_q * NH * D * 4);
        strata::parity::copy_bytes_out(b2.data(), out_str, (size_t) n_q * NH * D * 4);
        if (std::memcmp(a.data(), b2.data(), (size_t) n_q * NH * D * 4) != 0) {
            if (bad++ < 5) std::fprintf(stderr, "  %s sparse pos %lld n_q %d: streamed attention differs\n",
                                        name, (long long) pos, n_q);
        }
        ++checks;
    }
    std::printf("  %s dense and sparse: %d windows, %d failures\n", name, checks, bad);
    return bad == 0;
}
}  // namespace

int main() try {
    // one KV-head group for both the resident and the streamed call (the streamed kernel forces it): the same head
    // grouping and cells-a-step form, so the comparison is the host read alone, not a different reduction order
#if defined(_WIN32)
    _putenv_s("XESTRATA_QSA_SPLIT", "1");
#else
    setenv("XESTRATA_QSA_SPLIT", "1", 1);
#endif
    std::printf("kv_stream_parity: streamed vs resident KV, bitwise\n");
    const bool a = run(k::kKvInt8), b = run(k::kKvF16), c = run(k::kKvQ4), d = run(k::kKvHybrid);
    if (!a || !b || !c || !d) ++g_fail;
    const bool e = run_dense(k::kKvInt8), f = run_dense(k::kKvF16), g = run_dense(k::kKvQ4), h = run_dense(k::kKvHybrid);
    if (!e || !f || !g || !h) ++g_fail;
    std::printf(g_fail ? "FAIL\n" : "PASS\n");
    return g_fail ? 1 : 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "kv_stream_parity: %s\n", e.what());
    return 1;
}
