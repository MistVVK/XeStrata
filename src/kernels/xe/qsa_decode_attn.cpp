// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 ruc1j
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/kernels/xe/qsa_decode_attn.cpp - the Xe port of Strata's src/kernels/cuda/qsa_decode_attn.cu (see the header): split-K
// decode attention over the selected cells for fp16, INT8 and Q4_0 KV, then a merge of the chunk partials.
//
// The head size HD and the query heads per KV head G are template parameters: (256, 12) is Qwen3.8's QSA, (256, 8)
// Ornith-1.5's, (256, 6) Qwen3.8-27B's QSA and full attention, (256, 4) Qwen3.5-9B's, (128, 10) llm-jp-4.1's and
// (128, 6), (128, 16) and (128, 8) PLaMo 3 Translate's (2B, 0.8B and 8B)
// full attention, which read EVERY cell (`qsa_dense_attn_*`: no selection, cell c of the cache for slot c), or with a
// window the last `window` cells only (cell lo + c for slot c, lo = max(0, n_kv - window): PLaMo 3's sliding-window
// layers).  A work-group has HD work-items, one per dimension in the value loop; a lane holds HD/32 dimensions in the
// score loop.  For (256, 12) every expression is the one this file had with HD and G fixed.
//
// A warp is a sub-group of 32.  CUDA used the __expf intrinsic here; this uses sycl::native::exp.  Explicit fmaf calls
// stay fused (sycl::fma), and the library's -ffp-contract=off leaves every other multiply-add as written.
#include "qsa_decode_attn_parts.hpp"
#define STRATA_DEVICE_ARCH_TAG_TU xe_qsa_decode_attn
#include "strata/kernels/device_arch_tag.hpp"
// The kernels and their launches are qsa_decode_attn_parts.hpp's, run_shape's instantiations split over
// qsa_decode_attn_part1..3.cpp (STRATA_QSA_SHAPES_<n>); this source keeps the forms' choice and timing and the entry
// points.

namespace strata::kernels {
namespace {
// `f` with G / split heads a work-group: the instantiations the splits take (a split to another count is not run)
template <int HD>
bool with_split(int heads_per_group, auto&& f) {
    switch (heads_per_group) {
    case 16: if constexpr (HD == 128) { f.template operator()<16>(); return true; } return false;
    case 12: if constexpr (HD == 256) { f.template operator()<12>(); return true; } return false;
    case 10: if constexpr (HD == 128) { f.template operator()<10>(); return true; } return false;
    case 8: f.template operator()<8>(); return true;
    case 6: f.template operator()<6>(); return true;
    case 4: f.template operator()<4>(); return true;
    case 3: f.template operator()<3>(); return true;
    case 2: f.template operator()<2>(); return true;
    case 1: f.template operator()<1>(); return true;
    default: return false;
    }
}

template <int HD, int G>
void run_form(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
              const QsaShapes& s, float* scratch, float* attn, size_t n_q, long long stride, void* stream, int window,
              const QsaAttnPoolsRows& rows = {}, float* out_m = nullptr, float* out_l = nullptr,
              const float* q_full = nullptr, uint8_t* xq = nullptr) {
    const Form f = form_of<HD, G>(queue_for(stream));
    // Multi-query dense windows (n_q > 1, no selection, single pool) and non-MMA FP16/INT8 QSA selection batches
    // (n_q >= 4, no tree mask, single pool) share KV reads across queries in launch_chunk_mq* without splitting a KV
    // head across work-groups (splitting multiplies KV DRAM traffic when queries already fill the device).  Keep an
    // explicit XESTRATA_QSA_SPLIT override for A/B tests.
    constexpr bool kMqShape = (HD == 256 && (G == 12 || G == 8 || G == 6 || G == 4)) ||
                              (HD == 128 && (G == 16 || G == 10 || G == 8 || G == 6));
    const int kv_mode = kv_mode_of(pools);
    // For sparse i4r selection (ids != nullptr, kv_mode == 5), queries in a speculative window pick mostly distinct
    // blocks so ChunkMqDp4aKernel's is_shared check fails and degrades to 4x serial passes; keep parallel launch_chunk
    // with no_split_sel=1 for sparse i4r.
    const bool use_mq_sel = kMqShape && ids != nullptr && rows.n == 0 && pools.tree_mask == nullptr &&
                            window == 0 && (n_q >= 4 && (kv_mode == 0 || kv_mode == 1)) &&
                            !qsa_xe::nv_mma_attn_ok(queue_for(stream));
    // Selected multi-query windows (n_q >= 2, cap >= 512) already saturate all CUs across (n_q, n_kv, chunks),
    // so splitting each KV head across multiple WGs only doubles KV DRAM traffic for compressed KV modes.
    const bool no_split_sel =
        n_q >= 2 && ids != nullptr && rows.n == 0 && cap >= 512 && (kv_mode >= 2 && kv_mode <= 5);
    const int eff_split = (((n_q > 1 && ids == nullptr && rows.n == 0) || use_mq_sel || no_split_sel) &&
                           strata::env_get("QSA_SPLIT") == nullptr)
                              ? 1 : f.split;
    // streamed dense attention reads the host copy with the SAME form as a resident layer (the split, the cells a
    // step, the chunk size): the chunk distribution sets the online-softmax folding order, so a different form would
    // change the answer's bits. A split > 1 reads each host cell once per group (the traffic the form costs); the
    // long contexts streaming engages usually time split 1.
    const bool ok = with_split<HD>(G / eff_split, [&]<int GS>() {
        qsa_xe::shape<HD, GS>(q, pools, ids, steps, cap, s, scratch, attn, n_q, stride, stream, window, f.nc, eff_split,
                              f.min_chunk, rows, out_m, out_l, q_full, xq);
    });
    if (!ok) qsa_xe::shape<HD, G>(q, pools, ids, steps, cap, s, scratch, attn, n_q, stride, stream, window, f.nc, 1,
                                  CHUNK, rows, out_m, out_l, q_full, xq);
}

// The shapes this file is built for: (head_dim, query heads per KV head).  A model with another shape needs its line
// here; the kernels' local arrays are sized by G and HD.
bool shape_ok(const QsaShapes& s) {
    if (s.n_head_kv <= 0 || s.n_head % s.n_head_kv) return false;
    const int64_t g = s.n_head / s.n_head_kv;
    return (s.head_dim == 256 && (g == 12 || g == 8 || g == 6 || g == 4)) ||
           (s.head_dim == 128 && (g == 10 || g == 6 || g == 16 || g == 8 || g == 4 || g == 1));
}

// `f` on the shape's (head_dim, query heads per KV head)
bool with_shape(const QsaShapes& s, auto&& f) {
    const int64_t g = s.n_head / s.n_head_kv;
    if (s.head_dim == 256 && g == 12) f.template operator()<256, 12>();
    else if (s.head_dim == 256 && g == 8) f.template operator()<256, 8>();
    else if (s.head_dim == 256 && g == 6) f.template operator()<256, 6>();
    else if (s.head_dim == 256 && g == 4) f.template operator()<256, 4>();
    else if (g == 6) f.template operator()<128, 6>();
    else if (g == 16) f.template operator()<128, 16>();
    else if (g == 8) f.template operator()<128, 8>();
    else if (g == 10) f.template operator()<128, 10>();
    else if (g == 4) f.template operator()<128, 4>();
    else if (g == 1) f.template operator()<128, 1>();
    else return false;
    return true;
}

void run(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
         const QsaShapes& s, float* scratch, float* attn, size_t n_q, long long stride, void* stream, int window = 0,
         const QsaAttnPoolsRows& rows = {}, float* out_m = nullptr, float* out_l = nullptr,
         const float* q_full = nullptr, uint8_t* xq = nullptr) {
    with_shape(s, [&]<int HD, int G>() {
        run_form<HD, G>(q, pools, ids, steps, cap, s, scratch, attn, n_q, stride, stream, window, rows, out_m, out_l,
                        q_full, xq);
    });
}

// The timing's dummy cache of `cells` cells (as the engine runs it: 16 launches with their merge in a graph, replayed
// 5 times, the first a warm-up, the fastest kept): microseconds a launch with GS heads a group, the KV heads split
// `split` ways, NC `nc`; -1 when the buffers cannot be had
template <int HD, int GS>
double time_form(void* stream, const QsaShapes& s, int64_t cells, int nc, int split) {
    sycl::queue& q = queue_for(stream);
    const int64_t ps = s.page_size, pages = (cells + ps - 1) / ps;
    cells = pages * ps;
    const size_t pool = (size_t) (pages * s.n_head_kv * ps * HD), heads = (size_t) s.n_head * HD;
    const uint64_t n_scratch = qsa_decode_attn_scratch_floats(cells, s);
    uint16_t* k = sycl::malloc_device<uint16_t>(pool, q);
    uint16_t* v = sycl::malloc_device<uint16_t>(pool, q);
    int32_t* table = sycl::malloc_device<int32_t>((size_t) pages, q);
    int32_t* step = sycl::malloc_device<int32_t>(kStepCount, q);
    float* qv = sycl::malloc_device<float>(heads, q);
    float* scratch = sycl::malloc_device<float>(n_scratch, q);
    float* attn = sycl::malloc_device<float>(heads, q);
    const auto release = [&] {
        for (void* x : {(void*) k, (void*) v, (void*) table, (void*) step, (void*) qv, (void*) scratch, (void*) attn})
            sycl::free(x, q);
    };
    if (!k || !v || !table || !step || !qv || !scratch || !attn) {
        release();
        return -1.0;
    }
    std::vector<int32_t> pt((size_t) pages);
    for (int64_t i = 0; i < pages; ++i) pt[(size_t) i] = (int32_t) i;
    int32_t hs[kStepCount];
    qsa_step_fill(hs, cells - 1, s);
    q.fill(k, (uint16_t) 0x2c00, pool);   // 0.0625: moderate scores
    q.fill(v, (uint16_t) 0x2c00, pool);
    q.fill(qv, 0.01f, heads);
    q.memcpy(table, pt.data(), pt.size() * sizeof(int32_t));
    q.memcpy(step, hs, sizeof(hs)).wait();
    QsaAttnPools pools;
    pools.k_pool = k;
    pools.v_pool = v;
    pools.page_table = table;
    namespace sx = sycl::ext::oneapi::experimental;
    sx::command_graph<sx::graph_state::modifiable> graph(q.get_context(), q.get_device());
    graph.begin_recording(q);
    for (int i = 0; i < 16; ++i)
        qsa_xe::shape<HD, GS>(qv, pools, nullptr, step, cells, s, scratch, attn, 1, 0, stream, 0, nc, split, CHUNK, {},
                              nullptr, nullptr, nullptr, nullptr);
    graph.end_recording(q);
    auto exec = graph.finalize();
    double best = 0.0;
    for (int round = 0; round < 5; ++round) {
        const auto t0 = std::chrono::steady_clock::now();
        q.ext_oneapi_graph(exec);
        q.wait();
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        if (round > 0 && (best == 0.0 || us < best)) best = us;
    }
    release();
    return best / 16;
}

// NC timed at `cells` (its old point) without a split.  The split is the least that puts 8 work-groups on a short
// context's cells (a KV head's heads split `split` ways, n_kv * split groups), keeping 3 heads or more a group (each
// group reads the KV head's cells again), else the most that keeps them; among those with an instantiation.  Timed
// alone (16 launches in a graph) the splits came out slower than one group a KV head for PLaMo 3 Translate 2B (6 heads
// a KV head, 4 KV heads), where its decode ran faster split 2 ways (B70 196 -> 203 tok/s after 64 cells, 178 -> 186
// after 12K; RTX 4070 213 -> 216, 194 -> 197); the 0.8B (16 heads, 1 KV head) 4 ways (B70 456 -> 504 after 64 cells,
// 404 -> 451 after 12K); Qwen3.5-0.8B and 2B (4 heads of 256 a KV head) split 4 ways decoded 5% slower after 8K cells
// on the B70 and the RTX 4070 (one head a group), and keep one group a KV head (2026-11-09).
int split_for(int g, int64_t n_kv, int hd) {
    int pick = 1;
    for (int split = 2; split <= g && n_kv * pick < 8; ++split) {
        const int gs = g / split;
        const bool inst = gs == 8 || gs == 4 || (hd == 128 && (gs == 16 || gs == 10 || gs == 6 || gs == 3)) ||
                          (hd == 256 && (gs == 12 || gs == 6 || gs == 3));
        if (g % split == 0 && gs >= 3 && inst) pick = split;
    }
    return pick;
}

template <int HD, int G>
Form time_forms(void* stream, const QsaShapes& s, int64_t cells, bool& measured) {
    Form f;
    const int ncs[3] = {2, 4, 8};
    double t[3];
    int pick = 0;
    for (int i = 0; i < 3; ++i) {
        t[i] = time_form<HD, G>(stream, s, cells, ncs[i], 1);
        if (t[i] >= 0.0 && (t[pick] < 0.0 || t[i] < t[pick])) pick = i;
    }
    measured = t[pick] >= 0.0;
    f.nc = measured ? ncs[pick] : 2;
    f.split = split_for(G, s.n_head_kv, HD);
    std::fprintf(stderr, "xestrata: the decode attention (%lld/%lld heads of %d) takes %d cells a step (timed at %lld "
                         "cells: 2: %.0f us, 4: %.0f, 8: %.0f) and splits a KV head's heads %d ways\n",
                 (long long) s.n_head, (long long) s.n_head_kv, HD, f.nc, (long long) cells, t[0], t[1], t[2], f.split);
    return f;
}


bool pools_ok(const QsaAttnPools& pools) {
    const int kv_mode = kv_mode_of(pools);
    return kv_mode == 5 ? pools.v_i4r != nullptr && kv_i4r_bits_ok(pools.i4r_bits)
         : kv_mode == 4 ? pools.v_tc != nullptr && (pools.tc_bits == 4 || pools.tc_bits == 5)
         : kv_mode == 3 ? pools.k_scale != nullptr
         : kv_mode == 2 ? pools.v_q4 != nullptr
         : kv_mode == 1 ? (pools.v_q && pools.k_scale && pools.v_scale) : (pools.k_pool && pools.v_pool);
}

std::string shape_name(const QsaShapes& s) {
    return std::to_string(s.n_head) + "/" + std::to_string(s.n_head_kv) + " heads of " + std::to_string(s.head_dim);
}

}  // namespace

void qsa_decode_attn_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream) {
    if (n_q <= 0) return;
    if (!shape_ok(s) || cap <= 0 || !scratch || !ids || !steps || !pools.page_table || n_q > 65535)
        throw core::DeviceError("qsa_decode_attn_batch: unsupported geometry (" + shape_name(s) + ") or missing buffers");
    // per query: [acc: n_chunks*n_head*HD][m: n_chunks*n_head][l: n_chunks*n_head], all offsets from one stride
    run(q, pools, ids, steps, cap, s, scratch, attn, (size_t) n_q, (long long) qsa_decode_attn_scratch_floats(cap, s), stream);
}

void qsa_decode_attn_gate_q8_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                                   int64_t cap, const QsaShapes& s, float* scratch, const float* q_full, void* xq,
                                   int64_t n_q, void* stream) {
    if (n_q <= 0) return;
    if (!shape_ok(s) || cap <= 0 || !scratch || !ids || !steps || !pools.page_table || n_q > 65535 || !q_full || !xq)
        throw core::DeviceError("qsa_decode_attn_gate_q8_batch: unsupported geometry (" + shape_name(s) +
                                ") or missing buffers");
    run(q, pools, ids, steps, cap, s, scratch, nullptr, (size_t) n_q, (long long) qsa_decode_attn_scratch_floats(cap, s),
        stream, 0, {}, nullptr, nullptr, q_full, static_cast<uint8_t*>(xq));
}

void qsa_decode_attn_batch_rows(const float* q, const QsaAttnPoolsRows& rows, const int32_t* ids, const int32_t* steps,
                                int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream) {
    if (n_q <= 0) return;
    if (!shape_ok(s) || cap <= 0 || !scratch || !ids || !steps || rows.n != n_q || n_q > kQsaRowsMax ||
        rows.p[0].page_table == nullptr)
        throw core::DeviceError("qsa_decode_attn_batch_rows: unsupported geometry (" + shape_name(s) + ") or missing buffers");
    const int mode = kv_mode_of(rows.p[0]);
    for (int z = 1; z < rows.n; ++z)
        if (kv_mode_of(rows.p[z]) != mode || rows.p[z].page_table == nullptr)
            throw core::DeviceError("qsa_decode_attn_batch_rows: the rows' pools differ in format");
    run(q, rows.p[0], ids, steps, cap, s, scratch, attn, (size_t) n_q, (long long) qsa_decode_attn_scratch_floats(cap, s),
        stream, 0, rows);
}

uint64_t qsa_decode_attn_scratch_floats(int64_t cap, const QsaShapes& s) {
    const int64_t chunks = (cap + CHUNK - 1) / CHUNK;
    return (uint64_t) chunks * (uint64_t) s.n_head * (uint64_t) (s.head_dim + 2) + 64;
}

void qsa_decode_attn_step(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* step,
                          int64_t cap, const QsaShapes& s, float* scratch, float* attn, void* stream) {
    if (!shape_ok(s) || cap <= 0 || !scratch || !ids || !step || !pools.page_table)
        throw core::DeviceError("qsa_decode_attn: unsupported geometry (" + shape_name(s) + ") or missing buffers");
    if (!pools_ok(pools)) throw core::DeviceError("qsa_decode_attn: incomplete KV pools");
    run(q, pools, ids, step, cap, s, scratch, attn, 1, 0, stream);
}

void qsa_dense_attn_step(const float* q, const QsaAttnPools& pools, const int32_t* step, int64_t max_cells,
                         const QsaShapes& s, float* scratch, float* attn, void* stream, int64_t window) {
    if (!shape_ok(s) || max_cells <= 0 || !scratch || !step || !pools.page_table)
        throw core::DeviceError("qsa_dense_attn: unsupported geometry (" + shape_name(s) + ") or missing buffers");
    if (!pools_ok(pools)) throw core::DeviceError("qsa_dense_attn: incomplete KV pools");
    run(q, pools, nullptr, step, max_cells, s, scratch, attn, 1, 0, stream, (int) window);
}

void qsa_dense_attn_tune(const QsaShapes& s, int64_t max_cells, void* stream) {
    if (!shape_ok(s) || max_cells < CHUNK || s.page_size <= 0) return;
    auto& q = queue_for(stream);
    const int64_t cells = std::min<int64_t>(max_cells, 16384);
    with_shape(s, [&]<int HD, int G>() {
        form_store<HD, G>().get(q.get_device(), [&] {
            const auto key = core::tune_fields({s.head_dim, s.n_head, s.n_head_kv, s.page_size, cells});
            int64_t values[2]{};
            if (core::probe_load(q, "probe.qsa_decode", key, values) &&
                (values[0] == 2 || values[0] == 4 || values[0] == 8) &&
                values[1] >= 1 && values[1] <= G && G % values[1] == 0 &&
                with_split<HD>(G / (int) values[1], []<int>() {}))
                return Form{(int) values[0], (int) values[1]};
            bool measured = false;
            const Form f = time_forms<HD, G>(stream, s, cells, measured);
            if (measured) core::probe_save(q, "probe.qsa_decode", key, core::tune_fields({f.nc, f.split}));
            return f;
        });
    });
}

void qsa_dense_attn_batch(const float* q, const QsaAttnPools& pools, const int32_t* steps, int64_t max_cells,
                          const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream, int64_t window) {
    if (n_q <= 0) return;
    if (!shape_ok(s) || max_cells <= 0 || !scratch || !steps || !pools.page_table || n_q > 65535)
        throw core::DeviceError("qsa_dense_attn_batch: unsupported geometry (" + shape_name(s) + ") or missing buffers");
    if (!pools_ok(pools)) throw core::DeviceError("qsa_dense_attn_batch: incomplete KV pools");
    run(q, pools, nullptr, steps, max_cells, s, scratch, attn, (size_t) n_q,
        (long long) qsa_decode_attn_scratch_floats(max_cells, s), stream, (int) window);
}

void qsa_decode_attn_partial_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                                   int64_t cap, const QsaShapes& s, float* scratch, float* out_o, float* out_m,
                                   float* out_l, int64_t n_q, void* stream) {
    if (n_q <= 0) return;
    if (!shape_ok(s) || cap <= 0 || !scratch || !ids || !steps || !pools.page_table || !out_o || !out_m || !out_l ||
        n_q > 65535)
        throw core::DeviceError("qsa_decode_attn_partial_batch: unsupported geometry (" + shape_name(s) +
                                ") or missing buffers");
    if (!pools_ok(pools)) throw core::DeviceError("qsa_decode_attn_partial_batch: incomplete KV pools");
    run(q, pools, ids, steps, cap, s, scratch, out_o, (size_t) n_q,
        (long long) qsa_decode_attn_scratch_floats(cap, s), stream, 0, {}, out_m, out_l);
}

void qsa_dense_attn_partial_batch(const float* q, const QsaAttnPools& pools, const int32_t* steps, int64_t max_cells,
                                  const QsaShapes& s, float* scratch, float* out_o, float* out_m, float* out_l,
                                  int64_t n_q, void* stream, int64_t window) {
    if (n_q <= 0) return;
    if (!shape_ok(s) || max_cells <= 0 || !scratch || !steps || !pools.page_table || !out_o || !out_m || !out_l ||
        n_q > 65535)
        throw core::DeviceError("qsa_dense_attn_partial_batch: unsupported geometry (" + shape_name(s) +
                                ") or missing buffers");
    if (!pools_ok(pools)) throw core::DeviceError("qsa_dense_attn_partial_batch: incomplete KV pools");
    run(q, pools, nullptr, steps, max_cells, s, scratch, out_o, (size_t) n_q,
        (long long) qsa_decode_attn_scratch_floats(max_cells, s), stream, (int) window, {}, out_m, out_l);
}

void qsa_attn_partial_finalize(const float* o_a, const float* m_a, const float* l_a, const float* o_b,
                               const float* m_b, const float* l_b, float* attn, int64_t n_head, int64_t head_dim,
                               int64_t n_q, void* stream) {
    if (n_q <= 0 || n_head <= 0 || head_dim <= 0) return;
    if (!o_a || !m_a || !l_a || !o_b || !m_b || !l_b || !attn)
        throw core::DeviceError("qsa_attn_partial_finalize: missing buffers");
    auto& queue = queue_for(stream);
    const size_t nq = (size_t) n_q;
    const size_t nh = (size_t) n_head;
    const size_t hd = (size_t) head_dim;
    const auto e = queue.parallel_for(sycl::nd_range<2>({nq, nh * hd}, {1, hd}), [=](sycl::nd_item<2> it) {
        const size_t y = it.get_group(0);
        const size_t h = it.get_group(1);
        const size_t d = it.get_local_id(1);
        const size_t mh = y * nh + h;
        const size_t off = mh * hd + d;
        const float ma = m_a[mh];
        const float mb = m_b[mh];
        const bool va = ma > -FLT_MAX;
        const bool vb = mb > -FLT_MAX;
        if (!va && !vb) {
            attn[off] = 0.0f;
            return;
        }
        const float M = va && vb ? sycl::fmax(ma, mb) : (va ? ma : mb);
        const float wa = va ? sycl::native::exp(ma - M) : 0.0f;
        const float wb = vb ? sycl::native::exp(mb - M) : 0.0f;
        const float L = sycl::fma(l_a[mh], wa, l_b[mh] * wb);
        const float acc = sycl::fma(o_a[off], wa, o_b[off] * wb);
        attn[off] = L > 0.0f ? acc / L : 0.0f;
    });
    if (!stream) core::Runtime::get().wait(e, "qsa_attn_partial_finalize");
}

namespace qsa_xe {
struct NvAttnProbe {};
bool nv_mma_attn_ok(sycl::queue& q) {
    static core::PerDevice<bool> cache;
    return cache.get(q.get_device(), [&] {
        if (strata::env_auto("NO_XMX") == 1) return false;
        sycl::queue probe(q.get_context(), q.get_device(), sycl::property::queue::in_order{});
        auto* flag = sycl::malloc_device<int>(1, probe);
        if (!flag) return false;
        probe.single_task<NvAttnProbe>([=]() {
#if STRATA_NV_MMA
            *flag = 1;
#else
            *flag = 0;
#endif
        });
        int host = 0;
        probe.memcpy(&host, flag, sizeof(int)).wait_and_throw();
        sycl::free(flag, probe);
        return host == 1;
    });
}
}  // namespace qsa_xe

}  // namespace strata::kernels
