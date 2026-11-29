// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/kernels/qsa_scan_bench.cpp - portable SYCL timing bench for QSA index scanning (qsa_block_scores,
// qsa_block_scores_rows, qsa_block_topk, qsa_block_topk_with_current) at long decode contexts (32K / 128K / 262K),
// using distinct per-layer pooled key arrays so L2 cache residency matches the real model.
#include "strata/core/gpu.hpp"
#include "strata/core/runtime.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_select.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace k = strata::kernels;
namespace gpu = strata::gpu;

namespace {

template <class T>
T* upload_dev(const std::vector<T>& h) {
    T* d = nullptr;
    if (!gpu::alloc_device(&d, h.size() * sizeof(T) + 64)) {
        std::fprintf(stderr, "qsa_scan_bench: alloc_device failed: %s\n", gpu::last_error());
        std::exit(2);
    }
    if (!gpu::copy(d, h.data(), h.size() * sizeof(T))) {
        std::fprintf(stderr, "qsa_scan_bench: copy failed: %s\n", gpu::last_error());
        std::exit(2);
    }
    return d;
}

double measure_graph_ms(gpu::Stream cs, int reps, const std::function<void()>& body) {
    // Warm up >= 0.6 s so GPUs ramp from idle clocks before timing.
    const auto w0 = std::chrono::steady_clock::now();
    do {
        body();
        gpu::stream_sync(cs);
    } while (std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count() < 0.6);

    gpu::Graph* g = nullptr;
    bool graphed = false;
    if (gpu::begin_capture(cs)) {
        body();
        if (gpu::end_capture(cs, &g)) {
            graphed = true;
        } else {
            gpu::abandon_capture(cs);
        }
    }
    if (graphed) {
        for (int i = 0; i < 3; ++i) gpu::graph_launch(g, cs);
        gpu::stream_sync(cs);
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < reps; ++i) gpu::graph_launch(g, cs);
        gpu::stream_sync(cs);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        gpu::graph_destroy(g);
        return ms / (double) reps;
    }
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i) body();
    gpu::stream_sync(cs);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return ms / (double) reps;
}

void bench_ctx(gpu::Stream cs, int64_t ctx, int64_t nq, bool with_current, int layers, int reps) {
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t max_blocks = ctx / s.idx_block + 2;
    const int64_t cap = with_current ? (s.idx_top_k + s.idx_block) : k::qsa_selection_width(k::kTopkMaxCells, s);
    const size_t layer_elems = (size_t) max_blocks * (size_t) s.idx_dim;

    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> dir((size_t) s.idx_dim);
    for (float& x : dir) x = nd(rng);
    std::vector<float> one_layer(layer_elems);
    for (int64_t b = 0; b < max_blocks; ++b) {
        const float a = nd(rng);
        for (int64_t d = 0; d < s.idx_dim; ++d)
            one_layer[(size_t) (b * s.idx_dim + d)] = 0.65f * dir[(size_t) d] + 0.35f * a * nd(rng);
    }
    std::vector<float> dead((size_t) s.idx_dim);
    for (float& x : dead) x = nd(rng);
    std::vector<float> q((size_t) (nq * s.idx_n_head * s.idx_dim));
    for (int64_t i = 0; i < nq; ++i)
        for (int64_t d = 0; d < s.idx_n_head * s.idx_dim; ++d)
            q[(size_t) (i * s.idx_n_head * s.idx_dim + d)] = 0.25f * dir[(size_t) (d % s.idx_dim)] + 0.15f * nd(rng);
    std::vector<int32_t> steps((size_t) (nq * k::kStepCount));
    for (int64_t i = 0; i < nq; ++i)
        k::qsa_step_fill(steps.data() + i * k::kStepCount, ctx - nq + i, s);

    std::vector<float*> d_pooled((size_t) layers, nullptr);
    for (int l = 0; l < layers; ++l) d_pooled[(size_t) l] = upload_dev(one_layer);
    float* d_dead = upload_dev(dead);
    float* d_q = upload_dev(q);
    int32_t* d_steps = upload_dev(steps);
    float* d_scores = nullptr;
    int32_t* d_ids = nullptr;
    if (!gpu::alloc_device(&d_scores, (size_t) (nq * max_blocks) * sizeof(float) + 64) ||
        !gpu::alloc_device(&d_ids, (size_t) (nq * cap) * sizeof(int32_t) + 64)) {
        std::fprintf(stderr, "qsa_scan_bench: scratch alloc failed\n");
        std::exit(2);
    }

    const auto run_scores = [&] {
        for (int l = 0; l < layers; ++l) {
            if (nq > 1 && !with_current)
                k::qsa_block_scores_rows(d_pooled[(size_t) l], d_dead, d_q, d_steps, nq, max_blocks, s, d_scores, cs);
            else
                k::qsa_block_scores(d_pooled[(size_t) l], d_dead, d_q, d_steps, nq, max_blocks, s, d_scores, cs);
        }
    };
    const auto run_topk = [&] {
        for (int l = 0; l < layers; ++l) {
            if (with_current)
                k::qsa_block_topk_with_current(d_scores, d_steps, nq, max_blocks, cap, s, d_ids, cs);
            else
                k::qsa_block_topk(d_scores, d_steps, nq, max_blocks, cap, s, d_ids, cs);
        }
    };
    const auto run_both = [&] {
        for (int l = 0; l < layers; ++l) {
            if (nq > 1 && !with_current)
                k::qsa_block_scores_rows(d_pooled[(size_t) l], d_dead, d_q, d_steps, nq, max_blocks, s, d_scores, cs);
            else
                k::qsa_block_scores(d_pooled[(size_t) l], d_dead, d_q, d_steps, nq, max_blocks, s, d_scores, cs);
            if (with_current)
                k::qsa_block_topk_with_current(d_scores, d_steps, nq, max_blocks, cap, s, d_ids, cs);
            else
                k::qsa_block_topk(d_scores, d_steps, nq, max_blocks, cap, s, d_ids, cs);
        }
    };

    const double ms_scores = measure_graph_ms(cs, reps, run_scores);
    const double ms_topk = measure_graph_ms(cs, reps, run_topk);
    const double ms_both = measure_graph_ms(cs, reps, run_both);
    const double bytes_mb = (double) layers * (double) (ctx / s.idx_block) * (double) s.idx_dim * 4.0 / 1e6;
    std::printf("ctx=%-6lld nq=%-2lld mode=%-4s layers=%-2d: scores=%6.3f ms  topk=%6.3f ms  combined=%6.3f ms  "
                "(%.1f MB scanned, %.1f GB/s eff on scores)\n",
                (long long) ctx, (long long) nq, with_current ? "F2" : "F1", layers,
                ms_scores, ms_topk, ms_both, bytes_mb, ms_scores > 0.0 ? bytes_mb / ms_scores : 0.0);

    for (float* p : d_pooled) gpu::free(p);
    gpu::free(d_dead);
    gpu::free(d_q);
    gpu::free(d_steps);
    gpu::free(d_scores);
    gpu::free(d_ids);
}

}  // namespace

int main(int argc, char** argv) {
    const int reps = argc > 1 ? std::atoi(argv[1]) : 25;
    auto& rt = strata::core::Runtime::get();
    const std::string dev = rt.device().get_info<sycl::info::device::name>();
    std::printf("qsa_scan_bench: device=%s reps=%d\n", dev.c_str(), reps);
    gpu::Stream cs = gpu::stream_create();
    if (!cs) {
        std::fprintf(stderr, "qsa_scan_bench: stream_create failed\n");
        return 1;
    }
    const int64_t ctxs[] = {32768, 131072, 262144};
    for (const int64_t c : ctxs) {
        bench_ctx(cs, c, 1, false, 12, reps);
        bench_ctx(cs, c, 4, false, 12, reps);
        bench_ctx(cs, c, 1, true, 14, reps);
    }
    gpu::stream_destroy(cs);
    return 0;
}
