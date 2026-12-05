// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/prefill/moe_mmq.cpp - see include/strata/prefill/moe_mmq.hpp: the prompt path's MMQ steps over
// strata::kernels' int8 products (iq_mmq.hpp).
#include "strata/prefill/moe_mmq.hpp"
#include "strata/kernels/swiglu_clamp.hpp"
#include "strata/kernels/expert_act.hpp"
#include "strata/kernels/canon_math.hpp"
#include "strata/core/gpu.hpp"
#include "strata/core/per_device.hpp"
#include "strata/core/runtime.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/dequant_bf16.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/iq_mmq.hpp"
#include "strata/kernels/matrix_report.hpp"
#include "strata/kernels/q8_act.hpp"
#include "strata/kernels/xmx_gemm.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/prefill/kernels.hpp"
#define STRATA_DEVICE_ARCH_TAG_TU prefill_moe_mmq
#include "strata/kernels/device_arch_tag.hpp"
#include "strata/platform/env.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace strata::prefill::mmq {
namespace {
sycl::queue& Q(void* stream) { return core::Runtime::get().stream(stream); }
}  // namespace

bool built() { return kernels::iq_mmq_usable(core::Runtime::get().compute()); }
bool built_dp4a() { return kernels::iq_mmq_dp4a_usable(core::Runtime::get().compute()); }
bool chosen() { return built() || (built_dp4a() && !kernels::f16_matrix_engines()); }
const char* path() { return chosen() ? kernels::iq_mmq_path(core::Runtime::get().compute()) : nullptr; }
bool supported(int t) { return kernels::iq_mmq_type_ok(t); }
size_t matrix_bytes(int t, int64_t rows, int64_t cols) { return (size_t) rows * kernels::iq_mmq_row_bytes(t, cols); }
size_t q8_bytes(int64_t rows, int64_t cols) { return kernels::iq_mmq_act_bytes(rows, cols); }

void quantize(const float* x, const int32_t* ids, void* xq, int t, int64_t cols, int64_t ld, int64_t rows, void* stream,
              int canon, const float* col_scale) {
    if (rows > 0)
        kernels::iq_mmq_quantize(Q(stream), x, ids, xq, cols, ld, rows, canon == 0 && kernels::iq_mmq_type_sums(t),
                                 canon == 0 && kernels::iq_mmq_type_dup(t), canon, col_scale);
}

void quantize_scatter(const float* x, const int32_t* slot, const int32_t* src, void* xq, int t, int64_t cols,
                      int64_t ld, int64_t tokens, int k_used, void* stream, int canon) {
    static const bool gather = [] {
        const char* e = strata::env_get("QUANT_GATHER");
        return e != nullptr && e[0] == '1';
    }();
    if (gather) return quantize(x, src, xq, t, cols, ld, tokens * k_used, stream, canon);
    if (tokens > 0)
        kernels::iq_mmq_quantize_scatter(Q(stream), x, slot, xq, cols, ld, tokens, k_used,
                                         canon == 0 && kernels::iq_mmq_type_sums(t),
                                         canon == 0 && kernels::iq_mmq_type_dup(t), canon);
}

void choose_forms(int t, int64_t w_rows, int64_t w_cols, int n, void* stream) {
    kernels::iq_mmq_choose_forms(Q(stream), t, w_rows, w_cols, n);
}
bool split_reserve(int64_t rows, int64_t n_out, void* stream) {
    return kernels::iq_mmq_split_reserve(Q(stream), kernels::iq_mmq_split_floats(rows, n_out));
}
bool run_map_reserve(int64_t max_runs, void* stream) {
    return kernels::iq_mmq_run_map_reserve(Q(stream), max_runs);
}


Context::Context() {}
Context::~Context() {}
void Context::run(const Product& p, void* stream) {
    if (p.n <= 0 || (p.max_rows <= 0 && p.rows <= 0 && p.total_rows <= 0)) return;
    // a type that reads every activation block twice (Q2_K) reads rows of twice the columns
    const int64_t cols = kernels::iq_mmq_type_dup(p.type) ? 2 * p.w_cols : p.w_cols;
    kernels::iq_mmq_grouped(Q(stream), p.type, p.w, p.expert_bytes, p.w_rows, cols, p.n, p.xq, p.total_rows,
                            p.bounds, p.max_rows, p.ids, p.dst, p.ld_dst, p.wtab, p.woff,
                            p.rows > 0 ? p.rows : p.total_rows);
}

bool Context::run_swiglu(const Product& gu, void* hq, int d_type, int64_t h_rows, int64_t h_row0, bool interleaved,
                         void* stream, int act) {
    if (gu.n <= 0 || (gu.max_rows <= 0 && gu.rows <= 0 && gu.total_rows <= 0)) return false;
    const int64_t ff = gu.w_rows / 2, cols = kernels::iq_mmq_type_dup(gu.type) ? 2 * gu.w_cols : gu.w_cols;
    const bool dup = kernels::iq_mmq_type_dup(d_type);
    kernels::IqMmqSwiglu e;
    e.oc = dup ? 2 * ff : ff;
    e.rep = dup ? 2 : 1;
    e.sums = kernels::iq_mmq_type_sums(d_type);
    e.x8 = static_cast<int8_t*>(hq);
    e.xs = reinterpret_cast<float*>(e.x8 + h_rows * e.oc);
    e.xu = e.xs + h_rows * (e.oc / 32);
    e.ff = ff;
    e.interleaved = interleaved;
    e.h_row0 = h_row0;
    e.lim = kernels::expert_swiglu_limit();
    e.act = act;
    const bool took = kernels::iq_mmq_grouped_swiglu(Q(stream), gu.type, gu.w, gu.expert_bytes, gu.w_rows, cols, gu.n,
                                                     gu.xq, gu.total_rows, gu.bounds, gu.max_rows, gu.ids, gu.wtab,
                                                     gu.woff, gu.rows > 0 ? gu.rows : gu.total_rows, e);
    static std::once_flag said;
    if (took)
        std::call_once(said, [] {
            std::fprintf(stderr, "xestrata: the experts' gate/up products take the SwiGLU and the down's int8 rows in "
                                 "their kernel (XESTRATA_IQ_MMQ_FUSE=0: three steps)\n");
        });
    return took;
}

void gather_native(const void* gate, const void* up, size_t gu_half_bytes, const void* down, size_t d_bytes,
                   void* gu_dst, void* d_dst, void* stream) {
    sycl::queue& q = Q(stream);
    // One kernel of 16-byte copies rather than three memcpys: a device-to-device memcpy goes to the copy engine, behind
    // the streamed experts' host-to-device copies (RTX 4070, IQ2_XS, a 32K prompt: 1228 -> 1244 tok/s)
    const auto a16 = [](const void* p) { return ((uintptr_t) p & 15) == 0; };
    if (!a16(gate) || !a16(up) || !a16(down) || !a16(gu_dst) || !a16(d_dst) || gu_half_bytes % 16 != 0 ||
        d_bytes % 16 != 0) {
        q.memcpy(gu_dst, gate, gu_half_bytes);
        q.memcpy(static_cast<uint8_t*>(gu_dst) + gu_half_bytes, up, gu_half_bytes);
        q.memcpy(d_dst, down, d_bytes);
        return;
    }
    using u32x4 = uint32_t __attribute__((ext_vector_type(4)));   // one 16-byte access (sycl::uint4 is split on NVPTX)
    const auto* g = static_cast<const u32x4*>(gate);
    const auto* u = static_cast<const u32x4*>(up);
    const auto* dn = static_cast<const u32x4*>(down);
    auto* gu = static_cast<u32x4*>(gu_dst);
    auto* dd = static_cast<u32x4*>(d_dst);
    const int64_t h = (int64_t) (gu_half_bytes / 16), nd = (int64_t) (d_bytes / 16), total = 2 * h + nd;
    const size_t groups = (size_t) std::min<int64_t>((total + 255) / 256, 1024);
    q.parallel_for(sycl::nd_range<1>(groups * 256, 256), [=](sycl::nd_item<1> it) {
        const int64_t step = (int64_t) it.get_global_range(0);
        for (int64_t i = (int64_t) it.get_global_id(0); i < total; i += step) {
            if (i < h) gu[i] = g[i];
            else if (i < 2 * h) gu[i] = u[i - h];
            else dd[i - 2 * h] = dn[i - 2 * h];
        }
    });
}

bool gather_native_group(const GatherGroup& g, size_t up_off, size_t gu_half_bytes, size_t down_off, size_t d_bytes,
                         void* gu_dst, size_t gu_stride, void* d_dst, size_t d_stride, void* stream) {
    if (g.first < 0 || g.n <= g.first || g.n > kGatherGroupMax) return false;
    uintptr_t a = (uintptr_t) gu_dst | (uintptr_t) d_dst | up_off | gu_half_bytes | down_off | d_bytes | gu_stride |
                  d_stride;
    for (int q = g.first; q < g.n; ++q) a |= (uintptr_t) g.blob[q];
    if (a % 16 != 0) return false;
    using u32x4 = uint32_t __attribute__((ext_vector_type(4)));
    struct Blobs { const u32x4* p[kGatherGroupMax]; } blobs{};
    for (int q = g.first; q < g.n; ++q) blobs.p[q] = reinterpret_cast<const u32x4*>(g.blob[q]);
    const int64_t h = (int64_t) (gu_half_bytes / 16), nd = (int64_t) (d_bytes / 16), total = 2 * h + nd;
    const int64_t uo = (int64_t) (up_off / 16), dof = (int64_t) (down_off / 16);
    const int64_t gs = (int64_t) (gu_stride / 16), ds = (int64_t) (d_stride / 16);
    auto* gu = static_cast<u32x4*>(gu_dst);
    auto* dd = static_cast<u32x4*>(d_dst);
    const int first = g.first;
    const size_t ne = (size_t) (g.n - g.first), groups = (size_t) std::min<int64_t>((total + 255) / 256, 256);
    Q(stream).parallel_for(sycl::nd_range<2>({ne, groups * 256}, {1, 256}), [=](sycl::nd_item<2> it) {
        const int q = first + (int) it.get_group(0);
        // the expert's blob by constant indices: indexed by q, the NVPTX compile copied the 16 pointers to each
        // work-item's stack (the kernel ran at a quarter of the speed of upstream's copy16_group_kernel)
        const u32x4* src = nullptr;
        for (int k = 0; k < kGatherGroupMax; ++k)
            if (k == q) src = blobs.p[k];
        if (src == nullptr) return;   // an expert the products read where it is (no copy)
        u32x4* ab = gu + q * gs;
        u32x4* cd = dd + q * ds;
        const int64_t step = (int64_t) it.get_global_range(1);
        for (int64_t i = (int64_t) it.get_global_id(1); i < total; i += step) {
            if (i < h) ab[i] = src[i];
            else if (i < 2 * h) ab[i] = src[uo + (i - h)];
            else cd[i - 2 * h] = src[dof + (i - 2 * h)];
        }
    });
    return true;
}

void swiglu(const float* gu, float* h, int64_t rows, int64_t n_ff, bool interleaved, void* stream, bool canon, int act,
            float situ_beta, float situ_linear_beta) {
    if (rows <= 0) return;
    if (act == kernels::kActRelu2) {
        Q(stream).parallel_for(sycl::range<1>((size_t) (rows * n_ff)), [=](sycl::id<1> id) {
            const int64_t i = (int64_t) id[0];
            h[i] = kernels::relu2(gu[i]);
        });
        return;
    }
    const float lim = kernels::expert_swiglu_limit();   // GLM-5.3-Flash's clamp (0: none)
    Q(stream).parallel_for(sycl::range<1>((size_t) (rows * n_ff)), [=](sycl::id<1> id) {
        const int64_t i = (int64_t) id[0], r = i / n_ff, k = i % n_ff;
        const float* row = gu + r * 2 * n_ff;
        float g = interleaved ? row[2 * k] : row[k], u = interleaved ? row[2 * k + 1] : row[n_ff + k];
        if (act == kernels::kActSitu) {
            h[i] = kernels::situ(g, u, situ_beta, situ_linear_beta);
            return;
        }
        kernels::swiglu_clamp(g, u, lim);
        h[i] = canon ? kernels::canon::silu_mul(g, u) : g / (1.0f + sycl::exp(-g)) * u;
    });
}

namespace {
// expert q of a group's row r (swiglu_tails), and its tail scale k
inline int tail_expert(const int32_t* bounds, int n, int64_t r) {
    const int64_t at = bounds[0] + r;
    int q = 0;
    while (q + 1 < n && bounds[q + 1] <= at) ++q;
    return q;
}
inline float tail_value(const TailAt& t, int q, int k) {
    const uint8_t* m = t.wtab != nullptr ? t.wtab[q] + t.woff : t.w + (size_t) q * t.expert_bytes;
    float v;
    std::memcpy(&v, m + t.mat_bytes + 4 * (size_t) k, sizeof v);
    return v;
}
}  // namespace

void swiglu_tails(const float* gu, float* h, int64_t rows, int64_t n_ff, const int32_t* bounds, int n, TailAt t,
                  void* stream, int act, float situ_beta, float situ_linear_beta) {
    if (rows <= 0) return;
    const float lim = kernels::expert_swiglu_limit();
    Q(stream).parallel_for(sycl::range<1>((size_t) (rows * n_ff)), [=](sycl::id<1> id) {
        const int64_t i = (int64_t) id[0], r = i / n_ff, k = i % n_ff;
        const int q = tail_expert(bounds, n, r);
        const float* row = gu + r * 2 * n_ff;
        float g = row[k] * tail_value(t, q, 0), u = row[n_ff + k] * tail_value(t, q, 1);
        if (act == kernels::kActSitu) {
            h[i] = kernels::situ(g, u, situ_beta, situ_linear_beta);
            return;
        }
        kernels::swiglu_clamp(g, u, lim);
        h[i] = g / (1.0f + sycl::exp(-g)) * u;
    });
}

void scale_rows_tails(float* d, int64_t ld, int64_t cols, int64_t rows, const int32_t* bounds, int n, TailAt t,
                      void* stream) {
    if (rows <= 0) return;
    Q(stream).parallel_for(sycl::range<1>((size_t) (rows * cols)), [=](sycl::id<1> id) {
        const int64_t i = (int64_t) id[0], r = i / cols, c = i % cols;
        d[r * ld + c] *= tail_value(t, tail_expert(bounds, n, r), 2);
    });
}

// swiglu()'s value of row r's element k, its gate and up side by side (interleaved) or in the row's halves, after
// the clamp (swiglu_quantize's source)
struct SwigluRows {
    static constexpr bool kRows = true;
    const float* gu;
    int64_t n_ff;
    float lim;
    bool interleaved;
    float operator()(int64_t r, int64_t c, int j) const {
        const float* row = gu + r * 2 * n_ff;
        const int64_t k = c * 32 + j;
        float g = interleaved ? row[2 * k] : row[k], u = interleaved ? row[2 * k + 1] : row[n_ff + k];
        kernels::swiglu_clamp(g, u, lim);
        return g / (1.0f + sycl::exp(-g)) * u;
    }
};


// The crossover a timing found (log2 of the rows), as the step of its octave a chunk is compared with: the same from
// start to start where the timing moves it a few percent.  The crossover itself moved from start to start, little on
// the B70 and the RTX 4070 (2026-11-12: by 2 to 4%) and more on the RX 9060 XT (Ornith-1.5-35B-A3B GSQ-RCO 3bit 310
// to 330 rows, Qwen3.6-35B-A3B UD-Q4_K_XL 627 to 699, Qwen3.8-Flash-Next IQ3_XXS 410 to 421, five starts each), and
// with it which layers took FP16, and their states, wherever a chunk's mean fell between.  An octave runs from 0.74
// to 1.48 times a power of two: none of the eight crossovers timed on the three GPUs comes within 8% of an edge (the
// B70: Ornith 71 to 74, Qwen3.6 135 to 138, Qwen3.8 151 to 152; the RTX 4070: Ornith 240 to 245, Qwen3.6 522 to
// 545; the RX 9060 XT above).  Its step is 1.19 times the power of two, above a chunk's mean rows an expert, which a
// power of two's tokens over a power of two's experts puts at or just above one (Ornith's 32K prompt on the RX 9060
// XT: chunks of 8192 tokens, 256 rows an expert and a few more, int8 as before).  Near the crossover either side
// costs little.
static int64_t octave_step(double log2_rows) {
    const double k = std::floor(log2_rows + 0.435);
    return (int64_t) std::llround(std::exp2(k + 0.25));
}

// Whether a layer of format `f` can take its FP16 products straight from the experts' blocks (iq_gemm_grouped_f16):
// gate and up of one type, up's rows right after gate's, no tail scales, no latent column scales or R1Q2 codes.
static bool direct_layout(const kernels::cpu::NativeFmt& f) {
    namespace k = strata::kernels;
    return f.has_gate && f.tail_off == 0 && !f.r1q2 && f.gu_colscale == nullptr && !k::cpu::native_mixed_gu(f) &&
           f.up_off == (size_t) f.n_ff * f.gu_row && k::iq_gemm_grouped_ok(f.gu_type, 2 * f.n_ff, f.n_embd) &&
           k::iq_gemm_grouped_ok(f.d_type, f.n_embd, f.n_ff) && k::has_form(k::MatrixForm::f16_from_blocks);
}

// An async stream and GPU timing events for the startup timings below: passing a null stream makes every kernel
// wrapper (iq_dequant_expert_f16, xmx_gemm_grouped, iq_gemm_grouped_f16, ...) wait on the host after each launch
// (40-80 host waits per iteration on the dequantized path vs 2-4 on the straight/int8 path), which does not match
// async prefill and inflates the dequantized timing 30-50x whenever the host CPU is busy.
struct TimingStream {
    strata::gpu::Stream s = nullptr;
    strata::gpu::Event* t0 = nullptr;
    strata::gpu::Event* t1 = nullptr;
    TimingStream() : s(strata::gpu::stream_create()) {
        strata::gpu::event_create(&t0, true);
        strata::gpu::event_create(&t1, true);
    }
    ~TimingStream() {
        if (s != nullptr) {
            strata::gpu::stream_sync(s);
            strata::gpu::stream_destroy(s);
        }
        if (t0 != nullptr) strata::gpu::event_destroy(t0);
        if (t1 != nullptr) strata::gpu::event_destroy(t1);
    }
    TimingStream(const TimingStream&) = delete;
    TimingStream& operator=(const TimingStream&) = delete;

    double time_us(const std::function<void()>& run) const {
        using Clock = std::chrono::steady_clock;
        const bool gpu_ev = t0 != nullptr && t1 != nullptr && strata::gpu::event_record(t0, s);
        const auto h0 = Clock::now();
        run();
        const bool ev_ok = gpu_ev && strata::gpu::event_record(t1, s);
        strata::gpu::stream_sync(s);
        float ms = 0.0f;
        if (ev_ok && strata::gpu::event_elapsed_ms(&ms, t0, t1) && ms > 0.0f) return (double) ms * 1000.0;
        return std::chrono::duration<double, std::micro>(Clock::now() - h0).count();
    }
};

// direct_rows_most's timing: an expert's gate/up and down products at r rows, its weights dequantized into a group's
// FP16 buffers (8 experts a launch, as PlainModel's prompt) and multiplied there, against straight from its blocks
// (kIqGemmGroup a launch), from the row count above `floor` up, doubling while the straight products are the faster.
// They decode an expert's weights again for each kIqGemmTileRows of its rows, and the dequantized path writes and
// reads them once in FP16: the straight ones lose from some row count on, which this GPU's timing finds.
static int64_t time_direct_rows(const kernels::cpu::NativeFmt& f, size_t blob, int64_t floor) {
    namespace k = strata::kernels;
    using Clock = std::chrono::steady_clock;
    constexpr int64_t RS[] = {16, 32, 64, 128, 256, 512, 1024, 2048, 4096};
    constexpr int G16 = 8;
    const int64_t FF = f.n_ff, NE = f.n_embd;
    // gate and up rows interleaved, dequantized with down in one launch an expert, where the prompts take them so
    const bool il = NE % 256 == 0;
    std::vector<void*> owned;
    struct FreeAll {
        std::vector<void*>& o;
        ~FreeAll() { for (void* p : o) strata::gpu::free(p); }
    } free_all{owned};
    auto dev = [&](size_t bytes) {
        void* p = strata::gpu::alloc_device(bytes);
        if (p != nullptr) owned.push_back(p);
        return p;
    };
    int64_t RMAX = 16384;
    const auto rows_bytes = [&](int64_t rows) { return (size_t) rows * (size_t) (NE * 6 + FF * 10); };
    if (void* probe = strata::gpu::alloc_device(rows_bytes(RMAX))) strata::gpu::free(probe);
    else RMAX = 4096;
    constexpr int64_t NMAX = 64;
    const int64_t GW = 32;   // different blobs (more than a GPU's cache holds), the others read them again
    auto* w = static_cast<uint8_t*>(dev((size_t) GW * blob));
    auto* dq_gu = static_cast<uint16_t*>(dev((size_t) G16 * 2 * FF * NE * 2));
    auto* dq_d = static_cast<uint16_t*>(dev((size_t) G16 * NE * FF * 2));
    auto* x16 = static_cast<uint16_t*>(dev((size_t) RMAX * NE * 2));
    auto* h16 = static_cast<uint16_t*>(dev((size_t) RMAX * FF * 2));
    auto* gu = static_cast<float*>(dev((size_t) RMAX * 2 * FF * 4));
    auto* dn = static_cast<float*>(dev((size_t) RMAX * NE * 4));
    auto* bounds = static_cast<int32_t*>(dev((size_t) (NMAX + 1) * 4));
    for (const void* p : {(const void*) w, (const void*) dq_gu, (const void*) dq_d, (const void*) x16,
                          (const void*) h16, (const void*) gu, (const void*) dn, (const void*) bounds})
        if (p == nullptr) {
            std::fprintf(stderr, "xestrata: timing the experts' straight FP16 products: no device memory for it (%s); "
                                 "up to %lld rows an expert\n", strata::gpu::last_error(), (long long) floor);
            return floor;
        }
    try {
        TimingStream ts;
        void* s = ts.s;
        std::vector<const uint8_t*> tab((size_t) NMAX);
        for (int64_t e = 0; e < NMAX; ++e) tab[(size_t) e] = w + (size_t) (e % GW) * blob;
        if (!strata::gpu::memset_async(w, 0x11, (size_t) GW * blob, s) ||
            !strata::gpu::memset_async(x16, 0, (size_t) RMAX * NE * 2, s) ||
            !strata::gpu::memset_async(h16, 0, (size_t) RMAX * FF * 2, s) || !strata::gpu::stream_sync(s))
            throw std::runtime_error("its buffers could not be set");
        std::vector<int32_t> hb;
        auto run_dq = [&](int64_t r, int64_t n) {
            for (int64_t e0 = 0; e0 < n; e0 += G16) {
                const int g = (int) std::min<int64_t>(G16, n - e0);
                for (int q = 0; q < g; ++q) {
                    const uint8_t* t = tab[(size_t) (e0 + q)];
                    uint16_t *gd = dq_gu + (size_t) q * 2 * FF * NE, *dd = dq_d + (size_t) q * NE * FF;
                    if (il) {
                        k::iq_dequant_expert_f16(f.gu_type, t, t + f.up_off, FF, NE, gd, f.d_type, t + f.down_off, dd,
                                                 s);
                    } else {
                        k::dequant_f16(f.gu_type, t, 0, 2 * FF, NE, gd, s);
                        k::dequant_f16(f.d_type, t + f.down_off, 0, NE, FF, dd, s);
                    }
                }
                if (!Gemm::f16_groups(x16, dq_gu, 2 * FF * NE, gu, hb.data() + e0, g, 2 * FF, NE, s))
                    k::xmx_gemm_grouped(x16, dq_gu, 2 * FF * NE, gu, bounds + e0, g, r, 2 * FF, NE, s);
                if (!Gemm::f16_groups(h16, dq_d, NE * FF, dn, hb.data() + e0, g, NE, FF, s))
                    k::xmx_gemm_grouped(h16, dq_d, NE * FF, dn, bounds + e0, g, r, NE, FF, s);
            }
        };
        std::vector<const void*> pg, pd;
        auto run_direct = [&](int64_t r, int64_t n) {
            for (int64_t e0 = 0; e0 < n; e0 += k::kIqGemmGroup) {
                const int g = (int) std::min<int64_t>(k::kIqGemmGroup, n - e0);
                pg.clear();
                pd.clear();
                for (int q = 0; q < g; ++q) {
                    pg.push_back(tab[(size_t) (e0 + q)]);
                    pd.push_back(tab[(size_t) (e0 + q)] + f.down_off);
                }
                k::iq_gemm_grouped_f16(f.gu_type, x16, pg.data(), il ? FF : 0, gu, 2 * FF, bounds + e0, g, r, 2 * FF,
                                       NE, s);
                k::iq_gemm_grouped_f16(f.d_type, h16, pd.data(), 0, dn, NE, bounds + e0, g, r, NE, FF, s);
            }
        };
        auto set_bounds = [&](int64_t r, int64_t n) {
            hb.assign((size_t) n + 1, 0);
            for (int64_t e = 0; e <= n; ++e) hb[(size_t) e] = (int32_t) (e * r);
            if (!strata::gpu::copy_async(bounds, hb.data(), hb.size() * 4, s) || !strata::gpu::stream_sync(s))
                throw std::runtime_error("its row bounds could not be set");
        };
        auto timed = [&](const std::function<void()>& run) { return ts.time_us(run); };
        // the GPU clocked up before the first timing: both ways at 16 rows for 50 ms at least
        set_bounds(16, G16);
        {
            const auto t0 = Clock::now();
            do {
                run_dq(16, G16);
                run_direct(16, G16);
                strata::gpu::stream_sync(s);
            } while (Clock::now() - t0 < std::chrono::milliseconds(50));
        }
        int64_t most = floor;
        std::string said;
        for (const int64_t r : RS) {
            if (r <= floor) continue;
            if (r * G16 > RMAX) break;
            const int64_t n = std::clamp<int64_t>(RMAX / r, G16, NMAX);
            set_bounds(r, n);
            timed([&] { run_dq(r, n); });
            timed([&] { run_direct(r, n); });
            double us_dq = 1e30, us_direct = 1e30;
            for (int t = 0; t < 5; ++t) {
                us_dq = std::min(us_dq, timed([&] { run_dq(r, n); }));
                us_direct = std::min(us_direct, timed([&] { run_direct(r, n); }));
            }
            char buf[64];
            std::snprintf(buf, sizeof buf, "%s%lld: %.1f/%.1f", said.empty() ? "" : ", ", (long long) r,
                          us_dq / (double) n, us_direct / (double) n);
            said += buf;
            if (us_direct >= us_dq) break;
            most = r;
        }
        std::fprintf(stderr, "xestrata: the experts' FP16 products straight from their blocks up to %lld rows an "
                             "expert (us an expert dequantized/straight at rows %s)\n", (long long) most, said.c_str());
        return most;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "xestrata: timing the experts' straight FP16 products: %s; up to %lld rows an expert\n",
                     e.what(), (long long) floor);
        return floor;
    }
}

int64_t direct_rows_most(const kernels::cpu::NativeFmt& f, size_t blob) {
    namespace k = strata::kernels;
    if (!direct_layout(f)) return 0;
    // the bound before the timing: the i-quants' products were taken straight up to one tile of rows (measured when
    // they were written, bench/results/2026-10-02-iq-gemm); the K-quant and legacy formats were not taken
    const int64_t floor = k::iq_gemm_k_quant(f.gu_type) || k::iq_gemm_k_quant(f.d_type) ? 0 : k::kIqGemmTileRows;
    static const bool on = [] {
        const char* v = strata::env_get("DIRECT_L1_EXPERT_GEMM");
        return v == nullptr || std::strtol(v, nullptr, 10) != 0;
    }();
    if (!on) return floor;
    struct Kept {
        std::mutex m;
        std::map<std::tuple<int, int, int64_t, int64_t, size_t, size_t>, int64_t> of;
    };
    static core::PerDevice<std::shared_ptr<Kept>> per_device;
    Kept& kept = *per_device.get(core::Runtime::get().device(), [] { return std::make_shared<Kept>(); });
    const auto key = std::make_tuple(f.gu_type, f.d_type, f.n_ff, f.n_embd, f.down_off, blob);
    std::lock_guard<std::mutex> lock(kept.m);
    if (const auto it = kept.of.find(key); it != kept.of.end()) return it->second;
    const int64_t most = time_direct_rows(f, blob, floor);
    kept.of.emplace(key, most);
    return most;
}

// From how many rows an expert the FP16 path beats the int8 products on this GPU, for a layer of format `f` (its types
// and shape; synthetic blocks: any bits time alike), timed as a chunk's layer runs them: the experts a chunk of 8192
// routed rows spreads over at 16 to 1024 rows an expert (all of the model's at the fewest rows; a quarter of the rows where the
// device cannot hold the larger buffers), the int8 products `launches.int8_group` experts a launch from their
// activations' int8 rows (each expert's blob first gathered into a group buffer where the caller does), against the
// experts dequantized to FP16 `launches.f16_group` at a time and their grouped products, each with its SwiGLU and its
// rows' conversion.  Timed 8 experts a launch on either side before (2026-11-12), the int8 side paid 32 launches for
// what PlainModel's prompt takes in one, and an Ornith-1.5-35B-A3B GSQ-RCO 3bit layer chose FP16 from 23 or 45 rows an
// expert (B70, from start to start): its 1K prompt (32 rows) read in 0.64 s against 0.40 in int8, its 4K one (111 rows)
// 1.05 against 1.26.  The two sides measured in turn, each the least of its timings after both ran a while (the GPU
// clocked up), and the crossover put between the last row count int8 won at and the first it lost at, where the two
// lines cross on a log scale: a timing a few percent off moves it a few percent, not to the next power of two (a
// chunk's mean of 32 rows went int8 or FP16 from start to start), then taken to its octave's step (octave_step).
// FP16 wins a count where it is 5% faster.  INT64_MAX: int8 at every count; 0: FP16 from the fewest.  Where the
// timing cannot run, `fallback`.
static int64_t time_int8_rows_below(const kernels::cpu::NativeFmt& f, size_t blob, int64_t fallback,
                                    const ExpertLaunches& launches) {
    namespace k = strata::kernels;
    using Clock = std::chrono::steady_clock;
    constexpr int64_t RS[] = {16, 32, 64, 128, 256, 512, 1024};
    const int64_t FF = f.n_ff, NE = f.n_embd;
    const int G8 = std::max(1, launches.int8_group), G16 = std::max(1, launches.f16_group);
    const int64_t n_expert = std::max<int64_t>(launches.n_expert, G16);
    // a layer whose gate and up differ in type (k::cpu::native_mixed_gu): gate and up a product each, as PlainModel's
    // prompt takes them; 2-projection layers (!f.has_gate) run up alone (gu_rows = FF)
    const bool mixed = k::cpu::native_mixed_gu(f);
    const int64_t gu_rows = f.has_gate ? 2 * FF : FF;
    // the FP16 path as the prompts take it: an expert of at most `direct` rows straight from its blocks
    const int64_t direct = direct_rows_most(f, blob);
    // the int8 products' forms as the prompt finds them chosen (PlainModel's prompt_warm and Qwen3.8-Flash-Next's
    // mmq_plan choose them for every layer; timed before them, every product took the work-group form)
    if (mixed) {
        choose_forms(f.gu_type, FF, NE, 16, nullptr);
        choose_forms(f.up_type, FF, NE, 16, nullptr);
    } else {
        choose_forms(f.gu_type, gu_rows, NE, 16, nullptr);
    }
    choose_forms(f.d_type, NE, FF, 16, nullptr);
    std::vector<void*> owned;
    struct FreeAll {
        std::vector<void*>& o;
        ~FreeAll() { for (void* p : o) strata::gpu::free(p); }
    } free_all{owned};
    auto dev = [&](size_t bytes) {
        void* p = strata::gpu::alloc_device(bytes);
        if (p != nullptr) owned.push_back(p);
        return p;
    };
    // the rows of a timing: a chunk's 8192 routed rows, else 2048 (a device short of memory)
    int64_t RMAX = 8192;
    const auto row_bytes = [&](int64_t rows) {
        return (size_t) rows * (size_t) (NE * 12 + FF * 18 + 4) + q8_bytes(rows, NE) * 2 + q8_bytes(rows, FF) * 2;
    };
    if (void* probe = strata::gpu::alloc_device(row_bytes(RMAX))) strata::gpu::free(probe);
    else RMAX = 2048;
    const auto experts_at = [&](int64_t r) { return std::max<int64_t>(G16, std::min<int64_t>(n_expert, RMAX / r)); };
    const int64_t GE = experts_at(RS[0]);
    // the experts' weights: up to 64 different blobs (more than a GPU's cache holds), the others read them again
    int64_t GW = std::min<int64_t>(GE, 64);
    uint8_t* w = static_cast<uint8_t*>(dev((size_t) GW * blob));
    while (w == nullptr && GW > 8) {
        GW /= 2;
        w = static_cast<uint8_t*>(dev((size_t) GW * blob));
    }
    const int GG = launches.int8_gathers ? G8 : 0;
    auto* gath = GG > 0 ? static_cast<uint8_t*>(dev((size_t) GG * blob)) : nullptr;
    auto* dq_gu = static_cast<uint16_t*>(dev((size_t) G16 * 2 * FF * NE * 2));
    auto* dq_d = static_cast<uint16_t*>(dev((size_t) G16 * NE * FF * 2));
    auto* xs16 = static_cast<uint16_t*>(dev((size_t) RMAX * NE * 2));
    auto* x16 = static_cast<uint16_t*>(dev((size_t) RMAX * NE * 2));
    auto* h16 = static_cast<uint16_t*>(dev((size_t) RMAX * FF * 2));
    auto* gu = static_cast<float*>(dev((size_t) RMAX * 2 * FF * 4));
    auto* hh = static_cast<float*>(dev((size_t) RMAX * FF * 4));
    auto* dn = static_cast<float*>(dev((size_t) RMAX * NE * 4));
    auto* zx = static_cast<float*>(dev((size_t) RMAX * NE * 4));
    void* xq = dev(q8_bytes(RMAX, NE) * 2);
    void* hq = dev(q8_bytes(RMAX, FF) * 2);
    auto* bounds = static_cast<int32_t*>(dev((size_t) (GE + 1) * 4));
    auto* rbounds = static_cast<int32_t*>(dev((size_t) (G8 + 1) * 4));
    auto* ident = static_cast<int32_t*>(dev((size_t) RMAX * 4));
    auto* wtab = static_cast<const uint8_t**>(dev((size_t) GE * sizeof(void*)));
    auto* gtab = static_cast<const uint8_t**>(dev((size_t) std::max(GG, 1) * sizeof(void*)));
    auto give_up = [&](const char* why) {
        std::fprintf(stderr, "xestrata: timing the experts' prompt products: %s (%s); %s\n", why, strata::gpu::last_error(),
                     fallback == 0 ? "the FP16 path" : "the int8 products");
        return fallback;
    };
    for (const void* p : {(const void*) w, (const void*) dq_gu, (const void*) dq_d, (const void*) xs16,
                          (const void*) x16, (const void*) h16, (const void*) gu, (const void*) hh, (const void*) dn,
                          (const void*) zx, (const void*) xq, (const void*) hq, (const void*) bounds,
                          (const void*) rbounds, (const void*) ident, (const void*) wtab, (const void*) gtab})
        if (p == nullptr) return give_up("no device memory for it");
    if (GG > 0 && gath == nullptr) return give_up("no device memory for it");
    try {
        TimingStream ts;
        void* s = ts.s;
        std::vector<const uint8_t*> tab((size_t) GE), gt((size_t) std::max(GG, 1));
        for (int64_t e = 0; e < GE; ++e) tab[(size_t) e] = w + (size_t) (e % GW) * blob;
        for (int q = 0; q < GG; ++q) gt[(size_t) q] = gath + (size_t) q * blob;
        if (!strata::gpu::memset_async(w, 0x11, (size_t) GW * blob, s) ||
            !strata::gpu::memset_async(zx, 0, (size_t) RMAX * NE * 4, s) ||
            !strata::gpu::memset_async(xs16, 0, (size_t) RMAX * NE * 2, s) ||
            !strata::gpu::copy_async(static_cast<void*>(wtab), static_cast<const void*>(tab.data()),
                                     tab.size() * sizeof(void*), s) ||
            !strata::gpu::copy_async(static_cast<void*>(gtab), static_cast<const void*>(gt.data()),
                                     gt.size() * sizeof(void*), s) || !strata::gpu::stream_sync(s))
            return give_up("its buffers could not be set");
        iota(ident, RMAX, s);
        Context ctx;
        // the int8 side at r rows an expert over n experts: the activations' rows to int8, then a launch at a time
        // gate/up, the SwiGLU and its rows to int8, down (PlainModel's prompt_routed, Qwen3.8-Flash-Next's groups)
        auto run8 = [&](int64_t r, int64_t n) {
            const int64_t R = n * r;
            quantize(zx, ident, xq, f.gu_type, NE, NE, R, s);
            for (int64_t e0 = 0; e0 < n; e0 += G8) {
                const int g = (int) std::min<int64_t>(G8, n - e0);
                const int64_t r0 = e0 * r, nr = g * r;
                const uint8_t* const* wt = wtab + e0;
                if (GG > 0) {   // the group's blobs into its buffer first, matching prefill's group_gather launch
                    bool gathered = false;
                    if (g <= kGatherGroupMax) {
                        GatherGroup gg;
                        gg.first = 0;
                        gg.n = g;
                        for (int q = 0; q < g; ++q) gg.blob[q] = tab[(size_t) (e0 + q)];
                        gathered = gather_native_group(gg, f.up_off, f.up_off, f.down_off, blob - f.down_off, gath,
                                                       blob, gath + f.down_off, blob, s);
                    }
                    if (!gathered) {
                        for (int q = 0; q < g; ++q)
                            gather_native(tab[(size_t) (e0 + q)], tab[(size_t) (e0 + q)] + f.up_off, f.up_off,
                                          tab[(size_t) (e0 + q)] + f.down_off, blob - f.down_off,
                                          gath + (size_t) q * blob, gath + (size_t) q * blob + f.down_off, s);
                    }
                    wt = gtab;
                }
                Product a;
                a.type = f.gu_type; a.w_rows = gu_rows; a.w_cols = NE; a.n = g; a.xq = xq; a.bounds = bounds + e0;
                a.ids = ident; a.total_rows = R; a.max_rows = r; a.rows = nr; a.dst = gu; a.ld_dst = gu_rows;
                a.wtab = wt; a.woff = 0;
                if (mixed) {
                    a.w_rows = FF;
                    ctx.run(a, s);
                    a.type = f.up_type; a.dst = gu + FF; a.woff = f.up_off;
                }
                const bool fused = !mixed && f.has_gate && f.tail_off == 0 &&
                                   ctx.run_swiglu(a, hq, f.d_type, nr, r0, false, s, f.act);
                if (!fused) {
                    ctx.run(a, s);
                    swiglu(gu + r0 * gu_rows, hh + r0 * FF, nr, FF, false, s, false, f.act, f.situ_beta,
                           f.situ_linear_beta);
                    quantize(hh + r0 * FF, nullptr, hq, f.d_type, FF, FF, nr, s);
                }
                Product b;
                b.type = f.d_type; b.w_rows = NE; b.w_cols = FF; b.n = g; b.xq = hq; b.bounds = rbounds;
                b.ids = ident + r0; b.total_rows = nr; b.max_rows = r; b.rows = nr; b.dst = dn; b.ld_dst = NE;
                b.wtab = wt; b.woff = f.down_off;
                ctx.run(b, s);
            }
        };
        // the FP16 side: the rows to FP16, then f16_group experts at a time dequantized and their grouped products
        std::vector<int32_t> hb;
        std::vector<const void*> pg, pd;
        auto run16 = [&](int64_t r, int64_t n) {
            const int64_t R = n * r;
            gather_rows16(xs16, ident, x16, R, NE, s);
            for (int64_t e0 = 0; r <= direct && e0 < n; e0 += k::kIqGemmGroup) {   // gate and up rows interleaved
                const int g = (int) std::min<int64_t>(k::kIqGemmGroup, n - e0);
                const int64_t r0 = e0 * r, nr = g * r;
                pg.clear();
                pd.clear();
                for (int q = 0; q < g; ++q) {
                    pg.push_back(tab[(size_t) (e0 + q)]);
                    pd.push_back(tab[(size_t) (e0 + q)] + f.down_off);
                }
                k::iq_gemm_grouped_f16(f.gu_type, x16, pg.data(), FF, gu, 2 * FF, bounds + e0, g, r, 2 * FF, NE, s);
                swiglu(gu + r0 * 2 * FF, hh + r0 * FF, nr, FF, true, s, false, f.act, f.situ_beta, f.situ_linear_beta);
                k::f32_to_f16_bulk(hh + r0 * FF, h16 + r0 * FF, nr * FF, s);
                k::iq_gemm_grouped_f16(f.d_type, h16, pd.data(), 0, dn, NE, bounds + e0, g, r, NE, FF, s);
            }
            for (int64_t e0 = 0; r > direct && e0 < n; e0 += G16) {
                const int g = (int) std::min<int64_t>(G16, n - e0);
                const int64_t r0 = e0 * r, nr = g * r;
                if (f.has_gate && !mixed && g <= k::kIqDequantBatchMax) {
                    const void* batch_blobs[k::kIqDequantBatchMax];
                    for (int q = 0; q < g; ++q) batch_blobs[q] = tab[(size_t) (e0 + q)];
                    k::iq_dequant_experts_f16_batch_host(f.gu_type, f.d_type, batch_blobs, g, f.up_off, f.down_off, FF,
                                                         NE, dq_gu, gu_rows * NE, dq_d, NE * FF, s);
                } else {
                    for (int q = 0; q < g; ++q) {
                        const uint8_t* t = tab[(size_t) (e0 + q)];
                        uint16_t* gd = dq_gu + (size_t) q * gu_rows * NE;
                        uint16_t* dd = dq_d + (size_t) q * NE * FF;
                        if (!f.has_gate) {
                            k::dequant_f16(f.gu_type, t, 0, FF, NE, gd, s);
                            k::dequant_f16(f.d_type, t + f.down_off, 0, NE, FF, dd, s);
                        } else if (mixed) {
                            k::dequant_f16(f.gu_type, t, 0, FF, NE, gd, s);
                            k::dequant_f16(f.up_type, t + f.up_off, 0, FF, NE, gd + FF * NE, s);
                            k::dequant_f16(f.d_type, t + f.down_off, 0, NE, FF, dd, s);
                        } else {
                            k::iq_dequant_expert_f16(f.gu_type, t, t + f.up_off, FF, NE, gd, f.d_type, t + f.down_off,
                                                     dd, s);
                        }
                    }
                }
                if (!Gemm::f16_groups(x16, dq_gu, gu_rows * NE, gu, hb.data() + e0, g, gu_rows, NE, s))
                    k::xmx_gemm_grouped(x16, dq_gu, gu_rows * NE, gu, bounds + e0, g, r, gu_rows, NE, s);
                swiglu(gu + r0 * gu_rows, hh + r0 * FF, nr, FF, f.has_gate && !mixed, s, false, f.act, f.situ_beta,
                       f.situ_linear_beta);
                k::f32_to_f16_bulk(hh + r0 * FF, h16 + r0 * FF, nr * FF, s);
                if (!Gemm::f16_groups(h16, dq_d, NE * FF, dn, hb.data() + e0, g, NE, FF, s))
                    k::xmx_gemm_grouped(h16, dq_d, NE * FF, dn, bounds + e0, g, r, NE, FF, s);
            }
        };
        auto timed = [&](const std::function<void()>& run) { return ts.time_us(run); };
        // the warm-up's row bounds, before the first run16: the FP16 side reads hb on the HOST when the gemm path is
        // DP4a (no matrix engines, Gemm::f16_groups), so an empty hb there was a null read (the no-XMX startup's
        // SIGSEGV).  With matrix engines f16_groups returns before touching the bounds, which hid it.  The RS loop
        // below refills them for each row count.
        {
            hb.assign((size_t) GE + 1, 0);
            for (int64_t e = 0; e <= GE; ++e) hb[(size_t) e] = (int32_t) (e * RS[0]);
            std::vector<int32_t> rb((size_t) G8 + 1);
            for (int e = 0; e <= G8; ++e) rb[(size_t) e] = (int32_t) (e * RS[0]);
            if (!strata::gpu::copy_async(bounds, hb.data(), hb.size() * 4, s) ||
                !strata::gpu::copy_async(rbounds, rb.data(), rb.size() * 4, s) || !strata::gpu::stream_sync(s))
                return give_up("its row bounds could not be set");
        }
        // the GPU clocked up before the first timing: both sides at the fewest rows for 50 ms at least
        {
            const auto t0 = Clock::now();
            do {
                run8(RS[0], GE);
                run16(RS[0], GE);
                strata::gpu::stream_sync(s);
            } while (Clock::now() - t0 < std::chrono::milliseconds(50));
        }
        std::vector<std::pair<int64_t, double>> pts;
        std::string said;
        for (const int64_t r : RS) {
            if (r * G16 > RMAX) break;
            const int64_t n = experts_at(r);
            hb.assign((size_t) n + 1, 0);
            for (int64_t e = 0; e <= n; ++e) hb[(size_t) e] = (int32_t) (e * r);
            std::vector<int32_t> rb((size_t) G8 + 1);
            for (int e = 0; e <= G8; ++e) rb[(size_t) e] = (int32_t) (e * r);
            if (!strata::gpu::copy_async(bounds, hb.data(), hb.size() * 4, s) ||
                !strata::gpu::copy_async(rbounds, rb.data(), rb.size() * 4, s) || !strata::gpu::stream_sync(s))
                return give_up("its row bounds could not be set");
            // each side once (a new launch shape), then five in turn, the least of each
            timed([&] { run8(r, n); });
            timed([&] { run16(r, n); });
            double us8 = 1e30, us16 = 1e30;
            for (int t = 0; t < 5; ++t) {
                us8 = std::min(us8, timed([&] { run8(r, n); }));
                us16 = std::min(us16, timed([&] { run16(r, n); }));
            }
            us8 /= (double) n;   // an expert's
            us16 /= (double) n;
            char buf[64];
            std::snprintf(buf, sizeof buf, "%s%lld: %.1f/%.1f", said.empty() ? "" : ", ", (long long) r, us8, us16);
            said += buf;
            const double ratio = us8 / (us16 * 1.05);   // above 1: FP16 wins this count
            pts.emplace_back(r, ratio);
        }
        // Only hand large chunks over to dequantized FP16 when FP16 stays faster through the largest tested row count;
        // run8 itself can switch into its own fused FP16 WMMA form (kF16FirstClass) at larger row counts.
        if (!pts.empty() && pts.back().second > 1.0) {
            size_t loss_i = pts.size() - 1;
            while (loss_i > 0 && pts[loss_i - 1].second > 1.0) --loss_i;
            int64_t below = 0;
            if (loss_i > 0) {
                const auto [won, won_ratio] = pts[loss_i - 1];
                const auto [r, ratio] = pts[loss_i];
                const double t = -std::log(won_ratio) / (std::log(ratio) - std::log(won_ratio));
                below = octave_step(std::log2((double) won) + t * std::log2((double) r / (double) won));
            }
            std::fprintf(stderr, "xestrata: the experts' prompt products: int8 below %lld rows an expert, FP16 from "
                                 "there (us an expert int8/FP16 at rows %s)\n", (long long) below, said.c_str());
            return below;
        }
        std::fprintf(stderr, "xestrata: the experts' prompt products: int8 at every size (us an expert int8/FP16 at rows %s)\n",
                     said.c_str());
        return INT64_MAX;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "xestrata: timing the experts' prompt products: %s; %s\n", e.what(),
                     fallback == 0 ? "the FP16 path" : "the int8 products");
        return fallback;
    }
}

int64_t int8_rows_below(const kernels::cpu::NativeFmt& f, size_t blob, int64_t fallback, const ExpertLaunches& launches) {
    // kept a GPU, format and launch shape: a model opened again in the same process (an image's text encoder, after
    // each image) takes what the first open measured
    struct Kept {
        std::mutex m;
        std::map<std::tuple<int, int, int, int64_t, int64_t, size_t, size_t, size_t, int64_t, int, int, bool, bool, int>,
                 int64_t>
            of;
    };
    static core::PerDevice<std::shared_ptr<Kept>> per_device;
    Kept& kept = *per_device.get(core::Runtime::get().device(), [] { return std::make_shared<Kept>(); });
    const auto key = std::make_tuple(f.gu_type, f.up_type, f.d_type, f.n_ff, f.n_embd, f.up_off, f.down_off, blob,
                                     launches.n_expert, launches.int8_group, launches.f16_group, launches.int8_gathers,
                                     f.has_gate, f.act);
    std::lock_guard<std::mutex> lock(kept.m);
    if (const auto it = kept.of.find(key); it != kept.of.end()) return it->second;
    const int64_t below = time_int8_rows_below(f, blob, fallback, launches);
    kept.of.emplace(key, below);
    return below;
}

void iota(int32_t* dst, int64_t n, void* stream) {
    if (n > 0) Q(stream).parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> i) { dst[i] = (int32_t) i[0]; });
}

}  // namespace strata::prefill::mmq
