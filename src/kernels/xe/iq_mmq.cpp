// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/kernels/xe/iq_mmq.cpp - see include/strata/kernels/iq_mmq.hpp.
//
// The weights' values and scales follow llama.cpp's dequantizers (ggml/src/ggml-quants.c, dequantize_row_*; MIT
// license, third_party/main/ggml/LICENSE, quoted in iq_kernels.cpp): a block of 32 values (16 for IQ2_XS, IQ2_S and
// IQ1_M) is its grid or table bytes, signed, times d and the block's scale (IQ1_M's values times 8, its scales over 8).
// Q8_0, Q5_0 and Q6_K (dequantize_row_q8_0, _q5_0, _q6_K) are their bytes, Q5_0's 5-bit values less 16 and Q6_K's
// 6-bit values less 32, times d and the scale of each 16.  Q4_K and Q5_K (dequantize_row_q4_K, _q5_K) are their 4- or
// 5-bit values times d sc, less dmin m: a block's product is d sc times the int8 sum, less dmin m times the
// activations' block sum, which the activations carry beside their scales (q8_1's s).  The activations are rounded as its q8_1 (amax / 127 a block of 32).
//
// A work-group takes a tile of one expert's rows (16, 32 or 64, by the group's largest) and 128 of its outputs, K 128
// values a step: the step's activation rows copied to local memory, the weight rows decoded there (a work-item a block
// of 32), then each sub-group's tiles multiplied a block at a time into int32 accumulators, which are scaled by the
// block's two scales into FP32 ones.  joint_matrix_apply gives a lane its elements but not where they sit in the tile,
// so the scales come as tiles too: loaded with stride 0, a column of one row's scale and a row of one output's, and
// multiplied element by element with the int32 tile (iq_mmq_usable checks that an int32 tile and an FP32 one hold
// their elements in the same order).  Intel's XMX take tiles of 8 x N x 32 on N lanes instead (intel_body), RDNA3 and
// RDNA4 their WMMA instructions.
// The activations' blocks are q8_act.hpp's (iq_mmq_quantize).
//
// In source files of their own, so their kernels are in device images apart from the Intel-only ones: the kernels and
// their launches are iq_mmq_kernels.hpp's, the types' by_rows split over this source and iq_mmq_part<1..14>.cpp
// (STRATA_IQ_MMQ_TYPES_<n>).  The state they share (the parts' buffer, the forms chosen for the GPU, Intel's XMX
// shape) is this source's alone.
#include "iq_mmq_kernels.hpp"
#include "strata/core/gpu.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/tune_cache.hpp"
#include "qsa_prompt_attn_esimd.hpp"
#define STRATA_DEVICE_ARCH_TAG_TU xe_iq_mmq
#include "strata/kernels/device_arch_tag.hpp"

namespace strata::kernels {
namespace {

// The parts' buffer of a queue (iq_mmq_split_reserve), for one expert's few rows with K in parts (launch): the
// queue's own belonging (Runtime::queue_item), freed when its stream is destroyed - keyed by the bare queue address
// it would outlive the queue and meet the next one there
struct SplitBuf {
    explicit SplitBuf(sycl::queue& q) : q(q) {}
    ~SplitBuf() {
        if (p != nullptr) {
            sycl::free(p, q);
            core::graph_epoch_bump();   // a recorded step may hold the old one
        }
    }
    sycl::queue q;
    std::mutex mu;
    float* p = nullptr;
    size_t n = 0;
};

// Per-queue compact tile-run map buffer for iq_mmq_grouped (E1 zero-sync, E2 imbalanced-MoE padding elimination, and
// 2-bucket cold/hot splitting).  Two independent slots allow cold (1..2 rows) and hot (>= 3 rows) launches to overlap
// on the same stream without aliasing run-map memory.
// Tracked via gpu::alloc_device/gpu::free with graph_epoch_bump() on reallocation/destruction (W0-3/W0-4).
struct RunMapBuf {
    struct Slot {
        uint64_t* entries = nullptr;
        uint32_t* count = nullptr;
        int64_t cap = 0;
    };
    explicit RunMapBuf(sycl::queue& q) : q(q) {}
    ~RunMapBuf() {
        for (Slot& s : slots) {
            if (s.entries != nullptr) {
                gpu::free(s.entries);
                core::graph_epoch_bump();
            }
            if (s.count != nullptr) {
                gpu::free(s.count);
                core::graph_epoch_bump();
            }
        }
    }
    sycl::queue q;
    std::mutex mu;
    Slot slots[2]{};
};

struct RunMapBucketFilter {
    bool active = false;
    int slot = 0;
    int32_t min_cnt = 1;
    int32_t max_cnt = std::numeric_limits<int32_t>::max();
    int64_t real_rows = 0;
};
thread_local RunMapBucketFilter t_bucket_filter{};

struct ScopedRunMapBucketFilter {
    RunMapBucketFilter prev;
    explicit ScopedRunMapBucketFilter(const RunMapBucketFilter& next) noexcept : prev(t_bucket_filter) {
        t_bucket_filter = next;
    }
    ~ScopedRunMapBucketFilter() noexcept { t_bucket_filter = prev; }
    ScopedRunMapBucketFilter(const ScopedRunMapBucketFilter&) = delete;
    ScopedRunMapBucketFilter& operator=(const ScopedRunMapBucketFilter&) = delete;
};

bool ab_iq_mmq_2bucket_enabled() noexcept {
    static const bool on = [] {
        if (const char* v = strata::env_get("AB_IQ_MMQ_2BUCKET"); v != nullptr && v[0] != '\0') {
            return !(v[0] == '0' && v[1] == '\0');
        }
        if (const char* all = strata::env_get("AB_ALL"); all != nullptr && all[0] == '0' && all[1] == '\0') {
            return false;
        }
        return true;
    }();
    return on;
}

// Whether an int32 accumulator of Intel's 8 x N shape holds, in lane l, column l with element i in row i (the order
// intel_body applies the scales in): 1 when it does.
template<int IS>
struct IntelLayoutCheck {
    static constexpr int N = IS == 1 ? 16 : 8;
    sycl::local_accessor<int32_t, 1> pi;
    int* out;
    void operator()(sycl::nd_item<1> it) const {
#if STRATA_IQ_MMQ_INTEL
        const auto sg = it.get_sub_group();
        const int lid = (int) it.get_local_id(0);
        for (int i = lid; i < 8 * N; i += N) pi[i] = i;
        sycl::group_barrier(it.get_group());
        mx::joint_matrix<sycl::sub_group, int32_t, mx::use::accumulator, 8, N> a;
        mx::joint_matrix_load(sg, a, pi.template get_multi_ptr<sycl::access::decorated::no>(), N, mx::layout::row_major);
        int bad = 0, i = 0;
        mx::joint_matrix_apply(sg, a, [&](int32_t& v) { bad |= v != i * N + lid; ++i; });
        bad |= i != 8;
        bad = sycl::reduce_over_group(sg, bad, sycl::bit_or<int>());
        if (lid == 0) *out = bad ? 0 : 1;
#else
        (void) it;
#endif
    }
    auto get(syclex::properties_tag) const { return syclex::properties{syclex::sub_group_size<STRATA_SUB_GROUP(N)>}; }
};

// Intel's int8 XMX shape the device reports at its sub-group size, its local memory and work-group size permitting
// intel_body, and its accumulators laid out as intel_body reads them: 1 Xe2's (8 x 16 x 32 on 16 lanes), 2 Xe-HPG's (8
// x 8 x 32 on 8), else 0.  STRATA_NO_XMX=1: 0.
template<int IS>
bool intel_fits(sycl::queue& q) {
    const sycl::device d = q.get_device();
    using Big = Kernel<17, 2, 2, false, false, IS>;
    const size_t local = std::max<size_t>(Big::LOCAL, Kernel<12, 2, 2, false, false, IS>::LOCAL);
    if (d.get_info<sycl::info::device::local_mem_size>() < local ||
        d.get_info<sycl::info::device::max_work_group_size>() < (size_t) Big::NSG * SG)
        return false;
    try {   // the large register file (intel_body's properties), as xmx_gemm.cpp's large_grf_ok checks it
        (void) sycl::get_kernel_bundle<sycl::bundle_state::executable>(q.get_context(), {d},
                                                                       {sycl::get_kernel_id<Big>()});
        return true;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "xestrata: the int8 XMX products do not build for this GPU (%s)\n", e.what());
        return false;
    }
}
template<int IS>
bool intel_layout_ok(sycl::queue& q) {
    int* out = sycl::malloc_device<int>(1, q);
    if (out == nullptr) return false;
    int res = 0;
    try {
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<int32_t, 1> pi(sycl::range<1>((size_t) 8 * IntelLayoutCheck<IS>::N), h);
            h.parallel_for(sycl::nd_range<1>(IntelLayoutCheck<IS>::N, IntelLayoutCheck<IS>::N), IntelLayoutCheck<IS>{pi, out});
        });
        q.memcpy(&res, out, sizeof(int)).wait();
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "xestrata: the int8 XMX layout check did not run (%s)\n", e.what());
        res = 0;
    }
    sycl::free(out, q);
    return res == 1;
}
// Whether a product on Intel's XMX takes the sub-group form (intel_reg_body) before the work-group one (intel_body),
// by its type, N, K, whether it is one expert's (a dense product) and the class of the rows its experts average
// (powers of two, 8 to 256).  Neither wins everywhere: B70 (2026-11-10), 16 experts of r rows, llm-jp-4.1's Q4_K_M
// and Qwen3.8's IQ2_XS, the sub-group form at 32 rows 425 and 256 us against 504 and 346, at 8 rows 292 and 156
// against 209 and 194, at 64 rows 652 and 435 against 538 and 361.  So the two are timed for each class when the
// engine warms up (iq_mmq_choose_forms), not inside a prompt, and kept for the GPU (the sub-group form 5% faster or
// more, so that a near tie does not flip from start to start); a product not timed there takes the work-group form.
// XESTRATA_IQ_MMQ_SUB_GROUP=1 or 0 takes one form.
struct SgChoice {
    std::mutex mu;
    std::map<std::tuple<int, int, bool, int64_t, int64_t>, bool> picks;
};
SgChoice& sg_choice(sycl::queue& q) {
    static core::PerDevice<std::shared_ptr<SgChoice>> per_device;
    return *per_device.get(q.get_device(), [] { return std::make_shared<SgChoice>(); });
}
// top: the last class (log2 of its rows), which takes every larger mean too
int rows_class(int64_t mean_rows, int top = 8) {
    int r = 3;   // 8 rows and fewer
    while (r < top && ((int64_t) 1 << r) < mean_rows) ++r;
    return r;
}
thread_local bool t_choosing = false;   // inside iq_mmq_choose_forms: a class not chosen yet is timed
// The choice between two forms of a product for its class (sg_choice's key), kept for the GPU: `first` timed against
// `second` inside iq_mmq_choose_forms and taken where it is 5% faster or more; a class not timed takes `second`.
bool timed_first(sycl::queue& q, int ty, int64_t mean_rows, int n, int64_t N, int64_t K, int top,
                 const std::function<sycl::event()>& first, const std::function<sycl::event()>& second) {
    SgChoice& c = sg_choice(q);
    const auto key = std::make_tuple(ty, rows_class(mean_rows, top), n == 1, N, K);
    {
        std::lock_guard<std::mutex> lock(c.mu);
        if (const auto it = c.picks.find(key); it != c.picks.end()) return it->second;
    }
    if (!t_choosing) return false;
    double a_s = 0, b_s = 0;
    const auto time = [&](const std::function<sycl::event()>& f) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 3; ++i) f();
        q.wait_and_throw();
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / 3;
    };
    try {
        q.wait_and_throw();
        first();   // each once first: its kernel's build
        second();
        q.wait_and_throw();
        a_s = time(first);
        b_s = time(second);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "xestrata: timing the int8 expert products' forms: %s\n", e.what());
        a_s = b_s = 0;
    }
    const bool pick = a_s > 0 && b_s > 0 && a_s * 1.05 < b_s;
    std::lock_guard<std::mutex> lock(c.mu);
    if (a_s > 0 && b_s > 0) c.picks[key] = pick;
    return pick;
}
constexpr int kF16TopClass = 10, kF16FirstClass = 8;
constexpr int kTallKey = 1 << 30;
constexpr int kEpF16Key = 1 << 29;

bool shape_reported(const sycl::device& d) {
    if (!xe::has_sub_group(d, (size_t) SG)) return false;
    for (const auto& c : matrix_combinations(d)) {
        const bool m = c.msize == (size_t) TM || (c.msize == 0 && c.max_msize >= (size_t) TM);
        const bool n = c.nsize == (size_t) TN || (c.nsize == 0 && c.max_nsize >= (size_t) TN);
        const bool k = c.ksize == (size_t) TK || (c.ksize == 0 && c.max_ksize >= (size_t) TK);
        if (c.atype == mx::matrix_type::sint8 && c.btype == mx::matrix_type::sint8 &&
            c.ctype == mx::matrix_type::sint32 && c.dtype == mx::matrix_type::sint32 && m && n && k)
            return true;
    }
    return false;
}

// The positions a lane's int32 accumulator elements take against those of its FP32 one, walked together as the
// products walk them: 1 when every pair agrees.
struct LayoutCheck {
    sycl::local_accessor<int32_t, 1> pi;
    sycl::local_accessor<float, 1> pf;
    int* out;
    void operator()(sycl::nd_item<1> it) const {
        if constexpr (!built<0>()) {
            (void) it;
        } else {
#if STRATA_IQ_MMQ_MATRIX
            const auto sg = it.get_sub_group();
            const int lid = (int) it.get_local_id(0);
            for (int i = lid; i < TM * TN; i += SG) { pi[i] = i; pf[i] = (float) i; }
            sycl::group_barrier(it.get_group());
            mx::joint_matrix<sycl::sub_group, int32_t, mx::use::accumulator, TM, TN> a;
            mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, TM, TN> b;
            mx::joint_matrix_load(sg, a, pi.template get_multi_ptr<sycl::access::decorated::no>(), TN, mx::layout::row_major);
            mx::joint_matrix_load(sg, b, pf.template get_multi_ptr<sycl::access::decorated::no>(), TN, mx::layout::row_major);
            int bad = 0, n = 0;
            mx::joint_matrix_apply(sg, b, a, [&](float& f, int32_t& v) { bad |= (int) f != v; ++n; });
            bad |= n != NE;
            bad = sycl::reduce_over_group(sg, bad, sycl::bit_or<int>());
            if (lid == 0) *out = bad ? 0 : 1;
#endif
        }
    }
    auto get(syclex::properties_tag) const { return syclex::properties{syclex::sub_group_size<STRATA_SUB_GROUP(SG)>}; }
};


}  // namespace
}  // namespace strata::kernels

namespace strata::kernels::iq_mmq_xe {
// The queue's reserved parts' buffer when it holds `floats`, else null
float* part_buffer(sycl::queue& q, size_t floats) {
    SplitBuf& b = core::Runtime::of_queue(q).queue_item<SplitBuf>(q);
    std::lock_guard<std::mutex> lock(b.mu);
    return b.n >= floats ? b.p : nullptr;
}

int intel_shape_of(sycl::queue& q) {
    static core::PerDevice<int> per_device;
    return per_device.get(q.get_device(), [&q] {
        if (no_xmx()) return 0;
        const sycl::device d = q.get_device();
        const auto combos = matrix_combinations(d);
        for (int is = 1; is <= 2; ++is) {
            const size_t n = is == 1 ? 16 : 8;
            if (!xe::has_sub_group(d, n)) continue;
            bool rep = false;
            for (const auto& c : combos) {
                const bool m = c.msize == 8 || (c.msize == 0 && c.max_msize >= 8);
                const bool nn = c.nsize == n || (c.nsize == 0 && c.max_nsize >= n);
                const bool k = c.ksize == 32 || (c.ksize == 0 && c.max_ksize >= 32);
                rep = rep || (c.atype == mx::matrix_type::sint8 && c.btype == mx::matrix_type::sint8 &&
                              c.ctype == mx::matrix_type::sint32 && c.dtype == mx::matrix_type::sint32 && m && nn && k);
            }
            if (!rep || !(is == 1 ? intel_fits<1>(q) : intel_fits<2>(q))) continue;
            if (is == 1 ? intel_layout_ok<1>(q) : intel_layout_ok<2>(q)) return is;
            std::fprintf(stderr, "xestrata: the GPU's int8 XMX accumulators are laid out otherwise: the experts' prompt "
                                 "products do not take them\n");
        }
        return 0;
    });
}

bool intel_sub_group_first(sycl::queue& q, int ty, int64_t mean_rows, int n, int64_t N, int64_t K,
                           const std::function<sycl::event()>& sg, const std::function<sycl::event()>& wg) {
    static const char* const env = strata::env_get("IQ_MMQ_SUB_GROUP");
    if (env != nullptr && (env[0] == '0' || env[0] == '1')) return env[0] == '1';
    return timed_first(q, ty, mean_rows, n, N, K, 8, sg, wg);
}

// Whether an expert group's product on RDNA3's or RDNA4's WMMA takes the FP16 form (iq_mmq_f16_grouped: the weights
// dequantized to FP16 in local memory, the int8 activations times their scales) before the int8 one: timed for the
// classes of 512 and 1024 rows an expert (the last takes every larger mean) as Intel's two forms are
// (iq_mmq_choose_forms; the first takes 257 rows on), and taken where it is 5% faster; fewer rows keep the int8 form
// untimed.  RX 9060 XT (2026-11-13, Qwen3.8-Flash-Next IQ3_XXS, generate, three starts each): a 32K prompt (about 1000
// rows an expert) 1209-1211 tok/s with the int8 form, 1249-1259 with this choice, 1259 with the FP16 form at every
// class; a 4K prompt (about 110) 949-952, 948-950 and 915-930.  The two give other last bits (FP16 products against
// exact int8 sums), so a class may answer otherwise from GPU to GPU, not from start to start (kept for the GPU).
// XESTRATA_IQ_MMQ_F16: unset, by the timing; 0, never; 1, at every class where it runs.
int f16_env() {
    static const int v = [] {
        const char* e = strata::env_get("IQ_MMQ_F16");
        return e == nullptr || e[0] == '\0' ? -1 : (int) std::strtol(e, nullptr, 10) != 0;
    }();
    return v;
}
bool f16_first(sycl::queue& q, int ty, int64_t mean_rows, int n, int64_t N, int64_t K,
               const std::function<sycl::event()>& f16, const std::function<sycl::event()>& i8) {
    if (f16_env() >= 0) return f16_env() == 1;
    if (rows_class(mean_rows, kF16TopClass) < kF16FirstClass) return false;
    const bool timing = t_choosing;
    const bool pick = timed_first(q, ty, mean_rows, n, N, K, kF16TopClass, f16, i8);
    if (timing && pick)
        std::fprintf(stderr, "xestrata: the experts' int8 products of type %d (%lld x %lld) take the FP16 form at %lld rows "
                             "an expert (timed faster; XESTRATA_IQ_MMQ_F16=0 keeps the int8 one)\n",
                     ty, (long long) N, (long long) K, (long long) mean_rows);
    return pick;
}
bool f16_ep_first(sycl::queue& q, int ty, int64_t mean_rows, int n, int64_t N, int64_t K) {
    if (f16_env() >= 0) return f16_env() == 1;
    if (rows_class(mean_rows, kF16TopClass) < kF16FirstClass) return false;
    SgChoice& c = sg_choice(q);
    const auto key = std::make_tuple(ty ^ kEpF16Key, rows_class(mean_rows, kF16TopClass), n == 1, N, K);
    std::lock_guard<std::mutex> lock(c.mu);
    const auto it = c.picks.find(key);
    return it != c.picks.end() && it->second;
}

// Whether an expert group's int8 product on RDNA3's or RDNA4's WMMA takes the 128-row tile (a work-group of 16
// sub-groups, each the 64-row tile's share) before the 64-row one, for its class of rows above 64 (timed when the
// engine warms up, as f16_first's; a class not timed takes the 64-row tile).  Neither wins everywhere: RX 9060 XT
// (2026-11-26), 16 experts of r rows, us at 256 / 512 / 1024 rows: Q4_K's 4096 x 2048 gate/up 594 / 1101 / 2138 against
// 753 / 1462 / 2972, IQ2_XS's 1280 x 2560 1259 / 2526 / 5189 against 1084 / 2090 / 4327, Q6_K's 2048 x 512 down 517 /
// 990 / 1928 against 418 / 800 / 1597.  Its own key apart from f16_first's (the type's bits above).
bool wmma_tall_first(sycl::queue& q, int ty, int64_t mean_rows, int n, int64_t N, int64_t K,
                     const std::function<sycl::event()>& tall, const std::function<sycl::event()>& mid) {
    return timed_first(q, ty ^ kTallKey, mean_rows, n, N, K, kF16TopClass, tall, mid);
}

// The fixed-point products' tiles: a sub-group's rows halved (twice the sub-groups for the tile), so its int64 sums fit
// its registers.  XESTRATA_IQ_MMQ_FX_SPLIT=0: the int8 products' shapes (an experiment, measured on the RX 8060S only)
bool fx_split() {
    static const bool on = [] {
        const char* v = strata::env_get("IQ_MMQ_FX_SPLIT");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}

bool moe_large_m_enabled_impl() noexcept {
    static const bool on = strata::env_auto("MOE_LARGE_M") != 0;
    return on;
}

static bool ensure_run_map_slot(RunMapBuf::Slot& s, sycl::queue& q, int64_t need) {
    if (need <= 0) return false;
    if (s.entries != nullptr && s.count != nullptr && s.cap >= need) return true;
    q.wait();
    const core::OnDevice on(core::Runtime::of_queue(q).ordinal());
    if (s.count == nullptr) {
        s.count = static_cast<uint32_t*>(gpu::alloc_device(sizeof(uint32_t)));
        if (s.count == nullptr) return false;
    }
    if (s.cap < need) {
        const int64_t alloc_cap = std::max<int64_t>(need, s.cap > 0 ? s.cap * 2 : 512);
        auto* next = static_cast<uint64_t*>(gpu::alloc_device(static_cast<size_t>(alloc_cap) * sizeof(uint64_t)));
        if (next == nullptr) {
            next = static_cast<uint64_t*>(gpu::alloc_device(static_cast<size_t>(need) * sizeof(uint64_t)));
            if (next == nullptr) return false;
            if (s.entries != nullptr) {
                gpu::free(s.entries);
                core::graph_epoch_bump();
            }
            s.entries = next;
            s.cap = need;
            return true;
        }
        if (s.entries != nullptr) {
            gpu::free(s.entries);
            core::graph_epoch_bump();
        }
        s.entries = next;
        s.cap = alloc_cap;
    }
    return true;
}

static bool ensure_run_map_buf(RunMapBuf& b, sycl::queue& q, int64_t need, int slot = 0) {
    return ensure_run_map_slot(b.slots[slot & 1], q, need);
}

RunMap build_run_map(sycl::queue& q, const int32_t* bounds, int n, int64_t rows, int wm) {
    if (bounds == nullptr || n <= 0 || rows <= 0 || wm <= 0) return {};
    const RunMapBucketFilter bf = t_bucket_filter;
    const int slot = bf.active ? (bf.slot & 1) : 0;
    const int64_t eff_rows = (bf.active && bf.real_rows > 0) ? bf.real_rows : rows;
    const int32_t min_cnt = bf.active ? bf.min_cnt : 1;
    const int32_t max_cnt = bf.active ? bf.max_cnt : std::numeric_limits<int32_t>::max();
    const int64_t cap = (bf.active && max_cnt <= wm)
                            ? (std::min<int64_t>(eff_rows, static_cast<int64_t>(n)) + 1)
                            : (std::min<int64_t>(eff_rows, static_cast<int64_t>(n)) + eff_rows / wm + 1);
    RunMapBuf& b = core::Runtime::of_queue(q).queue_item<RunMapBuf>(q);
    uint64_t* entries = nullptr;
    uint32_t* count = nullptr;
    {
        std::lock_guard<std::mutex> lock(b.mu);
        if (!ensure_run_map_buf(b, q, cap, slot)) return {};
        entries = b.slots[slot].entries;
        count = b.slots[slot].count;
    }
    const size_t scan_wg = std::min<size_t>(256, q.get_device().get_info<sycl::info::device::max_work_group_size>());
    q.parallel_for(sycl::nd_range<1>(scan_wg, scan_wg), [=](sycl::nd_item<1> it) {
        const auto grp = it.get_group();
        const int64_t lid = static_cast<int64_t>(it.get_local_id(0));
        const int64_t wgsz = static_cast<int64_t>(it.get_local_range(0));
        uint32_t carry = 0u;
        // Two-pass LPT ordering: emit multi-tile (hot) experts before single-tile (cold) experts to reduce wave-tail bubbles.
        for (int pass = 0; pass < 2; ++pass) {
            for (int64_t base = 0; base < n; base += wgsz) {
                const int64_t ex = base + lid;
                uint32_t nt = 0u;
                if (ex < n) {
                    const int32_t cnt = bounds[ex + 1] - bounds[ex];
                    if (cnt >= min_cnt && cnt <= max_cnt) {
                        const uint32_t tiles = static_cast<uint32_t>((cnt + wm - 1) / wm);
                        if ((pass == 0) ? (tiles > 1u) : (tiles == 1u)) nt = tiles;
                    }
                }
                const uint32_t exc = sycl::exclusive_scan_over_group(grp, nt, 0u, sycl::plus<uint32_t>());
                const uint32_t sum = sycl::reduce_over_group(grp, nt, sycl::plus<uint32_t>());
                const uint32_t out0 = carry + exc;
                for (uint32_t t = 0u; t < nt; ++t) {
                    const uint32_t dst_i = out0 + t;
                    if (static_cast<int64_t>(dst_i) < cap) {
                        entries[dst_i] = static_cast<uint64_t>(static_cast<uint32_t>(ex)) |
                                         (static_cast<uint64_t>(t * static_cast<uint32_t>(wm)) << 32);
                    }
                }
                carry += sum;
                sycl::group_barrier(grp);
            }
        }
        if (lid == 0) count[0] = carry < static_cast<uint32_t>(cap) ? carry : static_cast<uint32_t>(cap);
    });
    return {entries, count, cap};
}

// Compute-core count estimate derived solely from device capability queries (max_compute_units and the selected
// matrix sub-group width, never GPU model or vendor strings).  Sub-group 16/8 devices report fine-grained execution
// units (8/16 per core), whereas sub-group 32 devices report CUs/SMs directly.
int64_t core_spread_target(const sycl::device& d, int is) {
    static core::PerDevice<int64_t> per_device;
    const int64_t cu = per_device.get(d, [&d] {
        return std::max<int64_t>(1, (int64_t) d.get_info<sycl::info::device::max_compute_units>());
    });
    const int64_t div = is == 1 ? 8 : is == 2 ? 16 : 1;
    return std::max<int64_t>(1, cu / div);
}

// XESTRATA_IQ_MMQ_SMALL_WG=0 disables small work-group core-spreading (WN=64, 4 sub-groups on SG16) for A/B testing;
// =force also enables it on SG32 (NSGN=2 -> 2 waves/WG) for cross-architecture A/B probing.
int small_wg_mode() {
    static const int mode = [] {
        const char* v = strata::env_get("IQ_MMQ_SMALL_WG");
        if (v == nullptr) return 1;
        if (v[0] == '0') return 0;
        if (v[0] == 'f' || v[0] == '2') return 2;
        return 1;
    }();
    return mode;
}

bool want_small_wg(sycl::queue& q, int is, int n, int64_t w_rows, int64_t max_rows) {
    const int mode = small_wg_mode();
    if (mode == 0 || max_rows > 16 || w_rows < 64) return false;
    // Default (mode==1): enable only on matrix sub-group width <= 16 (is != 0, where NSGN=2 keeps >=4 sub-groups/WG;
    // on SG32 WMMA, NSGN=2 drops to 2 waves/WG and regressed 15-30% on RX 9060 XT) and only where WN=64 places
    // >= 2 WGs per core so Split-K combine overhead is eliminated without under-populating cores (B70 N=4096 o_proj
    // M=8..16: Q4_0 90.6 -> 62.8 us [+44%], Q4_K 95.7 -> 80.5 us [+19%]; N=2048/2560 keep WN=128 + Split-K).
    if (mode == 1 && is == 0) return false;
    const int64_t cores = core_spread_target(q.get_device(), is);
    const int64_t wg_128 = (int64_t) std::max(n, 1) * ((w_rows + 127) / 128);
    const int64_t wg_64 = (int64_t) std::max(n, 1) * ((w_rows + 63) / 64);
    if (mode == 2) return wg_128 < 2 * cores;
    return wg_128 < 2 * cores && wg_64 >= 2 * cores;
}

// Small-M (M <= 32) predicated-guard SLM Split-K (KS=4, WN=32, 128-GRF) on SG16 matrix engines: eliminates global
// partial-buffer traffic and the second combine kernel when WN=128 would place fewer than 2 WGs per compute core.
bool want_slm_splitk(sycl::queue& q, int is, int n, int64_t w_rows, int64_t w_cols, int64_t max_rows) {
    if (is != 1 || max_rows > 32 || w_rows <= 0 || w_cols < 256) return false;
    const int64_t cores = core_spread_target(q.get_device(), is);
    const int64_t wg_128 = (int64_t) std::max(n, 1) * ((w_rows + 127) / 128);
    return wg_128 < 2 * cores;
}

// Xe2+ native s4 ESIMD DPAS path for Q4_0 inside iq_mmq_grouped: automatic by default on devices reporting
// s4_dpas16 for tall-M / wide-N shapes where it beats XMX s8 (B70: 4096x4096 M=256..1024 +12-26%, 10240x2560
// M=16..512 +9-23%), while small-M narrow-N keeps KernelSlmSplitK.  XESTRATA_IQ_MMQ_S4_ESIMD=0 disables it; =1
// forces it on every Q4_0 shape for A/B testing.
bool s4_esimd_try(sycl::queue& q, const void* w, const uint8_t* const* wtab, size_t woff, size_t expert_bytes,
                  int64_t w_rows, int64_t w_cols, int n, const void* xq, int64_t total_rows, const int32_t* bounds,
                  int64_t max_rows, const int32_t* ids, float* dst, int64_t ld_dst, sycl::event& e) {
    static const int mode = [] {
        const char* v = strata::env_get("IQ_MMQ_S4_ESIMD");
        if (v == nullptr || v[0] == '\0') return 2;
        return v[0] == '0' ? 0 : 1;
    }();
    if (mode == 0) return false;
    if (mode == 2) {
        if (want_slm_splitk(q, 1, n, w_rows, w_cols, max_rows)) return false;
        const int64_t cores = core_spread_target(q.get_device(), 1);
        const int64_t wg_128 = (int64_t) std::max(n, 1) * ((w_rows + 127) / 128);
        const int64_t wg_64x128 = (int64_t) std::max(n, 1) * ((max_rows + 63) / 64) * ((w_rows + 127) / 128);
        if (!((max_rows >= 128 && wg_64x128 >= 2 * cores) || (max_rows >= 16 && wg_128 >= 2 * cores))) return false;
    }
    const auto* x8 = static_cast<const int8_t*>(xq);
    const auto* xs = reinterpret_cast<const float*>(x8 + total_rows * w_cols);
    return xe::iq_mmq_q4_0_esimd(q, static_cast<const uint8_t*>(w), wtab, woff, expert_bytes, w_rows, w_cols, n, x8,
                                 xs, total_rows, bounds, max_rows, ids, dst, ld_dst, e);
}

}  // namespace strata::kernels::iq_mmq_xe

namespace strata::kernels {
namespace {
// type t's product, in the source its part is in (STRATA_IQ_MMQ_TYPES_<n>)
sycl::event product(sycl::queue& q, int t, const iq_mmq_xe::Product& p, const IqMmqSwiglu* ep, bool* declined) {
#define STRATA_MMQ_OWN(TY) case TY: return product_of<TY>(q, p, ep, declined);
#define STRATA_MMQ_PART(TY) case TY:
    switch (t) {
        STRATA_IQ_MMQ_TYPES_0(STRATA_MMQ_OWN)
        STRATA_IQ_MMQ_TYPES_1(STRATA_MMQ_PART) return iq_mmq_xe::part1(q, t, p, ep, declined);
        STRATA_IQ_MMQ_TYPES_2(STRATA_MMQ_PART) return iq_mmq_xe::part2(q, t, p, ep, declined);
        STRATA_IQ_MMQ_TYPES_3(STRATA_MMQ_PART) return iq_mmq_xe::part3(q, t, p, ep, declined);
        STRATA_IQ_MMQ_TYPES_4(STRATA_MMQ_PART) return iq_mmq_xe::part4(q, t, p, ep, declined);
        STRATA_IQ_MMQ_TYPES_5(STRATA_MMQ_PART) return iq_mmq_xe::part5(q, t, p, ep, declined);
        STRATA_IQ_MMQ_TYPES_6(STRATA_MMQ_PART) return iq_mmq_xe::part6(q, t, p, ep, declined);
        STRATA_IQ_MMQ_TYPES_7(STRATA_MMQ_PART) return iq_mmq_xe::part7(q, t, p, ep, declined);
        STRATA_IQ_MMQ_TYPES_8(STRATA_MMQ_PART) return iq_mmq_xe::part8(q, t, p, ep, declined);
        STRATA_IQ_MMQ_TYPES_9(STRATA_MMQ_PART) return iq_mmq_xe::part9(q, t, p, ep, declined);
        STRATA_IQ_MMQ_TYPES_10(STRATA_MMQ_PART) return iq_mmq_xe::part10(q, t, p, ep, declined);
        STRATA_IQ_MMQ_TYPES_11(STRATA_MMQ_PART) return iq_mmq_xe::part11(q, t, p, ep, declined);
        STRATA_IQ_MMQ_TYPES_12(STRATA_MMQ_PART) return iq_mmq_xe::part12(q, t, p, ep, declined);
        STRATA_IQ_MMQ_TYPES_13(STRATA_MMQ_PART) return iq_mmq_xe::part13(q, t, p, ep, declined);
        STRATA_IQ_MMQ_TYPES_14(STRATA_MMQ_PART) return iq_mmq_xe::part14(q, t, p, ep, declined);
        default:
            if (ep != nullptr) *declined = true;
            return {};
    }
#undef STRATA_MMQ_PART
#undef STRATA_MMQ_OWN
}
}  // namespace

bool iq_mmq_usable(sycl::queue& q) {
    static core::PerDevice<bool> per_device;
    return per_device.get(q.get_device(), [&q] {
        if (no_xmx()) return false;
        const sycl::device d = q.get_device();
        const bool wmma = xe::amd_wmma(d);   // its int8 WMMA: the STRATA_IQ_MMQ_WMMA body
        if (!wmma && !shape_reported(d)) return intel_shape_of(q) != 0;   // Intel's XMX shapes (intel_body)
        using Big = Kernel<16, 2, 2>;
        if (d.get_info<sycl::info::device::local_mem_size>() < (size_t) Big::LOCAL ||
            d.get_info<sycl::info::device::max_work_group_size>() < (size_t) Big::NSG * SG)
            return false;
        if (wmma) return true;   // its layout is the WMMA instructions' own, written out in the kernel
        int* out = sycl::malloc_device<int>(1, q);
        if (out == nullptr) return false;
        int res = 0;
        try {
            q.submit([&](sycl::handler& h) {
                sycl::local_accessor<int32_t, 1> pi(sycl::range<1>((size_t) TM * TN), h);
                sycl::local_accessor<float, 1> pf(sycl::range<1>((size_t) TM * TN), h);
                h.parallel_for(sycl::nd_range<1>(SG, SG), LayoutCheck{pi, pf, out});
            });
            q.memcpy(&res, out, sizeof(int)).wait();
        } catch (const sycl::exception& e) {
            std::fprintf(stderr, "xestrata: the int8 expert products' layout check did not run (%s)\n", e.what());
            res = 0;
        }
        sycl::free(out, q);
        if (!res) std::fprintf(stderr, "xestrata: the GPU's int8 and FP32 accumulators differ in layout: the experts' "
                               "prompt products stay in FP16\n");
        return res == 1;
    });
}

bool iq_mmq_dp4a_usable(sycl::queue& q) {
    static core::PerDevice<bool> per_device;
    return per_device.get(q.get_device(), [&q] {
        const sycl::device d = q.get_device();
        using Big = Kernel<16, 2, 2, true>;
        return d.get_info<sycl::info::device::local_mem_size>() >= (size_t) Big::LOCAL &&
               d.get_info<sycl::info::device::max_work_group_size>() >= (size_t) Big::NSG * SG;
    });
}

const char* iq_mmq_path(sycl::queue& q) {
    if (iq_mmq_usable(q)) {
        const sycl::device d = q.get_device();
        const int intel = intel_shape_of(q);   // by_rows chooses this before the other matrix forms
        if (intel) return intel == 1 ? "XMX SG16" : "XMX SG8";
        return xe::amd_wmma(d) ? "WMMA" : "joint_matrix";
    }
    return iq_mmq_dp4a_usable(q) ? "DP4a" : nullptr;
}

bool iq_mmq_type_sums(int t) { return t == 7 || t == 12 || t == 13; }   // has_min

bool iq_mmq_type_ok(int t) {
    switch (t) {
        case 2: case 6: case 7: case 8: case 10: case 11: case 12: case 13: case 14: case kNativeQ6KRows: case kNativeQ8Rows: case kBih3Planes: case kBih3Code:
        case 16: case 17: case 18: case 19: case 20: case 21: case 22: case 23: case 29: case 40: case 42: case 142:
        case kStrataSk + 2: case kStrataSk + 3: case kStrataSk + 4: case kStrataSk + 5: case kStrataSk + 6:
        case kStrataSk + 8: case kStrataSkPaired + 2: case kStrataSkPaired + 3: case kStrataSkPaired + 4:
        case kStrataSkPaired + 5: case kStrataSkPaired + 6: case kStrataSkPaired + 8: case kStrataQ8Row:
        case kIqMmqFx + 16: case kIqMmqFx + 17: case kIqMmqFx + 18: case kIqMmqFx + 20: case kIqMmqFx + 21:
        case kIqMmqFx + 22: case kIqMmqFx + 42: return true;
        default: return false;
    }
}

int iq_mmq_fx(int t) {
    return t == 16 || t == 17 || t == 18 || t == 20 || t == 21 || t == 22 || t == 42 ? kIqMmqFx + t : 0;
}

size_t iq_mmq_row_bytes(int t, int64_t cols) {
    switch (t) {
        case kStrataSk + 2: return dec_row_bytes<kStrataSk + 2>(cols);
        case kStrataSkPaired + 2: return dec_row_bytes<kStrataSkPaired + 2>(cols) / 2;   // half a pair's
        case kStrataSk + 3: return dec_row_bytes<kStrataSk + 3>(cols);
        case kStrataSkPaired + 3: return dec_row_bytes<kStrataSkPaired + 3>(cols) / 2;   // half a pair's
        case kStrataSk + 4: return dec_row_bytes<kStrataSk + 4>(cols);
        case kStrataSkPaired + 4: return dec_row_bytes<kStrataSkPaired + 4>(cols) / 2;   // half a pair's
        case kStrataSk + 5: return dec_row_bytes<kStrataSk + 5>(cols);
        case kStrataSkPaired + 5: return dec_row_bytes<kStrataSkPaired + 5>(cols) / 2;   // half a pair's
        case kStrataSk + 6: return dec_row_bytes<kStrataSk + 6>(cols);
        case kStrataSkPaired + 6: return dec_row_bytes<kStrataSkPaired + 6>(cols) / 2;   // half a pair's
        case kStrataSk + 8: return dec_row_bytes<kStrataSk + 8>(cols);
        case kStrataSkPaired + 8: return dec_row_bytes<kStrataSkPaired + 8>(cols) / 2;   // half a pair's
        case kStrataQ8Row: return dec_row_bytes<kStrataQ8Row>(cols);
        case 6: return (size_t) (cols / Dec<6>::QK) * Dec<6>::BSZ;
        case 7: return (size_t) (cols / Dec<7>::QK) * Dec<7>::BSZ;
        case 10: return (size_t) (cols / 256) * Dec<10>::BSZ;   // the row's own values (read twice as long)
        case 11: return (size_t) (cols / Dec<11>::QK) * Dec<11>::BSZ;
        case 12: return (size_t) (cols / Dec<12>::QK) * Dec<12>::BSZ;
        case 13: return (size_t) (cols / Dec<13>::QK) * Dec<13>::BSZ;
        case 2: return (size_t) (cols / Dec<2>::QK) * Dec<2>::BSZ;
        case 8: return (size_t) (cols / Dec<8>::QK) * Dec<8>::BSZ;
        case 14: return (size_t) (cols / Dec<14>::QK) * Dec<14>::BSZ;
        case kNativeQ6KRows: return (size_t) (cols / Dec<kNativeQ6KRows>::QK) * Dec<kNativeQ6KRows>::BSZ;
        case kNativeQ8Rows: return (size_t) (cols / Dec<kNativeQ8Rows>::QK) * Dec<kNativeQ8Rows>::BSZ;
        case kBih3Planes: return (size_t) (cols / Dec<kBih3Planes>::QK) * Dec<kBih3Planes>::BSZ;
        case kBih3Code: return (size_t) (cols / Dec<kBih3Code>::QK) * Dec<kBih3Code>::BSZ;
        case 16: case kIqMmqFx + 16: return (size_t) (cols / Dec<16>::QK) * Dec<16>::BSZ;
        case 17: case kIqMmqFx + 17: return (size_t) (cols / Dec<17>::QK) * Dec<17>::BSZ;
        case 18: case kIqMmqFx + 18: return (size_t) (cols / Dec<18>::QK) * Dec<18>::BSZ;
        case 20: case kIqMmqFx + 20: return (size_t) (cols / Dec<20>::QK) * Dec<20>::BSZ;
        case 21: case kIqMmqFx + 21: return (size_t) (cols / Dec<21>::QK) * Dec<21>::BSZ;
        case 22: case kIqMmqFx + 22: return (size_t) (cols / Dec<22>::QK) * Dec<22>::BSZ;
        case 23: return (size_t) (cols / Dec<23>::QK) * Dec<23>::BSZ;
        case 29: return (size_t) (cols / Dec<29>::QK) * Dec<29>::BSZ;
        case 19: return (size_t) (cols / Dec<19>::QK) * Dec<19>::BSZ;
        case 42: case kIqMmqFx + 42: return (size_t) (cols / Dec<42>::QK) * Dec<42>::BSZ;
        case 142: return (size_t) (cols / Dec<142>::QK) * Dec<142>::BSZ;
        case 40: return (size_t) (cols / Dec<40>::QK) * Dec<40>::BSZ;
        default: return 0;
    }
}

size_t iq_mmq_act_bytes(int64_t rows, int64_t cols) { return (size_t) (rows * cols + 2 * rows * (cols / 32) * 4); }

bool iq_mmq_type_dup(int t) { return t == 10; }

sycl::event iq_mmq_quantize(sycl::queue& q, const float* x, const int32_t* ids, void* xq, int64_t cols, int64_t ld,
                            int64_t rows, bool sums, bool dup, int canon, const float* col_scale) {
    // dup (Q2_K, Dec<10>): each block written twice, as a row of 2 cols values.  8 values a lane (a block 4 lanes):
    // 8,192 rows of 3,072 took the B70 264 us and the RTX 4070 285 where a block a work-item took 299 and 296, and a
    // block a sub-group (a value a lane) 626 and 394 (2026-11-05)
    const int64_t oc = dup ? 2 * cols : cols, nb = cols / 32;
    auto* x8 = static_cast<int8_t*>(xq);
    auto* xs = reinterpret_cast<float*>(x8 + rows * oc);
    float* xu = xs + rows * (oc / 32);
    auto run = [&](const auto& src) {
        if (canon != 0) {   // the fixed-point sums' (iq_mmq_fx): the CPU's canonical rows' values and fp16 scales
            q8act::Rows<false, false, true> out{x8, xs, xu, oc, oc / 32, 1};
            if (canon == 32) return q8act::quantize<8, q8act::Canon<32>>(q, rows * nb, nb, src, out);
            return q8act::quantize<8, q8act::Canon<256>>(q, rows * nb, nb, src, out);
        }
        if (sums) {
            q8act::Rows<true> out{x8, xs, xu, oc, oc / 32, dup ? 2 : 1};
            return q8act::quantize<8, q8act::Mul>(q, rows * nb, nb, src, out);
        }
        q8act::Rows<false> out{x8, xs, xu, oc, oc / 32, dup ? 2 : 1};
        return q8act::quantize<8, q8act::Mul>(q, rows * nb, nb, src, out);
    };
    if (col_scale != nullptr) return run(q8act::ScaledFloatRows{x, ids, ld, col_scale});
    return run(q8act::FloatRows{x, ids, ld});
}

sycl::event iq_mmq_quantize_scatter(sycl::queue& q, const float* x, const int32_t* slot, void* xq, int64_t cols,
                                    int64_t ld, int64_t tokens, int k_used, bool sums, bool dup, int canon) {
    // as iq_mmq_quantize, with the rows reached from the token: the block of token t goes to its k_used rows
    const int64_t oc = dup ? 2 * cols : cols, rows = tokens * k_used, nb = cols / 32;
    auto* x8 = static_cast<int8_t*>(xq);
    auto* xs = reinterpret_cast<float*>(x8 + rows * oc);
    float* xu = xs + rows * (oc / 32);
    const q8act::FloatRows src{x, nullptr, ld};
    if (canon != 0) {
        q8act::Rows<false, true, true> out{x8, xs, xu, oc, oc / 32, 1, slot, k_used};
        if (canon == 32) return q8act::quantize<8, q8act::Canon<32>>(q, tokens * nb, nb, src, out);
        return q8act::quantize<8, q8act::Canon<256>>(q, tokens * nb, nb, src, out);
    }
    if (sums) {
        q8act::Rows<true, true> out{x8, xs, xu, oc, oc / 32, dup ? 2 : 1, slot, k_used};
        return q8act::quantize<8, q8act::Mul>(q, tokens * nb, nb, src, out);
    }
    q8act::Rows<false, true> out{x8, xs, xu, oc, oc / 32, dup ? 2 : 1, slot, k_used};
    return q8act::quantize<8, q8act::Mul>(q, tokens * nb, nb, src, out);
}

sycl::event iq_mmq_grouped(sycl::queue& q, int t, const void* w, size_t expert_bytes, int64_t w_rows, int64_t w_cols,
                           int n, const void* xq, int64_t total_rows, const int32_t* bounds, int64_t max_rows,
                           const int32_t* ids, float* dst, int64_t ld_dst, const uint8_t* const* wtab, size_t woff,
                           int64_t rows) {
    // Dual-Regime 2-bucket MoE dispatch (AB_IQ_MMQ_2BUCKET): separate cold experts (1..2 rows) onto the smallest
    // WM=16 tile while hot experts (>= 3 rows) keep the wide WM=32/64/128 MMA tile, avoiding wasted padded rows.
    const int64_t eff_rows = rows > 0 ? rows : total_rows;
    if (ab_iq_mmq_2bucket_enabled() && bounds != nullptr && n >= 8 && eff_rows >= 16 && iq_mmq_usable(q)) {
        const int64_t mean_rows = eff_rows / n;
        const int64_t est_eff_max =
            eff_rows <= 32 ? eff_rows : std::min<int64_t>(eff_rows, std::max<int64_t>(mean_rows * 2, 1));
        const bool skip_q4_esimd = (t == 2 && max_rows > 0 && intel_shape_of(q) == 1);
        if (!skip_q4_esimd && est_eff_max > 16 && mean_rows <= 64) {
            {
                const ScopedRunMapBucketFilter cold({true, 0, 1, 2, eff_rows});
                (void) product(q, t,
                               {w, wtab, woff, expert_bytes, w_rows, w_cols, n, xq, total_rows, bounds, 0, ids, dst,
                                ld_dst, std::min<int64_t>(eff_rows, 16)},
                               nullptr, nullptr);
            }
            const ScopedRunMapBucketFilter hot({true, 1, 3, std::numeric_limits<int32_t>::max(), eff_rows});
            return product(q, t,
                           {w, wtab, woff, expert_bytes, w_rows, w_cols, n, xq, total_rows, bounds, 0, ids, dst,
                            ld_dst, eff_rows},
                           nullptr, nullptr);
        }
    }
    return product(q, t, {w, wtab, woff, expert_bytes, w_rows, w_cols, n, xq, total_rows, bounds, max_rows, ids, dst,
                          ld_dst, rows}, nullptr, nullptr);
}

bool iq_mmq_grouped_swiglu(sycl::queue& q, int t, const void* w, size_t expert_bytes, int64_t w_rows, int64_t w_cols,
                           int n, const void* xq, int64_t total_rows, const int32_t* bounds, int64_t max_rows,
                           const int32_t* ids, const uint8_t* const* wtab, size_t woff, int64_t rows,
                           const IqMmqSwiglu& epi) {
    static const bool on = [] {
        const char* v = strata::env_get("IQ_MMQ_FUSE");
        return v == nullptr || v[0] != '0';
    }();
    // a tile's 64 pairs: ff a multiple of 64 (the split rows' halves), whole blocks of 32 of h
    if (!on || epi.ff % 64 != 0 || w_rows != 2 * epi.ff || n <= 0 || (max_rows <= 0 && rows <= 0 && total_rows <= 0) ||
        !(iq_mmq_usable(q) || iq_mmq_dp4a_usable(q)))
        return false;
    bool declined = false;
    IqMmqSwiglu e = epi;
    e.split_up = e.interleaved ? 0 : e.ff - 64;
    product(q, t, {w, wtab, woff, expert_bytes, w_rows, w_cols, n, xq, total_rows, bounds, max_rows, ids, nullptr, 0,
                   rows}, &e, &declined);
    return !declined;
}


void iq_mmq_choose_forms(sycl::queue& q, int t, int64_t w_rows, int64_t w_cols, int n) {
    if (!iq_mmq_type_ok(t)) return;
    if (intel_shape_of(q) != 0) {   // Intel's two forms (intel_sub_group_first)
        if (const char* env = strata::env_get("IQ_MMQ_SUB_GROUP"); env != nullptr && (env[0] == '0' || env[0] == '1'))
            return;
    } else if (!xe::amd_wmma(q.get_device())) {   // f16_first, wmma_tall_first (n == 1 times wmma_tall_first too)
        return;   // one form only
    }
    // the classes timed: Intel's forms 8 to 256 rows an expert; RDNA's tiles 128 to 1024 (wmma_tall_first) and the
    // FP16 form 512 and 1024 (f16_first, plus fused gate/up f16_ep_first)
    const bool intel = intel_shape_of(q) != 0;
    const int top = intel ? 8 : kF16TopClass;
    const int64_t kTop = (int64_t) 1 << top, kFirst = intel ? 8 : 128;
    n = std::max(n, 1);
    // the buffers hold n experts of 256 rows (or enough for at least 1 expert at kTop for n == 1, 2 experts for n > 1
    // so every timed class up to kTop fits and caches)
    const int64_t cols = iq_mmq_type_dup(t) ? 2 * w_cols : w_cols;
    const int64_t R = intel ? n * std::min<int64_t>(kTop, 256)
                            : std::max<int64_t>(n * std::min<int64_t>(kTop, 256), (int64_t) (n == 1 ? 1 : 2) * kTop);
    {
        SgChoice& c = sg_choice(q);
        std::lock_guard<std::mutex> lock(c.mu);
        if (c.picks.count(std::make_tuple(intel ? t : t ^ kTallKey, rows_class(kTop, top), n == 1, w_rows, cols)) != 0)
            return;   // timed before
    }
    const core::TuneCache cache(q);
    const auto disk_key = core::tune_fields({t, w_rows, w_cols, n});
    // Lower bits identify completed trials, upper bits their winning form.
    constexpr int kClasses = 8, kBits = 3 * kClasses;
    constexpr int64_t kMask = (1ll << kBits) - 1;
    auto form_key = [&](int b) {
        const int masks[] = {0, kTallKey, kEpF16Key};
        return std::make_tuple(t ^ masks[b / kClasses], b % kClasses + 3, n == 1, w_rows, cols);
    };
    const int64_t allowed = intel ? 0x3f : 0xf0 | (0xf0 << kClasses) | (0xe0 << (2 * kClasses));
    int64_t saved[1];
    if (const auto value = cache.get("moe.mmq_form_v2", disk_key);
        value && core::parse_tune_fields(*value, saved) && saved[0] > 0 && (saved[0] >> (2 * kBits)) == 0 &&
        ((saved[0] & kMask) & ~allowed) == 0 && ((saved[0] >> kBits) & ~(saved[0] & kMask)) == 0) {
        SgChoice& c = sg_choice(q);
        std::lock_guard<std::mutex> lock(c.mu);
        for (int b = 0; b < kBits; ++b)
            if (saved[0] & (1ll << b)) c.picks.try_emplace(form_key(b), (saved[0] & (1ll << (b + kBits))) != 0);
        return;
    }
    const size_t eb = (size_t) w_rows * iq_mmq_row_bytes(t, w_cols);
    // the products' buffers: n experts' weights (any bits are valid blocks; the values do not change the time), the
    // rows' int8 activations (zeros) and their outputs
    auto* w = sycl::malloc_device<uint8_t>(eb * (size_t) n, q);
    auto* xq = sycl::malloc_device<uint8_t>(iq_mmq_act_bytes(R, cols), q);
    auto* dst = sycl::malloc_device<float>((size_t) (R * w_rows), q);
    auto* bounds = sycl::malloc_device<int32_t>((size_t) n + 1, q);
    auto* ids = sycl::malloc_device<int32_t>((size_t) R, q);
    bool measured = false;
    if (w != nullptr && xq != nullptr && dst != nullptr && bounds != nullptr && ids != nullptr) {
        t_choosing = true;
        try {
            q.memset(w, 0x11, eb * (size_t) n);
            q.memset(xq, 0, iq_mmq_act_bytes(R, cols));
            q.parallel_for(sycl::range<1>((size_t) R), [=](sycl::id<1> i) { ids[i] = (int32_t) i[0]; });
            std::vector<int32_t> hb((size_t) n + 1);
            for (int64_t r = kFirst; r <= kTop; r *= 2) {
                const int nr = n == 1 ? 1 : (int) std::max<int64_t>(2, std::min<int64_t>(n, R / r));
                for (int e = 0; e <= nr; ++e) hb[(size_t) e] = (int32_t) (e * r);
                q.memcpy(bounds, hb.data(), (size_t) (nr + 1) * sizeof(int32_t)).wait();
                if ((int64_t) nr * r <= R)
                    iq_mmq_grouped(q, t, w, eb, w_rows, cols, nr, xq, nr * r, bounds, r, ids, dst, w_rows, nullptr, 0,
                                   nr * r);
            }
            const char* fuse_env = strata::env_get("IQ_MMQ_FUSE");
            const bool fuse_on = fuse_env == nullptr || fuse_env[0] != '0';
            if (!intel && n > 1 && fuse_on && f16_env() < 0 && w_rows % 128 == 0 && t < kIqMmqFx &&
                iq_mmq_f16_ok(q, t, w_rows, cols)) {
                const int64_t ff = w_rows / 2;
                auto* h = sycl::malloc_device<float>((size_t) (R * ff), q);
                auto* hq = sycl::malloc_device<uint8_t>(iq_mmq_act_bytes(R, ff), q);
                if (h != nullptr && hq != nullptr) {
                    for (int64_t r = (int64_t) 1 << kF16FirstClass; r <= kTop; r *= 2) {
                        const int nr = (int) std::max<int64_t>(2, std::min<int64_t>(n, R / r));
                        const int64_t mr = (int64_t) nr * r;
                        if (mr > R) continue;
                        for (int e = 0; e <= nr; ++e) hb[(size_t) e] = (int32_t) (e * r);
                        q.memcpy(bounds, hb.data(), (size_t) (nr + 1) * sizeof(int32_t)).wait();
                        IqMmqSwiglu epi;
                        epi.x8 = reinterpret_cast<int8_t*>(hq);
                        epi.xs = reinterpret_cast<float*>(epi.x8 + mr * ff);
                        epi.xu = epi.xs + mr * (ff / 32);
                        epi.oc = ff;
                        epi.ff = ff;
                        epi.rep = 1;
                        epi.sums = false;
                        epi.interleaved = true;
                        const auto f16_ep = [&]() -> sycl::event {
                            iq_mmq_f16_grouped(q, t, w, eb, w_rows, cols, nr, xq, mr, bounds, r, ids, dst, w_rows,
                                               nullptr, 0);
                            q.parallel_for(sycl::range<1>((size_t) (mr * ff)), [=](sycl::id<1> i) {
                                const size_t j = i[0];
                                const float gt = dst[2 * j], up = dst[2 * j + 1];
                                h[j] = gt / (1.0f + sycl::exp(-gt)) * up;
                            });
                            return iq_mmq_quantize(q, h, nullptr, hq, ff, ff, mr, false);
                        };
                        const auto i8_ep = [&]() -> sycl::event {
                            iq_mmq_grouped_swiglu(q, t, w, eb, w_rows, cols, nr, xq, mr, bounds, r, ids, nullptr, 0, mr,
                                                  epi);
                            return {};
                        };
                        const bool pick = timed_first(q, t ^ kEpF16Key, r, nr, w_rows, cols, kF16TopClass, f16_ep,
                                                      i8_ep);
                        if (pick)
                            std::fprintf(stderr,
                                         "xestrata: the experts' fused gate/up products of type %d (%lld x %lld) take "
                                         "the FP16 form at %lld rows an expert (timed faster; XESTRATA_IQ_MMQ_F16=0 "
                                         "keeps the fused int8 one)\n",
                                         t, (long long) w_rows, (long long) cols, (long long) r);
                    }
                }
                if (h != nullptr) sycl::free(h, q);
                if (hq != nullptr) sycl::free(hq, q);
            }
            q.wait_and_throw();
            measured = true;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "xestrata: timing the int8 expert products' forms: %s\n", e.what());
        }
        t_choosing = false;
    } else {
        std::fprintf(stderr, "xestrata: no device memory to time the int8 expert products' forms: the work-group form\n");
    }
    for (void* p : {(void*) w, (void*) xq, (void*) dst, (void*) bounds, (void*) ids})
        if (p != nullptr) sycl::free(p, q);
    if (!measured) return;
    int64_t bits = 0;
    {
        SgChoice& c = sg_choice(q);
        std::lock_guard<std::mutex> lock(c.mu);
        for (int b = 0; b < kBits; ++b) {
            if ((allowed & (1ll << b)) == 0) continue;
            if (const auto it = c.picks.find(form_key(b)); it != c.picks.end()) {
                bits |= 1ll << b;
                if (it->second) bits |= 1ll << (b + kBits);
            }
        }
    }
    if (bits != 0) {
        cache.put("moe.mmq_form_v2", disk_key, core::tune_fields({bits}));
        cache.flush();
    }
}

bool moe_large_m_enabled() noexcept { return iq_mmq_xe::moe_large_m_enabled_impl(); }

bool iq_mmq_run_map_reserve(sycl::queue& q, int64_t max_runs) {
    if (max_runs <= 0) return true;
    RunMapBuf& b = core::Runtime::of_queue(q).queue_item<RunMapBuf>(q);
    std::lock_guard<std::mutex> lock(b.mu);
    return iq_mmq_xe::ensure_run_map_buf(b, q, max_runs, 0) && iq_mmq_xe::ensure_run_map_buf(b, q, max_runs, 1);
}

bool iq_mmq_split_reserve(sycl::queue& q, size_t floats) {
    SplitBuf& b = core::Runtime::of_queue(q).queue_item<SplitBuf>(q);
    std::lock_guard<std::mutex> lock(b.mu);
    if (b.n >= floats) return true;
    q.wait();
    if (b.p != nullptr) {
        sycl::free(b.p, q);
        core::graph_epoch_bump();   // a recorded step may hold the old one
    }
    b.p = sycl::malloc_device<float>(floats, q);
    b.n = b.p != nullptr ? floats : 0;
    return b.p != nullptr;
}

}  // namespace strata::kernels
