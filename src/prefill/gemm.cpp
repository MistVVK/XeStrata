// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/prefill/gemm.cpp - see include/strata/prefill/gemm.hpp.  The CUDA build ran these products through
// cublasGemmEx (FP32 compute).  The contrib modes run them through oneMath (STRATA_ONEMATH: oneMKL on Intel GPUs,
// cuBLAS on NVIDIA ones), the free mode through XeStrata's own kernels, which also take a GPU oneMath has no backend
// for.
#include "strata/prefill/gemm.hpp"
#include "strata/platform/downgrade.hpp"
#include "strata/prefill/kernels.hpp"
#include "strata/kernels/cublaslt_gemm.hpp"
#include "strata/kernels/fp8_gemm.hpp"
#include "strata/kernels/i8_gemm.hpp"
#include "strata/kernels/rows_i8.hpp"
#include "strata/kernels/rows16.hpp"
#include "strata/kernels/rad_ops.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/dequant_bf16.hpp"
#include "strata/kernels/xmx_gemm.hpp"
#include "strata/core/gpu.hpp"
#include "strata/core/graph.hpp"
#include "strata/core/per_device.hpp"
#include "strata/core/runtime.hpp"
#include "strata/core/timed_choice.hpp"
#include "strata/core/tune_cache.hpp"
#include "strata/core/vram_budget.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/rows_cols.hpp"
#include "strata/platform/env.hpp"

#if STRATA_ONEMATH
#include "strata/kernels/matrix_report.hpp"
#include <oneapi/math/blas.hpp>
#include <filesystem>
#include <future>
#include <map>
#include <type_traits>
#if defined(_WIN32)
#define NOMINMAX
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <new>
#include <type_traits>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace strata::prefill {

using strata::kernels::XmxType;

namespace {
std::atomic<bool> g_training_trace{false};

void training_gemm(const char* kind, const char* path, int64_t t, int64_t n, int64_t k, int64_t batch = 1) {
    if (!g_training_trace.load(std::memory_order_relaxed) || core::timing_depth > 0) return;
    static std::mutex mu;
    static std::set<std::tuple<std::string, std::string, int64_t, int64_t, int64_t, int64_t>> seen;
    std::lock_guard<std::mutex> lock(mu);
    if (seen.emplace(kind, path, t, n, k, batch).second)
        std::fprintf(stderr, "training gemm: %s %lldx%lldx%lld batch=%lld path=%s\n", kind,
                     (long long) t, (long long) n, (long long) k, (long long) batch, path);
}

bool env_on(const char* name) {
    const char* v = strata::env_get(name);
    return v != nullptr && std::strtol(v, nullptr, 10) != 0;
}

#if STRATA_ONEMATH
struct Trial {
    std::string why;   // empty when oneMath took the products
    bool bf16 = true;
};
// Per GPU (a layer split drives GPUs of different makers, so oneMKL on one and cuBLAS on the next): whether oneMath
// takes the products - not once it had no backend for the GPU, nor with STRATA_NO_BLAS=1 (XeStrata's own kernels, to
// compare) - and BF16 ones too - not when the trial product failed (a GPU whose library has no BF16 product), nor with
// STRATA_NO_BF16_MMA=1, which imitates a GPU without BF16 matrix engines.
struct Backend {
    bool blas = !env_on("NO_BLAS");
    bool bf16 = !strata::kernels::no_bf16_mma();
    int i8 = -1;   // whether the backend takes int8 products (Gemm::i8_usable's trial; -1 before it)
    std::shared_future<Trial> ready;   // Gemm::prepare's trial, until it is settled
};
std::mutex g_mutex;
std::unordered_map<sycl::device, Backend> g_backends;

// Windows: the GPU makers' libraries the 7z does not carry, where their installers put them, for oneMath's backends to
// load: before the PATH the user set, oneMKL of the series the engine was built with (the Library\bin pip's oneMKL makes
// in the Python the 7z carries, <7z>\python beside <7z>\app\engine, and oneAPI's mkl folder of the series, under
// ONEAPI_ROOT, which the installer sets, else its default folder); after it oneAPI's tbb folder and MKLROOT's for
// oneMKL; the CUDA toolkit's (CUDA_PATH) and the folders pip's nvidia-cublas-cu12 and nvidia-cuda-runtime-cu12 make in
// that Python for cuBLAS; the folder AMD's rocm-sdk-libraries-<family> makes in that Python for rocBLAS and
// hipBLASLt (free software, but built for each GPU family; the import libraries name its DLLs,
// tools/package/win_rocm.sh).  Without them the backend does not load and the products take XeStrata's own kernels.
void add_library_dirs() {
#if defined(_WIN32)
    static std::once_flag once;
    std::call_once(once, [] {
        std::vector<std::string> roots;
        if (const char* r = std::getenv("ONEAPI_ROOT")) roots.emplace_back(r);
        roots.emplace_back("C:\\Program Files (x86)\\Intel\\oneAPI");
        // oneMKL of the series the engine was built with first, before the PATH's (another series's SYCL library may
        // not load on the engine's SYCL runtime: setup.py's ONEMKL_SERIES): pip's in the Python the 7z carries and
        // oneAPI's folder of the series
        std::vector<std::string> first;
        std::vector<std::string> dirs;
        for (const std::string& r : roots) {
#if defined(STRATA_ONEMKL_SERIES)
            first.push_back(r + "\\mkl\\" + std::string(STRATA_ONEMKL_SERIES) + "\\bin");
#endif
            dirs.push_back(r + "\\tbb\\latest\\bin");
        }
        if (const char* m = std::getenv("MKLROOT")) dirs.push_back(std::string(m) + "\\bin");
        if (const char* c = std::getenv("CUDA_PATH")) dirs.push_back(std::string(c) + "\\bin");
        char exe[MAX_PATH] = {};
        if (GetModuleFileNameA(nullptr, exe, MAX_PATH) > 0) {
            const std::filesystem::path site =
                std::filesystem::path(exe).parent_path().parent_path().parent_path() / "python" / "Lib" / "site-packages";
            for (const char* sub : {"cublas", "cuda_runtime"}) dirs.push_back((site / "nvidia" / sub / "bin").string());
            // pip's oneMKL (onemkl-sycl-blas, mkl, tbb): their DLLs in the Python's Library\bin
            first.insert(first.begin(), (site.parent_path().parent_path() / "Library" / "bin").string());
            // AMD's rocm-sdk-libraries-<family> (rocBLAS and hipBLASLt): one folder for the GPU family it was made for
            std::error_code ec;
            for (const auto& e : std::filesystem::directory_iterator(site, ec))
                if (e.path().filename().string().rfind("_rocm_sdk_libraries_", 0) == 0)
                    dirs.push_back((e.path() / "bin").string());
        }
        const char* old = std::getenv("PATH");
        std::string path;
        std::error_code ec;
        for (const std::string& d : first)
            if (std::filesystem::is_directory(d, ec)) path += d + ";";
        path += old != nullptr ? old : "";
        for (const std::string& d : dirs)
            if (std::filesystem::is_directory(d, ec)) path += ";" + d;
        _putenv_s("PATH", path.c_str());
    });
#endif
}

// The backend of `dev`, its trial's outcome taken in (waited for) the first time
Backend backend(const sycl::device& dev) {
    add_library_dirs();
    std::shared_future<Trial> ready;
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        Backend& b = g_backends[dev];
        if (!b.ready.valid()) return b;
        ready = b.ready;
    }
    const Trial t = ready.get();
    std::lock_guard<std::mutex> lock(g_mutex);
    Backend& b = g_backends[dev];
    if (b.ready.valid()) {
        b.ready = {};
        if (!t.why.empty()) {
            platform::downgrade("gemm.onemath", "oneMath: " + t.why + "; the prompt's matrix products take XeStrata's own "
                                                "kernels");
            b.blas = false;
        } else if (!t.bf16 && b.bf16) {
            platform::downgrade("gemm.onemath_bf16", "oneMath has no BF16 product on this GPU: those take XeStrata's "
                                                     "own kernels");
            b.bf16 = false;
        }
    }
    return b;
}

// Y[T, N] row-major is Y^T[N, T] column-major (ld ldy) = W^T . X^T, with row-major W[N, K] read as the transpose of a
// column-major K x N and X[T, K] as a column-major K x T.  beta 0 leaves Y unread.
template <class E>
void om_product(sycl::queue& q, const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K,
                int64_t ldy, bool accumulate) {
    namespace om = oneapi::math;
    om::blas::column_major::gemm(q, om::transpose::trans, om::transpose::nontrans, N, T, K, 1.0f,
                                 reinterpret_cast<const E*>(W), K, reinterpret_cast<const E*>(X), K,
                                 accumulate ? 1.0f : 0.0f, Y, ldy);
}

template <class E>
void product(sycl::queue& q, void* stream, const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N,
             int64_t K, int64_t ldy, bool accumulate) {
#if defined(STRATA_CUDA_CUBLASLT)
    if (strata::kernels::cublaslt_dense_f32(std::is_same_v<E, oneapi::math::bfloat16>, X, W, Y, T, N, K, ldy,
                                            accumulate, stream)) {
        return;
    }
#else
    (void) stream;
#endif
    om_product<E>(q, X, W, Y, T, N, K, ldy, accumulate);
}

template <class E>
bool blas(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
          bool accumulate, void* stream) {
    sycl::queue& q = core::Runtime::get().stream(stream);
    const Backend b = backend(q.get_device());
    if (!b.blas || (std::is_same_v<E, oneapi::math::bfloat16> && !b.bf16)) return false;
#if defined(STRATA_CUDA_CUBLASLT)
    if (strata::kernels::cublaslt_dense_f32(std::is_same_v<E, oneapi::math::bfloat16>, X, W, Y, T, N, K, ldy,
                                            accumulate, stream)) {
        return true;
    }
#endif
    try {
        om_product<E>(q, X, W, Y, T, N, K, ldy, accumulate);
        return true;
    } catch (const oneapi::math::exception& e) {
        platform::downgrade("gemm.onemath", std::string("oneMath: ") + e.what() + "; the prompt's matrix products take "
                                            "XeStrata's own kernels");
        std::lock_guard<std::mutex> lock(g_mutex);
        g_backends[q.get_device()].blas = false;
        return false;
    }
}
#endif

// The dense products XeStrata's own kernels can take in place of a library: X . W^T in FP16 and in BF16, and X . W
// with W as it is (FP16; a training step's dgrad).
enum class Own { f16 = 0, bf16 = 1, kn = 2 };
// Whether oneMath's library takes products of kind `k` on `dev` (none in the free mode).
bool lib_takes([[maybe_unused]] const sycl::device& dev, [[maybe_unused]] Own k) {
#if STRATA_ONEMATH
    const Backend b = backend(dev);
    return b.blas && (k != Own::bf16 || b.bf16);
#else
    return false;
#endif
}

// The dense products' three ways: XeStrata's own kernels (xmx_gemm, gemm_kn), oneMath's library, oneDNN's matmul
// (kernels::onednn_dense / onednn_dense_ex, Intel GPUs in a build with oneDNN, both modes).
enum class Pick { own, lib, dnn };
// Whether oneDNN's matmul is a candidate on `stream`'s GPU (not with XESTRATA_NO_BLAS=1)
bool dnn_candidate(void* stream) {
    static const bool off = env_on("NO_BLAS");
    return !off && strata::kernels::onednn_dense_ok(stream);
}
struct Choice {
    Pick pick = Pick::own;
    Pick without_dnn = Pick::own;   // what a queue recording a graph takes in its place (oneDNN's are not recorded)
};

// own_first's choices: by GPU, then by kind, row band, N, K and scratch cap
core::TimedCache<sycl::device, std::tuple<int, int, int64_t, int64_t, int64_t>, Choice> g_own;
// batch_ex_pick's choices: by GPU, then by transpose bits, rows' class, N, K, batch interleaved-stride flag, and scratch cap
core::TimedCache<sycl::device, std::tuple<int, int, int64_t, int64_t, int64_t, bool, int64_t>, Pick> g_batch_ex;
// last timed trial end (shared by own_first and batch_ex_pick to warm up idle GPU clocks)
std::atomic<int64_t> g_last_trial_ns{0};

// What takes a product of kind `k` and shape T x N x K on `stream`'s GPU: XeStrata's own kernels (mma_gemm) or
// oneMath's library, the faster of the two, `own` and `lib` (each runs the product itself, into its own output), timed
// the first time a product of that kind, N, K and rows' power-of-two class comes, and kept for the GPU (the own
// kernels 5% faster or more; the RTX 4070 took them for its small-N products: 1016 x 512 x 2560 at 44.9 TFLOPS against
// cuBLAS's 35.2, the large ones staying with cuBLAS at 55-63 against 47-51).  One shape for
// them all was not enough: on an RX 7900 XTX (ROCm 10.1, 2026-11-09) mma_gemm ran 1024 x 4096 x 4096 in FP16 at 26-28
// TFLOPS and rocBLAS at 9-12, but with that choice for every product Qwen3.8-Flash-Next's decode (verify windows of a
// few rows) ran at 51 tok/s against rocBLAS's 70, and its 1K prefill at 226 against 305.  `measure` false (an
// accumulating product, whose output a trial would change; a queue recording a graph, which cannot wait) takes a
// choice already made for the class and otherwise the library.  XESTRATA_BLAS=1 keeps the library; without one (the
// trial failed, or XESTRATA_NO_BLAS=1) the products take the own kernels anyway.
//
// On an Intel GPU in a build with oneDNN, oneDNN's matmul (`dnn`, false where it does not take the shape) is timed in
// the same trial at every row size: the free mode's one library for these products (none before it: its products took
// the own kernels throughout), and beside oneMath's library both where the own kernels are timed (mma_gemm's GPUs:
// three-way) and where they are not (Intel's XMX GPUs with oneMKL: two-way oneMKL vs oneDNN).  On ties (within 5%),
// oneDNN is preferred over oneMath; oneMath wins when 5% faster or more, and the own kernels win when 5% faster or more
// than the best library.  Before timing after an idle gap, the trial warms up the GPU clock so cold P-states do not
// bias or jitter the measurement.  XESTRATA_BLAS=1 takes oneDNN's in the free mode and oneMath's where oneMath is
// present; XESTRATA_NO_BLAS=1 takes neither library.
//
// The choice is made per start, and the library's speed moves between starts: on the RX 9060 XT the same BF16 product
// (4096 x 320 x 10240) measured 13.1 to 25.5 TFLOPS through rocBLAS while XeStrata's kernels held at 16.8-21.3, and a
// class near the two paths' speed changed sides from start to start, taking the answer's last bits with it (2026-11-14:
// the same binary and settings split a 64K greedy answer at token 18).  The library's own fast and slow states gave the
// same bits.  A run whose answer must be the same every time takes the own kernels throughout: XESTRATA_NO_BLAS=1.
//
// Timed on at most kRepRows rows (QSAGDN-G3, 2026-11-26): a product of more rows takes the choice of the kRepRows class,
// measured on the first kRepRows rows of X and Y (the full product follows and writes them again).  Measured on all its
// rows, a 32K prompt's first products spent 953 ms of the RX 9060 XT's prefill in the trials (each shape three times
// each way, rocBLAS the faster every time): the GDN and QSA projections' whole gap to upstream's.
// Decode, short prefill, and large chunk occupy different kernels. Adjacent powers of two in a band share a trial.
int64_t rows_bucket(int64_t rows) {
    return rows <= 16 ? 16 : rows <= 256 ? 256 : rows <= 1024 ? 1024 : 4096;
}
constexpr int64_t kRepRows = 4096;
Pick own_first(void* stream, Own k, int64_t T, int64_t N, int64_t K, int64_t scratch_mib, bool measure,
               const std::function<void(int64_t)>& own, const std::function<void(int64_t)>& lib,
               const std::function<bool(int64_t)>& dnn) {
    static const bool library = env_on("BLAS");
    const XmxType t = k == Own::bf16 ? XmxType::bf16 : XmxType::f16;
    sycl::queue& q = core::Runtime::get().stream(stream);
    const sycl::device dev = q.get_device();
    namespace sx = sycl::ext::oneapi::experimental;
    const bool recording = q.ext_oneapi_get_state() == sx::queue_state::recording;
    const bool lib_ok = lib_takes(dev, k), mma = strata::kernels::mma_products(t, k == Own::kn);
    const bool own_ok = !lib_ok || mma || (k != Own::kn && T <= 256 && strata::kernels::xmx_available(t));
    if (lib_ok && library) return Pick::lib;
    const int64_t rows = rows_bucket(T);
    const bool dnn_ok = !recording && !core::no_onednn_scope() && dnn_candidate(stream) && (!measure || dnn != nullptr);
    if (library) return dnn_ok ? Pick::dnn : Pick::lib;
    if (!own_ok && !dnn_ok) return Pick::lib;
    if (!lib_ok && !dnn_ok) return Pick::own;
    const int64_t trial_rows = std::min(T, kRepRows);
    const auto key = std::make_tuple((int) k, rows, N, K, scratch_mib);
    auto available = [&](Choice c) {
        const Pick best = c.pick == Pick::dnn && !dnn_ok ? c.without_dnn : c.pick;
        if (best == Pick::lib && !lib_ok) return Pick::own;
        if (best == Pick::own && !own_ok) return Pick::lib;
        return best;
    };
    if (const auto found = g_own.get(dev, key)) return available(*found);
    if (!measure || recording || core::timing_depth != 0) return lib_ok ? Pick::lib : Pick::own;
    const core::TuneCache cache(q, scratch_mib);
    const auto disk_key = core::tune_fields({(int) k, rows, N, K});
    int64_t saved[2];
    if (const auto value = cache.get("gemm.own", disk_key);
        value && core::parse_tune_fields(*value, saved) && saved[0] >= 0 && saved[0] <= (int) Pick::dnn &&
        saved[1] >= 0 && saved[1] <= (int) Pick::lib) {
        const Choice c{(Pick) saved[0], (Pick) saved[1]};
        return available(g_own.put(dev, key, c));
    }
    // each once first (its kernels' build, the library's load), then a short clock warm-up if the GPU has been idle,
    // then the two (or three) in turn, the fastest of each kept: without the warm-up an idle GPU clocks up mid-trial
    // (B70 4096 x 10240 x 2560 at 67 TFLOPS vs 156 steady-state; A380 small shapes oscillating between two P-states).
    std::vector<core::TimedCandidate> runs;
    int own_i = -1, lib_i = -1, dnn_i = -1;
    if (own_ok) { own_i = (int) runs.size(); runs.push_back({[&] { own(trial_rows); return true; }}); }
    if (lib_ok) { lib_i = (int) runs.size(); runs.push_back({[&] { lib(trial_rows); return true; }}); }
    if (dnn_ok) { dnn_i = (int) runs.size(); runs.push_back({[&] { return dnn(trial_rows); }}); }
    const int64_t now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                               std::chrono::steady_clock::now().time_since_epoch()).count();
    const int64_t prev_ns = g_last_trial_ns.load(std::memory_order_relaxed);
    const double warm_s = (prev_ns == 0 || (now_ns - prev_ns) > 50'000'000LL) ? 0.10 : 0.015;
    double own_s = 0, lib_s = 0, dnn_s = 0;
    try {
        const auto measured = core::timed_choice(runs, [&] { q.wait_and_throw(); }, 5, 1.05, warm_s);
        if (own_i >= 0) own_s = measured.seconds[(size_t) own_i];
        if (lib_i >= 0) lib_s = measured.seconds[(size_t) lib_i];
        if (dnn_i >= 0) dnn_s = measured.seconds[(size_t) dnn_i];
    } catch (const std::exception& e) {
        std::fprintf(stderr, "xestrata: measuring a dense product: %s\n", e.what());
        own_s = lib_s = dnn_s = 0;
    }
    g_last_trial_ns.store(std::chrono::duration_cast<std::chrono::nanoseconds>(
                              std::chrono::steady_clock::now().time_since_epoch()).count(),
                          std::memory_order_relaxed);
    // the own kernels only where they are 5% faster or more: a near tie stays with the library, so that the noise of a
    // trial does not flip a shape from run to run (as the image engine's W8A8 and FP16 forms are chosen); between
    // oneDNN and oneMath, oneDNN is preferred on ties and oneMath wins only when 5% faster or more
    Choice c;
    c.without_dnn = !lib_ok || (own_ok && own_s > 0 && lib_s > 0 && own_s * 1.05 < lib_s) ? Pick::own : Pick::lib;
    if (dnn_s > 0) {
        const bool lib_wins = lib_ok && lib_s > 0 && lib_s * 1.05 < dnn_s;
        const Pick best_lib = lib_wins ? Pick::lib : Pick::dnn;
        const double best_lib_s = lib_wins ? lib_s : dnn_s;
        c.pick = own_ok && own_s > 0 && own_s * 1.05 < best_lib_s ? Pick::own : best_lib;
    } else {
        c.pick = c.without_dnn;
    }
    // A failed candidate (including a transient allocation failure) must not become a permanent negative result.
    if ((own_ok && own_s <= 0) || (lib_ok && lib_s <= 0)) return available(c);
    const auto [kept, first] =
        g_own.put_first(dev, key, c, [&](const auto& shape) { return std::get<0>(shape) == (int) k; });
    if (!dnn_ok || dnn_s > 0) {
        const core::TuneCache settled(q, scratch_mib);
        settled.put("gemm.own", disk_key, core::tune_fields({(int) kept.pick, (int) kept.without_dnn}));
        settled.flush();
    }
    const bool traced = own_ok ? (own_s > 0 && (lib_s > 0 || dnn_s > 0)) : (lib_s > 0 && dnn_s > 0);
    if (traced && (first || strata::env_get("TRACE") != nullptr)) {
        const sycl::backend be = dev.get_backend();
        const char* name = be == sycl::backend::ext_oneapi_hip    ? "rocBLAS"
                           : be == sycl::backend::ext_oneapi_cuda ? "cuBLAS"
                                                                  : "oneMKL";
        const double flop = 2.0 * (double) trial_rows * (double) N * (double) K;
        static const char* const kName[3] = {"FP16", "BF16", "FP16 (W as it is)"};
        static const char* const kPick[3] = {"XeStrata's own kernels", "oneMath", "oneDNN"};
        char detail[128] = "";
        int n = 0;
        if (own_s > 0) n += std::snprintf(detail + n, sizeof detail - (size_t) n,
                                          "XeStrata's own kernels %.1f TFLOPS", flop / own_s / 1e12);
        if (lib_s > 0) n += std::snprintf(detail + n, sizeof detail - (size_t) n,
                                          "%s%s %.1f%s", n ? ", " : "", name, flop / lib_s / 1e12, n ? "" : " TFLOPS");
        if (dnn_s > 0) std::snprintf(detail + n, sizeof detail - (size_t) n,
                                     "%soneDNN %.1f", n ? ", " : "", flop / dnn_s / 1e12);
        std::fprintf(stderr, "xestrata: dense %s products, measured a shape at a time (%lld x %lld x %lld: %s: %s)\n",
                     kName[(int) k], (long long) trial_rows, (long long) N, (long long) K, detail,
                     kPick[(int) kept.pick]);
    }
    return kept.pick;
}

// Batched / transposed FP16 product choice (Gemm::f16_batch and f16_batch_ex): competes oneMath vs oneDNN on Intel GPUs
// where both exist, preferring oneDNN on ties (within 5%) and oneMath when 5% faster or more.
Pick batch_ex_pick(void* stream, bool x_t, bool w_nk, int64_t T, int64_t N, int64_t K, int64_t batch, bool interleaved,
                   int64_t scratch_mib, bool measure, const std::function<void()>& lib, const std::function<bool()>& dnn) {
    static const bool library = env_on("BLAS");
    sycl::queue& q = core::Runtime::get().stream(stream);
    const sycl::device dev = q.get_device();
    namespace sx = sycl::ext::oneapi::experimental;
    const bool recording = q.ext_oneapi_get_state() == sx::queue_state::recording;
    const bool lib_ok = lib_takes(dev, Own::f16);
    const bool dnn_ok = !recording && !core::no_onednn_scope() && dnn_candidate(stream);
    if (lib_ok && library) return Pick::lib;
    if (library) return dnn_ok ? Pick::dnn : Pick::lib;
    if (!dnn_ok) return Pick::lib;
    if (!lib_ok) return Pick::dnn;
    const int64_t rows = rows_bucket(T);
    const int kind_bits = ((int) x_t << 1) | (int) w_nk;
    const auto key = std::make_tuple(kind_bits, rows, N, K, batch, interleaved, scratch_mib);
    if (const auto found = g_batch_ex.get(dev, key)) return *found;
    if (!measure || core::timing_depth != 0) return Pick::lib;
    const core::TuneCache cache(q, scratch_mib);
    const auto disk_key = core::tune_fields({x_t, w_nk, rows, N, K, batch, interleaved});
    int64_t saved[1];
    if (const auto value = cache.get("gemm.batch_ex", disk_key);
        value && core::parse_tune_fields(*value, saved) && (saved[0] == (int) Pick::lib || saved[0] == (int) Pick::dnn))
        return g_batch_ex.put(dev, key, (Pick) saved[0]);
    std::vector<core::TimedCandidate> runs;
    runs.push_back({[&] { lib(); return true; }});
    runs.push_back({[&] { return dnn(); }});
    const int64_t now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                               std::chrono::steady_clock::now().time_since_epoch()).count();
    const int64_t prev_ns = g_last_trial_ns.load(std::memory_order_relaxed);
    const double warm_s = (prev_ns == 0 || (now_ns - prev_ns) > 50'000'000LL) ? 0.10 : 0.015;
    double lib_s = 0, dnn_s = 0;
    try {
        const auto measured = core::timed_choice(runs, [&] { q.wait_and_throw(); }, 5, 1.05, warm_s);
        lib_s = measured.seconds[0];
        dnn_s = measured.seconds[1];
    } catch (const std::exception& e) {
        std::fprintf(stderr, "xestrata: measuring a batched dense product: %s\n", e.what());
        lib_s = dnn_s = 0;
    }
    g_last_trial_ns.store(std::chrono::duration_cast<std::chrono::nanoseconds>(
                              std::chrono::steady_clock::now().time_since_epoch()).count(),
                          std::memory_order_relaxed);
    const Pick pick = dnn_s > 0 && !(lib_s > 0 && lib_s * 1.05 < dnn_s) ? Pick::dnn : Pick::lib;
    if (lib_s <= 0) return pick;
    if (dnn_s <= 0) return g_batch_ex.put(dev, key, pick);
    const auto [kept, first] =
        g_batch_ex.put_first(dev, key, pick, [&](const auto& shape) { return std::get<0>(shape) == kind_bits; });
    const core::TuneCache settled(q, scratch_mib);
    settled.put("gemm.batch_ex", disk_key, core::tune_fields({(int) kept}));
    settled.flush();
    if (first || strata::env_get("TRACE") != nullptr) {
        const double flop = 2.0 * (double) batch * (double) T * (double) N * (double) K;
        static const char* const kForm[4] = {"NN", "NT", "TN", "TT"};
        std::fprintf(stderr,
                     "xestrata: batched FP16 %s products (%lld x %lld x %lld x %lld%s: oneMKL %.1f TFLOPS, oneDNN %.1f: %s)\n",
                     kForm[kind_bits], (long long) batch, (long long) T, (long long) N, (long long) K,
                     interleaved ? " interleaved" : "", flop / lib_s / 1e12, flop / dnn_s / 1e12,
                     kept == Pick::dnn ? "oneDNN" : "oneMath");
    }
    return kept;
}

#if STRATA_ONEMATH
// STRATA_DENSE_F32=1 (opt-in, upstream 40ba0cf9): the FP16 products as FP32 ones on FP32 copies of both operands.
// For FP16 operands with FP32 sums cuBLAS 12.4 has two Maxwell kernels on a Tesla P40 and picks the slow one for most
// chunk sizes (qkv 10240 x 2560 at 7.6 TFLOPS up to T 7040, 4.3 from T 7041); its SGEMM runs at 8.4-9.8 from T 512,
// and for the engine's shapes upstream measured the same bits as the FP16 call.  That is the cuBLAS build's property,
// so opt-in.  The copies are kept per queue and grown to the largest product (a few hundred MiB for the big ones).
// The product with FP16 sums into FP16 rows Y16 (row stride ldy): oneMath's half GEMM (cuBLAS's HGEMM on NVIDIA GPUs,
// where GeForce cards run it at twice the FP32 sums' rate); false where oneMath has none for the GPU, or it failed.
bool half_out(const uint16_t* X, const uint16_t* W, uint16_t* Y16, int64_t T, int64_t N, int64_t K, int64_t ldy,
              void* stream) {
    sycl::queue& q = core::Runtime::get().stream(stream);
    if (!backend(q.get_device()).blas) return false;
#if defined(STRATA_CUDA_CUBLASLT)
    if (strata::kernels::cublaslt_dense_f16(X, W, Y16, T, N, K, ldy, !prefill_fp32_ref_enabled(), stream)) return true;
#endif
    try {
        namespace om = oneapi::math;
        om::blas::column_major::gemm(q, om::transpose::trans, om::transpose::nontrans, N, T, K, sycl::half(1.0f),
                                     reinterpret_cast<const sycl::half*>(W), K, reinterpret_cast<const sycl::half*>(X),
                                     K, sycl::half(0.0f), reinterpret_cast<sycl::half*>(Y16), ldy);
    } catch (const oneapi::math::exception& e) {
        platform::downgrade("gemm.onemath_f16_sums", std::string("oneMath (FP16 sums): ") + e.what() +
                                                     "; the FP32 sums instead");
        return false;
    }
    return true;
}

// f16's half_sums: half_out into the W0-3 budgeted AuxW8Fp8Scratch slot, then widened into Y.
bool half_sums(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
               void* stream) {
    if (prefill_fp32_ref_enabled()) return false;
    sycl::queue& q = core::Runtime::get().stream(stream);
    const Backend b = backend(q.get_device());
    if (!b.blas) return false;
    const uint64_t need_bytes = static_cast<uint64_t>(T) * static_cast<uint64_t>(N) * sizeof(sycl::half);
    const core::BudgetGrant g = core::PrefillVramBudget::for_stream(stream).acquire(
        core::BudgetSlot::AuxW8Fp8Scratch, need_bytes, need_bytes, 256, stream);
    if (!g.ok()) return false;
    auto* yh = static_cast<sycl::half*>(g.ptr);
    if (!half_out(X, W, reinterpret_cast<uint16_t*>(yh), T, N, K, N, stream)) return false;
    strata::kernels::for_rows_cols(q, T, N, [=](int64_t t, int64_t n) { Y[t * ldy + n] = (float) yh[t * N + n]; });
    return true;
}

// the X and W copies of dense_f32: allocated through W0-3 PrefillVramBudget (AuxW8Fp8Scratch).
bool dense_f32(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
               void* stream) {
    static const bool on = env_on("DENSE_F32");
    if (!on) return false;
    sycl::queue& q = core::Runtime::get().stream(stream);
    const Backend b = backend(q.get_device());
    if (!b.blas) return false;
    const uint64_t need_bytes = static_cast<uint64_t>(T + N) * static_cast<uint64_t>(K) * sizeof(float);
    const core::BudgetGrant g = core::PrefillVramBudget::for_stream(stream).acquire(
        core::BudgetSlot::AuxW8Fp8Scratch, need_bytes, need_bytes, 256, stream);
    if (!g.ok()) return false;
    auto* buf = static_cast<float*>(g.ptr);
    float* xf = buf;
    float* wf = buf + (size_t) T * (size_t) K;
    const auto* xh = reinterpret_cast<const sycl::half*>(X);
    const auto* wh = reinterpret_cast<const sycl::half*>(W);
    q.parallel_for(sycl::range<1>((size_t) T * (size_t) K), [=](sycl::id<1> i) { xf[i] = (float) xh[i]; });
    q.parallel_for(sycl::range<1>((size_t) N * (size_t) K), [=](sycl::id<1> i) { wf[i] = (float) wh[i]; });
    try {
        namespace om = oneapi::math;
        om::blas::column_major::gemm(q, om::transpose::trans, om::transpose::nontrans, N, T, K, 1.0f, wf, K, xf, K, 0.0f,
                                     Y, ldy);
        return true;
    } catch (const oneapi::math::exception& e) {
        std::fprintf(stderr, "xestrata: oneMath (XESTRATA_DENSE_F32): %s; the FP16 products instead\n", e.what());
        return false;
    }
}
#endif
}  // namespace

void Gemm::prepare() {
#if STRATA_ONEMATH
    // A backend's first product loads its library and its kernels (cuBLAS: about 0.6 s on an RTX 4070, inside the
    // first prompt): one small product of each type on a queue of its own, beside the model's loading.  An error of the
    // BF16 one (thrown, or reported by the queue afterwards) leaves the BF16 products to XeStrata's own kernels.
    sycl::queue& c = core::Runtime::get().compute();
    add_library_dirs();
    std::lock_guard<std::mutex> lock(g_mutex);
    Backend& b = g_backends[c.get_device()];
    if (!b.blas || b.ready.valid()) return;
    b.ready = std::async(std::launch::async, [ctx = c.get_context(), dev = c.get_device()]() -> Trial {
        constexpr int64_t n = 16;
        constexpr size_t tile = (size_t) n * n;
        auto failed = std::make_shared<bool>(false);
        sycl::queue q(ctx, dev, [failed](const sycl::exception_list& l) { *failed = *failed || l.size() > 0; },
                      sycl::property::queue::in_order{});
        auto* x = sycl::malloc_device<uint16_t>(2 * tile, q);
        auto* y = sycl::malloc_device<float>(tile, q);
        Trial t;
        try {
            q.fill<uint16_t>(x, 0, 2 * tile);
            om_product<sycl::half>(q, x, x + tile, y, n, n, n, n, false);
            q.wait_and_throw();
            try {
                om_product<oneapi::math::bfloat16>(q, x, x + tile, y, n, n, n, n, false);
                q.wait_and_throw();
            } catch (const std::exception&) {
                t.bf16 = false;
            }
            t.bf16 = t.bf16 && !*failed;
        } catch (const oneapi::math::exception& e) {
            t.why = e.what();
        }
        q.wait();
        sycl::free(x, q);
        sycl::free(y, q);
        return t;
    }).share();
#endif
}

void Gemm::finish() {
#if STRATA_ONEMATH
    std::vector<std::shared_future<Trial>> running;
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        for (const auto& [dev, b] : g_backends)
            if (b.ready.valid()) running.push_back(b.ready);
    }
    for (const auto& f : running) f.wait();
#endif
}

void Gemm::settle() {
#if STRATA_ONEMATH
    (void) backend(core::Runtime::get().compute().get_device());
#endif
}

void Gemm::trace_training() { g_training_trace.store(true, std::memory_order_relaxed); }

const char* Gemm::path() {
    // what runs the products on the current GPU, said as the report finds it: oneMath with the library its backend
    // for the device's SYCL backend uses, or XeStrata's own kernels in the form they take; the own kernels also run
    // the products oneMath does not (the experts' grouped ones), so that form is said beside oneMath
    static thread_local std::string text;
    const std::string own = std::string("XeStrata's own kernels (") + strata::kernels::gemm_path(XmxType::f16) + ")";
    // oneDNN's said where own_first can take it (asked only there: the question makes its engine)
    const auto or_dnn = [] { return dnn_candidate(nullptr) ? std::string(" or oneDNN") : std::string(); };
    text = own;
#if STRATA_ONEMATH
    const sycl::device dev = core::Runtime::get().device();
    const sycl::backend be = dev.get_backend();
    const char* lib = be == sycl::backend::ext_oneapi_hip    ? "rocBLAS"
                      : be == sycl::backend::ext_oneapi_cuda
                          ? (strata::kernels::cublaslt_usable(nullptr) ? "cuBLASLt/cuBLAS" : "cuBLAS")
                          : "oneMKL";
    if (backend(dev).blas && strata::kernels::mma_products(XmxType::f16)) {
        text = own + " or oneMath (" + lib + ")" + or_dnn() + ", the faster a product's shape";
    } else if (!backend(dev).blas) {
        if (const std::string d = or_dnn(); !d.empty()) text = own + d + ", the faster a product's shape";
    } else {
        const std::string d = or_dnn();
        text = d.empty()
                   ? std::string("oneMath (") + lib + "), " + own + " for the rest"
                   : std::string("oneMath (") + lib + ")" + d + ", the faster a product's shape; " + own + " for the rest";
    }
#else
    if (const std::string d = or_dnn(); !d.empty()) text = own + d + ", the faster a product's shape";
#endif
    return text.c_str();
}

Gemm::~Gemm() {
    if (!external_ && scratch_) {
        core::graph_epoch_bump();
        strata::gpu::free(scratch_);
    }
    if (tc_w_) {
        core::graph_epoch_bump();
        strata::gpu::free(tc_w_);
    }
    if (tc_x_) {
        core::graph_epoch_bump();
        strata::gpu::free(tc_x_);
    }
}

void Gemm::init_external(void* stream, uint16_t* scratch, int64_t scratch_elems) {
    stream_ = stream;
    external_ = true;
    scratch_ = scratch;
    scratch_elems_ = scratch_elems;
    iqr_cache_.valid = false;
}

void Gemm::rebind(uint16_t* scratch, int64_t scratch_elems) {
    if (scratch_ != nullptr && (scratch_ != scratch || scratch_elems_ != scratch_elems)) core::graph_epoch_bump();
    scratch_ = scratch;
    scratch_elems_ = scratch_elems;
    iqr_cache_.valid = false;
}


bool Gemm::init(void* stream, int64_t scratch_elems, std::string& err) {
    stream_ = stream;
    if (scratch_elems > 0 && !strata::gpu::alloc_device(&scratch_, (size_t) scratch_elems * 2)) {
        err = "prefill gemm: dequant scratch of " + std::to_string(scratch_elems * 2 >> 20) + " MiB";
        return false;
    }
    scratch_elems_ = scratch_elems;
    iqr_cache_.valid = false;
    return true;
}

// The BF16 products on a GPU whose matrix engines take FP16 and not BF16 (NVIDIA's before sm_80, where cuBLAS runs BF16
// inputs on an FP32 kernel without the tensor cores: a fifth of a 4K prompt on an RTX 2080 Ti, upstream f2fb7c1,
// ff6f9f1): W, then X a slice at a time, converted to FP16 in this instance's own buffers and multiplied as FP16 (FP32
// accumulation).  The conversion is exact for every value in FP16's normal range, where the weights and the normalized
// activations are; the finite ones past it saturate.  An accumulating product (STRATA_PREFILL_BF16X2's remainder, deep
// in FP16's subnormal range) and a single output row keep the BF16 path, as does a failed allocation.
// STRATA_BF16_TC=0 turns it off.
bool Gemm::bf16_through_f16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K,
                            int64_t ldy) {
    static const bool off = [] {
        const char* v = strata::env_get("BF16_TC");
        return v != nullptr && v[0] == '0';
    }();
    if (off || N <= 1 || K <= 0 || !strata::kernels::f16_only_matrix_engines()) return false;
    constexpr int64_t kXSliceElems = 16ll << 20;   // 32 MiB of FP16 activations a slice (upstream's)
    const int64_t x_rows = std::max<int64_t>(1, std::min<int64_t>(T, kXSliceElems / K));
    const auto grow = [this](uint16_t*& p, int64_t& have, int64_t want) {
        if (have >= want) return true;
        if (stream_ != nullptr && strata::gpu::is_capturing(stream_)) return false;
        if (p) {
            strata::gpu::stream_sync(stream_);   // the products queued on the old buffer
            core::graph_epoch_bump();
            strata::gpu::free(p);
        }
        p = static_cast<uint16_t*>(strata::gpu::alloc_device((size_t) want * 2));
        have = p ? want : 0;
        return p != nullptr;
    };
    if (!grow(tc_w_, tc_w_elems_, N * K) || !grow(tc_x_, tc_x_elems_, x_rows * K)) return false;
    bf16_to_f16(W, tc_w_, N * K, stream_);
    for (int64_t t0 = 0; t0 < T; t0 += x_rows) {
        const int64_t nt = std::min(x_rows, T - t0);
        bf16_to_f16(X + t0 * K, tc_x_, nt * K, stream_);
        f16(tc_x_, tc_w_, Y + t0 * ldy, nt, N, K, ldy);
    }
    return true;
}

void Gemm::bf16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                bool accumulate) {
    if (T <= 0 || N <= 0) return;
    if (ldy <= 0) ldy = N;
    // Skinny BF16 outputs (N <= 64, e.g. ssm_alpha/beta and hc_inject) on Intel GPUs bypass oneMKL / oneDNN and run
    // on XeStrata's own fixed-order kernels (xmx_gemm when aligned, else gemm_rows): oneMKL's split-K accumulation
    // varies from launch to launch on these shapes and flips greedy/GDN runs (upstream 0f3ae296b).
    // XESTRATA_SYCL_BF16_DET / STRATA_SYCL_BF16_DET: 0 = library/auto, 1 = Intel N <= 64 (default), 2 = all GPUs/N.
    static const int det_mode = [] {
        const char* v = strata::env_get("SYCL_BF16_DET");
        return v == nullptr || v[0] == '\0' ? 1 : (int) std::strtol(v, nullptr, 10);
    }();
    if (det_mode == 2) {
        training_gemm("bf16", "own", T, N, K);
        strata::kernels::gemm_rows(XmxType::bf16, X, W, Y, T, N, K, ldy, stream_, accumulate);
        return;
    }
    if (det_mode != 0 && N <= 64) {
        const auto be = core::Runtime::get().stream(stream_).get_device().get_backend();
        if (be != sycl::backend::ext_oneapi_cuda && be != sycl::backend::ext_oneapi_hip) {
            training_gemm("bf16", "own", T, N, K);
            if (strata::kernels::xmx_gemm_ok(X, W, Y, N, K, ldy))
                strata::kernels::xmx_gemm(XmxType::bf16, X, W, Y, T, N, K, ldy, stream_, accumulate);
            else
                strata::kernels::gemm_rows(XmxType::bf16, X, W, Y, T, N, K, ldy, stream_, accumulate);
            return;
        }
    }
    if (!accumulate && bf16_through_f16(X, W, Y, T, N, K, ldy)) {
        training_gemm("bf16", "converted-f16", T, N, K);
        return;
    }
    std::function<void(int64_t)> lib;
#if STRATA_ONEMATH
    lib = [&](int64_t t) {
        product<oneapi::math::bfloat16>(core::Runtime::get().stream(stream_), stream_, X, W, Y, t, N, K, ldy, false);
    };
#endif
    const Pick pick =
        strata::kernels::xmx_gemm_ok(X, W, Y, N, K, ldy)
            ? own_first(stream_, Own::bf16, T, N, K, tune_scratch_mib(), !accumulate,
                        [&](int64_t t) { strata::kernels::xmx_gemm(XmxType::bf16, X, W, Y, t, N, K, ldy, stream_); },
                        lib,
                        [&](int64_t t) {
                            return strata::kernels::onednn_dense(true, X, W, Y, t, N, K, ldy, false, stream_);
                        })
            : Pick::lib;
    if (pick == Pick::dnn && strata::kernels::onednn_dense(true, X, W, Y, T, N, K, ldy, accumulate, stream_)) {
        training_gemm("bf16", "oneDNN", T, N, K);
        return;
    }
#if STRATA_ONEMATH
    if (pick != Pick::own && blas<oneapi::math::bfloat16>(X, W, Y, T, N, K, ldy, accumulate, stream_)) {
        training_gemm("bf16", "oneMath", T, N, K);
        return;
    }
#endif
    training_gemm("bf16", "own", T, N, K);
    if (strata::kernels::xmx_gemm_ok(X, W, Y, N, K, ldy))
        strata::kernels::xmx_gemm(XmxType::bf16, X, W, Y, T, N, K, ldy, stream_, accumulate);
    else
        strata::kernels::gemm_rows(XmxType::bf16, X, W, Y, T, N, K, ldy, stream_, accumulate);
}

bool Gemm::iqr_signed_i8(const strata::kernels::iqr::WeightDev& w, ActView x, ActView y, ActView x16) {
    namespace k = strata::kernels;
    using k::iqr::ScaleKind;
    if (w.form.is_mix_v2()) return false;
    if (prefill_fp32_ref_enabled() || x.rows < 32 || w.form.kind != k::iqr::Kind::SignedI8 || w.form.rotated ||
        (w.form.scale != ScaleKind::Bf16Group128 && w.form.scale != ScaleKind::U8Group256RowBf16) ||
        x.cols <= 0 || y.cols <= 0 || x.cols != w.cols || y.cols != w.rows || y.rows != x.rows || x16.rows != x.rows || x16.cols != x.cols ||
        x.ld_elems != x.cols || x16.ld_elems != x.cols || !x.valid() || !y.valid() || !x16.valid() ||
        !scratch_ || scratch_elems_ / x.cols < 16 || !k::f16_matrix_engines()) return false;
    x.require_rot(RotState::None);
    x16.require_rot(RotState::None);
    auto* out = y.as_f32();
    auto* in = x16.as_f16();
    const int64_t fit = scratch_elems_ / x.cols;
    const int64_t tile = fit >= y.cols ? y.cols : (fit & ~15LL);
    if (!k::xmx_gemm_ok(in, scratch_, out, tile, x.cols, y.ld_elems) || y.cols % 16 != 0) return false;
    iqr_cache_.valid = false;
    const float* src = x.as_f32();
    auto& q = core::Runtime::get().stream(stream_);
    k::rows16::saturated(q, x.rows * x.cols, in, [=](int64_t i) { return src[i]; });
    for (int64_t n0 = 0; n0 < y.cols; n0 += tile) {
        const int64_t nc = std::min(tile, y.cols - n0);
        k::rad_ops::iqr_dequant_f16(w, n0, nc, scratch_, stream_, /*unrotated=*/true);
        f16(in, scratch_, out + n0, x.rows, nc, x.cols, y.ld_elems);
    }
    return true;
}

bool Gemm::iqr_bf16(const uint16_t* X_f16, const strata::kernels::iqr::WeightDev& w, uint16_t* Y_bf16, int64_t T,
                    int64_t ldy) {
    namespace k = strata::kernels;
    if (T <= 0 || w.rows <= 0 || w.cols <= 0) return true;
    const int64_t N = w.rows;
    const int64_t K = w.cols;
    const int64_t ld = ldy > 0 ? ldy : N;
    const bool is_v2 = w.form.is_mix_v2();
    if (!scratch_ || scratch_elems_ / K < 16) return false;
    const bool mma_kind = (w.form.kind == k::iqr::Kind::TrellisMad && w.form.bits >= 2 && w.form.bits <= 7) ||
                          w.form.kind == k::iqr::Kind::SignedI8 ||
                          (is_v2 && (w.form.kind == k::iqr::Kind::TrellisLut ||
                                     w.form.kind == k::iqr::Kind::TrellisMadG));
    const bool g256 = !is_v2 && (w.form.scale == k::iqr::ScaleKind::U8Group256RowBf16);
    if (prefill_fp32_ref_enabled() || !mma_kind || (K % k::iqr::kBlockK) != 0 ||
        (g256 && (K % 256) != 0) || (!is_v2 && (T < 2 || !k::iqr::mma_usable(stream_)))) {
        return false;
    }
    const size_t scr_bytes = static_cast<size_t>(scratch_elems_) * sizeof(uint16_t);
    const int64_t ngrp = K / (g256 ? 256 : k::iqr::kBlockK);
    const size_t per_row_bytes = static_cast<size_t>(K) + static_cast<size_t>(ngrp) * sizeof(float);
    if (scr_bytes <= 512u || per_row_bytes == 0u) return false;
    const int64_t max_rows = std::max<int64_t>(1, static_cast<int64_t>((scr_bytes - 512u) / per_row_bytes));
    const auto sm = g256 ? k::iqr::ActScaleMode::Group256 : k::iqr::ActScaleMode::Group128;
    auto* scr_u8 = reinterpret_cast<uint8_t*>(scratch_);
    auto quant_rows = [&](const uint16_t* src, int64_t rows, int8_t* xq, float* xs) {
        if (is_v2) {
            k::iqr::had_quant_act_v2_i8_f16(src, K, static_cast<int>(rows), static_cast<int>(K), w.form.fwht_block,
                                            w.xform_smooth_inv, w.xform_sign, xq, xs, stream_);
        } else {
            k::iqr::had_quant_act_i8_f16(src, K, static_cast<int>(rows), static_cast<int>(K), xq, xs, sm, stream_,
                                         w.form.rotated);
        }
    };
    if (T <= max_rows) {
        auto* xq = reinterpret_cast<int8_t*>(scr_u8);
        const size_t xq_bytes = k::iqr::align256(static_cast<size_t>(T) * static_cast<size_t>(K));
        auto* xs = reinterpret_cast<float*>(scr_u8 + xq_bytes);
        const bool hit = iqr_cache_.valid && iqr_cache_.x == X_f16 && iqr_cache_.T == T && iqr_cache_.K == K &&
                         iqr_cache_.stream == stream_ && iqr_cache_.is_v2 == is_v2 &&
                         (is_v2 ? (iqr_cache_.fwht_block == w.form.fwht_block && iqr_cache_.xform_id == w.form.xform_id)
                                : (iqr_cache_.rotated == w.form.rotated && iqr_cache_.g256 == g256)) &&
                         iqr_cache_.xq == xq && iqr_cache_.xs == xs;
        if (!hit) {
            quant_rows(X_f16, T, xq, xs);
            iqr_cache_ = {X_f16, T, K, w.form.rotated, g256, is_v2, w.form.fwht_block, w.form.xform_id, stream_, xq, xs,
                          true};
        }
        k::iqr::gemm_bf16(w, xq, xs, static_cast<int>(T), Y_bf16, ld, stream_);
        return true;
    }
    iqr_cache_.valid = false;
    for (int64_t t0 = 0; t0 < T; t0 += max_rows) {
        const int64_t nt = std::min(max_rows, T - t0);
        auto* xq = reinterpret_cast<int8_t*>(scr_u8);
        const size_t xq_bytes = k::iqr::align256(static_cast<size_t>(nt) * static_cast<size_t>(K));
        auto* xs = reinterpret_cast<float*>(scr_u8 + xq_bytes);
        quant_rows(X_f16 + t0 * K, nt, xq, xs);
        k::iqr::gemm_bf16(w, xq, xs, static_cast<int>(nt), Y_bf16 + t0 * ld, ld, stream_);
    }
    return true;
}

bool Gemm::iqr_pair(const uint16_t* X_f16, const strata::kernels::iqr::WeightDev& w0,
                    const strata::kernels::iqr::WeightDev& w1, void* Y0, int64_t ldy0, int out_kind0, void* Y1,
                    int64_t ldy1, int out_kind1, int64_t T) {
    namespace k = strata::kernels;
    if (T <= 0 || w0.rows <= 0 || w1.rows <= 0 || w0.cols <= 0) return true;
    if (w0.cols != w1.cols || !w0.form.same_act_contract(w1.form) || out_kind0 < 0 || out_kind0 > 2 || out_kind1 < 0 ||
        out_kind1 > 2 || !Y0 || !Y1) {
        return false;
    }
    const int64_t K = w0.cols;
    const int64_t ld0 = ldy0 > 0 ? ldy0 : w0.rows;
    const int64_t ld1 = ldy1 > 0 ? ldy1 : w1.rows;
    const bool is_v2 = w0.form.is_mix_v2();
    if (!scratch_ || scratch_elems_ / K < 16) return false;
    auto is_mma_kind = [&](const k::iqr::WeightDev& w) noexcept {
        return (w.form.kind == k::iqr::Kind::TrellisMad && w.form.bits >= 2 && w.form.bits <= 7) ||
               w.form.kind == k::iqr::Kind::SignedI8 ||
               (is_v2 && (w.form.kind == k::iqr::Kind::TrellisLut ||
                          w.form.kind == k::iqr::Kind::TrellisMadG));
    };
    const bool g256 = !is_v2 && w0.form.has_256_group();
    if (prefill_fp32_ref_enabled() || !is_mma_kind(w0) || !is_mma_kind(w1) || (K % k::iqr::kBlockK) != 0 ||
        (g256 && (K % 256) != 0) || (!is_v2 && (T < 2 || !k::iqr::mma_usable(stream_)))) {
        return false;
    }
    const size_t scr_bytes = static_cast<size_t>(scratch_elems_) * sizeof(uint16_t);
    const int64_t ngrp = K / (g256 ? 256 : k::iqr::kBlockK);
    const size_t per_row_bytes = static_cast<size_t>(K) + static_cast<size_t>(ngrp) * sizeof(float);
    if (scr_bytes <= 512u || per_row_bytes == 0u) return false;
    const int64_t max_rows = std::max<int64_t>(1, static_cast<int64_t>((scr_bytes - 512u) / per_row_bytes));
    const auto sm = g256 ? k::iqr::ActScaleMode::Group256 : k::iqr::ActScaleMode::Group128;
    auto* scr_u8 = reinterpret_cast<uint8_t*>(scratch_);
    auto quant_rows = [&](const uint16_t* src, int64_t rows, int8_t* xq, float* xs) {
        if (is_v2) {
            k::iqr::had_quant_act_v2_i8_f16(src, K, static_cast<int>(rows), static_cast<int>(K), w0.form.fwht_block,
                                            w0.xform_smooth_inv, w0.xform_sign, xq, xs, stream_);
        } else {
            k::iqr::had_quant_act_i8_f16(src, K, static_cast<int>(rows), static_cast<int>(K), xq, xs, sm, stream_,
                                         w0.form.rotated);
        }
    };
    if (T <= max_rows) {
        auto* xq = reinterpret_cast<int8_t*>(scr_u8);
        const size_t xq_bytes = k::iqr::align256(static_cast<size_t>(T) * static_cast<size_t>(K));
        auto* xs = reinterpret_cast<float*>(scr_u8 + xq_bytes);
        const bool hit = iqr_cache_.valid && iqr_cache_.x == X_f16 && iqr_cache_.T == T && iqr_cache_.K == K &&
                         iqr_cache_.stream == stream_ && iqr_cache_.is_v2 == is_v2 &&
                         (is_v2 ? (iqr_cache_.fwht_block == w0.form.fwht_block && iqr_cache_.xform_id == w0.form.xform_id)
                                : (iqr_cache_.rotated == w0.form.rotated && iqr_cache_.g256 == g256)) &&
                         iqr_cache_.xq == xq && iqr_cache_.xs == xs;
        if (!hit) {
            quant_rows(X_f16, T, xq, xs);
            iqr_cache_ = {X_f16, T, K, w0.form.rotated, g256, is_v2, w0.form.fwht_block, w0.form.xform_id, stream_, xq,
                          xs, true};
        }
        k::iqr::gemm_pair_ex(w0, w1, xq, xs, static_cast<int>(T), Y0, ld0, out_kind0, Y1, ld1, out_kind1, stream_);
        return true;
    }
    iqr_cache_.valid = false;
    const size_t e0 = (out_kind0 == 0) ? sizeof(float) : sizeof(uint16_t);
    const size_t e1 = (out_kind1 == 0) ? sizeof(float) : sizeof(uint16_t);
    for (int64_t t0 = 0; t0 < T; t0 += max_rows) {
        const int64_t nt = std::min(max_rows, T - t0);
        auto* xq = reinterpret_cast<int8_t*>(scr_u8);
        const size_t xq_bytes = k::iqr::align256(static_cast<size_t>(nt) * static_cast<size_t>(K));
        auto* xs = reinterpret_cast<float*>(scr_u8 + xq_bytes);
        quant_rows(X_f16 + t0 * K, nt, xq, xs);
        void* y0_s = static_cast<uint8_t*>(Y0) + static_cast<size_t>(t0) * static_cast<size_t>(ld0) * e0;
        void* y1_s = static_cast<uint8_t*>(Y1) + static_cast<size_t>(t0) * static_cast<size_t>(ld1) * e1;
        k::iqr::gemm_pair_ex(w0, w1, xq, xs, static_cast<int>(nt), y0_s, ld0, out_kind0, y1_s, ld1, out_kind1,
                             stream_);
    }
    return true;
}

void Gemm::iqr(const uint16_t* X_f16, const strata::kernels::iqr::WeightDev& w, float* Y, int64_t T, int64_t ldy) {
    namespace k = strata::kernels;
    if (T <= 0 || w.rows <= 0 || w.cols <= 0) return;
    const int64_t N = w.rows;
    const int64_t K = w.cols;
    const int64_t ld = ldy > 0 ? ldy : N;
    const bool is_v2 = w.form.is_mix_v2();
    if (!scratch_ || scratch_elems_ / K < 16)
        throw std::runtime_error("Gemm::iqr: dequant scratch too small for weight width");

    if (is_v2) {
        if ((K % k::iqr::kBlockK) != 0) {
            throw std::runtime_error("Gemm::iqr: MIX2 v2 requires K % 128 == 0");
        }
        const size_t scr_bytes = static_cast<size_t>(scratch_elems_) * sizeof(uint16_t);
        const int64_t ngrp = K / k::iqr::kBlockK;
        const size_t per_row_bytes = static_cast<size_t>(K) + static_cast<size_t>(ngrp) * sizeof(float);
        if (scr_bytes <= 512u || per_row_bytes == 0u || (scr_bytes - 512u) < per_row_bytes) {
            throw std::runtime_error("Gemm::iqr: MIX2 v2 scratch too small for integer A8 activation path");
        }
        const int64_t max_rows = std::max<int64_t>(1, static_cast<int64_t>((scr_bytes - 512u) / per_row_bytes));
        auto* scr_u8 = reinterpret_cast<uint8_t*>(scratch_);
        if (T <= max_rows) {
            auto* xq = reinterpret_cast<int8_t*>(scr_u8);
            const size_t xq_bytes = k::iqr::align256(static_cast<size_t>(T) * static_cast<size_t>(K));
            auto* xs = reinterpret_cast<float*>(scr_u8 + xq_bytes);
            const bool hit = iqr_cache_.valid && iqr_cache_.x == X_f16 && iqr_cache_.T == T && iqr_cache_.K == K &&
                             iqr_cache_.stream == stream_ && iqr_cache_.is_v2 &&
                             iqr_cache_.fwht_block == w.form.fwht_block && iqr_cache_.xform_id == w.form.xform_id &&
                             iqr_cache_.xq == xq && iqr_cache_.xs == xs;
            if (!hit) {
                k::iqr::had_quant_act_v2_i8_f16(X_f16, K, static_cast<int>(T), static_cast<int>(K), w.form.fwht_block,
                                                w.xform_smooth_inv, w.xform_sign, xq, xs, stream_);
                iqr_cache_ = {X_f16, T, K, w.form.rotated, false, true, w.form.fwht_block, w.form.xform_id, stream_, xq,
                              xs, true};
            }
            k::iqr::gemm(w, xq, xs, static_cast<int>(T), Y, ld, stream_);
            return;
        }
        iqr_cache_.valid = false;
        for (int64_t t0 = 0; t0 < T; t0 += max_rows) {
            const int64_t nt = std::min(max_rows, T - t0);
            auto* xq = reinterpret_cast<int8_t*>(scr_u8);
            const size_t xq_bytes = k::iqr::align256(static_cast<size_t>(nt) * static_cast<size_t>(K));
            auto* xs = reinterpret_cast<float*>(scr_u8 + xq_bytes);
            k::iqr::had_quant_act_v2_i8_f16(X_f16 + t0 * K, K, static_cast<int>(nt), static_cast<int>(K),
                                            w.form.fwht_block, w.xform_smooth_inv, w.xform_sign, xq, xs, stream_);
            k::iqr::gemm(w, xq, xs, static_cast<int>(nt), Y + t0 * ld, ld, stream_);
        }
        return;
    }

    // Fast path: 3-GPU INT8 matrix-engine path (Intel XMX, AMD WMMA, NVIDIA sm_80+ mma_s8) directly on compressed
    // TrellisMad / SignedI8 weights, skipping FP16 weight dequantization and doubling peak matrix throughput.
    const bool mma_kind = (w.form.kind == k::iqr::Kind::TrellisMad && w.form.bits >= 2 && w.form.bits <= 7) ||
                          w.form.kind == k::iqr::Kind::SignedI8;
    const bool g256 = (w.form.scale == k::iqr::ScaleKind::U8Group256RowBf16);
    if (!prefill_fp32_ref_enabled() && mma_kind && T >= 2 && (K % k::iqr::kBlockK) == 0 &&
        (!g256 || (K % 256) == 0) && k::iqr::mma_usable(stream_)) {
        const size_t scr_bytes = static_cast<size_t>(scratch_elems_) * sizeof(uint16_t);
        const int64_t ngrp = K / (g256 ? 256 : k::iqr::kBlockK);
        const size_t per_row_bytes = static_cast<size_t>(K) + static_cast<size_t>(ngrp) * sizeof(float);
        if (scr_bytes > 512u && per_row_bytes > 0u) {
            const int64_t max_rows = std::max<int64_t>(1, static_cast<int64_t>((scr_bytes - 512u) / per_row_bytes));
            const auto sm = g256 ? k::iqr::ActScaleMode::Group256 : k::iqr::ActScaleMode::Group128;
            auto* scr_u8 = reinterpret_cast<uint8_t*>(scratch_);
            if (T <= max_rows) {
                auto* xq = reinterpret_cast<int8_t*>(scr_u8);
                const size_t xq_bytes = k::iqr::align256(static_cast<size_t>(T) * static_cast<size_t>(K));
                auto* xs = reinterpret_cast<float*>(scr_u8 + xq_bytes);
                const bool hit = iqr_cache_.valid && iqr_cache_.x == X_f16 && iqr_cache_.T == T && iqr_cache_.K == K &&
                                 iqr_cache_.stream == stream_ && !iqr_cache_.is_v2 &&
                                 iqr_cache_.rotated == w.form.rotated && iqr_cache_.g256 == g256 &&
                                 iqr_cache_.xq == xq && iqr_cache_.xs == xs;
                if (!hit) {
                    k::iqr::had_quant_act_i8_f16(X_f16, K, static_cast<int>(T), static_cast<int>(K), xq, xs, sm,
                                                 stream_, w.form.rotated);
                    iqr_cache_ = {X_f16, T, K, w.form.rotated, g256, false, 0, 0, stream_, xq, xs, true};
                }
                k::iqr::gemm(w, xq, xs, static_cast<int>(T), Y, ld, stream_);
                return;
            }
            iqr_cache_.valid = false;
            for (int64_t t0 = 0; t0 < T; t0 += max_rows) {
                const int64_t nt = std::min(max_rows, T - t0);
                auto* xq = reinterpret_cast<int8_t*>(scr_u8);
                const size_t xq_bytes = k::iqr::align256(static_cast<size_t>(nt) * static_cast<size_t>(K));
                auto* xs = reinterpret_cast<float*>(scr_u8 + xq_bytes);
                k::iqr::had_quant_act_i8_f16(X_f16 + t0 * K, K, static_cast<int>(nt), static_cast<int>(K), xq, xs, sm,
                                             stream_, w.form.rotated);
                k::iqr::gemm(w, xq, xs, static_cast<int>(nt), Y + t0 * ld, ld, stream_);
            }
            return;
        }
    }
    iqr_cache_.valid = false;

    const bool rotated = w.form.rotated;
    const int64_t fit = scratch_elems_ / K;
    const int64_t tile = (w.form.kind == k::iqr::Kind::SignedI8)
                             ? std::min(N, fit)
                             : std::min(N, (fit / 16) * 16);
    if (tile <= 0) throw std::runtime_error("Gemm::iqr: dequant scratch cannot hold one weight tile");

    if (!rotated) {
        for (int64_t n0 = 0; n0 < N; n0 += tile) {
            const int64_t nr = std::min(tile, N - n0);
            k::rad_ops::iqr_dequant_f16(w, n0, nr, scratch_, stream_, /*unrotated=*/true);
            f16(X_f16, scratch_, Y + n0, T, nr, K, ld);
        }
        return;
    }

    constexpr int64_t kXSliceElems = 16ll << 20;
    const int64_t x_rows = std::max<int64_t>(1, std::min<int64_t>(T, kXSliceElems / K));
    const int64_t want_x = x_rows * K;
    if (tc_x_elems_ < want_x) {
        if (tc_x_) {
            strata::gpu::stream_sync(stream_);
            core::graph_epoch_bump();
            strata::gpu::free(tc_x_);
        }
        tc_x_ = static_cast<uint16_t*>(strata::gpu::alloc_device((size_t) want_x * sizeof(uint16_t)));
        tc_x_elems_ = tc_x_ ? want_x : 0;
        if (!tc_x_) throw std::runtime_error("Gemm::iqr: failed to allocate rotated FP16 activation scratch");
    }
    for (int64_t t0 = 0; t0 < T; t0 += x_rows) {
        const int64_t nt = std::min(x_rows, T - t0);
        k::rad_ops::fwht_f16_from_f16(X_f16 + t0 * K, K, (int) nt, (int) K, tc_x_, stream_);
        for (int64_t n0 = 0; n0 < N; n0 += tile) {
            const int64_t nr = std::min(tile, N - n0);
            k::rad_ops::iqr_dequant_f16(w, n0, nr, scratch_, stream_, /*unrotated=*/false);
            f16(tc_x_, scratch_, Y + t0 * ld + n0, nt, nr, K, ld);
        }
    }
}

void Gemm::f16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
               bool half, bool accumulate) {
    if (T <= 0 || N <= 0) return;
    if (ldy <= 0) ldy = N;
    std::function<void(int64_t)> lib;
#if STRATA_ONEMATH
    lib = [&](int64_t t) {
        product<sycl::half>(core::Runtime::get().stream(stream_), stream_, X, W, Y, t, N, K, ldy, false);
    };
#endif
    const Pick pick =
        strata::kernels::xmx_gemm_ok(X, W, Y, N, K, ldy)
            ? own_first(stream_, Own::f16, T, N, K, tune_scratch_mib(), !accumulate,
                        [&](int64_t t) { strata::kernels::xmx_gemm(XmxType::f16, X, W, Y, t, N, K, ldy, stream_); },
                        lib,
                        [&](int64_t t) {
                            return strata::kernels::onednn_dense(false, X, W, Y, t, N, K, ldy, false, stream_);
                        })
            : Pick::lib;
    if (pick == Pick::dnn && strata::kernels::onednn_dense(false, X, W, Y, T, N, K, ldy, accumulate, stream_)) {
        training_gemm("f16", "oneDNN", T, N, K);
        return;
    }
#if STRATA_ONEMATH
    const bool own = pick == Pick::own;
    // the FP32 copies and the half-sum path leave Y unread (or write it whole): an accumulating product keeps the
    // half GEMM's FP32 sums, as the engine's own kernels do
    if (!own && !accumulate && dense_f32(X, W, Y, T, N, K, ldy, stream_)) {
        training_gemm("f16", "oneMath-f32", T, N, K);
        return;
    }
    if (!own && half && !accumulate && !prefill_fp32_ref_enabled() && half_sums(X, W, Y, T, N, K, ldy, stream_)) {
        training_gemm("f16", "oneMath-f16-sums", T, N, K);
        return;
    }
    if (!own && blas<sycl::half>(X, W, Y, T, N, K, ldy, accumulate, stream_)) {
        training_gemm("f16", "oneMath", T, N, K);
        return;
    }
#else
    (void) half;
#endif
    training_gemm("f16", "own", T, N, K);
    if (strata::kernels::xmx_gemm_ok(X, W, Y, N, K, ldy))
        strata::kernels::xmx_gemm(XmxType::f16, X, W, Y, T, N, K, ldy, stream_, accumulate);
    else
        strata::kernels::gemm_rows(XmxType::f16, X, W, Y, T, N, K, ldy, stream_, accumulate);
}

void Gemm::f16_batch(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t batch,
                     int64_t sx, int64_t sw, int64_t sy, int64_t ldy) {
    if (T <= 0 || N <= 0 || batch <= 0) return;
    if (ldy <= 0) ldy = N;
    if (f16_batch_ex(false, true, X, W, Y, T, N, K, batch, sx, sw, sy, K, K, ldy, 0.0f)) return;
    training_gemm("f16-batch", "per-product", T, N, K, batch);
    for (int64_t b = 0; b < batch; ++b) f16(X + b * sx, W + b * sw, Y + b * sy, T, N, K, ldy);
}

bool Gemm::f16_batch_ex_ok() const {
    bool ok = dnn_candidate(stream_);
#if STRATA_ONEMATH
    ok = ok || backend(core::Runtime::get().stream(stream_).get_device()).blas;
#endif
    return ok;
}

bool Gemm::f16_batch_ex(bool x_t, bool w_nk, const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N,
                        int64_t K, int64_t batch, int64_t sx, int64_t sw, int64_t sy, int64_t ldx, int64_t ldw,
                        int64_t ldy, float beta) {
    if (T <= 0 || N <= 0 || batch <= 0) return true;
    const char* kind = x_t ? (w_nk ? "f16-batch-ex-tt" : "f16-batch-ex-tn")
                           : (w_nk ? "f16-batch-ex-nt" : "f16-batch-ex-nn");
    // X [T][K] and W [K][N] as they are, one product (a training step's dgrad, dY . W): competes XeStrata's own
    // kernels, oneMath and oneDNN (own_first)
    if (!x_t && !w_nk && batch == 1 && beta == 0.0f && ldx == K) {
        std::function<void(int64_t)> lib;
#if STRATA_ONEMATH
        lib = [&](int64_t t) {
            namespace om = oneapi::math;
            om::blas::column_major::gemm(core::Runtime::get().stream(stream_), om::transpose::nontrans,
                                         om::transpose::nontrans, N, t, K, 1.0f,
                                         reinterpret_cast<const sycl::half*>(W), ldw,
                                         reinterpret_cast<const sycl::half*>(X), K, 0.0f, Y, ldy);
        };
#endif
        const Pick pick = own_first(
            stream_, Own::kn, T, N, K, tune_scratch_mib(), true,
            [&](int64_t t) {
                if (!strata::kernels::gemm_kn(X, W, ldw, Y, t, N, K, ldy, stream_))
                    throw std::runtime_error("gemm_kn does not take this shape");
            },
            lib,
            [&](int64_t t) {
                return strata::kernels::onednn_dense_ex(false, false, false, X, W, Y, t, N, K, 1, 0, 0, 0, K, ldw, ldy,
                                                        0.0f, stream_);
            });
        if (pick == Pick::own && strata::kernels::gemm_kn(X, W, ldw, Y, T, N, K, ldy, stream_)) {
            training_gemm(kind, "own", T, N, K, batch);
            return true;
        }
        if (pick == Pick::dnn &&
            strata::kernels::onednn_dense_ex(false, false, false, X, W, Y, T, N, K, 1, 0, 0, 0, K, ldw, ldy, 0.0f,
                                             stream_)) {
            training_gemm(kind, "oneDNN", T, N, K, batch);
            return true;
        }
    }
    const bool interleaved = batch > 1 && (sx < ldx || sw < ldw);
    std::function<void()> lib_fn;
#if STRATA_ONEMATH
    lib_fn = [&] {
        namespace om = oneapi::math;
        om::blas::column_major::gemm_batch(core::Runtime::get().stream(stream_),
                                           w_nk ? om::transpose::trans : om::transpose::nontrans,
                                           x_t ? om::transpose::trans : om::transpose::nontrans, N, T, K, 1.0f,
                                           reinterpret_cast<const sycl::half*>(W), ldw, sw,
                                           reinterpret_cast<const sycl::half*>(X), ldx, sx, beta, Y, ldy, sy, batch);
    };
#endif
    const Pick bpick = batch_ex_pick(
        stream_, x_t, w_nk, T, N, K, batch, interleaved, tune_scratch_mib(), beta == 0.0f, lib_fn, [&] {
            return strata::kernels::onednn_dense_ex(false, x_t, w_nk, X, W, Y, T, N, K, batch, sx, sw, sy, ldx, ldw,
                                                    ldy, beta, stream_);
        });
    if (bpick == Pick::dnn &&
        strata::kernels::onednn_dense_ex(false, x_t, w_nk, X, W, Y, T, N, K, batch, sx, sw, sy, ldx, ldw, ldy, beta,
                                         stream_)) {
        training_gemm(kind, "oneDNN", T, N, K, batch);
        return true;
    }
#if STRATA_ONEMATH
    sycl::queue& q = core::Runtime::get().stream(stream_);
    if (backend(q.get_device()).blas) {
        try {
            namespace om = oneapi::math;
            // column-major: Y^T [N][T] = op(W)^T-side [N][K] . op(X)^T-side [K][T].  W [N][K] row-major is K x N
            // column-major (transposed to N x K); W [K][N] row-major is N x K as it is.  X [T][K] row-major is K x T
            // as it is; X [K][T] row-major is T x K (transposed to K x T)
            om::blas::column_major::gemm_batch(q, w_nk ? om::transpose::trans : om::transpose::nontrans,
                                               x_t ? om::transpose::trans : om::transpose::nontrans, N, T, K, 1.0f,
                                               reinterpret_cast<const sycl::half*>(W), ldw, sw,
                                               reinterpret_cast<const sycl::half*>(X), ldx, sx, beta, Y, ldy, sy,
                                               batch);
            training_gemm(kind, "oneMath", T, N, K, batch);
            return true;
        } catch (const oneapi::math::exception& e) {
            std::fprintf(stderr, "xestrata: oneMath (a batch of transposed FP16 products): %s\n", e.what());
        }
    }
#endif
    training_gemm(kind, "caller-fallback", T, N, K, batch);
    return false;
}

// Whether oneMath's backend for `stream`'s GPU has int8 products (asked of it once, by a trial).
static bool onemath_i8(void* stream) {
#if STRATA_ONEMATH
    sycl::queue& q = core::Runtime::get().stream(stream);
    const Backend b = backend(q.get_device());
    if (!b.blas) return false;
    if (b.i8 >= 0) return b.i8 != 0;
    // a small product on a queue of its own, so that an error the backend reports afterwards is caught here: a backend
    // without int8 products (XeStrata's oneMath before xestrata-5: rocBLAS's and cuBLAS's) throws at the call
    constexpr int64_t n = 64;
    auto failed = std::make_shared<bool>(false);
    sycl::queue t(q.get_context(), q.get_device(),
                  [failed](const sycl::exception_list& l) { *failed = *failed || l.size() > 0; },
                  sycl::property::queue::in_order{});
    auto* x = sycl::malloc_device<int8_t>(2 * n * n, t);
    auto* y = sycl::malloc_device<int32_t>(n * n, t);
    bool ok = x != nullptr && y != nullptr;
    if (ok) {
        try {
            t.fill<int8_t>(x, 1, 2 * n * n);
            namespace om = oneapi::math;
            om::blas::column_major::gemm_batch(t, om::transpose::trans, om::transpose::nontrans, n, n, n, 1.0f, x, n,
                                               n * n, x + n * n, n, n * n, 0.0f, y, n, n * n, 1);
            t.wait_and_throw();
            int32_t v = 0;
            t.memcpy(&v, y, sizeof v).wait();
            ok = !*failed && v == n;
        } catch (const std::exception&) {
            ok = false;
        }
    }
    t.wait();
    if (x != nullptr) sycl::free(x, t);
    if (y != nullptr) sycl::free(y, t);
    std::lock_guard<std::mutex> lock(g_mutex);
    g_backends[q.get_device()].i8 = ok ? 1 : 0;
    return ok;
#else
    (void) stream;
    return false;
#endif
}

bool Gemm::i8_usable(void* stream) { return onemath_i8(stream) || strata::kernels::i8_gemm_s32_ok(stream); }

void Gemm::i8(const int8_t* X, const int8_t* W, int32_t* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
              void* stream) {
    if (T <= 0 || N <= 0) return;
    // oneDNN's where it takes the GPU (Intel's), in both modes: as fast as oneMKL's through oneMath or faster, the same
    // sums (the B70, the image DiTs' shapes from 256 x 3072 x 3072 to 8230 x 16384 x 3072: 0.80 to 1.00 of its time,
    // 2026-11-06), and the int8 products' one library there (its BF16 ones, kernels::i8_gemm_bf16, are oneDNN's)
    if (strata::kernels::i8_gemm_s32_ok(stream) || !onemath_i8(stream)) {
        if (!strata::kernels::i8_gemm_s32(X, W, Y, T, N, K, ldy, stream))
            throw std::runtime_error("an int8 product on a GPU no library takes it on");
        training_gemm("i8", "i8-gemm-s32", T, N, K);
        return;
    }
#if STRATA_ONEMATH
    namespace om = oneapi::math;
    if (ldy <= 0) ldy = N;
    // one product of a batch (gemm_batch: oneMath's int8 product), the strides those of a whole matrix (oneMKL checks
    // them even for one)
    om::blas::column_major::gemm_batch(core::Runtime::get().stream(stream), om::transpose::trans,
                                       om::transpose::nontrans, N, T, K, 1.0f, W, K, N * K, X, K, T * K, 0.0f, Y, ldy,
                                       ldy * T, 1);
    training_gemm("i8", "oneMath", T, N, K);
#endif
}

namespace {
// Whether the W8A8 products whose readers take BF16 go through the GPU maker's fused kernel (kernels::i8_gemm_bf16: the
// scales and bias in its epilogue, BF16 out; oneDNN's on Intel, CUTLASS's on NVIDIA, comfy-kitchen's on RDNA3 and
// RDNA4) or the library's int32 sums (Gemm::i8, scaled by their reader): timed once a GPU over an image DiT's three
// shapes at 4096 rows (3072 x 3072, 12288 x 3072, 3072 x 12288) through core::timed_choice (each form run once before
// its timings, the two in turn), the fused kernel kept unless the library is 5% faster.  The image DiTs chose so in
// their own code before (dit_rows::w8_fused, the least of three after a warm-up): the B70 took the library in the first
// start after a build and the fused kernel after.  Timed a shape at a time as the products came instead (2026-11-12),
// the choice moved from start to start with the small shapes' noise (the B70's Mage-Flow at 512 x 512, its 54-row
// products, at a margin of 15%), and the product's own time favours the library: the fused kernel's BF16 values save
// the reader half the bytes (the RTX 4070's Qwen-Image-2.1, the library 7 to 10.5% faster alone at four of its shapes:
// taken, the sampling ran 1.997 -> 2.025 s).  A queue recording a graph (which cannot wait), or a timing around this
// product (core::timing_depth), takes the library until the GPU is timed.  XESTRATA_W8_FUSED=0 or 1 fixes it.
bool w8_fused(void* stream) {
    static const int fixed = [] {
        const char* e = strata::env_get("W8_FUSED");
        return e == nullptr ? -1 : std::strtol(e, nullptr, 10) != 0 ? 1 : 0;
    }();
    if (fixed >= 0) return fixed == 1;
    if (!strata::kernels::i8_gemm_ok(stream)) return false;
    if (!Gemm::i8_usable(stream)) return true;
    sycl::queue& q = core::Runtime::get().stream(stream);
    struct Kept {
        std::mutex m;
        int of = -1;
    };
    static core::PerDevice<std::shared_ptr<Kept>> per_device;
    Kept& kept = *per_device.get(q.get_device(), [] { return std::make_shared<Kept>(); });
    std::lock_guard<std::mutex> lock(kept.m);
    if (kept.of >= 0) return kept.of == 1;
    namespace sx = sycl::ext::oneapi::experimental;
    if (core::timing_depth > 0 || q.ext_oneapi_get_state() == sx::queue_state::recording) return false;
    constexpr int64_t T = 4096;
    const int64_t shapes[3][2] = {{3072, 3072}, {12288, 3072}, {3072, 12288}};
    std::vector<void*> held;
    auto get = [&](size_t bytes) -> void* {
        void* p = nullptr;
        if (!strata::gpu::alloc_device(&p, bytes)) return nullptr;
        held.push_back(p);
        strata::gpu::memset_async(p, 1, bytes, stream);
        return p;
    };
    double fused = -1, lib = -1;
    try {
        auto* x8 = static_cast<int8_t*>(get((size_t) (T * 12288)));
        auto* w8 = static_cast<int8_t*>(get((size_t) (12288 * 3072)));
        void* y = get((size_t) (T * 12288) * 4);
        auto* sx = static_cast<float*>(get((size_t) T * 4));
        auto* sw = static_cast<float*>(get((size_t) 12288 * 4));
        if (x8 == nullptr || w8 == nullptr || y == nullptr || sx == nullptr || sw == nullptr) throw std::bad_alloc();
        const auto measured = core::timed_choice(
            {{[&] {
                 for (const auto& sh : shapes)
                     if (!strata::kernels::i8_gemm_bf16(x8, sx, w8, sw, nullptr, static_cast<uint16_t*>(y), T, sh[0],
                                                        sh[1], 0, stream))
                         return false;
                 return true;
             }},
             {[&] {
                 for (const auto& sh : shapes) Gemm::i8(x8, w8, static_cast<int32_t*>(y), T, sh[0], sh[1], sh[0], stream);
                 return true;
             }}},
            [&] { q.wait_and_throw(); }, 3);   // three timings each, as before: five took the B70's Anima 11 ms more
        fused = measured.seconds[0];
        lib = measured.seconds[1];
        kept.of = measured.pick == 0 ? 1 : 0;
    } catch (const std::exception& e) {
        // as before: the fused kernel (a product it does not take goes to the library at the call)
        std::fprintf(stderr, "xestrata: timing the int8 products: %s\n", e.what());
        kept.of = 1;
    }
    strata::gpu::stream_sync(stream);
    for (void* p : held) strata::gpu::free(p);
    std::fprintf(stderr, "xestrata: int8 products through %s (an image DiT's three at 4096 rows: the fused kernel %.2f ms, "
                         "the library %.2f)\n", kept.of == 1 ? "the fused kernel" : "the library",
                 fused > 0 ? 1e3 * fused : -1.0, lib > 0 ? 1e3 * lib : -1.0);
    return kept.of == 1;
}
}  // namespace

// Whether the LLMs' dense prompt products take the W8A8 form (Gemm::native_llm): for a dense model (no experts),
// timed once a GPU over three of their representative shapes at 4096 rows (Qwen3.8-Flash-Next's attn_qkv 2560 ->
// 10240 IQ4_XS and attn_output 6144 -> 2560 Q6_K, Qwen3.6-35B-A3B's attn_qkv 2048 -> 8192 Q8_0), the whole form
// against native (the weight's int8 rows made at each call, the activations' rows, the int32 product, the scales
// back into FP32), through core::timed_choice, native the preferred side with a wide margin: W8A8 taken only when
// 10% faster.  The margin sits between the GPUs' edges, where no start takes the other side: at timed_choice's own 5%
// the choice moved from run to run on the B70 (2026-11-12: the three shapes native 3.77 to 3.81 ms, W8A8 3.57 to
// 3.62, a 4 to 6% edge astride the margin), at 15% on the RX 9060 XT (2026-11-12: native 8.91 to 9.06 ms, W8A8 7.74
// to 7.78, a 14.5 to 16.5% edge, native in 2 starts of 5; its prompts take W8A8 for the speed, Qwen3.5-9B's 32K 2009
// -> 2497 tok/s); the RTX 4070's 8.1 to 8.8 against 4.7 to 4.8, some 45%, is far past either.  Five timings each
// after 50 ms of both in turn (the GPU clocked up): three right after each form's first run took W8A8 in 6 of 7
// starts and native in one on the RX 9060 XT (2026-11-12).
// Not a shape at a time either: the narrow margins of the small shapes moved the choice from start to start (as
// recorded; the image DiTs' w8_fused above).  A queue recording a graph,
// or a timing around this product (core::timing_depth), takes native until the GPU is timed.
// A MoE model keeps native by default: its dense products (the GDN's and QSA's projections, not its experts) timed
// W8A8 faster on every GPU tried, and the form's KL against the same binary's native runs passed the bar (a mean of
// 0.022, the top token kept) nowhere it was taken.  The RX 9060 XT (2026-11-14, 64 tokens after a 32K prompt, the
// native runs' own floor 0 to 0.006): Qwen3.8-Flash-Next 0.029 / 98.4%, Qwen3.6-35B-A3B 0.013 / 96.9%, Ornith-1.5
// 0.051 / 95.3%, for a prompt 4% faster (Qwen3.8-Flash-Next 1218 -> 1267 tok/s) or the same (Ornith-1.5 1924 ->
// 1922); the RTX 4070 (2026-11-12, 32K): Qwen3.8-Flash-Next 0.00955 / 100%, Qwen3.6-35B-A3B 0.04622 / 89.06%.  The
// timing's own buffers and the int8 library's load also shift the expert cache's placement, and the answers with it
// (the B70, 2026-11-12; the RX 9060 XT's Qwen3.8-Flash-Next 1K, where the form is not taken, 0.040 against a floor of
// 0).  Strix Halo's gfx1151 (2026-11-14) is where the form pays: 2.1x on the three shapes, the 8K prompt 552 -> 732
// tok/s and the 32K 628 -> 811 with the same greedy answers; its KL is not measured, so XESTRATA_LLM_W8A8=1 takes it
// there.  A dense model's default is the timed choice (the user's decision 2026-11-12: the RTX 4070's Qwen3.5-9B 32K
// prompt 3245 -> 5462 tok/s; its KL 0.00411 / 96.88% against the BLAS floor 0.00107 / 100% accepted).
// XESTRATA_LLM_W8A8=0 fixes the form off (a dense model too), =1 on (a MoE model too, without the timing).
bool Gemm::llm_w8a8(void* stream, bool dense) {
    if (prefill_fp32_ref_enabled()) return false;
    static const int fixed = [] {
        const char* e = strata::env_get("LLM_W8A8");
        return e == nullptr ? -1 : std::strtol(e, nullptr, 10) != 0 ? 1 : 0;
    }();
    if (fixed >= 0) return fixed == 1 && Gemm::i8_usable(stream);
    if (!dense) return false;   // a MoE model: no timing, no int8 library (the comment above)
    if (!Gemm::i8_usable(stream)) return false;
    sycl::queue& q = core::Runtime::get().stream(stream);
    struct Kept {
        std::mutex m;
        int of = -1;
    };
    static core::PerDevice<std::shared_ptr<Kept>> per_device;
    Kept& kept = *per_device.get(q.get_device(), [] { return std::make_shared<Kept>(); });
    std::lock_guard<std::mutex> lock(kept.m);
    if (kept.of >= 0) return kept.of == 1;
    namespace sx = sycl::ext::oneapi::experimental;
    if (core::timing_depth > 0 || q.ext_oneapi_get_state() == sx::queue_state::recording) return false;
    constexpr int64_t T = 4096;
    (void) lib_takes(q.get_device(), Own::f16);   // settle the library the reference path will use
    constexpr int64_t scratch_mib = ((10240ll * 2560 * 2) + (1 << 20) - 1) >> 20;
    const core::TuneCache cache(q, scratch_mib);
    int64_t saved[2];
    if (const auto value = cache.get("gemm.llm_w8a8", "dense");
        value && core::parse_tune_fields(*value, saved) && (saved[0] == 0 || saved[0] == 1) &&
        ((saved[0] == 0 && saved[1] == 0) || saved[1] == 1024 || saved[1] == 2048 || saved[1] == T)) {
        kept.of = (int) saved[0];
        return kept.of == 1;
    }
    struct Shape { int type; int64_t N, K; size_t blk; };   // blk: a block's bytes (256 values, Q8_0's 32)
    const Shape shapes[] = {{23, 10240, 2560, 136}, {14, 2560, 6144, 210}, {8, 8192, 2048, 272}};
    std::vector<void*> held;
    auto get = [&](size_t bytes) -> void* {
        void* p = nullptr;
        if (!strata::gpu::alloc_device(&p, bytes)) return nullptr;
        held.push_back(p);
        strata::gpu::memset_async(p, 0x11, bytes, stream);
        return p;
    };
    double nat = -1, w8 = -1;
    int64_t timed_rows = 0;
    bool persist = false;
    try {
        auto* x16 = static_cast<uint16_t*>(get((size_t) (T * 6144) * 2));
        auto* y = static_cast<float*>(get((size_t) (T * 10240) * 4));
        const void* wb[3];
        int64_t max_elems = 0;
        for (int i = 0; i < 3; ++i) {
            const size_t bytes = (size_t) (shapes[i].N * shapes[i].K) / 256 * shapes[i].blk;
            wb[i] = get(bytes);
            max_elems = std::max(max_elems, shapes[i].N * shapes[i].K);
        }
        if (x16 == nullptr || y == nullptr || wb[0] == nullptr || wb[1] == nullptr || wb[2] == nullptr)
            throw std::bad_alloc();
        Gemm tg;
        std::string err;
        if (!tg.init(stream, max_elems, err)) throw std::runtime_error(err);
        auto pass = [&](int64_t rows, bool w8a8) {
            for (int i = 0; i < 3; ++i) {
                if (w8a8) tg.native_w8a8(x16, shapes[i].type, wb[i], y, rows, shapes[i].N, shapes[i].K, 0);
                else tg.native(x16, shapes[i].type, wb[i], y, rows, shapes[i].N, shapes[i].K);
            }
            return true;
        };
        // The timing runs each form some 7 times: on a GPU where a pass at 4096 rows takes seconds (the UHD 770,
        // whose int8 product has no matrix unit to run on: its W8A8 pass did not end in 10 minutes, 2026-11-16) that
        // is the start's minutes.  So both forms run once at kProbe rows first (after a run that compiles them), the
        // slower one sets a pass's cost, taken as linear in the rows, and the timing takes the most rows up to T whose
        // pass fits kPass; when not even kMinRows fit, no timing: native, the form the products took before.  The
        // B70's and the RTX 4070's passes at 4096 rows (3.6 and 8.8 ms, above) are far inside it: they time at T as
        // before.  The probe's rows overstate a W8A8 pass (its weights' conversion does not grow with the rows),
        // which only errs towards fewer rows.
        constexpr int64_t kProbe = 256, kMinRows = 1024;
        constexpr double kPass = 0.25;   // seconds a pass may take: some 14 passes, a few seconds at the start
        double probe = 0;
        for (const bool w8a8 : {false, true}) {
            pass(kProbe, w8a8);
            q.wait_and_throw();
            const auto t0 = std::chrono::steady_clock::now();
            pass(kProbe, w8a8);
            q.wait_and_throw();
            probe = std::max(probe, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        }
        int64_t rows = T;
        while (rows >= kMinRows && probe * (double) rows / (double) kProbe > kPass) rows /= 2;
        if (rows < kMinRows) {
            std::fprintf(stderr, "xestrata: the LLMs' dense prompt products not timed: a pass of %lld rows would take "
                                 "%.0f ms here (%.1f ms at %lld)\n", (long long) kMinRows,
                         1e3 * probe * (double) kMinRows / (double) kProbe, 1e3 * probe, (long long) kProbe);
            kept.of = 0;
            persist = true;   // the probe established that even the smallest full trial is too slow
        } else {
            const auto measured = core::timed_choice(
                {{[&] { return pass(rows, false); }}, {[&] { return pass(rows, true); }}},
                [&] { q.wait_and_throw(); }, 5, 1.10, 0.05);
            nat = measured.seconds[0];
            w8 = measured.seconds[1];
            timed_rows = rows;
            kept.of = measured.pick == 1 ? 1 : 0;
            persist = nat > 0 && w8 > 0;
        }
    } catch (const std::exception& e) {
        // native: the form the products took before (a GPU whose memory the timing's buffers do not fit)
        std::fprintf(stderr, "xestrata: timing the LLMs' dense products: %s\n", e.what());
        kept.of = 0;
    }
    strata::gpu::stream_sync(stream);
    for (void* p : held) strata::gpu::free(p);
    if (persist) {
        const core::TuneCache settled(q, scratch_mib);
        settled.put("gemm.llm_w8a8", "dense", core::tune_fields({kept.of, timed_rows}));
        settled.flush();
    }
    std::fprintf(stderr, "xestrata: the LLMs' dense prompt products through %s (three shapes at %lld rows: native "
                         "%.2f ms, W8A8 %.2f)\n", kept.of == 1 ? "W8A8" : "native", (long long) timed_rows,
                 nat > 0 ? 1e3 * nat : -1.0, w8 > 0 ? 1e3 * w8 : -1.0);
    return kept.of == 1;
}

bool Gemm::llm_w8a8_bf16(void* stream, bool dense) {
    if (prefill_fp32_ref_enabled()) return false;
    static const int fixed = [] {
        const char* e = strata::env_get("LLM_W8A8");
        return e == nullptr ? -1 : std::strtol(e, nullptr, 10) != 0 ? 1 : 0;
    }();
    const bool i8_any = strata::kernels::i8_gemm_ok(stream) || Gemm::i8_usable(stream);
    if (fixed >= 0) return fixed == 1 && i8_any;
    if (!dense || !i8_any) return false;
    sycl::queue& q = core::Runtime::get().stream(stream);
    struct Kept {
        std::mutex m;
        int of = -1;
    };
    static core::PerDevice<std::shared_ptr<Kept>> per_device;
    Kept& kept = *per_device.get(q.get_device(), [] { return std::make_shared<Kept>(); });
    std::lock_guard<std::mutex> lock(kept.m);
    if (kept.of >= 0) return kept.of == 1;
    namespace sx = sycl::ext::oneapi::experimental;
    if (core::timing_depth > 0 || q.ext_oneapi_get_state() == sx::queue_state::recording) return false;
    // Settle w8_fused outside timing_depth so fused i8_gemm_bf16 is timed accurately inside timed_choice.
    (void) w8_fused(stream);
    constexpr int64_t T = 4096;
    struct Shape { int type; int64_t N, K; size_t blk; };
    const Shape shapes[] = {{23, 10240, 2560, 136}, {14, 2560, 6144, 210}, {8, 8192, 2048, 272}};
    std::vector<void*> held;
    auto get = [&](size_t bytes) -> void* {
        void* p = nullptr;
        if (!strata::gpu::alloc_device(&p, bytes)) return nullptr;
        held.push_back(p);
        strata::gpu::memset_async(p, 0x11, bytes, stream);
        return p;
    };
    double nat = -1, w8 = -1;
    int64_t timed_rows = T;
    const bool use_half_base = Gemm::half_ok(stream);
    try {
        auto* x16 = static_cast<uint16_t*>(get((size_t) (T * 6144) * 2));
        auto* y = static_cast<float*>(get((size_t) (T * 10240) * 4));
        const void* wb[3];
        int64_t max_elems = 0;
        for (int i = 0; i < 3; ++i) {
            const size_t bytes = (size_t) (shapes[i].N * shapes[i].K) / 256 * shapes[i].blk;
            wb[i] = get(bytes);
            max_elems = std::max(max_elems, shapes[i].N * shapes[i].K);
        }
        if (x16 == nullptr || y == nullptr || wb[0] == nullptr || wb[1] == nullptr || wb[2] == nullptr)
            throw std::bad_alloc();
        Gemm tg;
        std::string err;
        if (!tg.init(stream, max_elems, err)) throw std::runtime_error(err);
        auto pass = [&](int64_t rows, bool w8a8) {
            for (int i = 0; i < 3; ++i) {
                if (w8a8) {
                    if (!tg.native_w8a8_bf16(x16, shapes[i].type, wb[i], reinterpret_cast<uint16_t*>(y), rows,
                                             shapes[i].N, shapes[i].K, 0))
                        return false;
                } else if (use_half_base) {
                    tg.native_half(x16, shapes[i].type, wb[i], reinterpret_cast<uint16_t*>(y), rows, shapes[i].N,
                                   shapes[i].K);
                } else {
                    tg.native(x16, shapes[i].type, wb[i], y, rows, shapes[i].N, shapes[i].K);
                }
            }
            return true;
        };
        constexpr int64_t kProbe = 256, kMinRows = 1024;
        constexpr double kPass = 0.25;
        double probe = 0;
        bool w8_ok = true;
        for (const bool w8a8 : {false, true}) {
            if (!pass(kProbe, w8a8)) { w8_ok = false; break; }
            q.wait_and_throw();
            const auto t0 = std::chrono::steady_clock::now();
            if (!pass(kProbe, w8a8)) { w8_ok = false; break; }
            q.wait_and_throw();
            probe = std::max(probe, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        }
        int64_t rows = T;
        while (rows >= kMinRows && probe * (double) rows / (double) kProbe > kPass) rows /= 2;
        if (!w8_ok || rows < kMinRows) {
            kept.of = 0;
        } else {
            const auto measured = core::timed_choice(
                {{[&] { return pass(rows, false); }}, {[&] { return pass(rows, true); }}},
                [&] { q.wait_and_throw(); }, 5, 1.10, 0.05);
            nat = measured.seconds[0];
            w8 = measured.seconds[1];
            timed_rows = rows;
            kept.of = measured.pick == 1 ? 1 : 0;
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "xestrata: timing the LLMs' BF16 W8A8 dense products: %s\n", e.what());
        kept.of = 0;
    }
    strata::gpu::stream_sync(stream);
    for (void* p : held) strata::gpu::free(p);
    std::fprintf(stderr,
                 "xestrata: the LLMs' 16-bit dense prompt products through %s (three shapes at %lld rows: %s %.2f ms, "
                 "W8A8-BF16 %.2f)\n",
                 kept.of == 1 ? "W8A8-BF16" : (use_half_base ? "FP16-half" : "native"), (long long) timed_rows,
                 use_half_base ? "FP16-half" : "native", nat > 0 ? 1e3 * nat : -1.0, w8 > 0 ? 1e3 * w8 : -1.0);
    return kept.of == 1;
}

bool Gemm::fp8_usable(void* stream) {
    if (prefill_fp32_ref_enabled()) return false;
    return strata::kernels::fp8_gemm_ok(stream);
}

bool Gemm::fp8(const uint8_t* X, const float* sx, const uint8_t* W, const float* sw, const float* bias, void* Y,
               int64_t T, int64_t N, int64_t K, int64_t ldy, bool bf16_out, void* stream) {
    if (T <= 0 || N <= 0 || K <= 0) return true;
    if (prefill_fp32_ref_enabled()) return false;
    const bool ok = strata::kernels::fp8_gemm(X, sx, W, sw, bias, Y, T, N, K, ldy, bf16_out, stream);
    if (ok) training_gemm("fp8", bf16_out ? "fp8-bf16" : "fp8-f32", T, N, K);
    return ok;
}

bool Gemm::fp8_groups(const uint8_t* X, const float* sx, const uint8_t* W, const float* sw, int64_t w_stride,
                      int64_t sw_stride, float* Y, const int32_t* bounds, int G, int64_t N, int64_t K, void* stream) {
    if (G <= 0 || N <= 0 || K <= 0) return true;
    if (prefill_fp32_ref_enabled()) return false;
    const bool ok = strata::kernels::fp8_gemm_grouped(X, sx, W, sw, w_stride, sw_stride, Y, bounds, G, N, K, stream);
    if (ok) training_gemm("fp8-groups", "fp8", bounds[G], N, K, G);
    return ok;
}

bool Gemm::llm_fp8(void* stream, bool dense) {
    if (prefill_fp32_ref_enabled()) return false;
    static const int fixed = [] {
        const char* e = strata::env_get("LLM_FP8");
        return e == nullptr ? -1 : std::strtol(e, nullptr, 10) != 0 ? 1 : 0;
    }();
    if (fixed >= 0) return fixed == 1 && Gemm::fp8_usable(stream);
    // An explicit XESTRATA_LLM_W8A8=1 asks for the W8A8 route; auto FP8 must not hijack it.
    static const bool explicit_w8a8 = [] {
        const char* e = strata::env_get("LLM_W8A8");
        return e != nullptr && std::strtol(e, nullptr, 10) != 0;
    }();
    if (explicit_w8a8) return false;
    if (!dense) return false;
    if (!Gemm::fp8_usable(stream)) return false;
    sycl::queue& q = core::Runtime::get().stream(stream);
    struct Kept {
        std::mutex m;
        int of = -1;
    };
    static core::PerDevice<std::shared_ptr<Kept>> per_device;
    Kept& kept = *per_device.get(q.get_device(), [] { return std::make_shared<Kept>(); });
    std::lock_guard<std::mutex> lock(kept.m);
    if (kept.of >= 0) return kept.of == 1;
    namespace sx = sycl::ext::oneapi::experimental;
    if (core::timing_depth > 0 || q.ext_oneapi_get_state() == sx::queue_state::recording) return false;
    constexpr int64_t T = 4096;
    struct Shape { int64_t N, K; };
    const Shape shapes[] = {{10240, 2560}, {2560, 6144}, {8192, 2048}};
    std::vector<void*> held;
    auto get = [&](size_t bytes) -> void* {
        void* p = nullptr;
        if (!strata::gpu::alloc_device(&p, bytes)) return nullptr;
        held.push_back(p);
        strata::gpu::memset_async(p, 0x3c, bytes, stream);
        return p;
    };
    double base_s = -1, w8_s = -1, fp8_s = -1;
    int64_t timed_rows = T;
    const bool cmp_w8a8 = Gemm::i8_usable(stream) && strata::env_auto("LLM_W8A8") != 0;
    try {
        auto* x16 = static_cast<uint16_t*>(get((size_t) (T * 6144) * 2));
        auto* w16 = static_cast<uint16_t*>(get((size_t) (10240 * 6144) * 2));
        auto* y = static_cast<float*>(get((size_t) (T * 10240) * 4));
        if (x16 == nullptr || w16 == nullptr || y == nullptr) throw std::bad_alloc();
        Gemm tg;
        std::string err;
        if (!tg.init(stream, int64_t{10240} * 2560, err)) throw std::runtime_error(err);
        auto pass = [&](int64_t rows, int mode) {
            for (const Shape& sh : shapes) {
                if (mode == 2) {
                    if (!tg.f16_fp8(x16, w16, reinterpret_cast<uint16_t*>(y), true, rows, sh.N, sh.K, 0)) return false;
                } else if (mode == 1) {
                    if (!tg.f16_w8a8_bf16(x16, w16, reinterpret_cast<uint16_t*>(y), rows, sh.N, sh.K, 0)) return false;
                } else {
                    tg.f16(x16, w16, y, rows, sh.N, sh.K, 0, false);
                }
            }
            return true;
        };
        constexpr int64_t kProbe = 256, kMinRows = 512;
        constexpr double kPass = 0.25;
        double probe = 0;
        bool fp8_ok = true;
        for (const int mode : {0, 2}) {
            if (!pass(kProbe, mode)) { fp8_ok = false; break; }
            q.wait_and_throw();
            const auto t0 = std::chrono::steady_clock::now();
            if (!pass(kProbe, mode)) { fp8_ok = false; break; }
            q.wait_and_throw();
            probe = std::max(probe, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        }
        int64_t rows = T;
        while (rows >= kMinRows && probe * (double) rows / (double) kProbe > kPass) rows /= 2;
        if (!fp8_ok || rows < kMinRows) {
            kept.of = 0;
        } else {
            // Compare FP8 against both FP16 and W8A8-BF16 so auto FP8 never shadows a faster W8A8 route
            // (measured on NVIDIA L4: W8A8-BF16 5.06 ms vs FP8 5.85 ms vs FP16 6.62 ms).
            std::vector<core::TimedCandidate> cands = {
                {[&] { return pass(rows, 0); }},
                {[&] { return pass(rows, 2); }},
            };
            if (cmp_w8a8) cands.push_back({[&] { return pass(rows, 1); }});
            const auto measured = core::timed_choice(cands, [&] { q.wait_and_throw(); }, 5, 1.10, 0.05);
            base_s = measured.seconds[0];
            fp8_s = measured.seconds[1];
            if (cmp_w8a8 && measured.seconds.size() > 2) w8_s = measured.seconds[2];
            timed_rows = rows;
            const bool beats_fp16 = fp8_s > 0 && base_s > 0 && fp8_s * 1.10 < base_s;
            const bool beats_w8a8 = !cmp_w8a8 || w8_s <= 0 || (fp8_s > 0 && fp8_s * 1.03 < w8_s);
            kept.of = (beats_fp16 && beats_w8a8) ? 1 : 0;
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "xestrata: timing the LLMs' FP8 dense products: %s\n", e.what());
        kept.of = 0;
    }
    strata::gpu::stream_sync(stream);
    for (void* p : held) strata::gpu::free(p);
    std::fprintf(stderr,
                 "xestrata: the LLMs' FP8 E4M3 dense products %s (three shapes at %lld rows: FP16 %.2f ms, W8A8 %.2f, "
                 "FP8 %.2f)\n",
                 kept.of == 1 ? "enabled" : "off", (long long) timed_rows, base_s > 0 ? 1e3 * base_s : -1.0,
                 w8_s > 0 ? 1e3 * w8_s : -1.0, fp8_s > 0 ? 1e3 * fp8_s : -1.0);
    return kept.of == 1;
}

// The LLMs' dense prompt products take the W8A8 form through native_llm (their callers only: a DiT's FP16 products
// stay FP16).  Timed on synthetic data (2026-11-11, a probe: the rows to int8 with the rotation, the weight made
// int8 at each call, FP32 out as the LLMs' readers take it), Qwen3.8-Flash-Next's attn_qkv (2560 -> 10240, IQ4_XS)
// at 8192 rows: the RTX 4070 6.93 ms native against about 3.9 W8A8 (2.36 with BF16 out, 3.50 with the weight's int8
// rows resident), at 1024 rows 1.07 against 0.81.  The B70: 2.76 native against about 2.8 (1.84 with BF16 out, 1.47
// resident), at 1024 rows 0.72 against 0.73.  The whole form timed on the three representative shapes (2026-11-12)
// put the B70's W8A8 4 to 6% ahead of native (3.77 to 3.81 ms against 3.57 to 3.62), an edge that moved the choice
// from run to run at a 5% margin: the 10% margin keeps native there.  Making it faster on the B70 needs a BF16
// reader (every kernel downstream of the products) or the weights' int8 rows resident (several GiB of VRAM for a
// whole model's dense weights, in the budget): not taken here.  Narrow
// products (the shared experts, N 512 and 640) were slower in W8A8 from 4096 rows on the B70 (0.21 -> 0.28 ms at
// 8192 rows), so native_llm takes only N >= 1024; below 1024 rows the weight's conversion outweighs the product
// (the B70's attn_qkv at 512 rows: 0.74 native, 0.73 W8A8 with BF16 out, more with FP32's).
bool Gemm::w8a8_ex(const int8_t* X, const float* sx, const int8_t* W, const float* sw, const float* bias, void* Y,
                   int64_t T, int64_t N, int64_t K, int64_t ldy, bool bf16_out, bool x_prepared, bool w_prepared,
                   const int8_t* X_row, const int8_t* W_row, void* stream) {
    if (T <= 0 || N <= 0) return false;
    auto* y16 = static_cast<uint16_t*>(Y);
    auto* y32 = static_cast<int32_t*>(Y);
    if (bf16_out && w8_fused(stream) &&
        strata::kernels::i8_gemm_bf16_ex(X, sx, W, sw, bias, y16, T, N, K, ldy, x_prepared, w_prepared, stream)) {
        training_gemm("w8a8", "fused", T, N, K);
        return true;
    }
    training_gemm("w8a8", "i8-sums", T, N, K);
    i8(X_row != nullptr ? X_row : X, W_row != nullptr ? W_row : W, y32, T, N, K, ldy, stream);
    return false;
}

bool Gemm::w8a8(const int8_t* X, const float* sx, const int8_t* W, const float* sw, const float* bias, void* Y,
                int64_t T, int64_t N, int64_t K, int64_t ldy, bool bf16_out, void* stream) {
    return w8a8_ex(X, sx, W, sw, bias, Y, T, N, K, ldy, bf16_out, false, false, X, W, stream);
}

bool Gemm::f16_groups(const uint16_t* X, const uint16_t* W, int64_t w_stride, float* Y, const int32_t* bounds, int G,
                      int64_t N, int64_t K, void* stream) {
    // C4 shared MoE FP8 path: active when FP8 is enabled (timed faster or XESTRATA_LLM_FP8=1) and not under FP32_REF=1.
    if (!prefill_fp32_ref_enabled() && G > 0 && N >= 16 && K >= 32 && (N % 16) == 0 && (K % 32) == 0 &&
        w_stride == N * K && llm_fp8(stream, /*dense=*/false)) {
        const int64_t total_rows = bounds[G];
        if (total_rows >= kLlmFp8Rows) {
            const auto align256_b = [](uint64_t v) noexcept { return (v + 255ull) & ~255ull; };
            const uint64_t xq_b = align256_b(static_cast<uint64_t>(total_rows) * static_cast<uint64_t>(K));
            const uint64_t sx_b = align256_b(static_cast<uint64_t>(total_rows) * sizeof(float));
            const uint64_t wq_b = align256_b(static_cast<uint64_t>(G) * static_cast<uint64_t>(N * K));
            const uint64_t sw_b = align256_b(static_cast<uint64_t>(G) * static_cast<uint64_t>(N) * sizeof(float));
            const uint64_t need = xq_b + sx_b + wq_b + sw_b;
            const core::BudgetGrant g = core::PrefillVramBudget::for_stream(stream).acquire(
                core::BudgetSlot::AuxW8Fp8Scratch, need, need, 256, stream);
            if (g.ok() && g.bytes >= need) {
                auto* base = static_cast<uint8_t*>(g.ptr);
                uint8_t* xq = base;
                auto* sx = reinterpret_cast<float*>(base + xq_b);
                uint8_t* wq = base + xq_b + sx_b;
                auto* sw = reinterpret_cast<float*>(base + xq_b + sx_b + wq_b);
                strata::kernels::rows_fp8_f16(X, false, total_rows, K, xq, sx, stream);
                strata::kernels::rows_fp8_f16(W, false, static_cast<int64_t>(G) * N, K, wq, sw, stream);
                if (fp8_groups(xq, sx, wq, sw, N * K, N, Y, bounds, G, N, K, stream)) return true;
            }
        }
    }
#if STRATA_ONEMATH
    // Only where the grouped kernel would run on DP4a: with matrix engines it beats a product an expert (on the B70 56
    // and 55 TFLOP/s against oneMKL's 45 and 44).  Without them, a product an expert (dozens to hundreds of rows): a
    // 4K prompt's experts took 1.7 s through hipBLASLt on the RX 9060 XT, against 8.5 s in the grouped DP4a kernel.  A
    // failed product leaves the whole call to the grouped kernel, which writes every row again.
    if (strata::kernels::has_form(strata::kernels::MatrixForm::f16_grouped)) return false;
    for (int e = 0; e < G; ++e) {
        const int64_t r0 = bounds[e], rows = (int64_t) bounds[e + 1] - r0;
        if (rows > 0 && !blas<sycl::half>(X + r0 * K, W + e * w_stride, Y + r0 * N, rows, N, K, N, false, stream))
            return false;
    }
    return true;
#else
    (void) X; (void) W; (void) w_stride; (void) Y; (void) bounds; (void) G; (void) N; (void) K; (void) stream;
    return false;
#endif
}

namespace {
// the shapes warm on each GPU in the process (Gemm::native_warm)
struct WarmShapes {
    std::mutex mu;
    std::set<std::tuple<int, int64_t, int64_t, int64_t, int64_t, int64_t>> of;
};
WarmShapes& warm_shapes(void* stream) {
    static core::PerDevice<std::shared_ptr<WarmShapes>> per_device;
    return *per_device.get(core::Runtime::get().stream(stream).get_device(),
                           [] { return std::make_shared<WarmShapes>(); });
}
}  // namespace

bool Gemm::native_cold(int ggml_type, int64_t N, int64_t K, int64_t ldy, int64_t T) const {
    WarmShapes& w = warm_shapes(stream_);
    std::lock_guard<std::mutex> lock(w.mu);
    if (ggml_type <= 0) return false;
    for (const int64_t t : {std::min<int64_t>(T, 16), std::min<int64_t>(T, 128), std::min<int64_t>(T, 512), T})
        if (!w.of.contains({ggml_type, N, K, ldy, rows_bucket(t), tune_scratch_mib()})) return true;
    return false;
}

bool Gemm::native_warm(uint16_t* X, int ggml_type, const void* W_blocks, float* Y, int64_t T, int64_t N,
                       int64_t K, int64_t ldy) {
    if (W_blocks == nullptr || ggml_type <= 0) return false;
    bool warmed = false;
    for (const int64_t t : {std::min<int64_t>(T, 16), std::min<int64_t>(T, 128), std::min<int64_t>(T, 512), T}) {
        WarmShapes& w = warm_shapes(stream_);
        const auto key = std::make_tuple(ggml_type, N, K, ldy, rows_bucket(t), tune_scratch_mib());
        {
            std::lock_guard<std::mutex> lock(w.mu);
            if (w.of.contains(key)) continue;
        }
        core::Runtime::get().stream(stream_).memset(X, 0, (size_t) (t * K) * 2);
        native(X, ggml_type, W_blocks, Y, t, N, K, ldy);
        std::lock_guard<std::mutex> lock(w.mu);
        w.of.insert(key);
        warmed = true;
    }
    return warmed;
}

namespace {

inline uint64_t align256(uint64_t v) noexcept { return (v + 255ull) & ~255ull; }

struct QuantWorkspace {
    uint8_t* x8 = nullptr;
    float* sx = nullptr;
    uint8_t* w8 = nullptr;
    float* sw = nullptr;
    int32_t* s32 = nullptr;
    bool ok = false;
};

QuantWorkspace acquire_quant_ws(void* stream, int64_t T, int64_t N, int64_t K, bool need_s32) {
    const uint64_t x_b = align256(static_cast<uint64_t>(T) * static_cast<uint64_t>(K));
    const uint64_t sx_b = align256(static_cast<uint64_t>(T) * sizeof(float));
    const uint64_t w_b = align256(static_cast<uint64_t>(N) * static_cast<uint64_t>(K));
    const uint64_t sw_b = align256(static_cast<uint64_t>(N) * sizeof(float));
    const uint64_t s32_b = need_s32 ? align256(static_cast<uint64_t>(T) * static_cast<uint64_t>(N) * sizeof(int32_t)) : 0;
    const uint64_t total = x_b + sx_b + w_b + sw_b + s32_b;
    const core::BudgetGrant g =
        core::PrefillVramBudget::for_stream(stream).acquire(core::BudgetSlot::AuxW8Fp8Scratch, total, total, 256, stream);
    QuantWorkspace ws;
    if (!g.ok() || g.bytes < total) return ws;
    auto* base = static_cast<uint8_t*>(g.ptr);
    uint64_t off = 0;
    ws.x8 = base + off; off += x_b;
    ws.sx = reinterpret_cast<float*>(base + off); off += sx_b;
    ws.w8 = base + off; off += w_b;
    ws.sw = reinterpret_cast<float*>(base + off); off += sw_b;
    ws.s32 = need_s32 ? reinterpret_cast<int32_t*>(base + off) : nullptr;
    ws.ok = true;
    return ws;
}

}  // namespace

// W's FP16 rows for prod(w16, r0, n) (rows r0 .. r0 + n - 1 of W): as they are for F16 rows, else dequantized into the
// scratch, at once or in row slices (C1: never calls std::exit(1); falls back to 16-row or budgeted strip).
template<class F> void Gemm::with_f16(int ggml_type, const void* W_blocks, int64_t N, int64_t K, F prod) {
    if (ggml_type == 1) {   // F16 rows (an F16 GGUF's, Anima's Qwen3-0.6B-Base): the product takes them as they are
        prod(static_cast<const uint16_t*>(W_blocks), 0, N);
        return;
    }
    iqr_cache_.valid = false;
    uint16_t* buf = scratch_;
    int64_t cap_elems = scratch_elems_;
    if (N * K > cap_elems) {
        // Too large for the scratch at once: in row slices (of 16 rows when possible, so every slice's Y stays
        // 64-byte aligned; degrades down to >= 1 row or a budgeted strip before failing gracefully with an exception).
        int64_t rows = K > 0 ? (cap_elems / K / 16 * 16) : 0;
        if (rows <= 0 && K > 0) {
            rows = cap_elems / K;
        }
        if (rows <= 0 && K > 0) {
            const uint64_t want_b = static_cast<uint64_t>(std::min<int64_t>(N, 16)) * static_cast<uint64_t>(K) * 2;
            const uint64_t min_b = static_cast<uint64_t>(K) * 2;
            const core::BudgetGrant g = core::PrefillVramBudget::for_stream(stream_).acquire(
                core::BudgetSlot::GemmScratch, want_b, min_b, 256, stream_);
            if (g.ok() && static_cast<int64_t>(g.bytes / 2) >= K) {
                buf = static_cast<uint16_t*>(g.ptr);
                cap_elems = static_cast<int64_t>(g.bytes / 2);
                rows = cap_elems / K >= 16 ? (cap_elems / K / 16 * 16) : (cap_elems / K);
            }
        }
        if (rows <= 0) {
            throw std::runtime_error("prefill gemm: scratch too small for K=" + std::to_string(K));
        }
        for (int64_t r0 = 0; r0 < N; r0 += rows) {
            const int64_t n = std::min(rows, N - r0);
            if (ggml_type == 0)
                strata::kernels::f32_to_f16_bulk(static_cast<const float*>(W_blocks) + r0 * K, buf, n * K, stream_);
            else
                strata::kernels::dequant_f16(ggml_type, W_blocks, r0, n, K, buf, stream_);
            prod(buf, r0, n);
        }
        return;
    }
    if (ggml_type == 0)
        strata::kernels::f32_to_f16_bulk(static_cast<const float*>(W_blocks), buf, N * K, stream_);
    else
        strata::kernels::dequant_f16(ggml_type, W_blocks, 0, N, K, buf, stream_);
    prod(buf, 0, N);
}

void Gemm::native(const uint16_t* X, int ggml_type, const void* W_blocks, float* Y, int64_t T, int64_t N, int64_t K,
                  int64_t ldy, bool half_sums) {
    if (ldy <= 0) ldy = N;
    const bool use_half = half_sums && !prefill_fp32_ref_enabled();
    with_f16(ggml_type, W_blocks, N, K, [&](const uint16_t* w, int64_t r0, int64_t n) {
        f16(X, w, Y + r0, T, n, K, ldy, use_half);
    });
}

bool Gemm::native_w8a8(const uint16_t* X, int ggml_type, const void* W_blocks, float* Y, int64_t T, int64_t N,
                       int64_t K, int64_t ldy) {
    if (ldy <= 0) ldy = N;
    const QuantWorkspace ws = acquire_quant_ws(stream_, T, N, K, /*need_s32=*/false);
    if (!ws.ok) return false;
    auto* w8_x = reinterpret_cast<int8_t*>(ws.x8);
    auto* w8_w = reinterpret_cast<int8_t*>(ws.w8);
    if (!strata::kernels::rows_i8_blocks(ggml_type, W_blocks, N, K, w8_w, ws.sw, stream_)) {
        if (ggml_type == 1) {
            strata::kernels::rows_i8(static_cast<const uint16_t*>(W_blocks), false, N, K, w8_w, ws.sw, nullptr, stream_);
        } else {
            int64_t rows = std::min(N, K > 0 ? (scratch_elems_ / K / 16 * 16) : 0);
            if (rows <= 0 && K > 0) rows = std::min(N, scratch_elems_ / K);
            if (rows <= 0) return false;
            iqr_cache_.valid = false;
            for (int64_t r0 = 0; r0 < N; r0 += rows) {
                const int64_t n = std::min(rows, N - r0);
                strata::kernels::dequant_f16(ggml_type, W_blocks, r0, n, K, scratch_, stream_);
                strata::kernels::rows_i8(scratch_, false, n, K, w8_w + r0 * K, ws.sw + r0, nullptr, stream_);
            }
        }
    }
    strata::kernels::rows_i8(X, false, T, K, w8_x, ws.sx, nullptr, stream_);
    w8a8(w8_x, ws.sx, w8_w, ws.sw, nullptr, Y, T, N, K, ldy, false, stream_);
    strata::kernels::i8_scale(Y, T, N, ldy, ws.sx, ws.sw, nullptr, nullptr, stream_);
    return true;
}

bool Gemm::native_w8a8_bf16(const uint16_t* X, int ggml_type, const void* W_blocks, uint16_t* Y_bf16, int64_t T,
                            int64_t N, int64_t K, int64_t ldy) {
    if (ldy <= 0) ldy = N;
    const bool try_fused = w8_fused(stream_) && strata::kernels::i8_gemm_takes(T, N, K, ldy, stream_);
    const bool can_fallback = i8_usable(stream_);
    if (!try_fused && !can_fallback) return false;
    // Allocate int32 fallback buffer inside the same AuxW8Fp8Scratch grant only when needed so Y_bf16 is never
    // overwritten past its 2-byte/elem extent.
    const bool need_s32 = !try_fused;
    QuantWorkspace ws = acquire_quant_ws(stream_, T, N, K, need_s32);
    if (!ws.ok) return false;
    auto* w8_x = reinterpret_cast<int8_t*>(ws.x8);
    auto* w8_w = reinterpret_cast<int8_t*>(ws.w8);
    if (!strata::kernels::rows_i8_blocks(ggml_type, W_blocks, N, K, w8_w, ws.sw, stream_)) {
        if (ggml_type == 1) {
            strata::kernels::rows_i8(static_cast<const uint16_t*>(W_blocks), false, N, K, w8_w, ws.sw, nullptr, stream_);
        } else {
            int64_t rows = std::min(N, K > 0 ? (scratch_elems_ / K / 16 * 16) : 0);
            if (rows <= 0 && K > 0) rows = std::min(N, scratch_elems_ / K);
            if (rows <= 0) return false;
            iqr_cache_.valid = false;
            for (int64_t r0 = 0; r0 < N; r0 += rows) {
                const int64_t n = std::min(rows, N - r0);
                strata::kernels::dequant_f16(ggml_type, W_blocks, r0, n, K, scratch_, stream_);
                strata::kernels::rows_i8(scratch_, false, n, K, w8_w + r0 * K, ws.sw + r0, nullptr, stream_);
            }
        }
    }
    strata::kernels::rows_i8(X, false, T, K, w8_x, ws.sx, nullptr, stream_);
    if (try_fused && strata::kernels::i8_gemm_bf16(w8_x, ws.sx, w8_w, ws.sw, nullptr, Y_bf16, T, N, K, ldy, stream_)) {
        training_gemm("w8a8-bf16", "fused", T, N, K);
        return true;
    }
    if (!can_fallback) return false;
    if (ws.s32 == nullptr) {
        // Fused kernel declined this shape: re-acquire with room for int32 sums and re-quantize into the new buffer.
        ws = acquire_quant_ws(stream_, T, N, K, /*need_s32=*/true);
        if (!ws.ok || ws.s32 == nullptr) return false;
        w8_x = reinterpret_cast<int8_t*>(ws.x8);
        w8_w = reinterpret_cast<int8_t*>(ws.w8);
        if (!strata::kernels::rows_i8_blocks(ggml_type, W_blocks, N, K, w8_w, ws.sw, stream_)) {
            if (ggml_type == 1) {
                strata::kernels::rows_i8(static_cast<const uint16_t*>(W_blocks), false, N, K, w8_w, ws.sw, nullptr,
                                         stream_);
            } else {
                int64_t rows = std::min(N, K > 0 ? (scratch_elems_ / K / 16 * 16) : 0);
                if (rows <= 0 && K > 0) rows = std::min(N, scratch_elems_ / K);
                if (rows <= 0) return false;
                for (int64_t r0 = 0; r0 < N; r0 += rows) {
                    const int64_t n = std::min(rows, N - r0);
                    strata::kernels::dequant_f16(ggml_type, W_blocks, r0, n, K, scratch_, stream_);
                    strata::kernels::rows_i8(scratch_, false, n, K, w8_w + r0 * K, ws.sw + r0, nullptr, stream_);
                }
            }
        }
        strata::kernels::rows_i8(X, false, T, K, w8_x, ws.sx, nullptr, stream_);
    }
    i8(w8_x, w8_w, ws.s32, T, N, K, N, stream_);
    strata::kernels::i8_scale_to_bf16(ws.s32, Y_bf16, T, N, N, ldy, ws.sx, ws.sw, nullptr, stream_);
    training_gemm("w8a8-bf16", "i8-scale", T, N, K);
    return true;
}

bool Gemm::f16_w8a8_bf16(const uint16_t* X, const uint16_t* W, uint16_t* Y_bf16, int64_t T, int64_t N, int64_t K,
                         int64_t ldy) {
    return native_w8a8_bf16(X, /*ggml_type=F16*/ 1, W, Y_bf16, T, N, K, ldy);
}

bool Gemm::native_fp8(const uint16_t* X, int ggml_type, const void* W_blocks, void* Y, bool bf16_out, int64_t T,
                      int64_t N, int64_t K, int64_t ldy) {
    if (ldy <= 0) ldy = N;
    if (!fp8_usable(stream_)) return false;
    const QuantWorkspace ws = acquire_quant_ws(stream_, T, N, K, /*need_s32=*/false);
    if (!ws.ok) return false;
    if (ggml_type == 1) {
        strata::kernels::rows_fp8_f16(static_cast<const uint16_t*>(W_blocks), false, N, K, ws.w8, ws.sw, stream_);
    } else {
        int64_t rows = std::min(N, K > 0 ? (scratch_elems_ / K / 16 * 16) : 0);
        if (rows <= 0 && K > 0) rows = std::min(N, scratch_elems_ / K);
        if (rows <= 0) return false;
        iqr_cache_.valid = false;
        for (int64_t r0 = 0; r0 < N; r0 += rows) {
            const int64_t n = std::min(rows, N - r0);
            strata::kernels::dequant_f16(ggml_type, W_blocks, r0, n, K, scratch_, stream_);
            strata::kernels::rows_fp8_f16(scratch_, false, n, K, ws.w8 + r0 * K, ws.sw + r0, stream_);
        }
    }
    strata::kernels::rows_fp8_f16(X, false, T, K, ws.x8, ws.sx, stream_);
    return fp8(ws.x8, ws.sx, ws.w8, ws.sw, nullptr, Y, T, N, K, ldy, bf16_out, stream_);
}

bool Gemm::f16_fp8(const uint16_t* X, const uint16_t* W, void* Y, bool bf16_out, int64_t T, int64_t N, int64_t K,
                   int64_t ldy) {
    return native_fp8(X, /*ggml_type=F16*/ 1, W, Y, bf16_out, T, N, K, ldy);
}

void Gemm::native_llm(const uint16_t* X, int ggml_type, const void* W_blocks, float* Y, int64_t T, int64_t N,
                      int64_t K, bool dense, int64_t ldy, bool half_sums) {
    if (!prefill_fp32_ref_enabled() && ggml_type != 0 && W_blocks != nullptr) {
        const int64_t ld = ldy > 0 ? ldy : N;
        if (T >= kLlmFp8Rows && N >= 1024 && K % 32 == 0 && N % 16 == 0 && ld % 16 == 0 && llm_fp8(stream_, dense) &&
            native_fp8(X, ggml_type, W_blocks, Y, false, T, N, K, ld)) {
            return;
        }
        if (T >= kLlmW8a8Rows && N >= 1024 && K % strata::kernels::kI8Rotate == 0 && llm_w8a8(stream_, dense) &&
            native_w8a8(X, ggml_type, W_blocks, Y, T, N, K, ld)) {
            return;
        }
    }
    native(X, ggml_type, W_blocks, Y, T, N, K, ldy, !prefill_fp32_ref_enabled() && half_sums);
}

ActDtype Gemm::native_llm_16(const uint16_t* X, int ggml_type, const void* W_blocks, uint16_t* Y16, int64_t T,
                             int64_t N, int64_t K, bool dense, int64_t ldy, bool allow_half) {
    if (prefill_fp32_ref_enabled() || T <= 0 || N <= 0) return ActDtype::None;
    const int64_t ld = ldy > 0 ? ldy : N;
    if (ggml_type != 0 && W_blocks != nullptr) {
        if (T >= kLlmFp8Rows && N >= 1024 && K % 32 == 0 && N % 16 == 0 && ld % 16 == 0 && llm_fp8(stream_, dense) &&
            native_fp8(X, ggml_type, W_blocks, Y16, true, T, N, K, ld)) {
            return ActDtype::BF16;
        }
        if (T >= kLlmW8a8Rows && N >= 1024 && K % strata::kernels::kI8Rotate == 0 && llm_w8a8_bf16(stream_, dense) &&
            native_w8a8_bf16(X, ggml_type, W_blocks, Y16, T, N, K, ld)) {
            return ActDtype::BF16;
        }
    }
    if (allow_half && half_ok(stream_)) {
        native_half(X, ggml_type, W_blocks, Y16, T, N, K, ld);
        return ActDtype::FP16;
    }
    return ActDtype::None;
}

ActDtype Gemm::f16_llm_16(const uint16_t* X, const uint16_t* W, uint16_t* Y16, int64_t T, int64_t N, int64_t K,
                          bool dense, int64_t ldy, bool allow_half) {
    if (prefill_fp32_ref_enabled() || T <= 0 || N <= 0) return ActDtype::None;
    const int64_t ld = ldy > 0 ? ldy : N;
    if (T >= kLlmFp8Rows && N >= 1024 && K % 32 == 0 && N % 16 == 0 && ld % 16 == 0 && llm_fp8(stream_, dense) &&
        f16_fp8(X, W, Y16, true, T, N, K, ld)) {
        return ActDtype::BF16;
    }
    if (T >= kLlmW8a8Rows && N >= 1024 && K % strata::kernels::kI8Rotate == 0 && llm_w8a8_bf16(stream_, dense) &&
        f16_w8a8_bf16(X, W, Y16, T, N, K, ld)) {
        return ActDtype::BF16;
    }
#if STRATA_ONEMATH
    if (allow_half && half_out(X, W, Y16, T, N, K, ld, stream_)) return ActDtype::FP16;
#else
    (void) allow_half;
#endif
    return ActDtype::None;
}

void Gemm::f16_llm(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, bool dense,
                   int64_t ldy, bool half_sums, bool accumulate) {
    const int64_t ld = ldy > 0 ? ldy : N;
    if (!prefill_fp32_ref_enabled() && !accumulate && T >= kLlmFp8Rows && N >= 1024 && K % 32 == 0 && N % 16 == 0 &&
        ld % 16 == 0 && llm_fp8(stream_, dense) && f16_fp8(X, W, Y, false, T, N, K, ld)) {
        return;
    }
    f16(X, W, Y, T, N, K, ld, !prefill_fp32_ref_enabled() && half_sums, accumulate);
}

bool Gemm::half_ok(void* stream) {
#if STRATA_ONEMATH
    return backend(core::Runtime::get().stream(stream).get_device()).blas;
#else
    (void) stream;
    return false;
#endif
}

void Gemm::native_half(const uint16_t* X, int ggml_type, const void* W_blocks, uint16_t* Y16, int64_t T, int64_t N,
                       int64_t K, int64_t ldy) {
    if (ldy <= 0) ldy = N;
    with_f16(ggml_type, W_blocks, N, K, [&](const uint16_t* w, int64_t r0, int64_t n) {
#if STRATA_ONEMATH
        if (half_out(X, w, Y16 + r0, T, n, K, ldy, stream_)) return;
#endif
        // No half product for the GPU: FP32 product into budgeted AuxW8Fp8Scratch, narrowed into Y16.
        sycl::queue& q = core::Runtime::get().stream(stream_);
        const uint64_t need_b = static_cast<uint64_t>(T) * static_cast<uint64_t>(n) * sizeof(float);
        const core::BudgetGrant g = core::PrefillVramBudget::for_stream(stream_).acquire(
            core::BudgetSlot::AuxW8Fp8Scratch, need_b, need_b, 256, stream_);
        if (!g.ok() || g.bytes < need_b)
            throw std::runtime_error("prefill gemm: no GPU memory for an FP16 product's FP32 sums");
        auto* y = static_cast<float*>(g.ptr);
        f16(X, w, y, T, n, K, n);
        uint16_t* out = Y16 + r0;
        const int64_t nn = n, ld = ldy;
        strata::kernels::for_rows_cols(q, T, n, [=](int64_t t, int64_t c) {
            out[t * ld + c] = strata::kernels::f16_from_f32(y[t * nn + c]);
        });
    });
}

}  // namespace strata::prefill
