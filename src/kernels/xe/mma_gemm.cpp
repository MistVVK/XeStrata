// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/kernels/xe/mma_gemm.cpp - see mma_gemm.hpp.
//
// A work-group of sub-groups computes a tile of Y, each sub-group some matrix tiles of it (Layout below).  K advances
// 32 values at a time: the work-group copies the step's rows of X and of W into local memory, 16 bytes a work-item,
// zero past the last row (so any row count works, the experts' groups too), into one of two buffers while the
// sub-groups multiply out of the other.  W goes in as B in the layout the matrix engines take: Intel's VNNI-packed one
// (pairs of K values together) on Intel GPUs, column-major on NVIDIA's.  A tile of accumulators within Y goes straight
// there; one that crosses the last row or column goes out through local memory, row by row, so the rows and columns
// past the last are not written (straight stores made the A380's products 0-4% faster than all through local memory).
//
// On the A380 (Xe-HPG; the 2026-10-04-dg2-dp4a record) a 4096 x 2560 x 2560 FP16 product took 52 ms with W read
// from global memory by every sub-group; with W in local memory 116 (column-major), 33 (transposed), 23 (VNNI-packed),
// 21 (neighbouring lanes storing side by side), 20 (two buffers), 16 (4 x 4 tiles a sub-group in the large register
// file; in the default 128 registers they spilled), 14.2 (a fragment's rows contiguous) and 13.6 (16-byte stores).
// DP4a takes 20.  Loading the next step into registers while multiplying, to store it after, spilled (91-103 ms).
#include "mma_gemm.hpp"
#include "amd_wmma.hpp"
#include "nv_mma.hpp"
#include "strata/kernels/matrix_report.hpp"
#include "device_target.hpp"
#include "strata/core/per_device.hpp"
#include "strata/core/runtime.hpp"
#include "strata/core/vram_budget.hpp"
#define STRATA_DEVICE_ARCH_TAG_TU xe_mma_gemm
#include "strata/kernels/device_arch_tag.hpp"
#include "strata/kernels/rows_cols.hpp"
#include "strata/platform/env.hpp"
#include "device_caps.hpp"

#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <memory>
#include <mutex>
#include <type_traits>
#include <unordered_map>

namespace strata::kernels::xe {
namespace {

namespace mx = sycl::ext::oneapi::experimental::matrix;
namespace syclex = sycl::ext::oneapi::experimental;
using bf16_t = sycl::ext::oneapi::bfloat16;

// A joint_matrix tile shape and the sub-group size it is built for: Intel Xe2's 8 x 16 x 16 on 16 lanes (to check this
// code there; xmx_gemm.cpp's kernels are the fast ones on Xe2), Intel Xe-HPG's 8 x 8 x 16 on 8 (the Arc A series, whose
// runtime refuses xmx_gemm's prefetches and checked loads) and NVIDIA's 16 x 16 x 16 on 32 (a warp; RDNA3's and RDNA4's
// WMMA take it too, through amd_wmma.hpp); the work-group's
// layout for a product (dense) and for the experts' groups (grouped); packed: B in Intel's VNNI layout.  Xe-HPG's
// layouts from the A380's timings (the 2026-10-04-dg2-dp4a record): a product 4 x 8 sub-groups of 4 x 4 tiles in the
// large register file (13.6 ms for the product above; 8 x 4: 14.4, 4 x 4: 15.4; 2 x 2 tiles in 128 registers, 8 x 8
// sub-groups: 19 before the contiguous fragments), the groups of 160 rows 2 x 8 of 2 x 2 (6.8 ms for 16 experts of
// 1280 x 2560; none of the large-register ones was faster).  RDNA3's and RDNA4's WMMA: NVIDIA's shape with a product's
// layout of its own, 2 x 4 sub-groups of 4 x 2 tiles (128 x 128 a work-group), from the RX 7900 XTX's timings (T 4096,
// K 4096 and 12288, 2026-11-09): X . W^T 76-82 TFLOPS and X . W 68-74 (2 x 2 of 2 x 2, NVIDIA's: 55-67 and 54-55;
// 4 x 2 of 2 x 4: 77-84 and 66-70; 4 x 4 of 2 x 2: 76-83 and 64-66; 4 x 4 tiles a sub-group spilled, 13-22).  RDNA4's
// (a shape of its own, built for GFX12 only): 2 x 4 sub-groups of 2 x 2 tiles (64 x 128), from the RX 9060 XT's (the
// same products, ROCm 7.1.1): X . W^T 41-45 TFLOPS at K 4096 (RDNA3's layout 28-31, 2 x 2 of 2 x 2 21-22; at K 12288
// every layout about 20) and X . W 15-22 (RDNA3's 23-27); rocBLAS ran these at 54-59, so Gemm's measure keeps it
// there.  The others untuned.
// A work-group's layout: wgm x wgn sub-groups, each sgm x sgn tiles, with the large register file (grf) or not.
struct Layout {
    int wgm, wgn, sgm, sgn;
    bool grf;
};
struct Shape {
    int m, n, k, sg;
    Layout dense, grouped;
    bool packed;
    const char* path_name;
};
constexpr Shape kShapes[] = {
    {8, 16, 16, 16, {2, 2, 2, 2, false}, {2, 2, 2, 2, false}, true, "joint_matrix 8x16x16/16"},
    {8, 8, 16, 8, {4, 8, 4, 4, true}, {2, 8, 2, 2, false}, true, "joint_matrix 8x8x16/8"},
    {16, 16, 16, 32, {2, 2, 2, 2, false}, {2, 2, 2, 2, false}, false, "joint_matrix 16x16x16/32"},
    {16, 16, 16, 32, {2, 4, 4, 2, false}, {2, 2, 2, 2, false}, false, "WMMA 16x16x16/32"},
    {16, 16, 16, 32, {2, 4, 4, 2, false}, {2, 2, 2, 2, false}, false, "WMMA 16x16x16/32"}};
constexpr int KC = 32;            // K a step (64 was no faster on the A380)

// NVIDIA's shape from sm_80 on: the tiles read from local memory with ldmatrix and multiplied with mma.sync
// m16n8k16, in PTX.  joint_matrix's CUDA loads read a 16 x 16 tile as 32-bit generic loads (four a lane, four times
// the instructions of ldmatrix's), and the products of a 512 x 10240 x 2560 FP16 product ran at 46 TFLOP/s on the
// RTX 4070 against cuBLAS's 60.  The sums are the same HMMA instructions in the same order.
#define STRATA_MMA_PTX STRATA_NV_MMA
#if STRATA_MMA_PTX
using xe::nv::smem_addr;   // nv_mma.hpp
using xe::nv::ldsm4;
using xe::nv::mma_f16;
#endif
constexpr int PAD = 8;            // column-major B's row stride is KC + PAD (16-byte aligned rows)
constexpr int VEC = 8;            // values a work-item copies at once (16 bytes)

// Whether this device compile carries shape S's kernels: Intel's shapes only Intel's, NVIDIA's only the others (an
// AMD GPU has joint_matrix on CDNA's matrix cores only, which these shapes are not: RDNA3 and RDNA4 take NVIDIA's shape
// through their WMMA instructions).
template<int S>
constexpr bool built() {
#if defined(__SYCL_DEVICE_ONLY__) && defined(__AMDGCN__)
#if defined(__GFX12__)
    return S == 4 && STRATA_AMD_WMMA;
#else
    return S == 3 && STRATA_AMD_WMMA;
#endif
#else
    return S >= 3 ? false : kShapes[S].sg < 32 ? !STRATA_DEVICE_NOT_INTEL : true;
#endif
}

// Rows row0 .. row0 + R of A (row stride K, `n` rows in all) from column k0, KC values each, into local memory at
// `dst` + off, zero past the last row; the work-group's lanes `lid` of `lanes`, 16 bytes at a time.  X and W rows
// start 64-byte aligned (xmx_gemm_ok) and K is a multiple of 32, so every load is aligned.  PACKED: as Intel's
// VNNI-packed B (row k/2 holds the pairs of values k, k+1 of every row, R pairs), and neighbouring lanes take
// neighbouring rows so that their stores land side by side; else row by row (row stride LD).
template<typename T, typename U>
inline auto local_as(sycl::multi_ptr<U, sycl::access::address_space::local_space, sycl::access::decorated::no> p) {
    using V = sycl::multi_ptr<void, sycl::access::address_space::local_space, sycl::access::decorated::no>;
    return static_cast<sycl::multi_ptr<T, sycl::access::address_space::local_space, sycl::access::decorated::no>>(V(p));
}

// TT > 0: in fragments, the K step's two halves of 16 one after the other: A as [k / 16][row][k % 16] (a fragment's
// rows contiguous), B packed as [k / 16][row / TT][k % 16 / 2][row % TT][k & 1] (a fragment of TT columns contiguous);
// on the A380 the matrix loads from local memory took the 32-byte rows of a fragment 64 bytes apart one at a time,
// and contiguous fragments made a product 12% faster.  WIDE: those stores 16 bytes (A) and 4 bytes (a pair of B) at a
// time.
template<typename E, int R, int LD, bool PACKED, int TT = 0, bool WIDE = false>
inline void stage(const E* A, int64_t row0, int64_t n, int64_t K, int64_t k0, const sycl::local_accessor<E, 1>& dst,
                  int off, int lid, int lanes) {
    using V = sycl::vec<uint16_t, VEC>;
    for (int v = lid; v < R * (KC / VEC); v += lanes) {
        const int r = PACKED ? v % R : v / (KC / VEC);
        const int c = (PACKED ? v / R : v % (KC / VEC)) * VEC;
        const int64_t row = row0 + r;
        const V val = row < n ? *reinterpret_cast<const V*>(A + row * K + k0 + c) : V(0);
        if constexpr (TT > 0 && WIDE) {
            const auto base = dst.template get_multi_ptr<sycl::access::decorated::no>() + off + (c / 16) * (R * 16);
            if constexpr (PACKED) {
                const auto d = local_as<uint32_t>(base + (r / TT) * (16 * TT) + (r % TT) * 2);
                for (int j = 0; j < VEC; j += 2)
                    d[(c % 16 + j) / 2 * TT] = (uint32_t) val[j] | (uint32_t) val[j + 1] << 16;
            } else {
                *local_as<V>(base + r * 16 + c % 16) = val;
            }
            continue;
        }
        if constexpr (TT == 0 && !PACKED && LD * sizeof(E) % 16 == 0) {   // row by row, 16 bytes at a time
            *local_as<V>(dst.template get_multi_ptr<sycl::access::decorated::no>() + off + r * LD + c) = val;
            continue;
        }
        for (int j = 0; j < VEC; ++j) {
            const int k = c + j;
            if constexpr (TT > 0 && PACKED)   // B in fragments: [k / 16][r / TT][k % 16 / 2][r % TT][k & 1]
                dst[off + (k / 16) * (R * 16) + (r / TT) * (16 * TT) + (k % 16 / 2) * (2 * TT) + (r % TT) * 2 +
                    (k & 1)] = sycl::bit_cast<E>(val[j]);
            else if constexpr (TT > 0)        // A in fragments: [k / 16][r][k % 16]
                dst[off + (k / 16) * (R * 16) + r * 16 + k % 16] = sycl::bit_cast<E>(val[j]);
            else if constexpr (PACKED) dst[off + (k / 2) * (2 * R) + r * 2 + (k & 1)] = sycl::bit_cast<E>(val[j]);
            else dst[off + r * LD + k] = sycl::bit_cast<E>(val[j]);
        }
    }
}

// G groups of rows of X and Y (bounds[e] .. bounds[e + 1], or all T rows when bounds is null), each by its W.  A
// functor: its members are the same in the host compile and in a device compile that leaves its body out (a lambda's
// captures would not be).
// BKN (RDNA3 and RDNA4 only): W [K][N] as it is (row stride ldw) instead of W [N][K]: a training step's dgrad, dY . W,
// without a transposed copy of W.  Its tiles stay [k][n] in local memory (row stride LDBN), 16 bytes a store, and the
// products read them row-major (wmma::Br): stored transposed for the [n][k] reads, a value a store, the products ran
// at 32 TFLOPS against 73 (RX 7900 XTX, 1024 x 4096 x 4096).
template<int S, typename E, bool ACC, bool GROUPED, bool BKN = false>
struct Kernel {
    static constexpr int TM = kShapes[S].m, TN = kShapes[S].n, TK = kShapes[S].k, SG = kShapes[S].sg;
    static constexpr bool PACKED = kShapes[S].packed;
    static constexpr bool IS_AMD = (S == 3 || S == 4);
    // RDNA3/4 non-BKN uses KC_K = 64 (128 B/row = 1 full cache line) with single-buffered XOR-swizzled LDS + register
    // prefetch (32 KiB/WG -> 2 WGs/WGP on 64 KiB LDS, eliminating 64 B half-line waste on power-of-two K strides).
    static constexpr int KC_K = (IS_AMD && !BKN) ? 64 : KC;
    // A and B in local memory a fragment after another (Intel's shapes), stored 16 and 4 bytes at a time in a product's
    // layout (in the groups' layout the 2-byte stores were faster on the A380: 6.8 ms against 7.1)
    static constexpr bool FR = PACKED && TK == 16, WIDE = FR && !GROUPED;
    static constexpr Layout L = GROUPED ? kShapes[S].grouped : kShapes[S].dense;
    static constexpr bool GRF = L.grf;
    static constexpr int NSGM = L.wgm, NSGN = L.wgn, NSG = NSGM * NSGN;
    static constexpr int SGM = L.sgm, SGN = L.sgn;   // tiles a sub-group
    static constexpr int WM = NSGM * SGM * TM, WN = NSGN * SGN * TN;
    // AMD WMMA uses XOR-swizzled LDS (zero padding, zero bank conflicts); NVIDIA PTX keeps KC + PAD.
    static constexpr int LDA = (PACKED || IS_AMD) ? KC_K : KC_K + PAD;
    static constexpr int LDB = (PACKED || IS_AMD) ? KC_K : KC_K + PAD;
    static constexpr int LDBN = WN + PAD;                          // BKN: B's row stride, [k][n]
    static constexpr int ASZ = WM * LDA, BSZ = (BKN && KC_K * LDBN > WN * LDB) ? KC_K * LDBN : WN * LDB;
    // Double-buffered LDS for Intel packed shapes and AMD BKN (KC_K=32); AMD non-BKN (KC_K=64, 32 KiB single buffer)
    // and NVIDIA PTX use register prefetch into va/vb to preserve 2 WGs/WGP (and SM) occupancy.
    static constexpr int NBUF = (PACKED || (IS_AMD && BKN)) ? 2 : 1;
    // AMD WMMA stores accumulators straight to global Y and never uses the cs staging buffer (saving 8 KiB LDS/WG).
    static constexpr size_t CS_ELEMS = IS_AMD ? 1 : (size_t) NSG * TM * TN;
    static constexpr size_t LOCAL = (NBUF * ASZ + NBUF * BSZ) * sizeof(uint16_t) + CS_ELEMS * sizeof(float);
    const E* X;
    const E* W;
    int64_t w_stride;
    float* Y;
    int64_t ldy;
    const int32_t* bounds;
    int64_t T, N, K, tiles_m, tiles_n;
    int64_t kslice;   // a product's K split: the values of K one slice takes (K: none), slice s writing Y + s * T * ldy
    sycl::local_accessor<E, 1> as;       // double/single buffer of X: WM x LDA
    sycl::local_accessor<E, 1> bs;       // double/single buffer of W: WN x LDB (or KC x LDBN)
    sycl::local_accessor<float, 1> cs;   // a TM x TN tile of Y a sub-group, on its way out (1 elem when unused)
    int64_t ldw = 0;                     // BKN: W's row stride
    int64_t gm_strip = 1;                // 2D L2/MALL strip height in M-tiles (0/1: M-first)
    const uint32_t* tile_map = nullptr;  // indirect grouped: compact (ex << 20 | tm) list
    const uint32_t* tile_cnt = nullptr;  // indirect grouped: active tile count in device memory

    // NVIDIA's shape (B column-major): the next step's rows are read into registers before this step's products and
    // stored to local memory after them.  stage() stores what it has just read, so each step waited on its loads
    // before multiplying (RTX 4070: long-scoreboard stalls, 33% occupancy by local memory).  Intel's packed shapes keep
    // stage(): on the A380 the registers spilled (see the file's note).
    static constexpr bool PREFETCH = !PACKED;
    static constexpr bool PTX = STRATA_MMA_PTX && !PACKED && TM == 16 && TN == 16 && TK == 16;
    static constexpr int LANES = NSG * SG, NVA = (WM * (KC_K / VEC) + LANES - 1) / LANES,
                         NVB = (WN * (KC_K / VEC) + LANES - 1) / LANES;
    using V8 = sycl::vec<uint16_t, VEC>;
    template<int R, int NV>
    static void fetch(const E* A, int64_t row0, int64_t n, int64_t K, int64_t k0, int64_t ke, int lid, V8 (&v)[NV]) {
#pragma unroll
        for (int i = 0; i < NV; ++i) {
            const int q = lid + i * LANES, r = q / (KC_K / VEC), c = q % (KC_K / VEC) * VEC;
            const int64_t row = row0 + r;
            const bool k_ok = (KC_K == KC) || (k0 + c < ke);
            v[i] = q < R * (KC_K / VEC) && row < n && k_ok ? *reinterpret_cast<const V8*>(A + row * K + k0 + c) : V8(0);
        }
    }
    void fetch_kn(const E* w, int64_t col0, int64_t n, int64_t k0, int lid, V8 (&v)[NVB]) const {
#pragma unroll
        for (int i = 0; i < NVB; ++i) {
            const int q = lid + i * LANES, r = q / (WN / VEC), c = q % (WN / VEC) * VEC;
            v[i] = q < KC_K * (WN / VEC) && col0 + c < n ? *reinterpret_cast<const V8*>(w + (k0 + r) * ldw + col0 + c)
                                                         : V8(0);
        }
    }
    static void put_kn(const sycl::local_accessor<E, 1>& dst, int off, int lid, const V8 (&v)[NVB]) {
        const auto base = dst.template get_multi_ptr<sycl::access::decorated::no>() + off;
#pragma unroll
        for (int i = 0; i < NVB; ++i) {
            const int q = lid + i * LANES, r = q / (WN / VEC), c = q % (WN / VEC) * VEC;
            if (q < KC_K * (WN / VEC)) *local_as<V8>(base + r * LDBN + c) = v[i];
        }
    }
    template<int R, int LD, int NV>
    static void put(const sycl::local_accessor<E, 1>& dst, int off, int lid, const V8 (&v)[NV]) {
        const auto base = dst.template get_multi_ptr<sycl::access::decorated::no>() + off;
#pragma unroll
        for (int i = 0; i < NV; ++i) {
            const int q = lid + i * LANES, r = q / (KC_K / VEC), c = q % (KC_K / VEC) * VEC;
            if (q < R * (KC_K / VEC)) *local_as<V8>(base + r * LD + c) = v[i];
        }
    }
    template<int R, int NV>
    static void put_swiz(const sycl::local_accessor<E, 1>& dst, int off, int lid, const V8 (&v)[NV]) {
        const auto base = dst.template get_multi_ptr<sycl::access::decorated::no>() + off;
#pragma unroll
        for (int i = 0; i < NV; ++i) {
            const int q = lid + i * LANES, r = q / (KC_K / VEC), chunk = q % (KC_K / VEC);
            if (q < R * (KC_K / VEC)) {
                const int sc = (KC_K == 32) ? (chunk ^ ((r >> 1) & 3)) : (chunk ^ (r & 7));
                *local_as<V8>(base + r * KC_K + sc * VEC) = v[i];
            }
        }
    }
    void tile_coords(int64_t r, int64_t& wm0, int64_t& wn0) const {
        if (gm_strip > 1 && gm_strip < tiles_m) {
            const int64_t strip = r / (gm_strip * tiles_n);
            const int64_t rem = r % (gm_strip * tiles_n);
            const int64_t gm = sycl::min<int64_t>(gm_strip, tiles_m - strip * gm_strip);
            wm0 = (strip * gm_strip + rem % gm) * WM;
            wn0 = (rem / gm) * WN;
        } else {
            wm0 = (r % tiles_m) * WM;
            wn0 = (r / tiles_m) * WN;
        }
    }

    void body(sycl::nd_item<1> it) const {
        // BF16 on NVIDIA's tensor cores from sm_80 on, FP16 from sm_70 on (device_target.hpp)
        constexpr bool arch_ok = STRATA_NV_ARCH == 0 || STRATA_NV_ARCH >= (std::is_same_v<E, bf16_t> ? 800 : 700);
        if constexpr (!built<S>() || !arch_ok) {
            (void) it;
        } else if constexpr (STRATA_AMD_WMMA) {
#if STRATA_AMD_WMMA
            // RDNA3 and RDNA4: double-buffered XOR-swizzled LDS (1 barrier per K step, overlapping global fetches
            // for k0 + KC with WMMA compute on buf), accumulators straight to Y.
            const int64_t g = (int64_t) it.get_group(0);
            int64_t ex = 0, wm0 = 0, wn0 = 0, r = 0;
            if (tile_map != nullptr) {
                const int64_t ti = g / tiles_n;
                if (ti >= (int64_t) (*tile_cnt)) return;
                const uint32_t ent = tile_map[ti];
                ex = (int64_t) (ent >> 20);
                wm0 = (int64_t) (ent & 0xfffffu) * WM;
                wn0 = (g % tiles_n) * WN;
                r = g;
            } else {
                ex = g / (tiles_m * tiles_n);
                r = g % (tiles_m * tiles_n);
                tile_coords(r, wm0, wn0);
            }
            const int64_t row0 = bounds ? bounds[ex] : 0, rows = bounds ? bounds[ex + 1] - row0 : T;
            if (wm0 >= rows) return;
            const int64_t kb = bounds ? 0 : ex * kslice, ke = bounds ? K : sycl::min(K, kb + kslice);
            const E* x = X + row0 * K;
            const E* w = W + (bounds ? ex * w_stride : 0);
            float* y = Y + (bounds ? row0 * ldy : ex * T * ldy);
            const auto sg = it.get_sub_group();
            const int sgid = (int) sg.get_group_linear_id(), lane = (int) sg.get_local_linear_id();
            const int lid = (int) it.get_local_id(0);
            const int ms = sgid / NSGN * SGM * TM, ns = sgid % NSGN * SGN * TN;
            const auto ap = as.template get_multi_ptr<sycl::access::decorated::no>();
            const auto bp = bs.template get_multi_ptr<sycl::access::decorated::no>();
            wmma::C c[SGM][SGN];
#pragma unroll
            for (int i = 0; i < SGM; ++i)
#pragma unroll
                for (int j = 0; j < SGN; ++j) wmma::fill(sg, c[i][j], 0.0f);
            V8 va[NVA], vb[NVB];
            const int64_t klen = ke - kb;
            const int64_t ksteps = (klen + KC_K - 1) / KC_K;
            // Stagger starting K step by 0..7 * KC_K across adjacent workgroups when aligned so power-of-two K strides
            // (e.g. K=4096, 12288) spread across L2/memory channels while staying inside a 1 KiB L2 sharing window.
            const int64_t koff = (!BKN && ksteps >= 16 && (klen % KC_K) == 0) ? (r & 7) : 0;
            auto step_k = [&](int64_t s) -> int64_t {
                int64_t idx = s + koff;
                if (idx >= ksteps) idx -= ksteps;
                return kb + idx * KC_K;
            };
            const int64_t k_init = step_k(0);
            fetch<WM, NVA>(x, wm0, rows, K, k_init, ke, lid, va);
            if constexpr (BKN) fetch_kn(w, wn0, N, k_init, lid, vb);
            else fetch<WN, NVB>(w, wn0, N, K, k_init, ke, lid, vb);
            put_swiz<WM, NVA>(as, 0, lid, va);
            if constexpr (BKN) put_kn(bs, 0, lid, vb);
            else put_swiz<WN, NVB>(bs, 0, lid, vb);
            sycl::group_barrier(it.get_group());
            int buf = 0;
            for (int64_t step = 0; step < ksteps; ++step) {
                const bool more = step + 1 < ksteps;
                if (more) {
                    const int64_t kn = step_k(step + 1);
                    fetch<WM, NVA>(x, wm0, rows, K, kn, ke, lid, va);
                    if constexpr (BKN) fetch_kn(w, wn0, N, kn, lid, vb);
                    else fetch<WN, NVB>(w, wn0, N, K, kn, ke, lid, vb);
                }
                const auto apb = ap + buf * ASZ;
                const auto bpb = bp + buf * BSZ;
#pragma unroll
                for (int kk = 0; kk < KC_K; kk += TK) {
                    wmma::A<E> a[SGM];
#pragma unroll
                    for (int i = 0; i < SGM; ++i) wmma::load_swiz<E, KC_K>(sg, a[i], apb, ms + i * TM, kk);
                    if constexpr (BKN) {
                        wmma::Br<E> b[SGN];
#pragma unroll
                        for (int j = 0; j < SGN; ++j) wmma::load(sg, b[j], bpb + kk * LDBN + ns + j * TN, LDBN);
#pragma unroll
                        for (int i = 0; i < SGM; ++i)
#pragma unroll
                            for (int j = 0; j < SGN; ++j) wmma::mad(sg, c[i][j], a[i], b[j], c[i][j]);
                    } else {
                        wmma::Bc<E> b[SGN];
#pragma unroll
                        for (int j = 0; j < SGN; ++j) wmma::load_swiz<E, KC_K>(sg, b[j], bpb, ns + j * TN, kk);
#pragma unroll
                        for (int i = 0; i < SGM; ++i)
#pragma unroll
                            for (int j = 0; j < SGN; ++j) wmma::mad(sg, c[i][j], a[i], b[j], c[i][j]);
                    }
                }
                if (more) {
                    if constexpr (NBUF == 1) sycl::group_barrier(it.get_group());
                    const int nb = (NBUF == 2) ? (buf ^ 1) : 0;
                    put_swiz<WM, NVA>(as, nb * ASZ, lid, va);
                    if constexpr (BKN) put_kn(bs, nb * BSZ, lid, vb);
                    else put_swiz<WN, NVB>(bs, nb * BSZ, lid, vb);
                    sycl::group_barrier(it.get_group());
                    buf = nb;
                }
            }
            const int lo = lane & 15, hi = lane >> 4;
#pragma unroll
            for (int i = 0; i < SGM; ++i)
#pragma unroll
                for (int j = 0; j < SGN; ++j) {
                    const int64_t n = wn0 + ns + (int64_t) j * TN + lo;
                    if (n >= N) continue;
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int64_t row = wm0 + ms + (int64_t) i * TM + wmma::row_of(hi, e);
                        if (row >= rows) continue;
                        float* o = y + row * ldy + n;
                        *o = ACC ? *o + c[i][j].v[e] : c[i][j].v[e];
                    }
                }
#endif
        } else {
            int64_t ex = 0, wm0 = 0, wn0 = 0;
            if (tile_map != nullptr) {
                const int64_t g = (int64_t) it.get_group(0), ti = g / tiles_n;
                if (ti >= (int64_t) (*tile_cnt)) return;
                const uint32_t ent = tile_map[ti];
                ex = (int64_t) (ent >> 20);
                wm0 = (int64_t) (ent & 0xfffffu) * WM;
                wn0 = (g % tiles_n) * WN;
            } else {
                const int64_t g = (int64_t) it.get_group(0);
                ex = g / (tiles_m * tiles_n);
                tile_coords(g % (tiles_m * tiles_n), wm0, wn0);
            }
            const int64_t row0 = bounds ? bounds[ex] : 0, rows = bounds ? bounds[ex + 1] - row0 : T;
            if (wm0 >= rows) return;   // the whole work-group: this group of rows is shorter than the launch
            // without bounds, ex is the slice of K (run: a product split along K)
            const int64_t kb = bounds ? 0 : ex * kslice, ke = bounds ? K : sycl::min(K, kb + kslice);
            const E* x = X + row0 * K;
            const E* w = W + (bounds ? ex * w_stride : 0);
            float* y = Y + (bounds ? row0 * ldy : ex * T * ldy);
            const auto sg = it.get_sub_group();
            const int sgid = (int) sg.get_group_linear_id(), lane = (int) sg.get_local_linear_id();
            const int lid = (int) it.get_local_id(0);
            const int ms = sgid / NSGN * SGM * TM, ns = sgid % NSGN * SGN * TN;   // the sub-group's tile
            const auto ap = as.template get_multi_ptr<sycl::access::decorated::no>();
            const auto bp = bs.template get_multi_ptr<sycl::access::decorated::no>();
            mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, TM, TN> c[SGM][SGN];
            float pacc[PTX ? SGM : 1][PTX ? 2 * SGN : 1][4] = {};   // PTX: (16 rows, 8 columns) tiles, mma.sync's
            if constexpr (!PTX)
                for (int i = 0; i < SGM; ++i)
                    for (int j = 0; j < SGN; ++j) mx::joint_matrix_fill(sg, c[i][j], 0.0f);
            stage<E, WM, LDA, false, FR, WIDE>(x, wm0, rows, K, kb, as, 0, lid, NSG * SG);
            stage<E, WN, LDB, PACKED, FR ? TN : 0, WIDE>(w, wn0, N, K, kb, bs, 0, lid, NSG * SG);
            sycl::group_barrier(it.get_group());
            int buf = 0;
            V8 va[PREFETCH ? NVA : 1], vb[PREFETCH ? NVB : 1];
            for (int64_t k0 = kb; k0 < ke; k0 += KC) {
                const bool more = k0 + KC < ke;
                if constexpr (PREFETCH) {
                    if (more) {
                        fetch<WM, NVA>(x, wm0, rows, K, k0 + KC, ke, lid, va);
                        fetch<WN, NVB>(w, wn0, N, K, k0 + KC, ke, lid, vb);
                    }
                } else if (more) {
                    const int nb = buf ^ 1;
                    stage<E, WM, LDA, false, FR, WIDE>(x, wm0, rows, K, k0 + KC, as, nb * ASZ, lid, NSG * SG);
                    stage<E, WN, LDB, PACKED, FR ? TN : 0, WIDE>(w, wn0, N, K, k0 + KC, bs, nb * BSZ, lid, NSG * SG);
                }
                const auto apb = ap + buf * ASZ;
                const auto bpb = bp + buf * BSZ;
#if STRATA_MMA_PTX
                if constexpr (PTX) {
                    constexpr bool BF = std::is_same_v<E, bf16_t>;
                    const E* al = apb.get();
                    const E* bl = bpb.get();
#pragma unroll
                    for (int kk = 0; kk < KC; kk += 16) {
                        uint32_t af[SGM][4], bf[SGN][4];
#pragma unroll
                        for (int i = 0; i < SGM; ++i)   // rows lane % 16, columns kk + 8 (lane / 16)
                            ldsm4(af[i], smem_addr(al + (ms + i * 16 + lane % 16) * LDA + kk + lane / 16 * 8));
#pragma unroll
                        for (int j = 0; j < SGN; ++j)   // outputs 8 (lane / 16) + lane % 8, columns kk + 8 (lane / 8 % 2)
                            ldsm4(bf[j], smem_addr(bl + (ns + j * 16 + lane / 16 * 8 + lane % 8) * LDB + kk +
                                                   lane / 8 % 2 * 8));
#pragma unroll
                        for (int i = 0; i < SGM; ++i)
#pragma unroll
                            for (int j = 0; j < SGN; ++j) {
                                mma_f16<BF>(pacc[i][2 * j], af[i], bf[j][0], bf[j][1]);
                                mma_f16<BF>(pacc[i][2 * j + 1], af[i], bf[j][2], bf[j][3]);
                            }
                    }
                }
#endif
                for (int kk = 0; kk < (PTX ? 0 : KC); kk += TK) {
                    constexpr auto BLAYOUT = PACKED ? mx::layout::ext_intel_packed : mx::layout::col_major;
                    mx::joint_matrix<sycl::sub_group, E, mx::use::a, TM, TK, mx::layout::row_major> a[SGM];
                    mx::joint_matrix<sycl::sub_group, E, mx::use::b, TK, TN, BLAYOUT> b[SGN];
                    if constexpr (FR) {
                        for (int i = 0; i < SGM; ++i)
                            mx::joint_matrix_load(sg, a[i], apb + (kk / 16) * (WM * 16) + (ms + i * TM) * 16, 16);
                    } else {
                        for (int i = 0; i < SGM; ++i)
                            mx::joint_matrix_load(sg, a[i], apb + (ms + i * TM) * LDA + kk, LDA);
                    }
                    for (int j = 0; j < SGN; ++j) {
                        if constexpr (FR)
                            mx::joint_matrix_load(sg, b[j],
                                                  bpb + (kk / 16) * (WN * 16) + (ns + j * TN) / TN * (16 * TN), 2 * TN);
                        else if constexpr (PACKED)
                            mx::joint_matrix_load(sg, b[j], bpb + (kk / 2) * (2 * WN) + (ns + j * TN) * 2, 2 * WN);
                        else mx::joint_matrix_load(sg, b[j], bpb + (ns + j * TN) * LDB + kk, LDB);
                    }
                    for (int i = 0; i < SGM; ++i)
                        for (int j = 0; j < SGN; ++j) mx::joint_matrix_mad(sg, c[i][j], a[i], b[j], c[i][j]);
                }
                if constexpr (PREFETCH) {
                    if (more) {   // into the one buffer, once every sub-group's products have read it
                        sycl::group_barrier(it.get_group());
                        put<WM, LDA, NVA>(as, 0, lid, va);
                        put<WN, LDB, NVB>(bs, 0, lid, vb);
                    }
                }
                sycl::group_barrier(it.get_group());
                buf = (buf + 1) % NBUF;
            }
            if constexpr (PTX) {   // mma.sync's tile: d0, d1 at row lane / 4, columns 2 (lane % 4) and +1; d2, d3 8 rows on
                const int gr = lane / 4, gc = lane % 4 * 2;
#pragma unroll
                for (int i = 0; i < SGM; ++i)
#pragma unroll
                    for (int jn = 0; jn < 2 * SGN; ++jn) {
                        const int64_t n = wn0 + ns + (int64_t) jn * 8 + gc;
                        if (n >= N) continue;
#pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            const int64_t row = wm0 + ms + (int64_t) i * 16 + gr + (int64_t) h * 8;
                            if (row >= rows) continue;
                            float* o = y + row * ldy + n;
                            o[0] = ACC ? o[0] + pacc[i][jn][2 * h] : pacc[i][jn][2 * h];
                            o[1] = ACC ? o[1] + pacc[i][jn][2 * h + 1] : pacc[i][jn][2 * h + 1];
                        }
                    }
                return;
            }
            const auto cp = cs.template get_multi_ptr<sycl::access::decorated::no>() + (std::ptrdiff_t) sgid * TM * TN;
            for (int i = 0; i < SGM; ++i)
                for (int j = 0; j < SGN; ++j) {
                    const int64_t n = wn0 + ns + (int64_t) j * TN, m = wm0 + ms + (int64_t) i * TM;
                    if (!ACC && m + TM <= rows && n + TN <= N) {   // a tile within Y: stored straight there
                        const auto gy = sycl::address_space_cast<sycl::access::address_space::global_space,
                                                                  sycl::access::decorated::no>(y + m * ldy + n);
                        mx::joint_matrix_store(sg, c[i][j], gy, ldy, mx::layout::row_major);
                        continue;
                    }
                    mx::joint_matrix_store(sg, c[i][j], cp, TN, mx::layout::row_major);
                    sycl::group_barrier(sg);
                    for (int e = lane; e < TM * TN; e += SG) {
                        const int64_t row = wm0 + ms + (int64_t) i * TM + e / TN;
                        if (row < rows && n < N) {
                            float* o = y + row * ldy + n + e % TN;
                            *o = ACC ? *o + cp[e] : cp[e];
                        }
                    }
                    sycl::group_barrier(sg);
                }
        }
    }
    // intel/llvm v7.2.x bounds an AMD wave's registers from reqd_work_group_size only (not kernel properties; without
    // it WMMA kernels compile as 1024-lane work-groups and spill VGPRs). Keep properties for Intel's grf_size<256>.
    [[sycl::reqd_work_group_size(NSG * SG), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(SG))]]
    void operator()(sycl::nd_item<1> it) const requires(!GRF) { body(it); }
    void operator()(sycl::nd_item<1> it) const requires(GRF) { body(it); }
    auto get(syclex::properties_tag) const requires(GRF) {
        return syclex::properties{syclex::sub_group_size<STRATA_SUB_GROUP(SG)>,
                                  sycl::ext::intel::experimental::grf_size<256>};
    }
};

// Target ~512 rows of X per L2/last-level-cache strip when both M and N span multiple tiles, keeping X resident
// across N sweeps at large K (e.g. hc_down N=320 / tiles_n=3, K=10240 where X is 320 MB and M-first re-reads X 3x).
int64_t strip_height(int64_t tiles_m, int64_t tiles_n, int wm, bool grouped) {
    if (grouped || tiles_n < 2 || tiles_m <= 1) return 1;
    const int64_t want = wm >= 128 ? 4 : 8;
    return std::min(want, tiles_m);
}

template<int S, typename E, bool ACC, bool GROUPED>
sycl::event launch(sycl::queue& q, const E* X, const E* W, int64_t w_stride, float* Y, int64_t ldy,
                   const int32_t* bounds, int G, int64_t T, int64_t N, int64_t K, int64_t kslice,
                   const uint32_t* tile_map = nullptr, const uint32_t* tile_cnt = nullptr, int64_t max_tiles = 0) {
    using KT = Kernel<S, E, ACC, GROUPED>;
    const int64_t tiles_m = tile_map != nullptr ? max_tiles : (T + KT::WM - 1) / KT::WM;
    const int64_t tiles_n = (N + KT::WN - 1) / KT::WN;
    const int64_t gm = strip_height(tiles_m, tiles_n, KT::WM, GROUPED);
    const size_t n_wgs = tile_map != nullptr ? (size_t) (max_tiles * tiles_n) : (size_t) (G * tiles_m * tiles_n);
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<E, 1> as(sycl::range<1>(KT::NBUF * KT::ASZ), h), bs(sycl::range<1>(KT::NBUF * KT::BSZ), h);
        sycl::local_accessor<float, 1> cs(sycl::range<1>(KT::CS_ELEMS), h);
        const size_t wg = (size_t) KT::NSG * KT::SG;
        h.parallel_for(sycl::nd_range<1>(n_wgs * wg, wg),
                       KT{X, W, w_stride, Y, ldy, bounds, T, N, K, tiles_m, tiles_n, kslice, as, bs, cs, 0, gm,
                          tile_map, tile_cnt});
    });
}

bool reported(const sycl::device& d, mx::matrix_type in, const Shape& s) {
    if (!xe::has_sub_group(d, (size_t) s.sg)) return false;
    for (const auto& c : matrix_combinations(d)) {
        const bool m = c.msize == (size_t) s.m || (c.msize == 0 && c.max_msize >= (size_t) s.m);
        const bool n = c.nsize == (size_t) s.n || (c.nsize == 0 && c.max_nsize >= (size_t) s.n);
        const bool k = c.ksize == (size_t) s.k || (c.ksize == 0 && c.max_ksize >= (size_t) s.k);
        if (c.atype == in && c.btype == in && c.ctype == mx::matrix_type::fp32 && c.dtype == mx::matrix_type::fp32 &&
            m && n && k)
            return true;
    }
    return false;
}

bool env_on(const char* name) {
    const char* v = strata::env_get(name);
    return v != nullptr && std::strtol(v, nullptr, 10) != 0;
}

bool groups_layout_fits(int s, const sycl::queue& q);

// The first shape the device reports for the input type whose layout for the experts' groups (the smaller one) it
// runs, or -1; worked out once for each GPU.
int shape(const sycl::queue& q, bool bf16) {
    struct Shapes {
        int f16, b16;
    };
    static core::PerDevice<Shapes> per_device;
    const Shapes& s = per_device.get(q.get_device(), [&q] {
        const auto pick = [&q](mx::matrix_type in) {
            // RDNA3 and RDNA4 report no combination (see built): their WMMA takes NVIDIA's shape, FP16 and BF16
            if (amd_wmma(q.get_device()) && !(in == mx::matrix_type::bf16 && no_bf16_mma()))
            {
                const int s = amd_wmma_gfx12(q.get_device()) ? 4 : 3;
                return groups_layout_fits(s, q) ? s : -1;
            }
            for (int i = 0; i < (int) std::size(kShapes); ++i)
                if (reported(q.get_device(), in, kShapes[i])) return groups_layout_fits(i, q) ? i : -1;
            return -1;
        };
        return Shapes{pick(mx::matrix_type::fp16), pick(mx::matrix_type::bf16)};
    });
    return bf16 ? s.b16 : s.f16;
}

// Whether shape S's layout for a product (GROUPED false) or for the experts' groups fits the device: its local memory
// and its work-group size, as the device reports them.  A layout in the large register file takes at most a quarter
// of the device's largest work-group: on the A380 (1,024) 256 lanes ran, and 512 lost the device although the kernel
// reported taking them (kernel_device_specific::work_group_size), so the kernel's own report does not guard it.  The
// kernels are not built to check them: built beforehand (in the engine's context or one of its own), the products ran
// 3% slower on the A380.  A device without the large register file fails the build at the first launch (run).
template<int S, bool GROUPED>
bool layout_fits(const sycl::queue& q) {
    using KT = Kernel<S, sycl::half, false, GROUPED>;
    static core::PerDevice<bool> per_device;
    return per_device.get(q.get_device(), [&q] {
        const sycl::device d = q.get_device();
        const char* what = GROUPED ? "the experts' groups" : "a product";
        const size_t local = d.get_info<sycl::info::device::local_mem_size>();
        const size_t wg = d.get_info<sycl::info::device::max_work_group_size>() / (KT::L.grf ? 4 : 1);
        if (local >= KT::LOCAL && wg >= (size_t) KT::NSG * KT::SG) return true;
        std::fprintf(stderr, "xestrata: mma_gemm's layout for %s needs %zu bytes of local memory and work-groups of %d, "
                     "the GPU has %zu and %zu%s\n", what, KT::LOCAL, KT::NSG * KT::SG, local, wg,
                     KT::L.grf ? " (a quarter of its largest, with the large register file)" : "");
        return false;
    });
}

bool groups_layout_fits(int s, const sycl::queue& q) {
    if (s == 0) return layout_fits<0, true>(q);
    if (s == 1) return layout_fits<1, true>(q);
    if (s == 2) return layout_fits<2, true>(q);
    if (s == 3) return layout_fits<3, true>(q);
    return layout_fits<4, true>(q);
}

// Split-K slice count for short-to-medium prompts (T <= 256) with large K (C11 / W0-3 contract):
// fills underutilized compute units and smooths tail-wave quantization from device reports only.
int64_t k_slices(const sycl::queue& q, int64_t T, int64_t tiles, int64_t K, int nsg) {
    if (T <= 0 || T > 256 || K < 1024) return 1;
    if (no_xmx() && !mma_forced()) return 1;
    const int64_t cu = (int64_t) q.get_device().get_info<sycl::info::device::max_compute_units>();
    if (cu < 16) return 1;
    const int64_t wave_wgs = cu * (nsg <= 4 ? 4 : 2);
    const int64_t target_wgs = wave_wgs * (T <= 128 && K >= 2048 ? 4 : 2);
    if (tiles >= target_wgs) return 1;
    const int64_t by_cu = (target_wgs + tiles - 1) / tiles;
    const int64_t by_k = K / 512;
    const int64_t max_ns = T <= 32 ? 16 : 8;
    return std::clamp<int64_t>(std::min(by_cu, by_k), 1, max_ns);
}

template<int S, typename E, bool ACC, bool GROUPED>
sycl::event launch_split(sycl::queue& q, const E* x, const E* w, float* Y, int64_t ldy, int64_t T, int64_t N,
                         int64_t K, int64_t* slices) {
    using KT = Kernel<S, E, ACC, GROUPED>;
    const int64_t tiles = ((T + KT::WM - 1) / KT::WM) * ((N + KT::WN - 1) / KT::WN);
    int64_t ns = k_slices(q, T, tiles, K, KT::NSG);
    if (ns <= 1) {
        *slices = 1;
        return launch<S, E, ACC, GROUPED>(q, x, w, 0, Y, ldy, nullptr, 1, T, N, K, K);
    }
    const SplitKGrant grant = acquire_split_k(q, ns, T, N);
    ns = grant.slices;
    if (grant.ptr == nullptr || ns <= 1) {
        *slices = 1;
        return launch<S, E, ACC, GROUPED>(q, x, w, 0, Y, ldy, nullptr, 1, T, N, K, K);
    }
    const int64_t kslice = (K / ns + KT::KC_K - 1) / KT::KC_K * KT::KC_K;
    ns = (K + kslice - 1) / kslice;
    *slices = ns;
    if (ns <= 1) return launch<S, E, ACC, GROUPED>(q, x, w, 0, Y, ldy, nullptr, 1, T, N, K, K);
    launch<S, E, false, GROUPED>(q, x, w, 0, grant.ptr, N, nullptr, (int) ns, T, N, K, kslice);
    return reduce_split_k(q, grant.ptr, Y, ns, T, N, ldy, ACC);
}

template<int S, typename E>
sycl::event run(sycl::queue& q, const uint16_t* X, const uint16_t* W, int64_t w_stride, float* Y, int64_t ldy,
                const int32_t* bounds, int G, int64_t T, int64_t N, int64_t K, bool accumulate) {
    const auto* x = reinterpret_cast<const E*>(X);
    const auto* w = reinterpret_cast<const E*>(W);
    if (bounds) {
        // E2 large-M grouped tile: when the dense layout has a larger M tile (e.g., RDNA3/4 128x128 vs grouped 64x64)
        // and fits device SLM/WG limits, use it for large-M expert groups (XESTRATA_MOE_LARGE_M=0 reverts to grouped).
        static const bool large_m_on = strata::env_auto("MOE_LARGE_M") != 0;
        if (large_m_on && Kernel<S, E, false, false>::WM > Kernel<S, E, false, true>::WM &&
            T >= Kernel<S, E, false, false>::WM && layout_fits<S, false>(q)) {
            return launch<S, E, false, false>(q, x, w, w_stride, Y, ldy, bounds, G, T, N, K, K);
        }
        return launch<S, E, false, true>(q, x, w, w_stride, Y, ldy, bounds, G, T, N, K, K);
    }
    int64_t slices = 1;
    // a product's layout until it fails to launch (the large register file not built: the launch throws before anything
    // is queued), then the groups' layout — tracked per device so mixed-GPU runs do not contaminate each other
    static core::PerDevice<std::shared_ptr<std::atomic<bool>>> per_device;
    std::atomic<bool>& dense =
        *per_device.get(q.get_device(), [&q] { return std::make_shared<std::atomic<bool>>(layout_fits<S, false>(q)); });
    const bool small_m = Kernel<S, E, false, false>::IS_AMD && T <= Kernel<S, E, false, true>::WM;
    if (!small_m && dense.load(std::memory_order_relaxed)) {
        try {
            return accumulate ? launch_split<S, E, true, false>(q, x, w, Y, ldy, T, N, K, &slices)
                              : launch_split<S, E, false, false>(q, x, w, Y, ldy, T, N, K, &slices);
        } catch (const sycl::exception& e) {
            if (dense.exchange(false))
                std::fprintf(stderr, "xestrata: mma_gemm's layout for a product did not launch (%s): its products take "
                             "the experts' layout\n", e.what());
        }
    }
    return accumulate ? launch_split<S, E, true, true>(q, x, w, Y, ldy, T, N, K, &slices)
                      : launch_split<S, E, false, true>(q, x, w, Y, ldy, T, N, K, &slices);
}

template<typename E>
sycl::event by_shape(int s, sycl::queue& q, const uint16_t* X, const uint16_t* W, int64_t w_stride, float* Y,
                     int64_t ldy, const int32_t* bounds, int G, int64_t T, int64_t N, int64_t K, bool accumulate) {
    if (s == 0) return run<0, E>(q, X, W, w_stride, Y, ldy, bounds, G, T, N, K, accumulate);
    if (s == 1) return run<1, E>(q, X, W, w_stride, Y, ldy, bounds, G, T, N, K, accumulate);
    if (s == 2) return run<2, E>(q, X, W, w_stride, Y, ldy, bounds, G, T, N, K, accumulate);
    if (s == 3) return run<3, E>(q, X, W, w_stride, Y, ldy, bounds, G, T, N, K, accumulate);
    return run<4, E>(q, X, W, w_stride, Y, ldy, bounds, G, T, N, K, accumulate);
}

// Per-device launch state for JIT-failure fallback (#84 R3): bit 0 = fp16, bit 1 = bf16, bit 2 = kn.
// Only a failure before the first successful launch disables the path and falls back to DP4a; later failures are
// runtime errors (e.g. DEVICE_LOST) and propagate untouched.
struct LaunchState {
    int launched = 0;
    int failed = 0;
};
std::mutex g_launch_mu;
std::unordered_map<sycl::device, LaunchState> g_launch_state;

bool is_failed(const sycl::device& d, int bit) {
    std::lock_guard<std::mutex> lock(g_launch_mu);
    const auto it = g_launch_state.find(d);
    return it != g_launch_state.end() && (it->second.failed & bit) != 0;
}

void mark_launched(const sycl::device& d, int bit) {
    std::lock_guard<std::mutex> lock(g_launch_mu);
    g_launch_state[d].launched |= bit;
}

bool mark_first_launch_failed(const sycl::device& d, int bit, const char* label, const char* what) {
    bool notify = false;
    {
        std::lock_guard<std::mutex> lock(g_launch_mu);
        LaunchState& st = g_launch_state[d];
        if ((st.launched & bit) != 0) return false;
        notify = (st.failed & bit) == 0;
        st.failed |= bit;
    }
    if (notify)
        std::fprintf(stderr, "xestrata: mma_gemm (%s) failed to build or launch (%s): taking the DP4a path\n",
                     label, what != nullptr ? what : "unknown error");
    return true;
}

}  // namespace

bool mma_forced() {
    static const bool v = env_on("MMA");
    return v;
}

bool mma_usable(const sycl::queue& q, bool bf16) {
    static const bool off = no_xmx() && !mma_forced();
    return !off && !is_failed(q.get_device(), bf16 ? 2 : 1) && shape(q, bf16) >= 0;
}

bool mma_shape_is(const sycl::queue& q, int m, int n, int k, int sg) {
    if (!mma_usable(q, false)) return false;
    const Shape& s = kShapes[shape(q, false)];
    return s.m == m && s.n == n && s.k == k && s.sg == sg;
}

const char* mma_path_name(const sycl::queue& q, bool bf16) {
    if (!mma_usable(q, bf16)) return nullptr;
    return kShapes[shape(q, bf16)].path_name;
}

bool mma_on_launch_error(const sycl::device& d, bool bf16, const char* what) {
    return mark_first_launch_failed(d, bf16 ? 2 : 1, bf16 ? "bf16" : "fp16", what);
}

bool mma_kn_on_launch_error(const sycl::device& d, const char* what) {
    return mark_first_launch_failed(d, 4, "fp16 kn", what);
}

sycl::event mma_gemm(sycl::queue& q, bool bf16, const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N,
                     int64_t K, int64_t ldy, bool accumulate) {
    const int s = shape(q, bf16);
    sycl::event e = bf16 ? by_shape<bf16_t>(s, q, X, W, 0, Y, ldy, nullptr, 1, T, N, K, accumulate)
                         : by_shape<sycl::half>(s, q, X, W, 0, Y, ldy, nullptr, 1, T, N, K, accumulate);
    mark_launched(q.get_device(), bf16 ? 2 : 1);
    return e;
}

sycl::event mma_gemm_grouped(sycl::queue& q, const uint16_t* X, const uint16_t* W, int64_t w_stride, float* Y,
                             const int32_t* bounds, int G, int64_t max_rows, int64_t N, int64_t K) {
    sycl::event e = by_shape<sycl::half>(shape(q, false), q, X, W, w_stride, Y, N, bounds, G, max_rows, N, K, false);
    mark_launched(q.get_device(), 1);
    return e;
}

namespace {
template<int S>
bool grouped_use_dense(const sycl::queue& q, int64_t avg_rows) {
    static const bool large_m_on = strata::env_auto("MOE_LARGE_M") != 0;
    return large_m_on && Kernel<S, sycl::half, false, false>::WM > Kernel<S, sycl::half, false, true>::WM &&
           avg_rows >= Kernel<S, sycl::half, false, false>::WM && layout_fits<S, false>(q);
}
template<int S>
int shape_grouped_wm(const sycl::queue& q, int64_t avg_rows) {
    return grouped_use_dense<S>(q, avg_rows) ? Kernel<S, sycl::half, false, false>::WM
                                             : Kernel<S, sycl::half, false, true>::WM;
}
template<int S>
sycl::event launch_indirect_shape(sycl::queue& q, const uint16_t* X, const uint16_t* W, int64_t w_stride, float* Y,
                                  const int32_t* bounds, int G, int64_t avg_rows, int64_t N, int64_t K,
                                  const uint32_t* tile_map, const uint32_t* tile_cnt, int64_t max_tiles) {
    const auto* x = reinterpret_cast<const sycl::half*>(X);
    const auto* w = reinterpret_cast<const sycl::half*>(W);
    if (grouped_use_dense<S>(q, avg_rows))
        return launch<S, sycl::half, false, false>(q, x, w, w_stride, Y, N, bounds, G, avg_rows, N, K, K, tile_map,
                                                   tile_cnt, max_tiles);
    return launch<S, sycl::half, false, true>(q, x, w, w_stride, Y, N, bounds, G, avg_rows, N, K, K, tile_map, tile_cnt,
                                              max_tiles);
}
}  // namespace

int mma_gemm_grouped_wm(const sycl::queue& q, int64_t avg_rows) {
    const int s = shape(q, false);
    if (s == 0) return shape_grouped_wm<0>(q, avg_rows);
    if (s == 1) return shape_grouped_wm<1>(q, avg_rows);
    if (s == 2) return shape_grouped_wm<2>(q, avg_rows);
    if (s == 3) return shape_grouped_wm<3>(q, avg_rows);
    return shape_grouped_wm<4>(q, avg_rows);
}

sycl::event mma_gemm_grouped_indirect(sycl::queue& q, const uint16_t* X, const uint16_t* W, int64_t w_stride, float* Y,
                                      const int32_t* bounds, int G, int64_t avg_rows, int64_t N, int64_t K,
                                      const uint32_t* tile_map, const uint32_t* tile_cnt, int64_t max_tiles) {
    const int s = shape(q, false);
    sycl::event e = s == 0   ? launch_indirect_shape<0>(q, X, W, w_stride, Y, bounds, G, avg_rows, N, K, tile_map,
                                                        tile_cnt, max_tiles)
                    : s == 1 ? launch_indirect_shape<1>(q, X, W, w_stride, Y, bounds, G, avg_rows, N, K, tile_map,
                                                        tile_cnt, max_tiles)
                    : s == 2 ? launch_indirect_shape<2>(q, X, W, w_stride, Y, bounds, G, avg_rows, N, K, tile_map,
                                                        tile_cnt, max_tiles)
                    : s == 3 ? launch_indirect_shape<3>(q, X, W, w_stride, Y, bounds, G, avg_rows, N, K, tile_map,
                                                        tile_cnt, max_tiles)
                             : launch_indirect_shape<4>(q, X, W, w_stride, Y, bounds, G, avg_rows, N, K, tile_map,
                                                        tile_cnt, max_tiles);
    mark_launched(q.get_device(), 1);
    return e;
}

bool mma_gemm_kn_usable(const sycl::queue& q) {
    if (is_failed(q.get_device(), 4) || !has_form(q.get_device(), MatrixForm::f16_kn) || !mma_usable(q, false))
        return false;
    const int s = shape(q, false);
    return (s == 3 && layout_fits<3, false>(q)) || (s == 4 && layout_fits<4, false>(q));
}

namespace {
template<int S>
sycl::event launch_kn(sycl::queue& q, const uint16_t* X, const uint16_t* W, int64_t ldw, float* Y, int64_t T, int64_t N,
                      int64_t K, int64_t ldy) {
    using KT = Kernel<S, sycl::half, false, false, true>;
    const auto* x = reinterpret_cast<const sycl::half*>(X);
    const auto* w = reinterpret_cast<const sycl::half*>(W);
    const int64_t tiles_m = (T + KT::WM - 1) / KT::WM, tiles_n = (N + KT::WN - 1) / KT::WN;
    const int64_t gm = strip_height(tiles_m, tiles_n, KT::WM, false);
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::half, 1> as(sycl::range<1>(KT::NBUF * KT::ASZ), h),
            bs(sycl::range<1>(KT::NBUF * KT::BSZ), h);
        sycl::local_accessor<float, 1> cs(sycl::range<1>(KT::CS_ELEMS), h);
        const size_t wg = (size_t) KT::NSG * KT::SG;
        h.parallel_for(sycl::nd_range<1>((size_t) (tiles_m * tiles_n) * wg, wg),
                       KT{x, w, 0, Y, ldy, nullptr, T, N, K, tiles_m, tiles_n, K, as, bs, cs, ldw, gm});
    });
}
}  // namespace

SplitKGrant acquire_split_k(sycl::queue& q, int64_t want_slices, int64_t T, int64_t N) {
    if (want_slices <= 1 || T <= 0 || T > 256 || N <= 0) return {};
    if (no_xmx() && !mma_forced()) return {};
    if (q.get_device().get_info<sycl::info::device::max_compute_units>() < 16) return {};
    const uint64_t slice_bytes = static_cast<uint64_t>(T) * static_cast<uint64_t>(N) * sizeof(float);
    const uint64_t min_bytes = 2 * slice_bytes;
    const uint64_t want_bytes = static_cast<uint64_t>(want_slices) * slice_bytes;
    const int ordinal = core::Runtime::of_queue(q).ordinal();
    const core::BudgetGrant grant = core::PrefillVramBudget::for_device(ordinal).acquire(
        core::BudgetSlot::SplitKWorkspace, want_bytes, min_bytes, 256, &q);
    if (!grant.ok() || grant.bytes < min_bytes) return {};
    const int64_t ns = std::min<int64_t>(want_slices, static_cast<int64_t>(grant.bytes / slice_bytes));
    if (ns < 2) return {};
    return {static_cast<float*>(grant.ptr), ns};
}

sycl::event reduce_split_k(sycl::queue& q, const float* part, float* Y, int64_t ns, int64_t T, int64_t N, int64_t ldy,
                           bool accumulate) {
    if (N % 4 == 0 && ldy % 4 == 0 && (reinterpret_cast<uintptr_t>(part) & 15) == 0 &&
        (reinterpret_cast<uintptr_t>(Y) & 15) == 0) {
        const int64_t n4 = N / 4, ldy4 = ldy / 4;
        const auto* p4 = reinterpret_cast<const sycl::float4*>(part);
        auto* y4 = reinterpret_cast<sycl::float4*>(Y);
        return for_rows_cols(q, T, n4, [=](int64_t t, int64_t c4) {
            sycl::float4 v = p4[t * n4 + c4];
            for (int64_t s = 1; s < ns; ++s) v += p4[(s * T + t) * n4 + c4];
            if (accumulate) y4[t * ldy4 + c4] += v;
            else y4[t * ldy4 + c4] = v;
        });
    }
    return for_rows_cols(q, T, N, [=](int64_t t, int64_t n) {
        float v = part[t * N + n];
        for (int64_t s = 1; s < ns; ++s) v += part[(s * T + t) * N + n];
        Y[t * ldy + n] = accumulate ? Y[t * ldy + n] + v : v;
    });
}

sycl::event mma_gemm_kn(sycl::queue& q, const uint16_t* X, const uint16_t* W, int64_t ldw, float* Y, int64_t T,
                        int64_t N, int64_t K, int64_t ldy) {
    sycl::event e = shape(q, false) == 4 ? launch_kn<4>(q, X, W, ldw, Y, T, N, K, ldy)
                                         : launch_kn<3>(q, X, W, ldw, Y, T, N, K, ldy);
    mark_launched(q.get_device(), 4);
    return e;
}
}  // namespace strata::kernels::xe
