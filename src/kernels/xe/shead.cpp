// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-FileCopyrightText: 2026 the YASAKANI authors
// SPDX-License-Identifier: LGPL-3.0-or-later AND Apache-2.0
// XeStrata adapted the YASAKANI shortlist to score 512 candidates and return 16 on the GPU.
// src/kernels/xe/shead.cpp - see include/strata/kernels/shead.hpp.
#define STRATA_DEVICE_ARCH_TAG_TU xe_shead
#include "strata/kernels/shead.hpp"
#include "strata/kernels/draft_head.hpp"

#include "nv_mma.hpp"
#include "strata/core/per_device.hpp"
#include "strata/core/runtime.hpp"
#include "strata/kernels/device_arch_tag.hpp"
#include "strata/platform/env.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace strata::kernels {
namespace {

constexpr int kSheadRowChunk = 8;
constexpr int kSheadTokPerWg = 32;
constexpr int kHistBins = 2048;   // 11-bit order-preserving float radix histogram

// Maps IEEE-754 float (non-NaN; NaN was mapped to -INFINITY in Stage 2) to a monotonic uint32_t key.
inline uint32_t float_order_key(float x) {
    const uint32_t u = sycl::bit_cast<uint32_t>(x);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

struct SheadNvProbe {
    int* out;
    void operator()(sycl::nd_item<1> it) const {
        if (it.get_global_linear_id() == 0) {
#if STRATA_NV_MMA
            *out = 1;
#else
            *out = 0;
#endif
        }
    }
};

bool shead_nv_mma_ok(sycl::queue& q) {
    static core::PerDevice<bool> cache;
    return cache.get(q.get_device(), [&] {
        if (strata::env_auto("NO_XMX") == 1) return false;
        sycl::queue probe(q.get_context(), q.get_device(), sycl::property::queue::in_order{});
        int* flag = sycl::malloc_device<int>(1, probe);
        if (!flag) return false;
        probe.parallel_for(sycl::nd_range<1>(1, 1), SheadNvProbe{flag});
        int host = 0;
        probe.memcpy(&host, flag, sizeof(int)).wait_and_throw();
        sycl::free(flag, probe);
        return host == 1;
    });
}

#if STRATA_NV_MMA
inline uint32_t pack_h2_shead(float lo, float hi) {
    const sycl::vec<sycl::half, 2> h((sycl::half) lo, (sycl::half) hi);
    return sycl::bit_cast<uint32_t>(h);
}
inline uint32_t i8x2_to_h2_shead(uint32_t x) {
    const float v0 = (float) (int8_t) (x & 0xFFu);
    const float v1 = (float) (int8_t) ((x >> 8) & 0xFFu);
    return pack_h2_shead(v0, v1);
}
#endif

// Tensor-core Stage 2 (sm_80+ m16n8k16): 4 warps (128 threads) compute 64 tokens x up to 8 rows over rank (multiple
// of 64) using 16-byte coalesced loads of int8 `a` into a per-warp 16x80 padded SLM tile (100% sector utilization,
// zero WG barriers inside the K-loop, 9 KiB SLM total -> max occupancy & full DRAM bandwidth).
struct SheadStage2NvKernel {
    static constexpr int WARPS = 4;
    static constexpr int THREADS = WARPS * 32;
    static constexpr int SA_STRIDE = 80;                  // 64B tile + 16B pad -> 16B aligned & low bank conflict
    static constexpr int SA_WARP = 16 * SA_STRIDE;        // 1,280 B per warp (5 KiB total for 4 warps)
    const float* q;
    const int8_t* a;
    const float* as;
    float* score;
    int r0, nr, rank, vocab;
    sycl::local_accessor<sycl::half, 1> sq;
    sycl::local_accessor<int8_t, 1> sa;

    [[sycl::reqd_work_group_size(THREADS), sycl::reqd_sub_group_size(32)]]
    void operator()(sycl::nd_item<1> it) const {
#if !STRATA_NV_MMA
        (void) it;
#else
        using u32x4 = uint32_t __attribute__((ext_vector_type(4)));
        const auto sg = it.get_sub_group();
        const int lid = (int) it.get_local_id(0);
        const int warp = lid >> 5, lane = lid & 31;
        const int gi = lane >> 2, tig = lane & 3;
        sycl::half* sq_raw = sq.template get_multi_ptr<sycl::access::decorated::no>().get();
        int8_t* sa_warp = sa.template get_multi_ptr<sycl::access::decorated::no>().get() + (size_t) warp * SA_WARP;
        for (int i = lid; i < kSheadRowChunk * rank; i += THREADS) {
            const int ri = i / rank, k = i - ri * rank;
            sq_raw[i] = ri < nr ? (sycl::half) q[(size_t) (r0 + ri) * rank + k] : (sycl::half) 0.0f;
        }
        sycl::group_barrier(it.get_group());

        const int tok_base = ((int) it.get_group(0) * WARPS + warp) * 16;
        if (tok_base >= vocab) return;
        const int tok0 = tok_base + gi;
        const int tok1 = tok_base + gi + 8;

        float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const sycl::half* q_row = sq_raw + (size_t) gi * rank;
        const int ld_tok0 = tok_base + gi;
        const int ld_tok1 = tok_base + gi + 8;
        const bool ok0 = ld_tok0 < vocab;
        const bool ok1 = ld_tok1 < vocab;
        const int8_t* g0 = ok0 ? a + (size_t) ld_tok0 * rank : nullptr;
        const int8_t* g1 = ok1 ? a + (size_t) ld_tok1 * rank : nullptr;
        const int8_t* s0 = sa_warp + (size_t) gi * SA_STRIDE;
        const int8_t* s1 = sa_warp + (size_t) (gi + 8) * SA_STRIDE;
        for (int kt = 0; kt < rank; kt += 64) {
            // Coalesced 16-byte loads: 4 lanes x 16B = 64B contiguous per token (100% 32B sector utilization).
            *reinterpret_cast<u32x4*>(sa_warp + (size_t) gi * SA_STRIDE + (size_t) tig * 16) =
                ok0 ? *reinterpret_cast<const u32x4*>(g0 + kt + tig * 16) : u32x4{0u, 0u, 0u, 0u};
            *reinterpret_cast<u32x4*>(sa_warp + (size_t) (gi + 8) * SA_STRIDE + (size_t) tig * 16) =
                ok1 ? *reinterpret_cast<const u32x4*>(g1 + kt + tig * 16) : u32x4{0u, 0u, 0u, 0u};
            sycl::group_barrier(sg);
#pragma unroll
            for (int kp = 0; kp < 4; ++kp) {
                const int lo_off = kp * 16 + 2 * tig;
                const int hi_off = lo_off + 8;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(q_row + kt + lo_off);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(q_row + kt + hi_off);
                uint32_t af[4];
                af[0] = i8x2_to_h2_shead(*reinterpret_cast<const uint16_t*>(s0 + lo_off));
                af[2] = i8x2_to_h2_shead(*reinterpret_cast<const uint16_t*>(s0 + hi_off));
                af[1] = i8x2_to_h2_shead(*reinterpret_cast<const uint16_t*>(s1 + lo_off));
                af[3] = i8x2_to_h2_shead(*reinterpret_cast<const uint16_t*>(s1 + hi_off));
                xe::nv::mma_f16<false>(c, af, b0, b1);
            }
            sycl::group_barrier(sg);
        }

        const int re = 2 * tig, ro = re + 1;
        if (tok0 < vocab) {
            const float sc0 = as[tok0];
            if (re < nr) {
                const float v = c[0] * sc0;
                score[(size_t) (r0 + re) * vocab + tok0] = sycl::isnan(v) ? -INFINITY : v;
            }
            if (ro < nr) {
                const float v = c[1] * sc0;
                score[(size_t) (r0 + ro) * vocab + tok0] = sycl::isnan(v) ? -INFINITY : v;
            }
        }
        if (tok1 < vocab) {
            const float sc1 = as[tok1];
            if (re < nr) {
                const float v = c[2] * sc1;
                score[(size_t) (r0 + re) * vocab + tok1] = sycl::isnan(v) ? -INFINITY : v;
            }
            if (ro < nr) {
                const float v = c[3] * sc1;
                score[(size_t) (r0 + ro) * vocab + tok1] = sycl::isnan(v) ? -INFINITY : v;
            }
        }
#endif
    }
};

}  // namespace

void shead_top512(const float* h, const float* bt, const int8_t* a, const float* as, const int8_t* w,
                  const float* ws, int rows, int hidden, int rank, int vocab, float* q, float* score,
                  int32_t* candidates, float* exact, int32_t* sort_tmp, int32_t* top_id, float* top_value, void* stream) {
    if (!h || !bt || !a || !as || !w || !ws || !q || !score || !candidates || !exact || !top_id || !top_value ||
        !sort_tmp || !stream || rows < 1 || hidden < 1 || rank < 1 || vocab < 512)
        throw std::invalid_argument("shead: invalid buffers or shape");
    sycl::queue& qu = core::Runtime::get().stream(stream);
    constexpr int M = 512, TOP = 16;
    const auto device = qu.get_device();
    const size_t limit = std::min(device.get_info<sycl::info::device::max_work_group_size>(),
                                  device.get_info<sycl::info::device::max_work_item_sizes<2>>()[1]);
    int wg = 1;
    while ((size_t) wg * 2 <= limit && wg < 256) wg *= 2;

    // Stage 1: q[r][k] = dot(h[r], bt[k]).  Read bt[k] once across up to kSheadRowChunk rows (7x less bt traffic).
    for (int r0 = 0; r0 < rows; r0 += kSheadRowChunk) {
        const int nr = std::min(kSheadRowChunk, rows - r0);
        qu.parallel_for(sycl::nd_range<1>((size_t) rank * (size_t) wg, (size_t) wg), [=](sycl::nd_item<1> it) {
            const int k = (int) it.get_group(0), t = (int) it.get_local_id(0);
            const float* btk = bt + (size_t) k * hidden;
            float v[kSheadRowChunk] = {};
            if ((hidden % 4) == 0) {
                const auto* b4 = reinterpret_cast<const sycl::float4*>(btk);
                const int h4 = hidden >> 2;
                for (int j4 = t; j4 < h4; j4 += wg) {
                    const sycl::float4 bv = b4[j4];
#pragma unroll
                    for (int ri = 0; ri < kSheadRowChunk; ++ri)
                        if (ri < nr) {
                            const sycl::float4 hv =
                                reinterpret_cast<const sycl::float4*>(h + (size_t) (r0 + ri) * hidden)[j4];
                            float s = sycl::fma(hv.x(), bv.x(), v[ri]);
                            s = sycl::fma(hv.y(), bv.y(), s);
                            s = sycl::fma(hv.z(), bv.z(), s);
                            v[ri] = sycl::fma(hv.w(), bv.w(), s);
                        }
                }
            } else {
                for (int j = t; j < hidden; j += wg) {
                    const float bv = btk[j];
#pragma unroll
                    for (int ri = 0; ri < kSheadRowChunk; ++ri)
                        if (ri < nr) v[ri] = sycl::fma(h[(size_t) (r0 + ri) * hidden + j], bv, v[ri]);
                }
            }
#pragma unroll
            for (int ri = 0; ri < kSheadRowChunk; ++ri)
                if (ri < nr) {
                    const float s = sycl::reduce_over_group(it.get_group(), v[ri], sycl::plus<float>());
                    if (t == 0) q[(size_t) (r0 + ri) * rank + k] = s;
                }
        });
    }

    // Stage 2: score[r][token] = dot(q[r], a[token]) * as[token].
    // Keep q[chunk][rank] in SLM (one load + one barrier per WG) and assign one sub-group per token so each sub-group
    // reads a[token][0..rank-1] with 16-byte coalesced loads (128-bit transactions, 1 iteration per rank=512 on sg=32)
    // and reduces via sub-group shuffles with zero work-group barriers inside the token loop.
    const size_t local_mem = device.get_info<sycl::info::device::local_mem_size>();
    const int wg2 = std::min(wg, 128);
    const size_t nv_slm =
        (size_t) kSheadRowChunk * (size_t) rank * sizeof(sycl::half) + (size_t) SheadStage2NvKernel::WARPS * SheadStage2NvKernel::SA_WARP;
    if ((rank % 64) == 0 && nv_slm <= local_mem && limit >= SheadStage2NvKernel::THREADS && shead_nv_mma_ok(qu)) {
        const size_t tok_per_wg = (size_t) SheadStage2NvKernel::WARPS * 16;
        const size_t nwg = ((size_t) vocab + tok_per_wg - 1) / tok_per_wg;
        for (int r0 = 0; r0 < rows; r0 += kSheadRowChunk) {
            const int nr = std::min(kSheadRowChunk, rows - r0);
            qu.submit([&](sycl::handler& ch) {
                sycl::local_accessor<sycl::half, 1> sq(sycl::range<1>((size_t) kSheadRowChunk * (size_t) rank), ch);
                sycl::local_accessor<int8_t, 1> sa(
                    sycl::range<1>((size_t) SheadStage2NvKernel::WARPS * SheadStage2NvKernel::SA_WARP), ch);
                ch.parallel_for(
                    sycl::nd_range<1>(nwg * SheadStage2NvKernel::THREADS, SheadStage2NvKernel::THREADS),
                    SheadStage2NvKernel{q, a, as, score, r0, nr, rank, vocab, sq, sa});
            });
        }
    } else if ((size_t) kSheadRowChunk * (size_t) rank * sizeof(float) <= local_mem && wg2 >= 32) {
        const size_t nwg = ((size_t) vocab + kSheadTokPerWg - 1) / kSheadTokPerWg;
        for (int r0 = 0; r0 < rows; r0 += kSheadRowChunk) {
            const int nr = std::min(kSheadRowChunk, rows - r0);
            const size_t slm_elems = (size_t) nr * (size_t) rank;
            qu.submit([&](sycl::handler& ch) {
                sycl::local_accessor<float, 1> ql(sycl::range<1>(slm_elems), ch);
                ch.parallel_for(sycl::nd_range<1>(nwg * (size_t) wg2, (size_t) wg2), [=](sycl::nd_item<1> it) {
                    const int lid = (int) it.get_local_id(0);
                    const int tok0 = (int) it.get_group(0) * kSheadTokPerWg;
                    const int tok1 = sycl::min(vocab, tok0 + kSheadTokPerWg);
                    for (int i = lid; i < nr * rank; i += wg2)
                        ql[i] = q[(size_t) r0 * rank + i];
                    sycl::group_barrier(it.get_group());
                    const auto sg = it.get_sub_group();
                    const int sg_size = (int) sg.get_local_range()[0];
                    const int sg_lane = (int) sg.get_local_id()[0];
                    const int sg_id = (int) sg.get_group_id()[0];
                    const int n_sg = (int) sg.get_group_range()[0];
                    const bool vec16 = (rank % 16) == 0;
                    const bool vec4 = (rank % 4) == 0;
                    const int rank16 = rank >> 4;
                    const int rank4 = rank >> 2;
                    const float* ql_raw = ql.template get_multi_ptr<sycl::access::decorated::no>().get();
                    if (vec16 && rank16 == 16 && sg_size == 32) {
                        // Two tokens per 32-lane sub-group (16 lanes x 16B = 256B = full rank): 100% lane utilization.
                        using u32x4 = uint32_t __attribute__((ext_vector_type(4)));
                        const int half_id = sg_lane >> 4;
                        const int j16 = sg_lane & 15;
                        const int j4 = j16 << 2;
                        for (int tok = tok0 + sg_id * 2 + half_id; tok < tok1; tok += n_sg * 2) {
                            const u32x4 wv = reinterpret_cast<const u32x4*>(a + (size_t) tok * rank)[j16];
                            float af[16];
#pragma unroll
                            for (int k = 0; k < 4; ++k) {
                                const uint32_t w = wv[k];
                                af[4 * k + 0] = (float) (int8_t) (w & 0xFFu);
                                af[4 * k + 1] = (float) (int8_t) ((w >> 8) & 0xFFu);
                                af[4 * k + 2] = (float) (int8_t) ((w >> 16) & 0xFFu);
                                af[4 * k + 3] = (float) (int8_t) ((w >> 24) & 0xFFu);
                            }
                            const float sc = as[tok];
#pragma unroll
                            for (int ri = 0; ri < kSheadRowChunk; ++ri)
                                if (ri < nr) {
                                    const auto* q4 =
                                        reinterpret_cast<const sycl::float4*>(ql_raw + (size_t) ri * (size_t) rank) + j4;
                                    float s = 0.0f;
#pragma unroll
                                    for (int k = 0; k < 4; ++k) {
                                        const sycl::float4 qv = q4[k];
                                        s = sycl::fma(qv.x(), af[4 * k + 0], s);
                                        s = sycl::fma(qv.y(), af[4 * k + 1], s);
                                        s = sycl::fma(qv.z(), af[4 * k + 2], s);
                                        s = sycl::fma(qv.w(), af[4 * k + 3], s);
                                    }
                                    s += sycl::permute_group_by_xor(sg, s, 8);
                                    s += sycl::permute_group_by_xor(sg, s, 4);
                                    s += sycl::permute_group_by_xor(sg, s, 2);
                                    s += sycl::permute_group_by_xor(sg, s, 1);
                                    if (j16 == 0) {
                                        const float val = s * sc;
                                        score[(size_t) (r0 + ri) * vocab + tok] = sycl::isnan(val) ? -INFINITY : val;
                                    }
                                }
                        }
                    } else {
                        for (int tok = tok0 + sg_id; tok < tok1; tok += n_sg) {
                            const int8_t* at = a + (size_t) tok * rank;
                            float v[kSheadRowChunk] = {};
                            if (vec16) {
                                using u32x4 = uint32_t __attribute__((ext_vector_type(4)));
                                const auto* at16 = reinterpret_cast<const u32x4*>(at);
                                for (int j16 = sg_lane; j16 < rank16; j16 += sg_size) {
                                    const u32x4 wv = at16[j16];
                                    float af[16];
#pragma unroll
                                    for (int k = 0; k < 4; ++k) {
                                        const uint32_t w = wv[k];
                                        af[4 * k + 0] = (float) (int8_t) (w & 0xFFu);
                                        af[4 * k + 1] = (float) (int8_t) ((w >> 8) & 0xFFu);
                                        af[4 * k + 2] = (float) (int8_t) ((w >> 16) & 0xFFu);
                                        af[4 * k + 3] = (float) (int8_t) ((w >> 24) & 0xFFu);
                                    }
                                    const int j4 = j16 << 2;
#pragma unroll
                                    for (int ri = 0; ri < kSheadRowChunk; ++ri)
                                        if (ri < nr) {
                                            const auto* q4 =
                                        reinterpret_cast<const sycl::float4*>(ql_raw + (size_t) ri * (size_t) rank) + j4;
                                            float s = v[ri];
#pragma unroll
                                            for (int k = 0; k < 4; ++k) {
                                                const sycl::float4 qv = q4[k];
                                                s = sycl::fma(qv.x(), af[4 * k + 0], s);
                                                s = sycl::fma(qv.y(), af[4 * k + 1], s);
                                                s = sycl::fma(qv.z(), af[4 * k + 2], s);
                                                s = sycl::fma(qv.w(), af[4 * k + 3], s);
                                            }
                                            v[ri] = s;
                                        }
                                }
                            } else if (vec4) {
                                const auto* at4 = reinterpret_cast<const sycl::vec<int8_t, 4>*>(at);
                                for (int j4 = sg_lane; j4 < rank4; j4 += sg_size) {
                                    const sycl::vec<int8_t, 4> av = at4[j4];
                                    const float a0 = (float) av[0], a1 = (float) av[1], a2 = (float) av[2], a3 = (float) av[3];
                                    const int j = j4 << 2;
#pragma unroll
                                    for (int ri = 0; ri < kSheadRowChunk; ++ri)
                                        if (ri < nr) {
                                            const int qo = ri * rank + j;
                                            float s = sycl::fma(ql[qo], a0, v[ri]);
                                            s = sycl::fma(ql[qo + 1], a1, s);
                                            s = sycl::fma(ql[qo + 2], a2, s);
                                            v[ri] = sycl::fma(ql[qo + 3], a3, s);
                                        }
                                }
                            } else {
                                for (int j = sg_lane; j < rank; j += sg_size) {
                                    const float av = (float) at[j];
#pragma unroll
                                    for (int ri = 0; ri < kSheadRowChunk; ++ri)
                                        if (ri < nr) v[ri] = sycl::fma(ql[ri * rank + j], av, v[ri]);
                                }
                            }
                            const float sc = as[tok];
#pragma unroll
                            for (int ri = 0; ri < kSheadRowChunk; ++ri)
                                if (ri < nr) {
                                    const float s = sycl::reduce_over_group(sg, v[ri], sycl::plus<float>());
                                    if (sg_lane == 0) {
                                        const float val = s * sc;
                                        score[(size_t) (r0 + ri) * vocab + tok] = sycl::isnan(val) ? -INFINITY : val;
                                    }
                                }
                        }
                    }
                });
            });
        }
    } else {
        qu.parallel_for(sycl::nd_range<2>({(size_t) rows, (size_t) vocab * wg}, {1, (size_t) wg}), [=](sycl::nd_item<2> it) {
            const int r = (int) it.get_group(0), token = (int) it.get_group(1), t = (int) it.get_local_id(1);
            float v = 0;
            for (int j = t; j < rank; j += wg) v += q[(size_t) r * rank + j] * (float) a[(size_t) token * rank + j];
            v = sycl::reduce_over_group(it.get_group(), v, sycl::plus<float>());
            if (t == 0) {
                const float value = v * as[token];
                score[(size_t) r * vocab + token] = sycl::isnan(value) ? -INFINITY : value;
            }
        });
    }

    // Stage 3: Exact vocabulary top-512 across all rows (same score desc / lower-ID tie rule as draft_head::topk).
    // For large vocabularies (>= 8192) on devices with 256-wide WGs and >= 8 KiB SLM, run a batched 4-launch
    // 11-bit radix-histogram selection across all rows in parallel (4 launches vs rows * 9 merge launches).
    const size_t scratch_bytes = topk_scratch_bytes(vocab, M);
    const size_t scratch_u32 = scratch_bytes / sizeof(uint32_t);
    const size_t hdr_u32 = (size_t) kHistBins + 4;
    const bool use_radix = vocab >= 8192 && wg >= 256 && local_mem >= 20480 &&
                           scratch_u32 >= hdr_u32 + 2048;
    if (use_radix) {
        auto* tmp_u32 = reinterpret_cast<uint32_t*>(sort_tmp);
        const int cap_eq = (int) std::min<size_t>(scratch_u32 - hdr_u32, (size_t) vocab);
        constexpr int kScanWg = 256;
        const int n_blocks = std::min(64, (vocab + kScanWg * 4 - 1) / (kScanWg * 4));
        // 3a. Zero per-row histogram + metadata (rows * 2052 u32s)
        qu.parallel_for(sycl::nd_range<2>({(size_t) rows, ((hdr_u32 + 255) / 256) * 256}, {1, 256}),
                        [=](sycl::nd_item<2> it) {
                            const int r = (int) it.get_group(0), i = (int) it.get_global_id(1);
                            if ((size_t) i < hdr_u32) tmp_u32[(size_t) r * scratch_u32 + (size_t) i] = 0u;
                        });
        // 3b. Per-row 11-bit histogram with private SLM accumulation
        qu.submit([&](sycl::handler& ch) {
            sycl::local_accessor<uint32_t, 1> lhist(sycl::range<1>(kHistBins), ch);
            ch.parallel_for(sycl::nd_range<2>({(size_t) rows, (size_t) n_blocks * kScanWg}, {1, kScanWg}),
                            [=](sycl::nd_item<2> it) {
                                const int r = (int) it.get_group(0), blk = (int) it.get_group(1);
                                const int lid = (int) it.get_local_id(1);
                                for (int i = lid; i < kHistBins; i += kScanWg) lhist[i] = 0u;
                                sycl::group_barrier(it.get_group());
                                const float* sr = score + (size_t) r * vocab;
                                const int stride = n_blocks * kScanWg;
                                for (int tok = blk * kScanWg + lid; tok < vocab; tok += stride) {
                                    const uint32_t bin = float_order_key(sr[tok]) >> 21;
                                    sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                                     sycl::access::address_space::local_space>(lhist[bin])
                                        .fetch_add(1u);
                                }
                                sycl::group_barrier(it.get_group());
                                uint32_t* ghist = tmp_u32 + (size_t) r * scratch_u32;
                                for (int i = lid; i < kHistBins; i += kScanWg) {
                                    const uint32_t c = lhist[i];
                                    if (c != 0u) {
                                        sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                                         sycl::access::address_space::global_space>(ghist[i])
                                            .fetch_add(c);
                                    }
                                }
                            });
        });
        // 3c. Find threshold bin b1 per row (1 WG/row)
        qu.submit([&](sycl::handler& ch) {
            sycl::local_accessor<uint32_t, 1> sh(sycl::range<1>(kHistBins), ch);
            ch.parallel_for(sycl::nd_range<1>((size_t) rows * 256, 256), [=](sycl::nd_item<1> it) {
                const int r = (int) it.get_group(0), lid = (int) it.get_local_id(0);
                uint32_t* ghist = tmp_u32 + (size_t) r * scratch_u32;
                for (int i = lid; i < kHistBins; i += 256) sh[i] = ghist[i];
                sycl::group_barrier(it.get_group());
                if (lid == 0) {
                    uint32_t sum = 0u;
                    uint32_t b1 = 0u;
                    for (int b = kHistBins - 1; b >= 0; --b) {
                        sum += sh[b];
                        if (sum >= (uint32_t) M) {
                            b1 = (uint32_t) b;
                            break;
                        }
                    }
                    ghist[kHistBins + 0] = b1;
                    ghist[kHistBins + 1] = 0u;   // strict count (> b1)
                    ghist[kHistBins + 2] = 0u;   // boundary count (== b1)
                    ghist[kHistBins + 3] = 0u;
                }
            });
        });
        // 3d. Collect strict (> b1) directly into candidates[r] and boundary (== b1) into eq_ids
        qu.parallel_for(sycl::nd_range<2>({(size_t) rows, (size_t) n_blocks * kScanWg}, {1, kScanWg}),
                        [=](sycl::nd_item<2> it) {
                            const int r = (int) it.get_group(0), blk = (int) it.get_group(1);
                            const int lid = (int) it.get_local_id(1);
                            uint32_t* ghist = tmp_u32 + (size_t) r * scratch_u32;
                            const uint32_t b1 = ghist[kHistBins + 0];
                            int32_t* cand_r = candidates + (size_t) r * M;
                            int32_t* eq_ids = reinterpret_cast<int32_t*>(ghist + hdr_u32);
                            const float* sr = score + (size_t) r * vocab;
                            const int stride = n_blocks * kScanWg;
                            for (int tok = blk * kScanWg + lid; tok < vocab; tok += stride) {
                                const uint32_t bin = float_order_key(sr[tok]) >> 21;
                                if (bin > b1) {
                                    const uint32_t p =
                                        sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                                         sycl::access::address_space::global_space>(ghist[kHistBins + 1])
                                            .fetch_add(1u);
                                    if (p < (uint32_t) M) cand_r[p] = tok;
                                } else if (bin == b1) {
                                    const uint32_t p =
                                        sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                                         sycl::access::address_space::global_space>(ghist[kHistBins + 2])
                                            .fetch_add(1u);
                                    if (p < (uint32_t) cap_eq) eq_ids[p] = tok;
                                }
                            }
                        });
        // 3e. Finish boundary bin per row with a second 11-bit radix pass when raw_eq > kSortCap (22-bit total
        // precision -> tiny final tie bucket sorted in SLM bitonic sort; exact score desc, id asc tie-breaking).
        qu.submit([&](sycl::handler& ch) {
            constexpr int kSortCap = 1024;
            sycl::local_accessor<float, 1> sv(sycl::range<1>(kSortCap), ch);
            sycl::local_accessor<int32_t, 1> si(sycl::range<1>(kSortCap), ch);
            sycl::local_accessor<uint32_t, 1> sh2(sycl::range<1>(kHistBins), ch);
            sycl::local_accessor<uint32_t, 1> smeta(sycl::range<1>(4), ch);
            ch.parallel_for(sycl::nd_range<1>((size_t) rows * 256, 256), [=](sycl::nd_item<1> it) {
                const int r = (int) it.get_group(0), lid = (int) it.get_local_id(0);
                const auto grp = it.get_group();
                uint32_t* ghist = tmp_u32 + (size_t) r * scratch_u32;
                const int have = (int) sycl::min(ghist[kHistBins + 1], (uint32_t) M);
                int need = M - have;
                if (need <= 0) return;
                const uint32_t b1 = ghist[kHistBins + 0];
                const uint32_t raw_eq = ghist[kHistBins + 2];
                const int32_t* eq_ids = reinterpret_cast<const int32_t*>(ghist + hdr_u32);
                const float* sr = score + (size_t) r * vocab;
                int32_t* dst = candidates + (size_t) r * M + have;

                auto bitonic_write = [&](int n_items, int out_need, int32_t* out_dst) {
                    for (int i = lid; i < kSortCap; i += 256) {
                        if (i >= n_items) {
                            si[i] = INT32_MAX;
                            sv[i] = -INFINITY;
                        }
                    }
                    sycl::group_barrier(grp);
                    for (int span = 2; span <= kSortCap; span <<= 1) {
                        for (int stride = span >> 1; stride > 0; stride >>= 1) {
                            for (int i = lid; i < kSortCap; i += 256) {
                                const int j = i ^ stride;
                                if (j <= i) continue;
                                const float vi = sv[i], vj = sv[j];
                                const int32_t ii = si[i], jj = si[j];
                                const bool jb = vj > vi || (vj == vi && jj < ii);
                                const bool ib = vi > vj || (vi == vj && ii < jj);
                                if (((i & span) == 0 && jb) || ((i & span) != 0 && ib)) {
                                    sv[i] = vj; sv[j] = vi;
                                    si[i] = jj; si[j] = ii;
                                }
                            }
                            sycl::group_barrier(grp);
                        }
                    }
                    for (int i = lid; i < out_need; i += 256) out_dst[i] = si[i];
                };

                if (raw_eq <= (uint32_t) kSortCap) {
                    const int n_eq = (int) raw_eq;
                    for (int i = lid; i < n_eq; i += 256) {
                        const int32_t id = eq_ids[i];
                        si[i] = id;
                        sv[i] = sr[id];
                    }
                    bitonic_write(n_eq, need, dst);
                    return;
                }

                // Second 11-bit radix pass over bits [20:10] within boundary bin b1 (zero extra launches).
                const bool full_scan = raw_eq > (uint32_t) cap_eq;
                const int n_scan = full_scan ? vocab : (int) raw_eq;
                for (int i = lid; i < kHistBins; i += 256) sh2[i] = 0u;
                sycl::group_barrier(grp);
                for (int i = lid; i < n_scan; i += 256) {
                    const int32_t id = full_scan ? i : eq_ids[i];
                    const uint32_t key = float_order_key(sr[id]);
                    if (full_scan && (key >> 21) != b1) continue;
                    const uint32_t bin2 = (key >> 10) & 0x7FFu;
                    sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                     sycl::access::address_space::local_space>(sh2[bin2])
                        .fetch_add(1u);
                }
                sycl::group_barrier(grp);
                if (lid == 0) {
                    uint32_t sum = 0u, b2 = 0u;
                    for (int b = kHistBins - 1; b >= 0; --b) {
                        sum += sh2[b];
                        if (sum >= (uint32_t) need) {
                            b2 = (uint32_t) b;
                            break;
                        }
                    }
                    smeta[0] = b2;
                    smeta[1] = 0u;   // strict (> b2)
                    smeta[2] = 0u;   // boundary (== b2)
                }
                sycl::group_barrier(grp);
                const uint32_t b2 = smeta[0];
                for (int i = lid; i < n_scan; i += 256) {
                    const int32_t id = full_scan ? i : eq_ids[i];
                    const float v = sr[id];
                    const uint32_t key = float_order_key(v);
                    if (full_scan && (key >> 21) != b1) continue;
                    const uint32_t bin2 = (key >> 10) & 0x7FFu;
                    if (bin2 > b2) {
                        const uint32_t p =
                            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                             sycl::access::address_space::local_space>(smeta[1])
                                .fetch_add(1u);
                        if (p < (uint32_t) need) dst[p] = id;
                    } else if (bin2 == b2) {
                        const uint32_t p =
                            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                             sycl::access::address_space::local_space>(smeta[2])
                                .fetch_add(1u);
                        if (p < (uint32_t) kSortCap) {
                            si[p] = id;
                            sv[p] = v;
                        }
                    }
                }
                sycl::group_barrier(grp);
                const int have2 = (int) sycl::min(smeta[1], (uint32_t) need);
                const int need2 = need - have2;
                if (need2 <= 0) return;
                const uint32_t raw_eq2 = smeta[2];
                if (raw_eq2 <= (uint32_t) kSortCap) {
                    bitonic_write((int) raw_eq2, need2, dst + have2);
                    return;
                }
                // Pathological tie (> 1024 tokens in one 22-bit bucket): exact iterative selection
                float prev_v = INFINITY;
                int32_t prev_id = -1;
                for (int k = 0; k < need2; ++k) {
                    float best_v = -INFINITY;
                    int32_t best_id = INT32_MAX;
                    for (int i = lid; i < n_scan; i += 256) {
                        const int32_t id = full_scan ? i : eq_ids[i];
                        const float v = sr[id];
                        const uint32_t key = float_order_key(v);
                        if (full_scan && (key >> 21) != b1) continue;
                        if (((key >> 10) & 0x7FFu) != b2) continue;
                        if (v > prev_v || (v == prev_v && id <= prev_id)) continue;
                        if (v > best_v || (v == best_v && id < best_id)) {
                            best_v = v;
                            best_id = id;
                        }
                    }
                    const float top_v = sycl::reduce_over_group(grp, best_v, sycl::maximum<float>());
                    const int32_t top_id_w = sycl::reduce_over_group(
                        grp, best_v == top_v ? best_id : INT32_MAX, sycl::minimum<int32_t>());
                    if (lid == 0) dst[have2 + k] = top_id_w;
                    prev_v = top_v;
                    prev_id = top_id_w;
                }
            });
        });
    } else {
        for (int r = 0; r < rows; ++r)
            topk(score + (size_t) r * vocab, vocab, M, candidates + (size_t) r * M,
                 reinterpret_cast<uint8_t*>(sort_tmp) + (size_t) r * scratch_bytes, stream);
    }

    // Stage 4: Exact int8 rescoring of the 512 shortlisted candidates per row (64-wide WG for 100% lane utilization
    // on hidden=5120 -> 320 x 16-byte chunks = 5 full iterations with zero tail waste).
    const int wg4 = ((hidden % 16) == 0 && limit >= 64) ? 64 : wg;
    qu.parallel_for(sycl::nd_range<2>({(size_t) rows, (size_t) M * wg4}, {1, (size_t) wg4}), [=](sycl::nd_item<2> it) {
        const int r = (int) it.get_group(0), k = (int) it.get_group(1), t = (int) it.get_local_id(1);
        const int id = candidates[(size_t) r * M + k];
        const float* hr = h + (size_t) r * hidden;
        const int8_t* wid = w + (size_t) id * hidden;
        float v = 0;
        if ((hidden % 16) == 0) {
            using u32x4 = uint32_t __attribute__((ext_vector_type(4)));
            const auto* w16 = reinterpret_cast<const u32x4*>(wid);
            const auto* h4 = reinterpret_cast<const sycl::float4*>(hr);
            const int n16 = hidden >> 4;
            for (int j16 = t; j16 < n16; j16 += wg4) {
                const u32x4 wv = w16[j16];
                const int j4 = j16 << 2;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const uint32_t word = wv[c];
                    const sycl::float4 hv = h4[j4 + c];
                    v = sycl::fma(hv.x(), (float) (int8_t) (word & 0xFFu), v);
                    v = sycl::fma(hv.y(), (float) (int8_t) ((word >> 8) & 0xFFu), v);
                    v = sycl::fma(hv.z(), (float) (int8_t) ((word >> 16) & 0xFFu), v);
                    v = sycl::fma(hv.w(), (float) (int8_t) ((word >> 24) & 0xFFu), v);
                }
            }
        } else if ((hidden % 4) == 0) {
            const auto* w4 = reinterpret_cast<const sycl::vec<int8_t, 4>*>(wid);
            const int h4 = hidden >> 2;
            for (int j4 = t; j4 < h4; j4 += wg4) {
                const sycl::vec<int8_t, 4> wv = w4[j4];
                const int j = j4 << 2;
                v = sycl::fma(hr[j], (float) wv[0], v);
                v = sycl::fma(hr[j + 1], (float) wv[1], v);
                v = sycl::fma(hr[j + 2], (float) wv[2], v);
                v = sycl::fma(hr[j + 3], (float) wv[3], v);
            }
        } else {
            for (int j = t; j < hidden; j += wg4) v = sycl::fma(hr[j], (float) wid[j], v);
        }
        v = sycl::reduce_over_group(it.get_group(), v, sycl::plus<float>());
        if (t == 0) {
            const float value = v * ws[id];
            exact[(size_t) r * M + k] = sycl::isnan(value) ? -INFINITY : value;
        }
    });

    // Stage 5: Final top-16 across all rows in a single batched launch with exact mapped token-ID tie-breaking.
    if (wg >= 256) {
        qu.parallel_for(sycl::nd_range<1>((size_t) rows * 256, 256), [=](sycl::nd_item<1> it) {
            const int r = (int) it.get_group(0), t = (int) it.get_local_id(0);
            const auto grp = it.get_group();
            const float* ex = exact + (size_t) r * M;
            const int32_t* cid = candidates + (size_t) r * M;
            float v0 = ex[t], v1 = ex[t + 256];
            int32_t id0 = cid[t], id1 = cid[t + 256];
            for (int j = 0; j < TOP; ++j) {
                float best_v = -INFINITY;
                int32_t best_id = INT32_MAX;
                if (id0 >= 0) { best_v = v0; best_id = id0; }
                if (id1 >= 0 && (best_id == INT32_MAX || v1 > best_v || (v1 == best_v && id1 < best_id))) {
                    best_v = v1;
                    best_id = id1;
                }
                const float top_v = sycl::reduce_over_group(grp, best_v, sycl::maximum<float>());
                const int32_t win = sycl::reduce_over_group(grp, best_id != INT32_MAX && best_v == top_v ? best_id : INT32_MAX,
                                                            sycl::minimum<int32_t>());
                if (t == 0) {
                    top_id[(size_t) r * TOP + j] = win == INT32_MAX ? -1 : win;
                    top_value[(size_t) r * TOP + j] = win == INT32_MAX ? -INFINITY : top_v;
                }
                if (id0 == win) id0 = -1;
                else if (id1 == win) id1 = -1;
            }
        });
    } else {
        for (int r = 0; r < rows; ++r)
            topk_mapped(exact + (size_t) r * M, candidates + (size_t) r * M, M, TOP, top_id + (size_t) r * TOP,
                        top_value + (size_t) r * TOP, reinterpret_cast<uint8_t*>(sort_tmp) + (size_t) r * scratch_bytes,
                        stream);
    }
}

}  // namespace strata::kernels
