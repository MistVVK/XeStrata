// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 ruc1j
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/kernels/xe/flash_attn.cpp - see include/strata/kernels/flash_attn.hpp.
//
// Four forms behind the one entry, by the work and the GPU: the row form (Kernel, below: Intel's XMX and NVIDIA's
// tensor cores; many rows share the keys), its RDNA form (WmmaKernel: RDNA3's and RDNA4's WMMA, the layout of their
// accumulators known), its FMA form (FmaKernel: no matrix engines), and the selection form (namespace sel:
// Qwen3.8-Flash-Next's QSA, each query its own cells).
//
// The row form.  A sub-group takes TM rows (query, head) and walks their keys in chunks of CH:
//   * S = Q . K^T on the matrix engines (Q's tiles in registers), stored to local memory row-major: the
//     accumulators' layout is the vendor's, local memory's is ours;
//   * the online softmax of each row there, L lanes a row, writing the chunk's probabilities P as FP16; a row's
//     reference (its largest score) moves only when a score passes it by more than TAU, as FlashAttention-3 does, so
//     most chunks leave the output alone, and when one moves the output's tiles go through local memory to be scaled;
//   * O += P . V on the matrix engines, the output kept in the accumulators.
// Two ways to the keys.  In place (F < 0): a sub-group takes TM queries of one head on its own, K's and V's tiles
// read from global memory (the caches share them between the sub-groups of a work-group, which take neighbouring
// rows of the same head): a chunk's keys are CH rows at one stride, the dense layout's or a page's.  Gathered (F a
// PoolFormat): a work-group takes rows (query, head) of one KV head, its queries' G heads together, and copies each
// chunk's K and V into its local memory as FP16 from the pools' cells (any page size, INT8 or Q4_0 codes decoded on
// the way), every sub-group reading them there.
#include "strata/kernels/flash_attn.hpp"
#include "xe_shuffle.hpp"
#include "strata/prefill/act_contract.hpp"

#include "strata/core/graph.hpp"
#include "strata/core/per_device.hpp"
#include "strata/core/runtime.hpp"
#include "strata/core/timed_choice.hpp"
#include "strata/core/tune_cache.hpp"
#include "attn_parts.hpp"
#include "hadamard_device.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/f16_gpu.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/kv_tcq.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/xmx_gemm.hpp"
#include "mma_gemm.hpp"
#include "amd_wmma.hpp"
#include "qsa_prompt_attn_esimd.hpp"
#include "nv_mma.hpp"
#include "flash_attn_i4r.hpp"
#include "device_target.hpp"
#define STRATA_DEVICE_ARCH_TAG_TU xe_flash_attn
#include "strata/kernels/device_arch_tag.hpp"
#include "strata/platform/env.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <map>
#include <tuple>
#include <string>
#include <unordered_map>

namespace strata::kernels {

namespace {

namespace mx = sycl::ext::oneapi::experimental::matrix;
namespace syclex = sycl::ext::oneapi::experimental;
using namespace xe::attn;

// P: the tiles; D: head_dim; F32: FP32 output, else FP16; F: as above; T: in place, the output scaled a tile at a time
template<int P, int D, bool F32, int F, bool T = false>
struct Kernel {
    using Ops = typename Path<P>::Ops;
    static constexpr bool GATHER = F >= 0;
    // keys a chunk: 64; gathered heads of 256, 32 (K's and V's chunk in local memory: 33 KiB)
    static constexpr int CH = GATHER && D > 128 ? 32 : 64;
    static constexpr int TM = Ops::TM, TN = Ops::TN, TK = Ops::TK, SG = Ops::SG;
    static constexpr int L = SG / TM;              // lanes a row in the softmax
    static constexpr int CW = CH / L;              // a lane's scores: contiguous columns of its row
    static constexpr int NT = D / TN;              // the output's column tiles
    static constexpr int SLD = CH + 4, PLD = CH + 8;   // S's and P's row strides in local memory: rows apart in banks
    static constexpr int KLD = D + 8;              // a gathered key's row (halves; 16-byte aligned rows)
    // S [TM][SLD] FP32, which also holds Q as FP16 at the start and the output when it is scaled: in place all of it
    // [TM][D], or with T a tile [TM][TN] at a time, gathered a tile at a time (the room goes to the work-group's K and
    // V).  Neither is faster everywhere: the RTX 4070's image attention (32 heads of 4096 rows) ran 10.2 ms whole and
    // 13.4 a tile at a time, while the B70's less local memory a sub-group, more work-groups a core, ran Qwen-Image-2.1's
    // training attention in 0.76 of the time (2026-11-09); in_place_tiles times the two
    static constexpr bool WHOLE = !GATHER && !T;
    static constexpr int SREG = std::max(TM * SLD, WHOLE ? TM * D : TM * D / 2);
    static_assert(SG % TM == 0 && CW % 8 == 0, "the softmax's rows split evenly over the lanes, 8 columns at a time");
    // local memory a sub-group takes: S, P, a row's m and l; a work-group's gathered K and V
    static constexpr size_t SG_BYTES = (size_t) SREG * 4 + (size_t) TM * PLD * 2 + (size_t) 2 * TM * 4;
    static constexpr size_t WG_BYTES = GATHER ? (size_t) 2 * CH * KLD * 2 : 0;

    FlashAttnArgs a;
    int64_t row0;   // the first row: a query (in place, a multiple of TM), or a (query, head) row (gathered)
    int64_t row_hi; // the rows past it are not asked (gathered: (query, head) rows)
    sycl::local_accessor<sycl::half, 1> ps;      // per sub-group P [TM][PLD]
    sycl::local_accessor<float, 1> st;           // per sub-group S [TM][SLD]
    sycl::local_accessor<float, 1> rows;         // per sub-group m and l [2][TM]
    sycl::local_accessor<sycl::half, 1> kv;      // gathered: K [CH][KLD], V [CH][KLD]

    // Xe2's instance takes the large register file: the output's accumulator tiles and Q's operand tiles
    auto get(syclex::properties_tag) const {
        if constexpr (P == 0)
            return syclex::properties{sycl::ext::intel::experimental::grf_size<256>,
                                      syclex::sub_group_size<STRATA_SUB_GROUP(SG)>};
        else
            return syclex::properties{syclex::sub_group_size<STRATA_SUB_GROUP(SG)>};
    }

    // in place: the chunk of keys from j on of KV head g, its first row (the rows' stride `ld`)
    const uint16_t* chunk(const uint16_t* base, int64_t j, int64_t g) const {
        if (a.page_table == nullptr) return base + j * a.kv_ld + g * D;
        const int64_t page = a.page_table[j / a.page_size];
        return base + ((page * a.n_kv + g) * a.page_size + j % a.page_size) * D;
    }
    // the keys row `t` sees (0 past the rows)
    int64_t lim_of(int64_t t) const {
        return t >= a.rows ? 0 : t < a.n_causal ? (a.key_lim ? (int64_t) a.key_lim[t] : a.pos0 + t + 1) : a.keys;
    }
    // the first key row `t` sees: a sliding window's (pos0 + t + 1 - window) for a causal row, else 0
    int64_t from_of(int64_t t) const {
        const int64_t f = a.window > 0 && t < a.n_causal ? a.pos0 + t + 1 - a.window : 0;
        return f > 0 ? f : 0;
    }

    // gathered: cells c0 .. c0 + CH - 1 of KV head g into the work-group's K and V as FP16 (zero from `end` on)
    void gather(sycl::nd_item<2> it, int64_t c0, int64_t end, int64_t g, sycl::half* K, sycl::half* V) const {
        const QsaAttnPools& p = a.pools;
        const int ps_ = (int) a.page_size;
        auto cell_row = [&](int64_t c) { return ((int64_t) p.page_table[c / ps_] * a.n_kv + g) * ps_ + c % ps_; };
        const int t = (int) it.get_local_linear_id(), nt = (int) it.get_local_range(1);
        if constexpr (F == kFmtF16 || F == kFmtI8 || F == kFmtI4r) {
            for (int i = t; i < CH * D / 8; i += nt) {   // 8 values a work-item
                const int j = i / (D / 8), dd = (i - j * (D / 8)) * 8;
                const int64_t c = c0 + j;
                h8 kk(0), vv(0);
                if (c < end) {
                    const int64_t row = cell_row(c);
                    if constexpr (F == kFmtF16) {
                        kk = *reinterpret_cast<const h8*>(p.k_pool + row * D + dd);
                        vv = *reinterpret_cast<const h8*>(p.v_pool + row * D + dd);
                    } else if constexpr (F == kFmtI4r) {
                        kk = i4r_or_sink_row8<D>(p.k_i4r, p.i4r_bits, p.k_sink, c, g, a.n_kv, row, dd,
                                                 p.kv_sink_tokens, false);
                        vv = i4r_or_sink_row8<D>(p.v_i4r, p.i4r_bits, p.v_sink, c, g, a.n_kv, row, dd,
                                                 p.kv_sink_tokens, true);
                    } else {
                        kk = i8_row8<D>(p.k_q, p.k_scale, row, dd);
                        vv = i8_row8<D>(p.v_q, p.v_scale, row, dd);
                    }
                }
                *reinterpret_cast<h8*>(K + (size_t) j * KLD + dd) = kk;
                *reinterpret_cast<h8*>(V + (size_t) j * KLD + dd) = vv;
            }
        } else {   // Q4_0's planes a block of 32 values a work-item; K8V4's INT8 K 8 at a time
            constexpr int NB = D / QK4_0;
            for (int i = t; i < CH * NB; i += nt) {
                const int j = i / NB, b = i - j * NB;
                const int64_t c = c0 + j;
                sycl::half* dk = K + (size_t) j * KLD + (size_t) b * QK4_0;
                sycl::half* dv = V + (size_t) j * KLD + (size_t) b * QK4_0;
                if (c < end) {
                    const int64_t row = cell_row(c);
                    q4_block32<D>(p.v_q4, row, b, dv);
                    if constexpr (F == kFmtQ4) {
                        q4_block32<D>(p.k_q4, row, b, dk);
                    } else {
                        #pragma unroll
                        for (int k = 0; k < 4; ++k)
                            *reinterpret_cast<h8*>(dk + (size_t) k * 8) = i8_row8<D>(p.k_q, p.k_scale, row,
                                                                                     b * QK4_0 + k * 8);
                    }
                } else {
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        *reinterpret_cast<h8*>(dk + (size_t) k * 8) = h8(0);
                        *reinterpret_cast<h8*>(dv + (size_t) k * 8) = h8(0);
                    }
                }
            }
        }
    }

    void operator()(sycl::nd_item<2> it) const {
#if defined(__SYCL_DEVICE_ONLY__)
        if constexpr (!built(P)) {
            return;   // another GPU's instance: never launched on this target
        } else {
        constexpr float TAU = 8.0f;   // a row's reference moves only when a score passes it by more: p <= e^8
        sycl::sub_group sg = it.get_sub_group();
        const int g = (int) sg.get_group_linear_id(), lane = (int) sg.get_local_linear_id();
        const int nsg = (int) (it.get_local_range(1) / SG);
        const int64_t grp0 = (int64_t) it.get_group(0);   // in place: the query head; gathered: the KV head
        const int64_t G = a.n_head / a.n_kv;
        // LPT causal scheduling: launch longest tail query tiles first so short prefix tiles fill the final wave.
        const int64_t tile_m = a.n_causal > 0
                                   ? (int64_t) (it.get_group_range(1) - 1 - it.get_group(1))
                                   : (int64_t) it.get_group(1);
        const int64_t wg0 = row0 + tile_m * nsg * TM, my0 = wg0 + (int64_t) g * TM;
        const bool active = my0 < row_hi;
        if (!GATHER && !active) return;   // (gathered, the sub-group takes part in the work-group's copies)
        const int64_t kvh = GATHER ? grp0 : grp0 / G;
        // row i of the tile: its query and head
        auto query_of = [&](int64_t row) { return GATHER ? row / G : row; };
        auto head_of = [&](int64_t row) { return GATHER ? grp0 * G + row % G : grp0; };
        const size_t ld = GATHER || a.page_table != nullptr ? (size_t) D : (size_t) a.kv_ld;
        const size_t soff = (size_t) g * SREG, poff = (size_t) g * TM * PLD, roff = (size_t) g * 2 * TM;
        sycl::half* K = nullptr;
        sycl::half* V = nullptr;
        if constexpr (GATHER) {
            K = at(kv, 0).get();
            V = K + (size_t) CH * KLD;
        }
        for (int e = lane; e < TM; e += SG) {
            rows[roff + e] = -INFINITY;
            rows[roff + TM + e] = 0.0f;
        }
        typename Ops::A qa[D / TK];
        if (GATHER || a.q32 != nullptr) {
            // Q's TM rows as FP16 through the sub-group's local memory (rows not asked zero)
            sycl::half* qh = reinterpret_cast<sycl::half*>(at(st, soff).get());
            for (int e = lane; e < TM * D; e += SG) {
                const int64_t row = my0 + e / D, tq = query_of(row);
                float x = 0.0f;
                if (row < row_hi && tq < a.rows) {
                    const int64_t off = tq * a.q_ld + head_of(row) * D + e % D;
                    x = a.q32 != nullptr ? a.q32[off] : (float) sycl::bit_cast<sycl::half>(a.q[off]);
                }
                qh[e] = sycl::half(x);
            }
            sycl::group_barrier(sg);
            for (int kk = 0; kk < D / TK; ++kk)
                Ops::load(sg, qa[kk], sycl::address_space_cast<sycl::access::address_space::local_space,
                                                                sycl::access::decorated::no>(qh + (size_t) kk * TK), D);
            sycl::group_barrier(sg);
        } else {
            for (int kk = 0; kk < D / TK; ++kk)
                Ops::load(sg, qa[kk], a.q + my0 * a.q_ld + grp0 * D + (int64_t) kk * TK, a.q_ld);
        }
        typename Ops::C o[NT];
        for (int nt = 0; nt < NT; ++nt) Ops::zero(sg, o[nt]);
        const int r = lane / L, part = lane % L;               // the softmax's row and its lanes' share
        const int64_t lim = my0 + r < row_hi ? lim_of(query_of(my0 + r)) : 0;
        const int64_t from = my0 + r < row_hi ? from_of(query_of(my0 + r)) : 0;
        // the keys walked: the sub-group's last row's (the limits never fall); gathered, the work-group's
        const int64_t last = GATHER ? std::min(row_hi, wg0 + (int64_t) nsg * TM) - 1 : std::min(a.rows, my0 + TM) - 1;
        const int64_t keys = lim_of(query_of(last));
        // and from the first row's first key on (a window's: the lower bounds never fall either), in whole chunks
        const int64_t first_row = GATHER ? wg0 : my0;
        const int64_t j_begin = first_row < row_hi ? from_of(query_of(first_row)) / CH * CH : 0;
        sycl::group_barrier(sg);
        for (int64_t j0 = j_begin; j0 < keys; j0 += CH) {
            const uint16_t* kc0 = nullptr;
            const uint16_t* vc0 = nullptr;
            if constexpr (GATHER) {
                sycl::group_barrier(it.get_group());   // the last chunk's K and V are read
                gather(it, j0, keys, kvh, K, V);
                sycl::group_barrier(it.get_group());
                if (!active) continue;
            } else {
                kc0 = chunk(a.k, j0, kvh);
                vc0 = chunk(a.v, j0, kvh);
                if constexpr (P == 0) {
                    // Intel's: the next chunk's keys and values into L1 while this one is worked, in blocks of 32
                    // rows x 32 columns shared out over the work-group's sub-groups (they read the same chunks).  Not
                    // on the 8-wide path: its GPUs' compiler takes no joint_matrix prefetch (the A380, IGC 2.28)
                    const int64_t jn = j0 + CH;
                    if (jn + CH <= keys) {
                        constexpr int PR = 32, PC = 32, NB = (CH / PR) * (D / PC);
                        const uint16_t* kn = chunk(a.k, jn, kvh);
                        const uint16_t* vn = chunk(a.v, jn, kvh);
                        for (int b = g; b < 2 * NB; b += nsg) {
                            const uint16_t* base = (b < NB ? kn : vn) +
                                                   (int64_t) ((b % NB) / (D / PC)) * PR * (int64_t) ld +
                                                   (int64_t) ((b % NB) % (D / PC)) * PC;
                            mx::joint_matrix_prefetch<PR, PC>(sg, const_cast<sycl::half*>(
                                                                      reinterpret_cast<const sycl::half*>(base)),
                                                              ld, mx::layout::row_major,
                                                              syclex::properties{syclex::prefetch_hint_L1});
                        }
                    }
                }
            }
            // a tile of K (keys nt TN on, dims kk TK on) and of V (keys kc TK on, dims nt TN on)
            auto load_k = [&](typename Ops::Bc& b, int nt, int kk) {
                if constexpr (GATHER)
                    Ops::load(sg, b, at(kv, (size_t) nt * TN * KLD + (size_t) kk * TK), KLD);
                else
                    Ops::load(sg, b, kc0 + (int64_t) nt * TN * (int64_t) ld + (int64_t) kk * TK, ld);
            };
            auto load_v = [&](typename Ops::Br& b, int kc, int nt) {
                if constexpr (GATHER)
                    Ops::load(sg, b, at(kv, (size_t) CH * KLD + (size_t) kc * TK * KLD + (size_t) nt * TN), KLD);
                else
                    Ops::load(sg, b, vc0 + (int64_t) kc * TK * (int64_t) ld + (int64_t) nt * TN, ld);
            };
            for (int nt = 0; nt < CH / TN; ++nt) {   // S = Q . K^T
                typename Ops::C c;
                Ops::zero(sg, c);
                for (int kk = 0; kk < D / TK; ++kk) {
                    typename Ops::Bc b;
                    load_k(b, nt, kk);
                    Ops::mad(sg, c, qa[kk], b);
                }
                Ops::store(sg, c, at(st, soff + (size_t) nt * TN), SLD);
            }
            sycl::group_barrier(sg);
            // the softmax: L lanes a row, CW contiguous scores each
            float s[CW];
            float mx_ = -INFINITY;
            const int c0 = part * CW;
            for (int i = 0; i < CW; i += 4) {
                const auto v = *reinterpret_cast<const sycl::vec<float, 4>*>(&st[soff + (size_t) r * SLD + c0 + i]);
                for (int u = 0; u < 4; ++u) {
                    const int64_t key = j0 + c0 + i + u;
                    s[i + u] = key < lim && key >= from ? v[u] * a.scale : -INFINITY;
                    mx_ = sycl::fmax(mx_, s[i + u]);
                }
            }
            for (int off = 1; off < L; off <<= 1) mx_ = sycl::fmax(mx_, strata_shfl_xor(sg, mx_, off));
            const float m_old = rows[roff + r];
            const bool move = mx_ > m_old + TAU || (m_old == -INFINITY && mx_ > -INFINITY);
            const float m_new = move ? mx_ : m_old;
            if (sycl::any_of_group(sg, move)) {
                // the rows whose reference moved scale their output and sum by exp(m_old - m_new), a tile at a time
                // through local memory (S's, read): the accumulators' layout is the vendor's
                const float corr = move && m_old > -INFINITY ? sycl::exp(m_old - m_new) : 1.0f;
                sycl::group_barrier(sg);
                if (part == 0) rows[roff + TM + r] *= corr;
                float f[TM];
                for (int i = 0; i < TM; ++i) f[i] = sycl::select_from_group(sg, corr, (size_t) i * L);
                if constexpr (WHOLE) {
                    for (int nt = 0; nt < NT; ++nt) Ops::store(sg, o[nt], at(st, soff + (size_t) nt * TN), D);
                    sycl::group_barrier(sg);
                    for (int e = lane; e < TM * D; e += SG) st[soff + e] *= f[e / D];
                    sycl::group_barrier(sg);
                    for (int nt = 0; nt < NT; ++nt) Ops::load_acc(sg, o[nt], at(st, soff + (size_t) nt * TN), D);
                } else {
                    for (int nt = 0; nt < NT; ++nt) {
                        Ops::store(sg, o[nt], at(st, soff), TN);
                        sycl::group_barrier(sg);
                        for (int e = lane; e < TM * TN; e += SG) st[soff + e] *= f[e / TN];
                        sycl::group_barrier(sg);
                        Ops::load_acc(sg, o[nt], at(st, soff), TN);
                        sycl::group_barrier(sg);
                    }
                }
            }
            float sum = 0.0f;
            for (int i = 0; i < CW; i += 8) {
                sycl::vec<sycl::half, 8> pv;
                for (int u = 0; u < 8; ++u) {
                    // native::exp: P is FP16 anyway (the block's error unchanged; B70 11.4 -> 10.3 ms)
                    const float p = m_new == -INFINITY ? 0.0f : sycl::native::exp(s[i + u] - m_new);
                    sum += p;
                    pv[u] = sycl::half(p);
                }
                *reinterpret_cast<sycl::vec<sycl::half, 8>*>(&ps[poff + (size_t) r * PLD + c0 + i]) = pv;
            }
            for (int off = 1; off < L; off <<= 1) sum += strata_shfl_xor(sg, sum, off);
            if (part == 0) {
                rows[roff + r] = m_new;
                rows[roff + TM + r] += sum;
            }
            sycl::group_barrier(sg);
            // O += P . V.  Intel's shapes read a tile of P once for the output's NT tiles (B70, a 1024 x 1024 block:
            // 12.5 -> 11.9 ms); the RTX 4070 was 1.4% slower that way and keeps the order of reading it again for each
            if constexpr (P == 0 || P == 1) {
                for (int kc = 0; kc < CH / TK; ++kc) {
                    typename Ops::A pa;
                    Ops::load(sg, pa, at(ps, poff + (size_t) kc * TK), PLD);
                    for (int nt = 0; nt < NT; ++nt) {
                        typename Ops::Br b;
                        load_v(b, kc, nt);
                        Ops::mad(sg, o[nt], pa, b);
                    }
                }
            } else {
                for (int nt = 0; nt < NT; ++nt) {
                    for (int kc = 0; kc < CH / TK; ++kc) {
                        typename Ops::A pa;
                        typename Ops::Br b;
                        Ops::load(sg, pa, at(ps, poff + (size_t) kc * TK), PLD);
                        load_v(b, kc, nt);
                        Ops::mad(sg, o[nt], pa, b);
                    }
                }
            }
            sycl::group_barrier(sg);
        }
        if (!active) return;
        if (a.lse != nullptr)   // m is the row's reference (not always its largest score), l its sum against it
            for (int rr = lane; rr < TM; rr += SG) {
                const int64_t row = my0 + rr, tq = query_of(row);
                if (row < row_hi && tq >= a.first && tq < a.row_end)
                    a.lse[(tq - a.first) * a.n_head + head_of(row)] =
                        rows[roff + rr] + sycl::log(rows[roff + TM + rr]);
            }
        // the output through local memory: in place all of it at once, gathered a tile at a time
        constexpr int OW = WHOLE ? D : TN, PASSES = WHOLE ? 1 : NT;
        for (int pass = 0; pass < PASSES; ++pass) {
            if constexpr (WHOLE)
                for (int nt = 0; nt < NT; ++nt) Ops::store(sg, o[nt], at(st, soff + (size_t) nt * TN), D);
            else
                Ops::store(sg, o[pass], at(st, soff), TN);
            sycl::group_barrier(sg);
            for (int e = lane; e < TM * OW; e += SG) {
                const int rr = e / OW;
                const int64_t row = my0 + rr, tq = query_of(row);
                if (row < row_hi && tq >= a.first && tq < a.row_end) {
                    const float x = st[soff + e] / rows[roff + TM + rr];
                    const int64_t to = (tq - a.first) * a.out_ld + head_of(row) * D + pass * TN + e % OW;
                    if constexpr (F32) static_cast<float*>(a.out)[to] = x;
                    else static_cast<sycl::half*>(a.out)[to] = sycl::half(x);
                }
            }
            sycl::group_barrier(sg);
        }
        }
#else
        (void) it;
#endif
    }
};

// RDNA3's and RDNA4's WMMA (path 3), as the plain models' prompt kernel ran it first (it ran the RX 9060 XT's prompt
// attention 3 to 5 times as fast as Kernel<3>: 59 ms against 185 for 16/4 heads of 256, 2,048 queries after 28K
// cells): a work-group takes rows (query, head) of one KV head, a wave 16 of them, and copies each chunk's K as
// [cell][dim] and V transposed as [dim][cell] into its local memory as FP16 (from any of the sources above: the
// fragments read 8 or 16 contiguous halves a lane there); the scores stay in the wave's accumulators, whose layout
// is known here (amd_wmma.hpp: row row_of(hi, e), column lo), the softmax across the 16 lanes of a row by shuffles,
// the probabilities through the wave's own local rows into P . V, and the output in the accumulators, scaled each
// chunk.  FP32 queries enter scaled and, heads of 128, as FP16 high and low parts (two products: FP32's precision)
template<int D, bool F32, int F>
struct WmmaKernel {
    static constexpr int BK = 32, DT = D / 16, CT = BK / 16;
    static constexpr int KS = D + 8, VS = BK + 8, PS = BK + 8;   // local row strides (halves), 16-byte multiples
    static constexpr size_t WG_BYTES = (size_t) (BK * KS + D * VS) * 2, WAVE_BYTES = (size_t) 16 * PS * 2;
    FlashAttnArgs a;
    int64_t row0, row_hi;   // (query, head) rows of the KV head
    sycl::local_accessor<uint16_t, 1> ks, vs, ps;

    int64_t lim_of(int64_t t) const {
        return t >= a.rows ? 0 : t < a.n_causal ? (a.key_lim ? (int64_t) a.key_lim[t] : a.pos0 + t + 1) : a.keys;
    }
    // the first key row `t` sees: a sliding window's (pos0 + t + 1 - window) for a causal row, else 0
    int64_t from_of(int64_t t) const {
        const int64_t f = a.window > 0 && t < a.n_causal ? a.pos0 + t + 1 - a.window : 0;
        return f > 0 ? f : 0;
    }
    // 8 values of cell c's K and V of KV head g from dim dd on, as FP16 bits
    void kv8(int64_t c, int64_t g, int dd, h8& k8, h8& v8) const {
        if constexpr (F < 0) {
            const int64_t off = a.page_table == nullptr
                                    ? c * a.kv_ld + g * D
                                    : (((int64_t) a.page_table[c / a.page_size] * a.n_kv + g) * a.page_size +
                                       c % a.page_size) * D;
            k8 = *reinterpret_cast<const h8*>(a.k + off + dd);
            v8 = *reinterpret_cast<const h8*>(a.v + off + dd);
        } else {
            const QsaAttnPools& p = a.pools;
            const int64_t row = ((int64_t) p.page_table[c / a.page_size] * a.n_kv + g) * a.page_size + c % a.page_size;
            if constexpr (F == kFmtF16) {
                k8 = *reinterpret_cast<const h8*>(p.k_pool + row * D + dd);
                v8 = *reinterpret_cast<const h8*>(p.v_pool + row * D + dd);
            } else if constexpr (F == kFmtI8) {
                k8 = i8_row8<D>(p.k_q, p.k_scale, row, dd);
                v8 = i8_row8<D>(p.v_q, p.v_scale, row, dd);
            } else if constexpr (F == kFmtI4r) {
                k8 = i4r_or_sink_row8<D>(p.k_i4r, p.i4r_bits, p.k_sink, c, g, a.n_kv, row, dd, p.kv_sink_tokens,
                                         false);
                v8 = i4r_or_sink_row8<D>(p.v_i4r, p.i4r_bits, p.v_sink, c, g, a.n_kv, row, dd, p.kv_sink_tokens,
                                         true);
            } else if constexpr (F == kFmtTcq) {
                if (p.tc_ring != nullptr && c >= tcq::ring_coded(p.tc_ring, D, p.tc_ring_kv)) {
                    const int kr = tcq::ring_row(0, (int) (c % kTcqRing), (int) g, p.tc_ring_kv),
                              vr = kr + kTcqRing * p.tc_ring_kv;
                    k8 = i8_row8<D>(tcq::ring_codes(p.tc_ring, 0, D), tcq::ring_scales(p.tc_ring, 0, D, p.tc_ring_kv),
                                    kr, dd);
                    v8 = i8_row8<D>(tcq::ring_codes(p.tc_ring, 0, D), tcq::ring_scales(p.tc_ring, 0, D, p.tc_ring_kv),
                                    vr, dd);
                } else {
                    k8 = tcq_row8<D>(p.k_tc, p.tc_bits, row, dd);
                    v8 = tcq_row8<D>(p.v_tc, p.tc_bits, row, dd);
                }
            } else {
                k8 = F == kFmtQ4 ? q4_row8<D>(p.k_q4, row, dd) : i8_row8<D>(p.k_q, p.k_scale, row, dd);
                v8 = q4_row8<D>(p.v_q4, row, dd);
            }
        }
    }

    auto get(syclex::properties_tag) const { return syclex::properties{syclex::sub_group_size<STRATA_SUB_GROUP(32)>}; }

    // Baseline body for D > 128: keeps 192-VGPR 16-wave occupancy and non-unrolled loop schedule
    // (measured 7.8 ms vs 8.6-9.3 ms with forced unrolling or 256 VGPRs on RX 9060 XT).
    void operator()(sycl::nd_item<2> it) const {
#if STRATA_AMD_WMMA
        namespace w = xe::wmma;
        using frag = w::h16;
        constexpr float NEG = -INFINITY;
        const auto sg = it.get_sub_group();
        const int t = (int) it.get_local_id(1), nt = (int) it.get_local_range(1);
        const int wave = t / 32, lane = t % 32, lo = lane & 15, hi = lane >> 4, nw = nt / 32;
        const int64_t kvh = (int64_t) it.get_group(0), G = a.n_head / a.n_kv;
        const int64_t tile_m = a.n_causal > 0
                                   ? (int64_t) (it.get_group_range(1) - 1 - it.get_group(1))
                                   : (int64_t) it.get_group(1);
        const int64_t wg0 = row0 + tile_m * nw * 16, my0 = wg0 + (int64_t) wave * 16;
        uint16_t* K = ks.get_multi_ptr<sycl::access::decorated::no>().get();
        uint16_t* Vt = vs.get_multi_ptr<sycl::access::decorated::no>().get();
        uint16_t* P = ps.get_multi_ptr<sycl::access::decorated::no>().get() + (size_t) wave * 16 * PS;
        auto frag_at = [](const uint16_t* p) { return *reinterpret_cast<const frag*>(p); };
        const bool q32 = a.q32 != nullptr, LO = q32 && D <= 128;
        const float sscale = q32 ? 1.0f : a.scale;
        frag qh[DT], ql[D <= 128 ? DT : 1];
        {
            const int64_t r = my0 + lo, tq = r / G, h = kvh * G + r % G;
            const bool live = r < row_hi && tq < a.rows;
            for (int k = 0; k < DT; ++k)
                for (int e = 0; e < w::KN; ++e) {
                    const int64_t off = tq * a.q_ld + h * D + (int64_t) (k * 16) + (int64_t) (hi * w::KOFF) + e;
                    const float v = !live ? 0.0f : q32 ? a.q32[off] * a.scale
                                                       : (float) sycl::bit_cast<sycl::half>(a.q[off]);
                    const _Float16 vh = (_Float16) v;
                    qh[k][e] = vh;
                    if constexpr (D <= 128) ql[k][e] = (_Float16) (v - (float) vh);
                }
        }
        float m[8], l[8];
        w::fv8 o[DT];
        for (int e = 0; e < 8; ++e) {
            m[e] = NEG;
            l[e] = 0.0f;
        }
        for (int k = 0; k < DT; ++k) o[k] = w::fv8{0, 0, 0, 0, 0, 0, 0, 0};
        int64_t lim[8], from[8];
        for (int e = 0; e < 8; ++e) {
            const int64_t r = my0 + w::row_of(hi, e);
            lim[e] = r < row_hi ? lim_of(r / G) : 0;
            from[e] = r < row_hi ? from_of(r / G) : 0;
        }
        const int64_t keys = lim_of((std::min(row_hi, wg0 + (int64_t) nw * 16) - 1) / G);
        const int64_t c_begin = wg0 < row_hi ? from_of(wg0 / G) / BK * BK : 0;
        for (int64_t c0 = c_begin; c0 < keys; c0 += BK) {
            sycl::group_barrier(it.get_group());
            for (int i = t; i < BK * D / 8; i += nt) {
                const int j = i / (D / 8), dd = (i - j * (D / 8)) * 8;
                const int64_t c = c0 + j;
                h8 k8(0), v8(0);
                if (c < keys) kv8(c, kvh, dd, k8, v8);
                *reinterpret_cast<h8*>(K + (ptrdiff_t) (j * KS) + dd) = k8;
                for (int e = 0; e < 8; ++e) Vt[(dd + e) * VS + j] = v8[e];
            }
            sycl::group_barrier(it.get_group());
            w::fv8 sc[CT];
            for (int ct = 0; ct < CT; ++ct) {
                w::C acc;
                acc.v = w::fv8{0, 0, 0, 0, 0, 0, 0, 0};
                for (int k = 0; k < DT; ++k) {
                    w::Bc<sycl::half> b;
                    b.v = frag_at(K + (ptrdiff_t) ((ct * 16 + lo) * KS) + (ptrdiff_t) (k * 16) + (ptrdiff_t) (hi * w::KOFF));
                    w::A<sycl::half> qa, qb;
                    qa.v = qh[k];
                    w::mad(sg, acc, qa, b, acc);
                    if (LO) {
                        qb.v = ql[k < (D <= 128 ? DT : 1) ? k : 0];
                        w::mad(sg, acc, qb, b, acc);
                    }
                }
                sc[ct] = acc.v;
            }
            float alpha[8];
            for (int e = 0; e < 8; ++e) {
                float mx = m[e];
                for (int ct = 0; ct < CT; ++ct) {
                    const int64_t c = c0 + (int64_t) (ct * 16) + lo;
                    sc[ct][e] = c < lim[e] && c >= from[e] ? sc[ct][e] * sscale : NEG;
                    mx = sycl::fmax(mx, sc[ct][e]);
                }
                for (int x = 1; x < 16; x <<= 1) mx = sycl::fmax(mx, strata_shfl_xor(sg, mx, x));
                alpha[e] = m[e] == NEG ? 0.0f : sycl::exp(m[e] - mx);
                float sum = 0.0f;
                for (int ct = 0; ct < CT; ++ct) {
                    const _Float16 p = (_Float16) (sc[ct][e] == NEG ? 0.0f : sycl::exp(sc[ct][e] - mx));
                    P[w::row_of(hi, e) * PS + ct * 16 + lo] = sycl::bit_cast<uint16_t>(p);
                    sum += (float) p;
                }
                for (int x = 1; x < 16; x <<= 1) sum += strata_shfl_xor(sg, sum, x);
                l[e] = l[e] * alpha[e] + sum;
                m[e] = mx;
            }
            sycl::group_barrier(sg);
            for (int k = 0; k < DT; ++k) {
                for (int e = 0; e < 8; ++e) o[k][e] *= alpha[e];
                for (int k0 = 0; k0 < BK; k0 += 16) {
                    w::A<sycl::half> pa;
                    w::Bc<sycl::half> b;
                    w::C acc;
                    pa.v = frag_at(P + (ptrdiff_t) (lo * PS) + k0 + (ptrdiff_t) (hi * w::KOFF));
                    b.v = frag_at(Vt + (ptrdiff_t) ((k * 16 + lo) * VS) + k0 + (ptrdiff_t) (hi * w::KOFF));
                    acc.v = o[k];
                    w::mad(sg, acc, pa, b, acc);
                    o[k] = acc.v;
                }
            }
        }
        if (my0 >= row_hi) return;
        if (a.lse != nullptr && lo == 0)
            for (int e = 0; e < 8; ++e) {
                const int64_t r = my0 + w::row_of(hi, e), tq = r / G;
                if (r < row_hi && tq >= a.first && tq < a.row_end)
                    a.lse[(tq - a.first) * a.n_head + kvh * G + r % G] = m[e] + sycl::log(l[e]);
            }
        for (int k = 0; k < DT; ++k)
            for (int e = 0; e < 8; ++e) {
                const int64_t r = my0 + w::row_of(hi, e), tq = r / G;
                if (r >= row_hi || tq < a.first || tq >= a.row_end) continue;
                const float x = o[k][e] / l[e];
                const int64_t to = (tq - a.first) * a.out_ld + (kvh * G + r % G) * D + (int64_t) (k * 16) + lo;
                if constexpr (F32) static_cast<float*>(a.out)[to] = x;
                else static_cast<sycl::half*>(a.out)[to] = sycl::half(x);
            }
#else
        (void) it;
#endif
    }

    // Zero-spill body for D <= 128 (invoked via WmmaKernelWg with reqd_work_group_size(1, NW * 32)).
    template<int NW>
    void run_wg(sycl::nd_item<2> it) const {
#if STRATA_AMD_WMMA
        namespace w = xe::wmma;
        using frag = w::h16;
        constexpr float NEG = -INFINITY;
        const auto sg = it.get_sub_group();
        const int t = (int) it.get_local_id(1), nt = NW * 32;
        const int wave = t / 32, lane = t % 32, lo = lane & 15, hi = lane >> 4, nw = NW;
        const int64_t kvh = (int64_t) it.get_group(0), G = a.n_head / a.n_kv;
        const int64_t tile_m = a.n_causal > 0
                                   ? (int64_t) (it.get_group_range(1) - 1 - it.get_group(1))
                                   : (int64_t) it.get_group(1);
        const int64_t wg0 = row0 + tile_m * nw * 16, my0 = wg0 + (int64_t) wave * 16;
        uint16_t* K = ks.get_multi_ptr<sycl::access::decorated::no>().get();
        uint16_t* Vt = vs.get_multi_ptr<sycl::access::decorated::no>().get();
        uint16_t* P = ps.get_multi_ptr<sycl::access::decorated::no>().get() + (size_t) wave * 16 * PS;
        auto frag_at = [](const uint16_t* p) { return *reinterpret_cast<const frag*>(p); };
        const bool q32 = a.q32 != nullptr, LO = q32 && D <= 128;
        const float sscale = q32 ? 1.0f : a.scale;
        // the wave's Q rows as A fragments: row lo of its tile, K values k 16 + hi KOFF .. + KN
        frag qh[DT], ql[D <= 128 ? DT : 1];
        {
            const int64_t r = my0 + lo, tq = r / G, h = kvh * G + r % G;
            const bool live = r < row_hi && tq < a.rows;
#pragma unroll
            for (int k = 0; k < DT; ++k)
#pragma unroll
                for (int e = 0; e < w::KN; ++e) {
                    const int64_t off = tq * a.q_ld + h * D + (int64_t) (k * 16) + (int64_t) (hi * w::KOFF) + e;
                    const float v = !live ? 0.0f : q32 ? a.q32[off] * a.scale
                                                       : (float) sycl::bit_cast<sycl::half>(a.q[off]);
                    const _Float16 vh = (_Float16) v;
                    qh[k][e] = vh;
                    if constexpr (D <= 128) ql[k][e] = (_Float16) (v - (float) vh);
                }
        }
        float m[8], l[8];
        w::fv8 o[DT];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            m[e] = NEG;
            l[e] = 0.0f;
        }
#pragma unroll
        for (int k = 0; k < DT; ++k) o[k] = w::fv8{0, 0, 0, 0, 0, 0, 0, 0};
        const int64_t keys = lim_of((std::min(row_hi, wg0 + (int64_t) nw * 16) - 1) / G);   // the work-group's last row
        const int64_t c_begin = wg0 < row_hi ? from_of(wg0 / G) / BK * BK : 0;           // ... and its first
        for (int64_t c0 = c_begin; c0 < keys; c0 += BK) {
            sycl::group_barrier(it.get_group());   // the last chunk's K and V are read
            for (int i = t; i < BK * D / 8; i += nt) {   // K as [cell][dim], V transposed as [dim][cell]
                const int j = i / (D / 8), dd = (i - j * (D / 8)) * 8;
                const int64_t c = c0 + j;
                h8 k8(0), v8(0);
                if (c < keys) kv8(c, kvh, dd, k8, v8);
                *reinterpret_cast<h8*>(K + (ptrdiff_t) (j * KS) + dd) = k8;
                for (int e = 0; e < 8; ++e) Vt[(dd + e) * VS + j] = v8[e];
            }
            // every wave on, also one without rows (all masked): the sub-group barrier below waits for the whole
            // work-group on AMD's device compile, so a wave that skipped it would let the next copies start early
            sycl::group_barrier(it.get_group());
            w::fv8 sc[CT];
            if (LO) {
#pragma unroll
                for (int ct = 0; ct < CT; ++ct) {   // S = Q . K^T for the wave's rows (hi + lo parts)
                    w::C acc;
                    acc.v = w::fv8{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
                    for (int k = 0; k < DT; ++k) {
                        w::Bc<sycl::half> b;
                        b.v = frag_at(K + (ptrdiff_t) ((ct * 16 + lo) * KS) + (ptrdiff_t) (k * 16) + (ptrdiff_t) (hi * w::KOFF));
                        w::A<sycl::half> qa, qb;
                        qa.v = qh[k];
                        w::mad(sg, acc, qa, b, acc);
                        if constexpr (D <= 128) {
                            qb.v = ql[k];
                            w::mad(sg, acc, qb, b, acc);
                        }
                    }
                    sc[ct] = acc.v;
                }
            } else {
#pragma unroll
                for (int ct = 0; ct < CT; ++ct) {   // S = Q . K^T for the wave's rows
                    w::C acc;
                    acc.v = w::fv8{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
                    for (int k = 0; k < DT; ++k) {
                        w::Bc<sycl::half> b;
                        b.v = frag_at(K + (ptrdiff_t) ((ct * 16 + lo) * KS) + (ptrdiff_t) (k * 16) + (ptrdiff_t) (hi * w::KOFF));
                        w::A<sycl::half> qa;
                        qa.v = qh[k];
                        w::mad(sg, acc, qa, b, acc);
                    }
                    sc[ct] = acc.v;
                }
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {   // row row_of(hi, e): its 16 lanes hold its BK columns
                const int64_t r = my0 + w::row_of(hi, e);
                const int64_t lim = r < row_hi ? lim_of(r / G) : 0;
                const int64_t from = r < row_hi ? from_of(r / G) : 0;
                float mx = m[e];
#pragma unroll
                for (int ct = 0; ct < CT; ++ct) {
                    const int64_t c = c0 + (int64_t) (ct * 16) + lo;
                    sc[ct][e] = c < lim && c >= from ? sc[ct][e] * sscale : NEG;
                    mx = sycl::fmax(mx, sc[ct][e]);
                }
                for (int x = 1; x < 16; x <<= 1) mx = sycl::fmax(mx, strata_shfl_xor(sg, mx, x));
                const float alpha = m[e] == NEG ? 0.0f : sycl::exp(m[e] - mx);
#pragma unroll
                for (int k = 0; k < DT; ++k) o[k][e] *= alpha;
                float sum = 0.0f;
#pragma unroll
                for (int ct = 0; ct < CT; ++ct) {
                    const _Float16 p = (_Float16) (sc[ct][e] == NEG ? 0.0f : sycl::exp(sc[ct][e] - mx));
                    P[w::row_of(hi, e) * PS + ct * 16 + lo] = sycl::bit_cast<uint16_t>(p);
                    sum += (float) p;
                }
                for (int x = 1; x < 16; x <<= 1) sum += strata_shfl_xor(sg, sum, x);
                l[e] = l[e] * alpha + sum;
                m[e] = mx;
            }
            sycl::group_barrier(sg);   // the wave's probabilities are written
#pragma clang loop unroll(disable)
            for (int k0 = 0; k0 < BK; k0 += 16) {   // O += P . V (load P fragment once per k0 across all DT)
                w::A<sycl::half> pa;
                pa.v = frag_at(P + (ptrdiff_t) (lo * PS) + k0 + (ptrdiff_t) (hi * w::KOFF));
#pragma unroll
                for (int k = 0; k < DT; ++k) {
                    w::Bc<sycl::half> b;
                    w::C acc;
                    b.v = frag_at(Vt + (ptrdiff_t) ((k * 16 + lo) * VS) + k0 + (ptrdiff_t) (hi * w::KOFF));
                    acc.v = o[k];
                    w::mad(sg, acc, pa, b, acc);
                    o[k] = acc.v;
                }
            }
        }
        if (my0 >= row_hi) return;
        if (a.lse != nullptr && lo == 0)   // a row's m and l are the same on its 16 lanes
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int64_t r = my0 + w::row_of(hi, e), tq = r / G;
                if (r < row_hi && tq >= a.first && tq < a.row_end)
                    a.lse[(tq - a.first) * a.n_head + kvh * G + r % G] = m[e] + sycl::log(l[e]);
            }
#pragma unroll
        for (int k = 0; k < DT; ++k)
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int64_t r = my0 + w::row_of(hi, e), tq = r / G;
                if (r >= row_hi || tq < a.first || tq >= a.row_end) continue;
                const float x = o[k][e] / l[e];
                const int64_t to = (tq - a.first) * a.out_ld + (kvh * G + r % G) * D + (int64_t) (k * 16) + lo;
                if constexpr (F32) static_cast<float*>(a.out)[to] = x;
                else static_cast<sycl::half*>(a.out)[to] = sycl::half(x);
            }
#else
        (void) it;
#endif
    }
};

int path_of(const sycl::device& d) {
    static core::PerDevice<int> per_device;
    return per_device.get(d, [&d] { return path(d); });
}

// The most sub-groups a work-group the device's local memory and work-group size take (0: not one), up to 8 in place
// and 32 gathered: a work-group copies each chunk once for its rows, and on the B70 8 sub-groups' 64 rows copied each
// chunk too often (16 heads of 256 over INT8 pools, 2,048 queries after 28K cells: 294 ms at 8, 151 at 16 and more;
// the RTX 4070's 48 KiB of local memory takes fewer either way)
template<int P, int D, int F, bool T = false>
int nsg_most(const sycl::device& d) {
    using K = Kernel<P, D, false, F, T>;
    const size_t local = d.get_info<sycl::info::device::local_mem_size>();
    const size_t wg = d.get_info<sycl::info::device::max_work_group_size>();
    int nsg = K::GATHER ? 32 : 8;
    while (nsg > 1 && ((size_t) nsg * K::SG_BYTES + K::WG_BYTES > local || (size_t) nsg * K::SG > wg)) nsg /= 2;
    return (size_t) nsg * K::SG_BYTES + K::WG_BYTES <= local ? nsg : 0;
}

template<int P, int D, int F, bool T = false>
int nsg_most_of(const sycl::device& d) {
    static core::PerDevice<int> per_device;
    return per_device.get(d, [&d] { return nsg_most<P, D, F, T>(d); });
}

template<int P, int D, bool F32, int F, bool T = false>
void launch(sycl::queue& q, const FlashAttnArgs& a, int nsg) {
    using K = Kernel<P, D, F32, F, T>;
    const int64_t G = a.n_head / a.n_kv;
    // in place: query rows, its tiles inside the rows; gathered: (query, head) rows of a KV head
    const int64_t row0 = K::GATHER ? a.first * G : a.first / K::TM * K::TM;
    const int64_t row_hi = K::GATHER ? a.row_end * G : a.row_end;
    const int64_t bq = (int64_t) nsg * K::TM;
    const size_t groups = (size_t) ((row_hi - row0 + bq - 1) / bq);
    q.submit([&](sycl::handler& h) {
        K k{a, row0, row_hi, sycl::local_accessor<sycl::half, 1>(sycl::range<1>((size_t) nsg * K::TM * K::PLD), h),
            sycl::local_accessor<float, 1>(sycl::range<1>((size_t) nsg * K::SREG), h),
            sycl::local_accessor<float, 1>(sycl::range<1>((size_t) nsg * 2 * K::TM), h),
            sycl::local_accessor<sycl::half, 1>(sycl::range<1>(std::max<size_t>(K::WG_BYTES / 2, 1)), h)};
        h.parallel_for(sycl::nd_range<2>({(size_t) (K::GATHER ? a.n_kv : a.n_head), groups * nsg * K::SG},
                                         {1, (size_t) nsg * K::SG}),
                       k);
    });
}

template<int P, int D, int F, bool T = false>
bool run_one(sycl::queue& q, const FlashAttnArgs& a, int nsg) {
    const int most = nsg_most_of<P, D, F, T>(q.get_device());
    if (most == 0) return false;
    nsg = nsg <= 0 ? most : std::min(nsg, most);
    if (a.out_f32) launch<P, D, true, F, T>(q, a, nsg);
    else launch<P, D, false, F, T>(q, a, nsg);
    return true;
}

bool run_fma(sycl::queue& q, const FlashAttnArgs& a);

// In place, the form that runs: the output scaled whole (0) or a tile at a time (1, Kernel's T) on the matrix engines,
// or the FMA form (2).  XESTRATA_ATTN_FWD_FORM (whole, tiles or fma), or the fastest the first time a device takes
// enough work (rows x keys x heads past 2^26, 32 heads of 1,450 rows; less, the whole form), each run twice there and the second run timed
// (the call is its own: the same outputs either way).  The answer is kept a device and head size.  On the A380 the
// FMA form ran 32 heads of 2,304 rows in 190 ms against 407 whole and 222 a tile at a time: its 8-wide tiles spill
// about 11 KiB a thread (the output's accumulators alone fill its 128 registers of 32 bytes, 2026-11-09)
template<int P, int D>
bool run_in_place(sycl::queue& q, const FlashAttnArgs& a, int nsg) {
    auto go = [&](int form) {
        return form == 2 ? run_fma(q, a) : form == 1 ? run_one<P, D, -1, true>(q, a, nsg) : run_one<P, D, -1>(q, a, nsg);
    };
    if (const char* e = strata::env_get("ATTN_FWD_FORM")) {
        const std::string f = e;
        return go(f == "fma" ? 2 : f == "tiles" ? 1 : 0);
    }
    using Shape = std::tuple<int64_t, int64_t, int64_t, int64_t, bool, int64_t, int64_t>;
    static core::TimedCache<sycl::device, Shape, int> chose;
    const sycl::device dev = q.get_device();
    // Paged prompts keep the old device/head-size choice and one sample. Fourfold key classes still slowed the
    // Qwen3.5-9B 32K prefill: B70 12.79 -> 26.83 s, RTX 4070 12.26 -> 20.85 s (2026-11-11). Dense image and
    // non-training dense shapes use the fourfold key class and the full trial.
    // Training also keeps its previous form trial: four steps on the B70 took 2.17 -> 2.29 s/step, and on the
    // RTX 4070 3.88 -> 4.06 s/step, with the common multi-sample trial and sub-group tuning (2026-11-11).
    const bool legacy = a.page_table != nullptr || a.pools_format >= 0 || a.lse != nullptr;
    const Shape shape = legacy ? Shape{} : Shape{a.row_end - a.first, core::timed_key_class(a.keys), a.n_head, a.n_kv,
                                                a.out_f32, a.n_causal != 0, a.window != 0};
    if (const auto found = chose.get(dev, shape)) return go(*found);
    if (core::timing_depth > 0) return go(0);
    if ((double) (a.row_end - a.first) * (double) a.keys * (double) a.n_head < (double) (int64_t{1} << 26)) return go(0);
    // A recording queue cannot be waited on. Defer the choice until a call outside a graph.
    namespace sx = sycl::ext::oneapi::experimental;
    if (q.ext_oneapi_get_state() == sx::queue_state::recording) return go(0);
    const core::TuneCache cache(q);
    // Keep the paged prompt's existing one-class policy. Dense samples are shape/length specific.
    const auto key = core::tune_fields({D, a.n_head, a.n_kv, a.pools_format, a.n_causal != 0,
                                       legacy ? 0 : a.row_end - a.first, legacy ? 0 : core::timed_key_class(a.keys),
                                       a.out_f32, a.window != 0, a.lse != nullptr, P});
    int64_t saved[1];
    if (const auto value = cache.get("attn.flash", key);
        value && core::parse_tune_fields(*value, saved) && saved[0] >= 0 && saved[0] <= 2 && go((int) saved[0])) {
        chose.put(dev, shape, (int) saved[0]);
        return true;
    }
    const auto measured = core::timed_choice({{[&] { return go(0); }}, {[&] { return go(1); }},
                                              {[&] { return go(2); }}}, [&] { q.wait_and_throw(); }, legacy ? 1 : 5);
    int best = measured.pick;
    if (legacy) {
        best = -1;
        for (size_t i = 0; i < measured.seconds.size(); ++i)
            if (measured.seconds[i] >= 0 && (best < 0 || measured.seconds[i] < measured.seconds[(size_t) best]))
                best = (int) i;
    }
    if (best < 0) return false;
    best = chose.put(dev, shape, best);
    cache.put("attn.flash", key, core::tune_fields({best}));
    cache.flush();
    return go(best);
}

template<int P, int D, int F>
bool run(sycl::queue& q, const FlashAttnArgs& a, int nsg) {
    if constexpr (F < 0) return run_in_place<P, D>(q, a, nsg);
    else return run_one<P, D, F>(q, a, nsg);
}

template<int P, int D>
bool run_fmt(sycl::queue& q, const FlashAttnArgs& a, int nsg) {
    switch (a.pools_format) {
    case -1: return run<P, D, -1>(q, a, nsg);
    case kFmtF16: return run<P, D, kFmtF16>(q, a, nsg);
    case kFmtI8: return run<P, D, kFmtI8>(q, a, nsg);
    case kFmtQ4: return run<P, D, kFmtQ4>(q, a, nsg);
    case kFmtK8V4: return run<P, D, kFmtK8V4>(q, a, nsg);
    case kFmtI4r: return run<P, D, kFmtI4r>(q, a, nsg);
    default: return false;
    }
}

// Known work-group size wrapper for D <= 128 where VGPRs fit with 0 spill without hurting CU occupancy;
// for D > 128, WmmaKernel keeps the baseline body (7.8 ms vs 8.6-9.3 ms on RX 9060 XT).
template<int D, bool F32, int F, int NW>
struct WmmaKernelWg {
    WmmaKernel<D, F32, F> base;
    [[sycl::reqd_work_group_size(1, NW * 32), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(32))]]
    void operator()(sycl::nd_item<2> it) const { base.template run_wg<NW>(it); }
};

// WmmaKernel: the most waves a work-group the device's local memory and work-group size take, up to 16 (more rows
// sharing each chunk's copies: the RX 9060 XT ran Qwen3.5-9B's 32K prompt's attention 5.1 s at 16 against 11.3 at 4)
template<int D>
int wmma_most(const sycl::device& d) {
    static core::PerDevice<int> per_device;
    return per_device.get(d, [&d] {
        using K = WmmaKernel<D, false, -1>;
        const size_t local = d.get_info<sycl::info::device::local_mem_size>();
        const size_t wg = d.get_info<sycl::info::device::max_work_group_size>();
        int nw = 16;
        while (nw > 1 && (K::WG_BYTES + (size_t) nw * K::WAVE_BYTES > local || (size_t) nw * 32 > wg)) nw /= 2;
        return K::WG_BYTES + (size_t) nw * K::WAVE_BYTES <= local ? nw : 0;
    });
}

template<int D, bool F32, int F, int NW>
void launch_wmma_nw(sycl::queue& q, const FlashAttnArgs& a) {
    using K = WmmaKernel<D, F32, F>;
    const int64_t G = a.n_head / a.n_kv, row0 = a.first * G, row_hi = a.row_end * G, bq = (int64_t) NW * 16;
    const size_t groups = (size_t) ((row_hi - row0 + bq - 1) / bq);
    q.submit([&](sycl::handler& h) {
        WmmaKernelWg<D, F32, F, NW> k{{a, row0, row_hi,
            sycl::local_accessor<uint16_t, 1>(sycl::range<1>((size_t) K::BK * K::KS), h),
            sycl::local_accessor<uint16_t, 1>(sycl::range<1>((size_t) D * K::VS), h),
            sycl::local_accessor<uint16_t, 1>(sycl::range<1>((size_t) NW * 16 * K::PS), h)}};
        h.parallel_for(sycl::nd_range<2>({(size_t) a.n_kv, groups * NW * 32}, {1, (size_t) NW * 32}), k);
    });
}

template<int D, bool F32, int F>
void launch_wmma(sycl::queue& q, const FlashAttnArgs& a, int nw) {
    if constexpr (D <= 128) {
        if (nw >= 16) launch_wmma_nw<D, F32, F, 16>(q, a);
        else if (nw >= 8) launch_wmma_nw<D, F32, F, 8>(q, a);
        else if (nw >= 4) launch_wmma_nw<D, F32, F, 4>(q, a);
        else if (nw >= 2) launch_wmma_nw<D, F32, F, 2>(q, a);
        else launch_wmma_nw<D, F32, F, 1>(q, a);
    } else {
        using K = WmmaKernel<D, F32, F>;
        const int64_t G = a.n_head / a.n_kv, row0 = a.first * G, row_hi = a.row_end * G, bq = (int64_t) nw * 16;
        const size_t groups = (size_t) ((row_hi - row0 + bq - 1) / bq);
        q.submit([&](sycl::handler& h) {
            K k{a, row0, row_hi, sycl::local_accessor<uint16_t, 1>(sycl::range<1>((size_t) K::BK * K::KS), h),
                sycl::local_accessor<uint16_t, 1>(sycl::range<1>((size_t) D * K::VS), h),
                sycl::local_accessor<uint16_t, 1>(sycl::range<1>((size_t) nw * 16 * K::PS), h)};
            h.parallel_for(sycl::nd_range<2>({(size_t) a.n_kv, groups * nw * 32}, {1, (size_t) nw * 32}), k);
        });
    }
}

template<int D>
bool run_wmma(sycl::queue& q, const FlashAttnArgs& a, int nw) {
    const int most = wmma_most<D>(q.get_device());
    if (most == 0) return false;
    nw = nw <= 0 ? most : std::min(nw, most);
    auto go = [&](auto f32) {
        constexpr bool B = decltype(f32)::value;
        switch (a.pools_format) {
        case -1: launch_wmma<D, B, -1>(q, a, nw); return true;
        case kFmtF16: launch_wmma<D, B, kFmtF16>(q, a, nw); return true;
        case kFmtI8: launch_wmma<D, B, kFmtI8>(q, a, nw); return true;
        case kFmtQ4: launch_wmma<D, B, kFmtQ4>(q, a, nw); return true;
        case kFmtK8V4: launch_wmma<D, B, kFmtK8V4>(q, a, nw); return true;
        case kFmtTcq:
            if constexpr (B) {
                launch_wmma<D, true, kFmtTcq>(q, a, nw);
                return true;
            }
            return false;
        case kFmtI4r:
            if constexpr (B) {
                launch_wmma<D, true, kFmtI4r>(q, a, nw);
                return true;
            }
            return false;
        default: return false;
        }
    };
    return a.out_f32 ? go(std::true_type{}) : go(std::false_type{});
}

// Whether this device's compile carries NVIDIA sm_80+ PTX matrix instructions: asked of the device once.
bool nv_ptx_mma_built(sycl::queue& queue) {
    static core::PerDevice<bool> per_device;
    return per_device.get(queue.get_device(), [&queue] {
        int* flag = sycl::malloc_device<int>(1, queue);
        if (flag == nullptr) return false;
        int got = 0;
        try {
            queue.single_task([=] { *flag = STRATA_NV_MMA; });
            queue.memcpy(&got, flag, sizeof(int)).wait();
        } catch (const sycl::exception&) { got = 0; }
        sycl::free(flag, queue);
        return got == 1;
    });
}

template<int D>
bool run_path(sycl::queue& q, const FlashAttnArgs& a, int nsg, int p) {
    if (a.pools_format == kFmtI4r && !prefill::prefill_fp32_ref_enabled()) {
        const bool ptx_ok = p == 2 && nv_ptx_mma_built(q);
        if (xe::i4r_attn::run<D>(q, a, p, ptx_ok)) return true;
    }
    switch (p) {
    case 0: return run_fmt<0, D>(q, a, nsg);
    case 1: return run_fmt<1, D>(q, a, nsg);
    case 2: return run_fmt<2, D>(q, a, nsg);
    case 3: return run_wmma<D>(q, a, nsg);
    default: return false;
    }
}

template<int D>
int most_of(const sycl::device& d, int p) {
    switch (p) {
    case 0: return nsg_most_of<0, D, -1>(d);
    case 1: return nsg_most_of<1, D, -1>(d);
    case 2: return nsg_most_of<2, D, -1>(d);
    case 3: return wmma_most<D>(d);
    default: return 0;
    }
}

// ---- Shared-KV tile multi-query decode attention (M = 1..16): 1 work-group per (kv_head, grouped (token, head) rows,
// key segment).  Each K/V tile (FP16 dense/paged, per-64-dim INT8, Q4_0, K8V4, or WMMA TCQ) is loaded ONCE into SLM
// across all GQA query heads x verify tokens (reads/tile G -> 1) and multiplied on matrix units (Intel XMX, NVIDIA
// TensorCore, AMD WMMA) with 0 GRF/VGPR spill, splitting long key ranges across compute units derived from device
// capabilities (max_compute_units, local_mem_size, sub-group width).

struct DecodeSplitBuf {
    explicit DecodeSplitBuf(sycl::queue& q) : q(q) {}
    ~DecodeSplitBuf() {
        if (p != nullptr) {
            sycl::free(p, q);
            core::graph_epoch_bump();
        }
    }
    sycl::queue q;
    std::mutex mu;
    float* p = nullptr;
    size_t n = 0;
};

float* decode_split_scratch(sycl::queue& q, size_t floats) {
    constexpr size_t kMaxFloats = 8ull << 20;   // cap at 32 MiB so VRAM plans stay intact
    if (floats == 0 || floats > kMaxFloats) return nullptr;
    DecodeSplitBuf& b = core::Runtime::of_queue(q).queue_item<DecodeSplitBuf>(q);
    std::lock_guard<std::mutex> lock(b.mu);
    if (b.n >= floats) return b.p;
    if (q.ext_oneapi_get_state() == syclex::queue_state::recording) return nullptr;
    q.wait();
    if (b.p != nullptr) {
        sycl::free(b.p, q);
        core::graph_epoch_bump();
        b.p = nullptr;
        b.n = 0;
    }
    b.p = sycl::malloc_device<float>(floats, q);
    b.n = b.p != nullptr ? floats : 0;
    return b.p;
}

template<int D>
struct SplitKvCombineKernel {
    FlashAttnArgs a;
    const float* part_o;    // [n_splits][M * n_head][D] unnormalized accumulators
    const float* part_ml;   // [n_splits][M * n_head][2]: (m, l)
    int n_splits;
    int64_t n_out_rows;     // M * n_head

    void operator()(sycl::nd_item<2> it) const {
        const int64_t ridx = (int64_t) it.get_group(0);
        const int d = (int) it.get_local_id(1);
        const int64_t tq_rel = ridx / a.n_head, h = ridx % a.n_head;
        float m_max = -INFINITY;
        for (int s = 0; s < n_splits; ++s) {
            const float ms = part_ml[((size_t) s * (size_t) n_out_rows + (size_t) ridx) * 2u];
            m_max = sycl::fmax(m_max, ms);
        }
        float l_tot = 0.0f;
        float acc = 0.0f;
        if (m_max > -INFINITY) {
            for (int s = 0; s < n_splits; ++s) {
                const size_t base_ml = ((size_t) s * (size_t) n_out_rows + (size_t) ridx) * 2u;
                const float ms = part_ml[base_ml];
                const float ls = part_ml[base_ml + 1u];
                if (ms > -INFINITY && ls > 0.0f) {
                    const float w = sycl::exp(ms - m_max);
                    l_tot += ls * w;
                    acc = sycl::fma(w, part_o[((size_t) s * (size_t) n_out_rows + (size_t) ridx) * D + d], acc);
                }
            }
        }
        const float val = l_tot > 0.0f ? acc / l_tot : 0.0f;
        const int64_t to = tq_rel * a.out_ld + h * D + d;
        if (a.out_f32) static_cast<float*>(a.out)[to] = val;
        else static_cast<sycl::half*>(a.out)[to] = sycl::half(val);
        if (d == 0 && a.lse != nullptr)
            a.lse[ridx] = l_tot > 0.0f ? m_max + sycl::log(l_tot) : -INFINITY;
    }
};

// Shared-KV tile multi-query decode kernel for Intel XMX (P=0, 1) and NVIDIA TensorCore (P=2).
// Q is staged one TM x TK tile at a time through st, shrinking SG_BYTES so up to 4 sub-groups fit in 48 KiB SLM
// (NVIDIA) and 8-16 sub-groups fit in 128 KiB SLM (Intel Xe2) alongside the shared K/V chunk.
template<int P, int D, int F>
struct DecodeSplitKernel {
    using Ops = typename Path<P>::Ops;
    static constexpr int CH = D > 128 ? 32 : 64;
    static constexpr int TM = Ops::TM, TN = Ops::TN, TK = Ops::TK, SG = Ops::SG;
    static constexpr int L = SG / TM;
    static constexpr int CW = CH / L;
    static constexpr int NT = D / TN;
    static constexpr int SLD = CH + 4, PLD = CH + 8, KLD = D + 8;
    static constexpr int SREG = std::max(TM * SLD, std::max(TM * TN, TM * TK / 2));
    static_assert(SG % TM == 0 && CW % 8 == 0, "the softmax's rows split evenly over the lanes, 8 columns at a time");
    // For D > 128 on Intel XMX (P=0, 1), stage Q in SLM so the kk loop stays non-unrolled and IGC keeps 0 B GRF spill
    // within 256 GRFs (otherwise 16 unrolled SLM joint_matrix_load partial-defs spill ~12-18 KiB on Xe2).
    static constexpr bool Q_IN_REG = (P == 2 || D <= 128);
    static constexpr size_t SG_BYTES = (size_t) SREG * 4 + (size_t) TM * PLD * 2 + (size_t) 2 * TM * 4 +
                                       (Q_IN_REG ? 0u : (size_t) TM * D * 2);
    static constexpr size_t WG_BYTES = (size_t) 2 * CH * KLD * 2;

    FlashAttnArgs a;
    int64_t row0, row_hi;
    int n_splits;
    int64_t n_out_rows;
    const uint16_t* k_f16;
    const uint16_t* v_f16;
    const int32_t* pt_f16;
    float* part_o;
    float* part_ml;
    sycl::local_accessor<sycl::half, 1> ps;
    sycl::local_accessor<float, 1> st;
    sycl::local_accessor<float, 1> rows;
    sycl::local_accessor<sycl::half, 1> kv;
    sycl::local_accessor<sycl::half, 1> qslm;

    auto get(syclex::properties_tag) const {
        if constexpr (P == 0)
            return syclex::properties{sycl::ext::intel::experimental::grf_size<256>,
                                      syclex::sub_group_size<STRATA_SUB_GROUP(SG)>};
        else
            return syclex::properties{syclex::sub_group_size<STRATA_SUB_GROUP(SG)>};
    }

    int64_t lim_of(int64_t t) const {
        return t >= a.rows ? 0 : t < a.n_causal ? (a.key_lim ? (int64_t) a.key_lim[t] : a.pos0 + t + 1) : a.keys;
    }
    int64_t from_of(int64_t t) const {
        const int64_t f = a.window > 0 && t < a.n_causal ? a.pos0 + t + 1 - a.window : 0;
        return f > 0 ? f : 0;
    }

    void gather(sycl::nd_item<2> it, int64_t c0, int64_t end, int64_t g, sycl::half* K, sycl::half* V) const {
        const int t = (int) it.get_local_linear_id(), nt = (int) it.get_local_range(1);
        const int ps_ = (int) a.page_size;
        if constexpr (F == kFmtF16) {
            for (int i = t; i < CH * D / 8; i += nt) {
                const int j = i / (D / 8), dd = (i - j * (D / 8)) * 8;
                const int64_t c = c0 + j;
                h8 kk(0), vv(0);
                if (c < end) {
                    const int64_t off = pt_f16 == nullptr
                                            ? c * a.kv_ld + g * D + dd
                                            : (((int64_t) pt_f16[c / ps_] * a.n_kv + g) * ps_ + c % ps_) * D + dd;
                    kk = *reinterpret_cast<const h8*>(k_f16 + off);
                    vv = *reinterpret_cast<const h8*>(v_f16 + off);
                }
                *reinterpret_cast<h8*>(K + (size_t) j * KLD + dd) = kk;
                *reinterpret_cast<h8*>(V + (size_t) j * KLD + dd) = vv;
            }
        } else if constexpr (F == kFmtI8 || F == kFmtI4r) {
            const QsaAttnPools& p = a.pools;
            for (int i = t; i < CH * D / 8; i += nt) {
                const int j = i / (D / 8), dd = (i - j * (D / 8)) * 8;
                const int64_t c = c0 + j;
                h8 kk(0), vv(0);
                if (c < end) {
                    const int64_t row = ((int64_t) p.page_table[c / ps_] * a.n_kv + g) * ps_ + c % ps_;
                    if constexpr (F == kFmtI4r) {
                        kk = i4r_or_sink_row8<D>(p.k_i4r, p.i4r_bits, p.k_sink, c, g, a.n_kv, row, dd,
                                                 p.kv_sink_tokens, false);
                        vv = i4r_or_sink_row8<D>(p.v_i4r, p.i4r_bits, p.v_sink, c, g, a.n_kv, row, dd,
                                                 p.kv_sink_tokens, true);
                    } else {
                        kk = i8_row8<D>(p.k_q, p.k_scale, row, dd);
                        vv = i8_row8<D>(p.v_q, p.v_scale, row, dd);
                    }
                }
                *reinterpret_cast<h8*>(K + (size_t) j * KLD + dd) = kk;
                *reinterpret_cast<h8*>(V + (size_t) j * KLD + dd) = vv;
            }
        } else {
            const QsaAttnPools& p = a.pools;
            constexpr int NB = D / QK4_0;
            for (int i = t; i < CH * NB; i += nt) {
                const int j = i / NB, b = i - j * NB;
                const int64_t c = c0 + j;
                sycl::half* dk = K + (size_t) j * KLD + (size_t) b * QK4_0;
                sycl::half* dv = V + (size_t) j * KLD + (size_t) b * QK4_0;
                if (c < end) {
                    const int64_t row = ((int64_t) p.page_table[c / ps_] * a.n_kv + g) * ps_ + c % ps_;
                    q4_block32<D>(p.v_q4, row, b, dv);
                    if constexpr (F == kFmtQ4) {
                        q4_block32<D>(p.k_q4, row, b, dk);
                    } else {
                        #pragma unroll
                        for (int k = 0; k < 4; ++k)
                            *reinterpret_cast<h8*>(dk + (size_t) k * 8) = i8_row8<D>(p.k_q, p.k_scale, row,
                                                                                     b * QK4_0 + k * 8);
                    }
                } else {
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        *reinterpret_cast<h8*>(dk + (size_t) k * 8) = h8(0);
                        *reinterpret_cast<h8*>(dv + (size_t) k * 8) = h8(0);
                    }
                }
            }
        }
    }

    void operator()(sycl::nd_item<2> it) const {
#if defined(__SYCL_DEVICE_ONLY__)
        if constexpr (!built(P)) {
            return;
        } else {
        constexpr float TAU = 8.0f;
        sycl::sub_group sg = it.get_sub_group();
        const int g = (int) sg.get_group_linear_id(), lane = (int) sg.get_local_linear_id();
        const int nsg = (int) (it.get_local_range(1) / SG);
        const int64_t g0 = (int64_t) it.get_group(0);
        const int64_t kvh = g0 / n_splits, sp = g0 % n_splits;
        const int64_t G = a.n_head / a.n_kv;
        const int64_t wg0 = row0 + (int64_t) it.get_group(1) * nsg * TM, my0 = wg0 + (int64_t) g * TM;
        const bool active = my0 < row_hi;
        auto query_of = [&](int64_t row) { return row / G; };
        auto head_of = [&](int64_t row) { return kvh * G + row % G; };
        const size_t soff = (size_t) g * SREG, poff = (size_t) g * TM * PLD, roff = (size_t) g * 2 * TM;
        sycl::half* K = at(kv, 0).get();
        sycl::half* V = K + (size_t) CH * KLD;

        for (int e = lane; e < TM; e += SG) {
            rows[roff + e] = -INFINITY;
            rows[roff + TM + e] = 0.0f;
        }
        const int64_t last = std::min(row_hi, wg0 + (int64_t) nsg * TM) - 1;
        const int64_t wg_end = wg0 < row_hi ? lim_of(query_of(last)) : 0;
        const int64_t wg_begin = wg0 < row_hi ? from_of(query_of(wg0)) / CH * CH : 0;
        const int64_t total_chunks = wg_end > wg_begin ? (wg_end - wg_begin + CH - 1) / CH : 0;
        const int64_t cps = (total_chunks + n_splits - 1) / n_splits;
        const int64_t c_start = std::min(total_chunks, sp * cps);
        const int64_t c_end = std::min(total_chunks, c_start + cps);
        const int64_t j_start = wg_begin + c_start * CH;
        const int64_t j_end = std::min(wg_end, wg_begin + c_end * CH);

        if (j_start >= j_end) {
            if (!active) return;
            if (n_splits > 1) {
                for (int rr = lane; rr < TM; rr += SG) {
                    const int64_t row = my0 + rr, tq = query_of(row);
                    if (row < row_hi && tq >= a.first && tq < a.row_end) {
                        const int64_t ridx = (tq - a.first) * a.n_head + head_of(row);
                        const size_t base_ml = ((size_t) sp * (size_t) n_out_rows + (size_t) ridx) * 2u;
                        part_ml[base_ml] = -INFINITY;
                        part_ml[base_ml + 1u] = 0.0f;
                    }
                }
            } else {
                if (a.lse != nullptr)
                    for (int rr = lane; rr < TM; rr += SG) {
                        const int64_t row = my0 + rr, tq = query_of(row);
                        if (row < row_hi && tq >= a.first && tq < a.row_end)
                            a.lse[(tq - a.first) * a.n_head + head_of(row)] = -INFINITY;
                    }
                for (int e = lane; e < TM * D; e += SG) {
                    const int64_t row = my0 + e / D, tq = query_of(row);
                    if (row < row_hi && tq >= a.first && tq < a.row_end) {
                        const int64_t to = (tq - a.first) * a.out_ld + head_of(row) * D + e % D;
                        if (a.out_f32) static_cast<float*>(a.out)[to] = 0.0f;
                        else static_cast<sycl::half*>(a.out)[to] = sycl::half(0.0f);
                    }
                }
            }
            return;
        }

        // Load Q into matrix registers (Q_IN_REG) or per-sub-group SLM (D > 128 on Intel XMX, 0 GRF spill).
        typename Ops::A qa[Q_IN_REG ? D / TK : 1];
        const size_t qoff = (size_t) g * TM * D;
        if (active) {
            if constexpr (Q_IN_REG) {
                sycl::half* qh = reinterpret_cast<sycl::half*>(at(st, soff).get());
                for (int kk = 0; kk < D / TK; ++kk) {
                    for (int e = lane; e < TM * TK; e += SG) {
                        const int rr = e / TK, cc = e % TK;
                        const int64_t row = my0 + rr, tq = query_of(row);
                        float x = 0.0f;
                        if (row < row_hi && tq < a.rows) {
                            const int64_t off = tq * a.q_ld + head_of(row) * D + (int64_t) kk * TK + cc;
                            x = a.q32 != nullptr ? a.q32[off] : (float) sycl::bit_cast<sycl::half>(a.q[off]);
                        }
                        qh[e] = sycl::half(x);
                    }
                    sycl::group_barrier(sg);
                    Ops::load(sg, qa[kk], sycl::address_space_cast<sycl::access::address_space::local_space,
                                                                    sycl::access::decorated::no>(qh), TK);
                    sycl::group_barrier(sg);
                }
            } else {
                sycl::half* qh = at(qslm, qoff).get();
                for (int e = lane; e < TM * D; e += SG) {
                    const int rr = e / D, cc = e % D;
                    const int64_t row = my0 + rr, tq = query_of(row);
                    float x = 0.0f;
                    if (row < row_hi && tq < a.rows) {
                        const int64_t off = tq * a.q_ld + head_of(row) * D + cc;
                        x = a.q32 != nullptr ? a.q32[off] : (float) sycl::bit_cast<sycl::half>(a.q[off]);
                    }
                    qh[e] = sycl::half(x);
                }
                sycl::group_barrier(sg);
            }
        }
        typename Ops::C o[NT];
        for (int nt = 0; nt < NT; ++nt) Ops::zero(sg, o[nt]);
        const int r = lane / L, part = lane % L;
        const int64_t lim = my0 + r < row_hi ? std::min(j_end, lim_of(query_of(my0 + r))) : 0;
        const int64_t from = my0 + r < row_hi ? from_of(query_of(my0 + r)) : 0;
        sycl::group_barrier(sg);

        for (int64_t j0 = j_start; j0 < j_end; j0 += CH) {
            sycl::group_barrier(it.get_group());
            gather(it, j0, j_end, kvh, K, V);
            sycl::group_barrier(it.get_group());
            if (!active) continue;
            #pragma clang loop unroll(disable)
            for (int nt = 0; nt < CH / TN; ++nt) {
                typename Ops::C c;
                Ops::zero(sg, c);
                if constexpr (Q_IN_REG) {
                    for (int kk = 0; kk < D / TK; ++kk) {
                        typename Ops::Bc b;
                        Ops::load(sg, b, at(kv, (size_t) nt * TN * KLD + (size_t) kk * TK), KLD);
                        Ops::mad(sg, c, qa[kk], b);
                    }
                } else {
                    #pragma clang loop unroll(disable)
                    for (int kk = 0; kk < D / TK; ++kk) {
                        typename Ops::A qtile;
                        typename Ops::Bc b;
                        Ops::load(sg, qtile, at(qslm, qoff + (size_t) kk * TK), D);
                        Ops::load(sg, b, at(kv, (size_t) nt * TN * KLD + (size_t) kk * TK), KLD);
                        Ops::mad(sg, c, qtile, b);
                    }
                }
                Ops::store(sg, c, at(st, soff + (size_t) nt * TN), SLD);
            }
            sycl::group_barrier(sg);
            float s[CW];
            float mx_ = -INFINITY;
            const int c0 = part * CW;
            for (int i = 0; i < CW; i += 4) {
                const auto v = *reinterpret_cast<const sycl::vec<float, 4>*>(&st[soff + (size_t) r * SLD + c0 + i]);
                for (int u = 0; u < 4; ++u) {
                    const int64_t key = j0 + c0 + i + u;
                    s[i + u] = key < lim && key >= from ? v[u] * a.scale : -INFINITY;
                    mx_ = sycl::fmax(mx_, s[i + u]);
                }
            }
            for (int off = 1; off < L; off <<= 1) mx_ = sycl::fmax(mx_, strata_shfl_xor(sg, mx_, off));
            const float m_old = rows[roff + r];
            const bool move = mx_ > m_old + TAU || (m_old == -INFINITY && mx_ > -INFINITY);
            const float m_new = move ? mx_ : m_old;
            if (sycl::any_of_group(sg, move)) {
                const float corr = move && m_old > -INFINITY ? sycl::exp(m_old - m_new) : 1.0f;
                sycl::group_barrier(sg);
                if (part == 0) rows[roff + TM + r] *= corr;
                float f[TM];
                for (int i = 0; i < TM; ++i) f[i] = sycl::select_from_group(sg, corr, (size_t) i * L);
                for (int nt = 0; nt < NT; ++nt) {
                    Ops::store(sg, o[nt], at(st, soff), TN);
                    sycl::group_barrier(sg);
                    for (int e = lane; e < TM * TN; e += SG) st[soff + e] *= f[e / TN];
                    sycl::group_barrier(sg);
                    Ops::load_acc(sg, o[nt], at(st, soff), TN);
                    sycl::group_barrier(sg);
                }
            }
            float sum = 0.0f;
            for (int i = 0; i < CW; i += 8) {
                sycl::vec<sycl::half, 8> pv;
                for (int u = 0; u < 8; ++u) {
                    const float p = m_new == -INFINITY ? 0.0f : sycl::native::exp(s[i + u] - m_new);
                    sum += p;
                    pv[u] = sycl::half(p);
                }
                *reinterpret_cast<sycl::vec<sycl::half, 8>*>(&ps[poff + (size_t) r * PLD + c0 + i]) = pv;
            }
            for (int off = 1; off < L; off <<= 1) sum += strata_shfl_xor(sg, sum, off);
            if (part == 0) {
                rows[roff + r] = m_new;
                rows[roff + TM + r] += sum;
            }
            sycl::group_barrier(sg);
            if constexpr (P == 0 || P == 1) {
                #pragma clang loop unroll(disable)
                for (int kc = 0; kc < CH / TK; ++kc) {
                    typename Ops::A pa;
                    Ops::load(sg, pa, at(ps, poff + (size_t) kc * TK), PLD);
                    for (int nt = 0; nt < NT; ++nt) {
                        typename Ops::Br b;
                        Ops::load(sg, b, at(kv, (size_t) CH * KLD + (size_t) kc * TK * KLD + (size_t) nt * TN), KLD);
                        Ops::mad(sg, o[nt], pa, b);
                    }
                }
            } else {
                for (int nt = 0; nt < NT; ++nt) {
                    for (int kc = 0; kc < CH / TK; ++kc) {
                        typename Ops::A pa;
                        typename Ops::Br b;
                        Ops::load(sg, pa, at(ps, poff + (size_t) kc * TK), PLD);
                        Ops::load(sg, b, at(kv, (size_t) CH * KLD + (size_t) kc * TK * KLD + (size_t) nt * TN), KLD);
                        Ops::mad(sg, o[nt], pa, b);
                    }
                }
            }
            sycl::group_barrier(sg);
        }
        if (!active) return;
        if (n_splits > 1) {
            for (int rr = lane; rr < TM; rr += SG) {
                const int64_t row = my0 + rr, tq = query_of(row);
                if (row < row_hi && tq >= a.first && tq < a.row_end) {
                    const int64_t ridx = (tq - a.first) * a.n_head + head_of(row);
                    const size_t base_ml = ((size_t) sp * (size_t) n_out_rows + (size_t) ridx) * 2u;
                    part_ml[base_ml] = rows[roff + rr];
                    part_ml[base_ml + 1u] = rows[roff + TM + rr];
                }
            }
            for (int pass = 0; pass < NT; ++pass) {
                Ops::store(sg, o[pass], at(st, soff), TN);
                sycl::group_barrier(sg);
                for (int e = lane; e < TM * TN; e += SG) {
                    const int rr = e / TN;
                    const int64_t row = my0 + rr, tq = query_of(row);
                    if (row < row_hi && tq >= a.first && tq < a.row_end) {
                        const int64_t ridx = (tq - a.first) * a.n_head + head_of(row);
                        part_o[((size_t) sp * (size_t) n_out_rows + (size_t) ridx) * D + (size_t) pass * TN +
                               (size_t) (e % TN)] = st[soff + e];
                    }
                }
                sycl::group_barrier(sg);
            }
        } else {
            if (a.lse != nullptr)
                for (int rr = lane; rr < TM; rr += SG) {
                    const int64_t row = my0 + rr, tq = query_of(row);
                    if (row < row_hi && tq >= a.first && tq < a.row_end) {
                        const float l = rows[roff + TM + rr];
                        a.lse[(tq - a.first) * a.n_head + head_of(row)] =
                            l > 0.0f ? rows[roff + rr] + sycl::log(l) : -INFINITY;
                    }
                }
            for (int pass = 0; pass < NT; ++pass) {
                Ops::store(sg, o[pass], at(st, soff), TN);
                sycl::group_barrier(sg);
                for (int e = lane; e < TM * TN; e += SG) {
                    const int rr = e / TN;
                    const int64_t row = my0 + rr, tq = query_of(row);
                    if (row < row_hi && tq >= a.first && tq < a.row_end) {
                        const float l = rows[roff + TM + rr];
                        const float x = l > 0.0f ? st[soff + e] / l : 0.0f;
                        const int64_t to = (tq - a.first) * a.out_ld + head_of(row) * D + pass * TN + e % TN;
                        if (a.out_f32) static_cast<float*>(a.out)[to] = x;
                        else static_cast<sycl::half*>(a.out)[to] = sycl::half(x);
                    }
                }
                sycl::group_barrier(sg);
            }
        }
        }
#else
        (void) it;
#endif
    }
};

// Shared-KV tile multi-query decode kernel for RDNA3/RDNA4 WMMA (P=3) with Split-KV support.
template<int D, int F>
struct DecodeSplitWmmaKernel {
    static constexpr int BK = 32, DT = D / 16, CT = BK / 16;
    static constexpr int KS = D + 8, VS = BK + 8, PS = BK + 8;
    static constexpr size_t WG_BYTES = (size_t) (BK * KS + D * VS) * 2, WAVE_BYTES = (size_t) 16 * PS * 2;
    FlashAttnArgs a;
    int64_t row0, row_hi;
    int n_splits;
    int64_t n_out_rows;
    float* part_o;
    float* part_ml;
    sycl::local_accessor<uint16_t, 1> ks, vs, ps;

    int64_t lim_of(int64_t t) const {
        return t >= a.rows ? 0 : t < a.n_causal ? (a.key_lim ? (int64_t) a.key_lim[t] : a.pos0 + t + 1) : a.keys;
    }
    int64_t from_of(int64_t t) const {
        const int64_t f = a.window > 0 && t < a.n_causal ? a.pos0 + t + 1 - a.window : 0;
        return f > 0 ? f : 0;
    }
    void kv8(int64_t c, int64_t g, int dd, h8& k8, h8& v8) const {
        if constexpr (F < 0) {
            const int64_t off = a.page_table == nullptr
                                    ? c * a.kv_ld + g * D
                                    : (((int64_t) a.page_table[c / a.page_size] * a.n_kv + g) * a.page_size +
                                       c % a.page_size) * D;
            k8 = *reinterpret_cast<const h8*>(a.k + off + dd);
            v8 = *reinterpret_cast<const h8*>(a.v + off + dd);
        } else {
            const QsaAttnPools& p = a.pools;
            const int64_t row = ((int64_t) p.page_table[c / a.page_size] * a.n_kv + g) * a.page_size + c % a.page_size;
            if constexpr (F == kFmtF16) {
                k8 = *reinterpret_cast<const h8*>(p.k_pool + row * D + dd);
                v8 = *reinterpret_cast<const h8*>(p.v_pool + row * D + dd);
            } else if constexpr (F == kFmtI8) {
                k8 = i8_row8<D>(p.k_q, p.k_scale, row, dd);
                v8 = i8_row8<D>(p.v_q, p.v_scale, row, dd);
            } else if constexpr (F == kFmtI4r) {
                k8 = i4r_or_sink_row8<D>(p.k_i4r, p.i4r_bits, p.k_sink, c, g, a.n_kv, row, dd, p.kv_sink_tokens,
                                         false);
                v8 = i4r_or_sink_row8<D>(p.v_i4r, p.i4r_bits, p.v_sink, c, g, a.n_kv, row, dd, p.kv_sink_tokens,
                                         true);
            } else if constexpr (F == kFmtTcq) {
                if (p.tc_ring != nullptr && c >= tcq::ring_coded(p.tc_ring, D, p.tc_ring_kv)) {
                    const int kr = tcq::ring_row(0, (int) (c % kTcqRing), (int) g, p.tc_ring_kv),
                              vr = kr + kTcqRing * p.tc_ring_kv;
                    k8 = i8_row8<D>(tcq::ring_codes(p.tc_ring, 0, D), tcq::ring_scales(p.tc_ring, 0, D, p.tc_ring_kv),
                                    kr, dd);
                    v8 = i8_row8<D>(tcq::ring_codes(p.tc_ring, 0, D), tcq::ring_scales(p.tc_ring, 0, D, p.tc_ring_kv),
                                    vr, dd);
                } else {
                    k8 = tcq_row8<D>(p.k_tc, p.tc_bits, row, dd);
                    v8 = tcq_row8<D>(p.v_tc, p.tc_bits, row, dd);
                }
            } else {
                k8 = F == kFmtQ4 ? q4_row8<D>(p.k_q4, row, dd) : i8_row8<D>(p.k_q, p.k_scale, row, dd);
                v8 = q4_row8<D>(p.v_q4, row, dd);
            }
        }
    }

    auto get(syclex::properties_tag) const { return syclex::properties{syclex::sub_group_size<STRATA_SUB_GROUP(32)>}; }

    void operator()(sycl::nd_item<2> it) const {
#if STRATA_AMD_WMMA
        namespace w = xe::wmma;
        using frag = w::h16;
        constexpr float NEG = -INFINITY;
        const auto sg = it.get_sub_group();
        const int t = (int) it.get_local_id(1), nt = (int) it.get_local_range(1);
        const int wave = t / 32, lane = t % 32, lo = lane & 15, hi = lane >> 4, nw = nt / 32;
        const int64_t g0 = (int64_t) it.get_group(0);
        const int64_t kvh = g0 / n_splits, sp = g0 % n_splits;
        const int64_t G = a.n_head / a.n_kv;
        const int64_t wg0 = row0 + (int64_t) it.get_group(1) * nw * 16, my0 = wg0 + (int64_t) wave * 16;
        const int64_t wg_end = wg0 < row_hi ? lim_of((std::min(row_hi, wg0 + (int64_t) nw * 16) - 1) / G) : 0;
        const int64_t wg_begin = wg0 < row_hi ? from_of(wg0 / G) / BK * BK : 0;
        const int64_t total_chunks = wg_end > wg_begin ? (wg_end - wg_begin + BK - 1) / BK : 0;
        const int64_t cps = (total_chunks + n_splits - 1) / n_splits;
        const int64_t c_start = std::min(total_chunks, sp * cps);
        const int64_t c_end = std::min(total_chunks, c_start + cps);
        const int64_t j_start = wg_begin + c_start * BK;
        const int64_t j_end = std::min(wg_end, wg_begin + c_end * BK);

        if (j_start >= j_end) {
            if (my0 >= row_hi) return;
            if (n_splits > 1) {
                if (lo == 0)
                    for (int e = 0; e < 8; ++e) {
                        const int64_t r = my0 + w::row_of(hi, e), tq = r / G;
                        if (r < row_hi && tq >= a.first && tq < a.row_end) {
                            const int64_t ridx = (tq - a.first) * a.n_head + kvh * G + r % G;
                            const size_t base_ml = ((size_t) sp * (size_t) n_out_rows + (size_t) ridx) * 2u;
                            part_ml[base_ml] = NEG;
                            part_ml[base_ml + 1u] = 0.0f;
                        }
                    }
            } else {
                if (a.lse != nullptr && lo == 0)
                    for (int e = 0; e < 8; ++e) {
                        const int64_t r = my0 + w::row_of(hi, e), tq = r / G;
                        if (r < row_hi && tq >= a.first && tq < a.row_end)
                            a.lse[(tq - a.first) * a.n_head + kvh * G + r % G] = NEG;
                    }
                for (int k = 0; k < DT; ++k)
                    for (int e = 0; e < 8; ++e) {
                        const int64_t r = my0 + w::row_of(hi, e), tq = r / G;
                        if (r >= row_hi || tq < a.first || tq >= a.row_end) continue;
                        const int64_t to = (tq - a.first) * a.out_ld + (kvh * G + r % G) * D + (int64_t) (k * 16) + lo;
                        if (a.out_f32) static_cast<float*>(a.out)[to] = 0.0f;
                        else static_cast<sycl::half*>(a.out)[to] = sycl::half(0.0f);
                    }
            }
            return;
        }

        uint16_t* K = ks.get_multi_ptr<sycl::access::decorated::no>().get();
        uint16_t* Vt = vs.get_multi_ptr<sycl::access::decorated::no>().get();
        uint16_t* P = ps.get_multi_ptr<sycl::access::decorated::no>().get() + (size_t) wave * 16 * PS;
        auto frag_at = [](const uint16_t* p) { return *reinterpret_cast<const frag*>(p); };
        const bool q32 = a.q32 != nullptr, LO = q32 && D <= 128;
        const float sscale = q32 ? 1.0f : a.scale;
        frag qh[DT], ql[D <= 128 ? DT : 1];
        {
            const int64_t r = my0 + lo, tq = r / G, h = kvh * G + r % G;
            const bool live = r < row_hi && tq < a.rows;
            for (int k = 0; k < DT; ++k)
                for (int e = 0; e < w::KN; ++e) {
                    const int64_t off = tq * a.q_ld + h * D + (int64_t) (k * 16) + (int64_t) (hi * w::KOFF) + e;
                    const float v = !live ? 0.0f : q32 ? a.q32[off] * a.scale
                                                       : (float) sycl::bit_cast<sycl::half>(a.q[off]);
                    const _Float16 vh = (_Float16) v;
                    qh[k][e] = vh;
                    if constexpr (D <= 128) ql[k][e] = (_Float16) (v - (float) vh);
                }
        }
        float m[8], l[8];
        w::fv8 o[DT];
        for (int e = 0; e < 8; ++e) { m[e] = NEG; l[e] = 0.0f; }
        for (int k = 0; k < DT; ++k) o[k] = w::fv8{0, 0, 0, 0, 0, 0, 0, 0};
        int64_t lim[8], from[8];
        for (int e = 0; e < 8; ++e) {
            const int64_t r = my0 + w::row_of(hi, e);
            lim[e] = r < row_hi ? std::min(j_end, lim_of(r / G)) : 0;
            from[e] = r < row_hi ? from_of(r / G) : 0;
        }
        for (int64_t c0 = j_start; c0 < j_end; c0 += BK) {
            sycl::group_barrier(it.get_group());
            for (int i = t; i < BK * D / 8; i += nt) {
                const int j = i / (D / 8), dd = (i - j * (D / 8)) * 8;
                const int64_t c = c0 + j;
                h8 k8(0), v8(0);
                if (c < j_end) kv8(c, kvh, dd, k8, v8);
                *reinterpret_cast<h8*>(K + (ptrdiff_t) (j * KS) + dd) = k8;
                for (int e = 0; e < 8; ++e) Vt[(dd + e) * VS + j] = v8[e];
            }
            sycl::group_barrier(it.get_group());
            w::fv8 sc[CT];
            for (int ct = 0; ct < CT; ++ct) {
                w::C acc;
                acc.v = w::fv8{0, 0, 0, 0, 0, 0, 0, 0};
                for (int k = 0; k < DT; ++k) {
                    w::Bc<sycl::half> b;
                    b.v = frag_at(K + (ptrdiff_t) ((ct * 16 + lo) * KS) + (ptrdiff_t) (k * 16) + (ptrdiff_t) (hi * w::KOFF));
                    w::A<sycl::half> qa, qb;
                    qa.v = qh[k];
                    w::mad(sg, acc, qa, b, acc);
                    if (LO) {
                        qb.v = ql[k < (D <= 128 ? DT : 1) ? k : 0];
                        w::mad(sg, acc, qb, b, acc);
                    }
                }
                sc[ct] = acc.v;
            }
            float alpha[8];
            for (int e = 0; e < 8; ++e) {
                float mx = m[e];
                for (int ct = 0; ct < CT; ++ct) {
                    const int64_t c = c0 + (int64_t) (ct * 16) + lo;
                    sc[ct][e] = c < lim[e] && c >= from[e] ? sc[ct][e] * sscale : NEG;
                    mx = sycl::fmax(mx, sc[ct][e]);
                }
                for (int x = 1; x < 16; x <<= 1) mx = sycl::fmax(mx, strata_shfl_xor(sg, mx, x));
                alpha[e] = m[e] == NEG ? 0.0f : sycl::exp(m[e] - mx);
                float sum = 0.0f;
                for (int ct = 0; ct < CT; ++ct) {
                    const _Float16 p = (_Float16) (sc[ct][e] == NEG ? 0.0f : sycl::exp(sc[ct][e] - mx));
                    P[w::row_of(hi, e) * PS + ct * 16 + lo] = sycl::bit_cast<uint16_t>(p);
                    sum += (float) p;
                }
                for (int x = 1; x < 16; x <<= 1) sum += strata_shfl_xor(sg, sum, x);
                l[e] = l[e] * alpha[e] + sum;
                m[e] = mx;
            }
            sycl::group_barrier(sg);
            for (int k = 0; k < DT; ++k) {
                for (int e = 0; e < 8; ++e) o[k][e] *= alpha[e];
                for (int k0 = 0; k0 < BK; k0 += 16) {
                    w::A<sycl::half> pa;
                    w::Bc<sycl::half> b;
                    w::C acc;
                    pa.v = frag_at(P + (ptrdiff_t) (lo * PS) + k0 + (ptrdiff_t) (hi * w::KOFF));
                    b.v = frag_at(Vt + (ptrdiff_t) ((k * 16 + lo) * VS) + k0 + (ptrdiff_t) (hi * w::KOFF));
                    acc.v = o[k];
                    w::mad(sg, acc, pa, b, acc);
                    o[k] = acc.v;
                }
            }
        }
        if (my0 >= row_hi) return;
        if (n_splits > 1) {
            if (lo == 0)
                for (int e = 0; e < 8; ++e) {
                    const int64_t r = my0 + w::row_of(hi, e), tq = r / G;
                    if (r < row_hi && tq >= a.first && tq < a.row_end) {
                        const int64_t ridx = (tq - a.first) * a.n_head + kvh * G + r % G;
                        const size_t base_ml = ((size_t) sp * (size_t) n_out_rows + (size_t) ridx) * 2u;
                        part_ml[base_ml] = m[e];
                        part_ml[base_ml + 1u] = l[e];
                    }
                }
            for (int k = 0; k < DT; ++k)
                for (int e = 0; e < 8; ++e) {
                    const int64_t r = my0 + w::row_of(hi, e), tq = r / G;
                    if (r >= row_hi || tq < a.first || tq >= a.row_end) continue;
                    const int64_t ridx = (tq - a.first) * a.n_head + kvh * G + r % G;
                    part_o[((size_t) sp * (size_t) n_out_rows + (size_t) ridx) * D + (int64_t) (k * 16) + lo] = o[k][e];
                }
        } else {
            if (a.lse != nullptr && lo == 0)
                for (int e = 0; e < 8; ++e) {
                    const int64_t r = my0 + w::row_of(hi, e), tq = r / G;
                    if (r < row_hi && tq >= a.first && tq < a.row_end)
                        a.lse[(tq - a.first) * a.n_head + kvh * G + r % G] =
                            l[e] > 0.0f ? m[e] + sycl::log(l[e]) : NEG;
                }
            for (int k = 0; k < DT; ++k)
                for (int e = 0; e < 8; ++e) {
                    const int64_t r = my0 + w::row_of(hi, e), tq = r / G;
                    if (r >= row_hi || tq < a.first || tq >= a.row_end) continue;
                    const float x = l[e] > 0.0f ? o[k][e] / l[e] : 0.0f;
                    const int64_t to = (tq - a.first) * a.out_ld + (kvh * G + r % G) * D + (int64_t) (k * 16) + lo;
                    if (a.out_f32) static_cast<float*>(a.out)[to] = x;
                    else static_cast<sycl::half*>(a.out)[to] = sycl::half(x);
                }
        }
#else
        (void) it;
#endif
    }
};

// Hardware-independent key-segment split count derived from device compute units and sub-group width.
int decode_splits_for(const sycl::device& d, int sg_width, int nsg, int64_t active_groups, int64_t key_span, int ch) {
    const int64_t chunks = (key_span + ch - 1) / ch;
    constexpr int64_t kMinChunksPerSplit = 4;
    if (chunks < 2 * kMinChunksPerSplit) return 1;
    const int64_t cu = (int64_t) d.get_info<sycl::info::device::max_compute_units>();
    // Sub-group < 32 devices report fine-grained execution units (e.g. XVEs); target 1 resident WG/core (each WG has
    // 8 SGs filling the core and ~81 KiB SLM on D=256, so 2x serialized waves cost 2.1x on B70: 2.9 vs 6.1 ms at 64K).
    // SG == 32 devices report CUs/SMs directly and benefit from 2 WGs/CU.
    const int64_t target_wg =
        sg_width < 32 ? std::max<int64_t>(16, cu / std::max(nsg, 1)) : std::max<int64_t>(16, 2 * cu);
    if (active_groups >= target_wg) return 1;
    const int64_t want = (target_wg + active_groups - 1) / active_groups;
    const int64_t by_chunks = chunks / kMinChunksPerSplit;
    return (int) std::max<int64_t>(1, std::min<int64_t>({want, by_chunks, 64}));
}

int64_t decode_key_span_est(const FlashAttnArgs& a) {
    if (a.n_causal >= a.row_end && a.key_lim == nullptr) {
        const int64_t hi = std::min(a.keys, a.pos0 + a.row_end);
        const int64_t lo = a.window > 0 ? std::max<int64_t>(0, a.pos0 + a.first + 1 - a.window) : 0;
        return std::max<int64_t>(0, hi - lo);
    }
    return a.keys;
}

template<int P, int D, int F>
int decode_nsg_most(const sycl::device& d) {
    using K = DecodeSplitKernel<P, D, F>;
    const size_t local = d.get_info<sycl::info::device::local_mem_size>();
    const size_t wg = d.get_info<sycl::info::device::max_work_group_size>();
    int nsg = 16;
    while (nsg > 1 && ((size_t) nsg * K::SG_BYTES + K::WG_BYTES > local || (size_t) nsg * K::SG > wg)) nsg /= 2;
    return (size_t) nsg * K::SG_BYTES + K::WG_BYTES <= local && (size_t) nsg * K::SG <= wg ? nsg : 0;
}

template<int P, int D, int F>
bool launch_decode_split(sycl::queue& q, const FlashAttnArgs& a) {
    using K = DecodeSplitKernel<P, D, F>;
    const sycl::device dev = q.get_device();
    const int most = decode_nsg_most<P, D, F>(dev);
    if (most == 0) return false;
    const int64_t G = a.n_head / a.n_kv, M = a.row_end - a.first;
    const int64_t row0 = a.first * G, row_hi = a.row_end * G, total_rows = row_hi - row0;
    const int need_sg = (int) ((total_rows + K::TM - 1) / K::TM);
    // Use at least 8 sub-groups on SG<=16 (or 4 on SG==32) when SLM allows, so cooperative SLM K/V loads saturate
    // every execution unit of the core even at M=1..8 (B70 FP16 64K M=8: 8.5 ms at 4 SGs -> ~2.9 ms at 8 SGs).
    const int min_sg = K::SG <= 16 ? 8 : 4;
    int nsg = std::min(most, std::max(need_sg, min_sg));
    const int64_t bq = (int64_t) nsg * K::TM;
    const int64_t row_groups = (total_rows + bq - 1) / bq;
    int n_splits = decode_splits_for(dev, K::SG, nsg, a.n_kv * row_groups, decode_key_span_est(a), K::CH);
    const int64_t n_out_rows = M * a.n_head;
    float* part_o = nullptr;
    float* part_ml = nullptr;
    if (n_splits > 1) {
        const size_t o_floats = (size_t) n_splits * (size_t) n_out_rows * D;
        const size_t ml_floats = (size_t) n_splits * (size_t) n_out_rows * 2u;
        float* buf = decode_split_scratch(q, o_floats + ml_floats);
        if (buf != nullptr) {
            part_o = buf;
            part_ml = buf + o_floats;
        } else {
            n_splits = 1;
        }
    }
    const uint16_t* k_f16 = a.pools_format < 0 ? a.k : a.pools.k_pool;
    const uint16_t* v_f16 = a.pools_format < 0 ? a.v : a.pools.v_pool;
    const int32_t* pt_f16 = a.pools_format < 0 ? a.page_table : a.pools.page_table;
    q.submit([&](sycl::handler& h) {
        K k{a, row0, row_hi, n_splits, n_out_rows, k_f16, v_f16, pt_f16, part_o, part_ml,
            sycl::local_accessor<sycl::half, 1>(sycl::range<1>((size_t) nsg * K::TM * K::PLD), h),
            sycl::local_accessor<float, 1>(sycl::range<1>((size_t) nsg * K::SREG), h),
            sycl::local_accessor<float, 1>(sycl::range<1>((size_t) nsg * 2 * K::TM), h),
            sycl::local_accessor<sycl::half, 1>(sycl::range<1>(K::WG_BYTES / 2), h),
            sycl::local_accessor<sycl::half, 1>(sycl::range<1>(K::Q_IN_REG ? 1u : (size_t) nsg * K::TM * D), h)};
        h.parallel_for(sycl::nd_range<2>({(size_t) (a.n_kv * n_splits), (size_t) row_groups * nsg * K::SG},
                                         {1, (size_t) nsg * K::SG}),
                       k);
    });
    if (n_splits > 1) {
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<2>({(size_t) n_out_rows, (size_t) D}, {1, (size_t) D}),
                           SplitKvCombineKernel<D>{a, part_o, part_ml, n_splits, n_out_rows});
        });
    }
    return true;
}

template<int D, int F>
bool launch_decode_split_wmma(sycl::queue& q, const FlashAttnArgs& a) {
    using K = DecodeSplitWmmaKernel<D, F>;
    const sycl::device dev = q.get_device();
    const int most = wmma_most<D>(dev);
    if (most == 0) return false;
    const int64_t G = a.n_head / a.n_kv, M = a.row_end - a.first;
    const int64_t row0 = a.first * G, row_hi = a.row_end * G, total_rows = row_hi - row0;
    const int need_nw = (int) ((total_rows + 15) / 16);
    int nw = std::min(most, std::max(need_nw, 4));
    const int64_t bq = (int64_t) nw * 16;
    const int64_t row_groups = (total_rows + bq - 1) / bq;
    int n_splits = decode_splits_for(dev, 32, nw, a.n_kv * row_groups, decode_key_span_est(a), K::BK);
    const int64_t n_out_rows = M * a.n_head;
    float* part_o = nullptr;
    float* part_ml = nullptr;
    if (n_splits > 1) {
        const size_t o_floats = (size_t) n_splits * (size_t) n_out_rows * D;
        const size_t ml_floats = (size_t) n_splits * (size_t) n_out_rows * 2u;
        float* buf = decode_split_scratch(q, o_floats + ml_floats);
        if (buf != nullptr) {
            part_o = buf;
            part_ml = buf + o_floats;
        } else {
            n_splits = 1;
        }
    }
    q.submit([&](sycl::handler& h) {
        K k{a, row0, row_hi, n_splits, n_out_rows, part_o, part_ml,
            sycl::local_accessor<uint16_t, 1>(sycl::range<1>((size_t) K::BK * K::KS), h),
            sycl::local_accessor<uint16_t, 1>(sycl::range<1>((size_t) D * K::VS), h),
            sycl::local_accessor<uint16_t, 1>(sycl::range<1>((size_t) nw * 16 * K::PS), h)};
        h.parallel_for(sycl::nd_range<2>({(size_t) (a.n_kv * n_splits), (size_t) row_groups * nw * 32},
                                         {1, (size_t) nw * 32}),
                       k);
    });
    if (n_splits > 1) {
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<2>({(size_t) n_out_rows, (size_t) D}, {1, (size_t) D}),
                           SplitKvCombineKernel<D>{a, part_o, part_ml, n_splits, n_out_rows});
        });
    }
    return true;
}

template<int P, int D>
bool run_decode_split_fmt(sycl::queue& q, const FlashAttnArgs& a) {
    switch (a.pools_format) {
    case -1:
    case kFmtF16: return launch_decode_split<P, D, kFmtF16>(q, a);
    case kFmtI8: return launch_decode_split<P, D, kFmtI8>(q, a);
    case kFmtQ4:
        if constexpr (D == 256) return launch_decode_split<P, D, kFmtQ4>(q, a);
        return false;
    case kFmtK8V4:
        if constexpr (D == 256) return launch_decode_split<P, D, kFmtK8V4>(q, a);
        return false;
    case kFmtI4r: return launch_decode_split<P, D, kFmtI4r>(q, a);
    default: return false;
    }
}

template<int D>
bool run_decode_split_wmma_fmt(sycl::queue& q, const FlashAttnArgs& a) {
    switch (a.pools_format) {
    case -1: return launch_decode_split_wmma<D, -1>(q, a);
    case kFmtF16: return launch_decode_split_wmma<D, kFmtF16>(q, a);
    case kFmtI8: return launch_decode_split_wmma<D, kFmtI8>(q, a);
    case kFmtQ4:
        if constexpr (D == 256) return launch_decode_split_wmma<D, kFmtQ4>(q, a);
        return false;
    case kFmtK8V4:
        if constexpr (D == 256) return launch_decode_split_wmma<D, kFmtK8V4>(q, a);
        return false;
    case kFmtTcq:
        if (a.out_f32) return launch_decode_split_wmma<D, kFmtTcq>(q, a);
        return false;
    case kFmtI4r:
        if (a.out_f32) return launch_decode_split_wmma<D, kFmtI4r>(q, a);
        return false;
    default: return false;
    }
}

template<int D>
bool run_decode_split(sycl::queue& q, const FlashAttnArgs& a, int p) {
    switch (p) {
    case 0: return run_decode_split_fmt<0, D>(q, a);
    case 1: return run_decode_split_fmt<1, D>(q, a);
    case 2: return run_decode_split_fmt<2, D>(q, a);
    case 3: return run_decode_split_wmma_fmt<D>(q, a);
    default: return false;
    }
}

// XESTRATA_FLASH_ATTN_SHARED_KV: 1 (default) enables shared-KV tile multi-query decode for M=1..16 across FP16/INT8/Q4;
// 0 disables it (A/B baseline); "fp16" limits it to FP16 KV only (A/B for per-64-dim INT8 KV).
int decode_shared_kv_mode() {
    static const int mode = [] {
        const char* v = strata::env_get("FLASH_ATTN_SHARED_KV");
        if (v == nullptr || v[0] == '\0') return 1;
        if (v[0] == '0') return 0;
        if (std::string(v) == "fp16") return 2;
        return 1;
    }();
    return mode;
}

// ---- the FMA form, for a GPU without FP16 matrix engines (flash_attn_path -1) and FlashAttnArgs::fma: the plain
// models' former prompt kernel, which ran about 6 TFLOP/s on the RTX 4070 without its tensor cores against the image
// engine's own FMA kernel's 5.4 (16/4 heads of 256, 2,048 queries after 28K cells; 32 heads of 128, 4,096 rows).
// A work-group of 256 work-items takes BQ queries of one KV head: R = BQ x G rows (query, head), Q in local memory as
// FP32 (scaled), the step's BK cells of K and V as FP16, the step's scores (then probabilities) per row.  Local memory
// is read 4 values at a time (Q and the probabilities as float4, K as 4 halves), the rows padded to keep those reads
// aligned and K's rows off one bank.  Scores: work-item t takes cell t % BK of rows t / BK, + NT / BK, ...:
// neighbouring work-items read neighbouring K rows and the same Q row.  Output: work-item t owns column d = t % HD of
// rows t / HD, + NT / HD, ... in registers.  FP16 K and V only, dense or in pages of any size.
constexpr int FMA_NT = 256;   // work-items a work-group

template<int HD, int G, int BQ, int BK, bool F32, bool I4R = false>
struct FmaKernel {
    static constexpr int NT = FMA_NT, R = BQ * G, RS = NT / HD, OPT = R / RS, QS = HD + 4, KS = HD + 4;
    static constexpr int SG = NT / BK, SR = (R + SG - 1) / SG;   // the scores: row groups, rows a work-item
    static_assert(NT % HD == 0 && R % RS == 0 && HD % 8 == 0 && BK % 4 == 0, "the work splits evenly");
    using f4 = sycl::vec<float, 4>;
    using h4 = sycl::vec<uint16_t, 4>;
    FlashAttnArgs a;
    sycl::local_accessor<float, 1> qs, sc, mrow, lrow, arow;
    sycl::local_accessor<uint16_t, 1> ks, vs;

    static float h2f(uint16_t bits) { return (float) sycl::bit_cast<sycl::half>(bits); }
    int64_t lim_of(int64_t t) const {
        return t >= a.rows ? 0 : t < a.n_causal ? (a.key_lim ? (int64_t) a.key_lim[t] : a.pos0 + t + 1) : a.keys;
    }
    // the first key row `t` sees: a sliding window's (pos0 + t + 1 - window) for a causal row, else 0
    int64_t from_of(int64_t t) const {
        const int64_t f = a.window > 0 && t < a.n_causal ? a.pos0 + t + 1 - a.window : 0;
        return f > 0 ? f : 0;
    }

    [[sycl::reqd_work_group_size(1, FMA_NT)]]
    void operator()(sycl::nd_item<2> it) const requires(HD >= 256) { body(it); }
    void operator()(sycl::nd_item<2> it) const requires(HD < 256) { body(it); }

    void body(sycl::nd_item<2> it) const {
        constexpr float NEG = -std::numeric_limits<float>::infinity();
        const int t = (int) it.get_local_id(1);
        const int64_t h = (int64_t) it.get_group(0);   // the KV head
        const int64_t tile_m = a.n_causal > 0
                                   ? (int64_t) (it.get_group_range(1) - 1 - it.get_group(1))
                                   : (int64_t) it.get_group(1);
        const int64_t qbase = a.first + tile_m * BQ;
        const int d = t % HD, r0 = t / HD;
        float* Q = qs.get_multi_ptr<sycl::access::decorated::no>().get();
        float* S = sc.get_multi_ptr<sycl::access::decorated::no>().get();
        float* M = mrow.get_multi_ptr<sycl::access::decorated::no>().get();
        float* L = lrow.get_multi_ptr<sycl::access::decorated::no>().get();
        float* A = arow.get_multi_ptr<sycl::access::decorated::no>().get();
        uint16_t* K = ks.get_multi_ptr<sycl::access::decorated::no>().get();
        uint16_t* V = vs.get_multi_ptr<sycl::access::decorated::no>().get();
        for (int i = t; i < R * HD; i += NT) {
            const int r = i / HD, dd = i - r * HD;
            const int64_t tq = qbase + r / G, off = tq * a.q_ld + (h * G + r % G) * HD + dd;
            const float x = tq >= a.row_end ? 0.0f : a.q32 ? a.q32[off] : h2f(a.q[off]);
            Q[r * QS + dd] = x * a.scale;
        }
        if (t < R) {
            M[t] = NEG;
            L[t] = 0.0f;
        }
        float o[OPT];
        for (int k = 0; k < OPT; ++k) o[k] = 0.0f;
        const int64_t keys = lim_of(sycl::min<int64_t>(qbase + BQ, a.row_end) - 1);   // the block's last query's
        const int j = t % BK, rg = t / BK;
        for (int64_t c0 = from_of(qbase) / BK * BK; c0 < keys; c0 += BK) {
            sycl::group_barrier(it.get_group());   // the last step's K, V and probabilities are read
            for (int i = t; i < BK * HD / 8; i += NT) {   // 8 halves a work-item
                const int jj = i / (HD / 8), dd = (i - jj * (HD / 8)) * 8;
                const int64_t c = c0 + jj;
                h8 kv(0), vv(0);
                if (c < keys) {
                    if constexpr (I4R) {
                        const int64_t row = ((int64_t) a.pools.page_table[c / a.page_size] * a.n_kv + h) * a.page_size +
                                            c % a.page_size;
                        kv = i4r_or_sink_row8<HD>(a.pools.k_i4r, a.pools.i4r_bits, a.pools.k_sink, c, h, a.n_kv, row,
                                                  dd, a.pools.kv_sink_tokens, false);
                        vv = i4r_or_sink_row8<HD>(a.pools.v_i4r, a.pools.i4r_bits, a.pools.v_sink, c, h, a.n_kv, row,
                                                  dd, a.pools.kv_sink_tokens, true);
                    } else {
                        const int64_t row = a.page_table == nullptr
                                                ? c * a.kv_ld + h * HD
                                                : (((int64_t) a.page_table[c / a.page_size] * a.n_kv + h) * a.page_size +
                                                   c % a.page_size) * HD;
                        kv = *reinterpret_cast<const h8*>(a.k + row + dd);
                        vv = *reinterpret_cast<const h8*>(a.v + row + dd);
                    }
                }
                *reinterpret_cast<h4*>(K + (ptrdiff_t) jj * KS + dd) = kv.template swizzle<0, 1, 2, 3>();
                *reinterpret_cast<h4*>(K + (ptrdiff_t) jj * KS + dd + 4) = kv.template swizzle<4, 5, 6, 7>();
                *reinterpret_cast<h8*>(V + (ptrdiff_t) jj * HD + dd) = vv;
            }
            sycl::group_barrier(it.get_group());
            {   // scores, masked past each row's keys
                const int64_t c = c0 + j;
                float acc[SR];
                for (int k = 0; k < SR; ++k) acc[k] = 0.0f;
                for (int dd = 0; dd < HD; dd += 4) {
                    const h4 kh = *reinterpret_cast<const h4*>(K + (ptrdiff_t) j * KS + dd);
                    const float k0 = h2f(kh[0]), k1 = h2f(kh[1]), k2 = h2f(kh[2]), k3 = h2f(kh[3]);
                    for (int k = 0; k < SR; ++k) {
                        const int r = rg + k * SG;
                        if (SR * SG > R && r >= R) break;
                        const f4 qv = *reinterpret_cast<const f4*>(Q + (ptrdiff_t) r * QS + dd);
                        acc[k] = sycl::fma(qv[0], k0, sycl::fma(qv[1], k1, sycl::fma(qv[2], k2, sycl::fma(qv[3], k3, acc[k]))));
                    }
                }
                for (int k = 0; k < SR; ++k) {
                    const int r = rg + k * SG;
                    if (r >= R) break;
                    S[r * BK + j] = c < lim_of(qbase + r / G) && c >= from_of(qbase + r / G) ? acc[k] : NEG;
                }
            }
            sycl::group_barrier(it.get_group());
            if (t < R) {   // the row's online softmax: its new maximum, the old sum's factor, the step's probabilities
                float mx = M[t];
                for (int jj = 0; jj < BK; ++jj) mx = sycl::fmax(mx, S[t * BK + jj]);
                const float f = M[t] == NEG ? 0.0f : sycl::exp(M[t] - mx);
                float sum = 0.0f;
                for (int jj = 0; jj < BK; ++jj) {
                    const float p = S[t * BK + jj] == NEG ? 0.0f : sycl::exp(S[t * BK + jj] - mx);
                    S[t * BK + jj] = p;
                    sum += p;
                }
                L[t] = L[t] * f + sum;
                M[t] = mx;
                A[t] = f;
            }
            sycl::group_barrier(it.get_group());
            for (int k = 0; k < OPT; ++k) o[k] *= A[r0 + k * RS];
            for (int jj = 0; jj < BK; jj += 4) {
                const float v0 = h2f(V[jj * HD + d]), v1 = h2f(V[(jj + 1) * HD + d]), v2 = h2f(V[(jj + 2) * HD + d]),
                            v3 = h2f(V[(jj + 3) * HD + d]);
                for (int k = 0; k < OPT; ++k) {
                    const f4 p = *reinterpret_cast<const f4*>(S + (ptrdiff_t) (r0 + k * RS) * BK + jj);
                    o[k] = sycl::fma(p[0], v0, sycl::fma(p[1], v1, sycl::fma(p[2], v2, sycl::fma(p[3], v3, o[k]))));
                }
            }
        }
        for (int k = 0; k < OPT; ++k) {
            const int r = r0 + k * RS;
            const int64_t tq = qbase + r / G;
            if (tq >= a.row_end) continue;
            const float x = o[k] / L[r];
            if (a.lse != nullptr && d == 0) a.lse[(tq - a.first) * a.n_head + h * G + r % G] = M[r] + sycl::log(L[r]);
            const int64_t to = (tq - a.first) * a.out_ld + (h * G + r % G) * HD + d;
            if constexpr (F32) static_cast<float*>(a.out)[to] = x;
            else static_cast<sycl::half*>(a.out)[to] = sycl::half(x);
        }
    }
};

template<int HD, int G, int BQ, int BK, bool F32, bool I4R = false>
void launch_fma(sycl::queue& q, const FlashAttnArgs& a) {
    using K = FmaKernel<HD, G, BQ, BK, F32, I4R>;
    const size_t blocks = (size_t) ((a.row_end - a.first + BQ - 1) / BQ);
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> qs(sycl::range<1>((size_t) K::R * K::QS), h), sc(sycl::range<1>((size_t) K::R * BK), h),
            mrow(sycl::range<1>(K::R), h), lrow(sycl::range<1>(K::R), h), arow(sycl::range<1>(K::R), h);
        sycl::local_accessor<uint16_t, 1> ks(sycl::range<1>((size_t) BK * K::KS), h), vs(sycl::range<1>((size_t) BK * HD), h);
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t) a.n_kv, blocks * FMA_NT), sycl::range<2>(1, FMA_NT)),
                       K{a, qs, sc, mrow, lrow, arow, ks, vs});
    });
}

// the shapes the FMA form is built for: heads of 128 with 1, 2, 4, 6, 8, 10 or 16 query heads a KV head (6 and 16:
// PLaMo 3 Translate's 2B and 0.8B), of 256 with 1, 2, 4, 6, 8 or 12 (BQ x G rows of 16 to 40 a work-group: within the
// 48 KiB of local memory every GPU gives)
template<bool F32, bool I4R = false>
bool run_fma_t(sycl::queue& q, const FlashAttnArgs& a) {
    const int64_t G = a.n_head / a.n_kv;
    if (a.head_dim == 128) {
        switch (G) {
        case 1: launch_fma<128, 1, 16, 32, F32, I4R>(q, a); return true;
        case 2: launch_fma<128, 2, 8, 32, F32, I4R>(q, a); return true;
        case 4: launch_fma<128, 4, 4, 32, F32, I4R>(q, a); return true;
        case 6: launch_fma<128, 6, 4, 32, F32, I4R>(q, a); return true;
        case 8: launch_fma<128, 8, 2, 32, F32, I4R>(q, a); return true;
        case 10: launch_fma<128, 10, 4, 32, F32, I4R>(q, a); return true;
        case 16: launch_fma<128, 16, 2, 32, F32, I4R>(q, a); return true;
        default: return false;
        }
    }
    if (a.head_dim == 256) {
        switch (G) {
        case 1: launch_fma<256, 1, 16, 16, F32, I4R>(q, a); return true;
        case 2: launch_fma<256, 2, 8, 16, F32, I4R>(q, a); return true;
        case 4: launch_fma<256, 4, 4, 16, F32, I4R>(q, a); return true;
        case 6: launch_fma<256, 6, 4, 16, F32, I4R>(q, a); return true;
        case 8: launch_fma<256, 8, 2, 16, F32, I4R>(q, a); return true;
        case 12: launch_fma<256, 12, 2, 16, F32, I4R>(q, a); return true;
        default: return false;
        }
    }
    return false;
}

bool run_fma(sycl::queue& q, const FlashAttnArgs& a) {
    if (a.sel_ids != nullptr || (a.q == nullptr && a.q32 == nullptr)) return false;
    if (a.pools_format == kFmtI4r) {
        if (!a.pools.page_table || !a.pools.k_i4r || !a.pools.v_i4r || !kv_i4r_bits_ok(a.pools.i4r_bits) ||
            a.page_size <= 0)
            return false;
        return a.out_f32 ? run_fma_t<true, true>(q, a) : run_fma_t<false, true>(q, a);
    }
    if (a.pools_format >= 0) return false;
    return a.out_f32 ? run_fma_t<true, false>(q, a) : run_fma_t<false, false>(q, a);
}

// ---- the selection form (Qwen3.8-Flash-Next's QSA: a query reads the cells it selected, FlashAttnArgs::sel_ids),
// from qsa_prompt_attn.cpp.  Each query's cells are its own, so a work-group takes one (query, KV head) and splits
// the head's dims over its sub-groups for the parallelism the few rows lack; the row form above ran it 4 to 6 times
// as long and off FP64 by 1e-3 of the output (FP16 queries and probabilities, against these kernels' 22 bits; B70
// and RTX 4070, 32K cells, 2,048 queries).
// The scheme of Strata's CUDA kernel (src/kernels/cuda/qsa_prompt_attn.cu, its "v2"), on SYCL joint_matrix:
//   * a work-group of 8 sub-groups takes one (query, KV head) and walks its selected cells CH at a time with an
//     online softmax; sub-groups 2g and 2g + 1 own dims [64g, 64g + 64), which is int8 scale group g, for both q.k
//     and p.v, rows 0-7 and 8-15 of q and of the output;
//   * the chunk's K and V rows are gathered into local memory as FP16: int8 codes are exact in FP16, and their
//     per-64 scales are applied in FP32 to each group's q.k partial and folded into p for p.v; so are Q4_0's codes
//     (minus 8) and its signed per-32 scales, two per 64-dim group (upstream 778e1f6);
//   * q is scaled by a power of two that puts its largest value near 2^14 and split into FP16 hi + lo parts, and so
//     is each group's p (relative to the chunk's largest V scale): two products each, so they keep about 22 bits;
//   * the four groups' q.k partials are added in a fixed order: the result does not depend on scheduling;
//   * q stays in registers as joint_matrix tiles, and so does the output: each chunk scales its rows by the
//     softmax's correction and the change of V scale, then adds the chunk's p.v.
// Not bitwise equal to `qsa_decode_attn_batch`; qsa_prompt_attn_parity bounds the difference.
namespace sel {


namespace mx = sycl::ext::oneapi::experimental::matrix;
namespace ix = sycl::ext::intel::experimental::matrix;
namespace syclex = sycl::ext::oneapi::experimental;
using sycl::half;

constexpr int HD = 256;           // head_dim
constexpr int G = 12;             // query heads per KV head (+ 4 zero rows: two 8-row tiles)
constexpr int R = 16;             // rows of q, p and the output
constexpr int NG = 4;             // 64-dim groups
constexpr int SGS = 16;           // sub-group size
constexpr int QS = HD + 8;        // row strides in halves (16-byte aligned rows)
constexpr int KR = HD + 8;
// [[maybe_unused]]: the device compiles for other GPUs leave out the kernel that uses these (device_target.hpp)
[[maybe_unused]] constexpr int TM = 8, TN = 16, TK = 16;
[[maybe_unused]] constexpr float NEG_INF = -std::numeric_limits<float>::infinity();
// Lazy rescaling (as FlashAttention-3): a row's softmax reference moves only when a score exceeds it by more than
// 2^TAU, so p <= 2^TAU, and p' = p * vscale / (largest V scale so far) * 2^(14 - TAU) stays within FP16.  Most chunks
// then change no reference and leave the output unscaled.
[[maybe_unused]] constexpr float TAU = 8.0f;
[[maybe_unused]] constexpr float PSCALE = 16384.0f / 256.0f;   // 2^(14 - TAU)

using xe::attn::at;   // the attention kernels' shared parts (attn_parts.hpp)

// how a pool holds K or V: FP16 values (scales 1), INT8 codes with an FP16 scale per 64 values, Q4_0 blocks (codes
// 0-15 minus 8, exact in FP16, with a signed FP16 scale per 32 values; kv_q4.hpp), or rotated midrise 4/6-bit
// (kv_i4r.hpp: exact signed odd int8 codes 2c + 1 with row scale 0.5 * f16_scale)
enum KvFmt { kF16 = 0, kI8 = 1, kQ4 = 2, kI4r = 3 };

template<int KF, int VF, int CH, int GH = G, int QG = 1>   // K's and V's KvFmt; GH heads x QG queries <= RM
struct PromptAttn {
    static constexpr int RM = (GH * QG <= TM) ? TM : R;   // 8 for a single 8-row tile (GH=6, QG=1), else 16
    static constexpr int MT = RM / TM;                    // 8-row tiles per dim group (1 or 2)
    static constexpr int WG_K = MT * NG * SGS;            // work-items (64 for RM=8, 128 for RM=16)
    static_assert(GH * QG <= RM, "the rows are one tile");
    static_assert(WG_K == RM * 8, "softmax assigns 8 lanes per row");
    static constexpr int KG = KF == kQ4 ? 2 * NG : NG;   // K's scale groups (q.k partials), V's
    static constexpr int VG = VF == kQ4 ? 2 * NG : NG;
    static constexpr int Q4ROW = (HD / QK4_0) * (int) sizeof(block_q4_0);   // bytes of a Q4_0 row (one head, one cell)
    // Q4_0 block `b` of a row into FP16 row `dst` (its 32 values) and its scale: element j is the low nibble of byte j
    // (j < 16), else the high nibble of byte j - 16, minus 8.  The block's 18 bytes are 2-byte aligned
    static float q4_block(const uint8_t* row, int b, half* dst) {
        // five 4-byte loads from the 4-byte boundary at or below the block (a row starts 16-byte aligned, a block 2)
        const int start = b * (int) sizeof(block_q4_0), delta = start & 3;
        const auto* w4 = reinterpret_cast<const uint32_t*>(row + (start - delta));
        uint32_t u[5];
        for (int i = 0; i < 5; ++i) u[i] = w4[i];
        sycl::vec<uint32_t, 4> cw;
        uint16_t dbits;
        if (delta == 0) {   // d in bytes 0-1, the codes from byte 2
            dbits = (uint16_t) (u[0] & 0xFFFF);
            for (int i = 0; i < 4; ++i) cw[i] = (u[i] >> 16) | (u[i + 1] << 16);
        } else {            // d in bytes 2-3, the codes from byte 4
            dbits = (uint16_t) (u[0] >> 16);
            for (int i = 0; i < 4; ++i) cw[i] = u[i + 1];
        }
        const sycl::vec<uint16_t, 8> v = cw.template as<sycl::vec<uint16_t, 8>>();
        // bytes 2i and 2i + 1 of the codes are the low and high bytes of v[i]: their nibbles in element order
        const sycl::vec<uint16_t, 8> lo = v & (uint16_t) 0x0F0F, hi = (v >> 4) & (uint16_t) 0x0F0F;
        const auto l8 = lo.template as<sycl::vec<int8_t, 16>>() - (int8_t) 8;
        const auto h8 = hi.template as<sycl::vec<int8_t, 16>>() - (int8_t) 8;
        auto* d = reinterpret_cast<sycl::vec<half, 16>*>(dst);
        d[0] = l8.template convert<half>();
        d[1] = h8.template convert<half>();
        return f32_from_f16(dbits);
    }

    // x as FP16 hi + lo: hi rounded, lo the rest.  hi goes back to FP32 through integer operations: written as
    // x - (float) half(x), the compiler took the round trip for exact and lo came out zero (the products kept
    // FP16's 11 bits)
    static void split(float x, half& hi, half& lo) {
        hi = half(x);
        lo = half(x - f32_from_f16(sycl::bit_cast<uint16_t>(hi)));
    }

    static constexpr int KV_HALVES = 2 * CH * KR;   // FP16 K and V rows; q (hi + lo) shares them at the start
    static_assert(KV_HALVES >= 2 * RM * QS, "q's staging must fit in the K/V rows");
    const float* qv;
    QsaAttnPools p;
    const int32_t* ids;
    const int32_t* steps;
    int64_t cap, n_kv, page_size;
    float scale_log2;
    float* attn;
    const uint8_t* masks;   // QG > 1: ids [group, cap] the union, masks [group, cap] its bits, steps [group] its length
    int64_t n_q;
    sycl::local_accessor<half, 1> kvq;      // kh [CH][KR], vh [CH][KR]; at the start qh [R][QS], ql [R][QS]
    sycl::local_accessor<float, 2> ks, vs;  // [CH][KG], [CH][VG]
    sycl::local_accessor<long long, 1> rows;
    sycl::local_accessor<int, 1> cmask;     // QG > 1: the chunk's cells' bits
    sycl::local_accessor<float, 3> part;    // [NG][R][CH]: q.k per 64-dim group; part[0] then holds p
    sycl::local_accessor<half, 3> pp;       // [2 VG][R][CH]: p' hi (2v) / lo (2v + 1) per V group
    sycl::local_accessor<float, 1> mrow, lsum, alpha;

    void operator()(sycl::nd_item<2> it) const {
#if STRATA_DEVICE_NOT_INTEL
        (void) it;
#else
        const auto grp = it.get_group();
        const auto sg = it.get_sub_group();
        const int64_t kvh = (int64_t) it.get_group(0), gq = (int64_t) it.get_group(1);
        const int64_t qi = gq * QG;
        const int t = (int) it.get_local_id(1), s = (int) sg.get_group_linear_id();
        const int lane = (int) sg.get_local_linear_id();
        const int g = s / MT, mt = s % MT;   // this sub-group's dim group and row tile
        const int64_t n_head = n_kv * GH;
        const int nr = GH * (int) sycl::min((int64_t) QG, n_q - qi);
        const auto row_off = [&](int r) { return (int64_t) (r / GH) * n_head * HD + (int64_t) (r % GH) * HD; };
        const float* qp = qv + qi * n_head * HD + kvh * GH * HD;
        float* out = attn + qi * n_head * HD + kvh * GH * HD;
        const int32_t* sel = ids + gq * cap;
        const int n = QG == 1 ? steps[qi * kStepCount + kStepWidth] : steps[gq];
        const size_t KH = 0, VH = (size_t) CH * KR, QH = 0, QL = (size_t) RM * QS;

        // q: nr rows + zero rows to RM, times 2^(14 - e) for its largest |value| < 2^e, as FP16 hi + lo
        float qm = 0.0f;
        for (int i = t; i < nr * HD; i += WG_K) qm = sycl::fmax(qm, sycl::fabs(qp[row_off(i / HD) + i % HD]));
        qm = sycl::reduce_over_group(grp, qm, sycl::maximum<float>());
        const int qe = qm > 0.0f ? (int) ((sycl::bit_cast<uint32_t>(qm) >> 23) & 0xFF) - 126 : 0;   // qm < 2^qe
        const float qup = sycl::ldexp(1.0f, 14 - qe), qdown = sycl::ldexp(scale_log2, qe - 14);
        for (int i = t; i < RM * HD; i += WG_K) {
            const int r = i / HD, d = i % HD;
            half hi, lo;
            split(r < nr ? qp[row_off(r) + d] * qup : 0.0f, hi, lo);
            kvq[QH + (size_t) r * QS + d] = hi;
            kvq[QL + (size_t) r * QS + d] = lo;
        }
        if (t < RM) { mrow[t] = NEG_INF; lsum[t] = 0.0f; }
        sycl::group_barrier(grp);
        // this sub-group's q: its 8 rows x 4 steps of 16 of its 64 dims, hi and lo, kept in registers
        mx::joint_matrix<sycl::sub_group, half, mx::use::a, TM, TK, mx::layout::row_major> qa[4], qb[4];
        for (int kk = 0; kk < 4; ++kk) {
            const size_t off = (size_t) mt * TM * QS + (size_t) g * 64 + (size_t) kk * TK;
            mx::joint_matrix_load(sg, qa[kk], at(kvq, QH + off), QS);
            mx::joint_matrix_load(sg, qb[kk], at(kvq, QL + off), QS);
        }
        // this sub-group's 8 output rows x its 64 dims, in units of `unit` (the largest V scale so far / PSCALE)
        mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, TM, TN> acc[4];
        // by index: a range-for of references over a 2-D joint_matrix array left elements unfilled (iq_kernels.cpp)
        for (int nt = 0; nt < 4; ++nt) mx::joint_matrix_fill(sg, acc[nt], 0.0f);
        float unit = 0.0f;

        for (int c0 = 0; c0 < n; c0 += CH) {
            const int nh = sycl::min(CH, n - c0);
            if (t < CH) {
                long long r = -1;
                if (t < nh) {
                    const int cell = sel[c0 + t];
                    const long long page = (long long) p.page_table[cell / page_size];
                    // page -1: a block the KV streaming could not make resident, masked below (upstream f3925cf)
                    if (page >= 0) r = (page * n_kv + kvh) * page_size + cell % page_size;
                }
                rows[t] = r;
                if constexpr (QG > 1) cmask[t] = t < nh ? (int) masks[gq * cap + c0 + t] : 0;
            }
            sycl::group_barrier(grp);   // rows ready; the previous chunk (and q's staging) is done with kvq, part, pp
            // gather K and V as FP16, 8 values a piece
            for (int i = t; i < CH * (HD / 8); i += WG_K) {
                const int c = i / (HD / 8), pc = i % (HD / 8);
                const long long r = rows[c];
                sycl::vec<half, 8> kx(half(0.0f)), vx(half(0.0f));
                if (r >= 0) {
                    const int64_t off = r * HD + (int64_t) pc * 8;
                    // int8 codes are exact in FP16; Xe converts them in one instruction (CUDA's mantissa trick, two
                    // values at a time, was 10% slower here)
                    if constexpr (KF == kI8)
                        kx = reinterpret_cast<const sycl::vec<int8_t, 8>*>(p.k_q + off)->template convert<half>();
                    else if constexpr (KF == kI4r) {
                        uint32_t w0 = 0u, w1 = 0u;
                        const uint8_t* kr = p.k_i4r + r * (int64_t) i4r::row_bytes(HD, p.i4r_bits);
                        i4r::unpack_s8_8<HD>(kr, p.i4r_bits, pc * 8, w0, w1);
                        kx = sycl::vec<uint32_t, 2>(w0, w1).template as<sycl::vec<int8_t, 8>>().template convert<half>();
                    } else if constexpr (KF == kF16)
                        kx = *reinterpret_cast<const sycl::vec<half, 8>*>(p.k_pool + off);
                    if constexpr (VF == kI8)
                        vx = reinterpret_cast<const sycl::vec<int8_t, 8>*>(p.v_q + off)->template convert<half>();
                    else if constexpr (VF == kI4r) {
                        uint32_t w0 = 0u, w1 = 0u;
                        const uint8_t* vr = p.v_i4r + r * (int64_t) i4r::row_bytes(HD, p.i4r_bits);
                        i4r::unpack_s8_8<HD>(vr, p.i4r_bits, pc * 8, w0, w1);
                        vx = sycl::vec<uint32_t, 2>(w0, w1).template as<sycl::vec<int8_t, 8>>().template convert<half>();
                    } else if constexpr (VF == kF16)
                        vx = *reinterpret_cast<const sycl::vec<half, 8>*>(p.v_pool + off);
                }
                if constexpr (KF != kQ4)
                    *reinterpret_cast<sycl::vec<half, 8>*>(&kvq[KH + (size_t) c * KR + (size_t) pc * 8]) = kx;
                if constexpr (VF != kQ4)
                    *reinterpret_cast<sycl::vec<half, 8>*>(&kvq[VH + (size_t) c * KR + (size_t) pc * 8]) = vx;
            }
            // Q4_0: one work-item a block (32 values and the scale): CH x 8 = 128 blocks
            if constexpr (KF == kQ4 || VF == kQ4)
                for (int i = t; i < CH * (HD / QK4_0); i += WG_K) {
                    const int c = i / (HD / QK4_0), b = i % (HD / QK4_0);
                    const long long r = rows[c];
                    half* kd = &kvq[KH + (size_t) c * KR + (size_t) b * QK4_0];
                    half* vd = &kvq[VH + (size_t) c * KR + (size_t) b * QK4_0];
                    if constexpr (KF == kQ4) {
                        float a = 0.0f;
                        if (r >= 0) a = q4_block(p.k_q4 + r * Q4ROW, b, kd);
                        else for (int j = 0; j < QK4_0; ++j) kd[j] = half(0.0f);
                        ks[c][b] = a;
                    }
                    if constexpr (VF == kQ4) {
                        float a = 0.0f;
                        if (r >= 0) a = q4_block(p.v_q4 + r * Q4ROW, b, vd);
                        else for (int j = 0; j < QK4_0; ++j) vd[j] = half(0.0f);
                        vs[c][b] = a;
                    }
                }
            for (int i = t; i < CH * 2 * NG; i += WG_K) {
                const int c = i / (2 * NG), gg = i % (2 * NG);
                const long long r = rows[c];
                if (KF != kQ4 && gg < KG) {   // Q4_0's scales come with its blocks below
                    float a = 0.0f;
                    if (r >= 0) {
                        if constexpr (KF == kI8) a = f32_from_f16(p.k_scale[r * (HD / KV_Q8_GROUP) + gg]);
                        else if constexpr (KF == kI4r)
                            a = i4r::row_half_scale(p.k_i4r + r * (int64_t) i4r::row_bytes(HD, p.i4r_bits), HD, p.i4r_bits);
                        else a = 1.0f;
                    }
                    ks[c][gg] = a;
                }
                if (VF != kQ4 && gg < VG) {
                    float b = 0.0f;
                    if (r >= 0) {
                        if constexpr (VF == kI8) b = f32_from_f16(p.v_scale[r * (HD / KV_Q8_GROUP) + gg]);
                        else if constexpr (VF == kI4r)
                            b = i4r::row_half_scale(p.v_i4r + r * (int64_t) i4r::row_bytes(HD, p.i4r_bits), HD, p.i4r_bits);
                        else b = 1.0f;
                    }
                    vs[c][gg] = b;
                }
            }
            sycl::group_barrier(grp);

            // q.k of this sub-group's 8 rows and 64 dims: CH/16 cell tiles, 4 steps of 16 dims, hi and lo.  Q4_0's two
            // 32-dim halves get their own products, scaled in registers (lane = cell, as for the output below) and
            // added: one partial per 64 dims, so the local memory stays within four work-groups a core on the B70
            for (int nt = 0; nt < CH / TN; ++nt) {
                constexpr int KPG = KG / NG, KK = 4 / KPG;   // this sub-group's K groups, the 16-dim steps of each
                auto product = [&](auto& c, int kp) {
                    mx::joint_matrix_fill(sg, c, 0.0f);
                    for (int k2 = 0; k2 < KK; ++k2) {
                        const int kk = kp * KK + k2;
                        mx::joint_matrix<sycl::sub_group, half, mx::use::b, TK, TN, mx::layout::col_major> b;
                        const size_t off = KH + (size_t) nt * TN * KR + (size_t) g * 64 + (size_t) kk * TK;
                        mx::joint_matrix_load(sg, b, at(kvq, off), KR);
                        mx::joint_matrix_mad(sg, c, qa[kk], b, c);
                        mx::joint_matrix_mad(sg, c, qb[kk], b, c);
                    }
                };
                mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, TM, TN> c0;
                product(c0, 0);
                if constexpr (KPG == 2) {
                    mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, TM, TN> c1;
                    product(c1, 1);
                    const size_t cell = (size_t) nt * TN + lane, k0 = (size_t) 2 * g;
                    const float s0 = ks[cell][k0], s1 = ks[cell][k0 + 1];
                    float hi[TM];
                    int i = 0;
                    mx::joint_matrix_apply(sg, c1, [&](float& x) { hi[i++] = x; });
                    i = 0;
                    mx::joint_matrix_apply(sg, c0, [&](float& x) { x = x * s0 + hi[i] * s1; ++i; });
                }
                mx::joint_matrix_store(sg, c0, at(part, (g * RM + mt * TM) * CH + nt * TN), CH, mx::layout::row_major);
            }
            sycl::group_barrier(grp);

            // online softmax: row t/8, CH/8 cells each, 8 neighbouring lanes a row; the groups' partials in order
            {
                constexpr int PER = CH / 8;
                const int r = t / 8, sub = t % 8;
                float x[PER], mxv = NEG_INF;
                for (int j = 0; j < PER; ++j) {
                    const int c = sub * PER + j;
                    float sc;   // the groups' partials in order (Q4_0's already scaled)
                    if constexpr (KF == kQ4)
                        sc = ((part[0][r][c] + part[1][r][c]) + part[2][r][c]) + part[3][r][c];
                    else
                        sc = (((part[0][r][c] * ks[c][0] + part[1][r][c] * ks[c][1]) + part[2][r][c] * ks[c][2]) +
                              part[3][r][c] * ks[c][3]);
                    bool in = c < nh && rows[c] >= 0;
                    if constexpr (QG > 1) in = in && ((cmask[c] >> (r / GH)) & 1);
                    x[j] = in ? sc * qdown : NEG_INF;
                    mxv = sycl::fmax(mxv, x[j]);
                }
                for (int o = 1; o < 8; o <<= 1) mxv = sycl::fmax(mxv, strata_shfl_xor(sg, mxv, o));
                const float m_old = mrow[r];
                const float m_new = m_old == NEG_INF || mxv > m_old + TAU ? mxv : m_old;
                float sum = 0.0f;
                for (int j = 0; j < PER; ++j) {
                    const float e = x[j] == NEG_INF ? 0.0f : sycl::exp2(x[j] - m_new);
                    part[0][r][sub * PER + j] = e;   // this work-item's own cells: read above, no one else's
                    sum += e;
                }
                for (int o = 1; o < 8; o <<= 1) sum += strata_shfl_xor(sg, sum, o);
                if (sub == 0) {
                    const float a = m_old == m_new ? 1.0f : m_old == NEG_INF ? 0.0f : sycl::exp2(m_old - m_new);
                    alpha[r] = a;
                    lsum[r] = sycl::fma(lsum[r], a, sum);
                    mrow[r] = m_new;
                }
            }
            sycl::group_barrier(grp);

            // p.v of this sub-group's 8 rows and 64 dims: p' = p * vscale / (largest |V scale| so far) * PSCALE, hi +
            // lo, one p' per V scale group (two of 32 dims for Q4_0, whose scales are signed)
            {
                constexpr int VPG = VG / NG;   // this sub-group's V groups
                float vmax = 0.0f;
                for (int c = lane; c < CH; c += SGS)
                    for (int vp = 0; vp < VPG; ++vp) vmax = sycl::fmax(vmax, sycl::fabs(vs[c][g * VPG + vp]));
                vmax = sycl::reduce_over_group(sg, vmax, sycl::maximum<float>());
                // the output so far into the new units when the largest V scale grows
                const float vdown = sycl::fmax(vmax * (1.0f / PSCALE), unit);
                const float ratio = vdown > unit && unit > 0.0f ? unit / vdown : 1.0f;
                unit = vdown;
                const float vup = vdown > 0.0f ? 1.0f / vdown : 0.0f;
                for (int vp = 0; vp < VPG; ++vp) {
                    const int vg = g * VPG + vp;
                    const float w = vs[lane][vg] * vup;   // CH == SGS: lane `lane` owns cell `lane` of the 8 rows
                    for (int k = 0; k < TM; ++k) {
                        const int r = mt * TM + k;
                        half hi, lo;
                        split(part[0][r][lane] * w, hi, lo);
                        pp[(size_t) 2 * vg][r][lane] = hi;
                        pp[(size_t) 2 * vg + 1][r][lane] = lo;
                    }
                }
                // An 8 x 16 accumulator gives each lane one column, its element i in row i (Xe's DPAS layout; the
                // parity test checks it): scaled by element order, as asking each element its coordinates (the
                // coordinate form of joint_matrix_apply) cost more than all the chunk's products.  Skipped when no
                // reference moved (the same for every lane of the sub-group)
                float f[TM];
                bool same = true;
                for (int i = 0; i < TM; ++i) {
                    f[i] = alpha[mt * TM + i] * ratio;
                    same = same && f[i] == 1.0f;
                }
                if (!same)
                    for (int nt = 0; nt < 4; ++nt) {
                        int i = 0;
                        mx::joint_matrix_apply(sg, acc[nt], [&](float& x) { x *= f[i++]; });
                    }
                sycl::group_barrier(sg);
#pragma unroll
                for (int kc = 0; kc < CH / TK; ++kc)
#pragma unroll
                    for (int vp = 0; vp < VPG; ++vp) {
                        const int vg = g * VPG + vp;
                        mx::joint_matrix<sycl::sub_group, half, mx::use::a, TM, TK, mx::layout::row_major> ph, pl;
                        mx::joint_matrix_load(sg, ph, at(pp, (2 * vg * RM + mt * TM) * CH + kc * TK), CH);
                        mx::joint_matrix_load(sg, pl, at(pp, ((2 * vg + 1) * RM + mt * TM) * CH + kc * TK), CH);
#pragma unroll
                        for (int n2 = 0; n2 < 4 / VPG; ++n2) {   // the 16-dim output tiles of this V group
                            const int nt = vp * (4 / VPG) + n2;
                            mx::joint_matrix<sycl::sub_group, half, mx::use::b, TK, TN, mx::layout::row_major> b;
                            const size_t off = VH + (size_t) kc * TK * KR + (size_t) g * 64 + (size_t) nt * TN;
                            mx::joint_matrix_load(sg, b, at(kvq, off), KR);
                            mx::joint_matrix_mad(sg, acc[nt], ph, b, acc[nt]);
                            mx::joint_matrix_mad(sg, acc[nt], pl, b, acc[nt]);
                        }
                    }
            }
        }
        sycl::group_barrier(grp);
        for (int nt = 0; nt < 4; ++nt)
            ix::joint_matrix_apply(sg, acc[nt], [&](float& x, size_t row, size_t col) {
                const int r = mt * TM + (int) row;
                if (r < nr) {
                    const float l = lsum[r];
                    out[row_off(r) + g * 64 + nt * TN + (int) col] = l > 0.0f ? x * unit / l : 0.0f;
                }
            });
#endif
    }
    // the large register file, which holds q, the output and the chunk's tiles: the default one ran 30 ms against 21
    // (B70, int8, 2,048 queries over 32K cells).  The caller runs this kernel only where has_form(xmx_f16), which
    // requires the mode
    auto get(syclex::properties_tag) const {
        return syclex::properties{sycl::ext::intel::experimental::grf_size<256>, syclex::sub_group_size<SGS>};
    }
};

// the work-group's local memory, as `launch` allocates it
template<int KF, int VF, int CH, int GH = G, int QG = 1>
constexpr size_t local_bytes() {
    using K = PromptAttn<KF, VF, CH, GH, QG>;
    return (size_t) K::KV_HALVES * 2 + (size_t) CH * (K::KG + K::VG) * 4 + (size_t) CH * 8 +
           (size_t) NG * K::RM * CH * 4 + (size_t) 2 * K::VG * K::RM * CH * 2 + (size_t) 3 * K::RM * 4;
}

template<int KF, int VF, int CH, int GH = G, int QG = 1>
sycl::event launch(sycl::queue& q, const float* qv, QsaAttnPools p, const int32_t* ids, const int32_t* steps,
                   int64_t cap, int64_t n_kv, int64_t page_size, float* attn, int64_t n_q,
                   const uint8_t* masks = nullptr) {
    const float scale_log2 = 1.4426950408889634f / std::sqrt((float) HD);
    return q.submit([&](sycl::handler& h) {
        using K = PromptAttn<KF, VF, CH, GH, QG>;
        K k{qv, p, ids, steps, cap, n_kv, page_size, scale_log2, attn, masks, n_q,
            sycl::local_accessor<half, 1>(sycl::range<1>(K::KV_HALVES), h),
            sycl::local_accessor<float, 2>(sycl::range<2>(CH, K::KG), h),
            sycl::local_accessor<float, 2>(sycl::range<2>(CH, K::VG), h),
            sycl::local_accessor<long long, 1>(sycl::range<1>(CH), h),
            sycl::local_accessor<int, 1>(sycl::range<1>(QG > 1 ? CH : 1), h),
            sycl::local_accessor<float, 3>(sycl::range<3>(NG, K::RM, CH), h),
            sycl::local_accessor<half, 3>(sycl::range<3>((size_t) 2 * K::VG, K::RM, CH), h),
            sycl::local_accessor<float, 1>(sycl::range<1>(K::RM), h),
            sycl::local_accessor<float, 1>(sycl::range<1>(K::RM), h),
            sycl::local_accessor<float, 1>(sycl::range<1>(K::RM), h)};
        h.parallel_for(sycl::nd_range<2>({(size_t) n_kv, (size_t) ((n_q + QG - 1) / QG) * K::WG_K}, {1, K::WG_K}), k);
    });
}

// The portable form, for a GPU without Intel's XMX kernels whose joint_matrix runs FP16 16 x 16 x 16 on 32 lanes
// (NVIDIA's tensor cores, from sm_70 on; xe::mma_shape_is).  The scheme above with the accumulators' layout unknown:
// 4 sub-groups of 32, sub-group g owns dim group g (int8 scale group g) for all 16 rows (one 16-row tile).  The output
// is not kept in the accumulators: each chunk's p.v starts from zero and goes through local memory into FP32 registers
// (a lane 32 of the sub-group's 16 x 64), where it is scaled by the chunk's unit (its largest V scale / PSCALE) and
// added to the output scaled by the softmax's correction.  Accumulated over the whole selection in the tensor cores,
// which align and cut the addends instead of rounding them, the output was off FP64 by 14 times the FP32 kernel's
// error (qsa_prompt_attn_parity, RTX 4070); per chunk, 2.8 times (Intel's kernel: 2.9), at 2.9 times the FP32
// kernel's speed.  K is FP16 or INT8, V FP16, INT8 or Q4_0 (--kv k8v4, as upstream's Volta kernel 06a90a2 takes
// it); Q4_0's codes enter exactly and its two scales of a 64-dim group are folded into two p' (dequantized to FP16
// at the gather, V was off FP64 by 360 times as much: qsa_prompt_attn_parity, RTX 4070 on sm_70 code).
namespace pm {
constexpr int SG = 32, NSG = NG, WG = NSG * SG, T16 = 16, CH = 16;
}
using xe::attn::u32x2;
using xe::attn::u32x4;
using xe::attn::i8x8_to_h8;
// joint_matrix's calls in the form PromptAttnMma makes them, beside amd_wmma.hpp's for RDNA3 and RDNA4
namespace jmx {
template<typename M, typename P> inline void load(sycl::sub_group sg, M& m, P p, size_t ld) { mx::joint_matrix_load(sg, m, p, ld); }
template<typename M> inline void fill(sycl::sub_group sg, M& m, float v) { mx::joint_matrix_fill(sg, m, v); }
template<typename D, typename A, typename B>
inline void mad(sycl::sub_group sg, D& d, A& a, B& b, D& c) { mx::joint_matrix_mad(sg, d, a, b, c); }
template<typename M, typename P>
inline void store(sycl::sub_group sg, M& m, P p, size_t ld) { mx::joint_matrix_store(sg, m, p, ld, mx::layout::row_major); }
}  // namespace jmx
// GH query heads a KV head for each of QG queries a work-group: its 16 rows are query r / GH's head r % GH.  QG > 1 (a
// GQA of 4, SenseNova-Loop's) walks the union of the QG queries' selections (union_lists: the cells ascending, a bit
// a query), each row masked to its own query's cells: neighbouring queries share most of their cells, which the work
// group then reads once for all of them
template<int KF, int VF, int GH = G, int QG = 1>   // K's and V's KvFmt (kF16, kI8, kQ4)
struct PromptAttnMma {
    static_assert(GH * QG <= R, "the rows are one tile");
    using Pa = PromptAttn<kF16, kF16, pm::CH>;   // the helpers that do not depend on the pools
    static constexpr int KPG = KF == kQ4 ? 2 : 1;      // K scale groups a sub-group's 64 dims
    static constexpr int KS = NG * KPG;                // K scales a cell
    static constexpr int VPG = VF == kQ4 ? 2 : 1;      // V scale groups a sub-group's 64 dims
    static constexpr int VS = NG * VPG;                // V scales a cell
    static constexpr int KV_HALVES = 2 * pm::CH * KR;   // FP16 K and V rows; q (hi + lo) shares them at the start
    static_assert(KV_HALVES >= 2 * R * QS, "q's staging must fit in the K/V rows");
    static_assert(R == pm::T16, "the 16 rows are one tile");
    static_assert(pm::CH * (HD / QK4_0) == pm::WG, "Q4_0 K/V: one work-item a block");
    const float* qv;
    QsaAttnPools p;
    const int32_t* ids;
    const int32_t* steps;
    int64_t cap, n_kv, page_size;
    float scale_log2;
    float* attn;
    const uint8_t* masks;   // QG > 1: ids [group, cap] the union, masks [group, cap] its bits, steps [group] its length
    int64_t n_q;
    sycl::local_accessor<half, 1> kvq;      // kh [CH][KR], vh [CH][KR]; at the start qh [R][QS], ql [R][QS]
    sycl::local_accessor<long long, 1> rows;
    sycl::local_accessor<int, 1> cmask;     // QG > 1: the chunk's cells' bits
    sycl::local_accessor<float, 1> ks, vs;  // [CH][KS], [CH][VS]: K's scales, V's
    sycl::local_accessor<float, 1> part;    // [NG][R][CH]: q.k per 64-dim group; part[0] then holds p
    sycl::local_accessor<half, 1> pp;       // [2 VS][R][CH]: p' hi (2v) / lo (2v + 1) per V scale group
    sycl::local_accessor<float, 1> st;      // [NG][R][16]: a sub-group's tile of p.v on its way to the registers
    sycl::local_accessor<float, 1> mrow, lsum, alpha;

    void operator()(sycl::nd_item<2> it) const {
        // an empty body where there are no FP16 matrix engines of this shape (AMD before RDNA3, NVIDIA before sm_70):
        // mma_gemm does not take the 16 x 16 x 16 shape there, so this kernel is never launched.  RDNA3 and RDNA4 take
        // the tiles through their WMMA instructions (amd_wmma.hpp), the others through joint_matrix.
#if defined(__SYCL_DEVICE_ONLY__) && ((defined(__AMDGCN__) && !STRATA_AMD_WMMA) || (defined(__NVPTX__) && STRATA_NV_ARCH < 700))
        (void) it;
#else
#if STRATA_AMD_WMMA
        namespace J = xe::wmma;
        using MA = J::A<half>;
        using MBc = J::Bc<half>;
        using MBr = J::Br<half>;
        using MC = J::C;
#else
        namespace J = jmx;
        using MA = mx::joint_matrix<sycl::sub_group, half, mx::use::a, pm::T16, pm::T16, mx::layout::row_major>;
        using MBc = mx::joint_matrix<sycl::sub_group, half, mx::use::b, pm::T16, pm::T16, mx::layout::col_major>;
        using MBr = mx::joint_matrix<sycl::sub_group, half, mx::use::b, pm::T16, pm::T16, mx::layout::row_major>;
        using MC = mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, pm::T16, pm::T16>;
#endif
        using pm::CH;
        using pm::T16;
        const auto grp = it.get_group();
        const auto sg = it.get_sub_group();
        const int64_t kvh = (int64_t) it.get_group(0), gq = (int64_t) it.get_group(1);
        const int64_t qi = gq * QG;
        const int t = (int) it.get_local_id(1), g = (int) sg.get_group_linear_id();
        const int lane = (int) sg.get_local_linear_id();
        const int64_t n_head = n_kv * GH;
        const int nr = GH * (int) sycl::min((int64_t) QG, n_q - qi);   // the rows of queries there are
        // row r's query and head: qp + row(r) (and out + row(r)) is its first value
        const auto row = [&](int r) { return (int64_t) (r / GH) * n_head * HD + (int64_t) (r % GH) * HD; };
        const float* qp = qv + qi * n_head * HD + kvh * GH * HD;
        float* out = attn + qi * n_head * HD + kvh * GH * HD;
        const int32_t* sel = ids + gq * cap;
        const int n = QG == 1 ? steps[qi * kStepCount + kStepWidth] : steps[gq];
        const size_t KH = 0, VH = (size_t) CH * KR, QH = 0, QL = (size_t) R * QS;
        const size_t SG0 = (size_t) g * R * T16;   // this sub-group's output staging, a tile at a time

        // q as in PromptAttn: the rows, zero rows to 16, times 2^(14 - e), FP16 hi + lo
        float qm = 0.0f;
        for (int i = t; i < nr * HD; i += pm::WG) qm = sycl::fmax(qm, sycl::fabs(qp[row(i / HD) + i % HD]));
        qm = sycl::reduce_over_group(grp, qm, sycl::maximum<float>());
        const int qe = qm > 0.0f ? (int) ((sycl::bit_cast<uint32_t>(qm) >> 23) & 0xFF) - 126 : 0;
        const float qup = sycl::ldexp(1.0f, 14 - qe), qdown = sycl::ldexp(scale_log2, qe - 14);
        for (int i = t; i < R * HD; i += pm::WG) {
            const int r = i / HD, d = i % HD;
            half hi, lo;
            Pa::split(r < nr ? qp[row(r) + d] * qup : 0.0f, hi, lo);
            kvq[QH + (size_t) r * QS + d] = hi;
            kvq[QL + (size_t) r * QS + d] = lo;
        }
        if (t < R) { mrow[t] = NEG_INF; lsum[t] = 0.0f; }
        sycl::group_barrier(grp);
        // this sub-group's q: the 16 rows x 4 steps of 16 of its 64 dims, hi and lo
        MA qa[4], qb[4];
        for (int kk = 0; kk < 4; ++kk) {
            const size_t off = (size_t) g * 64 + (size_t) kk * T16;
            J::load(sg, qa[kk], at(kvq, QH + off), QS);
            J::load(sg, qb[kk], at(kvq, QL + off), QS);
        }
        // output values a lane: element lane + SG * i (i < TPL) of each of the sub-group's four 16 x 16 tiles, in
        // o[nt * TPL + i]
        constexpr int TPL = R * T16 / pm::SG, OPL = 4 * TPL;
        float o[OPL];
        for (int i = 0; i < OPL; ++i) o[i] = 0.0f;

        for (int c0 = 0; c0 < n; c0 += CH) {
            const int nh = sycl::min(CH, n - c0);
            if (t < CH) {
                long long r = -1;
                if (t < nh) {
                    const int cell = sel[c0 + t];
                    const long long page = (long long) p.page_table[cell / page_size];
                    if (page >= 0) r = (page * n_kv + kvh) * page_size + cell % page_size;
                }
                rows[t] = r;
                if constexpr (QG > 1) cmask[t] = t < nh ? (int) masks[gq * cap + c0 + t] : 0;
            }
            sycl::group_barrier(grp);   // rows ready; the previous chunk (and q's staging) is done with kvq, part, pp
            // K and V as FP16: int8 codes are exact in FP16.  8 codes or halves a work-item in one access each way:
            // through sycl::vec the NVPTX compile split the int8 loads into a byte each (LDG.E.S8; Nsight Compute,
            // RTX 4070: 87% of the kernel's global sectors excessive)
            if constexpr (KF != kQ4 || VF != kQ4)
                for (int i = t; i < CH * (HD / 8); i += pm::WG) {
                    const int c = i / (HD / 8), pc = i % (HD / 8);
                    const long long r = rows[c];
                    u32x4 kx = {0, 0, 0, 0}, vx = {0, 0, 0, 0};
                    if (r >= 0) {
                        const int64_t off = r * HD + (int64_t) pc * 8;
                        if constexpr (KF == kI8)
                            kx = i8x8_to_h8(*reinterpret_cast<const u32x2*>(p.k_q + off));
                        else if constexpr (KF == kI4r) {
                            uint32_t w0 = 0u, w1 = 0u;
                            i4r::unpack_s8_8<HD>(p.k_i4r + r * (int64_t) i4r::row_bytes(HD, p.i4r_bits), p.i4r_bits,
                                                 pc * 8, w0, w1);
                            kx = i8x8_to_h8(u32x2{w0, w1});
                        } else if constexpr (KF == kF16)
                            kx = *reinterpret_cast<const u32x4*>(p.k_pool + off);
                        if constexpr (VF == kI8)
                            vx = i8x8_to_h8(*reinterpret_cast<const u32x2*>(p.v_q + off));
                        else if constexpr (VF == kI4r) {
                            uint32_t w0 = 0u, w1 = 0u;
                            i4r::unpack_s8_8<HD>(p.v_i4r + r * (int64_t) i4r::row_bytes(HD, p.i4r_bits), p.i4r_bits,
                                                 pc * 8, w0, w1);
                            vx = i8x8_to_h8(u32x2{w0, w1});
                        } else if constexpr (VF == kF16)
                            vx = *reinterpret_cast<const u32x4*>(p.v_pool + off);
                    }
                    if constexpr (KF != kQ4)
                        *reinterpret_cast<u32x4*>(&kvq[KH + (size_t) c * KR + (size_t) pc * 8]) = kx;
                    if constexpr (VF != kQ4)
                        *reinterpret_cast<u32x4*>(&kvq[VH + (size_t) c * KR + (size_t) pc * 8]) = vx;
                }
            // Q4_0 K/V: one work-item a block, its codes and its scale
            if constexpr (KF == kQ4) {
                const int c = t / (HD / QK4_0), b = t % (HD / QK4_0);
                const long long r = rows[c];
                half* kd = &kvq[KH + (size_t) c * KR + (size_t) b * QK4_0];
                float a = 0.0f;
                if (r >= 0) a = Pa::q4_block(p.k_q4 + r * Pa::Q4ROW, b, kd);
                else for (int j = 0; j < QK4_0; ++j) kd[j] = half(0.0f);
                ks[t] = a;
            }
            if constexpr (VF == kQ4) {
                const int c = t / (HD / QK4_0), b = t % (HD / QK4_0);
                const long long r = rows[c];
                half* vd = &kvq[VH + (size_t) c * KR + (size_t) b * QK4_0];
                float a = 0.0f;
                if (r >= 0) a = Pa::q4_block(p.v_q4 + r * Pa::Q4ROW, b, vd);
                else for (int j = 0; j < QK4_0; ++j) vd[j] = half(0.0f);
                vs[t] = a;
            }
            if constexpr (KF == kI8 || VF == kI8 || KF == kI4r || VF == kI4r)
                if (t < CH * NG) {
                    const int c = t / NG, gg = t % NG;
                    const long long r = rows[c];
                    const int64_t si = r * (HD / KV_Q8_GROUP) + gg;
                    if constexpr (KF == kI8) ks[t] = r >= 0 ? f32_from_f16(p.k_scale[si]) : 0.0f;
                    else if constexpr (KF == kI4r)
                        ks[t] = r >= 0 ? i4r::row_half_scale(p.k_i4r + r * (int64_t) i4r::row_bytes(HD, p.i4r_bits), HD, p.i4r_bits)
                                       : 0.0f;
                    if constexpr (VF == kI8) vs[t] = r >= 0 ? f32_from_f16(p.v_scale[si]) : 0.0f;
                    else if constexpr (VF == kI4r)
                        vs[t] = r >= 0 ? i4r::row_half_scale(p.v_i4r + r * (int64_t) i4r::row_bytes(HD, p.i4r_bits), HD, p.i4r_bits)
                                       : 0.0f;
                }
            sycl::group_barrier(grp);

            // q.k of the 16 rows and this sub-group's 64 dims, hi and lo.  For Q4_0 K, each 32-dim half has its own
            // scale: compute the two 32-dim partials sequentially using `st` (idle until p.v) to avoid extra VGPRs,
            // then combine scaled into `part[g]`.
            {
                MC c;
                if constexpr (KF == kQ4) {
                    J::fill(sg, c, 0.0f);
                    for (int kk = 0; kk < 2; ++kk) {
                        MBc b;
                        J::load(sg, b, at(kvq, KH + (size_t) g * 64 + (size_t) kk * T16), KR);
                        J::mad(sg, c, qa[kk], b, c);
                        J::mad(sg, c, qb[kk], b, c);
                    }
                    J::store(sg, c, at(part, (size_t) g * R * CH), CH);
                    J::fill(sg, c, 0.0f);
                    for (int kk = 2; kk < 4; ++kk) {
                        MBc b;
                        J::load(sg, b, at(kvq, KH + (size_t) g * 64 + (size_t) kk * T16), KR);
                        J::mad(sg, c, qa[kk], b, c);
                        J::mad(sg, c, qb[kk], b, c);
                    }
                    J::store(sg, c, at(st, SG0), T16);
                    sycl::group_barrier(sg);
                    for (int i = lane; i < R * CH; i += pm::SG) {
                        const int cc = i % CH;
                        part[(size_t) g * R * CH + i] =
                            part[(size_t) g * R * CH + i] * ks[cc * KS + 2 * g] + st[SG0 + i] * ks[cc * KS + 2 * g + 1];
                    }
                } else {
                    J::fill(sg, c, 0.0f);
                    for (int kk = 0; kk < 4; ++kk) {
                        MBc b;
                        J::load(sg, b, at(kvq, KH + (size_t) g * 64 + (size_t) kk * T16), KR);
                        J::mad(sg, c, qa[kk], b, c);
                        J::mad(sg, c, qb[kk], b, c);
                    }
                    J::store(sg, c, at(part, (size_t) g * R * CH), CH);
                }
            }
            sycl::group_barrier(grp);

            // online softmax as in PromptAttn: row t / 8, CH / 8 cells each, 8 neighbouring lanes a row; the groups'
            // partials in order, each times its K scale
            {
                constexpr int PER = CH / 8;
                const int r = t / 8, sub = t % 8;
                float x[PER], mxv = NEG_INF;
                for (int j = 0; j < PER; ++j) {
                    const int c = sub * PER + j;
                    const auto pt = [&](int gg) { return part[((size_t) gg * R + r) * CH + c]; };
                    float sc;
                    if constexpr (KF == kI8 || KF == kI4r)
                        sc = ((pt(0) * ks[c * NG + 0] + pt(1) * ks[c * NG + 1]) + pt(2) * ks[c * NG + 2]) +
                             pt(3) * ks[c * NG + 3];
                    else
                        sc = ((pt(0) + pt(1)) + pt(2)) + pt(3);
                    bool in = c < nh && rows[c] >= 0;
                    if constexpr (QG > 1) in = in && ((cmask[c] >> (r / GH)) & 1);
                    x[j] = in ? sc * qdown : NEG_INF;
                    mxv = sycl::fmax(mxv, x[j]);
                }
                for (int o = 1; o < 8; o <<= 1) mxv = sycl::fmax(mxv, strata_shfl_xor(sg, mxv, o));
                const float m_old = mrow[r];
                const float m_new = m_old == NEG_INF || mxv > m_old + TAU ? mxv : m_old;
                float sum = 0.0f;
                for (int j = 0; j < PER; ++j) {
                    const float e = x[j] == NEG_INF ? 0.0f : sycl::exp2(x[j] - m_new);
                    part[(size_t) r * CH + (size_t) (sub * PER + j)] = e;   // this work-item's own cells
                    sum += e;
                }
                for (int o = 1; o < 8; o <<= 1) sum += strata_shfl_xor(sg, sum, o);
                if (sub == 0) {
                    const float a = m_old == m_new ? 1.0f : m_old == NEG_INF ? 0.0f : sycl::exp2(m_old - m_new);
                    alpha[r] = a;
                    lsum[r] = sycl::fma(lsum[r], a, sum);
                    mrow[r] = m_new;
                }
            }
            sycl::group_barrier(grp);

            // p.v of the 16 rows and this sub-group's 64 dims: p' = p * vscale / unit, hi + lo, one p' per V scale
            // group (two of 32 dims for Q4_0, whose scales are signed), with the chunk's unit its largest |V scale|
            // of the 64 dims / PSCALE (FP16 V: 1 / PSCALE, a power of two)
            {
                float unit = 1.0f / PSCALE, vup = PSCALE;
                if constexpr (VF != kF16) {
                    float vm = 0.0f;
                    if (lane < CH)
                        for (int vp = 0; vp < VPG; ++vp) vm = sycl::fmax(vm, sycl::fabs(vs[lane * VS + g * VPG + vp]));
                    vm = sycl::reduce_over_group(sg, vm, sycl::maximum<float>());
                    unit = vm * (1.0f / PSCALE);
                    vup = vm > 0.0f ? PSCALE / vm : 0.0f;
                }
                for (int vp = 0; vp < VPG; ++vp) {
                    const int vg = g * VPG + vp;
                    for (int e = lane; e < R * CH; e += pm::SG) {
                        const float w = VF == kF16 ? vup : vs[(e % CH) * VS + vg] * vup;
                        half hi, lo;
                        Pa::split(part[e] * w, hi, lo);
                        pp[(size_t) (2 * vg) * R * CH + e] = hi;
                        pp[(size_t) (2 * vg + 1) * R * CH + e] = lo;
                    }
                }
                sycl::group_barrier(sg);
                MA ph, pl;
                for (int nt = 0; nt < 4; ++nt) {
                    if (nt % (4 / VPG) == 0) {   // the V scale group of these 16 dims
                        const int vg = g * VPG + nt / (4 / VPG);
                        J::load(sg, ph, at(pp, (size_t) (2 * vg) * R * CH), CH);
                        J::load(sg, pl, at(pp, (size_t) (2 * vg + 1) * R * CH), CH);
                    }
                    MC acc;
                    J::fill(sg, acc, 0.0f);
                    MBr b;
                    J::load(sg, b, at(kvq, VH + (size_t) g * 64 + (size_t) nt * T16), KR);
                    J::mad(sg, acc, ph, b, acc);
                    J::mad(sg, acc, pl, b, acc);
                    // through local memory a tile at a time (a quarter of the 16 x 64 staging: the work-group's local
                    // memory, and so how many fit on a compute unit, set this kernel's speed on the RTX 4070)
                    sycl::group_barrier(sg);   // the previous tile's values are read
                    J::store(sg, acc, at(st, SG0), T16);
                    sycl::group_barrier(sg);
                    for (int i = 0; i < TPL; ++i) {
                        const int e = lane + pm::SG * i;
                        o[nt * TPL + i] = sycl::fma(o[nt * TPL + i], alpha[e / T16], st[SG0 + e] * unit);
                    }
                }
            }
        }
        for (int i = 0; i < OPL; ++i) {
            const int e = lane + pm::SG * (i % TPL), r = e / T16, col = (i / TPL) * T16 + e % T16;
            if (r < nr) {
                const float l = lsum[r];
                out[row(r) + g * 64 + col] = l > 0.0f ? o[i] / l : 0.0f;
            }
        }
#endif
    }
    auto get(syclex::properties_tag) const { return syclex::properties{syclex::sub_group_size<STRATA_SUB_GROUP(pm::SG)>}; }
};

// the work-group's local memory, as launch_mma allocates it (the most, Q4_0 K and V's)
constexpr size_t mma_local_bytes() {
    constexpr size_t KS = PromptAttnMma<kQ4, kQ4>::KS, VS = PromptAttnMma<kQ4, kQ4>::VS;
    return (size_t) PromptAttnMma<kF16, kF16>::KV_HALVES * 2 + (size_t) pm::CH * 8 + (size_t) pm::CH * (KS + VS) * 4 +
           (size_t) NG * R * pm::CH * 4 + (size_t) 2 * VS * R * pm::CH * 2 + (size_t) NG * R * pm::T16 * 4 +
           (size_t) 3 * R * 4;
}

// QG > 1: ids, masks and steps are union_lists' (cap its ucap), n_q the queries (their groups the grid)
template<int KF, int VF, int GH = G, int QG = 1>
sycl::event launch_mma(sycl::queue& q, const float* qv, QsaAttnPools p, const int32_t* ids, const int32_t* steps,
                       int64_t cap, int64_t n_kv, int64_t page_size, float* attn, int64_t n_q,
                       const uint8_t* masks = nullptr) {
    const float scale_log2 = 1.4426950408889634f / std::sqrt((float) HD);
    return q.submit([&](sycl::handler& h) {
        using K = PromptAttnMma<KF, VF, GH, QG>;
        K k{qv, p, ids, steps, cap, n_kv, page_size, scale_log2, attn, masks, n_q,
            sycl::local_accessor<half, 1>(sycl::range<1>(K::KV_HALVES), h),
            sycl::local_accessor<long long, 1>(sycl::range<1>(pm::CH), h),
            sycl::local_accessor<int, 1>(sycl::range<1>(QG > 1 ? pm::CH : 1), h),
            sycl::local_accessor<float, 1>(sycl::range<1>((size_t) pm::CH * K::KS), h),
            sycl::local_accessor<float, 1>(sycl::range<1>((size_t) pm::CH * K::VS), h),
            sycl::local_accessor<float, 1>(sycl::range<1>((size_t) NG * R * pm::CH), h),
            sycl::local_accessor<half, 1>(sycl::range<1>((size_t) 2 * K::VS * R * pm::CH), h),
            sycl::local_accessor<float, 1>(sycl::range<1>((size_t) NG * R * pm::T16), h),
            sycl::local_accessor<float, 1>(sycl::range<1>(R), h),
            sycl::local_accessor<float, 1>(sycl::range<1>(R), h),
            sycl::local_accessor<float, 1>(sycl::range<1>(R), h)};
        h.parallel_for(sycl::nd_range<2>({(size_t) n_kv, (size_t) ((n_q + QG - 1) / QG) * pm::WG}, {1, pm::WG}), k);
    });
}

// RDNA3 and RDNA4 (the WMMA instructions, amd_wmma.hpp), INT8 K and V: native INT8 WMMA (wmma_i32_16x16x16_iu8)
// with exact 3-plane quantization (signed hi, signed lo, unsigned mid = 24 bits) for Q and P*vscale, zero vector-ALU
// byte-to-FP16 conversion on K/V, and bank-conflict-free transposed V staging in LDS.
namespace pw {
constexpr int SG = 32, NSG = NG, WG = NSG * SG, CH = 32, PR = CH + 1, VR = 72 / 4;   // VR=18: 8*18=144=16 mod 32 -> 0 bank conflicts
#if STRATA_AMD_WMMA
inline xe::wmma::iv8 mad_u8s8(const xe::wmma::s8f& a, const xe::wmma::s8f& b, const xe::wmma::iv8& c) {
#if defined(__GFX12__)
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false, a, true, b, c, false);
#else
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, a, true, b, c, false);
#endif
}
inline void split2(float x, int& h, int& l) {
    const int X = (int) sycl::rint(x * 256.0f);
    h = (X + 128) >> 8;
    l = X - (h << 8);
}
inline void split3(float x, int& h, int& l, int& m) {
    const int X = (int) sycl::rint(x * 65536.0f);
    h = (X + 32768) >> 16;
    const int r = X - (h << 16);
    l = r >> 8;
    m = r & 255;
}
inline uint32_t pack4(int a, int b, int c, int d) {
    return (uint32_t) (a & 0xff) | ((uint32_t) (b & 0xff) << 8) | ((uint32_t) (c & 0xff) << 16) |
           ((uint32_t) (d & 0xff) << 24);
}
inline float join2(int h, int l) {
    return (float) h + (float) l * (1.0f / 256.0f);
}
inline float join3(int h, int l, int m) {
    return (float) h + (float) (l * 256 + m) * (1.0f / 65536.0f);
}
inline void tr4x4(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint32_t* o) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        o[k] = ((w0 >> (8 * k)) & 0xffu) | (((w1 >> (8 * k)) & 0xffu) << 8) | (((w2 >> (8 * k)) & 0xffu) << 16) |
               (((w3 >> (8 * k)) & 0xffu) << 24);
    }
}
#endif
}  // namespace pw
template<int I4R_BITS = 0, int GH = G, int QG = 1, int EPI = 0, int PLANES = 3>
struct PromptAttnWmma {
    static_assert(GH * QG <= 16, "PromptAttnWmma rows must fit one 16-row WMMA tile");
    static_assert(PLANES >= 1 && PLANES <= 3, "PromptAttnWmma supports 1, 2, or 3 INT8 planes");
    static constexpr int NR = GH * QG;
    const float* qv;
    QsaAttnPools p;
    const int32_t* ids;
    const int32_t* steps;
    int64_t cap, n_kv, page_size;
    float scale_log2;
    float* attn;
    const uint8_t* masks;
    int64_t n_q;
    const void* q_gate;
    uint16_t* out_f16;
    int8_t* out_xq;
    float* out_xs;
    const float* xform_smooth_inv;
    const uint8_t* xform_sign;
    float act_scale;
    uint32_t epi_flags;
    sycl::local_accessor<float, 1> part;    // [NG][NR][PR]: q.k per 64-dim group (reused in EPI==2)
    sycl::local_accessor<float, 1> pr;      // [NR][PR]: p
    sycl::local_accessor<float, 1> vs;      // [NG][CH]: V's scales
    sycl::local_accessor<int, 1> valid;     // [CH]: bitmask (QG>1) or 0/1 validity (QG==1)
    sycl::local_accessor<uint32_t, 1> vq;   // [NG][CH][VR]: V packed as {j=0..3} bytes per d_loc=0..15
    sycl::local_accessor<float, 1> mrow, lsum, alpha;

    [[sycl::reqd_work_group_size(1, pw::WG), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(pw::SG))]]
    void operator()(sycl::nd_item<2> it) const {
#if !STRATA_AMD_WMMA
        (void) it;   // only RDNA3 and RDNA4 launch it (has_form(wmma))
#else
        namespace W = xe::wmma;
        using W::KN;
        using W::KOFF;
        using pw::CH;
        using pw::PR;
        const auto grp = it.get_group();
        const auto sg = it.get_sub_group();
        const int64_t kvh = (int64_t) it.get_group(0), gq = (int64_t) it.get_group(1);
        const int64_t qi = gq * QG;
        const int t = (int) it.get_local_id(1), g = (int) sg.get_group_linear_id();
        const int lane = (int) sg.get_local_linear_id(), col = lane & 15, hf = lane >> 4;
        const int dim0 = g * 64;
        const int64_t n_head = n_kv * GH;
        const int nr = (QG == 1) ? GH : GH * (int) sycl::min((int64_t) QG, n_q - qi);
        const auto row_off = [&](int r) -> int64_t {
            if constexpr (QG == 1) return (int64_t) r * HD;
            else return (int64_t) (r / GH) * n_head * HD + (int64_t) (r % GH) * HD;
        };
        const auto h2f = [](uint16_t b) { return (float) sycl::bit_cast<_Float16>(b); };
        const float* qp = qv + qi * n_head * HD + kvh * GH * HD;
        float* out = attn ? (attn + qi * n_head * HD + kvh * GH * HD) : nullptr;
        const int32_t* sel = ids + gq * cap;
        const int n = (QG == 1) ? steps[qi * kStepCount + kStepWidth] : steps[gq];

        // Per-(row, 64-dim group) 3-plane INT8 quantization of Q for native INT8 WMMA.
        float qbuf[4][KN];
        float qmx = 0.0f;
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
#pragma unroll
            for (int e = 0; e < KN; ++e) {
                const float x = col < nr ? qp[row_off(col) + dim0 + kk * 16 + hf * KOFF + e] : 0.0f;
                qbuf[kk][e] = x;
                qmx = sycl::fmax(qmx, sycl::fabs(x));
            }
        }
        if constexpr (KN == 8) qmx = sycl::fmax(qmx, strata_shfl_xor(sg, qmx, 16));
        const float qup = qmx > 0.0f ? 127.0f / qmx : 0.0f;
        const float qinv_col = qmx * (1.0f / 127.0f);
        float qinv_e[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) qinv_e[e] = sycl::select_from_group(sg, qinv_col, W::row_of(hf, e));
        W::s8f qa_h[4], qa_l[4], qa_m[4];
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
#pragma unroll
            for (int w = 0; w < KN / 4; ++w) {
                int hh[4], ll[4], mm[4];
                if constexpr (PLANES == 1) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        hh[i] = (int) sycl::clamp(sycl::rint(qbuf[kk][w * 4 + i] * qup), -127.0f, 127.0f);
                    }
                    qa_h[kk][w] = (int) pw::pack4(hh[0], hh[1], hh[2], hh[3]);
                } else if constexpr (PLANES == 2) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) pw::split2(qbuf[kk][w * 4 + i] * qup, hh[i], ll[i]);
                    qa_h[kk][w] = (int) pw::pack4(hh[0], hh[1], hh[2], hh[3]);
                    qa_l[kk][w] = (int) pw::pack4(ll[0], ll[1], ll[2], ll[3]);
                } else {
#pragma unroll
                    for (int i = 0; i < 4; ++i) pw::split3(qbuf[kk][w * 4 + i] * qup, hh[i], ll[i], mm[i]);
                    qa_h[kk][w] = (int) pw::pack4(hh[0], hh[1], hh[2], hh[3]);
                    qa_l[kk][w] = (int) pw::pack4(ll[0], ll[1], ll[2], ll[3]);
                    qa_m[kk][w] = (int) pw::pack4(mm[0], mm[1], mm[2], mm[3]);
                }
            }
        }
        if (t < NR) { mrow[t] = NEG_INF; lsum[t] = 0.0f; }
        W::C acc[4];
        for (int j = 0; j < 4; ++j) W::fill(sg, acc[j], 0.0f);

        // chunk c0's pool row for this lane's cell, or -1 (past the selection, or a page the KV streaming left out)
        const auto row_at = [&](int c0) {
            long long r = -1;
            if (c0 + lane < n) {
                const int cell = sel[c0 + lane];
                const long long page = (long long) p.page_table[cell / page_size];
                if (page >= 0) r = (page * n_kv + kvh) * page_size + cell % page_size;
            }
            return r;
        };
        const auto msk_at = [&](int c0) -> int {
            if constexpr (QG == 1) return (c0 + lane < n) ? 1 : 0;
            else return (c0 + lane < n) ? (int) masks[gq * cap + c0 + lane] : 0;
        };
        // a chunk's reads: K first (consumed immediately by Q*K^T), then V (overlaps with Q*K^T before staging)
        struct Reads {
            long long row;
            int msk;
            u32x4 v[4];
            float vsc, ksc[2];
            uint32_t kx[2][4][KN / 4];
        };
        const auto fetch = [&](long long row, int msk, Reads& d) {
            d.row = row;
            d.msk = row >= 0 ? msk : 0;
            const long long rv = row >= 0 ? row : 0;
            if constexpr (I4R_BITS > 0) {
                constexpr int RB = HD * I4R_BITS / 8 + 4;
                for (int nt = 0; nt < 2; ++nt) {
                    const long long rr = sycl::select_from_group(sg, row, nt * 16 + col), rk = rr >= 0 ? rr : 0;
                    const uint8_t* kptr = p.k_i4r + (size_t) rk * (size_t) RB;
                    d.ksc[nt] = rr >= 0 ? i4r::row_half_scale<HD, I4R_BITS>(kptr) : 0.0f;
                    for (int kk = 0; kk < 4; ++kk) {
                        const int dd = dim0 + kk * 16 + hf * KOFF;
                        i4r::unpack_s8_8<HD, I4R_BITS>(kptr, dd, d.kx[nt][kk][0], d.kx[nt][kk][1]);
                        if constexpr (KN == 16)
                            i4r::unpack_s8_8<HD, I4R_BITS>(kptr, dd + 8, d.kx[nt][kk][2], d.kx[nt][kk][3]);
                    }
                }
                const uint8_t* vptr = p.v_i4r + (size_t) rv * (size_t) RB;
                for (int i = 0; i < 4; ++i) {
                    uint32_t w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
                    i4r::unpack_s8_8<HD, I4R_BITS>(vptr, dim0 + i * 16, w0, w1);
                    i4r::unpack_s8_8<HD, I4R_BITS>(vptr, dim0 + i * 16 + 8, w2, w3);
                    d.v[i] = u32x4{w0, w1, w2, w3};
                }
                d.vsc = row >= 0 ? i4r::row_half_scale<HD, I4R_BITS>(vptr) : 0.0f;
            } else {
                for (int nt = 0; nt < 2; ++nt) {
                    const long long rr = sycl::select_from_group(sg, row, nt * 16 + col), rk = rr >= 0 ? rr : 0;
                    d.ksc[nt] = rr >= 0 ? h2f(p.k_scale[rk * (HD / KV_Q8_GROUP) + g]) : 0.0f;
                    for (int kk = 0; kk < 4; ++kk) {
                        const int8_t* src = p.k_q + rk * HD + dim0 + kk * 16 + hf * KOFF;
                        if constexpr (KN == 8) {
                            const u32x2 w = *reinterpret_cast<const u32x2*>(src);
                            d.kx[nt][kk][0] = w[0];
                            d.kx[nt][kk][1] = w[1];
                        } else {
                            const u32x4 w = *reinterpret_cast<const u32x4*>(src);
                            for (int i = 0; i < KN / 4; ++i) d.kx[nt][kk][i] = w[i];
                        }
                    }
                }
                const u32x4* src = reinterpret_cast<const u32x4*>(p.v_q + rv * HD + dim0);
                for (int i = 0; i < 4; ++i) d.v[i] = src[i];
                d.vsc = row >= 0 ? h2f(p.v_scale[rv * (HD / KV_Q8_GROUP) + g]) : 0.0f;
            }
        };
        const auto compute = [&](const Reads& d) {
            // 1. Q * K^T via native 1/2/3-plane INT8 WMMA (zero FP16 conversion on K)
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                W::iv8 sh{0, 0, 0, 0, 0, 0, 0, 0};
                W::iv8 sl{0, 0, 0, 0, 0, 0, 0, 0};
                W::iv8 sm{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    W::s8f bk;
#pragma unroll
                    for (int w = 0; w < KN / 4; ++w) bk[w] = (int) d.kx[nt][kk][w];
                    sh = W::mad_s8(qa_h[kk], bk, sh);
                    if constexpr (PLANES >= 2) sl = W::mad_s8(qa_l[kk], bk, sl);
                    if constexpr (PLANES >= 3) sm = pw::mad_u8s8(qa_m[kk], bk, sm);
                }
                const float ksc = d.ksc[nt];
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int r = W::row_of(hf, e);
                    if (r < NR) {
                        const float dot = (PLANES == 1)   ? (float) sh[e]
                                          : (PLANES == 2) ? pw::join2(sh[e], sl[e])
                                                          : pw::join3(sh[e], sl[e], sm[e]);
                        part[((size_t) g * NR + r) * PR + nt * 16 + col] = dot * qinv_e[e] * ksc;
                    }
                }
            }
            // 2. Stage V transposed across the 4 dim-tiles j=0..3 so each word holds {d_loc, d_loc+16, d_loc+32, d_loc+48}
            uint32_t* vrow = &vq[((size_t) g * CH + lane) * pw::VR];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint32_t tr[4];
                pw::tr4x4(d.v[0][k], d.v[1][k], d.v[2][k], d.v[3][k], tr);
#pragma unroll
                for (int m = 0; m < 4; ++m) vrow[k * 4 + m] = tr[m];
            }
            vs[g * CH + lane] = d.vsc;
            if (g == 0) valid[lane] = d.msk;
            sycl::group_barrier(grp);
            // 3. Online softmax: row t / 8, 4 cells each, 8 neighbouring lanes a row
            if (t < NR * 8) {
                constexpr int PER = CH / 8;
                const int r = t / 8, sub = t % 8;
                const int q_bit = (QG == 1) ? 1 : (1 << (r / GH));
                float x[PER], mxv = NEG_INF;
                for (int j = 0; j < PER; ++j) {
                    const int c = sub * PER + j;
                    const auto pt = [&](int gg) { return part[((size_t) gg * NR + r) * PR + c]; };
                    const float sc = ((pt(0) + pt(1)) + pt(2)) + pt(3);
                    x[j] = (r < nr && (valid[c] & q_bit) != 0) ? sc * scale_log2 : NEG_INF;
                    mxv = sycl::fmax(mxv, x[j]);
                }
                for (int o = 1; o < 8; o <<= 1) mxv = sycl::fmax(mxv, strata_shfl_xor(sg, mxv, o));
                const float m_old = mrow[r];
                const float m_new = m_old == NEG_INF || mxv > m_old + TAU ? mxv : m_old;
                float sum = 0.0f;
                for (int j = 0; j < PER; ++j) {
                    const float e = x[j] == NEG_INF ? 0.0f : sycl::exp2(x[j] - m_new);
                    pr[(size_t) r * PR + (size_t) (sub * PER + j)] = e;
                    sum += e;
                }
                for (int o = 1; o < 8; o <<= 1) sum += strata_shfl_xor(sg, sum, o);
                if (sub == 0) {
                    const float a = m_old == m_new ? 1.0f : m_old == NEG_INF ? 0.0f : sycl::exp2(m_old - m_new);
                    alpha[r] = a;
                    lsum[r] = sycl::fma(lsum[r], a, sum);
                    mrow[r] = m_new;
                }
            }
            sycl::group_barrier(grp);
            // 4. P * V via native 1/2/3-plane INT8 WMMA with 0-bank-conflict 32-bit V loads + in-register 4x4 transpose
            float pbuf[2][KN];
            float pmx = 0.0f;
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int cb = ks * 16 + hf * KOFF;
#pragma unroll
                for (int e = 0; e < KN; ++e) {
                    const float w = col < nr ? pr[(size_t) col * PR + cb + e] * vs[g * CH + cb + e] : 0.0f;
                    pbuf[ks][e] = w;
                    pmx = sycl::fmax(pmx, sycl::fabs(w));
                }
            }
            if constexpr (KN == 8) pmx = sycl::fmax(pmx, strata_shfl_xor(sg, pmx, 16));
            constexpr float kPMax = (PLANES == 1) ? 255.0f : 127.0f;
            const float pup = pmx > 0.0f ? kPMax / pmx : 0.0f;
            const float pinv_col = pmx * (1.0f / kPMax);
            float pinv_e[8], a[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int r = W::row_of(hf, e);
                pinv_e[e] = sycl::select_from_group(sg, pinv_col, r);
                a[e] = r < nr ? alpha[r] : 0.0f;
            }
            W::s8f pa_h[2], pa_l[2], pa_m[2];
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
                for (int w = 0; w < KN / 4; ++w) {
                    int hh[4], ll[4], mm[4];
                    if constexpr (PLANES == 1) {
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            hh[i] = (int) sycl::clamp(sycl::rint(pbuf[ks][w * 4 + i] * pup), 0.0f, 255.0f);
                        }
                        pa_h[ks][w] = (int) pw::pack4(hh[0], hh[1], hh[2], hh[3]);
                    } else if constexpr (PLANES == 2) {
#pragma unroll
                        for (int i = 0; i < 4; ++i) pw::split2(pbuf[ks][w * 4 + i] * pup, hh[i], ll[i]);
                        pa_h[ks][w] = (int) pw::pack4(hh[0], hh[1], hh[2], hh[3]);
                        pa_l[ks][w] = (int) pw::pack4(ll[0], ll[1], ll[2], ll[3]);
                    } else {
#pragma unroll
                        for (int i = 0; i < 4; ++i) pw::split3(pbuf[ks][w * 4 + i] * pup, hh[i], ll[i], mm[i]);
                        pa_h[ks][w] = (int) pw::pack4(hh[0], hh[1], hh[2], hh[3]);
                        pa_l[ks][w] = (int) pw::pack4(ll[0], ll[1], ll[2], ll[3]);
                        pa_m[ks][w] = (int) pw::pack4(mm[0], mm[1], mm[2], mm[3]);
                    }
                }
            }
            const uint32_t* vq_g = &vq[(size_t) g * CH * pw::VR];
            W::s8f bv[2][4];
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int cb = ks * 16 + hf * KOFF;
#pragma unroll
                for (int w = 0; w < KN / 4; ++w) {
                    const uint32_t w0 = vq_g[(size_t) (cb + w * 4 + 0) * pw::VR + col];
                    const uint32_t w1 = vq_g[(size_t) (cb + w * 4 + 1) * pw::VR + col];
                    const uint32_t w2 = vq_g[(size_t) (cb + w * 4 + 2) * pw::VR + col];
                    const uint32_t w3 = vq_g[(size_t) (cb + w * 4 + 3) * pw::VR + col];
                    uint32_t tr[4];
                    pw::tr4x4(w0, w1, w2, w3, tr);
#pragma unroll
                    for (int j = 0; j < 4; ++j) bv[ks][j][w] = (int) tr[j];
                }
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                W::iv8 th{0, 0, 0, 0, 0, 0, 0, 0};
                W::iv8 tl{0, 0, 0, 0, 0, 0, 0, 0};
                W::iv8 tm{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    if constexpr (PLANES == 1) {
                        th = pw::mad_u8s8(pa_h[ks], bv[ks][j], th);
                    } else {
                        th = W::mad_s8(pa_h[ks], bv[ks][j], th);
                        tl = W::mad_s8(pa_l[ks], bv[ks][j], tl);
                        if constexpr (PLANES >= 3) tm = pw::mad_u8s8(pa_m[ks], bv[ks][j], tm);
                    }
                }
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float pv = (PLANES == 1)   ? (float) th[e]
                                     : (PLANES == 2) ? pw::join2(th[e], tl[e])
                                                     : pw::join3(th[e], tl[e], tm[e]);
                    acc[j].v[e] = sycl::fma(acc[j].v[e], a[e], pv * pinv_e[e]);
                }
            }
            // no barrier: vq and vs are this sub-group's own, and part, pr, alpha and valid change only after the next
            // chunk's first barrier, which every sub-group reaches after this p.v
        };
        const int nch = (n + CH - 1) / CH;
        long long next = nch > 0 ? row_at(0) : -1;
        int next_msk = nch > 0 ? msk_at(0) : 0;
        for (int ci = 0; ci < nch; ++ci) {
            Reads d;
            fetch(next, next_msk, d);
            if (ci + 1 < nch) {
                next = row_at((ci + 1) * CH);
                next_msk = msk_at((ci + 1) * CH);
            }
            compute(d);
        }
        sycl::group_barrier(grp);   // lsum's start where the selection is empty (else the last chunk's barrier did)
        if constexpr (EPI == 0) {
            for (int e = 0; e < 8; ++e) {
                const int r = W::row_of(hf, e);
                if (r >= nr) continue;
                const float l = lsum[r], inv = l > 0.0f ? 1.0f / l : 0.0f;
                for (int j = 0; j < 4; ++j) out[row_off(r) + dim0 + j * 16 + col] = acc[j].v[e] * inv;
            }
        } else if constexpr (EPI == 1) {
            const bool g_bf16 = (epi_flags & 1u) != 0u;
            for (int e = 0; e < 8; ++e) {
                const int r = W::row_of(hf, e);
                if (r >= nr) continue;
                const float l = lsum[r], inv = l > 0.0f ? 1.0f / l : 0.0f;
                const size_t head_idx =
                    (size_t) (qi + r / GH) * (size_t) n_head + (size_t) kvh * GH + (size_t) (r % GH);
                const size_t gate_base = head_idx * 512u + 256u + (size_t) dim0;
                uint16_t* dst = out_f16 + head_idx * HD + dim0;
                for (int j = 0; j < 4; ++j) {
                    const int d_loc = j * 16 + col;
                    const float gv =
                        g_bf16 ? sycl::bit_cast<float>(
                                     (uint32_t) static_cast<const uint16_t*>(q_gate)[gate_base + d_loc] << 16)
                               : static_cast<const float*>(q_gate)[gate_base + d_loc];
                    const float gated = (acc[j].v[e] * inv) / (1.0f + sycl::exp(-gv));
                    dst[d_loc] = f16_gpu::f16_from_f32(gated);
                }
            }
        } else {
            // EPI == 2: gated (+ FP16 round parity) -> reuse part LDS [kEpiRows][256] -> each wave transforms a full
            // 256-dim head in registers (optional smooth_inv + sign + FWHT128/256 + act_scale) -> INT8 quantize.
            constexpr int kEpiRows = (NR >= 16) ? 8 : (NR >= 8) ? 4 : 2;
            static_assert(NG * NR * pw::PR >= kEpiRows * HD, "part LDS holds kEpiRows x 256 floats");
            const bool g_bf16 = (epi_flags & 1u) != 0u;
            const bool rot128 = (epi_flags & 2u) != 0u;
            const bool rot256 = (epi_flags & 8u) != 0u;
            const bool zero_empty = (epi_flags & 16u) != 0u;
            float* s_epi = part.template get_multi_ptr<sycl::access::decorated::no>().get();
            for (int r_base = 0; r_base < nr; r_base += kEpiRows) {
                for (int e = 0; e < 8; ++e) {
                    const int r = W::row_of(hf, e);
                    if (r < r_base || r >= r_base + kEpiRows || r >= nr) continue;
                    const float l = lsum[r], inv = l > 0.0f ? 1.0f / l : 0.0f;
                    const size_t head_idx =
                        (size_t) (qi + r / GH) * (size_t) n_head + (size_t) kvh * GH + (size_t) (r % GH);
                    const size_t gate_base = head_idx * 512u + 256u + (size_t) dim0;
                    float* dst_row = s_epi + (size_t) (r - r_base) * HD + dim0;
                    for (int j = 0; j < 4; ++j) {
                        const int d_loc = j * 16 + col;
                        const float gv =
                            g_bf16 ? sycl::bit_cast<float>(
                                         (uint32_t) static_cast<const uint16_t*>(q_gate)[gate_base + d_loc] << 16)
                                   : static_cast<const float*>(q_gate)[gate_base + d_loc];
                        const _Float16 h = (_Float16) ((acc[j].v[e] * inv) / (1.0f + sycl::exp(-gv)));
                        dst_row[d_loc] = (float) h;
                    }
                }
                sycl::group_barrier(grp);
                for (int r_loc = g; r_loc < kEpiRows; r_loc += NG) {
                    const int r = r_base + r_loc;
                    if (r >= nr) continue;
                    const sycl::float4 f0 = *reinterpret_cast<const sycl::float4*>(
                        s_epi + (size_t) r_loc * HD + (size_t) lane * 4u);
                    const sycl::float4 f1 = *reinterpret_cast<const sycl::float4*>(
                        s_epi + (size_t) r_loc * HD + 128u + (size_t) lane * 4u);
                    float v0[4] = {f0.x(), f0.y(), f0.z(), f0.w()};
                    float v1[4] = {f1.x(), f1.y(), f1.z(), f1.w()};
                    if (rot128 || rot256) {
                        const size_t col0 = (size_t) (kvh * GH + (r % GH)) * 256u + (size_t) lane * 4u;
                        const size_t col1 = col0 + 128u;
                        if (xform_smooth_inv != nullptr) {
                            const sycl::float4 sm0 = *reinterpret_cast<const sycl::float4*>(xform_smooth_inv + col0);
                            const sycl::float4 sm1 = *reinterpret_cast<const sycl::float4*>(xform_smooth_inv + col1);
                            v0[0] *= sm0.x(); v0[1] *= sm0.y(); v0[2] *= sm0.z(); v0[3] *= sm0.w();
                            v1[0] *= sm1.x(); v1[1] *= sm1.y(); v1[2] *= sm1.z(); v1[3] *= sm1.w();
                        }
                        if (xform_sign != nullptr) {
                            const uint32_t sb0 = xform_sign[col0 >> 3];
                            const uint32_t sb1 = xform_sign[col1 >> 3];
                            const int bshift = (lane & 1) * 4;
#pragma unroll
                            for (int c = 0; c < 4; ++c) {
                                const uint32_t m0 = ((sb0 >> (bshift + c)) & 1u) << 31u;
                                const uint32_t m1 = ((sb1 >> (bshift + c)) & 1u) << 31u;
                                v0[c] = sycl::bit_cast<float>(sycl::bit_cast<uint32_t>(v0[c]) ^ m0);
                                v1[c] = sycl::bit_cast<float>(sycl::bit_cast<uint32_t>(v1[c]) ^ m1);
                            }
                        }
                        xe::hadamard_sub_group_block_vec4<128, 32>(sg, lane, v0);
                        xe::hadamard_sub_group_block_vec4<128, 32>(sg, lane, v1);
                        if (rot256) {
#pragma unroll
                            for (int c = 0; c < 4; ++c) {
                                const float a0 = v0[c], a1 = v1[c];
                                v0[c] = a0 + a1;
                                v1[c] = a0 - a1;
                            }
                        }
                        if (act_scale != 1.0f) {
#pragma unroll
                            for (int c = 0; c < 4; ++c) {
                                v0[c] *= act_scale;
                                v1[c] *= act_scale;
                            }
                        }
                    }
                    const size_t head_idx =
                        (size_t) (qi + r / GH) * (size_t) n_head + (size_t) kvh * GH + (size_t) (r % GH);
                    auto quant_store_half = [&](const float (&vh)[4], size_t half_b) {
                        float amax = sycl::fmax(sycl::fmax(sycl::fabs(vh[0]), sycl::fabs(vh[1])),
                                                sycl::fmax(sycl::fabs(vh[2]), sycl::fabs(vh[3])));
                        amax = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
                        const float sc = amax > 0.0f ? amax * (1.0f / 127.0f) : (zero_empty ? 0.0f : 1.0f);
                        const float inv_s = amax > 0.0f ? 1.0f / sc : 0.0f;
                        auto q_u8 = [](float x) noexcept -> uint32_t {
                            return (uint32_t) (uint8_t) (int8_t) sycl::clamp(sycl::rint(x), -127.0f, 127.0f);
                        };
                        const uint32_t p4 = q_u8(vh[0] * inv_s) | (q_u8(vh[1] * inv_s) << 8) |
                                            (q_u8(vh[2] * inv_s) << 16) | (q_u8(vh[3] * inv_s) << 24);
                        *reinterpret_cast<uint32_t*>(out_xq + head_idx * HD + half_b * 128u + (size_t) lane * 4u) = p4;
                        if (lane == 0) out_xs[head_idx * 2u + half_b] = sc;
                    };
                    quant_store_half(v0, 0u);
                    quant_store_half(v1, 1u);
                }
                if (r_base + kEpiRows < nr) sycl::group_barrier(grp);
            }
        }
#endif
    }
};

// the work-group's local memory, as launch_wmma allocates it
template<int GH = G, int QG = 1>
constexpr size_t wmma_local_bytes() {
    constexpr int NR = GH * QG;
    return ((size_t) NG * NR * pw::PR + (size_t) NR * pw::PR + (size_t) NG * pw::CH + (size_t) 3 * 16) * 4 + (size_t) pw::CH * 4 +
           (size_t) NG * pw::CH * pw::VR * 4;
}

inline int qsa_int8_planes(int i4r_bits, bool kv_1plane = false) noexcept {
    static const int env_p = [] {
        const char* v = strata::env_get("QSA_PLANES");
        if (v == nullptr || v[0] == '\0') return 0;
        const int p = (int) std::strtol(v, nullptr, 10);
        return (p >= 1 && p <= 3) ? p : 0;
    }();
    if (env_p != 0) return env_p;
    // 4/6-bit rotated KV sits below 1-plane INT8 Q / UINT8 P quantization noise (RX 9060 XT 32k KL <= 1.5e-5, -19% attn);
    // full 8-bit KV defaults to 2-plane (15-bit) matching Intel ESIMD QSA_GQA_QL/PL=2.
    return (i4r_bits > 0 || kv_1plane) ? 1 : 2;
}

template<int I4R_BITS = 0, int GH = G, int QG = 1, int EPI = 0, int PLANES = 3>
sycl::event submit_wmma_planes(sycl::queue& q, const float* qv, QsaAttnPools p, const int32_t* ids,
                               const int32_t* steps, int64_t cap, int64_t n_kv, int64_t page_size, float* attn,
                               int64_t n_q, const uint8_t* masks, const QsaAttnEpilogue* epi) {
    constexpr int NR = GH * QG;
    const float scale_log2 = 1.4426950408889634f / std::sqrt((float) HD);
    const size_t groups = (QG == 1) ? (size_t) n_q : (size_t) ((n_q + QG - 1) / QG);
    const void* q_gate = epi ? epi->q_gate : nullptr;
    uint16_t* out_f16 = epi ? epi->out_f16 : nullptr;
    int8_t* out_xq = epi ? epi->out_xq : nullptr;
    float* out_xs = epi ? epi->out_xs : nullptr;
    const float* xform_sm = epi ? epi->xform_smooth_inv : nullptr;
    const uint8_t* xform_sg = epi ? epi->xform_sign : nullptr;
    const float act_sc = epi ? epi->act_scale : 1.0f;
    const uint32_t epi_flags =
        epi ? ((epi->gate_bf16 ? 1u : 0u) | (epi->rotated ? 2u : 0u) | (epi->rot256 ? 8u : 0u) |
               (epi->zero_empty_scale ? 16u : 0u))
            : 0u;
    return q.submit([&](sycl::handler& h) {
        PromptAttnWmma<I4R_BITS, GH, QG, EPI, PLANES> k{qv, p, ids, steps, cap, n_kv, page_size, scale_log2, attn,
                         masks, n_q, q_gate, out_f16, out_xq, out_xs, xform_sm, xform_sg, act_sc, epi_flags,
                         sycl::local_accessor<float, 1>(sycl::range<1>((size_t) NG * NR * pw::PR), h),
                         sycl::local_accessor<float, 1>(sycl::range<1>((size_t) NR * pw::PR), h),
                         sycl::local_accessor<float, 1>(sycl::range<1>((size_t) NG * pw::CH), h),
                         sycl::local_accessor<int, 1>(sycl::range<1>(pw::CH), h),
                         sycl::local_accessor<uint32_t, 1>(sycl::range<1>((size_t) NG * pw::CH * pw::VR), h),
                         sycl::local_accessor<float, 1>(sycl::range<1>(16), h),
                         sycl::local_accessor<float, 1>(sycl::range<1>(16), h),
                         sycl::local_accessor<float, 1>(sycl::range<1>(16), h)};
        h.parallel_for(sycl::nd_range<2>({(size_t) n_kv, groups * pw::WG}, {1, pw::WG}), k);
    });
}

template<int I4R_BITS = 0, int GH = G, int QG = 1, int EPI = 0>
sycl::event launch_wmma(sycl::queue& q, const float* qv, QsaAttnPools p, const int32_t* ids, const int32_t* steps,
                        int64_t cap, int64_t n_kv, int64_t page_size, float* attn, int64_t n_q,
                        const uint8_t* masks = nullptr, const QsaAttnEpilogue* epi = nullptr) {
    static const bool env_planes_set = [] {
        const char* v = strata::env_get("QSA_PLANES");
        return v != nullptr && v[0] != '\0';
    }();
    const int planes = (QG == 1 && I4R_BITS == 0 && !p.kv_1plane && !env_planes_set)
                           ? 3
                           : qsa_int8_planes(I4R_BITS, p.kv_1plane);
    if (planes == 1) {
        return submit_wmma_planes<I4R_BITS, GH, QG, EPI, 1>(q, qv, p, ids, steps, cap, n_kv, page_size, attn, n_q,
                                                            masks, epi);
    }
    if (planes == 2) {
        return submit_wmma_planes<I4R_BITS, GH, QG, EPI, 2>(q, qv, p, ids, steps, cap, n_kv, page_size, attn, n_q,
                                                            masks, epi);
    }
    return submit_wmma_planes<I4R_BITS, GH, QG, EPI, 3>(q, qv, p, ids, steps, cap, n_kv, page_size, attn, n_q, masks,
                                                        epi);
}

// The union of each QG neighbouring queries' selections (ids [n_q, cap], ascending, steps' widths): for group gq the
// cells ascending in uids [gq, ucap], bit j of umasks [gq, ucap] set where query gq * QG + j selected the cell, the
// count in ucount [gq].  A work-group a group: a cell is its first list's (no earlier list has it), and its place in
// the union is the sum over the lists of their own cells below it (a scan of each list's own flags)
template<int QG, bool Pad4 = false>
sycl::event union_lists(sycl::queue& q, const int32_t* ids, const int32_t* steps, int64_t cap, int64_t n_q,
                        int32_t* uids, uint8_t* umasks, int32_t* ucount, int64_t ucap) {
    constexpr int WG = 256;
    const int64_t groups = (n_q + QG - 1) / QG, cl = cap + 1;
    // Fast SLM-staged path for QG == 2: reads each id list from global memory once, runs all binary searches
    // in SLM, skips the trivial all-ones scan of list 0, and reuses list 1's cached lower_bound into list 0.
    // When Pad4 is true (ESIMD GQA union with page_size % 4 == 0), merges by 4-cell blocks (b = cell >> 2)
    // and pads partial blocks with mask=0 whenever 4 * n_blocks <= ucap, restoring 100% 4-cell alignment for
    // 2D block loads (fastk4/fastv) while falling back seamlessly to exact cell-level union on sparse inputs.
    if constexpr (QG == 2) {
        const size_t slm_cap = q.get_device().get_info<sycl::info::device::local_mem_size>();
        if constexpr (Pad4) {
            const size_t need_slm_pad = (size_t) (5 * cap + cl) * sizeof(int32_t);
            if (cap > 0 && (ucap & 3) == 0 && need_slm_pad <= slm_cap) {
                return q.submit([&](sycl::handler& h) {
                    sycl::local_accessor<int32_t, 1> s0(sycl::range<1>((size_t) cap), h);
                    sycl::local_accessor<int32_t, 1> s1(sycl::range<1>((size_t) cap), h);
                    sycl::local_accessor<int32_t, 1> sp0(sycl::range<1>((size_t) cap), h);
                    sycl::local_accessor<int32_t, 1> sc1(sycl::range<1>((size_t) cl), h);
                    sycl::local_accessor<int32_t, 1> b0(sycl::range<1>((size_t) cap), h);
                    sycl::local_accessor<int32_t, 1> b1(sycl::range<1>((size_t) cap), h);
                    h.parallel_for(sycl::nd_range<1>((size_t) groups * WG, WG), [=](sycl::nd_item<1> it) {
                        const auto grp = it.get_group();
                        const int64_t gq = (int64_t) it.get_group(0);
                        const int t = (int) it.get_local_id(0);
                        const int64_t q0 = gq * 2, q1 = q0 + 1;
                        const int n0 = q0 < n_q ? steps[q0 * kStepCount + kStepWidth] : 0;
                        const int n1 = q1 < n_q ? steps[q1 * kStepCount + kStepWidth] : 0;
                        const int32_t* l0 = ids + q0 * cap;
                        const int32_t* l1 = ids + q1 * cap;
                        for (int i = t; i < n0; i += WG) s0[i] = l0[i];
                        for (int i = t; i < n1; i += WG) s1[i] = l1[i];
                        sycl::group_barrier(grp);
                        auto scan_slm = [&](int len) {
                            const int per = (len + WG - 1) / WG;
                            const int i0 = sycl::min(t * per, len), i1 = sycl::min(i0 + per, len);
                            int sum = 0;
                            for (int i = i0; i < i1; ++i) sum += sc1[i];
                            int run = sycl::exclusive_scan_over_group(grp, sum, sycl::plus<int>());
                            sycl::group_barrier(grp);
                            for (int i = i0; i < i1; ++i) {
                                const int f = sc1[i];
                                sc1[i] = run;
                                run += f;
                            }
                            if (t == WG - 1) sc1[len] = run;
                            sycl::group_barrier(grp);
                        };
                        auto lower_b = [](const auto& arr, int len, int32_t key_b) {
                            int lo = 0, hi = len;
                            while (lo < hi) {
                                const int mid = (lo + hi) >> 1;
                                if ((arr[mid] >> 4) < key_b) lo = mid + 1; else hi = mid;
                            }
                            return lo;
                        };
                        const bool ok_pad = (n0 == 0 || (s0[0] >= 0 && s0[n0 - 1] < (1 << 29))) &&
                                            (n1 == 0 || (s1[0] >= 0 && s1[n1 - 1] < (1 << 29)));
                        if (ok_pad) {
                            for (int i = t; i < n0; i += WG)
                                sc1[i] = (i == 0 || (s0[i] >> 2) != (s0[i - 1] >> 2)) ? 1 : 0;
                            sycl::group_barrier(grp);
                            scan_slm(n0);
                            const int nb0 = sc1[n0];
                            for (int i = t; i < n0; i += WG) {
                                if (sc1[i + 1] != sc1[i]) {
                                    const int32_t b = s0[i] >> 2;
                                    uint32_t m4 = 1u << (s0[i] & 3);
                                    for (int k = 1; k < 4 && i + k < n0 && (s0[i + k] >> 2) == b; ++k)
                                        m4 |= 1u << (s0[i + k] & 3);
                                    b0[sc1[i]] = (b << 4) | (int32_t) m4;
                                }
                            }
                            sycl::group_barrier(grp);
                            for (int i = t; i < n1; i += WG)
                                sc1[i] = (i == 0 || (s1[i] >> 2) != (s1[i - 1] >> 2)) ? 1 : 0;
                            sycl::group_barrier(grp);
                            scan_slm(n1);
                            const int nb1 = sc1[n1];
                            for (int i = t; i < n1; i += WG) {
                                if (sc1[i + 1] != sc1[i]) {
                                    const int32_t b = s1[i] >> 2;
                                    uint32_t m4 = 1u << (s1[i] & 3);
                                    for (int k = 1; k < 4 && i + k < n1 && (s1[i + k] >> 2) == b; ++k)
                                        m4 |= 1u << (s1[i + k] & 3);
                                    b1[sc1[i]] = (b << 4) | (int32_t) m4;
                                }
                            }
                            sycl::group_barrier(grp);
                            for (int j = t; j < nb1; j += WG) {
                                const int32_t b = b1[j] >> 4;
                                const int p0 = lower_b(b0, nb0, b);
                                sp0[j] = p0;
                                sc1[j] = (p0 < nb0 && (b0[p0] >> 4) == b) ? 0 : 1;
                            }
                            sycl::group_barrier(grp);
                            scan_slm(nb1);
                            const int nb_u = nb0 + sc1[nb1];
                            if ((int64_t) nb_u * 4 <= ucap) {
                                int32_t* u = uids + gq * ucap;
                                uint8_t* m = umasks + gq * ucap;
                                for (int i = t; i < nb0; i += WG) {
                                    const int32_t pk0 = b0[i];
                                    const int32_t b = pk0 >> 4;
                                    const uint32_t m4_0 = (uint32_t) (pk0 & 15);
                                    const int p1 = lower_b(b1, nb1, b);
                                    const uint32_t m4_1 =
                                        (p1 < nb1 && (b1[p1] >> 4) == b) ? (uint32_t) (b1[p1] & 15) : 0u;
                                    const int at = (i + sc1[p1]) * 4;
                                    const int32_t base_c = b << 2;
                                    u[at + 0] = base_c + 0;
                                    u[at + 1] = base_c + 1;
                                    u[at + 2] = base_c + 2;
                                    u[at + 3] = base_c + 3;
                                    const uint32_t mw =
                                        (((m4_0 >> 0) & 1u) | (((m4_1 >> 0) & 1u) << 1)) |
                                        ((((m4_0 >> 1) & 1u) | (((m4_1 >> 1) & 1u) << 1)) << 8) |
                                        ((((m4_0 >> 2) & 1u) | (((m4_1 >> 2) & 1u) << 1)) << 16) |
                                        ((((m4_0 >> 3) & 1u) | (((m4_1 >> 3) & 1u) << 1)) << 24);
                                    *reinterpret_cast<uint32_t*>(m + at) = mw;
                                }
                                for (int j = t; j < nb1; j += WG) {
                                    if (sc1[j + 1] == sc1[j]) continue;
                                    const int32_t pk1 = b1[j];
                                    const int32_t b = pk1 >> 4;
                                    const uint32_t m4_1 = (uint32_t) (pk1 & 15);
                                    const int at = (sp0[j] + sc1[j]) * 4;
                                    const int32_t base_c = b << 2;
                                    u[at + 0] = base_c + 0;
                                    u[at + 1] = base_c + 1;
                                    u[at + 2] = base_c + 2;
                                    u[at + 3] = base_c + 3;
                                    const uint32_t mw =
                                        (((m4_1 >> 0) & 1u) << 1) |
                                        ((((m4_1 >> 1) & 1u) << 1) << 8) |
                                        ((((m4_1 >> 2) & 1u) << 1) << 16) |
                                        ((((m4_1 >> 3) & 1u) << 1) << 24);
                                    *reinterpret_cast<uint32_t*>(m + at) = mw;
                                }
                                if (t == 0) ucount[gq] = nb_u * 4;
                                return;
                            }
                            sycl::group_barrier(grp);
                        }
                        auto lower_slm = [](const auto& arr, int len, int32_t v) {
                            int lo = 0, hi = len;
                            while (lo < hi) {
                                const int mid = (lo + hi) >> 1;
                                if (arr[mid] < v) lo = mid + 1; else hi = mid;
                            }
                            return lo;
                        };
                        for (int i = t; i < n1; i += WG) {
                            const int32_t v = s1[i];
                            const int p0 = lower_slm(s0, n0, v);
                            sp0[i] = p0;
                            sc1[i] = (p0 < n0 && s0[p0] == v) ? 0 : 1;
                        }
                        sycl::group_barrier(grp);
                        scan_slm(n1);
                        int32_t* u = uids + gq * ucap;
                        uint8_t* m = umasks + gq * ucap;
                        for (int i = t; i < n0; i += WG) {
                            const int32_t v = s0[i];
                            const int p1 = lower_slm(s1, n1, v);
                            const int at = i + sc1[p1];
                            u[at] = v;
                            m[at] = (uint8_t) (1u | ((p1 < n1 && s1[p1] == v) ? 2u : 0u));
                        }
                        for (int i = t; i < n1; i += WG) {
                            if (sc1[i + 1] == sc1[i]) continue;
                            const int at = sp0[i] + sc1[i];
                            u[at] = s1[i];
                            m[at] = (uint8_t) 2u;
                        }
                        if (t == 0) ucount[gq] = n0 + sc1[n1];
                    });
                });
            }
        }
        const size_t need_slm = (size_t) (3 * cap + cl) * sizeof(int32_t);
        if (cap > 0 && need_slm <= slm_cap) {
            return q.submit([&](sycl::handler& h) {
                sycl::local_accessor<int32_t, 1> s0(sycl::range<1>((size_t) cap), h);
                sycl::local_accessor<int32_t, 1> s1(sycl::range<1>((size_t) cap), h);
                sycl::local_accessor<int32_t, 1> sp0(sycl::range<1>((size_t) cap), h);
                sycl::local_accessor<int32_t, 1> sc1(sycl::range<1>((size_t) cl), h);
                h.parallel_for(sycl::nd_range<1>((size_t) groups * WG, WG), [=](sycl::nd_item<1> it) {
                    const auto grp = it.get_group();
                    const int64_t gq = (int64_t) it.get_group(0);
                    const int t = (int) it.get_local_id(0);
                    const int64_t q0 = gq * 2, q1 = q0 + 1;
                    const int n0 = q0 < n_q ? steps[q0 * kStepCount + kStepWidth] : 0;
                    const int n1 = q1 < n_q ? steps[q1 * kStepCount + kStepWidth] : 0;
                    const int32_t* l0 = ids + q0 * cap;
                    const int32_t* l1 = ids + q1 * cap;
                    for (int i = t; i < n0; i += WG) s0[i] = l0[i];
                    for (int i = t; i < n1; i += WG) s1[i] = l1[i];
                    sycl::group_barrier(grp);
                    auto lower_slm = [](const auto& arr, int len, int32_t v) {
                        int lo = 0, hi = len;
                        while (lo < hi) {
                            const int mid = (lo + hi) >> 1;
                            if (arr[mid] < v) lo = mid + 1; else hi = mid;
                        }
                        return lo;
                    };
                    for (int i = t; i < n1; i += WG) {
                        const int32_t v = s1[i];
                        const int p0 = lower_slm(s0, n0, v);
                        sp0[i] = p0;
                        sc1[i] = (p0 < n0 && s0[p0] == v) ? 0 : 1;
                    }
                    sycl::group_barrier(grp);
                    const int per = (n1 + WG - 1) / WG, i0 = sycl::min(t * per, n1), i1 = sycl::min(i0 + per, n1);
                    int sum = 0;
                    for (int i = i0; i < i1; ++i) sum += sc1[i];
                    int run = sycl::exclusive_scan_over_group(grp, sum, sycl::plus<int>());
                    sycl::group_barrier(grp);
                    for (int i = i0; i < i1; ++i) {
                        const int f = sc1[i];
                        sc1[i] = run;
                        run += f;
                    }
                    if (t == WG - 1) sc1[n1] = run;
                    sycl::group_barrier(grp);
                    int32_t* u = uids + gq * ucap;
                    uint8_t* m = umasks + gq * ucap;
                    for (int i = t; i < n0; i += WG) {
                        const int32_t v = s0[i];
                        const int p1 = lower_slm(s1, n1, v);
                        const int at = i + sc1[p1];
                        u[at] = v;
                        m[at] = (uint8_t) (1u | ((p1 < n1 && s1[p1] == v) ? 2u : 0u));
                    }
                    for (int i = t; i < n1; i += WG) {
                        if (sc1[i + 1] == sc1[i]) continue;
                        const int at = sp0[i] + sc1[i];
                        u[at] = s1[i];
                        m[at] = (uint8_t) 2u;
                    }
                    if (t == 0) ucount[gq] = n0 + sc1[n1];
                });
            });
        }
    }
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<int, 1> sc(sycl::range<1>((size_t) (QG * cl)), h);   // own flags, then their scans
        h.parallel_for(sycl::nd_range<1>((size_t) groups * WG, WG), [=](sycl::nd_item<1> it) {
            const auto grp = it.get_group();
            const int64_t gq = (int64_t) it.get_group(0);
            const int t = (int) it.get_local_id(0);
            const int32_t* l[QG];
            int n[QG];
            for (int j = 0; j < QG; ++j) {
                const int64_t qi = gq * QG + j;
                l[j] = ids + qi * cap;
                n[j] = qi < n_q ? steps[qi * kStepCount + kStepWidth] : 0;
            }
            const auto lower = [&](int k, int32_t v) {   // the first place in list k at or above v
                int lo = 0, hi = n[k];
                while (lo < hi) {
                    const int mid = (lo + hi) / 2;
                    if (l[k][mid] < v) lo = mid + 1; else hi = mid;
                }
                return lo;
            };
            for (int j = 0; j < QG; ++j)
                for (int i = t; i < n[j]; i += WG) {
                    const int32_t v = l[j][i];
                    bool own = true;
                    for (int k = 0; k < j; ++k) {
                        const int p = lower(k, v);
                        own = own && !(p < n[k] && l[k][p] == v);
                    }
                    sc[j * cl + i] = own;
                }
            sycl::group_barrier(grp);
            for (int j = 0; j < QG; ++j) {   // exclusive scan of list j's flags into sc [j, 0 .. n[j]]
                const int per = (n[j] + WG - 1) / WG, i0 = sycl::min(t * per, n[j]), i1 = sycl::min(i0 + per, n[j]);
                int sum = 0;
                for (int i = i0; i < i1; ++i) sum += sc[j * cl + i];
                int run = sycl::exclusive_scan_over_group(grp, sum, sycl::plus<int>());
                sycl::group_barrier(grp);
                for (int i = i0; i < i1; ++i) {
                    const int f = sc[j * cl + i];
                    sc[j * cl + i] = run;
                    run += f;
                }
                if (t == WG - 1) sc[j * cl + n[j]] = run;
                sycl::group_barrier(grp);
            }
            int32_t* u = uids + gq * ucap;
            uint8_t* m = umasks + gq * ucap;
            for (int j = 0; j < QG; ++j)
                for (int i = t; i < n[j]; i += WG) {
                    if (sc[j * cl + i + 1] == sc[j * cl + i]) continue;   // not its own: an earlier list's
                    const int32_t v = l[j][i];
                    int at = 0;
                    uint8_t bits = 0;
                    for (int k = 0; k < QG; ++k) {
                        const int p = k == j ? i : lower(k, v);
                        at += sc[k * cl + p];
                        if (p < n[k] && l[k][p] == v) bits |= (uint8_t) (1u << k);
                    }
                    u[at] = v;
                    m[at] = bits;
                }
            if (t == 0) {
                int c = 0;
                for (int k = 0; k < QG; ++k) c += sc[k * cl + n[k]];
                ucount[gq] = c;
            }
        });
    });
}

// NVIDIA from sm_80 on, INT8 K and V: upstream's v2 (src/kernels/cuda/qsa_prompt_attn.cu, prompt_attn_i8_kernel) in
// PTX, as mma_gemm.cpp writes its tiles.  Warp w owns dims [64w, 64w + 64), which is int8 scale group w, for both q.k
// and p.v: it gathers its own 64-byte slice of each K and V row with cp.async into a double-buffered stage while it
// computes the previous chunk, q stays in registers as mma.sync fragments, int8 codes become FP16 fragments in
// registers, and the output stays in FP32 accumulators whose layout mma.sync defines.  Only the q.k partial sums cross
// warps, added in a fixed order.  joint_matrix could not express the fragments or the copies: PromptAttnMma ran a
// chunk of 32K at 14.0 ms, this at 7.4 (qsa_prompt_attn_parity, RTX 4070).  STRATA_PROMPT_ATTN_PTX=0: PromptAttnMma.
#define STRATA_PA_PTX STRATA_NV_MMA
namespace pv2 {
constexpr int CH = 32;
struct Smem {
    int8_t kv[2][4][2][CH][64];   // stage, warp, K/V, cell, 64 dims in 16-byte pieces XOR-swizzled by the cell
    float sc[2][4][2][CH];        // stage, warp, K/V scale of the cell for the warp's group
    float part[4][16][CH + 1];    // q.k per dim group
    float p[16][CH + 1];
    float qmax[4];
    float alpha[16];
    float lsum[16];
    float mrow[16];
};
// [[maybe_unused]]: these serve PromptAttnPtx's body, which only the sm_80+ device compile has
[[maybe_unused]] inline int swz(int cell, int byte) {   // byte offset of (cell, byte) in a stage slice
    return cell * 64 + ((((byte >> 4) ^ (cell >> 1)) & 3) << 4) + (byte & 15);
}
#if STRATA_PA_PTX
namespace nv = xe::nv;   // nv_mma.hpp
using nv::cp_async_cg;
using nv::cp_async_commit;
#endif
// two int8 codes (low byte first) as an exact half2: 1024 + (c + 128) built in the mantissa, minus 1152
[[maybe_unused]] inline uint32_t i8x2_to_h2(uint32_t x) {
    const uint32_t y = ((((x & 0xffu) | ((x & 0xff00u) << 8)) ^ 0x00800080u) | 0x64006400u);
    return sycl::bit_cast<uint32_t>(sycl::bit_cast<sycl::vec<half, 2>>(y) - sycl::vec<half, 2>(half(1152.0f)));
}
[[maybe_unused]] inline uint32_t pack_h2(float lo_k, float hi_k) {   // element k in the low half
    return sycl::bit_cast<uint32_t>(sycl::vec<half, 2>(half(lo_k), half(hi_k)));
}
}  // namespace pv2

struct PromptAttnPtx {
    [[maybe_unused]] static constexpr int CH = pv2::CH, THREADS = pm::WG;
    const float* q;
    QsaAttnPools p;
    const int32_t* ids;
    const int32_t* steps;
    int64_t cap, n_kv, page_size;
    float scale_log2;
    float* attn;
    sycl::local_accessor<uint8_t, 1> smem;   // pv2::Smem

    void operator()(sycl::nd_item<2> it) const {
#if !STRATA_PA_PTX
        (void) it;
#else
        using pv2::swz;
        // through a pointer that keeps the local address space: from a plain one the accesses are generic (LD.E / ST.E,
        // not LDS / STS)
        using LocalSmem = __attribute__((opencl_local)) pv2::Smem;
        LocalSmem& S = *reinterpret_cast<LocalSmem*>(smem.template get_multi_ptr<sycl::access::decorated::yes>().get_decorated());
        const auto grp = it.get_group();
        const auto sg = it.get_sub_group();
        const int kvh = (int) it.get_group(0), qi = (int) it.get_group(1);
        const int n_head = (int) n_kv * G;
        const float* qp = q + (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
        float* out = attn + (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
        const int32_t* sel = ids + (size_t) qi * cap;
        const int n = steps[(size_t) qi * kStepCount + kStepWidth];
        const int t = (int) it.get_local_id(1), lane = t & 31, warp = t >> 5;
        const int gid = lane >> 2, tig = lane & 3;
        const int dim0 = warp * 64;

        // q: the power-of-two prescale over all 12 heads, then this warp's 64 dims as hi/lo A fragments
        float qm = 0.0f;
        for (int i = t; i < G * HD; i += THREADS) qm = sycl::fmax(qm, sycl::fabs(qp[i]));
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) qm = sycl::fmax(qm, strata_shfl_xor(sg, qm, o));
        if (lane == 0) S.qmax[warp] = qm;
        if (t < 16) { S.mrow[t] = NEG_INF; S.lsum[t] = 0.0f; }
        sycl::group_barrier(grp);
        qm = sycl::fmax(sycl::fmax(S.qmax[0], S.qmax[1]), sycl::fmax(S.qmax[2], S.qmax[3]));
        const int qe = qm > 0.0f ? (int) ((sycl::bit_cast<uint32_t>(qm) >> 23) & 0xFF) - 126 : 0;
        const float qup = sycl::ldexp(1.0f, 14 - qe), qdown = sycl::ldexp(scale_log2, qe - 14);
        uint32_t qh[4][4], ql[4][4];
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk)
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int row = gid + (r & 1) * 8, col = dim0 + kk * 16 + 2 * tig + (r >> 1) * 8;
                float x0 = 0.0f, x1 = 0.0f;
                if (row < G) { x0 = qp[(size_t) row * HD + col] * qup; x1 = qp[(size_t) row * HD + col + 1] * qup; }
                const sycl::vec<half, 2> hi{half(x0), half(x1)};
                qh[kk][r] = sycl::bit_cast<uint32_t>(hi);
                ql[kk][r] = pv2::pack_h2(x0 - (float) hi[0], x1 - (float) hi[1]);
            }

        // the chunk pipeline: cells two chunks ahead, their pool rows one chunk ahead, the data (cp.async) one ahead
        const int n_chunks = (n + CH - 1) / CH;
        auto cell_of = [&](int c) -> int { return c < n ? sel[c] : -1; };
        auto row_of = [&](int cell) -> long long {
            if (cell < 0) return -1;
            const long long page = (long long) p.page_table[cell / page_size];
            return (page * n_kv + kvh) * page_size + (cell % page_size);
        };
        auto issue = [&](long long r, int st, float& ksr, float& vsr) {   // cp.async takes generic addresses
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int idx = lane + 32 * j, cell = idx >> 2, pc = idx & 3;
                const long long rr = sycl::select_from_group(sg, r, cell);
                const bool ok = rr >= 0;
                const size_t off = ok ? (size_t) rr * HD + (size_t) dim0 + (size_t) pc * 16 : 0;
                pv2::cp_async_cg((int8_t*) &S.kv[st][warp][0][0][0] + swz(cell, pc * 16), p.k_q + off, ok);
                pv2::cp_async_cg((int8_t*) &S.kv[st][warp][1][0][0] + swz(cell, pc * 16), p.v_q + off, ok);
            }
            ksr = r >= 0 ? f32_from_f16(p.k_scale[r * (HD / KV_Q8_GROUP) + warp]) : 0.0f;
            vsr = r >= 0 ? f32_from_f16(p.v_scale[r * (HD / KV_Q8_GROUP) + warp]) : 0.0f;
        };
        float ksn, vsn;
        issue(row_of(cell_of(lane)), 0, ksn, vsn);
        pv2::cp_async_commit();
        S.sc[0][warp][0][lane] = ksn;
        S.sc[0][warp][1][lane] = vsn;
        long long r_next = row_of(cell_of(CH + lane));
        int cell_next2 = cell_of(2 * CH + lane);

        float acc[8][4];
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;

        for (int ci = 0; ci < n_chunks; ++ci) {
            const int st = ci & 1, c0 = ci * CH;
            const bool more = ci + 1 < n_chunks;
            if (more) issue(r_next, st ^ 1, ksn, vsn);
            pv2::cp_async_commit();
            r_next = row_of(cell_next2);
            cell_next2 = cell_of((ci + 3) * CH + lane);
            pv2::nv::cp_async_wait<1>();
            sycl::group_barrier(sg);
            const __attribute__((opencl_local)) int8_t* K = &S.kv[st][warp][0][0][0];
            const __attribute__((opencl_local)) int8_t* V = &S.kv[st][warp][1][0][0];
            // q.k over this warp's 64 dims, times the cell's K scale for this group
            #pragma unroll
            for (int nt = 0; nt < CH / 8; ++nt) {
                float tg[4] = {0.f, 0.f, 0.f, 0.f};
                const int cell = nt * 8 + gid;
                #pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    uint32_t b[2];
                    b[0] = pv2::i8x2_to_h2(*reinterpret_cast<const uint16_t*>(K + swz(cell, kk * 16 + 2 * tig)));
                    b[1] = pv2::i8x2_to_h2(*reinterpret_cast<const uint16_t*>(K + swz(cell, kk * 16 + 2 * tig + 8)));
                    pv2::nv::mma_f16<false>(tg, qh[kk], b[0], b[1]);
                    pv2::nv::mma_f16<false>(tg, ql[kk], b[0], b[1]);
                }
                const int c = nt * 8 + 2 * tig;
                const float s0 = S.sc[st][warp][0][c], s1 = S.sc[st][warp][0][c + 1];
                S.part[warp][gid][c] = tg[0] * s0;
                S.part[warp][gid][c + 1] = tg[1] * s1;
                S.part[warp][gid + 8][c] = tg[2] * s0;
                S.part[warp][gid + 8][c + 1] = tg[3] * s1;
            }
            sycl::group_barrier(grp);
            // online softmax over the four groups' sum (fixed order): row t / 8, 4 cells per thread
            {
                const int r = t >> 3, sub = t & 7;
                float x[4], mxv = NEG_INF;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int c = sub * 4 + j;
                    x[j] = c0 + c < n ? (((S.part[0][r][c] + S.part[1][r][c]) + S.part[2][r][c]) + S.part[3][r][c]) * qdown
                                      : NEG_INF;
                    mxv = sycl::fmax(mxv, x[j]);
                }
                #pragma unroll
                for (int o = 1; o < 8; o <<= 1) mxv = sycl::fmax(mxv, strata_shfl_xor(sg, mxv, o));
                const float m_old = S.mrow[r];
                const float m_new = sycl::fmax(m_old, mxv);
                float sum = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float e = x[j] == NEG_INF ? 0.0f : sycl::exp2(x[j] - m_new);
                    S.p[r][sub * 4 + j] = e;
                    sum += e;
                }
                #pragma unroll
                for (int o = 1; o < 8; o <<= 1) sum += strata_shfl_xor(sg, sum, o);
                sycl::group_barrier(sg);
                if (sub == 0) {
                    const float a = m_old == NEG_INF ? 0.0f : sycl::exp2(m_old - m_new);
                    S.alpha[r] = a;
                    S.lsum[r] = sycl::fma(S.lsum[r], a, sum);
                    S.mrow[r] = m_new;
                }
            }
            sycl::group_barrier(grp);
            // p.v over this warp's 64 dims
            {
                float vmax = S.sc[st][warp][1][lane];
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) vmax = sycl::fmax(vmax, strata_shfl_xor(sg, vmax, o));
                const float vup = vmax > 0.0f ? 16384.0f / vmax : 0.0f, vdown = vmax * (1.0f / 16384.0f);
                float tmp[8][4];
                #pragma unroll
                for (int j = 0; j < 8; ++j) tmp[j][0] = tmp[j][1] = tmp[j][2] = tmp[j][3] = 0.0f;
                #pragma unroll
                for (int ks = 0; ks < CH / 16; ++ks) {
                    const int cA = ks * 16 + 2 * tig, cB = cA + 8;
                    const float w0 = S.sc[st][warp][1][cA] * vup, w1 = S.sc[st][warp][1][cA + 1] * vup,
                                w2 = S.sc[st][warp][1][cB] * vup, w3 = S.sc[st][warp][1][cB + 1] * vup;
                    const float p00 = S.p[gid][cA] * w0, p01 = S.p[gid][cA + 1] * w1;
                    const float p10 = S.p[gid + 8][cA] * w0, p11 = S.p[gid + 8][cA + 1] * w1;
                    const float p02 = S.p[gid][cB] * w2, p03 = S.p[gid][cB + 1] * w3;
                    const float p12 = S.p[gid + 8][cB] * w2, p13 = S.p[gid + 8][cB + 1] * w3;
                    uint32_t ah[4], al[4];
                    ah[0] = pv2::pack_h2(p00, p01);
                    ah[1] = pv2::pack_h2(p10, p11);
                    ah[2] = pv2::pack_h2(p02, p03);
                    ah[3] = pv2::pack_h2(p12, p13);
                    {
                        const auto f = [](uint32_t h, int k) { return (float) sycl::bit_cast<sycl::vec<half, 2>>(h)[k]; };
                        al[0] = pv2::pack_h2(p00 - f(ah[0], 0), p01 - f(ah[0], 1));
                        al[1] = pv2::pack_h2(p10 - f(ah[1], 0), p11 - f(ah[1], 1));
                        al[2] = pv2::pack_h2(p02 - f(ah[2], 0), p03 - f(ah[2], 1));
                        al[3] = pv2::pack_h2(p12 - f(ah[3], 0), p13 - f(ah[3], 1));
                    }
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int d = j * 8 + gid;
                        const uint32_t x0 = (uint32_t) (uint8_t) V[swz(cA, d)] | ((uint32_t) (uint8_t) V[swz(cA + 1, d)] << 8);
                        const uint32_t x1 = (uint32_t) (uint8_t) V[swz(cB, d)] | ((uint32_t) (uint8_t) V[swz(cB + 1, d)] << 8);
                        uint32_t b[2];
                        b[0] = pv2::i8x2_to_h2(x0);
                        b[1] = pv2::i8x2_to_h2(x1);
                        pv2::nv::mma_f16<false>(tmp[j], ah, b[0], b[1]);
                        pv2::nv::mma_f16<false>(tmp[j], al, b[0], b[1]);
                    }
                }
                const float a0 = S.alpha[gid], a1 = S.alpha[gid + 8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc[j][0] = sycl::fma(acc[j][0], a0, tmp[j][0] * vdown);
                    acc[j][1] = sycl::fma(acc[j][1], a0, tmp[j][1] * vdown);
                    acc[j][2] = sycl::fma(acc[j][2], a1, tmp[j][2] * vdown);
                    acc[j][3] = sycl::fma(acc[j][3], a1, tmp[j][3] * vdown);
                }
            }
            if (more) {
                S.sc[st ^ 1][warp][0][lane] = ksn;
                S.sc[st ^ 1][warp][1][lane] = vsn;
            }
            sycl::group_barrier(sg);
        }
        sycl::group_barrier(grp);
        const float l0 = S.lsum[gid], l1 = S.lsum[gid + 8];
        const float i0 = l0 > 0.0f ? 1.0f / l0 : 0.0f, i1 = l1 > 0.0f ? 1.0f / l1 : 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int d = dim0 + j * 8 + 2 * tig;
            out[(size_t) gid * HD + d] = acc[j][0] * i0;
            out[(size_t) gid * HD + d + 1] = acc[j][1] * i0;
            if (gid + 8 < G) {
                out[(size_t) (gid + 8) * HD + d] = acc[j][2] * i1;
                out[(size_t) (gid + 8) * HD + d + 1] = acc[j][3] * i1;
            }
        }
#endif
    }
    auto get(syclex::properties_tag) const { return syclex::properties{syclex::sub_group_size<STRATA_SUB_GROUP(pm::SG)>}; }
};

// NVIDIA from sm_80 on, INT8 K and V, both products on the INT8 tensor cores: upstream's v3 (qsa_prompt_attn.cu,
// prompt_attn_i8v3_kernel, its default there since 0.2.7) on PromptAttnPtx's parts.  K and V enter the mma.sync
// m16n8k32 s8 as the int8 codes they are; q (per row and 64-dim group) and p * v_scale (per row and chunk) are scaled
// to 127 and taken as X = rint(x * 65536), split exactly into a signed h, a signed l and an unsigned m byte: three
// INT8 products a step whose int32 sums are exact, joined in FP32 as h + (l * 256 + m) / 65536 (24 bits, against the
// FP16 hi + lo pair's 22).  One stage of K and one of V a warp: K(c + 1) is gathered while the block runs softmax(c)
// and p.v(c), V(c + 1) during q.k(c + 1); only the 12 real rows of the partial sums and p.  25.5 KB a work-group.
// STRATA_PROMPT_ATTN_IMMA=0: PromptAttnPtx.
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)   // as flash_attn_i8.cpp's (the other compiles warn)
#define STRATA_PA_MINWG(n) [[intel::min_work_groups_per_cu(n)]]
#else
#define STRATA_PA_MINWG(n)
#endif
namespace pv3 {
constexpr int CH = 32;
struct Smem {
    alignas(16) int8_t kv[4][2][CH][64];  // warp, K/V, cell, 64 dims in 16-byte pieces XOR-swizzled by the cell (pv2::swz)
    float sc[4][2][CH];        // warp, K/V scale of the cell for the warp's group
    float part[4][G][CH + 1];  // q.k per dim group, the 12 head rows
    float p[G][CH + 1];
    float alpha[16];
    float lsum[16];
    float mrow[16];
};
struct SmemU {
    alignas(16) int8_t kv[4][2][CH][64];  // 16 KiB: also stages up to 16 gated output heads in EPI != 0
    float sc[4][2][CH];
    float part[4][16][CH + 1];
    float p[16][CH + 1];
    uint8_t mask[CH];
    float alpha[16];
    float lsum[16];
    float mrow[16];
};
struct PtxEpiArgs {
    const void* q_gate = nullptr;
    uint16_t* out_f16 = nullptr;
    int8_t* out_xq = nullptr;
    float* out_xs = nullptr;
    const float* xform_smooth_inv = nullptr;
    const uint8_t* xform_sign = nullptr;
    float act_scale = 1.0f;
    int flags = 0;  // bit 0: gate_bf16, bit 1: rotated (FWHT128), bit 3: rot256, bit 4: zero_empty_scale
};
[[maybe_unused]] inline void split2(float x, int& h, int& l) {
    const int X = (int) sycl::rint(x * 256.0f);
    h = (X + 128) >> 8;
    l = X - (h << 8);
}
// x (|x| <= 127) as X = rint(x * 65536) = h * 65536 + l * 256 + m exactly: h and l signed bytes, m an unsigned one
[[maybe_unused]] inline void split3(float x, int& h, int& l, int& m) {
    const int X = (int) sycl::rint(x * 65536.0f);
    h = (X + 32768) >> 16;
    const int r = X - (h << 16);
    l = r >> 8;
    m = r & 255;
}
[[maybe_unused]] inline uint32_t pack4(int a, int b, int c, int d) {
    return (uint32_t) (a & 0xff) | ((uint32_t) (b & 0xff) << 8) | ((uint32_t) (c & 0xff) << 16) |
           ((uint32_t) (d & 0xff) << 24);
}
[[maybe_unused]] inline float join2(int h, int l) {
    return (float) h + (float) l * (1.0f / 256.0f);
}
[[maybe_unused]] inline float join3(int h, int l, int m) {   // the parts' exact sums: h + (l * 256 + m) / 65536
    return (float) h + (float) ((l << 8) + m) * (1.0f / 65536.0f);
}
// four words of four bytes (word i a cell) to four words of one byte position across the cells
[[maybe_unused]] inline void tr4x4(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint32_t* o) {
    for (int k = 0; k < 4; ++k)
        o[k] = ((w0 >> (8 * k)) & 0xffu) | (((w1 >> (8 * k)) & 0xffu) << 8) | (((w2 >> (8 * k)) & 0xffu) << 16) |
               (((w3 >> (8 * k)) & 0xffu) << 24);
}
}  // namespace pv3

template<int I4R_BITS = 0, int GH = G, int EPI = 0>
struct PromptAttnPtx3 {
    [[maybe_unused]] static constexpr int CH = pv3::CH, THREADS = pm::WG;
    static_assert(GH <= G && GH <= 16, "PromptAttnPtx3 supports up to 12 query heads per KV head");
    const float* q;
    QsaAttnPools p;
    const int32_t* ids;
    const int32_t* steps;
    int64_t cap, n_kv, page_size;
    float scale_log2;
    float* attn;
    pv3::PtxEpiArgs epi;
    sycl::local_accessor<uint8_t, 1> smem;   // pv3::Smem

    // three work-groups an SM, as upstream's __launch_bounds__(128, 3): registers to 168 (one work-group an SM ran
    // upstream's 1.54x as long as two: the kernel waits on latency, not on its products)
    [[sycl::reqd_work_group_size(1, pm::WG), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(pm::SG))]]
    STRATA_PA_MINWG(3)
    void operator()(sycl::nd_item<2> it) const {
#if !STRATA_PA_PTX
        (void) it;
#else
        using pv2::swz;
        using pv3::join3;
        using pv3::pack4;
        using pv3::split3;
        using LocalSmem = __attribute__((opencl_local)) pv3::Smem;
        LocalSmem& S = *reinterpret_cast<LocalSmem*>(smem.template get_multi_ptr<sycl::access::decorated::yes>().get_decorated());
        const auto grp = it.get_group();
        const auto sg = it.get_sub_group();
        const int kvh = (int) it.get_group(0), qi = (int) it.get_group(1);
        const int n_head = (int) n_kv * GH;
        const float* qp = q + (size_t) qi * n_head * HD + (size_t) kvh * GH * HD;
        float* out = attn ? (attn + (size_t) qi * n_head * HD + (size_t) kvh * GH * HD) : nullptr;
        const int32_t* sel = ids + (size_t) qi * cap;
        const int n = steps[(size_t) qi * kStepCount + kStepWidth];
        const int t = (int) it.get_local_id(1), lane = t & 31, warp = t >> 5;
        const int gid = lane >> 2, tig = lane & 3;
        const int dim0 = warp * 64;
        if (t < 16) { S.mrow[t] = NEG_INF; S.lsum[t] = 0.0f; S.alpha[t] = 0.0f; }

        // q: rows gid and gid + 8 (heads; 12-15 padding), this warp's 64 dims as the A fragments of two k-steps of
        // 32, three byte parts with a scale a (row, 64-dim group)
        uint32_t qa[3][2][4];
        float qinv[2];
        {
            float x[2][2][2][4];   // [row half][k-step][k half][4 dims]
            float mx[2] = {0.0f, 0.0f};
            #pragma unroll
            for (int rh = 0; rh < 2; ++rh) {
                const int row = gid + rh * 8;
                #pragma unroll
                for (int ks = 0; ks < 2; ++ks)
                    #pragma unroll
                    for (int kh = 0; kh < 2; ++kh) {
                        sycl::float4 v(0.0f);
                        if (row < GH) v = *reinterpret_cast<const sycl::float4*>(qp + (size_t) row * HD + dim0 + (size_t) ks * 32 + (size_t) kh * 16 + (size_t) tig * 4);
                        #pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            x[rh][ks][kh][e] = v[e];
                            mx[rh] = sycl::fmax(mx[rh], sycl::fabs(v[e]));
                        }
                    }
                #pragma unroll
                for (int o = 1; o < 4; o <<= 1) mx[rh] = sycl::fmax(mx[rh], strata_shfl_xor(sg, mx[rh], o));
            }
            float up[2];
            #pragma unroll
            for (int rh = 0; rh < 2; ++rh) {
                up[rh] = mx[rh] > 0.0f ? 127.0f / mx[rh] : 0.0f;
                qinv[rh] = mx[rh] * (1.0f / 127.0f);
            }
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks)
                #pragma unroll
                for (int r = 0; r < 4; ++r) {   // a0: row gid, k 0-15's quarter; a1: row gid + 8; a2, a3: k 16-31's
                    const int rh = r & 1, kh = r >> 1;
                    int hh[4], ll[4], mm[4];
                    #pragma unroll
                    for (int e = 0; e < 4; ++e) split3(x[rh][ks][kh][e] * up[rh], hh[e], ll[e], mm[e]);
                    qa[0][ks][r] = pack4(hh[0], hh[1], hh[2], hh[3]);
                    qa[1][ks][r] = pack4(ll[0], ll[1], ll[2], ll[3]);
                    qa[2][ks][r] = pack4(mm[0], mm[1], mm[2], mm[3]);
                }
        }

        const int n_chunks = (n + CH - 1) / CH;
        auto cell_of = [&](int c) -> int { return c < n ? sel[c] : -1; };
        auto row_of = [&](int cell) -> long long {   // as PromptAttnPtx
            if (cell < 0) return -1;
            const long long page = (long long) p.page_table[cell / page_size];
            return (page * n_kv + kvh) * page_size + (cell % page_size);
        };
        // this warp's 64-dim slice of K (kv 0) or V (1) of the chunk whose rows the lanes hold, and its scales
        auto issue = [&](long long r, int kv) {
            if constexpr (I4R_BITS > 0) {
                constexpr int RB = HD * I4R_BITS / 8 + 4;
                const uint8_t* pool = kv == 0 ? p.k_i4r : p.v_i4r;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int idx = lane + 32 * j, cell = idx >> 2, pc = idx & 3;
                    const long long rr = sycl::select_from_group(sg, r, cell);
                    uint32_t w0 = 0, w1 = 0, w2 = 0, w3 = 0;
                    if (rr >= 0) {
                        const uint8_t* rp = pool + (size_t) rr * (size_t) RB;
                        const int dd = dim0 + pc * 16;
                        i4r::unpack_s8_8<HD, I4R_BITS>(rp, dd, w0, w1);
                        i4r::unpack_s8_8<HD, I4R_BITS>(rp, dd + 8, w2, w3);
                    }
                    const u32x4 packed = {w0, w1, w2, w3};
                    *reinterpret_cast<__attribute__((opencl_local)) u32x4*>(
                        &S.kv[warp][kv][0][0] + swz(cell, pc * 16)) = packed;
                }
                S.sc[warp][kv][lane] = r >= 0 ? i4r::row_half_scale<HD, I4R_BITS>(pool + (size_t) r * (size_t) RB)
                                              : 0.0f;
            } else {
                const int8_t* pool = kv == 0 ? p.k_q : p.v_q;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int idx = lane + 32 * j, cell = idx >> 2, pc = idx & 3;
                    const long long rr = sycl::select_from_group(sg, r, cell);
                    const bool ok = rr >= 0;
                    const size_t off = ok ? (size_t) rr * HD + (size_t) dim0 + (size_t) pc * 16 : 0;
                    pv2::cp_async_cg((int8_t*) &S.kv[warp][kv][0][0] + swz(cell, pc * 16), pool + off, ok);
                }
                const uint16_t* sc = kv == 0 ? p.k_scale : p.v_scale;
                S.sc[warp][kv][lane] = r >= 0 ? f32_from_f16(sc[r * (HD / KV_Q8_GROUP) + warp]) : 0.0f;
            }
        };
        long long r_nxt = row_of(cell_of(lane));   // chunk 0
        issue(r_nxt, 0);
        if constexpr (I4R_BITS == 0) pv2::cp_async_commit();
        issue(r_nxt, 1);
        if constexpr (I4R_BITS == 0) pv2::cp_async_commit();
        r_nxt = row_of(cell_of(CH + lane));        // chunk 1
        int cell_nn = cell_of(2 * CH + lane);      // chunk 2
        sycl::group_barrier(grp);

        float acc[8][4];
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
        const __attribute__((opencl_local)) int8_t* K = &S.kv[warp][0][0][0];
        const __attribute__((opencl_local)) int8_t* V = &S.kv[warp][1][0][0];

        for (int ci = 0; ci < n_chunks; ++ci) {
            const int c0 = ci * CH;
            const bool more = ci + 1 < n_chunks;
            if constexpr (I4R_BITS == 0) pv2::nv::cp_async_wait<1>();   // K(ci) is in (pending: V(ci))
            sycl::group_barrier(sg);
            // q.k over this warp's 64 dims: n-tile nt holds cells nt * 8 to nt * 8 + 7
            #pragma unroll
            for (int nt = 0; nt < CH / 8; ++nt) {
                int ch[4] = {0, 0, 0, 0}, cl[4] = {0, 0, 0, 0}, cm[4] = {0, 0, 0, 0};
                const int cell = nt * 8 + gid;
                #pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const uint32_t b0 = *reinterpret_cast<const __attribute__((opencl_local)) uint32_t*>(K + swz(cell, ks * 32 + tig * 4));
                    const uint32_t b1 = *reinterpret_cast<const __attribute__((opencl_local)) uint32_t*>(K + swz(cell, ks * 32 + 16 + tig * 4));
                    pv2::nv::mma_s8(ch, qa[0][ks], b0, b1);
                    pv2::nv::mma_s8(cl, qa[1][ks], b0, b1);
                    pv2::nv::mma_u8s8(cm, qa[2][ks], b0, b1);
                }
                const int c = nt * 8 + 2 * tig;
                const float s0 = S.sc[warp][0][c], s1 = S.sc[warp][0][c + 1];
                S.part[warp][gid][c] = join3(ch[0], cl[0], cm[0]) * qinv[0] * s0;
                S.part[warp][gid][c + 1] = join3(ch[1], cl[1], cm[1]) * qinv[0] * s1;
                if (gid + 8 < GH) {
                    S.part[warp][gid + 8][c] = join3(ch[2], cl[2], cm[2]) * qinv[1] * s0;
                    S.part[warp][gid + 8][c + 1] = join3(ch[3], cl[3], cm[3]) * qinv[1] * s1;
                }
            }
            sycl::group_barrier(sg);   // every lane has read K(ci) and its scales
            if (more) issue(r_nxt, 0);
            if constexpr (I4R_BITS == 0) pv2::cp_async_commit();
            sycl::group_barrier(grp);
            // online softmax over the four groups' sum (fixed order): rows 0..(GH-1), 8 work-items a row
            if (t < GH * 8) {
                const int r = t >> 3, sub = t & 7;
                float x[4], mxv = NEG_INF;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int c = sub * 4 + j;
                    x[j] = c0 + c < n ? (((S.part[0][r][c] + S.part[1][r][c]) + S.part[2][r][c]) + S.part[3][r][c]) * scale_log2
                                      : NEG_INF;
                    mxv = sycl::fmax(mxv, x[j]);
                }
                #pragma unroll
                for (int o = 1; o < 8; o <<= 1) mxv = sycl::fmax(mxv, strata_shfl_xor(sg, mxv, o));
                const float m_old = S.mrow[r];
                const float m_new = sycl::fmax(m_old, mxv);
                float sum = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float e = x[j] == NEG_INF ? 0.0f : sycl::exp2(x[j] - m_new);
                    S.p[r][sub * 4 + j] = e;
                    sum += e;
                }
                #pragma unroll
                for (int o = 1; o < 8; o <<= 1) sum += strata_shfl_xor(sg, sum, o);
                if (sub == 0) {
                    const float a = m_old == NEG_INF ? 0.0f : sycl::exp2(m_old - m_new);
                    S.alpha[r] = a;
                    S.lsum[r] = sycl::fma(S.lsum[r], a, sum);
                    S.mrow[r] = m_new;
                }
            }
            sycl::group_barrier(grp);
            if constexpr (I4R_BITS == 0) pv2::nv::cp_async_wait<1>();   // V(ci) is in (pending: K(ci + 1))
            sycl::group_barrier(sg);
            // p.v over this warp's 64 dims: A = p * v_scale (rows gid and gid + 8, k the chunk's 32 cells) in three
            // parts scaled a row; B = V (k cells, n-tile j's column n dim n * 8 + j)
            {
                uint32_t pa[3][4];
                float pinv[2];
                {
                    float a[4][4], mx[2] = {0.0f, 0.0f};
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const int row = gid + (r & 1) * 8, cb = (r >> 1) * 16 + tig * 4;
                        #pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            a[r][e] = row < GH ? S.p[row][cb + e] * S.sc[warp][1][cb + e] : 0.0f;
                            mx[r & 1] = sycl::fmax(mx[r & 1], a[r][e]);
                        }
                    }
                    float up[2];
                    #pragma unroll
                    for (int rh = 0; rh < 2; ++rh) {
                        #pragma unroll
                        for (int o = 1; o < 4; o <<= 1) mx[rh] = sycl::fmax(mx[rh], strata_shfl_xor(sg, mx[rh], o));
                        up[rh] = mx[rh] > 0.0f ? 127.0f / mx[rh] : 0.0f;
                        pinv[rh] = mx[rh] * (1.0f / 127.0f);
                    }
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        int hh[4], ll[4], mm[4];
                        #pragma unroll
                        for (int e = 0; e < 4; ++e) split3(a[r][e] * up[r & 1], hh[e], ll[e], mm[e]);
                        pa[0][r] = pack4(hh[0], hh[1], hh[2], hh[3]);
                        pa[1][r] = pack4(ll[0], ll[1], ll[2], ll[3]);
                        pa[2][r] = pack4(mm[0], mm[1], mm[2], mm[3]);
                    }
                }
                // B: this work-item's 8 dims (gid * 8 on) of cells tig * 4 on (b0) and 16 + tig * 4 on (b1)
                uint32_t bv[2][8];   // [k half][dim j]
                #pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    uint32_t lo[4], hi[4];
                    #pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const u32x2 w = *reinterpret_cast<const __attribute__((opencl_local)) u32x2*>(V + swz(kh * 16 + tig * 4 + e, gid * 8));
                        lo[e] = w[0];
                        hi[e] = w[1];
                    }
                    pv3::tr4x4(lo[0], lo[1], lo[2], lo[3], &bv[kh][0]);
                    pv3::tr4x4(hi[0], hi[1], hi[2], hi[3], &bv[kh][4]);
                }
                sycl::group_barrier(sg);   // every lane has read V(ci) and its scales
                if (more) issue(r_nxt, 1);
                if constexpr (I4R_BITS == 0) pv2::cp_async_commit();
                const float a0 = S.alpha[gid], a1 = S.alpha[gid + 8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int ch[4] = {0, 0, 0, 0}, cl[4] = {0, 0, 0, 0}, cm[4] = {0, 0, 0, 0};
                    pv2::nv::mma_s8(ch, pa[0], bv[0][j], bv[1][j]);
                    pv2::nv::mma_s8(cl, pa[1], bv[0][j], bv[1][j]);
                    pv2::nv::mma_u8s8(cm, pa[2], bv[0][j], bv[1][j]);
                    acc[j][0] = sycl::fma(acc[j][0], a0, join3(ch[0], cl[0], cm[0]) * pinv[0]);
                    acc[j][1] = sycl::fma(acc[j][1], a0, join3(ch[1], cl[1], cm[1]) * pinv[0]);
                    acc[j][2] = sycl::fma(acc[j][2], a1, join3(ch[2], cl[2], cm[2]) * pinv[1]);
                    acc[j][3] = sycl::fma(acc[j][3], a1, join3(ch[3], cl[3], cm[3]) * pinv[1]);
                }
            }
            r_nxt = row_of(cell_nn);
            cell_nn = cell_of((ci + 3) * CH + lane);
        }
        if constexpr (EPI == 0) {
            sycl::group_barrier(grp);
            const float l0 = S.lsum[gid], l1 = gid + 8 < GH ? S.lsum[gid + 8] : 0.0f;
            const float i0 = l0 > 0.0f ? 1.0f / l0 : 0.0f, i1 = l1 > 0.0f ? 1.0f / l1 : 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {   // column 2 tig is dim 16 tig + j, column 2 tig + 1 dim 16 tig + 8 + j
                const int d0 = dim0 + 16 * tig + j, d1 = d0 + 8;
                out[(size_t) gid * HD + d0] = acc[j][0] * i0;
                out[(size_t) gid * HD + d1] = acc[j][1] * i0;
                if (gid + 8 < GH) {
                    out[(size_t) (gid + 8) * HD + d0] = acc[j][2] * i1;
                    out[(size_t) (gid + 8) * HD + d1] = acc[j][3] * i1;
                }
            }
        } else {
            if constexpr (I4R_BITS == 0) pv2::nv::cp_async_wait<0>();
            sycl::group_barrier(grp);
            const float l0 = S.lsum[gid], l1 = gid + 8 < GH ? S.lsum[gid + 8] : 0.0f;
            const float i0 = l0 > 0.0f ? 1.0f / l0 : 0.0f, i1 = l1 > 0.0f ? 1.0f / l1 : 0.0f;
            auto* stage = reinterpret_cast<__attribute__((opencl_local)) float*>(&S.kv[0][0][0][0]);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int d0 = dim0 + 16 * tig + j, d1 = d0 + 8;
                if (gid < GH) {
                    stage[(size_t) gid * HD + d0] = acc[j][0] * i0;
                    stage[(size_t) gid * HD + d1] = acc[j][1] * i0;
                }
                if (gid + 8 < GH) {
                    stage[(size_t) (gid + 8) * HD + d0] = acc[j][2] * i1;
                    stage[(size_t) (gid + 8) * HD + d1] = acc[j][3] * i1;
                }
            }
            sycl::group_barrier(grp);
            const bool gate_bf16 = (epi.flags & 1) != 0;
            const bool rot128 = (epi.flags & 2) != 0;
            const bool rot256 = (epi.flags & 8) != 0;
            const bool zero_empty = (epi.flags & 16) != 0;
            if constexpr (EPI == 1) {
                for (int b = warp; b < GH * 2; b += 4) {
                    const int row = b >> 1;
                    const int blk = b & 1;
                    const size_t head_idx = (size_t) qi * (size_t) n_head + (size_t) kvh * GH + (size_t) row;
                    const int d_base = blk * 128 + lane * 4;
                    const sycl::float4 av = *reinterpret_cast<const __attribute__((opencl_local)) sycl::float4*>(
                        stage + (size_t) row * HD + d_base);
                    float gv[4];
                    const size_t g_off = head_idx * 512u + 256u + (size_t) d_base;
                    if (gate_bf16) {
                        const sycl::vec<uint16_t, 4> raw16 = *reinterpret_cast<const sycl::vec<uint16_t, 4>*>(
                            static_cast<const uint16_t*>(epi.q_gate) + g_off);
                        #pragma unroll
                        for (int c = 0; c < 4; ++c)
                            gv[c] = sycl::bit_cast<float>(static_cast<uint32_t>(raw16[c]) << 16u);
                    } else {
                        const sycl::float4 raw32 =
                            *reinterpret_cast<const sycl::float4*>(static_cast<const float*>(epi.q_gate) + g_off);
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) gv[c] = raw32[c];
                    }
                    sycl::vec<uint16_t, 4> h4;
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const float sig = 1.0f / (1.0f + sycl::exp(-gv[c]));
                        h4[c] = f16_gpu::f16_from_f32(av[c] * sig);
                    }
                    *reinterpret_cast<sycl::vec<uint16_t, 4>*>(epi.out_f16 + head_idx * HD + d_base) = h4;
                }
            } else {
                for (int row = warp; row < GH; row += 4) {
                    const size_t head_idx = (size_t) qi * (size_t) n_head + (size_t) kvh * GH + (size_t) row;
                    float v0[4], v1[4];
                    #pragma unroll
                    for (int blk = 0; blk < 2; ++blk) {
                        const int d_base = blk * 128 + lane * 4;
                        const sycl::float4 av = *reinterpret_cast<const __attribute__((opencl_local)) sycl::float4*>(
                            stage + (size_t) row * HD + d_base);
                        float gv[4];
                        const size_t g_off = head_idx * 512u + 256u + (size_t) d_base;
                        if (gate_bf16) {
                            const sycl::vec<uint16_t, 4> raw16 = *reinterpret_cast<const sycl::vec<uint16_t, 4>*>(
                                static_cast<const uint16_t*>(epi.q_gate) + g_off);
                            #pragma unroll
                            for (int c = 0; c < 4; ++c)
                                gv[c] = sycl::bit_cast<float>(static_cast<uint32_t>(raw16[c]) << 16u);
                        } else {
                            const sycl::float4 raw32 =
                                *reinterpret_cast<const sycl::float4*>(static_cast<const float*>(epi.q_gate) + g_off);
                            #pragma unroll
                            for (int c = 0; c < 4; ++c) gv[c] = raw32[c];
                        }
                        float (&vh)[4] = (blk == 0) ? v0 : v1;
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            const float sig = 1.0f / (1.0f + sycl::exp(-gv[c]));
                            vh[c] = f32_from_f16(f16_gpu::f16_from_f32(av[c] * sig));
                        }
                    }
                    if (rot128 || rot256) {
                        const size_t col0 = (size_t) (kvh * GH + row) * 256u + (size_t) lane * 4u;
                        const size_t col1 = col0 + 128u;
                        if (epi.xform_smooth_inv != nullptr) {
                            const sycl::float4 sm0 = *reinterpret_cast<const sycl::float4*>(epi.xform_smooth_inv + col0);
                            const sycl::float4 sm1 = *reinterpret_cast<const sycl::float4*>(epi.xform_smooth_inv + col1);
                            v0[0] *= sm0.x(); v0[1] *= sm0.y(); v0[2] *= sm0.z(); v0[3] *= sm0.w();
                            v1[0] *= sm1.x(); v1[1] *= sm1.y(); v1[2] *= sm1.z(); v1[3] *= sm1.w();
                        }
                        if (epi.xform_sign != nullptr) {
                            const uint32_t sb0 = epi.xform_sign[col0 >> 3];
                            const uint32_t sb1 = epi.xform_sign[col1 >> 3];
                            const int bshift = (lane & 1) * 4;
                            #pragma unroll
                            for (int c = 0; c < 4; ++c) {
                                const uint32_t m0 = ((sb0 >> (bshift + c)) & 1u) << 31u;
                                const uint32_t m1 = ((sb1 >> (bshift + c)) & 1u) << 31u;
                                v0[c] = sycl::bit_cast<float>(sycl::bit_cast<uint32_t>(v0[c]) ^ m0);
                                v1[c] = sycl::bit_cast<float>(sycl::bit_cast<uint32_t>(v1[c]) ^ m1);
                            }
                        }
                        xe::hadamard_sub_group_block_vec4<128, 32>(sg, lane, v0);
                        xe::hadamard_sub_group_block_vec4<128, 32>(sg, lane, v1);
                        if (rot256) {
                            #pragma unroll
                            for (int c = 0; c < 4; ++c) {
                                const float a0 = v0[c], a1 = v1[c];
                                v0[c] = a0 + a1;
                                v1[c] = a0 - a1;
                            }
                        }
                        if (epi.act_scale != 1.0f) {
                            #pragma unroll
                            for (int c = 0; c < 4; ++c) {
                                v0[c] *= epi.act_scale;
                                v1[c] *= epi.act_scale;
                            }
                        }
                    }
                    auto quant_store_half = [&](const float (&vh)[4], size_t blk) {
                        float amax = sycl::fmax(sycl::fmax(sycl::fabs(vh[0]), sycl::fabs(vh[1])),
                                                sycl::fmax(sycl::fabs(vh[2]), sycl::fabs(vh[3])));
                        #pragma unroll
                        for (int o = 1; o < 32; o <<= 1)
                            amax = sycl::fmax(amax, strata_shfl_xor(sg, amax, (size_t) o));
                        const float sc = amax > 0.0f ? amax * (1.0f / 127.0f) : (zero_empty ? 0.0f : 1.0f);
                        const float inv = amax > 0.0f ? 1.0f / sc : 0.0f;
                        int q4[4];
                        #pragma unroll
                        for (int c = 0; c < 4; ++c)
                            q4[c] = static_cast<int>(sycl::fmin(sycl::fmax(sycl::rint(vh[c] * inv), -127.0f), 127.0f));
                        reinterpret_cast<uint32_t*>(epi.out_xq + head_idx * HD + blk * 128u)[lane] =
                            pack4(q4[0], q4[1], q4[2], q4[3]);
                        if (lane == 0) epi.out_xs[head_idx * 2u + blk] = sc;
                    };
                    quant_store_half(v0, 0u);
                    quant_store_half(v1, 1u);
                }
            }
        }
#endif
    }
};

// Multi-query union form of PromptAttnPtx3: packs QG adjacent queries of GH query heads into one 16-row m16n8k32
// tile (ROWS = GH * QG <= 16), sharing K/V cp.async loads and tr4x4 transposes across the union of their selected
// cells (e.g. GH=8, QG=2 fills all 16 rows and cuts K/V + MMA work by ~44% at ~88% adjacent-query overlap).
template<int I4R_BITS, int GH, int QG, int EPI = 0, int PLANES = 3>
struct PromptAttnPtx3Union {
    [[maybe_unused]] static constexpr int CH = pv3::CH, THREADS = pm::WG, ROWS = GH * QG;
    static_assert(ROWS <= 16 && QG >= 2 && QG <= 4, "PromptAttnPtx3Union requires 2 <= QG <= 4 and GH * QG <= 16");
    static_assert(PLANES >= 1 && PLANES <= 3, "PromptAttnPtx3Union supports 1, 2, or 3 INT8 planes");
    const float* q;
    QsaAttnPools p;
    const int32_t* uids;
    const uint8_t* umasks;
    const int32_t* ucount;
    int64_t ucap, n_kv, page_size, n_q;
    float scale_log2;
    float* attn;
    pv3::PtxEpiArgs epi;
    sycl::local_accessor<uint8_t, 1> smem;   // pv3::SmemU

    [[sycl::reqd_work_group_size(1, pm::WG), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(pm::SG))]]
    STRATA_PA_MINWG(3)
    void operator()(sycl::nd_item<2> it) const {
#if !STRATA_PA_PTX
        (void) it;
#else
        using pv2::swz;
        using pv3::join2;
        using pv3::join3;
        using pv3::pack4;
        using pv3::split2;
        using pv3::split3;
        using LocalSmem = __attribute__((opencl_local)) pv3::SmemU;
        LocalSmem& S = *reinterpret_cast<LocalSmem*>(
            smem.template get_multi_ptr<sycl::access::decorated::yes>().get_decorated());
        const auto grp = it.get_group();
        const auto sg = it.get_sub_group();
        const int kvh = (int) it.get_group(0), gq = (int) it.get_group(1);
        const int n_head = (int) n_kv * GH;
        const int32_t* sel = uids + (size_t) gq * (size_t) ucap;
        const uint8_t* um = umasks + (size_t) gq * (size_t) ucap;
        const int n = ucount[gq];
        const int t = (int) it.get_local_id(1), lane = t & 31, warp = t >> 5;
        const int gid = lane >> 2, tig = lane & 3;
        const int dim0 = warp * 64;
        if (t < 16) { S.mrow[t] = NEG_INF; S.lsum[t] = 0.0f; S.alpha[t] = 0.0f; }

        uint32_t qa[3][2][4];
        float qinv[2];
        {
            float x[2][2][2][4];
            float mx[2] = {0.0f, 0.0f};
            #pragma unroll
            for (int rh = 0; rh < 2; ++rh) {
                const int row = gid + rh * 8;
                const int q_off = row / GH;
                const int h_off = row - q_off * GH;
                const int qi = gq * QG + q_off;
                const bool valid = (row < ROWS) && (qi < n_q);
                const float* qrow =
                    valid ? (q + ((size_t) qi * (size_t) n_head + (size_t) kvh * GH + (size_t) h_off) * HD) : nullptr;
                #pragma unroll
                for (int ks = 0; ks < 2; ++ks)
                    #pragma unroll
                    for (int kh = 0; kh < 2; ++kh) {
                        sycl::float4 v(0.0f);
                        if (valid)
                            v = *reinterpret_cast<const sycl::float4*>(qrow + dim0 + (size_t) ks * 32 +
                                                                       (size_t) kh * 16 + (size_t) tig * 4);
                        #pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            x[rh][ks][kh][e] = v[e];
                            mx[rh] = sycl::fmax(mx[rh], sycl::fabs(v[e]));
                        }
                    }
                #pragma unroll
                for (int o = 1; o < 4; o <<= 1) mx[rh] = sycl::fmax(mx[rh], strata_shfl_xor(sg, mx[rh], o));
            }
            float up[2];
            #pragma unroll
            for (int rh = 0; rh < 2; ++rh) {
                up[rh] = mx[rh] > 0.0f ? 127.0f / mx[rh] : 0.0f;
                qinv[rh] = mx[rh] * (1.0f / 127.0f);
            }
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks)
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int rh = r & 1, kh = r >> 1;
                    int hh[4], ll[4], mm[4];
                    if constexpr (PLANES == 1) {
                        #pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            hh[e] = (int) sycl::fmin(sycl::fmax(sycl::rint(x[rh][ks][kh][e] * up[rh]), -127.0f), 127.0f);
                        }
                        qa[0][ks][r] = pack4(hh[0], hh[1], hh[2], hh[3]);
                    } else if constexpr (PLANES == 2) {
                        #pragma unroll
                        for (int e = 0; e < 4; ++e) split2(x[rh][ks][kh][e] * up[rh], hh[e], ll[e]);
                        qa[0][ks][r] = pack4(hh[0], hh[1], hh[2], hh[3]);
                        qa[1][ks][r] = pack4(ll[0], ll[1], ll[2], ll[3]);
                    } else {
                        #pragma unroll
                        for (int e = 0; e < 4; ++e) split3(x[rh][ks][kh][e] * up[rh], hh[e], ll[e], mm[e]);
                        qa[0][ks][r] = pack4(hh[0], hh[1], hh[2], hh[3]);
                        qa[1][ks][r] = pack4(ll[0], ll[1], ll[2], ll[3]);
                        qa[2][ks][r] = pack4(mm[0], mm[1], mm[2], mm[3]);
                    }
                }
        }

        const int n_chunks = (n + CH - 1) / CH;
        auto cell_of = [&](int c) -> int { return c < n ? sel[c] : -1; };
        auto row_of = [&](int cell) -> long long {
            if (cell < 0) return -1;
            const long long page = (long long) p.page_table[cell / page_size];
            return (page * n_kv + kvh) * page_size + (cell % page_size);
        };
        auto issue = [&](long long r, int kv) {
            if constexpr (I4R_BITS > 0) {
                constexpr int RB = HD * I4R_BITS / 8 + 4;
                const uint8_t* pool = kv == 0 ? p.k_i4r : p.v_i4r;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int idx = lane + 32 * j, cell = idx >> 2, pc = idx & 3;
                    const long long rr = sycl::select_from_group(sg, r, cell);
                    uint32_t w0 = 0, w1 = 0, w2 = 0, w3 = 0;
                    if (rr >= 0) {
                        const uint8_t* rp = pool + (size_t) rr * (size_t) RB;
                        const int dd = dim0 + pc * 16;
                        i4r::unpack_s8_8<HD, I4R_BITS>(rp, dd, w0, w1);
                        i4r::unpack_s8_8<HD, I4R_BITS>(rp, dd + 8, w2, w3);
                    }
                    const u32x4 packed = {w0, w1, w2, w3};
                    *reinterpret_cast<__attribute__((opencl_local)) u32x4*>(
                        &S.kv[warp][kv][0][0] + swz(cell, pc * 16)) = packed;
                }
                S.sc[warp][kv][lane] = r >= 0 ? i4r::row_half_scale<HD, I4R_BITS>(pool + (size_t) r * (size_t) RB)
                                              : 0.0f;
            } else {
                const int8_t* pool = kv == 0 ? p.k_q : p.v_q;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int idx = lane + 32 * j, cell = idx >> 2, pc = idx & 3;
                    const long long rr = sycl::select_from_group(sg, r, cell);
                    const bool ok = rr >= 0;
                    const size_t off = ok ? (size_t) rr * HD + (size_t) dim0 + (size_t) pc * 16 : 0;
                    pv2::cp_async_cg((int8_t*) &S.kv[warp][kv][0][0] + swz(cell, pc * 16), pool + off, ok);
                }
                const uint16_t* sc = kv == 0 ? p.k_scale : p.v_scale;
                S.sc[warp][kv][lane] = r >= 0 ? f32_from_f16(sc[r * (HD / KV_Q8_GROUP) + warp]) : 0.0f;
            }
        };
        long long r_nxt = row_of(cell_of(lane));
        issue(r_nxt, 0);
        if constexpr (I4R_BITS == 0) pv2::cp_async_commit();
        issue(r_nxt, 1);
        if constexpr (I4R_BITS == 0) pv2::cp_async_commit();
        r_nxt = row_of(cell_of(CH + lane));
        int cell_nn = cell_of(2 * CH + lane);
        sycl::group_barrier(grp);

        float acc[8][4];
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
        const __attribute__((opencl_local)) int8_t* K = &S.kv[warp][0][0][0];
        const __attribute__((opencl_local)) int8_t* V = &S.kv[warp][1][0][0];

        for (int ci = 0; ci < n_chunks; ++ci) {
            const int c0 = ci * CH;
            const bool more = ci + 1 < n_chunks;
            if (t < CH) S.mask[t] = (c0 + t < n) ? um[c0 + t] : uint8_t{0};
            if constexpr (I4R_BITS == 0) pv2::nv::cp_async_wait<1>();
            sycl::group_barrier(sg);
            #pragma unroll
            for (int nt = 0; nt < CH / 8; ++nt) {
                int ch[4] = {0, 0, 0, 0}, cl[4] = {0, 0, 0, 0}, cm[4] = {0, 0, 0, 0};
                const int cell = nt * 8 + gid;
                #pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const uint32_t b0 = *reinterpret_cast<const __attribute__((opencl_local)) uint32_t*>(
                        K + swz(cell, ks * 32 + tig * 4));
                    const uint32_t b1 = *reinterpret_cast<const __attribute__((opencl_local)) uint32_t*>(
                        K + swz(cell, ks * 32 + 16 + tig * 4));
                    pv2::nv::mma_s8(ch, qa[0][ks], b0, b1);
                    if constexpr (PLANES >= 2) pv2::nv::mma_s8(cl, qa[1][ks], b0, b1);
                    if constexpr (PLANES >= 3) pv2::nv::mma_u8s8(cm, qa[2][ks], b0, b1);
                }
                const int c = nt * 8 + 2 * tig;
                const float s0 = S.sc[warp][0][c], s1 = S.sc[warp][0][c + 1];
                auto combine_dot = [](int h, int l, int m) -> float {
                    if constexpr (PLANES == 1) return (float) h;
                    else if constexpr (PLANES == 2) return join2(h, l);
                    else return join3(h, l, m);
                };
                S.part[warp][gid][c] = combine_dot(ch[0], cl[0], cm[0]) * qinv[0] * s0;
                S.part[warp][gid][c + 1] = combine_dot(ch[1], cl[1], cm[1]) * qinv[0] * s1;
                if (gid + 8 < ROWS) {
                    S.part[warp][gid + 8][c] = combine_dot(ch[2], cl[2], cm[2]) * qinv[1] * s0;
                    S.part[warp][gid + 8][c + 1] = combine_dot(ch[3], cl[3], cm[3]) * qinv[1] * s1;
                }
            }
            sycl::group_barrier(sg);
            if (more) issue(r_nxt, 0);
            if constexpr (I4R_BITS == 0) pv2::cp_async_commit();
            sycl::group_barrier(grp);
            if (t < ROWS * 8) {
                const int r = t >> 3, sub = t & 7;
                const uint8_t qbit = static_cast<uint8_t>(1u << (r / GH));
                float x[4], mxv = NEG_INF;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int c = sub * 4 + j;
                    const bool keep = (c0 + c < n) && ((S.mask[c] & qbit) != 0);
                    x[j] = keep ? (((S.part[0][r][c] + S.part[1][r][c]) + S.part[2][r][c]) + S.part[3][r][c]) *
                                      scale_log2
                                : NEG_INF;
                    mxv = sycl::fmax(mxv, x[j]);
                }
                #pragma unroll
                for (int o = 1; o < 8; o <<= 1) mxv = sycl::fmax(mxv, strata_shfl_xor(sg, mxv, o));
                const float m_old = S.mrow[r];
                const float m_new = sycl::fmax(m_old, mxv);
                float sum = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float e = x[j] == NEG_INF ? 0.0f : sycl::exp2(x[j] - m_new);
                    S.p[r][sub * 4 + j] = e;
                    sum += e;
                }
                #pragma unroll
                for (int o = 1; o < 8; o <<= 1) sum += strata_shfl_xor(sg, sum, o);
                if (sub == 0) {
                    const float a = m_old == NEG_INF ? 0.0f : sycl::exp2(m_old - m_new);
                    S.alpha[r] = a;
                    S.lsum[r] = sycl::fma(S.lsum[r], a, sum);
                    S.mrow[r] = m_new;
                }
            }
            sycl::group_barrier(grp);
            if constexpr (I4R_BITS == 0) pv2::nv::cp_async_wait<1>();
            sycl::group_barrier(sg);
            {
                uint32_t pa[3][4];
                float pinv[2];
                {
                    float a[4][4], mx[2] = {0.0f, 0.0f};
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const int row = gid + (r & 1) * 8, cb = (r >> 1) * 16 + tig * 4;
                        #pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            a[r][e] = row < ROWS ? S.p[row][cb + e] * S.sc[warp][1][cb + e] : 0.0f;
                            mx[r & 1] = sycl::fmax(mx[r & 1], a[r][e]);
                        }
                    }
                    float up[2];
                    constexpr float kPMax = (PLANES == 1) ? 255.0f : 127.0f;
                    #pragma unroll
                    for (int rh = 0; rh < 2; ++rh) {
                        #pragma unroll
                        for (int o = 1; o < 4; o <<= 1)
                            mx[rh] = sycl::fmax(mx[rh], strata_shfl_xor(sg, mx[rh], o));
                        up[rh] = mx[rh] > 0.0f ? kPMax / mx[rh] : 0.0f;
                        pinv[rh] = mx[rh] * (1.0f / kPMax);
                    }
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        int hh[4], ll[4], mm[4];
                        if constexpr (PLANES == 1) {
                            #pragma unroll
                            for (int e = 0; e < 4; ++e) {
                                hh[e] = (int) sycl::fmin(sycl::fmax(sycl::rint(a[r][e] * up[r & 1]), 0.0f), 255.0f);
                            }
                            pa[0][r] = pack4(hh[0], hh[1], hh[2], hh[3]);
                        } else if constexpr (PLANES == 2) {
                            #pragma unroll
                            for (int e = 0; e < 4; ++e) split2(a[r][e] * up[r & 1], hh[e], ll[e]);
                            pa[0][r] = pack4(hh[0], hh[1], hh[2], hh[3]);
                            pa[1][r] = pack4(ll[0], ll[1], ll[2], ll[3]);
                        } else {
                            #pragma unroll
                            for (int e = 0; e < 4; ++e) split3(a[r][e] * up[r & 1], hh[e], ll[e], mm[e]);
                            pa[0][r] = pack4(hh[0], hh[1], hh[2], hh[3]);
                            pa[1][r] = pack4(ll[0], ll[1], ll[2], ll[3]);
                            pa[2][r] = pack4(mm[0], mm[1], mm[2], mm[3]);
                        }
                    }
                }
                uint32_t bv[2][8];
                #pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    uint32_t lo[4], hi[4];
                    #pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const u32x2 w = *reinterpret_cast<const __attribute__((opencl_local)) u32x2*>(
                            V + swz(kh * 16 + tig * 4 + e, gid * 8));
                        lo[e] = w[0];
                        hi[e] = w[1];
                    }
                    pv3::tr4x4(lo[0], lo[1], lo[2], lo[3], &bv[kh][0]);
                    pv3::tr4x4(hi[0], hi[1], hi[2], hi[3], &bv[kh][4]);
                }
                sycl::group_barrier(sg);
                if (more) issue(r_nxt, 1);
                if constexpr (I4R_BITS == 0) pv2::cp_async_commit();
                const float a0 = S.alpha[gid], a1 = S.alpha[gid + 8];
                auto combine_pv = [](int h, int l, int m) -> float {
                    if constexpr (PLANES == 1) return (float) h;
                    else if constexpr (PLANES == 2) return join2(h, l);
                    else return join3(h, l, m);
                };
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int ch[4] = {0, 0, 0, 0}, cl[4] = {0, 0, 0, 0}, cm[4] = {0, 0, 0, 0};
                    if constexpr (PLANES == 1) {
                        pv2::nv::mma_u8s8(ch, pa[0], bv[0][j], bv[1][j]);
                    } else {
                        pv2::nv::mma_s8(ch, pa[0], bv[0][j], bv[1][j]);
                        pv2::nv::mma_s8(cl, pa[1], bv[0][j], bv[1][j]);
                        if constexpr (PLANES >= 3) pv2::nv::mma_u8s8(cm, pa[2], bv[0][j], bv[1][j]);
                    }
                    acc[j][0] = sycl::fma(acc[j][0], a0, combine_pv(ch[0], cl[0], cm[0]) * pinv[0]);
                    acc[j][1] = sycl::fma(acc[j][1], a0, combine_pv(ch[1], cl[1], cm[1]) * pinv[0]);
                    acc[j][2] = sycl::fma(acc[j][2], a1, combine_pv(ch[2], cl[2], cm[2]) * pinv[1]);
                    acc[j][3] = sycl::fma(acc[j][3], a1, combine_pv(ch[3], cl[3], cm[3]) * pinv[1]);
                }
            }
            r_nxt = row_of(cell_nn);
            cell_nn = cell_of((ci + 3) * CH + lane);
        }
        if constexpr (EPI == 0) {
            sycl::group_barrier(grp);
            const float l0 = S.lsum[gid], l1 = gid + 8 < ROWS ? S.lsum[gid + 8] : 0.0f;
            const float i0 = l0 > 0.0f ? 1.0f / l0 : 0.0f, i1 = l1 > 0.0f ? 1.0f / l1 : 0.0f;
            const int q0_off = gid / GH, h0_off = gid - q0_off * GH, qi0 = gq * QG + q0_off;
            const int r1 = gid + 8;
            const int q1_off = r1 / GH, h1_off = r1 - q1_off * GH, qi1 = gq * QG + q1_off;
            const bool v0 = (gid < ROWS) && (qi0 < n_q);
            const bool v1 = (r1 < ROWS) && (qi1 < n_q);
            float* out0 = v0 ? (attn + ((size_t) qi0 * (size_t) n_head + (size_t) kvh * GH + (size_t) h0_off) * HD)
                             : nullptr;
            float* out1 = v1 ? (attn + ((size_t) qi1 * (size_t) n_head + (size_t) kvh * GH + (size_t) h1_off) * HD)
                             : nullptr;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int d0 = dim0 + 16 * tig + j, d1 = d0 + 8;
                if (v0) {
                    out0[d0] = acc[j][0] * i0;
                    out0[d1] = acc[j][1] * i0;
                }
                if (v1) {
                    out1[d0] = acc[j][2] * i1;
                    out1[d1] = acc[j][3] * i1;
                }
            }
        } else {
            if constexpr (I4R_BITS == 0) pv2::nv::cp_async_wait<0>();
            sycl::group_barrier(grp);
            const float l0 = S.lsum[gid], l1 = gid + 8 < ROWS ? S.lsum[gid + 8] : 0.0f;
            const float i0 = l0 > 0.0f ? 1.0f / l0 : 0.0f, i1 = l1 > 0.0f ? 1.0f / l1 : 0.0f;
            auto* stage = reinterpret_cast<__attribute__((opencl_local)) float*>(&S.kv[0][0][0][0]);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int d0 = dim0 + 16 * tig + j, d1 = d0 + 8;
                if (gid < ROWS) {
                    stage[(size_t) gid * HD + d0] = acc[j][0] * i0;
                    stage[(size_t) gid * HD + d1] = acc[j][1] * i0;
                }
                if (gid + 8 < ROWS) {
                    stage[(size_t) (gid + 8) * HD + d0] = acc[j][2] * i1;
                    stage[(size_t) (gid + 8) * HD + d1] = acc[j][3] * i1;
                }
            }
            sycl::group_barrier(grp);
            const bool gate_bf16 = (epi.flags & 1) != 0;
            const bool rot128 = (epi.flags & 2) != 0;
            const bool rot256 = (epi.flags & 8) != 0;
            const bool zero_empty = (epi.flags & 16) != 0;
            if constexpr (EPI == 1) {
                for (int b = warp; b < ROWS * 2; b += 4) {
                    const int row = b >> 1;
                    const int blk = b & 1;
                    const int q_off = row / GH;
                    const int h_off = row - q_off * GH;
                    const int qi = gq * QG + q_off;
                    if (qi >= n_q) continue;
                    const size_t head_idx = (size_t) qi * (size_t) n_head + (size_t) kvh * GH + (size_t) h_off;
                    const int d_base = blk * 128 + lane * 4;
                    const sycl::float4 av = *reinterpret_cast<const __attribute__((opencl_local)) sycl::float4*>(
                        stage + (size_t) row * HD + d_base);
                    float gv[4];
                    const size_t g_off = head_idx * 512u + 256u + (size_t) d_base;
                    if (gate_bf16) {
                        const sycl::vec<uint16_t, 4> raw16 = *reinterpret_cast<const sycl::vec<uint16_t, 4>*>(
                            static_cast<const uint16_t*>(epi.q_gate) + g_off);
                        #pragma unroll
                        for (int c = 0; c < 4; ++c)
                            gv[c] = sycl::bit_cast<float>(static_cast<uint32_t>(raw16[c]) << 16u);
                    } else {
                        const sycl::float4 raw32 =
                            *reinterpret_cast<const sycl::float4*>(static_cast<const float*>(epi.q_gate) + g_off);
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) gv[c] = raw32[c];
                    }
                    sycl::vec<uint16_t, 4> h4;
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const float sig = 1.0f / (1.0f + sycl::exp(-gv[c]));
                        h4[c] = f16_gpu::f16_from_f32(av[c] * sig);
                    }
                    *reinterpret_cast<sycl::vec<uint16_t, 4>*>(epi.out_f16 + head_idx * HD + d_base) = h4;
                }
            } else {
                for (int row = warp; row < ROWS; row += 4) {
                    const int q_off = row / GH;
                    const int h_off = row - q_off * GH;
                    const int qi = gq * QG + q_off;
                    if (qi >= n_q) continue;
                    const size_t head_idx = (size_t) qi * (size_t) n_head + (size_t) kvh * GH + (size_t) h_off;
                    float v0[4], v1[4];
                    #pragma unroll
                    for (int blk = 0; blk < 2; ++blk) {
                        const int d_base = blk * 128 + lane * 4;
                        const sycl::float4 av = *reinterpret_cast<const __attribute__((opencl_local)) sycl::float4*>(
                            stage + (size_t) row * HD + d_base);
                        float gv[4];
                        const size_t g_off = head_idx * 512u + 256u + (size_t) d_base;
                        if (gate_bf16) {
                            const sycl::vec<uint16_t, 4> raw16 = *reinterpret_cast<const sycl::vec<uint16_t, 4>*>(
                                static_cast<const uint16_t*>(epi.q_gate) + g_off);
                            #pragma unroll
                            for (int c = 0; c < 4; ++c)
                                gv[c] = sycl::bit_cast<float>(static_cast<uint32_t>(raw16[c]) << 16u);
                        } else {
                            const sycl::float4 raw32 =
                                *reinterpret_cast<const sycl::float4*>(static_cast<const float*>(epi.q_gate) + g_off);
                            #pragma unroll
                            for (int c = 0; c < 4; ++c) gv[c] = raw32[c];
                        }
                        float (&vh)[4] = (blk == 0) ? v0 : v1;
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            const float sig = 1.0f / (1.0f + sycl::exp(-gv[c]));
                            vh[c] = f32_from_f16(f16_gpu::f16_from_f32(av[c] * sig));
                        }
                    }
                    if (rot128 || rot256) {
                        const size_t col0 = (size_t) (kvh * GH + h_off) * 256u + (size_t) lane * 4u;
                        const size_t col1 = col0 + 128u;
                        if (epi.xform_smooth_inv != nullptr) {
                            const sycl::float4 sm0 = *reinterpret_cast<const sycl::float4*>(epi.xform_smooth_inv + col0);
                            const sycl::float4 sm1 = *reinterpret_cast<const sycl::float4*>(epi.xform_smooth_inv + col1);
                            v0[0] *= sm0.x(); v0[1] *= sm0.y(); v0[2] *= sm0.z(); v0[3] *= sm0.w();
                            v1[0] *= sm1.x(); v1[1] *= sm1.y(); v1[2] *= sm1.z(); v1[3] *= sm1.w();
                        }
                        if (epi.xform_sign != nullptr) {
                            const uint32_t sb0 = epi.xform_sign[col0 >> 3];
                            const uint32_t sb1 = epi.xform_sign[col1 >> 3];
                            const int bshift = (lane & 1) * 4;
                            #pragma unroll
                            for (int c = 0; c < 4; ++c) {
                                const uint32_t m0 = ((sb0 >> (bshift + c)) & 1u) << 31u;
                                const uint32_t m1 = ((sb1 >> (bshift + c)) & 1u) << 31u;
                                v0[c] = sycl::bit_cast<float>(sycl::bit_cast<uint32_t>(v0[c]) ^ m0);
                                v1[c] = sycl::bit_cast<float>(sycl::bit_cast<uint32_t>(v1[c]) ^ m1);
                            }
                        }
                        xe::hadamard_sub_group_block_vec4<128, 32>(sg, lane, v0);
                        xe::hadamard_sub_group_block_vec4<128, 32>(sg, lane, v1);
                        if (rot256) {
                            #pragma unroll
                            for (int c = 0; c < 4; ++c) {
                                const float a0 = v0[c], a1 = v1[c];
                                v0[c] = a0 + a1;
                                v1[c] = a0 - a1;
                            }
                        }
                        if (epi.act_scale != 1.0f) {
                            #pragma unroll
                            for (int c = 0; c < 4; ++c) {
                                v0[c] *= epi.act_scale;
                                v1[c] *= epi.act_scale;
                            }
                        }
                    }
                    auto quant_store_half = [&](const float (&vh)[4], size_t blk) {
                        float amax = sycl::fmax(sycl::fmax(sycl::fabs(vh[0]), sycl::fabs(vh[1])),
                                                sycl::fmax(sycl::fabs(vh[2]), sycl::fabs(vh[3])));
                        #pragma unroll
                        for (int o = 1; o < 32; o <<= 1)
                            amax = sycl::fmax(amax, strata_shfl_xor(sg, amax, (size_t) o));
                        const float sc = amax > 0.0f ? amax * (1.0f / 127.0f) : (zero_empty ? 0.0f : 1.0f);
                        const float inv = amax > 0.0f ? 1.0f / sc : 0.0f;
                        int q4[4];
                        #pragma unroll
                        for (int c = 0; c < 4; ++c)
                            q4[c] = static_cast<int>(sycl::fmin(sycl::fmax(sycl::rint(vh[c] * inv), -127.0f), 127.0f));
                        reinterpret_cast<uint32_t*>(epi.out_xq + head_idx * HD + blk * 128u)[lane] =
                            pack4(q4[0], q4[1], q4[2], q4[3]);
                        if (lane == 0) epi.out_xs[head_idx * 2u + blk] = sc;
                    };
                    quant_store_half(v0, 0u);
                    quant_store_half(v1, 1u);
                }
            }
        }
#endif
    }
};

// Whether this device's compile carries PromptAttnPtx's body (NVIDIA from sm_80 on): asked of the device once.
bool ptx_attn_built(sycl::queue& queue) {
    static core::PerDevice<bool> per_device;
    return per_device.get(queue.get_device(), [&queue] {
        int* flag = sycl::malloc_device<int>(1, queue);
        if (flag == nullptr) return false;
        int got = 0;
        try {
            queue.single_task([=] { *flag = STRATA_PA_PTX; });
            queue.memcpy(&got, flag, sizeof(int)).wait();
        } catch (const sycl::exception&) { got = 0; }
        sycl::free(flag, queue);
        return got == 1;
    });
}

template<typename K, typename Smem>
sycl::event launch_ptx(sycl::queue& q, const float* qv, QsaAttnPools p, const int32_t* ids, const int32_t* steps,
                       int64_t cap, int64_t n_kv, int64_t page_size, float* attn, int64_t n_q) {
    const float scale_log2 = 1.4426950408889634f / std::sqrt((float) HD);
    return q.submit([&](sycl::handler& h) {
        K k{qv, p, ids, steps, cap, n_kv, page_size, scale_log2, attn,
            sycl::local_accessor<uint8_t, 1>(sycl::range<1>(sizeof(Smem)), h)};
        h.parallel_for(sycl::nd_range<2>({(size_t) n_kv, (size_t) n_q * pm::WG}, {1, pm::WG}), k);
    });
}

inline int ptx_epi_setup(const QsaAttnEpilogue* epilogue, int i4r_bits, pv3::PtxEpiArgs& out) {
    out = pv3::PtxEpiArgs{};
    if (epilogue == nullptr || i4r_bits != 0 || epilogue->q_gate == nullptr || epilogue->i4r_inv ||
        ((reinterpret_cast<uintptr_t>(epilogue->q_gate) & 15u) != 0u) ||
        (epilogue->xform_smooth_inv != nullptr &&
         ((reinterpret_cast<uintptr_t>(epilogue->xform_smooth_inv) & 15u) != 0u)))
        return 0;
    if (epilogue->out_xq != nullptr && epilogue->out_xs != nullptr &&
        ((reinterpret_cast<uintptr_t>(epilogue->out_xq) & 15u) == 0u)) {
        out.q_gate = epilogue->q_gate;
        out.out_xq = epilogue->out_xq;
        out.out_xs = epilogue->out_xs;
        out.xform_smooth_inv = epilogue->xform_smooth_inv;
        out.xform_sign = epilogue->xform_sign;
        out.act_scale = epilogue->act_scale;
        out.flags = (epilogue->gate_bf16 ? 1 : 0) | (epilogue->rotated ? 2 : 0) | (epilogue->rot256 ? 8 : 0) |
                    (epilogue->zero_empty_scale ? 16 : 0);
        return 2;
    }
    if (epilogue->out_f16 != nullptr && ((reinterpret_cast<uintptr_t>(epilogue->out_f16) & 15u) == 0u) &&
        !epilogue->rot256 && epilogue->xform_smooth_inv == nullptr && epilogue->xform_sign == nullptr &&
        epilogue->act_scale == 1.0f && !epilogue->zero_empty_scale) {
        out.q_gate = epilogue->q_gate;
        out.out_f16 = epilogue->out_f16;
        out.flags = epilogue->gate_bf16 ? 1 : 0;
        return 1;
    }
    return 0;
}

template<int I4R_BITS, int GH, int EPI = 0>
sycl::event launch_ptx3(sycl::queue& q, const float* qv, QsaAttnPools p, const int32_t* ids, const int32_t* steps,
                        int64_t cap, int64_t n_kv, int64_t page_size, float* attn, int64_t n_q,
                        pv3::PtxEpiArgs epi = {}) {
    const float scale_log2 = 1.4426950408889634f / std::sqrt((float) HD);
    return q.submit([&](sycl::handler& h) {
        PromptAttnPtx3<I4R_BITS, GH, EPI> k{qv, p, ids, steps, cap, n_kv, page_size, scale_log2, attn, epi,
                                            sycl::local_accessor<uint8_t, 1>(sycl::range<1>(sizeof(pv3::Smem)), h)};
        h.parallel_for(sycl::nd_range<2>({(size_t) n_kv, (size_t) n_q * pm::WG}, {1, pm::WG}), k);
    });
}

template<int I4R_BITS, int GH, int QG, int EPI = 0, int PLANES = 3>
sycl::event submit_ptx3_union_planes(sycl::queue& q, const float* qv, QsaAttnPools p, const int32_t* uids,
                                     const uint8_t* umasks, const int32_t* ucount, int64_t ucap, int64_t n_kv,
                                     int64_t page_size, float* attn, int64_t n_q, int64_t groups,
                                     pv3::PtxEpiArgs epi) {
    const float scale_log2 = 1.4426950408889634f / std::sqrt((float) HD);
    return q.submit([&](sycl::handler& h) {
        PromptAttnPtx3Union<I4R_BITS, GH, QG, EPI, PLANES> k{
            qv, p, uids, umasks, ucount, ucap, n_kv, page_size, n_q, scale_log2, attn, epi,
            sycl::local_accessor<uint8_t, 1>(sycl::range<1>(sizeof(pv3::SmemU)), h)};
        h.parallel_for(sycl::nd_range<2>({(size_t) n_kv, (size_t) groups * pm::WG}, {1, pm::WG}), k);
    });
}

template<int I4R_BITS, int GH, int QG, int EPI = 0>
sycl::event launch_ptx3_union(sycl::queue& q, const float* qv, QsaAttnPools p, const int32_t* uids,
                              const uint8_t* umasks, const int32_t* ucount, int64_t ucap, int64_t n_kv,
                              int64_t page_size, float* attn, int64_t n_q, int64_t groups, pv3::PtxEpiArgs epi = {}) {
    static const bool env_planes_set = [] {
        const char* v = strata::env_get("QSA_PLANES");
        return v != nullptr && v[0] != '\0';
    }();
    const int planes = (QG == 1 && I4R_BITS == 0 && !p.kv_1plane && !env_planes_set)
                           ? 3
                           : qsa_int8_planes(I4R_BITS, p.kv_1plane);
    if (planes == 1) {
        return submit_ptx3_union_planes<I4R_BITS, GH, QG, EPI, 1>(q, qv, p, uids, umasks, ucount, ucap, n_kv, page_size,
                                                                  attn, n_q, groups, epi);
    }
    if (planes == 2) {
        return submit_ptx3_union_planes<I4R_BITS, GH, QG, EPI, 2>(q, qv, p, uids, umasks, ucount, ucap, n_kv, page_size,
                                                                  attn, n_q, groups, epi);
    }
    return submit_ptx3_union_planes<I4R_BITS, GH, QG, EPI, 3>(q, qv, p, uids, umasks, ucount, ucap, n_kv, page_size,
                                                              attn, n_q, groups, epi);
}

// 16 cells a chunk: 32 kept twice the local memory and ran at half the speed (B70, also with the large register file)
constexpr int CHUNK = 16;
// The int8 matrix forms (PromptAttnWmma, PromptAttnPtx3, the ESIMD kernel) take a prompt's calls only, from 64 queries
// on (upstream's STRATA_HIP_WMMA_MIN_Q): a decode's verify window of a few queries kept on the ESIMD kernel cost the
// B70 9% of its decode (32K, 93 -> 85 tokens/s), and keeps here the kernels it had
constexpr int64_t MIN_Q_I8 = 64;
static_assert(CHUNK == 16, "the p split gives each lane of a 16-wide sub-group one cell");


// STRATA_PROMPT_ATTN_Q4=0: Q4_0 K or V (--kv q4_0, --kv k8v4) to the FP32 kernel, as before upstream 778e1f6 (A/B)
bool prompt_attn_q4_on() {
    static const bool on = [] {
        const char* v = strata::env_get("PROMPT_ATTN_Q4");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}

// Single-query 8-row XMX path (GH <= 8, e.g. GH=6 for Qwen3.8-27B's 24/4 QSA heads): one 8x16x16 tile per dim group
// (75% tile utilization for GH=6, zero multi-query union overhead, half the SLM and threads of the 16-row form).
template<int GH>
bool batch_xmx_single(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                      const QsaShapes& s, float* attn, int64_t n_q, void* stream) {
    static_assert(GH <= TM, "single-query XMX path fits one 8-row tile");
    if (n_q <= 0) return true;
    auto& queue = core::Runtime::get().stream(stream);
    if (!has_form(queue.get_device(), MatrixForm::xmx_f16)) return false;
    if (s.head_dim != HD || s.n_head != (int64_t) GH * s.n_head_kv || cap <= 0 || !ids || !steps ||
        !pools.page_table || pools.k_tc != nullptr)
        return false;
    const size_t slm = queue.get_device().get_info<sycl::info::device::local_mem_size>();
    const int64_t nkv = s.n_head_kv, ps = s.page_size;
    sycl::event e;
    if (pools.k_i4r != nullptr) {
        if (!pools.v_i4r || !kv_i4r_bits_ok(pools.i4r_bits) || slm < local_bytes<kI4r, kI4r, CHUNK, GH, 1>())
            return false;
        e = launch<kI4r, kI4r, CHUNK, GH, 1>(queue, q, pools, ids, steps, cap, nkv, ps, attn, n_q);
    } else if (pools.k_q4 != nullptr) {
        if (!prompt_attn_q4_on() || !pools.v_q4 || slm < local_bytes<kQ4, kQ4, CHUNK, GH, 1>()) return false;
        e = launch<kQ4, kQ4, CHUNK, GH, 1>(queue, q, pools, ids, steps, cap, nkv, ps, attn, n_q);
    } else if (pools.k_q != nullptr) {
        if (pools.v_q4 != nullptr || !pools.v_q || !pools.k_scale || !pools.v_scale ||
            slm < local_bytes<kI8, kI8, CHUNK, GH, 1>())
            return false;
        e = launch<kI8, kI8, CHUNK, GH, 1>(queue, q, pools, ids, steps, cap, nkv, ps, attn, n_q);
    } else {
        if (!pools.k_pool || !pools.v_pool || slm < local_bytes<kF16, kF16, CHUNK, GH, 1>()) return false;
        e = launch<kF16, kF16, CHUNK, GH, 1>(queue, q, pools, ids, steps, cap, nkv, ps, attn, n_q);
    }
    if (!stream) core::Runtime::get().wait(e, "flash_attn_select");
    return true;
}

// GH query heads a KV head (GH=4 for SenseNova-Loop's QSA, GH=6 for Qwen3.8-27B's QSA), FP16/INT8/K8V4/Q4_0 pools,
// QG queries per work-group (GH * QG <= 16) over the union of their selections (union_lists into `scratch`).
// Restricted to 16x16x16 subgroup-32 matrix devices (where GH * QG fits one 16-row tile natively): on 8-row XMX
// (Arc Pro B70), 2x 8-row passes over a multi-query union regressed 32K prefill (-33.6% on SenseNova-Loop-9B-QSA), so
// 8-row XMX returns false and stays on qsa_decode_attn_batch.
template<int GH, int QG>
bool batch_gqa(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
               const QsaShapes& s, float* attn, int64_t n_q, void* scratch, size_t scratch_bytes, void* stream) {
    static_assert(GH * QG <= R, "the rows are one tile");
    if (n_q <= 0) return true;
    auto& queue = core::Runtime::get().stream(stream);
    const int64_t groups = (n_q + QG - 1) / QG, ucap = QG * cap;
    const size_t need = (size_t) groups * (size_t) ucap * 5 + (size_t) groups * 4;
    if (s.head_dim != HD || s.n_head != (int64_t) GH * s.n_head_kv || cap <= 0 || !ids || !steps ||
        !pools.page_table || !scratch || scratch_bytes < need || pools.k_tc != nullptr)
        return false;
    const size_t slm = queue.get_device().get_info<sycl::info::device::local_mem_size>();
    const bool q4_on = prompt_attn_q4_on();
    enum { kModeF16, kModeI8, kModeK8V4, kModeQ4, kModeI4r } mode;
    if (pools.k_i4r != nullptr) {
        if (!pools.v_i4r || !kv_i4r_bits_ok(pools.i4r_bits)) return false;
        mode = kModeI4r;
    } else if (pools.k_q4 != nullptr) {
        if (!q4_on || !pools.v_q4) return false;
        mode = kModeQ4;
    } else if (pools.k_q != nullptr) {
        if (!pools.k_scale) return false;
        if (pools.v_q4 != nullptr) {
            if (!q4_on) return false;
            mode = kModeK8V4;
        } else if (pools.v_q && pools.v_scale) {
            mode = kModeI8;
        } else {
            return false;
        }
    } else {
        if (!pools.k_pool || !pools.v_pool) return false;
        mode = kModeF16;
    }
    static core::PerDevice<bool> per_device;
    const bool mma = per_device.get(queue.get_device(), [&queue, slm] {
        return !has_form(queue.get_device(), MatrixForm::xmx_f16) &&
               xe::mma_shape_is(queue, 16, 16, 16, 32) && slm >= mma_local_bytes() + (size_t) pm::CH * 4;
    });
    if (!mma) return false;
    auto* uids = static_cast<int32_t*>(scratch);
    auto* ucount = uids + groups * ucap;
    auto* umasks = reinterpret_cast<uint8_t*>(ucount + groups);
    union_lists<QG>(queue, ids, steps, cap, n_q, uids, umasks, ucount, ucap);
    sycl::event e;
    if (mode == kModeI4r)
        e = launch_mma<kI4r, kI4r, GH, QG>(queue, q, pools, uids, ucount, ucap, s.n_head_kv, s.page_size, attn, n_q,
                                           umasks);
    else if (mode == kModeQ4)
        e = launch_mma<kQ4, kQ4, GH, QG>(queue, q, pools, uids, ucount, ucap, s.n_head_kv, s.page_size, attn, n_q,
                                         umasks);
    else if (mode == kModeK8V4)
        e = launch_mma<kI8, kQ4, GH, QG>(queue, q, pools, uids, ucount, ucap, s.n_head_kv, s.page_size, attn, n_q,
                                         umasks);
    else if (mode == kModeI8)
        e = launch_mma<kI8, kI8, GH, QG>(queue, q, pools, uids, ucount, ucap, s.n_head_kv, s.page_size, attn, n_q,
                                         umasks);
    else
        e = launch_mma<kF16, kF16, GH, QG>(queue, q, pools, uids, ucount, ucap, s.n_head_kv, s.page_size, attn, n_q,
                                           umasks);
    if (!stream) core::Runtime::get().wait(e, "flash_attn_select");
    return true;
}

// XESTRATA_QSA_UNION (auto: on; 0: off, each query on its own as before): i4r / i6r pools through the int8 DPAS kernel
// over the union of 4 neighbouring queries' selections (prompt_attn_esimd_union), its lists in the caller's scratch,
// as many groups a pass as it holds.  Without scratch, or where the kernel refuses the pools or the device, each query
// on its own.
bool esimd_union(sycl::queue& queue, const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                 int64_t cap, int64_t nkv, int64_t ps, float* attn, int64_t n_q, void* scratch, size_t scratch_bytes,
                 sycl::event& e) {
    constexpr int T = xe::kUnionT;
    static const bool on = strata::env_auto("QSA_UNION") != 0;
    if (!on || scratch == nullptr || pools.k_i4r == nullptr) return false;
    const int64_t ucap = T * cap;
    const int64_t gmax = (int64_t) (scratch_bytes / ((size_t) ucap * 5 + 4));
    if (gmax < 1 || queue.get_device().get_info<sycl::info::device::local_mem_size>() < xe::prompt_attn_esimd_union_slm())
        return false;
    for (int64_t q0 = 0; q0 < n_q; q0 += gmax * T) {
        const int64_t nq = std::min(gmax * T, n_q - q0), groups = (nq + T - 1) / T;
        auto* uids = static_cast<int32_t*>(scratch);
        auto* ucount = uids + groups * ucap;
        auto* umasks = reinterpret_cast<uint8_t*>(ucount + groups);
        union_lists<T>(queue, ids + q0 * cap, steps + q0 * kStepCount, cap, nq, uids, umasks, ucount, ucap);
        // refused only for the pools, the page size or the device, the same at every pass: the first, before any output
        if (!xe::prompt_attn_esimd_union(queue, q + q0 * nkv * G * HD, pools, uids, umasks, ucount, ucap, nkv, ps,
                                         attn + q0 * nkv * G * HD, nq, e))
            return false;
    }
    return true;
}

template<int GH, int QG>
bool esimd_gqa_union(sycl::queue& queue, const float* q, const QsaAttnPools& pools, const int32_t* ids,
                     const int32_t* steps, int64_t cap, int64_t nkv, int64_t ps, float* attn, int64_t n_q,
                     void* scratch, size_t scratch_bytes, sycl::event& e, const QsaAttnEpilogue* epilogue = nullptr) {
    static const bool on = strata::env_auto("QSA_UNION") != 0;
    static const bool esimd_on = [] {
        const char* v = strata::env_get("PROMPT_ATTN_ESIMD");
        return v == nullptr || v[0] != '0';
    }();
    static core::PerDevice<int> dpas_kind;
    const int dkind = dpas_kind.get(queue.get_device(), [&queue] {
        const auto d = queue.get_device();
        return xe::int8_dpas16(d) ? 16 : xe::int8_dpas8(d) ? 8 : 0;
    });
    const int64_t min_q = dkind == 8 ? 8 : MIN_Q_I8;
    if (!on || !esimd_on || dkind == 0 || n_q < min_q || scratch == nullptr) return false;
    if (pools.k_i4r == nullptr && (pools.k_q == nullptr || pools.v_q4 != nullptr)) return false;
    if (pools.kv_s4 && dkind != 16) return false;
    // Keep ucap 4-byte aligned (so umasks[gq * ucap] always hits the vectorized 32-byte block_load in
    // EsimdGqaUnionAttn) with +16 cells of headroom for 4-block alignment padding when page_size % 4 == 0.
    const bool pad4 = (QG == 2) && (ps >= 4) && ((ps & 3) == 0);
    const int64_t ucap = pad4 ? (((QG * cap + 3) & ~int64_t{3}) + 16) : ((QG * cap + 3) & ~int64_t{3});
    const int64_t gmax = (int64_t) (scratch_bytes / ((size_t) ucap * 5 + 4));
    if (gmax < 1 ||
        queue.get_device().get_info<sycl::info::device::local_mem_size>() < xe::prompt_attn_esimd_gqa_union_slm())
        return false;
    bool any_epi_applied = false;
    for (int64_t q0 = 0; q0 < n_q; q0 += gmax * QG) {
        const int64_t nq = std::min(gmax * QG, n_q - q0), groups = (nq + QG - 1) / QG;
        auto* uids = static_cast<int32_t*>(scratch);
        auto* ucount = uids + groups * ucap;
        auto* umasks = reinterpret_cast<uint8_t*>(ucount + groups);
        if (pad4) union_lists<QG, true>(queue, ids + q0 * cap, steps + q0 * kStepCount, cap, nq, uids, umasks, ucount, ucap);
        else union_lists<QG, false>(queue, ids + q0 * cap, steps + q0 * kStepCount, cap, nq, uids, umasks, ucount, ucap);
        QsaAttnEpilogue sub_epi{};
        const QsaAttnEpilogue* pass_epi = nullptr;
        bool pass_applied = false;
        if (epilogue != nullptr) {
            sub_epi = *epilogue;
            const int64_t head_off = q0 * nkv * GH;
            const size_t gate_elem_b = epilogue->gate_bf16 ? sizeof(uint16_t) : sizeof(float);
            if (sub_epi.q_gate != nullptr) {
                sub_epi.q_gate = static_cast<const uint8_t*>(epilogue->q_gate) +
                                 static_cast<size_t>(head_off) * 512u * gate_elem_b;
            }
            if (sub_epi.out_f16 != nullptr) sub_epi.out_f16 = epilogue->out_f16 + head_off * HD;
            if (sub_epi.out_xq != nullptr) sub_epi.out_xq = epilogue->out_xq + head_off * HD;
            if (sub_epi.out_xs != nullptr) sub_epi.out_xs = epilogue->out_xs + head_off * 2;
            sub_epi.applied = &pass_applied;
            pass_epi = &sub_epi;
        }
        if (!xe::prompt_attn_esimd_gqa_union(queue, q + q0 * nkv * GH * HD, pools, uids, umasks, ucount, ucap, nkv, GH,
                                             ps, attn ? (attn + q0 * nkv * GH * HD) : nullptr, nq, e, pass_epi))
            return false;
        any_epi_applied = pass_applied;
    }
    if (epilogue != nullptr && epilogue->applied != nullptr) *epilogue->applied = any_epi_applied;
    return true;
}

template<int GH, int QG>
bool ptx_gqa_union(sycl::queue& queue, const float* q, const QsaAttnPools& pools, const int32_t* ids,
                   const int32_t* steps, int64_t cap, int64_t nkv, int64_t ps, float* attn, int64_t n_q, void* scratch,
                   size_t scratch_bytes, sycl::event& e, const QsaAttnEpilogue* epilogue = nullptr) {
    static const bool union_on = strata::env_auto("QSA_UNION") != 0;
    static const bool ptx_on = [] {
        const char* v = strata::env_get("PROMPT_ATTN_PTX");
        return v == nullptr || v[0] != '0';
    }();
    static const bool imma_on = [] {
        const char* v = strata::env_get("PROMPT_ATTN_IMMA");
        return v == nullptr || v[0] != '0';
    }();
    if (!union_on || !ptx_on || !imma_on || n_q < MIN_Q_I8 || scratch == nullptr) return false;
    if (queue.get_device().get_info<sycl::info::device::local_mem_size>() < sizeof(pv3::SmemU) ||
        !ptx_attn_built(queue))
        return false;
    int i4r_bits = 0;
    if (pools.k_i4r != nullptr) {
        if (!pools.v_i4r || !kv_i4r_bits_ok(pools.i4r_bits)) return false;
        i4r_bits = pools.i4r_bits;
    } else if (pools.k_q == nullptr || pools.v_q4 != nullptr || pools.v_q == nullptr || pools.k_scale == nullptr ||
               pools.v_scale == nullptr) {
        return false;
    }
    pv3::PtxEpiArgs base_epi{};
    const int epi_mode = ptx_epi_setup(epilogue, i4r_bits, base_epi);
    if (epi_mode == 0 && attn == nullptr) return false;
    const int64_t ucap = (QG * cap + 3) & ~int64_t{3};
    const int64_t gmax = (int64_t) (scratch_bytes / ((size_t) ucap * 5 + 4));
    if (gmax < 1) return false;
    for (int64_t q0 = 0; q0 < n_q; q0 += gmax * QG) {
        const int64_t nq = std::min(gmax * QG, n_q - q0), groups = (nq + QG - 1) / QG;
        auto* uids = static_cast<int32_t*>(scratch);
        auto* ucount = uids + groups * ucap;
        auto* umasks = reinterpret_cast<uint8_t*>(ucount + groups);
        union_lists<QG, false>(queue, ids + q0 * cap, steps + q0 * kStepCount, cap, nq, uids, umasks, ucount, ucap);
        const int64_t head_off = q0 * nkv * GH;
        pv3::PtxEpiArgs pass_epi = base_epi;
        if (epi_mode != 0) {
            const size_t gate_elem_b = (base_epi.flags & 1) ? sizeof(uint16_t) : sizeof(float);
            pass_epi.q_gate =
                static_cast<const uint8_t*>(base_epi.q_gate) + static_cast<size_t>(head_off) * 512u * gate_elem_b;
            if (epi_mode == 1) pass_epi.out_f16 = base_epi.out_f16 + head_off * HD;
            else {
                pass_epi.out_xq = base_epi.out_xq + head_off * HD;
                pass_epi.out_xs = base_epi.out_xs + head_off * 2;
            }
        }
        float* pass_attn = attn ? (attn + head_off * HD) : nullptr;
        if (i4r_bits == 6)
            e = launch_ptx3_union<6, GH, QG, 0>(queue, q + head_off * HD, pools, uids, umasks, ucount, ucap, nkv, ps,
                                                pass_attn, nq, groups);
        else if (i4r_bits == 4)
            e = launch_ptx3_union<4, GH, QG, 0>(queue, q + head_off * HD, pools, uids, umasks, ucount, ucap, nkv, ps,
                                                pass_attn, nq, groups);
        else if (epi_mode == 2)
            e = launch_ptx3_union<0, GH, QG, 2>(queue, q + head_off * HD, pools, uids, umasks, ucount, ucap, nkv, ps,
                                                pass_attn, nq, groups, pass_epi);
        else if (epi_mode == 1)
            e = launch_ptx3_union<0, GH, QG, 1>(queue, q + head_off * HD, pools, uids, umasks, ucount, ucap, nkv, ps,
                                                pass_attn, nq, groups, pass_epi);
        else
            e = launch_ptx3_union<0, GH, QG, 0>(queue, q + head_off * HD, pools, uids, umasks, ucount, ucap, nkv, ps,
                                                pass_attn, nq, groups);
    }
    if (epi_mode != 0 && epilogue->applied != nullptr) *epilogue->applied = true;
    return true;
}

// Fast int8-TC (NVIDIA PTX sm_80+, with QG-query union + fused QsaAttnEpilogue) / WMMA (AMD RDNA3/4, with QG-query
// union + fused QsaAttnEpilogue) QSA prompt attention for non-G=12 GQA shapes (GH=4/6/8).
template<int GH, int QG = 1>
bool batch_gqa_fast(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                    const QsaShapes& s, float* attn, int64_t n_q, void* scratch, size_t scratch_bytes, void* stream,
                    const QsaAttnEpilogue* epilogue = nullptr) {
    static_assert(GH * QG <= 16, "PromptAttnPtx3Union / PromptAttnWmma require GH * QG <= 16");
    if (n_q < MIN_Q_I8) return false;
    auto& queue = core::Runtime::get().stream(stream);
    if (has_form(queue.get_device(), MatrixForm::xmx_f16)) return false;
    if (s.head_dim != HD || s.n_head != (int64_t) GH * s.n_head_kv || cap <= 0 || !ids || !steps || !pools.page_table ||
        pools.k_tc != nullptr)
        return false;
    const size_t slm = queue.get_device().get_info<sycl::info::device::local_mem_size>();
    static const bool ptx_on = [] {
        const char* v = strata::env_get("PROMPT_ATTN_PTX");
        return v == nullptr || v[0] != '0';
    }();
    static const bool imma_on = [] {
        const char* v = strata::env_get("PROMPT_ATTN_IMMA");
        return v == nullptr || v[0] != '0';
    }();
    static const bool wmma_on = [] {
        const char* v = strata::env_get("PROMPT_ATTN_WMMA");
        return v == nullptr || v[0] != '0';
    }();
    static const bool union_on = strata::env_auto("QSA_UNION") != 0;
    const int64_t nkv = s.n_head_kv, ps = s.page_size;

    auto run_wmma = [&](auto i4r_tag, sycl::event& ev) -> bool {
        constexpr int I4R = decltype(i4r_tag)::value;
        if (!wmma_on || !has_form(queue.get_device(), MatrixForm::wmma)) return false;
        int epi_mode = 0;
        if constexpr (I4R == 0) {
            if (epilogue != nullptr && epilogue->q_gate != nullptr && !epilogue->i4r_inv &&
                (epilogue->xform_smooth_inv == nullptr ||
                 ((reinterpret_cast<uintptr_t>(epilogue->xform_smooth_inv) & 15u) == 0u))) {
                if (epilogue->out_xq != nullptr && epilogue->out_xs != nullptr &&
                    ((reinterpret_cast<uintptr_t>(epilogue->out_xq) & 3u) == 0u))
                    epi_mode = 2;
                else if (epilogue->out_f16 != nullptr && !epilogue->rot256 &&
                         epilogue->xform_smooth_inv == nullptr && epilogue->xform_sign == nullptr &&
                         epilogue->act_scale == 1.0f && !epilogue->zero_empty_scale)
                    epi_mode = 1;
            }
        }
        auto launch_epi = [&](auto qg_tag, const float* qp, const int32_t* idp, const int32_t* stp, int64_t c_stride,
                              float* ap, int64_t nq_pass, const uint8_t* mskp, const QsaAttnEpilogue* ep) {
            constexpr int QGC = decltype(qg_tag)::value;
            if constexpr (I4R == 0) {
                if (epi_mode == 2)
                    return launch_wmma<0, GH, QGC, 2>(queue, qp, pools, idp, stp, c_stride, nkv, ps, ap, nq_pass, mskp,
                                                      ep);
                if (epi_mode == 1)
                    return launch_wmma<0, GH, QGC, 1>(queue, qp, pools, idp, stp, c_stride, nkv, ps, ap, nq_pass, mskp,
                                                      ep);
            }
            return launch_wmma<I4R, GH, QGC, 0>(queue, qp, pools, idp, stp, c_stride, nkv, ps, ap, nq_pass, mskp,
                                                nullptr);
        };
        const int64_t ucap = (QG * cap + 3) & ~int64_t{3};
        const int64_t gmax = (QG > 1 && union_on && scratch != nullptr)
                                 ? (int64_t) (scratch_bytes / ((size_t) ucap * 5 + 4))
                                 : 0;
        if (QG > 1 && gmax >= 1 && slm >= wmma_local_bytes<GH, QG>()) {
            for (int64_t q0 = 0; q0 < n_q; q0 += gmax * QG) {
                const int64_t nq = std::min(gmax * QG, n_q - q0), groups = (nq + QG - 1) / QG;
                auto* uids = static_cast<int32_t*>(scratch);
                auto* ucount = uids + groups * ucap;
                auto* umasks = reinterpret_cast<uint8_t*>(ucount + groups);
                union_lists<QG, false>(queue, ids + q0 * cap, steps + q0 * kStepCount, cap, nq, uids, umasks, ucount,
                                       ucap);
                QsaAttnEpilogue sub_epi{};
                const QsaAttnEpilogue* pass_epi = nullptr;
                if (epi_mode != 0) {
                    sub_epi = *epilogue;
                    const int64_t head_off = q0 * nkv * GH;
                    const size_t gate_elem_b = epilogue->gate_bf16 ? sizeof(uint16_t) : sizeof(float);
                    sub_epi.q_gate =
                        static_cast<const uint8_t*>(epilogue->q_gate) + static_cast<size_t>(head_off) * 512u * gate_elem_b;
                    if (sub_epi.out_f16 != nullptr) sub_epi.out_f16 = epilogue->out_f16 + head_off * HD;
                    if (sub_epi.out_xq != nullptr) sub_epi.out_xq = epilogue->out_xq + head_off * HD;
                    if (sub_epi.out_xs != nullptr) sub_epi.out_xs = epilogue->out_xs + head_off * 2;
                    pass_epi = &sub_epi;
                }
                ev = launch_epi(std::integral_constant<int, QG>{}, q + q0 * nkv * GH * HD, uids, ucount, ucap,
                                attn ? (attn + q0 * nkv * GH * HD) : nullptr, nq, umasks, pass_epi);
            }
            if (epi_mode != 0 && epilogue->applied != nullptr) *epilogue->applied = true;
            return true;
        }
        if (slm < wmma_local_bytes<GH, 1>()) return false;
        ev = launch_epi(std::integral_constant<int, 1>{}, q, ids, steps, cap, attn, n_q, nullptr,
                        epi_mode != 0 ? epilogue : nullptr);
        if (epi_mode != 0 && epilogue->applied != nullptr) *epilogue->applied = true;
        return true;
    };

    sycl::event e;
    if constexpr (QG > 1) {
        if (ptx_gqa_union<GH, QG>(queue, q, pools, ids, steps, cap, nkv, ps, attn, n_q, scratch, scratch_bytes, e,
                                  epilogue)) {
            if (!stream) core::Runtime::get().wait(e, "flash_attn_select");
            return true;
        }
    }
    if (pools.k_i4r != nullptr) {
        if (!pools.v_i4r || !kv_i4r_bits_ok(pools.i4r_bits)) return false;
        if constexpr (GH >= 8) {
            if (ptx_on && imma_on && slm >= sizeof(pv3::Smem) && ptx_attn_built(queue)) {
                e = pools.i4r_bits == 6 ? launch_ptx3<6, GH, 0>(queue, q, pools, ids, steps, cap, nkv, ps, attn, n_q)
                                        : launch_ptx3<4, GH, 0>(queue, q, pools, ids, steps, cap, nkv, ps, attn, n_q);
                if (!stream) core::Runtime::get().wait(e, "flash_attn_select");
                return true;
            }
        }
        const bool ok = pools.i4r_bits == 6 ? run_wmma(std::integral_constant<int, 6>{}, e)
                                            : run_wmma(std::integral_constant<int, 4>{}, e);
        if (!ok) return false;
    } else if (pools.k_q != nullptr && pools.v_q4 == nullptr && pools.v_q != nullptr && pools.k_scale != nullptr &&
               pools.v_scale != nullptr) {
        if constexpr (GH >= 8) {
            if (ptx_on && imma_on && slm >= sizeof(pv3::Smem) && ptx_attn_built(queue)) {
                pv3::PtxEpiArgs ptx_epi{};
                const int epi_mode = ptx_epi_setup(epilogue, 0, ptx_epi);
                if (epi_mode == 0 && attn == nullptr) return false;
                if (epi_mode == 2)
                    e = launch_ptx3<0, GH, 2>(queue, q, pools, ids, steps, cap, nkv, ps, attn, n_q, ptx_epi);
                else if (epi_mode == 1)
                    e = launch_ptx3<0, GH, 1>(queue, q, pools, ids, steps, cap, nkv, ps, attn, n_q, ptx_epi);
                else
                    e = launch_ptx3<0, GH, 0>(queue, q, pools, ids, steps, cap, nkv, ps, attn, n_q);
                if (epi_mode != 0 && epilogue->applied != nullptr) *epilogue->applied = true;
                if (!stream) core::Runtime::get().wait(e, "flash_attn_select");
                return true;
            }
        }
        if (!run_wmma(std::integral_constant<int, 0>{}, e)) return false;
    } else {
        return false;
    }
    if (!stream) core::Runtime::get().wait(e, "flash_attn_select");
    return true;
}

template<int GH, int QG>
bool batch_gqa_xmx(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                   const QsaShapes& s, float* attn, int64_t n_q, void* scratch, size_t scratch_bytes, void* stream,
                   const QsaAttnEpilogue* epilogue = nullptr) {
    if (n_q <= 0) return true;
    auto& queue = core::Runtime::get().stream(stream);
    const auto dev = queue.get_device();
    const bool has_xmx16 = has_form(dev, MatrixForm::xmx_f16);
    if (!has_xmx16 && !xe::int8_dpas8(dev)) return false;
    if (s.head_dim != HD || s.n_head != (int64_t) GH * s.n_head_kv || cap <= 0 || !ids || !steps || !pools.page_table ||
        pools.k_tc != nullptr)
        return false;
    sycl::event e;
    if (esimd_gqa_union<GH, QG>(queue, q, pools, ids, steps, cap, s.n_head_kv, s.page_size, attn, n_q, scratch,
                                scratch_bytes, e, epilogue)) {
        if (!stream) core::Runtime::get().wait(e, "flash_attn_select");
        return true;
    }
    if (!has_xmx16) return false;
    // Single-query 8-row XMX regressed i6r on B70 (13.97 s vs 10.34 s scalar at 32K); keep i4r/i6r on the scalar
    // fallback when ESIMD union is unavailable, while keeping XMX single-query for FP16/Q4_0/INT8 (FP16: 8.20 s).
    if (pools.k_i4r != nullptr || pools.kv_s4) return false;
    return batch_xmx_single<GH>(q, pools, ids, steps, cap, s, attn, n_q, stream);
}

bool batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* attn, int64_t n_q, void* stream,
                           void* scratch = nullptr, size_t scratch_bytes = 0,
                           const QsaAttnEpilogue* epilogue = nullptr) {
    if (n_q <= 0) return true;
    if (pools.k_i4r != nullptr && pools.i4r_bits == 5) return false;
    // the matrix engines and the work-group's local memory (26 KiB, 34 KiB with Q4_0 K and V); without them the
    // caller keeps the FP32 kernel
    auto& queue = core::Runtime::get().stream(stream);
    const size_t slm = queue.get_device().get_info<sycl::info::device::local_mem_size>();
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !ids || !steps || !pools.page_table ||
        pools.k_tc != nullptr)
        return false;
    const bool q4_on = prompt_attn_q4_on();
    if (!has_form(queue.get_device(), MatrixForm::xmx_f16)) {
        const auto dev = queue.get_device();
        static const bool esimd_on = [] {
            const char* v = strata::env_get("PROMPT_ATTN_ESIMD");
            return v == nullptr || v[0] != '0';
        }();
        if (esimd_on) {
            const int64_t nkv = s.n_head_kv, ps = s.page_size;
            sycl::event e;
            if (pools.k_i4r != nullptr) {
                if (pools.v_i4r && kv_i4r_bits_ok(pools.i4r_bits) && xe::int8_dpas8(dev) &&
                    xe::prompt_attn_esimd(queue, q, pools, ids, steps, cap, nkv, ps, attn, n_q, e)) {
                    if (!stream) core::Runtime::get().wait(e, "flash_attn_select");
                    return true;
                }
            } else if (pools.k_q != nullptr) {
                if (pools.v_q4 == nullptr && pools.v_q && pools.k_scale && pools.v_scale && xe::int8_dpas8(dev) &&
                    xe::prompt_attn_esimd(queue, q, pools, ids, steps, cap, nkv, ps, attn, n_q, e)) {
                    if (!stream) core::Runtime::get().wait(e, "flash_attn_select");
                    return true;
                }
            } else if (pools.k_q4 == nullptr && pools.k_pool != nullptr && pools.v_pool != nullptr &&
                       xe::fp16_dpas8(dev) &&
                       xe::prompt_attn_esimd_fp16(queue, q, pools, ids, steps, cap, nkv, ps, attn, n_q, e)) {
                if (!stream) core::Runtime::get().wait(e, "flash_attn_select");
                return true;
            }
        }
        // the portable kernel: FP16, INT8, K8V4, Q4_0 and i4r/i6r pools
        static core::PerDevice<bool> per_device;
        const bool mma = per_device.get(queue.get_device(), [&queue, slm] {
            return xe::mma_shape_is(queue, 16, 16, 16, 32) && slm >= mma_local_bytes();
        });
        if (!mma) return false;
        static const bool ptx_on = [] {
            const char* v = strata::env_get("PROMPT_ATTN_PTX");
            return v == nullptr || v[0] != '0';
        }();
        // STRATA_PROMPT_ATTN_IMMA=0: INT8 K and V on NVIDIA from sm_80 on to PromptAttnPtx (FP16 products, A/B)
        static const bool imma_on = [] {
            const char* v = strata::env_get("PROMPT_ATTN_IMMA");
            return v == nullptr || v[0] != '0';
        }();
        // STRATA_PROMPT_ATTN_WMMA=0: INT8 K and V on RDNA3 and RDNA4 to PromptAttnMma (A/B)
        static const bool wmma_on = [] {
            const char* v = strata::env_get("PROMPT_ATTN_WMMA");
            return v == nullptr || v[0] != '0';
        }();
        const int64_t nkv = s.n_head_kv, ps = s.page_size;
        sycl::event e;
        if (pools.k_i4r != nullptr) {
            if (!pools.v_i4r || !kv_i4r_bits_ok(pools.i4r_bits)) return false;
            if (ptx_on && imma_on && n_q >= MIN_Q_I8 && slm >= sizeof(pv3::Smem) && ptx_attn_built(queue))
                e = pools.i4r_bits == 6
                        ? launch_ptx3<6, G, 0>(queue, q, pools, ids, steps, cap, nkv, ps, attn, n_q)
                        : launch_ptx3<4, G, 0>(queue, q, pools, ids, steps, cap, nkv, ps, attn, n_q);
            else if (wmma_on && n_q >= MIN_Q_I8 && has_form(queue.get_device(), MatrixForm::wmma) &&
                     slm >= wmma_local_bytes())
                e = pools.i4r_bits == 6 ? launch_wmma<6>(queue, q, pools, ids, steps, cap, nkv, ps, attn, n_q)
                                        : launch_wmma<4>(queue, q, pools, ids, steps, cap, nkv, ps, attn, n_q);
            else
                e = launch_mma<kI4r, kI4r>(queue, q, pools, ids, steps, cap, nkv, ps, attn, n_q);
        } else if (pools.k_q4 != nullptr) {
            if (!q4_on || !pools.v_q4) return false;
            e = launch_mma<kQ4, kQ4>(queue, q, pools, ids, steps, cap, nkv, ps, attn, n_q);
        } else if (pools.k_q != nullptr) {
            if (!pools.k_scale) return false;
            if (pools.v_q4 != nullptr)
                e = launch_mma<kI8, kQ4>(queue, q, pools, ids, steps, cap, nkv, ps, attn, n_q);
            else if (pools.v_q && pools.v_scale && ptx_on && imma_on && n_q >= MIN_Q_I8 && slm >= sizeof(pv3::Smem) &&
                     ptx_attn_built(queue)) {
                pv3::PtxEpiArgs ptx_epi{};
                const int epi_mode = ptx_epi_setup(epilogue, 0, ptx_epi);
                if (epi_mode == 0 && attn == nullptr) return false;
                if (epi_mode == 2)
                    e = launch_ptx3<0, G, 2>(queue, q, pools, ids, steps, cap, nkv, ps, attn, n_q, ptx_epi);
                else if (epi_mode == 1)
                    e = launch_ptx3<0, G, 1>(queue, q, pools, ids, steps, cap, nkv, ps, attn, n_q, ptx_epi);
                else
                    e = launch_ptx3<0, G, 0>(queue, q, pools, ids, steps, cap, nkv, ps, attn, n_q);
                if (epi_mode != 0 && epilogue->applied != nullptr) *epilogue->applied = true;
            } else if (pools.v_q && pools.v_scale && ptx_on && slm >= sizeof(pv2::Smem) && ptx_attn_built(queue))
                e = launch_ptx<PromptAttnPtx, pv2::Smem>(queue, q, pools, ids, steps, cap, nkv, ps, attn, n_q);
            else if (pools.v_q && pools.v_scale && wmma_on && n_q >= MIN_Q_I8 && has_form(queue.get_device(), MatrixForm::wmma) &&
                     slm >= wmma_local_bytes())
                e = launch_wmma<0>(queue, q, pools, ids, steps, cap, nkv, ps, attn, n_q);
            else if (pools.v_q && pools.v_scale)
                e = launch_mma<kI8, kI8>(queue, q, pools, ids, steps, cap, nkv, ps, attn, n_q);
            else
                return false;
        } else {
            if (!pools.k_pool || !pools.v_pool) return false;
            e = launch_mma<kF16, kF16>(queue, q, pools, ids, steps, cap, nkv, ps, attn, n_q);
        }
        if (!stream) core::Runtime::get().wait(e, "flash_attn_select");
        return true;
    }
    const int64_t nkv = s.n_head_kv, ps = s.page_size;
    sycl::event e;
    if (pools.k_i4r != nullptr) {
        if (!pools.v_i4r || !kv_i4r_bits_ok(pools.i4r_bits)) return false;
        static const bool esimd_on = [] {
            const char* v = strata::env_get("PROMPT_ATTN_ESIMD");
            return v == nullptr || v[0] != '0';
        }();
        static core::PerDevice<bool> dpas16;
        const bool d16 = dpas16.get(queue.get_device(), [&queue] { return xe::int8_dpas16(queue.get_device()); });
        if (esimd_on && d16 && n_q >= MIN_Q_I8 &&
            (esimd_union(queue, q, pools, ids, steps, cap, nkv, ps, attn, n_q, scratch, scratch_bytes, e) ||
             xe::prompt_attn_esimd(queue, q, pools, ids, steps, cap, nkv, ps, attn, n_q, e))) {
            if (!stream) core::Runtime::get().wait(e, "flash_attn_select");
            return true;
        }
        if (slm < local_bytes<kI4r, kI4r, CHUNK>()) return false;
        e = launch<kI4r, kI4r, CHUNK>(queue, q, pools, ids, steps, cap, nkv, ps, attn, n_q);
    } else if (pools.k_q4 != nullptr) {   // --kv q4_0
        if (!q4_on || !pools.v_q4 || slm < local_bytes<kQ4, kQ4, CHUNK>()) return false;
        e = launch<kQ4, kQ4, CHUNK>(queue, q, pools, ids, steps, cap, nkv, ps, attn, n_q);
    } else if (pools.k_q != nullptr) {
        // --kv k8v4 (INT8 K, Q4_0 V) stays on the FP32 kernel: this one ran it at 0.84x (B70, 32K cells, 2,048 queries;
        // Q4_0 V doubles the p' planes of each chunk)
        if (pools.v_q4 != nullptr) return false;
        if (!pools.v_q || !pools.k_scale || !pools.v_scale) return false;
        // Xe2's int8 DPAS (qsa_prompt_attn_esimd.cpp, upstream's Battlemage kernel), on by default; opt out with
        // XESTRATA_PROMPT_ATTN_ESIMD=0. 1.9x the XMX FP16 kernel below on a 32K prompt's attention (B70: 1,712 against
        // 3,202 ms); layer-0 max|d| = 4.29e-6 against FP32 (same accuracy band as XMX), mean KL vs upstream FP32
        // 0.01628 (below FP32's 0.01808; short-prompt shifts came from layer-1 MoE router boundary crossings).
        static const bool esimd_on = [] {
            const char* v = strata::env_get("PROMPT_ATTN_ESIMD");
            return v == nullptr || v[0] != '0';
        }();
        static core::PerDevice<bool> dpas16;
        const bool d16 = dpas16.get(queue.get_device(), [&queue] { return xe::int8_dpas16(queue.get_device()); });
        if (esimd_on && d16 && n_q >= MIN_Q_I8 && xe::prompt_attn_esimd(queue, q, pools, ids, steps, cap, nkv, ps, attn, n_q, e)) {
            if (!stream) core::Runtime::get().wait(e, "flash_attn_select");
            return true;
        }
        if (slm < local_bytes<kI8, kI8, CHUNK>()) return false;
        e = launch<kI8, kI8, CHUNK>(queue, q, pools, ids, steps, cap, nkv, ps, attn, n_q);
    } else {
        if (!pools.k_pool || !pools.v_pool || slm < local_bytes<kF16, kF16, CHUNK>()) return false;
        e = launch<kF16, kF16, CHUNK>(queue, q, pools, ids, steps, cap, nkv, ps, attn, n_q);
    }
    if (!stream) core::Runtime::get().wait(e, "flash_attn_select");
    return true;
}

bool run(const FlashAttnArgs& a, void* stream) {
    if (!a.out_f32 || a.q32 == nullptr || a.first != 0 || a.row_end != a.rows || a.out_ld != a.n_head * a.head_dim ||
        a.q_ld != a.n_head * a.head_dim)
        return false;
    QsaShapes s = qsa_real_shapes();
    s.n_head = a.n_head;
    s.n_head_kv = a.n_kv;
    s.head_dim = a.head_dim;
    s.page_size = a.page_size;
    return batch(a.q32, a.pools, a.sel_ids, a.sel_steps, a.sel_cap, s, static_cast<float*>(a.out), a.rows, stream);
}

}  // namespace sel

}  // namespace

int flash_attn_path(const void* sycl_device) { return path_of(*static_cast<const sycl::device*>(sycl_device)); }

int flash_attn_nsg_most(const void* sycl_device, int64_t head_dim) {
    const sycl::device& d = *static_cast<const sycl::device*>(sycl_device);
    const int p = path_of(d);
    return head_dim == 128 ? most_of<128>(d, p) : head_dim == 256 ? most_of<256>(d, p) : 0;
}

bool flash_attn(const FlashAttnArgs& a, void* stream, int nsg) {
    if (a.row_end <= a.first) return true;
    if (a.sel_ids != nullptr) return a.sel_steps != nullptr && a.sel_cap > 0 && sel::run(a, stream);
    if (a.n_kv <= 0 || a.n_head % a.n_kv != 0) return false;
    if (a.page_table != nullptr && a.page_size <= 0) return false;
    sycl::queue& q = core::Runtime::get().stream(stream);
    const int p = path_of(q.get_device());
    if (p < 0 || a.fma) return run_fma(q, a);
    if (a.pools_format >= 0 && (a.pools.page_table == nullptr || a.page_size <= 0 || (a.q32 == nullptr && a.q == nullptr))) {
        return false;
    }
    // the Q4_0 forms for heads of 256 only (the Hadamard rotation's width)
    if ((a.pools_format == kFmtQ4 || a.pools_format == kFmtK8V4) && a.head_dim != 256) return false;
    const int64_t M = a.row_end - a.first;
    const int skv_mode = decode_shared_kv_mode();
    if (nsg == 0 && M >= 1 && M <= 16 && skv_mode != 0 &&
        (skv_mode == 1 || a.pools_format < 0 || a.pools_format == kFmtF16) &&
        (a.q32 != nullptr || a.q != nullptr) && (a.head_dim == 128 || a.head_dim == 256)) {
        const bool ok = a.head_dim == 128 ? run_decode_split<128>(q, a, p) : run_decode_split<256>(q, a, p);
        if (ok) return true;
    }
    if (a.pools_format < 0 && a.page_table != nullptr && p != 3 && a.page_size % 64 != 0) return false;
    if (a.head_dim == 128) return run_path<128>(q, a, nsg, p);
    if (a.head_dim == 256) return run_path<256>(q, a, nsg, p);
    return false;
}

bool flash_attn_tuned(const FlashAttnArgs& a, void* stream) {
    sycl::queue& q = core::Runtime::get().stream(stream);
    const auto dev = q.get_device();
    const int most = flash_attn_nsg_most(&dev, a.head_dim);
    // The paged prompt's subgroup trial contributed to the 32K regression above. Keep its former most-count path.
    if (a.fma || a.sel_ids || a.page_table || a.pools_format >= 0 || most <= 1 || a.row_end - a.first < 2048)
        return flash_attn(a, stream);
    using Shape = std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t, int, bool, int64_t, int64_t>;
    static core::TimedCache<sycl::device, Shape, int> choices;
    const Shape shape{a.row_end - a.first, core::timed_key_class(a.keys), a.n_head, a.n_kv, a.head_dim,
                      a.pools_format, a.out_f32, a.n_causal != 0, a.window != 0};
    int nsg = choices.get(dev, shape).value_or(0);
    namespace sx = sycl::ext::oneapi::experimental;
    if (nsg == 0 && core::timing_depth == 0 && q.ext_oneapi_get_state() != sx::queue_state::recording) {
        const core::TuneCache cache(q);
        const auto key = core::tune_fields({a.head_dim, a.n_head, a.n_kv, a.pools_format, a.n_causal != 0,
                                           a.row_end - a.first, core::timed_key_class(a.keys), a.out_f32,
                                           a.window != 0, most});
        int64_t saved[1];
        if (const auto v = cache.get("attn.flash_nsg", key); v && core::parse_tune_fields(*v, saved) &&
            (saved[0] == most || saved[0] == most / 2 || (most >= 4 && saved[0] == most / 4))) {
            nsg = choices.put(dev, shape, (int) saved[0]);
            return flash_attn(a, stream, nsg);
        }
        // Settle the whole / tiled / FMA choice first, so every subgroup candidate uses the same form.
        if (!flash_attn(a, stream, most)) return false;
        q.wait_and_throw();
        std::vector<int> counts;
        std::vector<core::TimedCandidate> candidates;
        for (int n = most; n >= std::max(1, most / 4); n /= 2) {
            counts.push_back(n);
            candidates.push_back({[&, n] { return flash_attn(a, stream, n); }});
        }
        const auto measured = core::timed_choice(candidates, [&] { q.wait_and_throw(); });
        if (measured.pick < 0) return false;
        nsg = counts[(size_t) measured.pick];
        nsg = choices.put(dev, shape, nsg);
        cache.put("attn.flash_nsg", key, core::tune_fields({nsg}));
        cache.flush();
    }
    return flash_attn(a, stream, nsg);
}

bool qsa_s4_dpas_available(void* stream) {
    static const bool on = strata::env_auto("KV_I4R_S4_DPAS") != 0;
    if (!on) return false;
    auto& queue = core::Runtime::get().stream(stream);
    return xe::s4_dpas16(queue);
}

bool flash_attn_select(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                       const QsaShapes& s, float* attn, int64_t n_q, void* stream, void* scratch,
                       size_t scratch_bytes, const QsaAttnEpilogue* epilogue) {
    if (epilogue != nullptr && epilogue->applied != nullptr) *epilogue->applied = false;
    if (n_q <= 0) return true;
    // k5v4's per-subgroup scales and adaptive codebook are decoded by the values() path (qsa_decode_attn_batch), not
    // by the single-row-scale matrix-engine selection kernels; the prompt path unpacks k5v4 to INT8 pools for n >= 256.
    if (pools.k_i4r != nullptr && pools.i4r_bits == 5) return false;
    // STRATA_PROMPT_ATTN_SELECT=0: none of these kernels, the caller's FP32 one (qsa_decode_attn_batch; A/B and the
    // reference arm of the prompt attention's KL)
    static const bool select_on = [] {
        const char* v = strata::env_get("PROMPT_ATTN_SELECT");
        return v == nullptr || v[0] != '0';
    }();
    if (!select_on) return false;
    if (pools.k_i4r != nullptr && (pools.k_sink != nullptr || pools.v_sink != nullptr)) return false;
    if (s.n_head == 4 * s.n_head_kv)
        return sel::batch_gqa_xmx<4, 4>(q, pools, ids, steps, cap, s, attn, n_q, scratch, scratch_bytes, stream,
                                        epilogue) ||
               sel::batch_gqa_fast<4, 4>(q, pools, ids, steps, cap, s, attn, n_q, scratch, scratch_bytes, stream,
                                         epilogue) ||
               sel::batch_gqa<4, 4>(q, pools, ids, steps, cap, s, attn, n_q, scratch, scratch_bytes, stream);
    if (s.n_head == 6 * s.n_head_kv)
        return sel::batch_gqa_xmx<6, 2>(q, pools, ids, steps, cap, s, attn, n_q, scratch, scratch_bytes, stream,
                                        epilogue) ||
               sel::batch_gqa_fast<6, 2>(q, pools, ids, steps, cap, s, attn, n_q, scratch, scratch_bytes, stream,
                                         epilogue) ||
               sel::batch_gqa<6, 2>(q, pools, ids, steps, cap, s, attn, n_q, scratch, scratch_bytes, stream);
    if (s.n_head == 8 * s.n_head_kv)
        return sel::batch_gqa_xmx<8, 2>(q, pools, ids, steps, cap, s, attn, n_q, scratch, scratch_bytes, stream,
                                        epilogue) ||
               sel::batch_gqa_fast<8, 2>(q, pools, ids, steps, cap, s, attn, n_q, scratch, scratch_bytes, stream,
                                         epilogue) ||
               sel::batch_gqa<8, 2>(q, pools, ids, steps, cap, s, attn, n_q, scratch, scratch_bytes, stream);
    return sel::batch(q, pools, ids, steps, cap, s, attn, n_q, stream, scratch, scratch_bytes, epilogue);
}

}  // namespace strata::kernels
