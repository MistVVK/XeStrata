// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 ruc1j
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/kernels/xe/cvec.cpp - the Xe port of Strata's src/kernels/cuda/cvec.cu (see the header): the control vector, applied to the
// residual streams after a layer's FFN write, optionally folding in that pending write first.
//
// The tables are per engine device, as the CUDA build's: a layer split's stages each read their own GPU's (one set for
// all made the RTX 4070 read the B70's and time out at its first steered layer).  The gate is fused_gr's, with the
// precise exp.
#include "strata/kernels/cvec.hpp"
#include "xe_shuffle.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/runtime.hpp"
#define STRATA_DEVICE_ARCH_TAG_TU xe_cvec
#include "strata/kernels/device_arch_tag.hpp"

#include <array>
#include <stdexcept>
#include <string>

namespace strata::kernels {
namespace {

constexpr int THREADS = 256;
constexpr int MAXK = 16;   // register-buffered path up to n_embd = 4096; larger n_embd uses the 2-pass path
constexpr int WARP = 32;

Cvec g_cvec;
bool g_on_host = false;
struct DevTables { float* dir = nullptr; float* s = nullptr; int* on = nullptr; };
constexpr int kMaxDevices = 16;
std::array<DevTables, kMaxDevices> g_devs;
std::vector<float> g_dir_host, g_s_host;

// the current engine device's tables
DevTables& here() {
    const int d = core::current_device();
    if (d < 0 || d >= kMaxDevices) throw std::runtime_error("control vector: engine device " + std::to_string(d));
    return g_devs[(size_t) d];
}

void free_tables() {
    for (int d = 0; d < kMaxDevices; ++d) {
        DevTables& t = g_devs[(size_t) d];
        if (t.dir == nullptr && t.s == nullptr && t.on == nullptr) continue;
        auto& rt = core::Runtime::at(d);
        rt.free(t.dir);
        rt.free(t.s);
        rt.free(t.on);
        t = DevTables{};
    }
}

bool upload_here(std::string& err) {
    DevTables& t = here();
    if (t.dir != nullptr) return true;
    auto& rt = core::Runtime::get();
    const int flag = g_on_host ? 1 : 0;
    t.dir = sycl::malloc_device<float>(g_dir_host.size(), rt.device(), rt.context());
    t.s = sycl::malloc_device<float>(g_s_host.size(), rt.device(), rt.context());
    t.on = sycl::malloc_device<int>(1, rt.device(), rt.context());
    if (!t.dir || !t.s || !t.on) {
        err = "control vector: device allocation failed";
        rt.free(t.dir);
        rt.free(t.s);
        rt.free(t.on);
        t = DevTables{};
        return false;
    }
    auto& q = rt.compute();
    q.memcpy(t.dir, g_dir_host.data(), g_dir_host.size() * sizeof(float));
    q.memcpy(t.s, g_s_host.data(), g_s_host.size() * sizeof(float));
    q.memcpy(t.on, &flag, sizeof(int));
    rt.finish(q);
    return true;
}

// the fused hyper-connection read's gate (fused_gr), so a write done here is bitwise the one it would have folded
inline float sigmoidf_(float x) { return 1.0f / (1.0f + sycl::exp(-x)); }

// two-level work-group sum over THREADS (256) items with 32-wide sub-groups, broadcast through part[0]
template <int Dims>
inline float group_sum_(const sycl::nd_item<Dims>& it, const sycl::sub_group& sg, int tid, float val,
                        const sycl::local_accessor<float, 1>& part) {
    for (int o = WARP / 2; o > 0; o >>= 1) val += strata_shfl_xor(sg, val, o);
    if ((tid & (WARP - 1)) == 0) part[tid >> 5] = val;
    sycl::group_barrier(it.get_group());
    if (tid < WARP) {
        float p = tid < THREADS / WARP ? part[tid] : 0.0f;
        for (int o = WARP / 2; o > 0; o >>= 1) p += strata_shfl_xor(sg, p, o);
        if (tid == 0) part[0] = p;
    }
    sycl::group_barrier(it.get_group());
    return part[0];
}

template <bool Buffered, bool MultiRank>
sycl::event submit_cvec_apply(sycl::queue& q, float* R, int64_t slot, int64_t T, int64_t r_ld, const float* bo,
                              int64_t bo_ld, const float* inj, int64_t inj_ld, const float* dir, const float* s_l,
                              const int* on, int mode, int n, int hc, int wr, int rank) {
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> part(sycl::range<1>(THREADS / WARP), h);
        // one work-group per (stream, token): the pending write, then h . v over the stream, then the update
        h.parallel_for(sycl::nd_range<2>({(size_t) T, (size_t) hc * THREADS}, {1, THREADS}),
                       [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(WARP)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int c = (int) it.get_group(1);
            const int64_t t = (int64_t) it.get_group(0);
            const int tid = (int) it.get_local_id(1);
            float* r = R + t * r_ld + (int64_t) c * n;
            const float* s_slot = s_l + slot * rank;
            const float* v_slot = dir + slot * rank * n;
            const bool enabled = *on != 0;
            bool steer = false;
            if constexpr (!MultiRank) {
                steer = enabled && s_slot[0] != 0.0f;
            } else {
                if (enabled) {
                    for (int ri = 0; ri < rank; ++ri) {
                        if (s_slot[ri] != 0.0f) { steer = true; break; }
                    }
                }
            }
            if (!steer && !wr) return;
            const float w = wr ? 2.0f * sigmoidf_(inj[t * inj_ld + c] / (float) hc) : 0.0f;
            const float* b = wr ? bo + t * bo_ld : nullptr;
            if constexpr (!MultiRank) {
                const float sv = s_slot[0];
                const float* v = v_slot;
                if constexpr (Buffered) {
                    float x[MAXK];
                    float dot = 0.0f;
                    for (int k = 0; k < MAXK; ++k) {
                        const int d = tid + k * THREADS;
                        if (d < n) {
                            float xv = r[d];
                            if (wr) xv = sycl::fma(b[d], w, xv);
                            x[k] = xv;
                            if (steer && mode == 0) dot = sycl::fma(xv, v[d], dot);
                        }
                    }
                    if (steer && mode == 0) dot = group_sum_(it, sg, tid, dot, part) * sv;   // s (h . v)
                    for (int k = 0; k < MAXK; ++k) {
                        const int d = tid + k * THREADS;
                        if (d < n) {
                            float xv = x[k];
                            if (steer) xv = mode == 0 ? sycl::fma(-dot, v[d], xv) : xv + v[d];
                            r[d] = xv;
                        }
                    }
                } else {
                    // arbitrary n_embd (> THREADS * MAXK): avoid per-thread register arrays to prevent GRF spills
                    if (steer && mode == 0) {
                        float dot = 0.0f;
                        for (int d = tid; d < n; d += THREADS) {
                            float xv = r[d];
                            if (wr) {
                                xv = sycl::fma(b[d], w, xv);
                                r[d] = xv;
                            }
                            dot = sycl::fma(xv, v[d], dot);
                        }
                        dot = group_sum_(it, sg, tid, dot, part) * sv;   // s (h . v)
                        for (int d = tid; d < n; d += THREADS) r[d] = sycl::fma(-dot, v[d], r[d]);
                    } else {
                        for (int d = tid; d < n; d += THREADS) {
                            float xv = r[d];
                            if (wr) xv = sycl::fma(b[d], w, xv);
                            if (steer) xv += v[d];
                            r[d] = xv;
                        }
                    }
                }
            } else {
                if constexpr (Buffered) {
                    float x[MAXK];
                    for (int k = 0; k < MAXK; ++k) {
                        const int d = tid + k * THREADS;
                        if (d < n) {
                            float xv = r[d];
                            if (wr) xv = sycl::fma(b[d], w, xv);
                            x[k] = xv;
                        }
                    }
                    float dots[kCvecMaxRank];
                    if (steer && mode == 0) {
                        for (int ri = 0; ri < rank; ++ri) {
                            const float sv = s_slot[ri];
                            if (sv == 0.0f) { dots[ri] = 0.0f; continue; }
                            const float* vr = v_slot + (int64_t) ri * n;
                            float dot = 0.0f;
                            for (int k = 0; k < MAXK; ++k) {
                                const int d = tid + k * THREADS;
                                if (d < n) dot = sycl::fma(x[k], vr[d], dot);
                            }
                            dots[ri] = group_sum_(it, sg, tid, dot, part) * sv;
                        }
                    }
                    for (int k = 0; k < MAXK; ++k) {
                        const int d = tid + k * THREADS;
                        if (d < n) {
                            float xv = x[k];
                            if (steer) {
                                if (mode == 0) {
                                    for (int ri = 0; ri < rank; ++ri) {
                                        if (dots[ri] != 0.0f) xv = sycl::fma(-dots[ri], v_slot[(int64_t) ri * n + d], xv);
                                    }
                                } else {
                                    for (int ri = 0; ri < rank; ++ri) {
                                        if (s_slot[ri] != 0.0f) xv += v_slot[(int64_t) ri * n + d];
                                    }
                                }
                            }
                            r[d] = xv;
                        }
                    }
                } else {
                    if (wr) {
                        for (int d = tid; d < n; d += THREADS) r[d] = sycl::fma(b[d], w, r[d]);
                    }
                    if (steer && mode == 0) {
                        float dots[kCvecMaxRank];
                        for (int ri = 0; ri < rank; ++ri) {
                            const float sv = s_slot[ri];
                            if (sv == 0.0f) { dots[ri] = 0.0f; continue; }
                            const float* vr = v_slot + (int64_t) ri * n;
                            float dot = 0.0f;
                            for (int d = tid; d < n; d += THREADS) dot = sycl::fma(r[d], vr[d], dot);
                            dots[ri] = group_sum_(it, sg, tid, dot, part) * sv;
                        }
                        for (int d = tid; d < n; d += THREADS) {
                            float xv = r[d];
                            for (int ri = 0; ri < rank; ++ri) {
                                if (dots[ri] != 0.0f) xv = sycl::fma(-dots[ri], v_slot[(int64_t) ri * n + d], xv);
                            }
                            r[d] = xv;
                        }
                    } else if (steer) {
                        for (int d = tid; d < n; d += THREADS) {
                            float xv = r[d];
                            for (int ri = 0; ri < rank; ++ri) {
                                if (s_slot[ri] != 0.0f) xv += v_slot[(int64_t) ri * n + d];
                            }
                            r[d] = xv;
                        }
                    }
                }
            }
        });
    });
}

template <bool Buffered, bool MultiRank>
sycl::event submit_cvec_apply_block_out(sycl::queue& q, float* bo, int64_t slot, int64_t T, int64_t bo_ld,
                                        const float* dir, const float* s_l, const int* on, int n, int rank) {
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> part(sycl::range<1>(THREADS / WARP), h);
        // one work-group per token: bo[t] <- bo[t] - sum_r s_{slot,r} (bo[t] . v_{slot,r}) v_{slot,r}
        h.parallel_for(sycl::nd_range<1>((size_t) T * THREADS, THREADS),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int64_t t = (int64_t) it.get_group(0);
            const int tid = (int) it.get_local_id(0);
            if (*on == 0) return;   // uniform over the group: bitwise no-op when off
            const float* s_slot = s_l + slot * rank;
            const float* v_slot = dir + slot * rank * n;
            float* b = bo + t * bo_ld;
            if constexpr (!MultiRank) {
                const float sv = s_slot[0];
                if (sv == 0.0f) return;
                const float* v = v_slot;
                if constexpr (Buffered) {
                    float x[MAXK];
                    float dot = 0.0f;
                    for (int k = 0; k < MAXK; ++k) {
                        const int d = tid + k * THREADS;
                        if (d < n) {
                            const float xv = b[d];
                            x[k] = xv;
                            dot = sycl::fma(xv, v[d], dot);
                        }
                    }
                    dot = group_sum_(it, sg, tid, dot, part) * sv;   // s (bo . v)
                    for (int k = 0; k < MAXK; ++k) {
                        const int d = tid + k * THREADS;
                        if (d < n) b[d] = sycl::fma(-dot, v[d], x[k]);
                    }
                } else {
                    // arbitrary n_embd (> THREADS * MAXK): 2-pass without register arrays to prevent GRF spills
                    float dot = 0.0f;
                    for (int d = tid; d < n; d += THREADS) dot = sycl::fma(b[d], v[d], dot);
                    dot = group_sum_(it, sg, tid, dot, part) * sv;   // s (bo . v)
                    for (int d = tid; d < n; d += THREADS) b[d] = sycl::fma(-dot, v[d], b[d]);
                }
            } else {
                bool any = false;
                for (int ri = 0; ri < rank; ++ri) {
                    if (s_slot[ri] != 0.0f) { any = true; break; }
                }
                if (!any) return;
                float dots[kCvecMaxRank];
                if constexpr (Buffered) {
                    float x[MAXK];
                    for (int k = 0; k < MAXK; ++k) {
                        const int d = tid + k * THREADS;
                        if (d < n) x[k] = b[d];
                    }
                    for (int ri = 0; ri < rank; ++ri) {
                        const float sv = s_slot[ri];
                        if (sv == 0.0f) { dots[ri] = 0.0f; continue; }
                        const float* vr = v_slot + (int64_t) ri * n;
                        float dot = 0.0f;
                        for (int k = 0; k < MAXK; ++k) {
                            const int d = tid + k * THREADS;
                            if (d < n) dot = sycl::fma(x[k], vr[d], dot);
                        }
                        dots[ri] = group_sum_(it, sg, tid, dot, part) * sv;
                    }
                    for (int k = 0; k < MAXK; ++k) {
                        const int d = tid + k * THREADS;
                        if (d < n) {
                            float xv = x[k];
                            for (int ri = 0; ri < rank; ++ri) {
                                if (dots[ri] != 0.0f) xv = sycl::fma(-dots[ri], v_slot[(int64_t) ri * n + d], xv);
                            }
                            b[d] = xv;
                        }
                    }
                } else {
                    for (int ri = 0; ri < rank; ++ri) {
                        const float sv = s_slot[ri];
                        if (sv == 0.0f) { dots[ri] = 0.0f; continue; }
                        const float* vr = v_slot + (int64_t) ri * n;
                        float dot = 0.0f;
                        for (int d = tid; d < n; d += THREADS) dot = sycl::fma(b[d], vr[d], dot);
                        dots[ri] = group_sum_(it, sg, tid, dot, part) * sv;
                    }
                    for (int d = tid; d < n; d += THREADS) {
                        float xv = b[d];
                        for (int ri = 0; ri < rank; ++ri) {
                            if (dots[ri] != 0.0f) xv = sycl::fma(-dots[ri], v_slot[(int64_t) ri * n + d], xv);
                        }
                        b[d] = xv;
                    }
                }
            }
        });
    });
}

}  // namespace

const Cvec& cvec() { return g_cvec; }

CvecTables cvec_tables() {
    if (!g_cvec.loaded()) return {};
    const DevTables& t = here();
    if (t.dir == nullptr) throw std::runtime_error("cvec_tables: the control vector is not on this device (cvec_replicate)");
    return CvecTables{t.dir, t.s, t.on};
}

bool cvec_upload(const std::vector<float>& dir, const std::vector<float>& s, int mode, int first, int last,
                 int64_t n_embd, int64_t hc, std::string& err, int rank, int subblocks) {
    if (n_embd < 1) { err = "control vector: unsupported n_embd"; return false; }
    if (first < 0) { err = "control vector: negative first layer"; return false; }
    if (rank < 1 || rank > kCvecMaxRank) { err = "control vector: unsupported rank"; return false; }
    if (subblocks != 1 && subblocks != 2) { err = "control vector: unsupported subblocks"; return false; }
    const size_t stride = (size_t) rank * (size_t) subblocks;
    if (s.empty() || s.size() % stride != 0 || dir.size() != s.size() * (size_t) n_embd) {
        err = "control vector: bad table sizes";
        return false;
    }
    const size_t n_layers = s.size() / stride;
    const size_t n_slots = n_layers * (size_t) subblocks;
    free_tables();   // a new vector replaces the old one (free drains the queues first)
    g_dir_host = dir;
    g_s_host = s;
    g_on_host = true;
    if (core::Runtime::count() > 0) {
        if (!upload_here(err)) {
            g_cvec = Cvec{};
            return false;
        }
        const DevTables& t = here();
        g_cvec.dir = t.dir;
        g_cvec.s = t.s;
        g_cvec.on = t.on;
    } else {
        g_cvec.dir = nullptr;
        g_cvec.s = nullptr;
        g_cvec.on = nullptr;
    }
    g_cvec.host_dir = g_dir_host.data();
    g_cvec.host_s = g_s_host.data();
    g_cvec.mode = mode;
    g_cvec.first = first;
    g_cvec.last = last;
    g_cvec.rank = rank;
    g_cvec.subblocks = subblocks;
    g_cvec.n_embd = n_embd;
    g_cvec.hc = hc;
    g_cvec.steered.assign(n_layers, false);
    g_cvec.steered_sub.assign(n_slots, false);
    for (size_t sl = 0; sl < n_slots; ++sl) {
        bool any = false;
        for (int r = 0; r < rank; ++r) {
            if (s[sl * (size_t) rank + (size_t) r] != 0.0f) { any = true; break; }
        }
        g_cvec.steered_sub[sl] = any;
        if (any) g_cvec.steered[sl / (size_t) subblocks] = true;
    }
    return true;
}

bool cvec_replicate(std::string& err) { return !g_cvec.loaded() || upload_here(err); }

void cvec_set_enabled(bool on) {
    if (!g_cvec.loaded() || on == g_on_host) return;
    const int v = on ? 1 : 0;
    for (int d = 0; d < kMaxDevices; ++d) {   // every GPU that holds the tables
        if (g_devs[(size_t) d].on == nullptr) continue;
        auto& rt = core::Runtime::at(d);
        rt.finish();   // nothing in flight may still read the flag
        rt.wait(rt.compute().memcpy(g_devs[(size_t) d].on, &v, sizeof(int)), "cvec_set_enabled");
    }
    g_on_host = on;
}

bool cvec_enabled() { return g_cvec.loaded() && g_on_host; }

void cvec_apply(float* R, int64_t layer, int64_t T, int64_t r_ld, const float* bo, int64_t bo_ld, const float* inj,
                int64_t inj_ld, bool write, void* stream) {
    if (!g_cvec.loaded() || T < 1) return;
    const DevTables& t = here();
    if (t.dir == nullptr) throw std::runtime_error("cvec_apply: the control vector is not on this device (cvec_replicate)");
    auto& q = core::Runtime::get().stream(stream);
    const float* dir = t.dir;
    const float* s_l = t.s;
    const int* on = t.on;
    const int mode = g_cvec.mode, n = (int) g_cvec.n_embd, hc = (int) g_cvec.hc, wr = write ? 1 : 0;
    const int rank = g_cvec.rank;
    const int64_t slot = g_cvec.slot(layer, 0);
    const bool buf = n <= THREADS * MAXK;
    const sycl::event e = rank == 1
        ? (buf ? submit_cvec_apply<true, false>(q, R, slot, T, r_ld, bo, bo_ld, inj, inj_ld, dir, s_l, on, mode, n, hc, wr, 1)
               : submit_cvec_apply<false, false>(q, R, slot, T, r_ld, bo, bo_ld, inj, inj_ld, dir, s_l, on, mode, n, hc, wr, 1))
        : (buf ? submit_cvec_apply<true, true>(q, R, slot, T, r_ld, bo, bo_ld, inj, inj_ld, dir, s_l, on, mode, n, hc, wr, rank)
               : submit_cvec_apply<false, true>(q, R, slot, T, r_ld, bo, bo_ld, inj, inj_ld, dir, s_l, on, mode, n, hc, wr, rank));
    if (!stream) core::Runtime::get().wait(e, "cvec_apply");
}

void cvec_apply_block_out(float* bo, int64_t layer, int64_t T, int64_t bo_ld, void* stream, int subblock) {
    if (!g_cvec.loaded() || g_cvec.mode != 2 || T < 1) return;
    if (bo == nullptr) throw std::runtime_error("cvec_apply_block_out: null block_out");
    if (layer < 0 || layer >= (int64_t) g_cvec.steered.size())
        throw std::runtime_error("cvec_apply_block_out: layer out of range");
    if (subblock < 0 || subblock > 1)
        throw std::runtime_error("cvec_apply_block_out: subblock out of range");
    const CvecTables tb = cvec_tables();
    auto& q = core::Runtime::get().stream(stream);
    const float* dir = tb.dir;
    const float* s_l = tb.s;
    const int* on = tb.on;
    const int n = (int) g_cvec.n_embd;
    const int rank = g_cvec.rank;
    const int64_t slot = g_cvec.slot(layer, subblock);
    const bool buf = n <= THREADS * MAXK;
    const sycl::event e = rank == 1
        ? (buf ? submit_cvec_apply_block_out<true, false>(q, bo, slot, T, bo_ld, dir, s_l, on, n, 1)
               : submit_cvec_apply_block_out<false, false>(q, bo, slot, T, bo_ld, dir, s_l, on, n, 1))
        : (buf ? submit_cvec_apply_block_out<true, true>(q, bo, slot, T, bo_ld, dir, s_l, on, n, rank)
               : submit_cvec_apply_block_out<false, true>(q, bo, slot, T, bo_ld, dir, s_l, on, n, rank));
    if (!stream) core::Runtime::get().wait(e, "cvec_apply_block_out");
}

}  // namespace strata::kernels
