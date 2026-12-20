// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/kernels/xe/gdn.cpp - the gated delta-net's closing-norm gate setting (gdn.hpp).  The recurrence, its causal
// convolution and the norms around it are the native kernels (native_gdn.hpp, native_gdn_preprocess.hpp, fused_gdn.hpp).
#include "strata/kernels/gdn.hpp"
#include "strata/core/runtime.hpp"

#include <sycl/sycl.hpp>
#include <algorithm>
#include <atomic>

namespace strata::kernels {
namespace {

std::atomic<bool> silu_gate{false};
std::atomic<bool> grouped_heads{false};

}  // namespace

void gdn_set_silu_gate(bool silu) { silu_gate.store(silu); }
bool gdn_silu_gate() { return silu_gate.load(); }
void gdn_set_grouped_heads(bool grouped) { grouped_heads.store(grouped); }
bool gdn_grouped_heads() { return grouped_heads.load(); }

void tree_compact_rows(const TreeRowsCompactArgs& a, void* stream) {
    if (a.n_pairs <= 0 || a.mt <= 0) return;
    const int64_t s0 = (a.qkv_l != nullptr && a.h_l != nullptr) ? a.n_gdn * a.c_dim : 0;
    const int64_t s1 = (a.gate_l != nullptr && a.beta_l != nullptr) ? a.n_gdn * a.hv_dim : 0;
    const int64_t s2 = a.idx_raw_l != nullptr ? a.n_qsa * a.id_dim : 0;
    const int64_t s3 = a.r_buf != nullptr ? a.r_dim : 0;
    const int64_t s4 = a.tap_buf != nullptr ? a.tap_dim : 0;
    const int64_t s5 = a.hist_snap != nullptr ? a.hist_snap_dim : 0;
    const int64_t total = s0 + s1 + s2 + s3 + s4 + s5;
    if (total <= 0) return;
    constexpr size_t kWg = 256;
    const size_t n_global = ((size_t) total + kWg - 1) / kWg * kWg;
    sycl::queue& q = core::Runtime::get().stream(stream);
    sycl::event ev = q.parallel_for(sycl::nd_range<1>(n_global, kWg), [=](sycl::nd_item<1> it) {
        const int64_t gid = (int64_t) it.get_global_id(0);
        if (gid >= total) return;
        if (gid < s0) {
            const int64_t gi = gid / a.c_dim;
            const int64_t col = gid - gi * a.c_dim;
            const int64_t base = gi * a.mt * a.c_dim + col;
            for (int p = 0; p < a.n_pairs; ++p) {
                const int64_t d = base + (int64_t) a.dst[p] * a.c_dim;
                const int64_t s = base + (int64_t) a.src[p] * a.c_dim;
                a.qkv_l[d] = a.qkv_l[s];
                a.h_l[d] = a.h_l[s];
            }
        } else if (gid < s0 + s1) {
            const int64_t k = gid - s0;
            const int64_t gi = k / a.hv_dim;
            const int64_t col = k - gi * a.hv_dim;
            const int64_t base = gi * a.mt * a.hv_dim + col;
            for (int p = 0; p < a.n_pairs; ++p) {
                const int64_t d = base + (int64_t) a.dst[p] * a.hv_dim;
                const int64_t s = base + (int64_t) a.src[p] * a.hv_dim;
                a.gate_l[d] = a.gate_l[s];
                a.beta_l[d] = a.beta_l[s];
            }
        } else if (gid < s0 + s1 + s2) {
            const int64_t k = gid - (s0 + s1);
            const int64_t qi = k / a.id_dim;
            const int64_t col = k - qi * a.id_dim;
            const int64_t base = qi * a.mt * a.id_dim + col;
            for (int p = 0; p < a.n_pairs; ++p) {
                a.idx_raw_l[base + (int64_t) a.dst[p] * a.id_dim] = a.idx_raw_l[base + (int64_t) a.src[p] * a.id_dim];
            }
        } else if (gid < s0 + s1 + s2 + s3) {
            const int64_t col = gid - (s0 + s1 + s2);
            for (int p = 0; p < a.n_pairs; ++p) {
                a.r_buf[(int64_t) a.dst[p] * a.r_dim + col] = a.r_buf[(int64_t) a.src[p] * a.r_dim + col];
            }
        } else if (gid < s0 + s1 + s2 + s3 + s4) {
            const int64_t col = gid - (s0 + s1 + s2 + s3);
            for (int p = 0; p < a.n_pairs; ++p) {
                a.tap_buf[(int64_t) a.dst[p] * a.tap_dim + col] = a.tap_buf[(int64_t) a.src[p] * a.tap_dim + col];
            }
        } else {
            const int64_t col = gid - (s0 + s1 + s2 + s3 + s4);
            for (int p = 0; p < a.n_pairs; ++p) {
                a.hist_snap[(int64_t) a.dst[p] * a.hist_snap_dim + col] =
                    a.hist_snap[(int64_t) a.src[p] * a.hist_snap_dim + col];
            }
        }
    });
    if (stream == nullptr) ev.wait();
}

void tree_compact_kv_layers(const TreeKvCompactArgs& a, void* stream) {
    if (a.n_layers <= 0 || a.n_pairs <= 0 || a.n_planes <= 0 || a.n_head_kv <= 0 || a.page_size <= 0) return;
    uint32_t max_u16 = 0;
    for (int pl = 0; pl < a.n_planes; ++pl) max_u16 = std::max(max_u16, a.plane_u16[pl]);
    if (max_u16 == 0) return;
    const int64_t per_head = (int64_t) max_u16;
    const int64_t per_plane = a.n_head_kv * per_head;
    const int64_t per_layer = (int64_t) a.n_planes * per_plane;
    const int64_t total = (int64_t) a.n_layers * per_layer;
    constexpr size_t kWg = 256;
    const size_t n_global = ((size_t) total + kWg - 1) / kWg * kWg;
    sycl::queue& q = core::Runtime::get().stream(stream);
    sycl::event ev = q.parallel_for(sycl::nd_range<1>(n_global, kWg), [=](sycl::nd_item<1> it) {
        const int64_t gid = (int64_t) it.get_global_id(0);
        if (gid >= total) return;
        const int qi = (int) (gid / per_layer);
        int64_t rem = gid - (int64_t) qi * per_layer;
        const int pl = (int) (rem / per_plane);
        rem -= (int64_t) pl * per_plane;
        const int64_t h = rem / per_head;
        const int64_t w = rem - h * per_head;
        const int64_t cell_u16 = (int64_t) a.plane_u16[pl];
        if (w >= cell_u16) return;
        uint16_t* dbase = a.dev_planes[qi][pl];
        uint16_t* hbase = a.host_planes[qi][pl];
        if (dbase == nullptr && hbase == nullptr) return;
        const int32_t* pt = a.page_table[qi];
        for (int p = 0; p < a.n_pairs; ++p) {
            const int64_t sc = a.src_cell[p], dc = a.dst_cell[p];
            const int64_t sb = sc / a.page_size, si = sc - sb * a.page_size;
            const int64_t db = dc / a.page_size, di = dc - db * a.page_size;
            int64_t spg = sb, dpg = db;
            if (a.kv_mode == 1) {
                spg = pt != nullptr ? (int64_t) pt[sb] : -1;
                dpg = pt != nullptr ? (int64_t) pt[db] : -1;
            } else if (a.kv_mode == 2) {
                spg = sb % a.n_slots;
                dpg = db % a.n_slots;
            }
            const int64_t hsrc_off = ((sb * a.n_head_kv + h) * a.page_size + si) * cell_u16 + w;
            const int64_t hdst_off = ((db * a.n_head_kv + h) * a.page_size + di) * cell_u16 + w;
            uint16_t val = 0;
            bool have = false;
            if (dbase != nullptr && spg >= 0) {
                const int64_t src_off = ((spg * a.n_head_kv + h) * a.page_size + si) * cell_u16 + w;
                val = dbase[src_off];
                have = true;
            } else if (hbase != nullptr) {
                val = hbase[hsrc_off];
                have = true;
            }
            if (!have) continue;
            if (dbase != nullptr && dpg >= 0) {
                const int64_t dst_off = ((dpg * a.n_head_kv + h) * a.page_size + di) * cell_u16 + w;
                dbase[dst_off] = val;
            }
            if (hbase != nullptr) {
                hbase[hdst_off] = val;
            }
        }
    });
    if (stream == nullptr) ev.wait();
}

}  // namespace strata::kernels
