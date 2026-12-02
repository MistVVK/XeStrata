// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/kernels/xe/kv_q4.cpp - the Xe port of Strata's src/kernels/cuda/kv_q4.cu: Q4_0 KV storage after a 256-point Walsh-Hadamard
// rotation.  One sub-group of 32 per Q4_0 block or Hadamard row, as in the CUDA kernels.
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "hadamard_device.hpp"
#include "kv_q4_parts.hpp"
#include "strata/core/runtime.hpp"
#define STRATA_DEVICE_ARCH_TAG_TU xe_kv_q4
#include "strata/kernels/device_arch_tag.hpp"

#include <string>

namespace strata::kernels {
namespace {

constexpr int WARP = 32;

sycl::queue& queue_for(void* stream) {
    auto& queue = core::Runtime::get().stream(stream);
    return queue;
}
void finish(void* stream, const sycl::event& e, const char* what) {
    if (!stream) core::Runtime::get().wait(e, what);
}

template<int SG>
struct Fwht256SgKernel {
    static constexpr int N = 256;
    static constexpr int WG_ITEMS = 128;
    static constexpr int rows_per_group = WG_ITEMS / SG;
    static_assert(WG_ITEMS % SG == 0);
    const float* src;
    float* dst;
    int64_t n_rows;
    float scale;

    [[sycl::reqd_sub_group_size(xe::kHadamardReqSg<SG>)]]
    void operator()(sycl::nd_item<1> it) const {
        if constexpr (!xe::hadamard_sg_enabled<SG>()) {
            (void) it;
            return;
        } else {
            constexpr int el_w = N / SG;
            const sycl::sub_group sg = it.get_sub_group();
            const int64_t r = (int64_t) it.get_group(0) * rows_per_group + (int64_t) sg.get_group_linear_id();
            if (r >= n_rows) return;   // uniform across the row's sub-group
            const float* row_src = src + r * N;
            float* row_dst = dst + r * N;
            float reg[el_w];
            const int lane = (int) sg.get_local_linear_id();
#pragma unroll
            for (int i = 0; i < el_w; ++i) reg[i] = row_src[i * SG + lane] * scale;
            xe::hadamard_sub_group_block<N, SG>(sg, lane, reg);
#pragma unroll
            for (int i = 0; i < el_w; ++i) row_dst[i * SG + lane] = reg[i];
        }
    }
};

template<int SG>
sycl::event launch_fwht256_sg(sycl::queue& q, const float* src, float* dst, int64_t n_rows) {
    using K = Fwht256SgKernel<SG>;
    const size_t groups = (size_t) ((n_rows + K::rows_per_group - 1) / K::rows_per_group);
    // one dimension: a prompt's rows (tokens x heads) pass the 65,535 work-groups a GPU's first dimension takes
    return q.parallel_for(sycl::nd_range<1>(groups * (size_t) K::WG_ITEMS, (size_t) K::WG_ITEMS),
                          K{src, dst, n_rows, 1.0f / 16.0f});
}

sycl::event launch_fwht256_slm(sycl::queue& q, const float* src, float* dst, int64_t n_rows) {
    constexpr int N = 256;
    constexpr int WG = 128;
    const float scale = 1.0f / 16.0f;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> buf(sycl::range<1>(N), h);
        h.parallel_for(sycl::nd_range<1>((size_t) n_rows * WG, WG), [=](sycl::nd_item<1> it) {
            const int lid = (int) it.get_local_id(0);
            const int64_t r = (int64_t) it.get_group(0);
            const float* row_src = src + r * N;
            float* row_dst = dst + r * N;
            for (int i = lid; i < N; i += WG) buf[i] = row_src[i] * scale;
            xe::hadamard_block(&buf[0], N, lid, WG, it.get_group());
            sycl::group_barrier(it.get_group());
            for (int i = lid; i < N; i += WG) row_dst[i] = buf[i];
        });
    });
}

}  // namespace

void fwht256_cuda(const float* src, float* dst, int64_t n_rows, void* stream) {
    if (n_rows <= 0) return;
    sycl::queue& q = queue_for(stream);
    const int sg = xe::hadamard_sub_group_width(q.get_device(), 256);
    sycl::event e;
    if (sg == 16) e = launch_fwht256_sg<16>(q, src, dst, n_rows);
    else if (sg == 32) e = launch_fwht256_sg<32>(q, src, dst, n_rows);
    else if (sg == 64) e = launch_fwht256_sg<64>(q, src, dst, n_rows);
    else e = launch_fwht256_slm(q, src, dst, n_rows);
    finish(stream, e, "fwht256");
}

void kv_append_q4_steps(uint8_t* k_q4, uint8_t* v_q4, const int32_t* page_table, const int32_t* step,
                        int step_stride, int n_steps, const float* kcur, const float* vcur, const QsaShapes& s,
                        void* stream, const KvHostPools* host) {
    KvAppend a;
    a.step = step;
    a.step_stride = step_stride;
    a.k = kcur;
    a.v = vcur;
    a.n_tok = n_steps;
    a.k_q4 = k_q4;
    a.v_q4 = v_q4;
    a.page_table = page_table;
    a.host = host;
    kv_append_cells(a, s, stream);
}

void kv_append_q4_step(uint8_t* k_q4, uint8_t* v_q4, const int32_t* page_table, const int32_t* step,
                       const float* kcur, const float* vcur, const QsaShapes& s, void* stream,
                       const KvHostPools* host) {
    kv_append_q4_steps(k_q4, v_q4, page_table, step, 0, 1, kcur, vcur, s, stream, host);
}

void kv_append_q4(uint8_t* k_q4, uint8_t* v_q4, const int32_t* page_table, int64_t pos0, int64_t T, const float* K,
                  const float* V, const QsaShapes& s, void* stream, const KvHostPools* host, const KvHostPools* stage) {
    KvAppend a;
    a.pos0 = pos0;
    a.k = K;
    a.v = V;
    a.n_tok = T;
    a.k_q4 = k_q4;
    a.v_q4 = v_q4;
    a.page_table = page_table;
    a.host = host;
    a.stage = stage;
    kv_append_cells(a, s, stream);
}

void kv_gather_q4_step(const uint8_t* k_q4, const uint8_t* v_q4, const int32_t* page_table, const int32_t* ids,
                       const int32_t* step, int64_t max_ids, const QsaShapes& s, uint16_t* k_scratch,
                       uint16_t* v_scratch, void* stream) {
    if (max_ids <= 0) return;
    const int kv_heads = (int) s.n_head_kv, head_dim = (int) s.head_dim, page_size = (int) s.page_size;
    const int blocks_per_head = head_dim / QK4_0;
    const int64_t cap_blocks = max_ids * kv_heads * blocks_per_head;
    constexpr int rows_per_group = 4;
    const size_t groups = (size_t) ((cap_blocks + rows_per_group - 1) / rows_per_group);
    const int32_t* table = page_table;
    const auto e = queue_for(stream).parallel_for(sycl::nd_range<2>({groups * rows_per_group, WARP}, {rows_per_group, WARP}),
                                                  [=](sycl::nd_item<2> it) {
        const long long n_ids = (long long) step[kStepWidth];
        const int bytes_per_head = blocks_per_head * (int) sizeof(block_q4_0);    // 144
        const long long total_blocks = n_ids * kv_heads * blocks_per_head;
        const long long blk_idx = (long long) it.get_global_id(0);
        if (blk_idx >= total_blocks) return;
        const int t = (int) it.get_local_id(1);
        const long long id = blk_idx / ((long long) kv_heads * blocks_per_head);
        const int rem = (int) (blk_idx % ((long long) kv_heads * blocks_per_head));
        const int h = rem / blocks_per_head;
        const int b = rem % blocks_per_head;
        const int cell = ids[id];
        const long long page = (long long) table[cell / page_size];
        const long long row = (page * kv_heads + h) * page_size + (cell % page_size);
        const block_q4_0* k_blk = reinterpret_cast<const block_q4_0*>(k_q4 + row * bytes_per_head) + b;
        const block_q4_0* v_blk = reinterpret_cast<const block_q4_0*>(v_q4 + row * bytes_per_head) + b;
        const float kd = f32_from_f16(k_blk->d);
        const float vd = f32_from_f16(v_blk->d);
        const int j = t < 16 ? t : (t - 16);
        const uint8_t k_byte = k_blk->qs[j];
        const uint8_t v_byte = v_blk->qs[j];
        const int kq = (t < 16) ? ((k_byte & 0x0F) - 8) : ((k_byte >> 4) - 8);
        const int vq = (t < 16) ? ((v_byte & 0x0F) - 8) : ((v_byte >> 4) - 8);
        const long long dst_offset = ((id * kv_heads + h) * head_dim) + (b * QK4_0 + t);
        k_scratch[dst_offset] = f16_from_f32((float) kq * kd);
        v_scratch[dst_offset] = f16_from_f32((float) vq * vd);
    });
    finish(stream, e, "kv_gather_q4");
}

}  // namespace strata::kernels
