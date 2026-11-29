// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// Four-query selected attention: compare the union's IDs and masks exactly, and every output against FP64
// across FP16, INT8 and Q4_0 pools on Intel XMX, AMD WMMA and NVIDIA MMA devices.
#include "strata/kernels/flash_attn.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/matrix_report.hpp"
#include "xe/mma_gemm.hpp"
#include "parity_device.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace k = strata::kernels;
namespace par = strata::parity;

namespace {

void to_q8(const std::vector<float>& x, std::vector<int8_t>& codes, std::vector<uint16_t>& scales,
           std::vector<double>& deq) {
    codes.assign(x.size(), 0);
    scales.assign(x.size() / 64, 0);
    deq.assign(x.size(), 0.0);
    for (size_t g = 0; g < x.size() / 64; ++g) {
        float amax = 0.f;
        for (size_t i = 0; i < 64; ++i) amax = std::max(amax, std::fabs(x[g * 64 + i]));
        scales[g] = k::f16_from_f32(amax / 127.0f);
        const float sf = k::f32_from_f16(scales[g]);
        for (size_t i = 0; i < 64; ++i) {
            const int q = sf > 0.f ? std::clamp((int) std::nearbyint(x[g * 64 + i] / sf), -127, 127) : 0;
            codes[g * 64 + i] = (int8_t) q;
            deq[g * 64 + i] = (double) q * sf;
        }
    }
}

void to_q4(const std::vector<float>& x, std::vector<uint8_t>& q4, std::vector<double>& deq) {
    const size_t nb = x.size() / k::QK4_0;
    q4.assign(nb * sizeof(k::block_q4_0), 0);
    deq.assign(x.size(), 0.0);
    for (size_t b = 0; b < nb; ++b) {
        const float* v = x.data() + b * k::QK4_0;
        float amax = 0.f, mval = 0.f;
        for (int j = 0; j < k::QK4_0; ++j)
            if (std::fabs(v[j]) > amax) { amax = std::fabs(v[j]); mval = v[j]; }
        const uint16_t d16 = k::f16_from_f32(mval / -8.0f);
        const float d = k::f32_from_f16(d16), id = d != 0.f ? 1.0f / d : 0.f;
        k::block_q4_0 blk{};
        blk.d = d16;
        for (int j = 0; j < k::QK4_0; ++j) {
            const int q = std::min(15, (int) (v[j] * id + 8.5f));
            if (j < 16) blk.qs[j] = (uint8_t) (blk.qs[j] | q);
            else blk.qs[j - 16] = (uint8_t) (blk.qs[j - 16] | (q << 4));
            deq[b * k::QK4_0 + (size_t) j] = (double) (q - 8) * d;
        }
        std::memcpy(q4.data() + b * sizeof(k::block_q4_0), &blk, sizeof(blk));
    }
}

}  // namespace

int main() {
    auto& queue = strata::core::Runtime::get().compute();
    // batch_gqa4's local allocation: mma_local_bytes() / XMX local_bytes() plus the 16 masks (see flash_attn.cpp).
    constexpr size_t local_bytes = 35000;
    const bool xmx = k::has_form(queue.get_device(), k::MatrixForm::xmx_f16);
    const bool mma = !xmx && k::xe::mma_shape_is(queue, 16, 16, 16, 32);
    if ((!xmx && !mma) || queue.get_device().get_info<sycl::info::device::local_mem_size>() < local_bytes) {
        std::printf("SKIP: four-query attention needs Intel XMX or the portable 16x16x16/subgroup-32 FP16 path\n");
        return 77;
    }
    constexpr int64_t nq = 7, cap = 300, cells = 512, groups = (nq + 3) / 4, ucap = 4 * cap;
    k::QsaShapes s = k::qsa_real_shapes();
    s.n_head = 16; s.n_head_kv = 4; s.head_dim = 256; s.page_size = 4;
    const int64_t nh = s.n_head, nkv = s.n_head_kv, hd = s.head_dim, ps = s.page_size;
    const int64_t pages = cells / ps, rows = pages * nkv * ps;
    std::mt19937 rng(917);  // NOLINT(bugprone-random-generator-seed): a fixed seed keeps the parity inputs reproducible
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> kf((size_t) (rows * hd)), vf(kf.size());
    for (auto& x : kf) x = nd(rng) * 1.5f;
    for (auto& x : vf) x = nd(rng);
    std::vector<uint16_t> kh(kf.size()), vh(vf.size());
    std::vector<double> kd_f16(kf.size()), vd_f16(vf.size());
    for (size_t i = 0; i < kf.size(); ++i) {
        kh[i] = k::f16_from_f32(kf[i]);
        vh[i] = k::f16_from_f32(vf[i]);
        kd_f16[i] = k::f32_from_f16(kh[i]);
        vd_f16[i] = k::f32_from_f16(vh[i]);
    }
    std::vector<int8_t> kq, vq;
    std::vector<uint16_t> ksc, vsc;
    std::vector<double> kd_i8, vd_i8;
    to_q8(kf, kq, ksc, kd_i8);
    to_q8(vf, vq, vsc, vd_i8);
    std::vector<uint8_t> k4, v4;
    std::vector<double> kd_q4, vd_q4;
    to_q4(kf, k4, kd_q4);
    to_q4(vf, v4, vd_q4);

    std::vector<int32_t> table((size_t) pages);
    for (int64_t i = 0; i < pages; ++i) table[(size_t) i] = (int32_t) i;
    std::shuffle(table.begin(), table.end(), rng);
    std::vector<float> q((size_t) (nq * nh * hd));
    for (auto& x : q) x = nd(rng) * 2.f;

    // Sorted, overlapping and distinct selections, including a 300-entry list (scan crosses 256 lanes),
    // one-cell selection, partial chunks and a final group with only three queries.
    std::vector<std::vector<int32_t>> lists((size_t) nq);
    for (int c = 0; c < cells; ++c) {
        if (c < 300) lists[0].push_back(c);
        if (c % 2 == 0) lists[1].push_back(c);
        if (c % 3 == 0) lists[2].push_back(c);
        if (c >= 150 && c < 450) lists[3].push_back(c);
        if (c == 511) lists[4].push_back(c);
        if (c >= 80 && c < 111) lists[5].push_back(c);
        if (c >= 96 && c < 353) lists[6].push_back(c);
    }
    std::vector<int32_t> ids((size_t) (nq * cap), -1), steps((size_t) (nq * k::kStepCount), 0);
    for (int64_t i = 0; i < nq; ++i) {
        std::copy(lists[(size_t) i].begin(), lists[(size_t) i].end(), ids.begin() + i * cap);
        steps[(size_t) (i * k::kStepCount + k::kStepWidth)] = (int32_t) lists[(size_t) i].size();
    }
    par::Device dev;
    const int32_t* dtbl = dev.upload(table);
    const float* dq = dev.upload(q);
    const int32_t* di = dev.upload(ids);
    const int32_t* ds = dev.upload(steps);
    float* out = dev.alloc<float>(q.size());
    const size_t scratch_bytes = (size_t) (groups * ucap * 5 + groups * 4);
    uint8_t* scratch = dev.alloc<uint8_t>(scratch_bytes);

    auto check_fmt = [&](const char* label, const k::QsaAttnPools& pools, const std::vector<double>& kd,
                         const std::vector<double>& vd, bool check_union) -> int {
        if (check_union && k::flash_attn_select(dq, pools, di, ds, cap, s, out, nq, nullptr, scratch, scratch_bytes - 1)) {
            std::fprintf(stderr, "FAIL (%s): undersized scratch accepted\n", label);
            return 1;
        }
        if (!k::flash_attn_select(dq, pools, di, ds, cap, s, out, nq, nullptr, scratch, scratch_bytes)) {
            std::fprintf(stderr, "FAIL (%s): supported device rejected\n", label);
            return 1;
        }
        int bad = 0;
        int union_bad = 0;
        if (check_union) {
            std::vector<int32_t> uids((size_t) (groups * ucap)), counts((size_t) groups);
            std::vector<uint8_t> masks((size_t) (groups * ucap));
            par::copy_out(uids.data(), reinterpret_cast<int32_t*>(scratch), uids.size());
            par::copy_out(counts.data(), reinterpret_cast<int32_t*>(scratch) + groups * ucap, counts.size());
            par::copy_out(masks.data(), scratch + groups * ucap * 4 + groups * 4, masks.size());
            for (int64_t g = 0; g < groups; ++g) {
                int64_t at = 0;
                for (int c = 0; c < cells; ++c) {
                    uint8_t bits = 0;
                    for (int j = 0; j < 4 && g * 4 + j < nq; ++j) {
                        const auto& list = lists[(size_t) (g * 4 + j)];
                        if (std::binary_search(list.begin(), list.end(), c)) bits |= (uint8_t) (1u << j);
                    }
                    if (!bits) continue;
                    const size_t index = (size_t) (g * ucap + at++);
                    if (uids[index] != c || masks[index] != bits) ++bad;
                }
                if (counts[(size_t) g] != at) ++bad;
            }
            union_bad = bad;
        }
        std::vector<float> got(q.size());
        par::copy_out(got.data(), out, got.size());
        double err = 0, scale = 0;
        for (int64_t i = 0; i < nq; ++i)
            for (int64_t h = 0; h < nh; ++h) {
                const auto& list = lists[(size_t) i];
                std::vector<double> scores(list.size());
                double mx = -std::numeric_limits<double>::infinity();
                for (size_t c = 0; c < list.size(); ++c) {
                    const int64_t cell = list[c],
                                  row = ((int64_t) table[(size_t) (cell / ps)] * nkv + h / 4) * ps + cell % ps;
                    double dot = 0;
                    for (int64_t d = 0; d < hd; ++d)
                        dot += (double) q[(size_t) ((i * nh + h) * hd + d)] * kd[(size_t) (row * hd + d)];
                    scores[c] = dot / std::sqrt((double) hd);
                    mx = std::max(mx, scores[c]);
                }
                double sum = 0;
                for (double& v : scores) { v = std::exp(v - mx); sum += v; }
                for (int64_t d = 0; d < hd; ++d) {
                    double ref = 0;
                    for (size_t c = 0; c < list.size(); ++c) {
                        const int64_t cell = list[c],
                                      row = ((int64_t) table[(size_t) (cell / ps)] * nkv + h / 4) * ps + cell % ps;
                        ref += scores[c] * vd[(size_t) (row * hd + d)];
                    }
                    ref /= sum;
                    const float actual = got[(size_t) ((i * nh + h) * hd + d)];
                    if (!std::isfinite(actual)) ++bad;
                    else err = std::max(err, std::fabs((double) actual - ref));
                    scale = std::max(scale, std::fabs(ref));
                }
            }
        if (err > 1e-4 * scale) ++bad;
        std::printf("qsa_gqa4_attn [%s]: union failures %d; FP64 error %.3e, scale %.3e; total failures %d (%s)\n",
                    label, union_bad, err, scale, bad, bad ? "FAIL" : "PASS");
        return bad;
    };

    int total_bad = 0;
    {
        k::QsaAttnPools p;
        p.k_pool = dev.upload(kh); p.v_pool = dev.upload(vh); p.page_table = dtbl;
        total_bad += check_fmt("fp16", p, kd_f16, vd_f16, true);
    }
    {
        k::QsaAttnPools p;
        p.k_q = dev.upload(kq); p.v_q = dev.upload(vq);
        p.k_scale = dev.upload(ksc); p.v_scale = dev.upload(vsc);
        p.page_table = dtbl;
        total_bad += check_fmt("int8", p, kd_i8, vd_i8, false);
    }
    {
        k::QsaAttnPools p;
        p.k_q4 = dev.upload(k4); p.v_q4 = dev.upload(v4); p.page_table = dtbl;
        total_bad += check_fmt("q4_0", p, kd_q4, vd_q4, false);
    }
    return total_bad ? 1 : 0;
}
