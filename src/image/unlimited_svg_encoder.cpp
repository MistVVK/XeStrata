// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/image/unlimited_svg_encoder.cpp - see include/strata/image/unlimited_svg_encoder.hpp.
#include "strata/image/unlimited_svg_encoder.hpp"

#include "strata/artifact/safetensors_dir.hpp"
#include "strata/core/device.hpp"
#include "strata/core/gpu.hpp"
#include "strata/core/runtime.hpp"
#include "strata/image/gpu_buf.hpp"
#include "strata/image/image_vit.hpp"
#include "strata/image/qi_kernels.hpp"
#include "strata/image/qi_sdpa_ex.hpp"
#include "strata/kernels/bf16_to_f16.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/image_attn.hpp"
#include "strata/prefill/gemm.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace strata::image {

namespace gpu = strata::gpu;
using Clock = std::chrono::steady_clock;
using strata::kernels::f16_from_f32;
using strata::kernels::f32_from_f16;

namespace {

constexpr const char* kWhat = "image engine (Unlimited-SVG DeepEncoder)";
constexpr int64_t kImgSize = 2048;
constexpr int64_t kSamGrid = 128;       // 2048 / 16
constexpr int64_t kSamTokens = 16384;   // 128 * 128
constexpr int64_t kSamDim = 768;
constexpr int64_t kSamHeads = 12;
constexpr int64_t kSamHeadDim = 64;
constexpr int64_t kSamMlpDim = 3072;
constexpr int64_t kSamWin = 14;
constexpr int64_t kSamWinGrid = 10;     // ceil(128 / 14) = 10 (140 / 14)
constexpr int64_t kSamWinCount = 100;   // 10 * 10
constexpr int64_t kSamWinTokens = 196;  // 14 * 14
constexpr int64_t kClipTokens = 1025;   // 1 CLS + 32 * 32
constexpr int64_t kClipDim = 1024;
constexpr int64_t kClipHeads = 16;
constexpr int64_t kClipMlpDim = 4096;
constexpr int64_t kProjDim = 1280;
constexpr size_t kStageBytes = 16u << 20;   // 16 MiB pinned DMA staging buffer
constexpr uint64_t kBulkMinFreeBytes = 8ull << 30;
constexpr uint64_t kBulkMinMaxAllocBytes = 700ull << 20;

double seconds_since(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

inline size_t align256(size_t n) { return (n + 255u) & ~size_t{255u}; }

// Fast GPU L2 norm: reduces into 256 partial sums on device and copies 1 KiB to host.
double vec_l2_gpu(const float* d, int64_t n, void* s) {
    if (n <= 0) return 0.0;
    constexpr size_t kWg = 256;
    constexpr size_t kGroups = 256;
    float* part = nullptr;
    if (!gpu::alloc_device(reinterpret_cast<void**>(&part), kGroups * sizeof(float))) return 0.0;
    q_of(s).parallel_for(
        sycl::nd_range<1>(kGroups * kWg, kWg),
        [=](sycl::nd_item<1> it) {
            float acc = 0.0f;
            const int64_t stride = static_cast<int64_t>(kGroups * kWg);
            for (int64_t i = static_cast<int64_t>(it.get_global_id(0)); i < n; i += stride) {
                const float v = d[i];
                acc = sycl::fma(v, v, acc);
            }
            const float sum = sycl::reduce_over_group(it.get_group(), acc, sycl::plus<float>());
            if (it.get_local_id(0) == 0) part[it.get_group(0)] = sum;
        });
    gpu::stream_sync(s);
    float h[kGroups];
    const bool ok = gpu::copy(h, part, sizeof(h));
    gpu::free(part);
    if (!ok) return 0.0;
    double total = 0.0;
    for (size_t i = 0; i < kGroups; ++i) total += static_cast<double>(h[i]);
    return std::sqrt(total);
}

// Keys cubic filter (a = -0.5, matching Pillow BICUBIC and PyTorch F.interpolate(bicubic, antialias=True)).
inline double cubic_w(double x) {
    const double t = std::abs(x);
    if (t < 1.0) return ((1.5 * t - 2.5) * t * t) + 1.0;
    if (t < 2.0) return ((-0.5 * t + 2.5) * t - 4.0) * t + 2.0;
    return 0.0;
}

struct BicubicTable1D {
    std::vector<int32_t> tap_off;
    std::vector<int32_t> tap_cnt;
    std::vector<int32_t> tap_k;
    std::vector<float> tap_w;
};

BicubicTable1D build_bicubic_table_1d(int64_t sn, int64_t dn) {
    BicubicTable1D tb;
    tb.tap_off.resize(static_cast<size_t>(dn));
    tb.tap_cnt.resize(static_cast<size_t>(dn));
    const double scale = static_cast<double>(sn) / static_cast<double>(dn);
    const double support = 2.0 * std::max(scale, 1.0);
    const double invscale = 1.0 / std::max(scale, 1.0);
    for (int64_t j = 0; j < dn; ++j) {
        const double center = (static_cast<double>(j) + 0.5) * scale;
        const int64_t xmin = std::max<int64_t>(0, static_cast<int64_t>(std::floor(center - support + 0.5)));
        const int64_t xmax = std::min<int64_t>(sn, static_cast<int64_t>(std::floor(center + support + 0.5)));
        tb.tap_off[static_cast<size_t>(j)] = static_cast<int32_t>(tb.tap_k.size());
        double sum = 0.0;
        const size_t first = tb.tap_w.size();
        for (int64_t k = xmin; k < xmax; ++k) {
            const double w = cubic_w((static_cast<double>(k) + 0.5 - center) * invscale);
            tb.tap_k.push_back(static_cast<int32_t>(k));
            tb.tap_w.push_back(static_cast<float>(w));
            sum += w;
        }
        tb.tap_cnt[static_cast<size_t>(j)] = static_cast<int32_t>(tb.tap_k.size() - first);
        if (sum != 0.0) {
            const float inv = static_cast<float>(1.0 / sum);
            for (size_t idx = first; idx < tb.tap_w.size(); ++idx) tb.tap_w[idx] *= inv;
        }
    }
    return tb;
}

// 1D linear interpolation matching PyTorch F.interpolate(mode="linear", align_corners=False) on [sn, C] -> [dn, C].
std::vector<float> linear_1d_f32(const float* src, int64_t sn, int64_t dn, int64_t C) {
    std::vector<float> dst(static_cast<size_t>(dn * C));
    const double scale = static_cast<double>(sn) / static_cast<double>(dn);
    for (int64_t j = 0; j < dn; ++j) {
        double x = (static_cast<double>(j) + 0.5) * scale - 0.5;
        if (x < 0.0) x = 0.0;
        if (x > static_cast<double>(sn - 1)) x = static_cast<double>(sn - 1);
        const int64_t i0 = static_cast<int64_t>(std::floor(x));
        const int64_t i1 = std::min(i0 + 1, sn - 1);
        const float w1 = static_cast<float>(x - static_cast<double>(i0));
        const float w0 = 1.0f - w1;
        const float* p0 = src + i0 * C;
        const float* p1 = src + i1 * C;
        float* d = dst.data() + j * C;
        for (int64_t c = 0; c < C; ++c) d[c] = w0 * p0[c] + w1 * p1[c];
    }
    return dst;
}

// Convert a small host TensorView (1D/small vector) to FP32 on CPU.
std::vector<float> view_to_f32(const artifact::TensorView& v) {
    const auto n = static_cast<size_t>(v.elements());
    std::vector<float> out(n);
    if (v.dtype == "F32") {
        std::memcpy(out.data(), v.data, n * sizeof(float));
    } else if (v.dtype == "BF16") {
        const auto* src = reinterpret_cast<const uint16_t*>(v.data);
        for (size_t i = 0; i < n; ++i) {
            const uint32_t u = static_cast<uint32_t>(src[i]) << 16;
            std::memcpy(&out[i], &u, 4);
        }
    } else if (v.dtype == "F16") {
        const auto* src = reinterpret_cast<const uint16_t*>(v.data);
        for (size_t i = 0; i < n; ++i) out[i] = f32_from_f16(src[i]);
    } else {
        throw std::runtime_error(std::string(kWhat) + ": unsupported dtype " + v.dtype + " for " + v.name);
    }
    return out;
}

// Reusable pinned host staging buffer for safe & fast H2D DMA from mmap (also safe on i915 UHD 770).
class StagingUploader {
public:
    StagingUploader() {
        if (gpu::alloc_host(&pinned_, kStageBytes)) {
            buf_ = static_cast<uint8_t*>(pinned_);
            cap_ = kStageBytes;
        } else {
            pinned_ = nullptr;
            fallback_.resize(kStageBytes);
            buf_ = fallback_.data();
            cap_ = fallback_.size();
        }
    }
    ~StagingUploader() {
        if (pinned_ != nullptr) {
            gpu::free(pinned_);
            pinned_ = nullptr;
        }
    }
    StagingUploader(const StagingUploader&) = delete;
    StagingUploader& operator=(const StagingUploader&) = delete;

    void copy_to_device(void* dst_dev, const uint8_t* src, size_t bytes) {
        size_t off = 0;
        while (off < bytes) {
            const size_t chunk = std::min(cap_, bytes - off);
            std::memcpy(buf_, src + off, chunk);
            if (!gpu::copy(static_cast<uint8_t*>(dst_dev) + off, buf_, chunk))
                throw std::runtime_error(std::string(kWhat) + ": staged H2D copy failed: " + gpu::last_error());
            off += chunk;
        }
    }

    uint8_t* data() { return buf_; }
    size_t capacity() const { return cap_; }

private:
    void* pinned_ = nullptr;
    std::vector<uint8_t> fallback_;
    uint8_t* buf_ = nullptr;
    size_t cap_ = 0;
};

// RAII pool of device allocations for one sub-stage.
struct DevScope {
    void* s = nullptr;
    std::vector<void*> ptrs;
    explicit DevScope(void* stream) : s(stream) {}
    ~DevScope() { release(); }
    DevScope(const DevScope&) = delete;
    DevScope& operator=(const DevScope&) = delete;

    void release() {
        if (!ptrs.empty()) {
            if (s != nullptr) gpu::stream_sync(s);
            for (void* p : ptrs) gpu::free(p);
            ptrs.clear();
        }
    }

    template <typename T> T* make(int64_t n) { return alloc<T>(ptrs, n, kWhat); }

    template <typename T> T* upload_vec(const std::vector<T>& v) {
        T* d = make<T>(static_cast<int64_t>(v.size()));
        if (!v.empty() && !gpu::copy(d, v.data(), v.size() * sizeof(T)))
            throw std::runtime_error(std::string(kWhat) + ": upload failed: " + gpu::last_error());
        return d;
    }

    float* upload_f32(const std::vector<float>& v) { return upload_vec<float>(v); }
    uint16_t* upload_f16(const std::vector<uint16_t>& v) { return upload_vec<uint16_t>(v); }

    // Upload a BF16/F16/F32 matrix and convert to FP16 on the GPU (no CPU BF16->FP32->FP16 loop).
    uint16_t* load_mat16(artifact::SafeTensorsDir& st, const std::string& name, StagingUploader& up) {
        const auto v = st.view(name);
        const int64_t n = v.elements();
        if (v.dtype == "BF16") {
            uint16_t* d = make<uint16_t>(n);
            up.copy_to_device(d, v.data, static_cast<size_t>(v.bytes));
            strata::kernels::bf16_to_f16<strata::kernels::F16Range::native>(q_of(s), d, d, n);
            return d;
        }
        if (v.dtype == "F16") {
            uint16_t* d = make<uint16_t>(n);
            up.copy_to_device(d, v.data, static_cast<size_t>(v.bytes));
            return d;
        }
        const std::vector<float> f = view_to_f32(v);
        float* tmp = nullptr;
        if (!gpu::alloc_device(reinterpret_cast<void**>(&tmp), f.size() * sizeof(float)))
            throw std::runtime_error(std::string(kWhat) + ": alloc f32 mat failed: " + gpu::last_error());
        const bool ok = gpu::copy(tmp, f.data(), f.size() * sizeof(float));
        if (!ok) {
            gpu::free(tmp);
            throw std::runtime_error(std::string(kWhat) + ": upload f32 mat failed: " + gpu::last_error());
        }
        uint16_t* d = make<uint16_t>(n);
        qi_f32_to_f16(tmp, n, d, s);
        gpu::stream_sync(s);
        gpu::free(tmp);
        return d;
    }

    float* load_vec32(artifact::SafeTensorsDir& st, const std::string& name) {
        return upload_f32(view_to_f32(st.view(name)));
    }

    ImageVitLinear load_vit_lin(artifact::SafeTensorsDir& st, const std::string& pfx, StagingUploader& up) {
        const auto v = st.view(pfx + ".weight");
        if (v.shape.size() != 2)
            throw std::runtime_error(std::string(kWhat) + ": missing 2D weight " + pfx + ".weight");
        ImageVitLinear l;
        l.out = v.shape[0];
        l.in = v.shape[1];
        l.w16 = load_mat16(st, pfx + ".weight", up);
        l.bias = load_vec32(st, pfx + ".bias");
        return l;
    }
};

// Batched bulk BF16->FP16 matrix slab uploader: packs many mmap'd BF16 tensors into 16 MiB pinned chunks,
// issues a few contiguous H2D copies into one device slab, and runs ONE in-place GPU bf16_to_f16 kernel.
struct Mat16Slab {
    struct Entry {
        size_t off = 0;
        const uint8_t* src = nullptr;
        size_t bytes = 0;
        bool is_bf16 = true;
    };
    std::vector<Entry> entries;
    size_t total_bytes = 0;

    size_t add(const artifact::TensorView& v) {
        if (v.dtype != "BF16" && v.dtype != "F16")
            throw std::runtime_error(std::string(kWhat) + ": expected BF16/F16 weight for " + v.name + ", got " + v.dtype);
        const size_t off = align256(total_bytes);
        entries.push_back({off, v.data, static_cast<size_t>(v.bytes), v.dtype == "BF16"});
        total_bytes = off + static_cast<size_t>(v.bytes);
        return off;
    }

    uint16_t* finalize(DevScope& scope, StagingUploader& up, void* s) {
        if (total_bytes == 0) return nullptr;
        const size_t n_u16 = align256(total_bytes) / 2;
        uint16_t* d_slab = scope.make<uint16_t>(static_cast<int64_t>(n_u16));
        uint8_t* const d_bytes = reinterpret_cast<uint8_t*>(d_slab);
        // Pack entries into 16 MiB pinned staging chunks (parallel memcpy across CPU threads for fast mmap page-in)
        // and DMA each chunk into the contiguous device slab.
        const size_t cap = up.capacity();
        uint8_t* const stg = up.data();
        const int n_threads = static_cast<int>(std::clamp<unsigned>(std::thread::hardware_concurrency(), 1u, 4u));
        struct CopyOp {
            size_t rel;
            const uint8_t* src;
            size_t len;
        };
        std::vector<CopyOp> ops;
        size_t chunk_base = 0;
        size_t chunk_len = 0;
        auto flush = [&]() {
            if (chunk_len == 0) return;
            if (n_threads > 1 && chunk_len >= (1u << 20)) {
                // Divide bytes across threads while keeping zero-fill gaps clean.
                if (ops.size() == 1 && ops[0].rel == 0 && ops[0].len == chunk_len) {
                    std::vector<std::thread> ts;
                    ts.reserve(static_cast<size_t>(n_threads - 1));
                    for (int t = 1; t < n_threads; ++t) {
                        const size_t b0 = chunk_len * static_cast<size_t>(t) / static_cast<size_t>(n_threads);
                        const size_t b1 = chunk_len * static_cast<size_t>(t + 1) / static_cast<size_t>(n_threads);
                        ts.emplace_back([&, b0, b1]() { std::memcpy(stg + b0, ops[0].src + b0, b1 - b0); });
                    }
                    const size_t b1 = chunk_len / static_cast<size_t>(n_threads);
                    std::memcpy(stg, ops[0].src, b1);
                    for (auto& th : ts) th.join();
                } else {
                    const size_t n_ops = ops.size();
                    const int use_t = static_cast<int>(std::min<size_t>(static_cast<size_t>(n_threads), n_ops));
                    std::vector<std::thread> ts;
                    ts.reserve(static_cast<size_t>(use_t - 1));
                    auto run_range = [&](size_t i0, size_t i1) {
                        for (size_t i = i0; i < i1; ++i) std::memcpy(stg + ops[i].rel, ops[i].src, ops[i].len);
                    };
                    for (int t = 1; t < use_t; ++t) {
                        const size_t i0 = n_ops * static_cast<size_t>(t) / static_cast<size_t>(use_t);
                        const size_t i1 = n_ops * static_cast<size_t>(t + 1) / static_cast<size_t>(use_t);
                        ts.emplace_back(run_range, i0, i1);
                    }
                    run_range(0, n_ops / static_cast<size_t>(use_t));
                    for (auto& th : ts) th.join();
                }
            } else {
                for (const CopyOp& op : ops) std::memcpy(stg + op.rel, op.src, op.len);
            }
            if (!gpu::copy(d_bytes + chunk_base, stg, chunk_len))
                throw std::runtime_error(std::string(kWhat) + ": bulk slab H2D copy failed: " + gpu::last_error());
            ops.clear();
            chunk_len = 0;
        };
        bool all_bf16 = true;
        for (const Entry& e : entries) {
            if (!e.is_bf16) all_bf16 = false;
            size_t copied = 0;
            while (copied < e.bytes) {
                const size_t dst_pos = e.off + copied;
                if (chunk_len == 0) {
                    chunk_base = dst_pos;
                } else if (dst_pos < chunk_base || dst_pos > chunk_base + cap) {
                    flush();
                    chunk_base = dst_pos;
                }
                const size_t rel = dst_pos - chunk_base;
                const size_t room = cap - rel;
                if (room == 0) {
                    flush();
                    chunk_base = dst_pos;
                    continue;
                }
                const size_t take = std::min(room, e.bytes - copied);
                if (rel > chunk_len) std::memset(stg + chunk_len, 0, rel - chunk_len);
                ops.push_back({rel, e.src + copied, take});
                chunk_len = std::max(chunk_len, rel + take);
                copied += take;
                if (chunk_len == cap) flush();
            }
        }
        flush();
        if (all_bf16) {
            strata::kernels::bf16_to_f16<strata::kernels::F16Range::native>(q_of(s), d_slab, d_slab,
                                                                            static_cast<int64_t>(n_u16));
        } else {
            for (const Entry& e : entries) {
                if (e.is_bf16)
                    strata::kernels::bf16_to_f16<strata::kernels::F16Range::native>(
                        q_of(s), reinterpret_cast<uint16_t*>(d_bytes + e.off),
                        reinterpret_cast<uint16_t*>(d_bytes + e.off), static_cast<int64_t>(e.bytes / 2));
            }
        }
        return d_slab;
    }
};

// Batched F32 vector slab uploader: packs all small 1D/pos/rel_pos FP32 vectors into one H2D copy.
struct Vec32Slab {
    std::vector<float> host;

    size_t add(const std::vector<float>& v) {
        const size_t off = (host.size() + 63u) & ~size_t{63u};
        host.resize(off + v.size(), 0.0f);
        if (!v.empty()) std::memcpy(host.data() + off, v.data(), v.size() * sizeof(float));
        return off;
    }

    size_t add(const artifact::TensorView& v) { return add(view_to_f32(v)); }

    float* finalize(DevScope& scope) {
        if (host.empty()) return nullptr;
        return scope.upload_f32(host);
    }
};

// GPU separable 1D bicubic pass: in [outer, sn, inner] -> out [outer, dn, inner].
void bicubic_pass_1d_gpu(const float* d_in, int64_t outer, int64_t sn, int64_t dn, int64_t inner,
                         const int32_t* d_off, const int32_t* d_cnt, const int32_t* d_k, const float* d_w,
                         float* d_out, void* s) {
    const int64_t total = outer * dn * inner;
    q_of(s).parallel_for(sycl::range<1>(static_cast<size_t>(total)), [=](sycl::id<1> id) {
        const auto idx = static_cast<int64_t>(id[0]);
        const int64_t c = idx % inner;
        const int64_t oj = idx / inner;
        const int64_t j = oj % dn;
        const int64_t o = oj / dn;
        const int32_t t0 = d_off[j];
        const int32_t tc = d_cnt[j];
        float acc = 0.0f;
        const float* base = d_in + o * sn * inner + c;
        for (int32_t t = 0; t < tc; ++t) {
            const int64_t k = d_k[t0 + t];
            acc = sycl::fma(d_w[t0 + t], base[k * inner], acc);
        }
        d_out[idx] = acc;
    });
}

// GPU separable 2D bicubic resize with antialias=True on NHWC [sh, sw, C] FP32 -> [dh, dw, C] FP32.
void bicubic_aa_nhwc_gpu(const float* d_src, int64_t sh, int64_t sw, int64_t dh, int64_t dw, int64_t C,
                         float* d_dst, void* s) {
    DevScope tmp_scope(s);
    const BicubicTable1D th = build_bicubic_table_1d(sw, dw);
    const BicubicTable1D tv = build_bicubic_table_1d(sh, dh);
    const int32_t* dh_off = tmp_scope.upload_vec(th.tap_off);
    const int32_t* dh_cnt = tmp_scope.upload_vec(th.tap_cnt);
    const int32_t* dh_k = tmp_scope.upload_vec(th.tap_k);
    const float* dh_w = tmp_scope.upload_vec(th.tap_w);
    const int32_t* dv_off = tmp_scope.upload_vec(tv.tap_off);
    const int32_t* dv_cnt = tmp_scope.upload_vec(tv.tap_cnt);
    const int32_t* dv_k = tmp_scope.upload_vec(tv.tap_k);
    const float* dv_w = tmp_scope.upload_vec(tv.tap_w);
    float* d_tmp = tmp_scope.make<float>(sh * dw * C);
    bicubic_pass_1d_gpu(d_src, sh, sw, dw, C, dh_off, dh_cnt, dh_k, dh_w, d_tmp, s);
    bicubic_pass_1d_gpu(d_tmp, 1, sh, dh, dw * C, dv_off, dv_cnt, dv_k, dv_w, d_dst, s);
}

// GPU RGBA8 -> [2048, 2048, 3] FP16 in [-1, 1] (NHWC): alpha-flatten onto white, bicubic-AA resize + pad(127) + norm.
void preprocess_rgba_to_nhwc16_gpu(const QiRef& img, uint16_t* d_out16, void* s) {
    if (img.width <= 0 || img.height <= 0 ||
        img.rgba.size() != static_cast<size_t>(img.width * img.height * 4))
        throw std::invalid_argument("UnlimitedSvgEncoder: invalid input RGBA image");
    const int64_t W = img.width, H = img.height;
    DevScope pre(s);
    uint8_t* d_rgba = pre.upload_vec(img.rgba);
    const int64_t npix = W * H;
    if (W == kImgSize && H == kImgSize) {
        q_of(s).parallel_for(sycl::range<1>(static_cast<size_t>(npix)), [=](sycl::id<1> id) {
            const auto i = static_cast<int64_t>(id[0]);
            const uint32_t a = d_rgba[i * 4 + 3];
            const uint32_t inv = 255u - a;
            constexpr float kScale = 2.0f / 255.0f;
            for (int c = 0; c < 3; ++c) {
                const uint32_t v = d_rgba[i * 4 + c];
                const uint32_t flat = (a == 255u) ? v : (v * a + 255u * inv + 127u) / 255u;
                d_out16[i * 3 + c] = f16_from_f32(static_cast<float>(flat) * kScale - 1.0f);
            }
        });
        return;
    }
    float* d_rgb = pre.make<float>(npix * 3);
    q_of(s).parallel_for(sycl::range<1>(static_cast<size_t>(npix)), [=](sycl::id<1> id) {
        const auto i = static_cast<int64_t>(id[0]);
        const uint32_t a = d_rgba[i * 4 + 3];
        const uint32_t inv = 255u - a;
        for (int c = 0; c < 3; ++c) {
            const uint32_t v = d_rgba[i * 4 + c];
            const uint32_t flat = (a == 255u) ? v : (v * a + 255u * inv + 127u) / 255u;
            d_rgb[i * 3 + c] = static_cast<float>(flat);
        }
    });
    const double ratio = std::min(static_cast<double>(kImgSize) / static_cast<double>(W),
                                  static_cast<double>(kImgSize) / static_cast<double>(H));
    const int64_t rw = std::max<int64_t>(
        1, std::min<int64_t>(kImgSize, static_cast<int64_t>(std::llround(static_cast<double>(W) * ratio))));
    const int64_t rh = std::max<int64_t>(
        1, std::min<int64_t>(kImgSize, static_cast<int64_t>(std::llround(static_cast<double>(H) * ratio))));
    float* d_res = pre.make<float>(rh * rw * 3);
    bicubic_aa_nhwc_gpu(d_rgb, H, W, rh, rw, 3, d_res, s);
    const int64_t oy = (kImgSize - rh) / 2;
    const int64_t ox = (kImgSize - rw) / 2;
    q_of(s).parallel_for(sycl::range<1>(static_cast<size_t>(kImgSize * kImgSize * 3)), [=](sycl::id<1> id) {
        const auto idx = static_cast<int64_t>(id[0]);
        const int64_t c = idx % 3;
        const int64_t p = idx / 3;
        const int64_t y = p / kImgSize;
        const int64_t x = p % kImgSize;
        float val = 127.0f;
        if (y >= oy && y < oy + rh && x >= ox && x < ox + rw) {
            const float raw = d_res[((y - oy) * rw + (x - ox)) * 3 + c];
            val = sycl::clamp(sycl::rint(raw), 0.0f, 255.0f);
        }
        constexpr float kScale = 2.0f / 255.0f;
        d_out16[idx] = f16_from_f32(val * kScale - 1.0f);
    });
}

// GPU Conv2d weight OIHW [O, I, kH, kW] BF16 -> OHWI [O, kH, kW, I] FP16.
uint16_t* upload_conv_ohwi16_gpu(DevScope& scope, artifact::SafeTensorsDir& st, const std::string& name,
                                 int64_t O, int64_t I, int64_t kH, int64_t kW, StagingUploader& up, void* s) {
    const auto v = st.view(name);
    const int64_t total = O * I * kH * kW;
    if (v.elements() != total)
        throw std::runtime_error(std::string(kWhat) + ": conv shape mismatch for " + name);
    uint16_t* dst = scope.make<uint16_t>(total);
    if (v.dtype == "BF16") {
        DevScope tmp(s);
        uint16_t* src_d = tmp.make<uint16_t>(total);
        up.copy_to_device(src_d, v.data, static_cast<size_t>(v.bytes));
        q_of(s).parallel_for(sycl::range<1>(static_cast<size_t>(total)), [=](sycl::id<1> id) {
            const auto idx = static_cast<int64_t>(id[0]);
            const int64_t i = idx % I;
            const int64_t t1 = idx / I;
            const int64_t dx = t1 % kW;
            const int64_t t2 = t1 / kW;
            const int64_t dy = t2 % kH;
            const int64_t o = t2 / kH;
            const uint16_t b = src_d[((o * I + i) * kH + dy) * kW + dx];
            const float f = sycl::bit_cast<float>(static_cast<uint32_t>(b) << 16);
            dst[idx] = f16_from_f32(f);
        });
        return dst;
    }
    const std::vector<float> w = view_to_f32(v);
    std::vector<uint16_t> out(static_cast<size_t>(total));
    for (int64_t o = 0; o < O; ++o)
        for (int64_t dy = 0; dy < kH; ++dy)
            for (int64_t dx = 0; dx < kW; ++dx)
                for (int64_t i = 0; i < I; ++i)
                    out[static_cast<size_t>((((o * kH + dy) * kW + dx) * I) + i)] =
                        f16_from_f32(w[static_cast<size_t>(((o * I + i) * kH + dy) * kW + dx)]);
    if (!gpu::copy(dst, out.data(), out.size() * sizeof(uint16_t)))
        throw std::runtime_error(std::string(kWhat) + ": conv upload failed: " + gpu::last_error());
    return dst;
}

// GPU bicubic interpolation of BF16/F32 pos_embed from safetensors: [sh, sw, C] -> [dh, dw, C] FP32.
float* load_pos_embed_bicubic_gpu(DevScope& scope, artifact::SafeTensorsDir& st, const std::string& name,
                                  int64_t skip_rows, int64_t sh, int64_t sw, int64_t dh, int64_t dw, int64_t C,
                                  StagingUploader& up, void* s) {
    const auto v = st.view(name);
    const int64_t total_src = (skip_rows + sh * sw) * C;
    if (v.elements() != total_src)
        throw std::runtime_error(std::string(kWhat) + ": unexpected pos_embed shape for " + name);
    float* out = scope.make<float>((skip_rows + dh * dw) * C);
    DevScope tmp(s);
    float* src_f32 = tmp.make<float>(total_src);
    if (v.dtype == "BF16") {
        uint16_t* raw_d = tmp.make<uint16_t>(total_src);
        up.copy_to_device(raw_d, v.data, static_cast<size_t>(v.bytes));
        q_of(s).parallel_for(sycl::range<1>(static_cast<size_t>(total_src)), [=](sycl::id<1> id) {
            src_f32[id] = sycl::bit_cast<float>(static_cast<uint32_t>(raw_d[id]) << 16);
        });
    } else {
        const std::vector<float> h = view_to_f32(v);
        if (!gpu::copy(src_f32, h.data(), h.size() * sizeof(float)))
            throw std::runtime_error(std::string(kWhat) + ": pos_embed copy failed: " + gpu::last_error());
    }
    if (skip_rows > 0) {
        const int64_t n_skip = skip_rows * C;
        q_of(s).parallel_for(sycl::range<1>(static_cast<size_t>(n_skip)), [=](sycl::id<1> id) {
            out[id] = src_f32[id];
        });
    }
    bicubic_aa_nhwc_gpu(src_f32 + skip_rows * C, sh, sw, dh, dw, C, out + skip_rows * C, s);
    return out;
}

// SAM window_partition: NHWC [128, 128, 768] FP16 -> [100, 14, 14, 768] FP16 (zero-padded to 140x140).
void sam_window_partition16(const uint16_t* in, uint16_t* out, void* s) {
    const int64_t total = kSamWinCount * kSamWinTokens * kSamDim;
    q_of(s).parallel_for(sycl::range<1>(static_cast<size_t>(total)), [=](sycl::id<1> id) {
        const auto idx = static_cast<int64_t>(id[0]);
        const int64_t c = idx % kSamDim;
        const int64_t tok = idx / kSamDim;
        const int64_t win_tok = tok % kSamWinTokens;
        const int64_t w_idx = tok / kSamWinTokens;
        const int64_t wy = w_idx / kSamWinGrid;
        const int64_t wx = w_idx % kSamWinGrid;
        const int64_t ly = win_tok / kSamWin;
        const int64_t lx = win_tok % kSamWin;
        const int64_t y = wy * kSamWin + ly;
        const int64_t x = wx * kSamWin + lx;
        out[idx] = (y < kSamGrid && x < kSamGrid) ? in[(y * kSamGrid + x) * kSamDim + c] : static_cast<uint16_t>(0);
    });
}

// SAM window_unpartition + residual add: [100, 14, 14, 768] FP32 -> x [128, 128, 768] FP32 (x += unpart).
void sam_window_unpartition_add(const float* win, float* x, void* s) {
    const int64_t total = kSamTokens * kSamDim;
    q_of(s).parallel_for(sycl::range<1>(static_cast<size_t>(total)), [=](sycl::id<1> id) {
        const auto idx = static_cast<int64_t>(id[0]);
        const int64_t c = idx % kSamDim;
        const int64_t p = idx / kSamDim;
        const int64_t y = p / kSamGrid;
        const int64_t xx = p % kSamGrid;
        const int64_t wy = y / kSamWin;
        const int64_t wx = xx / kSamWin;
        const int64_t ly = y % kSamWin;
        const int64_t lx = xx % kSamWin;
        const int64_t w_idx = wy * kSamWinGrid + wx;
        const int64_t w_tok = ly * kSamWin + lx;
        x[idx] += win[(w_idx * kSamWinTokens + w_tok) * kSamDim + c];
    });
}

// Split QKV [T, 3 * C] FP32 (+ optional bias [3 * C]) into separate Q, K, V [T, C] FP16.
void split_qkv_bias16(const float* qkv, const float* bias, int64_t T, int64_t C,
                      uint16_t* q16, uint16_t* k16, uint16_t* v16, void* s) {
    q_of(s).parallel_for(sycl::range<1>(static_cast<size_t>(T * C)), [=](sycl::id<1> id) {
        const auto idx = static_cast<int64_t>(id[0]);
        const int64_t t = idx / C;
        const int64_t c = idx % C;
        const float* row = qkv + t * 3 * C;
        q16[idx] = f16_from_f32(row[c] + (bias != nullptr ? bias[c] : 0.0f));
        k16[idx] = f16_from_f32(row[C + c] + (bias != nullptr ? bias[C + c] : 0.0f));
        v16[idx] = f16_from_f32(row[2 * C + c] + (bias != nullptr ? bias[2 * C + c] : 0.0f));
    });
}

// Compute SAM decomposed 2D relative position terms rel_h and rel_w for a batch of [B, H*W, heads, 64] FP16 queries.
// Each 32-lane sub-group owns one query (b, h, q_pos), caches its 64-dim vector once in 2 registers per lane, and
// sweeps all kh in [0, H) and kw in [0, W) in a single kernel launch (128x less q16 global memory traffic for global
// 128x128 blocks).
void sam_decomposed_rel_pos(const uint16_t* q16, int64_t q_row, int64_t q_batch,
                            const float* rp_h, const float* rp_w,
                            int64_t B, int64_t head_start, int64_t heads_run, int64_t H, int64_t W,
                            float* rel_h, float* rel_w, void* s) {
    constexpr int kWarp = 32;
    constexpr int kSgPerWg = 4;
    const int64_t lq = H * W;
    const int64_t total_q = B * heads_run * lq;
    const size_t n_wg = static_cast<size_t>((total_q + kSgPerWg - 1) / kSgPerWg);
    const size_t wg_threads = static_cast<size_t>(kSgPerWg) * static_cast<size_t>(kWarp);
    q_of(s).parallel_for(
        sycl::nd_range<1>(n_wg * wg_threads, wg_threads),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kWarp)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int64_t q_id = static_cast<int64_t>(it.get_group(0)) * kSgPerWg +
                                 static_cast<int64_t>(sg.get_group_linear_id());
            if (q_id >= total_q) return;
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int64_t q_pos = q_id % lq;
            const int64_t bh = q_id / lq;
            const int64_t hr = bh % heads_run;
            const int64_t b = bh / heads_run;
            const int64_t h = head_start + hr;
            const int64_t qy = q_pos / W;
            const int64_t qx = q_pos - qy * W;
            const uint16_t* qp = q16 + b * q_batch + q_pos * q_row + h * kSamHeadDim;
            const int64_t lane2 = static_cast<int64_t>(lane) * 2;
            const float q0 = f32_from_f16(qp[lane2]);
            const float q1 = f32_from_f16(qp[lane2 + 1]);
            auto wsum = [&](float v) {
                for (int off = 16; off > 0; off >>= 1) v += sycl::permute_group_by_xor(sg, v, off);
                return v;
            };
            float* out_h = rel_h + q_id * H;
            for (int64_t kh0 = 0; kh0 < H; kh0 += kWarp) {
                const int n_kh = static_cast<int>(sycl::min<int64_t>(kWarp, H - kh0));
                float my_out = 0.0f;
                for (int j = 0; j < n_kh; ++j) {
                    const auto* rp =
                        reinterpret_cast<const sycl::float2*>(rp_h + (qy - (kh0 + j) + (H - 1)) * kSamHeadDim);
                    const sycl::float2 rv = rp[lane];
                    const float sum = wsum(sycl::fma(q0, rv.x(), q1 * rv.y()));
                    if (lane == j) my_out = sum;
                }
                if (lane < n_kh) out_h[kh0 + lane] = my_out;
            }
            float* out_w = rel_w + q_id * W;
            for (int64_t kw0 = 0; kw0 < W; kw0 += kWarp) {
                const int n_kw = static_cast<int>(sycl::min<int64_t>(kWarp, W - kw0));
                float my_out = 0.0f;
                for (int j = 0; j < n_kw; ++j) {
                    const auto* rp =
                        reinterpret_cast<const sycl::float2*>(rp_w + (qx - (kw0 + j) + (W - 1)) * kSamHeadDim);
                    const sycl::float2 rv = rp[lane];
                    const float sum = wsum(sycl::fma(q0, rv.x(), q1 * rv.y()));
                    if (lane == j) my_out = sum;
                }
                if (lane < n_kw) out_w[kw0 + lane] = my_out;
            }
        });
}

// Assemble CLIP-L input: row 0 = cls + pos[0], rows 1..1024 = sam_out[0..1023] + pos[1..1024].
void build_clip_input(const float* cls, const float* sam_out, const float* pos, float* dst, void* s) {
    q_of(s).parallel_for(sycl::range<1>(static_cast<size_t>(kClipTokens * kClipDim)), [=](sycl::id<1> id) {
        const auto idx = static_cast<int64_t>(id[0]);
        const int64_t t = idx / kClipDim;
        const int64_t c = idx % kClipDim;
        const float base = (t == 0) ? cls[c] : sam_out[(t - 1) * kClipDim + c];
        dst[idx] = base + pos[idx];
    });
}

// Concatenate [CLIP[1..1024], SAM[0..1023]] -> [1024, 2048] FP16 (strict [CLIP, SAM] channel order).
void concat_clip_sam16(const float* clip_out, const float* sam_out, uint16_t* cat16, void* s) {
    constexpr int64_t N = 1024;
    q_of(s).parallel_for(sycl::range<1>(static_cast<size_t>(N * 2 * kClipDim)), [=](sycl::id<1> id) {
        const auto idx = static_cast<int64_t>(id[0]);
        const int64_t t = idx / (2 * kClipDim);
        const int64_t c = idx % (2 * kClipDim);
        const float v = (c < kClipDim) ? clip_out[(t + 1) * kClipDim + c] : sam_out[t * kClipDim + (c - kClipDim)];
        cat16[idx] = f16_from_f32(v);
    });
}

struct SamBlockWeights {
    const float *n1_w = nullptr, *n1_b = nullptr;
    const uint16_t* qkv_w = nullptr;
    const float* qkv_b = nullptr;
    const uint16_t* proj_w = nullptr;
    const float* proj_b = nullptr;
    const float *rp_h = nullptr, *rp_w = nullptr;
    const float *n2_w = nullptr, *n2_b = nullptr;
    const uint16_t* l1_w = nullptr;
    const float* l1_b = nullptr;
    const uint16_t* l2_w = nullptr;
    const float* l2_b = nullptr;
};

struct SamStageWeights {
    const uint16_t* pe_w16 = nullptr;
    const float* pe_b = nullptr;
    const float* pos_d = nullptr;
    std::array<SamBlockWeights, 12> blocks{};
    const uint16_t* n0_w = nullptr;
    const float *n1_w = nullptr, *n1_b = nullptr;
    const uint16_t* n2_w = nullptr;
    const float *n3_w = nullptr, *n3_b = nullptr;
    const uint16_t* ds2_w = nullptr;
    const uint16_t* ds3_w = nullptr;
};

struct ClipStageWeights {
    const float* cls_d = nullptr;
    const float* pos_d = nullptr;
    const float *pre_w = nullptr, *pre_b = nullptr;
    std::array<ImageVitBlock, 24> blocks{};
};

struct ProjStageWeights {
    const uint16_t* pw = nullptr;
    const float* pb = nullptr;
};

SamStageWeights upload_sam_bulk(DevScope& scope, artifact::SafeTensorsDir& st, StagingUploader& up, void* s) {
    SamStageWeights w{};
    w.pe_w16 = upload_conv_ohwi16_gpu(scope, st, "model.sam_model.patch_embed.proj.weight", kSamDim, 3, 16, 16, up, s);
    w.pos_d = load_pos_embed_bicubic_gpu(scope, st, "model.sam_model.pos_embed", 0, 64, 64, kSamGrid, kSamGrid, kSamDim,
                                         up, s);
    w.n0_w = upload_conv_ohwi16_gpu(scope, st, "model.sam_model.neck.0.weight", 256, 768, 1, 1, up, s);
    w.n2_w = upload_conv_ohwi16_gpu(scope, st, "model.sam_model.neck.2.weight", 256, 256, 3, 3, up, s);
    w.ds2_w = upload_conv_ohwi16_gpu(scope, st, "model.sam_model.net_2.weight", 512, 256, 3, 3, up, s);
    w.ds3_w = upload_conv_ohwi16_gpu(scope, st, "model.sam_model.net_3.weight", 1024, 512, 3, 3, up, s);

    Mat16Slab mslab;
    Vec32Slab vslab;
    const size_t pe_b_off = vslab.add(st.view("model.sam_model.patch_embed.proj.bias"));
    const size_t n1_w_off = vslab.add(st.view("model.sam_model.neck.1.weight"));
    const size_t n1_b_off = vslab.add(st.view("model.sam_model.neck.1.bias"));
    const size_t n3_w_off = vslab.add(st.view("model.sam_model.neck.3.weight"));
    const size_t n3_b_off = vslab.add(st.view("model.sam_model.neck.3.bias"));

    struct BlkOffs {
        size_t n1_w, n1_b, qkv_w, qkv_b, proj_w, proj_b, rp_h, rp_w, n2_w, n2_b, l1_w, l1_b, l2_w, l2_b;
    };
    std::array<BlkOffs, 12> bo{};
    for (int i = 0; i < 12; ++i) {
        const std::string p = "model.sam_model.blocks." + std::to_string(i) + ".";
        const bool is_global = (i == 2 || i == 5 || i == 8 || i == 11);
        bo[static_cast<size_t>(i)].n1_w = vslab.add(st.view(p + "norm1.weight"));
        bo[static_cast<size_t>(i)].n1_b = vslab.add(st.view(p + "norm1.bias"));
        bo[static_cast<size_t>(i)].qkv_w = mslab.add(st.view(p + "attn.qkv.weight"));
        bo[static_cast<size_t>(i)].qkv_b = vslab.add(st.view(p + "attn.qkv.bias"));
        bo[static_cast<size_t>(i)].proj_w = mslab.add(st.view(p + "attn.proj.weight"));
        bo[static_cast<size_t>(i)].proj_b = vslab.add(st.view(p + "attn.proj.bias"));
        const std::vector<float> rph_raw = view_to_f32(st.view(p + "attn.rel_pos_h"));
        const std::vector<float> rpw_raw = view_to_f32(st.view(p + "attn.rel_pos_w"));
        bo[static_cast<size_t>(i)].rp_h =
            is_global ? vslab.add(linear_1d_f32(rph_raw.data(), 127, 255, kSamHeadDim)) : vslab.add(rph_raw);
        bo[static_cast<size_t>(i)].rp_w =
            is_global ? vslab.add(linear_1d_f32(rpw_raw.data(), 127, 255, kSamHeadDim)) : vslab.add(rpw_raw);
        bo[static_cast<size_t>(i)].n2_w = vslab.add(st.view(p + "norm2.weight"));
        bo[static_cast<size_t>(i)].n2_b = vslab.add(st.view(p + "norm2.bias"));
        bo[static_cast<size_t>(i)].l1_w = mslab.add(st.view(p + "mlp.lin1.weight"));
        bo[static_cast<size_t>(i)].l1_b = vslab.add(st.view(p + "mlp.lin1.bias"));
        bo[static_cast<size_t>(i)].l2_w = mslab.add(st.view(p + "mlp.lin2.weight"));
        bo[static_cast<size_t>(i)].l2_b = vslab.add(st.view(p + "mlp.lin2.bias"));
    }

    uint8_t* mbase = reinterpret_cast<uint8_t*>(mslab.finalize(scope, up, s));
    float* vbase = vslab.finalize(scope);
    w.pe_b = vbase + pe_b_off;
    w.n1_w = vbase + n1_w_off;
    w.n1_b = vbase + n1_b_off;
    w.n3_w = vbase + n3_w_off;
    w.n3_b = vbase + n3_b_off;
    for (int i = 0; i < 12; ++i) {
        const auto& o = bo[static_cast<size_t>(i)];
        auto& b = w.blocks[static_cast<size_t>(i)];
        b.n1_w = vbase + o.n1_w;
        b.n1_b = vbase + o.n1_b;
        b.qkv_w = reinterpret_cast<const uint16_t*>(mbase + o.qkv_w);
        b.qkv_b = vbase + o.qkv_b;
        b.proj_w = reinterpret_cast<const uint16_t*>(mbase + o.proj_w);
        b.proj_b = vbase + o.proj_b;
        b.rp_h = vbase + o.rp_h;
        b.rp_w = vbase + o.rp_w;
        b.n2_w = vbase + o.n2_w;
        b.n2_b = vbase + o.n2_b;
        b.l1_w = reinterpret_cast<const uint16_t*>(mbase + o.l1_w);
        b.l1_b = vbase + o.l1_b;
        b.l2_w = reinterpret_cast<const uint16_t*>(mbase + o.l2_w);
        b.l2_b = vbase + o.l2_b;
    }
    return w;
}

ClipStageWeights upload_clip_bulk(DevScope& scope, artifact::SafeTensorsDir& st, StagingUploader& up, void* s) {
    ClipStageWeights w{};
    w.pos_d = load_pos_embed_bicubic_gpu(scope, st, "model.vision_model.embeddings.position_embedding.weight", 1,
                                         16, 16, 32, 32, kClipDim, up, s);
    Mat16Slab mslab;
    Vec32Slab vslab;
    const size_t cls_off = vslab.add(st.view("model.vision_model.embeddings.class_embedding"));
    const size_t pre_w_off = vslab.add(st.view("model.vision_model.pre_layrnorm.weight"));
    const size_t pre_b_off = vslab.add(st.view("model.vision_model.pre_layrnorm.bias"));

    struct LinOff { size_t w, b; int64_t out, in; };
    struct BlkOff {
        size_t n1_w, n1_b, n2_w, n2_b;
        LinOff qkv, o, fc1, fc2;
    };
    std::array<BlkOff, 24> bo{};
    auto add_lin = [&](const std::string& pfx) -> LinOff {
        const auto tv = st.view(pfx + ".weight");
        if (tv.shape.size() != 2)
            throw std::runtime_error(std::string(kWhat) + ": missing 2D weight " + pfx + ".weight");
        return {mslab.add(tv), vslab.add(st.view(pfx + ".bias")), tv.shape[0], tv.shape[1]};
    };
    for (int i = 0; i < 24; ++i) {
        const std::string p = "model.vision_model.transformer.layers." + std::to_string(i) + ".";
        auto& o = bo[static_cast<size_t>(i)];
        o.n1_w = vslab.add(st.view(p + "layer_norm1.weight"));
        o.n1_b = vslab.add(st.view(p + "layer_norm1.bias"));
        o.n2_w = vslab.add(st.view(p + "layer_norm2.weight"));
        o.n2_b = vslab.add(st.view(p + "layer_norm2.bias"));
        o.qkv = add_lin(p + "self_attn.qkv_proj");
        o.o = add_lin(p + "self_attn.out_proj");
        o.fc1 = add_lin(p + "mlp.fc1");
        o.fc2 = add_lin(p + "mlp.fc2");
    }

    uint8_t* mbase = reinterpret_cast<uint8_t*>(mslab.finalize(scope, up, s));
    float* vbase = vslab.finalize(scope);
    w.cls_d = vbase + cls_off;
    w.pre_w = vbase + pre_w_off;
    w.pre_b = vbase + pre_b_off;
    auto bind_lin = [&](const LinOff& lo) -> ImageVitLinear {
        ImageVitLinear l;
        l.out = lo.out;
        l.in = lo.in;
        l.w16 = reinterpret_cast<const uint16_t*>(mbase + lo.w);
        l.bias = vbase + lo.b;
        return l;
    };
    for (int i = 0; i < 24; ++i) {
        const auto& o = bo[static_cast<size_t>(i)];
        auto& b = w.blocks[static_cast<size_t>(i)];
        b.norm1.w = vbase + o.n1_w;
        b.norm1.b = vbase + o.n1_b;
        b.norm2.w = vbase + o.n2_w;
        b.norm2.b = vbase + o.n2_b;
        b.qkv = bind_lin(o.qkv);
        b.o = bind_lin(o.o);
        b.fc1 = bind_lin(o.fc1);
        b.fc2 = bind_lin(o.fc2);
    }
    return w;
}

void run_sam_block(int i, const SamBlockWeights& bw, bool batch_global_heads, prefill::Gemm& gemm, void* s,
                   float* x32, uint16_t* a16, uint16_t* win16, float* qkv32, uint16_t* q16, uint16_t* k16,
                   uint16_t* v16, uint16_t* out16, float* tmp32, float* mlp32, uint16_t* mlp16,
                   float* d_rel_h, float* d_rel_w) {
    constexpr int64_t kMaxTok = kSamWinCount * kSamWinTokens;   // 19,600
    const bool is_global = (i == 2 || i == 5 || i == 8 || i == 11);

    qi_layer_norm16(x32, bw.n1_w, bw.n1_b, kSamTokens, kSamDim, 1e-6f, a16, s);

    if (!is_global) {
        sam_window_partition16(a16, win16, s);
        gemm.f16(win16, bw.qkv_w, qkv32, kMaxTok, 3 * kSamDim, kSamDim);
        split_qkv_bias16(qkv32, bw.qkv_b, kMaxTok, kSamDim, q16, k16, v16, s);
        sam_decomposed_rel_pos(q16, kSamDim, kSamWinTokens * kSamDim, bw.rp_h, bw.rp_w,
                               kSamWinCount, 0, kSamHeads, kSamWin, kSamWin, d_rel_h, d_rel_w, s);
        QiSdpa sdpa{};
        sdpa.q = q16;
        sdpa.k = k16;
        sdpa.v = v16;
        sdpa.out = out16;
        sdpa.batch = kSamWinCount;
        sdpa.heads = kSamHeads;
        sdpa.lq = kSamWinTokens;
        sdpa.lk = kSamWinTokens;
        sdpa.hd = kSamHeadDim;
        sdpa.q_row = sdpa.k_row = sdpa.v_row = sdpa.o_row = kSamDim;
        sdpa.q_batch = sdpa.k_batch = sdpa.v_batch = sdpa.o_batch = kSamWinTokens * kSamDim;
        sdpa.scale = 1.0f / 8.0f;
        sdpa.rel_h = d_rel_h;
        sdpa.rel_w = d_rel_w;
        sdpa.rel_h_dim = kSamWin;
        sdpa.rel_w_dim = kSamWin;
        qi_sdpa_ex(sdpa, s);
        gemm.f16(out16, bw.proj_w, tmp32, kMaxTok, kSamDim, kSamDim);
        qi_bias_add(tmp32, bw.proj_b, kMaxTok, kSamDim, s);
        sam_window_unpartition_add(tmp32, x32, s);
    } else {
        gemm.f16(a16, bw.qkv_w, qkv32, kSamTokens, 3 * kSamDim, kSamDim);
        split_qkv_bias16(qkv32, bw.qkv_b, kSamTokens, kSamDim, q16, k16, v16, s);
        if (batch_global_heads) {
            sam_decomposed_rel_pos(q16, kSamDim, kSamTokens * kSamDim, bw.rp_h, bw.rp_w,
                                   1, 0, kSamHeads, kSamGrid, kSamGrid, d_rel_h, d_rel_w, s);
            QiSdpa sdpa{};
            sdpa.q = q16;
            sdpa.k = k16;
            sdpa.v = v16;
            sdpa.out = out16;
            sdpa.batch = 1;
            sdpa.heads = kSamHeads;
            sdpa.lq = kSamTokens;
            sdpa.lk = kSamTokens;
            sdpa.hd = kSamHeadDim;
            sdpa.q_row = sdpa.k_row = sdpa.v_row = sdpa.o_row = kSamDim;
            sdpa.scale = 1.0f / 8.0f;
            sdpa.rel_h = d_rel_h;
            sdpa.rel_w = d_rel_w;
            sdpa.rel_h_dim = kSamGrid;
            sdpa.rel_w_dim = kSamGrid;
            qi_sdpa_ex(sdpa, s);
        } else {
            // Head-by-head online decomposed 2D relative position attention: only 16 MiB rel_h/rel_w scratch.
            for (int64_t h_idx = 0; h_idx < kSamHeads; ++h_idx) {
                sam_decomposed_rel_pos(q16, kSamDim, kSamTokens * kSamDim, bw.rp_h, bw.rp_w,
                                       1, h_idx, 1, kSamGrid, kSamGrid, d_rel_h, d_rel_w, s);
                QiSdpa sdpa{};
                sdpa.q = q16 + h_idx * kSamHeadDim;
                sdpa.k = k16 + h_idx * kSamHeadDim;
                sdpa.v = v16 + h_idx * kSamHeadDim;
                sdpa.out = out16 + h_idx * kSamHeadDim;
                sdpa.batch = 1;
                sdpa.heads = 1;
                sdpa.lq = kSamTokens;
                sdpa.lk = kSamTokens;
                sdpa.hd = kSamHeadDim;
                sdpa.q_row = sdpa.k_row = sdpa.v_row = sdpa.o_row = kSamDim;
                sdpa.scale = 1.0f / 8.0f;
                sdpa.rel_h = d_rel_h;
                sdpa.rel_w = d_rel_w;
                sdpa.rel_h_dim = kSamGrid;
                sdpa.rel_w_dim = kSamGrid;
                qi_sdpa_ex(sdpa, s);
            }
        }
        gemm.f16(out16, bw.proj_w, tmp32, kSamTokens, kSamDim, kSamDim);
        qi_bias_add(tmp32, bw.proj_b, kSamTokens, kSamDim, s);
        kernels::add_inplace(x32, tmp32, kSamTokens * kSamDim, s);
    }

    qi_layer_norm16(x32, bw.n2_w, bw.n2_b, kSamTokens, kSamDim, 1e-6f, a16, s);
    gemm.f16(a16, bw.l1_w, mlp32, kSamTokens, kSamMlpDim, kSamDim);
    qi_bias_add(mlp32, bw.l1_b, kSamTokens, kSamMlpDim, s);
    qi_gelu_erf16(mlp32, kSamTokens * kSamMlpDim, mlp16, s);
    gemm.f16(mlp16, bw.l2_w, tmp32, kSamTokens, kSamDim, kSamMlpDim);
    qi_bias_add(tmp32, bw.l2_b, kSamTokens, kSamDim, s);
    kernels::add_inplace(x32, tmp32, kSamTokens * kSamDim, s);
}

void run_sam_neck(const SamStageWeights& sw, prefill::Gemm& gemm, void* s,
                  float* x32, uint16_t* a16, float* sam_out32) {
    DevScope neck(s);
    float* buf32 = neck.make<float>(kSamTokens * 256);
    uint16_t* buf16 = neck.make<uint16_t>(kSamTokens * 256);
    uint16_t* imcol = neck.make<uint16_t>(kSamTokens * 256 * 9);   // 72 MiB

    qi_f32_to_f16(x32, kSamTokens * kSamDim, a16, s);
    gemm.f16(a16, sw.n0_w, buf32, kSamTokens, 256, 768);
    qi_layer_norm16(buf32, sw.n1_w, sw.n1_b, kSamTokens, 256, 1e-6f, buf16, s);

    qi_im2col16(buf16, 1, 128, 128, 256, 1, 3, 1, 1, 128, 128, 0, kSamTokens, imcol, s);
    gemm.f16(imcol, sw.n2_w, buf32, kSamTokens, 256, 2304);
    qi_layer_norm16(buf32, sw.n3_w, sw.n3_b, kSamTokens, 256, 1e-6f, buf16, s);

    qi_im2col16(buf16, 1, 128, 128, 256, 1, 3, 2, 1, 64, 64, 0, 4096, imcol, s);
    gemm.f16(imcol, sw.ds2_w, buf32, 4096, 512, 2304);
    qi_f32_to_f16(buf32, int64_t{4096} * 512, buf16, s);

    qi_im2col16(buf16, 1, 64, 64, 512, 1, 3, 2, 1, 32, 32, 0, 1024, imcol, s);
    gemm.f16(imcol, sw.ds3_w, sam_out32, 1024, kClipDim, 4608);
}

ImageVitConfig clip_vit_config() {
    ImageVitConfig cfg;
    cfg.hidden = kClipDim;
    cfg.heads = kClipHeads;
    cfg.head_dim = kClipDim / kClipHeads;
    cfg.inter = kClipMlpDim;
    cfg.eps = 1e-5f;
    cfg.norm = VitNormKind::layer_norm;
    cfg.mlp = VitMlpKind::quick_gelu;
    cfg.rope = VitRopeKind::none;
    cfg.qkv_fused = true;
    return cfg;
}

}  // namespace

struct UnlimitedSvgEncoder::Impl {
    std::string model_dir;
    std::unique_ptr<artifact::SafeTensorsDir> st_dir;
    std::vector<float> newline;
    std::vector<float> sep;

    // Optional resident GPU state (allocated only when load_resident() is called; freed on release_resident()).
    bool resident = false;
    void* res_stream = nullptr;
    bool res_own_stream = false;
    std::unique_ptr<DevScope> res_scope;
    std::unique_ptr<prefill::Gemm> res_gemm;
    SamStageWeights res_sam{};
    ClipStageWeights res_clip{};
    ProjStageWeights res_proj{};

    ~Impl() { release_resident(); }

    void release_resident() {
        if (res_scope) {
            res_scope->release();
            res_scope.reset();
        }
        res_gemm.reset();
        if (res_own_stream && res_stream != nullptr) {
            gpu::stream_sync(res_stream);
            gpu::stream_destroy(res_stream);
        }
        res_stream = nullptr;
        res_own_stream = false;
        res_sam = {};
        res_clip = {};
        res_proj = {};
        resident = false;
    }
};

UnlimitedSvgEncoder::UnlimitedSvgEncoder() : impl_(std::make_unique<Impl>()) {}
UnlimitedSvgEncoder::~UnlimitedSvgEncoder() = default;

uint64_t UnlimitedSvgEncoder::need_bytes() {
    // Peak occurs in Stage 1A (SAM ViT-B weights ~191 MiB + activations/scratch ~280 MiB) or Stage 1B (CLIP-L ~605 MiB
    // + ImageVitRunner scratch ~64 MiB).  Reserve 1,200 MiB total.
    return 1200ull << 20;
}

bool UnlimitedSvgEncoder::open(const std::string& model_dir, std::string& err) {
    namespace fs = std::filesystem;
    const fs::path p = fs::path(model_dir) / "model-00001-of-000001.safetensors";
    if (!fs::is_regular_file(p)) {
        err = "UnlimitedSvgEncoder: missing " + p.string();
        return false;
    }
    try {
        auto dir = std::make_unique<artifact::SafeTensorsDir>(model_dir);
        const char* required[] = {
            "model.sam_model.patch_embed.proj.weight",
            "model.sam_model.pos_embed",
            "model.sam_model.net_3.weight",
            "model.vision_model.embeddings.class_embedding",
            "model.vision_model.embeddings.position_embedding.weight",
            "model.vision_model.pre_layrnorm.weight",
            "model.projector.layers.weight",
            "model.image_newline",
            "model.view_seperator",
        };
        for (const char* name : required) {
            if (!dir->has(name)) {
                err = std::string("UnlimitedSvgEncoder: missing required tensor ") + name;
                return false;
            }
        }
        std::vector<float> nl = view_to_f32(dir->view("model.image_newline"));
        std::vector<float> sp = view_to_f32(dir->view("model.view_seperator"));
        if (nl.size() != static_cast<size_t>(kProjDim) || sp.size() != static_cast<size_t>(kProjDim)) {
            err = "UnlimitedSvgEncoder: unexpected image_newline/view_seperator size";
            return false;
        }
        impl_->release_resident();
        impl_->model_dir = model_dir;
        impl_->st_dir = std::move(dir);
        impl_->newline = std::move(nl);
        impl_->sep = std::move(sp);
    } catch (const std::exception& e) {
        err = std::string("UnlimitedSvgEncoder: ") + e.what();
        return false;
    }
    return true;
}

bool UnlimitedSvgEncoder::load_resident(std::string& err, void* stream) {
    if (!impl_->st_dir) {
        err = "UnlimitedSvgEncoder: not opened";
        return false;
    }
    if (impl_->resident) return true;
    try {
        void* s = stream;
        bool own = false;
        if (s == nullptr) {
            s = core::Runtime::get().create_stream();
            own = true;
        }
        impl_->res_stream = s;
        impl_->res_own_stream = own;
        impl_->res_gemm = std::make_unique<prefill::Gemm>();
        if (!impl_->res_gemm->init(s, 0, err)) {
            impl_->release_resident();
            return false;
        }
        impl_->res_scope = std::make_unique<DevScope>(s);
        StagingUploader up;
        impl_->res_sam = upload_sam_bulk(*impl_->res_scope, *impl_->st_dir, up, s);
        impl_->res_clip = upload_clip_bulk(*impl_->res_scope, *impl_->st_dir, up, s);
        impl_->res_proj.pw = impl_->res_scope->load_mat16(*impl_->st_dir, "model.projector.layers.weight", up);
        impl_->res_proj.pb = impl_->res_scope->load_vec32(*impl_->st_dir, "model.projector.layers.bias");
        gpu::stream_sync(s);
        impl_->resident = true;
        return true;
    } catch (const std::exception& e) {
        impl_->release_resident();
        err = e.what();
        return false;
    }
}

void UnlimitedSvgEncoder::release_resident() {
    if (impl_) impl_->release_resident();
}

bool UnlimitedSvgEncoder::is_resident() const {
    return impl_ && impl_->resident;
}

bool UnlimitedSvgEncoder::encode(const QiRef& img_rgba, std::vector<float>& out_embeds, double& encode_s,
                                 std::string& err, void* stream, UnlimitedSvgEncoderStats* stats,
                                 uint64_t budget_bytes) const {
    if (!impl_ || !impl_->st_dir) {
        err = "UnlimitedSvgEncoder: not opened";
        return false;
    }
    const auto t_total = Clock::now();
    void* own_stream = nullptr;
    void* s = stream;
    try {
        const bool is_res = impl_->resident;
        if (s == nullptr) {
            if (is_res && impl_->res_stream != nullptr) {
                s = impl_->res_stream;
            } else {
                own_stream = core::Runtime::get().create_stream();
                s = own_stream;
            }
        }
        artifact::SafeTensorsDir& st = *impl_->st_dir;

        std::unique_ptr<prefill::Gemm> local_gemm;
        prefill::Gemm* gemm_ptr = nullptr;
        if (is_res && impl_->res_gemm && s == impl_->res_stream) {
            gemm_ptr = impl_->res_gemm.get();
        } else {
            local_gemm = std::make_unique<prefill::Gemm>();
            if (!local_gemm->init(s, 0, err)) {
                if (own_stream != nullptr) gpu::stream_destroy(own_stream);
                return false;
            }
            gemm_ptr = local_gemm.get();
        }
        prefill::Gemm& gemm = *gemm_ptr;

        size_t free_b = 0, total_b = 0;
        gpu::mem_info(&free_b, &total_b);
        uint64_t avail_b = static_cast<uint64_t>(free_b);
        if (budget_bytes > 0 && budget_bytes < avail_b) avail_b = budget_bytes;
        const uint64_t max_alloc = core::max_alloc_bytes();
        const bool bulk_weights = is_res || (avail_b >= kBulkMinFreeBytes && max_alloc >= kBulkMinMaxAllocBytes);
        const bool batch_global_heads = is_res ? (avail_b >= (1536ull << 20)) : bulk_weights;
        if (stats != nullptr) stats->bulk_weights = bulk_weights;

        std::unique_ptr<StagingUploader> up_own;
        auto uploader = [&]() -> StagingUploader& {
            if (!up_own) up_own = std::make_unique<StagingUploader>();
            return *up_own;
        };

        // Shared cross-stage output buffer: sam_out [1024, 1024] FP32 (4 MiB).
        DevScope shared_scope(s);
        float* sam_out32 = shared_scope.make<float>(1024 * kClipDim);

        // =====================================================================
        // Stage 1A: SAM ViT-B (`model.sam_model.*`)
        // =====================================================================
        const auto t_sam = Clock::now();
        {
            DevScope sam(s);
            uint16_t* x_in16 = sam.make<uint16_t>(kImgSize * kImgSize * 3);
            preprocess_rgba_to_nhwc16_gpu(img_rgba, x_in16, s);

            uint16_t* col16 = sam.make<uint16_t>(kSamTokens * 768);
            qi_im2col16(x_in16, 1, kImgSize, kImgSize, 3, 1, 16, 16, 0, kSamGrid, kSamGrid, 0, kSamTokens, col16, s);

            SamStageWeights sw_local{};
            const SamStageWeights* sw_ptr = nullptr;
            if (is_res) {
                sw_ptr = &impl_->res_sam;
            } else if (bulk_weights) {
                sw_local = upload_sam_bulk(sam, st, uploader(), s);
                sw_ptr = &sw_local;
            } else {
                sw_local.pe_w16 = upload_conv_ohwi16_gpu(sam, st, "model.sam_model.patch_embed.proj.weight",
                                                         kSamDim, 3, 16, 16, uploader(), s);
                sw_local.pe_b = sam.load_vec32(st, "model.sam_model.patch_embed.proj.bias");
                sw_local.pos_d = load_pos_embed_bicubic_gpu(sam, st, "model.sam_model.pos_embed", 0, 64, 64,
                                                            kSamGrid, kSamGrid, kSamDim, uploader(), s);
                sw_ptr = &sw_local;
            }

            float* x32 = sam.make<float>(kSamTokens * kSamDim);
            gemm.f16(col16, sw_ptr->pe_w16, x32, kSamTokens, kSamDim, 768);
            qi_bias_add(x32, sw_ptr->pe_b, kSamTokens, kSamDim, s);
            kernels::add_inplace(x32, sw_ptr->pos_d, kSamTokens * kSamDim, s);

            constexpr int64_t kMaxTok = kSamWinCount * kSamWinTokens;   // 19,600
            uint16_t* a16 = sam.make<uint16_t>(kSamTokens * kSamDim);
            uint16_t* win16 = sam.make<uint16_t>(kMaxTok * kSamDim);
            float* qkv32 = sam.make<float>(kMaxTok * 3 * kSamDim);
            uint16_t* q16 = sam.make<uint16_t>(kMaxTok * kSamDim);
            uint16_t* k16 = sam.make<uint16_t>(kMaxTok * kSamDim);
            uint16_t* v16 = sam.make<uint16_t>(kMaxTok * kSamDim);
            uint16_t* out16 = sam.make<uint16_t>(kMaxTok * kSamDim);
            float* tmp32 = sam.make<float>(kMaxTok * kSamDim);
            float* mlp32 = sam.make<float>(kSamTokens * kSamMlpDim);
            uint16_t* mlp16 = sam.make<uint16_t>(kSamTokens * kSamMlpDim);
            const int64_t rel_elems = batch_global_heads
                ? std::max<int64_t>(kSamWinCount * kSamHeads * kSamWinTokens * kSamWin,
                                    kSamHeads * kSamTokens * kSamGrid)
                : std::max<int64_t>(kSamWinCount * kSamHeads * kSamWinTokens * kSamWin,
                                    kSamTokens * kSamGrid);
            float* d_rel_h = sam.make<float>(rel_elems);
            float* d_rel_w = sam.make<float>(rel_elems);

            if (is_res || bulk_weights) {
                for (int i = 0; i < 12; ++i) {
                    run_sam_block(i, sw_ptr->blocks[static_cast<size_t>(i)], batch_global_heads, gemm, s,
                                  x32, a16, win16, qkv32, q16, k16, v16, out16, tmp32, mlp32, mlp16,
                                  d_rel_h, d_rel_w);
                }
                run_sam_neck(*sw_ptr, gemm, s, x32, a16, sam_out32);
            } else {
                for (int i = 0; i < 12; ++i) {
                    DevScope blk(s);
                    const std::string p = "model.sam_model.blocks." + std::to_string(i) + ".";
                    const bool is_global = (i == 2 || i == 5 || i == 8 || i == 11);
                    SamBlockWeights bw{};
                    bw.n1_w = blk.load_vec32(st, p + "norm1.weight");
                    bw.n1_b = blk.load_vec32(st, p + "norm1.bias");
                    bw.qkv_w = blk.load_mat16(st, p + "attn.qkv.weight", uploader());
                    bw.qkv_b = blk.load_vec32(st, p + "attn.qkv.bias");
                    bw.proj_w = blk.load_mat16(st, p + "attn.proj.weight", uploader());
                    bw.proj_b = blk.load_vec32(st, p + "attn.proj.bias");
                    const std::vector<float> rph_raw = view_to_f32(st.view(p + "attn.rel_pos_h"));
                    const std::vector<float> rpw_raw = view_to_f32(st.view(p + "attn.rel_pos_w"));
                    bw.rp_h = is_global ? blk.upload_f32(linear_1d_f32(rph_raw.data(), 127, 255, kSamHeadDim))
                                        : blk.upload_f32(rph_raw);
                    bw.rp_w = is_global ? blk.upload_f32(linear_1d_f32(rpw_raw.data(), 127, 255, kSamHeadDim))
                                        : blk.upload_f32(rpw_raw);
                    bw.n2_w = blk.load_vec32(st, p + "norm2.weight");
                    bw.n2_b = blk.load_vec32(st, p + "norm2.bias");
                    bw.l1_w = blk.load_mat16(st, p + "mlp.lin1.weight", uploader());
                    bw.l1_b = blk.load_vec32(st, p + "mlp.lin1.bias");
                    bw.l2_w = blk.load_mat16(st, p + "mlp.lin2.weight", uploader());
                    bw.l2_b = blk.load_vec32(st, p + "mlp.lin2.bias");
                    run_sam_block(i, bw, false, gemm, s, x32, a16, win16, qkv32, q16, k16, v16, out16, tmp32,
                                  mlp32, mlp16, d_rel_h, d_rel_w);
                }
                DevScope neck_w(s);
                SamStageWeights nw{};
                nw.n0_w = upload_conv_ohwi16_gpu(neck_w, st, "model.sam_model.neck.0.weight", 256, 768, 1, 1, uploader(), s);
                nw.n1_w = neck_w.load_vec32(st, "model.sam_model.neck.1.weight");
                nw.n1_b = neck_w.load_vec32(st, "model.sam_model.neck.1.bias");
                nw.n2_w = upload_conv_ohwi16_gpu(neck_w, st, "model.sam_model.neck.2.weight", 256, 256, 3, 3, uploader(), s);
                nw.n3_w = neck_w.load_vec32(st, "model.sam_model.neck.3.weight");
                nw.n3_b = neck_w.load_vec32(st, "model.sam_model.neck.3.bias");
                nw.ds2_w = upload_conv_ohwi16_gpu(neck_w, st, "model.sam_model.net_2.weight", 512, 256, 3, 3, uploader(), s);
                nw.ds3_w = upload_conv_ohwi16_gpu(neck_w, st, "model.sam_model.net_3.weight", 1024, 512, 3, 3, uploader(), s);
                run_sam_neck(nw, gemm, s, x32, a16, sam_out32);
            }
        }
        if (stats != nullptr) {
            stats->sam_s = seconds_since(t_sam);
            stats->sam_l2 = vec_l2_gpu(sam_out32, 1024 * kClipDim, s);
        }

        // =====================================================================
        // Stage 1B: CLIP-L (`model.vision_model.*`) via shared ImageVitRunner
        // =====================================================================
        const auto t_clip = Clock::now();
        float* clip_out32 = shared_scope.make<float>(kClipTokens * kClipDim);
        {
            DevScope clip(s);
            ClipStageWeights cw_local{};
            const ClipStageWeights* cw_ptr = nullptr;
            if (is_res) {
                cw_ptr = &impl_->res_clip;
            } else if (bulk_weights) {
                cw_local = upload_clip_bulk(clip, st, uploader(), s);
                cw_ptr = &cw_local;
            } else {
                cw_local.cls_d = clip.load_vec32(st, "model.vision_model.embeddings.class_embedding");
                cw_local.pos_d = load_pos_embed_bicubic_gpu(
                    clip, st, "model.vision_model.embeddings.position_embedding.weight", 1, 16, 16, 32, 32,
                    kClipDim, uploader(), s);
                cw_local.pre_w = clip.load_vec32(st, "model.vision_model.pre_layrnorm.weight");
                cw_local.pre_b = clip.load_vec32(st, "model.vision_model.pre_layrnorm.bias");
                cw_ptr = &cw_local;
            }

            build_clip_input(cw_ptr->cls_d, sam_out32, cw_ptr->pos_d, clip_out32, s);
            qi_layer_norm_f32(clip_out32, cw_ptr->pre_w, cw_ptr->pre_b, kClipTokens, kClipDim, 1e-5f, clip_out32, s);

            ImageVitRunner runner;
            if (!runner.init(clip_vit_config(), &gemm, s, err)) {
                if (own_stream != nullptr) gpu::stream_destroy(own_stream);
                return false;
            }
            runner.ensure_scratch(kClipTokens);

            if (is_res || bulk_weights) {
                for (int i = 0; i < 24; ++i)
                    runner.run_block(cw_ptr->blocks[static_cast<size_t>(i)], clip_out32, kClipTokens);
            } else {
                for (int i = 0; i < 24; ++i) {
                    DevScope blk_scope(s);
                    const std::string p = "model.vision_model.transformer.layers." + std::to_string(i) + ".";
                    ImageVitBlock blk;
                    blk.norm1.w = blk_scope.load_vec32(st, p + "layer_norm1.weight");
                    blk.norm1.b = blk_scope.load_vec32(st, p + "layer_norm1.bias");
                    blk.norm2.w = blk_scope.load_vec32(st, p + "layer_norm2.weight");
                    blk.norm2.b = blk_scope.load_vec32(st, p + "layer_norm2.bias");
                    blk.qkv = blk_scope.load_vit_lin(st, p + "self_attn.qkv_proj", uploader());
                    blk.o = blk_scope.load_vit_lin(st, p + "self_attn.out_proj", uploader());
                    blk.fc1 = blk_scope.load_vit_lin(st, p + "mlp.fc1", uploader());
                    blk.fc2 = blk_scope.load_vit_lin(st, p + "mlp.fc2", uploader());
                    runner.run_block(blk, clip_out32, kClipTokens);
                }
            }
            runner.drop_scratch();
        }
        if (stats != nullptr) {
            stats->clip_s = seconds_since(t_clip);
            stats->clip_l2 = vec_l2_gpu(clip_out32, kClipTokens * kClipDim, s);
        }

        // =====================================================================
        // Stage 1C: Concat [CLIP[1:], SAM], Linear Projector, 2D newline + sep
        // =====================================================================
        const auto t_proj = Clock::now();
        std::vector<float> proj_host(static_cast<size_t>(1024 * kProjDim));
        {
            DevScope proj(s);
            uint16_t* cat16 = proj.make<uint16_t>(int64_t{1024} * 2 * kClipDim);
            concat_clip_sam16(clip_out32, sam_out32, cat16, s);

            const uint16_t* pw = is_res ? impl_->res_proj.pw
                                        : proj.load_mat16(st, "model.projector.layers.weight", uploader());
            const float* pb = is_res ? impl_->res_proj.pb : proj.load_vec32(st, "model.projector.layers.bias");
            float* proj32 = proj.make<float>(1024 * kProjDim);
            gemm.f16(cat16, pw, proj32, 1024, kProjDim, 2 * kClipDim);
            qi_bias_add(proj32, pb, 1024, kProjDim, s);
            gpu::stream_sync(s);
            if (!gpu::copy(proj_host.data(), proj32, proj_host.size() * sizeof(float)))
                throw std::runtime_error(std::string(kWhat) + ": copy projector output failed: " + gpu::last_error());
        }
        shared_scope.release();
        gpu::stream_sync(s);

        // Interleave image_newline after each 32-token row and append view_seperator -> [1057, 1280].
        out_embeds.resize(static_cast<size_t>(kVisTokens * kProjDim));
        int64_t dst_row = 0;
        for (int64_t r = 0; r < 32; ++r) {
            std::memcpy(out_embeds.data() + static_cast<size_t>(dst_row * kProjDim),
                        proj_host.data() + static_cast<size_t>(r * 32 * kProjDim),
                        static_cast<size_t>(32 * kProjDim) * sizeof(float));
            dst_row += 32;
            std::memcpy(out_embeds.data() + static_cast<size_t>(dst_row * kProjDim),
                        impl_->newline.data(), static_cast<size_t>(kProjDim) * sizeof(float));
            dst_row += 1;
        }
        std::memcpy(out_embeds.data() + static_cast<size_t>(dst_row * kProjDim),
                    impl_->sep.data(), static_cast<size_t>(kProjDim) * sizeof(float));

        if (stats != nullptr) {
            stats->proj_s = seconds_since(t_proj);
            double acc_p = 0.0, acc_v = 0.0;
            for (float v : proj_host) acc_p += static_cast<double>(v) * static_cast<double>(v);
            for (float v : out_embeds) acc_v += static_cast<double>(v) * static_cast<double>(v);
            stats->proj_l2 = std::sqrt(acc_p);
            stats->vis_l2 = std::sqrt(acc_v);
        }

        if (own_stream != nullptr) {
            gpu::stream_sync(own_stream);
            gpu::stream_destroy(own_stream);
        }
        encode_s = seconds_since(t_total);
        return true;
    } catch (const std::exception& e) {
        if (own_stream != nullptr) {
            gpu::stream_sync(own_stream);
            gpu::stream_destroy(own_stream);
        }
        err = e.what();
        return false;
    }
}

}  // namespace strata::image
