// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/image/p_h3_image_dit.cpp - see include/strata/image/p_h3_image_dit.hpp.
#include "strata/image/p_h3_image_dit.hpp"

#include "dit_rows.hpp"

#include "strata/core/gpu.hpp"
#include "strata/core/runtime.hpp"
#include "strata/image/comfy_quant_kernels.hpp"
#include "strata/image/gpu_buf.hpp"
#include "strata/image/lora_names.hpp"
#include "strata/image/qi_kernels.hpp"
#include "strata/image/safetensors.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/i8_gemm.hpp"
#include "strata/kernels/image_attn.hpp"
#include "strata/platform/env.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace strata::image {

namespace gpu = strata::gpu;

namespace p_h3_image_dit_detail {

using namespace dit_rows;

constexpr uint64_t align256(uint64_t x) { return (x + 255u) & ~uint64_t{255u}; }

// Host-side Regular Hadamard 256 (self-inverse: H^2 = I, kron(H4, H4, H4, H4) / 16) matching dit_rows::regular256.
void regular256_host(float* v, int64_t K) {
    float tmp[256];
    for (int64_t g = 0; g < K; g += 256) {
        float* t = v + g;
        for (int stride = 64; stride >= 1; stride /= 4) {
            for (int lid = 0; lid < 256; ++lid) {
                const int i = (lid / stride) % 4;
                const int first = lid - i * stride;
                float sum = 0.f;
                for (int j = 0; j < 4; ++j)
                    sum += (i + j == 3) ? -t[first + j * stride] : t[first + j * stride];
                tmp[lid] = sum;
            }
            std::memcpy(t, tmp, sizeof tmp);
        }
        for (int j = 0; j < 256; ++j) t[j] *= (1.f / 16.f);
    }
}

// GPU-side Regular Hadamard 256 on FP16 rows [rows][K] -> FP16 [rows][K] (for non-W8A8 fallback on convrot weights).
void regular256_f16(const uint16_t* in, uint16_t* out, int64_t rows, int64_t K, void* s) {
    if (rows <= 0) return;
    constexpr int kG = 256, kRowsWG = 4;
    const size_t gn = static_cast<size_t>((rows + kRowsWG - 1) / kRowsWG);
    const size_t gk = static_cast<size_t>(K / kG);
    q_of(s).submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> v(sycl::range<1>(static_cast<size_t>(kRowsWG * kG)), cgh);
        cgh.parallel_for(sycl::nd_range<2>(sycl::range<2>(gn * kRowsWG, gk * kG), sycl::range<2>(kRowsWG, kG)),
                         [=](sycl::nd_item<2> it) {
                             const int r = static_cast<int>(it.get_local_id(0));
                             const int j = static_cast<int>(it.get_local_id(1));
                             const int64_t row = static_cast<int64_t>(it.get_global_id(0));
                             const int64_t col = static_cast<int64_t>(it.get_global_id(1));
                             float* vr = v.get_multi_ptr<sycl::access::decorated::no>().get() +
                                         static_cast<ptrdiff_t>(r) * kG;
                             vr[j] = row < rows ? f32_from_f16(in[row * K + col]) : 0.f;
                             const float y = dit_rows::regular256(vr, j, it.get_group());
                             if (row < rows) out[row * K + col] = f16_from_f32(y);
                         });
    });
}

// Modality-tagged RMSNorm + AdaLN modulation on BF16 residual stream x[r0 + t]:
// mod layout is [num_mod_rows][6][C]; shift_slot = 0 (msa) or 3 (mlp), scale_slot = shift_slot + 1.
struct RmsModTagged {
    const uint16_t* x;     // BF16 [nb][C] (already offset to r0)
    const float* w;        // [C] RMSNorm weight
    const float* mod;      // [num_mod_rows * 6 * C]
    const int32_t* mrow;   // [nb] mod_row index per token (already offset to r0)
    int64_t C;
    int64_t shift_slot;
    float eps;
    template <class R> Stats stats(int64_t t, int64_t lane, int64_t step, R reduce) const {
        const uint16_t* r = x + t * C;
        return kernels::row_stats::calculate<kernels::row_stats::Kind::rms>(
            lane, step, C, eps, [=](int64_t c) { return resid(r[c]); }, reduce);
    }
    float value(int64_t t, int64_t c, const Stats& st) const {
        const int64_t mr = static_cast<int64_t>(mrow[t]);
        const float* sh = mod + (mr * 6 + shift_slot) * C;
        const float* sc = mod + (mr * 6 + shift_slot + 1) * C;
        return resid(x[t * C + c]) * st.inv * w[c] * (1.f + sc[c]) + sh[c];
    }
};

// Modality-tagged RMSNorm + AdaLN modulation fused into Regular Hadamard 256 INT8 quantization (1-pass W8A8 input).
struct RmsModTaggedI8 {
    static constexpr bool kRms = true, kKeep = false, kRegular = true;
    const uint16_t* x;
    const float* w;
    const float* mod;
    const int32_t* mrow;
    int64_t C;
    int64_t shift_slot;
    float eps;
    float raw(int64_t t, int64_t c) const { return resid(x[t * C + c]); }
    template <int W> void raw_w(int64_t t, int64_t c, float* o) const {
        const Packed<uint16_t, W> hv = *reinterpret_cast<const Packed<uint16_t, W>*>(x + t * C + c);
        for (int p = 0; p < W; ++p) o[p] = resid(hv.v[p]);
    }
    void keep(int64_t, int64_t, float) const {}
    float inv(float ss) const { return 1.f / sycl::sqrt(ss / static_cast<float>(C) + eps); }
    float out(int64_t t, int64_t c, float v, float iv) const {
        const int64_t mr = static_cast<int64_t>(mrow[t]);
        const float sh = mod[(mr * 6 + shift_slot) * C + c];
        const float sc = mod[(mr * 6 + shift_slot + 1) * C + c];
        return v * iv * w[c] * (1.f + sc) + sh;
    }
    template <int W> void out_w(int64_t t, int64_t c, float* v, float iv) const {
        const int64_t mr = static_cast<int64_t>(mrow[t]);
        const Packed<float, W> wv = *reinterpret_cast<const Packed<float, W>*>(w + c);
        const Packed<float, W> sh = *reinterpret_cast<const Packed<float, W>*>(mod + (mr * 6 + shift_slot) * C + c);
        const Packed<float, W> sc =
            *reinterpret_cast<const Packed<float, W>*>(mod + (mr * 6 + shift_slot + 1) * C + c);
        for (int p = 0; p < W; ++p) v[p] = v[p] * iv * wv.v[p] * (1.f + sc.v[p]) + sh.v[p];
    }
};

// SwiGLU of deferred FC1 DitOut fused into Regular Hadamard 256 INT8 quantization (vectorized 1-pass W8A8 input).
struct SwiGluI8Vec {
    static constexpr bool kRms = false, kKeep = false, kRegular = true;
    DitOut g;
    int64_t F;
    float raw(int64_t t, int64_t c) const { return kernels::rows16::swiglu(g.at(t, c), g.at(t, c + F)); }
    template <int W> void raw_w(int64_t t, int64_t c, float* o) const {
        float a[W], b[W];
        g.at_w<W>(t, c, a);
        g.at_w<W>(t, c + F, b);
        for (int p = 0; p < W; ++p) o[p] = kernels::rows16::swiglu(a[p], b[p]);
    }
    void keep(int64_t, int64_t, float) const {}
    float inv(float) const { return 1.f; }
};

// Column slice of DitOut (retaining row stride C, shifting column pointer by c0).
inline DitOut slice_cols(const DitOut& o, int64_t c0) {
    DitOut r = o;
    if (r.f != nullptr) r.f += c0;
    if (r.i != nullptr) r.i += c0;
    if (r.bf != nullptr) r.bf += c0;
    if (r.sw != nullptr) r.sw += c0;
    if (r.b != nullptr) r.b += c0;
    return r;
}

// Modality-tagged gated residual accumulation into BF16 x[r0 + t] reading deferred DitOut (BF16 / int32 / FP32).
void gate_add_tagged(uint16_t* x, const DitOut& y, const float* mod, const int32_t* mrow, int64_t nb, int64_t C,
                     int64_t gate_slot, void* s) {
    if (nb <= 0) return;
    if (C % 4 == 0) {
        const int64_t cw = C / 4;
        q_of(s).parallel_for(sycl::range<1>(static_cast<size_t>(nb * cw)), [=](sycl::id<1> id) {
            const int64_t idx = static_cast<int64_t>(id[0]);
            const int64_t t = idx / cw, c = (idx - t * cw) * 4;
            const int64_t mr = static_cast<int64_t>(mrow[t]);
            float yv[4];
            y.at_w<4>(t, c, yv);
            auto* xp = reinterpret_cast<Packed<uint16_t, 4>*>(x + t * C + c);
            const Packed<uint16_t, 4> xv = *xp;
            const Packed<float, 4> gv =
                *reinterpret_cast<const Packed<float, 4>*>(mod + (mr * 6 + gate_slot) * C + c);
            Packed<uint16_t, 4> ov;
            for (int p = 0; p < 4; ++p) ov.v[p] = bf16_bits(resid(xv.v[p]) + gv.v[p] * yv[p]);
            *xp = ov;
        });
        return;
    }
    q_of(s).parallel_for(sycl::range<1>(static_cast<size_t>(nb * C)), [=](sycl::id<1> id) {
        const int64_t i = static_cast<int64_t>(id[0]);
        const int64_t t = i / C, c = i - t * C;
        const int64_t mr = static_cast<int64_t>(mrow[t]);
        const float g = mod[(mr * 6 + gate_slot) * C + c];
        x[i] = bf16_bits(resid(x[i]) + g * y.at(t, c));
    });
}

// Plain residual add into BF16 x (for token_refiner blocks, no gate).
void add_bf16_inplace(uint16_t* x, const float* y, int64_t n, void* s) {
    if (n <= 0) return;
    q_of(s).parallel_for(sycl::range<1>(static_cast<size_t>(n)),
                         [=](sycl::id<1> id) { x[id[0]] = bf16_bits(resid(x[id[0]]) + y[id[0]]); });
}

// Final-layer RMSNorm + AdaLN modulation on BF16 x -> FP32 h_mod [rows][C].
void final_rms_mod(const uint16_t* x, const float* nw, const float* shift, const float* scale, int64_t rows, int64_t C,
                   float eps, float* out, void* s) {
    if (rows <= 0) return;
    constexpr int64_t kWG = 256;
    q_of(s).parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(rows * kWG)), sycl::range<1>(kWG)),
                         [=](sycl::nd_item<1> it) {
                             const int64_t t = static_cast<int64_t>(it.get_group_linear_id());
                             const int64_t lane = static_cast<int64_t>(it.get_local_linear_id());
                             const uint16_t* xr = x + t * C;
                             float ss = 0.f;
                             for (int64_t c = lane; c < C; c += kWG) {
                                 const float v = resid(xr[c]);
                                 ss += v * v;
                             }
                             ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
                             const float inv = 1.f / sycl::sqrt(ss / static_cast<float>(C) + eps);
                             float* dr = out + t * C;
                             for (int64_t c = lane; c < C; c += kWG)
                                 dr[c] = resid(xr[c]) * inv * nw[c] * (1.f + scale[c]) + shift[c];
                         });
}

// Small FP32 dense linear on GPU: out[t][n] = sum_k x[t][k] * w[n][k] + b[n] (for patch_proj / video_out / audio_out).
void f32_linear_to_bf16(const float* x, const float* w, const float* b, int64_t T, int64_t N, int64_t K, uint16_t* out,
                        void* s) {
    if (T <= 0) return;
    q_of(s).parallel_for(sycl::range<2>(static_cast<size_t>(T), static_cast<size_t>(N)), [=](sycl::id<2> id) {
        const int64_t t = static_cast<int64_t>(id[0]), n = static_cast<int64_t>(id[1]);
        const float* xr = x + t * K;
        const float* wr = w + n * K;
        float acc = b != nullptr ? b[n] : 0.f;
        for (int64_t k = 0; k < K; ++k) acc += xr[k] * wr[k];
        out[t * N + n] = bf16_bits(acc);
    });
}

void f32_linear_f32(const float* x, const float* w, const float* b, int64_t T, int64_t N, int64_t K, float* out,
                    void* s) {
    if (T <= 0) return;
    constexpr int64_t kWG = 256;
    q_of(s).parallel_for(
        sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(T), static_cast<size_t>(N * kWG)),
                          sycl::range<2>(1, kWG)),
        [=](sycl::nd_item<2> it) {
            const int64_t t = static_cast<int64_t>(it.get_group(0));
            const int64_t n = static_cast<int64_t>(it.get_group(1));
            const int64_t lane = static_cast<int64_t>(it.get_local_id(1));
            const float* xr = x + t * K;
            const float* wr = w + n * K;
            float acc = 0.f;
            for (int64_t k = lane; k < K; k += kWG) acc += xr[k] * wr[k];
            acc = sycl::reduce_over_group(it.get_group(), acc, sycl::plus<float>());
            if (lane == 0) out[t * N + n] = acc + (b != nullptr ? b[n] : 0.f);
        });
}

// Convert FP32 -> BF16 on GPU.
void f32_to_bf16(const float* in, uint16_t* out, int64_t n, void* s) {
    if (n <= 0) return;
    q_of(s).parallel_for(sycl::range<1>(static_cast<size_t>(n)),
                         [=](sycl::id<1> id) { out[id[0]] = bf16_bits(in[id[0]]); });
}

// Convert BF16 -> FP32 on GPU.
void bf16_to_f32(const uint16_t* in, float* out, int64_t n, void* s) {
    if (n <= 0) return;
    q_of(s).parallel_for(sycl::range<1>(static_cast<size_t>(n)),
                         [=](sycl::id<1> id) { out[id[0]] = resid(in[id[0]]); });
}

double time_shift_sigma(double sigma, double from_shift, double to_shift) {
    if (from_shift == to_shift) return sigma;
    const double base = sigma / (from_shift + sigma * (1.0 - from_shift));
    return to_shift * base / (1.0 + (to_shift - 1.0) * base);
}

std::vector<double> axis_from_sqrt_area(int64_t dim, int64_t patch, double sqrt_area) {
    const double ratio = static_cast<double>(dim) / sqrt_area;
    const int64_t n = dim / patch;
    std::vector<double> out(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i)
        out[static_cast<size_t>(i)] = (static_cast<double>(i) * (ratio / static_cast<double>(n)) + (1.0 - ratio) * 0.5) * 32.0;
    return out;
}

// Patchify [24][H][W] -> [(H/2)*(W/2)][96] matching ComfyUI patchify_video (patch 1x2x2).
void patchify_video(const float* lat, int64_t lat_h, int64_t lat_w, std::vector<float>& rows) {
    const int64_t ph = lat_h / 2, pw = lat_w / 2;
    rows.resize(static_cast<size_t>(ph * pw * 96));
    for (int64_t ih = 0; ih < ph; ++ih) {
        for (int64_t iw = 0; iw < pw; ++iw) {
            float* dst = rows.data() + static_cast<size_t>((ih * pw + iw) * 96);
            for (int64_t c = 0; c < 24; ++c) {
                const float* ch = lat + c * lat_h * lat_w;
                dst[c * 4 + 0] = ch[(ih * 2 + 0) * lat_w + (iw * 2 + 0)];
                dst[c * 4 + 1] = ch[(ih * 2 + 0) * lat_w + (iw * 2 + 1)];
                dst[c * 4 + 2] = ch[(ih * 2 + 1) * lat_w + (iw * 2 + 0)];
                dst[c * 4 + 3] = ch[(ih * 2 + 1) * lat_w + (iw * 2 + 1)];
            }
        }
    }
}

// Unpatchify [(H/2)*(W/2)][96] -> [24][H][W], negating values (`-video_out` for Euler flow step).
void unpatchify_video_neg(const float* rows, int64_t lat_h, int64_t lat_w, std::vector<float>& lat) {
    const int64_t ph = lat_h / 2, pw = lat_w / 2;
    lat.resize(static_cast<size_t>(24 * lat_h * lat_w));
    for (int64_t ih = 0; ih < ph; ++ih) {
        for (int64_t iw = 0; iw < pw; ++iw) {
            const float* src = rows + static_cast<size_t>((ih * pw + iw) * 96);
            for (int64_t c = 0; c < 24; ++c) {
                float* ch = lat.data() + c * lat_h * lat_w;
                ch[(ih * 2 + 0) * lat_w + (iw * 2 + 0)] = -src[c * 4 + 0];
                ch[(ih * 2 + 0) * lat_w + (iw * 2 + 1)] = -src[c * 4 + 1];
                ch[(ih * 2 + 1) * lat_w + (iw * 2 + 0)] = -src[c * 4 + 2];
                ch[(ih * 2 + 1) * lat_w + (iw * 2 + 1)] = -src[c * 4 + 3];
            }
        }
    }
}

void read_f32_or_bf16(const ComfyQuantFile& f, const std::string& name, std::vector<float>& out) {
    const SafeTensor* t = f.tensors().find(name);
    if (t == nullptr) throw std::runtime_error("image engine (P-H3-Image DiT): missing tensor " + name);
    out.resize(static_cast<size_t>(t->elements()));
    if (t->dtype == "F32") {
        f.f32(name, out.data());
    } else if (t->dtype == "BF16") {
        f.bf16(name, out.data());
    } else if (t->dtype == "F16") {
        const uint8_t* p = nullptr;
        uint64_t bytes = 0;
        std::string err;
        if (!f.raw(name, p, bytes, err)) throw std::runtime_error(err);
        const auto* h = reinterpret_cast<const uint16_t*>(p);
        for (int64_t i = 0; i < t->elements(); ++i) out[static_cast<size_t>(i)] = kernels::f32_from_f16(h[i]);
    } else {
        throw std::runtime_error("image engine (P-H3-Image DiT): unsupported dtype " + t->dtype + " for " + name);
    }
}

float* upload_f32_vec(const std::vector<float>& v, std::vector<void*>& allocs, uint64_t& bytes, const char* what) {
    float* d = alloc<float>(allocs, static_cast<int64_t>(v.size()), what);
    const size_t n = v.size() * sizeof(float);
    if (!gpu::copy(d, v.data(), n))
        throw std::runtime_error(std::string(what) + ": upload failed: " + gpu::last_error());
    bytes += n;
    return d;
}

// Rename diffusers / PEFT keys to canonical P-H3-Image ComfyUI / ai-toolkit keys.
bool rename_p_h3_image_key(const LoraEntry& raw, std::string& out) {
    std::string k = raw.key;
    auto replace_prefix = [&](const std::string& from, const std::string& to) {
        if (k.rfind(from, 0) == 0) {
            k.replace(0, from.size(), to);
            return true;
        }
        return false;
    };
    bool changed = false;
    changed |= replace_prefix("transformer_blocks.", "blocks.");
    changed |= replace_prefix("token_refiner.refiner_blocks.", "token_refiner.blocks.");
    auto replace_sub = [&](const std::string& from, const std::string& to) {
        const size_t pos = k.find(from);
        if (pos != std::string::npos) {
            k.replace(pos, from.size(), to);
            changed = true;
        }
    };
    replace_sub(".attn.to_out.0", ".attn.out_proj");
    replace_sub(".ff.net.0.proj", ".mlp.fc1");
    replace_sub(".ff.net.2", ".mlp.fc2");
    if (k == "context_embedder") {
        k = "condition_proj";
        changed = true;
    } else if (k == "proj_in") {
        k = "video_patch_proj";
        changed = true;
    } else if (k == "proj_out") {
        k = "final_layer.video_out";
        changed = true;
    }
    if (changed) out = std::move(k);
    return changed;
}

}  // namespace p_h3_image_dit_detail

using namespace p_h3_image_dit_detail;

bool is_p_h3_image_dit(const std::string& path) {
    try {
        const SafeTensors st(path);
        auto has = [&](const std::string& p) {
            const SafeTensor* tab = st.find(p + "adaln_t_table");
            const SafeTensor* vout = st.find(p + "final_layer.video_out.weight");
            const SafeTensor* qkv = st.find(p + "blocks.0.attn.qkv_proj.weight");
            if (tab == nullptr || vout == nullptr || qkv == nullptr) return false;
            return tab->shape.size() == 2 && tab->shape[0] == 4097 && tab->shape[1] == 16 &&
                   vout->shape.size() == 2 && vout->shape[0] == 96 && vout->shape[1] == 5376;
        };
        return has("") || has("model.diffusion_model.");
    } catch (const std::exception&) {
        return false;
    }
}

PH3ImageDit::PH3ImageDit()
    : prod_(&gemm_, &act_allocs_, &s_, "image engine (P-H3-Image DiT)"),
      loras_(&prod_.lora, &fixed_allocs_, &s_, "image engine (P-H3-Image DiT)") {
    loras_.block_path = "blocks.";
    loras_.bake = false;   // default runtime LoRA (w4a8 cannot bake; int8_convrot stays lossless)
    DitLoraHooks& h = loras_.hooks;
    h.drop = [this] { drop_loras(); };
    h.rename = [](const LoraEntry& raw, std::string& out) { return rename_p_h3_image_key(raw, out); };
    h.dora_norms = [this](const DitLoraSlot& slot, const LoraEntry& e, std::vector<float>& out, std::string& err) {
        return dora_norms(slot, e, out, err);
    };
    h.block_weights = [this](std::vector<DitW*>& ws) {
        for (Block& b : blocks_)
            for (MatMeta* m : {&b.qkv, &b.out, &b.fc1, &b.fc2})
                if (m->kind != MatKind::w4a8) ws.push_back(&m->dit_w);
    };
    h.reprepare = [this] {
        blocks_stream_.reload();
        install_prepare();
    };
}

PH3ImageDit::~PH3ImageDit() { close(); }

void PH3ImageDit::close() {
    drop_loras();
    drop_activations();
    blocks_stream_.drop();
    if (s_ != nullptr) gpu::stream_sync(s_);
    for (void* p : fixed_allocs_) gpu::free(p);
    fixed_allocs_.clear();
    fixed_bytes_ = 0;
    if (mod_host_pinned_ != nullptr) {
        gpu::free(mod_host_pinned_);
        mod_host_pinned_ = nullptr;
        mod_host_pinned_bytes_ = 0;
    }
    mod_host_fallback_.clear();
    vpatch_w_ = vpatch_b_ = apatch_w_ = apatch_b_ = fnorm_w_ = vout_w_ = vout_b_ = aout_w_ = aout_b_ = nullptr;
    blocks_.clear();
    host_blocks_.clear();
    refiner_.clear();
    file_.reset();
}

bool PH3ImageDit::inspect_mat(const std::string& base_name, MatMeta& m, std::string& err) const {
    const std::string wname = pref(base_name + ".weight");
    const SafeTensor* t = file_->tensors().find(wname);
    if (t == nullptr) {
        err = "image engine (P-H3-Image DiT): missing tensor " + wname;
        return false;
    }
    m = MatMeta{};
    m.tensor_name = wname;
    if (file_->has_matrix_quant(wname)) {
        ComfyQuantMatrix qm;
        if (!file_->matrix(wname, qm, err)) return false;
        m.n = qm.n;
        m.k = qm.k;
        m.group = qm.group;
        m.rotate = qm.rotate;
        m.kind = (qm.quant == ComfyQuantFormat::w4a8) ? MatKind::w4a8 : MatKind::int8_convrot;
        m.dit_w.n = m.n;
        m.dit_w.k = m.k;
        m.dit_w.regular = (m.rotate == kQiRotate);
        if (m.kind == MatKind::w4a8) {
            m.dit_w.type = kDitW8;
            m.dit_w.w8 = true;
            m.dit_w.w8t = true;   // unpacked into scratch, never baked
        } else {
            m.dit_w.type = w8_usable_ ? kDitW8 : kDitF16;
            m.dit_w.w8 = w8_usable_;
            m.dit_w.w8t = !w8_usable_;
        }
    } else {
        if (t->shape.size() != 2) {
            err = "image engine (P-H3-Image DiT): expected 2D weight " + wname;
            return false;
        }
        m.n = t->shape[0];
        m.k = t->shape[1];
        m.kind = MatKind::f16;
        m.dit_w.n = m.n;
        m.dit_w.k = m.k;
        m.dit_w.type = kDitF16;
        m.dit_w.row_bytes = static_cast<uint64_t>(m.k) * 2u;
        m.dit_w.regular = false;
    }
    return true;
}

uint64_t PH3ImageDit::pack_mat_bytes(const MatMeta& m) const {
    if (m.kind == MatKind::w4a8) {
        uint64_t b = 0;
        b += align256(static_cast<uint64_t>(m.n) * static_cast<uint64_t>(m.k / 2));
        b += align256(static_cast<uint64_t>(m.n) * static_cast<uint64_t>(m.k / m.group));
        b += align256(static_cast<uint64_t>(m.n) * 4u);
        b += align256(uint64_t{16} * 4u);
        return b;
    }
    if (m.kind == MatKind::int8_convrot) {
        // Store int8 rows immediately followed by FP32 scales so DitProducts / LoraLayer::bake can read d + n*k.
        return align256(static_cast<uint64_t>(m.n) * static_cast<uint64_t>(m.k) +
                        static_cast<uint64_t>(m.n) * 4u);
    }
    return align256(static_cast<uint64_t>(m.n) * static_cast<uint64_t>(m.k) * 2u);
}

void PH3ImageDit::pack_mat_host(const MatMeta& m, uint8_t* dst) const {
    std::string err;
    if (m.kind == MatKind::w4a8) {
        ComfyQuantMatrix qm;
        if (!file_->matrix(m.tensor_name, qm, err)) throw std::runtime_error(err);
        const uint64_t w_sz = static_cast<uint64_t>(m.n) * static_cast<uint64_t>(m.k / 2);
        const uint64_t sr_sz = static_cast<uint64_t>(m.n) * static_cast<uint64_t>(m.k / m.group);
        const uint64_t sc_sz = static_cast<uint64_t>(m.n) * 4u;
        std::memcpy(dst + m.off_w, qm.weight, static_cast<size_t>(w_sz));
        std::memcpy(dst + m.off_s1, qm.s_rel, static_cast<size_t>(sr_sz));
        std::memcpy(dst + m.off_s2, qm.s_channel, static_cast<size_t>(sc_sz));
        std::memcpy(dst + m.off_cb, qm.codebook, size_t{16} * 4u);
        return;
    }
    if (m.kind == MatKind::int8_convrot) {
        ComfyQuantMatrix qm;
        if (!file_->matrix(m.tensor_name, qm, err)) throw std::runtime_error(err);
        const uint64_t w_sz = static_cast<uint64_t>(m.n) * static_cast<uint64_t>(m.k);
        std::memcpy(dst + m.off_w, qm.weight, static_cast<size_t>(w_sz));
        std::memcpy(dst + m.off_s1, qm.row_scale, static_cast<size_t>(m.n) * 4u);
        return;
    }
    // BF16/F16/F32 -> FP16 rows
    const SafeTensor* t = file_->tensors().find(m.tensor_name);
    const uint8_t* raw = nullptr;
    uint64_t bytes = 0;
    if (!file_->raw(m.tensor_name, raw, bytes, err)) throw std::runtime_error(err);
    auto* out = reinterpret_cast<uint16_t*>(dst + m.off_w);
    const int64_t total = m.n * m.k;
    if (t->dtype == "BF16") {
        const auto* src = reinterpret_cast<const uint16_t*>(raw);
        for (int64_t i = 0; i < total; ++i)
            out[i] = kernels::f16_from_f32(std::clamp(kernels::f32_from_bf16(src[i]), -65504.f, 65504.f));
    } else if (t->dtype == "F16") {
        std::memcpy(out, raw, static_cast<size_t>(total) * 2u);
    } else {
        const auto* src = reinterpret_cast<const float*>(raw);
        for (int64_t i = 0; i < total; ++i)
            out[i] = kernels::f16_from_f32(std::clamp(src[i], -65504.f, 65504.f));
    }
}

bool PH3ImageDit::open(const std::string& path, void* stream, std::string& err, bool dry) {
    try {
        close();
        s_ = stream;
        dry_ = dry;
        file_ = std::make_unique<ComfyQuantFile>();
        if (!file_->open(path, err, /*header_only=*/false)) return false;

        if (file_->tensors().find("adaln_t_table") != nullptr) prefix_.clear();
        else if (file_->tensors().find("model.diffusion_model.adaln_t_table") != nullptr)
            prefix_ = "model.diffusion_model.";
        else {
            err = "image engine (P-H3-Image DiT): missing adaln_t_table in " + path;
            return false;
        }

        w8_usable_ = !dry_ && strata::env_get("NO_W8A8") == nullptr && prefill::Gemm::i8_usable(stream);
        band_cap_ = kBand;
        if (!dry_ && w8_usable_) {
            size_t free_b = 0, total_b = 0;
            // 2560 rows (20 x 128) keeps every W8A8 MMA tile aligned to 128 rows while cutting 8 MP & 4 MP Edit to
            // 4 MLP / 3 QKV / 2 O bands and 4-ref Edit to 5 MLP / 4 QKV / 3 O bands; paired with lazy h16_ this adds
            // only ~6 MiB scratch vs 2048.
            if (gpu::mem_info(&free_b, &total_b) && free_b >= (10ull << 30)) band_cap_ = 2560;
        }
        if (!dry_ && !gemm_.init(stream, 0, err)) return false;
        prod_.in.regular = true;

        // Read adaln_t_table [4097, 16] and rope.inv_freq [16] on host.
        read_f32_or_bf16(*file_, pref("adaln_t_table"), adaln_t_table_);
        if (adaln_t_table_.size() != size_t{4097} * 16u) {
            err = "image engine (P-H3-Image DiT): unexpected adaln_t_table size";
            return false;
        }
        if (file_->tensors().find(pref("rope.inv_freq")) != nullptr) {
            read_f32_or_bf16(*file_, pref("rope.inv_freq"), rope_inv_freq_);
        } else {
            rope_inv_freq_.resize(16);
            for (int i = 0; i < 16; ++i)
                rope_inv_freq_[static_cast<size_t>(i)] =
                    static_cast<float>(std::exp(-std::log(10000.0) * static_cast<double>(i) / 16.0));
        }

        // Fixed weights (small F32 heads + patch embedders)
        std::vector<float> vp_w, vp_b, ap_w, ap_b, fn_w, vo_w, vo_b, ao_w, ao_b;
        read_f32_or_bf16(*file_, pref("video_patch_proj.weight"), vp_w);
        read_f32_or_bf16(*file_, pref("video_patch_proj.bias"), vp_b);
        read_f32_or_bf16(*file_, pref("audio_patch_proj.weight"), ap_w);
        read_f32_or_bf16(*file_, pref("audio_patch_proj.bias"), ap_b);
        read_f32_or_bf16(*file_, pref("final_layer.norm.weight"), fn_w);
        read_f32_or_bf16(*file_, pref("final_layer.video_out.weight"), vo_w);
        read_f32_or_bf16(*file_, pref("final_layer.video_out.bias"), vo_b);
        read_f32_or_bf16(*file_, pref("final_layer.audio_out.weight"), ao_w);
        read_f32_or_bf16(*file_, pref("final_layer.audio_out.bias"), ao_b);
        if (!dry_) {
            const char* what = "image engine (P-H3-Image DiT fixed)";
            vpatch_w_ = upload_f32_vec(vp_w, fixed_allocs_, fixed_bytes_, what);
            vpatch_b_ = upload_f32_vec(vp_b, fixed_allocs_, fixed_bytes_, what);
            apatch_w_ = upload_f32_vec(ap_w, fixed_allocs_, fixed_bytes_, what);
            apatch_b_ = upload_f32_vec(ap_b, fixed_allocs_, fixed_bytes_, what);
            fnorm_w_ = upload_f32_vec(fn_w, fixed_allocs_, fixed_bytes_, what);
            vout_w_ = upload_f32_vec(vo_w, fixed_allocs_, fixed_bytes_, what);
            vout_b_ = upload_f32_vec(vo_b, fixed_allocs_, fixed_bytes_, what);
            aout_w_ = upload_f32_vec(ao_w, fixed_allocs_, fixed_bytes_, what);
            aout_b_ = upload_f32_vec(ao_b, fixed_allocs_, fixed_bytes_, what);
        } else {
            fixed_bytes_ = (vp_w.size() + vp_b.size() + ap_w.size() + ap_b.size() + fn_w.size() + vo_w.size() +
                            vo_b.size() + ao_w.size() + ao_b.size()) *
                           sizeof(float);
        }

        // Outside DitW descriptors (for LoRA slot registration)
        auto init_out_ditw = [](DitW& dw, int64_t n, int64_t k) {
            dw = DitW{};
            dw.type = kDitF32;
            dw.n = n;
            dw.k = k;
        };
        init_out_ditw(vpatch_ditw_, kHidden, kVideoPatchDim);
        init_out_ditw(apatch_ditw_, kHidden, kAudioCh);
        init_out_ditw(cond_ditw_, kHidden, kTextDim);
        init_out_ditw(vout_ditw_, kVideoPatchDim, kHidden);
        init_out_ditw(aout_ditw_, kAudioCh, kHidden);

        // Inspect 2 token_refiner blocks (kept mapped in file_, loaded on-demand during refine_text)
        refiner_.clear();
        for (int r = 0;; ++r) {
            const std::string p = "token_refiner.blocks." + std::to_string(r) + ".";
            if (file_->tensors().find(pref(p + "attn.qkv_proj.weight")) == nullptr) break;
            RefinerBlock rb;
            if (!inspect_mat(p + "attn.qkv_proj", rb.qkv, err) || !inspect_mat(p + "attn.out_proj", rb.out, err) ||
                !inspect_mat(p + "mlp.fc1", rb.fc1, err) || !inspect_mat(p + "mlp.fc2", rb.fc2, err))
                return false;
            rb.n1_name = pref(p + "norm1.weight");
            rb.n2_name = pref(p + "norm2.weight");
            rb.nq_name = pref(p + "attn.q_norm.weight");
            rb.nk_name = pref(p + "attn.k_norm.weight");
            refiner_.push_back(std::move(rb));
        }

        // Inspect and register 50 DiT blocks in LayerStream (zero-copy spans from mapped file for w4a8 / int8_convrot)
        blocks_.clear();
        host_blocks_.clear();
        has_w4a8_ = false;
        has_int8_ = false;
        for (int i = 0;; ++i) {
            const std::string p = "blocks." + std::to_string(i) + ".";
            if (file_->tensors().find(pref(p + "attn.qkv_proj.weight")) == nullptr) break;
            Block blk;
            if (!inspect_mat(p + "attn.qkv_proj", blk.qkv, err) || !inspect_mat(p + "attn.out_proj", blk.out, err) ||
                !inspect_mat(p + "mlp.fc1", blk.fc1, err) || !inspect_mat(p + "mlp.fc2", blk.fc2, err))
                return false;
            blk.adaln_w_name = pref(p + "adaln_proj.linear.weight");
            blk.adaln_b_name = pref(p + "adaln_proj.linear.bias");
            {
                uint64_t wb = 0, bb = 0;
                if (!file_->raw(blk.adaln_w_name, blk.adaln_w_raw, wb, err) ||
                    !file_->raw(blk.adaln_b_name, blk.adaln_b_raw, bb, err))
                    return false;
                const SafeTensor* wt = file_->tensors().find(blk.adaln_w_name);
                const SafeTensor* bt = file_->tensors().find(blk.adaln_b_name);
                blk.adaln_w_f32 = (wt != nullptr && wt->dtype == "F32");
                blk.adaln_b_f32 = (bt != nullptr && bt->dtype == "F32");
            }

            // Host backing buffer for small FP32 norms + any BF16->FP16 converted matrices in this block.
            std::vector<uint8_t> hbuf;
            std::vector<LayerStream::Span> spans;
            struct PendingHost {
                int span_idx;
                size_t hbuf_off;
            };
            std::vector<PendingHost> pending;
            auto add_host_span = [&](const void* src, uint64_t bytes) -> int {
                const size_t off = hbuf.size();
                hbuf.resize(off + static_cast<size_t>(bytes));
                if (src != nullptr) std::memcpy(hbuf.data() + off, src, static_cast<size_t>(bytes));
                const int idx = static_cast<int>(spans.size());
                spans.push_back({nullptr, bytes, 0});
                pending.push_back({idx, off});
                return idx;
            };
            auto add_mapped_span = [&](const void* ptr, uint64_t bytes) -> int {
                const int idx = static_cast<int>(spans.size());
                spans.push_back({ptr, bytes, 0});
                return idx;
            };

            int sp_w[4] = {-1, -1, -1, -1};
            int sp_s1[4] = {-1, -1, -1, -1};
            int sp_s2[4] = {-1, -1, -1, -1};
            int sp_cb[4] = {-1, -1, -1, -1};
            MatMeta* mats[4] = {&blk.qkv, &blk.out, &blk.fc1, &blk.fc2};
            for (int mi = 0; mi < 4; ++mi) {
                MatMeta& m = *mats[mi];
                if (m.kind == MatKind::w4a8) {
                    has_w4a8_ = true;
                    ComfyQuantMatrix qm;
                    if (!file_->matrix(m.tensor_name, qm, err)) return false;
                    sp_w[mi] = add_mapped_span(qm.weight, static_cast<uint64_t>(m.n) * static_cast<uint64_t>(m.k / 2));
                    sp_s1[mi] =
                        add_mapped_span(qm.s_rel, static_cast<uint64_t>(m.n) * static_cast<uint64_t>(m.k / m.group));
                    sp_s2[mi] = add_mapped_span(qm.s_channel, static_cast<uint64_t>(m.n) * 4u);
                    sp_cb[mi] = add_mapped_span(qm.codebook, uint64_t{16} * 4u);
                } else if (m.kind == MatKind::int8_convrot) {
                    has_int8_ = true;
                    ComfyQuantMatrix qm;
                    if (!file_->matrix(m.tensor_name, qm, err)) return false;
                    sp_w[mi] = add_mapped_span(qm.weight, static_cast<uint64_t>(m.n) * static_cast<uint64_t>(m.k));
                    sp_s1[mi] = add_mapped_span(qm.row_scale, static_cast<uint64_t>(m.n) * 4u);
                } else {
                    const uint64_t f16_bytes = static_cast<uint64_t>(m.n) * static_cast<uint64_t>(m.k) * 2u;
                    const size_t off = hbuf.size();
                    hbuf.resize(off + static_cast<size_t>(f16_bytes));
                    if (!dry_) {
                        m.off_w = 0;
                        pack_mat_host(m, hbuf.data() + off);
                    }
                    sp_w[mi] = static_cast<int>(spans.size());
                    spans.push_back({nullptr, f16_bytes, 0});
                    pending.push_back({sp_w[mi], off});
                }
            }
            // Four FP32 norm vectors
            auto push_norm = [&](const std::string& name, int64_t len) -> int {
                if (dry_) return add_host_span(nullptr, static_cast<uint64_t>(len) * 4u);
                std::vector<float> tmp;
                read_f32_or_bf16(*file_, pref(p + name), tmp);
                return add_host_span(tmp.data(), static_cast<uint64_t>(len) * 4u);
            };
            const int sp_n1 = push_norm("norm1.weight", kHidden);
            const int sp_n2 = push_norm("norm2.weight", kHidden);
            const int sp_nq = push_norm("attn.q_norm.weight", kHeadDim);
            const int sp_nk = push_norm("attn.k_norm.weight", kHeadDim);

            host_blocks_.push_back(std::move(hbuf));
            const uint8_t* hbase = host_blocks_.back().data();
            for (const PendingHost& ph : pending) spans[static_cast<size_t>(ph.span_idx)].host = hbase + ph.hbuf_off;

            const int li = blocks_stream_.add(std::move(spans));
            for (int mi = 0; mi < 4; ++mi) {
                MatMeta& m = *mats[mi];
                m.off_w = blocks_stream_.offset(li, sp_w[mi]);
                m.dit_w.d = reinterpret_cast<const void*>(static_cast<uintptr_t>(m.off_w));
                if (sp_s1[mi] >= 0) m.off_s1 = blocks_stream_.offset(li, sp_s1[mi]);
                if (sp_s2[mi] >= 0) m.off_s2 = blocks_stream_.offset(li, sp_s2[mi]);
                if (sp_cb[mi] >= 0) m.off_cb = blocks_stream_.offset(li, sp_cb[mi]);
                if (m.kind == MatKind::int8_convrot) m.dit_w.sw = m.off_s1;
            }
            blk.off_n1 = blocks_stream_.offset(li, sp_n1);
            blk.off_n2 = blocks_stream_.offset(li, sp_n2);
            blk.off_nq = blocks_stream_.offset(li, sp_nq);
            blk.off_nk = blocks_stream_.offset(li, sp_nk);
            blocks_.push_back(std::move(blk));
        }
        if (blocks_.empty()) {
            err = "image engine (P-H3-Image DiT): no blocks found in " + path;
            return false;
        }
        loras_.bake = false;   // runtime LoRA by default
        build_lora_targets();
        if (!dry_) install_prepare();
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

void PH3ImageDit::build_lora_targets() {
    loras_.clear_slots();
    auto reg_block = [&](const std::string& p, MatMeta& qkv, MatMeta& out, MatMeta& fc1, MatMeta& fc2) {
        loras_.add(p + lora::kPH3ImageQkv[0], qkv.dit_w, 0, kInner, 0, false);
        loras_.add(p + lora::kPH3ImageQkv[1], qkv.dit_w, kInner, kInner, 0, false);
        loras_.add(p + lora::kPH3ImageQkv[2], qkv.dit_w, 2 * kInner, kInner, 0, false);
        loras_.add(p + lora::kPH3ImageBlock[0], qkv.dit_w, 0, 3 * kInner, 0, false);
        loras_.add(p + lora::kPH3ImageBlock[1], out.dit_w, 0, kHidden, 0, false);
        loras_.add(p + lora::kPH3ImageBlock[2], fc1.dit_w, 0, 2 * kInter, 0, false);
        loras_.add(p + lora::kPH3ImageBlock[3], fc2.dit_w, 0, kHidden, 0, false);
    };
    for (size_t i = 0; i < blocks_.size(); ++i)
        reg_block("blocks." + std::to_string(i) + ".", blocks_[i].qkv, blocks_[i].out, blocks_[i].fc1, blocks_[i].fc2);
    for (size_t r = 0; r < refiner_.size(); ++r)
        reg_block("token_refiner.blocks." + std::to_string(r) + ".", refiner_[r].qkv, refiner_[r].out, refiner_[r].fc1,
                  refiner_[r].fc2);
    loras_.add(lora::kPH3ImageOutside[0], vpatch_ditw_, 0, kHidden, 0, true);
    loras_.add(lora::kPH3ImageOutside[1], cond_ditw_, 0, kHidden, 0, true);
    loras_.add(lora::kPH3ImageOutside[2], vout_ditw_, 0, kVideoPatchDim, 0, true);
    loras_.add(lora::kPH3ImageOutside[3], apatch_ditw_, 0, kHidden, 0, true);
    loras_.add(lora::kPH3ImageOutside[4], aout_ditw_, 0, kAudioCh, 0, true);
}

bool PH3ImageDit::dora_norms(const DitLoraSlot& slot, const LoraEntry& e, std::vector<float>& out, std::string& err) {
    // Locate matching MatMeta or outside tensor name to read unrotated FP32 rows.
    const MatMeta* found = nullptr;
    for (const Block& b : blocks_)
        for (const MatMeta* m : {&b.qkv, &b.out, &b.fc1, &b.fc2})
            if (&m->dit_w == slot.w) found = m;
    for (const RefinerBlock& b : refiner_)
        for (const MatMeta* m : {&b.qkv, &b.out, &b.fc1, &b.fc2})
            if (&m->dit_w == slot.w) found = m;
    if (found != nullptr) {
        const MatMeta& m = *found;
        if (m.kind == MatKind::w4a8 || m.kind == MatKind::int8_convrot) {
            ComfyQuantMatrix qm;
            if (!file_->matrix(m.tensor_name, qm, err)) return false;
            const bool rot = (m.rotate == kQiRotate);
            const DitTensorRows reader = [&](int64_t r0, int64_t n, float* dst, std::string&) {
                file_->rows(qm, 0, r0, r0 + n, dst);
                if (rot)
                    for (int64_t r = 0; r < n; ++r) regular256_host(dst + r * m.k, m.k);
                return true;
            };
            return dit_dora_norms(e, slot.src_row, slot.row0, slot.rows, m.k, reader, out, err);
        }
        std::vector<float> full;
        read_f32_or_bf16(*file_, m.tensor_name, full);
        const DitTensorRows reader = [&](int64_t r0, int64_t n, float* dst, std::string&) {
            std::memcpy(dst, full.data() + r0 * m.k, static_cast<size_t>(n * m.k) * sizeof(float));
            return true;
        };
        return dit_dora_norms(e, slot.src_row, slot.row0, slot.rows, m.k, reader, out, err);
    }
    std::string tname;
    if (slot.w == &vpatch_ditw_) tname = pref("video_patch_proj.weight");
    else if (slot.w == &cond_ditw_) tname = pref("condition_proj.weight");
    else if (slot.w == &vout_ditw_) tname = pref("final_layer.video_out.weight");
    else if (slot.w == &apatch_ditw_) tname = pref("audio_patch_proj.weight");
    else if (slot.w == &aout_ditw_) tname = pref("final_layer.audio_out.weight");
    else {
        err = "image engine (P-H3-Image DiT): unknown DoRA target";
        return false;
    }
    std::vector<float> full;
    read_f32_or_bf16(*file_, tname, full);
    const int64_t k = slot.w->k;
    const DitTensorRows reader = [&](int64_t r0, int64_t n, float* dst, std::string&) {
        std::memcpy(dst, full.data() + r0 * k, static_cast<size_t>(n * k) * sizeof(float));
        return true;
    };
    return dit_dora_norms(e, slot.src_row, slot.row0, slot.rows, k, reader, out, err);
}

void PH3ImageDit::install_prepare() {
    if (!loras_.baked_any()) {
        blocks_stream_.set_prepare({});
        return;
    }
    blocks_stream_.set_prepare([this](int i, uint8_t* region) {
        const Block& b = blocks_[static_cast<size_t>(i)];
        for (const MatMeta* m : {&b.qkv, &b.out, &b.fc1, &b.fc2}) {
            if (m->dit_w.baked && m->dit_w.lora != nullptr) {
                void* wd = region + m->off_w;
                m->dit_w.lora->bake(m->dit_w.type, wd, m->n, m->k, gemm_, loras_.bake_tmp(), loras_.bake_at16(), s_,
                                    m->dit_w.regular);
            }
        }
    });
}

bool PH3ImageDit::set_loras(const std::vector<LoraUse>& loras, std::string& err, bool& changed) {
    return loras_.set(loras, err, changed);
}

void PH3ImageDit::drop_loras() { loras_.drop(); }

void PH3ImageDit::set_block_budget(uint64_t bytes) {
    if (dry_) return;
    blocks_stream_.configure(bytes, s_);
}

void PH3ImageDit::drop_blocks() {
    if (dry_) return;
    blocks_stream_.drop();
}

void PH3ImageDit::drop_activations() {
    if (!act_allocs_.empty()) {
        if (s_ != nullptr) gpu::stream_sync(s_);
        prod_.lora.drop_buffers(act_allocs_);
        for (void* p : act_allocs_) gpu::free(p);
        act_allocs_.clear();
    }
    act_bytes_ = 0;
    cap_T_ = 0;
    x_bf16_ = q16_ = k16_ = v16_ = o16_ = h16_ = h16_rot_ = nullptr;
    rs_ = y_buf_ = cos_dev_ = sin_dev_ = mod_dev_ = nullptr;
    mod_dev_floats_ = 0;
    mod_idx_dev_ = nullptr;
    w8_unpack_ = nullptr;
    w8_unpack_bytes_ = 0;
    w8_unpack_2_ = nullptr;
    w16_unpack_ = nullptr;
    w16_unpack_2_ = nullptr;
    x8_buf_ = nullptr;
    sx_wide_ = nullptr;
    prod_.in.q = nullptr;
    act_has_h16_ = false;
    rope_T_ = 0;
}

uint64_t PH3ImageDit::scratch_bytes(int64_t T) const {
    if (T <= 0) return 0;
    const int64_t TP = qi_attn_rows(T);
    const int64_t nb = std::min<int64_t>(T, band_cap_);
    const bool need_h16 = !w8_usable_ || !(has_w4a8_ || has_int8_) || loras_.bytes() > 0;
    uint64_t b = 0;
    b += static_cast<uint64_t>(T * kHidden) * 2u;                  // x_bf16_
    b += static_cast<uint64_t>(4 * TP * kInner) * 2u;              // q16_, k16_, v16_, o16_
    if (need_h16) {
        b += static_cast<uint64_t>(nb * kInter) * 2u;              // h16_
        b += static_cast<uint64_t>(nb) * 4u;                       // rs_
    }
    b += static_cast<uint64_t>(nb * 2 * kInter) * 4u;              // y_buf_ (max 28672)
    b += static_cast<uint64_t>(2 * T * (kHeadDim / 2)) * 4u;       // cos_dev_, sin_dev_
    b += static_cast<uint64_t>(T) * 4u;                            // mod_idx_dev_
    b += static_cast<uint64_t>(std::max<size_t>(blocks_.size(), 1u)) * uint64_t{3} * 6u *
         static_cast<uint64_t>(kHidden) * 4u;                      // mod_dev_ (all blocks' AdaLN tables)
    const bool fused_w4a8 = !dry_ && s_ != nullptr && w8_usable_ && has_w4a8_ && loras_.bytes() == 0 &&
                            comfy_w4a8_fused_usable(s_) && kernels::i8_gemm_ok(s_);
    if (w8_usable_) {
        b += static_cast<uint64_t>(nb * kInter) + static_cast<uint64_t>(2 * nb) * 4u;   // DitI8Input
        b += static_cast<uint64_t>(4 * nb) * 4u;                                         // sx_wide_
        if (has_w4a8_) {
            if (fused_w4a8) {
                b += static_cast<uint64_t>(kHidden * kInter);                            // w8_unpack_ (73.5 MiB)
            } else {
                b += static_cast<uint64_t>(2 * kInter * kHidden);                        // w8_unpack_ (154 MiB)
                if (T > band_cap_) b += static_cast<uint64_t>(kHidden * kInter);         // w8_unpack_2_ (77 MiB)
            }
        }
    } else if (has_w4a8_ || has_int8_) {
        b += static_cast<uint64_t>(nb * kInter) * 2u;                                   // h16_rot_
        b += static_cast<uint64_t>(2 * kInter * kHidden) * 2u;                          // w16_unpack_ (308 MiB)
        if (T > band_cap_) b += static_cast<uint64_t>(kHidden * kInter) * 2u;           // w16_unpack_2_ (154 MiB, multi-band only)
    }
    b += prod_.lora.bytes(nb);
    return b;
}

uint64_t PH3ImageDit::held_bytes() const {
    return fixed_bytes_ + loras_.bytes() + blocks_stream_.vram() + act_bytes_;
}

void PH3ImageDit::ensure_activations(int64_t T) {
    if (dry_ || T <= 0) return;
    const bool need_h16 = !w8_usable_ || !(has_w4a8_ || has_int8_) || loras_.bytes() > 0;
    const bool fused_w4a8 = w8_usable_ && has_w4a8_ && loras_.bytes() == 0 && comfy_w4a8_fused_usable(s_) &&
                            kernels::i8_gemm_ok(s_);
    const size_t want_w8_bytes =
        (w8_usable_ && has_w4a8_)
            ? static_cast<size_t>(fused_w4a8 ? (kHidden * kInter) : (int64_t{2} * kInter * kHidden))
            : 0;
    const bool need_unpack2 = T > band_cap_ && !fused_w4a8;
    const bool has_unpack2 = !need_unpack2 ||
                             (w8_usable_ ? (!has_w4a8_ || w8_unpack_2_ != nullptr)
                                         : (!(has_w4a8_ || has_int8_) || w16_unpack_2_ != nullptr));
    if (cap_T_ >= T && x_bf16_ != nullptr && (!need_h16 || act_has_h16_) && w8_unpack_bytes_ >= want_w8_bytes &&
        has_unpack2)
        return;
    drop_activations();
    const int64_t TP = qi_attn_rows(T);
    const int64_t nb = std::min<int64_t>(T, band_cap_);
    const char* what = "image engine (P-H3-Image DiT act)";
    x_bf16_ = alloc<uint16_t>(act_allocs_, T * kHidden, what);
    q16_ = alloc<uint16_t>(act_allocs_, TP * kInner, what);
    k16_ = alloc<uint16_t>(act_allocs_, TP * kInner, what);
    v16_ = alloc<uint16_t>(act_allocs_, TP * kInner, what);
    o16_ = alloc<uint16_t>(act_allocs_, TP * kInner, what);
    if (TP > T) {
        const size_t pad_bytes = static_cast<size_t>((TP - T) * kInner) * sizeof(uint16_t);
        gpu::memset_async(q16_ + T * kInner, 0, pad_bytes, s_);
        gpu::memset_async(k16_ + T * kInner, 0, pad_bytes, s_);
        gpu::memset_async(v16_ + T * kInner, 0, pad_bytes, s_);
    }
    if (need_h16) {
        h16_ = alloc<uint16_t>(act_allocs_, nb * kInter, what);
        rs_ = alloc<float>(act_allocs_, nb, what);
        act_has_h16_ = true;
    }
    y_buf_ = alloc<float>(act_allocs_, nb * 2 * kInter, what);
    cos_dev_ = alloc<float>(act_allocs_, T * (kHeadDim / 2), what);
    sin_dev_ = alloc<float>(act_allocs_, T * (kHeadDim / 2), what);
    mod_idx_dev_ = alloc<int32_t>(act_allocs_, T, what);
    const int64_t init_mod_floats =
        std::max<int64_t>(int64_t{9} * 6 * kHidden,
                          static_cast<int64_t>(std::max<size_t>(blocks_.size(), 1u)) * 3 * 6 * kHidden);
    mod_dev_ = alloc<float>(act_allocs_, init_mod_floats, what);
    mod_dev_floats_ = static_cast<size_t>(init_mod_floats);
    if (w8_usable_) {
        const int64_t i8_bytes = nb * kInter + 2 * nb * 4;
        x8_buf_ = alloc<int8_t>(act_allocs_, i8_bytes, what);
        sx_wide_ = alloc<float>(act_allocs_, 4 * nb, what);
        prod_.in.q = x8_buf_;
        prod_.in.rows = nb;
        prod_.in.cols = kInter;
        prod_.in.regular = true;
        if (has_w4a8_) {
            w8_unpack_ = alloc<int8_t>(act_allocs_, static_cast<int64_t>(want_w8_bytes), what);
            w8_unpack_bytes_ = want_w8_bytes;
            if (need_unpack2) w8_unpack_2_ = alloc<int8_t>(act_allocs_, kHidden * kInter, what);
        }
    } else if (has_w4a8_ || has_int8_) {
        h16_rot_ = alloc<uint16_t>(act_allocs_, nb * kInter, what);
        w16_unpack_ = alloc<uint16_t>(act_allocs_, 2 * kInter * kHidden, what);
        if (need_unpack2) w16_unpack_2_ = alloc<uint16_t>(act_allocs_, kHidden * kInter, what);
    }
    cap_T_ = T;
    act_bytes_ = scratch_bytes(T);
    rope_T_ = 0;
}

void PH3ImageDit::eval_adaln(const std::string& w_name, const std::string& b_name, const std::vector<float>& unique_t,
                             int64_t modalities, int64_t expand, std::vector<float>& out_host) const {
    const uint8_t *w_raw = nullptr, *b_raw = nullptr;
    uint64_t wb = 0, bb = 0;
    std::string err;
    if (!file_->raw(w_name, w_raw, wb, err) || !file_->raw(b_name, b_raw, bb, err))
        throw std::runtime_error(err);
    const SafeTensor* wt = file_->tensors().find(w_name);
    const SafeTensor* bt = file_->tensors().find(b_name);
    const int64_t N = modalities * expand * kHidden;
    const int64_t M = static_cast<int64_t>(unique_t.size());
    out_host.resize(static_cast<size_t>(M * N));

    // Interpolate c(t) in adaln_t_table [4097, 16] for each unique_t.
    std::vector<float> c_vecs(static_cast<size_t>(M * 16));
    for (int64_t m = 0; m < M; ++m) {
        const double tc = std::clamp(static_cast<double>(unique_t[static_cast<size_t>(m)]), 0.0, 1.0);
        const double pos = tc * 4096.0;
        const int64_t i0 = std::min<int64_t>(static_cast<int64_t>(std::floor(pos)), 4095);
        const float alpha = static_cast<float>(pos - static_cast<double>(i0));
        const float* r0 = adaln_t_table_.data() + static_cast<size_t>(i0 * 16);
        const float* r1 = adaln_t_table_.data() + static_cast<size_t>((i0 + 1) * 16);
        float* dst = c_vecs.data() + static_cast<size_t>(m * 16);
        for (int k = 0; k < 16; ++k) dst[k] = r0[k] + alpha * (r1[k] - r0[k]);
    }

    const bool w_f32 = (wt->dtype == "F32"), b_f32 = (bt->dtype == "F32");
    const auto* wf = reinterpret_cast<const float*>(w_raw);
    const auto* bf = reinterpret_cast<const float*>(b_raw);
    const auto* w16 = reinterpret_cast<const uint16_t*>(w_raw);
    const auto* b16 = reinterpret_cast<const uint16_t*>(b_raw);
    for (int64_t m = 0; m < M; ++m) {
        const float* cv = c_vecs.data() + static_cast<size_t>(m * 16);
        float* dst = out_host.data() + static_cast<size_t>(m * N);
        for (int64_t n = 0; n < N; ++n) {
            float acc = b_f32 ? bf[n] : kernels::f32_from_bf16(b16[n]);
            if (w_f32) {
                const float* wr = wf + n * 16;
                for (int k = 0; k < 16; ++k) acc += wr[k] * cv[k];
            } else {
                const uint16_t* wr = w16 + n * 16;
                for (int k = 0; k < 16; ++k) acc += kernels::f32_from_bf16(wr[k]) * cv[k];
            }
            dst[n] = acc;
        }
    }
}

void PH3ImageDit::eval_adaln_all_blocks(const std::vector<float>& unique_t, float* out_all, int64_t layer_stride) const {
    const int64_t N = int64_t{3} * 6 * kHidden;
    const int64_t M = static_cast<int64_t>(unique_t.size());
    std::vector<float> c_vecs(static_cast<size_t>(M * 16));
    for (int64_t m = 0; m < M; ++m) {
        const double tc = std::clamp(static_cast<double>(unique_t[static_cast<size_t>(m)]), 0.0, 1.0);
        const double pos = tc * 4096.0;
        const int64_t i0 = std::min<int64_t>(static_cast<int64_t>(std::floor(pos)), 4095);
        const float alpha = static_cast<float>(pos - static_cast<double>(i0));
        const float* r0 = adaln_t_table_.data() + static_cast<size_t>(i0 * 16);
        const float* r1 = adaln_t_table_.data() + static_cast<size_t>((i0 + 1) * 16);
        float* dst = c_vecs.data() + static_cast<size_t>(m * 16);
        for (int k = 0; k < 16; ++k) dst[k] = r0[k] + alpha * (r1[k] - r0[k]);
    }
    const int nblk = static_cast<int>(blocks_.size());
    const int nt = std::clamp(static_cast<int>(std::thread::hardware_concurrency()), 1, std::min(8, std::max(1, nblk)));
    auto work = [&](int tid) {
        for (int bi = tid; bi < nblk; bi += nt) {
            const Block& blk = blocks_[static_cast<size_t>(bi)];
            float* base = out_all + static_cast<int64_t>(bi) * layer_stride;
            const auto* wf = reinterpret_cast<const float*>(blk.adaln_w_raw);
            const auto* bf = reinterpret_cast<const float*>(blk.adaln_b_raw);
            const auto* w16 = reinterpret_cast<const uint16_t*>(blk.adaln_w_raw);
            const auto* b16 = reinterpret_cast<const uint16_t*>(blk.adaln_b_raw);
            for (int64_t m = 0; m < M; ++m) {
                const float* cv = c_vecs.data() + static_cast<size_t>(m * 16);
                float* dst = base + m * N;
                if (blk.adaln_w_f32 && blk.adaln_b_f32) {
                    for (int64_t n = 0; n < N; ++n) {
                        const float* wr = wf + n * 16;
                        float acc = bf[n];
                        for (int k = 0; k < 16; ++k) acc += wr[k] * cv[k];
                        dst[n] = acc;
                    }
                } else {
                    for (int64_t n = 0; n < N; ++n) {
                        float acc = blk.adaln_b_f32 ? bf[n] : kernels::f32_from_bf16(b16[n]);
                        if (blk.adaln_w_f32) {
                            const float* wr = wf + n * 16;
                            for (int k = 0; k < 16; ++k) acc += wr[k] * cv[k];
                        } else {
                            const uint16_t* wr = w16 + n * 16;
                            for (int k = 0; k < 16; ++k) acc += kernels::f32_from_bf16(wr[k]) * cv[k];
                        }
                        dst[n] = acc;
                    }
                }
            }
        }
    };
    if (nt <= 1) {
        work(0);
    } else {
        std::vector<std::thread> th;
        th.reserve(static_cast<size_t>(nt - 1));
        for (int t = 1; t < nt; ++t) th.emplace_back(work, t);
        work(0);
        for (std::thread& t : th) t.join();
    }
}

DitOut PH3ImageDit::run_mat(const MatMeta& m, const uint8_t* blk_dev, const uint16_t* x16, const float* rs, float* y,
                            int64_t rows, bool same_input, bool unpack_w4, bool defer, int8_t* w8_dst,
                            uint16_t* w16_dst, const float* pre_sx) {
    if (rows <= 0) return rows_of(y, m.n);
    if (m.kind == MatKind::w4a8) {
        const auto* codes = reinterpret_cast<const int8_t*>(blk_dev + m.off_w);
        const uint8_t* s_rel = blk_dev + m.off_s1;
        const auto* s_ch = reinterpret_cast<const float*>(blk_dev + m.off_s2);
        const auto* cb = reinterpret_cast<const float*>(blk_dev + m.off_cb);
        if (w8_usable_) {
            const float* sx = pre_sx != nullptr ? pre_sx : prod_.in.take(x16, rs, rows, m.k, same_input, s_);
            const bool no_lora = m.dit_w.baked || m.dit_w.lora == nullptr;
            if (defer && no_lora && m.group == 16 && m.k % 64 == 0 && comfy_w4a8_fused_usable(s_) &&
                kernels::i8_gemm_ok(s_)) {
                ComfyW4A8GemmArgs a;
                a.x8 = prod_.in.q;
                a.sx = sx;
                a.codes = codes;
                a.s_rel = s_rel;
                a.s_channel = s_ch;
                a.codebook = cb;
                a.out = y;
                a.T = rows;
                a.N = m.n;
                a.K = m.k;
                a.group = m.group;
                a.ldy = m.n;
                a.bf16_out = true;
                a.reuse_x = same_input;
                a.scratch = w8_unpack_;
                a.scratch_bytes = w8_unpack_bytes_;
                comfy_w4a8_gemm(a, s_);
                DitOut out;
                out.bf = reinterpret_cast<const uint16_t*>(y);
                out.C = m.n;
                return out;
            }
            int8_t* u8 = w8_dst != nullptr ? w8_dst : w8_unpack_;
            if (unpack_w4) comfy_w4a8_dequant_i8(codes, s_rel, cb, 0, m.n, m.n, m.k, m.group, u8, s_);
            DitProduct p;
            p.w = &m.dit_w;
            p.d = blk_dev + m.off_w;
            p.x16 = x16;
            p.rs = rs;
            p.x8 = prod_.in.q;
            p.sx = sx;
            p.w8 = u8;
            p.sw = s_ch;
            p.y = y;
            p.T = rows;
            p.defer = defer;
            p.same_input = same_input;
            return prod_.run(p);
        }
        // Non-W8A8 device fallback: dequantize w4a8 to rotated FP16 weight, rotate FP16 activations, run FP16 GEMM.
        uint16_t* u16 = w16_dst != nullptr ? w16_dst : w16_unpack_;
        if (unpack_w4) comfy_w4a8_dequant16(codes, s_rel, s_ch, cb, 0, m.n, m.n, m.k, m.group, u16, s_);
        if (m.rotate == kQiRotate) regular256_f16(x16, h16_rot_, rows, m.k, s_);
        const uint16_t* xin = m.rotate == kQiRotate ? h16_rot_ : x16;
        gemm_.f16(xin, u16, y, rows, m.n, m.k, m.n);
        LoraLayer* lora = m.dit_w.baked ? nullptr : m.dit_w.lora;
        const float* col = lora != nullptr && lora->has_base() ? lora->base() : nullptr;
        dit_rows::rows_back(y, rs, nullptr, rows, m.n, s_, col);
        if (lora != nullptr) {
            prod_.lora.ensure(rows, act_allocs_, s_, "image engine (P-H3-Image DiT)");
            lora->add(x16, rows, y, m.n, 0, m.n, rs, gemm_, prod_.lora.f32, prod_.lora.f16, s_);
        }
        return rows_of(y, m.n);
    }
    if (m.kind == MatKind::int8_convrot) {
        if (w8_usable_) {
            DitProduct p;
            p.w = &m.dit_w;
            p.d = blk_dev + m.off_w;
            p.x16 = x16;
            p.rs = rs;
            p.x8 = prod_.in.q;
            p.sx = pre_sx != nullptr ? pre_sx : prod_.in.take(x16, rs, rows, m.k, same_input, s_);
            p.w8 = reinterpret_cast<const int8_t*>(blk_dev + m.off_w);
            p.sw = reinterpret_cast<const float*>(blk_dev + m.off_s1);
            p.y = y;
            p.T = rows;
            p.defer = defer;
            p.same_input = same_input;
            return prod_.run(p);
        }
        // Non-W8A8 device fallback
        uint16_t* u16 = w16_dst != nullptr ? w16_dst : w16_unpack_;
        const auto* w8 = reinterpret_cast<const int8_t*>(blk_dev + m.off_w);
        const auto* sw = reinterpret_cast<const float*>(blk_dev + m.off_s1);
        if (unpack_w4) comfy_int8_dequant16(w8, sw, 0, m.n, m.n, m.k, u16, s_);
        if (m.rotate == kQiRotate) regular256_f16(x16, h16_rot_, rows, m.k, s_);
        const uint16_t* xin = m.rotate == kQiRotate ? h16_rot_ : x16;
        gemm_.f16(xin, u16, y, rows, m.n, m.k, m.n);
        LoraLayer* lora = m.dit_w.baked ? nullptr : m.dit_w.lora;
        const float* col = lora != nullptr && lora->has_base() ? lora->base() : nullptr;
        dit_rows::rows_back(y, rs, nullptr, rows, m.n, s_, col);
        if (lora != nullptr) {
            prod_.lora.ensure(rows, act_allocs_, s_, "image engine (P-H3-Image DiT)");
            lora->add(x16, rows, y, m.n, 0, m.n, rs, gemm_, prod_.lora.f32, prod_.lora.f16, s_);
        }
        return rows_of(y, m.n);
    }
    // FP16 weight
    return prod_.run(x16, rs, m.dit_w, blk_dev, y, rows, nullptr, false, defer);
}

void PH3ImageDit::refine_text(const float* text_5120, int64_t L_text, std::vector<float>& out_5376) {
    if (L_text <= 0) {
        out_5376.clear();
        return;
    }
    if (dry_) {
        out_5376.assign(static_cast<size_t>(L_text * kHidden), 0.f);
        return;
    }
    // Temporary allocations for condition_proj + 2 token_refiner blocks, all freed before returning.
    std::vector<void*> tmp_allocs;
    auto cleanup = [&] {
        if (s_ != nullptr) gpu::stream_sync(s_);
        for (void* p : tmp_allocs) gpu::free(p);
        tmp_allocs.clear();
    };
    try {
        const char* what = "image engine (P-H3-Image refiner)";
        // 1) condition_proj: [L_text, 5120] -> [L_text, 5376]
        std::vector<float> cw, cb, fnw;
        read_f32_or_bf16(*file_, pref("condition_proj.weight"), cw);
        read_f32_or_bf16(*file_, pref("condition_proj.bias"), cb);
        read_f32_or_bf16(*file_, pref("token_refiner.final_norm.weight"), fnw);
        std::vector<uint16_t> cw16(cw.size());
        for (size_t i = 0; i < cw.size(); ++i) cw16[i] = kernels::f16_from_f32(std::clamp(cw[i], -65504.f, 65504.f));

        float* t_in = alloc<float>(tmp_allocs, L_text * kTextDim, what);
        uint16_t* t_in16 = alloc<uint16_t>(tmp_allocs, L_text * kTextDim, what);
        float* t_rs = alloc<float>(tmp_allocs, L_text, what);
        uint16_t* cw16_d = alloc<uint16_t>(tmp_allocs, kHidden * kTextDim, what);
        float* cb_d = alloc<float>(tmp_allocs, kHidden, what);
        float* y_f32 = alloc<float>(tmp_allocs, L_text * kHidden, what);
        uint16_t* x_bf = alloc<uint16_t>(tmp_allocs, L_text * kHidden, what);
        gpu::copy(t_in, text_5120, static_cast<size_t>(L_text * kTextDim) * 4u);
        gpu::copy(cw16_d, cw16.data(), cw16.size() * 2u);
        gpu::copy(cb_d, cb.data(), cb.size() * 4u);

        dit_rows::rows16(dit_rows::Plain{t_in, kTextDim}, L_text, kTextDim, t_in16, t_rs, s_);
        gemm_.f16(t_in16, cw16_d, y_f32, L_text, kHidden, kTextDim, kHidden);
        LoraLayer* cond_lora = cond_ditw_.lora;
        const float* cond_col = cond_lora != nullptr && cond_lora->has_base() ? cond_lora->base() : nullptr;
        dit_rows::rows_back(y_f32, t_rs, cb_d, L_text, kHidden, s_, cond_col);
        if (cond_lora != nullptr) {
            prod_.lora.ensure(L_text, tmp_allocs, s_, what);
            cond_lora->add(t_in16, L_text, y_f32, kHidden, 0, kHidden, t_rs, gemm_, prod_.lora.f32, prod_.lora.f16, s_);
            prod_.lora.drop_buffers(tmp_allocs);
        }
        f32_to_bf16(y_f32, x_bf, L_text * kHidden, s_);

        // Scratch for refiner blocks
        const int64_t LP = qi_attn_rows(L_text);
        uint16_t* rq16 = alloc<uint16_t>(tmp_allocs, LP * kInner, what);
        uint16_t* rk16 = alloc<uint16_t>(tmp_allocs, LP * kInner, what);
        uint16_t* rv16 = alloc<uint16_t>(tmp_allocs, LP * kInner, what);
        uint16_t* ro16 = alloc<uint16_t>(tmp_allocs, LP * kInner, what);
        if (LP > L_text) {
            const size_t pad = static_cast<size_t>((LP - L_text) * kInner) * 2u;
            gpu::memset_async(rq16 + L_text * kInner, 0, pad, s_);
            gpu::memset_async(rk16 + L_text * kInner, 0, pad, s_);
            gpu::memset_async(rv16 + L_text * kInner, 0, pad, s_);
        }
        uint16_t* rh16 = alloc<uint16_t>(tmp_allocs, L_text * kInter, what);
        uint16_t* rh16_rot = !w8_usable_ ? alloc<uint16_t>(tmp_allocs, L_text * kInter, what) : nullptr;
        float* rrs = alloc<float>(tmp_allocs, L_text, what);
        float* ry = alloc<float>(tmp_allocs, L_text * 2 * kInter, what);
        int8_t* rx8 = w8_usable_ ? alloc<int8_t>(tmp_allocs, L_text * kInter + 2 * L_text * 4, what) : nullptr;
        uint16_t* rw16 = !w8_usable_ ? alloc<uint16_t>(tmp_allocs, 2 * kInter * kHidden, what) : nullptr;
        int8_t* rw8_u = (w8_usable_ && has_w4a8_) ? alloc<int8_t>(tmp_allocs, 2 * kInter * kHidden, what) : nullptr;

        DitI8Input saved_in = prod_.in;
        uint16_t* saved_rot = h16_rot_;
        uint16_t* saved_w16 = w16_unpack_;
        int8_t* saved_w8 = w8_unpack_;
        size_t saved_w8_bytes = w8_unpack_bytes_;
        if (w8_usable_) {
            prod_.in.q = rx8;
            prod_.in.rows = L_text;
            prod_.in.cols = kInter;
            prod_.in.regular = true;
            w8_unpack_ = rw8_u;
            w8_unpack_bytes_ = rw8_u != nullptr ? static_cast<size_t>(2 * kInter * kHidden) : 0;
        } else {
            h16_rot_ = rh16_rot;
            w16_unpack_ = rw16;
        }

        // Run each refiner block (load one block at a time, run, free)
        for (size_t r = 0; r < refiner_.size(); ++r) {
            RefinerBlock& rb = refiner_[r];
            uint64_t off = 0;
            for (MatMeta* m : {&rb.qkv, &rb.out, &rb.fc1, &rb.fc2}) {
                m->off_w = off;
                m->dit_w.d = reinterpret_cast<const void*>(static_cast<uintptr_t>(off));
                if (m->kind == MatKind::w4a8) {
                    const uint64_t w_sz = align256(static_cast<uint64_t>(m->n) * static_cast<uint64_t>(m->k / 2));
                    const uint64_t sr_sz =
                        align256(static_cast<uint64_t>(m->n) * static_cast<uint64_t>(m->k / m->group));
                    const uint64_t sc_sz = align256(static_cast<uint64_t>(m->n) * 4u);
                    m->off_s1 = off + w_sz;
                    m->off_s2 = m->off_s1 + sr_sz;
                    m->off_cb = m->off_s2 + sc_sz;
                } else if (m->kind == MatKind::int8_convrot) {
                    m->off_s1 = off + static_cast<uint64_t>(m->n) * static_cast<uint64_t>(m->k);
                }
                off += pack_mat_bytes(*m);
            }
            const uint64_t off_n1 = off;
            off += align256(static_cast<uint64_t>(kHidden) * 4u);
            const uint64_t off_n2 = off;
            off += align256(static_cast<uint64_t>(kHidden) * 4u);
            const uint64_t off_nq = off;
            off += align256(static_cast<uint64_t>(kHeadDim) * 4u);
            const uint64_t off_nk = off;
            off += align256(static_cast<uint64_t>(kHeadDim) * 4u);

            std::vector<uint8_t> hbuf(static_cast<size_t>(off), 0);
            pack_mat_host(rb.qkv, hbuf.data());
            pack_mat_host(rb.out, hbuf.data());
            pack_mat_host(rb.fc1, hbuf.data());
            pack_mat_host(rb.fc2, hbuf.data());
            std::vector<float> nv;
            read_f32_or_bf16(*file_, rb.n1_name, nv);
            std::memcpy(hbuf.data() + off_n1, nv.data(), static_cast<size_t>(kHidden) * 4u);
            read_f32_or_bf16(*file_, rb.n2_name, nv);
            std::memcpy(hbuf.data() + off_n2, nv.data(), static_cast<size_t>(kHidden) * 4u);
            read_f32_or_bf16(*file_, rb.nq_name, nv);
            std::memcpy(hbuf.data() + off_nq, nv.data(), static_cast<size_t>(kHeadDim) * 4u);
            read_f32_or_bf16(*file_, rb.nk_name, nv);
            std::memcpy(hbuf.data() + off_nk, nv.data(), static_cast<size_t>(kHeadDim) * 4u);

            uint8_t* bdev = nullptr;
            if (!gpu::alloc_device(reinterpret_cast<void**>(&bdev), static_cast<size_t>(off)))
                throw std::runtime_error("image engine (P-H3-Image refiner): OOM allocating refiner block");
            gpu::copy(bdev, hbuf.data(), static_cast<size_t>(off));

            const auto* n1_d = reinterpret_cast<const float*>(bdev + off_n1);
            const auto* n2_d = reinterpret_cast<const float*>(bdev + off_n2);
            const auto* nq_d = reinterpret_cast<const float*>(bdev + off_nq);
            const auto* nk_d = reinterpret_cast<const float*>(bdev + off_nk);

            // Attention (no RoPE, QK RMSNorm)
            dit_rows::rows16(dit_rows::RmsAffineOf<uint16_t>{x_bf, n1_d, nullptr, nullptr, kHidden, kEps, false},
                             L_text, kHidden, rh16, rrs, s_);
            run_mat(rb.qkv, bdev, rh16, rrs, ry, L_text, false, true);
            DitOut dq = rows_of(ry, 3 * kInner);
            DitOut dk = rows_of(ry + kInner, 3 * kInner);
            DitOut dv = rows_of(ry + 2 * kInner, 3 * kInner);
            dit_rows::qk_rope16(dq, dk, dv, nq_d, nk_d, nullptr, nullptr, nullptr, L_text, kHeads, kHeadDim, true, rq16,
                                rk16, rv16, s_, kEps, 0);
            qi_attention(rq16, rk16, rv16, L_text, kHeads, kHeadDim, 0, ro16, s_);
            run_mat(rb.out, bdev, ro16, nullptr, ry, L_text, false, true);
            add_bf16_inplace(x_bf, ry, L_text * kHidden, s_);

            // SwiGLU MLP
            dit_rows::rows16(dit_rows::RmsAffineOf<uint16_t>{x_bf, n2_d, nullptr, nullptr, kHidden, kEps, false},
                             L_text, kHidden, rh16, rrs, s_);
            run_mat(rb.fc1, bdev, rh16, rrs, ry, L_text, false, true);
            dit_rows::rows16(dit_rows::SwiGlu{rows_of(ry, 2 * kInter), kInter}, L_text, kInter, rh16, rrs, s_);
            run_mat(rb.fc2, bdev, rh16, rrs, ry, L_text, false, true);
            add_bf16_inplace(x_bf, ry, L_text * kHidden, s_);

            gpu::stream_sync(s_);
            gpu::free(bdev);
        }

        prod_.in = saved_in;
        h16_rot_ = saved_rot;
        w16_unpack_ = saved_w16;
        w8_unpack_ = saved_w8;
        w8_unpack_bytes_ = saved_w8_bytes;

        // Final RMSNorm of token_refiner
        float* fnw_d = alloc<float>(tmp_allocs, kHidden, what);
        gpu::copy(fnw_d, fnw.data(), fnw.size() * 4u);
        float* zero_d = alloc<float>(tmp_allocs, kHidden, what);
        gpu::memset_async(zero_d, 0, static_cast<size_t>(kHidden) * 4u, s_);
        final_rms_mod(x_bf, fnw_d, zero_d, zero_d, L_text, kHidden, kEps, y_f32, s_);
        gpu::stream_sync(s_);
        out_5376.resize(static_cast<size_t>(L_text * kHidden));
        gpu::copy(out_5376.data(), y_f32, out_5376.size() * 4u);
        cleanup();
    } catch (...) {
        cleanup();
        throw;
    }
}

void PH3ImageDit::ensure_rope_and_tags(int64_t T, int64_t L_text, int64_t lat_h, int64_t lat_w,
                                       const std::vector<PH3ImageRefLatent>& refs,
                                       const std::vector<int32_t>& text_tags, float t_v, float t_a, float t_ref,
                                       std::vector<float>& unique_t, std::vector<int32_t>& mod_idx_host,
                                       int64_t& video_row0, int64_t& audio_row0) {
    // 1) Unique sorted timesteps (same order as ComfyUI model.py lines 776-779)
    unique_t.clear();
    auto add_t = [&](float v) {
        for (float u : unique_t)
            if (u == v) return;
        unique_t.push_back(v);
    };
    add_t(t_v);
    add_t(t_a);
    if (!refs.empty()) add_t(t_ref);
    std::sort(unique_t.begin(), unique_t.end());
    auto t_row = [&](float v) -> int32_t {
        for (size_t i = 0; i < unique_t.size(); ++i)
            if (unique_t[i] == v) return static_cast<int32_t>(i);
        return 0;
    };

    // 2) Modality row index per token: t_row * 3 + tag (0=visual, 1=text, 2=audio)
    mod_idx_host.resize(static_cast<size_t>(T));
    int64_t row = 0;
    const int32_t tv_base = t_row(t_v) * 3;
    for (int64_t i = 0; i < L_text; ++i) {
        const int32_t tag = (i < static_cast<int64_t>(text_tags.size())) ? text_tags[static_cast<size_t>(i)] : 1;
        mod_idx_host[static_cast<size_t>(row++)] = tv_base + tag;
    }
    const int32_t tref_row = t_row(t_ref) * 3 + 0;
    for (const PH3ImageRefLatent& r : refs) {
        const int64_t n = (r.lat_h / 2) * (r.lat_w / 2);
        for (int64_t i = 0; i < n; ++i) mod_idx_host[static_cast<size_t>(row++)] = tref_row;
    }
    audio_row0 = row;
    const int32_t ta_row = t_row(t_a) * 3 + 2;
    for (int64_t i = 0; i < kAudioRows; ++i) mod_idx_host[static_cast<size_t>(row++)] = ta_row;
    video_row0 = row;
    const int32_t tv_vis = tv_base + 0;
    const int64_t n_vid = (lat_h / 2) * (lat_w / 2);
    for (int64_t i = 0; i < n_vid; ++i) mod_idx_host[static_cast<size_t>(row++)] = tv_vis;

    gpu::copy(mod_idx_dev_, mod_idx_host.data(), static_cast<size_t>(T) * sizeof(int32_t));

    // 3) Check cached 3-axis RoPE cos/sin table
    std::vector<std::pair<int64_t, int64_t>> rshapes;
    rshapes.reserve(refs.size());
    for (const PH3ImageRefLatent& r : refs) rshapes.emplace_back(r.lat_h, r.lat_w);
    if (rope_T_ == T && rope_L_ == L_text && rope_H_ == lat_h && rope_W_ == lat_w && rope_refs_ == rshapes) return;

    // Build [T, 3] float64 position_ids matching ComfyUI PackedLayout
    std::vector<double> pos(static_cast<size_t>(T * 3), 0.0);
    int64_t p = 0;
    for (int64_t i = 0; i < L_text; ++i) {
        pos[static_cast<size_t>(p * 3 + 0)] = static_cast<double>(i);
        ++p;
    }
    double cursor = static_cast<double>(L_text);
    for (const PH3ImageRefLatent& r : refs) {
        const double area = std::sqrt(static_cast<double>(r.lat_h * r.lat_w));
        const auto hg = axis_from_sqrt_area(r.lat_h, 2, area);
        const auto wg = axis_from_sqrt_area(r.lat_w, 2, area);
        for (double hv : hg) {
            for (double wv : wg) {
                pos[static_cast<size_t>(p * 3 + 0)] = cursor;
                pos[static_cast<size_t>(p * 3 + 1)] = hv;
                pos[static_cast<size_t>(p * 3 + 2)] = wv;
                ++p;
            }
        }
        cursor += 1.0;
    }
    const double area_t = std::sqrt(static_cast<double>(lat_h * lat_w));
    const auto hg_t = axis_from_sqrt_area(lat_h, 2, area_t);
    const auto wg_t = axis_from_sqrt_area(lat_w, 2, area_t);
    const double w_low = wg_t.front(), w_high = wg_t.back();
    // Audio 4 rows: channel-major [ch0 t0, ch0 t1, ch1 t0, ch1 t1]
    for (int ch = 0; ch < 2; ++ch) {
        for (int tt = 0; tt < kAudioT; ++tt) {
            pos[static_cast<size_t>(p * 3 + 0)] = cursor + static_cast<double>(tt);
            pos[static_cast<size_t>(p * 3 + 1)] = 0.0;
            pos[static_cast<size_t>(p * 3 + 2)] = (ch == 0) ? w_low : w_high;
            ++p;
        }
    }
    // Target video rows
    for (double hv : hg_t) {
        for (double wv : wg_t) {
            pos[static_cast<size_t>(p * 3 + 0)] = cursor;
            pos[static_cast<size_t>(p * 3 + 1)] = hv;
            pos[static_cast<size_t>(p * 3 + 2)] = wv;
            ++p;
        }
    }

    // Build cos/sin tables [T][64] (first 48 = t[16], h[16], w[16]; rest unused)
    constexpr int64_t kHalf = kHeadDim / 2;   // 64
    std::vector<float> cos_h(static_cast<size_t>(T * kHalf), 1.f);
    std::vector<float> sin_h(static_cast<size_t>(T * kHalf), 0.f);
    for (int64_t i = 0; i < T; ++i) {
        const float pt = static_cast<float>(pos[static_cast<size_t>(i * 3 + 0)]);
        const float ph = static_cast<float>(pos[static_cast<size_t>(i * 3 + 1)]);
        const float pw = static_cast<float>(pos[static_cast<size_t>(i * 3 + 2)]);
        float* cr = cos_h.data() + static_cast<size_t>(i * kHalf);
        float* sr = sin_h.data() + static_cast<size_t>(i * kHalf);
        for (int k = 0; k < 16; ++k) {
            const float inv = rope_inv_freq_[static_cast<size_t>(k)];
            const float at = pt * inv, ah = ph * inv, aw = pw * inv;
            cr[k] = std::cos(at);
            sr[k] = std::sin(at);
            cr[16 + k] = std::cos(ah);
            sr[16 + k] = std::sin(ah);
            cr[32 + k] = std::cos(aw);
            sr[32 + k] = std::sin(aw);
        }
    }
    gpu::copy(cos_dev_, cos_h.data(), cos_h.size() * sizeof(float));
    gpu::copy(sin_dev_, sin_h.data(), sin_h.size() * sizeof(float));
    rope_T_ = T;
    rope_L_ = L_text;
    rope_H_ = lat_h;
    rope_W_ = lat_w;
    rope_refs_ = std::move(rshapes);
}

void PH3ImageDit::step(const float* video_latent, int64_t lat_h, int64_t lat_w, const float* audio_latent,
                       const float* refined_text, int64_t L_text, const std::vector<int32_t>& text_tags,
                       const std::vector<PH3ImageRefLatent>& refs, uint64_t seed, float sigma, float shift_video,
                       float shift_audio, std::vector<float>& out_video_v, std::vector<float>& out_audio_v) {
    const int64_t n_vid = (lat_h / 2) * (lat_w / 2);
    int64_t n_refs = 0;
    for (const PH3ImageRefLatent& r : refs) n_refs += (r.lat_h / 2) * (r.lat_w / 2);
    const int64_t T = L_text + n_refs + kAudioRows + n_vid;
    if (dry_) {
        out_video_v.assign(static_cast<size_t>(24 * lat_h * lat_w), 0.f);
        out_audio_v.assign(static_cast<size_t>(kAudioCh * kAudioRows), 0.f);
        return;
    }

    ensure_activations(T);

    const float sigma_c = std::max(sigma, 1e-6f);
    const float t_v = 1.0f - sigma_c;
    const float t_a = 1.0f - static_cast<float>(time_shift_sigma(sigma_c, shift_video, shift_audio));
    const float t_ref = std::max(t_v, 0.999f);

    std::vector<float> unique_t;
    std::vector<int32_t> mod_idx_host;
    int64_t video_row0 = 0, audio_row0 = 0;
    ensure_rope_and_tags(T, L_text, lat_h, lat_w, refs, text_tags, t_v, t_a, t_ref, unique_t, mod_idx_host, video_row0,
                         audio_row0);

    // Pack and embed [text | ref_imgs | audio(4) | target_video] into x_bf16_ [T][5376].
    // 1) Text rows -> BF16
    {
        std::vector<uint16_t> tbf(static_cast<size_t>(L_text * kHidden));
        for (size_t i = 0; i < tbf.size(); ++i) tbf[i] = kernels::bf16_from_f32(refined_text[i]);
        gpu::copy(x_bf16_, tbf.data(), tbf.size() * sizeof(uint16_t));
    }
    // 2) Reference image rows (with per-ref noise augmentation 0.999 * r + 0.001 * N(0,1), seed restarted per ref)
    if (n_refs > 0) {
        std::vector<float> all_ref_rows;
        all_ref_rows.reserve(static_cast<size_t>(n_refs * kVideoPatchDim));
        for (const PH3ImageRefLatent& r : refs) {
            std::vector<float> rows;
            patchify_video(r.data.data(), r.lat_h, r.lat_w, rows);
            std::mt19937_64 rng(seed);
            std::normal_distribution<float> gauss(0.f, 1.f);
            for (float& v : rows) v = 0.999f * v + 0.001f * gauss(rng);
            all_ref_rows.insert(all_ref_rows.end(), rows.begin(), rows.end());
        }
        // Upload in chunks through y_buf_ and project with video_patch_proj
        const int64_t max_rows = (std::min<int64_t>(T, band_cap_) * 2 * kInter) / kVideoPatchDim;
        int64_t done = 0;
        while (done < n_refs) {
            const int64_t cnt = std::min(max_rows, n_refs - done);
            gpu::copy(y_buf_, all_ref_rows.data() + done * kVideoPatchDim,
                      static_cast<size_t>(cnt * kVideoPatchDim) * sizeof(float));
            f32_linear_to_bf16(y_buf_, vpatch_w_, vpatch_b_, cnt, kHidden, kVideoPatchDim,
                               x_bf16_ + (L_text + done) * kHidden, s_);
            gpu::stream_sync(s_);
            done += cnt;
        }
    }
    // 3) Audio 4 rows: pack_audio [32, 2, 2] -> [4, 32]
    {
        std::vector<float> arows(static_cast<size_t>(kAudioRows * kAudioCh));
        for (int ch = 0; ch < 2; ++ch)
            for (int tt = 0; tt < kAudioT; ++tt)
                for (int c = 0; c < kAudioCh; ++c)
                    arows[static_cast<size_t>((ch * kAudioT + tt) * kAudioCh + c)] =
                        audio_latent[static_cast<int64_t>(c) * 4 + ch * kAudioT + tt];
        gpu::copy(y_buf_, arows.data(), arows.size() * sizeof(float));
        f32_linear_to_bf16(y_buf_, apatch_w_, apatch_b_, kAudioRows, kHidden, kAudioCh,
                           x_bf16_ + audio_row0 * kHidden, s_);
        gpu::stream_sync(s_);
    }
    // 4) Target video rows
    {
        std::vector<float> vrows;
        patchify_video(video_latent, lat_h, lat_w, vrows);
        const int64_t max_rows = (std::min<int64_t>(T, band_cap_) * 2 * kInter) / kVideoPatchDim;
        int64_t done = 0;
        while (done < n_vid) {
            const int64_t cnt = std::min(max_rows, n_vid - done);
            gpu::copy(y_buf_, vrows.data() + done * kVideoPatchDim,
                      static_cast<size_t>(cnt * kVideoPatchDim) * sizeof(float));
            f32_linear_to_bf16(y_buf_, vpatch_w_, vpatch_b_, cnt, kHidden, kVideoPatchDim,
                               x_bf16_ + (video_row0 + done) * kHidden, s_);
            gpu::stream_sync(s_);
            done += cnt;
        }
    }

    // Precompute all 50 blocks' AdaLN modulation tables in parallel into page-locked host memory once per step,
    // then stream each block's slice asynchronously on s_ so the GPU never drains between blocks.
    const int64_t layer_mod_floats = static_cast<int64_t>(unique_t.size()) * 3 * 6 * kHidden;
    const size_t layer_mod_bytes = static_cast<size_t>(layer_mod_floats) * sizeof(float);
    const size_t total_mod_bytes = blocks_.size() * layer_mod_bytes;
    float* mod_all_host = nullptr;
    if (total_mod_bytes > 0) {
        if (mod_host_pinned_ == nullptr || mod_host_pinned_bytes_ < total_mod_bytes) {
            if (mod_host_pinned_ != nullptr) {
                gpu::stream_sync(s_);
                gpu::free(mod_host_pinned_);
                mod_host_pinned_ = nullptr;
                mod_host_pinned_bytes_ = 0;
            }
            const size_t cap_bytes = blocks_.size() * size_t{9} * size_t{6} * static_cast<size_t>(kHidden) * sizeof(float);
            const size_t want_bytes = std::max(total_mod_bytes, cap_bytes);
            if (gpu::alloc_host(reinterpret_cast<void**>(&mod_host_pinned_), want_bytes)) {
                mod_host_pinned_bytes_ = want_bytes;
            }
        }
        if (mod_host_pinned_ != nullptr) {
            mod_all_host = mod_host_pinned_;
        } else {
            mod_host_fallback_.resize(blocks_.size() * static_cast<size_t>(layer_mod_floats));
            mod_all_host = mod_host_fallback_.data();
        }
        eval_adaln_all_blocks(unique_t, mod_all_host, layer_mod_floats);
        // Upload all 50 blocks' AdaLN tables once before the block loop so no per-block H2D copies sit on the
        // compute stream s_ (per-block H2D on s_ head-of-line blocks single-CE GPUs and prevents LayerStream
        // prefetch on copy_ from overlapping with resident compute).
        const size_t total_mod_floats = blocks_.size() * static_cast<size_t>(layer_mod_floats);
        if (mod_dev_floats_ < total_mod_floats) {
            gpu::stream_sync(s_);
            release(act_allocs_, mod_dev_);
            mod_dev_ = alloc<float>(act_allocs_, static_cast<int64_t>(total_mod_floats),
                                    "image engine (P-H3-Image DiT act)");
            mod_dev_floats_ = total_mod_floats;
        }
        gpu::copy_async(mod_dev_, mod_all_host, total_mod_bytes, s_, "adaln", -1);
    }

    // 50 Transformer blocks with LayerStream + fused W8A8 & wide banded QKV / O / MLP
    const int64_t nb_cap = std::min<int64_t>(T, band_cap_);
    const int64_t sx_stride = 2 * nb_cap;
    int sx_slot = 0;
    auto next_sx = [&]() -> float* {
        sx_slot ^= 1;
        return sx_wide_ + static_cast<int64_t>(sx_slot) * sx_stride;
    };
    auto can_fuse_i8 = [&](const MatMeta& m) {
        return w8_usable_ && (m.kind == MatKind::w4a8 || m.kind == MatKind::int8_convrot) &&
               (m.dit_w.baked || m.dit_w.lora == nullptr);
    };
    // Keep non-final bands aligned to 128 rows so W8A8 MMA tiles avoid partial-wave overhead on every interior band.
    auto aligned128_band = [](int64_t total, int64_t cap) -> int64_t {
        if (total <= cap || cap <= 0) return std::max<int64_t>(total, 1);
        const int64_t a = (cap / 128) * 128;
        return a >= 128 ? a : cap;
    };

    for (int i = 0; i < static_cast<int>(blocks_.size()); ++i) {
        const Block& blk = blocks_[static_cast<size_t>(i)];
        const float* mod_i = mod_dev_ + static_cast<int64_t>(i) * layer_mod_floats;

        const uint8_t* bdev = blocks_stream_.begin(i);
        const auto* n1_d = reinterpret_cast<const float*>(bdev + blk.off_n1);
        const auto* n2_d = reinterpret_cast<const float*>(bdev + blk.off_n2);
        const auto* nq_d = reinterpret_cast<const float*>(bdev + blk.off_nq);
        const auto* nk_d = reinterpret_cast<const float*>(bdev + blk.off_nk);

        // Banded QKV + QK RMSNorm + 3-axis partial NeoX RoPE (n_rot = 96)
        const bool fuse_qkv = can_fuse_i8(blk.qkv);
        const int64_t cap_qkv = fuse_qkv
                                    ? std::min<int64_t>({T, sx_stride, (nb_cap * 2 * kInter) / (3 * kInner),
                                                         (nb_cap * kInter) / kHidden})
                                    : nb_cap;
        const int64_t band_qkv = aligned128_band(T, cap_qkv);
        for (int64_t r0 = 0; r0 < T; r0 += band_qkv) {
            const int64_t nb = std::min<int64_t>(band_qkv, T - r0);
            DitOut qkv_out;
            if (fuse_qkv) {
                float* sx = next_sx();
                kernels::rows_i8_of(
                    RmsModTaggedI8{x_bf16_ + r0 * kHidden, n1_d, mod_i, mod_idx_dev_ + r0, kHidden, 0, kEps}, nb,
                    kHidden, x8_buf_, sx, s_);
                qkv_out = run_mat(blk.qkv, bdev, nullptr, nullptr, y_buf_, nb, false, r0 == 0, /*defer=*/true,
                                  w8_unpack_, w16_unpack_, sx);
            } else {
                dit_rows::rows16(
                    RmsModTagged{x_bf16_ + r0 * kHidden, n1_d, mod_i, mod_idx_dev_ + r0, kHidden, 0, kEps}, nb,
                    kHidden, h16_, rs_, s_);
                qkv_out = run_mat(blk.qkv, bdev, h16_, rs_, y_buf_, nb, false, r0 == 0, /*defer=*/true, w8_unpack_,
                                  w16_unpack_);
            }
            DitOut dq = slice_cols(qkv_out, 0);
            DitOut dk = slice_cols(qkv_out, kInner);
            DitOut dv = slice_cols(qkv_out, 2 * kInner);
            dit_rows::qk_rope16(dq, dk, dv, nq_d, nk_d, cos_dev_ + r0 * (kHeadDim / 2), sin_dev_ + r0 * (kHeadDim / 2),
                                nullptr, nb, kHeads, kHeadDim, true, q16_ + r0 * kInner, k16_ + r0 * kInner,
                                v16_ + r0 * kInner, s_, kEps, kNRot);
        }

        // Full unmasked self-attention (56 heads x 128 dim)
        qi_attention(q16_, k16_, v16_, T, kHeads, kHeadDim, 0, o16_, s_);

        // Banded O-proj + gate_msa residual
        const bool fuse_o = can_fuse_i8(blk.out);
        const int64_t cap_o = fuse_o
                                  ? std::min<int64_t>({T, sx_stride, (nb_cap * 2 * kInter) / kHidden,
                                                       (nb_cap * kInter) / kInner})
                                  : nb_cap;
        const int64_t band_o = aligned128_band(T, cap_o);
        for (int64_t r0 = 0; r0 < T; r0 += band_o) {
            const int64_t nb = std::min<int64_t>(band_o, T - r0);
            DitOut o_out;
            if (fuse_o) {
                float* sx = next_sx();
                kernels::rows_i8(o16_ + r0 * kInner, false, nb, kInner, x8_buf_, sx, nullptr, s_, true);
                o_out = run_mat(blk.out, bdev, o16_ + r0 * kInner, nullptr, y_buf_, nb, false, r0 == 0, /*defer=*/true,
                                w8_unpack_, w16_unpack_, sx);
            } else {
                o_out = run_mat(blk.out, bdev, o16_ + r0 * kInner, nullptr, y_buf_, nb, false, r0 == 0, /*defer=*/true,
                                w8_unpack_, w16_unpack_);
            }
            gate_add_tagged(x_bf16_ + r0 * kHidden, o_out, mod_i, mod_idx_dev_ + r0, nb, kHidden, 2, s_);
        }

        // Banded SwiGLU MLP + gate_mlp residual (FC1 unpacks once into w8_unpack_, FC2 once into w8_unpack_2_)
        const bool fuse_fc1 = can_fuse_i8(blk.fc1);
        const bool fuse_fc2 = can_fuse_i8(blk.fc2);
        const int64_t band_mlp = aligned128_band(T, nb_cap);
        for (int64_t r0 = 0; r0 < T; r0 += band_mlp) {
            const int64_t nb = std::min<int64_t>(band_mlp, T - r0);
            DitOut fc1_out;
            if (fuse_fc1) {
                float* sx1 = next_sx();
                kernels::rows_i8_of(
                    RmsModTaggedI8{x_bf16_ + r0 * kHidden, n2_d, mod_i, mod_idx_dev_ + r0, kHidden, 3, kEps}, nb,
                    kHidden, x8_buf_, sx1, s_);
                fc1_out = run_mat(blk.fc1, bdev, nullptr, nullptr, y_buf_, nb, false, r0 == 0, /*defer=*/true,
                                  w8_unpack_, w16_unpack_, sx1);
            } else {
                dit_rows::rows16(
                    RmsModTagged{x_bf16_ + r0 * kHidden, n2_d, mod_i, mod_idx_dev_ + r0, kHidden, 3, kEps}, nb,
                    kHidden, h16_, rs_, s_);
                fc1_out = run_mat(blk.fc1, bdev, h16_, rs_, y_buf_, nb, false, r0 == 0, /*defer=*/true, w8_unpack_,
                                  w16_unpack_);
            }
            DitOut fc2_out;
            int8_t* fc2_w8 = w8_unpack_2_ != nullptr ? w8_unpack_2_ : w8_unpack_;
            uint16_t* fc2_w16 = w16_unpack_2_ != nullptr ? w16_unpack_2_ : w16_unpack_;
            const bool fc2_unpack = r0 == 0 || (w8_usable_ ? w8_unpack_2_ == nullptr : w16_unpack_2_ == nullptr);
            if (fuse_fc2) {
                float* sx2 = next_sx();
                kernels::rows_i8_of(SwiGluI8Vec{fc1_out, kInter}, nb, kInter, x8_buf_, sx2, s_);
                fc2_out = run_mat(blk.fc2, bdev, nullptr, nullptr, y_buf_, nb, false, fc2_unpack, /*defer=*/true,
                                  fc2_w8, fc2_w16, sx2);
            } else {
                dit_rows::rows16(dit_rows::SwiGlu{fc1_out, kInter}, nb, kInter, h16_, rs_, s_);
                fc2_out = run_mat(blk.fc2, bdev, h16_, rs_, y_buf_, nb, false, fc2_unpack, /*defer=*/true, fc2_w8,
                                  fc2_w16);
            }
            gate_add_tagged(x_bf16_ + r0 * kHidden, fc2_out, mod_i, mod_idx_dev_ + r0, nb, kHidden, 5, s_);
        }
        blocks_stream_.end(i);
    }

    // Final layer (video + audio)
    std::vector<float> fmod_host;
    eval_adaln(pref("final_layer.adaln_proj.linear.weight"), pref("final_layer.adaln_proj.linear.bias"), unique_t, 1, 2,
               fmod_host);
    gpu::stream_sync(s_);
    gpu::copy(mod_dev_, fmod_host.data(), fmod_host.size() * sizeof(float));

    auto t_row_idx = [&](float v) -> int64_t {
        for (size_t i = 0; i < unique_t.size(); ++i)
            if (unique_t[i] == v) return static_cast<int64_t>(i);
        return 0;
    };
    const int64_t tv_idx = t_row_idx(t_v);
    const int64_t ta_idx = t_row_idx(t_a);

    // Output video velocity (in bands so y_buf_ holds h_mod [nb][5376] and out [nb][96])
    std::vector<float> v_out_rows(static_cast<size_t>(n_vid * kVideoPatchDim));
    float* v_mod_buf = y_buf_;
    float* v_out_buf = y_buf_ + nb_cap * kHidden;
    for (int64_t r0 = 0; r0 < n_vid; r0 += nb_cap) {
        const int64_t nb = std::min<int64_t>(nb_cap, n_vid - r0);
        final_rms_mod(x_bf16_ + (video_row0 + r0) * kHidden, fnorm_w_, mod_dev_ + (tv_idx * 2 + 0) * kHidden,
                      mod_dev_ + (tv_idx * 2 + 1) * kHidden, nb, kHidden, kEps, v_mod_buf, s_);
        f32_linear_f32(v_mod_buf, vout_w_, vout_b_, nb, kVideoPatchDim, kHidden, v_out_buf, s_);
        gpu::stream_sync(s_);
        gpu::copy(v_out_rows.data() + r0 * kVideoPatchDim, v_out_buf,
                  static_cast<size_t>(nb * kVideoPatchDim) * sizeof(float));
    }
    unpatchify_video_neg(v_out_rows.data(), lat_h, lat_w, out_video_v);

    // Output audio velocity (4 rows)
    std::vector<float> a_out_rows(static_cast<size_t>(kAudioRows * kAudioCh));
    final_rms_mod(x_bf16_ + audio_row0 * kHidden, fnorm_w_, mod_dev_ + (ta_idx * 2 + 0) * kHidden,
                  mod_dev_ + (ta_idx * 2 + 1) * kHidden, kAudioRows, kHidden, kEps, v_mod_buf, s_);
    f32_linear_f32(v_mod_buf, aout_w_, aout_b_, kAudioRows, kAudioCh, kHidden, v_out_buf, s_);
    gpu::stream_sync(s_);
    gpu::copy(a_out_rows.data(), v_out_buf, a_out_rows.size() * sizeof(float));
    out_audio_v.resize(static_cast<size_t>(kAudioCh * kAudioRows));
    for (int ch = 0; ch < 2; ++ch)
        for (int tt = 0; tt < kAudioT; ++tt)
            for (int c = 0; c < kAudioCh; ++c)
                out_audio_v[static_cast<size_t>(static_cast<int64_t>(c) * 4 + ch * kAudioT + tt)] =
                    -a_out_rows[static_cast<size_t>((ch * kAudioT + tt) * kAudioCh + c)];
}

}  // namespace strata::image
