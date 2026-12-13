// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// tools/vision/strata_vision.cpp - the chat's picture reader: the vision encoder the image engine shares
// (strata/core/vision.hpp: Qwen3-VL's ViT and its merger from the model's mmproj GGUF), on the GPU with --gpu and on
// the CPU without (int8 products by default, BF16 with XESTRATA_VISION_CPU_I8=0, on --threads threads, default one a
// core).  The protocol is the one llama.cpp's mtmd reader spoke before it, so serve and the engines do not change:
//
//   xestrata-vision --mmproj <mmproj.gguf> [--model <text model, GGUF embedding_length checked if present>]
//                   [--gpu] [--gpu-pci ADDR] [--threads N] [--max-tokens N] [--min-tokens N]
//   xestrata-vision --selftest [--gpu] [--gpu-pci ADDR] [--threads N]
//
// Resident: prints "READY <n_embd>", then per stdin line
//   ENC <image path> <output path>                    ->  "OK <n_tokens> <nx> <ny> <ms>"  or  "ERR <message>"
//   ENCB <max> <min> <image path> <output path>       ->  same, with per-image budget (max <= startup --max-tokens)
//   QUIT
// The output file is  int32 {0x31455653 'SVE1', n_tokens, nx, ny, n_embd}  then float32 [n_tokens][n_embd], row i at
// grid position (x = i % nx, y = i / nx): the format the engines' GENI reads.
//
// The picture becomes the tokens mtmd's qwen3vl reader makes of it (the same grid, so the prompt's pads and the
// answers stay as they were): the sides to a multiple of patch * merge (32), the aspect kept, between --min-tokens
// and --max-tokens, Pillow's bicubic, RGB in -1 .. 1 (the mmproj's image mean and deviation of 0.5).
#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/runtime.hpp"
#include "strata/core/vision.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/cpu/bf16_gemm.hpp"
#include "strata/kernels/cpu/i8_gemm.hpp"
#include "strata/image/img_crop.hpp"
#include "strata/image/img_start.hpp"
#include "strata/image/pipeline.hpp"
#include "strata/image/qi_image_io.hpp"
#include "strata/platform/env.hpp"
#include "strata/prefill/gemm.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

namespace {

struct Size {
    int64_t w = 0, h = 0;
};

// llama.cpp's mtmd_image_preprocessor_dyn_size (calc_size_preserved_ratio, tools/mtmd/mtmd-image.cpp): the sides
// rounded to `align` (the patch times the merge), then shrunk below max_pixels or grown above min_pixels with the
// aspect kept: the grid a qwen3vl reader makes of a picture.  The limits are tokens (the server's --min/--max).
Size reader_size(int64_t width, int64_t height, int64_t align, int64_t min_tokens, int64_t max_tokens) {
    const int64_t patch_area = align * align;
    const int64_t min_pixels = std::max<int64_t>(0, min_tokens) * patch_area;
    const int64_t max_pixels = std::max<int64_t>(0, max_tokens) * patch_area;
    auto round_by = [align](double x) { return (int64_t) std::llround(x / (double) align) * align; };
    auto ceil_by = [align](double x) { return (int64_t) std::ceil(x / (double) align) * align; };
    auto floor_by = [align](double x) { return (int64_t) std::floor(x / (double) align) * align; };
    int64_t w = std::max<int64_t>(align, round_by((double) width));
    int64_t h = std::max<int64_t>(align, round_by((double) height));
    if (max_pixels > 0 && h * w > max_pixels) {
        const double beta = std::sqrt((double) height * (double) width / (double) max_pixels);
        h = std::max<int64_t>(align, floor_by((double) height / beta));
        w = std::max<int64_t>(align, floor_by((double) width / beta));
    } else if (min_pixels > 0 && h * w < min_pixels) {
        const double beta = std::sqrt((double) min_pixels / ((double) height * (double) width));
        h = ceil_by((double) height * beta);
        w = ceil_by((double) width * beta);
    }
    return {w, h};
}

// Near-square token grid whose area is at least `target` image tokens (exact whenever `target` has a factor within 4x
// of sqrt(target), e.g. 1152 = 36*32, 4608 = 72*64, 9216 = 96*96).  Used for GPU warm-up so Vision::grow() reserves
// enough work-buffer rows for the full rejection boundary (max_tokens + max_tokens / 8) before READY.
Size warm_grid(int64_t target, int64_t align) {
    const int64_t t = std::max<int64_t>(1, target);
    const int64_t root = std::max<int64_t>(1, (int64_t) std::floor(std::sqrt((double) t)));
    for (int64_t h = root; h >= std::max<int64_t>(1, root / 4); --h)
        if (t % h == 0) return {(t / h) * align, h * align};
    const int64_t h = std::max<int64_t>(1, (int64_t) std::ceil(std::sqrt((double) t)));
    const int64_t w = (t + h - 1) / h;
    return {w * align, h * align};
}

// The picture's planes [3][h][w] in -1 .. 1, the pixels mtmd's qwen3vl preprocessing makes of the same file: its
// img_tool::resize with PAD_CEIL (the hparams' default, and qwen3vl does not change it) scales the picture to fit the
// reader's size with its aspect kept - the sides to their ceilings, never past the target - and centres it on a canvas
// of the pad color (black).  The alpha is dropped: mtmd reads three channels.
std::vector<float> picture_planes(const std::vector<uint8_t>& rgba, int64_t width, int64_t height, const Size& size) {
    const float scale = std::min((float) size.w / (float) width, (float) size.h / (float) height);
    const int64_t new_w = std::min<int64_t>((int64_t) std::ceil((float) width * scale), size.w);
    const int64_t new_h = std::min<int64_t>((int64_t) std::ceil((float) height * scale), size.h);
    const strata::image::QiRef src{rgba, width, height};
    const strata::image::QiRef at =
        strata::image::pillow_resize(src, new_w, new_h, strata::image::Filter::bicubic);
    std::vector<uint8_t> canvas((size_t) (size.w * size.h * 4), 0);   // mtmd's pad color: black
    for (size_t i = 3; i < canvas.size(); i += 4) canvas[i] = 255;    // (the alpha plane is not read)
    const int64_t ox = (size.w - new_w) / 2, oy = (size.h - new_h) / 2;
    for (int64_t y = 0; y < new_h; ++y)
        std::memcpy(canvas.data() + (size_t) ((y + oy) * size.w + ox) * 4,
                    at.rgba.data() + (size_t) (y * new_w) * 4, (size_t) new_w * 4);
    return strata::image::image_planes(canvas, size.w, size.h, 3, strata::image::PlaneAlpha::Keep,
                                       strata::image::PlaneRange::Signed);
}

// "ENC <image> <out>": paths may contain spaces, so the image path ends at the last " " before the output path (as
// mtmd's reader read it; the server writes paths without spaces)
bool parse_enc(const std::string& line, std::string& img, std::string& out) {
    if (line.rfind("ENC ", 0) != 0) return false;
    const std::string rest = line.substr(4);
    const size_t sp = rest.rfind(' ');
    if (sp == std::string::npos || sp == 0) return false;
    img = rest.substr(0, sp);
    out = rest.substr(sp + 1);
    return !img.empty() && !out.empty();
}

bool parse_nonneg_int64(const std::string& s, int64_t& out) {
    if (s.empty()) return false;
    char* end = nullptr;
    errno = 0;
    const long long v = std::strtoll(s.c_str(), &end, 10);
    if (errno != 0 || end != s.c_str() + s.size() || v < 0) return false;
    out = (int64_t) v;
    return true;
}

// "ENCB <max> <min> <image> <out>": per-image token budget (max > 0, 0 <= min <= max; downward-only from startup max).
bool parse_encb(const std::string& line, int64_t& req_max, int64_t& req_min, std::string& img, std::string& out) {
    if (line.rfind("ENCB ", 0) != 0) return false;
    const std::string rest = line.substr(5);
    const size_t sp1 = rest.find(' ');
    if (sp1 == std::string::npos || sp1 == 0) return false;
    const size_t sp2 = rest.find(' ', sp1 + 1);
    if (sp2 == std::string::npos || sp2 == sp1 + 1) return false;
    if (!parse_nonneg_int64(rest.substr(0, sp1), req_max) ||
        !parse_nonneg_int64(rest.substr(sp1 + 1, sp2 - sp1 - 1), req_min))
        return false;
    if (req_max <= 0 || req_min > req_max) return false;
    const std::string paths = rest.substr(sp2 + 1);
    const size_t sp3 = paths.rfind(' ');
    if (sp3 == std::string::npos || sp3 == 0) return false;
    img = paths.substr(0, sp3);
    out = paths.substr(sp3 + 1);
    return !img.empty() && !out.empty();
}

// Header-only check of a text GGUF: when the file exists with a GGUF magic and "<arch>.embedding_length" is present,
// it must match the mmproj projection dimension. Non-GGUF or absent paths are skipped so non-GGUF formats and legacy
// configs keep working.
bool verify_text_model_embd(const std::string& model_path, int64_t expected_embd, std::string& err) {
    if (model_path.empty()) return true;
    std::FILE* f = std::fopen(model_path.c_str(), "rb");
    if (f == nullptr) return true;
    char magic[4]{};
    const size_t n = std::fread(magic, 1, 4, f);
    std::fclose(f);
    if (n != 4 || std::memcmp(magic, "GGUF", 4) != 0) return true;
    try {
        const strata::GgufFile g(model_path);
        const strata::MetaValue* a = g.get("general.architecture");
        if (a == nullptr || a->s.empty()) return true;
        const strata::MetaValue* e = g.get(a->s + ".embedding_length");
        if (e == nullptr || !e->is_num()) return true;
        const auto got = (int64_t) e->u;
        if (got != expected_embd) {
            err = "text model embedding_length " + std::to_string(got) + " != mmproj projection_dim " +
                  std::to_string(expected_embd);
            return false;
        }
        return true;
    } catch (const std::exception& ex) {
        err = std::string("cannot read model header: ") + ex.what();
        return false;
    }
}

// Deterministic synthetic mini Qwen3-VL mmproj GGUF (F32 / F16 / Q8_0 mixed) for --selftest.
struct SynthGgufWriter {
    std::vector<uint8_t> buf;
    void u32(uint32_t v) { put(&v, 4); }
    void u64(uint64_t v) { put(&v, 8); }
    void str(const std::string& s) {
        u64(s.size());
        put(s.data(), s.size());
    }
    void put(const void* p, size_t n) {
        const auto* b = reinterpret_cast<const uint8_t*>(p);
        buf.insert(buf.end(), b, b + n);
    }
};

std::vector<uint8_t> build_synth_mmproj_gguf(int64_t proj_dim, int64_t embd = 64, int64_t ffn = 128,
                                             int64_t layers = 2, int64_t heads = 4) {
    constexpr int64_t kPatch = 16, kMerge = 2, kPosN = 6;
    const int64_t kEmbd = embd, kFfn = ffn, kLayers = layers, kHeads = heads;
    uint32_t rng_state = 1u;
    auto rnd = [&](size_t n, float scale, float offset) {
        std::vector<float> v(n);
        for (float& x : v) {
            rng_state = rng_state * 1664525u + 1013904223u;
            const float u = (float) (rng_state >> 8) / (float) (1u << 23) - 1.0f;
            x = offset + scale * u;
        }
        return v;
    };
    auto encode = [](const std::vector<float>& v, uint32_t type) {
        std::vector<uint8_t> d;
        if (type == 0u) {
            d.resize(v.size() * 4);
            std::memcpy(d.data(), v.data(), d.size());
        } else if (type == 1u) {
            d.resize(v.size() * 2);
            for (size_t i = 0; i < v.size(); ++i) {
                const uint16_t h = strata::kernels::f16_from_f32(v[i]);
                std::memcpy(d.data() + i * 2, &h, 2);
            }
        } else {
            const size_t nb = v.size() / 32;
            d.resize(nb * 34);
            for (size_t b = 0; b < nb; ++b) {
                float amax = 0.0f;
                for (size_t j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(v[b * 32 + j]));
                const float dd = amax / 127.0f;
                const float inv_d = dd != 0.0f ? 1.0f / dd : 0.0f;
                const uint16_t h = strata::kernels::f16_from_f32(dd);
                std::memcpy(d.data() + b * 34, &h, 2);
                for (size_t j = 0; j < 32; ++j)
                    d[b * 34 + 2 + j] = (uint8_t) (int8_t) std::lround(v[b * 32 + j] * inv_d);
            }
        }
        return d;
    };
    struct TensorSpec {
        std::string name;
        std::vector<uint64_t> shape;
        uint32_t type = 0;
        std::vector<uint8_t> data;
    };
    std::vector<TensorSpec> ts;
    auto add = [&](const std::string& name, std::vector<uint64_t> shape, uint32_t type, float scale, float offset) {
        size_t n = 1;
        for (uint64_t d : shape) n *= (size_t) d;
        ts.push_back({name, std::move(shape), type, encode(rnd(n, scale, offset), type)});
    };
    const auto E = (uint64_t) kEmbd, P = (uint64_t) kPatch, F = (uint64_t) kFfn;
    const uint64_t E4 = E * (uint64_t) kMerge * (uint64_t) kMerge;
    const float pw = 2.0f / std::sqrt((float) (3 * P * P));
    add("v.patch_embd.weight", {P, P, 3, E}, 1u, pw, 0.0f);
    add("v.patch_embd.weight.1", {P, P, 3, E}, 1u, pw, 0.0f);
    add("v.patch_embd.bias", {E}, 0u, 0.05f, 0.0f);
    add("v.position_embd.weight", {E, (uint64_t) (kPosN * kPosN)}, 0u, 0.5f, 0.0f);
    for (int64_t l = 0; l < kLayers; ++l) {
        const std::string b = "v.blk." + std::to_string(l) + ".";
        const uint32_t tq = (l % 2 == 0) ? 8u : 1u;
        const uint32_t to = (l % 2 == 0) ? 1u : 8u;
        const uint32_t tu = (l % 2 == 0) ? 8u : 0u;
        const uint32_t td = (l % 2 == 0) ? 0u : 8u;
        add(b + "ln1.weight", {E}, 0u, 0.1f, 1.0f);
        add(b + "ln1.bias", {E}, 0u, 0.05f, 0.0f);
        add(b + "attn_qkv.weight", {E, 3 * E}, tq, 1.5f / std::sqrt((float) E), 0.0f);
        add(b + "attn_qkv.bias", {3 * E}, 0u, 0.05f, 0.0f);
        add(b + "attn_out.weight", {E, E}, to, 1.5f / std::sqrt((float) E), 0.0f);
        add(b + "attn_out.bias", {E}, 0u, 0.05f, 0.0f);
        add(b + "ln2.weight", {E}, 0u, 0.1f, 1.0f);
        add(b + "ln2.bias", {E}, 0u, 0.05f, 0.0f);
        add(b + "ffn_up.weight", {E, F}, tu, 1.5f / std::sqrt((float) E), 0.0f);
        add(b + "ffn_up.bias", {F}, 0u, 0.05f, 0.0f);
        add(b + "ffn_down.weight", {F, E}, td, 1.5f / std::sqrt((float) F), 0.0f);
        add(b + "ffn_down.bias", {E}, 0u, 0.05f, 0.0f);
    }
    add("v.post_ln.weight", {E}, 0u, 0.1f, 1.0f);
    add("v.post_ln.bias", {E}, 0u, 0.05f, 0.0f);
    add("mm.0.weight", {E4, E4}, 8u, 1.5f / std::sqrt((float) E4), 0.0f);
    add("mm.0.bias", {E4}, 0u, 0.05f, 0.0f);
    add("mm.2.weight", {E4, (uint64_t) proj_dim}, 1u, 1.5f / std::sqrt((float) E4), 0.0f);
    add("mm.2.bias", {(uint64_t) proj_dim}, 0u, 0.05f, 0.0f);

    SynthGgufWriter w;
    auto kv_u32 = [&](const char* k, uint32_t v) { w.str(k); w.u32(4u); w.u32(v); };
    auto kv_f32 = [&](const char* k, float v) { w.str(k); w.u32(6u); w.put(&v, 4); };
    auto kv_str = [&](const char* k, const char* v) { w.str(k); w.u32(8u); w.str(v); };
    auto kv_bool = [&](const char* k, bool v) { w.str(k); w.u32(7u); const uint8_t b = v ? 1u : 0u; w.put(&b, 1); };
    auto kv_arr_f32 = [&](const char* k, float a, float b2, float c2) {
        w.str(k); w.u32(9u); w.u32(6u); w.u64(3u);
        w.put(&a, 4); w.put(&b2, 4); w.put(&c2, 4);
    };
    auto kv_arr_bool = [&](const char* k, int64_t n) {
        w.str(k); w.u32(9u); w.u32(7u); w.u64((uint64_t) n);
        for (int64_t i = 0; i < n; ++i) {
            const uint8_t b = 0u;
            w.put(&b, 1);
        }
    };
    w.u32(0x46554747u);
    w.u32(3u);
    w.u64(ts.size());
    w.u64(14u);
    kv_str("general.architecture", "clip");
    kv_str("clip.projector_type", "qwen3vl_merger");
    kv_u32("clip.vision.patch_size", (uint32_t) kPatch);
    kv_u32("clip.vision.spatial_merge_size", (uint32_t) kMerge);
    kv_u32("clip.vision.embedding_length", (uint32_t) kEmbd);
    kv_u32("clip.vision.feed_forward_length", (uint32_t) kFfn);
    kv_u32("clip.vision.block_count", (uint32_t) kLayers);
    kv_u32("clip.vision.attention.head_count", (uint32_t) kHeads);
    kv_u32("clip.vision.projection_dim", (uint32_t) proj_dim);
    kv_f32("clip.vision.attention.layer_norm_epsilon", 1e-6f);
    kv_arr_f32("clip.vision.image_mean", 0.5f, 0.5f, 0.5f);
    kv_arr_f32("clip.vision.image_std", 0.5f, 0.5f, 0.5f);
    kv_bool("clip.use_gelu", true);
    kv_arr_bool("clip.vision.is_deepstack_layers", kLayers);

    uint64_t off = 0;
    std::vector<uint64_t> offs;
    offs.reserve(ts.size());
    for (const auto& t : ts) {
        offs.push_back(off);
        off += (t.data.size() + 31u) / 32u * 32u;
    }
    for (size_t i = 0; i < ts.size(); ++i) {
        w.str(ts[i].name);
        w.u32((uint32_t) ts[i].shape.size());
        for (uint64_t d : ts[i].shape) w.u64(d);
        w.u32(ts[i].type);
        w.u64(offs[i]);
    }
    while (w.buf.size() % 32u != 0u) w.buf.push_back(0u);
    for (const auto& t : ts) {
        w.put(t.data.data(), t.data.size());
        while (w.buf.size() % 32u != 0u) w.buf.push_back(0u);
    }
    return w.buf;
}

int run_selftest(bool gpu, int threads) {
    constexpr int64_t kProj = 48, kSide = 64;
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const std::filesystem::path tmp_path =
        std::filesystem::temp_directory_path() / ("xestrata-vision-selftest-" + std::to_string(stamp) + ".gguf");
    struct Cleanup {
        std::filesystem::path p;
        ~Cleanup() {
            std::error_code ec;
            std::filesystem::remove(p, ec);
        }
    } cleanup{tmp_path};

    const std::vector<uint8_t> bytes = build_synth_mmproj_gguf(kProj);
    {
        std::FILE* f = std::fopen(tmp_path.string().c_str(), "wb");
        if (f == nullptr) {
            std::fprintf(stderr, "xestrata-vision selftest: cannot create %s\n", tmp_path.string().c_str());
            return 1;
        }
        const bool ok = std::fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size();
        std::fclose(f);
        if (!ok) {
            std::fprintf(stderr, "xestrata-vision selftest: short write to %s\n", tmp_path.string().c_str());
            return 1;
        }
    }

    struct GemmDone {
        bool on = false;
        ~GemmDone() {
            if (on) strata::prefill::Gemm::finish();
        }
    } gemm_done;
    void* stream = nullptr;
    if (gpu) {
        stream = strata::core::Runtime::get().create_stream();
        strata::prefill::Gemm::prepare();
        strata::prefill::Gemm::settle();
        gemm_done.on = true;
    }
    strata::core::Vision vision;
    std::string err;
    if (!(gpu ? vision.open(tmp_path.string(), stream, err) : vision.open_cpu(tmp_path.string(), threads, err))) {
        std::fprintf(stderr, "xestrata-vision selftest: load failed: %s\n", err.c_str());
        return 1;
    }
    if (vision.dim() != kProj) {
        std::fprintf(stderr, "xestrata-vision selftest: expected dim %lld, got %lld\n", (long long) kProj,
                     (long long) vision.dim());
        return 1;
    }
    std::vector<float> rgb((size_t) (3 * kSide * kSide));
    for (size_t i = 0; i < rgb.size(); ++i) rgb[i] = -1.0f + 2.0f * (float) (i % 97u) / 96.0f;
    const strata::core::VisionOut out1 = vision.encode(rgb.data(), kSide, kSide);
    const strata::core::VisionOut out2 = vision.encode(rgb.data(), kSide, kSide);
    if (out1.rows != 4 || out1.grid_w != 2 || out1.grid_h != 2 || out1.dim != kProj ||
        out1.main.size() != (size_t) (out1.rows * out1.dim)) {
        std::fprintf(stderr, "xestrata-vision selftest: bad output shape (%lld x %lld, grid %lld x %lld)\n",
                     (long long) out1.rows, (long long) out1.dim, (long long) out1.grid_w, (long long) out1.grid_h);
        return 1;
    }
    bool nonzero = false;
    for (size_t i = 0; i < out1.main.size(); ++i) {
        if (!std::isfinite(out1.main[i])) {
            std::fprintf(stderr, "xestrata-vision selftest: non-finite output at %zu\n", i);
            return 1;
        }
        if (out1.main[i] != 0.0f) nonzero = true;
        if (out1.main[i] != out2.main[i]) {
            std::fprintf(stderr, "xestrata-vision selftest: non-deterministic output at %zu\n", i);
            return 1;
        }
    }
    if (!nonzero) {
        std::fprintf(stderr, "xestrata-vision selftest: all-zero output\n");
        return 1;
    }
    std::printf("xestrata-vision: selftest PASS (%s, rows=%lld, dim=%lld)\n", gpu ? "gpu" : "cpu",
                (long long) out1.rows, (long long) out1.dim);
    return 0;
}

int run_bench(bool gpu, int threads) {
    // Representative ViT workload (256x256 -> 256 patches / 64 merged tokens, E=512, F=2048, 6 layers) large enough to
    // expose real CPU (AVX2/AVX-512) vs iGPU compute throughput while completing in ~1 s.
    constexpr int64_t kEmbd = 512, kFfn = 2048, kLayers = 6, kHeads = 8, kProj = 512, kSide = 256;
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const std::filesystem::path tmp_path =
        std::filesystem::temp_directory_path() / ("xestrata-vision-bench-" + std::to_string(stamp) + ".gguf");
    struct Cleanup {
        std::filesystem::path p;
        ~Cleanup() {
            std::error_code ec;
            std::filesystem::remove(p, ec);
        }
    } cleanup{tmp_path};

    const std::vector<uint8_t> bytes = build_synth_mmproj_gguf(kProj, kEmbd, kFfn, kLayers, kHeads);
    {
        std::FILE* f = std::fopen(tmp_path.string().c_str(), "wb");
        if (f == nullptr) {
            std::fprintf(stderr, "xestrata-vision bench: cannot create %s\n", tmp_path.string().c_str());
            return 1;
        }
        const bool ok = std::fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size();
        std::fclose(f);
        if (!ok) {
            std::fprintf(stderr, "xestrata-vision bench: short write to %s\n", tmp_path.string().c_str());
            return 1;
        }
    }

    struct GemmDone {
        bool on = false;
        ~GemmDone() {
            if (on) strata::prefill::Gemm::finish();
        }
    } gemm_done;
    void* stream = nullptr;
    if (gpu) {
        stream = strata::core::Runtime::get().create_stream();
        strata::prefill::Gemm::prepare();
        strata::prefill::Gemm::settle();
        gemm_done.on = true;
    }
    strata::core::Vision vision;
    std::string err;
    if (!(gpu ? vision.open(tmp_path.string(), stream, err) : vision.open_cpu(tmp_path.string(), threads, err))) {
        std::fprintf(stderr, "xestrata-vision bench: load failed: %s\n", err.c_str());
        return 1;
    }
    std::vector<float> rgb((size_t) (3 * kSide * kSide));
    for (size_t i = 0; i < rgb.size(); ++i) rgb[i] = -1.0f + 2.0f * (float) (i % 97u) / 96.0f;

    strata::core::VisionOut out;
    try {
        out = vision.encode(rgb.data(), kSide, kSide);  // warm-up
    } catch (const std::exception& e) {
        std::fprintf(stderr, "xestrata-vision bench: warm-up failed: %s\n", e.what());
        return 1;
    }
    if (out.rows <= 0 || out.dim != kProj || out.main.size() != (size_t) (out.rows * out.dim)) {
        std::fprintf(stderr, "xestrata-vision bench: bad output shape (%lld x %lld)\n",
                     (long long) out.rows, (long long) out.dim);
        return 1;
    }
    constexpr int kReps = 3;
    std::vector<double> times;
    times.reserve(kReps);
    for (int r = 0; r < kReps; ++r) {
        const auto t0 = std::chrono::steady_clock::now();
        try {
            out = vision.encode(rgb.data(), kSide, kSide);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "xestrata-vision bench: encode failed: %s\n", e.what());
            return 1;
        }
        times.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    std::sort(times.begin(), times.end());
    const double med_ms = times[times.size() / 2];
    std::printf("VISION_BENCH device=%s ms=%.3f tokens=%lld dim=%lld\n", gpu ? "gpu" : "cpu", med_ms,
                (long long) out.rows, (long long) out.dim);
    std::fflush(stdout);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    std::string mmproj, model, gpu_pci;
    int64_t max_tokens = 0, min_tokens = 0;
    bool gpu = false, selftest = false, bench = false;
    int threads = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "%s needs a value\n", a.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--mmproj") mmproj = next();
        else if (a == "--model") model = next();
        else if (a == "--gpu") gpu = true;
        else if (a == "--gpu-pci") gpu_pci = next();
        else if (a == "--threads") threads = (int) std::strtol(next().c_str(), nullptr, 10);
        else if (a == "--max-tokens") max_tokens = std::strtoll(next().c_str(), nullptr, 10);
        else if (a == "--min-tokens") min_tokens = std::strtoll(next().c_str(), nullptr, 10);
        else if (a == "--selftest") selftest = true;
        else if (a == "--bench") bench = true;
        else {
            std::fprintf(stderr, "unknown argument %s\n", a.c_str());
            return 2;
        }
    }
    if (!selftest && !bench && mmproj.empty()) {
        std::fprintf(stderr, "usage: xestrata-vision --mmproj <mmproj.gguf> [--model <model.gguf>] [--gpu] "
                             "[--gpu-pci ADDR] [--threads N] [--max-tokens N] [--min-tokens N] | --selftest | --bench\n");
        return 2;
    }
    // on the CPU without --threads: one per core (hardware threads over two, as mtmd's reader took them)
    if (threads <= 0) threads = (int) std::max(1u, std::thread::hardware_concurrency() / 2);
    // the ViT's attention in 16 bits unless the environment names a choice: the rows come out closer to the FP32
    // reference than the int8 kernel's, for about 40 ms a picture of 1,024 tokens
    if (gpu && strata::env_get("IMAGE_ATTN_I8") == nullptr) {
#if defined(_WIN32)
        _putenv_s("XESTRATA_IMAGE_ATTN_I8", "0");
#else
        setenv("XESTRATA_IMAGE_ATTN_I8", "0", 0);
#endif
    }
    // the runtime reads the card's PCI address when it starts (core/device.cpp: XESTRATA_GPU_PCI), as the engines take
    // it: this has to happen before the first device is opened
    if (gpu && !gpu_pci.empty()) {
#if defined(_WIN32)
        _putenv_s("XESTRATA_GPU_PCI", gpu_pci.c_str());
#else
        setenv("XESTRATA_GPU_PCI", gpu_pci.c_str(), 1);
#endif
    }
    if (selftest) return run_selftest(gpu, threads);
    if (bench) return run_bench(gpu, threads);

    // the products' library loaded on a thread of its own while the encoder opens (as the image engine starts), and not
    // still loading when the process ends (the GPU's; the CPU opens no device)
    struct GemmDone {
        bool on = false;
        ~GemmDone() {
            if (on) strata::prefill::Gemm::finish();
        }
    } gemm_done;
    void* stream = nullptr;
    if (gpu) {
        stream = strata::core::Runtime::get().create_stream();
        strata::prefill::Gemm::prepare();
        strata::prefill::Gemm::settle();
        gemm_done.on = true;
    }
    strata::core::Vision vision;
    std::string err;
    const auto load_t0 = std::chrono::steady_clock::now();
    if (!(gpu ? vision.open(mmproj, stream, err) : vision.open_cpu(mmproj, threads, err))) {
        std::printf("ERR cannot load the vision encoder %s (%s)\n", mmproj.c_str(), err.c_str());
        std::fflush(stdout);
        return 1;
    }
    if (!verify_text_model_embd(model, vision.dim(), err)) {
        std::printf("ERR %s\n", err.c_str());
        std::fflush(stdout);
        return 1;
    }
    std::fprintf(stderr, "xestrata-vision: model files loaded in %.1f s (weights %.2f GB)\n",
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - load_t0).count(),
                 (double) vision.weight_bytes() / 1e9);
    if (!gpu)
        std::fprintf(stderr, "xestrata-vision: on the CPU, %d threads, %s products (%s), no warm-up\n", threads,
                     vision.cpu_i8() ? "int8" : "BF16",
                     vision.cpu_i8() ? strata::kernels::cpu::i8_gemm_isa_name(strata::kernels::cpu::i8_gemm_isa())
                                     : strata::kernels::cpu::bf16_gemm_isa_name(strata::kernels::cpu::bf16_gemm_isa()));
    const int64_t align = vision.patch() * vision.merge();
    // Warm up at the rejection boundary (max_tokens + max_tokens / 8 rows; 2048x2048 when max_tokens == 0) before
    // READY: the encoder's GPU work buffers are sized up front so no accepted picture triggers a reallocation after the
    // text engine has claimed VRAM.  The CPU's buffers are host memory, so it only verifies the size rule.
    const Size check_sz = reader_size(2048, 2048, align, min_tokens, max_tokens);
    const int64_t check_tokens = (check_sz.w / align) * (check_sz.h / align);
    int64_t warm_tokens = 0, n_embd = 0;
    if (!gpu) {
        warm_tokens = check_tokens;
        n_embd = vision.dim();
        if (max_tokens > 0 && check_tokens > max_tokens + max_tokens / 8)
            std::fprintf(stderr, "xestrata-vision: WARNING a 2048 x 2048 picture becomes %lld image tokens, over the "
                                 "limit of %lld (--max-tokens): pictures over it are refused\n",
                         (long long) check_tokens, (long long) max_tokens);
    } else {
        const auto warm_t0 = std::chrono::steady_clock::now();
        const Size warm_sz = max_tokens > 0 ? warm_grid(max_tokens + max_tokens / 8, align) : check_sz;
        try {
            const std::vector<float> rgb((size_t) (3 * warm_sz.w * warm_sz.h), 0.f);
            const strata::core::VisionOut out = vision.encode(rgb.data(), warm_sz.w, warm_sz.h);
            warm_tokens = out.rows;
            n_embd = out.dim;
        } catch (const std::exception& e) {
            std::printf("ERR the warm-up encode failed: %s\n", e.what());
            std::fflush(stdout);
            return 1;
        }
        std::fprintf(stderr, "xestrata-vision: warmed up at %lld image tokens in %.1f s\n", (long long) warm_tokens,
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - warm_t0).count());
        // I7 (#3690): a picture that became 93,700 image tokens under --max-tokens 1024: the evidence line the
        // report asks for
        if (max_tokens > 0 && check_tokens > max_tokens + max_tokens / 8)
            std::fprintf(stderr, "xestrata-vision: WARNING a 2048 x 2048 picture became %lld image tokens, over the "
                                 "limit of %lld (--max-tokens): pictures over it are refused\n",
                         (long long) check_tokens, (long long) max_tokens);
    }
    if (warm_tokens <= 0 || n_embd <= 0) {
        std::printf("ERR the warm-up encode failed\n");
        std::fflush(stdout);
        return 1;
    }
    std::printf("READY %lld\n", (long long) n_embd);
    std::fflush(stdout);

    std::string line;
    while (std::getline(std::cin, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        if (line == "QUIT") break;
        std::string img, out_path;
        int64_t eff_max = max_tokens, eff_min = min_tokens;
        if (parse_encb(line, eff_max, eff_min, img, out_path)) {
            if (max_tokens > 0 && eff_max > max_tokens) {
                std::printf("ERR ENCB max_tokens (%lld) exceeds startup --max-tokens (%lld)\n",
                            (long long) eff_max, (long long) max_tokens);
                std::fflush(stdout);
                continue;
            }
        } else if (!parse_enc(line, img, out_path)) {
            std::printf("ERR expected: ENC <image> <output> or ENCB <max> <min> <image> <output>\n");
            std::fflush(stdout);
            continue;
        }
        const auto t0 = std::chrono::steady_clock::now();
        int64_t w = 0, h = 0;
        const std::vector<uint8_t> rgba = strata::image::load_rgba8(img, w, h, err);
        if (rgba.empty() || w <= 0 || h <= 0) {
            std::printf("ERR cannot read the image %s (%s)\n", img.c_str(), err.c_str());
            std::fflush(stdout);
            continue;
        }
        const Size sz = reader_size(w, h, align, eff_min, eff_max);
        strata::core::VisionOut out;
        try {
            const std::vector<float> rgb = picture_planes(rgba, w, h, sz);
            out = vision.encode(rgb.data(), sz.w, sz.h);
        } catch (const std::exception& e) {
            std::printf("ERR %s\n", e.what());
            std::fflush(stdout);
            continue;
        }
        const int64_t n = out.rows, nx = out.grid_w, ny = out.grid_h;
        if (nx * ny != n || out.dim != n_embd) {
            std::printf("ERR the image grid is not rectangular (%lld tokens)\n", (long long) n);
            std::fflush(stdout);
            continue;
        }
        // never silently produce many times the budget (I7, #3690): over the limit (a rounding margin of an eighth)
        // the picture is refused, as mtmd's reader refused it
        if (eff_max > 0 && n > eff_max + eff_max / 8) {
            std::printf("ERR the picture became %lld image tokens, over the limit of %lld (vision.max_tokens); send a "
                        "smaller picture or raise the limit\n", (long long) n, (long long) eff_max);
            std::fflush(stdout);
            continue;
        }
        FILE* f = std::fopen(out_path.c_str(), "wb");
        if (f == nullptr) {
            std::printf("ERR cannot write %s\n", out_path.c_str());
            std::fflush(stdout);
            continue;
        }
        const int32_t hdr[5] = {0x31455653, (int32_t) n, (int32_t) nx, (int32_t) ny, (int32_t) out.dim};
        const bool ok = std::fwrite(hdr, sizeof hdr, 1, f) == 1 &&
                        std::fwrite(out.main.data(), sizeof(float) * (size_t) out.dim, (size_t) n, f) == (size_t) n;
        std::fclose(f);
        if (!ok) {
            std::printf("ERR short write to %s\n", out_path.c_str());
            std::fflush(stdout);
            continue;
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::printf("OK %lld %lld %lld %.0f\n", (long long) n, (long long) nx, (long long) ny, ms);
        std::fflush(stdout);
    }
    return 0;
}
