// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/image/p_h3_image_upsampler.cpp - see include/strata/image/p_h3_image_upsampler.hpp.
#include "strata/image/p_h3_image_upsampler.hpp"

#include "strata/core/gpu.hpp"
#include "strata/core/plain_model.hpp"
#include "strata/core/runtime.hpp"
#include "strata/core/vision.hpp"
#include "strata/image/comfy_quant_file.hpp"
#include "strata/image/image_preprocess.hpp"
#include "strata/image/p_h3_image_text.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/platform/env.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(_WIN32)
#include <process.h>
#else
#include <unistd.h>
#endif

namespace strata::image {

namespace fs = std::filesystem;
namespace gpu = strata::gpu;

namespace p_h3_image_upsampler_detail {

constexpr uint32_t kGgufTypeUint32 = 4;
constexpr uint32_t kGgufTypeInt32 = 5;
constexpr uint32_t kGgufTypeFloat32 = 6;
constexpr uint32_t kGgufTypeString = 8;
constexpr uint32_t kGgufTypeArray = 9;

constexpr uint32_t kGgmlTypeF32 = 0;
constexpr uint32_t kGgmlTypeQ4_0 = 2;
constexpr uint64_t kGgufAlign = 32;

constexpr int64_t kQ35Layers = 32;
constexpr int64_t kQ35Hidden = 4096;
constexpr int64_t kQ35Inter = 12288;
constexpr int64_t kQ35Vocab = 248320;
constexpr int64_t kQ35GdnHK = 16;
constexpr int64_t kQ35GdnHV = 32;
constexpr int64_t kQ35GdnHd = 128;

uint64_t align_up(uint64_t x, uint64_t a) { return (x + a - 1) & ~(a - 1); }

int64_t current_pid() {
#if defined(_WIN32)
    return (int64_t) _getpid();
#else
    return (int64_t) getpid();
#endif
}

bool ends_with_ci(const std::string& s, const char* suffix) {
    const size_t sl = std::strlen(suffix);
    if (s.size() < sl) return false;
    for (size_t i = 0; i < sl; ++i) {
        if (std::tolower((unsigned char) s[s.size() - sl + i]) != std::tolower((unsigned char) suffix[i])) return false;
    }
    return true;
}

// Host-side Regular Hadamard 256 (self-inverse: H^2 = I, kron(H4, H4, H4, H4) / 16)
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

// GGML Q4_0 block quantization: 32 floats -> 18 bytes (FP16 scale d + 16 nibble bytes; lo=0..15, hi=16..31)
void quantize_row_q4_0(const float* src, int64_t K, uint8_t* dst) {
    for (int64_t b = 0; b < K / 32; ++b) {
        const float* x = src + b * 32;
        float amax = 0.f;
        float max_val = 0.f;
        for (int i = 0; i < 32; ++i) {
            const float av = std::fabs(x[i]);
            if (av > amax) {
                amax = av;
                max_val = x[i];
            }
        }
        const float d = max_val / -8.f;
        const float id = d != 0.f ? 1.f / d : 0.f;
        const uint16_t dh = kernels::f16_from_f32(d);
        uint8_t* out = dst + b * 18;
        std::memcpy(out, &dh, 2);
        for (int i = 0; i < 16; ++i) {
            const int q0 = std::clamp((int) (x[i] * id + 8.5f), 0, 15);
            const int q1 = std::clamp((int) (x[i + 16] * id + 8.5f), 0, 15);
            out[2 + i] = (uint8_t) (q0 | (q1 << 4));
        }
    }
}

// GDN V-head tiling index map: grouped head (g, r) of HK x (HV/HK) -> tiled r * HK + g
int64_t gdn_tiled_idx(int64_t i, int64_t hd) {
    constexpr int64_t r_per = kQ35GdnHV / kQ35GdnHK;
    const int64_t head = i / hd;
    const int64_t d = i % hd;
    const int64_t g = head / r_per;
    const int64_t r = head % r_per;
    return (r * kQ35GdnHK + g) * hd + d;
}

struct GgufBuf {
    std::vector<uint8_t> data;
    template <class T> void put(T v) {
        const size_t off = data.size();
        data.resize(off + sizeof(T));
        std::memcpy(data.data() + off, &v, sizeof(T));
    }
    void put_str(const std::string& s) {
        put<uint64_t>((uint64_t) s.size());
        const size_t off = data.size();
        data.resize(off + s.size());
        if (!s.empty()) std::memcpy(data.data() + off, s.data(), s.size());
    }
    void kv_str(const std::string& k, const std::string& v) {
        put_str(k);
        put<uint32_t>(kGgufTypeString);
        put_str(v);
    }
    void kv_u32(const std::string& k, uint32_t v) {
        put_str(k);
        put<uint32_t>(kGgufTypeUint32);
        put<uint32_t>(v);
    }
    void kv_f32(const std::string& k, float v) {
        put_str(k);
        put<uint32_t>(kGgufTypeFloat32);
        put<float>(v);
    }
    void kv_i32_arr(const std::string& k, const std::vector<int32_t>& arr) {
        put_str(k);
        put<uint32_t>(kGgufTypeArray);
        put<uint32_t>(kGgufTypeInt32);
        put<uint64_t>((uint64_t) arr.size());
        for (int32_t v : arr) put<int32_t>(v);
    }
};

enum class TensorRule : uint8_t {
    plain_q4_0,           ///< 2D [N, K] -> inverse regular256 -> Q4_0
    qkv_v_tile_q4_0,      ///< 2D [8192, 4096] -> rows [4096..8192) V-tiled (hd=128) -> Q4_0
    all_rows_v_tile_q4_0, ///< 2D [N, K] -> all rows V-tiled (hd=128 or 1) -> Q4_0
    all_cols_v_tile_q4_0, ///< 2D [4096, 4096] -> inverse regular256 -> all cols V-tiled (hd=128) -> Q4_0
    norm_plus_one_f32,    ///< 1D [N] -> +1.0f -> F32
    plain_f32,            ///< 1D [N] -> F32 as-is
    ssm_a_f32,            ///< 1D [32] -> -exp(x) -> V-tiled (hd=1) -> F32
    ssm_dt_f32,           ///< 1D [32] -> V-tiled (hd=1) -> F32
    conv1d_f32,           ///< [8192, 1, 4] -> [4, 8192] GGUF dims, rows [4096..8192) V-tiled (hd=128) -> F32
};

struct ConvertSpec {
    std::string st_name;
    std::string gguf_name;
    uint32_t ggml_type = kGgmlTypeF32;
    std::vector<uint64_t> dims;   ///< GGUF order: [ne0, ne1]
    TensorRule rule = TensorRule::plain_f32;
    int64_t tile_hd = 128;
    uint64_t payload_bytes = 0;
    uint64_t data_offset = 0;
};

bool read_1d_f32(const ComfyQuantFile& f, const std::string& name, std::vector<float>& out, std::string& err) {
    const SafeTensor* t = f.tensors().find(name);
    if (t == nullptr) {
        err = "p-h3-image upsampler converter: missing tensor " + name;
        return false;
    }
    out.resize((size_t) t->elements());
    if (t->dtype == "F32") return f.f32(name, out.data());
    if (t->dtype == "BF16") return f.bf16(name, out.data());
    err = "p-h3-image upsampler converter: unsupported dtype " + t->dtype + " for " + name;
    return false;
}

bool convert_matrix_to_q4_0(const ComfyQuantFile& f, const ConvertSpec& sp, std::vector<uint8_t>& out,
                            std::string& err) {
    const int64_t K = (int64_t) sp.dims[0];
    const int64_t N = (int64_t) sp.dims[1];
    const int64_t row_bytes = (K / 32) * 18;
    out.resize((size_t) (N * row_bytes));

    const bool is_quant = f.has_matrix_quant(sp.st_name);
    ComfyQuantMatrix qm;
    const uint8_t* raw_ptr = nullptr;
    uint64_t raw_bytes = 0;
    std::string raw_dtype;
    if (is_quant) {
        if (!f.matrix(sp.st_name, qm, err)) return false;
        if (qm.n != N || qm.k != K) {
            err = "p-h3-image upsampler converter: shape mismatch on " + sp.st_name;
            return false;
        }
    } else {
        const SafeTensor* t = f.tensors().find(sp.st_name);
        if (t == nullptr) {
            err = "p-h3-image upsampler converter: missing tensor " + sp.st_name;
            return false;
        }
        raw_dtype = t->dtype;
        if (!f.raw(sp.st_name, raw_ptr, raw_bytes, err)) return false;
    }

    const int nt = (int) std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
    std::atomic<int64_t> next_row{0};
    constexpr int64_t kChunk = 64;
    std::vector<std::thread> pool;
    pool.reserve((size_t) nt);
    for (int t = 0; t < nt; ++t) {
        pool.emplace_back([&] {
            std::vector<float> row_f((size_t) K);
            std::vector<float> tmp_col;
            if (sp.rule == TensorRule::all_cols_v_tile_q4_0) tmp_col.resize((size_t) K);
            for (;;) {
                const int64_t r0 = next_row.fetch_add(kChunk);
                if (r0 >= N) break;
                const int64_t r1 = std::min(N, r0 + kChunk);
                for (int64_t r = r0; r < r1; ++r) {
                    if (is_quant) {
                        f.rows(qm, 0, r, r + 1, row_f.data());
                        if (qm.rotate == 256) regular256_host(row_f.data(), K);
                    } else if (raw_dtype == "BF16") {
                        const auto* s16 = reinterpret_cast<const uint16_t*>(raw_ptr) + r * K;
                        for (int64_t c = 0; c < K; ++c) row_f[(size_t) c] = kernels::f32_from_bf16(s16[c]);
                    } else if (raw_dtype == "F32") {
                        std::memcpy(row_f.data(), reinterpret_cast<const float*>(raw_ptr) + r * K, (size_t) K * 4);
                    }

                    int64_t dst_row = r;
                    if (sp.rule == TensorRule::qkv_v_tile_q4_0 && r >= 4096) {
                        dst_row = 4096 + gdn_tiled_idx(r - 4096, sp.tile_hd);
                    } else if (sp.rule == TensorRule::all_rows_v_tile_q4_0) {
                        dst_row = gdn_tiled_idx(r, sp.tile_hd);
                    } else if (sp.rule == TensorRule::all_cols_v_tile_q4_0) {
                        for (int64_t c = 0; c < K; ++c)
                            tmp_col[(size_t) gdn_tiled_idx(c, sp.tile_hd)] = row_f[(size_t) c];
                        std::memcpy(row_f.data(), tmp_col.data(), (size_t) K * 4);
                    }
                    quantize_row_q4_0(row_f.data(), K, out.data() + dst_row * row_bytes);
                }
            }
        });
    }
    for (auto& th : pool) th.join();
    return true;
}

bool convert_upsampler_safetensors_to_gguf(const std::string& src_path, const std::string& dst_path,
                                           std::string& err) {
    ComfyQuantFile f;
    if (!f.open(src_path, err)) return false;

    std::vector<ConvertSpec> specs;
    auto add_q4 = [&](const std::string& st, const std::string& gg, int64_t N, int64_t K, TensorRule rule,
                      int64_t hd = 128) {
        ConvertSpec s;
        s.st_name = st;
        s.gguf_name = gg;
        s.ggml_type = kGgmlTypeQ4_0;
        s.dims = {(uint64_t) K, (uint64_t) N};
        s.rule = rule;
        s.tile_hd = hd;
        s.payload_bytes = (uint64_t) N * (uint64_t) (K / 32) * 18u;
        specs.push_back(std::move(s));
    };
    auto add_f32 = [&](const std::string& st, const std::string& gg, std::vector<uint64_t> dims, TensorRule rule,
                       int64_t hd = 128) {
        ConvertSpec s;
        s.st_name = st;
        s.gguf_name = gg;
        s.ggml_type = kGgmlTypeF32;
        s.dims = std::move(dims);
        s.rule = rule;
        s.tile_hd = hd;
        uint64_t elems = 1;
        for (uint64_t d : s.dims) elems *= d;
        s.payload_bytes = elems * 4u;
        specs.push_back(std::move(s));
    };

    add_q4("model.language_model.embed_tokens.weight", "token_embd.weight", kQ35Vocab, kQ35Hidden,
           TensorRule::plain_q4_0);
    add_q4("lm_head.weight", "output.weight", kQ35Vocab, kQ35Hidden, TensorRule::plain_q4_0);
    add_f32("model.language_model.norm.weight", "output_norm.weight", {(uint64_t) kQ35Hidden},
            TensorRule::norm_plus_one_f32);

    for (int64_t l = 0; l < kQ35Layers; ++l) {
        const std::string sp = "model.language_model.layers." + std::to_string(l) + ".";
        const std::string gp = "blk." + std::to_string(l) + ".";
        add_f32(sp + "input_layernorm.weight", gp + "attn_norm.weight", {(uint64_t) kQ35Hidden},
                TensorRule::norm_plus_one_f32);
        add_f32(sp + "post_attention_layernorm.weight", gp + "post_attention_norm.weight", {(uint64_t) kQ35Hidden},
                TensorRule::norm_plus_one_f32);
        add_q4(sp + "mlp.gate_proj.weight", gp + "ffn_gate.weight", kQ35Inter, kQ35Hidden, TensorRule::plain_q4_0);
        add_q4(sp + "mlp.up_proj.weight", gp + "ffn_up.weight", kQ35Inter, kQ35Hidden, TensorRule::plain_q4_0);
        add_q4(sp + "mlp.down_proj.weight", gp + "ffn_down.weight", kQ35Hidden, kQ35Inter, TensorRule::plain_q4_0);

        const bool is_full = ((l + 1) % 4 == 0);
        if (is_full) {
            add_q4(sp + "self_attn.q_proj.weight", gp + "attn_q.weight", 8192, kQ35Hidden, TensorRule::plain_q4_0);
            add_q4(sp + "self_attn.k_proj.weight", gp + "attn_k.weight", 1024, kQ35Hidden, TensorRule::plain_q4_0);
            add_q4(sp + "self_attn.v_proj.weight", gp + "attn_v.weight", 1024, kQ35Hidden, TensorRule::plain_q4_0);
            add_q4(sp + "self_attn.o_proj.weight", gp + "attn_output.weight", kQ35Hidden, kQ35Hidden,
                   TensorRule::plain_q4_0);
            add_f32(sp + "self_attn.q_norm.weight", gp + "attn_q_norm.weight", {256u}, TensorRule::norm_plus_one_f32);
            add_f32(sp + "self_attn.k_norm.weight", gp + "attn_k_norm.weight", {256u}, TensorRule::norm_plus_one_f32);
        } else {
            add_f32(sp + "linear_attn.A_log", gp + "ssm_a", {32u}, TensorRule::ssm_a_f32, 1);
            add_f32(sp + "linear_attn.dt_bias", gp + "ssm_dt.bias", {32u}, TensorRule::ssm_dt_f32, 1);
            add_f32(sp + "linear_attn.norm.weight", gp + "ssm_norm.weight", {128u}, TensorRule::plain_f32);
            add_f32(sp + "linear_attn.conv1d.weight", gp + "ssm_conv1d.weight", {4u, 8192u}, TensorRule::conv1d_f32,
                    kQ35GdnHd);
            add_q4(sp + "linear_attn.in_proj_qkv.weight", gp + "attn_qkv.weight", 8192, kQ35Hidden,
                   TensorRule::qkv_v_tile_q4_0, kQ35GdnHd);
            add_q4(sp + "linear_attn.in_proj_z.weight", gp + "attn_gate.weight", 4096, kQ35Hidden,
                   TensorRule::all_rows_v_tile_q4_0, kQ35GdnHd);
            add_q4(sp + "linear_attn.in_proj_a.weight", gp + "ssm_alpha.weight", 32, kQ35Hidden,
                   TensorRule::all_rows_v_tile_q4_0, 1);
            add_q4(sp + "linear_attn.in_proj_b.weight", gp + "ssm_beta.weight", 32, kQ35Hidden,
                   TensorRule::all_rows_v_tile_q4_0, 1);
            add_q4(sp + "linear_attn.out_proj.weight", gp + "ssm_out.weight", kQ35Hidden, kQ35Hidden,
                   TensorRule::all_cols_v_tile_q4_0, kQ35GdnHd);
        }
    }

    uint64_t cur_off = 0;
    for (ConvertSpec& s : specs) {
        cur_off = align_up(cur_off, kGgufAlign);
        s.data_offset = cur_off;
        cur_off += s.payload_bytes;
    }

    // Build GGUF v3 header
    GgufBuf hdr;
    hdr.data.reserve(size_t{64} * 1024u);
    hdr.data.push_back('G');
    hdr.data.push_back('G');
    hdr.data.push_back('U');
    hdr.data.push_back('F');
    hdr.put<uint32_t>(3u);
    hdr.put<uint64_t>((uint64_t) specs.size());
    constexpr uint64_t kKvCount = 21;
    hdr.put<uint64_t>(kKvCount);

    hdr.kv_str("general.architecture", "qwen35");
    hdr.kv_str("general.name", "p-h3-image-prompt-upsampler");
    hdr.kv_u32("general.file_type", 2u);
    hdr.kv_u32("general.alignment", (uint32_t) kGgufAlign);
    hdr.kv_u32("qwen35.block_count", (uint32_t) kQ35Layers);
    hdr.kv_u32("qwen35.context_length", 262144u);
    hdr.kv_u32("qwen35.embedding_length", (uint32_t) kQ35Hidden);
    hdr.kv_u32("qwen35.feed_forward_length", (uint32_t) kQ35Inter);
    hdr.kv_u32("qwen35.attention.head_count", 16u);
    hdr.kv_u32("qwen35.attention.head_count_kv", 4u);
    hdr.kv_u32("qwen35.attention.key_length", 256u);
    hdr.kv_u32("qwen35.attention.value_length", 256u);
    hdr.kv_f32("qwen35.attention.layer_norm_rms_epsilon", 1e-6f);
    hdr.kv_u32("qwen35.rope.dimension_count", 64u);
    hdr.kv_f32("qwen35.rope.freq_base", 10000000.f);
    hdr.kv_i32_arr("qwen35.rope.dimension_sections", {11, 11, 10, 0});
    hdr.kv_u32("qwen35.ssm.conv_kernel", 4u);
    hdr.kv_u32("qwen35.ssm.state_size", 128u);
    hdr.kv_u32("qwen35.ssm.group_count", (uint32_t) kQ35GdnHK);
    hdr.kv_u32("qwen35.ssm.time_step_rank", (uint32_t) kQ35GdnHV);
    hdr.kv_u32("qwen35.ssm.inner_size", 4096u);
    hdr.kv_u32("qwen35.full_attention_interval", 4u);

    // Fix kv_count in header (counted above = 22)
    const uint64_t actual_kv_count = 22;
    std::memcpy(hdr.data.data() + 16, &actual_kv_count, 8);

    for (const ConvertSpec& s : specs) {
        hdr.put_str(s.gguf_name);
        hdr.put<uint32_t>((uint32_t) s.dims.size());
        for (uint64_t d : s.dims) hdr.put<uint64_t>(d);
        hdr.put<uint32_t>(s.ggml_type);
        hdr.put<uint64_t>(s.data_offset);
    }
    const size_t pad = (size_t) (align_up((uint64_t) hdr.data.size(), kGgufAlign) - (uint64_t) hdr.data.size());
    hdr.data.insert(hdr.data.end(), pad, 0u);

    const std::string tmp_path = dst_path + ".tmp." + std::to_string(current_pid());
    {
        std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
        if (!out) {
            err = "p-h3-image upsampler converter: cannot create " + tmp_path;
            return false;
        }
        out.write(reinterpret_cast<const char*>(hdr.data.data()), (std::streamsize) hdr.data.size());

        std::vector<uint8_t> buf;
        std::vector<float> ftmp, fdst;
        uint64_t written = 0;
        static const uint8_t zeros[kGgufAlign] = {};
        for (const ConvertSpec& s : specs) {
            if (s.data_offset > written) {
                const uint64_t gap = s.data_offset - written;
                out.write(reinterpret_cast<const char*>(zeros), (std::streamsize) gap);
                written += gap;
            }
            if (s.ggml_type == kGgmlTypeQ4_0) {
                if (!convert_matrix_to_q4_0(f, s, buf, err)) {
                    out.close();
                    std::error_code ec;
                    fs::remove(tmp_path, ec);
                    return false;
                }
                out.write(reinterpret_cast<const char*>(buf.data()), (std::streamsize) buf.size());
                written += buf.size();
            } else {
                if (!read_1d_f32(f, s.st_name, ftmp, err)) {
                    out.close();
                    std::error_code ec;
                    fs::remove(tmp_path, ec);
                    return false;
                }
                fdst.resize(ftmp.size());
                if (s.rule == TensorRule::norm_plus_one_f32) {
                    for (size_t i = 0; i < ftmp.size(); ++i) fdst[i] = ftmp[i] + 1.f;
                } else if (s.rule == TensorRule::plain_f32) {
                    fdst = ftmp;
                } else if (s.rule == TensorRule::ssm_a_f32) {
                    for (int64_t i = 0; i < 32; ++i) fdst[(size_t) gdn_tiled_idx(i, 1)] = -std::exp(ftmp[(size_t) i]);
                } else if (s.rule == TensorRule::ssm_dt_f32) {
                    for (int64_t i = 0; i < 32; ++i) fdst[(size_t) gdn_tiled_idx(i, 1)] = ftmp[(size_t) i];
                } else if (s.rule == TensorRule::conv1d_f32) {
                    // [8192, 1, 4] -> rows [0..4096) unchanged, rows [4096..8192) V-tiled (hd=128)
                    for (int64_t r = 0; r < 8192; ++r) {
                        const int64_t dr = r < 4096 ? r : 4096 + gdn_tiled_idx(r - 4096, kQ35GdnHd);
                        std::memcpy(fdst.data() + dr * 4, ftmp.data() + r * 4, 4 * sizeof(float));
                    }
                }
                out.write(reinterpret_cast<const char*>(fdst.data()), (std::streamsize) (fdst.size() * 4));
                written += fdst.size() * 4;
            }
            if (!out) {
                err = "p-h3-image upsampler converter: write failed on " + tmp_path;
                out.close();
                std::error_code ec;
                fs::remove(tmp_path, ec);
                return false;
            }
        }
        out.flush();
    }

    std::error_code ec;
#if defined(_WIN32)
    fs::remove(dst_path, ec);
    ec.clear();
#endif
    fs::rename(tmp_path, dst_path, ec);
    if (ec) {
        std::error_code ec2;
        fs::remove(tmp_path, ec2);
        err = "p-h3-image upsampler converter: rename failed: " + ec.message();
        return false;
    }
    return true;
}

std::string trim_ws(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && std::isspace((unsigned char) s[a])) ++a;
    size_t b = s.size();
    while (b > a && std::isspace((unsigned char) s[b - 1])) --b;
    return s.substr(a, b - a);
}

}  // namespace p_h3_image_upsampler_detail

using namespace p_h3_image_upsampler_detail;

bool p_h3_image_ensure_upsampler_gguf(const std::string& model_path, const std::string& cache_dir,
                                      std::string& out_gguf, std::string& err) {
    if (model_path.empty()) {
        err = "p-h3-image upsampler: empty model path";
        return false;
    }
    if (ends_with_ci(model_path, ".gguf")) {
        out_gguf = model_path;
        return true;
    }
    if (!ends_with_ci(model_path, ".safetensors")) {
        err = "p-h3-image upsampler: expected .gguf or .safetensors, got " + model_path;
        return false;
    }

    std::error_code ec;
    const fs::path src(model_path);
    const uint64_t fsize = fs::file_size(src, ec);
    if (ec) {
        err = "p-h3-image upsampler: cannot stat " + model_path + ": " + ec.message();
        return false;
    }
    const auto mtime = fs::last_write_time(src, ec);
    if (ec) {
        err = "p-h3-image upsampler: cannot read mtime of " + model_path + ": " + ec.message();
        return false;
    }
    const int64_t mtime_ticks = (int64_t) mtime.time_since_epoch().count();

    fs::path base_cache;
    if (!cache_dir.empty()) {
        base_cache = fs::path(cache_dir) / "p-h3-image";
    } else if (const char* env_c = strata::env_get("CACHE_DIR"); env_c != nullptr && env_c[0] != '\0') {
        base_cache = fs::path(env_c) / "p-h3-image";
    } else {
        base_cache = src.parent_path() / ".cache" / "p-h3-image";
    }
    fs::create_directories(base_cache, ec);
    if (ec) {
        err = "p-h3-image upsampler: cannot create cache dir " + base_cache.string() + ": " + ec.message();
        return false;
    }

    const std::string fname =
        src.stem().string() + "_" + std::to_string(fsize) + "_" + std::to_string(mtime_ticks) + ".q4_0.gguf";
    const fs::path dst = base_cache / fname;
    if (fs::exists(dst, ec) && fs::file_size(dst, ec) > 1024) {
        out_gguf = dst.string();
        return true;
    }

    if (!convert_upsampler_safetensors_to_gguf(model_path, dst.string(), err)) return false;
    out_gguf = dst.string();
    return true;
}

std::string p_h3_image_format_upsampler_t2i(const std::string& request, int64_t width, int64_t height) {
    const int64_t g = std::gcd(std::max<int64_t>(1, width), std::max<int64_t>(1, height));
    const int64_t rw = std::max<int64_t>(1, width) / g;
    const int64_t rh = std::max<int64_t>(1, height) / g;
    return "<|im_start|>user\nAspect ratio: " + std::to_string(rw) + ":" + std::to_string(rh) + "\nRequest: " +
           request + "<|im_end|>\n<|im_start|>assistant\n<think>\n";
}

std::string p_h3_image_format_upsampler_edit(const std::string& request, int n_pics) {
    std::string out = "<|im_start|>user\n";
    for (int i = 1; i <= n_pics; ++i) {
        out += "<Picture " + std::to_string(i) + ">: <|vision_start|><|image_pad|><|vision_end|>";
    }
    const std::string trimmed = trim_ws(request);
    if (trimmed.rfind("Edit <Picture ", 0) == 0 || trimmed.rfind("subject_definitions:", 0) == 0) {
        out += trimmed;
    } else {
        out += "Edit <Picture 1>. " + request;
    }
    out += "<|im_end|>\n<|im_start|>assistant\n<think>\n";
    return out;
}

std::string p_h3_image_strip_think(const std::string& text) {
    const size_t pos = text.find("</think>");
    if (pos != std::string::npos) return trim_ws(text.substr(pos + 8));
    // Strip leading <think> if model hit max_new_tokens without closing tag
    std::string t = trim_ws(text);
    if (t.rfind("<think>", 0) == 0) return {};
    return t;
}

std::vector<int32_t> p_h3_image_strip_think_ids(const std::vector<int32_t>& ids) {
    for (size_t i = 0; i < ids.size(); ++i) {
        if (ids[i] == PH3ImageUpsamplerTokens::kThinkEnd)
            return std::vector<int32_t>(ids.begin() + (std::ptrdiff_t) (i + 1), ids.end());
    }
    return ids;
}

bool p_h3_image_validate_edit_upsample(const std::string& stripped_text) {
    const std::string t = trim_ws(stripped_text);
    if (t.empty()) return false;
    if (t.find("subject_definitions:") != std::string::npos) return true;
    if (t.rfind("Edit <Picture ", 0) == 0) return true;
    return false;
}

bool PH3ImageUpsampler::generate(const std::string& model_path, const std::string& vision_mmproj,
                                 const std::vector<int32_t>& prompt_ids, const std::vector<QiRef>& refs,
                                 int max_new_tokens, std::vector<int32_t>& out_ids, std::string& err,
                                 const std::string& cache_dir, int64_t max_cells, double* elapsed_s) {
    out_ids.clear();
    if (prompt_ids.empty()) {
        err = "p-h3-image upsampler: empty prompt ids";
        return false;
    }
    const auto t0 = std::chrono::steady_clock::now();

    std::string gguf_path;
    if (!p_h3_image_ensure_upsampler_gguf(model_path, cache_dir, gguf_path, err)) return false;

    // Stage 1a: Vision embeddings for Edit refs (run and destroy Vision BEFORE loading PlainModel to minimize peak VRAM)
    std::vector<core::VisionOut> vouts;
    if (!refs.empty()) {
        if (vision_mmproj.empty()) {
            err = "p-h3-image upsampler: edit mode requires --upsampler-vision <mmproj.gguf>";
            return false;
        }
        {
            core::Vision vis;
            void* s = core::Runtime::get().create_stream();
            if (!vis.open(vision_mmproj, s, err)) return false;
            vouts.reserve(refs.size());
            for (const QiRef& r : refs) {
                auto [vw, vh] = p_h3_image_size_within_area(r.width, r.height, PH3ImageTextEncoder::kVisionPixels, 32);
                std::vector<float> rgb = rgba8_to_rgb_chw(r);
                if (vw != r.width || vh != r.height)
                    rgb = pil_resize_chw(rgb, 3, r.width, r.height, vw, vh, ResampleFilter::lanczos, true);
                for (float& v : rgb) v = (v / 255.f - 0.5f) / 0.5f;
                vouts.push_back(vis.encode(rgb.data(), vw, vh));
            }
            vis.drop_scratch();
            gpu::stream_sync(s);
        }
        gpu::stream_sync(nullptr);
    }

    // Expand <|image_pad|> tokens for Edit refs and compute 3D M-RoPE positions
    std::vector<int32_t> expanded;
    std::vector<int64_t> pic_starts;
    if (vouts.empty()) {
        expanded = prompt_ids;
    } else {
        size_t pi = 0;
        expanded.reserve(prompt_ids.size() + vouts.size() * 1024);
        for (size_t i = 0; i < prompt_ids.size();) {
            if (prompt_ids[i] == PH3ImageUpsamplerTokens::kImagePad && pi < vouts.size()) {
                size_t run_end = i;
                while (run_end < prompt_ids.size() && prompt_ids[run_end] == PH3ImageUpsamplerTokens::kImagePad)
                    ++run_end;
                pic_starts.push_back((int64_t) expanded.size());
                expanded.insert(expanded.end(), (size_t) vouts[pi].rows, PH3ImageUpsamplerTokens::kImagePad);
                ++pi;
                i = run_end;
            } else {
                expanded.push_back(prompt_ids[i]);
                ++i;
            }
        }
        if (pi != vouts.size()) {
            err = "p-h3-image upsampler: prompt has " + std::to_string(pi) + " <|image_pad|> slots for " +
                  std::to_string(vouts.size()) + " edit reference images";
            return false;
        }
    }

    const int64_t n_prompt = (int64_t) expanded.size();
    const int64_t needed_cells = std::max<int64_t>(max_cells, n_prompt + max_new_tokens + 64);

    // Stage 1b: Load unmodified core::PlainModel, run greedy decode, then destroy completely
    {
        auto model = std::make_unique<core::PlainModel>();
        core::PlainOptions opt;
        opt.gguf = gguf_path;
        opt.max_cells = needed_cells;
        opt.max_t = 1;
        opt.vision = !vouts.empty();
        opt.kv_auto = true;
        opt.prompt_chunk = 512;
        opt.prompt_chunk_given = true;
        if (!model->load(opt, err)) return false;
        if (!model->reset(err)) return false;

        // Greedy sampling (temperature = 0)
        kernels::SamplerParams sp;
        sp.greedy = true;
        sp.temperature = 0.f;
        model->set_sampler(sp);

        std::vector<const float*> embed_rows;
        std::vector<int32_t> pos3;
        int64_t next_pos = n_prompt;
        if (!vouts.empty()) {
            const int64_t embd = model->spec().n_embd;
            embed_rows.assign((size_t) n_prompt, nullptr);
            pos3.resize((size_t) needed_cells * 3);
            auto put = [&](int64_t c, int64_t t, int64_t h, int64_t w) {
                pos3[(size_t) c * 3] = (int32_t) t;
                pos3[(size_t) c * 3 + 1] = (int32_t) h;
                pos3[(size_t) c * 3 + 2] = (int32_t) w;
            };
            int64_t p = 0, c = 0;
            for (size_t i = 0; i < vouts.size(); ++i) {
                for (; c < pic_starts[i]; ++c, ++p) put(c, p, p, p);
                const core::VisionOut& v = vouts[i];
                for (int64_t j = 0; j < v.rows; ++j) {
                    embed_rows[(size_t) (c + j)] = v.main.data() + j * embd;
                    put(c + j, p, p + j / v.grid_w, p + j % v.grid_w);
                }
                c += v.rows;
                p += std::max(v.grid_h, v.grid_w);
            }
            for (; c < needed_cells; ++c, ++p) put(c, p, p, p);
            if (!model->set_positions(pos3.data(), needed_cells, err)) return false;
            model->set_embeddings(&embed_rows);
            next_pos = n_prompt;
        }

        int32_t tok = 0;
        std::string perr;
        bool ok = model->prompt(expanded.data(), n_prompt, 0, &tok, nullptr, perr);
        if (!ok && perr.empty()) {
            // Small VRAM fallback: evaluate prompt through forward_run windows
            ok = model->forward_run(expanded.data(), n_prompt, 0, &tok, nullptr, perr);
        }
        if (!vouts.empty()) model->set_embeddings(nullptr);
        if (!ok) {
            err = perr.empty() ? "p-h3-image upsampler: prompt eval failed" : perr;
            return false;
        }

        out_ids.reserve((size_t) std::max(1, max_new_tokens));
        int64_t pos = next_pos;
        for (int step = 0; step < max_new_tokens; ++step) {
            if (tok == PH3ImageUpsamplerTokens::kImEnd || tok == PH3ImageUpsamplerTokens::kEot) break;
            out_ids.push_back(tok);
            if (step + 1 >= max_new_tokens) break;
            int32_t next_tok = 0;
            if (!model->forward(&tok, 1, pos, &next_tok, nullptr, err)) return false;
            tok = next_tok;
            ++pos;
        }
        gpu::stream_sync(model->stream());
    }
    // PlainModel is now destroyed; sync GPU so Stage 2 sees 0 retained upsampler VRAM.
    gpu::stream_sync(nullptr);

    if (elapsed_s != nullptr) {
        *elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
    return true;
}

}  // namespace strata::image
