// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/core/plain_model_suzume.cpp - Suzume-1Bv0 (`SuzumeBindingForCausalLM`) inside PlainModel.
//
// Pipeline order (matching `modeling_suzume.py` exactly):
//   embedding -> 18 hybrid layers (6 SWA Attention + 12 complex-diagonal Reservoir, each + SwiGLU FFN)
//   -> norm_f -> CausalSDAMemory (32-tok blocks, FP32 delta + Algorithm R) -> lm_head -> TokenBinding
//
// Reuses XeStrata's shared compute stack (`rms_norm_rows`, `bf16_gemv_fp32_*`, `prefill::Gemm::bf16`,
// `rope_rows`, `kv_append`/`kv_append_steps`, `qsa_dense_attn_step`, `prompt_attn`, `swiglu_pair_16`,
// `add_inplace`, `sample_tokens`) and adds only the Suzume-specific SYCL primitives (`suzume.hpp`).
#include "strata/core/plain_model.hpp"

#include "strata/artifact/safetensors_dir.hpp"
#include "strata/core/constraint_upload.hpp"
#include "strata/core/gpu.hpp"
#include "strata/core/mapped_pages.hpp"
#include "strata/core/progress.hpp"
#include "strata/core/runtime.hpp"
#include "strata/core/suzume_binding.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/prompt_attn.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/rope.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/kernels/suzume.hpp"
#include "strata/platform/memory.hpp"
#include "strata/prefill/act_contract.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/prefill/kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <vector>

namespace strata::core {
namespace {

namespace k = strata::kernels;
namespace pf = strata::prefill;

constexpr int64_t kPageSize = 64;
constexpr int64_t kMaxChunk = 512;

struct SuzumeLayer {
    bool is_attn = false;
    int attn_idx = -1;
    int res_idx = -1;
    const float* norm1 = nullptr;       ///< [D] FP32
    const float* norm2 = nullptr;       ///< [D] FP32
    // Attention weights (is_attn == true)
    const uint16_t* qkv_w = nullptr;    ///< [Q + 2*KV, D] BF16
    const uint16_t* q_w = nullptr;      ///< row view into qkv_w
    const uint16_t* k_w = nullptr;      ///< row view into qkv_w
    const uint16_t* v_w = nullptr;      ///< row view into qkv_w
    const uint16_t* o_w = nullptr;      ///< [D, D] BF16
    // Reservoir weights (is_attn == false)
    const uint16_t* proj_w = nullptr;   ///< [R, D] BF16
    const float* lam_real = nullptr;    ///< [R] FP32
    const float* lam_imag = nullptr;    ///< [R] FP32
    const float* input_scale = nullptr; ///< [R] FP32
    const uint16_t* res_out_w = nullptr;  ///< [D, R] BF16
    const uint16_t* res_gate_w = nullptr; ///< [D, D] BF16
    // FFN weights (every layer)
    const uint16_t* w12 = nullptr;      ///< [2*FF, D] BF16 ([gate | up])
    const uint16_t* w12_gate = nullptr; ///< row view [0, FF)
    const uint16_t* w12_up = nullptr;   ///< row view [FF, 2*FF)
    const uint16_t* w3 = nullptr;       ///< [D, FF] BF16
};

}  // namespace

struct PlainModel::SuzumeState {
    std::unique_ptr<artifact::SafeTensorsDir> st_dir;
    strata::gpu::Stream cs = nullptr;
    std::vector<void*> allocs;

    // Dimensions
    int64_t D = 0;
    int64_t FF = 0;
    int64_t V = 0;
    int64_t n_layer = 0;
    int64_t n_head = 0;
    int64_t n_kv = 0;
    int64_t hd = 0;
    int64_t R = 0;
    int64_t window = 512;
    int64_t max_cells = 0;
    float eps = 1e-6f;
    k::RopeScaling rope_scaling{};
    k::QsaShapes qs{};

    // Weights
    const uint16_t* emb_w = nullptr;    ///< [V, D] BF16 on device
    const float* norm_f = nullptr;      ///< [D] FP32 on device
    const uint16_t* head_w = nullptr;   ///< [V, D] BF16 on device (or == emb_w if tied)
    std::vector<SuzumeLayer> layers;

    // CausalSDAMemory weights & parameters
    bool has_sda = false;
    int64_t sda_k = 64;
    int64_t sda_v = 128;
    int64_t sda_cap = 256;
    int64_t sda_block = 32;
    int64_t sda_seed = 713;
    float sda_beta = 0.25f;
    float sda_scale = 4.0f;
    float sda_gate_bias = 0.0f;
    const uint16_t* mem_q_w = nullptr;     ///< [K, D] BF16
    const uint16_t* mem_k_w = nullptr;     ///< [K, D] BF16
    const uint16_t* mem_v_w = nullptr;     ///< [V_sda, D] BF16
    const uint16_t* mem_gate_w = nullptr;  ///< [1, D] BF16
    const uint16_t* mem_out_w = nullptr;   ///< [D, V_sda] BF16

    // TokenBinding (host)
    bool has_binding = false;
    SuzumeTokenBinding binding;

    // Persistent recurrent & KV states on device
    int64_t n_attn = 0;
    int64_t n_res = 0;
    int64_t ring_pages = 0;
    int64_t ring_cells = 0;
    int32_t* page_table = nullptr;          ///< [max_pages] i32: p -> p % ring_pages
    std::vector<uint16_t*> k_pool;          ///< [n_attn], each [ring_pages][n_kv][64][hd] FP16
    std::vector<uint16_t*> v_pool;          ///< [n_attn], each [ring_pages][n_kv][64][hd] FP16
    std::vector<float*> res_re;             ///< [n_res], each [R] FP32
    std::vector<float*> res_im;             ///< [n_res], each [R] FP32
    // SDA state
    float* sda_fast = nullptr;              ///< [K, V_sda] FP32
    float* sda_keys = nullptr;              ///< [cap, K] FP32
    float* sda_values = nullptr;            ///< [cap, V_sda] FP32
    float* sda_pending = nullptr;           ///< [D] FP32
    int64_t sda_count = 0;
    int64_t sda_written = 0;

    // Shared GEMM + scratch workspace (sized for max_chunk = 512)
    pf::Gemm gemm;
    int64_t max_chunk = kMaxChunk;
    int max_t = 8;
    int32_t* tok_dev = nullptr;             ///< [max_chunk] i32
    float* h = nullptr;                     ///< [max_chunk, D] FP32
    float* xn = nullptr;                    ///< [max_chunk, D] FP32
    uint16_t* xn16 = nullptr;               ///< [max_chunk, max(D, R, FF)] BF16
    float* q_buf = nullptr;                 ///< [max_chunk, n_head * hd] FP32
    float* k_buf = nullptr;                 ///< [max_chunk, n_kv * hd] FP32
    float* v_buf = nullptr;                 ///< [max_chunk, n_kv * hd] FP32
    float* attn_out = nullptr;              ///< [max_chunk, D] FP32
    float* res_u = nullptr;                 ///< [max_chunk, R] FP32
    float* res_feat = nullptr;              ///< [max_chunk, R] FP32
    float* res_o = nullptr;                 ///< [max_chunk, D] FP32
    float* res_g = nullptr;                 ///< [max_chunk, D] FP32
    float* ffn_gu = nullptr;                ///< [max_chunk, 2 * FF] FP32
    uint16_t* ffn_act16 = nullptr;          ///< [max_chunk, FF] BF16
    float* ffn_act32 = nullptr;             ///< [FF] FP32 (T=1 decode SwiGLU)
    float* sda_q = nullptr;                 ///< [sda_block, K] FP32
    float* sda_gate = nullptr;              ///< [sda_block] FP32
    float* sda_mixed = nullptr;             ///< [sda_block, V_sda] FP32
    float* sda_out = nullptr;               ///< [sda_block, D] FP32
    float* sda_pooled = nullptr;            ///< [D] FP32
    float* sda_k_buf = nullptr;             ///< [K] FP32
    float* sda_v_buf = nullptr;             ///< [V_sda] FP32
    int32_t* steps_dev = nullptr;           ///< [max_chunk * kStepCount] i32
    float* dense_scratch = nullptr;         ///< qsa_dense_attn_step/batch scratch
    float* logits_dev = nullptr;            ///< [max_t, V] FP32
    int32_t* out_tok_dev = nullptr;         ///< [max_t] i32
    int32_t* boost_rows_dev = nullptr;      ///< [max_t] i32
    int32_t* boost_ids_dev = nullptr;       ///< [max_t] i32
    float* boost_vals_dev = nullptr;        ///< [max_t] FP32

    // Sampler constraints (greedy by default, matching PlainModel::sampler_)
    k::SamplerParams sampler = [] {
        k::SamplerParams p{};
        p.greedy = true;
        return p;
    }();
    bool bias_on = false;
    float* bias_dev = nullptr;
    bool bias_alt_on = false;
    float* bias_alt_dev = nullptr;
    uint64_t bias_alt_mask = 0;
    bool allowed_on = false;
    uint32_t* allowed_dev = nullptr;
    int hist_len = 0;
    size_t hist_cap = 0;
    int32_t* hist_dev = nullptr;
    bool nonfinite = false;

    std::vector<int32_t> empty_drafts;

    ~SuzumeState() {
        if (cs) strata::gpu::stream_sync(cs);
        for (void* p : allocs) strata::gpu::free(p);
        allocs.clear();
        if (cs) strata::gpu::stream_destroy(cs);
    }

    template <typename T>
    bool alloc(T*& ptr, size_t count, const char* what, std::string& err) {
        void* p = nullptr;
        const size_t bytes = count * sizeof(T);
        if (bytes == 0) {
            ptr = nullptr;
            return true;
        }
        if (!strata::gpu::alloc_device(&p, bytes)) {
            err = std::string("suzume: no VRAM for ") + what + " (" + std::to_string(bytes) + " bytes)";
            return false;
        }
        allocs.push_back(p);
        ptr = static_cast<T*>(p);
        return true;
    }

    bool upload_bf16(const std::string& name, std::initializer_list<int64_t> shape, const uint16_t*& out,
                     std::string& err) {
        try {
            const auto v = st_dir->view(name, "BF16", shape);
            void* d = nullptr;
            if (!strata::gpu::alloc_device(&d, static_cast<size_t>(v.bytes))) {
                err = "suzume: no VRAM for " + name;
                return false;
            }
            allocs.push_back(d);
            if (!strata::gpu::copy(d, v.data, static_cast<size_t>(v.bytes))) {
                err = "suzume: uploading " + name + " failed";
                return false;
            }
            release_mapped_pages(v.data, static_cast<size_t>(v.bytes));
            out = static_cast<const uint16_t*>(d);
            return true;
        } catch (const std::exception& e) {
            err = std::string("suzume: ") + e.what();
            return false;
        }
    }

    bool upload_f32_1d(const std::string& name, int64_t expect_elems, const float*& out, std::string& err) {
        try {
            const auto v = st_dir->view(name);
            if (v.elements() != expect_elems || (v.dtype != "BF16" && v.dtype != "F32")) {
                err = "suzume: " + name + ": unexpected dtype " + v.dtype + " or element count";
                return false;
            }
            std::vector<float> wide;
            const void* src = v.data;
            if (v.dtype == "BF16") {
                wide.resize(static_cast<size_t>(expect_elems));
                const auto* h16 = reinterpret_cast<const uint16_t*>(v.data);
                for (int64_t i = 0; i < expect_elems; ++i) wide[static_cast<size_t>(i)] = bf16_bits_to_f32(h16[i]);
                src = wide.data();
            }
            void* d = nullptr;
            const size_t bytes = static_cast<size_t>(expect_elems) * sizeof(float);
            if (!strata::gpu::alloc_device(&d, bytes)) {
                err = "suzume: no VRAM for " + name;
                return false;
            }
            allocs.push_back(d);
            if (!strata::gpu::copy(d, src, bytes)) {
                err = "suzume: uploading " + name + " failed";
                return false;
            }
            release_mapped_pages(v.data, static_cast<size_t>(v.bytes));
            out = static_cast<const float*>(d);
            return true;
        } catch (const std::exception& e) {
            err = std::string("suzume: ") + e.what();
            return false;
        }
    }

    bool read_scalar_f32(const std::string& name, float& out, std::string& err) {
        try {
            const auto v = st_dir->view(name);
            if (v.elements() != 1 || (v.dtype != "BF16" && v.dtype != "F32")) {
                err = "suzume: " + name + ": expected 1 BF16/F32 scalar";
                return false;
            }
            if (v.dtype == "BF16") {
                out = bf16_bits_to_f32(*reinterpret_cast<const uint16_t*>(v.data));
            } else {
                std::memcpy(&out, v.data, sizeof(float));
            }
            return true;
        } catch (const std::exception& e) {
            err = std::string("suzume: ") + e.what();
            return false;
        }
    }

    void proj_bf16(const float* x_f32, const uint16_t* x_bf16, const uint16_t* w, float* y, int64_t rows, int64_t N,
                   int64_t K, bool accumulate = false) {
        if (rows == 1 && !accumulate) {
            k::bf16_gemv_fp32_mmvf(x_f32, w, y, K, N, cs);
            return;
        }
        const uint16_t* x16 = x_bf16;
        if (!x16) {
            k::suzume_f32_to_bf16(x_f32, xn16, rows * K, cs);
            x16 = xn16;
        }
        gemm.bf16(x16, w, y, rows, N, K, N, accumulate);
    }

    bool run_tokens(const int32_t* tokens, int64_t n, int64_t pos, bool all_rows_logits, int32_t* out_tok,
                    float* out_logits, std::string& err) {
        if (n <= 0) return true;
        if (pos < 0 || pos + n > max_cells) {
            err = "suzume: context length " + std::to_string(pos + n) + " exceeds limit " + std::to_string(max_cells);
            return false;
        }
        if (all_rows_logits && n > max_t) {
            err = "suzume: forward window " + std::to_string(n) + " exceeds max_t " + std::to_string(max_t);
            return false;
        }

        // Only emit logits for `[first_global, n)`.
        const int64_t first_global = all_rows_logits ? 0 : (n - 1);
        std::vector<SuzumeTokenBinding::Boost> boosts;

        for (int64_t off = 0; off < n; off += max_chunk) {
            const int64_t c = std::min<int64_t>(max_chunk, n - off);
            const int64_t p0 = pos + off;

            // 1. Token embedding lookup on device
            if (!strata::gpu::copy_async(tok_dev, tokens + off, static_cast<size_t>(c) * sizeof(int32_t), cs)) {
                err = std::string("suzume: copy tokens failed: ") + strata::gpu::last_error();
                return false;
            }
            k::suzume_embed_bf16(emb_w, tok_dev, h, c, D, V, cs);

            // Prepare step descriptors for Attention KV append / decode
            if (c == 1) {
                int32_t hstep[k::kStepCount];
                k::qsa_step_fill(hstep, p0, qs);
                if (!strata::gpu::copy_async(steps_dev, hstep, sizeof(hstep), cs)) {
                    err = std::string("suzume: copy step failed: ") + strata::gpu::last_error();
                    return false;
                }
            } else {
                k::qsa_prompt_steps(steps_dev, nullptr, nullptr, nullptr, p0, c, qs, cs);
            }

            // 2. 18 hybrid layers
            for (int64_t l = 0; l < n_layer; ++l) {
                const SuzumeLayer& ly = layers[static_cast<size_t>(l)];
                k::rms_norm_rows(h, ly.norm1, 1, xn, nullptr, static_cast<int>(D), static_cast<int>(c), eps, cs);

                if (ly.is_attn) {
                    const size_t ai = static_cast<size_t>(ly.attn_idx);
                    if (c == 1) {
                        if (!k::bf16_gemv_fp32_triple(xn, ly.q_w, q_buf, n_head * hd, ly.k_w, k_buf, n_kv * hd,
                                                      ly.v_w, v_buf, n_kv * hd, D, cs)) {
                            k::bf16_gemv_fp32_mmvf(xn, ly.q_w, q_buf, D, n_head * hd, cs);
                            k::bf16_gemv_fp32_mmvf(xn, ly.k_w, k_buf, D, n_kv * hd, cs);
                            k::bf16_gemv_fp32_mmvf(xn, ly.v_w, v_buf, D, n_kv * hd, cs);
                        }
                    } else {
                        k::suzume_f32_to_bf16(xn, xn16, c * D, cs);
                        gemm.bf16(xn16, ly.q_w, q_buf, c, n_head * hd, D);
                        gemm.bf16(xn16, ly.k_w, k_buf, c, n_kv * hd, D);
                        gemm.bf16(xn16, ly.v_w, v_buf, c, n_kv * hd, D);
                    }

                    // NeoX half-split RoPE (no QK-norm)
                    k::rope_rows(q_buf, q_buf, c, n_head, static_cast<int>(hd), n_head * hd, n_head * hd,
                                 static_cast<int>(hd), rope_scaling, nullptr, p0, cs);
                    k::rope_rows(k_buf, k_buf, c, n_kv, static_cast<int>(hd), n_kv * hd, n_kv * hd,
                                 static_cast<int>(hd), rope_scaling, nullptr, p0, cs);

                    // Append K/V to SWA ring pool
                    if (c == 1) {
                        k::kv_append_step(k_pool[ai], v_pool[ai], page_table, steps_dev, k_buf, v_buf, qs, cs);
                        k::QsaAttnPools pools{};
                        pools.k_pool = k_pool[ai];
                        pools.v_pool = v_pool[ai];
                        pools.page_table = page_table;
                        k::qsa_dense_attn_step(q_buf, pools, steps_dev, window, qs, dense_scratch, attn_out, cs,
                                               window);
                    } else {
                        k::kv_append_steps(k_pool[ai], v_pool[ai], page_table, steps_dev, k::kStepCount, k_buf, v_buf,
                                           static_cast<int>(n_kv * hd), static_cast<int>(c), qs, cs);
                        k::QsaAttnPools pools{};
                        pools.k_pool = k_pool[ai];
                        pools.v_pool = v_pool[ai];
                        pools.page_table = page_table;
                        if (!k::prompt_attn(q_buf, pools, p0, c, qs, attn_out, cs, window)) {
                            k::qsa_dense_attn_batch(q_buf, pools, steps_dev, window, qs, dense_scratch, attn_out, c,
                                                    cs, window);
                        }
                    }

                    // Output projection + residual add
                    if (c == 1) {
                        k::bf16_gemv_fp32_mmvf(attn_out, ly.o_w, xn, D, D, cs);
                        k::add_inplace(h, xn, D, cs);
                    } else {
                        k::suzume_f32_to_bf16(attn_out, xn16, c * D, cs);
                        gemm.bf16(xn16, ly.o_w, h, c, D, D, D, /*accumulate=*/true);
                    }
                } else {
                    const size_t ri = static_cast<size_t>(ly.res_idx);
                    if (c == 1) {
                        k::bf16_gemv_fp32_mmvf(xn, ly.proj_w, res_u, D, R, cs);
                        k::bf16_gemv_fp32_mmvf(xn, ly.res_gate_w, res_g, D, D, cs);
                    } else {
                        k::suzume_f32_to_bf16(xn, xn16, c * D, cs);
                        gemm.bf16(xn16, ly.proj_w, res_u, c, R, D);
                        gemm.bf16(xn16, ly.res_gate_w, res_g, c, D, D);
                    }
                    k::suzume_reservoir_step(res_u, ly.input_scale, ly.lam_real, ly.lam_imag, res_re[ri], res_im[ri],
                                             res_feat, c, R, /*bf16_round_feat=*/true, cs);
                    if (c == 1) {
                        k::bf16_gemv_fp32_mmvf(res_feat, ly.res_out_w, res_o, R, D, cs);
                    } else {
                        k::suzume_f32_to_bf16(res_feat, xn16, c * R, cs);
                        gemm.bf16(xn16, ly.res_out_w, res_o, c, D, R);
                    }
                    k::suzume_gated_residual_add(h, res_o, res_g, c * D, cs);
                }

                // FFN (SwiGLU) + residual add
                k::rms_norm_rows(h, ly.norm2, 1, xn, nullptr, static_cast<int>(D), static_cast<int>(c), eps, cs);
                if (c == 1) {
                    if (k::bf16_gemv_fp32_swiglu(xn, ly.w12_gate, ly.w12_up, ffn_act32, D, FF, cs)) {
                        k::bf16_gemv_fp32_mmvf(ffn_act32, ly.w3, xn, FF, D, cs);
                        k::add_inplace(h, xn, D, cs);
                    } else {
                        k::bf16_gemv_fp32_mmvf(xn, ly.w12, ffn_gu, D, 2 * FF, cs);
                        pf::swiglu_pair_16(pf::ActView{ffn_gu, 1, 2 * FF, 2 * FF, pf::ActDtype::FP32}, {},
                                           pf::ActView{ffn_act16, 1, FF, FF, pf::ActDtype::BF16}, cs);
                        gemm.bf16(ffn_act16, ly.w3, h, 1, D, FF, D, /*accumulate=*/true);
                    }
                } else {
                    k::suzume_f32_to_bf16(xn, xn16, c * D, cs);
                    gemm.bf16(xn16, ly.w12, ffn_gu, c, 2 * FF, D);
                    pf::swiglu_pair_16(pf::ActView{ffn_gu, c, 2 * FF, 2 * FF, pf::ActDtype::FP32}, {},
                                       pf::ActView{ffn_act16, c, FF, FF, pf::ActDtype::BF16}, cs);
                    gemm.bf16(ffn_act16, ly.w3, h, c, D, FF, D, /*accumulate=*/true);
                }
            }

            // 3. Final RMSNorm (`norm_f`) BEFORE CausalSDAMemory
            k::rms_norm_rows(h, norm_f, 1, h, nullptr, static_cast<int>(D), static_cast<int>(c), eps, cs);

            // 4. CausalSDAMemory (32-token blocks, all FP32 state/archive)
            if (has_sda) {
                int64_t so = 0;
                while (so < c) {
                    const int64_t sub = std::min<int64_t>(sda_block - sda_count, c - so);
                    float* x_sub = h + so * D;
                    const int64_t cap_used = std::min<int64_t>(sda_written, sda_cap);

                    if (sub == 1) {
                        k::bf16_gemv_fp32_mmvf(x_sub, mem_q_w, sda_q, D, sda_k, cs);
                        k::bf16_gemv_fp32_mmvf(x_sub, mem_gate_w, sda_gate, D, 1, cs);
                    } else {
                        k::suzume_f32_to_bf16(x_sub, xn16, sub * D, cs);
                        gemm.bf16(xn16, mem_q_w, sda_q, sub, sda_k, D);
                        gemm.bf16(xn16, mem_gate_w, sda_gate, sub, 1, D);
                    }
                    k::suzume_sda_read(sda_q, sda_gate, sda_gate_bias, sda_fast, sda_keys, sda_values, cap_used,
                                       sda_scale, sda_mixed, sub, sda_k, sda_v, /*bf16_round_out=*/true, cs);
                    if (sub == 1) {
                        k::bf16_gemv_fp32_mmvf(sda_mixed, mem_out_w, sda_out, sda_v, D, cs);
                    } else {
                        k::suzume_f32_to_bf16(sda_mixed, xn16, sub * sda_v, cs);
                        gemm.bf16(xn16, mem_out_w, sda_out, sub, D, sda_v);
                    }

                    // IMPORTANT: `pending` accumulates pre-residual `x_sub` (modeling_suzume.py L263-264).
                    const bool finalize = (sda_count + sub == sda_block);
                    k::suzume_sda_pending_add(x_sub, sda_pending, sda_pooled, sub, D, sda_block, finalize, cs);
                    k::add_inplace(x_sub, sda_out, sub * D, cs);
                    sda_count += sub;

                    if (finalize) {
                        int64_t slot = -1;
                        if (sda_written < sda_cap) {
                            slot = sda_written;
                        } else if (sda_cap > 0) {
                            const uint64_t rng_seed =
                                (static_cast<uint64_t>(sda_seed) << 48) + static_cast<uint64_t>(sda_written);
                            const uint64_t draw =
                                python_mt19937_randrange(rng_seed, static_cast<uint64_t>(sda_written + 1));
                            if (draw < static_cast<uint64_t>(sda_cap)) slot = static_cast<int64_t>(draw);
                        }
                        k::bf16_gemv_fp32_mmvf(sda_pooled, mem_k_w, sda_k_buf, D, sda_k, cs);
                        k::bf16_gemv_fp32_mmvf(sda_pooled, mem_v_w, sda_v_buf, D, sda_v, cs);
                        k::suzume_sda_write(sda_k_buf, sda_v_buf, sda_fast, sda_keys, sda_values, slot, sda_cap,
                                            sda_beta, sda_k, sda_v, cs);
                        sda_count = 0;
                        ++sda_written;
                    }
                    so += sub;
                }
            }

            // 5. TokenBinding archive advance (always on every token; boosts only for `[first_in_chunk, c)`)
            const int64_t first_in_chunk = std::clamp<int64_t>(first_global - off, 0, c);
            const int64_t lm_rows = c - first_in_chunk;
            boosts.clear();
            if (has_binding) {
                binding.update(tokens + off, c, p0, first_in_chunk, boosts);
            }

            // 6. LM Head + TokenBinding logit scatter-add + Sampling
            if (lm_rows > 0) {
                const float* h_lm = h + first_in_chunk * D;
                if (lm_rows == 1) {
                    k::bf16_gemv_fp32_mmvf(h_lm, head_w, logits_dev, D, V, cs);
                } else {
                    k::suzume_f32_to_bf16(h_lm, xn16, lm_rows * D, cs);
                    gemm.bf16(xn16, head_w, logits_dev, lm_rows, V, D);
                }

                // Apply TokenBinding sparse logit boosts before copying logits or sampling!
                if (boosts.size() == 1) {
                    k::suzume_logit_add_one(logits_dev, boosts[0].row, V, boosts[0].token_id, boosts[0].delta, cs);
                } else if (!boosts.empty()) {
                    const size_t nb = boosts.size();
                    std::vector<int32_t> hr(nb), hi(nb);
                    std::vector<float> hv(nb);
                    for (size_t b = 0; b < nb; ++b) {
                        hr[b] = boosts[b].row;
                        hi[b] = boosts[b].token_id;
                        hv[b] = boosts[b].delta;
                    }
                    if (!strata::gpu::copy_async(boost_rows_dev, hr.data(), nb * sizeof(int32_t), cs) ||
                        !strata::gpu::copy_async(boost_ids_dev, hi.data(), nb * sizeof(int32_t), cs) ||
                        !strata::gpu::copy_async(boost_vals_dev, hv.data(), nb * sizeof(float), cs)) {
                        err = std::string("suzume: copy binding boosts failed: ") + strata::gpu::last_error();
                        return false;
                    }
                    k::suzume_logit_add_batch(logits_dev, V, boost_rows_dev, boost_ids_dev, boost_vals_dev,
                                              static_cast<int64_t>(nb), cs);
                }

                if (out_logits != nullptr) {
                    const size_t dst_off = static_cast<size_t>(off + first_in_chunk - first_global) *
                                           static_cast<size_t>(V);
                    if (!strata::gpu::copy_async(out_logits + dst_off, logits_dev,
                                                 static_cast<size_t>(lm_rows) * static_cast<size_t>(V) * sizeof(float),
                                                 cs)) {
                        err = std::string("suzume: copy logits failed: ") + strata::gpu::last_error();
                        return false;
                    }
                }

                if (out_tok != nullptr) {
                    k::SamplerParams sp = sampler;
                    sp.counter = static_cast<uint64_t>(p0 + first_in_chunk);
                    sp.logit_bias = bias_on ? bias_dev : nullptr;
                    sp.logit_bias_alt = bias_alt_on ? bias_alt_dev : nullptr;
                    sp.logit_bias_alt_mask =
                        (bias_alt_on && off + first_in_chunk >= first_global &&
                         (off + first_in_chunk - first_global) < 64)
                            ? (bias_alt_mask >> (off + first_in_chunk - first_global))
                            : 0ull;
                    sp.allowed = allowed_on ? allowed_dev : nullptr;
                    const bool use_hist = hist_len > 0 && sp.penalty_last_n > 0;
                    k::sample_tokens(logits_dev, static_cast<int>(lm_rows), static_cast<int>(V),
                                     use_hist ? hist_dev : nullptr, use_hist ? hist_len : 0, sp, out_tok_dev, cs);
                    const size_t tok_off = static_cast<size_t>(off + first_in_chunk - first_global);
                    if (!strata::gpu::copy_async(out_tok + tok_off, out_tok_dev,
                                                 static_cast<size_t>(lm_rows) * sizeof(int32_t), cs)) {
                        err = std::string("suzume: copy sampled tokens failed: ") + strata::gpu::last_error();
                        return false;
                    }
                }
            }
        }

        if (!strata::gpu::stream_sync(cs)) {
            err = std::string("suzume: stream sync failed: ") + strata::gpu::last_error();
            return false;
        }
        if (out_logits != nullptr) {
            const size_t total_l = static_cast<size_t>(n - first_global) * static_cast<size_t>(V);
            for (size_t i = 0; i < total_l; ++i) {
                if (!std::isfinite(out_logits[i])) {
                    nonfinite = true;
                    break;
                }
            }
        }
        progress_beat();
        progress_tick();
        return true;
    }
};

void PlainModel::suzume_free(SuzumeState* p) { delete p; }

bool PlainModel::load_suzume(std::string& err) {
    if (opt_.cpu || opt_.gpu_layers == 0) {
        err = "plain model: Suzume-1Bv0 does not support --device cpu yet (GPU only)";
        return false;
    }
    if (opt_.encoder || opt_.vision || opt_.kv_i4r != 0 || opt_.batch_slots > 0 || !opt_.split_at.empty() ||
        opt_.split_auto) {
        err = "plain model: Suzume-1Bv0 supports single-GPU text generation only (no vision/encoder/batch/split/i4r)";
        return false;
    }

    const std::filesystem::path cfg_path = std::filesystem::path(opt_.gguf) / "config.json";
    std::ifstream cf(cfg_path, std::ios::binary);
    if (!cf) {
        err = "suzume: cannot open " + cfg_path.string();
        return false;
    }
    const std::string cfg((std::istreambuf_iterator<char>(cf)), std::istreambuf_iterator<char>());
    if (!read_suzume_config_json(cfg, spec_, err)) return false;

    auto st = std::make_unique<SuzumeState>();
    try {
        st->st_dir = std::make_unique<artifact::SafeTensorsDir>(opt_.gguf);
        if (Runtime::get().device().get_backend() == sycl::backend::ext_oneapi_level_zero) {
            for (const std::string& sp : st->st_dir->shard_paths()) strata::platform::drop_file_cache(sp);
        }
    } catch (const std::exception& e) {
        err = std::string("suzume: ") + e.what();
        return false;
    }

    st->cs = strata::gpu::stream_create();
    if (!st->cs) {
        err = "suzume: failed to create compute stream";
        return false;
    }

    st->D = spec_.n_embd;
    st->FF = spec_.n_ff;
    st->V = spec_.vocab_padded;
    st->n_layer = spec_.n_layer;
    st->n_head = spec_.n_head;
    st->hd = spec_.key_length;
    st->n_kv = 0;
    for (int64_t l = 0; l < spec_.n_layer; ++l) {
        if (spec_.suzume_attn_layers[static_cast<size_t>(l)]) {
            st->n_kv = spec_.n_head_kv[static_cast<size_t>(l)];
            break;
        }
    }
    if (st->n_kv <= 0) {
        err = "suzume: no attention layers configured";
        return false;
    }
    st->R = spec_.suzume_banks * spec_.suzume_reservoir_dim;
    st->window = spec_.swa_window;
    st->max_cells = opt_.max_cells > 0 ? std::min<int64_t>(opt_.max_cells, spec_.context_length) : spec_.context_length;
    opt_.max_cells = st->max_cells;
    st->eps = static_cast<float>(spec_.rms_eps);
    st->max_t = std::max(1, opt_.max_t);
    st->max_chunk = (opt_.prompt_chunk > 0) ? std::min<int64_t>(kMaxChunk, opt_.prompt_chunk) : kMaxChunk;
    if (st->max_chunk < st->max_t) st->max_chunk = st->max_t;
    opt_.prompt_chunk = st->max_chunk;

    st->rope_scaling = k::RopeScaling{};
    st->rope_scaling.freq_base = spec_.rope_base;

    st->qs = k::QsaShapes{};
    st->qs.n_head = st->n_head;
    st->qs.n_head_kv = st->n_kv;
    st->qs.head_dim = st->hd;
    st->qs.n_rot = st->hd;
    st->qs.idx_dim = st->hd;
    st->qs.idx_n_head = 1;
    st->qs.idx_block = 4;
    st->qs.idx_top_k = st->window;
    st->qs.page_size = kPageSize;

    // Upload embedding, final norm, and lm_head
    if (!st->upload_bf16("embedding.weight", {st->V, st->D}, st->emb_w, err)) return false;
    if (!st->upload_f32_1d("norm_f.weight", st->D, st->norm_f, err)) return false;
    if (spec_.suzume_tie_word_embeddings && !st->st_dir->has("lm_head.weight")) {
        st->head_w = st->emb_w;
    } else {
        if (!st->upload_bf16("lm_head.weight", {st->V, st->D}, st->head_w, err)) return false;
    }

    // Upload 18 layers
    st->layers.resize(static_cast<size_t>(st->n_layer));
    int attn_i = 0, res_i = 0;
    for (int64_t l = 0; l < st->n_layer; ++l) {
        SuzumeLayer& ly = st->layers[static_cast<size_t>(l)];
        const std::string p = "layers." + std::to_string(l) + ".";
        ly.is_attn = spec_.suzume_attn_layers[static_cast<size_t>(l)];
        if (!st->upload_f32_1d(p + "norm1.weight", st->D, ly.norm1, err) ||
            !st->upload_f32_1d(p + "norm2.weight", st->D, ly.norm2, err) ||
            !st->upload_bf16(p + "ffn.w12.weight", {2 * st->FF, st->D}, ly.w12, err) ||
            !st->upload_bf16(p + "ffn.w3.weight", {st->D, st->FF}, ly.w3, err))
            return false;
        ly.w12_gate = ly.w12;
        ly.w12_up = ly.w12 + static_cast<size_t>(st->FF) * static_cast<size_t>(st->D);

        if (ly.is_attn) {
            ly.attn_idx = attn_i++;
            const int64_t qd = st->n_head * st->hd;
            const int64_t kvd = st->n_kv * st->hd;
            if (!st->upload_bf16(p + "qkv_proj.weight", {qd + 2 * kvd, st->D}, ly.qkv_w, err) ||
                !st->upload_bf16(p + "out_proj.weight", {st->D, qd}, ly.o_w, err))
                return false;
            ly.q_w = ly.qkv_w;
            ly.k_w = ly.qkv_w + static_cast<size_t>(qd) * static_cast<size_t>(st->D);
            ly.v_w = ly.k_w + static_cast<size_t>(kvd) * static_cast<size_t>(st->D);
        } else {
            ly.res_idx = res_i++;
            if (!st->upload_bf16(p + "projection", {st->R, st->D}, ly.proj_w, err) ||
                !st->upload_f32_1d(p + "lam_real", st->R, ly.lam_real, err) ||
                !st->upload_f32_1d(p + "lam_imag", st->R, ly.lam_imag, err) ||
                !st->upload_f32_1d(p + "input_scale", st->R, ly.input_scale, err) ||
                !st->upload_bf16(p + "out_proj.weight", {st->D, st->R}, ly.res_out_w, err) ||
                !st->upload_bf16(p + "gate_proj.weight", {st->D, st->D}, ly.res_gate_w, err))
                return false;
        }
    }
    st->n_attn = attn_i;
    st->n_res = res_i;

    // Upload CausalSDAMemory weights
    st->has_sda = spec_.suzume_has_sda;
    if (st->has_sda) {
        st->sda_k = spec_.suzume_sda_key_dim;
        st->sda_v = spec_.suzume_sda_value_dim;
        st->sda_cap = spec_.suzume_sda_capacity;
        st->sda_block = spec_.suzume_sda_block_size;
        st->sda_seed = spec_.suzume_sda_seed;
        st->sda_beta = static_cast<float>(spec_.suzume_sda_beta);
        float log_sc = 1.38629436f;
        if (!st->upload_bf16("memory.q.weight", {st->sda_k, st->D}, st->mem_q_w, err) ||
            !st->upload_bf16("memory.k.weight", {st->sda_k, st->D}, st->mem_k_w, err) ||
            !st->upload_bf16("memory.v.weight", {st->sda_v, st->D}, st->mem_v_w, err) ||
            !st->upload_bf16("memory.gate.weight", {1, st->D}, st->mem_gate_w, err) ||
            !st->upload_bf16("memory.out.weight", {st->D, st->sda_v}, st->mem_out_w, err) ||
            !st->read_scalar_f32("memory.gate.bias", st->sda_gate_bias, err) ||
            !st->read_scalar_f32("memory.log_scale", log_sc, err))
            return false;
        const float clamped = std::clamp(log_sc, -1.38629436f, 3.46573590f);
        st->sda_scale = std::exp(clamped);
    }

    // Load TokenBinding weights on host
    st->has_binding = spec_.suzume_has_binding;
    if (st->has_binding) {
        try {
            const auto ep = st->st_dir->view("binding.endpoint.weight", "BF16");
            const auto wr = st->st_dir->view("binding.writer.weight", "BF16");
            const auto rd = st->st_dir->view("binding.reader.weight", "BF16");
            const auto sf = st->st_dir->view("binding.surface", "I64", {st->V});
            if (ep.shape.size() != 2 || ep.shape[1] != 4 || wr.shape != ep.shape || rd.shape != ep.shape) {
                err = "suzume: unexpected binding classifier weight shape";
                return false;
            }
            if (!st->binding.init(st->V, ep.shape[0], reinterpret_cast<const uint16_t*>(ep.data),
                                  reinterpret_cast<const uint16_t*>(wr.data), reinterpret_cast<const uint16_t*>(rd.data),
                                  reinterpret_cast<const int64_t*>(sf.data), err))
                return false;
        } catch (const std::exception& e) {
            err = std::string("suzume: ") + e.what();
            return false;
        }
    }

    // Allocate SWA KV ring pools (18 pages = 1152 cells -> safe for window=512 + chunk=512 at any alignment)
    st->ring_pages = (st->window + st->max_chunk + 2 * kPageSize - 1) / kPageSize;
    st->ring_cells = st->ring_pages * kPageSize;
    const int64_t max_pages = (st->max_cells + kPageSize - 1) / kPageSize;
    if (!st->alloc(st->page_table, static_cast<size_t>(max_pages), "page_table", err)) return false;
    {
        std::vector<int32_t> hpt(static_cast<size_t>(max_pages));
        for (int64_t p = 0; p < max_pages; ++p) hpt[static_cast<size_t>(p)] = static_cast<int32_t>(p % st->ring_pages);
        if (!strata::gpu::copy(st->page_table, hpt.data(), hpt.size() * sizeof(int32_t))) {
            err = "suzume: uploading page_table failed";
            return false;
        }
    }
    const size_t pool_elems = static_cast<size_t>(st->ring_pages) * static_cast<size_t>(st->n_kv) *
                              static_cast<size_t>(kPageSize) * static_cast<size_t>(st->hd);
    st->k_pool.resize(static_cast<size_t>(st->n_attn), nullptr);
    st->v_pool.resize(static_cast<size_t>(st->n_attn), nullptr);
    for (int64_t a = 0; a < st->n_attn; ++a) {
        if (!st->alloc(st->k_pool[static_cast<size_t>(a)], pool_elems, "k_pool", err) ||
            !st->alloc(st->v_pool[static_cast<size_t>(a)], pool_elems, "v_pool", err))
            return false;
    }

    // Allocate Reservoir states
    st->res_re.resize(static_cast<size_t>(st->n_res), nullptr);
    st->res_im.resize(static_cast<size_t>(st->n_res), nullptr);
    for (int64_t r = 0; r < st->n_res; ++r) {
        if (!st->alloc(st->res_re[static_cast<size_t>(r)], static_cast<size_t>(st->R), "res_re", err) ||
            !st->alloc(st->res_im[static_cast<size_t>(r)], static_cast<size_t>(st->R), "res_im", err))
            return false;
    }

    // Allocate SDA states & buffers
    if (st->has_sda) {
        if (!st->alloc(st->sda_fast, static_cast<size_t>(st->sda_k * st->sda_v), "sda_fast", err) ||
            !st->alloc(st->sda_keys, static_cast<size_t>(std::max<int64_t>(1, st->sda_cap) * st->sda_k), "sda_keys",
                       err) ||
            !st->alloc(st->sda_values, static_cast<size_t>(std::max<int64_t>(1, st->sda_cap) * st->sda_v), "sda_values",
                       err) ||
            !st->alloc(st->sda_pending, static_cast<size_t>(st->D), "sda_pending", err) ||
            !st->alloc(st->sda_q, static_cast<size_t>(st->sda_block * st->sda_k), "sda_q", err) ||
            !st->alloc(st->sda_gate, static_cast<size_t>(st->sda_block), "sda_gate", err) ||
            !st->alloc(st->sda_mixed, static_cast<size_t>(st->sda_block * st->sda_v), "sda_mixed", err) ||
            !st->alloc(st->sda_out, static_cast<size_t>(st->sda_block * st->D), "sda_out", err) ||
            !st->alloc(st->sda_pooled, static_cast<size_t>(st->D), "sda_pooled", err) ||
            !st->alloc(st->sda_k_buf, static_cast<size_t>(st->sda_k), "sda_k_buf", err) ||
            !st->alloc(st->sda_v_buf, static_cast<size_t>(st->sda_v), "sda_v_buf", err))
            return false;
    }

    // Shared GEMM & workspace
    if (!st->gemm.init(st->cs, 4096, err)) return false;
    const int64_t mc = st->max_chunk;
    const int64_t max_w16 = std::max({st->D, st->R, st->FF, st->sda_v});
    const uint64_t ds_floats = k::qsa_decode_attn_scratch_floats(st->window, st->qs) * static_cast<uint64_t>(mc);
    if (!st->alloc(st->tok_dev, static_cast<size_t>(mc), "tok_dev", err) ||
        !st->alloc(st->h, static_cast<size_t>(mc * st->D), "h", err) ||
        !st->alloc(st->xn, static_cast<size_t>(mc * st->D), "xn", err) ||
        !st->alloc(st->xn16, static_cast<size_t>(mc * max_w16), "xn16", err) ||
        !st->alloc(st->q_buf, static_cast<size_t>(mc * st->n_head * st->hd), "q_buf", err) ||
        !st->alloc(st->k_buf, static_cast<size_t>(mc * st->n_kv * st->hd), "k_buf", err) ||
        !st->alloc(st->v_buf, static_cast<size_t>(mc * st->n_kv * st->hd), "v_buf", err) ||
        !st->alloc(st->attn_out, static_cast<size_t>(mc * st->D), "attn_out", err) ||
        !st->alloc(st->res_u, static_cast<size_t>(mc * st->R), "res_u", err) ||
        !st->alloc(st->res_feat, static_cast<size_t>(mc * st->R), "res_feat", err) ||
        !st->alloc(st->res_o, static_cast<size_t>(mc * st->D), "res_o", err) ||
        !st->alloc(st->res_g, static_cast<size_t>(mc * st->D), "res_g", err) ||
        !st->alloc(st->ffn_gu, static_cast<size_t>(mc * 2 * st->FF), "ffn_gu", err) ||
        !st->alloc(st->ffn_act16, static_cast<size_t>(mc * st->FF), "ffn_act16", err) ||
        !st->alloc(st->ffn_act32, static_cast<size_t>(st->FF), "ffn_act32", err) ||
        !st->alloc(st->steps_dev, static_cast<size_t>(mc * k::kStepCount), "steps_dev", err) ||
        !st->alloc(st->dense_scratch, static_cast<size_t>(ds_floats), "dense_scratch", err) ||
        !st->alloc(st->logits_dev, static_cast<size_t>(st->max_t) * static_cast<size_t>(st->V), "logits_dev", err) ||
        !st->alloc(st->out_tok_dev, static_cast<size_t>(st->max_t), "out_tok_dev", err) ||
        !st->alloc(st->boost_rows_dev, static_cast<size_t>(st->max_t), "boost_rows_dev", err) ||
        !st->alloc(st->boost_ids_dev, static_cast<size_t>(st->max_t), "boost_ids_dev", err) ||
        !st->alloc(st->boost_vals_dev, static_cast<size_t>(st->max_t), "boost_vals_dev", err))
        return false;

    // Warm/tune decode BF16 MMVF shapes in place (no extra allocation)
    try {
        k::bf16_gemv_fp32_mmvf_multi_tune(st->D, st->D, st->cs, nullptr, 1);
        k::bf16_gemv_fp32_mmvf_multi_tune(st->D, st->R, st->cs, nullptr, 1);
        k::bf16_gemv_fp32_mmvf_multi_tune(st->R, st->D, st->cs, nullptr, 1);
        k::bf16_gemv_fp32_mmvf_multi_tune(st->FF, st->D, st->cs, nullptr, 1);
        k::bf16_gemv_fp32_mmvf_multi_tune(st->D, st->V, st->cs, st->head_w, 1);
    } catch (const std::exception& e) {
        err = std::string("suzume: tuning BF16 GEMV failed: ") + e.what();
        return false;
    }

    n_vocab_ = st->V;
    opt_.spec = 0;
    suzume_.reset(st.release());
    if (!suzume_reset(err)) return false;

    std::fprintf(stderr,
                 "xestrata plain: Suzume-1Bv0 loaded (%lld layers: %lld SWA-%lld + %lld Reservoir-%lld, SDA=%d, "
                 "Binding=%d, max_cells=%lld, KV ring=%lld cells)\n",
                 static_cast<long long>(suzume_->n_layer), static_cast<long long>(suzume_->n_attn),
                 static_cast<long long>(suzume_->window), static_cast<long long>(suzume_->n_res),
                 static_cast<long long>(suzume_->R), suzume_->has_sda ? 1 : 0, suzume_->has_binding ? 1 : 0,
                 static_cast<long long>(suzume_->max_cells), static_cast<long long>(suzume_->ring_cells));
    return true;
}

bool PlainModel::suzume_reset(std::string& err) {
    auto& st = *suzume_;
    st.nonfinite = false;
    const size_t pool_bytes = static_cast<size_t>(st.ring_pages) * static_cast<size_t>(st.n_kv) *
                              static_cast<size_t>(kPageSize) * static_cast<size_t>(st.hd) * sizeof(uint16_t);
    for (int64_t a = 0; a < st.n_attn; ++a) {
        if (!strata::gpu::memset(st.k_pool[static_cast<size_t>(a)], 0, pool_bytes) ||
            !strata::gpu::memset(st.v_pool[static_cast<size_t>(a)], 0, pool_bytes)) {
            err = "suzume: zeroing KV pools failed";
            return false;
        }
    }
    const size_t res_bytes = static_cast<size_t>(st.R) * sizeof(float);
    for (int64_t r = 0; r < st.n_res; ++r) {
        if (!strata::gpu::memset(st.res_re[static_cast<size_t>(r)], 0, res_bytes) ||
            !strata::gpu::memset(st.res_im[static_cast<size_t>(r)], 0, res_bytes)) {
            err = "suzume: zeroing reservoir states failed";
            return false;
        }
    }
    if (st.has_sda) {
        if (!strata::gpu::memset(st.sda_fast, 0, static_cast<size_t>(st.sda_k * st.sda_v) * sizeof(float)) ||
            !strata::gpu::memset(st.sda_keys, 0,
                                 static_cast<size_t>(std::max<int64_t>(1, st.sda_cap) * st.sda_k) * sizeof(float)) ||
            !strata::gpu::memset(st.sda_values, 0,
                                 static_cast<size_t>(std::max<int64_t>(1, st.sda_cap) * st.sda_v) * sizeof(float)) ||
            !strata::gpu::memset(st.sda_pending, 0, static_cast<size_t>(st.D) * sizeof(float))) {
            err = "suzume: zeroing SDA memory failed";
            return false;
        }
        st.sda_count = 0;
        st.sda_written = 0;
    }
    if (st.has_binding) st.binding.reset();
    return true;
}

bool PlainModel::suzume_forward(const int32_t* tokens, int T, int64_t pos, int32_t* out, float* logits,
                                std::string& err) {
    return suzume_->run_tokens(tokens, static_cast<int64_t>(T), pos, /*all_rows_logits=*/true, out, logits, err);
}

bool PlainModel::suzume_prompt(const int32_t* tokens, int64_t n, int64_t pos, int32_t* out, float* logits,
                               std::string& err) {
    return suzume_->run_tokens(tokens, n, pos, /*all_rows_logits=*/false, out, logits, err);
}

bool PlainModel::suzume_prompt_warm(std::string& err) {
    (void) err;
    return true;
}

bool PlainModel::suzume_save_state(int64_t tokens, Snapshot& snap, std::string& err) {
    auto& st = *suzume_;
    if (!strata::gpu::stream_sync(st.cs)) {
        err = std::string("suzume: save_state sync failed: ") + strata::gpu::last_error();
        return false;
    }
    snap = Snapshot{};
    snap.tokens = tokens;

    const size_t pool_bytes = static_cast<size_t>(st.ring_pages) * static_cast<size_t>(st.n_kv) *
                              static_cast<size_t>(kPageSize) * static_cast<size_t>(st.hd) * sizeof(uint16_t);
    auto push_dev = [&](const void* dev, size_t bytes, uint8_t ts) -> bool {
        std::vector<uint8_t> buf(bytes);
        if (bytes > 0 && !strata::gpu::copy(buf.data(), dev, bytes)) {
            err = std::string("suzume: save_state D2H failed: ") + strata::gpu::last_error();
            return false;
        }
        snap.parts.push_back(std::move(buf));
        snap.typesize.push_back(ts);
        return true;
    };

    // 1. KV ring pools (all 6 SWA layers)
    for (int64_t a = 0; a < st.n_attn; ++a) {
        if (!push_dev(st.k_pool[static_cast<size_t>(a)], pool_bytes, 2) ||
            !push_dev(st.v_pool[static_cast<size_t>(a)], pool_bytes, 2))
            return false;
    }
    // 2. Reservoir complex states
    const size_t res_bytes = static_cast<size_t>(st.R) * sizeof(float);
    for (int64_t r = 0; r < st.n_res; ++r) {
        if (!push_dev(st.res_re[static_cast<size_t>(r)], res_bytes, 4) ||
            !push_dev(st.res_im[static_cast<size_t>(r)], res_bytes, 4))
            return false;
    }
    // 3. CausalSDAMemory device state + scalars
    if (st.has_sda) {
        const int64_t cap_used = std::min<int64_t>(st.sda_written, st.sda_cap);
        if (!push_dev(st.sda_fast, static_cast<size_t>(st.sda_k * st.sda_v) * sizeof(float), 4) ||
            !push_dev(st.sda_keys, static_cast<size_t>(cap_used * st.sda_k) * sizeof(float), 4) ||
            !push_dev(st.sda_values, static_cast<size_t>(cap_used * st.sda_v) * sizeof(float), 4) ||
            !push_dev(st.sda_pending, static_cast<size_t>(st.D) * sizeof(float), 4))
            return false;
        std::vector<uint8_t> meta(16);
        std::memcpy(meta.data(), &st.sda_count, 8);
        std::memcpy(meta.data() + 8, &st.sda_written, 8);
        snap.parts.push_back(std::move(meta));
        snap.typesize.push_back(0);
    }
    // 4. TokenBinding host state
    if (st.has_binding) {
        std::vector<uint8_t> blob;
        st.binding.serialize(blob);
        snap.parts.push_back(std::move(blob));
        snap.typesize.push_back(0);
    }
    return true;
}

bool PlainModel::suzume_restore_state(const Snapshot& snap, std::string& err) {
    auto& st = *suzume_;
    const size_t expect_parts = static_cast<size_t>(st.n_attn * 2 + st.n_res * 2 + (st.has_sda ? 5 : 0) +
                                                    (st.has_binding ? 1 : 0));
    if (snap.parts.size() != expect_parts) {
        err = "suzume: snapshot part count mismatch";
        return false;
    }
    size_t idx = 0;
    const size_t pool_bytes = static_cast<size_t>(st.ring_pages) * static_cast<size_t>(st.n_kv) *
                              static_cast<size_t>(kPageSize) * static_cast<size_t>(st.hd) * sizeof(uint16_t);
    auto pull_dev = [&](void* dev, size_t expect_bytes) -> bool {
        const auto& p = snap.parts[idx++];
        if (p.size() != expect_bytes) {
            err = "suzume: snapshot part size mismatch";
            return false;
        }
        if (expect_bytes > 0 && !strata::gpu::copy(dev, p.data(), expect_bytes)) {
            err = std::string("suzume: restore_state H2D failed: ") + strata::gpu::last_error();
            return false;
        }
        return true;
    };

    for (int64_t a = 0; a < st.n_attn; ++a) {
        if (!pull_dev(st.k_pool[static_cast<size_t>(a)], pool_bytes) ||
            !pull_dev(st.v_pool[static_cast<size_t>(a)], pool_bytes))
            return false;
    }
    const size_t res_bytes = static_cast<size_t>(st.R) * sizeof(float);
    for (int64_t r = 0; r < st.n_res; ++r) {
        if (!pull_dev(st.res_re[static_cast<size_t>(r)], res_bytes) ||
            !pull_dev(st.res_im[static_cast<size_t>(r)], res_bytes))
            return false;
    }
    if (st.has_sda) {
        const auto& p_fast = snap.parts[idx++];
        const auto& p_keys = snap.parts[idx++];
        const auto& p_vals = snap.parts[idx++];
        const auto& p_pend = snap.parts[idx++];
        const auto& p_meta = snap.parts[idx++];
        if (p_meta.size() != 16) {
            err = "suzume: corrupt SDA metadata in snapshot";
            return false;
        }
        int64_t cnt = 0, wr = 0;
        std::memcpy(&cnt, p_meta.data(), 8);
        std::memcpy(&wr, p_meta.data() + 8, 8);
        const int64_t cap_used = std::min<int64_t>(wr, st.sda_cap);
        if (cnt < 0 || cnt >= st.sda_block || wr < 0 ||
            p_fast.size() != static_cast<size_t>(st.sda_k * st.sda_v) * sizeof(float) ||
            p_keys.size() != static_cast<size_t>(cap_used * st.sda_k) * sizeof(float) ||
            p_vals.size() != static_cast<size_t>(cap_used * st.sda_v) * sizeof(float) ||
            p_pend.size() != static_cast<size_t>(st.D) * sizeof(float)) {
            err = "suzume: SDA snapshot payload size mismatch";
            return false;
        }
        if (!strata::gpu::copy(st.sda_fast, p_fast.data(), p_fast.size()) ||
            (!p_keys.empty() && !strata::gpu::copy(st.sda_keys, p_keys.data(), p_keys.size())) ||
            (!p_vals.empty() && !strata::gpu::copy(st.sda_values, p_vals.data(), p_vals.size())) ||
            !strata::gpu::copy(st.sda_pending, p_pend.data(), p_pend.size())) {
            err = std::string("suzume: SDA restore H2D failed: ") + strata::gpu::last_error();
            return false;
        }
        st.sda_count = cnt;
        st.sda_written = wr;
    }
    if (st.has_binding) {
        const auto& blob = snap.parts[idx++];
        size_t consumed = 0;
        if (!st.binding.deserialize(blob.data(), blob.size(), consumed, err)) return false;
    }
    st.nonfinite = false;
    return true;
}

size_t PlainModel::suzume_state_bytes(int64_t tokens) const {
    (void) tokens;
    const auto& st = *suzume_;
    size_t n = static_cast<size_t>(st.n_attn) * 2u * static_cast<size_t>(st.ring_pages) *
               static_cast<size_t>(st.n_kv) * static_cast<size_t>(kPageSize) * static_cast<size_t>(st.hd) *
               sizeof(uint16_t);
    n += static_cast<size_t>(st.n_res) * 2u * static_cast<size_t>(st.R) * sizeof(float);
    if (st.has_sda) {
        n += (static_cast<size_t>(st.sda_k * st.sda_v) + static_cast<size_t>(st.sda_cap * (st.sda_k + st.sda_v)) +
              static_cast<size_t>(st.D)) *
                 sizeof(float) +
             16u;
    }
    if (st.has_binding) n += 16384u;
    return n;
}

bool PlainModel::suzume_embed_token(int32_t tok, float* dst) const {
    const auto& st = *suzume_;
    if (tok < 0 || static_cast<int64_t>(tok) >= st.V || !dst) return false;
    try {
        const auto ev = st.st_dir->view("embedding.weight", "BF16", {st.V, st.D});
        const auto* row = reinterpret_cast<const uint16_t*>(ev.data) + static_cast<size_t>(tok) * static_cast<size_t>(st.D);
        for (int64_t d = 0; d < st.D; ++d) dst[d] = bf16_bits_to_f32(row[d]);
        return true;
    } catch (...) {
        return false;
    }
}

void PlainModel::suzume_set_sampler(const strata::kernels::SamplerParams& sp) { suzume_->sampler = sp; }

bool PlainModel::suzume_set_logit_bias(const std::vector<float>& bias, std::string& err) {
    auto& st = *suzume_;
    st.bias_on = !bias.empty();
    if (!st.bias_on) return true;
    if (bias.size() != static_cast<size_t>(st.V)) {
        err = "suzume: logit bias vocabulary mismatch";
        return false;
    }
    if (!constraint_upload(st.bias_dev, bias.data(), bias.size() * sizeof(float), bias.size() * sizeof(float))) {
        st.bias_on = false;
        err = std::string("suzume: logit bias upload failed: ") + strata::gpu::last_error();
        return false;
    }
    if (st.bias_dev && std::find(st.allocs.begin(), st.allocs.end(), static_cast<void*>(st.bias_dev)) == st.allocs.end())
        st.allocs.push_back(st.bias_dev);
    return true;
}

bool PlainModel::suzume_set_logit_bias_alt(const std::vector<float>& bias, std::string& err) {
    auto& st = *suzume_;
    st.bias_alt_on = !bias.empty();
    if (!st.bias_alt_on) {
        st.bias_alt_mask = 0;
        return true;
    }
    if (bias.size() != static_cast<size_t>(st.V)) {
        err = "suzume: alternate logit bias vocabulary mismatch";
        return false;
    }
    if (!constraint_upload(st.bias_alt_dev, bias.data(), bias.size() * sizeof(float), bias.size() * sizeof(float))) {
        st.bias_alt_on = false;
        st.bias_alt_mask = 0;
        err = std::string("suzume: alternate logit bias upload failed: ") + strata::gpu::last_error();
        return false;
    }
    if (st.bias_alt_dev &&
        std::find(st.allocs.begin(), st.allocs.end(), static_cast<void*>(st.bias_alt_dev)) == st.allocs.end())
        st.allocs.push_back(st.bias_alt_dev);
    return true;
}

void PlainModel::suzume_set_logit_bias_alt_mask(uint64_t mask) {
    suzume_->bias_alt_mask = mask;
}

bool PlainModel::suzume_set_allowed_rows(const uint32_t* rows, int T, std::string& err) {
    auto& st = *suzume_;
    st.allowed_on = (rows != nullptr && T > 0);
    if (!st.allowed_on) return true;
    if (T > st.max_t) {
        st.allowed_on = false;
        err = "suzume: allowed mask rows out of range";
        return false;
    }
    const size_t words = static_cast<size_t>(st.V + 31) / 32u;
    std::vector<uint32_t> padded(words * static_cast<size_t>(st.max_t), ~0u);
    for (int r = 0; r < T; ++r)
        std::memcpy(padded.data() + static_cast<size_t>(r) * words, rows + static_cast<size_t>(r) * words,
                    words * sizeof(uint32_t));
    if (T == 1) {
        for (int r = 1; r < st.max_t; ++r)
            std::memcpy(padded.data() + static_cast<size_t>(r) * words, rows, words * sizeof(uint32_t));
    }
    const bool ok = constraint_upload(st.allowed_dev, padded.data(), padded.size() * sizeof(uint32_t),
                                      padded.size() * sizeof(uint32_t));
    if (st.allowed_dev &&
        std::find(st.allocs.begin(), st.allocs.end(), static_cast<void*>(st.allowed_dev)) == st.allocs.end())
        st.allocs.push_back(st.allowed_dev);
    if (!ok) {
        st.allowed_on = false;
        err = std::string("suzume: allowed mask upload failed: ") + strata::gpu::last_error();
        return false;
    }
    return true;
}

bool PlainModel::suzume_set_history(const int32_t* tokens, int n, std::string& err) {
    auto& st = *suzume_;
    st.hist_len = std::max(0, n);
    if (st.hist_len == 0) return true;
    const size_t T = static_cast<size_t>(st.max_t);
    if (static_cast<size_t>(st.hist_len) > st.hist_cap) {
        int32_t* d = nullptr;
        const size_t cap = std::max(static_cast<size_t>(st.hist_len), st.hist_cap * 2u);
        if (!strata::gpu::alloc_device(&d, cap * T * sizeof(int32_t))) {
            st.hist_len = 0;
            err = std::string("suzume: history alloc failed: ") + strata::gpu::last_error();
            return false;
        }
        st.allocs.push_back(d);
        st.hist_dev = d;
        st.hist_cap = cap;
    }
    std::vector<int32_t> hbuf(T * static_cast<size_t>(st.hist_len));
    for (size_t r = 0; r < T; ++r)
        std::memcpy(hbuf.data() + r * static_cast<size_t>(st.hist_len), tokens,
                    static_cast<size_t>(st.hist_len) * sizeof(int32_t));
    if (!strata::gpu::copy(st.hist_dev, hbuf.data(), hbuf.size() * sizeof(int32_t))) {
        st.hist_len = 0;
        err = std::string("suzume: history copy failed: ") + strata::gpu::last_error();
        return false;
    }
    return true;
}

bool PlainModel::suzume_nonfinite() const noexcept { return suzume_ && suzume_->nonfinite; }

std::vector<int32_t> PlainModel::suzume_eos_tokens() const { return {spec_.suzume_eos_token_id}; }

}  // namespace strata::core
