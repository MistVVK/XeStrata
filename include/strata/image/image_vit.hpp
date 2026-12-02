// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/image/image_vit.hpp - shared GPU Vision Transformer (ViT) block runner for image encoders and
// decoders: HunyuanImage 3.0's SigLIP2 vision encoder, P-H3-Image's 36-layer ViT VAE decoder, and
// Nemotron-Labs-Image's 24-layer L24SQ ViT decoder.
//
// Each model keeps only its own input/output adapters (patch embedding / codebook lookup / spatial tiling / aligner /
// pixel unpack) and runs its transformer stack through ImageVitRunner, which dispatches to the shared GEMM
// (FP16 or W8A8 int8_convrot), QK-norm + RoPE (none / NeoX / interleaved / 2D split NeoX), and attention
// (`qi_sdpa_ex` for head_dim 64/128, `qi_attention_cross` with head padding otherwise).
#pragma once

#include "strata/prefill/gemm.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace strata::image {

enum class VitNormKind : uint8_t { layer_norm, rms_norm };
enum class VitMlpKind : uint8_t { gelu_tanh, gelu_exact, quick_gelu, swiglu };
enum class VitRopeKind : uint8_t { none, neox, interleaved, split_2d_neox };

/// Shape and arithmetic configuration for a ViT stack (purely capability/shape-driven).
struct ImageVitConfig {
    int64_t hidden = 0;                ///< residual stream width C
    int64_t heads = 0;                 ///< attention head count H
    int64_t head_dim = 0;              ///< head width D (0: inferred as hidden / heads)
    int64_t inter = 0;                 ///< MLP intermediate width F
    float eps = 1e-6f;                 ///< pre-norm epsilon
    VitNormKind norm = VitNormKind::layer_norm;
    VitMlpKind mlp = VitMlpKind::gelu_tanh;
    VitRopeKind rope = VitRopeKind::none;
    int64_t rope_dim = 0;              ///< rotated channels per head (0: head_dim)
    bool has_qk_norm = false;          ///< RMSNorm on Q and K heads before RoPE
    float qk_norm_eps = 1e-5f;         ///< QK-norm epsilon
    bool qkv_fused = false;            ///< true: single qkv [3*H*D, C]; false: separate q, k, v [H*D, C]
    bool mlp_gate_up_fused = false;    ///< SwiGLU only: true: single fc1 [2*F, C] ([gate | up]); false: fc1 + up
    bool w8_regular = false;           ///< true: regular Hadamard (convrot) for W8A8 int8 linear weights
};

/// One linear projection on the device: either FP16 (`w16`) or W8A8 int8 (`w8` + per-row `sw`), with optional FP32
/// `bias`.
struct ImageVitLinear {
    const uint16_t* w16 = nullptr;     ///< [out][in] FP16
    const int8_t* w8 = nullptr;        ///< [out][in] INT8 (optional W8A8)
    const float* sw = nullptr;         ///< [out] FP32 per-row weight scale (required when w8 != nullptr)
    const float* bias = nullptr;       ///< [out] FP32 bias (optional)
    int64_t in = 0, out = 0;

    bool is_w8() const { return w8 != nullptr && sw != nullptr; }
};

/// Pre-norm / post-norm parameters on the device.
struct ImageVitNorm {
    const float* w = nullptr;          ///< [C] FP32 weight (may be null for weightless RMSNorm)
    const float* b = nullptr;          ///< [C] FP32 bias (LayerNorm)
};

/// Device weight pointers for one ViT block (weights remain owned by the caller or LayerStream).
struct ImageVitBlock {
    ImageVitNorm norm1, norm2;
    ImageVitLinear qkv;                ///< used when config.qkv_fused == true ([3*H*D, C])
    ImageVitLinear q, k, v;            ///< used when config.qkv_fused == false ([H*D, C] each)
    ImageVitLinear o;                  ///< [C, H*D]
    const float* q_norm = nullptr;     ///< [head_dim] FP32 (null with has_qk_norm -> unit weights 1.0)
    const float* k_norm = nullptr;     ///< [head_dim] FP32 (null with has_qk_norm -> unit weights 1.0)
    const float* ls1 = nullptr;        ///< [C] FP32 LayerScale on attention residual (optional)
    const float* ls2 = nullptr;        ///< [C] FP32 LayerScale on MLP residual (optional)
    ImageVitLinear fc1;                ///< GeluTanh: [F, C]; SwiGLU fused: [2*F, C]; SwiGLU separate: gate [F, C]
    ImageVitLinear up;                 ///< SwiGLU separate only: up [F, C]
    ImageVitLinear fc2;                ///< [C, F]
};

/// Precomputed cos/sin tables on the device for RoPE-equipped ViTs (`[T][stride]`, `stride >= rope_dim / 2`).
struct ImageVitRopeTables {
    const float* cos = nullptr;
    const float* sin = nullptr;
    int64_t stride = 0;                ///< 0: defaults to head_dim / 2
};

/// Reusable GPU ViT block executor managing per-sequence scratch buffers.
class ImageVitRunner {
public:
    ImageVitRunner() = default;
    ~ImageVitRunner();
    ImageVitRunner(const ImageVitRunner&) = delete;
    ImageVitRunner& operator=(const ImageVitRunner&) = delete;

    /// Validate `cfg` and bind `gemm` and `stream`.  When `dry` is true, no device allocations are performed.
    bool init(const ImageVitConfig& cfg, prefill::Gemm* gemm, void* stream, std::string& err, bool dry = false);

    /// Scratch bytes required on the device for a sequence of `T` tokens.
    uint64_t scratch_bytes(int64_t T) const;

    /// Ensure internal scratch buffers hold at least `T` tokens.
    void ensure_scratch(int64_t T);

    /// Release all internal scratch buffers (weights belong to the caller).
    void drop_scratch();

    uint64_t held_bytes() const { return held_bytes_; }
    const ImageVitConfig& config() const { return cfg_; }

    /// Apply the configured pre/post norm (`LayerNorm` or `RMSNorm`) to FP32 `x32 [T][C]` -> FP16 `out16 [T][C]`.
    void apply_norm16(const float* x32, const ImageVitNorm& n, int64_t T, uint16_t* out16) const;

    /// Execute one ViT block in place on FP32 `x32 [T][C]`.  `valid_keys` (`<= T`, or `<= 0` for `T`) restricts keys
    /// attended to (e.g. NaFlex padding mask).  `rope` is required when `cfg.rope != VitRopeKind::none`.
    void run_block(const ImageVitBlock& blk, float* x32, int64_t T, int64_t valid_keys = 0,
                   const ImageVitRopeTables* rope = nullptr);

    /// Execute a sequence of ViT blocks in place on FP32 `x32 [T][C]`.
    void forward(const std::vector<ImageVitBlock>& blocks, float* x32, int64_t T, int64_t valid_keys = 0,
                 const ImageVitRopeTables* rope = nullptr);

private:
    void run_linear(const ImageVitLinear& l, const uint16_t* x16, float* y32, int64_t T, int64_t ldy = 0,
                    bool add_bias = true, bool reuse_x8 = false);
    void run_attention(const ImageVitBlock& blk, float* x32, int64_t T, int64_t n_keys,
                       const ImageVitRopeTables* rope);
    void run_mlp(const ImageVitBlock& blk, float* x32, int64_t T);

    ImageVitConfig cfg_;
    prefill::Gemm* gemm_ = nullptr;
    void* s_ = nullptr;
    bool dry_ = false;
    bool use_sdpa_ex_ = false;
    int64_t head_dim_ = 0;
    int64_t head_pad_ = 0;
    int64_t attn_dim_ = 0;
    int64_t cap_T_ = 0;
    uint64_t held_bytes_ = 0;

    std::vector<void*> scratch_;
    float* ones_hd_ = nullptr;         ///< device buffer of `head_dim_` ones for weightless QK RMSNorm
    uint16_t *a16_ = nullptr, *q16_ = nullptr, *k16_ = nullptr, *v16_ = nullptr, *out16_ = nullptr,
             *attn_proj16_ = nullptr, *mlp16_ = nullptr;
    float *qkv32_ = nullptr, *tmp32_ = nullptr, *mlp32_ = nullptr;
    int8_t* x8_ = nullptr;             ///< W8A8 quantized activation scratch (allocated when w8_regular is set)
    float* sx_ = nullptr;              ///< W8A8 per-row activation scales
};

}  // namespace strata::image
