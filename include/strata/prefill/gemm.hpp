// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// include/strata/prefill/gemm.hpp - plan v0.3 P5: the batched projections of prompt processing.
//
// Every projection of a chunk of T tokens is Y[T, N] = X[T, K] . W[N, K]^T with W row-major (the GGUF / pack layout)
// and FP32 outputs.  Weights are either BF16 on the device already (the pack's BF16 tensors) or dequantized from their
// native GGUF blocks to FP16 into a reusable scratch right before the product; the activations are in the same type.
// The products run through oneMath in the contrib modes, otherwise on XeStrata's own kernels
// (strata/kernels/xmx_gemm.hpp).
#pragma once

#include "strata/prefill/act_contract.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::gpu { struct Event; }
namespace strata::kernels::iqr { struct WeightDev; }

namespace strata::prefill {

class Gemm {
public:
    Gemm() = default;
    ~Gemm();
    Gemm(const Gemm&) = delete;
    Gemm& operator=(const Gemm&) = delete;

    /// `scratch_elems`: 16-bit elements of the dequantization scratch (the largest weight dequantized at once).
    bool init(void* stream, int64_t scratch_elems, std::string& err);
    /// The same with a caller-owned device buffer (the prompt path borrowing expert-cache slots).
    void init_external(void* stream, uint16_t* scratch, int64_t scratch_elems);

    /// Y[T, N] (fp32, row stride ldy) = X[T, K] (bf16, row-major) . W[N, K]^T (bf16, row-major); `accumulate`: Y +=.
    void bf16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy = 0,
              bool accumulate = false);

    /// Y = X . W^T with both in FP16 (bits).  `half_sums`: the sums in FP16 where oneMath takes the product (its
    /// half GEMM, then widened into Y), for products whose sums stay in FP16's range (inputs after a norm); else, and
    /// in XeStrata's own kernels, in FP32.  `accumulate`: Y += (read before the product, in FP32; with `half_sums`
    /// the sums stay FP32, the half GEMM taking no beta).
    void f16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy = 0,
             bool half_sums = false, bool accumulate = false);

    /// `batch` products of the same shape at strides (elements): Y + b sy (row stride ldy, 0: N) = (X + b sx) [T][K] .
    /// (W + b sw)^T [N][K], FP16 in, FP32 out; one call of oneMath's strided batch where it has one for the GPU, else
    /// one product each.
    void f16_batch(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t batch,
                   int64_t sx, int64_t sw, int64_t sy, int64_t ldy = 0);
    /// A strided batch of FP16 products with either operand transposed, through oneMath only (false, nothing done,
    /// where its backend does not take the GPU's FP16 products: the caller transposes and takes f16_batch).
    /// Y + b sy [T][N] (row stride ldy) = op(X) . op(W) (+ beta Y), op(X) [T][K]: X [T][K] (row stride ldx), or with
    /// x_t X [K][T] (row stride ldx) read transposed; op(W) [K][N]: W [N][K] read transposed as f16 reads it
    /// (w_nk), or W [K][N] as it is (row stride ldw).  A training step's attention reads P^T dO, dS^T Q and dS K so,
    /// without writing the transposed maps.
    bool f16_batch_ex(bool x_t, bool w_nk, const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N,
                      int64_t K, int64_t batch, int64_t sx, int64_t sw, int64_t sy, int64_t ldx, int64_t ldw,
                      int64_t ldy, float beta);
    /// Whether f16_batch_ex takes this stream's GPU (oneMath's backend for it has FP16 products), so a caller can
    /// leave the transposed operands unmade.
    bool f16_batch_ex_ok() const;
    /// The experts' groups (FP16), one product each through oneMath: rows bounds[e] .. bounds[e + 1] (host values) of
    /// X and Y (row stride N) by W + e * w_stride, e < G.  False when oneMath does not take FP16 products on `stream`'s
    /// GPU: the caller runs kernels::xmx_gemm_grouped then.
    static bool f16_groups(const uint16_t* X, const uint16_t* W, int64_t w_stride, float* Y, const int32_t* bounds,
                           int G, int64_t N, int64_t K, void* stream);

    /// Whether `stream`'s GPU takes i8: oneMath's backend for it has int8 products (asked of it once, by a trial), or
    /// oneDNN takes the GPU (kernels::i8_gemm_s32: Intel's GPUs, the free mode's int8 products).
    static bool i8_usable(void* stream);
    /// Y[T, N] (int32, row stride ldy) = X[T, K] . W[N, K]^T, both int8 row-major, int32 sums, through oneMath, else
    /// oneDNN; only where i8_usable says yes.
    static void i8(const int8_t* X, const int8_t* W, int32_t* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                   void* stream);
    /// The int8 products' one entry (W8A8: X [T, K] and W [N, K] int8 row-major, sx[t] and sw[n] their row scales):
    /// with `bf16_out`, Y [T, N] (BF16, row stride ldy, 0: N) = (X . W^T) sx[t] sw[n] + bias[n] (null: none) through the GPU
    /// maker's fused kernel (kernels::i8_gemm_bf16), where it takes the shape and is the faster on the GPU (timed once
    /// a GPU against the library's sums; XESTRATA_W8_FUSED=0 or 1 fixes it): true.  Otherwise the int32
    /// sums X . W^T into Y (row stride ldy) through i8, for the reader to scale (sx, sw and bias unread): false.  Only
    /// where i8_usable or kernels::i8_gemm_ok says yes.
    static bool w8a8(const int8_t* X, const float* sx, const int8_t* W, const float* sw, const float* bias, void* Y,
                     int64_t T, int64_t N, int64_t K, int64_t ldy, bool bf16_out, void* stream);
    /// Extended `w8a8` accepting an optional pre-prepared `X` (`x_prepared`, from `kernels::i8_gemm_prepare_x*`) and/or
    /// pre-packed `W` (`w_prepared`, from `kernels::i8_gemm_pack_w`).  Falls back to row-major `i8` using `X_row` /
    /// `W_row` (defaults to `X` / `W` when null) if the fused kernel does not take the product.
    static bool w8a8_ex(const int8_t* X, const float* sx, const int8_t* W, const float* sw, const float* bias, void* Y,
                        int64_t T, int64_t N, int64_t K, int64_t ldy, bool bf16_out, bool x_prepared, bool w_prepared,
                        const int8_t* X_row, const int8_t* W_row, void* stream);
    /// Whether `stream`'s GPU has a hardware-accelerated FP8 E4M3 GEMM path (C4: cuBLASLt sm_89+, oneDNN, or GFX12 WMMA).
    static bool fp8_usable(void* stream);
    /// Scaled OCP FP8 E4M3 GEMM (C4): Y[T, N] (BF16 if `bf16_out`, else FP32) = (X . W^T) * sx[t] * sw[n] + bias[n].
    static bool fp8(const uint8_t* X, const float* sx, const uint8_t* W, const float* sw, const float* bias, void* Y,
                    int64_t T, int64_t N, int64_t K, int64_t ldy, bool bf16_out, void* stream);
    /// Grouped MoE FP8 E4M3 GEMM (C4): shared across MoE models where fp8_usable() is true.
    static bool fp8_groups(const uint8_t* X, const float* sx, const uint8_t* W, const float* sw, int64_t w_stride,
                           int64_t sw_stride, float* Y, const int32_t* bounds, int G, int64_t N, int64_t K,
                           void* stream);
    /// W given as native GGUF blocks of `ggml_type`, dequantized to FP16 in the scratch, X in FP16; `half_sums` as
    /// f16's.
    void native(const uint16_t* X, int ggml_type, const void* W_blocks, float* Y, int64_t T, int64_t N, int64_t K,
                int64_t ldy = 0, bool half_sums = false);
    /// The LLMs' dense prompt products (Qwen3.8-Flash-Next's native_proj, the plain engine's proj): native, or the
    /// W8A8 form (native_w8a8) where the model is dense and the GPU took it in a timing of three representative
    /// shapes once (llm_w8a8 in gemm.cpp; XESTRATA_LLM_W8A8=0 or 1 fixes it, =1 a MoE model too) and the shape is a
    /// wide product of many rows (T >= 1024, N >= 1024, K a multiple of kernels::kI8Rotate).  `dense`: the model
    /// has no experts (its structure, not its name).  An approximation: the answers change (checked by KL against
    /// the floor of the same binary's runs).  A DiT's products never come here: they take f16 / bf16 / w8a8 directly.
    void native_llm(const uint16_t* X, int ggml_type, const void* W_blocks, float* Y, int64_t T, int64_t N,
                    int64_t K, bool dense, int64_t ldy = 0, bool half_sums = false);
    /// Large, unrotated SignedI8 product using the existing FP16 weight strip and FP32 accumulation.
    /// Returns false without writing Y when the device, form or scratch cannot take it.
    bool iqr_signed_i8(const strata::kernels::iqr::WeightDev& w, ActView x, ActView y, ActView x16);

    /// IQR / MIX1 quantized dense projection from FP16 activations `X[T, K]` to FP32 `Y[T, N]` (row stride `ldy`).
    /// Applies fwht128 to `X` when `w.form.rotated` is true, dequantizes strips of `w` into `scratch_` and calls `f16`.
    void iqr(const uint16_t* X_f16, const strata::kernels::iqr::WeightDev& w, float* Y, int64_t T, int64_t ldy = 0);
    /// BF16-output fast path of `iqr()` on the 3-GPU INT8 matrix-engine path (`iqr::gemm_bf16`).
    /// Returns true if `Y_bf16` was written directly; returns false (without writing `Y_bf16`) when the caller must
    /// fall back to FP32 `iqr()`.
    bool iqr_bf16(const uint16_t* X_f16, const strata::kernels::iqr::WeightDev& w, uint16_t* Y_bf16, int64_t T,
                  int64_t ldy = 0);
    /// Paired IQR / MIX1 quantized dense projections sharing `X_f16[T, K]` (`out_kind`: 0=FP32, 1=BF16, 2=FP16).
    /// Quantizes `X_f16` once (or reuses `iqr_cache_`) and dispatches `iqr::gemm_pair_ex`. Returns false without
    /// writing outputs when the 3-GPU INT8 matrix-engine path is unavailable or shapes are incompatible.
    bool iqr_pair(const uint16_t* X_f16, const strata::kernels::iqr::WeightDev& w0,
                  const strata::kernels::iqr::WeightDev& w1, void* Y0, int64_t ldy0, int out_kind0, void* Y1,
                  int64_t ldy1, int out_kind1, int64_t T);
    /// Invalidate cached quantized INT8 activations stored in `scratch_` (call whenever the activation buffer is
    /// overwritten in place before the next `iqr()` call).
    void invalidate_iqr_cache() noexcept { iqr_cache_.valid = false; }
    /// True when `scratch_` is large enough to hold all `T` rows of quantized `(xq, xs)` in one pass for `iqr()`.
    bool can_cache_iqr(int64_t T, int64_t K, bool g256) const noexcept {
        if (!scratch_ || T <= 0 || K <= 0) return false;
        const size_t scr_bytes = static_cast<size_t>(scratch_elems_) * sizeof(uint16_t);
        const size_t ngrp = static_cast<size_t>(K / (g256 ? 256 : 128));
        const size_t per_row = static_cast<size_t>(K) + ngrp * sizeof(float);
        return scr_bytes >= 512u + per_row && static_cast<size_t>(T) <= (scr_bytes - 512u) / per_row;
    }
    /// Retrieve the most recently quantized `(xq, xs)` still live in `scratch_` if it matches the caller's activation
    /// contract (including MIX2 v2 `is_v2`, `fwht_block`, `xform_id`, and `stream_`).
    bool iqr_cached_i8(const uint16_t* X_f16, int64_t T, int64_t K, bool rotated, bool g256, const int8_t*& xq,
                       const float*& xs, bool is_v2 = false, int fwht_block = 0,
                       uint64_t xform_id = 0) const noexcept {
        if (!iqr_cache_.valid || iqr_cache_.x != X_f16 || iqr_cache_.T != T || iqr_cache_.K != K ||
            iqr_cache_.stream != stream_ || iqr_cache_.is_v2 != is_v2 || !iqr_cache_.xq || !iqr_cache_.xs) {
            return false;
        }
        if (is_v2) {
            if (iqr_cache_.fwht_block != fwht_block || iqr_cache_.xform_id != xform_id) return false;
        } else {
            if (iqr_cache_.rotated != rotated || iqr_cache_.g256 != g256) return false;
        }
        xq = iqr_cache_.xq;
        xs = iqr_cache_.xs;
        return true;
    }

    /// W0-2 typed 16-bit dense prompt product (C2/C3/C4): tries W8A8 BF16 (`i8_gemm_bf16`), then FP8 BF16, then FP16
    /// (`native_half` when `allow_half`). Returns the actual written ActDtype (`BF16` or `FP16`), or `ActDtype::None`
    /// if nothing was written (caller runs FP32 `native_llm`). Always returns `ActDtype::None` under FP32_REF=1.
    ActDtype native_llm_16(const uint16_t* X, int ggml_type, const void* W_blocks, uint16_t* Y16, int64_t T, int64_t N,
                           int64_t K, bool dense, int64_t ldy = 0, bool allow_half = true);
    /// Same W0-2 typed 16-bit dispatch for already-dequantized FP16 weights (e.g. `.rad` `proj_iqr_f16` / `.yskn`).
    ActDtype f16_llm_16(const uint16_t* X, const uint16_t* W, uint16_t* Y16, int64_t T, int64_t N, int64_t K,
                        bool dense, int64_t ldy = 0, bool allow_half = true);
    /// Already-FP16 weight variant of `native_llm` writing FP32: tries FP8 E4M3 when `llm_fp8` selects it, else `f16`.
    void f16_llm(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, bool dense,
                 int64_t ldy = 0, bool half_sums = false, bool accumulate = false);
    /// native with FP16 sums into FP16 rows Y16 (row stride ldy), not widened into FP32: the reader takes them as they
    /// are (prefill::add_h, swiglu_pair_h), a pass over the sums fewer.  Where half_ok says no, the FP32 product
    /// narrowed into Y16 (the same rows, a pass more).
    void native_half(const uint16_t* X, int ggml_type, const void* W_blocks, uint16_t* Y16, int64_t T, int64_t N,
                     int64_t K, int64_t ldy = 0);
    /// Whether `stream`'s GPU takes native_half (oneMath's half GEMM or cuBLASLt).
    static bool half_ok(void* stream);
    /// The products' warm-up: native() once per shape, row band and scratch cap on a GPU in the process -
    /// a library's first product of a shape loads its kernels for it (rocBLAS on the RX 9060 XT: 0.5 s for the
    /// first product, 0.9 s more for the first of 32 rows) - on zeroed X scratch into a buffer the caller
    /// overwrites.  A shape already warm on this Gemm's GPU is skipped: native_warm says whether it ran, native_cold
    /// whether it would.
    bool native_cold(int ggml_type, int64_t N, int64_t K, int64_t ldy, int64_t T) const;
    bool native_warm(uint16_t* X, int ggml_type, const void* W_blocks, float* Y, int64_t T, int64_t N, int64_t K,
                     int64_t ldy = 0);

    /// Whether the LLMs' dense prompt products take the W8A8 form on this GPU: a dense model's choice timed once
    /// (the comment at llm_w8a8 in gemm.cpp), XESTRATA_LLM_W8A8=0 or 1 fixing it (=1 without the timing, a MoE
    /// model too).  `dense`: the model has no experts; a MoE model's default takes neither the timing nor the int8
    /// library's load.  Called at startup (after settle) so the timing's cost and the library it loads land before
    /// the first prompt, not in it; native_llm calls it too (a GPU the startup did not measure, a layer split's
    /// second one).
    static bool llm_w8a8(void* stream, bool dense);
    /// Whether 16-bit BF16 W8A8 (`i8_gemm_bf16`, C3) is faster than FP16/native on this GPU for dense prompt products.
    static bool llm_w8a8_bf16(void* stream, bool dense);
    /// Whether shared FP8 E4M3 GEMM (C4) is faster than native on this GPU (Dense & MoE; XESTRATA_LLM_FP8=0|1).
    static bool llm_fp8(void* stream, bool dense);
    /// The fewest rows native_llm takes the W8A8 form at (the comment there): a model whose prompt chunks are
    /// shorter never takes it.
    static constexpr int64_t kLlmW8a8Rows = 1024;
    /// The fewest rows for shared FP8 E4M3 GEMM (C4).
    static constexpr int64_t kLlmFp8Rows = 512;
    /// Loads the products' library ahead of the first prompt (oneMath's backend for the current GPU), on a thread of
    /// its own: call once for each GPU at startup.
    static void prepare();
    /// Waits for prepare's trial on the current GPU (the library and its first kernels loaded).
    static void settle();
    /// Waits for every GPU's trial still running: before the process ends, so no trial is still loading its library
    /// while the exit handlers take the GPU runtime down (main's guard; a run that ended in an error before its first
    /// prompt crashed or hung there on the RX 9060 XT, 2026-11-08).
    static void finish();
    /// The path the products take on the current GPU, for the startup report: "oneMath", or the own kernels'
    /// (kernels::gemm_path).
    static const char* path();
    /// Training logs each distinct product shape and the path it actually takes.
    static void trace_training();

    /// Caller-owned buffer only: the scratch moved (the prompt path laid its buffers out again).
    void rebind(uint16_t* scratch, int64_t scratch_elems);


    uint16_t* scratch() const { return scratch_; }
    int64_t scratch_elems() const { return scratch_elems_; }
    void* stream() const { return stream_; }

private:
    int64_t tune_scratch_mib() const { return (scratch_elems_ * 2 + (1 << 20) - 1) >> 20; }
    template<class F> void with_f16(int ggml_type, const void* W_blocks, int64_t N, int64_t K, F prod);
    /// native_llm's W8A8 form: the weight's GGUF blocks to int8 rows and a scale a row (kernels::rows_i8_blocks
    /// where it takes their type, else dequant_f16 into the scratch and kernels::rows_i8), X's rows likewise, the
    /// int32 product (w8a8, the reader takes FP32) and the scales back (kernels::i8_scale).  The int8 scratch is
    /// grown on demand (as bf16_through_f16's), beside the prompt region's budget.
    bool native_w8a8(const uint16_t* X, int ggml_type, const void* W_blocks, float* Y, int64_t T, int64_t N,
                     int64_t K, int64_t ldy);
    bool native_w8a8_bf16(const uint16_t* X, int ggml_type, const void* W_blocks, uint16_t* Y_bf16, int64_t T,
                          int64_t N, int64_t K, int64_t ldy);
    bool f16_w8a8_bf16(const uint16_t* X, const uint16_t* W, uint16_t* Y_bf16, int64_t T, int64_t N, int64_t K,
                       int64_t ldy);
    bool native_fp8(const uint16_t* X, int ggml_type, const void* W_blocks, void* Y, bool bf16_out, int64_t T,
                    int64_t N, int64_t K, int64_t ldy);
    bool f16_fp8(const uint16_t* X, const uint16_t* W, void* Y, bool bf16_out, int64_t T, int64_t N, int64_t K,
                 int64_t ldy);
    bool bf16_through_f16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy);

    void* stream_ = nullptr;
    uint16_t* scratch_ = nullptr;
    int64_t scratch_elems_ = 0;
    bool external_ = false;
    uint16_t* tc_w_ = nullptr;   // bf16_through_f16's FP16 images of W and of a slice of X, grown on demand
    uint16_t* tc_x_ = nullptr;
    int64_t tc_w_elems_ = 0, tc_x_elems_ = 0;
    struct IqrActCache {
        const uint16_t* x = nullptr;
        int64_t T = 0;
        int64_t K = 0;
        bool rotated = false;
        bool g256 = false;
        bool is_v2 = false;
        int fwht_block = 0;
        uint64_t xform_id = 0;
        void* stream = nullptr;
        const int8_t* xq = nullptr;
        const float* xs = nullptr;
        bool valid = false;
    } iqr_cache_;
};

}  // namespace strata::prefill
