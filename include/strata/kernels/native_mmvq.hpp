// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-FileCopyrightText: 2026 ruc1j
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels {

// The decode's quantized matrix-vector products (MMVQ): native_mmvq is the one entry for every GGUF type below, each
// type with one body.  Q2_0, Q4_0, Q5_0, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL and IQ4_XS: this file's kernels,
// from llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d's sm_120 generic MMVQ (Q4_0 and Q5_0 take their offset
// from the activations' int8 codes, not from the q8_1 block's float sum).  Q4_1, Q5_1 and the i-quants (IQ1_S, IQ1_M,
// IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S): iq_kernels.cpp's dot products (src/kernels/xe/iq_gemv.hpp).
// All pointers are device pointers, at least 4-byte aligned, with no overlap.
// All calls enqueue on the explicit non-null stream; no allocation or wait.
//
// Shapes use GGUF order: n_in is the contiguous reduction dimension, n_out is
// the weight row count, and ncols is the activation column/token count, 1 or more
// (16 at a time past 16). Columns are contiguous: activation column j is x + j * n_in
// (its Q8_1 blocks at j * n_in / 32) and output column j is y + j * n_out. See
// native_mmvq_set_multi_exact for how ncols > 1 relates to ncols == 1.
// n_in must be a positive multiple of 32 for quantization/Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/IQ4_NL,
// 64 for Q2_0, 128 for PQ2_0, or 256 for the other formats. n_out must be positive. Weights remain
// unmodified row-major GGUF blocks: Q3_K=110, Q4_K=144, Q5_K=176, Q6_K=210 and
// IQ4_XS=136 bytes per 256 elements; Q2_0 is 18 bytes per 64 elements; PQ2_0 is 34 bytes per 128 elements.
// Q4_0/IQ4_NL=18, Q4_1=20, Q5_0=22, Q5_1=24, Q8_0=34 bytes per 32 elements.
// Q8_1 scratch has 36 bytes per 32 elements, with no extra row padding here.
// Input floats must be finite, and their block scales/sums representable in FP16.
std::size_t native_q8_1_bytes(int n_in, int ncols = 1);

// Layout for ncols > 1. false: llama.cpp's generic multi-column table (upstream), equal to ncols == 1 to
// float rounding, speed not yet measured. true (default): the ncols == 1 layout, every column bitwise equal to a
// single-column call. Set before
// graph capture; captured graphs keep the kernels they captured.
void native_mmvq_set_multi_exact(bool exact);
bool native_mmvq_multi_exact();

// One quantization may serve multiple weight matrices sharing the same input.
// Q8_1 stores FP16 scale and FP16 warp sum of the ORIGINAL float inputs; it does
// not reconstruct that sum from the quantized integers.
/// native_q8_1_bytes's layout for any number of rows (one a token per head, the MLA's per-head products): the bytes of
/// `rows` rows (0 and more: the offset of row `rows`).  The products then read up to 16 of them at a time.
std::size_t native_q8_1_rows_bytes(int n_in, int64_t rows);
/// The q8_1 rounding rules (q8_act.hpp), a contract with what reads the blocks.  Decode: q8act::Ggml, a scale for
/// each 32 (the decode's products, from llama.cpp's quantize_q8_1).  Canon: canon_math.hpp's scale and value, one
/// scale for each 256 where n_in is a multiple of 256 (stored in each of its eight blocks: an i-quant's calls of a
/// block share it, the CPU's canon_expert.cpp rows quantize alike), else one for each 32 (the experts' activations).
enum class Q81Rule { Decode, Canon };
/// `rows` (0 or more) rows of n_in floats (a multiple of 32) to q8_1 blocks by `rule`.
void quantize_q8_1(const float* x, void* x_q8_1, int64_t n_in, int64_t rows, Q81Rule rule, void* stream);
/// quantize_q8_1 (Q81Rule::Decode) of gate / (1 + exp(-gate)) * up (the shared expert's SwiGLU) in one launch, the
/// same bytes as the SwiGLU's stored result quantized (upstream be7889ed).
void native_swiglu_q8_1(const float* gate, const float* up, void* x_q8_1, int n_in, int ncols, void* stream);
/// out = gate / (1 + exp(-gate)) * up in FP32, native_swiglu_q8_1's expression unquantized (a BF16 down projection
/// reads floats); `out` may be `gate`.
void native_swiglu_f32(const float* gate, const float* up, float* out, int n_in, int ncols, void* stream);

// Storage/dispatch helpers take stable GGML type IDs, avoiding a ggml runtime
// dependency in the engine: Q4_0=2, Q4_1=3, Q5_0=6, Q5_1=7, Q8_0=8, Q2_K=10, Q3_K=11, Q4_K=12, Q5_K=13,
// Q6_K=14, IQ2_XXS=16, IQ2_XS=17, IQ3_XXS=18, IQ1_S=19, IQ4_NL=20, IQ3_S=21, IQ2_S=22, IQ4_XS=23,
// IQ1_M=29, Q2_0=42, PQ2_0=142, and the engine's kNativeQ6KRows / kNativeQ8Rows (below). Unsupported IDs throw
// in the byte-count and launch helpers; only the capability query returns false.
bool native_mmvq_supported(int ggml_type) noexcept;
std::size_t native_mmvq_weight_bytes(int ggml_type, int n_in, int n_out);
void native_mmvq(int ggml_type, const void* weights, const void* x_q8_1, float* y,
                 int n_in, int n_out, int ncols, void* stream);
/// native_mmvq of two matrices of one type and input width over the same activations in one launch (upstream b08cf3e1's
/// pair), every output the two calls' bits.  `n_out2 == 0` reuses `n_out`.  Returns false, launching nothing, where
/// that layout does not apply.
bool native_mmvq_pair(int ggml_type, const void* w1, const void* w2, const void* x_q8_1, float* y1, float* y2,
                      int n_in, int n_out, int ncols, void* stream, int n_out2 = 0);
/// native_mmvq of two matrices that may carry different quantization types over the same activations in one launch
/// (each sub-group runs one matrix's exact row dot, so every output is bit-identical to two separate calls).
/// Delegates to `native_mmvq_pair` when `type1 == type2`; returns false without launching if the pair is unsupported.
bool native_mmvq_pair2(int type1, const void* w1, int type2, const void* w2, const void* x_q8_1, float* y1, float* y2,
                       int n_in, int n_out1, int ncols, void* stream, int n_out2 = 0);
/// Times the two layouts of native_mmvq's rows (a sub-group a row, a work-group a row) for this matrix on the stream's
/// GPU and keeps the faster for every product of its format and shape there (native_mmvq_pair's too).  A shape not
/// tuned is timed on its first product outside a graph's capture, or, first met in a capture, takes the fixed rule;
/// a shape keeps its layout for the process.  Call it after the weights are on the GPU and before any capture that
/// uses them.  It synchronizes.  Nothing for the formats with one layout; STRATA_MMVQ_TUNE=0: never.  `regions`
/// (count of them, pointers and bytes): VRAM it may read the launches' weights from (the model's weights, on the
/// device already), as the decode reads a matrix after the others; where they are too few, or none are given, it
/// allocates a span for them and frees it (a GPU's driver may keep what is freed, which its free memory then misses).
void native_mmvq_tune(int ggml_type, const void* weights, int n_in, int n_out, void* stream, int regions = 0,
                      const void* const* region_ptrs = nullptr, const uint64_t* region_bytes = nullptr);

/// True when `native_mmvq_indexed` can compute single-column dot products directly on gathered candidate rows of
/// `ggml_type` without materializing a contiguous `gather_rows` copy in VRAM.
bool native_mmvq_indexed_supported(int ggml_type) noexcept;

/// Indexed MMVQ (1..8 columns): computes `y[c * n_cand + r] = dot(W[src_row], x_q8_1[c])` for `r in [0, n_cand)`,
/// where `src_row = vocab_map ? vocab_map[cand[r]] : cand[r]` (negative `cand[r]` writes 0). Returns false if
/// `ggml_type` is not supported by the direct indexed path (caller falls back to `gather_rows` + `native_mmvq`).
bool native_mmvq_indexed(int ggml_type, const void* weights, const void* x_q8_1, float* y,
                         int n_in, int n_cand, const int32_t* cand, const int32_t* vocab_map, void* stream,
                         int ncols = 1);

// Q6_K with each row's blocks split into four arrays: the row's ql (128 bytes a block), then its qh (64), its
// scales (16) and its d (2), each in block order.  A Q6_K block is 210 bytes, so in GGUF order every other block
// starts on a two-byte boundary and each 32-bit weight load becomes two 16-bit ones; split, every load is aligned
// and the kernel reads the row at about twice the speed.  The same lanes do the same arithmetic in the same order,
// so the results are bitwise those of GGUF-order Q6_K.  Not a GGML type: the engine's own ID, which every
// consumer (native_mmvq, dequant_f16/bf16/f32) must handle by name.  Never written to a file.
// XeStrata's own type IDs live from kXeTypeBase ("XS" << 16) on, apart from ggml's and upstream Strata's (below 100).
constexpr int kXeTypeBase = 0x58530000;
constexpr int kNativeQ6KRows = kXeTypeBase + 1;
// Rewrites Q6_K rows (n_in / 256 blocks each, an even count so every row starts 4-byte aligned) in place into the
// kNativeQ6KRows layout.  Throws on an odd block count; the caller then keeps GGUF order.
bool native_q6_k_rows_ok(int n_in) noexcept;
void native_q6_k_to_rows(void* weights, int n_in, int n_out, void* stream);
// Q8_0 with each row's blocks split into two arrays: the row's qs (32 bytes a block), then its d (2).  A Q8_0 block is
// 34 bytes, so in GGUF order its qs sit on two-byte boundaries and the kernel loads them 16 bits at a time; split,
// every load is aligned (the B70 read the 2560 x 248320 output head at 150 GB/s in GGUF order).  The same lanes do
// the same arithmetic in the same order, so the results are bitwise those of GGUF-order Q8_0.  The engine's own ID,
// as kNativeQ6KRows; never written to a file.
constexpr int kNativeQ8Rows = kXeTypeBase + 2;
// Rewrites Q8_0 rows (n_in / 32 blocks each, an even count so every row starts 4-byte aligned) in place into the
// kNativeQ8Rows layout.  Throws on an odd block count; the caller then keeps GGUF order.
bool native_q8_0_rows_ok(int n_in) noexcept;
void native_q8_0_to_rows(void* weights, int n_in, int n_out, void* stream);
/// Quantizes `n_blocks` GGUF Q8_0 blocks (34 B each) into GGUF Q4_1 blocks (20 B each, 4-byte aligned).
void native_q8_0_to_q4_1(const void* src_q8_0, void* dst_q4_1, int64_t n_blocks, void* stream);

} // namespace strata::kernels
