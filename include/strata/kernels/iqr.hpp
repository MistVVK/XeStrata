// SPDX-FileCopyrightText: 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND Apache-2.0
// XeStrata adapted the IQR interfaces to share weight descriptors across CPU and GPU paths.
// include/strata/kernels/iqr.hpp - model-agnostic IQR-V4 computed trellis, rotated int8, vocabulary-weighted head
// (vhead), and fused fwht128 activation quantization interfaces (written after radiance's libr4d/r4d_iqr*.{h,cpp,hip},
// r4d_logits_vocab.hip, r4d_fwht.h and libref/ref_{quant,gemm}.cpp).
//
// Shared across all models (dense, MoE, hybrid GDN/attention, drafters) and all compute backends (Intel XMX, NVIDIA
// Tensor Cores, AMD RDNA3/4 WMMA, DP4a fallback, and CPU reference).
#pragma once

#include "strata/artifact/rad_reader.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/prefill/act_contract.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::kernels::iqr {

constexpr int kTileRows = 16;          ///< rows per weight unit tile
constexpr int kBlockK = 128;           ///< K columns per weight unit tile and fwht128 block
constexpr int kLanesPerUnit = 32;      ///< virtual 4-column lanes per 16 x 128 unit
constexpr int kMaxVheadClasses = 8;    ///< maximum width classes in one vhead launch
constexpr uint32_t kDefaultMadA = 0x00B5297Bu;
constexpr uint32_t kDefaultMadB = 0x2545F491u;
constexpr float kVocabQMax = 16256.0f;  ///< 127 * 128: exact split into int8 hi (128x) + int8 lo ([-64, 64])

enum class Kind : uint32_t {
    None = 0,         ///< uninitialized / non-IQR encoding
    TrellisMad = 1,   ///< computed bitshift trellis: val = bytesum(((st * A + B) & 0x3F3F3F3F)) - 126
    TrellisLut = 2,   ///< table-backed bitshift trellis (e.g. L=12 embedding / IQR-V2)
    SignedI8 = 3,     ///< int8 codes (rotated fwht128 or unrotated)
    ScalarTable = 4,  ///< uB codes indexing an int8 scalar codebook
    Zero = 5,         ///< uB codes minus a per-(row, 128) unsigned zero point
    TrellisMadG = 6,  ///< MIX2 v2 multi-row step computed trellis (mix.madg, g in {2, 4})
};

enum class ScaleKind : uint32_t {
    RowF32 = 0,                 ///< one f32 per row, plus optional f32 col_factor per 128-K block
    Bf16Group128 = 1,           ///< one bf16 per (row, 128 of K)
    E4m3Group128TensorF32 = 2,  ///< fp8_e4m3 per (row, 128) times one f32 per tensor (product rounded to bf16)
    E4m3Group128RowF32 = 3,     ///< fp8_e4m3 per (row, 128) times one f32 per row (product rounded to bf16)
    U8Group256RowBf16 = 4,      ///< u8 per (row, 256) times one bf16 per row (IQ8R-256)
};

enum class ActMode : uint32_t {
    SiLU = 0,
    Sigmoid = 1,
};

enum class ActScaleMode : uint32_t {
    Group128 = 0,  ///< unnormalized fwht128, one f32 scale amax/127 per 128-K group (IQR-V4 / i8a8h)
    Group256 = 1,  ///< two unnormalized fwht128s per 256-K group, one f32 scale amax/127 per 256-K group (IQ8R-256)
    PerRow = 2,    ///< unnormalized fwht128, one f32 scale amax/(127*sqrt(128)) per row
};

struct Form {
    Kind kind = Kind::TrellisMad;
    ScaleKind scale = ScaleKind::RowF32;
    int bits = 3;
    int state_bits = 16;
    int run_rows = 256;
    bool rotated = true;
    uint32_t mad_a = kDefaultMadA;
    uint32_t mad_b = kDefaultMadB;
    uint32_t mad_a_g[4] = {kDefaultMadA, 0u, 0u, 0u};
    uint32_t mad_b_g[4] = {kDefaultMadB, 0u, 0u, 0u};
    rad::ContainerFamily family = rad::ContainerFamily::RadV2;
    int fwht_block = 0;   ///< 0=unrotated, 128/256/512 for rotated (v1 uses 128 when rotated)
    int g = 1;            ///< 1 for mad1/trellis/i8, 2 or 4 for MIX2 v2 mix.madg
    uint64_t xform_id = 0;

    constexpr bool has_256_group() const noexcept { return scale == ScaleKind::U8Group256RowBf16; }
    constexpr bool is_mix_v2() const noexcept { return family == rad::ContainerFamily::MixV2; }
    constexpr bool same_act_contract(const Form& o) const noexcept {
        if (is_mix_v2() != o.is_mix_v2()) return false;
        if (is_mix_v2()) {
            return fwht_block == o.fwht_block && xform_id == o.xform_id;
        }
        return rotated == o.rotated && has_256_group() == o.has_256_group();
    }
};

constexpr bool is_trellis(Kind k) noexcept {
    return k == Kind::TrellisMad || k == Kind::TrellisLut || k == Kind::TrellisMadG;
}

/// Exact MIX2 v2 mix.madg recipe allowlist (plan §3.1): (g, k, L, run).
constexpr bool madg_recipe_valid(int g, int bits, int state_bits, int run_rows) noexcept {
    if (state_bits != 12 || run_rows != 256) return false;
    return (g == 4 && bits == 5) || (g == 2 && bits == 3) || (g == 4 && bits == 7) || (g == 2 && bits == 5);
}

/// Exact step-major 16x128 tile byte stride for MIX2 v2 mix.madg (320 / 384 / 448 / 640 B).
constexpr size_t madg_tile_bytes(int g, int bits) noexcept {
    return (g > 0 && bits > 0) ? (static_cast<size_t>(kTileRows / g) * static_cast<size_t>(kBlockK / 8) *
                                  static_cast<size_t>(bits))
                               : 0u;
}

constexpr int trellis_span(int state_bits, int bits) noexcept {
    return bits > 0 ? (state_bits + bits - 1) / bits : 0;
}

/// Computed trellis value for state `st`: bytesum(((st & 0xFFFFFF) * (a & 0xFFFFFF) + b) & 0x3F3F3F3F) - 126.
inline int8_t mad_value(uint32_t st, uint32_t a, uint32_t b) noexcept {
    const uint32_t h = ((st & 0xFFFFFFu) * (a & 0xFFFFFFu) + b) & 0x3F3F3F3Fu;
    const uint32_t s = (h & 0xFFu) + ((h >> 8) & 0xFFu) + ((h >> 16) & 0xFFu) + (h >> 24);
    return static_cast<int8_t>(static_cast<int>(s) - 126);
}

/// Exact OCP FP8 E4M3FN byte to f32 (1 sign, 4 exp bias 7, 3 mantissa; 0x7F/0xFF NaN -> 0 for safe scales).
inline float f32_from_fp8_e4m3(uint8_t u) noexcept {
    const uint32_t sign = static_cast<uint32_t>(u & 0x80u) << 24;
    const uint32_t exp = (u >> 3) & 0x0Fu;
    const uint32_t man = u & 0x07u;
    uint32_t out = 0;
    if (exp == 0u) {
        if (man == 0u) {
            out = sign;
        } else {
            uint32_t m = man;
            int e = -6;
            while ((m & 0x08u) == 0u) {
                m <<= 1;
                --e;
            }
            out = sign | (static_cast<uint32_t>(e + 127) << 23) | ((m & 0x07u) << 20);
        }
    } else if (exp == 15u && man == 7u) {
        out = sign | 0x7FC00000u;
    } else {
        out = sign | ((exp - 7u + 127u) << 23) | (man << 20);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

/// Device-repacked unit layout geometry for sub-byte codes (bits = 2..7):
/// One 16-row x 128-K unit has 32 virtual lanes x (2 * bits) dwords = 64 * bits uint32 words (256 * bits bytes),
/// interleaved into floor(bits/2) coalesced 16-byte (u32x4) planes across 32 lanes plus (bits & 1) coalesced 8-byte
/// (u32x2) tail plane. Every lane's loads are 100% aligned (16B/8B) and coalesced across Intel, NVIDIA, and AMD GPUs
/// with zero padding overhead.
constexpr size_t align256(size_t n) noexcept { return (n + 255u) / 256u * 256u; }

constexpr int unit_dwords(int bits) noexcept { return 64 * bits; }
constexpr size_t unit_bytes(int bits) noexcept { return static_cast<size_t>(256) * static_cast<size_t>(bits); }

constexpr int unit_dword_index(int bits, int lane, int dw) noexcept {
    const int n4 = bits / 2;
    if (dw < 4 * n4) return ((dw >> 2) * kLanesPerUnit + lane) * 4 + (dw & 3);
    return n4 * (kLanesPerUnit * 4) + lane * 2 + (dw - 4 * n4);
}

/// Tile-major index for per-(row, 128-K block) scales/zeros: [N/16][K/128][16].
constexpr size_t tile_major_index(int r, int kb, int nkb) noexcept {
    return (static_cast<size_t>(r / kTileRows) * static_cast<size_t>(nkb) + static_cast<size_t>(kb)) *
               static_cast<size_t>(kTileRows) +
           static_cast<size_t>(r % kTileRows);
}

constexpr size_t repacked_codes_bytes(const Form& f, int rows, int cols) noexcept {
    if (rows <= 0 || cols <= 0) return 0;
    if (f.kind == Kind::SignedI8) return align256(static_cast<size_t>(rows) * static_cast<size_t>(cols));
    if (f.kind == Kind::TrellisMadG) {
        return align256(static_cast<size_t>(rows / kTileRows) * static_cast<size_t>(cols / kBlockK) *
                        madg_tile_bytes(f.g, f.bits));
    }
    return align256(static_cast<size_t>(rows / kTileRows) * static_cast<size_t>(cols / kBlockK) *
                    unit_bytes(f.bits));
}

constexpr size_t repacked_scale_bytes(const Form& f, int rows, int cols) noexcept {
    if (rows <= 0 || cols <= 0) return 0;
    const size_t nkb = static_cast<size_t>(cols / kBlockK);
    switch (f.scale) {
        case ScaleKind::RowF32: return align256(static_cast<size_t>(rows) * sizeof(float));
        case ScaleKind::Bf16Group128: return align256(static_cast<size_t>(rows) * nkb * sizeof(uint16_t));
        case ScaleKind::E4m3Group128TensorF32:
        case ScaleKind::E4m3Group128RowF32: return align256(static_cast<size_t>(rows) * nkb);
        case ScaleKind::U8Group256RowBf16:
            return align256(static_cast<size_t>(rows) * static_cast<size_t>(cols / 256));
    }
    return 0;
}

constexpr size_t repacked_scale2_bytes(const Form& f, int rows, int cols) noexcept {
    if (rows <= 0 || cols <= 0) return 0;
    switch (f.scale) {
        case ScaleKind::RowF32: return align256(static_cast<size_t>(cols / kBlockK) * sizeof(float));
        case ScaleKind::Bf16Group128: return 0;
        case ScaleKind::E4m3Group128TensorF32: return align256(sizeof(float));
        case ScaleKind::E4m3Group128RowF32: return align256(static_cast<size_t>(rows) * sizeof(float));
        case ScaleKind::U8Group256RowBf16: return align256(static_cast<size_t>(rows) * sizeof(uint16_t));
    }
    return 0;
}

constexpr size_t repacked_aux_bytes(const Form& f, int rows, int cols) noexcept {
    if (rows <= 0 || cols <= 0) return 0;
    switch (f.kind) {
        case Kind::TrellisLut: return align256(size_t{1} << static_cast<unsigned>(f.state_bits));
        case Kind::ScalarTable: return align256(256u);
        case Kind::Zero: return align256(static_cast<size_t>(rows) * static_cast<size_t>(cols / kBlockK));
        case Kind::None:
        case Kind::TrellisMad:
        case Kind::TrellisMadG:
        case Kind::SignedI8: return 0;
    }
    return 0;
}

/// Canonical .rad plane pointers for load-time repacking and direct CPU oracle evaluation.
struct CanonicalPlanes {
    const uint8_t* codes = nullptr;
    size_t codes_bytes = 0;
    const uint8_t* scale = nullptr;
    size_t scale_bytes = 0;
    const uint8_t* scale2 = nullptr;   ///< scale.1 (f32 or bf16)
    size_t scale2_bytes = 0;
    bool scale2_is_bf16 = false;
    const float* col_factor = nullptr; ///< optional scale.col [K/128] for RowF32
    size_t col_factor_count = 0;
    const int8_t* table = nullptr;     ///< trellis or scalar codebook table
    size_t table_entries = 0;
    const uint32_t* mad = nullptr;     ///< optional trellis.mad [2] = {A, B}
    const uint8_t* zero = nullptr;     ///< optional zero plane [N, K/128]
    size_t zero_bytes = 0;
    int zero_bits = 8;
};

/// Classify a .rad/.mix encoding descriptor into an iqr::Form for the given container family.
bool classify_encoding(const rad::RadEncoding& enc, Form& out_form, rad::ContainerFamily family,
                       std::string* err = nullptr) noexcept;
/// Legacy overload defaulting to RadV2 (for callers without a container family).
inline bool classify_encoding(const rad::RadEncoding& enc, Form& out_form, std::string* err = nullptr) noexcept {
    return classify_encoding(enc, out_form, rad::ContainerFamily::RadV2, err);
}

/// Extract Form, 2D shape [rows, cols], and canonical plane pointers from a mapped .rad entry.
bool extract_canonical_planes(const rad::RadReader& reader, const rad::RadFileEntry& entry, Form& out_form,
                              int& out_rows, int& out_cols, CanonicalPlanes& out_planes,
                              std::string* err = nullptr);

/// Load-time repacker: canonical .rad planes -> device-repacked codes, scale, optional scale2 and aux buffers.
bool repack_weight(const Form& f, int rows, int cols, const CanonicalPlanes& src, uint8_t* dst_codes,
                   size_t dst_codes_bytes, uint8_t* dst_scale, size_t dst_scale_bytes,
                   uint8_t* dst_scale2 = nullptr, size_t dst_scale2_bytes = 0, uint8_t* dst_aux = nullptr,
                   size_t dst_aux_bytes = 0, std::string* err = nullptr);

/// Inverse repacker: device-repacked buffers -> canonical row-major codes and scales (for round-trip verification).
bool unrepack_weight(const Form& f, int rows, int cols, const uint8_t* src_codes, size_t src_codes_bytes,
                     const uint8_t* src_scale, size_t src_scale_bytes, const uint8_t* src_scale2,
                     size_t src_scale2_bytes, const uint8_t* src_aux, size_t src_aux_bytes, uint8_t* dst_codes,
                     size_t dst_codes_bytes, uint8_t* dst_scale, size_t dst_scale_bytes,
                     uint8_t* dst_scale2 = nullptr, size_t dst_scale2_bytes = 0, bool dst_scale2_is_bf16 = false,
                     uint8_t* dst_aux = nullptr, size_t dst_aux_bytes = 0, int dst_zero_bits = 8,
                     std::string* err = nullptr);

/// Repacked weight on device (or host for CPU fallback).
struct WeightDev {
    Form form{};
    int rows = 0;
    int cols = 0;
    const uint8_t* codes = nullptr;
    const void* scale = nullptr;
    const void* scale2 = nullptr;   ///< RowF32: optional float[K/128] col_factor; E4m3: float*; U8Group256: uint16_t*
    const int8_t* lut = nullptr;    ///< TrellisLut: int8[1<<L]; ScalarTable: int8[256]
    const uint8_t* zeros = nullptr; ///< Zero: tile-major u8[N, K/128]
    const float* xform_smooth_inv = nullptr;  ///< MIX2 v2: [cols] FP32 1/smooth (device or host matching codes)
    const uint8_t* xform_sign = nullptr;      ///< MIX2 v2: [cols/8] LSB-first sign bitmask

    constexpr int N() const noexcept { return rows; }
    constexpr int K() const noexcept { return cols; }
};

/// One width class of a vocabulary-weighted lm_head (vhead).
struct VheadClassDev {
    WeightDev weight{};
    const int32_t* ids = nullptr;   ///< [weight.rows] global vocabulary id per row
};

/// Vocabulary-weighted lm_head composed of 1..kMaxVheadClasses width classes.
struct VheadDev {
    VheadClassDev classes[kMaxVheadClasses]{};
    int n_classes = 0;
    int n_vocab = 0;
    int vocab_offset = 0;
    int cols = 0;
    const int32_t* vrow = nullptr;  ///< optional [n_vocab] inverse map (bits<<28 | row)
};

// ---- GPU entry points (src/kernels/xe/iqr.cpp, src/kernels/xe/iqr_mma.cpp) ----

/// Whether the stream's device has int8 matrix units usable by IQR prefill/verify kernels.
bool mma_usable(void* stream);

/// Device matrix backend tag selected from device capabilities:
/// 0=DP4a, 1=Intel XMX16, 2=Intel XMX8, 3=AMD WMMA, 4=NVIDIA sm_80+ mma_s8, 5=joint_matrix 16x16x16.
int mma_backend_kind(void* stream);

/// Fused fwht128 + int8 activation quantization (FP32, BF16, or FP16 input).
void had_quant_act_i8(const float* x, int64_t ldx, int M, int K, int8_t* q, float* s, ActScaleMode mode,
                      void* stream);
void had_quant_act_i8_bf16(const uint16_t* x, int64_t ldx, int M, int K, int8_t* q, float* s, ActScaleMode mode,
                           void* stream);
void had_quant_act_i8_f16(const uint16_t* x, int64_t ldx, int M, int K, int8_t* q, float* s, ActScaleMode mode,
                          void* stream, bool rotated = true);

/// MIX2 v2 activation transform + ActScaleMode::Group128 A8 quantization (B in {0, 128, 256, 512}).
/// When B > 0: applies `x * smooth_inv[col]` -> LSB-first `sign_u8` flip -> ascending-stride FWHT B -> `* (1/sqrt(B))`
/// -> per-128-K group A8 (`sx = amax * (1/127)`, `sx==0` emits `+0.0f` and `q=0`, `q = clamp(rne(v / sx), -127, 127)`).
/// When B == 0: skips transform and applies exact v2 Group128 A8 quantization directly.
void had_quant_act_v2_i8(const float* x, int64_t ldx, int M, int K, int fwht_block, const float* smooth_inv,
                         const uint8_t* sign_u8, int8_t* q, float* s, void* stream);
void had_quant_act_v2_i8_bf16(const uint16_t* x, int64_t ldx, int M, int K, int fwht_block, const float* smooth_inv,
                              const uint8_t* sign_u8, int8_t* q, float* s, void* stream);
void had_quant_act_v2_i8_f16(const uint16_t* x, int64_t ldx, int M, int K, int fwht_block, const float* smooth_inv,
                             const uint8_t* sign_u8, int8_t* q, float* s, void* stream);

/// Fused (optional residual add) + RMSNorm((w + wadd)) + fwht128 + int8 activation quantization.
void rmsnorm_had_quant_i8(const float* x, float* residual_inout, const float* norm_w, int M, int K, float eps,
                          float wadd, int8_t* q, float* s, float* out_norm_opt, ActScaleMode mode, void* stream);
void rmsnorm_had_quant_i8_bf16(const uint16_t* x, uint16_t* residual_inout, const uint16_t* norm_w, int M, int K,
                               float eps, float wadd, int8_t* q, float* s, uint16_t* out_norm_opt, ActScaleMode mode,
                               void* stream);

/// Fused gated product (silu(gate)*up or sigmoid(gate)*up) + fwht128 + int8 quantization.
/// When `up_opt` is nullptr, `gate_up` is packed [M, 2*K] (gate first half, up second half).
void gated_had_quant_i8(const float* gate_up, const float* up_opt, int M, int K, ActMode act, int8_t* q, float* s,
                        float* out_gated_opt, ActScaleMode mode, void* stream, bool rotated = true);
void gated_had_quant_i8_bf16(const uint16_t* gate_up, const uint16_t* up_opt, int M, int K, ActMode act, int8_t* q,
                             float* s, uint16_t* out_gated_opt, ActScaleMode mode, void* stream, bool rotated = true);
/// Fused gated product (silu(gate)*up or sigmoid(gate)*up) + MIX2 v2 transform + Group128 A8 quantization.
void gated_had_quant_v2_i8(const float* gate_up, const float* up_opt, int M, int K, ActMode act, int fwht_block,
                           const float* smooth_inv, const uint8_t* sign_u8, int8_t* q, float* s,
                           float* out_gated_opt, void* stream);
/// Fused `gated_had_quant_v2_i8` (M=1, SiLU, fwht_block=128) + `TrellisMad` GEMM via per-wave SLM activation
/// transpose, avoiding the intermediate DRAM write+read and separate kernel launch. Returns false cleanly when
/// arguments fall outside the fused specialization so callers can fall back.
bool gemm_from_gated_had_quant_v2(const WeightDev& w, const float* gate, const float* up, int M, ActMode act,
                                   int fwht_block, const float* smooth_inv, const uint8_t* sign_u8, float* y,
                                   int64_t ldy, void* stream);

/// Generic IQR GEMM / GEMV: Y[M, N] = X[M, K] @ W[N, K]^T (or += when `add` is true).
/// Automatically selects Split-K DP4a GEMV vs 3-GPU int8 MMA (XMX / WMMA / NVIDIA mma_s8 / joint_matrix).
void gemm(const WeightDev& w, const int8_t* xq, const float* xs, int M, float* y, int64_t ldy, void* stream,
          bool add = false, int a_rows_cap = 0);
void gemm_bf16(const WeightDev& w, const int8_t* xq, const float* xs, int M, uint16_t* y, int64_t ldy, void* stream);
void gemm_f16(const WeightDev& w, const int8_t* xq, const float* xs, int M, uint16_t* y_f16, int64_t ldy, void* stream);

/// Virtual-concatenated IQR GEMM pair sharing the same quantized activation `(xq, xs)`.
/// `out_kind`: 0 = FP32 (`float*`), 1 = BF16 (`uint16_t*`), 2 = FP16 (`uint16_t*`).
/// Switches `(w0, y0, ldy0, out_kind0)` and `(w1, y1, ldy1, out_kind1)` by N-tile index `tn` in a single launch
/// when `w0.cols == w1.cols && w0.form.rotated == w1.form.rotated &&
/// w0.form.has_256_group() == w1.form.has_256_group() && (w0.rows % 128 == 0)`, falling back to two sequential
/// `gemm*` calls sharing `(xq, xs)` otherwise.
void gemm_pair_ex(const WeightDev& w0, const WeightDev& w1, const int8_t* xq, const float* xs, int M,
                  void* y0, int64_t ldy0, int out_kind0, void* y1, int64_t ldy1, int out_kind1, void* stream,
                  int a_rows_cap = 0);

/// Typed W0-2 wrapper over ActView: enforces I8 + RadFwht128UnnormI8 input and dispatches FP32 / BF16 / FP16 output.
inline void gemm_view(const WeightDev& w, const strata::prefill::ActView& xq_view,
                      const strata::prefill::ActView& y_view, void* stream, bool add = false) {
    xq_view.require(strata::prefill::ActDtype::I8);
    xq_view.require_rot(strata::prefill::RotState::RadFwht128UnnormI8, kBlockK);
    if (xq_view.scale == nullptr) throw std::logic_error("iqr::gemm_view: missing activation scale");
    const int M = static_cast<int>(xq_view.rows);
    if (y_view.rows != xq_view.rows || y_view.cols < w.rows) {
        throw std::logic_error("iqr::gemm_view: output ActView shape mismatch");
    }
    if (y_view.dtype == strata::prefill::ActDtype::FP32) {
        gemm(w, xq_view.as_i8(), xq_view.scale, M, y_view.as_f32(), y_view.ld_elems, stream, add);
    } else if (y_view.dtype == strata::prefill::ActDtype::BF16) {
        if (add) throw std::logic_error("iqr::gemm_view: add=true requires FP32 output");
        gemm_bf16(w, xq_view.as_i8(), xq_view.scale, M, y_view.as_bf16(), y_view.ld_elems, stream);
    } else if (y_view.dtype == strata::prefill::ActDtype::FP16) {
        if (add) throw std::logic_error("iqr::gemm_view: add=true requires FP32 output");
        gemm_f16(w, xq_view.as_i8(), xq_view.scale, M, y_view.as_f16(), y_view.ld_elems, stream);
    } else {
        throw std::logic_error("iqr::gemm_view: unsupported output ActDtype");
    }
}

/// Scratch byte requirement for `logits_vocab` (16-bit split int8 activation planes XH, XL, XS).
size_t logits_vocab_scratch_bytes(int M, int K) noexcept;

/// Vocabulary-weighted lm_head (vhead): 16-bit rotated activation quant + single-launch multi-class trellis GEMM.
void logits_vocab(const VheadDev& head, const float* x, int64_t ldx, int M, float* logits, int64_t ld_logits,
                  void* scratch, void* stream);
void logits_vocab_bf16(const VheadDev& head, const uint16_t* x, int64_t ldx, int M, float* logits, int64_t ld_logits,
                       void* scratch, void* stream);

/// Unrotated int8 lm_head (IQ6R-L..IQ8R): Y[M, N] = X[M, K] @ W_i8[N, K]^T.
void logits_i8(const WeightDev& head_i8, const float* x, int64_t ldx, int M, float* logits, int64_t ld_logits,
               void* stream);
/// Indexed unrotated int8 lm_head for DraftHeadSketch candidate verification:
/// out[i] = dot(W_i8[vocab_map ? vocab_map[cand[i]] : cand[i]], x) for i in [0, n_cand).
void logits_i8_indexed(const WeightDev& head_i8, const float* x, const int32_t* cand, const int32_t* vocab_map,
                       int n_cand, float* out, void* stream);
/// Multi-column (M in 1..8) indexed int8 lm_head for zero-copy draft subsets (both unrotated SignedI8 and MIX2 v2):
/// y[m * ldy + j] = dot(W_i8[ids[j]], x[m * ldx ..]) for m in [0, M), j in [0, n_ids).
/// When `head_i8.form.is_mix_v2()` is true, `act_scratch` must hold at least align256(M * K) + M * (K / 128) * 4 B.
void logits_i8_indexed_multi(const WeightDev& head_i8, const float* x, int64_t ldx, int M, const int32_t* ids,
                             int n_ids, float* y, int64_t ldy, void* stream, void* act_scratch = nullptr);

/// Embedding lookup from canonical row-major IQR table (TrellisLut, TrellisMad, SignedI8, ScalarTable, Zero).
/// Applies inverse unnormalized fwht128 when `embed_canonical.form.rotated` is true.
void embed_lookup(const WeightDev& embed_canonical, const int32_t* token_ids, int M, float* out, int64_t ld_out,
                  void* stream);
void embed_lookup_bf16(const WeightDev& embed_canonical, const int32_t* token_ids, int M, uint16_t* out,
                       int64_t ld_out, void* stream);

// ---- CPU reference and fallback (src/kernels/cpu/iqr_cpu.cpp) ----

namespace cpu {

/// In-place unnormalized Sylvester Walsh-Hadamard transform (exact ascending stride order 1..B/2).
void fwht128_inplace(float* x) noexcept;
void fwht_inplace(float* x, int B) noexcept;

void had_quant_act_i8(const float* x, int64_t ldx, int M, int K, int8_t* q, float* s, ActScaleMode mode);
void had_quant_act_i8_bf16(const uint16_t* x, int64_t ldx, int M, int K, int8_t* q, float* s, ActScaleMode mode);

/// MIX2 v2 CPU reference activation transform + ActScaleMode::Group128 A8 quantization (B in {0, 128, 256, 512}).
void had_quant_act_v2_i8(const float* x, int64_t ldx, int M, int K, int fwht_block, const float* smooth_inv,
                         const uint8_t* sign_u8, int8_t* q, float* s);
void had_quant_act_v2_i8_bf16(const uint16_t* x, int64_t ldx, int M, int K, int fwht_block, const float* smooth_inv,
                              const uint8_t* sign_u8, int8_t* q, float* s);
/// Exact per-128-K group int32 partial dot products `[M, w.rows, w.cols/128]` for MIX2 parity verification.
void dot_group128_s32(const WeightDev& w, const int8_t* xq, int M, int32_t* out_s32);

void rmsnorm_had_quant_i8(const float* x, float* residual_inout, const float* norm_w, int M, int K, float eps,
                          float wadd, int8_t* q, float* s, float* out_norm_opt, ActScaleMode mode);
void rmsnorm_had_quant_i8_bf16(const uint16_t* x, uint16_t* residual_inout, const uint16_t* norm_w, int M, int K,
                               float eps, float wadd, int8_t* q, float* s, uint16_t* out_norm_opt, ActScaleMode mode);

void gated_had_quant_i8(const float* gate_up, const float* up_opt, int M, int K, ActMode act, int8_t* q, float* s,
                        float* out_gated_opt, ActScaleMode mode, bool rotated = true);
void gated_had_quant_i8_bf16(const uint16_t* gate_up, const uint16_t* up_opt, int M, int K, ActMode act, int8_t* q,
                             float* s, uint16_t* out_gated_opt, ActScaleMode mode, bool rotated = true);

/// Decode one row of a repacked WeightDev to its int8 values `[w.cols]`.
void dequant_row_i8(const WeightDev& w, int row, int8_t* out_i8);

/// CPU GEMM over a repacked WeightDev (bit-exact integer dots per 128/256 group, matching GPU).
void gemm(const WeightDev& w, const int8_t* xq, const float* xs, int M, float* y, int64_t ldy, bool add = false);
/// Row-range variant of `cpu::gemm` for multi-core row striping over `[r0, r1)` (`0 <= r0 <= r1 <= w.rows`).
void gemm_rows(const WeightDev& w, const int8_t* xq, const float* xs, int M, int r0, int r1, float* y, int64_t ldy,
               bool add = false);
void gemm_bf16(const WeightDev& w, const int8_t* xq, const float* xs, int M, uint16_t* y, int64_t ldy);
void gemm_pair_ex(const WeightDev& w0, const WeightDev& w1, const int8_t* xq, const float* xs, int M,
                  void* y0, int64_t ldy0, int out_kind0, void* y1, int64_t ldy1, int out_kind1);

/// Direct CPU oracle GEMM from canonical .rad planes (no repacking required).
void gemm_canonical(const Form& f, int rows, int cols, const CanonicalPlanes& planes, const int8_t* xq,
                    const float* xs, int M, float* y, int64_t ldy);

/// CPU vocabulary-weighted lm_head (16-bit rotated activation quant + exact multi-class trellis dot).
void logits_vocab(const VheadDev& head, const float* x, int64_t ldx, int M, float* logits, int64_t ld_logits);
void logits_vocab_bf16(const VheadDev& head, const uint16_t* x, int64_t ldx, int M, float* logits, int64_t ld_logits);

/// CPU unrotated int8 lm_head.
void logits_i8(const WeightDev& head_i8, const float* x, int64_t ldx, int M, float* logits, int64_t ld_logits);

/// CPU embedding lookup from canonical row-major table.
void embed_lookup(const WeightDev& embed_canonical, const int32_t* token_ids, int M, float* out, int64_t ld_out);
void embed_lookup_bf16(const WeightDev& embed_canonical, const int32_t* token_ids, int M, uint16_t* out,
                       int64_t ld_out);

}  // namespace cpu

}  // namespace strata::kernels::iqr
