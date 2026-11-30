// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/image/comfy_quant_file.hpp - shared reader for `.comfy_quant`-annotated safetensors checkpoints
// (`int8_tensorwise` with optional regular Hadamard `convrot`, and `asym_w4a8_int8` with 4-bit codebook + FP8 e4m3
// group scales + per-channel scales), used by HunyuanImage 3.0, P-H3-Image, and SeedVR2.
#pragma once

#include "strata/image/safetensors.hpp"
#include "strata/platform/mapped_file.hpp"

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>

namespace strata::image {

/// Quantization layout named by a tensor's `.comfy_quant` U8 JSON metadata.
enum class ComfyQuantFormat { none, int8_rotated, w4a8 };

/// Parsed fields of a `.comfy_quant` JSON object.
struct ComfyQuantInfo {
    ComfyQuantFormat format = ComfyQuantFormat::none;
    int64_t group = 16;   ///< w4a8: columns per `weight_s_rel` FP8 e4m3 scale
    int64_t rotate = 0;   ///< regular Hadamard group width (typically 256; 0 when unrotated)
    std::string raw_format;
};

/// Parse a flat `.comfy_quant` JSON string into `info`.  Returns false with `err` on unrecognized formats.
bool parse_comfy_quant_json(const std::string& json, ComfyQuantInfo& info, std::string& err);

/// One quantized matrix (`experts == 1`) or bank of matrices (`experts > 1`) backed directly by the mapped file.
struct ComfyQuantMatrix {
    ComfyQuantFormat quant = ComfyQuantFormat::none;
    std::string name;
    int64_t experts = 1, n = 0, k = 0;
    const int8_t* weight = nullptr;    ///< int8_rotated: [E][N][K]; w4a8: [E][N][K/2]
    const float* row_scale = nullptr;  ///< int8_rotated: `weight_scale` [E][N][1] (or [N][1] / [N])
    const uint8_t* s_rel = nullptr;    ///< w4a8: `weight_s_rel` [E][N][K/group] (FP8 e4m3)
    const float* s_channel = nullptr;  ///< w4a8: `weight_s_channel` [E][N]
    const float* codebook = nullptr;   ///< w4a8: `weight_codebook` [16] or [E][16]
    int64_t codebook_rows = 1;         ///< number of 16-entry codebook rows (1 shared, or E per expert)
    int64_t group = 16;                ///< w4a8: columns per s_rel value
    int64_t rotate = 256;              ///< regular Hadamard group width (0: none)

    /// Encoded weight payload bytes across all experts (excluding scales and codebooks).
    uint64_t weight_bytes() const {
        return static_cast<uint64_t>(experts) * static_cast<uint64_t>(n) *
               static_cast<uint64_t>(quant == ComfyQuantFormat::w4a8 ? k / 2 : k);
    }
};

/// Reader for safetensors files containing `.comfy_quant` quantized weights alongside unquantized BF16/F32 tensors.
class ComfyQuantFile {
public:
    virtual ~ComfyQuantFile() = default;

    /// Read the safetensors header and map the file.  When `header_only` is true, tensor offsets are not checked
    /// against the file size (for header-only range fetches).
    bool open(const std::string& path, std::string& err, bool header_only = false);

    /// Header metadata entry for `key`, or empty string when absent.
    const std::string& meta(const std::string& key) const;

    /// True if any tensor in the file carries a `.comfy_quant` descriptor.
    bool has_comfy_quant() const;

    /// True if the weight tensor `name` (e.g. `"blocks.0.attn.qkv_proj.weight"`) has a sibling `.comfy_quant` tensor.
    bool has_matrix_quant(const std::string& name) const;

    const SafeTensors& tensors() const {
        if (!st_) throw std::logic_error("ComfyQuantFile: open() has not been called");
        return *st_;
    }

    /// Inspect and validate the quantized matrix/bank `name` (`...weight`).  Returns false with `err` if absent or
    /// malformed.
    bool matrix(const std::string& name, ComfyQuantMatrix& m, std::string& err) const;

    /// Dequantize rows `[r0, r1)` of expert `e` (`0` for a single matrix) into FP32 `out` (`[r1 - r0][k]`) in the
    /// stored (possibly rotated) basis.
    void rows(const ComfyQuantMatrix& m, int64_t e, int64_t r0, int64_t r1, float* out,
              bool low_first = low_first_default_) const;

    /// Raw mapped pointer and byte length for any tensor `name`, bounds-checked against the file.
    bool raw(const std::string& name, const uint8_t*& out, uint64_t& bytes, std::string& err) const;

    /// Read a BF16 tensor into FP32 `out` (`elements` floats).
    bool bf16(const std::string& name, float* out) const;

    /// Read an F32 tensor into FP32 `out` (`elements` floats).
    bool f32(const std::string& name, float* out) const;

    /// Which nibble of a w4a8 byte holds the even column (default true: low nibble).
    static void set_low_first(bool low) { low_first_default_ = low; }
    static bool low_first() { return low_first_default_; }

    /// Decode an FP8 e4m3 byte (no inf, max finite 448).
    static float fp8_e4m3(uint8_t b);

    /// Header-only check whether `path` is a safetensors file containing at least one `.comfy_quant` tensor.
    static bool file_has_comfy_quant(const std::string& path);

    const std::string& path() const { return path_; }

protected:
    std::string path_;
    std::unique_ptr<SafeTensors> st_;
    std::unique_ptr<platform::MappedFile> file_;

private:
    static bool low_first_default_;
};

}  // namespace strata::image
