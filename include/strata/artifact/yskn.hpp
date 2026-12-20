// SPDX-FileCopyrightText: 2026 the YASAKANI authors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND Apache-2.0
// XeStrata adapted the YASAKANI format for a reader interface with CPU reference products.
// include/strata/artifact/yskn.hpp - YASAKANI's .yskn v1 and v2 container reader (docs/FORMAT.md §1-§10,
// written anew for XeStrata).
//
// Version 1 (qwen3_5 / bdraft2 trellis): "YSKN", u32 version (1) at 4, u64 json_len at 8, JSON at 0x20, payloads at
// absolute offsets.  Each matrix is a trellis code: a row's columns in units of 256 values (T), each unit 128 steps
// of two values (d = 2) and K = `bits` bits a step (4 K u32 words; K in {4, 5, 6, 7, 8, 10}, i.e., 2 to 5 bits per
// weight).  The decoder's state is the L = 12 bits of the unit's bit stream that end at bit K (j + 1) (start "zero"),
// picking a pair of FP16 values from the tensor's table (lut16[2 s], lut16[2 s + 1], 4,096 pairs) scaled per row in
// rotated coordinates (H512 signed Hadamard transform).
//
// Version 2 (Inkling-2-Mini text, vision tower, and MTP drafter): "YSKN", u32 version (2) at 4, u64 json_len at 8,
// u64 data_offset at 16, u64 file_len at 24, u32 json_crc32 at 32, u32 reserved (0) at 36, ASCII JSON at 0x28.
// Every tensor part is page-aligned (4,096 B), non-overlapping, and carries an IEEE 802.3 CRC-32; encodings are
// `bf16`, `f32`, `nvfp4` (E2M1 nibbles + E4M3FN/16 scales + f32 amax/denominator), and `mxfp8` (E4M3FN weights +
// UE8M0/32 scales), with no trellis code or rotation.  Model kind is detected strictly from binary structure/metadata.
#pragma once

#include "strata/kernels/trellis.hpp"
#include "strata/platform/mapped_file.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::yskn {

constexpr int kStateBits = 12;           ///< L
constexpr int kStates = 1 << kStateBits; ///< the table's pairs
constexpr int kUnit = 256;               ///< T: the values of a unit
constexpr int kSteps = kUnit / 2;        ///< two values a step
constexpr int kGroup = 512;              ///< the rotation's block, and the activations' scale group

constexpr uint32_t kV1PrefixBytes = 32;
constexpr uint32_t kV2PrefixBytes = 40;
constexpr uint64_t kV2DefaultAlign = 4096;

/// Whether `bits` (bits per 2-weight step) is accepted by the v1 trellis decoder (2, 2.5, 3, 3.5, 4, or 5 bpw)
inline bool valid_bits(int bits) { return (bits >= 4 && bits <= 8) || bits == 10; }

/// Structural kind of a `.yskn` container, determined purely from binary version and header metadata (never filename).
enum class ModelKind {
    Unknown,
    Qwen35Trellis,    ///< v1, model.arch == "qwen3_5"
    Bdraft2Trellis,   ///< v1, model.arch == "bdraft2"
    V1Generic,        ///< v1, other model.arch
    Inkling2Text,     ///< v2, model.arch == "inkling2"
    Inkling2Vision,   ///< v2, kind/model.arch == "inkling2_vision"
    Inkling2Drafter,  ///< v2, model.arch == "inkling2-drafter"
    V2Generic,        ///< v2, other arch
};

const char* model_kind_name(ModelKind kind) noexcept;

/// The kind of the `.yskn` container at `path` (its prefix and header JSON), or ModelKind::Unknown when the file is
/// not a container this reader takes.
ModelKind probe_kind(const std::string& path) noexcept;

/// Version 2 tensor storage encoding.
enum class V2Encoding {
    Bf16,
    F32,
    Nvfp4,
    Mxfp8,
};

const char* v2_encoding_name(V2Encoding enc) noexcept;

/// Version 2 part element dtype.
enum class V2PartDtype {
    Bf16,
    F32,
    U8,
    E4m3,
};

const char* v2_part_dtype_name(V2PartDtype dtype) noexcept;
uint64_t v2_part_dtype_bytes(V2PartDtype dtype) noexcept;

struct RotDesc {
    std::string kind = "H512";
    int m = 1;                           ///< 512-value blocks
    uint64_t sign_seed = 0, sign_offset = 0, qm_off = 0;
    std::string rule = "splitmix64";
};

struct TensorDesc {
    std::string name, role, start = "zero", layout = "warp";
    int rows = 0, cols = 0, physical_rows = 0, L = kStateBits, d = 2, T = kUnit, bits = 6;
    RotDesc rot_in, rot_out;
    bool has_rot_out = false;
    uint64_t lut_off = 0, scale_off = 0, stream_off = 0, stream_bytes = 0, bias_off = 0;
    bool has_rar = false;
    int seqs() const { return cols / kUnit; }
    int words() const { return 4 * bits; }   ///< u32 words a unit
};

struct VectorDesc {
    std::string name;
    uint64_t off = 0;
    int64_t n = 0;
    std::string dtype = "f16";
};

struct ModelDesc {
    std::string arch;
    int layers = 0, hidden = 0, ffn = 0, heads = 0, kv_heads = 0, head_dim = 0, vocab = 0;
    float eps = 0.f, rope_theta = 0.f;
    bool tie_embeddings = false;
    std::vector<int> target_layers;
    int block = 0, mask_token = 0, window = 0, top_k = 0, rank = 0;
    std::vector<std::string> layer_types;   ///< "full_attention" / "linear_attention" (qwen3_5)
};

// ---- Version 2 metadata and tensor descriptors (Inkling-2-Mini text, vision, drafter) ----

struct V2PartDesc {
    std::string part;
    V2PartDtype dtype = V2PartDtype::U8;
    std::vector<int64_t> shape;
    uint64_t offset = 0;
    uint64_t nbytes = 0;
    uint32_t crc32 = 0;
    bool has_crc32 = false;
};

struct V2TensorDesc {
    std::string name;
    std::string role;
    std::string source;
    V2Encoding encoding = V2Encoding::Bf16;
    std::vector<int64_t> shape;
    std::vector<V2PartDesc> parts;

    const V2PartDesc* find_part(const std::string& part_name) const;
    int64_t numel() const;
};

/// Indexed pair of routed MoE expert tensors (`w13` interleaved gate/up and `w2` down) for one physical layer.
struct V2ExpertBank {
    int layer = -1;
    int n_experts = 0;
    int hidden = 0;
    int inter = 0;
    size_t w13_index = 0;
    size_t w2_index = 0;
    bool has_w13 = false;
    bool has_w2 = false;
};

struct V2LoopConfig {
    int core_start = 0;
    int core_end = 0;
    int num_passes = 1;
    int gate_rank = 0;
    bool is_varloop = false;
};

struct V2TextConfig {
    std::string model_type;
    int64_t model_max_length = 0;
    int hidden_size = 0;
    int num_hidden_layers = 0;
    int vocab_size = 0;
    int unpadded_vocab_size = 0;
    int num_attention_heads = 0;
    int num_key_value_heads = 0;
    int head_dim = 0;
    int d_rel = 0;
    int rel_extent = 0;
    int swa_num_attention_heads = 0;
    int swa_num_key_value_heads = 0;
    int swa_head_dim = 0;
    int sliding_window_size = 0;
    std::vector<int> local_layer_ids;
    int sconv_kernel_size = 0;
    int n_layers_per_attn_res_block = 0;
    bool attn_res_normalize_values = false;
    int n_routed_experts = 0;
    int num_experts_per_tok = 0;
    int n_shared_experts = 0;
    int intermediate_size = 0;
    float mlp_gate_softcap = 0.f;
    float mlp_up_softcap = 0.f;
    float route_scale = 0.f;
    bool use_gate_bias = false;
    float rms_norm_eps = 0.f;
    bool use_value_norm_no_gamma = false;
    float qk_l2_clip_threshold = 0.f;
    float rel_l2_clip_threshold = 0.f;
    int log_scaling_n_floor = 0;
    float log_scaling_alpha = 0.f;
    float final_logit_softcapping = 0.f;
    bool has_loop_config = false;
    V2LoopConfig loop_config;
};

struct V2VisionConfig {
    std::string model_type;
    int hidden_size = 0;
    int num_hidden_layers = 0;
    int num_attention_heads = 0;
    float mlp_ratio = 0.f;
    int native_patch_size = 0;
    int adapter_merge_size = 0;
    int temporal_patch_size = 0;
    int posemb_grid_size = 0;
    int projection_hidden_dim = 0;
    bool projector_bias = false;
    float layer_norm_eps = 0.f;
    int text_hidden_size = 0;
    std::string hidden_act;
    int num_channels = 3;
    float rope_theta = 10000.f;
};

struct V2MtpConfig {
    int hidden_size = 0;
    int num_hidden_layers = 0;
    int num_attention_heads = 0;
    int num_key_value_heads = 0;
    int head_dim = 0;
    int intermediate_size = 0;
    int64_t max_position_embeddings = 0;
    float rms_norm_eps = 0.f;
    float rope_theta = 0.f;
    std::vector<int> local_layer_ids;
    int sliding_window_size = 0;
    int block_size = 0;
    int markov_rank = 0;
    std::string markov_head_type;
    std::vector<int> target_layer_ids;
};

struct V2FoldDesc {
    int vocab = 0;
    int rank = 0;
    std::string unembed_encoding;
    std::string unembed_sha256;
    std::string main_weights;
};

struct V2SourceDesc {
    std::string repository;
    std::string revision;
    std::string file;
    std::string sha256;
    std::string license;
    uint64_t size = 0;
    uint64_t range_begin = 0;
    uint64_t range_end = 0;
    bool has_range = false;
};

struct V2ModelDesc {
    std::string arch;
    std::string model_id;
    std::string converter;
    std::string header_kind;          ///< top-level "kind" (e.g. "inkling2_vision")
    std::string scheme_name;          ///< model.scheme.name ("quality", "d4", "d8", ...)
    std::string scheme_large_matrices;
    int header_text_hidden_size = 0;  ///< top-level "text_hidden_size" (vision files)
    bool has_source = false;
    V2SourceDesc source;
    bool has_text_config = false;
    V2TextConfig text_config;
    bool has_vision_config = false;
    V2VisionConfig vision_config;
    bool has_mtp_config = false;
    V2MtpConfig mtp_config;
    bool has_fold = false;
    V2FoldDesc fold;
};

/// IEEE 802.3 CRC-32 (matching zlib.crc32).
uint32_t crc32_ieee(const void* data, size_t len, uint32_t seed = 0) noexcept;

/// The signs of a rotation: n values from `offset` of the stream `rule` seeds (YASAKANI's splitmix64, or the
/// mulberry32_7919_13 one its tensors without a rot_in take); +1 / -1.  Throws on another rule.
std::vector<int8_t> sign_stream(const std::string& rule, uint64_t seed, uint64_t offset, size_t n);

class Container {
public:
    /// Maps `path` and reads its header; throws std::runtime_error on a file this reader does not take.
    explicit Container(const std::string& path);
    /// The header of `bytes` (a whole file in memory, for the tests); `bytes` must outlive the container.
    Container(const uint8_t* bytes, size_t size);

    uint32_t version() const noexcept { return version_; }
    bool is_v1() const noexcept { return version_ == 1; }
    bool is_v2() const noexcept { return version_ == 2; }
    ModelKind kind() const noexcept { return kind_; }
    uint64_t data_offset() const noexcept { return data_offset_; }
    uint64_t alignment() const noexcept { return alignment_; }
    uint32_t header_crc32() const noexcept { return header_crc32_; }

    // ---- Version 1 accessors (100% backwards compatible; model() is also populated for v2) ----
    const ModelDesc& model() const { return model_; }
    const std::vector<TensorDesc>& tensors() const { return tensors_; }
    const std::vector<VectorDesc>& vectors() const { return vectors_; }
    const TensorDesc* find_tensor(const std::string& name) const;
    const VectorDesc* find_vector(const std::string& name) const;
    const std::string& path() const { return path_; }
    size_t size() const { return size_; }
    /// `bytes` bytes at `off`, checked to lie inside the file
    const uint8_t* at(uint64_t off, uint64_t bytes) const;

    const uint16_t* lut16(const TensorDesc& t) const;     ///< 2 * 4096 FP16 values
    const uint16_t* scale16(const TensorDesc& t) const;   ///< physical_rows FP16 values
    const uint32_t* stream(const TensorDesc& t) const;
    /// The 4 K words of row r's unit s, gathered from the file's layout ("warp": 32 (unit, row) pairs, rows fastest,
    /// interleaved by 16 bytes; "row": a row's units one after another)
    void unit_words(const TensorDesc& t, int r, int s, uint32_t* out) const;

    // ---- Version 2 accessors (Inkling-2-Mini text, vision, drafter) ----
    const V2ModelDesc& v2_model() const { return v2_model_; }
    const std::vector<V2TensorDesc>& v2_tensors() const { return v2_tensors_; }
    const V2TensorDesc* find_v2_tensor(const std::string& name) const;
    const std::vector<V2ExpertBank>& expert_banks() const { return expert_banks_; }
    const V2ExpertBank* find_expert_bank(int layer) const;

    /// Zero-copy pointer to a v2 part's bytes inside the mapped file.
    const uint8_t* part_data(const V2PartDesc& part) const;
    /// Zero-copy pointer to a named part of a v2 tensor; throws if missing.
    const uint8_t* part_data(const V2TensorDesc& t, const std::string& part_name) const;

    /// Checks one part's IEEE 802.3 CRC-32 against its header checksum (true if matching or no checksum recorded).
    bool verify_part_crc32(const V2PartDesc& part, uint32_t* got_crc = nullptr) const;
    /// Checks every part of every v2 tensor; returns true if all match.
    bool verify_all_crc32(std::string* first_bad_tensor = nullptr, std::string* first_bad_part = nullptr) const;

    /// Per-expert zero-copy slice helpers for 3D `role == "experts"` tensors `[E, R, C]`.
    size_t expert_weight_bytes(const V2TensorDesc& t) const;
    size_t expert_scale_bytes(const V2TensorDesc& t) const;
    const uint8_t* expert_weight_ptr(const V2TensorDesc& t, int expert) const;
    const uint8_t* expert_scale_ptr(const V2TensorDesc& t, int expert) const;
    float expert_amax(const V2TensorDesc& t, int expert) const;
    float dense_nvfp4_amax(const V2TensorDesc& t) const;
    float tensor_denominator(const V2TensorDesc& t) const;

    /// Computes YASAKANI's `unembed_sha256` fingerprint for `model.llm.unembed.weight` (first `unpadded_vocab` rows,
    /// defaulting to `text_config.unpadded_vocab_size` or tensor row count), matching `model.fold.unembed_sha256`.
    std::string unembed_fingerprint(int64_t unpadded_vocab = -1, std::string* encoding_out = nullptr) const;

private:
    void init_from_mapped(const std::string& label);
    void parse_v1(const std::string& json);
    void parse_v2(const std::string& json);
    void build_expert_banks();

    std::unique_ptr<platform::MappedFile> file_;
    const uint8_t* base_ = nullptr;
    size_t size_ = 0;
    std::string path_;
    uint32_t version_ = 0;
    ModelKind kind_ = ModelKind::Unknown;
    uint64_t data_offset_ = 0;
    uint64_t alignment_ = 1;
    uint32_t header_crc32_ = 0;

    ModelDesc model_;
    std::vector<TensorDesc> tensors_;
    std::vector<VectorDesc> vectors_;

    V2ModelDesc v2_model_;
    std::vector<V2TensorDesc> v2_tensors_;
    std::unordered_map<std::string, size_t> v2_index_;
    std::vector<V2ExpertBank> expert_banks_;
};

// ---- Version 2 CPU reference decoders (exact float32 semantics per FORMAT.md §10.3) ----

/// Decodes an entire v2 tensor (`bf16`, `f32`, `nvfp4`, `mxfp8`) to float32 (`t.numel()` values).
void decode_v2_f32(const Container& c, const V2TensorDesc& t, float* out);

/// Decodes rows `[row_begin, row_begin + row_count)` of a 2D v2 matrix `[R, C]` to float32 (`row_count * C` values).
void decode_v2_rows_f32(const Container& c, const V2TensorDesc& t, int64_t row_begin, int64_t row_count, float* out);

/// Decodes one expert `expert` (`0 <= expert < E`) of a 3D v2 expert tensor `[E, R, C]` to float32 (`R * C` values).
void decode_v2_expert_f32(const Container& c, const V2TensorDesc& t, int expert, float* out);

// ---- Version 1 CPU reference: the formulas YASAKANI's trellis kernels compute (GPU kernels are checked against it) ----

/// The state of step j (0..127) of a unit of K-bit steps (start "zero"): the shared trellis window (kernels/trellis.hpp)
inline uint32_t unit_state(const uint32_t* w, int K, int j) {
    return strata::kernels::trellis::state(w, K, j, kStateBits);
}

/// The table as int8 pairs (YASAKANI's build_lut8_tau): one scale gamma = max |lut16| / 127 for the whole table, each
/// value rounded to nearest (ties to even) and clamped to +-127, the low byte the first value; tau[r] = scale16[r] *
/// gamma, so a weight is tau[r] * int8
void lut8_tau(const Container& c, const TensorDesc& t, std::vector<uint16_t>& lut8, std::vector<float>& tau);

/// Row r of the tensor in the rotated basis (lut16 times the row's scale, in FP32): cols values
void row_rotated(const Container& c, const TensorDesc& t, int r, float* out);

/// The orthonormal Hadamard transform of each 512-value block of x (n a multiple of 512), in place
void fwht512(float* x, size_t n);

/// The embedding's row of token v (role "embedding", layout "row"): sign_in * H(row in the rotated basis); `extra` the
/// residual tables (embed_tokens.res, .res2) whose rows add before the rotation
void embedding_row(const Container& c, const TensorDesc& t, const std::vector<const TensorDesc*>& extra,
                   const std::vector<int8_t>& signs_in, int v, float* out);

/// The int8 activations of rows x (n values each, rotated: signs, H, rounded to FP16), one scale a 512-group (amax /
/// 127); q [n], alpha [n / 512]
void quantize_rotated(const float* x, const std::vector<int8_t>& signs_in, int n, int8_t* q, float* alpha);

/// y = W x as YASAKANI's integer products: x quantized as quantize_rotated, each 512-group's int32 dot of the int8
/// weights (lut8) and activations, times the group's fixed-point scale (yskn_sum.hpp), summed in int64; then tau, the
/// output's Hadamard transform and signs (rot_out).  y has physical_rows values (the rows past `rows` are padding).
void gemv_reference(const Container& c, const TensorDesc& t, const float* x, float* y);

/// The words of the tensor in the device's reading order: unit s's words in chunks of four (16 bytes), each chunk the
/// physical rows one after another - [s][chunk][row][4] - so the lanes of a sub-group, consecutive rows, read
/// consecutive 16 bytes whatever the sub-group's width
std::vector<uint32_t> device_order(const Container& c, const TensorDesc& t);

/// The words in the row layout: row r's units one after another (row r at (r * seqs) * words)
std::vector<uint32_t> row_order(const Container& c, const TensorDesc& t);

}  // namespace strata::yskn

namespace strata::artifact {

using YsknFile = strata::yskn::Container;
using YsknModelKind = strata::yskn::ModelKind;
using YsknV2Encoding = strata::yskn::V2Encoding;
using YsknV2PartDtype = strata::yskn::V2PartDtype;
using YsknV2PartDesc = strata::yskn::V2PartDesc;
using YsknV2TensorDesc = strata::yskn::V2TensorDesc;
using YsknV2ExpertBank = strata::yskn::V2ExpertBank;
using YsknV2LoopConfig = strata::yskn::V2LoopConfig;
using YsknV2TextConfig = strata::yskn::V2TextConfig;
using YsknV2VisionConfig = strata::yskn::V2VisionConfig;
using YsknV2MtpConfig = strata::yskn::V2MtpConfig;
using YsknV2FoldDesc = strata::yskn::V2FoldDesc;
using YsknV2SourceDesc = strata::yskn::V2SourceDesc;
using YsknV2ModelDesc = strata::yskn::V2ModelDesc;

using strata::yskn::crc32_ieee;
using strata::yskn::decode_v2_expert_f32;
using strata::yskn::decode_v2_f32;
using strata::yskn::decode_v2_rows_f32;
using strata::yskn::model_kind_name;
using strata::yskn::v2_encoding_name;
using strata::yskn::v2_part_dtype_bytes;
using strata::yskn::v2_part_dtype_name;

/// Whether `path` is a `.yskn` v2 Inkling-2-Mini text model (by its structure, not its name).
inline bool is_yskn_text_file(const std::string& path) noexcept {
    return strata::yskn::probe_kind(path) == YsknModelKind::Inkling2Text;
}

}  // namespace strata::artifact
