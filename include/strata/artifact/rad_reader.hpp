// SPDX-FileCopyrightText: 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND Apache-2.0
// XeStrata adapted radiance's format definitions for a read-only mapped container reader.
// include/strata/artifact/rad_reader.hpp - model-agnostic .rad v2 container reader (written after radiance's
// abi/rad_types.h, abi/rad_format.h, abi/rad_encoding.h and core/format/radfile.{h,cpp}).
//
// Maps a .rad v2 container read-only through platform::MappedFile (Linux and Windows) and validates every header
// field, string offset, encoding descriptor, plane byte count, vocabulary section, and MoE fixed-stride expert
// group at open time so callers never dereference untrusted offsets.
#pragma once

#include "strata/platform/mapped_file.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace strata::rad {

constexpr uint32_t kRadMagic = 0x31444152u;   ///< "RAD1" little-endian
constexpr uint32_t kRadFormatVer = 2u;
constexpr uint32_t kMixMagic = 0x3158494Du;   ///< "MIX1" little-endian
constexpr uint32_t kMixFormatVer = 1u;
constexpr uint32_t kMixFormatVerV2 = 2u;

/// Discriminated container family determined solely from the header (magic, version) pair.
enum class ContainerFamily : uint32_t {
    Unknown = 0,
    RadV2 = 1,   ///< ("RAD1", 2)
    MixV1 = 2,   ///< ("MIX1", 1)
    MixV2 = 3,   ///< ("MIX1", 2)
};
constexpr uint32_t kRadAlignPool = 2u * 1024u * 1024u;
constexpr uint32_t kRadAlignUnit = 4096u;
constexpr uint32_t kRadAlignSub = 256u;

constexpr int kRadMaxRank = 6;
constexpr int kRadEncMaxPlanes = 8;
constexpr int kRadEncStr = 24;
constexpr int kRadMaxExpertSlots = 8;

constexpr uint32_t kRadHdrAuxVocabOff = 0u;
constexpr uint32_t kRadHdrAuxVocabBytes = 1u;

constexpr uint64_t kRadVocabIgnoreMerges = 1ull << 0;

using RadStrOff = uint64_t;

/// Core tensor element dtypes defined by the .rad v2 ABI.
enum RadDtype : uint32_t {
    kRadDtInvalid = 0u,

    kRadF32 = 1u,
    kRadF16 = 2u,
    kRadBf16 = 3u,
    kRadF8E4m3 = 4u,
    kRadF8E5m2 = 5u,

    kRadI8 = 8u,
    kRadU8 = 9u,
    kRadI16 = 10u,
    kRadI32 = 11u,
    kRadI64 = 12u,
    kRadU32 = 13u,
    kRadBool = 14u,

    kRadI4 = 16u,
    kRadI2 = 17u,
    kRadFp4E2m1 = 18u,
    kRadU4 = 19u,
    kRadU2 = 20u,
    kRadE8m0 = 21u,
    kRadU1 = 22u,
    kRadI3 = 23u,
    kRadU3 = 24u,
    kRadI5 = 25u,
    kRadU5 = 26u,
    kRadI6 = 27u,
    kRadU6 = 28u,
    kRadI7 = 29u,
    kRadU7 = 30u,
    kRadU9 = 31u,
    kRadU10 = 32u,
    kRadU11 = 33u,
    kRadU12 = 34u,
    kRadFp6E2m3 = 35u,
    kRadFp6E3m2 = 36u,
    kRadU16 = 37u,
    kRadI4r = 38u,
    kRadI6r = 39u,

    kRadDtPluginBase = 256u,
};

enum RadPlaneKind : uint32_t {
    kRadPlaneTiled = 0u,
    kRadPlaneTable = 1u,
};

enum RadKvType : uint32_t {
    kRadKvInt = 1u,
    kRadKvStr = 2u,
    kRadKvF64 = 100u,
};

enum RadTokKind : uint32_t {
    kRadTokBpe = 1u,
    kRadTokUnigram = 2u,
    kRadTokWordpiece = 3u,
    kRadTokRwkv = 4u,
};

enum RadVocabStepKind : uint32_t {
    kRadNormNfc = 1u,
    kRadNormNfkc = 2u,
    kRadNormNfd = 3u,
    kRadNormNfkd = 4u,
    kRadNormLowercase = 5u,
    kRadNormStrip = 6u,
    kRadNormReplace = 7u,
    kRadNormPrepend = 8u,
    kRadNormPrecompiled = 9u,
    kRadPreByteLevel = 32u,
    kRadPreSplit = 33u,
    kRadPreMetaspace = 34u,
    kRadPreWhitespace = 35u,
    kRadPrePunctuation = 36u,
    kRadPreDigits = 37u,
    kRadPreByteFallback = 38u,
    kRadPreEndOfWord = 39u,
    kRadPreAddedNormalized = 40u,
    kRadDecByteLevel = 64u,
    kRadDecMetaspace = 65u,
    kRadDecReplace = 66u,
    kRadDecStrip = 67u,
    kRadDecFuse = 68u,
    kRadDecByteFallback = 69u,
};

enum RadTokenType : uint8_t {
    kRadTtNormal = 1u,
    kRadTtUnknown = 2u,
    kRadTtControl = 3u,
    kRadTtUserDefined = 4u,
    kRadTtByte = 6u,
};

/// Packed bit width per logical element of a core dtype, or 0 if unknown/plugin-private.
int rad_dtype_bits(uint32_t dtype) noexcept;
const char* rad_dtype_name(uint32_t dtype) noexcept;
/// Packed byte count of `n` elements (rounded up to whole bytes); 0 if unknown or negative.
int64_t rad_dtype_bytes(uint32_t dtype, int64_t n) noexcept;

struct RadEncPlane {
    char role[kRadEncStr];
    uint32_t dtype;
    uint32_t kind;
    int64_t block[2];
    int64_t extent[2];
};
static_assert(sizeof(RadEncPlane) == 64, "RadEncPlane ABI size");

struct RadEncoding {
    char scheme[kRadEncStr];
    char transform[kRadEncStr];
    int32_t n_planes;
    int32_t reserved;
    RadEncPlane plane[kRadEncMaxPlanes];
};
static_assert(sizeof(RadEncoding) == 568, "RadEncoding ABI size");

struct RadFileHeader {
    uint32_t magic;
    uint32_t version;
    uint64_t file_bytes;

    RadStrOff arch_id;
    RadStrOff model_name;
    RadStrOff quant;
    RadStrOff recipe;
    RadStrOff created_by;

    uint64_t str_off, str_bytes;
    uint64_t meta_off, meta_count;
    uint64_t dir_off, dir_count;
    uint64_t plane_off, plane_count;
    uint64_t enc_off, enc_count;
    uint64_t vocab_off, vocab_bytes;
    uint64_t prof_off, prof_count;
    uint64_t data_off, data_bytes;

    uint64_t reserved[8];
};
static_assert(sizeof(RadFileHeader) == 248, "RadFileHeader ABI size");

struct RadFileKV {
    RadStrOff key;
    uint32_t type;
    uint32_t pad;
    union {
        int64_t i;
        double f;
        RadStrOff s;
    } v;
};
static_assert(sizeof(RadFileKV) == 24, "RadFileKV ABI size");

struct RadFileEntry {
    RadStrOff name;
    RadStrOff quantizer;
    RadStrOff options;

    uint32_t enc;
    uint32_t rank;
    int64_t shape[kRadMaxRank];

    int32_t layer;
    int32_t expert;
    int32_t slot;
    uint32_t n_planes;

    uint64_t plane_first;
    uint64_t offset;
    uint64_t bytes;
    uint64_t reserved[2];
};
static_assert(sizeof(RadFileEntry) == 136, "RadFileEntry ABI size");

struct RadFilePlane {
    uint64_t offset;
    uint64_t bytes;
};
static_assert(sizeof(RadFilePlane) == 16, "RadFilePlane ABI size");

struct RadFileProfile {
    int32_t layer;
    int32_t expert;
    float share;
    float reserved;
};
static_assert(sizeof(RadFileProfile) == 16, "RadFileProfile ABI size");

struct RadVocabStep {
    uint32_t kind;
    uint32_t flags;
    RadStrOff arg0;
    RadStrOff arg1;
    int64_t iarg;
};
static_assert(sizeof(RadVocabStep) == 32, "RadVocabStep ABI size");

struct RadVocabHeader {
    uint32_t kind;
    uint32_t n_tokens;
    uint32_t n_merges;
    uint32_t n_steps;
    uint64_t tok_text_off;
    uint64_t tok_score_off;
    uint64_t tok_type_off;
    uint64_t merge_off;
    uint64_t step_off;
    int32_t bos, eos, eot, pad_id, unk, sep;
    uint32_t add_bos, add_eos;
    RadStrOff chat_template;
    uint64_t flags;
    uint64_t reserved[3];
};
static_assert(sizeof(RadVocabHeader) == 128, "RadVocabHeader ABI size");

/// Encoding query helpers.
bool rad_enc_is(const RadEncoding& e, std::string_view scheme) noexcept;
int rad_enc_find(const RadEncoding& e, std::string_view role) noexcept;
const RadEncPlane* rad_enc_plane(const RadEncoding& e, std::string_view role) noexcept;
/// Order N of "fwhtN" transform, 0 if not fwht, -1 if malformed.
int64_t rad_enc_fwht(const RadEncoding& e) noexcept;
/// Validate an encoding descriptor (scheme/role syntax, plane kind/block/extent, transform syntax).
/// `MixV2 && mix.madg` additionally allows `codes.block[0] in {2, 4}`; all other combinations require `block[0] == 1`.
bool rad_enc_valid(const RadEncoding& e, ContainerFamily family = ContainerFamily::RadV2) noexcept;
void rad_enc_view(uint32_t rank, const int64_t* shape, int64_t& rows, int64_t& cols) noexcept;
void rad_enc_plane_dims(const RadEncPlane& p, int64_t rows, int64_t cols, int64_t& prows, int64_t& pcols) noexcept;
int64_t rad_enc_plane_bytes(const RadEncPlane& p, int64_t rows, int64_t cols) noexcept;
std::string rad_enc_format(const RadEncoding& e);

/// Validated non-owning view of a vocabulary section inside a mapped .rad file.
struct RadVocabSection {
    const RadVocabHeader* hdr = nullptr;
    const RadStrOff* tok_text = nullptr;    ///< [n_tokens]
    const float* tok_score = nullptr;       ///< [n_tokens] or null
    const uint8_t* tok_type = nullptr;      ///< [n_tokens] or null
    const uint32_t* merges = nullptr;       ///< [n_merges * 2] or null
    const RadVocabStep* steps = nullptr;    ///< [n_steps] or null
    explicit operator bool() const noexcept { return hdr != nullptr; }
};

/// Verified fixed-stride expert group for one layer (MoE containers).
struct RadExpertGroup {
    int32_t layer = -1;
    int32_t n_expert = 0;
    int32_t n_slot = 0;
    int64_t first_index = 0;
    uint64_t base = 0;
    uint64_t stride = 0;
    uint64_t unit_bytes = 0;
    uint64_t slot_off[kRadMaxExpertSlots] = {};
    uint64_t slot_bytes[kRadMaxExpertSlots] = {};
    bool fixed_stride = true;
};

/// Model-agnostic .rad v2 memory-mapped container reader.
class RadReader {
public:
    RadReader() = default;
    ~RadReader() = default;
    RadReader(const RadReader&) = delete;
    RadReader& operator=(const RadReader&) = delete;
    RadReader(RadReader&&) noexcept = default;
    RadReader& operator=(RadReader&&) noexcept = default;

    /// Quick header check returning the exact ContainerFamily from (magic, version), or Unknown.
    static ContainerFamily probe_family(const std::string& path) noexcept;
    /// Quick header check (magic == "RAD1" && version == 2) without throwing.
    static bool probe(const std::string& path) noexcept;
    /// Quick header check (magic == "MIX1" && version in {1, 2}) without throwing.
    static bool probe_mix(const std::string& path) noexcept;
    /// Quick header check (magic == "MIX1" && version == 2) without throwing.
    static bool probe_mix_v2(const std::string& path) noexcept;

    /// Map, validate, and index a .rad v2, MIX1 v1, or MIX2 v2 container. Returns false with a diagnostic in `err`.
    bool open(const std::string& path, std::string& err);
    void close() noexcept;
    bool is_open() const noexcept { return mapped_ != nullptr; }
    ContainerFamily family() const noexcept { return family_; }
    bool is_mix() const noexcept { return family_ == ContainerFamily::MixV1 || family_ == ContainerFamily::MixV2; }
    bool is_mix_v2() const noexcept { return family_ == ContainerFamily::MixV2; }

    const std::string& path() const noexcept { return path_; }
    const uint8_t* base() const noexcept { return base_; }
    uint64_t size() const noexcept { return size_; }
    const RadFileHeader& header() const noexcept { return hdr_; }

    /// NUL-terminated string from the string blob; offset 0 is "".
    const char* str(RadStrOff off) const noexcept {
        if (!base_ || off >= str_bytes_) return "";
        return reinterpret_cast<const char*>(base_ + hdr_.str_off + off);
    }

    std::string_view arch_id() const noexcept { return str(hdr_.arch_id); }
    std::string_view model_name() const noexcept { return str(hdr_.model_name); }
    std::string_view quant() const noexcept { return str(hdr_.quant); }
    std::string_view recipe() const noexcept { return str(hdr_.recipe); }
    std::string_view created_by() const noexcept { return str(hdr_.created_by); }

    // Metadata KV table
    size_t meta_count() const noexcept { return meta_.size(); }
    const RadFileKV& meta_at(size_t i) const noexcept { return meta_[i]; }
    bool get_i(std::string_view key, int64_t& out) const noexcept;
    bool get_f(std::string_view key, double& out) const noexcept;
    const char* get_s(std::string_view key, const char* dflt = nullptr) const noexcept;

    // Weight directory and planes
    size_t entry_count() const noexcept { return dir_.size(); }
    const RadFileEntry& entry(size_t i) const noexcept { return dir_[i]; }
    const RadFileEntry* find(std::string_view name) const noexcept;
    std::string_view entry_name(const RadFileEntry& e) const noexcept { return str(e.name); }
    std::string_view entry_quantizer(const RadFileEntry& e) const noexcept { return str(e.quantizer); }
    std::string_view entry_options(const RadFileEntry& e) const noexcept { return str(e.options); }
    const uint8_t* entry_data(const RadFileEntry& e) const noexcept { return base_ + e.offset; }

    size_t encoding_count() const noexcept { return encs_.size(); }
    const RadEncoding& encoding_at(size_t i) const noexcept { return encs_[i]; }
    const RadEncoding& encoding(const RadFileEntry& e) const noexcept { return encs_[e.enc]; }

    const RadFilePlane& plane(const RadFileEntry& e, int k) const noexcept {
        return planes_[e.plane_first + static_cast<uint64_t>(k)];
    }
    const uint8_t* plane_data(const RadFilePlane& p) const noexcept { return base_ + p.offset; }
    const uint8_t* plane_data(const RadFileEntry& e, int k) const noexcept { return base_ + plane(e, k).offset; }

    /// Look up a plane of `e` by role name ("codes", "scale", "scale.1", "scale.col", "trellis", "trellis.mad", ...).
    /// Returns pointer to its bytes, or nullptr if absent; optionally fills `out_plane` and `out_enc_plane`.
    const uint8_t* find_plane(const RadFileEntry& e, std::string_view role,
                              const RadFilePlane** out_plane = nullptr,
                              const RadEncPlane** out_enc_plane = nullptr) const noexcept;

    // Vocabulary and profile
    const RadVocabSection& vocab() const noexcept { return vocab_; }
    const RadVocabSection& aux_vocab() const noexcept { return aux_vocab_; }
    size_t profile_count() const noexcept { return prof_.size(); }
    const RadFileProfile* profile() const noexcept { return prof_.empty() ? nullptr : prof_.data(); }

    // MoE fixed-stride expert addressing
    size_t group_count() const noexcept { return groups_.size(); }
    const RadExpertGroup& group(size_t i) const noexcept { return groups_[i]; }
    const RadExpertGroup* group_for_layer(int32_t layer) const noexcept;
    const uint8_t* expert_ptr(const RadExpertGroup& g, int32_t expert, int32_t slot) const noexcept {
        if (!g.fixed_stride) return base_ + expert_entry(g, expert, slot).offset;
        return base_ + g.base + static_cast<uint64_t>(expert) * g.stride + g.slot_off[slot];
    }
    const RadFileEntry& expert_entry(const RadExpertGroup& g, int32_t expert, int32_t slot) const noexcept {
        return dir_[static_cast<size_t>(g.first_index + static_cast<int64_t>(expert) * g.n_slot + slot)];
    }

    // Page-cache hints forwarded to platform::MappedFile
    void prefetch(uint64_t off, uint64_t n) const noexcept {
        if (mapped_) mapped_->prefetch(off, n);
    }
    void drop_cache(uint64_t off, uint64_t n) const noexcept {
        if (mapped_) mapped_->drop_cache(off, n);
    }
    void drop_blob_cache() const noexcept {
        if (mapped_ && hdr_.data_bytes > 0 && hdr_.data_off < size_) {
            mapped_->drop_cache(hdr_.data_off, hdr_.data_bytes);
        }
    }

private:
    bool validate(std::string& err);
    bool validate_vocab(uint64_t voff, uint64_t vbytes, const char* what, RadVocabSection& out, std::string& err);
    bool index_experts(std::string& err);

    std::string path_;
    std::unique_ptr<platform::MappedFile> mapped_;
    const uint8_t* base_ = nullptr;
    uint64_t size_ = 0;

    RadFileHeader hdr_{};
    ContainerFamily family_ = ContainerFamily::Unknown;
    uint64_t str_bytes_ = 0;

    std::vector<RadFileKV> meta_;
    std::vector<RadFileEntry> dir_;
    std::vector<RadFilePlane> planes_;
    std::vector<RadEncoding> encs_;
    std::vector<RadFileProfile> prof_;

    RadVocabSection vocab_{};
    RadVocabSection aux_vocab_{};
    std::vector<RadExpertGroup> groups_;
    std::unordered_map<std::string_view, size_t> by_name_;
};

}  // namespace strata::rad
