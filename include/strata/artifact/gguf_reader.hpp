// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// include/strata/artifact/gguf_reader.hpp - generated from src/artifact/gguf_reader.cpp by
// scripts/split_artifact.py.  Header-only on purpose: the reader is one translation unit's worth of
// code with no state to hide, and a header-only split cannot introduce a duplicate-symbol or
// missing-declaration bug in code that is already validated.
#pragma once
// src/artifact/gguf_reader.cpp - P1.S2: GGUF v3 reader, mmap, no ggml dependency.
//
// The C++ counterpart of tools/gguf_reader.py, which has been the reference since P0.S6 (written
// because gguf-py cannot represent type 42 / Q2_0). Per P1.S2 it must:
//   * mmap the file and parse header, metadata KV (ALL value types incl. arrays), tensor directory
//   * be multi-shard aware (split.* keys)
//   * carry an architecture guard: general.architecture == "qwen4exp" and the compiled-in constants
//     must match, refusing with a precise error otherwise
//   * have no ggml dependency
//
// This file is the reader plus a `--check` mode that validates it the way the Python one is
// validated: parse the tiny model AND both real shards, and report counts that other harnesses have
// already established independently (1,223 / 1 tensors; 202 Q2_0 in shard 1). Agreement with those
// numbers is the test.
//
// Run: strata-gguf <file.gguf> [--check]

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <map>
#include <set>
#include "strata/artifact/gguf_split.hpp"
#include <stdexcept>
#include <algorithm>
#include <limits>
#include <memory>

#include "strata/platform/mapped_file.hpp"

namespace strata {

// ---- ggml type ids we care about. 42 = Q2_0, the PrismML ternary 2-bit encoding this engine targets.
inline const char* ggml_type_name(uint32_t t) {
    switch (t) {
    case 0:
        return "F32";
    case 1:
        return "F16";
    case 2:
        return "Q4_0";
    case 3:
        return "Q4_1";
    case 6:
        return "Q5_0";
    case 7:
        return "Q5_1";
    case 8:
        return "Q8_0";
    case 9:
        return "Q8_1";
    case 10:
        return "Q2_K";
    case 11:
        return "Q3_K";
    case 12:
        return "Q4_K";
    case 13:
        return "Q5_K";
    case 14:
        return "Q6_K";
    case 15:
        return "Q8_K";
    case 16:
        return "IQ2_XXS";
    case 17:
        return "IQ2_XS";
    case 18:
        return "IQ3_XXS";
    case 19:
        return "IQ1_S";
    case 20:
        return "IQ4_NL";
    case 21:
        return "IQ3_S";
    case 22:
        return "IQ2_S";
    case 23:
        return "IQ4_XS";
    case 24:
        return "I8";
    case 30:
        return "BF16";
    case 34:
        return "TQ1_0";
    case 35:
        return "TQ2_0";
    case 39:
        return "MXFP4";
    case 40:
        return "NVFP4";
    case 41:
        return "Q1_0";
    case 42:
        return "Q2_0";
    // PrismML group-128 Q2_0 (Bonsai ternary checkpoints) and Agention's APR trellis expert types (docs/GYRO.md)
    case 142:
        return "PQ2_0";
    case 143:
        return "PTQ1_0";
    case 144:
        return "TQ2_T";
    case 145:
        return "TQK6";
    case 146:
        return "TQK7";
    case 147:
        return "TQP5";
    case 148:
        return "TQP6";
    case 149:
        return "TQP7";
    default:
        return "?";
    }
}

// Block geometry: (elements per block, bytes per block). Q2_0 is 64/18 - proven from this artifact's
// own offset brackets in P0.S6 and recorded in docs/q2_0-contract.md.
inline bool block_geometry(uint32_t t, int& elems, int& bytes) {
    switch (t) {
    case 0:
        elems = 1;
        bytes = 4;
        return true;
    case 1:
    case 30:
        elems = 1;
        bytes = 2;
        return true;
    case 2:
        elems = 32;
        bytes = 18;
        return true;
    case 3:
        elems = 32;
        bytes = 20;
        return true;
    case 6:
        elems = 32;
        bytes = 22;
        return true;
    case 7:
        elems = 32;
        bytes = 24;
        return true;
    case 8:
        elems = 32;
        bytes = 34;
        return true;
    case 9:
        elems = 32;
        bytes = 36;
        return true;
    case 10:
        elems = 256;
        bytes = 84;
        return true;
    case 11:
        elems = 256;
        bytes = 110;
        return true;
    case 12:
        elems = 256;
        bytes = 144;
        return true;
    case 13:
        elems = 256;
        bytes = 176;
        return true;
    case 14:
        elems = 256;
        bytes = 210;
        return true;
    case 16:
        elems = 256;
        bytes = 66;
        return true;
    case 17:
        elems = 256;
        bytes = 74;
        return true;
    case 18:
        elems = 256;
        bytes = 98;
        return true;
    case 19:   // IQ1_S
        elems = 256;
        bytes = 50;
        return true;
    case 20:
        elems = 32;
        bytes = 18;
        return true;
    case 21:   // IQ3_S
        elems = 256;
        bytes = 110;
        return true;
    case 22:   // IQ2_S
        elems = 256;
        bytes = 82;
        return true;
    case 23:
        elems = 256;
        bytes = 136;
        return true;
    case 29:   // IQ1_M
        elems = 256;
        bytes = 56;
        return true;
    case 24:   // I8: raw bytes (the FP8 PLE table of tools/ple_fp8_pack.py)
        elems = 1;
        bytes = 1;
        return true;
    case 40:   // NVFP4: 64 values = 4 UE4M3 scales (one for each 16) + 32 bytes of E2M1 codes (kernels/nvfp4.hpp)
        elems = 64;
        bytes = 36;
        return true;
    case 42:
        elems = 64;
        bytes = 18;
        return true;
    // PrismML PQ2_0 (group-128 Q2_0): fp16 scale + 32 B of 2-bit codes = 34 B per 128 values
    case 142:
        elems = 128;
        bytes = 34;
        return true;
    // APR trellis types: 128 values = fp16 scale + 32 steps of K bits (K = 8 TQ2_T, 6 TQK6, 7 TQK7) or 64 steps
    // of K bits (K = 5 TQP5, 6 TQP6, 7 TQP7); PTQ1_0 = 26 B of base-3 digits + fp16 scale
    case 143:
        elems = 128;
        bytes = 28;
        return true;
    case 144:
        elems = 128;
        bytes = 34;
        return true;
    case 145:
        elems = 128;
        bytes = 26;
        return true;
    case 146:
        elems = 128;
        bytes = 30;
        return true;
    case 147:
        elems = 128;
        bytes = 42;
        return true;
    case 148:
        elems = 128;
        bytes = 50;
        return true;
    case 149:
        elems = 128;
        bytes = 58;
        return true;
    default:
        return false;
    }
}

struct TensorInfo {
    std::string name;
    std::vector<uint64_t> shape; // GGUF order: dim 0 varies fastest
    uint32_t type = 0;
    uint64_t offset = 0;
    uint64_t elements() const {
        uint64_t n = 1;
        for (auto d : shape) n *= d;
        return n;
    }
    const char* type_name() const { return ggml_type_name(type); }
};

// Bytes of a tensor's payload from its shape and block geometry; 0 when the type is unknown, a row is not whole
// blocks, or the count overflows.
inline uint64_t tensor_payload_bytes(const TensorInfo& t) {
    int be = 0, bb = 0;
    if (t.shape.empty() || !block_geometry(t.type, be, bb) || t.shape[0] % (uint64_t) be) return 0;
    uint64_t elements = 1;
    for (uint64_t d : t.shape) {
        if (d == 0 || elements > (std::numeric_limits<uint64_t>::max)() / d) return 0;
        elements *= d;
    }
    const uint64_t blocks = elements / (uint64_t) be;
    if (blocks > (std::numeric_limits<uint64_t>::max)() / (uint64_t) bb) return 0;
    return blocks * (uint64_t) bb;
}

// A bounds-checked cursor over the mmapped header region. Every read is checked, so a truncated or
// corrupt file produces a precise error rather than a segfault.
class Cursor {
public:
    Cursor(const uint8_t* base, size_t size) : base_(base), size_(size) {}
    void need(size_t n) const {
        if (pos_ + n > size_) throw std::runtime_error("GGUF: unexpected end of file in header");
    }
    template <class T> T read() {
        need(sizeof(T));
        T v;
        std::memcpy(&v, base_ + pos_, sizeof(T));
        pos_ += sizeof(T);
        return v;
    }
    std::string str() {
        const uint64_t n = read<uint64_t>();
        need((size_t)n);
        std::string s(reinterpret_cast<const char*>(base_ + pos_), (size_t)n);
        pos_ += (size_t)n;
        return s;
    }
    size_t pos() const { return pos_; }

private:
    const uint8_t* base_;
    size_t size_;
    size_t pos_ = 0;
};

enum class MetaType : uint32_t { U8 = 0, I8, U16, I16, U32, I32, F32, BOOL, STRING, ARRAY, U64, I64, F64 };

struct MetaValue {
    MetaType type = MetaType::U32;
    uint64_t u = 0;                // integer payloads
    double f = 0;                  // float payloads
    std::string s;                 // string payloads
    MetaType elem = MetaType::U32; // arrays
    uint64_t count = 0;
    std::vector<MetaValue> items;
    bool is_num() const { return type != MetaType::STRING && type != MetaType::ARRAY; }
    double num() const { return (type == MetaType::F32 || type == MetaType::F64) ? f : (double)u; }
};

inline MetaValue read_value(Cursor& c, MetaType t, int depth = 0) {
    if (depth > 2) throw std::runtime_error("GGUF: array nesting too deep");
    MetaValue v;
    v.type = t;
    switch (t) {
    case MetaType::U8:
        v.u = c.read<uint8_t>();
        break;
    case MetaType::I8:
        v.u = (uint64_t)(int64_t)c.read<int8_t>();
        break;
    case MetaType::U16:
        v.u = c.read<uint16_t>();
        break;
    case MetaType::I16:
        v.u = (uint64_t)(int64_t)c.read<int16_t>();
        break;
    case MetaType::U32:
        v.u = c.read<uint32_t>();
        break;
    case MetaType::I32:
        v.u = (uint64_t)(int64_t)c.read<int32_t>();
        break;
    case MetaType::F32: {
        float x = c.read<float>();
        v.f = x;
        v.u = 0;
        break;
    }
    case MetaType::BOOL:
        v.u = c.read<uint8_t>() ? 1 : 0;
        break;
    case MetaType::STRING:
        v.s = c.str();
        break;
    case MetaType::U64:
        v.u = c.read<uint64_t>();
        break;
    case MetaType::I64:
        v.u = (uint64_t)c.read<int64_t>();
        break;
    case MetaType::F64:
        v.f = c.read<double>();
        break;
    case MetaType::ARRAY: {
        v.elem = (MetaType)c.read<uint32_t>();
        v.count = c.read<uint64_t>();
        if (v.count > (1u << 24)) throw std::runtime_error("GGUF: implausible array length");
        v.items.reserve((size_t)std::min<uint64_t>(v.count, 64));
        for (uint64_t i = 0; i < v.count; ++i) {
            MetaValue e = read_value(c, v.elem, depth + 1);
            if (i < 64) v.items.push_back(std::move(e)); // keep a sample; the count is what matters
        }
        break;
    }
    default:
        throw std::runtime_error("GGUF: unknown metadata value type");
    }
    return v;
}

class GgufFile {
public:
    explicit GgufFile(const std::string& path) : path_(path), file_(path) {
        base_ = file_.data();
        size_ = file_.size();
        parse();
    }
    GgufFile(const GgufFile&) = delete;
    GgufFile& operator=(const GgufFile&) = delete;

    const std::vector<TensorInfo>& tensors() const { return tensors_; }
    const std::map<std::string, MetaValue>& metadata() const { return meta_; }
    uint32_t version() const { return version_; }
    uint64_t data_start() const { return data_start_; }
    uint64_t alignment() const { return alignment_; }
    /// Where the tensor data ends (the largest offset + payload bytes, from the file's start; at most the file size).
    uint64_t data_end() const { return data_end_; }
    uint64_t file_size() const { return size_; }
    const std::string& path() const { return path_; }

    const TensorInfo* find(const std::string& name) const {
        for (const auto& t : tensors_)
            if (t.name == name) return &t;
        return nullptr;
    }
    uint64_t count_type(const char* tn) const {
        uint64_t n = 0;
        for (const auto& t : tensors_)
            if (std::strcmp(t.type_name(), tn) == 0) ++n;
        return n;
    }
    const MetaValue* get(const std::string& key) const {
        auto it = meta_.find(key);
        return it == meta_.end() ? nullptr : &it->second;
    }
    /// The index of `text` in the string array `key` (get() holds an array's first 64 items only: a vocabulary's
    /// token is looked up here), read from the header again; -1 when the array has no such string or there is none.
    int64_t string_index(const std::string& key, const std::string& text) const {
        Cursor c(base_, size_);
        c.read<uint32_t>();
        c.read<uint32_t>();
        c.read<uint64_t>();
        const uint64_t n_kv = c.read<uint64_t>();
        for (uint64_t i = 0; i < n_kv; ++i) {
            const std::string k = c.str();
            const MetaType t = (MetaType)c.read<uint32_t>();
            if (k != key || t != MetaType::ARRAY) {
                read_value(c, t);
                continue;
            }
            const MetaType e = (MetaType)c.read<uint32_t>();
            const uint64_t n = c.read<uint64_t>();
            if (e != MetaType::STRING) return -1;
            for (uint64_t j = 0; j < n; ++j)
                if (c.str() == text) return (int64_t)j;
            return -1;
        }
        return -1;
    }
    /// The whole string array `key` (a vocabulary's tokens), read from the header again; empty when there is none.
    std::vector<std::string> string_array(const std::string& key) const {
        Cursor c(base_, size_);
        c.read<uint32_t>();
        c.read<uint32_t>();
        c.read<uint64_t>();
        const uint64_t n_kv = c.read<uint64_t>();
        for (uint64_t i = 0; i < n_kv; ++i) {
            const std::string k = c.str();
            const MetaType t = (MetaType)c.read<uint32_t>();
            if (k != key || t != MetaType::ARRAY) {
                read_value(c, t);
                continue;
            }
            const MetaType e = (MetaType)c.read<uint32_t>();
            const uint64_t n = c.read<uint64_t>();
            if (e != MetaType::STRING) return {};
            std::vector<std::string> out;
            out.reserve((size_t)n);
            for (uint64_t j = 0; j < n; ++j) out.push_back(c.str());
            return out;
        }
        return {};
    }
    /// The whole int32 array `key` (prism.hadamard.sign_widths / sign_values), read from the header again; empty when
    /// absent or of another element type.
    std::vector<int32_t> int32_array(const std::string& key) const {
        Cursor c(base_, size_);
        c.read<uint32_t>();
        c.read<uint32_t>();
        c.read<uint64_t>();
        const uint64_t n_kv = c.read<uint64_t>();
        for (uint64_t i = 0; i < n_kv; ++i) {
            const std::string k = c.str();
            const MetaType t = (MetaType)c.read<uint32_t>();
            if (k != key || t != MetaType::ARRAY) {
                read_value(c, t);
                continue;
            }
            const MetaType e = (MetaType)c.read<uint32_t>();
            const uint64_t n = c.read<uint64_t>();
            if (e != MetaType::I32) return {};
            if (n > (1u << 24)) throw std::runtime_error("GGUF: implausible array length");
            std::vector<int32_t> out;
            out.reserve((size_t)n);
            for (uint64_t j = 0; j < n; ++j) out.push_back(c.read<int32_t>());
            return out;
        }
        return {};
    }
    /// The whole numeric array `key` (per-layer metadata when a model has > 64 layers), read from the header again;
    /// empty when absent or of a non-numeric element type.
    std::vector<double> number_array(const std::string& key) const {
        Cursor c(base_, size_);
        c.read<uint32_t>();
        c.read<uint32_t>();
        c.read<uint64_t>();
        const uint64_t n_kv = c.read<uint64_t>();
        for (uint64_t i = 0; i < n_kv; ++i) {
            const std::string k = c.str();
            const MetaType t = (MetaType)c.read<uint32_t>();
            if (k != key || t != MetaType::ARRAY) {
                read_value(c, t);
                continue;
            }
            const MetaType e = (MetaType)c.read<uint32_t>();
            const uint64_t n = c.read<uint64_t>();
            if (e == MetaType::STRING || e == MetaType::ARRAY) return {};
            if (n > (1u << 24)) throw std::runtime_error("GGUF: implausible array length");
            std::vector<double> out;
            out.reserve((size_t)n);
            for (uint64_t j = 0; j < n; ++j) out.push_back(read_value(c, e, 1).num());
            return out;
        }
        return {};
    }
    const uint8_t* tensor_data(const TensorInfo& t) const { return base_ + data_start_ + t.offset; }

private:
    void parse() {
        Cursor c(base_, size_);
        const uint32_t magic = c.read<uint32_t>();
        if (magic != 0x46554747u) throw std::runtime_error("not a GGUF file (bad magic)");
        version_ = c.read<uint32_t>();
        if (version_ != 3)
            throw std::runtime_error("GGUF v" + std::to_string(version_) + ", this reader handles v3");
        const uint64_t n_tensors = c.read<uint64_t>();
        const uint64_t n_kv = c.read<uint64_t>();

        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string key = c.str();
            MetaType t = (MetaType)c.read<uint32_t>();
            meta_.emplace(std::move(key), read_value(c, t));
        }
        tensors_.reserve((size_t)n_tensors);
        // GGUF has no index to arbitrate between two tensors of one name: find() is first-match, so a
        // duplicate would silently win by position.  Refuse the file at open instead, naming both.
        std::set<std::string> names;
        for (uint64_t i = 0; i < n_tensors; ++i) {
            TensorInfo t;
            t.name = c.str();
            if (!names.insert(t.name).second)
                throw std::runtime_error("GGUF: duplicate tensor name '" + t.name + "' in " + path_);
            const uint32_t nd = c.read<uint32_t>();
            if (nd == 0 || nd > 4) throw std::runtime_error("GGUF: bad n_dims for " + t.name);
            t.shape.resize(nd);
            for (uint32_t d = 0; d < nd; ++d) t.shape[d] = c.read<uint64_t>();
            t.type = c.read<uint32_t>();
            t.offset = c.read<uint64_t>();
            tensors_.push_back(std::move(t));
        }
        uint64_t align = 32;
        if (const MetaValue* a = get("general.alignment"))
            if (a->u) align = a->u;
        alignment_ = align;
        data_start_ = (c.pos() + align - 1) / align * align;
        if (data_start_ > size_) {
            // A file with tensors needs its data section.  One without (a split model's metadata-only first
            // shard) may end at its header, before the aligned start - unsloth's UD-Q5_K_XL shard 1 ends 6 bytes
            // short, and llama.cpp's gguf-py reads it.  Nothing is read there; the clamp keeps
            // `file_size() - data_start()` (the payload checks downstream) at 0 instead of wrapping.
            if (n_tensors != 0) throw std::runtime_error("GGUF: data section starts past EOF");
            data_start_ = size_;
        }
        check_tail();
    }

    // The file must end where its tensor data ends.  Malicious GGUFs (the Mir2k campaign, 2026-11) carry a payload
    // after the last tensor, where a reader that follows the offsets never looks, so the bytes there are bounded at
    // open: at most alignment - 1 (the padding that aligns the data's end), else the file is refused.  The end is
    // the largest offset + payload bytes; the tensor at the largest offset must have a known size, or the end
    // cannot be found.  A truncated file (the data ends past EOF) still opens: in_bounds() refuses its tensors.
    void check_tail() {
        const TensorInfo* last = nullptr;
        uint64_t end = 0;
        for (const auto& t : tensors_) {
            if (!last || t.offset > last->offset) last = &t;
            const uint64_t bytes = tensor_payload_bytes(t);
            end = (std::max)(end, bytes > (std::numeric_limits<uint64_t>::max)() - t.offset
                                      ? (std::numeric_limits<uint64_t>::max)() : t.offset + bytes);
        }
        if (last && tensor_payload_bytes(*last) == 0)
            throw std::runtime_error("GGUF: " + path_ + ": the size of its last tensor " + last->name + " (type " +
                                     std::to_string(last->type) + " " + last->type_name() +
                                     ") is unknown, so the end of its data cannot be checked");
        const uint64_t payload = size_ - data_start_;
        if (end <= payload && payload - end >= alignment_)
            throw std::runtime_error("GGUF: " + path_ + " has " + std::to_string(payload - end) +
                                     " bytes after its tensor data (which ends at byte " +
                                     std::to_string(data_start_ + end) + " of " + std::to_string(size_) +
                                     "); at most " + std::to_string(alignment_ - 1) +
                                     " bytes of alignment padding may follow it, so the file is refused");
        data_end_ = data_start_ + (std::min)(end, payload);
    }

    std::string path_;
    const uint8_t* base_ = nullptr;
    uint64_t size_ = 0, data_start_ = 0, data_end_ = 0, alignment_ = 32;
    uint32_t version_ = 0;
    platform::MappedFile file_;
    std::vector<TensorInfo> tensors_;
    std::map<std::string, MetaValue> meta_;
};

// ---- architecture guard (P1.S2). Refuses non-qwen4exp models and checks the required metadata keys;
// exact geometry validation (e.g. Flash-Next 2560/48L vs Qwen4-35B-A3B 2048/40L) lives in geometry_from_spec.
struct Qwen4ExpGuard {
    uint32_t block_count = 0, hidden = 0, experts = 0, experts_used = 0, head_count = 0,
             head_count_kv = 2;   // 0 = presence-only (or validated against the supported qwen4exp shapes)
};

inline std::string check_architecture(const GgufFile& g, const Qwen4ExpGuard& want = {}) {
    const MetaValue* arch = g.get("general.architecture");
    if (!arch) return "missing general.architecture";
    if (arch->s != "qwen4exp") return "architecture is '" + arch->s + "', this engine requires 'qwen4exp'";
    struct Req {
        const char* key;
        uint64_t want;
    };
    const Req reqs[] = {
        {"qwen4exp.block_count", want.block_count},
        {"qwen4exp.embedding_length", want.hidden},
        {"qwen4exp.expert_count", want.experts},
        {"qwen4exp.expert_used_count", want.experts_used},
        {"qwen4exp.attention.head_count", want.head_count},
        {"qwen4exp.attention.head_count_kv", want.head_count_kv},
    };
    for (const auto& r : reqs) {
        const MetaValue* v = g.get(r.key);
        if (!v) return std::string("missing ") + r.key;
        if (r.want && v->u != r.want)
            return std::string(r.key) + " = " + std::to_string(v->u) + ", expected " + std::to_string(r.want);
    }
    if (!want.hidden) {
        const uint64_t h = g.get("qwen4exp.embedding_length")->u;
        if (h != 2560 && h != 2048)
            return "qwen4exp.embedding_length = " + std::to_string(h) + ", expected 2560 or 2048";
    }
    return {}; // empty == ok
}

// The shards of one model (strata::gguf_split_paths), opened together; tensors are looked up across all of them.
// From eddoursul/Strata 8029fa9, with the split-key validation of #255 (gopinath87607) made a property of the
// model rather than of one loader: a split GGUF carries the model's metadata (general.architecture and the
// qwen4exp keys) in its FIRST shard only, and the later shards just declare split.count / split.no /
// split.tensors.count.  Unsloth's UD-Q4_K_XL is the extreme case: shard 1 holds the metadata and no tensor at
// all, and output.weight, token_embd.weight and the PLE table live in shard 2.  So the architecture is checked
// on `meta()` and a tensor is read from the shard that holds it.
//
// Refused at construction: a later shard whose split keys disagree with shard 1's (another model's shard, or a
// shard renamed into the family), a split model whose tensor directories do not add up to split.tensors.count,
// and a tensor name present in two shards (GGUF has no index to say which one is meant).
class GgufModel {
public:
    explicit GgufModel(const std::vector<std::string>& paths) {
        if (paths.empty()) throw std::runtime_error("GGUF: a model needs at least one shard");
        for (const auto& p : paths) shards_.push_back(std::make_unique<GgufFile>(p));
        validate_split();
        for (size_t i = 0; i < shards_.size(); ++i)
            for (const auto& t : shards_[i]->tensors()) {
                const auto ins = index_.emplace(t.name, std::make_pair(i, &t));
                if (!ins.second)
                    throw std::runtime_error("GGUF: tensor " + t.name + " is in two shards (" +
                                             shards_[ins.first->second.first]->path() + " and " +
                                             shards_[i]->path() + ")");
            }
    }
    /// Opens every shard of the model that `any_shard` belongs to (throws when one is missing).
    static GgufModel open(const std::string& any_shard) { return GgufModel(gguf_split_paths(any_shard)); }

    size_t size() const { return shards_.size(); }
    const GgufFile& shard(size_t i) const { return *shards_[i]; }
    /// The metadata shard: general.architecture and the model's keys.
    const GgufFile& meta() const { return *shards_[0]; }
    /// The tensor named `name` (its shard index in `*shard`), or nullptr.
    const TensorInfo* find(const std::string& name, size_t* shard = nullptr) const {
        const auto it = index_.find(name);
        if (it == index_.end()) return nullptr;
        if (shard) *shard = it->second.first;
        return it->second.second;
    }
    /// Whether `t` (a tensor of shard `s`) has a known byte count that lies inside its file.
    bool in_bounds(const TensorInfo& t, size_t s) const {
        const GgufFile& g = *shards_[s];
        const uint64_t bytes = tensor_payload_bytes(t);
        const uint64_t payload = g.file_size() - g.data_start();
        return bytes != 0 && t.offset <= payload && bytes <= payload - t.offset;
    }

private:
    void validate_split() const {
        const size_t n = shards_.size();
        const MetaValue* count0 = shards_[0]->get("split.count");
        if (n == 1) {
            if (count0 && count0->u > 1)
                throw std::runtime_error("GGUF: " + shards_[0]->path() + " is shard 1 of " + std::to_string(count0->u) +
                                         ", but it was opened as a whole model");
            return;
        }
        if (!shards_[0]->get("general.architecture"))
            throw std::runtime_error("GGUF: " + shards_[0]->path() + " has no general.architecture; the first shard "
                                     "of a split model carries the metadata");
        const MetaValue* total = shards_[0]->get("split.tensors.count");
        uint64_t tensors = 0;
        for (size_t i = 0; i < n; ++i) {
            const GgufFile& g = *shards_[i];
            const MetaValue* count = g.get("split.count");
            const MetaValue* no = g.get("split.no");
            const MetaValue* tc = g.get("split.tensors.count");
            if (!count || !no || count->u != n || no->u != i || (total && (!tc || tc->u != total->u)))
                throw std::runtime_error("GGUF: " + g.path() + " does not declare itself shard " + std::to_string(i + 1) +
                                         " of " + std::to_string(n) + " of this model (split.count / split.no / "
                                         "split.tensors.count)");
            tensors += g.tensors().size();
        }
        if (total && tensors != total->u)
            throw std::runtime_error("GGUF: the " + std::to_string(n) + " shards hold " + std::to_string(tensors) +
                                     " tensors, but split.tensors.count is " + std::to_string(total->u));
    }

    std::vector<std::unique_ptr<GgufFile>> shards_;
    std::map<std::string, std::pair<size_t, const TensorInfo*>> index_;
};

} // namespace strata
