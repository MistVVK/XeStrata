// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/artifact/safetensors_dir.hpp - a model as a folder of safetensors shards, read in place: every
// `*.safetensors` file directly in the folder (not its subfolders: ERNIE 5.5's `flashindexer/` stays out), each
// header parsed once (image/safetensors.hpp's reader), each file mapped read-only (platform/mapped_file.hpp) when one
// of its tensors is first asked for.  A tensor is its dtype, its shape and a pointer into the mapping: nothing is
// copied, so the routed experts' bytes are read from the files through the OS file cache, as FileExpertSource reads a
// GGUF's in place.
//
// The block-quantized pairs are found by name: a weight `X` and its scale `X_scale_inv`, which covers both the usual
// `X.weight` / `X.weight_scale_inv` and ERNIE's `linear_o_group_proj` / `linear_o_group_proj_scale_inv`.
#pragma once

#include "strata/image/safetensors.hpp"
#include "strata/platform/mapped_file.hpp"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <stdexcept>
#include <initializer_list>
#include <string>
#include <string_view>
#include <vector>

namespace strata::artifact {

/// The parts joined (a message built inside a loop, one buffer).
inline std::string safetensors_msg(std::initializer_list<std::string_view> parts) {
    std::string s;
    for (std::string_view p : parts) s += p;
    return s;
}

/// Bytes an element of a safetensors dtype takes, or 0 for one this reader does not know.
inline int safetensors_dtype_bytes(const std::string& d) {
    if (d == "F32" || d == "I32" || d == "U32") return 4;
    if (d == "BF16" || d == "F16" || d == "I16" || d == "U16") return 2;
    if (d == "I8" || d == "U8" || d == "F8_E4M3" || d == "F8_E5M2" || d == "F8_E8M0" || d == "BOOL") return 1;
    if (d == "F64" || d == "I64" || d == "U64") return 8;
    return 0;
}

struct TensorView {
    std::string name, dtype, file;
    std::vector<int64_t> shape;
    const uint8_t* data = nullptr;
    uint64_t bytes = 0;
    uint64_t file_offset = 0;   ///< where the bytes start in `file`
    size_t shard_index = 0;     ///< index in SafeTensorsDir's sorted shard list
    int64_t dim(size_t i) const { return i < shape.size() ? shape[i] : 1; }
    int64_t elements() const {
        int64_t n = 1;
        for (int64_t d : shape) n *= d;
        return n;
    }
};

class SafeTensorsDir {
public:
    explicit SafeTensorsDir(const std::string& dir) : dir_(dir) {
        std::vector<std::string> files;
        for (const auto& e : std::filesystem::directory_iterator(dir))
            if (e.is_regular_file() && e.path().extension() == ".safetensors") files.push_back(e.path().string());
        if (files.empty()) throw std::runtime_error(dir + ": no .safetensors files");
        std::sort(files.begin(), files.end());
        for (const std::string& f : files) {
            const size_t s = shards_.size();
            shards_.push_back(Shard{f, std::make_unique<image::SafeTensors>(f), nullptr});
            for (const auto& [name, t] : shards_[s].header->tensors()) {
                if (!where_.emplace(name, s).second)
                    throw std::runtime_error(safetensors_msg({f, ": ", name, " is in two shards"}));
                const int eb = safetensors_dtype_bytes(t.dtype);
                if (eb == 0) throw std::runtime_error(safetensors_msg({f, ": ", name, ": dtype ", t.dtype}));
                if (t.end < t.begin || t.end - t.begin != (uint64_t) t.elements() * (uint64_t) eb)
                    throw std::runtime_error(
                        safetensors_msg({f, ": ", name, ": data_offsets do not match its shape and dtype"}));
            }
        }
    }

    const std::string& dir() const { return dir_; }
    bool has(const std::string& name) const { return where_.count(name) != 0; }
    size_t size() const { return where_.size(); }
    /// Sorted paths of all shards in this directory (for direct unbuffered shard I/O).
    std::vector<std::string> shard_paths() const {
        std::vector<std::string> p;
        p.reserve(shards_.size());
        for (const auto& s : shards_) p.push_back(s.path);
        return p;
    }
    /// Every tensor's name, sorted.
    std::vector<std::string> names() const {
        std::vector<std::string> v;
        v.reserve(where_.size());
        for (const auto& [n, s] : where_) v.push_back(n);
        return v;
    }

    /// The tensor `name`, its bytes mapped; throws when it is missing or outside its file.
    TensorView view(const std::string& name) {
        auto it = where_.find(name);
        if (it == where_.end()) throw std::runtime_error(dir_ + ": no tensor " + name);
        Shard& s = shards_[it->second];
        if (!s.map) s.map = std::make_unique<platform::MappedFile>(s.path);
        const image::SafeTensor& t = *s.header->find(name);
        const uint64_t off = s.header->data_base() + t.begin;
        if (off > s.map->size() || t.end - t.begin > s.map->size() - off)
            throw std::runtime_error(s.path + ": " + name + ": outside the file");
        TensorView v;
        v.name = name;
        v.dtype = t.dtype;
        v.file = s.path;
        v.shape = t.shape;
        v.data = s.map->data() + off;
        v.bytes = t.end - t.begin;
        v.file_offset = off;
        v.shard_index = it->second;
        return v;
    }

    /// Hints the OS to prefetch a tensor's mapped pages from disk (MappedFile::prefetch).
    void prefetch(const TensorView& v) const {
        if (v.shard_index < shards_.size() && shards_[v.shard_index].map)
            shards_[v.shard_index].map->prefetch(v.file_offset, v.bytes);
    }

    /// Drops a tensor's mapped pages from the OS page cache (MappedFile::drop_cache).
    void drop_cache(const TensorView& v) const {
        if (v.shard_index < shards_.size() && shards_[v.shard_index].map)
            shards_[v.shard_index].map->drop_cache(v.file_offset, v.bytes);
    }

    /// `name` with the dtype and shape the caller expects (an empty `shape` checks only the dtype).
    TensorView view(const std::string& name, const std::string& dtype, const std::vector<int64_t>& shape = {}) {
        TensorView v = view(name);
        if (v.dtype != dtype || (!shape.empty() && v.shape != shape))
            throw std::runtime_error(dir_ + ": " + name + ": " + v.dtype + " " + shape_str(v.shape) + ", expected " +
                                     dtype + " " + shape_str(shape));
        return v;
    }

    /// The scale of a block-quantized weight `name` (`name` + "_scale_inv").
    static std::string scale_name(const std::string& name) { return name + "_scale_inv"; }

    static std::string shape_str(const std::vector<int64_t>& s) {
        std::string o = "[";
        for (size_t i = 0; i < s.size(); ++i) o += (i ? ", " : "") + std::to_string(s[i]);
        return o + "]";
    }

private:
    struct Shard {
        std::string path;
        std::unique_ptr<image::SafeTensors> header;
        std::unique_ptr<platform::MappedFile> map;
    };
    std::string dir_;
    std::vector<Shard> shards_;
    std::map<std::string, size_t> where_;
};

}  // namespace strata::artifact
