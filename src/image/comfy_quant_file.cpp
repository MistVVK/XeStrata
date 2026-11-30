// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/image/comfy_quant_file.cpp - see include/strata/image/comfy_quant_file.hpp.
#include "strata/image/comfy_quant_file.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <stdexcept>

namespace strata::image {

bool ComfyQuantFile::low_first_default_ = true;

namespace {

int64_t json_int(const std::string& j, const char* key) {
    const std::string k = std::string("\"") + key + "\"";
    const size_t p = j.find(k);
    if (p == std::string::npos) return -1;
    size_t i = j.find(':', p + k.size());
    if (i == std::string::npos) return -1;
    ++i;
    while (i < j.size() && (j[i] == ' ' || j[i] == '\t')) ++i;
    const size_t b = i;
    while (i < j.size() && ((j[i] >= '0' && j[i] <= '9') || j[i] == '-')) ++i;
    if (i == b) return -1;
    return std::stoll(j.substr(b, i - b));
}

std::string json_str(const std::string& j, const char* key) {
    const std::string k = std::string("\"") + key + "\"";
    const size_t p = j.find(k);
    if (p == std::string::npos) return {};
    size_t i = j.find(':', p + k.size());
    if (i == std::string::npos) return {};
    ++i;
    while (i < j.size() && (j[i] == ' ' || j[i] == '\t')) ++i;
    if (i >= j.size() || j[i] != '"') return {};
    const size_t b = ++i;
    while (i < j.size() && j[i] != '"') ++i;
    return j.substr(b, i - b);
}

std::string weight_prefix(const std::string& name) {
    if (name.size() > 7 && name.compare(name.size() - 7, 7, ".weight") == 0) return name.substr(0, name.size() - 7);
    return name;
}

const uint8_t* checked(const SafeTensors& s, const platform::MappedFile& f, const SafeTensor& t, uint64_t bytes,
                       const std::string& path, const std::string& name) {
    if (t.end < t.begin || bytes > t.end - t.begin)
        throw std::runtime_error(path + ": " + name + ": its shape does not match its bytes");
    const uint64_t at = s.data_base() + t.begin;
    if (at + bytes > f.size()) throw std::runtime_error(path + ": " + name + ": data_offsets past the file's end");
    return f.data() + at;
}

uint64_t element_bytes(const std::string& dtype) {
    if (dtype == "F32" || dtype == "I32" || dtype == "U32") return 4;
    if (dtype == "BF16" || dtype == "F16") return 2;
    if (dtype == "I8" || dtype == "U8" || dtype == "BOOL") return 1;
    if (dtype == "I64" || dtype == "U64") return 8;
    return 0;
}

bool ends_with_comfy_quant(const std::string& key) {
    return key.size() > 12 && key.compare(key.size() - 12, 12, ".comfy_quant") == 0;
}

}  // namespace

bool parse_comfy_quant_json(const std::string& json, ComfyQuantInfo& info, std::string& err) {
    info = ComfyQuantInfo{};
    info.raw_format = json_str(json, "format");
    const int64_t convrot_group = json_int(json, "convrot_groupsize");
    const bool convrot = json.find("\"convrot\": true") != std::string::npos ||
                         json.find("\"convrot\":true") != std::string::npos ||
                         (info.raw_format == "asym_w4a8_int8" && convrot_group > 0);
    if (info.raw_format == "int8_tensorwise") {
        info.format = ComfyQuantFormat::int8_rotated;
        info.rotate = convrot ? std::max<int64_t>(convrot_group, 1) : 0;
        return true;
    }
    if (info.raw_format == "asym_w4a8_int8") {
        info.format = ComfyQuantFormat::w4a8;
        const int64_t gs = json_int(json, "group_size");
        info.group = gs > 0 ? gs : 16;
        info.rotate = convrot ? std::max<int64_t>(convrot_group, 1) : 0;
        return true;
    }
    err = "comfy_quant format \"" + info.raw_format + "\" is not one this reader knows";
    return false;
}

bool ComfyQuantFile::file_has_comfy_quant(const std::string& path) {
    try {
        const SafeTensors headers(path);
        for (const auto& kv : headers.tensors())
            if (ends_with_comfy_quant(kv.first)) return true;
        return false;
    } catch (const std::exception&) {
        return false;
    }
}

bool ComfyQuantFile::open(const std::string& path, std::string& err, bool header_only) {
    path_ = path;
    try {
        st_ = std::make_unique<SafeTensors>(path);
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    try {
        file_ = std::make_unique<platform::MappedFile>(path);
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    if (!header_only) {
        const uint64_t base = st_->data_base();
        for (const auto& kv : st_->tensors()) {
            const SafeTensor& t = kv.second;
            if (t.end < t.begin || base > file_->size() || t.end > file_->size() - base) {
                err = path + ": " + kv.first + ": data_offsets outside the file";
                return false;
            }
        }
    }
    return true;
}

const std::string& ComfyQuantFile::meta(const std::string& key) const {
    static const std::string none;
    const auto it = st_->metadata().find(key);
    return it == st_->metadata().end() ? none : it->second;
}

bool ComfyQuantFile::has_comfy_quant() const {
    for (const auto& kv : st_->tensors())
        if (ends_with_comfy_quant(kv.first)) return true;
    return false;
}

bool ComfyQuantFile::has_matrix_quant(const std::string& name) const {
    return st_->find(weight_prefix(name) + ".comfy_quant") != nullptr;
}

bool ComfyQuantFile::matrix(const std::string& name, ComfyQuantMatrix& m, std::string& err) const {
    const SafeTensor* t = st_->find(name);
    if (t == nullptr) {
        err = path_ + ": no tensor " + name;
        return false;
    }
    const std::string prefix = weight_prefix(name);
    const SafeTensor* q = st_->find(prefix + ".comfy_quant");
    if (q == nullptr) {
        err = path_ + ": " + name + ": no comfy_quant (not a quantized matrix)";
        return false;
    }
    if (q->dtype != "U8") {
        err = path_ + ": " + prefix + ".comfy_quant: dtype " + q->dtype + ", not the U8 JSON";
        return false;
    }
    std::string json;
    try {
        const uint8_t* p = checked(*st_, *file_, *q, static_cast<uint64_t>(q->elements()), path_,
                                   prefix + ".comfy_quant");
        json.assign(reinterpret_cast<const char*>(p), static_cast<size_t>(q->elements()));
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    ComfyQuantInfo info;
    if (!parse_comfy_quant_json(json, info, err)) {
        err = path_ + ": " + name + ": " + err;
        return false;
    }
    if (t->shape.size() < 2 || t->shape.size() > 3) {
        err = path_ + ": " + name + ": " + std::to_string(t->shape.size()) + " dimensions";
        return false;
    }
    ComfyQuantMatrix out;
    out.name = name;
    out.quant = info.format;
    out.rotate = info.rotate;
    out.experts = t->shape.size() == 3 ? t->shape[0] : 1;
    out.n = t->shape[t->shape.size() - 2];
    const int64_t stored_k = t->shape.back();
    try {
        if (info.format == ComfyQuantFormat::int8_rotated) {
            out.k = stored_k;
            const SafeTensor* s = st_->find(prefix + ".weight_scale");
            if (s == nullptr) {
                err = path_ + ": " + name + ": no weight_scale";
                return false;
            }
            out.row_scale = reinterpret_cast<const float*>(
                checked(*st_, *file_, *s, static_cast<uint64_t>(out.experts) * static_cast<uint64_t>(out.n) * 4u,
                        path_, prefix + ".weight_scale"));
        } else if (info.format == ComfyQuantFormat::w4a8) {
            out.k = 2 * stored_k;
            out.group = info.group;
            const SafeTensor* sr = st_->find(prefix + ".weight_s_rel");
            const SafeTensor* sc = st_->find(prefix + ".weight_s_channel");
            const SafeTensor* cb = st_->find(prefix + ".weight_codebook");
            if (sr == nullptr || sc == nullptr || cb == nullptr) {
                err = path_ + ": " + name + ": no weight_s_rel, weight_s_channel or weight_codebook";
                return false;
            }
            const uint64_t rows = static_cast<uint64_t>(out.experts) * static_cast<uint64_t>(out.n);
            out.s_rel = checked(*st_, *file_, *sr, rows * static_cast<uint64_t>(out.k / out.group), path_,
                                prefix + ".weight_s_rel");
            out.s_channel = reinterpret_cast<const float*>(
                checked(*st_, *file_, *sc, rows * 4u, path_, prefix + ".weight_s_channel"));
            if (cb->shape.empty() || cb->shape.back() != 16 || cb->elements() < out.experts * 16) {
                err = path_ + ": " + prefix + ".weight_codebook: " + std::to_string(cb->elements()) +
                      " values, not [" + std::to_string(out.experts) + "][16]";
                return false;
            }
            out.codebook_rows = cb->elements() / 16;
            out.codebook = reinterpret_cast<const float*>(
                checked(*st_, *file_, *cb, static_cast<uint64_t>(out.codebook_rows) * 16u * 4u, path_,
                        prefix + ".weight_codebook"));
            if (out.k % out.group != 0 || (out.rotate != 0 && out.k % out.rotate != 0)) {
                err = path_ + ": " + name + ": K " + std::to_string(out.k) + " is not a multiple of its groups";
                return false;
            }
        }
        const uint64_t want = out.weight_bytes();
        out.weight = reinterpret_cast<const int8_t*>(checked(*st_, *file_, *t, want, path_, name));
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    m = out;
    return true;
}

float ComfyQuantFile::fp8_e4m3(uint8_t b) {
    const int s = b >> 7, e = (b >> 3) & 0xF, m = b & 0x7;
    float v;
    if (e == 0) {
        v = static_cast<float>(m) * (1.0f / 8.0f) * 0x1p-6f;
    } else if (e == 15) {
        v = m == 7 ? std::nanf("") : (1.0f + static_cast<float>(m) / 8.0f) * 0x1p8f;
    } else {
        v = (1.0f + static_cast<float>(m) / 8.0f) * std::ldexp(1.0f, e - 7);
    }
    return s ? -v : v;
}

bool ComfyQuantFile::raw(const std::string& name, const uint8_t*& out, uint64_t& bytes, std::string& err) const {
    const SafeTensor* t = st_->find(name);
    if (t == nullptr) {
        err = path_ + ": no tensor " + name;
        return false;
    }
    const uint64_t es = element_bytes(t->dtype);
    if (es == 0) {
        err = path_ + ": " + name + ": dtype " + t->dtype + " has no size here";
        return false;
    }
    try {
        out = checked(*st_, *file_, *t, es * static_cast<uint64_t>(t->elements()), path_, name);
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    bytes = es * static_cast<uint64_t>(t->elements());
    return true;
}

bool ComfyQuantFile::bf16(const std::string& name, float* out) const {
    const SafeTensor* t = st_->find(name);
    if (t == nullptr) throw std::runtime_error(path_ + ": no tensor " + name);
    if (t->dtype != "BF16") throw std::runtime_error(path_ + ": " + name + ": dtype " + t->dtype + ", not BF16");
    const uint64_t bytes = static_cast<uint64_t>(t->elements()) * 2u;
    const uint8_t* p = checked(*st_, *file_, *t, bytes, path_, name);
    for (int64_t i = 0; i < t->elements(); ++i) {
        const uint32_t bits = static_cast<uint32_t>(p[static_cast<size_t>(2 * i)]) |
                              (static_cast<uint32_t>(p[static_cast<size_t>(2 * i + 1)]) << 8);
        const uint32_t wide = bits << 16;
        float v;
        std::memcpy(&v, &wide, sizeof v);
        out[i] = v;
    }
    return true;
}

bool ComfyQuantFile::f32(const std::string& name, float* out) const {
    const SafeTensor* t = st_->find(name);
    if (t == nullptr) throw std::runtime_error(path_ + ": no tensor " + name);
    if (t->dtype != "F32") throw std::runtime_error(path_ + ": " + name + ": dtype " + t->dtype + ", not F32");
    const uint64_t bytes = static_cast<uint64_t>(t->elements()) * 4u;
    const uint8_t* p = checked(*st_, *file_, *t, bytes, path_, name);
    std::memcpy(out, p, static_cast<size_t>(bytes));
    return true;
}

void ComfyQuantFile::rows(const ComfyQuantMatrix& m, int64_t e, int64_t r0, int64_t r1, float* out,
                          bool low_first) const {
    if (e < 0 || e >= m.experts || r0 < 0 || r1 > m.n || r0 > r1)
        throw std::runtime_error("ComfyQuantFile::rows: range");
    const int64_t row_bytes = m.quant == ComfyQuantFormat::w4a8 ? m.k / 2 : m.k;
    for (int64_t r = r0; r < r1; ++r) {
        const uint64_t flat = static_cast<uint64_t>(e) * static_cast<uint64_t>(m.n) + static_cast<uint64_t>(r);
        const uint8_t* w = reinterpret_cast<const uint8_t*>(m.weight) + flat * static_cast<uint64_t>(row_bytes);
        float* dst = out + (r - r0) * m.k;
        if (m.quant == ComfyQuantFormat::int8_rotated) {
            const float s = m.row_scale[flat];
            for (int64_t j = 0; j < m.k; ++j) dst[j] = static_cast<float>(static_cast<int8_t>(w[j])) * s;
        } else if (m.quant == ComfyQuantFormat::w4a8) {
            const float sc = m.s_channel[flat];
            const uint8_t* sr = m.s_rel + flat * static_cast<uint64_t>(m.k / m.group);
            const float* cb = m.codebook + (m.codebook_rows > 1 ? static_cast<uint64_t>(e) * 16u : 0u);
            for (int64_t j = 0; j < m.k; ++j) {
                const uint8_t byte = w[j / 2];
                const bool even = (j & 1) == 0;
                const int code = (even == low_first) ? (byte & 0xF) : (byte >> 4);
                dst[j] = cb[code] * fp8_e4m3(sr[j / m.group]) * sc;
            }
        }
    }
}

}  // namespace strata::image
