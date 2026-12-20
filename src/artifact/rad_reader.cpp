// SPDX-FileCopyrightText: 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND Apache-2.0
// XeStrata adapted radiance's reader to validate mapped data and parse numeric strings in metadata.
// src/artifact/rad_reader.cpp - model-agnostic .rad v2 container reader (see include/strata/artifact/rad_reader.hpp).

#include "strata/artifact/rad_reader.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>

namespace strata::rad {
namespace {

struct DtRow {
    uint32_t dt;
    const char* name;
    int bits;
};

constexpr DtRow kDtTable[] = {
    {kRadF32, "f32", 32},
    {kRadF16, "f16", 16},
    {kRadBf16, "bf16", 16},
    {kRadF8E4m3, "fp8_e4m3", 8},
    {kRadF8E5m2, "fp8_e5m2", 8},
    {kRadI8, "i8", 8},
    {kRadU8, "u8", 8},
    {kRadI16, "i16", 16},
    {kRadI32, "i32", 32},
    {kRadI64, "i64", 64},
    {kRadU32, "u32", 32},
    {kRadBool, "bool", 8},
    {kRadI4, "i4", 4},
    {kRadI2, "i2", 2},
    {kRadFp4E2m1, "fp4_e2m1", 4},
    {kRadU4, "u4", 4},
    {kRadU2, "u2", 2},
    {kRadE8m0, "e8m0", 8},
    {kRadU1, "u1", 1},
    {kRadI3, "i3", 3},
    {kRadU3, "u3", 3},
    {kRadI5, "i5", 5},
    {kRadU5, "u5", 5},
    {kRadI6, "i6", 6},
    {kRadU6, "u6", 6},
    {kRadI7, "i7", 7},
    {kRadU7, "u7", 7},
    {kRadU9, "u9", 9},
    {kRadU10, "u10", 10},
    {kRadU11, "u11", 11},
    {kRadU12, "u12", 12},
    {kRadFp6E2m3, "fp6_e2m3", 6},
    {kRadFp6E3m2, "fp6_e3m2", 6},
    {kRadU16, "u16", 16},
    {kRadI4r, "i4r", 8},
    {kRadI6r, "i6r", 8},
};

bool mul_i64_checked(int64_t a, int64_t b, int64_t& out) noexcept {
    if (a == 0 || b == 0) {
        out = 0;
        return true;
    }
    if (a < 0 || b < 0) return false;
    if (a > std::numeric_limits<int64_t>::max() / b) return false;
    out = a * b;
    return true;
}

bool add_i64_checked(int64_t a, int64_t b, int64_t& out) noexcept {
    if (a < 0 || b < 0) return false;
    if (a > std::numeric_limits<int64_t>::max() - b) return false;
    out = a + b;
    return true;
}

std::string_view bounded_cstr(const char* p, size_t cap) noexcept {
    size_t n = 0;
    while (n < cap && p[n] != '\0') ++n;
    return std::string_view(p, n);
}

bool parse_positive_int(std::string_view s, int& out) noexcept {
    if (s.empty()) return false;
    int64_t v = 0;
    for (char c : s) {
        if (c < '0' || c > '9') return false;
        v = v * 10 + (c - '0');
        if (v > std::numeric_limits<int>::max()) return false;
    }
    if (v <= 0) return false;
    out = static_cast<int>(v);
    return true;
}

bool role_in_chain(std::string_view role, std::string_view base) noexcept {
    if (role == base) return true;
    if (role.size() <= base.size() + 1 || role.substr(0, base.size()) != base || role[base.size()] != '.')
        return false;
    int lv = 0;
    return parse_positive_int(role.substr(base.size() + 1), lv);
}

int find_level(const RadEncoding& e, std::string_view base, int level) noexcept {
    if (level == 0) return rad_enc_find(e, base);
    char buf[kRadEncStr];
    const int n = std::snprintf(buf, sizeof(buf), "%.*s.%d", static_cast<int>(base.size()), base.data(), level);
    if (n <= 0 || static_cast<size_t>(n) >= sizeof(buf)) return -1;
    return rad_enc_find(e, std::string_view(buf, static_cast<size_t>(n)));
}

int64_t givens_parts(const RadEncoding& e) noexcept {
    const int idx = rad_enc_find(e, "t.part");
    if (idx < 0) return 1;
    const RadEncPlane& p = e.plane[idx];
    return (p.kind == kRadPlaneTable && p.extent[0] == 1 && p.extent[1] >= 1) ? p.extent[1] : 0;
}

std::string shape_str(const RadEncPlane& p) {
    char buf[64];
    if (p.kind == kRadPlaneTable) {
        std::snprintf(buf, sizeof(buf), "{%lldx%lld}", static_cast<long long>(p.extent[0]),
                      static_cast<long long>(p.extent[1]));
        return buf;
    }
    char r[24], c[24];
    if (p.block[0] > 0) std::snprintf(r, sizeof(r), "%lld", static_cast<long long>(p.block[0]));
    else std::snprintf(r, sizeof(r), "*");
    if (p.block[1] > 0) std::snprintf(c, sizeof(c), "%lld", static_cast<long long>(p.block[1]));
    else std::snprintf(c, sizeof(c), "*");
    std::snprintf(buf, sizeof(buf), "[%sx%s]", r, c);
    return buf;
}

bool is_simple_affine(const RadEncoding& e) noexcept {
    if (!rad_enc_is(e, "affine") || e.n_planes < 2 || e.plane[0].block[1] != 1) return false;
    for (int i = 1; i < e.n_planes; ++i) {
        const std::string_view r = bounded_cstr(e.plane[i].role, kRadEncStr);
        if (!role_in_chain(r, "scale") && r != "zero" && r.substr(0, 2) != "t.") return false;
    }
    int lv = 0;
    for (int i = 1; i < e.n_planes; ++i) {
        const std::string_view r = bounded_cstr(e.plane[i].role, kRadEncStr);
        if (!role_in_chain(r, "scale")) continue;
        if (find_level(e, "scale", lv++) != i) return false;
    }
    return lv > 0;
}

uint64_t align_up_u64(uint64_t n, uint64_t a) noexcept { return (n + a - 1u) / a * a; }

}  // namespace

int rad_dtype_bits(uint32_t dtype) noexcept {
    for (const auto& row : kDtTable) {
        if (row.dt == dtype) return row.bits;
    }
    return 0;
}

const char* rad_dtype_name(uint32_t dtype) noexcept {
    for (const auto& row : kDtTable) {
        if (row.dt == dtype) return row.name;
    }
    return dtype >= kRadDtPluginBase ? "plugin-private" : "invalid";
}

int64_t rad_dtype_bytes(uint32_t dtype, int64_t n) noexcept {
    const int bits = rad_dtype_bits(dtype);
    if (bits <= 0 || n < 0) return 0;
    int64_t total_bits = 0, plus7 = 0;
    if (!mul_i64_checked(static_cast<int64_t>(bits), n, total_bits)) return 0;
    if (!add_i64_checked(total_bits, 7, plus7)) return 0;
    return plus7 / 8;
}

bool rad_enc_is(const RadEncoding& e, std::string_view scheme) noexcept {
    return bounded_cstr(e.scheme, kRadEncStr) == scheme;
}

int rad_enc_find(const RadEncoding& e, std::string_view role) noexcept {
    for (int i = 0; i < e.n_planes && i < kRadEncMaxPlanes; ++i) {
        if (bounded_cstr(e.plane[i].role, kRadEncStr) == role) return i;
    }
    return -1;
}

const RadEncPlane* rad_enc_plane(const RadEncoding& e, std::string_view role) noexcept {
    const int idx = rad_enc_find(e, role);
    return idx < 0 ? nullptr : &e.plane[idx];
}

int64_t rad_enc_fwht(const RadEncoding& e) noexcept {
    const std::string_view t = bounded_cstr(e.transform, kRadEncStr);
    if (t.size() < 4 || t.substr(0, 4) != "fwht") return 0;
    const std::string_view rest = t.substr(4);
    if (rest.empty()) return -1;
    int64_t n = 0;
    for (char c : rest) {
        if (c < '0' || c > '9') return -1;
        n = n * 10 + (c - '0');
        if (n > (1ll << 30)) return -1;
    }
    if (n < 2 || (n & (n - 1)) != 0) return -1;
    return n;
}

void rad_enc_view(uint32_t rank, const int64_t* shape, int64_t& rows, int64_t& cols) noexcept {
    if (rank == 0 || !shape) {
        rows = 1;
        cols = 1;
        return;
    }
    int64_t r = 1;
    for (uint32_t i = 0; i + 1u < rank; ++i) r *= shape[i];
    rows = r;
    cols = shape[rank - 1u];
}

void rad_enc_plane_dims(const RadEncPlane& p, int64_t rows, int64_t cols, int64_t& prows, int64_t& pcols) noexcept {
    if (p.kind == kRadPlaneTable) {
        prows = p.extent[0];
        pcols = p.extent[1];
        return;
    }
    prows = p.block[0] > 0 ? (rows + p.block[0] - 1) / p.block[0] : 1;
    pcols = p.block[1] > 0 ? (cols + p.block[1] - 1) / p.block[1] : 1;
}

int64_t rad_enc_plane_bytes(const RadEncPlane& p, int64_t rows, int64_t cols) noexcept {
    int64_t pr = 0, pc = 0;
    rad_enc_plane_dims(p, rows, cols, pr, pc);
    const int64_t rb = rad_dtype_bytes(p.dtype, pc);
    int64_t total = 0;
    if (pr < 0 || rb <= 0 || !mul_i64_checked(pr, rb, total)) return 0;
    return total;
}

bool rad_enc_valid(const RadEncoding& e, ContainerFamily family) noexcept {
    if (e.n_planes < 1 || e.n_planes > kRadEncMaxPlanes) return false;
    if (e.scheme[0] == '\0' || e.scheme[kRadEncStr - 1] != '\0' || e.transform[kRadEncStr - 1] != '\0') return false;
    for (int i = 0; i < e.n_planes; ++i) {
        const RadEncPlane& p = e.plane[i];
        if (p.role[0] == '\0' || p.role[kRadEncStr - 1] != '\0') return false;
        if (rad_dtype_bits(p.dtype) == 0) return false;
        if (p.kind == kRadPlaneTiled) {
            if (p.block[0] < 0 || p.block[1] < 0) return false;
        } else if (p.kind == kRadPlaneTable) {
            if (p.extent[0] < 1 || p.extent[1] < 1) return false;
        } else {
            return false;
        }
        if (rad_enc_find(e, bounded_cstr(p.role, kRadEncStr)) != i) return false;
    }
    if (bounded_cstr(e.plane[0].role, kRadEncStr) != "codes") return false;
    const bool madg_v2_ok = (family == ContainerFamily::MixV2) && rad_enc_is(e, "mix.madg") &&
                            (e.plane[0].block[0] == 2 || e.plane[0].block[0] == 4);
    if (e.plane[0].kind != kRadPlaneTiled || (e.plane[0].block[0] != 1 && !madg_v2_ok)) return false;
    if (rad_enc_is(e, "plain")) {
        return e.n_planes == 1 && e.transform[0] == '\0' && e.plane[0].block[1] == 1;
    }
    if (!rad_enc_is(e, "affine")) {
        return e.plane[0].block[1] >= 1;
    }
    if (e.n_planes == 1 && e.transform[0] == '\0') return false;
    const int64_t v = e.plane[0].block[1];
    const int g = rad_enc_find(e, "grid");
    if (v < 1) return false;
    if (g >= 0) {
        if (e.plane[g].kind != kRadPlaneTable || e.plane[g].extent[1] != v) return false;
    } else if (v != 1) {
        return false;
    }
    const int tab = rad_enc_find(e, "table");
    if (tab >= 0 && (g >= 0 || e.plane[tab].kind != kRadPlaneTable)) return false;

    for (int i = 1; i < e.n_planes; ++i) {
        const RadEncPlane& p = e.plane[i];
        const std::string_view r = bounded_cstr(p.role, kRadEncStr);
        const bool tiled = role_in_chain(r, "scale") || role_in_chain(r, "min") || r == "zero" || r == "signs";
        const bool table = r == "grid" || r == "table" || r.substr(0, 2) == "t.";
        if (!tiled && !table) return false;
        if (tiled && p.kind != kRadPlaneTiled) return false;
        if (table && p.kind != kRadPlaneTable) return false;
    }
    for (int i = 1; i < e.n_planes; ++i) {
        const std::string_view r = bounded_cstr(e.plane[i].role, kRadEncStr);
        std::string_view base;
        if (role_in_chain(r, "scale")) base = "scale";
        else if (role_in_chain(r, "min")) base = "min";
        else continue;
        const size_t dot = r.find('.');
        if (dot == std::string_view::npos) continue;
        int lv = 0;
        if (!parse_positive_int(r.substr(dot + 1), lv)) return false;
        if (find_level(e, base, lv - 1) < 0) return false;
    }
    const int signs = rad_enc_find(e, "signs");
    if (signs >= 0 && (e.plane[signs].dtype != kRadU1 || e.plane[signs].block[0] != 1 || e.plane[signs].block[1] != 1))
        return false;

    const std::string_view t = bounded_cstr(e.transform, kRadEncStr);
    if (t.empty()) return true;
    if (t.size() >= 4 && t.substr(0, 4) == "fwht") return rad_enc_fwht(e) > 0;
    if (t == "perm") return rad_enc_find(e, "t.perm") > 0;
    if (t == "givens") {
        const int ip = rad_enc_find(e, "t.pairs");
        const int ia = rad_enc_find(e, "t.angle");
        const int is = rad_enc_find(e, "t.scale");
        const int64_t np = givens_parts(e);
        if (ip <= 0 || ia <= 0 || np < 1) return false;
        if (e.plane[ip].kind != kRadPlaneTable || e.plane[ia].kind != kRadPlaneTable) return false;
        if (e.plane[ip].extent[0] % np != 0 || e.plane[ia].extent[0] != e.plane[ip].extent[0]) return false;
        if (e.plane[ia].extent[1] * 2 != e.plane[ip].extent[1]) return false;
        if (is > 0 && (e.plane[is].kind != kRadPlaneTable || e.plane[is].extent[0] != np ||
                       e.plane[is].extent[1] != e.plane[ip].extent[1]))
            return false;
        const int id = rad_enc_find(e, "t.dense");
        if (id > 0 && (e.plane[id].kind != kRadPlaneTable || e.plane[id].dtype != kRadF16 ||
                       e.plane[ip].extent[1] % 128 != 0 ||
                       e.plane[id].extent[0] != np * (e.plane[ip].extent[1] / 128) ||
                       e.plane[id].extent[1] != int64_t{128} * 128))
            return false;
        return true;
    }
    return false;
}

std::string rad_enc_format(const RadEncoding& e) {
    if (e.n_planes < 1 || e.n_planes > kRadEncMaxPlanes) return "(none)";
    std::string out;
    if (rad_enc_is(e, "plain") && e.n_planes == 1) {
        out = rad_dtype_name(e.plane[0].dtype);
    } else if (is_simple_affine(e)) {
        out = rad_dtype_name(e.plane[0].dtype);
        for (int i = 1; i < e.n_planes; ++i) {
            if (!role_in_chain(bounded_cstr(e.plane[i].role, kRadEncStr), "scale")) continue;
            out += '*';
            out += rad_dtype_name(e.plane[i].dtype);
            out += shape_str(e.plane[i]);
        }
        const int zi = rad_enc_find(e, "zero");
        if (zi > 0) {
            out += '-';
            out += rad_dtype_name(e.plane[zi].dtype);
            out += shape_str(e.plane[zi]);
        }
    } else {
        out.assign(bounded_cstr(e.scheme, kRadEncStr));
        out += ':';
        for (int i = 0; i < e.n_planes; ++i) {
            if (i > 0) out += ',';
            out.append(bounded_cstr(e.plane[i].role, kRadEncStr));
            out += '=';
            out += rad_dtype_name(e.plane[i].dtype);
            out += shape_str(e.plane[i]);
        }
    }
    const std::string_view tr = bounded_cstr(e.transform, kRadEncStr);
    if (!tr.empty()) {
        out += '/';
        out.append(tr);
    }
    return out;
}

ContainerFamily RadReader::probe_family(const std::string& path) noexcept {
    std::ifstream f(path, std::ios::binary);
    if (!f) return ContainerFamily::Unknown;
    uint32_t head[2] = {};
    f.read(reinterpret_cast<char*>(head), sizeof(head));
    if (f.gcount() != static_cast<std::streamsize>(sizeof(head))) return ContainerFamily::Unknown;
    if (head[0] == kRadMagic && head[1] == kRadFormatVer) return ContainerFamily::RadV2;
    if (head[0] == kMixMagic && head[1] == kMixFormatVer) return ContainerFamily::MixV1;
    if (head[0] == kMixMagic && head[1] == kMixFormatVerV2) return ContainerFamily::MixV2;
    return ContainerFamily::Unknown;
}

bool RadReader::probe(const std::string& path) noexcept {
    return probe_family(path) == ContainerFamily::RadV2;
}

bool RadReader::probe_mix(const std::string& path) noexcept {
    const ContainerFamily f = probe_family(path);
    return f == ContainerFamily::MixV1 || f == ContainerFamily::MixV2;
}

bool RadReader::probe_mix_v2(const std::string& path) noexcept {
    return probe_family(path) == ContainerFamily::MixV2;
}

void RadReader::close() noexcept {
    mapped_.reset();
    base_ = nullptr;
    size_ = 0;
    hdr_ = {};
    family_ = ContainerFamily::Unknown;
    str_bytes_ = 0;
    meta_.clear();
    dir_.clear();
    planes_.clear();
    encs_.clear();
    prof_.clear();
    vocab_ = {};
    aux_vocab_ = {};
    groups_.clear();
    by_name_.clear();
    path_.clear();
}

bool RadReader::open(const std::string& path, std::string& err) {
    close();
    err.clear();
    if (path.empty()) {
        err = "rad_reader: empty path";
        return false;
    }
    try {
        mapped_ = std::make_unique<platform::MappedFile>(path);
    } catch (const std::exception& ex) {
        err = std::string("rad_reader: ") + ex.what();
        return false;
    }
    path_ = path;
    base_ = mapped_->data();
    size_ = mapped_->size();

    if (!validate(err)) {
        close();
        return false;
    }
    if (!index_experts(err)) {
        close();
        return false;
    }

    by_name_.reserve(dir_.size() * 2 + 1);
    for (size_t i = 0; i < dir_.size(); ++i) {
        const std::string_view nm = str(dir_[i].name);
        auto [it, inserted] = by_name_.emplace(nm, i);
        if (!inserted) {
            err = path_ + ": duplicate directory entry '" + std::string(nm) + "'";
            close();
            return false;
        }
    }

    // Advise only the table region into the page cache, not the weight blob.
    const uint64_t tables = hdr_.data_off < size_ ? hdr_.data_off : size_;
    if (tables > 0) mapped_->prefetch(0, tables);
    return true;
}

bool RadReader::validate(std::string& err) {
    if (size_ < sizeof(RadFileHeader)) {
        err = path_ + ": file shorter than .rad header";
        return false;
    }
    std::memcpy(&hdr_, base_, sizeof(hdr_));

    if (hdr_.magic == kRadMagic && hdr_.version == kRadFormatVer) {
        family_ = ContainerFamily::RadV2;
    } else if (hdr_.magic == kMixMagic && hdr_.version == kMixFormatVer) {
        family_ = ContainerFamily::MixV1;
    } else if (hdr_.magic == kMixMagic && hdr_.version == kMixFormatVerV2) {
        family_ = ContainerFamily::MixV2;
    } else if (hdr_.magic != kRadMagic && hdr_.magic != kMixMagic) {
        char buf[160];
        std::snprintf(buf, sizeof(buf), "not a .rad/.mix container (magic 0x%08x, expected 0x%08x or 0x%08x)",
                      hdr_.magic, kRadMagic, kMixMagic);
        err = path_ + ": " + buf;
        return false;
    } else {
        err = path_ + ": unsupported container version " + std::to_string(hdr_.version) + " (expected " +
              (hdr_.magic == kMixMagic ? "1 or 2" : std::to_string(kRadFormatVer)) + ")";
        return false;
    }
    const bool mix = is_mix();
    if (hdr_.file_bytes > size_ || (mix && hdr_.file_bytes != size_)) {
        err = path_ + ": invalid file length (header claims " + std::to_string(hdr_.file_bytes) +
              " bytes, file has " + std::to_string(size_) + ")";
        return false;
    }
    if (mix) {
        for (int r = 0; r < 8; ++r) {
            if (hdr_.reserved[r] != 0) {
                err = path_ + ": MIX header reserved[" + std::to_string(r) + "] must be zero";
                return false;
            }
        }
    }

    auto span_ok = [&](uint64_t off, uint64_t bytes) -> bool {
        return bytes == 0 ? off <= size_ : (off <= size_ && bytes <= size_ - off);
    };
    auto span_n = [&](uint64_t off, uint64_t count, uint64_t elem) -> bool {
        if (count == 0) return off <= size_;
        return off <= size_ && count <= (size_ - off) / elem;
    };
    auto check_align = [&](uint64_t off, uint64_t count, size_t align, const char* what) -> bool {
        if (count == 0 || (off % align) == 0) return true;
        err = path_ + ": " + what + " offset " + std::to_string(off) + " is not " + std::to_string(align) + "-aligned";
        return false;
    };

    if (!span_ok(hdr_.str_off, hdr_.str_bytes)) {
        err = path_ + ": string blob outside file";
        return false;
    }
    if (hdr_.str_bytes == 0 || base_[hdr_.str_off + hdr_.str_bytes - 1u] != 0) {
        err = path_ + ": string blob empty or missing trailing NUL";
        return false;
    }
    str_bytes_ = hdr_.str_bytes;

    if (!span_n(hdr_.meta_off, hdr_.meta_count, sizeof(RadFileKV))) {
        err = path_ + ": metadata table outside file";
        return false;
    }
    if (!span_n(hdr_.dir_off, hdr_.dir_count, sizeof(RadFileEntry))) {
        err = path_ + ": weight directory outside file";
        return false;
    }
    if (!span_n(hdr_.plane_off, hdr_.plane_count, sizeof(RadFilePlane))) {
        err = path_ + ": plane table outside file";
        return false;
    }
    if (!span_n(hdr_.enc_off, hdr_.enc_count, sizeof(RadEncoding))) {
        err = path_ + ": encoding table outside file";
        return false;
    }
    if (!span_n(hdr_.prof_off, hdr_.prof_count, sizeof(RadFileProfile))) {
        err = path_ + ": expert profile table outside file";
        return false;
    }
    if (!span_ok(hdr_.vocab_off, hdr_.vocab_bytes)) {
        err = path_ + ": vocab section outside file";
        return false;
    }
    if (!span_ok(hdr_.reserved[kRadHdrAuxVocabOff], hdr_.reserved[kRadHdrAuxVocabBytes])) {
        err = path_ + ": auxiliary vocab section outside file";
        return false;
    }
    if (!span_ok(hdr_.data_off, hdr_.data_bytes)) {
        err = path_ + ": data blob outside file";
        return false;
    }
    if (hdr_.data_bytes != 0 && (hdr_.data_off % kRadAlignPool) != 0) {
        err = path_ + ": data blob offset is not 2 MiB-aligned";
        return false;
    }

    if (!check_align(hdr_.meta_off, hdr_.meta_count, alignof(RadFileKV), "metadata table") ||
        !check_align(hdr_.dir_off, hdr_.dir_count, alignof(RadFileEntry), "weight directory") ||
        !check_align(hdr_.plane_off, hdr_.plane_count, alignof(RadFilePlane), "plane table") ||
        !check_align(hdr_.enc_off, hdr_.enc_count, alignof(RadEncoding), "encoding table") ||
        !check_align(hdr_.prof_off, hdr_.prof_count, alignof(RadFileProfile), "expert profile")) {
        return false;
    }

    auto copy_table = [&](auto& vec, uint64_t off, uint64_t count) {
        using Elem = typename std::remove_reference_t<decltype(vec)>::value_type;
        vec.resize(static_cast<size_t>(count));
        if (count > 0) std::memcpy(vec.data(), base_ + off, static_cast<size_t>(count) * sizeof(Elem));
    };
    copy_table(meta_, hdr_.meta_off, hdr_.meta_count);
    copy_table(dir_, hdr_.dir_off, hdr_.dir_count);
    copy_table(planes_, hdr_.plane_off, hdr_.plane_count);
    copy_table(encs_, hdr_.enc_off, hdr_.enc_count);
    copy_table(prof_, hdr_.prof_off, hdr_.prof_count);

    auto str_ok = [&](RadStrOff o) { return o < str_bytes_; };
    if (!str_ok(hdr_.arch_id) || !str_ok(hdr_.model_name) || !str_ok(hdr_.quant) || !str_ok(hdr_.recipe) ||
        !str_ok(hdr_.created_by)) {
        err = path_ + ": header string offset outside string blob";
        return false;
    }

    for (size_t i = 0; i < meta_.size(); ++i) {
        if (!str_ok(meta_[i].key) || (meta_[i].type == kRadKvStr && !str_ok(meta_[i].v.s))) {
            err = path_ + ": metadata entry " + std::to_string(i) + " has out-of-range string offset";
            return false;
        }
    }

    for (size_t i = 0; i < encs_.size(); ++i) {
        if (!rad_enc_valid(encs_[i], family_)) {
            err = path_ + ": encoding " + std::to_string(i) + " is invalid";
            return false;
        }
    }

    for (size_t i = 0; i < dir_.size(); ++i) {
        const RadFileEntry& e = dir_[i];
        if (!str_ok(e.name) || !str_ok(e.quantizer) || !str_ok(e.options)) {
            err = path_ + ": directory entry " + std::to_string(i) + " has out-of-range string offset";
            return false;
        }
        const char* nm = str(e.name);
        if (e.rank == 0 || e.rank > static_cast<uint32_t>(kRadMaxRank)) {
            err = path_ + ": '" + nm + "' has invalid rank " + std::to_string(e.rank);
            return false;
        }
        for (uint32_t d = 0; d < e.rank; ++d) {
            if (e.shape[d] <= 0) {
                err = path_ + ": '" + nm + "' has non-positive dimension";
                return false;
            }
        }
        if (!span_ok(e.offset, e.bytes)) {
            err = path_ + ": '" + nm + "' spans outside file";
            return false;
        }
        if (e.bytes != 0) {
            const uint32_t need_align =
                (!mix || i == 0 || e.layer != dir_[i - 1].layer) ? kRadAlignUnit : kRadAlignSub;
            if ((e.offset % need_align) != 0) {
                err = path_ + ": '" + nm + "' offset is not " + std::to_string(need_align) + "-byte aligned";
                return false;
            }
        }
        if (e.enc >= encs_.size()) {
            err = path_ + ": '" + nm + "' references encoding " + std::to_string(e.enc) + " out of range";
            return false;
        }
        const RadEncoding& enc = encs_[e.enc];
        if (e.n_planes != static_cast<uint32_t>(enc.n_planes) || e.plane_first > planes_.size() ||
            e.n_planes > planes_.size() - e.plane_first) {
            err = path_ + ": '" + nm + "' plane range out of bounds";
            return false;
        }

        int64_t rows = 1;
        const int64_t cols = e.shape[e.rank - 1u];
        for (uint32_t d = 0; d + 1u < e.rank; ++d) {
            if (!mul_i64_checked(rows, e.shape[d], rows)) {
                err = path_ + ": '" + nm + "' shape overflows int64";
                return false;
            }
        }
        if (rows <= 0 || cols <= 0) {
            err = path_ + ": '" + nm + "' has non-positive 2D view";
            return false;
        }

        for (uint32_t k = 0; k < e.n_planes; ++k) {
            const RadFilePlane& p = planes_[e.plane_first + k];
            const RadEncPlane& ep = enc.plane[k];
            int64_t pr = 0, pc = 0;
            if (ep.kind == kRadPlaneTable) {
                pr = ep.extent[0];
                pc = ep.extent[1];
            } else {
                const int64_t b0 = ep.block[0], b1 = ep.block[1];
                if (b0 < 0 || b1 < 0) {
                    err = path_ + ": '" + nm + "' plane " + std::to_string(k) + " has negative block";
                    return false;
                }
                if (b0 == 0) {
                    pr = 1;
                } else {
                    int64_t n0 = 0;
                    if (!add_i64_checked(rows, b0 - 1, n0)) {
                        err = path_ + ": '" + nm + "' plane row count overflow";
                        return false;
                    }
                    pr = n0 / b0;
                }
                if (b1 == 0) {
                    pc = 1;
                } else {
                    int64_t n1 = 0;
                    if (!add_i64_checked(cols, b1 - 1, n1)) {
                        err = path_ + ": '" + nm + "' plane col count overflow";
                        return false;
                    }
                    pc = n1 / b1;
                }
            }
            const int bits = rad_dtype_bits(ep.dtype);
            int64_t rbits = 0, rbits7 = 0, want = 0;
            const bool size_ok = pr >= 0 && pc >= 0 && bits > 0 &&
                                 mul_i64_checked(static_cast<int64_t>(bits), pc, rbits) &&
                                 add_i64_checked(rbits, 7, rbits7) && mul_i64_checked(pr, rbits7 / 8, want);
            if (!size_ok || static_cast<uint64_t>(want) != p.bytes || (p.offset % kRadAlignSub) != 0 ||
                p.offset < e.offset || p.offset - e.offset > e.bytes || p.bytes > e.bytes - (p.offset - e.offset)) {
                err = path_ + ": '" + nm + "' plane " + std::to_string(k) + " (" +
                      std::string(bounded_cstr(ep.role, kRadEncStr)) + ") size/offset mismatch";
                return false;
            }
        }
    }

    if (!validate_vocab(hdr_.vocab_off, hdr_.vocab_bytes, "vocab", vocab_, err)) return false;
    if (!validate_vocab(hdr_.reserved[kRadHdrAuxVocabOff], hdr_.reserved[kRadHdrAuxVocabBytes], "aux vocab",
                        aux_vocab_, err)) {
        return false;
    }
    return true;
}

bool RadReader::validate_vocab(uint64_t voff, uint64_t vbytes, const char* what, RadVocabSection& out,
                               std::string& err) {
    out = {};
    if (vbytes == 0) return true;
    if (vbytes < sizeof(RadVocabHeader)) {
        err = path_ + ": " + what + " section shorter than RadVocabHeader";
        return false;
    }
    if ((voff % alignof(RadVocabHeader)) != 0 ||
        (reinterpret_cast<uintptr_t>(base_ + voff) % alignof(RadVocabHeader)) != 0) {
        err = path_ + ": " + what + " section header unaligned";
        return false;
    }
    const auto* vh = reinterpret_cast<const RadVocabHeader*>(base_ + voff);

    auto arr_ok = [&](uint64_t off, uint64_t count, uint64_t elem, size_t align, bool optional) -> bool {
        if (count == 0) return true;
        if (off == 0) return optional;
        if (off < voff || off - voff > vbytes) return false;
        if (count > (vbytes - (off - voff)) / elem) return false;
        return (off % align) == 0 && (reinterpret_cast<uintptr_t>(base_ + off) % align) == 0;
    };

    const uint64_t nt = vh->n_tokens;
    const uint64_t nm = vh->n_merges;
    const uint64_t ns = vh->n_steps;
    if (!arr_ok(vh->tok_text_off, nt, sizeof(RadStrOff), alignof(RadStrOff), false) ||
        !arr_ok(vh->tok_score_off, nt, sizeof(float), alignof(float), true) ||
        !arr_ok(vh->tok_type_off, nt, 1u, 1u, true) ||
        !arr_ok(vh->merge_off, nm, 2u * sizeof(uint32_t), alignof(uint32_t), false) ||
        !arr_ok(vh->step_off, ns, sizeof(RadVocabStep), alignof(RadVocabStep), false)) {
        err = path_ + ": " + what + " section arrays out of bounds or unaligned";
        return false;
    }

    out.hdr = vh;
    out.tok_text = (nt && vh->tok_text_off) ? reinterpret_cast<const RadStrOff*>(base_ + vh->tok_text_off) : nullptr;
    out.tok_score = (nt && vh->tok_score_off) ? reinterpret_cast<const float*>(base_ + vh->tok_score_off) : nullptr;
    out.tok_type = (nt && vh->tok_type_off) ? (base_ + vh->tok_type_off) : nullptr;
    out.merges = (nm && vh->merge_off) ? reinterpret_cast<const uint32_t*>(base_ + vh->merge_off) : nullptr;
    out.steps = (ns && vh->step_off) ? reinterpret_cast<const RadVocabStep*>(base_ + vh->step_off) : nullptr;

    if (out.tok_text) {
        for (uint64_t i = 0; i < nt; ++i) {
            if (out.tok_text[i] >= str_bytes_) {
                err = path_ + ": " + what + " token " + std::to_string(i) + " string offset out of bounds";
                return false;
            }
        }
    }
    if (out.steps) {
        for (uint64_t i = 0; i < ns; ++i) {
            if (out.steps[i].arg0 >= str_bytes_ || out.steps[i].arg1 >= str_bytes_) {
                err = path_ + ": " + what + " step " + std::to_string(i) + " string offset out of bounds";
                return false;
            }
        }
    }
    if (out.merges) {
        for (uint64_t i = 0; i < nm * 2u; ++i) {
            if (out.merges[i] >= nt) {
                err = path_ + ": " + what + " merge " + std::to_string(i / 2u) + " references token out of range";
                return false;
            }
        }
    }
    if (vh->chat_template >= str_bytes_) {
        err = path_ + ": " + what + " chat_template string offset out of bounds";
        return false;
    }
    return true;
}

bool RadReader::index_experts(std::string& err) {
    const size_t n = dir_.size();
    size_t i = 0;
    std::vector<int32_t> seen_layers;

    while (i < n) {
        if (dir_[i].expert < 0) {
            ++i;
            continue;
        }
        const int32_t layer = dir_[i].layer;
        if (std::find(seen_layers.begin(), seen_layers.end(), layer) != seen_layers.end()) {
            err = path_ + ": layer " + std::to_string(layer) + " experts are not contiguous";
            return false;
        }
        seen_layers.push_back(layer);

        RadExpertGroup g{};
        g.layer = layer;
        g.first_index = static_cast<int64_t>(i);

        size_t j = i;
        while (j < n && dir_[j].layer == layer && dir_[j].expert == 0) ++j;
        const size_t n_slot_u = j - i;
        if (n_slot_u == 0 || n_slot_u > static_cast<size_t>(kRadMaxExpertSlots)) {
            err = path_ + ": layer " + std::to_string(layer) + " expert 0 has invalid slot count";
            return false;
        }
        g.n_slot = static_cast<int32_t>(n_slot_u);
        g.base = dir_[i].offset;
        g.fixed_stride = !is_mix();

        if (is_mix()) {
            uint64_t prev_end = g.base;
            int32_t e_id = 0;
            size_t cur = i;
            while (cur < n && dir_[cur].layer == layer && dir_[cur].expert >= 0) {
                if (dir_[cur].expert != e_id) {
                    err = path_ + ": layer " + std::to_string(layer) + " experts out of order";
                    return false;
                }
                for (int32_t s = 0; s < g.n_slot; ++s) {
                    if (cur + static_cast<size_t>(s) >= n) {
                        err = path_ + ": layer " + std::to_string(layer) + " truncated expert slots";
                        return false;
                    }
                    const RadFileEntry& e = dir_[cur + static_cast<size_t>(s)];
                    if (e.layer != layer || e.expert != e_id || e.slot != s || e.offset < prev_end) {
                        err = path_ + ": layer " + std::to_string(layer) + " expert " + std::to_string(e_id) +
                              " slot layout invalid";
                        return false;
                    }
                    prev_end = e.offset + e.bytes;
                }
                cur += static_cast<size_t>(g.n_slot);
                ++e_id;
            }
            g.n_expert = e_id;
            g.stride = 0;
            g.unit_bytes = 0;
            groups_.push_back(g);
            i = cur;
            continue;
        }

        uint64_t unit_end = g.base;
        for (int32_t s = 0; s < g.n_slot; ++s) {
            const RadFileEntry& e = dir_[i + static_cast<size_t>(s)];
            if (e.slot != s || e.offset < g.base) {
                err = path_ + ": layer " + std::to_string(layer) + " expert 0 slot layout invalid";
                return false;
            }
            g.slot_off[s] = e.offset - g.base;
            g.slot_bytes[s] = e.bytes;
            unit_end = std::max(unit_end, e.offset + e.bytes);
        }
        g.unit_bytes = unit_end - g.base;

        int32_t e_id = 1;
        while (j < n && dir_[j].layer == layer && dir_[j].expert >= 0) {
            if (dir_[j].expert != e_id) {
                err = path_ + ": layer " + std::to_string(layer) + " experts out of order";
                return false;
            }
            const uint64_t ebase = dir_[j].offset;
            if (e_id == 1) {
                if (ebase < g.base || ebase - g.base < g.unit_bytes) {
                    err = path_ + ": layer " + std::to_string(layer) + " expert 1 overlaps expert 0";
                    return false;
                }
                g.stride = ebase - g.base;
            }
            if (ebase != g.base + static_cast<uint64_t>(e_id) * g.stride) {
                err = path_ + ": layer " + std::to_string(layer) + " expert " + std::to_string(e_id) +
                      " breaks fixed stride";
                return false;
            }
            for (int32_t s = 0; s < g.n_slot; ++s) {
                if (j + static_cast<size_t>(s) >= n) {
                    err = path_ + ": layer " + std::to_string(layer) + " truncated expert slots";
                    return false;
                }
                const RadFileEntry& e = dir_[j + static_cast<size_t>(s)];
                if (e.expert != e_id || e.slot != s || e.offset - ebase != g.slot_off[s] ||
                    e.bytes != g.slot_bytes[s]) {
                    err = path_ + ": layer " + std::to_string(layer) + " expert " + std::to_string(e_id) +
                          " slot mismatch";
                    return false;
                }
            }
            j += static_cast<size_t>(g.n_slot);
            ++e_id;
        }
        g.n_expert = e_id;
        if (g.n_expert == 1) g.stride = align_up_u64(g.unit_bytes, kRadAlignUnit);
        groups_.push_back(g);
        i = j;
    }
    return true;
}

const RadFileEntry* RadReader::find(std::string_view name) const noexcept {
    const auto it = by_name_.find(name);
    return it == by_name_.end() ? nullptr : &dir_[it->second];
}

const RadExpertGroup* RadReader::group_for_layer(int32_t layer) const noexcept {
    for (const auto& g : groups_) {
        if (g.layer == layer) return &g;
    }
    return nullptr;
}

const uint8_t* RadReader::find_plane(const RadFileEntry& e, std::string_view role,
                                     const RadFilePlane** out_plane,
                                     const RadEncPlane** out_enc_plane) const noexcept {
    const RadEncoding& enc = encs_[e.enc];
    const int idx = rad_enc_find(enc, role);
    if (idx < 0 || static_cast<uint32_t>(idx) >= e.n_planes) return nullptr;
    const RadFilePlane& p = planes_[e.plane_first + static_cast<uint64_t>(idx)];
    if (out_plane) *out_plane = &p;
    if (out_enc_plane) *out_enc_plane = &enc.plane[idx];
    return base_ + p.offset;
}

bool RadReader::get_i(std::string_view key, int64_t& out) const noexcept {
    for (const auto& kv : meta_) {
        if (key != str(kv.key)) continue;
        if (kv.type == kRadKvInt) {
            out = kv.v.i;
            return true;
        }
        if (kv.type == kRadKvStr) {
            const char* s = str(kv.v.s);
            if (s != nullptr && *s != '\0') {
                char* end = nullptr;
                const long long v = std::strtoll(s, &end, 10);
                if (end != s && *end == '\0') {
                    out = static_cast<int64_t>(v);
                    return true;
                }
            }
        }
    }
    return false;
}

bool RadReader::get_f(std::string_view key, double& out) const noexcept {
    for (const auto& kv : meta_) {
        if (key != str(kv.key)) continue;
        if (kv.type == kRadKvF64) {
            out = kv.v.f;
            return true;
        }
        if (kv.type == kRadKvInt) {
            out = static_cast<double>(kv.v.i);
            return true;
        }
        if (kv.type == kRadKvStr) {
            const char* s = str(kv.v.s);
            if (s != nullptr && *s != '\0') {
                char* end = nullptr;
                const double v = std::strtod(s, &end);
                if (end != s && *end == '\0') {
                    out = v;
                    return true;
                }
            }
        }
    }
    return false;
}

const char* RadReader::get_s(std::string_view key, const char* dflt) const noexcept {
    for (const auto& kv : meta_) {
        if (kv.type == kRadKvStr && key == str(kv.key)) {
            return str(kv.v.s);
        }
    }
    return dflt;
}

}  // namespace strata::rad
