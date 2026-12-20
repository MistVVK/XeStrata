// SPDX-FileCopyrightText: 2026 the YASAKANI authors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND Apache-2.0
// XeStrata adapted YASAKANI format checks and trellis decoding for its reader and CPU reference.
// src/artifact/yskn.cpp - the .yskn v1 and v2 container reader and CPU reference decoders (strata/artifact/yskn.hpp).
#include "strata/artifact/yskn.hpp"

#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/cpu/hadamard.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/yskn_sum.hpp"

#include <picojson.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <stdexcept>

namespace strata::yskn {

namespace {

namespace ks = strata::kernels::yskn;

float h2f(uint16_t h) { return strata::kernels::f32_from_f16(h); }
float round_f16(float f) { return strata::kernels::f32_from_f16(strata::kernels::f16_from_f32(f)); }

uint64_t splitmix64(uint64_t& st) {
    st += 0x9E3779B97F4A7C15ull;
    uint64_t z = st;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

// IEEE 802.3 CRC-32 lookup table (polynomial 0xEDB88320, matching zlib.crc32).
const std::array<uint32_t, 256>& crc32_table() noexcept {
    static const std::array<uint32_t, 256> kTable = []() {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int bit = 0; bit < 8; ++bit) {
                c = (c & 1u) != 0u ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            }
            t[i] = c;
        }
        return t;
    }();
    return kTable;
}

// Self-contained FIPS 180-4 SHA-256 for v2 unembed fingerprint verification (zero external link dependencies).
class Sha256 {
public:
    void update(const void* data, size_t len) noexcept {
        const auto* p = static_cast<const uint8_t*>(data);
        total_bits_ += static_cast<uint64_t>(len) * 8u;
        size_t i = 0;
        if (buf_len_ > 0) {
            while (i < len && buf_len_ < 64) buf_[buf_len_++] = p[i++];
            if (buf_len_ == 64) {
                transform(buf_);
                buf_len_ = 0;
            }
        }
        while (i + 64 <= len) {
            transform(p + i);
            i += 64;
        }
        while (i < len) buf_[buf_len_++] = p[i++];
    }

    std::string hex_digest() {
        buf_[buf_len_++] = 0x80u;
        if (buf_len_ > 56) {
            while (buf_len_ < 64) buf_[buf_len_++] = 0u;
            transform(buf_);
            buf_len_ = 0;
        }
        while (buf_len_ < 56) buf_[buf_len_++] = 0u;
        for (int s = 56; s >= 0; s -= 8) buf_[buf_len_++] = static_cast<uint8_t>((total_bits_ >> s) & 0xFFu);
        transform(buf_);

        static constexpr char kHex[] = "0123456789abcdef";
        std::string out(64, '0');
        for (size_t i = 0; i < 8; ++i) {
            const uint32_t w = h_[i];
            for (int n = 0; n < 8; ++n) {
                out[i * 8 + static_cast<size_t>(n)] = kHex[(w >> (28 - 4 * n)) & 0xFu];
            }
        }
        return out;
    }

private:
    static uint32_t rotr(uint32_t x, uint32_t n) noexcept { return (x >> n) | (x << (32u - n)); }

    void transform(const uint8_t* blk) noexcept {
        static constexpr uint32_t kRound[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
        };
        uint32_t w[64]{};
        for (size_t i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(blk[i * 4]) << 24) | (static_cast<uint32_t>(blk[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(blk[i * 4 + 2]) << 8) | static_cast<uint32_t>(blk[i * 4 + 3]);
        }
        for (size_t i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
        uint32_t e = h_[4], f = h_[5], g = h_[6], h = h_[7];
        for (size_t i = 0; i < 64; ++i) {
            const uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = h + s1 + ch + kRound[i] + w[i];
            const uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = s0 + maj;
            h = g;
            g = f;
            f = e;
            e = d + t1;
            d = c;
            c = b;
            b = a;
            a = t1 + t2;
        }
        h_[0] += a;
        h_[1] += b;
        h_[2] += c;
        h_[3] += d;
        h_[4] += e;
        h_[5] += f;
        h_[6] += g;
        h_[7] += h;
    }

    uint32_t h_[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                      0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    uint8_t buf_[64]{};
    size_t buf_len_ = 0;
    uint64_t total_bits_ = 0;
};

// Exact lookup tables for v2 NVFP4 (E2M1 + E4M3FN) and MXFP8 (E4M3FN + UE8M0) decode.
constexpr std::array<float, 16> kE2m1Table = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

const std::array<float, 256>& e4m3_table() noexcept {
    static const std::array<float, 256> kTable = []() {
        std::array<float, 256> t{};
        for (int b = 0; b < 256; ++b) {
            const int e = (b >> 3) & 0xF;
            const int m = b & 7;
            double v = 0.0;
            if (e == 0) {
                v = std::ldexp(static_cast<double>(m) / 8.0, -6);
            } else if (e == 15 && m == 7) {
                v = std::numeric_limits<double>::quiet_NaN();
            } else {
                v = std::ldexp(1.0 + static_cast<double>(m) / 8.0, e - 7);
            }
            t[static_cast<size_t>(b)] = static_cast<float>((b & 0x80) != 0 ? -v : v);
        }
        return t;
    }();
    return kTable;
}

const std::array<float, 256>& ue8m0_table() noexcept {
    static const std::array<float, 256> kTable = []() {
        std::array<float, 256> t{};
        for (int b = 0; b < 256; ++b) t[static_cast<size_t>(b)] = std::ldexp(1.0f, b - 127);
        return t;
    }();
    return kTable;
}

// picojson keeps numbers as doubles, exact to 2^53 only; a sign seed may be any u64.  Integer literals of 16 digits or
// more are quoted before the parse, and read back from their text.
std::string quote_long_integers(const std::string& in) {
    std::string out;
    out.reserve(in.size() + 64);
    bool str = false;
    for (size_t i = 0; i < in.size(); ++i) {
        const char c = in[i];
        if (str) {
            out += c;
            if (c == '\\' && i + 1 < in.size()) out += in[++i];
            else if (c == '"') str = false;
            continue;
        }
        if (c == '"') { str = true; out += c; continue; }
        if (c >= '0' && c <= '9' && (out.empty() || std::strchr(":,[ \t\r\n", out.back()) != nullptr)) {
            size_t j = i;
            while (j < in.size() && in[j] >= '0' && in[j] <= '9') ++j;
            const bool integer = j >= in.size() || std::strchr(".eE", in[j]) == nullptr;
            if (integer && j - i >= 16) {
                out += '"';
                out.append(in, i, j - i);
                out += '"';
                i = j - 1;
                continue;
            }
        }
        out += c;
    }
    return out;
}

const picojson::value& need(const picojson::object& o, const char* key, const std::string& where) {
    const auto it = o.find(key);
    if (it == o.end()) throw std::runtime_error("yskn: " + where + " has no \"" + key + "\"");
    return it->second;
}
bool has(const picojson::object& o, const char* key) {
    const auto it = o.find(key);
    return it != o.end() && !it->second.is<picojson::null>();
}
uint64_t as_u64(const picojson::value& v, const std::string& what) {
    if (v.is<std::string>()) {
        const std::string& s = v.get<std::string>();
        if (s.empty() || s.find_first_not_of("0123456789") != std::string::npos || s.size() > 20)
            throw std::runtime_error("yskn: " + what + " is not an unsigned integer");
        errno = 0;
        const unsigned long long u = std::strtoull(s.c_str(), nullptr, 10);
        if (errno != 0) throw std::runtime_error("yskn: " + what + " is past 2^64");
        return (uint64_t) u;
    }
    if (!v.is<double>()) throw std::runtime_error("yskn: " + what + " is not a number");
    const double d = v.get<double>();
    if (d < 0 || d != std::floor(d) || d >= 9007199254740992.0)
        throw std::runtime_error("yskn: " + what + " is not an exact unsigned integer");
    return (uint64_t) d;
}
int64_t as_i64(const picojson::value& v, const std::string& what) {
    const uint64_t u = as_u64(v, what);
    if (u > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()))
        throw std::runtime_error("yskn: " + what + " is past 2^63 - 1");
    return static_cast<int64_t>(u);
}
int as_int(const picojson::value& v, const std::string& what) {
    const uint64_t u = as_u64(v, what);
    if (u > 0x7fffffffull) throw std::runtime_error("yskn: " + what + " is too large");
    return (int) u;
}
std::string as_str(const picojson::value& v, const std::string& what) {
    if (!v.is<std::string>()) throw std::runtime_error("yskn: " + what + " is not a string");
    return v.get<std::string>();
}
float as_float(const picojson::value& v, const std::string& what) {
    if (!v.is<double>()) throw std::runtime_error("yskn: " + what + " is not a number");
    return (float) v.get<double>();
}
bool as_bool(const picojson::value& v, const std::string& what) {
    if (!v.is<bool>()) throw std::runtime_error("yskn: " + what + " is not a bool");
    return v.get<bool>();
}

std::vector<int64_t> as_shape(const picojson::value& v, const std::string& what) {
    if (!v.is<picojson::array>()) throw std::runtime_error("yskn: " + what + " is not an array");
    const auto& arr = v.get<picojson::array>();
    std::vector<int64_t> out;
    out.reserve(arr.size());
    for (const picojson::value& item : arr) out.push_back(as_i64(item, what));
    return out;
}

std::vector<int> as_int_vec(const picojson::value& v, const std::string& what) {
    if (!v.is<picojson::array>()) throw std::runtime_error("yskn: " + what + " is not an array");
    const auto& arr = v.get<picojson::array>();
    std::vector<int> out;
    out.reserve(arr.size());
    for (const picojson::value& item : arr) out.push_back(as_int(item, what));
    return out;
}

uint32_t parse_crc32_hex(const std::string& s, const std::string& what) {
    if (s.size() != 8) throw std::runtime_error("yskn: " + what + " must be 8 hex digits");
    uint32_t out = 0;
    for (char c : s) {
        uint32_t d = 0;
        if (c >= '0' && c <= '9') d = static_cast<uint32_t>(c - '0');
        else if (c >= 'a' && c <= 'f') d = static_cast<uint32_t>(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') d = static_cast<uint32_t>(c - 'A' + 10);
        else throw std::runtime_error("yskn: " + what + " is not valid hex");
        out = (out << 4) | d;
    }
    return out;
}

uint64_t checked_shape_bytes(V2PartDtype dt, const std::vector<int64_t>& shape, const std::string& what) {
    uint64_t count = 1;
    for (int64_t dim : shape) {
        if (dim < 0) throw std::runtime_error("yskn: " + what + " has a negative dimension");
        const auto ud = static_cast<uint64_t>(dim);
        if (ud != 0 && count > std::numeric_limits<uint64_t>::max() / ud)
            throw std::runtime_error("yskn: " + what + " element count overflow");
        count *= ud;
    }
    const uint64_t es = v2_part_dtype_bytes(dt);
    if (es == 0 || (count != 0 && count > std::numeric_limits<uint64_t>::max() / es))
        throw std::runtime_error("yskn: " + what + " byte count overflow");
    return count * es;
}

V2Encoding parse_v2_encoding(const std::string& s, const std::string& what) {
    if (s == "bf16") return V2Encoding::Bf16;
    if (s == "f32") return V2Encoding::F32;
    if (s == "nvfp4") return V2Encoding::Nvfp4;
    if (s == "mxfp8") return V2Encoding::Mxfp8;
    throw std::runtime_error("yskn: " + what + ": unknown encoding \"" + s + "\"");
}

V2PartDtype parse_v2_part_dtype(const std::string& s, const std::string& what) {
    if (s == "bf16") return V2PartDtype::Bf16;
    if (s == "f32") return V2PartDtype::F32;
    if (s == "u8") return V2PartDtype::U8;
    if (s == "e4m3") return V2PartDtype::E4m3;
    throw std::runtime_error("yskn: " + what + ": unknown part dtype \"" + s + "\"");
}

struct ExpectedPart {
    const char* name;
    V2PartDtype dtype;
    std::vector<int64_t> shape;
};

std::vector<ExpectedPart> expected_v2_parts(V2Encoding enc, const std::vector<int64_t>& shape, const std::string& w) {
    if (enc == V2Encoding::Bf16) return {{"data", V2PartDtype::Bf16, shape}};
    if (enc == V2Encoding::F32) return {{"data", V2PartDtype::F32, shape}};
    if (shape.size() != 2 && shape.size() != 3)
        throw std::runtime_error("yskn: " + w + ": " + std::string(v2_encoding_name(enc)) +
                                 " requires 2D or 3D shape (got " + std::to_string(shape.size()) + "D)");
    const int64_t cols = shape.back();
    std::vector<int64_t> lead(shape.begin(), shape.end() - 1);
    if (enc == V2Encoding::Nvfp4) {
        if (cols % 16 != 0) throw std::runtime_error("yskn: " + w + ": nvfp4 columns must be a multiple of 16");
        std::vector<int64_t> wshape = lead;
        wshape.push_back(cols / 2);
        std::vector<int64_t> sshape = lead;
        sshape.push_back(cols / 16);
        const int64_t amax_n = shape.size() == 3 ? shape[0] : 1;
        return {
            {"weight", V2PartDtype::U8, std::move(wshape)},
            {"scale", V2PartDtype::E4m3, std::move(sshape)},
            {"amax", V2PartDtype::F32, {amax_n}},
            {"denominator", V2PartDtype::F32, {1}},
        };
    }
    if (cols % 32 != 0) throw std::runtime_error("yskn: " + w + ": mxfp8 columns must be a multiple of 32");
    std::vector<int64_t> sshape = lead;
    sshape.push_back(cols / 32);
    return {
        {"weight", V2PartDtype::E4m3, shape},
        {"scale", V2PartDtype::U8, std::move(sshape)},
    };
}

void parse_v2_source(const picojson::object& o, V2SourceDesc& dst, const std::string& where) {
    if (has(o, "repository")) dst.repository = as_str(o.at("repository"), where + ".repository");
    if (has(o, "revision")) dst.revision = as_str(o.at("revision"), where + ".revision");
    if (has(o, "file")) dst.file = as_str(o.at("file"), where + ".file");
    if (has(o, "sha256")) dst.sha256 = as_str(o.at("sha256"), where + ".sha256");
    if (has(o, "license")) dst.license = as_str(o.at("license"), where + ".license");
    if (has(o, "size")) dst.size = as_u64(o.at("size"), where + ".size");
    if (has(o, "range")) {
        const auto rng = as_shape(o.at("range"), where + ".range");
        if (rng.size() != 2 || rng[0] < 0 || rng[1] < rng[0])
            throw std::runtime_error("yskn: " + where + ".range must be [begin, end]");
        dst.range_begin = static_cast<uint64_t>(rng[0]);
        dst.range_end = static_cast<uint64_t>(rng[1]);
        dst.has_range = true;
    }
}

void parse_v2_text_config(const picojson::object& o, V2TextConfig& tc) {
    const std::string w = "model.text_config";
    if (has(o, "model_type")) tc.model_type = as_str(o.at("model_type"), w + ".model_type");
    if (has(o, "model_max_length")) tc.model_max_length = as_i64(o.at("model_max_length"), w + ".model_max_length");
    if (has(o, "hidden_size")) tc.hidden_size = as_int(o.at("hidden_size"), w + ".hidden_size");
    if (has(o, "num_hidden_layers")) tc.num_hidden_layers = as_int(o.at("num_hidden_layers"), w + ".num_hidden_layers");
    if (has(o, "vocab_size")) tc.vocab_size = as_int(o.at("vocab_size"), w + ".vocab_size");
    if (has(o, "unpadded_vocab_size")) tc.unpadded_vocab_size = as_int(o.at("unpadded_vocab_size"), w + ".unpadded_vocab_size");
    if (has(o, "num_attention_heads")) tc.num_attention_heads = as_int(o.at("num_attention_heads"), w + ".num_attention_heads");
    if (has(o, "num_key_value_heads")) tc.num_key_value_heads = as_int(o.at("num_key_value_heads"), w + ".num_key_value_heads");
    if (has(o, "head_dim")) tc.head_dim = as_int(o.at("head_dim"), w + ".head_dim");
    if (has(o, "d_rel")) tc.d_rel = as_int(o.at("d_rel"), w + ".d_rel");
    if (has(o, "rel_extent")) tc.rel_extent = as_int(o.at("rel_extent"), w + ".rel_extent");
    if (has(o, "swa_num_attention_heads"))
        tc.swa_num_attention_heads = as_int(o.at("swa_num_attention_heads"), w + ".swa_num_attention_heads");
    if (has(o, "swa_num_key_value_heads"))
        tc.swa_num_key_value_heads = as_int(o.at("swa_num_key_value_heads"), w + ".swa_num_key_value_heads");
    if (has(o, "swa_head_dim")) tc.swa_head_dim = as_int(o.at("swa_head_dim"), w + ".swa_head_dim");
    if (has(o, "sliding_window_size")) tc.sliding_window_size = as_int(o.at("sliding_window_size"), w + ".sliding_window_size");
    if (has(o, "local_layer_ids")) tc.local_layer_ids = as_int_vec(o.at("local_layer_ids"), w + ".local_layer_ids");
    if (has(o, "sconv_kernel_size")) tc.sconv_kernel_size = as_int(o.at("sconv_kernel_size"), w + ".sconv_kernel_size");
    if (has(o, "n_layers_per_attn_res_block"))
        tc.n_layers_per_attn_res_block = as_int(o.at("n_layers_per_attn_res_block"), w + ".n_layers_per_attn_res_block");
    if (has(o, "attn_res_normalize_values"))
        tc.attn_res_normalize_values = as_bool(o.at("attn_res_normalize_values"), w + ".attn_res_normalize_values");
    if (has(o, "n_routed_experts")) tc.n_routed_experts = as_int(o.at("n_routed_experts"), w + ".n_routed_experts");
    if (has(o, "num_experts_per_tok")) tc.num_experts_per_tok = as_int(o.at("num_experts_per_tok"), w + ".num_experts_per_tok");
    if (has(o, "n_shared_experts")) tc.n_shared_experts = as_int(o.at("n_shared_experts"), w + ".n_shared_experts");
    if (has(o, "intermediate_size")) tc.intermediate_size = as_int(o.at("intermediate_size"), w + ".intermediate_size");
    if (has(o, "mlp_gate_softcap")) tc.mlp_gate_softcap = as_float(o.at("mlp_gate_softcap"), w + ".mlp_gate_softcap");
    if (has(o, "mlp_up_softcap")) tc.mlp_up_softcap = as_float(o.at("mlp_up_softcap"), w + ".mlp_up_softcap");
    if (has(o, "route_scale")) tc.route_scale = as_float(o.at("route_scale"), w + ".route_scale");
    if (has(o, "use_gate_bias")) tc.use_gate_bias = as_bool(o.at("use_gate_bias"), w + ".use_gate_bias");
    if (has(o, "rms_norm_eps")) tc.rms_norm_eps = as_float(o.at("rms_norm_eps"), w + ".rms_norm_eps");
    if (has(o, "use_value_norm_no_gamma"))
        tc.use_value_norm_no_gamma = as_bool(o.at("use_value_norm_no_gamma"), w + ".use_value_norm_no_gamma");
    if (has(o, "qk_l2_clip_threshold"))
        tc.qk_l2_clip_threshold = as_float(o.at("qk_l2_clip_threshold"), w + ".qk_l2_clip_threshold");
    if (has(o, "rel_l2_clip_threshold"))
        tc.rel_l2_clip_threshold = as_float(o.at("rel_l2_clip_threshold"), w + ".rel_l2_clip_threshold");
    if (has(o, "log_scaling_n_floor")) tc.log_scaling_n_floor = as_int(o.at("log_scaling_n_floor"), w + ".log_scaling_n_floor");
    if (has(o, "log_scaling_alpha")) tc.log_scaling_alpha = as_float(o.at("log_scaling_alpha"), w + ".log_scaling_alpha");
    if (has(o, "final_logit_softcapping"))
        tc.final_logit_softcapping = as_float(o.at("final_logit_softcapping"), w + ".final_logit_softcapping");
    if (has(o, "loop_config")) {
        if (!o.at("loop_config").is<picojson::object>())
            throw std::runtime_error("yskn: " + w + ".loop_config is not an object");
        const auto& lc = o.at("loop_config").get<picojson::object>();
        tc.has_loop_config = true;
        if (has(lc, "core_start")) tc.loop_config.core_start = as_int(lc.at("core_start"), w + ".loop_config.core_start");
        if (has(lc, "core_end")) tc.loop_config.core_end = as_int(lc.at("core_end"), w + ".loop_config.core_end");
        if (has(lc, "num_passes")) tc.loop_config.num_passes = as_int(lc.at("num_passes"), w + ".loop_config.num_passes");
        if (has(lc, "gate_rank")) tc.loop_config.gate_rank = as_int(lc.at("gate_rank"), w + ".loop_config.gate_rank");
        if (has(lc, "is_varloop")) tc.loop_config.is_varloop = as_bool(lc.at("is_varloop"), w + ".loop_config.is_varloop");
    }
}

void parse_v2_vision_config(const picojson::object& o, V2VisionConfig& vc) {
    const std::string w = "vision_config";
    if (has(o, "model_type")) vc.model_type = as_str(o.at("model_type"), w + ".model_type");
    if (has(o, "hidden_size")) vc.hidden_size = as_int(o.at("hidden_size"), w + ".hidden_size");
    if (has(o, "num_hidden_layers")) vc.num_hidden_layers = as_int(o.at("num_hidden_layers"), w + ".num_hidden_layers");
    if (has(o, "num_attention_heads")) vc.num_attention_heads = as_int(o.at("num_attention_heads"), w + ".num_attention_heads");
    if (has(o, "mlp_ratio")) vc.mlp_ratio = as_float(o.at("mlp_ratio"), w + ".mlp_ratio");
    if (has(o, "native_patch_size")) vc.native_patch_size = as_int(o.at("native_patch_size"), w + ".native_patch_size");
    if (has(o, "adapter_merge_size")) vc.adapter_merge_size = as_int(o.at("adapter_merge_size"), w + ".adapter_merge_size");
    if (has(o, "temporal_patch_size")) vc.temporal_patch_size = as_int(o.at("temporal_patch_size"), w + ".temporal_patch_size");
    if (has(o, "posemb_grid_size")) vc.posemb_grid_size = as_int(o.at("posemb_grid_size"), w + ".posemb_grid_size");
    if (has(o, "projection_hidden_dim"))
        vc.projection_hidden_dim = as_int(o.at("projection_hidden_dim"), w + ".projection_hidden_dim");
    if (has(o, "projector_bias")) vc.projector_bias = as_bool(o.at("projector_bias"), w + ".projector_bias");
    if (has(o, "layer_norm_eps")) vc.layer_norm_eps = as_float(o.at("layer_norm_eps"), w + ".layer_norm_eps");
    if (has(o, "text_hidden_size")) vc.text_hidden_size = as_int(o.at("text_hidden_size"), w + ".text_hidden_size");
    if (has(o, "hidden_act")) vc.hidden_act = as_str(o.at("hidden_act"), w + ".hidden_act");
    if (has(o, "num_channels")) vc.num_channels = as_int(o.at("num_channels"), w + ".num_channels");
    if (has(o, "rope_theta")) vc.rope_theta = as_float(o.at("rope_theta"), w + ".rope_theta");
    if (has(o, "rope_parameters") && o.at("rope_parameters").is<picojson::object>()) {
        const auto& rp = o.at("rope_parameters").get<picojson::object>();
        if (has(rp, "rope_theta")) vc.rope_theta = as_float(rp.at("rope_theta"), w + ".rope_parameters.rope_theta");
    }
}

void parse_v2_mtp_config(const picojson::object& o, V2MtpConfig& mc) {
    const std::string w = "model.mtp_config";
    if (has(o, "hidden_size")) mc.hidden_size = as_int(o.at("hidden_size"), w + ".hidden_size");
    if (has(o, "num_hidden_layers")) mc.num_hidden_layers = as_int(o.at("num_hidden_layers"), w + ".num_hidden_layers");
    if (has(o, "num_attention_heads")) mc.num_attention_heads = as_int(o.at("num_attention_heads"), w + ".num_attention_heads");
    if (has(o, "num_key_value_heads")) mc.num_key_value_heads = as_int(o.at("num_key_value_heads"), w + ".num_key_value_heads");
    if (has(o, "head_dim")) mc.head_dim = as_int(o.at("head_dim"), w + ".head_dim");
    if (has(o, "intermediate_size")) mc.intermediate_size = as_int(o.at("intermediate_size"), w + ".intermediate_size");
    if (has(o, "max_position_embeddings"))
        mc.max_position_embeddings = as_i64(o.at("max_position_embeddings"), w + ".max_position_embeddings");
    if (has(o, "rms_norm_eps")) mc.rms_norm_eps = as_float(o.at("rms_norm_eps"), w + ".rms_norm_eps");
    if (has(o, "rope_theta")) mc.rope_theta = as_float(o.at("rope_theta"), w + ".rope_theta");
    if (has(o, "local_layer_ids")) mc.local_layer_ids = as_int_vec(o.at("local_layer_ids"), w + ".local_layer_ids");
    if (has(o, "sliding_window_size")) mc.sliding_window_size = as_int(o.at("sliding_window_size"), w + ".sliding_window_size");
    if (has(o, "block_size")) mc.block_size = as_int(o.at("block_size"), w + ".block_size");
    if (has(o, "markov_rank")) mc.markov_rank = as_int(o.at("markov_rank"), w + ".markov_rank");
    if (has(o, "markov_head_type")) mc.markov_head_type = as_str(o.at("markov_head_type"), w + ".markov_head_type");
    if (has(o, "target_layer_ids")) mc.target_layer_ids = as_int_vec(o.at("target_layer_ids"), w + ".target_layer_ids");
}

bool parse_expert_layer_and_kind(const std::string& name, int& layer_out, bool& is_w13_out) {
    static constexpr const char kPrefix[] = "model.llm.layers.";
    static constexpr size_t kPrefixLen = sizeof(kPrefix) - 1;
    if (name.compare(0, kPrefixLen, kPrefix) != 0) return false;
    size_t pos = kPrefixLen;
    if (pos >= name.size() || name[pos] < '0' || name[pos] > '9') return false;
    int layer = 0;
    while (pos < name.size() && name[pos] >= '0' && name[pos] <= '9') {
        if (layer > 100000) return false;
        layer = layer * 10 + (name[pos] - '0');
        ++pos;
    }
    const std::string tail = name.substr(pos);
    if (tail == ".mlp.experts.w13") {
        layer_out = layer;
        is_w13_out = true;
        return true;
    }
    if (tail == ".mlp.experts.w2") {
        layer_out = layer;
        is_w13_out = false;
        return true;
    }
    return false;
}

RotDesc rot_of(const picojson::value& v, const std::string& where) {
    if (!v.is<picojson::object>()) throw std::runtime_error("yskn: " + where + " is not an object");
    const picojson::object& o = v.get<picojson::object>();
    RotDesc r;
    r.kind = as_str(need(o, "kind", where), where + ".kind");
    if (r.kind == "none") return r;
    r.m = as_int(need(o, "m", where), where + ".m");
    r.sign_seed = as_u64(need(o, "sign_seed", where), where + ".sign_seed");
    r.sign_offset = as_u64(need(o, "sign_offset", where), where + ".sign_offset");
    if (has(o, "qm_off")) r.qm_off = as_u64(o.at("qm_off"), where + ".qm_off");
    if (has(o, "rule")) r.rule = as_str(o.at("rule"), where + ".rule");
    return r;
}

// format.hpp's default rotations of a tensor that names none
RotDesc default_rot(int m, uint64_t offset) {
    RotDesc r;
    r.kind = "H512";
    r.m = m;
    r.sign_seed = 7;
    r.sign_offset = offset;
    r.rule = "mulberry32_7919_13";
    return r;
}

void decode_nvfp4_2d(const uint8_t* weight, const uint8_t* scale, float factor, int64_t rows, int64_t cols, float* out) {
    const auto& e4 = e4m3_table();
    const int64_t nb = cols / 16;
    const int64_t w_stride = cols / 2;
    for (int64_t r = 0; r < rows; ++r) {
        const uint8_t* wr = weight + static_cast<size_t>(r * w_stride);
        const uint8_t* sr = scale + static_cast<size_t>(r * nb);
        float* dst = out + static_cast<size_t>(r * cols);
        for (int64_t b = 0; b < nb; ++b) {
            const float sc = e4[sr[b]];
            const uint8_t* wb = wr + static_cast<size_t>(b * 8);
            float* db = dst + static_cast<size_t>(b * 16);
            for (size_t j = 0; j < 8; ++j) {
                const uint8_t byte = wb[j];
                db[2 * j] = (kE2m1Table[byte & 0x0Fu] * sc) * factor;
                db[2 * j + 1] = (kE2m1Table[byte >> 4] * sc) * factor;
            }
        }
    }
}

void decode_mxfp8_2d(const uint8_t* weight, const uint8_t* scale, int64_t rows, int64_t cols, float* out) {
    const auto& e4 = e4m3_table();
    const auto& exp2 = ue8m0_table();
    const int64_t nb = cols / 32;
    for (int64_t r = 0; r < rows; ++r) {
        const uint8_t* wr = weight + static_cast<size_t>(r * cols);
        const uint8_t* sr = scale + static_cast<size_t>(r * nb);
        float* dst = out + static_cast<size_t>(r * cols);
        for (int64_t b = 0; b < nb; ++b) {
            const float sc = exp2[sr[b]];
            const uint8_t* wb = wr + static_cast<size_t>(b * 32);
            float* db = dst + static_cast<size_t>(b * 32);
            for (int j = 0; j < 32; ++j) db[j] = e4[wb[j]] * sc;
        }
    }
}

}  // namespace

const char* model_kind_name(ModelKind kind) noexcept {
    switch (kind) {
        case ModelKind::Unknown: return "unknown";
        case ModelKind::Qwen35Trellis: return "qwen3_5";
        case ModelKind::Bdraft2Trellis: return "bdraft2";
        case ModelKind::V1Generic: return "v1_generic";
        case ModelKind::Inkling2Text: return "inkling2";
        case ModelKind::Inkling2Vision: return "inkling2_vision";
        case ModelKind::Inkling2Drafter: return "inkling2-drafter";
        case ModelKind::V2Generic: return "v2_generic";
    }
    return "unknown";
}

ModelKind probe_kind(const std::string& path) noexcept {
    try {
        std::ifstream f(path, std::ios::binary);
        char magic[4] = {};
        if (!f.read(magic, 4) || std::memcmp(magic, "YSKN", 4) != 0) return ModelKind::Unknown;
        f.close();
        return Container(path).kind();
    } catch (const std::exception&) {
        return ModelKind::Unknown;
    }
}

const char* v2_encoding_name(V2Encoding enc) noexcept {
    switch (enc) {
        case V2Encoding::Bf16: return "bf16";
        case V2Encoding::F32: return "f32";
        case V2Encoding::Nvfp4: return "nvfp4";
        case V2Encoding::Mxfp8: return "mxfp8";
    }
    return "unknown";
}

const char* v2_part_dtype_name(V2PartDtype dtype) noexcept {
    switch (dtype) {
        case V2PartDtype::Bf16: return "bf16";
        case V2PartDtype::F32: return "f32";
        case V2PartDtype::U8: return "u8";
        case V2PartDtype::E4m3: return "e4m3";
    }
    return "unknown";
}

uint64_t v2_part_dtype_bytes(V2PartDtype dtype) noexcept {
    switch (dtype) {
        case V2PartDtype::Bf16: return 2;
        case V2PartDtype::F32: return 4;
        case V2PartDtype::U8:
        case V2PartDtype::E4m3: return 1;
    }
    return 0;
}

const V2PartDesc* V2TensorDesc::find_part(const std::string& part_name) const {
    for (const V2PartDesc& p : parts)
        if (p.part == part_name) return &p;
    return nullptr;
}

int64_t V2TensorDesc::numel() const {
    int64_t n = 1;
    for (int64_t d : shape) n *= d;
    return n;
}

uint32_t crc32_ieee(const void* data, size_t len, uint32_t seed) noexcept {
    const auto& tbl = crc32_table();
    const auto* p = static_cast<const uint8_t*>(data);
    uint32_t c = ~seed;
    for (size_t i = 0; i < len; ++i) c = tbl[(c ^ p[i]) & 0xFFu] ^ (c >> 8);
    return ~c;
}

std::vector<int8_t> sign_stream(const std::string& rule, uint64_t seed, uint64_t offset, size_t n) {
    std::vector<int8_t> out;
    out.reserve(n);
    if (rule == "splitmix64") {
        uint64_t st = seed;
        for (uint64_t k = 0; k < offset + n; ++k) {
            const uint64_t v = splitmix64(st);
            if (k >= offset) out.push_back((v >> 63) ? 1 : -1);
        }
        return out;
    }
    if (rule == "mulberry32_7919_13") {
        uint32_t s = (uint32_t) seed * 7919u + 13u;
        if (s == 0) s = 0x9e3779b9u;
        for (uint64_t k = 0; k < offset + n; ++k) {
            uint32_t t = (s += 0x6d2b79f5u);
            t = (t ^ (t >> 15)) * (t | 1u);
            t ^= t + (t ^ (t >> 7)) * (t | 61u);
            t ^= t >> 14;
            if (k >= offset) out.push_back(t < 0x80000000u ? -1 : 1);
        }
        return out;
    }
    throw std::runtime_error("yskn: unknown sign rule " + rule);
}

Container::Container(const std::string& path) : file_(std::make_unique<platform::MappedFile>(path)), path_(path) {
    base_ = file_->data();
    size_ = (size_t) file_->size();
    init_from_mapped(path_);
}

Container::Container(const uint8_t* bytes, size_t size) : base_(bytes), size_(size), path_("(memory)") {
    init_from_mapped(path_);
}

void Container::init_from_mapped(const std::string& label) {
    if (base_ == nullptr || size_ < kV1PrefixBytes || std::memcmp(base_, "YSKN", 4) != 0)
        throw std::runtime_error("yskn: " + label + " is not a YSKN container");
    uint32_t ver = 0;
    uint64_t json_len = 0;
    uint64_t data_off = 0;
    uint64_t file_len = 0;
    std::memcpy(&ver, base_ + 4, 4);
    std::memcpy(&json_len, base_ + 8, 8);
    std::memcpy(&data_off, base_ + 16, 8);
    std::memcpy(&file_len, base_ + 24, 8);
    version_ = ver;
    data_offset_ = data_off;

    if (ver == 1) {
        if (json_len > size_ - kV1PrefixBytes)
            throw std::runtime_error("yskn: " + label + ": the header is truncated");
        parse_v1(std::string(reinterpret_cast<const char*>(base_ + kV1PrefixBytes), static_cast<size_t>(json_len)));
        return;
    }
    if (ver == 2) {
        if (size_ < kV2PrefixBytes)
            throw std::runtime_error("yskn: " + label + ": v2 prefix is truncated");
        uint32_t jcrc = 0;
        uint32_t reserved = 0;
        std::memcpy(&jcrc, base_ + 32, 4);
        std::memcpy(&reserved, base_ + 36, 4);
        if (reserved != 0)
            throw std::runtime_error("yskn: " + label + ": non-zero reserved field in v2 prefix");
        if (file_len != static_cast<uint64_t>(size_))
            throw std::runtime_error("yskn: " + label + ": header says " + std::to_string(file_len) +
                                     " bytes, file has " + std::to_string(size_));
        if (json_len > size_ - kV2PrefixBytes || kV2PrefixBytes + json_len > data_off || data_off > size_)
            throw std::runtime_error("yskn: " + label + ": v2 header length or data_offset out of range");
        const uint32_t got_crc = crc32_ieee(base_ + kV2PrefixBytes, static_cast<size_t>(json_len));
        if (got_crc != jcrc)
            throw std::runtime_error("yskn: " + label + ": v2 JSON header CRC-32 mismatch");
        header_crc32_ = jcrc;
        parse_v2(std::string(reinterpret_cast<const char*>(base_ + kV2PrefixBytes), static_cast<size_t>(json_len)));
        return;
    }
    throw std::runtime_error("yskn: " + label + ": version " + std::to_string(ver) + " (versions 1 and 2 are read)");
}

void Container::parse_v1(const std::string& text) {
    picojson::value root;
    const std::string e = picojson::parse(root, quote_long_integers(text));
    if (!e.empty()) throw std::runtime_error("yskn: the header's JSON: " + e);
    if (!root.is<picojson::object>()) throw std::runtime_error("yskn: the header is not a JSON object");
    const picojson::object& j = root.get<picojson::object>();
    const std::string header = "the header";

    const picojson::value& mv = need(j, "model", header);
    if (!mv.is<picojson::object>()) throw std::runtime_error("yskn: \"model\" is not an object");
    const picojson::object& m = mv.get<picojson::object>();
    model_.arch = as_str(need(m, "arch", "model"), "model.arch");
    model_.layers = as_int(need(m, "layers", "model"), "model.layers");
    model_.hidden = as_int(need(m, "hidden", "model"), "model.hidden");
    model_.ffn = as_int(need(m, "ffn", "model"), "model.ffn");
    model_.heads = as_int(need(m, "heads", "model"), "model.heads");
    model_.kv_heads = as_int(need(m, "kv_heads", "model"), "model.kv_heads");
    model_.head_dim = as_int(need(m, "head_dim", "model"), "model.head_dim");
    model_.vocab = as_int(need(m, "vocab", "model"), "model.vocab");
    model_.eps = as_float(need(m, "eps", "model"), "model.eps");
    model_.rope_theta = as_float(need(m, "rope_theta", "model"), "model.rope_theta");
    if (has(m, "tie_embeddings")) {
        if (!m.at("tie_embeddings").is<bool>()) throw std::runtime_error("yskn: model.tie_embeddings is not a bool");
        model_.tie_embeddings = m.at("tie_embeddings").get<bool>();
    }
    if (has(m, "target_layers")) {
        if (!m.at("target_layers").is<picojson::array>()) throw std::runtime_error("yskn: model.target_layers is not an array");
        for (const picojson::value& v : m.at("target_layers").get<picojson::array>())
            model_.target_layers.push_back(as_int(v, "model.target_layers"));
    }
    if (has(m, "block")) model_.block = as_int(m.at("block"), "model.block");
    if (has(m, "mask_token")) model_.mask_token = as_int(m.at("mask_token"), "model.mask_token");
    if (has(m, "window")) model_.window = as_int(m.at("window"), "model.window");
    if (has(m, "top_k")) model_.top_k = as_int(m.at("top_k"), "model.top_k");
    if (has(m, "rank")) model_.rank = as_int(m.at("rank"), "model.rank");
    if (has(m, "layer_types")) {
        if (!m.at("layer_types").is<picojson::array>()) throw std::runtime_error("yskn: model.layer_types is not an array");
        for (const picojson::value& v : m.at("layer_types").get<picojson::array>())
            model_.layer_types.push_back(as_str(v, "model.layer_types"));
    }

    if (model_.arch == "qwen3_5") kind_ = ModelKind::Qwen35Trellis;
    else if (model_.arch == "bdraft2") kind_ = ModelKind::Bdraft2Trellis;
    else kind_ = ModelKind::V1Generic;

    const picojson::value& tv = need(j, "tensors", header);
    if (!tv.is<picojson::array>()) throw std::runtime_error("yskn: \"tensors\" is not an array");
    for (const picojson::value& v : tv.get<picojson::array>()) {
        if (!v.is<picojson::object>()) throw std::runtime_error("yskn: a tensor is not an object");
        const picojson::object& t = v.get<picojson::object>();
        TensorDesc d;
        d.name = as_str(need(t, "name", "a tensor"), "a tensor's name");
        const std::string w = "tensor " + d.name;
        d.role = as_str(need(t, "role", w), w + ".role");
        d.rows = as_int(need(t, "rows", w), w + ".rows");
        d.cols = as_int(need(t, "cols", w), w + ".cols");
        d.physical_rows = has(t, "physical_rows") ? as_int(t.at("physical_rows"), w + ".physical_rows") : d.rows;
        if (has(t, "l")) d.L = as_int(t.at("l"), w + ".l");
        if (has(t, "d")) d.d = as_int(t.at("d"), w + ".d");
        if (has(t, "t")) d.T = as_int(t.at("t"), w + ".t");
        d.bits = as_int(need(t, "bits", w), w + ".bits");
        if (has(t, "start")) d.start = as_str(t.at("start"), w + ".start");
        if (has(t, "layout")) d.layout = as_str(t.at("layout"), w + ".layout");
        d.rot_in = has(t, "rot_in") ? rot_of(t.at("rot_in"), w + ".rot_in") : default_rot(d.cols / kGroup, 0);
        if (t.find("rot_out") != t.end()) {   // present: null or "none" means no output rotation
            if (has(t, "rot_out")) {
                d.rot_out = rot_of(t.at("rot_out"), w + ".rot_out");
                d.has_rot_out = d.rot_out.kind != "none";
            }
        } else if (d.role != "head" && d.role != "embedding") {
            d.rot_out = default_rot(d.rows / kGroup, (uint64_t) d.cols);
            d.has_rot_out = true;
        }
        d.lut_off = as_u64(need(t, "lut_off", w), w + ".lut_off");
        d.scale_off = as_u64(need(t, "scale_off", w), w + ".scale_off");
        d.stream_off = as_u64(need(t, "stream_off", w), w + ".stream_off");
        d.stream_bytes = as_u64(need(t, "stream_bytes", w), w + ".stream_bytes");
        if (has(t, "bias_off")) d.bias_off = as_u64(t.at("bias_off"), w + ".bias_off");
        d.has_rar = has(t, "rar");

        // what YASAKANI's qwen3_5 / bdraft2 v1 format takes (format.hpp's checks and the GPU kernels' 64-row tile)
        const bool rows_ok = d.physical_rows >= d.rows && d.rows > 0 &&
                             (d.role == "embedding" || d.physical_rows % 64 == 0);
        if (d.d != 2 || d.T != kUnit || d.L != kStateBits || !valid_bits(d.bits) || d.cols <= 0 ||
            d.cols % kGroup != 0 || !rows_ok)
            throw std::runtime_error("yskn: " + w + ": a shape or code this reader does not take (l " + std::to_string(d.L) +
                                     ", d " + std::to_string(d.d) + ", t " + std::to_string(d.T) + ", bits " +
                                     std::to_string(d.bits) + ", " + std::to_string(d.rows) + " x " + std::to_string(d.cols) + ")");
        if (d.start != "zero") throw std::runtime_error("yskn: " + w + ": start \"" + d.start + "\" (\"zero\" is read)");
        if (d.layout != "warp" && d.layout != "row") throw std::runtime_error("yskn: " + w + ": layout \"" + d.layout + "\"");
        if (d.layout == "warp" && ((uint64_t) d.physical_rows * (uint64_t) d.seqs()) % 32 != 0)
            throw std::runtime_error("yskn: " + w + ": warp layout needs a multiple of 32 sequences");
        if (d.has_rar) throw std::runtime_error("yskn: " + w + ": per-tile K (rar) is not read");
        if (d.rot_in.kind != "H512" || d.rot_in.m * kGroup != d.cols)
            throw std::runtime_error("yskn: " + w + ": its input rotation is " + d.rot_in.kind + " over " +
                                     std::to_string(d.rot_in.m) + " blocks (H512 over the columns is read)");
        if (d.has_rot_out && (d.rot_out.kind != "H512" || d.rot_out.m * kGroup != d.physical_rows))
            throw std::runtime_error("yskn: " + w + ": its output rotation is " + d.rot_out.kind + " over " +
                                     std::to_string(d.rot_out.m) + " blocks (H512 over the rows is read)");
        const uint64_t want = (uint64_t) d.physical_rows * (uint64_t) d.seqs() * (uint64_t) d.words() * 4u;
        if (d.stream_bytes != want)
            throw std::runtime_error("yskn: " + w + ": stream_bytes " + std::to_string(d.stream_bytes) + ", " +
                                     std::to_string(want) + " expected");
        (void) at(d.lut_off, (uint64_t) kStates * 4u);
        (void) at(d.scale_off, (uint64_t) d.physical_rows * 2u);
        (void) at(d.stream_off, d.stream_bytes);
        tensors_.push_back(d);
    }

    const picojson::value& vv = need(j, "vectors", header);
    if (!vv.is<picojson::array>()) throw std::runtime_error("yskn: \"vectors\" is not an array");
    for (const picojson::value& v : vv.get<picojson::array>()) {
        if (!v.is<picojson::object>()) throw std::runtime_error("yskn: a vector is not an object");
        const picojson::object& o = v.get<picojson::object>();
        VectorDesc d;
        d.name = as_str(need(o, "name", "a vector"), "a vector's name");
        d.off = as_u64(need(o, "off", "vector " + d.name), "vector " + d.name + ".off");
        d.n = (int64_t) as_u64(need(o, "n", "vector " + d.name), "vector " + d.name + ".n");
        if (has(o, "dtype")) d.dtype = as_str(o.at("dtype"), "vector " + d.name + ".dtype");
        const uint64_t es = d.dtype == "f32" || d.dtype == "i32" ? 4 : (d.dtype == "f16" || d.dtype == "bf16") ? 2 : 0;
        if (es == 0) throw std::runtime_error("yskn: vector " + d.name + ": dtype " + d.dtype);
        (void) at(d.off, (uint64_t) d.n * es);
        vectors_.push_back(d);
    }
}

void Container::parse_v2(const std::string& text) {
    picojson::value root;
    const std::string e = picojson::parse(root, quote_long_integers(text));
    if (!e.empty()) throw std::runtime_error("yskn: v2 header JSON: " + e);
    if (!root.is<picojson::object>()) throw std::runtime_error("yskn: v2 header is not a JSON object");
    const picojson::object& j = root.get<picojson::object>();
    const std::string header = "v2 header";

    const std::string fmt = as_str(need(j, "format", header), "format");
    const int ver = as_int(need(j, "version", header), "version");
    if (fmt != "yskn" || ver != 2)
        throw std::runtime_error("yskn: v2 header does not describe a yskn version 2 file");

    alignment_ = has(j, "alignment") ? as_u64(j.at("alignment"), "alignment") : kV2DefaultAlign;
    if (alignment_ == 0) throw std::runtime_error("yskn: v2 alignment must be positive");
    if (data_offset_ % alignment_ != 0)
        throw std::runtime_error("yskn: v2 data_offset is not aligned to header alignment");

    if (has(j, "kind")) v2_model_.header_kind = as_str(j.at("kind"), "kind");
    if (has(j, "text_hidden_size")) v2_model_.header_text_hidden_size = as_int(j.at("text_hidden_size"), "text_hidden_size");
    if (has(j, "source")) {
        if (!j.at("source").is<picojson::object>()) throw std::runtime_error("yskn: source is not an object");
        v2_model_.has_source = true;
        parse_v2_source(j.at("source").get<picojson::object>(), v2_model_.source, "source");
    }
    if (has(j, "vision_config")) {
        if (!j.at("vision_config").is<picojson::object>()) throw std::runtime_error("yskn: vision_config is not an object");
        v2_model_.has_vision_config = true;
        parse_v2_vision_config(j.at("vision_config").get<picojson::object>(), v2_model_.vision_config);
    }

    const picojson::value& mv = need(j, "model", header);
    if (!mv.is<picojson::object>()) throw std::runtime_error("yskn: \"model\" is not an object");
    const picojson::object& m = mv.get<picojson::object>();
    if (has(m, "arch")) v2_model_.arch = as_str(m.at("arch"), "model.arch");
    if (has(m, "model_id")) v2_model_.model_id = as_str(m.at("model_id"), "model.model_id");
    if (has(m, "converter")) v2_model_.converter = as_str(m.at("converter"), "model.converter");
    if (has(m, "scheme") && m.at("scheme").is<picojson::object>()) {
        const auto& sc = m.at("scheme").get<picojson::object>();
        if (has(sc, "name")) v2_model_.scheme_name = as_str(sc.at("name"), "model.scheme.name");
        if (has(sc, "large_matrices"))
            v2_model_.scheme_large_matrices = as_str(sc.at("large_matrices"), "model.scheme.large_matrices");
    }
    if (has(m, "source")) {
        if (!m.at("source").is<picojson::object>()) throw std::runtime_error("yskn: model.source is not an object");
        v2_model_.has_source = true;
        parse_v2_source(m.at("source").get<picojson::object>(), v2_model_.source, "model.source");
    }
    if (has(m, "text_config")) {
        if (!m.at("text_config").is<picojson::object>()) throw std::runtime_error("yskn: model.text_config is not an object");
        v2_model_.has_text_config = true;
        parse_v2_text_config(m.at("text_config").get<picojson::object>(), v2_model_.text_config);
    }
    if (has(m, "mtp_config")) {
        if (!m.at("mtp_config").is<picojson::object>()) throw std::runtime_error("yskn: model.mtp_config is not an object");
        v2_model_.has_mtp_config = true;
        parse_v2_mtp_config(m.at("mtp_config").get<picojson::object>(), v2_model_.mtp_config);
    }
    if (has(m, "fold")) {
        if (!m.at("fold").is<picojson::object>()) throw std::runtime_error("yskn: model.fold is not an object");
        const auto& fo = m.at("fold").get<picojson::object>();
        v2_model_.has_fold = true;
        if (has(fo, "vocab")) v2_model_.fold.vocab = as_int(fo.at("vocab"), "model.fold.vocab");
        if (has(fo, "rank")) v2_model_.fold.rank = as_int(fo.at("rank"), "model.fold.rank");
        if (has(fo, "unembed_encoding"))
            v2_model_.fold.unembed_encoding = as_str(fo.at("unembed_encoding"), "model.fold.unembed_encoding");
        if (has(fo, "unembed_sha256"))
            v2_model_.fold.unembed_sha256 = as_str(fo.at("unembed_sha256"), "model.fold.unembed_sha256");
        if (has(fo, "main_weights"))
            v2_model_.fold.main_weights = as_str(fo.at("main_weights"), "model.fold.main_weights");
    }

    // Structural kind detection strictly from binary metadata (never filename).
    if (v2_model_.header_kind == "inkling2_vision" || v2_model_.arch == "inkling2_vision") {
        kind_ = ModelKind::Inkling2Vision;
        if (!v2_model_.has_vision_config)
            throw std::runtime_error("yskn: inkling2_vision file has no vision_config");
        if (v2_model_.header_text_hidden_size > 0 && v2_model_.vision_config.text_hidden_size > 0 &&
            v2_model_.header_text_hidden_size != v2_model_.vision_config.text_hidden_size)
            throw std::runtime_error("yskn: inkling2_vision text_hidden_size disagrees with vision_config");
    } else if (v2_model_.arch == "inkling2") {
        kind_ = ModelKind::Inkling2Text;
    } else if (v2_model_.arch == "inkling2-drafter") {
        kind_ = ModelKind::Inkling2Drafter;
    } else {
        kind_ = ModelKind::V2Generic;
    }

    // Populate summary ModelDesc fields so generic callers inspecting model() observe accurate dimensions.
    model_.arch = !v2_model_.arch.empty() ? v2_model_.arch : v2_model_.header_kind;
    if (v2_model_.has_text_config) {
        const V2TextConfig& tc = v2_model_.text_config;
        model_.layers = tc.num_hidden_layers;
        model_.hidden = tc.hidden_size;
        model_.ffn = tc.intermediate_size;
        model_.heads = tc.num_attention_heads;
        model_.kv_heads = tc.num_key_value_heads;
        model_.head_dim = tc.head_dim;
        model_.vocab = tc.unpadded_vocab_size > 0 ? tc.unpadded_vocab_size : tc.vocab_size;
        model_.eps = tc.rms_norm_eps;
        model_.window = tc.sliding_window_size;
        model_.top_k = tc.num_experts_per_tok;
    } else if (v2_model_.has_mtp_config) {
        const V2MtpConfig& mc = v2_model_.mtp_config;
        model_.layers = mc.num_hidden_layers;
        model_.hidden = mc.hidden_size;
        model_.ffn = mc.intermediate_size;
        model_.heads = mc.num_attention_heads;
        model_.kv_heads = mc.num_key_value_heads;
        model_.head_dim = mc.head_dim;
        model_.vocab = v2_model_.has_fold ? v2_model_.fold.vocab : 0;
        model_.eps = mc.rms_norm_eps;
        model_.rope_theta = mc.rope_theta;
        model_.target_layers = mc.target_layer_ids;
        model_.block = mc.block_size;
        model_.window = mc.sliding_window_size;
        model_.rank = mc.markov_rank;
    } else if (v2_model_.has_vision_config) {
        const V2VisionConfig& vc = v2_model_.vision_config;
        model_.layers = vc.num_hidden_layers;
        model_.hidden = vc.hidden_size;
        model_.ffn = static_cast<int>(std::llround(static_cast<double>(vc.hidden_size) * static_cast<double>(vc.mlp_ratio)));
        model_.heads = vc.num_attention_heads;
        model_.kv_heads = vc.num_attention_heads;
        model_.head_dim = vc.num_attention_heads > 0 ? vc.hidden_size / vc.num_attention_heads : 0;
        model_.eps = vc.layer_norm_eps;
        model_.rope_theta = vc.rope_theta;
    }

    const picojson::value& tv = need(j, "tensors", header);
    if (!tv.is<picojson::array>()) throw std::runtime_error("yskn: \"tensors\" is not an array");
    const auto& tarr = tv.get<picojson::array>();
    v2_tensors_.reserve(tarr.size());
    v2_index_.reserve(tarr.size());

    struct Span {
        uint64_t begin;
        uint64_t end;
        std::string name;
    };
    std::vector<Span> spans;
    spans.reserve(tarr.size() * 2);

    for (size_t idx = 0; idx < tarr.size(); ++idx) {
        const picojson::value& v = tarr[idx];
        if (!v.is<picojson::object>())
            throw std::runtime_error("yskn: tensor entry " + std::to_string(idx) + " is not an object");
        const picojson::object& t = v.get<picojson::object>();
        V2TensorDesc d;
        d.name = as_str(need(t, "name", "tensor entry " + std::to_string(idx)), "tensor.name");
        if (d.name.empty()) throw std::runtime_error("yskn: empty tensor name at index " + std::to_string(idx));
        const std::string w = "tensor " + d.name;
        if (v2_index_.find(d.name) != v2_index_.end())
            throw std::runtime_error("yskn: tensor " + d.name + " listed twice");

        d.encoding = parse_v2_encoding(as_str(need(t, "encoding", w), w + ".encoding"), w);
        if (has(t, "role")) d.role = as_str(t.at("role"), w + ".role");
        if (has(t, "source")) d.source = as_str(t.at("source"), w + ".source");
        d.shape = as_shape(need(t, "shape", w), w + ".shape");

        if (d.role == "experts") {
            if (d.encoding != V2Encoding::Nvfp4 && d.encoding != V2Encoding::Mxfp8)
                throw std::runtime_error("yskn: " + w + ": experts must use nvfp4 or mxfp8");
            if (d.shape.size() != 3 || d.shape[0] <= 0 || d.shape[1] <= 0 || d.shape[2] <= 0)
                throw std::runtime_error("yskn: " + w + ": experts must have positive 3D shape [E, R, C]");
        }

        const auto expected = expected_v2_parts(d.encoding, d.shape, w);
        const picojson::value& pv = need(t, "parts", w);
        if (!pv.is<picojson::array>()) throw std::runtime_error("yskn: " + w + ".parts is not an array");
        const auto& parr = pv.get<picojson::array>();
        if (parr.size() != expected.size())
            throw std::runtime_error("yskn: " + w + ": expected " + std::to_string(expected.size()) +
                                     " parts, found " + std::to_string(parr.size()));

        std::unordered_map<std::string, V2PartDesc> seen_parts;
        seen_parts.reserve(parr.size());
        for (const picojson::value& item : parr) {
            if (!item.is<picojson::object>()) throw std::runtime_error("yskn: " + w + ": part entry is not an object");
            const picojson::object& po = item.get<picojson::object>();
            V2PartDesc p;
            p.part = as_str(need(po, "part", w), w + ".part");
            const std::string pw = w + " " + p.part;
            if (seen_parts.find(p.part) != seen_parts.end())
                throw std::runtime_error("yskn: " + pw + ": duplicate part");
            p.dtype = parse_v2_part_dtype(as_str(need(po, "dtype", pw), pw + ".dtype"), pw);
            p.shape = as_shape(need(po, "shape", pw), pw + ".shape");
            p.offset = as_u64(need(po, "offset", pw), pw + ".offset");
            p.nbytes = as_u64(need(po, "nbytes", pw), pw + ".nbytes");
            if (has(po, "crc32")) {
                p.crc32 = parse_crc32_hex(as_str(po.at("crc32"), pw + ".crc32"), pw + ".crc32");
                p.has_crc32 = true;
            }
            seen_parts.emplace(p.part, std::move(p));
        }

        d.parts.reserve(expected.size());
        for (const ExpectedPart& ep : expected) {
            const auto it = seen_parts.find(ep.name);
            if (it == seen_parts.end())
                throw std::runtime_error("yskn: " + w + ": missing required part \"" + ep.name + "\"");
            const V2PartDesc& p = it->second;
            const std::string pw = w + " " + p.part;
            const uint64_t want_bytes = checked_shape_bytes(ep.dtype, ep.shape, pw);
            if (p.dtype != ep.dtype || p.shape != ep.shape || p.nbytes != want_bytes)
                throw std::runtime_error("yskn: " + pw + ": dtype, shape, or nbytes do not fit encoding");
            if (p.offset % alignment_ != 0 || p.offset < data_offset_)
                throw std::runtime_error("yskn: " + pw + ": offset not aligned or before data_offset");
            (void) at(p.offset, p.nbytes);
            spans.push_back(Span{p.offset, p.offset + p.nbytes, d.name + "." + p.part});
            d.parts.push_back(p);
        }

        v2_index_.emplace(d.name, v2_tensors_.size());
        v2_tensors_.push_back(std::move(d));
    }

    std::sort(spans.begin(), spans.end(), [](const Span& a, const Span& b) {
        return a.begin < b.begin || (a.begin == b.begin && a.end < b.end);
    });
    for (size_t i = 1; i < spans.size(); ++i) {
        if (spans[i].begin < spans[i - 1].end)
            throw std::runtime_error("yskn: data of " + spans[i - 1].name + " and " + spans[i].name + " overlap");
    }

    build_expert_banks();
}

void Container::build_expert_banks() {
    expert_banks_.clear();
    std::map<int, V2ExpertBank> by_layer;
    for (size_t i = 0; i < v2_tensors_.size(); ++i) {
        const V2TensorDesc& t = v2_tensors_[i];
        if (t.role != "experts") continue;
        int layer = -1;
        bool is_w13 = false;
        if (!parse_expert_layer_and_kind(t.name, layer, is_w13)) continue;
        V2ExpertBank& bank = by_layer[layer];
        bank.layer = layer;
        const int e = static_cast<int>(t.shape[0]);
        const int r = static_cast<int>(t.shape[1]);
        const int c = static_cast<int>(t.shape[2]);
        if (bank.n_experts == 0) bank.n_experts = e;
        else if (bank.n_experts != e)
            throw std::runtime_error("yskn: expert count mismatch on layer " + std::to_string(layer));
        if (is_w13) {
            if (r % 2 != 0) throw std::runtime_error("yskn: " + t.name + " rows must be even (interleaved gate/up)");
            bank.w13_index = i;
            bank.has_w13 = true;
            bank.inter = r / 2;
            bank.hidden = c;
        } else {
            bank.w2_index = i;
            bank.has_w2 = true;
            if (bank.hidden == 0) bank.hidden = r;
            else if (bank.hidden != r)
                throw std::runtime_error("yskn: hidden size mismatch between w13 and w2 on layer " + std::to_string(layer));
            if (bank.inter == 0) bank.inter = c;
            else if (bank.inter != c)
                throw std::runtime_error("yskn: inter size mismatch between w13 and w2 on layer " + std::to_string(layer));
        }
    }
    expert_banks_.reserve(by_layer.size());
    for (const auto& kv : by_layer) expert_banks_.push_back(kv.second);
}

const TensorDesc* Container::find_tensor(const std::string& name) const {
    for (const TensorDesc& t : tensors_)
        if (t.name == name) return &t;
    return nullptr;
}

const VectorDesc* Container::find_vector(const std::string& name) const {
    for (const VectorDesc& v : vectors_)
        if (v.name == name) return &v;
    return nullptr;
}

const V2TensorDesc* Container::find_v2_tensor(const std::string& name) const {
    const auto it = v2_index_.find(name);
    return it == v2_index_.end() ? nullptr : &v2_tensors_[it->second];
}

const V2ExpertBank* Container::find_expert_bank(int layer) const {
    for (const V2ExpertBank& b : expert_banks_)
        if (b.layer == layer) return &b;
    return nullptr;
}

const uint8_t* Container::at(uint64_t off, uint64_t bytes) const {
    if (off > size_ || bytes > size_ - off)
        throw std::runtime_error("yskn: " + path_ + ": a payload at " + std::to_string(off) + " (" + std::to_string(bytes) +
                                 " bytes) lies past the file's end");
    return base_ + off;
}

const uint8_t* Container::part_data(const V2PartDesc& part) const {
    return at(part.offset, part.nbytes);
}

const uint8_t* Container::part_data(const V2TensorDesc& t, const std::string& part_name) const {
    const V2PartDesc* p = t.find_part(part_name);
    if (p == nullptr) throw std::runtime_error("yskn: tensor " + t.name + " has no part \"" + part_name + "\"");
    return part_data(*p);
}

bool Container::verify_part_crc32(const V2PartDesc& part, uint32_t* got_crc) const {
    const uint8_t* ptr = part_data(part);
    const uint32_t crc = crc32_ieee(ptr, static_cast<size_t>(part.nbytes));
    if (got_crc != nullptr) *got_crc = crc;
    return !part.has_crc32 || crc == part.crc32;
}

bool Container::verify_all_crc32(std::string* first_bad_tensor, std::string* first_bad_part) const {
    for (const V2TensorDesc& t : v2_tensors_) {
        for (const V2PartDesc& p : t.parts) {
            if (!verify_part_crc32(p)) {
                if (first_bad_tensor != nullptr) *first_bad_tensor = t.name;
                if (first_bad_part != nullptr) *first_bad_part = p.part;
                return false;
            }
        }
    }
    return true;
}

size_t Container::expert_weight_bytes(const V2TensorDesc& t) const {
    if (t.role != "experts" || t.shape.size() != 3 || t.shape[0] <= 0)
        throw std::runtime_error("yskn: " + t.name + " is not a 3D experts tensor");
    const V2PartDesc* wp = t.find_part("weight");
    if (wp == nullptr) throw std::runtime_error("yskn: " + t.name + " has no weight part");
    return static_cast<size_t>(wp->nbytes / static_cast<uint64_t>(t.shape[0]));
}

size_t Container::expert_scale_bytes(const V2TensorDesc& t) const {
    if (t.role != "experts" || t.shape.size() != 3 || t.shape[0] <= 0)
        throw std::runtime_error("yskn: " + t.name + " is not a 3D experts tensor");
    const V2PartDesc* sp = t.find_part("scale");
    if (sp == nullptr) throw std::runtime_error("yskn: " + t.name + " has no scale part");
    return static_cast<size_t>(sp->nbytes / static_cast<uint64_t>(t.shape[0]));
}

const uint8_t* Container::expert_weight_ptr(const V2TensorDesc& t, int expert) const {
    const size_t stride = expert_weight_bytes(t);
    if (expert < 0 || static_cast<int64_t>(expert) >= t.shape[0])
        throw std::runtime_error("yskn: expert index out of range for " + t.name);
    return part_data(t, "weight") + static_cast<size_t>(expert) * stride;
}

const uint8_t* Container::expert_scale_ptr(const V2TensorDesc& t, int expert) const {
    const size_t stride = expert_scale_bytes(t);
    if (expert < 0 || static_cast<int64_t>(expert) >= t.shape[0])
        throw std::runtime_error("yskn: expert index out of range for " + t.name);
    return part_data(t, "scale") + static_cast<size_t>(expert) * stride;
}

float Container::expert_amax(const V2TensorDesc& t, int expert) const {
    if (t.encoding != V2Encoding::Nvfp4 || t.shape.size() != 3)
        throw std::runtime_error("yskn: " + t.name + " has no per-expert amax");
    if (expert < 0 || static_cast<int64_t>(expert) >= t.shape[0])
        throw std::runtime_error("yskn: expert index out of range for " + t.name);
    float v = 0.0f;
    std::memcpy(&v, part_data(t, "amax") + static_cast<size_t>(expert) * sizeof(float), sizeof(float));
    return v;
}

float Container::dense_nvfp4_amax(const V2TensorDesc& t) const {
    if (t.encoding != V2Encoding::Nvfp4 || t.shape.size() != 2)
        throw std::runtime_error("yskn: " + t.name + " is not a 2D nvfp4 matrix");
    float v = 0.0f;
    std::memcpy(&v, part_data(t, "amax"), sizeof(float));
    return v;
}

float Container::tensor_denominator(const V2TensorDesc& t) const {
    if (t.encoding != V2Encoding::Nvfp4)
        throw std::runtime_error("yskn: " + t.name + " has no nvfp4 denominator");
    float v = 0.0f;
    std::memcpy(&v, part_data(t, "denominator"), sizeof(float));
    return v;
}

std::string Container::unembed_fingerprint(int64_t unpadded_vocab, std::string* encoding_out) const {
    const V2TensorDesc* t = find_v2_tensor("model.llm.unembed.weight");
    if (t == nullptr || t->shape.size() != 2)
        throw std::runtime_error("yskn: missing 2D model.llm.unembed.weight");
    int64_t rows = unpadded_vocab;
    if (rows <= 0) {
        rows = (v2_model_.has_text_config && v2_model_.text_config.unpadded_vocab_size > 0)
                   ? static_cast<int64_t>(v2_model_.text_config.unpadded_vocab_size)
                   : t->shape[0];
    }
    if (rows <= 0 || rows > t->shape[0])
        throw std::runtime_error("yskn: unembed_fingerprint row count out of range");
    const int64_t cols = t->shape[1];
    const std::string enc = v2_encoding_name(t->encoding);
    if (encoding_out != nullptr) *encoding_out = enc;

    Sha256 sha;
    sha.update(enc.data(), enc.size());
    const uint8_t nul = 0;
    sha.update(&nul, 1);
    if (t->encoding == V2Encoding::Bf16) {
        sha.update(part_data(*t, "data"), static_cast<size_t>(rows * cols * 2));
    } else if (t->encoding == V2Encoding::F32) {
        sha.update(part_data(*t, "data"), static_cast<size_t>(rows * cols * 4));
    } else if (t->encoding == V2Encoding::Nvfp4) {
        sha.update(part_data(*t, "weight"), static_cast<size_t>(rows * (cols / 2)));
        sha.update(part_data(*t, "scale"), static_cast<size_t>(rows * (cols / 16)));
        const float factor = dense_nvfp4_amax(*t) / tensor_denominator(*t);
        uint8_t fb[4]{};
        std::memcpy(fb, &factor, 4);
        sha.update(fb, 4);
    } else {
        sha.update(part_data(*t, "weight"), static_cast<size_t>(rows * cols));
        sha.update(part_data(*t, "scale"), static_cast<size_t>(rows * (cols / 32)));
    }
    return sha.hex_digest();
}

const uint16_t* Container::lut16(const TensorDesc& t) const {
    return reinterpret_cast<const uint16_t*>(at(t.lut_off, (uint64_t) kStates * 4u));
}
const uint16_t* Container::scale16(const TensorDesc& t) const {
    return reinterpret_cast<const uint16_t*>(at(t.scale_off, (uint64_t) t.physical_rows * 2u));
}
const uint32_t* Container::stream(const TensorDesc& t) const {
    return reinterpret_cast<const uint32_t*>(at(t.stream_off, t.stream_bytes));
}

void Container::unit_words(const TensorDesc& t, int r, int s, uint32_t* out) const {
    const uint32_t* w = stream(t);
    const int wps = t.words();
    if (t.layout == "row") {
        std::memcpy(out, w + ((size_t) r * t.seqs() + s) * wps, (size_t) wps * 4);
        return;
    }
    // repack.cu's warp layout: pair q = s * rows + r, 32 pairs a tile, each pair's words in 16-byte chunks interleaved
    const size_t q = (size_t) s * t.physical_rows + r, tile = q / 32, lane = q % 32;
    for (int k = 0; k < wps; ++k) out[k] = w[((tile * (size_t) (wps / 4) + (size_t) (k / 4)) * 32 + lane) * 4 + (size_t) (k % 4)];
}

void decode_v2_f32(const Container& c, const V2TensorDesc& t, float* out) {
    if (t.encoding == V2Encoding::F32) {
        const V2PartDesc* p = t.find_part("data");
        if (p == nullptr) throw std::runtime_error("yskn: " + t.name + " has no data part");
        std::memcpy(out, c.part_data(*p), static_cast<size_t>(p->nbytes));
        return;
    }
    if (t.encoding == V2Encoding::Bf16) {
        const V2PartDesc* p = t.find_part("data");
        if (p == nullptr) throw std::runtime_error("yskn: " + t.name + " has no data part");
        const auto* src = reinterpret_cast<const uint16_t*>(c.part_data(*p));
        const int64_t n = t.numel();
        for (int64_t i = 0; i < n; ++i) out[i] = strata::kernels::f32_from_bf16(src[i]);
        return;
    }
    if (t.shape.size() == 2) {
        decode_v2_rows_f32(c, t, 0, t.shape[0], out);
        return;
    }
    if (t.shape.size() == 3) {
        const int64_t e_count = t.shape[0];
        const int64_t mat_elems = t.shape[1] * t.shape[2];
        for (int64_t e = 0; e < e_count; ++e) {
            decode_v2_expert_f32(c, t, static_cast<int>(e), out + static_cast<size_t>(e * mat_elems));
        }
        return;
    }
    throw std::runtime_error("yskn: unsupported rank for " + t.name);
}

void decode_v2_rows_f32(const Container& c, const V2TensorDesc& t, int64_t row_begin, int64_t row_count, float* out) {
    if (t.shape.size() != 2) throw std::runtime_error("yskn: decode_v2_rows_f32 expects 2D tensor: " + t.name);
    if (row_begin < 0 || row_count < 0 || row_begin + row_count > t.shape[0])
        throw std::runtime_error("yskn: row range out of bounds for " + t.name);
    if (row_count == 0) return;
    const int64_t cols = t.shape[1];
    if (t.encoding == V2Encoding::F32) {
        const uint8_t* src = c.part_data(t, "data") + static_cast<size_t>(row_begin * cols * 4);
        std::memcpy(out, src, static_cast<size_t>(row_count * cols * 4));
        return;
    }
    if (t.encoding == V2Encoding::Bf16) {
        const auto* src = reinterpret_cast<const uint16_t*>(c.part_data(t, "data")) + static_cast<size_t>(row_begin * cols);
        const int64_t n = row_count * cols;
        for (int64_t i = 0; i < n; ++i) out[i] = strata::kernels::f32_from_bf16(src[i]);
        return;
    }
    if (t.encoding == V2Encoding::Nvfp4) {
        const uint8_t* w = c.part_data(t, "weight") + static_cast<size_t>(row_begin * (cols / 2));
        const uint8_t* s = c.part_data(t, "scale") + static_cast<size_t>(row_begin * (cols / 16));
        const float factor = c.dense_nvfp4_amax(t) / c.tensor_denominator(t);
        decode_nvfp4_2d(w, s, factor, row_count, cols, out);
        return;
    }
    const uint8_t* w = c.part_data(t, "weight") + static_cast<size_t>(row_begin * cols);
    const uint8_t* s = c.part_data(t, "scale") + static_cast<size_t>(row_begin * (cols / 32));
    decode_mxfp8_2d(w, s, row_count, cols, out);
}

void decode_v2_expert_f32(const Container& c, const V2TensorDesc& t, int expert, float* out) {
    if (t.shape.size() != 3 || (t.encoding != V2Encoding::Nvfp4 && t.encoding != V2Encoding::Mxfp8))
        throw std::runtime_error("yskn: decode_v2_expert_f32 expects 3D packed expert tensor: " + t.name);
    if (expert < 0 || static_cast<int64_t>(expert) >= t.shape[0])
        throw std::runtime_error("yskn: expert index out of range for " + t.name);
    const int64_t rows = t.shape[1];
    const int64_t cols = t.shape[2];
    if (t.encoding == V2Encoding::Nvfp4) {
        const uint8_t* w = c.part_data(t, "weight") + static_cast<size_t>(expert) * static_cast<size_t>(rows * (cols / 2));
        const uint8_t* s = c.part_data(t, "scale") + static_cast<size_t>(expert) * static_cast<size_t>(rows * (cols / 16));
        const float factor = c.expert_amax(t, expert) / c.tensor_denominator(t);
        decode_nvfp4_2d(w, s, factor, rows, cols, out);
        return;
    }
    const uint8_t* w = c.part_data(t, "weight") + static_cast<size_t>(expert) * static_cast<size_t>(rows * cols);
    const uint8_t* s = c.part_data(t, "scale") + static_cast<size_t>(expert) * static_cast<size_t>(rows * (cols / 32));
    decode_mxfp8_2d(w, s, rows, cols, out);
}

void lut8_tau(const Container& c, const TensorDesc& t, std::vector<uint16_t>& lut8, std::vector<float>& tau) {
    const uint16_t* l16 = c.lut16(t);
    const uint16_t* s16 = c.scale16(t);
    float mx = 0.f;
    for (int i = 0; i < 2 * kStates; ++i) mx = std::max(mx, std::fabs(h2f(l16[i])));
    const float gamma = mx / 127.f;
    lut8.assign(kStates, 0);
    for (size_t s = 0; s < (size_t) kStates; ++s) {
        int q0 = gamma > 0.f ? (int) std::nearbyint(h2f(l16[2 * s]) / gamma) : 0;
        int q1 = gamma > 0.f ? (int) std::nearbyint(h2f(l16[2 * s + 1]) / gamma) : 0;
        q0 = std::clamp(q0, -127, 127);
        q1 = std::clamp(q1, -127, 127);
        lut8[s] = (uint16_t) ((uint8_t) (int8_t) q0 | ((uint16_t) (uint8_t) (int8_t) q1 << 8));
    }
    tau.resize((size_t) t.physical_rows);
    for (int r = 0; r < t.physical_rows; ++r) tau[(size_t) r] = h2f(s16[r]) * gamma;
}

void row_rotated(const Container& c, const TensorDesc& t, int r, float* out) {
    const uint16_t* l16 = c.lut16(t);
    const float sc = h2f(c.scale16(t)[r]);
    std::vector<uint32_t> w((size_t) t.words());
    for (int s = 0; s < t.seqs(); ++s) {
        c.unit_words(t, r, s, w.data());
        for (int j = 0; j < kSteps; ++j) {
            const size_t st = unit_state(w.data(), t.bits, j);
            const size_t idx = (size_t) s * (size_t) kUnit + 2u * (size_t) j;
            out[idx] = h2f(l16[2 * st]) * sc;
            out[idx + 1] = h2f(l16[2 * st + 1]) * sc;
        }
    }
}

void fwht512(float* x, size_t n) {
    // the shared CPU rotation (cpu/hadamard.hpp, the APR experts' own): the same Sylvester order and 1 / sqrt(512)
    // scale (the float this file's literal was), no signs (the caller applies them)
    strata::kernels::cpu::hadamard_rotate(x, (int) n, kGroup, nullptr);
}

void embedding_row(const Container& c, const TensorDesc& t, const std::vector<const TensorDesc*>& extra,
                   const std::vector<int8_t>& signs_in, int v, float* out) {
    row_rotated(c, t, v, out);
    if (!extra.empty()) {
        std::vector<float> r((size_t) t.cols);
        for (const TensorDesc* e : extra) {
            row_rotated(c, *e, v, r.data());
            for (int i = 0; i < t.cols; ++i) out[i] += r[(size_t) i];
        }
    }
    fwht512(out, (size_t) t.cols);
    for (int i = 0; i < t.cols; ++i) out[i] *= (float) signs_in[(size_t) i];
}

void quantize_rotated(const float* x, const std::vector<int8_t>& signs_in, int n, int8_t* q, float* alpha) {
    std::vector<float> v((size_t) n);
    for (int i = 0; i < n; ++i) v[(size_t) i] = x[i] * (float) signs_in[(size_t) i];
    fwht512(v.data(), (size_t) n);
    for (int g = 0; g < n / kGroup; ++g) {
        float amax = 0.f;
        for (int i = g * kGroup; i < (g + 1) * kGroup; ++i) {
            v[(size_t) i] = round_f16(v[(size_t) i]);
            amax = std::max(amax, std::fabs(v[(size_t) i]));
        }
        const float a = amax / 127.f;
        alpha[g] = a;
        for (int i = g * kGroup; i < (g + 1) * kGroup; ++i) {
            int qi = a > 0.f ? (int) std::nearbyint(v[(size_t) i] / a) : 0;
            q[i] = (int8_t) std::clamp(qi, -127, 127);
        }
    }
}

void gemv_reference(const Container& c, const TensorDesc& t, const float* x, float* y) {
    const int N = t.physical_rows, K = t.cols, G = K / kGroup;
    std::vector<uint16_t> lut8;
    std::vector<float> tau;
    lut8_tau(c, t, lut8, tau);
    const std::vector<int8_t> sin = sign_stream(t.rot_in.rule, t.rot_in.sign_seed, t.rot_in.sign_offset, (size_t) K);
    std::vector<int8_t> q((size_t) K);
    std::vector<float> alpha((size_t) G);
    quantize_rotated(x, sin, K, q.data(), alpha.data());
    float amax = 0.f;
    for (float a : alpha) amax = std::max(amax, a);
    const float factor = ks::fixed_factor(amax);
    std::vector<int64_t> fixed((size_t) G);
    for (int g = 0; g < G; ++g) fixed[(size_t) g] = ks::fixed_scale(alpha[(size_t) g], factor);
    std::vector<uint32_t> w((size_t) t.words());
    for (int r = 0; r < N; ++r) {
        int64_t acc = 0;
        for (int g = 0; g < G; ++g) {
            int32_t dot = 0;
            for (int s = 2 * g; s < 2 * g + 2; ++s) {
                c.unit_words(t, r, s, w.data());
                for (int j = 0; j < kSteps; ++j) {
                    const uint16_t p = lut8[unit_state(w.data(), t.bits, j)];
                    const size_t qi = (size_t) s * (size_t) kUnit + 2u * (size_t) j;
                    dot += (int32_t) (int8_t) (p & 0xFF) * q[qi];
                    dot += (int32_t) (int8_t) (p >> 8) * q[qi + 1];
                }
            }
            acc += ks::group_term(dot, fixed[(size_t) g]);
        }
        y[r] = ks::finish(acc, amax, tau[(size_t) r]);
    }
    if (t.has_rot_out) {
        const std::vector<int8_t> so = sign_stream(t.rot_out.rule, t.rot_out.sign_seed, t.rot_out.sign_offset, (size_t) N);
        fwht512(y, (size_t) N);
        for (int r = 0; r < N; ++r) y[r] *= (float) so[(size_t) r];
    }
}

std::vector<uint32_t> device_order(const Container& c, const TensorDesc& t) {
    const int N = t.physical_rows, S = t.seqs(), wps = t.words(), chunks = wps / 4;
    std::vector<uint32_t> out((size_t) N * S * wps);
    std::vector<uint32_t> w((size_t) wps);
    for (int s = 0; s < S; ++s)
        for (int r = 0; r < N; ++r) {
            c.unit_words(t, r, s, w.data());
            for (int k = 0; k < chunks; ++k)
                std::memcpy(&out[(((size_t) s * chunks + k) * N + r) * 4], &w[(size_t) k * 4], 16);
        }
    return out;
}

std::vector<uint32_t> row_order(const Container& c, const TensorDesc& t) {
    const int N = t.physical_rows, S = t.seqs(), wps = t.words();
    std::vector<uint32_t> out((size_t) N * S * wps);
    for (int r = 0; r < N; ++r)
        for (int s = 0; s < S; ++s)
            c.unit_words(t, r, s, &out[((size_t) r * S + s) * wps]);
    return out;
}

}  // namespace strata::yskn
