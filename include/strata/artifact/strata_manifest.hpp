// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/artifact/strata_manifest.hpp - standalone .strata v1.1 manifest parser & section SHA-256 verifier
// for the unified PlainModel engine (no src/inkling2/ dependency).
#pragma once

#include "strata/artifact/model_spec.hpp"
#include "strata/artifact/strata_reader.hpp"
#include "strata/kernels/strata_experts.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::artifact {

inline bool is_strata_file(const std::string& path) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) return false;
    unsigned char magic[8] = {};
    const bool ok = std::fread(magic, 1, 8, f) == 8 && std::memcmp(magic, "STRATA\0\x01", 8) == 0;
    std::fclose(f);
    return ok;
}

struct StrataTensorMeta {
    std::string name;
    int32_t fmt = strata::kernels::kStrataFmtF32;
    std::vector<int64_t> shape;
    uint64_t off = 0;
    uint64_t bytes = 0;
    const uint8_t* dev_ptr = nullptr;

    int64_t rows() const { return shape.size() > 1 ? shape[0] : 1; }
    int64_t cols() const { return shape.empty() ? 0 : shape.back(); }
};

struct StrataManifest {
    std::string format;
    std::string build;
    std::string arch;
    ModelSpec spec;
    int32_t eos_token_id = 200006;
    int32_t eot_token_id = 199999;
    int32_t image_token_id = 200054;
    bool has_dspark = false;
    std::unordered_map<std::string, StrataTensorMeta> trunk;
    std::unordered_map<std::string, StrataTensorMeta> dspark;
};

namespace manifest_detail {

struct JsonVal {
    enum Kind { Null, Bool, Int, Double, Str, Arr, Obj };
    Kind kind = Null;
    bool b = false;
    int64_t iv = 0;
    double dv = 0.0;
    std::string sv;
    std::vector<JsonVal> av;
    std::map<std::string, JsonVal> ov;

    int64_t as_i64(int64_t def = 0) const {
        if (kind == Int) return iv;
        if (kind == Double) return (int64_t) dv;
        if (kind == Bool) return b ? 1 : 0;
        return def;
    }
    double as_f64(double def = 0.0) const {
        if (kind == Double) return dv;
        if (kind == Int) return (double) iv;
        return def;
    }
    const JsonVal* get(const std::string& k) const {
        if (kind != Obj) return nullptr;
        auto it = ov.find(k);
        return it == ov.end() ? nullptr : &it->second;
    }
    const JsonVal& at(const std::string& k) const {
        const JsonVal* p = get(k);
        if (!p) throw std::runtime_error("missing JSON key '" + k + "'");
        return *p;
    }
};

struct JsonParser {
    const char* s = nullptr;
    size_t n = 0;
    size_t i = 0;

    void ws() {
        while (i < n && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
    }
    char peek() { ws(); return i < n ? s[i] : '\0'; }
    void expect(char c) {
        ws();
        if (i >= n || s[i] != c) throw std::runtime_error(std::string("expected '") + c + "'");
        ++i;
    }
    std::string parse_str() {
        expect('"');
        std::string out;
        while (i < n) {
            const char c = s[i++];
            if (c == '"') return out;
            if (c == '\\') {
                if (i >= n) throw std::runtime_error("truncated escape");
                const char e = s[i++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (i + 4 > n) throw std::runtime_error("truncated \\u");
                        unsigned cp = 0;
                        for (int k = 0; k < 4; ++k) {
                            const char h = s[i++];
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= (unsigned) (h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= (unsigned) (h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') cp |= (unsigned) (h - 'A' + 10);
                        }
                        if (cp < 0x80) out.push_back((char) cp);
                        else if (cp < 0x800) {
                            out.push_back((char) (0xC0 | (cp >> 6)));
                            out.push_back((char) (0x80 | (cp & 0x3F)));
                        } else {
                            out.push_back((char) (0xE0 | (cp >> 12)));
                            out.push_back((char) (0x80 | ((cp >> 6) & 0x3F)));
                            out.push_back((char) (0x80 | (cp & 0x3F)));
                        }
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("unterminated string");
    }
    JsonVal parse_val() {
        const char c = peek();
        if (c == '"') {
            JsonVal v; v.kind = JsonVal::Str; v.sv = parse_str(); return v;
        }
        if (c == '{') {
            ++i;
            JsonVal v; v.kind = JsonVal::Obj;
            if (peek() == '}') { ++i; return v; }
            for (;;) {
                std::string k = parse_str();
                expect(':');
                v.ov.emplace(std::move(k), parse_val());
                if (peek() == ',') { ++i; continue; }
                expect('}');
                return v;
            }
        }
        if (c == '[') {
            ++i;
            JsonVal v; v.kind = JsonVal::Arr;
            if (peek() == ']') { ++i; return v; }
            for (;;) {
                v.av.push_back(parse_val());
                if (peek() == ',') { ++i; continue; }
                expect(']');
                return v;
            }
        }
        if (c == 't' && i + 4 <= n && std::memcmp(s + i, "true", 4) == 0) {
            i += 4; JsonVal v; v.kind = JsonVal::Bool; v.b = true; return v;
        }
        if (c == 'f' && i + 5 <= n && std::memcmp(s + i, "false", 5) == 0) {
            i += 5; JsonVal v; v.kind = JsonVal::Bool; v.b = false; return v;
        }
        if (c == 'n' && i + 4 <= n && std::memcmp(s + i, "null", 4) == 0) {
            i += 4; return JsonVal{};
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            const size_t start = i;
            if (s[i] == '-') ++i;
            while (i < n && s[i] >= '0' && s[i] <= '9') ++i;
            bool flt = false;
            if (i < n && s[i] == '.') { flt = true; ++i; while (i < n && s[i] >= '0' && s[i] <= '9') ++i; }
            if (i < n && (s[i] == 'e' || s[i] == 'E')) {
                flt = true; ++i;
                if (i < n && (s[i] == '+' || s[i] == '-')) ++i;
                while (i < n && s[i] >= '0' && s[i] <= '9') ++i;
            }
            const std::string tok(s + start, i - start);
            JsonVal v;
            if (flt) { v.kind = JsonVal::Double; v.dv = std::strtod(tok.c_str(), nullptr); }
            else { v.kind = JsonVal::Int; v.iv = std::strtoll(tok.c_str(), nullptr, 10); }
            return v;
        }
        throw std::runtime_error("unexpected JSON character");
    }
};

inline int32_t strata_fmt_from_string(const std::string& s) {
    using namespace strata::kernels;
    if (s == "F32" || s == "float32") return kStrataFmtF32;
    if (s == "BF16" || s == "bfloat16") return kStrataFmtBf16;
    if (s == "Q8_ROW") return kStrataFmtQ8Row;
    if (s == "S2_K") return kStrataFmtS2;
    if (s == "S3_K") return kStrataFmtS3;
    if (s == "S4_K") return kStrataFmtS4;
    if (s == "S5_K") return kStrataFmtS5;
    if (s == "S6_K") return kStrataFmtS6;
    if (s == "S8_K") return kStrataFmtS8;
    if (s == "SF4") return kStrataFmtSf4;
    if (s == "MX8") return kStrataFmtMx8;
    return -1;
}

struct Sha256 {
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    uint64_t total_bits = 0;
    uint8_t buf[64]{};
    size_t buf_len = 0;

    static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }

    void compress(const uint8_t b[64]) {
        static constexpr uint32_t K[64] = {
            0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
            0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
            0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
            0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
            0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
            0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
            0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
            0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u,
        };
        uint32_t w[64];
        for (size_t i = 0; i < 16; ++i)
            w[i] = (uint32_t(b[4 * i]) << 24) | (uint32_t(b[4 * i + 1]) << 16) |
                   (uint32_t(b[4 * i + 2]) << 8) | uint32_t(b[4 * i + 3]);
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], bb = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = hh + S1 + ch + K[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & bb) ^ (a & c) ^ (bb & c);
            const uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1; d = c; c = bb; bb = a; a = t1 + t2;
        }
        h[0] += a; h[1] += bb; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

    void update(const uint8_t* data, size_t len) {
        total_bits += (uint64_t) len * 8u;
        size_t i = 0;
        if (buf_len > 0) {
            const size_t take = std::min(len, 64 - buf_len);
            std::memcpy(buf + buf_len, data, take);
            buf_len += take;
            i += take;
            if (buf_len == 64) { compress(buf); buf_len = 0; }
        }
        while (i + 64 <= len) { compress(data + i); i += 64; }
        if (i < len) { buf_len = len - i; std::memcpy(buf, data + i, buf_len); }
    }

    std::array<uint8_t, 32> finish() {
        buf[buf_len++] = 0x80;
        if (buf_len > 56) {
            std::memset(buf + buf_len, 0, 64 - buf_len);
            compress(buf);
            buf_len = 0;
        }
        std::memset(buf + buf_len, 0, 56 - buf_len);
        for (int i = 0; i < 8; ++i) buf[56 + i] = (uint8_t) ((total_bits >> (56 - 8 * i)) & 0xFFu);
        compress(buf);
        std::array<uint8_t, 32> out{};
        for (int i = 0; i < 8; ++i) {
            out[4 * i + 0] = (uint8_t) ((h[i] >> 24) & 0xFFu);
            out[4 * i + 1] = (uint8_t) ((h[i] >> 16) & 0xFFu);
            out[4 * i + 2] = (uint8_t) ((h[i] >> 8) & 0xFFu);
            out[4 * i + 3] = (uint8_t) (h[i] & 0xFFu);
        }
        return out;
    }
};

}  // namespace manifest_detail

inline bool parse_strata_manifest(const std::string& json_text, StrataManifest& out, std::string& err) {
    using namespace manifest_detail;
    try {
        JsonParser p{json_text.data(), json_text.size(), 0};
        const JsonVal root = p.parse_val();
        out = StrataManifest{};
        if (const JsonVal* v = root.get("format"); v && v->kind == JsonVal::Str) out.format = v->sv;
        if (const JsonVal* v = root.get("build"); v && v->kind == JsonVal::Str) out.build = v->sv;
        if (const JsonVal* v = root.get("arch"); v && v->kind == JsonVal::Str) out.arch = v->sv;

        const JsonVal& cfg = root.at("config");
        const JsonVal& tc = cfg.at("text_config");
        ModelSpec& s = out.spec;
        s.arch = ModelArch::Inkling2Loop;
        s.arch_name = out.arch.empty() ? "inkling2_loop" : out.arch;
        s.n_layer = tc.at("num_hidden_layers").as_i64();
        s.n_embd = tc.at("hidden_size").as_i64();
        s.n_ff_exp = tc.at("intermediate_size").as_i64();
        s.n_head = tc.at("num_attention_heads").as_i64();
        const int64_t n_kv = tc.at("num_key_value_heads").as_i64();
        s.n_head_kv.assign((size_t) s.n_layer, n_kv);
        s.key_length = tc.at("head_dim").as_i64();
        s.value_length = s.key_length;
        s.relative_length = tc.get("d_rel") ? tc.get("d_rel")->as_i64(16) : 16;
        s.relative_extent = tc.get("rel_extent") ? tc.get("rel_extent")->as_i64(1024) : 1024;
        s.swa_window = tc.get("sliding_window_size") ? tc.get("sliding_window_size")->as_i64(1024) : 1024;
        s.sconv_l_cache = tc.get("sconv_kernel_size") ? tc.get("sconv_kernel_size")->as_i64(4) : 4;
        s.attn_res_block = tc.get("n_layers_per_attn_res_block") ? tc.get("n_layers_per_attn_res_block")->as_i64(6) : 6;
        s.n_expert = tc.get("n_routed_experts") ? tc.get("n_routed_experts")->as_i64(128) : 128;
        s.n_expert_used = tc.get("num_experts_per_tok") ? tc.get("num_experts_per_tok")->as_i64(8) : 8;
        s.gating = ExpertGating::Sigmoid;
        s.expert_gate_bias = true;
        s.expert_weights_scale = tc.get("route_scale") ? tc.get("route_scale")->as_f64(8.0) : 8.0;
        s.vocab_padded = tc.get("vocab_size") ? tc.get("vocab_size")->as_i64() : 0;
        s.vocab_unpadded = tc.get("unpadded_vocab_size") ? tc.get("unpadded_vocab_size")->as_i64(s.vocab_padded)
                                                         : s.vocab_padded;
        s.context_length = tc.get("model_max_length") ? tc.get("model_max_length")->as_i64(1048576) : 1048576;
        s.rms_eps = tc.get("rms_norm_eps") ? tc.get("rms_norm_eps")->as_f64(1e-6) : 1e-6;
        s.qk_clip = tc.get("qk_l2_clip_threshold") ? tc.get("qk_l2_clip_threshold")->as_f64(22.627416997969522)
                                                   : 22.627416997969522;
        s.relative_clip = tc.get("rel_l2_clip_threshold") ? tc.get("rel_l2_clip_threshold")->as_f64(8.0) : 8.0;
        s.log_scale_floor = tc.get("log_scaling_n_floor") ? tc.get("log_scaling_n_floor")->as_i64(8192) : 8192;
        s.log_scale_alpha = tc.get("log_scaling_alpha") ? tc.get("log_scaling_alpha")->as_f64(0.1) : 0.1;
        s.situ_beta = tc.get("mlp_gate_softcap") ? tc.get("mlp_gate_softcap")->as_f64(4.0) : 4.0;
        s.situ_linear_beta = tc.get("mlp_up_softcap") ? tc.get("mlp_up_softcap")->as_f64(25.0) : 25.0;
        s.final_logit_softcap = tc.get("final_logit_softcapping") ? tc.get("final_logit_softcapping")->as_f64(30.0) : 30.0;
        if (const JsonVal* v = cfg.get("eos_token_id")) out.eos_token_id = (int32_t) v->as_i64(out.eos_token_id);
        if (const JsonVal* v = tc.get("eos_token_id")) out.eos_token_id = (int32_t) v->as_i64(out.eos_token_id);
        if (const JsonVal* v = cfg.get("image_token_id")) out.image_token_id = (int32_t) v->as_i64(out.image_token_id);

        if (const JsonVal* lc = tc.get("loop_config")) {
            s.loop_start = lc->at("core_start").as_i64();
            s.loop_end = lc->at("core_end").as_i64();
            s.loop_count = lc->at("num_passes").as_i64();
            s.loop_gate_rank = lc->at("gate_rank").as_i64();
        }
        s.swa.assign((size_t) s.n_layer, false);
        s.recurrent.assign((size_t) s.n_layer, false);
        if (const JsonVal* loc = tc.get("local_layer_ids"); loc && loc->kind == JsonVal::Arr) {
            for (const JsonVal& x : loc->av) {
                const int64_t id = x.as_i64(-1);
                if (id >= 0 && id < s.n_layer) s.swa[(size_t) id] = true;
            }
        }

        auto read_tensors = [&](const char* key, std::unordered_map<std::string, StrataTensorMeta>& dst) -> bool {
            const JsonVal* arr = root.get(key);
            if (!arr || arr->kind != JsonVal::Arr) return true;
            for (const JsonVal& t : arr->av) {
                StrataTensorMeta m;
                m.name = t.at("name").sv;
                m.fmt = strata_fmt_from_string(t.at("format").sv);
                if (m.fmt < 0) {
                    err = "manifest: unknown tensor format '" + t.at("format").sv + "' for " + m.name;
                    return false;
                }
                for (const JsonVal& d : t.at("shape").av) m.shape.push_back(d.as_i64());
                m.off = (uint64_t) t.at("offset").as_i64();
                m.bytes = (uint64_t) t.at("bytes").as_i64();
                dst[m.name] = std::move(m);
            }
            return true;
        };
        if (!read_tensors("trunk_tensors", out.trunk) || !read_tensors("dspark_tensors", out.dspark)) return false;
        out.has_dspark = !out.dspark.empty();
        return true;
    } catch (const std::exception& e) {
        err = std::string("manifest: ") + e.what();
        return false;
    }
}

inline bool verify_strata_sections(const StrataFileReader& rd, std::string& err, bool verify_section4 = true) {
    std::vector<uint8_t> chunk(8u << 20);
    for (int sid = 0; sid < STRATA_NUM_SECTIONS; ++sid) {
        if (sid == 4 && !verify_section4) continue;
        const auto& sec = rd.header().sections[sid];
        if (sec.byte_length == 0) continue;
        manifest_detail::Sha256 h;
        uint64_t rem = sec.byte_length;
        uint64_t off = sec.file_offset;
        while (rem > 0) {
            const size_t n = (size_t) std::min<uint64_t>(rem, chunk.size());
            if (!rd.read_at(off, chunk.data(), n, err)) return false;
            h.update(chunk.data(), n);
            off += n;
            rem -= n;
        }
        const auto digest = h.finish();
        if (std::memcmp(digest.data(), sec.sha256, 32) != 0) {
            err = "SHA-256 mismatch in Section " + std::to_string(sid);
            return false;
        }
    }
    return true;
}

}  // namespace strata::artifact
