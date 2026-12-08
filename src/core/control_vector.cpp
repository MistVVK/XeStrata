// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/core/control_vector.cpp - see control_vector.hpp.  Moved from generate.cpp and plain_generate.cpp, the
// loading and the tables one; the wording of the two engines' warnings kept as their arguments.

#include "strata/core/control_vector.hpp"

#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/cvec.hpp"
#include "strata/platform/env.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <tuple>

namespace strata::core {
namespace {

std::string ascii_lower(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) out.push_back((char) std::tolower(c));
    return out;
}

const char* match_uncensored_marker(const std::string& text) {
    if (text.empty()) return nullptr;
    const std::string lo = ascii_lower(text);
    static constexpr const char* kMarkers[] = {
        "abliterat",
        "uncensor",
        "heretic",
        "usuzumi",
        "obliterat",
        "decensor",
        "refusal-free",
        "refusal_free",
        "norefusal",
    };
    for (const char* m : kMarkers) {
        if (lo.find(m) != std::string::npos) return m;
    }
    return nullptr;
}

bool parse_nonneg_int(const char* s, long& out) {
    if (s == nullptr || s[0] == '\0') return false;
    for (const unsigned char* p = reinterpret_cast<const unsigned char*>(s); *p; ++p) {
        if (!std::isdigit(*p)) return false;
    }
    char* end = nullptr;
    out = std::strtol(s, &end, 10);
    return end != s && *end == '\0' && out >= 0;
}

// Parse direction.<layer>[.<subblock>][.<k>] where <subblock> is "attn" (0) or "ffn" (1) and <k> is 0..kCvecMaxRank-1.
// Returns: 0 = not a direction.* tensor, 1 = parsed OK, -1 = malformed direction.* tensor (err populated).
int parse_direction_tensor(const std::string& name, int64_t& layer, int& subblock, int& comp, std::string& err) {
    if (name.rfind("direction.", 0) != 0) return 0;
    std::vector<std::string> parts;
    size_t pos = 10;
    while (true) {
        const size_t dot = name.find('.', pos);
        if (dot == std::string::npos) {
            parts.push_back(name.substr(pos));
            break;
        }
        parts.push_back(name.substr(pos, dot - pos));
        pos = dot + 1;
    }
    if (parts.empty() || parts.size() > 3) return 0;
    long l = -1;
    if (!parse_nonneg_int(parts[0].c_str(), l)) return 0;
    layer = (int64_t) l;
    subblock = -1;   // shared across subblocks unless specified
    comp = 0;
    if (parts.size() == 2) {
        if (parts[1] == "attn") {
            subblock = 0;
        } else if (parts[1] == "ffn") {
            subblock = 1;
        } else {
            long k = -1;
            if (!parse_nonneg_int(parts[1].c_str(), k)) return 0;
            if (k >= strata::kernels::kCvecMaxRank) {
                err = name + ": rank index exceeds max supported rank " +
                      std::to_string(strata::kernels::kCvecMaxRank);
                return -1;
            }
            comp = (int) k;
        }
    } else if (parts.size() == 3) {
        if (parts[1] == "attn") subblock = 0;
        else if (parts[1] == "ffn") subblock = 1;
        else return 0;
        long k = -1;
        if (!parse_nonneg_int(parts[2].c_str(), k)) return 0;
        if (k >= strata::kernels::kCvecMaxRank) {
            err = name + ": rank index exceeds max supported rank " +
                  std::to_string(strata::kernels::kCvecMaxRank);
            return -1;
        }
        comp = (int) k;
    }
    return 1;
}

}  // namespace

bool should_skip_cvec_for_uncensored_model(const std::vector<std::string>& model_paths, const std::string& gguf_path,
                                           std::string& reason) {
    reason.clear();
    if (const char* allow = strata::env_get("CVEC_ALLOW_DOUBLE");
        allow != nullptr && allow[0] != '\0' && std::strcmp(allow, "0") != 0) {
        return false;
    }
    if (!gguf_path.empty()) {
        std::error_code ec;
        if (std::filesystem::is_regular_file(gguf_path, ec)) {
            try {
                const strata::GgufModel gm = strata::GgufModel::open(gguf_path);
                const strata::GgufFile& mf = gm.meta();
                static constexpr const char* kStringKeys[] = {
                    "general.name",
                    "general.basename",
                    "general.finetune",
                    "general.description",
                };
                for (const char* key : kStringKeys) {
                    const strata::MetaValue* v = mf.get(key);
                    if (v != nullptr && v->type == strata::MetaType::STRING) {
                        if (const char* hit = match_uncensored_marker(v->s)) {
                            reason = std::string("GGUF ") + key + "='" + v->s + "' matches '" + hit + "'";
                            return true;
                        }
                    }
                }
                for (const std::string& tag : mf.string_array("general.tags")) {
                    if (const char* hit = match_uncensored_marker(tag)) {
                        reason = "GGUF general.tags '" + tag + "' matches '" + hit + "'";
                        return true;
                    }
                }
            } catch (const std::exception&) {
                // Non-GGUF inputs (.yskn, directories, etc.) fall through to path inspection.
                reason.clear();
            }
        }
    }
    for (const std::string& raw : model_paths) {
        if (raw.empty()) continue;
        const std::filesystem::path p(raw);
        const std::string fname = p.filename().string();
        if (const char* hit = match_uncensored_marker(fname)) {
            reason = "model filename '" + fname + "' matches '" + hit + "'";
            return true;
        }
        const std::string parent = p.parent_path().filename().string();
        if (const char* hit = match_uncensored_marker(parent)) {
            reason = "model directory '" + parent + "' matches '" + hit + "'";
            return true;
        }
    }
    return false;
}

bool load_control_vectors(const std::vector<std::pair<std::string, float>>& files, int64_t L, int64_t N, int64_t hc,
                          int first, int last, int mode, int single, const std::string& hint_expected,
                          const std::string& who, bool hint_named, ControlVectorLoad& out, std::string& err) {
    // Key: (layer, subblock_tag [-1=shared, 0=attn, 1=ffn], component k)
    using Key = std::tuple<int64_t, int, int>;
    std::map<Key, std::vector<float>> acc;
    int max_rank = 1;
    bool has_split = false;
    for (const auto& [path, scale] : files) {
        try {
            strata::GgufFile f(path);
            const strata::MetaValue* arch = f.get("general.architecture");
            if (arch == nullptr || arch->s != "controlvector") {
                err = path + ": not a control vector GGUF (general.architecture is not 'controlvector')";
                return false;
            }
            const strata::MetaValue* hint = f.get("controlvector.model_hint");
            if (hint != nullptr && hint->s != hint_expected) {
                if (hint_named)
                    std::fprintf(stderr, "%s: %s was made for '%s', not %s\n", who.c_str(), path.c_str(),
                                 hint->s.c_str(), hint_expected.c_str());
                else
                    std::fprintf(stderr, "%s: %s was made for '%s'\n", who.c_str(), path.c_str(), hint->s.c_str());
            }
            const int64_t min_layer = mode == 2 ? 0 : 1;
            int found = 0;
            for (const strata::TensorInfo& t : f.tensors()) {
                int64_t l = -1;
                int sub = -1;
                int k = 0;
                std::string parse_err;
                const int pr = parse_direction_tensor(t.name, l, sub, k, parse_err);
                if (pr < 0) {
                    err = path;
                    err += ": ";
                    err += parse_err;
                    return false;
                }
                if (pr == 0) continue;
                if (l < min_layer || l >= L) continue;   // residual-stream modes skip layer 0 (llama.cpp); block-project allows it
                if (sub >= 0 && mode != 2) {
                    err = path + ": " + t.name + " requires --cvec-mode block-project";
                    return false;
                }
                if (t.type != 0 || t.elements() != (uint64_t) N) {
                    err = path + ": " + t.name + " must be " + std::to_string((long long) N) + " f32";
                    return false;
                }
                const float* src = reinterpret_cast<const float*>(f.tensor_data(t));
                auto& dst = acc[Key{l, sub, k}];
                if (dst.empty()) dst.assign((size_t) N, 0.0f);
                for (int64_t j = 0; j < N; ++j) dst[(size_t) j] += scale * src[j];
                if (k + 1 > max_rank) max_rank = k + 1;
                if (sub >= 0) has_split = true;
                ++found;
            }
            if (found == 0) { err = path + ": no direction.<layer> tensors"; return false; }
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
    }
    const int rank = max_rank;
    const int subblocks = has_split ? 2 : 1;
    const int64_t slots = L * (int64_t) subblocks;
    std::vector<float> data((size_t) (slots * rank * N), 0.0f);
    std::vector<bool> have((size_t) (slots * rank), false);
    std::vector<bool> have_layer((size_t) L, false);
    for (const auto& [key, vec] : acc) {
        const auto [l, sub, k] = key;
        const int s0 = (sub >= 0) ? sub : 0;
        const int s1 = (sub >= 0) ? sub : (subblocks - 1);
        for (int s = s0; s <= s1; ++s) {
            const int64_t sl = l * (int64_t) subblocks + s;
            const size_t idx = (size_t) (sl * rank + k);
            float* dst = data.data() + idx * (size_t) N;
            for (int64_t j = 0; j < N; ++j) dst[j] += vec[(size_t) j];
            have[idx] = true;
        }
        have_layer[(size_t) l] = true;
    }
    const bool proj = mode == 0 || mode == 2;
    if (mode == 2) {
        first = first < 0 ? 0 : first;
        last = last < 0 || last >= L ? (int) L - 1 : last;
    } else {
        first = first <= 0 ? 1 : first;
        last = last < 0 || last >= L ? (int) L - 1 : last;
    }
    single = proj ? single : -1;
    if (single >= 0 && (single >= L || !have_layer[(size_t) single])) {
        err = "--cvec-dir single:" + std::to_string(single) + ": the vector has no direction for that layer";
        return false;
    }
    std::vector<float> dir((size_t) (slots * rank * N), 0.0f), s((size_t) (slots * rank), 0.0f);
    int steered = 0;
    for (int64_t l = first; l <= last; ++l) {
        const int64_t src_l = single >= 0 ? single : l;
        bool layer_any = false;
        for (int sub = 0; sub < subblocks; ++sub) {
            const int64_t src_sl = src_l * (int64_t) subblocks + sub;
            const int64_t dst_sl = l * (int64_t) subblocks + sub;
            for (int k = 0; k < rank; ++k) {
                const size_t src_idx = (size_t) (src_sl * rank + k);
                if (!have[src_idx]) continue;
                const float* d = data.data() + src_idx * (size_t) N;
                const size_t dst_idx = (size_t) (dst_sl * rank + k);
                if (proj) {
                    double nrm = 0.0;
                    for (int64_t j = 0; j < N; ++j) nrm += (double) d[j] * d[j];
                    nrm = std::sqrt(nrm);
                    if (nrm <= 0.0) continue;
                    s[dst_idx] = (float) nrm;
                    for (int64_t j = 0; j < N; ++j) dir[dst_idx * (size_t) N + (size_t) j] = (float) (d[j] / nrm);
                } else {
                    s[dst_idx] = 1.0f;
                    std::copy(d, d + N, dir.begin() + (std::ptrdiff_t) (dst_idx * (size_t) N));
                }
                layer_any = true;
            }
        }
        if (layer_any) ++steered;
    }
    if (steered == 0) {
        err = "the control vector has no direction in layers " + std::to_string(first) + ".." + std::to_string(last);
        return false;
    }
    if (!strata::kernels::cvec_upload(dir, s, mode, first, last, N, hc, err, rank, subblocks)) return false;
    out.dir = std::move(dir);
    out.scale = std::move(s);
    out.first = first;
    out.last = last;
    out.single = single;
    out.steered = steered;
    out.rank = rank;
    out.subblocks = subblocks;
    const char* mode_name = mode == 0 ? "project" : mode == 2 ? "block-project" : "add";
    out.summary = std::string(mode_name) + ":" + std::to_string(first) + "-" +
                  std::to_string(last) + (single >= 0 ? ":single" + std::to_string(single) : "") +
                  (rank > 1 ? ":r" + std::to_string(rank) : "") +
                  (subblocks > 1 ? ":split" : "");
    return true;
}

}  // namespace strata::core
