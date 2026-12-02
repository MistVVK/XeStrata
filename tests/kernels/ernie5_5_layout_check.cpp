// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// tests/kernels/ernie5_5_layout_check.cpp - core/ernie5_5_layout.hpp against the checkpoint: every tensor the layout
// names is in the folder with its dtype and shape (and an FP8 weight's scale, an MXFP4 weight's codes and scales), and
// every tensor of the folder but the DSpark draft's (model.mtp.*) is one the layout names.  CPU only.
//
//   ernie5_5_layout_check [DIR]   DIR or XESTRATA_ERNIE_DIR; without either it exits 77 (a CTest skip)
#include "strata/artifact/safetensors_dir.hpp"
#include "strata/core/ernie5_5_layout.hpp"
#include "strata/platform/env.hpp"

#include <cstdio>
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace {

namespace e = strata::core::ernie5_5;

/// config.json's "compress_ratios" list (the one key read; a full JSON reader is not needed for it)
std::vector<int> compress_ratios(const std::string& dir) {
    std::ifstream f(dir + "/config.json");
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string s = ss.str();
    const size_t k = s.find("\"compress_ratios\"");
    if (k == std::string::npos) throw std::runtime_error(dir + "/config.json: no compress_ratios");
    const size_t b = s.find('[', k), end = s.find(']', b);
    std::vector<int> v;
    std::stringstream list(s.substr(b + 1, end - b - 1));
    for (std::string item; std::getline(list, item, ',');) v.push_back(std::stoi(item));
    return v;
}

int run(const std::string& dir) {
    strata::artifact::SafeTensorsDir st(dir);
    const e::Dims d;
    const std::vector<int> ratios = compress_ratios(dir);
    if ((int64_t) ratios.size() != d.layers) {
        std::fprintf(stderr, "FAIL: %zu compress_ratios for %lld layers\n", ratios.size(), (long long) d.layers);
        return 1;
    }
    std::set<std::string> claimed;
    int bad = 0, hca = 0, dsa = 0;
    auto want = [&](const std::string& name, const std::string& dtype, const std::vector<int64_t>& shape) {
        claimed.insert(name);
        if (!st.has(name)) {
            if (++bad <= 20) std::fprintf(stderr, "FAIL: missing %s\n", name.c_str());
            return;
        }
        const auto v = st.view(name);
        if (v.dtype != dtype || v.shape != shape)
            if (++bad <= 20)
                std::fprintf(stderr, "FAIL: %s is %s %s, the layout says %s %s\n", name.c_str(), v.dtype.c_str(),
                             strata::artifact::SafeTensorsDir::shape_str(v.shape).c_str(), dtype.c_str(),
                             strata::artifact::SafeTensorsDir::shape_str(shape).c_str());
    };
    auto check = [&](const e::Tensor& t) {
        const int64_t n = t.shape[0], k = t.shape.size() > 1 ? t.shape[1] : 1;
        switch (t.type) {
        case e::DType::bf16: want(t.name, "BF16", t.shape); break;
        case e::DType::f32: want(t.name, "F32", t.shape); break;
        case e::DType::fp8:
            want(t.name, "F8_E4M3", t.shape);
            want(strata::artifact::SafeTensorsDir::scale_name(t.name), "F32", {(n + 127) / 128, (k + 127) / 128});
            break;
        case e::DType::mxfp4:
            want(t.name, "I8", {n, k / 2});
            want(t.name + "_scale_inv", "F8_E8M0", {n, k / 32});
            break;
        }
    };
    for (const auto& t : e::model_tensors(d)) check(t);
    for (int64_t l = 0; l < d.layers; ++l) {
        const e::Attn kind = e::attn_kind(ratios[(size_t) l]);
        (kind == e::Attn::hca ? hca : dsa)++;
        for (const auto& t : e::layer_tensors(l, kind, d)) check(t);
        if (l > 0)
            for (int64_t x = 0; x < d.experts; ++x)
                for (const auto& t : e::expert_tensors(l, x, d)) check(t);
    }
    int64_t draft = 0, unclaimed = 0;
    for (const std::string& n : st.names()) {
        if (n.rfind("model.mtp.", 0) == 0) {
            ++draft;
            continue;
        }
        if (!claimed.count(n) && ++unclaimed <= 20) std::fprintf(stderr, "FAIL: %s is in no layout entry\n", n.c_str());
    }
    std::printf("%zu tensors: %zu named by the layout (%d HCA layers, %d DSA layers), %lld of the draft not read, "
                "%lld unnamed, %d wrong or missing\n", st.size(), claimed.size(), hca, dsa, (long long) draft,
                (long long) unclaimed, bad);
    return bad || unclaimed ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::string dir = argc > 1 ? argv[1] : "";
        if (dir.empty())
            if (const char* v = strata::env_get("ERNIE_DIR")) dir = v;
        if (dir.empty()) {
            std::printf("no model folder (DIR or XESTRATA_ERNIE_DIR): skipped\n");
            return 77;
        }
        return run(dir);
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "FAIL: %s\n", ex.what());
        return 1;
    }
}
