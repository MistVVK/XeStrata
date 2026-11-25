// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/ernie5_5/main.cpp - `xestrata-engine --native <ERNIE 5.5 folder>`: the floating-point base path (model.hpp) on
// a pretokenized prompt, greedy, as the other engines' generate:
//
//     xestrata-engine --native DIR --tokens 1,2,3 [--max-new N] [--max-context N] [--window T] [--stop-eos]
//                     [--layers L --dump FOLDER]
//
// The prompt goes through in windows of --window tokens, then one token a window.  stdout gets one line,
// `tokens: a,b,c`, the generated ids; the report goes to stderr.  --layers runs only the first L layers and the head
// over their streams (the parity runs against tools/ernie5_5_ref.py); --dump writes what model.hpp's dump says.
#include "strata/ernie5_5/engine.hpp"

#include "model.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace strata::ernie5_5 {
namespace {

constexpr const char* kWho = "xestrata (ernie5.5)";

int usage(int rc) {
    std::fprintf(stderr,
                 "xestrata-engine --native DIR --tokens \"1,2,3\" [options]   (ERNIE 5.5 Flash Preview, the floating-point "
                 "base path)\n\n"
                 "  --native DIR         the checkpoint folder (config.json and the safetensors shards)\n"
                 "  --tokens LIST        the prompt as comma-separated token ids\n"
                 "  --tokens-file PATH   the prompt's ids, commas or whitespace\n"
                 "  --max-new N          tokens to generate (default 16)\n"
                 "  --max-context N      the caches' positions, a multiple of 128 (default 4096)\n"
                 "  --window T           the tokens a window reads (default 128)\n"
                 "  --stop-eos           stop at an end-of-generation token (2 or 8, generation_config.json's)\n"
                 "  --layers L           only the first L layers, then the head over their streams (parity runs)\n"
                 "  --dump FOLDER        each layer's streams, routes and indexer rows, and the logits\n");
    return rc;
}

double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

bool parse_ids(std::string text, std::vector<int32_t>& out) {
    for (char& c : text)
        if (c == ',') c = ' ';
    std::istringstream s(text);
    for (long long v; s >> v;) out.push_back((int32_t) v);
    return !out.empty() && s.eof();
}

}  // namespace

int ernie5_5_main(int argc, char** argv) {
    std::string native;
    for (int i = 1; i + 1 < argc; ++i)
        if (std::strcmp(argv[i], "--native") == 0) native = argv[i + 1];
    if (native.empty() || !std::filesystem::is_directory(native) || !is_ernie5_5_dir(native)) return -1;

    Options opt;
    opt.dir = native;
    opt.max_cells = 4096;
    std::vector<int32_t> prompt;
    int64_t max_new = 16;
    bool stop_eos = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "%s: %s needs a value\n", kWho, a.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        auto num = [&](long long lo, long long hi) {
            const std::string v = next();
            char* e = nullptr;
            const long long x = std::strtoll(v.c_str(), &e, 10);
            if (e == v.c_str() || *e != '\0' || x < lo || x > hi) {
                std::fprintf(stderr, "%s: %s takes %lld..%lld\n", kWho, a.c_str(), lo, hi);
                std::exit(2);
            }
            return x;
        };
        if (a == "--native" || a == "--gpu") next();   // --gpu: generate.cpp's main took it (XESTRATA_GPU_PCI)
        else if (a == "--tokens") {
            if (!parse_ids(next(), prompt)) return std::fprintf(stderr, "%s: --tokens: a list of ids\n", kWho), 2;
        } else if (a == "--tokens-file") {
            std::ifstream f(next());
            std::stringstream s;
            s << f.rdbuf();
            if (!parse_ids(s.str(), prompt)) return std::fprintf(stderr, "%s: --tokens-file: a list of ids\n", kWho), 2;
        } else if (a == "--max-new") max_new = num(0, 1 << 24);
        else if (a == "--max-context") opt.max_cells = num(128, 1 << 24);
        else if (a == "--window") opt.max_t = (int) num(1, 4096);
        else if (a == "--stop-eos") stop_eos = true;
        else if (a == "--layers") opt.layers = (int) num(1, 43);
        else if (a == "--dump") opt.dump = next();
        else if (a == "--help" || a == "-h") return usage(0);
        else {
            std::fprintf(stderr, "%s: unknown option %s\n", kWho, a.c_str());
            return usage(2);
        }
    }
    if (prompt.empty()) return std::fprintf(stderr, "%s: no prompt (--tokens or --tokens-file)\n", kWho), 2;
    if (opt.layers > 0) max_new = 0;   // a parity run reads the prompt only
    const int64_t need = (int64_t) prompt.size() + max_new;
    opt.max_cells = std::max<int64_t>(opt.max_cells, (need + 127) / 128 * 128);
    if (!opt.dump.empty()) std::filesystem::create_directories(opt.dump);

    const double t0 = now();
    Model model;
    std::string err;
    if (!model.load(opt, err)) {
        std::fprintf(stderr, "%s: %s\n", kWho, err.c_str());
        return 1;
    }
    const double t1 = now();
    std::fprintf(stderr, "%s: loaded in %.1f s\n", kWho, t1 - t0);
    std::vector<float> logits((size_t) model.vocab());
    auto pick = [&] { return (int32_t) (std::max_element(logits.begin(), logits.end()) - logits.begin()); };
    int64_t pos = 0;
    for (size_t at = 0; at < prompt.size(); at += (size_t) opt.max_t) {
        const int T = (int) std::min<size_t>((size_t) opt.max_t, prompt.size() - at);
        if (!model.forward(prompt.data() + at, T, pos, logits.data(), err)) {
            std::fprintf(stderr, "%s: the prompt at %lld: %s\n", kWho, (long long) pos, err.c_str());
            return 1;
        }
        pos += T;
    }
    const double t2 = now();
    std::fprintf(stderr, "%s: prompt %zu tokens in %.2f s (%.2f tok/s)\n", kWho, prompt.size(), t2 - t1,
                 (double) prompt.size() / (t2 - t1));
    std::vector<int32_t> out;
    if (max_new > 0) out.push_back(pick());
    while ((int64_t) out.size() < max_new && !(stop_eos && (out.back() == 2 || out.back() == 8))) {
        if (!model.forward(&out.back(), 1, pos, logits.data(), err)) {
            std::fprintf(stderr, "%s: decode at %lld: %s\n", kWho, (long long) pos, err.c_str());
            return 1;
        }
        ++pos;
        out.push_back(pick());
    }
    const double t3 = now();
    if (out.size() > 1)
        std::fprintf(stderr, "%s: decode %zu tokens in %.2f s (%.3f tok/s)\n", kWho, out.size() - 1, t3 - t2,
                     (double) (out.size() - 1) / (t3 - t2));
    std::printf("tokens: ");
    for (size_t i = 0; i < out.size(); ++i) std::printf(i ? ",%d" : "%d", out[i]);
    std::printf("\n");
    return 0;
}

}  // namespace strata::ernie5_5
