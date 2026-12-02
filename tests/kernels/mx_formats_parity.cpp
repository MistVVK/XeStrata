// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// tests/kernels/mx_formats_parity.cpp - the checkpoint formats of ERNIE 5.5 Flash Preview read exactly: MXFP4
// (kernels/mxfp4.hpp), block-scaled FP8 E4M3 (kernels/fp8_block.hpp) and the safetensors folder they come in
// (artifact/safetensors_dir.hpp).  CPU only, no GPU.
//
//   mx_formats_parity               the synthetic checks: every code of every table against an independent decode
//                                   (ldexp of the fields, not the bit building the headers use), each nibble order
//                                   against its own packer, BF16 == the FP32 value's top half and exact, the FP8
//                                   blocks on an odd shape against a per-value index, and the folder reader on two
//                                   shards it writes itself (and the files it must refuse)
//   mx_formats_parity --model DIR   the same readers on the real checkpoint (DIR, or XESTRATA_ERNIE_DIR; without
//                                   either the case exits 77, a CTest skip): the expert tensors' shapes, E8M0 bytes
//                                   that are NaN, FP8 scales that are not powers of two, every value finite, and a
//                                   STATISTIC about the nibble order (below).  [--layer L] [--experts N]
//   mx_formats_parity --model DIR --anchor BF16DIR   the decodes against the same tensors of
//                                   baidu/ERNIE-5.5-Flash-Preview-BF16 (BF16DIR, or XESTRATA_ERNIE_BF16_DIR, a folder
//                                   holding any of its shards; without one, 77): the checkpoint's nibble order
//                                   (mxfp4::kCheckpoint) agrees and the other two do not, the FP8 weights agree.
//                                   [--anchor-max N] expert matrices, 48 by default
//
// WHAT THE MODEL CASE CAN AND CANNOT SAY.  The model case alone is no reference for ERNIE's MXFP4 nibble order (the
// anchor case is): a wrong order permutes values inside a 32-value block only.  The case prints, for each order, how
// well an intermediate unit's down-projection column (w2, packed along the unit) lines up with the same unit's gate
// and up rows (w1, w3, whose row norms no order changes), each unit against the others of its block (the block's
// scale cancels).  Where trained FFNs keep such an alignment, only the right order shows it; the same number for the
// shared expert (FP8, no order to get wrong) says how large it is in this model.  It is circumstantial evidence,
// never a match: the anchor case and vLLM 0.32.0's decode settle it (mxfp4.hpp).
#include "strata/artifact/safetensors_dir.hpp"
#include "strata/kernels/fp8_block.hpp"
#include "strata/kernels/mxfp4.hpp"
#include "strata/platform/env.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

using strata::kernels::mxfp4::Nibbles;
namespace mx = strata::kernels::mxfp4;
namespace f8 = strata::kernels::fp8_block;

int g_fail = 0;
#define CHECK(c, ...)                                                                                                  \
    do {                                                                                                               \
        if (!(c)) {                                                                                                    \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);                                                  \
            std::fprintf(stderr, __VA_ARGS__);                                                                         \
            std::fprintf(stderr, "\n");                                                                                \
            if (++g_fail > 20) std::exit(1);                                                                           \
        }                                                                                                              \
    } while (0)

/// A fixed sequence (xorshift32): the same inputs on every run, so a failure is repeatable.
struct Rng {
    uint32_t s;
    uint32_t operator()() {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        return s;
    }
};

bool same_bits(float a, float b) { return std::bit_cast<uint32_t>(a) == std::bit_cast<uint32_t>(b); }

// --- independent decodes: the fields and ldexp, as the formats' definitions read ---

float ref_e2m1(int c) {
    const int s = c >> 3, e = (c >> 1) & 3, m = c & 1;
    const float v = e == 0 ? std::ldexp((float) m, -1) : std::ldexp(1.0f + (float) m / 2.0f, e - 1);
    return s ? -v : v;
}
float ref_e8m0(int e) { return e == 255 ? NAN : std::ldexp(1.0f, e - 127); }
float ref_e4m3(int b) {
    const int s = b >> 7, e = (b >> 3) & 15, m = b & 7;
    if (e == 15 && m == 7) return NAN;
    const float v = e == 0 ? std::ldexp((float) m / 8.0f, -6) : std::ldexp(1.0f + (float) m / 8.0f, e - 7);
    return s ? -v : v;
}

/// 32 codes into 16 bytes, in `order` (written from the orders' descriptions, not from code_at).
void pack(const int* codes, Nibbles order, uint8_t* out) {
    std::memset(out, 0, 16);
    for (int i = 0; i < 32; ++i) {
        int byte, shift;
        if (order == Nibbles::even_low) byte = i / 2, shift = i % 2 == 0 ? 0 : 4;
        else if (order == Nibbles::even_high) byte = i / 2, shift = i % 2 == 0 ? 4 : 0;
        else byte = i % 16, shift = i < 16 ? 0 : 4;
        out[byte] |= (uint8_t) (codes[i] << shift);
    }
}

void check_tables() {
    for (int c = 0; c < 16; ++c) CHECK(same_bits(mx::kE2M1[c], ref_e2m1(c)), "e2m1 code %d", c);
    CHECK(mx::kE2M1[7] == 6.0f && mx::kE2M1[15] == -6.0f, "e2m1 range");
    for (int e = 0; e < 255; ++e) CHECK(same_bits(mx::e8m0((uint8_t) e), ref_e8m0(e)), "e8m0 %d", e);
    CHECK(std::isnan(mx::e8m0(255)), "e8m0 255 is NaN");
    for (int b = 0; b < 256; ++b) {
        const float r = ref_e4m3(b), v = f8::e4m3((uint8_t) b), t = f8::kE4M3.v[b];
        if (std::isnan(r)) CHECK(std::isnan(v) && std::isnan(t), "e4m3 %02x NaN", b);
        else CHECK(same_bits(v, r) && same_bits(t, r), "e4m3 %02x: %g vs %g", b, v, r);
    }
    CHECK(f8::e4m3(0x7E) == 448.0f && f8::e4m3(0xFE) == -448.0f && f8::e4m3(0x01) == 0.001953125f, "e4m3 ends");
    CHECK(f8::pow2_scale(1.0f) && f8::pow2_scale(0.0078125f) && f8::pow2_scale(1024.0f), "pow2 yes");
    CHECK(!f8::pow2_scale(0.0f) && !f8::pow2_scale(-1.0f) && !f8::pow2_scale(3.0f) && !f8::pow2_scale(INFINITY) &&
              !f8::pow2_scale(std::bit_cast<float>(0x00400000u)),
          "pow2 no");
}

void check_mxfp4_rows() {
    Rng rng{20261124u};
    const int64_t k = 2048, nb = k / 32;
    std::vector<int> codes(k);
    std::vector<uint8_t> scales(nb);
    for (auto& c : codes) c = (int) (rng() & 15);
    const int ends[8] = {0, 1, 2, 100, 127, 128, 200, 254};   // the smallest and largest finite scales among them
    for (int64_t b = 0; b < nb; ++b) scales[b] = (uint8_t) (b < 8 ? ends[b] : 110 + (int) (rng() % 30));
    for (Nibbles order : mx::kAllNibbles) {
        std::vector<uint8_t> packed(k / 2);
        for (int64_t b = 0; b < nb; ++b) pack(&codes[b * 32], order, &packed[b * 16]);
        std::vector<float> f(k);
        std::vector<uint16_t> h(k);
        mx::dequant_row_f32(packed.data(), scales.data(), k, f.data(), order);
        mx::dequant_row_bf16(packed.data(), scales.data(), k, h.data(), order);
        for (int64_t i = 0; i < k; ++i) {
            const float want = ref_e2m1(codes[i]) * ref_e8m0(scales[i / 32]);
            CHECK(same_bits(f[i], want), "%s value %lld: %g vs %g", mx::nibbles_name(order), (long long) i, f[i], want);
            CHECK(same_bits(std::bit_cast<float>((uint32_t) h[i] << 16), f[i]), "%s bf16 %lld not exact",
                  mx::nibbles_name(order), (long long) i);
        }
        // a matrix is its rows
        const int64_t n = 3;
        std::vector<uint8_t> mp(n * k / 2), ms(n * nb);
        for (int64_t r = 0; r < n; ++r) {
            std::memcpy(&mp[r * k / 2], packed.data(), k / 2);
            for (int64_t b = 0; b < nb; ++b) ms[r * nb + b] = scales[(b + r) % nb];   // the scales rotated a row
        }
        std::vector<float> mf(n * k);
        mx::dequant_f32(mp.data(), ms.data(), n, k, mf.data(), order);
        for (int64_t r = 0; r < n; ++r)
            for (int64_t i = 0; i < k; ++i)
                CHECK(same_bits(mf[r * k + i], ref_e2m1(codes[i]) * ref_e8m0(scales[(i / 32 + r) % nb])), "%s matrix",
                      mx::nibbles_name(order));
    }
    // the orders differ: one byte pattern, three readings
    uint8_t blk[16];
    for (int j = 0; j < 16; ++j) blk[j] = (uint8_t) (j | ((15 - j) << 4));
    CHECK(mx::code_at(blk, 1, Nibbles::even_low) == 15 && mx::code_at(blk, 1, Nibbles::even_high) == 0 &&
              mx::code_at(blk, 1, Nibbles::split_half) == 1 && mx::code_at(blk, 16, Nibbles::split_half) == 15,
          "orders");
}

void check_fp8_blocks() {
    Rng rng{7u};
    f8::Shape g{300, 260};   // neither a multiple of 128: the last block row and column are partial
    std::vector<uint8_t> w((size_t) (g.n * g.k));
    for (auto& b : w) b = (uint8_t) (rng() & 0xFF);
    for (auto& b : w)
        if ((b & 0x7F) == 0x7F) b = 0x00;   // no NaN in a weight
    std::vector<float> s((size_t) (g.scale_rows() * g.scale_cols()));
    CHECK(g.scale_rows() == 3 && g.scale_cols() == 3, "scale shape");
    for (size_t i = 0; i < s.size(); ++i) s[i] = std::ldexp(1.0f, (int) (i % 7) - 12);
    std::vector<float> f((size_t) (g.n * g.k));
    std::vector<uint16_t> h((size_t) (g.n * g.k));
    f8::dequant_f32(w.data(), s.data(), g, f.data());
    f8::dequant_bf16(w.data(), s.data(), g, h.data());
    for (int64_t r = 0; r < g.n; ++r)
        for (int64_t c = 0; c < g.k; ++c) {
            const size_t i = (size_t) (r * g.k + c);
            const float want = ref_e4m3(w[i]) * s[(size_t) ((r / 128) * 3 + c / 128)];
            CHECK(same_bits(f[i], want), "fp8 [%lld, %lld]", (long long) r, (long long) c);
            CHECK(same_bits(std::bit_cast<float>((uint32_t) h[i] << 16), want), "fp8 bf16 [%lld, %lld] not exact",
                  (long long) r, (long long) c);
        }
}

// --- the folder reader, on files written here ---

void write_shard(const std::string& path, const std::string& header, const std::vector<uint8_t>& data) {
    std::ofstream o(path, std::ios::binary);
    const uint64_t n = header.size();
    o.write(reinterpret_cast<const char*>(&n), 8);
    o.write(header.data(), (std::streamsize) n);
    o.write(reinterpret_cast<const char*>(data.data()), (std::streamsize) data.size());
}

void check_dir() {
    namespace fs = std::filesystem;
    const auto now = (long long) std::chrono::steady_clock::now().time_since_epoch().count();
    const fs::path d = fs::temp_directory_path() / ("mx_formats_parity_" + std::to_string(now));
    fs::create_directories(d / "sub");
    std::vector<uint8_t> a(64 + 4), b(8);
    for (size_t i = 0; i < a.size(); ++i) a[i] = (uint8_t) i;
    for (size_t i = 0; i < b.size(); ++i) b[i] = (uint8_t) (200 + i);
    write_shard((d / "m-1.safetensors").string(),
                R"({"__metadata__":{"format":"pt"},"x.weight":{"dtype":"I8","shape":[2,16],"data_offsets":[0,32]},)"
                R"("x.weight_scale_inv":{"dtype":"F8_E8M0","shape":[2,1],"data_offsets":[32,34]},)"
                R"("y":{"dtype":"BF16","shape":[17],"data_offsets":[34,68]}})",
                a);
    write_shard((d / "m-2.safetensors").string(), R"({"z":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}})", b);
    write_shard((d / "sub" / "skip.safetensors").string(), R"({"q":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}})",
                std::vector<uint8_t>(4));
    {
        strata::artifact::SafeTensorsDir st(d.string());
        CHECK(st.size() == 4 && st.has("z") && !st.has("q"), "folder: %zu tensors", st.size());
        auto x = st.view("x.weight", "I8", {2, 16});
        CHECK(x.bytes == 32 && x.data[5] == 5, "x");
        auto xs = st.view(strata::artifact::SafeTensorsDir::scale_name("x.weight"), "F8_E8M0", {2, 1});
        CHECK(xs.data[0] == 32 && xs.data[1] == 33, "x scale");
        auto z = st.view("z");
        CHECK(z.bytes == 8 && z.data[0] == 200 && z.file.find("m-2") != std::string::npos, "z");
        bool threw = false;
        try { st.view("y", "F32"); } catch (const std::exception&) { threw = true; }
        CHECK(threw, "a wrong dtype is refused");
    }
    // two shards naming one tensor, and offsets that do not match the shape, are refused when the folder opens
    write_shard((d / "m-3.safetensors").string(), R"({"z":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}})", b);
    bool threw = false;
    try { strata::artifact::SafeTensorsDir st(d.string()); } catch (const std::exception&) { threw = true; }
    CHECK(threw, "a duplicate is refused");
    fs::remove(d / "m-3.safetensors");
    write_shard((d / "m-3.safetensors").string(), R"({"w":{"dtype":"F32","shape":[3],"data_offsets":[0,8]}})", b);
    threw = false;
    try { strata::artifact::SafeTensorsDir st(d.string()); } catch (const std::exception&) { threw = true; }
    CHECK(threw, "a short tensor is refused");
    fs::remove_all(d);
}

// --- the real checkpoint ---

/// Pearson correlation of x and y, each taken against its own block-of-32 mean (the block's scale cancels).
struct BlockCorr {
    double sxy = 0, sxx = 0, syy = 0;
    void add(const std::vector<double>& x, const std::vector<double>& y) {
        for (size_t b = 0; b + 32 <= x.size(); b += 32) {
            double mx_ = 0, my = 0;
            for (size_t i = b; i < b + 32; ++i) mx_ += x[i], my += y[i];
            mx_ /= 32, my /= 32;
            for (size_t i = b; i < b + 32; ++i) {
                const double dx = x[i] - mx_, dy = y[i] - my;
                sxy += dx * dy, sxx += dx * dx, syy += dy * dy;
            }
        }
    }
    double r() const { return sxx > 0 && syy > 0 ? sxy / std::sqrt(sxx * syy) : 0.0; }
};

double logn(double ss) { return std::log(std::max(ss, 1e-30)); }

/// Row sums of squares of a [n, k] float matrix, and its column sums of squares.
void norms(const std::vector<float>& m, int64_t n, int64_t k, std::vector<double>& rows, std::vector<double>& cols) {
    rows.assign((size_t) n, 0.0);
    cols.assign((size_t) k, 0.0);
    for (int64_t r = 0; r < n; ++r)
        for (int64_t c = 0; c < k; ++c) {
            const double v = m[(size_t) (r * k + c)];
            rows[(size_t) r] += v * v;
            cols[(size_t) c] += v * v;
        }
}

int64_t count_nonfinite(const std::vector<float>& v) {
    int64_t n = 0;
    for (float x : v) n += !std::isfinite(x);
    return n;
}

std::vector<float> fp8_matrix(strata::artifact::SafeTensorsDir& st, const std::string& name) {
    auto w = st.view(name, "F8_E4M3");
    CHECK(w.shape.size() == 2, "%s: 2 dims", name.c_str());
    f8::Shape g{w.dim(0), w.dim(1)};
    auto s = st.view(strata::artifact::SafeTensorsDir::scale_name(name), "F32", {g.scale_rows(), g.scale_cols()});
    std::vector<float> sc((size_t) s.elements());
    std::memcpy(sc.data(), s.data, s.bytes);
    int64_t not_pow2 = 0;
    for (float x : sc) not_pow2 += !f8::pow2_scale(x);
    CHECK(not_pow2 == 0, "%s: %lld scales are not powers of two", name.c_str(), (long long) not_pow2);
    std::vector<float> out((size_t) (g.n * g.k));
    f8::dequant_f32(w.data, sc.data(), g, out.data());
    CHECK(count_nonfinite(out) == 0, "%s: values not finite", name.c_str());
    return out;
}

int model_case(const std::string& dir, int layer, int n_experts) {
    strata::artifact::SafeTensorsDir st(dir);
    std::printf("model %s: %zu tensors\n", dir.c_str(), st.size());
    const std::string moe = "model.layers." + std::to_string(layer) + ".block_sparse_moe.";

    // every FP8 scale of the layer is a power of two (the exactness above rests on it)
    int64_t fp8_tensors = 0;
    for (const std::string& n : st.names()) {
        if (n.rfind("model.layers." + std::to_string(layer) + ".", 0) != 0) continue;
        auto v = st.view(n);
        if (v.dtype != "F8_E4M3") continue;
        auto s = st.view(strata::artifact::SafeTensorsDir::scale_name(n), "F32");
        f8::Shape g{v.dim(0), v.dim(1)};
        CHECK(s.dim(0) == g.scale_rows() && s.dim(1) == g.scale_cols(), "%s: scale shape", n.c_str());
        const float* p = (const float*) s.data;
        int64_t bad = 0;
        for (int64_t i = 0; i < s.elements(); ++i) bad += !f8::pow2_scale(p[i]);
        CHECK(bad == 0, "%s: %lld scales not powers of two", n.c_str(), (long long) bad);
        ++fp8_tensors;
    }
    std::printf("layer %d: %lld FP8 weights, every scale a power of two\n", layer, (long long) fp8_tensors);

    // the shared expert: the alignment statistic where no order can be wrong (its units in blocks of 32 too)
    {
        auto w1 = fp8_matrix(st, moe + "shared_experts.w1.weight");
        auto w3 = fp8_matrix(st, moe + "shared_experts.w3.weight");
        auto w2 = fp8_matrix(st, moe + "shared_experts.w2.weight");
        const auto s1 = st.view(moe + "shared_experts.w1.weight"), s2 = st.view(moe + "shared_experts.w2.weight");
        const int64_t f = s1.dim(0), h = s1.dim(1);
        CHECK(s2.dim(0) == h && s2.dim(1) == f, "shared w2 is [%lld, %lld]", (long long) h, (long long) f);
        std::vector<double> r1, c1, r3, c3, r2, c2;
        norms(w1, f, h, r1, c1);
        norms(w3, f, h, r3, c3);
        norms(w2, h, f, r2, c2);
        std::vector<double> x(f), y(f);
        for (int64_t i = 0; i < f; ++i) x[i] = logn(r1[i]) + logn(r3[i]), y[i] = logn(c2[i]);
        BlockCorr bc;
        bc.add(x, y);
        std::printf("shared expert [%lld x %lld]: unit alignment r = %+.4f (FP8, no order)\n", (long long) f,
                    (long long) h, bc.r());
    }

    // the routed experts
    const int64_t F = 2048, L = 2048;
    BlockCorr per_order[3];
    int64_t nan_scales = 0, nonfinite = 0;
    std::vector<int64_t> exp_hist(256, 0);
    for (int e = 0; e < n_experts; ++e) {
        const std::string p = moe + "experts." + std::to_string(e) + ".";
        auto get = [&](const char* w, std::vector<uint8_t>& codes, std::vector<uint8_t>& sc) {
            auto c = st.view(p + w + ".weight", "I8", {F, L / 2});
            auto s = st.view(p + w + ".weight_scale_inv", "F8_E8M0", {F, L / 32});
            codes.assign(c.data, c.data + c.bytes);
            sc.assign(s.data, s.data + s.bytes);
            for (uint8_t x : sc) nan_scales += x == 0xFF, ++exp_hist[x];
        };
        std::vector<uint8_t> c1, s1, c3, s3, c2, s2;
        get("w1", c1, s1);
        get("w3", c3, s3);
        get("w2", c2, s2);
        std::vector<float> m1((size_t) (F * L)), m3((size_t) (F * L)), m2((size_t) (L * F));
        // w1 and w3 row norms do not depend on the order (a row is whole blocks)
        mx::dequant_f32(c1.data(), s1.data(), F, L, m1.data());
        mx::dequant_f32(c3.data(), s3.data(), F, L, m3.data());
        nonfinite += count_nonfinite(m1) + count_nonfinite(m3);
        std::vector<double> r1, cc1, r3, cc3;
        norms(m1, F, L, r1, cc1);
        norms(m3, F, L, r3, cc3);
        std::vector<double> x((size_t) F);
        for (int64_t i = 0; i < F; ++i) x[i] = logn(r1[i]) + logn(r3[i]);
        for (int o = 0; o < 3; ++o) {
            mx::dequant_f32(c2.data(), s2.data(), L, F, m2.data(), mx::kAllNibbles[o]);
            if (o == 0) nonfinite += count_nonfinite(m2);
            std::vector<double> r2, col2;
            norms(m2, L, F, r2, col2);
            std::vector<double> y((size_t) F);
            for (int64_t i = 0; i < F; ++i) y[i] = logn(col2[i]);
            per_order[o].add(x, y);
        }
    }
    CHECK(nan_scales == 0, "%lld E8M0 scales are NaN", (long long) nan_scales);
    CHECK(nonfinite == 0, "%lld routed values not finite", (long long) nonfinite);
    int lo = 255, hi = 0;
    for (int i = 0; i < 256; ++i)
        if (exp_hist[i]) lo = std::min(lo, i), hi = std::max(hi, i);
    std::printf("routed experts 0..%d of layer %d: E8M0 exponents %d..%d (2^%d..2^%d), none NaN\n", n_experts - 1,
                layer, lo, hi, lo - 127, hi - 127);
    for (int o = 0; o < 3; ++o)
        std::printf("  order %-10s unit alignment r = %+.4f\n", mx::nibbles_name(mx::kAllNibbles[o]), per_order[o].r());
    std::printf("(a statistic, not a match: the anchor case is the match)\n");
    return g_fail ? 1 : 0;
}


// --- the BF16 anchor: the same tensors of baidu/ERNIE-5.5-Flash-Preview-BF16 ---

float bf16_value(uint16_t b) { return std::bit_cast<float>((uint32_t) b << 16); }

struct Agree {
    double dot = 0, gg = 0, rr = 0, dd = 0;
    void add(double ref, double got) { dot += ref * got, gg += got * got, rr += ref * ref, dd += (got - ref) * (got - ref); }
    double cos() const { return dot / std::max(std::sqrt(gg * rr), 1e-300); }
    double rel() const { return std::sqrt(dd / std::max(rr, 1e-300)); }
};

/// Whether `code_value` (a grid value: an E2M1 value, or an E4M3 value) is a nearest grid value to `y` among the
/// sorted non-negative `grid` (ties: either neighbour), sign included; beyond the grid's top the top.
bool nearest_on_grid(double y, double code_value, const std::vector<double>& grid) {
    const double a = std::fabs(y);
    if (a >= grid.back()) return std::fabs(code_value) == grid.back() && (code_value == 0 || (code_value < 0) == (y < 0));
    const auto it = std::upper_bound(grid.begin(), grid.end(), a);
    const double hi = *it, lo = *(it - 1);
    const double dlo = a - lo, dhi = hi - a;
    const double want = dlo < dhi ? lo : hi;
    const bool tie = dlo == dhi;
    const double c = std::fabs(code_value);
    if (c == 0) return want == 0 || (tie && lo == 0);
    if ((code_value < 0) != (y < 0)) return false;
    return c == want || (tie && (c == lo || c == hi));
}

/// Every routed-expert and FP8 tensor of the BF16 folder `bf` that the model folder has too (at most `max_mx` expert
/// matrices, spread over the names): the decode of each against the BF16 value.  The checkpoint's order must agree
/// (cosine >= 0.99, the BF16 value rounded to nearest on the file's scale the file's code for >= 99 % of values) and
/// the other orders must not (cosine <= 0.2); an FP8 weight must agree at cosine >= 0.999 and round to its bytes.
/// The bounds are those of a 4-bit (8-bit) grid's rounding error, far from what a wrong reading gives (cosine ~0).
int anchor_case(const std::string& dir, const std::string& bf_dir, int max_mx) {
    strata::artifact::SafeTensorsDir st(dir), bf(bf_dir);
    std::vector<std::string> mx_names, fp8_names;
    for (const std::string& n : bf.names()) {
        if (!st.has(n)) continue;
        const std::string dt = st.view(n).dtype;
        if (n.find(".experts.") != std::string::npos && dt == "I8") mx_names.push_back(n);
        else if (dt == "F8_E4M3") fp8_names.push_back(n);
    }
    std::printf("anchor %s: %zu expert matrices and %zu FP8 weights in both folders\n", bf_dir.c_str(),
                mx_names.size(), fp8_names.size());
    CHECK(!mx_names.empty(), "no expert matrix of the BF16 folder is in the model folder");
    if (mx_names.empty()) return 1;
    const size_t step = std::max<size_t>(1, mx_names.size() / (size_t) std::max(1, max_mx));
    const std::vector<double> e2m1_grid(mx::kE2M1, mx::kE2M1 + 8);
    double worst_cos = 1, worst_other = -1, worst_rtn = 1;
    int checked = 0;
    for (size_t i = 0; i < mx_names.size(); i += step) {
        const std::string& n = mx_names[i];
        auto c = st.view(n, "I8");
        const int64_t rows = c.dim(0), k = c.dim(1) * 2;
        auto s = st.view(n + "_scale_inv", "F8_E8M0", {rows, k / 32});
        auto r = bf.view(n, "BF16", {rows, k});
        const uint16_t* ref = (const uint16_t*) r.data;
        std::vector<float> got((size_t) (rows * k));
        for (Nibbles o : mx::kAllNibbles) {
            mx::dequant_f32(c.data, s.data, rows, k, got.data(), o);
            Agree a;
            int64_t rtn = 0;
            for (int64_t j = 0; j < rows * k; ++j) {
                const double want = bf16_value(ref[j]);
                a.add(want, got[(size_t) j]);
                if (o == mx::kCheckpoint) {
                    const double sc = mx::e8m0(s.data[(size_t) (j / 32)]);
                    rtn += nearest_on_grid(want / sc, got[(size_t) j] / sc, e2m1_grid);
                }
            }
            if (o == mx::kCheckpoint) {
                const double eq = (double) rtn / (double) (rows * k);
                worst_cos = std::min(worst_cos, a.cos()), worst_rtn = std::min(worst_rtn, eq);
                CHECK(a.cos() >= 0.99 && eq >= 0.99, "%s: %s cosine %.5f, round-to-nearest agreement %.5f", n.c_str(),
                      mx::nibbles_name(o), a.cos(), eq);
                if (checked < 4) std::printf("  %s: %s cosine %.5f, relative error %.4f, rounds to its code %.4f\n",
                                             n.c_str(), mx::nibbles_name(o), a.cos(), a.rel(), eq);
            } else {
                worst_other = std::max(worst_other, a.cos());
                CHECK(a.cos() <= 0.2, "%s: the wrong order %s agrees: cosine %.5f", n.c_str(), mx::nibbles_name(o),
                      a.cos());
            }
        }
        ++checked;
    }
    std::printf("%d expert matrices: %s cosine >= %.5f, rounds to its code >= %.5f; other orders cosine <= %.5f\n",
                checked, mx::nibbles_name(mx::kCheckpoint), worst_cos, worst_rtn, worst_other);

    std::vector<double> e4m3_grid(0x7F);
    for (int b = 0; b < 0x7F; ++b) e4m3_grid[(size_t) b] = ref_e4m3(b);
    for (const std::string& n : fp8_names) {
        auto v = st.view(n);
        const f8::Shape g{v.dim(0), v.dim(1)};
        const std::vector<float> got = fp8_matrix(st, n);
        auto sv = st.view(strata::artifact::SafeTensorsDir::scale_name(n), "F32");
        const float* sc = (const float*) sv.data;
        auto r = bf.view(n, "BF16", {g.n, g.k});
        const uint16_t* ref = (const uint16_t*) r.data;
        Agree a;
        int64_t rtn = 0;
        for (int64_t row = 0; row < g.n; ++row)
            for (int64_t col = 0; col < g.k; ++col) {
                const int64_t j = row * g.k + col;
                const double want = bf16_value(ref[j]), x = got[(size_t) j];
                a.add(want, x);
                const double s = sc[(row / 128) * g.scale_cols() + col / 128];
                rtn += nearest_on_grid(want / s, x / s, e4m3_grid);
            }
        const double eq = (double) rtn / (double) (g.n * g.k);
        std::printf("  %s [%lld x %lld] FP8: cosine %.6f, relative error %.4f, rounds to its byte %.5f\n", n.c_str(),
                    (long long) g.n, (long long) g.k, a.cos(), a.rel(), eq);
        CHECK(a.cos() >= 0.999 && eq >= 0.99, "%s: FP8 cosine %.6f, round-to-nearest agreement %.5f", n.c_str(),
              a.cos(), eq);
    }
    return g_fail ? 1 : 0;
}
}  // namespace

static int run(int argc, char** argv) {
    std::string model, anchor;
    int layer = 1, experts = 16, anchor_max = 48;
    bool model_case_wanted = false, anchor_wanted = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--model") {
            model_case_wanted = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') model = argv[++i];
        } else if (a == "--anchor") {
            anchor_wanted = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') anchor = argv[++i];
        } else if (a == "--anchor-max" && i + 1 < argc) anchor_max = (int) std::strtol(argv[++i], nullptr, 10);
        else if (a == "--layer" && i + 1 < argc) layer = (int) std::strtol(argv[++i], nullptr, 10);
        else if (a == "--experts" && i + 1 < argc) experts = (int) std::strtol(argv[++i], nullptr, 10);
        else {
            std::fprintf(stderr, "usage: %s [--model [DIR]] [--anchor [BF16DIR]] [--anchor-max N] [--layer L] [--experts N]\n",
                         argv[0]);
            return 2;
        }
    }
    if (model_case_wanted || anchor_wanted) {
        if (model.empty())
            if (const char* v = strata::env_get("ERNIE_DIR")) model = v;
        if (model.empty()) {
            std::printf("no model folder (--model DIR or XESTRATA_ERNIE_DIR): skipped\n");
            return 77;
        }
        if (!anchor_wanted) return model_case(model, layer, experts);
        if (anchor.empty())
            if (const char* v = strata::env_get("ERNIE_BF16_DIR")) anchor = v;
        if (anchor.empty()) {
            std::printf("no BF16 folder (--anchor DIR or XESTRATA_ERNIE_BF16_DIR): skipped\n");
            return 77;
        }
        return anchor_case(model, anchor, anchor_max);
    }
    check_tables();
    check_mxfp4_rows();
    check_fp8_blocks();
    check_dir();
    if (g_fail) return 1;
    std::printf("mx_formats_parity: all checks passed\n");
    return 0;
}

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
