// SPDX-FileCopyrightText: 2026 the YASAKANI authors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND Apache-2.0
// XeStrata adapted the warp layout from YASAKANI's repack.cu to write synthetic test containers on the host.
// src/kernels/yskn_parity.cpp - the .yskn products on the GPU (yskn.hpp) against the CPU reference
// (artifact/yskn.hpp), on a synthetic container covering 2/3/4/5-bit trellis codes (K = 4, 6, 8, 10) in YASAKANI's
// warp layout, with and without output rotation, a seed past 2^53, and row/column permutations.
//
// The reader is checked where the GPU reads through it: header fields, u64 json_len, u64 seed, and device order
// against the words the container was written with.  Then decode products at 1, 3, 8, and 16 rows against
// gemv_reference (both DP4a and matrix-unit forms, bit-exact across forms and row counts), perm_out, and the prompt's
// pieces: SLM-LUT FP16 dequantization, input rotation, and output rotation.  Pass --fixture <tiny.yskn> to also check
// an external .yskn container's reader and embedding/rotated rows.
#include "strata/kernels/yskn.hpp"

#include "parity_device.hpp"
#include "strata/artifact/yskn.hpp"
#include "strata/kernels/f16_bits.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace y = strata::yskn;
namespace k = strata::kernels;
namespace p = strata::parity;

namespace {

int failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++failures;
}

struct Mat {
    std::string name, role, rot_in, rot_out;
    int rows, cols, bits;
    std::vector<uint32_t> units;   // [row][unit][word], as written
};

// The container: the JSON header padded to 64 KiB (u64 json_len at offset 8), then each matrix's lut16, scale16 and
// warp-layout stream
std::vector<uint8_t> container(std::vector<Mat>& mats) {
    std::mt19937 rng(20261114);  // NOLINT(bugprone-random-generator-seed): reproducible codes.
    std::normal_distribution<float> gauss(0.f, 1.f);
    std::vector<uint8_t> pay;
    const size_t base = 0x20 + 65536;
    auto put = [&](const void* src, size_t n) {
        while (pay.size() % 16) pay.push_back(0);
        const size_t off = pay.size();
        pay.insert(pay.end(), (const uint8_t*) src, (const uint8_t*) src + n);
        return base + off;
    };
    std::string tensors;
    for (Mat& m : mats) {
        std::vector<uint16_t> lut((size_t) 2 * y::kStates), sc((size_t) m.rows);
        for (auto& v : lut) v = k::f16_from_f32(gauss(rng));
        for (auto& v : sc) v = k::f16_from_f32(0.01f + 0.02f * std::fabs(gauss(rng)));
        const int S = m.cols / 256, wps = 4 * m.bits;
        m.units.resize((size_t) m.rows * S * wps);
        for (auto& v : m.units) v = (uint32_t) rng();
        std::vector<uint32_t> stream(m.units.size());
        for (int r = 0; r < m.rows; ++r)
            for (int s = 0; s < S; ++s)
                for (int w = 0; w < wps; ++w) {   // repack.cu: pair q = unit * rows + row, 32 a tile, 16-byte chunks
                    const size_t q = (size_t) s * m.rows + r, tile = q / 32, lane = q % 32;
                    stream[((tile * (wps / 4) + w / 4) * 32 + lane) * 4 + w % 4] = m.units[((size_t) r * S + s) * wps + w];
                }
        const size_t lo = put(lut.data(), lut.size() * 2), so = put(sc.data(), sc.size() * 2),
                     wo = put(stream.data(), stream.size() * 4);
        if (!tensors.empty()) tensors += ",";
        tensors += "{\"name\":\"" + m.name + "\",\"role\":\"" + m.role + "\",\"rows\":" + std::to_string(m.rows) +
                   ",\"cols\":" + std::to_string(m.cols) + ",\"bits\":" + std::to_string(m.bits) +
                   ",\"lut_off\":" + std::to_string(lo) + ",\"scale_off\":" + std::to_string(so) +
                   ",\"stream_off\":" + std::to_string(wo) + ",\"stream_bytes\":" + std::to_string(stream.size() * 4) +
                   ",\"rot_in\":" + m.rot_in + ",\"rot_out\":" + m.rot_out + "}";
    }
    const std::string json_raw = "{\"model\":{\"arch\":\"qwen3_5\",\"layers\":1,\"hidden\":1024,\"ffn\":1024,\"heads\":4,"
                                 "\"kv_heads\":1,\"head_dim\":256,\"vocab\":64,\"eps\":1e-06,\"rope_theta\":10000000.0},"
                                 "\"tensors\":[" + tensors + "],\"vectors\":[]}";
    std::string json = json_raw;
    json.resize(65536, ' ');
    std::vector<uint8_t> f(0x20, 0);
    std::memcpy(f.data(), "YSKN", 4);
    const uint32_t ver = 1;
    const uint64_t len = (uint64_t) json.size();
    std::memcpy(f.data() + 4, &ver, 4);
    std::memcpy(f.data() + 8, &len, 8);
    f.insert(f.end(), json.begin(), json.end());
    f.insert(f.end(), pay.begin(), pay.end());
    return f;
}

double rel_err(const float* a, const float* b, size_t n) {
    double num = 0, den = 0;
    for (size_t i = 0; i < n; ++i) {
        const double d = (double) a[i] - (double) b[i];
        num += d * d;
        den += (double) b[i] * (double) b[i];
    }
    return den > 0 ? std::sqrt(num / den) : std::sqrt(num);
}

template <class T>
struct Buf {
    std::unique_ptr<strata::core::DeviceArena> arena;
    T* p = nullptr;
    size_t n = 0;
    Buf() = default;
    explicit Buf(size_t count)
        : arena(std::make_unique<strata::core::DeviceArena>(count * sizeof(T) > 0 ? count * sizeof(T) : 1)),
          p(static_cast<T*>(arena->base())),
          n(count) {}
    explicit Buf(const std::vector<T>& host) : Buf(host.size()) {
        if (!host.empty()) p::copy_in(p, host.data(), host.size());
    }
    std::vector<T> get() const {
        std::vector<T> out(n);
        if (n > 0) p::copy_out(out.data(), p, n);
        return out;
    }
};

struct DevMat {
    k::YsknDev d;
    Buf<uint32_t> words;
    Buf<uint16_t> lut8, lut16, sc16;
    Buf<float> tau;
    Buf<int8_t> si, so;
    Buf<int32_t> pout;

    DevMat(const y::Container& c, const y::TensorDesc& t, int nw, const std::vector<int32_t>& perm_out = {}) {
        d.rows = t.physical_rows;
        d.rows_used = t.rows;
        d.cols = t.cols;
        d.bits = t.bits;
        d.n_workers = nw;
        std::vector<uint16_t> l8;
        std::vector<float> tv;
        y::lut8_tau(c, t, l8, tv);
        words = Buf<uint32_t>(y::device_order(c, t));
        lut8 = Buf<uint16_t>(l8);
        lut16 = Buf<uint16_t>(std::vector<uint16_t>(c.lut16(t), c.lut16(t) + (ptrdiff_t) 2 * y::kStates));
        tau = Buf<float>(tv);
        sc16 = Buf<uint16_t>(std::vector<uint16_t>(c.scale16(t), c.scale16(t) + d.rows));
        si = Buf<int8_t>(y::sign_stream(t.rot_in.rule, t.rot_in.sign_seed, t.rot_in.sign_offset, (size_t) d.cols));
        if (t.has_rot_out)
            so = Buf<int8_t>(y::sign_stream(t.rot_out.rule, t.rot_out.sign_seed, t.rot_out.sign_offset, (size_t) d.rows));
        if (!perm_out.empty()) pout = Buf<int32_t>(perm_out);
        d.words = words.p;
        d.lut8 = lut8.p;
        d.lut16 = lut16.p;
        d.tau = tau.p;
        d.scale16 = sc16.p;
        d.sign_in = si.p;
        d.sign_out = t.has_rot_out ? so.p : nullptr;
        d.perm_out = perm_out.empty() ? nullptr : pout.p;
    }
};

void check_decode(const y::Container& c, const y::TensorDesc& t, int nw, const std::vector<float>& x, int max_t,
                  const std::string& tag, bool mma) {
    DevMat dm(c, t, nw);
    const int N = t.physical_rows, K = t.cols;
    std::vector<float> ref((size_t) max_t * N);
    for (int i = 0; i < max_t; ++i) y::gemv_reference(c, t, x.data() + (size_t) i * K, ref.data() + (size_t) i * N);
    Buf<float> dx(x), dy((size_t) max_t * N);
    Buf<uint8_t> scr(k::yskn_scratch_bytes(dm.d, max_t));
    std::vector<float> y1((size_t) N);
    for (int T : {1, 3, 8, 16}) {
        if (T > max_t) continue;
        if (mma) {
            k::yskn_mma_proj(dm.d, dx.p, K, T, dy.p, N, scr.p, nullptr);
        } else {
            // force DP4a directly through yskn_act + yskn_gemv + yskn_finish in chunks of kYsknMaxRows
            const k::YsknScratch s = k::yskn_scratch_parts(dm.d, scr.p);
            for (int t0 = 0; t0 < T; t0 += k::kYsknMaxRows) {
                const int n = std::min(k::kYsknMaxRows, T - t0);
                k::yskn_act(dm.d, dx.p + (size_t) t0 * K, K, n, s.xq, s.alpha, nullptr);
                k::yskn_gemv(dm.d, s.xq, s.alpha, n, s.part, nullptr);
                k::yskn_finish(dm.d, s.part, s.alpha, n, dy.p + (size_t) t0 * N, N, nullptr);
            }
        }
        const std::vector<float> got = dy.get();
        const double e = rel_err(got.data(), ref.data(), (size_t) T * N);
        check(e < 1e-4, tag + (mma ? " mma" : " dp4a") + " T=" + std::to_string(T) + " rel=" + std::to_string(e));
        if (T == 1) {
            y1.assign(got.begin(), got.begin() + N);
        } else {
            const bool exact = std::memcmp(got.data(), y1.data(), (size_t) N * 4) == 0;
            check(exact, tag + (mma ? " mma" : " dp4a") + " T=" + std::to_string(T) + " row-0 bit-exact with T=1");
        }
    }
    if (mma) {
        // verify MMA bit-exactness against DP4a on T=3
        const int T = std::min(3, max_t);
        k::yskn_mma_proj(dm.d, dx.p, K, T, dy.p, N, scr.p, nullptr);
        const std::vector<float> gm = dy.get();
        const k::YsknScratch s = k::yskn_scratch_parts(dm.d, scr.p);
        k::yskn_act(dm.d, dx.p, K, T, s.xq, s.alpha, nullptr);
        k::yskn_gemv(dm.d, s.xq, s.alpha, T, s.part, nullptr);
        k::yskn_finish(dm.d, s.part, s.alpha, T, dy.p, N, nullptr);
        const std::vector<float> gd = dy.get();
        const bool same = std::memcmp(gm.data(), gd.data(), (size_t) T * N * 4) == 0;
        check(same, tag + " mma vs dp4a bit-exact (T=" + std::to_string(T) + ")");
    }
}

void check_prompt_pieces(const y::Container& c, const y::TensorDesc& t, const std::vector<float>& x, int T,
                         const std::string& tag) {
    DevMat dm(c, t, 1);
    const int N = t.physical_rows, K = t.cols;
    // 1. FP16 dequantization (SLM-LUT + coalesced tile) bit-exact against CPU row_rotated rounded to FP16
    Buf<uint16_t> dw16((size_t) N * K);
    k::yskn_dequant_f16(dm.d, dw16.p, nullptr);
    const std::vector<uint16_t> gw16 = dw16.get();
    std::vector<float> row((size_t) K);
    int bad_h16 = 0;
    for (int r = 0; r < N; ++r) {
        y::row_rotated(c, t, r, row.data());
        for (int j = 0; j < K; ++j)
            if (gw16[(size_t) r * K + j] != k::f16_from_f32(row[(size_t) j])) ++bad_h16;
    }
    check(bad_h16 == 0, tag + " dequant_f16 bit-exact (" + std::to_string(bad_h16) + " diffs)");

    // 2. input rotation in FP16
    std::vector<uint16_t> x16((size_t) T * K);
    for (size_t i = 0; i < x16.size(); ++i) x16[i] = k::f16_from_f32(x[i]);
    Buf<uint16_t> dx16(x16), drot((size_t) T * K);
    k::yskn_rotate_in_f16(dm.d, dx16.p, K, T, drot.p, nullptr);
    const std::vector<uint16_t> grot = drot.get();
    const std::vector<int8_t> si = y::sign_stream(t.rot_in.rule, t.rot_in.sign_seed, t.rot_in.sign_offset, (size_t) K);
    std::vector<float> ref_rot((size_t) T * K), got_rot((size_t) T * K);
    for (int r = 0; r < T; ++r) {
        for (int j = 0; j < K; ++j)
            ref_rot[(size_t) r * K + j] = k::f32_from_f16(x16[(size_t) r * K + j]) * (float) si[(size_t) j];
        y::fwht512(ref_rot.data() + (size_t) r * K, (size_t) K);
        for (int j = 0; j < K; ++j) got_rot[(size_t) r * K + j] = k::f32_from_f16(grot[(size_t) r * K + j]);
    }
    const double er_in = rel_err(got_rot.data(), ref_rot.data(), ref_rot.size());
    check(er_in < 1e-3, tag + " rotate_in_f16 rel=" + std::to_string(er_in));

    // 3. output rotation
    std::vector<float> yrot((size_t) T * N);
    for (size_t i = 0; i < yrot.size(); ++i) yrot[i] = x[i % x.size()];
    Buf<float> dyrot(yrot), dyout((size_t) T * N);
    k::yskn_rotate_out(dm.d, dyrot.p, T, dyout.p, N, nullptr);
    const std::vector<float> gyout = dyout.get();
    std::vector<float> ref_out = yrot;
    if (t.has_rot_out) {
        const std::vector<int8_t> so = y::sign_stream(t.rot_out.rule, t.rot_out.sign_seed, t.rot_out.sign_offset, (size_t) N);
        for (int r = 0; r < T; ++r) {
            y::fwht512(ref_out.data() + (size_t) r * N, (size_t) N);
            for (int j = 0; j < N; ++j) ref_out[(size_t) r * N + j] *= (float) so[(size_t) j];
        }
    }
    const double er_out = rel_err(gyout.data(), ref_out.data(), ref_out.size());
    check(er_out < 1e-5, tag + " rotate_out rel=" + std::to_string(er_out));
}

}  // namespace

int main(int argc, char** argv) {
    bool selftest = false;
    std::string fixture;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--selftest") == 0) selftest = true;
        else if (std::strcmp(argv[i], "--fixture") == 0 && i + 1 < argc) fixture = argv[++i];
    }
    if (!selftest && fixture.empty()) selftest = true;

    try {
        (void) strata::core::Runtime::get();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "yskn_parity: %s\n", e.what());
        return 77;
    }

    if (selftest) {
        constexpr uint64_t kBigSeed = 1152921504606846997ull;   // > 2^53: checks quote_long_integers
        std::vector<Mat> mats = {
            {"m4", "body", "{\"kind\":\"H512\",\"m\":2,\"sign_seed\":7,\"sign_offset\":0,\"rule\":\"mulberry32_7919_13\"}",
             "{\"kind\":\"H512\",\"m\":1,\"sign_seed\":7,\"sign_offset\":1024,\"rule\":\"mulberry32_7919_13\"}", 512, 1024, 4, {}},
            {"m6", "body",
             "{\"kind\":\"H512\",\"m\":2,\"sign_seed\":" + std::to_string(kBigSeed) +
                 ",\"sign_offset\":0,\"rule\":\"splitmix64\"}",
             "{\"kind\":\"H512\",\"m\":1,\"sign_seed\":" + std::to_string(kBigSeed) +
                 ",\"sign_offset\":1024,\"rule\":\"splitmix64\"}",
             512, 1024, 6, {}},
            {"m8", "head", "{\"kind\":\"H512\",\"m\":2,\"sign_seed\":7,\"sign_offset\":0,\"rule\":\"mulberry32_7919_13\"}",
             "null", 64, 1024, 8, {}},
            {"m10", "body", "{\"kind\":\"H512\",\"m\":2,\"sign_seed\":19,\"sign_offset\":512,\"rule\":\"splitmix64\"}",
             "{\"kind\":\"H512\",\"m\":1,\"sign_seed\":19,\"sign_offset\":2048,\"rule\":\"splitmix64\"}", 512, 1024, 10, {}},
        };
        const std::vector<uint8_t> bytes = container(mats);
        const y::Container c(bytes.data(), bytes.size());
        check(c.tensors().size() == 4, "header tensor count");
        check(c.find_tensor("m6")->rot_in.sign_seed == kBigSeed, "u64 seed > 2^53 preserved");

        // verify unit_words + device_order round-trip
        for (const Mat& m : mats) {
            const y::TensorDesc& t = *c.find_tensor(m.name);
            const std::vector<uint32_t> dev = y::device_order(c, t);
            const int S = t.seqs(), wps = t.words(), chunks = wps / 4;
            bool ok = true;
            for (int r = 0; r < t.physical_rows && ok; ++r)
                for (int s = 0; s < S && ok; ++s)
                    for (int k0 = 0; k0 < chunks && ok; ++k0)
                        for (int q = 0; q < 4; ++q)
                            if (dev[(((size_t) s * chunks + k0) * t.physical_rows + r) * 4 + q] !=
                                m.units[((size_t) r * S + s) * wps + (size_t) k0 * 4 + q])
                                ok = false;
            check(ok, m.name + " warp->device_order exact");
        }

        std::mt19937 rng(777);  // NOLINT(bugprone-random-generator-seed): reproducible activations.
        std::normal_distribution<float> gauss(0.f, 0.5f);
        constexpr int kMaxT = 16;
        std::vector<float> x((size_t) kMaxT * 1024);
        for (float& v : x) v = gauss(rng);

        const bool mma_ok = k::yskn_mma_usable(nullptr);
        for (const Mat& m : mats) {
            const y::TensorDesc& t = *c.find_tensor(m.name);
            const int nw = m.name == "m6" ? 2 : 1;
            check_decode(c, t, nw, x, kMaxT, m.name, false);
            if (mma_ok) check_decode(c, t, nw, x, kMaxT, m.name, true);
            check_prompt_pieces(c, t, x, 3, m.name);
        }

        // check perm_out on m6 (reversed row order)
        {
            const y::TensorDesc& t = *c.find_tensor("m6");
            std::vector<int32_t> perm((size_t) t.physical_rows);
            for (int i = 0; i < t.physical_rows; ++i) perm[(size_t) i] = t.physical_rows - 1 - i;
            DevMat dm(c, t, 1, perm);
            std::vector<float> ref((size_t) t.physical_rows);
            y::gemv_reference(c, t, x.data(), ref.data());
            Buf<float> dx(std::vector<float>(x.begin(), x.begin() + 1024)), dy((size_t) t.physical_rows);
            Buf<uint8_t> scr(k::yskn_scratch_bytes(dm.d, 1));
            k::yskn_proj(dm.d, dx.p, 1024, 1, dy.p, t.physical_rows, scr.p, nullptr);
            const std::vector<float> got = dy.get();
            std::vector<float> unperm((size_t) t.physical_rows);
            for (int i = 0; i < t.physical_rows; ++i) unperm[(size_t) i] = got[(size_t) perm[(size_t) i]];
            const double e = rel_err(unperm.data(), ref.data(), ref.size());
            check(e < 1e-4, "m6 perm_out rel=" + std::to_string(e));
        }
    }

    if (!fixture.empty()) {
        const y::Container c(fixture);
        check(!c.tensors().empty(), "fixture opened: " + fixture);
        for (const y::TensorDesc& t : c.tensors()) {
            if (t.role == "embedding") {
                const auto si = y::sign_stream(t.rot_in.rule, t.rot_in.sign_seed, t.rot_in.sign_offset, (size_t) t.cols);
                std::vector<float> emb((size_t) t.cols);
                y::embedding_row(c, t, {}, si, 0, emb.data());
                double n2 = 0;
                for (float v : emb) n2 += (double) v * v;
                check(std::isfinite(n2) && n2 > 0.0, "fixture embedding " + t.name + " row 0 finite");
            } else {
                std::vector<float> x((size_t) t.cols, 0.1f);
                check_prompt_pieces(c, t, x, 1, "fixture:" + t.name);
            }
        }
    }

    std::printf("yskn_parity: %d failure(s)\n", failures);
    return failures == 0 ? 0 : 1;
}
