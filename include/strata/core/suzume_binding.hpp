// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/core/suzume_binding.hpp - Python-compatible MT19937 Algorithm R slot draw and
// TokenBinding archive for Suzume-1Bv0 (`SuzumeBindingForCausalLM`).
//
// Header-only and SYCL-free so unit parity tests and host/GPU engines share one implementation.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

namespace strata::core {

/// Round float32 to bfloat16 (round-to-nearest-even) and back to float32, matching PyTorch `.to(torch.bfloat16)`.
inline float bf16_round_f32(float x) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u) {
        // Inf or NaN: preserve Inf, quiet NaN
        if ((u & 0x007FFFFFu) != 0) u |= 0x00400000u;
        u &= 0xFFFF0000u;
    } else {
        const uint32_t lsb = (u >> 16) & 1u;
        u += 0x7FFFu + lsb;
        u &= 0xFFFF0000u;
    }
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

inline float bf16_bits_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

/// Exact C++ reproduction of Python 3's `random.Random(seed).randrange(stop)` for non-negative `seed` and `stop >= 1`.
/// Needed for CausalSDAMemory Algorithm R when `written >= capacity` (`seed = (sda_seed << 48) + written`), so long
/// contexts (> 8192 tokens) evict the exact same archive slots as PyTorch's `modeling_suzume.py`.
inline uint64_t python_mt19937_randrange(uint64_t seed, uint64_t stop) noexcept {
    if (stop <= 1) return 0;

    // 1. Decompose non-negative integer seed into little-endian 32-bit words (CPython `_randommodule.c: random_seed`).
    uint32_t key[2] = {0, 0};
    size_t key_len = 0;
    if (seed == 0) {
        key[0] = 0;
        key_len = 1;
    } else {
        uint64_t s = seed;
        while (s != 0 && key_len < 2) {
            key[key_len++] = static_cast<uint32_t>(s & 0xFFFFFFFFULL);
            s >>= 32;
        }
    }

    // 2. MT19937 `init_by_array` (identical to CPython's `init_by_array`).
    constexpr int N = 624;
    constexpr int M = 397;
    constexpr uint32_t MATRIX_A = 0x9908B0DFu;
    constexpr uint32_t UPPER_MASK = 0x80000000u;
    constexpr uint32_t LOWER_MASK = 0x7FFFFFFFu;

    std::array<uint32_t, N> mt{};
    mt[0] = 19650218u;
    for (int i = 1; i < N; ++i) {
        mt[static_cast<size_t>(i)] =
            1812433253u * (mt[static_cast<size_t>(i - 1)] ^ (mt[static_cast<size_t>(i - 1)] >> 30)) +
            static_cast<uint32_t>(i);
    }
    int i = 1;
    size_t j = 0;
    int k = (N > static_cast<int>(key_len)) ? N : static_cast<int>(key_len);
    for (; k > 0; --k) {
        mt[static_cast<size_t>(i)] =
            (mt[static_cast<size_t>(i)] ^
             ((mt[static_cast<size_t>(i - 1)] ^ (mt[static_cast<size_t>(i - 1)] >> 30)) * 1664525u)) +
            key[j] + static_cast<uint32_t>(j);
        ++i;
        ++j;
        if (i >= N) {
            mt[0] = mt[N - 1];
            i = 1;
        }
        if (j >= key_len) j = 0;
    }
    for (k = N - 1; k > 0; --k) {
        mt[static_cast<size_t>(i)] =
            (mt[static_cast<size_t>(i)] ^
             ((mt[static_cast<size_t>(i - 1)] ^ (mt[static_cast<size_t>(i - 1)] >> 30)) * 1566083941u)) -
            static_cast<uint32_t>(i);
        ++i;
        if (i >= N) {
            mt[0] = mt[N - 1];
            i = 1;
        }
    }
    mt[0] = 0x80000000u;

    int index = N;
    auto genrand_uint32 = [&]() -> uint32_t {
        if (index >= N) {
            static constexpr uint32_t mag01[2] = {0u, MATRIX_A};
            int kk = 0;
            for (; kk < N - M; ++kk) {
                const uint32_t y =
                    (mt[static_cast<size_t>(kk)] & UPPER_MASK) | (mt[static_cast<size_t>(kk + 1)] & LOWER_MASK);
                mt[static_cast<size_t>(kk)] = mt[static_cast<size_t>(kk + M)] ^ (y >> 1) ^ mag01[y & 1u];
            }
            for (; kk < N - 1; ++kk) {
                const uint32_t y =
                    (mt[static_cast<size_t>(kk)] & UPPER_MASK) | (mt[static_cast<size_t>(kk + 1)] & LOWER_MASK);
                mt[static_cast<size_t>(kk)] = mt[static_cast<size_t>(kk + (M - N))] ^ (y >> 1) ^ mag01[y & 1u];
            }
            const uint32_t y = (mt[N - 1] & UPPER_MASK) | (mt[0] & LOWER_MASK);
            mt[N - 1] = mt[M - 1] ^ (y >> 1) ^ mag01[y & 1u];
            index = 0;
        }
        uint32_t y = mt[static_cast<size_t>(index++)];
        y ^= (y >> 11);
        y ^= (y << 7) & 0x9D2C5680u;
        y ^= (y << 15) & 0xEFC60000u;
        y ^= (y >> 18);
        return y;
    };

    // 3. CPython `Random._randbelow_with_getrandbits(stop)`.
    int bits = 0;
    for (uint64_t tmp = stop; tmp != 0; tmp >>= 1) ++bits;
    auto getrandbits = [&](int kbits) -> uint64_t {
        if (kbits <= 0) return 0;
        if (kbits <= 32) return static_cast<uint64_t>(genrand_uint32() >> (32 - kbits));
        const uint64_t lo = static_cast<uint64_t>(genrand_uint32());
        const uint64_t hi = static_cast<uint64_t>(genrand_uint32() >> (64 - kbits));
        return lo | (hi << 32);
    };

    uint64_t r = getrandbits(bits);
    while (r >= stop) r = getrandbits(bits);
    return r;
}

/// Host-side TokenBinding branch matching `modeling_suzume.py: TokenBinding`.
/// Depends solely on input token IDs; runs in ~1 us/tok on CPU and outputs at most one (token_id, delta) boost per row.
class SuzumeTokenBinding {
public:
    struct Boost {
        int32_t row = 0;       ///< row index inside the logits slice [0, n - first)
        int32_t token_id = 0;  ///< vocabulary index to add `delta` to
        float delta = 0.0f;    ///< positive logit boost
    };

    struct State {
        std::vector<int64_t> tail;       ///< recent input token IDs (up to lookback + 3)
        std::vector<int64_t> keys;       ///< packed (prior+1)*(vocab+1)+(id+1)
        std::vector<int64_t> vals;       ///< surface[id]
        std::vector<float> pr;           ///< priority (salience + pseudo-random tie breaker)
        std::vector<int64_t> pp;         ///< absolute token position of write
    };

    bool init(int64_t vocab, int64_t buckets, const uint16_t* endpoint_bf16, const uint16_t* writer_bf16,
              const uint16_t* reader_bf16, const int64_t* surface_i64, std::string& err, int64_t capacity = 256,
              int64_t lookback = 48, int64_t write_window = 12) {
        if (vocab <= 0 || buckets <= 0 || capacity < 1 || write_window < 1 || write_window > lookback ||
            !endpoint_bf16 || !writer_bf16 || !reader_bf16 || !surface_i64) {
            err = "suzume token_binding: invalid configuration or null weight pointer";
            return false;
        }
        vocab_ = vocab;
        buckets_ = buckets;
        capacity_ = capacity;
        lookback_ = lookback;
        write_window_ = write_window;
        const size_t n_emb = static_cast<size_t>(buckets) * 4u;
        endpoint_.resize(n_emb);
        writer_.resize(n_emb);
        reader_.resize(n_emb);
        for (size_t i = 0; i < n_emb; ++i) {
            endpoint_[i] = bf16_bits_to_f32(endpoint_bf16[i]);
            writer_[i] = bf16_bits_to_f32(writer_bf16[i]);
            reader_[i] = bf16_bits_to_f32(reader_bf16[i]);
        }
        surface_.assign(surface_i64, surface_i64 + static_cast<size_t>(vocab));
        reset();
        return true;
    }

    void reset() { state_ = State{}; }
    const State& state() const noexcept { return state_; }
    void set_state(State s) { state_ = std::move(s); }
    int64_t vocab() const noexcept { return vocab_; }
    int64_t capacity() const noexcept { return capacity_; }
    int64_t lookback() const noexcept { return lookback_; }

    /// Serializes `state_` into an opaque byte blob (for ConversationCache snapshots).
    void serialize(std::vector<uint8_t>& out) const {
        auto push_u64 = [&](uint64_t v) {
            const size_t off = out.size();
            out.resize(off + 8);
            std::memcpy(out.data() + off, &v, 8);
        };
        auto push_bytes = [&](const void* p, size_t n) {
            if (n == 0) return;
            const size_t off = out.size();
            out.resize(off + n);
            std::memcpy(out.data() + off, p, n);
        };
        push_u64(0x535A424E44303031ULL);  // "SZBND001"
        push_u64(static_cast<uint64_t>(state_.tail.size()));
        push_u64(static_cast<uint64_t>(state_.keys.size()));
        push_bytes(state_.tail.data(), state_.tail.size() * sizeof(int64_t));
        push_bytes(state_.keys.data(), state_.keys.size() * sizeof(int64_t));
        push_bytes(state_.vals.data(), state_.vals.size() * sizeof(int64_t));
        push_bytes(state_.pr.data(), state_.pr.size() * sizeof(float));
        push_bytes(state_.pp.data(), state_.pp.size() * sizeof(int64_t));
    }

    bool deserialize(const uint8_t* data, size_t bytes, size_t& consumed, std::string& err) {
        size_t off = 0;
        auto read_u64 = [&](uint64_t& v) -> bool {
            if (off + 8 > bytes) return false;
            std::memcpy(&v, data + off, 8);
            off += 8;
            return true;
        };
        uint64_t magic = 0, n_tail = 0, n_keys = 0;
        if (!read_u64(magic) || magic != 0x535A424E44303031ULL || !read_u64(n_tail) || !read_u64(n_keys)) {
            err = "suzume token_binding: corrupt snapshot header";
            return false;
        }
        if (n_tail > static_cast<uint64_t>(lookback_ + 3) || n_keys > static_cast<uint64_t>(capacity_ + 16)) {
            err = "suzume token_binding: snapshot size out of bounds";
            return false;
        }
        const size_t need = static_cast<size_t>(n_tail) * sizeof(int64_t) +
                            static_cast<size_t>(n_keys) * (sizeof(int64_t) * 3u + sizeof(float));
        if (off + need > bytes) {
            err = "suzume token_binding: truncated snapshot payload";
            return false;
        }
        State s;
        s.tail.resize(static_cast<size_t>(n_tail));
        s.keys.resize(static_cast<size_t>(n_keys));
        s.vals.resize(static_cast<size_t>(n_keys));
        s.pr.resize(static_cast<size_t>(n_keys));
        s.pp.resize(static_cast<size_t>(n_keys));
        auto pull = [&](void* dst, size_t n) {
            if (n == 0) return;
            std::memcpy(dst, data + off, n);
            off += n;
        };
        pull(s.tail.data(), s.tail.size() * sizeof(int64_t));
        pull(s.keys.data(), s.keys.size() * sizeof(int64_t));
        pull(s.vals.data(), s.vals.size() * sizeof(int64_t));
        pull(s.pr.data(), s.pr.size() * sizeof(float));
        pull(s.pp.data(), s.pp.size() * sizeof(int64_t));
        state_ = std::move(s);
        consumed = off;
        return true;
    }

    /// Advances the TokenBinding archive on `ids[0..n)` starting at absolute token position `pos`.
    /// Produces boosts only for rows in `[first, n)` (mapped to `row = t - first`).
    void update(const int32_t* ids, int64_t n, int64_t pos, int64_t first, std::vector<Boost>& out_boosts) {
        out_boosts.clear();
        if (n <= 0) return;
        const int64_t first_clamped = std::clamp<int64_t>(first, 0, n);

        // Build `text = cat(tail, ids)`
        const size_t tail_len = state_.tail.size();
        const size_t total = tail_len + static_cast<size_t>(n);
        std::vector<int64_t> text(total);
        for (size_t k = 0; k < tail_len; ++k) text[k] = state_.tail[k];
        for (int64_t k = 0; k < n; ++k) text[tail_len + static_cast<size_t>(k)] = static_cast<int64_t>(ids[k]);

        // Compute `context(text)`: endpoint, write, read, addr.
        // Matches BF16 arithmetic of PyTorch's `sum(embedding((f + 1) % buckets)[..., i])`.
        std::vector<float> end_s(total), wr_s(total), rd_s(total);
        std::vector<int64_t> addr(total);
        auto bkt = [&](int64_t f) -> size_t {
            int64_t m = (f + 1) % buckets_;
            if (m < 0) m += buckets_;
            return static_cast<size_t>(m);
        };
        auto classify4 = [&](const std::vector<float>& w, int64_t f0, int64_t f1, int64_t f2, int64_t f3) -> float {
            // Python `sum(gen)` adds left to right starting from integer 0: (((0 + e0) + e1) + e2) + e3 in BF16.
            float acc = w[bkt(f0) * 4u + 0u];
            acc = bf16_round_f32(acc + w[bkt(f1) * 4u + 1u]);
            acc = bf16_round_f32(acc + w[bkt(f2) * 4u + 2u]);
            acc = bf16_round_f32(acc + w[bkt(f3) * 4u + 3u]);
            return acc;
        };
        for (size_t t = 0; t < total; ++t) {
            const int64_t f0 = text[t];
            const int64_t f1 = t >= 1 ? text[t - 1] : -1;
            const int64_t f2 = t >= 2 ? text[t - 2] : -1;
            const int64_t f3 = t >= 3 ? text[t - 3] : -1;
            end_s[t] = classify4(endpoint_, f0, f1, f2, f3);
            // Note: writer uses (prior, before, third, ids) order!
            wr_s[t] = classify4(writer_, f1, f2, f3, f0);
            rd_s[t] = classify4(reader_, f0, f1, f2, f3);
            addr[t] = (f1 + 1) * (vocab_ + 1) + (f0 + 1);
        }

        // `select(scores, addresses, width)` for the last `n` positions only.
        auto select_window = [&](const std::vector<float>& sc, const std::vector<int64_t>& ad, int64_t width,
                                 bool shift_right, std::vector<int64_t>& out_a, std::vector<float>& out_c) {
            out_a.resize(static_cast<size_t>(n));
            out_c.resize(static_cast<size_t>(n));
            for (int64_t k = 0; k < n; ++k) {
                const int64_t t = static_cast<int64_t>(tail_len) + k;
                // Window indices w in [0, width): source position in `sc`/`ad` is `p = t - (width - 1) + w - (shift_right ? 1 : 0)`.
                int64_t best_w = 0;
                int64_t best_score_key = 0;
                float best_val = -1e4f;
                int64_t best_addr = -1;
                for (int64_t w = 0; w < width; ++w) {
                    const int64_t src = t - (width - 1) + w - (shift_right ? 1 : 0);
                    const float sv = (src >= 0 && src < static_cast<int64_t>(total)) ? sc[static_cast<size_t>(src)] : -1e4f;
                    const int64_t av = (src >= 0 && src < static_cast<int64_t>(total)) ? ad[static_cast<size_t>(src)] : -1;
                    const int64_t key = (sv > 0.0f) ? (w + 1) : 0;
                    if (w == 0 || key > best_score_key) {
                        best_w = w;
                        best_score_key = key;
                        best_val = sv;
                        best_addr = av;
                    }
                }
                (void) best_w;
                out_a[static_cast<size_t>(k)] = best_addr;
                out_c[static_cast<size_t>(k)] = best_val;
            }
        };

        std::vector<int64_t> qa, ka;
        std::vector<float> conf, kconf;
        select_window(end_s, addr, lookback_, false, qa, conf);
        select_window(end_s, addr, write_window_, true, ka, kconf);

        const float* wr = wr_s.data() + tail_len;
        const float* rd = rd_s.data() + tail_len;

        auto sigmoid_bf16 = [](float x) -> float {
            const float s = 1.0f / (1.0f + std::exp(-x));
            return bf16_round_f32(s);
        };

        int64_t i = 0;
        while (i < n) {
            const int64_t abs_i = pos + i;
            const int64_t rem = abs_i % 16;
            const int64_t j = std::min<int64_t>(n, i + (16 - rem));
            const int64_t block_start = (abs_i / 16) * 16;
            const int64_t s = std::max<int64_t>(i, first_clamped);

            // Read phase: only see entries written in strictly earlier 16-token blocks (`pp < block_start && pr > 0`).
            if (s < j && !state_.keys.empty()) {
                const size_t m = state_.keys.size();
                for (int64_t t = s; t < j; ++t) {
                    const float ct = conf[static_cast<size_t>(t)];
                    const float rt = rd[static_cast<size_t>(t)];
                    if (!(ct > 0.0f) || !(rt > 0.0f)) continue;
                    const int64_t qaddr = qa[static_cast<size_t>(t)];
                    int64_t best_pp = -1;
                    size_t winner = 0;
                    bool found = false;
                    for (size_t e = 0; e < m; ++e) {
                        if (state_.keys[e] == qaddr && state_.pp[e] < block_start && state_.pr[e] > 0.0f) {
                            if (!found || state_.pp[e] > best_pp) {
                                found = true;
                                best_pp = state_.pp[e];
                                winner = e;
                            }
                        }
                    }
                    if (!found || !(state_.pr[winner] > 0.0f)) continue;
                    const int64_t val = state_.vals[winner];
                    if (val < 0 || val >= vocab_) continue;
                    // `boost = 24 * rd.sigmoid() * conf.sigmoid()` in BF16 (matching PyTorch)
                    const float b0 = bf16_round_f32(24.0f * sigmoid_bf16(rt));
                    const float boost = bf16_round_f32(b0 * sigmoid_bf16(ct));
                    if (boost != 0.0f) {
                        out_boosts.push_back(Boost{
                            static_cast<int32_t>(t - first_clamped),
                            static_cast<int32_t>(val),
                            boost,
                        });
                    }
                }
            }

            // Write phase for [i, j)
            for (int64_t t = i; t < j; ++t) {
                const int64_t p = pos + t;
                const int64_t lcg = (p * 1103515245LL + 12345LL) % 2147483647LL;
                const float noise = static_cast<float>(lcg) / 2147483647.0f;
                const float wt = wr[static_cast<size_t>(t)];
                const float kc = kconf[static_cast<size_t>(t)];
                const float pr = (!(wt > 0.0f) || !(kc > 0.0f)) ? -1e4f : (wt + 0.2f * noise);
                const int64_t tid = static_cast<int64_t>(ids[t]);
                const int64_t surf = (tid >= 0 && tid < vocab_) ? surface_[static_cast<size_t>(tid)] : 0;
                state_.keys.push_back(ka[static_cast<size_t>(t)]);
                state_.vals.push_back(surf);
                state_.pr.push_back(pr);
                state_.pp.push_back(p);
            }

            // Compact at 16-token block boundary if over capacity (descending stable_sort by priority).
            if ((pos + j) % 16 == 0 && static_cast<int64_t>(state_.pr.size()) > capacity_) {
                std::vector<size_t> idx(state_.pr.size());
                std::iota(idx.begin(), idx.end(), 0);
                std::stable_sort(idx.begin(), idx.end(), [&](size_t a, size_t b) {
                    return state_.pr[a] > state_.pr[b];
                });
                const size_t cap = static_cast<size_t>(capacity_);
                std::vector<int64_t> nk(cap), nv(cap), np(cap);
                std::vector<float> npr(cap);
                for (size_t c = 0; c < cap; ++c) {
                    const size_t k = idx[c];
                    nk[c] = state_.keys[k];
                    nv[c] = state_.vals[k];
                    npr[c] = state_.pr[k];
                    np[c] = state_.pp[k];
                }
                state_.keys.swap(nk);
                state_.vals.swap(nv);
                state_.pr.swap(npr);
                state_.pp.swap(np);
            }
            i = j;
        }

        // Retain last `lookback + 3` tokens in `tail`.
        const size_t keep_tail = static_cast<size_t>(lookback_ + 3);
        const size_t start_tail = total > keep_tail ? (total - keep_tail) : 0;
        state_.tail.assign(text.begin() + static_cast<std::ptrdiff_t>(start_tail), text.end());
    }

private:
    int64_t vocab_ = 0;
    int64_t buckets_ = 0;
    int64_t capacity_ = 256;
    int64_t lookback_ = 48;
    int64_t write_window_ = 12;
    std::vector<float> endpoint_;
    std::vector<float> writer_;
    std::vector<float> reader_;
    std::vector<int64_t> surface_;
    State state_;
};

}  // namespace strata::core
