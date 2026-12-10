// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/program/media_cache.hpp - engine-owned LRU cache of immutable image embeddings, SVM1 manifest
// resolution, and ENC/ENCM/ENCB/ENCMB protocol parsing shared by both serve engines (header-only, CPU-only).
#pragma once

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <list>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace strata::program {

inline constexpr int32_t kSve1Magic = 0x31455653;

/// One encoded image's immutable embedding rows retained inside the engine across requests.
struct MediaBlock {
    int64_t n_rows = 0;
    int64_t nx = 0;
    int64_t ny = 0;
    int64_t dim = 0;
    std::shared_ptr<const std::vector<float>> rows;
};

/// Byte-budgeted LRU cache mapping opaque per-process handles to immutable `MediaBlock`s.
/// A request that retrieves a block keeps ownership of its `shared_ptr` even if the cache later evicts the handle.
class MediaCache {
public:
    explicit MediaCache(size_t budget = 256ull << 20) : budget_(budget) {}

    std::string put(MediaBlock block) {
        if (!block.rows) return {};
        const size_t bytes = block.rows->size() * sizeof(float);
        if (bytes == 0 || bytes > budget_) return {};
        if (epoch_.empty()) {
            std::random_device rd;
            for (int i = 0; i < 4; ++i) epoch_ += std::to_string(rd()) + "-";
        }
        while (bytes_ > budget_ - bytes && !entries_.empty()) {
            bytes_ -= entries_.back().block.rows->size() * sizeof(float);
            entries_.pop_back();
        }
        const std::string id = epoch_ + std::to_string(++serial_);
        entries_.push_front({id, std::move(block)});
        bytes_ += bytes;
        return id;
    }

    bool get(const std::string& id, MediaBlock& out) {
        for (auto it = entries_.begin(); it != entries_.end(); ++it) {
            if (it->id != id) continue;
            out = it->block;
            entries_.splice(entries_.begin(), entries_, it);
            return true;
        }
        return false;
    }

    void clear() {
        entries_.clear();
        bytes_ = 0;
    }

    size_t bytes() const { return bytes_; }
    size_t size() const { return entries_.size(); }

private:
    struct Entry {
        std::string id;
        MediaBlock block;
    };
    std::list<Entry> entries_;
    size_t bytes_ = 0;
    size_t budget_ = 256ull << 20;
    uint64_t serial_ = 0;
    std::string epoch_;
};

/// Parsed in-engine image encoding request:
///   ENC   <img1> <out1> [<img2> <out2> ...]
///   ENCM  <img1> <out1> [<img2> <out2> ...]          (retain embeddings in MediaCache, reply with media=<handle>)
///   ENCB  <max> <min> <img1> <out1> [<img2> <out2> ...]
///   ENCMB <max> <min> <img1> <out1> [<img2> <out2> ...]
struct EncCommand {
    bool retain = false;
    bool has_budget = false;
    int64_t max_tokens = 0;
    int64_t min_tokens = 0;
    std::vector<std::pair<std::string, std::string>> jobs;
};

inline bool is_enc_command(const std::string& line) {
    return line.rfind("ENC ", 0) == 0 || line.rfind("ENCM ", 0) == 0 ||
           line.rfind("ENCB ", 0) == 0 || line.rfind("ENCMB ", 0) == 0;
}

inline bool parse_enc_command(const std::string& line, EncCommand& out, std::string& err) {
    out = EncCommand{};
    std::istringstream in(line);
    std::string head;
    if (!(in >> head)) {
        err = "expected: ENC <image> <out> ...";
        return false;
    }
    if (head == "ENC") {
        out.retain = false;
        out.has_budget = false;
    } else if (head == "ENCM") {
        out.retain = true;
        out.has_budget = false;
    } else if (head == "ENCB") {
        out.retain = false;
        out.has_budget = true;
    } else if (head == "ENCMB") {
        out.retain = true;
        out.has_budget = true;
    } else {
        err = "expected: ENC, ENCM, ENCB or ENCMB";
        return false;
    }
    if (out.has_budget) {
        std::string smax, smin;
        if (!(in >> smax >> smin)) {
            err = "expected: " + head + " <max> <min> <image> <out> ...";
            return false;
        }
        auto parse_i64 = [](const std::string& s, int64_t& v) {
            if (s.empty()) return false;
            char* end = nullptr;
            errno = 0;
            const long long x = std::strtoll(s.c_str(), &end, 10);
            if (errno != 0 || end != s.c_str() + s.size() || x < 0) return false;
            v = (int64_t) x;
            return true;
        };
        if (!parse_i64(smax, out.max_tokens) || !parse_i64(smin, out.min_tokens) ||
            out.max_tokens <= 0 || out.min_tokens > out.max_tokens) {
            err = "invalid token budget in " + head;
            return false;
        }
    }
    std::vector<std::string> words;
    std::string w;
    while (in >> w) words.push_back(std::move(w));
    if (words.empty() || words.size() % 2 != 0) {
        err = "expected pairs of <image> <out> in " + head;
        return false;
    }
    out.jobs.reserve(words.size() / 2);
    for (size_t i = 0; i < words.size(); i += 2) out.jobs.emplace_back(std::move(words[i]), std::move(words[i + 1]));
    return true;
}

/// Reads either an `SVM1\n` media manifest (resolving opaque handles from `cache`) or a legacy binary `SVE1` file
/// into `blocks`.  On `SVM1` miss, sets `err = "media cache miss"` so the server can fall back to legacy `SVE1`.
inline bool read_geni_media_file(const std::string& path, int64_t expected_dim, MediaCache& cache,
                                 std::vector<MediaBlock>& blocks, std::string& err) {
    blocks.clear();
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "cannot open " + path;
        return false;
    }

    char magic[5] = {};
    f.read(magic, 5);
    const bool manifest = f.gcount() == 5 && std::memcmp(magic, "SVM1\n", 5) == 0;
    if (manifest) {
        std::string handle;
        while (std::getline(f, handle)) {
            if (!handle.empty() && handle.back() == '\r') handle.pop_back();
            if (handle.empty()) continue;
            if (handle.size() > 256) {
                err = "bad media manifest";
                return false;
            }
            MediaBlock b;
            if (!cache.get(handle, b)) {
                err = "media cache miss";
                return false;
            }
            if (b.n_rows < 1 || b.nx < 1 || b.ny < 1 || b.nx * b.ny != b.n_rows || b.dim != expected_dim ||
                !b.rows || b.rows->size() != (size_t) (b.n_rows * b.dim)) {
                err = "bad media cache entry";
                return false;
            }
            blocks.push_back(std::move(b));
        }
        return true;
    }

    f.clear();
    f.seekg(0, std::ios::beg);
    if (!f) {
        err = "cannot rewind " + path;
        return false;
    }
    for (;;) {
        int32_t hdr[5] = {};
        f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
        const std::streamsize got = f.gcount();
        if (got == 0) break;
        if (got != (std::streamsize) sizeof(hdr) || hdr[0] != kSve1Magic || hdr[1] < 1 || hdr[2] < 1 || hdr[3] < 1 ||
            (int64_t) hdr[2] * (int64_t) hdr[3] != (int64_t) hdr[1] || (int64_t) hdr[4] != expected_dim) {
            err = "bad embeddings file (expected xestrata-vision records of width " +
                  std::to_string((long long) expected_dim) + ")";
            return false;
        }
        if ((uint64_t) hdr[1] > (std::numeric_limits<size_t>::max)() / sizeof(float) / (uint64_t) hdr[4]) {
            err = "bad embeddings file";
            return false;
        }
        const size_t cnt = (size_t) hdr[1] * (size_t) hdr[4];
        auto rows = std::make_shared<std::vector<float>>(cnt);
        f.read(reinterpret_cast<char*>(rows->data()), (std::streamsize) (cnt * sizeof(float)));
        if (f.gcount() != (std::streamsize) (cnt * sizeof(float))) {
            err = "short embeddings file";
            return false;
        }
        MediaBlock b;
        b.n_rows = hdr[1];
        b.nx = hdr[2];
        b.ny = hdr[3];
        b.dim = hdr[4];
        b.rows = std::move(rows);
        blocks.push_back(std::move(b));
    }
    return true;
}

}  // namespace strata::program
