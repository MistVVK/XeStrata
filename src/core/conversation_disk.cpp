// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include "strata/core/conversation_disk.hpp"
#include "conversation_checked.hpp"
#include "strata/core/prefix_cache.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/platform/thread_name.hpp"

#ifdef STRATA_HAVE_BLOSC2
#include <blosc2.h>
#endif

#include <fcntl.h>
#include <sys/stat.h>
#if defined(_WIN32)
#include <io.h>
#else
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <limits>
#include <optional>
#include <system_error>
#include <thread>
#include <utility>

namespace strata::core {
namespace {
namespace fs = std::filesystem;
using conversation_detail::add;
using conversation_detail::product;

constexpr char kMagic[4] = {'X', 'S', 'C', 'V'};
constexpr uint32_t kVersion = 1, kVersionLoop = 2;
constexpr uint8_t kCodecNone = 0, kCodecBlosc2 = 1;
// A compressed part is a run of chunks of this many raw bytes (the last one shorter), each its compressed size and
// one c-blosc2 chunk.  It is a ConversationBuffer segment, so a freshly sized buffer takes a chunk in one piece.
constexpr size_t kChunk = ConversationBuffer::segment_bytes;
constexpr const char* kExtension = ".xsc";
// a header is the conversation's token IDs and a few hundred bytes more: anything far larger is a damaged file
constexpr uint64_t kMaxHeader = uint64_t{1} << 30;
constexpr uint64_t kMaxLayers = 4096;   // K/V layers in a file: far more than any model has
constexpr uint64_t kFnvOffset = 1469598103934665603ull, kFnvPrime = 1099511628211ull;

// FNV-1a over 64-bit words in four independent lanes, so a multi-GB file hashes at memory speed rather than at
// one multiply per byte.  Each step is a bijection of its lane, so any one changed word changes the digest.  It
// detects damage; it is not a defence against a crafted file (the folder is the user's own, mode 0700).
class Hash {
public:
    void update(const void* data, size_t n) {
        const auto* p = static_cast<const uint8_t*>(data);
        total_ += n;
        if (pending_) {
            const size_t take = std::min(n, sizeof block_ - pending_);
            std::memcpy(block_ + pending_, p, take);
            pending_ += take; p += take; n -= take;
            if (pending_ < sizeof block_) return;
            mix(block_);
            pending_ = 0;
        }
        for (; n >= sizeof block_; p += sizeof block_, n -= sizeof block_) mix(p);
        std::memcpy(block_, p, n);
        pending_ = n;
    }
    uint64_t digest() const {
        uint64_t h = kFnvOffset;
        for (uint64_t lane : lanes_) h = (h ^ lane) * kFnvPrime;
        for (size_t i = 0; i < pending_; ++i) h = (h ^ block_[i]) * kFnvPrime;
        h = (h ^ total_) * kFnvPrime;
        // a multiply carries a word's high bits only upward: splitmix64's finalizer spreads them over the digest,
        // so two names that differ in one setting do not share their low half
        h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ull;
        h = (h ^ (h >> 27)) * 0x94d049bb133111ebull;
        return h ^ (h >> 31);
    }

private:
    void mix(const uint8_t* p) {
        for (size_t i = 0; i < 4; ++i) {
            uint64_t w;
            std::memcpy(&w, p + 8 * i, 8);
            lanes_[i] = (lanes_[i] ^ w) * kFnvPrime;
        }
    }
    uint64_t lanes_[4] = {kFnvOffset, kFnvOffset ^ 1, kFnvOffset ^ 2, kFnvOffset ^ 3};
    uint8_t block_[32] = {};
    size_t pending_ = 0;
    uint64_t total_ = 0;
};

#if !defined(_WIN32)
// The CPUs the process may use, taken before main: the serve loop pins its own thread to one core
// (SessionLoopScratch), and threads spawned from that thread (c-blosc2 or the background disk writer) would
// otherwise inherit that single core.
struct StartAffinity {
    cpu_set_t set;
    bool ok;
    StartAffinity() noexcept {
        CPU_ZERO(&set);
        ok = sched_getaffinity(0, sizeof set, &set) == 0 && CPU_COUNT(&set) > 0;
    }
};
const StartAffinity g_start_affinity;

void restore_start_affinity() noexcept {
    if (g_start_affinity.ok)
        pthread_setaffinity_np(pthread_self(), sizeof g_start_affinity.set, &g_start_affinity.set);
}
#else
void restore_start_affinity() noexcept {}
#endif

#ifdef STRATA_HAVE_BLOSC2
#if defined(_WIN32)
// A thread Windows starts takes the process's CPU Sets, not its creator's selection (SessionLoopScratch's pin), so
// c-blosc2's threads already have every CPU.
struct WideAffinity {
    WideAffinity() {}
};

int16_t blosc2_threads(bool background = false) {
    const int n = std::clamp((int) std::thread::hardware_concurrency(), 1, 256);
    return (int16_t) (background ? std::clamp(n / 4, 1, 4) : n);
}
#else
// While c-blosc2 runs synchronously, the calling thread (and the threads it starts) may use those CPUs; then its pin
// comes back.
class WideAffinity {
public:
    WideAffinity() {
        restore_ = g_start_affinity.ok && pthread_getaffinity_np(pthread_self(), sizeof saved_, &saved_) == 0 &&
                   pthread_setaffinity_np(pthread_self(), sizeof g_start_affinity.set, &g_start_affinity.set) == 0;
    }
    WideAffinity(const WideAffinity&) = delete;
    WideAffinity& operator=(const WideAffinity&) = delete;
    ~WideAffinity() { if (restore_) pthread_setaffinity_np(pthread_self(), sizeof saved_, &saved_); }

private:
    cpu_set_t saved_;
    bool restore_ = false;
};

// Every CPU the process may use during synchronous save/load; capped to 1..4 on the background writer thread so
// compression does not contend with the active CPU expert pool.
int16_t blosc2_threads(bool background = false) {
    const int n = g_start_affinity.ok ? CPU_COUNT(&g_start_affinity.set) : (int) std::thread::hardware_concurrency();
    const int all = std::clamp(n, 1, 256);
    return (int16_t) (background ? std::clamp(all / 4, 1, 4) : all);
}
#endif

struct Blosc2Context {
    blosc2_context* ctx = nullptr;
    Blosc2Context() = default;
    Blosc2Context(const Blosc2Context&) = delete;
    Blosc2Context& operator=(const Blosc2Context&) = delete;
    ~Blosc2Context() { if (ctx != nullptr) blosc2_free_ctx(ctx); }
};

void blosc2_once() {
    static const bool ready = (blosc2_init(), true);   // once per process; the contexts do the rest
    (void) ready;
}

// One chunk of a compressed part, as both engines' files store it: ZSTD at level 1 after a byte shuffle by the
// element size (`c` is that size's context).  The compressed size, or -1.
int compress_chunk(Blosc2Context& c, const uint8_t* src, size_t len, int typesize, std::vector<uint8_t>& packed,
                   bool background = false) {
    if (c.ctx == nullptr) {
        blosc2_cparams cp = BLOSC2_CPARAMS_DEFAULTS;   // its one filter is the byte shuffle
        cp.compcode = BLOSC_ZSTD;
        cp.clevel = 1;
        cp.typesize = typesize;
        cp.nthreads = blosc2_threads(background);
        c.ctx = blosc2_create_cctx(cp);
    }
    packed.resize(len + BLOSC2_MAX_OVERHEAD);
    return c.ctx == nullptr ? -1 : blosc2_compress_ctx(c.ctx, src, (int32_t) len, packed.data(), (int32_t) packed.size());
}

// The chunk of `bytes` at `packed` back into the `len` bytes at `dst`: its sizes are checked first, and c-blosc2
// checks the rest itself.
bool decompress_chunk(Blosc2Context& c, const uint8_t* packed, uint64_t bytes, uint8_t* dst, size_t len) {
    if (bytes < BLOSC_MIN_HEADER_LENGTH || bytes > len + BLOSC2_MAX_OVERHEAD) return false;
    int32_t raw = 0, stored = 0, block = 0;
    if (blosc2_cbuffer_sizes(packed, &raw, &stored, &block) < 0 || (size_t) raw != len || (uint64_t) stored != bytes)
        return false;
    if (c.ctx == nullptr) {
        blosc2_dparams dp = BLOSC2_DPARAMS_DEFAULTS;
        dp.nthreads = blosc2_threads();
        c.ctx = blosc2_create_dctx(dp);
    }
    return c.ctx != nullptr && blosc2_decompress_ctx(c.ctx, packed, (int32_t) bytes, dst, (int32_t) len) == (int) len;
}
#endif

// ---- the header, built in memory (little-endian, as every machine this engine runs on)
struct Header {
    std::string fingerprint;
    bool cvec = true;
    uint64_t loop_tag = 0;
    std::array<int64_t, 18> geometry{};
    std::vector<int32_t> ids;
    std::vector<ConversationImageKey> imgs;
    struct Checkpoint { uint64_t tokens = 0, images = 0, used = 0; };
    std::vector<Checkpoint> checkpoints;
    uint64_t payload = 0, body_hash = 0;
};

template<class T> void put(std::vector<uint8_t>& out, const T& v) {
    const auto* p = reinterpret_cast<const uint8_t*>(&v);
    out.insert(out.end(), p, p + sizeof v);
}

std::vector<uint8_t> encode(const Header& h, uint32_t version) {
    std::vector<uint8_t> out;
    put(out, (uint32_t) h.fingerprint.size());
    out.insert(out.end(), h.fingerprint.begin(), h.fingerprint.end());
    put(out, (uint8_t) h.cvec);
    if (version == kVersionLoop) put(out, h.loop_tag);
    for (int64_t v : h.geometry) put(out, v);
    put(out, (uint64_t) h.ids.size());
    for (int32_t v : h.ids) put(out, v);
    put(out, (uint64_t) h.imgs.size());
    for (const auto& k : h.imgs) { put(out, k.start); put(out, k.hash); }
    put(out, (uint64_t) h.checkpoints.size());
    for (const auto& c : h.checkpoints) { put(out, c.tokens); put(out, c.images); put(out, c.used); }
    put(out, h.payload);
    put(out, h.body_hash);
    return out;
}

class Reader {
public:
    Reader(const uint8_t* p, size_t n) : p_(p), n_(n) {}
    template<class T> bool get(T& v) {
        if (sizeof v > n_ - at_) return false;
        std::memcpy(&v, p_ + at_, sizeof v);
        at_ += sizeof v;
        return true;
    }
    bool bytes(void* dst, size_t n) {
        if (n > n_ - at_) return false;
        std::memcpy(dst, p_ + at_, n);
        at_ += n;
        return true;
    }
    size_t left() const { return n_ - at_; }

private:
    const uint8_t* p_;
    size_t n_, at_ = 0;
};

bool decode(const std::vector<uint8_t>& raw, uint32_t version, Header& h) {
    Reader r(raw.data(), raw.size());
    uint32_t fp = 0;
    uint8_t cvec = 0;
    uint64_t n = 0;
    if (!r.get(fp) || fp > r.left()) return false;
    h.fingerprint.resize(fp);
    if (!r.bytes(h.fingerprint.data(), fp) || !r.get(cvec) || cvec > 1) return false;
    h.cvec = cvec != 0;
    h.loop_tag = 0;
    if (version == kVersionLoop && !r.get(h.loop_tag)) return false;
    for (int64_t& v : h.geometry) if (!r.get(v)) return false;
    if (!r.get(n) || n > r.left() / sizeof(int32_t)) return false;
    h.ids.resize((size_t) n);
    for (int32_t& v : h.ids) if (!r.get(v)) return false;
    if (!r.get(n) || n > r.left() / 16) return false;
    h.imgs.resize((size_t) n);
    for (auto& k : h.imgs) if (!r.get(k.start) || !r.get(k.hash)) return false;
    if (!r.get(n) || n > r.left() / 24) return false;
    h.checkpoints.resize((size_t) n);
    for (auto& c : h.checkpoints) {
        if (!r.get(c.tokens) || !r.get(c.images) || !r.get(c.used) || c.tokens == 0 || c.tokens > h.ids.size() ||
            c.images > h.imgs.size() || (c.images < h.imgs.size() && (uint64_t) h.imgs[c.images].start < c.tokens) ||
            (c.images > 0 && (uint64_t) h.imgs[c.images - 1].start >= c.tokens))
            return false;
    }
    return r.get(h.payload) && r.get(h.body_hash) && r.left() == 0 && !h.ids.empty();
}

// The checkpoints a file keeps: the deepest turn boundary (where the next turn of this chat resumes; it does not
// always render this reply's header or thinking the same), the chain's root (the system prompt's end, where a new
// chat of the same client starts), then the most recently used.  In their chain order.
std::vector<size_t> kept_checkpoints(const std::vector<ConversationCheckpoint>& all, size_t limit) {
    std::vector<size_t> order;
    if (all.empty() || limit == 0) return order;
    size_t deepest = 0, root = 0;
    for (size_t i = 1; i < all.size(); ++i) {
        if ((!all[i].reply && all[deepest].reply) ||
            (all[i].reply == all[deepest].reply && all[i].ids.size() >= all[deepest].ids.size())) deepest = i;
        if (all[i].ids.size() < all[root].ids.size()) root = i;
    }
    order.push_back(deepest);
    if (root != deepest) order.push_back(root);
    std::vector<size_t> rest;
    for (size_t i = 0; i < all.size(); ++i) if (i != deepest && i != root) rest.push_back(i);
    std::stable_sort(rest.begin(), rest.end(), [&](size_t a, size_t b) { return all[a].used > all[b].used; });
    order.insert(order.end(), rest.begin(), rest.end());
    if (order.size() > limit) order.resize(limit);
    std::sort(order.begin(), order.end());
    return order;
}

std::array<const std::vector<uint8_t>*, 5> state_parts(const ConversationCheckpoint& c) {
    return {&c.gdn, &c.ple, &c.tails, &c.dead, &c.block_pos};
}

// ---- the body: every running state (the live one first), then every K/V layer.  Each part is its size, its codec
// and its bytes.  With --conversation-save-compress the floating-point parts that compress (the DeltaNet states,
// the indexer rows, FP16 K/V) go through c-blosc2's ZSTD at level 1 after a byte shuffle; 1-byte K/V codes gain
// 4-7% and the small parts nothing, so they stay as they are (the 2026-10-04-conversation-save-compress record).
struct Writer {
    DirectStreamWriter* out = nullptr;
    std::string io_err;
    Hash hash;
    bool ok = true;
    bool compress = false;
    bool background = false;
    std::vector<uint8_t> stage, packed;   // a chunk gathered from a buffer's segments, and its compressed form
#ifdef STRATA_HAVE_BLOSC2
    Blosc2Context cctx[5];                // by element size
#endif
    void write(const void* p, size_t n) {
        if (!ok || n == 0) return;
        ok = out->write(p, n, io_err);
        if (ok) hash.update(p, n);
    }
    template<class T> void value(const T& v) { write(&v, sizeof v); }
    // typesize: the element size the shuffle groups bytes by (2 or 4), 0 for a part stored as it is
    bool compressing(size_t n, int typesize) const { return compress && typesize > 0 && n > 0; }
    void part(const void* p, size_t n, int typesize = 0) {
        value((uint64_t) n);
        if (!compressing(n, typesize)) {
            value(kCodecNone);
            write(p, n);
            return;
        }
        value(kCodecBlosc2);
        for (size_t at = 0; at < n && ok; at += kChunk)
            chunk(static_cast<const uint8_t*>(p) + at, std::min(kChunk, n - at), typesize);
    }
    void part(const ConversationBuffer& b, int typesize = 0) {
        value((uint64_t) b.size());
        if (!compressing(b.size(), typesize)) {
            value(kCodecNone);
            b.visit(0, b.size(), [&](const uint8_t* p, size_t n, size_t) { write(p, n); return ok; });
            return;
        }
        value(kCodecBlosc2);
        for (size_t at = 0; at < b.size() && ok; at += kChunk) {
            const size_t len = std::min(kChunk, b.size() - at);
            const uint8_t* src = nullptr;
            b.visit(at, len, [&](const uint8_t* p, size_t k, size_t) { if (k == len) src = p; return true; });
            if (src == nullptr) {   // the chunk spans segments: gather it
                stage.resize(len);
                ok = b.read(stage.data(), at, len);
                src = stage.data();
            }
            if (ok) chunk(src, len, typesize);
        }
    }
    void chunk(const uint8_t* src, size_t len, int typesize) {
#ifdef STRATA_HAVE_BLOSC2
        const int n = compress_chunk(cctx[typesize], src, len, typesize, packed, background);
        if (n <= 0) {
            ok = false;
            return;
        }
        value((uint64_t) n);
        write(packed.data(), (size_t) n);
#else
        (void) src; (void) len; (void) typesize;
        ok = false;
#endif
    }
};

constexpr size_t kPartHeader = sizeof(uint64_t) + sizeof(uint8_t);
constexpr size_t kLayerHeader = sizeof(int32_t) + 6 * sizeof(int64_t);

// The checksum covers the stored bytes, so a compressed chunk is decompressed before the file's checksum is known:
// its sizes are checked first, and c-blosc2 checks the rest of a chunk itself.
struct FileReader {
    DirectStreamReader* in = nullptr;
    std::string io_err;
    Hash hash;
    uint64_t left = 0;            // payload bytes the header promised and the body has not used yet
    const char* why = nullptr;    // a reason more useful than "damaged", when there is one
    std::vector<uint8_t> stage, packed;
#ifdef STRATA_HAVE_BLOSC2
    Blosc2Context dctx;
#endif
    bool read(void* p, size_t n) {
        if (n == 0) return true;
        if (!in->read_exact(p, n, io_err)) return false;
        hash.update(p, n);
        return true;
    }
    template<class T> bool value(T& v) { return read(&v, sizeof v); }
    bool size(uint64_t& n, uint8_t& codec) {
        if (!value(n) || !value(codec) || n > left) return false;
        if (codec == kCodecBlosc2 && !conversation_disk_can_compress()) {
            why = "compressed, and this build has no c-blosc2";
            return false;
        }
        if (codec != kCodecNone && codec != kCodecBlosc2) return false;
        left -= n;
        return true;
    }
    bool part(std::vector<uint8_t>& v) {
        uint64_t n = 0;
        uint8_t codec = 0;
        if (!size(n, codec)) return false;
        v.resize((size_t) n);
        if (codec == kCodecNone) return read(v.data(), v.size());
        for (size_t at = 0; at < v.size(); at += kChunk)
            if (!chunk(v.data() + at, std::min(kChunk, v.size() - at))) return false;
        return true;
    }
    bool part(ConversationBuffer& b) {
        uint64_t n = 0;
        uint8_t codec = 0;
        if (!size(n, codec)) return false;
        b.resize((size_t) n);
        if (codec == kCodecNone) return b.visit(0, b.size(), [&](uint8_t* p, size_t k, size_t) { return read(p, k); });
        for (size_t at = 0; at < b.size(); at += kChunk) {
            const size_t len = std::min(kChunk, b.size() - at);
            uint8_t* dst = nullptr;
            b.visit(at, len, [&](uint8_t* p, size_t k, size_t) { if (k == len) dst = p; return true; });
            if (dst != nullptr) {
                if (!chunk(dst, len)) return false;
                continue;
            }
            stage.resize(len);   // the chunk spans segments: decompress, then scatter
            if (!chunk(stage.data(), len)) return false;
            b.visit(at, len, [&](uint8_t* p, size_t k, size_t from) {
                std::memcpy(p, stage.data() + (from - at), k);
                return true;
            });
        }
        return true;
    }
    bool chunk(uint8_t* dst, size_t len) {
#ifdef STRATA_HAVE_BLOSC2
        uint64_t bytes = 0;
        if (!value(bytes) || bytes < BLOSC_MIN_HEADER_LENGTH || bytes > len + BLOSC2_MAX_OVERHEAD) return false;
        packed.resize((size_t) bytes);
        return read(packed.data(), packed.size()) && decompress_chunk(dctx, packed.data(), bytes, dst, len);
#else
        (void) dst; (void) len;
        return false;
#endif
    }
};

std::string hex(uint64_t v) {
    char s[17];
    std::snprintf(s, sizeof s, "%016llx", (unsigned long long) v);
    return s;
}

struct Found {
    fs::path path;
    fs::file_time_type time;
    uint64_t bytes = 0;
};

// this engine's files, oldest first; `both`: the other models' engine's too (the folder's housekeeping)
std::vector<Found> scan(const fs::path& dir, bool both = false) {
    std::vector<Found> out;
    std::error_code ec;
    for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        std::error_code e;
        const auto ext = it->path().extension();
        if (!it->is_regular_file(e) || (ext != kExtension && (!both || ext != kConversationPlainExtension))) continue;
        const auto time = it->last_write_time(e);
        const auto bytes = e ? 0 : it->file_size(e);
        if (!e) out.push_back({it->path(), time, bytes});
    }
    std::sort(out.begin(), out.end(), [](const Found& a, const Found& b) { return a.time < b.time; });
    return out;
}

bool read_header(DirectStreamReader& r, Header& h) {
    char magic[4];
    uint32_t version = 0;
    uint64_t length = 0, stored = 0;
    std::string io_err;
    if (!r.read_exact(magic, 4, io_err) || std::memcmp(magic, kMagic, 4) != 0 ||
        !r.read_exact(&version, sizeof version, io_err) || (version != kVersion && version != kVersionLoop) ||
        !r.read_exact(&length, sizeof length, io_err) || length == 0 || length > kMaxHeader) return false;
    // the header and its checksum, in one read
    std::vector<uint8_t> raw((size_t) length + sizeof stored);
    if (!r.read_exact(raw.data(), raw.size(), io_err)) return false;
    std::memcpy(&stored, raw.data() + length, sizeof stored);
    raw.resize((size_t) length);
    Hash hash;
    hash.update(raw.data(), raw.size());
    return hash.digest() == stored && decode(raw, version, h);
}

std::vector<uint8_t> build_prefix_frame(const std::vector<uint8_t>& header, uint32_t version) {
    const uint64_t length = header.size();
    Hash hh;
    hh.update(header.data(), header.size());
    const uint64_t header_hash = hh.digest();
    std::vector<uint8_t> frame;
    frame.reserve(4 + 4 + 8 + header.size() + 8);
    frame.insert(frame.end(), kMagic, kMagic + 4);
    put(frame, version);
    put(frame, length);
    frame.insert(frame.end(), header.begin(), header.end());
    put(frame, header_hash);
    return frame;
}

ConversationCheckpoint prefix_of(const Header& h, const Header::Checkpoint& c) {
    ConversationCheckpoint out;
    out.ids.assign(h.ids.begin(), h.ids.begin() + (std::ptrdiff_t) c.tokens);
    out.imgs.assign(h.imgs.begin(), h.imgs.begin() + (std::ptrdiff_t) c.images);
    out.used = c.used;
    return out;
}
} // namespace

bool conversation_disk_can_compress() {
#ifdef STRATA_HAVE_BLOSC2
    return true;
#else
    return false;
#endif
}

bool conversation_compress(const void* src, size_t n, int typesize, std::vector<uint8_t>& out, bool background) {
    out.clear();
#ifdef STRATA_HAVE_BLOSC2
    if (typesize != 1 && typesize != 2 && typesize != 4) return false;
    blosc2_once();
    std::optional<WideAffinity> wide;
    if (!background) wide.emplace();
    thread_local Blosc2Context cctx[5];   // by element size
    std::vector<uint8_t> packed;
    for (size_t at = 0; at < n; at += kChunk) {
        const size_t len = std::min(kChunk, n - at);
        const int k = compress_chunk(cctx[typesize], static_cast<const uint8_t*>(src) + at, len, typesize, packed,
                                     background);
        if (k <= 0) return false;
        const uint64_t bytes = (uint64_t) k;
        const auto* b = reinterpret_cast<const uint8_t*>(&bytes);
        out.insert(out.end(), b, b + sizeof bytes);
        out.insert(out.end(), packed.begin(), packed.begin() + k);
    }
    return true;
#else
    (void) src; (void) n; (void) typesize; (void) background;
    return false;
#endif
}

bool conversation_decompress(const uint8_t* src, size_t stored, void* dst, size_t n) {
#ifdef STRATA_HAVE_BLOSC2
    blosc2_once();
    const WideAffinity wide;
    thread_local Blosc2Context dctx;
    size_t pos = 0;
    for (size_t at = 0; at < n; at += kChunk) {
        const size_t len = std::min(kChunk, n - at);
        uint64_t bytes = 0;
        if (stored - pos < sizeof bytes) return false;
        std::memcpy(&bytes, src + pos, sizeof bytes);
        pos += sizeof bytes;
        if (bytes > stored - pos || !decompress_chunk(dctx, src + pos, bytes, static_cast<uint8_t*>(dst) + at, len))
            return false;
        pos += (size_t) bytes;
    }
    return pos == stored;
#else
    (void) src; (void) stored; (void) dst; (void) n;
    return false;
#endif
}

std::string conversation_file_identity(const std::string& path) {
    if (path.empty()) return "-";
    std::error_code ec;
    const fs::path p = fs::weakly_canonical(path, ec);
    if (ec) return "?" + path;
    auto stamp = [](const fs::path& file) {
        std::error_code e;
        const auto bytes = fs::file_size(file, e);
        if (e) return std::string("?");
        const auto time = fs::last_write_time(file, e);
        if (e) return std::string("?");
        return std::to_string(bytes) + "@" + std::to_string((long long) time.time_since_epoch().count());
    };
    if (!fs::is_directory(p, ec)) return p.string() + ":" + stamp(p);
    std::vector<std::string> files;
    for (fs::directory_iterator it(p, ec), end; !ec && it != end; it.increment(ec)) {
        std::error_code e;
        if (it->is_regular_file(e)) files.push_back(it->path().filename().string() + ":" + stamp(it->path()));
    }
    if (ec) return "?" + p.string();
    std::sort(files.begin(), files.end());
    std::string out = p.string() + "/{";
    for (const auto& f : files) out += f + ",";
    return out + "}";
}

ConversationDisk::~ConversationDisk() { close(); }

void ConversationDisk::close() {
    flush();
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    cv_.notify_all();
    if (writer_.joinable()) writer_.join();
    std::lock_guard<std::mutex> lk(mu_);
    enabled_.store(false, std::memory_order_release);
    entries_.clear();
    queue_.clear();
    in_flight_.reset();
    finished_paths_.clear();
    queued_bytes_ = 0;
    folder_bytes_ = 0;
    stats_ = {};
    stop_ = false;
}

size_t ConversationDisk::size() const {
    std::lock_guard<std::mutex> lk(mu_);
    return entries_.size();
}

size_t ConversationDisk::folder_bytes() const {
    std::lock_guard<std::mutex> lk(mu_);
    return folder_bytes_;
}

uint64_t ConversationDisk::queued_bytes() const {
    std::lock_guard<std::mutex> lk(mu_);
    return queued_bytes_;
}

ConversationDisk::Stats ConversationDisk::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    Stats s = stats_;
    s.queued_bytes = queued_bytes_;
    return s;
}

ConversationDisk::PendingMeta ConversationDisk::make_meta(uint64_t job_id, const SavedConversation& image,
                                                          size_t max_checkpoints, size_t bytes) {
    PendingMeta m;
    m.job_id = job_id;
    m.live.ids = image.live.ids;
    m.live.imgs = image.live.imgs;
    const auto kept = kept_checkpoints(image.checkpoints, max_checkpoints);
    m.checkpoints.reserve(kept.size());
    for (size_t i : kept) {
        ConversationCheckpoint cp;
        cp.ids = image.checkpoints[i].ids;
        cp.imgs = image.checkpoints[i].imgs;
        cp.used = image.checkpoints[i].used;
        m.checkpoints.push_back(std::move(cp));
    }
    m.cvec = image.cvec;
    m.loop_tag = image.loop_tag;
    m.bytes = bytes;
    return m;
}

bool ConversationDisk::open(ConversationDiskOptions options, std::string& error) {
    close();
    options_ = std::move(options);
    if (!ensure_secure_cache_dir(options_.dir, error)) return false;
    std::error_code ec;
    // a write cut short by a crash leaves its .tmp; nothing reads one
    for (fs::directory_iterator it(options_.dir, ec), end; !ec && it != end; it.increment(ec)) {
        const auto name = it->path().filename().string();
        const bool old_tmp = name.size() > 8 && name.compare(name.size() - 8, 8, ".xsc.tmp") == 0;
        const bool new_tmp = !name.empty() && name[0] == '.' && name.size() > 4 &&
                             name.compare(name.size() - 4, 4, ".tmp") == 0;
        if (old_tmp || new_tmp) {
            std::error_code e;
            fs::remove(it->path(), e);
        }
    }
#ifdef STRATA_HAVE_BLOSC2
    blosc2_once();
#endif
    if (options_.compress && !conversation_disk_can_compress()) {
        error = "compression needs c-blosc2, which this build lacks";
        return false;
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        enabled_.store(true, std::memory_order_release);
        expire_locked();
        for (const Found& found : scan(options_.dir)) {
            DirectStreamReader reader;
            std::string io_err;
            if (!reader.open(found.path, io_err, /*header_only=*/true)) continue;
            Header h;
            const bool ok = read_header(reader, h);
            reader.close();
            // another model, engine or setting (kept until it expires: its own engine may still use it), or damaged
            if (!ok || h.fingerprint != options_.fingerprint) continue;
            Entry e;
            e.path = found.path;
            for (const auto& c : h.checkpoints) e.checkpoints.push_back(prefix_of(h, c));
            e.live.ids = std::move(h.ids);
            e.live.imgs = std::move(h.imgs);
            e.cvec = h.cvec;
            e.loop_tag = h.loop_tag;
            e.payload = (size_t) h.payload;
            entries_.push_back(std::move(e));
        }
    }
    return true;
}

bool ConversationDisk::remove_file_locked(const fs::path& path) {
    std::error_code ec;
    const bool removed = fs::remove(path, ec);
    entries_.erase(std::remove_if(entries_.begin(), entries_.end(), [&](const Entry& e) { return e.path == path; }),
                   entries_.end());
    return removed;
}

size_t conversation_folder_expire(const fs::path& dir, std::chrono::seconds max_age, size_t budget, size_t& left,
                                  const std::function<void(const fs::path&)>& removed) {
    const auto now = fs::file_time_type::clock::now();
    size_t n = 0;
    left = 0;
    auto gone = [&](const fs::path& p) {
        std::error_code ec;
        if (!fs::remove(p, ec)) return false;
        if (removed) removed(p);
        ++n;
        return true;
    };
    std::vector<Found> kept;
    for (const Found& f : scan(dir, true)) {
        if (max_age.count() > 0 && now - f.time > max_age && gone(f.path)) continue;
        kept.push_back(f);
        left += (size_t) f.bytes;
    }
    // oldest first, every file in the folder (another model's too: the budget is the folder's)
    for (size_t i = 0; i < kept.size() && left > budget; ++i)
        if (gone(kept[i].path)) left -= (size_t) kept[i].bytes;
    return n;
}

bool conversation_folder_room(const fs::path& dir, uint64_t bytes, uint64_t min_free, std::string& error) {
    if (min_free == 0) return true;
    std::error_code ec;
    const fs::space_info s = fs::space(dir, ec);
    if (ec) {
        error = "cannot read the free disk space of " + dir.string() + ": " + ec.message();
        return false;
    }
    if (s.available < bytes || s.available - bytes < min_free) {
        error = "not enough disk space (" + std::to_string(bytes >> 20) + " MiB plus a reserve of " +
                std::to_string(min_free >> 20) + " MiB needed, " + std::to_string(s.available >> 20) + " MiB free)";
        return false;
    }
    return true;
}

size_t ConversationDisk::expire_locked() {
    if (!enabled_.load(std::memory_order_acquire)) return 0;
    return conversation_folder_expire(options_.dir, options_.max_age, options_.budget, folder_bytes_,
                                      [&](const fs::path& p) {
        entries_.erase(std::remove_if(entries_.begin(), entries_.end(), [&](const Entry& e) { return e.path == p; }),
                       entries_.end());
    });
}

size_t ConversationDisk::expire() {
    std::lock_guard<std::mutex> lk(mu_);
    return expire_locked();
}

void ConversationDisk::touch_path_locked(const fs::path& path) {
    auto it = std::find_if(entries_.begin(), entries_.end(), [&](const Entry& e) { return e.path == path; });
    if (it == entries_.end()) return;
    Entry e = std::move(*it);
    entries_.erase(it);
    std::error_code ec;
    fs::last_write_time(e.path, fs::file_time_type::clock::now(), ec);
    entries_.push_back(std::move(e));
}

void ConversationDisk::touch(size_t index) {
    std::lock_guard<std::mutex> lk(mu_);
    Entry e = std::move(entries_.at(index));
    entries_.erase(entries_.begin() + (std::ptrdiff_t) index);
    std::error_code ec;
    fs::last_write_time(e.path, fs::file_time_type::clock::now(), ec);
    entries_.push_back(std::move(e));
}

void ConversationDisk::touch(const Match& m) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!m.queued) {
        if (!m.path.empty()) {
            touch_path_locked(m.path);
        } else if (m.index < entries_.size()) {
            const fs::path p = entries_[m.index].path;
            touch_path_locked(p);
        }
        return;
    }
    for (const auto& [id, p] : finished_paths_) {
        if (id == m.job_id && !p.empty()) {
            touch_path_locked(p);
            return;
        }
    }
}

std::shared_ptr<const ConversationDiskOrigin> ConversationDisk::origin_path_locked(const fs::path& path) const {
    std::error_code ec;
    const auto modified = fs::last_write_time(path, ec);
    return ec ? nullptr : std::make_shared<ConversationDiskOrigin>(ConversationDiskOrigin{path, modified});
}

std::shared_ptr<const ConversationDiskOrigin> ConversationDisk::origin(size_t index) const {
    std::lock_guard<std::mutex> lk(mu_);
    return origin_path_locked(entries_.at(index).path);
}

std::shared_ptr<const ConversationDiskOrigin> ConversationDisk::origin(const Match& m) const {
    std::lock_guard<std::mutex> lk(mu_);
    if (!m.queued) {
        if (!m.path.empty()) return origin_path_locked(m.path);
        return m.index < entries_.size() ? origin_path_locked(entries_[m.index].path) : nullptr;
    }
    for (const auto& [id, p] : finished_paths_) {
        if (id == m.job_id && !p.empty()) return origin_path_locked(p);
    }
    return nullptr;
}

void ConversationDisk::discard_bad(const std::shared_ptr<const ConversationDiskOrigin>& origin) {
    if (!origin) return;
    std::error_code ec;
    if (fs::last_write_time(origin->path, ec) != origin->modified || ec) return;
    const auto name = origin->path.filename().string();
    bool removed = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        removed = remove_file_locked(origin->path);
    }
    std::fprintf(stderr, "xestrata: non-finite logits: %s conversation checkpoint %s\n",
                 removed ? "deleted" : "dropped from the index but could not delete", name.c_str());
}

size_t ConversationDisk::load_bytes(size_t index) const {
    std::lock_guard<std::mutex> lk(mu_);
    return entries_.at(index).payload;
}

size_t ConversationDisk::load_bytes(const Match& m) const {
    std::lock_guard<std::mutex> lk(mu_);
    if (!m.queued) {
        if (!m.path.empty()) {
            for (const auto& e : entries_) if (e.path == m.path) return e.payload;
        }
        return m.index < entries_.size() ? entries_[m.index].payload : 0;
    }
    // A pending queued job is moved out of RAM with 0 additional allocation.
    for (const auto& job : queue_) if (job.meta.job_id == m.job_id) return 0;
    if (in_flight_.has_value() && in_flight_->job_id == m.job_id) return in_flight_->bytes;
    for (const auto& [id, p] : finished_paths_) {
        if (id == m.job_id && !p.empty()) {
            for (const auto& e : entries_) if (e.path == p) return e.payload;
        }
    }
    return 0;
}

bool ConversationDisk::load_path_unlocked(const fs::path& path, SavedConversation& image, std::string& error) {
    auto reject = [&](const char* why) {
        error = path.filename().string() + ": " + why + " (deleted)";
        std::lock_guard<std::mutex> lk(mu_);
        remove_file_locked(path);
        return false;
    };
    DirectStreamReader reader;
    std::string io_err;
    if (!reader.open(path, io_err, /*header_only=*/false)) return reject("cannot open");
    Header h;
    if (!read_header(reader, h) || h.fingerprint != options_.fingerprint) return reject("unreadable header");
#ifdef STRATA_HAVE_BLOSC2
    const WideAffinity wide;
#endif
    FileReader r;
    r.in = &reader;
    r.left = h.payload;
    SavedConversation out;
    out.geometry = h.geometry;
    out.cvec = h.cvec;
    out.loop_tag = h.loop_tag;
    out.live.ids = h.ids;
    out.live.imgs = h.imgs;
    for (const auto& c : h.checkpoints) out.checkpoints.push_back(prefix_of(h, c));
    auto one = [&](ConversationCheckpoint& c) {
        return r.part(c.gdn) && r.part(c.ple) && r.part(c.tails) && r.part(c.dead) && r.part(c.block_pos);
    };
    auto state = [&](ConversationCheckpoint& c) {   // its own, then the later GPUs' of a layer split
        bool good = one(c);
        c.stage_parts.resize(options_.stage_parts);
        for (auto& part : c.stage_parts) {
            part.ids = c.ids;
            part.imgs = c.imgs;
            good = good && one(part);
        }
        return good;
    };
    bool ok = state(out.live);
    for (auto& c : out.checkpoints) ok = ok && state(c);
    uint64_t layers = 0;
    ok = ok && r.value(layers) && layers <= kMaxLayers;
    if (ok) out.kv.resize((size_t) layers);
    for (auto& kv : out.kv) {
        ok = ok && r.value(kv.format) && r.value(kv.cells) && r.value(kv.heads) && r.value(kv.head_dim) &&
             r.value(kv.page_size) && r.value(kv.pooled_rows) && r.value(kv.idx_dim) &&
             r.part(kv.k) && r.part(kv.v) && r.part(kv.k_scale) && r.part(kv.v_scale) && r.part(kv.pooled);
        if (!ok) break;
    }
    if (!ok) return reject(r.why != nullptr ? r.why : "short or damaged body");
    if (r.left != 0 || !reader.at_eof()) return reject("unexpected length");
    if (r.hash.digest() != h.body_hash) return reject("checksum differs");
    last_io_direct_.store(reader.used_direct(), std::memory_order_release);
    reader.close();
    image = std::move(out);
    return true;
}

bool ConversationDisk::load(size_t index, SavedConversation& image, std::string& error) {
    fs::path path;
    {
        std::lock_guard<std::mutex> lk(mu_);
        path = entries_.at(index).path;
    }
    return load_path_unlocked(path, image, error);
}

bool ConversationDisk::load(const Match& m, SavedConversation& image, std::string& error) {
    if (!m.queued) {
        fs::path path = m.path;
        if (path.empty()) {
            std::lock_guard<std::mutex> lk(mu_);
            if (m.index >= entries_.size()) {
                error = "conversation entry no longer exists";
                return false;
            }
            path = entries_[m.index].path;
        }
        return load_path_unlocked(path, image, error);
    }
    fs::path published;
    {
        std::unique_lock<std::mutex> lk(mu_);
        for (auto it = queue_.begin(); it != queue_.end(); ++it) {
            if (it->meta.job_id == m.job_id) {
                image = std::move(it->image);
                const size_t bytes = it->meta.bytes;
                queue_.erase(it);
                queued_bytes_ = queued_bytes_ >= bytes ? queued_bytes_ - bytes : 0;
                stats_.queued_bytes = queued_bytes_;
                cv_.notify_all();
                return true;
            }
        }
        if (in_flight_.has_value() && in_flight_->job_id == m.job_id) {
            cv_.wait(lk, [&] { return !in_flight_.has_value() || in_flight_->job_id != m.job_id; });
        }
        for (const auto& [id, p] : finished_paths_) {
            if (id == m.job_id && !p.empty()) {
                published = p;
                break;
            }
        }
    }
    if (published.empty()) {
        error = "queued conversation is no longer available";
        return false;
    }
    return load_path_unlocked(published, image, error);
}

bool ConversationDisk::can_enqueue(size_t est_bytes, int64_t tokens, std::string* why) const {
    if (!enabled_.load(std::memory_order_acquire)) return false;
    if (options_.min_tokens > 0 && tokens < options_.min_tokens) {
        if (why) *why = "shorter than conversation-save-min-tokens";
        return false;
    }
    if (est_bytes > options_.budget) {
        if (why) *why = "exceeds the folder's budget";
        return false;
    }
    if (options_.queue_budget > 0) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!conversation_queue_takes(queued_bytes_, est_bytes, options_.queue_budget)) {
            if (why) *why = "async disk queue full";
            return false;
        }
    }
    std::string room_err;
    if (!conversation_folder_room(options_.dir, est_bytes, options_.min_free, room_err)) {
        if (why) *why = std::move(room_err);
        return false;
    }
    return true;
}

bool ConversationDisk::enqueue(SavedConversation&& image, const char* why, std::string& error, bool flush_if_full) {
    if (!enabled_.load(std::memory_order_acquire)) return true;
    const int64_t tokens = (int64_t) image.live.ids.size();
    if (options_.min_tokens > 0 && tokens < options_.min_tokens) {
        std::lock_guard<std::mutex> lk(mu_);
        ++stats_.skipped_short;
        error = "shorter than conversation-save-min-tokens (" + std::to_string(tokens) + " < " +
                std::to_string(options_.min_tokens) + ")";
        return false;
    }
    const size_t est_bytes = image.bytes();
    if (est_bytes > options_.budget) {
        std::lock_guard<std::mutex> lk(mu_);
        ++stats_.refused_budget;
        error = "the conversation (" + std::to_string(est_bytes >> 20) + " MiB) exceeds the folder's budget";
        return false;
    }
    auto run_sync = [&]() {
        if (options_.before_async_write) options_.before_async_write();
        const auto t0 = std::chrono::steady_clock::now();
        size_t written = 0;
        const bool ok = save_impl(image, /*background=*/false, written, nullptr, error);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        size_t files = 0, fbytes = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (ok) ++stats_.written; else ++stats_.failed;
            files = entries_.size();
            fbytes = folder_bytes_;
        }
        if (ok && options_.on_async_done)
            options_.on_async_done(image.live.ids.size(), why ? why : "", written, ms, files, fbytes, {});
        return ok;
    };
    if (options_.queue_budget == 0) return run_sync();
    if (!conversation_folder_room(options_.dir, est_bytes, options_.min_free, error)) {
        std::lock_guard<std::mutex> lk(mu_);
        ++stats_.refused_volume;
        return false;
    }
    bool sync_fallback = false;
    {
        std::unique_lock<std::mutex> lk(mu_);
        // Drop superseded or duplicate pending queue items before applying the queue cap.
        for (auto it = queue_.begin(); it != queue_.end();) {
            const PendingMeta& m = it->meta;
            const ConversationCheckpoint* deepest = nullptr;
            for (const auto& c : m.checkpoints)
                if (!deepest || c.ids.size() > deepest->ids.size()) deepest = &c;
            const bool same = m.cvec == image.cvec && m.loop_tag == image.loop_tag &&
                              m.live.ids == image.live.ids && m.live.imgs == image.live.imgs;
            const bool superseded = m.cvec == image.cvec && m.loop_tag == image.loop_tag && deepest &&
                                    conversation_keeps_images(m.live, image.live.ids, image.live.imgs) &&
                                    conversation_chain_holds(*deepest, image.live.ids, image.live.imgs,
                                                             image.checkpoints);
            if (same || superseded) {
                queued_bytes_ = queued_bytes_ >= m.bytes ? queued_bytes_ - m.bytes : 0;
                it = queue_.erase(it);
                continue;
            }
            ++it;
        }
        if (!conversation_queue_takes(queued_bytes_, est_bytes, options_.queue_budget)) {
            if (!flush_if_full) {
                ++stats_.refused_queue;
                stats_.queued_bytes = queued_bytes_;
                error = "async disk queue full (" + std::to_string(queued_bytes_ >> 20) + " / " +
                        std::to_string(options_.queue_budget >> 20) + " MiB)";
                return false;
            }
            cv_.wait(lk, [&] { return queue_.empty() && !in_flight_.has_value(); });
            if (!conversation_queue_takes(queued_bytes_, est_bytes, options_.queue_budget)) sync_fallback = true;
        }
        if (!sync_fallback) {
            const uint64_t job_id = next_job_id_++;
            PendingJob job;
            job.meta = make_meta(job_id, image, options_.checkpoints, est_bytes);
            job.image = std::move(image);
            job.why = why ? why : "";
            queued_bytes_ += est_bytes;
            queue_.push_back(std::move(job));
            ++stats_.queued;
            stats_.queued_bytes = queued_bytes_;
            if (!writer_.joinable() && !stop_) writer_ = std::thread([this] { writer_loop(); });
        }
    }
    if (sync_fallback) return run_sync();
    cv_.notify_one();
    return true;
}

void ConversationDisk::flush() {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] { return queue_.empty() && !in_flight_.has_value(); });
}

void ConversationDisk::writer_loop() {
    strata::platform::name_this_thread("xestrata-disk");
    restore_start_affinity();
    for (;;) {
        PendingJob job;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return stop_ || !queue_.empty(); });
            if (stop_ && queue_.empty()) break;
            job = std::move(queue_.front());
            queue_.pop_front();
            in_flight_ = job.meta;
        }
        if (options_.before_async_write) options_.before_async_write();
        const auto t0 = std::chrono::steady_clock::now();
        size_t written = 0;
        fs::path published;
        std::string err;
        const bool ok = save_impl(job.image, /*background=*/true, written, &published, err);
        const size_t tokens = job.meta.live.ids.size();
        const size_t bytes = job.meta.bytes;
        const uint64_t job_id = job.meta.job_id;
        std::string why = std::move(job.why);
        // Release host memory before publishing completion so flush() guarantees RAM is freed.
        job.image = SavedConversation{};
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        size_t files = 0, fbytes = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            in_flight_.reset();
            queued_bytes_ = queued_bytes_ >= bytes ? queued_bytes_ - bytes : 0;
            stats_.queued_bytes = queued_bytes_;
            if (ok) {
                ++stats_.written;
                finished_paths_.push_back({job_id, std::move(published)});
                if (finished_paths_.size() > 64) finished_paths_.pop_front();
            } else {
                ++stats_.failed;
            }
            files = entries_.size();
            fbytes = folder_bytes_;
        }
        cv_.notify_all();
        if (options_.on_async_done)
            options_.on_async_done(tokens, why, written, ms, files, fbytes, ok ? std::string{} : err);
    }
}

bool ConversationDisk::save(const SavedConversation& image, size_t& written, std::string& error) {
    return save_impl(image, /*background=*/false, written, nullptr, error);
}

bool ConversationDisk::save_impl(const SavedConversation& image, bool background, size_t& written,
                                 fs::path* published_path, std::string& error) {
    written = 0;
    if (!enabled_.load(std::memory_order_acquire)) return true;
    const auto kept = kept_checkpoints(image.checkpoints, options_.checkpoints);
    Header h;
    h.fingerprint = options_.fingerprint;
    h.cvec = image.cvec;
    h.loop_tag = image.loop_tag;
    const uint32_t version = h.loop_tag == 0 ? kVersion : kVersionLoop;
    h.geometry = image.geometry;
    h.ids = image.live.ids;
    h.imgs = image.live.imgs;
    // the payload: what a load allocates, and with the part and layer headers what the body holds uncompressed
    size_t payload = 0, body = 0;
    auto count_one = [&](const ConversationCheckpoint& c) {
        for (const auto* p : state_parts(c))
            if (!add(payload, p->size()) || !add(body, kPartHeader)) return false;
        return true;
    };
    auto count_state = [&](const ConversationCheckpoint& c) {
        if (c.stage_parts.size() != options_.stage_parts) return false;
        bool good = count_one(c);
        for (const auto& part : c.stage_parts) good = good && count_one(part);
        return good;
    };
    if (image.live.stage_parts.size() != options_.stage_parts) {
        error = "the conversation's layer-split parts differ from the folder's";
        return false;
    }
    bool sized = count_state(image.live) && add(body, sizeof(uint64_t));
    for (size_t i : kept) {
        const auto& c = image.checkpoints[i];
        if (c.ids.empty() || c.ids.size() > h.ids.size() || !std::equal(c.ids.begin(), c.ids.end(), h.ids.begin())) {
            error = "a checkpoint is not a prefix of the conversation";
            return false;
        }
        size_t images = 0;
        while (images < h.imgs.size() && (uint64_t) h.imgs[images].start < c.ids.size()) ++images;
        h.checkpoints.push_back({c.ids.size(), images, c.used});
        sized = sized && count_state(c);
    }
    for (const auto& kv : image.kv) {
        for (const ConversationBuffer* b : {&kv.k, &kv.v, &kv.k_scale, &kv.v_scale, &kv.pooled})
            sized = sized && add(payload, b->size()) && add(body, kPartHeader);
        sized = sized && add(body, kLayerHeader);
    }
    sized = sized && add(body, payload);
    h.payload = payload;
    std::vector<uint8_t> header = encode(h, version);
    size_t total = 4 + 4 + 8 + header.size() + 8;
    if (!sized || !add(total, body)) {
        error = "conversation size overflow";
        return false;
    }
    if (total > options_.budget) {
        error = "the conversation (" + std::to_string(total >> 20) + " MiB) exceeds the folder's budget";
        return false;
    }
    if (!conversation_folder_room(options_.dir, total, options_.min_free, error)) return false;
    Hash name;
    name.update(options_.fingerprint.data(), options_.fingerprint.size());
    name.update(h.ids.data(), h.ids.size() * sizeof(int32_t));
    for (const auto& k : h.imgs) { name.update(&k.start, 8); name.update(&k.hash, 8); }
    const uint8_t cvec = h.cvec;
    name.update(&cvec, 1);
    if (h.loop_tag != 0) name.update(&h.loop_tag, sizeof h.loop_tag);
    const fs::path path = options_.dir / (hex(name.digest()) + kExtension);
    DirectStreamWriter dw;
    if (!dw.open(path, error)) return false;
    const uint64_t length = header.size();
    std::vector<uint8_t> prefix_frame = build_prefix_frame(header, version);
    // the body's checksum is in the header: write the placeholder header, the body, then rewrite the header at 0
#ifdef STRATA_HAVE_BLOSC2
    std::optional<WideAffinity> wide;
    if (options_.compress && !background) wide.emplace();
#endif
    Writer w;
    w.out = &dw;
    w.compress = options_.compress;
    w.background = background;
    w.ok = dw.write(prefix_frame.data(), prefix_frame.size(), w.io_err);
    auto write_one = [&](const ConversationCheckpoint& c) {
        w.part(c.gdn.data(), c.gdn.size(), sizeof(float));   // the DeltaNet states; the rest is about 1 MiB
        for (const auto* p : state_parts(c))
            if (p != &c.gdn) w.part(p->data(), p->size());
    };
    auto write_state = [&](const ConversationCheckpoint& c) {   // its own, then the later GPUs' (count_state)
        write_one(c);
        for (const auto& part : c.stage_parts) write_one(part);
    };
    write_state(image.live);
    for (size_t i : kept) write_state(image.checkpoints[i]);
    w.value((uint64_t) image.kv.size());
    for (const auto& kv : image.kv) {
        w.value(kv.format); w.value(kv.cells); w.value(kv.heads); w.value(kv.head_dim);
        w.value(kv.page_size); w.value(kv.pooled_rows); w.value(kv.idx_dim);
        // the format carries +16 for a rotated K/V; FP16 K/V is 2-byte elements, the others 1-byte codes
        const int kv_type = (kv.format & 15) == strata::kernels::kKvF16 ? 2 : 0;
        w.part(kv.k, kv_type); w.part(kv.v, kv_type); w.part(kv.k_scale); w.part(kv.v_scale);
        w.part(kv.pooled, sizeof(float));
    }
    const uint64_t end = dw.bytes_written();
    bool ok = w.ok && end > 0;
    if (ok) {
        h.body_hash = w.hash.digest();
        header = encode(h, version);
        ok = header.size() == length;
        if (ok) {
            prefix_frame = build_prefix_frame(header, version);
            ok = dw.finish_and_publish(error, prefix_frame.data(), prefix_frame.size());
        }
    }
    if (!ok) {
        if (error.empty()) error = !w.io_err.empty() ? w.io_err : ("cannot write " + path.string());
        dw.abort();
        return false;
    }
    last_io_direct_.store(dw.used_direct(), std::memory_order_release);
    written = (size_t) end;
    if (published_path != nullptr) *published_path = path;
    // #342 as the RAM cache applies it: a file whose deepest checkpoint this conversation's chain holds is the same
    // chat a turn (or a restart) back
    std::lock_guard<std::mutex> lk(mu_);
    for (size_t i = 0; i < entries_.size();) {
        const Entry& e = entries_[i];
        const ConversationCheckpoint* deepest = nullptr;
        for (const auto& c : e.checkpoints)
            if (!deepest || c.ids.size() > deepest->ids.size()) deepest = &c;
        if (e.path != path && e.cvec == image.cvec && e.loop_tag == image.loop_tag && deepest &&
            conversation_keeps_images(e.live, image.live.ids, image.live.imgs) &&
            conversation_chain_holds(*deepest, image.live.ids, image.live.imgs, image.checkpoints)) {
            remove_file_locked(e.path);
            continue;
        }
        ++i;
    }
    entries_.erase(std::remove_if(entries_.begin(), entries_.end(), [&](const Entry& e) { return e.path == path; }),
                   entries_.end());
    Entry e;
    e.path = path;
    e.live.ids = h.ids;
    e.live.imgs = h.imgs;
    for (const auto& c : h.checkpoints) e.checkpoints.push_back(prefix_of(h, c));
    e.cvec = h.cvec;
    e.loop_tag = h.loop_tag;
    e.payload = payload;
    entries_.push_back(std::move(e));
    expire_locked();
    return true;
}

} // namespace strata::core
