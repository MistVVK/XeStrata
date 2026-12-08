// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/kernels/ngram.cpp - P2.S4: the PLE n-gram hash and the IQ4_NL table read.
//
// See include/strata/kernels/ngram.hpp for the semantics and the rival readings.
#include "strata/kernels/ngram.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/artifact/dequant.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/ngram/ple_reader.hpp"
#include "strata/core/progress.hpp"
#include "strata/platform/memory.hpp"

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#if !defined(_WIN32)
#include <sys/mman.h>
#include <sys/resource.h>
#endif
#include <algorithm>
#include <atomic>
#include <thread>
#include <vector>
#include <stdexcept>


namespace strata::kernels {

PleConsts ple_artifact_consts() {
    // docs/gguf-dump-shard1.txt, verbatim.  Written once here rather than derived, because `head_offsets` is
    // ALSO in the metadata as its own array - and deriving one from the other would hide a mismatch between
    // them instead of surfacing it.  The parity test checks the two agree.
    PleConsts c{};
    c.mult[0] = 23703573157769ull;
    c.mult[1] = 20109073645365ull;
    c.mult[2] = 8052911324071ull;
    const uint64_t vocab[PLE_N_HEADS] = {
        20000003, 20000023, 20000033, 20000047, 20000059, 20000063, 20000069, 20000077,
        20000081, 20000093, 20000107, 20000147, 20000153, 20000159, 20000161, 20000171};
    const uint64_t offset[PLE_N_HEADS] = {
        0,        20000003, 40000026, 60000059, 80000106, 100000165, 120000228, 140000297,
        160000374, 180000455, 200000548, 220000655, 240000802, 260000955, 280001114, 300001275};
    for (int i = 0; i < PLE_N_HEADS; ++i) {
        c.vocab[i] = vocab[i];
        c.offset[i] = offset[i];
    }
    c.eos_token_id = PLE_EOS_TOKEN_ID;
    c.image_token_id = 248056;
    return c;
}

bool ple_consts_from_gguf(const strata::GgufFile& g, PleConsts& out, std::string& err) {
    out = ple_artifact_consts();
    const strata::MetaValue* mv = g.get("qwen4exp.ple.layer_multipliers");
    const strata::MetaValue* vv = g.get("qwen4exp.ple.head_vocab_sizes");
    const strata::MetaValue* ov = g.get("qwen4exp.ple.head_offsets");
    if (!mv && !vv && !ov) return false;
    if (!mv || !vv || !ov || mv->type != strata::MetaType::ARRAY || vv->type != strata::MetaType::ARRAY ||
        ov->type != strata::MetaType::ARRAY || mv->count != (uint64_t) NGRAM_SIZE ||
        vv->count != (uint64_t) PLE_N_HEADS || ov->count != (uint64_t) PLE_N_HEADS ||
        mv->items.size() < (size_t) NGRAM_SIZE || vv->items.size() < (size_t) PLE_N_HEADS ||
        ov->items.size() < (size_t) PLE_N_HEADS) {
        err = "GGUF qwen4exp.ple.* metadata arrays are missing or have unexpected lengths";
        return false;
    }
    for (int i = 0; i < NGRAM_SIZE; ++i) out.mult[i] = mv->items[(size_t) i].u;
    for (int i = 0; i < PLE_N_HEADS; ++i) {
        out.vocab[i] = vv->items[(size_t) i].u;
        out.offset[i] = ov->items[(size_t) i].u;
        if (out.vocab[i] == 0) {
            err = "GGUF qwen4exp.ple.head_vocab_sizes contains zero";
            return false;
        }
    }
    if (const strata::MetaValue* ev = g.get("qwen4exp.ple.eos_token_id"); ev && ev->is_num())
        out.eos_token_id = (int32_t) ev->u;
    if (const strata::MetaValue* iv = g.get("qwen4exp.ple.image_token_id"); iv && iv->is_num())
        out.image_token_id = (int32_t) iv->u;
    return true;
}

uint64_t ngram_mixed(const int64_t* ctx, const uint64_t* mult, int n) {
    // The first term is an ASSIGNMENT and the rest are XORed into it, which is how the source writes it
    // (`uint64_t mixed = ctx[0]*m[0]; for j=1.. mixed ^= ctx[j]*m[j];`).  Every product wraps mod 2^64,
    // which is what the `(uint64_t)` casts in the source make explicit.
    uint64_t mixed = (uint64_t) ctx[0] * mult[0];
    for (int j = 1; j < n; ++j) mixed ^= (uint64_t) ctx[j] * mult[j];
    return mixed;
}

namespace {
#if defined(__SIZEOF_INT128__) && !defined(_MSC_VER)
/// Exact unsigned 64-bit modulo via Granlund-Montgomery reciprocal (Hacker's Delight Fig. 10-18).
/// Covers all divisors d in [1, 2^63); falls back to hardware `%` otherwise.
struct FastMod64 {
    uint64_t d = 1;
    uint64_t m_prime = 0;
    uint32_t sh2 = 0;
    uint8_t kind = 0;   // 0 = fallback %, 1 = d==1, 2 = power-of-two, 3 = general multiply-shift

    void init(uint64_t divisor) {
        d = divisor;
        m_prime = 0;
        sh2 = 0;
        if (divisor == 0) {
            kind = 0;
            return;
        }
        if (divisor == 1) {
            kind = 1;
            return;
        }
        if ((divisor & (divisor - 1)) == 0) {
            kind = 2;
            return;
        }
        if (divisor >= (1ull << 63)) {
            kind = 0;
            return;
        }
        unsigned l = 0;
        uint64_t v = divisor - 1;
        while (v > 0) {
            v >>= 1;
            ++l;
        }
        // 2^(l-1) < d < 2^l and 64 + l <= 127, so (1 << (64 + l)) fits in unsigned __int128.
        using u128 = unsigned __int128;
        const u128 num = (u128{1} << (64u + l)) + (divisor - 1);
        const u128 m = num / divisor;
        m_prime = (uint64_t) (m - (u128{1} << 64));
        sh2 = l - 1;
        kind = 3;
    }

    uint64_t rem(uint64_t x) const {
        if (kind == 3) {
            const uint64_t t1 = (uint64_t) (((unsigned __int128) m_prime * x) >> 64);
            const uint64_t q = (t1 + ((x - t1) >> 1)) >> sh2;
            return x - q * d;
        }
        if (kind == 2) return x & (d - 1);
        if (kind == 1) return 0;
        return x % d;
    }
};

struct FastModCache {
    uint64_t vocab[PLE_N_HEADS] = {};
    FastMod64 mod[PLE_N_HEADS] = {};
    bool valid = false;

    const FastMod64* get(const uint64_t* v) {
        if (!valid || std::memcmp(vocab, v, sizeof vocab) != 0) {
            for (int h = 0; h < PLE_N_HEADS; ++h) {
                vocab[h] = v[h];
                mod[h].init(v[h]);
            }
            valid = true;
        }
        return mod;
    }
};
#endif
}  // namespace

void ngram_rows(const int32_t* tokens, const int32_t* prev, int n_tokens, const PleConsts& c, uint32_t* out) {
    const int n_prev = NGRAM_SIZE - 1;
#if defined(__SIZEOF_INT128__) && !defined(_MSC_VER)
    thread_local FastModCache mod_cache;
    const FastMod64* mods = mod_cache.get(c.vocab);
#endif
    for (int i = 0; i < n_tokens; ++i) {
        int64_t ctx[NGRAM_SIZE];
        ctx[0] = tokens[i];
        bool cut = false;
        for (int s = 1; s < NGRAM_SIZE; ++s) {
            // `prev` is OLDEST FIRST, so predecessor `s` positions back is entry (n_prev - s): s=1 reads the
            // NEWEST.  Reading index (s-1) instead walks the window backwards, which still produces indices
            // in range and so cannot be caught by a range check - only by an oracle.
            const int32_t t = cut ? TOKEN_NULL : prev[i * n_prev + (n_prev - s)];
            // The cut is evaluated BEFORE the value is stored, so the position whose predecessor was EOS is
            // itself EOS.  Storing first and then cutting would leave position s holding the real token while
            // position s+1 became EOS - one token of history too much.
            cut = cut || t < 0 || t == c.eos_token_id;
            ctx[s] = cut ? c.eos_token_id : t;
        }
        for (int n = 2; n <= NGRAM_SIZE; ++n) {
            const uint64_t mixed = ngram_mixed(ctx, c.mult, n);
            const int base = (n - 2) * HEADS_PER_NGRAM;
            for (int g = 0; g < HEADS_PER_NGRAM; ++g) {
                const int h = base + g;
#if defined(__SIZEOF_INT128__) && !defined(_MSC_VER)
                out[i * PLE_N_HEADS + h] = (uint32_t) (mods[h].rem(mixed) + c.offset[h]);
#else
                out[i * PLE_N_HEADS + h] = (uint32_t) (mixed % c.vocab[h] + c.offset[h]);
#endif
            }
        }
    }
}

namespace {
const int8_t kIq4Nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
}

int iq4nl_code(int code) { return kIq4Nl[code & 15]; }

void iq4nl_dequant_row_n(const uint8_t* row, float* out, int head_dim) {
    for (int b = 0; b < head_dim / 32; ++b) {
        const uint8_t* blk = row + (size_t) b * 18;
        uint16_t dbits;
        std::memcpy(&dbits, blk, 2);
        const float d = f32_from_f16(dbits);
        const uint8_t* qs = blk + 2;
        // SPLIT HALVES: qs[j] holds elements j and j+16, not 2j and 2j+1.
        for (int j = 0; j < 16; ++j) {
            out[b * 32 + j] = d * (float) kIq4Nl[qs[j] & 0x0F];
            out[b * 32 + j + 16] = d * (float) kIq4Nl[qs[j] >> 4];
        }
    }
}

void iq4nl_dequant_row(const uint8_t* row, float* out160) {
    iq4nl_dequant_row_n(row, out160, PLE_HEAD_DIM);
}

namespace {
struct Fp8Table {
    float v[256];
    Fp8Table() noexcept {
        for (int x = 0; x < 256; ++x) {
            const int s = x >> 7, e = (x >> 3) & 15, m = x & 7;
            float f;
            if (e == 15 && m == 7) f = 0.0f;                     // NaN in e4m3fn; never in a real table, read as 0
            else if (e == 0) f = std::ldexp((float) m / 8.0f, -6);
            else f = std::ldexp(1.0f + (float) m / 8.0f, e - 7);
            v[x] = s ? -f : f;
        }
    }
};
const Fp8Table kFp8;
}  // namespace

void fp8_e4m3_dequant_row_n(const uint8_t* row, float scale, float* out, int head_dim) {
    for (int j = 0; j < head_dim; ++j) out[j] = kFp8.v[row[j]] * scale;
}

void fp8_e4m3_dequant_row(const uint8_t* row, float scale, float* out160) {
    fp8_e4m3_dequant_row_n(row, scale, out160, PLE_HEAD_DIM);
}

void bf16_dequant_row_n(const uint8_t* row, float* out, int head_dim) {
    // bfloat16 IS the top 16 bits of a float32, so widening is exact for every value, normal or not - no rounding,
    // no clamp, no scale. Bytes are assembled little-endian explicitly rather than reinterpreted, so this is the
    // same on a big-endian host.
    for (int j = 0; j < head_dim; ++j) {
        const uint32_t bits = (uint32_t) row[(size_t) 2 * j] | ((uint32_t) row[(size_t) 2 * j + 1] << 8);
        const uint32_t wide = bits << 16;
        float v;
        std::memcpy(&v, &wide, sizeof v);
        out[j] = v;
    }
}

void bf16_dequant_row(const uint8_t* row, float* out160) {
    bf16_dequant_row_n(row, out160, PLE_HEAD_DIM);
}

uint32_t ple_row_bytes_for(PleFormat id, int head_dim) {
    switch (id) {
        case PleFormat::IQ4_NL:
        case PleFormat::Q4_0: return (uint32_t) ((head_dim / 32) * 18);
        case PleFormat::Q5_0: return (uint32_t) ((head_dim / 32) * 22);
        case PleFormat::Q5_1: return (uint32_t) ((head_dim / 32) * 24);
        case PleFormat::Q8_0: return (uint32_t) ((head_dim / 32) * 34);
        case PleFormat::F8_E4M3: return (uint32_t) head_dim;
        case PleFormat::BF16: return (uint32_t) (head_dim * 2);
        case PleFormat::Q2_0: return (head_dim % 64) == 0 ? (uint32_t) ((head_dim / 64) * 18) : 0;
    }
    return 0;
}

void ple_dequant_row_n(PleFormat id, const uint8_t* row, float scale, float* out, int head_dim) {
    switch (id) {
        case PleFormat::IQ4_NL: iq4nl_dequant_row_n(row, out, head_dim); return;
        case PleFormat::Q5_0:
            for (int b = 0; b < head_dim / 32; ++b) strata::dequantize_q5_0(row + (size_t) b * 22, out + (size_t) b * 32);
            return;
        case PleFormat::F8_E4M3: fp8_e4m3_dequant_row_n(row, scale, out, head_dim); return;
        case PleFormat::Q5_1:
            for (int b = 0; b < head_dim / 32; ++b) strata::dequantize_q5_1(row + (size_t) b * 24, out + (size_t) b * 32);
            return;
        case PleFormat::Q8_0:
            for (int b = 0; b < head_dim / 32; ++b) strata::dequantize_q8_0(row + (size_t) b * 34, out + (size_t) b * 32);
            return;
        case PleFormat::Q4_0:
            for (int b = 0; b < head_dim / 32; ++b) strata::dequantize_q4_0(row + (size_t) b * 18, out + (size_t) b * 32);
            return;
        case PleFormat::BF16: bf16_dequant_row_n(row, out, head_dim); return;
        case PleFormat::Q2_0:
            for (int b = 0; b < head_dim / 64; ++b) strata::dequantize_q2_0(row + (size_t) b * 18, out + (size_t) b * 64);
            return;
    }
}

// ---------------------------------------------------------------------------------------------------
// THE FORMAT TABLE (see PleFormatInfo). One entry per table type; the block formats decode 5 blocks of 32.
namespace {
template <void (*Block)(const uint8_t*, float*), int BlockBytes>
void dequant_blocks(const uint8_t* row, float /*scale*/, float* out160) {
    for (int b = 0; b < PLE_HEAD_DIM / 32; ++b) Block(row + (size_t) b * BlockBytes, out160 + (size_t) b * 32);
}
void dequant_iq4_nl(const uint8_t* row, float, float* out160) { iq4nl_dequant_row(row, out160); }
void dequant_fp8(const uint8_t* row, float scale, float* out160) { fp8_e4m3_dequant_row(row, scale, out160); }
void dequant_bf16(const uint8_t* row, float, float* out160) { bf16_dequant_row(row, out160); }
void dequant_q2_0_128(const uint8_t* row, float, float* out128) {
    for (int b = 0; b < 128 / 64; ++b) strata::dequantize_q2_0(row + (size_t) b * 18, out128 + (size_t) b * 64);
}

const PleFormatInfo kPleFormats[] = {
    {PleFormat::IQ4_NL, "IQ4_NL", "IQ4_NL", PLE_ROW_BYTES, false, dequant_iq4_nl},
    {PleFormat::Q5_0, "Q5_0", "Q5_0", (PLE_HEAD_DIM / 32) * 22, false, dequant_blocks<strata::dequantize_q5_0, 22>},
    {PleFormat::F8_E4M3, "F8_E4M3", "I8", PLE_ROW_BYTES_FP8, true, dequant_fp8},
    // Ordinary GGUFs ship the table in other types: Unsloth's UD-Q6_K_XL and Swift-1.5 Q4_K_L as Q8_0, a Q5_K_M finetune as Q5_1
    {PleFormat::Q5_1, "Q5_1", "Q5_1", PLE_ROW_BYTES_Q5_1, false, dequant_blocks<strata::dequantize_q5_1, 24>},
    {PleFormat::Q8_0, "Q8_0", "Q8_0", PLE_ROW_BYTES_Q8_0, false, dequant_blocks<strata::dequantize_q8_0, 34>},
    // Q4_0 (plain llama-quantize Q4_0 files, #599): 90-byte rows like IQ4_NL (18-byte blocks), a linear 4-bit grid
    {PleFormat::Q4_0, "Q4_0", "Q4_0", PLE_ROW_BYTES, false, dequant_blocks<strata::dequantize_q4_0, 18>},
    // BF16 (#586): the checkpoint's own table at full precision, 320-byte rows; self-describing, so no scale and no
    // metadata to trust (tools/ple_fp8_pack.py writes the FP8 form of the same table)
    {PleFormat::BF16, "BF16", "BF16", PLE_ROW_BYTES_BF16, false, dequant_bf16},
    // Q2_0 (64-element 18-byte blocks, 36-byte rows at head_dim = 128: Qwen4-35B-A3B AD-IQ1/IQ2-Quality tables)
    {PleFormat::Q2_0, "Q2_0", "Q2_0", PLE_ROW_BYTES_Q2_0_128, false, dequant_q2_0_128},
};
constexpr int kPleFormatCount = (int) (sizeof kPleFormats / sizeof kPleFormats[0]);
}  // namespace

const PleFormatInfo* ple_formats() { return kPleFormats; }
int ple_format_count() { return kPleFormatCount; }
const PleFormatInfo& ple_format_info(PleFormat f) { return kPleFormats[(int) f]; }
const PleFormatInfo* ple_format_for_type(const char* gguf_type_name) {
    for (const PleFormatInfo& f : kPleFormats)
        if (std::strcmp(f.gguf_type, gguf_type_name) == 0) return &f;
    return nullptr;
}
std::string ple_format_list() {
    std::string out;
    for (int i = 0; i < kPleFormatCount; ++i) {
        const PleFormatInfo& f = kPleFormats[i];
        if (i > 0) out += i + 1 == kPleFormatCount ? " or " : ", ";
        out += std::strcmp(f.gguf_type, "I8") == 0 ? "FP8 (I8)" : f.name;
    }
    return out;
}

static_assert(PLE_ROW_BYTES_MAX >= PLE_ROW_BYTES && PLE_ROW_BYTES_MAX >= PLE_ROW_BYTES_FP8, "row buffers too small");

struct PleTable::Impl {
    GgufFile* file = nullptr;
    const uint8_t* data = nullptr;
    uint64_t n_rows = 0;
    const PleFormatInfo* fmt = &ple_format_info(PleFormat::IQ4_NL);   // the table's format (#296: Q5_0 is one of them)
    mutable uint64_t bytes_read = 0;
    // Direct mode (plan v0.3 P2): the mapping above is released after the header parse and every row comes
    // from an unbuffered SSD read into `raw`.
    PleIo mode = PleIo::Mmap;
    strata::ngram::PleReader reader;
    strata::ngram::PleReader::Ticket ticket;
    bool pending = false;
    bool locked = false;
    uint32_t rows[PLE_N_HEADS] = {};
    uint8_t raw[PLE_N_HEADS * PLE_ROW_BYTES_MAX] = {};
    static constexpr size_t kMaxPrefetch = 16;
    size_t n_prefetch = 0;
    strata::ngram::PleReader::Ticket prefetch_tickets[kMaxPrefetch] = {};
    uint32_t prefetch_keys[kMaxPrefetch][PLE_N_HEADS] = {};
    uint8_t prefetch_raw[kMaxPrefetch][PLE_N_HEADS * PLE_ROW_BYTES_MAX] = {};
    float scale = 1.0f;               // the FP8 table's one scale
    int hd = PLE_HEAD_DIM;            // values per head row (160 for Flash-Next, 128 for Qwen4-35B-A3B)
    uint32_t rb = PLE_ROW_BYTES;      // bytes per row
    std::vector<uint8_t> batch_raw;   // reusable staging buffer for Direct gather_batch
    std::vector<std::pair<const void*, uint64_t>> hint_ranges;  // reusable coalesced prefetch ranges for Mmap
    void decode(const uint8_t* row, float* out) const { ple_dequant_row_n(fmt->id, row, scale, out, hd); }
};

PleTable::PleTable() : impl_(new Impl) {}
PleTable::~PleTable() { close(); delete impl_; }

bool PleTable::open(const std::string& gguf_path, std::string& err) {
    return open(gguf_path, err, PleIoOptions{});
}

bool PleTable::open(const std::string& gguf_path, std::string& err, const PleIoOptions& io) {
    close();
    try {
        impl_->file = new GgufFile(gguf_path);
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    const TensorInfo* t = impl_->file->find("per_layer_token_embd.weight");
    if (t == nullptr) {
        err = "per_layer_token_embd.weight is not in " + gguf_path;
        close();
        return false;
    }
    // [head_dim, n_rows]: ne0 = head_dim (160 for Flash-Next, 128 for Qwen4-35B-A3B) is the FAST axis.
    if (t->shape.size() != 2 || t->shape[0] == 0 || t->shape[0] > (uint64_t) PLE_HEAD_DIM || (t->shape[0] % 32) != 0) {
        err = "per_layer_token_embd.weight has an unexpected shape";
        close();
        return false;
    }
    const int head_dim = (int) t->shape[0];
    // The table's type is looked up in the format list (ple_formats()): IQ4_NL (ISTA-DASLab's shard 2, the original's
    // own GGUF), Q5_0 (#296: OrcaRouter's GGUF), or the FP8 table as shipped: I8 bytes marked strata.ple.format =
    // f8_e4m3 with strata.ple.scale (tools/ple_fp8_pack.py)
    const PleFormatInfo* fmt = ple_format_for_type(t->type_name());
    if (fmt == nullptr) {
        err = std::string("per_layer_token_embd.weight is ") + t->type_name() + ", not " + ple_format_list();
        close();
        return false;
    }
    if (fmt->needs_scale) {
        const MetaValue* f = impl_->file->get("strata.ple.format");
        const MetaValue* s = impl_->file->get("strata.ple.scale");
        if (f == nullptr || f->s != "f8_e4m3" || s == nullptr || !(s->num() > 0.0)) {
            err = "per_layer_token_embd.weight is I8 without strata.ple.format = f8_e4m3 and a positive strata.ple.scale";
            close();
            return false;
        }
        impl_->scale = (float) s->num();
    }
    impl_->fmt = fmt;
    impl_->hd = head_dim;
    impl_->rb = ple_row_bytes_for(fmt->id, head_dim);
    if (impl_->rb == 0) {
        err = std::string("per_layer_token_embd.weight: ") + fmt->name + " requires a head_dim divisible by its block size (got " +
              std::to_string(head_dim) + ")";
        close();
        return false;
    }
    // PleReader's row_bytes has been a runtime parameter since the FP8 table (160 B rows) needed it; Q5_0's
    // 110 B rows go through the exact same generic path (ple_reader_test --selftest covers both 90 and 110 B
    // rows: straddling, caching, in-flight tickets, keep-alive). This refusal was stale.
    impl_->n_rows = t->shape[1];

    // THE CHECK THAT MAKES THE OFFSET FALSIFIABLE.  The manifest's `shard2_tensor.offset` is 0, but that is
    // the offset within the GGUF's DATA SECTION: the file's first 192 bytes are a header, and reading at 0
    // would decode the header plus 192 bytes of shifted rows - still plausible IQ4_NL, and wrong for every
    // row.  `GgufFile` parses the header, so `tensor_data` is already correct; this asserts the tensor
    // exactly fills the file from there, which is what makes the whole arrangement checkable rather than
    // assumed.  A wrong data offset would leave a different remainder.
    // A shard may hold other tensors too (Swift 1.5's shard 1 holds layers 0-12 and the table): the table must
    // then fit inside the file at its own offset; alone in its shard (the original's shard 2) it fills it exactly.
    // The size arithmetic is checked before it is used (#865): a header that claims enough rows to wrap the 64-bit
    // product, or a data section that starts past the end of the file, must be refused, not compared after wrapping.
    if (impl_->n_rows > std::numeric_limits<uint64_t>::max() / impl_->rb ||
        impl_->file->data_start() > impl_->file->file_size()) {
        err = "PLE table size overflow or invalid data offset in " + gguf_path;
        close();
        return false;
    }
    const uint64_t need = impl_->n_rows * (uint64_t) impl_->rb;
    const uint64_t have = impl_->file->file_size() - impl_->file->data_start();
    const bool alone = impl_->file->tensors().size() == 1;
    if (t->offset > have || need > have - t->offset || (alone && (t->offset != 0 || need != have))) {
        char buf[256];
        std::snprintf(buf, sizeof buf,
                      "PLE table size mismatch: %llu rows x %d B = %llu at offset %llu, but the file holds %llu from "
                      "data_start %llu",
                      (unsigned long long) impl_->n_rows, (int) impl_->rb, (unsigned long long) need,
                      (unsigned long long) t->offset, (unsigned long long) have,
                      (unsigned long long) impl_->file->data_start());
        err = buf;
        if (alone && have > need)   // #657: extra bytes after the table: a damaged or wrong file, not a format question
            err += "; the file is longer than its table - delete it and its .done mark and run setup again";
        close();
        return false;
    }
    impl_->data = impl_->file->tensor_data(*t);        // only a table that fits the file is mapped
    if (io.mode == PleIo::Direct) {
        // The parse above is the validated source of the offset; the mapping itself is not kept, so no page of
        // the table can enter this process's working set or the file cache through it.
        const uint64_t table_offset = impl_->file->data_start() + t->offset;
        const uint64_t n_rows = impl_->n_rows;
        delete impl_->file;
        impl_->file = nullptr;
        impl_->data = nullptr;
        if (!impl_->reader.open(gguf_path, table_offset, n_rows, io.max_inflight, io.cache_rows, err, io.io_thread,
                                impl_->rb)) {
            close();
            return false;
        }
        impl_->reader.set_keepalive(io.keepalive_ms, io.keepalive_window_s);
        impl_->n_rows = n_rows;
    }
    if (io.mode == PleIo::Mmap && io.lock && impl_->data != nullptr) {
#if defined(_WIN32)
        // Windows has no mlock: the platform helper raises the process's minimum working set and
        // VirtualLocks the mapped table instead (ordinary accounts hold the privilege). A failure
        // falls back to touching the pages, i.e. plain mmap behaviour, with a warning - same as POSIX.
        // A table that is more than half of the RAM leaves the rest of the process little (the locked pages cannot be
        // paged out): say so, and go on (recommend, never force).
        MEMORYSTATUSEX ms;
        ms.dwLength = sizeof(ms);
        if (GlobalMemoryStatusEx(&ms) && need > ms.ullTotalPhys / 2)
            std::fprintf(stderr, "xestrata: warning: --ple-io ram locks %.1f GiB, more than half of this PC's %.1f GiB of RAM\n",
                         (double) need / (1ull << 30), (double) ms.ullTotalPhys / (1ull << 30));
        const strata::platform::LockResult lr =
            strata::platform::lock_resident((void*) impl_->data, need);
        if (lr.ok && lr.locked_bytes >= need) {
            impl_->locked = true;
        } else {
            // a partial lock is not a lock: the unlocked rest would fault on the token path, so give it back
            if (lr.locked_bytes > 0) strata::platform::unlock_resident((void*) impl_->data, lr.locked_bytes);
            std::fprintf(stderr, "xestrata: PLE table lock failed (%s): touching its pages instead\n",
                         lr.note.c_str());
            volatile uint8_t sink = 0;
            for (uint64_t off = 0; off < need; off += 4096) sink = sink + impl_->data[off];
            (void) sink;
        }
#else
        const uint64_t page = 4096;
        const uintptr_t a0 = (uintptr_t) impl_->data & ~(uintptr_t) (page - 1);
        const uintptr_t a1 = (uintptr_t) impl_->data + (uintptr_t) need;
        madvise((void*) a0, a1 - a0, MADV_WILLNEED);
        // Fault the table in with several threads first: mlock (and a single toucher) brings it in one page at a time
        // from one thread, ~0.5 GB/s from a cold file - 106 s for a 54 GB Q8_0 table.  The pages are then resident
        // and mlock only pins them.
        {
            constexpr uintptr_t kPiece = 64ull << 20;
            const uintptr_t pieces = (a1 - a0 + kPiece - 1) / kPiece;
            const unsigned threads = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
            std::atomic<uintptr_t> next{0};
            auto touch = [&] {
                volatile uint8_t sink = 0;
                for (uintptr_t i; (i = next.fetch_add(1)) < pieces;)
                    for (uintptr_t p = a0 + i * kPiece, e = std::min(a1, p + kPiece); p < e; p += page)
                        sink = sink + *(const volatile uint8_t*) p;
                (void) sink;
            };
            std::vector<std::thread> pool;
            pool.reserve(threads);
            for (unsigned t = 0; t < threads; ++t) pool.emplace_back(touch);
            for (auto& t : pool) t.join();
        }
        // upstream 5a13c34f (#4671): a systemd service without LimitMEMLOCK may lock 8 MiB (soft and hard), a login
        // shell far more.  Raise the soft limit to what the hard limit allows first (no privilege needed); if the table
        // still does not fit, say what to set.
        struct rlimit rl {};
        if (getrlimit(RLIMIT_MEMLOCK, &rl) == 0 && rl.rlim_cur != RLIM_INFINITY && (uint64_t) rl.rlim_cur < need &&
            rl.rlim_max > rl.rlim_cur) {
            const rlim_t room = (rlim_t) need + ((rlim_t) 1 << 30);
            const rlim_t want = rl.rlim_max == RLIM_INFINITY ? room : std::min<rlim_t>(rl.rlim_max, room);
            struct rlimit up = rl;
            up.rlim_cur = want;
            if (setrlimit(RLIMIT_MEMLOCK, &up) == 0)
                std::fprintf(stderr, "xestrata: the memory this program may lock was %llu MiB; raised to %llu MiB for the PLE table\n",
                             (unsigned long long) (rl.rlim_cur >> 20), (unsigned long long) (want >> 20));
        }
        if (mlock((const void*) a0, a1 - a0) == 0) {
            impl_->locked = true;
        } else {
            const int why = errno;
            struct rlimit now {};
            if (getrlimit(RLIMIT_MEMLOCK, &now) == 0 && now.rlim_cur != RLIM_INFINITY && (uint64_t) now.rlim_cur < need)
                std::fprintf(stderr, "xestrata: the PLE table (%.1f GiB) was not locked in RAM: this program may lock only %.1f GiB "
                                     "(RLIMIT_MEMLOCK). It still works, with the table's pages faulted in but reclaimable; the lock was measured "
                                     "up to 6%% faster in decode (#4671). In a systemd service set LimitMEMLOCK=infinity, elsewhere run `ulimit -l unlimited`\n",
                             (double) need / (1ull << 30), (double) now.rlim_cur / (1ull << 30));
            else
                std::fprintf(stderr, "xestrata: PLE table mlock failed (%s; raise `ulimit -l`): its pages stay faulted in "
                                     "but may be reclaimed\n", std::strerror(why));
        }
#endif
    }
    impl_->mode = io.mode;
    return true;
}

void PleTable::wait_prefetches() {
    if (impl_->n_prefetch == 0) return;
    std::string dummy;
    for (size_t i = 0; i < impl_->n_prefetch; ++i) (void) impl_->reader.collect(impl_->prefetch_tickets[i], dummy);
    impl_->n_prefetch = 0;
}

void PleTable::prefetch_rows(const uint32_t* rows16) {
    if (impl_->mode != PleIo::Direct || !impl_->reader.is_open()) return;
    for (size_t i = 0; i < impl_->n_prefetch; ++i)
        if (std::memcmp(impl_->prefetch_keys[i], rows16, sizeof(uint32_t) * PLE_N_HEADS) == 0) return;
    if (impl_->n_prefetch >= Impl::kMaxPrefetch) wait_prefetches();
    const size_t slot = impl_->n_prefetch++;
    std::memcpy(impl_->prefetch_keys[slot], rows16, sizeof(uint32_t) * PLE_N_HEADS);
    impl_->prefetch_tickets[slot] = impl_->reader.issue(impl_->prefetch_keys[slot], PLE_N_HEADS, impl_->prefetch_raw[slot]);
}

void PleTable::close() {
    wait_prefetches();
    impl_->reader.close();
    impl_->pending = false;
    impl_->locked = false;   // the unmap below releases the lock
    impl_->mode = PleIo::Mmap;
    delete impl_->file;
    impl_->file = nullptr;
    impl_->data = nullptr;
    impl_->n_rows = 0;
    impl_->hd = PLE_HEAD_DIM;
    impl_->rb = PLE_ROW_BYTES;
    impl_->fmt = &ple_format_info(PleFormat::IQ4_NL);
    impl_->scale = 1.0f;
    impl_->bytes_read = 0;
    impl_->batch_raw.clear();
    impl_->hint_ranges.clear();
}

bool PleTable::is_open() const { return impl_->data != nullptr || impl_->reader.is_open(); }
bool PleTable::locked() const { return impl_->locked; }
bool PleTable::unlock() {
    if (!impl_->locked || impl_->data == nullptr) return false;
    strata::platform::unlock_resident((void*) impl_->data, impl_->n_rows * (uint64_t) impl_->rb);
    impl_->locked = false;
    return true;
}
const char* PleTable::format() const { return impl_->fmt->name; }
PleFormat PleTable::format_id() const { return impl_->fmt->id; }
float PleTable::fp8_scale() const { return impl_->scale; }
bool PleTable::can_gather_raw() const { return is_open() && !impl_->pending && impl_->rb > 0; }
PleIo PleTable::mode() const { return impl_->mode; }
uint64_t PleTable::rows() const { return impl_->n_rows; }
int PleTable::head_dim() const { return impl_->hd; }
uint32_t PleTable::row_bytes() const { return impl_->rb; }
uint64_t PleTable::table_bytes() const { return impl_->n_rows * (uint64_t) impl_->rb; }
uint64_t PleTable::bytes_read() const { return impl_->bytes_read; }

void PleTable::read_row(uint32_t row, float* out) const {
    if (impl_->mode == PleIo::Direct && impl_->reader.is_open()) {
        uint8_t raw[PLE_ROW_BYTES_MAX];
        std::string err;
        const auto t = impl_->reader.issue(&row, 1, raw);
        if (!impl_->reader.collect(t, err)) {
            std::memset(out, 0, (size_t) impl_->hd * sizeof(float));
            return;
        }
        impl_->decode(raw, out);
        impl_->bytes_read += impl_->rb;
        return;
    }
    if (impl_->data == nullptr || row >= impl_->n_rows) {
        std::memset(out, 0, (size_t) impl_->hd * sizeof(float));
        return;
    }
    impl_->decode(impl_->data + (size_t) row * impl_->rb, out);
    impl_->bytes_read += impl_->rb;
}

bool PleTable::issue(const uint32_t* rows16) {
    wait_prefetches();
    std::memcpy(impl_->rows, rows16, sizeof impl_->rows);
    if (impl_->mode == PleIo::Direct) {
        if (impl_->pending) return false;              // one token in flight per table
        impl_->ticket = impl_->reader.issue(impl_->rows, PLE_N_HEADS, impl_->raw);
        impl_->pending = true;
        return true;
    }
    impl_->pending = true;
    return true;
}

bool PleTable::collect(float* out, std::string& err) {
    if (!impl_->pending) { err = "PleTable::collect without issue"; return false; }
    impl_->pending = false;
    if (impl_->mode == PleIo::Direct) {
        if (!impl_->reader.collect(impl_->ticket, err)) return false;
        for (int h = 0; h < PLE_N_HEADS; ++h)
            impl_->decode(impl_->raw + (size_t) h * impl_->rb, out + (size_t) h * (size_t) impl_->hd);
        impl_->bytes_read += (uint64_t) PLE_N_HEADS * impl_->rb;
        return true;
    }
    for (int h = 0; h < PLE_N_HEADS; ++h) read_row(impl_->rows[h], out + (size_t) h * (size_t) impl_->hd);
    return true;
}

bool PleTable::gather_batch(const uint32_t* rows, size_t n_tokens, float* out, std::string& err) {
    if (impl_->pending) { err = "PleTable::gather_batch while a token is in flight"; return false; }
    const size_t n = n_tokens * (size_t) PLE_N_HEADS;
    const size_t hd = (size_t) impl_->hd;
    if (impl_->mode == PleIo::Direct) {
        // the rows read ahead (prefetch_rows), when every token of this batch is among them, in any order: a token
        // found twice shares one slot (upstream 36381540, #2622)
        if (n_tokens > 0 && n_tokens <= Impl::kMaxPrefetch) {
            size_t matched[Impl::kMaxPrefetch];
            bool match = true;
            for (size_t t = 0; t < n_tokens && match; ++t) {
                size_t i = 0;
                while (i < impl_->n_prefetch &&
                       std::memcmp(impl_->prefetch_keys[i], rows + t * PLE_N_HEADS, sizeof(uint32_t) * PLE_N_HEADS) != 0)
                    ++i;
                match = i < impl_->n_prefetch;
                matched[t] = i;
            }
            if (match) {
                bool ok = true;
                for (size_t i = 0; i < impl_->n_prefetch; ++i) {   // every ticket drained, the first error kept
                    std::string later;
                    ok = impl_->reader.collect(impl_->prefetch_tickets[i], ok ? err : later) && ok;
                }
                impl_->n_prefetch = 0;
                if (!ok) return false;
                for (size_t t = 0; t < n_tokens; ++t)
                    for (int h = 0; h < PLE_N_HEADS; ++h)
                        impl_->decode(impl_->prefetch_raw[matched[t]] + (size_t) h * impl_->rb,
                                      out + (t * PLE_N_HEADS + (size_t) h) * hd);
                impl_->bytes_read += (uint64_t) n * impl_->rb;
                return true;
            }
        }
        wait_prefetches();
        impl_->batch_raw.resize(n * impl_->rb);
        const auto ticket = impl_->reader.issue(rows, n, impl_->batch_raw.data());
        if (!impl_->reader.collect(ticket, err)) return false;
        const uint8_t* raw = impl_->batch_raw.data();
        const uint32_t rb = impl_->rb;
        const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
        if (n >= 4096 && hw > 1) {
            const unsigned n_thr = std::min<unsigned>(hw, 8u);
            std::vector<std::thread> workers;
            workers.reserve(n_thr - 1);
            const size_t step = (n + n_thr - 1) / n_thr;
            auto work = [&](size_t a, size_t b) {
                for (size_t i = a; i < b; ++i) impl_->decode(raw + i * rb, out + i * hd);
            };
            for (unsigned t = 1; t < n_thr; ++t) {
                const size_t a = (size_t) t * step;
                if (a >= n) break;
                workers.emplace_back(work, a, std::min(n, a + step));
            }
            work(0, std::min(n, step));
            for (std::thread& w : workers) w.join();
        } else {
            for (size_t i = 0; i < n; ++i) impl_->decode(raw + i * rb, out + i * hd);
        }
        impl_->bytes_read += (uint64_t) n * impl_->rb;
        return true;
    }
    wait_prefetches();
    // upstream #1984 #1971: a mapped table that is not in the file cache served this loop as serial demand faults, one
    // random 4 KiB page at a time (16 rows a token, 16 x the chunk's tokens for a prompt), and the first chunk of a
    // prompt has only layer 0 to hide it behind: a cold 27 GB table at ~0.2-1 ms a fault is minutes with no progress
    // mark, which is what the stall watchdog stops.  Ask the OS for the next window's pages in one go
    // (PrefetchVirtualMemory / MADV_WILLNEED, a hint that cannot change a value: an unfetched page is faulted by the
    // read) while this window is read.
    constexpr size_t kWin = 4096;   // rows a window
    auto hint = [&](size_t a, size_t b) {
        if (impl_->data == nullptr || impl_->locked) return;
        impl_->hint_ranges.clear();
        impl_->hint_ranges.reserve(b - a);
        for (size_t i = a; i < b; ++i) {
            if (rows[i] >= impl_->n_rows) continue;
            impl_->hint_ranges.emplace_back(impl_->data + (size_t) rows[i] * impl_->rb, (uint64_t) impl_->rb);
        }
        if (!impl_->hint_ranges.empty())
            strata::platform::advise_willneed_ranges(impl_->hint_ranges.data(), impl_->hint_ranges.size());
    };
    hint(0, std::min(n, kWin));
    for (size_t w = 0; w < n; w += kWin) {
        if (w + kWin < n) hint(w + kWin, std::min(n, w + 2 * kWin));
        const size_t e = std::min(n, w + kWin);
        for (size_t i = w; i < e; ++i) read_row(rows[i], out + i * hd);
        strata::core::progress_beat();   // #4682, #3952: a window of demand faults that came back is progress for the serve watchdog
    }
    return true;
}

namespace {
void fill_ple_zero_row(PleFormat fmt, uint8_t* o, int hd, uint32_t rb) {
    // Write a valid quantized zero row that decodes to exact +0.0f on the device (avoiding -0.0f from d=0 * neg).
    switch (fmt) {
        case PleFormat::IQ4_NL:
        case PleFormat::Q4_0:
            for (int b = 0; b < hd / 32; ++b) {
                uint8_t* blk = o + (size_t) b * 18;
                std::memset(blk, 0, 2);
                std::memset(blk + 2, 0x88, 16);
            }
            return;
        case PleFormat::Q5_0:
            for (int b = 0; b < hd / 32; ++b) {
                uint8_t* blk = o + (size_t) b * 22;
                std::memset(blk, 0, 2);
                std::memset(blk + 2, 0xFF, 4);
                std::memset(blk + 6, 0, 16);
            }
            return;
        case PleFormat::Q2_0:
            for (int b = 0; b < hd / 64; ++b) {
                uint8_t* blk = o + (size_t) b * 18;
                std::memset(blk, 0, 2);
                std::memset(blk + 2, 0x55, 16);  // code 1 -> (1 - 1) * 0 = +0.0f
            }
            return;
        case PleFormat::Q5_1:
        case PleFormat::Q8_0:
        case PleFormat::F8_E4M3:
        case PleFormat::BF16:
            std::memset(o, 0, rb);
            return;
    }
}
}  // namespace

bool PleTable::gather_raw(const uint32_t* rows, size_t n_tokens, uint8_t* out, std::string& err) {
    if (impl_->pending) { err = "PleTable::gather_raw while a token is in flight"; return false; }
    if (!is_open() || impl_->rb == 0) { err = "PleTable::gather_raw on closed table"; return false; }
    const size_t n = n_tokens * (size_t) PLE_N_HEADS;
    const uint32_t rb = impl_->rb;
    const PleFormat fid = impl_->fmt->id;
    const int hd = impl_->hd;
    if (impl_->mode == PleIo::Direct) {
        if (n_tokens > 0 && n_tokens <= Impl::kMaxPrefetch) {
            size_t matched[Impl::kMaxPrefetch];
            bool match = true;
            for (size_t t = 0; t < n_tokens && match; ++t) {
                size_t i = 0;
                while (i < impl_->n_prefetch &&
                       std::memcmp(impl_->prefetch_keys[i], rows + t * PLE_N_HEADS, sizeof(uint32_t) * PLE_N_HEADS) != 0)
                    ++i;
                match = i < impl_->n_prefetch;
                matched[t] = i;
            }
            if (match) {
                bool ok = true;
                for (size_t i = 0; i < impl_->n_prefetch; ++i) {
                    std::string later;
                    ok = impl_->reader.collect(impl_->prefetch_tickets[i], ok ? err : later) && ok;
                }
                impl_->n_prefetch = 0;
                if (!ok) return false;
                for (size_t t = 0; t < n_tokens; ++t) {
                    for (int h = 0; h < PLE_N_HEADS; ++h) {
                        const size_t idx = t * PLE_N_HEADS + (size_t) h;
                        uint8_t* dst = out + idx * rb;
                        if (rows[idx] >= impl_->n_rows) fill_ple_zero_row(fid, dst, hd, rb);
                        else std::memcpy(dst, impl_->prefetch_raw[matched[t]] + (size_t) h * rb, rb);
                    }
                }
                impl_->bytes_read += (uint64_t) n * rb;
                return true;
            }
        }
        wait_prefetches();
        const auto ticket = impl_->reader.issue(rows, n, out);
        if (!impl_->reader.collect(ticket, err)) return false;
        for (size_t i = 0; i < n; ++i) {
            if (rows[i] >= impl_->n_rows) fill_ple_zero_row(fid, out + i * rb, hd, rb);
        }
        impl_->bytes_read += (uint64_t) n * rb;
        return true;
    }
    wait_prefetches();
    constexpr size_t kWin = 4096;
    auto hint = [&](size_t a, size_t b) {
        if (impl_->data == nullptr || impl_->locked) return;
        impl_->hint_ranges.clear();
        impl_->hint_ranges.reserve(b - a);
        for (size_t i = a; i < b; ++i) {
            if (rows[i] >= impl_->n_rows) continue;
            impl_->hint_ranges.emplace_back(impl_->data + (size_t) rows[i] * rb, (uint64_t) rb);
        }
        if (!impl_->hint_ranges.empty())
            strata::platform::advise_willneed_ranges(impl_->hint_ranges.data(), impl_->hint_ranges.size());
    };
    hint(0, std::min(n, kWin));
    for (size_t w = 0; w < n; w += kWin) {
        if (w + kWin < n) hint(w + kWin, std::min(n, w + 2 * kWin));
        const size_t e = std::min(n, w + kWin);
        for (size_t i = w; i < e; ++i) {
            uint8_t* o = out + i * rb;
            if (rows[i] >= impl_->n_rows) fill_ple_zero_row(fid, o, hd, rb);
            else std::memcpy(o, impl_->data + (size_t) rows[i] * rb, rb);
        }
        strata::core::progress_beat();
    }
    impl_->bytes_read += (uint64_t) n * rb;
    return true;
}

bool PleTable::gather_raw_iq4nl(const uint32_t* rows, size_t n_tokens, uint8_t* out) const {
    const uint32_t rb = (uint32_t) ((impl_->hd / 32) * 18);
    if (impl_->pending || impl_->mode == PleIo::Direct || impl_->data == nullptr ||
        impl_->fmt->id != PleFormat::IQ4_NL || impl_->rb != rb)
        return false;
    const size_t n = n_tokens * (size_t) PLE_N_HEADS;
    for (size_t i = 0; i < n; ++i) {
        uint8_t* o = out + i * rb;
        if (rows[i] >= impl_->n_rows) fill_ple_zero_row(PleFormat::IQ4_NL, o, impl_->hd, rb);
        else std::memcpy(o, impl_->data + (size_t) rows[i] * rb, rb);
    }
    impl_->bytes_read += (uint64_t) n * rb;
    return true;
}

void PleTable::set_injected_delay_us(double us) { impl_->reader.set_injected_delay_us(us); }

std::string PleTable::io_report() const {
    if (impl_->mode != PleIo::Direct || !impl_->reader.is_open()) return {};
    const strata::ngram::ReaderStats s = impl_->reader.snapshot();
    char buf[400];
    int n = std::snprintf(buf, sizeof buf,
                  "ple io: %llu rows, %.1f%% row-cache hits, %llu SSD reads (%.1f MB), read p50 %.0f us p99 %.0f us, "
                  "blocked %.3f ms total (submit %.3f ms), cache %llu/%llu rows",
                  (unsigned long long) s.requests, s.requests ? 100.0 * (double) s.cache_hits / (double) s.requests : 0.0,
                  (unsigned long long) s.reads, (double) s.bytes / 1e6, s.percentile(0.5), s.percentile(0.99),
                  s.wait_us / 1000.0, s.submit_us / 1000.0, (unsigned long long) impl_->reader.cache_size(),
                  (unsigned long long) impl_->reader.cache_capacity());
    if (s.keepalive_reads > 0 && n > 0 && n < (int) sizeof buf)
        std::snprintf(buf + n, sizeof buf - (size_t) n, ", SSD kept awake by %llu reads (slowest %.1f ms)",
                      (unsigned long long) s.keepalive_reads, s.keepalive_us_max / 1000.0);
    return buf;
}

void PleTable::gather(const uint32_t* rows16, float* out) const {
    if (impl_->mode == PleIo::Direct) {
        // `gather` stays const for its existing callers; the reader's state is the table's I/O state.
        PleTable* self = const_cast<PleTable*>(this);
        std::string err;
        if (!self->issue(rows16) || !self->collect(out, err)) {
            std::fprintf(stderr, "PleTable::gather: %s\n", err.empty() ? "a token is already in flight" : err.c_str());
            std::memset(out, 0, (size_t) PLE_N_HEADS * (size_t) impl_->hd * sizeof(float));
        }
        return;
    }
    // HEAD-SLOWEST, which is what `ggml_get_rows` does and what the source's own comment says: head h's values
    // occupy [h*hd, (h+1)*hd).
    for (int h = 0; h < PLE_N_HEADS; ++h) read_row(rows16[h], out + (size_t) h * (size_t) impl_->hd);
}

}  // namespace strata::kernels
