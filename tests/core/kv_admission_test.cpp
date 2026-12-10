// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// tests/core/kv_admission_test.cpp - CPU-only tests for chunk-exact VMM KV admission.
#include "strata/core/kv_admission.hpp"

#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
int g_fail = 0;
#define CHECK(cond, msg)                                                                  \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, (msg));         \
            ++g_fail;                                                                     \
        }                                                                                 \
    } while (0)
}  // namespace

int main() {
    using namespace strata::core;
    constexpr uint64_t kChunk = 2ull << 20;   // 2 MiB Xe2 large page

    // 10 QSA layers + MTP with K/V + scales + indexer -> 54 independent ranges.
    KvSlotGeometry geo;
    geo.qsa_layers = 10;
    geo.page_tokens = 1;
    geo.kv_page_bytes = 512;         // INT8 K or V per token
    geo.scaled = true;
    geo.kv_scale_page_bytes = 8;     // scale bytes per token
    geo.idx_group_tokens = 4;
    geo.idx_group_bytes = 256;
    geo.mtp = true;
    geo.mtp_page_bytes = 512;
    geo.mtp_scale_page_bytes = 8;

    const auto ranges = kv_slot_ranges(geo);
    CHECK(ranges.size() == 54, "expected 10*5 + 4 = 54 ranges");

    // Even 1 token maps 1 whole 2 MiB chunk per range (54 chunks = 108 MiB), far above naive byte division.
    const uint64_t c1 = kv_slot_commit_chunks(ranges, {}, 1, kChunk);
    CHECK(c1 == 54, "1 token must round up to 1 chunk per range");

    // A 48-chunk (96 MiB) pool cannot admit even 1 token when 54 ranges exist.
    CHECK(kv_max_tokens_alone(ranges, kChunk, 48, 65536) == 0, "pool smaller than range count holds 0 tokens");

    // A 54-chunk pool holds up to 4096 tokens (4096 * 512 B = 2 MiB exact per K/V range).
    const uint64_t cap54 = kv_max_tokens_alone(ranges, kChunk, 54, 65536);
    CHECK(cap54 == 4096, "54 chunks should hold exactly 4096 tokens");

    // 4097 tokens crosses 2 MiB on the 22 K/V ranges (10*2 + 2 MTP), jumping from 54 to 76 chunks.
    const uint64_t c4097 = kv_slot_commit_chunks(ranges, {}, 4097, kChunk);
    CHECK(c4097 == 76, "4097 tokens should require 54 + 22 = 76 chunks");

    // Admission verdicts: Fits / Wait / Never and worse-of-two-ranks.
    const auto fit = kv_admit(20, 54, 100);
    CHECK(fit.kind == KvAdmit::Fits && fit.available_chunks() == 80, "20+54 <= 100 fits");
    const auto wait = kv_admit(60, 54, 100);
    CHECK(wait.kind == KvAdmit::Wait && wait.available_chunks() == 40, "60+54 > 100 waits");
    const auto never = kv_admit(0, 104, 100);
    CHECK(never.kind == KvAdmit::Never, "104 > 100 never fits");
    CHECK(kv_admit_worse(fit, wait).kind == KvAdmit::Wait, "worse(Fits, Wait) == Wait");
    CHECK(kv_admit_worse(wait, never).kind == KvAdmit::Never, "worse(Wait, Never) == Never");

    const std::string msg = kv_admit_message(never, 8192, cap54, kChunk);
    CHECK(msg.find("104 x 2 MiB") != std::string::npos, "message should include chunk count and size");

    if (g_fail != 0) return 1;
    std::printf("kv_admission_test: OK\n");
    return 0;
}
