// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// tests/core/kv_sink_test.cpp - CPU-only tests for BF16 attention-sink buffer geometry and helpers.
#include "strata/kernels/kv_sink.hpp"

#include <cstdio>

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
    using namespace strata::kernels;

    CHECK(kKvSinkTokens == 4, "sink window protects 4 leading tokens");
    CHECK(kv_sink_plane_bytes(2, 256) == 4 * 2 * 256 * 2, "4 * 2 * 256 BF16 = 4096 B per plane");
    CHECK(kv_sink_plane_bytes(0, 256) == 0, "zero heads returns 0 bytes");
    CHECK(kv_sink_row_offset(0, 0, 2, 256) == 0, "pos 0 head 0 starts at 0");
    CHECK(kv_sink_row_offset(3, 1, 2, 256) == (3 * 2 + 1) * 256, "pos 3 head 1 offset matches [4, Hkv, HD]");
    CHECK(kv_is_sink_pos(0) && kv_is_sink_pos(3), "positions 0..3 are sinks");
    CHECK(!kv_is_sink_pos(-1) && !kv_is_sink_pos(4), "positions <0 and >=4 are not sinks");
    CHECK(!kv_sink_enabled(), "BF16 sink protection is opt-in (default off) when unset");

    if (g_fail != 0) return 1;
    std::printf("kv_sink_test: OK\n");
    return 0;
}
