// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
#include "strata/program/message_boundary.hpp"

#include <cstdio>

int main() {
    using strata::program::media_end_boundary;
    using strata::program::media_prefix_boundary;
    using strata::program::message_checkpoint_boundary;
    constexpr int64_t token = 248045;
    std::vector<int64_t> ids(33100, 7);
    ids[0] = ids[12] = ids[32800] = ids[33000] = token;
    int checks = 0;
    auto check = [&](int64_t resume, int64_t turn, int64_t expected) {
        ++checks;
        return message_checkpoint_boundary(ids, resume, turn, token) == expected;
    };
    if (!check(0, 33000, 32800) || !check(22016, 33000, 32800) ||
        !check(32800, 33000, -1) || !check(33000, 33000, -1) ||
        !check(-1, 33000, -1) || !check(0, -1, -1) ||
        !check(0, 33100, -1) || !check(0, 32999, -1) ||
        !check(0, 12, -1) || !check(0, 32800, -1)) return 1;
    for (int tail : {1, 63, 64, 512, 1024, 1025, 2048}) {
        std::vector<int64_t> fixture(8192 + tail + 1, 9);
        fixture[8192] = fixture[8192 + tail] = token;
        if (message_checkpoint_boundary(fixture, 0, 8192 + tail, token) !=
            (tail <= 1024 ? 8192 : -1)) return 1;
        ++checks;
    }
    if (message_checkpoint_boundary({}, 0, 0, token) != -1 ||
        message_checkpoint_boundary(ids, 0, 33000, -1) != -1 ||
        message_checkpoint_boundary(ids, 0, 33000, token, 8192, 0) != -1 ||
        message_checkpoint_boundary(ids, 0, 33000, token, -1) != -1) return 1;
    checks += 4;

    // Visual prefix & end checkpoint boundaries (single image vs multi-image replacement reuse).
    struct ImgKey {
        int64_t start = 0;
    };
    constexpr int64_t pad = 248056;
    std::vector<int64_t> one_img(40, 5);
    for (int i = 10; i < 20; ++i) one_img[i] = pad;
    std::vector<ImgKey> k1 = {{10}};
    if (media_end_boundary(k1, one_img, pad) != 20 ||
        media_prefix_boundary(k1, 0, 40) != -1) return 1;
    checks += 2;

    std::vector<int64_t> two_img(80, 5);
    for (int i = 10; i < 20; ++i) two_img[i] = pad;
    for (int i = 35; i < 50; ++i) two_img[i] = pad;
    std::vector<ImgKey> k2 = {{10}, {35}};
    if (media_prefix_boundary(k2, 0, 80) != 35 ||
        media_prefix_boundary(k2, 20, 80) != 35 ||
        media_prefix_boundary(k2, 35, 80) != -1 ||
        media_prefix_boundary(k2, 0, 35) != -1 ||
        media_end_boundary(k2, two_img, pad) != 50) return 1;
    checks += 5;

    std::printf("message_boundary_test OK (%d checks)\n", checks);
}
