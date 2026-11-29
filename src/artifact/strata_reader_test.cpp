// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/artifact/strata_reader_test.cpp - the .strata reader refuses bytes after its last section (synthetic file, no
// model, no GPU).
//
// The fixtures are synthetic 4 KiB (table at 0x10) and 16 KiB (table at 0x20) .strata files with one 100-byte section at
// the first page; each layout permits up to page_size - 1 bytes of trailing page padding (4095 B / 16383 B) and
// refuses page_size bytes or more at open, the error naming the file and its layout limit.
#include "strata/artifact/strata_reader.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-66s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

// The error of opening a synthetic .strata (4 KiB or 16 KiB layout) whose one section (100 bytes at page 1) is
// followed by `tail` bytes.
std::string open_error(size_t tail, bool layout_16k = false) {
    const size_t page = layout_16k ? strata::artifact::STRATA_PAGE_SIZE_16K : strata::artifact::STRATA_PAGE_SIZE;
    const size_t table = layout_16k ? strata::artifact::STRATA_TABLE_OFFSET_16K
                                    : strata::artifact::STRATA_TABLE_OFFSET_4K;
    std::vector<uint8_t> b(page + 100 + tail, 0);
    const uint8_t magic[8] = {'S', 'T', 'R', 'A', 'T', 'A', 0x00, 0x01};
    std::memcpy(b.data(), magic, 8);
    const uint16_t sections = strata::artifact::STRATA_NUM_SECTIONS;
    std::memcpy(b.data() + 14, &sections, 2);
    for (uint16_t i = 0; i < sections; ++i) {
        strata::artifact::StrataSectionEntry s{};
        s.section_id = i;
        if (i == 1) {
            s.file_offset = page;
            s.byte_length = 100;
        }
        std::memcpy(b.data() + table + static_cast<size_t>(i) * sizeof(s), &s, sizeof(s));
    }
    const auto path = std::filesystem::temp_directory_path() / "strata_reader_test.strata";
    std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(b.data()), (std::streamsize) b.size());
    std::string err;
    {
        strata::artifact::StrataFileReader r;
        if (!r.open(path.string(), err) && err.empty()) err = "refused without an error";
    }
    std::filesystem::remove(path);
    return err;
}
}  // namespace

int main() {
    std::printf("strata_reader_test\n");
    check(open_error(0).empty(), "4 KiB: ends at last section: opens");
    check(open_error(4096 - 100).empty(), "4 KiB: padded to a page (3996 bytes after section): opens");
    check(open_error(4095).empty(), "4 KiB: 4095 bytes after the section: opens");
    const std::string err4k = open_error(4096);
    check(err4k.find("4096 bytes after its last section") != std::string::npos &&
              err4k.find("at most 4095 bytes") != std::string::npos,
          "4 KiB: 4096 bytes after the section: refused (limit 4095)");
    const std::string err = open_error(1 << 20);
    check(err.find("1048576 bytes after its last section") != std::string::npos, "4 KiB: 1 MiB after section: refused");
    check(err.find("strata_reader_test.strata") != std::string::npos, "  the error names the file");
    if (!err.empty()) std::printf("  (%s)\n", err.c_str());

    check(open_error(0, true).empty(), "16 KiB: ends at last section: opens");
    check(open_error(16384 - 100, true).empty(), "16 KiB: padded to a page (16284 bytes after section): opens");
    check(open_error(16383, true).empty(), "16 KiB: 16383 bytes after the section: opens");
    const std::string err16k = open_error(16384, true);
    check(err16k.find("16384 bytes after its last section") != std::string::npos &&
              err16k.find("at most 16383 bytes") != std::string::npos,
          "16 KiB: 16384 bytes after the section: refused (limit 16383)");
    const std::string err16k_mib = open_error(1 << 20, true);
    check(err16k_mib.find("1048576 bytes after its last section") != std::string::npos &&
              err16k_mib.find("strata_reader_test.strata") != std::string::npos,
          "16 KiB: 1 MiB after section: refused naming file");
    if (!err16k_mib.empty()) std::printf("  (%s)\n", err16k_mib.c_str());
    std::printf(g_fail ? "strata_reader_test: %d FAILED\n" : "strata_reader_test: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
