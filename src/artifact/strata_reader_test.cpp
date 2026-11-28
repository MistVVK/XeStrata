// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/artifact/strata_reader_test.cpp - the .strata reader refuses bytes after its last section (synthetic file, no
// model, no GPU).
//
// The fixture is the header frame (4 KiB) and one 100-byte section at 4096, as upstream's StrataWriter lays it out;
// the writer pads the file to a page, so up to 4095 bytes may follow the last section.  4096 bytes, or 1 MiB, more
// are refused at open, the error naming the file: malicious model files carry their payload past the data.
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

// The error of opening a .strata whose one section (100 bytes at 4096) is followed by `tail` bytes.
std::string open_error(size_t tail) {
    std::vector<uint8_t> b(strata::artifact::STRATA_PAGE_SIZE + 100 + tail, 0);
    const uint8_t magic[8] = {'S', 'T', 'R', 'A', 'T', 'A', 0x00, 0x01};
    std::memcpy(b.data(), magic, 8);
    const uint16_t sections = strata::artifact::STRATA_NUM_SECTIONS;
    std::memcpy(b.data() + 14, &sections, 2);
    strata::artifact::StrataSectionEntry s1{};
    s1.file_offset = strata::artifact::STRATA_PAGE_SIZE;
    s1.byte_length = 100;
    s1.section_id = 1;
    std::memcpy(b.data() + 0x10 + sizeof(s1), &s1, sizeof(s1));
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
    check(open_error(0).empty(), "the file ends at its last section: opens");
    check(open_error(4096 - 100).empty(), "padded to a page (3996 bytes after the section): opens");
    check(open_error(4095).empty(), "4095 bytes after the section: opens");
    check(open_error(4096).find("4096 bytes after its last section") != std::string::npos,
          "4096 bytes after the section: refused");
    const std::string err = open_error(1 << 20);
    check(err.find("1048576 bytes after its last section") != std::string::npos, "1 MiB after the section: refused");
    check(err.find("strata_reader_test.strata") != std::string::npos, "  the error names the file");
    if (!err.empty()) std::printf("  (%s)\n", err.c_str());
    std::printf(g_fail ? "strata_reader_test: %d FAILED\n" : "strata_reader_test: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
