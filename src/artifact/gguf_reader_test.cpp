// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/artifact/gguf_reader_test.cpp - the reader refuses what it cannot arbitrate (synthetic GGUF, no model,
// no GPU).
//
//   1. two tensors with distinct names: the file opens and find() sees both;
//   2. the same name twice: refused at open, and the error names the tensor and the file - GGUF has no
//      index to say which of the two a name means, and find() is first-match, so the alternative is a
//      lookup that silently picks by position.
//   3. no tensors, and the file ends at its header, before the 32-byte-aligned data start: the file opens,
//      with data_start() clamped to the file size.  A split model's first shard can hold metadata only and
//      end unpadded (unsloth's UD-Q5_K_XL shard 1 ends 6 bytes before its aligned data start; llama.cpp's
//      gguf-py reads it); nothing is ever read from its data section.
//   4. one tensor, and the file ends at its header: still refused at open ("data section starts past EOF").
//   5. the end of the tensor data (the GGUF-TAIL-CHECK): a file may end up to alignment - 1 bytes after its last
//      tensor (the padding that aligns the end) and opens; 1 MiB, or just `alignment` bytes, after it is refused,
//      and so is 1 MiB after a file with no tensors (a metadata-only shard) and a last tensor of an unknown type
//      (its end cannot be found).  Malicious GGUFs carry their payload after the last tensor.
//
// The fixture is a minimal GGUF v3 written here (header, no metadata, two F32[8] tensors, 32-byte
// alignment), so the test needs neither gguf-py nor a shard. The file is closed before it is removed.
#include "strata/artifact/dequant.hpp"
#include "strata/artifact/gguf_reader.hpp"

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

template <class T> void put(std::vector<uint8_t>& b, T v) {
    const auto n = b.size();
    b.resize(n + sizeof(T));
    std::memcpy(b.data() + n, &v, sizeof(T));
}
void put_str(std::vector<uint8_t>& b, const std::string& s) {
    put<uint64_t>(b, s.size());
    b.insert(b.end(), s.begin(), s.end());
}

// A GGUF v3 file of F32[8] tensors named `names`, laid out 32 bytes apart from a 32-byte-aligned data start.
// `header_only`: the file ends right after the tensor directory - no alignment padding, no data.
// `tail`: bytes appended after the last tensor's data; `type`: the tensors' ggml type (0 = F32).
std::filesystem::path write_gguf(const std::vector<std::string>& names, bool header_only = false, size_t tail = 0,
                                 uint32_t type = 0) {
    std::vector<uint8_t> b;
    put<uint32_t>(b, 0x46554747u);   // "GGUF"
    put<uint32_t>(b, 3);
    put<uint64_t>(b, names.size());  // n_tensors
    put<uint64_t>(b, 0);             // n_kv
    for (size_t i = 0; i < names.size(); ++i) {
        put_str(b, names[i]);
        put<uint32_t>(b, 1);         // n_dims
        put<uint64_t>(b, 8);
        put<uint32_t>(b, type);      // F32 unless the test says otherwise
        put<uint64_t>(b, 32 * i);    // offset from data_start
    }
    if (!header_only) b.resize((b.size() + 31) / 32 * 32 + 32 * names.size() + tail, 0);
    const auto path = std::filesystem::temp_directory_path() / "strata_gguf_reader_test.gguf";
    std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(b.data()), (std::streamsize)b.size());
    return path;
}
}  // namespace

int main() {
    std::printf("gguf_reader_test\n");
    {
        const auto path = write_gguf({"blk.0.attn_q.weight", "blk.0.attn_k.weight"});
        std::string err;
        size_t n = 0;
        bool both = false;
        try {
            strata::GgufFile g(path.string());
            n = g.tensors().size();
            both = g.find("blk.0.attn_q.weight") && g.find("blk.0.attn_k.weight");
        } catch (const std::exception& e) {
            err = e.what();
        }
        std::filesystem::remove(path);
        check(err.empty() && n == 2 && both, "distinct names: the file opens and find() sees both tensors");
    }
    {
        const auto path = write_gguf({"blk.0.attn_q.weight", "blk.0.attn_q.weight"});
        std::string err;
        try {
            strata::GgufFile g(path.string());
        } catch (const std::exception& e) {
            err = e.what();
        }
        std::filesystem::remove(path);
        check(!err.empty(), "the same name twice: refused at open");
        check(err.find("blk.0.attn_q.weight") != std::string::npos, "  the error names the tensor");
        check(err.find(path.filename().string()) != std::string::npos, "  the error names the file");
        if (!err.empty()) std::printf("  (%s)\n", err.c_str());
    }
    {
        const auto path = write_gguf({}, true);   // 24 bytes: the aligned data start (32) is past EOF
        std::string err;
        uint64_t size = 0, start = 1;
        size_t n = 1;
        try {
            strata::GgufFile g(path.string());
            size = g.file_size();
            start = g.data_start();
            n = g.tensors().size();
        } catch (const std::exception& e) {
            err = e.what();
        }
        std::filesystem::remove(path);
        check(err.empty() && n == 0, "no tensors, ends before the aligned data start: the file opens");
        check(err.empty() && start == size, "  data_start() is the file size (nothing to read past it)");
        if (!err.empty()) std::printf("  (%s)\n", err.c_str());
    }
    {
        const auto path = write_gguf({"blk.0.attn_q.weight"}, true);
        std::string err;
        try {
            strata::GgufFile g(path.string());
        } catch (const std::exception& e) {
            err = e.what();
        }
        std::filesystem::remove(path);
        check(err.find("data section starts past EOF") != std::string::npos,
              "one tensor, ends before the aligned data start: refused at open");
    }
    // The two F32[8] tensors' data ends at the file's end; then `tail` more bytes.
    auto open_error = [](const std::vector<std::string>& names, size_t tail, uint32_t type = 0) {
        const auto path = write_gguf(names, false, tail, type);
        std::string err;
        try {
            strata::GgufFile g(path.string());
            if (g.data_end() + tail != g.file_size()) err = "data_end() is not the end of the last tensor";
        } catch (const std::exception& e) {
            err = e.what();
        }
        std::filesystem::remove(path);
        return err;
    };
    const std::vector<std::string> two = {"blk.0.attn_q.weight", "blk.0.attn_k.weight"};
    check(open_error(two, 0).empty(), "no byte after the tensor data: opens, data_end() is the file size");
    check(open_error(two, 31).empty(), "31 bytes after it (alignment 32 - 1, the end's padding): opens");
    {
        const std::string err = open_error(two, 32);
        check(err.find("32 bytes after its tensor data") != std::string::npos, "32 bytes after it: refused");
    }
    {
        const std::string err = open_error(two, 1 << 20);
        check(err.find("1048576 bytes after its tensor data") != std::string::npos, "1 MiB after it: refused");
        check(err.find("strata_gguf_reader_test.gguf") != std::string::npos, "  the error names the file");
        if (!err.empty()) std::printf("  (%s)\n", err.c_str());
    }
    check(open_error({}, 1 << 20).find("1048576 bytes after its tensor data") != std::string::npos,
          "no tensors and 1 MiB after the header: refused");
    check(open_error(two, 0, 4).find("is unknown, so the end of its data cannot be checked") != std::string::npos,
          "a last tensor of an unknown type: refused (its end cannot be found)");
    {
        // PQ2_0 (type 142): 128 elements per 34-byte block, synthetic GGUF v3 + CPU reference dequant
        int el = 0, by = 0;
        const bool geom_ok = strata::block_geometry(142, el, by) && el == 128 && by == 34 &&
                             std::string(strata::ggml_type_name(142)) == "PQ2_0";
        check(geom_ok, "PQ2_0 (type 142): name and block_geometry (128 elems, 34 B)");

        std::vector<uint8_t> b;
        put<uint32_t>(b, 0x46554747u);
        put<uint32_t>(b, 3);
        put<uint64_t>(b, 1);         // n_tensors
        put<uint64_t>(b, 0);         // n_kv
        put_str(b, "blk.0.ffn_gate.weight");
        put<uint32_t>(b, 2);         // n_dims
        put<uint64_t>(b, 256);       // ne0 (2 PQ2_0 blocks)
        put<uint64_t>(b, 4);         // ne1 (4 rows -> 8 blocks = 272 bytes)
        put<uint32_t>(b, 142);       // PQ2_0
        put<uint64_t>(b, 0);         // offset
        const size_t data_off = (b.size() + 31) / 32 * 32;
        b.resize(data_off + 288, 0); // 272 bytes rounded to 32B
        const auto path = std::filesystem::temp_directory_path() / "strata_gguf_pq2_0_test.gguf";
        std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(b.data()), (std::streamsize) b.size());
        bool opened_ok = false;
        try {
            strata::GgufFile g(path.string());
            const auto* t = g.find("blk.0.ffn_gate.weight");
            opened_ok = t && t->type == 142 && t->elements() == 1024 &&
                        (t->elements() / (uint64_t) el * (uint64_t) by) == 272 && g.count_type("PQ2_0") == 1;
        } catch (const std::exception&) {
            opened_ok = false;
        }
        std::filesystem::remove(path);
        check(opened_ok, "PQ2_0 synthetic GGUF v3: tensor_bytes == 272 and count_type == 1");

        // CPU reference dequantize_pq2_0: d = 1.0 (0x3C00), each byte 0xE4 = codes (0,1,2,3) -> (-1,0,+1,+2)
        uint8_t blk[34];
        blk[0] = 0x00;
        blk[1] = 0x3C; // fp16 1.0
        for (int i = 0; i < 32; ++i) blk[2 + i] = 0xE4u;
        float out[128];
        strata::dequantize_pq2_0(blk, out);
        bool dq_ok = true;
        const float expected[4] = {-1.0f, 0.0f, 1.0f, 2.0f};
        for (int j = 0; j < 128; ++j) dq_ok = dq_ok && (out[j] == expected[j % 4]);
        check(dq_ok, "dequantize_pq2_0: exact {-1, 0, +1, +2} across 128 elements");
        // Verify int32_array reads full arrays past the 64-item MetaValue sample cap.
        std::vector<uint8_t> buf;
        auto push_u32 = [&](uint32_t v) { for (int i = 0; i < 4; ++i) buf.push_back((uint8_t) (v >> (8 * i))); };
        auto push_i32 = [&](int32_t v) { push_u32((uint32_t) v); };
        auto push_u64 = [&](uint64_t v) { for (int i = 0; i < 8; ++i) buf.push_back((uint8_t) (v >> (8 * i))); };
        auto push_str = [&](const std::string& s) { push_u64(s.size()); buf.insert(buf.end(), s.begin(), s.end()); };
        push_u32(0x46554747u); push_u32(3u); push_u64(0u); push_u64(1u);
        push_str("prism.hadamard.sign_values");
        push_u32((uint32_t) strata::MetaType::ARRAY);
        push_u32((uint32_t) strata::MetaType::I32);
        push_u64(128u);
        for (int32_t i = 0; i < 128; ++i) push_i32((i & 1) ? -1 : 1);
        const std::string p = "/tmp/xestrata_gguf_i32_arr_test.gguf";
        { std::ofstream f(p, std::ios::binary); f.write(reinterpret_cast<const char*>(buf.data()), (std::streamsize) buf.size()); }
        bool arr_ok = false;
        try {
            strata::GgufFile gf(p);
            const std::vector<int32_t> arr = gf.int32_array("prism.hadamard.sign_values");
            arr_ok = arr.size() == 128;
            for (size_t i = 0; arr_ok && i < arr.size(); ++i) arr_ok = arr[i] == ((i & 1) ? -1 : 1);
        } catch (const std::exception&) {
            arr_ok = false;
        }
        check(arr_ok, "int32_array: reads all 128 values past the 64-item sample cap");
        std::remove(p.c_str());
    }
    std::printf(g_fail ? "gguf_reader_test: %d FAILED\n" : "gguf_reader_test: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
