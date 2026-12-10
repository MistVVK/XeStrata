// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/core/vision_loan_test.cpp - host-only unit tests for Dynamic Vision Loan safety floor, multi-span arena
// packing, tail-slot planning, and engine MediaCache / SVM1 / ENC protocol helpers.
#include "strata/core/vision_loan.hpp"
#include "strata/program/media_cache.hpp"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

int g_checks = 0;

bool expect(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "vision_loan_test FAIL: %s\n", msg);
        return false;
    }
    return true;
}

bool test_lend_floor() {
    using strata::core::image_lend_floor;
    using strata::core::image_lend_floor_rows;

    // Empty in_ram means every expert is RAM-backed -> floor 0.
    std::vector<int32_t> slots = {0, 1, 2, 5, 8, -1};
    std::vector<uint8_t> empty_ram;
    if (!expect(image_lend_floor(slots, empty_ram, 16) == 0, "empty in_ram floor == 0")) return false;

    // All RAM-backed -> floor 0.
    std::vector<uint8_t> all_ram(slots.size(), 1);
    if (!expect(image_lend_floor(slots, all_ram, 16) == 0, "all ram-backed floor == 0")) return false;

    // Mixed: experts at slots 2 and 5 lack RAM copies -> floor == 6.
    std::vector<uint8_t> mixed = {1, 1, 0, 0, 1, 0};
    if (!expect(image_lend_floor(slots, mixed, 16) == 6, "mixed floor == highest non-ram + 1")) return false;

    // Unbacked expert at highest live slot (15) -> floor == live (16, refuses lending).
    std::vector<int32_t> full_slots = {15};
    std::vector<uint8_t> none_ram = {0};
    if (!expect(image_lend_floor(full_slots, none_ram, 16) == 16, "top unbacked slot refuses lending")) return false;

    // Layer-split row range: ignore rows outside [row0, row1).
    if (!expect(image_lend_floor_rows(slots, mixed, 16, 0, 3) == 3, "row range [0, 3) stops at slot 2 + 1"))
        return false;
    if (!expect(image_lend_floor_rows(slots, mixed, 16, 4, 6) == 0, "row range [4, 6) all ram-backed or uncached"))
        return false;
    return true;
}

bool test_pack_and_plan() {
    using strata::core::ArenaBlockPlacement;
    using strata::core::pack_arena_blocks;
    using strata::core::plan_vision_loan_slots;

    // Multi-span packing with 256-byte alignment across split pieces (e.g., iGPU set_max_piece / USM pieces).
    std::vector<std::pair<uint8_t*, uint64_t>> spans = {
        {reinterpret_cast<uint8_t*>(0x100000), 2048},
        {reinterpret_cast<uint8_t*>(0x200000), 4096},
    };
    std::vector<uint64_t> blocks = {1000, 1500, 1200};
    std::vector<ArenaBlockPlacement> placed;
    if (!expect(pack_arena_blocks(spans, blocks, placed), "pack across 2 spans")) return false;
    if (!expect(placed.size() == 3, "placed count")) return false;
    // Block 0 (1000 -> 1024) fits in span 0; block 1 (1500) moves to span 1; block 2 starts at 1536 in span 1.
    if (!expect(placed[0].span_index == 0 && placed[0].offset == 0, "block 0 in span 0")) return false;
    if (!expect(placed[1].span_index == 1 && placed[1].offset == 0, "block 1 in span 1")) return false;
    if (!expect(placed[2].span_index == 1 && placed[2].offset == 1536, "block 2 aligned to 256 in span 1"))
        return false;

    // Insufficient space fails cleanly.
    std::vector<uint64_t> too_big = {5000};
    if (!expect(!pack_arena_blocks(spans, too_big, placed), "oversized single block rejected")) return false;

    // Tail-slot planner: 10 slots of 1024 bytes each, lend_floor = 4 -> at most 6 slots (6144 B) borrowable.
    auto collect_contiguous = [](int64_t first_slot, std::vector<std::pair<uint8_t*, uint64_t>>& out) {
        out.clear();
        if (first_slot < 10) {
            out.emplace_back(reinterpret_cast<uint8_t*>(0x100000 + static_cast<size_t>(first_slot) * 1024),
                             static_cast<uint64_t>(10 - first_slot) * 1024);
        }
    };
    std::vector<std::pair<uint8_t*, uint64_t>> chosen;
    std::vector<uint64_t> need_3kb = {1000, 1000, 900}; // 1024*3 = 3072 -> 3 tail slots (first = 7)
    const int64_t first = plan_vision_loan_slots(10, 4, collect_contiguous, need_3kb, chosen);
    if (!expect(first == 7 && !chosen.empty(), "minimal tail start slot == 7")) return false;

    // Need 7 KiB > 6 KiB borrowable above floor 4 -> must return -1 so caller falls back to CPU.
    std::vector<uint64_t> need_7kb = {3500, 3500};
    const int64_t refused = plan_vision_loan_slots(10, 4, collect_contiguous, need_7kb, chosen);
    if (!expect(refused == -1 && chosen.empty(), "refuse borrowing below lend_floor")) return false;
    return true;
}

bool test_media_cache_and_protocol() {
    using strata::program::EncCommand;
    using strata::program::is_enc_command;
    using strata::program::kSve1Magic;
    using strata::program::MediaBlock;
    using strata::program::MediaCache;
    using strata::program::parse_enc_command;
    using strata::program::read_geni_media_file;

    // Protocol parsing: ENC / ENCM / ENCB / ENCMB.
    if (!expect(is_enc_command("ENCM a.img a.sve") && is_enc_command("ENCMB 1024 256 a.img a.sve") &&
                    !is_enc_command("GENI 1 2 3"),
                "is_enc_command"))
        return false;

    EncCommand cmd;
    std::string err;
    if (!expect(parse_enc_command("ENCMB 2048 512 in1.img out1.sve in2.img out2.sve", cmd, err), "parse ENCMB"))
        return false;
    if (!expect(cmd.retain && cmd.has_budget && cmd.max_tokens == 2048 && cmd.min_tokens == 512 &&
                    cmd.jobs.size() == 2 && cmd.jobs[1].first == "in2.img" && cmd.jobs[1].second == "out2.sve",
                "ENCMB parsed fields"))
        return false;
    if (!expect(!parse_enc_command("ENC odd.img", cmd, err), "odd path count rejected")) return false;

    // LRU eviction and immutable shared_ptr ownership.
    MediaCache cache(size_t(2) * size_t(4) * sizeof(float)); // fits 2 blocks of 4 floats (16 bytes each)
    auto make_blk = [](float base) {
        MediaBlock b;
        b.n_rows = 2;
        b.nx = 2;
        b.ny = 1;
        b.dim = 2;
        b.rows = std::make_shared<std::vector<float>>(std::vector<float>{base, base + 1, base + 2, base + 3});
        return b;
    };
    const std::string h1 = cache.put(make_blk(1.0f));
    const std::string h2 = cache.put(make_blk(10.0f));
    MediaBlock got1;
    if (!expect(cache.get(h1, got1) && (*got1.rows)[0] == 1.0f, "cache hit h1 refreshes LRU")) return false;
    const std::string h3 = cache.put(make_blk(20.0f)); // should evict h2, keep h1 & h3
    MediaBlock tmp;
    if (!expect(!cache.get(h2, tmp) && cache.get(h1, tmp) && cache.get(h3, tmp), "LRU evicted h2, kept h1 & h3"))
        return false;

    // SVM1 manifest & legacy SVE1 reader.
    const auto dir = std::filesystem::temp_directory_path() / "xestrata_vision_loan_test";
    std::filesystem::create_directories(dir);
    const auto svm_path = dir / "manifest.svm";
    {
        std::ofstream f(svm_path, std::ios::binary);
        f << "SVM1\n" << h1 << "\n" << h3 << "\n";
    }
    std::vector<MediaBlock> blocks;
    if (!expect(read_geni_media_file(svm_path.string(), 2, cache, blocks, err), "read SVM1 manifest")) return false;
    if (!expect(blocks.size() == 2 && (*blocks[0].rows)[0] == 1.0f && (*blocks[1].rows)[0] == 20.0f,
                "SVM1 payload matches"))
        return false;

    // Missing handle returns "media cache miss".
    const auto miss_path = dir / "miss.svm";
    {
        std::ofstream f(miss_path, std::ios::binary);
        f << "SVM1\n" << h2 << "\n";
    }
    if (!expect(!read_geni_media_file(miss_path.string(), 2, cache, blocks, err) &&
                    err.find("media cache miss") != std::string::npos,
                "SVM1 missing handle reports media cache miss"))
        return false;

    // Legacy SVE1 file reader.
    const auto sve_path = dir / "legacy.sve";
    {
        std::ofstream f(sve_path, std::ios::binary);
        int32_t hdr[5] = {kSve1Magic, 2, 2, 1, 2};
        float vals[4] = {3.0f, 4.0f, 5.0f, 6.0f};
        f.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
        f.write(reinterpret_cast<const char*>(vals), sizeof(vals));
    }
    if (!expect(read_geni_media_file(sve_path.string(), 2, cache, blocks, err) && blocks.size() == 1 &&
                    (*blocks[0].rows)[0] == 3.0f && blocks[0].nx == 2 && blocks[0].ny == 1,
                "legacy SVE1 reader"))
        return false;

    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    return true;
}

}  // namespace

int main() {
    if (!test_lend_floor()) return 1;
    if (!test_pack_and_plan()) return 1;
    if (!test_media_cache_and_protocol()) return 1;
    std::printf("vision_loan_test OK (%d checks)\n", g_checks);
    return 0;
}
