// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include "strata/core/conversation_disk.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <filesystem>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace strata::core;

namespace {

int g_checks = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) throw std::runtime_error(msg);
}

SavedConversation make_image(std::vector<int32_t> ids, size_t cp_tokens = 0, size_t gdn_bytes = 4096) {
    SavedConversation img;
    img.geometry.fill(1);
    img.live.ids = ids;
    img.live.gdn.assign(gdn_bytes, 0x3cu);
    img.live.ple.assign(64, 0x11u);
    img.live.tails.assign(32, 0x22u);
    img.live.dead.assign(16, 0x33u);
    img.live.block_pos.assign(16, 0x44u);
    if (cp_tokens > 0 && cp_tokens <= ids.size()) {
        ConversationCheckpoint cp;
        cp.ids.assign(ids.begin(), ids.begin() + (std::ptrdiff_t) cp_tokens);
        cp.gdn.assign(gdn_bytes / 2, 0x5au);
        cp.ple.assign(32, 0x66u);
        cp.tails.assign(16, 0x77u);
        cp.dead.assign(8, 0x88u);
        cp.block_pos.assign(8, 0x99u);
        cp.used = 1;
        img.checkpoints.push_back(std::move(cp));
    }
    ConversationKv kv;
    kv.format = 1;
    kv.cells = (int64_t) ids.size();
    kv.heads = 2;
    kv.head_dim = 64;
    kv.page_size = 16;
    kv.k.resize(2048, 0xaau);
    kv.v.resize(2048, 0xbbu);
    img.kv.push_back(std::move(kv));
    return img;
}

fs::path temp_dir(const char* suffix) {
    const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
    fs::path p = fs::temp_directory_path() / ("xestrata_conv_disk_test_" + std::string(suffix) + "_" +
                                              std::to_string((long long) now));
    fs::remove_all(p);
    return p;
}

}  // namespace

int main() {
    try {
        // 1. Queue cap arithmetic (including overflow boundary).
        check(conversation_queue_takes(0, 0, 0), "queue_takes: zero fits zero");
        check(!conversation_queue_takes(0, 1, 0), "queue_takes: 1 exceeds 0");
        check(conversation_queue_takes(100, 50, 150), "queue_takes: exact cap fits");
        check(!conversation_queue_takes(100, 51, 150), "queue_takes: over cap refused");
        check(!conversation_queue_takes(UINT64_MAX - 10, 20, UINT64_MAX), "queue_takes: overflow-safe");

        // 2. Async enqueue + flush + reload roundtrip (uncompressed and compressed when available).
        for (bool compress : {false, true}) {
            if (compress && !conversation_disk_can_compress()) continue;
            const fs::path dir = temp_dir(compress ? "async_z" : "async");
            {
                ConversationDisk disk;
                std::atomic<int> done_calls{0};
                ConversationDiskOptions opt;
                opt.dir = dir;
                opt.fingerprint = "test-fp-async";
                opt.budget = 64u << 20;
                opt.queue_budget = 16u << 20;
                opt.compress = compress;
                opt.on_async_done = [&](size_t, const std::string&, size_t written, double, size_t, size_t,
                                        const std::string& err) {
                    if (err.empty() && written > 0) done_calls.fetch_add(1, std::memory_order_relaxed);
                };
                std::string err;
                check(disk.open(std::move(opt), err), "async: open");
                auto img = make_image({10, 20, 30, 40, 50, 60}, 4);
                const std::vector<uint8_t> expected_gdn = img.live.gdn;
                check(disk.enqueue(std::move(img), "evicted", err), "async: enqueue");
                disk.flush();
                check(disk.queued_bytes() == 0, "async: queued_bytes zero after flush");
                check(done_calls.load() == 1, "async: on_async_done called once");
                check(disk.size() == 1, "async: one entry indexed");
                const std::vector<int32_t> q{10, 20, 30, 40, 50, 60, 70};
                const auto m = disk.best(q, {}, true);
                check(m.tokens == 6 && m.live && !m.queued && !m.path.empty(), "async: best matches flushed file");
                SavedConversation loaded;
                check(disk.load(m, loaded, err), "async: load(Match)");
                check(loaded.live.ids == std::vector<int32_t>({10, 20, 30, 40, 50, 60}), "async: ids match");
                check(loaded.live.gdn == expected_gdn, "async: gdn bytes match");
                disk.touch(m);
                check(disk.origin(m) != nullptr, "async: origin(Match) valid");
                const auto st = disk.stats();
                check(st.written == 1 && st.failed == 0 && st.queued == 1, "async: stats match");
            }
            fs::remove_all(dir);
        }

        // 3. Zero-I/O pending queue hit & supersede drop while writer is blocked on an earlier job.
        {
            const fs::path dir = temp_dir("pending");
            std::mutex gate_mu;
            std::condition_variable gate_cv;
            bool in_hook = false;
            bool release = false;
            {
                ConversationDisk disk;
                ConversationDiskOptions opt;
                opt.dir = dir;
                opt.fingerprint = "test-fp-pending";
                opt.budget = 64u << 20;
                opt.queue_budget = 16u << 20;
                opt.before_async_write = [&] {
                    std::unique_lock<std::mutex> lk(gate_mu);
                    in_hook = true;
                    gate_cv.notify_all();
                    gate_cv.wait(lk, [&] { return release; });
                };
                std::string err;
                check(disk.open(std::move(opt), err), "pending: open");

                // Job 1 enters writer_loop and blocks at before_async_write.
                check(disk.enqueue(make_image({1, 2, 3, 4}, 2), "evicted", err), "pending: enqueue job 1");
                {
                    std::unique_lock<std::mutex> lk(gate_mu);
                    gate_cv.wait(lk, [&] { return in_hook; });
                }

                // Job 2 sits in queue_ and is reclaimed directly with 0 extra allocation (load_bytes == 0).
                check(disk.enqueue(make_image({100, 101, 102, 103, 104}, 3), "evicted", err),
                      "pending: enqueue job 2");
                const std::vector<int32_t> q2{100, 101, 102, 103, 104, 105};
                const auto m2 = disk.best(q2, {}, true);
                check(m2.queued && m2.tokens == 5 && m2.live, "pending: best finds queued job 2");
                check(disk.load_bytes(m2) == 0, "pending: queued job load_bytes is 0");
                SavedConversation reclaimed;
                check(disk.load(m2, reclaimed, err), "pending: zero-IO reclaim succeeds while writer blocked");
                check(reclaimed.live.ids.size() == 5, "pending: reclaimed ids intact");
                check(disk.origin(m2) == nullptr, "pending: reclaimed RAM entry has null disk origin");

                // Supersede drop inside pending queue: turn A (cp=4, live=6) then turn B (cp=4, live=8).
                check(disk.enqueue(make_image({200, 201, 202, 203, 204, 205}, 4), "evicted", err),
                      "pending: enqueue turn A");
                const uint64_t q_after_a = disk.queued_bytes();
                check(disk.enqueue(make_image({200, 201, 202, 203, 204, 205, 206, 207}, 4), "evicted", err),
                      "pending: enqueue turn B supersedes A");
                check(disk.queued_bytes() <= q_after_a + 1024, "pending: superseded turn A dropped from queue");

                {
                    std::lock_guard<std::mutex> lk(gate_mu);
                    release = true;
                }
                gate_cv.notify_all();
                disk.flush();
                // Job 1 + Turn B = 2 files written (Job 2 was reclaimed; Turn A was superseded in queue).
                check(disk.size() == 2, "pending: exactly 2 files persisted (job 1 + turn B)");
                check(disk.queued_bytes() == 0, "pending: queue drained");
            }
            fs::remove_all(dir);
        }

        // 4. min_tokens filter, queue_budget refusal (image untouched), and queue_budget == 0 sync fallback.
        {
            const fs::path dir = temp_dir("limits");
            {
                ConversationDisk disk;
                ConversationDiskOptions opt;
                opt.dir = dir;
                opt.fingerprint = "test-fp-limits";
                opt.budget = 64u << 20;
                opt.queue_budget = 1024;  // smaller than a single image
                opt.min_tokens = 10;
                std::string err;
                check(disk.open(std::move(opt), err), "limits: open");

                check(!disk.can_enqueue(256, 4), "limits: can_enqueue rejects short");
                check(!disk.enqueue(make_image({1, 2, 3, 4}), "evicted", err), "limits: short conversation skipped");
                check(disk.stats().skipped_short == 1, "limits: skipped_short incremented");

                auto big_img = make_image({1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11});
                check(!disk.can_enqueue(big_img.bytes(), 11), "limits: can_enqueue rejects over queue_budget");
                check(!disk.enqueue(std::move(big_img), "evicted", err), "limits: over queue_budget refused");
                check(disk.stats().refused_queue == 1, "limits: refused_queue incremented");
                check(disk.enqueue(make_image({1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}), "exit", err,
                                   /*flush_if_full=*/true),
                      "limits: flush_if_full persists even when image exceeds queue_budget");
                check(disk.size() == 1, "limits: flush_if_full wrote entry");
            }
            {
                ConversationDisk sync_disk;
                ConversationDiskOptions opt;
                opt.dir = dir;
                opt.fingerprint = "test-fp-sync";
                opt.budget = 64u << 20;
                opt.queue_budget = 0;  // synchronous fallback
                std::string err;
                check(sync_disk.open(std::move(opt), err), "sync: open");
                check(sync_disk.enqueue(make_image({5, 6, 7, 8, 9}, 3), "evicted", err), "sync: enqueue writes sync");
                check(sync_disk.size() == 1 && sync_disk.queued_bytes() == 0, "sync: persisted synchronously");
            }
            fs::remove_all(dir);
        }

        std::printf("conversation_disk_test: %d checks passed\n", g_checks);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "conversation_disk_test FAILED: %s\n", e.what());
        return 1;
    }
}
