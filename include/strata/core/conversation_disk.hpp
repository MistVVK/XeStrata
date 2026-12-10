// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// --serve's parked conversations on disk (--conversation-save): a conversation leaving the RAM cache, and every
// one held at QUIT, is written to a folder and survives a restart.  Host only; the device restore stays
// conversation_snapshot_restore's.  A file is a computation cache, never the chat's record: any file that does not
// match (another model or engine, a damaged one) is ignored or deleted, and the prompt is read the ordinary way.
#pragma once

#include "strata/core/conversation_cache.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace strata::core {

// Whether this build has c-blosc2 (CMake found libblosc2): needed to write compressed files and to read them.
bool conversation_disk_can_compress();

// What a saved conversation's state depends on beyond the geometry: canonical path, size and modification time of
// a file, or of every regular file directly in a folder.  "-" when the path is empty, "?" when it cannot be read.
std::string conversation_file_identity(const std::string& path);

// The coding of a compressed part of these files, for the other models' engine's (plain_generate.cpp) as well:
// the `n` bytes at `src` as chunks of ConversationBuffer::segment_bytes, each its compressed size (8 bytes) and one
// c-blosc2 chunk (ZSTD at level 1 after a byte shuffle by `typesize`: 1, 2 or 4).  False without c-blosc2.
bool conversation_compress(const void* src, size_t n, int typesize, std::vector<uint8_t>& out,
                           bool background = false);
// The reverse: the `stored` bytes at `src` into the `n` bytes at `dst`; false when they are not such chunks.
bool conversation_decompress(const uint8_t* src, size_t stored, void* dst, size_t n);

// The other models' engine (plain_generate.cpp) keeps its conversations in a folder too, in its own format under its
// own extension; the folder's age limit and budget count both engines' files.
inline constexpr const char* kConversationPlainExtension = ".xsp";

// Deletes the conversation files in `dir` (either engine's) last written or restored more than `max_age` ago (0: no
// limit), then the oldest while the rest exceed `budget` bytes.  `removed` is told each deleted path; `left` gets the
// bytes kept.  Returns how many were deleted.
size_t conversation_folder_expire(const std::filesystem::path& dir, std::chrono::seconds max_age, size_t budget,
                                  size_t& left, const std::function<void(const std::filesystem::path&)>& removed);

// Whether a file of `bytes` fits on the disk of `dir` with `min_free` bytes still free after it (0: no check);
// `error` says why not.
bool conversation_folder_room(const std::filesystem::path& dir, uint64_t bytes, uint64_t min_free, std::string& error);

// Whether an async disk-write queue with `queued` bytes in flight can accept an image of `bytes` under `cap`.
inline bool conversation_queue_takes(uint64_t queued, uint64_t bytes, uint64_t cap) {
    return bytes <= cap && queued <= cap - bytes;
}

struct ConversationDiskOptions {
    std::filesystem::path dir;
    std::string fingerprint;       // the model, engine and settings the files must have been written with
    size_t budget = 0;             // bytes of conversation files the folder may hold (both engines')
    uint64_t min_free = 0;         // disk space a file must leave free (--session-min-free-mib; 0: no check)
    std::chrono::seconds max_age{0};  // since the file was last written or restored
    size_t checkpoints = 2;        // checkpoints written per conversation: deepest, chain root, then newest use
    bool compress = false;         // the floating-point parts through c-blosc2 (needs conversation_disk_can_compress)
    size_t stage_parts = 0;        // a layer split's later GPUs: each state is followed by theirs (the fingerprint
                                   // names the split, so a file is read only by an engine split the same way)
    size_t queue_budget = size_t{4096} << 20;  // RAM cap for async queued/in-flight writes (0: synchronous fallback)
    int64_t min_tokens = 0;        // skip saving conversations shorter than this many tokens (0: no floor)
    std::function<void()> before_async_write;  // optional hook run on writer thread before serializing (e.g. park join)
    std::function<void(size_t tokens, const std::string& why, size_t written, double ms, size_t files,
                       size_t folder_bytes, const std::string& error)> on_async_done;
};

struct ConversationDiskOrigin {
    std::filesystem::path path;
    std::filesystem::file_time_type modified;
};

class ConversationDisk {
public:
    struct Match {
        size_t index = 0;
        int64_t tokens = 0;
        bool live = false;
        std::filesystem::path path;
        bool queued = false;
        uint64_t job_id = 0;
    };
    struct Stats {
        size_t written = 0, failed = 0;
        size_t refused_budget = 0, refused_volume = 0, refused_queue = 0, skipped_short = 0;
        size_t queued = 0;
        uint64_t queued_bytes = 0;
    };

    ConversationDisk() = default;
    ~ConversationDisk();
    ConversationDisk(const ConversationDisk&) = delete;
    ConversationDisk& operator=(const ConversationDisk&) = delete;

    bool enabled() const { return enabled_.load(std::memory_order_acquire); }
    /// Whether the most recent load/save used OS page-cache-bypass direct I/O (O_DIRECT / FILE_FLAG_NO_BUFFERING).
    bool last_io_direct() const { return last_io_direct_.load(std::memory_order_acquire); }
    // Creates the folder (0700), removes stale .tmp files, expires old files and indexes the usable ones.
    bool open(ConversationDiskOptions options, std::string& error);
    void close();
    size_t size() const;
    size_t folder_bytes() const;
    uint64_t queued_bytes() const;
    Stats stats() const;

    // Pre-checks budget, min_tokens, queue cap, and disk free floor before capturing or queuing an image.
    bool can_enqueue(size_t est_bytes, int64_t tokens, std::string* why = nullptr) const;
    // Queues `image` for background disk persistence (or saves synchronously when queue_budget == 0).
    // Drops superseded pending queue entries before writing.  When `flush_if_full` is true (e.g. at QUIT), drains
    // pending writes if the queue is full (falling back to synchronous save if a single image exceeds queue_budget).
    bool enqueue(SavedConversation&& image, const char* why, std::string& error, bool flush_if_full = false);
    // Waits until all queued/in-flight writes finish and their host memory is released.
    void flush();

    template<class Token>
    Match best(const std::vector<Token>& prompt, const std::vector<ConversationImageKey>& images, bool cvec,
               uint64_t loop_tag = 0) const {
        std::lock_guard<std::mutex> lk(mu_);
        Match best;
        // ties prefer the most recently written or restored file, then newer queued entries
        for (size_t i = entries_.size(); i-- > 0;) {
            const auto& e = entries_[i];
            if (e.cvec != cvec || e.loop_tag != loop_tag) continue;
            const int64_t n = conversation_prefix(e.live, prompt, images);
            if (n > best.tokens) best = {i, n, true, e.path, false, 0};
            for (const auto& c : e.checkpoints) {
                const int64_t k = conversation_prefix(c, prompt, images);
                if (k > best.tokens) best = {i, k, false, e.path, false, 0};
            }
        }
        auto scan_meta = [&](const PendingMeta& m) {
            if (m.cvec != cvec || m.loop_tag != loop_tag) return;
            const int64_t n = conversation_prefix(m.live, prompt, images);
            if (n > best.tokens || (n > 0 && n == best.tokens)) best = {0, n, true, {}, true, m.job_id};
            for (const auto& c : m.checkpoints) {
                const int64_t k = conversation_prefix(c, prompt, images);
                if (k > best.tokens || (k > 0 && k == best.tokens)) best = {0, k, false, {}, true, m.job_id};
            }
        };
        if (in_flight_.has_value()) scan_meta(*in_flight_);
        for (const auto& job : queue_) scan_meta(job.meta);
        return best;
    }
    // The payload bytes a load allocates (for the RAM admission before it).
    size_t load_bytes(size_t index) const;
    size_t load_bytes(const Match& m) const;
    // Reads and checks the whole file.  A file that fails is deleted (false, error says why); the device is untouched.
    bool load(size_t index, SavedConversation& image, std::string& error);
    // Race-free load by Match: takes pending queued image directly from RAM with 0 disk I/O, or waits for an
    // in-flight write of the same job and loads it by path.
    bool load(const Match& m, SavedConversation& image, std::string& error);
    // The file was used: its age starts again, and it becomes the most recent.
    void touch(size_t index);
    void touch(const Match& m);
    // Only remove the managed file that supplied the failed session, not unrelated cached conversations.
    std::shared_ptr<const ConversationDiskOrigin> origin(size_t index) const;
    std::shared_ptr<const ConversationDiskOrigin> origin(const Match& m) const;
    void discard_bad(const std::shared_ptr<const ConversationDiskOrigin>& origin);
    // Writes `image` (its checkpoints cut to the configured count), then deletes the files it supersedes and the
    // oldest ones over the budget.  A conversation whose uncompressed size exceeds the budget, or that would leave
    // the disk less than min_free, is not written.
    // `written`: file bytes.
    bool save(const SavedConversation& image, size_t& written, std::string& error);
    // Deletes files older than max_age, then the oldest while the folder is over its budget.  Returns how many.
    size_t expire();

private:
    struct Entry {
        std::filesystem::path path;
        ConversationCheckpoint live;              // ids and image keys only
        std::vector<ConversationCheckpoint> checkpoints;
        bool cvec = true;
        uint64_t loop_tag = 0;
        size_t payload = 0;
    };
    struct PendingMeta {
        uint64_t job_id = 0;
        ConversationCheckpoint live;
        std::vector<ConversationCheckpoint> checkpoints;
        bool cvec = true;
        uint64_t loop_tag = 0;
        size_t bytes = 0;
    };
    struct PendingJob {
        PendingMeta meta;
        SavedConversation image;
        std::string why;
    };
    bool save_impl(const SavedConversation& image, bool background, size_t& written,
                   std::filesystem::path* published_path, std::string& error);
    bool load_path_unlocked(const std::filesystem::path& path, SavedConversation& image, std::string& error);
    void touch_path_locked(const std::filesystem::path& path);
    std::shared_ptr<const ConversationDiskOrigin> origin_path_locked(const std::filesystem::path& path) const;
    bool remove_file_locked(const std::filesystem::path& path);
    size_t expire_locked();
    void writer_loop();
    static PendingMeta make_meta(uint64_t job_id, const SavedConversation& image, size_t max_checkpoints, size_t bytes);

    mutable std::mutex mu_;
    mutable std::condition_variable cv_;
    std::atomic<bool> enabled_{false};
    std::atomic<bool> last_io_direct_{false};
    ConversationDiskOptions options_;
    std::vector<Entry> entries_;   // least recently used first (protected by mu_)
    size_t folder_bytes_ = 0;      // protected by mu_
    std::deque<PendingJob> queue_; // protected by mu_
    std::optional<PendingMeta> in_flight_;
    std::deque<std::pair<uint64_t, std::filesystem::path>> finished_paths_;
    uint64_t next_job_id_ = 1;
    uint64_t queued_bytes_ = 0;
    Stats stats_;
    bool stop_ = false;
    std::thread writer_;
};

} // namespace strata::core
