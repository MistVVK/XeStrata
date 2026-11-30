// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//
// include/strata/core/prefix_cache.hpp - persistent Exact Prefix Cache helpers & OS page-cache-bypass streaming I/O
// (Linux O_DIRECT + POSIX_FADV_DONTNEED fallback; Windows FILE_FLAG_NO_BUFFERING + sequential fallback; 0700/0600
// directory and file security hardening; 128-bit exact-prefix hash index).
//
// Shared by both Qwen3.8-Flash-Next (ConversationDisk, .xsc) and PlainModel (ConversationFolder, .xsp), across both
// --serve and one-shot --prefix-cache restarts.
#pragma once

#include "strata/core/conversation_cache.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::core {

/// Ensure `dir` exists as a real (non-symlink) directory with owner-only permissions (0700 on POSIX).
/// Returns false with `err` if `dir` is a symlink, not a directory, or cannot be created.
bool ensure_secure_cache_dir(const std::filesystem::path& dir, std::string& err);

/// True when XESTRATA_PREFIX_CACHE_BUFFERED=1 forces buffered I/O (still paired with POSIX_FADV_DONTNEED on POSIX).
bool prefix_cache_buffered_forced() noexcept;

/// Resolve persistent prefix cache directory from CLI `--prefix-cache` or `XESTRATA_PREFIX_CACHE_DIR` env fallback.
std::string resolve_prefix_cache_dir(const std::string& cli_dir);

/// 128-bit exact prefix key for fast O(1) candidate lookup (always verified with exact token & image equality).
struct PrefixKey128 {
    uint64_t hi = 0;
    uint64_t lo = 0;
    bool operator==(const PrefixKey128&) const = default;
};

struct PrefixKey128Hash {
    size_t operator()(const PrefixKey128& k) const noexcept {
        return static_cast<size_t>(k.hi ^ (k.lo * 0x9e3779b97f4a7c15ull));
    }
};

/// Compute a 128-bit exact prefix key from `(fingerprint, ids[0..len), imgs_within_len, cvec)`.
PrefixKey128 compute_prefix_key(const std::string& fingerprint, const int32_t* ids, size_t len,
                                const std::vector<ConversationImageKey>& imgs, bool cvec) noexcept;

/// Page-cache-bypass sequential writer using 4 KiB-aligned 4 MiB buffers.
/// Writes to a unique temporary file (mode 0600, O_NOFOLLOW|O_EXCL on POSIX; CREATE_NEW on Windows),
/// supports rewriting the initial header prefix before atomic publish (rename + directory fsync), and
/// cleanly falls back to buffered I/O + POSIX_FADV_DONTNEED if the filesystem rejects O_DIRECT (e.g. tmpfs).
class DirectStreamWriter {
public:
    static constexpr size_t kAlign = 4096u;
    static constexpr size_t kBufBytes = 4u << 20;

    DirectStreamWriter() = default;
    ~DirectStreamWriter();

    DirectStreamWriter(const DirectStreamWriter&) = delete;
    DirectStreamWriter& operator=(const DirectStreamWriter&) = delete;

    /// Open a unique temporary file alongside `final_path` in the same directory.
    bool open(const std::filesystem::path& final_path, std::string& err);

    /// Append `n` bytes to the stream (buffered into 4 KiB-aligned direct writes).
    bool write(const void* data, size_t n, std::string& err);

    /// Total logical bytes written so far.
    uint64_t bytes_written() const noexcept { return total_written_; }

    /// Flush all buffered bytes, optionally overwrite the first `prefix_len` bytes at offset 0 (e.g. final checksummed
    /// header), truncate to exact logical length, fsync, evict any fallback page-cache pages, and atomically publish
    /// to `final_path`.
    bool finish_and_publish(std::string& err, const void* prefix_data = nullptr, size_t prefix_len = 0);

    /// Abort and remove the temporary file.
    void abort() noexcept;

    bool used_direct() const noexcept { return direct_; }

private:
    bool flush_aligned(size_t bytes, std::string& err);
    bool write_raw(const uint8_t* p, size_t n, std::string& err);
    bool leave_direct() noexcept;
    void close_handles() noexcept;

    std::filesystem::path final_path_;
    std::filesystem::path tmp_path_;
    uint8_t* buf_ = nullptr;
    size_t buf_used_ = 0;
    uint64_t total_written_ = 0;
    uint64_t disk_pos_ = 0;
    bool direct_ = false;
    bool open_ = false;
    bool published_ = false;

#if defined(_WIN32)
    void* handle_ = nullptr;
#else
    int fd_ = -1;
    int dirfd_ = -1;
    std::string tmp_leaf_;
    std::string final_leaf_;
#endif
};

/// Page-cache-bypass sequential reader using 4 KiB-aligned 4 MiB buffers.
/// Rejects symlinks/reparse points, non-regular files, and hardlinks (nlink != 1).
/// Uses O_DIRECT on Linux / FILE_FLAG_NO_BUFFERING on Windows with automatic buffered + POSIX_FADV_DONTNEED fallback.
class DirectStreamReader {
public:
    static constexpr size_t kAlign = 4096u;
    static constexpr size_t kBufBytes = 4u << 20;

    DirectStreamReader() = default;
    ~DirectStreamReader();

    DirectStreamReader(const DirectStreamReader&) = delete;
    DirectStreamReader& operator=(const DirectStreamReader&) = delete;

    /// Open `path` securely for page-cache-bypass reading.  When `header_only` is true, allocates a smaller
    /// aligned buffer (64 KiB) suitable for scanning directory headers quickly.
    bool open(const std::filesystem::path& path, std::string& err, bool header_only = false);

    /// Read exactly `n` bytes into `dst`; returns false on EOF or I/O error.
    bool read_exact(void* dst, size_t n, std::string& err);

    /// Logical file size in bytes.
    uint64_t file_size() const noexcept { return file_size_; }

    /// Logical bytes read so far.
    uint64_t bytes_read() const noexcept { return logical_pos_; }

    /// True when the entire file has been consumed.
    bool at_eof() const noexcept { return logical_pos_ >= file_size_; }

    bool used_direct() const noexcept { return direct_; }

    void close() noexcept;

private:
    bool refill(std::string& err);
    bool leave_direct() noexcept;

    uint8_t* buf_ = nullptr;
    size_t buf_cap_ = 0;
    size_t buf_off_ = 0;
    size_t buf_len_ = 0;
    uint64_t file_size_ = 0;
    uint64_t logical_pos_ = 0;
    uint64_t disk_pos_ = 0;
    bool direct_ = false;
    bool open_ = false;

#if defined(_WIN32)
    void* handle_ = nullptr;
#else
    int fd_ = -1;
#endif
};

}  // namespace strata::core
