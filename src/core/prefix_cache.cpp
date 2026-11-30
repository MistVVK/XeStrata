// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//
// src/core/prefix_cache.cpp - persistent Exact Prefix Cache helpers & OS page-cache-bypass streaming I/O.
#include "strata/core/prefix_cache.hpp"

#include "strata/platform/env.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <system_error>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <malloc.h>
#include <process.h>
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace strata::core {
namespace {

namespace fs = std::filesystem;

constexpr uint64_t kFnvOffset = 1469598103934665603ull;
constexpr uint64_t kFnvPrime = 1099511628211ull;

inline uint64_t splitmix64(uint64_t x) noexcept {
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

inline uint8_t* alloc_aligned(size_t align, size_t bytes) noexcept {
#if defined(_WIN32)
    return static_cast<uint8_t*>(_aligned_malloc(bytes, align));
#else
    void* p = nullptr;
    if (::posix_memalign(&p, align, bytes) != 0) return nullptr;
    return static_cast<uint8_t*>(p);
#endif
}

inline void free_aligned(uint8_t* p) noexcept {
    if (p == nullptr) return;
#if defined(_WIN32)
    _aligned_free(p);
#else
    std::free(p);
#endif
}

uint64_t random_tag() noexcept {
    std::random_device rd;
    uint64_t r = (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd());
    r ^= static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count()) * 0x9e3779b97f4a7c15ull;
#if defined(_WIN32)
    r ^= static_cast<uint64_t>(_getpid()) * 0xc2b2ae3d27d4eb4full;
#else
    r ^= static_cast<uint64_t>(::getpid()) * 0xc2b2ae3d27d4eb4full;
#endif
    return splitmix64(r);
}

std::string unique_temp_leaf(const std::string& final_leaf) {
    size_t keep = std::min<size_t>(final_leaf.size(), 48u);
    while (keep > 0 && keep < final_leaf.size() && (static_cast<uint8_t>(final_leaf[keep]) & 0xC0u) == 0x80u) --keep;
    char hex[17];
    std::snprintf(hex, sizeof hex, "%016llx", static_cast<unsigned long long>(random_tag()));
    return "." + final_leaf.substr(0, keep) + "." + hex + ".tmp";
}

#if defined(_WIN32)
std::string win_err_msg(DWORD code) {
    char msg[256] = {};
    const DWORD n = FormatMessageA(FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS, nullptr, code, 0, msg,
                                   sizeof msg, nullptr);
    std::string s(msg, n);
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ' || s.back() == '.')) s.pop_back();
    return s.empty() ? "Windows error " + std::to_string(code) : s;
}
#endif

}  // namespace

bool prefix_cache_buffered_forced() noexcept {
    const char* e = strata::env_get("PREFIX_CACHE_BUFFERED");
    if (e != nullptr && (e[0] == '1' || e[0] == 't' || e[0] == 'T')) return true;
    const char* s = strata::env_get("SESSION_BUFFERED");
    return s != nullptr && (s[0] == '1' || s[0] == 't' || s[0] == 'T');
}

std::string resolve_prefix_cache_dir(const std::string& cli_dir) {
    if (!cli_dir.empty()) return cli_dir;
    const char* e = strata::env_get("PREFIX_CACHE_DIR");
    return (e != nullptr && e[0] != '\0') ? std::string(e) : std::string();
}

bool ensure_secure_cache_dir(const fs::path& dir, std::string& err) {
    if (dir.empty()) {
        err = "prefix cache directory path is empty";
        return false;
    }
    std::error_code ec;
    const fs::file_status st = fs::symlink_status(dir, ec);
    if (ec && ec != std::errc::no_such_file_or_directory) {
        err = "cannot stat " + dir.string() + ": " + ec.message();
        return false;
    }
    if (fs::exists(st)) {
        if (fs::is_symlink(st)) {
            err = dir.string() + " is a symbolic link, not a directory";
            return false;
        }
        if (!fs::is_directory(st)) {
            err = dir.string() + " is not a directory";
            return false;
        }
#if defined(_WIN32)
        const DWORD attrs = GetFileAttributesW(dir.c_str());
        if (attrs == INVALID_FILE_ATTRIBUTES || (attrs & FILE_ATTRIBUTE_REPARSE_POINT) != 0) {
            err = dir.string() + " is a reparse point, not a directory";
            return false;
        }
#else
        struct stat sb {};
        if (::lstat(dir.c_str(), &sb) != 0) {
            err = "cannot lstat " + dir.string() + ": " + std::strerror(errno);
            return false;
        }
        if (!S_ISDIR(sb.st_mode)) {
            err = dir.string() + " is not a directory";
            return false;
        }
        if ((sb.st_mode & 0077) != 0) (void) ::chmod(dir.c_str(), 0700);
#endif
        return true;
    }

    if (!fs::create_directories(dir, ec) || ec) {
        err = "cannot create " + dir.string() + ": " + ec.message();
        return false;
    }
#if !defined(_WIN32)
    if (::chmod(dir.c_str(), 0700) != 0) {
        fs::permissions(dir, fs::perms::owner_all, fs::perm_options::replace, ec);
    }
#endif
    return true;
}

PrefixKey128 compute_prefix_key(const std::string& fingerprint, const int32_t* ids, size_t len,
                                const std::vector<ConversationImageKey>& imgs, bool cvec) noexcept {
    uint64_t h1 = kFnvOffset;
    uint64_t h2 = kFnvOffset ^ 0x9e3779b97f4a7c15ull;
    auto mix_u64 = [&](uint64_t v) noexcept {
        h1 = (h1 ^ v) * kFnvPrime;
        h2 = (h2 ^ splitmix64(v + 0x517cc1b727220a95ull)) * 0x100000001b3ull;
    };
    auto mix_bytes = [&](const void* p, size_t n) noexcept {
        const auto* b = static_cast<const uint8_t*>(p);
        while (n >= 8) {
            uint64_t w = 0;
            std::memcpy(&w, b, 8);
            mix_u64(w);
            b += 8;
            n -= 8;
        }
        if (n > 0) {
            uint64_t w = 0;
            std::memcpy(&w, b, n);
            mix_u64(w ^ (static_cast<uint64_t>(n) << 56));
        }
    };

    mix_u64(fingerprint.size());
    if (!fingerprint.empty()) mix_bytes(fingerprint.data(), fingerprint.size());
    mix_u64(cvec ? 1ull : 0ull);
    mix_u64(len);
    if (ids != nullptr && len > 0) mix_bytes(ids, len * sizeof(int32_t));
    size_t n_img = 0;
    for (const auto& img : imgs) {
        if (img.start >= static_cast<int64_t>(len)) continue;
        mix_u64(static_cast<uint64_t>(img.start));
        mix_u64(img.hash);
        ++n_img;
    }
    mix_u64(n_img);
    return {splitmix64(h1 ^ len), splitmix64(h2 ^ (h1 >> 17))};
}

// ================================ DirectStreamWriter ================================

DirectStreamWriter::~DirectStreamWriter() { abort(); }

void DirectStreamWriter::close_handles() noexcept {
#if defined(_WIN32)
    if (handle_ != nullptr && handle_ != INVALID_HANDLE_VALUE) {
        CloseHandle(static_cast<HANDLE>(handle_));
    }
    handle_ = nullptr;
#else
    if (fd_ >= 0) {
        if (!direct_) (void) ::posix_fadvise(fd_, 0, 0, POSIX_FADV_DONTNEED);
        ::close(fd_);
        fd_ = -1;
    }
    if (dirfd_ >= 0) {
        ::close(dirfd_);
        dirfd_ = -1;
    }
#endif
    open_ = false;
}

void DirectStreamWriter::abort() noexcept {
    const bool need_unlink = open_ && !published_;
#if !defined(_WIN32)
    if (need_unlink && dirfd_ >= 0 && !tmp_leaf_.empty()) {
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
        (void) ::unlinkat(dirfd_, tmp_leaf_.c_str(), 0);
        ::close(dirfd_);
        dirfd_ = -1;
        open_ = false;
    } else {
        close_handles();
    }
#else
    close_handles();
    if (need_unlink && !tmp_path_.empty()) {
        DeleteFileW(tmp_path_.c_str());
    }
#endif
    free_aligned(buf_);
    buf_ = nullptr;
    buf_used_ = 0;
    total_written_ = 0;
    disk_pos_ = 0;
    direct_ = false;
    published_ = false;
}

bool DirectStreamWriter::leave_direct() noexcept {
    if (!direct_) return true;
#if defined(_WIN32)
    return false;
#else
#if defined(O_DIRECT)
    const int fl = ::fcntl(fd_, F_GETFL);
    if (fl < 0 || ::fcntl(fd_, F_SETFL, fl & ~O_DIRECT) != 0) return false;
#endif
    direct_ = false;
    return true;
#endif
}

bool DirectStreamWriter::open(const fs::path& final_path, std::string& err) {
    abort();
    final_path_ = final_path;
    const fs::path parent = final_path.parent_path();
    const std::string leaf = final_path.filename().string();
    if (leaf.empty() || leaf == "." || leaf == "..") {
        err = "invalid cache file path: " + final_path.string();
        return false;
    }
    buf_ = alloc_aligned(kAlign, kBufBytes);
    if (buf_ == nullptr) {
        err = "prefix cache: failed to allocate aligned write buffer";
        return false;
    }
    buf_used_ = 0;
    total_written_ = 0;
    disk_pos_ = 0;
    direct_ = false;
    published_ = false;

#if defined(_WIN32)
    const bool try_dir = !prefix_cache_buffered_forced();
    for (int attempt = 0; attempt < 8; ++attempt) {
        const std::string tleaf = unique_temp_leaf(leaf);
        tmp_path_ = parent.empty() ? fs::path(tleaf) : (parent / tleaf);
        DWORD flags = FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN;
        if (try_dir) flags = FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING | FILE_FLAG_WRITE_THROUGH;
        HANDLE h = CreateFileW(tmp_path_.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, CREATE_NEW, flags, nullptr);
        if (h == INVALID_HANDLE_VALUE && try_dir && GetLastError() != ERROR_FILE_EXISTS &&
            GetLastError() != ERROR_ALREADY_EXISTS) {
            h = CreateFileW(tmp_path_.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, CREATE_NEW,
                            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
            direct_ = false;
        } else if (h != INVALID_HANDLE_VALUE) {
            direct_ = try_dir;
        }
        if (h != INVALID_HANDLE_VALUE) {
            handle_ = h;
            open_ = true;
            return true;
        }
        const DWORD code = GetLastError();
        if (code != ERROR_FILE_EXISTS && code != ERROR_ALREADY_EXISTS) {
            err = "cannot create " + tmp_path_.string() + ": " + win_err_msg(code);
            abort();
            return false;
        }
    }
    err = "cannot create unique temp file for " + final_path.string();
    abort();
    return false;
#else
    const std::string dir_str = parent.empty() ? "." : parent.string();
    dirfd_ = ::open(dir_str.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dirfd_ < 0) {
        err = "cannot open directory " + dir_str + ": " + std::strerror(errno);
        abort();
        return false;
    }
    final_leaf_ = leaf;
    for (int attempt = 0; attempt < 8; ++attempt) {
        tmp_leaf_ = unique_temp_leaf(leaf);
        tmp_path_ = parent.empty() ? fs::path(tmp_leaf_) : (parent / tmp_leaf_);
        fd_ = ::openat(dirfd_, tmp_leaf_.c_str(), O_RDWR | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
        if (fd_ >= 0) break;
        if (errno != EEXIST) {
            err = "cannot create " + tmp_path_.string() + ": " + std::strerror(errno);
            abort();
            return false;
        }
    }
    if (fd_ < 0) {
        err = "cannot create unique temp file for " + final_path.string();
        abort();
        return false;
    }
    open_ = true;
#if defined(O_DIRECT)
    if (!prefix_cache_buffered_forced()) {
        const int fl = ::fcntl(fd_, F_GETFL);
        direct_ = fl >= 0 && ::fcntl(fd_, F_SETFL, fl | O_DIRECT) == 0;
    }
#endif
    return true;
#endif
}

bool DirectStreamWriter::write_raw(const uint8_t* p, size_t n, std::string& err) {
#if defined(_WIN32)
    HANDLE h = static_cast<HANDLE>(handle_);
    while (n > 0) {
        const DWORD chunk = static_cast<DWORD>(std::min<size_t>(n, size_t{1} << 30));
        DWORD written = 0;
        if (!WriteFile(h, p, chunk, &written, nullptr) || written == 0) {
            err = "write failed on " + tmp_path_.string() + ": " + win_err_msg(GetLastError());
            return false;
        }
        p += written;
        n -= written;
        disk_pos_ += written;
    }
    return true;
#else
    const uint64_t start_off = disk_pos_;
    const size_t start_n = n;
    while (n > 0) {
        const ssize_t w = ::write(fd_, p, n);
        if (w < 0 && errno == EINTR) continue;
        if (w < 0 && errno == EINVAL && direct_ && leave_direct()) continue;
        if (w <= 0) {
            err = "write failed on " + tmp_path_.string() + ": " + (w < 0 ? std::strerror(errno) : "short write");
            return false;
        }
        p += w;
        n -= static_cast<size_t>(w);
        disk_pos_ += static_cast<uint64_t>(w);
    }
    if (!direct_ && start_n >= kAlign) {
        (void) ::posix_fadvise(fd_, static_cast<off_t>(start_off), static_cast<off_t>(start_n), POSIX_FADV_DONTNEED);
    }
    return true;
#endif
}

bool DirectStreamWriter::flush_aligned(size_t bytes, std::string& err) {
    if (bytes == 0) return true;
    return write_raw(buf_, bytes, err);
}

bool DirectStreamWriter::write(const void* data, size_t n, std::string& err) {
    if (!open_) {
        err = "prefix cache writer is not open";
        return false;
    }
    const auto* p = static_cast<const uint8_t*>(data);
    while (n > 0) {
        const size_t space = kBufBytes - buf_used_;
        const size_t take = std::min(n, space);
        std::memcpy(buf_ + buf_used_, p, take);
        buf_used_ += take;
        p += take;
        n -= take;
        total_written_ += take;
        if (buf_used_ == kBufBytes) {
            if (!flush_aligned(kBufBytes, err)) return false;
            buf_used_ = 0;
        }
    }
    return true;
}

bool DirectStreamWriter::finish_and_publish(std::string& err, const void* prefix_data, size_t prefix_len) {
    if (!open_) {
        err = "prefix cache writer is not open";
        return false;
    }
    if (prefix_len > total_written_) {
        err = "prefix cache header rewrite exceeds file size";
        return false;
    }

    // 1. Flush any remaining buffered tail (zero-padded to 4 KiB when direct I/O is active).
    if (buf_used_ > 0) {
        size_t write_len = buf_used_;
        if (direct_) {
            const size_t padded = (buf_used_ + kAlign - 1u) & ~(kAlign - 1u);
            if (padded > buf_used_) std::memset(buf_ + buf_used_, 0, padded - buf_used_);
            write_len = padded;
        }
        if (!flush_aligned(write_len, err)) return false;
        buf_used_ = 0;
    }

    // 2. Optional in-place header rewrite at offset 0 while staying 4 KiB-aligned for O_DIRECT / NO_BUFFERING.
    if (prefix_data != nullptr && prefix_len > 0) {
        const size_t aligned_len = (prefix_len + kAlign - 1u) & ~(kAlign - 1u);
        uint8_t* hdr_buf = aligned_len <= kBufBytes ? buf_ : alloc_aligned(kAlign, aligned_len);
        if (hdr_buf == nullptr) {
            err = "prefix cache: failed to allocate aligned header buffer";
            return false;
        }
        struct FreeExtra {
            uint8_t* p;
            bool own;
            ~FreeExtra() { if (own) free_aligned(p); }
        } guard{hdr_buf, hdr_buf != buf_};

        const size_t tail_keep = aligned_len - prefix_len;
        if (tail_keep > 0) {
            // Read existing [0, aligned_len) so bytes [prefix_len, aligned_len) remain byte-for-byte intact.
            std::memset(hdr_buf, 0, aligned_len);
#if defined(_WIN32)
            HANDLE h = static_cast<HANDLE>(handle_);
            LARGE_INTEGER zero{};
            if (!SetFilePointerEx(h, zero, nullptr, FILE_BEGIN)) {
                err = "seek failed on " + tmp_path_.string() + ": " + win_err_msg(GetLastError());
                return false;
            }
            size_t got = 0;
            const size_t want = direct_ ? aligned_len : static_cast<size_t>(std::min<uint64_t>(aligned_len, total_written_));
            while (got < want) {
                DWORD r = 0;
                if (!ReadFile(h, hdr_buf + got, static_cast<DWORD>(want - got), &r, nullptr)) {
                    err = "readback failed on " + tmp_path_.string() + ": " + win_err_msg(GetLastError());
                    return false;
                }
                if (r == 0) break;
                got += r;
            }
#else
            size_t got = 0;
            const size_t want = direct_ ? aligned_len : static_cast<size_t>(std::min<uint64_t>(aligned_len, total_written_));
            while (got < want) {
                const ssize_t r = ::pread(fd_, hdr_buf + got, want - got, static_cast<off_t>(got));
                if (r < 0 && errno == EINTR) continue;
                if (r < 0 && errno == EINVAL && direct_ && leave_direct()) continue;
                if (r < 0) {
                    err = "readback failed on " + tmp_path_.string() + ": " + std::strerror(errno);
                    return false;
                }
                if (r == 0) break;
                got += static_cast<size_t>(r);
            }
#endif
        }
        std::memcpy(hdr_buf, prefix_data, prefix_len);
        const size_t put_len = direct_ ? aligned_len : prefix_len;
#if defined(_WIN32)
        HANDLE h = static_cast<HANDLE>(handle_);
        LARGE_INTEGER zero{};
        if (!SetFilePointerEx(h, zero, nullptr, FILE_BEGIN)) {
            err = "seek failed on " + tmp_path_.string() + ": " + win_err_msg(GetLastError());
            return false;
        }
        size_t done = 0;
        while (done < put_len) {
            DWORD w = 0;
            if (!WriteFile(h, hdr_buf + done, static_cast<DWORD>(put_len - done), &w, nullptr) || w == 0) {
                err = "header rewrite failed on " + tmp_path_.string() + ": " + win_err_msg(GetLastError());
                return false;
            }
            done += w;
        }
#else
        size_t done = 0;
        while (done < put_len) {
            const ssize_t w = ::pwrite(fd_, hdr_buf + done, put_len - done, static_cast<off_t>(done));
            if (w < 0 && errno == EINTR) continue;
            if (w < 0 && errno == EINVAL && direct_ && leave_direct()) continue;
            if (w <= 0) {
                err = "header rewrite failed on " + tmp_path_.string() + ": " +
                      (w < 0 ? std::strerror(errno) : "short write");
                return false;
            }
            done += static_cast<size_t>(w);
        }
#endif
    }

    // 3. Truncate padded tail to exact logical size, flush data, evict fallback cache, and atomically publish.
#if defined(_WIN32)
    HANDLE h = static_cast<HANDLE>(handle_);
    const bool need_unaligned_trunc = direct_ && (total_written_ % kAlign != 0);
    if (!need_unaligned_trunc) {
        LARGE_INTEGER end_pos{};
        end_pos.QuadPart = static_cast<LONGLONG>(total_written_);
        if (!SetFilePointerEx(h, end_pos, nullptr, FILE_BEGIN) || !SetEndOfFile(h) || !FlushFileBuffers(h)) {
            err = "finalize failed on " + tmp_path_.string() + ": " + win_err_msg(GetLastError());
            return false;
        }
        close_handles();
    } else {
        FlushFileBuffers(h);
        close_handles();
        HANDLE ht = CreateFileW(tmp_path_.c_str(), GENERIC_WRITE, 0, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL,
                                nullptr);
        if (ht == INVALID_HANDLE_VALUE) {
            err = "truncate reopen failed on " + tmp_path_.string() + ": " + win_err_msg(GetLastError());
            return false;
        }
        LARGE_INTEGER end_pos{};
        end_pos.QuadPart = static_cast<LONGLONG>(total_written_);
        const bool ok_t = SetFilePointerEx(ht, end_pos, nullptr, FILE_BEGIN) && SetEndOfFile(ht) &&
                          FlushFileBuffers(ht);
        const DWORD code = ok_t ? 0 : GetLastError();
        CloseHandle(ht);
        if (!ok_t) {
            err = "truncate failed on " + tmp_path_.string() + ": " + win_err_msg(code);
            return false;
        }
    }
    if (!MoveFileExW(tmp_path_.c_str(), final_path_.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        err = "atomic publish failed for " + final_path_.string() + ": " + win_err_msg(GetLastError());
        DeleteFileW(tmp_path_.c_str());
        return false;
    }
    published_ = true;
#else
    if (disk_pos_ != total_written_) {
        if (::ftruncate(fd_, static_cast<off_t>(total_written_)) != 0) {
            err = "ftruncate failed on " + tmp_path_.string() + ": " + std::strerror(errno);
            return false;
        }
    }
    if (::fsync(fd_) != 0) {
        err = "fsync failed on " + tmp_path_.string() + ": " + std::strerror(errno);
        return false;
    }
    if (!direct_) (void) ::posix_fadvise(fd_, 0, 0, POSIX_FADV_DONTNEED);
    if (::close(fd_) != 0) {
        fd_ = -1;
        err = "close failed on " + tmp_path_.string() + ": " + std::strerror(errno);
        return false;
    }
    fd_ = -1;
    if (::renameat(dirfd_, tmp_leaf_.c_str(), dirfd_, final_leaf_.c_str()) != 0) {
        err = "rename failed for " + final_path_.string() + ": " + std::strerror(errno);
        (void) ::unlinkat(dirfd_, tmp_leaf_.c_str(), 0);
        ::close(dirfd_);
        dirfd_ = -1;
        open_ = false;
        return false;
    }
    published_ = true;
    (void) ::fsync(dirfd_);   // Best-effort directory durability (some virtual filesystems return EINVAL).
    ::close(dirfd_);
    dirfd_ = -1;
    open_ = false;
#endif
    free_aligned(buf_);
    buf_ = nullptr;
    return true;
}

// ================================ DirectStreamReader ================================

DirectStreamReader::~DirectStreamReader() { close(); }

void DirectStreamReader::close() noexcept {
#if defined(_WIN32)
    if (handle_ != nullptr && handle_ != INVALID_HANDLE_VALUE) {
        CloseHandle(static_cast<HANDLE>(handle_));
    }
    handle_ = nullptr;
#else
    if (fd_ >= 0) {
        if (!direct_) (void) ::posix_fadvise(fd_, 0, 0, POSIX_FADV_DONTNEED);
        ::close(fd_);
        fd_ = -1;
    }
#endif
    free_aligned(buf_);
    buf_ = nullptr;
    buf_cap_ = 0;
    buf_off_ = 0;
    buf_len_ = 0;
    file_size_ = 0;
    logical_pos_ = 0;
    disk_pos_ = 0;
    direct_ = false;
    open_ = false;
}

bool DirectStreamReader::leave_direct() noexcept {
    if (!direct_) return true;
#if defined(_WIN32)
    return false;
#else
#if defined(O_DIRECT)
    const int fl = ::fcntl(fd_, F_GETFL);
    if (fl < 0 || ::fcntl(fd_, F_SETFL, fl & ~O_DIRECT) != 0) return false;
#endif
    direct_ = false;
    return true;
#endif
}

bool DirectStreamReader::open(const fs::path& path, std::string& err, bool header_only) {
    close();
    buf_cap_ = header_only ? (64u << 10) : kBufBytes;
    buf_ = alloc_aligned(kAlign, buf_cap_);
    if (buf_ == nullptr) {
        err = "prefix cache: failed to allocate aligned read buffer";
        return false;
    }

#if defined(_WIN32)
    const bool try_dir = !prefix_cache_buffered_forced();
    DWORD flags = FILE_FLAG_OPEN_REPARSE_POINT | (try_dir ? FILE_FLAG_NO_BUFFERING : FILE_FLAG_SEQUENTIAL_SCAN);
    HANDLE h = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, flags, nullptr);
    if (h == INVALID_HANDLE_VALUE && try_dir) {
        h = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                        FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        direct_ = false;
    } else if (h != INVALID_HANDLE_VALUE) {
        direct_ = try_dir;
    }
    if (h == INVALID_HANDLE_VALUE) {
        err = "cannot open " + path.string() + ": " + win_err_msg(GetLastError());
        close();
        return false;
    }
    BY_HANDLE_FILE_INFORMATION info{};
    if (!GetFileInformationByHandle(h, &info)) {
        err = "cannot stat " + path.string() + ": " + win_err_msg(GetLastError());
        CloseHandle(h);
        close();
        return false;
    }
    if ((info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) != 0 ||
        (info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0 || GetFileType(h) != FILE_TYPE_DISK ||
        info.nNumberOfLinks != 1) {
        err = path.string() + " is not a regular single-link file";
        CloseHandle(h);
        close();
        return false;
    }
    file_size_ = (static_cast<uint64_t>(info.nFileSizeHigh) << 32) | static_cast<uint64_t>(info.nFileSizeLow);
    handle_ = h;
    open_ = true;
    return true;
#else
    fd_ = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
    if (fd_ < 0) {
        err = "cannot open " + path.string() + ": " +
              (errno == ELOOP ? "symbolic link refused" : std::strerror(errno));
        close();
        return false;
    }
    struct stat sb {};
    if (::fstat(fd_, &sb) != 0) {
        err = "cannot stat " + path.string() + ": " + std::strerror(errno);
        close();
        return false;
    }
    if (!S_ISREG(sb.st_mode) || sb.st_nlink != 1) {
        err = path.string() + " is not a regular single-link file";
        close();
        return false;
    }
    const int fl = ::fcntl(fd_, F_GETFL);
    if (fl >= 0) (void) ::fcntl(fd_, F_SETFL, fl & ~O_NONBLOCK);
    file_size_ = static_cast<uint64_t>(sb.st_size);
    open_ = true;
#if defined(O_DIRECT)
    if (!prefix_cache_buffered_forced()) {
        const int fl2 = ::fcntl(fd_, F_GETFL);
        direct_ = fl2 >= 0 && ::fcntl(fd_, F_SETFL, fl2 | O_DIRECT) == 0;
    }
#endif
    return true;
#endif
}

bool DirectStreamReader::refill(std::string& err) {
    buf_off_ = 0;
    buf_len_ = 0;
    if (logical_pos_ >= file_size_) return false;
#if defined(_WIN32)
    HANDLE h = static_cast<HANDLE>(handle_);
    DWORD r = 0;
    if (!ReadFile(h, buf_, static_cast<DWORD>(buf_cap_), &r, nullptr)) {
        err = "read failed: " + win_err_msg(GetLastError());
        return false;
    }
    if (r == 0) return false;
    const uint64_t rem = file_size_ - disk_pos_;
    buf_len_ = static_cast<size_t>(std::min<uint64_t>(r, rem));
    disk_pos_ += buf_len_;
    return true;
#else
    const uint64_t prev_off = disk_pos_;
    for (;;) {
        const ssize_t r = ::read(fd_, buf_, buf_cap_);
        if (r < 0 && errno == EINTR) continue;
        if (r < 0 && errno == EINVAL && direct_ && leave_direct()) continue;
        if (r < 0) {
            err = std::string("read failed: ") + std::strerror(errno);
            return false;
        }
        if (r == 0) return false;
        const uint64_t rem = file_size_ - disk_pos_;
        buf_len_ = static_cast<size_t>(std::min<uint64_t>(static_cast<uint64_t>(r), rem));
        disk_pos_ += buf_len_;
        if (!direct_ && buf_len_ >= kAlign) {
            (void) ::posix_fadvise(fd_, static_cast<off_t>(prev_off), static_cast<off_t>(buf_len_),
                                   POSIX_FADV_DONTNEED);
        }
        return true;
    }
#endif
}

bool DirectStreamReader::read_exact(void* dst, size_t n, std::string& err) {
    if (!open_) {
        err = "prefix cache reader is not open";
        return false;
    }
    auto* out = static_cast<uint8_t*>(dst);
    while (n > 0) {
        if (buf_off_ == buf_len_) {
            if (!refill(err)) {
                if (err.empty()) err = "unexpected end of file";
                return false;
            }
        }
        const size_t avail = buf_len_ - buf_off_;
        const size_t take = std::min(n, avail);
        std::memcpy(out, buf_ + buf_off_, take);
        buf_off_ += take;
        logical_pos_ += take;
        out += take;
        n -= take;
    }
    return true;
}

}  // namespace strata::core
