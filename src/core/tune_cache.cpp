// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include "strata/core/tune_cache.hpp"

#include "strata/core/device.hpp"
#include "strata/core/prefix_cache.hpp"
#include "strata/core/runtime.hpp"
#include "strata/kernels/matrix_report.hpp"
#include "strata/platform/downgrade.hpp"
#include "strata/platform/env.hpp"
#include "strata/platform/replace.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>

#if STRATA_TUNE_ONEDNN
#include <oneapi/dnnl/dnnl.h>
#endif

#if defined(_WIN32)
#include <tlhelp32.h>
#else
#include <dlfcn.h>
#include <fcntl.h>
#include <link.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace strata::core {
namespace {
namespace fs = std::filesystem;
constexpr int kFormatVersion = 1;
constexpr std::string_view kHeader = "XESTRATA-TUNE-CACHE 1\nENV ";
constexpr size_t kMaxLine = 4096, kMaxFile = 4 << 20;
using Entries = std::map<std::string, std::string, std::less<>>;

uint64_t fnv(std::string_view bytes) {
    uint64_t h = 14695981039346656037ull;
    for (const unsigned char c : bytes) h = (h ^ c) * 1099511628211ull;
    return h;
}

std::string hex64(uint64_t n) {
    char buf[16];
    auto [end, ec] = std::to_chars(buf, buf + sizeof buf, n, 16);
    return std::string((size_t) (buf + sizeof buf - end), '0') + std::string(buf, end);
}

std::string escape(std::string_view s) {
    constexpr char digits[] = "0123456789abcdef";
    std::string r;
    for (const unsigned char c : s) {
        if (c <= ' ' || c >= 127 || c == '%' || c == ';' || c == '=') {
            r += '%';
            r += digits[c >> 4];
            r += digits[c & 15];
        } else r += (char) c;
    }
    return r;
}

struct CacheDirCandidate {
    fs::path path;
    bool is_tmp = false;
};

std::vector<CacheDirCandidate> cache_dir_candidates() {
    if (const char* p = env_get("TUNE_CACHE_DIR"); p && *p) {
        return {{fs::path(std::u8string(p, p + std::strlen(p))), false}};
    }
    if (const char* p = env_get("CACHE_DIR"); p && *p) {
        return {{fs::path(std::u8string(p, p + std::strlen(p))) / "tune", false}};
    }
    std::vector<CacheDirCandidate> out;
#if defined(_WIN32)
    if (const char* p = std::getenv("LOCALAPPDATA"); p && *p) {
        out.push_back({fs::path(p) / "xestrata/cache/tune", false});
    } else if (const char* p = std::getenv("USERPROFILE"); p && *p) {
        out.push_back({fs::path(p) / ".cache/xestrata/tune", false});
    }
    std::error_code ec;
    const fs::path tmp = fs::temp_directory_path(ec);
    if (!ec && !tmp.empty()) {
        const fs::path fb = tmp / "xestrata/cache/tune";
        if (out.empty() || out.back().path != fb) out.push_back({fb, true});
    }
#else
    if (const char* p = std::getenv("XDG_CACHE_HOME"); p && *p) {
        out.push_back({fs::path(p) / "xestrata/tune", false});
    } else if (const char* p = std::getenv("HOME"); p && *p) {
        out.push_back({fs::path(p) / ".cache/xestrata/tune", false});
    }
    std::error_code ec;
    fs::path tmp = fs::temp_directory_path(ec);
    if (ec || tmp.empty()) tmp = "/tmp";
    // Private per-UID fallback when $HOME/.cache is read-only or root-owned (e.g. inside containers).
    const fs::path fb = tmp / ("xestrata-" + std::to_string(geteuid())) / "cache/tune";
    if (out.empty() || out.back().path != fb) out.push_back({fb, true});
#endif
    return out;
}

// Observe the loaded modules, not the first file a new library search would find. Installations can have several
// copies of a library; the binary stamp also covers builds with an identical reported version (e.g. backports).
struct Module {
    fs::path path;
#if defined(_WIN32)
    HMODULE handle;
#endif
};
std::vector<Module> modules() {
    std::vector<Module> out;
#if defined(_WIN32)
    const HANDLE snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPMODULE, GetCurrentProcessId());
    if (snapshot == INVALID_HANDLE_VALUE) throw std::runtime_error("module snapshot");
    MODULEENTRY32W entry{};
    entry.dwSize = sizeof entry;
    try {
        if (Module32FirstW(snapshot, &entry)) {
            do { out.push_back({entry.szExePath, entry.hModule}); } while (Module32NextW(snapshot, &entry));
        }
    } catch (...) {
        CloseHandle(snapshot);
        throw;
    }
    CloseHandle(snapshot);
#else
    struct Iteration { std::vector<Module>& out; bool failed = false; } iter{out};
    dl_iterate_phdr([](dl_phdr_info* info, size_t, void* ptr) {
        auto& data = *static_cast<Iteration*>(ptr);
        try { if (*info->dlpi_name) data.out.push_back({info->dlpi_name}); }
        catch (...) { data.failed = true; return 1; }
        return 0;
    }, &iter);
    if (iter.failed) throw std::runtime_error("module snapshot");
#endif
    return out;
}

std::string binary_version(const Module& m, std::string_view group) {
#if defined(_WIN32)
    auto symbol = [&](const char* name) { return reinterpret_cast<void*>(GetProcAddress(m.handle, name)); };
#else
    void* lib = dlopen(m.path.c_str(), RTLD_LAZY | RTLD_NOLOAD);
    const std::unique_ptr<void, decltype(&dlclose)> lease(lib, dlclose);
    auto symbol = [&](const char* name) { return lib ? dlsym(lib, name) : nullptr; };
#endif
    std::string out;
    if (group == "cuda" || group == "hip") {
        auto version = reinterpret_cast<int(*)(int*)>(symbol(group == "cuda" ? "cudaRuntimeGetVersion" : "hipRuntimeGetVersion"));
        int value = 0;
        if (version && version(&value) == 0) out = std::to_string(value);
    } else if (group == "cublas") {
        // The property API reports the loaded cuBLAS version without creating a handle or allocating workspace.
        auto property = reinterpret_cast<int(*)(int, int*)>(symbol("cublasGetProperty"));
        int a = 0, b = 0, c = 0;
        if (property && !property(0, &a) && !property(1, &b) && !property(2, &c)) out = tune_fields({a, b, c});
    } else if (group == "rocblas") {
        auto version = reinterpret_cast<int(*)(char*, size_t)>(symbol("rocblas_get_version_string"));
        char buf[128]{};
        if (version && version(buf, sizeof buf - 1) == 0) out = buf;
    } else if (group == "cudnn") {
        if (auto version = reinterpret_cast<size_t(*)()>(symbol("cudnnGetVersion"))) out = std::to_string(version());
    }
    return out;
}

std::string library_key() {
    constexpr std::pair<std::string_view, std::string_view> groups[] = {
        {"mkl", "onemkl"}, {"onemath", "onemath"}, {"dnnl", "onednn"}, {"cudart", "cuda"},
        {"cublas", "cublas"}, {"amdhip64", "hip"}, {"rocblas", "rocblas"}, {"cudnn", "cudnn"},
        {"aotriton", "aotriton"}, {"hip_kitchen", "hip_kitchen"}, {"hipblaslt", "hipblaslt"},
    };
    std::map<std::string_view, std::vector<std::string>> found;
    for (const auto& [prefix, group] : groups) { (void) prefix; found[group]; }
    for (const Module& m : modules()) {
        const std::string name = m.path.filename().string();
        std::string_view stem = name;
        if (stem.starts_with("lib")) stem.remove_prefix(3);
        for (const auto& [prefix, group] : groups) {
            if (!stem.starts_with(prefix)) continue;
            std::error_code ec;
            const auto size = fs::file_size(m.path, ec);
            if (ec) throw std::runtime_error("loaded library size");
            const auto time = fs::last_write_time(m.path, ec);
            if (ec) throw std::runtime_error("loaded library timestamp");
            found[group].push_back(name + ":" + std::to_string(size) + ":" +
                                   std::to_string(time.time_since_epoch().count()) + ":" + binary_version(m, group));
            break;
        }
    }
#if STRATA_TUNE_ONEDNN
    const auto* dnn = dnnl_version();
    found["onednn"].push_back(tune_fields({dnn->major, dnn->minor, dnn->patch}) + ":" + (dnn->hash ? dnn->hash : ""));
#endif
    std::string result;
    for (auto& [group, stamps] : found) {
        std::sort(stamps.begin(), stamps.end());
        std::string all;
        for (const auto& stamp : stamps) all += escape(stamp) + ";";
        result += ";" + std::string(group) + "_ver=" + (all.empty() ? "none" : hex64(fnv(all)));
    }
    return result;
}

std::string fingerprint(sycl::queue& q, uint64_t scratch_mib, uint64_t ws_mib) {
    const auto d = q.get_device();
    const auto info = device_info(Runtime::of_queue(q).ordinal());
    std::string out;
    auto add = [&](std::string_view name, std::string_view value) {
        if (!out.empty()) out += ';';
        out += name;
        out += '=';
        out += escape(value);
    };
    auto num = [&](std::string_view name, uint64_t n) { add(name, std::to_string(n)); };
    num("format_version", kFormatVersion);
    add("engine_version", STRATA_VERSION);
    num("kernel_tune_rev", kTuneSchemaRev);
    add("build_mode", STRATA_TUNE_BUILD_MODE);
    num("feature_mask", STRATA_TUNE_ONEMATH | (STRATA_TUNE_ONEDNN << 1) | (STRATA_TUNE_ONEDNN << 2) |
                        (STRATA_TUNE_CUDNN << 3) | (STRATA_TUNE_AOTRITON << 4) | (STRATA_TUNE_CUDA << 5));
    add("backend", info.backend);
    add("pci", info.pci);
    add("name", info.name);
    add("arch", info.arch);
    std::string uuid = "none";
    if (d.has(sycl::aspect::ext_intel_device_info_uuid)) {
        constexpr char digits[] = "0123456789abcdef";
        uuid.clear();
        for (const unsigned char c : d.get_info<sycl::ext::intel::info::device::uuid>()) {
            uuid += digits[c >> 4]; uuid += digits[c & 15];
        }
    }
    add("uuid", uuid);
    num("vendor_id", info.vendor_id);
    num("device_id", info.device_id);
    num("compute_units", info.compute_units);
    num("local_mem_size", d.get_info<sycl::info::device::local_mem_size>());
    auto sg = info.subgroup_sizes;
    std::sort(sg.begin(), sg.end());
    std::string sgs;
    for (size_t n : sg) sgs += std::to_string(n) + ",";
    add("subgroup_sizes", sgs);
    num("integrated", info.integrated);
    num("eff_vram_mib", info.total_bytes >> 20);
    uint64_t max_alloc = d.get_info<sycl::info::device::max_mem_alloc_size>();
    if (const auto cap = max_alloc_limit_bytes()) max_alloc = std::min(cap, max_alloc);
    num("eff_max_alloc_mib", max_alloc >> 20);
    add("driver_version", info.driver_version);
    add("platform_version", info.platform_version);
    const char* gep = std::getenv("IGC_EnableGEPSimplification");
    add("igc_gep_wa", gep ? gep : "default");
    unsigned mask = 0;
    for (int i = 0; i <= (int) kernels::MatrixForm::mma_s8; ++i)
        if (kernels::has_form(d, (kernels::MatrixForm) i)) mask |= 1u << i;
    num("matrix_forms_mask", mask);
    num("wmma_gfx", (unsigned) kernels::wmma_gfx(d));
    std::vector<std::string> combos;
    for (const auto& c : kernels::matrix_combinations(d))
        combos.push_back(tune_fields({(int64_t) c.max_msize, (int64_t) c.max_nsize, (int64_t) c.max_ksize,
                                      (int64_t) c.msize, (int64_t) c.nsize, (int64_t) c.ksize,
                                      (int) c.atype, (int) c.btype, (int) c.ctype, (int) c.dtype}));
    std::sort(combos.begin(), combos.end());
    std::string normalized;
    for (const auto& c : combos) normalized += c + ';';
    add("matrix_combos_hash", hex64(fnv(normalized)));
    num("gemm_scratch_cap_mib", scratch_mib);
    num("cublaslt_ws_mib", ws_mib);
    // Hash the settings' values (including overrides such as PROMPT_ATTN_PICK=maker), not just their presence.
    std::string flags;
    for (const char* n : {"NO_BLAS", "BLAS", "MMA", "DENSE_F32", "LLM_W8A8", "PROMPT_ATTN_FLASH", "PROMPT_ATTN_MMA",
                          "PROMPT_ATTN_PICK", "PLAIN_EAGER", "QSA_SPLIT", "WIDE_COPY", "NO_XMX", "NO_BF16_MMA",
                          "NO_INT8_MMA", "RAD_F16_MIN_T", "NO_ONEDNN", "NO_CUDNN", "NO_AOTRITON", "ATTN_FWD_FORM",
                          "IQ_MMQ_SUB_GROUP", "IQ_MMQ_F16", "IQ_MMQ_FUSE", "IQ_MMQ_FX_SPLIT", "OTHER_PREFILL_OPT", "PREFILL_FP32_REF"}) {
        if (const char* v = env_get(n)) flags += std::string(n) + '=' + escape(v) + ';';
    }
    add("env_flags", hex64(fnv(flags)));
    return out + library_key();
}

bool token(std::string_view s) {
    return !s.empty() && std::all_of(s.begin(), s.end(), [](unsigned char c) { return c > 32 && c < 127 && c != '='; });
}

std::optional<Entries> read_entries(const fs::path& path, std::string_view env) {
    std::error_code ec;
    if (!fs::is_regular_file(fs::symlink_status(path, ec))) return {};
#if defined(_WIN32)
    const DWORD attrs = GetFileAttributesW(path.c_str());
    if (attrs == INVALID_FILE_ATTRIBUTES || (attrs & FILE_ATTRIBUTE_REPARSE_POINT)) return {};
#endif
    std::ifstream file(path, std::ios::binary);
    if (!file) return {};
    const auto size = fs::file_size(path, ec);
    if (ec || size == 0 || size > kMaxFile) return {};
    // Atomic replacement can race with the size query; any mismatch is a miss, not a partial read.
    std::string bytes((size_t) size + 1, '\0');
    file.read(bytes.data(), (std::streamsize) bytes.size());
    if (!file.eof() || file.bad() || (uintmax_t) file.gcount() != size) return {};
    bytes.resize((size_t) file.gcount());
    const size_t start = kHeader.size() + env.size();
    if (bytes.size() <= start || !bytes.starts_with(kHeader) || bytes.compare(kHeader.size(), env.size(), env) != 0 ||
        bytes[start] != '\n' || bytes.back() != '\n') return {};
    const size_t sum = bytes.rfind("\nCHECKSUM ");
    if (sum == std::string::npos || sum < start || bytes.substr(sum + 10) != hex64(fnv(std::string_view(bytes).substr(0, sum + 1))) + '\n')
        return {};
    Entries entries;
    for (size_t i = start + 1; i <= sum;) {
        const size_t end = bytes.find('\n', i);
        if (end - i > kMaxLine) return {};
        const auto line = std::string_view(bytes).substr(i, end - i);
        const size_t split = line.find(' ', 2), sep = line.find(" = ");
        if (!line.starts_with("E ") || split == std::string::npos || sep == std::string::npos || split >= sep ||
            !token(line.substr(2, split - 2)) || !token(line.substr(split + 1, sep - split - 1)) ||
            !token(line.substr(sep + 3)) || !entries.try_emplace(std::string(line.substr(2, sep - 2)), line.substr(sep + 3)).second)
            return {};
        i = end + 1;
    }
    return entries;
}

// A separate, stable inode serializes read/merge/replace, including across an atomic replacement of the data file.
// Do not unlink it at unlock: another process may already have it open.
class FileLock {
#if defined(_WIN32)
    HANDLE h_ = INVALID_HANDLE_VALUE;
    OVERLAPPED ol_{};
#else
    int fd_ = -1;
#endif
public:
    explicit FileLock(const fs::path& path)
#if defined(_WIN32)
        : h_(CreateFileW(path.c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                         nullptr, OPEN_ALWAYS, FILE_FLAG_OPEN_REPARSE_POINT, nullptr)) {
        BY_HANDLE_FILE_INFORMATION st{};
        if (h_ != INVALID_HANDLE_VALUE && (!GetFileInformationByHandle(h_, &st) ||
            (st.dwFileAttributes & (FILE_ATTRIBUTE_REPARSE_POINT | FILE_ATTRIBUTE_DIRECTORY)))) {
            CloseHandle(h_);
            h_ = INVALID_HANDLE_VALUE;
        }
#else
        : fd_(open(path.c_str(), O_CREAT | O_RDWR | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK, 0600)) {
        struct stat st{};
        if (fd_ >= 0 && (fstat(fd_, &st) != 0 || !S_ISREG(st.st_mode) || st.st_uid != geteuid())) {
            close(fd_);
            fd_ = -1;
        }
#endif
    }
    FileLock(const FileLock&) = delete;
    FileLock& operator=(const FileLock&) = delete;
    bool lock() {
        for (int i = 0; i < 10; ++i) {
#if defined(_WIN32)
            if (h_ == INVALID_HANDLE_VALUE) return false;
            if (LockFileEx(h_, LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY, 0, 1, 0, &ol_)) return true;
            if (GetLastError() != ERROR_LOCK_VIOLATION) return false;
#else
            if (fd_ < 0) return false;
            struct flock fl{};
            fl.l_type = F_WRLCK;
            fl.l_whence = SEEK_SET;
            fl.l_len = 1;
            if (fcntl(fd_, F_SETLK, &fl) == 0) return true;
            if (errno != EAGAIN && errno != EACCES && errno != EINTR) return false;
#endif
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        return false;
    }
    ~FileLock() {
#if defined(_WIN32)
        if (h_ != INVALID_HANDLE_VALUE) CloseHandle(h_);
#else
        if (fd_ >= 0) close(fd_);
#endif
    }
};

std::string utf8_path(const fs::path& path) {
    const auto u = path.u8string();
    return std::string(u.begin(), u.end());
}

bool write_entries(const fs::path& tmp, const fs::path& dst, std::string_view env, const Entries& entries) {
    std::string bytes(kHeader);
    bytes += env;
    bytes += '\n';
    for (const auto& [key, value] : entries) {
        bytes.append("E ").append(key).append(" = ").append(value).push_back('\n');
        if (bytes.size() > kMaxFile - 26) return false;
    }
    bytes += "CHECKSUM " + hex64(fnv(bytes)) + '\n';
    const std::string from = utf8_path(tmp), to = utf8_path(dst);
#if defined(_WIN32)
    HANDLE h = CreateFileW(tmp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) return false;
    DWORD written = 0;
    const bool ok = WriteFile(h, bytes.data(), (DWORD) bytes.size(), &written, nullptr) &&
                    written == bytes.size() && FlushFileBuffers(h);
    CloseHandle(h);
#else
    const int fd = open(tmp.c_str(), O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC, 0600);
    if (fd < 0) return false;
    FILE* f = fdopen(fd, "wb");
    bool ok = false;
    if (f) {
        ok = std::fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size() && std::fflush(f) == 0 && fsync(fd) == 0;
        ok = std::fclose(f) == 0 && ok;
    } else close(fd);
#endif
    if (ok && platform::replace_file(from, to)) return true;
    std::error_code ec;
    fs::remove(tmp, ec);
    return false;
}

void warn_once() noexcept {
    try {
        platform::downgrade("tune_cache.unavailable", "tuning cache unavailable; continuing with online choices");
    } catch (...) {
        static const bool warned = [] {
            std::fputs("xestrata: downgrade tune_cache.unavailable: tuning cache unavailable; continuing with online choices\n",
                       stderr);
            return true;
        }();
        (void) warned;
    }
}

}  // namespace

std::string tune_fields(std::initializer_list<int64_t> values) {
    std::string s;
    for (auto v : values) {
        if (!s.empty()) s += ',';
        s += std::to_string(v);
    }
    return s;
}

bool parse_tune_fields(std::string_view text, std::span<int64_t> values) noexcept {
    for (size_t i = 0; i < values.size(); ++i) {
        if (text.empty()) return false;
        const char* first = text.data();
        const char* end = first + text.size();
        const auto [p, ec] = std::from_chars(first, end, values[i]);
        if (ec != std::errc{}) return false;
        if (i + 1 == values.size()) return p == end;
        if (p == end || *p != ',') return false;
        text.remove_prefix((size_t) (p - first) + 1);
    }
    return text.empty();
}

struct TuneCache::Store {
    std::mutex mu;
    fs::path path;
    std::string env, leaf;
    Entries loaded, dirty;
    bool clear = false;

    void flush() noexcept {
        try {
            std::lock_guard<std::mutex> guard(mu);
            if (dirty.empty()) return;
            auto lock_path = path;
            lock_path += ".lock";
            FileLock lock(lock_path);
            if (!lock.lock()) { warn_once(); return; }
            Entries merged;
            if (!clear) {
                if (auto latest = read_entries(path, env)) merged = std::move(*latest);
            }
            for (const auto& [key, value] : dirty) merged.insert_or_assign(key, value);
            std::random_device rand;
#if defined(_WIN32)
            const auto pid = GetCurrentProcessId();
#else
            const auto pid = getpid();
#endif
            const auto tmp = path.parent_path() / ("." + leaf + "." + std::to_string(pid) + "." +
                             hex64((uint64_t(rand()) << 32) ^ uint64_t(rand())) + ".tmp");
            if (!write_entries(tmp, path, env, merged)) { warn_once(); return; }
            clear = false;
            loaded = std::move(merged);
            dirty.clear();
        } catch (...) { warn_once(); }
    }
    ~Store() { flush(); }
};

TuneCache::TuneCache(sycl::queue& q, uint64_t scratch_mib, uint64_t ws_mib) noexcept {
    try {
        static const bool enabled = env_auto("TUNE_CACHE") != 0;
        if (!enabled) return;
        const auto env = fingerprint(q, scratch_mib, ws_mib);
        if (env.size() + 4 > kMaxLine) return;
        const auto leaf = "tune-v" + std::to_string(kFormatVersion) + "-" + hex64(fnv(env)) + ".cache";
        const auto candidates = cache_dir_candidates();
        static std::mutex mu;
        static std::map<std::pair<fs::path, std::string>, std::shared_ptr<Store>> stores;
        std::lock_guard<std::mutex> guard(mu);
        fs::path dir;
        bool used_tmp = false;
        for (const auto& cand : candidates) {
            const auto key = std::make_pair(cand.path / leaf, env);
            if (const auto it = stores.find(key); it != stores.end()) { store_ = it->second; return; }
            std::string error;
            if (!ensure_secure_cache_dir(cand.path, error) && !ensure_secure_cache_dir(cand.path, error)) continue;
#if !defined(_WIN32)
            struct stat st{};
            if (lstat(cand.path.c_str(), &st) != 0 || !S_ISDIR(st.st_mode) || st.st_uid != geteuid() ||
                (st.st_mode & 0077)) {
                continue;
            }
#endif
            dir = cand.path;
            used_tmp = cand.is_tmp;
            break;
        }
        if (dir.empty()) { warn_once(); return; }
        if (used_tmp) {
            platform::downgrade("tune_cache.tmp_fallback",
                                "tuning cache fell back to temporary directory " + utf8_path(dir) +
                                    " (may use RAM/tmpfs); make the default cache directory writable or set "
                                    "XESTRATA_TUNE_CACHE_DIR to a disk path");
        }
        const auto path = dir / leaf;
        const auto key = std::make_pair(path, env);
        auto store = std::make_shared<Store>();
        store->path = path;
        store->env = env;
        store->leaf = leaf.substr(0, leaf.size() - 6);
        store->clear = env_auto("TUNE_CACHE_CLEAR") == 1;
        if (!store->clear) {
            if (auto saved = read_entries(path, env)) store->loaded = std::move(*saved);
        }
        stores.emplace(key, store);
        store_ = std::move(store);
    } catch (...) { warn_once(); }
}

std::optional<std::string> TuneCache::get(std::string_view domain, std::string_view key) const noexcept {
    if (!store_) return {};
    try {
        const auto name = std::string(domain) + " " + std::string(key);
        std::lock_guard<std::mutex> guard(store_->mu);
        if (const auto it = store_->dirty.find(name); it != store_->dirty.end()) return it->second;
        if (const auto it = store_->loaded.find(name); it != store_->loaded.end()) return it->second;
    } catch (...) { warn_once(); }
    return {};
}

void TuneCache::put(std::string_view domain, std::string_view key, std::string_view value) const noexcept {
    if (!store_ || domain.size() + key.size() + value.size() + 6 > kMaxLine ||
        !token(domain) || !token(key) || !token(value)) return;
    try {
        std::lock_guard<std::mutex> guard(store_->mu);
        store_->dirty.insert_or_assign(std::string(domain) + " " + std::string(key), std::string(value));
    } catch (...) { warn_once(); }
}

void TuneCache::flush() const noexcept {
    if (store_) store_->flush();
}

}  // namespace strata::core
