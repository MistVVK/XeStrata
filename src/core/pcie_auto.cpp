// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/core/pcie_auto.cpp - 2-point measured CPU vs PCIe+GPU auto-tuner and persisted state (pcie_auto.hpp).
#include "strata/core/pcie_auto.hpp"

#include "strata/platform/env.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <sstream>

#if defined(_WIN32)
#include <process.h>
#else
#include <unistd.h>
#endif

namespace strata::core {
namespace {

constexpr size_t kMaxStateBytes = 64u << 10;
constexpr size_t kMaxEntries = 16;
constexpr int kStateVersion = 2;
constexpr double kMinCpuScale = 0.5;
constexpr double kMaxCpuScale = 2.0;

// True when startup measurements show PCIe decode fetch is slower than CPU even at 2.0x CPU contention (e.g. a 6 GB/s
// PCH x4 link at >4x CPU time, while preserving ~28 GB/s x16 links where decode CPU contention reaches ~1.7x).
bool split_is_low_link(const PcieSplitTimes& base) {
    if (base.c <= 0.0 || base.cb <= 0.0 || base.pb <= 0.0) return false;
    PcieSplitTimes probe = base;
    probe.c0 *= 2.0;
    probe.c *= 2.0;
    probe.cb0 *= 2.0;
    probe.cb *= 2.0;
    for (int f = 1; f <= 16; ++f) {
        if (pcie_split_m(probe, false, f, f) > 0 || pcie_split_m(probe, true, f, f) > 0) return false;
    }
    return true;
}

std::string sanitize_key_part(const std::string& in) {
    std::string out;
    out.reserve(in.size());
    for (unsigned char c : in) {
        if (c == '"' || c == '\\' || c < 0x20) out.push_back('_');
        else out.push_back(static_cast<char>(c));
    }
    return out;
}

std::string json_escape(const std::string& in) {
    std::string out;
    out.reserve(in.size() + 8);
    for (unsigned char c : in) {
        if (c == '"' || c == '\\') {
            out.push_back('\\');
            out.push_back(static_cast<char>(c));
        } else if (c >= 0x20) {
            out.push_back(static_cast<char>(c));
        }
    }
    return out;
}

double env_double(const char* name, double fallback, double lo, double hi) {
    const char* v = strata::env_get(name);
    if (v == nullptr || v[0] == '\0') return fallback;
    char* end = nullptr;
    const double x = std::strtod(v, &end);
    if (end == v || !std::isfinite(x)) return fallback;
    return std::clamp(x, lo, hi);
}

int env_int(const char* name, int fallback, int lo, int hi) {
    const char* v = strata::env_get(name);
    if (v == nullptr || v[0] == '\0') return fallback;
    char* end = nullptr;
    const long x = std::strtol(v, &end, 10);
    if (end == v) return fallback;
    return static_cast<int>(std::clamp<long>(x, lo, hi));
}

long long current_pid() {
#if defined(_WIN32)
    return static_cast<long long>(_getpid());
#else
    return static_cast<long long>(::getpid());
#endif
}

}  // namespace

std::string pcie_auto_default_state_path() {
    namespace fs = std::filesystem;
#if defined(_WIN32)
    if (const char* appdata = std::getenv("APPDATA"); appdata != nullptr && appdata[0] != '\0')
        return (fs::path(appdata) / "xestrata" / "pcie-share.json").string();
    if (const char* home = std::getenv("USERPROFILE"); home != nullptr && home[0] != '\0')
        return (fs::path(home) / ".config" / "xestrata" / "pcie-share.json").string();
    return {};
#else
    if (const char* xdg = std::getenv("XDG_CONFIG_HOME"); xdg != nullptr && xdg[0] != '\0')
        return (fs::path(xdg) / "xestrata" / "pcie-share.json").string();
    if (const char* home = std::getenv("HOME"); home != nullptr && home[0] != '\0')
        return (fs::path(home) / ".config" / "xestrata" / "pcie-share.json").string();
    return {};
#endif
}

std::string pcie_auto_state_path() {
    const char* v = strata::env_get("PCIE_AUTO_STATE");
    if (v != nullptr && v[0] != '\0') {
        if (std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0 || std::strcmp(v, "none") == 0) return {};
        return std::string(v);
    }
    return pcie_auto_default_state_path();
}

std::string pcie_auto_make_key(const std::string& model_id, const std::string& gpu_name, int cpu_workers,
                               int pcie_mode) {
    std::ostringstream os;
    os << sanitize_key_part(model_id) << "|" << sanitize_key_part(gpu_name) << "|cpu=" << cpu_workers
       << "|mode=" << pcie_mode;
    return os.str();
}

bool pcie_auto_read_state(const std::string& path, std::vector<PcieAutoEntry>& out, std::string& why) {
    out.clear();
    if (path.empty()) {
        why = "no state path";
        return false;
    }
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) {
        why = "not present yet";
        return false;
    }
    std::string s;
    char buf[4096];
    size_t got = 0;
    while (s.size() <= kMaxStateBytes) {
        got = std::fread(buf, 1, sizeof buf, f);
        if (got > 0) s.append(buf, got);
        if (got < sizeof buf) break;
    }
    const bool read_err = std::ferror(f) != 0;
    std::fclose(f);
    if (read_err) {
        why = "read error";
        return false;
    }
    if (s.size() > kMaxStateBytes) {
        why = "state file exceeds 64 KiB";
        return false;
    }
    constexpr size_t npos = std::string::npos;
    auto skip_ws = [&](size_t i) {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
        return i;
    };
    auto read_str = [&](size_t i, std::string& v) -> size_t {
        if (i >= s.size() || s[i] != '"') return npos;
        v.clear();
        for (++i; i < s.size(); ++i) {
            if (s[i] == '"') return i + 1;
            if (s[i] == '\\') {
                ++i;
                if (i >= s.size()) return npos;
            }
            v.push_back(s[i]);
        }
        return npos;
    };
    auto read_num = [&](const char* field, size_t from, size_t end, double& val) -> bool {
        const size_t at = s.find(field, from);
        if (at == npos || at >= end) return false;
        size_t j = skip_ws(at + std::strlen(field));
        if (j >= end || s[j] != ':') return false;
        j = skip_ws(j + 1);
        char* stop = nullptr;
        val = std::strtod(s.c_str() + j, &stop);
        return stop != s.c_str() + j && stop <= s.c_str() + end && std::isfinite(val);
    };
    double version = 0.0;
    if (!read_num("\"version\"", 0, s.size(), version) || static_cast<int>(version) < kStateVersion) {
        why = "stale state version";
        return false;
    }
    for (size_t pos = 0; (pos = s.find("\"key\"", pos)) != npos;) {
        size_t i = skip_ws(pos + 5);
        pos += 5;
        if (i >= s.size() || s[i] != ':') continue;
        PcieAutoEntry e;
        i = read_str(skip_ws(i + 1), e.key);
        if (i == npos) break;
        const size_t end = s.find('}', i);
        if (end == npos) break;
        double share = -1.0, scale = 1.0, dp = -1.0, ts = 0.0;
        if (read_num("\"share\"", i, end, share) && share >= 0.0 && share <= 1.0 && !e.key.empty()) {
            e.share = share;
            if (read_num("\"cpu_scale\"", i, end, scale) && scale >= kMinCpuScale && scale <= kMaxCpuScale)
                e.cpu_scale = scale;
            if (read_num("\"decode_pcie\"", i, end, dp)) e.decode_pcie = dp < 0.0 ? -1 : (dp >= 0.5 ? 1 : 0);
            if (read_num("\"time\"", i, end, ts) && ts > 0.0) e.time = static_cast<int64_t>(ts);
            out.push_back(std::move(e));
        }
        pos = end;
    }
    if (out.empty()) {
        why = "no valid entries";
        return false;
    }
    return true;
}

bool pcie_auto_write_state(const std::string& path, const std::vector<PcieAutoEntry>& entries, std::string& why) {
    if (path.empty()) {
        why = "empty path";
        return false;
    }
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path dst(path);
    if (dst.has_parent_path()) fs::create_directories(dst.parent_path(), ec);
    if (ec) {
        why = "could not create directory: " + ec.message();
        return false;
    }
    const std::string tmp_path = path + ".tmp." + std::to_string(current_pid());
    std::FILE* f = std::fopen(tmp_path.c_str(), "wb");
    if (f == nullptr) {
        why = "could not open temp file";
        return false;
    }
    std::fprintf(f, "{\n  \"version\": %d,\n  \"entries\": [\n", kStateVersion);
    const size_t count = std::min(entries.size(), kMaxEntries);
    for (size_t i = 0; i < count; ++i) {
        const PcieAutoEntry& e = entries[i];
        std::fprintf(f,
                     "    {\"key\": \"%s\", \"share\": %.4f, \"cpu_scale\": %.4f, \"decode_pcie\": %d, \"time\": %lld}%s\n",
                     json_escape(e.key).c_str(), e.share, e.cpu_scale, e.decode_pcie,
                     static_cast<long long>(e.time), (i + 1 < count) ? "," : "");
    }
    std::fprintf(f, "  ]\n}\n");
    const bool write_ok = std::fflush(f) == 0 && std::ferror(f) == 0;
    const bool close_ok = std::fclose(f) == 0;
    if (!write_ok || !close_ok) {
        fs::remove(tmp_path, ec);
        why = "write failed";
        return false;
    }
    fs::rename(tmp_path, dst, ec);
    if (ec) {
        // Windows rename over an existing file can fail; remove and retry.
        std::error_code ec_rm;
        fs::remove(dst, ec_rm);
        ec.clear();
        fs::rename(tmp_path, dst, ec);
    }
    if (ec) {
        std::error_code ec_rm;
        fs::remove(tmp_path, ec_rm);
        why = "rename failed: " + ec.message();
        return false;
    }
    return true;
}

void PcieAutoTuner::init(const std::string& model_id, const std::string& gpu_name, int cpu_workers, int pcie_mode,
                         bool explicit_frac, ExpertDispatch& d, const PcieSplitTimes* split_base, const char* who) {
    who_ = (who != nullptr && who[0] != '\0') ? who : "xestrata";
    const int env_mode = strata::env_auto("PCIE_AUTO");
    on_ = !explicit_frac && env_mode != 0;
    verbose_ = strata::env_auto("PCIE_AUTO_VERBOSE") == 1;
    secant_ = strata::env_auto("PCIE_AUTO_SECANT") != 0;
    lo_ = env_double("PCIE_AUTO_LO", 0.0, 0.0, 1.0);
    hi_ = env_double("PCIE_AUTO_HI", 1.0, lo_, 1.0);
    band_ms_ = env_double("PCIE_AUTO_BAND", 0.8, 0.05, 50.0);
    max_jump_ = env_double("PCIE_AUTO_MAXJUMP", 0.25, 1.0 / 256.0, 1.0);
    every_ = env_int("PCIE_AUTO_EVERY", 16, 2, 256);
    fast_n_ = env_int("PCIE_AUTO_FAST", 4, 0, 64);
    fast_every_ = env_int("PCIE_AUTO_FAST_EVERY", 4, 2, every_);
    state_path_ = pcie_auto_state_path();
    state_key_ = pcie_auto_make_key(model_id, gpu_name, cpu_workers, pcie_mode);
    has_base_ = split_base != nullptr && split_base->c > 0.0;
    if (has_base_) split_base_ = *split_base;
    low_link_ = has_base_ && split_is_low_link(split_base_);

    warm_started_ = false;
    dirty_ = false;
    decisions_ = 0;
    win_count_ = 0;
    sum_gap_ms_ = 0.0;
    sum_round_ms_ = 0.0;
    sum_cpu_exp_ = 0;
    sum_pcie_exp_ = 0;
    prev_share_ = -1.0;
    prev_gap_ms_ = 0.0;
    prev_round_ms_ = 0.0;
    prev_dec_ = -100;
    avg_share_ = -1.0;
    saved_share_ = -1.0;
    cpu_scale_ = 1.0;
    saved_scale_ = 1.0;
    decode_pcie_ = -1;
    saved_decode_pcie_ = -1;

    if (!on_) return;

    const double max_scale = low_link_ ? 1.0 : kMaxCpuScale;
    if (!state_path_.empty()) {
        std::vector<PcieAutoEntry> entries;
        std::string why;
        if (pcie_auto_read_state(state_path_, entries, why)) {
            for (const PcieAutoEntry& e : entries) {
                if (e.key != state_key_) continue;
                warm_started_ = true;
                avg_share_ = std::clamp(e.share, lo_, hi_);
                saved_share_ = avg_share_;
                cpu_scale_ = std::clamp(e.cpu_scale, kMinCpuScale, max_scale);
                saved_scale_ = cpu_scale_;
                decode_pcie_ = e.decode_pcie;
                saved_decode_pcie_ = e.decode_pcie;
                if (d.pcie_split != nullptr && has_base_) {
                    d.pcie_split->c0 = split_base_.c0 * cpu_scale_;
                    d.pcie_split->c = split_base_.c * cpu_scale_;
                    d.pcie_split->cb0 = split_base_.cb0 * cpu_scale_;
                    d.pcie_split->cb = split_base_.cb * cpu_scale_;
                } else if (d.pcie_split == nullptr) {
                    d.pcie_num = std::clamp(static_cast<int>(std::lround(avg_share_ * 256.0)),
                                            static_cast<int>(std::lround(lo_ * 256.0)),
                                            static_cast<int>(std::lround(hi_ * 256.0)));
                }
                std::fprintf(stderr,
                             "%s: PCIe auto warm-start from %s: share=%.3f cpu_scale=%.2fx decode_pcie=%d%s\n",
                             who_.c_str(), state_path_.c_str(), avg_share_, cpu_scale_, decode_pcie_,
                             low_link_ ? " (low-bandwidth link cap)" : "");
                break;
            }
        }
    }
    if (verbose_) {
        std::fprintf(stderr,
                     "%s: PCIe auto: on (band=%.2f ms, every=%d, fast=%d/%d, secant=%d, max_jump=%.2f, state=%s)\n",
                     who_.c_str(), band_ms_, every_, fast_n_, fast_every_, secant_ ? 1 : 0, max_jump_,
                     state_path_.empty() ? "off" : state_path_.c_str());
    }
}

void PcieAutoTuner::observe_window(double cpu_ms, double gpu_wait_ms, int64_t cpu_experts, int64_t pcie_experts,
                                   ExpertDispatch& d) {
    if (!on_ || (d.pcie_split != nullptr && d.pcie_num == 0)) return;
    if (pcie_experts == 0 && d.src != nullptr) {
        bool any_pcie = false;
        for (int64_t l = 0; l < d.total_layers; ++l) {
            if (d.src->pcie_layer(l)) {
                any_pcie = true;
                break;
            }
        }
        if (!any_pcie) return;
    }
    const int64_t total_miss = cpu_experts + pcie_experts;
    if (total_miss <= 0) return;
    // Positive gap => CPU spent more wall time than GPU/PCIe wait => move more misses toward PCIe.
    sum_gap_ms_ += (cpu_ms - gpu_wait_ms);
    sum_round_ms_ += (cpu_ms + gpu_wait_ms);
    sum_cpu_exp_ += cpu_experts;
    sum_pcie_exp_ += pcie_experts;
    ++win_count_;

    const int cadence = decisions_ < fast_n_ ? std::min(every_, fast_every_) : every_;
    if (win_count_ < cadence) return;

    const double gap = sum_gap_ms_ / static_cast<double>(win_count_);
    const double round_ms = sum_round_ms_ / static_cast<double>(win_count_);
    const int64_t pcie_sum = sum_pcie_exp_;
    const int64_t miss_sum = sum_cpu_exp_ + sum_pcie_exp_;
    const double cur_share = d.pcie_split != nullptr
                                 ? (miss_sum > 0 ? static_cast<double>(sum_pcie_exp_) / static_cast<double>(miss_sum)
                                                 : 0.0)
                                 : static_cast<double>(d.pcie_num) / 256.0;

    sum_gap_ms_ = 0.0;
    sum_round_ms_ = 0.0;
    sum_cpu_exp_ = 0;
    sum_pcie_exp_ = 0;
    win_count_ = 0;

    avg_share_ = avg_share_ < 0.0 ? cur_share : avg_share_ + (cur_share - avg_share_) / 8.0;

    const double max_scale = low_link_ ? 1.0 : kMaxCpuScale;
    if (d.pcie_split != nullptr && has_base_) {
        // Keep in sync with expert_source.cpp's measured refine_split() instead of overwriting it, and never inflate
        // cpu_scale on zero-PCIe traffic where gpu_wait_ms reflects non-PCIe GPU work rather than link wait.
        if (split_base_.c > 0.0 && d.pcie_split->c > 0.0) {
            cpu_scale_ = std::clamp(d.pcie_split->c / split_base_.c, kMinCpuScale, max_scale);
        }
        double new_share = cur_share;
        const bool worsened = prev_round_ms_ > 0.0 && cur_share > prev_share_ + (1.0 / 256.0) &&
                              round_ms > prev_round_ms_ * 1.05;
        if (pcie_sum > 0 && (gap < -band_ms_ || worsened)) {
            const double backoff =
                worsened ? 0.75 : std::clamp(std::exp(std::max(-0.5, gap / (8.0 * band_ms_))), 0.65, 0.95);
            cpu_scale_ = std::clamp(cpu_scale_ * backoff, kMinCpuScale, max_scale);
            new_share = std::max(lo_, cur_share * backoff);
        } else if (pcie_sum > 0 && !low_link_ && gap > band_ms_ &&
                   !(prev_round_ms_ > 0.0 && round_ms > prev_round_ms_ * 1.05)) {
            const double steps = std::clamp(gap / band_ms_, 1.0, 2.0);
            const double factor = std::clamp(std::exp(steps / 16.0), 1.0, 1.15);
            cpu_scale_ = std::clamp(cpu_scale_ * factor, kMinCpuScale, max_scale);
            new_share = std::min(hi_, cur_share + steps / 32.0);
        }
        d.pcie_split->c0 = split_base_.c0 * cpu_scale_;
        d.pcie_split->c = split_base_.c * cpu_scale_;
        d.pcie_split->cb0 = split_base_.cb0 * cpu_scale_;
        d.pcie_split->cb = split_base_.cb * cpu_scale_;

        prev_share_ = cur_share;
        prev_gap_ms_ = gap;
        prev_round_ms_ = round_ms;
        prev_dec_ = decisions_;
        ++decisions_;

        if (saved_share_ < 0.0 || std::abs(avg_share_ - saved_share_) >= 0.01 ||
            std::abs(cpu_scale_ - saved_scale_) >= 0.05) {
            dirty_ = true;
        }
        if (verbose_) {
            std::fprintf(stderr,
                         "%s: PCIe auto #%d: gap=%+.2f ms round=%.2f ms share %.3f -> %.3f (avg=%.3f, scale=%.2fx)\n",
                         who_.c_str(), decisions_, gap, round_ms, cur_share, new_share, avg_share_, cpu_scale_);
        }
        return;
    }

    double new_share = cur_share;
    bool used_secant = false;
    const bool worsened = prev_round_ms_ > 0.0 && cur_share > prev_share_ + (1.0 / 256.0) &&
                          round_ms > prev_round_ms_ * 1.05;
    if (worsened) {
        new_share = std::clamp(prev_share_, lo_, hi_);
    } else if (std::abs(gap) > band_ms_) {
        double jump = 0.0;
        const bool can_secant = secant_ && prev_share_ >= 0.0 && (decisions_ - prev_dec_) <= 4 &&
                                std::abs(cur_share - prev_share_) >= (1.0 / 256.0) &&
                                std::abs(gap - prev_gap_ms_) >= band_ms_;
        if (can_secant) {
            const double slope = (gap - prev_gap_ms_) / (cur_share - prev_share_);
            // Moving share up (more PCIe, less CPU) should lower gap = cpu_ms - gpu_wait_ms (negative slope).
            if (slope < -1e-6) {
                jump = -gap / slope;
                if (gap * prev_gap_ms_ > 0.0) {
                    const double lim = 2.0 * std::abs(cur_share - prev_share_);
                    jump = std::clamp(jump, -lim, lim);
                }
                jump = std::clamp(jump, -max_jump_, max_jump_);
                used_secant = true;
            }
        }
        if (!used_secant) {
            const double steps = std::clamp(std::abs(gap) / band_ms_, 1.0, 4.0);
            jump = (gap > 0.0 ? 1.0 : -1.0) * (steps / 32.0);
        }
        new_share = std::clamp(cur_share + jump, lo_, hi_);
    }

    prev_share_ = cur_share;
    prev_gap_ms_ = gap;
    prev_round_ms_ = round_ms;
    prev_dec_ = decisions_;
    ++decisions_;

    const double delta = new_share - cur_share;
    if (std::abs(delta) >= (1.0 / 512.0) && d.pcie_split == nullptr) {
        const int lo256 = static_cast<int>(std::lround(lo_ * 256.0));
        const int hi256 = static_cast<int>(std::lround(hi_ * 256.0));
        d.pcie_num = std::clamp(static_cast<int>(std::lround(new_share * 256.0)), lo256, hi256);
    }

    if (saved_share_ < 0.0 || std::abs(avg_share_ - saved_share_) >= 0.01 ||
        std::abs(cpu_scale_ - saved_scale_) >= 0.05) {
        dirty_ = true;
    }

    if (verbose_) {
        std::fprintf(stderr,
                     "%s: PCIe auto #%d: gap=%+.2f ms round=%.2f ms share %.3f -> %.3f (avg=%.3f, scale=%.2fx, %s)\n",
                     who_.c_str(), decisions_, gap, round_ms, cur_share, new_share, avg_share_, cpu_scale_,
                     worsened ? "revert" : (used_secant ? "secant" : (std::abs(gap) <= band_ms_ ? "hold" : "step")));
    }
}

void PcieAutoTuner::record_decode_pcie(bool enabled) {
    if (!on_) return;
    const int v = enabled ? 1 : 0;
    if (decode_pcie_ != v) {
        decode_pcie_ = v;
        if (avg_share_ < 0.0) avg_share_ = enabled ? 0.5 : 0.0;
        dirty_ = true;
    }
}

void PcieAutoTuner::flush() {
    if (!on_ || !dirty_ || state_path_.empty() || state_key_.empty()) return;
    if (avg_share_ < 0.0 && decode_pcie_ < 0) return;

    std::vector<PcieAutoEntry> entries;
    std::string why;
    (void) pcie_auto_read_state(state_path_, entries, why);

    entries.erase(std::remove_if(entries.begin(), entries.end(),
                                 [&](const PcieAutoEntry& e) { return e.key == state_key_; }),
                  entries.end());

    PcieAutoEntry cur;
    cur.key = state_key_;
    cur.share = std::clamp(avg_share_ >= 0.0 ? avg_share_ : (decode_pcie_ == 1 ? 0.5 : 0.0), 0.0, 1.0);
    cur.cpu_scale = std::clamp(cpu_scale_, kMinCpuScale, low_link_ ? 1.0 : kMaxCpuScale);
    cur.decode_pcie = decode_pcie_;
    cur.time = static_cast<int64_t>(std::time(nullptr));
    entries.insert(entries.begin(), std::move(cur));
    if (entries.size() > kMaxEntries) entries.resize(kMaxEntries);

    why.clear();
    if (pcie_auto_write_state(state_path_, entries, why)) {
        saved_share_ = avg_share_;
        saved_scale_ = cpu_scale_;
        saved_decode_pcie_ = decode_pcie_;
        dirty_ = false;
        if (verbose_) {
            std::fprintf(stderr, "%s: PCIe auto saved to %s (share=%.3f cpu_scale=%.2fx decode_pcie=%d)\n",
                         who_.c_str(), state_path_.c_str(), entries.front().share, entries.front().cpu_scale,
                         entries.front().decode_pcie);
        }
    } else if (verbose_) {
        std::fprintf(stderr, "%s: PCIe auto could not save %s: %s\n", who_.c_str(), state_path_.c_str(), why.c_str());
    }
}

}  // namespace strata::core
