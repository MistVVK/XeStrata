// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/core/topology_probe.cpp - Strict RFC 8259 typed JSON `<data>/topology-probe.json` v1/v2 cache
// with finite-deadline file lock, lock-re-read merge-save, atomic replacement, and 30-day TTL (v2 §2.1).
#include "strata/core/topology_probe.hpp"

#include "strata/core/device.hpp"
#include "strata/core/on_device.hpp"
#include "strata/platform/env.hpp"

#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <limits>
#include <set>
#include <sstream>
#include <thread>
#include <variant>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <io.h>
#include <process.h>
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

namespace strata::core {
namespace {

constexpr int64_t kProbeTtlSeconds = 30ll * 24ll * 3600ll;
constexpr size_t kMaxJsonBytes = 16u << 20;
constexpr int kMaxJsonDepth = 16;
constexpr int kLockTimeoutMs = 3000;

std::atomic<uint64_t> g_tmp_seq{0};

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char uc : s) {
        switch (uc) {
            case '\\': out += "\\\\"; break;
            case '"': out += "\\\""; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (uc < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned) uc);
                    out += buf;
                } else {
                    out.push_back((char) uc);
                }
                break;
        }
    }
    return out;
}

const char* sample_status_name(ProbeSampleStatus st) noexcept {
    switch (st) {
        case ProbeSampleStatus::Missing: return "missing";
        case ProbeSampleStatus::Ok: return "ok";
        case ProbeSampleStatus::Failed: return "failed";
        case ProbeSampleStatus::Unsupported: return "unsupported";
    }
    return "missing";
}

bool parse_sample_status(const std::string& s, ProbeSampleStatus& out) noexcept {
    if (s == "missing") { out = ProbeSampleStatus::Missing; return true; }
    if (s == "ok") { out = ProbeSampleStatus::Ok; return true; }
    if (s == "failed") { out = ProbeSampleStatus::Failed; return true; }
    if (s == "unsupported") { out = ProbeSampleStatus::Unsupported; return true; }
    return false;
}

// ================================ Strict RFC 8259 JSON AST & Parser ================================
struct JsonValue;
using JsonArray = std::vector<JsonValue>;
using JsonObject = std::map<std::string, JsonValue>;

struct JsonValue {
    enum class Kind : uint8_t { Null, Bool, Int, Double, String, Array, Object };
    Kind kind = Kind::Null;
    bool b = false;
    int64_t i = 0;
    double d = 0.0;
    std::string s;
    JsonArray a;
    JsonObject o;

    bool as_i64(int64_t& out) const noexcept {
        if (kind != Kind::Int) return false;
        out = i;
        return true;
    }
    bool as_u32(uint32_t& out) const noexcept {
        if (kind != Kind::Int || i < 0 || i > (int64_t) std::numeric_limits<uint32_t>::max()) return false;
        out = static_cast<uint32_t>(i);
        return true;
    }
    bool as_double(double& out) const noexcept {
        if (kind == Kind::Int) {
            out = static_cast<double>(i);
            return std::isfinite(out);
        }
        if (kind == Kind::Double && std::isfinite(d)) {
            out = d;
            return true;
        }
        return false;
    }
    bool as_bool(bool& out) const noexcept {
        if (kind != Kind::Bool) return false;
        out = b;
        return true;
    }
    bool as_string(std::string& out) const {
        if (kind != Kind::String) return false;
        out = s;
        return true;
    }
    const JsonValue* field(const std::string& k) const {
        if (kind != Kind::Object) return nullptr;
        auto it = o.find(k);
        return it == o.end() ? nullptr : &it->second;
    }
};

class StrictJsonParser {
public:
    explicit StrictJsonParser(const std::string& src) : src_(src) {}

    bool parse(JsonValue& out) {
        if (src_.empty() || src_.size() > kMaxJsonBytes) return false;
        skip_ws();
        if (!parse_value(out, 0)) return false;
        skip_ws();
        return pos_ == src_.size();
    }

private:
    const std::string& src_;
    size_t pos_ = 0;

    void skip_ws() {
        while (pos_ < src_.size()) {
            const char c = src_[pos_];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') ++pos_;
            else break;
        }
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7Fu) {
            out.push_back((char) cp);
        } else if (cp <= 0x7FFu) {
            out.push_back((char) (0xC0u | (cp >> 6)));
            out.push_back((char) (0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            out.push_back((char) (0xE0u | (cp >> 12)));
            out.push_back((char) (0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back((char) (0x80u | (cp & 0x3Fu)));
        } else {
            out.push_back((char) (0xF0u | (cp >> 18)));
            out.push_back((char) (0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back((char) (0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back((char) (0x80u | (cp & 0x3Fu)));
        }
    }

    bool parse_hex4(uint32_t& out) {
        if (pos_ + 4 > src_.size()) return false;
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = src_[pos_++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= (uint32_t) (c - '0');
            else if (c >= 'a' && c <= 'f') v |= (uint32_t) (10 + c - 'a');
            else if (c >= 'A' && c <= 'F') v |= (uint32_t) (10 + c - 'A');
            else return false;
        }
        out = v;
        return true;
    }

    bool parse_string(std::string& out) {
        if (pos_ >= src_.size() || src_[pos_] != '"') return false;
        ++pos_;
        out.clear();
        while (pos_ < src_.size()) {
            const unsigned char c = (unsigned char) src_[pos_++];
            if (c == '"') return true;
            if (c < 0x20u) return false;
            if (c != '\\') {
                out.push_back((char) c);
                continue;
            }
            if (pos_ >= src_.size()) return false;
            const char esc = src_[pos_++];
            switch (esc) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    uint32_t u1 = 0;
                    if (!parse_hex4(u1)) return false;
                    if (u1 >= 0xD800u && u1 <= 0xDBFFu) {
                        if (pos_ + 2 > src_.size() || src_[pos_] != '\\' || src_[pos_ + 1] != 'u') return false;
                        pos_ += 2;
                        uint32_t u2 = 0;
                        if (!parse_hex4(u2) || u2 < 0xDC00u || u2 > 0xDFFFu) return false;
                        const uint32_t cp = 0x10000u + (((u1 - 0xD800u) << 10) | (u2 - 0xDC00u));
                        append_utf8(out, cp);
                    } else if (u1 >= 0xDC00u && u1 <= 0xDFFFu) {
                        return false;
                    } else {
                        append_utf8(out, u1);
                    }
                    break;
                }
                default: return false;
            }
        }
        return false;
    }

    bool parse_number(JsonValue& out) {
        const size_t start = pos_;
        if (pos_ < src_.size() && src_[pos_] == '-') ++pos_;
        if (pos_ >= src_.size()) return false;
        if (src_[pos_] == '0') {
            ++pos_;
            if (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') return false;
        } else if (src_[pos_] >= '1' && src_[pos_] <= '9') {
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
        } else {
            return false;
        }
        bool is_float = false;
        if (pos_ < src_.size() && src_[pos_] == '.') {
            is_float = true;
            ++pos_;
            if (pos_ >= src_.size() || src_[pos_] < '0' || src_[pos_] > '9') return false;
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
        }
        if (pos_ < src_.size() && (src_[pos_] == 'e' || src_[pos_] == 'E')) {
            is_float = true;
            ++pos_;
            if (pos_ < src_.size() && (src_[pos_] == '+' || src_[pos_] == '-')) ++pos_;
            if (pos_ >= src_.size() || src_[pos_] < '0' || src_[pos_] > '9') return false;
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
        }
        const char* p0 = src_.data() + start;
        const char* p1 = src_.data() + pos_;
        if (!is_float) {
            int64_t iv = 0;
            const auto res = std::from_chars(p0, p1, iv);
            if (res.ec != std::errc{} || res.ptr != p1) return false;
            out.kind = JsonValue::Kind::Int;
            out.i = iv;
            return true;
        }
        const std::string token(p0, p1);
        char* end = nullptr;
        const double dv = std::strtod(token.c_str(), &end);
        if (end != token.c_str() + token.size() || !std::isfinite(dv)) return false;
        out.kind = JsonValue::Kind::Double;
        out.d = dv;
        return true;
    }

    bool parse_value(JsonValue& out, int depth) {
        if (depth > kMaxJsonDepth || pos_ >= src_.size()) return false;
        const char c = src_[pos_];
        if (c == '{') {
            ++pos_;
            out.kind = JsonValue::Kind::Object;
            out.o.clear();
            skip_ws();
            if (pos_ < src_.size() && src_[pos_] == '}') {
                ++pos_;
                return true;
            }
            while (true) {
                skip_ws();
                std::string k;
                if (!parse_string(k)) return false;
                if (out.o.find(k) != out.o.end()) return false;  // Reject duplicate keys strictly (M01).
                skip_ws();
                if (pos_ >= src_.size() || src_[pos_] != ':') return false;
                ++pos_;
                skip_ws();
                JsonValue v;
                if (!parse_value(v, depth + 1)) return false;
                out.o.emplace(std::move(k), std::move(v));
                skip_ws();
                if (pos_ >= src_.size()) return false;
                if (src_[pos_] == '}') {
                    ++pos_;
                    return true;
                }
                if (src_[pos_] != ',') return false;
                ++pos_;
            }
        }
        if (c == '[') {
            ++pos_;
            out.kind = JsonValue::Kind::Array;
            out.a.clear();
            skip_ws();
            if (pos_ < src_.size() && src_[pos_] == ']') {
                ++pos_;
                return true;
            }
            while (true) {
                skip_ws();
                JsonValue elem;
                if (!parse_value(elem, depth + 1)) return false;
                out.a.push_back(std::move(elem));
                skip_ws();
                if (pos_ >= src_.size()) return false;
                if (src_[pos_] == ']') {
                    ++pos_;
                    return true;
                }
                if (src_[pos_] != ',') return false;
                ++pos_;
            }
        }
        if (c == '"') {
            out.kind = JsonValue::Kind::String;
            return parse_string(out.s);
        }
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number(out);
        if (src_.compare(pos_, 4, "true") == 0) {
            pos_ += 4;
            out.kind = JsonValue::Kind::Bool;
            out.b = true;
            return true;
        }
        if (src_.compare(pos_, 5, "false") == 0) {
            pos_ += 5;
            out.kind = JsonValue::Kind::Bool;
            out.b = false;
            return true;
        }
        if (src_.compare(pos_, 4, "null") == 0) {
            pos_ += 4;
            out.kind = JsonValue::Kind::Null;
            return true;
        }
        return false;
    }
};

// ================================ Finite-Deadline File Lock ================================
class ProbeFileLock {
public:
    explicit ProbeFileLock(const std::string& lock_path, int timeout_ms = kLockTimeoutMs) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
#if defined(_WIN32)
        h_ = CreateFileA(lock_path.c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                         OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h_ != INVALID_HANDLE_VALUE) {
            while (true) {
                OVERLAPPED ov{};
                if (LockFileEx(h_, LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY, 0, 1, 0, &ov) != 0) {
                    locked_ = true;
                    break;
                }
                if (std::chrono::steady_clock::now() >= deadline) break;
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
        }
#else
        fd_ = ::open(lock_path.c_str(), O_CREAT | O_RDWR, 0600);
        if (fd_ >= 0) {
            while (true) {
                if (::flock(fd_, LOCK_EX | LOCK_NB) == 0) {
                    locked_ = true;
                    break;
                }
                if (std::chrono::steady_clock::now() >= deadline) break;
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
        }
#endif
    }

    ~ProbeFileLock() {
#if defined(_WIN32)
        if (h_ != INVALID_HANDLE_VALUE) {
            if (locked_) {
                OVERLAPPED ov{};
                UnlockFileEx(h_, 0, 1, 0, &ov);
            }
            CloseHandle(h_);
        }
#else
        if (fd_ >= 0) {
            if (locked_) ::flock(fd_, LOCK_UN);
            ::close(fd_);
        }
#endif
    }
    bool ok() const noexcept { return locked_; }

private:
#if defined(_WIN32)
    HANDLE h_ = INVALID_HANDLE_VALUE;
#else
    int fd_ = -1;
#endif
    bool locked_ = false;
};

bool valid_ttl(int64_t ts, int64_t now) noexcept {
    return ts > 0 && now >= ts && (now - ts) <= kProbeTtlSeconds;
}

bool decode_v1_entry(const JsonValue& jv, TopologyProbeEntry& out) {
    if (jv.kind != JsonValue::Kind::Object) return false;
    int64_t sc = 0, ts = 0;
    const auto* f_sc = jv.field("schema");
    const auto* f_ts = jv.field("timestamp_epoch");
    const auto* f_fp = jv.field("fingerprint");
    const auto* f_sub = jv.field("submit_ms");
    const auto* f_ex = jv.field("exec_after_submit_ms");
    if (!f_sc || !f_sc->as_i64(sc) || sc != 1) return false;
    if (!f_ts || !f_ts->as_i64(ts)) return false;
    TopologyProbeEntry e;
    e.schema = 1;
    e.timestamp_epoch = ts;
    if (!f_fp || !f_fp->as_string(e.fingerprint)) return false;
    if (!f_sub || !f_sub->as_double(e.submit_ms)) return false;
    if (!f_ex || !f_ex->as_double(e.exec_after_submit_ms)) return false;
    if (const auto* x = jv.field("gpu_bw_bytes_per_ms")) (void) x->as_double(e.gpu_bw_bytes_per_ms);
    if (const auto* x = jv.field("cpu_bw_bytes_per_ms")) (void) x->as_double(e.cpu_bw_bytes_per_ms);
    if (const auto* x = jv.field("h2d_bytes_per_ms")) (void) x->as_double(e.h2d_bytes_per_ms);
    if (const auto* x = jv.field("d2h_bytes_per_ms")) (void) x->as_double(e.d2h_bytes_per_ms);
    if (const auto* x = jv.field("p2p_bytes_per_ms")) (void) x->as_double(e.p2p_bytes_per_ms);
    int64_t pv = 0;
    if (const auto* x = jv.field("prefill_valid"); x && x->as_i64(pv) && pv == 1) {
        const auto* f1 = jv.field("prefill_dense_ms_per_tok");
        const auto* f2 = jv.field("prefill_moe_gpu_ms_per_tok");
        const auto* f3 = jv.field("prefill_moe_cpu_ovf_ms_per_tok");
        const auto* f4 = jv.field("prefill_slab_h2d_bytes_per_ms");
        const auto* f5 = jv.field("prefill_handoff_bytes_per_ms");
        if (f1 && f2 && f3 && f4 && f5 && f1->as_double(e.prefill.dense_ms_per_tok) &&
            f2->as_double(e.prefill.moe_gpu_ms_per_tok) && f3->as_double(e.prefill.moe_cpu_ovf_ms_per_tok) &&
            f4->as_double(e.prefill.slab_h2d_bytes_per_ms) && f5->as_double(e.prefill.handoff_bytes_per_ms) &&
            e.prefill.dense_ms_per_tok >= 0.0 && e.prefill.moe_gpu_ms_per_tok >= 0.0 &&
            e.prefill.moe_cpu_ovf_ms_per_tok >= 0.0 && e.prefill.slab_h2d_bytes_per_ms >= 0.0 &&
            e.prefill.handoff_bytes_per_ms >= 0.0) {
            e.prefill.valid = true;
        }
    }
    if (!e.valid_timings()) return false;
    out = std::move(e);
    return true;
}

bool decode_probe_key(const JsonValue& jv, ProbeKey& out) {
    if (jv.kind != JsonValue::Kind::Object) return false;
    ProbeKey k;
    int64_t abi = 0, n = 0, spec = 0, ctxb = 0;
    const auto* f_ver = jv.field("engine_ver");
    const auto* f_abi = jv.field("probe_abi");
    const auto* f_ranks = jv.field("ranks");
    const auto* f_n = jv.field("n");
    if (!f_ver || !f_ver->as_string(k.engine_ver) || !f_abi || !f_abi->as_i64(abi) || !f_ranks ||
        f_ranks->kind != JsonValue::Kind::Array || !f_n || !f_n->as_i64(n)) {
        return false;
    }
    k.probe_abi = static_cast<int>(abi);
    k.n = static_cast<int>(n);
    if (k.n <= 0 || static_cast<size_t>(k.n) != f_ranks->a.size()) return false;
    for (const auto& rj : f_ranks->a) {
        if (rj.kind != JsonValue::Kind::Object) return false;
        ProbeRankKey rk;
        if (const auto* x = rj.field("pci")) (void) x->as_string(rk.pci);
        if (const auto* x = rj.field("vendor_id")) (void) x->as_u32(rk.vendor_id);
        if (const auto* x = rj.field("device_id")) (void) x->as_u32(rk.device_id);
        if (const auto* x = rj.field("name")) (void) x->as_string(rk.name);
        if (const auto* x = rj.field("backend")) (void) x->as_string(rk.backend);
        if (const auto* x = rj.field("driver_version")) (void) x->as_string(rk.driver_version);
        if (const auto* x = rj.field("platform_version")) (void) x->as_string(rk.platform_version);
        k.ranks.push_back(std::move(rk));
    }
    if (const auto* x = jv.field("transport")) (void) x->as_string(k.transport);
    if (const auto* x = jv.field("direction")) (void) x->as_string(k.direction);
    if (const auto* x = jv.field("reduce_alg")) (void) x->as_string(k.reduce_alg);
    if (const auto* x = jv.field("codec")) (void) x->as_string(k.codec);
    if (const auto* x = jv.field("format")) (void) x->as_string(k.format);
    if (const auto* x = jv.field("shape")) (void) x->as_string(k.shape);
    if (const auto* x = jv.field("resource_share")) (void) x->as_string(k.resource_share);
    if (const auto* x = jv.field("p2p_enabled")) (void) x->as_bool(k.p2p_enabled);
    if (const auto* x = jv.field("weight_id")) (void) x->as_string(k.weight_id);
    if (const auto* x = jv.field("arch")) (void) x->as_string(k.arch);
    if (const auto* x = jv.field("kv")) (void) x->as_string(k.kv);
    if (const auto* x = jv.field("spec"); x && x->as_i64(spec)) k.spec = static_cast<int>(spec);
    if (const auto* x = jv.field("ctx_bucket"); x && x->as_i64(ctxb)) k.ctx_bucket = static_cast<int>(ctxb);
    if (const auto* x = jv.field("exec_form")) (void) x->as_string(k.exec_form);
    out = std::move(k);
    return true;
}

bool decode_v2_record(const JsonValue& jv, ProbeRecord& out) {
    if (jv.kind != JsonValue::Kind::Object) return false;
    int64_t sc = 0, ts = 0;
    const auto* f_sc = jv.field("schema");
    const auto* f_key = jv.field("key");
    const auto* f_fp = jv.field("fingerprint");
    const auto* f_ts = jv.field("timestamp_epoch");
    const auto* f_samples = jv.field("samples");
    if (!f_sc || !f_sc->as_i64(sc) || sc != 2 || !f_key || !f_fp || !f_ts || !f_ts->as_i64(ts) || !f_samples ||
        f_samples->kind != JsonValue::Kind::Object) {
        return false;
    }
    ProbeRecord rec;
    rec.schema = 2;
    rec.timestamp_epoch = ts;
    if (!decode_probe_key(*f_key, rec.key) || !f_fp->as_string(rec.fingerprint)) return false;
    if (rec.fingerprint != rec.key.to_canonical_json()) return false;
    for (const auto& [sname, sv] : f_samples->o) {
        if (sv.kind != JsonValue::Kind::Object) return false;
        ProbeSample ps;
        std::string st_s;
        const auto* fst = sv.field("status");
        if (!fst || !fst->as_string(st_s) || !parse_sample_status(st_s, ps.status)) return false;
        if (const auto* x = sv.field("value")) {
            if (!x->as_double(ps.value)) return false;
        }
        if (const auto* x = sv.field("secondary")) {
            if (!x->as_double(ps.secondary)) return false;
        }
        if (const auto* x = sv.field("flag")) {
            if (!x->as_bool(ps.flag)) return false;
        }
        if (const auto* x = sv.field("timestamp_epoch")) {
            if (!x->as_i64(ps.timestamp_epoch)) return false;
        }
        if (const auto* x = sv.field("unit")) {
            if (!x->as_string(ps.unit)) return false;
        }
        if (ps.status == ProbeSampleStatus::Ok) {
            if (!std::isfinite(ps.value) || !std::isfinite(ps.secondary)) return false;
            if (ps.unit == "ms" && (ps.value < 0.0 || ps.secondary < 0.0)) return false;
            if (ps.unit == "bytes_per_ms" && ps.value <= 0.0) return false;
        }
        rec.samples.emplace(sname, std::move(ps));
    }
    out = std::move(rec);
    return true;
}

void encode_v1_entry(std::ostringstream& os, const TopologyProbeEntry& e) {
    os << "{\"schema\":1,\"timestamp_epoch\":" << e.timestamp_epoch << ",\"fingerprint\":\""
       << json_escape(e.fingerprint) << "\",\"submit_ms\":" << e.submit_ms
       << ",\"exec_after_submit_ms\":" << e.exec_after_submit_ms << ",\"gpu_bw_bytes_per_ms\":" << e.gpu_bw_bytes_per_ms
       << ",\"cpu_bw_bytes_per_ms\":" << e.cpu_bw_bytes_per_ms << ",\"h2d_bytes_per_ms\":" << e.h2d_bytes_per_ms
       << ",\"d2h_bytes_per_ms\":" << e.d2h_bytes_per_ms << ",\"p2p_bytes_per_ms\":" << e.p2p_bytes_per_ms
       << ",\"prefill_valid\":" << (e.prefill.valid ? 1 : 0)
       << ",\"prefill_dense_ms_per_tok\":" << e.prefill.dense_ms_per_tok
       << ",\"prefill_moe_gpu_ms_per_tok\":" << e.prefill.moe_gpu_ms_per_tok
       << ",\"prefill_moe_cpu_ovf_ms_per_tok\":" << e.prefill.moe_cpu_ovf_ms_per_tok
       << ",\"prefill_slab_h2d_bytes_per_ms\":" << e.prefill.slab_h2d_bytes_per_ms
       << ",\"prefill_handoff_bytes_per_ms\":" << e.prefill.handoff_bytes_per_ms << "}";
}

void encode_v2_record(std::ostringstream& os, const ProbeRecord& rec) {
    const std::string fp = rec.key.to_canonical_json();
    os << "{\"schema\":2,\"key\":" << fp << ",\"fingerprint\":\"" << json_escape(fp)
       << "\",\"timestamp_epoch\":" << rec.timestamp_epoch << ",\"samples\":{";
    bool first = true;
    for (const auto& [name, s] : rec.samples) {
        if (!first) os << ",";
        first = false;
        os << "\"" << json_escape(name) << "\":{\"status\":\"" << sample_status_name(s.status)
           << "\",\"value\":" << s.value << ",\"secondary\":" << s.secondary
           << ",\"flag\":" << (s.flag ? "true" : "false") << ",\"timestamp_epoch\":" << s.timestamp_epoch
           << ",\"unit\":\"" << json_escape(s.unit) << "\"}";
    }
    os << "}}";
}

bool parse_cache_content(const std::string& content, ProbeCacheSet& out) {
    out = ProbeCacheSet{};
    if (content.empty()) return true;
    JsonValue root;
    StrictJsonParser parser(content);
    if (!parser.parse(root) || root.kind != JsonValue::Kind::Object) return false;
    int64_t rsc = 0;
    const auto* f_sc = root.field("schema");
    if (!f_sc || !f_sc->as_i64(rsc) || rsc < 1) return false;
    if (rsc > 2) {
        out.root_schema = static_cast<int>(rsc);
        out.read_only_unknown_schema = true;
        return true;
    }
    out.root_schema = static_cast<int>(rsc);
    const auto* f_entries = root.field("entries");
    if (f_entries == nullptr) {
        // Legacy flat schema=1 single entry file.
        if (rsc != 1) return false;
        TopologyProbeEntry e1;
        if (!decode_v1_entry(root, e1)) return false;
        out.v1_entries.push_back(std::move(e1));
        return true;
    }
    if (f_entries->kind != JsonValue::Kind::Array) return false;
    for (const auto& item : f_entries->a) {
        int64_t esc = 0;
        const auto* fe = item.field("schema");
        if (!fe || !fe->as_i64(esc)) continue;
        if (esc == 1) {
            TopologyProbeEntry e1;
            if (decode_v1_entry(item, e1)) out.v1_entries.push_back(std::move(e1));
        } else if (esc == 2) {
            ProbeRecord r2;
            if (decode_v2_record(item, r2)) out.v2_entries.push_back(std::move(r2));
        }
    }
    return true;
}

bool atomic_write_cache(const std::string& path, const ProbeCacheSet& set) {
    if (set.read_only_unknown_schema) return false;
    std::ostringstream os;
    os.precision(9);
    os << "{\"schema\":2,\"entries\":[";
    bool first = true;
    for (const auto& e1 : set.v1_entries) {
        if (!first) os << ",";
        first = false;
        encode_v1_entry(os, e1);
    }
    for (const auto& r2 : set.v2_entries) {
        if (!first) os << ",";
        first = false;
        encode_v2_record(os, r2);
    }
    os << "]}\n";
    const std::string payload = os.str();
    if (payload.size() > kMaxJsonBytes) return false;

#if defined(_WIN32)
    const unsigned long pid = static_cast<unsigned long>(_getpid());
#else
    const unsigned long pid = static_cast<unsigned long>(::getpid());
#endif
    const size_t tid = std::hash<std::thread::id>{}(std::this_thread::get_id());
    const uint64_t seq = g_tmp_seq.fetch_add(1, std::memory_order_relaxed);
    const std::string tmp_path =
        path + ".tmp." + std::to_string(pid) + "." + std::to_string(tid) + "." + std::to_string(seq);

    std::error_code ec;
#if defined(_WIN32)
    {
        FILE* fp = std::fopen(tmp_path.c_str(), "wb");
        if (!fp) return false;
        const size_t nw = std::fwrite(payload.data(), 1, payload.size(), fp);
        const bool ok = (nw == payload.size()) && (std::fflush(fp) == 0) && (_commit(_fileno(fp)) == 0);
        const bool closed = (std::fclose(fp) == 0);
        if (!ok || !closed) {
            std::filesystem::remove(tmp_path, ec);
            return false;
        }
    }
    if (MoveFileExA(tmp_path.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) == 0) {
        std::filesystem::remove(tmp_path, ec);
        return false;
    }
#else
    {
        const int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
        if (fd < 0) return false;
        size_t off = 0;
        bool ok = true;
        while (off < payload.size()) {
            const ssize_t n = ::write(fd, payload.data() + off, payload.size() - off);
            if (n <= 0) {
                ok = false;
                break;
            }
            off += static_cast<size_t>(n);
        }
        if (ok && ::fsync(fd) != 0) ok = false;
        if (::close(fd) != 0) ok = false;
        if (!ok) {
            std::filesystem::remove(tmp_path, ec);
            return false;
        }
    }
    std::filesystem::rename(tmp_path, path, ec);
    if (ec) {
        std::filesystem::remove(tmp_path, ec);
        return false;
    }
#endif
    return true;
}

bool read_file_raw(const std::string& path, std::string& content) {
    std::error_code ec;
    if (!std::filesystem::exists(path, ec)) {
        content.clear();
        return true;
    }
    const auto sz = std::filesystem::file_size(path, ec);
    if (ec || sz > kMaxJsonBytes) return false;
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    content.assign((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    return f.good() || f.eof();
}

}  // namespace

bool TopologyProbeEntry::valid_timings() const noexcept {
    if (schema != 1 || timestamp_epoch <= 0 || fingerprint.empty()) return false;
    if (!std::isfinite(submit_ms) || submit_ms < 0.0) return false;
    if (!std::isfinite(exec_after_submit_ms) || exec_after_submit_ms < 0.0) return false;
    for (double bw : {gpu_bw_bytes_per_ms, cpu_bw_bytes_per_ms, h2d_bytes_per_ms, d2h_bytes_per_ms, p2p_bytes_per_ms}) {
        if (!std::isfinite(bw) || bw < 0.0) return false;
    }
    return true;
}

bool ProbeKey::persistable() const noexcept {
    if (engine_ver.empty() || n <= 0 || static_cast<size_t>(n) != ranks.size()) return false;
    for (const auto& r : ranks) {
        if (!r.persistable()) return false;
    }
    return true;
}

std::string ProbeKey::to_canonical_json() const {
    std::ostringstream os;
    os << "{\"engine_ver\":\"" << json_escape(engine_ver) << "\",\"probe_abi\":" << probe_abi << ",\"ranks\":[";
    for (size_t i = 0; i < ranks.size(); ++i) {
        if (i > 0) os << ",";
        const auto& r = ranks[i];
        os << "{\"pci\":\"" << json_escape(r.pci) << "\",\"vendor_id\":" << r.vendor_id
           << ",\"device_id\":" << r.device_id << ",\"name\":\"" << json_escape(r.name)
           << "\",\"backend\":\"" << json_escape(r.backend) << "\",\"driver_version\":\""
           << json_escape(r.driver_version) << "\",\"platform_version\":\"" << json_escape(r.platform_version)
           << "\"}";
    }
    os << "],\"n\":" << n << ",\"transport\":\"" << json_escape(transport) << "\",\"direction\":\""
       << json_escape(direction) << "\",\"reduce_alg\":\"" << json_escape(reduce_alg) << "\",\"codec\":\""
       << json_escape(codec) << "\",\"format\":\"" << json_escape(format) << "\",\"shape\":\"" << json_escape(shape)
       << "\",\"resource_share\":\"" << json_escape(resource_share) << "\",\"p2p_enabled\":"
       << (p2p_enabled ? "true" : "false") << ",\"weight_id\":\"" << json_escape(weight_id) << "\",\"arch\":\""
       << json_escape(arch) << "\",\"kv\":\"" << json_escape(kv) << "\",\"spec\":" << spec
       << ",\"ctx_bucket\":" << ctx_bucket << ",\"exec_form\":\"" << json_escape(exec_form) << "\"}";
    return os.str();
}

std::string topology_probe_cache_path() {
    if (const char* d = strata::env_get("DATA_DIR"); d != nullptr && d[0] != '\0') {
        return (std::filesystem::path(d) / "topology-probe.json").string();
    }
#if defined(_WIN32)
    if (const char* a = std::getenv("LOCALAPPDATA"); a != nullptr && a[0] != '\0') {
        return (std::filesystem::path(a) / "XeStrata" / "topology-probe.json").string();
    }
    return "topology-probe.json";
#else
    if (const char* h = std::getenv("HOME"); h != nullptr && h[0] != '\0') {
        return (std::filesystem::path(h) / ".local" / "share" / "xestrata" / "topology-probe.json").string();
    }
    return "/tmp/xestrata-topology-probe.json";
#endif
}

bool topology_probe_force_fresh() noexcept {
    const char* v = strata::env_get("TOPOLOGY_PROBE");
    return v != nullptr && std::strcmp(v, "fresh") == 0;
}

std::string build_topology_probe_fingerprint(int primary_dev, int helper_dev, const std::string& transport,
                                             const std::string& codec, bool reduce_on, const std::string& format_tag) {
    const DeviceInfo d0 = device_info(primary_dev);
    const DeviceInfo dh = device_info(helper_dev);
    std::ostringstream os;
    os << "ver=" << STRATA_VERSION << ";p0=" << d0.backend << "|" << d0.driver_version << "|" << d0.pci
       << ";ph=" << dh.backend << "|" << dh.driver_version << "|" << dh.pci << ";tr=" << transport << ";co=" << codec
       << ";rd=" << (reduce_on ? 1 : 0) << ";fmt=" << format_tag;
    return os.str();
}

ProbeKey build_probe_key(const std::vector<int>& devs, const std::string& transport, const std::string& direction,
                         const std::string& reduce_alg, const std::string& codec, const std::string& format,
                         const std::string& shape, bool p2p_enabled, const std::string& resource_share) {
    ProbeKey k;
    k.engine_ver = STRATA_VERSION;
    k.probe_abi = 2;
    k.n = static_cast<int>(devs.size());
    k.ranks.reserve(devs.size());
    for (int d : devs) {
        const DeviceInfo di = device_info(d);
        ProbeRankKey rk;
        rk.pci = di.pci;
        rk.vendor_id = di.vendor_id;
        rk.device_id = di.device_id;
        rk.name = di.name;
        rk.backend = di.backend;
        rk.driver_version = di.driver_version;
        rk.platform_version = di.platform_version;
        k.ranks.push_back(std::move(rk));
    }
    k.transport = transport;
    k.direction = direction;
    k.reduce_alg = reduce_alg;
    k.codec = codec;
    k.format = format;
    k.shape = shape;
    k.resource_share = resource_share;
    k.p2p_enabled = p2p_enabled;
    return k;
}

bool topology_probe_load_set(const std::string& path, ProbeCacheSet& out) {
    out = ProbeCacheSet{};
    if (path.empty()) return false;
    std::error_code ec;
    if (!std::filesystem::exists(path, ec)) return true;

    const ProbeFileLock lock(path + ".lock");
    if (!lock.ok()) return false;

    std::string content;
    if (!read_file_raw(path, content)) return false;
    return parse_cache_content(content, out);
}

bool topology_probe_lookup_record(const std::string& path, const ProbeKey& expected_key, ProbeRecord& out) {
    if (topology_probe_force_fresh() || path.empty() || !expected_key.persistable()) return false;
    ProbeCacheSet set;
    if (!topology_probe_load_set(path, set)) return false;

    const std::string expected_fp = expected_key.to_canonical_json();
    const int64_t now = static_cast<int64_t>(std::time(nullptr));
    bool found = false;
    bool conflict = false;
    ProbeRecord best;
    for (const auto& rec : set.v2_entries) {
        if (rec.fingerprint != expected_fp || !(rec.key == expected_key)) continue;
        if (!valid_ttl(rec.timestamp_epoch, now)) continue;
        if (!found || rec.timestamp_epoch > best.timestamp_epoch) {
            best = rec;
            found = true;
            conflict = false;
        } else if (rec.timestamp_epoch == best.timestamp_epoch && rec.samples != best.samples) {
            conflict = true;
        }
    }
    if (!found || conflict) return false;
    // Filter expired individual samples without extending timestamps.
    for (auto it = best.samples.begin(); it != best.samples.end();) {
        if (it->second.timestamp_epoch > 0 && !valid_ttl(it->second.timestamp_epoch, now)) {
            it = best.samples.erase(it);
        } else {
            ++it;
        }
    }
    out = std::move(best);
    return !out.samples.empty();
}

bool topology_probe_merge_save(const std::string& path, const ProbeRecord& delta) {
    if (path.empty() || !delta.key.persistable() || delta.timestamp_epoch <= 0 || delta.samples.empty()) return false;
    std::error_code ec;
    const std::filesystem::path p(path);
    if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path(), ec);

    const ProbeFileLock lock(path + ".lock");
    if (!lock.ok()) return false;

    std::string content;
    ProbeCacheSet set;
    if (!read_file_raw(path, content)) return false;
    if (!content.empty()) {
        if (!parse_cache_content(content, set)) return false;
        if (set.read_only_unknown_schema) return false;
    }

    const int64_t now = static_cast<int64_t>(std::time(nullptr));
    // Prune expired entries while keeping all unrelated valid v1 and v2 entries intact (M01).
    std::vector<TopologyProbeEntry> keep_v1;
    for (auto& e1 : set.v1_entries) {
        if (e1.valid_timings() && valid_ttl(e1.timestamp_epoch, now)) keep_v1.push_back(std::move(e1));
    }
    set.v1_entries = std::move(keep_v1);

    const std::string target_fp = delta.key.to_canonical_json();
    std::vector<ProbeRecord> keep_v2;
    bool merged = false;
    for (auto& r2 : set.v2_entries) {
        if (!valid_ttl(r2.timestamp_epoch, now)) continue;
        if (r2.fingerprint == target_fp && r2.key == delta.key) {
            if (!merged) {
                for (const auto& [sname, s] : delta.samples) {
                    if (s.status != ProbeSampleStatus::Missing) r2.samples[sname] = s;
                }
                if (delta.timestamp_epoch > r2.timestamp_epoch) r2.timestamp_epoch = delta.timestamp_epoch;
                keep_v2.push_back(std::move(r2));
                merged = true;
            }
            continue;
        }
        keep_v2.push_back(std::move(r2));
    }
    if (!merged) {
        ProbeRecord nr = delta;
        nr.schema = 2;
        nr.fingerprint = target_fp;
        keep_v2.push_back(std::move(nr));
    }
    set.v2_entries = std::move(keep_v2);
    set.root_schema = 2;
    return atomic_write_cache(path, set);
}

bool topology_probe_load(const std::string& path, const std::string& expected_fingerprint, TopologyProbeEntry& out) {
    if (topology_probe_force_fresh() || path.empty() || expected_fingerprint.empty()) return false;
    ProbeCacheSet set;
    if (!topology_probe_load_set(path, set)) return false;
    const int64_t now = static_cast<int64_t>(std::time(nullptr));
    bool found = false;
    bool conflict = false;
    TopologyProbeEntry best;
    for (const auto& e : set.v1_entries) {
        if (e.fingerprint != expected_fingerprint || !e.valid_timings() || !valid_ttl(e.timestamp_epoch, now)) continue;
        if (!found || e.timestamp_epoch > best.timestamp_epoch) {
            best = e;
            found = true;
            conflict = false;
        } else if (e.timestamp_epoch == best.timestamp_epoch &&
                   (e.submit_ms != best.submit_ms || e.exec_after_submit_ms != best.exec_after_submit_ms)) {
            conflict = true;
        }
    }
    if (!found || conflict) return false;
    out = std::move(best);
    return true;
}

bool topology_probe_save(const std::string& path, const TopologyProbeEntry& entry) {
    if (path.empty() || !entry.valid_timings()) return false;
    std::error_code ec;
    const std::filesystem::path p(path);
    if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path(), ec);

    const ProbeFileLock lock(path + ".lock");
    if (!lock.ok()) return false;

    std::string content;
    ProbeCacheSet set;
    if (!read_file_raw(path, content)) return false;
    if (!content.empty()) {
        if (!parse_cache_content(content, set)) return false;
        if (set.read_only_unknown_schema) return false;
    }

    const int64_t now = static_cast<int64_t>(std::time(nullptr));
    std::vector<TopologyProbeEntry> keep_v1;
    bool replaced = false;
    for (auto& e1 : set.v1_entries) {
        if (!e1.valid_timings() || !valid_ttl(e1.timestamp_epoch, now)) continue;
        if (e1.fingerprint == entry.fingerprint) {
            if (!replaced) {
                keep_v1.push_back(entry);
                replaced = true;
            }
            continue;
        }
        keep_v1.push_back(std::move(e1));
    }
    if (!replaced) keep_v1.push_back(entry);
    set.v1_entries = std::move(keep_v1);
    return atomic_write_cache(path, set);
}

HelperLayerProbe probe_helper_layer_cached(int primary_dev, int helper_dev, const std::string& transport,
                                           const std::string& codec, bool reduce_on, const std::string& format_tag) {
    const std::string cache_path = topology_probe_cache_path();
    const ProbeKey key = build_probe_key(
        {primary_dev, helper_dev}, transport, "helper_pair", reduce_on ? "device_reduce" : "scatter", codec, format_tag,
        "helper_layer_fixed", false);
    const std::string fp =
        build_topology_probe_fingerprint(primary_dev, helper_dev, transport, codec, reduce_on, format_tag);

    ProbeRecord rec;
    if (topology_probe_lookup_record(cache_path, key, rec)) {
        auto it = rec.samples.find("helper_layer_paired");
        if (it != rec.samples.end() && it->second.status == ProbeSampleStatus::Ok) {
            HelperLayerProbe res;
            res.submit_ms = it->second.value;
            res.exec_after_submit_ms = it->second.secondary;
            if (res.ok()) return res;
        }
    }
    TopologyProbeEntry cached;
    if (topology_probe_load(cache_path, fp, cached)) {
        HelperLayerProbe res;
        res.submit_ms = cached.submit_ms;
        res.exec_after_submit_ms = cached.exec_after_submit_ms;
        return res;
    }
    HelperLayerProbe measured;
    {
        const OnDevice on(helper_dev);
        measured = probe_helper_layer_paired();
    }
    if (measured.ok()) {
        const int64_t now = static_cast<int64_t>(std::time(nullptr));
        if (key.persistable()) {
            ProbeRecord delta;
            delta.schema = 2;
            delta.key = key;
            delta.fingerprint = key.to_canonical_json();
            delta.timestamp_epoch = now;
            ProbeSample ps;
            ps.status = ProbeSampleStatus::Ok;
            ps.value = measured.submit_ms;
            ps.secondary = measured.exec_after_submit_ms;
            ps.timestamp_epoch = now;
            ps.unit = "ms";
            delta.samples.emplace("helper_layer_paired", std::move(ps));
            (void) topology_probe_merge_save(cache_path, delta);
        }
        TopologyProbeEntry save_e;
        save_e.schema = 1;
        save_e.timestamp_epoch = now;
        save_e.fingerprint = fp;
        save_e.submit_ms = measured.submit_ms;
        save_e.exec_after_submit_ms = measured.exec_after_submit_ms;
        (void) topology_probe_save(cache_path, save_e);
    }
    return measured;
}

}  // namespace strata::core
