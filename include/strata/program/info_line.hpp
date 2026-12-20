// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/program/info_line.hpp - the INFO line the engines report to serve at READY: one writer,
// each engine adds its own fields in its own order (the sets differ; the form and the engine= tail are the same).
// serve/server.py reads the key=value facts.
#pragma once

#include "strata/platform/env.hpp"

#include <cctype>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace strata::program {

inline std::string normalize_pci(std::string s) {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.erase(s.begin());
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.pop_back();
    if (s.empty() || s == "?" || s == "none" || s == "NONE") return "none";
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

inline bool parse_strict_pos_u64(const std::string& s, uint64_t& out) noexcept {
    if (s.empty()) return false;
    uint64_t v = 0;
    for (char c : s) {
        if (c < '0' || c > '9') return false;
        const uint64_t d = static_cast<uint64_t>(c - '0');
        if (v > (std::numeric_limits<uint64_t>::max() - d) / 10u) return false;
        v = v * 10u + d;
    }
    if (v == 0) return false;
    out = v;
    return true;
}

/// Parse XESTRATA_TOPO_GEN (v5 §5.1): unset/empty defaults to 1; otherwise must be a positive uint64.
inline bool parse_topo_gen_env(uint64_t& out, std::string& err) {
    const char* raw = strata::env_get("TOPO_GEN");
    if (raw == nullptr || raw[0] == '\0') {
        out = 1u;
        return true;
    }
    if (!parse_strict_pos_u64(std::string(raw), out)) {
        err = std::string("XESTRATA_TOPO_GEN must be a positive integer (got '") + raw + "')";
        return false;
    }
    return true;
}

/// Strict 1-line HELPER command parser (v5 §5.3.1): `HELPER D topo_gen=G req_seq=Q`
struct HelperCmd {
    bool on = false;
    uint64_t topo_gen = 0;
    uint64_t req_seq = 0;
};

inline bool parse_helper_cmd(const std::string& line, HelperCmd& out, std::string& err) {
    // Reject leading/trailing whitespace, tabs, CR/LF, or double spaces.
    if (line.empty() || line.front() == ' ' || line.back() == ' ') {
        err = "malformed HELPER command whitespace";
        return false;
    }
    std::vector<std::string> toks;
    size_t pos = 0;
    while (pos <= line.size()) {
        const size_t sp = line.find(' ', pos);
        const std::string tok = (sp == std::string::npos) ? line.substr(pos) : line.substr(pos, sp - pos);
        if (tok.empty()) {
            err = "malformed HELPER command: duplicate space";
            return false;
        }
        for (char c : tok) {
            if (c == '\t' || c == '\r' || c == '\n') {
                err = "malformed HELPER command: control character";
                return false;
            }
        }
        toks.push_back(tok);
        if (sp == std::string::npos) break;
        pos = sp + 1u;
    }
    if (toks.size() != 4u || toks[0] != "HELPER") {
        err = "expected: HELPER off|on topo_gen=G req_seq=Q";
        return false;
    }
    if (toks[1] == "on") out.on = true;
    else if (toks[1] == "off") out.on = false;
    else {
        err = "HELPER direction must be 'off' or 'on'";
        return false;
    }
    if (toks[2].rfind("topo_gen=", 0) != 0 || !parse_strict_pos_u64(toks[2].substr(9), out.topo_gen)) {
        err = "HELPER topo_gen must be a positive integer";
        return false;
    }
    if (toks[3].rfind("req_seq=", 0) != 0 || !parse_strict_pos_u64(toks[3].substr(8), out.req_seq)) {
        err = "HELPER req_seq must be a positive integer";
        return false;
    }
    return true;
}

inline std::string format_helper_ok(bool on, uint64_t topo_gen, uint64_t req_seq, const char* status, int64_t experts,
                                    int64_t vram_free_mib, int64_t held_mib, int64_t ms) {
    char buf[256];
    std::snprintf(buf, sizeof buf,
                  "HELPER %s topo_gen=%llu req_seq=%llu status=%s experts=%lld vram_free_mib=%lld held_mib=%lld ms=%lld",
                  on ? "on" : "off", (unsigned long long) topo_gen, (unsigned long long) req_seq, status,
                  (long long) (experts < 0 ? 0 : experts), (long long) (vram_free_mib < 0 ? 0 : vram_free_mib),
                  (long long) (held_mib < 0 ? 0 : held_mib), (long long) (ms < 0 ? 0 : ms));
    return std::string(buf);
}

inline std::string format_helper_err(bool on, uint64_t topo_gen, uint64_t req_seq, const char* code) {
    char buf[192];
    std::snprintf(buf, sizeof buf, "ERR HELPER %s topo_gen=%llu req_seq=%llu code=%s", on ? "on" : "off",
                  (unsigned long long) topo_gen, (unsigned long long) req_seq, code);
    return std::string(buf);
}

class InfoLine {
public:
    InfoLine& add(const char* key, const char* v) { parts_.emplace_back(key, v); return *this; }
    InfoLine& add(const char* key, const std::string& v) { return add(key, v.c_str()); }
    InfoLine& add(const char* key, long long v) { return add(key, std::to_string(v).c_str()); }
    InfoLine& add(const char* key, unsigned long long v) { return add(key, std::to_string(v).c_str()); }
    InfoLine& add(const char* key, unsigned long v) { return add(key, (unsigned long long) v); }
    InfoLine& add(const char* key, int v) { return add(key, (long long) v); }
    /// the %.2f fields (pcie_frac, spec_min_p)
    InfoLine& add_f(const char* key, double v) {
        char b[64];
        std::snprintf(b, sizeof b, "%.2f", v);
        return add(key, b);
    }
    void print() const {
        std::string s = "INFO";
        for (const auto& kv : parts_) { s += ' '; s += kv.first; s += '='; s += kv.second; }
        s += " engine=" STRATA_VERSION "\n";
        std::fputs(s.c_str(), stdout);
    }

private:
    std::vector<std::pair<std::string, std::string>> parts_;
};

/// Mandatory 8 topology INFO keys emitted before READY in both engines (v5 §3.4, §5.1) + tp_degree (v2 §5.1 B17).
struct TopoInfoFields {
    std::string topo_role = "alone";
    std::string stage_pcis = "none";
    std::string helper_pci = "none";
    std::string helper_pcis = "none";
    int helper_lendable = 0;
    int64_t helper_mib = 0;
    int64_t helper_fixed_mib = 0;
    uint64_t topo_gen = 1;
    int tp_degree = 0;

    void append_to(InfoLine& info) const {
        info.add("topo_role", topo_role)
            .add("stage_pcis", stage_pcis)
            .add("helper_pci", helper_pci)
            .add("helper_pcis", helper_pcis)
            .add("helper_lendable", helper_lendable ? 1 : 0)
            .add("helper_mib", (long long) (helper_mib < 0 ? 0 : helper_mib))
            .add("helper_fixed_mib", (long long) (helper_fixed_mib < 0 ? 0 : helper_fixed_mib))
            .add("topo_gen", (unsigned long long) topo_gen);
        if (tp_degree > 0) info.add("tp_degree", tp_degree);
    }
};

}  // namespace strata::program
