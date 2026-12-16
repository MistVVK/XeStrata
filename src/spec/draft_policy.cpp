// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-FileCopyrightText: 2026 kusuriya-labs
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// Hybrid N-gram pause/resume, strong-match preemption, and candidate length discretization rules adapted from
// kusuriya-labs/shelf (commit 0a70273cc1c2a86bfe54079f9fde51d755da6916, docs/developer/online_ngram.md, MIT).
// src/spec/draft_policy.cpp - see include/strata/spec/draft_policy.hpp.
#include "strata/spec/draft_policy.hpp"
#include "strata/spec/window_rule.hpp"
#include "strata/platform/env.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <vector>

namespace strata::spec {
namespace {

// The shape of a round's cost by window size, relative to one token, used only for sizes not measured yet (the
// measured round times replace it). Between the RTX 5070's measured curves: +10 ms per token with every missed expert
// on the CPU (bench/results/2026-09-27-spec/window-cost), flatter with the default CPU/DMA split.
// Past 8 tokens (a wide window; never measured there) the last step goes on.
constexpr double kShape[DraftPolicy::kMaxT + 1] = {0.0, 1.0, 1.35, 1.7, 2.05, 2.45, 2.85, 3.25, 3.6,
                                                   3.95, 4.3, 4.65, 5.0, 5.35, 5.7, 6.05, 6.4};
constexpr double kCostAlpha = 0.1;    // EMA weight of a new round time
constexpr double kTokAlpha = 0.05;    // EMA weight of a new MTP window outcome
constexpr double kDecay = 0.97;       // lookup counts: older windows fade
// Before a bucket has data: the longer the match, the likelier its continuation (llama.cpp's lookup decoding gates
// on the same thing); worth 4 observations, so a few real windows override it
constexpr double kPriorQ[DraftPolicy::kBuckets] = {0.75, 0.88, 0.93, 0.96};
constexpr double kPriorN = 4.0;
constexpr int kProbes = 3;       // a lookup window size is tried this often before its guessed cost can veto it
// A size not measured for this many rounds is tried again when a confident lookup could use it: its cost was set in
// one stretch (a prompt's cache refill, say) and, priced high, it would never be measured again (#1252)
constexpr double kStaleRounds = 300.0;
// The MTP's window: a draft's acceptance before any is observed (the same 0.7 as prior_tokens), and the chance the
// drafts must have of holding for a size whose cost is only guessed to be tried (as chain()'s 0.6 for a lookup)
constexpr double kDraftPrior = 0.7;
constexpr double kProbeHeld = 0.5;
constexpr double kDf2DraftPrior = 0.76;     // block-drafter prior conditional acceptance before real rounds
constexpr double kDf2PriorMeanP = 0.82;     // block-drafter prior selector probability scale (top-k selector softmax)
constexpr double kDf2WarmRounds = 8.0;      // block-drafter rounds before online cost-aware rule replaces fallback
constexpr double kDf2SoloProbeQ = 0.25;     // block-drafter acceptance below which kProbes clean Solo rounds are sampled
constexpr double kDf2SoloMinRounds = 16.0;  // block-drafter rounds required before Solo probe can engage
constexpr double kSoloGuardFloor = 0.92;    // retreat to Solo (T=1) when speculative tok/ms < 92% of Solo reference
constexpr double kSoloGuardMinRounds = 12.0; // speculative rounds required before the Solo guard can engage
constexpr int kExplorePeriod = 250;         // 0.4% (1/250) periodic +1 probe against censored-bandit narrow lock-in
constexpr int kSoloProbePeriod = 16;        // while solo_guarded(), re-probe speculation every 16 rounds to recover
constexpr double kSoloRecoveryAlpha = 0.35; // faster EMA weight during solo-guard recovery probes
constexpr double kMonoBlendPriorN = 6.0;    // prior sample weight for parametric model vs per-width EWMA
constexpr double kBlockBlendPriorN = 2.0;   // block-drafter empirical blend prior so measured widths dominate quickly
constexpr double kDepthPriorN = 3.0;        // empirical-Bayes prior weight toward global calibration per draft depth
constexpr double kMonoHuberFloorMs = 0.25;  // minimum Huber residual clip (ms)
constexpr double kMonoHuberRel = 0.35;      // relative Huber residual clip (fraction of predicted ms)

// Weighted Pool Adjacent Violators Algorithm (PAVA): exact L2 projection onto monotone non-decreasing sequences.
void pava_nondecreasing(const double* val, const double* wt, int n, double* out) {
    double blk_v[DraftPolicy::kMaxT];
    double blk_w[DraftPolicy::kMaxT];
    int blk_c[DraftPolicy::kMaxT];
    int nb = 0;
    for (int i = 0; i < n; ++i) {
        double v = val[i];
        double w = wt[i] > 0.0 ? wt[i] : 1.0;
        int c = 1;
        while (nb > 0 && blk_v[nb - 1] > v) {
            const double nw = blk_w[nb - 1] + w;
            v = (blk_v[nb - 1] * blk_w[nb - 1] + v * w) / nw;
            w = nw;
            c += blk_c[nb - 1];
            --nb;
        }
        blk_v[nb] = v;
        blk_w[nb] = w;
        blk_c[nb] = c;
        ++nb;
    }
    int pos = 0;
    for (int b = 0; b < nb; ++b) {
        for (int j = 0; j < blk_c[b]; ++j) out[pos++] = blk_v[b];
    }
}

// Price a table whose sizes were not all reached by real rounds.  A wider window cannot cost less than a narrower
// one: a size without real rounds is priced on the straight line between the nearest real sizes around it, and the
// sizes past either end take that end's price.  A guess made from one stretch of live rounds used to be able to price
// size 3 above the measured size 4 (B70 and RTX 4070, 2026-11-24), which made the fixed table choose narrower windows
// than live costs did.  With no real size at all, keep the live guesses but still stop them from falling.
void monotone_prices(double* v, int n, unsigned real) {
    if (n <= 0) return;
    int first = 0, last = 0;
    for (int t = 1; t <= n; ++t)
        if ((real >> (t - 1) & 1u) && v[t] > 0.0) {
            if (first == 0) first = t;
            last = t;
        }
    if (first == 0) {
        for (int t = 1; t <= n; ++t) {
            if (!(v[t] > 0.0)) v[t] = t > 1 ? v[t - 1] : 1.0;
            if (t > 1) v[t] = std::max(v[t], v[t - 1]);
        }
        return;
    }
    for (int t = 1; t < first; ++t) v[t] = v[first];
    for (int t = last + 1; t <= n; ++t) v[t] = v[last];
    int prev = first;
    for (int t = first + 1; t <= last; ++t) {
        if ((real >> (t - 1) & 1u) && v[t] > 0.0) { prev = t; continue; }
        int next = t;
        while (next <= last && !((real >> (next - 1) & 1u) && v[next] > 0.0)) ++next;
        v[t] = v[prev] + (v[next] - v[prev]) * double(t - prev) / double(next - prev);
    }
    for (int t = 2; t <= n; ++t) v[t] = std::max(v[t], v[t - 1]);   // two real sizes can also be inverted
}

// XESTRATA_SPEC_FIXED=1 and XESTRATA_SPEC_FIXED_TABLE="T1,T2,.." (round ms of windows of 1, 2, .. rows): an expert's
// fixed table for every context bucket, read once per process (the table of --draft-costs is the normal source)
struct FixedEnv {
    bool on = false;
    double ms[DraftPolicy::kMaxT] = {};
    int n = 0;
};
const FixedEnv& fixed_env() {
    static const FixedEnv cfg = [] {
        FixedEnv c;
        const char* e = strata::env_get("SPEC_FIXED");
        c.on = e != nullptr && e[0] == '1';
        if (const char* tab = strata::env_get("SPEC_FIXED_TABLE"); c.on && tab != nullptr && tab[0] != '\0') {
            for (const char* q = tab; *q != '\0' && c.n < DraftPolicy::kMaxT;) {
                char* e = nullptr;
                c.ms[c.n++] = std::strtod(q, &e);
                q = e != q ? e : q + 1;
                while (*q != '\0' && *q != ',') ++q;
                if (*q == ',') ++q;
            }
        }
        return c;
    }();
    return cfg;
}

}  // namespace

// ---------------------------------------------------------------------------------------------------- the table file

static_assert(CostFile::kMaxT == DraftPolicy::kMaxT && CostFile::kCtxBuckets == DraftPolicy::kCtxBuckets, "one table");

namespace {
constexpr const char* kCostFileHead = "xestrata-draft-costs 1";
// the path as UTF-8 (the server passes it so); on Windows a plain std::string would be read in the ANSI code page
std::filesystem::path utf8_path(const std::string& s) { return std::filesystem::path(std::u8string(s.begin(), s.end())); }
std::string one_line(std::string s) {
    for (char& c : s)
        if (c == '\n' || c == '\r') c = ' ';
    return s;
}
}  // namespace

// The numbers of a line after its first `from` characters, spaces or commas between them; false on anything else
bool numbers(const std::string& line, size_t from, std::vector<double>& v) {
    v.clear();
    const char* q = line.c_str() + from;
    for (;;) {
        while (*q == ' ' || *q == ',') ++q;
        if (*q == '\0') return true;
        char* e = nullptr;
        const double x = std::strtod(q, &e);
        if (e == q || !std::isfinite(x)) return false;
        v.push_back(x);
        q = e;
    }
}
bool whole(double x, double lo, double hi) { return x >= lo && x <= hi && x == std::floor(x); }

bool read_cost_file(const std::string& path, const std::string& key, CostFile& out, std::string& why) {
    out = CostFile{};
    std::ifstream f(utf8_path(path), std::ios::binary);
    if (!f) { why = "no table file yet"; return false; }
    std::string line;
    if (!std::getline(f, line) || line != kCostFileHead) { why = "not a table file of this format"; return false; }
    if (!std::getline(f, line) || line.rfind("key ", 0) != 0) { why = "the file has no key"; return false; }
    if (line.substr(4) != one_line(key)) { why = "built on another machine or with other settings"; return false; }
    constexpr int B = CostFile::kCtxBuckets, T = CostFile::kMaxT;
    bool ended = false, any = false;
    std::vector<double> v;
    auto starts = [&](const char* word) { return line.rfind(word, 0) == 0; };
    while (std::getline(f, line)) {
        if (line == "end") { ended = true; break; }
        if (line == "fresh 1") { out.fresh = true; continue; }
        if (starts("reqs ")) {
            if (!numbers(line, 5, v) || v.size() != 1 || !whole(v[0], 0, 1e6)) { why = "a malformed request count"; return false; }
            out.reqs = (int) v[0];
        } else if (starts("real ")) {
            if (!numbers(line, 5, v) || v.size() != 2 || !whole(v[0], 0, B - 1) || !whole(v[1], 0, 4294967295.0)) { why = "a malformed real mark"; return false; }
            out.real[(size_t) v[0]] = (unsigned) v[1];
        } else if (starts("rc ")) {
            if (!numbers(line, 3, v) || v.size() != 3 || !whole(v[0], 0, B - 1) || !whole(v[1], 1, T) || !(v[2] > 0.0) || !(v[2] < 1e5)) {
                why = "a malformed real cost";
                return false;
            }
            out.real_cost[(size_t) v[0]][(size_t) v[1]] = v[2];
        } else if (starts("cal ")) {
            if (!numbers(line, 4, v) || v.size() < 4 || !whole(v[0], 0, B - 1) || !whole(v[1], 1, T) || !whole(v[2], 0, CalAcc::kVals)
                || v.size() != 4 + (size_t) v[2] || !(v[3] >= 0.0) || !(v[3] < 1e9)) {
                why = "a malformed calibration line";
                return false;
            }
            CalAcc& ca = out.cal[(size_t) v[0]][(size_t) v[1]];
            ca.n = ca.nv = (int) v[2];
            ca.sum = v[3];
            for (int k = 0; k < ca.nv; ++k) {
                if (!(v[4 + (size_t) k] > 0.0) || !(v[4 + (size_t) k] < 1e6)) { why = "a malformed calibration line"; return false; }
                ca.vals[(size_t) k] = v[4 + (size_t) k];
            }
        } else if (starts("bucket ")) {
            if (!numbers(line, 7, v) || v.size() < 2 || v.size() > (size_t) T + 1 || !whole(v[0], 0, B - 1)) { why = "a malformed table"; return false; }
            const size_t b = (size_t) v[0];
            for (size_t t = 1; t < v.size(); ++t) {
                if (!(v[t] > 0.0) || !(v[t] < 1e5)) { why = "a malformed table"; return false; }
                out.table[b][t] = v[t];
            }
            out.n[b] = (int) v.size() - 1;
            any = true;
        } else {
            why = "a malformed line";
            return false;
        }
    }
    if (!ended || any == out.fresh) { why = "the file is cut short"; return false; }
    out.key = key;
    return true;
}

bool write_cost_file(const std::string& path, const CostFile& c, std::string& why) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path p = utf8_path(path);
    if (p.has_parent_path()) fs::create_directories(p.parent_path(), ec);
    if (ec) { why = "could not make the folder (" + ec.message() + ")"; return false; }
    fs::path tmp = p;
    tmp += ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) { why = "could not write the file"; return false; }
        f << kCostFileHead << "\nkey " << one_line(c.key) << "\n";
        char b[32];
        for (int k = 0; k < CostFile::kCtxBuckets; ++k) {
            if (c.n[(size_t) k] <= 0) continue;
            f << "bucket " << k << " ";
            for (int t = 1; t <= c.n[(size_t) k]; ++t) {
                std::snprintf(b, sizeof b, "%s%.3f", t > 1 ? "," : "", c.table[(size_t) k][(size_t) t]);
                f << b;
            }
            f << "\n";
        }
        if (c.reqs > 0) f << "reqs " << c.reqs << "\n";
        if (c.fresh) f << "fresh 1\n";
        for (int k = 0; k < CostFile::kCtxBuckets; ++k) {
            if (c.real[(size_t) k] != 0u) f << "real " << k << " " << c.real[(size_t) k] << "\n";
            for (int t = 1; t <= CostFile::kMaxT; ++t) {
                const bool real = c.real[(size_t) k] >> (t - 1) & 1u;
                if (real && c.real_cost[(size_t) k][(size_t) t] > 0.0) {
                    std::snprintf(b, sizeof b, "%.4f", c.real_cost[(size_t) k][(size_t) t]);
                    f << "rc " << k << " " << t << " " << b << "\n";
                }
                const CalAcc& a = c.cal[(size_t) k][(size_t) t];
                if (a.n <= 0 || real) continue;
                std::snprintf(b, sizeof b, "%.4f", a.sum);
                f << "cal " << k << " " << t << " " << a.nv << " " << b;
                for (int i = 0; i < a.nv; ++i) {
                    std::snprintf(b, sizeof b, " %.4f", a.vals[(size_t) i]);
                    f << b;
                }
                f << "\n";
            }
        }
        f << "end\n";
        f.flush();
        if (!f) { why = "could not write the file"; fs::remove(tmp, ec); return false; }
    }
    fs::rename(tmp, p, ec);   // replaces an older file whole (MoveFileEx with REPLACE_EXISTING on Windows)
    if (ec) { why = "could not replace the file (" + ec.message() + ")"; fs::remove(tmp, ec); return false; }
    return true;
}

std::string draft_costs_key(int argc, char** argv, const std::string& devices, const std::string& extra) {
    std::string k = devices;
    const char* sc = strata::env_get("SPEC_COST");
    k += std::string("|spec_cost ") + (sc != nullptr ? sc : "auto");
    k += "|args";
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--draft-costs" || a == "--draft-costs-key") { ++i; continue; }
        std::error_code ec;
        const std::filesystem::path p = utf8_path(a);
        const size_t cut = a.find_last_of("/\\");
        std::string base = cut == std::string::npos ? a : a.substr(cut + 1);
        if (base.empty()) base = a;   // a path ending in a separator: kept whole
        if (a.size() > 1 && a[0] != '-' && std::filesystem::is_regular_file(p, ec))
            k += " " + base + ":" + std::to_string((unsigned long long) std::filesystem::file_size(p, ec));
        else if (a.size() > 1 && a[0] != '-' && std::filesystem::is_directory(p, ec))
            k += " " + base + "/";
        else
            k += " " + a;
    }
    if (!extra.empty()) k += "|server " + extra;
    return one_line(k);
}

// ---------------------------------------------------------------------------------------------------- DraftPolicy

DraftPolicy::DraftPolicy(int max_t, double margin)
    : max_t_(std::clamp(max_t, 1, kMaxT)), margin_(margin), mono_policy_(mono_policy_enabled()) {
    const char* v = strata::env_get("SPEC_COST");
    if (v == nullptr || v[0] == '\0' || v[0] == 'a' || v[0] == 'A')
        mode_ = Mode::kAuto;
    else
        mode_ = std::strtol(v, nullptr, 10) != 0 ? Mode::kOn : Mode::kOff;
    const FixedEnv& f = fixed_env();
    if (f.on)
        for (int k = 0; k < kCtxBuckets; ++k) set_fixed_costs(f.n > 0 ? f.ms : nullptr, f.n, k);
}

bool DraftPolicy::mono_policy_enabled() noexcept { return true; }

double DraftPolicy::verify_phi(int verify_rows) noexcept {
    if (verify_rows <= 1) return 0.0;
    return std::pow(static_cast<double>(verify_rows - 1), 0.85);
}

int DraftPolicy::ctx_bucket(int64_t pos) { return pos < 6144 ? 0 : pos < 24576 ? 1 : 2; }

void DraftPolicy::set_context(int64_t pos) {
    pos_ = pos;
    const int b = cost_aware() ? ctx_bucket(pos) : 0;
    if (b == bk_) return;
    bk_ = b;
    fill_bucket(b);
}

void DraftPolicy::fill_bucket(int b) {
    bool any = false;
    for (int t = 1; t <= kMaxT && !any; ++t) any = cost_n_[b][t] > 0;
    if (any) return;
    for (int d = 1; d < kCtxBuckets; ++d)   // a table not measured yet starts from the nearest one that is
        for (int o : {b - d, b + d}) {
            if (o < 0 || o >= kCtxBuckets) continue;
            bool has = false;
            for (int t = 1; t <= kMaxT && !has; ++t) has = cost_n_[o][t] > 0;
            if (!has) continue;
            for (int t = 1; t <= kMaxT; ++t) {
                cost_[b][t] = cost_[o][t];
                cost_steps_[b][t] = cost_steps_[o][t];
                // a guess the bucket's own rounds soon replace; a fixed table's copy is fixed too
                cost_n_[b][t] = fixed_ ? cost_n_[o][t] : std::min(cost_n_[o][t], 1.0);
                last_[b][t] = last_[o][t];
                mono_cost_[b][t] = mono_cost_[o][t];
            }
            mono_[b] = mono_[o];
            if (!fixed_) mono_[b].n = std::min(mono_[o].n, 1.0);
            return;
        }
}

void DraftPolicy::add_cost(int t, double round_ms, int draft_steps) {
    if (calib_on_) calib_add(bk_, t, round_ms);
    if (fixed_) return;
    const double ds = static_cast<double>(std::max(0, draft_steps));
    double w = 1.0;
    double sample_ms = round_ms;
    // a round far above what is known for its width (a graph capture, a stall) counts as a tenth of a sample
    if (cost_aware() && cost_n_[bk_][t] >= kProbes && round_ms > 3.0 * cost_[bk_][t]) {
        w = 0.1;
    } else if (draft_steps == 1 && mode_ != Mode::kOff) {
        const MonoCycleModel& m = mono_[static_cast<size_t>(bk_)];
        if (cost_n_[bk_][t] >= 2.0 && round_ms > 2.5 * cost_[bk_][t]) {
            w = 0.1;
        } else if (cost_n_[bk_][t] <= 0.0 && m.n >= 2.0) {
            const double pred = m.t_base + m.t_draft + verify_phi(t) * m.t_verify;
            if (pred > 0.0 && round_ms > 2.5 * pred) {
                // First-use SYCL graph capture on a newly visited block width: clamp initial seed near prediction.
                sample_ms = 1.35 * pred;
                w = 0.25;
            }
        }
    }
    const bool fast_init = cost_aware() || (draft_steps == 1 && mode_ != Mode::kOff);
    const double alpha = fast_init ? std::max(kCostAlpha * w, w / (cost_n_[bk_][t] + w)) : kCostAlpha;
    const bool has = cost_n_[bk_][t] > 0;
    cost_[bk_][t] = has ? (1.0 - alpha) * cost_[bk_][t] + alpha * sample_ms : sample_ms;
    cost_steps_[bk_][t] = has ? (1.0 - alpha) * cost_steps_[bk_][t] + alpha * ds : ds;
    cost_n_[bk_][t] += w;
    last_[bk_][t] = rounds_;
}

void DraftPolicy::update_mono_model(int b, int verify_rows, int draft_steps, double round_ms) {
    if (!mono_policy_ || fixed_ || !(round_ms > 0.0) || !std::isfinite(round_ms)) return;
    const int B = std::clamp(verify_rows, 1, kCopyMaxRows);
    const int d = std::max(0, draft_steps);
    const double phi = verify_phi(B);
    MonoCycleModel& m = mono_[(size_t) b];
    if (m.n <= 0.0) {
        // Parallel 1-pass block drafters (d == 1) and 0-step copy bursts do not run (B - 1) sequential draft passes,
        // so dividing by MTP's kShape[B] would underprice T=1 and inflate t_verify on flat-cost GPUs.
        const bool parallel_or_copy = (d <= 1 && B >= 2);
        const double shape = parallel_or_copy
            ? (1.0 + 0.12 * static_cast<double>(d) + 0.09 * phi)
            : (B <= kMaxT ? kShape[B] : (kShape[kMaxT] + 0.35 * static_cast<double>(B - kMaxT)));
        m.t_base = std::max(1e-3, round_ms / std::max(1.0, shape));
        const double rem = std::max(0.0, round_ms - m.t_base);
        const double denom = phi + 0.25 * static_cast<double>(d);
        if (denom > 0.0) {
            m.t_verify = rem / denom;
            m.t_draft = 0.25 * m.t_verify;
        } else {
            m.t_verify = 0.15 * m.t_base;
            m.t_draft = 0.0;
        }
        m.n = 1.0;
    } else {
        const double dd = static_cast<double>(d);
        const double pred = m.t_base + dd * m.t_draft + phi * m.t_verify;
        const double res = round_ms - pred;
        const double delta = std::max(kMonoHuberFloorMs, kMonoHuberRel * std::max(1e-3, pred));
        const double clipped = std::clamp(res, -delta, delta);
        const double norm2 = 1.0 + dd * dd + phi * phi;
        const double eta = std::max(0.06, 1.0 / (m.n + 2.0));
        const double step = eta * clipped / norm2;
        m.t_base = std::max(1e-3, m.t_base + step);
        m.t_draft = std::max(0.0, m.t_draft + step * dd);
        m.t_verify = std::max(0.0, m.t_verify + step * phi);
        m.n += 1.0;
    }
    rebuild_mono_table(b);
}

void DraftPolicy::rebuild_mono_table(int b) {
    const MonoCycleModel& m = mono_[(size_t) b];
    if (m.n <= 0.0) return;
    double raw[kMaxT] = {};
    double wt[kMaxT] = {};
    for (int t = 1; t <= kMaxT; ++t) {
        const double target_steps = static_cast<double>(t - 1);
        const double param = m.t_base + target_steps * m.t_draft + verify_phi(t) * m.t_verify;
        const double nt = cost_n_[(size_t) b][(size_t) t];
        const double cw = (nt > 0.0 && cost_[(size_t) b][(size_t) t] > 0.0) ? (nt / (nt + kMonoBlendPriorN)) : 0.0;
        const double emp = std::max(
            1e-3, cost_[(size_t) b][(size_t) t] + (target_steps - cost_steps_[(size_t) b][(size_t) t]) * m.t_draft);
        raw[t - 1] = cw > 0.0 ? ((1.0 - cw) * param + cw * emp) : param;
        wt[t - 1] = nt + kMonoBlendPriorN;
    }
    double mono_out[kMaxT];
    pava_nondecreasing(raw, wt, kMaxT, mono_out);
    for (int t = 1; t <= kMaxT; ++t) {
        mono_cost_[(size_t) b][(size_t) t] = std::max(1e-3, mono_out[t - 1]);
    }
}

void DraftPolicy::compute_block_costs(int max_t, double* out_ms) const {
    const int n = std::clamp(max_t, 1, kMaxT);
    const MonoCycleModel& m = mono_[(size_t) bk_];
    if (fixed_ || !mono_policy_ || m.n <= 0.0) {
        for (int t = 1; t <= n; ++t) {
            out_ms[t - 1] = cost_ms(t);
            if (t > 1) out_ms[t - 1] = std::max(out_ms[t - 1], out_ms[t - 2]);
        }
        return;
    }
    const double base_1 = std::max(1e-3, m.t_base + m.t_draft);
    const bool steep_verify = (m.t_verify / base_1) >= 0.14;
    double param_arr[kMaxT] = {};
    double raw[kMaxT] = {};
    double wt[kMaxT] = {};
    int first_seen = -1;
    int last_seen = -1;
    for (int t = 1; t <= n; ++t) {
        const double param = base_1 + verify_phi(t) * m.t_verify;
        param_arr[t - 1] = param;
        const double nt = cost_n_[(size_t) bk_][(size_t) t];
        const bool has_emp = nt > 0.0 && cost_[(size_t) bk_][(size_t) t] > 0.0;
        const double cw = has_emp ? (nt / (nt + kBlockBlendPriorN)) : 0.0;
        const double emp =
            std::max(1e-3, cost_[(size_t) bk_][(size_t) t] + (1.0 - cost_steps_[(size_t) bk_][(size_t) t]) * m.t_draft);
        if (has_emp) {
            raw[t - 1] = (1.0 - cw) * param + cw * emp;
            if (first_seen < 0) first_seen = t - 1;
            last_seen = t - 1;
        } else if (last_seen >= 0) {
            // Anchor unmeasured wider sizes to the last measured level so an expensive measured width never pools
            // flat with a lower unmeasured parametric prediction under PAVA (and a cheap measured width has no cliff).
            const double param_step = param - param_arr[last_seen];
            const double linear_step = (steep_verify && last_seen >= 1)
                ? (std::max(0.0, (raw[last_seen] - raw[first_seen]) / static_cast<double>(std::max(1, last_seen - first_seen))) *
                   static_cast<double>(t - 1 - last_seen))
                : 0.0;
            raw[t - 1] = std::max(1e-3, raw[last_seen] + std::max(param_step, linear_step));
        } else {
            raw[t - 1] = param;
        }
        wt[t - 1] = nt + kBlockBlendPriorN;
    }
    if (first_seen > 0) {
        for (int i = 0; i < first_seen; ++i) {
            raw[i] = std::max(1e-3, raw[first_seen] - (param_arr[first_seen] - param_arr[i]));
        }
    }
    double mono_out[kMaxT] = {};
    pava_nondecreasing(raw, wt, n, mono_out);
    for (int t = 1; t <= n; ++t) out_ms[t - 1] = std::max(1e-3, mono_out[t - 1]);
}

double DraftPolicy::block_cost_ms(int t) const {
    t = std::clamp(t, 1, kMaxT);
    double c[kMaxT] = {};
    compute_block_costs(t, c);
    return c[t - 1];
}

double DraftPolicy::cycle_time_ms(int verify_rows, int draft_steps) const {
    const int B = std::clamp(verify_rows, 1, kCopyMaxRows);
    const int d = draft_steps >= 0 ? draft_steps : (B - 1);
    const MonoCycleModel& m = mono_[(size_t) bk_];
    if (!mono_policy_ || fixed_ || m.n <= 0.0) {
        return B <= kMaxT ? cost_ms(B) : wide_cost_ms(B);
    }
    return std::max(1e-3, m.t_base + static_cast<double>(d) * m.t_draft + verify_phi(B) * m.t_verify);
}

void DraftPolicy::observe_cycle(int verify_rows, int draft_steps, double round_ms) {
    update_mono_model(bk_, verify_rows, draft_steps, round_ms);
}

int DraftPolicy::bucket(int match) {
    return match < 6 ? 0 : match < 12 ? 1 : match < 24 ? 2 : 3;
}

double DraftPolicy::lookup_rate(int match) const {
    const int b = bucket(match);
    return (ok_[b] + kPriorN * kPriorQ[b]) / (ok_[b] + bad_[b] + kPriorN);
}

double DraftPolicy::cost_ms(int t) const {
    t = std::clamp(t, 1, kMaxT);
    if (!fixed_ && mono_policy_ && mono_[bk_].n > 0.0 && mono_cost_[bk_][t] > 0.0) return mono_cost_[bk_][t];
    if (cost_n_[bk_][t] > 0) return cost_[bk_][t];
    // scale from the nearest measured size below: a round's fixed part flattens the measured curve at its small end,
    // and scaled from there the wider sizes came out too dear to be tried (Gyro-M on the RX 9060 XT: 46 ms at one
    // token, 57 at four, the six guessed at 98 against its 74)
    for (int u = t - 1; u >= 1 && !scale_all_; --u)
        if (cost_n_[bk_][u] > 0) return cost_[bk_][u] * kShape[t] / kShape[u];
    // none below: scale from the measured sizes, weighting each by how often it was seen
    double num = 0.0, den = 0.0;
    for (int u = 1; u <= kMaxT; ++u)
        if (cost_n_[bk_][u] > 0) {
            const double w = std::min(cost_n_[bk_][u], 20.0);
            num += w * cost_[bk_][u] * kShape[t] / kShape[u];
            den += w;
        }
    return den > 0 ? num / den : kShape[t];
}

bool DraftPolicy::stale(int t) const { return !fixed_ && cost_n_[bk_][t] > 0 && rounds_ - last_[bk_][t] > kStaleRounds; }

bool DraftPolicy::solo_guarded() const {
    if (fixed_ || cost_n_[bk_][1] < kProbes || !(cost_[bk_][1] > 0.0) || spec_n_[bk_] < kSoloGuardMinRounds)
        return false;
    return spec_rate_[bk_] < (1.0 / cost_[bk_][1]) * kSoloGuardFloor;
}

bool DraftPolicy::skip_mtp_draft() const {
    if (fixed_) return false;
    if (solo_guarded()) return !solo_recovery_probe();
    // Low-acceptance regime (e.g. external Loop adapter or low-acceptance weights): once kSoloGuardMinRounds
    // speculative rounds are observed, collect kProbes clean Solo (T=1) rounds so solo_guarded() decides in one pass.
    const bool low_acc = (dq_n_ >= 4.0 && draft_q_mean() < 0.70) || wasted_t1_[(size_t) bk_] >= 4.0;
    return cost_n_[bk_][1] < kProbes && spec_n_[bk_] >= kSoloGuardMinRounds && low_acc;
}

bool DraftPolicy::skip_df2_draft() const {
    if (fixed_) return false;
    if (solo_guarded()) return !solo_recovery_probe();
    const bool low_acc =
        (df2_rounds_ >= kDf2SoloMinRounds && df2_draft_q_mean() < kDf2SoloProbeQ) || wasted_t1_[(size_t) bk_] >= 4.0;
    return cost_n_[bk_][1] < kProbes && spec_n_[bk_] >= kSoloGuardMinRounds && low_acc;
}

bool DraftPolicy::explore_probe() const {
    if (fixed_ || rounds_ < (double) kExplorePeriod) return false;
    return ((uint64_t) rounds_ % (uint64_t) kExplorePeriod) == 0u;
}

bool DraftPolicy::explore_verify_probe() const {
    if (fixed_ || rounds_ < (double) kExplorePeriod) return false;
    return ((uint64_t) rounds_ % (uint64_t) kExplorePeriod) <= 1u;
}

bool DraftPolicy::solo_recovery_probe() const {
    if (fixed_ || rounds_ < (double) kSoloProbePeriod) return false;
    return ((uint64_t) rounds_ % (uint64_t) kSoloProbePeriod) == 0u;
}

bool DraftPolicy::solo_recovery_verify_probe() const {
    if (fixed_ || rounds_ < (double) kSoloProbePeriod) return false;
    return ((uint64_t) rounds_ % (uint64_t) kSoloProbePeriod) <= 1u;
}

void DraftPolicy::observe_spec_rate(int t, int accepted, double round_ms, bool wasted_t1) {
    if (fixed_ || (t < 2 && !wasted_t1) || !(round_ms > 0.0)) return;
    const double rate = (double) (std::max(0, accepted) + 1) / round_ms;
    double alpha = spec_n_[bk_] > 0.0 ? std::max(kCostAlpha, 1.0 / (spec_n_[bk_] + 1.0)) : 1.0;
    if (solo_guarded() && t >= 2) alpha = std::max(alpha, kSoloRecoveryAlpha);
    spec_rate_[bk_] = spec_n_[bk_] > 0.0 ? (1.0 - alpha) * spec_rate_[bk_] + alpha * rate : rate;
    spec_n_[bk_] += 1.0;
}

double DraftPolicy::mtp_tokens(int t) const {
    if (mtp_n_[t] > 0) return mtp_tok_[t];
    return prior_tokens(t);
}

double DraftPolicy::expected_neural_tokens(int t) const {
    return mtp_tokens(std::clamp(t, 1, kMaxT));
}

double DraftPolicy::expected_block_tokens(int t) const {
    t = std::clamp(t, 1, kMaxT);
    if (df2_n_[(size_t) t] > 0.0) return df2_tok_[(size_t) t];
    return 1.0 + kDf2DraftPrior * static_cast<double>(t - 1);
}

namespace {
constexpr int kWideTierRows[DraftPolicy::kWideTiers] = {32, 48, 64};

int wide_tier_of(int rows) {
    if (rows <= 36) return 0;
    if (rows <= 54) return 1;
    return 2;
}
}  // namespace

double DraftPolicy::wide_cost_ms(int rows) const {
    rows = std::clamp(rows, 1, kCopyMaxRows);
    if (rows <= kMaxT) return cost_ms(rows);
    // Build monotone anchors starting at kMaxT plus any measured wide tiers (32, 48, 64).
    int anchor_r[kWideTiers + 1] = {kMaxT};
    double anchor_c[kWideTiers + 1] = {cost_ms(kMaxT)};
    int na = 1;
    for (int i = 0; i < kWideTiers; ++i) {
        if (wide_n_[bk_][i] > 0.0 && wide_cost_[bk_][i] > 0.0) {
            anchor_r[na] = kWideTierRows[i];
            anchor_c[na] = std::max(anchor_c[na - 1], wide_cost_[bk_][i]);
            ++na;
        }
    }
    for (int i = 1; i < na; ++i) {
        if (rows <= anchor_r[i]) {
            const double frac = double(rows - anchor_r[i - 1]) / double(anchor_r[i] - anchor_r[i - 1]);
            return anchor_c[i - 1] + frac * (anchor_c[i] - anchor_c[i - 1]);
        }
    }
    // Extrapolate past the highest measured anchor using this device's measured marginal per-row verify cost.
    const int ref_t = std::max(2, max_t_);
    const double c1 = cost_ms(1);
    const double cr = cost_ms(ref_t);
    const double base_slope = cr > c1 ? (cr - c1) / double(ref_t - 1) : (c1 * 0.25);
    const double wide_slope = na >= 2
        ? std::max(0.01, (anchor_c[na - 1] - anchor_c[na - 2]) / double(anchor_r[na - 1] - anchor_r[na - 2]))
        : std::max(0.01, base_slope * 0.75);
    return anchor_c[na - 1] + wide_slope * double(rows - anchor_r[na - 1]);
}

double DraftPolicy::wide_lookup_rate(int match, bool contiguous) const {
    const double base_q = match >= 48
        ? (long_ok_ + kPriorN * 0.98) / (long_ok_ + long_bad_ + kPriorN)
        : lookup_rate(match);
    if (!contiguous) return std::clamp(base_q, 0.0, 0.995);
    const double contig_q = (contig_ok_ + kPriorN * 0.96) / (contig_ok_ + contig_bad_ + kPriorN);
    return std::clamp(0.65 * base_q + 0.35 * contig_q, 0.0, 0.995);
}

bool DraftPolicy::wide_needs_probe(int rows) const {
    if (fixed_ || rows <= kMaxT) return false;
    const int tier = wide_tier_of(std::clamp(rows, kMaxT + 1, kCopyMaxRows));
    return wide_n_[bk_][tier] < kProbes;
}

void DraftPolicy::observe_wide(bool is_copy, int rows, int accepted, int match, double round_ms, int draft_steps) {
    rows = std::clamp(rows, 1, kCopyMaxRows);
    const int d_steps = draft_steps >= 0 ? draft_steps : (is_copy && rows > kMaxT ? 0 : (rows - 1));
    if (rows <= kMaxT) {
        observe(is_copy, rows, accepted, match, round_ms, d_steps);
    } else {
        if (round_ms > 0.0 && !fixed_) {
            const int tier = wide_tier_of(rows);
            const double scaled = round_ms * (double) kWideTierRows[tier] / (double) rows;
            const double alpha = wide_n_[bk_][tier] > 0.0 ? std::max(kCostAlpha, 1.0 / (wide_n_[bk_][tier] + 1.0)) : 1.0;
            wide_cost_[bk_][tier] = wide_n_[bk_][tier] > 0.0
                ? (1.0 - alpha) * wide_cost_[bk_][tier] + alpha * scaled
                : scaled;
            wide_n_[bk_][tier] += 1.0;
            update_mono_model(bk_, rows, d_steps, round_ms);
        }
        rounds_ += 1.0;
        if (is_copy) {
            const int b = bucket(match);
            ok_[b] = kDecay * ok_[b] + accepted;
            bad_[b] = kDecay * bad_[b] + (accepted < rows - 1 ? 1.0 : 0.0);
        }
    }
    if (is_copy) {
        const double cut = accepted < rows - 1 ? 1.0 : 0.0;
        if (match >= 48) {
            long_ok_ = kDecay * long_ok_ + accepted;
            long_bad_ = kDecay * long_bad_ + cut;
        }
        if (match >= 6) {
            contig_ok_ = kDecay * contig_ok_ + accepted;
            contig_bad_ = kDecay * contig_bad_ + cut;
        }
    }
}

DraftPolicy::Pick DraftPolicy::choose(int t_mtp, int lookup_k, int match) const {
    Pick p;
    p.t = std::clamp(t_mtp, 1, max_t_);
    if (lookup_k <= 0) return p;
    const double mtp_base = mtp_tokens(p.t) / cost_ms(p.t);
    const double base = (solo_guarded() && cost_[bk_][1] > 0.0) ? std::max(mtp_base, 1.0 / cost_[bk_][1]) : mtp_base;
    const double q = lookup_rate(match);
    double e = 1.0, qi = 1.0, best = 0.0;
    int best_t = 0;
    for (int k = 1; k <= std::min(lookup_k, max_t_ - 1); ++k) {
        qi *= q;
        e += qi;
        const double r = e / cost_ms(k + 1);
        if (r > best) { best = r; best_t = k + 1; }
    }
    const int t_full = std::min(lookup_k, max_t_ - 1) + 1;
    if (best_t > 0 && best > base * (1.0 + margin_)) {
        p.lookup = true;
        p.t = best_t;
        // a wider size whose cost has gone stale is re-measured, so one slow stretch cannot price it out for good
        if (best_t < t_full && q >= 0.85 && stale(t_full)) p.t = t_full;
        return p;
    }
    // a guessed cost can keep the policy from ever measuring a size: the first few times a confident lookup would
    // need a size not measured yet, it is tried (verification keeps the output; only the one round's speed is at stake)
    if (!fixed_ && !solo_guarded() && t_full > p.t && (cost_n_[bk_][t_full] < kProbes || stale(t_full)) && q >= 0.85) {
        p.lookup = true;
        p.t = t_full;
    }
    return p;
}

void DraftPolicy::observe(bool lookup, int t, int accepted, int match, double round_ms, int draft_steps) {
    t = std::clamp(t, 1, kMaxT);
    const bool wasted_t1 = !lookup && t == 1 && draft_steps > 0;
    const int d_steps = draft_steps >= 0 ? draft_steps : (t - 1);
    if (round_ms > 0) {
        if (!wasted_t1) {
            add_cost(t, round_ms, d_steps);
            update_mono_model(bk_, t, d_steps, round_ms);
        }
        observe_spec_rate(t, accepted, round_ms, wasted_t1);
    }
    if (wasted_t1 && !fixed_) wasted_t1_[(size_t) bk_] += 1.0;
    rounds_ += 1.0;
    if (lookup) {
        const int b = bucket(match);
        ok_[b] = kDecay * ok_[b] + accepted;
        bad_[b] = kDecay * bad_[b] + (accepted < t - 1 ? 1.0 : 0.0);
    } else if (draft_steps == 1) {
        const double got = accepted + 1.0;
        df2_tok_[(size_t) t] =
            df2_n_[(size_t) t] > 0.0 ? (1.0 - kTokAlpha) * df2_tok_[(size_t) t] + kTokAlpha * got : got;
        df2_n_[(size_t) t] += 1.0;
    } else if (draft_steps != 0) {
        const double got = accepted + 1.0;
        mtp_tok_[t] = mtp_n_[t] > 0 ? (1.0 - kTokAlpha) * mtp_tok_[t] + kTokAlpha * got : got;
        mtp_n_[t] += 1.0;
    }
}

// The draft layer's probability is not the model's: the calibration is the accepted drafts over the probabilities
// of the drafts tested (a draft is tested only while those before it held, so each ratio is conditional on them)
double DraftPolicy::draft_q(float p) const {
    const double calib = (dq_ok_ + kPriorN * kDraftPrior) / (dq_p_ + kPriorN * kDraftPrior);
    return std::clamp((double) p * calib, 0.0, 1.0);
}

double DraftPolicy::draft_q_at(float p, int depth) const {
    const double global_calib = (dq_ok_ + kPriorN * kDraftPrior) / (dq_p_ + kPriorN * kDraftPrior);
    double calib = global_calib;
    if (depth >= 0 && depth < kMaxT && dq_n_d_[(size_t) depth] > 0.0) {
        const double prior_p = kDepthPriorN * kDraftPrior;
        calib = (dq_ok_d_[(size_t) depth] + prior_p * global_calib) /
                (dq_p_d_[(size_t) depth] + prior_p);
    }
    return std::clamp((double) p * calib, 0.0, 1.0);
}

double DraftPolicy::draft_q_mean() const { return (dq_ok_ + kPriorN * kDraftPrior) / (dq_n_ + kPriorN); }

double DraftPolicy::df2_draft_q_mean() const {
    return (df2_dq_ok_ + kPriorN * kDf2DraftPrior) / (df2_dq_n_ + kPriorN);
}

double DraftPolicy::draft_q_mean_at(int depth) const {
    const double global_mean = draft_q_mean();
    if (depth >= 0 && depth < kMaxT && dq_n_d_[(size_t) depth] > 0.0) {
        return (dq_ok_d_[(size_t) depth] + kDepthPriorN * global_mean) /
               (dq_n_d_[(size_t) depth] + kDepthPriorN);
    }
    return global_mean;
}

// A window of t tokens, expecting `expected` committed tokens, whose drafts hold with probability `held`: does one
// more draft of acceptance q raise its tokens per ms?  Yes when the marginal tokens over the marginal ms beat the
// window's rate (the greedy step of a ratio).  A size whose cost is only a guess is measured instead, when likely.
bool DraftPolicy::mtp_step_pays(int t, double held, double q, double expected) const {
    if (t + 1 > max_t_) return false;
    const double gain = held * q;
    if (!fixed_ && (cost_n_[bk_][t + 1] < kProbes || stale(t + 1))) {
        if (gain >= kProbeHeld) return true;
        // If a wider size u > t + 1 is already measured (e.g. T=4 measured while T=3 was rarely hit directly), its
        // cost bounds cost_ms(t + 1) from above; accept when even that full jump is paid for by this single draft.
        for (int u = t + 2; u <= max_t_; ++u) {
            if (cost_n_[bk_][u] >= kProbes && !stale(u)) {
                const double dc_step = (cost_ms(u) - cost_ms(t)) / (double) (u - t);
                return dc_step <= 0.0 ? gain > 0.0 : gain / dc_step > expected / cost_ms(t);
            }
        }
        return false;
    }
    const double dc = cost_ms(t + 1) - cost_ms(t);
    if (dc <= 0.0) return gain > 0.0;   // measured no dearer: the tokens come free
    if (gain / dc > expected / cost_ms(t)) return true;
    // the cost-aware window: the cost is not convex (with experts in RAM a window of 3 can cost about one of 2), so a
    // draft that does not pay alone is kept when it and one more as likely to hold would
    if (!cost_aware() || t + 2 > max_t_ || (!fixed_ && (cost_n_[bk_][t + 2] < kProbes || stale(t + 2)))) return false;
    const double dc2 = cost_ms(t + 2) - cost_ms(t);
    return dc2 > 0.0 && (gain + gain * q) / dc2 > expected / cost_ms(t);
}

int DraftPolicy::mtp_window(const float* probs, int max_t) const {
    max_t = std::clamp(max_t, 1, max_t_);
    if (solo_guarded()) {
        return (solo_recovery_verify_probe() && max_t >= 2 && draft_q_at(probs[0], 0) > 0.0) ? 2 : 1;
    }
    int t = 1;
    double held = 1.0, expected = 1.0;
    while (t < max_t) {
        const double q = draft_q_at(probs[t - 1], t - 1);
        if (q <= 0.0 || !mtp_step_pays(t, held, q, expected)) break;
        expected += held * q;
        held *= q;
        ++t;
    }
    if (t < max_t && explore_probe() && draft_q_at(probs[t - 1], t - 1) > 0.0) ++t;
    return t;
}

bool DraftPolicy::mtp_extend(const float* probs, int n, int max_t) const {
    max_t = std::clamp(max_t, 1, max_t_);
    if (n < 0 || n + 1 >= max_t) return false;
    if (solo_guarded()) {
        return solo_recovery_probe() && n == 0 && max_t >= 2;
    }
    double held = 1.0, expected = 1.0;
    for (int t = 1; t <= n; ++t) {   // the drafts made must pay first, each at its own probability
        const double q = draft_q_at(probs[t - 1], t - 1);
        if (q <= 0.0 || !mtp_step_pays(t, held, q, expected)) return false;
        expected += held * q;
        held *= q;
    }
    const double next_q = draft_q_mean_at(n);
    if (mtp_step_pays(n + 1, held, next_q, expected)) return true;
    return explore_probe() && next_q > 0.0;
}

void DraftPolicy::observe_mtp_drafts(const float* probs, int t, int accepted) {
    dq_ok_ *= kDecay;
    dq_p_ *= kDecay;
    dq_n_ *= kDecay;
    for (int d = 0; d < t - 1 && d <= accepted; ++d) {   // tested: reached while the drafts before it held
        const double pd = std::clamp((double) probs[d], 0.0, 1.0);
        const double ok = d < accepted ? 1.0 : 0.0;
        dq_n_ += 1.0;
        dq_p_ += pd;
        dq_ok_ += ok;
        if (d < kMaxT) {
            // Decay per-depth counts only when that depth is reached, so deeper block-drafter slots (d >= 3)
            // retain their learned conditional calibration instead of decaying back to the shallow-slot prior.
            dq_ok_d_[(size_t) d] = dq_ok_d_[(size_t) d] * kDecay + ok;
            dq_p_d_[(size_t) d] = dq_p_d_[(size_t) d] * kDecay + pd;
            dq_n_d_[(size_t) d] = dq_n_d_[(size_t) d] * kDecay + 1.0;
        }
    }
}

double DraftPolicy::df2_draft_q_at(float p, int depth) const {
    const double global_calib =
        (df2_dq_ok_ + kPriorN * kDf2DraftPrior) / (df2_dq_p_ + kPriorN * kDf2PriorMeanP);
    double calib = global_calib;
    if (depth >= 0 && depth < kMaxT && df2_dq_n_d_[(size_t) depth] > 0.0) {
        const double prior_p = kDepthPriorN * kDf2PriorMeanP;
        calib = (df2_dq_ok_d_[(size_t) depth] + prior_p * global_calib) /
                (df2_dq_p_d_[(size_t) depth] + prior_p);
    }
    return std::clamp(static_cast<double>(p) * calib, 0.0, 1.0);
}

int DraftPolicy::block_window(const float* probs, int max_t, double fallback_conf) const {
    max_t = std::clamp(max_t, 1, kMaxT);
    if (max_t <= 1 || probs == nullptr) return 1;
    if (solo_guarded()) {
        if (!solo_recovery_verify_probe()) return 1;
        return std::clamp(df2_window(probs, max_t, fallback_conf), 1, max_t);
    }
    const int fb_t = std::clamp(df2_window(probs, max_t, fallback_conf), 1, max_t);
    const bool has_costs = fixed_ || (mono_policy_ && mono_[static_cast<size_t>(bk_)].n >= 4.0);
    if (df2_rounds_ < kDf2WarmRounds || !has_costs) {
        return fb_t;
    }
    double c[kMaxT] = {};
    compute_block_costs(max_t, c);
    int cap_t = max_t;
    if (!fixed_ && fallback_conf >= 0.65 && max_t >= 2) {
        const int ref_t = std::min(max_t, 4);
        const double per_row_rel =
            (c[ref_t - 1] - c[0]) / (static_cast<double>(ref_t - 1) * std::max(1e-3, c[0]));
        if (per_row_rel >= 0.09) cap_t = std::min(cap_t, fb_t);
    }
    double e_arr[kMaxT] = {};
    double h_arr[kMaxT] = {};
    e_arr[0] = 1.0;
    h_arr[0] = 1.0;
    int reach_t = 1;
    for (int t = 2; t <= cap_t; ++t) {
        const double q = df2_draft_q_at(probs[t - 2], t - 2);
        if (q <= 0.0) break;
        e_arr[t - 1] = e_arr[t - 2] + h_arr[t - 2] * q;
        h_arr[t - 1] = h_arr[t - 2] * q;
        reach_t = t;
    }
    const int anchor_t = std::min(fb_t, reach_t);
    // For all-GPU-resident block verification (fallback_conf <= 0.15), avoid collapsing below T=4 when the selector
    // confidence already reaches >= 4 rows: short T=2..3 windows under-utilize parallel block drafting and can trap
    // tight-VRAM graph snapping into narrow widths before wide-window costs are measured.
    const int min_t = (fallback_conf <= 0.15 && anchor_t >= 4) ? 4 : 1;
    // Anchor at the slot-aware fallback width with a 1.5% hysteresis margin so noisy round timings do not trigger
    // gratuitous width switches or SYCL graph captures when the fallback width is already near-optimal.
    int best_t = anchor_t;
    double best_rate = (e_arr[anchor_t - 1] / c[anchor_t - 1]) * 1.015;
    for (int t = min_t; t <= reach_t; ++t) {
        const double rate = e_arr[t - 1] / c[t - 1];
        if (rate > best_rate) {
            best_rate = rate;
            best_t = t;
        }
    }
    if (!fixed_ && best_t < cap_t && explore_probe()) {
        const double q_next = df2_draft_q_at(probs[best_t - 1], best_t - 1);
        if (q_next > 0.0) ++best_t;
    }
    return best_t;
}

void DraftPolicy::observe_df2_drafts(const float* probs, int t, int accepted) {
    if (probs == nullptr || t <= 1) return;
    df2_rounds_ += 1.0;
    df2_dq_ok_ *= kDecay;
    df2_dq_p_ *= kDecay;
    df2_dq_n_ *= kDecay;
    const int max_d = std::min(t - 1, kMaxT);
    for (int d = 0; d < max_d && d <= accepted; ++d) {
        const double pd = std::clamp(static_cast<double>(probs[d]), 0.0, 1.0);
        const double ok = d < accepted ? 1.0 : 0.0;
        df2_dq_n_ += 1.0;
        df2_dq_p_ += pd;
        df2_dq_ok_ += ok;
        df2_dq_ok_d_[(size_t) d] = df2_dq_ok_d_[(size_t) d] * kDecay + ok;
        df2_dq_p_d_[(size_t) d] = df2_dq_p_d_[(size_t) d] * kDecay + pd;
        df2_dq_n_d_[(size_t) d] = df2_dq_n_d_[(size_t) d] * kDecay + 1.0;
    }
}

double DraftPolicy::chain_rate(int match) const {
    // prior: a chained draft is a lookup continuing the MTP's drafts - weaker evidence than a plain match of that length
    constexpr double kChainPrior[kBuckets] = {0.45, 0.65, 0.8, 0.9};
    const int b = bucket(match);
    return (cok_[b] + kPriorN * kChainPrior[b]) / (cok_[b] + cbad_[b] + kPriorN);
}

int DraftPolicy::chain(int t_mtp, double p_mtp, int k_avail, int match) const {
    t_mtp = std::clamp(t_mtp, 1, max_t_);
    const int kmax = std::min(k_avail, max_t_ - t_mtp);
    if (kmax <= 0) return 0;
    const double e0 = mtp_tokens(t_mtp), base = e0 / cost_ms(t_mtp), c = chain_rate(match);
    p_mtp = std::clamp(p_mtp, 0.0, 1.0);
    double gain = 0.0, ci = 1.0, best = 0.0;
    int best_k = 0;
    for (int k = 1; k <= kmax; ++k) {
        ci *= c;
        gain += ci;
        const double r = (e0 + p_mtp * gain) / cost_ms(t_mtp + k);
        if (r > best) { best = r; best_k = k; }
    }
    const int t_full = t_mtp + kmax;
    if (best_k > 0 && best > base * (1.0 + margin_)) {
        // As choose(): a profitable shorter chain must not keep a stale full size from being measured again.
        if (best_k < kmax && p_mtp * c >= 0.6 && stale(t_full)) return kmax;
        return best_k;
    }
    // as choose(): a size whose cost is only guessed is tried a few times when the continuation looks likely
    if (!fixed_ && (cost_n_[bk_][t_full] < kProbes || stale(t_full)) && p_mtp * c >= 0.6) return kmax;
    return 0;
}

void DraftPolicy::observe_chain(int t_mtp, int k, int accepted, int match, double round_ms) {
    const int t = std::clamp(t_mtp + k, 1, kMaxT);
    if (round_ms > 0) {
        const int mtp_steps = std::max(0, t_mtp - 1);
        add_cost(t, round_ms, mtp_steps);
        update_mono_model(bk_, t, mtp_steps, round_ms);
        observe_spec_rate(t, accepted, round_ms);
    }
    rounds_ += 1.0;
    // the MTP part is an ordinary MTP window as far as its own drafts go
    const int mtp_acc = std::min(accepted, t_mtp - 1);
    const double got = mtp_acc + 1.0;
    mtp_tok_[t_mtp] = mtp_n_[t_mtp] > 0 ? (1.0 - kTokAlpha) * mtp_tok_[t_mtp] + kTokAlpha * got : got;
    mtp_n_[t_mtp] += 1.0;
    if (accepted < t_mtp - 1) return;   // the chain was never reached: it says nothing about the lookup
    const int b = bucket(match), ok = accepted - (t_mtp - 1);
    cok_[b] = kDecay * cok_[b] + ok;
    cbad_[b] = kDecay * cbad_[b] + (ok < k ? 1.0 : 0.0);
}

// ---------------------------------------------------------------------------------------------------- fixed costs

void DraftPolicy::set_fixed_costs(const double* ms, int n, int bucket) {
    if (!fixed_ && !live_saved_) {   // the live costs at this point: start_calibration() may hand them back
        live_cost_ = cost_;
        live_n_ = cost_n_;
        live_steps_ = cost_steps_;
        live_saved_ = true;
    }
    fixed_ = true;
    held_table_ = false;
    if (ms == nullptr || n <= 0) return;
    bucket = std::clamp(bucket, 0, kCtxBuckets - 1);
    fixed_n_[(size_t) bucket] = std::min(n, kMaxT);
    for (int t = 1; t <= kMaxT; ++t) {   // the table replaces what was measured; sizes past its end scale from it
        const bool in = t <= n && ms[t - 1] > 0.0;
        cost_[(size_t) bucket][(size_t) t] = in ? ms[t - 1] : 0.0;
        cost_n_[(size_t) bucket][(size_t) t] = in ? 1e6 : 0.0;
        cost_steps_[(size_t) bucket][(size_t) t] = in ? static_cast<double>(t - 1) : 0.0;
        learned_[(size_t) bucket][(size_t) t] = cost_[(size_t) bucket][(size_t) t];
    }
}

void DraftPolicy::request_start() {
    const auto now = std::chrono::steady_clock::now();
    if (!seen_request_ || std::chrono::duration<double>(now - last_end_).count() >= kIdleS) busy_since_ = now;
    seen_request_ = true;
}

void DraftPolicy::request_end() { last_end_ = std::chrono::steady_clock::now(); }

// The price of every size of a table in use: a real size its real rounds' median; a size real requests have not
// reached its learned cost x the mean (real / learned) of the real sizes of 2 or more rows (size 1 stays); then more
// rows never cost less, an inversion repaired from the trusted side (upstream 9448501635)
void DraftPolicy::apply_table() {
    if (!fixed_) return;   // a held table: cost_ is the live cost, not touched
    for (int k = 0; k < kCtxBuckets; ++k) {
        const int n = fixed_n_[(size_t) k];
        if (n <= 0) continue;
        auto& c = cost_[(size_t) k];
        const unsigned real = real_[(size_t) k];
        double sum = 0.0;
        int cnt = 0;
        for (int t = 2; t <= n; ++t)
            if ((real >> (t - 1) & 1u) && learned_[(size_t) k][(size_t) t] > 0.0) {
                sum += real_cost_[(size_t) k][(size_t) t] / learned_[(size_t) k][(size_t) t];
                ++cnt;
            }
        const double r = cnt > 0 ? sum / cnt : 1.0;
        for (int t = 1; t <= n; ++t)
            c[(size_t) t] = (real >> (t - 1) & 1u) ? real_cost_[(size_t) k][(size_t) t] : learned_[(size_t) k][(size_t) t] * (t >= 2 ? r : 1.0);
        for (int t = n - 1; t >= 1; --t) {
            const bool real_t = real >> (t - 1) & 1u, real_next = real >> t & 1u;
            if (c[(size_t) t] > c[(size_t) t + 1] && (!real_t || real_next)) c[(size_t) t] = c[(size_t) t + 1];
        }
        for (int t = 2; t <= n; ++t) c[(size_t) t] = std::max(c[(size_t) t], c[(size_t) t - 1]);
    }
}

void DraftPolicy::start_calibration(const CostFile& cf) {
    reqs_ = std::max(cf.reqs, 0);
    real_ = cf.real;
    cal_ = cf.cal;
    real_cost_ = cf.real_cost;
    for (int k = 0; k < kCtxBuckets; ++k)   // a mark without a cost (a damaged file) is no mark
        for (int t = 1; t <= kMaxT; ++t)
            if ((real_[(size_t) k] >> (t - 1) & 1u) && !(real_cost_[(size_t) k][(size_t) t] > 0.0)) real_[(size_t) k] &= ~(1u << (t - 1));
    apply_table();
    calib_dirty_ = false;
    calib_on_ = false;
    for (int k = 0; k < kCtxBuckets; ++k)
        for (int t = 1; t <= fixed_n_[(size_t) k]; ++t)
            if (!(real_[(size_t) k] >> (t - 1) & 1u)) calib_on_ = true;
    // not calibrated: live costs decide, as without a table, until kCalibReqs requests have collected real rounds
    if (calib_on_ && reqs_ < kCalibReqs && fixed_ && live_saved_) hold_table();
}

void DraftPolicy::start_passive(const CostFile& cf, int n) {
    passive_ = true;
    // every context bucket (upstream builds bucket 0 alone: its cost-aware buckets are opt-in, XeStrata's run from
    // 6K tokens by default); a bucket no request reaches gets no table and takes the nearest one's (fill_bucket)
    real_ = cf.real;
    cal_ = cf.cal;
    real_cost_ = cf.real_cost;
    learned_ = {};
    fixed_n_.fill(std::clamp(n, 1, kMaxT));
    for (int k = 0; k < kCtxBuckets; ++k)
        for (int t = 1; t <= kMaxT; ++t)   // a mark without a cost, or past the table's length, is no mark
            if ((real_[(size_t) k] >> (t - 1) & 1u) && (!(real_cost_[(size_t) k][(size_t) t] > 0.0) || t > fixed_n_[(size_t) k]))
                real_[(size_t) k] &= ~(1u << (t - 1));
    reqs_ = std::max(cf.reqs, 0);
    held_table_ = true;
    fixed_ = false;
    calib_on_ = true;
    calib_dirty_ = false;
}

void DraftPolicy::take_over_passive() {
    const int bk_was = bk_;
    for (int k = 0; k < kCtxBuckets; ++k) {
        bool seen = real_[(size_t) k] != 0u;
        for (int t = 1; t <= kMaxT && !seen; ++t) seen = cost_n_[(size_t) k][(size_t) t] > 0;
        if (!seen) {   // no request reached this context length: no table of its own
            fixed_n_[(size_t) k] = 0;
            real_[(size_t) k] = 0u;
            cal_[(size_t) k] = {};
            continue;
        }
        for (int t = 1; t <= fixed_n_[(size_t) k]; ++t) {
            double v;
            if (real_[(size_t) k] >> (t - 1) & 1u) v = real_cost_[(size_t) k][(size_t) t];         // a real size: its own
            else if (cost_n_[(size_t) k][(size_t) t] > 0 && cost_[(size_t) k][(size_t) t] > 0.0) v = cost_[(size_t) k][(size_t) t];   // live now
            else {
                bk_ = k;
                const bool mp = mono_policy_;
                mono_policy_ = false;
                v = cost_ms(t);   // never measured: the policy's own prior, as without a table
                mono_policy_ = mp;
                bk_ = bk_was;
            }
            if (!(v > 0.0)) v = t > 1 ? learned_[(size_t) k][(size_t) t - 1] : 1.0;
            learned_[(size_t) k][(size_t) t] = v;
        }
        monotone_prices(learned_[(size_t) k].data(), fixed_n_[(size_t) k], real_[(size_t) k]);
    }
    passive_ = false;
}

void DraftPolicy::hold_table() {
    for (int k = 0; k < kCtxBuckets; ++k) {
        if (fixed_n_[(size_t) k] <= 0) continue;
        cost_[(size_t) k] = live_cost_[(size_t) k];
        cost_n_[(size_t) k] = live_n_[(size_t) k];
        cost_steps_[(size_t) k] = live_steps_[(size_t) k];
    }
    fixed_ = false;
    held_table_ = true;
}

void DraftPolicy::use_table() {
    fixed_ = true;
    apply_table();
    for (int k = 0; k < kCtxBuckets; ++k) {   // a bucket without a table: emptied, it takes the nearest one's
        const int n = fixed_n_[(size_t) k];
        for (int t = 1; t <= kMaxT; ++t) {
            const bool in = t <= n && cost_[(size_t) k][(size_t) t] > 0.0;
            if (!in) cost_[(size_t) k][(size_t) t] = 0.0;
            cost_n_[(size_t) k][(size_t) t] = in ? 1e6 : 0.0;
        }
    }
    held_table_ = false;
    fill_bucket(bk_);
}

void DraftPolicy::calib_add(int bucket, int t, double ms) {
    static_assert(kCalibN <= CalAcc::kVals, "a size's rounds are all kept for the median");
    if (bucket < 0 || bucket >= kCtxBuckets || t < 1 || t > fixed_n_[(size_t) bucket]) return;
    if (real_[(size_t) bucket] >> (t - 1) & 1u) return;
    // the table is what the rounds of the first seconds of a busy run cost
    if (std::chrono::duration<double>(std::chrono::steady_clock::now() - busy_since_).count() > kFreshS) return;
    double base = learned_[(size_t) bucket][(size_t) t];
    if (!(base > 0.0) && passive_) base = cost_n_[(size_t) bucket][(size_t) t] > 0 ? cost_[(size_t) bucket][(size_t) t] : 0.0;
    CalAcc& a = cal_[(size_t) bucket][(size_t) t];
    if (a.n >= kCalibN) return;
    if (!(base > 0.0)) return;   // the first round of a size captures its window: no reference to clamp it to yet
    const double r = std::clamp(ms, kCalibLo * base, kCalibHi * base);   // one stalled round moves the price by little
    a.sum += r;
    a.vals[(size_t) a.nv++] = r;
    a.n += 1;
    calib_dirty_ = true;
}

bool DraftPolicy::calibrate(CostFile& cf, std::string& report) {
    report.clear();
    if (!calib_on_ && !calib_dirty_) return false;
    if (held_table_) ++reqs_;   // a request that ran while the table is held back
    char b[96];
    bool changed = calib_dirty_ || held_table_, replaced = false;
    for (int k = 0; k < kCtxBuckets; ++k)
        for (int t = 1; t <= fixed_n_[(size_t) k]; ++t) {
            if (real_[(size_t) k] >> (t - 1) & 1u) continue;
            CalAcc& a = cal_[(size_t) k][(size_t) t];
            if (a.n < kCalibN) continue;
            std::array<double, CalAcc::kVals> v = a.vals;
            std::sort(v.begin(), v.begin() + a.nv);
            const double med = a.nv % 2 == 1 ? v[(size_t) a.nv / 2] : 0.5 * (v[(size_t) a.nv / 2 - 1] + v[(size_t) a.nv / 2]);
            const double base = learned_[(size_t) k][(size_t) t];
            if (!(base > 0.0) || (med >= kCalibOkLo * base && med <= kCalibOkHi * base)) {
                if (base > 0.0) std::snprintf(b, sizeof b, "%s%d rows %.2f -> %.2f", report.empty() ? "" : ", ", t, base, med);
                else std::snprintf(b, sizeof b, "%s%d rows real %.2f", report.empty() ? "" : ", ", t, med);
                report += b;
                real_cost_[(size_t) k][(size_t) t] = med;
                real_[(size_t) k] |= 1u << (t - 1);
                replaced = true;
            }
            a = CalAcc{};   // priced, or disturbed (collected again)
        }
    if (replaced && fixed_) {   // the table is in use: the sizes not reached follow the real ones
        const auto before = cost_;
        apply_table();
        for (int k = 0; k < kCtxBuckets; ++k)
            for (int t = 1; t <= fixed_n_[(size_t) k]; ++t)
                if (!(real_[(size_t) k] >> (t - 1) & 1u) && std::fabs(cost_[(size_t) k][(size_t) t] - before[(size_t) k][(size_t) t]) > 0.005) {
                    std::snprintf(b, sizeof b, "%s%d rows (not real yet) %.2f -> %.2f", report.empty() ? "" : ", ", t,
                                  before[(size_t) k][(size_t) t], cost_[(size_t) k][(size_t) t]);
                    report += b;
                }
    }
    calib_dirty_ = false;
    calib_on_ = false;
    bool due = true;   // every size of every bucket a request has reached is priced (a passive bucket not reached waits for none)
    for (int k = 0; k < kCtxBuckets; ++k) {
        bool reached = !passive_ || real_[(size_t) k] != 0u;
        for (int t = 1; t <= kMaxT && !reached; ++t) reached = cost_n_[(size_t) k][(size_t) t] > 0;
        for (int t = 1; t <= fixed_n_[(size_t) k]; ++t)
            if (!(real_[(size_t) k] >> (t - 1) & 1u)) {
                calib_on_ = true;
                if (reached) due = false;
            }
    }
    // the last size is priced, or kCalibReqs requests have not reached the rest: the table decides from now on
    if (held_table_ && (due || reqs_ >= kCalibReqs)) {
        if (passive_) take_over_passive();
        use_table();
        changed = true;
        calib_on_ = false;
        for (int k = 0; k < kCtxBuckets; ++k)
            for (int t = 1; t <= fixed_n_[(size_t) k]; ++t)
                if (!(real_[(size_t) k] >> (t - 1) & 1u)) calib_on_ = true;
        if (calib_on_) report += std::string(report.empty() ? "" : ", ") + "table in use, the sizes real requests did not reach keep a scaled cost";
    }
    for (int k = 0; k < kCtxBuckets; ++k) {   // the file keeps the learned costs, the marks and the rounds so far
        const int n = fixed_n_[(size_t) k];
        cf.n[(size_t) k] = passive_ ? 0 : n;
        cf.table[(size_t) k] = learned_[(size_t) k];
        cf.real[(size_t) k] = real_[(size_t) k];
        cf.cal[(size_t) k] = cal_[(size_t) k];
        cf.real_cost[(size_t) k] = real_cost_[(size_t) k];
    }
    cf.reqs = reqs_;
    cf.fresh = passive_;
    return changed || replaced;
}

// ---------------------------------------------------------------------------------------------------- DraftCosts

std::string DraftCosts::open(DraftPolicy& p, const std::string& path, const std::string& key) {
    p_ = &p;
    path_ = path;
    std::string why;
    const std::string due = " until every window size has " + std::to_string(DraftPolicy::kCalibN) + " rounds of its own or " +
                            std::to_string(DraftPolicy::kCalibReqs) + " requests have run";
    if (!read_cost_file(path, key, file_, why)) {   // no table yet (a new engine, driver, model or setting discards it)
        file_ = CostFile{};
        file_.key = key;
        file_.fresh = true;
        p.start_passive(file_, p.top_size());
        return "draft costs: no table for this machine yet (" + path + ": " + why + "): it is built from the requests, live costs decide" + due;
    }
    if (file_.fresh) {
        p.start_passive(file_, p.top_size());
        return "draft costs: this machine's table is being built from the requests (" + path + ", " + std::to_string(file_.reqs) +
               " requests so far): live costs decide" + due;
    }
    std::string sizes;
    for (int k = 0; k < CostFile::kCtxBuckets; ++k)
        if (file_.n[(size_t) k] > 0) {
            p.set_fixed_costs(file_.table[(size_t) k].data() + 1, file_.n[(size_t) k], k);
            sizes += (sizes.empty() ? "" : ", ") + std::to_string(file_.n[(size_t) k]);
        }
    p.start_calibration(file_);
    if (p.table_held())
        return "draft costs: this machine's table is loaded (" + path + ", window sizes " + sizes + "), not used yet: live costs decide" + due;
    return "draft costs: this machine's table is used (" + path + ", window sizes " + sizes + "): the same request gives the same windows on every start";
}

std::string DraftCosts::request_end() {
    if (p_ == nullptr) return "";
    p_->request_end();
    const bool was_held = p_->table_held();
    std::string report, why;
    if (!p_->calibrate(file_, report)) return "";
    const bool saved = write_cost_file(path_, file_, why);
    std::string out;
    if (!report.empty()) out = "draft costs: " + report;
    if (was_held && !p_->table_held()) out += std::string(out.empty() ? "" : "; ") + "draft costs: the table is used from the next request on";
    if (!saved) out += std::string(out.empty() ? "" : "; ") + "draft costs: " + path_ + " not written (" + why + ")";
    return out;
}

// ---------------------------------------------------------------------------------------------------- HybridDraftController

HybridDraftController::HybridDraftController(double margin) : margin_(std::max(0.0, margin)) {}

bool HybridDraftController::enabled() noexcept {
    static const bool on = [] {
        const char* v = strata::env_get("COPY_HYBRID");
        return v == nullptr || v[0] == '\0' || std::strtol(v, nullptr, 10) != 0;
    }();
    return on;
}

bool HybridDraftController::discretize_enabled() noexcept {
    static const bool on = [] {
        const char* v = strata::env_get("NGRAM_DISCRETIZE");
        return v == nullptr || v[0] == '\0' || std::strtol(v, nullptr, 10) != 0;
    }();
    return on;
}

int HybridDraftController::discretize_copy_rows(int raw_rows, int base_rows, int max_rows) noexcept {
    if (max_rows <= 1) return 1;
    const int raw = std::min(raw_rows, max_rows);
    if (!discretize_enabled() || raw <= 2) return std::max(1, raw);
    const int base = std::clamp(base_rows, 2, std::min(DraftPolicy::kMaxT, max_rows));
    if (raw <= base) return raw;
    if (raw <= DraftPolicy::kMaxT) {
        static constexpr int kBuckets[4] = {0, 4, 8, 16};
        int picked = base;
        for (int b : kBuckets) {
            const int cand = (b == 0) ? base : b;
            if (cand <= raw && cand > picked) picked = cand;
        }
        return std::min(picked, max_rows);
    }
    static constexpr int kWideBuckets[4] = {16, 32, 48, 64};
    int picked = 16;
    for (int b : kWideBuckets) {
        if (b <= raw && b > picked) picked = b;
    }
    return std::min(picked, max_rows);
}

void HybridDraftController::record_shadow(const int32_t* cand, int n) noexcept {
    if (cooldown_ <= 0 || cand == nullptr || n <= 0) {
        shadow_len_ = 0;
        return;
    }
    shadow_len_ = std::min(n, 2);
    for (int i = 0; i < shadow_len_; ++i) shadow_cand_[i] = cand[i];
}

bool HybridDraftController::check_shadow_resume(const int32_t* emitted, int n_emitted) noexcept {
    if (cooldown_ <= 0 || shadow_len_ <= 0 || emitted == nullptr || n_emitted <= 0) {
        shadow_len_ = 0;
        return false;
    }
    bool resume = false;
    if (shadow_len_ >= 2 && n_emitted >= 2 && emitted[0] == shadow_cand_[0] && emitted[1] == shadow_cand_[1]) {
        resume = true;
    } else if (emitted[0] == shadow_cand_[0]) {
        ++shadow_hit_streak_;
        if (shadow_hit_streak_ >= 2) resume = true;
    } else {
        shadow_hit_streak_ = 0;
    }
    shadow_len_ = 0;
    if (!resume) return false;
    cooldown_ = 0;
    miss_streak_ = 0;
    shadow_hit_streak_ = 0;
    ++stats_.shadow_resumes;
    return true;
}

void HybridDraftController::reset_request() noexcept {
    copy_streak_ = 0;
    miss_streak_ = 0;
    cooldown_ = 0;
    row_cap_ = DraftPolicy::kMaxT;
    shadow_cand_[0] = -1;
    shadow_cand_[1] = -1;
    shadow_len_ = 0;
    shadow_hit_streak_ = 0;
}

bool HybridDraftController::should_probe_copy(int copy_match, bool copy_contiguous) const noexcept {
    (void) copy_contiguous;
    if (copy_match <= 0) return false;
    return cooldown_ <= 0;
}

HybridDraftController::Decision HybridDraftController::decide(const DraftPolicy& policy, const Request& req) const {
    Decision dec;
    const int max_r = std::clamp(req.max_verify_rows, 1, DraftPolicy::kCopyMaxRows);
    const int nt = std::clamp(req.neural_t, 1, std::min(max_r, DraftPolicy::kMaxT));
    const bool is_block = req.neural_kind == DrafterKind::DFlash2 || req.neural_kind == DrafterKind::BDraft2;
    const double e_neural = req.neural_expected_toks > 0.0
        ? req.neural_expected_toks
        : (req.neural_kind == DrafterKind::None
               ? 1.0
               : (is_block ? policy.expected_block_tokens(nt) : policy.expected_neural_tokens(nt)));
    const double draft_ms = (req.neural_already_ran || req.neural_kind == DrafterKind::None)
        ? 0.0
        : (req.neural_draft_ms > 0.0 ? req.neural_draft_ms : neural_draft_ema_ms_);
    const double base_neural_ms = is_block ? policy.block_cost_ms(nt) : policy.cost_ms(nt);
    const double c_neural = std::max(1e-6, base_neural_ms + draft_ms);
    const double r_neural = e_neural / c_neural;

    dec.use_copy = false;
    dec.skip_neural = false;
    dec.window_rows = nt;
    dec.expected_tok_per_ms = r_neural;

    if (!enabled() || req.copy_k <= 0 || max_r < 2 || !should_probe_copy(req.copy_match, req.copy_contiguous))
        return dec;

    // Escalation ladder: 16 rows on cold short matches, 32 after 1 confirmed streak or match >= 16, 64 on sustained
    // streaks or strong matches (>= 24), preventing 64-row verify penalties on accidental free-generation collisions.
    int streak_cap = row_cap_;
    if (req.copy_match >= 24 && (req.copy_contiguous || copy_streak_ >= 1))
        streak_cap = DraftPolicy::kCopyMaxRows;
    else if (req.copy_match >= 16)
        streak_cap = std::max(streak_cap, 32);
    const int eff_max = std::min({max_r, streak_cap, req.copy_k + 1});
    if (eff_max < 2) return dec;

    const double q = policy.wide_lookup_rate(req.copy_match, req.copy_contiguous);
    double e = 1.0, qi = 1.0, best_r = 0.0;
    int best_t = 0;
    for (int k = 1; k <= eff_max - 1; ++k) {
        qi *= q;
        e += qi;
        const double r = e / std::max(1e-6, policy.wide_cost_ms(k + 1));
        if (r > best_r) {
            best_r = r;
            best_t = k + 1;
        }
    }

    const bool wins = best_t >= 2 && best_r > r_neural * (1.0 + margin_);
    const bool probe_wide = !wins && eff_max > DraftPolicy::kMaxT && copy_streak_ >= 1 && q >= 0.90 &&
                            policy.wide_needs_probe(eff_max);
    if (!wins && !probe_wide) return dec;

    const int raw_rows = wins ? best_t : eff_max;
    const int strong_thr = strong_match_threshold(req.is_greedy);
    dec.use_copy = true;
    dec.window_rows = discretize_copy_rows(raw_rows, std::max(2, nt), eff_max);
    dec.expected_tok_per_ms = wins ? best_r : (e / std::max(1e-6, policy.wide_cost_ms(eff_max)));
    dec.skip_neural = !req.neural_already_ran && req.neural_kind != DrafterKind::None &&
                      (copy_streak_ >= 1 || req.copy_contiguous || req.copy_match >= strong_thr ||
                       best_r > r_neural * (1.0 + 2.0 * margin_));
    return dec;
}

void HybridDraftController::observe(DraftPolicy& policy, const Decision& dec, int accepted, int match, double round_ms,
                                    double neural_draft_ms, int neural_draft_steps) {
    if (neural_draft_ms > 0.0) {
        const double alpha = neural_draft_n_ > 0 ? std::max(0.1, 1.0 / (double) (neural_draft_n_ + 1)) : 1.0;
        neural_draft_ema_ms_ = neural_draft_n_ > 0
            ? (1.0 - alpha) * neural_draft_ema_ms_ + alpha * neural_draft_ms
            : neural_draft_ms;
        ++neural_draft_n_;
    }
    policy.observe_wide(dec.use_copy, dec.window_rows, accepted, match, round_ms,
                        dec.skip_neural ? 0 : neural_draft_steps);
    if (dec.use_copy) {
        ++stats_.copy_rounds;
        if (dec.window_rows > DraftPolicy::kMaxT) ++stats_.wide_copy_rounds;
        if (dec.skip_neural) ++stats_.neural_skips;
        stats_.copy_tokens_accepted += std::max(0, accepted);
        const int drafted = std::max(1, dec.window_rows - 1);
        if (accepted >= std::max(2, drafted / 2)) {
            ++copy_streak_;
            miss_streak_ = 0;
            cooldown_ = 0;
            shadow_len_ = 0;
            shadow_hit_streak_ = 0;
            row_cap_ = copy_streak_ >= 2 ? DraftPolicy::kCopyMaxRows : 32;
        } else if (accepted <= 0) {
            copy_streak_ = 0;
            ++miss_streak_;
            row_cap_ = DraftPolicy::kMaxT;
            if (miss_streak_ >= 2) {
                cooldown_ = 16;  // pause up to 16 rounds after 2 consecutive 0-accept copy rounds
                shadow_len_ = 0;
                shadow_hit_streak_ = 0;
            }
        } else {
            copy_streak_ = std::max(0, copy_streak_ - 1);
            miss_streak_ = 0;
            cooldown_ = 0;
            shadow_hit_streak_ = 0;
            row_cap_ = std::max(DraftPolicy::kMaxT, row_cap_ / 2);
        }
    } else {
        ++stats_.neural_rounds;
        if (cooldown_ > 0) {
            --cooldown_;
            ++stats_.cooldown_skips;
            if (cooldown_ == 0) {
                miss_streak_ = 0;
                shadow_len_ = 0;
                shadow_hit_streak_ = 0;
            }
        }
        copy_streak_ = 0;
        row_cap_ = DraftPolicy::kMaxT;
    }
}

// ---------------------------------------------------------------------------------------------------- Multi-slot batch k

namespace {

double expected_tokens_for_k(double q, int k) noexcept {
    if (k <= 0) return 1.0;
    if (q <= 0.0) return 1.0;
    if (q >= 1.0 - 1e-6) return 1.0 + static_cast<double>(k);
    return (1.0 - std::pow(q, k + 1)) / (1.0 - q);
}

}  // namespace

double moe_coupon_step_ms(int total_verify, int max_draft_k, const BatchSpecConfig& cfg) noexcept {
    const int B = std::max(1, total_verify);
    const int d_max = std::max(0, max_draft_k);
    const double t_base = std::max(1e-6, cfg.t_base_ms);
    const double t_draft = std::max(0.0, cfg.t_draft_ms);
    const double t_moe = std::max(0.0, cfg.t_moe_ms);
    const double t_attn = std::max(0.0, cfg.t_attn_ms);

    double moe_term = 0.0;
    if (cfg.n_experts > 0 && cfg.n_active_experts > 0 && cfg.n_active_experts < cfg.n_experts) {
        const double E = static_cast<double>(cfg.n_experts);
        const double A = static_cast<double>(cfg.n_active_experts);
        const double p = A / E;
        const double u_b = E * (1.0 - std::pow(1.0 - p, B));
        const double extra_groups = std::max(0.0, u_b - A) / std::max(1.0, A);
        moe_term = t_moe * extra_groups;
    } else {
        moe_term = t_moe * DraftPolicy::verify_phi(B);
    }
    return std::max(1e-6, t_base + static_cast<double>(d_max) * t_draft + moe_term +
                              t_attn * static_cast<double>(B - 1));
}

std::vector<int> choose_batch_k(const std::vector<double>& slot_q, const BatchSpecConfig& cfg) {
    const int S = static_cast<int>(slot_q.size());
    std::vector<int> best_k((size_t) S, 0);
    if (S <= 0) return best_k;
    const int k_max = std::max(0, cfg.max_k);
    if (k_max == 0) return best_k;

    const int max_tot = cfg.max_total_verify > 0 ? std::max(S, cfg.max_total_verify) : (S * (1 + k_max));

    if (!DraftPolicy::mono_policy_enabled()) {
        // Independent geometric fallback when mono_policy is disabled.
        const int cap_each = std::min(k_max, std::max(0, (max_tot - S) / S));
        for (int i = 0; i < S; ++i) {
            const double q = std::clamp(slot_q[(size_t) i], 0.0, 0.99);
            const int k = q >= 0.5 ? static_cast<int>(std::floor(q / (1.0 - q))) : 0;
            best_k[(size_t) i] = std::clamp(k, 0, cap_each);
        }
        return best_k;
    }

    std::vector<double> qv((size_t) S, 0.0);
    for (int i = 0; i < S; ++i) qv[(size_t) i] = std::clamp(slot_q[(size_t) i], 0.0, 0.999);

    const double h_w = std::clamp(cfg.harmonic_weight, 0.0, 1.0);
    auto score_alloc = [&](const std::vector<int>& ks, int tot_b, int d_max) {
        const double step_ms = moe_coupon_step_ms(tot_b, d_max, cfg);
        double sum_e = 0.0;
        double sum_inv_e = 0.0;
        for (int i = 0; i < S; ++i) {
            const double ei = expected_tokens_for_k(qv[(size_t) i], ks[(size_t) i]);
            sum_e += ei;
            sum_inv_e += 1.0 / std::max(1.0, ei);
        }
        const double r_sum = sum_e / step_ms;
        // Scaled harmonic mean S * (S / (step_ms * sum(1/E_i))) has the same units as total tok/ms.
        const double r_harm_scaled =
            (static_cast<double>(S) * static_cast<double>(S)) / (step_ms * std::max(1e-9, sum_inv_e));
        return (1.0 - h_w) * r_sum + h_w * r_harm_scaled;
    };

    double best_score = score_alloc(best_k, S, 0);

    // Search over synchronized batch draft depth d_max in [1..k_max].
    // For each d_max, greedily allocate +1 draft token to the slot maximizing marginal blended utility
    // (exact for concave E_i(k_i) and harmonic-mean weighting 1 / E_i^2).
    std::vector<int> cur_k((size_t) S, 0);
    std::vector<double> cur_e((size_t) S, 1.0);
    std::vector<double> cur_qp((size_t) S, 1.0);  // q_i^(k_i + 1)

    for (int d_max = 1; d_max <= k_max; ++d_max) {
        std::fill(cur_k.begin(), cur_k.end(), 0);
        std::fill(cur_e.begin(), cur_e.end(), 1.0);
        for (int i = 0; i < S; ++i) cur_qp[(size_t) i] = qv[(size_t) i];

        int tot_b = S;
        int actual_d = 0;
        const int budget_extra = std::min(max_tot - S, S * d_max);
        for (int step = 0; step < budget_extra; ++step) {
            int pick = -1;
            double best_gain = 0.0;
            for (int i = 0; i < S; ++i) {
                if (cur_k[(size_t) i] >= d_max) continue;
                const double de = cur_qp[(size_t) i];
                if (de <= 1e-6) continue;
                // Marginal utility combines total-token gain (de) and harmonic-mean gain (de / (E * (E + de))).
                const double e0 = cur_e[(size_t) i];
                const double harm_gain = de / (e0 * (e0 + de));
                const double gain = (1.0 - h_w) * de + h_w * (static_cast<double>(S) * harm_gain);
                if (gain > best_gain) {
                    best_gain = gain;
                    pick = i;
                }
            }
            if (pick < 0) break;
            cur_k[(size_t) pick] += 1;
            cur_e[(size_t) pick] += cur_qp[(size_t) pick];
            cur_qp[(size_t) pick] *= qv[(size_t) pick];
            ++tot_b;
            actual_d = std::max(actual_d, cur_k[(size_t) pick]);
            const double sc = score_alloc(cur_k, tot_b, actual_d);
            if (sc > best_score) {
                best_score = sc;
                best_k = cur_k;
            }
        }
    }
    return best_k;
}

std::vector<int> DraftPolicy::choose_batch_k(const std::vector<double>& slot_q, int max_k, int max_total_verify,
                                             int n_experts, int n_active_experts) const {
    BatchSpecConfig cfg;
    cfg.max_k = std::max(0, max_k);
    cfg.max_total_verify = std::max(0, max_total_verify);
    cfg.n_experts = std::max(0, n_experts);
    cfg.n_active_experts = std::max(0, n_active_experts);
    const MonoCycleModel& m = mono_[(size_t) bk_];
    if (mono_policy_ && !fixed_ && m.n > 0.0) {
        cfg.t_base_ms = m.t_base;
        cfg.t_draft_ms = m.t_draft;
        cfg.t_moe_ms = m.t_verify * 0.80;
        cfg.t_attn_ms = m.t_verify * 0.20;
    } else {
        const double c1 = std::max(1e-3, cost_ms(1));
        const double c2 = std::max(c1, cost_ms(2));
        cfg.t_base_ms = c1;
        cfg.t_draft_ms = std::max(0.0, (c2 - c1) * 0.25);
        cfg.t_moe_ms = std::max(0.0, (c2 - c1) * 0.60);
        cfg.t_attn_ms = std::max(0.0, (c2 - c1) * 0.15);
    }
    return strata::spec::choose_batch_k(slot_q, cfg);
}

}  // namespace strata::spec
