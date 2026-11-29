// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/ernie5_5/main.cpp - `xestrata-engine --native <ERNIE 5.5 folder>`: CLI and `--serve` loop for ERNIE 5.5 Flash
// Preview (both 素Q FP8 quantized and 素F floating-point paths), sharing strata::kernels::sample_tokens and the
// serve protocol (INFO / READY / GEN / RESUME / PP / T / DONE / STOP / QUIT).
#include "strata/ernie5_5/engine.hpp"

#include "model.hpp"
#include "strata/core/gpu.hpp"
#include "strata/core/runtime.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/platform/downgrade.hpp"
#include "strata/platform/env.hpp"
#include "strata/program/done_line.hpp"
#include "strata/program/gen_keys.hpp"
#include "strata/program/info_line.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace strata::ernie5_5 {
namespace {

constexpr const char* kWho = "xestrata (ernie5.5)";
using Clock = std::chrono::steady_clock;

int usage(int rc) {
    std::fprintf(stderr,
                 "xestrata-engine --native DIR [options]   (ERNIE 5.5 Flash Preview)\n\n"
                 "  --native DIR            checkpoint folder (config.json and *.safetensors shards)\n"
                 "  --serve                 resident serve loop (stdin GEN/STOP/QUIT, stdout INFO/READY/PP/T/DONE)\n"
                 "  --tokens LIST           prompt as comma-separated token ids\n"
                 "  --tokens-file PATH      prompt ids, commas or whitespace\n"
                 "  --max-new N             tokens to generate (default 16)\n"
                 "  --max-context N         KV cache capacity, a multiple of 128 (default 4096)\n"
                 "  --window T              prefill window tokens (default 2048, clamped to --max-context)\n"
                 "  --fp8 | --quant         素Q FP8 KV/Hadamard indexer path (default)\n"
                 "  --act-fp8               simulate UE8M0 dynamic FP8 activation quantization on linears/MoE\n"
                 "  --fp-base               素F floating-point baseline path\n"
                 "  --kv-format FMT         f32 | bf16 | fp8 (default: fp8 in 素Q, bf16 in 素F)\n"
                 "  --vram-reserve-mib N    VRAM headroom left free when sizing Tier 1 expert cache (default 512)\n"
                 "  --expert-vram-mib N     cap Tier 1 VRAM expert cache MiB (-1 auto, 0 disable)\n"
                 "  --expert-ram-mib N      cap Tier 2 DRAM expert cache MiB (-1 auto, 0 pure SSD streaming)\n"
                 "  --do-sample             use generation_config defaults (temperature=1.0, top_p=0.95)\n"
                 "  --temperature F         sampling temperature (<= 0: greedy, default 0)\n"
                 "  --top-p F               nucleus sampling top_p (default 1.0)\n"
                 "  --top-k N               top_k filter (0: off, default 0)\n"
                 "  --min-p F               min_p filter (default 0.0)\n"
                 "  --seed N                Philox RNG seed (default 0)\n"
                 "  --penalty-repeat F      repetition penalty (default 1.0)\n"
                 "  --penalty-freq F        frequency penalty (default 0.0)\n"
                 "  --penalty-present F     presence penalty (default 0.0)\n"
                 "  --penalty-last-n N      penalty window length (default 0)\n"
                 "  --stop-eos              stop at an EOS token (default 2,8)\n"
                 "  --eos-ids LIST          comma-separated EOS token ids (default 2,8)\n"
                 "  --eval-tokens N         evaluate NLL/PPL over the last N prompt tokens (0: off)\n"
                 "  --logits-out PATH       write raw FP32 [eval_tokens, vocab] logits for KL comparison\n"
                 "  --profile               print stage timings, 6-layer indexer share f, S_max, and hit rates\n"
                 "  --layers L              run only the first L layers then the head (parity runs)\n"
                 "  --dump FOLDER           append per-layer streams, routes, indexer rows, and logits\n");
    return rc;
}

double now_s() { return std::chrono::duration<double>(Clock::now().time_since_epoch()).count(); }

bool parse_ids(std::string text, std::vector<int32_t>& out) {
    for (char& c : text)
        if (c == ',') c = ' ';
    std::istringstream s(text);
    for (long long v; s >> v;) out.push_back((int32_t) v);
    return !out.empty() && s.eof();
}

bool is_eos(const std::vector<int32_t>& eos, int32_t tok) {
    return std::find(eos.begin(), eos.end(), tok) != eos.end();
}

void print_stage_profile(const char* name, const StageProfile& s) {
    if (s.tokens <= 0) return;
    const double tok_s = s.total_ms > 0.0 ? 1000.0 * (double) s.tokens / s.total_ms : 0.0;
    const double f_tot = s.total_ms > 0.0 ? s.idx_total_ms / s.total_ms : 0.0;
    const double f_scan = s.total_ms > 0.0 ? s.idx_scan_ms / s.total_ms : 0.0;
    const double smax_tot = f_tot < 1.0 ? 1.0 / (1.0 - f_tot) : 0.0;
    const double smax_scan = f_scan < 1.0 ? 1.0 / (1.0 - f_scan) : 0.0;
    const int64_t look = s.vram_hits + s.dram_hits + s.ssd_misses;
    const double vh = look > 0 ? 100.0 * (double) s.vram_hits / (double) look : 0.0;
    const double dh = look > 0 ? 100.0 * (double) s.dram_hits / (double) look : 0.0;
    const double sm = look > 0 ? 100.0 * (double) s.ssd_misses / (double) look : 0.0;
    std::fprintf(stderr,
                 "%s profile [%s]: %lld tok, %.1f ms (%.2f tok/s)\n"
                 "  stages_ms: idx_total=%.2f (f=%.4f, S_max=%.3f) idx_scan=%.2f (f_scan=%.4f, S_max_scan=%.3f) "
                 "attn=%.2f moe=%.2f (io=%.2f) dense=%.2f\n"
                 "  experts: lookups=%lld VRAM=%lld (%.1f%%) DRAM=%lld (%.1f%%) SSD=%lld (%.1f%%)\n",
                 kWho, name, (long long) s.tokens, s.total_ms, tok_s, s.idx_total_ms, f_tot, smax_tot, s.idx_scan_ms,
                 f_scan, smax_scan, s.attn_ms, s.moe_ms, s.moe_io_ms, s.dense_ms, (long long) look,
                 (long long) s.vram_hits, vh, (long long) s.dram_hits, dh, (long long) s.ssd_misses, sm);
}

/// Async stdin line reader for --serve: STOP sets `stop_req` immediately while normal lines queue for the main loop.
struct ServeStdin {
    std::atomic<bool> stop_req{false};
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::string> lines;
    bool eof = false;
    std::thread reader;

    void start() {
        reader = std::thread([this] {
            std::string line;
            while (std::getline(std::cin, line)) {
                if (!line.empty() && line.back() == '\r') line.pop_back();
                if (line == "STOP") {
                    stop_req.store(true);
                    continue;
                }
                {
                    std::lock_guard<std::mutex> lk(mu);
                    lines.push_back(std::move(line));
                }
                cv.notify_one();
            }
            {
                std::lock_guard<std::mutex> lk(mu);
                eof = true;
            }
            cv.notify_one();
        });
    }

    ~ServeStdin() {
        if (reader.joinable()) reader.detach();
    }

    bool next(std::string& out) {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [this] { return !lines.empty() || eof; });
        if (lines.empty()) return false;
        out = std::move(lines.front());
        lines.pop_front();
        return true;
    }
};

int run_serve(Model& model, const Options& opt, const std::vector<int32_t>& eos) {
    const CacheInfo ci = model.cache_info();
    size_t vfree = 0, vtot = 0;
    gpu::mem_info(&vfree, &vtot);
    const std::string igc = core::compiler_workaround();
    const std::string svm = core::svm_workaround();
    program::InfoLine info;
    info.add("arch", "ernie5_5_moe")
        .add("ctx", (long long) opt.max_cells)
        .add("kv", ci.kv_label)
        .add("mode", ci.mode_label)
        .add("expert_slots", (long long) ci.vram_slots)
        .add("experts_total", (long long) ci.total_experts)
        .add("experts_ram", ci.dram_slots > 0 ? (ci.dram_pinned ? "pinned" : "pageable") : "ssd")
        .add("dram_slots", (long long) ci.dram_slots)
        .add("vram_free_mib", (long long) (vfree >> 20))
        .add("vram_elastic", 0)
        .add("batch_slots", 0)
        .add("grammar", 0)
        .add("script_table", 0)
        .add("igc_workaround", igc.empty() ? "none" : igc)
        .add("svm_workaround", svm.empty() ? "none" : svm);
    info.print();
    platform::downgrades_say();
    std::printf("READY %lld stop\n", (long long) opt.max_cells);
    std::fflush(stdout);

    ServeStdin in;
    in.start();
    const int64_t ctx = opt.max_cells, V = model.vocab();
    const double ex_mb = (double) (3 * (2048ll * 1024 + 2048ll * 64)) / (1024.0 * 1024.0);
    std::vector<int32_t> live;
    std::string line, err;

    while (in.next(line)) {
        if (line.empty()) continue;
        if (line == "QUIT") break;
        in.stop_req.store(false);
        if (line.rfind("GEN ", 0) != 0) {
            std::printf("ERR unsupported command\n");
            std::fflush(stdout);
            continue;
        }
        char* endp = nullptr;
        const long long max_new = std::strtoll(line.c_str() + 4, &endp, 10);
        kernels::SamplerParams sp;
        sp.greedy = true;
        sp.temperature = 0.0f;
        sp.top_p = 1.0f;
        sp.top_k = 0;
        sp.min_p = 0.0f;
        sp.penalty_repeat = 1.0f;
        sp.penalty_freq = 0.0f;
        sp.penalty_present = 0.0f;
        sp.penalty_last_n = 0;
        int64_t req_pen_from = -1;
        bool req_prefill = false;
        {
            program::GenKeyFields kf;
            kf.temperature = &sp.temperature;
            kf.top_p = &sp.top_p;
            kf.top_k = &sp.top_k;
            kf.min_p = &sp.min_p;
            kf.seed = &sp.seed;
            kf.penalty_repeat = &sp.penalty_repeat;
            kf.penalty_freq = &sp.penalty_freq;
            kf.penalty_present = &sp.penalty_present;
            kf.penalty_last_n = &sp.penalty_last_n;
            kf.penalty_last_n_clamp0 = true;
            kf.pen_from = &req_pen_from;
            kf.prefill = &req_prefill;
            program::parse_gen_keys(endp, kf);
        }
        sp.greedy = sp.temperature <= 0.0f;
        std::vector<int32_t> ids;
        if (max_new < 0 || endp == nullptr || !parse_ids(endp, ids) || ids.empty()) {
            std::printf("ERR bad request: max_new or ids\n");
            std::fflush(stdout);
            continue;
        }
        const int64_t n = (int64_t) ids.size();
        if (n > ctx) {
            std::printf("ERR prompt %lld exceeds context %lld\n", (long long) n, (long long) ctx);
            std::fflush(stdout);
            continue;
        }
        for (int32_t t : ids) {
            if (t < 0 || t >= V) {
                std::printf("ERR token id %d outside vocab %lld\n", t, (long long) V);
                std::fflush(stdout);
                ids.clear();
                break;
            }
        }
        if (ids.empty()) continue;

        // Exact forward continuation when the new prompt strictly extends `live`
        int64_t resume = 0;
        if (!live.empty() && (int64_t) live.size() < n &&
            std::equal(live.begin(), live.end(), ids.begin())) {
            resume = (int64_t) live.size();
        } else {
            model.reset();
            live.clear();
        }
        std::printf("RESUME %lld\n", (long long) resume);
        std::fflush(stdout);

        const ProfileStats p0 = model.profile_stats();
        const auto t_req0 = Clock::now();
        int64_t pos = resume;
        bool ok = true;
        bool cancelled = false;
        while (pos < n) {
            if (in.stop_req.load()) {
                cancelled = true;
                break;
            }
            const int w = (int) std::min<int64_t>(opt.max_t, n - pos);
            const bool last_chunk = (pos + w == n);
            if (!model.forward_dev(ids.data() + pos, w, pos, last_chunk && !req_prefill, err)) {
                ok = false;
                break;
            }
            pos += w;
            const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t_req0).count();
            std::printf("PP %lld %lld %.0f %.1f\n", (long long) pos, (long long) n, ms,
                        ms > 0.0 ? 1000.0 * (double) (pos - resume) / ms : 0.0);
            std::fflush(stdout);
        }
        if (!ok) {
            live.clear();
            model.reset();
            std::printf("ERR %s\n", err.c_str());
            std::fflush(stdout);
            continue;
        }
        if (cancelled) {
            live.clear();
            model.reset();
            const double prompt_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_req0).count();
            program::DoneLine dl;
            dl.generated = 0;
            dl.prompt = n;
            dl.prompt_ms = prompt_ms;
            dl.decode_ms = 0.0;
            dl.finish = "cancelled";
            dl.reused = resume;
            dl.read = pos - resume;
            program::print_done(dl);
            std::fflush(stdout);
            continue;
        }
        live.assign(ids.begin(), ids.end());
        const auto t_dec0 = Clock::now();
        const double prompt_ms = std::chrono::duration<double, std::milli>(t_dec0 - t_req0).count();

        std::vector<int32_t> seen(ids.begin(), ids.end());
        static const bool pen_prompt = kernels::penalty_counts_prompt(strata::env_get("PENALTY_PROMPT"));
        size_t pen_from = kernels::penalty_window_from(ids.empty() ? 0 : ids.size() - 1, pen_prompt);
        if (req_pen_from >= 0 && !pen_prompt) pen_from = std::min<size_t>(pen_from, (size_t) req_pen_from);

        const char* finish = "length";
        int64_t generated = 0;
        if (!req_prefill && max_new > 0) {
            sp.counter = (uint64_t) pos;
            int32_t next = 0;
            const bool use_pen = sp.penalty_last_n > 0 &&
                                 (sp.penalty_repeat != 1.0f || sp.penalty_freq != 0.0f || sp.penalty_present != 0.0f);
            auto pick_next = [&]() -> bool {
                const int32_t* hptr = nullptr;
                int hlen = 0;
                if (use_pen && seen.size() > pen_from) {
                    hlen = (int) std::min<size_t>(seen.size() - pen_from, (size_t) sp.penalty_last_n);
                    hptr = seen.data() + (seen.size() - (size_t) hlen);
                }
                if (!model.sample_last(sp, hptr, hlen, next, err)) return false;
                ++sp.counter;
                return true;
            };
            if (!pick_next()) {
                ok = false;
            } else {
                while (ok) {
                    if (in.stop_req.load()) {
                        finish = "cancelled";
                        break;
                    }
                    std::printf("T %d\n", next);
                    std::fflush(stdout);
                    ++generated;
                    seen.push_back(next);
                    if (is_eos(eos, next)) {
                        finish = "stop";
                        break;
                    }
                    if (generated >= max_new || pos >= ctx) {
                        finish = "length";
                        break;
                    }
                    if (!model.forward_dev(&next, 1, pos, true, err)) {
                        ok = false;
                        break;
                    }
                    live.push_back(next);
                    ++pos;
                    if (!pick_next()) {
                        ok = false;
                        break;
                    }
                }
            }
        }
        if (!ok) {
            live.clear();
            model.reset();
            std::printf("ERR %s\n", err.c_str());
            std::fflush(stdout);
            continue;
        }
        const double decode_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_dec0).count();
        const ProfileStats p1 = model.profile_stats();
        const int64_t dhits = (p1.decode.vram_hits - p0.decode.vram_hits) +
                              (p1.prefill.vram_hits - p0.prefill.vram_hits);
        const int64_t dram = (p1.decode.dram_hits - p0.decode.dram_hits) +
                             (p1.prefill.dram_hits - p0.prefill.dram_hits);
        const int64_t ssd = (p1.decode.ssd_misses - p0.decode.ssd_misses) +
                            (p1.prefill.ssd_misses - p0.prefill.ssd_misses);
        program::DoneLine dl;
        dl.generated = generated;
        dl.prompt = n;
        dl.prompt_ms = prompt_ms;
        dl.decode_ms = decode_ms;
        dl.finish = finish;
        dl.reused = resume;
        dl.hits = dhits;
        dl.lookups = dhits + dram + ssd;
        dl.ram_blobs = dram;
        dl.file_blobs = ssd;
        dl.file_mb = (double) ssd * ex_mb;
        dl.read = n - resume;
        program::print_done(dl);
        std::fflush(stdout);
    }
    return 0;
}

}  // namespace

int ernie5_5_main(int argc, char** argv) {
    std::string native;
    for (int i = 1; i + 1 < argc; ++i)
        if (std::strcmp(argv[i], "--native") == 0) native = argv[i + 1];
    if (native.empty() || !std::filesystem::is_directory(native) || !is_ernie5_5_dir(native)) return -1;

    Options opt;
    opt.dir = native;
    opt.max_cells = 4096;
    opt.max_t = 2048;
    bool window_set = false;
    bool serve = false;
    std::vector<int32_t> prompt;
    std::vector<int32_t> eos = {2, 8};   // generation_config.json: eos_token_id [2, 8]
    int64_t max_new = 16;
    int64_t eval_tokens = 0;
    std::string logits_out_path;
    bool stop_eos = false;

    kernels::SamplerParams sp;
    sp.greedy = true;
    sp.temperature = 0.0f;
    sp.top_p = 1.0f;
    sp.top_k = 0;
    sp.min_p = 0.0f;
    sp.penalty_repeat = 1.0f;
    sp.penalty_freq = 0.0f;
    sp.penalty_present = 0.0f;
    sp.penalty_last_n = 0;
    bool do_sample = false;
    bool temp_set = false, topp_set = false;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "%s: %s needs a value\n", kWho, a.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        auto num = [&](long long lo, long long hi) {
            const std::string v = next();
            char* e = nullptr;
            const long long x = std::strtoll(v.c_str(), &e, 10);
            if (e == v.c_str() || *e != '\0' || x < lo || x > hi) {
                std::fprintf(stderr, "%s: %s takes %lld..%lld\n", kWho, a.c_str(), lo, hi);
                std::exit(2);
            }
            return x;
        };
        auto flt = [&]() -> float {
            const std::string v = next();
            char* e = nullptr;
            const float x = std::strtof(v.c_str(), &e);
            if (e == v.c_str() || *e != '\0') {
                std::fprintf(stderr, "%s: %s needs a number\n", kWho, a.c_str());
                std::exit(2);
            }
            return x;
        };
        if (a == "--native" || a == "--gpu") next();
        else if (a == "--serve") serve = true;
        else if (a == "--tokens") {
            if (!parse_ids(next(), prompt)) return std::fprintf(stderr, "%s: --tokens: a list of ids\n", kWho), 2;
        } else if (a == "--tokens-file") {
            std::ifstream f(next());
            std::stringstream s;
            s << f.rdbuf();
            if (!parse_ids(s.str(), prompt)) return std::fprintf(stderr, "%s: --tokens-file: a list of ids\n", kWho), 2;
        } else if (a == "--max-new") max_new = num(0, 1000000);
        else if (a == "--max-context") opt.max_cells = num(128, 1048576);
        else if (a == "--window" || a == "--prompt-chunk") {
            opt.max_t = (int) num(1, 8192);
            window_set = true;
        } else if (a == "--fp8" || a == "--quant") opt.fp8_quant = true;
        else if (a == "--act-fp8") opt.act_fp8 = true;
        else if (a == "--fp-base") opt.fp8_quant = false;
        else if (a == "--kv-format") opt.kv_format = next();
        else if (a == "--vram-reserve-mib") opt.vram_reserve_mib = num(0, 65536);
        else if (a == "--expert-vram-mib") opt.expert_vram_mib = num(-1, 262144);
        else if (a == "--expert-ram-mib") opt.expert_ram_mib = num(-1, 2097152);
        else if (a == "--profile") opt.profile = true;
        else if (a == "--stop-eos") stop_eos = true;
        else if (a == "--eos-ids") {
            eos.clear();
            if (!parse_ids(next(), eos)) return std::fprintf(stderr, "%s: --eos-ids: a list of ids\n", kWho), 2;
        } else if (a == "--do-sample") do_sample = true;
        else if (a == "--temperature") {
            sp.temperature = flt();
            temp_set = true;
        } else if (a == "--top-p") {
            sp.top_p = flt();
            topp_set = true;
        } else if (a == "--top-k") sp.top_k = (int) num(0, 1000000);
        else if (a == "--min-p") sp.min_p = flt();
        else if (a == "--seed") sp.seed = (uint64_t) num(0, 0x7fffffffffffffffll);
        else if (a == "--penalty-repeat") sp.penalty_repeat = flt();
        else if (a == "--penalty-freq") sp.penalty_freq = flt();
        else if (a == "--penalty-present") sp.penalty_present = flt();
        else if (a == "--penalty-last-n") sp.penalty_last_n = (int) num(0, kernels::kPenaltyWindowCap);
        else if (a == "--eval-tokens") eval_tokens = num(0, 1000000);
        else if (a == "--logits-out") logits_out_path = next();
        else if (a == "--layers") opt.layers = (int) num(1, 43);
        else if (a == "--dump") opt.dump = next();
        else if (a == "--help" || a == "-h") return usage(0);
        else return std::fprintf(stderr, "%s: unknown option %s\n", kWho, a.c_str()), usage(2);
    }

    if (!window_set) opt.max_t = (int) std::min<int64_t>(opt.max_t, opt.max_cells);
    if (do_sample) {
        if (!temp_set) sp.temperature = 1.0f;
        if (!topp_set) sp.top_p = 0.95f;
    }
    sp.greedy = sp.temperature <= 0.0f;

    if (!serve && prompt.empty()) return std::fprintf(stderr, "%s: --tokens, --tokens-file, or --serve\n", kWho), 2;
    if (!opt.dump.empty()) std::filesystem::create_directories(opt.dump);

    const double t0 = now_s();
    Model model;
    std::string err;
    if (!model.load(opt, err)) return std::fprintf(stderr, "%s: %s\n", kWho, err.c_str()), 1;
    std::fprintf(stderr, "%s: loaded in %.1f s\n", kWho, now_s() - t0);

    if (serve) return run_serve(model, opt, eos);

    const int64_t need_cells = (eval_tokens > 0) ? (int64_t) prompt.size() : (int64_t) prompt.size() + max_new;
    if (need_cells > opt.max_cells)
        return std::fprintf(stderr, "%s: prompt %zu + max_new %lld > --max-context %lld\n", kWho, prompt.size(),
                            (long long) (eval_tokens > 0 ? 0 : max_new), (long long) opt.max_cells),
               2;

    // Optional PPL / per-token logits evaluation mode (for D-2 KL & PPL sanity verification)
    if (eval_tokens > 0) {
        if ((int64_t) prompt.size() < 2)
            return std::fprintf(stderr, "%s: --eval-tokens requires at least 2 prompt tokens\n", kWho), 2;
        const int64_t n = (int64_t) prompt.size();
        const int64_t ev_n = std::min<int64_t>(eval_tokens, n - 1);
        const int64_t prefix_end = n - ev_n;
        int64_t pos = 0;
        const double tp0 = now_s();
        while (pos < prefix_end - 1) {
            const int w = (int) std::min<int64_t>(opt.max_t, (prefix_end - 1) - pos);
            if (!model.forward_dev(prompt.data() + pos, w, pos, false, err))
                return std::fprintf(stderr, "%s: %s\n", kWho, err.c_str()), 1;
            pos += w;
        }
        std::vector<float> logits((size_t) model.vocab());
        std::ofstream lout;
        if (!logits_out_path.empty()) {
            lout.open(logits_out_path, std::ios::binary | std::ios::trunc);
            if (!lout) return std::fprintf(stderr, "%s: cannot open %s\n", kWho, logits_out_path.c_str()), 1;
        }
        double nll_sum = 0.0;
        for (int64_t k = 0; k < ev_n; ++k) {
            const int32_t cur = prompt[(size_t) pos];
            const int32_t tgt = prompt[(size_t) (pos + 1)];
            if (!model.forward(&cur, 1, pos, logits.data(), err))
                return std::fprintf(stderr, "%s: %s\n", kWho, err.c_str()), 1;
            if (lout) lout.write(reinterpret_cast<const char*>(logits.data()), (std::streamsize) (logits.size() * 4));
            double mx = -1e30;
            for (float v : logits)
                if ((double) v > mx) mx = (double) v;
            double z = 0.0;
            for (float v : logits) z += std::exp((double) v - mx);
            const double logp = ((double) logits[(size_t) tgt] - mx) - std::log(z);
            nll_sum -= logp;
            ++pos;
        }
        const double mean_nll = nll_sum / (double) ev_n;
        const double ppl = std::exp(mean_nll);
        std::printf("eval_tokens: %lld  nll: %.6f  ppl: %.4f\n", (long long) ev_n, mean_nll, ppl);
        std::fprintf(stderr, "%s: eval %lld tokens (prefix %lld) in %.2f s | nll=%.6f ppl=%.4f\n", kWho,
                     (long long) ev_n, (long long) (prefix_end - 1), now_s() - tp0, mean_nll, ppl);
        if (opt.profile) {
            const ProfileStats& ps = model.profile_stats();
            print_stage_profile("prefill", ps.prefill);
            print_stage_profile("decode", ps.decode);
        }
        return 0;
    }

    // Standard CLI generation
    const double tp0 = now_s();
    std::vector<float> logits((size_t) model.vocab());
    int64_t pos = 0;
    const bool need_host_logits = !opt.dump.empty();
    while (pos < (int64_t) prompt.size()) {
        const int w = (int) std::min<int64_t>(opt.max_t, (int64_t) prompt.size() - pos);
        const bool last = pos + w == (int64_t) prompt.size();
        const bool ok = (last && need_host_logits)
                            ? model.forward(prompt.data() + pos, w, pos, logits.data(), err)
                            : model.forward_dev(prompt.data() + pos, w, pos, last, err);
        if (!ok) return std::fprintf(stderr, "%s: %s\n", kWho, err.c_str()), 1;
        pos += w;
    }
    const double tp = now_s() - tp0;

    std::vector<int32_t> out;
    std::vector<int32_t> seen(prompt.begin(), prompt.end());
    const bool use_pen = sp.penalty_last_n > 0 &&
                         (sp.penalty_repeat != 1.0f || sp.penalty_freq != 0.0f || sp.penalty_present != 0.0f);
    const double td0 = now_s();
    for (int64_t g = 0; g < max_new; ++g) {
        sp.counter = (uint64_t) pos;
        int32_t next = 0;
        const int32_t* hptr = nullptr;
        int hlen = 0;
        if (use_pen && !seen.empty()) {
            hlen = (int) std::min<size_t>(seen.size(), (size_t) sp.penalty_last_n);
            hptr = seen.data() + (seen.size() - (size_t) hlen);
        }
        if (!model.sample_last(sp, hptr, hlen, next, err))
            return std::fprintf(stderr, "%s: %s\n", kWho, err.c_str()), 1;
        out.push_back(next);
        seen.push_back(next);
        if (stop_eos && is_eos(eos, next)) break;
        if (g + 1 < max_new) {
            const bool ok = need_host_logits ? model.forward(&next, 1, pos, logits.data(), err)
                                             : model.forward_dev(&next, 1, pos, true, err);
            if (!ok) return std::fprintf(stderr, "%s: %s\n", kWho, err.c_str()), 1;
            ++pos;
        }
    }
    const double td = now_s() - td0;
    std::printf("tokens:");
    for (size_t i = 0; i < out.size(); ++i) std::printf("%s%d", i ? "," : " ", out[i]);
    std::printf("\n");
    const int64_t dec_steps = out.size() > 1 ? (int64_t) out.size() - 1 : 0;
    std::fprintf(stderr, "%s: prefill %zu tokens in %.2f s (%.2f tok/s), decode %zu tokens in %.2f s (%.2f tok/s)\n",
                 kWho, prompt.size(), tp, tp > 0 ? (double) prompt.size() / tp : 0.0, out.size(), td,
                 td > 0 && dec_steps > 0 ? (double) dec_steps / td : 0.0);
    if (opt.profile) {
        const ProfileStats& ps = model.profile_stats();
        print_stage_profile("prefill", ps.prefill);
        print_stage_profile("decode", ps.decode);
    }
    return 0;
}

}  // namespace strata::ernie5_5
