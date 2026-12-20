// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/core/remote_experts.cpp - the helper-GPU expert tier (--expert-cache-device1..3), on the Xe runtime.
//
// A second GPU holds a static tier of the experts GPU 0's cache does not, and computes the decode's CPU-candidate rows
// that fall on them; the CPU pool computes the rest.  Each layer's activations go to it through its own host USM and
// its compact result rows come back the same way: no peer path is needed (a B70 and a 4070 have none).  After the
// CUDA implementation (upstream src/core/remote_experts.cpp, v0.1.44.1), without its cache reads for the prompt path
// and its reduction on the helper.
#include "strata/core/remote_experts.hpp"
#include "strata/core/device.hpp"
#include "strata/core/gpu.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/runtime.hpp"

#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/pool.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/expert_act.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/quantize_act.hpp"
#include "strata/kernels/s2_expert_grouped.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/window_limits.hpp"
#include "strata/platform/env.hpp"
#include "strata/platform/spin_wait.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <immintrin.h>
#include <limits>
#include <memory>

namespace strata::core {
namespace {
constexpr int64_t H = strata::kernels::cpu::H;
constexpr int64_t FF = strata::kernels::cpu::FF;
constexpr int64_t CAP = (int64_t) strata::kernels::kWindowMaxT * 16;   // 256 entries (kWindowMaxT x up to top-16)
static_assert(CAP == RemoteExperts::kMaxWindowEntries, "CAP must match RemoteExperts::kMaxWindowEntries");

// Small enough to copy as one buffer per layer; the kernels read the arrays through pointers into one allocation.
struct RemoteMeta {
    unsigned long long ptr[CAP];
    int32_t start[CAP + 1];
    int32_t dst[CAP];
    int32_t tok[CAP];
    int32_t ids[CAP];   ///< a mixed pack: the expert of each compact row (the R1Q2 product reads its type by it)
    float weights[CAP]; ///< routing weights in compact entry order j for on-helper weighted reduction
    int32_t count;
};

std::string failed(int device, const char* what) {
    return "GPU" + std::to_string(device) + " experts: " + what + ": " + gpu::last_error();
}

// Cap an integrated GPU's expert-tier allocation to half of the remaining system RAM above the headroom (at least
// 4 GiB or the user's --ram-reserve-mib), so copying experts into UMA never triggers swap or OOM beside the CPU tier.
size_t igpu_uma_budget_bytes(size_t gpu_free_bytes) {
    detail::HostMemory hm;
    if (!detail::host_available_memory(hm)) return gpu_free_bytes;
    const uint64_t headroom = detail::ram_headroom(4ull << 30);
    const uint64_t budget = hm.available > headroom ? (hm.available - headroom) / 2 : 0;
    return (size_t) std::min<uint64_t>((uint64_t) gpu_free_bytes, budget);
}

double median_of(std::vector<double>& v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}
}  // namespace

RemoteIgpuMode remote_igpu_mode() {
    const char* raw = strata::env_get("REMOTE_IGPU");
    if (raw == nullptr || raw[0] == '\0') return RemoteIgpuMode::Auto;
    std::string s = raw;
    for (char& c : s) c = (char) std::tolower((unsigned char) c);
    if (s == "0" || s == "off" || s == "false" || s == "no") return RemoteIgpuMode::Off;
    if (s == "1" || s == "on" || s == "true" || s == "yes" || s == "force") return RemoteIgpuMode::Force;
    return RemoteIgpuMode::Auto;
}

bool remote_igpu_probe_adopt(double cpu_ms, double igpu_ms, double both_ms) {
    if (!(cpu_ms > 0.0) || !std::isfinite(cpu_ms)) return false;
    double best = std::numeric_limits<double>::infinity();
    if (igpu_ms > 0.0 && std::isfinite(igpu_ms)) best = std::min(best, igpu_ms);
    if (both_ms > 0.0 && std::isfinite(both_ms)) best = std::min(best, both_ms);
    return std::isfinite(best) && best <= cpu_ms * 0.95;
}

bool remote_fp16_auto_choose(double link_gbs) {
    return link_gbs > 0.0 && link_gbs < 12.0;
}

bool parse_remote_devices(const std::string& spec, const std::vector<int>& exclude_devs,
                          std::vector<int>& out, bool& is_auto, std::string& err) {
    out.clear();
    is_auto = false;
    err.clear();
    if (spec.empty()) return true;
    const int n_dev = Runtime::count();
    auto is_excluded = [&](int d) {
        if (d <= 0) return true;
        return std::find(exclude_devs.begin(), exclude_devs.end(), d) != exclude_devs.end();
    };
    if (spec == "auto") {
        is_auto = true;
        // Prefer discrete helper GPUs first; integrated GPUs follow when enabled (measured at open time).
        for (int d = 1; d < n_dev && out.size() < 3; ++d) {
            if (is_excluded(d)) continue;
            if (device_info(d).integrated) continue;
            out.push_back(d);
        }
        if (remote_igpu_mode() != RemoteIgpuMode::Off) {
            for (int d = 1; d < n_dev && out.size() < 3; ++d) {
                if (is_excluded(d)) continue;
                if (!device_info(d).integrated) continue;
                out.push_back(d);
            }
        }
        return true;
    }
    size_t a = 0;
    while (a < spec.size()) {
        size_t b = spec.find(',', a);
        if (b == std::string::npos) b = spec.size();
        std::string t = spec.substr(a, b - a);
        if (t.empty()) {
            err = "--remote-device: empty entry in \"" + spec + "\"";
            return false;
        }
        int found = -1;
        if (t.find_first_not_of("0123456789") == std::string::npos) {
            found = (int) std::strtol(t.c_str(), nullptr, 10);
            if (found < 0 || found >= n_dev) {
                err = "--remote-device: GPU " + t + " is out of range (0.." + std::to_string(std::max(0, n_dev - 1)) + ")";
                return false;
            }
        } else {
            std::string low = t;
            for (char& c : low) c = (char) std::tolower((unsigned char) c);
            for (int d = 0; d < n_dev && found < 0; ++d) {
                if (device_info(d).pci == low) found = d;
            }
            if (found < 0) {
                err = "--remote-device: no usable GPU at \"" + t + "\"";
                return false;
            }
        }
        if (found == 0) {
            err = "--remote-device: GPU 0 is the primary GPU; pick a secondary GPU";
            return false;
        }
        if (is_excluded(found)) {
            err = "--remote-device: GPU " + std::to_string(found) + " is already used by a layer-split stage";
            return false;
        }
        if (std::find(out.begin(), out.end(), found) != out.end()) {
            err = "--remote-device: GPU " + std::to_string(found) + " listed more than once";
            return false;
        }
        if (out.size() >= 3) {
            err = "--remote-device: at most 3 helper GPUs are supported";
            return false;
        }
        out.push_back(found);
        a = b + 1;
    }
    if (out.empty()) {
        err = "--remote-device: no device given";
        return false;
    }
    return true;
}

RemoteExperts::~RemoteExperts() { close(); }

// Opens the device's runtime (its context and queues) and reads its free memory.
std::vector<std::pair<int32_t, int32_t>> remote_ranking(const std::vector<std::pair<int32_t, int32_t>>& profile,
                                                        int64_t layers, int64_t experts) {
    std::vector<std::pair<int32_t, int32_t>> ranked = profile;
    std::vector<uint8_t> seen((size_t) layers * (size_t) experts, 0);
    for (const auto& pair : ranked)
        if (pair.first >= 0 && pair.first < layers && pair.second >= 0 && pair.second < experts)
            seen[(size_t) pair.first * (size_t) experts + (size_t) pair.second] = 1;
    for (int64_t e = 0; e < experts; ++e)
        for (int64_t l = 0; l < layers; ++l)
            if (!seen[(size_t) l * (size_t) experts + (size_t) e]) ranked.emplace_back((int32_t) l, (int32_t) e);
    return ranked;
}

std::array<std::vector<std::pair<int32_t, int32_t>>, 3>
remote_placement(const std::vector<std::pair<int32_t, int32_t>>& ranked, int64_t layers, int64_t experts,
                 const std::array<int, 3>& caps, bool by_layer, const std::function<bool(int32_t, int32_t)>& held) {
    std::array<std::vector<std::pair<int32_t, int32_t>>, 3> by_device;
    std::vector<uint8_t> assigned((size_t) layers * (size_t) experts, 0);
    // the helpers actually asked for (caps[r] > 0), in order.  A lone --expert-cache-device2 or -device3 (no -device1)
    // is one of them: the count is not "1 + the later two", which placed nothing when caps[0] was 0 (the helper then
    // opened with an empty list, "need ... ranked experts").
    std::array<int, 3> active{};
    int devices = 0;
    for (int r = 0; r < 3; ++r) if (caps[(size_t) r] > 0) active[(size_t) devices++] = r;
    if (devices == 0) return by_device;
    int next = 0;
    for (const auto& pair : ranked) {
        if (pair.first < 0 || pair.first >= layers || pair.second < 0 || pair.second >= experts ||
            held(pair.first, pair.second))
            continue;
        const size_t index = (size_t) pair.first * (size_t) experts + (size_t) pair.second;
        if (assigned[index]) continue;
        int target = -1;   // an index into active
        if (by_layer) {
            target = pair.first % devices;
            // other layers' owners may still have room: keep scanning the ranks
            const int r = active[(size_t) target];
            if (by_device[(size_t) r].size() >= (size_t) caps[(size_t) r]) continue;
        } else {
            for (int i = 0; i < devices; ++i) {
                const int c = (next + i) % devices;
                const int r = active[(size_t) c];
                if (by_device[(size_t) r].size() < (size_t) caps[(size_t) r]) {
                    target = c;
                    break;
                }
            }
            if (target < 0) break;
        }
        assigned[index] = 1;
        by_device[(size_t) active[(size_t) target]].push_back(pair);
        next = (target + 1) % devices;
    }
    return by_device;
}

bool RemoteExperts::preflight(int device, double& free_gib, std::string& err) {
    free_gib = 0;
    try {
        const OnDevice on(device);
        (void) Runtime::get();
        size_t free_bytes = 0, total = 0;
        if (!gpu::mem_info(&free_bytes, &total)) {
            err = "GPU " + std::to_string(device) + ": " + gpu::last_error();
            return false;
        }
        if (device_info(device).integrated) free_bytes = igpu_uma_budget_bytes(free_bytes);
        free_gib = (double) free_bytes / 1073741824.0;
        return true;
    } catch (const std::exception& e) {
        err = "GPU " + std::to_string(device) + ": " + e.what();
        return false;
    }
}

bool RemoteExperts::probe_igpu_vs_cpu(int device, int64_t layers, int64_t experts,
                                      const std::vector<std::pair<int32_t, int32_t>>& ranked,
                                      const ExpertCache& primary, ExpertSource& source,
                                      const std::vector<uint8_t>& claimed, strata::kernels::cpu::ExpertPool& pool,
                                      RemoteIgpuProbe& out, std::string& err) {
    out = RemoteIgpuProbe{};
    err.clear();
    if (device < 1 || device >= Runtime::count() || layers <= 0 || experts <= 0 ||
        claimed.size() != (size_t) layers * (size_t) experts) {
        err = "GPU" + std::to_string(device) + " iGPU probe: invalid arguments";
        return false;
    }
    std::string why;
    if (!computes_layout(why)) {
        out.note = why;
        return true;
    }
    constexpr int kProbeMax = 8;
    std::vector<std::vector<int32_t>> by_layer((size_t) layers);
    std::vector<uint8_t> seen((size_t) layers * (size_t) experts, 0);
    int64_t probe_layer = -1;
    for (const auto& pair : ranked) {
        if (pair.first < 0 || pair.first >= layers || pair.second < 0 || pair.second >= experts) continue;
        const size_t idx = (size_t) pair.first * (size_t) experts + (size_t) pair.second;
        if (primary.slot_of(pair.first, pair.second) >= 0 || claimed[idx] || seen[idx]) continue;
        seen[idx] = 1;
        auto& vec = by_layer[(size_t) pair.first];
        if ((int) vec.size() < kProbeMax) vec.push_back(pair.second);
        if ((int) vec.size() == kProbeMax) {
            probe_layer = pair.first;
            break;
        }
    }
    if (probe_layer < 0) {
        size_t best_n = 0;
        for (int64_t l = 0; l < layers; ++l) {
            if (by_layer[(size_t) l].size() > best_n) {
                best_n = by_layer[(size_t) l].size();
                probe_layer = l;
            }
        }
        if (best_n < 2 || probe_layer < 0) {
            out.note = "fewer than 2 unclaimed experts on any layer";
            return true;
        }
    }

    const auto& exp_ids = by_layer[(size_t) probe_layer];
    const int k = (int) exp_ids.size();
    const auto& lay = strata::kernels::cpu::expert_layout();
    const int64_t W = lay.native ? lay.fmt[(size_t) probe_layer].n_embd : H;

    // Copy sample expert blobs into anonymous RAM once so both CPU and iGPU measure pure compute + UMA DRAM bandwidth,
    // without file-cache variance or mmap direct copies on i915.
    std::vector<std::pair<int32_t, int32_t>> probe_pairs;
    probe_pairs.reserve((size_t) k);
    std::vector<std::vector<uint8_t>> host_blobs((size_t) k);
    for (int i = 0; i < k; ++i) {
        const int32_t e = exp_ids[(size_t) i];
        probe_pairs.emplace_back((int32_t) probe_layer, e);
        const size_t nb = (size_t) lay.blob_bytes(probe_layer, e);
        host_blobs[(size_t) i].resize(nb);
        const uint8_t* raw = source.transient(probe_layer, e) ? nullptr : source.blob(probe_layer, e);
        if (raw != nullptr) {
            std::memcpy(host_blobs[(size_t) i].data(), raw, nb);
        } else if (!source.copy_blob(probe_layer, e, host_blobs[(size_t) i].data())) {
            out.note = "failed to stage sample expert blob";
            return true;
        }
    }

    struct ProbeSource final : ExpertSource {
        int64_t layer = 0;
        const std::vector<int32_t>* ids = nullptr;
        const std::vector<std::vector<uint8_t>>* blobs = nullptr;
        const uint8_t* blob(int64_t l, int64_t e) override {
            if (l != layer) return nullptr;
            for (size_t i = 0; i < ids->size(); ++i)
                if ((*ids)[i] == e) return (*blobs)[i].data();
            return nullptr;
        }
    } probe_src;
    probe_src.layer = probe_layer;
    probe_src.ids = &exp_ids;
    probe_src.blobs = &host_blobs;

    RemoteExperts helper;
    std::vector<uint8_t> claimed_tmp = claimed;
    std::string perr;
    if (!helper.open(device, k, layers, experts, probe_pairs, primary, probe_src, claimed_tmp, perr, /*fit=*/true)) {
        out.note = "probe open failed (" + perr + ")";
        return true;
    }
    if (helper.resident() < k) {
        helper.close();
        out.note = "insufficient iGPU memory for sample experts";
        return true;
    }

    std::vector<float> x((size_t) W);
    for (int64_t i = 0; i < W; ++i) x[(size_t) i] = 0.01f * (float) ((i % 31) - 15);
    std::vector<float> cpu_out((size_t) k * (size_t) W, 0.0f);
    std::vector<float> igpu_out((size_t) k * (size_t) W, 0.0f);

    strata::kernels::cpu::ActQ act_q{};
    std::unique_ptr<strata::kernels::cpu::NativeAct> nact_q;
    if (lay.native) nact_q = std::make_unique<strata::kernels::cpu::NativeAct>();
    std::vector<strata::kernels::cpu::ExpertJobMulti> jobs((size_t) k);

    auto run_cpu = [&](int start, int count) {
        if (count <= 0) return;
        if (lay.native) {
            strata::kernels::cpu::native_quant_act(lay.fmt[(size_t) probe_layer], x.data(), nact_q->bytes);
        } else {
            strata::kernels::cpu::act_quant_q8_1(x.data(), (int) W, act_q);
        }
        for (int j = 0; j < count; ++j) {
            const int idx = start + j;
            auto& job = jobs[(size_t) j];
            job = strata::kernels::cpu::ExpertJobMulti{};
            job.blob = host_blobs[(size_t) idx].data();
            job.nt = 1;
            job.out[0] = cpu_out.data() + (size_t) idx * (size_t) W;
            if (lay.native) {
                job.nact[0] = nact_q->bytes;
                job.fmt = lay.mixed() ? &lay.format(probe_layer, exp_ids[(size_t) idx]) : nullptr;
            } else {
                job.act[0] = &act_q;
            }
        }
        if (lay.native) pool.run_split_multi_native(lay.fmt[(size_t) probe_layer], jobs.data(), count);
        else pool.run_split_multi(jobs.data(), count);
    };

    auto run_igpu = [&](int count, std::string& ierr) -> bool {
        if (count <= 0) return true;
        return helper.begin(probe_layer, x.data(), exp_ids.data(), 1, count, nullptr, nullptr, ierr) &&
               helper.finish(igpu_out.data(), ierr);
    };

    auto evict_cpu_cache = [&](int start, int count) {
#if defined(__x86_64__) || defined(_M_X64)
        // Evict sample expert blobs from CPU L1/L2/L3 before each timed iteration so CPU runs measure real DRAM
        // bandwidth (matching decode's streaming misses across tens of GiB) rather than L3 cache hits.
        for (int j = 0; j < count; ++j) {
            const auto& b = host_blobs[(size_t) start + (size_t) j];
            const char* p = reinterpret_cast<const char*>(b.data());
            for (size_t off = 0; off < b.size(); off += 64) _mm_clflush(p + off);
        }
        _mm_mfence();
#else
        (void) start;
        (void) count;
#endif
    };

    constexpr int kWarm = 2;
    constexpr int kReps = 7;
    std::vector<double> t_cpu, t_igpu, t_both;
    t_cpu.reserve(kReps);
    t_igpu.reserve(kReps);
    t_both.reserve(kReps);

    for (int r = 0; r < kWarm + kReps; ++r) {
        evict_cpu_cache(0, k);
        const auto t0 = std::chrono::steady_clock::now();
        run_cpu(0, k);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (r >= kWarm) t_cpu.push_back(ms);
    }

    for (int r = 0; r < kWarm + kReps; ++r) {
        const auto t0 = std::chrono::steady_clock::now();
        if (!run_igpu(k, perr)) {
            helper.close();
            out.note = "iGPU probe run failed (" + perr + ")";
            return true;
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (r >= kWarm) t_igpu.push_back(ms);
    }

    const int half = k / 2;
    for (int r = 0; r < kWarm + kReps; ++r) {
        evict_cpu_cache(half, k - half);
        const auto t0 = std::chrono::steady_clock::now();
        if (!helper.begin(probe_layer, x.data(), exp_ids.data(), 1, half, nullptr, nullptr, perr)) {
            helper.close();
            out.note = "CPU+iGPU probe begin failed (" + perr + ")";
            return true;
        }
        run_cpu(half, k - half);
        if (!helper.finish(igpu_out.data(), perr)) {
            helper.close();
            out.note = "CPU+iGPU probe finish failed (" + perr + ")";
            return true;
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (r >= kWarm) t_both.push_back(ms);
    }

    helper.close();
    out.ok = true;
    out.sample_experts = k;
    out.cpu_ms = median_of(t_cpu);
    out.igpu_ms = median_of(t_igpu);
    out.both_ms = median_of(t_both);
    out.adopt = remote_igpu_probe_adopt(out.cpu_ms, out.igpu_ms, out.both_ms);
    const double best = std::min(out.igpu_ms, out.both_ms);
    const double pct = out.cpu_ms > 0.0 ? (1.0 - best / out.cpu_ms) * 100.0 : 0.0;
    char buf[256];
    std::snprintf(buf, sizeof buf, "CPU=%.2f ms, iGPU=%.2f ms, CPU+iGPU=%.2f ms (%+.1f%%)",
                  out.cpu_ms, out.igpu_ms, out.both_ms, pct);
    out.note = buf;
    return true;
}

bool RemoteExperts::computes_layout(std::string& why) {
    const auto& lay = strata::kernels::cpu::expert_layout();
    for (size_t l = 0; lay.native && l < lay.fmt.size(); ++l)
        if (lay.fmt[l].gu_type == 30 || lay.fmt[l].d_type == 30) {
            why = "BF16 experts are not computed on a helper GPU";
            return false;
        }
    return true;
}

bool RemoteExperts::supports_window(int max_window_t, int k) {
    return max_window_t >= 1 && max_window_t <= strata::kernels::kWindowMaxT && k >= 1 &&
           (int64_t) max_window_t * (int64_t) k <= CAP;
}

uint64_t RemoteExperts::fixed_residual_bytes(int device) {
    if (device < 0 || device >= Runtime::count()) return 0;
    // Account for UR Level Zero UMF Disjoint Pool retention (<= 4 MiB device + <= 2 MiB host) plus
    // process-lifetime hadamard_device_signs and context overhead (v5 §3.4).
    const auto info = device_info(device);
    if (info.backend == "Level Zero") return 16ull << 20;
    return 8ull << 20;
}

bool RemoteExperts::drain_and_close(std::string& err) {
    if (device_ < 0) return true;
    const int dev = device_;
    bool ok = true;
    try {
        const OnDevice on(dev);
        if (stream_ && !gpu::stream_sync(stream_)) {
            ok = false;
            if (err.empty()) err = failed(dev, "drain compute stream");
        }
        if (read_stream_ && !gpu::stream_sync(read_stream_)) {
            ok = false;
            if (err.empty()) err = failed(dev, "drain read stream");
        }
        if (ok) {
            if (!cache_.close_synced(dev)) {
                ok = false;
                if (err.empty()) err = failed(dev, "free cache batch");
            }
            const void* ptrs[] = {
                d_x_, d_parts_, d_out_, d_x16_, d_out16_, d_tok_out16_, d_q8_, d_scales_,
                d_scratch_, d_meta_, d_types_, h_x_, h_out_, h_tok_out_, h_x16_, h_out16_,
                h_tok_out16_, h_meta_, read_stage_,
            };
            gpu::free_batch_synced(dev, ptrs, sizeof(ptrs) / sizeof(ptrs[0]));
            if (stream_) gpu::stream_destroy(stream_);
            if (read_stream_) gpu::stream_destroy(read_stream_);
            gpu::settle_vram_fast(dev, 30, 2);
        }
    } catch (const std::exception& e) {
        ok = false;
        if (err.empty()) err = "GPU" + std::to_string(dev) + " experts: close: " + e.what();
    }
    device_ = -1;
    stream_ = nullptr;
    read_stream_ = nullptr;
    read_stage_ = nullptr;
    read_stage_bytes_ = 0;
    h_x_ = h_out_ = h_tok_out_ = d_x_ = d_parts_ = d_out_ = nullptr;
    h_x16_ = h_out16_ = h_tok_out16_ = d_x16_ = d_out16_ = d_tok_out16_ = nullptr;
    h_meta_ = d_meta_ = nullptr;
    d_q8_ = nullptr;
    d_scales_ = nullptr;
    d_scratch_ = nullptr;
    d_types_ = nullptr;
    d_start_ = d_dst_ = d_tok_ = d_count_ = nullptr;
    d_weights_ = nullptr;
    d_ptr_ = nullptr;
    zero_copy_ = false;
    fp16_wire_ = false;
    reduce_mode_ = false;
    n_active_ = 0;
    n_tok_ = 0;
    scratch_bytes_ = 0;
    link_gbs_ = 0.0;
    original_row_.clear();
    layers_present_.clear();
    return ok;
}

void RemoteExperts::close() {
    std::string ignore;
    if (!drain_and_close(ignore) && !ignore.empty())
        std::fprintf(stderr, "%s\n", ignore.c_str());
}

bool RemoteExperts::open(int device, int slots, int64_t layers, int64_t experts,
                         const std::vector<std::pair<int32_t, int32_t>>& ranked,
                         const ExpertCache& primary, ExpertSource& source,
                         std::vector<uint8_t>& claimed, std::string& err, bool fit,
                         int max_window_t, int max_k, uint64_t extra_reserve_bytes,
                         bool* out_no_room) {
    if (out_no_room) *out_no_room = false;
    close();
    if (device < 1 || device >= Runtime::count() || slots <= 0 || ranked.empty() ||
        layers <= 0 || experts <= 0 || claimed.size() != (size_t) layers * (size_t) experts) {
        err = "GPU" + std::to_string(device) + " experts: need the device, ranked experts and positive slot count";
        return false;
    }
    if (max_window_t > 0 && max_k > 0 && !supports_window(max_window_t, max_k)) {
        err = "GPU" + std::to_string(device) + " experts: window shape (" + std::to_string(max_window_t) + " x " +
              std::to_string(max_k) + ") exceeds helper capacity (" + std::to_string(CAP) + ")";
        return false;
    }
    if (std::string why; !computes_layout(why)) {
        err = "GPU" + std::to_string(device) + " experts: " + why + " (--expert-cache-device1..3)";
        return false;
    }
    std::vector<std::pair<int32_t, int32_t>> selected;
    try {
        const OnDevice on(device);
        device_ = device;
        n_expert_ = experts;
        const auto& lay = strata::kernels::cpu::expert_layout();
        size_t free_bytes = 0, total_bytes = 0;
        if (!gpu::mem_info(&free_bytes, &total_bytes)) { err = failed(device, "free memory"); close(); return false; }
        const bool is_igpu = device_info(device).integrated;
        if (is_igpu) free_bytes = igpu_uma_budget_bytes(free_bytes);
        // Runtime check for cross-backend / foreign host-USM registration safety (e.g. Level Zero host USM cannot be
        // registered with a CUDA context): only register the arena on `device` when both GPUs share a SYCL backend and
        // `device` is discrete; integrated GPUs share system RAM and on i915 must never DMA directly from mmap'd files,
        // so always bounce their fills through a device-owned anonymous host staging buffer.
        const bool same_be = gpu::same_backend(0, device);
        std::string why;
        const bool reg_ok = same_be && !is_igpu && source.register_on(device, why);
        if (is_igpu) {
            std::fprintf(stderr,
                         "xestrata: GPU%d experts: integrated GPU (UMA, %.2f GiB RAM budget); using dedicated host staging\n",
                         device, (double) free_bytes / 1073741824.0);
        } else if (!same_be) {
            std::fprintf(stderr,
                         "xestrata: GPU%d experts: cross-backend helper (%s vs %s); using dedicated host staging\n",
                         device, gpu::device_name(0).c_str(), gpu::device_name(device).c_str());
        } else if (!reg_ok) {
            std::fprintf(stderr,
                         "xestrata: GPU%d experts: %s; using dedicated host staging\n",
                         device, why.c_str());
        }
        // Pre-compute runtime scratch & wire reserve so fit=true never over-selects blobs and then OOMs (v5 §3.1, §3.4).
        int64_t est_h = H, est_ff = FF;
        if (lay.native && !lay.fmt.empty()) {
            est_h = est_ff = 0;
            for (const auto& f : lay.fmt) {
                est_h = std::max<int64_t>(est_h, f.n_embd);
                est_ff = std::max<int64_t>(est_ff, f.n_ff);
            }
        }
        size_t est_scratch = std::max<size_t>(
            (size_t) strata::kernels::moe_hit_grouped_scratch_bytes(CAP, est_h, est_ff),
            strata::kernels::native_expert_scratch_bytes(CAP, est_ff));
        if (lay.mixed()) {
            est_scratch = std::max(est_scratch, strata::kernels::bih3_r1q2_grouped_scratch_bytes(CAP, est_h, est_ff));
        }
        const uint64_t runtime_est =
            (uint64_t) est_scratch + (uint64_t) ((int64_t) CAP + (int64_t) strata::kernels::kWindowMaxT * 2) * (uint64_t) est_h * 6ull +
            (lay.mixed() ? (uint64_t) layers * (uint64_t) experts * 2ull : 0ull);
        const uint64_t total_margin = (512ull << 20) + runtime_est + extra_reserve_bytes;

        uint64_t needed = 0;
        selected.reserve((size_t) std::min<int64_t>(slots, layers * experts));
        std::vector<uint8_t> picked(claimed.size(), 0);
        bool saw_unclaimed = false;
        for (const auto& pair : ranked) {
            if (pair.first < 0 || pair.first >= layers || pair.second < 0 || pair.second >= experts) continue;
            const size_t index = (size_t) pair.first * (size_t) experts + (size_t) pair.second;
            if (primary.slot_of(pair.first, pair.second) < 0 && !claimed[index] && !picked[index]) {
                saw_unclaimed = true;
                const uint64_t blob =
                    lay.native ? (lay.blob_bytes(pair.first, pair.second) + 255) / 256 * 256 : lay.max_blob;
                if (fit && needed + blob + total_margin > free_bytes) continue;
                selected.push_back(pair);
                needed += blob;
                picked[index] = 1;
                if ((int) selected.size() >= slots) break;
            }
        }
        if (selected.empty()) {
            if (fit && saw_unclaimed) {
                if (out_no_room) *out_no_room = true;
                err = "GPU" + std::to_string(device) + " experts: insufficient free VRAM after margin";
            } else {
                err = "GPU" + std::to_string(device) + " experts: no unclaimed experts remain";
            }
            close();
            return false;
        }
        // room for the runtime, the staging and the driver's later allocations
        if (needed + (512ull << 20) > free_bytes) {
            err = "GPU" + std::to_string(device) + " experts: slots leave less than 512 MiB free; reduce "
                  "--expert-cache-device" + std::to_string(device);
            close(); return false;
        }
        std::vector<int64_t> sizes;
        if (lay.native) {
            sizes.reserve(selected.size());
            for (const auto& pair : selected) sizes.push_back((int64_t) lay.blob_bytes(pair.first, pair.second));
        }
        const bool cache_ok = lay.native ? cache_.open_sized(sizes, layers, experts, err)
                                         : cache_.open((int64_t) selected.size(), layers, experts,
                                                       (int64_t) lay.max_blob, err);
        if (!cache_ok) { err = "GPU" + std::to_string(device) + " experts: " + err; close(); return false; }
        // Device-local pinned staging buffer for startup fills (and readback verification) whenever direct copy from
        // `source` is not backend-registered or is transient.
        uint8_t* fill_stage = nullptr;
        struct StageGuard {
            uint8_t*& p;
            ~StageGuard() { if (p != nullptr) gpu::free(p); }
        } stage_guard{fill_stage};
        bool force_stage = !same_be || !reg_ok || is_igpu;
        auto ensure_stage = [&](std::string& serr) -> bool {
            if (fill_stage != nullptr) return true;
            const size_t sb = std::max<size_t>((size_t) lay.max_blob, 256);
            if (!gpu::alloc_host(&fill_stage, sb) || fill_stage == nullptr) {
                serr = failed(device, "host fill staging");
                return false;
            }
            return true;
        };
        auto load_staged = [&](int32_t l, int32_t e, int64_t nb, std::string& serr) -> const uint8_t* {
            if (!ensure_stage(serr)) return nullptr;
            const bool tr = source.transient(l, e);
            const uint8_t* raw = tr ? nullptr : source.blob(l, e);
            if (raw != nullptr) {
                std::memcpy(fill_stage, raw, (size_t) nb);
                return fill_stage;
            }
            if (!source.copy_blob(l, e, fill_stage)) {
                serr = "expert source copy_blob failed";
                return nullptr;
            }
            return fill_stage;
        };
        for (const auto& pair : selected) {
            const int32_t slot = cache_.admit(pair.first, pair.second);
            const int64_t nb = (int64_t) lay.blob_bytes(pair.first, pair.second);
            if (slot < 0) {
                err = "GPU" + std::to_string(device) + " experts: cache admit failed";
                close(); return false;
            }
            const bool tr = source.transient(pair.first, pair.second);
            const uint8_t* blob = (!force_stage && !tr) ? source.blob(pair.first, pair.second) : nullptr;
            bool ok_fill = false;
            if (blob != nullptr) {
                ok_fill = cache_.fill_slot_blocking(slot, blob, err, nb);
                if (!ok_fill) {
                    // Runtime fallback: direct copy from source failed, switch to device-owned host staging.
                    err.clear();
                    force_stage = true;
                }
            }
            if (!ok_fill) {
                const uint8_t* sb = load_staged(pair.first, pair.second, nb, err);
                if (sb == nullptr || !cache_.fill_slot_blocking(slot, sb, err, nb)) {
                    err = "GPU" + std::to_string(device) + " experts: " + (err.empty() ? "cache fill failed" : err);
                    close(); return false;
                }
            }
        }
        const auto& first = selected.front();
        const int64_t first_nb = (int64_t) lay.blob_bytes(first.first, first.second);
        const uint8_t* first_ref = (!force_stage && !source.transient(first.first, first.second))
                                       ? source.blob(first.first, first.second)
                                       : load_staged(first.first, first.second, first_nb, err);
        if (first_ref == nullptr ||
            !cache_.verify_slot(cache_.slot_of(first.first, first.second), first_ref, err, first_nb)) {
            err = "GPU" + std::to_string(device) + " experts: " + err;
            close(); return false;
        }

        // the rows' width and the experts' inner size: the model's in the native layouts (either engine's model),
        // else Qwen3.8-Flash-Next's packs'
        h_ = H;
        ff_ = FF;
        if (lay.native && !lay.fmt.empty()) {
            h_ = ff_ = 0;
            for (const auto& f : lay.fmt) {
                h_ = std::max<int64_t>(h_, f.n_embd);
                ff_ = std::max<int64_t>(ff_, f.n_ff);
            }
        }
        size_t scratch = std::max<size_t>(
            (size_t) strata::kernels::moe_hit_grouped_scratch_bytes(CAP, h_, ff_),
            strata::kernels::native_expert_scratch_bytes(CAP, ff_));
        // a mixed pack (R1Q2, a type and a size each expert): the grouped R1Q2 product's scratch, and each expert's
        // (gate/up K, down K) on this device, as the verify window's (moe_window.cpp)
        std::vector<uint8_t> types;
        if (lay.mixed()) {
            scratch = std::max(scratch, strata::kernels::bih3_r1q2_grouped_scratch_bytes(CAP, h_, ff_));
            types.resize((size_t) layers * (size_t) experts * 2);
            for (int64_t l = 0; l < layers; ++l)
                for (int64_t e = 0; e < experts; ++e) {
                    const auto& f = lay.format(l, e);
                    if (!f.r1q2 || f.n_embd != h_ || f.n_ff != ff_ || f.gu_type < 182 || f.gu_type > 194 ||
                        f.d_type < 182 || f.d_type > 194) {
                        err = "GPU" + std::to_string(device) + " experts: invalid mixed R1Q2 geometry or expert type";
                        close(); return false;
                    }
                    const size_t i = lay.expert_index(l, e) * 2;
                    types[i] = (uint8_t) (f.gu_type - 180);
                    types[i + 1] = (uint8_t) (f.d_type - 180);
                }
        }
        const size_t rows = (size_t) CAP * h_ * sizeof(float);
        const size_t tok_rows = (size_t) strata::kernels::kWindowMaxT * h_ * sizeof(float);
        const size_t q8_bytes = (size_t) CAP * (h_ / 32) * 36;
        const size_t scale_bytes = (size_t) CAP * (h_ / 32) * sizeof(float);
        stream_ = gpu::stream_create();
        read_stream_ = gpu::stream_create_copy();
        const char* step = stream_ == nullptr                                   ? "stream"
                         : read_stream_ == nullptr                              ? "cache read stream"
                         : !gpu::alloc_host(&h_x_, rows)                        ? "input staging"
                         : !gpu::alloc_host(&h_out_, rows)                      ? "result staging"
                         : !gpu::alloc_host(&h_tok_out_, tok_rows)              ? "reduced result staging"
                         : !gpu::alloc_host(&h_meta_, sizeof(RemoteMeta))       ? "metadata staging"
                         : !gpu::alloc_device(&d_x_, rows)                      ? "input"
                         : !gpu::alloc_device(&d_parts_, rows)                  ? "expert parts"
                         : !gpu::alloc_device(&d_out_, tok_rows)                ? "reduced result"
                         : !gpu::alloc_device(&d_q8_, q8_bytes)                 ? "activation"
                         : !gpu::alloc_device(&d_scales_, scale_bytes)          ? "activation scales"
                         : !gpu::alloc_device(&d_scratch_, scratch)             ? "scratch"
                         : !gpu::alloc_device(&d_meta_, sizeof(RemoteMeta))     ? "group metadata"
                         : !types.empty() && (!gpu::alloc_device(&d_types_, types.size()) ||
                                              !gpu::copy(d_types_, types.data(), types.size())) ? "expert types"
                                                                                : nullptr;
        if (step != nullptr) { err = failed(device, step); close(); return false; }
        scratch_bytes_ = (uint64_t) rows + (uint64_t) rows + (uint64_t) tok_rows + (uint64_t) q8_bytes +
                         (uint64_t) scale_bytes + (uint64_t) scratch + (uint64_t) sizeof(RemoteMeta) +
                         (uint64_t) types.size();
        // Zero copy: the helper's kernels read their input from, and write their compact rows into, its own host USM
        // (scatter mode only; disabled during weighted token reduction per v5 §2.3.1).
        const char* zc = strata::env_get("REMOTE_ZEROCOPY");
        zero_copy_ = !(zc && zc[0] == '0') && gpu::kernels_read_host(h_x_) && gpu::kernels_read_host(h_out_);
        // Candidate 3: FP16 activation/result wire transfer for slow helper links (OCuLink / USB4 / PCIe x4).
        // XESTRATA_REMOTE_FP16=1 forces FP16, =0 forces FP32, unset/auto probes host<->helper round-trip BW.
        const char* fp16_env = strata::env_get("REMOTE_FP16");
        link_gbs_ = 0.0;
        if (fp16_env != nullptr && fp16_env[0] == '1') {
            fp16_wire_ = true;
        } else if (fp16_env != nullptr && fp16_env[0] == '0') {
            fp16_wire_ = false;
        } else if (rows > 0) {
            (void) gpu::copy_async(d_x_, h_x_, rows, stream_);
            (void) gpu::copy_async(h_out_, d_parts_, rows, stream_);
            (void) gpu::stream_sync(stream_);
            constexpr int kReps = 4;
            const auto t0 = std::chrono::steady_clock::now();
            bool ok_probe = true;
            for (int r = 0; r < kReps && ok_probe; ++r)
                ok_probe = gpu::copy_async(d_x_, h_x_, rows, stream_) &&
                           gpu::copy_async(h_out_, d_parts_, rows, stream_);
            if (ok_probe && gpu::stream_sync(stream_)) {
                const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                if (sec > 1e-9) link_gbs_ = (double) (2ull * rows * kReps) / (sec * 1e9);
            }
            fp16_wire_ = remote_fp16_auto_choose(link_gbs_);
        }
        if (fp16_wire_) {
            const size_t rows16 = (size_t) CAP * h_ * sizeof(uint16_t);
            const size_t tok_rows16 = (size_t) strata::kernels::kWindowMaxT * h_ * sizeof(uint16_t);
            const char* step16 = !gpu::alloc_host(&h_x16_, rows16)           ? "fp16 input staging"
                               : !gpu::alloc_host(&h_out16_, rows16)         ? "fp16 result staging"
                               : !gpu::alloc_host(&h_tok_out16_, tok_rows16) ? "fp16 reduced result staging"
                               : !gpu::alloc_device(&d_x16_, rows16)         ? "fp16 input"
                               : !gpu::alloc_device(&d_out16_, rows16)       ? "fp16 result"
                               : !gpu::alloc_device(&d_tok_out16_, tok_rows16) ? "fp16 reduced result"
                                                                             : nullptr;
            if (step16 != nullptr) { err = failed(device, step16); close(); return false; }
            scratch_bytes_ += (uint64_t) rows16 + (uint64_t) rows16 + (uint64_t) tok_rows16;
            zero_copy_ = zero_copy_ && gpu::kernels_read_host(h_x16_) && gpu::kernels_read_host(h_out16_);
            std::fprintf(stderr,
                         "xestrata: GPU%d experts: FP16 wire transfer ON (link %.1f GB/s; XESTRATA_REMOTE_FP16=0 disables)\n",
                         device, link_gbs_);
        }
        auto* meta = (RemoteMeta*) d_meta_;
        d_ptr_ = meta->ptr;
        d_start_ = meta->start;
        d_dst_ = meta->dst;
        d_tok_ = meta->tok;
        d_weights_ = meta->weights;
        d_count_ = &meta->count;
    } catch (const std::exception& e) {
        err = "GPU" + std::to_string(device) + " experts: " + e.what();
        close();
        return false;
    }
    owned_.assign(CAP, 0);
    layers_present_.assign((size_t) layers, 0);
    group_of_.resize(CAP);
    group_id_.reserve(CAP);
    ptr_.reserve(CAP);
    start_.reserve(CAP + 1);
    dst_.reserve(CAP);
    tok_.reserve(CAP);
    original_row_.reserve(CAP);
    computed_ = 0;
    launched_layers_ = 0;
    returned_bytes_ = full_row_bytes_ = 0;
    for (const auto& pair : selected) {
        layers_present_[(size_t) pair.first] = 1;
        claimed[(size_t) pair.first * (size_t) experts + (size_t) pair.second] = 1;
    }
    return true;
}

bool RemoteExperts::begin(int64_t layer, const float* x, const int32_t* ids, int64_t n_tok,
                          int64_t k, const int32_t* kind, const int32_t* primary_res,
                          std::string& err, const float* weights) {
    // cumulative host time in here (staging and launches), reported per request by the driver
    struct Timer { double& acc; std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
        ~Timer() { acc += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); } } timer{ms_begin_};
    // Always clear per-layer state BEFORE any early return (v5 §2.3.1).
    n_active_ = 0;
    n_tok_ = 0;
    groups_ = 0;
    reduce_mode_ = false;
    std::fill(owned_.begin(), owned_.end(), 0);
    group_id_.clear(); ptr_.clear(); start_.clear(); dst_.clear(); tok_.clear(); original_row_.clear();

    if (device_ < 0 || x == nullptr || ids == nullptr || k <= 0 || n_tok <= 0 ||
        n_tok > strata::kernels::kWindowMaxT || n_tok > CAP / k ||
        layer < 0 || (size_t) layer >= layers_present_.size()) {
        err = "GPU" + std::to_string(device_) + " experts: invalid layer, routing width or window size";
        return false;
    }
    const int64_t n = n_tok * k;
    n_tok_ = n_tok;
    reduce_mode_ = (weights != nullptr) && (strata::env_auto("REMOTE_REDUCE") != 0);
    if (!layers_present_[(size_t) layer]) return true;
    std::fill(group_of_.begin(), group_of_.begin() + n, -1);
    for (int64_t i = 0; i < n; ++i) {
        const int32_t e = ids[i];
        if ((kind && kind[i] != -1) || e < 0 || e >= n_expert_ ||
            (primary_res && primary_res[(size_t) layer * (size_t) n_expert_ + (size_t) e] >= 0)) continue;
        const int32_t slot = cache_.slot_of(layer, e);
        if (slot < 0) continue;
        if (reduce_mode_ && !std::isfinite(weights[i])) {
            err = "GPU" + std::to_string(device_) + " experts: non-finite routing weight";
            return false;
        }
        owned_[(size_t) i] = 1;
        int32_t group = -1;
        for (size_t g = 0; g < group_id_.size(); ++g)
            if (group_id_[g] == e) { group = (int32_t) g; break; }
        if (group < 0) {
            group = (int32_t) group_id_.size();
            group_id_.push_back(e);
            ptr_.push_back((unsigned long long) cache_.device_slot(slot));
        }
        group_of_[(size_t) i] = group;
        ++computed_;
    }
    if (group_id_.empty()) return true;
    for (size_t g = 0; g < group_id_.size(); ++g) {
        start_.push_back((int32_t) dst_.size());
        for (int64_t i = 0; i < n; ++i) if (group_of_[(size_t) i] == (int32_t) g) {
            // the kernels read the activation from `tok`, so the output rows are packed densely in d_parts_
            original_row_.push_back((int32_t) i);
            dst_.push_back((int32_t) dst_.size());
            tok_.push_back((int32_t) (i / k));
        }
    }
    start_.push_back((int32_t) dst_.size());
    n_active_ = (int64_t) dst_.size();
    // Buffers of this helper's own live until its GPU has read them: the CPU pool writes other rows meanwhile.
    if (fp16_wire_) {
        const int64_t n_in = n_tok * h_;
        for (int64_t j = 0; j < n_in; ++j) {
            const float v = x[j];
            if (!std::isfinite(v) || std::fabs(v) > 65504.0f) {
                err = "GPU" + std::to_string(device_) + " experts: non-finite or FP16-overflowing activation input";
                return false;
            }
            h_x16_[j] = strata::kernels::f16_from_f32(v);
        }
    } else {
        std::memcpy(h_x_, x, (size_t) n_tok * h_ * sizeof(float));
    }
    auto* meta = (RemoteMeta*) h_meta_;
    std::memcpy(meta->ptr, ptr_.data(), ptr_.size() * sizeof(ptr_[0]));
    std::memcpy(meta->start, start_.data(), start_.size() * sizeof(start_[0]));
    std::memcpy(meta->dst, dst_.data(), dst_.size() * sizeof(dst_[0]));
    std::memcpy(meta->tok, tok_.data(), tok_.size() * sizeof(tok_[0]));
    for (size_t j = 0; j < original_row_.size(); ++j) {
        const int32_t orig = original_row_[j];
        meta->ids[j] = ids[orig];
        meta->weights[j] = reduce_mode_ ? weights[orig] : 1.0f;
    }
    meta->count = (int32_t) group_id_.size();
    groups_ = (int32_t) group_id_.size();
    const bool use_zc = !reduce_mode_ && zero_copy_;
    const int64_t out_rows = reduce_mode_ ? n_tok : (int64_t) dst_.size();
    const uint64_t compact_bytes = (uint64_t) out_rows * h_ * (fp16_wire_ ? sizeof(uint16_t) : sizeof(float));
    try {
        const OnDevice on(device_);
        void* s = stream_;
        if (fp16_wire_) {
            if ((!use_zc && !gpu::copy_async(d_x16_, h_x16_, (size_t) n_tok * h_ * sizeof(uint16_t), s)) ||
                !gpu::copy_async(d_meta_, h_meta_, sizeof(RemoteMeta), s)) {
                err = failed(device_, "copy input");
                return false;
            }
            strata::kernels::f16_to_f32_bulk(use_zc ? h_x16_ : d_x16_, d_x_, n_tok * h_, s);
        } else if ((!use_zc && !gpu::copy_async(d_x_, h_x_, (size_t) n_tok * h_ * sizeof(float), s)) ||
                   !gpu::copy_async(d_meta_, h_meta_, sizeof(RemoteMeta), s)) {
            err = failed(device_, "copy input");
            return false;
        }
        const float* xin = (fp16_wire_ || !use_zc) ? d_x_ : h_x_;
        float* parts_out = (reduce_mode_ || fp16_wire_ || !use_zc) ? d_parts_ : h_out_;
        const auto& lay = strata::kernels::cpu::expert_layout();
        if (lay.native) {
            const auto& fmt = lay.fmt[(size_t) layer];
            if (fmt.had_gu) {   // APR: Hadamard-folded gate/up take H (s * x), rotated into the device rows
                strata::kernels::hadamard_rows(xin, d_x_, n_tok, h_, fmt.had_block,
                                               strata::kernels::hadamard_device_signs(fmt.gu_signs, (int) h_), s);
                xin = d_x_;
            }
            auto small_blk = [](int t) {
                return t < 0 || t == 2 || t == 3 || t == 6 || t == 7 || t == 8 || t == 20 || t == 40 || t == 42;
            };
            const auto q8_rule =
                (fmt.act == strata::kernels::kActSitu && small_blk(fmt.gu_type) && small_blk(fmt.up_type))
                    ? strata::kernels::Q81Rule::Decode
                    : strata::kernels::Q81Rule::Canon;
            strata::kernels::quantize_q8_1(xin, d_q8_, h_, n_tok, q8_rule, s);
            // APR: and the down weights the rotated h
            const float* d_signs = fmt.had_d ? strata::kernels::hadamard_device_signs(fmt.d_signs, (int) fmt.n_ff)
                                             : nullptr;
            if (lay.mixed()) {   // R1Q2, a type each expert: the verify window's grouped product (moe_window.cpp)
                strata::kernels::Bih3R1q2Layer B;
                B.n_embd = (int) fmt.n_embd;
                B.n_ff = (int) fmt.n_ff;
                B.n_expert = (int) lay.n_expert;
                B.k_pairs = d_types_ + (size_t) layer * (size_t) lay.n_expert * 2;
                B.route_ids = static_cast<const RemoteMeta*>(d_meta_)->ids;
                B.had_block = fmt.had_d ? fmt.had_block : 0;
                B.d_signs = d_signs;
                std::memcpy(B.p2, fmt.p2, sizeof B.p2);
                strata::kernels::bih3_r1q2_grouped(B, d_ptr_, d_start_, d_count_, d_dst_, d_tok_, groups_,
                                                   (int64_t) dst_.size(), d_q8_, d_scratch_, parts_out, s);
            } else {
                auto L = strata::kernels::native_expert_layout(fmt.gu_type, fmt.d_type, fmt.n_embd, fmt.n_ff,
                                                               fmt.up_type, fmt.has_gate);
                L.act = fmt.act;
                L.situ_beta = fmt.situ_beta;
                L.situ_linear_beta = fmt.situ_linear_beta;
                if (fmt.had_d) {
                    L.had_block = fmt.had_block;
                    L.d_signs = d_signs;
                }
                strata::kernels::native_expert_grouped(L, d_ptr_, d_start_, d_count_, d_dst_, d_tok_, groups_,
                                                       (int64_t) dst_.size(), d_q8_, d_scratch_, parts_out, s);
            }
        } else {
            strata::kernels::quantize_q8_0_scaled(xin, d_q8_, d_scales_, n_tok * h_, s);
            strata::kernels::moe_grouped_s2_window(d_ptr_, d_start_, d_count_, d_dst_, d_tok_, groups_,
                                                   (int64_t) dst_.size(), d_q8_, d_scales_, d_scratch_, parts_out, s,
                                                   (int) n_tok, (int) h_, (int) ff_);
        }
        if (reduce_mode_) {
            // Separate allocation d_out_[kWindowMaxT, H]: weighted FP32 reduction in ascending j order.
            strata::kernels::remote_weighted_token_reduce(d_parts_, d_tok_, d_weights_, (int) dst_.size(), (int) n_tok,
                                                          h_, d_out_, s);
            if (fp16_wire_) {
                strata::kernels::f32_to_f16_bulk(d_out_, d_tok_out16_, n_tok * h_, s);
                if (!gpu::copy_async(h_tok_out16_, d_tok_out16_, (size_t) compact_bytes, s)) {
                    err = failed(device_, "copy reduced fp16 results");
                    return false;
                }
            } else if (!gpu::copy_async(h_tok_out_, d_out_, (size_t) compact_bytes, s)) {
                err = failed(device_, "copy reduced results");
                return false;
            }
        } else {
            if (fp16_wire_) {
                strata::kernels::f32_to_f16_bulk(d_parts_, use_zc ? h_out16_ : d_out16_, (int64_t) dst_.size() * h_, s);
                if (!use_zc && !gpu::copy_async(h_out16_, d_out16_, (size_t) compact_bytes, s)) {
                    err = failed(device_, "copy results");
                    return false;
                }
            } else if (!use_zc && !gpu::copy_async(h_out_, d_parts_, (size_t) compact_bytes, s)) {
                err = failed(device_, "copy results");
                return false;
            }
        }
    } catch (const std::exception& e) {
        err = "GPU" + std::to_string(device_) + " experts: " + e.what();
        return false;
    }
    ++launched_layers_;
    launched_at_ = std::chrono::steady_clock::now();
    returned_bytes_ += compact_bytes;
    full_row_bytes_ += (uint64_t) n * h_ * sizeof(float);
    return true;
}

bool RemoteExperts::wait_stream_(std::string& err) {
    static const bool spin = [] {
        const char* v = strata::env_get("REMOTE_SPIN");
        return v == nullptr || std::strtol(v, nullptr, 10) != 0;
    }();
    const auto w0 = std::chrono::steady_clock::now();
    try {
        const OnDevice on(device_);
        bool done = false;
        if (spin && run_avg_ms_ > 0) {
            const auto bound = launched_at_ + std::chrono::duration<double, std::milli>(4.0 * run_avg_ms_);
            for (;;) {
                const gpu::Status st = gpu::stream_status(stream_);
                if (st == gpu::Status::Failed) { err = failed(device_, "finish"); return false; }
                if (st == gpu::Status::Done) { done = true; break; }
                if (std::chrono::steady_clock::now() > bound) break;
                strata::platform::spin_pause(4096, 16);
            }
        }
        if (!done && !gpu::stream_sync(stream_)) { err = failed(device_, "finish"); return false; }
    } catch (const std::exception& e) {
        err = "GPU" + std::to_string(device_) + " experts: " + e.what();
        return false;
    }
    const auto w1 = std::chrono::steady_clock::now();
    ms_wait_ += std::chrono::duration<double, std::milli>(w1 - w0).count();
    const double run = std::chrono::duration<double, std::milli>(w1 - launched_at_).count();
    run_avg_ms_ = run_avg_ms_ > 0 ? 0.9 * run_avg_ms_ + 0.1 * run : run;
    return true;
}

bool RemoteExperts::finish_reduced(float* tok_out, bool accumulate, std::string& err) {
    if (!reduce_mode_) {
        err = "GPU" + std::to_string(device_) + " experts: finish_reduced called while scatter mode was frozen";
        return false;
    }
    const int64_t elems = n_tok_ * h_;
    if (n_active_ == 0 || group_id_.empty()) {
        if (!accumulate && tok_out != nullptr && elems > 0) {
            std::memset(tok_out, 0, (size_t) elems * sizeof(float));
        }
        return true;
    }
    if (tok_out == nullptr || elems <= 0) {
        err = "GPU" + std::to_string(device_) + " experts: invalid reduced output buffer";
        return false;
    }
    if (!wait_stream_(err)) return false;
    if (fp16_wire_) {
        for (int64_t j = 0; j < elems; ++j) {
            const float v = strata::kernels::f32_from_f16(h_tok_out16_[j]);
            if (!std::isfinite(v)) {
                err = "GPU" + std::to_string(device_) + " experts: non-finite or FP16-overflowing reduced result";
                return false;
            }
            tok_out[j] = accumulate ? (tok_out[j] + v) : v;
        }
    } else {
        for (int64_t j = 0; j < elems; ++j) {
            const float v = h_tok_out_[j];
            if (!std::isfinite(v)) {
                err = "GPU" + std::to_string(device_) + " experts: non-finite reduced result";
                return false;
            }
            tok_out[j] = accumulate ? (tok_out[j] + v) : v;
        }
    }
    return true;
}

bool RemoteExperts::finish(float* out, std::string& err) {
    if (reduce_mode_) return finish_reduced(out, /*accumulate=*/false, err);
    if (group_id_.empty()) return true;
    if (!wait_stream_(err)) return false;
    if (fp16_wire_) {
        for (size_t i = 0; i < original_row_.size(); ++i) {
            float* dst_row = out + (size_t) original_row_[i] * h_;
            const uint16_t* src_row = h_out16_ + i * h_;
            for (int64_t j = 0; j < h_; ++j) {
                const float v = strata::kernels::f32_from_f16(src_row[j]);
                if (!std::isfinite(v)) {
                    err = "GPU" + std::to_string(device_) + " experts: non-finite FP16 scatter result";
                    return false;
                }
                dst_row[j] = v;
            }
        }
    } else {
        for (size_t i = 0; i < original_row_.size(); ++i)
            std::memcpy(out + (size_t) original_row_[i] * h_, h_out_ + i * h_, (size_t) h_ * sizeof(float));
    }
    return true;
}

bool RemoteExperts::copy_cached_blobs(const int32_t* layers, const int32_t* experts, uint8_t* const* dst,
                                      size_t n, uint8_t* hit, std::string& err) {
    std::fill(hit, hit + n, 0);
    if (device_ < 0 || read_stream_ == nullptr || n == 0) return true;
    const auto& lay = strata::kernels::cpu::expert_layout();
    std::lock_guard<std::mutex> lock(read_mu_);
    try {
        const OnDevice on(device_);
        const bool same_be = gpu::same_backend(0, device_);
        if (!same_be) {
            const size_t need = std::max<size_t>((size_t) lay.max_blob, 256);
            if (read_stage_ == nullptr || read_stage_bytes_ < need) {
                if (read_stage_ != nullptr) { gpu::free(read_stage_); read_stage_ = nullptr; read_stage_bytes_ = 0; }
                if (!gpu::alloc_host(&read_stage_, need) || read_stage_ == nullptr) {
                    err = failed(device_, "cache read staging");
                    return false;
                }
                read_stage_bytes_ = need;
            }
            for (size_t i = 0; i < n; ++i) {
                if (dst[i] == nullptr) continue;
                const int32_t slot = cache_.slot_of(layers[i], experts[i]);
                if (slot < 0) continue;
                const size_t nb = (size_t) lay.blob_bytes(layers[i], experts[i]);
                if (!gpu::copy_async(read_stage_, cache_.device_slot(slot), nb, read_stream_) ||
                    !gpu::stream_sync(read_stream_)) {
                    err = failed(device_, "cache read");
                    return false;
                }
                std::memcpy(dst[i], read_stage_, nb);
                hit[i] = 1;
            }
            return true;
        }
        bool queued = false;
        for (size_t i = 0; i < n; ++i) {
            if (dst[i] == nullptr) continue;
            const int32_t slot = cache_.slot_of(layers[i], experts[i]);
            if (slot < 0) continue;
            if (!gpu::copy_async(dst[i], cache_.device_slot(slot), (size_t) lay.blob_bytes(layers[i], experts[i]),
                                 read_stream_)) {
                err = failed(device_, "cache read");
                // nothing may still be writing a caller's buffer when this returns: if the drain fails, forget
                // every hit and let the caller refill all of them from its fallback
                if (!gpu::stream_sync(read_stream_)) std::fill(hit, hit + n, 0);
                return false;
            }
            hit[i] = 1;
            queued = true;
        }
        if (queued && !gpu::stream_sync(read_stream_)) {
            err = failed(device_, "cache read wait");
            std::fill(hit, hit + n, 0);   // a failed wait means no copied buffer may be trusted
            return false;
        }
    } catch (const std::exception& e) {
        err = "GPU" + std::to_string(device_) + " experts: " + e.what();
        std::fill(hit, hit + n, 0);
        return false;
    }
    return true;
}

bool RemotePrefillSource::copy_blob(int64_t layer, int64_t expert, uint8_t* dst) {
    if (dst != nullptr && from_helper(layer, expert)) {
        const int32_t l = (int32_t) layer, e = (int32_t) expert;
        uint8_t* d = dst;
        std::string err;
        for (RemoteExperts* h : helpers_) {
            uint8_t got = 0;
            const bool ok = h->copy_cached_blobs(&l, &e, &d, 1, &got, err);
            if (got) {
                helper_blobs_.fetch_add(1, std::memory_order_relaxed);
                helper_bytes_.fetch_add(strata::kernels::cpu::expert_layout().blob_bytes(layer, expert),
                                        std::memory_order_relaxed);
                return true;
            }
            if (!ok) break;
        }
        warn(err);
    }
    return fallback_.copy_blob(layer, expert, dst);
}

void RemotePrefillSource::warn(const std::string& err) {
    if (err.empty() || warned_.exchange(true)) return;
    std::fprintf(stderr, "prefill: a helper cache read failed (%s); the file source fills that blob instead\n",
                 err.c_str());
}

}  // namespace strata::core
