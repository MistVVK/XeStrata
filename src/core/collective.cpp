// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/core/collective.cpp - Native spinless SYCL CollectiveGroup implementation (v2 §4.1, B07–B09).
#include "strata/core/collective.hpp"

#include "strata/core/device.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/runtime.hpp"
#include "strata/core/stage_handoff.hpp"
#include "strata/core/topology_probe.hpp"
#include "strata/platform/env.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <limits>
#include <set>
#include <thread>

namespace strata::core {

namespace {

inline float bf16_to_f32(uint16_t h) noexcept {
    uint32_t u = static_cast<uint32_t>(h) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    const uint32_t lsb = (u >> 16) & 1u;
    const uint32_t rounding_bias = 0x7fffu + lsb;
    return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

inline float fp16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x03ffu;
    uint32_t u = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            u = sign;
        } else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x03ffu;
            u = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        u = sign | 0x7f800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_fp16(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    const uint16_t sign = static_cast<uint16_t>((u >> 16) & 0x8000u);
    const int exp = static_cast<int>((u >> 23) & 0xffu) - 127;
    const uint32_t mant = u & 0x007fffffu;
    if (exp == 128) {
        if (mant == 0u) return static_cast<uint16_t>(sign | 0x7c00u);
        return static_cast<uint16_t>(sign | 0x7e00u | static_cast<uint16_t>(mant >> 13));
    }
    if (exp > 15) return static_cast<uint16_t>(sign | 0x7c00u);
    if (exp >= -14) {
        const uint32_t h_exp = static_cast<uint32_t>(exp + 15) << 10;
        const uint32_t round_bit = 0x1000u;
        uint32_t h_mant = mant >> 13;
        const uint32_t rem = mant & 0x1fffu;
        if (rem > round_bit || (rem == round_bit && (h_mant & 1u) != 0u)) {
            ++h_mant;
            if (h_mant == 0x0400u) return static_cast<uint16_t>(sign | (h_exp + 0x0400u));
        }
        return static_cast<uint16_t>(sign | h_exp | h_mant);
    }
    if (exp < -25) return sign;
    const uint32_t m = mant | 0x00800000u;
    const int shift = -14 - exp + 13;
    const uint32_t half = 1u << (shift - 1);
    uint32_t h_mant = m >> shift;
    const uint32_t rem = m & ((1u << shift) - 1u);
    if (rem > half || (rem == half && (h_mant & 1u) != 0u)) ++h_mant;
    return static_cast<uint16_t>(sign | h_mant);
}

inline size_t owner_slice_begin(size_t total_elems, int rank, int world) noexcept {
    const size_t q = total_elems / static_cast<size_t>(world);
    const size_t r = total_elems % static_cast<size_t>(world);
    return q * static_cast<size_t>(rank) + (r * static_cast<size_t>(rank)) / static_cast<size_t>(world);
}

inline bool device_is_integrated_safe(int dev) {
    if (dev < 0 || dev >= Runtime::count()) return false;
    return integrated_gpu(Runtime::at(dev).device());
}

/// Spinless FP32 -> BF16/FP16 device wire pack kernel (caller buffers are always FP32).
void launch_pack_f32_to_wire(int dev, gpu::Stream stream, CollectiveCodec codec, const float* src_f32, void* dst_wire,
                             size_t count) {
    if (count == 0 || codec == CollectiveCodec::Fp32) return;
    const OnDevice on(dev);
    sycl::queue& q = Runtime::at(dev).stream(stream);
    if (codec == CollectiveCodec::Bf16) {
        auto* dst = static_cast<uint16_t*>(dst_wire);
        q.parallel_for(sycl::range<1>(count), [=](sycl::id<1> idx) {
            const size_t i = idx[0];
            const uint32_t u = sycl::bit_cast<uint32_t>(src_f32[i]);
            if ((u & 0x7fffffffu) > 0x7f800000u) {
                dst[i] = static_cast<uint16_t>((u >> 16) | 0x0040u);
            } else {
                const uint32_t lsb = (u >> 16) & 1u;
                dst[i] = static_cast<uint16_t>((u + 0x7fffu + lsb) >> 16);
            }
        });
    } else {
        auto* dst = static_cast<sycl::half*>(dst_wire);
        q.parallel_for(sycl::range<1>(count), [=](sycl::id<1> idx) {
            const size_t i = idx[0];
            dst[i] = static_cast<sycl::half>(src_f32[i]);
        });
    }
}

/// Spinless BF16/FP16 wire -> FP32 device unpack kernel (caller buffers are always FP32).
void launch_unpack_wire_to_f32(int dev, gpu::Stream stream, CollectiveCodec codec, const void* src_wire,
                               float* dst_f32, size_t count) {
    if (count == 0 || codec == CollectiveCodec::Fp32) return;
    const OnDevice on(dev);
    sycl::queue& q = Runtime::at(dev).stream(stream);
    if (codec == CollectiveCodec::Bf16) {
        const auto* src = static_cast<const uint16_t*>(src_wire);
        q.parallel_for(sycl::range<1>(count), [=](sycl::id<1> idx) {
            const size_t i = idx[0];
            dst_f32[i] = sycl::bit_cast<float>(static_cast<uint32_t>(src[i]) << 16);
        });
    } else {
        const auto* src = static_cast<const sycl::half*>(src_wire);
        q.parallel_for(sycl::range<1>(count), [=](sycl::id<1> idx) {
            const size_t i = idx[0];
            dst_f32[i] = static_cast<float>(src[i]);
        });
    }
}

/// Spinless 1-work-item-per-element local owner FP32 reduction kernel (reads ONLY local device USM pointers).
/// Strict fixed addition order r = 0..N-1 (v2 §4.1, B08, B09).
void launch_local_reduce_kernel(int dev, gpu::Stream stream, int world, CollectiveCodec codec,
                                const std::array<const void*, CollectiveGroup::kMaxRanks>& local_in,
                                void* local_out, size_t count) {
    if (count == 0) return;
    const OnDevice on(dev);
    sycl::queue& q = Runtime::at(dev).stream(stream);
    if (codec == CollectiveCodec::Fp32) {
        const float* p0 = static_cast<const float*>(local_in[0]);
        const float* p1 = static_cast<const float*>(local_in[1]);
        const float* p2 = world > 2 ? static_cast<const float*>(local_in[2]) : nullptr;
        const float* p3 = world > 3 ? static_cast<const float*>(local_in[3]) : nullptr;
        float* dst = static_cast<float*>(local_out);
        q.parallel_for(sycl::range<1>(count), [=](sycl::id<1> idx) {
            const size_t i = idx[0];
            float acc = p0[i] + p1[i];
            if (world > 2) acc += p2[i];
            if (world > 3) acc += p3[i];
            dst[i] = acc;
        });
    } else if (codec == CollectiveCodec::Bf16) {
        const uint16_t* p0 = static_cast<const uint16_t*>(local_in[0]);
        const uint16_t* p1 = static_cast<const uint16_t*>(local_in[1]);
        const uint16_t* p2 = world > 2 ? static_cast<const uint16_t*>(local_in[2]) : nullptr;
        const uint16_t* p3 = world > 3 ? static_cast<const uint16_t*>(local_in[3]) : nullptr;
        uint16_t* dst = static_cast<uint16_t*>(local_out);
        q.parallel_for(sycl::range<1>(count), [=](sycl::id<1> idx) {
            const size_t i = idx[0];
            auto load_bf16 = [](uint16_t h) -> float {
                return sycl::bit_cast<float>(static_cast<uint32_t>(h) << 16);
            };
            float acc = load_bf16(p0[i]) + load_bf16(p1[i]);
            if (world > 2) acc += load_bf16(p2[i]);
            if (world > 3) acc += load_bf16(p3[i]);
            const uint32_t u = sycl::bit_cast<uint32_t>(acc);
            if ((u & 0x7fffffffu) > 0x7f800000u) {
                dst[i] = static_cast<uint16_t>((u >> 16) | 0x0040u);
            } else {
                const uint32_t lsb = (u >> 16) & 1u;
                dst[i] = static_cast<uint16_t>((u + 0x7fffu + lsb) >> 16);
            }
        });
    } else {
        const sycl::half* p0 = static_cast<const sycl::half*>(local_in[0]);
        const sycl::half* p1 = static_cast<const sycl::half*>(local_in[1]);
        const sycl::half* p2 = world > 2 ? static_cast<const sycl::half*>(local_in[2]) : nullptr;
        const sycl::half* p3 = world > 3 ? static_cast<const sycl::half*>(local_in[3]) : nullptr;
        sycl::half* dst = static_cast<sycl::half*>(local_out);
        q.parallel_for(sycl::range<1>(count), [=](sycl::id<1> idx) {
            const size_t i = idx[0];
            float acc = static_cast<float>(p0[i]) + static_cast<float>(p1[i]);
            if (world > 2) acc += static_cast<float>(p2[i]);
            if (world > 3) acc += static_cast<float>(p3[i]);
            dst[i] = static_cast<sycl::half>(acc);
        });
    }
}

}  // namespace

bool resolve_tp_codec(const char* env_raw, CollectiveCodec& out, bool& is_auto, std::string& err,
                      bool allow_auto_bf16) {
    is_auto = false;
    std::string raw;
    if (env_raw != nullptr) {
        const char* b = env_raw;
        while (*b != '\0' && std::isspace(static_cast<unsigned char>(*b))) ++b;
        const char* e = b + std::strlen(b);
        while (e > b && std::isspace(static_cast<unsigned char>(*(e - 1)))) --e;
        raw.assign(b, e);
        for (char& ch : raw) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    if (raw.empty() || raw == "auto") {
        is_auto = true;
        out = allow_auto_bf16 ? CollectiveCodec::Bf16 : CollectiveCodec::Fp32;
        return true;
    }
    if (raw == "fp32" || raw == "f32") {
        out = CollectiveCodec::Fp32;
        return true;
    }
    if (raw == "bf16") {
        out = CollectiveCodec::Bf16;
        return true;
    }
    if (raw == "fp16" || raw == "f16") {
        out = CollectiveCodec::Fp16;
        return true;
    }
    err = "resolve_tp_codec: invalid XESTRATA_TP_CODEC value '" + raw + "' (expected auto, fp32, bf16, or fp16)";
    return false;
}

CollectiveGroup::~CollectiveGroup() { close(); }

std::string CollectiveGroup::abort_reason() const {
    std::lock_guard<std::mutex> lk(abort_mu_);
    return abort_reason_;
}

void CollectiveGroup::abort(const std::string& reason) {
    bool expected = false;
    if (aborted_.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
        std::lock_guard<std::mutex> lk(abort_mu_);
        abort_reason_ = reason;
    }
    quarantined_.store(true, std::memory_order_release);
}

bool CollectiveGroup::next_seq(uint64_t& out_seq, std::string& err) {
    if (!initialized_) {
        err = "CollectiveGroup::next_seq: group not initialized";
        return false;
    }
    if (aborted()) {
        err = "CollectiveGroup::next_seq: group aborted (" + abort_reason() + ")";
        return false;
    }
    if (next_seq_ == std::numeric_limits<uint64_t>::max()) {
        err = "CollectiveGroup::next_seq: sequence exhausted; drain and bump epoch required";
        return false;
    }
    out_seq = next_seq_++;
    return true;
}

bool CollectiveGroup::validate_devices_and_probe(std::string& err) {
    const int n_vis = Runtime::count();
    if (spec_.ordered_devices.size() != 2u && spec_.ordered_devices.size() != 4u) {
        err = "CollectiveGroup::init: TP world_size must be 2 or 4 (got " +
              std::to_string(spec_.ordered_devices.size()) + ")";
        return false;
    }
    std::set<int> uniq;
    world_size_ = static_cast<int>(spec_.ordered_devices.size());
    for (int r = 0; r < world_size_; ++r) {
        const int d = spec_.ordered_devices[(size_t) r];
        if (d < 0 || d >= n_vis) {
            err = "CollectiveGroup::init: invalid device ordinal " + std::to_string(d);
            return false;
        }
        if (!uniq.insert(d).second && !spec_.allow_same_device) {
            err = "CollectiveGroup::init: duplicate device ordinal " + std::to_string(d);
            return false;
        }
        devices_[(size_t) r] = d;
    }
    const bool has_dup_devices = (uniq.size() < static_cast<size_t>(world_size_));
    if (spec_.max_rows <= 0 || spec_.H <= 0) {
        err = "CollectiveGroup::init: max_rows and H must be positive";
        return false;
    }
    size_t elems = 0, hidden_bytes = 0;
    if (!checked_mul_size(static_cast<size_t>(spec_.max_rows), static_cast<size_t>(spec_.H), elems) ||
        !checked_mul_size(elems, collective_codec_bytes(spec_.codec), hidden_bytes)) {
        err = "CollectiveGroup::init: payload extent overflow";
        return false;
    }
    max_elems_ = elems;
    max_payload_bytes_ = std::max(hidden_bytes, spec_.max_broadcast_bytes);
    if (max_payload_bytes_ == 0) {
        err = "CollectiveGroup::init: zero max payload bytes";
        return false;
    }

    // Check same_backend & P2P eligibility across all ordered pairs.
    bool any_integrated = false;
    bool all_same_backend = true;
    for (int i = 0; i < world_size_; ++i) {
        if (device_is_integrated_safe(devices_[(size_t) i])) any_integrated = true;
        for (int j = 0; j < world_size_; ++j) {
            if (i == j) continue;
            if (!gpu::same_backend(devices_[(size_t) i], devices_[(size_t) j])) all_same_backend = false;
        }
    }

    auto try_enable_all_p2p = [&]() -> bool {
        if (has_dup_devices || !p2p_allowed() || any_integrated || !all_same_backend) return false;
        for (int i = 0; i < world_size_; ++i) {
            for (int j = 0; j < world_size_; ++j) {
                if (i == j) continue;
                if (!gpu::peer_access(devices_[(size_t) i], devices_[(size_t) j])) return false;
            }
        }
        std::vector<std::pair<int, int>> opened;
        for (int i = 0; i < world_size_; ++i) {
            for (int j = 0; j < world_size_; ++j) {
                if (i == j) continue;
                if (!gpu::enable_peer_access(devices_[(size_t) i], devices_[(size_t) j])) {
                    for (auto it = opened.rbegin(); it != opened.rend(); ++it) {
                        (void) gpu::disable_peer_access(it->first, it->second);
                    }
                    return false;
                }
                opened.emplace_back(devices_[(size_t) i], devices_[(size_t) j]);
            }
        }
        // Verify bit-exact bidirectional copy across all ordered pairs on a small probe buffer.
        const size_t test_b = 65536u;
        std::vector<void*> bufs((size_t) world_size_, nullptr);
        std::vector<gpu::Stream> qs((size_t) world_size_, nullptr);
        bool ok = true;
        for (int r = 0; r < world_size_ && ok; ++r) {
            const OnDevice on(devices_[(size_t) r]);
            bufs[(size_t) r] = gpu::alloc_device(test_b);
            qs[(size_t) r] = gpu::stream_create();
            if (!bufs[(size_t) r] || !qs[(size_t) r]) ok = false;
        }
        std::vector<uint32_t> pat(test_b / 4u), chk(test_b / 4u);
        for (size_t k = 0; k < pat.size(); ++k) pat[k] = static_cast<uint32_t>(k * 2654435761u ^ 0xa5a55a5au);
        for (int i = 0; i < world_size_ && ok; ++i) {
            for (int j = 0; j < world_size_ && ok; ++j) {
                if (i == j) continue;
                {
                    const OnDevice on(devices_[(size_t) i]);
                    ok = gpu::copy_async(bufs[(size_t) i], pat.data(), test_b, qs[(size_t) i]) &&
                         gpu::stream_sync(qs[(size_t) i]);
                }
                if (ok) {
                    const OnDevice on(devices_[(size_t) j]);
                    ok = gpu::memset_async(bufs[(size_t) j], 0, test_b, qs[(size_t) j]) &&
                         gpu::stream_sync(qs[(size_t) j]);
                }
                if (ok) {
                    const OnDevice on(devices_[(size_t) i]);
                    ok = gpu::copy_peer_async(bufs[(size_t) j], devices_[(size_t) j], bufs[(size_t) i],
                                              devices_[(size_t) i], test_b, qs[(size_t) i]) &&
                         gpu::stream_sync(qs[(size_t) i]);
                }
                if (ok) {
                    const OnDevice on(devices_[(size_t) j]);
                    ok = gpu::copy_async(chk.data(), bufs[(size_t) j], test_b, qs[(size_t) j]) &&
                         gpu::stream_sync(qs[(size_t) j]) && std::memcmp(chk.data(), pat.data(), test_b) == 0;
                }
            }
        }
        for (int r = 0; r < world_size_; ++r) {
            const OnDevice on(devices_[(size_t) r]);
            if (qs[(size_t) r]) {
                (void) gpu::stream_sync(qs[(size_t) r]);
                gpu::stream_destroy(qs[(size_t) r]);
            }
            if (bufs[(size_t) r]) gpu::free(bufs[(size_t) r]);
        }
        if (!ok) {
            for (auto it = opened.rbegin(); it != opened.rend(); ++it) {
                (void) gpu::disable_peer_access(it->first, it->second);
            }
            return false;
        }
        enabled_peer_pairs_ = std::move(opened);
        return true;
    };

    if (spec_.transport == CollectiveTransport::P2pKernelDirect) {
        // v2 §4.1 item 3 (B07): P2pKernelDirect requires explicit opt-in & proven cross-context read visibility.
        // Without runtime evidence, fall back cleanly to P2pCopyReduce when P2P is available.
        if (try_enable_all_p2p()) {
            active_transport_ = CollectiveTransport::P2pCopyReduce;
        } else {
            err = "CollectiveGroup::init: P2pKernelDirect/P2pCopyReduce unavailable on selected devices";
            return false;
        }
    } else if (spec_.transport == CollectiveTransport::P2pCopyReduce) {
        if (!try_enable_all_p2p()) {
            err = "CollectiveGroup::init: P2pCopyReduce requested but P2P verification failed";
            return false;
        }
        active_transport_ = CollectiveTransport::P2pCopyReduce;
    } else if (has_dup_devices || spec_.transport == CollectiveTransport::DualStagingHostReduce) {
        // Explicit same-device verification mode or forced DualStaging: independent host staging per rank.
        active_transport_ = CollectiveTransport::DualStagingHostReduce;
    } else if (spec_.transport == CollectiveTransport::SharedPinnedHostReduce) {
        active_transport_ =
            (shared_pinned_on() && !any_integrated) ? CollectiveTransport::SharedPinnedHostReduce
                                                    : CollectiveTransport::DualStagingHostReduce;
    } else {
        // Auto: prefer P2pCopyReduce when all-pair P2P passes bit-exact check; else SharedPinned -> DualStaging.
        if (try_enable_all_p2p()) {
            active_transport_ = CollectiveTransport::P2pCopyReduce;
        } else if (shared_pinned_on() && !any_integrated) {
            active_transport_ = CollectiveTransport::SharedPinnedHostReduce;
        } else {
            active_transport_ = CollectiveTransport::DualStagingHostReduce;
        }
    }
    return true;
}

bool CollectiveGroup::alloc_plane_resources(int p, std::string& err) {
    Plane& pl = planes_[(size_t) p];
    pl.in_use = false;
    pl.executed = false;
    pl.ready = false;
    pl.submitted_mask = 0;
    pl.leg_stage = 0;

    // Create coordinator-owned events on each owning device.
    for (int r = 0; r < world_size_; ++r) {
        const OnDevice on(devices_[(size_t) r]);
        if (!gpu::event_create(&pl.ev_leg1[(size_t) r]) || !gpu::event_create(&pl.ev_leg2[(size_t) r]) ||
            !gpu::event_create(&pl.ev_leg3[(size_t) r])) {
            err = "CollectiveGroup::init: event_create failed on rank " + std::to_string(r);
            return false;
        }
    }

    // Always keep host staging available for raw Broadcast / CommitVote (and HostReduce when active).
    size_t shared_total = 0;
    if (!checked_mul_size(static_cast<size_t>(world_size_) + 1u, max_payload_bytes_, shared_total)) {
        err = "CollectiveGroup::init: host staging size overflow";
        return false;
    }
    bool want_shared = (active_transport_ == CollectiveTransport::SharedPinnedHostReduce) ||
                       (active_transport_ == CollectiveTransport::P2pCopyReduce && shared_pinned_on());
    if (want_shared) {
        std::vector<int> dev_vec(devices_.begin(), devices_.begin() + world_size_);
        std::string sp_err;
        if (!pl.shared_buf.alloc(shared_total, dev_vec, sp_err)) {
            if (active_transport_ == CollectiveTransport::SharedPinnedHostReduce) {
                active_transport_ = CollectiveTransport::DualStagingHostReduce;
            }
        }
    }
    if (pl.shared_buf.data() == nullptr) {
        for (int r = 0; r < world_size_; ++r) {
            const OnDevice on(devices_[(size_t) r]);
            pl.host_tx[(size_t) r] = gpu::alloc_host(max_payload_bytes_);
            pl.host_rx[(size_t) r] = gpu::alloc_host(max_payload_bytes_);
            if (!pl.host_tx[(size_t) r] || !pl.host_rx[(size_t) r]) {
                err = "CollectiveGroup::init: DualStaging host alloc failed on rank " + std::to_string(r);
                return false;
            }
        }
    }
    pl.host_accum.resize(max_elems_, 0.0f);

    // Allocate per-rank low-precision device wire surfaces when using BF16/FP16 wire over FP32 caller buffers.
    size_t wire_bytes = 0;
    if (!checked_mul_size(std::max<size_t>(1u, max_elems_), size_t{2}, wire_bytes)) {
        err = "CollectiveGroup::init: wire buffer byte overflow";
        return false;
    }
    for (int r = 0; r < world_size_; ++r) {
        const OnDevice on(devices_[(size_t) r]);
        pl.wire_tx[(size_t) r] = gpu::alloc_device(wire_bytes);
        pl.wire_rx[(size_t) r] = gpu::alloc_device(wire_bytes);
        if (!pl.wire_tx[(size_t) r] || !pl.wire_rx[(size_t) r]) {
            err = "CollectiveGroup::init: wire pack/unpack buffer alloc failed on rank " + std::to_string(r);
            return false;
        }
    }

    if (active_transport_ == CollectiveTransport::P2pCopyReduce) {
        const size_t elem_b = collective_codec_bytes(spec_.codec);
        for (int owner = 0; owner < world_size_; ++owner) {
            const size_t b0 = owner_slice_begin(max_elems_, owner, world_size_);
            const size_t b1 = owner_slice_begin(max_elems_, owner + 1, world_size_);
            size_t slice_bytes = 0;
            if (!checked_mul_size(std::max<size_t>(1u, b1 - b0), elem_b, slice_bytes)) {
                err = "CollectiveGroup::init: P2P slice byte overflow";
                return false;
            }
            const OnDevice on(devices_[(size_t) owner]);
            for (int src = 0; src < world_size_; ++src) {
                pl.p2p_rx[(size_t) owner][(size_t) src] = gpu::alloc_device(slice_bytes);
                if (!pl.p2p_rx[(size_t) owner][(size_t) src]) {
                    err = "CollectiveGroup::init: P2P rx buffer alloc failed on rank " + std::to_string(owner);
                    return false;
                }
            }
            pl.p2p_out[(size_t) owner] = gpu::alloc_device(slice_bytes);
            if (!pl.p2p_out[(size_t) owner]) {
                err = "CollectiveGroup::init: P2P out buffer alloc failed on rank " + std::to_string(owner);
                return false;
            }
        }
    }
    return true;
}

bool CollectiveGroup::init(const GroupSpec& spec, std::string& err) {
    if (initialized_) {
        std::string close_err;
        if (!close_checked(close_err)) {
            err = "CollectiveGroup::init: prior close failed: " + close_err;
            return false;
        }
    }
    aborted_.store(false, std::memory_order_release);
    quarantined_.store(false, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(abort_mu_);
        abort_reason_.clear();
    }
    spec_ = spec;
    if (spec_.watchdog_ms <= 0) spec_.watchdog_ms = 5000;
    next_seq_ = 1;

    if (!validate_devices_and_probe(err)) return false;

    for (int p = 0; p < kPlanes; ++p) {
        if (!alloc_plane_resources(p, err)) {
            close();
            return false;
        }
    }

    initialized_ = true;
    std::string devs_s;
    for (int r = 0; r < world_size_; ++r) {
        if (r > 0) devs_s += ',';
        devs_s += std::to_string(devices_[(size_t) r]);
    }
    std::fprintf(stderr,
                 "xestrata collective: world=%d devs=[%s] transport=%s codec=%s max_rows=%lld H=%lld "
                 "max_payload=%zu epoch=%llu watchdog_ms=%lld\n",
                 world_size_, devs_s.c_str(), collective_transport_name(active_transport_),
                 collective_codec_name(spec_.codec), (long long) spec_.max_rows, (long long) spec_.H,
                 max_payload_bytes_, (unsigned long long) spec_.epoch, (long long) spec_.watchdog_ms);
    return true;
}

bool CollectiveGroup::close_checked(std::string& err) {
    if (!initialized_ && enabled_peer_pairs_.empty()) return true;
    // v2 §4.1 item 6 (B08): NEVER call blocking sync/free/disable on aborted/quarantined contexts.
    if (quarantined()) {
        err = "CollectiveGroup::close_checked: resources quarantined after abort (" + abort_reason() + ")";
        initialized_ = false;
        return false;
    }

    bool all_ok = true;
    auto note_err = [&](const std::string& m) {
        all_ok = false;
        if (err.empty()) err = m;
    };

    for (int p = 0; p < kPlanes; ++p) {
        Plane& pl = planes_[(size_t) p];
        for (int r = 0; r < world_size_; ++r) {
            const OnDevice on(devices_[(size_t) r]);
            auto sync_and_destroy = [&](gpu::Event*& ev, bool& armed) {
                if (armed && ev != nullptr && gpu::event_recorded(ev)) {
                    if (!gpu::event_sync(ev)) note_err(std::string("CollectiveGroup::close event_sync: ") + gpu::last_error());
                }
                armed = false;
                if (ev != nullptr) {
                    gpu::event_destroy(ev);
                    ev = nullptr;
                }
            };
            sync_and_destroy(pl.ev_leg1[(size_t) r], pl.ev_leg1_armed[(size_t) r]);
            sync_and_destroy(pl.ev_leg2[(size_t) r], pl.ev_leg2_armed[(size_t) r]);
            sync_and_destroy(pl.ev_leg3[(size_t) r], pl.ev_leg3_armed[(size_t) r]);
            if (pl.reader_ev_armed[(size_t) r] && pl.reader_ev[(size_t) r] != nullptr &&
                gpu::event_recorded(pl.reader_ev[(size_t) r])) {
                if (!gpu::event_sync(pl.reader_ev[(size_t) r])) {
                    note_err(std::string("CollectiveGroup::close reader event_sync: ") + gpu::last_error());
                }
            }
            pl.reader_ev_armed[(size_t) r] = false;
            pl.reader_ev[(size_t) r] = nullptr;
        }
    }

    if (all_ok) {
        for (int p = 0; p < kPlanes; ++p) {
            Plane& pl = planes_[(size_t) p];
            std::string sp_err;
            if (!pl.shared_buf.release_checked(sp_err)) note_err("CollectiveGroup::close: " + sp_err);
            for (int r = 0; r < world_size_; ++r) {
                const OnDevice on(devices_[(size_t) r]);
                if (pl.host_tx[(size_t) r]) { gpu::free(pl.host_tx[(size_t) r]); pl.host_tx[(size_t) r] = nullptr; }
                if (pl.host_rx[(size_t) r]) { gpu::free(pl.host_rx[(size_t) r]); pl.host_rx[(size_t) r] = nullptr; }
                if (pl.wire_tx[(size_t) r]) { gpu::free(pl.wire_tx[(size_t) r]); pl.wire_tx[(size_t) r] = nullptr; }
                if (pl.wire_rx[(size_t) r]) { gpu::free(pl.wire_rx[(size_t) r]); pl.wire_rx[(size_t) r] = nullptr; }
                if (pl.p2p_out[(size_t) r]) { gpu::free(pl.p2p_out[(size_t) r]); pl.p2p_out[(size_t) r] = nullptr; }
                for (int s = 0; s < world_size_; ++s) {
                    if (pl.p2p_rx[(size_t) r][(size_t) s]) {
                        gpu::free(pl.p2p_rx[(size_t) r][(size_t) s]);
                        pl.p2p_rx[(size_t) r][(size_t) s] = nullptr;
                    }
                }
            }
            pl.host_accum.clear();
            pl.in_use = false;
            pl.ready = false;
            pl.executed = false;
            pl.submitted_mask = 0;
            pl.leg_stage = 0;
        }
        for (auto it = enabled_peer_pairs_.rbegin(); it != enabled_peer_pairs_.rend(); ++it) {
            if (!gpu::disable_peer_access(it->first, it->second)) {
                note_err("CollectiveGroup::close: disable_peer_access failed: " + std::string(gpu::last_error()));
            }
        }
        enabled_peer_pairs_.clear();
    } else {
        quarantined_.store(true, std::memory_order_release);
    }
    initialized_ = false;
    return all_ok;
}

void CollectiveGroup::close() {
    std::string ignore;
    (void) close_checked(ignore);
}

bool CollectiveGroup::try_retire_plane(Plane& pl, std::string& err) {
    if (!pl.in_use || !pl.ready) return true;
    for (int r = 0; r < world_size_; ++r) {
        if (!pl.reader_acked[(size_t) r]) return true;
        if (pl.reader_ev_armed[(size_t) r] && pl.reader_ev[(size_t) r] != nullptr) {
            const OnDevice on(devices_[(size_t) r]);
            const gpu::Status st = gpu::event_status(pl.reader_ev[(size_t) r]);
            if (st == gpu::Status::Pending) return true;
            if (st == gpu::Status::Failed) {
                err = "CollectiveGroup: reader completion event failed on rank " + std::to_string(r);
                abort(err);
                return false;
            }
            pl.reader_ev_armed[(size_t) r] = false;
        }
    }
    // All N ranks acknowledged and completed downstream reads -> plane is now genuinely Free (B09).
    pl.in_use = false;
    pl.executed = false;
    pl.ready = false;
    pl.submitted_mask = 0;
    pl.leg_stage = 0;
    pl.reader_acked.fill(false);
    pl.reader_ev.fill(nullptr);
    pl.reader_ev_armed.fill(false);
    return true;
}

bool CollectiveGroup::wait_plane_events_with_watchdog(std::array<gpu::Event*, kMaxRanks>& evs,
                                                      std::array<bool, kMaxRanks>& armed,
                                                      std::chrono::steady_clock::time_point deadline,
                                                      std::string& err) {
    int spin_iters = 0;
    while (true) {
        if (aborted()) {
            err = "CollectiveGroup: aborted (" + abort_reason() + ")";
            return false;
        }
        bool any_pending = false;
        for (int r = 0; r < world_size_; ++r) {
            if (!armed[(size_t) r]) continue;
            const OnDevice on(devices_[(size_t) r]);
            const gpu::Status st = gpu::event_status(evs[(size_t) r]);
            if (st == gpu::Status::Failed) {
                err = "CollectiveGroup: event_status failed on rank " + std::to_string(r) + ": " +
                      std::string(gpu::last_error());
                abort(err);
                return false;
            }
            if (st == gpu::Status::Done) {
                armed[(size_t) r] = false;
            } else {
                any_pending = true;
            }
        }
        if (!any_pending) return true;
        if (std::chrono::steady_clock::now() > deadline) {
            err = "CollectiveGroup: watchdog deadline exceeded (" + std::to_string(spec_.watchdog_ms) + " ms)";
            abort(err);
            return false;
        }
        if (++spin_iters < 64) {
            std::this_thread::yield();
        } else {
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
    }
}

bool CollectiveGroup::run_host_reduce(Plane& pl, size_t elems, size_t bytes) {
    const bool use_shared = (pl.shared_buf.data() != nullptr);
    auto in_ptr = [&](int r) -> const uint8_t* {
        if (use_shared) return reinterpret_cast<const uint8_t*>(pl.shared_buf.data()) + static_cast<size_t>(r) * max_payload_bytes_;
        return static_cast<const uint8_t*>(pl.host_tx[(size_t) r]);
    };
    uint8_t* out_shared = use_shared
        ? (reinterpret_cast<uint8_t*>(pl.shared_buf.data()) + static_cast<size_t>(world_size_) * max_payload_bytes_)
        : nullptr;

    if (pl.key.kind == CollectiveOpKind::Broadcast) {
        const uint8_t* src_b = in_ptr(pl.key.root_rank);
        if (use_shared) {
            std::memcpy(out_shared, src_b, bytes);
        } else {
            for (int r = 0; r < world_size_; ++r) std::memcpy(pl.host_rx[(size_t) r], src_b, bytes);
        }
        return true;
    }

    // Strict fixed-order r = 0..N-1 FP32 accumulation (B09).
    if (pl.key.dtype == CollectiveCodec::Fp32) {
        float* dst = use_shared ? reinterpret_cast<float*>(out_shared) : pl.host_accum.data();
        const float* r0 = reinterpret_cast<const float*>(in_ptr(0));
        const float* r1 = reinterpret_cast<const float*>(in_ptr(1));
        if (world_size_ == 2) {
            for (size_t i = 0; i < elems; ++i) dst[i] = r0[i] + r1[i];
        } else {
            const float* r2 = reinterpret_cast<const float*>(in_ptr(2));
            const float* r3 = reinterpret_cast<const float*>(in_ptr(3));
            for (size_t i = 0; i < elems; ++i) {
                float acc = r0[i] + r1[i];
                acc += r2[i];
                acc += r3[i];
                dst[i] = acc;
            }
        }
        if (!use_shared) {
            for (int r = 0; r < world_size_; ++r) std::memcpy(pl.host_rx[(size_t) r], dst, bytes);
        }
        return true;
    }

    if (pl.key.dtype == CollectiveCodec::Bf16) {
        uint16_t* dst = use_shared ? reinterpret_cast<uint16_t*>(out_shared) : static_cast<uint16_t*>(pl.host_rx[0]);
        const uint16_t* r0 = reinterpret_cast<const uint16_t*>(in_ptr(0));
        const uint16_t* r1 = reinterpret_cast<const uint16_t*>(in_ptr(1));
        if (world_size_ == 2) {
            for (size_t i = 0; i < elems; ++i) dst[i] = f32_to_bf16(bf16_to_f32(r0[i]) + bf16_to_f32(r1[i]));
        } else {
            const uint16_t* r2 = reinterpret_cast<const uint16_t*>(in_ptr(2));
            const uint16_t* r3 = reinterpret_cast<const uint16_t*>(in_ptr(3));
            for (size_t i = 0; i < elems; ++i) {
                float acc = bf16_to_f32(r0[i]) + bf16_to_f32(r1[i]);
                acc += bf16_to_f32(r2[i]);
                acc += bf16_to_f32(r3[i]);
                dst[i] = f32_to_bf16(acc);
            }
        }
        if (!use_shared) {
            for (int r = 1; r < world_size_; ++r) std::memcpy(pl.host_rx[(size_t) r], dst, bytes);
        }
        return true;
    }

    // FP16 wire payload with FP32 fixed-order accumulation.
    uint16_t* dst = use_shared ? reinterpret_cast<uint16_t*>(out_shared) : static_cast<uint16_t*>(pl.host_rx[0]);
    const uint16_t* r0 = reinterpret_cast<const uint16_t*>(in_ptr(0));
    const uint16_t* r1 = reinterpret_cast<const uint16_t*>(in_ptr(1));
    if (world_size_ == 2) {
        for (size_t i = 0; i < elems; ++i) dst[i] = f32_to_fp16(fp16_to_f32(r0[i]) + fp16_to_f32(r1[i]));
    } else {
        const uint16_t* r2 = reinterpret_cast<const uint16_t*>(in_ptr(2));
        const uint16_t* r3 = reinterpret_cast<const uint16_t*>(in_ptr(3));
        for (size_t i = 0; i < elems; ++i) {
            float acc = fp16_to_f32(r0[i]) + fp16_to_f32(r1[i]);
            acc += fp16_to_f32(r2[i]);
            acc += fp16_to_f32(r3[i]);
            dst[i] = f32_to_fp16(acc);
        }
    }
    if (!use_shared) {
        for (int r = 1; r < world_size_; ++r) std::memcpy(pl.host_rx[(size_t) r], dst, bytes);
    }
    return true;
}

bool CollectiveGroup::run_p2p_copy_reduce_leg1(Plane& pl, size_t elems, std::string& err) {
    const size_t elem_b = collective_codec_bytes(pl.key.dtype);
    const bool packed = (pl.key.dtype != CollectiveCodec::Fp32);
    for (int s = 0; s < world_size_; ++s) {
        const OnDevice on(devices_[(size_t) s]);
        if (packed) {
            launch_pack_f32_to_wire(devices_[(size_t) s], pl.streams[(size_t) s], pl.key.dtype,
                                    static_cast<const float*>(pl.srcs[(size_t) s]), pl.wire_tx[(size_t) s], elems);
        }
        const auto* src_b = static_cast<const uint8_t*>(packed ? pl.wire_tx[(size_t) s] : pl.srcs[(size_t) s]);
        for (int owner = 0; owner < world_size_; ++owner) {
            const size_t b0 = owner_slice_begin(elems, owner, world_size_);
            const size_t b1 = owner_slice_begin(elems, owner + 1, world_size_);
            if (b1 <= b0) continue;
            const size_t off_b = b0 * elem_b;
            const size_t nb = (b1 - b0) * elem_b;
            void* rx = pl.p2p_rx[(size_t) owner][(size_t) s];
            const bool ok = (s == owner)
                                ? gpu::copy_async(rx, src_b + off_b, nb, pl.streams[(size_t) s], "tp scatter local")
                                : gpu::copy_peer_async(rx, devices_[(size_t) owner], src_b + off_b,
                                                       devices_[(size_t) s], nb, pl.streams[(size_t) s],
                                                       "tp scatter peer");
            if (!ok) {
                err = "CollectiveGroup::P2pCopyReduce scatter failed on rank " + std::to_string(s) + ": " +
                      std::string(gpu::last_error());
                abort(err);
                return false;
            }
        }
        if (!gpu::event_record(pl.ev_leg1[(size_t) s], pl.streams[(size_t) s])) {
            err = "CollectiveGroup::P2pCopyReduce leg1 event_record failed on rank " + std::to_string(s);
            abort(err);
            return false;
        }
        pl.ev_leg1_armed[(size_t) s] = true;
    }
    return true;
}

bool CollectiveGroup::run_p2p_copy_reduce_leg2(Plane& pl, size_t elems, std::string& err) {
    for (int owner = 0; owner < world_size_; ++owner) {
        const size_t b0 = owner_slice_begin(elems, owner, world_size_);
        const size_t b1 = owner_slice_begin(elems, owner + 1, world_size_);
        const size_t cnt = b1 - b0;
        if (cnt > 0) {
            std::array<const void*, kMaxRanks> local_in{};
            for (int s = 0; s < world_size_; ++s) local_in[(size_t) s] = pl.p2p_rx[(size_t) owner][(size_t) s];
            launch_local_reduce_kernel(devices_[(size_t) owner], pl.streams[(size_t) owner], world_size_,
                                       pl.key.dtype, local_in, pl.p2p_out[(size_t) owner], cnt);
        }
        const OnDevice on(devices_[(size_t) owner]);
        if (!gpu::event_record(pl.ev_leg2[(size_t) owner], pl.streams[(size_t) owner])) {
            err = "CollectiveGroup::P2pCopyReduce leg2 event_record failed on rank " + std::to_string(owner);
            abort(err);
            return false;
        }
        pl.ev_leg2_armed[(size_t) owner] = true;
    }
    return true;
}

bool CollectiveGroup::run_p2p_copy_reduce_leg3(Plane& pl, size_t elems, std::string& err) {
    const size_t elem_b = collective_codec_bytes(pl.key.dtype);
    const bool packed = (pl.key.dtype != CollectiveCodec::Fp32);
    for (int owner = 0; owner < world_size_; ++owner) {
        const size_t b0 = owner_slice_begin(elems, owner, world_size_);
        const size_t b1 = owner_slice_begin(elems, owner + 1, world_size_);
        const size_t nb = (b1 - b0) * elem_b;
        const size_t off_b = b0 * elem_b;
        const OnDevice on(devices_[(size_t) owner]);
        if (nb > 0) {
            for (int dst = 0; dst < world_size_; ++dst) {
                uint8_t* dst_b = static_cast<uint8_t*>(packed ? pl.wire_rx[(size_t) dst] : pl.dsts[(size_t) dst]) + off_b;
                const bool ok =
                    (owner == dst)
                        ? gpu::copy_async(dst_b, pl.p2p_out[(size_t) owner], nb, pl.streams[(size_t) owner],
                                          "tp gather local")
                        : gpu::copy_peer_async(dst_b, devices_[(size_t) dst], pl.p2p_out[(size_t) owner],
                                               devices_[(size_t) owner], nb, pl.streams[(size_t) owner],
                                               "tp gather peer");
                if (!ok) {
                    err = "CollectiveGroup::P2pCopyReduce gather failed on owner " + std::to_string(owner) + ": " +
                          std::string(gpu::last_error());
                    abort(err);
                    return false;
                }
            }
        }
        if (!gpu::event_record(pl.ev_leg3[(size_t) owner], pl.streams[(size_t) owner])) {
            err = "CollectiveGroup::P2pCopyReduce leg3 event_record failed on owner " + std::to_string(owner);
            abort(err);
            return false;
        }
        pl.ev_leg3_armed[(size_t) owner] = true;
    }
    return true;
}

bool CollectiveGroup::submit(int rank, const OpKey& key, const void* src, void* dst, gpu::Stream stream,
                             gpu::Event* producer_done, std::string& err) {
    if (!initialized_) {
        err = "CollectiveGroup::submit: group not initialized";
        return false;
    }
    if (aborted()) {
        err = "CollectiveGroup::submit: group aborted (" + abort_reason() + ")";
        return false;
    }
    if (rank < 0 || rank >= world_size_) {
        err = "CollectiveGroup::submit: invalid rank " + std::to_string(rank);
        abort(err);
        return false;
    }
    if (key.epoch != spec_.epoch || key.rows < 0 || key.cols < 0) {
        err = "CollectiveGroup::submit: invalid key epoch or dimensions";
        abort(err);
        return false;
    }
    size_t elems = 0, bytes = 0;
    if (!checked_mul_size(static_cast<size_t>(key.rows), static_cast<size_t>(key.cols), elems) ||
        !checked_mul_size(elems, collective_codec_bytes(key.dtype), bytes) || bytes > max_payload_bytes_) {
        err = "CollectiveGroup::submit: payload exceeds group max_payload_bytes";
        abort(err);
        return false;
    }

    for (int p = 0; p < kPlanes; ++p) {
        if (!try_retire_plane(planes_[(size_t) p], err)) return false;
    }

    // Locate existing plane for this OpKey or reserve a Free plane (never overwriting an unretired plane!).
    Plane* target = nullptr;
    for (int p = 0; p < kPlanes; ++p) {
        Plane& pl = planes_[(size_t) p];
        if (pl.in_use && pl.key.seq == key.seq) {
            if (pl.key != key) {
                err = "CollectiveGroup::submit: mismatched OpKey across ranks for seq=" + std::to_string(key.seq);
                abort(err);
                return false;
            }
            target = &pl;
            break;
        }
    }
    if (target == nullptr) {
        for (int p = 0; p < kPlanes; ++p) {
            if (!planes_[(size_t) p].in_use) {
                target = &planes_[(size_t) p];
                break;
            }
        }
    }
    if (target == nullptr) {
        err = "CollectiveGroup::submit: both planes occupied awaiting reader credits (B09)";
        return false;
    }
    if (!target->in_use) {
        target->in_use = true;
        target->executed = false;
        target->ready = false;
        target->key = key;
        target->submitted_mask = 0;
        target->leg_stage = 0;
        target->reader_acked.fill(false);
        target->reader_ev.fill(nullptr);
        target->reader_ev_armed.fill(false);
        target->start_tp = std::chrono::steady_clock::now();
    }
    const int bit = 1 << rank;
    if ((target->submitted_mask & bit) != 0) {
        err = "CollectiveGroup::submit: duplicate submission by rank " + std::to_string(rank) +
              " for seq=" + std::to_string(key.seq);
        abort(err);
        return false;
    }
    target->submitted_mask |= bit;
    target->srcs[(size_t) rank] = src;
    target->dsts[(size_t) rank] = dst;
    target->streams[(size_t) rank] = stream;
    target->producer_ev[(size_t) rank] = producer_done;

    const int full_mask = (1 << world_size_) - 1;
    if (target->submitted_mask == full_mask) {
        target->leg_stage = 1;
        return advance_plane(*target, err);
    }
    return true;
}

bool CollectiveGroup::advance_plane(Plane& pl, std::string& err) {
    if (aborted()) {
        err = "CollectiveGroup::advance_plane: aborted (" + abort_reason() + ")";
        return false;
    }
    if (pl.ready) return true;
    const auto now = std::chrono::steady_clock::now();
    if (now - pl.start_tp > std::chrono::milliseconds(spec_.watchdog_ms)) {
        err = "CollectiveGroup: watchdog deadline exceeded (" + std::to_string(spec_.watchdog_ms) + " ms)";
        abort(err);
        return false;
    }

    size_t elems = 0, bytes = 0;
    if (!checked_mul_size(static_cast<size_t>(pl.key.rows), static_cast<size_t>(pl.key.cols), elems) ||
        !checked_mul_size(elems, collective_codec_bytes(pl.key.dtype), bytes)) {
        err = "CollectiveGroup::advance_plane: extent overflow";
        abort(err);
        return false;
    }
    if (elems == 0) {
        pl.leg_stage = 6;
        pl.executed = true;
        pl.ready = true;
        return true;
    }

    auto poll_armed = [&](std::array<gpu::Event*, kMaxRanks>& evs, std::array<bool, kMaxRanks>& armed,
                          bool& all_done) -> bool {
        all_done = true;
        for (int r = 0; r < world_size_; ++r) {
            if (!armed[(size_t) r]) continue;
            const OnDevice on(devices_[(size_t) r]);
            const gpu::Status st = gpu::event_status(evs[(size_t) r]);
            if (st == gpu::Status::Failed) {
                err = "CollectiveGroup: event_status failed on rank " + std::to_string(r) + ": " +
                      std::string(gpu::last_error());
                abort(err);
                return false;
            }
            if (st == gpu::Status::Done) {
                armed[(size_t) r] = false;
            } else {
                all_done = false;
            }
        }
        return true;
    };

    if (pl.leg_stage == 1) {
        for (int r = 0; r < world_size_; ++r) {
            if (pl.producer_ev[(size_t) r] == nullptr) continue;
            const OnDevice on(devices_[(size_t) r]);
            const gpu::Status st = gpu::event_status(pl.producer_ev[(size_t) r]);
            if (st == gpu::Status::Failed) {
                err = "CollectiveGroup: producer_done failed on rank " + std::to_string(r);
                abort(err);
                return false;
            }
            if (st == gpu::Status::Pending) return true;
        }
        // All producers done -> launch leg 1.
        if (active_transport_ == CollectiveTransport::P2pCopyReduce &&
            pl.key.kind == CollectiveOpKind::AllReduceSum && pl.key.dtype == spec_.codec) {
            if (!run_p2p_copy_reduce_leg1(pl, elems, err)) return false;
            pl.leg_stage = 2;
        } else {
            const bool use_shared = (pl.shared_buf.data() != nullptr);
            const bool packed = (pl.key.kind == CollectiveOpKind::AllReduceSum && pl.key.dtype != CollectiveCodec::Fp32);
            for (int r = 0; r < world_size_; ++r) {
                if (pl.key.kind == CollectiveOpKind::Broadcast && r != pl.key.root_rank) continue;
                void* tx_dst = use_shared
                    ? (reinterpret_cast<uint8_t*>(pl.shared_buf.data()) + static_cast<size_t>(r) * max_payload_bytes_)
                    : pl.host_tx[(size_t) r];
                const OnDevice on(devices_[(size_t) r]);
                if (packed) {
                    launch_pack_f32_to_wire(devices_[(size_t) r], pl.streams[(size_t) r], pl.key.dtype,
                                            static_cast<const float*>(pl.srcs[(size_t) r]), pl.wire_tx[(size_t) r],
                                            elems);
                }
                const void* d_src_ptr = packed ? pl.wire_tx[(size_t) r] : pl.srcs[(size_t) r];
                if (!gpu::copy_async(tx_dst, d_src_ptr, bytes, pl.streams[(size_t) r], "tp d2h") ||
                    !gpu::event_record(pl.ev_leg1[(size_t) r], pl.streams[(size_t) r])) {
                    err = "CollectiveGroup: D2H failed on rank " + std::to_string(r) + ": " +
                          std::string(gpu::last_error());
                    abort(err);
                    return false;
                }
                pl.ev_leg1_armed[(size_t) r] = true;
            }
            pl.leg_stage = 2;
        }
    }

    if (pl.leg_stage == 2) {
        bool done = false;
        if (!poll_armed(pl.ev_leg1, pl.ev_leg1_armed, done)) return false;
        if (!done) return true;

        if (active_transport_ == CollectiveTransport::P2pCopyReduce &&
            pl.key.kind == CollectiveOpKind::AllReduceSum && pl.key.dtype == spec_.codec) {
            if (!run_p2p_copy_reduce_leg2(pl, elems, err)) return false;
            pl.leg_stage = 3;
        } else {
            run_host_reduce(pl, elems, bytes);
            const bool use_shared = (pl.shared_buf.data() != nullptr);
            const bool packed = (pl.key.kind == CollectiveOpKind::AllReduceSum && pl.key.dtype != CollectiveCodec::Fp32);
            const void* out_shared = use_shared
                ? (reinterpret_cast<const uint8_t*>(pl.shared_buf.data()) +
                   static_cast<size_t>(world_size_) * max_payload_bytes_)
                : nullptr;
            for (int r = 0; r < world_size_; ++r) {
                const void* h_src = use_shared ? out_shared : pl.host_rx[(size_t) r];
                void* d_dst_ptr = packed ? pl.wire_rx[(size_t) r] : pl.dsts[(size_t) r];
                const OnDevice on(devices_[(size_t) r]);
                if (!gpu::copy_async(d_dst_ptr, h_src, bytes, pl.streams[(size_t) r], "tp h2d")) {
                    err = "CollectiveGroup: H2D failed on rank " + std::to_string(r) + ": " +
                          std::string(gpu::last_error());
                    abort(err);
                    return false;
                }
                if (packed) {
                    launch_unpack_wire_to_f32(devices_[(size_t) r], pl.streams[(size_t) r], pl.key.dtype,
                                              pl.wire_rx[(size_t) r], static_cast<float*>(pl.dsts[(size_t) r]), elems);
                }
                if (!gpu::event_record(pl.ev_leg2[(size_t) r], pl.streams[(size_t) r])) {
                    err = "CollectiveGroup: H2D event_record failed on rank " + std::to_string(r) + ": " +
                          std::string(gpu::last_error());
                    abort(err);
                    return false;
                }
                pl.ev_leg2_armed[(size_t) r] = true;
            }
            pl.leg_stage = 3;
        }
    }

    if (pl.leg_stage == 3) {
        bool done = false;
        if (!poll_armed(pl.ev_leg2, pl.ev_leg2_armed, done)) return false;
        if (!done) return true;

        if (active_transport_ == CollectiveTransport::P2pCopyReduce &&
            pl.key.kind == CollectiveOpKind::AllReduceSum && pl.key.dtype == spec_.codec) {
            if (!run_p2p_copy_reduce_leg3(pl, elems, err)) return false;
            pl.leg_stage = 4;
        } else {
            pl.leg_stage = 6;
            pl.executed = true;
            pl.ready = true;
            return true;
        }
    }

    if (pl.leg_stage == 4) {
        bool done = false;
        if (!poll_armed(pl.ev_leg3, pl.ev_leg3_armed, done)) return false;
        if (!done) return true;
        if (pl.key.dtype != CollectiveCodec::Fp32) {
            for (int r = 0; r < world_size_; ++r) {
                const OnDevice on(devices_[(size_t) r]);
                launch_unpack_wire_to_f32(devices_[(size_t) r], pl.streams[(size_t) r], pl.key.dtype,
                                          pl.wire_rx[(size_t) r], static_cast<float*>(pl.dsts[(size_t) r]), elems);
                if (!gpu::event_record(pl.ev_leg2[(size_t) r], pl.streams[(size_t) r])) {
                    err = "CollectiveGroup: P2P unpack event_record failed on rank " + std::to_string(r);
                    abort(err);
                    return false;
                }
                pl.ev_leg2_armed[(size_t) r] = true;
            }
            pl.leg_stage = 5;
        } else {
            pl.leg_stage = 6;
            pl.executed = true;
            pl.ready = true;
            return true;
        }
    }

    if (pl.leg_stage == 5) {
        bool done = false;
        if (!poll_armed(pl.ev_leg2, pl.ev_leg2_armed, done)) return false;
        if (!done) return true;
        pl.leg_stage = 6;
        pl.executed = true;
        pl.ready = true;
    }
    return true;
}

bool CollectiveGroup::poll(const OpKey& key, CollectiveStatus& out_status, std::string& err) {
    out_status = CollectiveStatus::Error;
    if (!initialized_) {
        err = "CollectiveGroup::poll: group not initialized";
        return false;
    }
    if (aborted()) {
        err = "CollectiveGroup::poll: aborted (" + abort_reason() + ")";
        return false;
    }
    for (int p = 0; p < kPlanes; ++p) {
        Plane& pl = planes_[(size_t) p];
        if (!pl.in_use || pl.key.seq != key.seq) continue;
        if (pl.key != key) {
            err = "CollectiveGroup::poll: key mismatch";
            abort(err);
            return false;
        }
        const int full_mask = (1 << world_size_) - 1;
        if (pl.submitted_mask != full_mask) {
            if (std::chrono::steady_clock::now() - pl.start_tp > std::chrono::milliseconds(spec_.watchdog_ms)) {
                err = "CollectiveGroup::poll: timed out awaiting all ranks to submit";
                abort(err);
                return false;
            }
            out_status = CollectiveStatus::Pending;
            return true;
        }
        if (!advance_plane(pl, err)) return false;
        out_status = pl.ready ? CollectiveStatus::Ready : CollectiveStatus::Pending;
        return true;
    }
    err = "CollectiveGroup::poll: unknown op seq=" + std::to_string(key.seq);
    return false;
}

bool CollectiveGroup::ack_reader(int rank, const OpKey& key, gpu::Event* consumer_done, std::string& err) {
    if (!initialized_) return true;
    if (aborted()) {
        err = "CollectiveGroup::ack_reader: aborted (" + abort_reason() + ")";
        return false;
    }
    if (rank < 0 || rank >= world_size_) {
        err = "CollectiveGroup::ack_reader: invalid rank";
        return false;
    }
    for (int p = 0; p < kPlanes; ++p) {
        Plane& pl = planes_[(size_t) p];
        if (!pl.in_use || pl.key.seq != key.seq) continue;
        if (pl.key != key) {
            err = "CollectiveGroup::ack_reader: key mismatch";
            abort(err);
            return false;
        }
        pl.reader_acked[(size_t) rank] = true;
        pl.reader_ev[(size_t) rank] = consumer_done;
        pl.reader_ev_armed[(size_t) rank] = (consumer_done != nullptr);
        return try_retire_plane(pl, err);
    }
    return true;
}

bool CollectiveGroup::allreduce_sum_lockstep(const OpKey& key, const void* const* srcs, void* const* dsts,
                                             const gpu::Stream* streams, std::string& err) {
    if (!initialized_) {
        err = "CollectiveGroup::allreduce_sum_lockstep: group not initialized";
        return false;
    }
    if (aborted()) {
        err = "CollectiveGroup::allreduce_sum_lockstep: aborted (" + abort_reason() + ")";
        return false;
    }
    for (int r = 0; r < world_size_; ++r) {
        if (!submit(r, key, srcs[r], dsts[r], streams[r], nullptr, err)) return false;
    }
    int spin = 0;
    while (true) {
        CollectiveStatus st = CollectiveStatus::Error;
        if (!poll(key, st, err)) return false;
        if (st == CollectiveStatus::Ready) break;
        if (++spin < 64) std::this_thread::yield();
        else std::this_thread::sleep_for(std::chrono::microseconds(25));
    }
    // Single-thread lockstep caller consumes dst on the same rank streams next; mark reader credits retired once
    // H2D / gather has already landed on every rank (guaranteed by poll == Ready).
    for (int r = 0; r < world_size_; ++r) {
        if (!ack_reader(r, key, nullptr, err)) return false;
    }
    return true;
}

bool CollectiveGroup::broadcast_bytes_lockstep(const OpKey& key, const void* root_src_host_or_dev,
                                               bool root_on_device, void* const* rank_dsts_host_or_dev,
                                               bool dsts_on_device, size_t nbytes, const gpu::Stream* streams,
                                               std::string& err) {
    if (!initialized_) {
        err = "CollectiveGroup::broadcast_bytes_lockstep: group not initialized";
        return false;
    }
    if (aborted()) {
        err = "CollectiveGroup::broadcast_bytes_lockstep: aborted (" + abort_reason() + ")";
        return false;
    }
    if (key.root_rank < 0 || key.root_rank >= world_size_) {
        err = "CollectiveGroup::broadcast_bytes_lockstep: invalid root_rank";
        abort(err);
        return false;
    }
    if (nbytes == 0) return true;
    if (nbytes > max_payload_bytes_) {
        err = "CollectiveGroup::broadcast_bytes_lockstep: payload (" + std::to_string(nbytes) +
              " B) exceeds max_payload_bytes (" + std::to_string(max_payload_bytes_) + " B)";
        abort(err);
        return false;
    }

    Plane& pl = planes_[0];
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(spec_.watchdog_ms);
    const bool use_shared = (pl.shared_buf.data() != nullptr);
    uint8_t* stage_root = use_shared
        ? reinterpret_cast<uint8_t*>(pl.shared_buf.data())
        : static_cast<uint8_t*>(pl.host_tx[(size_t) key.root_rank]);

    if (root_on_device) {
        const OnDevice on(devices_[(size_t) key.root_rank]);
        if (!gpu::copy_async(stage_root, root_src_host_or_dev, nbytes, streams[key.root_rank], "tp bcast d2h") ||
            !gpu::event_record(pl.ev_leg1[(size_t) key.root_rank], streams[key.root_rank])) {
            err = "CollectiveGroup::broadcast_bytes_lockstep: root D2H failed: " + std::string(gpu::last_error());
            abort(err);
            return false;
        }
        pl.ev_leg1_armed.fill(false);
        pl.ev_leg1_armed[(size_t) key.root_rank] = true;
        if (!wait_plane_events_with_watchdog(pl.ev_leg1, pl.ev_leg1_armed, deadline, err)) return false;
    } else {
        std::memcpy(stage_root, root_src_host_or_dev, nbytes);
    }

    if (!dsts_on_device) {
        for (int r = 0; r < world_size_; ++r) {
            if (rank_dsts_host_or_dev[r] != nullptr) {
                std::memcpy(rank_dsts_host_or_dev[r], stage_root, nbytes);
            }
        }
        return true;
    }

    pl.ev_leg2_armed.fill(false);
    for (int r = 0; r < world_size_; ++r) {
        if (rank_dsts_host_or_dev[r] == nullptr) continue;
        const void* h_src = stage_root;
        if (!use_shared) {
            std::memcpy(pl.host_rx[(size_t) r], stage_root, nbytes);
            h_src = pl.host_rx[(size_t) r];
        }
        const OnDevice on(devices_[(size_t) r]);
        if (!gpu::copy_async(rank_dsts_host_or_dev[r], h_src, nbytes, streams[r], "tp bcast h2d") ||
            !gpu::event_record(pl.ev_leg2[(size_t) r], streams[r])) {
            err = "CollectiveGroup::broadcast_bytes_lockstep: H2D failed on rank " + std::to_string(r) + ": " +
                  std::string(gpu::last_error());
            abort(err);
            return false;
        }
        pl.ev_leg2_armed[(size_t) r] = true;
    }
    return wait_plane_events_with_watchdog(pl.ev_leg2, pl.ev_leg2_armed, deadline, err);
}

bool CollectiveGroup::commit_vote_lockstep(const OpKey& key, const bool* rank_ok, bool& all_ok, std::string& err) {
    all_ok = false;
    if (!initialized_) {
        err = "CollectiveGroup::commit_vote_lockstep: group not initialized";
        return false;
    }
    if (aborted()) {
        err = "CollectiveGroup::commit_vote_lockstep: aborted (" + abort_reason() + ")";
        return false;
    }
    if (key.epoch != spec_.epoch) {
        err = "CollectiveGroup::commit_vote_lockstep: epoch mismatch";
        abort(err);
        return false;
    }
    bool ok = true;
    for (int r = 0; r < world_size_; ++r) ok = ok && rank_ok[r];
    all_ok = ok;
    return true;
}

bool CollectiveGroup::drain(std::chrono::steady_clock::time_point deadline, std::string& err) {
    if (!initialized_) return true;
    if (aborted()) {
        err = "CollectiveGroup::drain: already aborted (" + abort_reason() + ")";
        return false;
    }
    int spin = 0;
    while (true) {
        bool any = false;
        for (int p = 0; p < kPlanes; ++p) {
            Plane& pl = planes_[(size_t) p];
            if (!pl.in_use) continue;
            if (!pl.ready) {
                const int full_mask = (1 << world_size_) - 1;
                if (pl.submitted_mask == full_mask) {
                    if (!advance_plane(pl, err)) return false;
                }
            }
            if (!try_retire_plane(pl, err)) return false;
            if (pl.in_use) any = true;
        }
        if (!any) return true;
        if (std::chrono::steady_clock::now() > deadline) {
            err = "CollectiveGroup::drain: deadline exceeded";
            abort(err);
            return false;
        }
        if (++spin < 64) std::this_thread::yield();
        else std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
}

bool CollectiveGroup::probe_group(const std::vector<int>& ordered_devices, CollectiveCodec codec,
                                  CollectiveProbeResult& out, std::string& err) {
    out = CollectiveProbeResult{};
    bool has_dup = false;
    for (size_t i = 0; i < ordered_devices.size(); ++i) {
        for (size_t j = i + 1u; j < ordered_devices.size(); ++j) {
            if (ordered_devices[i] == ordered_devices[j]) has_dup = true;
        }
    }
    const std::string cache_path = !has_dup ? topology_probe_cache_path() : std::string{};
    const ProbeKey pkey = !has_dup
                              ? build_probe_key(ordered_devices, "auto", "allreduce", "sum",
                                                collective_codec_name(codec), "f32", "256x4096", true)
                              : ProbeKey{};
    if (!has_dup && pkey.persistable()) {
        ProbeRecord cached;
        if (topology_probe_lookup_record(cache_path, pkey, cached)) {
            const auto it1 = cached.samples.find("ar_rtt_1row_ms");
            const auto it8 = cached.samples.find("ar_rtt_8row_ms");
            const auto itbw = cached.samples.find("ar_bw_bytes_per_ms");
            const auto itp2p = cached.samples.find("p2p_copy_ok");
            if (it1 != cached.samples.end() && it1->second.status == ProbeSampleStatus::Ok &&
                it8 != cached.samples.end() && it8->second.status == ProbeSampleStatus::Ok &&
                itbw != cached.samples.end() && itbw->second.status == ProbeSampleStatus::Ok &&
                itp2p != cached.samples.end() && itp2p->second.status == ProbeSampleStatus::Ok &&
                std::isfinite(it1->second.value) && it1->second.value > 0.0 &&
                std::isfinite(it8->second.value) && it8->second.value > 0.0 &&
                std::isfinite(itbw->second.value) && itbw->second.value > 0.0) {
                out.p2p_copy_ok = itp2p->second.flag;
                out.p2p_kernel_read_ok = false;
                out.selected = out.p2p_copy_ok ? CollectiveTransport::P2pCopyReduce
                                               : CollectiveTransport::SharedPinnedHostReduce;
                out.reason = std::string("cached:") + collective_transport_name(out.selected);
                out.ar_rtt_1row_ms = it1->second.value;
                out.ar_rtt_8row_ms = it8->second.value;
                out.ar_bw_bytes_per_ms = itbw->second.value;
                return true;
            }
        }
    }

    GroupSpec spec;
    spec.ordered_devices = ordered_devices;
    spec.transport = CollectiveTransport::Auto;
    spec.codec = codec;
    spec.max_rows = 256;
    spec.H = 4096;
    spec.epoch = 1;
    spec.watchdog_ms = 10000;

    CollectiveGroup grp;
    if (!grp.init(spec, err)) return false;

    out.selected = grp.transport();
    out.p2p_copy_ok = (out.selected == CollectiveTransport::P2pCopyReduce);
    out.p2p_kernel_read_ok = false;
    out.reason = collective_transport_name(out.selected);

    const int W = grp.world_size();
    const size_t elem_b = collective_codec_bytes(codec);
    const size_t max_b = size_t{256} * size_t{4096} * elem_b;
    const size_t dev_b = size_t{256} * size_t{4096} * sizeof(float);
    std::array<void*, kMaxRanks> d_src{};
    std::array<void*, kMaxRanks> d_dst{};
    std::array<gpu::Stream, kMaxRanks> qs{};
    bool ok = true;
    for (int r = 0; r < W && ok; ++r) {
        const OnDevice on(ordered_devices[(size_t) r]);
        d_src[(size_t) r] = gpu::alloc_device(dev_b);
        d_dst[(size_t) r] = gpu::alloc_device(dev_b);
        qs[(size_t) r] = gpu::stream_create();
        if (!d_src[(size_t) r] || !d_dst[(size_t) r] || !qs[(size_t) r]) ok = false;
        if (ok) ok = gpu::memset_async(d_src[(size_t) r], 0, dev_b, qs[(size_t) r]) && gpu::stream_sync(qs[(size_t) r]);
    }
    auto bench_rows = [&](int64_t rows) -> double {
        if (!ok) return -1.0;
        std::vector<double> samples;
        samples.reserve(16);
        for (int it = 0; it < 20; ++it) {
            uint64_t seq = 0;
            if (!grp.next_seq(seq, err)) { ok = false; return -1.0; }
            OpKey k{};
            k.epoch = 1;
            k.seq = seq;
            k.rows = rows;
            k.cols = 4096;
            k.dtype = codec;
            k.kind = CollectiveOpKind::AllReduceSum;
            const auto t0 = std::chrono::steady_clock::now();
            if (!grp.allreduce_sum_lockstep(k, d_src.data(), d_dst.data(), qs.data(), err)) {
                ok = false;
                return -1.0;
            }
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (it >= 4) samples.push_back(ms);
        }
        std::sort(samples.begin(), samples.end());
        return samples[samples.size() / 2u];
    };

    const double r1 = bench_rows(1);
    const double r8 = bench_rows(8);
    const double r256 = bench_rows(256);
    if (ok && r1 > 0.0 && r8 > 0.0 && r256 > 0.0) {
        out.ar_rtt_1row_ms = r1;
        out.ar_rtt_8row_ms = r8;
        // Logical payload bandwidth (v2 §2.1): logical payload bytes / total end-to-end ms.
        out.ar_bw_bytes_per_ms = static_cast<double>(max_b) / r256;
        if (!has_dup && pkey.persistable()) {
            const int64_t now = static_cast<int64_t>(std::time(nullptr));
            ProbeRecord delta;
            delta.schema = 2;
            delta.key = pkey;
            delta.fingerprint = pkey.to_canonical_json();
            delta.timestamp_epoch = now;
            auto make_sample = [&](double val, bool flg, const char* unit) {
                ProbeSample s;
                s.status = ProbeSampleStatus::Ok;
                s.value = val;
                s.flag = flg;
                s.timestamp_epoch = now;
                s.unit = unit;
                return s;
            };
            delta.samples.emplace("ar_rtt_1row_ms", make_sample(out.ar_rtt_1row_ms, false, "ms"));
            delta.samples.emplace("ar_rtt_8row_ms", make_sample(out.ar_rtt_8row_ms, false, "ms"));
            delta.samples.emplace("ar_bw_bytes_per_ms", make_sample(out.ar_bw_bytes_per_ms, false, "B/ms"));
            delta.samples.emplace("p2p_copy_ok", make_sample(out.p2p_copy_ok ? 1.0 : 0.0, out.p2p_copy_ok, "bool"));
            (void) topology_probe_merge_save(cache_path, delta);
        }
    }

    for (int r = 0; r < W; ++r) {
        const OnDevice on(ordered_devices[(size_t) r]);
        if (qs[(size_t) r]) {
            (void) gpu::stream_sync(qs[(size_t) r]);
            gpu::stream_destroy(qs[(size_t) r]);
        }
        if (d_src[(size_t) r]) gpu::free(d_src[(size_t) r]);
        if (d_dst[(size_t) r]) gpu::free(d_dst[(size_t) r]);
    }
    std::string close_err;
    (void) grp.close_checked(close_err);
    return ok;
}

}  // namespace strata::core
