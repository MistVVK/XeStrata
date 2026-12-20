// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/core/topology_probe.hpp - Persistent fingerprinted hardware probe cache
// (<data>/topology-probe.json) with strict RFC 8259 typed JSON parsing, schema v1/v2 compatibility,
// finite-deadline file locking, lock-re-read merge-save, atomic rename, 30-day TTL, paired submit/exec
// timing, collective RTT/bandwidth samples, and Prefill composition coefficients (v2 §2.1, M01, M02).
#pragma once

#include "strata/core/split_role.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace strata::core {

struct TopologyProbeEntry {
    int schema = 1;
    int64_t timestamp_epoch = 0;
    std::string fingerprint;
    double submit_ms = -1.0;
    double exec_after_submit_ms = -1.0;
    double gpu_bw_bytes_per_ms = 0.0;
    double cpu_bw_bytes_per_ms = 0.0;
    double h2d_bytes_per_ms = 0.0;
    double d2h_bytes_per_ms = 0.0;
    double p2p_bytes_per_ms = 0.0;
    PrefillCostCoeffs prefill{};

    bool valid_timings() const noexcept;
};

struct ProbeRankKey {
    std::string pci;
    uint32_t vendor_id = 0;
    uint32_t device_id = 0;
    std::string name;
    std::string backend;
    std::string driver_version;
    std::string platform_version;

    bool persistable() const noexcept {
        return !pci.empty() && pci != "?" && !backend.empty();
    }
    bool operator==(const ProbeRankKey&) const = default;
};

struct ProbeKey {
    std::string engine_ver;
    int probe_abi = 2;
    std::vector<ProbeRankKey> ranks;
    int n = 0;
    std::string transport;
    std::string direction;
    std::string reduce_alg;
    std::string codec;
    std::string format;
    std::string shape;
    std::string resource_share;
    bool p2p_enabled = false;
    // Optional model-dependent qualifiers (empty/0 for pure hardware link probes).
    std::string weight_id;
    std::string arch;
    std::string kv;
    int spec = 0;
    int ctx_bucket = 0;
    std::string exec_form;

    bool persistable() const noexcept;
    std::string to_canonical_json() const;
    bool operator==(const ProbeKey&) const = default;
};

enum class ProbeSampleStatus : uint8_t {
    Missing = 0,
    Ok = 1,
    Failed = 2,
    Unsupported = 3,
};

struct ProbeSample {
    ProbeSampleStatus status = ProbeSampleStatus::Missing;
    double value = 0.0;
    double secondary = 0.0;       ///< e.g. p95_ms or paired exec_after_submit_ms
    bool flag = false;            ///< distinct from Missing (e.g. p2p_kernel_read_ok=false with Ok)
    int64_t timestamp_epoch = 0;
    std::string unit;

    bool operator==(const ProbeSample&) const = default;
};

struct ProbeRecord {
    int schema = 2;
    ProbeKey key;
    std::string fingerprint;
    int64_t timestamp_epoch = 0;
    std::map<std::string, ProbeSample> samples;
};

struct ProbeCacheSet {
    int root_schema = 2;
    bool read_only_unknown_schema = false;
    std::vector<TopologyProbeEntry> v1_entries;
    std::vector<ProbeRecord> v2_entries;
};

/// Resolve default `<data>/topology-probe.json` path (honoring XESTRATA_DATA_DIR / STRATA_DATA_DIR).
std::string topology_probe_cache_path();

/// True when `XESTRATA_TOPOLOGY_PROBE=fresh` forces fresh re-measurement.
bool topology_probe_force_fresh() noexcept;

/// Build deterministic legacy v1 fingerprint string for 2-GPU helper compatibility.
std::string build_topology_probe_fingerprint(int primary_dev, int helper_dev, const std::string& transport,
                                             const std::string& codec, bool reduce_on, const std::string& format_tag);

/// Build structured v2 `ProbeKey` from ordered runtime device ordinals (live free is never stored).
ProbeKey build_probe_key(const std::vector<int>& devs, const std::string& transport, const std::string& direction,
                         const std::string& reduce_alg, const std::string& codec, const std::string& format,
                         const std::string& shape, bool p2p_enabled, const std::string& resource_share = "");

/// Load full typed cache snapshot (`schema: 1` flat/array or `schema: 2`) under finite-deadline lock.
bool topology_probe_load_set(const std::string& path, ProbeCacheSet& out);

/// Lookup a validated v2 `ProbeRecord` by exact canonical fingerprint + structured `ProbeKey` within 30-day TTL.
bool topology_probe_lookup_record(const std::string& path, const ProbeKey& expected_key, ProbeRecord& out);

/// Re-lock, re-read, merge only newly measured samples/records (preserving unrelated valid entries), and atomically replace.
bool topology_probe_merge_save(const std::string& path, const ProbeRecord& delta);

/// Load a validated legacy v1 entry from `<path>` matching `expected_fingerprint` and within the 30-day TTL.
bool topology_probe_load(const std::string& path, const std::string& expected_fingerprint, TopologyProbeEntry& out);

/// Merge-save a validated legacy v1 entry under lock without wiping unrelated entries.
bool topology_probe_save(const std::string& path, const TopologyProbeEntry& entry);

/// Measure paired helper fixed cost on `helper_dev` (using v2/v1 cache when valid, else running
/// `probe_helper_layer_paired()` outside the lock and merge-saving atomically).
HelperLayerProbe probe_helper_layer_cached(int primary_dev, int helper_dev, const std::string& transport,
                                           const std::string& codec, bool reduce_on, const std::string& format_tag);

}  // namespace strata::core
