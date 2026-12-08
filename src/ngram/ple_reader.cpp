// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/ngram/ple_reader.cpp - see include/strata/ngram/ple_reader.hpp.
#include "strata/ngram/ple_reader.hpp"
#include "strata/core/progress.hpp"   // #4682: a completed table read is progress for the serve watchdog
#include "strata/platform/aux_cpus.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_map>

#if !defined(_WIN32)
#include "strata/platform/env.hpp"
#include "strata/platform/memory.hpp"
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <unistd.h>
#endif

namespace strata::ngram {

using platform::Completion;
using platform::DirectFile;
using platform::now_us;

double ReaderStats::percentile(double q) const {
    if (read_us.empty()) return 0.0;
    if (!std::isfinite(q) || q < 0.0 || q > 1.0) throw std::invalid_argument("percentile must be in [0, 1]");
    std::vector<float> v(read_us);
    const size_t k = (size_t) std::lround(q * (double) (v.size() - 1));
    std::nth_element(v.begin(), v.begin() + (ptrdiff_t) k, v.end());
    return v[k];
}

namespace {

constexpr size_t LATENCY_RING = 65536;
constexpr uint32_t WAYS = 8;
constexpr uint32_t EMPTY = 0xFFFFFFFFu;
#if !defined(_WIN32)
constexpr size_t BATCH_BUFFERED_MIN_PAGES = 256;
constexpr uint32_t MAX_COALESCED_BYTES = 65536;
constexpr uint64_t BUFFERED_MIN_FREE_BYTES = 2ull << 30;
#endif

/// Set-associative row cache: 8 ways per set, round-robin replacement inside a set. Bounded by construction.
struct RowCache {
    uint64_t sets = 0;
    uint64_t mask = 0;              // sets - 1 when sets is a power of two, else 0
    uint32_t rb = ROW_BYTES;        // bytes per row
    std::vector<uint32_t> keys;     // sets * WAYS
    std::vector<uint8_t> data;      // sets * WAYS * rb
    std::vector<uint8_t> next;      // per-set replacement pointer
    uint64_t used = 0;

    void init(uint64_t rows, uint32_t row_bytes = ROW_BYTES) {
        sets = rows / WAYS;
        mask = (sets > 0 && (sets & (sets - 1)) == 0) ? (sets - 1) : 0;
        rb = row_bytes;
        keys.assign(sets * WAYS, EMPTY);
        data.assign(sets * WAYS * rb, 0);
        next.assign(sets, 0);
        used = 0;
    }
    static uint64_t mix(uint32_t r) {
        const uint64_t x = (uint64_t) r * 0x9E3779B97F4A7C15ull;
        return x ^ (x >> 29);
    }
    uint64_t set_of(uint32_t row) const {
        const uint64_t h = mix(row);
        return mask != 0 ? (h & mask) : (h % sets);
    }
    const uint8_t* find(uint32_t row) const {
        if (sets == 0) return nullptr;
        const uint64_t base = set_of(row) * WAYS;
        const uint32_t* k = keys.data() + base;
        for (uint32_t w = 0; w < WAYS; ++w)
            if (k[w] == row) return &data[(base + w) * rb];
        return nullptr;
    }
    void insert(uint32_t row, const uint8_t* bytes) {
        if (sets == 0) return;
        const uint64_t s = set_of(row);
        const uint64_t base = s * WAYS;
        uint32_t* k = keys.data() + base;
        for (uint32_t w = 0; w < WAYS; ++w)
            if (k[w] == row) return;
        const uint32_t w = next[s];
        next[s] = (uint8_t) ((w + 1) & (WAYS - 1));
        if (k[w] == EMPTY) ++used;
        k[w] = row;
        std::memcpy(&data[(base + w) * rb], bytes, rb);
    }
};

struct Use {
    uint32_t row;
    uint32_t in_page;      // byte offset of the row inside the page read buffer
    uint8_t* dst;
    bool unique_first;     // true for the first occurrence of `row` in this ticket (inserted into RowCache once)
};

struct Job {
    uint64_t offset = 0;   // aligned file offset
    uint32_t length = 0;   // PAGE or 2 * PAGE (a row that straddles a page boundary)
    uint32_t ticket = 0;
    uint32_t use_begin = 0;
    uint32_t use_end = 0;
    double issued_us = 0;
    bool keepalive = false;// no rows and no ticket: it only keeps the SSD awake (`set_keepalive`)
};

struct TicketState {
    uint32_t pending = 0;  // jobs not yet completed
    std::vector<Use> uses; // flat storage for all uses of this ticket (zero per-job heap allocations)
};

/// Sort packed `(row << 32) | out_idx` keys by ascending `row` (and thus ascending file/page offset).
/// Uses insertion sort for small decode batches and 4-pass 8-bit LSD radix sort for prefill batches.
void sort_packed_rows(std::vector<uint64_t>& a, std::vector<uint64_t>& tmp) {
    const size_t n = a.size();
    if (n <= 1) return;
    if (n <= 64) {
        for (size_t i = 1; i < n; ++i) {
            const uint64_t v = a[i];
            size_t j = i;
            while (j > 0 && a[j - 1] > v) {
                a[j] = a[j - 1];
                --j;
            }
            a[j] = v;
        }
        return;
    }
    tmp.resize(n);
    uint64_t* src = a.data();
    uint64_t* dst = tmp.data();
    for (int pass = 0; pass < 4; ++pass) {
        const unsigned shift = 32u + (unsigned) (pass * 8);
        uint32_t cnt[256] = {};
        for (size_t i = 0; i < n; ++i) ++cnt[(src[i] >> shift) & 0xFFu];
        const unsigned first_b = (unsigned) ((src[0] >> shift) & 0xFFu);
        if (cnt[first_b] == n) continue;
        uint32_t sum = 0;
        for (uint32_t& c : cnt) {
            const uint32_t t = c;
            c = sum;
            sum += t;
        }
        for (size_t i = 0; i < n; ++i) {
            const unsigned b = (unsigned) ((src[i] >> shift) & 0xFFu);
            dst[cnt[b]++] = src[i];
        }
        std::swap(src, dst);
    }
    if (src != a.data()) std::memcpy(a.data(), src, n * sizeof(uint64_t));
}

#if !defined(_WIN32)
bool batch_buffered_enabled() {
    static const bool on = [] {
        const char* v = strata::env_get("PLE_BATCH_BUFFERED");
        return v == nullptr || std::strtol(v, nullptr, 10) != 0;
    }();
    return on;
}

uint32_t batch_thread_count(uint32_t max_inflight) {
    const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
    uint32_t want = std::clamp<uint32_t>(hw * 2u, 16u, 64u);
    if (const char* v = strata::env_get("PLE_BATCH_THREADS"); v != nullptr && *v != '\0') {
        const long parsed = std::strtol(v, nullptr, 10);
        if (parsed > 0) want = (uint32_t) std::clamp<long>(parsed, 1, 64);
    }
    return std::max<uint32_t>(1u, std::min<uint32_t>(want, max_inflight));
}

bool ram_allows_buffered_batch(size_t unique_pages) {
    uint64_t free_b = 0, cached_b = 0;
    if (!strata::platform::free_and_cached(free_b, cached_b)) return false;
    const uint64_t cma = strata::platform::cma_free_bytes();
    const uint64_t reclaimable = (free_b + cached_b > cma) ? (free_b + cached_b - cma) : 0;
    const uint64_t batch_bytes = (uint64_t) unique_pages * PAGE;
    return reclaimable >= batch_bytes * 4 + BUFFERED_MIN_FREE_BYTES;
}

struct BatchSpan {
    uint64_t offset = 0;
    uint32_t length = 0;
    uint32_t job_begin = 0;
    uint32_t job_end = 0;
};

/// Persistent helper pool for large-batch buffered pread, started lazily on the first qualifying batch.
class BatchPool {
public:
    ~BatchPool() { stop(); }

    void ensure_started(uint32_t total_threads) {
        const uint32_t helpers = total_threads > 1 ? total_threads - 1 : 0;
        if (helpers == 0 || !workers_.empty()) return;
        stop_flag_ = false;
        workers_.reserve(helpers);
        try {
            for (uint32_t i = 0; i < helpers; ++i) {
                workers_.emplace_back([this] {
                    strata::aux_cpus::pin_io_thread();
                    worker_loop();
                });
            }
        } catch (const std::exception& e) {
            // Fewer helpers is still valid: the caller thread always participates.
            std::fprintf(stderr, "xestrata: PLE batch pool capped at %zu helper(s): %s\n", workers_.size(), e.what());
        }
    }

    void stop() {
        if (workers_.empty()) return;
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_flag_ = true;
            ++epoch_;
        }
        cv_start_.notify_all();
        for (std::thread& t : workers_) t.join();
        workers_.clear();
        stop_flag_ = false;
    }

    void run(int fd, const std::vector<BatchSpan>& spans, const std::vector<Job>& jobs,
             const std::vector<Use>& uses, uint32_t rb, std::atomic<uint64_t>& total_bytes,
             std::atomic<int>& err_code) {
        if (spans.empty()) return;
        if (workers_.empty() || spans.size() < 64) {
            std::atomic<size_t> cursor{0};
            execute_chunks(fd, spans, jobs, uses, rb, cursor, total_bytes, err_code);
            return;
        }
        std::atomic<size_t> cursor{0};
        {
            std::lock_guard<std::mutex> lk(mu_);
            cur_fd_ = fd;
            cur_spans_ = &spans;
            cur_jobs_ = &jobs;
            cur_uses_ = &uses;
            cur_rb_ = rb;
            cur_cursor_ = &cursor;
            cur_bytes_ = &total_bytes;
            cur_err_ = &err_code;
            remaining_ = (uint32_t) workers_.size();
            ++epoch_;
        }
        cv_start_.notify_all();
        execute_chunks(fd, spans, jobs, uses, rb, cursor, total_bytes, err_code);
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&] { return remaining_ == 0; });
        cur_spans_ = nullptr;
        cur_jobs_ = nullptr;
        cur_uses_ = nullptr;
        cur_cursor_ = nullptr;
        cur_bytes_ = nullptr;
        cur_err_ = nullptr;
    }

private:
    static void execute_chunks(int fd, const std::vector<BatchSpan>& spans, const std::vector<Job>& jobs,
                               const std::vector<Use>& uses, uint32_t rb, std::atomic<size_t>& cursor,
                               std::atomic<uint64_t>& total_bytes, std::atomic<int>& err_code) {
        constexpr size_t kChunk = 32;
        uint8_t buf[MAX_COALESCED_BYTES];
        uint64_t local_bytes = 0;
        const size_t n_spans = spans.size();
        for (;;) {
            if (err_code.load(std::memory_order_relaxed) != 0) break;
            const size_t start = cursor.fetch_add(kChunk, std::memory_order_relaxed);
            if (start >= n_spans) break;
            const size_t end = std::min(n_spans, start + kChunk);
            for (size_t si = start; si < end; ++si) {
                const BatchSpan& sp = spans[si];
                uint32_t got = 0;
                bool io_err = false;
                while (got < sp.length) {
                    const ssize_t r = ::pread(fd, buf + got, sp.length - got, (off_t) (sp.offset + got));
                    if (r > 0) {
                        got += (uint32_t) r;
                        continue;
                    }
                    if (r == 0) break;  // EOF on final unaligned page; validated per use below
                    if (errno == EINTR) continue;
                    err_code.store(1, std::memory_order_relaxed);
                    io_err = true;
                    break;
                }
                if (io_err) break;
                local_bytes += got;
                bool short_err = false;
                for (uint32_t ji = sp.job_begin; ji < sp.job_end && !short_err; ++ji) {
                    const Job& j = jobs[ji];
                    const uint32_t page_base = (uint32_t) (j.offset - sp.offset);
                    for (uint32_t ui = j.use_begin; ui < j.use_end; ++ui) {
                        const Use& u = uses[ui];
                        const uint32_t in_span = page_base + u.in_page;
                        if (in_span + rb > got) {
                            err_code.store(2, std::memory_order_relaxed);
                            short_err = true;
                            break;
                        }
                        std::memcpy(u.dst, buf + in_span, rb);
                    }
                }
                if (short_err) break;
            }
            strata::core::progress_beat();
        }
        total_bytes.fetch_add(local_bytes, std::memory_order_relaxed);
    }

    void worker_loop() {
        uint64_t seen = 0;
        for (;;) {
            int fd = -1;
            const std::vector<BatchSpan>* spans = nullptr;
            const std::vector<Job>* jobs = nullptr;
            const std::vector<Use>* uses = nullptr;
            uint32_t rb = 0;
            std::atomic<size_t>* cursor = nullptr;
            std::atomic<uint64_t>* total_bytes = nullptr;
            std::atomic<int>* err_code = nullptr;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_start_.wait(lk, [&] { return stop_flag_ || epoch_ != seen; });
                if (stop_flag_) return;
                seen = epoch_;
                fd = cur_fd_;
                spans = cur_spans_;
                jobs = cur_jobs_;
                uses = cur_uses_;
                rb = cur_rb_;
                cursor = cur_cursor_;
                total_bytes = cur_bytes_;
                err_code = cur_err_;
            }
            execute_chunks(fd, *spans, *jobs, *uses, rb, *cursor, *total_bytes, *err_code);
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (--remaining_ == 0) cv_done_.notify_one();
            }
        }
    }

    std::mutex mu_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    std::vector<std::thread> workers_;
    bool stop_flag_ = false;
    uint64_t epoch_ = 0;
    uint32_t remaining_ = 0;
    int cur_fd_ = -1;
    const std::vector<BatchSpan>* cur_spans_ = nullptr;
    const std::vector<Job>* cur_jobs_ = nullptr;
    const std::vector<Use>* cur_uses_ = nullptr;
    uint32_t cur_rb_ = 0;
    std::atomic<size_t>* cur_cursor_ = nullptr;
    std::atomic<uint64_t>* cur_bytes_ = nullptr;
    std::atomic<int>* cur_err_ = nullptr;
};
#endif

}  // namespace

// THREADING. With `io_thread` (the default) one worker thread owns every DirectFile call: it submits queued jobs
// and reaps completions, so `issue` on the caller's thread only builds jobs and wakes it (~11 us per ReadFile
// no longer lands on the host loop). `mu` guards everything below except `file`, which only the worker touches
// (plus `wake`, which is thread-safe). Without `io_thread` the caller does all of it, as before.
struct PleReader::Impl {
    DirectFile file;
    uint64_t table_offset = 0;
    uint64_t n_rows = 0;
    uint32_t row_bytes = ROW_BYTES;
    uint32_t max_inflight = 0;
    uint8_t* slab = nullptr;              // max_inflight slots of 2 pages
    std::vector<uint32_t> free_slots;
    std::vector<Job> inflight;            // indexed by slot
    std::vector<Completion> delayed;      // completed but held back by fault injection
    std::deque<Job> queue;                // not yet submitted
    std::unordered_map<uint32_t, TicketState> tickets;
    uint32_t next_ticket = 1;
    RowCache cache;
    ReaderStats stats;
    size_t ring_pos = 0;
    double delay_us = 0;
    std::string error;
    // the keep-alive (`set_keepalive`), steady-clock microseconds; `keep_us` 0 = off
    double keep_us = 0;
    double keep_window_us = 0;
    double last_issue_us = 0;             // the last `issue`
    double last_read_us = 0;              // the last read that went out, rows or keep-alive
    uint64_t rng = 0x9E3779B97F4A7C15ull;

    // Reusable scratch buffers for `issue` (guarded by `mu`): avoids unordered_map and per-job vector allocations.
    std::vector<uint64_t> scratch_packed;
    std::vector<uint64_t> scratch_tmp;

#if !defined(_WIN32)
    // Secondary read-only buffered descriptor (never mmap'd, lazily opened on the first qualifying large prefill
    // batch) so decode-only workloads open no extra descriptor while multi-thousand-row prompt chunks leverage the
    // OS page cache and lock-free parallel pread.
    std::string file_path;
    int buffered_fd = -1;
    bool buffered_open_tried = false;
    std::mutex batch_mu;
    BatchPool batch_pool;
#endif

    bool threaded = false;
    bool stop = false;
    std::mutex mu;
    std::condition_variable cv_work;      // worker: there is something to submit
    std::condition_variable cv_done;      // collectors: a ticket may have completed
    std::thread worker;

    uint8_t* slot_buf(uint32_t s) { return slab + (size_t) s * 2 * PAGE; }
    bool busy() const { return free_slots.size() < max_inflight || !delayed.empty(); }

    void cancel_queued() {
        for (const Job& job : queue) {
            auto it = tickets.find(job.ticket);
            if (it != tickets.end() && it->second.pending > 0) --it->second.pending;
        }
        queue.clear();
    }

    void record_latency(double us) {
        stats.read_us_sum += us;
        if (stats.read_us.size() < LATENCY_RING) stats.read_us.push_back((float) us);
        else stats.read_us[ring_pos++ % LATENCY_RING] = (float) us;
    }

    bool pump() {
        while (!queue.empty() && !free_slots.empty()) {
            const uint32_t s = free_slots.back();
            free_slots.pop_back();
            inflight[s] = queue.front();
            queue.pop_front();
            Job& j = inflight[s];
            j.issued_us = now_us();
            std::string kerr;             // a keep-alive read that cannot go out must not fail the reader
            if (!file.submit(j.offset, slot_buf(s), j.length, s, j.keepalive ? kerr : error)) {
                if (j.keepalive) {                 // no more of them: the SSD may sleep as before
                    keep_us = 0;
                    j.keepalive = false;
                    free_slots.push_back(s);
                    continue;
                }
                j.use_begin = j.use_end = 0;
                auto it = tickets.find(j.ticket);
                if (it != tickets.end() && it->second.pending > 0) --it->second.pending;
                free_slots.push_back(s);
                cancel_queued();
                return false;
            }
            last_read_us = j.issued_us;
            if (!j.keepalive) {                    // a keep-alive read counts when it completes (`finish`)
                stats.submit_us += now_us() - j.issued_us;
                ++stats.reads;
            }
        }
        return true;
    }

    /// When the next keep-alive read is due, or < 0 when none is: it is off, the reader failed, or no rows
    /// were asked for within the window (then the SSD may sleep; the next `issue` re-arms it).
    double keepalive_due(double now) const {
        if (keep_us <= 0 || !error.empty() || last_issue_us <= 0 || now - last_issue_us > keep_window_us) return -1;
        return last_read_us + keep_us;
    }

    /// One page of the table, a different one each time, so the SSD really reads (not its controller's buffer).
    void queue_keepalive() {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        const uint64_t first = table_offset / PAGE, end = (table_offset + n_rows * (uint64_t) row_bytes) / PAGE;
        Job j;
        j.offset = (first + (end > first ? rng % (end - first) : 0)) * PAGE;
        j.length = PAGE;
        j.keepalive = true;
        queue.push_back(j);
    }

    bool finish(const Completion& c) {
        const uint32_t s = (uint32_t) c.tag;
        if (s >= inflight.size()) {
            error = "PleReader: invalid table-read completion";
            cancel_queued();
            return false;
        }
        Job& j = inflight[s];
        if (j.keepalive) {                         // no rows: it counts once it is done, with how long it took;
            if (c.ok) {                            // a failed one turns the keep-alive off, not the reader
                ++stats.keepalive_reads;
                stats.keepalive_us_max = std::max(stats.keepalive_us_max, now_us() - j.issued_us);
            } else {
                keep_us = 0;
            }
            j.keepalive = false;
            free_slots.push_back(s);
            return error.empty() ? pump() : true;
        }
        auto it = tickets.find(j.ticket);
        if (!c.ok) {
            error = "PleReader: a table read failed";
            cancel_queued();
            j.use_begin = j.use_end = 0;
            if (it != tickets.end() && it->second.pending > 0) --it->second.pending;
            free_slots.push_back(s);
            return false;
        }
        strata::core::progress_beat();   // #4682: a slow drive that still returns rows is not a stopped engine (--ple-io direct: random 4 KiB reads, 16 a token)
        record_latency(now_us() - j.issued_us);
        stats.bytes += c.bytes;
        const uint8_t* buf = slot_buf(s);
        if (it != tickets.end()) {
            const std::vector<Use>& uses = it->second.uses;
            for (uint32_t ui = j.use_begin; ui < j.use_end; ++ui) {
                const Use& u = uses[ui];
                if (u.in_page + row_bytes > c.bytes) {
                    error = "PleReader: short read inside the table";
                    cancel_queued();
                    j.use_begin = j.use_end = 0;
                    if (it->second.pending > 0) --it->second.pending;
                    free_slots.push_back(s);
                    return false;
                }
            }
            for (uint32_t ui = j.use_begin; ui < j.use_end; ++ui) {
                const Use& u = uses[ui];
                std::memcpy(u.dst, buf + u.in_page, row_bytes);
                if (u.unique_first) cache.insert(u.row, buf + u.in_page);
            }
            if (it->second.pending > 0) --it->second.pending;
        }
        j.use_begin = j.use_end = 0;
        free_slots.push_back(s);
        return error.empty() ? pump() : true;
    }

    /// Completions (or wake packets) just returned by `file.wait`, applying fault injection.
    bool process(const Completion* got, int n) {
        bool ok = true;
        for (int i = 0; i < n; ++i) {
            if (got[i].tag == DirectFile::WAKE_TAG) continue;
            if (got[i].tag >= inflight.size()) {
                error = "PleReader: invalid table-read completion";
                cancel_queued();
                ok = false;
                continue;
            }
            if (delay_us > 0 && now_us() - inflight[(uint32_t) got[i].tag].issued_us < delay_us) {
                delayed.push_back(got[i]);
                ++stats.late_injected;
                continue;
            }
            if (!finish(got[i])) ok = false;   // drain the rest of this batch so no completed slot is stranded
        }
        return ok;
    }

    bool release_delayed() {
        const double now = now_us();
        for (size_t i = 0; i < delayed.size();) {
            if (now - inflight[(uint32_t) delayed[i].tag].issued_us >= delay_us) {
                const Completion c = delayed[i];
                delayed.erase(delayed.begin() + (ptrdiff_t) i);
                if (!finish(c)) return false;
            } else {
                ++i;
            }
        }
        return true;
    }

    /// Caller-thread mode: process whatever has completed; blocks up to `timeout_ms` for the first completion.
    bool drain(int timeout_ms) {
        Completion got[64];
        if (!delayed.empty()) {
            if (!release_delayed()) return false;
            timeout_ms = 0;                        // keep polling the held completions
        }
        const int n = file.wait(got, 64, timeout_ms);
        return process(got, n);
    }

    void worker_loop() {
        std::unique_lock<std::mutex> lk(mu);
        for (;;) {
            // Idle: wait for work. While rows are being asked for, the wait ends in time for a keep-alive read.
            while (!(stop || !queue.empty() || busy())) {
                const double now = now_us();
                const double due = keepalive_due(now);
                if (due < 0) cv_work.wait(lk);
                else if (now >= due) queue_keepalive();
                else cv_work.wait_for(lk, std::chrono::microseconds(std::max<int64_t>(1000, (int64_t) (due - now))));
            }
            if (stop && !busy()) break;
            if (error.empty() && !pump() && error.empty()) error = "PleReader: submit failed";
            if (!delayed.empty() && !release_delayed() && error.empty()) error = "PleReader: read failed";
            if (!error.empty()) {
                cv_done.notify_all();
                if (!busy()) { cv_work.wait(lk, [&] { return stop; }); break; }
            }
            if (!busy()) { cv_done.notify_all(); continue; }
            // Block in the port WITHOUT the lock, so `issue` can queue work; `issue` wakes us with a packet.
            const int timeout = delayed.empty() ? -1 : 0;
            lk.unlock();
            Completion got[64];
            const int n = file.wait(got, 64, timeout);
            lk.lock();
            if (!process(got, n) && error.empty()) error = "PleReader: read failed";
            cv_done.notify_all();
        }
    }
};

PleReader::PleReader() : impl_(new Impl) {}
PleReader::~PleReader() {
    close();
    delete impl_;
}

bool PleReader::open(const std::string& path, uint64_t table_offset, uint64_t n_rows, uint32_t max_inflight,
                     uint64_t cache_rows, std::string& err, bool io_thread, uint32_t row_bytes) {
    close();
    if (max_inflight == 0 || max_inflight > 1024) { err = "PleReader: max_inflight must be 1..1024"; return false; }
    if (row_bytes == 0 || row_bytes > PAGE) { err = "PleReader: row_bytes must be 1..4096"; return false; }
    if (!impl_->file.open(path, err)) return false;
    impl_->row_bytes = row_bytes;
    if (table_offset + n_rows * (uint64_t) row_bytes > impl_->file.size()) {
        err = "PleReader: the table extends past the end of " + path;
        close();
        return false;
    }
    impl_->table_offset = table_offset;
    impl_->n_rows = n_rows;
    impl_->max_inflight = max_inflight;
    impl_->slab = (uint8_t*) DirectFile::alloc_aligned((size_t) max_inflight * 2 * PAGE);
    if (impl_->slab == nullptr) { err = "PleReader: cannot allocate read buffers"; close(); return false; }
    impl_->inflight.assign(max_inflight, Job{});
    impl_->free_slots.clear();
    for (uint32_t s = max_inflight; s-- > 0;) impl_->free_slots.push_back(s);
    impl_->cache.init(cache_rows, row_bytes);
    impl_->error.clear();
    impl_->keep_us = 0;
    impl_->last_issue_us = impl_->last_read_us = 0;
    impl_->rng = 0x9E3779B97F4A7C15ull ^ (uint64_t) now_us();
    if (impl_->rng == 0) impl_->rng = 1;
    reset_stats();
    impl_->stop = false;
    impl_->threaded = io_thread;
#if !defined(_WIN32)
    impl_->file_path = path;
    impl_->buffered_fd = -1;
    impl_->buffered_open_tried = false;
#endif
    if (io_thread) {
        try {
            impl_->worker = std::thread([this] { strata::aux_cpus::pin_io_thread(); impl_->worker_loop(); });
        } catch (const std::exception& e) {
            err = std::string("PleReader: cannot create I/O worker: ") + e.what();
            close();
            return false;
        } catch (...) {
            err = "PleReader: cannot create I/O worker";
            close();
            return false;
        }
    }
    return true;
}

void PleReader::close() {
    Impl& m = *impl_;
    if (m.worker.joinable()) {
        {
            std::lock_guard<std::mutex> lk(m.mu);
            m.stop = true;
            m.queue.clear();                       // unsubmitted work is dropped; in-flight reads still drain
        }
        m.cv_work.notify_all();
        m.file.wake();
        m.worker.join();
    }
    // Outstanding reads must finish before their buffers are released (caller-thread mode, or a worker that
    // stopped on an error).
    if (m.file.is_open()) {
        while (m.free_slots.size() < m.max_inflight) {
            Completion c[64];
            const int n = m.file.wait(c, 64, -1);
            if (n == 0) break;
            for (int i = 0; i < n; ++i)
                if (c[i].tag != DirectFile::WAKE_TAG) m.free_slots.push_back((uint32_t) c[i].tag);
        }
    }
#if !defined(_WIN32)
    m.batch_pool.stop();
    if (m.buffered_fd >= 0) {
        ::close(m.buffered_fd);
        m.buffered_fd = -1;
    }
    m.buffered_open_tried = false;
    m.file_path.clear();
#endif
    m.file.close();
    DirectFile::free_aligned(m.slab);
    m.slab = nullptr;
    m.queue.clear();
    m.tickets.clear();
    m.delayed.clear();
    m.inflight.clear();
    m.free_slots.clear();
    m.scratch_packed.clear();
    m.scratch_tmp.clear();
    m.cache.init(0);
    m.threaded = false;
    m.stop = false;
    m.keep_us = 0;
    m.last_issue_us = m.last_read_us = 0;
}

bool PleReader::is_open() const { return impl_->file.is_open(); }
uint32_t PleReader::row_bytes() const { return impl_->row_bytes; }

PleReader::Ticket PleReader::issue(const uint32_t* rows, size_t n, uint8_t* out_raw) {
    Impl& m = *impl_;
    std::unique_lock<std::mutex> lk(m.mu, std::defer_lock);
    if (m.threaded) lk.lock();
    const uint32_t id = m.next_ticket++;
    if (m.next_ticket == 0) m.next_ticket = 1;
    const double now = now_us();
    const bool rearm = m.keep_us > 0 && (m.last_issue_us <= 0 || now - m.last_issue_us > m.keep_window_us);
    m.last_issue_us = now;
    TicketState& ts = m.tickets[id];
    // After a failed read the reader stays failed (`collect` reports `error` until the next `open`) and its worker has
    // parked (worker_loop). A ticket queued now would never be read and `collect` would wait for it for ever, so it
    // is not queued: it has no jobs, and `collect` returns the error at once (upstream ebe3383a3, #3602).
    if (!m.error.empty()) {
        ts.pending = 0;
        return Ticket{id};
    }
    const uint32_t rb = m.row_bytes;
    const uint64_t n_rows = m.n_rows;
    const uint64_t table_offset = m.table_offset;
    m.scratch_packed.clear();
    if (m.scratch_packed.capacity() < n) m.scratch_packed.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        uint8_t* dst = out_raw + i * rb;
        ++m.stats.requests;
        const uint32_t r = rows[i];
        if (r >= n_rows) {
            std::memset(dst, 0, rb);
            continue;
        }
        if (const uint8_t* hit = m.cache.find(r)) {
            std::memcpy(dst, hit, rb);
            ++m.stats.cache_hits;
            continue;
        }
        m.scratch_packed.push_back(((uint64_t) r << 32) | (uint32_t) i);
    }
    if (m.scratch_packed.empty()) {
        ts.pending = 0;
        if (m.threaded) {
            lk.unlock();
            if (rearm) m.cv_work.notify_one();
        }
        return Ticket{id};
    }
    // Sorting by `row` simultaneously groups identical rows, groups rows sharing a 4 KiB page, and produces
    // ascending file offsets without any hash map or per-job heap allocations.
    sort_packed_rows(m.scratch_packed, m.scratch_tmp);

    std::vector<Use> uses;
    uses.reserve(m.scratch_packed.size());
    std::vector<Job> jobs;
    jobs.reserve(std::min<size_t>(m.scratch_packed.size(), 4096));

    uint32_t prev_row = EMPTY;
    uint64_t prev_at = 0;
    uint64_t prev_first = 0;
    uint32_t prev_len = 0;
    for (const uint64_t pk : m.scratch_packed) {
        const uint32_t r = (uint32_t) (pk >> 32);
        const uint32_t idx = (uint32_t) pk;
        uint8_t* dst = out_raw + (size_t) idx * rb;
        if (r == prev_row && !jobs.empty()) {
            Job& j = jobs.back();
            uses.push_back(Use{r, (uint32_t) (prev_at - j.offset), dst, false});
            j.use_end = (uint32_t) uses.size();
            ++m.stats.dedup_rows;
            continue;
        }
        prev_row = r;
        prev_at = table_offset + (uint64_t) r * rb;
        prev_first = (prev_at / PAGE) * PAGE;
        prev_len = (uint32_t) (((prev_at + rb - 1) / PAGE) * PAGE - prev_first + PAGE);
        if (!jobs.empty() && jobs.back().offset == prev_first) {
            Job& j = jobs.back();
            j.length = std::max(j.length, prev_len);
            uses.push_back(Use{r, (uint32_t) (prev_at - prev_first), dst, true});
            j.use_end = (uint32_t) uses.size();
            ++m.stats.dedup_rows;
        } else {
            Job j;
            j.offset = prev_first;
            j.length = prev_len;
            j.ticket = id;
            j.use_begin = (uint32_t) uses.size();
            uses.push_back(Use{r, (uint32_t) (prev_at - prev_first), dst, true});
            j.use_end = (uint32_t) uses.size();
            jobs.push_back(j);
        }
    }

#if !defined(_WIN32)
    // Large prefill batches (multi-hundred distinct pages, no injected delay, sufficient RAM headroom): read via
    // lock-free parallel buffered pread with adjacent-page coalescing so OS page cache hits serve warm runs at
    // memory bandwidth and cold runs saturate the drive without DirectFile's single-mutex bottleneck.
    if (jobs.size() >= BATCH_BUFFERED_MIN_PAGES && m.delay_us <= 0.0 && batch_buffered_enabled() &&
        ram_allows_buffered_batch(jobs.size())) {
        if (!m.buffered_open_tried && !m.file_path.empty()) {
            m.buffered_open_tried = true;
            m.buffered_fd = ::open(m.file_path.c_str(), O_RDONLY | O_CLOEXEC);
            if (m.buffered_fd >= 0) (void) posix_fadvise(m.buffered_fd, 0, 0, POSIX_FADV_RANDOM);
        }
        if (m.buffered_fd >= 0) {
            std::vector<BatchSpan> spans;
            spans.reserve(jobs.size());
            for (uint32_t ji = 0; ji < (uint32_t) jobs.size(); ++ji) {
                const Job& j = jobs[ji];
                if (!spans.empty()) {
                    BatchSpan& cur = spans.back();
                    const uint64_t cur_end = cur.offset + cur.length;
                    const uint64_t new_end = std::max(cur_end, j.offset + j.length);
                    if (j.offset <= cur_end && new_end - cur.offset <= MAX_COALESCED_BYTES) {
                        cur.length = (uint32_t) (new_end - cur.offset);
                        cur.job_end = ji + 1;
                        continue;
                    }
                }
                spans.push_back(BatchSpan{j.offset, j.length, ji, ji + 1});
            }
            const int fd = m.buffered_fd;
            const uint32_t n_threads = batch_thread_count(m.max_inflight);
            ts.pending = 0;
            if (m.threaded) lk.unlock();

            const double t0 = now_us();
            std::atomic<uint64_t> total_bytes{0};
            std::atomic<int> err_code{0};
            {
                std::lock_guard<std::mutex> blk(m.batch_mu);
                m.batch_pool.ensure_started(n_threads);
                m.batch_pool.run(fd, spans, jobs, uses, rb, total_bytes, err_code);
            }
            const double elapsed_us = now_us() - t0;

            if (m.threaded) lk.lock();
            const int ec = err_code.load(std::memory_order_relaxed);
            if (ec != 0) {
                if (m.error.empty())
                    m.error = (ec == 2) ? "PleReader: short read inside the table" : "PleReader: a table read failed";
            } else {
                for (const Use& u : uses) {
                    if (u.unique_first) m.cache.insert(u.row, u.dst);
                }
            }
            m.stats.reads += spans.size();
            m.stats.bytes += total_bytes.load(std::memory_order_relaxed);
            m.stats.wait_us += elapsed_us;
            if (!spans.empty()) m.record_latency(elapsed_us / (double) spans.size());
            m.last_read_us = now_us();
            if (m.threaded) {
                lk.unlock();
                if (rearm) m.cv_work.notify_one();
            }
            return Ticket{id};
        }
    }
#endif

    ts.uses = std::move(uses);
    ts.pending = (uint32_t) jobs.size();
    const bool has_jobs = ts.pending > 0;
    for (const Job& j : jobs) m.queue.push_back(j);
    if (m.threaded) {
        lk.unlock();
        if (has_jobs) {
            m.cv_work.notify_one();
            m.file.wake();                         // in case the worker is blocked in the port
        } else if (rearm) {
            m.cv_work.notify_one();                // the keep-alive had lapsed: start it again
        }
    } else if (!m.pump() && m.error.empty()) {
        m.error = "PleReader: submit failed";
    }
    return Ticket{id};
}

bool PleReader::collect(Ticket t, std::string& err) {
    Impl& m = *impl_;
    const double start = now_us();
    if (m.threaded) {
        std::unique_lock<std::mutex> lk(m.mu);
        auto it = m.tickets.find(t.id);
        if (it == m.tickets.end()) { err = "PleReader: unknown ticket"; return false; }
        m.cv_done.wait(lk, [&] {
            const auto current = m.tickets.find(t.id);
            return current == m.tickets.end() || current->second.pending == 0;
        });
        it = m.tickets.find(t.id);
        if (it == m.tickets.end()) { err = "PleReader: unknown ticket"; return false; }
        if (!m.error.empty()) { err = m.error; m.tickets.erase(it); return false; }
        m.stats.wait_us += now_us() - start;
        m.tickets.erase(it);
        return true;
    }
    auto it = m.tickets.find(t.id);
    if (it == m.tickets.end()) { err = "PleReader: unknown ticket"; return false; }
    while (it->second.pending > 0) {
        const bool drained = m.drain(-1);
        if (!drained && m.error.empty()) m.error = "PleReader: read failed";
        it = m.tickets.find(t.id);
        if (it == m.tickets.end()) { err = "PleReader: unknown ticket"; return false; }
    }
    if (!m.error.empty()) { err = m.error; m.tickets.erase(it); return false; }
    m.stats.wait_us += now_us() - start;
    m.tickets.erase(it);
    return true;
}

void PleReader::set_keepalive(double period_ms, double window_s) {
    Impl& m = *impl_;
    {
        std::lock_guard<std::mutex> lk(m.mu);
        m.keep_us = m.threaded && period_ms > 0 ? period_ms * 1000.0 : 0.0;
        m.keep_window_us = window_s > 0 ? window_s * 1e6 : 0.0;
    }
    m.cv_work.notify_all();
}

void PleReader::set_injected_delay_us(double delay_us) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->delay_us = delay_us < 0 ? 0 : delay_us;
}
const ReaderStats& PleReader::stats() const { return impl_->stats; }
ReaderStats PleReader::snapshot() const {
    Impl& m = *impl_;
    std::unique_lock<std::mutex> lk(m.mu, std::defer_lock);
    if (m.threaded) lk.lock();
    return m.stats;
}
void PleReader::reset_stats() {
    Impl& m = *impl_;
    std::unique_lock<std::mutex> lk(m.mu, std::defer_lock);
    if (m.threaded) lk.lock();                     // the worker may be counting a keep-alive read
    m.stats = ReaderStats{};
    m.ring_pos = 0;
}
uint64_t PleReader::cache_capacity() const { return impl_->cache.sets * WAYS; }
uint64_t PleReader::cache_size() const { return impl_->cache.used; }

}  // namespace strata::ngram
