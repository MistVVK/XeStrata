// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
#pragma once

#include "strata/core/progress.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <utility>
#include <vector>

namespace strata::core {

// Snapshot-owned host storage with copy-on-write segment sharing. Appending
// never relocates existing unshared payloads; only the small segment directory
// can move. Identical prefix blocks across parked conversations can share
// immutable segment backing stores via share_prefix_blocks() and detach
// automatically on mutation.
class ConversationBuffer {
public:
    static constexpr size_t segment_bytes = size_t{16} * 1024 * 1024;
    ConversationBuffer() = default;
    ConversationBuffer(std::initializer_list<uint8_t> values) {
        resize(values.size());
        visit(0, size(), [&](uint8_t* p, size_t n, size_t at) {
            std::memcpy(p, values.begin() + at, n);
            return true;
        });
    }
    ConversationBuffer(const ConversationBuffer&) = default;
    ConversationBuffer& operator=(const ConversationBuffer&) = default;
    ConversationBuffer(ConversationBuffer&& other) noexcept
        : segments_(std::move(other.segments_)), size_(std::exchange(other.size_, 0)) {}
    ConversationBuffer& operator=(ConversationBuffer&& other) noexcept {
        if (this == &other) return *this;
        segments_ = std::move(other.segments_);
        size_ = std::exchange(other.size_, 0);
        return *this;
    }

    size_t size() const { return size_; }
    bool empty() const { return size_ == 0; }
    size_t bytes() const {
        size_t n = segments_.capacity() * sizeof(SegmentPtr);
        for (const auto& segment : segments_) n += segment ? segment->capacity() : 0;
        return n;
    }
    /// Non-segment directory overhead only (used by ConversationCache to avoid double-counting shared payloads).
    size_t directory_bytes() const { return segments_.capacity() * sizeof(SegmentPtr); }
    /// Visit each backing segment's identity pointer and capacity (for deduplicated cache accounting).
    template<class Fn> void visit_segments(Fn fn) const {
        for (const auto& segment : segments_) {
            if (segment) fn(static_cast<const void*>(segment.get()), segment->capacity());
        }
    }
    // Includes the old directory while reserve allocates its replacement.
    // Saturation makes an overflowing estimate fail admission before resize.
    size_t allocation_peak(size_t n) const {
        size_t total = bytes();
        if (n <= size_) return total;
        const size_t spare = (!segments_.empty() && segments_.back() && segments_.back().use_count() == 1)
                                 ? segments_.back()->capacity() - segments_.back()->size()
                                 : 0;
        const size_t extra = n - size_ - std::min(n - size_, spare);
        const size_t full = extra / segment_bytes, tail = extra % segment_bytes;
        if (!add(total, full * segment_bytes)) return SIZE_MAX;
        if (tail && !add(total, segment_capacity(tail, full ? segment_bytes :
                (segments_.empty() || !segments_.back()) ? 0 : segments_.back()->capacity(), size_ != 0, size_)))
            return SIZE_MAX;
        size_t count = segments_.size();
        if (!add(count, full + (tail != 0))) return SIZE_MAX;
        if (count > segments_.capacity() &&
            (count > SIZE_MAX / sizeof(SegmentPtr) || !add(total, count * sizeof(SegmentPtr)))) return SIZE_MAX;
        return total;
    }
    void resize(size_t n, uint8_t value = 0) { resize_impl(n, &value); }
    // resize() without the zero fill of what it adds (the fresh pages are not touched here): only for a caller that
    // writes every added byte before anything reads it (STRATA_PARK_ASYNC's background copy; upstream f73b3c86a)
    void resize_for_overwrite(size_t n) { resize_impl(n, nullptr); }
    void resize_impl(size_t n, const uint8_t* value) {
        if (n > size_) {
            const size_t held = size_;
            const bool growing = held != 0;
            size_t spare = 0;
            if (!segments_.empty() && segments_.back() && segments_.back().use_count() == 1)
                spare = segments_.back()->capacity() - segments_.back()->size();
            const size_t extend = std::min(n - size_, spare);
            const size_t extra = n - size_ - extend;
            segments_.reserve(segments_.size() + extra / segment_bytes + (extra % segment_bytes != 0));
            if (extend) {
                auto& back = *segments_.back();
                if (value) back.resize(back.size() + extend, *value);
                else back.resize(back.size() + extend);
                size_ += extend;
            }
            while (size_ < n) {
                const size_t count = std::min(segment_bytes, n - size_);
                const size_t previous = (segments_.empty() || !segments_.back()) ? 0 : segments_.back()->capacity();
                auto segment = std::make_shared<Segment>();
                segment->reserve(segment_capacity(count, previous, growing, held));
                if (value) segment->resize(count, *value);
                else segment->resize(count);
                segments_.push_back(std::move(segment));
                size_ += count;
                progress_beat();   // upstream #2049: zero-filling fresh pages is slow when the host is paging
            }
        } else {
            while (!segments_.empty() && size_ - segments_.back()->size() >= n) {
                size_ -= segments_.back()->size();
                segments_.pop_back();
            }
            if (size_ > n) {
                detach_segment(segments_.size() - 1);
                segments_.back()->resize(segments_.back()->size() - (size_ - n));
            }
            size_ = n;
        }
    }
    void pop_back() { resize(size_ - 1); }

    /// Share up to `prefix_bytes` of byte-identical leading blocks (granularity `block_bytes`) from `donor`.
    /// Splits `donor` once at `block_bytes` boundaries when needed so subsequent siblings reuse the same shared_ptr
    /// blocks in O(blocks) without copying. Returns total payload bytes now shared between `this` and `donor`.
    size_t share_prefix_blocks(ConversationBuffer& donor, size_t prefix_bytes, size_t block_bytes) {
        if (this == &donor || block_bytes == 0 || block_bytes > segment_bytes) return 0;
        const size_t limit = std::min({prefix_bytes, size_, donor.size_});
        const size_t n_blocks = limit / block_bytes;
        if (n_blocks == 0) return 0;

        // Verify byte-for-byte equality across the candidate blocks before sharing.
        size_t matching = 0;
        while (matching < n_blocks && range_equal(donor, matching * block_bytes, block_bytes)) ++matching;
        if (matching == 0) return 0;
        const size_t shared_bytes = matching * block_bytes;

        // Partition donor's first `shared_bytes` into exact `block_bytes` segments (no-op if already aligned).
        donor.partition_prefix(shared_bytes, block_bytes);

        // Rebuild this buffer: donor's shared leading blocks + this buffer's own tail past `shared_bytes`.
        std::vector<SegmentPtr> rebuilt;
        rebuilt.reserve(matching + segments_.size());
        for (size_t b = 0; b < matching; ++b) rebuilt.push_back(donor.segments_[b]);
        append_slice_from(*this, shared_bytes, size_ - shared_bytes, rebuilt);
        segments_ = std::move(rebuilt);
        return shared_bytes;
    }

    // fn(pointer, count, absolute_offset); false aborts a transfer immediately.
    template<class Fn> bool visit(size_t offset, size_t count, Fn fn) {
        if (offset > size_ || count > size_ - offset) return false;
        size_t begin = 0;
        for (size_t idx = 0; idx < segments_.size(); ++idx) {
            if (!count) break;
            const size_t seg_sz = segments_[idx]->size();
            const size_t end = begin + seg_sz;
            if (offset < end) {
                detach_segment(idx);
                const size_t n = std::min(count, end - offset);
                if (!fn(segments_[idx]->data() + offset - begin, n, offset)) return false;
                offset += n; count -= n;
            }
            begin = end;
        }
        return count == 0;
    }
    template<class Fn> bool visit(size_t offset, size_t count, Fn fn) const {
        if (offset > size_ || count > size_ - offset) return false;
        size_t begin = 0;
        for (const auto& segment : segments_) {
            if (!count) break;
            const size_t end = begin + segment->size();
            if (offset < end) {
                const size_t n = std::min(count, end - offset);
                if (!fn(segment->data() + offset - begin, n, offset)) return false;
                offset += n; count -= n;
            }
            begin = end;
        }
        return count == 0;
    }
    bool read(void* target, size_t offset, size_t count) const {
        return visit(offset, count, [&](const uint8_t* p, size_t n, size_t at) {
            std::memcpy(static_cast<uint8_t*>(target) + at - offset, p, n);
            return true;
        });
    }
    bool operator==(const ConversationBuffer& other) const {
        if (size_ != other.size_) return false;
        size_t a = 0, b = 0, x = 0, y = 0;
        while (a < segments_.size() && b < other.segments_.size()) {
            const auto& left = *segments_[a];
            const auto& right = *other.segments_[b];
            const size_t n = std::min(left.size() - x, right.size() - y);
            if (&left != &right || x != y) {
                if (std::memcmp(left.data() + x, right.data() + y, n) != 0) return false;
            }
            x += n; y += n;
            if (x == left.size()) { ++a; x = 0; }
            if (y == right.size()) { ++b; y = 0; }
        }
        return true;
    }

private:
    // value-initializes only when asked (resize's explicit fill value): resize_for_overwrite leaves the bytes alone
    template<class T> struct DefaultInit : std::allocator<T> {
        template<class U> struct rebind { using other = DefaultInit<U>; };
        DefaultInit() = default;
        template<class U> DefaultInit(const DefaultInit<U>&) noexcept {}
        template<class U> void construct(U* p) { ::new ((void*) p) U; }
        template<class U, class... A> void construct(U* p, A&&... a) { ::new ((void*) p) U(std::forward<A>(a)...); }
    };
    using Segment = std::vector<uint8_t, DefaultInit<uint8_t>>;
    using SegmentPtr = std::shared_ptr<Segment>;

    void detach_segment(size_t idx) {
        if (segments_[idx] && segments_[idx].use_count() > 1)
            segments_[idx] = std::make_shared<Segment>(*segments_[idx]);
    }
    bool range_equal(const ConversationBuffer& other, size_t offset, size_t count) const {
        if (offset > size_ || count > size_ - offset || offset > other.size_ || count > other.size_ - offset)
            return false;
        // Fast cursor comparison over both segmented layouts.
        size_t a = 0, b = 0, off_a = 0, off_b = 0;
        while (a < segments_.size() && off_a + segments_[a]->size() <= offset) off_a += segments_[a++]->size();
        while (b < other.segments_.size() && off_b + other.segments_[b]->size() <= offset)
            off_b += other.segments_[b++]->size();
        size_t x = offset - off_a, y = offset - off_b, left = count;
        while (left > 0 && a < segments_.size() && b < other.segments_.size()) {
            const auto& sa = *segments_[a];
            const auto& sb = *other.segments_[b];
            const size_t n = std::min({left, sa.size() - x, sb.size() - y});
            if (&sa != &sb || x != y) {
                if (std::memcmp(sa.data() + x, sb.data() + y, n) != 0) return false;
            }
            x += n; y += n; left -= n;
            if (x == sa.size()) { ++a; x = 0; }
            if (y == sb.size()) { ++b; y = 0; }
        }
        return left == 0;
    }
    static void append_slice_from(const ConversationBuffer& src, size_t offset, size_t count,
                                  std::vector<SegmentPtr>& out) {
        if (count == 0) return;
        size_t begin = 0;
        for (const auto& seg : src.segments_) {
            if (!count) break;
            const size_t end = begin + seg->size();
            if (offset < end) {
                const size_t take = std::min(count, end - offset);
                if (offset == begin && take == seg->size()) {
                    out.push_back(seg);
                } else {
                    auto copy = std::make_shared<Segment>();
                    copy->resize(take);
                    std::memcpy(copy->data(), seg->data() + (offset - begin), take);
                    out.push_back(std::move(copy));
                }
                offset += take; count -= take;
            }
            begin = end;
        }
    }
    void partition_prefix(size_t prefix_bytes, size_t block_bytes) {
        const size_t n_blocks = prefix_bytes / block_bytes;
        bool aligned = segments_.size() >= n_blocks;
        for (size_t i = 0; aligned && i < n_blocks; ++i) aligned = segments_[i]->size() == block_bytes;
        if (aligned) return;
        std::vector<SegmentPtr> out;
        out.reserve(n_blocks + segments_.size());
        for (size_t b = 0; b < n_blocks; ++b) {
            auto blk = std::make_shared<Segment>();
            blk->resize(block_bytes);
            read(blk->data(), b * block_bytes, block_bytes);
            out.push_back(std::move(blk));
        }
        append_slice_from(*this, prefix_bytes, size_ - prefix_bytes, out);
        segments_ = std::move(out);
    }

    // A fresh capture allocates exactly its payload. Later appends reserve
    // geometrically growing segments, bounded by 16 MiB. Small chat turns then
    // extend the final allocation instead of adding one transfer per turn.
    // The reserve is also bounded by an eighth of what the buffer held before
    // the append (at least 64 KiB): a parked conversation carries it in every
    // K/V buffer, and at up to 16 MiB each it came to 0.4-0.5 GB of a ~1 GB
    // conversation (Qwen3.8-Flash-Next), counted against the cache's budget.
    static size_t segment_capacity(size_t count, size_t previous, bool growing, size_t held) {
        if (!growing) return count;
        const size_t geometric = std::min(segment_bytes, std::max<size_t>(65536, std::min(previous, segment_bytes/2)*2));
        return std::max(count, std::min(geometric, std::max<size_t>(65536, held / 8)));
    }
    static bool add(size_t& n, size_t extra) {
        if (extra > SIZE_MAX - n) return false;
        n += extra;
        return true;
    }
    std::vector<SegmentPtr> segments_;
    size_t size_ = 0;
};

} // namespace strata::core
