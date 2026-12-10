// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// CPU-only ownership and matching policy for --serve's parked conversations.
// Token equality, image identity, and steering mode are all required for reuse.
#pragma once

#include "strata/core/conversation_buffer.hpp"
#include "strata/core/state_freeze.hpp"
#include "strata/platform/env.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <type_traits>
#include <unordered_set>
#include <utility>
#include <vector>

#if defined(__GLIBC__)
#include <malloc.h>
#endif

namespace strata::core {

/// Page-locks a host memory range against OS reclaim/swap and unlocks it. `lock` returns the bytes actually locked
/// (fewer than requested on partial success or refusal; the remainder stays pageable) and `unlock` releases the exact
/// range previously locked.
struct HostRangeLock {
    size_t (*lock)(const void* p, size_t bytes);
    void (*unlock)(const void* p, size_t bytes);
};

/// OS page-lock hook (`mlock` on Linux, dynamic working-set minimum + `VirtualLock` on Windows). Refusals and partial
/// locks are non-fatal: unlocked ranges stay pageable and stop reasons are rate-limited in the log.
extern const HostRangeLock kMlockRange;

/// Dynamic ceiling on total page-locked bytes for a parked conversation tier, re-read on each park from current host
/// memory (`sample_host_memory`, subtracting Linux CMA free pages) and the reserve floor (`max(reserve_bytes,
/// ram_reserve_bytes())`), bounded by `budget`.
size_t conversation_lock_cap(size_t budget, size_t already_locked, uint64_t reserve_bytes);

/// upstream 8c71c492 (#5697): hands the memory this process freed back to the system where the C library keeps it in
/// its heap (glibc: malloc_trim, every arena; freed pages inside the heap are released, not only its top).  MemAvailable,
/// which the RAM gates read, counts only what was handed back.  False where there is no such call (Windows, macOS, musl:
/// their allocators return large blocks on free).  Costs a walk over the heap's free chunks: call it when RAM is short.
inline bool release_free_heap() {
#if defined(__GLIBC__)
    ::malloc_trim(0);
    return true;
#else
    return false;
#endif
}

struct ConversationImageKey {
    int64_t start = 0;
    uint64_t hash = 0;
    bool operator==(const ConversationImageKey&) const = default;
};

inline bool orphan_image_splice_enabled() {
    const char* value = strata::env_get("ORPHAN_IMG_SPLICE");
    return value == nullptr || std::strcmp(value, "0") != 0;
}

struct ConversationCheckpoint {
    std::vector<int32_t> ids;
    std::vector<ConversationImageKey> imgs;
    std::vector<uint8_t> gdn, ple, tails, dead, block_pos;
    uint64_t used = 0; // upstream root-pinned/LRU checkpoint retention
    // STRATA_CKPT_VRAM_SLOTS: the tag of the device copy of `gdn` (0: none).  Set by conversation_checkpoint_save (and
    // the staged save), the only writers of a checkpoint's GDN bytes besides a whole copy, which keeps the tag.
    uint64_t dev_tag = 0;
    AsyncSnapshotHandle frozen;
    size_t frozen_bytes = 0;
    // A shared-prefix pin (the request key pin=N): this checkpoint is the read-only prefix many suffix queries branch
    // from, so retention never evicts it (conv_cache.hpp) and a parked conversation holding it stays parked.  A run-time
    // mark only: it is not in the session file, a request that pins the same prefix again sets it.
    bool pinned = false;
    // --reply-checkpoint-every: taken in a reply, between windows (a run-time mark too): the newest replaces the last.
    bool reply = false;
    // Ordinary layer-split checkpoints retain each device's running state.
    // Whole-session parking is currently single-GPU and rejects these parts.
    std::vector<ConversationCheckpoint> stage_parts;

    size_t bytes() const {
        size_t n = ids.capacity() * sizeof(int32_t) + imgs.capacity() * sizeof(ConversationImageKey) +
               gdn.capacity() + ple.capacity() + tails.capacity() + dead.capacity() + block_pos.capacity() +
               frozen_bytes + stage_parts.capacity() * sizeof(ConversationCheckpoint);
        for (const auto& part : stage_parts) n += part.bytes();
        return n;
    }
};

// Identity-layout K/V pages and completed indexer rows. For streamed layers the
// source is the authoritative host pool, NOT the replaceable VRAM slots.
struct ConversationKv {
    int format = 0;
    int64_t cells = 0, heads = 0, head_dim = 0, page_size = 0, pooled_rows = 0, idx_dim = 0;
    ConversationBuffer k, v, k_scale, v_scale, pooled;
    // STRATA_PARK_VRAM_MIB: the tag this layer's parts were recorded under in the park's VRAM slot (0: none).  Set by
    // conversation_kv_save; a restore that finds the slot copies from it instead of from the buffers above.
    uint64_t dev_tag = 0;
    // STRATA_PARK_VRAM_MIB: set while a background copy fills the buffers above from the slot; its deleter waits for
    // that copy and releases the slot.  This layer's own token (not shared): the layers outlive their image when they
    // are retained for the next park (ConversationCache::retain), and go in any order.  Last member: it goes before
    // any buffer.
    std::shared_ptr<void> pending;
    size_t bytes() const {
        return k.bytes() + v.bytes() + k_scale.bytes() + v_scale.bytes() + pooled.bytes();
    }
};

struct ConversationKvReuse {
    std::vector<ConversationKv> kv;
    // Original image extent for validation, and the earliest subsequent rewrite.
    int64_t captured_tokens = 0, unchanged_tokens = 0;
    // The conversation the image was captured from: a park reuses it only for the prefix it shares with the
    // conversation then in the main session (a batch slot may have replaced that session's K/V since; upstream #1503).
    std::vector<int32_t> ids;
    std::vector<ConversationImageKey> imgs{};
    uint64_t loop_tag = 0;
    size_t bytes() const {
        size_t n = kv.capacity() * sizeof(ConversationKv) + ids.capacity() * sizeof(int32_t) +
                   imgs.capacity() * sizeof(ConversationImageKey);
        for (const auto& layer : kv) n += layer.bytes();
        return n;
    }
};

// A branch that rewrites the prefix through a picture cannot supersede that picture's original KV.
inline bool conversation_keeps_images(const ConversationCheckpoint& old, const std::vector<int32_t>& ids,
                                      const std::vector<ConversationImageKey>& images) {
    if (!orphan_image_splice_enabled() || old.imgs.empty()) return true;
    const size_t through = (size_t) old.imgs.back().start + 1;
    return old.imgs.size() <= images.size() && std::equal(old.imgs.begin(), old.imgs.end(), images.begin()) &&
           through <= old.ids.size() && through <= ids.size() &&
           std::equal(old.ids.data(), old.ids.data() + through, ids.data());
}

struct ConversationDiskOrigin;

struct SavedConversation {
    std::shared_ptr<const ConversationDiskOrigin> disk_origin; // runtime provenance only
    // Runtime compatibility only; NOT a model/weights identity or disk schema.
    std::array<int64_t, 18> geometry{};
    // The session's layer carve the image was captured from (a session file records it; restore requires the same).
    int64_t layer_lo = 0, layer_hi = 0;
    ConversationCheckpoint live;
    std::vector<ConversationCheckpoint> checkpoints;
    std::vector<ConversationKv> kv; // main layers followed by the draft layer
    bool cvec = true;
    uint64_t loop_tag = 0; // flash_loop::state_tag (0 = no loop / pass-1 bypass)
    // STRATA_PARK_ASYNC: set while a background copy fills this image's K/V; its deleter waits for that copy, and as
    // one of the last members it runs before any buffer is freed (whichever copy of the image goes last)
    std::shared_ptr<void> pending;
    // STRATA_CKPT_ASYNC: the same for the background copy that fills `live.gdn` (the park's running state)
    std::shared_ptr<void> live_pending;

    /// Holds a pinned shared prefix (see ConversationCheckpoint::pinned): the parked-conversation budget keeps it.
    bool pinned() const {
        for (const auto& c : checkpoints) if (c.pinned) return true;
        return false;
    }

    size_t bytes() const {
        size_t n = live.bytes() + checkpoints.capacity() * sizeof(ConversationCheckpoint) +
                   kv.capacity() * sizeof(ConversationKv);
        for (const auto& c : checkpoints) n += c.bytes();
        for (const auto& k : kv) n += k.bytes();
        return n;
    }
};

template<class Token>
int64_t conversation_prefix(const ConversationCheckpoint& c, const std::vector<Token>& prompt,
                            const std::vector<ConversationImageKey>& images) {
    const size_t n = c.ids.size();
    // The last prompt token always starts the next verify window.
    if (n == 0 || n >= prompt.size() || !std::equal(c.ids.begin(), c.ids.end(), prompt.begin())) return 0;
    size_t j = 0;
    for (const auto& image : images) {
        if (image.start >= (int64_t) n) continue;
        if (j == c.imgs.size() || !(c.imgs[j] == image)) return 0;
        ++j;
    }
    if (j != c.imgs.size()) return 0;
    return (int64_t) n;
}

// #342: whether a conversation's live tokens or checkpoint chain hold the checkpoint `c` (tokens and images)
inline bool conversation_chain_holds(const ConversationCheckpoint& c, const std::vector<int32_t>& ids,
                                     const std::vector<ConversationImageKey>& images,
                                     const std::vector<ConversationCheckpoint>& checkpoints) {
    if (c.ids == ids && c.imgs == images) return true;
    for (const auto& k : checkpoints)
        if (k.ids == c.ids && k.imgs == c.imgs) return true;
    return false;
}

/// `c` holds the state `ids` (with `images`) describes, or a continuation of it: its tokens start with `ids` and its
/// pictures below ids.size() are exactly `images` (upstream 01e404c14: an idle batch slot need not park it again).
inline bool conversation_covers(const ConversationCheckpoint& c, const std::vector<int32_t>& ids,
                                const std::vector<ConversationImageKey>& images) {
    const size_t n = ids.size();
    if (n == 0 || c.ids.size() < n || !std::equal(ids.begin(), ids.end(), c.ids.begin())) return false;
    size_t j = 0;
    for (const auto& image : c.imgs) {
        if (image.start >= (int64_t) n) continue;
        if (j == images.size() || !(images[j] == image)) return false;
        ++j;
    }
    return j == images.size();
}

class ConversationCache {
public:
    /// Sentinel index returned by best() when the match comes from the dedicated protected head snapshot.
    static constexpr size_t kHeadIndex = SIZE_MAX - 1;
    /// Token granularity for copy-on-write KV block deduplication across parked conversations.
    static constexpr int64_t kCowBlockTokens = 1024;

    struct Match {
        size_t index = 0;
        int64_t tokens = 0;
        bool live = false;
        uint64_t serial = 0;   // the entry's identity; its index shifts when entries before it go
    };

    ConversationCache(size_t budget, size_t slots, int64_t min_tokens = 0)
        : budget_(budget), slots_(slots), min_tokens_(min_tokens) {}
    ~ConversationCache() { clear(); }
    ConversationCache(const ConversationCache&) = delete;
    ConversationCache& operator=(const ConversationCache&) = delete;
    bool enabled() const { return budget_ != 0 && slots_ != 0; }
    /// `--conversation-cache-min-tokens`: whether a conversation of this length is worth one of `slots`.  Every
    /// parked conversation costs a whole slot whatever its length, so a client that interleaves short side requests
    /// with one long conversation spends the cache on the side requests and evicts the long one (oldest first) -
    /// exactly the reuse it wanted.  0 parks every conversation, whatever its size.
    bool wants(int64_t tokens) const { return min_tokens_ <= 0 || tokens >= min_tokens_; }
    size_t bytes() const { return bytes_ + head_unique_bytes_ + reuse_.bytes(); }
    /// Host bytes saved by copy-on-write KV block sharing across parked entries and head snapshot.
    size_t cow_saved_bytes() const { return cow_saved_bytes_; }
    size_t size() const { return entries_.size(); }
    size_t evictions() const { return evictions_; }
    bool has_head() const { return head_entry_.has_value(); }
    const SavedConversation* head() const { return head_entry_ ? &*head_entry_ : nullptr; }
    void clear_head() {
        if (head_entry_) lock_image(*head_entry_, false);
        head_entry_.reset();
        head_serial_ = 0;
        recompute_bytes();
    }

    /// Page-locks parked K/V buffers while they stay parked, up to `cap` (or a callable `cap_of` re-read on each
    /// park), and unlocks them immediately on restore, eviction, replacement, or clear.
    void set_lock(const HostRangeLock* rl, size_t cap) {
        unlock_all();
        cap_of_ = [cap] { return cap; };
        range_lock_ = rl;
    }
    template <class CapOf, class = std::enable_if_t<std::is_invocable_r_v<size_t, CapOf>>>
    void set_lock(const HostRangeLock* rl, CapOf&& cap_of) {
        unlock_all();
        cap_of_ = std::forward<CapOf>(cap_of);
        range_lock_ = rl;
    }
    /// Enables OS page locking (`kMlockRange`) with a per-park ceiling read from current host RAM and `reserve_bytes`.
    void enable_default_lock(uint64_t reserve_bytes = uint64_t(2560) << 20);
    /// Total bytes of parked K/V currently page-locked.
    size_t locked_bytes() const { return locked_; }
    // the longest parked conversation, in tokens (--kv-grow keeps the K/V that long while it could be restored)
    int64_t longest_tokens() const {
        int64_t n = 0;
        for (const auto& e : entries_) n = std::max<int64_t>(n, (int64_t) e.live.ids.size());
        if (head_entry_) n = std::max<int64_t>(n, (int64_t) head_entry_->live.ids.size());
        return n;
    }

    // Retain only the restored K/V buffers, not duplicate running checkpoints.
    // This optimization never evicts a parked conversation to make itself fit.
    // `ids`: the conversation the K/V belongs to (take_reuse_for refuses it for any other; none: never reused).
    void retain(std::vector<ConversationKv>&& kv, int64_t tokens, std::vector<int32_t> ids = {},
                std::vector<ConversationImageKey> imgs = {}, uint64_t loop_tag = 0) {
        reuse_ = {};
        ConversationKvReuse candidate{std::move(kv), tokens, tokens, std::move(ids), std::move(imgs), loop_tag};
        const size_t used = bytes_ + head_unique_bytes_;
        if (enabled() && used <= budget_ && candidate.bytes() <= budget_ - used) reuse_ = std::move(candidate);
    }
    void limit_reuse(int64_t first_dirty) {
        reuse_.unchanged_tokens = std::min(reuse_.unchanged_tokens, first_dirty);
        if (reuse_.unchanged_tokens <= 0) reuse_ = {};
    }
    ConversationKvReuse take_reuse() { return std::exchange(reuse_, {}); }
    // The retained K/V for parking `live`: limited to the prefix `live` shares with the conversation it was captured
    // from, and nothing when they share none.  Without it a park after a batch slot gave its conversation back to the
    // main session wrote the restored conversation's K/V into the new one's image (upstream f8ff3420d, #1503).
    ConversationKvReuse take_reuse_for(const std::vector<int32_t>& live,
                                       const std::vector<ConversationImageKey>& imgs = {}, uint64_t loop_tag = 0) {
        ConversationKvReuse r = std::exchange(reuse_, {});
        if (r.loop_tag != loop_tag) return {};
        const size_t n = std::min(r.ids.size(), live.size());
        size_t same = 0;
        while (same < n && r.ids[same] == live[same]) ++same;
        size_t im = 0;
        while (im < imgs.size() && im < r.imgs.size() && imgs[im] == r.imgs[im]) ++im;
        if (im < imgs.size()) same = std::min(same, (size_t) imgs[im].start);
        if (im < r.imgs.size()) same = std::min(same, (size_t) r.imgs[im].start);
        r.unchanged_tokens = std::min(r.unchanged_tokens, (int64_t) same);
        if (r.unchanged_tokens <= 0) return {};
        return r;
    }
    /// A parked conversation holds this state already (its live tokens or one of its checkpoints start with `ids`,
    /// same pictures, same steering).  Read-only; no LRU effect.
    bool holds(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& images, bool cvec,
               uint64_t loop_tag = 0) const {
        auto covers_entry = [&](const SavedConversation& e) {
            if (e.cvec != cvec || e.loop_tag != loop_tag) return false;
            if (conversation_covers(e.live, ids, images)) return true;
            for (const auto& c : e.checkpoints)
                if (conversation_covers(c, ids, images)) return true;
            return false;
        };
        for (const auto& e : entries_)
            if (covers_entry(e)) return true;
        if (head_entry_ && covers_entry(*head_entry_)) return true;
        return false;
    }
    int64_t retained_tokens() const { return reuse_.kv.empty() ? 0 : reuse_.unchanged_tokens; }
    size_t retained_bytes() const { return reuse_.bytes(); }
    bool can_fit(size_t incoming, size_t held = 0) const {
        return enabled() && held <= budget_ && incoming <= budget_ - held &&
               entries_.size() < slots_ && bytes() <= budget_ - held - incoming;
    }

    template<class Token>
    Match best(const std::vector<Token>& prompt, const std::vector<ConversationImageKey>& images, bool cvec,
               uint64_t loop_tag = 0) const {
        Match best;
        // Ties prefer the most recently parked branch. The caller prefers its
        // already-active state when that offers the same prefix length.
        for (size_t i = entries_.size(); i-- > 0;) {
            const auto& e = entries_[i];
            if (e.cvec != cvec || e.loop_tag != loop_tag) continue;
            auto consider = [&](const ConversationCheckpoint& c, bool live) {
                const int64_t n = conversation_prefix(c, prompt, images);
                if (n > best.tokens) best = {i, n, live, serials_[i]};
            };
            consider(e.live, true);
            for (const auto& c : e.checkpoints) consider(c, false);
        }
        if (head_entry_ && head_entry_->cvec == cvec && head_entry_->loop_tag == loop_tag) {
            auto consider_head = [&](const ConversationCheckpoint& c) {
                const int64_t n = conversation_prefix(c, prompt, images);
                if (n > best.tokens) best = {kHeadIndex, n, false, head_serial_};
            };
            consider_head(head_entry_->live);
            for (const auto& c : head_entry_->checkpoints) consider_head(c);
        }
        return best;
    }

    SavedConversation take(size_t index) {
        SavedConversation out = std::move(entries_.at(index));
        lock_image(out, false);
        erase(index);
        recompute_bytes();
        return out;
    }

    // A checkpoint inside a parked conversation that a NEW conversation starts with - a sibling subagent sharing the
    // system prompt and tool list, a compacted history - is borrowed: restored from the entry, which stays parked.
    // take() would move the whole conversation into the session and the new request would overwrite everything after
    // that checkpoint, so the other conversation's next turn would read its history again.  A match on the entry's
    // live state or on its deepest checkpoint is the same conversation going on (the deepest one: its client
    // re-rendered the last reply), whose tail is stale: that is still taken.  So is a match that reaches a pinned
    // shared prefix (pin=N): a borrow copies the checkpoints up to the match, and taking it instead keeps one
    // conversation holding the pin, as pin=N expects.
    bool borrows(const Match& m) const {
        if (m.tokens <= 0 || m.live) return false;
        if (m.index == kHeadIndex) return head_entry_ && m.serial == head_serial_;
        if (m.index >= entries_.size() || serials_[m.index] != m.serial) return false;
        if (orphan_image_splice_enabled() && !entries_[m.index].live.imgs.empty() &&
            entries_[m.index].live.imgs.back().start >= m.tokens) return true;
        size_t deepest = 0;
        for (const auto& c : entries_[m.index].checkpoints) {
            if (c.pinned && (int64_t) c.ids.size() <= m.tokens) return false;
            if (!c.reply) deepest = std::max(deepest, c.ids.size());
        }
        return (size_t) m.tokens < deepest;
    }
    // The entry with this identity: its index (SIZE_MAX: gone), or the entry itself (nullptr: gone; the pointer is
    // valid until the cache changes).
    size_t index_of(uint64_t serial) const {
        for (size_t i = 0; i < entries_.size(); ++i)
            if (serials_[i] == serial) return i;
        return SIZE_MAX;
    }
    const SavedConversation* find(uint64_t serial) const {
        if (head_entry_ && serial == head_serial_) return &*head_entry_;
        const size_t i = index_of(serial);
        return i == SIZE_MAX ? nullptr : &entries_[i];
    }
    // While a borrowed entry (the donor) is being restored, parking the outgoing conversation must not evict or drop
    // it: guard() it.  When the outgoing image fits only without it, make_room refuses before evicting anything and
    // guard_blocked() says so: the caller then takes the entry as before, so the conversation that was active a
    // moment ago keeps its place.
    void guard(uint64_t serial) { guarded_ = serial; guard_blocked_ = false; }
    void unguard() { guarded_ = 0; }
    bool guard_blocked() const { return guard_blocked_; }
    size_t borrowed() const { return borrowed_; }
    void count_borrow() { ++borrowed_; }

    // Reserve before allocating a snapshot. held is an incoming image removed
    // with take() but still alive during the exchange; count it against RAM too.
    // `evicted`: receives the conversations pushed out (--conversation-save writes them, then frees them).
    bool make_room(size_t incoming, size_t held = 0, std::vector<SavedConversation>* evicted = nullptr) {
        const size_t hb = head_unique_bytes_;
        if (!enabled() || held > budget_ || hb > budget_ - held || incoming > budget_ - held - hb) return false;
        auto stays = [&](size_t i) { return entries_[i].pinned() || (guarded_ != 0 && serials_[i] == guarded_); };
        if (guarded_ != 0 && index_of(guarded_) != SIZE_MAX) {
            // with everything else gone, would it fit beside the entries that stay (the guarded donor, the protected
            // head snapshot and any pinned shared prefix)?  If not, evict nothing
            size_t kept = 0, kept_bytes = hb;
            for (size_t i = 0; i < entries_.size(); ++i)
                if (stays(i)) { ++kept; kept_bytes += entries_[i].bytes(); }
            if (kept >= slots_ || kept_bytes > budget_ - held - incoming) { guard_blocked_ = true; return false; }
        }
        if (bytes() > budget_ - held - incoming) reuse_ = {};
        while (!entries_.empty() && (entries_.size() >= slots_ || bytes_ + head_unique_bytes_ > budget_ - held - incoming)) {
            // the oldest entry that does not hold a pinned shared prefix leaves; with only pinned ones left the new
            // image does not fit (the caller skips parking it - the pinned prefix is what the queries come back to)
            if (!drop_oldest(evicted)) return false;
        }
        return true;
    }

    /// Candidate 8: park/replace a dedicated head snapshot (tools + system prompt) outside the normal LRU `slots_`.
    /// Normal conversation rotation never evicts it, while `budget_` is still strictly enforced.
    bool put_head(SavedConversation&& image, size_t held = 0, std::vector<SavedConversation>* evicted = nullptr) {
        deduplicate_kv_cow(image);
        const size_t n = incremental_bytes(image);
        if (!enabled() || held > budget_ || n > budget_ - held) return false;
        if (bytes_ + reuse_.bytes() > budget_ - held - n) reuse_ = {};
        if (bytes_ > budget_ - held - n) {
            size_t fixed = 0;
            for (size_t i = 0; i < entries_.size(); ++i)
                if (entries_[i].pinned() || (guarded_ != 0 && serials_[i] == guarded_)) fixed += entries_[i].bytes();
            if (fixed > budget_ - held - n) return false;
        }
        while (!entries_.empty() && bytes_ > budget_ - held - n) {
            if (!drop_oldest(evicted)) return false;
        }
        if (head_entry_) lock_image(*head_entry_, false);
        head_entry_ = std::move(image);
        head_serial_ = next_serial_++;
        recompute_bytes();
        lock_image(*head_entry_, true);
        return true;
    }

    // The parked conversation that has gone unused the longest, for the callers that free RAM one entry at a time and
    // read MemAvailable after each (the physical-RAM admission gate in generate.cpp).  upstream 8c71c492 (#5697): the
    // buffers' segments can come from the C library's heap, and free() hands back only the heap's top - an entry below a
    // newer one stayed resident and the gate read no change - so the freed memory is handed back here too
    // (release_free_heap).  make_room() drops entries without it: its room is for the image allocated right after, which
    // reuses that memory.  False when none can go (empty, or only entries that hold a pinned shared prefix are left).
    // `evicted`: as make_room's.
    bool evict_oldest(std::vector<SavedConversation>* evicted = nullptr) {
        if (!drop_oldest(evicted)) return false;
        release_free_heap();
        return true;
    }

    // #879 (upstream f332a855): every parked conversation (pinned ones too) and the retained K/V go - after
    // non-finite logits any of them may carry the poison.  Returns how many were parked.
    size_t clear() {
        const size_t n = entries_.size() + (head_entry_ ? 1u : 0u);
        unlock_all();
        entries_.clear();
        serials_.clear();
        bytes_ = 0;
        head_unique_bytes_ = 0;
        cow_saved_bytes_ = 0;
        reuse_ = {};
        head_entry_.reset();
        head_serial_ = 0;
        return n;
    }

    // The slot count, so a caller that evicts in a loop has a bound it did not invent.
    size_t slots() const { return slots_; }

    // #342: drop the parked entries an outgoing conversation (its live tokens and checkpoint chain) supersedes:
    // the same conversation a turn back, whose deepest turn-boundary checkpoint the outgoing chain still holds, so all it adds
    // is the tail the client rewrote (the reply as it was generated, before the next request re-rendered it) and
    // checkpoints older than that one.  A subagent's successive turns parked one such copy each, and make_room's
    // oldest-first eviction then pushed the parent conversation out after `slots` turns.  An entry without
    // checkpoints, or whose deepest checkpoint the outgoing chain does not hold (another conversation that only
    // shares the system prompt's root with it), is kept.  Returns how many were dropped.
    // #6833: an entry whose LIVE tokens are a prefix of (or equal to) `ids` (same pictures, same steering, no pinned
    // shared prefix) is superseded as well: the conversation only appends, so the longer snapshot serves every resume.
    bool live_extended_by(const SavedConversation& e, const std::vector<int32_t>& ids,
                          const std::vector<ConversationImageKey>& images) const {
        const size_t n = e.live.ids.size();
        if (n == 0 || n > ids.size() || e.pinned() || !std::equal(e.live.ids.begin(), e.live.ids.end(), ids.begin()))
            return false;
        size_t within = 0;
        for (const auto& m : images) if (m.start < (int64_t) n) ++within;
        if (within != e.live.imgs.size()) return false;
        for (const auto& k : e.live.imgs) {
            bool found = false;
            for (const auto& m : images) if (m == k) { found = true; break; }
            if (!found) return false;
        }
        return true;
    }
    size_t drop_superseded(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& images,
                           const std::vector<ConversationCheckpoint>& checkpoints, bool cvec,
                           std::vector<size_t>* dropped_tokens = nullptr, uint64_t loop_tag = 0) {
        size_t dropped = 0;
        for (size_t i = 0; i < entries_.size();) {
            const auto& e = entries_[i];
            const ConversationCheckpoint* deepest = nullptr;
            for (const auto& c : e.checkpoints)
                if (!c.reply && (!deepest || c.ids.size() > deepest->ids.size())) deepest = &c;
            if (e.cvec == cvec && e.loop_tag == loop_tag && conversation_keeps_images(e.live, ids, images) &&
                !(guarded_ != 0 && serials_[i] == guarded_) &&
                ((deepest && !deepest->ids.empty() &&
                  conversation_chain_holds(*deepest, ids, images, checkpoints)) ||
                 live_extended_by(e, ids, images))) {
                if (dropped_tokens) dropped_tokens->push_back(e.live.ids.size());
                lock_image(e, false);
                erase(i);
                ++dropped;
                continue;
            }
            ++i;
        }
        if (dropped > 0) recompute_bytes();
        superseded_ += dropped;
        return dropped;
    }
    // upstream c7a0cef13 (#4420): a batch slot's chain holds one checkpoint (the one its admission copied in), while the main
    // session's parked copy of the same conversation keeps the whole chain, the root at the end of an agent's system prompt among
    // them.  Parking the slot would drop that copy as superseded (above) and the root with it, and every sibling would read the
    // shared prefix again.  True when drop_superseded(ids, images, checkpoints, cvec) would drop an entry that has a checkpoint the
    // given chain does not hold.  Nothing is changed.
    bool supersedes_richer(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& images,
                           const std::vector<ConversationCheckpoint>& checkpoints, bool cvec,
                           uint64_t loop_tag = 0) const {
        for (size_t i = 0; i < entries_.size(); ++i) {
            const auto& e = entries_[i];
            const ConversationCheckpoint* deepest = nullptr;
            for (const auto& c : e.checkpoints)
                if (!c.reply && (!deepest || c.ids.size() > deepest->ids.size())) deepest = &c;
            if (e.cvec != cvec || e.loop_tag != loop_tag || !conversation_keeps_images(e.live, ids, images) ||
                !deepest || deepest->ids.empty() ||
                !conversation_chain_holds(*deepest, ids, images, checkpoints) || (guarded_ != 0 && serials_[i] == guarded_))
                continue;
            for (const auto& c : e.checkpoints)
                if (!conversation_chain_holds(c, ids, images, checkpoints)) return true;
        }
        return false;
    }
    size_t superseded() const { return superseded_; }
    const std::deque<SavedConversation>& entries() const { return entries_; }
    /// --conversation-cache-park-gain N: the longest parked entry this conversation's outgoing state supersedes, in
    /// tokens, 0 when it has none.  It is the entry drop_superseded() would remove, so the caller can tell whether a
    /// park now would only rewrite what a turn from now drops: the prefix such an entry holds is this conversation's
    /// prefix, and the conversation only appends, so the copy stays usable for the reuse it was made for.
    size_t parked_prefix_tokens(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& images,
                                const std::vector<ConversationCheckpoint>& checkpoints, bool cvec,
                                uint64_t loop_tag = 0) const {
        size_t longest = 0;
        for (const auto& e : entries_) {
            if (e.cvec != cvec || e.loop_tag != loop_tag || !conversation_keeps_images(e.live, ids, images)) continue;
            const ConversationCheckpoint* deepest = nullptr;
            for (const auto& c : e.checkpoints)
                if (!c.reply && (!deepest || c.ids.size() > deepest->ids.size())) deepest = &c;
            bool holds = deepest && !deepest->ids.empty() && deepest->ids == ids && deepest->imgs == images;
            for (const auto& k : checkpoints)
                if (deepest && !deepest->ids.empty() && !holds && k.ids == deepest->ids && k.imgs == deepest->imgs) holds = true;
            if (holds) longest = std::max(longest, deepest->ids.size());
            else if (live_extended_by(e, ids, images)) longest = std::max(longest, e.live.ids.size());
        }
        return longest;
    }

    bool put(SavedConversation&& image, size_t held = 0, std::vector<SavedConversation>* evicted = nullptr) {
        if (!enabled() || held > budget_) return false;
        deduplicate_kv_cow(image);
        const size_t n0 = incremental_bytes(image);
        if (n0 > budget_ - held) return false;   // make_room's refusal, before dropping anything
        drop_superseded(image.live.ids, image.live.imgs, image.checkpoints, image.cvec, nullptr, image.loop_tag);
        const size_t n = incremental_bytes(image);
        if (n > budget_ - held || !make_room(n, held, evicted)) return false;
        entries_.push_back(std::move(image));
        serials_.push_back(next_serial_++);
        recompute_bytes();
        lock_image(entries_.back(), true);
        return true;
    }

private:
    static int64_t common_prefix_with_images(const ConversationCheckpoint& a, const ConversationCheckpoint& b) {
        const size_t lim = std::min(a.ids.size(), b.ids.size());
        size_t n = 0;
        while (n < lim && a.ids[n] == b.ids[n]) ++n;
        size_t i = 0;
        while (i < a.imgs.size() && i < b.imgs.size() && a.imgs[i] == b.imgs[i]) ++i;
        if (i < a.imgs.size()) n = std::min(n, static_cast<size_t>(std::max<int64_t>(0, a.imgs[i].start)));
        if (i < b.imgs.size()) n = std::min(n, static_cast<size_t>(std::max<int64_t>(0, b.imgs[i].start)));
        return static_cast<int64_t>(n);
    }
    static void share_kv_layer(ConversationKv& dst, ConversationKv& src, int64_t common_tokens) {
        if (dst.format != src.format || dst.heads != src.heads || dst.head_dim != src.head_dim ||
            dst.page_size != src.page_size || dst.idx_dim != src.idx_dim) return;
        const int64_t usable_cells = std::min({common_tokens, dst.cells, src.cells});
        if (usable_cells < kCowBlockTokens) return;
        const int64_t blk_toks = dst.page_size > 0
                                     ? ((kCowBlockTokens + dst.page_size - 1) / dst.page_size) * dst.page_size
                                     : kCowBlockTokens;
        if (usable_cells < blk_toks) return;
        auto share_buf = [&](ConversationBuffer& d, ConversationBuffer& s, int64_t d_units, int64_t s_units,
                             int64_t usable_units, int64_t blk_units) {
            if (d.empty() || s.empty() || d_units <= 0 || s_units <= 0 || usable_units < blk_units) return;
            if (d.size() % static_cast<size_t>(d_units) != 0 || s.size() % static_cast<size_t>(s_units) != 0) return;
            const size_t stride = d.size() / static_cast<size_t>(d_units);
            if (stride == 0 || stride != s.size() / static_cast<size_t>(s_units)) return;
            const size_t blk_bytes = static_cast<size_t>(blk_units) * stride;
            const size_t pref_bytes = static_cast<size_t>(usable_units) * stride;
            d.share_prefix_blocks(s, pref_bytes, blk_bytes);
        };
        share_buf(dst.k, src.k, dst.cells, src.cells, usable_cells, blk_toks);
        share_buf(dst.v, src.v, dst.cells, src.cells, usable_cells, blk_toks);
        share_buf(dst.k_scale, src.k_scale, dst.cells, src.cells, usable_cells, blk_toks);
        share_buf(dst.v_scale, src.v_scale, dst.cells, src.cells, usable_cells, blk_toks);
        if (dst.pooled_rows > 0 && src.pooled_rows > 0 && dst.cells > 0 && src.cells > 0) {
            const int64_t idx_blk = std::max<int64_t>(1, dst.cells / std::max<int64_t>(1, dst.pooled_rows));
            if (idx_blk == std::max<int64_t>(1, src.cells / std::max<int64_t>(1, src.pooled_rows))) {
                const int64_t usable_rows = std::min({usable_cells / idx_blk, dst.pooled_rows, src.pooled_rows});
                const int64_t blk_rows = std::max<int64_t>(1, blk_toks / idx_blk);
                share_buf(dst.pooled, src.pooled, dst.pooled_rows, src.pooled_rows, usable_rows, blk_rows);
            }
        }
    }
    void deduplicate_kv_cow(SavedConversation& incoming) {
        if (incoming.kv.empty() || incoming.pending || incoming.live.ids.size() < static_cast<size_t>(kCowBlockTokens))
            return;
        SavedConversation* best_donor = nullptr;
        int64_t best_common = kCowBlockTokens - 1;
        auto consider = [&](SavedConversation& cand) {
            if (cand.pending || cand.cvec != incoming.cvec || cand.loop_tag != incoming.loop_tag ||
                cand.kv.size() != incoming.kv.size()) return;
            const int64_t common = common_prefix_with_images(incoming.live, cand.live);
            if (common > best_common) {
                best_common = common;
                best_donor = &cand;
            }
        };
        if (head_entry_) consider(*head_entry_);
        for (auto& e : entries_) consider(e);
        if (!best_donor) return;
        // Unlock donor while its prefix segments may be split into block_bytes chunks, then re-lock.
        lock_image(*best_donor, false);
        for (size_t l = 0; l < incoming.kv.size(); ++l) {
            if (incoming.kv[l].pending || best_donor->kv[l].pending) continue;
            share_kv_layer(incoming.kv[l], best_donor->kv[l], best_common);
        }
        lock_image(*best_donor, true);
    }
    static size_t image_account_bytes(const SavedConversation& e, std::unordered_set<const void*>& seen,
                                      size_t* saved_out = nullptr) {
        size_t n = e.live.bytes() + e.checkpoints.capacity() * sizeof(ConversationCheckpoint) +
                   e.kv.capacity() * sizeof(ConversationKv);
        for (const auto& c : e.checkpoints) n += c.bytes();
        auto add_buf = [&](const ConversationBuffer& b) {
            n += b.directory_bytes();
            b.visit_segments([&](const void* ptr, size_t cap) {
                if (seen.insert(ptr).second) n += cap;
                else if (saved_out) *saved_out += cap;
            });
        };
        for (const auto& l : e.kv) {
            add_buf(l.k); add_buf(l.v); add_buf(l.k_scale); add_buf(l.v_scale); add_buf(l.pooled);
        }
        return n;
    }
    size_t incremental_bytes(const SavedConversation& incoming) const {
        std::unordered_set<const void*> seen;
        for (const auto& e : entries_) image_account_bytes(e, seen);
        if (head_entry_) image_account_bytes(*head_entry_, seen);
        return image_account_bytes(incoming, seen);
    }
    void recompute_bytes() {
        std::unordered_set<const void*> seen;
        size_t ent = 0, saved = 0;
        for (const auto& e : entries_) ent += image_account_bytes(e, seen, &saved);
        size_t hd = head_entry_ ? image_account_bytes(*head_entry_, seen, &saved) : 0;
        bytes_ = ent;
        head_unique_bytes_ = hd;
        cow_saved_bytes_ = saved;
    }

    template <class Fn>
    static void each_kv_range(const SavedConversation& e, Fn fn) {
        auto one = [&fn](const ConversationBuffer& b) {
            if (b.empty()) return;
            b.visit(0, b.size(), [&](const uint8_t* p, size_t n, size_t) { fn(p, n); return true; });
        };
        for (const auto& l : e.kv) { one(l.k); one(l.v); one(l.k_scale); one(l.v_scale); one(l.pooled); }
    }
    void lock_image(const SavedConversation& e, bool on) {
        if (range_lock_ == nullptr) return;
        if (on) {
            const size_t cap = cap_of_ ? cap_of_() : 0;
            each_kv_range(e, [&](const void* p, size_t n) {
                auto it = locked_ranges_.find(p);
                if (it != locked_ranges_.end()) {
                    ++it->second.second;
                    return;
                }
                if (locked_ >= cap) return;
                const size_t ask = std::min(n, cap - locked_);
                const size_t got = range_lock_->lock(p, ask);
                if (got == 0) return;
                locked_ranges_[p] = {got, 1};
                locked_ += got;
            });
            return;
        }
        each_kv_range(e, [&](const void* p, size_t) {
            const auto it = locked_ranges_.find(p);
            if (it == locked_ranges_.end()) return;
            if (it->second.second > 1) {
                --it->second.second;
                return;
            }
            range_lock_->unlock(p, it->second.first);
            locked_ = locked_ > it->second.first ? locked_ - it->second.first : 0;
            locked_ranges_.erase(it);
        });
    }
    void unlock_all() {
        if (range_lock_ == nullptr) return;
        for (const auto& e : entries_) lock_image(e, false);
        if (head_entry_) lock_image(*head_entry_, false);
    }
    // evict_oldest() without handing the memory back (make_room's loop):
    // Cost-aware, starvation-preventing eviction scored by (tier, token_len / (age + 1)), breaking ties oldest-first.
    bool drop_oldest(std::vector<SavedConversation>* evicted = nullptr) {
        size_t victim = SIZE_MAX;
        int victim_tier = 0;
        double victim_score = 0.0;
        for (size_t i = 0; i < entries_.size(); ++i) {
            if (entries_[i].pinned() || (guarded_ != 0 && serials_[i] == guarded_)) continue;
            int tier = 0;
            for (const auto& c : entries_[i].checkpoints) {
                if (!c.reply && !c.ids.empty()) {
                    tier = 1;
                    break;
                }
            }
            const uint64_t age = next_serial_ > serials_[i] ? (next_serial_ - serials_[i]) : 0;
            const double tok_len = (double) std::max<size_t>(1, entries_[i].live.ids.size());
            const double score = tok_len / (double) (age + 1);
            if (victim == SIZE_MAX || tier < victim_tier || (tier == victim_tier && score < victim_score)) {
                victim = i;
                victim_tier = tier;
                victim_score = score;
            }
        }
        if (victim == SIZE_MAX) return false;
        lock_image(entries_[victim], false);
        if (evicted) evicted->push_back(std::move(entries_[victim]));
        erase(victim);
        recompute_bytes();
        ++evictions_;
        return true;
    }
    void erase(size_t index) {
        entries_.erase(entries_.begin() + (std::ptrdiff_t) index);
        serials_.erase(serials_.begin() + (std::ptrdiff_t) index);
    }
    size_t head_bytes() const { return head_unique_bytes_; }
    size_t budget_ = 0, slots_ = 0, bytes_ = 0, head_unique_bytes_ = 0, cow_saved_bytes_ = 0;
    size_t evictions_ = 0, superseded_ = 0, borrowed_ = 0;
    int64_t min_tokens_ = 0;   // --conversation-cache-min-tokens: 0 parks every conversation, whatever its size
    const HostRangeLock* range_lock_ = nullptr;
    std::function<size_t()> cap_of_;
    size_t locked_ = 0;
    std::map<const void*, std::pair<size_t, size_t>> locked_ranges_;
    std::deque<SavedConversation> entries_; // least recently active first
    std::deque<uint64_t> serials_;          // entries_[i]'s identity, never reused
    std::optional<SavedConversation> head_entry_;   // Candidate 8: protected tools+system head slot outside slots_
    uint64_t head_serial_ = 0;
    uint64_t next_serial_ = 1, guarded_ = 0;
    bool guard_blocked_ = false;
    ConversationKvReuse reuse_;
};

} // namespace strata::core
