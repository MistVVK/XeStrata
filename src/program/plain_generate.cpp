// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/program/plain_generate.cpp - `strata generate` for the models of plain_model.hpp (Ornith-1.5, llm-jp-4.1).
//
//     strata --native MODEL.gguf --tokens 1,2,3 [options: plain_usage, --help]
//
// The prompt runs in chunks of up to N tokens through the batched products (--prompt-chunk, default from the VRAM
// tier; 0: in windows of up to T tokens), then one token a window (--spec: the pending token and the MTP layer's
// drafts, the accepted ones emitted together).  stdout gets one line,
// `tokens: a,b,c`, the generated ids; --dump-logits writes the logits each generated token was chosen from, n_vocab
// floats a row.  The report goes to stderr.
#include "strata/program/batch_prefill.hpp"
#include "strata/program/message_boundary.hpp"
#include "strata/program/conv_cache.hpp"
#include "strata/program/plain_generate.hpp"
#include "strata/program/batch_groups.hpp"
#include "strata/program/option_scope.hpp"
#include "strata/program/done_line.hpp"
#include "strata/program/gen_keys.hpp"
#include "strata/program/id_list.hpp"
#include "strata/program/info_line.hpp"
#include "strata/program/media_cache.hpp"
#include "strata/program/shared_options.hpp"
#include "strata/program/vision_loan_cmd.hpp"

#include "strata/core/vision.hpp"
#include "strata/core/flex_wss.hpp"

#include "strata/artifact/gguf_reader.hpp"
#include "strata/artifact/strata_manifest.hpp"
#include "strata/artifact/rad_reader.hpp"
#include "strata/artifact/yskn.hpp"
#include "strata/core/session_save_reclaim.hpp"
#include "strata/core/conversation_cache.hpp"
#include "strata/core/kv_grow_hold.hpp"
#include "strata/core/conversation_disk.hpp"
#include "strata/core/conversation_memory.hpp"
#include "strata/core/prefix_cache.hpp"
#include "strata/core/coupled_draft.hpp"
#include "strata/core/device.hpp"
#include "strata/core/ernie5_5_layout.hpp"
#include "strata/core/grammar.hpp"
#include "strata/core/no_repeat_ngram.hpp"
#include "strata/core/script_guard.hpp"
#include "strata/core/logit_bias.hpp"
#include "strata/core/dflash2.hpp"
#include "strata/core/dfly2.hpp"
#include "strata/core/bdraft2_runner.hpp"
#include "strata/core/rad_dflash2_runner.hpp"
#include "strata/core/window_rows.hpp"
#include "strata/core/plain_model.hpp"
#include "strata/core/remote_experts.hpp"
#include "strata/core/auto_pick.hpp"
#include "strata/core/runtime.hpp"
#include "strata/core/kernel_spill.hpp"
#include "strata/core/control_vector.hpp"
#include "strata/core/stdin_lines.hpp"
#include "strata/spec/ngram_chain.hpp"
#include "strata/core/watchdog.hpp"
#include "strata/core/window_rows.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/cvec.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/rope_scaling.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/platform/aux_cpus.hpp"
#include "strata/platform/memory.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/prefill/moe_mmq.hpp"
#include "strata/prefill/prefill.hpp"
#include "strata/spec/copy_edit.hpp"
#include "strata/spec/draft_policy.hpp"
#include "strata/spec/draft_probe.hpp"
#include "strata/spec/drafter_policy.hpp"
#include "strata/spec/spec_tree.hpp"
#include "strata/spec/suffix_drafter.hpp"
#include "strata/spec/static_drafter.hpp"
#include "strata/spec/wide_copy.hpp"
#include "strata/spec/window_rule.hpp"
#include "strata/platform/downgrade.hpp"
#include "strata/platform/env.hpp"
#include "strata/platform/process.hpp"
#include "strata/platform/replace.hpp"
#include "strata/platform/thread_name.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <chrono>
#include <cerrno>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#include <io.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif
#if defined(__linux__)
#include <dirent.h>
#endif

namespace strata::program {
namespace {

using Clock = std::chrono::steady_clock;

bool parse_ids(std::string_view text, std::vector<int32_t>& out) {
    return strata::program::parse_id_list(text, out, strata::program::IdListForm::Text);
}

// The model's architecture, from its first shard's metadata (or .strata v1.1 manifest); empty when it has none.
// Throws when the file cannot be opened (missing, unreadable, or refused by the reader, as a GGUF or .strata with
// bytes after its data).
std::string architecture(const std::string& path) {
    if (std::filesystem::is_directory(path) && strata::core::ernie5_5::is_ernie5_5_dir(path)) return "ernie5_5_moe";
    if (std::filesystem::is_directory(path) && strata::is_suzume_safetensors_dir(path)) return "suzume";
    if (strata::artifact::is_strata_file(path)) {
        strata::artifact::StrataFileReader rd;
        strata::artifact::StrataManifest man;
        std::string err;
        if (!rd.open(path, err)) throw std::runtime_error(err);
        if (!strata::artifact::parse_strata_manifest(rd.manifest_json(), man, err)) return "inkling2_loop";
        if (man.arch.empty() || man.arch == "inkling2") return "inkling2_loop";
        return man.arch;
    }
    if (strata::artifact::is_yskn_text_file(path)) return "inkling2_loop";   // a .yskn v2 Inkling-2-Mini text model
    if (strata::rad::RadReader::probe(path) || strata::rad::RadReader::probe_mix(path)) {
        strata::rad::RadReader rd;
        std::string err;
        if (!rd.open(path, err)) throw std::runtime_error(err);
        std::string a(rd.arch_id());
        if (a.empty()) {
            if (const char* s = rd.get_s("general.architecture")) a = s;
        }
        return a == "inkling2" ? std::string("inkling2_loop") : a;
    }
    const GgufModel m = GgufModel::open(path);
    const MetaValue* a = m.meta().get("general.architecture");
    if (a == nullptr || a->type != MetaType::STRING) return std::string();
    return a->s == "inkling2" ? std::string("inkling2_loop") : a->s;
}

bool is_ernie_arch(const std::string& arch) {
    return arch == "ernie55" || arch == "ernie5_5" || arch == "ernie5_5_moe";
}

// Whether the model has no experts (a dense model): its structure, read from the GGUF's expert_count before the
// load, so the dense products' W8A8 choice (Gemm::llm_w8a8) and the int8 library it may load land before the
// weights take the room.  A key it does not carry reads as 0 (a dense model's, model_spec.hpp).
bool dense_gguf(const std::string& path, const std::string& arch) {
    if (arch.empty() || is_ernie_arch(arch) || arch == "suzume" || strata::artifact::is_strata_file(path) ||
        strata::artifact::is_yskn_text_file(path) || strata::rad::RadReader::probe(path) ||
        strata::rad::RadReader::probe_mix(path))
        return false;
    try {
        const GgufModel m = GgufModel::open(path);
        const MetaValue* e = m.meta().get(arch + ".expert_count");
        if (e == nullptr && arch == "inkling2_loop") e = m.meta().get("inkling2.expert_count");
        return e == nullptr || (e->is_num() && e->u == 0);
    } catch (const std::exception&) {
        return false;
    }
}

// The tokens that end a generation: the GGUF's end-of-sequence, end-of-turn and end-of-message tokens it names
std::vector<int32_t> eos_tokens(const std::string& path) {
    std::vector<int32_t> ids;
    if (std::filesystem::is_directory(path) && strata::core::ernie5_5::is_ernie5_5_dir(path)) return {2, 8};
    if (std::filesystem::is_directory(path) && strata::is_suzume_safetensors_dir(path)) {
        std::ifstream f(std::filesystem::path(path) / "config.json", std::ios::binary);
        const std::string cfg((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        strata::ModelSpec spec;
        std::string err;
        if (strata::read_suzume_config_json(cfg, spec, err)) return {spec.suzume_eos_token_id};
        return {3};
    }
    if (strata::artifact::is_strata_file(path)) {
        strata::artifact::StrataFileReader rd;
        strata::artifact::StrataManifest man;
        std::string err;
        if (rd.open(path, err) && strata::artifact::parse_strata_manifest(rd.manifest_json(), man, err)) {
            if (man.eos_token_id >= 0) ids.push_back(man.eos_token_id);
            if (man.eot_token_id >= 0 && man.eot_token_id != man.eos_token_id) ids.push_back(man.eot_token_id);
        }
        return ids;
    }
    if (strata::artifact::is_yskn_text_file(path)) {
        // the config.json beside a .yskn model (the converter copies the model's), its eos_token_id: one id or a list
        std::ifstream f(std::filesystem::path(path).parent_path() / "config.json", std::ios::binary);
        const std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        try {
            strata::artifact::manifest_detail::JsonParser p{text.data(), text.size(), 0};
            const auto root = p.parse_val();
            if (const auto* v = root.get("eos_token_id")) {
                if (v->kind == strata::artifact::manifest_detail::JsonVal::Arr) {
                    for (const auto& x : v->av) ids.push_back((int32_t) x.as_i64(-1));
                } else {
                    ids.push_back((int32_t) v->as_i64(-1));
                }
            }
        } catch (const std::exception&) {
            ids.clear();   // no config.json (or one the parser does not take): no stop ids to add
        }
        ids.erase(std::remove(ids.begin(), ids.end(), -1), ids.end());
        return ids;
    }
    if (strata::rad::RadReader::probe(path) || strata::rad::RadReader::probe_mix(path)) {
        strata::rad::RadReader rd;
        std::string err;
        if (rd.open(path, err) && rd.vocab()) {
            const auto& vh = *rd.vocab().hdr;
            if (vh.eos >= 0 && static_cast<uint32_t>(vh.eos) < vh.n_tokens) ids.push_back(vh.eos);
            if (vh.eot >= 0 && static_cast<uint32_t>(vh.eot) < vh.n_tokens &&
                std::find(ids.begin(), ids.end(), vh.eot) == ids.end())
                ids.push_back(vh.eot);
        }
        return ids;
    }
    try {
        const GgufModel m = GgufModel::open(path);
        for (const char* key :
             {"tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id"}) {
            const MetaValue* v = m.meta().get(key);
            if (v != nullptr && v->is_num() &&
                std::find(ids.begin(), ids.end(), (int32_t) v->u) == ids.end())
                ids.push_back((int32_t) v->u);
        }
    } catch (const std::exception&) {
        return {};   // an unreadable file has no stop ids to add; loading it reports why
    }
    return ids;
}

// The id of the token spelled `text` in the GGUF's vocabulary, -1 when it has none
int32_t token_id(const std::string& path, const char* text) {
    if (strata::artifact::is_strata_file(path) || strata::artifact::is_yskn_text_file(path)) return -1;
    if (strata::rad::RadReader::probe(path) || strata::rad::RadReader::probe_mix(path)) {
        strata::rad::RadReader rd;
        std::string err;
        if (!rd.open(path, err) || !rd.vocab() || text == nullptr) return -1;
        const auto& v = rd.vocab();
        const std::string_view needle(text);
        for (uint32_t i = 0; i < v.hdr->n_tokens; ++i) {
            if (std::string_view(rd.str(v.tok_text[i])) == needle) return static_cast<int32_t>(i);
        }
        return -1;
    }
    try {
        return (int32_t) GgufModel::open(path).meta().string_index("tokenizer.ggml.tokens", text);
    } catch (const std::exception&) {
        return -1;   // an unreadable file has no such token; loading it reports why
    }
}

// FNV-1a over `n` bytes, from `h`
uint64_t fnv1a(const void* p, size_t n, uint64_t h = 1469598103934665603ull) {
    for (size_t i = 0; i < n; ++i) h = (h ^ static_cast<const uint8_t*>(p)[i]) * 1099511628211ull;
    return h;
}

}  // namespace

// `--serve` for these models: generate.cpp's --serve protocol (server.py's StrataEngine).  READY <context> stop; then
// `GEN <max_new> [temperature=F top_p=F top_k=N min_p=F seed=N] <ids>` -> RESUME <reused>, one `T <id>` a token, DONE
// (generate.cpp's fields); with --vision `GENI <max_new> [keys] <embeddings file> <ids>` the same with pictures (their
// rows in place of the <|image_pad|> tokens, generate.cpp's format and positions); STOP ends a request, QUIT the
// engine; SAVE / RESTORE <path> a session file.  The commands of Qwen3.8-Flash-Next's engine this one has no part for
// (BGEN) answer ERR; VRAM needs --vram-elastic.  The conversation's tokens stay read between requests: a request that
// starts with them reads only what follows (a model with a recurrent state only when it extends them all; else it
// starts over, or from the conversation cache).
namespace {

// Reserve the wider tap and verifier buffers before loading where the DFlash2 start probe can compare both blocks.
bool wants_wide_window(const strata::core::PlainOptions& opt, bool serve) {
    if (!serve || (opt.draft != "auto" && opt.draft != "dflash2") || opt.draft_model.empty() ||
        !opt.split_at.empty() || opt.split_auto || opt.batch_slots != 0 || opt.cpu || opt.pipeline_windows >= 2 ||
        !strata::spec::probe_enabled() ||
        std::filesystem::path(opt.draft_model).extension() == ".yskn" ||
        strata::rad::RadReader::probe(opt.draft_model) || strata::rad::RadReader::probe_mix(opt.draft_model))
        return false;
    strata::core::Dflash2Drafter::PackShape shape;
    std::string err;
    return strata::core::Dflash2Drafter::read_shape(opt.draft_model, shape, err);
}

// The K/V cache's format, as --kv names it
const char* kv_name(const strata::core::PlainOptions& o) {
    return o.kv_i4r == 4 ? "i4r" : o.kv_i4r == 5 ? "k5v4" : o.kv_i4r == 6 ? "i6r"
         : o.kv_tcq == 4 ? "tcq4" : o.kv_tcq == 5 ? "tcq5" : o.kv_q4 == 1 ? "q4_0" : o.kv_q4 == 2 ? "k8v4"
         : o.kv_int8 ? "int8" : "fp16";
}

// The conversation cache (--conversation-cache-mib, sized from the free RAM by default as Qwen3.8-Flash-Next's, #3493):
// conversations set aside
// in RAM, each its tokens and the state they left (PlainModel::save_state), so a client that comes back to one reads
// only what it added.  A request takes the live state or a parked one, whichever holds the longer start of it (with a
// recurrent state, all of the conversation's tokens); the live one is parked before another takes its place, the
// least recently used one dropped past the slots or the budget, or when the RAM left would fall under the floor.
// --prompt-cache: a model with a recurrent state cannot cut it back to a prefix, so a request that takes a conversation
// up short of its end (the next turn after a reply the client renders otherwise, an edited message, a new chat on the
// same system prompt) would read all of it again.  So the prompt is read in parts and the recurrent states are copied
// out where a next request may come back: at the start of the new assistant turn (the last turn token), at the end of
// a system prompt of --prompt-cache-root tokens or more (the first), every --prompt-cache-every tokens and at a
// request's pin=N.  Such a checkpoint and the K/V cells below it, which still hold its tokens, are the state there
// (Qwen3.8-Flash-Next's ConvCheckpoint).  A model without a recurrent state needs none: any prefix's cells serve.
struct Checkpoint {
    int64_t len = 0;
    std::shared_ptr<const strata::core::PlainModel::Snapshot> snap;   // shared with the conversation's parked copies
    uint64_t used = 0;            // the LRU clock: taken or resumed from
    bool root = false, pinned = false;
    bool tail = false;            // --prompt-cache-tail's: the first to leave
    bool reply = false;           // --reply-checkpoint-every's: in a reply, the newest kept
};

struct ConversationCache {
    ConversationCache() = default;
    ~ConversationCache() { clear_all(); }
    ConversationCache(const ConversationCache&) = delete;
    ConversationCache& operator=(const ConversationCache&) = delete;
    int64_t budget = -1;          // bytes; 0: off, -1: not given (plain_main sizes it, core's auto_conversation_cache_mib)
    int slots = 9999;             // --conversation-cache-slots; the default leaves it to the budget
    int64_t min_free = 2560ll << 20;
    int checkpoints = 6;          // --prompt-cache N: a conversation's checkpoints (0: none)
    int64_t every = 16384;        // --prompt-cache-every N fresh tokens (0: none)
    int64_t reply_every = 512;    // --reply-checkpoint-every N tokens of a reply (0: none)
    int64_t root = 2048;          // --prompt-cache-root N: the system prompt's checkpoint from N tokens (0: none)
    int32_t turn = -2;            // --turn-token ID; -2: the vocabulary's <|im_start|>, else <|start|>
    int32_t tail_role = -1;       // --tail-role-token ID: a turn of this role right before the last stays out of it
    bool tail = false;            // --prompt-cache-tail: one more near the prompt's end
    bool spread = false;          // --prompt-cache-spread: the kept ones thin out back from the newest
    int64_t min_tokens = 0;       // --conversation-cache-min-tokens: park only conversations of this many tokens
    int64_t park_gain = 0;        // --conversation-cache-park-gain: ... and N tokens past the copy they supersede
    int64_t short_read = -1;      // --short-read N: fresh reads of up to N tokens through the windows (-1: --max-t)
    bool save_reclaim = false;    // --session-save-reclaim: a SAVE short of RAM lets the parked ones go
    struct Entry {
        std::vector<int32_t> ids;
        strata::core::PlainModel::Snapshot snap;
        std::vector<Checkpoint> checks;
        std::shared_ptr<const strata::core::ConversationDiskOrigin> disk_origin{};
    };
    std::list<Entry> parked;      // most recent first
    std::optional<Entry> head;    // Candidate 8: protected system-prompt/tools snapshot outside LRU slots
    size_t evictions = 0;
    size_t locked = 0;
    std::map<const void*, size_t> locked_ranges;
    template <class Fn>
    static void each_snap_range(const strata::core::PlainModel::Snapshot& s, Fn fn) {
        if (s.frozen.empty()) {
            for (const auto& part : s.parts)
                if (!part.empty()) fn(part.data(), part.size());
            return;
        }
        // Only lock handles whose background D2H copy has published ReadyHost; FrozenInVram handles are still being
        // resized/filled by the worker thread and are picked up by lock_ready() once ready.
        for (const auto& h : s.frozen) {
            if (h.state() != strata::core::FreezeState::ReadyHost) continue;
            for (const auto& part : h.host_parts())
                if (!part.empty()) fn(part.data(), part.size());
        }
    }
    void lock_entry(const Entry& e) {
        if (budget <= 0) return;
        const size_t cap = strata::core::conversation_lock_cap(
            static_cast<size_t>(budget), locked, static_cast<uint64_t>(std::max<int64_t>(0, min_free)));
        each_snap_range(e.snap, [&](const void* p, size_t n) {
            if (locked >= cap || locked_ranges.count(p) != 0) return;
            const size_t ask = std::min(n, cap - locked);
            const size_t got = strata::core::kMlockRange.lock(p, ask);
            if (got == 0) return;
            locked_ranges[p] = got;
            locked += got;
        });
    }
    void unlock_entry(const Entry& e) {
        each_snap_range(e.snap, [&](const void* p, size_t) {
            const auto it = locked_ranges.find(p);
            if (it == locked_ranges.end()) return;
            strata::core::kMlockRange.unlock(p, it->second);
            locked = locked > it->second ? locked - it->second : 0;
            locked_ranges.erase(it);
        });
    }
    void lock_ready() {
        if (budget <= 0) return;
        for (const Entry& e : parked) lock_entry(e);
        if (head) lock_entry(*head);
    }
    void push_parked(Entry&& e) {
        parked.push_front(std::move(e));
        lock_entry(parked.front());
    }
    void pop_parked_back() {
        if (parked.empty()) return;
        unlock_entry(parked.back());
        parked.pop_back();
    }
    Entry take_parked_back() {
        unlock_entry(parked.back());
        Entry out = std::move(parked.back());
        parked.pop_back();
        return out;
    }
    std::list<Entry>::iterator erase_parked(std::list<Entry>::iterator it) {
        unlock_entry(*it);
        return parked.erase(it);
    }
    void clear_head() {
        if (head) {
            unlock_entry(*head);
            head.reset();
        }
    }
    void clear_all() {
        for (const Entry& e : parked) unlock_entry(e);
        parked.clear();
        clear_head();
    }
    static int64_t entry_bytes(const Entry& e) {
        int64_t n = (int64_t) e.snap.bytes();
        for (const Checkpoint& c : e.checks) n += (int64_t) c.snap->bytes();
        return n;
    }
    int64_t longest() const {     // --kv-grow's hold: the longest parked conversation, in tokens
        int64_t n = 0;
        for (const Entry& e : parked) n = std::max(n, (int64_t) e.ids.size());
        if (head) n = std::max(n, (int64_t) head->ids.size());
        return n;
    }
    int64_t used() const {
        int64_t n = 0;
        for (const Entry& e : parked) n += entry_bytes(e);
        if (head) n += entry_bytes(*head);
        return n;
    }
    bool put_head(Entry&& e, const std::function<void(Entry&&)>& on_evict = {}) {
        if (budget <= 0) return false;
        const int64_t need = entry_bytes(e);
        if (need > budget) return false;
        int64_t cur = used() - (head ? entry_bytes(*head) : 0);
        bool dropped = false;
        while (!parked.empty() && cur + need > budget) {
            cur -= entry_bytes(parked.back());
            Entry ev = take_parked_back();
            if (on_evict) on_evict(std::move(ev));
            ++evictions;
            dropped = true;
        }
        if (dropped) strata::core::release_free_heap();
        if (cur + need > budget) return false;
        clear_head();
        head = std::move(e);
        lock_entry(*head);
        return true;
    }
};

// A session file (SAVE / RESTORE <path>): a conversation's tokens and state, for this model file and context only.
// The second form adds the conversation's checkpoints (--prompt-cache): their lengths and kinds after the tokens, so
// the folder's index reads them with the tokens, and their states after the conversation's.  The third gives each
// part of a state its element size and codec after its size: with --conversation-save-compress the floating-point
// parts go through c-blosc2 (conversation_compress, as Qwen3.8-Flash-Next's files), then their stored size.
constexpr char kSessionMagic1[8] = {'X', 'S', 'P', 'L', 'A', 'I', 'N', '1'};
constexpr char kSessionMagic2[8] = {'X', 'S', 'P', 'L', 'A', 'I', 'N', '2'};
constexpr char kSessionMagic3[8] = {'X', 'S', 'P', 'L', 'A', 'I', 'N', '3'};
constexpr char kSessionMagic[8] = {'X', 'S', 'P', 'L', 'A', 'I', 'N', '4'};
constexpr uint8_t kPartRaw = 0, kPartBlosc2 = 1;

bool session_write(const std::string& path, const std::string& model_id, const std::vector<int32_t>& ids,
                   const strata::core::PlainModel::Snapshot& snap, const std::vector<Checkpoint>& checks,
                   size_t& bytes, std::string& err, bool compress = false, bool* used_direct = nullptr,
                   bool background = false) {
    strata::core::DirectStreamWriter dw;
    if (!dw.open(path, err)) return false;
    uint64_t digest = 1469598103934665603ull;
    auto put = [&](const void* p, size_t n) {
        if (!dw.write(p, n, err)) return false;
        digest = fnv1a(p, n, digest);
        return true;
    };
    bytes = 0;
    std::vector<uint8_t> packed;
    auto put_parts = [&](const strata::core::PlainModel::Snapshot& sn) {
        uint64_t np = 0;
        if (!sn.visit_host_parts([&](const auto& parts, const auto&) { np += parts.size(); return true; }, err))
            return false;
        bool ok = put(&np, 8);
        bytes += 8;
        auto write_parts = [&](const auto& parts, const auto& typesize) {
            for (size_t i = 0; i < parts.size() && ok; ++i) {
                const auto& part = parts[i];
                const uint64_t n = part.size();
                const uint8_t ts = i < typesize.size() ? typesize[i] : 0;
                // a part that does not shrink is stored as it is
                const bool z = compress && ts > 0 && n > 0 &&
                               strata::core::conversation_compress(part.data(), n, ts, packed, background) &&
                               packed.size() < n;
                const uint8_t codec = z ? kPartBlosc2 : kPartRaw;
                ok = put(&n, 8) && put(&ts, 1) && put(&codec, 1);
                bytes += 10;
                if (z) {
                    const uint64_t stored = packed.size();
                    ok = ok && put(&stored, 8) && put(packed.data(), stored);
                    bytes += 8 + stored;
                } else {
                    ok = ok && put(part.data(), n);
                    bytes += n;
                }
            }
            return ok;
        };
        return ok && sn.visit_host_parts(write_parts, err);
    };
    const uint64_t idn = model_id.size(), nt = ids.size(), tok = (uint64_t) snap.tokens, nc = checks.size();
    bool ok = put(kSessionMagic, 8) && put(&idn, 8) && put(model_id.data(), idn) && put(&tok, 8) && put(&nt, 8) &&
              put(ids.data(), nt * 4) && put(&nc, 8);
    bytes += 8 + 8 + idn + 8 + 8 + nt * 4 + 8;
    for (const Checkpoint& c : checks) {
        const uint64_t len = (uint64_t) c.len, kind = (c.root ? 1u : 0u) | (c.pinned ? 2u : 0u);
        ok = ok && put(&len, 8) && put(&kind, 8);
        bytes += 16;
    }
    ok = ok && put_parts(snap);
    for (const Checkpoint& c : checks) ok = ok && put_parts(*c.snap);
    if (ok) {
        ok = dw.write(&digest, 8, err);
        bytes += 8;
    }
    if (!ok || !dw.finish_and_publish(err)) {
        dw.abort();
        if (err.empty()) err = "writing " + path + " failed";
        return false;
    }
    if (used_direct != nullptr) *used_direct = dw.used_direct();
    return true;
}

// `snap` null: the tokens and the checkpoints' lengths only (the conversation folder's index), `checks` their
// lengths and kinds (their states with `snap`)
bool session_read(const std::string& path, const std::string& model_id, std::vector<int32_t>& ids,
                  strata::core::PlainModel::Snapshot* snap, std::vector<Checkpoint>& checks, size_t& bytes,
                  std::string& err, bool* used_direct = nullptr) {
    strata::core::DirectStreamReader dr;
    if (!dr.open(path, err, /*header_only=*/snap == nullptr)) return false;
    uint64_t digest = 1469598103934665603ull;
    std::string io_err;
    auto get = [&](void* p, size_t n) {
        if (!dr.read_exact(p, n, io_err)) return false;
        digest = fnv1a(p, n, digest);
        return true;
    };
    char magic[8];
    uint64_t idn = 0, tok = 0, nt = 0, nc = 0;
    std::string id;
    bool ok = get(magic, 8) &&
              (std::memcmp(magic, kSessionMagic, 8) == 0 || std::memcmp(magic, kSessionMagic3, 8) == 0 ||
               std::memcmp(magic, kSessionMagic2, 8) == 0 || std::memcmp(magic, kSessionMagic1, 8) == 0) &&
              get(&idn, 8) && idn < 4096;
    const bool v2 = ok && magic[7] >= '2', v3 = ok && magic[7] >= '3', v4 = ok && magic[7] >= '4';
    if (ok) { id.resize(idn); ok = get(id.data(), idn) && id == model_id; }
    if (!ok) { err = "not a session file of this model and context"; return false; }
    ok = get(&tok, 8) && get(&nt, 8) && nt == tok && nt < (1ull << 31);
    if (ok) { ids.resize(nt); ok = get(ids.data(), nt * 4); }
    if (ok && v2) ok = get(&nc, 8) && nc < 4096;
    bytes = 8 + 8 + idn + 8 + 8 + nt * 4 + (v2 ? 8 : 0);
    checks.assign(ok ? nc : 0, {});
    for (Checkpoint& c : checks) {
        uint64_t len = 0, kind = 0;
        ok = ok && get(&len, 8) && get(&kind, 8) && len > 0 && len < nt;
        c.len = (int64_t) len;
        c.root = (kind & 1) != 0;
        c.pinned = (kind & 2) != 0;
        bytes += 16;
    }
    if (snap == nullptr) {
        if (used_direct != nullptr) *used_direct = dr.used_direct();
        if (!ok) err = "a short or damaged session file";
        return ok;
    }
    std::vector<uint8_t> packed;
    std::string why;   // a reason more useful than "damaged", when there is one
    auto get_parts = [&](strata::core::PlainModel::Snapshot& sn, int64_t tokens) {
        uint64_t np = 0;
        if (!ok || !get(&np, 8) || np >= 4096) return false;
        bytes += 8;
        sn.tokens = tokens;
        sn.parts.assign(np, {});
        sn.typesize.assign(np, 0);
        for (size_t i = 0; i < np; ++i) {
            auto& part = sn.parts[i];
            uint64_t n = 0;
            uint8_t codec = kPartRaw;
            if (!get(&n, 8) || n >= (1ull << 40)) return false;
            if (v3 && (!get(&sn.typesize[i], 1) || !get(&codec, 1) || codec > kPartBlosc2)) return false;
            bytes += 8 + (v3 ? 2 : 0);
            part.resize(n);
            if (codec == kPartRaw) {
                if (!get(part.data(), n)) return false;
                bytes += n;
                continue;
            }
            uint64_t stored = 0;
            if (!strata::core::conversation_disk_can_compress()) {
                why = "a compressed session file, and this build has no c-blosc2";
                return false;
            }
            if (!get(&stored, 8) || stored >= n) return false;   // written only where it shrinks
            packed.resize(stored);
            if (!get(packed.data(), stored) || !strata::core::conversation_decompress(packed.data(), stored, part.data(), n))
                return false;
            bytes += 8 + stored;
        }
        return true;
    };
    ok = get_parts(*snap, (int64_t) tok);
    for (Checkpoint& c : checks) {
        auto cs = std::make_shared<strata::core::PlainModel::Snapshot>();
        ok = ok && get_parts(*cs, c.len);
        c.snap = std::move(cs);
    }
    if (ok && v4) {
        uint64_t stored_digest = 0;
        if (!dr.read_exact(&stored_digest, 8, io_err) || stored_digest != digest || !dr.at_eof()) {
            why = "session file checksum mismatch";
            ok = false;
        }
        bytes += 8;
    }
    if (used_direct != nullptr) *used_direct = dr.used_direct();
    if (!ok) err = why.empty() ? "a short or damaged session file" : why;
    return ok;
}

// --conversation-save DIR, as Qwen3.8-Flash-Next's (conversation_disk.hpp): the conversations the RAM cache lets go,
// and every one held at QUIT, as session files in DIR named by their tokens, so a request that comes back to one
// after the cache dropped it, or after a restart, reads it from the file instead of the prompt.  A file is a
// computation cache: one written by another model, engine or setting (`id`) is left alone until it expires, a damaged
// one is deleted.  The folder's age limit and budget count both engines' files (conversation_folder_expire).
struct ConversationFolder {
    ConversationFolder() = default;
    ~ConversationFolder() { close(); }
    ConversationFolder(const ConversationFolder&) = delete;
    ConversationFolder& operator=(const ConversationFolder&) = delete;

    std::filesystem::path dir;            // empty: off
    std::string id;                       // the model, engine and settings a file must have been written with
    int64_t budget_mib = 32768;           // --conversation-save-mib
    int64_t hours = 48;                   // --conversation-save-hours (0: no age limit)
    int64_t min_free_mib = 4096;          // --session-min-free-mib: the disk space a file must leave free
    int checkpoints = 2;                  // --conversation-save-checkpoints: a file's (the root, the longest)
    bool compress = false;                // --conversation-save-compress: the floating-point parts through c-blosc2
    int64_t queue_mib = 4096;             // --conversation-save-queue-mib (0: synchronous)
    int64_t min_tokens = 0;               // --conversation-save-min-tokens (0: no floor)
    std::atomic<bool> last_io_direct{false};
    std::function<void(size_t tokens, const std::string& why, size_t bytes, double ms, const std::string& err)>
        on_async_done;
    struct Entry {
        std::filesystem::path path;
        std::vector<int32_t> ids;
        std::vector<Checkpoint> checks;   // their lengths and kinds (no states)
        size_t bytes = 0;
    };
    struct Match {
        int64_t tokens = 0;
        int ck = -1;
        std::filesystem::path path;
        bool queued = false;
        uint64_t job_id = 0;
    };
    std::vector<Entry> entries;           // least recently used first (protected by mu_ once writer starts)

    bool on() const { return !dir.empty(); }

    size_t entry_count() const {
        std::lock_guard<std::mutex> lk(mu_);
        return entries.size();
    }
    uint64_t queued_bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        return queued_bytes_;
    }
    void flush() {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return queue_.empty() && !in_flight_.has_value(); });
    }
    void close() {
        flush();
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        if (writer_.joinable()) writer_.join();
        std::lock_guard<std::mutex> lk(mu_);
        entries.clear();
        queue_.clear();
        in_flight_.reset();
        finished_paths_.clear();
        queued_bytes_ = 0;
        stop_ = false;
    }
    void forget_locked(const std::filesystem::path& p) {
        entries.erase(std::remove_if(entries.begin(), entries.end(), [&](const Entry& e) { return e.path == p; }),
                      entries.end());
    }
    void forget(const std::filesystem::path& p) {
        std::lock_guard<std::mutex> lk(mu_);
        forget_locked(p);
    }
    size_t expire_locked() {
        size_t left = 0;
        return strata::core::conversation_folder_expire(dir, std::chrono::hours(hours), (size_t) budget_mib << 20,
                                                        left, [&](const std::filesystem::path& p) { forget_locked(p); });
    }
    size_t expire() {
        std::lock_guard<std::mutex> lk(mu_);
        return expire_locked();
    }
    // Makes the folder (its owner's only), drops the writes a crash cut short, expires and indexes the usable files.
    bool open(std::string& err) {
        namespace fs = std::filesystem;
        close();
        if (!strata::core::ensure_secure_cache_dir(dir, err)) return false;
        std::error_code ec;
        std::vector<fs::path> files;
        for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
            const fs::path p = it->path();
            const std::string name = p.filename().string();
            std::error_code e;
            const bool old_part = p.extension() == ".part" && p.stem().extension() == strata::core::kConversationPlainExtension;
            const bool new_tmp = !name.empty() && name[0] == '.' && name.size() > 4 &&
                                 name.compare(name.size() - 4, 4, ".tmp") == 0;
            if (old_part || new_tmp)
                fs::remove(p, e);
            else if (p.extension() == strata::core::kConversationPlainExtension) files.push_back(p);
        }
        std::lock_guard<std::mutex> lk(mu_);
        expire_locked();
        std::vector<std::pair<fs::file_time_type, Entry>> found;
        for (const fs::path& p : files) {
            std::error_code e;
            if (!fs::exists(p, e)) continue;   // expired just now
            Entry en;
            std::string why;
            // another engine's or setting's, or damaged
            if (!session_read(p.string(), id, en.ids, nullptr, en.checks, en.bytes, why)) continue;
            en.path = p;
            en.bytes = (size_t) fs::file_size(p, e);
            found.emplace_back(fs::last_write_time(p, e), std::move(en));
        }
        std::sort(found.begin(), found.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        for (auto& f : found) entries.push_back(std::move(f.second));
        return true;
    }
    bool can_enqueue(size_t need, int64_t tokens, std::string* why = nullptr) const {
        if (!on()) return false;
        if (min_tokens > 0 && tokens < min_tokens) {
            if (why) *why = "shorter than conversation-save-min-tokens";
            return false;
        }
        if (need > ((size_t) budget_mib << 20)) {
            if (why) *why = "exceeds the folder's budget";
            return false;
        }
        if (queue_mib > 0) {
            std::lock_guard<std::mutex> lk(mu_);
            if (!strata::core::conversation_queue_takes(queued_bytes_, need, (uint64_t) queue_mib << 20)) {
                if (why) *why = "async disk queue full";
                return false;
            }
        }
        std::string rerr;
        if (!strata::core::conversation_folder_room(dir, need, (uint64_t) min_free_mib << 20, rerr)) {
            if (why) *why = std::move(rerr);
            return false;
        }
        return true;
    }
    bool enqueue(std::vector<int32_t>&& ids, strata::core::PlainModel::Snapshot&& snap,
                 std::vector<Checkpoint>&& all_checks, const char* why, std::string& err, bool flush_if_full = false) {
        if (!on() || ids.empty()) return true;
        if (min_tokens > 0 && (int64_t) ids.size() < min_tokens) {
            err = "shorter than conversation-save-min-tokens (" + std::to_string(ids.size()) + " < " +
                  std::to_string(min_tokens) + ")";
            return false;
        }
        std::vector<Checkpoint> checks = all_checks;
        std::sort(checks.begin(), checks.end(), [](const Checkpoint& a, const Checkpoint& b) {
            return a.root != b.root ? a.root : a.len > b.len;
        });
        checks.resize(std::min(checks.size(), (size_t) checkpoints));
        size_t need = snap.bytes() + ids.size() * 4 + id.size() + 64;
        for (const Checkpoint& c : checks) need += c.snap->bytes() + 64;
        if (need > ((size_t) budget_mib << 20)) {
            err = "the conversation (" + std::to_string(need >> 20) + " MiB) exceeds the folder's budget";
            return false;
        }
        auto run_sync = [&]() {
            const auto t0 = std::chrono::steady_clock::now();
            size_t written = 0;
            const bool ok = save_impl(ids, snap, checks, /*background=*/false, written, nullptr, err);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (ok && on_async_done) on_async_done(ids.size(), why ? why : "", written, ms, {});
            return ok;
        };
        if (queue_mib <= 0) return run_sync();
        if (!strata::core::conversation_folder_room(dir, need, (uint64_t) min_free_mib << 20, err)) return false;
        bool sync_fallback = false;
        {
            std::unique_lock<std::mutex> lk(mu_);
            // Drop earlier turns or duplicates still waiting in the queue before enforcing queue_mib.
            for (auto it = queue_.begin(); it != queue_.end();) {
                const auto& m = it->meta;
                if (m.ids.size() <= ids.size() && std::equal(m.ids.begin(), m.ids.end(), ids.begin())) {
                    queued_bytes_ = queued_bytes_ >= m.bytes ? queued_bytes_ - m.bytes : 0;
                    it = queue_.erase(it);
                    continue;
                }
                ++it;
            }
            const uint64_t cap = (uint64_t) queue_mib << 20;
            if (!strata::core::conversation_queue_takes(queued_bytes_, need, cap)) {
                if (!flush_if_full) {
                    err = "async disk queue full (" + std::to_string(queued_bytes_ >> 20) + " / " +
                          std::to_string(queue_mib) + " MiB)";
                    return false;
                }
                cv_.wait(lk, [&] { return queue_.empty() && !in_flight_.has_value(); });
                if (!strata::core::conversation_queue_takes(queued_bytes_, need, cap)) sync_fallback = true;
            }
            if (!sync_fallback) {
                PendingJob job;
                job.meta.job_id = next_job_id_++;
                job.meta.ids = ids;
                job.meta.checks.reserve(checks.size());
                for (const Checkpoint& c : checks) {
                    Checkpoint meta_c = c;
                    meta_c.snap.reset();
                    job.meta.checks.push_back(std::move(meta_c));
                }
                job.meta.bytes = need;
                job.ids = std::move(ids);
                job.snap = std::move(snap);
                job.checks = std::move(checks);
                job.why = why ? why : "";
                queued_bytes_ += need;
                queue_.push_back(std::move(job));
                if (!writer_.joinable() && !stop_) writer_ = std::thread([this] { writer_loop(); });
            }
        }
        if (sync_fallback) return run_sync();
        cv_.notify_one();
        return true;
    }
    // Writes the conversation `ids` with its state, then deletes the files of its earlier turns (whose tokens it
    // starts with) and the oldest over the budget.  `bytes`: the file's.
    bool save(const std::vector<int32_t>& ids, const strata::core::PlainModel::Snapshot& snap,
              const std::vector<Checkpoint>& all_checks, size_t& bytes, std::string& err) {
        return save_impl(ids, snap, all_checks, /*background=*/false, bytes, nullptr, err);
    }
    // Reads entry i back; a file that fails is deleted.  A file used starts its age again and becomes the newest.
    bool load(size_t i, std::vector<int32_t>& ids, strata::core::PlainModel::Snapshot& snap,
              std::vector<Checkpoint>& checks, std::string& err) {
        std::filesystem::path path;
        {
            std::lock_guard<std::mutex> lk(mu_);
            path = entries.at(i).path;
        }
        return load_path(path, ids, snap, checks, err);
    }
    template<class TakesFn>
    Match best_match(int64_t best_r, const std::optional<uint64_t>& avail, int64_t min_free, TakesFn&& takes_at) const {
        std::lock_guard<std::mutex> lk(mu_);
        Match best;
        best.tokens = best_r;
        for (const Entry& e : entries) {
            if (!avail || (int64_t) *avail - (int64_t) e.bytes <= min_free) continue;
            int ck = -1;
            const int64_t r = takes_at(e.ids, e.checks, ck);
            if (r > best.tokens && (r == (int64_t) e.ids.size() || ck >= 0))
                best = {r, ck, e.path, false, 0};
        }
        if (in_flight_.has_value() && avail && (int64_t) *avail - (int64_t) in_flight_->bytes > min_free) {
            int ck = -1;
            const int64_t r = takes_at(in_flight_->ids, in_flight_->checks, ck);
            if ((r > best.tokens || (r > best_r && r == best.tokens)) &&
                (r == (int64_t) in_flight_->ids.size() || ck >= 0))
                best = {r, ck, {}, true, in_flight_->job_id};
        }
        // Pending queue jobs can be reclaimed directly from RAM with 0 additional host allocation.
        for (const PendingJob& job : queue_) {
            int ck = -1;
            const int64_t r = takes_at(job.meta.ids, job.meta.checks, ck);
            if ((r > best.tokens || (r > best_r && r == best.tokens)) &&
                (r == (int64_t) job.meta.ids.size() || ck >= 0))
                best = {r, ck, {}, true, job.meta.job_id};
        }
        return best;
    }
    bool load_match(const Match& m, std::vector<int32_t>& ids, strata::core::PlainModel::Snapshot& snap,
                    std::vector<Checkpoint>& checks, std::filesystem::path& source_out, bool& from_queue_out,
                    std::string& err) {
        from_queue_out = false;
        source_out.clear();
        if (!m.queued) {
            if (!load_path(m.path, ids, snap, checks, err)) return false;
            source_out = m.path;
            return true;
        }
        std::filesystem::path published;
        {
            std::unique_lock<std::mutex> lk(mu_);
            for (auto it = queue_.begin(); it != queue_.end(); ++it) {
                if (it->meta.job_id == m.job_id) {
                    ids = std::move(it->ids);
                    snap = std::move(it->snap);
                    checks = std::move(it->checks);
                    const size_t bytes = it->meta.bytes;
                    queue_.erase(it);
                    queued_bytes_ = queued_bytes_ >= bytes ? queued_bytes_ - bytes : 0;
                    from_queue_out = true;
                    cv_.notify_all();
                    return true;
                }
            }
            if (in_flight_.has_value() && in_flight_->job_id == m.job_id) {
                cv_.wait(lk, [&] { return !in_flight_.has_value() || in_flight_->job_id != m.job_id; });
            }
            for (const auto& [jid, p] : finished_paths_) {
                if (jid == m.job_id && !p.empty()) {
                    published = p;
                    break;
                }
            }
        }
        if (published.empty()) {
            err = "queued conversation is no longer available";
            return false;
        }
        if (!load_path(published, ids, snap, checks, err)) return false;
        source_out = published;
        return true;
    }

private:
    struct PendingMeta {
        uint64_t job_id = 0;
        std::vector<int32_t> ids;
        std::vector<Checkpoint> checks;
        size_t bytes = 0;
    };
    struct PendingJob {
        PendingMeta meta;
        std::vector<int32_t> ids;
        strata::core::PlainModel::Snapshot snap;
        std::vector<Checkpoint> checks;
        std::string why;
    };

    bool load_path(const std::filesystem::path& path, std::vector<int32_t>& ids,
                   strata::core::PlainModel::Snapshot& snap, std::vector<Checkpoint>& checks, std::string& err) {
        size_t bytes = 0;
        bool used_direct = false;
        std::error_code ec;
        if (!session_read(path.string(), id, ids, &snap, checks, bytes, err, &used_direct)) {
            std::filesystem::remove(path, ec);
            forget(path);
            return false;
        }
        last_io_direct.store(used_direct, std::memory_order_release);
        std::filesystem::last_write_time(path, std::filesystem::file_time_type::clock::now(), ec);
        std::lock_guard<std::mutex> lk(mu_);
        auto it = std::find_if(entries.begin(), entries.end(), [&](const Entry& e) { return e.path == path; });
        if (it != entries.end()) {
            Entry e = std::move(*it);
            entries.erase(it);
            entries.push_back(std::move(e));
        }
        return true;
    }
    bool save_impl(const std::vector<int32_t>& ids, const strata::core::PlainModel::Snapshot& snap,
                   const std::vector<Checkpoint>& all_checks, bool background, size_t& bytes,
                   std::filesystem::path* published_path, std::string& err) {
        namespace fs = std::filesystem;
        std::vector<Checkpoint> checks = all_checks;
        // the system prompt's first (the next new chat of the client after a restart starts there), then the longest
        std::sort(checks.begin(), checks.end(), [](const Checkpoint& a, const Checkpoint& b) {
            return a.root != b.root ? a.root : a.len > b.len;
        });
        checks.resize(std::min(checks.size(), (size_t) checkpoints));
        size_t need = snap.bytes() + ids.size() * 4 + id.size() + 64;
        for (const Checkpoint& c : checks) need += c.snap->bytes() + 64;
        if (need > ((size_t) budget_mib << 20)) {
            err = "the conversation (" + std::to_string(need >> 20) + " MiB) exceeds the folder's budget";
            return false;
        }
        if (!strata::core::conversation_folder_room(dir, need, (uint64_t) min_free_mib << 20, err)) return false;
        uint64_t h = fnv1a(id.data(), id.size());
        h = fnv1a(ids.data(), ids.size() * sizeof(int32_t), h);
        char name[32];
        std::snprintf(name, sizeof name, "%016llx", (unsigned long long) h);
        const fs::path path = dir / (std::string(name) + strata::core::kConversationPlainExtension);
        bool used_direct = false;
        if (!session_write(path.string(), id, ids, snap, checks, bytes, err, compress, &used_direct, background))
            return false;
        last_io_direct.store(used_direct, std::memory_order_release);
        if (published_path != nullptr) *published_path = path;
        for (Checkpoint& c : checks) c.snap.reset();
        std::lock_guard<std::mutex> lk(mu_);
        for (size_t i = 0; i < entries.size();) {
            const Entry& e = entries[i];
            if (e.path != path && e.ids.size() < ids.size() && std::equal(e.ids.begin(), e.ids.end(), ids.begin())) {
                std::error_code ec;
                fs::remove(e.path, ec);
                entries.erase(entries.begin() + (std::ptrdiff_t) i);
                continue;
            }
            ++i;
        }
        forget_locked(path);
        entries.push_back({path, ids, std::move(checks), bytes});
        expire_locked();
        return true;
    }
    void writer_loop() {
        strata::platform::name_this_thread("xestrata-disk");
        for (;;) {
            PendingJob job;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return stop_ || !queue_.empty(); });
                if (stop_ && queue_.empty()) break;
                job = std::move(queue_.front());
                queue_.pop_front();
                in_flight_ = job.meta;
            }
            const auto t0 = std::chrono::steady_clock::now();
            size_t bytes = 0;
            std::filesystem::path published;
            std::string ferr;
            const bool ok = save_impl(job.ids, job.snap, job.checks, /*background=*/true, bytes, &published, ferr);
            const size_t tokens = job.meta.ids.size();
            const size_t qbytes = job.meta.bytes;
            const uint64_t jid = job.meta.job_id;
            std::string why = std::move(job.why);
            // Release host buffers before marking done so flush() guarantees RAM is back.
            job.ids.clear();
            job.snap = {};
            job.checks.clear();
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            {
                std::lock_guard<std::mutex> lk(mu_);
                in_flight_.reset();
                queued_bytes_ = queued_bytes_ >= qbytes ? queued_bytes_ - qbytes : 0;
                if (ok) {
                    finished_paths_.push_back({jid, std::move(published)});
                    if (finished_paths_.size() > 64) finished_paths_.pop_front();
                }
            }
            cv_.notify_all();
            if (on_async_done) on_async_done(tokens, why, bytes, ms, ok ? std::string{} : ferr);
        }
    }

    mutable std::mutex mu_;
    mutable std::condition_variable cv_;
    std::deque<PendingJob> queue_;
    std::optional<PendingMeta> in_flight_;
    std::deque<std::pair<uint64_t, std::filesystem::path>> finished_paths_;
    uint64_t next_job_id_ = 1;
    uint64_t queued_bytes_ = 0;
    bool stop_ = false;
    std::thread writer_;
};

// --control-vector-scaled FILE:SCALE[,...] (and --control-vector FILE), --control-vector-layer-range A B, --cvec-mode,
// --cvec-dir: llama.cpp's control vectors as Qwen3.8-Flash-Next's engine loads them (generate.cpp's
// load_control_vectors: every file's direction.<l> times its scale, summed; layer 0 has none; project mode the unit
// direction and its norm), on the residual stream after each layer's FFN (kernels/cvec.hpp).  `summary` is INFO's cvec
struct ControlVectors {
    std::vector<std::pair<std::string, float>> files;
    int first = -1, last = -1, mode = 1, single = -1;
    std::string summary = "0";
    uint64_t digest = 0;
};

bool load_control_vectors(ControlVectors& cv, int64_t L, int64_t N, const std::string& arch, std::string& err) {
    strata::core::ControlVectorLoad t;
    if (!strata::core::load_control_vectors(cv.files, L, N, 1, cv.first, cv.last, cv.mode, cv.single, arch,
                                            "xestrata (" + arch + ")", false, t, err))
        return false;
    cv.digest = fnv1a(t.dir.data(), t.dir.size() * sizeof(float),
                      fnv1a(t.scale.data(), t.scale.size() * sizeof(float))) |
                ((uint64_t) t.rank << 8) | ((uint64_t) t.subblocks << 16) | (uint64_t) cv.mode;
    cv.summary = t.summary;
    const char* mname = cv.mode == 0 ? "project" : cv.mode == 2 ? "block-project" : "add";
    std::fprintf(stderr, "xestrata (%s): control vector mode = %s, dir = %s, layers %d..%d (%d steered, rank = %d%s)\n",
                 arch.c_str(), mname, t.single >= 0 ? "single" : "per-layer", t.first, t.last, t.steered, t.rank,
                 t.subblocks > 1 ? ", split attn/ffn" : "");
    return true;
}

}  // namespace

// The VRAM that must stay free beside DFlash2 while the start measures it (generate.cpp's kProbeFreeMib)
constexpr int64_t kProbeFreeMib = 160;

// DFlash2 beside a plain model (--draft dflash2|auto with --draft-model: GLM-5.3-Flash's, Qwen3.6-35B-A3B's): the
// pack's shape (read before the load, which takes its taps), the drafter and its widest window
struct PlainDrafters {
    strata::core::Dflash2Drafter df2;
    strata::core::Bdraft2Runner bdraft;
    strata::core::RadDflash2Runner rad_df2;
    bool is_bdraft = false;
    bool is_rad_df2 = false;
    strata::core::Dflash2Drafter::PackShape shape;
    std::string pack;
    bool deferred = false;   ///< auto: loaded at the end of the --serve start, to be measured
    bool loaded = false;
    bool borrowed = false;   ///< the expert tier gave up room for the 16-row windows' copies (give_back)
    int window = strata::core::Dflash2Drafter::kRows;   ///< the anchor and its drafts, as far as the model's copies allow
    bool is_block_drafter() const { return is_bdraft || is_rad_df2; }

    /// The pack must be the model's (its hidden size, its vocabulary, its taps inside the layers); then loaded on
    /// the model's GPU, bound to its embedding (a row at a time on the host) and its head (the drafts' subset, or the
    /// whole head), the windows' recurrent copies grown for its windows, its graphs captured on the window's taps.
    /// `keep_free`: the VRAM the copies the load did not make must leave free (the reserve).
    bool load(strata::core::PlainModel& model, const std::string& arch, std::string& err, uint64_t keep_free = 0) {
        const strata::ModelSpec& s = model.spec();
        if (shape.hidden != s.n_embd || shape.vocab != model.vocab() ||
            *std::max_element(shape.taps.begin(), shape.taps.end()) >= s.n_layer) {
            err = "the DFlash2 pack " + pack + " is another model's (its hidden size, vocabulary or taps)";
            return false;
        }
        if (model.tap_dev() == nullptr || model.n_taps() != (int) shape.taps.size()) {
            err = "the model's windows hold no DFlash2 taps (its layers " + std::to_string(model.n_taps()) + " of " +
                  std::to_string(shape.taps.size()) + ")";
            return false;
        }
        if (is_rad_df2) {
            if (!rad_df2.load(pack, model, 0, err, keep_free)) return false;
            if (!model.set_window_drafts(rad_df2.block_size() - 1, err)) { rad_df2.release(); return false; }
            window = std::min(rad_df2.block_size(), model.window_drafts() + 1);
            if (window < 2) { err = "rad dflash2: no verification window"; release(model); return false; }
            loaded = true;
            std::fprintf(stderr, "xestrata (%s): embedded DFlash2 drafter %s: window %d, %.0f MiB of VRAM%s\n",
                         arch.c_str(), pack.c_str(), window, (double) rad_df2.bytes() / 1048576.0,
                         rad_df2.uses_u2_head() ? " (u2 + rescore)" : " (full head)");
            return true;
        }
        if (is_bdraft) {
            const auto head = std::filesystem::path(pack).parent_path() / "bdraft2_k8.shead";
            const std::string head_path = std::filesystem::is_regular_file(head) ? head.string() : std::string();
            if (!bdraft.load(pack, head_path, model, 0, err, keep_free)) return false;
            if (!model.set_window_drafts(7, err)) { bdraft.release(); return false; }
            window = std::min(8, model.window_drafts() + 1);
            if (window < 2) { err = "bdraft2: no verification window"; release(model); return false; }
            loaded = true;
            std::fprintf(stderr, "xestrata (%s): block drafter %s: window %d, %.0f MiB of VRAM%s\n", arch.c_str(),
                         pack.c_str(), window, (double) bdraft.bytes() / 1048576.0,
                         bdraft.has_shead() ? " (+ SHEAD)" : " (full head)");
            return true;
        }
        if (!df2.loaded() && !df2.load(pack, 0, err)) return false;   // (--draft dflash2: before the model's tier)
        const strata::core::PlainModel::HeadView h = model.draft_head_view();
        if (auto sub = model.draft_subset()) df2.attach_host_subset(sub);
        const strata::core::PlainModel* m = &model;
        auto embed = [m](int32_t tok, float* row) { return m->embed_token(tok, row); };
        auto head = [h](const uint8_t*, const uint8_t* xq, const float* xf, int n, float* y, void* st) {
            if (h.zero_copy && h.vocab_dev != nullptr) {
                if (h.type == 30)
                    strata::kernels::bf16_gemv_fp32_indexed(xf, h.n_in, static_cast<const uint16_t*>(h.rows),
                                                            h.vocab_dev, h.n_rows, y, h.n_rows, h.n_in, h.full_rows, n,
                                                            st);
                else if (h.type == 0)
                    strata::kernels::f32_gemv_fp32_indexed(xf, h.n_in, static_cast<const float*>(h.rows), h.vocab_dev,
                                                           h.n_rows, y, h.n_rows, h.n_in, h.full_rows, n, st);
                else
                    strata::kernels::native_mmvq_indexed(h.type, h.rows, xq, y, (int) h.n_in, (int) h.n_rows,
                                                         h.vocab_dev, nullptr, st, n);
                return;
            }
            if (h.type == 30)   // a bf16 head reads the fp32 rows, as the model's own drafts do
                strata::kernels::bf16_gemv_fp32_mmvf_multi(xf, h.n_in, static_cast<const uint16_t*>(h.rows), y, h.n_rows,
                                                           h.n_in, h.n_rows, n, st);
            else if (h.type == 0)
                strata::kernels::f32_gemv_fp32_mmvf_multi(xf, h.n_in, static_cast<const float*>(h.rows), y, h.n_rows,
                                                          h.n_in, h.n_rows, n, st);
            else
                strata::kernels::native_mmvq(h.type, h.rows, xq, y, (int) h.n_in, (int) h.n_rows, n, st);
        };
        if (!df2.bind_host(embed, head, h.n_rows, h.vocab_dev, err, h.zero_copy ? nullptr : h.rows, h.type)) {
            df2.release();
            return false;
        }
        if (h.zero_copy) {
            model.set_draft_subset_sync([this](const std::vector<int32_t>& dirty, const int32_t* ids) {
                if (df2.loaded()) df2.sync_compact_codebook_slots(dirty, ids);
            });
        }
        // the windows' recurrent copies for the rows the drafter is sized for, beside keep_free: the 16-row window's
        // (the expert tier gives up their room where it can: --vram-elastic, the default of --serve; given back when
        // the 8-row window measures faster, give_back), else the 8-row window's, else the MTP layer's.  An allocation
        // the driver refuses is not tried (ROCm says each refusal as an error: an RX 9060 XT at 32K asked for the 16-row
        // window's after the tier, 2026-11-15)
        size_t fb = 0, tb = 0;
        strata::gpu::mem_info(&fb, &tb);
        const auto fits = [&](int d) { return model.window_drafts_bytes(d) + keep_free <= (uint64_t) fb; };
        const int widest = df2.capacity_rows() - 1;
        std::string e;
        if (!fits(widest) && model.vram_elastic()) {
            const int64_t slots0 = model.slots();
            std::string answer;
            const int64_t want_mib = (int64_t) ((model.window_drafts_bytes(widest) + keep_free) >> 20) + 1;
            if (!model.vram(want_mib, answer, e)) {
                std::fprintf(stderr, "xestrata (%s): %s\n", arch.c_str(), e.c_str());
            } else {
                borrowed = true;
                std::fprintf(stderr, "xestrata (%s): the 16-row windows' copies: the expert tier %lld -> %lld slots\n",
                             arch.c_str(), (long long) slots0, (long long) model.slots());
            }
            strata::gpu::mem_info(&fb, &tb);
        }
        const int drafts = fits(widest) ? widest : fits(strata::core::Dflash2Drafter::kDrafts)
                                                       ? strata::core::Dflash2Drafter::kDrafts : model.window_drafts();
        if (drafts < widest)
            std::fprintf(stderr, "xestrata (%s): DFlash2's windows of %d rows: the recurrent states' copies for %d take "
                                 "%llu MiB, %llu are free\n", arch.c_str(), drafts + 1, widest + 1,
                         (unsigned long long) (model.window_drafts_bytes(widest) >> 20), (unsigned long long) (fb >> 20));
        if (!model.set_window_drafts(drafts, e))
            std::fprintf(stderr, "xestrata (%s): %s: DFlash2's windows are the MTP layer's\n", arch.c_str(), e.c_str());
        window = std::min(df2.capacity_rows(), model.window_drafts() + 1);
        if (strata::core::wide_window() == strata::core::WideWindow::On && window < strata::kernels::kWindowMaxT) {
            err = "DFlash2: wide windows need a 16-row verifier";
            release(model);
            return false;
        }
        df2.set_max_drafts(window - 1);
        if (!df2.prepare(model.tap_dev(), err)) {
            release(model);
            return false;
        }
        loaded = true;
        std::fprintf(stderr, "xestrata (%s): DFlash2 drafter %s: windows up to %d, %.0f MiB of VRAM\n", arch.c_str(),
                     pack.c_str(), window, (double) df2.vram_bytes() / 1048576.0);
        return true;
    }
    bool begin_request(const int32_t* ids, int64_t n, int64_t resume, bool* cold, std::string& err) {
        if (is_rad_df2) return rad_df2.begin_request(ids, n, resume, cold, err);
        return is_bdraft ? bdraft.begin_request(ids, n, resume, cold, err) : df2.begin_request(ids, n, resume, cold);
    }
    bool context(const float* taps, int64_t rows, int64_t pos, std::string& err) {
        if (is_rad_df2) return rad_df2.context(taps, rows, pos, err);
        return is_bdraft ? bdraft.context(taps, rows, pos, err) : df2.context(taps, rows, pos, err);
    }
    bool draft(const float* taps, int rows, int64_t pos, int32_t anchor, int32_t* out, float* prob, std::string& err) {
        if (is_rad_df2) return rad_df2.draft(taps, rows, pos, anchor, out, prob, err);
        return is_bdraft ? bdraft.draft(taps, rows, pos, anchor, out, prob, err)
                         : df2.draft(taps, rows, pos, anchor, out, prob, err);
    }
    bool draft_after_prompt(int32_t anchor, int64_t pos, int32_t* out, float* prob, std::string& err) {
        if (is_rad_df2) return rad_df2.draft(anchor, pos, out, prob, err);
        return bdraft.draft(anchor, pos, out, prob, err);
    }
    void note_rows(const int32_t* ids, int64_t n, int64_t pos) {
        if (is_rad_df2) rad_df2.note_rows(ids, n, pos);
        else if (is_bdraft) bdraft.note_rows(ids, n, pos);
        else df2.note_rows(ids, n, pos);
    }
    void set_draft_sampling(const strata::kernels::SamplerParams& sp, bool coupled) {
        if (is_rad_df2) rad_df2.set_draft_sampling(sp, coupled);
        else if (is_bdraft) bdraft.set_draft_sampling(sp, coupled);
        else df2.set_draft_sampling(sp, coupled);
    }
    const strata::spec::DraftDist* draft_dists() const {
        if (is_rad_df2) return rad_df2.draft_dists();
        return is_bdraft ? bdraft.draft_dists() : df2.draft_dists();
    }
    int n_draft_dists() const {
        if (is_rad_df2) return rad_df2.n_draft_dists();
        return is_bdraft ? bdraft.n_draft_dists() : df2.n_draft_dists();
    }
    void clear_draft_dists() {
        if (is_rad_df2) rad_df2.clear_draft_dists();
        else if (is_bdraft) bdraft.clear_draft_dists();
        else df2.clear_draft_dists();
    }
    /// Released from VRAM and RAM, the model's taps off and its windows' extra copies freed (as without the pack)
    void release(strata::core::PlainModel& model) {
        model.set_draft_subset_sync({});
        df2.release();
        bdraft.release();
        rad_df2.release();
        loaded = deferred = false;
        model.taps_off();
        std::string e;
        model.set_window_drafts(0, e);
        give_back(model);
    }
    /// The expert tier that gave up its room for the 16-row windows' copies grows back (vram: to the reserve it
    /// started with) once they are freed
    void give_back(strata::core::PlainModel& model) {
        if (!borrowed) return;
        borrowed = false;
        std::string e, answer;
        if (!model.vram(-1, answer, e)) std::fprintf(stderr, "xestrata plain: %s\n", e.c_str());
    }
};

static int plain_serve(strata::core::PlainModel& model, const strata::core::PlainOptions& opt, const std::string& arch,
                       const std::vector<int32_t>& eos, const std::string& profile_save, double save_min,
                       ConversationCache& cache, ConversationFolder& folder, const ControlVectors& cvecs,
                       PlainDrafters& dr, const strata::spec::WideCalibResult& wide_calib,
                       const strata::program::PhaseSampling& base_phase_sampling,
                       const strata::kernels::SamplerParams& cli_sp_defaults, uint64_t topo_gen,
                       float default_flex_lambda, float default_flex_alpha, int default_flex_max_tokens) {
    // the reader thread outlives this function (it is detached and ends with the process), so what it shares is
    // owned by both (strata/core/stdin_lines.hpp, the three engines' one reader)
    strata::core::StdinLines in;
    std::atomic<bool>& stop_req = in.stop();
    const int64_t ctx = model.max_cells(), V = model.vocab(), N = model.spec().n_embd;
    // the tokens the state holds, positions 0 .. live.size() - 1; a picture's cells as keys of their own (below)
    std::vector<int32_t> live;
    bool live_wss = false;       // true when `live` was built under WSS-perturbed norm weights (never persist to disk)
    std::shared_ptr<const strata::core::ConversationDiskOrigin> live_origin;
    int64_t live_prompt = 0;     // how many of them the last request sent (its prompt)
    // --vision: the pictures' rows (img_rows, row_ptr by position), the cells' M-RoPE positions (pos3, the identity
    // while no request has pictures)
    int32_t image_pad = -1;
    if (opt.vision) {
        if (arch == "inkling2_loop") {
            image_pad = token_id(opt.gguf, "<|unused_200054|>");
            if (image_pad < 0) image_pad = 200054;
        } else {
            image_pad = token_id(opt.gguf, "<|image_pad|>");
            if (image_pad < 0 && arch == "qwen35") image_pad = 248056;
        }
    }
    // --prompt-cache: the live conversation's checkpoints, each a prefix of `live` (Checkpoint)
    std::vector<Checkpoint> checks;
    uint64_t check_clock = 0;
    if (!model.recurrent()) cache.checkpoints = 0;
    if (cache.turn == -2) {
        cache.turn = token_id(opt.gguf, "<|im_start|>");
        if (cache.turn < 0) cache.turn = token_id(opt.gguf, "<|start|>");   // Harmony's (llm-jp-4.1)
    }
    // --batch (docs/BATCHING.md, Qwen3.8-Flash-Next's protocol): `BGEN <slot> <max_new> ...` reads the prompt and its
    // first token as a GEN 1 in the live session, whose state is then copied into the slot (BADM <slot> 1); the
    // active slots decode together, a row each in a window, while no line waits (`BT <slot> <id>`, then `BDONE <slot>
    // <generated> <finish> <ms>`); BSTOP ends one at its next window.  A slot keeps its conversation when it is done
    // (its state and its turn's checkpoint), and a request that goes on from it copies it back into the live session.
    struct BSlot {
        bool partial = false, partial_from0 = false;  // a yielded prefill and its original start
        bool active = false, stop = false, held = false;   // decoding; BSTOP; holds a conversation (`ids`)
        int32_t x = -1;                // the token to read next (not in the state yet)
        int32_t d = -1;                // --batch-mtp: the MTP layer's draft after it (-1: none)
        int64_t p = 0, produced = 0, max_new = 0;
        std::vector<int32_t> ids;      // the tokens its state holds
        std::vector<Checkpoint> checks;
        strata::kernels::SamplerParams sp;
        int pen_n = 0;                 // its penalty window (0: none), so its rows get their own history
        int64_t reply0 = 0;            // where its reply began in `ids` (the penalty window's start)
        Clock::time_point t0;
        std::shared_ptr<const strata::core::ConversationDiskOrigin> disk_origin;
    };
    std::vector<BSlot> bs((size_t) model.batch_slot_count());
    bool nonfinite_batch = false;
    auto batch_on = [&] { return std::any_of(bs.begin(), bs.end(), [](const BSlot& b) { return b.active; }); };
    auto slot_done = [&](size_t b, const char* why) {
        BSlot& s = bs[b];
        s.active = s.stop = false;
        s.held = true;
        std::printf("BDONE %d %lld %s %.1f\n", (int) b, (long long) s.produced, why,
                    std::chrono::duration<double, std::milli>(Clock::now() - s.t0).count());
    };
    // --batch-groups (batch_groups.hpp, Qwen3.8-Flash-Next's rule): with a layer split the slots in groups pipelined
    // through the stages, each stage on another group at once (pipe_step); their windows carry no drafts, so
    // --batch-mtp is off beside them, as there
    int groups = 1;
    bool slot_drafts = model.batch_drafts();
    if (!bs.empty()) {
        namespace bg = strata::program::batch_groups;
        bg::Input bin;
        bin.set = opt.batch_groups != 0;
        bin.auto_given = opt.batch_groups < 0;
        bin.given = std::max(1, opt.batch_groups);
        bin.batch = (int) bs.size();
        bin.later_stages = model.stages() - 1;
        bin.batch_mtp = slot_drafts;
        bin.mtp_serial = strata::core::pick_from_env("BATCH_MTP_SERIAL") == strata::core::Pick::On;
        const bg::Result r = bg::resolve(bin);
        groups = r.groups;
        if (r.from_auto && r.serial != bg::Serial::None)
            std::fprintf(stderr, "xestrata (%s): --batch-groups auto: 1 group of %zu slots - %s does not run in pipelined "
                                 "groups; --batch-groups %d would pipeline them and turn it off\n", arch.c_str(),
                         bs.size(), bg::serial_what(r.serial), r.would_be);
        if (groups > 1 && (model.stages() < 2 || bs.size() % (size_t) groups != 0)) {
            std::fprintf(stderr, "xestrata (%s): --batch-groups %d is off: it needs a layer split and to divide the %zu "
                                 "slots\n", arch.c_str(), groups, bs.size());
            groups = 1;
        }
        if (groups > 1) {
            std::fprintf(stderr, "xestrata (%s): --batch-groups: %d groups of %zu slots pipelined through the %d stages%s\n",
                         arch.c_str(), groups, bs.size() / (size_t) groups, model.stages(),
                         slot_drafts ? "; --batch-mtp is off beside them (XESTRATA_BATCH_MTP_SERIAL=1 or --batch-groups 1 "
                                       "keeps it in one group)" : "");
            slot_drafts = false;
        }
    }
    // the slot reads its token and takes y after it; false when that ends it
    auto take = [&](size_t b, int32_t y) {
        BSlot& s = bs[b];
        s.ids.push_back(s.x);
        ++s.p;
        s.x = y;
        ++s.produced;
        std::printf("BT %d %d\n", (int) b, (int) y);
        if (std::find(eos.begin(), eos.end(), y) != eos.end()) slot_done(b, "stop");
        else if (s.produced >= s.max_new) slot_done(b, "length");
        return s.active;
    };
    // one batch window over the active slots.  --batch-mtp: a slot's row is followed by its draft while the window
    // has room; the slot moves two tokens when the draft is the token after its row, else its recurrent states go
    // back to its first row's.  Then the MTP layer reads the rows each going slot kept, and drafts its next token.
    auto batch_step = [&](std::string& berr) -> bool {
        std::vector<int32_t> toks, outs;
        std::vector<int> rows;
        std::vector<int64_t> at;
        std::vector<strata::kernels::SamplerParams> sps;
        const bool drafts = slot_drafts;
        std::vector<size_t> go;
        for (size_t b = 0; b < bs.size(); ++b) {
            BSlot& s = bs[b];
            if (!s.active) continue;
            if (s.stop) { slot_done(b, "cancel"); continue; }
            if (s.p + 1 >= ctx) { slot_done(b, "length"); continue; }
            go.push_back(b);
        }
        int room = opt.max_t - (int) go.size();
        for (const size_t b : go) {
            BSlot& s = bs[b];
            toks.push_back(s.x);
            rows.push_back((int) b);
            at.push_back(s.p);
            sps.push_back(s.sp);
            if (drafts && s.d >= 0 && room > 0 && s.p + 2 < ctx && s.produced + 1 < s.max_new) {
                toks.push_back(s.d);
                rows.push_back((int) b);
                at.push_back(s.p + 1);
                sps.push_back(s.sp);
                --room;
            } else {
                s.d = -1;
            }
        }
        if (toks.empty()) {
            std::fflush(stdout);
            return true;
        }
        // each penalised slot's reply tail for its row's penalty window (set_slot_history): the tokens its session
        // consumed since its reply began, the token this window feeds not in it yet
        for (const size_t b : go) {
            const BSlot& s = bs[b];
            if (s.pen_n <= 0) continue;
            const int64_t from = std::max<int64_t>(0, std::min<int64_t>(s.reply0, (int64_t) s.ids.size()));
            model.set_slot_history((int) b, s.ids.data() + from, (int64_t) s.ids.size() - from);
        }
        outs.resize(toks.size());
        if (!model.forward_slots(toks.data(), rows.data(), at.data(), sps.data(), (int) toks.size(), outs.data(), berr))
            return false;
        if (model.nonfinite_logits()) { nonfinite_batch = true; return true; }
        std::vector<int> mslot, mrow;
        std::vector<int32_t> mtok;
        std::vector<int64_t> mpos;
        std::vector<strata::kernels::SamplerParams> msp;
        for (size_t i = 0; i < rows.size();) {
            const size_t b = (size_t) rows[i];
            const bool two = i + 1 < rows.size() && rows[i + 1] == rows[i];
            const int32_t d = bs[b].d;
            bool going = take(b, outs[i]);
            int kept = 1;
            if (two) {
                // the draft's row stays in the state when it was the token taken and the slot read it (it did not end
                // there); else the slot's recurrent states go back to its first row's
                if (going && outs[i] == d) {
                    going = take(b, outs[i + 1]);
                    kept = 2;
                } else if (!model.slot_rollback((int) b, berr)) {
                    return false;
                }
            }
            bs[b].d = -1;
            if (drafts && going)
                for (int t = 0; t < kept; ++t) {   // row t of this slot and the token after it, a position on
                    mslot.push_back((int) b);
                    mrow.push_back((int) i + t);
                    mtok.push_back(outs[i + (size_t) t]);
                    mpos.push_back(at[i + (size_t) t] + 1);
                }
            if (drafts && going) msp.push_back(bs[b].sp);
            i += two ? 2 : 1;
        }
        if (!mslot.empty()) {
            std::vector<int32_t> next_d(msp.size(), -1);
            if (!model.mtp_slots(mslot.data(), mrow.data(), mtok.data(), mpos.data(), msp.data(), (int) mslot.size(),
                                 next_d.data(), berr))
                return false;
            size_t j = 0;
            for (size_t i = 0; i < mslot.size(); ++i)
                if (i + 1 == mslot.size() || mslot[i + 1] != mslot[i]) bs[(size_t) mslot[i]].d = next_d[j++];
        }
        std::fflush(stdout);
        return true;
    };
    // --batch-groups: one tick of the pipeline.  The next group (in turn) not in the stages enters the first with a row
    // for each of its active slots, unless `drain` (a line is to be read: the live session needs the stages); the
    // group the last stage finished takes its tokens.
    std::vector<strata::core::PlainModel::GroupWindow> gw((size_t) groups);
    std::vector<char> in_flight((size_t) groups, 0);
    int next_group = 0;
    const size_t gsize = bs.size() / (size_t) groups;
    auto pipe_step = [&](std::string& berr, bool drain) -> bool {
        strata::core::PlainModel::GroupWindow* enter = nullptr;
        for (int i = 0; i < groups && enter == nullptr && !drain; ++i) {
            const int g = (next_group + i) % groups;
            if (in_flight[(size_t) g]) continue;
            auto& w = gw[(size_t) g];
            w.tokens.clear();
            w.slot.clear();
            w.pos.clear();
            w.sp.clear();
            w.group = g;
            for (size_t b = (size_t) g * gsize; b < (size_t) (g + 1) * gsize; ++b) {
                BSlot& s = bs[b];
                if (!s.active) continue;
                if (s.stop) { slot_done(b, "cancel"); continue; }
                if (s.p + 1 >= ctx) { slot_done(b, "length"); continue; }
                w.tokens.push_back(s.x);
                w.slot.push_back((int) b);
                w.pos.push_back(s.p);
                w.sp.push_back(s.sp);
            }
            if (!w.tokens.empty()) {
                enter = &w;
                in_flight[(size_t) g] = 1;
                next_group = (g + 1) % groups;
            }
        }
        if (enter != nullptr)   // the entering group's rows: their slots' reply tails (set_slot_history)
            for (const int b : enter->slot) {
                const BSlot& s = bs[(size_t) b];
                if (s.pen_n <= 0) continue;
                const int64_t from = std::max<int64_t>(0, std::min<int64_t>(s.reply0, (int64_t) s.ids.size()));
                model.set_slot_history(b, s.ids.data() + from, (int64_t) s.ids.size() - from);
            }
        if (enter != nullptr || !model.pipe_empty()) {
            strata::core::PlainModel::GroupWindow* done = nullptr;
            if (!model.pipe_tick(enter, done, berr)) return false;
            if (done != nullptr) {
                if (model.nonfinite_logits()) nonfinite_batch = true;
                else for (size_t i = 0; i < done->slot.size(); ++i) take((size_t) done->slot[i], done->out[i]);
                in_flight[(size_t) done->group] = 0;
            }
        }
        std::fflush(stdout);
        return true;
    };
    auto invalidate_failure = [&](const auto& origin) {
        if (!origin) return;
        std::error_code ec;
        if (std::filesystem::last_write_time(origin->path, ec) != origin->modified || ec) return;
        const bool removed = std::filesystem::remove(origin->path, ec);
        folder.forget(origin->path);
        std::fprintf(stderr, "xestrata (%s): non-finite logits: %s conversation checkpoint %s\n",
                     arch.c_str(), removed ? "deleted" : "dropped from the index but could not delete",
                     origin->path.filename().string().c_str());
    };
    auto recover_nonfinite = [&](bool solo, std::string& err) {
        if (solo && !nonfinite_batch) invalidate_failure(live_origin);
        // A batched head shares one sticky flag: only a single running slot has unambiguous provenance.
        const auto active = std::count_if(bs.begin(), bs.end(), [](const BSlot& b) { return b.active; });
        for (size_t b = 0; b < bs.size(); ++b) {
            if (bs[b].active) {
                if (nonfinite_batch && active == 1) invalidate_failure(bs[b].disk_origin);
                slot_done(b, "nonfinite");
            }
            bs[b] = BSlot{};
        }
        while (!model.pipe_empty())
            if (!pipe_step(err, true)) return false;
        nonfinite_batch = false;
        live_origin.reset();
        live.clear();
        live_prompt = 0;
        checks.clear();
        cache.clear_all();
        std::fprintf(stderr, "xestrata (%s): non-finite logits: repairing L1 and clearing conversation state\n",
                     arch.c_str());
        std::fflush(stdout);
        return model.repair_nonfinite(err);
    };
    // the checkpoints of `live` past its first `upto` tokens no longer hold its cells
    auto drop_checks_past = [&](int64_t upto) {
        checks.erase(std::remove_if(checks.begin(), checks.end(), [&](const Checkpoint& c) { return c.len > upto; }),
                     checks.end());
    };
    std::vector<strata::program::MediaBlock> req_media_blocks;
    strata::core::Vision vision_dyn;
    bool vision_dyn_ready = false;
    strata::program::MediaCache media_cache;
    if (opt.vision && !opt.vision_path.empty()) {
        std::string verr;
        const auto vt0 = Clock::now();
        if (!vision_dyn.open_staged(opt.vision_path, verr)) {
            std::fprintf(stderr, "xestrata (%s): dynamic vision encoder unavailable (%s): falling back to sidecar\n",
                         arch.c_str(), verr.c_str());
        } else if (vision_dyn.dim() != N) {
            std::fprintf(stderr,
                         "xestrata (%s): dynamic vision projection_dim %lld != model n_embd %lld: disabled\n",
                         arch.c_str(), (long long) vision_dyn.dim(), (long long) N);
        } else {
            vision_dyn_ready = true;
            std::fprintf(stderr,
                         "xestrata (%s): dynamic vision encoder staged in host RAM (%.2f GiB weights, 0 MiB VRAM "
                         "idle) in %.1f s\n",
                         arch.c_str(), (double) vision_dyn.weight_bytes() / 1073741824.0,
                         std::chrono::duration<double>(Clock::now() - vt0).count());
        }
    }
    std::vector<const float*> row_ptr;
    std::vector<int32_t> pos3;
    bool pos3_identity = true;
    // a session file's identity: the model file (its name and size) and the context, which fix the state's shape
    std::string model_id;
    {
        std::ifstream f(opt.gguf, std::ios::binary | std::ios::ate);
        model_id = opt.gguf.substr(opt.gguf.find_last_of("/\\") + 1) + " " + std::to_string((long long) f.tellg()) +
                   " " + std::to_string((long long) ctx) + " wss=0";
    }
    // --conversation-save: a file is read back only by this engine version on the same model file (its size and
    // time) with the same K/V layout and layer split, as Qwen3.8-Flash-Next's fingerprint
    if (folder.on()) {
        folder.id = "engine=" STRATA_VERSION "\n" + model_id + "\nmodel=" +
                    strata::core::conversation_file_identity(opt.gguf) + "\nkv_int8=" +
                    std::to_string((int) model.options().kv_int8) + " kv_q4=" + std::to_string(model.options().kv_q4) +
                    " kv_tcq=" + std::to_string(model.options().kv_tcq) +
                    " kv_i4r=" + std::to_string(model.options().kv_i4r) + " kv_ram=" +
                    std::to_string((int) opt.kv_ram) + " kv_page=" + std::to_string((long long) model.attn_shapes().page_size) +
                    " cvec=" + std::to_string((unsigned long long) cvecs.digest) +
                    " split=";
        for (const int64_t k : model.split_points()) folder.id += std::to_string((long long) k) + ",";
        folder.on_async_done = [arch](size_t tokens, const std::string& why, size_t bytes, double ms,
                                      const std::string& ferr) {
            if (ferr.empty())
                std::fprintf(stderr, "xestrata (%s): conversation save: wrote %zu tokens (%s, %zu MiB) in %.1f ms\n",
                             arch.c_str(), tokens, why.c_str(), bytes >> 20, ms);
            else
                std::fprintf(stderr, "xestrata (%s): conversation save: %s\n", arch.c_str(), ferr.c_str());
        };
        std::string ferr;
        if (folder.open(ferr))
            std::fprintf(stderr, "xestrata (%s): conversation save: %s holds %zu usable conversations (queue=%lld MiB)%s\n",
                         arch.c_str(), folder.dir.string().c_str(), folder.entry_count(), (long long) folder.queue_mib,
                         folder.compress ? "; writing compressed" : "");
        else {
            std::fprintf(stderr, "xestrata (%s): conversation save: %s; not saving conversations\n", arch.c_str(),
                         ferr.c_str());
            folder.dir.clear();
        }
    }
    // a conversation the RAM cache lets go, to the folder (when it has one): queued asynchronously so serve stays non-blocking
    auto to_folder = [&](std::vector<int32_t>&& fids, strata::core::PlainModel::Snapshot&& snap,
                         std::vector<Checkpoint>&& cks, const char* why, bool flush_if_full = false) {
        // (the files hold states made with unperturbed weights and a loaded control vector on, the start's setting)
        if (!folder.on() || fids.empty() || model.wss_active() || live_wss ||
            (strata::kernels::cvec().loaded() && !strata::kernels::cvec_enabled())) return;
        std::string ferr;
        if (!folder.enqueue(std::move(fids), std::move(snap), std::move(cks), why, ferr, flush_if_full))
            std::fprintf(stderr, "xestrata (%s): conversation save: %s\n", arch.c_str(), ferr.c_str());
    };
    // the live conversation itself to the folder, when the RAM cache cannot take it (queued asynchronously)
    auto live_to_folder = [&](const char* why, bool flush_if_full = false) {
        if (!folder.on() || live.empty() || model.wss_active() || live_wss) return;
        int64_t need = (int64_t) model.state_bytes((int64_t) live.size());
        for (const Checkpoint& c : checks) need += (int64_t) c.snap->bytes();
        if (!flush_if_full && !folder.can_enqueue((size_t) need, (int64_t) live.size())) return;
        auto avail = strata::core::available_host_bytes();
        if ((!avail || (int64_t) *avail - need <= cache.min_free) && folder.queued_bytes() > 0) {
            folder.flush();
            strata::core::release_free_heap();
            avail = strata::core::available_host_bytes();
        }
        if (!avail || (int64_t) *avail - need <= cache.min_free) return;
        strata::core::PlainModel::Snapshot snap;
        std::string serr;
        if (model.save_state((int64_t) live.size(), snap, serr)) {
            std::vector<int32_t> fids = live;
            std::vector<Checkpoint> fcks = checks;
            to_folder(std::move(fids), std::move(snap), std::move(fcks), why, flush_if_full);
        } else {
            std::fprintf(stderr, "xestrata (%s): conversation save: %s\n", arch.c_str(), serr.c_str());
        }
    };
    auto folder_expired_at = Clock::now();
    std::vector<int32_t> out((size_t) std::max(opt.max_t, strata::spec::kWideCopyMaxTokens) + 2);
    std::string err;
    // the start's measurement of the drafters (below, before READY)
    std::deque<std::string> probe_lines;
    std::vector<strata::spec::ProbeArm> probe_arms;
    std::vector<strata::spec::ProbeRun> probe_runs;
    strata::spec::StaticDrafter static_drafter;
    const int static_mode = static_drafter.configure((int32_t) model.vocab());
    bool static_selected = static_mode == 1;
    int block_selected = strata::core::wide_window() == strata::core::WideWindow::On ? 1 : 0;
    bool probe_running = false, drafting_off = false;
    int probe_stdout = -1;
    size_t probe_free0 = 0;
    Clock::time_point probe_t0;
    strata::spec::DrafterPolicy drafter_policy;   // both drafters kept: MTP or DFlash2 per request
    strata::spec::DrafterPolicy copy_hybrid_policy = strata::spec::DrafterPolicy::make_copy_hybrid_policy();
    strata::spec::HybridDraftController hybrid_ctrl;
    std::string draft_rule = opt.draft_rule;      // a request without a draft= key (both kept: learn)
    strata::spec::DraftCosts dcosts;              // --draft-costs: the MTP windows' table, opened at the first request
    bool dc_tried = opt.draft_costs.empty();
    auto free_mib = [&]() -> long long {
        if (model.is_cpu()) return 0;
        size_t fb = 0, tb = 0;
        strata::gpu::mem_info(&fb, &tb);
        return (long long) (fb >> 20);
    };
    uint64_t last_helper_req_seq = 0;
    // the INFO line, the watchdog and READY: at once, or after the start's measurement of the drafters (below)
    auto announce = [&]() {
        {   // Qwen3.8-Flash-Next's fields where these models have them (the server reads them: grammar, logit_bias,
            // batch_slots, experts_ram and arena_mib, vram_free_mib, igc_workaround, svm_workaround, engine)
            size_t free_b = 0, total_b = 0;
            if (!model.is_cpu()) strata::gpu::mem_info(&free_b, &total_b);
            const std::string igc = model.is_cpu() ? std::string() : strata::core::compiler_workaround();
            // Ubuntu's 7.0.0 ABI 40 and later: the kernel whose xe-driver SVM the runtime turned off, "none" otherwise
            const std::string svm = model.is_cpu() ? std::string() : strata::core::svm_workaround();
            strata::program::TopoInfoFields topo_info;
            topo_info.topo_gen = topo_gen;
            if (model.is_cpu()) {
                topo_info.topo_role = "cpu";
                topo_info.stage_pcis = "none";
                topo_info.helper_pci = "none";
                topo_info.helper_pcis = "none";
                topo_info.helper_lendable = 0;
                topo_info.helper_mib = 0;
                topo_info.helper_fixed_mib = 0;
            } else {
                const auto sdevs = model.stage_devices();
                std::string s_pcis;
                for (size_t si = 0; si < sdevs.size(); ++si) {
                    if (si > 0) s_pcis += ',';
                    s_pcis += strata::program::normalize_pci(strata::core::device_info(sdevs[si]).pci);
                }
                topo_info.stage_pcis = s_pcis.empty() ? "none" : s_pcis;
                const auto hdevs = model.configured_helper_devices();
                if (!hdevs.empty()) {
                    topo_info.helper_pci = strata::program::normalize_pci(strata::core::device_info(hdevs[0]).pci);
                    topo_info.helper_pcis.clear();
                    for (size_t hi = 0; hi < hdevs.size(); ++hi) {
                        if (hi > 0) topo_info.helper_pcis += ',';
                        topo_info.helper_pcis +=
                            strata::program::normalize_pci(strata::core::device_info(hdevs[hi]).pci);
                    }
                } else {
                    topo_info.helper_pci = "none";
                    topo_info.helper_pcis = "none";
                }
                if (model.tp_degree() > 1) {
                    topo_info.topo_role = "tp";
                    topo_info.tp_degree = model.tp_degree();
                    topo_info.helper_pci = "none";
                    topo_info.helper_pcis = "none";
                    topo_info.helper_lendable = 0;
                    topo_info.helper_mib = 0;
                    topo_info.helper_fixed_mib = 0;
                } else {
                    if (sdevs.size() >= 2u) topo_info.topo_role = "split";
                    else if (!hdevs.empty()) topo_info.topo_role = "helper";
                    else topo_info.topo_role = "alone";
                    topo_info.helper_lendable =
                        (topo_info.topo_role == "helper" && hdevs.size() == 1u && model.helper_lendable()) ? 1 : 0;
                    const uint64_t h_bytes = model.helper_held_bytes();
                    const uint64_t hf_bytes = model.helper_fixed_bytes();
                    topo_info.helper_mib = (int64_t) ((h_bytes + (1ull << 20) - 1ull) >> 20);
                    topo_info.helper_fixed_mib = (int64_t) ((hf_bytes + (1ull << 20) - 1ull) >> 20);
                }
            }
            auto info = strata::program::InfoLine();
            info.add("logit_bias", 1)
                .add("context", (long long) ctx)
                .add("kv", kv_name(model.options()))
                .add("kv_resident", (long long) model.kv_resident())
                .add("expert_slots", (long long) model.slots())
                .add("expert_cache_mib", (long long) (model.tier_bytes() >> 20))
                .add("spec", drafting_off ? 1 : dr.loaded && !model.drafts() ? dr.window : model.drafts() + 1)
                .add("vram_free_mib", (long long) (free_b >> 20))
                .add("arena_mib", (long long) (model.experts_ram_bytes() >> 20))
                .add_f("spec_min_p", opt.spec_min_p)
                .add("spec_window", opt.spec_window)
                .add("conversation_cache_mib", (long long) (cache.budget >> 20))
                .add("conversation_cache_slots", cache.slots)
                .add("conversation_cache_min_free_mib", (long long) (cache.min_free >> 20))
                .add("vram_elastic", model.vram_elastic() ? 1 : 0)
                .add("batch_slots", bs.size())
                .add("batch_groups", groups)
                .add("slot_cache", bs.empty() ? 0 : 1)
                .add("experts_ram", model.experts_ram())
                .add("igc_workaround", igc.empty() ? "none" : igc.c_str())
                .add("svm_workaround", svm.empty() ? "none" : svm)
                .add("grammar", strata::core::grammar_built() ? 1 : 0)
                .add("script_table", 3)
                .add("cvec", cvecs.summary)
                .add("vision_dynamic", vision_dyn_ready ? 1 : 0)
                .add("media_cache", opt.vision ? 1 : 0)
                .add("sycl_backend", [&]() -> std::string {
                    if (opt.cpu) return "cpu";
                    const std::string& b = strata::core::device_info(0).backend;
                    if (b == "Level Zero") return "level_zero";
                    if (b == "CUDA") return "cuda";
                    if (b == "HIP") return "hip";
                    if (b == "OpenCL") return "opencl";
                    std::string low = b;
                    for (char& ch : low) ch = (ch == ' ') ? '_' : (char) std::tolower((unsigned char) ch);
                    return low.empty() ? "unknown" : low;
                }())
                .add("pipeline_windows", std::max(0, model.options().pipeline_windows));
            topo_info.append_to(info);
            if (model.has_qsa()) info.add("qsa", 1);
            if (model.is_loop()) {
                const char* dr_name = model.has_dspark() ? "dspark"
                                    : dr.loaded          ? (dr.is_bdraft ? "bdraft2" : "dflash2")
                                                         : "none";
                const char* dr_state = drafting_off       ? "off"
                                     : model.has_dspark() ? "dspark"
                                     : dr.loaded          ? (dr.is_bdraft ? "bdraft2" : "dflash2")
                                                          : "off";
                info.add("drafter", dr_name).add("drafting", dr_state);
            }
            info.print();
        }
        strata::core::start_serve_watchdog();   // the same watchdog as Qwen3.8-Flash-Next's serve (watchdog.hpp)
        strata::core::progress_at("idle");
        strata::platform::settle_before_ready();
        strata::platform::downgrades_say();   // the start's fallbacks (the server keeps them: /v1/status)
        std::printf("READY %lld stop\n", (long long) ctx);
        std::fflush(stdout);
    };
    auto probe_finish = [&]() {
        std::fflush(stdout);
        if (probe_stdout >= 0) strata::platform::stdout_restore(probe_stdout);
        probe_stdout = -1;
        probe_running = false;
        model.set_frozen(false);
        strata::core::window_choices_paused() = false;
        const long long free_during = free_mib();
        const strata::spec::DraftProbe judge;
        const strata::spec::ProbeVerdict v = judge.decide(probe_arms, probe_runs, model.drafts() + 1);
        std::fprintf(stderr, "xestrata (%s): %s (%.1f s)\n", arch.c_str(), v.line.c_str(),
                     std::chrono::duration<double>(Clock::now() - probe_t0).count());
        if (v.measured && static_mode < 0) static_selected = v.df2_static;
        if (v.measured && strata::core::wide_window() == strata::core::WideWindow::Auto) block_selected = v.df2_block;
        const strata::spec::Drafter df2_kind =
            dr.is_block_drafter() ? strata::spec::Drafter::Bdraft2 : strata::spec::Drafter::Df2;
        strata::spec::Drafter keep = v.measured ? v.keep : model.drafts() > 0 ? strata::spec::Drafter::Mtp : df2_kind;
        // DFlash2 kept only where the VRAM it took from the reserve leaves the reserve the start had (a long prompt's
        // buffers come out of it).  Not --draft dflash2's: it was loaded before the tier, which was sized around it, so
        // it took nothing from the reserve; dropped, the run had no drafter at all (RX 9060 XT, 1K and 32K, 2026-11-15)
        size_t fb = 0, tb = 0;
        strata::gpu::mem_info(&fb, &tb);
        const long long reserve = opt.reserve_mib >= 0 ? (long long) opt.reserve_mib : (long long) (tb >> 20) / 32;
        if (keep == df2_kind && dr.deferred && free_during < reserve) {
            std::fprintf(stderr, "xestrata (%s): the drafter is not kept: with it %lld MiB of VRAM stay free, less than the "
                                 "%lld MiB reserve\n", arch.c_str(), free_during, reserve);
            keep = model.drafts() > 0 ? strata::spec::Drafter::Mtp : strata::spec::Drafter::None;
        }
        if (dr.loaded && keep != df2_kind)
            dr.release(model);   // one drafter is kept
        // the MTP layer that lost: its own weights, graphs and 2-bit head back (its K/V pool and its experts' places
        // in the tier stay: a saved state carries the one, the tier's layout holds the other)
        if (keep != strata::spec::Drafter::Mtp && model.drafts() > 0) {
            const uint64_t back = model.release_mtp(dr.loaded);
            std::fprintf(stderr, "xestrata (%s): the MTP layer's weights released (%llu MiB of VRAM back; its K/V and "
                                 "its experts' places stay)\n", arch.c_str(), (unsigned long long) (back >> 20));
        }
        if (dr.loaded && dr.is_bdraft && dr.bdraft.head_auto()) {
            std::string he;
            if (!dr.bdraft.finish_head_choice(v.measured && v.bdraft_shead, he))
                std::fprintf(stderr, "xestrata (%s): %s\n", arch.c_str(), he.c_str());
        }
        if (dr.loaded) {
            dr.deferred = false;
            draft_rule = "df2";
        }
        // the 8-row window measured faster: the 16-row window's recurrent copies go back, and the expert tier that
        // gave up their room grows back into it; no VRAM is kept for windows that are not taken (RX 9060 XT,
        // Qwen3.6-35B-A3B, 32K: 8 rows 66.6 tok/s, 16 rows 63.8, 2026-11-15)
        if (dr.loaded && !dr.is_block_drafter() && v.measured && block_selected == 0 &&
            dr.window > strata::core::Dflash2Drafter::kRows) {
            const long long f0 = free_mib();
            const int64_t slots0 = model.slots();
            std::string e;
            if (!model.set_window_drafts(strata::core::Dflash2Drafter::kDrafts, e)) {
                std::fprintf(stderr, "xestrata (%s): %s\n", arch.c_str(), e.c_str());
            } else {
                dr.window = strata::core::Dflash2Drafter::kRows;
                const long long back = free_mib() - f0;
                dr.give_back(model);
                std::fprintf(stderr, "xestrata (%s): DFlash2 drafts in 8-row windows: the 16-row windows' copies given "
                                     "back (%lld MiB), the expert tier %lld -> %lld slots\n", arch.c_str(), back,
                             (long long) slots0, (long long) model.slots());
            }
        }
        drafting_off = keep == strata::spec::Drafter::None;
        if (keep == strata::spec::Drafter::Mtp && v.spec > 0) model.set_mtp_drafts(v.spec - 1);
        model.draft_policy() = strata::spec::DraftPolicy(model.draft_policy().top_size());
        drafter_policy = strata::spec::DrafterPolicy();
        copy_hybrid_policy = strata::spec::DrafterPolicy::make_copy_hybrid_policy();
        hybrid_ctrl.reset_request();
        std::fprintf(stderr, "xestrata (%s): drafting: %s; VRAM free %lld MiB before the measurement, %lld with every "
                             "drafter loaded, %lld now\n", arch.c_str(),
                     dr.loaded
                         ? (dr.is_bdraft
                                ? (dr.bdraft.uses_shead() ? "bdraft2 (SHEAD 512)" : "bdraft2 (full head)")
                                : dr.is_rad_df2
                                      ? (dr.rad_df2.uses_u2_head() ? "dflash2 (.rad u2+rescore)"
                                                                   : "dflash2 (.rad full head)")
                                      : "DFlash2")
                     : drafting_off    ? "no drafter"
                                       : ("the MTP layer, window " + std::to_string(model.drafts() + 1)).c_str(),
                     (long long) (probe_free0 >> 20), free_during, free_mib());
        announce();
    };
    // ---- the start's measurement of the drafters (strata/spec/draft_probe.hpp), before READY, as Qwen3.8-Flash-Next's
    // (generate.cpp): short requests of a fixed text through this loop, one an arm (draft= and spec=), their output to
    // the null device and the tier frozen while they run; then the losers released and READY.  DFlash2 (auto) is
    // loaded here, beside everything else, where it leaves kProbeFreeMib free.
    probe_arms.clear();
    {
        const bool probe_ok = strata::spec::probe_enabled() && model.stages() == 1 && bs.empty() && !model.on_cpu();
        const bool want_arms = probe_ok && (((opt.draft == "auto" || opt.spec_auto) &&
                                              (model.drafts() > 0 || dr.deferred)) ||
                                             (dr.loaded && dr.is_bdraft && dr.bdraft.head_auto()) ||
                                             (dr.loaded && !dr.is_block_drafter() && static_mode < 0 && static_drafter.loaded()) ||
                                             (dr.loaded && !dr.is_block_drafter() && dr.window >= strata::kernels::kWindowMaxT &&
                                              strata::core::wide_window() == strata::core::WideWindow::Auto));
        size_t fb = 0, tb = 0;
        strata::gpu::mem_info(&fb, &tb);
        probe_free0 = fb;
        if (dr.deferred && want_arms) {
            if (model.tight_vram() && model.has_cpu_tail()) {
                std::fprintf(stderr,
                             "xestrata (%s): tight VRAM profile: omitting optional auxiliary draft head because "
                             "trunk blocks spilled to CPU (XESTRATA_TIGHT_VRAM=0 overrides)\n",
                             arch.c_str());
                dr.release(model);
            } else {
            // the pack, its buffers and logits (about), and the 8-row window's recurrent copies
            const int64_t need = (int64_t) dr.shape.bytes + (dr.is_block_drafter() ? (128ll << 20) : (256ll << 20)) +
                                 (int64_t) model.window_drafts_bytes(strata::core::Dflash2Drafter::kDrafts);
            // measured only where it could stay: the reserve still free beside it (probe_finish's rule); GLM-5.3-Flash on
            // the B70 left 230 MiB beside it, was measured for 128 s and could not stay
            const int64_t keep_free = std::max<int64_t>(kProbeFreeMib,
                                                        opt.reserve_mib >= 0 ? opt.reserve_mib : (int64_t) (tb >> 20) / 32);
            std::string e;
            if ((int64_t) fb - need < (keep_free << 20)) {
                std::fprintf(stderr, "xestrata (%s): DFlash2 is not measured: %lld MiB of VRAM free, it takes about %lld "
                                     "and %lld must stay free (the reserve: it could not stay): the MTP layer drafts\n",
                             arch.c_str(), (long long) (fb >> 20), (long long) (need >> 20), (long long) keep_free);
                dr.release(model);
            } else if (!dr.load(model, arch, e, (uint64_t) keep_free << 20)) {
                std::fprintf(stderr, "xestrata (%s): DFlash2 not loaded (%s): the MTP layer drafts\n", arch.c_str(),
                             e.c_str());
                dr.release(model);
            } else {
                if (free_mib() < (long long) keep_free && dr.is_bdraft && dr.bdraft.has_shead() && dr.bdraft.head_auto()) {
                    std::string se;
                    if (dr.bdraft.finish_head_choice(false, se))
                        std::fprintf(stderr, "xestrata (%s): bdraft2 SHEAD released to keep the VRAM reserve (%lld MiB "
                                             "free): using the target's output head\n", arch.c_str(), free_mib());
                }
                if (free_mib() < (long long) keep_free) {
                    std::fprintf(stderr, "xestrata (%s): DFlash2 released: less VRAM than the reserve is left free "
                                         "beside it: it could not stay\n", arch.c_str());
                    dr.release(model);
                }
            }
            }
        } else if (dr.deferred) {
            dr.release(model);
        }
        if (want_arms) {
            probe_arms = strata::spec::DraftProbe::arms(model.drafts() > 0, dr.loaded && !dr.is_block_drafter(),
                opt.draft == "auto", model.drafts() + 1, opt.spec_auto, dr.window,
                static_mode < 0 && static_drafter.loaded(),
                dr.window < strata::kernels::kWindowMaxT ? 0 : strata::core::wide_window() == strata::core::WideWindow::On ? 1
                    : strata::core::wide_window() == strata::core::WideWindow::Auto ? 2 : 0,
                static_mode == 1, /*dspark=*/false, /*dspark_spec=*/8,
                dr.loaded && dr.is_block_drafter(), dr.window,
                dr.loaded && dr.is_bdraft && dr.bdraft.head_auto());
        }
        std::vector<int32_t> prompt;
        if (probe_arms.size() >= 2 && !strata::artifact::is_strata_file(opt.gguf) &&
            !strata::artifact::is_yskn_text_file(opt.gguf)) {
            try {
                if (strata::rad::RadReader::probe(opt.gguf) || strata::rad::RadReader::probe_mix(opt.gguf)) {
                    strata::rad::RadReader rd;
                    std::string rerr;
                    if (rd.open(opt.gguf, rerr) && rd.vocab()) {
                        const auto& v = rd.vocab();
                        std::vector<std::string> toks;
                        toks.reserve(v.hdr->n_tokens);
                        for (uint32_t i = 0; i < v.hdr->n_tokens; ++i) toks.emplace_back(rd.str(v.tok_text[i]));
                        prompt = strata::spec::probe_prompt(toks);
                    }
                } else {
                    const strata::GgufFile vf(opt.gguf);
                    prompt = strata::spec::probe_prompt(vf.string_array("tokenizer.ggml.tokens"));
                }
            } catch (const std::exception& ex) {
                std::fprintf(stderr, "xestrata (%s): the drafters are not measured (the vocabulary: %s)\n", arch.c_str(),
                             ex.what());
            }
        }
        if (!prompt.empty()) {
            std::string ids;
            for (size_t i = 0; i < prompt.size(); ++i) ids += (i ? "," : "") + std::to_string(prompt[i]);
            const std::vector<int> plan = strata::spec::DraftProbe::plan((int) probe_arms.size());
            // Warm up any secondary block drafter before timed runs so kernel auto-tuning and wider verify graph
            // capture never skew the first counted run.
            for (size_t ai = 1; ai < probe_arms.size(); ++ai) {
                const strata::spec::ProbeArm& a = probe_arms[ai];
                if (a.drafter != strata::spec::Drafter::Df2) continue;
                probe_lines.push_back("GEN " + std::to_string(strata::spec::kProbeWarmTokens) + " ckpt=0 draft=" +
                                      strata::spec::drafter_name(a.drafter) + " spec=" + std::to_string(a.spec) +
                                      " probe=" + std::to_string(-(3 + (int) ai)) + " " + ids);
                break;
            }
            for (int k : plan) {
                const strata::spec::ProbeArm& a = probe_arms[(size_t) std::max(k, 0)];
                probe_lines.push_back("GEN " + std::to_string(k < 0 ? strata::spec::kProbeWarmTokens
                                                                  : strata::spec::probe_tokens()) + " ckpt=0 draft=" +
                                      (a.drafter == strata::spec::Drafter::None ? std::string("off")
                                                                                : strata::spec::drafter_name(a.drafter)) +
                                      " spec=" + std::to_string(a.spec) + " probe=" + std::to_string(k) + " " + ids);
            }
            probe_running = true;
            probe_t0 = Clock::now();
            model.set_frozen(true);
            strata::core::window_choices_paused() = true;
            std::fprintf(stderr, "xestrata (%s): measuring the drafters: %zu runs of %d tokens on a %zu-token text (%lld "
                                 "MiB of VRAM free with every drafter loaded)\n", arch.c_str(), plan.size(),
                         strata::spec::probe_tokens(), prompt.size(), free_mib());
            std::fflush(stdout);
            probe_stdout = strata::platform::stdout_mute();
        } else if (dr.loaded && dr.deferred) {
            std::fprintf(stderr, "xestrata (%s): DFlash2 released: the drafters could not be measured\n", arch.c_str());
            dr.release(model);
        }
    }
    if (!probe_running) announce();
    std::string line;
    // what the tier learned, every save_min minutes before the next request (at QUIT: after the loop), as
    // Qwen3.8-Flash-Next's serve does (#477)
    auto saved_at = std::chrono::steady_clock::now();
    for (;;) {
        if (model.nonfinite_logits() && !recover_nonfinite(false, err)) {
            std::printf("FATAL expert L1 repair failed: %s\n", err.c_str());
            std::fflush(stdout);
            return 1;
        }
        if (probe_running && probe_lines.empty()) probe_finish();   // the measurement's last request has run
        strata::platform::downgrades_say();   // a request's fallbacks, between whole lines
        if (!probe_lines.empty()) {   // the start's measurement's requests, before any line is read
            line = std::move(probe_lines.front());
            probe_lines.pop_front();
        } else if (batch_on()) {   // the slots decode while no line waits
            if (!in.try_next(line)) {
                strata::core::ProgressBusyScope busy_scope;   // the watchdog watches the batch windows too
                if (!(groups > 1 ? pipe_step(err, false) : batch_step(err))) {
                    std::printf("ERR the batch window failed: %s\n", err.c_str());
                    std::fflush(stdout);
                    return 1;
                }
                continue;
            }
        } else {
            if (!in.has_pending()) (void) model.idle_arena_swap([&] { return in.has_pending(); });
            if (!in.next(line)) break;
        }
        // --batch-groups: the groups in the stages finish before the line is read (it may use the live session)
        if (line.rfind("BSTOP ", 0) != 0 && line.rfind("BYIELD", 0) != 0) {
            strata::core::ProgressBusyScope busy_scope;   // the staged groups finish before the line is read
            while (!model.pipe_empty())
                if (!pipe_step(err, true)) {
                    std::printf("ERR the batch window failed: %s\n", err.c_str());
                    std::fflush(stdout);
                    return 1;
                }
        }
        if (model.nonfinite_logits() && !recover_nonfinite(false, err)) {
            std::printf("FATAL expert L1 repair failed: %s\n", err.c_str());
            std::fflush(stdout);
            return 1;
        }
        if (line == "QUIT") break;
        if (line.rfind("BSTOP ", 0) == 0) {
            const long b = std::strtol(line.c_str() + 6, nullptr, 10);
            if (b >= 0 && b < (long) bs.size() && bs[(size_t) b].active) bs[(size_t) b].stop = true;
            continue;
        }
        if (line.rfind("BYIELD", 0) == 0) continue;   // stale: its prefill has ended
        int admit_slot = -1;
        long long admit_max_new = 0;
        if (line.rfind("BGEN ", 0) == 0 || line.rfind("BGENI ", 0) == 0) {
            const bool bimg = line.rfind("BGENI ", 0) == 0;
            char* e1 = nullptr;
            const long b = std::strtol(line.c_str() + (bimg ? 6 : 5), &e1, 10);
            char* e2 = nullptr;
            const long long mn = std::strtoll(e1, &e2, 10);
            if (b < 0 || b >= (long) bs.size() || bs[(size_t) b].active || mn < 1 || e2 == e1) {
                std::printf("ERR BGEN: no such free slot (--batch %zu) or a bad max_new\n", bs.size());
                std::fflush(stdout);
                continue;
            }
            admit_slot = (int) b;
            admit_max_new = mn;
            line.replace(0, (size_t) (e2 - line.c_str()), bimg ? "GENI 1" : "GEN 1");
        }
        // --conversation-save: files past their age go between requests too, not only at the next start
        if (folder.on() && Clock::now() - folder_expired_at >= std::chrono::minutes(10)) {
            if (const size_t n = folder.expire())
                std::fprintf(stderr, "xestrata (%s): conversation save: deleted %zu old file%s\n", arch.c_str(), n,
                             n == 1 ? "" : "s");
            folder_expired_at = Clock::now();
        }
        if (!profile_save.empty() && save_min > 0 &&
            std::chrono::steady_clock::now() - saved_at >= std::chrono::duration<double>(save_min * 60.0)) {
            if (!model.save_profile(profile_save, err))
                std::fprintf(stderr, "xestrata (%s): %s\n", arch.c_str(), err.c_str());
            saved_at = std::chrono::steady_clock::now();
        }
        if (line.empty()) continue;
        stop_req.store(false);   // a STOP between requests ends nothing
        // ARENA DROP <mib> <file>: the shared arena's coldest experts marked dropped before an unload (server.py)
        if (line.rfind("ARENA DROP ", 0) == 0) {
            std::string answer;
            if (!model.arena_drop(line, answer, err)) std::printf("ERR %s\n", err.c_str());
            else std::printf("%s\n", answer.c_str());
            err.clear();
            std::fflush(stdout);
            continue;
        }
        // Strict 1-line HELPER D topo_gen=G req_seq=Q control boundary (v5 §3.4, §5.3.1).
        if (line == "HELPER" || line.rfind("HELPER ", 0) == 0) {
            const auto t0 = Clock::now();
            auto elapsed_ms = [&]() -> int64_t {
                return (int64_t) std::llround(
                    std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
            };
            strata::program::HelperCmd hcmd;
            std::string perr;
            if (!strata::program::parse_helper_cmd(line, hcmd, perr)) {
                std::printf("ERR HELPER malformed: %s\n", perr.c_str());
                std::fflush(stdout);
                continue;
            }
            if (hcmd.topo_gen != topo_gen || hcmd.req_seq <= last_helper_req_seq || batch_on()) {
                const std::string reply =
                    strata::program::format_helper_err(hcmd.on, hcmd.topo_gen, hcmd.req_seq, "refused");
                std::printf("%s\n", reply.c_str());
                std::fflush(stdout);
                continue;
            }
            last_helper_req_seq = hcmd.req_seq;
            int64_t experts_n = 0, free_m = 0, held_m = 0;
            std::string status_s, code_s, herr;
            if (model.helper_command(hcmd.on, experts_n, free_m, held_m, status_s, code_s, herr)) {
                const std::string reply = strata::program::format_helper_ok(
                    hcmd.on, hcmd.topo_gen, hcmd.req_seq, status_s.c_str(), experts_n, free_m, held_m, elapsed_ms());
                std::printf("%s\n", reply.c_str());
            } else {
                if (!herr.empty()) {
                    std::fprintf(stderr, "xestrata (%s): HELPER %s %s: %s\n", arch.c_str(),
                                 hcmd.on ? "on" : "off", code_s.c_str(), herr.c_str());
                }
                const std::string reply = strata::program::format_helper_err(
                    hcmd.on, hcmd.topo_gen, hcmd.req_seq, code_s.empty() ? "error" : code_s.c_str());
                std::printf("%s\n", reply.c_str());
            }
            std::fflush(stdout);
            continue;
        }
        // VRAM [reserve_mib] (#533, --vram-elastic): the tier shrinks or grows between requests (server.py's vram)
        if (line == "VRAM" || line.rfind("VRAM ", 0) == 0) {
            char* end = nullptr;
            const bool bare = line.size() <= 5;
            const long long reserve = bare ? -1 : std::strtoll(line.c_str() + 5, &end, 10);
            std::string answer;
            if (!bare && (end == line.c_str() + 5 || reserve < 0)) std::printf("ERR expected: VRAM [reserve_mib]\n");
            else if (batch_on()) std::printf("ERR VRAM: not while batch slots are decoding\n");
            else if (!model.vram(reserve, answer, err)) std::printf("ERR %s\n", err.c_str());
            else std::printf("%s\n", answer.c_str());
            err.clear();
            std::fflush(stdout);
            continue;
        }
        // SAVE / RESTORE <path>: the live conversation to a file and back (server.py's session_file)
        if (line.rfind("SAVE ", 0) == 0 || line.rfind("RESTORE ", 0) == 0) {
            const bool save = line[0] == 'S';
            const std::string path = line.substr(save ? 5 : 8);
            const auto t0 = Clock::now();
            auto ms = [&] { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); };
            auto refuse = [&](const char* kind, const std::string& why) {
                std::string one = why;
                for (char& c : one) if (c == '\n' || c == '\r') c = ' ';
                std::printf("SERR %s 0 %s\n", kind, one.c_str());
                std::fflush(stdout);
            };
            strata::core::PlainModel::Snapshot snap;
            size_t bytes = 0;
            if (save) {
                if (model.wss_active() || live_wss) {
                    refuse("invalid", "cannot save session built under WSS-perturbed weights");
                    continue;
                }
                if (live.empty()) { refuse("invalid", "no conversation to save"); continue; }
                {   // the copy in RAM first: within the floor, the parked ones let go first with --session-save-reclaim
                    const int64_t need = (int64_t) model.state_bytes((int64_t) live.size());
                    auto short_of = [&] {
                        const auto avail = strata::core::available_host_bytes();
                        return !avail || (int64_t) *avail - need <= cache.min_free;
                    };
                    if (cache.save_reclaim)
                        strata::core::session_reclaim_until(short_of, [] { return false; }, [&] {
                            if (cache.parked.empty()) return false;
                            cache.pop_parked_back();
                            ++cache.evictions;
                            return true;
                        }, [] { return false; });
                    if (short_of()) {
                        refuse("memory", "not enough free RAM for the conversation's copy (" + std::to_string(need >> 20) +
                                         " MiB)" + (cache.save_reclaim ? "" : "; --session-save-reclaim lets the parked ones go"));
                        continue;
                    }
                }
                if (!model.save_state((int64_t) live.size(), snap, err)) { refuse("io", err); continue; }
                if (!session_write(path, model_id, live, snap, checks, bytes, err)) { refuse("storage", err); continue; }
                std::printf("SAVED %zu %zu %.1f\n", live.size(), bytes, ms());
            } else {
                if (model.wss_active()) {
                    refuse("invalid", "cannot restore non-WSS session while WSS-perturbed weights are active");
                    continue;
                }
                std::vector<int32_t> ids;
                std::vector<Checkpoint> file_checks;
                if (!session_read(path, model_id, ids, &snap, file_checks, bytes, err)) { refuse("invalid", err); continue; }
                if (!model.kv_grow_to((int64_t) ids.size() + opt.max_t, err)) { refuse("memory", err); continue; }
                if (!model.restore_state(snap, err)) { refuse("invalid", err); continue; }
                live_origin.reset();  // explicit SAVE files are not managed cache files
                live = std::move(ids);
                checks = std::move(file_checks);
                for (Checkpoint& c : checks) c.used = ++check_clock;
                live_prompt = 0;
                live_wss = false;
                std::printf("RESTORED %zu %zu %.1f\n", live.size(), bytes, ms());
            }
            std::fflush(stdout);
            continue;
        }
        // ENCODE <ids file> <states file> (serve/images.py: MOSS-Image's text encoder, when this engine reads the GGUF
        // it names): every prompt token's state after the final norm, from position 0, into the file - int32 'STE1',
        // the rows and their width, then the rows (TextEncoder::read_states).  The live conversation is set aside first
        // and put back after, so the next request takes it up as it would have.  ENCODED <rows> <ms>, or ERR.
        if (line.rfind("ENCODE ", 0) == 0) {
            strata::core::ProgressBusyScope busy_scope;
            const size_t gap = line.find(' ', 7);
            const std::string ids_path = line.substr(7, gap == std::string::npos ? 0 : gap - 7);
            const std::string out_path = gap == std::string::npos ? std::string() : line.substr(gap + 1);
            auto refuse = [&](const std::string& why) {
                std::printf("ERR %s\n", why.c_str());
                std::fflush(stdout);
            };
            std::vector<int32_t> ids;
            {
                std::ifstream f(ids_path);
                const std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
                if (ids_path.empty() || out_path.empty() || !f || !parse_ids(text, ids)) {
                    refuse("expected: ENCODE <ids file> <states file>, the ids comma- or space-separated");
                    continue;
                }
            }
            const int64_t n = (int64_t) ids.size();
            if (n > ctx || std::any_of(ids.begin(), ids.end(), [&](int32_t t) { return t >= V; })) {
                refuse("the prompt is longer than the context or has a token outside the vocabulary");
                continue;
            }
            const auto t0 = Clock::now();
            strata::core::PlainModel::Snapshot snap;
            const bool kept = !live.empty();
            if (kept && !model.save_state((int64_t) live.size(), snap, err)) {
                refuse("the conversation could not be set aside: " + err);
                continue;
            }
            std::vector<int32_t> flat;
            if (!pos3_identity) {   // a picture's M-RoPE positions in the table: the prompt's own, then them again
                flat.resize((size_t) ctx * 3);
                for (int64_t c = 0; c < ctx; ++c) flat[(size_t) c * 3] = flat[(size_t) c * 3 + 1] = flat[(size_t) c * 3 + 2] = (int32_t) c;
            }
            std::vector<float> rows((size_t) (n * N));
            bool ok = (flat.empty() || model.set_positions(flat.data(), ctx, err)) &&
                      model.encode(ids.data(), n, rows.data(), err);
            std::string why = ok ? std::string() : err;
            if (!flat.empty() && !model.set_positions(pos3.data(), ctx, err) && why.empty()) why = err;
            // the conversation back (the state as it was), or a clean one for the next request to start from
            if (kept ? !model.restore_state(snap, err) : !model.reset(err)) {
                live.clear();
                checks.clear();
                if (why.empty()) why = "the conversation could not be put back: " + err;
            }
            if (why.empty()) {
                std::FILE* f = std::fopen(out_path.c_str(), "wb");
                const int32_t hdr[3] = {0x31455453, (int32_t) n, (int32_t) N};
                const bool wrote = f != nullptr && std::fwrite(hdr, sizeof(int32_t), 3, f) == 3 &&
                                   std::fwrite(rows.data(), sizeof(float), rows.size(), f) == rows.size();
                if (f == nullptr || std::fclose(f) != 0 || !wrote) why = "cannot write " + out_path;
            }
            err.clear();
            if (!why.empty()) {
                refuse(why);
                continue;
            }
            std::printf("ENCODED %lld %.1f\n", (long long) n,
                        std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
            std::fflush(stdout);
            continue;
        }
        if (strata::program::is_enc_command(line)) {
            strata::program::handle_enc_command(
                line, vision_dyn, vision_dyn_ready, opt.vision_max_tokens, opt.vision_min_tokens, N, media_cache,
                [&](const std::vector<uint64_t>& block_sizes,
                    std::vector<std::pair<uint8_t*, uint64_t>>& spans, void*& stream, std::string& berr) {
                    return model.vision_borrow(block_sizes, spans, stream, berr);
                },
                [&](std::string& rerr) { return model.vision_return(rerr); });
            continue;
        }
        const bool geni = line.rfind("GENI ", 0) == 0;
        if (!geni && line.rfind("GEN ", 0) != 0) {
            const std::string head = line.substr(0, line.find(' '));
            std::printf("ERR %s is not available for %s (this engine takes GEN, GENI, ENCODE, STOP and QUIT)\n", head.c_str(),
                        arch.c_str());
            std::fflush(stdout);
            continue;
        }
        // the watchdog watches this request until the iteration ends, whichever way it ends (as generate.cpp)
        strata::core::ProgressBusyScope busy_scope;
        {
            size_t vf_b = 0, vt_b = 0;
            if (strata::gpu::mem_info(&vf_b, &vt_b)) strata::core::watchdog_note_request_vram((int64_t) (vf_b >> 20));
            strata::core::watchdog_note_request_gpu_pause();   // AMD on Linux: the stall report's paused-time line
        }
        char* endp = nullptr;
        const long long max_new = std::strtoll(line.c_str() + (geni ? 5 : 4), &endp, 10);
        std::vector<uint64_t> img_keys;   // #2228: the server's key of each picture, in prompt order
        bool req_ckpt = true;             // ckpt=0: a one-shot request, no checkpoint at its turn nor every N tokens
        int64_t req_pin = 0;              // pin=N: a checkpoint at N kept for good (one at a time)
        int64_t req_head = 0;             // head=N: Candidate 8 system-prompt/tools boundary protected outside LRU slots
        // Qwen3.8-Flash-Next's request keys (generate.cpp): logprobs=K (an LP line after each T: the token's
        // log-probability and the K likeliest, from the logits before the sampler), allowed= (those ids instead of
        // the K), grammar=<base64 JSON> (the reply follows it, src/core/grammar.cpp), logit_bias=, the penalties,
        // spec_min_p= (the drafts' floor).  route_prior=0 asks for exact routing, which these models always do.
        // script_table=, script_allow=, script_pending=, script_code=: the script guard's (src/core/script_guard.cpp)
        int req_logprobs = -1;
        std::vector<int32_t> req_allowed;
        std::string req_grammar, req_bias_text, req_script, req_script_allow, req_script_pending;
        bool req_script_code = false;
        bool req_script_alt = false;
        bool req_bias = false;
        double req_spec_min_p = -1.0, req_pcie_frac = -1.0;
        std::string req_draft;   // draft=mtp|dflash2|off: this request's drafter (both kept: else the learned choice)
        // spec=N: the largest window (the start's measurement's arm); probe=K: the measurement's run K (-1: warm-up)
        int req_spec_cap = 0, req_probe = -2, req_qsa = -1;
        bool req_cvec = true;             // cvec=0|1: a loaded control vector for this request (on when absent)
        // prefill=1 with max_new 0 (split serving, upstream 690172c46): the prompt read but its last token, as the
        // session a next turn that continues it needs (a SAVE after it hands it to another engine), and no token
        bool req_prefill = false;
        strata::kernels::SamplerParams sp;   // greedy unless the request sets a temperature
        sp.greedy = true;
        sp.temperature = 0.0f;
        sp.top_p = 1.0f;
        sp.edt = cli_sp_defaults.edt;
        sp.edt_min = cli_sp_defaults.edt_min;
        sp.edt_max = cli_sp_defaults.edt_max;
        sp.edt_kref = cli_sp_defaults.edt_kref;
        strata::program::PhaseSampling req_ps = base_phase_sampling;
        int req_no_repeat_ngram = 0;
        float req_wss_scale = 0.0f;
        uint64_t req_wss_seed = 0;
        float req_flex_lambda = default_flex_lambda;
        float req_flex_alpha = default_flex_alpha;
        int req_flex_max_tokens = default_flex_max_tokens;
        std::vector<int32_t> req_flex_neg_ids;
        int64_t req_pen_from = -1;   // pen_from=N: the request continues one whose reply began at token N
        std::string emb_path;   // GENI: the embeddings file, the first word after the keys (the shared reader)
        {   // the sampling keys between max_new and the ids (strata/program/gen_keys.hpp, the two engines' one)
            if (endp != nullptr) {
                const char* q = endp;
                for (;;) {
                    while (*q == ' ') ++q;
                    const char* s = q;
                    while (*q != '\0' && *q != ' ') ++q;
                    if (q == s) break;
                    const std::string tok(s, (size_t) (q - s));
                    const size_t eq = tok.find('=');
                    if (eq == std::string::npos) break;
                    if (tok.compare(0, eq, "head") == 0)
                        req_head = std::max<int64_t>(0, std::strtoll(tok.c_str() + eq + 1, nullptr, 10));
                }
            }
            strata::program::GenKeyFields kf;
            kf.temperature = &sp.temperature; kf.top_p = &sp.top_p; kf.top_k = &sp.top_k; kf.min_p = &sp.min_p;
            kf.seed = &sp.seed;
            kf.penalty_repeat = &sp.penalty_repeat; kf.penalty_freq = &sp.penalty_freq;
            kf.penalty_present = &sp.penalty_present;
            kf.penalty_last_n = &sp.penalty_last_n; kf.penalty_last_n_clamp0 = true;
            kf.no_repeat_ngram_size = &req_no_repeat_ngram;
            kf.think_temperature = &req_ps.think_temperature;
            kf.think_top_p = &req_ps.think_top_p;
            kf.think_penalty_present = &req_ps.think_penalty_present;
            kf.tool_temperature = &req_ps.tool_temperature;
            kf.phase_think_ids = &req_ps.phase_think_ids;
            kf.phase_ans_ids = &req_ps.phase_ans_ids;
            kf.phase_tool_ids = &req_ps.phase_tool_ids;
            kf.phase_end_ids = &req_ps.phase_end_ids;
            kf.edt = &sp.edt;
            kf.edt_min = &sp.edt_min;
            kf.edt_max = &sp.edt_max;
            kf.edt_kref = &sp.edt_kref;
            kf.pen_from = &req_pen_from;
            kf.ckpt_bool = &req_ckpt; kf.prefill = &req_prefill; kf.pin = &req_pin;
            kf.logprobs = &req_logprobs; kf.grammar = &req_grammar;
            kf.logit_bias = &req_bias_text; kf.logit_bias_present = &req_bias;
            kf.script_table = &req_script; kf.script_allow = &req_script_allow; kf.script_pending = &req_script_pending;
            kf.script_code = &req_script_code;
            kf.script_alt = &req_script_alt;
            kf.cvec_bool = &req_cvec; kf.aux_cpus_immediate = true;
            kf.pcie_frac = &req_pcie_frac; kf.spec_min_p = &req_spec_min_p;
            kf.draft = &req_draft;
            kf.spec_cap = &req_spec_cap;
            if (probe_running) kf.probe = &req_probe;   // (only the start's own lines carry it)
            kf.qsa = &req_qsa;
            kf.allowed = &req_allowed; kf.img_keys = &img_keys;
            kf.wss_scale = &req_wss_scale; kf.wss_seed = &req_wss_seed;
            kf.flex_lambda = &req_flex_lambda; kf.flex_alpha = &req_flex_alpha;
            kf.flex_max_tokens = &req_flex_max_tokens; kf.flex_neg_ids = &req_flex_neg_ids;
            strata::program::parse_gen_keys(endp, kf, geni, &emb_path);
        }
        sp.greedy = sp.temperature <= 0.0f;
        std::vector<int32_t> ids;
        if ((max_new < 1 && !(max_new == 0 && req_prefill)) || (req_prefill && max_new != 0) || endp == nullptr ||
            (geni && emb_path.empty()) || !parse_ids(endp, ids) || ids.empty()) {
            std::printf("ERR bad request: max_new or the ids\n");
            std::fflush(stdout);
            continue;
        }
        if (admit_slot >= 0 && req_flex_lambda > 0.0f && !req_flex_neg_ids.empty()) {
            std::printf("ERR BGEN: dual-context FLEx requires solo GEN\n");
            std::fflush(stdout);
            continue;
        }
        // --draft-costs: the drafters are settled once the start's measurement has run (as generate.cpp's); with two
        // drafters kept, one policy would price both drafters' windows
        if (!dc_tried && !probe_running) {
            dc_tried = true;
            if (dr.loaded && model.drafts() > 0)
                std::fprintf(stderr, "xestrata (%s): draft costs: off, two drafters are kept (each request picks one)\n", arch.c_str());
            else
                std::fprintf(stderr, "xestrata (%s): %s\n", arch.c_str(),
                             dcosts.open(model.draft_policy(), opt.draft_costs, opt.draft_costs_key).c_str());
        }
        dcosts.request_start();
        // this request's drafter: none (draft=off, or the measurement kept none), DFlash2 (draft=, the rule the
        // measurement left, or the learned choice when both stay), else the MTP layer; spec=: its window
        const bool req_off = req_draft == "off" || drafting_off;
        bool req_df2 = false;
        uint64_t req_kind = 0;
        {
            std::vector<int64_t> head(ids.begin(), ids.begin() + (std::ptrdiff_t) std::min<size_t>(ids.size(), 64));
            req_kind = strata::spec::DrafterPolicy::kind_of(head.data(), (int64_t) head.size());
        }
        if (dr.loaded && !req_off) {
            const std::string& d = !req_draft.empty() ? req_draft : draft_rule;
            if (d != "mtp" && (d == "dflash2" || d == "df2" || d == "bdraft2" || model.drafts() == 0)) req_df2 = true;
            else if (d == "learn")
                req_df2 = drafter_policy.choose(req_kind, (int64_t) ids.size(), true) == strata::spec::DrafterPolicy::Df2;
        }
        const bool req_copy_hybrid =
            strata::spec::HybridDraftController::enabled() && !req_off && !probe_running && model.window_drafts() > 0 &&
            copy_hybrid_policy.choose(req_kind, (int64_t) ids.size(), true) == strata::spec::DrafterPolicy::Second;
        hybrid_ctrl.reset_request();
        const bool intra_hybrid_on =
            strata::spec::IntraRequestHybridSwitch::enabled() && dr.loaded && model.drafts() > 0 && !req_off &&
            !probe_running && (req_draft.empty() || req_draft == "auto") &&
            (draft_rule.empty() || draft_rule == "auto" || draft_rule == "learn");
        strata::spec::IntraRequestHybridSwitch intra_switch;
        if (intra_hybrid_on) intra_switch.reset(req_df2, model.spec().n_expert > 0);
        bool cur_df2 = req_df2;
        double last_d2_ms = 0.0;
        const int probe_arm_i = req_probe <= -3 ? -(req_probe + 3) : std::max(req_probe, 0);
        const bool probe_has_arm = probe_running && req_probe != -2 && probe_arm_i >= 0 &&
                                   (size_t) probe_arm_i < probe_arms.size();
        if (dr.loaded && dr.is_bdraft && probe_has_arm) {
            const auto& arm = probe_arms[(size_t) probe_arm_i];
            if (arm.drafter == strata::spec::Drafter::Bdraft2) dr.bdraft.set_probe_shead(arm.shead);
        }
        const int64_t df2_short0 = dr.df2.rounds_short, df2_wide0 = dr.df2.rounds_wide;
        const bool req_static = req_df2 && !dr.is_block_drafter() && (probe_has_arm
            ? probe_arms[(size_t) probe_arm_i].static_table : static_selected);
        const int req_block = probe_has_arm
            ? probe_arms[(size_t) probe_arm_i].block : block_selected;
        // The same speed learner that chooses a drafter also compares the two DFlash2 block shapes per round.
        strata::spec::DrafterPolicy block_policy(1.01, 1);
        Clock::time_point d2_started;
        if (req_spec_cap > 0 && !req_df2 && model.drafts() > 0) model.set_mtp_drafts(req_spec_cap - 1);
        if (req_prefill && (geni || ids.size() < 2 || admit_slot >= 0)) {
            std::printf("ERR prefill=1 needs a text prompt of at least 2 tokens and no batch slot\n");
            std::fflush(stdout);
            continue;
        }
        if (geni && (!opt.vision || image_pad < 0)) {
            std::printf("ERR %s\n", opt.vision ? "the model has no <|image_pad|> token" : "this engine was started without --vision");
            std::fflush(stdout);
            continue;
        }
        const int64_t n = (int64_t) ids.size();
        if (n + max_new + 8 > ctx) {
            std::printf("ERR prompt (%lld tokens) + max_new (%lld) exceeds the context (%lld)\n", (long long) n,
                        max_new, (long long) ctx);
            std::fflush(stdout);
            continue;
        }
        if (std::any_of(ids.begin(), ids.end(), [&](int32_t t) { return t < 0 || t >= V; })) {
            std::printf("ERR a token id is outside the vocabulary\n");
            std::fflush(stdout);
            continue;
        }
        const bool flex_eligible = req_flex_lambda > 0.0f && !req_flex_neg_ids.empty() && !req_prefill && !geni &&
                                   admit_slot < 0 && !batch_on() && max_new >= 1 &&
                                   (int64_t) req_flex_neg_ids.size() + max_new + 8 <= ctx &&
                                   std::all_of(req_flex_neg_ids.begin(), req_flex_neg_ids.end(),
                                               [&](int32_t t) { return t >= 0 && t < V; });
        const int64_t kv_prompt_need =
            flex_eligible ? std::max<int64_t>(n, (int64_t) req_flex_neg_ids.size()) : n;
        // --kv-grow: the K/V's cells for the whole request (including FLEx negative prompt) before restore/read
        if (!model.kv_grow_to(kv_prompt_need + max_new + opt.max_t, err)) {
            std::printf("ERR %s\n", err.c_str());
            std::fflush(stdout);
            err.clear();
            continue;
        }
        // cvec=0|1: the states made with the other setting are not this one's (not while a slot decodes with it)
        if (strata::kernels::cvec().loaded() && req_cvec != strata::kernels::cvec_enabled()) {
            if (batch_on()) {
                std::printf("ERR cvec: a batch slot is decoding with the control vector %s\n",
                            strata::kernels::cvec_enabled() ? "on" : "off");
                std::fflush(stdout);
                continue;
            }
            if (!model.barrier_before_kv_mutate(err)) {
                std::printf("FATAL %s\n", err.c_str());
                std::fflush(stdout);
                return 1;
            }
            strata::kernels::cvec_set_enabled(req_cvec);
            live.clear();
            live_wss = false;
            checks.clear();
            cache.clear_all();
            for (BSlot& b : bs) b.held = false;
        }
        // Norm-layer Weight-Space Sampling (WSS): refuse mismatched weights mid-batch; rollback/halt on partial error.
        if (!model.wss_matches(req_wss_scale, req_wss_seed)) {
            if (batch_on()) {
                std::printf("ERR wss: a batch slot is decoding with different norm weights\n");
                std::fflush(stdout);
                continue;
            }
            if (!model.barrier_before_kv_mutate(err)) {
                std::printf("FATAL %s\n", err.c_str());
                std::fflush(stdout);
                return 1;
            }
            bool wss_changed = false;
            const bool wss_ok = model.apply_norm_wss(req_wss_scale, req_wss_seed, &wss_changed, err);
            if (wss_changed) {
                live.clear();
                live_wss = false;
                checks.clear();
                cache.clear_all();
                for (BSlot& b : bs) b.held = false;
            }
            if (!wss_ok) {
                if (model.wss_corrupted()) {
                    std::printf("FATAL %s\n", err.c_str());
                    std::fflush(stdout);
                    return 1;
                }
                std::printf("ERR %s\n", err.c_str());
                std::fflush(stdout);
                err.clear();
                continue;
            }
        }
        // the picks' constraints of this request (constrain, below): its bias, its grammar, its penalties' history
        std::vector<float> bias;
        std::string cerr;
        if (req_bias && !strata::core::parse_logit_bias(req_bias_text, (int) V, bias, cerr)) {
            std::printf("ERR logit_bias: %s\n", cerr.c_str());
            std::fflush(stdout);
            continue;
        }
        static strata::core::Grammar grammar;   // one request at a time (the batch windows take none)
        grammar.stop();
        std::vector<uint32_t> grammar_row;
        if (!req_grammar.empty()) {
            if (admit_slot >= 0) {
                std::printf("ERR grammar: continuous batching is not supported\n");
                std::fflush(stdout);
                continue;
            }
            if (!grammar.start(req_grammar, (int) V, std::vector<int32_t>(eos.begin(), eos.end()), cerr)) {
                std::printf("ERR %s\n", cerr.c_str());
                std::fflush(stdout);
                continue;
            }
            grammar_row.resize((size_t) grammar.words());
        }
        static strata::core::ScriptGuard script;   // one request at a time, as the grammar
        script.stop();
        std::vector<float> user_bias;
        std::vector<float> bias_alt;
        if (!req_script.empty()) {
            if (!script.start(req_script, req_script_allow, req_script_pending, (int) V, cerr,
                              req_script_code, req_script_alt)) {
                std::printf("ERR %s\n", cerr.c_str());
                std::fflush(stdout);
                continue;
            }
            user_bias = bias;
            script.apply_bans(bias, (int) V, &bias_alt);
            grammar_row.resize(std::max(grammar_row.size(), (size_t) script.words()));
        }
        strata::core::NoRepeatNgram no_repeat;
        no_repeat.reset(req_no_repeat_ngram, (int) V);
        if (no_repeat.active()) {
            no_repeat.ingest(ids.data(), ids.size());
            grammar_row.resize(std::max(grammar_row.size(), (size_t) no_repeat.words()));
        }
        auto refresh_script_bias = [&](std::string& e) -> bool {
            if (!script.consume_code_toggle()) return true;
            bias = user_bias;
            script.apply_bans(bias, (int) V, &bias_alt);
            model.set_logit_bias_alt_mask(script.alt_mask_single());
            return model.set_logit_bias(bias, e) && model.set_logit_bias_alt(bias_alt, e);
        };
        model.set_logit_bias_alt_mask(script.alt_mask_single());
        if (!model.set_logit_bias(bias, cerr) || !model.set_logit_bias_alt(bias_alt, cerr) ||
            !model.set_allowed(nullptr, cerr) || !model.set_history(nullptr, 0, cerr)) {
            std::printf("ERR %s\n", cerr.c_str());
            std::fflush(stdout);
            continue;
        }
        model.set_spec_min_p(req_spec_min_p);
        model.set_pcie_frac(req_pcie_frac);
        const strata::kernels::SamplerParams base_sp = sp;
        const int max_pen_n = strata::program::max_phase_penalty_last_n(base_sp, req_ps);
        const bool penalties = max_pen_n > 0;
        strata::program::SamplingPhase cur_phase =
            strata::program::phase_after_tokens(req_ps, ids.data(), ids.size());
        sp = strata::program::resolve_phase_sampling(base_sp, req_ps, cur_phase, grammar.active(), max_pen_n);
        // a request with penalties, no-repeat, or logprobs decodes one token per window; grammar-constrained requests
        // can run speculative decoding via per-row verify masks (XESTRATA_PLAIN_GRAMMAR_SPEC=0 disables).
        const char* gspec_env = strata::env_get("PLAIN_GRAMMAR_SPEC");
        const bool grammar_spec = grammar.active() && !(gspec_env != nullptr && gspec_env[0] == '0' && gspec_env[1] == '\0');
        const bool constrained = (grammar.active() && !grammar_spec) || no_repeat.active() || penalties || req_logprobs >= 0;
        std::vector<int32_t> seen(ids.begin(), ids.end());   // the session's tokens: the prompt, then the reply
        // #4590: the penalties count the reply's tokens (the last prompt token, which the first pick follows, stays
        // in); XESTRATA_PENALTY_PROMPT=1 counts the prompt's last tokens too, unset is this build's default (see
        // sampler.hpp: the old window until the quality check passes)
        static const bool pen_prompt = strata::kernels::penalty_counts_prompt(strata::env_get("PENALTY_PROMPT"));
        size_t pen_from = strata::kernels::penalty_window_from(ids.empty() ? 0 : ids.size() - 1, pen_prompt);
        // a request that continues an earlier leg (prompt + what it generated: solo -> batch slot, slot -> solo)
        // names where its reply began, so the window keeps the earlier reply's tokens
        if (req_pen_from >= 0 && !pen_prompt) pen_from = std::min<size_t>(pen_from, (size_t) req_pen_from);
        std::vector<float> lrow(req_logprobs >= 0 ? (size_t) V : 0);   // the logits the next pick comes from
        // before a pick after the window that reads `fed`
        auto constrain = [&](int32_t fed) -> bool {
            if (sp.penalty_last_n > 0) {
                const size_t k = std::min(seen.size() - pen_from, (size_t) sp.penalty_last_n);
                if (!model.set_history(seen.data() + seen.size() - k, (int) k, cerr)) return false;
            } else if (penalties) {
                if (!model.set_history(nullptr, 0, cerr)) return false;
            }
            bool masked = false;
            if (grammar.active()) {
                masked = grammar.fill(&fed, 1, grammar_row.data());
                if (!masked) {
                    std::fprintf(stderr, "xestrata (%s): the grammar failed: the rest of this reply is not constrained\n",
                                 arch.c_str());
                    grammar.stop();
                }
            }
            if (script.active()) {
                masked = script.fill(&fed, 1, grammar_row.data(), masked) || masked;
                if (script.has_alt_soft_bias()) model.set_logit_bias_alt_mask(script.alt_mask(&fed, 1));
            }
            if (no_repeat.active()) masked = no_repeat.fill_after_history(grammar_row.data(), masked) || masked;
            return model.set_allowed(masked ? grammar_row.data() : nullptr, cerr);
        };
        // after it: the grammar takes the token
        auto picked = [&](int32_t y) -> bool {
            seen.push_back(y);
            no_repeat.append(y);
            script.commit(&y, 1);
            if (!refresh_script_bias(cerr)) return false;
            if (grammar.active() && !grammar.commit(&y, 1)) {
                std::fprintf(stderr, "xestrata (%s): the grammar refused a token its mask allowed: the rest of this reply "
                                     "is not constrained\n", arch.c_str());
                grammar.stop();
                if (!model.set_allowed(nullptr, cerr)) return false;
            }
            cur_phase = strata::program::step_phase(req_ps, cur_phase, y);
            sp = strata::program::resolve_phase_sampling(base_sp, req_ps, cur_phase, grammar.active(), max_pen_n);
            model.set_phase_sampling(base_sp, req_ps, cur_phase, grammar.active(), max_pen_n);
            return true;
        };
        // logprobs=K: the LP line of the token just sent, from lrow (as generate.cpp prints it)
        auto lp_line = [&](int32_t y) {
            if (req_logprobs < 0) return;
            float mx = -INFINITY;
            for (const float v : lrow) mx = std::max(mx, v);
            if (!std::isfinite(mx)) {
                std::printf("LP nan\n");
                return;
            }
            double se = 0.0;
            for (const float v : lrow) se += std::exp((double) v - mx);
            const double lse = (double) mx + std::log(se);
            std::printf("LP %.6f", (double) lrow[(size_t) y] - lse);
            if (!req_allowed.empty()) {
                for (const int32_t id : req_allowed)   // never the chosen one or an id past the vocabulary
                    if (id != y && id >= 0 && id < (int32_t) V) std::printf(" %d:%.6f", (int) id, (double) lrow[(size_t) id] - lse);
            } else if (req_logprobs > 0) {
                std::vector<int32_t> ord(lrow.size());
                for (size_t v = 0; v < ord.size(); ++v) ord[v] = (int32_t) v;
                std::partial_sort(ord.begin(), ord.begin() + req_logprobs, ord.end(),
                                  [&](int32_t a, int32_t b) { return lrow[(size_t) a] > lrow[(size_t) b]; });
                for (int j = 0; j < req_logprobs; ++j)
                    std::printf(" %d:%.6f", (int) ord[(size_t) j], (double) lrow[(size_t) ord[(size_t) j]] - lse);
            }
            std::printf("\n");
        };
        // the conversation's keys: its ids, a picture's first cell a negative key from its grid and the server's key
        // (else its rows) and its other cells -1, so that a conversation is taken up again only as far as its pictures
        // are the same ones; and with pictures, their rows and every cell's position
        std::vector<int32_t> keys = ids;
        struct PlainImgPos { int64_t start = 0; };
        std::vector<PlainImgPos> req_img_pos;
        if (geni || !pos3_identity) {
            std::string ve;
            pos3.resize((size_t) ctx * 3);
            row_ptr.assign(geni ? (size_t) n : 0, nullptr);
            auto put = [&](int64_t c, int64_t t, int64_t h, int64_t w) {
                pos3[(size_t) c * 3] = (int32_t) t;
                pos3[(size_t) c * 3 + 1] = (int32_t) h;
                pos3[(size_t) c * 3 + 2] = (int32_t) w;
            };
            req_media_blocks.clear();
            if (geni) {
                (void) strata::program::read_geni_media_file(emb_path, N, media_cache, req_media_blocks, ve);
            }
            // mtmd's positions: a picture's cells t = p, h = p + y, w = p + x; the text after it at p + max(nx, ny)
            int64_t p = 0, i = 0;
            size_t k = 0;
            while (ve.empty() && i < n) {
                if (!geni || ids[(size_t) i] != image_pad) { put(i++, p, p, p); ++p; continue; }
                if (k >= req_media_blocks.size()) { ve = "the prompt has more pictures than the embeddings file"; break; }
                const strata::program::MediaBlock& im = req_media_blocks[k++];
                req_img_pos.push_back({i});
                const int64_t grid[3] = {im.n_rows, im.nx, im.ny};
                uint64_t h = fnv1a(grid, sizeof grid);
                h = img_keys.size() == req_media_blocks.size()
                        ? fnv1a(&img_keys[k - 1], sizeof(uint64_t), h)
                        : fnv1a(im.rows->data(), im.rows->size() * sizeof(float), h);
                for (int64_t j = 0; j < im.n_rows && ve.empty(); ++j)
                    if (i + j >= n || ids[(size_t) (i + j)] != image_pad)
                        ve = "picture " + std::to_string(k) + " has " + std::to_string((long long) im.n_rows) +
                             " rows but fewer <|image_pad|> tokens";
                for (int64_t j = 0; j < im.n_rows && ve.empty(); ++j) {
                    put(i + j, p, p + j / im.nx, p + j % im.nx);
                    row_ptr[(size_t) (i + j)] = im.rows->data() + (size_t) j * (size_t) N;
                    keys[(size_t) (i + j)] = j == 0 ? -1 - (int32_t) (h & 0x3fffffff) : -1;
                }
                i += im.n_rows;
                p += std::max(im.nx, im.ny);
            }
            if (ve.empty() && k != req_media_blocks.size()) ve = "the embeddings file has more pictures than the prompt";
            for (int64_t c = n; ve.empty() && c < ctx; ++c, ++p) put(c, p, p, p);   // the answer's cells
            if (ve.empty() && !model.set_positions(pos3.data(), ctx, err)) ve = err;
            if (!ve.empty()) {
                // the table may be half written: the next request writes it again
                pos3_identity = false;
                std::printf("ERR %s\n", ve.c_str());
                std::fflush(stdout);
                continue;
            }
            pos3_identity = !geni;
        }
        // what of the conversation to keep: the common prefix, at least the last prompt token read again (its
        // logits pick the first token); with a recurrent state, all of it, else the longest checkpoint within it
        // (`ck` its index, -1: none), else nothing
        auto takes_at = [&](const std::vector<int32_t>& have, const std::vector<Checkpoint>& cks, int& ck) -> int64_t {
            size_t common = 0;
            while (common < have.size() && common < (size_t) n && have[common] == keys[common]) ++common;
            const int64_t r = std::min<int64_t>((int64_t) common, n - 1);
            ck = -1;
            // (a sliding-window model's rings, and a CPU's K/V, go back as far as they still hold the cells)
            if (!model.recurrent() || r == (int64_t) have.size() ||
                model.can_rewind(r, &have == &live ? -1 : (int64_t) have.size()))
                return r;
            int64_t best = 0;
            for (size_t i = 0; i < cks.size(); ++i)
                if (cks[i].len <= r && cks[i].len > best && (!cks[i].snap || cks[i].snap->usable())) {
                    best = cks[i].len;
                    ck = (int) i;
                }
            return best;
        };
        auto drop_failed_checks = [](std::vector<Checkpoint>& cks) {
            std::erase_if(cks, [](const Checkpoint& c) { return c.snap && !c.snap->usable(); });
        };
        drop_failed_checks(checks);
        for (auto& b : bs) drop_failed_checks(b.checks);
        for (auto it = cache.parked.begin(); it != cache.parked.end();) {
            drop_failed_checks(it->checks);
            if (!it->snap.usable()) it = cache.erase_parked(it);
            else ++it;
        }
        if (cache.head && !cache.head->snap.usable()) cache.clear_head();
        cache.lock_ready();
        int live_ck = -1;
        int64_t resume = takes_at(live, checks, live_ck);
        // the checkpoint the request starts from, put back once the live conversation is parked (below)
        std::shared_ptr<const strata::core::PlainModel::Snapshot> from_check;
        if (live_ck >= 0) {
            from_check = checks[(size_t) live_ck].snap;
            checks[(size_t) live_ck].used = ++check_clock;
        }
        // the live conversation set aside before a request that does not continue it overwrites it, as far as the
        // budget, the slots and the RAM let it (the least recently used ones dropped first)
        auto park_live = [&](std::list<ConversationCache::Entry>::iterator keep) {
            if (live.empty() || (int64_t) live.size() < cache.min_tokens) return;
            // --conversation-cache-park-gain: the parked copies this one would supersede (its prefixes) stay until it
            // is N tokens past them; then it takes their place, with their checkpoints
            std::vector<Checkpoint> carried;
            if (cache.park_gain > 0) {
                size_t longest = 0;
                for (const auto& e : cache.parked)
                    if (e.ids.size() <= live.size() && std::equal(e.ids.begin(), e.ids.end(), live.begin()))
                        longest = std::max(longest, e.ids.size());
                if (longest > 0 && (int64_t) (live.size() - longest) < cache.park_gain) return;
                for (auto it = cache.parked.begin(); it != cache.parked.end();)
                    if (it != keep && it->ids.size() <= live.size() &&
                        std::equal(it->ids.begin(), it->ids.end(), live.begin())) {
                        for (const Checkpoint& c : it->checks)
                            if (std::none_of(checks.begin(), checks.end(), [&](const Checkpoint& d) { return d.len == c.len; }))
                                carried.push_back(c);
                        it = cache.erase_parked(it);
                    } else {
                        ++it;
                    }
            }
            int64_t need = (int64_t) model.state_bytes((int64_t) live.size());
            for (const Checkpoint& c : checks) need += (int64_t) c.snap->bytes();
            auto avail = strata::core::available_host_bytes();
            if ((!avail || (int64_t) *avail - need <= cache.min_free) && folder.queued_bytes() > 0) {
                folder.flush();
                strata::core::release_free_heap();
                avail = strata::core::available_host_bytes();
            }
            if (need > cache.budget || !avail || (int64_t) *avail - need <= cache.min_free) {
                live_to_folder("too large for the RAM cache");
                return;
            }
            bool dropped = false;
            while (!cache.parked.empty() &&
                   ((int) cache.parked.size() >= cache.slots || cache.used() + need > cache.budget)) {
                if (std::prev(cache.parked.end()) == keep) break;
                auto ev = cache.take_parked_back();
                to_folder(std::move(ev.ids), std::move(ev.snap), std::move(ev.checks), "evicted");
                ++cache.evictions;
                dropped = true;
            }
            // upstream 8c71c492 (#5697): the next admission reads MemAvailable, and a dropped image's memory may sit in
            // the C library's heap otherwise
            if (dropped) strata::core::release_free_heap();
            if ((int) cache.parked.size() >= cache.slots || cache.used() + need > cache.budget) {
                live_to_folder("no room in the RAM cache");
                return;
            }
            const auto tpark = Clock::now();
            ConversationCache::Entry e;
            if (!model.freeze_state((int64_t) live.size(), false, e.snap, err)) return;
            e.ids = live;
            e.disk_origin = live_origin;
            e.checks = checks;
            e.checks.insert(e.checks.end(), carried.begin(), carried.end());
            const size_t snap_bytes = static_cast<size_t>(ConversationCache::entry_bytes(e));
            const size_t park_tokens = e.ids.size();
            cache.push_parked(std::move(e));
            std::fprintf(stderr, "xestrata (%s): conversation cache: parked %zu tokens in %.1f ms; parked=%zu "
                                 "bytes=%lld evictions=%zu snapshot_bytes=%zu locked_bytes=%zu\n",
                         arch.c_str(), park_tokens,
                         std::chrono::duration<double, std::milli>(Clock::now() - tpark).count(),
                         cache.parked.size(), (long long) cache.used(), cache.evictions, snap_bytes, cache.locked);
        };
        // --batch: slot b's conversation set aside in the RAM cache before an admission overwrites it, unless the
        // request goes on from it (as park_live)
        auto park_slot = [&](int b) {
            const BSlot& sl = bs[(size_t) b];
            if (!sl.held || sl.partial || cache.budget <= 0 ||
                (sl.ids.size() <= live.size() && std::equal(sl.ids.begin(), sl.ids.end(), live.begin())))
                return;
            int64_t need = (int64_t) model.state_bytes((int64_t) sl.ids.size());
            for (const Checkpoint& c : sl.checks) need += (int64_t) c.snap->bytes();
            auto avail = strata::core::available_host_bytes();
            if ((!avail || (int64_t) *avail - need <= cache.min_free) && folder.queued_bytes() > 0) {
                folder.flush();
                strata::core::release_free_heap();
                avail = strata::core::available_host_bytes();
            }
            if (need > cache.budget || !avail || (int64_t) *avail - need <= cache.min_free) return;
            bool dropped = false;
            while (!cache.parked.empty() &&
                   ((int) cache.parked.size() >= cache.slots || cache.used() + need > cache.budget)) {
                auto ev = cache.take_parked_back();
                to_folder(std::move(ev.ids), std::move(ev.snap), std::move(ev.checks), "evicted");
                ++cache.evictions;
                dropped = true;
            }
            if (dropped) strata::core::release_free_heap();
            const auto tpark = Clock::now();
            ConversationCache::Entry e;
            std::string perr;
            if (!model.freeze_state((int64_t) sl.ids.size(), false, e.snap, perr, b)) return;
            e.ids = sl.ids;
            e.disk_origin = sl.disk_origin;
            e.checks = sl.checks;
            const size_t snap_bytes = static_cast<size_t>(ConversationCache::entry_bytes(e));
            const size_t park_tokens = e.ids.size();
            cache.push_parked(std::move(e));
            std::fprintf(stderr, "xestrata (%s): conversation cache: parked %zu tokens (slot %d) in %.1f ms; "
                                 "parked=%zu bytes=%lld evictions=%zu snapshot_bytes=%zu locked_bytes=%zu\n",
                         arch.c_str(), park_tokens, b,
                         std::chrono::duration<double, std::milli>(Clock::now() - tpark).count(),
                         cache.parked.size(), (long long) cache.used(), cache.evictions, snap_bytes, cache.locked);
        };
        auto rejected_snapshot = [&]() {
            std::fprintf(stderr, "xestrata (%s): snapshot rejected: %s; reading from token 0\n", arch.c_str(), err.c_str());
            from_check.reset();
            live.clear();
            checks.clear();
            resume = 0;
            err.clear();
        };
        // --batch: a slot's conversation that serves more of the request than the live one is copied back into the
        // live session (the slot keeps it), the live one parked first as for another conversation
        int from_slot = -1;
        bool resumed_from0 = false;
        {
            int slot_ck = -1;
            int64_t slot_r = resume;
            for (size_t b = 0; b < bs.size(); ++b) {
                if (bs[b].active || !bs[b].held) continue;
                int ck = -1;
                if (const int64_t r = takes_at(bs[b].ids, bs[b].checks, ck); r > slot_r) {
                    from_slot = (int) b;
                    slot_ck = ck;
                    slot_r = r;
                }
            }
            if (from_slot >= 0) {
                size_t common = 0;
                while (common < live.size() && common < (size_t) n && live[common] == ids[common]) ++common;
                if (!live.empty() && (live_prompt <= 0 || (int64_t) common < live_prompt)) park_live(cache.parked.end());
                BSlot& sl = bs[(size_t) from_slot];
                if (!model.copy_session(from_slot, -1, slot_r, false, err) ||
                    (slot_ck >= 0 && !model.restore_recurrent(*sl.checks[(size_t) slot_ck].snap, err))) {
                    sl.held = false;
                    sl.checks.clear();
                    from_slot = -1;
                    rejected_snapshot();
                } else {
                    std::fprintf(stderr, "xestrata (%s): batch slot %d's conversation: %lld of its %zu tokens\n",
                                 arch.c_str(), from_slot, (long long) slot_r, sl.ids.size());
                    resumed_from0 = slot_ck < 0 && sl.partial_from0;
                    live = sl.ids;
                    live_origin = sl.disk_origin;
                    checks = sl.checks;
                    from_check.reset();
                    resume = slot_r;
                }
            }
        }
        if (cache.budget > 0) {   // a parked conversation that serves more of it takes the live one's place
            // (one that extends it whole, or one of its checkpoints: then it stays parked, and the request reads
            // on from a copy of it)
            auto best = cache.parked.end();
            bool from_head = false;
            int64_t best_r = resume;
            int best_ck = -1;
            for (auto it = cache.parked.begin(); it != cache.parked.end(); ++it) {
                int ck = -1;
                const int64_t r = takes_at(it->ids, it->checks, ck);
                if (r > best_r && (r == (int64_t) it->ids.size() || ck >= 0)) {
                    best = it;
                    best_r = r;
                    best_ck = ck;
                }
            }
            if (cache.head) {
                int ck = -1;
                const int64_t r = takes_at(cache.head->ids, cache.head->checks, ck);
                if (r > best_r && (r == (int64_t) cache.head->ids.size() || ck >= 0)) {
                    from_head = true;
                    best = cache.parked.end();
                    best_r = r;
                    best_ck = ck;
                }
            }
            // --conversation-save: a file (or pending async-write entry) that serves more of it than the live state
            // and every parked one, as far as the RAM it is read into leaves the floor free
            const auto avail = strata::core::available_host_bytes();
            const bool files_ok =
                (!strata::kernels::cvec().loaded() || strata::kernels::cvec_enabled()) && !model.wss_active();
            ConversationFolder::Match file_match;
            if (folder.on() && files_ok) {
                file_match = folder.best_match(best_r, avail, cache.min_free, takes_at);
                if (file_match.tokens > best_r) {
                    best_r = file_match.tokens;
                    best = cache.parked.end();
                    from_head = false;
                    best_ck = -1;
                } else {
                    file_match = {};
                }
            }
            if (file_match.tokens > 0) {
                const auto f0 = Clock::now();
                std::vector<int32_t> fids;
                strata::core::PlainModel::Snapshot snap;
                std::vector<Checkpoint> fchecks;
                std::filesystem::path source;
                bool from_queue = false;
                std::string ferr;
                if (folder.load_match(file_match, fids, snap, fchecks, source, from_queue, ferr) &&
                    (file_match.ck < 0 || (size_t) file_match.ck < fchecks.size())) {
                    std::shared_ptr<const strata::core::ConversationDiskOrigin> origin;
                    if (!source.empty()) {
                        std::error_code ec;
                        const auto modified = std::filesystem::last_write_time(source, ec);
                        if (!ec)
                            origin = std::make_shared<strata::core::ConversationDiskOrigin>(
                                strata::core::ConversationDiskOrigin{source, modified});
                    }
                    park_live(cache.parked.end());   // the live conversation first
                    if (!model.restore_state(snap, err) ||
                        (file_match.ck >= 0 && !model.restore_recurrent(*fchecks[(size_t) file_match.ck].snap, err))) {
                        std::printf("FATAL %s\n", err.c_str());
                        std::fflush(stdout);
                        return 1;
                    }
                    std::fprintf(stderr, "xestrata (%s): conversation save: %s %zu tokens (%zu MiB) in %.1f ms%s\n",
                                 arch.c_str(), from_queue ? "reclaimed queued" : "read", fids.size(),
                                 snap.bytes() >> 20,
                                 std::chrono::duration<double, std::milli>(Clock::now() - f0).count(),
                                 file_match.ck >= 0 ? ", from its checkpoint" : "");
                    live_origin = origin;
                    live = std::move(fids);
                    checks = std::move(fchecks);
                    for (Checkpoint& c : checks) c.used = ++check_clock;
                    from_check.reset();
                    resume = best_r;
                } else {
                    std::fprintf(stderr, "xestrata (%s): conversation save: %s; reading the prompt\n", arch.c_str(),
                                 ferr.c_str());
                }
            } else if (from_head && cache.head) {
                park_live(cache.parked.end());
                if (!model.restore_state(cache.head->snap, err) ||
                    (best_ck >= 0 && !model.restore_recurrent(*cache.head->checks[(size_t) best_ck].snap, err))) {
                    cache.clear_head();
                    rejected_snapshot();
                } else {
                    from_check.reset();
                    live = cache.head->ids;
                    live_origin = cache.head->disk_origin;
                    checks = cache.head->checks;
                    resume = best_r;
                    std::fprintf(stderr, "xestrata (%s): borrowed protected head snapshot (%lld tokens)\n", arch.c_str(),
                                 (long long) best_r);
                }
            } else if (best != cache.parked.end()) {
                park_live(best);
                if (!model.restore_state(best->snap, err) ||
                    (best_ck >= 0 && !model.restore_recurrent(*best->checks[(size_t) best_ck].snap, err))) {
                    cache.erase_parked(best);
                    rejected_snapshot();
                } else {
                    from_check.reset();
                    if (best_ck >= 0) {   // a branch of it: the parked one stays as it is
                        best->checks[(size_t) best_ck].used = ++check_clock;
                        live = best->ids;
                        live_origin = best->disk_origin;
                        checks = best->checks;
                        std::fprintf(stderr, "xestrata (%s): a parked conversation's checkpoint at %lld of its %zu tokens\n",
                                     arch.c_str(), (long long) best_r, best->ids.size());
                    } else {
                        live = std::move(best->ids);
                        live_origin = best->disk_origin;
                        checks = std::move(best->checks);
                        cache.erase_parked(best);
                    }
                    resume = best_r;
                }
            } else if (resume < (int64_t) live.size() && from_slot < 0) {
                // the request starts another conversation: keep this one.  Not on the next turn of the same one (it
                // sends the last prompt whole and then the history the client keeps, the reply's thinking dropped):
                // the copy would hold only that reply, which no request sends again (generate.cpp, next_turn)
                size_t common = 0;
                while (common < live.size() && common < (size_t) n && live[common] == ids[common]) ++common;
                if (live_prompt <= 0 || (int64_t) common < live_prompt) park_live(cache.parked.end());
            }
        }
        if (from_check) {   // the live conversation's own checkpoint
            if (!model.restore_recurrent(*from_check, err)) rejected_snapshot();
            else std::fprintf(stderr, "xestrata (%s): the conversation's checkpoint at %lld of its %zu tokens\n",
                              arch.c_str(), (long long) resume, live.size());
        } else if (resume > 0 && resume < (int64_t) live.size() && !model.barrier_before_kv_mutate(err)) {
            std::printf("FATAL %s\n", err.c_str());
            std::fflush(stdout);
            return 1;
        }
        // a prompt read from token 0 starts from a clean state: also after a request that failed half-way (`live` is
        // empty then, and the device holds what it wrote) or a switch of the control vector
        if (resume == 0 && !model.reset(err)) {
            std::printf("FATAL %s\n", err.c_str());
            std::fflush(stdout);
            return 1;
        }
        if (resume == 0) live_origin.reset();
        live.resize((size_t) resume);
        drop_checks_past(resume);
        // ... and what lies far past this request's need back to the expert tier (the conversation set aside first),
        // less what a parked conversation may need back (XESTRATA_KV_GROW_HOLD, kv_grow_hold.hpp)
        const int64_t kv_hold = strata::core::kv_grow_hold() ? cache.longest() + max_new + opt.max_t : 0;
        if (!model.kv_trim(kv_prompt_need + max_new + opt.max_t, kv_hold, err)) {
            std::printf("FATAL %s\n", err.c_str());
            std::fflush(stdout);
            return 1;
        }
        model.flush_pcie_auto();
        if (!model.vram_pressure_tick(true, err)) {
            std::printf("FATAL %s\n", err.c_str());
            std::fflush(stdout);
            return 1;
        }
        live_prompt = n;
        live_wss = model.wss_active();
        std::printf("RESUME %lld\n", (long long) resume);
        std::fflush(stdout);
        model.set_phase_sampling(base_sp, req_ps, cur_phase, grammar.active(), max_pen_n);
        if (model.has_qsa()) {
            const bool qsa_def = opt.qsa_default_set ? opt.qsa_default : (arch != "inkling2_loop");
            // multimodal_policy: dense for Qwen3.8-27B QSA when image embeddings are active
            const bool qsa_on = (geni && arch == "qwen35") ? false : (req_qsa >= 0 ? (req_qsa != 0) : qsa_def);
            model.set_qsa_enabled(qsa_on);
        }
        const Clock::time_point t0 = Clock::now();
        const int64_t hits0 = model.hits(), look0 = model.hits() + model.misses();
        const int64_t acc0 = model.spec_accepted(), off0 = model.spec_drafted();
        const int64_t ram0 = model.ram_reads(), files0 = model.file_reads(), offload0 = model.offloaded();
        const uint64_t file_bytes0 = model.file_read_bytes();
        bool ok = true;
        int32_t next = -1;
        bool windows = opt.prompt_chunk <= 0;
        // PP <position reached> <prompt tokens> <ms> <fresh tokens/s>, as Qwen3.8-Flash-Next's engine prints it: the
        // server's progress, and its sign that a long prompt is still being read (a silent engine is ended after
        // engine_silence_s: a 70K-token prompt of llm-jp-4.1 was, at 955 s)
        auto pp = [&](int64_t reached) {
            const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            std::printf("PP %lld %lld %.0f %.1f\n", (long long) reached, (long long) n, ms,
                        ms > 0.0 ? 1000.0 * (double) (reached - resume) / ms : 0.0);
            std::fflush(stdout);
            strata::core::progress_at("reading the prompt, done up to token", reached);
            strata::core::progress_beat();
        };
        // --prompt-cache: where the prompt is cut for a checkpoint (Checkpoint), in order; n ends the last part
        struct Cut { int64_t to; bool root, pin, tail = false, head = false; };
        std::vector<Cut> cuts;
        const bool want_head = req_head > 0 && req_head < n - 1 && cache.budget > 0 && req_ckpt && !geni &&
            !(cache.head && (int64_t) cache.head->ids.size() == req_head &&
              std::equal(cache.head->ids.begin(), cache.head->ids.end(), keys.begin()));
        if (cache.checkpoints > 0) {
            int64_t turn_at = strata::program::last_turn_boundary(ids, resume, cache.turn, cache.tail_role);
            const int64_t root_at = resume == 0 || resumed_from0
                ? strata::program::root_turn_boundary(ids, turn_at, cache.turn, cache.root) : -1;
            int64_t pin_at = -1;
            if (req_pin > 0) {
                if (cache.checkpoints < 3 || !req_ckpt)
                    std::fprintf(stderr, "xestrata (%s): pin=%lld ignored: %s\n", arch.c_str(), (long long) req_pin,
                                 req_ckpt ? "it needs --prompt-cache 3 or more" : "ckpt=0 keeps no checkpoint");
                else if (req_pin >= n - 1)
                    std::fprintf(stderr, "xestrata (%s): pin=%lld ignored: the prefix must be shorter than the prompt "
                                 "(%lld tokens)\n", arch.c_str(), (long long) req_pin, (long long) n);
                else if (req_pin > resume) pin_at = req_pin;
                else {   // one already there
                    bool found = false;
                    for (Checkpoint& c : checks) {
                        c.pinned = c.len == req_pin;
                        found = found || c.pinned;
                    }
                    if (!found)
                        std::fprintf(stderr, "xestrata (%s): pin=%lld: no checkpoint there to pin (the request resumed "
                                     "from %lld)\n", arch.c_str(), (long long) req_pin, (long long) resume);
                }
            }
            if (!req_ckpt) turn_at = -1;
            // every N fresh tokens, N a whole number of chunks, so that the parts end where the chunks would
            const int64_t chunk = std::max<int64_t>(1, model.prompt_chunk());
            const int64_t every = cache.every > 0 ? (cache.every + chunk - 1) / chunk * chunk : 0;
            for (int64_t p = resume + every; req_ckpt && every > 0 && p < (turn_at > 0 ? turn_at : n - 1); p += every)
                cuts.push_back({p, false, false});
            int64_t media_prefix_at = -1;
            int64_t media_at = -1;
            if (req_ckpt && !req_img_pos.empty()) {
                const int64_t mfloor = std::max(resume, root_at);
                const int64_t mbelow = turn_at > 0 ? turn_at : n - 1;
                media_prefix_at = strata::program::media_prefix_boundary(req_img_pos, mfloor, mbelow);
                const int64_t mend = strata::program::media_end_boundary(req_img_pos, ids, image_pad, -1);
                if (mend > mfloor && mend < mbelow) media_at = mend;
            }
            for (const int64_t p : {root_at, media_prefix_at, media_at, pin_at, turn_at})
                if (p > resume) cuts.push_back({p, p == root_at, p == pin_at});
            // --prompt-cache-tail: one more at the last chunk boundary short of the prompt's end, the first to leave
            if (cache.tail && req_ckpt && every > 0) {
                const int64_t p = resume + (n - 1 - resume) / chunk * chunk;
                if (p > resume && p != turn_at) cuts.push_back({p, false, false, true});
            }
        }
        if (want_head && req_head > resume) cuts.push_back({req_head, false, false, false, true});
        if (!cuts.empty()) {
            std::sort(cuts.begin(), cuts.end(), [](const Cut& a, const Cut& b) { return a.to < b.to; });
            for (size_t i = 1; i < cuts.size(); ++i)   // one place, one checkpoint
                if (cuts[i].to == cuts[i - 1].to) {
                    cuts[i].root = cuts[i].root || cuts[i - 1].root;
                    cuts[i].pin = cuts[i].pin || cuts[i - 1].pin;
                    cuts[i].tail = cuts[i].tail && cuts[i - 1].tail;
                    cuts[i].head = cuts[i].head || cuts[i - 1].head;
                    cuts[i - 1].to = -1;
                }
            cuts.erase(std::remove_if(cuts.begin(), cuts.end(), [](const Cut& c) { return c.to < 0; }), cuts.end());
        }
        auto save_head_at = [&](int64_t L) {
            if (L <= 0 || L >= n - 1 || cache.budget <= 0) return;
            const int64_t need = (int64_t) model.state_bytes(L);
            const auto avail = strata::core::available_host_bytes();
            if (need <= 0 || need > cache.budget || !avail || (int64_t) *avail - need <= cache.min_free) return;
            ConversationCache::Entry he;
            std::string herr;
            if (!model.freeze_state(L, false, he.snap, herr)) return;
            he.disk_origin = live_origin;
            he.ids.assign(keys.begin(), keys.begin() + (std::ptrdiff_t) L);
            if (cache.put_head(std::move(he), [&](ConversationCache::Entry&& ev) {
                    to_folder(std::move(ev.ids), std::move(ev.snap), std::move(ev.checks), "evicted");
                })) {
                std::fprintf(stderr, "xestrata (%s): protected head snapshot at %lld tokens (%zu MiB, locked_bytes=%zu)\n",
                             arch.c_str(), (long long) L, cache.head ? cache.head->snap.bytes() >> 20 : 0u, cache.locked);
            }
        };
        if (want_head && req_head == resume) save_head_at(req_head);
        const int64_t n_end = req_prefill ? n - 1 : n;   // where the read stops
        cuts.push_back({n_end, false, false});
        // the recurrent states after the first L tokens, kept in RAM while it leaves the floor free; the least
        // recently used one leaves past --prompt-cache, never the root or the pinned one
        auto checkpoint_at = [&](int64_t L, bool root, bool pin, bool tail, bool reply = false) {
            auto snap = std::make_shared<strata::core::PlainModel::Snapshot>();
            std::string cerr;
            if (!model.freeze_state(L, true, *snap, cerr)) {
                std::fprintf(stderr, "xestrata (%s): checkpoint at %lld skipped: %s\n", arch.c_str(), (long long) L,
                             cerr.c_str());
                return;
            }
            const auto avail = strata::core::available_host_bytes();
            if (!avail || (int64_t) *avail <= cache.min_free) {
                std::fprintf(stderr, "xestrata (%s): checkpoint at %lld skipped: the RAM is short\n", arch.c_str(),
                             (long long) L);
                return;
            }
            if (pin)
                for (Checkpoint& c : checks) c.pinned = false;
            std::fprintf(stderr, "xestrata (%s): checkpoint at %lld tokens (%zu MiB%s)\n", arch.c_str(), (long long) L,
                         snap->bytes() >> 20, root ? ", the system prompt's" : pin ? ", pinned" : "");
            if (reply)   // a reply's newest only: the next request leaves it near its end, if at all
                checks.erase(std::remove_if(checks.begin(), checks.end(), [](const Checkpoint& c) { return c.reply; }),
                             checks.end());
            checks.push_back({L, std::move(snap), ++check_clock, root, pin, tail, reply});
            while ((int) checks.size() > cache.checkpoints) {
                // The shared policy takes a chain in token order, root first.
                const size_t count = checks.size();
                std::vector<size_t> order(count);
                for (size_t i = 0; i < count; ++i) order[i] = i;
                std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                    return checks[a].root != checks[b].root ? checks[a].root : checks[a].len < checks[b].len;
                });
                std::vector<int64_t> lens(count);
                std::vector<uint64_t> stamps(count);
                auto tail = std::make_unique<bool[]>(count);
                auto pinned = std::make_unique<bool[]>(count);
                for (size_t i = 0; i < count; ++i) {
                    const auto& c = checks[order[i]];
                    lens[i] = c.len;
                    stamps[i] = c.used;
                    tail[i] = c.tail;
                    pinned[i] = c.pinned || c.root;
                }
                const size_t victim = cache.spread
                    ? strata::program::conv_cache::spread_victim(lens.data(), stamps.data(), count, cache.checkpoints,
                                                                 tail.get(), pinned.get())
                    : strata::program::conv_cache::eviction_victim(stamps.data(), count, cache.checkpoints,
                                                                   tail.get(), pinned.get());
                checks.erase(checks.begin() + (std::ptrdiff_t) order[victim]);
            }
        };
        if (geni) model.set_embeddings(&row_ptr);   // the pictures' rows for the prompt's cells
        if (!constrain(ids.back())) {   // the first pick, after the prompt
            std::printf("ERR %s\n", cerr.c_str());
            std::fflush(stdout);
            continue;
        }
        const bool flex_active = flex_eligible && !batch_on();
        int64_t flex_emitted = 0;
        bool flex_stopped = false;
        const char* flex_finish = "length";
        Clock::time_point flex_t1 = Clock::now();
        std::vector<float> wlog(req_logprobs >= 0 ? (size_t) opt.max_t * (size_t) V : 0);   // a window's rows
        auto told = Clock::now();
        int64_t read_to = resume;
        if (flex_active) {
            const int64_t neg_n = (int64_t) req_flex_neg_ids.size();
            const int64_t flex_steps = req_flex_max_tokens > 0 ? std::min<int64_t>(max_new, req_flex_max_tokens) : max_new;
            std::vector<float> z_neg((size_t) V, 0.0f), z_pos((size_t) V, 0.0f);
            std::vector<float> z_comb((size_t) V, 0.0f);
            auto run_prompt_logits = [&](const std::vector<int32_t>& seq, float* dst_logits, std::string& e) -> bool {
                if (!model.reset(e)) return false;
                bool p_ok = false;
                if (opt.prompt_chunk > 0) {
                    p_ok = model.prompt(seq.data(), (int64_t) seq.size(), 0, out.data(), dst_logits, e);
                    if (!p_ok && !e.empty()) return false;
                }
                if (!p_ok) {
                    std::vector<float> tmp_w((size_t) opt.max_t * (size_t) V, 0.0f);
                    if (!model.forward_run(seq.data(), (int64_t) seq.size(), 0, out.data(), tmp_w.data(), e))
                        return false;
                    const int w = (int) (((int64_t) seq.size() - 1) % opt.max_t) + 1;
                    std::copy(tmp_w.begin() + (std::ptrdiff_t) ((size_t) (w - 1) * (size_t) V),
                              tmp_w.begin() + (std::ptrdiff_t) ((size_t) w * (size_t) V), dst_logits);
                }
                return true;
            };
            strata::core::PlainModel::Snapshot neg_snap, pos_snap;
            ok = run_prompt_logits(req_flex_neg_ids, z_neg.data(), err);
            if (ok && flex_steps > 1) ok = model.save_state(neg_n, neg_snap, err);
            if (ok && dr.loaded && flex_steps == 1) {
                const int64_t cap = dr.deferred ? 256 : 2048;
                if (model.set_prompt_taps(std::max<int64_t>(0, n - 2047), cap,
                                          [&](const float* taps, int64_t rows, int64_t p0, std::string& e) {
                                              return dr.context(taps, rows, p0, e);
                                          }, err)) {
                    bool cold = false;
                    if (dr.begin_request(ids.data(), n, 0, &cold, err)) dr.note_rows(ids.data(), n, 0);
                } else {
                    err.clear();
                    req_df2 = false;
                    cur_df2 = false;
                }
            } else if (flex_steps > 1) {
                req_df2 = false;
                cur_df2 = false;
            }
            if (ok) ok = run_prompt_logits(ids, z_pos.data(), err);
            read_to = ok ? n_end : 0;
            if (ok) {
                live.assign(keys.begin(), keys.begin() + n_end);
                auto flex_pick = [&](int32_t fed, uint64_t step_idx) -> int32_t {
                    bool masked = false;
                    if (grammar.active()) {
                        masked = grammar.fill(&fed, 1, grammar_row.data());
                        if (!masked) grammar.stop();
                    }
                    if (script.active()) masked = script.fill(&fed, 1, grammar_row.data(), masked) || masked;
                    if (no_repeat.active()) masked = no_repeat.fill_after_history(grammar_row.data(), masked) || masked;
                    const int32_t* hptr = seen.size() > pen_from ? (seen.data() + pen_from) : nullptr;
                    const int hlen = seen.size() > pen_from ? (int) (seen.size() - pen_from) : 0;
                    const int32_t tok = strata::core::flex_combine_and_sample(
                        z_pos.data(), z_neg.data(), (int) V, req_flex_lambda, req_flex_alpha,
                        bias.empty() ? nullptr : bias.data(), masked ? grammar_row.data() : nullptr, hptr, hlen, sp,
                        step_idx, z_comb.data());
                    if (req_logprobs >= 0 && lrow.size() == z_comb.size()) lrow = z_comb;
                    return tok;
                };
                int64_t pos_len = n, neg_len = neg_n;
                flex_t1 = Clock::now();
                for (int64_t s_i = 0; ok && s_i < flex_steps && !model.nonfinite_logits(); ++s_i) {
                    if (stop_req.load()) {
                        flex_stopped = true;
                        flex_finish = "cancel";
                        break;
                    }
                    if (s_i > 0) {
                        if (!model.forward(&next, 1, pos_len, out.data(), z_pos.data(), err)) { ok = false; break; }
                        live.push_back(next);
                        ++pos_len;
                        if (!model.save_state(pos_len, pos_snap, err)) { ok = false; break; }
                        if (!model.restore_state(neg_snap, err)) { ok = false; break; }
                        if (!model.forward(&next, 1, neg_len, out.data(), z_neg.data(), err)) { ok = false; break; }
                        ++neg_len;
                        if (s_i + 1 < flex_steps && !model.save_state(neg_len, neg_snap, err)) { ok = false; break; }
                        if (!model.restore_state(pos_snap, err)) { ok = false; break; }
                    }
                    const int32_t fed = (s_i == 0) ? ids.back() : next;
                    next = flex_pick(fed, (uint64_t) s_i);
                    if (!picked(next)) {
                        err = cerr;
                        ok = false;
                        break;
                    }
                    std::printf("T %d\n", next);
                    lp_line(next);
                    std::fflush(stdout);
                    ++flex_emitted;
                    if (std::find(eos.begin(), eos.end(), next) != eos.end()) {
                        flex_stopped = true;
                        flex_finish = "stop";
                        break;
                    }
                }
            }
        }
        // DFlash2 loaded: its ring from the conversation's log where it can (the part the prompt does not read again),
        // and the prompt's last 2047 rows' taps (its window) handed to it as the prompt is read
        if (!flex_active && dr.loaded) {
            const int64_t cap = dr.deferred ? 256 : 2048;   // the measurement's prompts are short
            if (!model.set_prompt_taps(std::max<int64_t>(0, n - 2047), cap,
                                       [&](const float* taps, int64_t rows, int64_t p0, std::string& e) {
                                           return dr.context(taps, rows, p0, e);
                                       }, err)) {
                // The prompt taps' staging does not fit in the VRAM left (a small card that holds the experts):
                // answer this request with the MTP layer (or plainly, without one) instead of failing it.  Clear the
                // taps so the prompt path delivers none; DFlash2's ring is left untouched (begin_request not called).
                std::fprintf(stderr, "xestrata plain: %s - this request answers without DFlash2\n", err.c_str());
                std::string e2;
                model.set_prompt_taps(0, 0, nullptr, e2);
                req_df2 = false;
                err.clear();
            } else {
                bool cold = false;
                if (!dr.begin_request(ids.data(), n, resume, &cold, err)) {
                    std::string e2;
                    model.set_prompt_taps(0, 0, nullptr, e2);   // no taps left set for a request that is not read
                    std::printf("ERR %s\n", err.c_str());
                    std::fflush(stdout);
                    continue;
                }
                dr.note_rows(ids.data() + resume, n - resume, resume);
            }
        }
        int yielded_slot = -1;
        bool batch_error = false;
        const int64_t chunk = std::max<int64_t>(1, model.prompt_chunk());
        if (!flex_active)
        for (const Cut& c : cuts) {
            if (stop_req.load()) break;
            if (c.to <= read_to) continue;   // (prefill=1: a cut at the token it leaves out)
            // Keep the original short-read decision for the entire cut, not just its final slice.
            const int64_t short_read = cache.short_read >= 0 ? cache.short_read : opt.max_t;
            const bool win = windows || (read_to > 0 && c.to - read_to <= short_read);
            while (read_to < c.to && !stop_req.load()) {
                const auto start = Clock::now();
                // Avoid emitting progress and re-entering the scheduler for every tiny decode-shaped prefill window.
                const int64_t slice = win || windows ? std::max<int64_t>(chunk, opt.max_t * 16LL) : chunk;
                const int64_t to = bs.empty() ? c.to : std::min(c.to, read_to + slice);
                if (!win && !windows) {
                    model.set_prompt_progress([&, from = read_to](int64_t read, int64_t) { pp(from + read); });
                    ok = model.prompt(ids.data() + read_to, to - read_to, read_to, out.data(),
                                      to < n_end || lrow.empty() ? nullptr : lrow.data(), err);
                    model.set_prompt_progress(nullptr);
                    next = out[0];
                    if (!ok && err.empty()) ok = windows = true;   // no room for the chunks: through the windows
                }
                if (win || windows) {   // (--pipeline-windows on a layer split: the windows pipelined over the stages)
                    const int64_t from = read_to;
                    ok = model.forward_run(ids.data() + from, to - from, from, out.data(),
                                           to < n_end || wlog.empty() ? nullptr : wlog.data(), err, [&](int64_t read) {
                                               if (from + read < n && Clock::now() - told >= std::chrono::seconds(1)) {
                                                   pp(from + read);   // a window is a few tokens
                                                   told = Clock::now();
                                               }
                                           });
                    const int w = (int) ((to - from - 1) % opt.max_t) + 1;   // the last window's rows
                    next = out[(size_t) w - 1];
                    if (ok && to == n_end && !wlog.empty())   // the last row's logits: the first pick's
                        std::copy(wlog.begin() + (std::ptrdiff_t) ((size_t) (w - 1) * (size_t) V),
                                  wlog.begin() + (std::ptrdiff_t) ((size_t) w * (size_t) V), lrow.begin());
                }
                if (!ok || model.nonfinite_logits()) break;
                read_to = to;
                if (to == c.to) {
                    if (to < n_end && cache.checkpoints > 0 && (c.root || c.pin || c.tail || !c.head))
                        checkpoint_at(to, c.root, c.pin, c.tail);
                    if (c.head) save_head_at(to);
                }
                if (bs.empty() || to == n_end || stop_req.load()) continue;
                pp(to);
                const int ys = strata::program::batch_prefill_controls(in, [&](int slot) {
                    if (slot < (int) bs.size() && bs[(size_t) slot].active) bs[(size_t) slot].stop = true;
                });
                if (ys >= 0 && ys < (int) bs.size() && !bs[(size_t) ys].active &&
                    (admit_slot < 0 || ys == admit_slot) && !geni &&
                    n_end - to > std::max(chunk, short_read)) {
                    std::string ye;
                    park_slot(ys);
                    BSlot& slot = bs[(size_t) ys];
                    if (model.copy_session(-1, ys, to, false, ye)) {
                        slot = BSlot{};
                        slot.held = slot.partial = true;
                        slot.partial_from0 = resume == 0 || resumed_from0;
                        slot.disk_origin = live_origin;
                        slot.ids.assign(keys.begin(), keys.begin() + to);
                        slot.checks = checks;   // share the checkpoints, not their snapshot bytes
                        yielded_slot = ys;
                        break;
                    }
                    slot.held = false;   // the copy may have overwritten part of this slot
                    std::fprintf(stderr, "xestrata (%s): batch yield to slot %d failed: %s\n", arch.c_str(), ys, ye.c_str());
                }
                if (!strata::program::batch_prefill_decode(Clock::now() - start, [&] {
                        return !stop_req.load() && !nonfinite_batch && batch_on();
                    }, [&] { return groups > 1 ? pipe_step(err, false) : batch_step(err); })) {
                    ok = false;
                    batch_error = true;
                    break;
                }
                while (!model.pipe_empty()) {
                    if (pipe_step(err, true)) continue;
                    ok = false;
                    batch_error = true;
                    break;
                }
                if (!ok || model.nonfinite_logits()) break;
            }
            if (!ok || model.nonfinite_logits() || yielded_slot >= 0 || stop_req.load()) break;
        }
        model.set_embeddings(nullptr);
        if (batch_error) {
            std::printf("FATAL the batch window failed: %s\n", err.c_str());
            std::fflush(stdout);
            return 1;
        }
        if (ok && !model.nonfinite_logits() && (yielded_slot >= 0 || (stop_req.load() && !(flex_active && flex_emitted > 0)))) {
            live.clear();   // only the yielded slot and completed checkpoints describe this partial prefill
            live_prompt = 0;
            if (yielded_slot >= 0) std::printf("YIELDED %d %lld\n", yielded_slot, (long long) read_to);
            strata::program::DoneLine done;
            done.prompt = n;
            done.prompt_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            done.finish = "cancel";
            done.reused = resume;
            done.read = read_to - resume;
            strata::program::print_done(done);
            if (admit_slot >= 0) std::printf("BADM %d 0\n", admit_slot);
            std::fflush(stdout);
            continue;
        }
        if (model.nonfinite_logits()) {
            const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            if (!recover_nonfinite(true, err)) {
                std::printf("FATAL expert L1 repair failed: %s\n", err.c_str());
                std::fflush(stdout);
                return 1;
            }
            strata::program::print_done({0, n, ms, 0, "nonfinite", 0, 0, resume, 0, 0, 0, 0, 0.0, 0, 0, {}});
            if (admit_slot >= 0) std::printf("BADM %d 0\n", admit_slot);
            std::fflush(stdout);
            continue;
        }
        if (!ok) {   // the state is the device's, half written: the next request starts over
            model.cancel_frozen_states();
            live.clear();
            checks.clear();
            std::printf("ERR %s\n", err.c_str());
            std::fflush(stdout);
            continue;
        }
        if (read_to < n_end) {
            std::string tap_err;
            if (dr.loaded) model.set_prompt_taps(0, 0, nullptr, tap_err);
            // A saved recurrent checkpoint can only be used with the matching live KV. Keep that prefix, but
            // do not treat the partially read state as a complete live prompt.
            live.assign(keys.begin(), keys.begin() + read_to);
            live_prompt = 0;
            const double prompt_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            strata::program::print_done({0, n, prompt_ms, 0, "cancel", 0, 0, resume, 0, 0, 0, 0, 0.0, read_to - resume, 0, {}});
            if (admit_slot >= 0) std::printf("BADM %d 0\n", admit_slot);
            std::fflush(stdout);
            continue;
        }
        if (!flex_active) live.assign(keys.begin(), keys.begin() + n_end);
        const Clock::time_point t1 = flex_active ? flex_t1 : Clock::now();
        if (strata::env_auto("STATE_HASH") == 1) model.log_state_hash((int64_t) live.size());
        const char* finish = flex_stopped ? flex_finish : "length";
        long long produced = flex_active && flex_emitted > 0 ? (long long) (flex_emitted - 1) : 0;
        // Early Prefill Token #1 emit: validate and flush the first token immediately before CPU drafter
        // prompt ingestion and GPU spec_start() drafting, minimizing TTFT while preventing double emission.
        bool first_emitted = flex_active && flex_emitted > 0;
        if (!flex_active && ok && !req_prefill && !model.nonfinite_logits()) {
            if (!picked(next)) {
                err = cerr;
                ok = false;
            } else {
                std::printf("T %d\n", next);
                lp_line(next);
                std::fflush(stdout);
                first_emitted = true;
            }
        }
        const bool done_after_first =
            first_emitted &&
            (flex_stopped || (produced + 1 >= max_new) || std::find(eos.begin(), eos.end(), next) != eos.end());
        // with drafts: a window emits the accepted drafts and the token after them, sent one by one; the state holds
        // every one of them but the last, as `live` does.  Under sampling too: a window's row t draws with the counter
        // of its position, as a token a window would, and keeps a draft only where it equals that pick, so the text
        // is the seed's whatever the drafts (as Qwen3.8-Flash-Next's)
        // --suffix-draft / --lookup-chain / --ngram-chain: drafts from earlier repeats of the conversation's text
        const bool lookup = opt.suffix_draft > 0 || opt.lookup_chain > 0;
        const bool sfx_active = lookup || req_copy_hybrid;
        const bool ngram_on = opt.ngram_chain > 0;
        const bool copy_edit_on = strata::spec::CopyEditDrafter::copy_index_enabled() ||
                                  strata::spec::CopyEditDrafter::edit_copy_enabled();
        static strata::spec::SuffixDrafter sfx(opt.suffix_draft > 0 ? opt.suffix_draft : opt.lookup_chain_min, 64,
                                               (size_t) ctx + 4096);
        static strata::spec::NgramChain ngram_chain;
        static strata::spec::CopyEditDrafter copy_edit;
        static strata::spec::OmegaTreeBuilder omega;
        strata::spec::WideCopyController wide_ctrl(wide_calib, std::min(opt.max_t, model.window_drafts() + 1));
        std::vector<int32_t> ext((size_t) std::max(opt.max_t, strata::spec::kWideCopyMaxTokens) + 2);
        std::vector<int32_t> copy64_buf((size_t) strata::spec::SuffixDrafter::kMaxCopyDrafts + 1, 0);
        const bool spec = ((model.drafts() > 0 && !req_off) || lookup || ngram_on || req_df2 || req_copy_hybrid ||
                           (copy_edit_on && !req_off && model.window_drafts() > 0)) && !constrained;
        // DFlash2's drafts for the next window (bdraft2 can draft right after prompt taps fill its ring)
        constexpr int kD2 = strata::core::Dflash2Drafter::kMaxDrafts;
        int32_t d2[kD2] = {};
        float d2p[kD2] = {};
        bool d2_have = false;
        int d2_width = strata::kernels::kVerifyNarrowT;
        int d2_copy_full_streak = 0;
        double d2_acc_ema = 0.0;
        // Dense models (n_expert == 0) keep every weight resident and share weight reads across the verify window's
        // rows, so checking all cap - 1 drafts pays; df2_default_conf(slots=0) is the all-CPU MoE floor (0.8).
        const double d2_conf = opt.draft_conf > 0.0
                                   ? opt.draft_conf
                                   : (model.spec().n_expert == 0 ? 0.0 : strata::spec::df2_default_conf(model.slots()));
        if (spec && !done_after_first && sfx_active) {
            sfx.reset();
            sfx.append(live.data(), live.size());
            sfx.append(next);
            if (strata::spec::SharedNgram8Cache::enabled() &&
                sfx.size() > (size_t) strata::spec::SharedNgram8Cache::kOrder) {
                strata::spec::SharedNgram8Cache::global().ingest(sfx.history().data(), sfx.history().size());
            }
        }
        if (spec && !done_after_first && ngram_on) {
            ngram_chain.reset();
            ngram_chain.ingest(live.data(), (int64_t) live.size());
            ngram_chain.append(next);
        }
        if (spec && !done_after_first && copy_edit_on) {
            copy_edit.reset(live.data(), live.size(), (int) std::min<int64_t>(max_new + 64, ctx));
            copy_edit.append(next);
        }
        if (spec && !done_after_first && strata::spec::OmegaTreeBuilder::enabled()) {
            omega.reset(live.data(), live.size());
            omega.observe_committed(next);
        }
        if (spec && !done_after_first && !req_prefill && !model.spec_start(next, (int64_t) live.size(), err, req_df2 || model.drafts() == 0)) ok = false;
        std::vector<int32_t> pend;
        size_t at = 0;
        std::vector<uint32_t> script_rows;   // per-row grammar and/or script-guard masks for a spec window
        if (spec && !done_after_first && (script.active() || grammar.active()))
            model.set_window_masks([&](const int32_t* win, int T, std::string& e) {
                const int w = std::max(grammar.active() ? grammar.words() : 0, script.active() ? script.words() : 0);
                script_rows.resize(std::max(script_rows.size(), (size_t) T * (size_t) w));
                bool masked = false;
                if (grammar.active()) {
                    masked = grammar.fill(win, T, script_rows.data());
                    if (!masked) {
                        std::fprintf(stderr, "xestrata (%s): the grammar failed: the rest of this reply is not constrained\n",
                                     arch.c_str());
                        grammar.stop();
                        model.set_phase_grammar(false);
                    }
                }
                if (script.active()) {
                    masked = script.fill(win, T, script_rows.data(), masked) || masked;
                    if (script.has_alt_soft_bias()) model.set_logit_bias_alt_mask(script.alt_mask(win, T));
                }
                return model.set_allowed_rows(masked ? script_rows.data() : nullptr, T, e);
            });
        int64_t reply_ck = (int64_t) live.size();   // --reply-checkpoint-every: where the last one was taken
        while (ok && !req_prefill && !model.nonfinite_logits()) {
            if (!first_emitted) {
                std::printf("T %d\n", next);
                lp_line(next);
                std::fflush(stdout);
            } else {
                first_emitted = false;
            }
            ++produced;
            strata::core::progress_at("decoding", (int64_t) produced);
            strata::core::progress_beat();
            if (flex_stopped) break;
            if (std::find(eos.begin(), eos.end(), next) != eos.end()) { finish = "stop"; break; }
            if (produced >= max_new) break;
            if (at < pend.size()) {   // the window read this one already
                live.push_back(next);
                next = pend[at++];
                continue;
            }
            if (stop_req.load()) { finish = "cancel"; break; }
            // Bdraft2's first proposal is part of the first verification window, not the first token.
            if (produced == 1 && spec && req_df2 && dr.is_block_drafter() && dr.loaded &&
                (int64_t) live.size() + 1 < opt.max_cells) {
                dr.set_draft_sampling(model.sampler(), opt.coupled_draft && !grammar.active());
                d2_started = Clock::now();
                if (!dr.draft_after_prompt(next, (int64_t) live.size(), d2, d2p, err)) { ok = false; break; }
                d2_have = true;
            }
            // --reply-checkpoint-every: the state of a long reply now and then (here, between windows, it is that of
            // `live`), so that a request that leaves the reply near its end reads at most that many tokens again.
            // The server does after a thinking budget's wrap-up: the next pass and the next turn send the reply's text
            // encoded whole, whose last token can differ from the one the model wrote (and a recurrent state goes back
            // only to a checkpoint)
            if (cache.reply_every > 0 && cache.checkpoints > 0 && model.recurrent() &&
                (int64_t) live.size() - reply_ck >= cache.reply_every) {
                checkpoint_at((int64_t) live.size(), false, false, true, true);
                reply_ck = (int64_t) live.size();
            }
            if (spec && cur_df2) {   // DFlash2 / Bdraft2: its window (+ 64-row Copy D0 Hybrid / EditCopy / omega tree), then its next
                const auto round_t0 = Clock::now();
                int n_emit = 0;
                const int df2_cap = std::min(d2_width, dr.window);
                int valid_d2 = 0;
                if (d2_have) {
                    while (valid_d2 < df2_cap - 1 && d2[valid_d2] >= 0) ++valid_d2;
                }
                model.draft_policy().set_context(static_cast<int64_t>(live.size()));
                int n_ext = 0;
                if (d2_have) {
                    const bool minp_d2 = req_spec_min_p >= 0.0 || opt.spec_window == "min-p";
                    if (opt.draft_conf > 0.0 || (probe_running && !minp_d2)) {
                        n_ext = strata::spec::df2_window(d2p, valid_d2 + 1, d2_conf) - 1;
                    } else if (minp_d2) {
                        const double floor_p = req_spec_min_p >= 0.0 ? req_spec_min_p : opt.spec_min_p;
                        if (floor_p > 0.0) {
                            while (n_ext < valid_d2 && d2p[n_ext] >= static_cast<float>(floor_p)) ++n_ext;
                        } else {
                            n_ext = valid_d2;
                        }
                    } else {
                        n_ext = model.draft_policy().block_window(d2p, valid_d2 + 1, d2_conf) - 1;
                    }
                }
                const int32_t* candidate = d2;
                bool static_window = false;
                strata::spec::CopyEditDrafter::Proposal ce;
                bool used_ce = false;
                strata::spec::SuffixDrafter::CopyProposal copy_prop;
                strata::spec::HybridDraftController::Decision hdec;
                hdec.window_rows = n_ext + 1;
                bool used_hybrid_copy = false;
                const int room_rows = (int) std::min<int64_t>(max_new - produced,
                                                              opt.max_cells - (int64_t) live.size());
                if (copy_edit_on && df2_cap > 1) {
                    ce = copy_edit.propose(df2_cap - 1, df2_cap - 1);
                    if (ce.is_edit && !ce.tokens.empty()) {
                        candidate = ce.tokens.data();
                        n_ext = std::min((int) ce.tokens.size(), df2_cap - 1);
                        used_ce = true;
                        static_window = true;
                    }
                }
                if (!used_ce && req_copy_hybrid && df2_cap > 1 && room_rows > 1) {
                    copy_prop = sfx.propose_copy(strata::spec::SuffixDrafter::kMaxCopyDrafts, copy64_buf.data());
                    strata::spec::SharedNgram8Cache::global().fallback_propose(
                        sfx.history(), strata::spec::SuffixDrafter::kMaxCopyDrafts, copy64_buf.data(), copy_prop.n,
                        copy_prop.match_len, copy_prop.contiguous);
                    if (hybrid_ctrl.paused()) hybrid_ctrl.record_shadow(copy64_buf.data(), copy_prop.n);
                    const bool ce_stronger =
                        !ce.tokens.empty() && (ce.is_edit || ce.match_len > copy_prop.match_len);
                    if (copy_prop.n > 0 && !ce_stronger) {
                        strata::spec::HybridDraftController::Request hreq;
                        hreq.neural_kind = dr.is_block_drafter() ? strata::spec::DrafterKind::BDraft2
                                                                 : strata::spec::DrafterKind::DFlash2;
                        hreq.neural_t = n_ext + 1;
                        hreq.neural_draft_ms = last_d2_ms;
                        hreq.copy_k = copy_prop.n;
                        hreq.copy_match = copy_prop.match_len;
                        hreq.copy_contiguous = copy_prop.contiguous;
                        hreq.max_verify_rows = std::min(strata::spec::SuffixDrafter::kMaxCopyRows, room_rows);
                        hreq.neural_already_ran = d2_have;
                        hreq.is_greedy = model.sampler().greedy || model.sampler().temperature <= 0.0f;
                        if (d2_have && n_ext > 0) {
                            double en = 1.0, pc = 1.0;
                            for (int i = 0; i < n_ext; ++i) {
                                pc *= model.draft_policy().df2_draft_q_at(d2p[i], i);
                                en += pc;
                            }
                            hreq.neural_expected_toks = en;
                        }
                        hdec = hybrid_ctrl.decide(model.draft_policy(), hreq);
                        // When neural block drafting already ran, require first-token agreement so plain copy
                        // never overwrites an edit token predicted by BDraft2/DFlash2. When neural drafting was
                        // preempted (`!d2_have`), always commit the copy continuation instead of dropping to T=1.
                        const bool agree_ok = !d2_have || (n_ext > 0 && copy64_buf[0] == d2[0]);
                        if ((hdec.use_copy && agree_ok) || !d2_have) {
                            const int raw_T = std::min(df2_cap, std::max(1, copy_prop.n + 1));
                            const int disc_T = strata::spec::HybridDraftController::discretize_copy_rows(
                                raw_T, std::max(2, hreq.neural_t), df2_cap);
                            candidate = copy64_buf.data();
                            n_ext = std::min(copy_prop.n, disc_T - 1);
                            hdec.use_copy = true;
                            used_hybrid_copy = true;
                            static_window = true;
                        } else {
                            hdec.use_copy = false;
                            hdec.skip_neural = false;
                            hdec.window_rows = n_ext + 1;
                        }
                    }
                }
                if (!used_ce && !used_hybrid_copy && req_static && d2_have) {
                    const int32_t prev = live.empty() ? -1 : live.back();
                    const int count = static_drafter.propose(prev, next, df2_cap - 1, ext.data());
                    if (count > 0) { candidate = ext.data(); n_ext = count; static_window = true; }
                }
                const int64_t p0 = model.pending_pos();
                const int32_t pending = next;
                const strata::kernels::SamplerParams& cur_sp = model.sampler();
                const bool use_ext_trav = !cur_sp.greedy && cur_sp.temperature > 0.0f && opt.coupled_draft &&
                                          strata::core::draft_verify_traversal_active() && d2_have && !static_window &&
                                          !used_ce && !used_hybrid_copy && dr.n_draft_dists() > 0;
                strata::spec::SpecTree tree;
                strata::spec::SpecTree::WalkResult walk;
                bool ran_tree = false;
                if (cur_sp.greedy && !script.active() && !grammar.active() && !used_hybrid_copy &&
                    strata::spec::OmegaTreeBuilder::enabled() && model.tree_verify_supported() && room_rows > 1) {
                    const int32_t* alt = (!used_ce && !ce.tokens.empty()) ? ce.tokens.data() : nullptr;
                    const int n_alt = alt != nullptr ? std::min((int) ce.tokens.size(), df2_cap - 1) : 0;
                    omega.build(tree, next, candidate, n_ext, used_ce ? nullptr : d2p, alt, n_alt,
                                df2_cap, room_rows - 1);
                    if (tree.has_branches()) {
                        if (!model.spec_step_tree(tree, eos, max_new - produced, out.data(), n_emit, walk, err, true)) {
                            ok = false;
                            break;
                        }
                        omega.observe_walk(walk, tree.n_nodes - tree.trunk_len);
                        ran_tree = true;
                    }
                } else if (use_ext_trav && !script.active() && !grammar.active() && !model.phase_active() &&
                           strata::spec::OmegaTreeBuilder::enabled() && model.tree_verify_supported() &&
                           room_rows > 1 && n_ext >= 1 && df2_cap >= 3 &&
                           strata::spec::draft_dist_binds(dr.draft_dists()[0], cur_sp.seed, (uint64_t) p0, d2[0], V) &&
                           dr.draft_dists()[0].count >= 2) {
                    strata::spec::DraftDist node_states[strata::spec::SpecTree::kMaxNodes] = {};
                    const int nd_dist = std::min(n_ext, dr.n_draft_dists());
                    const int tree_cap = std::min(df2_cap, room_rows);
                    const int room_d = room_rows - 1;
                    if (nd_dist >= 1 && tree_cap >= 3 && room_d >= 1) {
                        tree.reset(next);
                        node_states[0] = dr.draft_dists()[0];
                        const int max_kids = strata::spec::OmegaTreeBuilder::mode() >= 3 ? 4 : 3;
                        const int want0 = std::min({max_kids, node_states[0].count, tree_cap - 1});
                        const uint64_t node_key = (uint64_t) p0 ^ 0x9e3779b97f4a7c15ull;
                        if (want0 >= 2 &&
                            tree.add_sampled_siblings(0, node_states[0], node_key, want0, tree_cap, room_d) >= 2) {
                            int cur = -1;
                            for (int c = 1; c < tree.n_nodes; ++c) {
                                if (tree.parent[c] == 0 && tree.token[c] == d2[0]) {
                                    cur = c;
                                    break;
                                }
                            }
                            if (cur >= 0) {
                                for (int d = 1; d < nd_dist && tree.n_nodes < tree_cap && tree.depth[cur] < room_d;
                                     ++d) {
                                    if (!strata::spec::draft_dist_binds(dr.draft_dists()[d], cur_sp.seed,
                                                                        (uint64_t) (p0 + d), d2[d], V))
                                        break;
                                    node_states[cur] = dr.draft_dists()[d];
                                    node_states[cur].nkids = 1;
                                    node_states[cur].scheme = 0;
                                    const int nxt = tree.add_node(cur, d2[d]);
                                    if (nxt < 0) break;
                                    cur = nxt;
                                }
                            }
                            if (tree.has_branches()) {
                                if (!model.spec_step_tree(tree, eos, max_new - produced, out.data(), n_emit, walk, err,
                                                          true, node_states)) {
                                    ok = false;
                                    break;
                                }
                                omega.observe_walk(walk, tree.n_nodes - tree.trunk_len);
                                ran_tree = true;
                            }
                        }
                    }
                }
                if (!ran_tree) {
                    if (use_ext_trav) model.set_ext_draft_dists(dr.draft_dists(), dr.n_draft_dists());
                    else model.set_ext_draft_dists(nullptr, 0);
                    if (!model.spec_step(eos, max_new - produced, out.data(), n_emit, nullptr, err, nullptr, candidate,
                                         n_ext, used_ce ? ce.match_len : (used_hybrid_copy ? copy_prop.match_len : 0),
                                         true)) {
                        ok = false;
                        break;
                    }
                }
                // Wide 64-row Copy (D0) burst beside DFlash2 / BDraft2: keep the drafter ring synced per sub-window
                // via the fast context-only path while skipping block+head drafting across the entire burst.
                int64_t last_sub_p0 = p0;
                int last_sub_emit = n_emit;
                int32_t last_sub_rows[strata::core::Dflash2Drafter::kMaxRows + 1];
                last_sub_rows[0] = pending;
                for (int i = 1; i < n_emit && i <= strata::core::Dflash2Drafter::kMaxRows; ++i)
                    last_sub_rows[i] = out[(size_t) i - 1];
                int hybrid_total_rows = n_ext + 1;
                if (used_hybrid_copy && wide_ctrl.active() && !script.active() && !grammar.active() && hdec.window_rows > df2_cap &&
                    n_emit == n_ext + 1 && copy_prop.n > n_ext &&
                    produced + n_emit < max_new &&
                    std::find(eos.begin(), eos.end(), out[(size_t) n_emit - 1]) == eos.end() &&
                    out[(size_t) n_emit - 1] == copy64_buf[(size_t) n_ext]) {
                    int woff = n_ext + 1;
                    const int wlim = std::min(copy_prop.n, hdec.window_rows - 1);
                    while (woff < wlim && produced + n_emit < max_new) {
                        if (!dr.context(model.tap_dev(), last_sub_emit, last_sub_p0, err)) { ok = false; break; }
                        dr.note_rows(last_sub_rows, last_sub_emit, last_sub_p0);
                        const int64_t sub_p0 = model.pending_pos();
                        const int32_t sub_pending = out[(size_t) n_emit - 1];
                        const int64_t rem_lim = max_new - produced - n_emit;
                        const int64_t rem_ctx = opt.max_cells - sub_p0 - 1;
                        const int sub_take = (int) std::min<int64_t>({(int64_t) (wlim - woff), (int64_t) (df2_cap - 1),
                                                                      rem_lim - 1, rem_ctx});
                        if (sub_take <= 0) break;
                        int sub_emit = 0;
                        if (!model.spec_step(eos, rem_lim, out.data() + n_emit, sub_emit, nullptr, err, nullptr,
                                             copy64_buf.data() + woff, sub_take, copy_prop.match_len, true)) {
                            ok = false;
                            break;
                        }
                        last_sub_p0 = sub_p0;
                        last_sub_emit = sub_emit;
                        last_sub_rows[0] = sub_pending;
                        for (int i = 1; i < sub_emit && i <= strata::core::Dflash2Drafter::kMaxRows; ++i)
                            last_sub_rows[i] = out[(size_t) (n_emit + i - 1)];
                        n_emit += sub_emit;
                        hybrid_total_rows += sub_take + 1;
                        const bool hit_eos = std::find(eos.begin(), eos.end(), out[(size_t) n_emit - 1]) != eos.end();
                        const bool bonus_ok = !hit_eos && sub_emit == sub_take + 1 && (woff + sub_take < wlim) &&
                                              out[(size_t) n_emit - 1] == copy64_buf[(size_t) woff + (size_t) sub_take];
                        woff += sub_take + 1;
                        if (!bonus_ok) break;
                    }
                    if (!ok) break;
                }
                if (sfx_active) {
                    sfx.append(out.data(), (size_t) n_emit);
                    sfx.note_accepted(used_hybrid_copy ? std::max(0, n_emit - 1) : 0);
                }
                if (req_copy_hybrid && !used_hybrid_copy && hybrid_ctrl.paused()) {
                    hybrid_ctrl.check_shadow_resume(out.data(), n_emit);
                }
                if (copy_edit_on) {
                    copy_edit.append(out.data(), (size_t) n_emit);
                    if (used_ce) copy_edit.observe(std::max(0, n_emit - 1), n_ext, ce);
                }
                if (strata::spec::OmegaTreeBuilder::enabled()) omega.observe_committed(out.data(), (size_t) n_emit);
                if (req_block == 2 && d2_have && !static_window && produced + n_emit < max_new &&
                    std::find(eos.begin(), eos.end(), out[(size_t) n_emit - 1]) == eos.end()) {
                    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - d2_started).count();
                    block_policy.observe(0, 0, d2_width == strata::kernels::kWindowMaxT
                                                ? strata::spec::DrafterPolicy::Df2 : strata::spec::DrafterPolicy::Mtp,
                                         n_emit, ms);
                }
                const int tested_t = std::min(n_ext + 1, std::max(1, room_rows));
                const int trunk_t = ran_tree ? tree.trunk_len : tested_t;
                if (d2_have && !static_window) {
                    d2_acc_ema = d2_acc_ema > 0.0 ? (0.75 * d2_acc_ema + 0.25 * (double) n_emit) : (double) n_emit;
                    if (!probe_running && trunk_t > 1) {
                        const int acc_d2 = ran_tree
                            ? std::min(trunk_t - 1, std::max(0, walk.trunk_matched))
                            : std::min(trunk_t - 1, std::max(0, n_emit - 1));
                        model.draft_policy().observe_df2_drafts(d2p, trunk_t, acc_d2);
                    }
                }
                if (used_hybrid_copy && n_emit == n_ext + 1) ++d2_copy_full_streak;
                else d2_copy_full_streak = 0;
                if (intra_hybrid_on && d2_have && !static_window) {
                    intra_switch.observe_df2(std::max(0, n_emit - 1));
                }
                const bool ends = produced + n_emit >= max_new ||
                                  std::find(eos.begin(), eos.end(), out[(size_t) n_emit - 1]) != eos.end();
                bool skip_neural_next = false;
                if (!ends && req_copy_hybrid && !script.active() && !grammar.active()) {
                    auto next_cp =
                        sfx.propose_copy(strata::spec::SuffixDrafter::kMaxCopyDrafts, copy64_buf.data());
                    strata::spec::SharedNgram8Cache::global().fallback_propose(
                        sfx.history(), strata::spec::SuffixDrafter::kMaxCopyDrafts, copy64_buf.data(), next_cp.n,
                        next_cp.match_len, next_cp.contiguous);
                    const bool next_greedy = model.sampler().greedy || model.sampler().temperature <= 0.0f;
                    const int strong_thr = strata::spec::HybridDraftController::strong_match_threshold(next_greedy);
                    if (next_cp.n >= 3 && (next_cp.contiguous || next_cp.match_len >= strong_thr)) {
                        strata::spec::HybridDraftController::Request nreq;
                        nreq.neural_kind = dr.is_block_drafter() ? strata::spec::DrafterKind::BDraft2
                                                                 : strata::spec::DrafterKind::DFlash2;
                        nreq.neural_t = df2_cap;
                        nreq.neural_expected_toks = d2_acc_ema;
                        nreq.neural_draft_ms = last_d2_ms;
                        nreq.copy_k = next_cp.n;
                        nreq.copy_match = next_cp.match_len;
                        nreq.copy_contiguous = next_cp.contiguous;
                        nreq.max_verify_rows = std::min(strata::spec::SuffixDrafter::kMaxCopyRows, room_rows);
                        nreq.neural_already_ran = false;
                        nreq.is_greedy = next_greedy;
                        const auto ndec = hybrid_ctrl.decide(model.draft_policy(), nreq);
                        if (ndec.use_copy && ndec.skip_neural) skip_neural_next = true;
                    }
                }
                (void) d2_copy_full_streak;
                d2_have = false;
                if (!ends && intra_hybrid_on && !skip_neural_next && !intra_switch.pick_df2()) {
                    // T1-7: DFlash2 acceptance EMA fell below threshold -> switch mid-request to MTP.
                    if (!dr.context(model.tap_dev(), last_sub_emit, last_sub_p0, err)) { ok = false; break; }
                    cur_df2 = false;
                } else if (!ends && skip_neural_next) {
                    // Copy (D0) preempts neural block drafting: fast context-only ring update.
                    if (!dr.context(model.tap_dev(), last_sub_emit, last_sub_p0, err)) { ok = false; break; }
                } else if (!ends) {
                    const bool wide = dr.window >= strata::kernels::kWindowMaxT &&
                        (req_block == 1 || (req_block == 2 && block_policy.choose(0, 0, true) == strata::spec::DrafterPolicy::Df2));
                    d2_width = wide ? strata::kernels::kWindowMaxT : strata::kernels::kVerifyNarrowT;
                    if (!dr.is_block_drafter()) dr.df2.set_block_rows(d2_width);
                    dr.set_draft_sampling(model.sampler(), opt.coupled_draft && !grammar.active());
                    d2_started = Clock::now();
                    if (!dr.draft(model.tap_dev(), last_sub_emit, last_sub_p0, out[(size_t) n_emit - 1], d2, d2p, err)) {
                        ok = false;
                        break;
                    }
                    last_d2_ms = std::chrono::duration<double, std::milli>(Clock::now() - d2_started).count();
                    d2_have = true;
                }
                dr.note_rows(last_sub_rows, last_sub_emit, last_sub_p0);
                if (!ends && !probe_running) {
                    const double round_ms = std::chrono::duration<double, std::milli>(Clock::now() - round_t0).count();
                    const int round_steps = d2_have ? 1 : 0;
                    if (req_copy_hybrid && (!ran_tree || used_hybrid_copy)) {
                        hdec.use_copy = used_hybrid_copy;
                        hdec.window_rows = hybrid_total_rows;
                        hybrid_ctrl.observe(model.draft_policy(), hdec, std::max(0, n_emit - 1),
                                            used_hybrid_copy ? copy_prop.match_len : 0, round_ms,
                                            d2_have ? last_d2_ms : 0.0, round_steps);
                    } else if (!req_copy_hybrid && !ran_tree) {
                        model.draft_policy().observe(static_window, tested_t, std::max(0, n_emit - 1),
                                                     used_ce ? ce.match_len : 0, round_ms, round_steps);
                    }
                }
                script.commit(out.data(), n_emit);
                if (!refresh_script_bias(err)) { ok = false; break; }
                if (grammar.active() && !grammar.commit(out.data(), n_emit)) {
                    std::fprintf(stderr, "xestrata (%s): the grammar refused a token its mask allowed: the rest of this reply "
                                         "is not constrained\n", arch.c_str());
                    grammar.stop();
                    model.set_phase_grammar(false);
                    if (!model.set_allowed(nullptr, err)) { ok = false; break; }
                }
                live.push_back(next);
                pend.assign(out.begin(), out.begin() + n_emit);
                at = 0;
                next = pend[at++];
                continue;
            }
            if (spec) {
                const auto round_t0 = Clock::now();
                const int64_t p0 = model.pending_pos();
                const int32_t pending = next;
                int n_emit = 0, n_ext = 0, match_len = 0;
                const int wd = std::min(model.window_drafts(), std::max(0, opt.max_t - 1));
                const int room_rows = (int) std::min<int64_t>(max_new - produced,
                                                              opt.max_cells - (int64_t) live.size());
                strata::spec::CopyEditDrafter::Proposal ce;
                if (copy_edit_on && wd > 0 && room_rows > 1) {
                    ce = copy_edit.propose(wd, strata::spec::kWideCopyMaxTokens - 1);
                }
                strata::spec::SuffixDrafter::CopyProposal copy_prop;
                strata::spec::HybridDraftController::Decision hdec;
                bool used_hybrid_copy = false;
                if (sfx_active) {
                    if (req_copy_hybrid && wd > 0 && room_rows > 1) {
                        copy_prop = sfx.propose_copy(strata::spec::SuffixDrafter::kMaxCopyDrafts, copy64_buf.data());
                        strata::spec::SharedNgram8Cache::global().fallback_propose(
                            sfx.history(), strata::spec::SuffixDrafter::kMaxCopyDrafts, copy64_buf.data(), copy_prop.n,
                            copy_prop.match_len, copy_prop.contiguous);
                        if (hybrid_ctrl.paused()) hybrid_ctrl.record_shadow(copy64_buf.data(), copy_prop.n);
                        const bool ce_stronger =
                            !ce.tokens.empty() && (ce.is_edit || ce.match_len > copy_prop.match_len);
                        if (copy_prop.n > 0 && !ce_stronger) {
                            const std::vector<int32_t>& mtp_d = model.pending_drafts();
                            strata::spec::HybridDraftController::Request hreq;
                            hreq.neural_kind = model.drafts() > 0 ? strata::spec::DrafterKind::Mtp
                                                                  : strata::spec::DrafterKind::None;
                            hreq.neural_t = std::min(opt.max_t, (int) mtp_d.size() + 1);
                            hreq.copy_k = copy_prop.n;
                            hreq.copy_match = copy_prop.match_len;
                            hreq.copy_contiguous = copy_prop.contiguous;
                            hreq.max_verify_rows = std::min(strata::spec::SuffixDrafter::kMaxCopyRows, room_rows);
                            hreq.neural_already_ran = !mtp_d.empty();
                            hreq.is_greedy = model.sampler().greedy || model.sampler().temperature <= 0.0f;
                            hdec = hybrid_ctrl.decide(model.draft_policy(), hreq);
                            const bool agree_ok = mtp_d.empty() || copy64_buf[0] == mtp_d[0];
                            if (hdec.use_copy && agree_ok) {
                                used_hybrid_copy = true;
                                match_len = copy_prop.match_len;
                            } else {
                                hdec.use_copy = false;
                                hdec.skip_neural = false;
                            }
                        }
                    }
                    if (!used_hybrid_copy && opt.suffix_draft > 0) {
                        n_ext = sfx.propose(wd, ext.data());
                        match_len = sfx.last_match();
                    }
                    if (!used_hybrid_copy && n_ext == 0 && opt.lookup_chain > 0) {   // after the MTP's drafts, what followed them before
                        const std::vector<int32_t>& d = model.pending_drafts();
                        const int nd = std::min((int) d.size(), wd);
                        std::copy(d.begin(), d.begin() + nd, ext.begin());
                        const int k = sfx.propose_after(d.data(), nd, std::min(opt.lookup_chain, wd - nd), ext.data() + nd);
                        if (k > 0) {
                            n_ext = nd + k;
                            match_len = sfx.last_match();
                        }
                    }
                }
                if (!used_hybrid_copy && n_ext == 0 && ngram_on && wd > 0) {
                    const std::vector<int32_t>& d = model.pending_drafts();
                    const int nd = std::min((int) d.size(), wd);
                    const int room_ext = std::min(opt.ngram_chain, wd - nd);
                    if (room_ext > 0) {
                        if (nd > 0) std::copy(d.begin(), d.begin() + nd, ext.begin());
                        int nm = 0;
                        const int k = ngram_chain.propose_after(d.data(), nd, room_ext, ext.data() + nd, &nm);
                        if (k > 0) {
                            n_ext = nd + k;
                            match_len = nm;
                        }
                    }
                }
                bool used_ce = false;
                if (!used_hybrid_copy && !ce.tokens.empty() && (ce.is_edit || ce.match_len > match_len || n_ext == 0)) {
                    used_ce = true;
                    match_len = ce.match_len;
                }
                int wide_W = 0;
                if (used_hybrid_copy && !script.active() && !grammar.active() && hdec.window_rows > opt.max_t && room_rows > opt.max_t) {
                    wide_W = hdec.window_rows;
                } else if (used_ce && !script.active() && !grammar.active() && room_rows > opt.max_t) {
                    wide_W = ce.is_edit
                        ? wide_ctrl.choose_edit_width((int) ce.tokens.size(), ce.first_edit, copy_edit.edit_hit_rate(),
                                                      copy_edit.edit_last_hit(), room_rows)
                        : wide_ctrl.choose_copy_width((int) ce.tokens.size(), room_rows);
                }
                bool ran_wide = false;
                bool ran_tree = false;
                int drafted_rows = 0;
                if (wide_W > opt.max_t) {
                    const int32_t* wptr = used_hybrid_copy ? copy64_buf.data() : ce.tokens.data();
                    const int wlen = used_hybrid_copy ? copy_prop.n : (int) ce.tokens.size();
                    const int n_wide = std::min(wlen, wide_W - 1);
                    if (!model.spec_step_wide(wptr, n_wide, eos, max_new - produced, out.data(), n_emit,
                                              err, (used_hybrid_copy && hdec.skip_neural) || model.drafts() == 0)) {
                        ok = false;
                        break;
                    }
                    ran_wide = true;
                    drafted_rows = n_wide;
                } else {
                    const int32_t* ext_ptr = nullptr;
                    int ext_cnt = 0;
                    if (used_hybrid_copy) {
                        ext_cnt = std::min(copy_prop.n, std::min(wd, hdec.window_rows - 1));
                        ext_ptr = copy64_buf.data();
                    } else if (used_ce) {
                        ext_cnt = std::min((int) ce.tokens.size(), wd);
                        ext_ptr = ce.tokens.data();
                    } else if (n_ext > 0) {
                        ext_cnt = n_ext;
                        ext_ptr = ext.data();
                    }
                    if (model.sampler().greedy && !script.active() && !grammar.active() && !used_hybrid_copy &&
                        strata::spec::OmegaTreeBuilder::enabled() && model.tree_verify_supported() && room_rows > 1) {
                        const std::vector<int32_t>& mtp_d = model.pending_drafts();
                        const int32_t* prim = !mtp_d.empty() ? mtp_d.data() : ext_ptr;
                        const int n_prim = !mtp_d.empty() ? std::min((int) mtp_d.size(), wd) : ext_cnt;
                        const int32_t* alt = (!mtp_d.empty() && ext_cnt > 0) ? ext_ptr : nullptr;
                        const int n_alt = alt != nullptr ? ext_cnt : 0;
                        strata::spec::SpecTree tree;
                        omega.build(tree, next, prim, n_prim, nullptr, alt, n_alt,
                                    std::min(opt.max_t, wd + 1), room_rows - 1);
                        if (tree.has_branches()) {
                            strata::spec::SpecTree::WalkResult walk;
                            if (!model.spec_step_tree(tree, eos, max_new - produced, out.data(), n_emit, walk, err,
                                                      model.drafts() == 0)) {
                                ok = false;
                                break;
                            }
                            omega.observe_walk(walk, tree.n_nodes - tree.trunk_len);
                            ran_tree = true;
                            drafted_rows = tree.n_nodes - 1;
                        }
                    }
                    if (!ran_tree) {
                        const bool ext_only_step =
                            (used_hybrid_copy && hdec.skip_neural) || (model.drafts() == 0 && ext_cnt > 0);
                        if (!model.spec_step(eos, max_new - produced, out.data(), n_emit, nullptr, err, nullptr,
                                             ext_ptr, ext_cnt, match_len, ext_only_step)) {
                            ok = false;
                            break;
                        }
                        drafted_rows = ext_cnt;
                    }
                }
                const double pass_ms = std::chrono::duration<double, std::milli>(Clock::now() - round_t0).count();
                if (sfx_active) {
                    sfx.append(out.data(), (size_t) n_emit);
                    sfx.note_accepted(used_hybrid_copy ? std::max(0, n_emit - 1) : 0);
                }
                if (req_copy_hybrid && !used_hybrid_copy && hybrid_ctrl.paused()) {
                    hybrid_ctrl.check_shadow_resume(out.data(), n_emit);
                }
                if (req_copy_hybrid) {
                    hdec.use_copy = used_hybrid_copy;
                    hdec.window_rows = ran_wide ? (drafted_rows + 1) : std::min(opt.max_t, drafted_rows + 1);
                    hybrid_ctrl.observe(model.draft_policy(), hdec, std::max(0, n_emit - 1),
                                        used_hybrid_copy ? copy_prop.match_len : 0, pass_ms);
                }
                if (ngram_on) ngram_chain.ingest(out.data(), n_emit);
                if (copy_edit_on) {
                    copy_edit.append(out.data(), (size_t) n_emit);
                    if (used_ce) {
                        copy_edit.observe(std::max(0, n_emit - 1), drafted_rows, ce);
                        wide_ctrl.observe(ran_wide ? (drafted_rows + 1) : std::min(opt.max_t, drafted_rows + 1),
                                          std::max(0, n_emit - 1), drafted_rows, ce.is_edit, pass_ms);
                    } else {
                        wide_ctrl.note_non_copy();
                    }
                }
                if (strata::spec::OmegaTreeBuilder::enabled()) omega.observe_committed(out.data(), (size_t) n_emit);
                // T1-7: keep idle DFlash2/BDraft2 ring current during MTP rounds and re-probe on schedule.
                if (intra_hybrid_on && !ran_wide && n_emit <= dr.window) {
                    int32_t rows[strata::core::Dflash2Drafter::kMaxRows + 1];
                    rows[0] = pending;
                    for (int i = 1; i < n_emit && i <= strata::core::Dflash2Drafter::kMaxRows; ++i)
                        rows[i] = out[(size_t) i - 1];
                    const bool ends_mtp = produced + n_emit >= max_new ||
                                          std::find(eos.begin(), eos.end(), out[(size_t) n_emit - 1]) != eos.end();
                    if (!used_hybrid_copy && !used_ce) intra_switch.observe_mtp();
                    if (!ends_mtp && intra_switch.pick_df2()) {
                        const bool wide = dr.window >= strata::kernels::kWindowMaxT &&
                            (req_block == 1 || (req_block == 2 && block_policy.choose(0, 0, true) == strata::spec::DrafterPolicy::Df2));
                        d2_width = wide ? strata::kernels::kWindowMaxT : strata::kernels::kVerifyNarrowT;
                        if (!dr.is_block_drafter()) dr.df2.set_block_rows(d2_width);
                        dr.set_draft_sampling(model.sampler(), opt.coupled_draft && !grammar.active());
                        d2_started = Clock::now();
                        if (!dr.draft(model.tap_dev(), n_emit, p0, out[(size_t) n_emit - 1], d2, d2p, err)) {
                            ok = false;
                            break;
                        }
                        last_d2_ms = std::chrono::duration<double, std::milli>(Clock::now() - d2_started).count();
                        d2_have = true;
                        cur_df2 = true;
                    } else if (!dr.context(model.tap_dev(), n_emit, p0, err)) {
                        ok = false;
                        break;
                    }
                    dr.note_rows(rows, n_emit, p0);
                }
                script.commit(out.data(), n_emit);
                if (!refresh_script_bias(err)) { ok = false; break; }
                if (grammar.active() && !grammar.commit(out.data(), n_emit)) {
                    std::fprintf(stderr, "xestrata (%s): the grammar refused a token its mask allowed: the rest of this reply "
                                         "is not constrained\n", arch.c_str());
                    grammar.stop();
                    model.set_phase_grammar(false);
                    if (!model.set_allowed(nullptr, err)) { ok = false; break; }
                }
                live.push_back(next);
                pend.assign(out.begin(), out.begin() + n_emit);
                at = 0;
                next = pend[at++];
                continue;
            }
            if (!constrain(next)) {
                err = cerr;
                ok = false;
                break;
            }
            if (!model.forward(&next, 1, (int64_t) live.size(), out.data(), lrow.empty() ? nullptr : lrow.data(), err)) {
                ok = false;
                break;
            }
            live.push_back(next);
            next = out[0];
            if (!picked(next)) {
                err = cerr;
                ok = false;
                break;
            }
        }
        model.set_window_masks({});   // (it holds this request's locals)
        // --pipeline-windows 2: a guessed window ahead of the reply is given back before the state is used again
        if (ok && spec && !done_after_first && !model.spec_end(err)) ok = false;
        if (model.nonfinite_logits()) {
            if (!recover_nonfinite(true, err)) {
                std::printf("FATAL expert L1 repair failed: %s\n", err.c_str());
                std::fflush(stdout);
                return 1;
            }
            finish = "nonfinite";
            ok = true;
        }
        if (!ok) {
            model.cancel_frozen_states();
            live.clear();
            checks.clear();
            std::printf("ERR %s\n", err.c_str());
            std::fflush(stdout);
            continue;
        }
        const Clock::time_point t2 = Clock::now();
        const double prompt_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        const double decode_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
        strata::program::print_done({(int64_t) produced, (int64_t) n, prompt_ms, decode_ms, finish,
                                     (int64_t) (model.spec_accepted() - acc0), (int64_t) (model.spec_drafted() - off0),
                                     (int64_t) resume, (int64_t) (model.hits() - hits0),
                                     (int64_t) (model.hits() + model.misses() - look0),
                                     (int64_t) (model.ram_reads() - ram0), (int64_t) (model.file_reads() - files0),
                                     (double) (model.file_read_bytes() - file_bytes0) / 1e6, (int64_t) (n_end - resume),
                                     (int64_t) (model.offloaded() - offload0), ""});
        std::fflush(stdout);
        if (sfx_active && std::strcmp(finish, "cancel") != 0 && strata::spec::SharedNgram8Cache::enabled() &&
            sfx.size() > (size_t) strata::spec::SharedNgram8Cache::kOrder) {
            strata::spec::SharedNgram8Cache::global().ingest(sfx.history().data(), sfx.history().size());
        }
        if (req_df2 && !dr.is_block_drafter() && strata::env_auto("DF2_BLOCK_LOG") == 1)
            std::fprintf(stderr, "xestrata dflash2: block rounds 8=%lld 16=%lld static=%d\n",
                         (long long) (dr.df2.rounds_short - df2_short0), (long long) (dr.df2.rounds_wide - df2_wide0),
                         (int) req_static);
        if (req_probe == -1 && decode_ms > 0.0) {   // the warm-up: the counted runs about a second of decode each
            const int nt = strata::spec::probe_run_tokens(1000.0 * (double) produced / decode_ms);
            for (std::string& pl : probe_lines) pl = strata::spec::probe_line_tokens(pl, nt);
        } else if (req_probe >= 0) {   // a counted run; a round that settles it, or past the budget, ends it
            probe_runs.push_back({req_probe, (int64_t) produced, decode_ms, (int64_t) (model.spec_drafted() - off0),
                                  (int64_t) (model.spec_accepted() - acc0)});
            const bool round = probe_runs.size() % probe_arms.size() == 0;
            if (round && (strata::spec::DraftProbe::settled(probe_arms, probe_runs) ||
                          std::chrono::duration<double>(Clock::now() - probe_t0).count() > strata::spec::probe_budget_s()))
                probe_lines.clear();
        }
        else if (dr.loaded && req_kind != 0 && req_probe == -2 && !req_off)   // both kept: what this request taught
            drafter_policy.observe(req_kind, (int64_t) ids.size(), req_df2 ? strata::spec::DrafterPolicy::Df2
                                                                           : strata::spec::DrafterPolicy::Mtp,
                                   (int64_t) produced, decode_ms);
        if (strata::spec::HybridDraftController::enabled() && req_kind != 0 && req_probe == -2 && !req_off &&
            model.window_drafts() > 0 && decode_ms > 0.0)
            copy_hybrid_policy.observe(req_kind, (int64_t) ids.size(),
                                       req_copy_hybrid ? strata::spec::DrafterPolicy::Second
                                                       : strata::spec::DrafterPolicy::First,
                                       (int64_t) produced, decode_ms);
        if (const std::string m = dcosts.request_end(); !m.empty()) std::fprintf(stderr, "xestrata (%s): %s\n", arch.c_str(), m.c_str());
        if (admit_slot >= 0) {   // --batch: BADM <slot> <1 = it goes on in the batch windows | 0 = done>
            bool cont = produced == 1 && admit_max_new > 1 && std::strcmp(finish, "length") == 0 &&
                        (int64_t) live.size() == n;
            const auto tc0 = Clock::now();
            if (cont) park_slot(admit_slot);   // the conversation the slot holds, before this one overwrites it
            // --batch-mtp: the MTP layer's cell at n too, where the request's first draft came from (spec_start)
            const bool first_draft = spec && model.batch_drafts() && !model.pending_drafts().empty();
            // the slot's own logit bias before its session moves in: its batch rows read it, as this request's did
            if (cont && !model.set_slot_logit_bias(admit_slot, bias, err)) {
                std::fprintf(stderr, "xestrata (%s): batch slot %d: the logit_bias: %s\n", arch.c_str(), admit_slot,
                             err.c_str());
                err.clear();
                cont = false;
            }
            if (cont && !model.copy_session(-1, admit_slot, first_draft ? n + 1 : n, false, err)) {
                std::fprintf(stderr, "xestrata (%s): batch admission failed: %s\n", arch.c_str(), err.c_str());
                err.clear();
                bs[(size_t) admit_slot].held = false;   // its state may be half written
                cont = false;
            }
            if (cont) {
                BSlot& sl = bs[(size_t) admit_slot];
                sl = BSlot{};
                sl.disk_origin = live_origin;
                sl.active = true;
                sl.x = next;
                sl.d = first_draft ? model.pending_drafts()[0] : -1;
                sl.p = n;
                sl.produced = 1;
                sl.max_new = admit_max_new;
                sl.sp = sp;
                sl.t0 = Clock::now();
                sl.ids = live;
                // its own penalties in the slot's windows (set_slot_history before each window): the reply tail from
                // where the reply began, and pen_from when this leg continues an earlier one
                sl.pen_n = penalties ? std::min(sp.penalty_last_n, strata::kernels::kPenaltyWindowCap) : 0;
                sl.reply0 = (int64_t) strata::kernels::penalty_window_from(live.size() > 0 ? live.size() - 1 : 0,
                                                                           pen_prompt);
                if (req_pen_from >= 0 && !pen_prompt) sl.reply0 = std::min<int64_t>(sl.reply0, req_pen_from);
                // the checkpoint at the prompt's turn (the next turn of the conversation goes on from it)
                const Checkpoint* best = nullptr;
                for (const Checkpoint& c : checks)
                    if (c.len < n && (best == nullptr || c.len > best->len)) best = &c;
                if (best != nullptr) sl.checks.push_back(*best);
                std::fprintf(stderr, "xestrata (%s): batch slot %d takes %lld tokens (copied in %.1f ms)\n", arch.c_str(),
                             admit_slot, (long long) n,
                             std::chrono::duration<double, std::milli>(Clock::now() - tc0).count());
            }
            std::printf("BADM %d %d\n", admit_slot, cont ? 1 : 0);
            std::fflush(stdout);
        }
    }
    // --conversation-save: the parked conversations, the least recently used first, and the live one, for the next
    // start; drain the background writer before exiting
    if (folder.on()) {
        while (!cache.parked.empty()) {
            auto ev = cache.take_parked_back();
            to_folder(std::move(ev.ids), std::move(ev.snap), std::move(ev.checks), "at the end", /*flush_if_full=*/true);
        }
        for (size_t b = 0; b < bs.size(); ++b) {   // the slots' conversations as well
            strata::core::PlainModel::Snapshot snap;
            std::string serr;
            if ((bs[b].held || bs[b].active) && model.save_slot((int) b, (int64_t) bs[b].ids.size(), snap, serr)) {
                std::vector<int32_t> fids = bs[b].ids;
                std::vector<Checkpoint> fcks = bs[b].checks;
                to_folder(std::move(fids), std::move(snap), std::move(fcks), "at the end", /*flush_if_full=*/true);
            }
        }
        live_to_folder("at the end", /*flush_if_full=*/true);
        folder.flush();
    }
    if (const std::string ca = model.idle_arena_report(); !ca.empty())
        std::fprintf(stderr, "xestrata (%s): %s\n", arch.c_str(), ca.c_str());
    if (!profile_save.empty() && !model.save_profile(profile_save, err)) {
        std::fprintf(stderr, "xestrata (%s): %s\n", arch.c_str(), err.c_str());
        return 1;
    }
    return 0;
}

static void plain_usage(const std::string& arch) {
    std::fprintf(stderr,
                 "xestrata-engine --native GGUF --tokens \"1,2,3\" [options]   (%s: the models other than Qwen3.8-Flash-Next)\n"
                 "\n"
                 "  --native PATH        the model's GGUF (its first shard)\n"
                 "  --tokens LIST        the prompt as comma-separated token ids\n"
                 "  --tokens-file PATH   pretokenized prompt, commas or whitespace (alternative to --tokens)\n"
                 "  --max-new N          tokens to generate (default 16)\n"
                 "  --max-context N      the K/V cache's cells (default 4096; raised to the prompt and --max-new)\n"
                 "  --greedy             the most likely token (the default)\n"
                 "  --seed N             sample, from this seed (with --temperature, --top-k, --top-p)\n"
                 "  --temperature F      sampling temperature (default 1.0)\n"
                 "  --top-k N            sample from the N most likely (default 20)\n"
                 "  --top-p F            sample from the smallest set of this probability (default 0.95)\n"
                 "  --stop-eos           stop at an end-of-generation token\n"
                 "  --eos-ids LIST       those tokens (default the GGUF's end-of-sequence and end-of-turn tokens;\n"
                 "                       implies --stop-eos)\n"
                 "  --pool-workers N     the CPU's expert threads (default every physical core but one)\n"
                 "  --expert-profile PATH        fill the VRAM tier from this profile at load\n"
                 "  --expert-profile-save PATH   write what this run learned as a profile\n"
                 "  --expert-profile-save-every MIN   with --serve: also every MIN minutes between requests (default\n"
                 "                       10; 0: at QUIT only)\n"
                 "  --adapt-every N      windows between the tier's adaptive rounds (default 4; 0 off)\n"
                 "  --adapt-swaps N      the most experts one round moves into the VRAM tier (default 96)\n"
                 "  --adapt-mib-per-token N   and at most N MiB of them for each token read since the last round\n"
                 "                       (default 48; 0: no such bound)\n"
                 "  --adapt-decay F      the routing counts are multiplied by F after each round (default 0.7)\n"
                 "  --adapt-async 0|1    1 (the default): a round's copies run beside the next windows; 0: the round\n"
                 "                       waits for them (the blocking tier)\n"
                 "  --adapt-min-gain F   an expert moves in only when its decayed count is F over the one it\n"
                 "                       evicts (default 1.5)\n"
                 "  --expert-cache N|auto   the VRAM tier's most expert slots, over all the layers (default auto)\n"
                 "  --vram-free-mib N    size the VRAM tier from at most N MiB free\n"
                 "  --vram-reserve-mib N leave N MiB (also accepts G/GiB suffix) of VRAM free beside the tier (default a 32nd of the memory)\n"
                 "  --vram-reserve-gib F / --vram-reserve-later-mib N  the same in GiB, or on a layer split's later GPUs\n"
                 "  --vram-elastic       --serve, one GPU (#533): the tier in segments (--vram-segment-mib, default 512)\n"
                 "                       that the VRAM command gives back and maps again between requests\n"
                 "  --mmap-experts       read the experts from the GGUF through mmap instead of pinned RAM\n"
                 "  --shared-expert-arena FILE  share the experts' RAM with the other engines that name it (Linux)\n"
                 "  --resident-experts   read them in place, and copy those no VRAM tier holds into RAM as far as it\n"
                 "                       allows (the profile's order); --resident-budget-gib N: at most N GiB of them;\n"
                 "                       --resident-cpu-experts: the copy in ordinary RAM, not page-locked\n"
                 "  --no-pcie-split      the CPU computes every expert the VRAM tier misses\n"
                 "  --pcie-frac F        that share of the missed experts over PCIe, not the measured split (0 .. 1)\n"
                 "  --kv i6r|k5v4|i4r    the attention layers' K/V cache: rotated midrise 6-bit, k5v4 (asymmetric\n"
                 "                       K 5-bit + V 4-bit with g=32 hierarchical scales and Adaptive 2-Mode\n"
                 "                       MidRise/Gauss codebook, 4.75 bpw, 304 B/head at 256), or rotated midrise\n"
                 "                       4-bit (196/132 B/head at 256, 100/68 at 128), all with signed Hadamard\n"
                 "                       rotation and MSE clipping.  Not given: i6r where the model takes it\n"
                 "                       (head_dim 128/256, no sliding window, not MLA/ERNIE/Inkling), i4r on\n"
                 "                       tight VRAM; else FP16, or the first of int8, tcq5, tcq4 whose blocks the\n"
                 "                       GPU holds\n"
                 "  --kv fp16|int8       FP16, or int8 codes with a scale per 64 values (half the VRAM; the answers\n"
                 "                       differ slightly; not GLM-5.3-Flash)\n"
                 "  --kv q4_0|k8v4|tcq4|tcq5  rotated low-bit K/V: Q4_0 (144 B/head at 256), INT8 K + Q4_0 V,\n"
                 "                       trellis-coded 4/5-bit (132/164 B at 256).  Heads of 256 only\n"
                 "  --prefill-cpu-share S  the CPU pool's share of the prompt's experts the VRAM tier misses (0-1;\n"
                 "                       auto = from the times measured at load, the default; 0: all on the GPU)\n"
                 "  --prompt-chunk N     the prompt's most tokens a chunk through the batched products (default:\n"
                 "                       4096, or up to 32768 where the VRAM tier lends it; 0: the prompt in windows)\n"
                 "  --max-t N            the decode window's most tokens (default 8; 16 with --wide-window on)\n"
                 "  --wide-window auto|off|on  windows of up to 16 rows: auto (default) where a drafter of the run takes\n"
                 "                       them, off never, on always (XESTRATA_WIDE_WINDOW)\n"
                 "  --spec N             speculative decoding with the model's MTP layer: windows of up to N tokens,\n"
                 "                       the last one and N - 1 drafts (default 3; 0: off; --serve's sampled requests\n"
                 "                       too, the CLI's greedy runs)\n"
                 "  --coupled-draft, --no-coupled-draft  sample the MTP drafts with the request's chain (default: on for\n"
                 "                       temperature sampling; XESTRATA_SPEC_COUPLED=0 or --no-coupled-draft turns off)\n"
                 "  --kv-ram on|off      GLM-5.3-Flash: the DSA layers' latent cells in RAM, their VRAM to the experts (on)\n"
                 "  --kv-resident N|auto|off  stream the attention layers' K/V: the last N cells a layer in VRAM, the\n"
                 "                       rest in RAM (the decode reads it over PCIe). auto (default): from 64K up when\n"
                 "                       the RAM holds the experts beside the KV; off: every cell in VRAM. Not GLM's DSA\n"
                 "                       (--kv-ram), the sliding-window layers, --batch or an encoder (XESTRATA_KV_RESIDENT)\n"
                 "  --spec-window all|auto|min-p  how many drafts a window checks: all (default); auto while each is\n"
                 "                       expected to raise the tokens per ms at the measured window costs; or while\n"
                 "                       each is at least --spec-min-p P likely under the MTP layer\n"
                 "  --draft-vocab PATH   the drafts over this token subset (int32 ids, data/draft_vocab*.bin)\n"
                 "  --draft mtp|dflash2|auto|off  which drafter proposes (default mtp; the model's MTP layer).  dflash2:\n"
                 "                       the model's DFlash2 pack (--draft-model; GLM-5.3-Flash, Qwen3.6-35B-A3B);\n"
                 "                       auto: --serve measures the MTP, DFlash2 and none at its start and keeps the\n"
                 "                       fastest; without --serve the MTP\n"
                 "  --draft-model FILE   the model's DFlash2 pack, or its YASAKANI block drafter .yskn\n"
                 "                       XESTRATA_BDRAFT_SHEAD=auto|off|on selects its output head (default auto)\n"
                 "  --qsa-indexer PATH   external QSA indexer weights (QSAW v1 or qsa-indexers.safetensors)\n"
                 "  --qsa on|off         initial runtime QSA sparse attention state (default on for qwen35/sensenova_loop)\n"
                 "  --loop-ckpt PATH     Looped-Qwen3.8-27B adapter checkpoint (.safetensors; sibling .json read beside it)\n"
                 "  --loop-passes N      Looped-Qwen3.8-27B pass count (1 = exact identity, 2 or 3; default 3 with --loop-ckpt)\n"
                 "  --mtp-safetensors PATH  external BF16 1-layer MTP weights (model-mtp.safetensors)\n"
                 "  --suffix-draft N     --serve: drafts from an earlier repeat of the context's last N+ tokens, a window\n"
                 "                       of them where they go past the MTP's (also without an MTP layer; default 0 = off)\n"
                 "  --lookup-chain K     --serve: after the MTP's drafts, up to K lookup drafts that continue them\n"
                 "  --lookup-chain-min M  the shortest match --lookup-chain extends on (default 3)\n"
                 "  --ngram-chain N      after MTP/drafter proposals, chain up to N prompt/output n-gram tokens (0 = off)\n"
                 "  --window-hashes PATH per verify window, a line with its index, position, size, a 64-bit hash of\n"
                 "                       its final normed rows and its argmaxes: two builds that do the same\n"
                 "                       arithmetic write the same file (use with --spec-follow, --adapt-every 0)\n"
                 "  --draft-costs FILE   --serve: the window costs a table built on this machine from its requests,\n"
                 "                       then fixed (the same request, the same windows on every start); off: live\n"
                 "  --draft-costs-key TEXT  more of what the table is valid for (the server's)\n"
                 "  --rope-scaling none|linear|yarn, --rope-scale F, --yarn-orig-ctx N   context extension\n"
                 "  --rope-freq-base F, --rope-freq-scale F   the rotation's base and frequency scale\n"
                 "  --yarn-ext-factor F --yarn-attn-factor F --yarn-beta-fast F --yarn-beta-slow F  YaRN's knobs\n"
                 "  --dump-logits PATH   each generated token's logits, FP32 rows\n"
                 "  --dump-routing PATH  the routed experts of every token and MoE layer (tools/make_profile.py)\n"
                 "  --spec-follow PATH   benchmarks: emit this continuation (token ids) instead of the picks and\n"
                 "                       accept the drafts that match it, so settings compare on the same text\n"
                 "  --serve              stay resident and take requests on stdin (server.py's protocol)\n"
                 "  --spill-scan         inspect compiled GPU kernels through the installed driver and report register\n"
                 "                       spill bytes in descending order (also XESTRATA_SPILL_SCAN=1)\n"
                 "  --spill-budget N     fail --spill-scan if any kernel exceeds N spill bytes (also XESTRATA_SPILL_BUDGET)\n"
                 "  --clear-hang         clear saved GPU hang marker file(s) before opening the GPU\n"
                 "  --control-vector-scaled FILE:SCALE[,...]  a control vector GGUF on the residual stream (llama.cpp's\n"
                 "                       format; --control-vector FILE = scale 1).  --serve: requests switch it (cvec=0|1)\n"
                 "  --control-vector-layer-range A B  the layers it follows (inclusive; default 1 .. the last)\n"
                 "  --cvec-mode add|project|block-project  h += s v (default), h -= s (h.v) v on the residual, or\n"
                 "                       b -= s (b.v) v on each block output (attn/GDN and FFN/MoE) before residual add\n"
                 "  --cvec-dir per-layer|single:L  each layer's own direction (default) or layer L's everywhere (project/block-project)\n"
                 "  --moe-top-k K        routed experts a token takes in the windows (decode, verify, MTP; 0: the model's\n"
                 "                       own, at most that; also XESTRATA_MOE_TOPK)\n"
                 "  --moe-top-k-prefill K  in the prompt's chunks (default --moe-top-k's; a prompt read through the\n"
                 "                       windows takes theirs; also XESTRATA_MOE_TOPK_PREFILL)\n"
                 "  --moe-top-k-core K   a looped model's core layers in the prompt (default --moe-top-k-prefill's;\n"
                 "                       also XESTRATA_MOE_TOPK_CORE)\n"
                 "  --moe-ced-theta T    CED-MoE prefix-relative threshold in [0, 0.99) for dynamic decode deferral\n"
                 "                       (0: off; also XESTRATA_MOE_CED_THETA)\n"
                 "  --moe-ced-native-k N  CED-MoE native top-N normalization count before non-renormalized truncation\n"
                 "                       (0: off or model's own when --moe-ced-theta > 0; also XESTRATA_MOE_CED_NATIVE_K)\n"
                 "  --llkv-path PATH     Coda-preserving 24/48L or 36/48L LLKV+QSA projector (`LLK1` binary; looped models;\n"
                 "                       also XESTRATA_LLKV_PATH)\n"
                 "  --llkv-min-tokens N  minimum intermediate prefill chunk tokens for LLKV (default 256, >= 64;\n"
                 "                       also XESTRATA_LLKV_MIN_TOKENS)\n"
                 "  --kv-grow, --no-kv-grow  --serve, one GPU: the K/V takes VRAM only for the cells the requests reach,\n"
                 "                       the expert tier giving it up and taking it back (default: on where the GPU's\n"
                 "                       virtual memory pages are 2 MiB or more)\n"
                 "  --batch N, --slots N --serve: decode up to N conversations together, a row each in a window\n"
                 "                       (docs/BATCHING.md; at most --max-t, as many as half the free VRAM holds)\n"
                 "  --remote-device D[,D2..]|auto  helper GPU(s) (engine numbers, PCI addresses, or auto) dedicated to a\n"
                 "                       secondary expert tier (auto-fits free VRAM unless --expert-cache-deviceN sets N)\n"
                 "  --expert-cache-device1 N (2, 3)  N more experts on a helper GPU (the first ones no stage runs on),\n"
                 "                       which computes the rows routed to them instead of the CPU\n"
                 "  --expert-cache-remote-placement stripe|layer  the helpers' experts dealt out in turn (default), or\n"
                 "                       each layer's to one helper\n"
                 "  --pipeline-windows N  with a layer split: 1 (the default there), the windows a prompt is read\n"
                 "                       through pipelined over the stages; 2 (two stages, the MTP layer) the decode\n"
                 "                       too, the first stage on a guess of the next window; 0 serial\n"
                 "  --batch-groups G|auto  with a layer split: the --batch slots in G groups pipelined through the\n"
                 "                       stages, each on another group at once (auto, the default there: the most\n"
                 "                       groups, one a GPU at most, that divide the slots)\n"
                 "  --batch-mtp, --no-batch-mtp  with the MTP layer, each slot also checks the layer's draft in a\n"
                 "                       window where it has room, two tokens when it holds (default on)\n"
                 "  --prompt-cache N     --serve, a model with a recurrent state: keep N checkpoints of a conversation\n"
                 "                       mid-prompt, where a next request may take it up (default 6; 0 = off)\n"
                 "  --prompt-cache-every N  --serve: also a checkpoint every N fresh prompt tokens (default 16384; 0 = off)\n"
                 "  --reply-checkpoint-every N  --serve: a checkpoint every N tokens of a reply, the newest kept (default\n"
                 "                       512; 0 = off): a request that leaves the reply near its end reads that much again\n"
                 "  --prompt-cache-root N  --serve: a checkpoint at the end of a system prompt of N tokens or more, read\n"
                 "                       from token 0 (default 2048; 0 = off)\n"
                 "  --turn-token ID      --serve: the token a turn starts with (default <|im_start|>, else <|start|>)\n"
                 "  --tail-role-token ID --serve: a turn of this role right before the last turn is left out of the\n"
                 "                       checkpoint (a trailing effort turn; default -1 = off)\n"
                 "  --prompt-cache-tail  --serve: one more checkpoint at the last chunk boundary short of the end\n"
                 "  --prompt-cache-spread  --serve: keep the checkpoints spread back from the conversation's end\n"
                 "  --conversation-cache-min-tokens N  --serve: park only conversations of at least N tokens\n"
                 "  --conversation-cache-park-gain N  --serve: park only N tokens past the copy it would supersede\n"
                 "  --short-read N       --serve: read up to N fresh tokens through the decode windows (default --max-t)\n"
                 "  --session-save-reclaim  --serve: a SAVE short of RAM lets the parked conversations go\n"
                 "  --conversation-save DIR  --serve: also keep the conversations the RAM cache lets go, and those\n"
                 "                       held at the end, in DIR (default off; needs the conversation cache)\n"
                 "  --conversation-save-mib N  --serve: at most N MiB of files in DIR, oldest deleted first\n"
                 "                       (default 32768)\n"
                 "  --conversation-save-hours N  --serve: delete a file N hours after its last use (default 48)\n"
                 "  --conversation-save-checkpoints N  --serve: a file's checkpoints: the system prompt's, then the longest\n"
                 "                       (default 2)\n"
                 "  --conversation-save-compress  --serve: compress the files' floating-point parts (c-blosc2 ZSTD;\n"
                 "                       only in a build that found libblosc2)\n"
                 "  --conversation-save-queue-mib N  --serve: RAM budget in MiB for the background disk writer queue\n"
                 "                       (default 4096; 0 = write synchronously on the serve thread)\n"
                 "  --conversation-save-min-tokens N  --serve: only persist conversations at least N tokens long\n"
                 "                       (default 0 = no floor)\n"
                 "  --session-min-free-mib N  --serve: disk space a saved conversation must leave free (default 4096;\n"
                 "                       0 = no check)\n"
                 "  --ram-reserve-mib N  leave N MiB of RAM free for other programs (setup's --ram-reserve-gib): the\n"
                 "                       experts' RAM copy keeps at least it beside it, and it is the least\n"
                 "                       --conversation-cache-min-free-mib (also XESTRATA_RAM_RESERVE_MIB; 0 = none)\n"
                 "  --vision             --serve takes pictures too (GENI; qwen35, qwen35moe and sensenova_loop, the rows from xestrata-vision)\n"
                 "  --vision-mmproj FILE stage mmproj in host RAM for in-engine Dynamic Vision Loan (0 idle VRAM)\n"
                 "  --vision-max-tokens N  max image tokens per picture for Dynamic Vision Loan (0: unlimited)\n"
                 "  --vision-min-tokens N  min image tokens per picture for Dynamic Vision Loan\n"
                 "  --gpu PCI            the GPU (its PCI address)\n"
                 "  --device cpu|gpu     where the forward runs (default gpu; the dense Qwen3.5 models, qwen35, run on\n"
                 "                       the CPU as well, and take it when no GPU is there)\n"
                 "  --cpu-threads N      --device cpu: forward threads (default: physical cores, subject to the CPU quota)\n"
                 "  --gpu-layers N       dense models: the first N blocks and the head on the GPU, the rest on the CPU\n"
                 "  --layer-split K[,K2..]|auto  the blocks across the GPUs: the first runs the blocks before K, the\n"
                 "                       next those from K on, ..; auto: in proportion to each GPU's free memory, and\n"
                 "                       with --expert-profile the second GPU a stage or a helper expert cache or none\n"
                 "                       (the faster predicted decode window; docs/MULTIGPU.md)\n"
                 "  --split-device D[,D2..]  the later GPUs (engine numbers or PCI addresses; default the other cards)\n"
                 "  --split-roles any|helper  --layer-split auto: the second GPU a stage or a helper cache (any), or\n"
                 "                       only a helper cache or none (helper)\n"
                 "  --split-skip-if-fits  --layer-split auto: the first GPU alone when it holds every profiled expert\n",
                 arch.c_str());
}

int plain_main(int argc, char** argv) {
    uint64_t topo_gen = 1;
    {
        std::string tg_err;
        if (!strata::program::parse_topo_gen_env(topo_gen, tg_err)) {
            std::fprintf(stderr, "xestrata: %s\n", tg_err.c_str());
            return 2;
        }
    }
    std::string gguf;
    for (int i = 1; i + 1 < argc; ++i)
        if (std::strcmp(argv[i], "--native") == 0) gguf = argv[i + 1];
    if (gguf.empty()) return -1;
    std::string arch;
    try {   // before any option is parsed: a refused file says why, whatever the options
        arch = architecture(gguf);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "xestrata: %s\n", e.what());
        return 2;
    }
    if (arch.empty() || arch == "qwen4exp") return -1;

    strata::core::PlainOptions opt;
    opt.kv_prefer_rot = true;   // LLM CLI/server default: i6r (i4r on tight VRAM) where supported; --kv overrides
    if (arch == "inkling2_loop") { opt.spec = 0; opt.draft = "off"; }
    if (arch == "nemotron_h_moe" || arch == "nemotron_h") { opt.spec = 0; opt.draft = "off"; opt.max_t = 1; }
    opt.coupled_draft = strata::core::coupled_draft_default();   // ON for temperature sampling; SPEC_COUPLED=0 off
    // XESTRATA_BATCH_MTP: auto (the default) keeps the option (on by default where the slots allow it); 0 and 1 turn
    // it off and on, as --no-batch-mtp / --batch-mtp do.
    switch (strata::core::pick_from_env("BATCH_MTP")) {
        case strata::core::Pick::On: opt.batch_mtp = true; break;
        case strata::core::Pick::Off: opt.batch_mtp = false; break;
        case strata::core::Pick::Auto: break;
    }
    opt.gguf = gguf;
    std::vector<int32_t> prompt;
    int64_t n_new = 16;
    strata::kernels::SamplerParams sp;   // greedy unless --seed
    strata::program::PhaseSampling cli_ps;
    int cli_no_repeat_ngram = 0;
    float cli_wss_scale = 0.0f;
    uint64_t cli_wss_seed = 0;
    float cli_flex_lambda = 0.0f;
    float cli_flex_alpha = 0.01f;
    int cli_flex_max_tokens = 0;
    bool cli_flex_given = false;
    sp.greedy = true;
    bool stop_eos = false, serve = false, device_given = false, max_t_given = false;
    bool print_info = false, verify_hash = false, selfcheck = false;
    bool spill_scan = false, spill_all = false;
    int64_t spill_budget = -1;
    std::vector<int32_t> eos;
    std::string dump_path, profile_save;
    std::vector<int32_t> follow;   // --spec-follow: the continuation emitted instead of the picks (benchmarks)
    ConversationCache cache;       // --serve: --conversation-cache-mib and its slots
    ConversationFolder folder;     // --serve: --conversation-save and its limits
    ControlVectors cvecs;          // --control-vector*
    std::string pool_cores, aux_cpus;   // --pool-cores, --aux-cpus (else STRATA_POOL_CORES, STRATA_AUX_CPUS)
    int64_t memory_limit_mib = -1;      // --memory-limit-mib (else STRATA_MEMORY_LIMIT_MIB)
    double save_min = 10.0;   // --expert-profile-save-every (serve)
    // the options Qwen3.8-Flash-Next's engine takes with the same meaning, parsed by the same code
    const std::string who = "xestrata (" + arch + ")";
    strata::program::SharedOptionFields shared;
    shared.who = who.c_str();
    shared.adapt_every = &opt.adapt_every;
    shared.adapt_every_given = &opt.adapt_every_given;
    shared.adapt_swaps = &opt.adapt_swaps;
    shared.adapt_min_gain = &opt.adapt_min_gain;
    shared.adapt_decay = &opt.adapt_decay;
    shared.expert_profile = &opt.profile;
    shared.expert_profile_save = &profile_save;
    shared.expert_profile_save_min = &save_min;
    shared.max_context = &opt.max_cells;
    shared.max_new = &n_new;
    shared.temperature = &sp.temperature;
    shared.top_k = &sp.top_k;
    shared.top_p = &sp.top_p;
    shared.seed = &sp.seed;
    shared.greedy = &sp.greedy;
    shared.think_temperature = &cli_ps.think_temperature;
    shared.tool_temperature = &cli_ps.tool_temperature;
    shared.phase_think_ids = &cli_ps.phase_think_ids;
    shared.phase_ans_ids = &cli_ps.phase_ans_ids;
    shared.phase_tool_ids = &cli_ps.phase_tool_ids;
    shared.phase_end_ids = &cli_ps.phase_end_ids;
    shared.edt = &sp.edt;
    shared.edt_min = &sp.edt_min;
    shared.edt_max = &sp.edt_max;
    shared.edt_kref = &sp.edt_kref;
    shared.wss_scale = &cli_wss_scale;
    shared.wss_seed = &cli_wss_seed;
    shared.flex_lambda = &cli_flex_lambda;
    shared.flex_alpha = &cli_flex_alpha;
    shared.flex_max_tokens = &cli_flex_max_tokens;
    shared.flex_cli_given = &cli_flex_given;
    shared.spec = &opt.spec;
    shared.spec_auto = &opt.spec_auto;
    shared.spec_auto_default = 3;
    shared.spec_window = &opt.spec_window;
    shared.spec_window_all = true;
    shared.spec_min_p = &opt.spec_min_p;
    shared.window_hashes = &opt.window_hashes;
    shared.draft_costs = &opt.draft_costs;
    shared.draft_costs_key = &opt.draft_costs_key;
    shared.mmap_experts = &opt.mmap_experts;
    shared.stream_experts = &opt.stream_experts;
    shared.vram_free_mib = &opt.vram_free_mib;
    shared.vram_elastic = &opt.vram_elastic;
    shared.vram_segment_mib = &opt.vram_segment_mib;
    shared.pool_workers = &opt.pool_workers;
    shared.prefill_cpu_share = true;
    shared.rope_scaling = &opt.rope_scaling;
    shared.rope_scale = &opt.rope_scale;
    shared.rope_freq_base = &opt.rope_freq_base;
    shared.rope_freq_scale = &opt.rope_freq_scale;
    shared.yarn_orig_ctx = &opt.yarn_orig_ctx;
    // the rest of the common options (the ranges are plain's own; the conversation group's values are
    // parsed into these and converted to plain's units below)
    int64_t conv_mib = 0, conv_min_free = 0, conv_min_tokens = 0, conv_park_gain = 0, conv_save_mib = 0,
            conv_hours = 0, conv_save_queue_mib = 4096, conv_save_min_tokens = 0, conv_session_min_free = 0,
            conv_memory_limit = 0, conv_ram_reserve = 0;
    int conv_slots = 0, conv_checkpoints = 0;
    const std::string pool_tasks_msg = who + ": --pool-tasks takes 0..4096";
    shared.serve = &serve;
    shared.vision = &opt.vision;
    shared.vision_mmproj = &opt.vision_path;
    shared.vision_max_tokens = &opt.vision_max_tokens;
    shared.vision_min_tokens = &opt.vision_min_tokens;
    shared.stop_eos = &stop_eos;
    shared.session_save_reclaim = &cache.save_reclaim;
    shared.prompt_cache_tail = &cache.tail;
    shared.prompt_cache_spread = &cache.spread;
    shared.conversation_save_compress = &folder.compress;
    shared.pool_host_works = &opt.pool_host_works;
    shared.batch_mtp_bool = &opt.batch_mtp;
    shared.adapt_async_bool = &opt.adapt_async;
    shared.coupled_draft = &opt.coupled_draft;
    shared.kv_grow = &opt.kv_grow;
    shared.kv_vram = &opt.kv_vram;
    std::string prefix_cache_dir;
    shared.prefix_cache = &prefix_cache_dir;
    std::string conversation_save_dir;   // folder.dir is a filesystem::path: assigned after the parse
    shared.conversation_save = &conversation_save_dir;
    shared.dump_logits = &dump_path;
    shared.dump_routing = &opt.dump_routing;
    shared.pool_cores = &pool_cores;
    shared.shared_expert_arena = &opt.shared_arena;
    shared.expert_cache_remote_placement = &opt.expert_cache_remote_placement;
    shared.remote_device = &opt.remote_device;
    shared.gpu_consume = true;
    shared.cvec_files = &cvecs.files;
    shared.cvec_first = &cvecs.first;
    shared.cvec_last = &cvecs.last;
    shared.cvec_mode = &cvecs.mode;
    shared.cvec_single = &cvecs.single;
    shared.moe_top_k = &opt.moe_top_k;
    shared.moe_top_k_prefill = &opt.moe_top_k_prefill;
    shared.moe_top_k_core = &opt.moe_top_k_core;
    shared.moe_ced_theta = &opt.moe_ced_theta;
    shared.moe_ced_native_k = &opt.moe_ced_native_k;
    shared.llkv_path = &opt.llkv_path;
    shared.llkv_min_tokens = &opt.llkv_min_tokens;
    shared.prompt_cache = &cache.checkpoints;
    shared.suffix_draft = &opt.suffix_draft;
    shared.lookup_chain = &opt.lookup_chain;
    shared.lookup_chain_lo = 0; shared.lookup_chain_hi = -1;
    shared.lookup_chain_min = &opt.lookup_chain_min;
    shared.lookup_chain_min_lo = 1;
    shared.ngram_chain = &opt.ngram_chain;
    shared.ngram_chain_lo = 0; shared.ngram_chain_hi = 16;
    shared.pipeline_windows = &opt.pipeline_windows;
    shared.pipeline_windows_auto = &opt.pipeline_windows_auto;
    shared.pipeline_windows_origin = &opt.pipeline_windows_origin;
    shared.pipeline_windows_hi = -1;
    shared.tp = &opt.tp;
    shared.tp_origin = &opt.tp_origin;
    shared.wide_window = true;
    shared.adapt_mib_per_token = &opt.adapt_mib_per_token;
    shared.batch = &opt.batch_slots;
    shared.batch_clamp0 = true;
    shared.expert_cache_remote = opt.expert_cache_remote.data();
    shared.expert_cache_remote_clamp0 = true;
    shared.split_roles_helper = &opt.split_roles_helper;
    shared.split_roles_mode = &opt.split_roles_mode;
    shared.split_roles_explicit = &opt.split_roles_explicit;
    shared.split_skip_if_fits = &opt.split_skip_if_fits;
    shared.split_skip_mode = &opt.split_skip_mode;
    shared.split_skip_origin = &opt.split_skip_origin;
    std::vector<std::string> raw_split_devices;
    shared.pool_tasks = &opt.pool_tasks;
    shared.pool_tasks_msg = pool_tasks_msg.c_str();
    shared.prompt_cache_every = &cache.every;
    shared.prompt_cache_root = &cache.root;
    shared.reply_checkpoint_every = &cache.reply_every;
    shared.short_read = &cache.short_read;
    shared.turn_token_i32 = &cache.turn;
    shared.tail_role_token_i32 = &cache.tail_role;
    shared.vram_reserve_mib_i64 = &opt.reserve_mib;
    shared.vram_reserve_later_mib_i64 = &opt.reserve_later_mib;
    shared.pcie_frac = &opt.pcie_frac;
    shared.pcie_frac_validate = true;
    shared.yarn_ext_factor = &opt.yarn_ext_factor;
    shared.yarn_attn_factor = &opt.yarn_attn_factor;
    shared.yarn_beta_fast = &opt.yarn_beta_fast;
    shared.yarn_beta_slow = &opt.yarn_beta_slow;
    shared.yarn_validate = true;
    shared.aux_cpus = &aux_cpus;
    shared.batch_groups = &opt.batch_groups;
    shared.batch_groups_plain = true;
    shared.conversation_cache_mib = &conv_mib;
    shared.conversation_cache_slots = &conv_slots;
    shared.conversation_cache_min_free_mib = &conv_min_free;
    shared.conversation_cache_min_tokens = &conv_min_tokens;
    shared.conversation_cache_park_gain = &conv_park_gain;
    shared.conversation_save_checkpoints = &conv_checkpoints;
    shared.conversation_save_mib = &conv_save_mib;
    shared.conversation_save_hours = &conv_hours;
    shared.conversation_save_queue_mib = &conv_save_queue_mib;
    shared.conversation_save_min_tokens = &conv_save_min_tokens;
    shared.session_min_free_mib = &conv_session_min_free;
    shared.memory_limit_mib = &conv_memory_limit;
    shared.ram_reserve_mib = &conv_ram_reserve;
    shared.kv_resident = &opt.kv_resident;
    strata::program::kv_resident_from_env(shared.who, opt.kv_resident);
    if (!strata::program::moe_top_k_from_env(shared)) return 2;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char* what) -> const char* {
            if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", what); std::exit(2); }
            return argv[++i];
        };
        if (a == "--vision") {
            opt.vision = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') opt.vision_path = argv[++i];
            continue;
        }
        if (const int r = strata::program::parse_shared_option(a, next, shared); r != 0) {
            if (r < 0) return 2;
            if (a == "--conversation-save") folder.dir = conversation_save_dir;
            continue;
        }
        if (const int r = strata::program::parse_conversation_option(a, next, shared); r != 0) {
            if (r < 0) return 2;
            // plain's units: the cache's budget and min_free are bytes, the slots at least 1, the RAM reserve set at once
            if (a == "--conversation-cache-mib") cache.budget = conv_mib * (1ll << 20);
            else if (a == "--conversation-cache-slots") cache.slots = std::max(1, conv_slots);
            else if (a == "--conversation-cache-min-free-mib") cache.min_free = conv_min_free << 20;
            else if (a == "--conversation-cache-min-tokens") cache.min_tokens = conv_min_tokens;
            else if (a == "--conversation-cache-park-gain") cache.park_gain = conv_park_gain;
            else if (a == "--conversation-save-checkpoints") folder.checkpoints = conv_checkpoints;
            else if (a == "--conversation-save-mib") folder.budget_mib = conv_save_mib;
            else if (a == "--conversation-save-hours") folder.hours = conv_hours;
            else if (a == "--conversation-save-queue-mib") folder.queue_mib = conv_save_queue_mib;
            else if (a == "--conversation-save-min-tokens") folder.min_tokens = conv_save_min_tokens;
            else if (a == "--session-min-free-mib") folder.min_free_mib = conv_session_min_free;
            else if (a == "--memory-limit-mib") memory_limit_mib = conv_memory_limit;
            else if (a == "--ram-reserve-mib")
                strata::core::detail::set_ram_reserve_bytes((uint64_t) conv_ram_reserve << 20);
            continue;
        }
        // --expert-cache: auto (-1), off (0) or a cap on slots; parsed once for both engines
        if (a == "--expert-cache") {
            const std::string v = next("--expert-cache");
            const int64_t want = strata::program::expert_cache_request(v);
            opt.expert_slots = want < 0 ? -1 : want;   // one meaning of --expert-cache in both engines
            continue;
        }
        if (a == "--clear-hang") continue;   // already applied in main before opening GPUs
        if (a == "--native") (void) next("--native");
        else if (a == "--tokens") {
            if (!parse_ids(next("--tokens"), prompt)) { std::fprintf(stderr, "--tokens: a list of token ids\n"); return 2; }
        } else if (a == "--tokens-file") {
            std::ifstream in(next("--tokens-file"));
            const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            if (!in.good() && !in.eof()) { std::fprintf(stderr, "cannot read the token file\n"); return 2; }
            if (!parse_ids(text, prompt)) { std::fprintf(stderr, "--tokens-file: a list of token ids\n"); return 2; }
        }
        else if (a == "--help" || a == "-h") { plain_usage(arch); return 0; }
        else if (a == "--device") {
            const std::string v = next("--device");
            if (v != "cpu" && v != "gpu") {
                std::fprintf(stderr, "xestrata (%s): --device takes cpu or gpu, not \"%s\"\n", arch.c_str(), v.c_str());
                return 2;
            }
            opt.cpu = v == "cpu";
            device_given = true;
        }
        else if (a == "--cpu-threads") opt.cpu_threads = std::max(0, (int) std::strtol(next("--cpu-threads"), nullptr, 10));
        else if (a == "--gpu-layers") opt.gpu_layers = std::max<int64_t>(0, std::strtoll(next("--gpu-layers"), nullptr, 10));
        else if (a == "--eos-ids") {
            if (!parse_ids(next("--eos-ids"), eos)) { std::fprintf(stderr, "--eos-ids: a list of token ids\n"); return 2; }
            stop_eos = true;
        }
        else if (a == "--max-t") {
            opt.max_t = (int) std::strtol(next("--max-t"), nullptr, 10);
            max_t_given = true;
        }
        else if (a == "--resident-experts") opt.resident_gib = -1;
        else if (a == "--resident-cpu-experts") {
            opt.resident_gib = -1;
            opt.resident_pageable = true;
        } else if (a == "--resident-budget-gib")
            opt.resident_gib = std::max(0.0, std::strtod(next("--resident-budget-gib"), nullptr));
        // the CPU's and the RAM's options, the shared parts' as Qwen3.8-Flash-Next's engine sets them
        else if (a == "--spec-follow") {
            std::ifstream in(next("--spec-follow"));
            const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            if (!parse_ids(text, follow)) { std::fprintf(stderr, "--spec-follow: a list of token ids\n"); return 2; }
        }
        else if (a == "--no-pcie-split") opt.pcie_split = false;
        else if (a == "--draft-vocab") opt.draft_vocab = next("--draft-vocab");
        else if (a == "--draft") opt.draft = next("--draft");
        else if (a == "--draft-model") opt.draft_model = next("--draft-model");
        else if (a == "--draft-conf") opt.draft_conf = std::strtod(next("--draft-conf"), nullptr);
        else if (a == "--draft-rule") opt.draft_rule = next("--draft-rule");
        else if (a == "--prompt-chunk" || a == "--chunk" || a == "--window") {
            opt.prompt_chunk = std::strtoll(next(a.c_str()), nullptr, 10);
            opt.prompt_chunk_given = true;
        }
        else if (a == "--fp8" || a == "--quant") opt.ernie_fp8_quant = true;
        else if (a == "--fp-base") opt.ernie_fp8_quant = false;
        else if (a == "--act-fp8") opt.ernie_act_fp8 = true;
        else if (a == "--kv-format") opt.ernie_kv_format = next("--kv-format");
        else if (a == "--expert-vram-mib") opt.ernie_expert_vram_mib = std::strtoll(next("--expert-vram-mib"), nullptr, 10);
        else if (a == "--expert-ram-mib") opt.ernie_expert_ram_mib = std::strtoll(next("--expert-ram-mib"), nullptr, 10);
        else if (a == "--profile") opt.ernie_profile = true;
        else if (a == "--layers") opt.ernie_layers = std::strtoll(next("--layers"), nullptr, 10);
        else if (a == "--dump") opt.ernie_dump = next("--dump");
        else if (a == "--logits-out") dump_path = next("--logits-out");
        else if (a == "--do-sample") sp.greedy = false;
        else if (a == "--min-p") sp.min_p = std::strtof(next("--min-p"), nullptr);
        else if (a == "--penalty-repeat") sp.penalty_repeat = std::strtof(next("--penalty-repeat"), nullptr);
        else if (a == "--penalty-freq") sp.penalty_freq = std::strtof(next("--penalty-freq"), nullptr);
        else if (a == "--penalty-present") sp.penalty_present = std::strtof(next("--penalty-present"), nullptr);
        else if (a == "--penalty-last-n") sp.penalty_last_n = std::max(0, (int) std::strtol(next("--penalty-last-n"), nullptr, 10));
        else if (a == "--no-repeat-ngram-size") cli_no_repeat_ngram = std::max(0, (int) std::strtol(next("--no-repeat-ngram-size"), nullptr, 10));
        else if (a == "--vram-experts-gb") opt.vram_experts_gb = std::strtod(next("--vram-experts-gb"), nullptr);
        else if (a == "--ram-experts-gb") opt.ram_experts_gb = std::strtod(next("--ram-experts-gb"), nullptr);
        else if (a == "--threads") opt.pool_workers = std::max(0, (int) std::strtol(next("--threads"), nullptr, 10));
        else if (a == "--slots" || a == "--parallel")
            opt.batch_slots = std::max(0, (int) std::strtol(next(a.c_str()), nullptr, 10));
        else if (a == "--qsa-indexer") opt.qsa_indexer = next("--qsa-indexer");
        else if (a == "--qsa") {
            const std::string v = next("--qsa");
            opt.qsa_default = (v == "on" || v == "1" || v == "true");
            opt.qsa_default_set = true;
        }
        else if (a == "--qsa-budget") opt.qsa_budget = std::max(1, (int) std::strtol(next("--qsa-budget"), nullptr, 10));
        else if (a == "--qsa-local") opt.qsa_local = std::max(0, (int) std::strtol(next("--qsa-local"), nullptr, 10));
        else if (a == "--qsa-sink") opt.qsa_sink = std::max(0, (int) std::strtol(next("--qsa-sink"), nullptr, 10));
        else if (a == "--loop-ckpt" || a == "--loop-adapter") opt.loop_ckpt = next(a.c_str());
        else if (a == "--loop-passes") opt.loop_passes = std::max(1, (int) std::strtol(next("--loop-passes"), nullptr, 10));
        else if (a == "--mtp-safetensors") opt.mtp_safetensors = next("--mtp-safetensors");
        else if (a == "--draft-beam") (void) next("--draft-beam");
        else if (a == "--draft-adapt") {}
        else if (a == "--vision-reader") (void) next("--vision-reader");
        else if (a == "--info") print_info = true;
        else if (a == "--verify-hash") verify_hash = true;
        else if (a == "--selfcheck") selfcheck = true;
        else if (a == "--layer-split") {
            const std::string v = next("--layer-split");
            opt.split_auto = v == "auto";
            opt.split_at.clear();
            for (size_t at = 0; !opt.split_auto && at < v.size();) {
                const size_t comma = v.find(',', at);
                const std::string part = v.substr(at, comma == std::string::npos ? std::string::npos : comma - at);
                char* end = nullptr;
                const long long k = std::strtoll(part.c_str(), &end, 10);
                if (part.empty() || end == nullptr || *end != '\0') {
                    std::fprintf(stderr, "xestrata (%s): --layer-split takes K[,K2..] or auto, not \"%s\"\n", arch.c_str(),
                                 v.c_str());
                    return 2;
                }
                opt.split_at.push_back(k);
                if (comma == std::string::npos) break;
                at = comma + 1;
            }
        }
        else if (a == "--split-device") {   // deferred until after XESTRATA_LAYER_SPLIT=off and linkless_gpu_adapter()
            const std::string v = next("--split-device");
            raw_split_devices.clear();
            for (size_t at = 0; at <= v.size();) {
                const size_t comma = std::min(v.find(',', at), v.size());
                std::string t = v.substr(at, comma - at);
                if (t.empty()) {
                    std::fprintf(stderr, "xestrata (%s): --split-device: empty GPU specifier\n", arch.c_str());
                    return 2;
                }
                raw_split_devices.push_back(std::move(t));
                at = comma + 1;
            }
        }
        else if (a == "--split-order") (void) next("--split-order");   // the stages take the GPUs as given
        else if (a == "--kv-ram") {
            const std::string v = next("--kv-ram");
            if (v != "on" && v != "off") {
                std::fprintf(stderr, "xestrata (%s): --kv-ram takes on or off\n", arch.c_str());
                return 2;
            }
            opt.kv_ram = v == "on";
            opt.kv_ram_explicit = true;
        }
        else if (a == "--kv") {   // as Qwen3.8-Flash-Next's (q4 is q4_0); i4r/i6r for heads of 128 or 256
            std::string v = next("--kv");
            if (v == "q4") v = "q4_0";
            if (v != "fp16" && v != "int8" && v != "q4_0" && v != "k8v4" && v != "tcq4" && v != "tcq5" &&
                v != "i4r" && v != "k5v4" && v != "i6r") {
                std::fprintf(stderr,
                             "xestrata (%s): --kv takes fp16, int8, q4_0, k8v4, tcq4, tcq5, i4r, k5v4 or i6r, not \"%s\"\n",
                             arch.c_str(), v.c_str());
                return 2;
            }
            opt.kv_int8 = v == "int8";
            opt.kv_q4 = v == "q4_0" ? 1 : v == "k8v4" ? 2 : 0;
            opt.kv_tcq = v == "tcq4" ? 4 : v == "tcq5" ? 5 : 0;
            opt.kv_i4r = v == "i4r" ? 4 : v == "k5v4" ? 5 : v == "i6r" ? 6 : 0;
            opt.kv_auto = false;
        }
        else if (a == "--spill-scan") spill_scan = true;
        else if (a == "--spill-all") spill_all = true;
        else if (a == "--spill-budget") {
            const char* v = next("--spill-budget");
            char* end = nullptr;
            const long long b = std::strtoll(v, &end, 10);
            if (end == v || *end != '\0' || b < 0) {
                std::fprintf(stderr, "xestrata (%s): --spill-budget requires a nonnegative byte count\n", arch.c_str());
                return 2;
            }
            spill_budget = static_cast<int64_t>(b);
        }
        else {
            switch (option_scope(a)) {
                case OptionScope::qwen38_only:
                    std::fprintf(stderr, "xestrata (%s): %s is Qwen3.8-Flash-Next's (qwen4exp) only: this model has no "
                                         "such part\n", arch.c_str(), a.c_str());
                    break;
                case OptionScope::unknown:
                    std::fprintf(stderr, "xestrata (%s): unknown option %s\n", arch.c_str(), a.c_str());
                    break;
            }
            return 2;
        }
    }
    // Rank 0: XESTRATA_LAYER_SPLIT=off top-level suppression before SYCL initialization (v5 §1.1, §6.1; v2 B01).
    if (strata::core::layer_split_off_env()) {
        strata::core::set_single_gpu_latch(true);
        opt.split_auto = false;
        opt.split_at.clear();
        opt.split_devices.clear();
        raw_split_devices.clear();
        opt.split_roles_helper = false;
        opt.split_roles_mode = strata::core::SplitRolesMode::Any;
        opt.split_roles_explicit = false;
        opt.split_skip_if_fits = false;
        opt.remote_device.clear();
        opt.expert_cache_remote = {};
        opt.pipeline_windows = 0;
        opt.pipeline_windows_auto = false;
        opt.tp = "off";
        opt.batch_groups = 1;
        std::fprintf(stderr, "xestrata (%s): XESTRATA_LAYER_SPLIT=off: running single GPU (multi-GPU/helper suppressed)\n",
                     arch.c_str());
    } else {
        if (opt.tp_origin == strata::core::Origin::Absent) {
            if (const char* tp_env = strata::env_get("TP"); tp_env != nullptr && *tp_env != '\0') {
                const std::string tv = tp_env;
                if (tv != "auto" && tv != "off" && tv != "2" && tv != "4") {
                    std::fprintf(stderr, "xestrata (%s): XESTRATA_TP takes auto, off, 2, or 4 (got \"%s\")\n",
                                 arch.c_str(), tv.c_str());
                    return 2;
                }
                opt.tp = tv;
                opt.tp_origin = strata::core::Origin::Explicit;
            }
        }
        if (opt.tp == "2" || opt.tp == "4") {
            if (opt.pipeline_windows_origin == strata::core::Origin::Explicit && !opt.pipeline_windows_auto &&
                opt.pipeline_windows > 0) {
                std::fprintf(stderr, "xestrata (%s): --tp %s cannot be combined with --pipeline-windows %d\n",
                             arch.c_str(), opt.tp.c_str(), opt.pipeline_windows);
                return 2;
            }
            if (opt.split_roles_explicit && opt.split_roles_mode != strata::core::SplitRolesMode::Any) {
                std::fprintf(stderr, "xestrata (%s): --tp %s conflicts with --split-roles restriction\n",
                             arch.c_str(), opt.tp.c_str());
                return 2;
            }
            if (!opt.split_at.empty()) {
                std::fprintf(stderr, "xestrata (%s): --tp %s cannot be combined with explicit --layer-split\n",
                             arch.c_str(), opt.tp.c_str());
                return 2;
            }
        }
    }
    // Apply linkless Level Zero v2 workaround BEFORE any Runtime::count() call (v5 §1.1).
    const bool igpu_cand =
        !opt.cpu &&
        ((strata::core::remote_igpu_mode() == strata::core::RemoteIgpuMode::Force) ||
         (!opt.remote_device.empty() && strata::core::remote_igpu_mode() != strata::core::RemoteIgpuMode::Off) ||
         opt.expert_cache_remote[0] > 0 || opt.expert_cache_remote[1] > 0 || opt.expert_cache_remote[2] > 0);
    strata::core::apply_linkless_gpu_adapter(igpu_cand);
    if (!raw_split_devices.empty()) {
        opt.split_devices.clear();
        for (std::string t : raw_split_devices) {
            int found = -1;
            if (t.find_first_not_of("0123456789") == std::string::npos) {
                found = (int) std::strtol(t.c_str(), nullptr, 10);
            } else {
                for (auto& c : t) c = (char) std::tolower((unsigned char) c);
                for (int d = 0; d < strata::core::Runtime::count() && found < 0; ++d)
                    if (strata::core::device_info(d).pci == t) found = d;
            }
            if (found < 0) {
                std::fprintf(stderr, "xestrata (%s): --split-device: no usable GPU at \"%s\"\n", arch.c_str(), t.c_str());
                return 2;
            }
            opt.split_devices.push_back(found);
        }
        if (serve && (opt.tp == "2" || opt.tp == "4")) {
            std::set<int> seen{0};
            for (int d : opt.split_devices) {
                if (!seen.insert(d).second) {
                    std::fprintf(stderr, "xestrata (%s): --tp with duplicate --split-device is only allowed in "
                                         "non-serve CLI verification\n", arch.c_str());
                    return 2;
                }
            }
        }
    }
    if (!opt.cpu && strata::core::remote_igpu_mode() == strata::core::RemoteIgpuMode::Force) {
        if (!opt.split_devices.empty() || !opt.split_at.empty()) {
            std::fprintf(stderr, "xestrata (%s): XESTRATA_REMOTE_IGPU=1 cannot be combined with explicit layer split\n",
                         arch.c_str());
            return 2;
        }
    }
    if (!follow.empty()) n_new = std::min<int64_t>(n_new, (int64_t) follow.size());   // the run ends with it
    // the parked conversations leave the RAM reserve free, as the experts' RAM copy does (plain_model.cpp)
    cache.min_free = std::max<int64_t>(cache.min_free, (int64_t) strata::core::detail::ram_reserve_bytes());
    prefix_cache_dir = strata::core::resolve_prefix_cache_dir(prefix_cache_dir);
    if (serve && folder.dir.empty() && !prefix_cache_dir.empty()) folder.dir = prefix_cache_dir;
    if (folder.compress && !strata::core::conversation_disk_can_compress()) {
        std::fprintf(stderr, "xestrata (%s): --conversation-save-compress: this build has no c-blosc2 (install "
                             "libblosc2-dev and build again)\n", arch.c_str());
        return 2;
    }
    if (print_info || verify_hash) {
        if (strata::artifact::is_yskn_text_file(gguf)) {
            try {
                const strata::artifact::YsknFile yf(gguf);
                if (verify_hash) {
                    std::string bad_t, bad_p;
                    if (!yf.verify_all_crc32(&bad_t, &bad_p)) {
                        std::fprintf(stderr, "xestrata (%s): CRC-32 mismatch in %s (%s)\n", arch.c_str(), bad_t.c_str(),
                                     bad_p.c_str());
                        return 1;
                    }
                    std::printf("OK %s: all part CRC-32 checksums verified\n", gguf.c_str());
                }
                if (print_info) {
                    const auto& md = yf.v2_model();
                    std::printf("format: yskn v%u\nscheme: %s\narch: %s\nlayers: %d\nd_model: %d\nexperts: %d (top-%d)\n",
                                yf.version(), md.scheme_name.c_str(), arch.c_str(), md.text_config.num_hidden_layers,
                                md.text_config.hidden_size, md.text_config.n_routed_experts,
                                md.text_config.num_experts_per_tok);
                }
            } catch (const std::exception& e) {
                std::fprintf(stderr, "xestrata (%s): %s\n", arch.c_str(), e.what());
                return 1;
            }
            return 0;
        }
        if (!strata::artifact::is_strata_file(gguf)) {
            std::fprintf(stderr, "xestrata (%s): %s is a GGUF file (arch=%s)\n", arch.c_str(), gguf.c_str(), arch.c_str());
            return 0;
        }
        strata::artifact::StrataFileReader rd;
        strata::artifact::StrataManifest man;
        std::string serr;
        if (!rd.open(gguf, serr) || !strata::artifact::parse_strata_manifest(rd.manifest_json(), man, serr)) {
            std::fprintf(stderr, "xestrata (%s): %s\n", arch.c_str(), serr.c_str());
            return 1;
        }
        if (verify_hash) {
            if (!strata::artifact::verify_strata_sections(rd, serr)) {
                std::fprintf(stderr, "xestrata (%s): %s\n", arch.c_str(), serr.c_str());
                return 1;
            }
            std::printf("OK %s: all section SHA-256 hashes verified\n", gguf.c_str());
        }
        if (print_info) {
            std::printf("format: %s\nbuild: %s\narch: %s\nlayers: %lld\nd_model: %lld\nexperts: %lld (top-%lld)\n"
                        "dspark: %s\n",
                        man.format.c_str(), man.build.c_str(), arch.c_str(), (long long) man.spec.n_layer,
                        (long long) man.spec.n_embd, (long long) man.spec.n_expert, (long long) man.spec.n_expert_used,
                        man.has_dspark ? "yes" : "no");
        }
        return 0;
    }
    if (!serve && !selfcheck && !spill_scan && (prompt.empty() || n_new < 1)) {
        std::fprintf(stderr, "xestrata (%s): needs --tokens and --max-new >= 1\n", arch.c_str());
        return 2;
    }
    // the window's rows (window_rows.hpp), before anything is sized for them: --max-t, else 16 with --wide-window on or
    // under auto where a drafter of this run takes wide windows or a batch has more than 8 slots, else the 8 a window
    // always had
    if (!max_t_given)
        opt.max_t = strata::core::window_rows_for(wants_wide_window(opt, serve) ||
                                                  opt.batch_slots > (int) strata::kernels::kVerifyNarrowT);
    // the last window's drafts and the MTP layer's cells reach a window past the last token (skipped for auto=0)
    if (opt.max_cells > 0 && (int64_t) prompt.size() + n_new + opt.max_t > opt.max_cells)
        opt.max_cells = (int64_t) prompt.size() + n_new + opt.max_t;

    if (sp.greedy) sp.temperature = 0.0f;
    if (stop_eos && eos.empty()) {
        eos = eos_tokens(gguf);
        if (eos.empty() && is_ernie_arch(arch)) eos = {2, 8};
    if (eos.empty() && arch == "suzume") eos = eos_tokens(gguf);
    }
    if (opt.vision && arch != "qwen35" && arch != "qwen35moe" && arch != "sensenova_loop" && arch != "inkling2_loop") {
        std::fprintf(stderr, "xestrata (%s): --vision is off: pictures are read for qwen35, qwen35moe, sensenova_loop and inkling2_loop\n", arch.c_str());
        opt.vision = false;
    }
    // the CPU: asked for, or a dense model (Qwen3.5, PLaMo 3) on a PC whose SYCL runtime lists no GPU it can use
    const bool dense_arch = arch == "qwen35" || arch == "plamo3";
    if (!opt.cpu && !device_given && dense_arch) {
        int gpus = 0;
        try {
            gpus = strata::core::Runtime::count();
        } catch (const std::exception&) {
            gpus = 0;
        }
        if (gpus == 0) {
            std::fprintf(stderr, "xestrata (%s): no GPU the engine can use: the forward runs on the CPU\n", arch.c_str());
            opt.cpu = true;
        }
    }
    if (opt.cpu) {
        if (!dense_arch) {
            std::fprintf(stderr, "xestrata (%s): --device cpu runs the dense models (qwen35, plamo3) only\n",
                         arch.c_str());
            return 2;
        }
        if (opt.vision) {
            std::fprintf(stderr, "xestrata (%s): --vision is off: the CPU's forward reads text only\n", arch.c_str());
            opt.vision = false;
        }
        if (opt.kv_int8 || opt.kv_q4 != 0 || opt.kv_tcq != 0 || opt.kv_i4r != 0) {
            std::fprintf(stderr, "xestrata (%s): --kv is FP32 on the CPU\n", arch.c_str());
            opt.kv_int8 = false;
            opt.kv_q4 = 0;
            opt.kv_tcq = 0;
            opt.kv_i4r = 0;
        }
        opt.kv_auto = false;
        opt.kv_grow = 0;
        opt.vram_elastic = false;
        opt.batch_slots = 0;
    }
    auto at_eos = [&](int32_t t) { return stop_eos && std::find(eos.begin(), eos.end(), t) != eos.end(); };

    strata::core::PlainModel model;
    model.set_sampler(sp);
    model.set_serve(serve);
    std::string err;
    if (!opt.shared_arena.empty() && (opt.mmap_experts || opt.stream_experts || opt.resident_gib != 0)) {
        std::fprintf(stderr, "xestrata (%s): --shared-expert-arena shares the experts' RAM copy: not with --mmap-experts, "
                             "--stream-experts or the resident RAM mode\n", arch.c_str());
        return 2;
    }
    if (opt.stream_experts && (opt.mmap_experts || opt.resident_gib != 0)) {
        std::fprintf(stderr, "xestrata (%s): --stream-experts cannot be combined with --mmap-experts or the resident RAM "
                             "mode\n", arch.c_str());
        return 2;
    }
    {
        const char* ev_kvg = strata::env_get("KV_GROW");
        const bool kvg_forced = opt.kv_grow > 0 || (ev_kvg != nullptr && ev_kvg[0] != '\0' && ev_kvg[0] != '0');
        if (!serve && opt.max_cells != 0 && !kvg_forced) opt.kv_grow = 0;   // grows between requests unless auto/forced
    }
    if (opt.vram_elastic && !serve) {   // the VRAM command comes between requests
        std::fprintf(stderr, "xestrata (%s): --vram-elastic is off: it works between requests of --serve\n", arch.c_str());
        opt.vram_elastic = false;
    }
    const Clock::time_point t0 = Clock::now();
    // the products' library loads beside the model (not on the CPU: no GPU is opened there)
    if (!opt.cpu) {
        (void) strata::core::Runtime::get();
        strata::core::maybe_inject_gpu_fault_test(0);
        if (spill_scan || strata::core::spill_scan_env_enabled() || strata::core::spill_warn_env_enabled()) {
            const int64_t budget = spill_budget >= 0 ? spill_budget : strata::core::spill_budget_from_env();
            if (spill_scan || strata::core::spill_scan_env_enabled()) {
                const int rc = strata::core::run_spill_scan(0, budget, {}, spill_all);
                if (spill_scan || rc != 0) return rc;
            } else {
                const auto summary = strata::core::scan_all_kernels_spill(0, budget);
                for (const auto& e : summary.entries) {
                    if (e.spill_bytes > 0)
                        std::fprintf(stderr, "xestrata spill-warn: kernel=%s spill=%lld B priv=%lld B regs=%d\n",
                                     e.name.c_str(), static_cast<long long>(e.spill_bytes),
                                     static_cast<long long>(e.private_bytes), e.num_regs);
                }
                if (budget >= 0 && summary.over_budget > 0) return 1;
            }
        }
    }
    if (opt.prompt_chunk > 0 && !opt.cpu) {
        strata::prefill::Gemm::prepare();
        // a dense model's W8A8 choice timed here, before the weights take the room (as generate.cpp's): the int8
        // library the timing may load (oneDNN) is then in the free memory the load's VRAM plan reads.  A MoE
        // model takes neither the timing nor the library (its reservation shifts the expert cache's placement)
        if (dense_gguf(gguf, arch)) {
            strata::prefill::Gemm::settle();
            strata::prefill::Gemm::llm_w8a8(nullptr, /*dense=*/true);
        }
    }
    {   // before the expert pool is built: its workers' CPUs, the other threads' plan, the RAM guard's limit
        std::string text = pool_cores;
        if (text.empty())
            if (const char* e = strata::env_get("POOL_CORES")) text = e;
        if (!text.empty()) {   // a list that cannot be read is said and ignored (the default placement)
            std::vector<int> cpus;
            std::string why;
            if (strata::kernels::cpu::parse_pool_cores(text, cpus, why)) strata::kernels::cpu::set_pool_cores(cpus);
            else std::fprintf(stderr, "xestrata (%s): --pool-cores: %s; the pool uses its default placement\n", arch.c_str(),
                              why.c_str());
        }
        std::string ac = aux_cpus, aerr;
        if (ac.empty())
            if (const char* e = strata::env_get("AUX_CPUS")) ac = e;
        if (!strata::aux_cpus::configure(ac, aerr)) {
            std::fprintf(stderr, "xestrata (%s): XESTRATA_AUX_CPUS: %s\n", arch.c_str(), aerr.c_str());
            return 2;
        }
        int64_t mib = memory_limit_mib;
        if (mib < 0) {
            const char* e = strata::env_get("MEMORY_LIMIT_MIB");
            mib = e != nullptr && e[0] != '\0' ? std::max<long long>(0, std::strtoll(e, nullptr, 10)) : 0;
        }
        strata::core::set_memory_limit_bytes((uint64_t) mib << 20);
    }
    // --draft: the model file's MTP layer, the model's DFlash2 pack (--draft-model: GLM-5.3-Flash's, Qwen3.6-35B-A3B's),
    // or none.  dflash2: the pack alone (no MTP layer loaded), its taps and its windows' recurrent copies taken at the
    // load.  auto with --serve: the MTP layer loads, and DFlash2 only at the end of the start, beside everything else,
    // to be measured against it and no drafter (strata/spec/draft_probe.hpp): the expert tier is sized as for the MTP
    // alone and stays so when the MTP wins.  auto without --serve: the MTP.
    PlainDrafters dr;
    {
        const std::string draft_path =
            !opt.draft_model.empty()
                ? opt.draft_model
                : (strata::core::RadDflash2Runner::has_drafter(opt.gguf) ? opt.gguf : std::string());
        const bool is_ink2_drafter =
            !draft_path.empty() && strata::yskn::probe_kind(draft_path) == strata::yskn::ModelKind::Inkling2Drafter;
        if (opt.draft == "dfly2" || strata::core::Dfly2Drafter::is_dfly2_pack(draft_path)) {
            std::fprintf(stderr, "xestrata (%s): DFly2-KV (DFY2) drafters are supported only on qwen4exp models\n",
                         arch.c_str());
            return 2;
        }
        const bool want = !is_ernie_arch(arch) && !is_ink2_drafter && (opt.draft == "dflash2" || opt.draft == "auto") &&
                          !draft_path.empty() && opt.split_at.empty() && !opt.split_auto &&
                          opt.batch_slots == 0 && !opt.cpu;
        if (opt.draft == "dflash2" && (!want || !serve)) {
            std::fprintf(stderr, "xestrata (%s): --draft dflash2 needs --serve, --draft-model PACK (or a .rad model "
                                 "with an embedded drafter), one GPU and no --batch\n", arch.c_str());
            return 2;
        }
        dr.is_bdraft = want && std::filesystem::path(draft_path).extension() == ".yskn";
        dr.is_rad_df2 = want && !dr.is_bdraft &&
                        (strata::rad::RadReader::probe(draft_path) || strata::rad::RadReader::probe_mix(draft_path)) &&
                        strata::core::RadDflash2Runner::has_drafter(draft_path);
        bool shape_ok = true;
        if (want && dr.is_rad_df2) {
            try {
                strata::rad::RadReader r;
                if (!r.open(draft_path, err)) throw std::runtime_error(err);
                if (!strata::core::RadDflash2Runner::taps(draft_path, dr.shape.taps, err))
                    throw std::runtime_error(err);
                int64_t h = 0, v = 0;
                if (!r.get_i("draft.hidden_size", h) || h <= 0)
                    throw std::runtime_error("rad dflash2: missing draft.hidden_size");
                if (!r.get_i("vocab_size", v) || v <= 0) {
                    if (const auto* e = r.find("dflash.sel_pred")) v = e->shape[0];
                }
                dr.shape.hidden = static_cast<int>(h);
                dr.shape.vocab = static_cast<int>(v);
                dr.shape.bytes = strata::core::RadDflash2Runner::estimate_bytes(draft_path);
            } catch (const std::exception& e) { err = e.what(); shape_ok = false; }
        } else if (want && dr.is_bdraft) {
            try {
                const strata::yskn::Container c(draft_path);
                const auto& d = c.model();
                if (d.arch != "bdraft2" || d.target_layers.size() != 5)
                    throw std::runtime_error("bdraft2: invalid draft model");
                dr.shape.taps = d.target_layers;
                dr.shape.hidden = d.hidden;
                dr.shape.vocab = d.vocab;
                dr.shape.bytes = c.size();
                const char* sh_env = strata::env_get("BDRAFT_SHEAD");
                if (sh_env != nullptr && (std::strcmp(sh_env, "on") == 0 || std::strcmp(sh_env, "1") == 0)) {
                    const auto head = std::filesystem::path(draft_path).parent_path() / "bdraft2_k8.shead";
                    if (std::filesystem::is_regular_file(head)) dr.shape.bytes += std::filesystem::file_size(head);
                }
            } catch (const std::exception& e) { err = e.what(); shape_ok = false; }
        } else if (want) {
            shape_ok = strata::core::Dflash2Drafter::read_shape(draft_path, dr.shape, err);
        }
        if (want && !shape_ok) {
            std::fprintf(stderr, "xestrata (%s): %s%s\n", arch.c_str(), err.c_str(),
                         opt.draft == "auto" ? ": the MTP layer drafts" : "");
            if (opt.draft == "dflash2") return 2;
        } else if (want && opt.draft == "auto" && !serve) {
            std::fprintf(stderr, "xestrata (%s): --draft auto without --serve: the MTP layer drafts (--serve measures "
                                 "the drafters at its start)\n", arch.c_str());
        } else if (want) {
            dr.pack = draft_path;
            if (!dr.is_block_drafter())
                dr.df2.set_capacity_rows(opt.max_t > strata::kernels::kVerifyNarrowT &&
                                         strata::core::window_rows_cap() >= strata::kernels::kWindowMaxT
                                             ? strata::kernels::kWindowMaxT : strata::kernels::kVerifyNarrowT);
            dr.deferred = opt.draft == "auto";
            model.set_taps(dr.shape.taps);   // the windows' tap staging (small) is the load's
        }
    }
    if (opt.draft == "off") { opt.spec = 0; opt.mtp_safetensors.clear(); }   // no drafter (the suffix lookup may still propose)
    // a start that cannot go on: said where the server waits for READY, and ended at once: the clean-up of a model half
    // loaded can wait on a GPU for good (two engines on one pair of GPUs, 2026-11-01); the process's end frees its memory
    auto start_failed = [&](const std::string& what) {
        std::fprintf(stderr, "xestrata (%s): %s\n", arch.c_str(), what.c_str());
        if (serve) {
            std::printf("ERR %s\n", what.c_str());
            std::fflush(stdout);
            std::fflush(stderr);
            std::_Exit(1);
        }
        return 1;
    };
    if (opt.draft == "dflash2" && !dr.pack.empty()) {
        // DFlash2 alone: no MTP layer; the pack and its windows' recurrent copies before the tier is sized from what
        // is left (loaded after it, a 12 GB RTX 4070 had no room for its buffers, the B70 was left 17 MiB free and a
        // 16 GB RX 9060 XT ended before READY at 32K)
        opt.spec = 0;
        opt.mtp_safetensors.clear();
        // the 8-row window's copies before the tier; the 16-row window's where it is asked for (--wide-window on) or,
        // under auto, where the tier cannot give up their room while they are measured (not elastic); an elastic tier
        // gives it up then and keeps it only where they are faster
        opt.draft_windows = !dr.is_block_drafter() && strata::core::wide_window() == strata::core::WideWindow::On
                                ? dr.df2.capacity_rows() - 1 : strata::core::Dflash2Drafter::kDrafts;
        if (dr.is_block_drafter()) {
            opt.draft_reserve_bytes = dr.shape.bytes + (128ull << 20);
        } else {
            // (a tier that cannot give their room up later leaves it in the load: PlainOptions::draft_windows_wide)
            if (strata::core::wide_window() == strata::core::WideWindow::Auto &&
                dr.df2.capacity_rows() > strata::core::Dflash2Drafter::kRows)
                opt.draft_windows_wide = dr.df2.capacity_rows() - 1;
            if (!dr.df2.load(dr.pack, 0, err)) {
                size_t fb = 0, tb = 0;
                strata::gpu::mem_info(&fb, &tb);
                return start_failed(err + " (" + std::to_string(fb >> 20) + " MiB of VRAM free before the model): --draft "
                                    "mtp or auto drafts with the model's MTP layer");
            }
            opt.draft_reserve_bytes += dr.df2.deferred_codebook_bytes(opt.draft_vocab);
        }
    }
    if (opt.draft == "auto" && dr.is_block_drafter() && !dr.pack.empty() && opt.draft_reserve_bytes == 0)
        opt.draft_reserve_bytes = dr.shape.bytes + (192ull << 20);
    if (opt.ngram_chain > 0) {
        const int want_win = std::min(strata::kernels::kVerifyNarrowT, std::max(2, opt.spec) + opt.ngram_chain);
        if (opt.max_t < want_win) opt.max_t = want_win;
        opt.draft_windows = std::max(opt.draft_windows, std::min(opt.max_t - 1, std::max(0, opt.spec - 1) + opt.ngram_chain));
    }
    if (!model.load(opt, err) || (serve && !model.enable_logit_guard(err)) || !model.prompt_warm(err))
        return start_failed(err);
    opt.max_cells = model.max_cells();
    if (!serve && !selfcheck && !spill_scan && (int64_t) prompt.size() + n_new + opt.max_t > opt.max_cells) {
        return start_failed("plain model: prompt + --max-new (" +
                            std::to_string((long long) prompt.size() + n_new + opt.max_t) +
                            " tokens) exceeds the resolved context ceiling (" +
                            std::to_string((long long) opt.max_cells) + " tokens)");
    }
    if (selfcheck) {
        if (!model.loop_selfcheck(err)) {
            std::fprintf(stderr, "xestrata (%s): selfcheck failed: %s\n", arch.c_str(), err.c_str());
            return 1;
        }
        std::printf("OK selfcheck\n");
        return 0;
    }
    if (const auto& rs = model.rope_full(); rs.type != strata::kernels::RopeScalingType::None) {
        std::fprintf(stderr, "xestrata (%s): rope scaling %s, factor %.6g (freq_scale %.6g, base %.6g, mscale %.6f), "
                             "--max-context %lld against a trained context of %.0f\n",
                     arch.c_str(), rs.type == strata::kernels::RopeScalingType::YaRN ? "yarn" : "linear", rs.factor,
                     rs.freq_scale(), rs.freq_base, rs.mscale(), (long long) opt.max_cells, rs.orig_ctx);
    }
    {   // --aux-cpus: the threads that are neither pool workers nor the host thread beside the workers
        const std::vector<int> wc = model.pool_worker_cpus();
        if (!wc.empty()) {
            const std::vector<int> hc = strata::kernels::cpu::physical_cores(false);
            std::fprintf(stderr, "%s\n", strata::aux_cpus::set_topology(hc.empty() ? -1 : hc[0], wc).c_str());
        }
    }
    if (!cvecs.files.empty()) {   // before the first window records the blocks
        std::string skip_reason;
        if (strata::core::should_skip_cvec_for_uncensored_model({opt.gguf}, opt.gguf, skip_reason)) {
            std::fprintf(stderr,
                         "xestrata (%s): warning: skipping control vector(s) to prevent double application on "
                         "already-uncensored weights (%s); cvec disabled (cvec=0). Set XESTRATA_CVEC_ALLOW_DOUBLE=1 to "
                         "override\n",
                         arch.c_str(), skip_reason.c_str());
            cvecs.files.clear();
            cvecs.summary = "0";
            cvecs.digest = 0;
        } else {
            if (model.spec().arch == ModelArch::Ernie55) {
                std::fprintf(stderr, "xestrata (%s): --control-vector is not available for this model yet\n", arch.c_str());
                return 2;
            }
            if (cvecs.mode != 2 &&
                (model.spec().arch == ModelArch::Glm5Next || model.spec().arch == ModelArch::SenseNovaLoop)) {
                std::fprintf(stderr, "xestrata (%s): --control-vector requires --cvec-mode block-project on mHC models\n",
                             arch.c_str());
                return 2;
            }
            if (!load_control_vectors(cvecs, model.cvec_layers(), model.spec().n_embd, arch, err) ||
                !model.replicate_cvec(err)) {
                std::fprintf(stderr, "xestrata (%s): %s\n", arch.c_str(), err.c_str());
                return 2;
            }
        }
    }
    opt.prompt_chunk = model.prompt_chunk();   // the model may take the prompt in windows (short of pinned memory)
    if (model.on_cpu()) {   // the CPU's products (plain_cpu.hpp), said by its load
    } else if (opt.prompt_chunk > 0 && model.spec().n_expert == 0) {   // a dense model (qwen35)
        std::fprintf(stderr, "xestrata (%s): prompt matrix products on %s, the int8 ones on %s\n", arch.c_str(),
                     strata::prefill::Gemm::path(),
                     strata::prefill::mmq::chosen() ? strata::prefill::mmq::path() : "none (FP16 for all)");
    } else if (opt.prompt_chunk > 0) {
        const int64_t below = model.prompt_int8() ? model.prompt_int8_below() : 0;
        const char* experts = below > 0 ? strata::prefill::mmq::path() : nullptr;
        const std::string from = below > 0 && below != INT64_MAX
            ? " below " + std::to_string(below) + " rows an expert, FP16 above" : std::string();
        std::fprintf(stderr, "xestrata (%s): prompt matrix products on %s; the experts' in %s%s%s%s\n", arch.c_str(),
                     strata::prefill::Gemm::path(), experts ? "int8 (" : "FP16", experts ? experts : "",
                     experts ? ")" : "", from.c_str());
    }
    if (cache.budget < 0) {   // from the RAM free now that the model is loaded, as generate.cpp's (#3493)
        const int64_t mib = serve && cache.slots > 0
            ? strata::core::auto_conversation_cache_mib(strata::core::available_host_bytes(), cache.min_free >> 20)
            : 0;
        cache.budget = mib << 20;
        if (mib > 0)
            std::fprintf(stderr, "xestrata (%s): conversation cache sized from the free RAM: %lld MiB for up to %d parked "
                                 "conversations (--conversation-cache-mib N sets it, 0 turns it off)\n", arch.c_str(),
                         (long long) mib, cache.slots);
    }
    // the files hold what the RAM cache lets go, as generate.cpp's
    if (folder.on() && (!serve || cache.budget == 0)) {
        if (serve)
            std::fprintf(stderr, "xestrata (%s): warning: --conversation-save needs conversation parking, and the RAM "
                                 "cache is off (--conversation-cache-mib); not saving conversations\n", arch.c_str());
        folder.dir.clear();
    }
    // --draft dflash2: the pack beside the loaded model, its windows' recurrent copies, its head and embedding
    if (!dr.pack.empty() && !dr.deferred) {   // the reserve stays free beside the 16-row windows' copies
        size_t fb = 0, tb = 0;
        strata::gpu::mem_info(&fb, &tb);
        const uint64_t reserve = opt.reserve_mib >= 0 ? (uint64_t) opt.reserve_mib << 20 : (uint64_t) tb / 32;
        if (!dr.load(model, arch, err, reserve)) return start_failed(err);
    }
    if (serve && !opt.draft_costs.empty())
        opt.draft_costs_key = strata::spec::draft_costs_key(argc, argv, strata::core::devices_key_text(), opt.draft_costs_key);
    strata::spec::WideCalibResult wide_calib;
    if (strata::spec::wide_copy_enabled() && opt.max_t >= 4 && !selfcheck &&
        (serve || opt.suffix_draft > 0 || opt.lookup_chain > 0 || model.drafts() > 0 || dr.loaded ||
         strata::spec::CopyEditDrafter::copy_index_enabled())) {
        std::string cerr;
        wide_calib = model.calibrate_wide_copy(cerr, cvecs.digest);
        if (!cerr.empty())
            std::fprintf(stderr, "xestrata (%s): wide-copy calibration skipped: %s\n", arch.c_str(), cerr.c_str());
    }
    if (serve) {
        std::vector<int32_t> serve_eos = eos.empty() ? eos_tokens(gguf) : eos;
        if (serve_eos.empty() && is_ernie_arch(arch)) serve_eos = {2, 8};
        if (serve_eos.empty() && model.is_suzume()) serve_eos = model.suzume_eos_tokens();
        return plain_serve(model, opt, arch, serve_eos, profile_save, save_min, cache, folder, cvecs, dr, wide_calib,
                           cli_ps, sp, topo_gen, cli_flex_lambda, cli_flex_alpha, cli_flex_max_tokens);
    }
    const double load_s = std::chrono::duration<double>(Clock::now() - t0).count();
    std::unique_ptr<std::FILE, int (*)(std::FILE*)> dump_file(nullptr, &std::fclose);
    if (!dump_path.empty()) {
        dump_file.reset(std::fopen(dump_path.c_str(), "wb"));
        if (!dump_file) {
            std::fprintf(stderr, "cannot write %s\n", dump_path.c_str());
            return 1;
        }
    }
    std::FILE* const dump = dump_file.get();
    const int T = opt.max_t;
    const int64_t V = model.vocab();
    std::vector<int32_t> out((size_t) std::max(T, strata::spec::kWideCopyMaxTokens) + 2);
    std::vector<float> logits((size_t) T * (size_t) V);
    std::vector<int32_t> produced;
    bool cli_spec_active = false;
    std::function<void(int32_t)> cli_note_token;
    auto emit = [&](int row) -> bool {
        // --spec-follow: produced[i] is the continuation's token i, whatever the model picked
        const size_t at = produced.size();
        const int32_t picked_tok = at < follow.size() ? follow[at] : out[(size_t) row];
        produced.push_back(picked_tok);
        if (cli_note_token && !cli_spec_active) cli_note_token(picked_tok);
        if (dump != nullptr &&
            std::fwrite(logits.data() + (size_t) row * (size_t) V, sizeof(float), (size_t) V, dump) != (size_t) V) {
            std::fprintf(stderr, "cannot write the logits\n");
            return false;
        }
        return true;
    };
    float* lg = dump != nullptr ? logits.data() : nullptr;
    if (model.has_qsa() && (opt.qsa_default_set || arch == "inkling2_loop"))
        model.set_qsa_enabled(opt.qsa_default);
    if (cli_flex_given) {
        std::fprintf(stderr, "xestrata (%s): --flex-lambda/--flex-alpha/--flex-max-tokens require --serve with per-request flex_neg_ids\n",
                     arch.c_str());
        return 2;
    }
    if (cli_wss_scale != 0.0f) {
        bool wss_changed = false;
        if (!model.apply_norm_wss(cli_wss_scale, cli_wss_seed, &wss_changed, err)) {
            std::fprintf(stderr, "xestrata (%s): %s\n", arch.c_str(), err.c_str());
            return 1;
        }
    }
    if (!model.kv_grow_to((int64_t) prompt.size() + n_new + opt.max_t, err)) {
        std::fprintf(stderr, "xestrata (%s): %s\n", arch.c_str(), err.c_str());
        return 1;
    }
    const Clock::time_point t1 = Clock::now();
    int64_t pos = 0;
    // Persistent Exact Prefix Cache (--prefix-cache DIR / XESTRATA_PREFIX_CACHE_DIR) across restarts:
    // restores longest exact prefix < prompt.size() via direct/page-cache-bypass I/O and persists prompt[0..N-1).
    ConversationFolder pc_folder;
    bool pc_on = false;
    if (!prefix_cache_dir.empty() && !model.on_cpu() && cli_wss_scale == 0.0f && prompt.size() >= 2) {
        pc_folder.dir = prefix_cache_dir;
        pc_folder.id = strata::core::conversation_file_identity(opt.gguf) + "|" + kv_name(opt) + "|" +
                       std::to_string(opt.max_cells) + "|" + std::to_string(cvecs.digest) + "|wss0";
        pc_folder.compress = folder.compress;
        std::string pc_err;
        if (pc_folder.open(pc_err)) {
            pc_on = true;
            size_t best_idx = SIZE_MAX;
            int64_t best_len = 0;
            for (size_t i = pc_folder.entries.size(); i-- > 0;) {
                const auto& en = pc_folder.entries[i];
                const int64_t n = (int64_t) en.ids.size();
                if (n > best_len && n < (int64_t) prompt.size() &&
                    std::equal(en.ids.begin(), en.ids.end(), prompt.begin())) {
                    best_idx = i;
                    best_len = n;
                }
            }
            if (best_idx != SIZE_MAX) {
                std::vector<int32_t> loaded_ids;
                strata::core::PlainModel::Snapshot snap;
                std::vector<Checkpoint> loaded_checks;
                if (pc_folder.load(best_idx, loaded_ids, snap, loaded_checks, pc_err) &&
                    model.restore_state(snap, pc_err)) {
                    pos = best_len;
                    std::fprintf(stderr, "xestrata (%s): prefix cache hit: %lld/%zu tokens (direct=%d)\n",
                                 arch.c_str(), (long long) pos, prompt.size(), pc_folder.last_io_direct ? 1 : 0);
                } else if (!pc_err.empty()) {
                    std::fprintf(stderr, "xestrata (%s): prefix cache restore skipped: %s\n", arch.c_str(),
                                 pc_err.c_str());
                }
            }
        } else {
            std::fprintf(stderr, "xestrata (%s): prefix cache unavailable: %s\n", arch.c_str(), pc_err.c_str());
        }
    }
    const strata::kernels::SamplerParams cli_base_sp = sp;
    const int cli_max_pen_n = strata::program::max_phase_penalty_last_n(cli_base_sp, cli_ps);
    const bool cli_penalties = cli_max_pen_n > 0;
    strata::program::SamplingPhase cli_phase =
        strata::program::phase_after_tokens(cli_ps, prompt.data(), prompt.size());
    sp = strata::program::resolve_phase_sampling(cli_base_sp, cli_ps, cli_phase, false, cli_max_pen_n);
    model.set_phase_sampling(cli_base_sp, cli_ps, cli_phase, false, cli_max_pen_n);
    cli_note_token = [&](int32_t tok_id) {
        if (!cli_ps.active() && !cli_base_sp.edt) return;
        cli_phase = strata::program::step_phase(cli_ps, cli_phase, tok_id);
        sp = strata::program::resolve_phase_sampling(cli_base_sp, cli_ps, cli_phase, false, cli_max_pen_n);
        model.set_phase_sampling(cli_base_sp, cli_ps, cli_phase, false, cli_max_pen_n);
    };
    strata::core::NoRepeatNgram cli_no_repeat;
    cli_no_repeat.reset(cli_no_repeat_ngram, (int) V);
    std::vector<uint32_t> cli_mask(cli_no_repeat.active() ? (size_t) cli_no_repeat.words() : 0);
    std::vector<int32_t> cli_seen(prompt.begin(), prompt.end());
    if (cli_no_repeat.active()) cli_no_repeat.ingest(prompt.data(), prompt.size());
    auto cli_apply_constraints = [&]() -> bool {
        if (sp.penalty_last_n > 0) {
            const size_t k = std::min(cli_seen.size(), (size_t) sp.penalty_last_n);
            if (!model.set_history(cli_seen.data() + cli_seen.size() - k, (int) k, err)) return false;
        } else if (cli_penalties) {
            if (!model.set_history(nullptr, 0, err)) return false;
        }
        if (cli_no_repeat.active()) {
            const bool m = cli_no_repeat.fill_after_history(cli_mask.data(), false);
            if (!model.set_allowed(m ? cli_mask.data() : nullptr, err)) return false;
        }
        return true;
    };
    if ((cli_penalties || cli_no_repeat.active()) && !cli_apply_constraints()) {
        std::fprintf(stderr, "xestrata (%s): %s\n", arch.c_str(), err.c_str());
        return 1;
    }
    const int64_t prefill_end = pc_on ? (int64_t) prompt.size() - 1 : (int64_t) prompt.size();
    // the prompt through the batched products (all but nothing left for the windows), else in windows
    if (opt.prompt_chunk > 0 && pos < prefill_end) {
        const int64_t span = prefill_end - pos;
        if (model.prompt(prompt.data() + pos, span, pos, out.data(), pc_on ? nullptr : lg, err)) {
            pos = prefill_end;
            if (!pc_on && !emit(0)) return 1;
        } else if (!err.empty()) {   // (empty: no room for the chunks, the windows below read it)
            std::fprintf(stderr, "xestrata (%s): %s\n", arch.c_str(), err.c_str());
            return 1;
        }
    }
    while (pos < prefill_end) {
        const int n = (int) std::min<int64_t>(T, prefill_end - pos);
        if (!model.forward(prompt.data() + pos, n, pos, out.data(), pc_on ? nullptr : lg, err)) {
            std::fprintf(stderr, "xestrata (%s): %s\n", arch.c_str(), err.c_str());
            return 1;
        }
        pos += n;
        if (!pc_on && pos == (int64_t) prompt.size() && !emit(n - 1)) return 1;
    }
    if (pc_on) {
        // Persist prompt[0 .. N-1) exact prefix state if not already cached at exact length N-1.
        bool already_cached = false;
        for (const auto& en : pc_folder.entries) {
            if ((int64_t) en.ids.size() == prefill_end &&
                std::equal(en.ids.begin(), en.ids.end(), prompt.begin())) {
                already_cached = true;
                break;
            }
        }
        if (!already_cached) {
            strata::core::PlainModel::Snapshot snap;
            std::string pc_err;
            size_t written = 0;
            std::vector<int32_t> prefix_ids(prompt.begin(), prompt.begin() + (std::ptrdiff_t) prefill_end);
            if (model.save_state(prefill_end, snap, pc_err) &&
                pc_folder.save(prefix_ids, snap, {}, written, pc_err)) {
                std::fprintf(stderr, "xestrata (%s): prefix cache saved: %lld tokens (%.1f MiB, direct=%d)\n",
                             arch.c_str(), (long long) prefill_end, (double) written / 1048576.0,
                             pc_folder.last_io_direct ? 1 : 0);
            } else if (!pc_err.empty()) {
                std::fprintf(stderr, "xestrata (%s): prefix cache save skipped: %s\n", arch.c_str(), pc_err.c_str());
            }
        }
        // Evaluate the final prompt token to produce logits for token 0.
        if (!model.forward(prompt.data() + pos, 1, pos, out.data(), lg, err)) {
            std::fprintf(stderr, "xestrata (%s): %s\n", arch.c_str(), err.c_str());
            return 1;
        }
        ++pos;
        if (!emit(0)) return 1;
    }
    const Clock::time_point t2 = Clock::now();
    // with drafts: a window checks them and emits the accepted ones and the token after them
    const bool spec_disabled = opt.spec <= 0 && opt.draft == "off";
    const bool ngram_on = opt.ngram_chain > 0 && dump == nullptr && follow.empty() && model.window_drafts() > 0;
    const bool copy_edit_on = !spec_disabled && dump == nullptr && follow.empty() && model.window_drafts() > 0 &&
                              (strata::spec::CopyEditDrafter::copy_index_enabled() ||
                               strata::spec::CopyEditDrafter::edit_copy_enabled());
    const bool copy_hybrid_on = !spec_disabled && dump == nullptr && follow.empty() && model.window_drafts() > 0 &&
                                strata::spec::HybridDraftController::enabled();
    const bool omega_on = !spec_disabled && dump == nullptr && follow.empty() &&
                          strata::spec::OmegaTreeBuilder::enabled() && model.tree_verify_supported();
    const bool spec = sp.greedy && !cli_penalties && !cli_no_repeat.active() &&
                      (model.drafts() > 0 || ngram_on || (copy_edit_on && opt.max_t >= 2) ||
                       (copy_hybrid_on && opt.max_t >= 2) || omega_on);
    cli_spec_active = spec;
    strata::spec::SuffixDrafter sfx(opt.suffix_draft > 0 ? opt.suffix_draft : 3, 64,
                                    (size_t) opt.max_cells + 4096);
    strata::spec::HybridDraftController hybrid_ctrl;
    strata::spec::NgramChain ngram_chain;
    strata::spec::CopyEditDrafter copy_edit;
    strata::spec::WideCopyController wide_ctrl(wide_calib, std::min(opt.max_t, model.window_drafts() + 1));
    strata::spec::OmegaTreeBuilder omega;
    std::vector<int32_t> ng_ext((size_t) std::max(opt.max_t, strata::spec::kWideCopyMaxTokens) + 2);
    std::vector<int32_t> copy64_buf((size_t) strata::spec::SuffixDrafter::kMaxCopyDrafts + 1, 0);
    if (spec && copy_hybrid_on) {
        sfx.reset();
        sfx.append(prompt.data(), prompt.size());
        sfx.append(produced.back());
        if (strata::spec::SharedNgram8Cache::enabled() &&
            sfx.size() > (size_t) strata::spec::SharedNgram8Cache::kOrder) {
            strata::spec::SharedNgram8Cache::global().ingest(sfx.history().data(), sfx.history().size());
        }
    }
    if (spec && ngram_on) {
        ngram_chain.reset();
        ngram_chain.ingest(prompt.data(), (int64_t) prompt.size());
        ngram_chain.append(produced.back());
    }
    if (spec && copy_edit_on) {
        copy_edit.reset(prompt.data(), prompt.size(), (int) n_new + 64);
        copy_edit.append(produced.back());
    }
    if (spec && omega_on) {
        omega.reset(prompt.data(), prompt.size());
        omega.observe_committed(produced.back());
    }
    if (spec && (int64_t) produced.size() < n_new && !at_eos(produced.back()) &&
        !model.spec_start(produced.back(), pos, err, model.drafts() == 0)) {
        std::fprintf(stderr, "xestrata (%s): %s\n", arch.c_str(), err.c_str());
        return 1;
    }
    const std::vector<int32_t> stop = stop_eos ? eos : std::vector<int32_t>();
    while ((int64_t) produced.size() < n_new && !at_eos(produced.back())) {
        if (spec) {
            const auto round_t0 = Clock::now();
            int n_emit = 0;
            const size_t at = produced.size();   // the continuation's tokens after the pending one
            // every window, the last ones too: n_new ends with the continuation and a window emits at most rem rows,
            // so the window's picks always have the continuation's tokens to stand in for them
            const bool forced = !follow.empty();
            const int64_t rem = n_new - (int64_t) produced.size();
            const int room_rows = (int) std::min<int64_t>(rem, opt.max_cells - pos);
            const int wd = std::min(model.window_drafts(), std::max(0, opt.max_t - 1));
            strata::spec::CopyEditDrafter::Proposal ce;
            if (copy_edit_on && !forced && wd > 0 && room_rows > 1) {
                ce = copy_edit.propose(wd, strata::spec::kWideCopyMaxTokens - 1);
            }
            strata::spec::SuffixDrafter::CopyProposal copy_prop;
            strata::spec::HybridDraftController::Decision hdec;
            bool used_hybrid_copy = false;
            if (copy_hybrid_on && !forced && wd > 0 && room_rows > 1) {
                copy_prop = sfx.propose_copy(strata::spec::SuffixDrafter::kMaxCopyDrafts, copy64_buf.data());
                strata::spec::SharedNgram8Cache::global().fallback_propose(
                    sfx.history(), strata::spec::SuffixDrafter::kMaxCopyDrafts, copy64_buf.data(), copy_prop.n,
                    copy_prop.match_len, copy_prop.contiguous);
                if (hybrid_ctrl.paused()) hybrid_ctrl.record_shadow(copy64_buf.data(), copy_prop.n);
                if (copy_prop.n > 0 && !(ce.is_edit && !ce.tokens.empty())) {
                    const std::vector<int32_t>& mtp_d = model.pending_drafts();
                    strata::spec::HybridDraftController::Request hreq;
                    hreq.neural_kind = model.drafts() > 0 ? strata::spec::DrafterKind::Mtp
                                                          : strata::spec::DrafterKind::None;
                    hreq.neural_t = std::min(opt.max_t, (int) mtp_d.size() + 1);
                    hreq.copy_k = copy_prop.n;
                    hreq.copy_match = copy_prop.match_len;
                    hreq.copy_contiguous = copy_prop.contiguous;
                    hreq.max_verify_rows = std::min(strata::spec::SuffixDrafter::kMaxCopyRows, room_rows);
                    hreq.neural_already_ran = !mtp_d.empty();
                    hreq.is_greedy = sp.greedy || sp.temperature <= 0.0f;
                    hdec = hybrid_ctrl.decide(model.draft_policy(), hreq);
                    const bool agree_ok = mtp_d.empty() || copy64_buf[0] == mtp_d[0];
                    if (hdec.use_copy && agree_ok) {
                        used_hybrid_copy = true;
                    } else {
                        hdec.use_copy = false;
                        hdec.skip_neural = false;
                    }
                }
            }
            const bool used_ce = !used_hybrid_copy && !ce.tokens.empty();
            int ng_cnt = 0, ng_match = 0;
            if (ngram_on && !used_hybrid_copy && !used_ce && !forced && wd > 0 && room_rows > 1) {
                const std::vector<int32_t>& d = model.pending_drafts();
                const int nd = std::min((int) d.size(), wd);
                const int room_ext = std::min(opt.ngram_chain, wd - nd);
                if (room_ext > 0) {
                    if (nd > 0) std::copy(d.begin(), d.begin() + nd, ng_ext.begin());
                    const int k = ngram_chain.propose_after(d.data(), nd, room_ext, ng_ext.data() + nd, &ng_match);
                    if (k > 0) ng_cnt = nd + k;
                }
            }
            int wide_W = 0;
            if (used_hybrid_copy && hdec.window_rows > opt.max_t && room_rows > opt.max_t) {
                wide_W = hdec.window_rows;
            } else if (used_ce && room_rows > opt.max_t) {
                wide_W = ce.is_edit
                    ? wide_ctrl.choose_edit_width((int) ce.tokens.size(), ce.first_edit, copy_edit.edit_hit_rate(),
                                                  copy_edit.edit_last_hit(), room_rows)
                    : wide_ctrl.choose_copy_width((int) ce.tokens.size(), room_rows);
            }
            bool ran_wide = false;
            bool ran_tree = false;
            int drafted_rows = 0;
            if (wide_W > opt.max_t) {
                const int32_t* wptr = used_hybrid_copy ? copy64_buf.data() : ce.tokens.data();
                const int wlen = used_hybrid_copy ? copy_prop.n : (int) ce.tokens.size();
                const int n_wide = std::min(wlen, wide_W - 1);
                if (!model.spec_step_wide(wptr, n_wide, stop, rem, out.data(), n_emit, err,
                                          (used_hybrid_copy && hdec.skip_neural) || model.drafts() == 0)) {
                    std::fprintf(stderr, "xestrata (%s): %s\n", arch.c_str(), err.c_str());
                    return 1;
                }
                ran_wide = true;
                drafted_rows = n_wide;
            } else {
                const int ext_cnt = used_hybrid_copy ? std::min(copy_prop.n, std::min(wd, hdec.window_rows - 1))
                                  : used_ce          ? std::min((int) ce.tokens.size(), wd)
                                                     : ng_cnt;
                const int32_t* ext_ptr = used_hybrid_copy ? copy64_buf.data()
                                       : used_ce          ? ce.tokens.data()
                                                          : (ng_cnt > 0 ? ng_ext.data() : nullptr);
                const int ext_match = used_hybrid_copy ? copy_prop.match_len
                                    : used_ce          ? ce.match_len
                                                       : ng_match;
                if (omega_on && !forced && !used_hybrid_copy && room_rows > 1) {
                    const std::vector<int32_t>& mtp_d = model.pending_drafts();
                    const int32_t* prim = !mtp_d.empty() ? mtp_d.data() : ext_ptr;
                    const int n_prim = !mtp_d.empty() ? std::min((int) mtp_d.size(), wd) : ext_cnt;
                    const int32_t* alt = (!mtp_d.empty() && ext_cnt > 0) ? ext_ptr : nullptr;
                    const int n_alt = alt != nullptr ? ext_cnt : 0;
                    strata::spec::SpecTree tree;
                    omega.build(tree, produced.back(), prim, n_prim, nullptr, alt, n_alt,
                                std::min(opt.max_t, wd + 1), room_rows - 1);
                    if (tree.has_branches()) {
                        strata::spec::SpecTree::WalkResult walk;
                        if (!model.spec_step_tree(tree, stop, rem, out.data(), n_emit, walk, err,
                                                  model.drafts() == 0)) {
                            std::fprintf(stderr, "xestrata (%s): %s\n", arch.c_str(), err.c_str());
                            return 1;
                        }
                        omega.observe_walk(walk, tree.n_nodes - tree.trunk_len);
                        ran_tree = true;
                        drafted_rows = tree.n_nodes - 1;
                    }
                }
                if (!ran_tree) {
                    const bool ext_only_step =
                        (used_hybrid_copy && hdec.skip_neural) || (model.drafts() == 0 && ext_cnt > 0);
                    if (!model.spec_step(stop, rem, out.data(), n_emit, lg, err,
                                         forced ? follow.data() + at : nullptr, ext_ptr, ext_cnt, ext_match,
                                         ext_only_step)) {
                        std::fprintf(stderr, "xestrata (%s): %s\n", arch.c_str(), err.c_str());
                        return 1;
                    }
                    drafted_rows = ext_cnt;
                }
            }
            const double pass_ms = std::chrono::duration<double, std::milli>(Clock::now() - round_t0).count();
            if (copy_hybrid_on) {
                sfx.append(out.data(), (size_t) n_emit);
                sfx.note_accepted(used_hybrid_copy ? std::max(0, n_emit - 1) : 0);
                if (!used_hybrid_copy && hybrid_ctrl.paused()) {
                    hybrid_ctrl.check_shadow_resume(out.data(), n_emit);
                }
                hdec.use_copy = used_hybrid_copy;
                hdec.window_rows = ran_wide ? (drafted_rows + 1) : std::min(opt.max_t, drafted_rows + 1);
                hybrid_ctrl.observe(model.draft_policy(), hdec, std::max(0, n_emit - 1),
                                    used_hybrid_copy ? copy_prop.match_len : 0, pass_ms);
            }
            if (ngram_on) ngram_chain.ingest(out.data(), n_emit);
            if (copy_edit_on) {
                copy_edit.append(out.data(), (size_t) n_emit);
                if (used_ce) {
                    copy_edit.observe(std::max(0, n_emit - 1), drafted_rows, ce);
                    wide_ctrl.observe(ran_wide ? (drafted_rows + 1) : std::min(opt.max_t, drafted_rows + 1),
                                      std::max(0, n_emit - 1), drafted_rows, ce.is_edit, pass_ms);
                } else {
                    wide_ctrl.note_non_copy();
                }
            }
            if (omega_on) omega.observe_committed(out.data(), (size_t) n_emit);
            for (int j = 0; j < n_emit; ++j)
                if (!emit(j)) return 1;
            pos = strata::core::coupled_window_next_pos(pos, std::max(0, n_emit - 1));
            continue;
        }
        const int32_t x = produced.back();
        if (cli_penalties || cli_no_repeat.active()) {
            cli_seen.push_back(x);
            cli_no_repeat.append(x);
            if (!cli_apply_constraints()) {
                std::fprintf(stderr, "xestrata (%s): %s\n", arch.c_str(), err.c_str());
                return 1;
            }
        }
        if (!model.forward(&x, 1, pos, out.data(), lg, err)) {
            std::fprintf(stderr, "xestrata (%s): %s\n", arch.c_str(), err.c_str());
            return 1;
        }
        ++pos;
        if (!emit(0)) return 1;
    }
    const Clock::time_point t3 = Clock::now();
    if (spec && copy_hybrid_on && strata::spec::SharedNgram8Cache::enabled() &&
        sfx.size() > (size_t) strata::spec::SharedNgram8Cache::kOrder) {
        strata::spec::SharedNgram8Cache::global().ingest(sfx.history().data(), sfx.history().size());
    }
    model.flush_pcie_auto();
    if (const std::string ca = model.idle_arena_report(); !ca.empty())
        std::fprintf(stderr, "xestrata (%s): %s\n", arch.c_str(), ca.c_str());
    if (!profile_save.empty() && !model.save_profile(profile_save, err)) {
        std::fprintf(stderr, "xestrata (%s): %s\n", arch.c_str(), err.c_str());
        return 1;
    }
    std::printf("tokens: ");
    for (size_t i = 0; i < produced.size(); ++i) std::printf(i ? ",%d" : "%d", produced[i]);
    std::printf("\n");
    const double pp = std::chrono::duration<double>(t2 - t1).count(), tg = std::chrono::duration<double>(t3 - t2).count();
    const int64_t routed = model.hits() + model.misses();
    std::fprintf(stderr, "xestrata (%s): load %.1f s, prompt %zu tokens %.2f s (%.1f tok/s), %zu generated %.2f s (%.2f tok/s); "
                         "VRAM tier %lld of %lld slots filled, %.1f%% of routed experts hit, %lld swaps\n",
                 arch.c_str(), load_s, prompt.size(), pp, (double) prompt.size() / pp, produced.size() - 1, tg,
                 (double) (produced.size() - 1) / (tg > 0 ? tg : 1), (long long) model.resident(),
                 (long long) model.slots(), routed > 0 ? 100.0 * (double) model.hits() / (double) routed : 0.0,
                 (long long) model.swaps());
    if (!model.on_cpu())
        std::fprintf(stderr, "xestrata (%s): below the VRAM tier: %lld routed entries read over PCIe; experts taken "
                             "from RAM %lld, from the files %lld (%.1f MB)\n", arch.c_str(), (long long) model.offloaded(),
                     (long long) model.ram_reads(), (long long) model.file_reads(), (double) model.file_read_bytes() / 1e6);
    if (model.ram_adapts() > 0)
        std::fprintf(stderr, "xestrata (%s): %lld experts moved into the RAM copy in the places of unused ones, %lld of "
                             "them out of a stage buffer (XESTRATA_RAM_ADAPT)\n", arch.c_str(),
                     (long long) model.ram_adapts(), (long long) model.ram_staged());
    if (model.spec_windows() > 0)
        std::fprintf(stderr, "xestrata (%s): %lld windows checked %lld drafts, accepted %lld (%.1f%%), %.2f tokens a window; "
                             "a window %.2f ms, its drafts %.2f ms\n",
                     arch.c_str(), (long long) model.spec_windows(), (long long) model.spec_drafted(),
                     (long long) model.spec_accepted(),
                     model.spec_drafted() > 0 ? 100.0 * (double) model.spec_accepted() / (double) model.spec_drafted() : 0.0,
                     (double) (model.spec_accepted() + model.spec_windows()) / (double) model.spec_windows(),
                     model.spec_ms_check() / (double) model.spec_windows(),
                     model.spec_ms_draft() / (double) model.spec_windows());
    if (model.pl_gate().started() > 0)
        std::fprintf(stderr, "xestrata (%s): --pipeline-windows 2: %lld guessed windows, %lld held; a guess starts at an "
                             "estimate of %.2f\n", arch.c_str(), (long long) model.pl_gate().started(),
                     (long long) model.pl_gate().held(), model.pl_gate().threshold(false));
    if (const std::string qp = model.qsa_scan_profile_report(); !qp.empty())
        std::fprintf(stderr, "xestrata (%s): %s\n", arch.c_str(), qp.c_str());
    if (model.is_ernie() && (opt.ernie_profile || strata::env_auto("PROMPT_PROFILE") == 1)) model.ernie_print_profile();
    return 0;
}

}  // namespace strata::program
