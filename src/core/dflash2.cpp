// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/core/dflash2.cpp - see include/strata/core/dflash2.hpp.  The drafter over XeStrata's GPU operations
// (strata/core/gpu.hpp): one in-order stream, one graph per context-row count, the host stages the positions and the
// rope tables (no device FP64).  The ring log rebuilds a resumed conversation's window from the logged activation
// rows with the same kernels, so the rebuilt K/V bytes are those of the original update.
#include "strata/core/dflash2.hpp"

#include "strata/core/native_head.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/weights.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/dflash2.hpp"
#include "strata/kernels/draft_head.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/platform/env.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace strata::kernels {
void df2_select_path_cutoff(float min_p);
}  // namespace strata::kernels

namespace strata::core {
namespace {

float df2_path_cutoff_env() {
    const char* e = strata::env_get("DF2_PATH_MIN_P");
    if (e == nullptr || e[0] == '\0') return 0.0f;   // host DraftPolicy::block_window prices all block drafts
    char* end = nullptr;
    errno = 0;
    const float v = std::strtof(e, &end);
    if (end == e || *end != '\0' || errno != 0 || v <= 0.0f) return 0.0f;
    return std::min(v, 0.99f);
}

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

// A number of the pack's index or of a setting, read whole: text that is not one fails, where atoi took the digits up
// to the first other character, and 0 for none.
bool read_int(const char* s, int64_t& v) {
    char* end = nullptr;
    errno = 0;
    v = std::strtoll(s, &end, 10);
    return end != s && *end == '\0' && errno == 0;
}

bool read_int(const char* s, int& v) {
    int64_t w = 0;
    if (!read_int(s, w) || w < INT_MIN || w > INT_MAX) return false;
    v = (int) w;
    return true;
}

bool read_float(const char* s, float& v) {
    char* end = nullptr;
    errno = 0;
    v = std::strtof(s, &end);
    return end != s && *end == '\0' && errno == 0;
}

// The index's comma-separated list of tap layers ("3,11,19,"; a trailing comma is allowed).
bool read_int_list(const char* s, std::vector<int>& out) {
    out.clear();
    for (const char* q = s; *q != '\0';) {
        char* end = nullptr;
        errno = 0;
        const long long v = std::strtoll(q, &end, 10);
        if (end == q || errno != 0 || v < INT_MIN || v > INT_MAX || (*end != ',' && *end != '\0')) return false;
        out.push_back((int) v);
        q = *end == ',' ? end + 1 : end;
    }
    return true;
}

// A tensor's line of the index: "t <name> <dtype> <rows> <cols> <offset> <bytes>".
bool read_tensor_line(const std::string& line, char (&name)[256], char (&dtype)[64], int64_t (&v)[4]) {
    char n[4][32];
    if (std::sscanf(line.c_str(), "t %255s %63s %31s %31s %31s %31s", name, dtype, n[0], n[1], n[2], n[3]) != 6)
        return false;
    for (int k = 0; k < 4; ++k)
        if (!read_int(n[k], v[k])) return false;
    return true;
}

}  // namespace

Dflash2Drafter::~Dflash2Drafter() { release(); }

void Dflash2Drafter::release() {
    if (device_ < 0) return;
    {
        const OnDevice on_device(device_);
        if (cs_) strata::gpu::stream_sync(cs_);
        for (auto& shape : exec_) for (auto& e : shape)
            if (e) { strata::gpu::graph_destroy(e); e = nullptr; }
        strata::gpu::free(blob_);
        strata::gpu::free(slab_);
        strata::gpu::free(logits_);
        if (!dhead_shared_) {
            // the subset's rows and ids are the DraftSubset's (it frees them); a raw bind's vocab is ours, a host
            // bind's the engine's
            if (dvocab_ && !subset_ && !vocab_borrowed_) strata::gpu::free(const_cast<int32_t*>(dvocab_));
        }
        subset_.reset();
        host_subset_.reset();
        head_int4_.reset();
        if (cb_owned_) {
            strata::gpu::free(d_pred_cb_);
            strata::gpu::free(d_succ_cb_);
        }
        strata::gpu::free(iq_sub_codes_);
        strata::gpu::free(iq_sub_scale_);
        strata::gpu::free(h_logq_);
        strata::gpu::free(h_logd_);
        strata::gpu::free(h_meta_);
        strata::gpu::free(h_out_);
        strata::gpu::free(h_draw_);
        strata::gpu::free(h_dists_);
        if (cs_) strata::gpu::stream_destroy(cs_);
    }
    device_ = -1;
    cs_ = nullptr;
    blob_ = slab_ = nullptr;
    logits_ = nullptr;
    h_logq_ = nullptr;
    h_logd_ = nullptr;
    h_meta_ = nullptr;
    h_out_ = nullptr;
    d_draw_ = nullptr;
    h_draw_ = nullptr;
    d_dists_ = nullptr;
    h_dists_ = nullptr;
    n_draft_dists_ = 0;
    emb_mask_ = nullptr;
    dvocab_ = nullptr;
    head_w_ = nullptr;
    iq_sub_codes_ = nullptr;
    iq_sub_scale_ = nullptr;
    d_pred_cb_ = nullptr;
    d_succ_cb_ = nullptr;
    cb_row_bytes_ = 0;
    cb_rows_ = 0;
    cb_owned_ = false;
    compact_cb_active_ = false;
    zero_copy_head_ = false;
    synced_subset_epoch_ = 0;
    host_pred_cb_.clear();
    host_pred_cb_.shrink_to_fit();
    host_succ_cb_.clear();
    host_succ_cb_.shrink_to_fit();
    cb_tok_to_slot_.clear();
    cb_tok_to_slot_.shrink_to_fit();
    vocab_borrowed_ = dhead_shared_ = bound_ = sel_q4_ = causal_ = head_uses_xf_ = ctx_pending_ = false;
    shared_ = SharedHead{};
    embed_ = nullptr;
    host_embed_ = nullptr;
    head_fn_ = nullptr;
    tensors_.clear();
    tensors_.shrink_to_fit();
    taps_.clear();
    vram_ = 0;
    graph_taps_ = nullptr;
    have_ctx_ = 0;
    ndraft_ = kDrafts;
    block_rows_ = capacity_rows_ = kRows;
    history_ = DraftRingHistory{};
    pend_pos0_ = -1;
    pend_n_ = 0;
    log_on_ = true;
}

uint64_t Dflash2Drafter::ram_bytes() const {
    if (device_ < 0) return 0;
    uint64_t b = meta_bytes() + (uint64_t) N_ * 4 + 64 * sizeof(int32_t) + ring_log_bytes() + ring_stash_bytes() +
                 host_pred_cb_.size() + host_succ_cb_.size();
    if (h_logq_ != nullptr) b += (uint64_t) capacity_rows_ * N_ + (uint64_t) capacity_rows_ * (N_ / 32) * 4;
    return b;
}

bool Dflash2Drafter::compact_cb_enabled() {
    return strata::env_auto("DF2_COMPACT_CB") != 0;
}

const Dflash2Drafter::Tensor& Dflash2Drafter::find(const std::string& name) const {
    for (const Tensor& t : tensors_)
        if (t.name == name) return t;
    throw std::runtime_error("dflash2: tensor " + name + " is missing from the pack");
}

bool Dflash2Drafter::read_shape(const std::string& path, PackShape& shape, std::string& err) {
    std::unique_ptr<std::FILE, int (*)(std::FILE*)> f(std::fopen(path.c_str(), "rb"), &std::fclose);
    if (f == nullptr) { err = "dflash2: cannot open " + path; return false; }
    uint32_t hdr[3];
    if (std::fread(hdr, 4, 3, f.get()) != 3 || std::memcmp(hdr, "DF2P", 4) != 0 || hdr[1] != 1 || hdr[2] > (64u << 20)) {
        err = "dflash2: " + path + " is not a DF2P v1 pack";
        return false;
    }
    std::string index(hdr[2], ' ');
    if (std::fread(index.data(), 1, hdr[2], f.get()) != hdr[2]) { err = "dflash2: the pack's index is cut short"; return false; }
    shape = PackShape{};
    const bool compact_cb = compact_cb_enabled();
    uint64_t packed_bytes = 0;
    for (size_t i = 0; i < index.size();) {
        const size_t j = index.find('\n', i);
        if (j == std::string::npos) break;
        const std::string line = index.substr(i, j - i);
        i = j + 1;
        char a[256], b[64], c[256];
        int64_t v[4];
        bool ok = true;
        if (std::sscanf(line.c_str(), "cfg %63s %255s", b, c) == 2) {
            const std::string key = b;
            if (key == "hidden") ok = read_int(c, shape.hidden);
            else if (key == "vocab") ok = read_int(c, shape.vocab);
            else if (key == "taps") ok = read_int_list(c, shape.taps);
            else if (key == "causal") { int cv = 0; ok = read_int(c, cv); shape.causal = cv != 0; }
        } else if (read_tensor_line(line, a, b, v)) {
            const std::string tname = a;
            if (compact_cb && tname.find("_codebook") != std::string::npos) {
                // Kept in host RAM; compact subset rows are accounted for in bind_bytes().
            } else {
                packed_bytes = (packed_bytes + 255ull) & ~255ull;
                packed_bytes += (uint64_t) v[3];
            }
            if (!compact_cb) shape.bytes = std::max<uint64_t>(shape.bytes, (uint64_t) v[2] + (uint64_t) v[3]);
        } else if (line.starts_with("t ")) {
            ok = false;
        }
        if (!ok) {
            err = "dflash2: " + path + " has a bad line in its index: ";
            err += line;
            return false;
        }
    }
    if (compact_cb) shape.bytes = packed_bytes;
    if (shape.taps.empty() || shape.hidden <= 0) { err = "dflash2: " + path + " has no taps in its index"; return false; }
    return true;
}

void Dflash2Drafter::set_capacity_rows(int rows) {
    if (device_ >= 0 || (rows != kRows && rows != kMaxRows))
        throw std::invalid_argument("dflash2: capacity must be 8 or 16, set before load");
    requested_capacity_rows_ = rows;
}

bool Dflash2Drafter::load(const std::string& path, int device, std::string& err) {
    device_ = device;
    capacity_rows_ = requested_capacity_rows_;
    // a failure below must not leave what it took: the caller's drop releases only a loaded drafter, so return
    // the pack's VRAM, the work buffers and the stream here on any error past this point
    bool loaded = false;
    struct OnFail {
        Dflash2Drafter* d;
        bool* ok;
        ~OnFail() { if (!*ok) d->release(); }
    } on_fail{this, &loaded};
    const OnDevice on_device(device_);
    std::unique_ptr<std::FILE, int (*)(std::FILE*)> f(std::fopen(path.c_str(), "rb"), &std::fclose);
    if (f == nullptr) { err = "dflash2: cannot open " + path; return false; }
    uint32_t hdr[3];
    if (std::fread(hdr, 4, 3, f.get()) != 3 || std::memcmp(hdr, "DF2P", 4) != 0 || hdr[1] != 1) {
        err = "dflash2: " + path + " is not a DF2P v1 pack";
        return false;
    }
    std::string index(hdr[2], ' ');
    if (std::fread(index.data(), 1, hdr[2], f.get()) != hdr[2]) { err = "dflash2: the pack's index is cut short"; return false; }
    const long data_off = 12 + (long) hdr[2];
    uint64_t total = 0;
    for (size_t i = 0; i < index.size();) {
        const size_t j = index.find('\n', i);
        if (j == std::string::npos) break;
        const std::string line = index.substr(i, j - i);
        i = j + 1;
        char a[256], b[64], c[256];
        int64_t v[4];
        bool ok = true;
        if (std::sscanf(line.c_str(), "cfg %63s %255s", b, c) == 2) {
            const std::string key = b;
            if (key == "hidden") ok = read_int(c, N_);
            else if (key == "layers") ok = read_int(c, L_);
            else if (key == "heads") ok = read_int(c, NH_);
            else if (key == "kv_heads") ok = read_int(c, NKV_);
            else if (key == "head_dim") ok = read_int(c, HD_);
            else if (key == "inter") ok = read_int(c, I_);
            else if (key == "window") ok = read_int(c, window_);
            else if (key == "rope_theta") ok = read_float(c, theta_);
            else if (key == "eps") ok = read_float(c, eps_);
            else if (key == "conv_group") ok = read_int(c, group_);
            else if (key == "rank") ok = read_int(c, rank_);
            else if (key == "mask_token") ok = read_int(c, mask_token_);
            else if (key == "vocab") ok = read_int(c, vocab_);
            else if (key == "taps") ok = read_int_list(c, taps_);
            else if (key == "causal") { int cv = 0; ok = read_int(c, cv); causal_ = cv != 0; }
        } else if (read_tensor_line(line, a, b, v)) {
            Tensor t;
            t.name = a; t.dtype = b; t.rows = v[0]; t.cols = v[1]; t.off = (uint64_t) v[2]; t.bytes = (uint64_t) v[3];
            tensors_.push_back(t);
            total = std::max(total, t.off + t.bytes);
        } else if (line.starts_with("t ")) {
            ok = false;
        }
        if (!ok) {
            err = "dflash2: " + path + " has a bad line in its index: ";
            err += line;
            return false;
        }
    }
    // what the kernels take (kernels/dflash2.hpp): (32 query, 8 K/V) or (16 query, 2 K/V) heads of 128, a rank-256
    // selector, products of a multiple of 512 inputs, a hidden of at most 4096 (df2_conv_rms_quant), at most 8 layers
    // (the rings), and the whole vocabulary in one top-k (4096 x kDf2TopBlocks).
    const bool heads_ok = HD_ == 128 && ((NH_ == 32 && NKV_ == 8) || (NH_ == 16 && NKV_ == 2));
    const char* bad = tensors_.empty() ? "no tensors"
                    : !heads_ok ? "not (32, 8) or (16, 2) query and K/V heads of 128"
                    : rank_ != 256 ? "a selector rank other than 256"
                    : N_ < 512 || N_ > 4096 || N_ % 512 != 0 ? "a hidden size the kernels do not take"
                    : I_ <= 0 || I_ % 512 != 0 ? "an FFN width the kernels do not take"
                    : group_ != 16 ? "a conv group other than 16"
                    : L_ < 1 || L_ > 8 ? "more layers than the rings take"
                    : window_ + 16 > kRing ? "a window longer than the ring"
                    : taps_.empty() || (taps_.size() * (size_t) N_) % 512 != 0 ? "no taps"
                    : vocab_ > (int64_t) 4096 * strata::kernels::kDf2TopBlocks ? "a vocabulary larger than the top-k takes"
                    : nullptr;
    if (bad != nullptr) {
        err = std::string("dflash2: the pack's shape is not one this engine's kernels take: ") + bad;
        return false;
    }
    in_max_ = std::max({(int) taps_.size() * N_, I_, NH_ * HD_, N_});
    if (cs_ == nullptr) cs_ = strata::gpu::stream_create();
    if (cs_ == nullptr) { err = "dflash2: the drafter's stream"; return false; }
    const bool compact_cb = compact_cb_enabled();
    std::vector<uint64_t> file_offs;
    file_offs.reserve(tensors_.size());
    if (compact_cb) {
        total = 0;
        for (Tensor& t : tensors_) {
            file_offs.push_back(t.off);
            if (t.name.find("_codebook") != std::string::npos) {
                t.off = ~uint64_t{0};
            } else {
                total = (total + 255ull) & ~255ull;
                t.off = total;
                total += t.bytes;
            }
        }
    } else {
        for (const Tensor& t : tensors_) file_offs.push_back(t.off);
    }
    if (!strata::gpu::alloc_device(&blob_, total)) {
        err = "dflash2: the pack does not fit in VRAM (" + std::to_string(total >> 20) + " MiB)";
        return false;
    }
    vram_ += total;
    uint64_t max_bytes = 0;
    for (const Tensor& t : tensors_) {
        if (!compact_cb || t.name.find("_codebook") == std::string::npos) max_bytes = std::max(max_bytes, t.bytes);
    }
    std::vector<uint8_t> stage(max_bytes);
    uint8_t* tmp = nullptr;
    if (!strata::gpu::alloc_device(&tmp, max_bytes)) { err = "dflash2: upload scratch"; return false; }
    struct TmpFree { uint8_t* p; ~TmpFree() { strata::gpu::free(p); } } tmp_free{tmp};
    for (size_t ti = 0; ti < tensors_.size(); ++ti) {
        const Tensor& t = tensors_[ti];
        const uint64_t foff = file_offs[ti];
#if defined(_WIN32)
        _fseeki64(f.get(), data_off + (long long) foff, SEEK_SET);
#else
        fseeko(f.get(), data_off + (off_t) foff, SEEK_SET);
#endif
        const bool codebook = t.name.find("_codebook") != std::string::npos;
        if (compact_cb && codebook) {
            if (t.dtype == "q4_0") sel_q4_ = true;
            if (t.rows <= 0 || (t.bytes % (uint64_t) t.rows) != 0) {
                err = "dflash2: malformed selector codebook geometry";
                return false;
            }
            cb_row_bytes_ = (size_t) (t.bytes / (uint64_t) t.rows);
            cb_rows_ = t.rows;
            std::vector<uint8_t>& dst_host =
                (t.name.find("predecessor") != std::string::npos) ? host_pred_cb_ : host_succ_cb_;
            dst_host.resize((size_t) t.bytes);
            if (std::fread(dst_host.data(), 1, (size_t) t.bytes, f.get()) != (size_t) t.bytes) {
                err = "dflash2: the pack is shorter than its index";
                return false;
            }
            continue;
        }
        if (std::fread(stage.data(), 1, t.bytes, f.get()) != t.bytes) { err = "dflash2: the pack is shorter than its index"; return false; }
        if (t.dtype == "q4_0" && codebook) {
            sel_q4_ = true;   // the converted pack: Q4_0 rows in block order, the select kernel dequantizes them
            if (!strata::gpu::copy(blob_ + t.off, stage.data(), t.bytes)) { err = "dflash2: codebook upload"; return false; }
        } else if (t.dtype == "q4_0") {   // ggml Q4_0 blocks -> the tiled nibble plane, then the d plane (same total bytes)
            if (!strata::gpu::copy(tmp, stage.data(), t.bytes)) { err = "dflash2: weight upload"; return false; }
            strata::kernels::df2_q4_tile(tmp, blob_ + t.off, blob_ + t.off + (uint64_t) t.rows * (uint64_t) t.cols / 2,
                                         (int) t.cols, t.rows * t.cols / 32, cs_);
            if (!strata::gpu::stream_sync(cs_)) { err = "dflash2: weight tiling"; return false; }
        } else if (t.dtype == "q8_0") {
            if (!strata::gpu::copy(tmp, stage.data(), t.bytes)) { err = "dflash2: weight upload"; return false; }
            strata::kernels::df2_q8_tile(tmp, blob_ + t.off, blob_ + t.off + (uint64_t) t.rows * (uint64_t) t.cols,
                                         (int) t.cols, t.rows * t.cols / 32, cs_);
            if (!strata::gpu::stream_sync(cs_)) { err = "dflash2: weight tiling"; return false; }
        } else {
            if (!strata::gpu::copy(blob_ + t.off, stage.data(), t.bytes)) { err = "dflash2: tensor upload"; return false; }
        }
    }
    std::fprintf(stderr, "xestrata dflash2: %s pack, %d layers, taps", sel_q4_ ? "Q4_0 + Q4_0 selector" : "Q4_0/Q8_0", L_);
    for (int l : taps_) std::fprintf(stderr, " %d", l);
    std::fprintf(stderr, ", window %d\n", window_);
    strata::kernels::df2_select_path_cutoff(df2_path_cutoff_env());
    loaded = alloc(err);
    return loaded;
}

bool Dflash2Drafter::alloc(std::string& err) {
    // One device allocation for the work buffers, the rings and the rebuild scratch: the host cost of a launch grows
    // with the number of live device allocations (the Arc A-series measurement, upstream 903badd90).
    size_t slab_bytes = 0;
    uint8_t* slab = nullptr;
    auto dev = [&](auto** p, size_t n) {
        using T = std::remove_pointer_t<std::remove_reference_t<decltype(*p)>>;
        const size_t off = slab_bytes;
        slab_bytes += (n * sizeof(T) + 255) & ~(size_t) 255;
        if (slab != nullptr) *p = reinterpret_cast<T*>(slab + off);
        return true;
    };
    kv_f16_ = strata::kernels::df2_kv_f16_enabled();
    const size_t ring_elem_bytes = kv_f16_ ? sizeof(uint16_t) : sizeof(float);
    const size_t B = (size_t) capacity_rows_;
    const size_t rb_cap = (size_t) kRing + capacity_rows_;
    auto carve = [&]() {
        bool ok = dev(&d_meta_, (size_t) meta_ints() + table_floats() + N_) && dev(&d_out_, 64) &&
              dev(&d_draw_, 1) && dev(&d_dists_, (size_t) (capacity_rows_ - 1)) && dev(&emb_mask_, N_) &&
              dev(&xq_, strata::kernels::native_q8_1_rows_bytes(N_, capacity_rows_) + 4096) &&
              dev(&xqp_, (size_t) in_max_ * capacity_rows_ + 4096) && dev(&xdp_, (size_t) in_max_ / 32 * capacity_rows_ + 64) &&
              dev(&xqc_, (size_t) in_max_ * capacity_rows_ + 4096) && dev(&xdc_, (size_t) in_max_ / 32 * capacity_rows_ + 64) &&
              dev(&fcy_, B * N_) && dev(&kc_, (size_t) L_ * B * NKV_ * HD_) && dev(&vc_, (size_t) L_ * B * NKV_ * HD_) && dev(&h_, B * N_) &&
              dev(&xn_, B * N_) && dev(&dyn_, B * (size_t) (N_ / 4)) && dev(&q_, B * NH_ * HD_) && dev(&qn_, B * NH_ * HD_) &&
              dev(&k_, B * NKV_ * HD_) && dev(&v_, B * NKV_ * HD_) && dev(&kblk_, B * NKV_ * HD_) && dev(&o_, B * N_) &&
              dev(&gate_, B * I_) && dev(&up_, B * I_) && dev(&mlp_, B * N_) &&
              dev(&part_, (size_t) strata::kernels::kDf2PartChunks * (size_t) NKV_ * (size_t) capacity_rows_ *
                          (size_t) (NH_ / NKV_) * 130) && dev(&fn_, B * N_) &&
              dev(&topval_, (size_t) (capacity_rows_ - 1) * 16) && dev(&toptok_, (size_t) (capacity_rows_ - 1) * 16) &&
              dev(&hsel_, B * rank_) &&
              dev(&topscratch_, (size_t) (capacity_rows_ - 1) * strata::kernels::kDf2TopBlocks * strata::kernels::kDf2TopK * 2) &&
              dev(&tag_, (size_t) kRing);
        for (int l = 0; ok && l < L_; ++l)
            ok = dev(&kring_[l], (size_t) kRing * NKV_ * HD_ * ring_elem_bytes) &&
                 dev(&vring_[l], (size_t) kRing * NKV_ * HD_ * ring_elem_bytes);
        ok = ok && dev(&rb_q_, rb_cap * N_) && dev(&rb_d_, rb_cap * (N_ / 32)) && dev(&rb_pos_, rb_cap);
        return ok;
    };
    carve();
    const size_t slab_total = slab_bytes;
    if (!strata::gpu::alloc_device(&slab_, slab_total)) { err = "dflash2: the drafter's buffers do not fit in VRAM"; return false; }
    slab = slab_;
    slab_bytes = 0;
    carve();
    vram_ += slab_total;
    rt_ctx_ = reinterpret_cast<float*>(d_meta_ + meta_ints());
    rt_blk_ = rt_ctx_ + B * 128;
    history_.init((size_t) N_, 32, kRing, window_);
    if (!strata::gpu::alloc_host(&h_meta_, meta_bytes() + (size_t) N_ * 4) ||
        !strata::gpu::alloc_host(&h_out_, 64 * sizeof(int32_t)) ||
        !strata::gpu::alloc_host(&h_draw_, sizeof(strata::kernels::Df2SelectDraw)) ||
        !strata::gpu::alloc_host(&h_dists_, (size_t) (capacity_rows_ - 1) * sizeof(strata::spec::DraftDeviceOut))) {
        err = "dflash2: host staging";
        return false;
    }
    std::memset(h_meta_, 0, meta_bytes() + (size_t) N_ * 4);
    std::memset(h_out_, 0, 64 * sizeof(int32_t));
    std::memset(h_draw_, 0, sizeof(strata::kernels::Df2SelectDraw));
    std::memset(h_dists_, 0, (size_t) (capacity_rows_ - 1) * sizeof(strata::spec::DraftDeviceOut));
    if (!strata::gpu::memset_async(d_meta_, 0, meta_bytes() + (size_t) N_ * 4, cs_) ||
        !strata::gpu::memset_async(d_draw_, 0, sizeof(strata::kernels::Df2SelectDraw), cs_) ||
        !strata::gpu::memset_async(d_dists_, 0, (size_t) (capacity_rows_ - 1) * sizeof(strata::spec::DraftDeviceOut), cs_) ||
        !strata::gpu::memset_async(tag_, 0xff, (size_t) kRing * 8, cs_)) {   // -1: no slot holds a context row yet
        err = "dflash2: ring init";
        return false;
    }
    if (const char* e = strata::env_get("DF2_RING_LOG"); e != nullptr && e[0] == '0') log_on_ = false;
    int log_mib = 0;
    if (const char* e = strata::env_get("DF2_LOG_MIB"); e != nullptr && read_int(e, log_mib))
        stash_budget_ = (uint64_t) std::max(0, log_mib) << 20;
    if (log_on_) {
        if (!strata::gpu::alloc_host(&h_logq_, (size_t) capacity_rows_ * N_) ||
            !strata::gpu::alloc_host(&h_logd_, (size_t) capacity_rows_ * (N_ / 32) * 4)) {
            strata::gpu::free(h_logq_); h_logq_ = nullptr;
            strata::gpu::free(h_logd_); h_logd_ = nullptr;
            log_on_ = false;
            std::fprintf(stderr, "xestrata dflash2: the ring log's staging does not fit in host memory: the log is off\n");
        }
    }
    history_.configure(log_on_, stash_budget_);
    if (!strata::gpu::memset_async(xqp_, 0, (size_t) in_max_ * capacity_rows_ + 4096, cs_) ||
        !strata::gpu::memset_async(xdp_, 0, ((size_t) in_max_ / 32 * capacity_rows_ + 64) * 4, cs_) ||
        !strata::gpu::memset_async(xqc_, 0, (size_t) in_max_ * capacity_rows_ + 4096, cs_) ||
        !strata::gpu::memset_async(xdc_, 0, ((size_t) in_max_ / 32 * capacity_rows_ + 64) * 4, cs_)) {
        err = "dflash2: activation init";
        return false;
    }
    for (int l = 0; l < L_; ++l) {
        if (!strata::gpu::memset_async(kring_[l], 0, (size_t) kRing * NKV_ * HD_ * ring_elem_bytes, cs_) ||
            !strata::gpu::memset_async(vring_[l], 0, (size_t) kRing * NKV_ * HD_ * ring_elem_bytes, cs_)) {
            err = "dflash2: ring init";
            return false;
        }
    }
    return strata::gpu::stream_sync(cs_);
}

bool Dflash2Drafter::head_native() {
    const char* e = strata::env_get("DF2_HEAD");
    return e != nullptr && std::strcmp(e, "native") == 0;
}

namespace {
bool head_subset_requested() {
    const char* e = strata::env_get("DF2_HEAD");
    return e != nullptr && std::strcmp(e, "subset") == 0;
}
}  // namespace

uint64_t Dflash2Drafter::deferred_codebook_bytes(const std::string& vocab_file, const NativeHead* head) const {
    if (host_pred_cb_.empty() || host_succ_cb_.empty()) return 0;
    const uint64_t cb_rb = cb_row_bytes_ > 0 ? (uint64_t) cb_row_bytes_ : (sel_q4_ ? 144ull : 512ull);
    const int64_t full_rows = cb_rows_ > 0 ? cb_rows_ : vocab_;
    if (head_native()) return (uint64_t) std::max<int64_t>(0, full_rows) * cb_rb * 2ull;
    if ((shared_.rows != nullptr || shared_.subset != nullptr) && shared_.n > 0) {
        const int64_t rows = (shared_.vocab_dev != nullptr && (full_rows <= 0 || shared_.n < full_rows))
                                 ? (shared_.n + 1)
                                 : std::max<int64_t>(0, full_rows);
        return (uint64_t) rows * cb_rb * 2ull;
    }
    const int64_t sub = DraftSubset::file_tokens(vocab_file);
    if (sub > 0 && (full_rows <= 0 || sub < full_rows)) {
        const int int4_mode = DraftHeadInt4::env_mode();
        const auto* iq_w = head != nullptr ? head->iqr_weight() : nullptr;
        const bool iqr_must_full =
            iq_w != nullptr &&
            (iq_w->form.kind != strata::kernels::iqr::Kind::SignedI8 ||
             (iq_w->form.rotated && !iq_w->form.is_mix_v2()) ||
             iq_w->codes == nullptr || iq_w->scale == nullptr || iq_w->cols <= 0 ||
             (iq_w->cols % strata::kernels::iqr::kBlockK) != 0);
        const bool may_zc = int4_mode != 1 && DraftSubset::zero_copy_enabled() && !iqr_must_full;
        const bool may_runtime_full =
            iqr_must_full ||
            ((head == nullptr || iq_w != nullptr) && !may_zc && int4_mode != 1 && !head_subset_requested());
        if (may_runtime_full) return (uint64_t) std::max<int64_t>(0, full_rows) * cb_rb * 2ull;
        const int64_t dv = full_rows > 0 ? std::min<int64_t>(full_rows, sub + (may_zc ? DraftSubset::kDynamicSlots : 0))
                                         : (sub + (may_zc ? DraftSubset::kDynamicSlots : 0));
        return (uint64_t) (dv + 1) * cb_rb * 2ull;
    }
    return (uint64_t) std::max<int64_t>(0, full_rows) * cb_rb * 2ull;
}

uint64_t Dflash2Drafter::bind_bytes(uint64_t head_row_bytes, int64_t n_vocab, const std::string& vocab_file,
                                    const NativeHead* head) const {
    const uint64_t cb_rb = cb_row_bytes_ > 0 ? (uint64_t) cb_row_bytes_ : (sel_q4_ ? 144ull : 512ull);
    auto cb_extra = [&](int64_t dv, bool is_subset) -> uint64_t {
        if (!compact_cb_enabled()) return 0;
        const int64_t rows = (is_subset && dv > 0 && dv < n_vocab) ? (dv + 1) : std::max<int64_t>(0, n_vocab);
        return (uint64_t) rows * cb_rb * 2ull;
    };
    if (head_native()) {
        return (uint64_t) (requested_capacity_rows_ - 1) * (uint64_t) std::max<int64_t>(0, n_vocab) * 4 +
               cb_extra(n_vocab, false);
    }
    if ((shared_.rows != nullptr || shared_.subset != nullptr) && shared_.n > 0) {
        return (uint64_t) (requested_capacity_rows_ - 1) * (uint64_t) shared_.n * 4 +
               cb_extra(shared_.n, shared_.vocab_dev != nullptr);
    }
    const int64_t sub = DraftSubset::file_tokens(vocab_file);
    const bool has_sub = sub > 0 && sub < n_vocab;
    const uint64_t full_logits =
        (uint64_t) (requested_capacity_rows_ - 1) * (uint64_t) std::max<int64_t>(0, n_vocab) * 4;
    const uint64_t full_bytes = full_logits + cb_extra(n_vocab, false);
    if (!has_sub) return full_bytes;
    const int int4_mode = DraftHeadInt4::env_mode();
    const auto* iq_w = head != nullptr ? head->iqr_weight() : nullptr;
    const bool iqr_must_full =
        iq_w != nullptr &&
        (iq_w->form.kind != strata::kernels::iqr::Kind::SignedI8 ||
         (iq_w->form.rotated && !iq_w->form.is_mix_v2()) ||
         iq_w->codes == nullptr || iq_w->scale == nullptr || iq_w->cols <= 0 ||
         (iq_w->cols % strata::kernels::iqr::kBlockK) != 0);
    if (iqr_must_full) return full_bytes;
    const bool will_int4 = int4_mode != 0 && N_ > 0 && strata::kernels::int4_had_block(N_) > 0;
    const bool may_zc = int4_mode != 1 && DraftSubset::zero_copy_enabled();
    const int64_t dv_zc = std::min<int64_t>(n_vocab, sub + DraftSubset::kDynamicSlots);
    const uint64_t zc_bytes =
        (uint64_t) (requested_capacity_rows_ - 1) * (uint64_t) dv_zc * 4 + cb_extra(dv_zc, true) + (uint64_t) dv_zc * 4;
    uint64_t rows_b = (uint64_t) sub * head_row_bytes;
    if (will_int4) {
        const uint64_t int4_b = DraftHeadInt4::estimate_bytes(sub, N_);
        if (int4_b > 0) rows_b = std::min(rows_b, int4_b);
    }
    const uint64_t sub_bytes = (uint64_t) (requested_capacity_rows_ - 1) * (uint64_t) sub * 4 + cb_extra(sub, true) +
                               rows_b + (uint64_t) sub * 4;
    if (!may_zc && int4_mode != 1 && (head == nullptr || iq_w != nullptr)) {
        const uint64_t probe_peak = full_logits + rows_b + (uint64_t) sub * 4 + cb_extra(sub, true);
        return std::max(sub_bytes, std::max(full_bytes, probe_peak));
    }
    if (may_zc && !will_int4) return zc_bytes;
    if (may_zc) return std::max(zc_bytes, sub_bytes);
    return sub_bytes;
}

bool Dflash2Drafter::init_codebooks(std::string& err) {
    if (cb_owned_) {
        strata::gpu::free(d_pred_cb_);
        strata::gpu::free(d_succ_cb_);
        d_pred_cb_ = nullptr;
        d_succ_cb_ = nullptr;
        cb_owned_ = false;
    }
    compact_cb_active_ = false;
    cb_tok_to_slot_.clear();
    if (host_pred_cb_.empty() || host_succ_cb_.empty()) {
        d_pred_cb_ = blob_ + find("candidate_selector.predecessor_codebook").off;
        d_succ_cb_ = blob_ + find("candidate_selector.successor_codebook").off;
        return true;
    }
    const bool use_compact = dvocab_ != nullptr && n_dvocab_ > 0 && n_dvocab_ < cb_rows_;
    if (use_compact) {
        std::vector<int32_t> host_ids((size_t) n_dvocab_);
        const DraftSubset* active_sub = active_subset();
        if (active_sub != nullptr && active_sub->size() == n_dvocab_) {
            host_ids = active_sub->ids();
        } else if (!strata::gpu::copy(host_ids.data(), dvocab_, host_ids.size() * sizeof(int32_t))) {
            err = "dflash2: failed to read draft vocab IDs for compact codebooks";
            return false;
        }
        const size_t total_rows = (size_t) n_dvocab_ + 1u;
        const size_t bytes = total_rows * cb_row_bytes_;
        std::vector<uint8_t> p_stage(bytes, 0), s_stage(bytes, 0);
        cb_tok_to_slot_.assign((size_t) std::max<int64_t>(cb_rows_, vocab_), -1);
        for (int64_t i = 0; i < n_dvocab_; ++i) {
            const int32_t id = host_ids[(size_t) i];
            if (id >= 0 && id < cb_rows_) {
                std::memcpy(p_stage.data() + (size_t) i * cb_row_bytes_,
                            host_pred_cb_.data() + (size_t) id * cb_row_bytes_, cb_row_bytes_);
                std::memcpy(s_stage.data() + (size_t) i * cb_row_bytes_,
                            host_succ_cb_.data() + (size_t) id * cb_row_bytes_, cb_row_bytes_);
                if ((size_t) id < cb_tok_to_slot_.size() && cb_tok_to_slot_[(size_t) id] < 0)
                    cb_tok_to_slot_[(size_t) id] = (int32_t) i;
            }
        }
        if (!strata::gpu::alloc_device(&d_pred_cb_, bytes) || !strata::gpu::alloc_device(&d_succ_cb_, bytes) ||
            !strata::gpu::copy(d_pred_cb_, p_stage.data(), bytes) ||
            !strata::gpu::copy(d_succ_cb_, s_stage.data(), bytes)) {
            if (d_pred_cb_) { strata::gpu::free(d_pred_cb_); d_pred_cb_ = nullptr; }
            if (d_succ_cb_) { strata::gpu::free(d_succ_cb_); d_succ_cb_ = nullptr; }
            err = "dflash2: compact selector codebooks do not fit in VRAM";
            return false;
        }
        cb_owned_ = true;
        compact_cb_active_ = true;
        synced_subset_epoch_ = active_sub != nullptr ? active_sub->dynamic_epoch() : 0;
        vram_ += (uint64_t) bytes * 2ull;
        std::fprintf(stderr,
                     "xestrata dflash2: compact selector codebooks (%lld + 1 rows, %.1f MiB vs %.1f MiB full)\n",
                     (long long) n_dvocab_, (double) (bytes * 2u) / 1048576.0,
                     (double) (host_pred_cb_.size() + host_succ_cb_.size()) / 1048576.0);
        return true;
    }
    const size_t bytes = host_pred_cb_.size();
    if (!strata::gpu::alloc_device(&d_pred_cb_, bytes) || !strata::gpu::alloc_device(&d_succ_cb_, bytes) ||
        !strata::gpu::copy(d_pred_cb_, host_pred_cb_.data(), bytes) ||
        !strata::gpu::copy(d_succ_cb_, host_succ_cb_.data(), bytes)) {
        if (d_pred_cb_) { strata::gpu::free(d_pred_cb_); d_pred_cb_ = nullptr; }
        if (d_succ_cb_) { strata::gpu::free(d_succ_cb_); d_succ_cb_ = nullptr; }
        err = "dflash2: selector codebooks do not fit in VRAM";
        return false;
    }
    cb_owned_ = true;
    vram_ += (uint64_t) bytes * 2ull;
    return true;
}

bool Dflash2Drafter::sync_compact_codebook_slots(const std::vector<int32_t>& slots, const int32_t* ids_host) {
    if (!compact_cb_active_ || slots.empty() || ids_host == nullptr || d_pred_cb_ == nullptr || d_succ_cb_ == nullptr ||
        cb_row_bytes_ == 0)
        return true;
    const OnDevice on_device(device_);
    // Refresh lookup table for any updated dynamic slots and upload their compact rows asynchronously.
    for (size_t i = 0; i < cb_tok_to_slot_.size(); ++i) {
        const int32_t s = cb_tok_to_slot_[i];
        if (s >= 0) {
            for (int32_t dirty : slots) {
                if (s == dirty) { cb_tok_to_slot_[i] = -1; break; }
            }
        }
    }
    bool all_ok = true;
    for (int32_t slot : slots) {
        if (slot < 0 || slot >= n_dvocab_) continue;
        const int32_t tok = ids_host[(size_t) slot];
        if (tok < 0 || tok >= cb_rows_) continue;
        const size_t dst_off = (size_t) slot * cb_row_bytes_;
        const size_t src_off = (size_t) tok * cb_row_bytes_;
        const bool pred_ok = strata::gpu::copy_async(d_pred_cb_ + dst_off, host_pred_cb_.data() + src_off,
                                                     cb_row_bytes_, cs_, "dflash2 cb pred dyn");
        const bool succ_ok = strata::gpu::copy_async(d_succ_cb_ + dst_off, host_succ_cb_.data() + src_off,
                                                     cb_row_bytes_, cs_, "dflash2 cb succ dyn");
        if (pred_ok && succ_ok) {
            if ((size_t) tok < cb_tok_to_slot_.size()) cb_tok_to_slot_[(size_t) tok] = slot;
        } else {
            all_ok = false;
        }
    }
    return all_ok;
}

bool Dflash2Drafter::sync_active_subset() {
    if (!bound_) return true;
    DraftSubset* sub = active_subset();
    if (sub == nullptr || !sub->zero_copy()) return true;
    const OnDevice on_device(device_);
    if (sub->gpu_ids_dirty() && !sub->flush_dirty_ids(cs_)) return false;
    if (!compact_cb_active_) return true;
    const uint64_t ep = sub->dynamic_epoch();
    if (ep == synced_subset_epoch_) return true;
    void* up_s = sub->last_upload_stream();
    if (up_s != nullptr && up_s != cs_) {
        if (!strata::gpu::stream_sync(up_s)) return false;
    }
    std::vector<int32_t> dirty;
    sub->dynamic_slots_since(synced_subset_epoch_, dirty);
    if (dirty.empty()) {
        synced_subset_epoch_ = ep;
        return true;
    }
    if (!sync_compact_codebook_slots(dirty, sub->ids().data())) return false;
    synced_subset_epoch_ = ep;
    return true;
}

void Dflash2Drafter::seed_dynamic_tokens(const int32_t* prompt_ids, int64_t n) {
    DraftSubset* sub = active_subset();
    if (!bound_ || sub == nullptr || !sub->zero_copy() || prompt_ids == nullptr || n <= 0) return;
    const OnDevice on_device(device_);
    std::vector<int32_t> dirty;
    if (sub->seed_tokens(prompt_ids, n, cs_, &dirty))
        (void) sync_active_subset();
}

void Dflash2Drafter::observe_dynamic_tokens(const int32_t* toks, int64_t n) {
    DraftSubset* sub = active_subset();
    if (!bound_ || sub == nullptr || !sub->zero_copy() || toks == nullptr || n <= 0) return;
    const OnDevice on_device(device_);
    std::vector<int32_t> dirty;
    if (sub->observe_tokens(toks, n, cs_, &dirty))
        (void) sync_active_subset();
}

bool Dflash2Drafter::try_enable_head_int4(int type, const void* src_rows, size_t row_bytes, int64_t n_rows,
                                          const int32_t* subset_ids_dev, bool replaces_copy,
                                          const std::function<void(float*, void*)>& full_probe, int probe_m) {
    const int mode = DraftHeadInt4::env_mode();
    if (mode == 0 || src_rows == nullptr || n_rows <= 0 || probe_m <= 0) return false;
    if (!DraftHeadInt4::type_supported(type, N_)) return false;
    if (mode != 1 && !DraftHeadInt4::auto_beneficial(type, N_)) return false;

    auto h = std::make_unique<DraftHeadInt4>();
    std::string int4_err;
    if (!h->build_from_device(type, src_rows, row_bytes, n_rows, N_, subset_ids_dev, cs_, int4_err)) {
        std::fprintf(stderr, "xestrata dflash2: INT4-G16 draft head skipped (%s)\n", int4_err.c_str());
        return false;
    }
    // Zero fn_ + N_ before timing so neither the native probe nor INT4-G16 reads uninitialized floats (NaNs).
    if (!strata::gpu::memset_async(fn_ + N_, 0, (size_t) probe_m * (size_t) N_ * sizeof(float), cs_)) return false;
    strata::kernels::quantize_q8_1(fn_ + N_, xq_, N_, probe_m, strata::kernels::Q81Rule::Decode, cs_);
    if (!strata::gpu::stream_sync(cs_)) return false;
    const uint64_t orig_bytes = row_bytes > 0 ? (uint64_t) n_rows * (uint64_t) row_bytes : 0;
    if (!h->choose(fn_ + N_, probe_m, full_probe, logits_, cs_, "xestrata dflash2", replaces_copy, orig_bytes))
        return false;
    head_int4_ = std::move(h);
    return true;
}

bool Dflash2Drafter::bind_raw(EmbedFn embed, HeadFn head, int head_type, int64_t head_rows,
                              const std::vector<int32_t>& vocab, std::string& err, bool defer_codebooks) {
    const OnDevice on_device(device_);
    embed_ = std::move(embed);
    head_fn_ = std::move(head);
    head_type_ = head_type;
    n_dvocab_ = head_rows;
    if (!vocab.empty()) {
        n_dvocab_ = (int64_t) vocab.size();
        int32_t* dv = nullptr;
        if (!strata::gpu::alloc_device(&dv, vocab.size() * 4)) { err = "dflash2: draft vocabulary"; return false; }
        if (!strata::gpu::copy(dv, vocab.data(), vocab.size() * 4)) { strata::gpu::free(dv); err = "dflash2: draft vocabulary"; return false; }
        dvocab_ = dv;
        vram_ += vocab.size() * 4;
    }
    if ((n_dvocab_ + strata::kernels::kDf2TopBlocks - 1) / strata::kernels::kDf2TopBlocks > 4096) {
        err = "dflash2: the head has too many rows for the top-k";
        return false;
    }
    if (logits_ == nullptr && !strata::gpu::alloc_device(&logits_, (size_t) (capacity_rows_ - 1) * (size_t) n_dvocab_ * 4)) {
        err = "dflash2: the draft logits do not fit";
        return false;
    }
    vram_ += (uint64_t) (capacity_rows_ - 1) * (uint64_t) n_dvocab_ * 4;
    if (!defer_codebooks && !init_codebooks(err)) return false;
    bound_ = true;
    return true;
}

bool Dflash2Drafter::bind_host(HostEmbedFn embed, HeadFn head, int64_t head_rows, const int32_t* vocab_dev,
                               std::string& err, const void* head_rows_dev, int head_type, size_t head_row_bytes) {
    const OnDevice on_device(device_);
    std::vector<float> mask((size_t) N_);
    if (!embed(mask_token_, mask.data())) { err = "dflash2: the mask token is outside the model's embedding"; return false; }
    if (!strata::gpu::copy(emb_mask_, mask.data(), mask.size() * 4)) { err = "dflash2: the mask row"; return false; }
    host_embed_ = std::move(embed);
    head_fn_ = std::move(head);
    head_type_ = head_type;
    n_dvocab_ = head_rows;
    dvocab_ = vocab_dev;
    vocab_borrowed_ = vocab_dev != nullptr;
    if ((n_dvocab_ + strata::kernels::kDf2TopBlocks - 1) / strata::kernels::kDf2TopBlocks > 4096) {
        err = "dflash2: the head has too many rows for the top-k";
        return false;
    }
    if (logits_ == nullptr && !strata::gpu::alloc_device(&logits_, (size_t) (capacity_rows_ - 1) * (size_t) n_dvocab_ * 4)) {
        err = "dflash2: the draft logits do not fit";
        return false;
    }
    vram_ += (uint64_t) (capacity_rows_ - 1) * (uint64_t) n_dvocab_ * 4;
    if (!init_codebooks(err)) return false;
    bound_ = true;
    if (head_rows_dev != nullptr && head_type >= 0) {
        const int probe_m = std::min(ndraft_, kDrafts);
        auto full_probe = [this, probe_m](float* out, void* st) {
            strata::kernels::quantize_q8_1(fn_ + N_, xq_, N_, probe_m, strata::kernels::Q81Rule::Decode, st);
            for (int r = 0; r < probe_m; r += 8) {
                head_fn_(nullptr, xq_ + strata::kernels::native_q8_1_rows_bytes(N_, r), fn_ + (size_t) (r + 1) * N_,
                         std::min(8, probe_m - r), out + (size_t) r * (size_t) n_dvocab_, st);
            }
        };
        if (try_enable_head_int4(head_type, head_rows_dev, head_row_bytes, head_rows, nullptr, false, full_probe,
                                 probe_m))
            vram_ += head_int4_->bytes();
    }
    return true;
}

bool Dflash2Drafter::bind(const WeightTable& wt, const ModelGeometry& g, const NativeHead* head,
                          const std::string& vocab_file, std::string& err) {
    const OnDevice on_device(device_);
    if (head == nullptr || !head->loaded()) { err = "dflash2: the drafter needs the native head (--native)"; return false; }
    const int64_t row_bytes = (int64_t) head->row_bytes();
    const int64_t head_rows = row_bytes > 0 ? (int64_t) (head->weight_bytes() / (uint64_t) row_bytes) : 0;
    const WeightTable* wtp = &wt;
    const ModelGeometry* gp = &g;
    EmbedFn embed = [wtp, gp](const int32_t* tok, int n, float* out, void* s, std::string& e) {
        return ::strata::core::embed_rows(*wtp, *gp, tok, 0, n, out, s, e);
    };
    const int probe_m = std::min(ndraft_, kDrafts);
    if (head->iqr_weight() != nullptr) {
        const auto* iq_w = head->iqr_weight();
        const int int4_mode = DraftHeadInt4::env_mode();
        head_uses_xf_ = true;
        head_w_ = nullptr;

        if (!head_native() && int4_mode != 1 && !vocab_file.empty() && DraftSubset::zero_copy_enabled() &&
            iq_w->form.kind == strata::kernels::iqr::Kind::SignedI8 &&
            (!iq_w->form.rotated || iq_w->form.is_mix_v2()) && iq_w->codes != nullptr && iq_w->scale != nullptr &&
            iq_w->cols > 0 && (iq_w->cols % strata::kernels::iqr::kBlockK) == 0) {
            auto sub = std::make_shared<DraftSubset>();
            std::string sub_err;
            if (sub->load_zero_copy(vocab_file, iq_w->rows, DraftSubset::kDynamicSlots, "xestrata dflash2", sub_err) &&
                sub->size() > 0 && sub->size() < iq_w->rows &&
                (sub->size() + strata::kernels::kDf2TopBlocks - 1) / strata::kernels::kDf2TopBlocks <= 4096) {
                subset_ = std::move(sub);
                dvocab_ = subset_->ids_device();
                n_dvocab_ = subset_->size();
                zero_copy_head_ = true;
                vram_ += subset_->bytes();
                head_fn_ = [this, iq_w](const uint8_t*, const uint8_t*, const float* xf, int n, float* y, void* s) {
                    strata::kernels::iqr::logits_i8_indexed_multi(*iq_w, xf, N_, n, dvocab_, (int) n_dvocab_, y,
                                                                  n_dvocab_, s, xq_);
                };
                if (!bind_raw(std::move(embed), std::move(head_fn_), -1, n_dvocab_, {}, err)) return false;
                std::fprintf(stderr,
                             "xestrata dflash2: %lld-token zero-copy indexed IQR draft head (0 MiB weight copy), "
                             "drafter %.0f MiB of VRAM\n",
                             (long long) n_dvocab_, (double) vram_ / 1048576.0);
                return true;
            }
        }
        HeadFn iqr_fn = [this, iq_w](const uint8_t*, const uint8_t*, const float* xf, int n, float* y, void* s) {
            if (iq_w->form.is_mix_v2()) {
                int8_t* xq_iqr = reinterpret_cast<int8_t*>(xq_);
                float* xs_iqr = reinterpret_cast<float*>(
                    xq_ + (((size_t) capacity_rows_ * (size_t) N_ + 255u) & ~(size_t) 255u));
                strata::kernels::iqr::had_quant_act_v2_i8(xf, N_, n, N_, 0, nullptr, nullptr, xq_iqr, xs_iqr, s);
                strata::kernels::iqr::gemm(*iq_w, xq_iqr, xs_iqr, n, y, iq_w->rows, s, false, capacity_rows_);
            } else {
                strata::kernels::iqr::logits_i8(*iq_w, xf, N_, n, y, iq_w->rows, s);
            }
        };
        if (!head_native() && int4_mode == 1 && iq_w->form.kind == strata::kernels::iqr::Kind::SignedI8 &&
            !iq_w->form.rotated) {
            auto sub = std::make_shared<DraftSubset>();
            bool has_sub = false;
            if (!vocab_file.empty() && DraftSubset::file_tokens(vocab_file) > 0) {
                std::string sub_err;
                if (sub->load_ids(vocab_file, iq_w->rows, "xestrata dflash2", sub_err) && sub->size() > 0 &&
                    sub->size() <= iq_w->rows) {
                    has_sub = true;
                }
            }
            const int64_t int4_rows = has_sub ? sub->size() : (int64_t) iq_w->rows;
            auto h4 = std::make_unique<DraftHeadInt4>();
            std::string int4_err;
            if (h4->build_from_iqr(*iq_w, has_sub ? sub->ids().data() : nullptr, int4_rows, cs_, int4_err)) {
                auto dummy_probe = [](float*, void*) {};
                if (h4->choose(fn_ + N_, probe_m, dummy_probe, nullptr, cs_, "xestrata dflash2", false, 0)) {
                    head_int4_ = std::move(h4);
                    vram_ += head_int4_->bytes();
                    if (has_sub) {
                        subset_ = std::move(sub);
                        dvocab_ = subset_->ids_device();
                        n_dvocab_ = subset_->size();
                        vram_ += subset_->bytes();
                    }
                    if (!bind_raw(std::move(embed), std::move(iqr_fn), -1, int4_rows, {}, err)) return false;
                    std::fprintf(stderr, "xestrata dflash2: %lld-token INT4-G16 IQR draft head, drafter %.0f MiB of VRAM\n",
                                 (long long) n_dvocab_, (double) vram_ / 1048576.0);
                    return true;
                }
            } else {
                std::fprintf(stderr, "xestrata dflash2: INT4-G16 IQR draft head skipped (%s)\n", int4_err.c_str());
            }
        }
        const bool may_try_subset = !head_native() && int4_mode != 1 && !vocab_file.empty() &&
                                    iq_w->form.kind == strata::kernels::iqr::Kind::SignedI8 && !iq_w->form.rotated &&
                                    iq_w->form.scale == strata::kernels::iqr::ScaleKind::Bf16Group128 &&
                                    iq_w->codes != nullptr && iq_w->scale != nullptr && iq_w->cols > 0 &&
                                    (iq_w->cols % strata::kernels::iqr::kBlockK) == 0;
        if (!bind_raw(std::move(embed), std::move(iqr_fn), -1, iq_w->rows, {}, err, may_try_subset)) return false;

        // Runtime-measured choice between full 248k shared target IQR head (zero missing tokens, -211 MiB VRAM) and
        // lossless 8-bit SignedI8 subset gather (faster on lower-bandwidth GPUs with ample VRAM headroom).
        const bool force_subset = head_subset_requested();
        double full_head_ms = 0.0;
        if (may_try_subset) {
            bool want_subset = force_subset;
            if (!force_subset && strata::gpu::memset_async(fn_ + N_, 0, (size_t) probe_m * (size_t) N_ * sizeof(float), cs_) &&
                strata::gpu::stream_sync(cs_)) {
                auto run_full = [&]() {
                    for (int r = 0; r < probe_m; r += 8) {
                        head_fn_(nullptr, nullptr, fn_ + (size_t) (r + 1) * N_, std::min(8, probe_m - r),
                                 logits_ + (size_t) r * (size_t) n_dvocab_, cs_);
                    }
                    strata::kernels::df2_topk(logits_, (int) n_dvocab_, nullptr, probe_m, topscratch_, topval_, toptok_,
                                              cs_);
                };
                for (int w = 0; w < 4; ++w) run_full();
                if (strata::gpu::stream_sync(cs_)) {
                    double best_ms = 1e9;
                    constexpr int kReps = 4;
                    bool ok_rep = true;
                    for (int r = 0; r < kReps; ++r) {
                        const auto t0 = Clock::now();
                        run_full();
                        if (!strata::gpu::stream_sync(cs_)) { ok_rep = false; break; }
                        best_ms = std::min(best_ms, ms_since(t0));
                    }
                    if (ok_rep && best_ms < 1e8) {
                        full_head_ms = best_ms;
                        want_subset = full_head_ms > 1.55;
                    }
                }
            }
            bool try_int4_subset = want_subset;
            if (!try_int4_subset && int4_mode != 0 && !iq_w->form.rotated && full_head_ms > 0.55) {
                size_t free_b = 0, total_b = 0;
                const size_t est_b = (size_t) DraftHeadInt4::estimate_bytes(131072, N_);
                const size_t min_leave = size_t(512) << 20;
                if (!strata::gpu::mem_info(&free_b, &total_b) || free_b == 0 ||
                    (free_b > min_leave && est_b <= free_b - min_leave)) {
                    try_int4_subset = true;
                }
            }
            if (try_int4_subset && int4_mode != 0 && !iq_w->form.rotated) {
                auto sub = std::make_shared<DraftSubset>();
                std::string sub_err;
                if (sub->load_ids(vocab_file, iq_w->rows, "xestrata dflash2", sub_err) && sub->size() > 0 &&
                    sub->size() < iq_w->rows &&
                    (sub->size() + strata::kernels::kDf2TopBlocks - 1) / strata::kernels::kDf2TopBlocks <= 4096) {
                    auto h4 = std::make_unique<DraftHeadInt4>();
                    std::string int4_err;
                    if (h4->build_from_iqr(*iq_w, sub->ids().data(), sub->size(), cs_, int4_err)) {
                        auto full_probe = [this, probe_m](float* out, void* st) {
                            for (int r = 0; r < probe_m; r += 8) {
                                head_fn_(nullptr, nullptr, fn_ + (size_t) (r + 1) * N_, std::min(8, probe_m - r),
                                         out + (size_t) r * (size_t) n_dvocab_, st);
                            }
                        };
                        if (strata::gpu::memset_async(fn_ + N_, 0, (size_t) probe_m * (size_t) N_ * sizeof(float),
                                                      cs_) &&
                            strata::gpu::stream_sync(cs_) &&
                            h4->choose(fn_ + N_, probe_m, full_probe, logits_, cs_, "xestrata dflash2", false, 0)) {
                            head_int4_ = std::move(h4);
                            subset_ = std::move(sub);
                            dvocab_ = subset_->ids_device();
                            n_dvocab_ = subset_->size();
                            vram_ += head_int4_->bytes() + subset_->bytes();
                            if (!init_codebooks(err)) return false;
                            std::fprintf(stderr,
                                         "xestrata dflash2: %lld-token INT4-G16 IQR subset draft head (%.1f MiB, "
                                         "full %.2f ms), drafter %.0f MiB of VRAM\n",
                                         (long long) n_dvocab_, (double) head_int4_->bytes() / 1048576.0,
                                         full_head_ms, (double) vram_ / 1048576.0);
                            return true;
                        }
                    } else {
                        std::fprintf(stderr, "xestrata dflash2: INT4-G16 IQR subset skipped (%s)\n", int4_err.c_str());
                    }
                }
            }
            if (want_subset) {
                std::vector<int32_t> sub_ids;
                std::vector<uint8_t> seen((size_t) std::max(0, iq_w->rows), 0);
                if (std::FILE* vf = std::fopen(vocab_file.c_str(), "rb")) {
                    int32_t v = 0;
                    while (std::fread(&v, sizeof v, 1, vf) == 1) {
                        if (v >= 0 && v < iq_w->rows && !seen[(size_t) v]) {
                            seen[(size_t) v] = 1;
                            sub_ids.push_back(v);
                        }
                    }
                    std::fclose(vf);
                }
                if (!sub_ids.empty() && (int64_t) sub_ids.size() < iq_w->rows) {
                    const int64_t n_pad = std::min<int64_t>(iq_w->rows, ((int64_t) sub_ids.size() + 63) & ~int64_t{63});
                    for (int32_t filler = 0; (int64_t) sub_ids.size() < n_pad && filler < iq_w->rows; ++filler) {
                        if (!seen[(size_t) filler]) {
                            seen[(size_t) filler] = 1;
                            sub_ids.push_back(filler);
                        }
                    }
                    if ((int64_t) sub_ids.size() == n_pad && n_pad < iq_w->rows && (n_pad % 64) == 0 &&
                        (n_pad + strata::kernels::kDf2TopBlocks - 1) / strata::kernels::kDf2TopBlocks <= 4096) {
                        const size_t code_rb = (size_t) iq_w->cols;
                        const size_t scale_rb =
                            (size_t) (iq_w->cols / strata::kernels::iqr::kBlockK) * sizeof(uint16_t);
                        const size_t codes_b = (size_t) n_pad * code_rb;
                        const size_t scale_b = (size_t) n_pad * scale_rb;
                        const size_t ids_b = (size_t) n_pad * sizeof(int32_t);
                        size_t free_b = 0, total_b = 0;
                        const size_t min_leave = size_t(256) << 20;
                        const bool fits_vram = !strata::gpu::mem_info(&free_b, &total_b) || free_b == 0 ||
                                               (free_b > min_leave && codes_b + scale_b + ids_b <= free_b - min_leave);
                        int32_t* dv = nullptr;
                        if (fits_vram && strata::gpu::alloc_device(&iq_sub_codes_, codes_b) &&
                            strata::gpu::alloc_device(&iq_sub_scale_, scale_b) &&
                            strata::gpu::alloc_device(&dv, ids_b) &&
                            strata::gpu::copy(dv, sub_ids.data(), ids_b)) {
                            strata::kernels::iqr::WeightDev sub_w = *iq_w;
                            sub_w.rows = (int) n_pad;
                            sub_w.codes = iq_sub_codes_;
                            sub_w.scale = iq_sub_scale_;
                            head_fn_ = [this, sub_w](const uint8_t*, const uint8_t*, const float* xf, int n, float* y,
                                                     void* s) {
                                if (sub_w.form.is_mix_v2()) {
                                    int8_t* xq_iqr = reinterpret_cast<int8_t*>(xq_);
                                    float* xs_iqr = reinterpret_cast<float*>(
                                        xq_ + (((size_t) capacity_rows_ * (size_t) N_ + 255u) & ~(size_t) 255u));
                                    strata::kernels::iqr::had_quant_act_v2_i8(xf, N_, n, N_, 0, nullptr, nullptr,
                                                                              xq_iqr, xs_iqr, s);
                                    strata::kernels::iqr::gemm(sub_w, xq_iqr, xs_iqr, n, y, sub_w.rows, s, false,
                                                               capacity_rows_);
                                } else {
                                    strata::kernels::iqr::logits_i8(sub_w, xf, N_, n, y, sub_w.rows, s);
                                }
                            };
                            dvocab_ = dv;
                            n_dvocab_ = n_pad;
                            strata::kernels::gather_rows(iq_w->codes, (int64_t) code_rb, dvocab_, n_pad, iq_sub_codes_,
                                                         cs_);
                            strata::kernels::gather_rows(reinterpret_cast<const uint8_t*>(iq_w->scale),
                                                         (int64_t) scale_rb, dvocab_, n_pad,
                                                         reinterpret_cast<uint8_t*>(iq_sub_scale_), cs_);
                            if (!strata::gpu::stream_sync(cs_)) {
                                err = "dflash2: IQR subset head gather sync failed";
                                return false;
                            }
                            vram_ += codes_b + scale_b + ids_b;
                            if (!init_codebooks(err)) return false;
                            std::fprintf(stderr,
                                         "xestrata dflash2: %lld-token SignedI8 IQR subset draft head (%.1f MiB, "
                                         "full %.2f ms), drafter %.0f MiB of VRAM\n",
                                         (long long) n_dvocab_, (double) (codes_b + scale_b) / 1048576.0,
                                         full_head_ms, (double) vram_ / 1048576.0);
                            return true;
                        }
                        if (dv) strata::gpu::free(dv);
                        if (iq_sub_codes_) { strata::gpu::free(iq_sub_codes_); iq_sub_codes_ = nullptr; }
                        if (iq_sub_scale_) { strata::gpu::free(iq_sub_scale_); iq_sub_scale_ = nullptr; }
                    }
                }
            }
        }
        if (may_try_subset && !init_codebooks(err)) return false;
        if (full_head_ms > 0.0 && !head_int4_) {
            std::fprintf(stderr, "xestrata dflash2: %lld-token shared target IQR draft head (full %.2f ms), drafter %.0f MiB of VRAM\n",
                         (long long) n_dvocab_, full_head_ms, (double) vram_ / 1048576.0);
        } else {
            std::fprintf(stderr, "xestrata dflash2: %lld-token %s draft head, drafter %.0f MiB of VRAM\n",
                         (long long) n_dvocab_, head_int4_ ? "INT4-G16 IQR" : "shared target IQR",
                         (double) vram_ / 1048576.0);
        }
        return true;
    }
    auto make_indexed_head = [&](int htype, int64_t hrows) -> HeadFn {
        if (htype == 30) {   // GGML_TYPE_BF16
            head_uses_xf_ = true;
            return [this, hrows](const uint8_t* rows, const uint8_t*, const float* xf, int n, float* y, void* s) {
                strata::kernels::bf16_gemv_fp32_indexed(xf, N_, reinterpret_cast<const uint16_t*>(rows), dvocab_,
                                                        n_dvocab_, y, n_dvocab_, N_, hrows, n, s);
            };
        }
        if (htype == 0) {   // GGML_TYPE_F32
            head_uses_xf_ = true;
            return [this, hrows](const uint8_t* rows, const uint8_t*, const float* xf, int n, float* y, void* s) {
                strata::kernels::f32_gemv_fp32_indexed(xf, N_, reinterpret_cast<const float*>(rows), dvocab_,
                                                       n_dvocab_, y, n_dvocab_, N_, hrows, n, s);
            };
        }
        return [this](const uint8_t* rows, const uint8_t* xq, const float*, int n, float* y, void* s) {
            strata::kernels::native_mmvq_indexed(head_type_, rows, xq, y, N_, (int) n_dvocab_, dvocab_, nullptr, s, n);
        };
    };
    HeadFn head_fn = [this](const uint8_t* rows, const uint8_t* xq, const float*, int n, float* y, void* s) {
        strata::kernels::native_mmvq(head_type_, rows, xq, y, N_, (int) n_dvocab_, n, s);
    };
    if (!head_native() && (shared_.rows != nullptr || (shared_.subset != nullptr && shared_.subset->zero_copy())) &&
        shared_.n > 0) {   // the MTP drafter's gathered or zero-copy head: no second copy
        const bool shared_zc = shared_.rows == nullptr && shared_.subset != nullptr && shared_.subset->zero_copy();
        head_w_ = shared_zc ? static_cast<const uint8_t*>(head->weights()) : shared_.rows;
        dvocab_ = shared_.vocab_dev;
        n_dvocab_ = shared_.n;
        dhead_shared_ = true;
        zero_copy_head_ = shared_zc;
        if (shared_.subset) host_subset_ = shared_.subset;
        head_type_ = shared_.type;
        embed_ = std::move(embed);
        head_fn_ = shared_zc ? make_indexed_head(head_type_, head_rows) : std::move(head_fn);
        if (logits_ == nullptr && !strata::gpu::alloc_device(&logits_, (size_t) (capacity_rows_ - 1) * (size_t) n_dvocab_ * 4)) {
            err = "dflash2: the draft logits do not fit";
            return false;
        }
        vram_ += (uint64_t) (capacity_rows_ - 1) * (uint64_t) n_dvocab_ * 4;
        if (!init_codebooks(err)) return false;
        bound_ = true;
        if (!shared_zc) {
            auto full_probe = [this, probe_m](float* out, void* st) {
                strata::kernels::quantize_q8_1(fn_ + N_, xq_, N_, probe_m, strata::kernels::Q81Rule::Decode, st);
                for (int r = 0; r < probe_m; r += 8) {
                    head_fn_(head_w_, xq_ + strata::kernels::native_q8_1_rows_bytes(N_, r), fn_ + (size_t) (r + 1) * N_,
                             std::min(8, probe_m - r), out + (size_t) r * (size_t) n_dvocab_, st);
                }
            };
            if (try_enable_head_int4(head_type_, head_w_, head->row_bytes(), n_dvocab_, nullptr, false, full_probe,
                                     probe_m))
                vram_ += head_int4_->bytes();
        }
        std::fprintf(stderr, "xestrata dflash2: %lld-token draft head %s, drafter %.0f MiB of VRAM\n",
                     (long long) n_dvocab_,
                     shared_zc ? "zero-copy shared with the MTP"
                               : (head_int4_ ? "INT4-G16 (shared vocab)" : "shared with the MTP"),
                     (double) vram_ / 1048576.0);
        return true;
    }
    bool tried_subset_int4 = false;
    if (!head_native() && DraftSubset::file_tokens(vocab_file) > 0) {
        const int int4_mode = DraftHeadInt4::env_mode();
        const bool try_int4 = int4_mode != 0 && DraftHeadInt4::type_supported(head->type(), N_) &&
                              (int4_mode == 1 || DraftHeadInt4::auto_beneficial(head->type(), N_));
        if (try_int4) {
            std::vector<int32_t> sub_ids;
            if (std::FILE* vf = std::fopen(vocab_file.c_str(), "rb")) {
                int32_t v = 0;
                while (std::fread(&v, sizeof v, 1, vf) == 1)
                    if (v >= 0 && v < head_rows) sub_ids.push_back(v);
                std::fclose(vf);
            }
            const int64_t n_sub = (int64_t) sub_ids.size();
            if (n_sub > 0 && n_sub <= head_rows &&
                (n_sub + strata::kernels::kDf2TopBlocks - 1) / strata::kernels::kDf2TopBlocks <= 4096) {
                tried_subset_int4 = true;
                int32_t* dv = nullptr;
                const bool alloc_logits = logits_ == nullptr;
                const size_t logits_bytes = (size_t) (capacity_rows_ - 1) * (size_t) n_sub * 4;
                if (strata::gpu::alloc_device(&dv, sub_ids.size() * 4) &&
                    strata::gpu::copy(dv, sub_ids.data(), sub_ids.size() * 4) &&
                    (!alloc_logits || strata::gpu::alloc_device(&logits_, logits_bytes))) {
                    // Time native_mmvq over the first n_sub contiguous rows of head->weights() to match the subset's
                    // exact shape without allocating a full-precision DraftSubset copy in VRAM.
                    auto full_probe = [this, head, n_sub, probe_m](float* out, void* st) {
                        strata::kernels::quantize_q8_1(fn_ + N_, xq_, N_, probe_m, strata::kernels::Q81Rule::Decode, st);
                        for (int r = 0; r < probe_m; r += 8) {
                            strata::kernels::native_mmvq(head->type(), head->weights(),
                                                         xq_ + strata::kernels::native_q8_1_rows_bytes(N_, r),
                                                         out + (size_t) r * (size_t) n_sub, N_, (int) n_sub,
                                                         std::min(8, probe_m - r), st);
                        }
                    };
                    if (try_enable_head_int4(head->type(), head->weights(), head->row_bytes(), n_sub, dv, true,
                                             full_probe, probe_m)) {
                        embed_ = std::move(embed);
                        head_fn_ = std::move(head_fn);
                        head_w_ = nullptr;
                        head_type_ = head->type();
                        n_dvocab_ = n_sub;
                        dvocab_ = dv;
                        vram_ += (uint64_t) sub_ids.size() * 4 + head_int4_->bytes() +
                                 (alloc_logits ? (uint64_t) logits_bytes : 0);
                        if (!init_codebooks(err)) return false;
                        bound_ = true;
                        std::fprintf(stderr,
                                     "xestrata dflash2: %lld-token INT4-G16 draft head (%.1f MiB vs %.1f MiB native), "
                                     "drafter %.0f MiB of VRAM\n",
                                     (long long) n_dvocab_, (double) head_int4_->bytes() / 1048576.0,
                                     (double) ((int64_t) n_dvocab_ * row_bytes) / 1048576.0,
                                     (double) vram_ / 1048576.0);
                        return true;
                    }
                }
                if (dv != nullptr) strata::gpu::free(dv);
                if (alloc_logits && logits_ != nullptr) { strata::gpu::free(logits_); logits_ = nullptr; }
            }
        }
        auto sub = std::make_shared<DraftSubset>();
        const bool zc_supported = head->type() == 30 || head->type() == 0 ||
                                  strata::kernels::native_mmvq_indexed_supported(head->type());
        if (DraftSubset::zero_copy_enabled() && zc_supported && DraftHeadInt4::env_mode() != 1) {
            if (!sub->load_zero_copy(vocab_file, head_rows, DraftSubset::kDynamicSlots, "xestrata dflash2", err))
                return false;
            if (sub->size() > 0 &&
                (sub->size() + strata::kernels::kDf2TopBlocks - 1) / strata::kernels::kDf2TopBlocks <= 4096) {
                subset_ = sub;
                dvocab_ = sub->ids_device();
                n_dvocab_ = sub->size();
                head_w_ = static_cast<const uint8_t*>(head->weights());
                head_type_ = head->type();
                zero_copy_head_ = true;
                vram_ += sub->bytes();
                head_fn = make_indexed_head(head_type_, head_rows);
            }
        } else {
            if (!sub->load(vocab_file, head_rows, head->weights(), head->row_bytes(), cs_, "xestrata dflash2", err))
                return false;
            if (sub->size() > 0) {
                subset_ = sub;
                head_w_ = sub->rows();
                vram_ += sub->bytes();
            }
        }
    }
    if (head_w_ == nullptr) head_w_ = static_cast<const uint8_t*>(head->weights());
    if (subset_) dvocab_ = subset_->ids_device();   // set before bind_raw so init_codebooks builds compact tables
    if (!bind_raw(std::move(embed), std::move(head_fn), head->type(), subset_ ? subset_->size() : head_rows, {}, err))
        return false;
    if (!subset_ && !tried_subset_int4) {
        auto full_probe = [this, probe_m](float* out, void* st) {
            strata::kernels::quantize_q8_1(fn_ + N_, xq_, N_, probe_m, strata::kernels::Q81Rule::Decode, st);
            for (int r = 0; r < probe_m; r += 8) {
                head_fn_(head_w_, xq_ + strata::kernels::native_q8_1_rows_bytes(N_, r), fn_ + (size_t) (r + 1) * N_,
                         std::min(8, probe_m - r), out + (size_t) r * (size_t) n_dvocab_, st);
            }
        };
        if (try_enable_head_int4(head_type_, head_w_, head->row_bytes(), n_dvocab_, nullptr, false, full_probe,
                                 probe_m))
            vram_ += head_int4_->bytes();
    }
    if (subset_) {
        if (zero_copy_head_) {
            std::fprintf(stderr,
                         "xestrata dflash2: %lld-token zero-copy draft head (%.2f MiB IDs, 0 MiB weight copy), "
                         "drafter %.0f MiB of VRAM\n",
                         (long long) n_dvocab_, (double) subset_->bytes() / 1048576.0, (double) vram_ / 1048576.0);
        } else {
            std::fprintf(stderr, "xestrata dflash2: %lld-token draft head (%.1f MiB), drafter %.0f MiB of VRAM\n",
                         (long long) n_dvocab_, (double) ((int64_t) n_dvocab_ * row_bytes) / 1048576.0,
                         (double) vram_ / 1048576.0);
        }
    } else if (head_int4_) {
        std::fprintf(stderr,
                     "xestrata dflash2: %lld-token INT4-G16 draft head (%.1f MiB), drafter %.0f MiB of VRAM\n",
                     (long long) n_dvocab_, (double) head_int4_->bytes() / 1048576.0, (double) vram_ / 1048576.0);
    } else {
        std::fprintf(stderr, "xestrata dflash2: %lld-token draft head (shared target head), drafter %.0f MiB of VRAM\n",
                     (long long) n_dvocab_, (double) vram_ / 1048576.0);
    }
    return true;
}

bool Dflash2Drafter::gemm(std::initializer_list<const char*> names, std::initializer_list<float*> outs, int ncols,
                          const uint8_t* xq, const float* xd, std::string& err) {
    try {
        strata::kernels::Df2Mat mats[5];
        int n = 0, n_in = 0;
        auto o = outs.begin();
        for (const char* name : names) {
            const Tensor& t = find(name);
            mats[n] = strata::kernels::Df2Mat{blob_ + t.off, *o++, (int) t.rows, t.dtype == "q4_0"};
            if (n == 0) n_in = (int) t.cols;
            ++n;
        }
        strata::kernels::df2_gemm(mats, n, xq, xd, n_in, ncols, cs_);
        return true;
    } catch (const std::exception& e) {
        err = std::string("dflash2: ") + e.what();
        return false;
    }
}

bool Dflash2Drafter::stage(int n_ctx, int64_t pos0, int64_t block_s, int32_t anchor, bool block) {
    for (int i = 0; i < capacity_rows_; ++i) {
        h_meta_[i] = (int32_t) (pos0 + std::min(i, std::max(n_ctx, 1) - 1));
        h_meta_[block_pos_offset() + i] = (int32_t) (block_s + i);
        h_meta_[token_offset() + i] = i == 0 ? anchor : mask_token_;
    }
    h_meta_[16] = anchor;
    h_meta_[17] = (int32_t) block_s;
    h_meta_[18] = history_.epoch();
    if (compact_cb_active_ && block) {
        int32_t cb_ix = -1;
        if (anchor >= 0 && (size_t) anchor < cb_tok_to_slot_.size()) cb_ix = cb_tok_to_slot_[(size_t) anchor];
        if (cb_ix < 0) {
            if (anchor >= 0 && anchor < cb_rows_ && d_pred_cb_ != nullptr && !host_pred_cb_.empty()) {
                if (!strata::gpu::copy_async(d_pred_cb_ + (size_t) n_dvocab_ * cb_row_bytes_,
                                             host_pred_cb_.data() + (size_t) anchor * cb_row_bytes_, cb_row_bytes_,
                                             cs_, "dflash2 anchor cb")) {
                    return false;
                }
            }
            cb_ix = (int32_t) n_dvocab_;
        }
        h_meta_[19] = cb_ix;
    } else {
        h_meta_[19] = anchor;
    }
    float* tables = reinterpret_cast<float*>(h_meta_ + meta_ints());
    strata::kernels::df2_rope_table_cpu(h_meta_, capacity_rows_, theta_, tables);
    strata::kernels::df2_rope_table_cpu(h_meta_ + block_pos_offset(), capacity_rows_, theta_, tables + (ptrdiff_t) capacity_rows_ * 128);
    size_t bytes = meta_bytes();
    if (host_embed_ && block) {   // bind_host: the anchor's row behind the tables, in the same copy
        float* row = reinterpret_cast<float*>(h_meta_ + meta_ints()) + table_floats();
        if (!host_embed_(anchor, row)) std::memset(row, 0, (size_t) N_ * 4);   // an id outside the table: a poor draft, never a wrong token
        bytes += (size_t) N_ * 4;
    }
    if (!strata::gpu::copy_async(d_meta_, h_meta_, bytes, cs_, "dflash2 meta")) return false;
    if (block && h_draw_ != nullptr && d_draw_ != nullptr) {
        const bool draw_on = coupled_draft_ && !draft_sp_.greedy && draft_sp_.temperature > 0.0f &&
                             draft_verify_traversal_active();
        *h_draw_ = strata::kernels::make_df2_select_draw(draft_sp_, (uint64_t) block_s, vocab_, draw_on);
        if (!strata::gpu::copy_async(d_draw_, h_draw_, sizeof(*h_draw_), cs_, "dflash2 draw")) return false;
    }
    return true;
}

bool Dflash2Drafter::record_context(const float* taps, int n, std::string& err) {
    using namespace strata::kernels;
    try {
        const int tap_n = (int) taps_.size() * N_;
        df2_quant_rows(taps, tap_n, n, xqc_, xdc_, cs_);
        if (!gemm({"fc.weight"}, {fcy_}, n, xqc_, xdc_, err)) return false;
        df2_rms_quant(fcy_, f32("hidden_norm.weight"), nullptr, n, N_, eps_, xqc_, xdc_, cs_);
        return record_kv(n, xqc_, xdc_, d_meta_ + 0, err);
    } catch (const std::exception& e) {
        err = std::string("dflash2: ") + e.what();
        return false;
    }
}

// The part of a context update after the activations are quantized: per layer the keys and values (projection,
// k-norm, rope, ring write).  Also what a ring rebuild runs over logged rows.
bool Dflash2Drafter::record_kv(int n, const uint8_t* xq, const float* xd, const int32_t* pos, std::string& err) {
    using namespace strata::kernels;
    try {
        if (L_ >= 2 && L_ <= 5) {
            Df2Mat kmats[5];
            Df2Mat vmats[5];
            Df2KvRingLayers rl{};
            rl.n_layers = L_;
            const size_t layer_kv = (size_t) capacity_rows_ * (size_t) NKV_ * (size_t) HD_;
            int n_in = 0;
            for (int l = 0; l < L_; ++l) {
                const std::string p = "layers." + std::to_string(l) + ".";
                const Tensor& tk = find(p + "self_attn.k_proj.weight");
                const Tensor& tv = find(p + "self_attn.v_proj.weight");
                float* ko = kc_ + (size_t) l * layer_kv;
                float* vo = vc_ + (size_t) l * layer_kv;
                kmats[l] = Df2Mat{blob_ + tk.off, ko, (int) tk.rows, tk.dtype == "q4_0"};
                vmats[l] = Df2Mat{blob_ + tv.off, vo, (int) tv.rows, tv.dtype == "q4_0"};
                if (l == 0) n_in = (int) tk.cols;
                rl.kin[l] = ko;
                rl.vin[l] = vo;
                rl.gk[l] = f32(p + "self_attn.k_norm.weight");
                rl.kring[l] = kring_[l];
                rl.vring[l] = vring_[l];
            }
            df2_gemm(kmats, L_, xq, xd, n_in, n, cs_);
            df2_gemm(vmats, L_, xq, xd, n_in, n, cs_);
            df2_kv_ring_multi(rl, kv_f16_, pos, rt_ctx_, kRing, n, NKV_, eps_, cs_, tag_, d_meta_ + 18);
            return true;
        }
        for (int l = 0; l < L_; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            const std::string kp = p + "self_attn.k_proj.weight", vp = p + "self_attn.v_proj.weight";
            if (!gemm({kp.c_str(), vp.c_str()}, {kc_, vc_}, n, xq, xd, err)) return false;
            if (kv_f16_) {
                df2_kv_ring(kc_, vc_, f32(p + "self_attn.k_norm.weight"), pos, rt_ctx_,
                            reinterpret_cast<uint16_t*>(kring_[l]), reinterpret_cast<uint16_t*>(vring_[l]), kRing, n,
                            NKV_, eps_, cs_, tag_, d_meta_ + 18);
            } else {
                df2_kv_ring(kc_, vc_, f32(p + "self_attn.k_norm.weight"), pos, rt_ctx_,
                            reinterpret_cast<float*>(kring_[l]), reinterpret_cast<float*>(vring_[l]), kRing, n, NKV_,
                            eps_, cs_, tag_, d_meta_ + 18);
            }
        }
        return true;
    } catch (const std::exception& e) {
        err = std::string("dflash2: ") + e.what();
        return false;
    }
}

bool Dflash2Drafter::record_block(std::string& err) {
    using namespace strata::kernels;
    try {
    const int B = block_rows_;
    const int drafts = std::min(ndraft_, B - 1);
    const int dyn_w = N_ / 4;   // a row's two convolutions' kernels: [prepare, finish] x [2 taps] x N / 16 groups
    if (!embed_rows(err)) return false;
    df2_rms_quant(h_, f32("layers.0.input_layernorm.weight"), xn_, B, N_, eps_, xqp_, xdp_, cs_);
    for (int l = 0; l < L_; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        const float* base_a = f32(p + "attention_conv.base_kernel");
        const float* base_m = f32(p + "mlp_conv.base_kernel");
        const std::string akp = p + "attention_conv.kernel_projection.weight", mkp = p + "mlp_conv.kernel_projection.weight";
        const std::string qp = p + "self_attn.q_proj.weight", kp = p + "self_attn.k_proj.weight", vp = p + "self_attn.v_proj.weight";
        const std::string gp = p + "mlp.gate_proj.weight", up = p + "mlp.up_proj.weight";
        const std::string op = p + "self_attn.o_proj.weight";
        const std::string dp = p + "mlp.down_proj.weight";
        if (!gemm({akp.c_str()}, {dyn_}, B, xqp_, xdp_, err)) return false;
        df2_conv_quant(xn_, dyn_, dyn_w, base_a, B, N_, group_, xqp_, xdp_, cs_);
        if (!gemm({qp.c_str(), kp.c_str(), vp.c_str()}, {q_, k_, v_}, B, xqp_, xdp_, err)) return false;
        df2_norm_rope_qk(q_, k_, f32(p + "self_attn.q_norm.weight"), f32(p + "self_attn.k_norm.weight"), rt_blk_, qn_,
                         kblk_, B, NH_, NKV_, eps_, cs_);
        if (kv_f16_) {
            df2_attention(qn_, reinterpret_cast<const uint16_t*>(kring_[l]),
                          reinterpret_cast<const uint16_t*>(vring_[l]), kblk_, v_, d_meta_ + 17, kRing, window_, part_,
                          xqp_, xdp_, cs_, tag_, d_meta_ + 18, B, NKV_, NH_ / NKV_, causal_);
        } else {
            df2_attention(qn_, reinterpret_cast<const float*>(kring_[l]), reinterpret_cast<const float*>(vring_[l]),
                          kblk_, v_, d_meta_ + 17, kRing, window_, part_, xqp_, xdp_, cs_, tag_, d_meta_ + 18, B, NKV_,
                          NH_ / NKV_, causal_);
        }
        if (!gemm({op.c_str()}, {o_}, B, xqp_, xdp_, err)) return false;
        df2_conv_rms_quant(o_, dyn_ + dyn_w / 2, dyn_w, base_a + (ptrdiff_t) 2 * N_, h_, f32(p + "post_attention_layernorm.weight"), xn_,
                           B, N_, group_, eps_, xqp_, xdp_, cs_);
        if (!gemm({mkp.c_str()}, {dyn_}, B, xqp_, xdp_, err)) return false;
        df2_conv_quant(xn_, dyn_, dyn_w, base_m, B, N_, group_, xqp_, xdp_, cs_);
        if (!gemm({gp.c_str(), up.c_str()}, {gate_, up_}, B, xqp_, xdp_, err)) return false;
        df2_swiglu_quant(gate_, up_, B, I_, xqp_, xdp_, cs_);
        if (!gemm({dp.c_str()}, {mlp_}, B, xqp_, xdp_, err)) return false;
        const std::string next_gamma = l + 1 < L_ ? "layers." + std::to_string(l + 1) + ".input_layernorm.weight"
                                                  : std::string("norm.weight");
        df2_conv_rms_quant(mlp_, dyn_ + dyn_w / 2, dyn_w, base_m + (ptrdiff_t) 2 * N_, h_, f32(next_gamma), l + 1 < L_ ? xn_ : fn_, B, N_,
                           group_, eps_, xqp_, xdp_, cs_);
    }
    // rows 1..ndraft, the head's format (fp32: fn_ + N_)
    if (!head_int4_ && !head_uses_xf_) quantize_q8_1(fn_ + N_, xq_, N_, drafts, Q81Rule::Decode, cs_);
    // The final layer's df2_conv_rms_quant already quantized all B rows of fn_ into (xqp_, xdp_).
    // Running hidden_projection over all B rows skips a redundant quantize launch and hits the
    // ncols == 8 MMA fast path; df2_select reads rows 1..drafts at hsel_ + rank_.
    if (!gemm({"candidate_selector.hidden_projection.weight"}, {hsel_}, B, xqp_, xdp_, err)) return false;
    if (head_int4_) {
        head_int4_->logits(fn_ + N_, drafts, logits_, cs_);
    } else {
        for (int r = 0; r < drafts; r += 8)
            head_fn_(head_w_, xq_ + strata::kernels::native_q8_1_rows_bytes(N_, r), fn_ + (size_t) (r + 1) * N_,
                     std::min(8, drafts - r), logits_ + (size_t) r * n_dvocab_, cs_);
    }
    df2_topk(logits_, (int) n_dvocab_, compact_cb_active_ ? nullptr : dvocab_, drafts, topscratch_, topval_, toptok_,
             cs_);
    df2_select(hsel_ + rank_, topval_, toptok_,
               reinterpret_cast<const uint16_t*>(d_pred_cb_),
               reinterpret_cast<const uint16_t*>(d_succ_cb_), rank_,
               drafts, compact_cb_active_ ? (d_meta_ + 19) : (d_meta_ + 16), d_out_,
               reinterpret_cast<float*>(d_out_) + 16, cs_, sel_q4_, d_draw_, d_dists_,
               d_out_ + 32, reinterpret_cast<float*>(d_out_) + 48, compact_cb_active_ ? dvocab_ : nullptr);
    return true;
    } catch (const std::exception& e) {
        err = std::string("dflash2: ") + e.what();
        return false;
    }
}

bool Dflash2Drafter::embed_rows(std::string& err) {
    if (embed_) return embed_(d_meta_ + token_offset(), block_rows_, h_, cs_, err);
    const float* anchor = reinterpret_cast<const float*>(d_meta_ + meta_ints()) + table_floats();
    strata::kernels::df2_embed_rows(anchor, emb_mask_, h_, N_, block_rows_, cs_);
    return true;
}

bool Dflash2Drafter::capture(int n, const float* taps, std::string& err) {
    auto& graph = exec_[block_rows_ == kRows ? 0 : 1][n];
    if (graph) return true;
    if (!strata::gpu::begin_capture(cs_)) { err = "dflash2: begin capture"; return false; }
    bool ok = record_context(taps, n, err);
    if (ok) ok = record_block(err);
    if (!ok) { strata::gpu::abandon_capture(cs_); return false; }
    if (!strata::gpu::end_capture(cs_, &graph)) { err = "dflash2: end capture"; return false; }
    return true;
}

void Dflash2Drafter::set_max_drafts(int n) {
    n = std::max(1, std::min(n, capacity_rows_ - 1));
    if (n == ndraft_) return;
    const OnDevice on_device(device_);
    if (cs_) strata::gpu::stream_sync(cs_);
    for (auto& shape : exec_) for (auto& e : shape)
        if (e) { strata::gpu::graph_destroy(e); e = nullptr; }
    graph_taps_ = nullptr;
    ndraft_ = n;
    if (ndraft_ < kMaxDrafts) block_rows_ = kRows;
}

void Dflash2Drafter::set_block_rows(int rows) {
    if (rows != kRows && rows != kMaxRows) throw std::invalid_argument("dflash2: block rows must be 8 or 16");
    if (rows == kMaxRows && (capacity_rows_ < kMaxRows || ndraft_ < kMaxDrafts)) throw std::invalid_argument("dflash2: 16 rows need 15 drafts enabled");
    block_rows_ = rows;
}

bool Dflash2Drafter::prepare(const float* taps, std::string& err) {
    if (!bound_) { err = "dflash2: not bound"; return false; }
    const OnDevice on_device(device_);
    const Clock::time_point t0 = Clock::now();
    // Graph recording cannot time a candidate.  Warm the actual fused GEMM shapes (both Q4_0 and Q8_0) with zero
    // activations before capturing so the measured warp row-split choice reaches every captured window.  The scratch
    // is private to this drafter and is overwritten by the first real window.
    {
        if (!strata::gpu::memset_async(xqc_, 0, (size_t) in_max_ * kRows, cs_) ||
            !strata::gpu::memset_async(xdc_, 0, (size_t) in_max_ / 32 * kRows * sizeof(float), cs_)) {
            err = "dflash2: GEMM timing activation init";
            return false;
        }
        auto warm = [&](std::initializer_list<const char*> names, std::initializer_list<float*> outs, int ncols) {
            return gemm(names, outs, ncols, xqc_, xdc_, err);
        };
        for (int n = 1; n <= kRows; ++n) {
            if (!warm({"fc.weight"}, {fcy_}, n)) return false;
            if (L_ >= 2 && L_ <= 5) {
                const size_t lkv = (size_t) capacity_rows_ * (size_t) NKV_ * (size_t) HD_;
                strata::kernels::Df2Mat kmats[5];
                int n_in = 0;
                for (int l = 0; l < L_; ++l) {
                    const Tensor& tk = find("layers." + std::to_string(l) + ".self_attn.k_proj.weight");
                    kmats[l] = strata::kernels::Df2Mat{blob_ + tk.off, kc_ + (size_t) l * lkv, (int) tk.rows,
                                                       tk.dtype == "q4_0"};
                    if (l == 0) n_in = (int) tk.cols;
                }
                strata::kernels::df2_gemm(kmats, L_, xqc_, xdc_, n_in, n, cs_);
            } else {
                if (!warm({"layers.0.self_attn.k_proj.weight", "layers.0.self_attn.v_proj.weight"}, {kc_, vc_}, n))
                    return false;
            }
        }
        if (!warm({"layers.0.attention_conv.kernel_projection.weight"}, {dyn_}, kRows) ||
            !warm({"layers.0.self_attn.q_proj.weight", "layers.0.self_attn.k_proj.weight",
                   "layers.0.self_attn.v_proj.weight"},
                  {q_, k_, v_}, kRows) ||
            !warm({"layers.0.self_attn.o_proj.weight"}, {o_}, kRows) ||
            !warm({"layers.0.mlp.gate_proj.weight", "layers.0.mlp.up_proj.weight"}, {gate_, up_}, kRows) ||
            !warm({"layers.0.mlp.down_proj.weight"}, {mlp_}, kRows) ||
            !warm({"candidate_selector.hidden_projection.weight"}, {hsel_}, kRows))
            return false;
    }
    const int saved_rows = block_rows_;
    const int max_context_rows = ndraft_ > kDrafts ? kMaxRows : kRows;
    for (int rows : {kRows, kMaxRows}) {
        if (rows == kMaxRows && ndraft_ <= kDrafts) break;
        block_rows_ = rows;
        for (int n = 1; n <= max_context_rows; ++n) {
            if (!capture(n, taps, err)) { block_rows_ = saved_rows; return false; }
        }
    }
    block_rows_ = saved_rows;
    if (!strata::gpu::stream_sync(cs_)) { err = "dflash2: prepare"; return false; }
    graph_taps_ = taps;
    ms_capture = ms_since(t0);
    return true;
}

// ---- ring log --------------------------------------------------------------------------------------------
uint64_t Dflash2Drafter::ring_log_bytes() const { return history_.log_bytes(); }
uint64_t Dflash2Drafter::ring_stash_bytes() const { return history_.stash_bytes(); }

void Dflash2Drafter::reset() {
    have_ctx_ = 0;
    n_draft_dists_ = 0;
    history_.reset();
}

void Dflash2Drafter::log_stage(int64_t pos0, int n) {
    if (!log_on_) return;
    pend_pos0_ = pos0;
    pend_n_ = n;
    history_.mark_slots(pos0, n);
}

// Copy the exact quantized rows behind the update, on the same stream.
void Dflash2Drafter::log_fetch(int n) {
    if (!log_on_ || pend_pos0_ < 0) return;
    strata::gpu::copy_async(h_logq_, xqc_, (size_t) n * N_, cs_, "dflash2 ring log");
    strata::gpu::copy_async(h_logd_, xdc_, (size_t) n * (N_ / 32) * 4, cs_, "dflash2 ring log");
}

void Dflash2Drafter::log_flush() {
    if (!log_on_ || pend_pos0_ < 0) return;
    history_.store(pend_pos0_, pend_n_, h_logq_, h_logd_);
    pend_pos0_ = -1;
}

bool Dflash2Drafter::replay(const int32_t* positions, const int8_t* q, const float* scales, int rows, int32_t epoch,
                            std::string& err) {
    const OnDevice on_device(device_);
    std::vector<float> table((size_t) rows * 128);
    strata::kernels::df2_rope_table_cpu(positions, rows, theta_, table.data());
    h_meta_[18] = epoch;
    if (!strata::gpu::copy_async(d_meta_, h_meta_, (size_t) meta_ints() * 4, cs_, "dflash2 rebuild") ||
        !strata::gpu::copy_async(rb_q_, q, (size_t) rows * N_, cs_, "dflash2 rebuild") ||
        !strata::gpu::copy_async(rb_d_, scales, (size_t) rows * (N_ / 32) * 4, cs_, "dflash2 rebuild") ||
        !strata::gpu::copy_async(rb_pos_, positions, (size_t) rows * sizeof(int32_t), cs_, "dflash2 rebuild") ||
        !strata::gpu::copy_async(rt_ctx_, table.data(), table.size() * sizeof(float), cs_, "dflash2 rebuild")) {
        strata::gpu::stream_sync(cs_);   // earlier copies can still reference these host buffers
        err = "dflash2: ring rebuild upload";
        return false;
    }
    const bool ok = record_kv(rows, rb_q_, rb_d_, rb_pos_, err);
    if (!strata::gpu::stream_sync(cs_)) { err = "dflash2: ring rebuild"; return false; }
    return ok;
}

bool Dflash2Drafter::begin_request(const int32_t* ids, int64_t n, int64_t resume, bool* cold) {
    (void) sync_active_subset();
    std::string err;
    const auto replay_rows = [this](const int32_t* pos, const int8_t* q, const float* scales, int rows, int32_t epoch,
                                    std::string& e) { return replay(pos, q, scales, rows, epoch, e); };
    const bool ok = history_.begin_request(ids, n, resume, replay_rows, cold, err);
    ring_stats = history_.stats;
    last_rebuilt = history_.last_rebuilt; last_missing = history_.last_missing;
    last_ms = history_.last_ms; last_swapped = history_.last_swapped;
    if (!err.empty()) std::fprintf(stderr, "xestrata dflash2: %s: the ring starts over for this request\n", err.c_str());
    if (log_on_ && strata::env_get("DF2_RING_STATS") != nullptr)
        std::fprintf(stderr, "xestrata dflash2 ring: request %lld resume %lld of %lld: live log %.1f MiB (%lld positions), "
                             "parked %zu lineages %.1f MiB, rebuilt %lld rows (missing %lld) in %.2f ms%s\n",
                     (long long) ring_stats.requests, (long long) std::max<int64_t>(0, std::min(resume, n)), (long long) n,
                     (double) history_.log_bytes() / 1048576.0, (long long) history_.history_size(), history_.stash_size(),
                     (double) history_.stash_bytes() / 1048576.0, (long long) last_rebuilt, (long long) last_missing,
                     last_ms, last_swapped ? " (swapped in)" : "");
    return ok;
}

void Dflash2Drafter::note_rows(const int32_t* toks, int64_t n, int64_t pos0) {
    history_.note_rows(toks, n, pos0);
    if (bound_ && toks != nullptr && n > 0) {
        if (!dhead_shared_ && subset_ && subset_->zero_copy()) {
            observe_dynamic_tokens(toks, n);
        } else {
            (void) sync_active_subset();
        }
    }
}

bool Dflash2Drafter::debug_ring(std::vector<float>& kv, std::vector<int64_t>& tags, std::string& err) {
    const OnDevice on_device(device_);
    const size_t per = (size_t) kRing * NKV_ * HD_;
    kv.resize((size_t) L_ * 2 * per);
    tags.resize((size_t) kRing);
    if (!strata::gpu::stream_sync(cs_)) { err = "dflash2: debug ring"; return false; }
    if (kv_f16_) {
        auto f16_to_f32 = [](uint16_t h) -> float {
            const uint32_t s = (uint32_t) (h >> 15) << 31;
            const uint32_t e = (h >> 10) & 0x1fu;
            const uint32_t m = h & 0x3ffu;
            uint32_t u = 0;
            if (e == 0) {
                if (m == 0) {
                    u = s;
                } else {
                    uint32_t mm = m, ee = 127u - 14u;
                    while ((mm & 0x400u) == 0) { mm <<= 1; --ee; }
                    u = s | (ee << 23) | ((mm & 0x3ffu) << 13);
                }
            } else if (e == 31u) {
                u = s | 0x7f800000u | (m << 13);
            } else {
                u = s | ((e + (127u - 15u)) << 23) | (m << 13);
            }
            float out = 0.0f;
            std::memcpy(&out, &u, sizeof(out));
            return out;
        };
        std::vector<uint16_t> tmp(per);
        for (int l = 0; l < L_; ++l) {
            if (!strata::gpu::copy(tmp.data(), kring_[l], per * sizeof(uint16_t))) {
                err = "dflash2: debug ring";
                return false;
            }
            float* kd = kv.data() + ((size_t) l * 2) * per;
            for (size_t i = 0; i < per; ++i) kd[i] = f16_to_f32(tmp[i]);
            if (!strata::gpu::copy(tmp.data(), vring_[l], per * sizeof(uint16_t))) {
                err = "dflash2: debug ring";
                return false;
            }
            float* vd = kv.data() + ((size_t) l * 2 + 1) * per;
            for (size_t i = 0; i < per; ++i) vd[i] = f16_to_f32(tmp[i]);
        }
    } else {
        for (int l = 0; l < L_; ++l) {
            if (!strata::gpu::copy(kv.data() + ((size_t) l * 2) * per, kring_[l], per * 4) ||
                !strata::gpu::copy(kv.data() + ((size_t) l * 2 + 1) * per, vring_[l], per * 4)) {
                err = "dflash2: debug ring";
                return false;
            }
        }
    }
    if (!strata::gpu::copy(tags.data(), tag_, (size_t) kRing * 8)) { err = "dflash2: debug ring"; return false; }
    return true;
}

bool Dflash2Drafter::context(const float* taps, int64_t n, int64_t pos0, std::string& err) {
    const OnDevice on_device(device_);
    if (ctx_pending_ && !context_wait(err)) return false;
    if (n <= 0) return true;
    const int tap_n = (int) taps_.size() * N_;
    const Clock::time_point t0 = Clock::now();
    // Batched prompt context (WS4): process chunks of up to 256 rows with one H2D staging copy, batched quant/rms/kv
    // ring kernels, and one stream_sync per chunk instead of synchronizing every 8 rows.
    if (n > kRows) {
        const int64_t chunk = std::min<int64_t>(n, strata::kernels::kDf2ContextRows);
        const int kv_dim = NKV_ * HD_;
        std::vector<void*> tmp_dev;
        auto free_tmp = [&] {
            for (void* p : tmp_dev) strata::gpu::free(p);
            tmp_dev.clear();
        };
        auto alloc_tmp = [&](auto*& p, size_t cnt) -> bool {
            using T = std::remove_pointer_t<std::decay_t<decltype(p)>>;
            if (!strata::gpu::alloc_device(&p, cnt * sizeof(T))) return false;
            tmp_dev.push_back(p);
            return true;
        };
        uint8_t* d_xqc = nullptr;
        float* d_xdc = nullptr;
        float* d_fcy = nullptr;
        float* d_kc = nullptr;
        float* d_vc = nullptr;
        int32_t* d_pos = nullptr;
        float* d_rope = nullptr;
        const bool ok_alloc =
            alloc_tmp(d_xqc, (size_t) chunk * (size_t) tap_n) &&
            alloc_tmp(d_xdc, (size_t) chunk * (size_t) (tap_n / 32)) &&
            alloc_tmp(d_fcy, (size_t) chunk * (size_t) N_) &&
            alloc_tmp(d_kc, (size_t) chunk * (size_t) kv_dim) &&
            alloc_tmp(d_vc, (size_t) chunk * (size_t) kv_dim) &&
            alloc_tmp(d_pos, (size_t) chunk) &&
            alloc_tmp(d_rope, (size_t) chunk * 128);
        if (ok_alloc) {
            bool ok = true;
            try {
                using namespace strata::kernels;
                h_meta_[18] = history_.epoch();
                if (!strata::gpu::copy_async(d_meta_ + 18, h_meta_ + 18, sizeof(int32_t), cs_, "dflash2 epoch"))
                    throw std::runtime_error("dflash2: batch epoch staging");
                std::vector<int32_t> h_pos((size_t) chunk);
                std::vector<float> h_rope((size_t) chunk * 128);
                std::vector<int8_t> h_q(log_on_ ? (size_t) chunk * (size_t) N_ : 0);
                std::vector<float> h_d(log_on_ ? (size_t) chunk * (size_t) (N_ / 32) : 0);
                for (int64_t r0 = 0; r0 < n; r0 += chunk) {
                    const int m = (int) std::min<int64_t>(chunk, n - r0);
                    for (int i = 0; i < m; ++i) h_pos[(size_t) i] = (int32_t) (pos0 + r0 + i);
                    df2_rope_table_cpu(h_pos.data(), m, theta_, h_rope.data());
                    if (!strata::gpu::copy_async(d_pos, h_pos.data(), (size_t) m * sizeof(int32_t), cs_, "dflash2 bpos") ||
                        !strata::gpu::copy_async(d_rope, h_rope.data(), (size_t) m * 128 * sizeof(float), cs_,
                                                 "dflash2 brope"))
                        throw std::runtime_error("dflash2: batch staging");
                    df2_quant_rows(taps + (size_t) r0 * (size_t) tap_n, tap_n, m, d_xqc, d_xdc, cs_);
                    if (!gemm({"fc.weight"}, {d_fcy}, m, d_xqc, d_xdc, err)) { ok = false; break; }
                    df2_rms_quant(d_fcy, f32("hidden_norm.weight"), nullptr, m, N_, eps_, d_xqc, d_xdc, cs_);
                    if (log_on_) {
                        history_.mark_slots(pos0 + r0, m);
                        if (!strata::gpu::copy_async(h_q.data(), d_xqc, (size_t) m * (size_t) N_, cs_,
                                                     "dflash2 batch log") ||
                            !strata::gpu::copy_async(h_d.data(), d_xdc, (size_t) m * (size_t) (N_ / 32) * sizeof(float),
                                                     cs_, "dflash2 batch log"))
                            throw std::runtime_error("dflash2: batch log copy");
                    }
                    for (int l = 0; l < L_; ++l) {
                        const std::string p = "layers." + std::to_string(l) + ".";
                        const std::string kp = p + "self_attn.k_proj.weight", vp = p + "self_attn.v_proj.weight";
                        if (!gemm({kp.c_str(), vp.c_str()}, {d_kc, d_vc}, m, d_xqc, d_xdc, err)) {
                            ok = false;
                            break;
                        }
                        if (kv_f16_) {
                            df2_kv_ring(d_kc, d_vc, f32(p + "self_attn.k_norm.weight"), d_pos, d_rope,
                                        reinterpret_cast<uint16_t*>(kring_[l]), reinterpret_cast<uint16_t*>(vring_[l]),
                                        kRing, m, NKV_, eps_, cs_, tag_, d_meta_ + 18);
                        } else {
                            df2_kv_ring(d_kc, d_vc, f32(p + "self_attn.k_norm.weight"), d_pos, d_rope,
                                        reinterpret_cast<float*>(kring_[l]), reinterpret_cast<float*>(vring_[l]),
                                        kRing, m, NKV_, eps_, cs_, tag_, d_meta_ + 18);
                        }
                    }
                    if (!ok) break;
                    if (!strata::gpu::stream_sync(cs_)) throw std::runtime_error("dflash2: batch context sync");
                    if (log_on_) history_.store(pos0 + r0, m, h_q.data(), h_d.data());
                }
            } catch (const std::exception& e) {
                strata::gpu::stream_sync(cs_);
                err = e.what();
                ok = false;
            }
            if (!ok) strata::gpu::stream_sync(cs_);
            free_tmp();
            if (!ok) return false;
            have_ctx_ = std::max<int64_t>(have_ctx_, pos0 + n);
            history_.mark_end(pos0 + n);
            ms_ctx += ms_since(t0);
            return true;
        }
        free_tmp();
    }
    for (int64_t r0 = 0; r0 < n; r0 += kRows) {
        const int m = (int) std::min<int64_t>(kRows, n - r0);
        if (!stage(m, pos0 + r0, pos0 + r0 + m, 0, false)) { err = "dflash2: context stage upload"; return false; }
        log_stage(pos0 + r0, m);
        if (!record_context(taps + (size_t) r0 * (size_t) tap_n, m, err)) return false;
        log_fetch(m);
        if (!strata::gpu::stream_sync(cs_)) { err = "dflash2: context"; return false; }
        log_flush();
    }
    have_ctx_ = std::max<int64_t>(have_ctx_, pos0 + n);
    history_.mark_end(pos0 + n);
    ms_ctx += ms_since(t0);
    return true;
}

bool Dflash2Drafter::context_async(const float* taps, int64_t n, int64_t pos0, std::string& err) {
    const OnDevice on_device(device_);
    if (n < 1 || n > capacity_rows_) { err = "dflash2: context_async rows exceed capacity"; return false; }
    if (ctx_pending_ && !context_wait(err)) return false;
    if (!stage((int) n, pos0, pos0 + n, 0, false)) { err = "dflash2: context_async stage upload"; return false; }
    log_stage(pos0, (int) n);
    if (!record_context(taps, (int) n, err)) return false;
    log_fetch((int) n);
    ctx_pending_ = true;
    have_ctx_ = std::max<int64_t>(have_ctx_, pos0 + n);
    history_.mark_end(pos0 + n);
    return true;
}

bool Dflash2Drafter::context_wait(std::string& err) {
    if (!ctx_pending_) return true;
    const OnDevice on_device(device_);
    if (!strata::gpu::stream_sync(cs_)) { err = "dflash2: context wait"; return false; }
    log_flush();
    ctx_pending_ = false;
    return true;
}

bool Dflash2Drafter::draft(const float* taps, int n_new, int64_t pos0, int32_t anchor, int32_t* drafts, float* probs,
                           std::string& err) {
    if (!bound_) { err = "dflash2: not bound"; return false; }
    if (n_new < 1 || n_new > capacity_rows_) { err = "dflash2: draft rows out of range"; return false; }
    const OnDevice on_device(device_);
    if (ctx_pending_ && !context_wait(err)) return false;
    if (!sync_active_subset()) { err = "dflash2: compact codebook sync failed"; return false; }
    const Clock::time_point t0 = Clock::now();
    if (graph_taps_ != nullptr && graph_taps_ != taps) { err = "dflash2: the taps buffer moved after capture"; return false; }
    auto& graph = exec_[block_rows_ == kRows ? 0 : 1][n_new];
    if (!graph) {
        if (!capture(n_new, taps, err)) return false;
        graph_taps_ = taps;
    }
    const int64_t s = pos0 + n_new;
    if (!stage(n_new, pos0, s, anchor)) { err = "dflash2: stage upload failed"; return false; }
    log_stage(pos0, n_new);
    if (!strata::gpu::graph_launch(graph, cs_)) { err = "dflash2: graph launch"; return false; }
    if (!strata::gpu::copy_async(h_out_, d_out_, 64 * sizeof(int32_t), cs_, "dflash2 picks")) { err = "dflash2: picks"; return false; }
    const int n_made = std::min(ndraft_, block_rows_ - 1);
    const bool draw_on = h_draw_ != nullptr && h_draw_->active != 0 && h_dists_ != nullptr && d_dists_ != nullptr;
    if (draw_on && n_made > 0 &&
        !strata::gpu::copy_async(h_dists_, d_dists_, (size_t) n_made * sizeof(strata::spec::DraftDeviceOut), cs_,
                                 "dflash2 dists")) {
        err = "dflash2: dists";
        return false;
    }
    log_fetch(n_new);
    if (!strata::gpu::stream_sync(cs_)) { err = "dflash2: draft"; return false; }
    log_flush();
    for (int i = 0; i < block_rows_ - 1; ++i) {
        const bool made = i < ndraft_;
        drafts[i] = made ? h_out_[i] : 0;
        if (probs) probs[i] = made ? reinterpret_cast<const float*>(h_out_)[16 + i] : 0.0f;
    }
    alt_branch_ = AltBranch{};
    if (!draw_on && n_made >= 2 && n_made <= 11) {
        const auto* h_flt = reinterpret_cast<const float*>(h_out_);
        for (int i = 0; i < n_made; ++i) {
            alt_branch_.pos_alt[i] = h_out_[32 + i];
            alt_branch_.pos_alt_p[i] = h_flt[48 + i];
        }
        const int sp = h_out_[32 + 12];
        if (sp >= 0 && sp < n_made && h_out_[32 + sp] >= 0) {
            alt_branch_.split_pos = sp;
            alt_branch_.tok[0] = h_out_[32 + sp];
            alt_branch_.prob[0] = h_flt[48 + sp];
            alt_branch_.len = 1;
            if (sp + 1 < n_made && h_out_[32 + 13] >= 0) {
                alt_branch_.tok[1] = h_out_[32 + 13];
                alt_branch_.prob[1] = h_flt[48 + 13];
                alt_branch_.len = 2;
                if (sp + 2 < n_made && h_out_[32 + 14] >= 0) {
                    alt_branch_.tok[2] = h_out_[32 + 14];
                    alt_branch_.prob[2] = h_flt[48 + 14];
                    alt_branch_.len = 3;
                }
            }
        }
    }
    n_draft_dists_ = 0;
    if (draw_on) {
        for (int i = 0; i < n_made; ++i) {
            strata::spec::draft_dist_from_device(h_dists_[i], draft_dists_[i]);
            if (draft_dists_[i].status == 1 && i == n_draft_dists_) ++n_draft_dists_;
        }
    }
    have_ctx_ = std::max<int64_t>(have_ctx_, s);
    history_.mark_end(pos0 + n_new);
    ms_draft += ms_since(t0);
    ++rounds;
    if (block_rows_ == kRows) ++rounds_short; else ++rounds_wide;
    return true;
}

}  // namespace strata::core