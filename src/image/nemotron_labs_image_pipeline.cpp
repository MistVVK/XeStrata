// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/image/nemotron_labs_image_pipeline.cpp - see include/strata/image/nemotron_labs_image_pipeline.hpp.
#include "strata/image/nemotron_labs_image_pipeline.hpp"

#include "strata/artifact/gguf_reader.hpp"
#include "strata/artifact/model_spec.hpp"
#include "strata/core/gpu.hpp"
#include "strata/core/plain_model.hpp"
#include "strata/core/runtime.hpp"
#include "strata/platform/env.hpp"

#include <algorithm>
#include <chrono>
#include <cctype>
#include <cstdio>
#include <fstream>
#include <stdexcept>

namespace strata::image {

namespace gpu = strata::gpu;
using Clock = std::chrono::steady_clock;

namespace {

constexpr float kDefaultTemperature = 0.9f;
constexpr int64_t kDownsample = 16;

bool is_gguf_magic(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    char mag[4] = {};
    return f.read(mag, 4) && mag[0] == 'G' && mag[1] == 'G' && mag[2] == 'U' && mag[3] == 'F';
}

// Convert GPT-2 byte-level BPE space/newline markers used in GGUF vocab arrays to ASCII.
std::string decode_vocab_piece(const std::string& tok) {
    std::string out;
    out.reserve(tok.size());
    for (size_t i = 0; i < tok.size(); ++i) {
        const auto b0 = static_cast<unsigned char>(tok[i]);
        if (b0 == 0xC4u && i + 1 < tok.size()) {
            const auto b1 = static_cast<unsigned char>(tok[i + 1]);
            if (b1 == 0xA0u) {   // U+0120 'Ġ' -> space
                out.push_back(' ');
                ++i;
                continue;
            }
            if (b1 == 0x8Au) {   // U+010A 'Ċ' -> newline
                out.push_back('\n');
                ++i;
                continue;
            }
        }
        out.push_back(tok[i]);
    }
    return out;
}

bool parse_kv_int(const std::string& text, const std::string& key, int64_t& value) {
    const size_t pos = text.find(key);
    if (pos == std::string::npos) return false;
    size_t i = pos + key.size();
    while (i < text.size() && std::isspace(static_cast<unsigned char>(text[i]))) ++i;
    if (i >= text.size() || !std::isdigit(static_cast<unsigned char>(text[i]))) return false;
    int64_t v = 0;
    while (i < text.size() && std::isdigit(static_cast<unsigned char>(text[i]))) {
        v = v * 10 + (text[i] - '0');
        ++i;
        if (v > (1 << 20)) return false;
    }
    value = v;
    return true;
}

void maybe_dump_gen(const std::string& dump_path, const std::vector<int32_t>& prompt_ids,
                    const std::vector<int32_t>& gen_ids, const std::string& header_text,
                    const std::vector<int32_t>& codes, int64_t gh, int64_t gw) {
    if (dump_path.empty()) return;
    std::ofstream out(dump_path);
    if (!out) return;
    out << "{\n  \"header_text\": \"";
    for (char c : header_text) {
        if (c == '"' || c == '\\') out << '\\' << c;
        else if (c == '\n') out << "\\n";
        else if (c == '\r') out << "\\r";
        else out << c;
    }
    out << "\",\n  \"gh\": " << gh << ",\n  \"gw\": " << gw << ",\n  \"prompt_token_ids\": [";
    for (size_t i = 0; i < prompt_ids.size(); ++i) out << (i ? "," : "") << prompt_ids[i];
    out << "],\n  \"generated_token_ids\": [";
    for (size_t i = 0; i < gen_ids.size(); ++i) out << (i ? "," : "") << gen_ids[i];
    out << "],\n  \"codes\": [";
    for (size_t i = 0; i < codes.size(); ++i) out << (i ? "," : "") << codes[i];
    out << "]\n}\n";
}

}  // namespace

bool nemotron_labs_image_is_dit(const std::string& path) {
    if (!is_gguf_magic(path)) return false;
    try {
        const GgufModel m = GgufModel::open(path);
        const MetaValue* a = m.meta().get("general.architecture");
        return a != nullptr && a->type == MetaType::STRING && (a->s == "nemotron_h_moe" || a->s == "nemotron_h");
    } catch (const std::exception&) {
        return false;
    }
}

NemotronLabsImagePipeline::~NemotronLabsImagePipeline() {
    decoder_.reset();
    if (s_ != nullptr) gpu::stream_sync(s_);
}

bool NemotronLabsImagePipeline::open(const std::string& dit, const std::string& vae, std::string& err) {
    if (!nemotron_labs_image_is_dit(dit)) {
        err = dit + ": not a Nemotron-Labs-Image-30B-A3B GGUF (expected general.architecture=nemotron_h_moe)";
        return false;
    }
    if (vae.empty()) {
        err = "image engine: Nemotron-Labs-Image-30B-A3B requires the L24SQ tokenizer weights (--vae)";
        return false;
    }
    s_ = core::Runtime::get().create_stream();
    dit_path_ = dit;
    vae_path_ = vae;

    try {
        const GgufModel m = GgufModel::open(dit);
        ModelSpec spec;
        if (!read_model_spec(m.meta(), spec, err)) return false;
        if (spec.arch != ModelArch::NemotronH) {
            err = dit + ": unexpected model architecture";
            return false;
        }

        // Estimate Stage 1 VRAM from the GGUF tensor table (token_embd stays host-mmapped = 0 VRAM).
        stage1_dense_bytes_ = 0;
        stage1_experts_bytes_ = 0;
        for (size_t si = 0; si < m.size(); ++si) {
            for (const TensorInfo& t : m.shard(si).tensors()) {
                if (t.name == "token_embd.weight") continue;
                const uint64_t bytes = tensor_payload_bytes(t);
                if (t.name.find("_exps.weight") != std::string::npos) stage1_experts_bytes_ += bytes;
                else stage1_dense_bytes_ += bytes;
            }
        }
        // Recurrent states + 6-layer FP16 KV (6144 cells) + T=1 decode window buffers (~88 MiB).
        int64_t n_mamba = 0;
        uint64_t kv_b = 0;
        for (int64_t l = 0; l < spec.n_layer; ++l) {
            if (spec.block_kind[static_cast<size_t>(l)] == BlockKind::Mamba2) {
                ++n_mamba;
            } else if (spec.block_kind[static_cast<size_t>(l)] == BlockKind::Attention) {
                const int64_t nkv = spec.n_head_kv[static_cast<size_t>(l)];
                kv_b += uint64_t{2} * 6144u * static_cast<uint64_t>(nkv * spec.key_length) * 2u;
            }
        }
        const uint64_t mamba_b = static_cast<uint64_t>(n_mamba) *
                                 (static_cast<uint64_t>(spec.ssm_d_inner * spec.ssm_d_state) * 4u +
                                  static_cast<uint64_t>(std::max<int64_t>(spec.ssm_d_conv - 1, 1) *
                                                        (spec.ssm_d_inner + 2 * spec.ssm_n_group * spec.ssm_d_state)) *
                                      4u);
        stage1_state_bytes_ = mamba_b + kv_b + (16ull << 20);
        // Minimum expert staging window + a modest cache floor for Stage 1 least VRAM estimate.
        stage1_min_expert_bytes_ = 256ull << 20;

        // Resolve special token IDs and retain the text vocabulary prefix for header decoding.
        const std::vector<std::string> vocab = m.meta().string_array("tokenizer.ggml.tokens");
        if (!vocab.empty()) {
            for (size_t i = 0; i < vocab.size(); ++i) {
                if (vocab[i] == "<|img_start|>") tok_img_start_ = static_cast<int32_t>(i);
                else if (vocab[i] == "<|img_end|>") tok_img_end_ = static_cast<int32_t>(i);
                else if (vocab[i] == "<|vis_row|>") tok_vis_row_ = static_cast<int32_t>(i);
                else if (vocab[i] == "<|vis_0|>") tok_vis0_ = static_cast<int32_t>(i);
                else if (vocab[i] == "<|im_end|>") tok_im_end_ = static_cast<int32_t>(i);
            }
            const size_t keep = std::min<size_t>(vocab.size(), static_cast<size_t>(std::max<int32_t>(tok_img_start_, 0)));
            text_vocab_.assign(vocab.begin(), vocab.begin() + static_cast<std::ptrdiff_t>(keep));
        }
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }

    decoder_size_ = std::make_unique<NemotronLabsImageDecoder>();
    if (!decoder_size_->open(vae, s_, err, /*dry=*/true)) return false;
    codebook_size_ = decoder_size_->codebook_size();

    size_t free = 0, total = 0;
    gpu::mem_info(&free, &total);
    auto_budget_ = vram_cap(free);
    note_others();
    return true;
}

void NemotronLabsImagePipeline::set_budget(uint64_t bytes) {
    budget_ = bytes;
    note_others();
}

void NemotronLabsImagePipeline::release(bool all) {
    if (decoder_) {
        if (all) decoder_.reset();
        else decoder_->drop_scratch();
    }
    if (s_ != nullptr) gpu::stream_sync(s_);
}

uint64_t NemotronLabsImagePipeline::held() const { return decoder_ ? decoder_->held_bytes() : 0; }

QiNeed NemotronLabsImagePipeline::need(int64_t n_text, int64_t width, int64_t height,
                                       const std::vector<std::pair<int64_t, int64_t>>& refs, bool mask, int64_t n_neg,
                                       const std::vector<LoraUse>& loras) {
    (void) n_text;
    (void) refs;
    (void) mask;
    (void) n_neg;
    (void) loras;
    const int64_t gh = std::max<int64_t>(1, height / kDownsample);
    const int64_t gw = std::max<int64_t>(1, width / kDownsample);
    const uint64_t s1_least = stage1_dense_bytes_ + stage1_state_bytes_ + stage1_min_expert_bytes_;
    const uint64_t s1_full = stage1_dense_bytes_ + stage1_state_bytes_ + stage1_experts_bytes_;
    const uint64_t s2_need =
        decoder_size_ ? (decoder_size_->weight_bytes() + decoder_size_->scratch_bytes(gh, gw)) : 0;
    QiNeed n;
    n.least = std::max(s1_least, s2_need);
    n.full = std::max(s1_full, s2_need);
    vram_into(n);
    return n;
}

bool NemotronLabsImagePipeline::warm_up_request(QiRequest& r) const {
    // Autoregressive generation loads a 30B PlainModel and emits ~4K tokens, so skip startup warm-up.
    r.ids.clear();
    return true;
}

bool NemotronLabsImagePipeline::parse_tokens(const std::vector<int32_t>& gen, int64_t& gh, int64_t& gw,
                                             std::vector<int32_t>& codes, std::string& header_text,
                                             std::string& err) const {
    codes.clear();
    header_text.clear();

    size_t i = 0;
    while (i < gen.size() && gen[i] != tok_img_start_) ++i;
    if (i >= gen.size()) {
        err = "Nemotron-Labs-Image-30B-A3B: missing <|img_start|> token in generated output";
        return false;
    }
    ++i;

    while (i < gen.size() && gen[i] != tok_vis_row_ && gen[i] != tok_img_end_) {
        const int32_t id = gen[i++];
        if (id >= 0 && static_cast<size_t>(id) < text_vocab_.size())
            header_text += decode_vocab_piece(text_vocab_[static_cast<size_t>(id)]);
    }
    int64_t hdr_h = 0, hdr_w = 0;
    if (!parse_kv_int(header_text, "height=", hdr_h) || !parse_kv_int(header_text, "width=", hdr_w) ||
        hdr_h <= 0 || hdr_w <= 0 || (hdr_h % kDownsample) != 0 || (hdr_w % kDownsample) != 0) {
        err = "Nemotron-Labs-Image-30B-A3B: invalid image header '" + header_text + "'";
        return false;
    }
    gh = hdr_h / kDownsample;
    gw = hdr_w / kDownsample;
    codes.reserve(static_cast<size_t>(gh * gw));

    int64_t rows_seen = 0;
    bool ended = false;
    while (i < gen.size()) {
        const int32_t id = gen[i++];
        if (id == tok_img_end_ || id == tok_im_end_) {
            ended = (id == tok_img_end_);
            break;
        }
        if (id == tok_vis_row_) {
            if (rows_seen > 0 && static_cast<int64_t>(codes.size()) != rows_seen * gw) {
                err = "Nemotron-Labs-Image-30B-A3B: row " + std::to_string(rows_seen - 1) +
                      " had wrong visual token count (expected " + std::to_string(gw) + ")";
                return false;
            }
            ++rows_seen;
            continue;
        }
        if (id < tok_vis0_ || id >= tok_vis0_ + static_cast<int32_t>(codebook_size_)) {
            err = "Nemotron-Labs-Image-30B-A3B: unexpected token id " + std::to_string(id) + " inside visual grid";
            return false;
        }
        codes.push_back(id - tok_vis0_);
    }

    if (!ended) {
        err = "Nemotron-Labs-Image-30B-A3B: missing <|img_end|> terminator (collected " +
              std::to_string(codes.size()) + " visual codes)";
        return false;
    }
    if (rows_seen != gh || static_cast<int64_t>(codes.size()) != gh * gw) {
        err = "Nemotron-Labs-Image-30B-A3B: visual grid mismatch (expected " + std::to_string(gh) + "x" +
              std::to_string(gw) + "=" + std::to_string(gh * gw) + ", got " + std::to_string(rows_seen) +
              " rows / " + std::to_string(codes.size()) + " codes)";
        return false;
    }
    return true;
}

std::vector<uint8_t> NemotronLabsImagePipeline::generate(const QiRequest& r, QiTimes* times, QiPlan* plan,
                                                         const std::function<bool(int, int)>& step,
                                                         const std::function<void(const char*)>& stage) {
    if (!r.refs.empty() || !r.init.rgba.empty() || !r.mask.rgba.empty())
        throw std::invalid_argument("image engine: Nemotron-Labs-Image-30B-A3B does not support edits, img2img, or masks");
    if (!r.loras.empty()) throw std::invalid_argument(no_loras_message());
    if (!r.control_net.empty() || !r.mctl.empty())
        throw std::invalid_argument("image engine: Nemotron-Labs-Image-30B-A3B does not support ControlNet or MCTL");
    if (r.width <= 0 || r.height <= 0 || (r.width % kDownsample) != 0 || (r.height % kDownsample) != 0)
        throw std::invalid_argument("image engine: width and height must be positive multiples of 16");
    if (r.ids.empty()) throw std::invalid_argument("image engine: the prompt is empty");

    // Ensure Stage 2 decoder holds zero VRAM before Stage 1 opens PlainModel.
    if (decoder_) {
        decoder_.reset();
        if (s_ != nullptr) gpu::stream_sync(s_);
    }

    const int64_t req_gh = r.height / kDownsample;
    const int64_t req_gw = r.width / kDownsample;
    const int64_t expected_tokens = req_gh * req_gw + req_gh + 24;
    const int64_t max_new = std::max<int64_t>(4352, req_gh * req_gw + req_gh + 64);
    const int64_t n_prompt = static_cast<int64_t>(r.ids.size());

    if (times != nullptr) *times = {};
    if (plan != nullptr) {
        *plan = {};
        plan->budget = budget();
        plan->fixed = stage1_dense_bytes_ + stage1_state_bytes_;
        plan->vae = decoder_size_ ? (decoder_size_->weight_bytes() + decoder_size_->scratch_bytes(req_gh, req_gw)) : 0;
    }

    std::vector<int32_t> generated;
    generated.reserve(static_cast<size_t>(expected_tokens));

    // ---- Stage 1: Autoregressive backbone via shared PlainModel (stateless max_t=1, FP16 KV) ----
    const auto t_s1_start = Clock::now();
    {
        core::PlainOptions opt;
        opt.gguf = dit_path_;
        opt.max_t = 1;
        opt.max_cells = std::max<int64_t>(6144, n_prompt + max_new + 64);
        opt.spec = 0;
        opt.batch_slots = 0;
        opt.kv_grow = 0;
        opt.kv_auto = false;
        opt.kv_int8 = false;
        opt.kv_q4 = 0;
        opt.kv_tcq = 0;
        opt.prompt_chunk = 4096;
        if (budget_ > 0) {
            const uint64_t b = budget();
            const uint64_t fixed = stage1_dense_bytes_ + stage1_state_bytes_;
            opt.vram_free_mib = static_cast<int64_t>((b > fixed ? (b - fixed) : 0) >> 20);
        }

        auto model = std::make_unique<core::PlainModel>();
        std::string err;
        if (!model->load(opt, err)) throw std::runtime_error("image engine (Stage 1 load): " + err);
        if (!model->reset(err)) throw std::runtime_error("image engine (Stage 1 reset): " + err);

        const float temp = r.temperature < 0.0f ? kDefaultTemperature : r.temperature;
        kernels::SamplerParams sp{};
        sp.greedy = (temp <= 0.0f);
        sp.temperature = sp.greedy ? 0.0f : temp;
        sp.top_k = 0;
        sp.top_p = 1.0f;
        sp.min_p = 0.0f;
        sp.seed = r.seed;
        model->set_sampler(sp);

        if (stage) stage("text");
        const auto t_prefill_start = Clock::now();
        int32_t next_tok = 0;
        if (!model->prompt(r.ids.data(), n_prompt, 0, &next_tok, nullptr, err)) {
            if (!err.empty()) throw std::runtime_error("image engine (Stage 1 prefill): " + err);
            // Low-VRAM (4 GB) fallback: prompt_chunk auto-degraded to 0 -> decode-window prefill.
            if (!model->forward_run(r.ids.data(), n_prompt, 0, &next_tok, nullptr, err))
                throw std::runtime_error("image engine (Stage 1 prefill windows): " + err);
        }
        const auto t_prefill_end = Clock::now();
        if (times != nullptr)
            times->text = std::chrono::duration<double>(t_prefill_end - t_prefill_start).count();

        if (stage) stage("sampling");
        const auto t_gen_start = Clock::now();
        int64_t pos = n_prompt;
        int64_t rows_done = 0;
        const int total_steps = static_cast<int>(std::max<int64_t>(1, req_gh));

        for (int64_t k = 0; k < max_new; ++k) {
            generated.push_back(next_tok);
            if (next_tok == tok_img_end_ || next_tok == tok_im_end_) break;
            if (next_tok == tok_vis_row_) {
                ++rows_done;
                if (step && !step(static_cast<int>(std::min<int64_t>(rows_done, total_steps)), total_steps)) {
                    model.reset();
                    if (s_ != nullptr) gpu::stream_sync(s_);
                    throw QiStopped();
                }
            }
            if (k + 1 >= max_new) break;
            const int32_t cur = next_tok;
            if (!model->forward(&cur, 1, pos, &next_tok, nullptr, err))
                throw std::runtime_error("image engine (Stage 1 decode): " + err);
            ++pos;
        }
        const auto t_gen_end = Clock::now();
        if (times != nullptr)
            times->sampling = std::chrono::duration<double>(t_gen_end - t_gen_start).count();

        // Explicitly destroy PlainModel and synchronize GPU to release 100% of Stage 1 VRAM before Stage 2.
        model.reset();
    }
    if (s_ != nullptr) gpu::stream_sync(s_);
    if (const char* vlog = strata::env_get("VRAM_LOG"); vlog != nullptr && vlog[0] != '\0' && vlog[0] != '0') {
        size_t free_after = 0, total_after = 0;
        gpu::mem_info(&free_after, &total_after);
        std::fprintf(stderr, "nemotron-labs-image: stage1_released device_held_mib=%.2f free_mib=%.2f total_mib=%.2f\n",
                     static_cast<double>(gpu::device_held()) / (1024.0 * 1024.0),
                     static_cast<double>(free_after) / (1024.0 * 1024.0),
                     static_cast<double>(total_after) / (1024.0 * 1024.0));
        std::fflush(stderr);
    }
    (void) t_s1_start;

    int64_t gh = 0, gw = 0;
    std::vector<int32_t> codes;
    std::string header_text, err;
    const bool parsed = parse_tokens(generated, gh, gw, codes, header_text, err);
    if (const char* dump = strata::env_get("NEMOTRON_DUMP_GEN"); dump != nullptr && dump[0] != '\0')
        maybe_dump_gen(dump, r.ids, generated, header_text, codes, gh, gw);
    if (!parsed) throw std::runtime_error("image engine: " + err);
    if (gh * kDownsample != r.height || gw * kDownsample != r.width) {
        throw std::runtime_error("image engine: Nemotron-Labs-Image-30B-A3B generated " +
                                 std::to_string(gw * kDownsample) + "x" + std::to_string(gh * kDownsample) +
                                 " instead of requested " + std::to_string(r.width) + "x" + std::to_string(r.height));
    }

    // ---- Stage 2: Clean-room L24SQ ViT decoder ----
    if (stage) stage("decode");
    const auto t_dec_start = Clock::now();
    decoder_ = std::make_unique<NemotronLabsImageDecoder>();
    if (!decoder_->open(vae_path_, s_, err, /*dry=*/false)) {
        decoder_.reset();
        throw std::runtime_error("image engine (Stage 2 L24SQ open): " + err);
    }
    std::vector<uint8_t> rgba;
    const bool ok = decoder_->decode_codes(codes.data(), gh, gw, rgba, err);
    decoder_->drop_scratch();
    // Always release Stage 2 decoder weights after decoding so VRAM returns to baseline between requests.
    decoder_.reset();
    if (s_ != nullptr) gpu::stream_sync(s_);
    if (!ok) throw std::runtime_error("image engine (Stage 2 L24SQ decode): " + err);

    const auto t_dec_end = Clock::now();
    if (times != nullptr) times->decode = std::chrono::duration<double>(t_dec_end - t_dec_start).count();
    return rgba;
}

}  // namespace strata::image
