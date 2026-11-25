# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""ERNIE 5.5 Flash Preview's first layers on the CPU in float64: the reference the engine's floating-point base path
(src/ernie5_5/) is held against, layer by layer.

    python tools/ernie5_5_ref.py --model <ERNIE dir> --tokens ids.txt --layers 8 --out <dir>
        [--head] [--inputs <engine dump dir>] [--routes <engine dump dir>]

It reads the checkpoint's own bytes (a safetensors reader of its own, no torch dtype of FP8 or E8M0): BF16 and F32 as
they are, FP8 E4M3 times its 128 x 128 block scale, MXFP4 (even_low nibbles, E2M1 times the E8M0 scale of 32 values).
Every product is float64.  The forward is the model's as vLLM 0.32.0 and vLLM-ERNIE compute it (the data folder's
ERNIE-IMPL2 ARITH-2.md, section by section), written in the plain form where the engine takes a shortcut: the DSA
layers' attention up-projects every cached latent through kv_b (the engine absorbs kv_b into the query), the indexer
scores every candidate cell, the HCA attention one masked softmax over the raw rows and the compressed blocks.

Out (`--out`): `l<L>.f32`, the four mHC streams after layer L ([T][4][4096] float32); `route<L>.i32` /
`route<L>.f32`, each MoE layer's experts and weights ([T][10]); `idx<L>.f32`, a DSA layer's indexer scores
([T][T], NaN where a cell is no candidate) and `sel<L>.i32` its picks ([T][2048], -1 padded); with `--head`,
`logits.f32` ([T][vocab]) from the head over the last layer's streams (the model's contraction, norm, lm_head and
multimax, as if the layers ended there).

`--inputs DIR`: each layer reads the engine's streams before it (DIR/l<L-1>.f32; layer 0 the embeddings), so a
layer's difference is its own and not the ones before it.  `--routes DIR`: the MoE layers take the engine's experts
(DIR/route<L>.i32) instead of their own picks, when a near tie picked another one.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys

import numpy as np
import torch

F64 = torch.float64
HC, N, VOCAB = 4, 4096, 201216
WINDOW, RATIO, TOPK = 128, 128, 2048
E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], np.float64)


def e4m3_table() -> np.ndarray:
    """E4M3FN from the bits: exponent bias 7, 3 mantissa bits, 0x7F/0xFF NaN."""
    t = np.zeros(256, np.float64)
    for b in range(256):
        s, e, m = b >> 7, (b >> 3) & 15, b & 7
        v = m * 2.0 ** -9 if e == 0 else 2.0 ** (e - 7) * (1 + m / 8)
        t[b] = math.nan if (b & 0x7F) == 0x7F else (-v if s else v)
    return t


E4M3 = e4m3_table()


class Checkpoint:
    """The model folder's shards, each header read once and each file mapped when first asked."""

    def __init__(self, folder: str) -> None:
        self.folder = folder
        with open(os.path.join(folder, "model.safetensors.index.json"), encoding="utf-8") as f:
            self.where = json.load(f)["weight_map"]
        self.headers: dict[str, tuple[int, dict]] = {}
        self.maps: dict[str, np.memmap] = {}

    def raw(self, name: str) -> tuple[str, list[int], np.ndarray]:
        file = self.where[name]
        if file not in self.headers:
            with open(os.path.join(self.folder, file), "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                self.headers[file] = (8 + n, json.loads(f.read(n)))
            self.maps[file] = np.memmap(os.path.join(self.folder, file), np.uint8, "r")
        base, header = self.headers[file]
        t = header[name]
        a, b = t["data_offsets"]
        return t["dtype"], t["shape"], self.maps[file][base + a:base + b]

    def get(self, name: str) -> torch.Tensor:
        """The tensor's values in float64 (an FP8 weight times its block scale)."""
        dtype, shape, b = self.raw(name)
        if dtype == "BF16":
            v = (b.view(np.uint16).astype(np.uint32) << 16).view(np.float32).astype(np.float64)
        elif dtype == "F32":
            v = b.view(np.float32).astype(np.float64)
        elif dtype == "F8_E4M3":
            v = E4M3[b].reshape(shape)
            _, sshape, sb = self.raw(name + "_scale_inv")
            s = sb.view(np.float32).astype(np.float64).reshape(sshape)
            s = np.repeat(np.repeat(s, 128, 0)[:shape[0]], 128, 1)[:, :shape[1]]
            v = v * s
        else:
            raise ValueError(f"{name}: dtype {dtype}")
        return torch.from_numpy(np.ascontiguousarray(v).reshape(shape))

    def expert(self, name: str) -> torch.Tensor:
        """An MXFP4 weight [n, k]: byte i of a row holds value 2i low, 2i+1 high; scale 2^(e - 127) a 32 values."""
        _, shape, b = self.raw(name)
        _, sshape, sb = self.raw(name + "_scale_inv")
        q = b.reshape(shape[0], shape[1])
        v = np.empty((shape[0], shape[1] * 2), np.float64)
        v[:, 0::2] = E2M1[q & 15]
        v[:, 1::2] = E2M1[q >> 4]
        s = np.ldexp(1.0, sb.reshape(sshape).astype(np.int32) - 127)
        return torch.from_numpy(v * np.repeat(s, 32, 1))


def rms(x: torch.Tensor, w: torch.Tensor | None, eps: float = 1e-6) -> torch.Tensor:
    y = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)
    return y if w is None else y * w


def inv_freq(theta: float, dim: int, factor: float = 1.0, orig: float = 65536, fast: float = 32,
             slow: float = 1) -> torch.Tensor:
    """vLLM's rotary inverse frequencies (DeepSeek's YaRN blend when factor > 1), float32 as its cos/sin cache."""
    i = np.arange(0, dim, 2, dtype=np.float64) / dim
    ex = 1.0 / theta ** i
    if factor > 1:
        def corr(rot: float) -> float:
            return dim * math.log(orig / (rot * 2 * math.pi)) / (2 * math.log(theta))
        lo, hi = float(max(math.floor(corr(fast)), 0)), float(min(math.ceil(corr(slow)), dim - 1))
        hi = hi + 0.001 if lo == hi else hi
        ramp = np.clip((np.arange(dim // 2) - lo) / (hi - lo), 0, 1)
        mask = 1 - ramp
        ex = ex / factor * (1 - mask) + ex * mask
    return torch.from_numpy(ex.astype(np.float32))


def angles(pos: torch.Tensor, inv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    a = (pos.to(torch.float32)[:, None] * inv[None, :]).to(F64)   # position x frequency in float32 (vLLM's table)
    return torch.cos(a), torch.sin(a)


def rope_gptj(x: torch.Tensor, cs: tuple[torch.Tensor, torch.Tensor], inverse: bool = False) -> torch.Tensor:
    """Pairs (2i, 2i+1) of the last axis turned; x [T, ..., 2R], cos/sin [T, R]."""
    c, s = cs
    shape = (x.shape[0],) + (1,) * (x.dim() - 2) + (c.shape[1],)
    c, s = c.reshape(shape), s.reshape(shape) * (-1 if inverse else 1)
    e, o = x[..., 0::2], x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = e * c - o * s
    out[..., 1::2] = e * s + o * c
    return out


def rope_neox(x: torch.Tensor, cs: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    """Pairs (i, i + R) of the last axis turned; x [T, ..., 2R]."""
    c, s = cs
    shape = (x.shape[0],) + (1,) * (x.dim() - 2) + (c.shape[1],)
    c, s = c.reshape(shape), s.reshape(shape)
    r = c.shape[-1]
    a, b = x[..., :r], x[..., r:]
    return torch.cat([a * c - b * s, a * s + b * c], -1)


def situ(g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    return 4 * torch.tanh(g / 4) * torch.sigmoid(g) * (25 * torch.tanh(u / 25))


def softmax_sink(s: torch.Tensor, sink: torch.Tensor) -> torch.Tensor:
    """softmax over the last axis with one more logit `sink` (value 0) in the denominator; -inf entries count 0."""
    m = torch.maximum(s.amax(-1, keepdim=True), sink)
    e = torch.exp(s - m)
    return e / (e.sum(-1, keepdim=True) + torch.exp(sink - m))


class Ref:
    def __init__(self, ck: Checkpoint) -> None:
        self.ck = ck
        with open(os.path.join(ck.folder, "config.json"), encoding="utf-8") as f:
            self.cfg = json.load(f)
        self.inv_hca = inv_freq(160000.0, 64, 16.0, 65536, 32, 1)
        self.inv_dsa = inv_freq(8e6, 64)

    def w(self, name: str) -> torch.Tensor:
        return self.ck.get(name)

    def hc_pre(self, h: torch.Tensor, p: str) -> tuple[torch.Tensor, ...]:
        """ERNIE's mHC read: the RMS factor 1 / (sqrt(mean) + eps), then vLLM's mhc_pre."""
        fn = self.w(p + "mapping_proj.weight").t()            # file [in, out]
        base = self.w(p + "bias")
        sc = [self.w(p + a).item() for a in ("alpha_pre", "alpha_post", "alpha_res")]
        flat = h.reshape(h.shape[0], -1)
        mixes = (flat @ fn.t()) / (flat.square().mean(-1, keepdim=True).sqrt() + 1e-6)
        eps = 1e-6
        pre = torch.sigmoid(mixes[:, :4] * sc[0] + base[:4]) + eps
        post = 2 * torch.sigmoid(mixes[:, 4:8] * sc[1] + base[4:8])
        comb = mixes[:, 8:].reshape(-1, 4, 4) * sc[2] + base[8:].reshape(1, 4, 4)
        comb = torch.softmax(comb, -1) + eps
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
        for _ in range(self.cfg["hc_sinkhorn_iters"] - 1):
            comb = comb / (comb.sum(-1, keepdim=True) + eps)
            comb = comb / (comb.sum(-2, keepdim=True) + eps)
        y = (pre[:, :, None] * h).sum(1)
        return y, post, comb

    @staticmethod
    def hc_post(f: torch.Tensor, h: torch.Tensor, post: torch.Tensor, comb: torch.Tensor) -> torch.Tensor:
        return torch.einsum("tij,tid->tjd", comb, h) + post[:, :, None] * f[:, None, :]

    def vha(self, a: str, o: torch.Tensor) -> torch.Tensor:
        u, v = self.w(a + "vha_postmix_U"), self.w(a + "vha_postmix_V")
        m = torch.eye(u.shape[0], dtype=F64) + v @ u.t()
        return torch.einsum("hg,tgd->thd", m, o)

    def hca(self, x: torch.Tensor, pos: torch.Tensor, a: str) -> torch.Tensor:
        T, c = x.shape[0], a + "core_attention."
        qr = rms(x @ self.w(a + "linear_q_down_proj.weight").t(), self.w(a + "q_layernorm.weight"))
        kv = rms(x @ self.w(a + "linear_kv_proj.weight").t(), self.w(a + "kv_layernorm.weight"))
        q = (qr @ self.w(a + "linear_q_up_proj.weight").t()).reshape(T, 64, 512)
        q = rms(q, None)                                       # per head, no weight
        cs = angles(pos, self.inv_hca)
        q[..., 448:] = rope_gptj(q[..., 448:], cs)
        kv[:, 448:] = rope_gptj(kv[:, 448:], cs)
        gate = torch.sigmoid(qr @ self.w(a + "gate_proj.weight").t())
        # the compressor: per dimension a softmax over the block's 128 tokens, then RMSNorm and the rotation at 128 c
        kvc = x @ self.w(c + "compressor.linear_wkv.weight").t()
        score = x @ self.w(c + "compressor.linear_wgate.weight").t()
        ape, nw = self.w(c + "compressor.ape"), self.w(c + "compressor.norm.weight")
        nb = T // RATIO
        comp = torch.zeros(nb, 512, dtype=F64)
        for b in range(nb):
            r = slice(b * RATIO, (b + 1) * RATIO)
            wgt = torch.softmax(score[r] + ape, 0)
            comp[b] = rms((wgt * kvc[r]).sum(0), nw)
        if nb:
            comp[:, 448:] = rope_gptj(comp[:, 448:], angles(torch.arange(nb) * RATIO, self.inv_hca))
        # the attention: the window's raw rows and the completed blocks, one softmax with the sink
        keys = torch.cat([kv, comp], 0)
        p = pos[:, None]
        j = torch.arange(T)[None, :]
        visible = torch.cat([(j <= p) & (j > p - WINDOW), torch.arange(nb)[None, :] < (p + 1) // RATIO], 1)
        sink = self.w(c + "attn_sink")
        o = torch.empty(T, 64, 512, dtype=F64)
        for h0 in range(0, 64, 8):
            s = torch.einsum("thd,jd->thj", q[:, h0:h0 + 8], keys) * 512 ** -0.5
            s = s.masked_fill(~visible[:, None, :], -math.inf)
            o[:, h0:h0 + 8] = softmax_sink(s, sink[h0:h0 + 8][None, :, None]) @ keys
        o = self.vha(a, o)
        o[..., 448:] = rope_gptj(o[..., 448:], cs, inverse=True)
        wo_a = self.w(a + "linear_o_group_proj").reshape(8, 1024, 4096)
        z = torch.einsum("gij,tgj->tgi", wo_a, o.reshape(T, 8, 4096)).reshape(T, 8192)
        return (z * gate) @ self.w(a + "o_proj.weight").t()

    def dsa(self, x: torch.Tensor, pos: torch.Tensor, a: str, layer: int, out: str | None) -> torch.Tensor:
        T, c = x.shape[0], a + "core_attention."
        qc = rms(x @ self.w(a + "q_a_proj.weight").t(), self.w(a + "q_a_layernorm.weight"))
        kvl = x @ self.w(a + "kv_a_proj_with_mqa.weight").t()
        lat = rms(kvl[:, :512], self.w(a + "kv_a_layernorm.weight"))
        cs = angles(pos, self.inv_dsa)
        kpe = rope_gptj(kvl[:, 512:], cs)
        gate = torch.sigmoid(qc @ self.w(a + "gate_proj.weight").t())
        q = (qc @ self.w(a + "q_b_proj.weight").t()).reshape(T, 64, 256)
        qpe = rope_gptj(q[..., 192:], cs)
        kvb = self.w(a + "kv_b_proj.weight").reshape(64, 448, 512)
        knope = torch.einsum("hij,tj->thi", kvb[:, :192], lat)    # every cell's keys and values up-projected
        v = torch.einsum("hij,tj->thi", kvb[:, 192:], lat)
        # the indexer: LayerNorm'd key, neox rotation of the first 64, scores sum_h w relu(q . k)
        iq = (qc @ self.w(c + "indexer.wq_b.weight").t()).reshape(T, 64, 128)
        iq[..., :64] = rope_neox(iq[..., :64], cs)
        ik = x @ self.w(c + "indexer.wk.weight").t()
        ik = (ik - ik.mean(-1, keepdim=True)) * torch.rsqrt(ik.var(-1, unbiased=False, keepdim=True) + 1e-6)
        ik = ik * self.w(c + "indexer.k_norm.weight") + self.w(c + "indexer.k_norm.bias")
        ik[:, :64] = rope_neox(ik[:, :64], cs)
        iw = (x @ self.w(c + "indexer.weights_proj.weight").t()) * 128 ** -0.5 * 64 ** -0.5
        scores = torch.zeros(T, T, dtype=F64)
        for h in range(64):
            scores += iw[:, h:h + 1] * torch.relu(iq[:, h] @ ik.t())
        p = pos[:, None]
        j = torch.arange(T)[None, :]
        cand = j <= p - WINDOW
        scores = scores.masked_fill(~cand, math.nan)
        sel = torch.full((T, TOPK), -1, dtype=torch.int32)
        mask = (j <= p) & (j > p - WINDOW)
        for t in range(T):
            n = min(max(int(pos[t]) + 1 - WINDOW, 0), TOPK)
            if n == 0:
                continue
            s = scores[t, :int(pos[t]) + 1 - WINDOW]
            order = np.argsort(-s.numpy(), kind="stable")[:n]    # ties to the lower cell
            sel[t, :n] = torch.from_numpy(np.sort(order).astype(np.int32))
            mask[t, order] = True
        if out:
            scores.to(torch.float32).numpy().tofile(f"{out}/idx{layer}.f32")
            sel.numpy().tofile(f"{out}/sel{layer}.i32")
        sink = self.w(c + "softmax_offset")
        o = torch.empty(T, 64, 256, dtype=F64)
        for h0 in range(0, 64, 8):
            s = (torch.einsum("thd,jhd->thj", q[:, h0:h0 + 8, :192], knope[:, h0:h0 + 8]) +
                 torch.einsum("thd,jd->thj", qpe[:, h0:h0 + 8], kpe)) * 256 ** -0.5
            s = s.masked_fill(~mask[:, None, :], -math.inf)
            o[:, h0:h0 + 8] = torch.einsum("thj,jhd->thd", softmax_sink(s, sink[h0:h0 + 8][None, :, None]),
                                           v[:, h0:h0 + 8])
        o = self.vha(a, o)
        return (o.reshape(T, -1) * gate) @ self.w(a + "o_proj.weight").t()

    def ffn(self, x: torch.Tensor, p: str, layer: int, out: str | None, routes: str | None) -> torch.Tensor:
        if layer < self.cfg["first_k_dense_replace"]:
            m = p + "mlp."
            g, u = x @ self.w(m + "gate_proj.weight").t(), x @ self.w(m + "up_proj.weight").t()
            return situ(g, u) @ self.w(m + "down_proj.weight").t()
        m, T, K = p + "block_sparse_moe.", x.shape[0], self.cfg["num_experts_per_tok"]
        logits = x @ torch.cat([self.w(m + "gate.weight"), self.w(m + "gate.weight_1")]).t()
        E = logits.shape[1] // 2
        score = torch.sigmoid(logits[:, :E]) + torch.sigmoid(logits[:, E:])
        choice = score + self.w(m + "e_score_correction_bias")
        if routes:
            ids = torch.from_numpy(np.fromfile(f"{routes}/route{layer}.i32", np.int32).reshape(T, K).astype(np.int64))
        else:
            ids = torch.from_numpy(np.argsort(-choice.numpy(), 1, kind="stable")[:, :K].copy())
        wts = torch.gather(score, 1, ids)
        wts = wts / wts.sum(1, keepdim=True).clamp_min(1e-20) * self.w(m + "gate.routed_scaling_factor_param")[ids]
        if out:
            ids.to(torch.int32).numpy().tofile(f"{out}/route{layer}.i32")
            wts.to(torch.float32).numpy().tofile(f"{out}/route{layer}.f32")
        s = m + "shared_experts."
        shared = situ(x @ self.w(s + "w1.weight").t(), x @ self.w(s + "w3.weight").t()) @ self.w(s + "w2.weight").t()
        h = x @ self.w(m + "fc1_latent_proj.weight").t()
        r = torch.zeros_like(h)
        for e in torch.unique(ids).tolist():
            t, k = (ids == e).nonzero(as_tuple=True)
            ep = f"{m}experts.{e}."
            y = situ(h[t] @ self.ck.expert(ep + "w1.weight").t(), h[t] @ self.ck.expert(ep + "w3.weight").t())
            r.index_add_(0, t, wts[t, k][:, None] * (y @ self.ck.expert(ep + "w2.weight").t()))
        return shared + rms(r, self.w(m + "latent_norm.weight")) @ self.w(m + "fc2_latent_proj.weight").t()

    def layer(self, h: torch.Tensor, pos: torch.Tensor, layer: int, out: str | None,
              routes: str | None) -> torch.Tensor:
        p = f"model.layers.{layer}."
        y, post, comb = self.hc_pre(h, p + "self_attention_hyper_connection.")
        x = rms(y, self.w(p + "input_layernorm.weight"))
        a = p + "self_attn."
        f = self.hca(x, pos, a) if self.cfg["compress_ratios"][layer] > 0 else self.dsa(x, pos, a, layer, out)
        h = self.hc_post(f, h, post, comb)
        y, post, comb = self.hc_pre(h, p + "mlp_hyper_connection.")
        x = rms(y, self.w(p + "post_attention_layernorm.weight"))
        return self.hc_post(self.ffn(x, p, layer, out, routes), h, post, comb)

    def head(self, h: torch.Tensor) -> torch.Tensor:
        flat = h.reshape(h.shape[0], -1)
        fn = self.w("model.mhc_contract.hc_head_fn").t()       # file [in, out]
        mix = (flat @ fn.t()) * torch.rsqrt(flat.square().mean(-1, keepdim=True) + 1e-6)
        pre = torch.sigmoid(mix * self.w("model.mhc_contract.hc_head_scale") +
                            self.w("model.mhc_contract.hc_head_base")) + 1e-6
        y = rms((pre[:, :, None] * h).sum(1), self.w("model.norm.weight"))
        x = y @ self.w("lm_head.weight").t()
        r, ts = self.w("model.lm_head.multimax_ranges"), self.w("model.lm_head.multimax_ts")
        return (x + ts[0] * torch.relu(r[0] - x) + ts[1] * torch.relu(x - r[1]) + ts[2] * torch.relu(r[2] - x) ** 2 +
                ts[3] * torch.relu(x - r[3]) ** 2)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokens", required=True, help="token ids, commas or whitespace")
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--out", required=True)
    ap.add_argument("--head", action="store_true")
    ap.add_argument("--inputs", help="the engine's dumps: each layer from the engine's streams before it")
    ap.add_argument("--routes", help="the engine's dumps: the MoE layers take its experts")
    a = ap.parse_args()
    with open(a.tokens, encoding="utf-8") as f:
        ids = [int(t) for t in f.read().replace(",", " ").split()]
    os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(os.cpu_count() or 1)
    ref = Ref(Checkpoint(a.model))
    T = len(ids)
    pos = torch.arange(T)
    emb = ref.ck.raw("model.embed_tokens.weight")[2].view(np.uint16).reshape(VOCAB, N)[ids]
    x = torch.from_numpy((emb.astype(np.uint32) << 16).view(np.float32).astype(np.float64))
    h = x[:, None, :].expand(T, HC, N).clone()
    for li in range(a.layers):
        if a.inputs and li > 0:
            prev = np.fromfile(f"{a.inputs}/l{li - 1}.f32", np.float32)
            h = torch.from_numpy(prev.reshape(T, HC, N).astype(np.float64))
        h = ref.layer(h, pos, li, a.out, a.routes)
        h.to(torch.float32).numpy().tofile(f"{a.out}/l{li}.f32")
        print(f"layer {li} done", flush=True)
    if a.head:
        ref.head(h).to(torch.float32).numpy().tofile(f"{a.out}/logits.f32")
        print("head done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
