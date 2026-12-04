# SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
"""tools/mtp_rt.py - plan v0.3 P6: the MTP draft layer's runtime files, from the packed MTP GGUF.

    python tools/mtp_rt.py --gguf <Strata>/mtp-bf16/mtp-q2_0.gguf --out <Strata>/mtp-bf16/rt

Writes
  experts.bin   512 routed experts in the engine's blob layout (`include/strata/kernels/cpu/expert.hpp`): gate/up
                rows interleaved (2r = gate r, 2r+1 = up r), then down rows; the Q2_0 codes in one plane and the fp16
                scales in another.  A lossless relayout of the GGUF's Q2_0 blocks (same bytes, `cpu_expert_fixture.py`).
  dense.bin     every other tensor: the large projections quantized to Q8_0 (ggml's reference rounding) so the
                engine's multi-column MMVQ can run them; the hyper-connection and router weights kept BF16; the
                RMSNorm weights as F32 with the Gemma "+1" applied (vLLM GemmaRMSNorm scales by 1 + w).
  dense.txt     one line per tensor: name kind rows cols offset bytes   (kind = q8_0 | bf16 | f32)
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import add_gguf_py  # noqa: E402
add_gguf_py()
import gguf  # noqa: E402

H, FF, NE = 2560, 640, 512
BLOB = 3 * (H * FF * 18 // 64)
Q8 = {"fc_embedding.weight", "fc_hidden.weight", "self_attn.q_proj.weight", "self_attn.k_proj.weight",
      "self_attn.v_proj.weight", "self_attn.o_proj.weight", "self_attn.indexer.index_qk_proj.weight",
      "mlp.shared_expert.gate_proj.weight", "mlp.shared_expert.up_proj.weight", "mlp.shared_expert.down_proj.weight"}


def q8_0(x: np.ndarray) -> bytes:
    """ggml quantize_row_q8_0_ref over rows of a 2-D float32 array: 32-value blocks, fp16 d = amax / 127."""
    b = x.reshape(-1, 32).astype(np.float32)
    amax = np.abs(b).max(axis=1)
    d = amax / 127.0
    inv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), 0.0).astype(np.float32)
    v = b * inv[:, None]
    q = (np.sign(v) * np.floor(np.abs(v) + 0.5)).astype(np.int8)
    out = np.empty((b.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


def quantize_q2_0_rows(w: np.ndarray) -> np.ndarray:
    """Vectorized Q2_0 quantization per docs/q2_0-contract.md: (rows, cols) f32 -> (rows, cols // 64, 18) uint8."""
    rows, cols = w.shape
    assert cols % 64 == 0, (rows, cols)
    blocks = np.ascontiguousarray(w, dtype=np.float32).reshape(-1, 64)
    d = np.max(np.abs(blocks), axis=1)
    safe_d = np.where(d > 0.0, d, 1.0)
    code = np.where(d[:, None] > 0.0,
                    np.clip(np.rint(blocks / safe_d[:, None]).astype(np.int32) + 1, 0, 3), 0).astype(np.uint8)
    c4 = code.reshape(-1, 16, 4)
    packed = (c4[:, :, 0] | (c4[:, :, 1] << 2) | (c4[:, :, 2] << 4) | (c4[:, :, 3] << 6)).astype(np.uint8)
    out = np.empty((blocks.shape[0], 18), dtype=np.uint8)
    out[:, :2] = d.astype("<f2").view(np.uint8).reshape(-1, 2)
    out[:, 2:] = packed
    return out.reshape(rows, cols // 64, 18)


def blob_of(gu: np.ndarray, dn: np.ndarray, h: int = H, ff: int = FF) -> bytes:
    """gu: (2*ff, h//64*18) Q2_0 rows (gate rows 0..ff-1, up rows ff..2*ff-1); dn: (h, ff//64*18)."""
    gub = gu.reshape(2 * ff, h // 64, 18)
    inter = np.empty_like(gub)
    inter[0::2] = gub[:ff]
    inter[1::2] = gub[ff:]
    dnb = dn.reshape(h, ff // 64, 18)
    parts = [inter[:, :, 2:].tobytes(), dnb[:, :, 2:].tobytes(), inter[:, :, :2].tobytes(), dnb[:, :, :2].tobytes()]
    out = b"".join(parts)
    want = 3 * (h * ff * 18 // 64)
    assert len(out) == want, (len(out), want)
    return out


def _dequant_tensor(t) -> np.ndarray:
    """GGUF tensor -> float32 array shaped (ne_last, ..., ne0) (row-major)."""
    data = np.asarray(t.data)
    qtype = t.tensor_type
    if qtype == gguf.GGMLQuantizationType.F32:
        vals = data.astype(np.float32)
    elif qtype == gguf.GGMLQuantizationType.F16:
        vals = data.astype(np.float32)
    elif qtype == gguf.GGMLQuantizationType.BF16:
        vals = (data.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    else:
        vals = gguf.quants.dequantize(data, qtype).astype(np.float32)
    shape = tuple(int(x) for x in reversed(t.shape))
    return vals.reshape(shape)


def _to_bf16_bytes(x: np.ndarray) -> bytes:
    return gguf.quants.quantize(np.ascontiguousarray(x, dtype=np.float32), gguf.GGMLQuantizationType.BF16).tobytes()


def _write_qwen4_gguf(r: gguf.GGUFReader, tens: dict, blk: int, out: Path) -> int:
    """Build runtime MTP files from a qwen4exp GGUF carrying blk.<blk>.* (e.g. Qwen4-35B-A3B MTP GGUF or trunk+MTP).
    GGUF norm weights already include the Gemma +1 fold, so they are copied verbatim as F32."""
    arch = str(r.fields["general.architecture"].contents()) if "general.architecture" in r.fields else "qwen4exp"
    h = int(r.fields[f"{arch}.embedding_length"].contents())
    ff = int(r.fields[f"{arch}.expert_feed_forward_length"].contents())
    ne = int(r.fields[f"{arch}.expert_count"].contents())
    hc = int(r.fields[f"{arch}.hyper_connection.count"].contents())
    hc_lr = int(r.fields[f"{arch}.hyper_connection.low_rank"].contents())
    pfx = f"blk.{blk}."

    t_gate = tens[pfx + "ffn_gate_exps.weight"]
    t_up = tens[pfx + "ffn_up_exps.weight"]
    t_dn = tens[pfx + "ffn_down_exps.weight"]
    g_raw = np.asarray(t_gate.data)
    u_raw = np.asarray(t_up.data)
    d_raw = np.asarray(t_dn.data)
    assert g_raw.shape[0] == ne and u_raw.shape[0] == ne and d_raw.shape[0] == ne, (
        g_raw.shape, u_raw.shape, d_raw.shape)

    def dequant_slice(raw_slice: np.ndarray, qtype, shape: tuple[int, int]) -> np.ndarray:
        if qtype == gguf.GGMLQuantizationType.F32:
            return raw_slice.astype(np.float32).reshape(shape)
        if qtype == gguf.GGMLQuantizationType.F16:
            return raw_slice.astype(np.float32).reshape(shape)
        if qtype == gguf.GGMLQuantizationType.BF16:
            return (raw_slice.view(np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(shape)
        return gguf.quants.dequantize(raw_slice, qtype).astype(np.float32).reshape(shape)

    blob_bytes = 3 * (h * ff * 18 // 64)
    with open(out / "experts.bin", "wb") as f:
        for e in range(ne):
            g_q = quantize_q2_0_rows(dequant_slice(g_raw[e], t_gate.tensor_type, (ff, h)))
            u_q = quantize_q2_0_rows(dequant_slice(u_raw[e], t_up.tensor_type, (ff, h)))
            d_q = quantize_q2_0_rows(dequant_slice(d_raw[e], t_dn.tensor_type, (h, ff)))
            gu = np.concatenate([g_q, u_q], axis=0).reshape(2 * ff, (h // 64) * 18)
            f.write(blob_of(gu, d_q.reshape(h, (ff // 64) * 18), h, ff))

    direct = [
        ("nextn.enorm.weight", "pre_fc_norm_embedding.weight", "f32"),
        ("nextn.hnorm.weight", "pre_fc_norm_hidden.weight", "f32"),
        ("hc_attn_norm.weight", "attn_hyper_connection.hc_norm.weight", "f32"),
        ("hc_attn_up.weight", "attn_hyper_connection.input_mix_weight_up.weight", "bf16"),
        ("attn_q.weight", "self_attn.q_proj.weight", "q8_0"),
        ("attn_k.weight", "self_attn.k_proj.weight", "q8_0"),
        ("attn_v.weight", "self_attn.v_proj.weight", "q8_0"),
        ("attn_output.weight", "self_attn.o_proj.weight", "q8_0"),
        ("attn_q_norm.weight", "self_attn.q_norm.weight", "f32"),
        ("attn_k_norm.weight", "self_attn.k_norm.weight", "f32"),
        ("hc_ffn_norm.weight", "mlp_hyper_connection.hc_norm.weight", "f32"),
        ("hc_ffn_up.weight", "mlp_hyper_connection.input_mix_weight_up.weight", "bf16"),
        ("ffn_gate_shexp.weight", "mlp.shared_expert.gate_proj.weight", "q8_0"),
        ("ffn_up_shexp.weight", "mlp.shared_expert.up_proj.weight", "q8_0"),
        ("ffn_down_shexp.weight", "mlp.shared_expert.down_proj.weight", "q8_0"),
        ("ffn_gate_inp_shexp.weight", "mlp.shared_expert_gate.weight", "bf16"),
        ("ffn_gate_inp.weight", "mlp.gate.weight", "bf16"),
        ("nextn.hc_head_norm.weight", "hyper_connection_mixer.hc_norm.weight", "f32"),
        ("nextn.hc_head_down.weight", "hyper_connection_mixer.input_mix_weight_down.weight", "bf16"),
        ("nextn.hc_head_up.weight", "hyper_connection_mixer.input_mix_weight_up.weight", "bf16"),
    ]
    lines: list[str] = []
    off = 0

    def emit(f, short: str, kind: str, rows: int, cols: int, raw: bytes) -> None:
        nonlocal off
        pad = (-off) % 256
        f.write(b"\0" * pad)
        off += pad
        f.write(raw)
        lines.append(f"{short} {kind} {rows} {cols} {off} {len(raw)}")
        off += len(raw)

    with open(out / "dense.bin", "wb") as f:
        # eh_proj [2*H, H] in GGUF -> (H, 2*H) row-major: cols [:H] = fc_embedding, cols [H:] = fc_hidden
        eh = _dequant_tensor(tens[pfx + "nextn.eh_proj.weight"])
        assert eh.shape == (h, 2 * h), eh.shape
        emit(f, "fc_embedding.weight", "q8_0", h, h, q8_0(np.ascontiguousarray(eh[:, :h])))
        emit(f, "fc_hidden.weight", "q8_0", h, h, q8_0(np.ascontiguousarray(eh[:, h:])))

        # Fused hc_{attn,ffn}_down_inject [HC*H, HC_LR+HC] -> down [:HC_LR] + inject [HC_LR:]
        for src_tail, dst_pfx in (("hc_attn_down_inject.weight", "attn_hyper_connection"),
                                  ("hc_ffn_down_inject.weight", "mlp_hyper_connection")):
            di = _dequant_tensor(tens[pfx + src_tail])
            assert di.shape == (hc_lr + hc, hc * h), di.shape
            emit(f, f"{dst_pfx}.input_mix_weight_down.weight", "bf16", hc_lr, hc * h, _to_bf16_bytes(di[:hc_lr]))
            emit(f, f"{dst_pfx}.block_inject_weight.weight", "bf16", hc, hc * h, _to_bf16_bytes(di[hc_lr:]))

        for src_tail, dst_name, want_kind in direct:
            t = tens[pfx + src_tail]
            if want_kind == "f32":
                arr = _dequant_tensor(t).reshape(-1)
                emit(f, dst_name, "f32", 1, arr.size, arr.astype("<f4").tobytes())
            elif want_kind == "q8_0":
                rows, cols = int(t.shape[1]), int(t.shape[0])
                if t.tensor_type == gguf.GGMLQuantizationType.Q8_0:
                    raw = np.asarray(t.data).tobytes()
                else:
                    raw = q8_0(_dequant_tensor(t))
                emit(f, dst_name, "q8_0", rows, cols, raw)
            else:
                arr = _dequant_tensor(t)
                if arr.ndim == 1:
                    rows, cols = 1, arr.shape[0]
                else:
                    rows, cols = arr.shape
                if t.tensor_type == gguf.GGMLQuantizationType.BF16:
                    raw = np.asarray(t.data).tobytes()
                else:
                    raw = _to_bf16_bytes(arr)
                emit(f, dst_name, "bf16", rows, cols, raw)

    (out / "dense.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"experts.bin {ne * blob_bytes} B, dense.bin {off} B, {len(lines)} tensors -> {out}")
    for line in lines:
        print("  " + line)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    r = gguf.GGUFReader(a.gguf)
    tens = {t.name: t for t in r.tensors}
    if "mtp.layers.0.mlp.experts.gate_up_proj" not in tens:
        m_blk = next((re.match(r"^blk\.(\d+)\.nextn\.eh_proj\.weight$", n) for n in tens
                      if re.match(r"^blk\.(\d+)\.nextn\.eh_proj\.weight$", n)), None)
        if m_blk is None:
            raise SystemExit(f"unrecognized MTP GGUF layout in {a.gguf}")
        return _write_qwen4_gguf(r, tens, int(m_blk.group(1)), out)
    gu = np.asarray(tens["mtp.layers.0.mlp.experts.gate_up_proj"].data)
    dn = np.asarray(tens["mtp.layers.0.mlp.experts.down_proj"].data)
    assert gu.shape == (NE, 2 * FF, 720) and dn.shape == (NE, H, 180), (gu.shape, dn.shape)
    with open(out / "experts.bin", "wb") as f:
        for e in range(NE):
            f.write(blob_of(gu[e], dn[e]))
    lines = []
    off = 0
    with open(out / "dense.bin", "wb") as f:
        for name, t in tens.items():
            if "experts." in name:
                continue
            short = name[len("mtp."):]
            short = short[len("layers.0."):] if short.startswith("layers.0.") else short
            data = np.asarray(t.data)
            if int(t.tensor_type) == 0:        # F32 norm weights: raw GemmaRMSNorm w -> 1 + w
                arr = (data.astype(np.float32) + 1.0)
                raw, kind, rows, cols = arr.tobytes(), "f32", 1, arr.size
            else:                              # BF16
                u16 = data.view(np.uint16) if data.dtype != np.uint16 else data
                u16 = u16.reshape(data.shape[0], -1)
                rows, cols = u16.shape
                if short in Q8:
                    f32 = (u16.astype(np.uint32) << 16).view(np.float32)
                    raw, kind = q8_0(f32), "q8_0"
                else:
                    raw, kind = u16.tobytes(), "bf16"
            pad = (-off) % 256
            f.write(b"\0" * pad)
            off += pad
            f.write(raw)
            lines.append(f"{short} {kind} {rows} {cols} {off} {len(raw)}")
            off += len(raw)
    (out / "dense.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"experts.bin {NE * BLOB} B, dense.bin {off} B, {len(lines)} tensors -> {out}")
    for line in lines:
        print("  " + line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
