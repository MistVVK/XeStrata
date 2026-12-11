# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Pure-NumPy GGUF quantizers and dequantizers for XeStrata's Python tools (no llama.cpp / gguf-py).

Covers the element, K-quant, IQ4, FP4, and Q2_0/PQ2_0 formats XeStrata's tools pack or inspect.
Legacy formats (Q4_1, Q8_1, TQ1_0, TQ2_0, etc.) are intentionally omitted.
"""
from __future__ import annotations

import numpy as np

# IQ4_NL / IQ4_XS 4-bit codebook (matches include/strata/artifact/dequant.hpp)
_KVALUES_IQ4NL = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.float32,
)

# E2M1 FP4 LUT (2x scaled, paired with _e8m0_to_f32 which includes the 0.5 factor, matching ggml MXFP4)
_KVALUES_MXFP4 = np.array(
    [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12],
    dtype=np.float32,
)


def f32_to_bf16_u16(values: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even float32 -> uint16 BF16 bits; rejects non-finite values."""
    arr = np.ascontiguousarray(values, dtype=np.float32)
    if not np.isfinite(arr).all():
        raise ValueError("cannot convert non-finite weights to BF16")
    u32 = arr.view(np.uint32)
    lsb = (u32 >> 16) & np.uint32(1)
    rounded = u32 + np.uint32(0x7FFF) + lsb
    return (rounded >> 16).astype("<u2")


def f32_to_bf16_bytes(values: np.ndarray) -> bytes:
    """Round-to-nearest-even float32 -> BF16 raw bytes; rejects non-finite values."""
    return f32_to_bf16_u16(values).tobytes()


def quantize_q8_0(values: np.ndarray) -> np.ndarray:
    """Quantize float32 array (multiple of 32) -> Q8_0 uint8 bytes (34 B / 32 elems)."""
    x = np.ascontiguousarray(values, dtype=np.float32).reshape(-1)
    if x.size % 32:
        raise ValueError(f"Q8_0 needs a multiple of 32 elements, got {x.size}")
    b = x.reshape(-1, 32)
    amax = np.max(np.abs(b), axis=1, keepdims=True)
    d = amax / 127.0
    inv = np.where(d > 0.0, 1.0 / np.where(d > 0.0, d, 1.0), 0.0)
    # Match ggml round-half-away-from-zero (roundf)
    q = np.clip(np.trunc(b * inv + np.where(b * inv >= 0.0, 0.5, -0.5)), -127, 127).astype(np.int8)
    out = np.empty((b.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d.astype("<f2").view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.reshape(-1)


def quantize_q4_0(values: np.ndarray) -> np.ndarray:
    """Quantize float32 array (multiple of 32) -> Q4_0 uint8 bytes (18 B / 32 elems)."""
    x = np.ascontiguousarray(values, dtype=np.float32).reshape(-1)
    if x.size % 32:
        raise ValueError(f"Q4_0 needs a multiple of 32 elements, got {x.size}")
    b = x.reshape(-1, 32)
    idx = np.argmax(np.abs(b), axis=1)
    maxv = b[np.arange(b.shape[0]), idx][:, None]
    d = maxv / -8.0
    inv = np.where(d != 0.0, 1.0 / np.where(d != 0.0, d, 1.0), 0.0)
    q = np.clip(np.trunc(b * inv + 8.5), 0, 15).astype(np.uint8)
    out = np.empty((b.shape[0], 18), dtype=np.uint8)
    out[:, :2] = d.astype("<f2").view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q[:, :16] | (q[:, 16:] << 4)
    return out.reshape(-1)


def quantize(values: np.ndarray, type_name: str) -> np.ndarray:
    """Quantize float32 values into raw uint8 bytes (or typed array for F32/F16/BF16)."""
    if type_name == "F32":
        return np.ascontiguousarray(values, dtype="<f4")
    if type_name == "F16":
        return np.ascontiguousarray(values, dtype="<f2")
    if type_name == "BF16":
        return f32_to_bf16_u16(values)
    if type_name == "Q8_0":
        return quantize_q8_0(values)
    if type_name == "Q4_0":
        return quantize_q4_0(values)
    raise ValueError(f"unsupported GGUF quantize type: {type_name}")


def _u16_le(b: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(b).view("<u2")


def _f16_le(b: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(b).view("<f2").astype(np.float32)


def _e8m0_to_f32(e: np.ndarray) -> np.ndarray:
    e32 = e.astype(np.uint32)
    u = np.where(e32 < 2, np.uint32(0x00200000) << e32, (e32 - np.uint32(1)) << np.uint32(23))
    return u.view(np.float32)


def _unpack_k4_scales(sc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unpack 12 bytes of 6-bit (scale, min) pairs for Q4_K / Q5_K -> (nb, 8), (nb, 8)."""
    s = np.empty((sc.shape[0], 8), dtype=np.float32)
    m = np.empty((sc.shape[0], 8), dtype=np.float32)
    s[:, :4] = sc[:, :4] & 63
    m[:, :4] = sc[:, 4:8] & 63
    s[:, 4:] = (sc[:, 8:12] & 0x0F) | ((sc[:, :4] >> 6) << 4)
    m[:, 4:] = (sc[:, 8:12] >> 4) | ((sc[:, 4:8] >> 6) << 4)
    return s, m


def dequantize(raw: np.ndarray, type_name: str) -> np.ndarray:
    """Dequantize raw GGUF bytes to a flat float32 1-D array."""
    b = np.ascontiguousarray(raw).view(np.uint8).reshape(-1)
    if type_name == "F32":
        return b.view("<f4").astype(np.float32, copy=False)
    if type_name == "F16":
        return b.view("<f2").astype(np.float32)
    if type_name == "BF16":
        return (b.view("<u2").astype(np.uint32) << np.uint32(16)).view(np.float32)
    if type_name == "Q8_0":
        blk = b.reshape(-1, 34)
        d = _f16_le(blk[:, :2])
        qs = blk[:, 2:].view(np.int8).astype(np.float32)
        return (qs * d).reshape(-1)
    if type_name == "Q4_0":
        blk = b.reshape(-1, 18)
        d = _f16_le(blk[:, :2])
        qs = blk[:, 2:]
        q = np.concatenate([(qs & 0x0F).astype(np.float32), (qs >> 4).astype(np.float32)], axis=1)
        return ((q - 8.0) * d).reshape(-1)
    if type_name == "Q5_0":
        blk = b.reshape(-1, 22)
        d = _f16_le(blk[:, :2])
        qh = np.ascontiguousarray(blk[:, 2:6]).view("<u4")
        qs = blk[:, 6:]
        shifts_lo = np.arange(16, dtype=np.uint32)[None, :]
        shifts_hi = np.arange(16, 32, dtype=np.uint32)[None, :]
        hi_lo = ((qh >> shifts_lo) & 1) << 4
        hi_hi = ((qh >> shifts_hi) & 1) << 4
        q = np.concatenate([(qs & 0x0F) | hi_lo, (qs >> 4) | hi_hi], axis=1).astype(np.float32)
        return ((q - 16.0) * d).reshape(-1)
    if type_name == "Q5_1":
        blk = b.reshape(-1, 24)
        d = _f16_le(blk[:, :2])
        m = _f16_le(blk[:, 2:4])
        qh = np.ascontiguousarray(blk[:, 4:8]).view("<u4")
        qs = blk[:, 8:]
        shifts_lo = np.arange(16, dtype=np.uint32)[None, :]
        shifts_hi = np.arange(16, 32, dtype=np.uint32)[None, :]
        hi_lo = ((qh >> shifts_lo) & 1) << 4
        hi_hi = ((qh >> shifts_hi) & 1) << 4
        q = np.concatenate([(qs & 0x0F) | hi_lo, (qs >> 4) | hi_hi], axis=1).astype(np.float32)
        return (q * d + m).reshape(-1)
    if type_name == "Q2_0":
        blk = b.reshape(-1, 18)
        d = _f16_le(blk[:, :2])
        qs = blk[:, 2:]
        codes = np.stack([(qs >> s) & 3 for s in (0, 2, 4, 6)], axis=-1).reshape(-1, 64).astype(np.float32)
        return ((codes - 1.0) * d).reshape(-1)
    if type_name == "PQ2_0":
        blk = b.reshape(-1, 34)
        d = _f16_le(blk[:, :2])
        qs = blk[:, 2:]
        codes = np.stack([(qs >> s) & 3 for s in (0, 2, 4, 6)], axis=-1).reshape(-1, 128).astype(np.float32)
        return ((codes - 1.0) * d).reshape(-1)
    if type_name == "IQ4_NL":
        blk = b.reshape(-1, 18)
        d = _f16_le(blk[:, :2])
        qs = blk[:, 2:]
        q = np.concatenate([_KVALUES_IQ4NL[qs & 0x0F], _KVALUES_IQ4NL[qs >> 4]], axis=1)
        return (q * d).reshape(-1)
    if type_name == "IQ4_XS":
        blk = b.reshape(-1, 136)
        nb = blk.shape[0]
        d = _f16_le(blk[:, :2])
        sh = _u16_le(blk[:, 2:4])
        sl = blk[:, 4:8]
        qs = blk[:, 8:136].reshape(nb, 8, 16)
        ib = np.arange(8)
        ls = ((sl[:, ib // 2] >> (4 * (ib % 2))) & 0x0F) | (((sh >> (2 * ib)) & 3) << 4)
        dl = d[:, :, None] * (ls.astype(np.float32) - 32.0)[:, :, None]
        q = np.concatenate([_KVALUES_IQ4NL[qs & 0x0F], _KVALUES_IQ4NL[qs >> 4]], axis=2)
        return (q * dl).reshape(-1)
    if type_name == "MXFP4":
        blk = b.reshape(-1, 17)
        d = _e8m0_to_f32(blk[:, 0:1])
        qs = blk[:, 1:]
        q = np.concatenate([_KVALUES_MXFP4[qs & 0x0F], _KVALUES_MXFP4[qs >> 4]], axis=1)
        return (q * d).reshape(-1)
    if type_name == "Q2_K":
        blk = b.reshape(-1, 84)
        nb = blk.shape[0]
        sc = blk[:, :16]
        qs = blk[:, 16:80].reshape(nb, 2, 32)
        d = _f16_le(blk[:, 80:82])
        dmin = _f16_le(blk[:, 82:84])
        dl = d * (sc & 0x0F).astype(np.float32)
        ml = dmin * (sc >> 4).astype(np.float32)
        out = np.empty((nb, 16, 16), dtype=np.float32)
        for n in range(2):
            q = qs[:, n, :]
            for j in range(4):
                sh = 2 * j
                i0 = n * 8 + j * 2
                out[:, i0, :] = dl[:, i0:i0 + 1] * ((q[:, :16] >> sh) & 3) - ml[:, i0:i0 + 1]
                out[:, i0 + 1, :] = dl[:, i0 + 1:i0 + 2] * ((q[:, 16:32] >> sh) & 3) - ml[:, i0 + 1:i0 + 2]
        return out.reshape(-1)
    if type_name == "Q3_K":
        blk = b.reshape(-1, 110)
        nb = blk.shape[0]
        hm = blk[:, :32]
        qs = blk[:, 32:96].reshape(nb, 2, 32)
        sc_raw = blk[:, 96:108]
        d_all = _f16_le(blk[:, 108:110])
        aux = np.zeros((nb, 4), dtype=np.uint32)
        aux[:, :3] = np.ascontiguousarray(sc_raw).view("<u4")
        km1, km2 = np.uint32(0x03030303), np.uint32(0x0F0F0F0F)
        tmp = aux[:, 2].copy()
        aux[:, 2] = ((aux[:, 0] >> 4) & km2) | (((tmp >> 4) & km1) << 4)
        aux[:, 3] = ((aux[:, 1] >> 4) & km2) | (((tmp >> 6) & km1) << 4)
        aux[:, 0] = (aux[:, 0] & km2) | (((tmp >> 0) & km1) << 4)
        aux[:, 1] = (aux[:, 1] & km2) | (((tmp >> 2) & km1) << 4)
        scales = aux.view(np.int8).astype(np.float32) - 32.0
        out = np.empty((nb, 16, 16), dtype=np.float32)
        m = 1
        for n in range(2):
            q = qs[:, n, :]
            for j in range(4):
                sh = 2 * j
                i0 = n * 8 + j * 2
                lo0 = ((q[:, :16] >> sh) & 3).astype(np.float32) - np.where((hm[:, :16] & m) != 0, 0.0, 4.0)
                lo1 = ((q[:, 16:32] >> sh) & 3).astype(np.float32) - np.where((hm[:, 16:32] & m) != 0, 0.0, 4.0)
                out[:, i0, :] = d_all * scales[:, i0:i0 + 1] * lo0
                out[:, i0 + 1, :] = d_all * scales[:, i0 + 1:i0 + 2] * lo1
                m <<= 1
        return out.reshape(-1)
    if type_name == "Q4_K":
        blk = b.reshape(-1, 144)
        nb = blk.shape[0]
        d = _f16_le(blk[:, :2])
        dmin = _f16_le(blk[:, 2:4])
        sc, mn = _unpack_k4_scales(blk[:, 4:16])
        qs = blk[:, 16:144].reshape(nb, 4, 32)
        dl = d * sc
        ml = dmin * mn
        out = np.empty((nb, 8, 32), dtype=np.float32)
        for j in range(4):
            out[:, 2 * j, :] = dl[:, 2 * j:2 * j + 1] * (qs[:, j, :] & 0x0F) - ml[:, 2 * j:2 * j + 1]
            out[:, 2 * j + 1, :] = dl[:, 2 * j + 1:2 * j + 2] * (qs[:, j, :] >> 4) - ml[:, 2 * j + 1:2 * j + 2]
        return out.reshape(-1)
    if type_name == "Q5_K":
        blk = b.reshape(-1, 176)
        nb = blk.shape[0]
        d = _f16_le(blk[:, :2])
        dmin = _f16_le(blk[:, 2:4])
        sc, mn = _unpack_k4_scales(blk[:, 4:16])
        qh = blk[:, 16:48]
        ql = blk[:, 48:176].reshape(nb, 4, 32)
        dl = d * sc
        ml = dmin * mn
        out = np.empty((nb, 8, 32), dtype=np.float32)
        u1, u2 = 1, 2
        for j in range(4):
            q0 = (ql[:, j, :] & 0x0F).astype(np.float32) + np.where((qh & u1) != 0, 16.0, 0.0)
            q1 = (ql[:, j, :] >> 4).astype(np.float32) + np.where((qh & u2) != 0, 16.0, 0.0)
            out[:, 2 * j, :] = dl[:, 2 * j:2 * j + 1] * q0 - ml[:, 2 * j:2 * j + 1]
            out[:, 2 * j + 1, :] = dl[:, 2 * j + 1:2 * j + 2] * q1 - ml[:, 2 * j + 1:2 * j + 2]
            u1 <<= 2
            u2 <<= 2
        return out.reshape(-1)
    if type_name == "Q6_K":
        blk = b.reshape(-1, 210)
        nb = blk.shape[0]
        ql = blk[:, :128].reshape(nb, 2, 64)
        qh = blk[:, 128:192].reshape(nb, 2, 32)
        sc = blk[:, 192:208].view(np.int8).astype(np.float32).reshape(nb, 2, 8)
        d = _f16_le(blk[:, 208:210])
        out = np.empty((nb, 2, 128), dtype=np.float32)
        is_idx = np.arange(32) // 16
        for n in range(2):
            q1 = ((ql[:, n, :32] & 0x0F) | (((qh[:, n, :] >> 0) & 3) << 4)).astype(np.float32) - 32.0
            q2 = ((ql[:, n, 32:64] & 0x0F) | (((qh[:, n, :] >> 2) & 3) << 4)).astype(np.float32) - 32.0
            q3 = ((ql[:, n, :32] >> 4) | (((qh[:, n, :] >> 4) & 3) << 4)).astype(np.float32) - 32.0
            q4 = ((ql[:, n, 32:64] >> 4) | (((qh[:, n, :] >> 6) & 3) << 4)).astype(np.float32) - 32.0
            out[:, n, 0:32] = d * sc[:, n, is_idx + 0] * q1
            out[:, n, 32:64] = d * sc[:, n, is_idx + 2] * q2
            out[:, n, 64:96] = d * sc[:, n, is_idx + 4] * q3
            out[:, n, 96:128] = d * sc[:, n, is_idx + 6] * q4
        return out.reshape(-1)
    raise ValueError(f"unsupported GGUF dequantize type: {type_name}")
