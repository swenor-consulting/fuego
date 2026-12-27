"""PyTorch arithmetic for the pinned DeepSeek-V4.1-Flash inference reference."""

import math
from functools import cache

import torch


_E4M3 = torch.float8_e4m3fn
_E8M0 = getattr(torch, "float8_e8m0fnu", None)
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


@cache
def _fp4_values(device):
    return torch.tensor(_E2M1 + tuple(-v for v in _E2M1), dtype=torch.float32, device=device)


@cache
def _fp4_boundaries(device):
    return torch.tensor((0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, math.inf), dtype=torch.float32, device=device)


def _round_scale(amax, reciprocal):
    # The kernel multiplies by a FP32 reciprocal before taking ceil(log2).
    # The kernel's amax floors keep the scale input normal and positive.
    bits = (amax * reciprocal).view(torch.int32)
    bits.add_((1 << 23) - 1).bitwise_and_(0x7F800000)
    return bits.view(torch.float32)


def _grouped(x, width):
    if width <= 0 or x.ndim == 0 or x.shape[-1] % width:
        raise ValueError(f"shape {tuple(x.shape)} cannot be grouped along the last axis by {width}")
    return x.unflatten(-1, (x.shape[-1] // width, width))


def act8(x, enabled=True):
    """Quantize per contiguous K32 group, returning FP32 dequantized values."""
    xf = x.float()
    if not enabled:
        return xf
    groups = _grouped(xf, 32)
    if not x.numel():
        return xf
    peak = groups.abs().amax(dim=-1, keepdim=True).clamp_min_(1e-4)
    scale = _round_scale(peak, 1 / 448)
    codes = (groups / scale).clamp_(-448, 448).to(_E4M3)
    return codes.float().mul_(scale).reshape(x.shape)


def act4(x, group_size, *, e4m3, enabled=True):
    """Round to E2M1 using E4M3 or UE8M0 scales and return x's dtype, without mutating x."""
    if not enabled:
        return x
    groups = _grouped(x.float(), group_size)
    if not x.numel():
        return x
    peak = groups.abs().amax(dim=-1, keepdim=True)
    if e4m3:
        # TileLang's E4M3 cast saturates to max finite, unlike some Torch casts.
        scale = (peak.clamp_min_(6 * 2.0**-9) / 6).clamp_max_(448).to(_E4M3).float()
    else:
        scale = _round_scale(peak.clamp_min_(6 * 2.0**-126), 1 / 6)
    scaled = (groups / scale).clamp_(-6, 6)
    magnitude = scaled.abs()
    boundaries = _fp4_boundaries(x.device)
    code = torch.bucketize(magnitude, boundaries[:-1])
    # bucketize chooses the lower code on a midpoint; choose the upper code
    # instead whenever that lower code is odd (including 0.75 -> 1.0).
    code.add_((code & 1) * (magnitude == boundaries[code]))
    values = _fp4_values(x.device)[code].copysign_(scaled)
    return values.mul_(scale).reshape(x.shape).to(x.dtype)


def decode_e8m0(t):
    """Decode native float8_e8m0fnu or its raw bytes, without relying on native conversion."""
    if t.dtype not in (torch.uint8, torch.int8, _E8M0):
        raise TypeError(f"expected E8M0 bytes, got {t.dtype}")
    bits = t.view(torch.uint8).to(torch.int32).bitwise_left_shift_(23)
    bits.masked_fill_(bits == 0, 0x00400000)  # 2^-127, FP32 subnormal
    bits.masked_fill_(bits == 0x7F800000, 0x7FC00000)  # byte 255 is NaN, not Inf
    return bits.view(torch.float32)


def decode_weight(weight, scale):
    """Decode an E4M3 block matrix or packed int8 E2M1 with per-row K32 scales."""
    if weight.ndim != 2 or scale.ndim != 2:
        raise ValueError("weight and scale must be matrices")
    rows, width = weight.shape
    if weight.dtype == _E4M3:
        for block in (32, 128):
            if rows % block == 0 and width % block == 0 and scale.shape == (rows // block, width // block):
                values = weight.float().reshape(rows // block, block, width // block, block)
                scales = decode_e8m0(scale.to(weight.device))
                return values.mul_(scales[:, None, :, None]).reshape(rows, width)
    elif weight.dtype == torch.int8:
        width *= 2
        if width % 32 == 0 and scale.shape == (rows, width // 32):
            packed = weight.view(torch.uint8)
            lut = _fp4_values(weight.device)
            values = weight.new_empty((rows, width), dtype=torch.float32)
            values[:, ::2] = lut[(packed & 15).long()]
            values[:, 1::2] = lut[(packed >> 4).long()]
            scales = decode_e8m0(scale.to(weight.device))
            return values.reshape(rows, width // 32, 32).mul_(scales.unsqueeze(-1)).reshape(rows, width)
    else:
        raise TypeError(f"expected E4M3 or packed int8 weights, got {weight.dtype}")
    raise ValueError(f"incompatible quantized weight and scale shapes: {tuple(weight.shape)}, {tuple(scale.shape)}")


def rms(x, w, eps):
    """RMS-normalize in FP32, apply the norm weight, and round once to x's dtype."""
    xf = x.float()
    inv = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    return (w.float() * (xf * inv)).to(x.dtype)


def rope_freqs(cfg, length, compressed, device):
    """Complex64 rotary table, with YaRN only for compressed-attention layers."""
    dim = cfg["rope_head_dim"]
    if dim <= 0 or dim % 2:
        raise ValueError(f"rotary dimension must be positive and even, got {dim}")
    base = cfg["compress_rope_theta"] if compressed else cfg["rope_theta"]
    original_len = cfg["original_seq_len"] if compressed else 0
    freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim))
    if original_len > 0:
        def corrected_dim(rotations):
            return dim * math.log(original_len / (rotations * 2 * math.pi)) / (2 * math.log(base))

        low = max(math.floor(corrected_dim(cfg["beta_fast"])), 0)
        high = min(math.ceil(corrected_dim(cfg["beta_slow"])), dim - 1)
        ramp = ((torch.arange(dim // 2, dtype=torch.float32, device=device) - low) / max(high - low, 1e-3)).clamp(0, 1)
        smooth = 1 - ramp
        freqs = freqs / cfg["rope_factor"] * (1 - smooth) + freqs * smooth
    phases = torch.outer(torch.arange(length, device=device), freqs)
    return torch.polar(torch.ones_like(phases), phases)


def rotate(x, freqs, inverse=False):
    """Rotate only the final 2*freqs.size(-1) channels of [T,D], [T,H,D], or [B,T,H,D]."""
    if x.ndim not in (2, 3, 4) or freqs.ndim != 2:
        raise ValueError("expected a token tensor and a [T, rotary_pairs] frequency table")
    token_axis = 1 if x.ndim == 4 else 0
    width = 2 * freqs.size(-1)
    if x.size(token_axis) != freqs.size(0) or x.size(-1) < width:
        raise ValueError(f"frequency shape {tuple(freqs.shape)} does not match tokens {tuple(x.shape)}")
    if not x.numel() or not width:
        return x

    tail = x[..., -width:].float()
    # view_as_complex needs adjacent pairs at an even offset. Handle sliced
    # FP32 inputs too, for which .float() does not already make a fresh tensor.
    if tail.stride(-1) != 1 or tail.storage_offset() % 2 or any(s % 2 for s in tail.stride()[:-1]):
        tail = tail.clone(memory_format=torch.contiguous_format)
    pairs = torch.view_as_complex(tail.unflatten(-1, (width // 2, 2)))
    if inverse:
        freqs = freqs.conj()
    if x.ndim >= 3:
        freqs = freqs.unsqueeze(-2)
    rotated = torch.view_as_real(pairs * freqs).flatten(-2)
    if width == x.size(-1):
        return rotated.to(x.dtype)
    out = torch.empty_like(x)
    out[..., :-width].copy_(x[..., :-width])
    out[..., -width:].copy_(rotated)
    return out
