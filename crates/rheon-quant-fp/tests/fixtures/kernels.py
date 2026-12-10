"""Torch versions of the six functions of DeepSeek-V4.1's `inference/kernel.py`, which are TileLang kernels for CUDA.

Each follows its kernel's arithmetic: what is computed in `f32`, where it rounds, the order of blocks. Sums within a block, and the
exponentials, are torch's, not the GPU's. Results against them are provisional until checked against the kernels' own outputs on a
CUDA device. As on the GPU, `max` and `min` ignore values that aren't numbers: a block's largest magnitude leaves them out, and
TileLang's `clamp`, `min(max(x, lo), hi)`, makes them `lo`. Conversions to FP8 types saturate, as CUDA's do.
"""

import torch

FP8_MAX = 448.0
FP4_MAX = 6.0
# The kernels multiply by these reciprocals, rounded to f32.
FP8_MAX_INV = torch.tensor(1.0 / FP8_MAX, dtype=torch.float32)
FP4_MAX_INV = torch.tensor(1.0 / FP4_MAX, dtype=torch.float32)
E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)


def _amax(blocks: torch.Tensor) -> torch.Tensor:
    """The largest magnitude of each block, in `f32`, values that aren't numbers left out."""
    a = blocks.abs()
    return torch.where(torch.isnan(a), torch.zeros_like(a), a).amax(-1)


def _clamp(v: torch.Tensor, bound: float) -> torch.Tensor:
    """`min(max(v, -bound), bound)` with CUDA's `fmaxf` and `fminf`: NaN becomes `-bound`."""
    return torch.where(torch.isnan(v), -bound, v.clamp(-bound, bound))


def _e8m0(s: torch.Tensor) -> torch.Tensor:
    """Scales to E8M0, rounded up to a power of two as TileLang's conversion asks, past the largest saturating; at or below the
    least, `2^-127`, which `_round_scale` can't read from a subnormal's bits, the least."""
    s = s.float()
    up = torch.where(s <= 2.0**-127, 2.0**-127, _round_scale(s))
    return up.clamp(max=2.0**127).to(torch.float8_e8m0fnu)


def _round_scale(v: torch.Tensor) -> torch.Tensor:
    """`2^ceil(log2(v))`, read from `v`'s bits: its exponent, plus one unless its mantissa is zero (`fast_round_scale`)."""
    bits = v.contiguous().view(torch.int32)
    e = ((bits >> 23) & 0xFF) - 127 + ((bits & 0x7FFFFF) != 0).to(torch.int32)
    return ((e + 127) << 23).to(torch.int32).view(torch.float32)


def _blocks(x: torch.Tensor, block_size: int) -> torch.Tensor:
    n = x.size(-1)
    assert n % block_size == 0
    return x.float().unflatten(-1, (n // block_size, block_size))


def act_quant(x, block_size=128, scale_fmt=None, scale_dtype=torch.float32, inplace=False):
    xf = _blocks(x, block_size)
    amax = _amax(xf).clamp_min(1e-4)
    s = _round_scale(amax * FP8_MAX_INV) if scale_fmt is not None else amax * FP8_MAX_INV
    q = _clamp(xf / s[..., None], FP8_MAX).to(torch.float8_e4m3fn)
    if inplace:
        x.copy_((q.float() * s[..., None]).flatten(-2).to(x.dtype))
        return x
    return q.flatten(-2), _e8m0(s) if scale_dtype == torch.float8_e8m0fnu else s.to(scale_dtype)


def _e2m1_codes(y: torch.Tensor) -> torch.Tensor:
    """Codes of `y`, within ±6, rounded to E2M1: to the nearest, ties to the even code."""
    a = y.abs()
    lo = (torch.bucketize(a, E2M1, right=True) - 1).clamp(0, 7)
    hi = (lo + 1).clamp(max=7)
    below, above = a - E2M1[lo], E2M1[hi] - a
    up = (above < below) | ((above == below) & (hi % 2 == 0) & (hi != lo))
    return torch.where(up, hi, lo).to(torch.uint8) | (torch.signbit(y).to(torch.uint8) << 3)


def fp4_act_quant(x, block_size=32, inplace=False, scale_dtype=torch.float8_e8m0fnu):
    assert scale_dtype in (torch.float8_e8m0fnu, torch.float8_e4m3fn)
    xf = _blocks(x, block_size)
    amax = _amax(xf)
    if scale_dtype == torch.float8_e4m3fn:
        s = (amax.clamp_min(6 * 2**-9) / FP4_MAX).clamp(max=FP8_MAX).to(torch.float8_e4m3fn).float()
    else:
        s = _round_scale(amax.clamp_min(6 * 2**-126) * FP4_MAX_INV)
    codes = _e2m1_codes(_clamp(xf / s[..., None], FP4_MAX))
    if inplace:
        values = E2M1[(codes & 7).long()] * torch.where((codes >> 3) == 1, -1.0, 1.0)
        x.copy_((values * s[..., None]).flatten(-2).to(x.dtype))
        return x
    codes = codes.flatten(-2)
    packed = codes[..., 0::2] | (codes[..., 1::2] << 4)
    stored = _e8m0(s) if scale_dtype == torch.float8_e8m0fnu else s.to(scale_dtype)
    return packed.view(torch.float4_e2m1fn_x2), stored


def _fp4_values(b: torch.Tensor) -> torch.Tensor:
    """A `[n, k / 2]` tensor of E2M1 pairs, the first in the low four bits, as `f32` `[n, k]`."""
    b = b.view(torch.uint8)
    codes = torch.stack([b & 0x0F, b >> 4], dim=-1).flatten(-2)
    return E2M1[(codes & 7).long()] * torch.where((codes >> 3) == 1, -1.0, 1.0)


def _gemm(a, a_s, b, b_s, block_size, act_block_size):
    """`a @ b.T`: per block of 32 inputs, the block's sums times the input's scale and the weight's, added in order in `f32`."""
    k = a.size(-1)
    m = a.numel() // k
    a, a_s = a.view(m, k).float(), a_s.view(m, -1).float()
    acc = torch.zeros(m, b.size(0), dtype=torch.float32)
    for at in range(k // block_size):
        part = slice(at * block_size, (at + 1) * block_size)
        sums = a[:, part] @ b[:, part].T
        acc += sums * a_s[:, at * block_size // act_block_size, None] * b_s[None, :, at]
    return acc


def fp8_gemm(a, a_s, b, b_s, scale_dtype=torch.float32, block_size=128):
    k, n = a.size(-1), b.size(0)
    assert block_size in (32, 128) and k % block_size == 0
    assert a_s.numel() == a.numel() // k * (k // block_size)
    assert b_s.shape == ((n + block_size - 1) // block_size, k // block_size)
    weight_scales = b_s.float().repeat_interleave(block_size, 0)[:n]
    acc = _gemm(a, a_s, b.float(), weight_scales, block_size, block_size)
    return acc.to(torch.get_default_dtype()).view(*a.size()[:-1], n)


def fp4_gemm(a, a_s, b, b_s, scale_dtype=torch.float32, act_block_size=128):
    k, n = a.size(-1), b.size(0)
    assert act_block_size in (32, 128) and k % act_block_size == 0
    assert a_s.numel() == a.numel() // k * (k // act_block_size)
    assert b_s.shape == (n, k // 32)
    acc = _gemm(a, a_s, _fp4_values(b), b_s.float(), 32, act_block_size)
    return acc.to(torch.get_default_dtype()).view(*a.size()[:-1], n)


# Whether `sparse_attn` rounds its weights to `bf16` for the product with values, as the authors' kernel does. A generator turns it off
# to record a run whose read keeps them in `f32`, as rheon's does.
WEIGHTS_BF16 = True


def sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale):
    """Over blocks of 64 indices, an online softmax from a floor of -10^30; exponentials rounded to `bf16` for the product with
    values; the sink added to the denominator at the end."""
    b, m, h, d = q.size()
    topk = topk_idxs.size(-1)
    o = torch.empty_like(q)
    for bi in range(b):
        for mi in range(m):
            qv = q[bi, mi].float()
            top = torch.full((h,), -1e30, dtype=torch.float32)
            total = torch.zeros(h, dtype=torch.float32)
            acc = torch.zeros(h, d, dtype=torch.float32)
            for start in range(0, topk, 64):
                idx = torch.full((64,), -1, dtype=torch.long)
                got = topk_idxs[bi, mi, start : start + 64].long()
                idx[: got.numel()] = got
                valid = idx != -1
                rows = torch.zeros(64, d, dtype=torch.float32)
                rows[valid] = kv[bi, idx[valid]].float()
                scores = torch.where(valid[None, :], 0.0, -torch.inf) + qv @ rows.T
                scores = scores * softmax_scale
                before = top
                top = torch.maximum(top, scores.amax(-1))
                rescale = torch.exp(before - top)
                scores = torch.exp(scores - top[:, None])
                total = total * rescale + scores.sum(-1)
                weights = scores.to(torch.bfloat16).float() if WEIGHTS_BF16 else scores
                acc = acc * rescale[:, None] + weights @ rows
            total = total + torch.exp(attn_sink.float() - top)
            o[bi, mi] = (acc / total[:, None]).to(o.dtype)
    return o


def hc_split_sinkhorn(mixes, hc_scale, hc_base, hc_mult=4, sinkhorn_iters=20, eps=1e-6):
    b, s, _ = mixes.size()
    hc = hc_mult
    mixes = mixes.float()
    pre = torch.sigmoid(mixes[..., :hc] * hc_scale[0] + hc_base[:hc]) + eps
    post = 2 * torch.sigmoid(mixes[..., hc : 2 * hc] * hc_scale[1] + hc_base[hc : 2 * hc])
    comb = (mixes[..., 2 * hc :] * hc_scale[2] + hc_base[2 * hc :]).unflatten(-1, (hc, hc))
    comb = torch.exp(comb - comb.amax(-1, keepdim=True))
    comb = comb / comb.sum(-1, keepdim=True) + eps
    comb = comb / (comb.sum(-2, keepdim=True) + eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + eps)
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
    return pre, post, comb
