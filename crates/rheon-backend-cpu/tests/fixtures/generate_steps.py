# /// script
# requires-python = "==3.12.*"
# dependencies = ["torch==2.15.0", "transformers==5.22.2", "numpy==2.5.5", "safetensors==0.8.0"]
# ///
"""Runs attention's steps through their authors' public code, on the CPU, with made-up values.

    uv run generate_steps.py

Writes `reference_steps.safetensors` beside this file. `{case}.{dtype}.…` holds a case's inputs, what came out (`out`), and
what comes out if it is calculated in `f64` (`exact`).
"""

import os
from pathlib import Path
from types import SimpleNamespace

os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from transformers import LlamaConfig
from transformers.models.gemma3n.modeling_gemma3n import Gemma3nRMSNorm
from transformers.models.llama import modeling_llama as llama

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)

rng = np.random.default_rng(18)
out = {}


def normal(shape, std, dtype):
    return torch.from_numpy((rng.standard_normal(shape) * std).astype(np.float32)).to(dtype)


def record(case, dtype, **tensors):
    for name, tensor in tensors.items():
        tensor = tensor.detach().contiguous().clone()
        tensor = tensor.float() if name == "exact" else tensor
        out[f"{case}.{str(dtype).removeprefix('torch.')}.{name}"] = tensor


def rows(heads):
    """`[1, heads, rows, dim]` as `[rows, heads * dim]`."""
    return heads[0].transpose(0, 1).flatten(1)


def products(dtype):
    weight, bias, x = normal((10, 12), 0.5, dtype), normal((10,), 1.5, dtype), normal((9, 12), 1.0, dtype)
    exact = x.double() @ weight.double().T + bias.double()
    record("biased", dtype, weight=weight, bias=bias, x=x, out=F.linear(x, weight, bias), exact=exact)


def norms(dtype):
    x = normal((9, 12), 1.0, dtype) * torch.logspace(-3, 2, 9, dtype=torch.float32)[:, None].to(dtype)
    weight, eps = normal((12,), 1.0, dtype), 1e-5
    plain = x.double() / (x.double().pow(2).mean(-1, keepdim=True) + eps).sqrt()
    for case, norm, scaled in [
        ("norm", llama.LlamaRMSNorm(12, eps), True),
        ("norm_once", Gemma3nRMSNorm(12, eps), True),
        ("norm_bare", Gemma3nRMSNorm(12, eps, with_scale=False), False),
    ]:
        norm = norm.to(dtype)
        if scaled:
            with torch.no_grad():
                norm.weight.copy_(weight)
        record(case, dtype, x=x, weight=weight, out=norm(x), exact=plain * weight.double() if scaled else plain)


def rotations(dtype):
    heads, dim = 3, 16
    llama3 = {"rope_type": "llama3", "rope_theta": 5e5, "factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0,
              "original_max_position_embeddings": 8192}
    places = torch.tensor([0, 1, 2, 3, 4, 8190, 8191, 8192, 131069, 131070, 131071])
    for case, rope in (("rotate", {"rope_theta": 1e4}), ("rotate_llama3", llama3)):
        config = LlamaConfig(hidden_size=heads * dim, num_attention_heads=heads, rope_parameters=rope)
        rotary = llama.LlamaRotaryEmbedding(config)
        q, k = (normal((1, heads, len(places), dim), 1.0, dtype) for _ in range(2))
        cos, sin = rotary(q, places[None])
        rotated = llama.apply_rotary_pos_emb(q, k, cos, sin)
        # Their angles, which are `f32`. `rotate_half` and the sums are written out.
        angles = (places[:, None].float() * rotary.inv_freq).double()
        for name, x, theirs in (("q", q, rotated[0]), ("k", k, rotated[1])):
            first, second = x.double().chunk(2, -1)
            exact = torch.cat((first * angles.cos() - second * angles.sin(), second * angles.cos() + first * angles.sin()), -1)
            record(f"{case}.{name}", dtype, x=rows(x), frequencies=rotary.inv_freq, places=places.to(torch.int32),
                   out=rows(theirs), exact=rows(exact))


def reads(dtype):
    """Rows 5 to 10 of a sequence read rows 0 to 10."""
    heads, dim, past, new = 4, 8, 5, 6
    for key_heads in (4, 2, 1):
        q = normal((1, heads, new, dim), 1.5, dtype)
        k = normal((1, key_heads, past + new, dim), 1.5, dtype)
        v = normal((1, key_heads, past + new, 6), 1.0, dtype)
        place, key = torch.arange(past, past + new)[:, None], torch.arange(past + new)[None]
        for case, seen in [
            ("all", key <= place),
            ("window", (key <= place) & (key > place - 3)),
            ("chunk", (key <= place) & (key // 4 == place // 4)),
        ]:
            mask = torch.zeros(seen.shape, dtype=dtype).masked_fill(~seen, torch.finfo(dtype).min)[None, None]
            module = SimpleNamespace(num_key_value_groups=heads // key_heads, training=False)
            got, _ = llama.eager_attention_forward(module, q, k, v, mask, scaling=dim**-0.5)
            groups = heads // key_heads
            scores = q.double() @ llama.repeat_kv(k, groups).double().transpose(2, 3) * float(np.float32(dim**-0.5))
            weights = scores.masked_fill(~seen, -torch.inf).softmax(-1)
            exact = weights @ llama.repeat_kv(v, groups).double()
            record(f"{case}.{key_heads}", dtype, queries=rows(q), keys=rows(k), values=rows(v), out=got[0].flatten(1),
                   exact=rows(exact))


for dtype in (torch.float32, torch.bfloat16):
    for case in (products, norms, rotations, reads):
        with torch.no_grad():
            case(dtype)
save_file(out, Path(__file__).parent / "reference_steps.safetensors")
print(len(out), "tensors")
