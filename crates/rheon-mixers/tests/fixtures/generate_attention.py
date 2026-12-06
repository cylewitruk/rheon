# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.15.0", "transformers==5.26.0", "numpy", "safetensors"]
# ///
"""Runs Qwen4's attention layer (`Qwen4ExpTextAttention`, with its index) through its authors' public code, eager, on the CPU, with
made-up values.

    uv run generate_attention.py

Writes `reference_attention.safetensors` beside this file. `attention.{dtype}.…`: the rows `x`; the matrices as the authors store them,
as `….weight` (`q_proj` gives each head its queries, then its gates; `k_proj`, `v_proj`, `o_proj`; `index_qk_proj` gives the index's queries, then
its key); the norms' weights as applied, `q_norm`, `k_norm`, `index_q_norm`, `index_k_norm` (`1 + w`, `f32`); the rotation's
`frequencies`; the layer's output `out`; and the rows each row read, `mask` (`[rows, rows]`, 1 where it read). The script checks that no
row's last pick ties within 0.1%.
"""

import math
import os
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np
import torch
from safetensors.torch import save_file
from transformers.models.qwen4_exp import modeling_qwen4_exp as qwen
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)

rng = np.random.default_rng(41)
out = {}

ROWS, BLOCK, BUDGET = 27, 4, 8
config = Qwen4ExpTextConfig(
    hidden_size=24,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=16,
    rope_parameters={"rope_type": "default", "rope_theta": 1e4, "partial_rotary_factor": 0.5},
    indexer_n_heads=3,
    indexer_kv_heads=1,
    indexer_head_dim=12,
    indexer_budget=BUDGET,
    indexer_compress_ratio=BLOCK,
)
config._attn_implementation = "eager"


def normal(shape, std, dtype=torch.float32):
    return torch.from_numpy((rng.standard_normal(shape) * std).astype(np.float32)).to(dtype)


def case(dtype):
    layer = qwen.Qwen4ExpTextAttention(config, 0)
    for name, weight in layer.named_parameters():
        std = 0.3 if "norm" in name else 0.4
        weight.copy_(normal(weight.shape, std))
    layer = layer.to(dtype)
    rotary = qwen.Qwen4ExpTextRotaryEmbedding(config)
    x = normal((1, ROWS, config.hidden_size), 1.0, dtype)
    cos, sin = rotary(x, torch.arange(ROWS)[None])
    # One sequence without padding: the counts of rows before each row, and after the last.
    counts = torch.arange(ROWS + 1)[None]
    got = layer(x, (cos, sin), counts)[0][0]
    picked = layer.indexer(x, (cos, sin), counts)[0]
    mask = torch.zeros(ROWS, ROWS + 1, dtype=torch.bool).scatter(1, picked.long().where(picked >= 0, ROWS), True)[:, :-1]

    # No ties at a row's last pick: the index's steps, written out.
    index = layer.indexer
    dim, heads = index.index_head_dim, index.index_n_heads
    q, k = index.index_qk_proj(x)[0].split([heads * dim, dim], -1)
    queries = qwen.apply_rotary_pos_emb(index.q_layernorm(q.reshape(1, ROWS, heads, dim)), cos=cos, sin=sin, unsqueeze_dim=2)[0]
    blocks = ROWS // BLOCK
    means = k[: blocks * BLOCK].reshape(blocks, BLOCK, dim).float().mean(1).to(dtype)
    starts = torch.arange(blocks) * BLOCK
    pooled = qwen.apply_rotary_pos_emb(
        index.k_layernorm(means).unsqueeze(1), cos=cos[0].index_select(0, starts), sin=sin[0].index_select(0, starts)
    ).squeeze(1)
    top = BUDGET // BLOCK
    for place in range(ROWS):
        seen = (place + 1) // BLOCK
        if seen > top:
            scores = (queries[place].float() @ pooled[:seen].float().T).relu().sum(0) / math.sqrt(dim)
            best = scores.sort(descending=True).values
            assert best[top - 1] - best[top] > 1e-3 * best[top - 1].abs(), (place, best)

    name = f"attention.{str(dtype).removeprefix('torch.')}"
    tensors = {
        "x": x[0],
        "q_proj.weight": layer.q_proj.weight,
        "k_proj.weight": layer.k_proj.weight,
        "v_proj.weight": layer.v_proj.weight,
        "o_proj.weight": layer.o_proj.weight,
        "index_qk_proj.weight": index.index_qk_proj.weight,
        "q_norm": 1.0 + layer.q_norm.weight.float(),
        "k_norm": 1.0 + layer.k_norm.weight.float(),
        "index_q_norm": 1.0 + index.q_layernorm.weight.float(),
        "index_k_norm": 1.0 + index.k_layernorm.weight.float(),
        "frequencies": rotary.inv_freq,
        "out": got,
        "mask": mask.to(torch.int32),
    }
    for key, tensor in tensors.items():
        out[f"{name}.{key}"] = tensor.detach().contiguous().clone()


with torch.no_grad():
    for dtype in (torch.float32, torch.bfloat16):
        case(dtype)
save_file(out, Path(__file__).parent / "reference_attention.safetensors")
print(len(out), "tensors")
