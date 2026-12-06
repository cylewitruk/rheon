# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.15.0", "transformers==5.26.0", "numpy", "safetensors"]
# ///
"""Runs Qwen4's index (`Qwen4ExpTextQSAIndexer`) through its authors' public code, on the CPU, with made-up values.

    uv run generate_index.py

Writes `reference_index.safetensors` beside this file. `index.{dtype}.…`: the index's projection of the rows, `qk` (queries, then the
key); the norms' weights as applied, `q_norm` and `k_norm` (`1 + w`, `f32`); the rotation's `frequencies`; the queries normed and
turned at their places, `queries`; each complete block's mean key, `means`, and that normed and turned at the block's first place,
`pooled`; and the rows each row reads, `mask` (`[rows, rows]`, 1 where it reads). The index's heads are of another width than
attention's, and turn as many channels. The script checks that its steps, the authors' written out, pick as the authors' layer does, and
that no row's last pick and the block after it score within 0.1% of each other.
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

rng = np.random.default_rng(28)
out = {}

ROWS, HEADS, DIM, BLOCK, BUDGET = 27, 3, 12, 4, 8
config = Qwen4ExpTextConfig(
    hidden_size=24,
    num_attention_heads=2,
    num_key_value_heads=1,
    head_dim=16,
    rope_parameters={"rope_type": "default", "rope_theta": 1e4, "partial_rotary_factor": 0.5},
    indexer_n_heads=HEADS,
    indexer_kv_heads=1,
    indexer_head_dim=DIM,
    indexer_budget=BUDGET,
    indexer_compress_ratio=BLOCK,
)


def normal(shape, std, dtype=torch.float32):
    return torch.from_numpy((rng.standard_normal(shape) * std).astype(np.float32)).to(dtype)


def case(dtype):
    index = qwen.Qwen4ExpTextQSAIndexer(config, 0)
    index.index_qk_proj.weight.copy_(normal(index.index_qk_proj.weight.shape, 0.3))
    for norm in (index.q_layernorm, index.k_layernorm):
        norm.weight.copy_(normal((DIM,), 0.3))
    index = index.to(dtype)
    rotary = qwen.Qwen4ExpTextRotaryEmbedding(config)
    x = normal((1, ROWS, config.hidden_size), 1.0, dtype)
    cos, sin = rotary(x, torch.arange(ROWS)[None])
    # One sequence without padding: the counts of rows before each row, and after the last.
    counts = torch.arange(ROWS + 1)[None]
    picked = index(x, (cos, sin), counts)[0]
    assert picked.shape == (ROWS, BUDGET + BLOCK - 1)
    theirs = torch.zeros(ROWS, ROWS + 1, dtype=torch.bool).scatter(1, picked.long().where(picked >= 0, ROWS), True)[:, :-1]

    # The layer's steps, written out.
    qk = index.index_qk_proj(x)[0]
    q, k = qk.split([HEADS * DIM, DIM], -1)
    queries = qwen.apply_rotary_pos_emb(index.q_layernorm(q.reshape(1, ROWS, HEADS, DIM)), cos=cos, sin=sin, unsqueeze_dim=2)[0]
    blocks = ROWS // BLOCK
    means = k[: blocks * BLOCK].reshape(blocks, BLOCK, DIM).float().mean(1).to(dtype)
    starts = torch.arange(blocks) * BLOCK
    pooled = qwen.apply_rotary_pos_emb(
        index.k_layernorm(means).unsqueeze(1), cos=cos[0].index_select(0, starts), sin=sin[0].index_select(0, starts)
    ).squeeze(1)
    ours = torch.zeros(ROWS, ROWS, dtype=torch.bool)
    for place in range(ROWS):
        seen = (place + 1) // BLOCK
        scores = (queries[place].float() @ pooled[:seen].float().T).relu().sum(0) / math.sqrt(DIM)
        best = scores.sort(descending=True)
        top = BUDGET // BLOCK
        if seen > top:
            near = best.values[top - 1] - best.values[top]
            assert near > 1e-3 * best.values[top - 1].abs(), (place, best.values)
        for block in best.indices[:top].tolist():
            ours[place, block * BLOCK : (block + 1) * BLOCK] = True
        ours[place, seen * BLOCK : place + 1] = True
    assert torch.equal(ours, theirs), (ours ^ theirs).nonzero()
    assert not theirs.all(-1).all(), "no row picks"

    name = f"index.{str(dtype).removeprefix('torch.')}"
    tensors = {
        "qk": qk,
        "q_norm": 1.0 + index.q_layernorm.weight.float(),
        "k_norm": 1.0 + index.k_layernorm.weight.float(),
        "frequencies": rotary.inv_freq,
        "queries": queries.flatten(1),
        "means": means,
        "pooled": pooled,
        "mask": theirs.to(torch.int32),
    }
    for key, tensor in tensors.items():
        out[f"{name}.{key}"] = tensor.detach().contiguous().clone()


with torch.no_grad():
    for dtype in (torch.float32, torch.bfloat16):
        case(dtype)
save_file(out, Path(__file__).parent / "reference_index.safetensors")
print(len(out), "tensors")
