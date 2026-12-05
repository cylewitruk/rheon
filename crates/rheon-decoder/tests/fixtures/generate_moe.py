# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.15.0", "transformers==5.26.0", "numpy", "safetensors"]
# ///
"""Runs Qwen3.5's block of experts through its authors' public code, on the CPU, in bf16, with made-up values.

    uv run generate_moe.py

Writes `reference_moe.safetensors` beside this file, every tensor as f32 (the bf16 values exactly): the rows `x`; the router's
`router`; the experts' `gate`, `up` and `down`, stacked, `[experts, …]`; the shared expert's `shared.gate`, `.up`, `.down` and its
gate `shared.scale`; and what the block makes of them: the shared expert scaled by its gate, `shared.out`, the picks `ids` and their
`weights`, the routed experts' sum `routed`, and the block's output `out`.

`decoder.…` holds a model of that block alone, as Qwen3.5's layers wrap it: the `embedding` and `head`, the input and last norms'
weights as they are applied (`1 + w`, in f32), `norm` and `final`, the `tokens`, and the head's `scores` of each row.
"""

import os
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as qwen
from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)

rng = np.random.default_rng(355)
ROWS, HIDDEN, INNER, SHARED, EXPERTS, TOP, VOCAB = 9, 32, 16, 24, 8, 2, 16


def normal(shape, std):
    return torch.tensor(rng.normal(0.0, std, size=shape), dtype=torch.float32)


config = Qwen3_5MoeTextConfig(
    hidden_size=HIDDEN,
    moe_intermediate_size=INNER,
    shared_expert_intermediate_size=SHARED,
    num_experts=EXPERTS,
    num_experts_per_tok=TOP,
)
block = qwen.Qwen3_5MoeSparseMoeBlock(config)
with torch.no_grad():
    block.gate.weight.copy_(normal((EXPERTS, HIDDEN), 0.3))
    block.experts.gate_up_proj.copy_(normal((EXPERTS, 2 * INNER, HIDDEN), 0.2))
    block.experts.down_proj.copy_(normal((EXPERTS, HIDDEN, INNER), 0.2))
    for part, shape in [("gate", (SHARED, HIDDEN)), ("up", (SHARED, HIDDEN)), ("down", (HIDDEN, SHARED))]:
        getattr(block.shared_expert, f"{part}_proj").weight.copy_(normal(shape, 0.2))
    block.shared_expert_gate.weight.copy_(normal((1, HIDDEN), 0.3))
block = block.to(torch.bfloat16).eval()
x = normal((1, ROWS, HIDDEN), 1.0).to(torch.bfloat16)

with torch.no_grad():
    rows = x.view(-1, HIDDEN)
    shared = F.sigmoid(block.shared_expert_gate(rows)) * block.shared_expert(rows)
    _, weights, ids = block.gate(rows)
    routed = block.experts(rows, ids, weights)
    out = block(x)[0]


def f32(t):
    return t.detach().to(torch.float32).contiguous()


gate, up = block.experts.gate_up_proj.chunk(2, dim=1)
tensors = {
    "x": f32(x[0]),
    "router": f32(block.gate.weight),
    "gate": f32(gate),
    "up": f32(up),
    "down": f32(block.experts.down_proj),
    "shared.gate": f32(block.shared_expert.gate_proj.weight),
    "shared.up": f32(block.shared_expert.up_proj.weight),
    "shared.down": f32(block.shared_expert.down_proj.weight),
    "shared.scale": f32(block.shared_expert_gate.weight),
    "shared.out": f32(shared),
    "ids": ids.to(torch.float32).contiguous(),
    "weights": f32(weights),
    "routed": f32(routed),
    "out": f32(out),
}
# The block in a layer of its own: norm, block, add; then the last norm and the head.
embedding = normal((VOCAB, HIDDEN), 1.0).to(torch.bfloat16)
head = normal((VOCAB, HIDDEN), 0.2).to(torch.bfloat16)
norms = []
for _ in range(2):
    norm = qwen.Qwen3_5MoeRMSNorm(HIDDEN, eps=1e-6)
    with torch.no_grad():
        norm.weight.copy_(normal(HIDDEN, 0.3))
    norms.append(norm.to(torch.bfloat16).eval())
tokens = torch.tensor(rng.integers(0, VOCAB, size=ROWS))
with torch.no_grad():
    rows = embedding[tokens][None]
    rows = rows + block(norms[0](rows))
    scores = F.linear(norms[1](rows), head)[0]
tensors |= {
    "decoder.embedding": f32(embedding),
    "decoder.head": f32(head),
    "decoder.norm": 1.0 + norms[0].weight.float(),
    "decoder.final": 1.0 + norms[1].weight.float(),
    "decoder.tokens": tokens.to(torch.int32),
    "decoder.scores": f32(scores),
}
save_file(tensors, str(Path(__file__).with_name("reference_moe.safetensors")))
print({k: tuple(v.shape) for k, v in tensors.items()})
