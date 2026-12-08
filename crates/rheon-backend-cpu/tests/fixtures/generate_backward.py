# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.15.0", "numpy==2.5.5", "safetensors==0.8.0"]
# ///
"""Differentiates the base families with PyTorch's autograd, on the CPU, in f32, with made-up values.

    uv run generate_backward.py

Writes `reference_backward.safetensors` beside this file. Each case `{case}.…` holds the forward's inputs, an output gradient `dy`,
and the gradients autograd gives for them (`dx`, and `dw` for a product's matrix):

- `linear.{n}`: `x · wᵀ`, at two shapes, one of 16 inputs so a row's sum is longer than a register.
- `rms_norm.{n}`: `F.rms_norm` with a weight, at a narrow width and one that isn't a power of two.
- `rms_norm_groups`: rows that take two weight rows in turn, as a grouped norm does.
- `unary.{op}`: each elementwise function, on values that include both zeros, `NaN` and the clamp's limits exactly.
- `multiply`, `scale_rows`: products of two values, and rows scaled by a value each.
- `swiglu`, `swiglu_clamped`: `silu(gate) · up`, the second with the gate capped at 0.5 and up kept within ±0.5, with values past
  and at the limits.
- `feed_forward`: `down · (silu(gate · x) · (up · x))`.
- `rotate`: the authors' rotation (`x · cos + rotate_half(x) · sin`) of the first 6 of 8 channels of 2 heads, at places 5 to 7.
- `attend.{case}`: 3 rows at places 2 to 4 reading every key through their own, of 5 (two before the step), with 4 query heads to 2
  key heads: `plain`, `sink` (a score of nothing per head) and `softcap` (scores through `10 · tanh(s / 10)`).
- `token_stats`: 4 rows of 11 scores and their targets (as floats): each row's `[log p(target), logsumexp]` (`stats`), and the
  scores' gradient from made-up seeds of both.
- `cross_entropy`: the gradient of `F.cross_entropy` (the mean over rows) of the same scores and targets.
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)

rng = np.random.default_rng(35)
out = {}


def normal(*shape):
    return torch.tensor(rng.normal(0.0, 1.0, size=shape), dtype=torch.float32)


def record(case, inputs, f):
    """Runs `f` on `inputs` (a dict of tensors, each a leaf), seeds it with a made-up `dy`, and records inputs, `dy` and gradients."""
    leaves = {name: value.clone().requires_grad_(True) for name, value in inputs.items()}
    y = f(**leaves)
    dy = normal(*y.shape)
    y.backward(dy)
    for name, value in inputs.items():
        out[f"{case}.{name}"] = value.clone()
        out[f"{case}.d{name}"] = leaves[name].grad.contiguous()
    out[f"{case}.dy"] = dy.contiguous()


for n, (rows, inputs, outputs) in enumerate([(3, 5, 4), (7, 16, 9)]):
    record(f"linear.{n}", {"x": normal(rows, inputs), "w": normal(outputs, inputs)}, lambda x, w: F.linear(x, w))

EPS = 1e-5
for n, (rows, width) in enumerate([(3, 8), (5, 33)]):
    weight = normal(width)
    record(f"rms_norm.{n}", {"x": normal(rows, width)}, lambda x, weight=weight, width=width: F.rms_norm(x, (width,), weight, EPS))
    out[f"rms_norm.{n}.weight"] = weight

weights = normal(2, 6)
record(
    "rms_norm_groups",
    {"x": normal(4, 6)},
    lambda x: F.rms_norm(x.view(2, 2, 6), (6,), None, EPS).mul(weights).view(4, 6),
)
out["rms_norm_groups.weight"] = weights

values = torch.cat([normal(13), torch.tensor([0.0, -0.5, 0.75, -0.0, float("nan")])])
unary = {
    "silu": F.silu,
    "sigmoid": torch.sigmoid,
    "relu": F.relu,
    "square": torch.square,
    "tanh": torch.tanh,
    "scale": lambda x: x * 1.5,
    "offset": lambda x: x + 0.25,
    "clamp": lambda x: x.clamp(-0.5, 0.75),
}
for name, f in unary.items():
    record(f"unary.{name}", {"x": values}, lambda x, f=f: f(x))

record("multiply", {"a": normal(3, 5), "b": normal(3, 5)}, lambda a, b: a * b)
record("scale_rows", {"scales": normal(3), "x": normal(3, 4)}, lambda scales, x: x * scales[:, None])

swiglu_values = {"gate": torch.cat([normal(2, 6), torch.tensor([[0.5, 0.75, -3.0, 0.4, 2.0, -0.5]])]), "up": torch.cat([normal(2, 6), torch.tensor([[0.5, -0.5, 0.75, -0.75, 0.25, 0.0]])])}
record("swiglu", swiglu_values, lambda gate, up: F.silu(gate) * up)
LIMIT = 0.5
record("swiglu_clamped", swiglu_values, lambda gate, up: F.silu(gate.clamp(max=LIMIT)) * up.clamp(-LIMIT, LIMIT))

HIDDEN, INTERMEDIATE = 8, 12
ffn = {"gate": normal(INTERMEDIATE, HIDDEN), "up": normal(INTERMEDIATE, HIDDEN), "down": normal(HIDDEN, INTERMEDIATE)}
record("feed_forward", {"x": normal(4, HIDDEN)}, lambda x: F.linear(F.silu(F.linear(x, ffn["gate"])) * F.linear(x, ffn["up"]), ffn["down"]))
for name, w in ffn.items():
    out[f"feed_forward.{name}"] = w

ROTATED, DIM, HEADS = 6, 8, 2
frequencies = torch.tensor([1.0, 0.31, 0.097])
angles = torch.arange(5, 8, dtype=torch.float32)[:, None] * frequencies


def rotate(x):
    x = x.view(3, HEADS, DIM)
    turned, rest = x[..., :ROTATED], x[..., ROTATED:]
    cos = torch.cat([angles.cos(), angles.cos()], -1)[:, None]
    sin = torch.cat([angles.sin(), angles.sin()], -1)[:, None]
    half = ROTATED // 2
    rotate_half = torch.cat([-turned[..., half:], turned[..., :half]], -1)
    return torch.cat([turned * cos + rotate_half * sin, rest], -1).reshape(3, HEADS * DIM)


record("rotate", {"x": normal(3, HEADS * DIM)}, rotate)
out["rotate.frequencies"] = frequencies

Q_HEADS, KV_HEADS, KEY, VALUE, HELD, START, SCALE = 4, 2, 8, 6, 5, 2, 0.35
sinks = normal(Q_HEADS)


def attend(queries, keys, values, sink=None, cap=None):
    queries = queries.view(3, Q_HEADS, KEY)
    keys = keys.view(HELD, KV_HEADS, KEY).repeat_interleave(Q_HEADS // KV_HEADS, 1)
    values = values.view(HELD, KV_HEADS, VALUE).repeat_interleave(Q_HEADS // KV_HEADS, 1)
    rows = []
    for row in range(3):
        place = START + row
        scores = torch.einsum("hk,jhk->hj", queries[row], keys[: place + 1]) * SCALE
        if cap is not None:
            scores = torch.tanh(scores / cap) * cap
        if sink is not None:
            scores = torch.cat([scores, sink[:, None]], -1)
        weights = torch.softmax(scores, -1)[:, : place + 1]
        rows.append(torch.einsum("hj,jhv->hv", weights, values[: place + 1]).reshape(Q_HEADS * VALUE))
    return torch.stack(rows)


operands = {"queries": normal(3, Q_HEADS * KEY), "keys": normal(HELD, KV_HEADS * KEY), "values": normal(HELD, KV_HEADS * VALUE)}
record("attend.plain", operands, lambda **o: attend(**o))
record("attend.sink", operands, lambda **o: attend(**o, sink=sinks))
out["attend.sink.sinks"] = sinks
record("attend.softcap", operands, lambda **o: attend(**o, cap=10.0))

VOCAB = 11
token_scores = normal(4, VOCAB) * 3
targets = torch.tensor([3, 0, 10, 7])


def token_stats(scores):
    log_sum = torch.logsumexp(scores, -1)
    return torch.stack([scores.gather(-1, targets[:, None])[:, 0] - log_sum, log_sum], -1)


record("token_stats", {"scores": token_scores}, token_stats)
out["token_stats.targets"] = targets.float()
out["token_stats.stats"] = token_stats(token_scores)
scores = token_scores.clone().requires_grad_(True)
F.cross_entropy(scores, targets).backward()
out["cross_entropy.dscores"] = scores.grad

save_file(out, Path(__file__).parent / "reference_backward.safetensors", metadata={"torch": torch.__version__})
