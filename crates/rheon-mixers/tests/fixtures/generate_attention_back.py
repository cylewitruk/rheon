# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.15.0", "numpy==2.5.5", "safetensors==0.8.0"]
# ///
"""Attention with LoRA on each of its products, as PEFT's `Linear` computes it (`base(x) + lora_B(lora_A(x)) * scaling`),
differentiated by PyTorch's autograd, on the CPU, in f32, with made-up values.

    uv run generate_attention_back.py

Writes `reference_attention_back.safetensors` beside this file. Heads: 4 queries' to 2 keys', keys 6 wide, values 4; rows 8 wide;
terms of rank 2. `{case}.…`:

- `grouped`: queries, keys and values, the keys and queries turned (all 6 channels), a sink, every row read through its own; two
  sequences, of 2 kept rows and a step of 3, and of 1 and 2. `gated`: as `grouped`, with each query and key head normed
  (`F.rms_norm`, a weight each), 4 channels turned, no sink, and the heads' reads gated, `read · sigmoid(gate)`, before the output.
  Each holds `x{n}` and `kept{n}`, sequence `n`'s step's and kept rows (the kept rows' keys and values made by the same layer, and
  given no gradient, as a state is); `{product}.{w,a,b}` for `queries`, `keys`, `values`, `output` (and `gates`); `q_norm`, `k_norm`,
  `sinks`; `dy`, and autograd's `dx` (the sequences' step rows, in order) and `{product}.{da,db}`.
- `shared`: a layer that writes keys and values and one that reads them in the same step, as `grouped` but each row reading the
  last 3 rows through its own and no sink; one sequence, 2 kept rows and a step of 5. The writer's `writer.x`, `writer.kept`,
  `writer.{product}.…`; the reader's `reader.x` and its queries' and output's; the loss is on the reader's output alone (`dy`):
  `writer.dx`, `reader.dx`, and the writer's keys' and values' and the reader's queries' and output's `….{da,db}`.
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)

rng = np.random.default_rng(37)
out = {}

HIDDEN, HEADS, KV, KEY, VALUE, RANK, LORA, SCALE, EPS = 8, 4, 2, 6, 4, 2, 0.5, 0.35, 1e-6
FREQUENCIES = torch.tensor([1.0, 0.31, 0.097])
SHAPES = {
    "queries": (HEADS * KEY, HIDDEN),
    "keys": (KV * KEY, HIDDEN),
    "values": (KV * VALUE, HIDDEN),
    "output": (HIDDEN, HEADS * VALUE),
    "gates": (HEADS * VALUE, HIDDEN),
}


def normal(*shape, std=1.0):
    return torch.tensor(rng.normal(0.0, std, size=shape), dtype=torch.float32)


def product(name, prefix, trains=True):
    rows, cols = SHAPES[name]
    w, a, b = normal(rows, cols, std=0.3), normal(RANK, cols, std=0.3), normal(rows, RANK, std=0.3)
    out.update({f"{prefix}.{name}.w": w, f"{prefix}.{name}.a": a, f"{prefix}.{name}.b": b})
    return (w, a.clone().requires_grad_(trains), b.clone().requires_grad_(trains))


def lora(x, p):
    w, a, b = p
    return F.linear(x, w) + F.linear(F.linear(x, a), b) * LORA


def rotate(x, places, rotated):
    """Each head's first `rotated` channels turned by its row's place, as the authors' `rotate_half` does."""
    half = rotated // 2
    angles = places[:, None].float() * FREQUENCIES[:half]
    cos = torch.cat([angles.cos(), angles.cos()], -1)[:, None]
    sin = torch.cat([angles.sin(), angles.sin()], -1)[:, None]
    turned, rest = x[..., :rotated], x[..., rotated:]
    rotate_half = torch.cat([-turned[..., half:], turned[..., :half]], -1)
    return torch.cat([turned * cos + rotate_half * sin, rest], -1)


def heads(x, products, norms, rotated, places):
    """Queries, keys and values of rows `x` at `places`: normed, then turned."""
    q = lora(x, products["queries"]).view(-1, HEADS, KEY)
    k = lora(x, products["keys"]).view(-1, KV, KEY)
    v = lora(x, products["values"]).view(-1, KV, VALUE)
    if norms is not None:
        q, k = F.rms_norm(q, (KEY,), norms[0], EPS), F.rms_norm(k, (KEY,), norms[1], EPS)
    return rotate(q, places, rotated), rotate(k, places, rotated), v


def attend(q, k, v, start, window=None, sinks=None):
    """Each row at `start + r` reads the keys at places through its own, the last `window` of them if given."""
    k, v = k.repeat_interleave(HEADS // KV, 1), v.repeat_interleave(HEADS // KV, 1)
    rows = []
    for r in range(q.shape[0]):
        place = start + r
        first = 0 if window is None else max(0, place + 1 - window)
        scores = torch.einsum("hk,jhk->hj", q[r], k[first : place + 1]) * SCALE
        if sinks is not None:
            scores = torch.cat([scores, sinks[:, None]], -1)
        weights = torch.softmax(scores, -1)[:, : place + 1 - first]
        rows.append(torch.einsum("hj,jhv->hv", weights, v[first : place + 1]).reshape(HEADS * VALUE))
    return torch.stack(rows)


def layer(case, gated):
    names = ["queries", "keys", "values", "output"] + (["gates"] if gated else [])
    products = {name: product(name, case) for name in names}
    norms = (normal(KEY, std=0.3) + 1, normal(KEY, std=0.3) + 1) if gated else None
    if gated:
        out[f"{case}.q_norm"], out[f"{case}.k_norm"] = norms
    sinks = None if gated else normal(HEADS)
    if sinks is not None:
        out[f"{case}.sinks"] = sinks
    rotated = 4 if gated else KEY
    steps, dxs = [], []
    for n, (kept, step) in enumerate([(2, 3), (1, 2)]):
        prefix, x = normal(kept, HIDDEN), normal(step, HIDDEN).requires_grad_()
        out[f"{case}.kept{n}"], out[f"{case}.x{n}"] = prefix, x.detach().clone()
        with torch.no_grad():
            _, k0, v0 = heads(prefix, products, norms, rotated, torch.arange(kept))
        q, k, v = heads(x, products, norms, rotated, torch.arange(kept, kept + step))
        read = attend(q, torch.cat([k0, k]), torch.cat([v0, v]), kept, sinks=sinks)
        if gated:
            read = read * torch.sigmoid(lora(x, products["gates"]))
        steps.append(lora(read, products["output"]))
        dxs.append(x)
    y = torch.cat(steps)
    dy = normal(*y.shape)
    y.backward(dy)
    out[f"{case}.dy"] = dy
    out[f"{case}.dx"] = torch.cat([x.grad for x in dxs])
    for name, (_, a, b) in products.items():
        out[f"{case}.{name}.da"], out[f"{case}.{name}.db"] = a.grad, b.grad


layer("grouped", gated=False)
layer("gated", gated=True)

# A writer and a reader of its rows, in one step longer than what a row reads.
WINDOW, KEPT, STEP = 3, 2, 5
writer = {name: product(name, "shared.writer", trains=name in ("keys", "values")) for name in ["queries", "keys", "values", "output"]}
reader = {name: product(name, "shared.reader") for name in ["queries", "output"]}
prefix = normal(KEPT, HIDDEN)
out["shared.writer.kept"] = prefix
xw, xr = normal(STEP, HIDDEN).requires_grad_(), normal(STEP, HIDDEN).requires_grad_()
out["shared.writer.x"], out["shared.reader.x"] = xw.detach().clone(), xr.detach().clone()
with torch.no_grad():
    _, k0, v0 = heads(prefix, writer, None, KEY, torch.arange(KEPT))
_, k, v = heads(xw, writer, None, KEY, torch.arange(KEPT, KEPT + STEP))
q = rotate(lora(xr, reader["queries"]).view(-1, HEADS, KEY), torch.arange(KEPT, KEPT + STEP), KEY)
y = lora(attend(q, torch.cat([k0, k]), torch.cat([v0, v]), KEPT, window=WINDOW), reader["output"])
dy = normal(*y.shape)
y.backward(dy)
out["shared.dy"] = dy
out["shared.writer.dx"], out["shared.reader.dx"] = xw.grad, xr.grad
for prefix_name, products in [("shared.writer", writer), ("shared.reader", reader)]:
    for name, (_, a, b) in products.items():
        if a.requires_grad:
            out[f"{prefix_name}.{name}.da"], out[f"{prefix_name}.{name}.db"] = a.grad, b.grad

save_file(out, Path(__file__).parent / "reference_attention_back.safetensors", metadata={"torch": torch.__version__})
