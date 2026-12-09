# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.15.0", "numpy==2.5.5", "safetensors==0.8.0"]
# ///
"""A SwiGLU with LoRA on each of its products, as PEFT's `Linear` computes it (`base(x) + lora_B(lora_A(x)) * scaling`),
differentiated by PyTorch's autograd, on the CPU, in f32, with made-up values.

    uv run generate_feed_back.py

Writes `reference_feed_back.safetensors` beside this file. `{case}.…`, for `plain` and for `biased` (each product with a bias, added
to its base output before its term): the rows `x`; `{gate,up,down}.{w,a,b}` and, biased, `….bias`; `scale`; an output gradient `dy`;
and autograd's gradients of the rows, `dx`, and of each term's factors, `{gate,up,down}.{da,db}`.
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)

rng = np.random.default_rng(36)
out = {}

ROWS, HIDDEN, INNER, RANK, SCALE = 5, 8, 12, 3, 0.75


def normal(*shape, std=1.0):
    return torch.tensor(rng.normal(0.0, std, size=shape), dtype=torch.float32)


def lora(x, w, bias, a, b):
    """PEFT's `Linear.forward`, in f32."""
    return F.linear(x, w, bias) + F.linear(F.linear(x, a), b) * SCALE


for case, biased in [("plain", False), ("biased", True)]:
    x = normal(ROWS, HIDDEN)
    out[f"{case}.x"] = x
    out[f"{case}.scale"] = torch.tensor([SCALE])
    parts = {}
    for part, (rows, cols) in {"gate": (INNER, HIDDEN), "up": (INNER, HIDDEN), "down": (HIDDEN, INNER)}.items():
        w, a, b = normal(rows, cols, std=0.3), normal(RANK, cols, std=0.3), normal(rows, RANK, std=0.3)
        bias = normal(rows, std=0.3) if biased else None
        out.update({f"{case}.{part}.w": w, f"{case}.{part}.a": a, f"{case}.{part}.b": b})
        if biased:
            out[f"{case}.{part}.bias"] = bias
        parts[part] = (w, bias, a.clone().requires_grad_(), b.clone().requires_grad_())
    rows = x.clone().requires_grad_()
    gate, up = lora(rows, *parts["gate"]), lora(rows, *parts["up"])
    y = lora(F.silu(gate) * up, *parts["down"])
    dy = normal(ROWS, HIDDEN)
    y.backward(dy)
    out[f"{case}.dy"] = dy
    out[f"{case}.dx"] = rows.grad
    for part, (_, _, a, b) in parts.items():
        out[f"{case}.{part}.da"] = a.grad
        out[f"{case}.{part}.db"] = b.grad

save_file(out, Path(__file__).parent / "reference_feed_back.safetensors", metadata={"torch": torch.__version__})
