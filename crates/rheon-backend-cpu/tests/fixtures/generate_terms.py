# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.15.0", "numpy==2.5.5", "safetensors==0.8.0"]
# ///
"""LoRA's forward as PEFT's `Linear` computes it, `base(x) + lora_B(lora_A(x)) * scaling`, the base in the activation type and the
low-rank part in f32, its sum rounded to the activation type once, with made-up values.

    uv run generate_terms.py

Writes `reference_terms.safetensors` beside this file. `{case}.{dtype}.…` holds rows `x`, the base matrix `w`, `a` (`[rank, inputs]`),
`b` (`[outputs, rank]`), `scale` and the output `out`:

- `linear`: 5 rows, 16 inputs, 9 outputs, rank 4: inputs longer than a register.
- `feed_forward`: a SwiGLU of 8 wide rows and 12 between, with a term on each of gate, up and down (`{gate,up,down}.{w,a,b}`).
- `back`: autograd's gradients of the low-rank part, `lora_B(lora_A(x)) * scaling` in f32 of `x` rounded to the activation type, for
  `linear`'s rows and factors and an output gradient `dy`, f32: `da`, `db` and `dx`.
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)

rng = np.random.default_rng(3)
out = {}


def normal(*shape, std=1.0):
    return torch.tensor(rng.normal(0.0, std, size=shape), dtype=torch.float32)


def lora(x, w, a, b, scale, dtype):
    """PEFT's `Linear.forward`: the base layer in the activation type, then the adapter in f32, added and cast back once."""
    base = F.linear(x.to(dtype), w.to(dtype))
    return (base.float() + F.linear(F.linear(x.to(dtype).float(), a), b) * scale).to(dtype)


SCALE = 0.75
for name, dtype in [("float32", torch.float32), ("bfloat16", torch.bfloat16)]:
    x, w, a, b = normal(5, 16), normal(9, 16, std=0.3), normal(4, 16, std=0.3), normal(9, 4, std=0.3)
    key = f"linear.{name}"
    out.update({f"{key}.x": x, f"{key}.w": w, f"{key}.a": a, f"{key}.b": b, f"{key}.scale": torch.tensor([SCALE])})
    out[f"{key}.out"] = lora(x, w, a, b, SCALE, dtype).float()

    key = f"feed_forward.{name}"
    x = normal(4, 8)
    out[f"{key}.x"] = x
    parts = {}
    for part, (rows, cols) in {"gate": (12, 8), "up": (12, 8), "down": (8, 12)}.items():
        w, a, b = normal(rows, cols, std=0.3), normal(3, cols, std=0.3), normal(rows, 3, std=0.3)
        parts[part] = (w, a, b)
        out.update({f"{key}.{part}.w": w, f"{key}.{part}.a": a, f"{key}.{part}.b": b})
    gate = lora(x, *parts["gate"], SCALE, dtype)
    up = lora(x, *parts["up"], SCALE, dtype)
    act = (F.silu(gate.float()).to(dtype).float() * up.float()).to(dtype)
    out[f"{key}.out"] = lora(act.float(), *parts["down"], SCALE, dtype).float()
    out[f"{key}.scale"] = torch.tensor([SCALE])

for name, dtype in [("float32", torch.float32), ("bfloat16", torch.bfloat16)]:
    key = f"linear.{name}"
    x = out[f"{key}.x"].to(dtype).float().requires_grad_()
    a, b = out[f"{key}.a"].clone().requires_grad_(), out[f"{key}.b"].clone().requires_grad_()
    dy = normal(5, 9)
    (F.linear(F.linear(x, a), b) * SCALE).backward(dy)
    key = f"back.{name}"
    out.update({f"{key}.dy": dy, f"{key}.da": a.grad, f"{key}.db": b.grad, f"{key}.dx": x.grad})

save_file(out, Path(__file__).parent / "reference_terms.safetensors", metadata={"torch": torch.__version__})
