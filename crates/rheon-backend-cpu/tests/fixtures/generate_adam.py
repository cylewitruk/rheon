# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.15.0", "numpy==2.5.5", "safetensors==0.8.0"]
# ///
"""`torch.optim.Adam`'s single-tensor path (`foreach=False`) over several steps, on the CPU, in f32, with made-up values.

    uv run generate_adam.py

Writes `reference_adam.safetensors` beside this file: a parameter `p`, and for each step `n` from 1, its gradient `g{n}` and what
the step leaves, the first moment `m{n}`, the second `v{n}` and the parameter `p{n}`. Its rate is 0.01, its betas 0.9 and 0.999,
its eps 1e-8, and its values include zeros, large and tiny gradients.
"""

from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)

rng = np.random.default_rng(39)
out = {}

param = torch.tensor(rng.normal(0.0, 1.0, size=37), dtype=torch.float32)
out["p"] = param.clone()
param = torch.nn.Parameter(param)
adam = torch.optim.Adam([param], lr=1e-2, betas=(0.9, 0.999), eps=1e-8, foreach=False)
for n in range(1, 5):
    grad = torch.tensor(rng.normal(0.0, 1.0, size=37), dtype=torch.float32)
    grad[0], grad[1], grad[2] = 0.0, 1e4, 1e-6
    param.grad = grad
    adam.step()
    state = adam.state[param]
    out[f"g{n}"] = grad.clone()
    out[f"m{n}"] = state["exp_avg"].clone()
    out[f"v{n}"] = state["exp_avg_sq"].clone()
    out[f"p{n}"] = param.detach().clone()

save_file(out, Path(__file__).parent / "reference_adam.safetensors", metadata={"torch": torch.__version__})
