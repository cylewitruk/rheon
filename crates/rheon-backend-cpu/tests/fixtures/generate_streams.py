# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.15.0", "transformers==5.26.0", "numpy", "safetensors"]
# ///
"""Runs Qwen4's hyper-connections (`Qwen4ExpTextGatedResidual`) through their authors' public code, on the CPU, in bf16, with made-up
values.

    uv run generate_streams.py

Writes `reference_streams.safetensors` beside this file, every tensor as f32 (the bf16 values exactly). `layer.…` is a sublayer's mixer:
its weights (`norm` as applied, `1 + w`; `down`, `up`, `inject`), the streams `x`, the row the sublayer reads `input`, each stream's
share of its output `inject_weights`, an output `y` and the streams after it, `next`. `last.…` is the mixer before the head, without
injection: its weights, and the rows `out` it gives of the same `x`.
"""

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

rng = np.random.default_rng(4)
ROWS, HIDDEN, STREAMS, RANK = 5, 32, 4, 16


def normal(shape, std):
    return torch.tensor(rng.normal(0.0, std, size=shape), dtype=torch.float32)


config = Qwen4ExpTextConfig(hidden_size=HIDDEN, hc_count=STREAMS, hc_lowrank=RANK, rms_norm_eps=1e-6)


def mixer(combine):
    module = qwen.Qwen4ExpTextGatedResidual(config, use_combine=combine)
    with torch.no_grad():
        module.hc_norm.weight.copy_(normal(STREAMS * HIDDEN, 0.3))
        module.input_mix_weight_down.weight.copy_(normal((RANK, STREAMS * HIDDEN), 0.1))
        module.input_mix_weight_up.weight.copy_(normal((STREAMS * HIDDEN, RANK), 0.4))
        if combine:
            module.block_inject_weight.weight.copy_(normal((STREAMS, STREAMS * HIDDEN), 0.1))
    return module.to(torch.bfloat16).eval()


def f32(t):
    return t.detach().to(torch.float32).contiguous()


def weights(name, module):
    out = {
        f"{name}.norm": 1.0 + module.hc_norm.weight.float(),
        f"{name}.down": f32(module.input_mix_weight_down.weight),
        f"{name}.up": f32(module.input_mix_weight_up.weight),
    }
    if module.block_inject_weight is not None:
        out[f"{name}.inject"] = f32(module.block_inject_weight.weight)
    return out


layer, last = mixer(True), mixer(False)
# Streams of unlike sizes.
x = (normal((ROWS, STREAMS, HIDDEN), 1.0) * torch.tensor([0.5, 1.0, 2.0, 4.0])[:, None]).reshape(ROWS, -1).to(torch.bfloat16)
y = normal((ROWS, HIDDEN), 1.0).to(torch.bfloat16)
with torch.no_grad():
    mixed, hyper_input, inject = layer(x)
    injection = y.unsqueeze(-2) * inject.unsqueeze(-1)
    after = hyper_input + injection.flatten(-2)
    out = last(x)

tensors = weights("layer", layer) | weights("last", last) | {
    "layer.x": f32(x),
    "layer.input": f32(mixed),
    "layer.inject_weights": f32(inject),
    "layer.y": f32(y),
    "layer.next": f32(after),
    "last.out": f32(out),
}
save_file(tensors, str(Path(__file__).with_name("reference_streams.safetensors")))
print({k: tuple(v.shape) for k, v in tensors.items()})
