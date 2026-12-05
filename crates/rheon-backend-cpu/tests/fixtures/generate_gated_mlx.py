# /// script
# requires-python = ">=3.12"
# dependencies = ["mlx==0.32.5", "mlx-lm==0.32.2", "numpy", "safetensors"]
# ///
"""Runs Qwen3.5's gated delta attention through MLX (mlx-lm's layer, on the GPU, in bf16), with made-up values, at the model's key
width of 128: what [`Profile::Replay`] is checked against.

The layer stays in its default training mode, so mlx-lm takes its generic recurrence, not its GPU kernel (it passes
`use_kernel=not self.training`). `out` and `out_cpu` record that path only.

    uv run generate_gated_mlx.py

Writes `reference_gated_mlx.safetensors` beside this file: `heads4.bfloat16.…` holds the weights in rheon's layout (the convolution as
`[taps, channels]`, the f32 ones as f32), the rows `x` and the output `out`, and `out_cpu` from MLX's CPU.
"""

from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm.models.qwen3_5 import GatedDeltaNet, TextModelArgs
from safetensors.numpy import save_file

rng = np.random.default_rng(128)
ROWS, HIDDEN, KEY_HEADS, VALUE_HEADS, DIM, TAPS = 7, 64, 2, 4, 128, 4


def normal(shape, std):
    return rng.normal(0.0, std, size=shape).astype(np.float32)


args = TextModelArgs(
    hidden_size=HIDDEN,
    linear_num_key_heads=KEY_HEADS,
    linear_num_value_heads=VALUE_HEADS,
    linear_key_head_dim=DIM,
    linear_value_head_dim=DIM,
    linear_conv_kernel_dim=TAPS,
    rms_norm_eps=1e-6,
)
layer = GatedDeltaNet(args)
bf16 = mx.bfloat16
weights = {
    "qkv": normal(layer.in_proj_qkv.weight.shape, 0.05),
    "z": normal(layer.in_proj_z.weight.shape, 0.05),
    "b": normal(layer.in_proj_b.weight.shape, 0.05),
    "a": normal(layer.in_proj_a.weight.shape, 0.05),
    "o": normal(layer.out_proj.weight.shape, 0.05),
}
conv = normal(layer.conv1d.weight.shape, 0.2)
a_log = normal(VALUE_HEADS, 0.5)
dt_bias = normal(VALUE_HEADS, 0.5)
norm = 1.0 + normal(DIM, 0.3)
layer.in_proj_qkv.weight = mx.array(weights["qkv"]).astype(bf16)
layer.in_proj_z.weight = mx.array(weights["z"]).astype(bf16)
layer.in_proj_b.weight = mx.array(weights["b"]).astype(bf16)
layer.in_proj_a.weight = mx.array(weights["a"]).astype(bf16)
layer.out_proj.weight = mx.array(weights["o"]).astype(bf16)
layer.conv1d.weight = mx.array(conv).astype(bf16)
layer.A_log = mx.array(a_log)
layer.dt_bias = mx.array(dt_bias).astype(bf16)
layer.norm.weight = mx.array(norm).astype(bf16)
x = mx.array(normal((1, ROWS, HIDDEN), 1.0)).astype(bf16)
# Training mode (the default): mlx-lm's generic recurrence, not its kernel.
out = layer(x)
mx.eval(out)
# The same on the CPU: a bf16 layer whose sums run in another order.
with mx.stream(mx.cpu):
    out_cpu = layer(x)
    mx.eval(out_cpu)


def f32(a):
    return np.array(a.astype(mx.float32))


case = "heads4.bfloat16"
tensors = {f"{case}.{k}": f32(getattr(layer, n).weight) for k, n in
           [("qkv", "in_proj_qkv"), ("z", "in_proj_z"), ("b", "in_proj_b"), ("a", "in_proj_a"), ("o", "out_proj")]}
tensors |= {
    f"{case}.conv": np.ascontiguousarray(f32(layer.conv1d.weight)[:, :, 0].T),
    f"{case}.decay": a_log,
    f"{case}.bias": f32(layer.dt_bias),
    f"{case}.norm": f32(layer.norm.weight),
    f"{case}.x": f32(x)[0],
    f"{case}.out": f32(out)[0],
    f"{case}.out_cpu": f32(out_cpu)[0],
}
save_file(tensors, str(Path(__file__).with_name("reference_gated_mlx.safetensors")))
print(mx.default_device(), {k: v.shape for k, v in tensors.items()})
