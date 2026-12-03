"""Generates mlx_ssm.safetensors with MLX (made with 0.32.4) and mlx-lm (0.32.2, for its recurrence) on the GPU: python generate_ssm.py

Delta attention layers, one row at a time: `<case>.x`, `<case>.window` and `<case>.state` before the rows, `<case>.out`,
`<case>.next_window` and `<case>.next_state` after them, the weights by name, and the state after each row (`<case>.states`).
"""

import platform
import subprocess
from pathlib import Path

import mlx.core as mx
from mlx_lm.models.gated_delta import gated_delta_kernel

mx.set_default_device(mx.gpu)
mx.random.seed(47)
out = {}
BF16, F32 = mx.bfloat16, mx.float32
BOUND, EPS = -5.0, 1e-5


def matrix(key, shape, dtype, quantized):
    """A matrix's tensors, and its product with one row."""
    values = mx.random.normal(shape) * (1.4 / shape[1] ** 0.5)
    if not quantized:
        values = values.astype(dtype)
        out[f"{key}.weight"] = values
        return lambda x: x @ values.T
    weight, scales, biases = mx.quantize(values, group_size=64, bits=4)
    scales, biases = scales.astype(BF16), biases.astype(BF16)
    out.update({f"{key}.weight": weight, f"{key}.scales": scales, f"{key}.biases": biases})
    return lambda x: mx.quantized_matmul(
        x, weight, scales, biases, transpose=True, group_size=64, bits=4
    ).astype(x.dtype)


# MLX adds rows of up to 64 values one after another, and longer ones in 32 lanes of 4 values at a time. Delta attention always has
# the second order.
lanes = mx.fast.metal_kernel(
    name="lanes",
    input_names=["x"],
    output_names=["sums"],
    source="""
      uint row = threadgroup_position_in_grid.x, lane = thread_index_in_simdgroup;
      float sum = 0;
      for (int i = 0; i < 4; i++) {
        uint at = 4 * lane + i;
        if (at < D) { sum = x[row * D + at] + sum; }
      }
      sum = simd_sum(sum);
      if (lane == 0) { sums[row] = sum; }
    """,
)


def square_sum(x):
    squares = x * x
    dim = x.shape[-1]
    if dim > 64:
        return squares.sum(-1, keepdims=True)
    flat = squares.reshape(-1, dim)
    sums = lanes(
        inputs=[flat],
        template=[("D", dim)],
        grid=(32 * flat.shape[0], 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(flat.shape[0],)],
        output_dtypes=[F32],
    )[0]
    return sums.reshape(*x.shape[:-1], 1)


def unit(x):
    return x * mx.rsqrt(square_sum(x) + 1e-6)


# Heads, width of a head, hidden width, rank of the decay and the gate, taps, rows, type, whether quantized.
CASES = {
    "small": (3, 64, 40, 24, 4, 5, BF16, False),
    "wide": (2, 128, 128, 64, 4, 6, BF16, True),
    "narrow": (2, 32, 24, 20, 2, 4, F32, False),
    "single": (2, 64, 30, 16, 1, 3, F32, False),
    "three": (2, 96, 36, 16, 3, 1, BF16, False),
    "long": (2, 64, 40, 24, 4, 2, F32, False),
}
for case, (heads, dim, hidden, rank, taps, rows, dtype, quantized) in CASES.items():
    width = heads * dim
    key = lambda name: f"{case}.{name}"
    make = lambda name, r, c: matrix(key(name), (r, c), dtype, quantized)
    q_p, k_p, v_p = (make(name, width, hidden) for name in ("q", "k", "v"))
    f_a, g_a = make("f_a", rank, hidden), make("g_a", rank, hidden)
    f_b, g_b = make("f_b", width, rank), make("g_b", width, rank)
    b_p, o_p = make("b", heads, hidden), make("o", hidden, width)
    conv = mx.random.normal((taps, 3 * width)) * 0.6
    scale = mx.exp(mx.random.normal((heads,)) * 0.5)
    bias = mx.random.normal((width,))
    norm = mx.random.uniform(0.5, 1.5, (dim,))
    x = mx.random.normal((rows, hidden)).astype(dtype)
    window = mx.random.normal((taps - 1, 3 * width)).astype(dtype)
    state = mx.random.normal((1, heads, dim, dim)) * 0.1
    out |= {
        key("conv"): conv,
        key("decay"): scale,
        key("bias"): bias,
        key("norm"): norm,
        key("x"): x,
        key("state"): state[0],
    }
    if taps > 1:
        out[key("window")] = window
    outs, states = [], []
    for r in range(rows):
        row = x[r : r + 1]
        window = mx.concatenate([window, mx.concatenate([p(row) for p in (q_p, k_p, v_p)], axis=1)])
        acc = window[0:1].astype(F32) * conv[0]
        for tap in range(1, taps):
            acc = acc + window[tap : tap + 1].astype(F32) * conv[tap]
        window = window[1:]
        mixed = (acc * mx.sigmoid(acc)).astype(dtype)
        q, k, v = (mixed[:, i * width : (i + 1) * width].reshape(1, 1, heads, dim) for i in range(3))
        q = (unit(q.astype(F32)) * dim**-0.5).astype(dtype)
        k = unit(k.astype(F32)).astype(dtype)
        decays = f_b(f_a(row)).astype(F32).reshape(heads, dim) + bias.reshape(heads, dim)
        g = mx.exp(BOUND * mx.sigmoid(scale[:, None] * decays)).reshape(1, 1, heads, dim)
        beta = mx.sigmoid(b_p(row).astype(F32)).astype(dtype).reshape(1, 1, heads)
        y, state = gated_delta_kernel(q, k, v, g, beta, state)
        wide = y.reshape(heads, dim).astype(F32)
        mean = square_sum(wide) / dim
        wide = norm * (wide * mx.rsqrt(mean + EPS))
        gate = mx.sigmoid(g_b(g_a(row)).astype(F32)).reshape(heads, dim)
        outs.append(o_p((wide * gate).astype(dtype).reshape(1, width)))
        states.append(state[0])
    out |= {key("out"): mx.concatenate(outs), key("next_state"): state[0]}
    if taps > 1:
        out[key("next_window")] = mx.contiguous(window)
    out[key("states")] = mx.stack(states)

build = subprocess.check_output(["sw_vers", "-buildVersion"], text=True).strip()
mx.eval(*out.values())
mx.save_safetensors(
    str(Path(__file__).with_name("mlx_ssm.safetensors")),
    {name: mx.contiguous(tensor) for name, tensor in out.items()},
    metadata={
        "mlx": mx.__version__,
        "gpu": mx.device_info()["architecture"],
        "macos": f"{platform.mac_ver()[0]} ({build})",
        "kernels": "MLX's metallib, compiled ahead of time",
    },
)
