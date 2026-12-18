"""Generates mlx_base.safetensors with MLX (made with 0.32.4) on the GPU: python generate_base.py

- `dense.<outputs>x<inputs>.<type>`: a matrix, 3 rows of inputs `x` and outputs `y`, and the products of each row alone, put
  together, in both directions. `x · Wᵀ` is what MLX computes for `x @ W.T` with `W` stored by rows of outputs.
- `embed.<bits>.<group>.<scales' type>`: a quantized matrix of 24 rows, and tokens with their embeddings in both types; 3, 5 and
  6 bits last, after every other draw.
  `tie.*`: embeddings at and next to the halfway points between two bf16 values.
- `sum.<type>`: two tensors and their sum, with bf16 values whose sum is halfway, or far apart in size.
- `norm.<width>.<type>`: 2 rows, a weight, and their norm. `weight` is f32; the bf16 rows' is the widened bf16 one MLX used.
  `staged.<width>`: bf16 rows with f32 weights that bf16 can't hold: MLX's norm without weights, in bf16, then the product in
  f32, rounded.
"""

import platform
import subprocess
from pathlib import Path

import mlx.core as mx

mx.set_default_device(mx.gpu)
mx.random.seed(41)
out = {}
BF16, F32 = mx.bfloat16, mx.float32
TYPES = {"bf16": BF16, "f32": F32}


def normal(shape, dtype):
    return mx.random.normal(shape).astype(dtype)


def alone(rows, f):
    return mx.concatenate([f(rows[i : i + 1]) for i in range(rows.shape[0])])


# Outputs and inputs: at, and next to, each choice of blocks, in either direction, and with tiles that overlap.
DENSE = [
    (3, 64), (4, 64), (5, 64), (33, 64), (40, 63), (7, 65), (64, 65),
    (4, 63), (4, 65), (5, 79), (5, 80), (5, 81), (2, 40), (3, 100), (8, 127), (8, 128),
    (5, 300), (130, 5),
]  # fmt: skip
LARGE = [
    (511, 70), (512, 70), (2047, 70), (2048, 70), (70, 511), (70, 512), (70, 2047), (70, 2048),
    (4095, 128), (4096, 128), (8191, 2048), (8192, 2048),
]  # fmt: skip


def dense(outputs, inputs, name, dtype, store=True):
    weight = normal((outputs, inputs), dtype)
    x, y = normal((3, inputs), dtype), normal((3, outputs), dtype)
    key = f"dense.{outputs}x{inputs}.{name}"
    out[f"{key}.weight"] = weight
    out[f"{key}.x"], out[f"{key}.y"] = x, y
    out[f"{key}.forward"] = alone(x, lambda row: row @ weight.T)
    out[f"{key}.back"] = alone(y, lambda row: row @ weight)


for outputs, inputs in DENSE:
    dense(outputs, inputs, "bf16", BF16)
for outputs, inputs in [(5, 64), (5, 300), (64, 65), (33, 64)]:
    dense(outputs, inputs, "f32", F32)

# Large matrices repeat a smaller table, and aren't stored: the test builds them the same way.
for outputs, inputs in LARGE:
    table = normal((256,), BF16)
    weight = table[
        (mx.arange(outputs)[:, None] * 7 + mx.arange(inputs)[None] * 13) % 256
    ]
    x, y = normal((2, inputs), BF16), normal((2, outputs), BF16)
    key = f"large.{outputs}x{inputs}"
    out |= {
        f"{key}.table": table,
        f"{key}.x": x,
        f"{key}.y": y,
        f"{key}.forward": alone(x, lambda row: row @ weight.T),
        f"{key}.back": alone(y, lambda row: row @ weight),
    }

def embeddings(widths):
    for bits in widths:
        for group in (32, 64, 128):
            for name, dtype in TYPES.items():
                key = f"embed.{bits}.{group}.{name}"
                weight, scales, biases = mx.quantize(
                    mx.random.normal((24, 128)), group_size=group, bits=bits
                )
                scales, biases = scales.astype(dtype), biases.astype(dtype)
                tokens = mx.array([23, 0, 5, 5, 17], dtype=mx.uint32)
                rows = mx.dequantize(
                    weight[tokens],
                    scales[tokens],
                    biases[tokens],
                    group_size=group,
                    bits=bits,
                )
                out.update({
                    f"{key}.weight": weight,
                    f"{key}.scales": scales,
                    f"{key}.biases": biases,
                    f"{key}.tokens": tokens,
                    f"{key}.bf16": rows.astype(BF16),
                    f"{key}.f32": rows.astype(F32),
                })


embeddings((1, 2, 4, 8))

TINY = 2.0**-25
ties = [
    (1 + k / 128, 3, sign * bias)
    for k in (1, 3, 5, 7, 9, 11)
    for bias in (0.0, TINY, 2.0**-12, 2.0**-20)
    for sign in (1, -1)
]
for name, dtype in TYPES.items():
    key = f"tie.{name}"
    scales = mx.array([t[0] for t in ties], dtype=F32)[:, None].astype(dtype)
    biases = mx.array([t[2] for t in ties], dtype=F32)[:, None].astype(dtype)
    weight = mx.full((len(ties), 4), 0x33333333, dtype=mx.uint32)
    rows = mx.dequantize(weight, scales, biases, group_size=32, bits=4)
    out |= {
        f"{key}.weight": weight,
        f"{key}.scales": scales,
        f"{key}.biases": biases,
        f"{key}.bf16": rows.astype(BF16),
        f"{key}.f32": rows.astype(F32),
    }

for name, dtype in TYPES.items():
    a, b = normal((200,), F32), normal((200,), F32)
    # Halfway between two bf16 values, next to that, and values whose exact sum needs more bits than f32 has.
    edge = [
        (1.0, 2.0**-8), (1.0078125, 2.0**-8), (1.0, 2.0**-8 + 2.0**-15), (1.0, 2.0**-30),
        (1.0078125, 2.0**-8 + 2.0**-15), (1.0, -(2.0**-9)), (1.0078125, -(2.0**-30)), (2.0**20, 1.0),
        (1.0078125, 2.0**-8 - 2.0**-16), (1.0078125, 2.0**-40),
    ]  # fmt: skip
    a = mx.concatenate([a, mx.array([e[0] for e in edge])]).astype(dtype)
    b = mx.concatenate([b, mx.array([e[1] for e in edge])]).astype(dtype)
    out |= {f"sum.{name}.a": a, f"sum.{name}.b": b, f"sum.{name}.sum": a + b}

EPS = 1e-5
WIDTHS = [1, 3, 4, 5, 127, 128, 129, 130, 512, 1000, 4095, 4096, 4097, 4100, 8192, 9000]
for width in WIDTHS:
    for name, dtype in TYPES.items():
        if dtype == F32 and width > 4100:
            continue
        key = f"norm.{width}.{name}"
        x, weight = normal((2, width), dtype), normal((width,), dtype)
        out |= {
            f"{key}.x": x,
            f"{key}.weight": weight.astype(F32),
            f"{key}.norm": mx.fast.rms_norm(x, weight, EPS),
        }
for width in (5, 128, 1000, 4097):
    key = f"staged.{width}"
    x, weight = normal((3, width), BF16), normal((width,), F32)
    inner = mx.fast.rms_norm(x, None, EPS)
    assert inner.dtype == BF16
    out |= {
        f"{key}.x": x,
        f"{key}.weight": weight,
        f"{key}.norm": (inner.astype(F32) * weight).astype(BF16),
    }

embeddings((3, 5, 6))

build = subprocess.check_output(["sw_vers", "-buildVersion"], text=True).strip()
mx.eval(*out.values())
mx.save_safetensors(
    str(Path(__file__).with_name("mlx_base.safetensors")),
    out,
    metadata={
        "mlx": mx.__version__,
        "gpu": mx.device_info()["architecture"],
        "macos": f"{platform.mac_ver()[0]} ({build})",
        "kernels": "MLX's metallib, compiled ahead of time",
    },
)
