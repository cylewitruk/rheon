"""Generates mlx_affine.safetensors with MLX (made with 0.32.4) on the GPU: python generate_affine.py

One matrix per case, named `rows x cols . bits . group . type`, with:

- `x`, rows of inputs, and `y`, rows of outputs;
- `stored` and `back_stored`: the products of each row alone, put together;
- `rounded` and `back_rounded`, for bf16: the products of all rows at once, with as many rows as MLX needs to round its
  weights on the GPU this was made on.
"""

import platform
import subprocess
from pathlib import Path

import mlx.core as mx

mx.set_default_device(mx.gpu)
mx.random.seed(37)
out = {}

BF16, F32 = mx.bfloat16, mx.float32
CASES = [
    # qmv_quad, with outputs on and off its block of 64; one part.
    (8, 64, 4, 64, BF16, 14),
    (70, 64, 2, 32, BF16, 14),
    (64, 128, 8, 64, BF16, 14),
    (67, 128, 1, 128, BF16, 14),
    # qmv_fast, with whole and partial blocks of outputs, at each block of inputs.
    (24, 512, 4, 64, BF16, 14),
    (21, 512, 4, 128, BF16, 40),
    (10, 256, 8, 32, BF16, 14),
    (16, 512, 2, 64, BF16, 33),
    (9, 2048, 1, 64, BF16, 14),
    # qmv, with fewer outputs than a block too.
    (30, 192, 4, 64, BF16, 14),
    (5, 320, 4, 64, BF16, 14),
    (33, 96, 8, 32, BF16, 14),
    (17, 384, 2, 128, BF16, 14),
    (3, 64, 1, 32, BF16, 14),
    (12, 1024, 1, 64, BF16, 14),
    # f32 scales and activations.
    (24, 512, 4, 64, F32, 3),
    (70, 128, 8, 64, F32, 3),
    (30, 192, 2, 64, F32, 3),
    # Widths whose values cross bytes, after the others: never qmv_quad; qmv_fast at inputs of 512, or 256 at 6 bits.
    (24, 512, 3, 64, BF16, 14),
    (21, 512, 5, 128, BF16, 14),
    (10, 256, 6, 32, BF16, 14),
    (16, 1024, 3, 32, BF16, 33),
    (9, 512, 6, 64, BF16, 40),
    (30, 192, 3, 64, BF16, 14),
    (5, 320, 5, 64, BF16, 14),
    (33, 96, 6, 32, BF16, 14),
    (17, 384, 5, 128, BF16, 14),
    (8, 128, 3, 128, BF16, 14),
    (70, 64, 6, 64, BF16, 14),
    (24, 512, 3, 64, F32, 3),
    (70, 128, 6, 64, F32, 3),
    (30, 192, 5, 64, F32, 3),
    (8, 128, 5, 128, BF16, 14),
    (20, 128, 3, 32, F32, 3),
    (12, 512, 5, 64, F32, 3),
    (9, 256, 6, 32, F32, 3),
]

for rows, cols, bits, group, dtype, count in CASES:
    name = f"{rows}x{cols}.{bits}.{group}.{'bf16' if dtype == BF16 else 'f32'}"
    weight, scales, biases = mx.quantize(
        mx.random.normal((rows, cols)), group_size=group, bits=bits
    )
    matrix = (weight, scales.astype(dtype), biases.astype(dtype))
    out |= {
        f"{name}.{part}": t for part, t in zip(("weight", "scales", "biases"), matrix)
    }
    x = mx.random.normal((count, cols)).astype(dtype)
    y = mx.random.normal((5, rows)).astype(dtype)

    def product(rows, transpose):
        return mx.quantized_matmul(
            rows, *matrix, transpose=transpose, group_size=group, bits=bits
        )

    def alone(rows, transpose):
        return mx.concatenate(
            [product(rows[i : i + 1], transpose) for i in range(rows.shape[0])]
        )

    out |= {
        f"{name}.x": x,
        f"{name}.y": y,
        f"{name}.stored": alone(x, True),
        f"{name}.back_stored": alone(y, False),
    }
    if dtype == BF16:
        out |= {
            f"{name}.rounded": product(x, True),
            f"{name}.back_rounded": product(y, False),
        }

build = subprocess.check_output(["sw_vers", "-buildVersion"], text=True).strip()
mx.eval(*out.values())
mx.save_safetensors(
    str(Path(__file__).with_name("mlx_affine.safetensors")),
    out,
    metadata={
        "mlx": mx.__version__,
        "gpu": mx.device_info()["architecture"],
        "macos": f"{platform.mac_ver()[0]} ({build})",
        # rheon's own side: the settings in `src/kernels.rs` and the selection in `src/affine.rs`.
        "kernels": "MLX's metallib, compiled ahead of time",
    },
)
