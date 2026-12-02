"""Generates mlx_affine_gpu_many.safetensors with MLX (made with 0.32.4) on the GPU: python generate_gpu_many.py

All in groups of 64, with bf16 scales and activations.

- `back.*`: rows times a matrix in the transposed direction, 3 rows and 4 of the same ones, at 4 and 8 bits.
- `heads.*`: a matrix per head. 4 rows a head transposed, and 13 forward, where MLX starts to round the weights.
- `gather.*`: 32 picks of 4 stacked matrices, one row a pick, with the picks declared sorted, and not.
"""

from pathlib import Path

import mlx.core as mx

mx.set_default_device(mx.gpu)
mx.random.seed(29)
out = {}


def quantize(name, shape, bits):
    weight, scales, biases = mx.quantize(
        mx.random.normal(shape), group_size=64, bits=bits
    )
    matrix = (weight, scales.astype(mx.bfloat16), biases.astype(mx.bfloat16))
    out.update(
        {f"{name}.{part}": t for part, t in zip(("weight", "scales", "biases"), matrix)}
    )
    return matrix


def rows(*shape):
    return mx.random.normal(shape).astype(mx.bfloat16)


def multiply(x, matrix, transpose, bits):
    return mx.quantized_matmul(
        x, *matrix, transpose=transpose, group_size=64, bits=bits
    )


for bits in (4, 8):
    name = f"back.{bits}"
    matrix = quantize(name, (32, 128), bits)
    x = rows(4, 32)
    out |= {
        f"{name}.x": x,
        f"{name}.three": multiply(x[:3], matrix, False, bits),
        f"{name}.four": multiply(x, matrix, False, bits),
    }

heads = quantize("heads", (3, 24, 128), 4)
x, y = rows(3, 4, 24), rows(3, 13, 128)
out |= {
    "heads.x": x,
    "heads.back": multiply(x, heads, False, 4),
    "heads.y": y,
    "heads.forward": multiply(y, heads, True, 4),
}

stack = quantize("gather", (4, 16, 128), 4)
x = rows(32, 1, 128)
picks = mx.arange(32, dtype=mx.uint32) // 8
out |= {"gather.x": x[:, 0]}
for name, in_order in (("sorted", True), ("unsorted", False)):
    out[f"gather.{name}"] = mx.gather_qmm(
        x,
        *stack,
        rhs_indices=picks,
        transpose=True,
        group_size=64,
        bits=4,
        sorted_indices=in_order,
    )[:, 0]

mx.eval(*out.values())
mx.save_safetensors(
    str(Path(__file__).with_name("mlx_affine_gpu_many.safetensors")),
    out,
    metadata={"mlx": mx.__version__},
)
