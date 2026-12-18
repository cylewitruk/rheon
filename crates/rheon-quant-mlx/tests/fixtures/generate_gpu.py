"""Generates mlx_affine_gpu.safetensors with MLX (made with 0.32.4) on the GPU: python generate_gpu.py

- `tie.*`: bf16 embeddings at and next to the halfway points between two bf16 values. Every group holds one quantized
  value, so each scale and bias pair gives one element, repeated.
- One rectangular 4-bit matrix per size, with bf16 scales: its product with one bf16 row, and with one f32 row, in both
  directions, and with 32 bf16 rows at once.
- The same at 3, 5 and 6 bits, named `bits.size`, after them.
"""

from pathlib import Path

import mlx.core as mx

mx.set_default_device(mx.gpu)
mx.random.seed(13)
out = {}

# Scale, quantized value, bias. `1 + k/128` has an odd last bit in bf16 for odd `k`, so three of them end halfway between
# two bf16 values, whose neighbours are even above (k = 1) or below (k = 3).
TINY = 2.0**-25
ties = [
    (1 + k / 128, 3, sign * bias)
    for k in (1, 3, 5, 7, 9, 11)
    for bias in (0.0, TINY, 2.0**-12, 2.0**-20)
    for sign in (1, -1)
]
scales = mx.array([t[0] for t in ties], dtype=mx.float32)[:, None].astype(mx.bfloat16)
biases = mx.array([t[2] for t in ties], dtype=mx.float32)[:, None].astype(mx.bfloat16)
weight = mx.full((len(ties), 32 * 4 // 32), 0x33333333, dtype=mx.uint32)
out |= {
    "tie.weight": weight,
    "tie.scales": scales,
    "tie.biases": biases,
    "tie.embedding": mx.dequantize(weight, scales, biases, group_size=32, bits=4),
}

SIZES = [(8, 64), (8, 128), (24, 512), (64, 512)]
WIDTHS = [(bits, rows, cols) for bits in (3, 5, 6) for rows, cols in [(8, 128), (24, 512)]]
for bits, rows, cols in [(4, *size) for size in SIZES] + WIDTHS:
    name = f"{rows}x{cols}" if bits == 4 else f"{bits}.{rows}x{cols}"
    weight, scales, biases = mx.quantize(
        mx.random.normal((rows, cols)), group_size=64, bits=bits
    )
    scales, biases = scales.astype(mx.bfloat16), biases.astype(mx.bfloat16)
    matrix = (weight, scales, biases)
    x = mx.random.normal((32, cols)).astype(mx.bfloat16)
    y = mx.random.normal((1, rows)).astype(mx.bfloat16)
    wide = (scales.astype(mx.float32), biases.astype(mx.float32))
    out |= {
        f"{name}.weight": weight,
        f"{name}.scales": scales,
        f"{name}.biases": biases,
        f"{name}.x": x,
        f"{name}.y": y,
        f"{name}.one": mx.quantized_matmul(
            x[:1], *matrix, transpose=True, group_size=64, bits=bits
        ),
        f"{name}.one_f32": mx.quantized_matmul(
            x[:1].astype(mx.float32),
            weight,
            *wide,
            transpose=True,
            group_size=64,
            bits=bits,
        ),
        f"{name}.many": mx.quantized_matmul(
            x, *matrix, transpose=True, group_size=64, bits=bits
        ),
        f"{name}.back": mx.quantized_matmul(
            y, *matrix, transpose=False, group_size=64, bits=bits
        ),
        f"{name}.back_f32": mx.quantized_matmul(
            y.astype(mx.float32),
            weight,
            *wide,
            transpose=False,
            group_size=64,
            bits=bits,
        ),
    }
mx.eval(*out.values())
mx.save_safetensors(
    str(Path(__file__).with_name("mlx_affine_gpu.safetensors")),
    out,
    metadata={"mlx": mx.__version__},
)
