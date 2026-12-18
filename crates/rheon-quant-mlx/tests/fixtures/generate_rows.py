"""Generates mlx_affine_rows.safetensors with MLX (made with 0.32.4): python generate_rows.py

One rectangular matrix per case (bits, group size, type of the scales), and what MLX computes from it: its product with
a row in both directions, on the CPU with everything in f32, and its rows as embeddings, on the GPU in the scales' own
type, or in f32 if that is f16. The bf16 copy of the embeddings is rounded on the CPU. `codes` are the packed values
themselves: the matrix dequantized with a scale of 1 and a bias of 0.
"""

from pathlib import Path

import mlx.core as mx

mx.set_default_device(mx.cpu)
mx.random.seed(11)
ROWS, COLS = 5, 128
out = {}
for bits, group, kind in [
    (4, 64, mx.bfloat16),
    (4, 64, mx.float16),
    (4, 64, mx.float32),
    (8, 32, mx.bfloat16),
    (2, 128, mx.bfloat16),
    # Widths whose values may cross a byte and a word.
    (3, 32, mx.bfloat16),
    (3, 64, mx.float16),
    (3, 128, mx.float32),
    (5, 32, mx.float32),
    (5, 64, mx.bfloat16),
    (5, 128, mx.bfloat16),
    (6, 32, mx.bfloat16),
    (6, 64, mx.float32),
    (6, 128, mx.float16),
]:
    name = f"{bits}.{group}.{str(kind).rpartition('.')[2]}"
    weight, scales, biases = mx.quantize(
        mx.random.normal((ROWS, COLS)), group_size=group, bits=bits
    )
    scales, biases = scales.astype(kind), biases.astype(kind)
    wide = (scales.astype(mx.float32), biases.astype(mx.float32))
    x, y = mx.random.normal((1, COLS)), mx.random.normal((1, ROWS))
    # As the families do: f16 scales are widened first, other types are used as they are.
    stored = wide if kind == mx.float16 else (scales, biases)
    embedding = mx.dequantize(
        weight, *stored, group_size=group, bits=bits, stream=mx.gpu
    )
    out |= {
        f"{name}.weight": weight,
        f"{name}.scales": scales,
        f"{name}.biases": biases,
        f"{name}.x": x[0],
        f"{name}.y": y[0],
        f"{name}.product": mx.quantized_matmul(
            x, weight, *wide, transpose=True, group_size=group, bits=bits
        )[0],
        f"{name}.transposed": mx.quantized_matmul(
            y, weight, *wide, transpose=False, group_size=group, bits=bits
        )[0],
        f"{name}.embedding": embedding,
    }
    out[f"{name}.embedding_bf16"] = out[f"{name}.embedding"].astype(mx.bfloat16)
    ones = mx.ones(scales.shape, dtype=mx.float32)
    out[f"{name}.codes"] = mx.dequantize(
        weight, ones, mx.zeros_like(ones), group_size=group, bits=bits
    )
mx.save_safetensors(
    str(Path(__file__).with_name("mlx_affine_rows.safetensors")),
    out,
    metadata={"mlx": mx.__version__},
)
