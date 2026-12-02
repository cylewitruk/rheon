"""Generates mlx_affine.safetensors with MLX (made with 0.32.4): python generate.py

Two stacked experts of random 4-bit, group-64 weights with bf16 scales and biases, an input, and what MLX
computes from them on the CPU: each expert's dequantized matrix and matrix-vector product.
"""

from pathlib import Path

import mlx.core as mx

mx.set_default_device(mx.cpu)
mx.random.seed(7)
w = mx.random.normal((2, 4, 128)).astype(mx.bfloat16)
weight, scales, biases = mx.quantize(w, group_size=64, bits=4)
x = mx.random.normal((2, 128, 1)).squeeze(-1)[0]
# Computed with the scales and biases in f32, so rounding the result to bf16 doesn't hide differences.
wide = {"scales": scales.astype(mx.float32), "biases": biases.astype(mx.float32)}
dense = mx.dequantize(weight, wide["scales"], wide["biases"], group_size=64, bits=4)
products = mx.stack(
    [
        mx.quantized_matmul(
            x[None], weight[e], wide["scales"][e], wide["biases"][e], transpose=True, group_size=64, bits=4
        )[0]
        for e in range(2)
    ]
)
mx.save_safetensors(
    str(Path(__file__).with_name("mlx_affine.safetensors")),
    {"weight": weight, "scales": scales, "biases": biases, "x": x, "dense": dense, "products": products},
    metadata={"mlx": mx.__version__},
)
