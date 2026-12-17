"""Generates mlx_attn.safetensors with MLX (made with 0.32.4) on the GPU: python generate_attn.py

Large tensors repeat a table of 251 values: value (i, j) is entry (7 i + 13 j) mod 251.

- `product.<rows>.<inputs>.<outputs>.<by>.<type>`: tables `x` and `w`, and `out`. `by` says what the matrix is stored by.
- `softmax.<rows>.<width>.<type>`: table `x`, and `out`.
- `norm.<width>.<type>`: `x`, `weight`, `bias`, and `out`.
- `pool.<type>`: `keys`, `gates`, `offsets`, and `out`.
- `heads.<heads>.<type>`: `scores` of heads and blocks, `weights`, and their `sum`.
- `order.<blocks>.<keep>`: `scores` and the `ids` of the best blocks.
- `once.<heads>.<latent>.<keys>.<type>`: tables `q` and `keys`, and `out`.
- `<layer>.*`: a layer's weights, its rows `x`, outputs `out`, and caches, one row at a time; of the layers with an index only, as the
  others' draws are kept for the layers after them.
"""

import os
import platform
import subprocess
from pathlib import Path

# MLX's vector attention at width 512 for any number of keys, for up to 32 heads.
os.environ["MLX_SDPA_D512_MIN_KL"] = "0"

import mlx.core as mx
import numpy as np

mx.set_default_device(mx.gpu)
mx.random.seed(53)
out = {}
BF16, F32 = mx.bfloat16, mx.float32
TYPES = {"bf16": BF16, "f32": F32}


def normal(shape, dtype):
    return mx.random.normal(shape).astype(dtype)


def pattern(key, shape, dtype, scale=1.0):
    table = normal((251,), dtype) * scale
    out[key] = table
    at = mx.arange(shape[0])[:, None] * 7 + mx.arange(shape[1])[None] * 13
    return table[at % 251]


# Rows, inputs, outputs, what the matrix is stored by. In bf16 MLX has another kernel for 2 to 15 rows by outputs.
PRODUCTS = [
    (64, 512, 40, "outputs"),
    (64, 512, 300, "outputs"),
    (64, 512, 700, "outputs"),
    (64, 600, 512, "inputs"),
    (64, 100, 512, "inputs"),
    (64, 48, 128, "inputs"),
    (20, 37, 90, "outputs"),
    (16, 135, 50, "inputs"),
    (3, 64, 65, "outputs"),
    (1, 512, 50, "outputs"),
    (1, 50, 512, "inputs"),
    (20, 64, 1, "outputs"),
    (32, 128, 516, "outputs"),
]
for rows, inputs, outputs, by in PRODUCTS:
    for name, dtype in TYPES.items():
        if dtype == BF16 and 1 < rows < 16:
            continue
        key = f"product.{rows}.{inputs}.{outputs}.{by}.{name}"
        x = pattern(f"{key}.x", (rows, inputs), dtype)
        if by == "outputs":
            product = x @ pattern(f"{key}.w", (outputs, inputs), dtype).T
        else:
            product = x @ pattern(f"{key}.w", (inputs, outputs), dtype)
        out[f"{key}.out"] = product

for rows, width in [(3, 1), (2, 5), (4, 128), (2, 129), (2, 700), (1, 4095), (1, 4096), (1, 4097), (1, 6000)]:
    for name, dtype in TYPES.items():
        key = f"softmax.{rows}.{width}.{name}"
        x = pattern(f"{key}.x", (rows, width), dtype, 3.0)
        out[f"{key}.out"] = mx.softmax(x, axis=-1, precise=True)

for width in (1, 5, 8, 128, 300, 6656):
    for name, dtype in TYPES.items():
        key = f"norm.{width}.{name}"
        x, weight, bias = normal((2, width), dtype), normal((width,), F32), normal((width,), F32)
        wide = mx.fast.layer_norm(x.astype(F32), weight, bias, 1e-6)
        out |= {f"{key}.x": x, f"{key}.weight": weight, f"{key}.bias": bias, f"{key}.out": wide.astype(dtype)}


def pooled(keys, gates, offsets, block, dtype):
    blocks = keys.shape[0] // block
    k = keys[: blocks * block].reshape(blocks, block, -1).astype(F32)
    logit = gates[: blocks * block].reshape(blocks, block, -1).astype(F32) + offsets[None]
    top = logit[:, 0]
    for j in range(1, block):
        top = mx.maximum(top, logit[:, j])
    e = [mx.exp(logit[:, j] - top) for j in range(block)]
    total = e[0]
    for j in range(1, block):
        total = total + e[j]
    result = (e[0] / total) * k[:, 0]
    for j in range(1, block):
        result = result + (e[j] / total) * k[:, j]
    return result.astype(dtype)


for name, dtype in TYPES.items():
    keys, gates, offsets = normal((20, 24), dtype), normal((20, 24), dtype) * 3, normal((4, 24), F32)
    out |= {f"pool.{name}.keys": keys, f"pool.{name}.gates": gates, f"pool.{name}.offsets": offsets}
    out[f"pool.{name}.out"] = pooled(keys, gates, offsets, 4, dtype)


def head_sum(scores, weights):
    terms = weights[None, :, None] * mx.maximum(scores[None], mx.array(0, scores.dtype))
    return mx.sum(terms, axis=1)[0]


for heads in (1, 7, 8, 9, 31, 32, 33, 64):
    for name, dtype in TYPES.items():
        key = f"heads.{heads}.{name}"
        scores = (mx.random.normal((heads, 60)) * mx.exp(mx.random.normal((heads, 60)) * 3)).astype(dtype)
        weights = normal((heads,), dtype)
        scores[0, 7] = float("nan")
        out |= {f"{key}.scores": scores, f"{key}.weights": weights, f"{key}.sum": head_sum(scores, weights)}

for blocks, keep in [(1, 1), (7, 3), (1023, 40), (1024, 1024), (1025, 1025), (2048, 1), (3100, 1500), (5000, 512)]:
    values = np.random.RandomState(blocks).randint(0, 400, blocks).astype(np.float32) - 100
    if blocks > 6:
        values[:: max(1, blocks // 50)] = 0.0
        values[1 :: max(1, blocks // 50)] = -0.0
        values[blocks // 2] = np.nan
        values[blocks // 3] = np.inf
        values[blocks // 5] = -np.inf
        values[blocks - 1] = np.nan
    if blocks == 5000:
        # Better than all, where a list that is too long reads what isn't in it.
        values[0] = 1000.0
    scores = mx.array(values).astype(BF16)
    ids = mx.argpartition(-scores, kth=keep - 1)[:keep]
    out |= {f"order.{blocks}.{keep}.scores": scores, f"order.{blocks}.{keep}.ids": ids.astype(mx.uint32)}

for heads, latent, keys in [(1, 64, 1), (4, 64, 5), (4, 96, 33), (8, 128, 700), (2, 128, 1023), (3, 256, 100), (4, 512, 40), (4, 512, 700)]:
    for name, dtype in TYPES.items():
        key = f"once.{heads}.{latent}.{keys}.{name}"
        q = pattern(f"{key}.q", (heads, latent), dtype, 2.0)
        held = pattern(f"{key}.keys", (keys, latent), dtype)
        got = mx.fast.scaled_dot_product_attention(
            q[None, :, None], held[None, None], held[None, None], scale=latent**-0.5
        )
        out[f"{key}.out"] = got[0, :, 0]


def grouped(queries, pool):
    """Several rows' scores as one product, which must equal each row's own."""
    together = queries @ pool.T
    alone = mx.concatenate([queries[i : i + 1] @ pool.T for i in range(queries.shape[0])])
    assert bool((together == alone).all())


# Rows that share a pool, near ties included: as one product and each alone.
for blocks in (129, 600):
    queries, pool = normal((5, 32, 128), BF16), normal((blocks, 128), BF16)
    pool = mx.concatenate([pool[:-1], pool[:1] + 2**-8])
    grouped(queries, pool)


# Two rows of one pool, scored together, whose last picks of four are near-ties for different blocks.
queries, weights = normal((2, 32, 128), BF16), normal((2, 32), BF16)
for seed in range(400):
    mx.random.seed(seed)
    pool = normal((600, 128), BF16)
    scores = mx.stack([head_sum(s, w) for s, w in zip(queries @ pool.T, weights)])
    ids = mx.argpartition(-scores, kth=3, axis=-1)[:, :4]
    ranked = np.sort(np.array(scores.astype(F32)), axis=1)[:, ::-1]
    gaps = (ranked[:, 3] - ranked[:, 4]) / ranked[:, 3]
    if (gaps < 2**-6).all() and (gaps > 0).all():
        break
else:
    raise AssertionError("no near-ties")
out |= {"picks.queries": queries, "picks.weights": weights, "picks.pool": pool, "picks.ids": ids.astype(mx.uint32)}


def matrix(key, shape, dtype, quantized):
    values = mx.random.normal(shape) * (1.2 / shape[1] ** 0.5)
    if not quantized:
        values = values.astype(dtype)
        out[f"{key}.weight"] = values
        return lambda x: x @ values.T, lambda x: x @ values
    weight, scales, biases = mx.quantize(values, group_size=64, bits=4)
    scales, biases = scales.astype(BF16), biases.astype(BF16)
    out.update({f"{key}.weight": weight, f"{key}.scales": scales, f"{key}.biases": biases})

    def product(x, transpose):
        return mx.quantized_matmul(
            x, weight, scales, biases, transpose=transpose, group_size=64, bits=4
        ).astype(x.dtype)

    return lambda x: product(x, True), lambda x: product(x, False)


EPS = 1e-5
# Hidden width, heads, widths of a query, a value, a latent, the low-rank query, rows, type, whether quantized, and the index:
# heads, dim, topk, block, tail. MLX attends in one step at 128, and in stages at 100.
LAYERS = {
    "dense_staged": (24, 16, 5, 4, 100, 9, 7, BF16, False, None),
    "dense_wide": (24, 16, 5, 4, 100, 9, 5, F32, False, None),
    "dense_once": (24, 4, 6, 5, 128, 9, 6, F32, False, None),
    "sparse_once": (32, 4, 6, 5, 128, 9, 23, BF16, False, (32, 16, 8, 4, True)),
    "sparse_staged": (32, 16, 6, 5, 100, 9, 15, F32, False, (9, 12, 6, 2, False)),
    "quantized": (128, 4, 64, 64, 128, 64, 13, BF16, True, (32, 16, 8, 4, True)),
    # More blocks than an index key is wide, at the latent width of a wide model, with a quantized gate.
    "blocks": (128, 4, 6, 5, 512, 9, 25, BF16, False, (32, 8, 8, 2, True)),
}
# Layers without an index: drawn, so that the others' draws stay the same, but not saved, as no test reads them.
UNSAVED = {layer for layer, settings in LAYERS.items() if settings[-1] is None}
for layer, (hidden, heads, query, value, latent, rank, rows, dtype, quant, index) in LAYERS.items():
    key = lambda name: f"{layer}.{name}"
    make = lambda name, r, c, q=quant: matrix(key(name), (r, c), dtype, q)

    def weight_of(name, width):
        values = (mx.random.uniform(0.5, 1.5, (width,))).astype(dtype)
        out[key(name)] = values.astype(F32)
        return values

    q_a, _ = make("q_a", rank, hidden)
    q_b, _ = make("q_b", heads * query, rank)
    kv_a, _ = make("kv_a", latent, hidden)
    o_p, _ = make("o", hidden, heads * value)
    to_keys = [make(f"keys.{h}", query, latent)[1] for h in range(heads)]
    to_values = [make(f"values.{h}", value, latent)[0] for h in range(heads)]
    q_norm, kv_norm = weight_of("q_norm", rank), weight_of("kv_norm", latent)
    x = normal((rows, hidden), dtype)
    out[key("x")] = x
    if index:
        i_heads, dim, topk, block, tail = index
        i_query, _ = make("query", i_heads * dim, rank)
        i_key, _ = make("key", dim, hidden)
        i_weight, _ = make("weight", i_heads, hidden)
        if layer == "blocks":
            gate, _ = make("gate", dim, hidden, True)
        else:
            values = (mx.random.normal((dim, hidden)) * 0.2).astype(dtype)
            out[key("gate.weight")] = values
            by_inputs = mx.contiguous(values.T)
            gate = lambda x: x @ by_inputs
        key_norm, key_bias = mx.random.uniform(0.5, 1.5, (dim,)), normal((dim,), F32)
        offsets = normal((block, dim), F32)
        out |= {key("key_norm"): key_norm, key("key_bias"): key_bias, key("offsets"): offsets}
    latents, index_keys, gates, outs, choices = [], [], [], [], []
    for r in range(rows):
        row, n = x[r : r + 1], r + 1
        low = mx.fast.rms_norm(q_a(row), q_norm, EPS)
        q = q_b(low).reshape(heads, 1, query)
        ql = mx.stack([to_keys[h](q[h]) for h in range(heads)])
        latents.append(mx.fast.rms_norm(kv_a(row), kv_norm, EPS))
        held = mx.concatenate(latents)
        if index:
            projected = i_key(row).astype(F32)
            index_keys.append(mx.fast.layer_norm(projected, key_norm, key_bias, 1e-6).astype(dtype))
            gates.append(gate(row))
            if n >= block:
                pool = pooled(mx.concatenate(index_keys), mx.concatenate(gates), offsets, block, dtype)
            if n > topk:
                iq = i_query(low).reshape(1, i_heads, dim)
                scale = (i_heads**-0.5) * (dim**-0.5)
                iw = (i_weight(row) * scale).astype(dtype)
                scores = head_sum((iq @ pool.T)[0], iw[0])
                best = mx.argpartition(-scores, kth=topk // block - 1)[: topk // block]
                ids = (best[:, None] * block + mx.arange(block)[None]).reshape(-1)
                if tail and n % block:
                    ids = mx.concatenate([ids, mx.arange(n - n % block, n)])
                held = mx.take(held, ids, axis=0)
        attended = mx.fast.scaled_dot_product_attention(
            ql[None], held[None, None], held[None, None], scale=query**-0.5
        )[0]
        parts = [to_values[h](attended[h]) for h in range(heads)]
        outs.append(o_p(mx.concatenate(parts, axis=1)))
    out |= {key("out"): mx.concatenate(outs), key("latents"): mx.concatenate(latents)}
    if index:
        out |= {key("index_keys"): mx.concatenate(index_keys), key("gates"): mx.concatenate(gates)}
        out[key("pooled")] = pool

build = subprocess.check_output(["sw_vers", "-buildVersion"], text=True).strip()
mx.eval(*out.values())
mx.save_safetensors(
    str(Path(__file__).with_name("mlx_attn.safetensors")),
    {name: mx.contiguous(tensor) for name, tensor in out.items() if name.split(".")[0] not in UNSAVED},
    metadata={
        "mlx": mx.__version__,
        "gpu": mx.device_info()["architecture"],
        "macos": f"{platform.mac_ver()[0]} ({build})",
        "kernels": "MLX's metallib, compiled ahead of time",
    },
)
