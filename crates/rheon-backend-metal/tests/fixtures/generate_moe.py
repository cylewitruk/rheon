"""Generates mlx_moe.safetensors with MLX (made with 0.32.4) on the GPU: python generate_moe.py

- `swiglu.<type>.<limit>`: inputs `gate` and `up`, and the activation `out`.
- `ffn.<case>`: a feed-forward layer of rows `x`, with gate and up as one product (`stacked`) and as two (`separate`). Large
  tensors repeat a table of 256 values: value (i, j) is entry (7 i + 13 j) mod 256.
- `experts.<case>`: a stack of experts, rows `x`, and the outputs of picks in any order (`any`, of experts `any_ids`) and of
  picks sorted by expert (`sorted`, of `sorted_ids`), one row of `x` per pick.
- `route.<case>`: a router's weights and rows; the scores of each row alone, its picks and their weights.
- `combine.<type>`: outputs of picks, ids and weights, and their sum as the reference adds it.
"""

import platform
import subprocess
from pathlib import Path

import mlx.core as mx
import numpy as np

mx.set_default_device(mx.gpu)
mx.random.seed(43)
out = {}
BF16, F32 = mx.bfloat16, mx.float32
TYPES = {"bf16": BF16, "f32": F32}


def normal(shape, dtype):
    return mx.random.normal(shape).astype(dtype)


def alone(rows, f):
    return mx.concatenate([f(rows[i : i + 1]) for i in range(rows.shape[0])])


def swiglu(gate, up, limit):
    if limit is not None:
        gate, up = mx.minimum(gate, limit), mx.clip(up, -limit, limit)
    wide = gate.astype(F32)
    return (wide * mx.sigmoid(wide)).astype(gate.dtype) * up


# Values around zero, beyond the limit, and where `exp` overflows.
edges = [0.0, -0.0, 1e-30, -1e-30, 88.0, 89.0, 100.0, -88.0, -89.0, -100.0, 1e4, -1e4]
for name, dtype in TYPES.items():
    for limit in (None, 1.003, 10.0):
        gate = mx.concatenate([mx.array(edges), mx.random.normal((244,)) * 4])
        up = mx.concatenate([mx.random.normal((244,)) * 4, mx.array(edges)])
        gate, up = gate.astype(dtype), up.astype(dtype)
        key = f"swiglu.{name}.{limit}"
        bound = None if limit is None else mx.array(limit, dtype=F32).astype(dtype)
        out |= {f"{key}.gate": gate, f"{key}.up": up}
        out[f"{key}.out"] = swiglu(gate, up, bound)


# Values that aren't numbers, or are infinite, with every other: which outputs are NaN, and the others' bytes.
odd = [float("nan"), float("inf"), -float("inf"), 1.0, -1.0, 0.0, 5.0]
for name, dtype in TYPES.items():
    gate, up = (mx.array(v).astype(dtype) for v in np.meshgrid(np.array(odd, dtype=np.float32), np.array(odd, dtype=np.float32)))
    gate, up = gate.reshape(-1), up.reshape(-1)
    for limit in (None, 3.0, -1.0, float("nan")):
        key = f"odd.{name}.{limit}"
        bound = None if limit is None else mx.array(limit, dtype=dtype)
        out |= {f"{key}.gate": gate, f"{key}.up": up, f"{key}.out": swiglu(gate, up, bound)}


def pattern(table, shape):
    at = mx.arange(shape[0])[:, None] * 7 + mx.arange(shape[1])[None] * 13
    return table[at % 256]


def quantized(key, shape):
    """A 4-bit matrix in groups of 64, made of tables."""
    rows, cols = shape
    words = mx.random.randint(0, 2**31 - 1, (256,)).astype(mx.uint32)
    scales = (mx.random.uniform(0.01, 0.2, (256,))).astype(BF16)
    biases = (mx.random.uniform(-1.5, 0.0, (256,))).astype(BF16)
    out.update({f"{key}.words": words, f"{key}.scales": scales, f"{key}.biases": biases})
    groups = (rows, cols // 64)
    return (
        pattern(words, (rows, cols // 8)),
        pattern(scales, groups),
        pattern(biases, groups),
    )


def dense(key, shape, dtype=BF16):
    table = normal((256,), dtype)
    out[f"{key}.table"] = table
    return pattern(table, shape)


def product(x, matrix, rounded):
    if isinstance(matrix, tuple):
        f = lambda x: mx.quantized_matmul(x, *matrix, transpose=True, group_size=64, bits=4)
        return f(x) if rounded else alone(x, f)
    return alone(x, lambda x: x @ matrix.T)


def stack(gate, up):
    if isinstance(gate, tuple):
        return tuple(mx.concatenate(pair) for pair in zip(gate, up))
    return mx.concatenate([gate, up])


# Hidden and inner width, rows, whether gate and up are quantized, whether down is, and whether weights are rounded. Layers
# without quantized matrices are in f32, where a change in how terms are grouped shows.
FFN = {
    "split": (1024, 256, 100, (True, True), True, True),
    "halves": (512, 48, 14, (True, True), False, True),
    "stored": (512, 64, 3, (True, True), True, False),
    "dense": (300, 10, 12, (False, False), False, False),
    "narrow": (40, 2, 12, (False, False), False, False),
    # A stack isn't grouped in another way here, but four matrices would be, and so would a stacked down.
    "inside": (200, 4, 12, (False, False), False, False),
    "tall": (4, 300, 12, (False, False), False, False),
}
for case, (hidden, inner, rows, (gate_q, up_q), down_q, rounded) in FFN.items():
    key = f"ffn.{case}"
    dtype = BF16 if gate_q else F32

    def make(quant, name, shape):
        name = f"{key}.{name}"
        return quantized(name, shape) if quant else dense(name, shape, dtype)

    gate, up = make(gate_q, "gate", (inner, hidden)), make(up_q, "up", (inner, hidden))
    down = make(down_q, "down", (hidden, inner))
    x = dense(f"{key}.x", (rows, hidden), dtype)
    limit = mx.array(3.0, dtype=dtype)
    both = product(x, stack(gate, up), rounded)
    for name, g, u in (
        ("stacked", both[:, :inner], both[:, inner:]),
        ("separate", product(x, gate, rounded), product(x, up, rounded)),
    ):
        out[f"{key}.{name}.out"] = product(swiglu(g, u, limit), down, rounded)

# A dense gate and a quantized up are not stacked: 640 inputs are past 16 for each of 32 outputs, and not for 64.
hidden, inner, rows = 640, 32, 3
key = "ffn.mixed"
gate, up = dense(f"{key}.gate", (inner, hidden)), quantized(f"{key}.up", (inner, hidden))
down, x = dense(f"{key}.down", (hidden, inner)), dense(f"{key}.x", (rows, hidden))
g, u = product(x, gate, False), product(x, up, False)
out[f"{key}.separate.out"] = product(swiglu(g, u, mx.array(3.0, dtype=BF16)), down, False)

# Experts, hidden and inner width, group size, bits. An inner width that isn't whole groups leaves down unquantized.
EXPERTS = {
    "g64": (4, 128, 64, 64, 4),
    "g32": (4, 512, 96, 32, 4),
    "eight": (4, 64, 128, 64, 8),
    "wide": (4, 128, 512, 64, 4),
    "uneven": (4, 128, 44, 32, 4),
}
COUNTS = (1, 15, 16, 17)


def experts_case(case, experts, hidden, inner, group, bits):
    key = f"experts.{case}"
    matrices = {}
    for name, shape in (("gate", (inner, hidden)), ("up", (inner, hidden)), ("down", (hidden, inner))):
        values = mx.random.normal((experts, *shape)) * 0.3
        if shape[1] % group:
            matrices[name] = out[f"{key}.{name}.weight"] = values.astype(BF16)
            continue
        weight, scales, biases = mx.quantize(values, group_size=group, bits=bits)
        matrices[name] = (weight, scales.astype(BF16), biases.astype(BF16))
        for part, tensor in zip(("weight", "scales", "biases"), matrices[name]):
            out[f"{key}.{name}.{part}"] = tensor

    def run(x, ids, in_order):
        def gather(x, name):
            if not isinstance(matrices[name], tuple):
                rows = [x[i : i + 1] @ matrices[name][expert].T for i, expert in enumerate(ids.tolist())]
                return mx.concatenate(rows)
            return mx.gather_qmm(
                x[:, None],
                *matrices[name],
                rhs_indices=ids,
                transpose=True,
                group_size=group,
                bits=bits,
                sorted_indices=in_order,
            )[:, 0]

        return gather(swiglu(gather(x, "gate"), gather(x, "up"), mx.array(3.0, dtype=BF16)), "down")

    x = normal((sum(COUNTS), hidden), BF16)
    some = mx.array([2, 0, 3, 1, 2, 2, 0], dtype=mx.uint32)
    grouped = mx.array(np.repeat(np.arange(experts), COUNTS).astype(np.uint32))
    out.update({
        f"{key}.x": x,
        f"{key}.any_ids": some,
        f"{key}.any": run(x[: some.size], some, False),
        f"{key}.sorted_ids": grouped,
        f"{key}.sorted": run(x, grouped, True),
    })


for case, spec in EXPERTS.items():
    experts_case(case, *spec)

# Hidden width, experts, picks, whether normalized, scale, type of the rows.
ROUTES = {
    "small": (64, 40, 4, True, 2.5, BF16),
    "one": (300, 7, 1, True, 1.0, BF16),
    "many": (128, 288, 8, True, 1.5, F32),
    "raw": (96, 33, 3, False, 0.7, BF16),
    "wide": (64, 520, 8, True, 1.0, BF16),
}
for case, (hidden, experts, top, normalize, scale, dtype) in ROUTES.items():
    key = f"route.{case}"
    matrix, bias = normal((experts, hidden), F32) * 0.1, normal((experts,), F32) * 0.2
    by_inputs = mx.contiguous(matrix.T)
    x = normal((5, hidden), dtype)
    logits = alone(x.astype(F32), lambda row: row @ by_inputs)
    scores = mx.sigmoid(logits)
    biased = np.array(scores + bias)
    ids = np.stack([np.lexsort((np.arange(experts), -row))[:top] for row in biased])
    ids = mx.array(ids.astype(np.uint32))
    weights = mx.take_along_axis(scores, ids, axis=-1)
    if normalize and top > 1:
        total = weights[:, :1]
        for k in range(1, top):
            total = total + weights[:, k : k + 1]
        weights = weights / (total + 1e-20)
    out |= {
        f"{key}.matrix": matrix,
        f"{key}.bias": bias,
        f"{key}.x": x,
        f"{key}.ids": ids,
        f"{key}.weights": weights * scale,
        f"{key}.logits": logits,
    }

# A row whose last pick is a near-tie: the next expert's bias makes its score one step lower.
hidden, experts, top = 96, 64, 4
matrix, bias = normal((experts, hidden), F32) * 0.1, normal((experts,), F32) * 0.2
x = normal((1, hidden), BF16)
scores = np.array(mx.sigmoid(x.astype(F32) @ mx.contiguous(matrix.T)))[0]
bias = np.array(bias)
order = np.argsort(-(scores + bias))
last, other = order[top - 1], order[top]
target = np.nextafter(scores[last] + bias[last], np.float32(-np.inf), dtype=np.float32)
bias[other] = target - scores[other]
gap = (scores[last] + bias[last]) - (scores[other] + bias[other])
assert 0 < gap < 1e-6, gap
ids = np.lexsort((np.arange(experts), -(scores + bias)))[:top]
assert ids[-1] == last
weights = scores[ids]
total = weights[0]
for w in weights[1:]:
    total = total + w
out |= {
    "route.near.matrix": matrix,
    "route.near.bias": mx.array(bias),
    "route.near.x": x,
    "route.near.ids": mx.array(ids.astype(np.uint32))[None],
    "route.near.weights": mx.array(weights / (total + np.float32(1e-20)))[None],
}

for name, dtype in TYPES.items():
    key = f"combine.{name}"
    rows, top, hidden = 4, 6, 70
    ids = mx.array(np.stack([np.random.RandomState(r).permutation(30)[:top] for r in range(rows)]))
    weights = mx.random.uniform(0, 0.6, (rows, top)).astype(F32)
    y = normal((rows, top, hidden), dtype)
    order = mx.argsort(ids, axis=1)
    weighted = (weights[..., None] * y.astype(F32)).astype(dtype)
    weighted = mx.take_along_axis(weighted, order[..., None], axis=1)
    acc = mx.zeros((rows, hidden), dtype=dtype)
    for k in range(top):
        acc = acc + weighted[:, k]
    out |= {
        f"{key}.ids": ids.astype(mx.uint32),
        f"{key}.weights": weights,
        f"{key}.y": y,
        f"{key}.sum": acc,
    }

# Experts at widths whose values cross bytes, after every other draw.
WIDTH_EXPERTS = {
    "three": (4, 128, 64, 64, 3),
    "five": (4, 256, 64, 32, 5),
    "six": (4, 128, 256, 64, 6),
}
for case, spec in WIDTH_EXPERTS.items():
    experts_case(case, *spec)

build = subprocess.check_output(["sw_vers", "-buildVersion"], text=True).strip()
mx.eval(*out.values())
for case in FFN:
    a, b = (out[f"ffn.{case}.{name}.out"].astype(F32) for name in ("stacked", "separate"))
    print(case, "outputs that a stack changes:", int((a != b).sum()), "of", a.size)
mx.save_safetensors(
    str(Path(__file__).with_name("mlx_moe.safetensors")),
    out,
    metadata={
        "mlx": mx.__version__,
        "gpu": mx.device_info()["architecture"],
        "macos": f"{platform.mac_ver()[0]} ({build})",
        "kernels": "MLX's metallib, compiled ahead of time",
    },
)
