# /// script
# requires-python = "==3.12.*"
# dependencies = [
#     "torch==2.15.0", "numpy==2.5.5", "safetensors==0.8.0", "sympy==1.14.0", "pillow==12.3.0", "tqdm==4.70.1",
#     "huggingface_hub==2.6.0",
# ]
# ///
"""Writes `block_floats.safetensors`: matrices in DeepSeek-V4.1's stored form, and what its public code makes of them.

    uv run generate.py

The authors' `inference/` folder of `deepseek-ai/DeepSeek-V4.1-Flash-1017` at the revision below is downloaded, or read from
`$DEEPSEEK_V41_INFERENCE`; its TileLang kernels are replaced by `kernels.py`. The file holds:

- tensors under the checkpoint's names and types: FP8 (`F8_E4M3` with `F8_E8M0` scales per 32 × 32), FP4 experts (`I8` with
  `F8_E8M0` scales per 32 inputs), an n-gram table's two planes, and `bf16` ones; random codes, every value of each type;
- `decoded.{name}`: each quantized matrix's values in `f32`, FP4 ones by the authors' `convert.py` to FP8 and back;
- `round.x`, rows in `bf16`, and for each of the model's three roundings in blocks (`fp8`: products' inputs and window rows; `fp4`:
  the index's queries and keys; `kv`: compressed entries) the rows written back (`round.{case}.decoded`), and packed, values' and
  scales' codes (`round.{case}.values`, `.scales`);
- `product.x`, rows whose second block is 2^16 smaller than the first, against weights 2^16 larger there, and `product.{fp8,fp4}.y`: `model.linear` of the FP8 matrix and of an FP4
  expert's first matrix; `product.edge.{x,y}`, products past what decoding first holds, through the matrix `edge`.
"""

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import torch
from safetensors.torch import save_file

REPO = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
REVISION = "08c8657f02291e11b6f6b63e0e16014f8e748518"
FILES = ["model.py", "engram.py", "image_processor.py", "vision.py", "convert.py"]
HERE = Path(__file__).parent

QUANTIZATION = {
    "quant_method": "fp8",
    "activation_scheme": "dynamic",
    "weight_block_size": [32, 32],
    "scale_fmt": "ue8m0",
    "expert_dtype": "fp4",
}


def reference() -> Path:
    if folder := os.environ.get("DEEPSEEK_V41_INFERENCE"):
        return Path(folder)
    from huggingface_hub import hf_hub_download

    paths = [hf_hub_download(REPO, f"inference/{name}", revision=REVISION) for name in FILES]
    return Path(paths[0]).parent


sys.path.insert(0, str(HERE))
import kernels  # noqa: E402

sys.modules["kernel"] = kernels
sys.path.insert(0, str(reference()))
import convert  # noqa: E402
import model  # noqa: E402

torch.set_default_dtype(torch.bfloat16)
torch.manual_seed(37)
g = torch.Generator().manual_seed(37)


def e4m3_codes(shape) -> torch.Tensor:
    """Random E4M3 codes, the two that aren't numbers left out, every other code among the first 254."""
    codes = torch.randint(0, 254, shape, generator=g, dtype=torch.int32)
    codes = torch.where(codes >= 0x7F, codes + 1, codes)
    flat = codes.view(-1)
    flat[:254] = torch.tensor([c for c in range(256) if c not in (0x7F, 0xFF)], dtype=torch.int32)
    return codes.to(torch.uint8).view(torch.float8_e4m3fn)


def e8m0_codes(shape, low=110, high=140) -> torch.Tensor:
    return torch.randint(low, high, shape, generator=g, dtype=torch.int32).to(torch.uint8).view(torch.float8_e8m0fnu)


def fp4_pairs(rows, cols) -> torch.Tensor:
    """Random E2M1 pairs, `[rows, cols / 2]` `I8`, every code in both halves."""
    codes = torch.randint(0, 256, (rows, cols // 2), generator=g, dtype=torch.int32)
    codes.view(-1)[:256] = torch.arange(256)
    return codes.to(torch.uint8).view(torch.int8)


def fp4_scales(rows, cols) -> torch.Tensor:
    """Random E8M0 scales, `[rows, cols / 32]`, within 2^6 of each other in each 32 × 32 block, as the authors' lossless conversion of
    FP4 to FP8 needs."""
    base = torch.randint(110, 134, (rows // 32, cols // 32), generator=g, dtype=torch.int32).repeat_interleave(32, 0)
    spread = torch.randint(0, 7, (rows, cols // 32), generator=g, dtype=torch.int32)
    return (base + spread).to(torch.uint8).view(torch.float8_e8m0fnu)


def fp8_decoded(weight, scale, block=32) -> torch.Tensor:
    rows, cols = weight.shape
    s = scale.float().repeat_interleave(block, 0)[:rows].repeat_interleave(block, 1)
    return weight.float() * s


tensors = {}
decoded = {}

# An attention matrix, its rows not whole blocks.
name = "layers.0.attn.wq_a"
w, s = e4m3_codes((40, 64)), e8m0_codes((2, 2))
# The second block of inputs 2^16 larger than the first, for products whose inputs differ as much the other way.
s = (s.view(torch.uint8)[:, :1].int() + torch.tensor([0, 16])).to(torch.uint8).view(torch.float8_e8m0fnu)
tensors[f"{name}.weight"], tensors[f"{name}.scale"] = w, s
decoded[name] = fp8_decoded(w, s)

# Three routed experts of a made-up layer: w1 and w3 [32, 64], w2 [64, 32].
for e in range(3):
    for part, (rows, cols) in {"w1": (32, 64), "w2": (64, 32), "w3": (32, 64)}.items():
        name = f"layers.0.ffn.experts.{e}.{part}"
        w, s = fp4_pairs(rows, cols), fp4_scales(rows, cols)
        if e == 0 and part == "w1":
            s = (s.view(torch.uint8).int() + torch.tensor([0, 16])).to(torch.uint8).view(torch.float8_e8m0fnu)
        tensors[f"{name}.weight"], tensors[f"{name}.scale"] = w, s
        as_fp8, fp8_scale = convert.cast_e2m1fn_to_e4m3fn(w, s)
        decoded[name] = fp8_decoded(as_fp8, fp8_scale)

# An n-gram table's two planes, and tensors of a type.
tensors["layers.1.engram.embed.weight"] = e4m3_codes((10, 256))
tensors["layers.1.engram.embed.scale"] = e8m0_codes((10, 8))
tensors["layers.0.attn_norm.weight"] = torch.randn(64, generator=g, dtype=torch.float32).to(torch.bfloat16)
tensors["head.weight"] = torch.randn(8, 64, generator=g, dtype=torch.float32).to(torch.bfloat16)

# Rows to round: random; zeros; below the floors; signed zeros, a NaN and large values; one whose E4M3 scale is below amax / 6, so it
# clamps; huge; small; signed zeros; an infinity.
x = torch.randn(9, 64, generator=g, dtype=torch.float32) * 3
x[1] = 0.0
x[2] = torch.randn(64, generator=g) * 1e-7
x[3, :8] = torch.tensor([0.0, -0.0, 0.0, -0.0, 1000.0, float("nan"), -1000.0, 2.5])
x[4, :16] = 0.1
x[4, 0] = 6.36
x[5] *= 1e30
x[6] *= 1e-3
x[7, 0::2] = -0.0
x[8, 3] = float("inf")
x = x.to(torch.bfloat16)
rows = {}
for case, block, scales in [("fp8", 32, None), ("fp4", 32, torch.float8_e8m0fnu), ("kv", 16, torch.float8_e4m3fn)]:
    if scales is None:
        rows[f"round.{case}.decoded"] = kernels.act_quant(x.clone(), block, "ue8m0", torch.float8_e8m0fnu, True)
        values, s = kernels.act_quant(x.clone(), block, "ue8m0", torch.float8_e8m0fnu)
    else:
        rows[f"round.{case}.decoded"] = kernels.fp4_act_quant(x.clone(), block, True, scales)
        values, s = kernels.fp4_act_quant(x.clone(), block, False, scales)
    rows[f"round.{case}.values"] = values.view(torch.uint8)
    rows[f"round.{case}.scales"] = s.view(torch.uint8)

# Products through the model's own `linear`, with the attention matrix and the first expert's w1.
px = torch.randn(3, 64, generator=g, dtype=torch.float32) * 2
px[:2, 32:] *= 2**-16
px = px.to(torch.bfloat16)
w8 = tensors["layers.0.attn.wq_a.weight"].clone()
w8.scale = tensors["layers.0.attn.wq_a.scale"]
w4 = tensors["layers.0.ffn.experts.0.w1.weight"].clone().view(torch.float4_e2m1fn_x2)
w4.scale = tensors["layers.0.ffn.experts.0.w1.scale"]
products = {"product.x": px, "product.fp8.y": model.linear(px, w8), "product.fp4.y": model.linear(px, w4)}

# Products past what decoding first holds: inputs at bf16's largest, with an infinity, and a 1 whose element is 256, against rows that
# weigh only input 0 by 0.5, rows that weigh only input 32 by 1 at a weight scale of 2^120, and rows of zeros.
edge = torch.zeros(32, 64, dtype=torch.uint8)
edge[:16, 0] = 0x30
edge[16:24, 32] = 0x38
tensors["edge.weight"] = edge.view(torch.float8_e4m3fn)
tensors["edge.scale"] = torch.tensor([[127, 247]], dtype=torch.uint8).view(torch.float8_e8m0fnu)
ex = (torch.randn(3, 64, generator=g, dtype=torch.float32)).to(torch.bfloat16)
ex[0] = 0.0
ex[0, 0] = torch.finfo(torch.bfloat16).max
ex[1, 0] = float("inf")
ex[2] = 0.0
ex[2, 32] = 1.0
we = tensors["edge.weight"].clone()
we.scale = tensors["edge.scale"]
products["product.edge.x"] = ex
products["product.edge.y"] = model.linear(ex, we)

save_file(
    {
        **tensors,
        **{f"decoded.{k}": v.float().contiguous() for k, v in decoded.items()},
        "round.x": x,
        **{k: v.contiguous() for k, v in rows.items()},
        **{k: v.contiguous() for k, v in products.items()},
    },
    str(HERE / "block_floats.safetensors"),
    metadata={"quantization_config": json.dumps(QUANTIZATION), "revision": REVISION, "torch": torch.__version__},
)
