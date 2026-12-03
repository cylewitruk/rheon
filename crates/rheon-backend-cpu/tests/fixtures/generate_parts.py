# /// script
# requires-python = "==3.12.*"
# dependencies = ["torch==2.15.0", "transformers==5.22.2", "numpy==2.5.5", "safetensors==0.8.0"]
# ///
"""Runs routers and experts of several families through their authors' public code, on the CPU, with made-up weights.

    uv run generate_parts.py

Writes `reference_parts.safetensors` beside this file. `{case}.{dtype}.…` holds a case's weights, rows, tokens, and what came out.
"""

import os
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from transformers.models.deepseek_v4 import DeepseekV4Config
from transformers.models.deepseek_v4 import modeling_deepseek_v4 as deepseek
from transformers.models.gpt_oss import GptOssConfig
from transformers.models.gpt_oss import modeling_gpt_oss as gpt_oss
from transformers.models.qwen3_moe import Qwen3MoeConfig
from transformers.models.qwen3_moe import modeling_qwen3_moe as qwen3

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)

HIDDEN, INNER, EXPERTS, TOP, VOCAB, ROWS = 12, 10, 8, 3, 30, 20
rng = np.random.default_rng(21)
out = {}


def normal(shape, std, dtype):
    return torch.from_numpy((rng.standard_normal(shape) * std).astype(np.float32)).to(dtype)


def set_(parameter, value):
    with torch.no_grad():
        parameter.copy_(value)


def run(case, module, dtype, weights, buffers, *inputs):
    """Sets `module`'s parameters and buffers, runs it, and records everything."""
    module = module.to(dtype)
    key = f"{case}.{str(dtype).removeprefix('torch.')}"
    for name, value in weights.items():
        set_(getattr(module, name), value)
        out[f"{key}.{name}"] = value
    for name, value in buffers.items():
        setattr(module, name, value)
        out[f"{key}.{name}"] = value.to(torch.int32) if not value.is_floating_point() else value
    with torch.no_grad():
        return key, module(*inputs)


def rows(dtype, ranked=None):
    """Made-up rows. If `ranked` gives the values that a row's picks are chosen by, the last pick is further from the next one than
    the type can blur. In `f32`, the first two rows have a close choice."""
    far, close = (0.03, (0.0, 0.0)) if dtype == torch.bfloat16 else (0.002, (0.0001, 0.002))
    found = []
    while len(found) < ROWS:
        row = normal((1, HIDDEN), 1.0, dtype)
        if ranked:
            best = ranked(row).float().sort(descending=True).values[0]
            margin = best[TOP - 1] - best[TOP]
            if dtype == torch.float32 and len(found) < 2:
                if not close[0] < margin < close[1]:
                    continue
            elif margin < far:
                continue
        found.append(row)
    made = torch.cat(found)
    if ranked:
        best = ranked(made).float().sort(descending=True).values
        margins = best[:, TOP - 1] - best[:, TOP]
        assert margins.min() > (close[0] if dtype == torch.float32 else far) / 2
    return made


common = {"hidden_size": HIDDEN, "num_hidden_layers": 1, "num_experts_per_tok": TOP, "vocab_size": VOCAB}
for dtype in (torch.float32, torch.bfloat16):
    v4 = DeepseekV4Config(**common, n_routed_experts=EXPERTS, intermediate_size=INNER, routed_scaling_factor=1.5)
    assert v4.scoring_func == "sqrtsoftplus" and v4.num_local_experts == EXPERTS
    matrix = normal((EXPERTS, HIDDEN), 0.6, dtype)
    bias = normal((EXPERTS,), 0.2, torch.float32)  # kept in f32, as the model says
    score = deepseek.ACT2FN[v4.scoring_func]
    x, tokens = rows(dtype, lambda row: score(F.linear(row, matrix)) + bias), torch.from_numpy(rng.integers(0, VOCAB, ROWS))
    table = torch.from_numpy(np.stack([rng.permutation(EXPERTS)[:TOP] for _ in range(VOCAB)]))
    for case, module, buffers, inputs in [
        ("best", deepseek.DeepseekV4TopKRouter(v4), {"e_score_correction_bias": bias}, (x,)),
        ("table", deepseek.DeepseekV4HashRouter(v4), {"tid2eid": table}, (x, tokens)),
    ]:
        key, (_, weights, ids) = run(case, module, dtype, {"weight": matrix}, buffers, *inputs)
        out |= {f"{key}.x": x, f"{key}.tokens": tokens.to(torch.int32), f"{key}.weights": weights, f"{key}.ids": ids.to(torch.int32).contiguous()}

    oss = GptOssConfig(**common, num_local_experts=EXPERTS, intermediate_size=INNER)
    weights = {"weight": normal((EXPERTS, HIDDEN), 0.6, dtype), "bias": normal((EXPERTS,), 0.5, dtype)}
    x = rows(dtype, lambda row, w=weights: F.linear(row, w["weight"], w["bias"]))
    key, (_, counts, ids) = run("oss", gpt_oss.GptOssTopKRouter(oss), dtype, weights, {}, x)
    out |= {f"{key}.x": x, f"{key}.weights": counts, f"{key}.ids": ids.to(torch.int32).contiguous()}

    # One pick per row, with weight 1, so that what comes out is the expert's own output.
    x, picks = rows(dtype), torch.from_numpy(rng.integers(0, EXPERTS, (ROWS, 1)))
    weights = {
        "gate_up_proj": normal((EXPERTS, HIDDEN, 2 * INNER), 0.4, dtype),
        "gate_up_proj_bias": normal((EXPERTS, 2 * INNER), 0.3, dtype),
        "down_proj": normal((EXPERTS, INNER, HIDDEN), 0.4, dtype),
        "down_proj_bias": normal((EXPERTS, HIDDEN), 0.3, dtype),
    }
    experts = gpt_oss.GptOssExperts(oss)
    key, made = run("expert", experts, dtype, weights, {}, x, picks, torch.ones((ROWS, 1), dtype=dtype))
    out |= {f"{key}.x": x, f"{key}.picks": picks.to(torch.int32), f"{key}.out": made}
    out[f"{key}.settings"] = torch.tensor([experts.alpha, experts.limit], dtype=torch.float32)

    for norm in (False, True):
        qwen = Qwen3MoeConfig(**common, num_experts=EXPERTS, norm_topk_prob=norm, moe_intermediate_size=INNER)
        gate = qwen3.Qwen3MoeTopKRouter(qwen)
        weights = {"weight": normal((EXPERTS, HIDDEN), 0.6, dtype)}
        x = rows(dtype, lambda row, w=weights["weight"]: F.linear(row, w).float().softmax(-1))
        key, (_, counts, ids) = run(f"softmax_{str(norm).lower()}", gate, dtype, weights, {}, x)
        out |= {f"{key}.x": x, f"{key}.weights": counts, f"{key}.ids": ids.to(torch.int32).contiguous()}

save_file({name: value.contiguous().clone() for name, value in out.items()}, Path(__file__).parent / "reference_parts.safetensors")
