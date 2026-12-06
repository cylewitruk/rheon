# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.15.0", "transformers==5.26.0", "numpy", "safetensors"]
# ///
"""Runs Qwen3.5's gated delta attention through its authors' public code, on the CPU, in f32, with made-up values.

    uv run generate_gated.py

Writes `reference_gated.safetensors` beside this file. `{case}.{dtype}.…` holds a case's weights (in rheon's layout: the convolution as
`[taps, channels]`), its rows `x`, the layer's output `out` and the state after the last row, `state`, as `[value heads, value, key]`.
Cases have 2 and 4 value heads to a key head, in f32 and bf16; `sigmoid4` is Qwen4's layer, whose output gate is a sigmoid. The recurrence is the authors' token-by-token rule. `rotary.float32.…` holds rows `x`
of two heads, 16 wide, of which the first 4 turn, at places 5 to 7, and the authors' rotation of them, `out`.
"""

import os
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as qwen
from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
from transformers.models.qwen4_exp import modeling_qwen4_exp as qwen4
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)

rng = np.random.default_rng(35)
ROWS, HIDDEN, KEY_HEADS, DIM, TAPS = 7, 64, 2, 16, 4


def normal(shape, std):
    return torch.tensor(rng.normal(0.0, std, size=shape), dtype=torch.float32)


def case(value_heads, dtype, family="qwen3_5"):
    config = (Qwen4ExpTextConfig if family == "qwen4" else Qwen3_5MoeTextConfig)(
        hidden_size=HIDDEN,
        linear_num_key_heads=KEY_HEADS,
        linear_num_value_heads=value_heads,
        linear_key_head_dim=DIM,
        linear_value_head_dim=DIM,
        linear_conv_kernel_dim=TAPS,
        num_hidden_layers=1,
        layer_types=["linear_attention"],
        hidden_act="silu",
        rms_norm_eps=1e-6,
        **({"output_gate_type": "sigmoid"} if family == "qwen4" else {}),
    )
    module = qwen4.Qwen4ExpTextGatedDeltaNet if family == "qwen4" else qwen.Qwen3_5MoeGatedDeltaNet
    layer = module(config, 0).float()
    torch_dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}[dtype]
    with torch.no_grad():
        for linear in (layer.in_proj_qkv, layer.in_proj_z, layer.in_proj_b, layer.in_proj_a, layer.out_proj):
            linear.weight.copy_(normal(linear.weight.shape, 0.2))
        layer.conv1d.weight.copy_(normal(layer.conv1d.weight.shape, 0.4))
        a_log = normal(value_heads, 0.5)
        layer.dt_bias.copy_(normal(value_heads, 0.5))
        layer.norm.weight.copy_(1.0 + normal(DIM, 0.3))
        layer.to(torch_dtype)
        # A_log stays f32, as checkpoints keep it.
        layer.A_log.data = a_log
        x = normal((1, ROWS, HIDDEN), 1.0).to(torch_dtype)

        # The layer's forward, with the authors' token-by-token rule in place of the chunked one.
        mixed = layer.in_proj_qkv(x).transpose(1, 2)
        z = layer.in_proj_z(x).reshape(1, ROWS, -1, DIM)
        b, a = layer.in_proj_b(x), layer.in_proj_a(x)
        mixed = F.silu(layer.conv1d(mixed)[..., :ROWS]).transpose(1, 2)
        keys = KEY_HEADS * DIM
        q, k, v = torch.split(mixed, [keys, keys, value_heads * DIM], dim=-1)
        q, k, v = (t.reshape(1, ROWS, -1, DIM) for t in (q, k, v))
        g = -layer.A_log.float().exp() * F.softplus(a.float() + layer.dt_bias)
        y, state = qwen.torch_recurrent_gated_delta_rule(
            q, k, v, g=g, beta=b.sigmoid(), output_final_state=True, use_qk_l2norm_in_kernel=True
        )
        out = layer.out_proj(layer.norm(y, z).reshape(1, ROWS, -1))

    name = f"{'sigmoid' if family == 'qwen4' else 'heads'}{value_heads}.{dtype}"
    tensors = {
        "qkv": layer.in_proj_qkv.weight,
        "z": layer.in_proj_z.weight,
        "b": layer.in_proj_b.weight,
        "a": layer.in_proj_a.weight,
        "o": layer.out_proj.weight,
        "conv": layer.conv1d.weight[:, 0, :].T.float(),
        "decay": layer.A_log.float(),
        "bias": layer.dt_bias.float(),
        "norm": layer.norm.weight.float(),
        "x": x[0],
        "out": out[0],
        "state": state[0].transpose(-1, -2).float(),
    }
    return {f"{name}.{key}": value.detach().contiguous() for key, value in tensors.items()}


def rotary():
    config = Qwen3_5MoeTextConfig(
        hidden_size=32,
        num_attention_heads=2,
        head_dim=16,
        rope_parameters={"rope_type": "default", "rope_theta": 1e7, "partial_rotary_factor": 0.25,
                         "mrope_section": [1, 1, 0], "mrope_interleaved": True},
    )
    rotation = qwen.Qwen3_5MoeTextRotaryEmbedding(config)
    x = normal((1, 2, 3, 16), 1.0)
    places = torch.arange(5, 8)[None, :].expand(3, 1, 3)
    cos, sin = rotation(x, places)
    out, _ = qwen.apply_rotary_pos_emb(x, x, cos, sin)
    rows = lambda t: t[0].transpose(0, 1).reshape(3, 32).contiguous()
    return {"rotary.float32.x": rows(x), "rotary.float32.out": rows(out)}


cases = [case(heads, dtype) for heads in (4, 8) for dtype in ("float32", "bfloat16")]
rotated = rotary()
# Qwen4's, whose output gate is a sigmoid; after the others, so that theirs keep their values.
cases += [case(4, dtype, "qwen4") for dtype in ("float32", "bfloat16")]
save_file({k: v for c in cases for k, v in c.items()} | rotated, Path(__file__).with_name("reference_gated.safetensors"))
