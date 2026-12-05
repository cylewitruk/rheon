# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.15.0", "transformers==5.26.0", "mlx==0.32.5", "numpy", "safetensors"]
# ///
"""Runs a made-up Qwen3.5 with experts through its authors' public code, on the CPU, in bf16.

    uv run generate.py

Writes `made_up.json` (its settings, under `text_config` as a checkpoint has them) and `made_up.safetensors` beside this file: its
weights as MLX's converter stores them (`language_model.` names, experts stacked in `switch_mlp`, the convolution `[channels, taps,
1]`, norms of layers, heads and the last as `1 + w`, in f32), the prompt `tokens`, and `logits.{n}`, each row's logits of the model cut
to its first `n` layers. Delta attention runs the authors' token-by-token rule in place of the chunked one.

`converted.json` and `converted.safetensors` hold the same model as MLX's converter writes it in bf16 and 4 bits: norms as bf16 `1 + w`,
every matrix quantized in groups of 32, but the routers' and shared experts' gates in 8 bits, groups of 64, and those not of whole\ngroups left as they are; `logits.{n}`, the authors' with exactly those weights; and `gaps`, by layer and row, how much more the
router's last pick has than the next expert.
"""

import json
import os
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"

import mlx.core as mx
import numpy as np
import torch
from safetensors.torch import save_file
from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as qwen
from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
rng = np.random.default_rng(3535)
LAYERS = ["linear_attention"] * 3 + ["full_attention"]
TOKENS = 13
TOP = 2

text = {
    "hidden_size": 64,
    "num_hidden_layers": len(LAYERS),
    "layer_types": LAYERS,
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 4,
    "linear_key_head_dim": 16,
    "linear_value_head_dim": 16,
    "linear_conv_kernel_dim": 4,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 32,
    "rope_parameters": {"rope_type": "default", "rope_theta": 1e7, "partial_rotary_factor": 0.25,
                        "mrope_section": [1, 1, 2], "mrope_interleaved": True},
    "num_experts": 8,
    "num_experts_per_tok": TOP,
    "moe_intermediate_size": 32,
    "shared_expert_intermediate_size": 48,
    "vocab_size": 96,
    "rms_norm_eps": 1e-6,
    "hidden_act": "silu",
    "tie_word_embeddings": False,
    "dtype": "bfloat16",
}


def normal(shape, std):
    return torch.tensor(rng.normal(0.0, std, size=shape), dtype=torch.float32)


def rule(query, key, value, g, beta, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=False,
         cu_seqlens=None, **kwargs):
    return qwen.torch_recurrent_gated_delta_rule(query, key, value, g=g, beta=beta, initial_state=initial_state,
                                                 output_final_state=output_final_state,
                                                 use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel, **kwargs)


qwen.torch_chunk_gated_delta_rule = rule

config = Qwen3_5MoeTextConfig(**text)
model = qwen.Qwen3_5MoeForCausalLM(config).float()
weights = {}
with torch.no_grad():
    for name, param in model.named_parameters():
        if name.endswith("A_log") or name.endswith("dt_bias"):
            value = normal(param.shape, 0.5)
        elif name.endswith("conv1d.weight"):
            value = normal(param.shape, 0.4)
        elif "norm" in name:
            value = normal(param.shape, 0.3)
        elif "embed_tokens" in name:
            value = normal(param.shape, 1.0)
        else:
            value = normal(param.shape, 0.6 / param.shape[-1] ** 0.5)
        param.copy_(value)
    model = model.to(torch.bfloat16)
    # The rotation's frequencies stay f32, as the authors compute them.
    model.model.rotary_emb = qwen.Qwen3_5MoeTextRotaryEmbedding(config)
    assert model.model.rotary_emb.inv_freq.dtype == torch.float32
    for layer in model.model.layers:
        if hasattr(layer, "linear_attn"):
            layer.linear_attn.A_log.data = layer.linear_attn.A_log.float()
            layer.linear_attn.A_log.data = normal(layer.linear_attn.A_log.shape, 0.5)
    model.eval()

tokens = torch.tensor(rng.integers(0, text["vocab_size"], size=TOKENS))
tensors = {"tokens": tokens.to(torch.int32)}
with torch.no_grad():
    for n in range(1, len(LAYERS) + 1):
        layers = model.model.layers
        model.model.layers = layers[:n]
        model.config.num_hidden_layers = n
        tensors[f"logits.{n}"] = model(tokens[None], use_cache=False).logits[0].float().contiguous()
        model.model.layers = layers
        model.config.num_hidden_layers = len(LAYERS)

norms = (".input_layernorm.weight", ".post_attention_layernorm.weight", "model.norm.weight", ".q_norm.weight",
         ".k_norm.weight")
for name, value in model.state_dict().items():
    name = "language_model." + name
    if name.endswith("mlp.experts.gate_up_proj"):
        gate, up = value.chunk(2, dim=1)
        stack = name.replace("experts.gate_up_proj", "switch_mlp")
        tensors[f"{stack}.gate_proj.weight"] = gate.contiguous()
        tensors[f"{stack}.up_proj.weight"] = up.contiguous()
        continue
    if name.endswith("mlp.experts.down_proj"):
        tensors[name.replace("experts.down_proj", "switch_mlp.down_proj.weight")] = value.contiguous()
        continue
    if name.endswith("conv1d.weight"):
        value = value.moveaxis(2, 1)
    if any(name.endswith(norm) for norm in norms):
        value = 1.0 + value.float()
    tensors[name] = value.contiguous()

here = Path(__file__).parent
save_file(tensors, str(here / "made_up.safetensors"))
document = {"model_type": "qwen3_5_moe", "tie_word_embeddings": False, "eos_token_id": [7, 9], "text_config": text}
(here / "made_up.json").write_text(json.dumps(document, indent=2) + "\n")
print(sorted((k, tuple(v.shape), str(v.dtype)) for k, v in tensors.items() if "layers.0." in k or "layers.3." in k or "layers" not in k))


# As MLX's converter writes it.
GATES = ("mlp.gate", "mlp.shared_expert_gate")
quantization = {"group_size": 32, "bits": 4, "mode": "affine"}
converted, applied = {"tokens": tensors["tokens"]}, {}
for name, value in tensors.items():
    if not name.startswith("language_model."):
        continue
    if any(name.endswith(norm) for norm in norms):
        value = value.to(torch.bfloat16)
        applied[name] = value.float()
    matrix = name.endswith(".weight") and value.dim() >= 2 and "conv1d" not in name
    if not matrix:
        converted[name] = value
        continue
    path = name.removesuffix(".weight")
    bits, group = (8, 64) if path.endswith(GATES) else (4, 32)
    if value.shape[-1] % group:
        # Not whole groups: left as it is.
        quantization[path] = False
        converted[name] = value
        applied[name] = value
        continue
    if (bits, group) != (4, 32):
        quantization[path] = {"group_size": group, "bits": bits}
    w = mx.array(value.float().numpy()).astype(mx.bfloat16)
    q, scales, biases = mx.quantize(w, group_size=group, bits=bits)
    back = mx.dequantize(q, scales, biases, group_size=group, bits=bits)
    mx.eval(q, scales, biases, back)
    as_torch = lambda a, t: torch.from_numpy(np.array(a.astype(mx.float32))).to(t)
    converted[name] = torch.from_numpy(np.array(q)).contiguous()
    converted[f"{path}.scales"] = as_torch(scales, torch.bfloat16).contiguous()
    converted[f"{path}.biases"] = as_torch(biases, torch.bfloat16).contiguous()
    applied[name] = as_torch(back, torch.bfloat16)

# The authors' model with those weights: norms applied as stored, kept in f32 so that 1 + w is exact.
with torch.no_grad():
    state = model.state_dict()
    for name, value in applied.items():
        key = name.removeprefix("language_model.")
        if any(name.endswith(norm) for norm in norms):
            module = model.get_submodule(key.removesuffix(".weight"))
            module.weight.data = value - 1.0
            continue
        if ".switch_mlp." in key:
            prefix, part = key.split(".switch_mlp.")
            experts = model.get_submodule(prefix + ".experts")
            if part == "down_proj.weight":
                experts.down_proj.data = value
            else:
                half = experts.gate_up_proj.shape[1] // 2
                at = slice(0, half) if part == "gate_proj.weight" else slice(half, 2 * half)
                experts.gate_up_proj.data[:, at] = value
            continue
        state[key].copy_(value)
    # How far each row's last pick is from the next expert, in each layer's router.
    gaps = {}
    for at, layer in enumerate(model.model.layers):
        def margin(module, inputs, output, at=at):
            top = torch.topk(torch.softmax(output[0].float(), dim=-1), TOP + 1, dim=-1).values
            gaps[at] = top[:, TOP - 1] - top[:, TOP]
        layer.mlp.gate.register_forward_hook(margin)
    for n in range(1, len(LAYERS) + 1):
        layers = model.model.layers
        model.model.layers = layers[:n]
        model.config.num_hidden_layers = n
        converted[f"logits.{n}"] = model(tokens[None], use_cache=False).logits[0].float().contiguous()
        model.model.layers = layers
        model.config.num_hidden_layers = len(LAYERS)
    converted["gaps"] = torch.stack([gaps[at] for at in range(len(LAYERS))]).contiguous()

save_file(converted, str(here / "converted.safetensors"))
document = {"model_type": "qwen3_5_moe", "tie_word_embeddings": False, "eos_token_id": [7, 9], "text_config": text,
            "quantization": quantization}
(here / "converted.json").write_text(json.dumps(document, indent=2) + "\n")
print(sorted(quantization.items())[:4], len(quantization))
