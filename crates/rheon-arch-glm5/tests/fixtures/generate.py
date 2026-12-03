# /// script
# requires-python = "==3.12.*"
# dependencies = ["torch==2.15.0", "transformers==5.22.2", "numpy==2.5.5", "safetensors==0.8.0"]
# ///
"""Runs made-up models through the model authors' public code, on the CPU, and records every sublayer.

    uv run generate.py

Writes `reference_{case}.safetensors` beside this file: the checkpoint under its public tensor names (`w.…`), its
config, and for each step the tokens and every value that the plan's stages make. The authors' code loads the
checkpoint itself, so its own mapping of names and stacks is used.
"""

import copy
import json
import os
import tempfile
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np
import torch
from safetensors.torch import save_file
from transformers import DynamicCache
from transformers.models.glm5_next import Glm5NextForConditionalGeneration
from transformers.models.glm5_next import modeling_glm5_next as reference

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)

HERE = Path(__file__).parent
PREFIX = "model.language_model."

TEXT = {
    "model_type": "glm5_next_text",
    "hidden_size": 16,
    "num_hidden_layers": 4,
    "vocab_size": 40,
    "rms_norm_eps": 1e-5,
    "layer_types": ["linear_attention", "indexed_attention", "linear_attention", "indexed_attention"],
    "indexer_types": ["full"] * 4,
    "mlp_layer_types": ["dense", "sparse", "sparse", "sparse"],
    "num_attention_heads": 2,
    "num_key_value_heads": 2,
    "q_lora_rank": 10,
    "kv_lora_rank": 12,
    "qk_nope_head_dim": 8,
    "qk_rope_head_dim": 0,
    "v_head_dim": 6,
    "index_n_heads": 6,
    "index_head_dim": 8,
    "index_topk": 8,
    "index_kpool": 4,
    "index_kpool_always_select_tail": True,
    "linear_attn_config": {"num_heads": 2, "head_dim": 6, "short_conv_kernel_size": 4, "gate_lower_bound": -5.0},
    "n_routed_experts": 8,
    "num_experts_per_tok": 3,
    "moe_intermediate_size": 10,
    "intermediate_size": 20,
    "n_shared_experts": 2,
    "routed_scaling_factor": 2.5,
    "norm_topk_prob": True,
    "swiglu_limit": 1.0,
    "hc_mult": 4,
    "pad_token_id": None,
}
VISION = {"depth": 1, "hidden_size": 8, "num_heads": 2, "intermediate_size": 8, "out_hidden_size": 16,
          "projection_intermediate_size": 8}

TWO = {"num_hidden_layers": 2} | {name: TEXT[name][:2] for name in ("layer_types", "indexer_types", "mlp_layer_types")}
# Name: seed, type, tokens read at once (then four, one at a time), and changed settings. Limits are set on seeds 11 and 12, and
# confirmed on the others. The authors' delta attention works in chunks of 64 rows.
CASES = {
    "f32": (11, torch.float32, 29, {}),
    "bf16": (12, torch.bfloat16, 29, {}),
    "bf16_confirm": (13, torch.bfloat16, 30, {}),
    "long": (100, torch.float32, 65, TWO),
    "one_pick": (200, torch.float32, 13, {"num_experts_per_tok": 1, "hc_mult": 3, "index_topk": 12}),
}
DECODED = 4
# How close the scores at a cut-off may be in an `f32` case, relative to the largest.
MARGIN = 2**-12


def weights(seed, text):
    """A checkpoint of `f32` values under its public names."""
    rng = np.random.default_rng(seed)
    out = {}

    def normal(name, shape, std):
        out[name] = torch.from_numpy((rng.standard_normal(shape) * std).astype(np.float32))

    def linear(name, rows, cols, gain=1.0):
        normal(f"{name}.weight", (rows, cols), gain / cols**0.5)

    def near_one(name, n):
        normal(name, (n,), 0.2)
        out[name] += 1

    t, d = text, text["hidden_size"]
    normal(f"{PREFIX}embed_tokens.weight", (t["vocab_size"], d), 1.0)
    near_one(f"{PREFIX}norm.weight", d)
    linear("lm_head", t["vocab_size"], d)
    s = t["hc_mult"]
    for layer in range(t["num_hidden_layers"]):
        p = f"{PREFIX}layers.{layer}"
        for part, norm in [("attn", "input_layernorm"), ("ffn", "post_attention_layernorm")]:
            near_one(f"{p}.{norm}.weight", d)
            normal(f"{p}.hc_{part}_fn", ((2 + s) * s, s * d), 0.1)
            normal(f"{p}.hc_{part}_base", ((2 + s) * s,), 0.5)
            near_one(f"{p}.hc_{part}_scale", 3)
        a = f"{p}.self_attn"
        if t["layer_types"][layer] == "linear_attention":
            la = t["linear_attn_config"]
            heads, dim, width = la["num_heads"], la["head_dim"], la["num_heads"] * la["head_dim"]
            for q in "qkv":
                linear(f"{a}.{q}_proj", width, d)
                normal(f"{a}.{q}_conv1d.weight", (width, 1, la["short_conv_kernel_size"]), 0.6)
            for g in "fg":
                linear(f"{a}.{g}_a_proj", dim, d)
                linear(f"{a}.{g}_b_proj", width, dim)
            linear(f"{a}.b_proj", heads, d)
            linear(f"{a}.o_proj", d, width)
            normal(f"{a}.A_log", (heads,), 0.5)
            normal(f"{a}.dt_bias", (width,), 1.0)
            near_one(f"{a}.o_norm.weight", dim)
        else:
            h, q, v = t["num_attention_heads"], t["qk_nope_head_dim"], t["v_head_dim"]
            linear(f"{a}.q_a_proj", t["q_lora_rank"], d)
            near_one(f"{a}.q_a_layernorm.weight", t["q_lora_rank"])
            linear(f"{a}.q_b_proj", h * q, t["q_lora_rank"], 2.0)
            linear(f"{a}.kv_a_proj_with_mqa", t["kv_lora_rank"], d)
            near_one(f"{a}.kv_a_layernorm.weight", t["kv_lora_rank"])
            linear(f"{a}.kv_b_proj", h * (q + v), t["kv_lora_rank"], 2.0)
            linear(f"{a}.o_proj", d, h * v)
            i, n = f"{a}.indexer", t["index_head_dim"]
            linear(f"{i}.wq_b", t["index_n_heads"] * n, t["q_lora_rank"])
            linear(f"{i}.wk", n, d)
            near_one(f"{i}.k_norm.weight", n)
            normal(f"{i}.k_norm.bias", (n,), 0.2)
            linear(f"{i}.weights_proj", t["index_n_heads"], d)
            normal(f"{i}.index_kpool_compress_ape", (t["index_kpool"], n), 0.5)
            normal(f"{i}.index_kpool_compress_gate", (n, d), 0.5)
        m = f"{p}.mlp"
        if t["mlp_layer_types"][layer] == "dense":
            swiglus = {m: t["intermediate_size"]}
        else:
            inner = t["moe_intermediate_size"]
            swiglus = {f"{m}.experts.{e}": inner for e in range(t["n_routed_experts"])}
            swiglus[f"{m}.shared_experts"] = inner * t["n_shared_experts"]
            linear(f"{m}.gate", t["n_routed_experts"], d, 2.0)
            normal(f"{m}.gate.e_score_correction_bias", (t["n_routed_experts"],), 0.1)
        for name, inner in swiglus.items():
            linear(f"{name}.gate_proj", inner, d, 2.0)
            linear(f"{name}.up_proj", inner, d, 2.0)
            linear(f"{name}.down_proj", d, inner)
    return out


def stored(name, value, dtype):
    """As a checkpoint of `dtype` stores it: what the authors' code keeps in `f32` stays so."""
    kept = reference.Glm5NextPreTrainedModel._keep_in_fp32_modules_strict
    return value if any(part in name for part in kept) else value.to(dtype)


def record(model, values, step, exact, exact_cache):
    """Hooks that save what each stage makes in step `step`. `exact` is the model in `f32`, for the attention layers: it gets
    the same inputs and reads the same keys, and has its own cache."""
    handles = []

    def save(name, value):
        values[f"{step}.{name}"] = value.detach().squeeze(0).contiguous().clone()

    def hook(module, name, pick):
        def run(_module, args, out):
            for part, value in pick(args, out).items():
                save(f"{name}.{part}", value)
        handles.append(module.register_forward_hook(run))

    def choices(indexer, i):
        """Saves the scores that the indexer calls `topk` on, and the keys that it returns."""
        found, topk = [], torch.Tensor.topk

        def before(_module, _args):
            def capture(self, *rest, **named):
                found.append(self)
                return topk(self, *rest, **named)
            torch.Tensor.topk = capture

        def after(_module, _args, keys):
            torch.Tensor.topk = topk
            [scores] = found
            assert torch.isfinite(scores).all()
            save(f"{i}.0.scores", scores)
            save(f"{i}.0.keys", keys)
        handles.append(indexer.register_forward_pre_hook(before))
        handles.append(indexer.register_forward_hook(after, always_call=True))

    def attention(module, i, wide):
        recurrent = isinstance(module, reference.Glm5NextTextLinearAttention)
        cache = "cache_params" if recurrent else "past_key_values"

        def run(_module, _args, kwargs, out):
            save(f"{i}.0.output", out if recurrent else out[0])
            if not recurrent:
                keys = values[f"{step}.{i}.0.keys"][None]
                wide.indexer.forward = lambda **_: keys
            out = wide(hidden_states=kwargs["hidden_states"].float(), attention_mask=kwargs["attention_mask"], **{cache: exact_cache})
            save(f"{i}.0.exact", out if recurrent else out[0])
        handles.append(module.register_forward_hook(run, with_kwargs=True))

    text = model.model.language_model
    for i, layer in enumerate(text.layers):
        for part, hc, norm in [("0", layer.attn_hc, layer.input_layernorm), ("1", layer.ffn_hc, layer.post_attention_layernorm)]:
            hook(hc, f"{i}.{part}", lambda a, o: {"streams": a[0], "post": o[0], "comb": o[1]})
            hook(norm, f"{i}.{part}", lambda a, o: {"input": o})
        attention(layer.self_attn, i, exact.model.language_model.layers[i].self_attn)
        hook(layer.mlp, f"{i}.1", lambda a, o: {"output": o})
        hook(layer, f"{i}", lambda a, o: {"streams": o[0]})
        if isinstance(layer.mlp, reference.Glm5NextTextMoE):
            hook(layer.mlp.gate, f"{i}.1", lambda a, o: {"logits": o[0], "weights": o[1], "experts": o[2].to(torch.int32)})
            hook(layer.mlp.experts, f"{i}.1", lambda a, o: {"routed": o})
            hook(layer.mlp.shared_experts, f"{i}.1", lambda a, o: {"shared": o})
        indexer = getattr(layer.self_attn, "indexer", None)
        if indexer is not None:
            choices(indexer, i)
    hook(text.norm, "merge", lambda a, o: {"row": o})
    hook(model.lm_head, "head", lambda a, o: {"logits": o})
    return handles


def clear(scores, k):
    """Whether the best `k` of every row are further from the rest than `MARGIN`, relative to the row's largest score. Scores that
    can't be chosen are the lowest `f32`."""
    assert scores.dtype == torch.float32 and torch.isfinite(scores).all()
    for row in scores.reshape(-1, scores.shape[-1]):
        row = row[row > torch.finfo(torch.float32).min].sort(descending=True).values
        if len(row) > k and not row[k - 1] - row[k] > MARGIN * row.abs().max():
            return False
    return True


def check_margins(case, values, text):
    """`f32` cases have no choice that a last digit could change."""
    for name, value in values.items():
        if name.endswith(".scores"):
            assert clear(value, text["index_topk"] // text["index_kpool"]), (case, name)
        elif name.endswith(".1.logits"):
            bias = values[f"w.{PREFIX}layers.{name.split('.')[1]}.mlp.gate.e_score_correction_bias"]
            assert clear(value.sigmoid() + bias, text["num_experts_per_tok"]), (case, name)


def run(case, seed, dtype, prompt, changed):
    text = TEXT | changed
    config = {"model_type": "glm5_next", "architectures": ["Glm5NextForConditionalGeneration"], "text_config": text,
              "vision_config": VISION, "dtype": str(dtype).removeprefix("torch.")}
    checkpoint = {name: stored(name, value, dtype) for name, value in weights(seed, text).items()}
    with tempfile.TemporaryDirectory() as folder:
        (Path(folder) / "config.json").write_text(json.dumps(config))
        save_file(checkpoint, Path(folder) / "model.safetensors", {"format": "pt"})
        model, info = Glm5NextForConditionalGeneration.from_pretrained(
            folder, dtype=dtype, attn_implementation="eager", experts_implementation="eager", output_loading_info=True)
    # The vision part has no weights here. Everything else must come from the checkpoint.
    missing = [k for k in info["missing_keys"] if "visual" not in k and "vision" not in k]
    assert not missing and not info["unexpected_keys"] and not info["mismatched_keys"], info
    model.eval()

    rng = np.random.default_rng(seed + 100)
    tokens = torch.from_numpy(rng.integers(0, text["vocab_size"], prompt + DECODED)).long()
    values = {f"w.{name}": value for name, value in checkpoint.items()}
    exact = copy.deepcopy(model).float()
    cache, exact_cache = (DynamicCache(config=model.config.text_config) for _ in range(2))
    steps = [tokens[:prompt], *tokens[prompt:].split(1)]
    with torch.no_grad():
        for step, ids in enumerate(steps):
            values[f"{step}.tokens"] = ids.to(torch.int32)
            handles = record(model, values, step, exact, exact_cache)
            model(input_ids=ids[None], past_key_values=cache, use_cache=True)
            for handle in handles:
                handle.remove()
    if dtype == torch.float32:
        check_margins(case, values, text)
    save_file(values, HERE / f"reference_{case}.safetensors", {"config": json.dumps(config)})

for case, settings in CASES.items():
    run(case, *settings)
