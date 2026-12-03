# /// script
# requires-python = "==3.12.*"
# dependencies = ["torch==2.15.0", "transformers==5.22.2", "numpy==2.5.5", "safetensors==0.8.0"]
# ///
"""Runs made-up Llamas through their authors' public code, on the CPU, and records every sublayer.

    uv run generate_models.py

Writes `model_{case}.safetensors` beside this file: the checkpoint under its public tensor names (`w.…`), its config, and for
each step the tokens and every value that the plan's stages make. In `bf16`, also what each part makes of the same inputs if
nothing between is rounded (`….exact`).
"""

import copy
import json
import os
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np
import torch
from safetensors.torch import save_file
from transformers import DynamicCache, LlamaConfig, LlamaForCausalLM
from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)

HERE = Path(__file__).parent
SMALL = {"hidden_size": 24, "intermediate_size": 40, "num_hidden_layers": 3, "num_attention_heads": 4, "vocab_size": 50,
         "rms_norm_eps": 1e-5}
LLAMA3 = {"rope_type": "llama3", "rope_theta": 5e5, "factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0,
          "original_max_position_embeddings": 16}
BIASED = {**SMALL, "num_key_value_heads": 2, "head_dim": 10, "attention_bias": True, "mlp_bias": True,
          "tie_word_embeddings": True, "rope_parameters": LLAMA3}
CASES = {
    # A case, its config, type and seed.
    "plain_f32": ({**SMALL, "num_key_value_heads": 1, "rope_theta": 1e4}, torch.float32, 1),
    "plain_bf16": ({**SMALL, "num_key_value_heads": 1, "rope_theta": 1e4}, torch.bfloat16, 1),
    "biased_f32": (BIASED, torch.float32, 2),
    "biased_bf16": (BIASED, torch.bfloat16, 2),
    # Limits were set on the others.
    "confirm_bf16": ({**SMALL, "num_key_value_heads": 4, "rope_parameters": LLAMA3}, torch.bfloat16, 3),
}
STEPS = [11, 1, 1, 6, 1]


def made_up(model, rng):
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            values = rng.standard_normal(tuple(parameter.shape)).astype(np.float32)
            if "norm" in name:
                values = 1 + 0.3 * values
            elif "embed" not in name and not name.endswith("bias"):
                values *= 1.3 / np.sqrt(parameter.shape[1])
            parameter.copy_(torch.from_numpy(values).to(parameter.dtype))


def attention(module, rotary, x):
    """What `module` makes of all rows of `x`, in `f64`. Angles are their `f32`s."""
    c, x = module.config, x.double()
    module = copy.deepcopy(module).double()
    heads = lambda values, n: values.view(len(x), n, module.head_dim).transpose(0, 1)
    q = heads(module.q_proj(x), c.num_attention_heads)
    k = heads(module.k_proj(x), c.num_key_value_heads)
    v = heads(module.v_proj(x), c.num_key_value_heads)
    angles = (torch.arange(len(x))[:, None].float() * rotary.inv_freq).double()

    def rotate(values):
        first, second = values.chunk(2, -1)
        return torch.cat((first * angles.cos() - second * angles.sin(), second * angles.cos() + first * angles.sin()), -1)

    groups = c.num_attention_heads // c.num_key_value_heads
    k, v = (values.repeat_interleave(groups, 0) for values in (rotate(k), v))
    later = torch.ones(len(x), len(x)).triu(1).bool()
    scores = (rotate(q) @ k.transpose(1, 2) * module.head_dim**-0.5).masked_fill(later, -torch.inf)
    return module.o_proj((scores.softmax(-1) @ v).transpose(0, 1).flatten(1))


def feed(module, x):
    """What `module` makes of `x`, in `f64`."""
    gate, up, down = (copy.deepcopy(part).double() for part in (module.gate_proj, module.up_proj, module.down_proj))
    return down(module.act_fn(gate(x)) * up(x))


def run(config, dtype, seed):
    rng = np.random.default_rng(seed)
    config = LlamaConfig(**config, dtype=str(dtype).removeprefix("torch."))
    config._attn_implementation = "eager"
    model = LlamaForCausalLM(config).to(dtype).eval()
    # A loaded model keeps these in f32, whatever its type. Converting the whole model doesn't.
    model.model.rotary_emb = LlamaRotaryEmbedding(config)
    assert model.model.rotary_emb.inv_freq.dtype == torch.float32
    made_up(model, rng)
    out, made = {}, {}

    def keep(name, tensor):
        made[name] = tensor.detach()[0].clone()

    def hook(module, name, inputs=None):
        def called(_, args, kwargs, output):
            if inputs:
                keep(inputs, args[0] if args else kwargs["hidden_states"])
            keep(name, output[0] if isinstance(output, tuple) else output)

        module.register_forward_hook(called, with_kwargs=True)

    hook(model.model.embed_tokens, "embedded")
    for at, layer in enumerate(model.model.layers):
        hook(layer.input_layernorm, f"{2 * at}.input")
        hook(layer.self_attn, f"{2 * at}.output")
        hook(layer.post_attention_layernorm, f"{2 * at + 1}.input", f"{2 * at}.streams")
        hook(layer.mlp, f"{2 * at + 1}.output")
        hook(layer, f"{2 * at + 1}.streams")
    hook(model.model.norm, "merged")
    cache = DynamicCache(config=config)
    history = [[] for _ in model.model.layers]
    for step, rows in enumerate(STEPS):
        tokens = torch.from_numpy(rng.integers(0, config.vocab_size, (1, rows)))
        made.clear()
        with torch.no_grad():
            scores = model(input_ids=tokens, past_key_values=cache, use_cache=True).logits
        keep("scores", scores)
        for at, layer in enumerate(model.model.layers if dtype == torch.bfloat16 else []):
            history[at].append(made[f"{2 * at}.input"])
            with torch.no_grad():
                exact = attention(layer.self_attn, model.model.rotary_emb, torch.cat(history[at]))[-rows:]
                made[f"{2 * at}.exact"] = exact.float()
                made[f"{2 * at + 1}.exact"] = feed(layer.mlp, made[f"{2 * at + 1}.input"].double()).float()
        out[f"{step}.tokens"] = tokens[0].to(torch.int32)
        out.update({f"{step}.{name}": value.contiguous() for name, value in made.items()})
    state = model.state_dict()
    if config.tie_word_embeddings:
        assert torch.equal(state.pop("lm_head.weight"), state["model.embed_tokens.weight"])
    out.update({f"w.{name}": value.contiguous().clone() for name, value in state.items()})
    return out, config


for case, (given, dtype, seed) in CASES.items():
    out, config = run(given, dtype, seed)
    given = {**given, "dtype": str(dtype).removeprefix("torch.")}
    save_file(out, HERE / f"model_{case}.safetensors", metadata={"config": json.dumps(given)})
    print(case, len(out))
