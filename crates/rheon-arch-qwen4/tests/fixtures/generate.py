# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.15.0", "transformers==5.26.0", "numpy", "safetensors"]
# ///
"""Made-up Qwen4s, of `qwen4_moe` and `qwen4`, run through their authors' public code, on the CPU, in bf16.

    uv run generate.py

Writes `{moe,dense}.safetensors` and `{moe,dense}.json` beside this file: the weights as the authors' checkpoints name and store them
(norms' weights as `w`, experts one by one, n-gram tables in 11 shards, the last shorter), the settings as a checkpoint's `config.json`
has them, the prompt `tokens`, and the logits of every row after the first `n` layers, `logits.{n}`; with experts, also the first layer's with picks not divided
by their sum, `logits.kept.1`. Four layers of 32: three of
gated delta attention and one of attention over the rows an index picks, of which a prompt of 26 rows sees more than it reads; n-grams
before the second and third layers (`moe`). The delta layers' rule is the authors' token-by-token one.

With experts, also the layer that guesses (`mtp.*`, as a checkpoint names it), run by the authors' `MtpModel` over the prompt's pairs
of the trunk's last streams and the token after: on a plain cache, whose index is causal (the authors' `MtpCache` counts its rows from
one, so that a pair's picks reach a later row). It records each pair's logits, `mtp.logits`, and the keys of each complete block of
its index, normed and turned, `mtp.pooled`.
"""

import json
import os
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np
import torch
from safetensors.torch import save_file
from transformers.cache_utils import DynamicCache
from transformers.modeling_layers import MtpModel
from transformers.models.qwen4 import modeling_qwen4 as dense_code
from transformers.models.qwen4.configuration_qwen4 import Qwen4TextConfig
from transformers.models.qwen4_moe import modeling_qwen4_moe as moe_code
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)

rng = np.random.default_rng(4)
# The layer that guesses' own, so that the others' weights stay as they were. Of a seed whose index has no tie at its budget's edge: the
# authors pick blocks with `topk`, whose order among equal scores is the implementation's.
guess_rng = np.random.default_rng(8)
TOKENS = 26
SHARDS = 11

COMMON = {
    "hidden_size": 32,
    "num_hidden_layers": 4,
    "layer_types": ["linear_attention"] * 3 + ["full_attention"],
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 4,
    "linear_key_head_dim": 8,
    "linear_value_head_dim": 8,
    "linear_conv_kernel_dim": 4,
    "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.5,
                        "mrope_section": [2, 1, 1], "mrope_interleaved": True},
    "hc_count": 4,
    "hc_lowrank": 8,
    "indexer_n_heads": 2,
    "indexer_kv_heads": 1,
    "indexer_head_dim": 12,
    "indexer_budget": 8,
    "indexer_compress_ratio": 4,
    "output_gate_type": "sigmoid",
    "vocab_size": 64,
    "rms_norm_eps": 1e-6,
    "hidden_act": "silu",
    "tie_word_embeddings": False,
    "eos_token_id": [5, 9],
    "dtype": "bfloat16",
}
KINDS = {
    "moe": (moe_code, moe_code.Qwen4MoeForCausalLM, Qwen4MoeTextConfig, "qwen4_moe", {
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 16,
        "shared_expert_intermediate_size": 24,
        "ple_layer_ids": [2, 3],
        "ple_embed_dim": 32,
        "ngram_vocab_size_base": 31,
        "make_ngram_vocab_size_divisible_by": 8,
        "seed": 7,
        "num_mtp_layers": 1,
    }),
    "dense": (dense_code, dense_code.Qwen4ForCausalLM, Qwen4TextConfig, "qwen4", {"intermediate_size": 48}),
}


def normal(shape, std, source=None):
    return torch.tensor((source or rng).normal(0.0, std, size=shape), dtype=torch.float32)


def fill(named, source=None):
    """Values of the made-up weights, as their names say, drawn from `source`, else the models'."""
    for name, param in named:
        if name.endswith("A_log") or name.endswith("dt_bias"):
            value = normal(param.shape, 0.5, source)
        elif name.endswith("conv1d.weight"):
            value = normal(param.shape, 0.4, source)
        elif name.endswith("linear_attn.norm.weight"):
            # Applied as it is.
            value = 1.0 + normal(param.shape, 0.3, source)
        elif "norm" in name:
            # Applied as `1 + w`: far from one, so that a missing one shows.
            value = normal(param.shape, 0.3, source)
        elif "embed_tokens" in name or "ngram_embedding" in name:
            value = normal(param.shape, 1.0, source)
        else:
            value = normal(param.shape, 0.6 / param.shape[-1] ** 0.5, source)
        param.copy_(value)


def stored(name, value, tensors):
    """`value` of parameter `name` into `tensors`, as the authors' checkpoints store it: experts one by one."""
    if name.endswith("mlp.experts.gate_up_proj"):
        gate, up = value.chunk(2, dim=1)
        for e in range(value.shape[0]):
            tensors[name.replace("gate_up_proj", f"{e}.gate_proj.weight")] = gate[e].contiguous()
            tensors[name.replace("gate_up_proj", f"{e}.up_proj.weight")] = up[e].contiguous()
        return
    if name.endswith("mlp.experts.down_proj"):
        for e in range(value.shape[0]):
            tensors[name.replace("down_proj", f"{e}.down_proj.weight")] = value[e].contiguous()
        return
    tensors[name] = value.contiguous()


# The layer that guesses' own tensors, as a checkpoint names them.
GUESS_NAMES = {
    "layers.0.enorm.": "mtp.pre_fc_norm_embedding.",
    "layers.0.hnorm.": "mtp.pre_fc_norm_hidden.",
    "layers.0.e_proj.": "mtp.fc_embedding.",
    "layers.0.h_proj.": "mtp.fc_hidden.",
    "layers.0.hyper_connection_mixer.": "mtp.hyper_connection_mixer.",
    "layers.0.mtp_block.": "mtp.layers.0.",
}


def guesses(model, tokens, tensors):
    """The layer that guesses over the prompt's pairs, as `MtpModel` runs it on a plain cache."""
    mtp = MtpModel(model, 1).eval()
    with torch.no_grad():
        own = [(name, param) for name, param in mtp.named_parameters() if name.startswith("layers.")]
        fill(own, guess_rng)
        mtp.layers.to(torch.bfloat16)
        for name, param in own:
            prefix = next(p for p in GUESS_NAMES if name.startswith(p))
            stored(GUESS_NAMES[prefix] + name[len(prefix):], param.detach(), tensors)
        # The trunk's streams after its last layer, before its last mix, as the authors' assisted generation reads them.
        out = model.model(tokens[None], output_hidden_states=True, tie_last_hidden_states=False)
        streams = out.hidden_states[-1]
        assert streams.shape[-1] == model.config.hidden_size * model.config.hc_count
        pairs = len(tokens) - 1
        cache = DynamicCache(config=mtp.config)
        pooled = []
        update = cache.update_compressed_states

        def keep(states, *args, **kwargs):
            out = update(states, *args, **kwargs)
            pooled.append(out)
            return out

        cache.update_compressed_states = keep
        places = torch.arange(1, pairs + 1)[None]
        hidden = mtp.forward_layer(0, streams[:, :pairs], places, cache, input_ids=tokens[None, 1:pairs + 1])
        tensors["mtp.logits"] = mtp._project_to_logits(hidden)[0].float().contiguous()
        blocks = pairs // model.config.indexer_compress_ratio
        tensors["mtp.pooled"] = pooled[-1][0, :blocks].float().contiguous()


def made_up(kind):
    code, model_class, config_class, model_type, own = KINDS[kind]

    def rule(query, key, value, g, beta, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=False,
             **kwargs):
        return code.torch_recurrent_gated_delta_rule(query, key, value, g=g, beta=beta, initial_state=initial_state,
                                                     output_final_state=output_final_state,
                                                     use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel)

    code.torch_chunk_gated_delta_rule = rule
    text = COMMON | own
    config = config_class(**text)
    model = model_class(config).float()
    with torch.no_grad():
        fill(model.named_parameters())
        model = model.to(torch.bfloat16)
        rotary = model.model.rotary_emb
        model.model.rotary_emb = type(rotary)(config)
        assert model.model.rotary_emb.inv_freq.dtype == torch.float32
        for layer in model.model.layers:
            if hasattr(layer, "linear_attn"):
                layer.linear_attn.A_log.data = normal(layer.linear_attn.A_log.shape, 0.5)
        model.eval()

    tokens = torch.tensor(rng.integers(0, text["vocab_size"], size=TOKENS))
    # End tokens inside, the first twice in a row.
    tokens[7] = tokens[8] = 5
    tokens[15] = 9
    tensors = {"tokens": tokens.to(torch.int32)}
    with torch.no_grad():
        layers = model.model.layers
        for n in range(1, len(layers) + 1):
            model.model.layers = layers[:n]
            model.config.num_hidden_layers = n
            tensors[f"logits.{n}"] = model(tokens[None], use_cache=False).logits[0].float().contiguous()
        model.model.layers = layers
        model.config.num_hidden_layers = len(layers)
        if kind == "moe":
            # The first layer again, its routers' picks not divided by their sum.
            model.model.layers = layers[:1]
            model.config.num_hidden_layers = 1
            layers[0].mlp.gate.norm_topk_prob = False
            tensors["logits.kept.1"] = model(tokens[None], use_cache=False).logits[0].float().contiguous()
            layers[0].mlp.gate.norm_topk_prob = True
            model.model.layers = layers
            model.config.num_hidden_layers = len(layers)

    # Parameters alone: the n-gram layers' hashes are buffers of `i64`, which they derive from the settings.
    for name, value in model.named_parameters():
        value = value.detach()
        if name.endswith("ngram_embedding.weight"):
            # In shards, the last shorter, as the authors' checkpoints keep them.
            rows = value.shape[0]
            chunk = rows // (SHARDS - 1)
            cuts = [i * chunk for i in range(SHARDS)] + [rows]
            for i in range(SHARDS):
                tensors[name.replace(".weight", f".shard_{i}.weight")] = value[cuts[i]:cuts[i + 1]].clone()
            # And whole, under another name, to check the shards against.
            tensors[name.replace("ngram_embedding.weight", "whole.weight")] = value.clone()
            continue
        stored(name, value, tensors)
    if kind == "moe":
        guesses(model, tokens, tensors)

    here = Path(__file__).parent
    save_file(tensors, str(here / f"{kind}.safetensors"))
    document = {"model_type": model_type, "text_config": text | {"model_type": f"{model_type}_text"}}
    (here / f"{kind}.json").write_text(json.dumps(document, indent=2) + "\n")
    if kind == "moe":
        # The authors' hash of each n-gram layer, to check ours against.
        for at, layer in enumerate(config.ple_layer_ids):
            embedding = model.model.layers[layer - 1].ple.ple_embedding
            print("hash", at, embedding.layer_multipliers.tolist(), embedding.head_vocab_sizes, embedding.head_offsets,
                  embedding.ngram_embedding.weight.shape[0])


for kind in KINDS:
    made_up(kind)
