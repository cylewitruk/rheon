# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.15.0", "transformers==5.26.0", "numpy", "safetensors"]
# ///
"""Runs Qwen4's n-gram embeddings (`Qwen4ExpTextPLELayer`) through their authors' public code, on the CPU, with made-up values.

    uv run generate_ngrams.py

Writes `reference_ngrams.safetensors` beside this file. `ngrams.{dtype}.…`: the step's `tokens` (end tokens among them) and `streams`;
the hash, `multipliers`, table `sizes` and `offsets` (`i64`, stored as pairs of `i32`, low first); the weights: the `tables`, `key_proj.weight`, `value_proj.weight`,
the norms' weights as applied (`1 + w`, `f32`, a stream each), `key_norm`, `stream_norm`, `conv_norm`, and the convolution `conv`
(`f32`, `[streams · hidden, taps]`); each row's `ids`, each stream's `gate`, the layer's `delta` and the streams after it, `out`.
"""

import math
import os
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np
import torch
from safetensors.torch import save_file
from transformers.models.qwen4_exp import modeling_qwen4_exp as qwen
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)

rng = np.random.default_rng(3)
out = {}

END = 5
TOKENS = [3, 9, 1, 4, 1, 12, END, END, 2, 6, 5, 3, END, 5, 8, 9, 7, 9, 3, 2, 3, 8]
config = Qwen4ExpTextConfig(
    hidden_size=8,
    hc_count=4,
    vocab_size=40,
    ple_layer_ids=[2],
    ple_embed_dim=32,
    ngram_size=3,
    heads_per_ngram=8,
    ngram_vocab_size_base=30,
    eos_token_id=[END, 7],
)


def normal(shape, std, dtype=torch.float32):
    return torch.from_numpy((rng.standard_normal(shape) * std).astype(np.float32)).to(dtype)


def case(dtype):
    layer = qwen.Qwen4ExpTextPLELayer(config, 1, 0)
    for name, weight in layer.named_parameters():
        weight.copy_(normal(weight.shape, 0.3 if "norm" in name else 0.5))
    layer = layer.to(dtype)
    rows = len(TOKENS)
    tokens = torch.tensor(TOKENS)[None]
    streams = normal((1, rows, config.hc_count * config.hidden_size), 1.0, dtype)
    ids = []
    hook = layer.ple_embedding.ngram_embedding.register_forward_hook(lambda m, args, res: ids.append(args[0]))
    delta = layer(streams, tokens, None)
    hook.remove()

    # The gate, as the layer makes it.
    embeddings = layer.ple_embedding(tokens, None)
    key = layer.norm_key(layer.key_proj(embeddings)).unflatten(-1, (config.hc_count, config.hidden_size))
    query = layer.norm_query(streams).unflatten(-1, (config.hc_count, config.hidden_size))
    gate = (key * query).sum(dim=-1) / math.sqrt(config.hidden_size)
    gate = torch.sigmoid(gate.abs().clamp_min(1e-6).sqrt() * gate.sign())

    embedding = layer.ple_embedding
    name = f"ngrams.{str(dtype).removeprefix('torch.')}"
    tensors = {
        "tokens": tokens[0].to(torch.int32),
        "streams": streams[0],
        "multipliers": embedding.layer_multipliers.view(torch.int32),
        "sizes": embedding.ngram_heads_vocab_sizes.view(torch.int32),
        "offsets": embedding.ngram_heads_offsets.view(torch.int32),
        "tables": embedding.ngram_embedding.weight,
        "key_proj.weight": layer.key_proj.weight,
        "value_proj.weight": layer.value_proj.weight,
        "key_norm": 1.0 + layer.norm_key.weight.float(),
        "stream_norm": 1.0 + layer.norm_query.weight.float(),
        "conv_norm": 1.0 + layer.norm_conv.weight.float(),
        "conv": layer.conv1d.weight.squeeze(1).float(),
        "ids": ids[0][0].to(torch.int32),
        "gate": gate[0],
        "delta": delta[0],
        "out": (streams + delta)[0],
    }
    for key_, tensor in tensors.items():
        out[f"{name}.{key_}"] = tensor.detach().contiguous().clone()


with torch.no_grad():
    for dtype in (torch.float32, torch.bfloat16):
        case(dtype)
save_file(out, Path(__file__).parent / "reference_ngrams.safetensors")
print(len(out), "tensors")
