# /// script
# requires-python = "==3.12.*"
# dependencies = ["torch==2.15.0", "transformers==5.22.2"]
# ///
"""Writes down which settings the model authors' public code knows, what it makes of some documents, and the
frequencies that it calculates from them.

    uv run generate.py

Writes `settings.json` beside this file: each setting with its default (if it has one), documents with what the code
read from them, after it calculated the frequencies, which changes some settings once more, and each table of
frequencies once.
"""

import copy
import inspect
import json
import re
from dataclasses import MISSING, fields
from itertools import product
from pathlib import Path

import torch
from transformers import GenerationConfig, LlamaConfig, PreTrainedConfig
from transformers.cache_utils import DynamicCache, get_layer_types_and_kwargs
from transformers.masking_utils import create_causal_mask
from transformers.modeling_rope_utils import RopeParameters, RotaryEmbeddingConfigMixin
from transformers.models.llama import modeling_llama
from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding

HERE = Path(__file__).parent

LLAMA3 = {"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0,
          "original_max_position_embeddings": 8192}
OLDER = {"type": "llama3", "factor": 32, "low_freq_factor": 2, "high_freq_factor": 5}
TWO_NAMES = {**LLAMA3, "type": "default", "factor": 4.0}

BASE = {"hidden_size": 64, "num_attention_heads": 4, "num_hidden_layers": 2, "vocab_size": 50, "intermediate_size": 96}
PLAIN = [
    {},
    BASE,
    {**BASE, "num_key_value_heads": 2},
    {**BASE, "num_key_value_heads": None, "head_dim": None},
    {**BASE, "head_dim": 32, "num_key_value_heads": 1},
    {**BASE, "hidden_act": "swish", "rms_norm_eps": 1e-5, "attention_bias": True},
    {**BASE, "mlp_bias": True, "tie_word_embeddings": True},
    {**BASE, "dtype": "bfloat16"},
    {**BASE, "torch_dtype": "float16"},
    {**BASE, "torch_dtype": "float16", "dtype": "float32"},
    {**BASE, "dtype": "half"},
    {**BASE, "torch_dtype": "float"},
    {**BASE, "num_hidden_layers": 0},
    {**BASE, "per_layer_config": {}},
    # A table without values is still there.
    {**BASE, "rope_scaling": {"factor": None}, "rope_parameters": LLAMA3},
    {**BASE, "rope_scaling": {"factor": None}, "rope_parameters": LLAMA3, "rope_theta": 3e5},
    {**BASE, "rope_scaling": {"colour": 1}, "rope_parameters": LLAMA3},
    {**BASE, "rope_theta": 16777217.0},
    # What a row reads.
    {**BASE, "is_causal": True, "sliding_window": None, "num_kv_shared_layers": 0},
    {**BASE, "is_causal": False},
    {**BASE, "is_causal": None},
    {**BASE, "layer_types": ["indexed_attention", "deepseek_sparse_attention"]},
    {**BASE, "layer_types": ["qwen_sparse_attention", "full_attention"], "sliding_window": 4},
    {**BASE, "sliding_window": 4},
    {**BASE, "attention_chunk_size": 4},
    {**BASE, "layer_types": ["full_attention", "full_attention"], "sliding_window": 4},
    {**BASE, "layer_types": ["full_attention", "attention"], "attention_chunk_size": 4},
    {**BASE, "layer_types": ["full_attention", "sliding_attention"], "sliding_window": 4},
    {**BASE, "layer_types": ["chunked_attention", "full_attention"], "attention_chunk_size": 4},
    {**BASE, "attention_dropout": 0.1, "pretraining_tp": 2, "rope_interleaved": True},
    # Plain frequencies are always those of whole heads.
    {**BASE, "partial_rotary_factor": 0.5},
    {**BASE, "rope_parameters": {"rope_theta": 100.0, "partial_rotary_factor": 0.5}},
]
# Each way to say how to rotate, alone and with the others.
ROPES = product([None, {}, LLAMA3, OLDER, TWO_NAMES, {"rope_theta": 5e5}, {"rope_theta": 6e5, "rope_type": "default"}],
                [None, {}, {**LLAMA3, "rope_theta": 1e6, "factor": 2.0}, {"rope_theta": 7e5}],
                [None, 9e5], [None, 4096], [None, 1000])


def documents():
    yield from PLAIN
    for scaling, parameters, theta, original, positions in ROPES:
        given = {"rope_scaling": scaling, "rope_parameters": parameters, "rope_theta": theta,
                 "original_max_position_embeddings": original, "max_position_embeddings": positions}
        yield {**BASE, **{name: value for name, value in given.items() if value is not None}}


def reads_all(config):
    """Whether each row reads all rows up to itself, also in later steps."""
    causal = getattr(config, "is_causal", True)
    config._attn_implementation = "eager"
    config.is_causal = causal
    ones = torch.ones(1, 2, config.hidden_size)
    mask = create_causal_mask(config=config, inputs_embeds=ones, attention_mask=None, past_key_values=None,
                              position_ids=torch.arange(2)[None])
    assert (mask is not None and bool((mask[0, 0, 0, 1] < 0).item())) == bool(causal)
    cache, kept = DynamicCache(config=config), [0]
    rows = lambda n: torch.ones(1, config.num_key_value_heads, n, config.head_dim)
    for layer in range(config.num_hidden_layers):
        cache.update(rows(6), rows(6), layer)
        kept.append(cache.update(rows(1), rows(1), layer)[0].shape[2])
    return bool(causal) and all(n == 7 for n in kept[1:])


def read(document):
    config = LlamaConfig(**copy.deepcopy(document))
    rotary = LlamaRotaryEmbedding(config)
    assert rotary.attention_scaling == 1.0
    rope = config.rope_parameters
    out = {name: getattr(config, name) for name in (
        "hidden_size", "vocab_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "head_dim",
        "intermediate_size", "rms_norm_eps", "attention_bias", "mlp_bias", "tie_word_embeddings")}
    out["dtype"] = None if config.dtype is None else str(config.dtype).removeprefix("torch.")
    out["theta"] = rope["rope_theta"]
    if rope["rope_type"] == "llama3":
        names = ("factor", "low_freq_factor", "high_freq_factor", "original_max_position_embeddings")
        out["llama3"] = [rope[name] for name in names]
    else:
        assert rope["rope_type"] == "default"
    out["reads_all"] = reads_all(config)
    table = [out["head_dim"], out["theta"], out.get("llama3")]
    return out, (json.dumps(table), rotary.inv_freq.double().tolist())


def popped(function):
    """Settings that `function` takes out of a document by name."""
    return re.findall(r'kwargs\.(?:pop|get)\(\s*"(\w+)"', inspect.getsource(function))


def settings():
    known = {}
    for field in fields(LlamaConfig):
        known[field.name] = None if field.default is MISSING else field.default
    for function in (PreTrainedConfig.__post_init__, RotaryEmbeddingConfigMixin.convert_rope_params_to_dict):
        known.update({name: None for name in popped(function) if name not in known})
    # Read by name where it's used, if a document has it.
    used = set(re.findall(r'hasattr\(self, "(\w+)"\)', inspect.getsource(RotaryEmbeddingConfigMixin.standardize_rope_params)))
    known.update({name: None for name in sorted(used) if name not in known})
    # Read of any model, or where a model has it.
    for source in (create_causal_mask, get_layer_types_and_kwargs, modeling_llama):
        used = re.findall(r'getattr\((?:self\.)?(?:layer_)?config, "(\w+)"', inspect.getsource(source))
        known.update({name: None for name in used if name not in known})
    known["is_causal"] = True  # if it is missing
    known["model_type"] = LlamaConfig.model_type
    return known


def main():
    generation = sorted(GenerationConfig._get_default_generation_params())
    rope = sorted({*RopeParameters.__annotations__, "type"})
    cases, tables = [], {}
    for document in documents():
        out, (table, frequencies) = read(document)
        cases.append({"given": document, "read": out})
        tables[table] = frequencies
    # Of real sizes.
    for real in ({"rope_theta": 5e5, **LLAMA3}, {"rope_theta": 5e5, **LLAMA3, "factor": 32.0}, {"rope_theta": 1e6}):
        _, (table, frequencies) = read({"hidden_size": 4096, "num_attention_heads": 32, "rope_parameters": real})
        tables[table] = frequencies
    tables = [{"of": json.loads(table), "frequencies": values} for table, values in tables.items()]
    made = {"settings": settings(), "rope": rope, "generation": generation, "documents": cases, "tables": tables}
    (HERE / "settings.json").write_text(json.dumps(made, indent=None, separators=(",", ":")) + "\n")
    print(len(made["settings"]), "settings", len(cases), "documents", len(tables), "tables")


main()
