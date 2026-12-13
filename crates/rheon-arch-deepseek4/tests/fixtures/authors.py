"""DeepSeek-V4.1's public code as this crate's fixture scripts run it: its modules (from `rheon-quant-fp`'s `reference.py`, the
kernels replaced by `kernels.py`), its settings in the checkpoint's form and back, and what a run of its model records.
"""

import json
import os
import sys
from pathlib import Path
from typing import NamedTuple

import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1].parent / "rheon-quant-fp" / "tests" / "fixtures"))
from reference import REPO, REVISION, folder, load  # noqa: E402

model, convert = load()
sys.path.insert(0, str(folder()))
import engram  # noqa: E402, F401


class Shim:
    """What `build_compressed_token_map` reads of a tokenizer."""

    def __init__(self, backend):
        self.backend_tokenizer = backend

    def __len__(self):
        return self.backend_tokenizer.get_vocab_size(with_added_tokens=True)


def checkpoint_config() -> dict:
    """The checkpoint's `config.json`: `DEEPSEEK_V41_CONFIG`'s, or the pinned revision's."""
    if path := os.environ.get("DEEPSEEK_V41_CONFIG"):
        return json.loads(Path(path).read_text())
    from huggingface_hub import hf_hub_download

    return json.loads(Path(hf_hub_download(REPO, "config.json", revision=REVISION)).read_text())


class Fixed(NamedTuple):
    """A setting the checkpoint holds as this value, of no `ModelArgs` field."""

    value: object


# The checkpoint's `config.json`, in its order: each setting's `ModelArgs` field, or its fixed value.
TEXT = {
    "model_type": Fixed("deepseek_v41_text"),
    "vocab_size": "vocab_size",
    "hidden_size": "dim",
    "moe_intermediate_size": "moe_inter_dim",
    "num_hidden_layers": "n_layers",
    "num_attention_heads": "n_heads",
    "num_key_value_heads": Fixed(1),
    "head_dim": "head_dim",
    "qk_rope_head_dim": "rope_head_dim",
    "q_lora_rank": "q_lora_rank",
    "o_lora_rank": "o_lora_rank",
    "o_groups": "o_groups",
    "hidden_act": Fixed("silu"),
    "swiglu_limit": "swiglu_limit",
    "rms_norm_eps": "norm_eps",
    "attention_bias": Fixed(False),
    "attention_dropout": Fixed(0.0),
    "initializer_range": Fixed(0.02),
    "use_cache": Fixed(True),
    "tie_word_embeddings": Fixed(False),
    "max_position_embeddings": "max_seq_len",
    "rope_theta": "rope_theta",
    "rope_scaling": {
        "rope_type": Fixed("yarn"),
        "factor": "rope_factor",
        "beta_fast": "beta_fast",
        "beta_slow": "beta_slow",
        "original_max_position_embeddings": "original_seq_len",
    },
    "n_routed_experts": "n_routed_experts",
    "n_shared_experts": "n_shared_experts",
    "num_experts_per_tok": "n_activated_experts",
    "scoring_func": "score_func",
    "topk_method": Fixed("noaux_tc"),
    "norm_topk_prob": "norm_topk_prob",
    "routed_scaling_factor": "route_scale",
    "sliding_window": "window_size",
    "compress_ratios": "compress_ratios",
    "compress_rope_theta": "compress_rope_theta",
    "kv_source_layer_ids": "kv_source_layers",
    "index_source_layer_ids": "index_source_layers",
    "index_n_heads": "index_n_heads",
    "index_head_dim": "index_head_dim",
    "index_topk": "index_topk",
    "candidate_source_layer_id": "candidate_source_layer",
    "candidate_topk_blocks": "candidate_topk_blocks",
    "candidate_block_size": "candidate_block_size",
    "hc_mult": "hc_mult",
    "hc_sinkhorn_iters": "hc_sinkhorn_iters",
    "hc_eps": "hc_eps",
    "engram_layer_ids": "engram_layer_ids",
    "engram_num_embeddings": "engram_num_embeddings",
    "engram_max_ngram_size": "engram_max_ngram_size",
    "engram_vocab_size": "engram_vocab_size",
    "engram_n_heads": "engram_n_heads",
    "engram_head_dim": "engram_head_dim",
    "engram_pad_token_id": "engram_pad_id",
    "engram_compressed_vocab_size": "engram_compressed_vocab_size",
    "num_nextn_predict_layers": "n_mtp_layers",
    "dspark_block_size": "dspark_block_size",
    "dspark_noise_token_id": "dspark_noise_token_id",
    "dspark_target_layer_ids": "dspark_target_layer_ids",
    "dspark_markov_rank": "dspark_markov_rank",
    "dspark_n_routed_experts": "dspark_n_routed_experts",
    "dspark_num_experts_per_tok": "dspark_n_activated_experts",
}
DOCUMENT = {
    "architectures": Fixed(["DeepseekV41ForCausalLM"]),
    "model_type": Fixed("deepseek_v41"),
    "dtype": Fixed("bfloat16"),
    "bos_token_id": Fixed(0),
    "eos_token_id": Fixed(1),
    "pad_token_id": Fixed(2),
    "image_token_id": "image_token_id",
    "quantization_config": {
        "quant_method": "dtype",
        "activation_scheme": Fixed("dynamic"),
        "weight_block_size": Fixed([32, 32]),
        "scale_fmt": Fixed("ue8m0"),
        "expert_dtype": "expert_dtype",
    },
    "text_config": TEXT,
}


def _written(spec, a):
    if isinstance(spec, Fixed):
        return spec.value
    if isinstance(spec, dict):
        return {key: _written(inner, a) for key, inner in spec.items()}
    value = getattr(a, spec)
    return list(value) if isinstance(value, tuple) else value


def _read(spec, value, into: dict):
    if isinstance(spec, dict):
        for key, inner in spec.items():
            _read(inner, value[key], into)
    elif isinstance(spec, str):
        into[spec] = tuple(value) if isinstance(value, list) else value


def settings(a) -> dict:
    """The checkpoint's `config.json` of `ModelArgs` `a`, vision's settings left out."""
    return _written(DOCUMENT, a)


def model_args(document: dict, **runtime):
    """The `ModelArgs` of `config.json` `document`, vision off; `runtime` sets the rest (`max_batch_size`, `max_seq_len`)."""
    values = {}
    _read(DOCUMENT, document, values)
    return model.ModelArgs(**(values | runtime))


# The layer whose indexer is running, for the candidates it keeps.
_indexing = [None]
# Where `record` records.
_sink = [None]


def _recording_window(window_kv):
    def recording(self, x, freqs, start_pos):
        kv, idxs = window_kv(self, x, freqs, start_pos)
        rows = kv if start_pos == 0 else self.window_kv_cache[:, start_pos % self.window_size].unsqueeze(1)
        _sink[0](self.layer_id, "window", rows[0].clone())
        return kv, idxs

    return recording


def _recording_attention(attention_forward):
    def recording(self, x, start_pos, *args):
        _sink[0](self.layer_id, "input", x[0].clone())
        # The heads' values the grouped output reads, before they are rounded: the only rounding of rows of groups of heads.
        act_quant = model.act_quant

        def recording_act_quant(x, *quant_args, **kwargs):
            if x.dim() == 4:
                _sink[0](self.layer_id, "heads", x[0].flatten(1).clone())
            return act_quant(x, *quant_args, **kwargs)

        model.act_quant = recording_act_quant
        try:
            out = attention_forward(self, x, start_pos, *args)
        finally:
            model.act_quant = act_quant
        _sink[0](self.layer_id, "output", out[0].clone())
        return out

    return recording


def _inputs_of(methods: list[str], call):
    """`call()`'s result, and of each of `methods` of `torch.Tensor`, the tensors it was called on during it."""
    originals, inputs = {m: getattr(torch.Tensor, m) for m in methods}, {m: [] for m in methods}

    def recording(method):
        def called(t, *args, **kwargs):
            inputs[method].append(t)
            return originals[method](t, *args, **kwargs)

        return called

    for method in methods:
        setattr(torch.Tensor, method, recording(method))
    try:
        return call(), inputs
    finally:
        for method, original in originals.items():
            setattr(torch.Tensor, method, original)


def _recording_indexer(indexer_forward):
    def recording(self, x, qr, latent, start_pos, offset):
        _indexing[0] = self.layer_id
        # The scores the picks are the best of: the input of the forward's last `topk`.
        idxs, inputs = _inputs_of(["topk"], lambda: indexer_forward(self, x, qr, latent, start_pos, offset))
        _sink[0](self.layer_id, "scores", inputs["topk"][-1][0].float().clone())
        # As places among the entries: the authors' come after the window's.
        places = torch.where(idxs >= 0, idxs - offset, -1)
        _sink[0](self.layer_id, "picks", places[0].clone())
        return idxs

    return recording


def _recording_select(select):
    def recording(logits, lens, top, block):
        mask = select(logits, lens, top, block)
        _sink[0](_indexing[0], "candidates", mask[0].clone())
        return mask

    return recording


def _recording_gate(gate_forward):
    def recording(self, x, image_mask=None):
        # The scores with the bias are `topk`'s input; without it, `gather`'s.
        (weights, indices), inputs = _inputs_of(["topk", "gather"], lambda: gate_forward(self, x, image_mask))
        _sink[0](self.layer_id, "router.biased", inputs["topk"][-1].clone())
        _sink[0](self.layer_id, "router.scores", inputs["gather"][-1].clone())
        _sink[0](self.layer_id, "experts", indices.int().clone())
        _sink[0](self.layer_id, "weights", weights.clone())
        return weights, indices

    return recording


def record(net, sink):
    """Has `net` record what it computes as `sink(layer, name, rows)`, the rows of a step of batch 0. Of each layer, in this order:
    its attention's `input`; `window` (its window rows); an index's `candidates` (the candidates' source's mask), `scores` (the input
    of its last `topk`) and `picks` (as places among the entries); `heads` (the heads' values before the grouped output rounds them);
    `output`; the router's `router.biased` and `router.scores` (its scores with and without the bias), `experts` and
    `weights`; then `streams` and the `logits` the head reads of them. Its head returns every row's logits. Records into the last
    `sink` given."""
    if _sink[0] is None:
        model.Attention._window_kv = _recording_window(model.Attention._window_kv)
        model.Attention.forward = _recording_attention(model.Attention.forward)
        model.Indexer.forward = _recording_indexer(model.Indexer.forward)
        model.select_candidate_blocks = _recording_select(model.select_candidate_blocks)
        model.Gate.forward = _recording_gate(model.Gate.forward)
    _sink[0] = sink
    for at, layer in enumerate(net.layers):
        if layer.attn.indexer is not None:
            layer.attn.indexer.layer_id = at
        layer.ffn.gate.layer_id = at
        layer.register_forward_hook(_recording_layer(net, at))
    net.head.forward = lambda x, full_logits=True: model.F.linear(x.float(), net.head.weight)


def _recording_layer(net, at):
    def hook(module, inputs, output):
        h, pre = output
        merged = net.norm(module.hc_pre(h, pre))
        logits = model.F.linear(merged.float(), net.head.weight)
        _sink[0](at, "streams", h[0].clone())
        _sink[0](at, "logits", logits[0].clone())

    return hook


def block_maxima(scores: torch.Tensor, block: int) -> torch.Tensor:
    """Each block of `block` entries' best score, the last block padded with -∞."""
    width = scores.size(-1)
    return torch.nn.functional.pad(scores, (0, -width % block), value=-torch.inf).unflatten(-1, (-1, block)).amax(-1)


def picked(scores: torch.Tensor, picks: torch.Tensor) -> torch.Tensor:
    """Which entries of `scores` the rows' `picks` (places, -1 for none) hold."""
    width = scores.size(-1)
    held = torch.zeros(*scores.shape[:-1], width + 1, dtype=torch.bool)
    return held.scatter_(-1, torch.where(picks >= 0, picks, width).long(), True)[..., :width]


def ties(scores: torch.Tensor, picks: torch.Tensor) -> list[int]:
    """Rows whose least picked score is also that of one left: where `topk` may break a tie as it likes. Entries scored -∞ (out of
    view, or out of the candidates) aren't eligible."""
    held = picked(scores, picks)
    cutoff = torch.where(held, scores, torch.inf).amin(-1, keepdim=True)
    left = ~held & (scores > -torch.inf)
    return ((left & (scores == cutoff)).any(-1) & held.any(-1)).nonzero().flatten().tolist()


def candidate_blocks(scores: torch.Tensor, mask: torch.Tensor, block: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Of each row of the candidates' source, its blocks' best scores and which it keeps, the pinned newest block apart: -∞ and not
    kept for it and for blocks out of view. `scores` are the source's, out of view -∞ after the seen ones."""
    maxima = block_maxima(scores, block)
    seen = (scores > -torch.inf).sum(-1, keepdim=True)
    at = torch.arange(maxima.size(-1))
    eligible = at < (seen - 1).div(block, rounding_mode="floor")
    kept = mask[..., ::block].bool() & eligible
    return torch.where(eligible, maxima, -torch.inf), kept


def block_ties(scores: torch.Tensor, mask: torch.Tensor, block: int) -> list[int]:
    """Rows of the candidates' source whose least kept block's score is also that of one left, the pinned newest block apart."""
    maxima, kept = candidate_blocks(scores, mask, block)
    cutoff = torch.where(kept, maxima, torch.inf).amin(-1, keepdim=True)
    left = ~kept & (maxima > -torch.inf)
    return ((left & (maxima == cutoff)).any(-1) & kept.any(-1)).nonzero().flatten().tolist()
