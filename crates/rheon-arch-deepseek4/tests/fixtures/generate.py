# /// script
# requires-python = "==3.12.*"
# dependencies = [
#     "torch==2.15.0", "numpy==2.5.5", "safetensors==0.8.0", "sympy==1.14.0", "pillow==12.3.0", "tqdm==4.70.1",
#     "huggingface_hub>=1,<2", "tokenizers==0.23.2",
# ]
# ///
"""Writes the fixtures of `rheon-arch-deepseek4`'s tests from DeepSeek-V4.1's public code.

    uv run generate.py                                  # the made-up tokenizer, n-grams and model
    DEEPSEEK_V41_TOKENIZER=.../tokenizer.json uv run generate.py   # and the checkpoint's own map

The authors' code comes from `rheon-quant-fp`'s `reference.py`, its kernels replaced by `kernels.py`. It writes:

- `tokenizer.json`: a made-up byte-level BPE: the begin, end and pad tokens at 0, 1 and 2, every byte, and tokens that normalize
  alike (" the", "the", "THE"), a lone space, white space runs, an accented letter, and a lone byte of a longer character; " the" is
  also a special token, its content spelled as the vocabulary spells it;
- `ngrams.safetensors`:
  - `map`, `count`: `build_compressed_token_map` of that tokenizer;
  - `multipliers`, `sizes`, `offsets`: `NgramHashState`'s, for n-grams of 2 and 3 tokens, 2 heads, before layers 1 and 3;
  - `tokens`, `ids`: a prompt holding a real pad and tokens that map alike, then one token at a time, and each row's hash ids;
  - `x`, `out`, and the part's weights in the checkpoint's form (`layers.1.engram.*`): the authors' `Engram` of 4 streams of 64
    on those rows, a prompt and then a token at a time, some streams zero;
- `numpy.safetensors`: `compute_hash_multipliers`' draws for layers of three vocabularies, and numpy's `integers` below bounds of
  each way it draws, some drawn again (`draws.*`);
- `real.safetensors`, if the checkpoint's `tokenizer.json` is given: its map and count, and the multipliers of layers 1 and 14;
- `model.safetensors`, `model.json`: a made-up model of every kind of layer, in the checkpoint's form and with its settings' keys
  (checked against the checkpoint's `config.json`, `DEEPSEEK_V41_CONFIG` or the pinned revision's), which the reference runs as the
  authors' `convert.py` makes it;
- `model_run.safetensors`: that model run on a prompt, then a token at a time: every row's logits; each layer's streams, the logits
  the head reads of them, its attention's input, window rows, heads' values before the output rounds them, and output; each
  index's scores and picks (as places among the entries); the candidates; each source's entries and index keys;
- `model_run_f32.safetensors`: the same run, the attention's weights kept in `f32` as rheon's read keeps them rather than rounded to
  `bf16` before their product with the values: every row's logits, and each layer's logits, attention's input and output.
"""

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import safe_open, save_file

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1].parent / "rheon-quant-fp" / "tests" / "fixtures"))
from reference import REPO, REVISION, folder, load  # noqa: E402

model, convert = load()
sys.path.insert(0, str(folder()))
import engram  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

torch.set_default_dtype(torch.bfloat16)
g = torch.Generator().manual_seed(4111)


class Shim:
    """What `build_compressed_token_map` reads of a tokenizer."""

    def __init__(self, backend):
        self.backend_tokenizer = backend

    def __len__(self):
        return self.backend_tokenizer.get_vocab_size(with_added_tokens=True)


def byte_chars():
    """GPT-2's map of bytes to characters."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def made_up_tokenizer() -> str:
    chars = byte_chars()
    vocab = {}
    for b in range(256):
        vocab[chars[b]] = 3 + b
    spell = lambda text: "".join(chars[b] for b in text.encode())  # noqa: E731
    merges = []
    for left, right in [
        (" ", "t"), (" t", "h"), (" th", "e"), ("t", "h"), ("th", "e"), ("T", "H"), ("TH", "E"), (" ", " "), ("\n", "\n"),
        ("é", "t"), ("c", "a"), ("ca", "f"), ("caf", "é"), ("C", "A"), ("CA", "F"), ("CAF", "É"),
    ]:
        merged = left + right
        if spell(left) not in vocab:
            vocab[spell(left)] = len(vocab) + 3
        if spell(right) not in vocab:
            vocab[spell(right)] = len(vocab) + 3
        merges.append(f"{spell(left)} {spell(right)}")
        vocab.setdefault(spell(merged), len(vocab) + 3)
    specials = ["<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "<｜▁pad▁｜>"]
    added = [
        {"id": i, "content": s, "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True}
        for i, s in enumerate(specials)
    ]
    # A special token also in the vocabulary, its content spelled byte-level: its decoder's text is " the".
    added.append({**added[0], "id": vocab[spell(" the")], "content": spell(" the")})
    document = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added,
        "normalizer": None,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": True},
        "post_processor": None,
        "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True},
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": False,
            "vocab": vocab,
            "merges": merges,
        },
    }
    return json.dumps(document, ensure_ascii=False, indent=1)


def e4m3(shape, generator) -> torch.Tensor:
    """Made-up FP8 codes, of every finite magnitude and both signs."""
    codes = torch.randint(0, 255, shape, generator=generator, dtype=torch.int32)
    codes = torch.where((codes & 0x7F) == 0x7F, codes - 1, codes)
    return codes.to(torch.uint8).view(torch.float8_e4m3fn)


def e8m0(shape, generator, low=118, high=126) -> torch.Tensor:
    return torch.randint(low, high, shape, generator=generator, dtype=torch.int32).to(torch.uint8).view(torch.float8_e8m0fnu)


def fp8_linear(linear, generator):
    """Made-up weights of an FP8 `Linear`, its scales per 32 × 32 block."""
    linear.weight.data = e4m3(linear.weight.shape, generator)
    linear.scale.data = e8m0(linear.scale.shape, generator)
    linear.weight.scale = linear.scale


# The made-up tokenizer and its map.
text = made_up_tokenizer()
(HERE / "tokenizer.json").write_text(text)
backend = Tokenizer.from_str(text)
token_map, count = engram.build_compressed_token_map(Shim(backend))
out = {"map": torch.tensor(token_map, dtype=torch.int32), "count": torch.tensor([count], dtype=torch.int32)}

# N-grams before layers 1 and 3 of a model of 4 streams of 64.
vocab = len(Shim(backend))
args = model.ModelArgs(
    vocab_size=vocab,
    dim=64,
    hc_mult=4,
    max_batch_size=1,
    max_seq_len=64,
    engram_layer_ids=(1, 3),
    engram_max_ngram_size=3,
    engram_n_heads=2,
    engram_head_dim=32,
    engram_vocab_size=50,
    engram_compressed_vocab_size=count,
    engram_pad_id=2,
)
primes = engram.EngramLayout.from_args(args).primes
rows = tuple(sum(p for per_ngram in layer for p in per_ngram) for layer in primes)
args.engram_num_embeddings = rows
layout = engram.EngramLayout.from_args(args)
hashes = engram.NgramHashState(args, layout, Shim(backend))
out["multipliers"] = hashes.multipliers.clone()
out["sizes"] = hashes.primes.flatten(1).clone()
out["offsets"] = hashes.offsets.clone()
out["fill"] = torch.tensor([hashes.pad_id], dtype=torch.int32)

# A prompt with a real pad, " the" and "THE" (which map alike), then a token at a time.
encode = lambda s: backend.encode(s, add_special_tokens=False).ids  # noqa: E731
prompt = [0] + encode(" the cafe") + [2] + encode(" THE  é") + encode("the")
after = encode(" CAFÉ") + [1]
tokens = prompt + after
out["tokens"] = torch.tensor(tokens, dtype=torch.int32)
ids = [hashes(torch.tensor([prompt]), 0)]
for at, token in enumerate(after):
    ids.append(hashes(torch.tensor([[token]]), len(prompt) + at))
out["ids"] = torch.cat(ids, dim=1)[0].int()

# The part before layer 1, on streams some of which are zero.
part = engram.Engram if hasattr(engram, "Engram") else model.Engram
layer = part(args, 1, layout)
layer.embed.weight.data = e4m3(layer.embed.weight.shape, g)
layer.embed.scale.data = e8m0(layer.embed.scale.shape, g)
fp8_linear(layer.wkv, g)
layer.q_weight.data = 1 + torch.randn(layer.q_weight.shape, generator=g, dtype=torch.float32) / 4
layer.k_weight.data = 1 + torch.randn(layer.k_weight.shape, generator=g, dtype=torch.float32) / 4
x = (torch.randn(1, len(tokens), 4, 64, generator=g, dtype=torch.float32) * 2).to(torch.bfloat16)
x[0, 3, 1] = 0
x[0, len(prompt), 2] = 0
index = layout.layer_ids.index(1)
done = [layer(x[:, : len(prompt)], ids[0][:, :, index])]
for at in range(len(after)):
    row = len(prompt) + at
    done.append(layer(x[:, row : row + 1], ids[1 + at][:, :, index]))
out["x"] = x[0].clone()
out["out"] = torch.cat(done, dim=1)[0].clone()
for name, tensor in layer.state_dict().items():
    out[f"layers.1.engram.{name}"] = tensor.clone()
save_file({k: v.contiguous() for k, v in out.items()}, HERE / "ngrams.safetensors")


def rejected(seed: int, bound: int, count: int) -> int:
    """How many of numpy's bounded 64-bit draws were drawn again, by Lemire's method on PCG64."""
    bits = np.random.PCG64(np.random.SeedSequence(seed))
    m64 = (1 << 64) - 1
    excl, again = bound, 0
    for _ in range(count):
        while True:
            m = int(bits.random_raw()) * excl
            if (m & m64) >= ((m64 - (excl - 1)) % excl):
                break
            again += 1
    return again


# Known answers of numpy's draws: the multipliers of layers of each vocabulary, and draws of 9 below bounds of each way numpy draws.
numpy_out = {}
for vocab_size in [99092, 129280, 3]:
    for layer_id in [0, 1, 14, 3]:
        values = engram.compute_hash_multipliers((layer_id,), 4, vocab_size)
        numpy_out[f"multipliers.{layer_id}.{vocab_size}"] = values[0].clone()
# Bounds of each way numpy draws: none, 32 bits at a time (and redrawn: a quarter of the draws below 3 · 2^30), all 32 bits, 64 bits
# at a time (and redrawn: an eighth below 3 · 2^61).
highs = [1, 2, 12345, 3 * 2**30, 2**32 - 1, 2**32, 2**32 + 1, 3 * 2**61]
for high in highs:
    for seed in [0, 1, 2, 3, 10007]:
        draws = np.random.default_rng(seed).integers(0, high, size=9, dtype=np.int64)
        numpy_out[f"draws.{high}.{seed}"] = torch.tensor(draws)
assert rejected(1, 3 * 2**61, 9) + rejected(2, 3 * 2**61, 9) > 0, "no 64-bit draw is drawn again"
numpy_out["draws.highs"] = torch.tensor(highs, dtype=torch.int64)
save_file(numpy_out, HERE / "numpy.safetensors")

# The checkpoint's own map, if its tokenizer is given.
if path := os.environ.get("DEEPSEEK_V41_TOKENIZER"):
    real = Tokenizer.from_file(path)
    real_map, real_count = engram.build_compressed_token_map(Shim(real))
    save_file(
        {
            "map": torch.tensor(real_map, dtype=torch.int32),
            "count": torch.tensor([real_count], dtype=torch.int32),
            "multipliers": engram.compute_hash_multipliers((1, 14), 4, real_count),
        },
        HERE / "real.safetensors",
    )
print("written")

# A made-up model of every kind of layer, run as the authors run theirs: one prompt from place 0, then a token at a time.
#
# Layers: 0 and 1 a window only (n-grams before 1); 2 a source of entries pooled 2 to 1 and its index; 3 a reader of them; 4 a second
# source (n-grams before it), and 5 its reader; 6 a source of entries 1 to 1, its index and candidate blocks; 7 a reader; 8 an index
# in those candidates; 9 a reader. A window of 4 rows, 3 entries picked, 2 blocks of 2 entries candidates.
torch.manual_seed(0)
g = torch.Generator().manual_seed(9001)
margs = model.ModelArgs(
    max_batch_size=1,
    max_seq_len=64,
    dtype="fp8",
    expert_dtype="fp4",
    vocab_size=vocab,
    dim=64,
    moe_inter_dim=32,
    n_layers=10,
    n_mtp_layers=0,
    n_heads=4,
    n_routed_experts=4,
    n_shared_experts=1,
    n_activated_experts=2,
    score_func="sqrtsoftplus",
    route_scale=1.5,
    swiglu_limit=2.0,
    q_lora_rank=64,
    head_dim=64,
    rope_head_dim=16,
    norm_eps=1e-20,
    o_groups=2,
    o_lora_rank=32,
    window_size=4,
    compress_ratios=(0, 0, 2, 2, 2, 2, 1, 1, 1, 1),
    kv_source_layers=(2, 4, 6),
    index_source_layers=(2, 4, 6, 8),
    compress_rope_theta=160000.0,
    original_seq_len=16,
    rope_theta=10000.0,
    rope_factor=4,
    beta_fast=32,
    beta_slow=1,
    index_n_heads=8,
    index_head_dim=32,
    index_topk=3,
    candidate_source_layer=6,
    candidate_topk_blocks=2,
    candidate_block_size=2,
    hc_mult=4,
    hc_sinkhorn_iters=20,
    hc_eps=1e-6,
    engram_layer_ids=(1, 4),
    engram_max_ngram_size=3,
    engram_n_heads=2,
    engram_head_dim=32,
    engram_vocab_size=50,
    engram_pad_id=2,
    engram_compressed_vocab_size=count,
)
mprimes = engram.EngramLayout.from_args(margs).primes
margs.engram_num_embeddings = tuple(sum(p for per_ngram in layer for p in per_ngram) for layer in mprimes)
with model.set_dtype(torch.bfloat16):
    net = model.Transformer(margs, Shim(backend))


def bf16_like(shape, scale=1.0):
    return (torch.randn(shape, generator=g, dtype=torch.float32) * scale).to(torch.bfloat16)


checkpoint = {}
for name, module in net.named_modules():
    if isinstance(module, model.Linear):
        weight = module.weight
        if weight.dtype == torch.float8_e4m3fn:
            fp8_linear(module, g)
        elif weight.dtype == torch.float4_e2m1fn_x2:
            weight.data = torch.randint(0, 256, weight.shape, generator=g, dtype=torch.int32).to(torch.uint8).view(
                torch.float4_e2m1fn_x2
            )
            module.scale.data = e8m0(module.scale.shape, g, 120, 127)
            weight.scale = module.scale
        else:
            # `bf16` in the checkpoint; held as `f32` where the model computes in it.
            weight.data = bf16_like(weight.shape, 0.2).to(weight.dtype)
        if name.endswith("attn.wo_a"):
            # FP8 with blocks of 32 in the checkpoint; the authors' conversion makes it `bf16`.
            codes = e4m3(weight.shape, g)
            scales = e8m0(((weight.shape[0] + 31) // 32, (weight.shape[1] + 31) // 32), g)
            checkpoint[f"{name}.weight"], checkpoint[f"{name}.scale"] = codes, scales
for name, param in net.named_parameters():
    if name.endswith("norm.weight") or name.endswith("q_weight") or name.endswith("k_weight"):
        param.data = (1 + torch.randn(param.shape, generator=g, dtype=torch.float32) / 8).to(param.dtype)
    elif "hc_" in name and name.endswith("_fn"):
        param.data = torch.randn(param.shape, generator=g, dtype=torch.float32) / 8
    elif "hc_" in name:
        param.data = torch.randn(param.shape, generator=g, dtype=torch.float32) / 2
    elif name.endswith("attn_sink") or name.endswith("ffn.gate.bias"):
        param.data = torch.randn(param.shape, generator=g, dtype=torch.float32) / 2
    elif name == "embed.weight" or name.endswith("ffn.gate.weight"):
        param.data = bf16_like(param.shape)
    elif name == "head.weight":
        param.data = bf16_like(param.shape, 0.5).float()
    elif name.endswith("engram.embed.weight"):
        param.data = e4m3(param.shape, g)
    elif name.endswith("engram.embed.scale"):
        param.data = e8m0(param.shape, g)
for name, tensor in net.state_dict().items():
    if name in checkpoint or name.replace(".weight", ".scale") in checkpoint and name.endswith("wo_a.weight"):
        continue
    if tensor.dtype == torch.float32 and (name == "head.weight" or ".compressor.w" in name):
        tensor = tensor.to(torch.bfloat16)
    if tensor.dtype == torch.float4_e2m1fn_x2:
        tensor = tensor.view(torch.int8)
    checkpoint[name] = tensor.clone()
save_file({k: v.contiguous() for k, v in checkpoint.items()}, HERE / "model.safetensors")
# The model runs the checkpoint as the authors' conversion makes it.
with tempfile.TemporaryDirectory() as made, tempfile.TemporaryDirectory() as converted:
    shutil.copy(HERE / "model.safetensors", made)
    convert.main(made, converted, 1, "fp4")
    with safe_open(Path(converted) / "model0-mp1.safetensors", framework="pt") as f:
        state = {name: f.get_tensor(name) for name in f.keys()}
missing, unexpected = net.load_state_dict(state, strict=False)
assert not unexpected and all("freqs_cis" in m or "cache" in m for m in missing), (missing, unexpected)


def checkpoint_config() -> dict:
    if path := os.environ.get("DEEPSEEK_V41_CONFIG"):
        return json.loads(Path(path).read_text())
    from huggingface_hub import hf_hub_download

    return json.loads(Path(hf_hub_download(REPO, "config.json", revision=REVISION)).read_text())


# The settings in the checkpoint's own form, of every key it has.
a = margs
text = {
    "model_type": "deepseek_v41_text",
    "vocab_size": a.vocab_size,
    "hidden_size": a.dim,
    "moe_intermediate_size": a.moe_inter_dim,
    "num_hidden_layers": a.n_layers,
    "num_attention_heads": a.n_heads,
    "num_key_value_heads": 1,
    "head_dim": a.head_dim,
    "qk_rope_head_dim": a.rope_head_dim,
    "q_lora_rank": a.q_lora_rank,
    "o_lora_rank": a.o_lora_rank,
    "o_groups": a.o_groups,
    "hidden_act": "silu",
    "swiglu_limit": a.swiglu_limit,
    "rms_norm_eps": a.norm_eps,
    "attention_bias": False,
    "attention_dropout": 0.0,
    "initializer_range": 0.02,
    "use_cache": True,
    "tie_word_embeddings": False,
    "max_position_embeddings": a.max_seq_len,
    "rope_theta": a.rope_theta,
    "rope_scaling": {
        "rope_type": "yarn",
        "factor": a.rope_factor,
        "beta_fast": a.beta_fast,
        "beta_slow": a.beta_slow,
        "original_max_position_embeddings": a.original_seq_len,
    },
    "n_routed_experts": a.n_routed_experts,
    "n_shared_experts": a.n_shared_experts,
    "num_experts_per_tok": a.n_activated_experts,
    "scoring_func": a.score_func,
    "topk_method": "noaux_tc",
    "norm_topk_prob": True,
    "routed_scaling_factor": a.route_scale,
    "sliding_window": a.window_size,
    "compress_ratios": list(a.compress_ratios),
    "compress_rope_theta": a.compress_rope_theta,
    "kv_source_layer_ids": list(a.kv_source_layers),
    "index_source_layer_ids": list(a.index_source_layers),
    "index_n_heads": a.index_n_heads,
    "index_head_dim": a.index_head_dim,
    "index_topk": a.index_topk,
    "candidate_source_layer_id": a.candidate_source_layer,
    "candidate_topk_blocks": a.candidate_topk_blocks,
    "candidate_block_size": a.candidate_block_size,
    "hc_mult": a.hc_mult,
    "hc_sinkhorn_iters": a.hc_sinkhorn_iters,
    "hc_eps": a.hc_eps,
    "engram_layer_ids": list(a.engram_layer_ids),
    "engram_num_embeddings": list(a.engram_num_embeddings),
    "engram_max_ngram_size": a.engram_max_ngram_size,
    "engram_vocab_size": a.engram_vocab_size,
    "engram_n_heads": a.engram_n_heads,
    "engram_head_dim": a.engram_head_dim,
    "engram_pad_token_id": a.engram_pad_id,
    "engram_compressed_vocab_size": a.engram_compressed_vocab_size,
    "num_nextn_predict_layers": a.n_mtp_layers,
    "dspark_block_size": a.dspark_block_size,
    "dspark_noise_token_id": a.dspark_noise_token_id,
    "dspark_target_layer_ids": list(a.dspark_target_layer_ids),
    "dspark_markov_rank": a.dspark_markov_rank,
    "dspark_n_routed_experts": a.dspark_n_routed_experts,
    "dspark_num_experts_per_tok": a.dspark_n_activated_experts,
}
document = {
    "architectures": ["DeepseekV41ForCausalLM"],
    "model_type": "deepseek_v41",
    "dtype": "bfloat16",
    "bos_token_id": 0,
    "eos_token_id": 1,
    "pad_token_id": 2,
    "image_token_id": a.image_token_id,
    "quantization_config": {
        "quant_method": "fp8",
        "activation_scheme": "dynamic",
        "weight_block_size": [32, 32],
        "scale_fmt": "ue8m0",
        "expert_dtype": a.expert_dtype,
    },
    "text_config": text,
}
real = checkpoint_config()
assert set(text) == set(real["text_config"]), set(text) ^ set(real["text_config"])
assert set(document) - {"transformers_version"} <= set(real) - {"vision_config"}, set(document) ^ set(real)

# What each step records: every row's logits; each layer's streams and the logits the head reads of them; each index's picks and
# the candidates; each layer's window rows.
runs = {}
captured = {"windows": {}, "picks": {}, "scores": {}, "candidates": {}, "logits": []}
window_kv = model.Attention._window_kv


def recording_window(self, x, freqs, start_pos):
    kv, idxs = window_kv(self, x, freqs, start_pos)
    rows = kv if start_pos == 0 else self.window_kv_cache[:, start_pos % self.window_size].unsqueeze(1)
    captured["windows"].setdefault(self.layer_id, []).append(rows[0].clone())
    return kv, idxs


model.Attention._window_kv = recording_window
attention_forward = model.Attention.forward


def recording_attention(self, x, start_pos, *args):
    captured.setdefault("inputs", {}).setdefault(self.layer_id, []).append(x[0].clone())
    # The heads' values the grouped output reads, before they are rounded: the only rounding of rows of groups of heads.
    act_quant = model.act_quant

    def recording_act_quant(x, *quant_args, **kwargs):
        if x.dim() == 4:
            captured.setdefault("heads", {}).setdefault(self.layer_id, []).append(x[0].flatten(1).clone())
        return act_quant(x, *quant_args, **kwargs)

    model.act_quant = recording_act_quant
    try:
        out = attention_forward(self, x, start_pos, *args)
    finally:
        model.act_quant = act_quant
    captured.setdefault("outputs", {}).setdefault(self.layer_id, []).append(out[0].clone())
    return out


model.Attention.forward = recording_attention
indexer_forward = model.Indexer.forward


def recording_indexer(self, x, qr, latent, start_pos, offset):
    # The scores the picks are the best of: the input of the forward's last `topk`.
    topk, inputs = torch.Tensor.topk, []

    def recording_topk(scores, *args, **kwargs):
        inputs.append(scores)
        return topk(scores, *args, **kwargs)

    torch.Tensor.topk = recording_topk
    try:
        idxs = indexer_forward(self, x, qr, latent, start_pos, offset)
    finally:
        torch.Tensor.topk = topk
    captured["scores"].setdefault(self.layer_id, []).append(inputs[-1][0].float().clone())
    # As places among the entries: the authors' come after the window's.
    places = torch.where(idxs >= 0, idxs - offset, -1)
    captured["picks"].setdefault(self.layer_id, []).append(places[0].clone())
    return idxs


model.Indexer.forward = recording_indexer
for at, layer in enumerate(net.layers):
    if layer.attn.indexer is not None:
        layer.attn.indexer.layer_id = at
select = model.select_candidate_blocks


def recording_select(logits, lens, top, block):
    mask = select(logits, lens, top, block)
    captured["candidates"].setdefault("mask", []).append(mask[0].clone())
    return mask


model.select_candidate_blocks = recording_select
layer_rows = {}


def recording_layer(at):
    def hook(module, inputs, output):
        h, pre = output
        merged = net.norm(module.hc_pre(h, pre))
        logits = model.F.linear(merged.float(), net.head.weight)
        layer_rows.setdefault(at, []).append((h[0].clone(), logits[0].clone()))

    return hook


for at, layer in enumerate(net.layers):
    layer.register_forward_hook(recording_layer(at))
net.head.forward = lambda x, full_logits=True: model.F.linear(x.float(), net.head.weight)

mprompt = [0] + encode(" the cafe") + [2] + encode(" THE  é the cafe") + encode("the") + encode(" café") + [35, 35]
mafter = encode(" CAFÉ the") + [2, 1]
mtokens = mprompt + mafter
with torch.inference_mode():
    _, logits, _ = net(torch.tensor([mprompt]), 0)
    every = [logits[0]]
    for at, token in enumerate(mafter):
        _, logits, _ = net(torch.tensor([[token]]), len(mprompt) + at)
        every.append(logits[0])
runs["tokens"] = torch.tensor(mtokens, dtype=torch.int32)
runs["prompt"] = torch.tensor([len(mprompt)], dtype=torch.int32)
runs["logits"] = torch.cat(every).float()
for at, steps in layer_rows.items():
    runs[f"layers.{at}.streams"] = torch.cat([h for h, _ in steps])
    runs[f"layers.{at}.logits"] = torch.cat([l for _, l in steps]).float()
for at, steps in captured["windows"].items():
    runs[f"layers.{at}.window"] = torch.cat(steps)
for at, steps in captured["inputs"].items():
    runs[f"layers.{at}.input"] = torch.cat(steps)
for at, steps in captured["heads"].items():
    runs[f"layers.{at}.heads"] = torch.cat(steps)
for at, steps in captured["outputs"].items():
    runs[f"layers.{at}.output"] = torch.cat(steps)
for at, steps in captured["scores"].items():
    width = max(s.size(-1) for s in steps)
    padded = [torch.nn.functional.pad(s, (0, width - s.size(-1)), value=-torch.inf) for s in steps]
    runs[f"layers.{at}.scores"] = torch.cat(padded)



def ties(scores: torch.Tensor, picks: torch.Tensor, block: int = 1) -> list[int]:
    """Rows whose least picked score, of entries or of blocks of `block`, is also that of one left: where `topk` may break a tie as
    it likes. Entries scored -∞ (out of view, or out of the candidates) aren't eligible."""
    found = []
    for row, (score, picked) in enumerate(zip(scores, picks)):
        if block > 1:
            width = score.size(0)
            padded = torch.nn.functional.pad(score, (0, -width % block), value=-torch.inf)
            score = padded.unflatten(0, (-1, block)).amax(-1)
        kept = [int(p) for p in picked if p >= 0]
        if not kept:
            continue
        cutoff = min(float(score[p]) for p in kept)
        left = [float(s) for at, s in enumerate(score) if at not in kept and s > -torch.inf]
        if cutoff in left:
            found.append(row)
    return found


# No exact tie at a cutoff: the authors' `topk` breaks one as it likes, which no other code need follow.
for at, steps in captured["picks"].items():
    rows = ties(torch.cat([torch.nn.functional.pad(s, (0, 64 - s.size(-1)), value=-torch.inf) for s in captured["scores"][at]]),
                torch.cat([torch.nn.functional.pad(s, (0, 8 - s.size(-1)), value=-1) for s in steps]))
    assert not rows, f"layer {at}: ties at the cutoff in rows {rows}"
block, source = margs.candidate_block_size, margs.candidate_source_layer
for row, (score, mask) in enumerate(zip(captured["scores"][source], captured["candidates"]["mask"])):
    for scores, kept in zip(score, mask):
        seen = int((scores > -torch.inf).sum())
        blocks = [float(scores[b : min(b + block, seen)].max()) for b in range(0, seen, block)]
        newest = len(blocks) - 1
        held = [b for b in range(newest) if kept[b * block]]
        left = [blocks[b] for b in range(newest) if not kept[b * block]]
        assert not (held and min(blocks[b] for b in held) in left), f"a tie of candidate blocks in step {row}"
for at, steps in captured["picks"].items():
    width = max(s.size(-1) for s in steps)
    padded = [torch.nn.functional.pad(s, (0, width - s.size(-1)), value=-1) for s in steps]
    runs[f"layers.{at}.picks"] = torch.cat(padded).int()
if captured["candidates"]:
    width = max(s.size(-1) for s in captured["candidates"]["mask"])
    masks = [torch.nn.functional.pad(s, (0, width - s.size(-1)), value=False) for s in captured["candidates"]["mask"]]
    runs["layers.6.candidates"] = torch.cat(masks).to(torch.uint8)
for at, layer in enumerate(net.layers):
    attn = layer.attn
    if attn.is_kv_source:
        n = len(mtokens) // margs.compress_ratios[at]
        runs[f"layers.{at}.entries"] = attn.compress_kv_cache[0, :n].clone()
        runs[f"layers.{at}.keys"] = attn.indexer.k_cache[0, :n].clone()
save_file({k: v.contiguous() for k, v in runs.items()}, HERE / "model_run.safetensors")

# The same run, the attention's weights kept in `f32`, as rheon's read keeps them: what the model's code makes but for that rounding.
kernel = sys.modules["kernel"]
kernel.WEIGHTS_BF16 = False
layer_rows.clear()
for kept in captured.values():
    kept.clear()
with torch.inference_mode():
    _, logits, _ = net(torch.tensor([mprompt]), 0)
    every = [logits[0]]
    for at, token in enumerate(mafter):
        _, logits, _ = net(torch.tensor([[token]]), len(mprompt) + at)
        every.append(logits[0])
kernel.WEIGHTS_BF16 = True
exact = {"logits": torch.cat(every).float()}
for at, steps in layer_rows.items():
    exact[f"layers.{at}.logits"] = torch.cat([l for _, l in steps]).float()
for name in ["inputs", "outputs"]:
    for at, steps in captured[name].items():
        exact[f"layers.{at}.{name[:-1]}"] = torch.cat(steps)
save_file({k: v.contiguous() for k, v in exact.items()}, HERE / "model_run_f32.safetensors")
(HERE / "model.json").write_text(json.dumps(document, indent=1) + "\n")
print("model written")
