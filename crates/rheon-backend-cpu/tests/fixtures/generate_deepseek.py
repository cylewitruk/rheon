# /// script
# requires-python = "==3.12.*"
# dependencies = [
#     "torch==2.15.0", "numpy==2.5.5", "safetensors==0.8.0", "sympy==1.14.0", "pillow==12.3.0", "tqdm==4.70.1",
#     "huggingface_hub==2.6.0",
# ]
# ///
"""Writes `deepseek_pieces.safetensors`: the shared pieces that DeepSeek-V4.1 is built from, as its public code computes them.

    uv run generate_deepseek.py

The authors' code comes from `rheon-quant-fp`'s `reference.py`, its kernels replaced by `kernels.py`. The file holds:

- `rope.{yarn,plain}.freqs`: the frequencies `precompute_freqs_cis` makes for a head's last 64 channels, with YaRN (theta 1.6e5,
  factor 16, 65,536 positions, betas 32 and 1) and without (theta 1e4), read from the angles it makes at place 1;
- `{calibrate,check}.rope.*`: rows of 2 heads of 128 (`x`), their places, and `apply_rotary_emb` of their last 64 channels there with
  the YaRN frequencies, forward (`turned`) and inverse (`back`), of inputs drawn twice: one calibrated the comparisons' bounds, which
  were exact, and both are checked against them;
- `{calibrate,check}.pool.*`: `f32` projections of 8 rows (`values`, `gates`), and the compressor's pooling of pairs of them, rounded to
  bf16, before its norm (`out`), drawn the same two ways;
- `attend.*`: `sparse_attn` of 4 rows of 8 heads of 64 over one key-value head of 64, a window of 6 rows and 5 compressed entries
  concatenated, each row's picks of each (-1 where none), and a sink;
- `{calibrate,check}.hc.*`: hyper-connections of 4 streams of 16, the authors' `hc_mixes`, `hc_pre`, `hc_post` and `RMSNorm`: a
  sublayer's input mixed by the previous `pre` and normed, the first sublayer's by `[1, 0, 0, 0]`, the write-back of its `output`, and
  the head's rows by its own `pre`;
- `moe.*`: the authors' `MoE` of 8 bf16 experts and a shared one, limited at 10, on a route of unequal weights (`ids`, `weights`),
  each expert's matrices, the shared expert's output and the block's;
- `head.*`: `ParallelHead`'s f32 logits of bf16 rows (`x`) by a bf16 matrix (`weight`);
- `ngram.*`: the authors' `NgramHashState` of n-grams of 2 and 3 tokens, 2 heads each, on a made-up map of 40 token ids (`map`): its
  `multipliers`, table `sizes` and `offsets`, its `fill` (the pad, mapped), and the `ids` of a prompt holding real pads then one token
  more (`tokens`);
- `blocks.{logits,lens,keep}`: index scores of 7 rows over 37 entries, unreachable ones -∞, how many each row sees, and
  `select_candidate_blocks`' mask for the best 3 blocks of 8.
"""

import sys
import types
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1].parent / "rheon-quant-fp" / "tests" / "fixtures"))
import kernels  # noqa: E402
from reference import REVISION, load  # noqa: E402

model, _ = load()
torch.set_default_dtype(torch.bfloat16)
g = torch.Generator().manual_seed(237)
out = {}


def frequencies(**yarn):
    """The frequencies of `precompute_freqs_cis`, captured from the angles it hands `torch.polar` at place 1."""
    caught = {}
    polar = torch.polar

    def catch(magnitude, angles):
        caught["angles"] = angles
        return polar(magnitude, angles)

    torch.polar = catch
    try:
        table = model.precompute_freqs_cis.__wrapped__(64, 2, **yarn)
    finally:
        torch.polar = polar
    return table, caught["angles"][1].clone()


yarn = dict(original_seq_len=65536, base=160000.0, factor=16, beta_fast=32, beta_slow=1)
_, out["rope.yarn.freqs"] = frequencies(**yarn)
_, out["rope.plain.freqs"] = frequencies(original_seq_len=0, base=10000.0, factor=16, beta_fast=32, beta_slow=1)

# Rotation and pooling, of inputs drawn twice: `calibrate.*` calibrated the comparisons' bounds, `check.*` is checked against them too.
yarn_table = model.precompute_freqs_cis.__wrapped__(64, 70001, **yarn)
args = model.ModelArgs(dim=32, head_dim=16, compress_ratios=(2,), norm_eps=1e-20, max_batch_size=1)
for case, seed in [("calibrate", 1237), ("check", 237)]:
    g = torch.Generator().manual_seed(seed)
    # Rotation of the last 64 of 128 channels of 2 heads, at places far apart.
    places = torch.tensor([0, 1, 7, 1000, 70000])
    x = (torch.randn(1, len(places), 2, 128, generator=g, dtype=torch.float32) * 2).to(torch.bfloat16)
    turned = x.clone()
    model.apply_rotary_emb(turned[..., -64:], yarn_table[places])
    back = x.clone()
    model.apply_rotary_emb(back[..., -64:], yarn_table[places], inverse=True)
    out.update(
        {f"{case}.rope.x": x[0], f"{case}.rope.places": places.int(), f"{case}.rope.turned": turned[0], f"{case}.rope.back": back[0]}
    )

    # The compressor's pooling of pairs of rows, before its norm.
    with model.set_dtype(torch.float32):
        compressor = model.Compressor(args, 0)
    for weight in (compressor.wkv.weight, compressor.wgate.weight):
        weight.data = torch.randn(weight.shape, generator=g, dtype=torch.float32) * 0.5
    caught = {}
    compressor.norm.register_forward_pre_hook(lambda _, args: caught.setdefault("pooled", args[0].clone()))
    px = (torch.randn(1, 8, 32, generator=g, dtype=torch.float32) * 2).to(torch.bfloat16)
    compressor(px, 0)
    pf = px.float()
    out[f"{case}.pool.values"] = model.linear(pf, compressor.wkv.weight)[0].contiguous()
    out[f"{case}.pool.gates"] = model.linear(pf, compressor.wgate.weight)[0].contiguous()
    out[f"{case}.pool.out"] = caught["pooled"][0]

g = torch.Generator().manual_seed(337)

# Reading a window and compressed entries by picks, with a sink. The rows are at places 5 to 8; at a ratio of 2, the row at place
# `p` sees the entries below `(p + 1) // 2`.
heads, d = 8, 64
window = (torch.randn(6, d, generator=g, dtype=torch.float32) * 2).to(torch.bfloat16)
entries = (torch.randn(5, d, generator=g, dtype=torch.float32) * 2).to(torch.bfloat16)
queries = (torch.randn(1, 4, heads, d, generator=g, dtype=torch.float32)).to(torch.bfloat16)
sink = torch.randn(heads, generator=g, dtype=torch.float32)
window_picks = torch.tensor([[0, 1, 2, -1], [1, 2, 3, 4], [-1, -1, -1, -1], [2, 3, 4, 5]])
entry_picks = torch.tensor([[-1, -1, -1], [0, -1, -1], [-1, -1, -1], [1, 2, 3]])
kv = torch.cat([window, entries])[None]
idxs = torch.cat([window_picks, torch.where(entry_picks >= 0, entry_picks + len(window), -1)], dim=1)[None].int()
attended = kernels.sparse_attn(queries, kv, sink, idxs, d**-0.5)
out.update(
    {
        "attend.queries": queries[0],
        "attend.window": window,
        "attend.entries": entries,
        "attend.sink": sink,
        "attend.window_picks": window_picks.int(),
        "attend.entry_picks": entry_picks.int(),
        "attend.out": attended[0],
    }
)

# Candidate blocks: the best 3 blocks of 8 of 37 entries, each row seeing its own number of them.
lens = torch.tensor([0, 1, 8, 9, 30, 37, 25])
logits = torch.randn(7, 37, generator=g, dtype=torch.float32)
# The last row's newest block, partly visible, holds its lowest score: it is kept by its pin alone.
logits[6, 24] = -10.0
logits.masked_fill_(torch.arange(37) >= lens[:, None], -torch.inf)
keep = torch.stack([model.select_candidate_blocks(logits[r : r + 1], int(lens[r]), 3, 8)[0] for r in range(7)])
out.update({"blocks.logits": logits, "blocks.lens": lens.int(), "blocks.keep": keep.to(torch.uint8)})

# Hyper-connections of 4 streams of 16: a sublayer's mixes from the raw streams, its input mixed by the previous sublayer's `pre`
# and normed, its write-back, and the head's rows by the last `pre`; through the authors' `Block` methods on a stand-in.
hc = types.SimpleNamespace(norm_eps=1e-20, hc_mult=4, hc_sinkhorn_iters=20, hc_eps=1e-6)
for case, seed in [("calibrate", 1437), ("check", 437)]:
    g = torch.Generator().manual_seed(seed)
    rows, s, d = 5, 4, 16
    streams = (torch.randn(1, rows, s, d, generator=g, dtype=torch.float32) * 2).to(torch.bfloat16)
    fn = torch.randn(24, s * d, generator=g, dtype=torch.float32) * 0.1
    scale = torch.rand(3, generator=g, dtype=torch.float32) + 0.5
    base = torch.randn(24, generator=g, dtype=torch.float32) * 0.5
    previous = torch.rand(1, rows, s, generator=g, dtype=torch.float32)
    norm = model.RMSNorm(d, 1e-20)
    norm.weight.data = (torch.rand(d, generator=g, dtype=torch.float32) + 0.5).to(torch.bfloat16)
    output = (torch.randn(1, rows, d, generator=g, dtype=torch.float32) * 3).to(torch.bfloat16)
    pre, post, comb = model.Block.hc_mixes(hc, streams, fn, scale, base)
    entered = norm(model.Block.hc_pre(hc, streams, previous))
    following = model.Block.hc_post(hc, output, streams, post, comb)
    merged = norm(model.Block.hc_pre(hc, streams, pre))
    first = norm(model.Block.hc_pre(hc, streams, model.make_identity_pre_mix(streams, s)))
    out.update(
        {
            f"{case}.hc.streams": streams[0],
            f"{case}.hc.fn": fn,
            f"{case}.hc.scale": scale,
            f"{case}.hc.base": base,
            f"{case}.hc.previous": previous[0],
            f"{case}.hc.norm": norm.weight.data,
            f"{case}.hc.output": output[0],
            f"{case}.hc.pre": pre[0],
            f"{case}.hc.input": entered[0],
            f"{case}.hc.next": following[0],
            f"{case}.hc.merged": merged[0],
            f"{case}.hc.first": first[0],
        }
    )

# Experts of 32 wide and 16 inner in bf16, limited at 10, 8 routed and a shared one, on a route of 3 unequal weights a row: the
# authors' `MoE`, its router replaced by the route.
g = torch.Generator().manual_seed(537)
model.default_dtype = torch.bfloat16
margs = model.ModelArgs(
    dim=32, moe_inter_dim=16, n_routed_experts=8, n_activated_experts=3, n_shared_experts=1, swiglu_limit=10.0,
    expert_dtype=None, n_layers=1,
)
moe = model.MoE(0, margs)
for expert in [*moe.experts, moe.shared_experts]:
    for w in (expert.w1, expert.w2, expert.w3):
        w.weight.data = (torch.randn(w.weight.shape, generator=g, dtype=torch.float32) * 0.6).to(torch.bfloat16)
ids = torch.tensor([[3, 1, 6], [0, 7, 3], [5, 2, 4], [6, 2, 1]])
weights = torch.tensor([[0.7, 0.2, 0.1], [1.5, 0.25, 0.25], [0.05, 0.9, 1.05], [0.33, 0.33, 0.34]], dtype=torch.float32)
moe.gate.forward = lambda x, image_mask=None: (weights, ids)
mx = (torch.randn(4, 32, generator=g, dtype=torch.float32) * 3).to(torch.bfloat16)
out["moe.x"] = mx
out["moe.ids"] = ids.int()
out["moe.weights"] = weights
for e, expert in enumerate(moe.experts):
    for name in ("w1", "w2", "w3"):
        out[f"moe.experts.{e}.{name}"] = getattr(expert, name).weight.data
for name in ("w1", "w2", "w3"):
    out[f"moe.shared.{name}"] = getattr(moe.shared_experts, name).weight.data
out["moe.shared.y"] = moe.shared_experts(mx)
out["moe.y"] = moe(mx[None])[0]

# The head: f32 logits of bf16 rows, two of whose tokens' scores tie once rounded to bf16 but not in f32.
g = torch.Generator().manual_seed(637)
head = model.ParallelHead(12, 32)
w = (torch.randn(12, 32, generator=g, dtype=torch.float32)).to(torch.bfloat16)
hx = (torch.randn(3, 32, generator=g, dtype=torch.float32)).to(torch.bfloat16)
# Token 5's row is token 4's with its first weight one bf16 step up: their scores tie in bf16, not in f32.
w[5] = w[4]
w[5, 0] = (w[4, 0].float() * (1 + 2**-7)).to(torch.bfloat16)
head.weight.data = w.float()
logits = head(hx[None], full_logits=True)[0]
out.update({"head.x": hx, "head.weight": w, "head.logits": logits})

# N-gram ids: the authors' `NgramHashState` of n-grams of 2 and 3 tokens, 2 heads each, its table sizes from primes above 100, its
# multipliers from a compressed vocabulary of 30, a made-up map of 40 token ids onto it, and its pad (id 2) mapped; a prompt that holds
# a real pad, then one token decoded.
import engram  # noqa: E402

gargs = types.SimpleNamespace(
    engram_layer_ids=(1,), engram_max_ngram_size=3, engram_n_heads=2, engram_head_dim=4, engram_vocab_size=101,
    engram_num_embeddings=(1000,), engram_compressed_vocab_size=30, engram_pad_id=2, max_batch_size=1, max_seq_len=64,
)
layout = engram.EngramLayout.from_args(gargs)
token_map = [(t * 7 + 3) % 30 for t in range(40)]
state = engram.NgramHashState.__new__(engram.NgramHashState)
torch.nn.Module.__init__(state)
state.layout = layout
state.pad_id = token_map[gargs.engram_pad_id]
flat = [[p for per_ngram in layer for p in per_ngram] for layer in layout.primes]
state.register_buffer("primes", torch.tensor(layout.primes), persistent=False)
state.register_buffer("offsets", torch.tensor([list(np.cumsum([0, *sizes[:-1]])) for sizes in flat]), persistent=False)
state.register_buffer("multipliers", engram.compute_hash_multipliers(layout.layer_ids, 3, 30), persistent=False)
state.register_buffer("token_map", torch.tensor(token_map), persistent=False)
state.register_buffer("cache", torch.empty(1, 64, dtype=torch.int64), persistent=False)
prompt = torch.tensor([[5, 17, 2, 2, 33, 9, 2, 21]])
first = state(prompt, 0)[0, :, 0]
then = state(torch.tensor([[11]]), prompt.size(1))[0, :, 0]
out.update(
    {
        "ngram.map": torch.tensor(token_map, dtype=torch.int32),
        "ngram.multipliers": state.multipliers[0],
        "ngram.sizes": torch.tensor(flat[0], dtype=torch.int64),
        "ngram.offsets": state.offsets[0].to(torch.int64),
        "ngram.fill": torch.tensor([state.pad_id], dtype=torch.int32),
        "ngram.tokens": torch.cat([prompt[0], torch.tensor([11])]).int(),
        "ngram.ids": torch.cat([first, then]).int(),
    }
)

save_file(
    {k: v.contiguous() for k, v in out.items()},
    str(HERE / "deepseek_pieces.safetensors"),
    metadata={"revision": REVISION, "torch": torch.__version__},
)
