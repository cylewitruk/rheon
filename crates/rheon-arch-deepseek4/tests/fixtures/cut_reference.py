# /// script
# requires-python = "==3.12.*"
# dependencies = [
#     "torch==2.15.0", "numpy==2.5.5", "safetensors==0.8.0", "sympy==1.14.0", "pillow==12.3.0", "tqdm==4.70.1",
#     "huggingface_hub>=1,<2", "tokenizers==0.23.2",
# ]
# ///
"""Runs the authors' DeepSeek-V4.1 on a cut, a prompt's prefill, from `cut.py`'s reference directory.

    uv run cut_reference.py REFERENCE NAME OUT [--threads N] [--torch-order]

Builds the authors' model (`model.py`, its kernels replaced by `kernels.py`, as `generate.py` runs it) of the cut's settings, batch
one, caches sized to the prompt, vision and DSpark off; loads the conversion's weights and the prompt's gathered n-gram rows, each
original hash id mapped to its compact row just before `ParallelEngramEmbedding` reads it; runs one prefill of prompt NAME's ids.
By default every sum the authors' code leaves to torch's order, past the quantized products' kernels, is added as rheon's CPU adds it,
in order from +0 in `f32`: the hyper-connections' mixes and balancing (`ordered_mixes`), the RMS norms (`ordered_norm`), the products of
unquantized weights (`ordered_linear`), the grouped output's `wo_a` (`ordered_einsum`), the attention's scores, exponentials and values
(`ordered_sparse_attn`), the n-gram gate (`ordered_engram`), the compressors' pooling (`ordered_compressor`), the router
(`ordered_gate`), SwiGLU (`ordered_expert`) and the rotations (`ordered_freqs_cis`, `ordered_rotary`), with numpy's `exp`, `log1p`,
`sin` and `cos`, the system's, as rheon's CPU has them, and the window's picks as wide as the window (`ordered_window_idxs`); with `--torch-order`, as the authors' code has them. The index's scores, the
head's logits and the weighted sums of the hyper-connections' few streams (`hc_pre`, `hc_post`) keep torch's order.
Writes into OUT, each layer's as it ends:

- `layers.N.safetensors`: what `authors.record` records of layer N (`logits`, `streams`, `input`, `window`, `heads`, `output`;
  an index's `scores` and `picks`, the source's `candidates`; `router.biased`, `router.scores`, `experts`, `weights`), a source's
  `entries` and `keys`, and each cutoff's `eligible` and `excluded` counts by row: `blocks.*` (the candidates' blocks, the pinned
  newest apart), `entries.*` (an index's picks, of entries scored above -∞), `experts.*` (the router's, by biased scores);
- `logits.safetensors`: every row's `logits`, and the `tokens`;
- `run.json`: the arithmetic of its sums (`arithmetic`: `ORDERED` or `TORCH`), the rows at each cutoff
  where the least kept score ties one left (where `topk` picks as it likes), the elapsed time of the load and of the prefill, the
  peak resident memory, and torch's version and threads.

`cut_attend.py` runs a layer's attention again on this run's terms, with picks of rheon's.
"""

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import safe_open, save_file

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from authors import REVISION, Shim, block_ties, candidate_blocks, model, model_args, picked, record, ties  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402


def peak_gib() -> float:
    """The process's peak resident memory: `ru_maxrss` is bytes on macOS, KiB elsewhere."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 2**30 if sys.platform == "darwin" else peak / 2**20


def compact(embed, ids: torch.Tensor):
    """Has `embed` read compact rows: each original hash id becomes its place among `ids`."""
    forward = embed.forward

    def lookup(indices):
        places = torch.searchsorted(ids, indices.contiguous())
        assert (ids[places.clamp(max=len(ids) - 1)] == indices).all(), "a hash id the prompt's rows don't hold"
        return forward(places)

    embed.forward = lookup


def build(reference: Path, name: str):
    """The authors' model of the cut, its weights loaded, and the prompt's tokens."""
    document = json.loads((reference / "config.json").read_text())
    with safe_open(reference / "ngrams" / f"{name}.safetensors", framework="pt") as f:
        rows = {n: f.get_tensor(n) for n in f.keys()}
    tokens = rows.pop("tokens")
    args = model_args(document, max_batch_size=1, max_seq_len=len(tokens))
    args.engram_num_embeddings = tuple(len(rows.get(f"layers.{layer}.engram.ids", ())) for layer in args.engram_layer_ids)
    torch.set_default_dtype(torch.bfloat16)
    with model.set_dtype(torch.bfloat16):
        net = model.Transformer(args, Shim(Tokenizer.from_file(str(reference / "tokenizer.json"))))
    state, loaded = net.state_dict(), set()
    with torch.no_grad(), safe_open(reference / "model0-mp1.safetensors", framework="pt") as f:
        for n in f.keys():
            if n not in state:
                # The router's biases of image tokens; vision is off.
                assert n.endswith(".gate.bias_vl"), f"{n} has no place in the model"
                continue
            state[n].copy_(f.get_tensor(n))
            loaded.add(n)
        for n, rows_of in rows.items():
            if not n.endswith(".ids"):
                state[n].copy_(rows_of)
                loaded.add(n)
    left = {n for n in state if n not in loaded and "freqs_cis" not in n and "cache" not in n}
    assert not left, f"weights not loaded: {sorted(left)[:8]}"
    for layer in net.layers:
        if layer.engram is not None:
            compact(layer.engram.embed, rows[f"layers.{layer.layer_id}.engram.ids"])
    return net, args, tokens


F32 = np.float32


def ordered_dot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """`a` [rows, k] by `b` [n, k]: [rows, n], each product rounded to `f32` and added in channel order from +0."""
    a_t, b_t = np.ascontiguousarray(a.T, F32), np.ascontiguousarray(b.T, F32)
    acc = np.zeros((a.shape[0], b.shape[0]), F32)
    product = np.empty_like(acc)
    for k in range(a_t.shape[0]):
        np.multiply(a_t[k, :, None], b_t[k], out=product)
        np.add(acc, product, out=acc)
    return acc


def ordered_inv_rms(x: np.ndarray, eps: float) -> np.ndarray:
    """`x` [rows, k]: each row's `1 / sqrt(mean(x²) + eps)` in `f32`, the squares added in channel order from +0."""
    x_t = np.ascontiguousarray(x.T, F32)
    acc = np.zeros(x.shape[0], F32)
    square = np.empty_like(acc)
    for k in range(x_t.shape[0]):
        np.multiply(x_t[k], x_t[k], out=square)
        np.add(acc, square, out=acc)
    mean = acc / F32(x.shape[1])
    return F32(1) / np.sqrt(mean + F32(eps))


def ordered_sum(x: np.ndarray, axis: int) -> np.ndarray:
    """`x`'s sum over `axis` in `f32`, added in order from +0."""
    x = np.moveaxis(x, axis, -1)
    acc = np.zeros(x.shape[:-1], F32)
    for k in range(x.shape[-1]):
        acc = acc + x[..., k]
    return acc


def sigmoid(v: np.ndarray) -> np.ndarray:
    return F32(1) / (F32(1) + np.exp(-v))


def ordered_mixes(self, x, hc_fn, hc_scale, hc_base):
    """`Block.hc_mixes` as rheon's CPU computes it, every step in `f32`: the projection and inverse RMS of the flattened streams
    summed in channel order from +0, then the split and Sinkhorn balancing with numpy's exponentials and sums in order."""
    s, eps = self.hc_mult, F32(self.hc_eps)
    flat = x.flatten(2).float().numpy()
    rows = flat.reshape(-1, flat.shape[-1])
    m = ordered_dot(rows, hc_fn.detach().float().numpy()) * ordered_inv_rms(rows, self.norm_eps)[:, None]
    scale = hc_scale.detach().float().numpy()[np.minimum(np.arange(m.shape[-1]) // s, 2)]
    m = m * scale + hc_base.detach().float().numpy()
    pre = sigmoid(m[:, :s]) + eps
    post = F32(2) * sigmoid(m[:, s : 2 * s])
    comb = m[:, 2 * s :].reshape(-1, s, s)
    comb = np.exp(comb - comb.max(-1, keepdims=True))
    comb = comb / ordered_sum(comb, -1)[..., None] + eps
    comb = comb / (ordered_sum(comb, -2)[..., None, :] + eps)
    for _ in range(self.hc_sinkhorn_iters - 1):
        comb = comb / (ordered_sum(comb, -1)[..., None] + eps)
        comb = comb / (ordered_sum(comb, -2)[..., None, :] + eps)
    lead = flat.shape[:-1]
    return tuple(torch.from_numpy(np.ascontiguousarray(t)).reshape(*lead, *t.shape[1:]) for t in (pre, post, comb))


def ordered_norm(self, x):
    """`RMSNorm.forward` as rheon's CPU computes it: the mean of squares summed in channel order in `f32`, inverted as `1 / sqrt`."""
    dtype = x.dtype
    x = x.float()
    inv = ordered_inv_rms(x.reshape(-1, x.size(-1)).numpy(), self.eps)
    x = x * torch.from_numpy(inv).reshape(*x.shape[:-1], 1)
    return (self.weight * x).to(dtype)


def _np(t: torch.Tensor) -> np.ndarray:
    return t.detach().float().numpy()


def _bf16(a: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(a, F32)).to(torch.bfloat16)


_linear = model.linear


def ordered_linear(x, weight, bias=None):
    """`linear` as rheon's CPU computes it: a quantized weight's product as the authors' kernels have it; another's in `f32`, added in
    channel order from +0, rounded once to the input's type."""
    if weight.dtype in (torch.float8_e4m3fn, torch.float4_e2m1fn_x2):
        return _linear(x, weight, bias)
    assert bias is None
    rows = _np(x).reshape(-1, x.size(-1))
    out = torch.from_numpy(ordered_dot(rows, _np(weight))).to(x.dtype)
    return out.reshape(*x.shape[:-1], weight.size(0))


_einsum = torch.einsum


def ordered_einsum(equation, *operands):
    """The grouped output's `wo_a` as rheon's CPU computes it, each group's product in blocks of the inputs' 32 values, each block
    added in order from +0 in `f32` and the blocks added in order, rounded once to `bf16`; other products as torch has them."""
    if equation != "bsgd,grd->bsgr":
        return _einsum(equation, *operands)
    o, w = operands
    b, s, g, d = o.shape
    x = np.ascontiguousarray(_np(o).reshape(b * s, g, d).transpose(2, 0, 1))
    wt = np.ascontiguousarray(_np(w).transpose(2, 0, 1))
    acc = np.zeros((b * s, g, w.size(1)), F32)
    run, product = np.empty_like(acc), np.empty_like(acc)
    for start in range(0, d, 32):
        run.fill(0)
        for k in range(start, start + 32):
            np.multiply(x[k][:, :, None], wt[k][None], out=product)
            np.add(run, product, out=run)
        np.add(acc, run, out=acc)
    return _bf16(acc).reshape(b, s, g, -1)


def ordered_sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale):
    """`sparse_attn` as rheon's CPU computes it, every row at once: over blocks of 64 indices, each score's product and the block's sum of
    exponentials and of weighted values added in order from +0 in `f32`; numpy's exponentials, the weights rounded as the kernel's are."""
    kernel = sys.modules["kernel"]
    b, m, h, d = q.size()
    topk = topk_idxs.size(-1)
    out = torch.empty_like(q)
    scale = F32(softmax_scale)
    for bi in range(b):
        queries = np.ascontiguousarray(_np(q[bi]).transpose(2, 0, 1))
        keys = _np(kv[bi])
        top = np.full((m, h), -1e30, F32)
        total = np.zeros((m, h), F32)
        acc = np.zeros((m, h, d), F32)
        scores, product = np.empty((m, h, 64), F32), np.empty((m, h, 64), F32)
        values, weighted = np.empty((m, h, d), F32), np.empty((m, h, d), F32)
        for start in range(0, topk, 64):
            idx = np.full((m, 64), -1, np.int64)
            got = topk_idxs[bi, :, start : start + 64].long().numpy()
            idx[:, : got.shape[1]] = got
            valid = idx != -1
            rows = np.where(valid[..., None], keys[np.maximum(idx, 0)], F32(0))
            by_channel = np.ascontiguousarray(rows.transpose(2, 0, 1))
            scores.fill(0)
            for k in range(d):
                np.multiply(queries[k][:, :, None], by_channel[k][:, None, :], out=product)
                np.add(scores, product, out=scores)
            masked = (np.where(valid[:, None, :], F32(0), F32(-np.inf)) + scores) * scale
            before = top
            top = np.maximum(top, masked.max(-1))
            rescale = np.exp(before - top)
            exps = np.exp(masked - top[..., None])
            weights = _np(_bf16(exps)) if kernel.WEIGHTS_BF16 else exps
            total = total * rescale + ordered_sum(exps, -1)
            values.fill(0)
            for j in range(64):
                np.multiply(weights[:, :, j, None], rows[:, j, None, :], out=weighted)
                np.add(values, weighted, out=values)
            acc = acc * rescale[..., None] + values
        total = total + np.exp(_np(attn_sink)[None] - top)
        out[bi] = torch.from_numpy(acc / total[..., None]).to(q.dtype)
    return out


def ordered_engram(self, x, hash_ids, token_mask=None):
    """`Engram.forward` as rheon's CPU computes it: the gate's product and each inverse RMS summed in channel order from +0 in `f32`, the
    inverse as `1 / sqrt`, the sigmoid as `1 / (1 + exp(-v))`."""
    kv = self.wkv(self.embed(hash_ids).flatten(-2))
    key, value = kv.split([self.hc_mult * self.dim, self.dim], dim=-1)
    h = _np(x)
    keys = _np(key).reshape(*h.shape)
    weight = (_np(self.q_weight) * _np(self.k_weight))[None, None]
    lead = h.shape[:-1]
    inv = ordered_inv_rms(h.reshape(-1, self.dim), self.eps) * ordered_inv_rms(keys.reshape(-1, self.dim), self.eps)
    dot = ordered_sum(h * weight * keys, -1).reshape(-1)
    d = dot * inv * F32(self.dim**-0.5)
    gate = sigmoid(np.copysign(np.sqrt(np.maximum(np.abs(d), F32(self.clamp_value))), d)).reshape(lead)
    if token_mask is not None:
        gate = np.where(token_mask.numpy()[..., None], gate, F32(0))
    out = h + gate[..., None] * _np(value)[..., None, :]
    return torch.from_numpy(np.ascontiguousarray(out, F32)).to(x.dtype)


_compressor = model.Compressor.forward


def ordered_compressor(self, x, start_pos):
    """`Compressor.forward` of a prompt as rheon's CPU computes it: each channel's softmax over its group, of numpy's exponentials, summed
    in order from +0 in `f32`, then the group's values weighted by it and added in order from +0."""
    ratio = self.compress_ratio
    if ratio == 1 or start_pos != 0:
        return _compressor(self, x, start_pos)
    bsz, seqlen, _ = x.size()
    dtype = x.dtype
    x = x.float()
    kv, score = self.wkv(x), self.wgate(x)
    remainder = seqlen % ratio
    cutoff = seqlen - remainder
    if remainder:
        kv, self.kv_state[:bsz, :remainder] = kv.split([cutoff, remainder], dim=1)
        score, self.score_state[:bsz, :remainder] = score.split([cutoff, remainder], dim=1)
    if seqlen < ratio:
        return None
    kv = _np(kv.unflatten(1, (-1, ratio)))
    score = score.unflatten(1, (-1, ratio))
    score = _np(score)
    exps = np.exp(score - score.max(2, keepdims=True))
    total = ordered_sum(exps, 2)
    pooled = np.zeros(kv.shape[:2] + kv.shape[3:], F32)
    for j in range(ratio):
        pooled = pooled + exps[:, :, j] / total * kv[:, :, j]
    return self.norm(torch.from_numpy(pooled).to(dtype))


def ordered_gate(self, x, image_mask=None):
    """`Gate.forward` as rheon's CPU computes it: `sqrt(softplus)` of numpy's `exp` and `log1p`, the picks' weights summed in order."""
    assert self.score_func == "sqrtsoftplus" and (image_mask is None or self.bias_vl is None)
    logits = _np(model.linear(x.float(), self.weight.float())) / F32(self.gate_temp)
    scores = np.sqrt(np.where(logits > F32(20), logits, np.log1p(np.exp(logits))))
    indices = (torch.from_numpy(scores) + self.bias).topk(self.topk, dim=-1)[1]
    weights = torch.from_numpy(scores).gather(1, indices).numpy()
    if self.norm_topk_prob and self.topk > 1:
        weights = weights / (ordered_sum(weights, -1)[:, None] + F32(1e-20))
    return torch.from_numpy(weights * F32(self.route_scale)), indices



def ordered_expert(self, x, weights=None):
    """`Expert.forward` as rheon's CPU computes it: SwiGLU's `silu` as `v · (1 / (1 + exp(-v)))` of numpy's `exp`."""
    gate, up = _np(self.w1(x)), _np(self.w3(x))
    if self.swiglu_limit > 0:
        limit = F32(self.swiglu_limit)
        up = np.clip(up, -limit, limit)
        gate = np.minimum(gate, limit)
    act = gate * sigmoid(gate) * up
    if weights is not None:
        act = _np(weights) * act
    return self.w2(torch.from_numpy(np.ascontiguousarray(act, F32)).to(x.dtype))


_freqs_cis = model.precompute_freqs_cis


def ordered_freqs_cis(dim, seqlen, *yarn):
    """`precompute_freqs_cis` as rheon's CPU tabulates it: its angles, each the place times the frequency in `f32`, their sine and
    cosine taken in `f64` by numpy, the system's, and rounded to `f32`."""
    captured, outer = [], torch.outer

    def capturing(places, freqs):
        captured.append(outer(places, freqs))
        return captured[-1]

    torch.outer = capturing
    try:
        getattr(_freqs_cis, "__wrapped__", _freqs_cis)(dim, seqlen, *yarn)
    finally:
        torch.outer = outer
    angles = captured[0].numpy().astype(np.float64)
    return torch.complex(torch.from_numpy(np.cos(angles).astype(F32)), torch.from_numpy(np.sin(angles).astype(F32)))


def ordered_rotary(x, freqs_cis, inverse=False):
    """`apply_rotary_emb` as rheon's CPU turns a pair: `x·cos − y·sin` and `y·cos + x·sin`, each product and sum rounded to `f32`."""
    shape = (1, x.size(1), x.size(-1) // 2) if x.ndim == 3 else (1, x.size(1), 1, x.size(-1) // 2)
    cos = freqs_cis.real.reshape(shape).numpy()
    sin = freqs_cis.imag.reshape(shape).numpy() * (F32(-1) if inverse else F32(1))
    pairs = _np(x)
    a, b = pairs[..., 0::2], pairs[..., 1::2]
    turned = np.empty_like(pairs)
    turned[..., 0::2] = a * cos - b * sin
    turned[..., 1::2] = b * cos + a * sin
    x.copy_(torch.from_numpy(turned))
    return x


_window_idxs = model.get_window_topk_idxs


def ordered_window_idxs(window_size, bsz, seqlen, start_pos):
    """`get_window_topk_idxs` as wide as the window whatever the prompt, as the authors' decoding has it and rheon's CPU reads it: their
    prefill of a prompt shorter than the window narrows it, which moves the entries after it to other blocks of 64."""
    idxs = _window_idxs(window_size, bsz, seqlen, start_pos)
    return torch.nn.functional.pad(idxs, (0, window_size - idxs.size(-1)), value=-1)


# The model's arithmetic, by its label in `run.json`: rheon's CPU's order of sums, and torch's; each its methods.
ORDERED, TORCH = "rheon's CPU's order of f32 sums", "torch's CPU order and functions"
METHODS = {
    ORDERED: (
        ordered_mixes,
        ordered_norm,
        ordered_linear,
        ordered_einsum,
        ordered_sparse_attn,
        ordered_engram,
        ordered_compressor,
        ordered_gate,
        ordered_expert,
        ordered_freqs_cis,
        ordered_rotary,
        ordered_window_idxs,
    ),
    TORCH: (
        model.Block.hc_mixes,
        model.RMSNorm.forward,
        _linear,
        _einsum,
        model.sparse_attn,
        model.Engram.forward,
        _compressor,
        model.Gate.forward,
        model.Expert.forward,
        _freqs_cis,
        model.apply_rotary_emb,
        _window_idxs,
    ),
}


def arithmetic(label: str):
    """Has the model compute its sums as `label` says."""
    (
        model.Block.hc_mixes,
        model.RMSNorm.forward,
        model.linear,
        torch.einsum,
        model.sparse_attn,
        model.Engram.forward,
        model.Compressor.forward,
        model.Gate.forward,
        model.Expert.forward,
        model.precompute_freqs_cis,
        model.apply_rotary_emb,
        model.get_window_topk_idxs,
    ) = METHODS[label]


def counts(captured: dict, args) -> tuple[dict, dict]:
    """Each cutoff's eligible and excluded counts by row, and the rows where its cutoff ties."""
    out, tied = {}, {}

    def cutoff(kind, eligible, kept, rows):
        out[f"{kind}.eligible"] = eligible.int()
        out[f"{kind}.excluded"] = (eligible - kept).int()
        tied[kind] = rows

    if "candidates" in captured:
        maxima, held = candidate_blocks(captured["scores"], captured["candidates"], args.candidate_block_size)
        rows = block_ties(captured["scores"], captured["candidates"], args.candidate_block_size)
        cutoff("blocks", (maxima > -torch.inf).sum(-1), held.sum(-1), rows)
    if "picks" in captured:
        scores, picks = captured["scores"], captured["picks"]
        seen = scores > -torch.inf
        cutoff("entries", seen.sum(-1), (picked(scores, picks) & seen).sum(-1), ties(scores, picks))
    biased, experts = captured["router.biased"], captured["experts"]
    eligible = (biased > -torch.inf).sum(-1)
    cutoff("experts", eligible, torch.full_like(eligible, experts.size(-1)), ties(biased, experts))
    return out, tied


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("reference", type=Path)
    parser.add_argument("name")
    parser.add_argument("out", type=Path)
    parser.add_argument("--threads", type=int)
    parser.add_argument("--torch-order", action="store_true", help="every sum in torch's order, as the authors' code has it")
    a = parser.parse_args()
    label = TORCH if a.torch_order else ORDERED
    arithmetic(label)
    if a.threads:
        torch.set_num_threads(a.threads)
    a.out.mkdir(parents=True, exist_ok=True)
    # Written last: a run without it isn't whole.
    (a.out / "run.json").unlink(missing_ok=True)
    began = time.perf_counter()
    net, args, tokens = build(a.reference, a.name)
    loaded = time.perf_counter()
    summary = {
        "prompt": a.name,
        "rows": len(tokens),
        "revision": REVISION,
        "torch": torch.__version__,
        "threads": torch.get_num_threads(),
        "arithmetic": label,
        "load_s": loaded - began,
        "ties": {},
    }

    captured = {}

    def sink(at, name, rows):
        captured[name] = rows
        if name != "logits":
            return
        # The layer's last record: written, then dropped.
        attn = net.layers[at].attn
        if attn.is_kv_source:
            n = len(tokens) // attn.compress_ratio
            captured["entries"] = attn.compress_kv_cache[0, :n].clone()
            captured["keys"] = attn.indexer.k_cache[0, :n].clone()
        found, tied = counts(captured, args)
        summary["ties"][at] = {kind: rows for kind, rows in tied.items() if rows}
        save_file({n: t.contiguous() for n, t in (captured | found).items()}, a.out / f"layers.{at}.safetensors")
        captured.clear()
        print(f"layer {at}: {time.perf_counter() - loaded:.1f} s, peak {peak_gib():.2f} GiB", flush=True)

    record(net, sink)
    with torch.inference_mode():
        _, logits, _ = net(tokens[None], 0)
    summary["prefill_s"] = time.perf_counter() - loaded
    save_file({"logits": logits[0].float().contiguous(), "tokens": tokens}, a.out / "logits.safetensors")
    summary["peak_gib"] = peak_gib()
    (a.out / "run.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "ties"}))
    if any(summary["ties"].values()):
        print(f"ties at a cutoff: {summary['ties']}")


if __name__ == "__main__":
    main()
