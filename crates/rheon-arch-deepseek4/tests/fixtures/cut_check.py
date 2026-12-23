# /// script
# requires-python = "==3.12.*"
# dependencies = [
#     "torch==2.15.0", "numpy==2.5.5", "safetensors==0.8.0", "sympy==1.14.0", "pillow==12.3.0", "tqdm==4.70.1",
#     "huggingface_hub>=1,<2", "tokenizers==0.23.2",
# ]
# ///
"""Checks `cut.py` and `cut_reference.py` on the made-up model of `generate.py`.

    uv run cut_check.py WORK

Writes the made-up model into WORK as a checkpoint of shards, each layer's n-gram tensors in a shard of their own as the real
checkpoint holds them, and its prompt as a `.tok` file, then:

- cuts nothing (`--layers all --experts all`): the reference's prefill gives `model_run.safetensors`' prefill rows, every byte;
- cuts 9 layers (the last, a reader of picks, left out; every kind kept), 3 experts and 3 candidate blocks: the reference gives what
  the authors' model of those settings records, built here from the whole model's conversion with its tables whole, every byte.

The reference runs in torch's order of sums, as the generator's does. Either way the cut's index names each tensor once, the tables' shards linked and its own shards holding none of their tensors.
"""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import torch
from safetensors.torch import safe_open
from tokenizers import Tokenizer

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from cut import TABLE, tensors, write, write_index

ENGRAM = "layers.{}.engram."


def checkpoint(folder: Path):
    """The made-up model as a checkpoint of shards: each n-gram layer's tensors apart, the rest in two."""
    held = tensors(HERE / "model.safetensors")
    document = json.loads((HERE / "model.json").read_text())
    ngram_layers = document["text_config"]["engram_layer_ids"]
    groups = [[n for n in held if n.startswith(ENGRAM.format(layer))] for layer in ngram_layers]
    rest = [n for n in held if not any(n in g for g in groups)]
    groups = [rest[: len(rest) // 2], rest[len(rest) // 2 :], *groups]
    folder.mkdir(parents=True)
    weight_map, sizes = {}, {}
    for at, names in enumerate(groups):
        file = f"model-{at + 1:05d}-of-{len(groups):05d}.safetensors"
        write(folder / file, {n: held[n] for n in names})
        weight_map |= {n: file for n in names}
        sizes |= {n: held[n].end - held[n].begin for n in names}
    write_index(folder, weight_map, sizes)
    (folder / "config.json").write_text(json.dumps(document, indent=1) + "\n")
    shutil.copy(HERE / "tokenizer.json", folder / "tokenizer.json")


def cut(work: Path, name: str, prompt: Path, *options: str) -> Path:
    """Runs the cut and the reference; the reference's output."""
    out = work / name
    run = [sys.executable, str(HERE / "cut.py"), str(work / "checkpoint"), str(out), "--prompt", str(prompt), *options]
    subprocess.run(run, check=True)
    subprocess.run(
        [sys.executable, str(HERE / "cut_reference.py"), str(out / "reference"), "prompt", str(out / "run"), "--torch-order"],
        check=True,
    )
    index = json.loads((out / "checkpoint" / "model.safetensors.index.json").read_text())["weight_map"]
    linked = {p.name for p in (out / "checkpoint").iterdir() if p.is_symlink()}
    for file in {f for f in index.values()}:
        names = set(tensors(out / "checkpoint" / file))
        named = {n for n, f in index.items() if f == file}
        assert names == named if file in linked else named <= names, file
        assert file in linked or not any(TABLE.match(n) for n in names), f"{file} holds a table"
    assert {f for n, f in index.items() if TABLE.match(n)} == linked
    return out / "run"


def load(path: Path) -> dict[str, torch.Tensor]:
    with safe_open(path, framework="pt") as f:
        names = f.keys()
        return {n: f.get_tensor(n) for n in names}


def same(a: torch.Tensor, b: torch.Tensor, what: str):
    assert a.dtype == b.dtype and a.shape == b.shape, (what, a.dtype, b.dtype, a.shape, b.shape)
    bits = (lambda t: t.view(torch.uint8)) if a.dtype.is_floating_point else (lambda t: t)
    assert torch.equal(bits(a.contiguous()), bits(b.contiguous())), what


def against_generated(run: Path, layers: int):
    """The reference's prefill against `model_run.safetensors`' prefill rows."""
    full, rows = load(HERE / "model_run.safetensors"), int(load(HERE / "model_run.safetensors")["prompt"][0])
    same(load(run / "logits.safetensors")["logits"], full["logits"][:rows], "logits")
    checked = 1
    for at in range(layers):
        mine = load(run / f"layers.{at}.safetensors")
        for name, t in mine.items():
            key = f"layers.{at}.{name}"
            if key not in full:
                continue
            theirs = full[key]
            if name in {"entries", "keys"}:
                theirs = theirs[: t.size(0)]
            else:
                pad = {"scores": -torch.inf, "picks": -1, "candidates": 0}.get(name)
                theirs = theirs[:rows]
                if pad is not None:
                    assert (theirs[:, t.size(1) :] == pad).all(), key
                    theirs = theirs[:, : t.size(1)]
                t = t.to(theirs.dtype) if name == "candidates" else t
            same(t, theirs, key)
            checked += 1
    print(f"cut of nothing: {checked} tensors as model_run.safetensors' prefill, every byte")


def against_direct(run: Path, tokens: torch.Tensor, layers: int, experts: int, blocks: int):
    """The reference against the authors' model of the cut's settings, built from the whole model's conversion."""
    # Importing the reference loads the model code and may fetch its pinned revision.
    from authors import Shim, convert, model, model_args, record

    document = json.loads((HERE / "model.json").read_text())
    args = model_args(document, max_batch_size=1, max_seq_len=len(tokens))
    args.n_layers, args.n_routed_experts, args.candidate_topk_blocks = layers, experts, blocks
    torch.set_default_dtype(torch.bfloat16)
    with model.set_dtype(torch.bfloat16):
        net = model.Transformer(args, Shim(Tokenizer.from_file(str(HERE / "tokenizer.json"))))
    converted = run.parent / "direct"
    made = converted / "made"
    made.mkdir(parents=True)
    shutil.copy(HERE / "model.safetensors", made)
    convert.main(str(made), str(converted), 1, "fp4")
    state = {}
    for name, t in load(converted / "model0-mp1.safetensors").items():
        parts = name.split(".")
        if parts[0] == "layers" and int(parts[1]) >= layers:
            continue
        if ".ffn.experts." in name and int(parts[4]) >= experts:
            continue
        state[name] = t[:experts] if ".ffn.gate." in name else t
    missing, unexpected = net.load_state_dict(state, strict=False)
    assert not unexpected and all("freqs_cis" in m or "cache" in m for m in missing), (missing, unexpected)
    captured = {}
    record(net, lambda at, name, rows: captured.setdefault(at, {}).__setitem__(name, rows))
    with torch.inference_mode():
        _, logits, _ = net(tokens[None], 0)
    same(load(run / "logits.safetensors")["logits"], logits[0].float(), "logits")
    checked = 1
    for at, theirs in captured.items():
        mine = load(run / f"layers.{at}.safetensors")
        attn = net.layers[at].attn
        if attn.is_kv_source:
            n = len(tokens) // attn.compress_ratio
            theirs |= {"entries": attn.compress_kv_cache[0, :n], "keys": attn.indexer.k_cache[0, :n]}
        for name, t in theirs.items():
            same(mine[name], t, f"layers.{at}.{name}")
            checked += 1
    assert len(captured) == layers and not (run / f"layers.{layers}.safetensors").exists()
    print(
        f"cut of {layers} layers, {experts} experts, {blocks} blocks: {checked} tensors as the authors' model built whole, every byte"
    )


def main() -> None:
    """Run both fixture checks in the requested work directory."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("work", type=Path, metavar="WORK", help="directory for the checkpoint, cuts and reference outputs")
    work = parser.parse_args().work

    checkpoint(work / "checkpoint")
    run = load(HERE / "model_run.safetensors")
    tokens = run["tokens"][: int(run["prompt"][0])].long()
    prompt = work / "prompt.deepseek.tok"
    prompt.write_text("".join(f"{t}\n" for t in tokens.tolist()))
    layers = json.loads((HERE / "model.json").read_text())["text_config"]["num_hidden_layers"]
    against_generated(cut(work, "all", prompt, "--layers", "all", "--experts", "all"), layers)
    against_direct(cut(work, "cut", prompt, "--layers", "9", "--experts", "3", "--candidate-blocks", "3"), tokens, 9, 3, 3)
    for name in ["all", "cut"]:
        print(name, (work / name / "run" / "run.json").read_text())


if __name__ == "__main__":
    main()
