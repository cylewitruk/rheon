# /// script
# requires-python = "==3.12.*"
# dependencies = [
#     "torch==2.15.0", "numpy==2.5.5", "safetensors==0.8.0", "sympy==1.14.0", "pillow==12.3.0", "tqdm==4.70.1",
#     "huggingface_hub>=1,<2", "tokenizers==0.23.2",
# ]
# ///
"""Cuts DeepSeek-V4.1's checkpoint to fewer layers and experts, for rheon and the authors' code to run alike.

    uv run cut.py CHECKPOINT OUT [--layers 26] [--experts 16] [--candidate-blocks N] [--prompt IDS.tok ...]
    uv run cut.py CHECKPOINT OUT --rows-only --prompt IDS.tok ...

`--layers` and `--experts` take a count or `all`. A prompt is a `.tok` file (decimal ids, one a line), named by its file name up to
the first dot. Writes:

- `OUT/checkpoint`, in the checkpoint's form: layers 0 to L-1 whole, at their own numbers; of each, the first E experts by id and the
  router's rows and biases sliced to them; the embedding, the last norm and the head whole; vision, its aligner and DSpark left out.
  The settings are the checkpoint's but `num_hidden_layers` L, `n_routed_experts` E, `candidate_topk_blocks` N if given, and DSpark
  (`num_nextn_predict_layers` 0, no `dspark_target_layer_ids`) and vision (no `vision_config`) off. The shards that hold the kept
  layers' n-gram tables are linked whole beside it, and its index names every tensor they hold from them; its own shards hold none
  of those. The tokenizer's, generation's and chat template's files and `encoding/` are copied.
- `OUT/reference`, for `cut_reference.py`: the authors' conversion (`convert.py`) of the cut's weights but the n-gram tables, its
  `config.json` and tokenizer, and for each prompt `ngrams/NAME.safetensors`: its `tokens`, and of each kept n-gram layer N
  `layers.N.engram.ids`, the original rows its hash ids (the authors' `NgramHashState`'s, from place 0) read, ascending and once
  each, and `layers.N.engram.embed.weight` and `.scale`, those rows: compact row r is the table's row `ids[r]`. Every row the prompt
  reads, repeated ids in order, is checked against the shard's bytes, values and scales.

`--rows-only` writes only the prompts' rows, of a cut already written. Reading the shards needs no torch; the conversion and the
hash ids run the authors' code, from `authors.py`.
"""

import argparse
import json
import os
import re
import shutil
import struct
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
SHARD_BYTES = 5 * 2**30
COPIED = ["tokenizer.json", "tokenizer_config.json", "generation_config.json", "chat_template.jinja", "encoding"]
LEFT_OUT = ("mtp.", "vision.", "aligner.", "image_")
LAYER = re.compile(r"^layers\.(\d+)\.")
EXPERT = re.compile(r"^layers\.\d+\.ffn\.experts\.(\d+)\.")
ROUTER = re.compile(r"^layers\.\d+\.ffn\.gate\.(weight|bias|bias_vl)$")
TABLE = re.compile(r"^layers\.(\d+)\.engram\.embed\.(weight|scale)$")


class Tensor:
    """A tensor of a safetensors file: its dtype, shape and bytes' place in the file."""

    def __init__(self, path: Path, dtype: str, shape: list[int], begin: int, end: int):
        self.path, self.dtype, self.shape, self.begin, self.end = path, dtype, shape, begin, end

    def rows(self, count: int) -> "Tensor":
        """Its first `count` rows."""
        row = (self.end - self.begin) // self.shape[0]
        return Tensor(self.path, self.dtype, [count, *self.shape[1:]], self.begin, self.begin + count * row)

    def read(self) -> bytes:
        with open(self.path, "rb") as f:
            return os.pread(f.fileno(), self.end - self.begin, self.begin)


def tensors(path: Path) -> dict[str, Tensor]:
    """The tensors of safetensors file `path`, by name."""
    with open(path, "rb") as f:
        (size,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(size))
    header.pop("__metadata__", None)
    start = 8 + size
    return {
        name: Tensor(path, t["dtype"], t["shape"], start + t["data_offsets"][0], start + t["data_offsets"][1])
        for name, t in header.items()
    }


def checkpoint_tensors(folder: Path) -> dict[str, Tensor]:
    """Every tensor the checkpoint's index names, read from the shard it names."""
    weight_map = json.loads((folder / "model.safetensors.index.json").read_text())["weight_map"]
    found = {}
    for file in sorted(set(weight_map.values())):
        found |= {n: t for n, t in tensors(folder / file).items() if weight_map.get(n) == file}
    missing = set(weight_map) - set(found)
    assert not missing, f"the index names tensors its shards don't hold: {sorted(missing)[:8]}"
    return found


def write(path: Path, named: dict[str, "Tensor | tuple[str, list[int], bytes]"]):
    """Writes a safetensors file of `named`, each a tensor of a file or `(dtype, shape, bytes)`, in that order."""
    header, offset = {"__metadata__": {"format": "pt"}}, 0
    for name, t in named.items():
        dtype, shape, length = (t.dtype, t.shape, t.end - t.begin) if isinstance(t, Tensor) else (t[0], t[1], len(t[2]))
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + length]}
        offset += length
    text = json.dumps(header, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 8)
    with open(path, "wb") as out:
        out.write(struct.pack("<Q", len(text)) + text)
        for t in named.values():
            if not isinstance(t, Tensor):
                out.write(t[2])
                continue
            with open(t.path, "rb") as source:
                source.seek(t.begin)
                left = t.end - t.begin
                while left:
                    chunk = source.read(min(left, 64 * 2**20))
                    assert chunk, f"{t.path} ends early"
                    out.write(chunk)
                    left -= len(chunk)


def write_index(folder: Path, weight_map: dict[str, str], sizes: dict[str, int]):
    """Writes `folder`'s `model.safetensors.index.json`: each tensor's shard, and their bytes in all."""
    index = {"metadata": {"total_size": sum(sizes.values())}, "weight_map": dict(sorted(weight_map.items()))}
    (folder / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n")


def kept(name: str, t: Tensor, layers: int, experts: int, routed: int) -> Tensor | None:
    """`t` as the cut holds it, or `None` if the cut leaves it out."""
    if name.startswith(LEFT_OUT):
        return None
    if (layer := LAYER.match(name)) and int(layer.group(1)) >= layers:
        return None
    if (expert := EXPERT.match(name)) and int(expert.group(1)) >= experts:
        return None
    if ROUTER.match(name):
        assert t.shape[0] == routed, f"{name}: {t.shape} isn't a row per routed expert"
        return t.rows(experts)
    return t


def cut(checkpoint: Path, out: Path, layers: str, experts: str, candidate_blocks: int | None):
    """Writes the cut of `checkpoint` into `out/checkpoint`."""
    document = json.loads((checkpoint / "config.json").read_text())
    text = document["text_config"]
    routed = text["n_routed_experts"]
    layers = text["num_hidden_layers"] if layers == "all" else int(layers)
    experts = routed if experts == "all" else int(experts)
    text |= {
        "num_hidden_layers": layers,
        "n_routed_experts": experts,
        "num_nextn_predict_layers": 0,
        "dspark_target_layer_ids": [],
    }
    if candidate_blocks is not None:
        text["candidate_topk_blocks"] = candidate_blocks
    document.pop("vision_config", None)

    source = checkpoint_tensors(checkpoint)
    # The shards holding the kept layers' tables, linked whole.
    linked = {t.path for n, t in source.items() if (m := TABLE.match(n)) and int(m.group(1)) < layers}
    weight_map, sizes, own = {}, {}, {}
    for name, t in source.items():
        held = kept(name, t, layers, experts, routed)
        if t.path in linked:
            assert held is t, f"{name}, in a shard of n-gram tables, isn't kept whole by the cut"
            weight_map[name], sizes[name] = t.path.name, t.end - t.begin
        elif held is not None:
            own[name] = held

    folder = out / "checkpoint"
    folder.mkdir(parents=True)
    shards, size = [[]], 0
    for name, t in own.items():
        if shards[-1] and size + t.end - t.begin > SHARD_BYTES:
            shards, size = [*shards, []], 0
        shards[-1].append(name)
        size += t.end - t.begin
    for at, names in enumerate(shards):
        file = f"cut-{at + 1:05d}-of-{len(shards):05d}.safetensors"
        assert file not in {p.name for p in linked}, f"{file} is also a linked shard's name"
        write(folder / file, {n: own[n] for n in names})
        for n in names:
            weight_map[n], sizes[n] = file, own[n].end - own[n].begin
    for path in linked:
        (folder / path.name).symlink_to(path.resolve())
    write_index(folder, weight_map, sizes)
    (folder / "config.json").write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n")
    for name in COPIED:
        if (checkpoint / name).is_dir():
            shutil.copytree(checkpoint / name, folder / name)
        elif (checkpoint / name).exists():
            shutil.copy(checkpoint / name, folder / name)
    print(f"cut: {layers} layers, {experts} experts, {len(shards)} shards and {len(linked)} linked")


def convert_reference(folder: Path, reference: Path):
    """The authors' conversion of the cut's weights but its tables, into `reference`."""
    from authors import convert

    held = checkpoint_tensors(folder)
    source = reference / "source"
    source.mkdir(parents=True)
    # The cut's own shards linked; the other tensors of the tables' shards copied.
    weight_map, sizes, copied = {}, {}, {}
    for name, t in held.items():
        if TABLE.match(name):
            continue
        if t.path.is_symlink():
            copied[name], weight_map[name] = t, "linked.safetensors"
        else:
            weight_map[name] = t.path.name
        sizes[name] = t.end - t.begin
    write(source / "linked.safetensors", copied)
    for file in set(weight_map.values()) - {"linked.safetensors"}:
        (source / file).symlink_to((folder / file).resolve())
    write_index(source, weight_map, sizes)
    convert.main(str(source), str(reference), 1, "fp4", str(folder))
    shutil.rmtree(source)
    shutil.copy(folder / "config.json", reference / "config.json")


def prompt_ids(path: Path) -> list[int]:
    """A `.tok` file's ids."""
    return [int(line) for line in path.read_text().split()]


def rows(folder: Path, reference: Path, prompts: list[Path]):
    """Each prompt's tokens and the tables' rows it reads, gathered, and checked against the shards."""
    import torch
    from authors import Shim, engram, model_args
    from tokenizers import Tokenizer

    document = json.loads((folder / "config.json").read_text())
    layers = document["text_config"]["num_hidden_layers"]
    held = checkpoint_tensors(folder)
    shim = Shim(Tokenizer.from_file(str(folder / "tokenizer.json")))
    (reference / "ngrams").mkdir(parents=True, exist_ok=True)
    for path in prompts:
        tokens = prompt_ids(path)
        args = model_args(document, max_batch_size=1, max_seq_len=len(tokens))
        layout = engram.EngramLayout.from_args(args)
        hashes = engram.NgramHashState(args, layout, shim)(torch.tensor([tokens]), 0)[0]
        out = {"tokens": ("I64", [len(tokens)], np.array(tokens, dtype=np.int64).tobytes())}
        for at, layer in enumerate(layout.layer_ids):
            if layer >= layers:
                continue
            read = hashes[:, at].flatten().numpy()
            ids = np.unique(read)
            out[f"layers.{layer}.engram.ids"] = ("I64", [len(ids)], ids.astype(np.int64).tobytes())
            for part in ["weight", "scale"]:
                t = held[f"layers.{layer}.engram.embed.{part}"]
                width = (t.end - t.begin) // t.shape[0]
                table = np.memmap(t.path, dtype=np.uint8, mode="r", offset=t.begin, shape=(t.shape[0], width))
                gathered = np.ascontiguousarray(table[ids])
                # Every row read, in order, against the shard's own bytes.
                places = np.searchsorted(ids, read)
                with open(t.path, "rb") as f:
                    for id_, place in zip(read.tolist(), places.tolist()):
                        assert os.pread(f.fileno(), width, t.begin + id_ * width) == gathered[place].tobytes(), (path, layer, id_)
                out[f"layers.{layer}.engram.embed.{part}"] = (t.dtype, [len(ids), *t.shape[1:]], gathered.tobytes())
            print(f"{path.name}: layer {layer} reads {len(read)} rows, {len(ids)} apart, each checked")
        write(reference / "ngrams" / f"{path.name.split('.')[0]}.safetensors", out)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--layers", default="26")
    parser.add_argument("--experts", default="16")
    parser.add_argument("--candidate-blocks", type=int)
    parser.add_argument("--prompt", type=Path, action="append", default=[])
    parser.add_argument("--rows-only", action="store_true")
    a = parser.parse_args()
    sys.path.insert(0, str(HERE))
    folder, reference = a.out / "checkpoint", a.out / "reference"
    if not a.rows_only:
        cut(a.checkpoint, a.out, a.layers, a.experts, a.candidate_blocks)
        convert_reference(folder, reference)
    rows(folder, reference, a.prompt)


if __name__ == "__main__":
    main()
