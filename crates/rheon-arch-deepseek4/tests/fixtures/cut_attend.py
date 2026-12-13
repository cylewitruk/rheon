# /// script
# requires-python = "==3.12.*"
# dependencies = [
#     "torch==2.15.0", "numpy==2.5.5", "safetensors==0.8.0", "sympy==1.14.0", "pillow==12.3.0", "tqdm==4.70.1",
#     "huggingface_hub>=1,<2", "tokenizers==0.23.2",
# ]
# ///
"""Runs layers' attention of the authors' DeepSeek-V4.1 on a cut again, with rheon's picks: what `deepseek4_cut.rs` asks.

    uv run cut_attend.py REFERENCE DIR [--threads N]

Reads `DIR/requests.json`, a list of requests, each a row of a layer whose index's own picks rheon's check replays:

- `run`: the reference's run directory (`cut_reference.py`'s OUT), whose `run.json` names the prompt and the arithmetic;
- `layer`, `row`;
- `picks`: rheon's picks of the row, places among the entries, -1 for none;
- `inputs`: rheon's attention inputs of the layer at rows up to `row` that aren't the run's, `[row, values]` pairs, each value's
  `bf16` bits.

For each run, builds the authors' model from REFERENCE as `cut_reference.py` does, on the run's arithmetic, and runs the prompt's
prefill up to the last layer asked, the attention of each layer asked run apart too: its input rows replaced by `inputs`, its index's
picks of each row by `picks`. Writes `DIR/answers.json`, the answers it held before, but those older than their run, and the new ones:
each a `request` and its `output`, the attention's output of the row, its values' `bf16` bits.
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from cut_reference import arithmetic, build  # noqa: E402


class Attended(Exception):
    """The last layer's attention has run: the rest of the model needn't."""


def bf16(bits: list[int]) -> torch.Tensor:
    return torch.from_numpy(np.asarray(bits, np.uint16).view(np.int16)).view(torch.bfloat16)


def bits(values: torch.Tensor) -> list[int]:
    return values.contiguous().view(torch.int16).numpy().view(np.uint16).tolist()


def attend(reference: Path, run: Path, requests: list[dict]) -> list[torch.Tensor]:
    """The attention's output at each request's layer and row, its picks and inputs rheon's, in run `run`'s terms: one prefill up to the
    last layer asked, each layer's attention run on rheon's inputs and picks, then as the run's own, which the next layers read."""
    summary = json.loads((run / "run.json").read_text())
    arithmetic(summary["arithmetic"])
    net, _, tokens = build(reference, summary["prompt"])
    asked = defaultdict(list)
    for at, request in enumerate(requests):
        asked[request["layer"]].append((at, request))
    outputs = [None] * len(requests)

    def hook(layer: int):
        attn = net.layers[layer].attn
        assert attn.indexer is not None, f"layer {layer} has no index of its own"
        picks = {request["row"]: request["picks"] for _, request in asked[layer]}
        inputs = {row: bf16(values) for _, request in asked[layer] for row, values in request["inputs"]}
        index, attention = attn.indexer.forward, attn.forward

        def rheons_picks(x, qr, latent, start_pos, offset):
            idxs = index(x, qr, latent, start_pos, offset)
            width = idxs.size(-1)
            for row, places in picks.items():
                kept = sorted(p + offset for p in places if p >= 0)
                assert len(kept) <= width, f"row {row}: {len(kept)} picks of {width}"
                idxs[0, row] = torch.tensor(kept + [-1] * (width - len(kept)), dtype=idxs.dtype)
            return idxs

        def twice(x, start_pos, *args):
            mine = x.clone()
            for row, values in inputs.items():
                mine[0, row] = values
            attn.indexer.forward = rheons_picks
            out = attention(mine, start_pos, *args)
            attn.indexer.forward = index
            for at, request in asked[layer]:
                outputs[at] = out[0, request["row"]].clone()
            print(f"{run}, layer {layer}: rows {sorted(picks)}", flush=True)
            if layer == max(asked):
                raise Attended
            return attention(x, start_pos, *args)

        attn.forward = twice

    for layer in asked:
        hook(layer)
    try:
        with torch.inference_mode():
            net(tokens[None], 0)
    except Attended:
        pass
    assert all(output is not None for output in outputs), "an attention asked for didn't run"
    return outputs


def current(answers: list[dict], file: Path) -> list[dict]:
    """Those of `answers`, read from `file`, that aren't older than the reference's run they're of."""
    written = file.stat().st_mtime
    runs = {answer["request"]["run"] for answer in answers}
    records = {run: Path(run) / "run.json" for run in runs}
    kept = {run for run, record in records.items() if record.exists() and record.stat().st_mtime <= written}
    return [answer for answer in answers if answer["request"]["run"] in kept]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("reference", type=Path)
    parser.add_argument("dir", type=Path)
    parser.add_argument("--threads", type=int)
    a = parser.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    requests = json.loads((a.dir / "requests.json").read_text())
    answers_file = a.dir / "answers.json"
    answers = current(json.loads(answers_file.read_text()), answers_file) if answers_file.exists() else []
    key = lambda request: json.dumps(request, sort_keys=True)  # noqa: E731
    held = {key(answer["request"]) for answer in answers}
    groups = defaultdict(list)
    for request in requests:
        if key(request) not in held:
            groups[request["run"]].append(request)
    for run, asked in groups.items():
        outputs = attend(a.reference, Path(run), asked)
        answers.extend({"request": request, "output": bits(output)} for request, output in zip(asked, outputs))
    answers_file.write_text(json.dumps(answers) + "\n")


if __name__ == "__main__":
    main()
