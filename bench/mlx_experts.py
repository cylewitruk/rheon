# /// script
# requires-python = "==3.12.*"
# dependencies = ["mlx==0.32.4", "numpy==2.5.5"]
# ///
"""MLX's engines: `uv run mlx_experts.py graph` and `uv run mlx_experts.py host`. With `cpu` after it, on the CPU.

`graph` is one graph: the CPU never sees which experts are picked. `host` reads the picks on the CPU and looks up each expert's place
in a pool, as an engine that streams has to. Both do what MLX-LM's expert layer does (`SwitchGLU`, version 0.32.2): the same products,
sorted from 64 picks on, and a compiled activation.
"""

import argparse
import gc
import json
import sys
import time
from functools import partial
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx import nn

TYPES = {"bf16": mx.bfloat16, "f32": mx.float32}


def activation(limit):
    """`silu(min(gate, limit)) · clip(up)`, compiled."""

    @partial(mx.compile, shapeless=True)
    def run(up, gate):
        if limit is not None:
            gate = mx.minimum(gate, mx.array(limit, gate.dtype))
            up = mx.clip(up, mx.array(-limit, up.dtype), mx.array(limit, up.dtype))
        return nn.silu(gate) * up

    return run


class Layer:
    """Experts whose matrices are stacked."""

    def __init__(self, parts, limit, stored):
        self.parts, self.activation = parts, activation(limit)
        self.how = {"group_size": stored["group"], "bits": stored["bits"], "mode": "affine"}

    def product(self, part, x, idx, sorted_):
        weight, scales, biases = self.parts[part]
        return mx.gather_qmm(
            x, weight, scales, biases, rhs_indices=idx, transpose=True, sorted_indices=sorted_, **self.how
        )

    def __call__(self, x, idx):
        x = mx.expand_dims(x, (-2, -3))
        shape, sorts = idx.shape, idx.size >= 64
        if sorts:
            # Every pick on its own, in the order of experts.
            top = shape[-1]
            idx = idx.flatten()
            order = mx.argsort(idx)
            back = mx.argsort(order)
            x, idx = x.flatten(0, -3)[order // top], idx[order]
        up = self.product("up", x, idx, sorts)
        gate = self.product("gate", x, idx, sorts)
        y = self.product("down", self.activation(up, gate), idx, sorts)
        if sorts:
            y = mx.unflatten(y[back], 0, shape)
        return y.squeeze(-2)


class Engine:
    def __init__(self, how):
        self.how = how
        self.out = None

    def hello(self):
        device = mx.default_device()
        name = "CPU" if device.type == mx.cpu else mx.device_info()["architecture"]
        return {
            "say": "hello",
            "name": f"mlx-{self.how}",
            "versions": {"mlx": mx.__version__, "python": sys.version.split()[0]},
            "device": f"{name}, MLX",
        }

    def prepare(self, case):
        said = case["with"]
        for what, known in [("formula", "swiglu-1"), ("combine", "by-id-1"), ("weight_rounding", "stored")]:
            if said[what] != known:
                return {"say": "not_run", "why": f"no {said[what]}"}
        sizes, stored = said["sizes"], said["weights"]
        inputs = Path(case["inputs"])
        self.dtype = TYPES[said["activations"]]
        weights = mx.load(str(inputs / "weights.safetensors"))
        experts = sizes["experts"]
        # Where each expert is. In a pool, anywhere.
        self.places = np.arange(experts, dtype=np.uint32)
        if self.how == "host":
            self.places = np.random.default_rng(1).permutation(experts).astype(np.uint32)
        order = mx.array(np.argsort(self.places))
        parts = {}
        for part in ("gate", "up", "down"):
            # Copied into memory of their own, not left in the file.
            values = [weights[f"{part}.{name}"] for name in ("weight", "scales", "biases")]
            parts[part] = [v[order] if self.how == "host" else v + mx.zeros((), v.dtype) for v in values]
            mx.eval(parts[part])
        self.layer = Layer(parts, said["clamp"], stored)
        del weights
        trace = mx.load(str(inputs / "trace.safetensors"))
        picks, counts, rows = trace["picks"], trace["weights"], trace["x"]
        self.rows = [rows[b] + mx.zeros((), rows.dtype) for b in range(rows.shape[0])]
        # The route of each sample, on the device, as a router leaves it.
        self.picks = [picks[s] + mx.zeros((), picks.dtype) for s in range(picks.shape[0])]
        self.counts = [counts[s] + mx.zeros((), counts.dtype) for s in range(counts.shape[0])]
        mx.eval(self.rows, self.picks, self.counts)
        sorts = sizes["rows"] * sizes["top"] >= 64
        what = {
            "way": "gather_qmm, as MLX-LM" + (", sorted" if sorts else ""),
            "pool": "by lookup" if self.how == "host" else "whole stack",
            "adds_up": "in f32, in the order of picks, then rounded",
            "gc": "off while it runs",
            "language": "Python",
        }
        return {"say": "prepared", "what": what}

    def step(self, i):
        if self.how == "host":
            picks = np.array(self.picks[i], copy=False)
            idx = mx.array(self.places[picks])
        else:
            idx = self.picks[i]
        x = self.rows[i % len(self.rows)]
        y = self.layer(x, idx)
        y = (y * self.counts[i][..., None]).sum(axis=-2).astype(self.dtype)
        mx.eval(y)
        return y

    def run(self, samples, after):
        made, ended = [], None
        for i in range(samples["warm_up"] + samples["timed"]):
            self.out = None
            start = time.perf_counter_ns()
            self.out = self.step(i)
            end = time.perf_counter_ns()
            made.append({"id": i, "elapsed_ns": end - start, "gap_ns": None if ended is None else start - ended})
            ended = end
            after(i)
            if samples["gap_us"]:
                time.sleep(samples["gap_us"] / 1e6)
        return made

    def answer(self, ask):
        say = ask["say"]
        if say == "hello":
            return self.hello()
        if say == "prepare":
            return self.prepare(ask["case"])
        if say == "run":
            # Python's own pauses aren't MLX's.
            gc.collect()
            gc.disable()
            mx.reset_peak_memory()
            samples = self.run(ask["samples"], lambda i: None)
            gc.enable()
            return {"say": "ran", "samples": samples, "counters": {"peak_bytes": mx.get_peak_memory()}}
        if say == "check":
            outputs = []

            def keep(i):
                if i in ask["keep"]:
                    file = Path(ask["to"]) / f"{i}.safetensors"
                    mx.save_safetensors(str(file), {"out": self.out})
                    outputs.append({"id": i, "file": str(file)})

            self.run(ask["samples"], keep)
            return {"say": "checked", "outputs": outputs}
        return {"say": "bye"}


def main() -> None:
    """Serve benchmark requests using the selected MLX engine and device."""
    parser = argparse.ArgumentParser(description="Serve routed-expert benchmarks using MLX.")
    parser.add_argument("mode", choices=("graph", "host"), help="resolve expert picks in the graph or on the host")
    parser.add_argument("device", nargs="?", choices=("cpu",), help="use the CPU instead of the default MLX device")
    args = parser.parse_args()

    if args.device == "cpu":
        mx.set_default_device(mx.cpu)
    engine = Engine(args.mode)
    for line in sys.stdin:
        ask = json.loads(line)
        try:
            reply = engine.answer(ask)
        except Exception as error:  # noqa: BLE001 - report engine failures over the benchmark protocol
            reply = {"say": "failed", "why": repr(error)}
        print(json.dumps(reply), flush=True)
        if ask["say"] == "bye":
            break


if __name__ == "__main__":
    main()
