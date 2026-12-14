# One layer's experts against MLX

**What was measured.** One layer's routed experts for one token through the [harness](../../design/numbers.md#the-harness): the
case `experts-1` of [`bench/experts.toml`](../../../bench/experts.toml), 8 of 288 made-up experts of 4096 by 2048, 4 bits in
groups of 64, `bf16` scales and activations, every expert loaded and the picks given before the clock starts. Elapsed time, from
the engine's start until the host knows that the row is done, over MLX's in paired blocks, with the 95% interval of the mean over
blocks. Below one is faster than MLX. "Back to back" has no pause between samples, "after a pause" 3 ms.

| Engine | What it runs |
| ---- | ---- |
| `mlx-graph` | MLX 0.32.4's indexed product over stacked experts, as MLX-LM does it. The CPU never sees the route |
| `mlx-host` | Reads the route on the CPU and maps experts to places in a pool, then the same |
| `rheon` | Reads the route, finds the experts, records and submits |
| `rheon-kept` | The same, keeping 1 GiB of freed memory to use it again |

## Results

On an Apple M4 Pro (48 GB), display off, 10 paired blocks. All answers were within the limit.

| Time ÷ MLX's (`mlx-graph`) | Back to back | After a pause |
| ---- | ---- | ---- |
| `rheon` | 1.108 (1.101 to 1.114) | 1.128 (1.092 to 1.166) |
| `rheon-kept` | **1.064** (1.057 to 1.072) | 1.013 (0.996 to 1.031) |
| Each engine against itself | 1.000, 1.001 | 1.005, 1.003 |

`rheon` next to `mlx-host` is 1.106 and 1.122: that engine is as fast as `mlx-graph` here.

A layer has 3.8 GiB of weights, and eight different experts are 108 MiB of it. MLX is called from Python and rheon from Rust:
elapsed time has both in it. Python's collector is off while MLX runs. Both start from the same `f32` weights of picks; MLX adds up
in `f32` in the order of picks, rheon by expert id (`by-id-1`). The clamp is the case's, 1.5 since the change that these results came
with; the design of the time gave 10.0 in its example, and the record doesn't say which ran.

**What this leaves out.** Picks are given before the clock starts, so no engine waits for a router that runs on the GPU. In a
model rheon did then, once per layer, and `mlx-graph` doesn't. A chain of layers with their routers was measured apart, as were
the launches that these results led to ([backends](README.md)).

## What it taught about measuring

| | |
| ---- | ---- |
| **Warm-up** | 64 samples were too few. The GPU's clock settles within about 160, so that many aren't timed |
| **Display** | Off. An animated screen saver was on during the first run. That and the short warm-up made rheon look 8 to 10% slower next to MLX than it was |
| **Limit** | 0.03 was set before. rheon is 0.0079 from the exact answer here, MLX 0.0052 |
