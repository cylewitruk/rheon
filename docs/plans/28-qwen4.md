# Qwen4

Qwen4 keeps Qwen3.5's layers (gated delta attention, attention with an output gate, routed experts with a shared expert) and adds
four things: hyper-connections of a new kind, attention that reads the rows an index picks, n-gram embeddings before some layers,
and a layer that guesses the token after next.

**Built,** on the CPU and Metal, each as a piece that other families can use:

| | Described in |
| ---- | ---- |
| `GatedStreams`, `Indexed` attention, `NGrams`, the layer that guesses (`StreamJoin`) | [Ready-made parts](../design/ready-made.md), and the arithmetic in the rustdoc of [the layer families](../design/crates.md#layer-families) |
| The n-gram tables read from disk ahead of need; routes that stay on the device; the guess inside a step | [Execution](../design/execution.md#step-ir), [its landings](../design/execution.md#cuts-and-landings) |
| The models `qwen4_moe`, `qwen4_exp` and the dense `qwen4`; their builder family, release and presets | `rheon-arch-qwen4`, [composition](../design/composition.md#builder) |
| What is right, and where rheon rounds otherwise than the authors | [Numbers](../design/numbers.md#qwen35-and-qwen4) |

Qwen4-35B-A3B runs on one host or two, in `bf16` or with 4-bit experts. [The records](../benchmarks/qwen4/README.md) have its
speed, its parts measured alone and its distance from the authors' code; its latest numbers are in
[status](../status.md#latest-numbers).

What follows is open.

## Open, in order

| | What | Done when |
| ---- | ---- | ---- |
| 1 | [Matrix products of many rows](#matrix-products-of-many-rows) | Kept if prompts are faster and a row's bytes stay its own; else recorded and closed |
| 2 | [The comparison with llama.cpp](#the-comparison-with-llamacpp) | Both engines at their best on one host, recorded |
| 3 | [What wasn't measured](#what-wasnt-measured) on the checkpoint | Each a record, or a line in one |
| 4 | [The index where every block fits](#the-index-where-every-block-fits) | Faster with the same bytes, or recorded |
| 5 | [Small things in the code](#small-things-in-the-code) | |

## Matrix products of many rows

A prompt's chunk is 512 rows, and the mixer of streams reads its large matrix `up` once per tile of 8 of them (512 rows: 64 times
4 MiB, [1.28 ms](../benchmarks/qwen4/parts-on-metal.md#the-mixer)). Dense products of three rows or more have shared their reads
since ([which kernel](../design/backends.md#which-kernel)); products tiled with `simdgroup` matrices were never tried for either.

- **They are kept only if they win and give each row the bytes it gets alone,** as the mixer's invariance needs. The test runs the
  same rows tiled and one at a time.
- A `simdgroup` matrix sums a row in another order than the one-row path, so only a decoding path that pads its row to a tile, or
  one that adds in the tile's order, can give the same bytes. Products in blocks of floats do the latter, on GPUs whose 8 × 8
  multiply-add a probe finds to be that chain (`fp.metal`). The trial weighs what it costs decoding against prompt speed.
- **Measured** at 512 rows alone, with the backend's dense path as a baseline, then by prompt speed on the checkpoint (the 2,266-token
  prompt).

## The comparison with llama.cpp

llama.cpp (read at `0a069810`) is a comparison, not the reference: it norms the trunk's streams as one row where transformers
norms each on its own, and pairs a prompt's first token with a row of zeros where transformers pairs it with nothing. It needs a
download and a GGUF conversion of about 20 GB.

- **The same host, source checkpoint and token ids,** greedy, each engine at its best, three runs each, alternating, with both
  artifacts' identities (rheon's packed experts, the GGUF) and the conversion and quantization pinned. Versions and commands are
  kept with the numbers.
- **Tokens:** rheon's whole model, `bf16` and 4-bit, against llama.cpp's greedy tokens.
- **Guesses:** how many are right, against llama.cpp's for the same captured trunk rows, and alongside in whole runs.
- **Speed,** as in [Qwen3.5's comparison](24-qwen35.md#the-comparison): decoding when warm over a fixed 128 tokens, prompt speed,
  time to the first token when cold, peak memory and joules a token. Guessing ahead is reported apart.

## What wasn't measured

On the checkpoint, beside what the [records](../benchmarks/qwen4/README.md) have:

| What | Why it matters |
| ---- | ---- |
| Joules a token on each host, and time to the first token when cold, for each arm | Planned for every arm; only prompt times were kept |
| Where experts stream: the hit rate and the disk bytes a token | A token that finds none in memory reads about 2.01 GB, so the hit rate decides the speed. Status has one figure: 97% of what is asked for already held, on one host |
| Landing's cost alone: the resident executor with a host read and wait forced at each layer, against none | The [gain measured](../benchmarks/qwen4/route-on-the-device.md) is the whole resident path's. [Plan 41](41-kv-cache.md#deciding-whether-to-build-file-backing) wants the same control |
| What the layer that guesses costs: the misses of its experts and the wait they leave per token, apart from what right guesses save | Only its net gain is known |
| The time to a first guess. transformers' assisted generation guesses from a prompt's last row at once; rheon waits a step for the first pick | To be reported apart |
| Table rows: the time a token and a prompt chunk wait for them with expert reads running beside, the cache's hit rate and the disk bytes a row, against tables in memory where they fit; and the extra landing for their ids | The waits and hits of two runs are in [status](../status.md#latest-numbers), without that comparison. Windows of 4 KiB from 16 threads were the fastest [alone](../benchmarks/qwen4/reading-table-rows.md), a start and not a given |
| Contexts of 8,000 tokens and more. A row's attention reads at most 2,051 rows, but its index reads every pooled key: at a million rows, 64 MiB in `bf16` per layer and row, 640 MiB over the ten layers, beside 20 GiB of keys and values | The scan is [measured alone](../benchmarks/qwen4/parts-on-metal.md#the-scan): about 4.8 ms a token for the ten layers at a million rows. Long contexts also need [memory budgets](02-plain-engine.md), and their [numbers checked](00-numbers-and-speed.md#real-checkpoints-over-long-contexts) |

## The index where every block fits

While every block a row sees fits the budget (2,048 rows), its picks are every row through its own, as `All` reads. Nothing is
scored then, but the index's queries are still projected, normed and turned, and its picks written and read. Measure leaving those
out for such calls, while still keeping its raw and pooled keys. The bytes must be those of a call that picks.

## Small things in the code

- **The decision on the device.** GLM-5 can decide on the device what a check keeps (`DraftInput { decided: true }`); the decoder,
  and so Qwen4, has the host's decision only. [Guessing ahead](07-guessing-ahead.md) has the scheduler's side.
- **GLM-5's pairs.** GLM-5 keeps its waiting row and its count of pairs in a state of its own; `Paired` in `rheon-states` is the shared
  form, for when [GLM-5 is on the decoder](45-reduce.md#after-this-plan).
- **The index on the CPU** projects its raw keys, and turns its pooled keys, into buffers of its own and copies them into its state; a
  decode of one sequence could write them in place.
- **A failing read of table rows** is tested in the store (`rheon-experts-ssd`'s `tests/tables.rs`). No test shows that the
  model's step then publishes nothing.
- **The streams' gates and mixes with `f32` activations** aren't held against the authors' code: their fixtures have `bf16` ones only.
- **Sequences in one step on Metal:** the bytes of each alone, for Qwen4 with experts and dense, and for Qwen3.5. Today's test runs
  steps of one sequence each, side by side.

## Not in this plan

Images; Qwen4-Max (no weights); the comparison with MLX until mlx-lm runs Qwen4; CUDA ([its
gaps](25-cuda.md#what-memory-of-its-own-changes)).
