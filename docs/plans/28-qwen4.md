# Qwen4

Tracked in [#313](https://github.com/cylewitruk/rheon/issues/313).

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

Qwen4-35B-A3B runs on one host or two, in `bf16` or with 4-bit experts. [The records](../../crates/rheon-arch-qwen4/README.md#measured) have its
speed, its parts measured alone and its distance from the authors' code; its latest numbers are in
[status](../status.md#latest-numbers).

What follows is open.

## Open, in order

| | What | Done when |
| ---- | ---- | ---- |
| 1 | [Matrix products of many rows](#matrix-products-of-many-rows) | Kept if prompts are faster and a row's bytes stay its own; else recorded and closed |
| 2 | [The comparison with llama.cpp](#the-comparison-with-llamacpp) | Both engines at their best on one host, recorded |

What wasn't measured on the checkpoint, leaving out the index's queries where every block fits among it, is in
[#166](https://github.com/cylewitruk/rheon/issues/166); deciding on the device what a check keeps, in
[#177](https://github.com/cylewitruk/rheon/issues/177).

## Matrix products of many rows

A prompt's chunk is 512 rows, and the mixer of streams reads its large matrix `up` once per tile of 8 of them (512 rows: 64 times
4 MiB, [1.28 ms](../../crates/rheon-arch-qwen4/docs/parts-on-metal.md#the-mixer)). Dense products of three rows or more have shared their reads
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
- **Speed,** by the [measuring skill](../../.agents/skills/bench-protocol/SKILL.md): decoding when warm over a fixed 128 tokens,
  prompt speed, time to the first token when cold, peak memory and joules a token. Guessing ahead is reported apart.

## Not in this plan

Images; Qwen4-Max (no weights); the comparison with MLX until mlx-lm runs Qwen4; CUDA ([what Qwen4
lacks there](https://github.com/cylewitruk/rheon/issues/170)).
