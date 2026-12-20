# rheon-arch-deepseek4

DeepSeek-V4.1 for rheon: its text model on the decoder, whose attention reads a window of recent rows beside compressed entries
that an index picks, then routed experts and a shared one; n-gram embeddings before some layers, and several streams joining
sublayers. Its settings, its model as a spec of them, its own pieces, its token map and n-grams. Use it to run DeepSeek-V4.1-Flash, whose experts and
n-gram tables are read from disk, by token ids.

## Where it fits

- **For the builder, through the facade:** this crate doesn't depend on `rheon`. Its family and model for the builder,
  `rheon::builder::deepseek4::DeepSeek4`, and its preset, `TUNING` (`crates/rheon/ready/deepseek4.toml`, for one 48 GB Apple
  host), are in [`rheon`](../rheon) behind its `deepseek4` feature, until they move here
  ([#345](https://github.com/cylewitruk/rheon/issues/345)).
- **Depends on** `rheon-core`, `rheon-layers`, `rheon-mixers`, `rheon-decoder`, `rheon-experts` (where a checkpoint keeps its text
  model), `rheon-quant-fp` (its tables' planes, joined), `rheon-states` and `rheon-tokens`; on no backend.
  **Used by** `rheon` (feature `deepseek4`). Its tests run its candidate blocks on Metal and CUDA (`tests/devices.rs`), and so
  dev-depend on those backends.
- What is right is the authors' code (`inference/model.py`, `engram.py`, `kernel.py` of `deepseek-ai/DeepSeek-V4.1-Flash-1017`
  at `08c8657f`). The fixtures run `model.py` and `engram.py` with `kernel.py`'s six TileLang kernels replaced by torch functions
  (`rheon-quant-fp`'s `tests/fixtures/kernels.py`), so their results are provisional until those are checked on a CUDA device.
  Not the checkpoint's vision encoder, nor its layers that guess a block of tokens.

[Numbers](../../docs/design/numbers.md#deepseek-v41) owns where it differs from them, and
[its plan](https://github.com/cylewitruk/rheon/issues/338) what is open; the rest is in [the crate's documentation](src/lib.rs).

| Reads | How |
| ---- | ---- |
| Releases | A `config.json` tagged `deepseek_v41`, with `deepseek_v41_text` under `text_config` (the facade's family) |
| Formats | As the checkpoint stores them: routed experts in FP4 and most else in FP8, with block scales (`rheon-quant-fp`'s `BlockFloat`); n-gram tables as small floats with scales, read from disk. A made-up model in MLX's `Affine` says what its values say, its inputs not rounded |
| Chat format | None yet: the engine takes ids. Its tokenizer is read for the n-grams' token map |

## How it is used

From `crates/rheon/tests/deepseek4.rs`, with the facade's features `deepseek4` and `backend-cpu`:

```rust,ignore
use rheon::{
    Engine, builder::deepseek4::{DeepSeek4, TUNING}, cpu::Backend, family::Tensors, quant_fp::BlockFloat,
    safetensors::Checkpoint, settings::Layers,
};

let tensors = Checkpoint::read(&dir)?;
let mut ready = Engine::for_model::<DeepSeek4>()
    .with_tensors(Tensors::new(&dir, &tensors).stored_as::<BlockFloat>())
    .using_backend(Backend::new())
    .with_settings(Layers::new().toml(TUNING).change("store.gib=1")?.settings()?)
    .build()?;
```

`rheon` doesn't offer it yet.

## State

- **A made-up model,** whole: on the CPU against the authors' code, each layer's writes, index, attention and output, and each
  row's logits; with its experts and tables read from disk, the bytes of the model in memory; on Metal (Apple silicon), each
  layer and the whole near the CPU's, and through the builder the bytes of its spec built directly; on CUDA, written, its tests
  waiting for a GPU, as CUDA's kernels have run on none. Its model is its spec (`spec`, of its config and token map; `records`, the
  same layers without n-grams), which the builder and its tests build; its hand loader is gone. On the CPU and Metal, in each
  profile, after each step of a prompt, decodes and a check kept in part, its logits and what each state keeps are held to the bytes
  that loader recorded (`tests/baselines.rs`), its tables from memory and from disk alike. Its own pieces are described: its
  attention and n-grams (`SparseSpec`, `NGramsSpec`, each table's two planes opened apart and joined). What the move cost and saved
  is [recorded](../../docs/benchmarks/decoder/deepseek4-by-spec.md).
- **A cut of the real checkpoint** (26 layers of 16 experts): on the CPU, the authors' logits without error where their `f32`
  sums are taken in rheon's order and rheon follows their picks; its own differ at exact ties only.
- **The whole checkpoint,** DeepSeek-V4.1-Flash-1017: 64 greedy tokens after each of two prompts, by ids, through the builder on
  a 48 GB Apple silicon host's GPU (an ignored test of `crates/rheon/tests/deepseek4.rs`, which prints each run's timings and
  takes the program's settings, as [the checkpoint](docs/the-checkpoint.md) says); no reference ran it. On an Apple M4 Pro (48 GB)
  with 16 GiB of slots it decodes at about 526 to 556 ms a token, close to an Apple M4 Max (64 GB)
  ([measured](docs/speed-on-one-host.md)). Not through `rheon`, and its folder not opened by today's builder
  ([#130](https://github.com/cylewitruk/rheon/issues/130)). `crates/rheon/tests/deepseek4_capture.rs`, ignored, writes every row's
  logits of each step of a fixed prompt and the ids read after it through the builder on Metal, to compare two revisions bitwise.
- **Open,** in [its plan](https://github.com/cylewitruk/rheon/issues/338): its chat format and serving, the real folder through
  today's builder, its reads and its speed through `rheon`, and CUDA. On CUDA it would fail at its first layer of picked attention
  ([#122](https://github.com/cylewitruk/rheon/issues/122)).

## Measured

DeepSeek-V4.1's device work on Metal, measured alone, and its distance from the authors' code: the made-up model's, and that of a cut
of the real checkpoint. The whole checkpoint has run by token ids, and its speed and memory were measured on one host through its
test; its reads [aren't yet](https://github.com/cylewitruk/rheon/issues/341).

Its own records are in [`docs/`](docs); the others were measured on it under a [subject](../../docs/benchmarks/README.md).

| Record | What was measured |
| ---- | ---- |
| [Products in blocks of floats on Metal](docs/products-on-metal.md) | FP8 and FP4 products alone: the input packed first against rounding it as it is read, the grouped output against copies, MLX's products beside them, and launches, copies and scratch |
| [The read on Metal](docs/read-on-metal.md) | Each read timed alone, by entries: `Wide`, over several sources, against the kernel of one source, and `Blocks` against the read by head; decode of 1 row and of 4 sequences, prompts of 64 and 512 rows |
| [The index on Metal](docs/index-on-metal.md) | Its pieces alone: scores of up to 1,048,576 entries, picks by counting against a threshold, masked and not, candidates and gated pools |
| [A made-up model against the authors' code](docs/against-the-authors-code.md) | On the CPU: each part alone, every layer's writes, scores and attention, and each row's logits, in `Replay`; of `Native`, its read and its index, each apart; and [Metal against the CPU](docs/against-the-authors-code.md#metal-against-the-cpu) |
| [A cut of the real checkpoint](docs/a-cut-of-the-checkpoint.md) | 26 layers of 16 experts with the real weights, prompts of 15 and 1,200 ids: the CPU against the authors' code, also where candidate blocks are left out; Metal against the CPU [stage by stage](docs/a-cut-of-the-checkpoint.md#metal-against-rheons-cpu-stage-by-stage); and Metal [run through](docs/a-cut-of-the-checkpoint.md#run-through-reported), reported |
| [Its speed on one host](docs/speed-on-one-host.md) | The whole checkpoint on a 48 GB host alone through its greedy test, at 16 and 20 GiB of slots, experts guessed ahead and not: prompt seconds, ms a token, peak memory, the ids |
| [The checkpoint](docs/the-checkpoint.md) | Its settings and sizes; and, observed [whole](docs/the-checkpoint.md#run-whole-observed) on a 48 GB host, no reference running it: its tensors as stored, and 64 greedy tokens after prompts of 15 and 705 ids |

## To know

- **Arithmetic:** its config, and the builder's family, take `Profile::Replay`, which follows the authors' code; CUDA has only
  `Native`, which weighs picked attention otherwise ([#122](https://github.com/cylewitruk/rheon/issues/122)). No distance from the
  authors' code is settled until the kernels' replacements are checked against the kernels' outputs.
- **The authors' code reads a prompt from place 0, then a token a step;** it is held to rheon there, and prompts cut elsewhere
  are compared within rheon.
- **Its route lands on the host** (`Parted`): its router picks by a bias, which `Packed` doesn't take, and Metal's route on the
  device is `Softmax` alone.
- **`testing`** adds the made-up model with the authors' runs of it, its layers and the whole on any backend, and how their outputs
  are compared with the authors', for tests of what runs a model.
