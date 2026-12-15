# rheon-arch-qwen4

Qwen4 for rheon: layers of gated delta attention, every fourth of attention over the rows an index picks, between four streams
mixed by weights of their own; n-gram embeddings before some layers; routed experts with a shared one, or a dense feed-forward
layer; and a layer that guesses the next token. Its settings, tensor names and choices, its chat format, and its family and models
for the builder. Use it to run Qwen4-35B-A3B, in memory or with its experts and n-gram tables read from disk, on one host or two.

## Where it fits

- **For the builder** (`family`, on Unix): `Qwen4Moe`, with routed experts, which may be read from a folder of their own;
  `Qwen4`, dense; and `Qwen4_35B_A3B`, a `Release` held to that checkpoint's sizes. Presets: `TUNING` (`presets/qwen4.toml`)
  and `DENSE` (`presets/qwen4-dense.toml`). They implement the facade's [`rheon::family`](../rheon/src/builder/family.rs)
  contracts and `HasText`.
- **Shares code with Qwen3.5:** it depends on [`rheon-arch-qwen35`](../rheon-arch-qwen35) for the layers the two have in common
  (gated delta attention, attention with an output gate, the routed experts and their route, the shared expert, tensor names and
  MLX's stacks), and re-exports `Experts`, `names` and `mlx_stacks` from it.
- **Depends on** [`rheon`](../rheon) for its adapters, `rheon-decoder` (a `Decoder` of ready-made parts), `rheon-layers`,
  `rheon-chat` and `rheon-tokens`; on no backend. **Used by** [`rheon-cli`](../rheon-cli) (`--family qwen4`), the Metal
  backend's tests and `examples/qwen4`.

[Ready-made parts](../../docs/design/ready-made.md) and [Composition](../../docs/design/composition.md#builder) own the subject;
the rest is in [the crate's documentation](src/lib.rs).

| Reads | How |
| ---- | ---- |
| Releases | A `config.json` tagged `qwen4_moe` or `qwen4_exp` (`qwen4_moe_text`, `qwen4_exp_text` under `text_config`) as `Qwen4Moe`; `qwen4` (`qwen4_text`) as `Qwen4`. `Qwen4_35B_A3B` refuses other sizes, naming the first that differs |
| Formats | Any the builder has: unquantized and MLX's `Affine` are tested, and `rheon` offers both. Tensors by the authors' names, MLX's converters' or a text model's alone; experts stacked as either stacks them; the vision tower isn't read |
| Chat format | A port of the authors' encoder (`encoding_qwen4.py`) and tokenizer, which encodes segments each alone; replies read as the authors' parser reads them. Reasoning `off` (or `none`), `low`, `high` or `xhigh` |

## How it is used

From `tests/builder.rs`:

```rust,ignore
use rheon::{Engine, cpu::Backend, family::Tensors, quant_mlx::Affine, safetensors::Checkpoint, settings::Layers};
use rheon_arch_qwen4::family::{Qwen4Moe, TUNING};

let tensors = Checkpoint::read(&dir)?;
let mut ready = Engine::for_model::<Qwen4Moe>()
    .with_tensors(Tensors::new(&dir, &tensors).stored_as::<Affine>())
    .using_backend(Backend::new())
    .with_settings(Layers::new().toml(TUNING).change("store.gib=1")?.settings()?)
    .build()?;
```

From a folder: `rheon run --model DIR --prompt prompt.txt --set store.gib=GIB`, or a host's `--settings` that gives the store's
room, with `--experts DIR` for a folder of experts ([`rheon-cli`](../rheon-cli)). The dense model needs no room.

## State

- **Made-up models,** with experts and dense: on the CPU, against the authors' code after each first part of their layers, the
  layer that guesses and the n-gram hash included; on Metal, near the CPU's and both held to recorded logits
  (`rheon-backend-metal`'s `tests/qwen.rs`). Through the builder on Metal (`tests/ready.rs`): the one with experts held to
  recorded picks and log probabilities, the dense one the same bytes unquantized and in affine. Through the builder on the CPU:
  alone and on two ranks of uneven budgets in one process, one rank's bytes; read in each form above. Not on CUDA: its backend lacks some of the layers (listed in `tests/backends.rs`).
- **The real checkpoint:** Qwen4-35B-A3B, `bf16` or with 4-bit experts, on one Apple silicon host (an Apple M4 Max (64 GB) or an
  Apple M4 Pro (48 GB)) and on both linked by Thunderbolt RDMA; `bf16` through `rheon run` on one host and two. Its own `bf16`
  files gave the same greedy tokens through today's builder as before, on the 64 GB host. Cut to four layers, on Metal, it gives
  the authors' greedy pick after each of a prompt's 33 tokens and the next 10 decoded. Its 4-bit experts are written by
  `examples/qwen4` (`qwen4-quantize`), until a migration quantizes.
- **Open:** [plan 28](../../docs/plans/28-qwen4.md) (tiled products for prompts, a comparison with llama.cpp, what wasn't
  measured); whether escaped experts become the preset's ([#128](https://github.com/cylewitruk/rheon/issues/128)); an MLX
  conversion's norms ([#114](https://github.com/cylewitruk/rheon/issues/114)).

## Measured

Its own records and those measured on it under another subject: [benchmarks](benchmarks/README.md). The headline numbers are in
[status](../../docs/status.md#latest-numbers).

## To know

- **The layer that guesses** runs where the checkpoint has one (`model.guessing = "auto"`); `true` insists, `false` leaves it out.
  Its guesses are checked only for greedy replies.
- **The presets are for Apple hosts:** each host adds its own `store.gib` and `store.sources`. The n-gram tables' rows are read
  from disk as `tables` says.
- **Norms are stored less one and applied as `1 + w`,** as the authors store them. An MLX conversion that stores them as applied
  would run with no error and answer wrongly; none has been checked ([#114](https://github.com/cylewitruk/rheon/issues/114)).
- **Arithmetic:** built `Native`; where it rounds otherwise than the authors:
  [Numbers](../../docs/design/numbers.md#qwen35-and-qwen4).
- **`testing`** adds the made-up models of its fixtures as checkpoints' folders.
