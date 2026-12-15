# rheon-arch-glm5

GLM-5 for rheon: hyper-connected layers of delta attention or sparse latent attention, then a dense feed-forward layer or routed
experts, and an extra layer that guesses the next token. Its config, weights, sequence state, step plans and their lowering, its
chat format, and its family and models for the builder. Use it to run GLM-5.3-Flash, in memory or with its experts read from disk,
on one host or split over several.

## Where it fits

- **For the builder** (`family`, on Unix): `Glm5`, a routed model of any size, and `Glm53Flash`, a `Release` held to
  GLM-5.3-Flash's sizes; `REFERENCE` is the preset (`presets/glm5-flash.toml`). They implement the facade's
  [`rheon::family`](../rheon/src/builder/family.rs) contracts and `HasText`.
- **Depends on** [`rheon`](../rheon) for its adapters, `rheon-layers` for its op families, and `rheon-chat` and `rheon-tokens` for
  its text; on no backend. **Used by** [`rheon-cli`](../rheon-cli) (`--family glm5`) and the backends' tests.
- GLM-5 isn't yet composed on `rheon-decoder` as the other families are ([#135](https://github.com/cylewitruk/rheon/issues/135)).

[Model families](../../docs/design/families.md) and [Composition](../../docs/design/composition.md#builder) own the subject; the
rest is in [the crate's documentation](src/lib.rs).

| Reads | How |
| ---- | ---- |
| Releases | A `config.json` tagged `glm5_next`, with `glm5_next_text` under `text_config`; `Glm53Flash` refuses other sizes, naming the first that differs |
| Formats | Any the builder has: unquantized and MLX's `Affine` are tested, and `rheon` offers both. Tensors by the authors' names or MLX's converters' (experts stacked in `switch_mlp`); the vision tower isn't read |
| Chat format | GLM-5.3-Flash's template, rendered as transformers renders it; replies read back by their ids, as the authors publish no parser. Reasoning `low`, `high` or `max`; a developer message is rendered as a system one |

## How it is used

From `tests/builder.rs`:

```rust,ignore
use rheon::{Engine, cpu::Backend, family::Tensors, quant_mlx::Affine, safetensors::Checkpoint, settings::Layers};
use rheon_arch_glm5::family::{Glm5, REFERENCE};

let tensors = Checkpoint::read(&dir)?;
let mut ready = Engine::for_model::<Glm5>()
    .with_tensors(Tensors::new(&dir, &tensors).stored_as::<Affine>())
    .using_backend(Backend::new())
    .with_settings(Layers::new().toml(REFERENCE).change("store.gib=1")?.settings()?)
    .build()?;
```

From a folder: `rheon run --model DIR --prompt prompt.txt`, with a host's `--settings` ([`rheon-cli`](../rheon-cli)).

## State

- **Made-up models,** whole: on the CPU, every stage against the authors' code in `f32` and `bf16`; on Metal, near the CPU's and
  held to recorded bytes through the builder (`tests/ready.rs`); on CUDA, written, its tests waiting for a GPU, as CUDA's kernels
  have run on none. Through the builder on the CPU: alone, and on three and four ranks in one process that each hold part of the
  experts, one rank's bytes; read unquantized and under MLX's names, the same bytes.
- **The real checkpoint:** GLM-5.3-Flash, MLX's 4-bit conversion, larger than either host's memory, experts read from disk: alone
  on a 48 GB Apple silicon host, and on two linked by Thunderbolt RDMA (an Apple M4 Max (64 GB) routing, an Apple M4 Pro (48 GB)
  serving), through `rheon run` on two hosts and `rheon serve` on one and two. Since the builder took tensors in any format, its
  folder hasn't been opened again ([#130](https://github.com/cylewitruk/rheon/issues/130)).
- **Open:** [#130](https://github.com/cylewitruk/rheon/issues/130), [#135](https://github.com/cylewitruk/rheon/issues/135), and
  [guessing ahead](../../docs/plans/07-guessing-ahead.md)'s next steps.

## Measured

Its own records and those measured on it under another subject: [benchmarks](benchmarks/README.md). The headline numbers are in
[status](../../docs/status.md#latest-numbers).

## To know

- **Arithmetic.** `model.profile` is `native` (rheon's own rounding) through the builder, or `replay`, as the engine its runs
  are replayed from; a `Config` read alone is `Replay`. CUDA has `Native` only. Where `Native` differs from the authors' code:
  [Numbers](../../docs/design/numbers.md#differences-from-the-authors-code). The model claims exactness (`ExactOn`) where its
  backend's families do.
- **The preset is for two Apple hosts:** each host adds its own `store.gib` and `store.sources`. Its copies are paletted, so
  migrating a folder whose experts aren't quantized needs `--set migrate.encoding=plain`.
- **Sublayers are numbered** `2 · layer` for attention and `2 · layer + 1` for the feed-forward layer or experts.
- **Three types are named `Glm5`:** the model (`rheon_arch_glm5::Glm5`), the builder's (`family::Glm5`) and the chat format
  (`chat::Glm5`).
- **`testing`** adds made-up models with their weights and folders, for tests of what runs a model.
