# rheon-arch-qwen35

Qwen3.5 with experts for rheon: layers of gated delta attention, and every fourth of attention over all rows, each followed by
routed experts and a shared one. A `Decoder` of `rheon-decoder`, with its settings, tensor names, choices and chat format, and its
family for the builder. Qwen4 builds on its layers. Qwen3.5 is a spec of `rheon-decoder`'s pieces, built from code or by the builder.

## Where it fits

- **A family for the builder** (`family`, on Unix): `Qwen35Family`, and its model with experts, `family::Qwen35`, which is its spec
  (`rheon::family::Specced`), so its loading contract is its spec's: `rheon::Engine::for_model::<family::Qwen35>()` builds it from a
  folder, alone or over ranks. `rheon` doesn't list it, and its chat format is joined to no model
  ([#165](https://github.com/cylewitruk/rheon/issues/165)).
- **Its spec:** `spec` makes the model's description (`rheon_decoder::spec`) of its config and of where a checkpoint keeps its
  tensors (`names`): each layer's gated delta attention or attention, then its routed experts and the shared expert beside them.
  `catalog` lists its experts by the spec, and `load` builds it (`spec::build_with`) over a backend, a format, a tensor source, an
  expert catalog and a store; the builder's model is the same (`tests/builder.rs`).
- **Shares code with Qwen4:** [`rheon-arch-qwen4`](../rheon-arch-qwen4) depends on it for the layers the two have in common
  (gated delta attention, attention with an output gate, the routed experts and their route, the shared expert, tensor names and
  MLX's stacks).
- **Depends on** `rheon` for its family, `rheon-core`, `rheon-layers`, `rheon-mixers`, `rheon-decoder`, `rheon-experts`, and
  `rheon-chat` and `rheon-tokens` for its text; not on a backend. **Used by** `rheon-arch-qwen4`. Its tests run its made-up model on
  Metal and CUDA (`tests/devices.rs`), and so dev-depend on those backends.

[Ready-made parts](../../docs/design/ready-made.md) owns the subject; the rest is in [the crate's documentation](src/lib.rs).

| Reads | How |
| ---- | ---- |
| Releases | A `config.json` alone or under `text_config`, as transformers' `qwen3_5_moe` writes it, tagged so (`qwen3_5_moe`, `qwen3_5_moe_text`), which `rheon::builder::detect` tells; `rheon` doesn't list it yet. Aimed at Qwen3.5-35B-A3B and -122B-A10B; every size comes from the config |
| Formats | The checkpoint as MLX's converter writes it: norms as applied, experts in MLX's stacks. Tested unquantized and in MLX's 4-bit `Affine`. Not yet the authors' own files (`model.language_model.` names, norms applied as `1 + w`) |
| Chat format | The checkpoint's template, rendered as transformers renders it; replies read as transformers' fallback for `qwen3_5` reads them; arguments coerced by the tool's schema. Thinking on or off (`enable_thinking`); an effort is refused; a developer message is rendered as a system one |

## How it is used

From `tests/model.rs`, every expert held in memory, on the CPU:

```rust,ignore
use std::sync::Arc;

use rheon_arch_qwen35::{Config, catalog, load, stacks};
use rheon_backend_cpu::Backend;
use rheon_core::Dense;
use rheon_experts::{Resident, SourceReader, Stacked};
use rheon_weights_safetensors::Safetensors;

let source = Arc::new(Stacked { source: Arc::new(Safetensors::read(&file)?), stacks: stacks() });
let config: Config = serde_json::from_value(document)?;
let catalog = Arc::new(catalog(&config, &Dense, &source)?);
let reader = SourceReader::new(Arc::clone(&catalog), Arc::clone(&source));
let backend = Arc::new(Backend::new());
let store = Resident::load(&*backend, &reader, keys)?; // `keys`: every layer's every expert
let model = load(backend, &config, &Dense, &source, catalog, store)?;
```

From `tests/builder.rs`, through the builder from a checkpoint's folder, its experts read from disk as routes pick them:

```rust,ignore
use rheon::{Dense, Engine, builder::store::EqualSlots, cluster::{Host, gib}, cpu::Cpu, family::Tensors, safetensors::Checkpoint};
use rheon_arch_qwen35::family::Qwen35;

let tensors = Checkpoint::read(&dir)?;
let cores = Host::local("desk").device("cores").driven_by(Cpu).host_memory();
let mut ready = Engine::for_model::<Qwen35>()
    .with_tensors(Tensors::new(&dir, tensors).stored_as::<Dense>())
    .on(&cores)
    .with_experts(|experts| experts.cached_in(EqualSlots::with_room(gib(1))))
    .build()?;
```

## State

- **A made-up model,** whole: on the CPU against the authors' code, logits after each layer, unquantized and as a 4-bit
  converter writes it; on Metal near the CPU's and the authors', the same bytes however its steps are cut, beside others and
  after a check kept in part (`tests/devices.rs`); on CUDA, the same tests, waiting for a GPU, as CUDA's kernels have run on none.
  Through the builder on the CPU, from a folder: the logits and tokens of its `load`, its experts held or read from disk as routes
  pick them and guessed ahead, unquantized and as a 4-bit converter writes it, tied ends from the embedding, and alone or over two
  ranks in one process the same tokens (`tests/builder.rs`).
- **No real checkpoint has run,** and no speed is measured.
- **Open,** in [#165](https://github.com/cylewitruk/rheon/issues/165): its chat format, a migration and `rheon`'s list; Qwen3.5-35B on one
  host and the comparison with MLX over the same files; Qwen3.5-122B on two hosts; the authors' own checkpoints.

## Measured

Qwen3.5 with experts, made-up. Its real checkpoint hasn't run, and no speed is measured yet ([what is open](https://github.com/cylewitruk/rheon/issues/165)).

Its own records are in [`docs/`](docs); the others were measured on it under a [subject](../../docs/benchmarks/README.md).

| Record | What was measured |
| ---- | ---- |
| [The made-up model against the authors' code](docs/against-the-authors-code.md) | On the CPU, in *Native*: logits after each layer, their distance from the authors', and the greedy picks; and the same model as a 4-bit converter writes it, against the authors' code with the weights dequantized |

## To know

- **Arithmetic:** built `Native`; MLX is what real checkpoints' runs can be replayed against, not what is right. Where it rounds
  otherwise than the authors: [Numbers](../../docs/design/numbers.md#qwen35-and-qwen4).
- **A router's matrix** is widened to `f32` once, when it is loaded; routers and shared experts' gates may be quantized as the
  rest.
- **Tied ends** are the embedding: a head the checkpoint stores beside it isn't read.
- **No `testing` feature:** its made-up model is in `tests/fixtures`, which its own tests read.
