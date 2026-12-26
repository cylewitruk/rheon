# rheon-tuning

What a program's settings say of an engine's parts, and the parts tuned so; and the presets measured for models. Use it in a program that
is told how to run by a file, so that it reads the same sections as the `rheon` program does.

## Where it fits

Between [`rheon-settings`](../rheon-settings), which reads a file strictly, and [`rheon`](../rheon), whose parts have the methods that a
section comes to. [`rheon-cli`](../rheon-cli), [`bench`](../../bench)'s replay of a store and the families' tests on real checkpoints read
their settings with it. Nothing that an engine is made of depends on it.

## How it is used

As its own tests read what a preset says for Metal, under a change:

```rust,ignore
use rheon_tuning::{metal::Tuning, presets, settings::Layers};

let mut settings = Layers::new()
    .toml(presets::QWEN4_ON_METAL)
    .change("metal.keepalive_us=0")?
    .settings()?;
let metal = settings.section::<Tuning>()?.driver();
```

And what a rank keeps experts in, whichever layout the file says:

```rust,ignore
let cache = store::Tuning::read(&mut settings)?.cache();
let guesser = settings.section::<guesses::Tuning>()?.guesser();
let placement = settings.section::<placement::Tuning>()?;
let builder = settings.section::<engine::Tuning>()?.tune(builder);
```

## State

- **What experts are kept in, guessed and placed by** (on Unix): `[store]` and `[load]` make a cache (`AnyCache`, of the layout that
  `store.layout` says), `[guesses]` a `Lookahead`, and `[placement]` assigns experts itself, by a share or a recorded use, its weights and rooms
  lists by rank, the model's device first.
- **How the engine runs** (on Unix): `[engine]` and `[build]` tune a builder (`tune`), `[tables]` says where a model's tables are, and
  `[migrate]` what a migration takes.
- **What is one crate's own** has a feature named for it: `[model]`, the options of GLM-5 (`arch-glm5`) and Qwen4 (`arch-qwen4`); `[metal]` (on
  macOS), `[cuda]` and `[vulkan]` (on Linux); and `[link]`, for the links between hosts of `rheon-transport-jaccl` (`transport-jaccl`).
- **What a section leaves out** has its part's default.
- **Presets** (`presets`): GLM-5.3-Flash's, and Qwen4's with experts and without, each with what it says for Metal apart, and the numbers it was
  measured by beside its values. A program layers one first, and a host adds its own room and paths.
