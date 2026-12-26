# rheon-tuning

What a program's settings say of an engine's parts, and the parts tuned so; and the presets measured for models. Use it in a program that
is told how to run by a file, so that it reads the same sections as `rheon` does.

## Where it fits

Between [`rheon-settings`](../rheon-settings), which reads a file strictly, and [`rheon`](../rheon), whose parts have the methods that a
section comes to. [`rheon-cli`](../rheon-cli), [`bench`](../../bench)'s replay of a store and the families' tests on real checkpoints read
their settings with it. Nothing that an engine is made of depends on it.

## How it is used

As its own tests read what a preset says for Metal, under a change:

```rust,ignore
use rheon::settings::Layers;
use rheon_tuning::{metal::Tuning, presets};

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
```

## State

- **What experts are kept in, guessed and placed by** (on Unix): `[store]` and `[load]` make a cache (`AnyCache`, of the layout that
  `store.layout` says), `[guesses]` a `Lookahead`, and `[placement]` assigns experts itself, by a share or a recorded use, its weights and rooms
  lists by rank, the model's device first.
- **Other sections:** `[metal]` (on macOS), `[cuda]` and `[vulkan]` (on Linux alone), each with the feature that is named for its backend; and
  `[link]`, for the links between hosts of `rheon-transport-jaccl`, with `transport-jaccl` (on Unix). What a section leaves out has its
  part's default, which is said there alone. A family's options, the engine's own settings
  and its tables' are read by the builder, from what it is given (`with_settings`).
- **Presets:** what is for Metal, of GLM-5.3-Flash, Qwen4 and DeepSeek-V4.1. The rest of each is in its family's crate.
