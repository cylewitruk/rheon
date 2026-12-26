# rheon-arch-glm5

GLM-5 for rheon: hyper-connected layers of delta attention or sparse latent attention, then a dense feed-forward layer or routed
experts, and an extra layer that guesses the next token: a `rheon-decoder` model that is its spec (`spec::spec`), of its own mixers,
the decoder's feed, hyper-connections, ends and `ConcatJoin`. Its config, its spec, its arithmetic by profile, its chat format, and its
family and models for the builder. Use it to run GLM-5.3-Flash, in memory or with its experts read from disk,
on one host or split over several.

## Where it fits

- **For the builder** (`family`, on Unix): `Glm5<C>`, a routed model of any size that is its spec (`Specced`), of choices `C` alike
  its own, and `Glm53Flash`, a `Release` held to GLM-5.3-Flash's sizes. Its preset is [`glm5-flash.toml`](../rheon-tuning/presets/glm5-flash.toml) in `rheon-tuning`. They
  implement the facade's [`rheon::family`](../rheon/src/builder/family.rs) contracts and `HasText`.
- **Depends on** [`rheon`](../rheon) for its adapters, `rheon-decoder` for what runs it, `rheon-mixers` and `rheon-layers` for its
  op families, and `rheon-chat` and `rheon-tokens` for its text; on no backend. **Used by** [`rheon-cli`](../rheon-cli) (`--family glm5`). Its tests run its made-up model on Metal and
  CUDA (`tests/devices.rs`), and so dev-depend on those backends.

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
use rheon::{Engine, builder::store::EqualSlots, cluster::{Host, gib}, cpu::Cpu, family::Tensors, quant_mlx::Affine, safetensors::Checkpoint};
use rheon_arch_glm5::family::{Glm5, Options};

let tensors = Checkpoint::read(&dir)?;
let cores = Host::local("desk").device("cores").driven_by(Cpu).host_memory();
let mut ready = Engine::for_model::<Glm5>()
    .with_tensors(Tensors::new(&dir, tensors).stored_as::<Affine>())
    .on(&cores)
    .with_options(Options::with_drafts)
    .with_experts(|experts| experts.cached_in(EqualSlots::with_room(gib(1))))
    .build()?;
```

From a folder: `rheon run --model DIR --prompt prompt.txt`, with a host's `--settings` ([`rheon-cli`](../rheon-cli)).

## State

- **Made-up models,** whole: on the CPU, every stage against the authors' code in `f32` and `bf16`; on Metal, near the CPU's and
  held to recorded bytes through the builder (`tests/ready.rs`); on CUDA, written, its tests waiting for a GPU, as CUDA's kernels
  have run on none. Through the builder on the CPU: alone, and on three and four ranks in one process that each hold part of the
  experts, one rank's bytes; read unquantized and under MLX's names, the same bytes. The engine's suites run over it on the CPU
  (`tests/engine.rs`): the scheduler's, over it and over the one whose layer 3 guesses; ranks, guesses on ranks and backwards on
  ranks; and what a request needs of a guessed store. Its bytes after each step, logits and every state, with its layer that guesses,
  a check kept in part and a fork, are recorded in each profile on the CPU and Metal (`tests/baselines.rs`), and so is each attention
  layer's output after each step, four-bit in `bf16` and dense in `f32` (`tests/attention.rs`). Its logits are also recorded in a
  kind whose dense layer's gate and up are laid out apart (`tests/devices.rs`).
- **The real checkpoint:** GLM-5.3-Flash, MLX's 4-bit conversion, larger than either host's memory, experts read from disk: alone
  on a 48 GB Apple silicon host, and on two linked by Thunderbolt RDMA (an Apple M4 Max (64 GB) routing, an Apple M4 Pro (48 GB)
  serving), through `rheon run` on two hosts and `rheon serve` on one and two. `tests/capture.rs`, ignored, writes every step's logits
  of a fixed prompt through the builder on two hosts, to compare two revisions bitwise; two runs of `8b6d2f9` gave the same file
  ([its record](docs/the-capture.md)).
  Its tokens against the code before the builder took tensors in any format aren't compared
  ([#130](https://github.com/cylewitruk/rheon/issues/130)).
- **Open:** [#130](https://github.com/cylewitruk/rheon/issues/130) and guessing ahead's next steps ([#159](https://github.com/cylewitruk/rheon/issues/159)).

## Measured

GLM-5.3-Flash, 4 bits, larger than both hosts' memory, on one Apple silicon host and on two linked by Thunderbolt. Its experts' reads and copies are under [experts](../../docs/benchmarks/experts/README.md).

Its own records are in [`docs/`](docs); the others were measured on it under a [subject](../../docs/benchmarks/README.md).

| Record | What was measured |
| ---- | ---- |
| [The trial's baseline, and each step against it](../../docs/benchmarks/two-hosts/from-the-trial.md) | The trial program on two hosts and on one (step 0), then the engine at each step against it: ms a token, guesses right, rounds, and the first step after a prompt |
| [The capture](docs/the-capture.md) | GLM-5.3-Flash's every step's logits through the builder on two hosts, at `8b6d2f9`: what made the file, and its digest |
| [Differences from the authors' code](docs/against-the-authors-code.md) | Made-up GLM-5 models on the CPU against the authors' code: each stage in `f32` and `bf16`, shortcuts, routes and picks, and latent attention's largest difference in a row; what each difference in calculating does |
| [A raw exchange](../../docs/benchmarks/two-hosts/an-exchange.md#messages-alone) | An 8 KiB request and a 36 KiB reply between the hosts: round trips with full and sized slots, copied and from registered memory, against what an exchange costs in the trial program |
| [The lean exchange on two hosts](../../docs/benchmarks/two-hosts/an-exchange.md#decoding) | 128 tokens after the short prompt, sized slots for decoded rows: plain decoding and guessing with copies, then without copies and with the GPU picking the best tokens; ms a token and where an exchange's time goes |
| [The split, copied, on two hosts](../../docs/benchmarks/two-hosts/split-over-two-hosts.md#copied-against-the-trial) | The engine's split over two hosts against the trial's control, 128 tokens after the 283-token prompt: ms a token, prompt seconds and marks of an exchange |
| [The split without copies on two hosts](../../docs/benchmarks/two-hosts/split-over-two-hosts.md#without-copies-against-copied) | The small channel without copies against the copied build, in turn: ms a token and how many exchanges land |
| [Guessing ahead: before building](docs/guessing-ahead.md#before-building) | Two tokens a step against one, on two hosts: what checking a right guess costs; how often copying text finds a guess |
| [Guessing ahead: the first version](docs/guessing-ahead.md#the-first-version) | Greedy, 128 tokens after each prompt, on two hosts: with the model's own guesses and without; ms a token and guesses right |
| [Guessing ahead: what a round spends](docs/guessing-ahead.md#what-a-round-spends) | Recorded guesses replayed on two hosts, each pair in both orders: ms a token and experts read a token; a long prompt in one chunk and in chunks |
| [Slow parts of the first version](docs/guessing-ahead.md#slow-parts-of-the-first-version) | What each part of the model's own guesser costs a step or a prompt: the extra layer's attention and experts, copies, the host's decision, the second head |
| [The decision on the GPU](docs/guessing-ahead.md#the-decision-on-the-gpu) | Guessed tokens on two hosts: the GPU deciding a check against the GPU picking and the host deciding, and when the routing rank asks for its experts |
| [Latent attention by shared parts](../../docs/benchmarks/backends/latent-attention-by-parts.md) | Its latent attention layer on Metal at GLM-5.3-Flash's sizes, made-up weights: composed of shared parts against the whole op, before and after it moved onto them |
| [How long a keep-awake launch takes](../../docs/benchmarks/backends/keep-awake-launch-length.md) | Its latent attention layer's single-row decode, by parts and by the whole op, with the GPU kept awake by launches of 500, 100 and 50 µs |
| [Prompts with `Stored` and `Fused` products](../../docs/benchmarks/backends/fused-products.md#prompts) | The first target on two hosts: prompts of 1,973 and 3,467 tokens with each arithmetic, and first choices against another engine's answer |
| [Conversations of three turns](../../docs/benchmarks/text/three-turns.md) | Its real checkpoint in conversation, through the chat runner |
| [Sampled picks](../../docs/benchmarks/text/sampled-picks.md) | Choosing on the device: GLM-5.3-Flash's picks checked; the speed was measured on Qwen4 alone |
| [`rheon` against the examples it replaced](../../docs/benchmarks/text/rheon-against-the-examples.md) | The program against the model-specific programs before it |
| [Agent harnesses](../../docs/benchmarks/serving/agent-harnesses.md) | `rheon serve` under Codex CLI, Pi and mini-swe-agent |

The headline numbers are in [status](../../docs/status.md#latest-numbers).

## To know

- **Arithmetic.** It rounds natively (rheon's own rounding) through the builder, or with `Options::with_replay_rounding`, as the engine its runs
  are replayed from; a `Config` read alone is `Replay`. `Native` fuses forward products but heads' maps (keys and values) and the
  index gate; `Replay` stores every product's weights (`Choices`). CUDA has `Native` only. Where `Native` differs from the authors'
  code: [Numbers](../../docs/design/numbers.md#differences-from-the-authors-code). The model claims exactness (`ExactOn`) where
  each of its pieces does, its attentions (`Delta`, `Latent`) among them, as the backend's families they run do.
- **Its preset is for two Apple hosts:** each host adds its own `store.gib` and `store.sources`. Its copies are paletted, so
  migrating a folder whose experts aren't quantized needs `--set migrate.encoding=plain`.
- **Sublayers are numbered** `2 · layer` for attention and `2 · layer + 1` for the feed-forward layer or experts.
- **Three types are named `Glm5`:** the model built of its spec (`spec::Glm5`), the builder's (`family::Glm5`) and the chat format
  (`chat::Glm5`).
- **Its attention is described** (`DeltaSpec`, `LatentSpec`; `mixers::attention` gives a layer's), apart from any backend or format,
  with the weights its profile chooses; each layer's is loaded by its description (`tests/mixers.rs`).
- **Its hyper-connections and feeds are described** (`spec::hyper`, each sublayer's norm named apart; `spec::feed`, a dense layer's
  or the shared experts', their gate and up stacked where the checkpoint stores both in one layout), loaded by those descriptions
  (`tests/described.rs`, which also shows on Metal that the flag changes a wide feed's bytes).
- **The whole model is its spec** (`spec::spec`, of `spec::Glm5Choices`; `spec::Glm5` is the decoder built of it), which the builder
  runs. Its layer that guesses runs where the config guesses; where it doesn't, the experts of each layer that guesses are declared
  for their records alone, which a checkpoint may lack. `spec::records` is that model's without guessing, what a migration takes, and
  `spec::catalog` its catalog. `spec::spec_of` takes experts and a route of one's own. Its names, reads, experts and catalogs are
  checked in `tests/spec.rs`. Its bytes are those its hand loader recorded, before it went (`tests/baselines.rs`,
  `tests/attention.rs`, `tests/devices.rs`, `tests/oracle.rs`). In every form and profile, guessing or not, its experts run on the
  device (`Listed`, `Early`) give its fused route's bytes on the host, on the CPU and Metal, and so does its route in parts on the
  CPU; on Metal the route in parts gives other bytes, held to those recorded, as are a single pick by either route and, on the CPU,
  layers that guess of a dense layer and without shared experts (`tests/oracle.rs`).
- **Latent attention is shared parts** (`mixers::latent_by_parts`); a backend runs it with `mixers::LatentParts`. Its tests on made-up
  layers are `tests/latent`.
- **`testing`** adds made-up models with their weights and folders, for tests of what runs a model.
