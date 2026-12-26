# rheon-arch-qwen4

Qwen4 for rheon: layers of gated delta attention, every fourth of attention over the rows an index picks, between four streams
mixed by weights of their own; n-gram embeddings before some layers; routed experts with a shared one, or a dense feed-forward
layer; and a layer that guesses the next token. Its settings, tensor names, choices and spec, its chat format, and its family and
models for the builder. Use it to run Qwen4-35B-A3B, in memory or with its experts and n-gram tables read from disk, on one host or two.

## Where it fits

- **Its models are its spec** (`spec`): one function of its config and where a checkpoint keeps its tensors (`Home`) for both,
  `Qwen4Choices` with experts and `DenseChoices` without, which say what differs (`Follows`); `records` is the same of its experts'
  records alone, the layer that guesses' too, for a migration. `catalog` makes the catalog of a checkpoint's experts of it.
- **For the builder** (`family`, on Unix): `Qwen4Moe`, with routed experts, which may be read from a folder of their own;
  `Qwen4`, dense; and `Qwen4_35B_A3B`, a `Release` held to that checkpoint's sizes. Their presets are
  [`qwen4.toml`](../rheon-tuning/presets/qwen4.toml) and [`qwen4-dense.toml`](../rheon-tuning/presets/qwen4-dense.toml) in `rheon-tuning`. Each is its spec (`Specced`), so its loading is the facade's
  [`rheon::family`](../rheon/src/builder/family.rs) contracts'; the family is its names, what a folder's tensors are read as, its
  options, tags, release, migration and `HasText`.
- **Shares code with Qwen3.5:** it depends on [`rheon-arch-qwen35`](../rheon-arch-qwen35) for the layers the two have in common
  (gated delta attention, the routed experts and their route, the shared expert, tensor names and MLX's stacks), and re-exports
  `Experts`, `names` and `mlx_stacks` from it.
- **Depends on** [`rheon`](../rheon) for its adapters, `rheon-decoder` (its `spec`, of ready-made parts), `rheon-layers`,
  `rheon-chat` and `rheon-tokens`; on no backend. **Used by** [`rheon-cli`](../rheon-cli) (`--family qwen4`) and
  `examples/qwen4`.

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
use rheon::{Engine, builder::store::EqualSlots, cluster::{Host, gib}, cpu::Cpu, family::Tensors, quant_mlx::Affine, safetensors::Checkpoint};
use rheon_arch_qwen4::family::{Qwen4Moe, Options};

let tensors = Checkpoint::read(&dir)?;
let cores = Host::local("desk").device("cores").driven_by(Cpu).host_memory();
let mut ready = Engine::for_model::<Qwen4Moe>()
    .with_tensors(Tensors::new(&dir, tensors).stored_as::<Affine>())
    .on(&cores)
    .with_options(Options::with_guessing_if_present)
    .with_experts(|experts| experts.cached_in(EqualSlots::with_room(gib(1))))
    .build()?;
```

From a folder: `rheon run --model DIR --prompt prompt.txt --set store.gib=GIB`, or a host's `--settings` that gives the store's
room, with `--experts DIR` for a folder of experts ([`rheon-cli`](../rheon-cli)). The dense model needs no room.

## State

- **Made-up models,** with experts and dense: on the CPU, against the authors' code after each first part of their layers, the
  layer that guesses and the n-gram hash included; on Metal, near the CPU's and both held to recorded logits
  (`tests/devices.rs`); on both, after each step of a prompt, decodes and checks taken whole and in part, every head's scores and
  what each state keeps held to the bytes its hand loader recorded (`tests/baselines.rs`), now built of its spec. A migration takes
  every expert, the layer that guesses' too, with guessing off and where that layer is of a kind rheon doesn't run
  (`tests/forms.rs`). Through the builder on Metal (`tests/ready.rs`): the one with experts held to
  recorded picks and log probabilities, the dense one the same bytes unquantized and in affine. On Metal, two sequences decoding in
  one step, one past where its index ranks and one before, each the bytes of its own run, both models (`tests/devices.rs`). On the
  CPU, a step whose table rows fail to be asked for or read fails and publishes nothing, the sequence going on as if it hadn't run
  (`tests/model.rs`). Through the builder on the CPU:
  alone and on two ranks of uneven budgets in one process, one rank's bytes; read in each form above. The engine's suites run
  over the one with experts on the CPU (`tests/engine.rs`): the scheduler's, with its layer that guesses on and off; ranks, its
  route finished on the device; guesses on ranks; backwards on ranks, for the trunk and none for the layer that guesses; and the guesser's own. CUDA forward builds cover dense and routed models. Its device tests await hardware.
- **The real checkpoint:** Qwen4-35B-A3B, `bf16` or with 4-bit experts, on one Apple silicon host (an Apple M4 Max (64 GB) or an
  Apple M4 Pro (48 GB)) and on both linked by Thunderbolt RDMA; `bf16` through `rheon run` on one host and two. Its own `bf16`
  files gave the same greedy tokens through today's builder as before, on the 64 GB host. Cut to four layers, on Metal, it gives
  the authors' greedy pick after each of a prompt's 33 tokens and the next 10 decoded. `tests/checkpoint.rs`, ignored, writes the
  scores of a fixed prompt (the trunk's head) and of each token decoded after it (both heads) through the builder, to compare two
  revisions bitwise. Its 4-bit experts are written by `examples/qwen4` (`qwen4-quantize`), until a migration quantizes.
- **Open:** [its plan](https://github.com/cylewitruk/rheon/issues/313) (tiled products for prompts, a comparison with llama.cpp,
  what wasn't measured); whether escaped experts become the preset's ([#128](https://github.com/cylewitruk/rheon/issues/128)); an MLX
  conversion's norms ([#114](https://github.com/cylewitruk/rheon/issues/114)).

## Measured

Qwen4-35B-A3B, `bf16` or with 4-bit experts, on one Apple silicon host and on two linked by Thunderbolt, and its parts measured
alone. A row that links elsewhere hasn't a record of its own here. Its copies, escaped experts and shared reads are
under [experts](../../docs/benchmarks/experts/README.md) and [backends](../../docs/benchmarks/backends/README.md).

Its own records are in [`docs/`](docs); the others were measured on it under a [subject](../../docs/benchmarks/README.md).

| Record | What was measured |
| ---- | ---- |
| [Its mixer and index on Metal](docs/parts-on-metal.md) | Alone, at the checkpoint's sizes with made-up weights: elapsed and GPU time of the mixer of hyper-connections by rows, its forms, and of the index's scan by context, counting against ranking by a threshold |
| [Reading rows of its tables](docs/reading-table-rows.md) | Alone: the time to read the rows a decoding row, a check and a prompt chunk ask for from shards on disk, by window and threads, and the disk bytes charged |
| [Against the authors' code](docs/against-the-authors-code.md) | Distances: each new part alone, made-up models after each first part of the layers, the layer that guesses, and a cut of the real checkpoint to four layers; and the greedy picks |
| [The checkpoint on one host, then two](docs/one-host-and-two.md) | A 33-token prompt, greedy, 512 tokens, eight arms of precision, hosts and preloading: ms a token, prompt seconds, peak memory; a 2,266-token prompt; and the checkpoint's sizes |
| [The route on the device](docs/route-on-the-device.md) | On one host with 4-bit experts preloaded, layers whose route stays on the device against layers landing on the host; every other arm landing; and its layer that guesses |
| [Table rows behind a contract](docs/table-rows.md) | The real checkpoint, `bf16` with 4-bit experts, on one host with tables on disk: the 128 token ids before the change and after |
| [Its picks on the shared pieces](docs/picks-on-shared-pieces.md) | Qwen4's picks on Metal after the move onto the pieces DeepSeek-V4.1 shares, over the time before: decode, batches of four and prompts, by index and places |
| [Routed experts by spec](../../docs/benchmarks/decoder/routed-experts-by-spec.md) | Its crate's lines before and after its pieces were described, and the checkpoint on one host through `rheon run` before and after: ms a token, prompt seconds, peak memory, the ids |
| [Qwen4 by spec](../../docs/benchmarks/decoder/qwen4-by-spec.md) | Its crate's lines before and after its models became its spec, and the checkpoint on one host through `rheon run` before and after: ms a token, prompt seconds, peak memory, the ids, and its scores bitwise |
| [How long a keep-awake launch takes](../../docs/benchmarks/backends/keep-awake-launch-length.md) | The checkpoint on one host through `rheon run` with the GPU kept awake by launches of 500, 100 and 50 µs: ms a token, prompt seconds, peak memory, the ids |
| [`bf16` streamed and 4 bits held, on one host](docs/streamed-and-held-on-one-host.md) | A 48 GB host alone at `a1e5fa9`: `bf16` from escaped copies on two disks against 4-bit experts all held, each with its layer that guesses off and on; ms a token, prompt seconds, bytes read, peak memory, the ids |
| [Its layer that guesses, `bf16` read from disk, on the 64 GB host](../../docs/status.md#latest-numbers) | At its tuning: ms a token with the layer that guesses and without, four runs an arm. Recorded only in status |
| [The n-gram tables' rows](../../docs/status.md#latest-numbers) | A 48 GB host, the file cache purged: rows asked for, gathers, and what gathers wait for reads, in decode and in a long prompt. Recorded only in status |
| [Where decode's time goes](../../docs/benchmarks/backends/where-decode-time-goes.md) | `bf16` on a 48 GB host, from every command buffer's GPU times: ms a token inside the engine's command buffers and idle before them, launches and buffers a token, with guessing on and off |
| [Sampled replies and the layer that guesses](../../docs/status.md#latest-numbers) | What running the layer that guesses costs a sampled reply, on one host and two (a quick check). Recorded only in status |
| [Conversations of three turns](../../docs/benchmarks/text/three-turns.md) | Its real checkpoint in conversation, through the chat runner |
| [Sampled picks](../../docs/benchmarks/text/sampled-picks.md) | Choosing on the device against the host's, sampled |
| [`rheon` against the examples it replaced](../../docs/benchmarks/text/rheon-against-the-examples.md) | The program against the model-specific programs before it |
| [Agent harnesses](../../docs/benchmarks/serving/agent-harnesses.md) | Codex CLI, Pi and mini-swe-agent against the server: Qwen4's runs through the program that `rheon serve` replaced |

The headline numbers are in [status](../../docs/status.md#latest-numbers).

## To know

- **The layer that guesses** runs if told to: `Options::with_guessing_if_present` where the checkpoint has one, and `with_guessing` insists.
  Its guesses are checked only for greedy replies.
- **The presets are for Apple hosts:** each host adds its own `store.gib` and `store.sources`. The n-gram tables' rows are read
  from the folder's files unless the builder is told otherwise (`with_tables`).
- **Norms are stored less one and applied as `1 + w`,** as the authors store them. An MLX conversion that stores them as applied
  would run with no error and answer wrongly; none has been checked ([#114](https://github.com/cylewitruk/rheon/issues/114)).
- **Arithmetic:** built `Native`; where it rounds otherwise than the authors:
  [Numbers](../../docs/design/numbers.md#qwen35-and-qwen4).
- **`testing`** adds the made-up models of its fixtures as checkpoints' folders.
