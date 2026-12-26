# bench

Parts of models as benchmarks for [`rheon-bench`](../crates/rheon-bench/README.md)'s driver: the kinds of cases (what makes their
inputs and checks their outputs), rheon's engines and MLX's, the settings files that compare them, two programs that replay what a
real store or copy did, and the prompt sets that whole-model measurements read. Use it to measure one part of a model alone, at real
sizes, against another way of running it.

## Where it fits

A crate of its own, `bench-experts`, outside rheon's workspace with its own `Cargo.lock`, so no workspace build compiles it. It
depends on rheon's crates by path; on macOS also on the facade, GLM-5's crate and the Metal backend. Each engine answers the
driver's protocol through `rheon_bench::serve`. [Numbers](../docs/design/numbers.md#the-harness) owns the harness: what a case is,
how results are checked and how engines are compared.

| What | Holds |
| ---- | ---- |
| `experts` | The kind `routed-experts` (one layer's experts): `experts generate <case> <folder>`, `experts check <limit> <case> <outputs>` |
| `parts` | The kinds of single parts, the same two commands: `fp-product`, `gated-mix`, `index-scan`, `latent-layer`, `picked-read`, `row-copies`, `table-rows`, `weighted-index` |
| `engine` | rheon's engines: `cpu`, `cpu-steps`, `metal` and [`cuda`](../crates/rheon-backend-cuda/README.md#warp-experts) for experts; `mix`, `scan`, `fp`, `read`, `index`, `latent`, `copies` and `reads` for single parts, with flags for device times, keeping the GPU awake (`awake`, or `awake=<µs>` for launches of that length) and reusing freed memory |
| `mlx_experts.py` | MLX's engines for `routed-experts` (`graph` and `host`), run with `uv`. Append `cpu` to select the CPU, e.g. `uv run bench/mlx_experts.py host cpu` |
| `experts.toml`, `mix.toml`, `scan.toml`, `table.toml` | The cases and comparisons that were run: experts against MLX, Qwen4's gated mix and index scan on Metal, table rows read from disk |
| `fp.toml`, `fp-grouped.toml`, `read-wide.toml`, `read-blocks.toml`, `index.toml`, `index-picks.toml` | The same for DeepSeek-V4.1's device work on Metal: products in blocks of floats, the read and the index |
| `glm5-latent.toml` | A step of GLM-5's latent attention layer on Metal by shared parts, built here against a build of an earlier revision |
| `copies.toml`, `copies-decode.toml` | How Metal copies rows of whole words right after a launch, by a kernel or by blits: cache moves, a draft's join of many rows, and a ranked decode step of GLM-5's latent layer |
| `reads` | Replays a recording of GLM-5's store on a store built as the engine builds it, or asks it for random experts; `--check true` checks every load; `--react true` makes its clock react to its waits and predicts the time per token; `--lay packed` or `least` replaces its equal slots by packed ones, `--lay classes` by slots of a few sizes; `--list` writes the records' sizes; `--mix` reads records as if they were of other sizes, 2 to 8 bits among them, by chance or by use |
| `pool` | Times a store's requests on the CPU at the slot counts given, by how many experts each misses, or as tokens of decode-shaped requests (`--decode`), under a rule chosen with `--rule`: `pool [--calls N] [--runs R] [--seed S] [--rule faded\|recent\|first] [--decode TOKENS [--skew X] [--spread E] [--layers L] [--warm W]] SLOTS...` |
| `arena` | Replays the requests of a store's recording, or ones made from how often each expert was used, through equal slots, slots of a few sizes (`--classes`), a budget of bytes and [arenas](../docs/design/experts.md#packed-slots), for records of unlike sizes: GiB read, the room filled, the time to find room and, with `--victims`, what the experts that leave are worth. Books only: nothing is read. `arena (--recording FILE \| --uses FILE) --sizes even\|packed\|escaped\|tiers\|rare\|both\|widths\|hot-wide\|hot-narrow\|any\|wide\|models [--turns] [--gib G]... [--textbook] [--classes N...] [--victims]` |
| `arena_memory` | Times, on Metal, a buffer that stays, a part of a large block and a new buffer, to get, fill and first use |
| `paletted` | A paletted GLM-5 copy's experts against the same experts plain, through Metal's dispatch: every expert (`sweep`), recorded steps timed (`timing`) or summarized (`steps`) |
| [`prompts`](prompts/README.md) | The `reference` and `mixed` prompt sets, with the ids kept for each family |

## How it is used

Each binary accepts `--help` and `--version`. For example, `engine read --help` on macOS lists the available read forms.
Pass modifiers as separate words in the command array. A missing split count means one split. A malformed count is an error.

Each settings file starts with how to run it; for example:

```text
cargo build --release --manifest-path bench/Cargo.toml
cargo run --release -p rheon-bench -- run bench/experts.toml --to <folder>
```

The programs that replay take a model's folder, and print or fail. `reads` reads GLM-5's preset, then the host's file and each
`--set`; one of them gives the store's room (`store.gib`), which has no default:

```text
bench/target/release/reads --model DIR --recording FILE --settings HOST.toml [--set path=value]... [--check true]
bench/target/release/reads --model DIR --recording FILE --set store.gib=GIB [--check true]
bench/target/release/reads --model DIR --recording FILE --settings HOST.toml --set store.slots=SLOTS --react true
bench/target/release/paletted sweep --model DIR
```

## State

Tested in CI on macOS (the `bench` job: format, clippy and tests): the kinds' programs and rheon's engine on the CPU at tiny
sizes, and a store's recording replayed and checked on a made-up checkpoint. Their Metal engines run only on Apple silicon, by hand.

Measured with it, among others ([the records' index](../docs/benchmarks/README.md) lists all):

- Experts: [one layer's experts against MLX](../docs/benchmarks/backends/experts-against-mlx.md),
  [launches on Metal](../docs/benchmarks/backends/launches-on-metal.md),
  [a store's replay against live recordings](../docs/benchmarks/experts/replay-against-live.md),
  [the time per token a reacting replay predicts](../docs/benchmarks/experts/reacting-replay.md),
  [choosing victims in a full pool](../docs/benchmarks/experts/choosing-victims.md) and
  [paletted copies](../docs/benchmarks/experts/paletted-migration.md).
- Qwen4: [mix and scan](../crates/rheon-arch-qwen4/docs/parts-on-metal.md),
  [picks on shared pieces](../crates/rheon-arch-qwen4/docs/picks-on-shared-pieces.md) and
  [table rows read from disk](../crates/rheon-arch-qwen4/docs/reading-table-rows.md).
- DeepSeek-V4.1, on Metal: [products](../crates/rheon-arch-deepseek4/docs/products-on-metal.md),
  [reads](../crates/rheon-arch-deepseek4/docs/read-on-metal.md) and
  [its index](../crates/rheon-arch-deepseek4/docs/index-on-metal.md).
- GLM-5, on Metal: [latent attention by shared parts](../docs/benchmarks/backends/latent-attention-by-parts.md).

## To know

- `latent` runs by shared parts alone, under the arm's word `parts`, which earlier builds that have the parts take too, so one
  settings file runs both, as `glm5-latent.toml` does.
- The cases are made-up sizes and settings that name no model; `table.toml`'s `checkpoint` case reads a real checkpoint's tables
  from `with.tables.dir`.
- Runs use the GPU or the disk alone: nothing else should run, and the display should be off. `experts.toml` makes 3.8 GiB of
  inputs.
