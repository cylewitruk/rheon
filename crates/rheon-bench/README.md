# rheon-bench

The benchmark harness: a driver that times one part of a model on several engines, checks their results and compares them in
paired blocks with an interval, and the protocol an engine answers. Use it to tell whether a kernel or a way of running a part is
faster than another, or than MLX, by more than the noise.

## Where it fits

The *driver* (`drive`, and the `rheon-bench` program) reads the settings, starts the engines, decides the order and compares; it
knows no engine, model or GPU. An *engine* is a program of its own, in any language, that answers the driver on its standard
input and output, a JSON document a line (`protocol`: `hello`, `prepare` a case, `run` samples, `check` them, `bye`). In Rust it
implements `Engine` and calls `serve`. A *kind* of case names the programs that make its inputs and check its outputs.

It depends only on `rheon-settings`, and nothing in rheon's engine depends on it. Its engines, kinds and cases are in
[`bench/`](../../bench/README.md), outside the workspace. [Numbers](../../docs/design/numbers.md#the-harness) owns the
subject: cases, checks, blocks, verdicts and what the host records.

## How it is used

```text
cargo build --release --manifest-path bench/Cargo.toml
cargo run --release -p rheon-bench -- run bench/experts.toml --to <folder>
cargo run --release -p rheon-bench -- run bench/experts.toml --to <folder> --set run.blocks=4
cargo run --release -p rheon-bench -- report <folder>
cargo run --release -p rheon-bench -- ratios <folder>
```

`run` takes settings files (a later one wins) and `--set path=value` changes, writes a run's folder, which mustn't exist, and prints
its report; `--busy` runs on a busy host too. `report` makes a run's report again; `ratios` writes each comparison's interval
unrounded, a JSON document a line, for bars the report's verdicts don't draw. An engine in Rust, as `bench/src/bin/engine.rs`
serves one:

```rust,ignore
use rheon_bench::serve;

let mut engine = RheonExperts::<_, Kernels>::new("rheon", "CPU", cpu());
serve(&mut engine, stdin().lock(), stdout().lock())
```

An engine chooses its own `Engine::Error`. The protocol translates a preparation refusal into `NotRun` and a sample,
output or shutdown error into `Failed`. The reason is diagnostic data. The driver uses the reply variant for classification
and preserves file paths, decoder errors, program names, exit statuses and stderr on local failures.

The rest is in [the crate's documentation](src/lib.rs).

## State

Built: the driver, the protocol, sweeps of cases, checks before timing, paired blocks in both orders with the log ratio of medians
and Student's t interval, verdicts against `run.worth`, the host recorded at the start, the end and before each half of a block,
and reports made again from a run's folder.

Tested on the CPU, in CI: whole runs with invented engines in Python (`tests/engine.py`, `tests/kind.py`) and in Rust, and stopping
a run. What it measured is recorded, among others, in
[one layer's experts against MLX](../../docs/benchmarks/backends/experts-against-mlx.md),
[Qwen4's parts on Metal](../rheon-arch-qwen4/docs/parts-on-metal.md) and DeepSeek-V4.1's
[products](../rheon-arch-deepseek4/docs/products-on-metal.md) on Metal; [`bench/`](../../bench/README.md) lists the rest.
Many target rows of the scoreboard (time per token of a whole model, peak memory, energy) aren't built.

## To know

- Engines are compared by elapsed time only. An engine marked `diagnostic` (GPU times, named pieces) is compared with nobody.
- A result that its kind's checker refuses is timed and compared with nobody; a kind without a checker is shown as not checked, and
  its times are still compared.
- A lost block or an unfinished run gets no verdict. What no part of the settings read is printed, not refused.
- The tests run invented engines with `python3`, which must be on the path.
