# rheon-testing

What rheon's tests share that no family or model owns: made-up values and how close two sets of them are, buffers of any backend,
fixture files and temporary folders, recorded bytes, the prompt sets, and the contract a device backend's memory and completions
keep. Nothing here is part of an engine, and the crate isn't published.

## Where it fits

A dev-dependency of the backends, the composed-model crates, the families, the facade and the program, and what crates' `testing`
features bring: the facade's, the families', the backends', the quantized formats' and the engine's suites'. It depends on `rheon-core`, `rheon-layers`, `rheon-sample`, `rheon-states` and
`rheon-weights-safetensors`, and with its `baselines` feature on `rheon-decoder`; on no backend, family or chat crate: what runs on a backend is generic over
`rheon_core::Backend`, and a backend's tests name theirs. A family's own made-up models are behind its crate's `testing` feature,
and the facade's made-up family behind `rheon`'s. [Numbers](../../docs/design/numbers.md#testing-and-conformance) owns how rheon
is tested.

| Module | Holds |
| ---- | ---- |
| `values` | Made-up values as numbers and bytes, rounding to a type, `near`, `close`, numerical gradients |
| `device` | Uploading, reading back and running on any backend; matrices and low-rank terms of made-up values |
| `fixtures` | A crate's `tests/fixtures` files (`fixtures!`), safetensors cases and their tensors |
| `folder`, `recorded` | Temporary folders; bytes recorded before a change that must keep them |
| `prompts` | The prompt sets in [`bench/prompts`](../../bench/prompts/README.md), with the ids kept for a family |
| `grown`, `host` | A term made outside `rheon_layers::base`; a made-up table whose rows the host gathers from memory |
| `baselines` | A model's bytes after each step, as a safetensors file: its scores, and what each state keeps named by the part that writes it (`KeptBytes`; `writers`, behind the `baselines` feature, which brings `rheon-decoder`); a state's kept rows and raw rows apart (`state_bytes`) |
| `steps` | Steps of any model on any backend, every row scored and routes landed on the host, plans rewritten by passes if given (`step_passed`: experts over ranks); checks that cuts and forks keep bytes |
| `contract` | A device backend's promises of its buffers, queues and completions, and of norms of rows and feed-forward layers, each row's the same alone as among others (`norms_contract!`, `feeds_contract!`), as tests generic over the backend |
| `ops` | Device tests against the CPU of the op families whose devices make the same claims (index, n-grams and gates, residuals, choosing, rotation and reads, rounding in blocks), generic over both backends (`ops::Pair`); a family's macros declare them (`index_ops!`), one ending in `_close_ops!` those that hold only where a device stays within a step or a few of the CPU |
| `tests_on!` | Declares tests written once, generic over the backend, on one backend: the contract's, the op families', and the families' device tests |

## How it is used

A backend's tests declare the contract's tests on its device, as `rheon-backend-metal`'s and `rheon-backend-cuda`'s do:

```rust,ignore
use rheon_testing::behind_contract;

behind_contract!(device());
// Or, in its place, on a device the runner may not have (the same tests, by the same names):
// behind_contract!(device(), #[ignore = "needs a CUDA device"]);
```

An op family's device tests against the CPU, as Metal's and CUDA's tests declare them:

```rust,ignore
// `pair()` gives an `ops::Pair` of the backend and the CPU's.
rheon_testing::index_ops!(pair());
// Or, on a device the runner may not have:
// rheon_testing::index_ops!(pair(), #[ignore = "needs a CUDA device"]);
```

A family's tests are written once, generic over the backend, and declared on each device backend with `tests_on!`, as
`rheon-arch-glm5`'s `tests/devices.rs` does:

```rust,ignore
mod cuda {
    rheon_testing::tests_on! { [#[ignore = "needs a CUDA device"]] cuda(), [super]: logits_agree_with_the_cpus }
}
```

Bytes a change must keep, in the calling crate's `tests/fixtures/recorded`, as GLM-5's and Qwen4's tests check them, recorded again
with `RHEON_RECORD` set; a safetensors file's tensors are compared by name:

```rust,ignore
rheon_testing::recorded!().check(name, bytes);
rheon_testing::recorded!().check_gpu(&rheon_backend_metal::architecture()?, name, bytes);
rheon_testing::recorded!().check_tensors(name, safetensors);
```

A model's bytes after each step, named by their writers, as Qwen4's and DeepSeek-V4.1's `tests/baselines.rs` record them:

```rust,ignore
let writers = baselines::writers(&layout, None).into_iter();
let naming = Naming { scores: "logits", writers: writers.map(|(state, writer)| (state, writer.by_use())).collect() };
let named = baselines::baseline(&backend, (&model, &config), model.state()?, &reads, &naming);
recorded.check_tensors(name, &baselines::file(&named));
```

The rest is in [the crate's documentation](src/lib.rs).

## State

Built and used across the workspace. The contract's four modules (`behind`, `blocks`, `completions`, `memory`) run on Metal on Apple
silicon and on the CPU, whose words are bytes; the CPU leaves out `overwrite_contract!`, as it overwrites only with a writer. CUDA declares all of them, ignored until a CUDA
device runs them. `norms_contract!` and `feeds_contract!` run on the CPU and Metal, and are declared on CUDA, ignored; `grouped_norms_contract!` (a row of weights for each group) runs on the CPU and Metal, as CUDA takes one row. The op families' tests run on Metal, but for `*_close_ops!` and `other_blocks_ops!`, and are declared on CUDA,
ignored, but for `index_lanes_ops!` (it refuses heads added in lanes), `stream_gate_ops!` and `short_conv_ops!` (it has neither). Nothing is measured here.

## To know

- `Recorded::check_gpu` checks bytes only on the kind of GPU that recorded them (`gpu.txt` beside them): other kinds round otherwise.
  On another it checks nothing, and says on standard error which recording it skipped and for which GPU (shown by
  `cargo nextest run --success-output immediate`). A test that wants more there checks it itself.
- `prompts::set` finds `bench/prompts` by assuming the workspace's layout.
