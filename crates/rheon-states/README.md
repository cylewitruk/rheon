# rheon-states

What layers keep of a sequence: a key-value cache's rows, a recurrence's state, pooled rows, and the states of a layer that
guesses. Use it to give a model's layers their states, shared between layers where one writes and others read, or to bring a state
of one's own.

## Where it fits

Part of a composed model, below [`rheon-mixers`](../rheon-mixers/README.md) and [`rheon-decoder`](../rheon-decoder/README.md): a
`State<B>` says what is kept and what a step makes of it, and `States<B, S>` keeps all of a sequence's, publishing all or nothing.
`States` is the `SequenceState` that `rheon-core`'s `Sequence` holds for such a model. It depends on `rheon-core` and
`rheon-layers`; GLM-5, Llama, Qwen4 and DeepSeek-V4.1 use it directly. The facade re-exports it as `rheon::states`.
[Execution](../../docs/design/execution.md#sequence-state) owns the subject; [the crate's documentation](src/lib.rs) has the
contract.

| State | Keeps |
| ---- | ---- |
| `Rows` | Every row of each tensor, or the last ones any reader needs, as `Grown` rows |
| `Grown` | Rows that steps add to, in one memory where the backend puts buffers behind each other, moved only when it is full |
| `Recurrent` | Tensors of a fixed size that a step writes whole: a convolution's window, a recurrence's state |
| `Pooled` | A row for each complete block of rows, and the rows of the unfinished block |
| `Paired` | A model with a layer that guesses: the trunk's states, a row waiting for its next token, the guessing layer's own |
| `Either`, `Both` | Two kinds of state in one model, by data; two states of one sequence kept together |

## How it is used

As `tests/states.rs` keeps two kinds of state for a model whose layers share them:

```rust,ignore
type Kept = Either<Rows, Memory>; // `Memory`: the test's own state, a sum of all rows
type Model = States<Backend, Kept>;
type Sequence = rheon_core::Sequence<Model, Backend>;

let backend = Arc::new(Backend::new());
let mut sequence = Sequence::new(Model::new(backend, Arc::clone(&self.states)).unwrap());
// … steps …
let fork = sequence.checkpoint();
let mut other = toy.sequence();
other.restore(fork.clone()).unwrap();
```

## State

- **Built:** the states above, checkpoints and forks that share what was kept, checks of which any first part may be kept, and
  windows that drop rows no reader needs.
- **Tested** on the CPU (`tests/states.rs`, `tests/grown.rs`: rows against a plain list of them), and through the models that use
  it on the CPU and Metal; on CUDA with the CPU in the device's place only.
- **Measured:** rows kept in place took one attention layer after 128,000 rows from 5.55 to 1.83 ms on an Apple M4 Pro (48 GB)
  ([rows in place](../../docs/benchmarks/backends/rows-in-place.md)).
- **Open:** caches paged per tensor, and whether to back them with files
  ([composable KV caches](https://github.com/cylewitruk/rheon/issues/346)).

## To know

- What is kept is never written again: checkpoints, forks and late batches read what they were recorded for. A step that would
  keep another count of rows than it may fails before any state is kept.
- A state has one layer that writes it and any number that read it; which, is the model's layout.
- Rows lie end to end where a row's bytes are a multiple of the backend's `row_align` (the CPU: any byte; Metal and CUDA: whole
  words); elsewhere each step's rows are a buffer of their own.
