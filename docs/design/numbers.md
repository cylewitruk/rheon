# Numbers

## Who decides what is right

| Question | Decided by |
| ---- | ---- |
| What does the model compute? | The model's authors: their public code, at a fixed version |
| What do compressed weights mean? | The format. For MLX's formats, MLX's definition of a weight |
| In which order are numbers added, and where are they rounded? | rheon |

Bytes of other engines are not a goal: nobody else can check them, they hold on one kind of GPU, and they tie rheon to that
engine's choices.

## Promises

For supported models and settings. What anyone plugs in has the promises its tests show.

| Promise | Compared with | How closely | When |
| ---- | ---- | ---- | ---- |
| **Right** | The authors' public code, at a fixed version | Within limits set per operation | Always |
| **Repeatable** | The same input, settings, version and hardware | Every byte | Always |
| **Independent** | The same conversation in rheon, read one token at a time, on one host | Every byte | The goal for normal use, claimed per path and host once its tests pass |
| **Portable** | rheon's CPU | Every byte | Per path and backend, where tests show it |
| **Replay** | A recorded run of MLX or the reference prototype | Every byte, on the GPU it was recorded on | A test tool |

- **Independent** means that how a prompt is cut, who shares a step, what is in memory and which qualified host computes a
  part change no byte. So only the tokens matter, not how they were read: guessing ahead, prompt windows, reused prompts and
  several hosts need no record of cuts for the numbers' sake. It is what composition invariance
  ([Composition](composition.md)) rests on.
- **Portable** is a claim about paths, not a mode. Metal and the CPU give the same bytes for functions that round alike, and
  not for those that use `exp` or `tanh`; those are checked for accuracy instead.
- **Replay** finds the first difference quickly and keeps the measured quality of the run it replays. It never decides what is
  right.
- A new default needs its own quality test; Replay's measured quality doesn't carry over to it.

## Arithmetic

`rheon_core::arithmetic` says how operations calculate where more than one way is right.

| Type | Values | Meaning |
| ---- | ---- | ---- |
| `Profile` | `Replay` (default), `Native` | Where layers round when the model's code leaves a choice. `Replay` follows the engine that runs are replayed from. `Native` is rheon's own: it rounds as seldom as the model's code or less, and a row rounds by what it reads itself, never by the rows it shares a step with |
| `WeightArithmetic` | `Stored` (default), `Rounded`, `Fused` | Which weights a product with a quantized matrix uses: as stored, rounded to the product's type first, or as stored in an order the backend chooses by the matrix alone, so that many rows equal each alone |
| `RecordArithmetic` | One `WeightArithmetic` per matrix of a record | A matrix without a choice is `Stored` |

- A model's config chooses the profile and passes it to its families; the router's rule for a single pick follows it. GLM-5's
  config defaults to `Replay`; the ready-made GLM-5.3-Flash engine runs `Native`; Qwen3.5 is built `Native`.
- DeepSeek-V4.1's config defaults to `Replay`: its index rounds as the authors' code does, and its read weighs picks in blocks of 64,
  each weight rounded to `bf16` for its product with the value, as the authors' kernel does. `Native` scores the index in `f32` and
  reads `Wide`.
- In `Native`, GLM-5's forward products are `Fused`, except those of heads' maps, and attention rounds `Once` for every row.
  Native attention that rounds `Staged` is refused (`rheon_layers::attn`).
- Rounded weights and product limits belong to replays. A native config with product limits is refused.
- A backend may support one profile only: the CUDA backend answers `Unsupported` for replays.
- *Constraint, not built:* profiles carry no version yet. Saved state and measurements that outlive a process must name the
  arithmetic, and the hardware profile, they were made with.

## Qualification

- **Exact traits** record that a family's kernels give a row the same result whatever other rows, or how many, share the
  call. `ExactOn` (`rheon-core`) is the engine-level bound; families claim `ExactLinear`, `ExactFeedForward`,
  `ExactLatentAttention`, `ExactResidual`, `ExactMoe`, `ExactRoutes` and others in their modules of `rheon-layers`. Fixtures prove the
  claim; the trait only records it.
- **Tests decide where it is qualified:** which shapes, widths and hosts. A host is qualified for an operation if it gives
  the same bytes as the others that may do it. Two kinds of GPU may qualify for experts and not for attention; being qualified
  for experts doesn't allow moving a whole conversation there. Work goes where it is placed either way; qualification is
  measured and reported.

### What independence needs

- Expert outputs kept per pick and combined in the architecture's order, rounded at fixed points (GLM-5:
  `CombineOrder::ExpertId`, ascending id, the shared expert added last).
- Ties decided by the lower number: the lower expert id among equal router scores, the lower position among equal block scores.
- No reduction split across hosts.
- A row's arithmetic chosen by its own keys and sizes, never by how many rows share a call. `Replay` breaks this on purpose:
  GLM-5's replays round prompt chunks of more than 16 rows `Staged` and short ones by row, as the replayed engine does. So
  Independent is a `Native` claim.

## Differences from the authors' code

GLM-5's text model was read in full against the authors' code (Transformers `glm5_next`, `eager` attention and experts, on
the CPU), on tiny made-up models, with every stage of rheon's CPU given the authors' inputs. In `f32` every stage agrees to
about `1e-5` of the row's largest value. In `bf16`, latent attention differs by noise of the same size as the authors' own
`bf16` differs from their `f32`. So the measure is the distance to a more exact answer (their `f32`, same inputs and keys), and
the native profile settles each difference by it:

| Difference | Native |
| ---- | ---- |
| Latent attention: theirs expands keys and values and rounds at each stage; rheon moves the query and result through the head's matrices | Rounds `Once`, for every row: closest to the exact answer, and independent of cuts |
| Delta attention: theirs keeps unit `q` and `k` in `f32` | `f32`, as theirs |
| Block scores: theirs are `f32` | `f32`, with their two scales |
| Pooled keys: theirs round the softmax, each product and the sum | Rounded once |
| A single pick: theirs is divided by its sum when weights are normalized | Theirs |
| Exact ties: theirs takes any | The lower number |
| Division: theirs divides by lengths | Multiplies by reciprocals |
| An index without the unfinished block (`tail` off) | Refused |

Config settings rheon would otherwise ignore are read as theirs are, or refused: a latent layer that reuses the previous
layer's choice (`indexer_types`, `index_topk_*`), a decay without a lower bound, attention biases, tied embeddings and
activations other than SiLU are refused. Defaults (`index_kpool` 16, `n_shared_experts` 1, `swiglu_limit` 10) are theirs.

`Replay` stays GLM-5's config default until `Native` has qualified at real sizes, with compressed weights, over long runs and
on every backend. A regression that repeats there reopens the choice of `Once`.

## Testing and conformance

| Promise | What is compared | Where |
| ---- | ---- | ---- |
| Right | Every stage of made-up models against the authors' public code, in `f32` and `bf16`; compressed weights against their code on the same unpacked weights; each operation against a more exact answer; chosen experts and blocks | CPU, and the GPUs in CI |
| Right, long | Recurrent states after thousands of rows, scores on fixed texts, a quality test before a new default | By hand, recorded |
| Independent | Every schedule against the same conversation read one token at a time: a prompt whole, in pieces around kernel and rounding boundaries, and decoded | CPU with emulated ranks, and the hardware that ships it |
| Portable | Each backend against the CPU | Every backend passes the same suite |
| Replay | Golden fixtures and captured runs, byte for byte | Only on the GPU they come from. Required on another kind of GPU, not yet established by the tests: skip only the byte assertion and report it as skipped, and still check the same inputs for accuracy, repeatability and split against whole (today the fixture helper falls back to a tolerance there) |

- **Limits** are set per operation before it is measured, and checked on inputs not used to set them. A sum of products is
  judged relative to `Σ|x·w|`, so that cancelling terms don't make it impossible, with a small absolute limit near zero.
  Against the authors' code, another pick is allowed only among candidates closer to the cut-off than the scores' allowed
  error. Within rheon, picks must be the same, even at an exact tie.
- **GLM-5's limits** (`rheon-arch-glm5/tests/reference.rs`): each stage within `2^-15` of the row's largest value in `f32`;
  latent attention in `bf16` on average at most 1.15 times as far from the exact answer as theirs, no row further than twice
  theirs plus `2^-6`, near-tie rows left out; the same experts; a whole `f32` run with logits within `2^-12`.
- Fixtures are made by `generate*.py` scripts beside each crate's tests, which import the authors' code and copy none. A
  capture is used once two captures of the same run are bitwise equal. Captured tensors of real models stay out of this
  repository.
- The CPU backend is the byte reference where a path is portable, and an accuracy reference elsewhere.
- Composition invariance is tested per capability: on the CPU with emulated ranks for every supported combination, and on
  hardware for the combinations that ship.
- Tests run with `cargo nextest`. Device tests follow [AGENTS.md](../../AGENTS.md).
- Hardware benchmarks need exclusive use of the hosts and links under test. Every run verifies its live path early and aborts
  fast on a wrong one.

## Measure first

- The scoreboard comes before kernel work, so that work goes where time goes. `rheon-bench` times parts of models on any
  engine that takes part, checks them and compares them.
- **Baselines.** For models that fit in memory, MLX on the same machine. For the rest, the reference prototype where it can run the
  same case, else rheon's own earlier engine. A capability is judged by runs with it on and off on the same hardware, the same
  workload and the same starting cache state; what helps stays on, what doesn't is off by default.
- Its target rows (not all built yet) cover models that fit in memory, where MLX is the engine to beat, and models that don't: time per kept token,
  prompt tokens per second, p95 gaps with helpers, time to first token, peak memory per host, the largest checkpoint at a named
  speed, energy per token. Each is read against a floor from the hardware (weights ÷ memory speed, work ÷ GPU speed, missing
  bytes ÷ disk speed, messages ÷ link speed). A comparison that can't run is marked as such.
- A kernel result counts only at real sizes, with weights larger than the GPU's caches, and at the clock that real decoding
  has.
- Nothing ships that makes a row worse beyond noise, unless another gains more and that is written down. If Independent costs
  speed somewhere, the cost is measured, shown and decided there.
- A model that fits in memory must pay nothing for streaming: without experts, no catalog, store, slots or router stops; with
  all experts resident, no loading, slots or waits for them.
