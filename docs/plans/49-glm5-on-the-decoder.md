# GLM-5 on the decoder

GLM-5 is a `Decoder`: its crate is a `Model` of its own mixers (delta attention, one op, and latent attention with its index,
composed of shared parts), the decoder's feed, hyper-connections, ends and `ConcatJoin`, and its loading. What is left is to remove the
whole latent ops, kept only to compare the parts with.

## Steps

| | What | Done when |
| ---- | ---- | ---- |
| 4 | [Its sparse attention by parts](#4-its-sparse-attention-by-parts) | Its latent layers are shared parts, every byte of both profiles kept, and the whole ops gone; or the speed they can't match recorded |
| 5 | [Latent keys](#5-latent-keys), a sketch | Designed only if step 4 keeps the parts |

### 4. Its sparse attention by parts

GLM-5's latent layers become a composition of shared parts, which gain choices that keep the whole op's bytes, in both profiles and on
each backend. The whole op stays only if the parts can't match its speed on Metal ([below](#speed)).

| Shared op | Choice it gains (default keeps today's bytes) |
| ---- | ---- |
| `LayerNorm` (new, beside `RmsNorm`) | Weight, optional bias, eps (GLM-5's `1e-6`) |
| `Linear` | `matmul_by_inputs`: terms added as for a matrix stored by inputs; `matmul` where a backend has one order |
| `GroupedLinearTransposed` (new, beside `GroupedLinear`) | The transposed form, for the keys' map |
| `CopyRows` | Any whole-element width: 2-byte elements copied bit for bit into `out` on Metal |
| `IndexScores` | A scale inside the `relu`. `head_sum` in order or interleaved: Replay's rule: head `h` added to lane `h mod lanes`, each addition rounded, with eight lanes under 32 heads and 32 from 32 on; only the last reduction differs, eight lanes added one after another and rounded each time, 32 added neighbours first in `f32` and rounded once. `DotOrder` (`Sequential`, `Split`, `Blocked`, `Product`), named by how it adds, `Blocked` with today's fallback by default. Each row's block count and offset rows, so a row keeps its own width |
| `PickBest`, `ExpandBlocks` | `BlockOrder`. One predicate for which rows rank, shared by grouping, expansion and checks: `ByScore` when `keep > 0` and `n > topk`, `ByPlace` when `keep > 0` and `(p + 1) / block > keep` |
| `best_blocks` | Generic over a scorer that owns its settings and takes the pooled keys a block has, and a selector that keeps a row's blocks in its order |
| `AttendPicked` | `PickOrder::{Ascending, Blocks}`, duplicates checked once a list; offset rows; `Weighting::Once { profile }` and `Staged`, for one key head whose key and value segments are identical (buffers, offsets, lengths), joined by the backend as the whole op joins them; refused with anything else and by ordinary reads and backward. `Staged` alone takes each row's read length from the host, checked against its picks before `UNPICKED` before anything is gathered. Each source's reads listed or a range a row that the host knows (`PickedReads`), which the parts read when no row of a step ranks |

- **Zero.** The heads' sum of scores starts at `+0` everywhere, once the original scores are captured: intermediate only, as `rank`
  ties `±0`.
- **CUDA** compiles only (#170): its whole op's kernels become its forms, and it still refuses Replay.
- **Exactness.** `ExactLinear<Q>`, and `ExactGroupedLinear<Q>` where latent attention is exact today. The independence test of
  `rheon-backend-cpu`'s `tests/attention.rs` (rows split any way) moves to the composition.

| PR | What | Proven by |
| ---- | ---- | ---- |
| 0 | Captures, on the CPU and Metal, of each whole op's intermediates: latent queries, cached latents, index queries, head weights before scaling, gates, keys, pooled keys, scores (Replay's widened exactly from `T` to `f32`), ids in order, reading. Captures of DeepSeek-V4.1's index and read outputs, its fallback shapes included. The CPU recordings run anywhere. Then the zero | GLM-5's recordings |
| 1–4, 6 | One part at a time moves out of the whole ops into the shared op they then call: `LayerNorm`; grouped maps; `matmul_by_inputs` and `CopyRows`; `IndexScores`; `AttendPicked` | The captures, every byte; each other family's tests and DeepSeek-V4.1's captures |
| 5 | `BlockOrder` and the scorer: the whole ops' ranking moves into `PickBest` and `ExpandBlocks` by score, and `best_blocks` takes a scorer and a selector | The captures, every byte, and their picks by `best_blocks`, `PickBest` and `ExpandBlocks` from their inputs; a test's own scorer (a block key's sum) and selector (a row's latest blocks), each plugged into `best_blocks` beside the other's shared part, against picks worked out by hand; each other family's tests and DeepSeek-V4.1's captures |
| 7 | The composition, and a test-only model of it | GLM-5's recordings, every byte, on the CPU and Metal; the whole op's outputs and caches of every captured case; the state a sequence goes on from, and rows however split, the same as whole |
| 8 | The Metal measurement | [The bar](#speed), met |
| 9a | GLM-5 on the composition, and the proof that stays without the whole op | Recordings; independent checks of scores and choices; boundary fixtures, recorded and near the CPU's on Metal |
| 9b | The whole ops, the captures and the whole-op bench arm removed | Recordings; 9a's tests |

- **Harness.**
  - Rows: `k−1`, `k`, `k+1` and `k+block` rows, a block completed over two steps, and 64 and 65 rows that rank.
  - Index heads: 8, 9, 31, 32 and 33.
  - Widths and sizes: index width 128 with one group of rows crossing sequence lengths 2,063 and 2,064 at blocks of 16; `bf16` index
    widths 5 and 1.
  - Layouts and profiles: segmented caches, several sequences, Replay's mixed schedule and limits.
  - Each part is fed captured inputs and compared with captured outputs; then the whole path is compared with the recordings.

#### Speed

- **Arms:** the parts against the whole op at the original revision, `cbca65f`, and the whole op after PRs 1–6.
- **Sizes:** GLM-5.3-Flash's (its config at its pinned revision) on made-up weights: hidden 4,096, 64 heads, query and value 256,
  latent 512, query rank 1,536, index 32 × 128, `topk` 2,048, blocks of 4. Dense and 4-bit, in both profiles.
- **Decode:**
  - one row at histories 2,047, 2,049, 4,096, 32,768 and 128,000, the cache in segments;
  - one row at 32,768 and 128,000, each cache in one memory with the step's rows behind it, as Metal's growing caches are;
  - four sequences of one row.
- **Prompts:** 16, 17 and 512 rows, at histories 0 and 32,768.
- **Bar:** in every one of these cases, against both baselines, the upper 95% bound of the slowdown, unrounded, is under 5%. Paired blocks, as
  [measuring](../../.agents/skills/bench-protocol/SKILL.md) says.
- **Timed, not a gate:** token-level picking (blocks of 1, 2,048 picks) at 32,768.
- **Measured** ([record](../benchmarks/backends/latent-attention-by-parts.md)): met, with every arm's launches that keep the GPU
  awake 50 µs long: every case passes against both baselines, `parts` 0.63 to 1.03 of the whole op's time and 0.43 to 1.04 of the
  original's, ahead on segmented decode at long histories, four sequences and Replay's long prompts. Three single-row 4-bit
  decode comparisons at 2,047 and 2,049, over at 6 blocks with intervals as wide as their A/A controls', pass timed again at 16.

Picks per group or head, other poolers and scorers, forced blocks, softcap and an FP8 index cache stay out of scope; the choices above
don't preclude them.

### 5. Latent keys

A sketch until step 4's parts are in. A `Keys` choice would carry one latent row a place for every head, each head's query into
latent space and its output out (step 4's maps). GLM-5's index needs a reading of its own: `Keys::Carried` is opaque to
`Reading::read`, and `Indexed` projects its query from `x`, averages keys, rotates and scores without weights. Positions wait for the
first model that has them.

## Not in this plan

Other families' latent attention; GLM-5's indexes beyond its own (another layer's picks, [plan 15](15-composable-models.md#order));
CUDA's device tests ([#170](https://github.com/cylewitruk/rheon/issues/170)).
