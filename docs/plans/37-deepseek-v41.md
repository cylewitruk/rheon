# DeepSeek-V4.1

DeepSeek-V4.1 keeps what GLM-5 has (hyper-connections, routed experts with a shared one, an index) and adds: one key-value head that
keys and values both come from, a window of recent rows read beside compressed entries that an index picks, entries and picks that
layers share, a two-level index, n-gram embeddings inside the stack, and weights in FP8 and FP4 with block scales. It is the first
model rheon composes on the decoder with hyper-connections.

What other families can use goes to the shared crates, each change held against three unlike families: formats with block scales,
rounding in blocks, rotation options and YaRN, attention over several sources, a gated reduction, keeping the best of scores on the
device, states and values that layers share, and arithmetic values of residuals, experts and the head. What only DeepSeek does stays in
`arch-deepseek4`, built from those parts: its keys and reading, the compressor and index as a whole, candidate blocks, the grouped
output, its n-gram part and gate, its token map and chat format.

## What is right

The authors' code: `inference/model.py`, `inference/engram.py` and `inference/kernel.py` of `deepseek-ai/DeepSeek-V4.1-Flash-1017` at
revision `08c8657f02291e11b6f6b63e0e16014f8e748518`, which the README calls the reference implementation. The base
`DeepSeek-V4.1-Flash` at `314113f8a7dadb388215396ba5fbee2c610a04d6` has the same inference files, settings, tokenizer and tensor names.
Transformers has no `deepseek_v41` type, the one the settings name (5.27.0, and its main branch on 2026-12-09), so the authors' code
is the only reference.

The reference runs in two ways:

- **One prompt from place 0, then one token a step.** The compressor's and the window's writes after place 0 assume one token
  (`model.py:476`, `model.py:718`), so fixtures are made that way. Prompts cut anywhere are compared within rheon, against rheon's
  own token-by-token path.
- **Its kernels are TileLang, for CUDA.** The fixture generator runs `model.py` and `engram.py` as they are, with `kernel.py`'s six
  functions replaced by torch functions that follow each kernel's arithmetic: GEMMs that scale each 32-wide block's partial sum
  (`kernel.py:251`, `kernel.py:550`); attention as an online softmax over blocks of 64 entries, exponentials rounded to `bf16` for the
  product with values, the sink added to the denominator, a floor of -10^30 (`kernel.py:324-382`); the quantizers and the balancing as
  written. Until the replacements are checked against outputs captured from the six kernels on a CUDA device, results against them
  are provisional, and the plan says so where it quotes them.

No other engine is in scope for comparison.

| Model type | In scope |
| ---- | ---- |
| `deepseek_v41`, text | Yes |
| Its layer that guesses a block of tokens (DSpark) | No (below) |
| Its vision encoder | No (below) |

## The open checkpoint

From `config.json` (`text_config`): 40 layers of 5,120; 64 query heads of 512 and one key-value head of 512, its last 64 channels
turning; the query through a rank of 1,280; the output in 8 groups through a rank of 1,024 each; a window of 128 rows; 384 experts of
2,304, 6 a row, one shared; `sqrtsoftplus` scores, a bias to pick, weights divided by their sum and scaled by 1.5; SwiGLU limited at
10; RMSNorm epsilon 10^-20; 4 streams, 20 rounds of balancing, mix epsilon 10^-6; a context of 1,048,576 rows. Token ids: begin 0,
end 1; the model's pad, which the n-gram hash uses, is 2 (`engram_pad_token_id`), apart from the tokenizer configuration's padding.

| Layers (0-based) | Compression | Writes | Reads |
| ---- | ---- | ---- | ---- |
| 0, 1 | None: the window only | | |
| 2 to 19 | 2 rows to 1 | 2, 8 and 14: entries, index keys, picks | The last source's entries, keys and picks |
| 20 to 39 | 1 to 1 | 20: entries, index keys, picks, candidate blocks; 24, 28, 32 and 36: picks | Layer 20's entries, keys and candidates; the last source's picks |

Every layer also writes its own window. Rotation: theta 10^4 in window-only layers; 1.6 · 10^5 with YaRN (factor 16, 65,536 rows,
`beta_fast` 32, `beta_slow` 1) in the others, the index's included. Index: 32 heads of 128, the best 512 entries; layer 20 first keeps
the best 2,048 blocks of 8 entries. N-gram embeddings before layers 1 and 14: n-grams of 2 to 4 tokens, 8 heads each, rows of 256,
tables of 384,006,168 and 384,016,682 rows, a compressed vocabulary of 99,092. Optional parts the settings turn on: 3 DSpark layers
of 128 experts, 3 a row; a vision encoder of 32 layers.

Stored, from the 48 shards' headers (475.24 GiB, no `model.` prefix):

| Part | Stored as | Size |
| ---- | ---- | ---- |
| Routed experts of the 40 layers, `layers.{l}.ffn.experts.{e}.w{1,2,3}` | FP4 E2M1, two to a byte, low nibble first, as `I8` `[out, in / 2]`; an E8M0 scale per 32 inputs, `F8_E8M0` `[out, in / 32]`; 18,800,640 bytes an expert | 268.95 GiB |
| N-gram tables, `layers.{1,14}.engram.embed` | Values FP8 E4M3 `[rows, 256]` and scales E8M0 `[rows, 8]`, two tensors | 188.83 GiB |
| Everything else the text model uses | FP8 E4M3 with an E8M0 scale per 32 × 32 block (attention, shared experts, n-gram projections); `bf16` (embedding, head, norms, router, compressors, the index's `wk` and `weights_proj`); `f32` (hyper-connection mixes, sinks, router biases) | 9.17 GiB |
| DSpark and vision | | 8.3 GiB |

`quantization_config`: `fp8`, activations `dynamic`, weight blocks `[32, 32]`, scales `ue8m0`, experts `fp4`.

**On the hardware in scope**, two Apple silicon hosts of 64 and 48 GB: the 9.17 GiB fit either host; experts and tables are read from
disk. A decoded row reads at most 240 experts (4.51 GB, cold) and 48 table rows of 264 bytes, so the store's hit rate decides the
speed. Caches are small at the lengths measured: at 1,048,576 rows the compressed entries and index keys of one sequence take 3.125 GiB
decoded in `bf16`, 0.87 GiB packed. The real checkpoint runs first from its own shards, on the 48 GB host, which alone has the disk room
today; a contiguous copy of the text experts needs another 269 GiB. Peak memory (resident weights, slots, prompt scratch, caches) is
budgeted and measured in step 8.

## The model

| | DeepSeek-V4.1 | GLM-5 |
| ---- | ---- | ---- |
| Built as | A `Decoder` of parts | An architecture of its own |
| Residuals | Hyper-connections: a sublayer's input mixed by the previous sublayer's `pre`; mixes projected from the raw streams, then scaled; the head reads the streams by the last `pre` | Hyper-connections: a sublayer's own `pre`; mixes from normed streams; the head reads their mean |
| Attention | One key-value head of 512, its last 64 channels turning; the window and picked entries in one softmax, with a sink | Latent attention without positions, per-head key and value matrices |
| Index | Weighted `relu` scores of compressed entries with `bf16` roundings; shared keys and picks; candidate blocks in some layers | Weighted `relu` scores of pooled blocks, in two profiles |
| Experts | FP4; the pick's weight multiplies the activation before the down product; routed and shared outputs summed in `f32`, rounded once | MLX affine; weighted outputs added in `T` |
| Head | Logits in `f32` from rows in `bf16` | In `T` |
| Weights | FP8 and FP4 with block scales; activations rounded to FP8 before each such product | MLX affine |

### Floats with block scales

**A block encoding is a value in core** (`BlockEncoding`: element type, block width, scale type, the floor of `amax`, how the scale is
rounded), beside the other values plan stages share. It describes a row rounded or stored in blocks, whoever uses it: a format's
weights and inputs, a state's cache, a model's own rounding. The three the reference uses:

| Use | Element | Block | Scale | `amax` floor | Scale |
| ---- | ---- | ---- | ---- | ---- | ---- |
| Products' inputs, window rows | E4M3, clamped to ±448 | 32 | E8M0 | 10^-4 | `2^ceil(log2(amax / 448))` |
| Index queries and keys | E2M1, clamped to ±6 | 32 | E8M0 | 6 · 2^-126 | `2^ceil(log2(amax / 6))` |
| Compressed entries | E2M1, clamped to ±6 | 16 | E4M3 | 6 · 2^-9 | `amax / 6` rounded to E4M3, before dividing |

Values are divided by the scale, clamped, rounded to the element type (to nearest, ties to even), and multiplied back in `f32`
(`kernel.py:74-90`, `kernel.py:159-170`). TileLang's `clamp` is `min(max(x, lo), hi)`, whose NaN follows the target's: on CUDA both
ignore NaN, so a value that isn't a number becomes the least. Under scales that are powers of two, a block with an infinity has an
infinite scale, which E8M0 stores as its largest, as CUDA's conversions to FP8 types saturate; a scale rounded to E4M3 is at most 448.
A product reads its input as stored: each block's sum times the stored scale.

- **Rounding a row in blocks** is a `layers-base` family, `RoundBlocks`, taking a `BlockEncoding`: written back decoded (`T`), or
  packed with its scales.
- **A format crate, `rheon-quant-fp`,** holds weights in block-scaled floats. It reads `quantization_config`, and owns the logical
  shapes and the scales; the order of two values in a byte is core's (`Minifloat::codes`), which packed rows share. FP4 stays
  the `I8` `[out, in / 2]` that safetensors has, read through the reader's raw tensors (`Raw`), so core gains no type of half a byte. Layouts: FP8 with 32 × 32 blocks, and its exact per-row form (MXFP8, what
  Metal's kernels read); FP4 with a scale per 32 inputs (MXFP4). Block sizes are values: DeepSeek-V3's 128 × 128 is the same layout.
  With `dynamic` activations, a product rounds its input with `RoundBlocks` first and adds as the reference does: each run of
  elements that share both scales summed, times the input's scale, times the weights', in `f32`, rounded once. A product that
  doesn't round its input is that of the decoded values.
- **Three families:** Llama in FP8 (products and their inputs only), gpt-oss (MXFP4 experts, inputs not rounded: the value turns it
  off), Mamba (products only; its scan stays `f32`). NVFP4 is another encoding of the same kind (E4M3 scales per 16 and a scale per
  tensor), for later.
- **Reading the shards.** The safetensors reader opens `F8_E4M3` as a raw tensor already; `F8_E8M0` joins it (`raw_size`). `DiskRows`
  and the expert reader in `rheon-experts-ssd` read raw tensors by the checked byte ranges `Places::raw` already gives, instead of typed
  places; only `rheon-quant-fp` interprets the bytes.
- **Speed:** on Metal, products computing this arithmetic, the input's rounding a pass of its own or inside the product, measured
  in step 6; MLX's `mxfp4` and `mxfp8` kernels, which don't, are timed beside them.

`wo_a` is a product of this format; the authors convert it to `bf16` and round its input in place (`convert.py:157`,
`model.py:784-789`), which gives the same values. The model's fixture checks that (step 4).

### Rotation: the last channels, adjacent pairs, YaRN, and turning back

In `rheon-layers-attn`:

- **`RotateParams`** gains which channels turn (`First`, `Last`) and how they pair (`Halves`, `Adjacent`). Defaults are today's, so
  every model's bytes stay. Three families: Llama and Qwen pair halves; GPT-J pairs adjacent channels; Mamba has no rotation.
- **`Scaling::Yarn { factor, original, beta_fast, beta_slow }`**, as the pinned reference computes it (`model.py:376-389`): the band's
  ends `dim · ln(original / (beta · 2π)) / (2 · ln(theta))`, floored at 0 and ceiled at `dim - 1`, at least 10^-3 wide; frequencies
  below it kept, above it divided by `factor`, mixed linearly within it; no scaling of attention. Another family's YaRN is checked
  against this before it is reused.
- **Turning back:** a forward family that turns rows of `T` by the opposite angle, the arithmetic of `RotateBack` (which turns `f32`
  gradients). A head's output carries the turned channels of the values it read; they are turned back by the query's place.

### Attention over several sources, with a sink

`AttendPicked` reads one cache by picks. It gains a list of sources, each a cache and each row's picks in it (places of that source,
ascending, then `UNPICKED`), read by one softmax with an optional sink, the sources in order. Qwen4's reading is one source, its bytes
unchanged. Three families: Gemma 3 (a window and global rows could be two sources), Qwen4 (one), Mamba (none). A row with nothing to
read gives zeros.

Speed: heads of 512, with 64 query heads on one key-value head, are measured alone on Metal, one kernel against two halves of the head.

### Weights rounded in blocks of picks

The reference's attention kernel (`kernel.py:324-382`) reads a row's picks in blocks of 64 slots, as an online softmax, the blocks in
order. `Combining` gains how weights meet values (`Weighting`): `Wide` (the default, today's: the softmax and its products in `f32` or
wider, in an order fixed by the row's reads alone), or `Blocks { slots, rounded }`, the kernel's, `slots` above 0 and `rounded` a
float type. For each head of a row, all in `f32`:

1. `m = -10^30`, `D = 0`, and `N = 0` for each channel of the value.
2. Each pick's score is its query's product with the key, times the scale, once; then the score steps, in order.
3. For each block of `slots` slots, in order: `m' = max(m, the block's largest score)`, `a = exp(m - m')`, each pick's
   `e = exp(score - m')`; `D = a · D + (the block's sum of its e)`, that sum taken before it is added; `N = a · N + Σ round(e) · value`,
   each `e` rounded to `rounded` for its product; then `m = m'`.
4. `D += exp(sink - m)`, if there is a sink, once; the output is `N / D`, rounded to `T`.

An empty slot takes a slot, weighs nothing and reads no value; a block with no pick leaves `m`, `D` and `N` as they were. A row with no
pick gives zeros, sink or none, as every picked read does. Otherwise a NaN score or sink makes that head's channels NaN, and only
those. Only
`AttendPicked` reads by blocks: `Attend`, its normalized forward and every backward refuse them before anything is encoded, until a
family needs them.

A row's slots are its sources in order, each `width` slots wide (its picks' width): its picks ascending, then empty slots. So a pick's
slot is the widths of the sources before its own plus its rank among the row's picks there, fixed by the row alone, the same whatever
the cuts and whatever shares the step. The reference lays slots out by how it was run: a prompt's window is as wide as the prompt if
that is shorter than the window, and a decoded row whose window isn't full lists its empty slots first. rheon's layout is the
reference's for a prompt at least as long as the window, and for every row decoded after it; for shorter ones the blocks can differ,
and with them a weight's rounding.

Three families: DeepSeek-V4.1 (`Replay`), Qwen4 (`Wide`), Llama 3's reference (rounds normalized probabilities to its type before the
values: a third choice, not built). On a device, the blocks are logical: a kernel may load and reduce as it likes, as long as each
weight is taken against the largest score of its own and earlier blocks, and a row's reductions are fixed by its reads alone, so cuts
and batches change no byte on one backend. Equal bytes across backends are claimed where measured, as for every read that uses `exp`.

### States and values that layers share

A decoder mixer names one `StateUse` today, and its stage takes one activation and returns one (`decoder/mod.rs:157`, `:1264`). A
DeepSeek layer writes its own window, writes or reads a source's entries and index keys, and writes or reads picks and candidates. So:

- **A part names a list of state uses,** each a state it writes or one it reads, as `Effect` already allows a state one writer and any
  readers, and a `Mixer` is handed one held state per use (`rheon-mixers`' `Mixer` takes one today). Llama and Mamba name one; a Gemma 3n
  layer that reads another's cache names two.
- **Values of the step** that one part writes and later parts read: per-row picks, as places of the source that made them, and
  candidate masks. The IR's mixer stage (`rheon-core` `ir`) gains values in and out beside its activation. They live from the writer to
  the last reader, are planned like activations, and are carried across the step's cuts (a stage of rows from the host, a split for
  experts on several hosts). A checked step's partial keep and a fork don't keep them: they are made again from the kept states.

### A gated reduction of blocks of rows

`PoolGated` in `rheon-layers-attn`: for each complete block of `r` rows and each channel, `Σ_j softmax_j(g_j + offset_j) · v_j`, in
`f32`, the output rounded to `T`; the offset per place in the block optional. Its arithmetic (what its inputs are rounded to) is a value.
DeepSeek's compressor (`model.py:464-485`: `f32` projections, no offset, rounded to `T` before its RMSNorm) and GLM-5's pooled index keys
(rounded, layer-normed keys, rounded gates, offsets) both use it; GLM-5 moves onto it with its bytes unchanged. Qwen4's `PoolKeys` (a
mean) stays.

### Keeping the best of scores, on the device

`PickBest` in `rheon-layers-attn`: each row's best `k` of given scores, by `rheon_core::rank` (higher first, the earlier among equal,
NaN last), written ascending by place, then `UNPICKED`. Only eligible places are picked: each row's first `n` (its own count), and of
those the ones an optional mask allows; a row with fewer than `k` eligible gets them all, then `UNPICKED`. A score of -∞ doesn't exclude
a place; eligibility does. Qwen4's `PickBlocks` becomes its scores, `PickBest`, then its own expansion of blocks to places and its tail,
its bytes unchanged. A row's block maximum is `RowBlockMax` (`layers-base`): the maximum of each block of `b` values,
padded with -∞. Both are primitives named for what they do; what DeepSeek does with them is its own.

### Arithmetic values of residuals, experts and the head

Each with today's behaviour as its default, so older families' bytes stay:

| Where | Value | Today | DeepSeek-V4.1 |
| ---- | ---- | ---- | ---- |
| `HyperParams` | The `pre` a sublayer's input is mixed by | Its own | The previous sublayer's; the first is `[1, 0, …, 0]` |
| `HyperParams` | Mixes | Projected from the normed streams | Projected from the raw streams, then times their inverse RMS (`model.py:953-957`) |
| `HyperParams` | The sublayer's norm | As built | Rounded once (`NormRounding::Once`) |
| `HyperParams` | Write-back | `T(T(T(post) · out) + T(Σ T(comb) · stream))` | `T(post · out + Σ comb · stream)` |
| `HyperParams` | What the head reads | `T(Σ stream / S)`, then the last norm | `T(Σ pre · stream)` by the last `pre`, then the last norm rounded once (`model.py:1271`, `:288`) |
| `SwigluParams` | Rounding | `T(T(silu(gate)) × up)` | `T(silu(gate) · up)`, in `f32` |
| `Swiglu` expert | The pick's weight | On the output | On the activation, in `f32`, before its rounding to the down product's input (`model.py:843-853`) |
| `MoeCombine` | Sum | Each weighted term and addition in `T`, the shared expert added after | Routed outputs by expert id, then the shared expert's, in `f32`, rounded once (`model.py:894-906`) |
| `TableParams` | The head's logits | In `T` | `f32`, a product of rows in `T` and the `bf16` matrix with `f32` output, as the router's logits are made (`model.py:1010-1014`) |

With a `pre` from the previous sublayer, the residual carries it beside the streams: `[rows, S]` in `f32`, passed through token parts
(the n-gram parts sit between sublayers) and selected with the streams where the decoder keeps only some rows (`LastRows`). The route's
weights reach the experts when they apply them, on the plain path and split across hosts: the request to an owning peer
(`rheon-parallel-expert`) carries each pick's weight. Routing on the device is left out: `Packed` takes no bias to pick, and Metal's
device route is `Softmax`; this model routes on the host (`Parted`). Three families: GLM-5
(the defaults), Qwen4 (`GatedStreams`, untouched), Mixtral and Qwen3 (experts weighted on their output, rounding as today), Mamba (none
of these). The router needs nothing new: `Parted<SqrtSoftplus, Best, OfScores>` with the bias to pick, `OfScoresParams { normalize:
Several, epsilon: 1e-20, scale: 1.5 }`, logits in `f32` from the `bf16` matrix; the SwiGLU limit is `SwigluParams::clamp` as built.

### Tables with scales

The n-gram tables are two tensors, values and scales. `rheon-quant-fp` gains a `TableRows` over two `TableRows` (each, on disk,
`rheon-experts-ssd`'s `DiskRows`), gathering both planes in the same order of ids and giving decoded `bf16` rows; file reading stays in
`rheon-experts-ssd`. The decoder uploads them as it uploads any rows from the host.

### N-gram hashing

`NGramHash` (`rheon-layers-embed`) gains separate `fill` and `stop`: what a history before the sequence becomes, and what blocks a
history. DeepSeek fills with its pad's compressed id, and a real pad token in the text is history like any other; image spans would
stop it (`engram.py:160-184`). Qwen4 uses one token for both, its bytes unchanged. It also gains an optional map of token ids, a table
of `u32`: `NGramIds` maps the step's tokens through it before hashing them and keeping them as history, so the hash reads mapped ids
while the embedding reads the step's own tokens, from the same buffer (`engram.py:164`, `model.py:1255-1256`). Qwen4 has none. The search for table sizes, the next unused primes
above a number, moves from `arch-qwen4` to `rheon-layers-embed`. Three families: Qwen4 (both), DeepSeek, Mamba (none).

### What `arch-deepseek4` holds

- **Attention is one `Mixer` of its own,** not `Attention<K, …>`: its index needs the query's low-rank `qr`, which a `Reading` can't see
  through `Keys`' contract, and it uses several states. Its parts move to `rheon-mixers`' choices when another family uses them (latent
  attention would need per-head matrices around the shared head; that is unproven).
- **The head:** `RMSNorm(kv · x)`, 512 wide, its last 64 channels turned at the row's place, then all 512 rounded to FP8 in blocks of 32;
  both key and value of every query head. The query: `qr = RMSNorm(wq_a · x)`, then `wq_b · qr`, its last 64 turned. The output's last 64
  turned back, then the grouped output.
- **Reading:** the window (the last 128 rows of its own cache) and the picked entries, through `AttendPicked` with two sources and a
  sink, scaled by `512^-1/2`; the window `128` slots wide and the entries `512`. Under `Replay` (the default) the weights are
  `Blocks { slots: 64, rounded: bf16 }`, as the reference's kernel; under `Native`, `Wide`. One setting, the model's profile, chooses
  both this and the index's arithmetic.
- **Compressor,** at a source. Ratio 1: `RMSNorm(wkv · x)`, one `bf16` product and one norm, no gate. Ratio 2: `wkv · x` and `wgate · x`
  in `f32`, `PoolGated`, rounded to `T`, then `RMSNorm` (`model.py:461-485`). Entry `j` stands for place `j · r`, is turned there, rounded
  to FP4 (blocks of 16, E4M3), and is visible to place `p` when `j < (p + 1) / r`. An unfinished group waits in a `Pooled` state, whose
  kept-prefix accounting serves checks and forks.
- **Index:** `q = wq_b · qr`, 32 heads of 128, turned and rounded to FP4; keys `RMSNorm(wk · e)` of each entry before it turns, turned
  and rounded to FP4; scores `Σ_h relu(q_h · k) · w_h`, `w = weights_proj · x · (128 · 32)^-1/2`, with the reference's `bf16` roundings
  (`model.py:551-558`) under the `Replay` profile (the default; CPU and Metal) and in `f32` under `Native` (CUDA's only one);
  `PickBest` of 512, each row's eligible count its visible entries (`model.py:564-581`).
- **Candidates:** at layer 20, `RowBlockMax` over blocks of 8 entries, the block of the newest visible entry set to +∞, `PickBest` of
  2,048 blocks among those holding a visible entry, a mask of their entries; layers 24 to 36 pick inside it (`model.py:584-611`).
- **Picks against the reference:** in each profile, rheon's picks are the same whatever the cuts, batches and forks. Against the
  authors' code, the score-error rule of [reference fixtures](../../.agents/skills/reference-fixtures/SKILL.md) applies at each cutoff
  on its own: candidate blocks first; then entries, given the same candidate mask on both sides; end to end, only with candidate
  boundaries that aren't near a tie. A fixture has a near tie at each cutoff.
- **The grouped output:** eight products of the format on the slices of `wo_a`, one per group of 8 heads, then `wo_b`. How the slices
  are passed (views, or `CopyRows`) is step 2's design; a fused grouped product is a backend's choice, measured.
- **N-gram part:** its own `TokenPart`, before layers 1 and 14. `NGramIds` maps the step's tokens to compressed ids by the model's map
  and hashes those; its kept history holds compressed ids, as the reference's does. Two tokens that map to one compressed id keep their
  own embedding rows and, after the same history, hash alike: a fixture case. Rows come through `TableRows`; `wkv · rows` gives a key per stream and one value; then for each stream `s`,
  `s + sigmoid(copysign(sqrt(max(|d|, 10^-6)), d)) · value`, one rounding after the addition, where
  `d = Σ s · (q_w · k_w) · key · (mean(s²) + ε)^-1/2 · (mean(key²) + ε)^-1/2 · 5120^-1/2` in `f32`, `ε = 10^-20` (`model.py:350-365`); a
  zero stream or key is a fixture case. Qwen4's part (with its convolution) and `StreamGate` stay as they are.
- **Settings it derives:** the token map, each id's decoding with special tokens kept, normalized as the authors do (NFKC, NFD,
  accents stripped, lowercase, runs of white space to one, a lone space kept, stripped), the raw token where decoding gives U+FFFD and
  the decoded text where normalizing empties it, numbered in order of first appearance (`engram.py:17-59`), through `rheon-tokens`'
  tokenizer and normalizers (`rheon-tokens` gains an id's raw spelling in the vocabulary, which decoding to bytes doesn't give); the multipliers, numpy's `default_rng(10007 · layer).integers(0, bound, 4) · 2 + 1`, numpy's seeding and
  bounded integers reproduced; the table sizes and offsets. All of them are compared whole against the reference: the map (and its
  99,092), multipliers, offsets, and row ids with an interior pad and partial UTF-8 tokens.
- **Chat:** the format of `encoding/encoding.py` (thinking modes, `reasoning_effort`, DSML tool calls), its `test_encoding.py` cases as
  fixtures.

### GLM-5 and Qwen4 on the shared pieces

Each family's bytes are recorded before anything moves, then held.

- **GLM-5's pooled keys.** Its index lives in each backend's `LatentAttention`, which pools there through that backend's `PoolGated`,
  given exactly the rows of the blocks a step completes: the CPU with the function its `pool_gated` runs, Metal and CUDA with their
  `pool` kernels, which become their `PoolGated`. `PoolParams` gains the zero its weighted sum starts from (`SumFrom`): `Positive`,
  as torch adds (DeepSeek's reference), or `Negative`, as adding from the first term does (GLM-5's, on every backend); they differ
  only where every term is `-0`. Each backend keeps its own `exp` and maximum (the CPU's drops NaN, Metal's keeps it). Metal pools
  every form (step 6c); CUDA pools only GLM-5's form, values and gates of `T` with offsets, and refuses others until step 7b.
  `arch-glm5` doesn't change, and its choice of blocks stays its own: it reads them best first, which `PickBest` doesn't give.
- **Qwen4's picks.** `PickBlocks` gives way to three steps, put together in one public function of `rheon-mixers`' `indexed`
  module (`pick_places`) that the `Indexed` mixer calls, each step a contract of `layers-attn`. A row at place `p` sees its
  `(p + 1) / block` complete blocks and keeps `keep = topk / block`; it ranks if `keep > 0` and it sees more. Only rows that rank are
  scored and picked, within a sequence the step's last, in groups of at most 64 rows, each as wide as its last row sees; their
  queries are read where they are.
  1. `RectifiedScores` (new): `[rows, places]` `f32`, of each row of the queries (rows of a buffer), the score of each of its
     sequence's first `min(count, keys)` keys `k`, `(Σ_h max(q_h · k, 0)) / divisor`, in `f32` from the first head, `max` keeping NaN,
     `count` the row's own, given on the host; its other places are unspecified. Qwen4's divisor is `f32(√dim)`, the root taken in
     `f64`. `IndexScores` stays DeepSeek's, weighted, with its profiles; GLM-5's scores are of neither form.
  2. `PickBest` of `keep`, each ranking row's count its complete blocks, uploaded as DeepSeek's are.
  3. `ExpandBlocks` (new): each row's blocks to places, `[rows, picks]` `u32`, `picks = keep · block + (tail ? block - 1 : 0)` as
     `PooledIndex::picks` gives it: the places of each block it reads, in the order given, then at once, if `tail`, those of its
     unfinished block through its own, then `UNPICKED` to the end. A row that ranks reads its row of ids (`[ranking rows, keep]`, in
     order) up to the first `UNPICKED` or block it doesn't see (none if it begins with one); any other reads its first `min((p + 1) /
     block, keep)`. Rows are given as spans (`Span`), each place representable as a pick.

  With no row that ranks, scores and `PickBest` don't run. `PickBlocks` and `PooledRows` go, the scan benchmark moving onto the
  function; `best_blocks` stays, for GLM-5. The bytes stay: `rank` decides both choices, both write blocks ascending, and a row with
  no more blocks than it keeps keeps them all. Scores take the scratch of `PickBlocks`' tiles of rows held together, with groups of
  64 rows for its tiles of 8.
- **On Metal:** `RectifiedScores` from `pooled_scores`, tiles of rows of one sequence, each scoring through the largest count of its
  rows; `PickBest` from a selection by counting, all rows at once, up to 768 places (`pick_counted`, which writes the kept ascending),
  and the radix select above, each row's count read on the device (a mask refused until step 6c); `ExpandBlocks` from `place_picks`,
  which stops at a row's first `UNPICKED`. Speed, with the scan benchmark built from the code before the move and after, as two
  executables on one harness, their picks checked: the checkpoint's index (4 heads of 128) and the dense default (16 of 256), one-row
  decode, four-row batches, contiguous and grown keys, tiles across 768 and 769 blocks, a decoded row beside sequences of other
  lengths, prompts of several tiles. A paired 95% interval of new elapsed time over old for a fixed workload wholly above `1/0.95` is
  a slowdown, fixed before this lands; one across it takes more pairs.
- **On CUDA:** GLM-5's `pool` kernels become CUDA's `PoolGated`. Qwen4 has no CUDA path.
- **Recorded bytes.** From the code before the move, on an Apple silicon host, Metal's tests record: GLM-5's made-up model's logits, a
  prompt in pieces, a draft and decoded tokens, in both profiles, `f32` and `bf16`, dense and 4-bit, on the CPU and Metal; each fixture
  layer's output, latents, index keys, gates and pooled keys on both; Qwen4's made-up models' logits on both; and the padded `u32`
  picks of the mixer's function (calling `PickBlocks` then) on the CPU (Metal's are held equal to them row by row) for several indexes,
  the budget of none and the tail on and off, sequences of unequal lengths with keys cut into segments, rows of ties, NaN and both
  zeros, a step across the budget and a decoded row. Focused cases join them: a pooled channel of `-0` keys under each `SumFrom`, and
  counts of none, equal to the budget and over it. Beside them, the revision, device class and toolchain they were recorded with. After
  the move the same runs give them byte for byte. CUDA's kernels keep their arithmetic and change only which trait encodes them; their
  tests run once with the CPU in the device's place, labelled so, and CUDA's `Native` bytes stay unproven until the old and new code
  run on one device.

### Device work measured alone

Step 6 builds DeepSeek-V4.1's device work on Metal, each piece's forms measured alone at the checkpoint's sizes, and keeps one form
per piece (or one per shape where measurements cross). A form is timed only once it is qualified: it computes the contract's
arithmetic, checked against the CPU at the backend's entry points (exact where the contract owes bytes: picks, masks, maxima, rounding
in blocks; within a stated bound elsewhere). Each piece lands as Metal's implementation of its op family; losing forms are removed.
Step 7 runs the whole model on Metal on the CPU's terms, with its invariances, and CUDA.

- **Measuring:** a kind in `bench/` per piece: its inputs generated, its outputs checked by an independent checker (`f64` or exact
  bytes), the arms paired by `rheon-bench`'s driver, on an Apple silicon host with nothing else on it; results and the host's chip
  and memory recorded in `docs/benchmarks/deepseek4/`, linked from the plan and `docs/status.md`. Decode is one row and four
  independent rows; prompts are 64 rows and 512. Caches are timed contiguous and grown (segments), with scattered picks. Each piece
  records its launches, its copies and its peak live scratch as a callable component; a whole layer's peak is step 8's.
- **Choosing:** for the paired elapsed time of form B over form A, an upper end of the 95% interval at most 0.95 chooses B, a lower
  end at least `1/0.95` chooses A, an interval wholly between chooses the simpler. An interval across either bound is run again with
  24 blocks; if it still is, it is reported inconclusive and the simpler form kept. A crossover by rows (one form for decode, another
  for prompts) is kept only if a row's bytes are the same alone, in a batch and across the switch.
- **Order:** three parts, each its own change, landed in turn: products (6a), the read (6b), the index (6c).

**6a, products in blocks of floats.** Metal gains `RoundBlocks` (decoded and packed) and `Linear` for `rheon-quant-fp`'s matrices:
FP8 in blocks of 32 × 32 as its exact per-row form, and FP4 with a scale per 32 inputs, experts gathered as the affine ones are.
MLX 0.32.4's `fp_quantized.h`, `fp4.h` and `fp8.h` are vendored unmodified beside its other headers, from an installed 0.32.4 wheel
whose other headers match the vendored checksums. Its products (`fp_qmv` scales each lane's partial sums; `fp_qmm_t` dequantizes
the weights to `T` first) don't compute the format's arithmetic: they are a diagnostic, timed beside, never chosen. The forms both
compute the format's: each run of products of codes that share the input's and the weight's scale summed in `f32`, times the input's
scale, then the weight's. Each adds every row's terms in one order, so that a row's bytes don't depend on the rows beside it, nor on
which kernel its count takes: a run's 32 products as a chain of multiply-adds from zero, in order; lane `l` of 32 adds the scaled sums of
runs `l`, `l + 32`, … from zero; the lanes' sums are added as a butterfly (lanes `l ^ 16`, then `l ^ 8`, … `l ^ 1`). Up to 8 rows take
a SIMD group's lanes, a run a lane; more take tiles of the SIMD groups' 8 × 8 matrices, whose multiply-add is that chain on the GPUs
the tests qualify (bytes compared in `f32`), the residues taken in the order of their bits reversed so that each pair the butterfly
adds is complete when its second half is.

| Piece | Forms | Cases `[out, in]` |
| ---- | ---- | ---- |
| A product whose input rounds in blocks (`dynamic`) | The input packed by `RoundBlocks` (codes and scales), then a product reading the packed input; or one kernel rounding each block of the input as it reads it | `wq_a` 1280 × 5120, `wq_b` 32768 × 1280, `wkv` 512 × 5120, the index's `wq_b` 4096 × 1280, `wo_b` 5120 × 8192, the shared expert 2304 × 5120 (gate and up on one rounding of their input) and 5120 × 2304, the n-grams' `wkv` 25600 × 6144 |
| Routed experts, FP4 | The same two, gathered: six picks a row, over rows with repeated and distinct experts, gate and up on one rounding of their input | 2304 × 5120 (twice), 5120 × 2304, of 384 |
| The grouped output | Eight products on rows gathered by `CopyRows`, their outputs copied together, as the model does now; or one grouped call | `wo_a` 8 × (1024 × 4096) |

The grouped call is a new `layers-base` family (`GroupedLinear`): matrices as loaded, one a group, `[out, in]` each, group `g` taking
slice `g` of each row's input, `[rows, groups · in]`, and writing slice `g` of its output, `[rows, groups · out]`. On Metal it extends
`turns`, the one launch that per-head products of separate matrices already take (affine today), to the format: one launch listing the
groups, the vector form up to 8 rows and tiles past that, a group's rows `groups` rows apart; without such a kernel, one row's groups
take a launch each. Both arms are timed from the interleaved heads to the interleaved outputs, copies included, decode and prompt; the
CPU gains it too, and the model takes the winner in step 7.

Products are checked against `f64`: each output within the interval of adding the same exact products in any order, both ends
rounded to `bf16`, on ordinary finite inputs; and against the CPU's fixtures that tell the operations apart (inputs at `bf16`'s
largest, a block with an infinity, the scale's clamp).

**6b, the read.** On Metal: `AttendPicked` over several sources with a sink and `Weighting::Blocks`; `Rotate` of the last channels in
adjacent pairs; `Unrotate`. Heads of 512, 64 query heads on one key-value head (keys and values aliased), scaled by `512^-1/2`, the
window 128 wide and the entries 512 (the window alone at layers 0 and 1). Forms: a threadgroup per head reading all 512 channels; or a
pass of scores and normalization, then two threadgroups per head reading 256 channels of the values each, by the same scores. Both
under `Blocks { 64, bf16 }` and `Wide`. Checked before the grouped output: `Blocks` against the ordered 64-slot recurrence and `Wide`
against its own definition, each within one `bf16` step of its oracle on the reference's fixture; at production shapes within a bound
frozen on separate draws and shown to reject the other weighting; with 63, 64 and 65 slots, padding across sources, a later maximum,
a row with nothing to read and a NaN sink. Timed on contiguous and grown caches, scattered picks; the cost of preparing a segmented
cache is counted.

How 6b is built:

- **Rotation:** Metal's `rotate` takes any channels and pairs, pair `i`'s two channels by `RotateParams::pair`'s rule, and a sign;
  `unrotate` is it with the sine negated, which is the opposite turn's arithmetic exactly. Plain rotations keep their bytes.
- **Sources:** each source's keys and values of a sequence are one view each, as one source's are now: a cut cache joined, once
  when keys and values are the same rows, its copy timed. A launch binds up to four sources, as it binds up to four score steps;
  more are refused as unsupported on Metal, as no family reads more than two. Each source's picks are checked apart before
  anything is loaded by them.
- **`Wide`:** today's kernel over a row's reads, the picks of each source in order, ranked among them alone, so padding in one
  source moves no leaf of another; its values scaled by `2^-k` for the reads' count. With one source those are the reads it has now,
  so Qwen4's bytes stay.
- **`Blocks`:** a kernel that steps through a row's blocks in order, by slots, each source its declared width, each weight against
  the largest score of its own and earlier blocks, as the definition has it; a block of no pick passes. Each head's `e` are summed
  by a fixed tree; `Σ round(e) · value` and the scores are chains in slot and channel order. `Wide` in this kernel, to time it, takes
  blocks of 64 of the row's reads as `Wide`'s tree ranks them, starts from no score (`-∞`) instead of `-10^30`, takes `e` unrounded, scales values by `2^-k` and joins the sink as a score as today's
  kernel does, so one pick of a score below `-10^30` reads its value and a large sink doesn't overflow; a block whose scores are all `-∞`
  adds nothing, and a later finite score still reads.
- **Forms, both weightings:** *by head*, a threadgroup a head, all 512 channels; *heads together*, a threadgroup for 8 heads of one
  key head, each block's 64 keys loaded once for its heads, scores and weighted values as the SIMD groups' 8 × 8 matrix products,
  the value's channels split across 1, 2 or 4 threadgroups that each make the block's scores themselves; and the plan's *scores
  once*, a pass of every head's scores and blocks' normalization (`f32`, 160 KiB a row) and then threadgroups of 256 channels that
  read them, piloted at decode and prompt sizes. One form per weighting, for every row count, unless forms give the same bytes
  alone, cut and in mixed batches.
- **Measured:** a `read` kind in `bench/`: decode at 1 row and 4 independent sequences, prompts at 64 and 512 rows; the window
  alone (layers 0 and 1), and with 512 entries picked of 1,024, 16,384 and 131,072; caches contiguous and grown. A form chosen for
  `Wide` other than today's kernel applies only to reads of several sources, so no other model's bytes change.
- **Checked beyond the 6b paragraph:** a source's padding moving no other source's reads; distinct `first` of each source, an
  empty middle source; one pick below `-10^30` under `Wide`; 64 scores of `-∞` then one finite, and a row of `-∞` under a finite and a `-∞` sink, in
  every form; rotations both ways (done: every channel choice and pairing against the
  CPU, unturned channels byte for byte).

**6c, the index.** On Metal: `IndexScores` with given weights (32 heads of 128, both profiles), `RowBlockMax`, `MaskBlocks`,
`PickBest` with a mask, and `PoolGated`'s other forms (values and gates of `f32`, no offset, from `+0`). Picks are exact on identical
scores; the score-error rule applies at each cutoff apart.

| Piece | Forms | Cases |
| ---- | ---- | ---- |
| `PickBest` | By counting (a thread a place, at most 1,024) or by a threshold | Unmasked, as entries and candidate blocks are picked: 512 of 512, 768, 769 and 1,024 places, and of 524,288 and 1,048,576 (ratios of 2 and 1 at the longest context) by a threshold; 2,048 blocks of up to 131,072. Masked, as the readers of candidates pick: 512 of 1,048,576 places of which at most 16,384 are eligible |
| Candidates | As the model builds them: maxima of blocks of 8, the newest pinned, 2,048 blocks picked, a mask | Entries either side of 16,384 (where candidates start to evict) and at the longest context |
| `IndexScores` | One row to a read of the keys, or eight | Four independent decoded rows apart from eight adjacent prompt rows; entries as above |
| `PoolGated` | The general reduction, or one specialized to blocks of two rows | Width 512: a decode step completing one group, prompts of 64 and 512 rows (32 and 256 groups), with the cost of gathering the unfinished rows; a step completing none launches nothing |

How 6c is built:

- **`IndexScores`:** a kernel whose threadgroups each take 32 keys of a sequence and `R` of its rows, `R` 1 or 8 (the two forms;
  measured, one row won and eight are gone). Each of 4 SIMD groups holds 8 keys' fragments in registers, loaded once for the rows; each
  row's `q_h · k` are 8 × 8 products, heads by keys,
  over the channels in order: the chain of multiply-adds from zero that the tile probe qualifies. A product of `bf16` values whose
  magnitudes are both in `(2^-63, 2^63)`, or zero, is exact in `f32`, so there the chain is the CPU's sum of products in order (its
  `-0` start is lost to the `max` with `+0`); a product past `f32`'s range rounds on the CPU and not in a fused add, which the contract
  allows (it doesn't fix how `q_h · k` is summed). Then, as the CPU has it: `max` keeping NaN, `w_h = weights_h · scale`, each term
  `w_h · max(...)` multiplied and then added to a sum from `+0` in head order, rounded where `Replay` rounds. So a score is the CPU's
  bytes (NaN as NaN) where every input is in that range, `±∞` or NaN, and no product, term or sum is subnormal, which a GPU may
  flush to zero. Where the probe fails, or `T` is `f32`, a lane form adds the products as the CPU does (`acc + q · k`, unfused), and
  is the CPU's bytes on every input but those where a GPU flushes a subnormal. A row's bytes are its own: alone or beside others, they
  are the same. Keys in segments take a launch per run of adjacent segments, as Qwen4's index does, for all
  the sequence's rows; places past a sequence's held keys are written -∞ by a launch of their own (rows' visibility is
  `PickBest`'s counts). Threadgroup memory: each SIMD group's 8 keys by 8 heads, 1 KiB.
- **`PickBest` with a mask:** both forms take the mask by a template flag, and both rank scores by keys made from their bits alone
  (as the threshold did), so that no GPU's flush of a subnormal changes a pick. Counting ranks each eligible place among the eligible alone
  and writes `UNPICKED` from the number kept, the SIMD groups' kept counts added. The threshold scans the visible prefix, counts only
  eligible places' keys, takes `min(eligible, keep)` to find from the first pass's total, applies the mask in the last pass's counts
  and writes too, and writes the rest of a row `UNPICKED` itself. Without a mask both keep today's bytes. A public entry takes a form,
  so both are timed at the same places: 512 of 512, 768, 769 and 1,024, at 1 to 64 rows, which sets the crossover (768 places before
  6c; now counting up to 1,024 places for calls of at most 16 rows and up to 768 for more, `PickForm::chosen`); the threshold alone
  past 1,024, masked or not.
- **`RowBlockMax`:** a thread per block, its values from the first, compared by their bits: NaN (`f32`'s canonical one) if either is NaN, else the larger,
  `+0` over `-0`; the missing ones -∞. The CPU's executor, which took `f32::max` (open on zeros), and the contract
  now state the same rule.
- **`MaskBlocks`:** in one atomic recording, a thread per pick marks its block in a zeroed scratch of a word a block (an atomic store, so duplicate picks are
  one write each), skipping `UNPICKED` and blocks past `places`; then a thread per place writes its byte from its block's mark, so each
  byte has one writer. Two launches; scratch `[rows, ceil(places / block)]` `u32`.
- **`PoolGated`:** today's `pool` kernel takes values and gates of `T` or `f32`, the offset optional and the zero its sums start
  from, by template arguments, so GLM-5's form keeps its bytes; the block's rows fixed at two is the form specialized to pairs
  (measured, it didn't pay and is gone). Near the CPU's within GLM-5's bound (`exp` rounds by GPU); a channel of `-0` gives `+0` from
  `+0` and `-0` from `-0`.
- **Candidates:** timed as the model builds them (`RowBlockMax`, the newest block pinned by `CopyRows` across rows, `PickBest`,
  `MaskBlocks`), a call each, with nothing fused; their launches, copies and scratch recorded.
- **Measured:** an `index` kind in `bench/` with a piece each (`scores`, `pick`, `candidates`, `pool`), the table's cases; keys
  contiguous and grown; the pool with each sequence's held rows, timed with both of its gathers, and a step completing no group shown
  to gather and launch nothing; launches and copies (a blit a span) counted apart.
- **Checked:** scores equal the CPU's bytes in both profiles, both forms, rows alone, in batches and beside other sequences, keys in
  segments, zero keys, a partial tile and unequal key counts, with NaN, `-0` and `±∞` among the inputs; a sum whose fused add differs
  from the CPU's (`q = [-2^127, 2^127]`, `k = [1, 2]`) shown to differ only there, the lane form the CPU's on it; a subnormal term
  (`q = k = 2^-62`, weight `2^-8`) the CPU's or flushed to zero. Picks with and
  without a mask equal the CPU's on identical scores, by counting and by a threshold at the same places: masks of none, some and all,
  a byte other than 1, ties masked out, counts under and over, none and fewer eligible than `keep`, NaN and -∞. `RowBlockMax` and
  `MaskBlocks` the CPU's bytes: a partial last block, both orders of `±0`, all `-0`, a NaN of another payload, picks past `places`, a
  valid pick after `UNPICKED`, a duplicate. Picks from scores within the score-error rule at each cutoff; entries picked under the
  same candidate mask on both sides.

**Not in step 6:** the dense products in `f32` (compressor and head), hyper-connections with a carried `pre`, SwiGLU with weighted
activations and the shared expert's `f32` sum, mapped n-gram ids and `KeyedGate` on Metal are step 7's; caches stored packed are
step 9's.

### The whole model on the devices

Step 7 runs the whole model on Metal (7a), then on CUDA (7b), each its own change. Metal lacks six families whose CPU arithmetic steps 2
and 4 built: `KeyedGate` isn't implemented, and five more refuse DeepSeek's choices. A probe outside the tree, with the six stubbed,
encoded and ran the made-up model of step 4 on Metal; it shows only what else is refused, not any number.

**7a, Metal.**

- **Hyper-connections of DeepSeek's arithmetic** (`HyperArithmetic`): Metal's `enter`, `exit` and `merge` take each choice. The
  sublayer's input is mixed by the previous sublayer's `pre`, read from its mix's third buffer (`[1, 0, …, 0]` for the first), and a
  sublayer writes its own `pre` there when the next or the head reads it. Mixes are projected from the raw streams, then multiplied by
  their inverse RMS; the norm rounds once; the write-back is `T(post · out + Σ comb · stream)`, rounded once. The head's rows are
  `T(Σ pre · stream)` by the last `pre`, then the last norm, rounded once. The defaults keep their bytes (GLM-5's recorded ones, as in
  step 5). Near the CPU's: the mixes take `exp`.
- **SwiGLU's arithmetic** (`SwigluArithmetic`): the activation rounded once, `T(silu(gate) · up)` in `f32`, after the clamp; and
  the pick's weight on the activation, `T(w · (silu(gate) · up))`, before the down product rounds its input in blocks. The routed
  experts read each pick's weight from their rows' weights (`ExpertRows`), in pick order, beside its row; a dense SwiGLU (the shared
  expert) weighs nothing. Metal's `moe_block` takes its sum from the experts' kind (`Sum::of`), as the CPU's does, instead of always
  weighting, so weighted activations aren't weighted again. Near the CPU's: `silu` takes `exp`.
- **The `f32` sum** (`Sum::Added`): Metal's combine, plain and placed, adds a row's outputs in the route's combine order from `+0`,
  then the shared expert's row, in `f32`, rounded once: the CPU's bytes from the same finite outputs where neither an output nor a partial sum is
  subnormal (a GPU may flush one; a two-term case, the least subnormal and the least normal, shows it).
- **Products with `f32` outputs** (`Linear::matmul_wide`) of dense matrices, as the format loads them, for the compressor's
  projections and the head's logits: the dense products' separately typed kernel (`summed`), `T` in and `f32` out, unrounded, a row's
  `f32` bits the same whatever tile width its row count selects, and in a partial last tile. Near the CPU's: the sums are in another order.
- **N-gram ids** (`NGramIds`): `ngram_ids` and `ngram_kept` take `fill` and an optional `stop` apart, and, when a map is given,
  map the step's new tokens through it, so that the hash and the kept history read mapped ids; the kept history's padding stays as
  stored. The CPU's bytes.
- **The keyed gate** (`KeyedGate`): a SIMD group a stream of a row, its lane 0 summing `s · w · key`, `s²` and `key²` in channel order
  (the lanes as `stream_gate` lays them out), then the gate `sigmoid(copysign(sqrt(max(|d|, floor)), d))` in `f32`, keeping the sign
  of a zero `d`, and its lanes writing `T(s + g · value)`. Near the CPU's: Metal's `sigmoid` is another expression of `exp`.
- **The grouped output:** the model calls `GroupedLinear` for `wo_a` on every backend when no group has a bias (the checkpoint's
  have none), and each group's product as now when one has; 6a timed the grouped call on Metal at 0.44 to 0.66 of the copies' time. Where a GPU's grouped kernel can't take several rows (`turns` needs reads by address), Metal's grouped call copies each
  group's rows out, multiplies and joins them, as the model does now, instead of refusing. Each group's bytes are its own product's,
  so the CPU's logits stay, byte for byte against the code before; a biased case is the helper's as before. Metal's test that
  expects several rows to be refused expects the fallback's bytes instead.

Checked on Metal (bounds of "near" are named in each test: a family's own, frozen on draws apart; logits within
`E = max |CPU row| / 16` of the CPU's, the best token the same where the CPU's best leads the next by more than `2E`):

- **Each family** against the CPU, each choice alone and all together, at the made-up model's widths and the checkpoint's; a row's
  bytes the same alone and in a batch; the defaults' bytes unchanged. Experts of unequal weights, with and without a shared row, plain
  and placed. `f32` products' bits across tile widths and a partial last tile, and the head's fixture of logits that tie in `bf16`. The gate's zero
  stream, zero key and `d` of `±0`. N-gram ids across steps, a map sending two tokens to one id, `stop` none, a mapped `stop` other
  than `fill`, and a token past the map failing its batch. The router's logits near the CPU's, its picks the CPU's where clear.
- **The made-up model against the CPU,** both profiles. Each layer from the CPU's own inputs: its writes (window rows, entries, index
  keys), its heads' values before the grouped output and its attention output near the CPU's; its candidates, then its picks under
  the same candidates, the CPU's by the score-error rule at each cutoff (the near-tie fixture). The whole model on tokens whose every
  cutoff is clear, which the test checks first: at each selection (candidate blocks, entries, experts), the least lower bound among
  the kept scores above the greatest upper bound among the eligible ones left out, each score's bounds its allowance: the index's
  score-error rule for blocks and entries, the router's own bound (frozen on draws apart) about the scores experts rank by
  (`sqrtsoftplus` of the logit plus the bias); the pinned newest block apart. The tokens have at least one cutoff of each kind (a row
  that keeps every eligible one has none), and the test records each kind's least separation. Then each layer's candidates, picks and
  experts (as sets of ids, their weights matched by id) are the CPU's, and every row's logits finite and near.
- **Step 4's invariances byte for byte,** both profiles, ties included: a prompt in pieces, then decoding, as the whole; cuts inside a
  compression group and inside a candidate block; checks kept in none, part and all, and a branch from inside a group, each continued
  as a replay; a later entry or token changing no earlier pick or row; sequences of other places and lengths side by side as alone.

**7b, CUDA,** under `Native`, its only profile. Its prerequisites: the `quant-fp` feature and the format's products (step 1); the
embedding ops' feature; `RoundBlocks`, `GroupedLinear`, the rotation options and `Unrotate`; `AttendPicked` over several sources
(`Wide`); `IndexScores`, `PickBest` with a mask, `RowBlockMax`, `MaskBlocks` and `PoolGated`'s other forms; and 7a's six.

CUDA's kernels compute the CPU's arithmetic: a thread an output (a block a row where a row's threads share a value), sums in the
CPU's order from the CPU's starting zeros, contraction to fused multiply-adds off and subnormals kept (`fmad` and `ftz` off). So
each family below is the CPU's bytes, NaN as NaN (a payload the CPU fixes, such as `RowBlockMax`'s canonical one, written as it),
except where a value goes through the device's `exp`, `tanh`, `sin` or `cos` (near the CPU's, within the family's bound). With no device to
time on, each piece is one kernel, chosen for being the CPU's loop: no forms; speed is step 8's, on a device.

- **The format** (`quant-fp`): `rheon-quant-fp`'s matrices held as codes and scales, FP8's 32 × 32 blocks given a scale per row and
  block of 32 columns at load (the scales of a slice of rows taken from its own first row), as on Metal; FP4 has a scale a row and
  block of 32 columns as stored. A product is the CPU's `blocks_product`: the input split once by `RoundBlocks` into codes and
  scales (a launch of its own), then a thread an output adding each run's products in order from `-0` (the CPU's `dot`), times the
  input's scale, times the weight's, the runs added in order from `+0`. Routed experts (FP4) are gathered as the affine ones are and read in place from
  their records (`Stored` for `BlockLayout`: FP4 and FP8 of a scale a row; FP8 of shared-row scales from a record refused, as on
  Metal). Products of blocks transposed, of rounded weights, with a bias, or as embeddings are refused, as on Metal; the model has
  none. A matrix's layout, by which reads are checked, becomes an enum of the built formats' layouts (dense, with its escaped
  form; affine, with its paletted one; blocks), each checked as its own format's is now, in place of today's alias of the affine one
  or the dense one by feature; the expert records' layout stays each format's own (`Stored`).
- **`RoundBlocks`,** decoded and packed, of any `BlockEncoding`: a thread a block, the encoding's width, element type, scale type
  and rule each read apart; the block's largest magnitude, its scale by the rule and each value's code computed in bits as the CPU's
  conversions do; a block whose scale is infinite decodes by it and packs its saturated code, as the CPU's. The CPU's bytes, tested
  on the model's three encodings (window rows and inputs: E4M3 by 32, E8M0 `PowerUp`; index keys: E2M1 by 32, the same scales;
  entries: E2M1 by 16, E4M3 `Nearest`) and on others the constructor allows.
- **Products with `f32` outputs** (`matmul_wide`) of dense matrices: `matmul` writing `f32` unrounded.
- **`GroupedLinear`:** the dense and block products take a column offset and a row stride for their input and output, so a group is
  one launch reading its slice of each row and writing its slice in place, no copies; a block product's packing of its input reads
  the same slice. Each group's bytes are its own product's.
- **Rotation:** `rotate` takes the channels first or last, the pairs halves or adjacent, the place `start + stride · j` (today's
  kernel takes `start + j`, wrong for a stride other than 1, which no caller on CUDA passes yet), and a sign: `Unrotate` is `rotate`
  with the sine negated. Plain rotations keep their bytes. Near the CPU's: the angle's `sin` and `cos` in `f64` are the device's.
- **`AttendPicked`** (`Wide`, a sink, several sources): today's `attend_weights` and `attend_values`, the CPU's `attended`, over reads
  made from the picks. A pick is a place in its sequence; a row's reads are each source's picks in order, each the row `pick - first`
  of that source's keys and values and at place `pick` for the score's steps, both in tables a read each, so one softmax spans the
  sources (`exp` in `f32`, the sums and the values' in `f64`, rounded once). The picks may be written earlier in the same batch, so
  the tables are made by a host check recorded after them, as the token check is (the queue runs it once the work before it is
  done): it reads the rows' picks of each source, checks them as the CPU does (ascending, held, not after the row, then only
  `UNPICKED`), and writes the tables the two kernels read, sized when the call is recorded; a wrong pick fails the batch before
  anything is read by it. `Blocks` is refused (`Native` reads `Wide`).
- **`IndexScores`** (`f32`): a thread a row and key, the CPU's loop: `w_h = weight_h · scale` in `f32`, each head's `q_h · k` added
  in channel order from the CPU's start, `max` with `+0` keeping NaN, `w_h · max(...)` added from `+0` in head order. Keys in
  segments take a launch per run of adjacent segments, each with its first key's place among the sequence's and the rows' stride;
  places past a sequence's held keys are written `-∞` by a launch of their own.
- **`PickBest`** with a mask: a block a row, over its first `min(count, places)` places strided by thread, the eligible ones (a
  mask byte other than 0) ranked by keys made from the scores' bits as Metal's are (the signed zeros tied, every NaN below `-∞`):
  the `keep`-th largest key found by four 8-bit passes of a 256-bin histogram in shared memory, then the places above it and the
  earliest at it written in ascending place order (a block-wide scan, tile by tile), `UNPICKED` for the rest; `min(eligible, keep)`
  of them where fewer are eligible. One form for every count.
- **`RowBlockMax`** (a thread a block, by the scores' bits: NaN if either is, `+0` over `-0`, missing ones `-∞`) and **`MaskBlocks`**
  (a thread a pick marking its block in zeroed scratch by an atomic word, then a thread a place writing its byte): Metal's rules and
  launches.
- **`PoolGated`:** `pool` takes values and gates of `T` or `f32`, the offset optional and the zero its sums start from, so GLM-5's
  form keeps its bytes. Near the CPU's: the softmax takes `exp`.
- **Hyper-connections of DeepSeek's arithmetic:** `enter`, `exit` and `merge` take each choice as Metal's do (`pre` carried in the
  mix's third buffer, raw mixes times their inverse RMS, the norm and write-back rounded once, the head by the last `pre`). Near:
  the mixes take `exp`.
- **SwiGLU's arithmetic, the `f32` sum:** `swiglu` rounds once, in the experts and the dense feed-forward, and in routed experts of
  `PickWeight::Activation` takes a weight per row, each pick's from its rows' weights in pick order (a dense or shared SwiGLU weighs
  nothing); `combine` (which `MoeBlock`'s default calls with `Sum::of`'s sum) adds a row's
  outputs from `+0` in combine order, then
  the shared expert's row, in `f32`, rounded once, the CPU's bytes. Near where `silu` takes `exp`.
- **`NGramIds`, `KeyedGate`** (the `embed` feature): Metal's `ngram_ids` and `ngram_kept`, the CPU's bytes; the gate a block a row
  and stream, thread 0 summing `s · w · key`, `s²` and `key²` in channel order from `-0`, the gate `sigmoid(copysign(sqrt(max(|d|,
  floor)), d))`, and each thread writing `T(s + g · value)`. Near: `sigmoid` takes `exp`.

Checked as on Metal, under `Native`: each family against the CPU (bytes where the CPU's are claimed above, a family's own bound where
`exp` enters), at the made-up model's widths and the checkpoint's; a row alone and in a batch; the defaults' bytes unchanged. The
made-up model against the CPU through `rheon-arch-deepseek4`'s shared test harness, as Metal's are: each layer from the CPU's inputs,
then the whole model, its choices compared directly with the CPU's (routes and passed values as observed) as 7a's test does, then
step 4's invariances byte for byte on one device. The CUDA crate's `quant-fp` feature takes `rheon-quant-fp` as an optional
dependency and `embed` takes `rheon-layers-embed`; a `deepseek` test target needs the families' features; the model and the tokens are
dev-dependencies, and the CPU dev-dependency gains the `embed` and `quant-fp` features. Tests are marked as
needing a CUDA device and run once with the CPU in its place, labelled so; CUDA's own runs stay pending until a device runs them.
Without a device the joined kernel sources are compiled to PTX by clang's NVPTX target, NVRTC's built-ins declared, with contraction
off: a check that they compile, not NVRTC's; NVRTC's compile, loading and numbers are a device host's.

**Not in step 7:** keys in segments a launch each, candidates pinned by copies, and a cut cache joined by a copy (step 6's not-yets,
ranked by step 8's measurements); a layer's peak scratch, measured with the model's (step 8); caches stored packed (step 9).

### The real checkpoint on one host

Step 8 runs the checkpoint from its own shards on the 48 GB host's GPU (Metal), under `Replay`, the profile the reference is replayed
from, in three parts, each its own change: the model through the builder, checked against the reference on a cut (8a); its chat
format and serving (8b); its measurements (8c).

**8a, the model through the builder.**

- **A family** on the [builder](../design/composition.md#builder) (`rheon::ready::deepseek4`, behind a `deepseek4` feature that turns on `quant-fp` and `embed` in
  the CPU and Metal backends), not a `ready::deepseek_v41` module: a `Family` of routed kind tagged `deepseek_v41` and
  `deepseek_v41_text`. `prepare` reads the settings (layers and experts counted from them), `BlockFloat` from `quantization_config`
  and the token map from the folder's `tokenizer.json`, on bare ids too; the catalog and experts' names are the text layers'
  (`w1`, `w3`, `w2` unstacked, one expert a name; DSpark and vision are never asked for); the router is `sqrtsoftplus` with its
  bias, on the host; `load` takes the experts by `Places::raw` into the builder's store, with the stored arithmetic, and each n-gram
  table as `ScaledRows<DiskRows, DiskRows>`, kept for the run's report as Qwen4's are; `LoadRouted`'s agreement, descriptor and
  first state as the other routed families have them. `Config` gains `ExpertArithmetic`. The engine is pinned to `Replay`: the
  index's `bf16` roundings and the read's weights in blocks of 64 rounded to `bf16`. A preset (`ready/deepseek4.toml`); Qwen4's
  `TableSettings` moves to the shared sections, as this is its second use. 8a runs through the builder by ids; the program's
  detection and dispatch need the text path, and come with 8b.
- **Names checked:** an ignored test reads the real index and finds every tensor the loader and catalog ask for, of the dtype and
  shape the plan's header table gives, and `quantization_config` as `BlockFloat` reads it.
- **From disk on the made-up model first:** step 7a's whole-model test with its experts from disk (`OnDemand` over raw records the
  fixture writes in the checkpoint's form) and its tables as `DiskRows`, on Metal: the same bytes as `Resident` and resident tables.
- **The cut:** a tool beside the generator (`tests/fixtures/cut.py`) writes a smaller checkpoint of the same form from the shards:
  layers 0 to 25, whole and at their own places, so that each keeps its number, its sources and its n-gram hash, which is seeded by
  the layer's number (the window alone; both n-gram layers; sources of entries, keys and picks of both compressions with their
  readers; the candidates' source, its readers, and layers that pick inside the candidates); 16 experts a layer, the first by id,
  the router's rows and biases sliced to them, the shared expert whole; the embedding, the last norm and the head whole; the
  settings' other values as they are (`max_position_embeddings` and YaRN's original context of 65,536 included),
  `num_hidden_layers` 26 and `n_routed_experts` 16; vision and DSpark off. Both sides run the cut. The two shards that hold the
  n-gram tables (with four other tensors each) are linked beside the cut whole, and its index names all six of each from them, the
  cut's own shards holding none of them, so no name is held twice and rheon reads the tables whole from disk. The reference reads a
  compact directory of its own (`convert.py`'s output, the tables' gathered rows). The reference computes the original hash ids, then, just before the authors' `ParallelEngramEmbedding` reads them,
  maps each to its row in a compact table of the rows the prompts read; the tool checks every gathered row's FP8 values and E8M0
  scales against the shards, repeated ids in order. The reference runs as step 4's generator runs it (`model.py` with the six
  kernels' replacements, the experts through `convert.py`), but every sum the authors' code leaves to torch is added as rheon's CPU
  adds it, in order from `+0` in `f32`, and its exponentials, logarithms and rotations are taken as rheon's CPU takes them: the
  hyper-connections' mixes and balancing; the RMS norms, their mean of squares inverted as `1 / sqrt`; the products of unquantized
  weights (the router, the compressors, the index's weights); the grouped output's `wo_a`, in blocks of the inputs' 32; the
  attention's scores, exponentials and weighted values; the n-gram gate; the compressors' pooling; the router's `sqrt(softplus)`;
  SwiGLU's `silu`, as `v · (1 / (1 + exp(-v)))`; the rotations, each angle's sine and cosine taken in `f64` and rounded to `f32`,
  each pair turned without a fused multiply-add. The window's picks are always as wide as the window, as the authors' decoding has them:
  their prefill of a prompt shorter than the window narrows them, which moves the entries' picks to other blocks of 64 of the read. The quantized products keep the kernels' replacements, whose block sums are exact on
  the cut. The authors' code leaves these orders and functions to the library: torch's CPU products sum in an order that changes with
  the matrix's shape and row count, and its vectorized `exp`, `log1p`, `silu`, `sin`, `cos` and complex product differ from the
  system's in the last place on up to a quarter of inputs; each now and then moves a value across a `bf16` or FP8 step, and that
  grows through the layers. On the made-up cuts, the hyper-connections and norms alone in order were enough: the reference so
  computed is rheon's CPU bytes on every row of three prompts but those that two ties the reference records decide. On the real cut
  they were not (the calibration prompt's logits 0.13 of the row's largest apart, departing first in layer 0's attention); with every
  site above in order, the calibration prompt's first 128 ids are rheon's CPU bytes in every layer and row, and the made-up cuts are
  as before. The run labelled **rheon's CPU's order of `f32` sums** is the one checked; the same tokens through the authors' code as
  it is (**torch's CPU order and functions**) are reported beside, their logit errors and pick disagreements, with a bound of their
  own calibrated the same way if any claim rests on them. The index's scores, the head's logits and the weighted sums over the four streams keep torch's order: the index is
  compared by the score-error rule, the logits within `E`. Both runs use the six kernels' replacements and are provisional against
  CUDA. The reference runs on the CPU of the 64 GB host, the cut copied there, batch one, caches
  sized to the prompt: one prefill of the prompt, each layer's logits and captures streamed to disk as they come rather than kept
  (all 26 layers' `f32` logits of the long prompt would take 28 GiB); rheon on the 48 GB host, on its CPU backend and on Metal one after
  the other, each first piloted in release at the engine's chunk size, its peak memory and time projected.
  The long prompt is piloted
  first, its peak memory and time recorded.
- **The prompts:** the reference set's two texts (a short one and one of about 2,300 ids), encoded by the authors' `encoding.py` with the generation prefix and
  kept as `.deepseek.tok` beside the text, their lengths recorded; a third from the mixed set calibrates the bounds below and is not
  checked by them. The comparisons take the long text's first 1,200 ids: the index's cutoffs begin past row 512 at ratio 1 and about
  row 1,025 at compression 2, so some 175 rows are past every cutoff of the cut.
- **The CPU backend shares rows over the host's cores** (`cores` in `rheon-backend-cpu`): a row's arithmetic stays on one thread, so
  its bytes are the same alone, in a batch and on any number of cores.
- **Checked on the cut,** three comparisons, each labelled with its bounds. *rheon's CPU against the reference*, whose arithmetic
  it follows (on the made-up cuts, the same bytes on every row), teacher-forced, each bound frozen on the calibration prompt before
  the two are compared: every row's logits finite and within `E` of the reference's, `E` the calibrated multiple of
  `max_i abs(reference logit_i)`, its coefficient twice what the calibration prompt measures and at least step 4's `10^-6`; a
  row past it is traced to the first layer and operation that differs, and fails. rheon's CPU follows the reference's recorded
  selections in one pass, its own kept beside them: where the two differ, the score-error rule must allow rheon's own against the
  same eligible scores and mask (a tie the reference records, say), and its own weights are checked too. An index's picks, which
  its layer reads inside the stage, are then replayed: the reference's attention, run on the same inputs with rheon's picks, must
  give rheon's output there. No row is allowed past `E` otherwise; the best token the same where the reference's two
  best are more than twice that row's bound apart. *Metal against rheon's CPU, stage by stage:* the cut run with each stage (each
  sublayer, write-back, index, route and the head) fed the CPU's inputs, its candidate blocks, entries and experts compared by step
  7a's rules before the CPU's outputs replace them; the stages that only copy the CPU's bytes, and of
  every other `bf16` output, and of the caches Metal keeps, how far a value is from the CPU's as a share of its row's largest bounded by
  the kind of stage or cache: twice what the calibration prompt measures, frozen first, and at least a step of `bf16` of that largest;
  picks and blocks by the score-error rule under an allowance frozen the same way, entries whose kept key differs from the CPU's
  apart, as Metal scores them by another key (the rows whose pick one changed are counted, and what they need with none set apart
  reported); a row's attention and experts' weights of other choices than the reference's against the CPU's own, where the CPU chose
  the same before it followed the reference, and else only finite, counted; the `f32` outputs (mixes, router weights, logits) within
  their families' bounds. (The first limit, a step of `bf16` a value, held on the made-up cuts and not on the real one: a stage rounds what the
  device's `exp` moved again to FP8, whose steps are up to an eighth, and multiplies it, and an entry kept a step apart is read by every
  later row.) Agreement within each stage's tolerance doesn't keep a chained run within `E`: on a made-up cut a
  stream value on a `bf16` midpoint took Metal's `sigmoid` (1.6 · 10^-7 from the CPU's, within its bound) to the other side, and a
  near tie in the next index turned that step into another pick, the same pick the CPU makes from Metal's input. *Metal's chained
  run against the reference*, from the same saved runs: rows past `E` counted and each traced to its first departing value, and
  pick disagreements counted at every cutoff, rows within `E` included; reported, not a pass. For the CPU against the reference, at each cutoff, its eligible and excluded counts
  recorded: candidate blocks first (the pinned newest block apart), then entries under the same candidate mask on both sides, each by
  the score-error rule with an allowance calibrated for `Replay`; experts by their biased scores at the sixth place, then the
  selected set's normalized weights (without the bias) by id, within a calibrated bound. At the long prompt's length no candidate
  block is excluded (that needs 16,385 visible entries); a second cut run with 128 candidate blocks on both sides, labelled apart,
  excludes blocks and, past 1,024 visible entries, entries inside them, and asserts both cutoffs' exclusion counts positive. Provisional, as step 4's are, until the six kernels are captured on a CUDA device.
- **The whole checkpoint:** greedy tokens from the short prompt and the calibration prompt through the builder, labelled as observations (no reference runs it here).

**8b, the chat format and serving.** A `chat` feature in `rheon-arch-deepseek4` ports the authors' `encoding/encoding.py` to
`rheon_chat::Format` (thinking on and off, `reasoning_effort`, tool calls and their reader), checked byte for byte against the
authors' encoder over `rheon-chat`'s conversations and the cases of their `test_encoding.py` (`tests/fixtures/chat/generate.py`),
and the saved `.deepseek.tok` ids reproduced, generation prefix included. The reply reader across streaming boundaries, tool-choice
limits, the choosing defaults of `generation_config.json`, and the end token, through `rheon run` and an HTTP `rheon serve` request.
The program detects `deepseek_v41` and `deepseek_v41_text` (and `--family`), and dispatches the family to `run` and `serve` by a path
that needs no migration; a contiguous copy of its experts (`migrate`, `verify`) is step 9's. The whole checkpoint's
conversations are labelled as observations.

**8c, measured,** by the measuring skill, on the 48 GB host with nothing else on it, every built optimization at its best measured
setting: cold time to the first token, warmed prompt throughput, decode over a fixed window, each repeated with its spread, over the
reference and mixed sets. The expert slots' budget is the largest the host's measured headroom allows beside the resident weights
(9.17 GiB), the four table planes' caches, caches and scratch. Peak memory measured outside the engine, as Qwen4's was; the experts'
and the tables' bytes read and hits apart, with their units and denominators. Step 6's and 7's not-yets (keys in segments a launch
each, candidates pinned by copies, a cut cache joined by a copy, a layer's peak scratch) are ranked by a diagnostic trace of the
same runs (launches, copies and scratch by layer), not by the peak; any that pays is step 9's or a plan's.

**Not in step 8:** a contiguous copy of the experts, caches stored packed and reads ahead (step 9); two hosts; DSpark and vision.

## Crates

| Crate | What changes |
| ---- | ---- |
| `rheon-core` | `BlockEncoding`; values in and out of the IR's mixer stage |
| `rheon-weights-safetensors` | `F8_E8M0` as a raw tensor |
| `rheon-experts-ssd` | Rows and expert records of raw tensors, by `Places::raw` |
| `rheon-tokens` | An id's raw spelling |
| `rheon-quant-fp` (new) | FP8 and FP4 with block scales; inputs rounded; tables of values and scales |
| `rheon-layers-base` | `RoundBlocks`, `RowBlockMax`, `GroupedLinear` |
| `rheon-layers-attn` | Rotation options, `Scaling::Yarn`, turning back; `AttendPicked` over sources; `PoolGated` (`SumFrom`); `PickBest`; `RectifiedScores`, `ExpandBlocks` |
| `rheon-layers-residual` | The values of `HyperParams`; `pre` carried with the streams |
| `rheon-layers-ffn`, `rheon-layers-moe` | SwiGLU rounding; the weight on the activation; the `f32` sum with the shared expert |
| `rheon-layers-embed` | `fill` and `stop`; a map of token ids; the prime search |
| `rheon-states` | A `BlockEncoding` on a row tensor |
| `rheon-mixers` | A mixer handed several held states |
| `rheon-decoder` | Several state uses a part; values of the step; `HyperConnections` as a `Shortcut`; `f32` logits |
| `rheon-parallel-expert` | Each pick's weight in the request to an owning peer |
| `rheon-backend-cpu`, `-metal`, `-cuda` | The families above; MX products (MLX's MX headers vendored on Metal); attention of 512 |
| `rheon-arch-deepseek4` (new) | Above |
| `rheon-arch-glm5`, `rheon-arch-qwen4` | GLM-5's pooling onto `PoolGated` in each backend; Qwen4's picks through `RectifiedScores`, `PickBest` and `ExpandBlocks` in `rheon-mixers`' `Indexed` (`PickBlocks` gone, `Qwen4Ops` bounds); bytes unchanged |
| `rheon` | A `deepseek4` feature; the builder family `ready::deepseek4` |

## Order

| | What | Shows |
| ---- | ---- | ---- |
| 1 | The generator and its kernel replacements; whether transformers has the model; `BlockEncoding`, `RoundBlocks` and the format on the CPU, read from a fixture in the checkpoint's own form; raw tensors on disk | A tiny checkpoint with the real header dtypes opens; rows and expert records gathered from disk equal the resident ones; the loader reads FP8, FP4 (nibble order) and scales as stored; each encoding's rounding exact against the reference's, at its floor, ±0, NaN and the clamp; products within bounds |
| 2 | On the CPU, each shared piece against the reference and its own definition: rotation options, YaRN, turning back; `AttendPicked` over sources; `PoolGated`; `PickBest` and `RowBlockMax`; the arithmetic values; `fill` and `stop`; tables with scales | Bounds calibrated apart from the inputs checked, and shown to fail a plausible wrong variant; `PickBest` with none eligible, fewer than `k`, and a partly visible newest block; the head's last norm on a row where rounding once and twice differ, and logits that tie in `bf16`; experts with unequal weights on the plain and split paths |
| 3 | The decoder's state uses and values of the step; `HyperConnections` as a `Shortcut` with `pre` carried | A made-up decoder whose part writes its own state, reads another part's state of the same step, and passes a value made from its own input to a part three later, whole and cut before that reader |
| 4 | `arch-deepseek4` on the CPU: a made-up model with every kind of layer in the checkpoint's pattern, budgets small enough that candidates and entries are evicted, a window shorter than the prompt; the read's weights in blocks (`Weighting`) | Under `Replay`: each layer's attention, from the reference's own inputs, its heads' values (before the grouped output rounds them) within a step of `T` of the reference's and its output the reference's to the bit in every row whose heads' values are; every layer's logits whole, finite, each within `E = 10^-6 · max_i abs(reference logit_i)` of the row, a row past it only with its difference traced to its first value and explained, and held to its measurement, and the best token the same in every row whose two best reference logits are more than `2E` apart. Under `Native`: each index alone, on the reference's inputs, its candidate blocks and then, under the same candidates, its picks by the score-error rule, each score's allowance `c · Σ_h abs(w_h · relu(q_h · k))` plus a floor, `c` and the floor calibrated on a draw apart from the fixture; the whole model by the invariances; the read by its definition at 63, 64 and 65 total slots of blocks of 64, a block crossing from the window to the entries, a larger score in a later block, padding that moves a pick across slot 64 (a short prompt, a decoded row whose window isn't full), each layout against its own definition, a row with no pick, a NaN sink of one of two heads, and a case where `Blocks` and `Wide` differ; the token map, multipliers, offsets and ids whole; a prompt cut inside a compression group and inside a candidate block; a newest block that wins only by being pinned; a change to a later entry that changes no earlier pick; each layer's picks; zero, partial and full checked prefixes, a fork inside a group, each branch continued differently, against a replay (raw rows, gates, entries, hash history); causality; a row beside another of another length; the invariances in both profiles |
| 5 | GLM-5 and Qwen4 onto the shared pieces | Bytes frozen first, then unchanged: GLM-5 in both profiles on the CPU and Metal, and `Native` on CUDA (which has only that; pending a device), Qwen4's picks; results with the CPU standing in for a device labelled apart from runs on it; Qwen4's index on Metal no slower |
| 6 | Device work measured alone: MX products and the input's rounding, attention of 512 over two sources, `PoolGated`, `PickBest`, the grouped output, launches and scratch | Alternatives at named prompt and decode sizes, then one chosen |
| 7 | Metal (7a), then CUDA on the CPU's terms (7b) | Near the CPU; step 4's invariances byte for byte on Metal; which tests ran on a device and which with the CPU in its place |
| 8 | The real checkpoint on one host, from its shards: the model through the builder, experts and tables from disk, against the reference on a cut (8a); the chat format and serving (8b); measured (8c) | Teacher-forced logits and picks against the reference on a cut (the same selected weights on both sides, table rows remapped on the reference's); greedy tokens, labelled apart; prompt and decode rates, peak memory, bytes read, hits |
| 9 | Optional, each kept only if it pays: caches stored packed; rows read before the step is submitted (from the kept history after a partial check or fork); a contiguous copy of the text experts | Caches: decoded values, picks and continued logits byte for byte. Reads ahead: the same bytes, repeated ids and concurrent gathers included. The copy: records byte for byte against the shards. Each measured |

## Where it stands

Step 1 is built. The generator (`rheon-quant-fp/tests/fixtures/generate.py`) runs the authors' `model.py` and `convert.py` at the
revision above with `kernels.py` in place of their kernels; the attention and balancing replacements are first used in step 2.

- **Core:** `BlockEncoding`, `Minifloat` and `ScaleRule` (`rheon_core::blocks`): rounding a row, packing it with its scales,
  unpacking it, and splitting it into stored elements and scales. A tensor of a type without a `DType` is read as its bytes
  (`TensorDesc::of_bytes`, `TensorSource::any` and `require_any`), which the expert catalog and the in-memory reader use; the catalog
  keeps such tensors' type names (`raw_types`), which a disk source must match.
- **Reading:** the safetensors reader keeps `F8_E8M0` as a raw tensor. `rheon-experts-ssd` reads raw tensors' records and table rows
  by the ranges `Places::raw` gives.
- **`RoundBlocks`** in `layers-base`, decoded or packed, on the CPU.
- **`rheon-quant-fp`:** `BlockFloat` from `quantization_config`, FP8 with blocks of any rows and columns, FP4 with a scale per block
  of a row, and unquantized matrices, each checked against its layout; rows of an FP8 matrix that start inside a block keep their
  place in it (the layout's `offset`). The CPU keeps each quantized matrix once, its elements apart from its scales. A product
  rounds its input as the settings say and sums each run of stored elements that share both scales, times the input's scale, then
  the weights', so values past what decoding holds are as the reference has them; one that doesn't round its input, and a
  transposed one, is that of the decoded values; products with rounded weights are refused. The loader's rows of several ranges and
  joined shards keep a raw tensor's type.
- **Shown, on the CPU, against the generator:** a file the authors' safetensors writes with the checkpoint's types opens; FP8 and FP4
  values exactly as stored, nibble order included; the three roundings bit for bit, decoded and packed, at the floors, at ±0, with a
  NaN, with an infinity, and where the E4M3 scale clamps; products inside the `bf16` interval of adding the same exact products in any
  order, which rounding no input, rounding it in blocks of 64, or an answer one step away misses for most outputs; FP4 experts'
  records and an FP8 table's two planes from disk equal to the stored bytes; table shards of two raw types, and a mirror whose raw
  type differs from the checkpoint's, refused; inputs at `bf16`'s largest and with an infinity as the reference gives them.
- **Found:** the authors' conversion of FP4 experts to FP8 (`convert.py`) is exact for every code where each scale of a 32 × 32 block
  is at least 2^-14 of the block's largest and that largest at least 2^-121, and its table of E2M1 values writes code 8, −0, as +0. The fixture's scales are within 2^6 of
  each other in a block.

Step 2 is built, on the CPU; until step 7, Metal and CUDA refuse the new options their kernels don't compute (a YaRN table made on
the host rotates there as any other). A second generator
(`rheon-backend-cpu/tests/fixtures/generate_deepseek.py`) runs the same reference for each piece but tables with scales, whose rows
step 1's generator records. Rotation, pooling and
hyper-connections have a calibration draw that sets the bound and a check draw that it is held to; the head's logits are held to an
analytic bound.

- **Rotation:** `RotateParams` takes the rotated channels first or last and pairs as halves or adjacent; `Scaling::Yarn`;
  `Unrotate` turns rows back.
- **Attention:** `AttendPicked` reads several sources of picked rows, each by its own picks, in one softmax with the sink.
- **Compression and picks:** `PoolGated` (a gated softmax over a block of rows, with an offset), `PickBest` (the best `k` of the
  eligible places, ascending, then unpicked) and `RowBlockMax` (`-∞` past the row, NaN kept).
- **Arithmetic values:** `HyperArithmetic` (`pre` from the previous sublayer, mixes from raw streams, norms and write-back rounded
  once, the head's rows by `pre`), carried in a third mix buffer; `SwigluArithmetic` (rounding once, the pick's weight on the
  activation), with each pick's weight in `Picks` and on the wire to an owning peer; `Sum::Added`, routed outputs and a shared one
  summed in `f32` and rounded once; `TableParams.logits` and `Linear::matmul_wide`, scores in `f32`. Refused: steps of experts
  (`ByParts`) of other than the default arithmetic, statistics of scores wider than the head's rows, and, until steps 3 and 4 plan
  it, a shared expert beside experts that weigh their picks.
- **Tokens:** `NGramHash` pads with `fill` and stops at `stop`, if any; `NGramIds` maps tokens first; `prime_sizes`, the search for
  tables' sizes, moved from `arch-qwen4`.
- **Tables:** `ScaledRows` gives rows of values times their block scales, in `bf16`, from two planes of any `TableRows`.
- **Shown, against the reference:** rotation forward and back, pooling, the hyper-connection's rows of `T`, the first sublayer's
  input, routed experts of unequal weights with the shared one, n-gram ids over a prompt and a decoded token, table rows from disk,
  and the tables' sizes, all to the bit; YaRN frequencies within one `f32` step; `pre` within 4 `f32` steps; logits within the bound
  of `f32` sums, two tied in `bf16` kept apart. Each choice made the other way misses: YaRN's ramp, the other pairing, values and
  gates rounded to `bf16` before pooling, normed mixes, the input by its own `pre`, rounding twice, the mean merge, weights on
  outputs, and stopping at the pad. `PickBest` with none eligible, fewer
  than `k`, and a partly visible newest block. Experts that weigh their picks give one rank's rows over two, through the real pass.

Step 3 is built, on the CPU.

- **State uses:** a part that reads the past names its states, each once and each with its effect (`Uses`), and its mixer is handed one
  held state per use, in that order (`SequenceState::held_each`, `UsedStates`). Mixers of one state take one (`one_use`). The trunk's
  parts use the trunk's states, and the layer that guesses' its pairs'.
- **Values of the step:** a part names the values it reads and writes by number; the mixer stage reads them after its rows and writes
  them after its rows (`Block::Attention`'s `Passing`, `ValueKind::Passed`), and the mixer makes the ones it writes (`Passed`). The
  model is refused if a value is read before a part writes it or written twice. They live in the step's values from the writer to the
  last reader, across its cuts; a check kept in part and a fork make them again from the kept states.
- **Carried mixes:** a residual says which mixes it reads once they are written back (`Streams::mix_reads`), and the model says the
  same for its settings (`Model::mix_reads`), else it is refused. An entry after token parts, or after a training plan's write-back,
  reads the mix of the last part that joined the streams (`ResidualEnter`'s `previous`); the merge reads the last part's
  (`ResidualMerge`'s `previous`), whose rows `LastRows` picks with the streams' where only the last are scored (and rows are picked
  alone only where the ends copy each of its buffers' rows). A layer that guesses enters its first part afresh. A plan is refused
  (`Architecture::accepts`) whose mixer stages read other values than their parts, or values that other parts made, or whose entries,
  `LastRows` and merges read mixes otherwise than the model's residual, or of other parts, or a merge whose streams and mix weren't
  picked alike. Refused for now: the backward of a part with
  several states or values, and of an entry or merge that reads a carried mix (at the backward's preflight), and a layer that guesses
  beside a merge by the last mix (its merge of the last kept pairs isn't shown).
- **Shown, on the CPU:** a part that reads another part's state of the same step and writes its own, and passes a value of its input to
  two parts three on: logits by hand, and each part's rows, which either wrong wiring misses; the same scores whole and cut before the
  readers by the step, by rows the host gathers and by a route that lands on the host, and with the experts between split over two
  ranks through the real pass, the value dropped after its last reader; two sequences of unequal lengths together as alone; a check
  kept in part, and two branches from one point, continued as replays; a prompt that scores nothing keeping its readers.
  Hyper-connections that take the previous sublayer's `pre` and merge by the last, with n-grams between sublayers: the merged rows
  equal the residual's own operations chained by hand, and another part's mix at either place misses; the last rows alone merged as
  in the whole; a prompt in pieces giving the next row's scores of the whole; statistics of a prompt merging the same rows; a layer
  that guesses beside carried entries guessing alike after a prompt in pieces. The refusals of values, states, a trunk part using
  pairs, mixes the model and residual read otherwise, a plan of other settings, and a plan whose readers read another value or mix
  of the same kind.
  The backward refusals aren't run: this crate has no backward of a whole decoder.
- **Not yet:** the shared expert's `f32` sum with experts that weigh their picks, which step 4 builds.

Step 4 is built, on the CPU. A third generator (`rheon-arch-deepseek4/tests/fixtures/generate.py`) writes a made-up model of ten layers
in the checkpoint's form and settings (`config.json`'s keys checked against the checkpoint's), runs it as the authors' `convert.py`
makes it, and records each step's logits and each layer's streams, logits, attention inputs, window rows, entries, keys, index scores
and picks, candidates, heads' values and outputs.

- **The model:** `DeepSeek4` on the decoder: `Sparse`, a mixer of a window, and at a source its entries and keys (`Pooled` at a ratio
  of 2, `Rows` at 1), an index whose picks and candidates later layers read as values of the step, `AttendPicked` over the window and
  the picked entries with the sink, turning back and the grouped output; the n-grams' part with its tables' rows from the host; the
  routed experts (`Parted<SqrtSoftplus, Best, OfScores>`, the bias to pick by, logits in `f32`) and the shared one in their `f32` sum
  (`Moe { shared }`, `Combine { shared }`, the shared feed planned before the experts; a sum takes it only of the use whose rows its
  experts and route read); hyper-connections with DeepSeek's arithmetic; the head in `f32`. `Config` reads the checkpoint's own
  `config.json`; the loader reads its tensors as named.
- **New pieces:** `IndexScores` (weighted, rectified heads, in both profiles), `MaskBlocks` and `Weighting` (`layers-attn`, the
  CPU; Metal refused `Blocks` until step 6b); a pin by
  overwriting the newest block's best through `CopyRows`; `Pooled` of several tensors, written each; the token map by the
  tokenizer's own decoder, numpy's draws of the multipliers, the tables' primes from the base on.
- **Shown, against the reference:** the token map whole (the checkpoint's too, 99,092 ids), multipliers, sizes, offsets and each row's
  ids; window rows, entries and index keys to the bit, every layer; index scores to the bit, picks and candidates the authors' (the
  generator refuses a fixture with an exact tie at a cutoff, which torch's `topk` breaks as it likes); the grouped output to the bit,
  which its input's rounding changes; every layer's attention to the bit (its heads before the grouped output, which could hide an
  error, within a step of `bf16`, and are the reference's), its read weighing picks in blocks as the authors' kernel
  does (`Weighting::Blocks`, under `Replay`), and every row's logits within 10^-6 of its largest but one, the best tokens the same:
  in that row (layer 8, row 6) one value of the streams is a step of `bf16` apart after a write-back, its experts and attention the
  reference's to the bit, the write-back's mixes being `f32` sums in another order; it is held to twice its measured 2.9·10^-5; read `Wide`, every layer's attention is that of a second run of the reference whose
  kernel keeps its weights in `f32`, to the bit. The read in blocks is its definition to the bit at 63, 64 and 65 slots, across
  sources, with a larger score in a later block and with padding that moves picks across a block, gives zeros for a row with no pick
  and NaN only in a head whose sink is; `Attend` and the backward refuse it. Under `Native`, each index's candidates and picks are
  the authors' by the score-error rule, and each eligible score within its allowance: 0.017 of its terms' magnitude, frozen from
  twice the largest share that `Native` and `Replay` differ by on draws apart (0.0163), with no floor (a score of no magnitude is 0
  in both).
- **Shown, within rheon, in both profiles:** writes, picks and the whole model's logits the same whatever the cuts, inside a group
  and a candidate block; checks kept in none, part and all, and a branch from inside a group, each continued as a replay (raw rows, gates, entries,
  keys and the n-grams' history, as the logits after them); a later entry or token changing no earlier pick or row; sequences of
  other places and lengths side by side as alone; writes into states of other tensors or groups, and keys short of what rows see,
  refused.

Step 5 is built. GLM-5's latent attention pools its index keys through each backend's `PoolGated` (`SumFrom::Negative`; DeepSeek's is
`Positive`), and Qwen4's picks run through `rheon-mixers`' `pick_places`: `RectifiedScores` of the rows that rank, `PickBest`, and
`ExpandBlocks`. `PickBlocks` and `PooledRows` are gone; Metal gained `RectifiedScores`, `PickBest` (`pick_counted` up to 768 places,
the radix select above, from counts on the device) and `ExpandBlocks`, and Metal and CUDA a `PoolGated` of GLM-5's form.

- **Bytes:** recorded from the code before the move, on an Apple silicon host's GPU and CPU
  (`rheon-backend-metal/tests/fixtures/recorded`, with the revision and toolchain): GLM-5's logits in both profiles, `f32` and `bf16`,
  dense and 4-bit, and each fixture layer's output and kept state with its pooled keys; Qwen4's logits; the mixer's picks for six
  indexes, ties, NaN and both zeros. After the move all are the same byte for byte on both, on two hosts; the GPU's bytes are checked
  on the kind of GPU they were recorded on (`gpu.txt`), as another kind's `exp` rounds otherwise, and elsewhere held near the CPU's.
  Metal's `PickBest` and `ExpandBlocks` equal the CPU's for counts of none, under, equal to and over the budget and past the places, by
  counting and by a threshold; a pooled channel of `-0` keeps the zero its sum starts from on the CPU, on Metal, and on CUDA's test run
  once with the CPU in the device's place. CUDA's `Native` bytes on a device are still to be shown.
- **Speed,** Qwen4's picks on Metal, the scan benchmark's harness built from the code before the move and after, the new time over the
  old for a fixed workload (95% interval of 6 blocks of 100 samples each, 12 or 24 where 6 left it across the 5% bar), on an Apple
  silicon host: with the checkpoint's index (4 heads of 128), decode and batches of four that rank by counting (2,051 and 3,071 places)
  0.82 to 0.89, and from 3,075 to 131,072 places, contiguous and grown keys, the same, the largest upper end 1.050 (one row at 32,768
  places, grown keys); below the budget (2,047) the same; the dense default's index (16 of 256) one row the same or 0.83 by counting,
  four rows 0.44 to 0.66; prompts of 64 rows 0.29 to 0.61; a decoded row beside other sequences the same, or 0.91 beside four rows at
  8,000. A first build was 10 to 20% slower decoding past the budget, from scanning a row's ids for `UNPICKED` with one thread, and 4%
  slower counting at 768 places, from placing each kept id by counting those before it; scanning with the row's threads and placing by
  a SIMD prefix sum removed both. A host with more GPU cores measured the build before its scores were grouped by 64 rows alike.

Step 6a is built: products in blocks of floats on Metal.

- **Built:** `RoundBlocks` on Metal, decoded and packed, the CPU's bytes for each encoding. `Linear` for `rheon-quant-fp`'s
  matrices: FP8 with its blocks' scales a row each, and FP4. The product reads its input packed by `RoundBlocks`, and takes a SIMD
  group's lanes, a run a lane, up to 8 rows, and tiles of the SIMD groups' 8 × 8 matrices past that, in the order the design gives.
  A GPU takes tiles only once `fp::tiles` finds its 8 × 8 multiply-add is that chain, a kernel run once a device; elsewhere every
  row count takes the vector form, with the same bytes. Experts' matrices of small floats are read from their records in place (FP4,
  and FP8 with a scale per row's run) and listed in one launch a form, gate and up on one packing of their input. `GroupedLinear`
  (`layers-base`): the CPU's, and Metal's through `turns`, one launch listing the groups, without it a launch a group of a row.
  MLX's `fp_quantized.h`, `fp4.h` and `fp8.h` are vendored for the diagnostic.
- **Shown, on an Apple silicon host's GPU:** the product within the `bf16` interval of the exact products on the fixture's matrices
  and on made-up ones; the edge fixture's bytes (inputs at `bf16`'s largest, an infinity, the clamp); a row's `f32` bytes the same
  alone and among 4, 9, 33 and 40 rows, past one run a lane and past two, and across the switch at 8 rows; grouped products in `f32`
  and `bf16` each group's own product's bytes; codes of no number among the weights NaN by lanes and by tiles alike, as the one NaN;
  each output where its weights put it, at odd sizes; experts of 5 rows and of 30 the same bytes as each one's 40 rows alone, near
  the CPU's; one expert of 20 rows beside four of 5 sharing launches (two packings, a launch a form a product); the GPU the recorded
  bytes come from qualifies, and a wrong mapping doesn't.
- **Found:** on that GPU a SIMD group's 8 × 8 `float` multiply-add equals a chain of multiply-adds over `k` from the accumulator, in
  order, bit for bit (3.84 million values of three spreads; a tree, the reverse and pairs miss). The decode form's first build,
  tiles of the SIMD groups' matrices with 7 of 8 rows padding, was 4 to 6 times slower than the vector form.
- **Chosen,** each plain product timed alone with the rheon-bench driver, `bf16` activations, on this change's tree before the fused
  form was removed (the packed form's kernels then checked the inputs' codes for NaN too, which the final build doesn't, and
  measured 1 to 2% faster on prompts without): each sample's elapsed time on the host, from the call to completion (the output's
  allocation, the packing and encoding included); for each case, the time of the form rounding the input as it reads it (fused) over
  the packed form's, the geometric mean of 6 blocks' ratios of medians of 100 samples, each 95% interval past `1/0.95`, on that
  host. The 56 cases are the model's projections and, where the sweep crossed their sizes, others (marked):

| Case `[out, in]`, weights | 1 row | 4 rows | 64 rows | 512 rows |
| ---- | ---- | ---- | ---- | ---- |
| `wq_a` 1280 × 5120, FP8 | 1.24 | 1.44 | 1.87 | 2.19 |
| `wkv` 512 × 5120, FP8 | 1.22 | 1.64 | 1.73 | 1.88 |
| `wq_b` 32768 × 1280, FP8 | 1.31 | 1.38 | 2.19 | 2.31 |
| the index's `wq_b` 4096 × 1280, FP8 | 1.20 * | 1.39 | 1.72 | 2.14 |
| `wo_b` 5120 × 8192, FP8 | 1.30 | 1.40 | 2.35 | 2.44 |
| shared expert 2304 × 5120, FP8 | 1.30 | 1.48 | 2.10 | 2.33 |
| another size, 5120 × 5120, FP8 | 1.28 | 1.41 | 2.19 | 2.41 |
| another size, 2304 × 2304, FP8 | 1.21 | 1.44 | 1.84 | 2.16 |
| shared expert 5120 × 2304, FP8 | 1.27 | 1.45 | 2.03 | 2.29 |
| n-grams' `wkv` 25600 × 6144, FP8 | 1.11 | 1.26 | 2.44 | 2.49 |
| expert 2304 × 5120, FP4 | 1.37 | 1.75 | 2.10 | 2.33 |
| another size, 5120 × 5120, FP4 | 1.35 | 1.68 | 2.20 | 2.42 |
| another size, 2304 × 2304, FP4 | 1.13 * | 1.60 | 1.81 | 2.18 |
| expert 5120 × 2304, FP4 | 1.32 | 1.64 | 2.05 | 2.30 |

  \* Across the bar with 6 blocks; these are of 24 (1.15 to 1.25, and 1.09 to 1.18). The packed form is kept, and the fused one
  removed. Timed beside it, never chosen: MLX's products after a rounding pass took 0.64 to 0.99 of the packed form's time (0.85 to
  0.99 for one row, 0.64 to 0.84 for four, 0.72 to 0.88 for 64 and 512), adding otherwise than the format; and the scales carried in
  the operands, one chain a lane, 0.95 to 1.06, which overflows where the format's arithmetic doesn't (the edge fixture) and was
  removed. GPU time of the product kernel alone, MLX's against the packed form's, a block of 50 samples: the same for decode of the
  larger matrices, and for 64 rows about 0.79 (the n-grams' `wkv`: the packed form's 4.0 ms, MLX's 3.2). In the tiled form there, as
  first built, leaving out the staging of tiles (reading codes and scales, decoding, writing) took 78% of its time off, and leaving
  out the products 42%; reading each run's codes ahead then took 8% off, and a tile stored by columns, contiguous runs a lane and
  tiles of 64 rows didn't help.
- **The grouped output,** `wo_a` (8 groups of 1024 × 4096, FP8), from the interleaved heads to the interleaved outputs: one grouped
  call against each group's rows copied out, its product and the products copied together, as the model does now; the grouped call's
  time over the copies', as above: 0.57 for one row, 0.66 for four, 0.44 for 64 and 0.49 for 512. The model takes the grouped call
  in step 7.
- **Launches, copies and scratch:** a plain product packs its input (one launch, `rows · (in + in / 32)` bytes) and launches once;
  experts' products of one shape pack once a stage (gate and up together) and launch once a form that takes their rows, up to two;
  the grouped call packs once and launches once a form, and the copies' way adds a copy of each group's rows out and one of the
  products together (`groups + 1` calls, a command a row of each), and keeps each group's rows and products (`rows · (in + out)`
  values a group). No copies otherwise.
- **Not yet:** a kind of its own timing experts gathered, as a route picks them (the experts' sizes are timed as plain products, and
  their launches counted); four decoded rows are where MLX's products are furthest ahead.

Step 6b is built: the read on Metal.

- **Built:** `Rotate` of any channels and pairing, and `Unrotate`, its sine negated. `AttendPicked` of up to four sources: today's
  kernel (`Wide`) over a row's reads of each source in order, ranked among them alone, so Qwen4's one source keeps its bytes; and
  `Blocks` by a kernel that steps through a row's blocks in order, in three forms (`ReadForm`): by head; 8 heads of one key head
  together, each block's keys read once for them, scores and weighted values as the SIMD groups' 8 × 8 multiply-adds, the value's
  channels split 1, 2 or 4 ways; and that with its scores once, a pass writing every head's weights and each block's `a` and a pass
  for each split reading them. `Wide` of several sources takes the same kernel, from no score, `e` unrounded, values scaled by
  `2^-k`. `attend_picked_in` reads in a given form; `AttendPicked` chooses by the call's shape and the GPU first: 8 heads together
  where a key head has 8 heads each, channels go in 8s and the GPU's 8 × 8 multiply-adds pass 6a's probe (now in `base`), else by head
  (`Wide` of several sources, the tree); then, within heads together, each sequence's: 8 rows or more with its scores once, split 2
  ways, others split 4 ways for a call of one row, 2 ways for 2 or 3, else whole, each as far as the value's channels split in 8s.
  A `picked-read` kind in `bench/` times them.
- **Shown, on an Apple silicon host's GPU:** rotations of every channel choice and pairing, both ways, near the CPU's, the channels
  that don't turn byte for byte; reads of two and three sources with a sink near the CPU's, a source's padding moving no other
  source's reads, a wrong pick of a later source failing its batch; every form of `Blocks` and of `Wide` in the blocks kernel near the
  CPU's definition at 4, 8 and 16 heads, in `f32` and `bf16`, whole and split, with and without a sink, across one, two and three
  blocks; a row's bytes the same alone and in a batch in every form; heads together and their scores once the same bytes in every
  split, so the choice by rows changes no byte; the forms as chosen, a prompt of 9 rows and a decoded row in one call and the decoded
  row alone, those bytes, at the model's shape and at one whose channels split 2 ways at most; on the reference's fixture every form,
  and the forms as chosen, within a `bf16` step of the definition in every value, both weightings; 64 scores of `-∞` then one finite, a
  row of `-∞` under a finite, a `-∞` and no sink, one score below `-10^30`, and a NaN score, as the CPU's; a block of no score beside
  infinite values adding nothing, heads together as by head.
- **Found:** by head reads every key once a head, 2.0 to 3.6 times the tree's time, more split; 8 heads together 4 to 7 times faster
  than by head. A prompt's scores once beat making them in each split from 8 rows of a sequence; decode wants the call's rows
  split, not each sequence's. Checked against its definition at production shapes, a read by blocks has about 2 · 10^-4 of its values
  more than a `bf16` step from it (a score added in another order rounds an `e` the other way), `Wide`'s weights 0.12; the bound of
  `10^-3` was frozen on draws of their own. One such value can be up to 2^8 steps off beside an output near zero, so the most steps
  isn't the measure.
- **Chosen,** each read timed alone with the rheon-bench driver, `bf16`, 64 heads of 512 on one key head, a window of 128 and 512
  entries picked, with a sink: each sample's elapsed time on the host, from the call to completion (the output's allocation, a cut
  cache's joining and the scratch included); for each case, the chosen forms' time over today's tree's (`Wide`) or by head's
  (`Blocks`), the geometric mean of 6 blocks' ratios of medians of 50 samples, and its 95% interval; decode of 1 row and of 4
  sequences of a row, prompts of 64 and 512 rows of one sequence:

| `Wide`, entries | 1 row | 4 sequences | 64 rows | 512 rows |
| ---- | ---- | ---- | ---- | ---- |
| 1,024 | 1.28 (0.40 ms) | 0.95 | 0.46 | 0.43 |
| 16,384 | 1.29 (0.40 ms) | 0.95 | 0.54 | 0.48 (29.8 ms) |
| 131,072 | 1.34 (0.40 ms) | 0.96 | 0.57 | 0.51 |
| 16,384, grown | 1.12 | – | 0.56 | – |
| 131,072, grown | 1.03 (4.5 ms) | – | 0.72 | – |

| `Blocks`, entries | 1 row | 4 sequences | 64 rows | 512 rows |
| ---- | ---- | ---- | ---- | ---- |
| the window alone | 0.80 (0.21 ms) | 0.59 | 0.19 | 0.14 |
| 1,024 | 0.71 (0.39 ms) | 0.28 | 0.14 | 0.13 |
| 16,384 | 0.70 (0.39 ms) | 0.25 (0.61 ms) | 0.16 (4.0 ms) | 0.14 (28.3 ms) |
| 131,072 | 0.70 (0.39 ms) | 0.24 | 0.16 | 0.14 (30.0 ms) |

  The window alone is one source, read by the tree as before. Every interval is past a bound (0.95 or `1/0.95`) but those of 4
  sequences (0.92 to 0.98: faster, not known whether by enough) and of one row of grown 131,072 entries (1.02 to 1.03: no difference
  worth anything).
- **Launches, copies and scratch:** a launch a sequence, two with scores once; the scores' scratch `rows · heads · (slots + blocks
  + 2)` floats (85 MB for 512 rows); a cache cut into segments joined by a copy each call, once when keys and values are the same
  rows (128 MB a sequence at 131,072 entries, 4.4 ms of a decoded row).
- **Not yet:** one decoded row is 1.3 times the tree's time (8 threadgroups a row, 32 split); each sequence is its own launch; reads
  of more than four sources; a cut cache read in place.

Step 6c is built: the index on Metal.

- **Built:** `IndexScores` in both profiles, a threadgroup scoring 32 keys of a row as the SIMD groups' 8 × 8 products where the tile
  probe passes (`bf16`), and by lanes otherwise (`f32`, or a GPU that fails the probe); `PickBest` with a mask, by counting and by a
  threshold, both ranking keys made from the scores' bits, chosen by places and rows (`PickForm::chosen`); `RowBlockMax` and
  `MaskBlocks`; `PoolGated` of values and gates of `T` or `f32`, with or without offsets, from `+0` or `-0`. The CPU's `RowBlockMax`
  and the contract now state `+0` over `-0`.
- **Shown:** on two Apple silicon hosts' GPUs, all 360 Metal tests: scores the CPU's bytes in both profiles, rows alone and beside
  other sequences, keys in segments, NaN, `±0` and `±∞` among the inputs; a sum past `f32`'s range differing only where the fused add
  keeps it, and a subnormal term the CPU's or flushed; masked picks the CPU's by both forms at 300 to 5,000 places (masks of none,
  some, all, bytes other than 1, ties, NaN, -∞, `±` subnormals); block maxima and masks of blocks the CPU's bytes; the model's
  candidates and the entries picked under them the CPU's, from the same scores and from each backend's own; every pooling near the
  CPU's. The bench's checkers: picks, candidates and masks exact; scores against their definition (`Replay`'s arithmetic, a step of
  the score; `Native` in `f64`); pools within a step of their type and `2^-16` of the row's largest. Every case right on both hosts.
- **Chosen** (paired elapsed time, the second form over the first, 95% interval of 6 blocks of 50 samples, 24 where 6 left it across
  a bar; one Apple silicon host; the other host agrees where its intervals decide):

  | Piece | Forms | Cases | Ratio | Kept |
  | ---- | ---- | ---- | ---- | ---- |
  | `IndexScores` | a threadgroup a row; eight rows | 1, 4 and 8 rows, 16,000 to 1,048,576 keys | 0.97 (contiguous prompts) to 1.16–1.19 (grown keys, 8 rows) | a row |
  | `PickBest` | counting; threshold | 512 to 1,024 places, 1 to 16 rows | 1.11–1.36 unmasked; masked 1,024 not decided (0.87–1.08) | counting up to 1,024 places |
  | `PickBest` | counting; threshold | 512 to 1,024 places, 32 and 64 rows | 1.18–1.25 at 512; 0.50–0.83 at 1,024 but 32 rows unmasked; 32 rows at 769 the same (1.01–1.05); 768, and 64 rows at 769, not decided | threshold past 768 |
  | `PoolGated` | general; pairs | width 512, 1 to 512 rows | 0.93 (0.90–0.96, one decoded row) to 1.03 | general |

  Picks were run again with 24 blocks, as most intervals at 1,024 places crossed a bar after 6; the table gives those. Where a
  cutoff's places stayed undecided (masked 1,024 for few rows; 768, and 769 at 64 rows, for many) or no different (769 at 32 rows), the side of today's cutoff
  stays. The
  pairs form was across the bar for one decoded row after 24 blocks too (0.90 to 0.96), so the simpler stays; eight rows a
  threadgroup, timed on the build before it was removed, lost on grown keys (fewer threadgroups a launch) and never won by 5%. Before
  6c, every call counted up to 768 places.
- **Timed** (the chosen forms, median of one call; queries of 32 heads of 128, `Replay` unless said; keys contiguous unless said):

  | Scores of entries | 1 row | 4 sequences | 8 rows |
  | ---- | ---- | ---- | ---- |
  | 16,000 | 0.16 ms | 0.25 ms | 0.31 ms |
  | 524,288 | 0.92 ms | 3.32 ms | 6.49 ms |
  | 1,048,576 | 1.71 ms | 6.58 ms | 12.87 ms (`Native` 11.38) |
  | 1,048,576 in segments of 4,096 | 4.48 ms | – | 15.11 ms |

  `f32` (the lane form): 4 sequences of 16,800 keys 2.96 ms, against 0.24 ms in `bf16`. The other host, with more GPU cores, scores a
  row of 1,048,576 in 0.92 ms and 8 rows in 6.50 ms.

  | Picks and candidates | 1 row | 4 rows | 64 rows |
  | ---- | ---- | ---- | ---- |
  | 512 of 524,288 / 1,048,576 places | 0.40 / 0.68 ms | 0.48 / 0.92 ms | – |
  | 512 of 1,048,576, 16,384 eligible | 0.62 ms | 0.70 ms | – |
  | 2,048 blocks of 131,072 | 0.28 ms | 0.29 ms | – |
  | candidates of 16,000 / 1,048,576 entries | 0.27 / 0.34 ms | 0.27 / 0.48 ms | 0.49 ms (16,000) |

  A pool of width 512 takes 0.14 ms for a decoded row completing a group, and for 512 rows; a step completing none gathers and
  launches nothing.
- **Launches, copies and scratch:** scores a launch a run of a sequence's keys (256 for 1,048,576 in segments of 4,096), no scratch;
  a pick by counting one launch, by a threshold ten and 1,040 bytes a row; candidates 13 launches and up to 3 copies a row (184 for 64
  rows), scratch `rows · (12 · blocks + 4 · keep + 4)` bytes and the pick's (6.3 MB for 4 rows of 1,048,576 entries); a mask two
  launches; a pool one launch and two copies a gathered span.
- **Not yet:** keys in segments are a launch each (2.6 times the contiguous time for a decoded row of 1,048,576); candidates pin each
  row's newest block by copies, 3 a row; a fused or gathered form of the masked pick (it scans every place); the dense products of the
  compressor, and the rest of step 6's list, are step 7's.

Step 7a is built: the whole model on Metal.

- **Built:** on Metal, hyper-connections of each arithmetic choice (`pre` carried from the previous sublayer, mixes from raw rows,
  norms and the write-back rounded once, the head's rows by the last `pre`); SwiGLU rounded once and weighted by each pick in its
  activation, the block then adding its outputs as they are (`Sum::of`); the combine's `f32` sum with the shared expert, plain and
  placed; `matmul_wide` of dense matrices through `summed`; n-gram ids that fill apart from an optional stop and map their tokens
  (a token past the map fails the batch); and `KeyedGate`. The model's grouped output calls `GroupedLinear` where no group has a
  bias, each group's product otherwise; where no kernel takes several rows' groups at once, Metal's grouped call gathers each
  group's rows, multiplies them, and gathers the products into place, instead of refusing. The made-up model's whole-model and per-layer tests run on any backend (`tests/common`), the CPU's
  bytes unchanged.
- **Shown,** on two Apple silicon hosts' GPUs (all 382 of Metal's tests on each): each family against the CPU, each choice alone and together, a row's bytes alone and in
  a batch, at the checkpoint's widths too (four streams of 5,120), the defaults unchanged (the write-back and the `f32` sum the
  CPU's bytes; a subnormal term the CPU's or flushed); grouped products of several rows, of widths that aren't whole words; two
  tokens mapped alike hashing alike; per layer from the same inputs, both profiles, each layer's picks and candidates, and the window rows,
  entries and index keys each state keeps after every step (over the authors' steps, and a row a step so that every window
  row is), the CPU's bytes, an unfinished group's `f32` rows near, its output and heads near (measured on one host:
  every output the CPU's bytes); the whole model over the fixture's tokens, both profiles:
  every one of each step's routes (10) and values passed between layers (5) seen, each row's experts the CPU's by id, their
  weights within 10^-3, the passed values the CPU's, every row's logits finite and within a sixteenth of the CPU row's largest
  (measured on one host: 2.0·10^-7), the best tokens the same; and step 4's
  invariances byte for byte: a prompt in pieces then decoding, checks kept in none, part and all, a branch from inside a group, a
  later token, and sequences of other lengths side by side; and, on each backend, every attention state's kept bytes after a prompt
  cut inside a group and a candidate block, and after a check kept in part, those of a replay of the same rows.
- **Changed from the design:** the whole model's choices are compared directly, routes and passed values as the host sees them at
  each route's landing, every one of them, instead of first showing each cutoff clear by its scores' separation; equal choices are
  what the near logits rest on, and the fixture's tokens have them on both GPUs. A GPU whose arithmetic moves a near tie would fail
  it, and would then need tokens whose cutoffs are clear.
- **Not yet:** CUDA (7b).

Step 7b is built: the whole model on CUDA, on the CPU's terms, not yet run on a GPU.

- **Built:** on CUDA, under `quant-fp`, matrices in blocks of floats (FP8 and FP4), their products the CPU's `blocks_product` on an
  input packed by `RoundBlocks`, gathered FP4 experts read in place from records, and a matrix layout of each built format's;
  `RoundBlocks` of any encoding (under `base`); `matmul_wide` of dense matrices; `GroupedLinear`, a launch a group on its slice
  (affine matrices a launch a row); rotations of every channel choice and pairing at places `start + stride · j` (today's kernel
  ignored the stride) and `Unrotate`; `AttendPicked` (`Wide`, a sink, several sources) through the existing reads, its tables made
  by a host check in the batch after the picks are written, which fails the batch on a wrong pick before any read by it;
  `IndexScores` in both profiles, `PickBest` with a mask by a threshold of four 8-bit passes, `RowBlockMax`, `MaskBlocks` and every
  `PoolGated` form; hyper-connections of each arithmetic choice; SwiGLU rounded once and weighted by each pick, the combine's
  `f32` sum with the shared expert; and, under `embed`, mapped n-gram ids and `KeyedGate`. `pick_weights` moved to
  `rheon-layers-moe`, which Metal and CUDA share.
- **Shown:** CUDA's 141 device tests (100 before) are written, each family's against the CPU and the made-up model's (each layer
  from the CPU's inputs, the whole model's choices and logits, step 4's invariances on one device); with the CPU in CUDA's place
  every new and changed one runs and passes, but those that check refusals the CPU doesn't make. The joined kernel
  sources compile to PTX by clang's NVPTX target, NVRTC's built-ins declared. No kernel has run on a GPU.
- **Not yet:** CUDA's runs on a device: NVRTC's compile, loading, and every number above.

Step 8a is built: the real checkpoint through the builder, from its shards, against the authors' code on a cut.

- **The cut** (26 layers of 16 experts, real weights), on two prompts of 15 and 1,200 ids, bounds frozen on a third of 705. **rheon's
  CPU against the authors' code**, its `f32` sums in rheon's CPU's order: every row's logits without error, following the authors'
  selections. rheon's own differ at 1,312 rows of the indexes' picks and 2 of the experts', each an exact tie of the authors' scores;
  given rheon's picks, the authors' attention makes rheon's output at all 1,312.
- **The cut with 128 candidate blocks,** the long prompt: the same, with 2,024 blocks excluded and 220,824 entries inside the
  candidates. rheon's own selections differ at 18 rows of blocks, 1,308 of picks and 2 of experts, each an exact tie.
- **Metal against rheon's CPU, stage by stage:** every output, cache and choice compared is within its frozen bound on both prompts. The
  furthest: attention 0.042 of a row's largest (bound 0.120; 0.28% of its values past 1/128), the `f32` mixes 2.1 · 10^-5
  (2 · 10^-4), logits 3.3 · 10^-6 (0.0625), an index's pick 4.3 · 10^-3 of the row's scale past its cutoff, allowed on each score
  (8.5 · 10^-3). Metal picks otherwise than the authors on 1,348 rows of the long prompt: 1,188 as rheon's CPU itself does, their
  attention compared with the CPU's own, and 160 as neither, their attention only finite. 182 of the rows exchange an entry whose key
  Metal rounded otherwise (58 of 875,520 key values differ); such entries are set apart, and with none set apart the worst row needs
  9.0 · 10^-3 (scores 1.8 · 10^-2 of the scale apart), reported. These bounds' form was changed twice after earlier ones failed on these prompts: a step of `bf16` a value;
  then picks judged without setting such entries apart, 19 rows past an allowance of 4.6 · 10^-3 (which today's rule also keeps).
  They describe Metal's differences more than they test a limit set beforehand.
- **Chained, reported:** Metal's whole run is a median of 0.10 of a row's largest logit from the authors' code in rheon's order on the
  long prompt (0.15 on the short one). The authors' code as it is, in torch's order and by its functions, is comparably far from the
  same run: 0.10 (0.17), the best token the same in 82% of the long prompt's rows.
- **The whole checkpoint,** observed, no reference running it here: every tensor the family asks for is stored as its form says, and on
  the 48 GB host's GPU with 16 GiB of slots, 64 greedy tokens after each of two prompts (15 and 705 ids) are coherent and answer them.

## Design documents

As each step lands: [Model families](../design/families.md) and [Ready-made parts](../design/ready-made.md) gain DeepSeek-V4.1's rows,
a sparse-attention column of its own (the DeepSeek-V4 column describes overlapping windows and a second compressor, which V4.1 doesn't
have) and its choices' states; the token-table router stays DeepSeek-V4's. [Crates](../design/crates.md) gains the format and the
families.

## Decisions for review

- **Composition:** a `Decoder`, not an architecture of its own as GLM-5 is. It costs the generalizations above; it is expected to
  cost no speed (dispatch stays static, and a backend may still fuse a composite family), which step 6 measures.
- **The reference's FP8 and FP4 roundings** (products' inputs, caches, the index) are the model's arithmetic in both profiles: the model
  was made with them.
- **The reference kernel's `bf16` weights** in blocks of 64 picks are `Replay`'s, not `Native`'s: they are how the authors' code reads,
  which "Right" is measured against, and in a made-up model a step of `bf16` there, through the grouped output's FP8 rounding,
  changes later layers enough to move greedy tokens. `Native` keeps the read `Wide`.
- **Fixtures without a CUDA device** are provisional until the six kernels' outputs are captured on one.
- **The first milestone** is text alone, without DSpark and vision.

## Not in this plan

- **DSpark,** the layer that guesses a block of tokens: noise tokens after the row's, a low-rank Markov head sampled token by token,
  a confidence head, reading the mean streams of layers 37 to 39. The reference has its forward pass but not the loop that checks
  guesses, and rheon has no block drafting. A plan of its own, built off by default.
- **Vision:** the encoder, the aligner and the router's bias for image tokens.
- **GLM-5 as a `Decoder`,** and latent attention as a `Keys` choice: this plan makes them possible.
- **Routing on the device** with a bias to pick and `sqrtsoftplus` scores: the route runs on the host.
