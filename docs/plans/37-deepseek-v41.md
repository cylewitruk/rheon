# DeepSeek-V4.1

DeepSeek-V4.1-Flash is a model of routed experts in FP4 and most else in FP8 ([some in `bf16` and
`f32`](../../crates/rheon-arch-deepseek4/docs/the-checkpoint.md)), whose attention reads a window of recent
rows beside compressed entries that an index picks, with n-gram embeddings before some layers. Its real checkpoint is larger
than the memory of any host it runs on here, so its experts and n-gram tables are read from disk.

**Built,** on the CPU, Metal and CUDA (whose kernels have run on no device), each shared piece for any family:

| | Described in |
| ---- | ---- |
| What a layer does, its settings, token map and n-grams | `rheon-arch-deepseek4`'s rustdoc; its place among other indexes in [ready-made parts](../design/ready-made.md#reading-the-past) |
| FP8 and FP4 weights with block scales; tables of values and scales | `rheon-quant-fp`'s rustdoc, [formats](../design/crates.md#crate-layout), [raw tensors](../design/experts.md#catalog-and-records) |
| The op families and their arithmetic | The rustdoc of [the layer families](../design/crates.md#layer-families); [which kernels](../design/backends.md#which-kernel) on Metal, and [on CUDA](../design/backends.md#cuda-backend) |
| States and values that layers share, carried mixes | [The step IR](../design/execution.md#step-ir) |
| What is right, where rheon differs and by how much | [Numbers](../design/numbers.md#deepseek-v41) |
| The checkpoint through the builder, by token ids | `crates/rheon/src/builder/deepseek4.rs` and its preset, `crates/rheon/ready/deepseek4.toml` |

On a cut of the real checkpoint, rheon's CPU gives the authors' logits without error where the authors' code adds its `f32` sums in
rheon's order and rheon follows the authors' picks; its own differ at exact ties only. [The
records](../../crates/rheon-arch-deepseek4/README.md#measured) have that, its device work measured alone, and the checkpoint's sizes.

What follows is open.

## Open, in order

| | What | Done when |
| ---- | ---- | ---- |
| 1 | [Its chat format and serving](#its-chat-format-and-serving) | `rheon run` and `rheon serve` answer from text, the format byte for byte the authors' |
| 2 | [The real folder through today's builder](https://github.com/cylewitruk/rheon/issues/130) | It opens, and the cut's checks hold |
| 3 | [Measured](#measured) | Records of its speed, memory and reads, and status gives them |
| 4 | [What could be faster](#what-could-be-faster) | Ranked by the trace of 3; what pays is built, or is a plan's |
| 5 | [On CUDA](#on-cuda), and [the authors' kernels captured](#the-authors-kernels-captured) | Both need a device |
| 6 | [Not yet measured or shown](#not-yet-measured-or-shown) | Each a test or a line in a record |
| 7 | [Its wiring in its family's crate](#its-wiring-in-its-familys-crate) | `rheon` has no `deepseek4` feature, and the engine builds and tests with every family's crate removed |

7 comes after 1 and 3, which edit the files it moves and add the family to the program.

## The checkpoint

`deepseek-ai/DeepSeek-V4.1-Flash-1017` at `08c8657f02291e11b6f6b63e0e16014f8e748518`, 475.24 GiB in 48 shards ([its settings and
sizes whole](../../crates/rheon-arch-deepseek4/docs/the-checkpoint.md)). What the chat format and the measurements need of it:

- **Tags:** `deepseek_v41`, and its `text_config`'s `deepseek_v41_text`. Token ids: begin 0, end 1. The model's pad, which the
  n-gram hash uses, is 2, apart from the tokenizer configuration's padding.
- **In memory:** 9.17 GiB, which fits either Apple silicon host in scope (64 and 48 GB). Its 268.95 GiB of text experts and
  188.83 GiB of tables are read from disk. It runs from its own shards on the 48 GB host, the one with the disk room.
- **A decoded row** reads at most 240 experts (40 layers, 6 a row, 18,800,640 bytes each: 4.51 GB when none is held) and 48
  table rows of 264 bytes, so the store's hit rate decides the speed. The preset's 16 GiB of slots hold about 900.
- **Caches** are small at the lengths to be measured: at 1,048,576 rows one sequence's entries and index keys take 3.125 GiB in
  `bf16`.

## Its chat format and serving

- **The format.** The authors' `encoding/encoding.py` as a `rheon_chat::Format` in `rheon-arch-deepseek4` (`chat.rs`, as the
  other families have theirs, and no cargo feature): thinking on and off, `reasoning_effort`, DSML tool calls and their reader.
- **Checked** byte for byte against the authors' encoder, over `rheon-chat`'s conversations and the cases of their
  `test_encoding.py` (`tests/fixtures/chat/generate.py`). The saved ids of `bench/prompts` (`.deepseek.tok`: two of the
  reference set, one of the mixed) are reproduced from their texts, the generation prefix included.
- **The reply:** its reader across streaming boundaries, the limits of tool choice, the choosing defaults of
  `generation_config.json`, and the end token, through `rheon run` and an HTTP request to `rheon serve`.
- **In the program:** the family in the list `models!` of `crates/rheon-cli/src/lib.rs`, with its preset and read as
  `BlockFloat`, so that a folder of either tag is detected, and `--family` names it. The list's commands take routed experts
  only with a migration (`routed, chat, migrates`), and this family has none, so they need a way for routed models without one.
  Migrating and verifying [a copy of its experts](#what-could-be-faster) comes later.
- **The whole checkpoint's conversations** are labelled as observations, as no reference runs it here.

## Measured

By the [measuring skill](../../.agents/skills/bench-protocol/SKILL.md), on the 48 GB host with nothing else on it, every built
optimization at its best measured setting, over the reference and mixed prompt sets.

- **Speed:** cold time to the first token, warmed prompt throughput, and decode over a fixed window, each repeated with its
  spread.
- **Settings:** the slots' budget is the largest that the host's measured headroom allows beside the resident weights, the
  caches of the four table planes, the sequence's caches and scratch. The preset has none measured yet: 16 GiB is a guess,
  nothing is guessed ahead, and the store's threads and keep rule are as other families have them.
- **Memory:** the peak, measured from outside the engine, as Qwen4's was: resident weights, slots, prompt scratch, caches.
- **Reads:** the experts' and the tables' bytes read and hits, apart, each with its unit and denominator.
- **A diagnostic trace of the same runs,** launches, copies and scratch by layer, a whole layer's peak scratch among them. It
  ranks [what could be faster](#what-could-be-faster); the peak memory doesn't.

## What could be faster

Each is kept only if it pays, and measured on the checkpoint.

| What | Known | Shown by |
| ---- | ---- | ---- |
| Index keys in segments, a launch each | 2.6 times the contiguous time for a decoded row of 1,048,576 entries ([times](../../crates/rheon-arch-deepseek4/docs/index-on-metal.md#times)) | The same scores |
| Candidates pin each row's newest block by copies, 3 a row | 184 copies for 64 rows | The same candidates |
| A cut cache is joined by a copy to be read; read it in place | 128 MB a sequence at 131,072 entries, 4.4 ms of a decoded row ([the read](../../crates/rheon-arch-deepseek4/docs/read-on-metal.md#launches-copies-and-scratch)) | The same bytes |
| One decoded row read `Wide` (the builder's engine reads `Blocks`), and a launch for each sequence | 1.3 times the one-source kernel's time | |
| A masked pick scans every place; a fused or gathered form | 0.62 ms for 16,384 eligible of 1,048,576 | The same picks |
| Products of four decoded rows | Where [MLX's products](../../crates/rheon-arch-deepseek4/docs/products-on-metal.md#beside-it-never-chosen) are furthest ahead | The format's arithmetic |
| Caches stored packed: a `BlockEncoding` on a state's rows | 0.87 GiB in place of 3.125 at 1,048,576 rows | Decoded values, picks and continued logits byte for byte |
| Table rows read before the step is submitted, from the kept history after a partial check or a fork | | The same bytes, repeated ids and concurrent gathers included |
| A contiguous copy of the text experts (`migrate`, `verify`) | Another 269 GiB of disk | Its records byte for byte against the shards |
| A route that stays on the device | `Packed` takes no bias to pick, and Metal's device route is `Softmax` alone, so this model routes on the host | The host's picks |

Metal reads at most four sources in one read; no family reads more than two.

## On CUDA

- **The device tests.** They are written, for each family of pieces and for the made-up model, and have run only with the CPU in
  the device's place; the kernels compile to PTX by clang, which isn't NVRTC's compile. They run with [the
  others](25-cuda.md#device-evidence): NVRTC's compile, loading, and each family against the CPU, byte for byte but where the
  device's `exp`, `sin` or `cos` enters; then each layer from the CPU's inputs, the whole model's choices and logits, and its
  invariances on one device.
- **The arithmetic.** The model's config asks for `Replay`, whose reads CUDA refuses
  ([#122](https://github.com/cylewitruk/rheon/issues/122)), so the whole model's tests set `Native`. If CUDA is to run the model
  so, `Native`'s whole distance from the authors' code has to be measured first: only each index and each read are.
- **GLM-5's pooled keys** moved onto CUDA's `PoolGated`, keeping their arithmetic. The bytes of the code before (`7467d47`) and
  after (`2b21384`) are still to be compared on one device.

## The authors' kernels captured

The authors' six kernels (`inference/kernel.py`, TileLang) run on CUDA only, and [the fixtures replace
them](../design/numbers.md#deepseek-v41) by torch functions (`crates/rheon-quant-fp/tests/fixtures/kernels.py`). Capture the
outputs of all six on a CUDA device, over the inputs the fixtures use, and check the replacements against them. Until then every
result against the reference, the made-up model's and the cut's, is provisional. If transformers gains the model, it is a second
reference.

## Not yet measured or shown

| What | Today |
| ---- | ---- |
| The time of experts gathered as a route picks them: six picks a row, over rows with repeated and distinct experts, gate and up on one rounding of their input | Their sizes are [timed as plain products](../../crates/rheon-arch-deepseek4/docs/products-on-metal.md), and their launches counted |
| Reads in `Blocks` over grown caches; in `Wide`, for 4 sequences and for 512 rows | [Timed](../../crates/rheon-arch-deepseek4/docs/read-on-metal.md) over contiguous ones, and `Wide` over grown ones for 1 and 64 rows |
| A fixture with a near tie at each cutoff (candidate blocks, entries, experts), held by the score-error rule, also on Metal, and the invariances over it | The made-up model's generator refuses a tie, and no row is made to be near one. The cut had exact ties, on the CPU |
| How clear each cutoff of the whole model's test on Metal is: the least separation of its blocks, entries and experts | The choices are compared directly with the CPU's, and are the same on two GPUs. One whose arithmetic moves a near tie would fail, and need tokens whose cutoffs are clear |
| On Metal, reads in `Blocks` of 63 and 64 slots, of a row with no pick, and under a sink that is NaN in one head | On the CPU; Metal's tests have them for `Wide` of one source, and 65 slots |
| The whole made-up model on Metal by the forms the checkpoint takes | It has 4 query heads and 7 slots a read, so its reads go a head at a time, in one block of 64. Heads together, over several blocks, are tested alone, and ran on the cut |
| Bounds of Metal's pieces and whole model frozen on draws apart, as the CPU's are | Constants each test names (1/64, 1/128, 10^-5) |
| On the cut: how many rows of Metal's chained run are past `E`, where each first departs, and the selections that differ at each cutoff; the same of the authors' code in torch's order; and the long prompt's peak memory and time on both sides | [Medians alone](../../crates/rheon-arch-deepseek4/docs/a-cut-of-the-checkpoint.md#run-through-reported). The tests write the first two, when the cut is run again |
| On the cut: Metal's attention of the rows where it picks as neither the CPU nor the authors | Checked to be finite |
| A later entry or token changing no earlier pick, in both profiles and on Metal | On the CPU under `Replay` (`tests/index.rs`); the whole model changes a token and compares logits |
| Training: the decoder refuses the backward of this model's parts, entries and merge, its head's statistics (scores wider than its rows) and experts run by parts, and no test runs the backward refusals | [Plan 35](35-backward.md) has the other families' |

## Its wiring in its family's crate

DeepSeek-V4.1's wiring moves into `rheon-arch-deepseek4` as GLM-5's, Llama's and Qwen4's did: its loader generic over the backend,
its preset with it, `rheon`'s tests of it (`crates/rheon/tests/deepseek4.rs`, `deepseek4_cut.rs`) into the family, and `rheon` without
its `deepseek4` feature and dependency. What says the facade still holds it changes with it: [crates](../design/crates.md) (its
layout and facade, and its tests' exception), and the readmes of `rheon`, `rheon-arch-deepseek4` and `rheon-quant-fp`.

## Not in this plan

- **Two hosts.** [#130](https://github.com/cylewitruk/rheon/issues/130) has them, through the builder.
- **DSpark,** the checkpoint's layers that guess a block of tokens: noise tokens after the row's, a low-rank Markov head sampled
  token by token, a confidence head, reading the mean streams of layers 37 to 39. The reference has its forward pass but not the
  loop that checks guesses, and rheon has no block drafting. A plan of its own, off by default.
- **Vision:** the encoder, the aligner and the router's bias for image tokens. In the n-grams, image spans would stop a history
  (`NGramHash`'s `stop`).
- **Other block encodings:** NVFP4 (E4M3 scales per 16 values and a scale per tensor) is one of the same kind. DeepSeek-V3's
  blocks of 128 × 128 are the same layout as FP8's here, which Metal's kernels don't read.
- **Latent attention as a `Keys` choice,** and [GLM-5 on the decoder](https://github.com/cylewitruk/rheon/issues/135): the pieces built here make
  them possible. This model's attention is one mixer of its own; its parts become choices of `rheon-mixers` when a second family
  uses them. Latent attention would need matrices for each head around the shared one, which is unproven.
- **Other engines:** none is compared with.
