# rheon: where things stand

What runs today, the latest numbers, and what is being worked on. The [roadmap](roadmap.md) says what comes next and why; the
[design](design/overview.md) says how rheon is built. A change that finishes, starts, drops or measures something updates this page.

*Last checked: 2026-12-13, against `main` at `7cfc294`: what runs against the crates and their tests, and each number a plan
records against that plan. The figures recorded only on this page (from Qwen4's layer that guesses with `bf16` read from disk to a
launch's cost) have no record to check against; the [benchmarks](benchmarks/README.md) index the records and name those figures.*

## What runs

| Model | CPU | Metal | CUDA | Real checkpoint |
| ---- | ---- | ---- | ---- | ---- |
| GLM-5 | Made-up, whole | Made-up, whole | Made-up, whole; not run on a GPU yet | GLM-5.3-Flash, 4 bits, on one host or two; through `rheon` on both |
| Qwen3.5 with experts | Made-up, whole | Made-up, whole | Made-up, whole; not run on a GPU yet | Not yet |
| Qwen4 | Made-up, whole, with its layer that guesses | Made-up, whole | No | Qwen4-35B-A3B, `bf16` or 4 bits, on one host or two; `bf16` through `rheon` on both |
| Llama | Made-up, whole | Built through the builder and `rheon`; not shown by a test | Made-up, whole; not run on a GPU yet | Not yet |
| DeepSeek-V4.1 | Made-up, whole; a cut of the real checkpoint | Made-up, whole; a cut of the real checkpoint | Made-up, whole; not run on a GPU yet | DeepSeek-V4.1-Flash-1017, greedy tokens by ids on one Apple silicon host; not yet through `rheon`, its speed not measured |

| Capability | State |
| ---- | ---- |
| Experts read from disk on demand, with rules of what to keep and guesses ahead | Built; guesses on one host or two, each model's router ranking as its route does |
| Two hosts: a routing rank and a serving rank, experts split by a placement | Built, over Thunderbolt, decoded rows' replies landing where the GPU reads them; more ranks through the builder, each holding any part of the experts, tested in one process on the CPU |
| The model's own guesses (an extra layer), checked in the step | Built, for GLM-5 and Qwen4 |
| From text to text: prompt, choosing a token, stopping | Built ([text and serving](design/text-and-serving.md)): the authors' encodings and readers for GLM-5.3-Flash, Qwen3.5 and Qwen4, greedy or sampled choosing with penalties and tool-choice limits, and a conversation runner; GLM-5.3-Flash and Qwen4 run conversations on their real checkpoints ([three turns](benchmarks/text/three-turns.md), through a program that `rheon run --conversation` has since replaced). Sampled and penalized picks chosen on the device on Metal, the host's picks (CUDA's kernel not run on a GPU yet) |
| Any model read in any format rheon has, from a folder by its authors' names or MLX's | Built, for the formats a backend's layers take ([composition](design/composition.md)). Run to log probabilities over made-up folders on the CPU: Llama, the made-up family, Qwen4 with experts and DeepSeek-V4.1 in affine against the same values plain; GLM-5 and Qwen4 unquantized, the bytes of affine with nothing quantized, on Metal too. Qwen4-35B-A3B's own `bf16` files, found as unquantized, gave the same 32 greedy tokens through `rheon` on one Apple silicon host as before they were read so. No other real checkpoint has run in a form new to its family |
| Composed models, memory budgets, a typestate builder | In part: composed decoders, and the builder (`rheon::Engine::for_model`), always built on Unix as `rheon::builder` and tested over a made-up family of its own, whose steps take what makes each part ([composition](design/composition.md#builder)). Missing: memory budgets |

## Latest numbers

Greedy decoding on two Apple silicon hosts (64 and 48 GB) linked by Thunderbolt. Each row names its engine and workload.

**GLM-5.3-Flash, 4 bits** (169 GiB, larger than both hosts' memory), experts read from disk, on two hosts:

| Engine and workload | Decode |
| ---- | ---- |
| `rheon::ready::glm5_flash` (now the builder's GLM-5), a 283-token prompt, 128 tokens, guesses on | 109.0 to 109.1 ms a token (about 9.2 tokens a second), 54 of 73 guesses right; the reference's tokens. With aligned reads, a median of 98.3 ms (10.2 tokens a second) against 112.8 in the same alternating runs ([measured](benchmarks/experts/aligned-reads.md#in-the-engine)) |
| The trial program it replaced, 24 prompts of 26 to 2,277 tokens, all capabilities on against all off | 104.3 ± 6.1 against 219.3 ± 8.4 ms a token (2.1 times) |

On the 48 GB host alone, every expert from its disks, the same prompt, 128 tokens, its own guesser of tokens off: 271 to 295 ms a token
guessing experts, against 315 to 321 without; the same tokens ([measured](benchmarks/experts/guesses-on-one-host.md)).

**Qwen4-35B-A3B** through the builder, by its adapter (`rheon_arch_qwen4::family` now): a 33-token prompt, 512 tokens, timed over the last 128, three runs an arm.

| Setup | Decode | With its layer that guesses |
| ---- | ---- | ---- |
| One host, `bf16`, experts read from disk | 25 tokens a second | |
| Two hosts, `bf16`, all experts held | 35 tokens a second | 45 tokens a second |
| One host, 4 bits, all experts held, the route on the device | 58 tokens a second | 70 tokens a second, 86% of guesses right |

Prompt speed, on a 2,266-token prompt with guessing off and the route on the host: 118 tokens a second on one host with `bf16`
read from disk, 325 on two hosts holding `bf16`, 316 on one host holding 4 bits. Every arm of a precision and route gives the same
tokens on one host and on two; the route on the device first parts from the host's at token 104 for `bf16` and 219 for 4 bits
(Metal's `exp` and summing order aren't the host's). On one host with `bf16` read from disk, guessing experts gains little (41.4
against 42.1 ms a token), as the store already holds 97% of what is asked for, so its tuning leaves it off. Against the authors'
code, Qwen4 cut to four layers gives transformers' greedy pick after each of the prompt's 33 tokens and the same next 10 decoded
tokens; the 11th parts where the authors' two best logits are 0.023 apart ([measured](benchmarks/qwen4/against-the-authors-code.md#a-cut-of-the-real-checkpoint)). Long contexts (8k tokens and more) haven't been measured.

Qwen4's ready-made settings take what measured best: its layer that guesses where the checkpoint has one, the experts a host runs
preloaded as many as fit, and layers on the device wherever the store holds every expert the host runs (elsewhere they land, as
before). Sampled replies don't check guesses, but every decode step still runs the layer and stops for the host's choice to feed
it, which a quick check put at 18% on one host and 15% on two; leaving the layer out of those steps means keeping its own state
whole (its cache and the row waiting for its next token), so it waits for a measurement of where those steps' time goes.

With `bf16` read from disk on one host, the layer that guesses gains at both host classes' tunings, ms a token after the first
eight rounds, four runs an arm: 31.4 to 32.3 against 38.7 to 39.3 on the 64 GB host (38 GiB), 53.8 to 54.6 against 67.8 to 68.2 on the
48 GB one (24 GiB, copies on two disks); the 33-token prompt, 512 tokens.

The n-gram tables' rows, read with the file cache bypassed and kept in rheon's own cache (512 MiB a table), cost little. On the 48 GB
host, its file cache purged before each of three runs, whole runs counted: the 33-token prompt and 512 tokens asked for 9,176 rows in
273 gathers, 16% already in memory, and gathers waited 9 to 48 ms for reads in all, against about 28 s; the 2,266-token prompt (after a
one-token warm-up) and 32 tokens asked for 33,848 rows and waited 0.46 s, against 20.2 s for the timed prompt alone. A table
holds far more rows than were asked, so none was dropped: every row read was the first ask for it, and a different keeping rule
wouldn't change these reads. Reading a prompt's rows sooner could hide at most the time gathers waited.

Where decode's time goes there, from every command buffer's GPU times (`host.gpu_times`), guessing on, over a window of 400 tokens'
time (400 × the ms a token) ending at the last buffer's end: 53.4 ms a token, 25.4 of them inside the engine's command buffers (1,505
launches in 23 buffers) and 28.0 outside them. Of that 28.0, 24.7 came before buffers that had to wait, when the host reached them, for
something not done yet (experts still being read, the store's waits), and 3.3 before buffers that didn't. A buffer started about 30
µs after it was committed. With guessing off: 68.3 ms, 37.0 inside buffers, 25.5 before buffers that waited, 5.8 before others.
The GPU time of a command buffer of 32 × 32 `gemv`s of one row, over their count, on that host (the ignored test `launch_cost`): 3.4
to 7.4 µs a launch when each reads the one before (10 to 1,000 launches), 0.2 to 0.4 when none does (10 to 1,000).

Sampled by the checkpoint's settings on one host, 4 bits held, 160 tokens: 23.9 to 25.6 ms a token choosing on the device, against
28.5 to 29.2 with the host choosing and 37.3 to 42.5 with the host sorting the whole row as before; the same ids
([measured](benchmarks/text/sampled-picks.md)).

## In progress and next

| | What |
| ---- | ---- |
| [Guessing ahead](plans/07-guessing-ahead.md) | Built and measured on GLM-5.3; next: loading what the guesses name sooner, and enabling the existing device decision in the plain scheduler |
| [Qwen4](plans/28-qwen4.md) | Built, and runs on its real checkpoint ([records](benchmarks/qwen4/README.md)); next: tiled products for prompt speed, a comparison with llama.cpp, and what wasn't measured (energy, landing alone, long contexts) |
| [Qwen3.5 with experts](plans/24-qwen35.md) | Runs made-up on the CPU and Metal; next: a family for the builder, the real 35B, and the comparison with MLX on the same files |
| [CUDA](plans/25-cuda.md) | Written and tested on the CPU's terms; its 153 device tests (one of them needs two GPUs) wait for a GPU, then what memory of its own changes, and a real model |
| [DeepSeek-V4.1](plans/37-deepseek-v41.md) | Steps 1 to 3 built: FP8 and FP4 weights with block scales (`rheon-quant-fp`), rounding in blocks, raw tensors read from disk; rotation options and YaRN, attention over several sources, gated pooling and picking the best blocks, the arithmetic values of residuals, experts and the head, n-gram `fill` and `stop`, and tables with scales; on the CPU against the authors' code. The decoder's parts use several states and pass values of the step, and its hyper-connections carry `pre` past token parts and to the head. Step 4 built: the whole model on the decoder (`arch-deepseek4`), its settings, loader, attention, index and n-grams, on the CPU against the authors' code (every layer's attention to the bit, its read weighing picks in blocks as their kernel does, and every layer's logits within 10^-6 but one row, a traced rounding). Step 5 built: GLM-5's pooled keys through each backend's `PoolGated` and Qwen4's picks through `RectifiedScores`, `PickBest` and `ExpandBlocks`, their recorded bytes unchanged on the CPU and Metal, Qwen4's picks on Metal 1.6 to 3.4 times faster for prompts, up to 18% faster decoding by counting, and the same past it. Step 6a built: products in blocks of floats on Metal (FP8 and FP4, the input packed, a row's bytes the same alone and in any batch, tiles of the SIMD groups' matrices on a GPU that qualifies), experts' products listed, a launch a form, and `GroupedLinear`; for plain products, the packed form chosen over rounding as it reads (1.11 to 2.49 times its time), the grouped output 0.44 to 0.66 of the copies' time; MLX's products, which add otherwise, take 0.64 to 0.99 of ours. Step 6b built: the read on Metal, rotations of the last channels by adjacent pairs and back, reads of several sources, and `Blocks` by 8 heads together, their scores once for prompts; prompts' reads 0.43 to 0.57 of today's kernel's time, 4 decoded sequences 0.95, one decoded row 1.3. Step 6c built: the index on Metal, its scores the CPU's bytes in both profiles by the SIMD groups' 8 × 8 multiply-adds, masked picks by counting or a threshold (counting now up to 1,024 places for calls of up to 16 rows, 1.11 to 1.36 times faster there unmasked), block maxima, masks of blocks and every pooling; a row's scores of 1,048,576 entries in 1.7 ms, its candidates in 0.34 ms. Step 7a built: the whole model on Metal, its hyper-connections, SwiGLU, `f32` sums of experts, `f32` products, mapped n-gram ids and keyed gate the CPU's arithmetic; the made-up model's logits within 2.0·10^-7 of the CPU's, with its experts and picks, and the same bytes however its steps are cut, checked or batched. Step 7b built: the whole model on CUDA on the CPU's terms, its device tests written and run with the CPU in its place, its kernels compiled to PTX but not run on a GPU. Step 8a built: the checkpoint through the builder, from its shards, its experts and tables read from disk; on a cut of 26 layers with the real weights, the CPU's logits without error against the authors' code in the same order of sums, its own selections differing only at exact ties, and Metal stage by stage within bounds calibrated on another prompt. Next: its chat format and serving (8b), then its measurements (8c) |
| [The builder's steps](plans/47-the-builders-steps.md) | Steps 1 to 7 built: models apart from their families, settings read by the part they belong to, tensors in any format rheon has held against their files, a step for what keeps experts, one for other ranks and what each of them holds, and memory that a store divides. Next: the link over RDMA into its own crate, once the work on it lands; GLM-5.3-Flash's and DeepSeek-V4.1's real folders opened by it, and two hosts |
| [Escaped experts](plans/39-escaped-experts.md) | Built: the codec, escaped copies a migration writes and verify checks; Metal reads escaped experts in place, decodes first for other products and for an expert's own launch of 32 rows or more, and routes dense experts on the device; CUDA decodes first (its tests wait for a CUDA device); ranks of plain and escaped experts give one plain rank's bytes. A call's dense experts in one launch made Qwen4 `bf16` decode 1.2 to 2.0% faster ([measured](benchmarks/backends/dense-experts-together.md)). Escaped copies at the budget's slots against plain, Qwen4 `bf16` ([measured](benchmarks/experts/escaped-experts.md#through-the-engine)): on the 48 GB host alone, 14.1% less time a token and 14.9% less a prompt; on the 64 GB host alone, 9.4% and 36.2% less; on two hosts at 24 GiB each, 10.6% and 9.2% less; two hosts holding every expert take 9.2% and 25% more, so they stay plain. Next: the mixed prompts |
| [Backward passes](plans/35-backward.md) | Step 1 built: backward plans derived from forward ones, expert parallelism's fragment, and the `Stats`, `Trains` and `TrainsPass` capabilities. Step 2 built: the CPU's backward of products, norms, elementwise functions, feed-forward layers, rotations, attention's reads, plain residuals, token statistics and the head's statistics in blocks, against autograd and numerical gradients. Step 3 built: terms on products, feed-forward layers, a composed model's parts and GLM-5's, and term files, LoRA on the CPU against PEFT's forward, on Metal against the CPU, and on CUDA with the CPU in the device's place (its tests wait for a GPU). Step 4 started: terms' backward, LoRA's on the CPU against autograd and numerical gradients; the parts' backwards with their terms (attention, the gated feed, the head in blocks) on the CPU against autograd and numerical gradients; the trainer (`rheon-train`): LoRA on a made-up Llama on the CPU, one sequence at a time, its gradients and an Adam update against its authors' code in `torch`; saving and going on, bitwise a run that never stopped, under a run's manifest; stacked `A`s and `x · Aᵀ` kept for the backward, bitwise the terms one by one, an update 1.9% faster on the CPU ([where it stands](plans/35-backward.md#where-it-stands)) |
| [Composable KV caches](plans/41-kv-cache.md) | Resident buffers built. Paging proposed independently of NVMe. Read traces and empty landings await measurement before the [decision on file backing](plans/41-kv-cache.md#deciding-whether-to-build-file-backing) |
| [Reduce](plans/45-reduce.md) | In progress: a pass that shares test support, retires experiments, folds crates and features, measures the headline numbers again and closes plans. Step 1 built: the documents corrected, and the measured records indexed in [`docs/benchmarks/`](benchmarks/README.md). Of step 4, two crates are modules now: plan passes are `rheon-core`'s `pass`, and the links in one process `rheon-transport`'s `inproc`; and the seven layer crates are one, `rheon-layers`, a module a family, which the backends implement without a feature for each. Step 7 done: 16 plans closed, and those built in part cut down to what is open |
| Planned | [Qwen3.8-Flash-Next](plans/26-qwen38.md), whose layers Qwen4 brought; [every affine width](plans/27-affine-widths.md) (3, 5 and 6 bits); [agent benchmarks](plans/31-agent-benchmarks.md); [loaded picks first](plans/33-loaded-picks-first.md), an experiment after paletted scales; [families depend up](plans/46-families-depend-up.md), which moves each family's wiring out of the facade into its own crate and gives the engine a made-up family to test with: steps 1 and 2 built; [the builder's steps](plans/47-the-builders-steps.md), where each part of an engine is a step that takes a type and any model is read from any layout, encoding and quantization, written for review; and, after it, quantizing in `rheon migrate`, which alone will quantize |

## Finished

Built, and measured where a row says so. What a plan leaves open is in the plan; what a closed one left is in the roadmap's
[remaining work](roadmap.md#remaining-work-by-area).

| | What |
| ---- | ---- |
| [From the trial into rheon](benchmarks/glm5/from-the-trial.md) | Done: the builder's engines give the trial program's tokens at its speed, the small channel between hosts without copies ([measured](benchmarks/glm5/split-over-two-hosts.md#without-copies-against-copied)); the first step after a prompt costs one cold round (about 60 to 240 ms more than the next) |
| [Paletted scales and biases](design/experts.md#palettes) | Built: a copy whose experts keep each distinct scale and bias once, every product reading it with the plain matrix's bytes on the CPU and Metal (on every real expert of GLM-5.3, on both hosts) and on CUDA, whose tests wait for a GPU. On two hosts GLM-5.3-Flash decodes 12.8% faster with it (95.4 to 83.4 ms a token) and reads prompts 6.9% faster, the same tokens; over 24 other prompts 12.6% and 8.6% ([measured](benchmarks/experts/paletted-two-hosts.md)). Its preset migrates to it. Qwen4's 4-bit experts grow 5.6% and run 3.5% slower than from a plain copy ([measured](benchmarks/experts/paletted-qwen4.md)). Ranks of paletted and plain copies give one rank's tokens, on the CPU. |
| [Aligned reads and contiguous copies](design/experts.md#contiguous-copies) | Built and measured: the store's recording and a replay on the real store; aligned reads, 24% off the mean wait in the replay and 15% more tokens a second on two Apple silicon hosts, on there ([measured](benchmarks/experts/aligned-reads.md)) and off on Linux until [a Linux host measures them](plans/32-aligned-reads.md#linuxs-direct-reads); composed sources (`store.sources`) and origins; the `migrate` tool (contiguous experts, optionally a whole model folder; checksums opt-in, several threads: 164 GiB in under 2 minutes). With contiguous copies on both hosts, decode was 2% faster than with the routing host's plain folder (95.3 against 97.2 ms a token, before and after; [measured](benchmarks/experts/contiguous-copies.md)), so they stay opt-in; reading whole records was slower and is off unless set. Qwen4 `bf16` on one 48 GB host: a copy decodes 6% and reads prompts 21% faster than the checkpoint, and on two disks 23% and 76%; on two hosts, preloaded, copies start 27% sooner ([measured](benchmarks/experts/copies-qwen4.md)) |
| [Table rows behind a contract](design/execution.md#step-ir) | Built: core's `TableRows`, read from disk by `rheon-experts-ssd`'s `DiskRows`; the decoder and Qwen4's model name neither a disk nor a platform. On the CPU and Metal, rows the host gathers give the same logits as tables in memory; the real checkpoint, tables on disk, gives the same token ids as before ([checked](benchmarks/qwen4/table-rows.md)) |
| [Text in, text out](design/text-and-serving.md) | Done |
| [An OpenAI-compatible server](design/text-and-serving.md#the-server) | Done: Chat Completions whole and streamed, usage, log probabilities, cancellation and back-pressure, tool calls and every tool choice over several turns, models, health, refusals and the queue; Responses whole and streamed, with held responses and sealed reasoning; on a made-up model. `rheon serve`, and Codex CLI over Responses, Pi and mini-swe-agent over Chat Completions completing tool turns on Qwen4 and GLM-5.3-Flash, on one host and two; a lost peer stops the engine and health ([recorded](benchmarks/serving/agent-harnesses.md)). Text completions, whole and streamed, of a raw prompt of text or ids, with legacy log probabilities. Telemetry: a line per request with its label, times to each generated id, settings, reuse and call counts, also when cancelled or failed |
| [From a folder, text in and out](design/text-and-serving.md#the-program) | Done: the builder (`rheon::Engine`) over a family contract (`rheon::family`), with Qwen4 (with experts and dense), GLM-5 and Llama as families: GLM-5 and Qwen4 give the ready-made engines' bytes on Metal, and made-up Llama and Qwen4 folders their engines made by hand on the CPU, alone and on ranks of uneven budgets (Llama's path on Metal is built, not shown); text through it (chat, raw and ids), GLM-5's and Qwen4's conversations their authors' ids; the `rheon` program (`run`, `serve`, `migrate`, `verify`), detecting a folder's family, on Metal the same ids, guesses and link counts as the examples it replaced, every difference's mean below zero, Qwen4's prompt on one host within ±1% and the other five intervals inconclusive ([measured](benchmarks/text/rheon-against-the-examples.md)); the `reference` and `mixed` prompt sets in `bench/prompts`, and the measuring skill's scripts over `rheon`. GLM-5 decoded at 93 ms a token there against the [paletted copies' record](benchmarks/experts/paletted-two-hosts.md)'s 83.4, as that record's own build did by then; a budget control implicates memory pressure on the routing host. The examples are gone but `qwen4-quantize` |
| [Shared reads](design/backends.md#which-kernel) | Built and measured: dense forward products of three rows or more read each weight once for up to 8 rows, `gemv`'s bytes; Qwen4 `bf16` prompts 9 to 25% faster (16% on the 48 GB host with the final build), decode within 1% on the 48 GB host and two hosts ([measured](benchmarks/backends/shared-reads.md#through-the-engine)) |

## Inference follow-ups

Recorded against `8b0462a` on 2026-12-12, so that a review's findings aren't lost. None is scheduled: before a first
release, a check or a protection like these waits until a failure or a measurement asks for it. The cheapest first look
is the [full-pool replacement baseline](plans/06-loading-experts.md#choosing-victims-in-a-full-pool).

| Area | Recorded |
| ---- | ---- |
| Expert storage | [Retry on a verified mirror](plans/43-mirror-failover.md) after identity is established. Measure [disk selection](plans/06-loading-experts.md#choosing-a-disk) and [memory headroom](plans/02-plain-engine.md#sizing-the-expert-pool) before comparing [ownership](plans/11-more-hosts.md#1-better-shares) |
| Decode | [Predict the exposed cost](plans/44-decode-cost.md) and check it on held-out traces |
| Transport | Qualify [registered memory](plans/03-expert-parallel.md#when-a-registered-range-can-be-reused) and compare [polling after stalls](plans/03-expert-parallel.md#queue-queries-after-a-stall). [Larger reply slots](plans/03-expert-parallel.md#reply-slot-size) stay parked |
| Numerics and kernels | [Long contexts on real checkpoints](plans/00-numbers-and-speed.md#real-checkpoints-over-long-contexts) and [CUDA device tests and profiling](plans/25-cuda.md#device-evidence) |
| Serving | [Concurrent conversations](plans/31-agent-benchmarks.md#concurrent-conversations) through the existing queue before changing scheduling |

## Found in the reduce round

Recorded on 2026-12-13, while [the reduce round](plans/45-reduce.md) and the change of families to depend on the engine were
built, so that what was seen and left isn't lost. None is scheduled. What is a defect or a small repair is an issue; what wants a
design stays here.

| Area | Found, and left |
| ---- | ---- |
| Issues | Tests that read the guesser's count without waiting ([101](https://github.com/cylewitruk/rheon/issues/101)); Metal's routing on the device behind `quant-mlx` ([102](https://github.com/cylewitruk/rheon/issues/102)) and its grouped product's second ask ([103](https://github.com/cylewitruk/rheon/issues/103)); two reports about the builder that nobody confirmed ([104](https://github.com/cylewitruk/rheon/issues/104), [105](https://github.com/cylewitruk/rheon/issues/105)); doc comments in `rheon-layers` that name a model ([106](https://github.com/cylewitruk/rheon/issues/106)); two items with no caller ([107](https://github.com/cylewitruk/rheon/issues/107)); no check of a build for a target that isn't Unix ([108](https://github.com/cylewitruk/rheon/issues/108)) |
| CI | Hosted runners' GPUs fail a launch under load, and tests that reach Metal are tried again there. Running them one at a time would remove the load, at longer shards |
| CUDA | No routing on the device (`MoeRouted`, `PackedRoutes`). DeepSeek-V4.1's model asks for an arithmetic its attention refuses, so it compiles there and would fail when run. Nothing has run on a device |
| The builder | Three of a host's settings are Metal's alone (`host.awake`, `host.gpu_times`, `host.escaped_decoded_from`); the CPU's and CUDA's backends ignore them. Copies in `store.sources` that complete each other don't complete the experts that the model's folder describes: with the folder of a migration of some experts and a copy of the others as sources, a rank alone is refused for experts without tensors before the second is opened, and a serving rank doesn't say that it has the second's |
| Core | [Rows beyond a route's](plans/45-reduce.md#3-experiments-retired) are refused on one rank by each backend's kernel and not over ranks; the rule's home is one check where a route is bound |
| Tests' support | DeepSeek-V4.1's made-up model is still included by path from three other crates' tests, and two helpers in its tests repeat `rheon-testing`'s; the facade's and the program's tests find other crates' fixtures by assuming sibling folders |

## Waiting for decisions

What the main speed number is, how much quality loss is acceptable, and which tasks test it ([plan 1](plans/01-baseline.md#for-the-maintainer-to-decide)).
Whole-model claims beyond those above wait on them.

Two rows above that the reduce round left as they are, because their sources disagree: backward passes read "Step 4 started" while
[plan 35](plans/35-backward.md) marks its pieces built one by one, and [plan 41](plans/41-kv-cache.md) sits under "In progress"
while the roadmap lists it as planned.
