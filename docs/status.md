# rheon: where things stand

The one list of what is done, in progress, waiting and dropped. The [roadmap](roadmap.md) says in which order and why, and the plans say how. A change that moves something here updates this list too.

*Last checked: 2026-12-06.*

## What works today

| | CPU | Metal (GPU) |
| ---- | ---- | ---- |
| A whole GLM-5, small and made up | Yes | Yes: [piece 7](design.md#piece-7-residual-and-a-small-glm-5) |
| A whole Llama, small and made up | Yes | **No:** its attention is missing |
| A real checkpoint | Not run yet | GLM-5.3-Flash in 4 bits and Qwen4-35B-A3B in `bf16` or 4 bits run in rheon's ready-made engines (`rheon::ready`), on one host or two. Qwen4 against its public code on its first four layers: the same greedy picks. GLM-5.3 against another engine's answers only |
| GLM-5's parts | All | All, in both profiles. Not promised to be exact as a whole yet: [numbers](plans/00-numbers-and-speed.md) |
| Loading experts on demand, with rules of what to keep | Yes | Yes |
| From text to text: prompt, choosing a token, stopping | No | No |
| Several hosts | Ranks emulated in one process, in tests | A routing rank and one serving rank over Thunderbolt (`rheon::ready`); more ranks emulated in tests |

## Roadmap steps

| Step | State | There | Missing |
| ---- | ---- | ---- | ---- |
| 0 [Numbers and speed](plans/00-numbers-and-speed.md) | In part | Native profile; GLM-5 on the CPU against its public code | Scoreboard, portability, accuracy limits as a contract |
| 1 [Baseline and checks](plans/01-baseline.md) | In part | [Benchmark harness](plans/17-benchmarks.md), and one case: a layer's experts against MLX | Captures, marks, the quality test. Needs the [maintainer's decisions](plans/01-baseline.md#for-the-maintainer-to-decide) |
| 1b [Composable models](plans/15-composable-models.md) | In part | [Experts and routing as parts](plans/16-expert-parts.md); states that layers share | Composed kernels on Metal; adapters; the rest of the slots |
| 2 [Plain engine](plans/02-plain-engine.md) | In part | `rheon-sched-single`: one conversation on one host, read by whole conversations that reuse saved points, decoded a token at a time, given drafts checked; GLM-5 through it gives the trial's tokens at its speed | The builder, memory budgets, the model's own guesses (plan 23, step 4), forks |
| 2b [A second model](plans/18-second-model.md) | In part | Its steps 1 to 4: settings, attention in steps, states, decoder, a whole Llama, all on the CPU | Its steps 5 and 6; Metal; a real checkpoint and its speed |
| 3 [Two hosts](plans/03-expert-parallel.md) | In part | In rheon: the split by a placement, its requests and a serving rank (`rheon-parallel-expert`, `rheon-transport`); on two hosts over Thunderbolt (`rheon-transport-jaccl`), the trial's tokens at 145 to 147 ms a token against its 141 to 145 | Registered memory and no copies (plan 23, step 3, part two), the placement from a file, memory budgets |
| 4 [Turns and prefixes](plans/04-turns-and-prefixes.md) | In part | Checkpoints and forks in memory; the engine keeps one branch and its saved points (the end of each prompt, marked starts), reuses the longest that a request starts with, and drops the least recently used | Named branches, forks in the engine, budgets for points |
| 5 [One routed layer](plans/05-routed-layer.md) | In part | [Values that go after their last reader](../crates/rheon-core/src/ir.rs); [launches](plans/19-metal-launches.md), [experts that the GPU finds](plans/20-experts-on-the-gpu.md), [rows in place](plans/22-rows-in-place.md) | [The rest of the microseconds](plans/21-microseconds.md); going on before it's known |
| 6 [Loading experts](plans/06-loading-experts.md) | In part | Rules of what to keep, replayed on a recording; memory that is kept ready; starting with what is loaded; threads that read, straight into slots; guesses that wait behind what is needed, tried with the routers; reads in pieces; reads from disk past the system's cache, from copies on several disks (`rheon-experts-ssd`): a second disk on the helper took 115.5 to 109.6 ms a token; each row of a check guessed for, four layers ahead, 109.4 to 107 | Better guesses and rules |
| 7 [Guessing ahead](plans/07-guessing-ahead.md) | In part | Checks of given guesses. Delta attention's state after every row, so a check keeps any first part of its rows. GLM-5.3-Flash's extra layer on the CPU and Metal: its weights, its cache, the row that waits, and the host deciding mid-step. In the engine: the model's own guess checked each round, decided in the step; guessed experts (`rheon-predict`) on both hosts. On two hosts, the trial's tokens and right guesses at its 110 ms a token ([plan 23](plans/23-from-the-trial.md)) | Guessing for everyone from the rank that routes, the faster ways [below](plans/07-guessing-ahead.md#slow-parts-of-the-first-version), how far to guess |
| 8 to 14 | Not started | Plans | |

| [Metal piece](design.md#build-order) | State |
| ---- | ---- |
| 1 to 5: queues, products, `base`, `ffn`, `moe`, `ssm`, `attn` | Done |
| 6: rows in place | Done, by [plan 22](plans/22-rows-in-place.md). Caches with windows wait for attention on Metal that uses them |
| 7: hyper-connections, native attention, then a small GLM-5 | Done |
| 8: prompt chunks | Not started. Prompts run row by row |

## Now and next

| | What |
| ---- | ---- |
| **In progress** | [Guessing ahead](plans/07-guessing-ahead.md): the extra layer is built and tested. On the real model the text is the same as without guessing, and about 74% of guesses are right. On both hosts, after a short prompt: 128 ms a token against 144 without guessing, with experts guessed from both rows of a check and the faster-forgetting rule ([measured](plans/07-guessing-ahead.md#measured-what-a-round-spends)). Most of what is left is loading experts. Next: the extra layer's experts, loading, then the decision on the GPU. For the [lean exchange](plans/03-expert-parallel.md#a-lean-exchange): Metal's queue now encodes the work after a wait while it waits, and commits it once the reply is in, behind the work before it, which may still be running. Each run can report the gaps that are left. Without copies on both hosts: replies land in pinned Metal memory that Combine reads in place, the helper reads requests where they land and writes its replies where they are sent from. The GPU picks each row's best token, so the host reads ids at the cut. The GPU can also decide what a check keeps ([step 2](plans/07-guessing-ahead.md#step-2-as-built)), but on two hosts its time varies, from 124 to 148 ms a token, against a steady 126 to 127 with the host deciding. Both ask for their experts at the same time; the difference comes after the request. On both hosts: 125.5 to 128.1 ms a token, the same text in every run, and 111.5 to 117.2 with reads in pieces; the exchange's own cost is now about 4 us, and loading experts is about 93 ms of each token ([measured](plans/03-expert-parallel.md#measured-the-lean-exchange-on-two-hosts)) |
| **Next** | [From the trial into rheon](plans/23-from-the-trial.md): the reference is recorded, and the plain engine (`rheon-sched-single`) gives its tokens on one host, reusing saved points, and the split, the model's own guesses and guessed experts give the trial's best on two hosts: its tokens and right guesses at 109.8 and 110.0 ms a token against its 110.0 and 110.5; and a short program over `rheon::ready::glm5_flash` gives the same at 109.5 and 112.4 ms a token, and 311.9 alone. The lead's catalog now comes from the helper (step 5, part b): a lead's folder needs only its own experts, and the hosts check at the start that they run the same model; on both hosts the same tokens and right guesses at 109.1 and 109.0 ms a token against part a's 108.7, the start about 0.8 s longer. The first step after a prompt costs one cold round, about 60 to 240 ms more than the next, not 0.8 s ([measured](plans/23-from-the-trial.md#order)); the first token waits on the prompt, about 14 s for 283 tokens on both hosts. Next: the split without copies. Also: the prompt's time to the first token; delta attention and hyper-connections (5b, 5c), the router (6), joined experts' launches (6b, 6c), ranking (3b) |
| **Also in progress** | [A second family, Qwen3.5 with experts](plans/24-qwen35.md), to compare with MLX on the same files. Steps 1 and 2 are built, on the CPU, in `rheon-decoder` and `rheon-arch-qwen35`: a made-up model of three layers of gated delta attention and one of attention over all rows, with experts stored stacked and a shared expert, is the authors' bit for bit after its first layer and within about one of bf16's steps a layer after that, with the same greedy picks, also as MLX's converter quantizes it; a prompt in uneven pieces, decoding and a branch give the same bytes as the whole. GLM-5 cuts its steps after its routers by the same code. Next: Metal (attention with grouped keys at 256 wide, gated delta, a router on the device), then the real 35B |
| **Started** | [A second GPU: CUDA](plans/25-cuda.md), mainly to test which backend contracts hold on a GPU with memory of its own. What GPU queues share apart from encoding (the worker, in-order resolution, access to memory, grants, freed memory) moved out of the Metal backend into `rheon-queue`; Metal's 223 tests pass unchanged. Pieces 1–8 are written: device, queues and completions; `base`, picks and decisions; affine products; FFN and MoE; attention, latent attention with its pooled index, delta and gated delta attention (Native only); rows in place, read where they are; plain residuals and hyper-connections; made-up Llama and Qwen3.5 against their authors' fixtures, and the made-up GLM-5 end to end against the CPU, with bytes copied and host transfers per token counted; experts through a cache of records in host memory (`rheon_experts::Hosted`). None of the 87 device tests has run on a GPU yet. Next: a GPU to run them on, then piece 9 |
| **Planned** | [A third family, Qwen3.8-Flash-Next](plans/26-qwen38.md), at 8 bits with its MTP layer: built like GLM-5.3-Flash and about its size. [Every affine width](plans/27-affine-widths.md): 3, 5 and 6 bits |
| **Also in progress** | [Qwen4](plans/28-qwen4.md), step 1 built: its hyper-connections (`GatedStreams`) on the CPU, the authors' bit for bit on a `bf16` fixture. Step 2 built, on the CPU: attention over the rows that picks name (`AttendPicked`), decoding only those rows; the index's pooled keys and picks, the authors' on a fixture; and the layer that reads by it (`Indexed`), within 2 steps of `bf16` of the authors' layer with the same picks, in pieces, checks and branches the same bytes. Step 3 built, on the CPU: n-gram embeddings (`NGrams`, a new kind of part that adds to the streams from tokens), the authors' ids exactly and their streams within 2 steps of `bf16`, tables in memory. Step 4 built: `rheon-arch-qwen4`, a made-up model with experts and a dense one, the authors' bit for bit in their first layer and within about a step of `bf16` a layer after, with the same greedy picks. Step 5 built, on the CPU, off unless asked for: its layer that guesses, on any decoder (`Paired` states, a draft part in `rheon-decoder`, `StreamJoin`), within a step of `bf16` of transformers' `MtpModel` on a made-up model, with the same picks where they are clear; in pieces, checks kept in part, forks and sequences decoding together, the same bytes, and the trunk's unchanged with it on. Step 6 built: both indexes keep their best blocks by one rule (`best_blocks`), GLM-5's bytes unchanged. Step 7, measured alone on Metal ([numbers](plans/28-qwen4.md#measured-alone-step-7)): the hyper-connections' mixer (`Residual<GatedStreams>`), 25 µs of GPU a decoding row in three launches, which beat two and one; the index's scan (`PickBlocks`), 1.1 ms a row at a context of a million rows, most of it ranking. Both agree with the CPU. Table rows read from the checkpoint's shards past the cache: 0.18 ms a decoding row (16 rows) and 46 ms a prompt chunk of 512, as 4 KiB aligned reads from 16 threads, the fastest measured; 256-byte reads were charged as many disk bytes as 16 KiB ones. Step 8 built: every op Qwen3.5 and Qwen4 need is on Metal, and their made-up models run there, near the CPU and the same bytes however cut; `Rows` keep their rows in one memory (`Grown`); the index ranks blocks by a threshold past 768 blocks, 0.48 ms of GPU a row at a context of a million (was 1.11). Step 9 built: the n-gram tables' rows read from the checkpoint's files as a step needs them (`TableRows`), the same bytes as tables in memory. Step 10, in progress: the real Qwen4-35B-A3B runs on Metal through `rheon::ready::qwen4`, alone or on two hosts, experts streamed or preloaded, `bf16` or 4-bit, every arm of a precision the same tokens on one host and two ([numbers](plans/28-qwen4.md#the-checkpoint-on-one-host-then-two-step-10)): a 64 GB host streaming `bf16` experts decodes at about 25 tokens a second, two hosts holding them all at about 35, 4-bit at about 40 on one host or two, and at 58 on one host with the route on the device (no expert-route landings), 70 with its layer that guesses (86% of guesses right, the same tokens); prompts at 120 to 330 tokens a second. Against transformers on the checkpoint cut to four layers: the same greedy picks. Next: tiled products, llama.cpp's comparison |
| **Blocks whole-model numbers** | The decisions below. Real checkpoints load in the engine |
| **Waits for a decision** | What the main speed number is; how much quality loss is acceptable; which tasks test it ([plan 1](plans/01-baseline.md#for-the-maintainer-to-decide)) |

## The first target, on two hosts

GLM-5.3-Flash in 4 bits (169 GB), on an M4 Max and an M4 Pro linked by Thunderbolt, measured by the trial program before rheon's engine replaced it; rheon's ready-made engine has since given the trial's tokens at its speed ([plan 23](plans/23-from-the-trial.md)). Each host reads the experts that it has from its own disk; the Max has 155 of 288 a layer. Greedy. One run each; times per token leave out the first 8.

| | Room for experts, Max and Pro | Tokens | Per token |
| ---- | ---- | ---- | ---- |
| Earlier that night: after a prompt of 283 | 28 and 30 GiB | 64 | 301 ms. The same answer as on one host |
| Now: after a prompt of 283 | 40 and 33 GiB | 128 | 141 ms. The same 32 tokens as on one host |
| Now: after a prompt of 1,973 | 38 and 33 GiB | 64 | 171 ms |
| Now: after a prompt of 1,973 | 42 and 33 GiB | 128 | 156 ms |
| Now: after a prompt of 3,467 | 32 and 33 GiB | 512 | 171 ms |

| Prompt | Earlier that night | Now |
| ---- | ---- | ---- |
| 283 tokens | 23 s | 13.5 s |
| 1,973 tokens | 55 to 80 s in two chunks; one chunk didn't finish in 200 s | 20.6 s |
| 3,467 tokens, one chunk | 43.1 to 46.3 s | 35.8 s |

Of 256 tokens of another engine's answers, the same first choice: 241 and 244 with *Stored* products, 246 and 239 with *Fused*. Another engine, on the same hosts, also reading experts from the disks, with none dropped and without the model's own guesses, took about 312 ms a token (its profile's median, after the prompt of 283 tokens). With half the experts dropped, it read a prompt of 10,830 tokens at about 127 tokens/s. The model doesn't fit in the two hosts' memory (169 GB against 64 and 48 GB), so no engine runs it from memory alone here.

## Measured, and kept

Details, machines and limits are in the plans. Only the rows about the first target's checkpoint are of a whole model.

| What | Effect | Plan |
| ---- | ---- | ---- |
| Launches together, memory used again, one launch for all experts | A layer's experts: 1.33 to 1.06 times MLX's time | [19](plans/19-metal-launches.md) |
| Batches don't wait for what is done; the GPU finds its experts | 8 layers, all loaded: 1.41 to 1.02 times MLX's time | [20](plans/20-experts-on-the-gpu.md) |
| Starting with the experts that are loaded | 8 layers: 24 to 27% less time, and the same with none loaded | [20](plans/20-experts-on-the-gpu.md#way-2-as-built) |
| A model's layers, with GLM-5's sizes and made-up weights | 1.4 ms a layer with delta attention, 1.9 to 2.2 ms with latent attention, before what follows. Nothing to compare with yet | [21](plans/21-microseconds.md#a-models-layers-measured) |
| Memory used again, as a setting, and next states that aren't cleared | Four delta layers: 5.80 to 4.81 ms. Without the setting, 5.19 | [21](plans/21-microseconds.md#memory-for-the-next-states-measured) |
| Maps of heads in one launch | Four latent layers: 7.5 to 4.9 ms after 64 rows, 8.6 to 6.0 ms after 2,100 | [21](plans/21-microseconds.md#maps-of-heads-in-one-launch-measured) |
| A GPU that is kept awake | The first target on two hosts: 181.5 to 155 ms a token, one run each | [21](plans/21-microseconds.md#something-to-do-for-the-gpu-measured) |
| Asking again for memory that is kept ready | The same: a prompt of 1,973 tokens, 51 to 38 s, as a 10 s stop goes away. Both with values dropped after their last reader | [19](plans/19-metal-launches.md#memory-that-is-kept-ready) |
| Products of several rows that share the weights, without changing a row's answer | The same: 24.5 to 20.6 s. Experts alone: 1.5 times as fast with 28 rows each | [21](plans/21-microseconds.md#products-of-several-rows-measured) |
| Rows of a prompt at the same time in latent attention | The same: 34.5 to 24.5 s | [21](plans/21-microseconds.md#rows-of-a-prompt-in-latent-attention-measured) |
| Values that are dropped after their last reader | About 4 GB less in a prompt chunk of 1,024 tokens, by sizes | |
| Rules that count the rows of a prompt, and other weights | The same: 190 to 171 ms a token after a prompt of 1,973, and about 150 to 144 after 283 | [6](plans/06-loading-experts.md) |
| Guesses with the next layers' routers | 163 to 167 ms, to 152 to 153 a token | [6](plans/06-loading-experts.md) |
| Rows stay where they are | One attention layer after 128,000 rows: 5.55 to 1.83 ms | [22](plans/22-rows-in-place.md) |
| Uses that fade, as a rule of what to keep | 5 to 12% fewer loads in most cases, 1% more in one | [6](plans/06-loading-experts.md) |
| Reads in pieces of 512 KB to 1 MB, the most urgent first | 126 to 112 to 115 ms a token on two hosts; 256 KB is slower than whole tensors | [6](plans/06-loading-experts.md) |
| A copy of the experts on the helper's second disk, read from whichever is less busy | 115.5 to 116.0 against 109.6 to 111.8 ms a token on two hosts | [6](plans/06-loading-experts.md) |
| Each row of a check gets its own guesses, for four layers ahead (`rows = "each"`, `ahead = [8, 6, 4, 2]`) | 109.4 to 109.5 against 106.1 to 108.1 ms a token on two hosts, the same text | [6](plans/06-loading-experts.md#measured-where-loading-still-waits-with-both-guessers) |
| What each piece is worth, one off at a time | All on: 104.4 to 107.1 ms a token; all off: 177 to 183; the GPU kept awake +45, guesses with routers +21, the model's own guesses +12, the second disk +8, pieces +6, each row's guesses +4 | [6](plans/06-loading-experts.md#measured-what-each-piece-is-worth) |
| 24 prompts of other kinds, all on against all off | 104.3 ± 6.1 against 219.3 ± 8.4 ms a token, 2.12× (short prompts 96.3, 2.18×), the same text in every pair; 2.71 against 2.37 J a token | [6](plans/06-loading-experts.md#measured-24-prompts-all-on-against-all-off-with-power) |
| How often a later layer's router, on an earlier layer's rows, names a row's 8 experts of 288 (`guesses.measure`) | 1 to 4 layers ahead: 70.6, 61.2, 55.3, 50.6% after a short prompt; 67.2 to 46.0% after a long one; layer 25 is the hardest | [6](plans/06-loading-experts.md#measured-how-often-a-later-layers-router-names-its-experts) |

## Tried, and dropped or put off

| What | Why |
| ---- | ---- |
| Metal's loading queue ("fast I/O") | Dropped: scattered reads were slower, and errors were missed ([20](plans/20-experts-on-the-gpu.md#metals-loading-queue)) |
| Experts as slots in a few large buffers | Dropped: a table of addresses costs nothing that shows ([20](plans/20-experts-on-the-gpu.md#way-1-as-built)) |
| Keeping all weights, or all memory, ready for the GPU | No gain in a model whose experts are all loaded, with nothing else in memory ([21](plans/21-microseconds.md#a-models-layers-measured)). Popular experts stay ready, if that's set |
| Spinning, threads of the highest class, relaxed math, untracked memory | Dropped: no gain, or worse ([19](plans/19-metal-launches.md)) |
| A cache rule learned from how often experts came back | Not built: little gain, and worse at first ([6](plans/06-loading-experts.md)) |
| Several layers in one submission | Dropped: one is best ([20](plans/20-experts-on-the-gpu.md)) |
| Waiting on a shared event instead of a handler | Put off: 2 to 3% |
| A tail of free rows that one state owns | Replaced by a memory that knows its last row ([22](plans/22-rows-in-place.md)) |
| Going on into the next layer before it's known | Put off: needs its own numbers ([20](plans/20-experts-on-the-gpu.md#later-go-on-before-its-known)) |
| Loaded experts first (idea 38) | Not built: answers would depend on timing |
| Guessing the extra layer's experts; counting layers 3 and 45 more in the cache; the helper running a share of the lead's experts; guesses read soonest needed first | No faster, or slower ([6](plans/06-loading-experts.md#measured-where-loading-still-waits-with-both-guessers)) |
| MLX's runtime inside rheon | Not wanted. Its kernels are used |

## Ideas

The numbers are the roadmap's [ideas](roadmap.md#ideas).

| State | Ideas |
| ---- | ---- |
| Built | 10 rules of what to keep; 21 no interpreter; 22 experts found on the GPU; 23 fewer stops |
| In part | 26 fused kernels; 28 conversations kept in memory |
| Tried, not used | 13 disk straight to the GPU, by Metal's queue |
| Has a plan, not built | 1 to 9, 11, 12, 14, 16 to 18, 20, 24, 25, 27, 29 to 31, 33 to 35, 37, 40 |
| Its plan is still to be written | 15, 19 |
| Research | 36, 39 |
| Not rheon's (32), or not built (38) | 32, 38 |
