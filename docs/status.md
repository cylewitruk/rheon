# rheon: where things stand

What runs today, the latest numbers, and what is being worked on. The [roadmap](roadmap.md) says what comes next and why; the
[design](design/overview.md) says how rheon is built. A change that finishes, starts, drops or measures something updates this page.

*Last checked: 2026-12-13, against `main` at `7cfc294`: what runs against the crates and their tests, and each number a plan
records against that plan. The latest numbers were measured again on 2026-12-20, at `a1e5fa9` (DeepSeek-V4.1's at `a9eb09e`'s tree). The figures recorded only on this
page (the 64 GB host's layer that guesses with `bf16` read from disk, the n-gram tables' rows and sampled replies' cost) have no
record to check against; the [benchmarks](benchmarks/README.md) index the records and name those figures.*

## What runs

| Model | CPU | Metal | CUDA | Real checkpoint |
| ---- | ---- | ---- | ---- | ---- |
| GLM-5 | Made-up, whole | Made-up, whole | Made-up, whole; not run on a GPU yet | GLM-5.3-Flash, 4 bits, on one host or two; `rheon run` on two, `rheon serve` on one and two |
| Qwen3.5 with experts | Made-up, whole | Made-up, whole | Made-up, whole; not run on a GPU yet | Not yet |
| Qwen4 | Made-up, whole, with its layer that guesses | Made-up, whole | No | Qwen4-35B-A3B, `bf16` or 4 bits, on one host or two; `bf16` through `rheon` on both |
| Llama | Made-up, whole | Made-up, whole; through the builder and `rheon` built, not shown by a test | Made-up, whole; not run on a GPU yet | Not yet |
| DeepSeek-V4.1 | Made-up, whole; a cut of the real checkpoint | Made-up, whole; a cut of the real checkpoint | Made-up, whole; not run on a GPU yet | DeepSeek-V4.1-Flash-1017, greedy tokens by ids on one Apple silicon host, its speed [measured](../crates/rheon-arch-deepseek4/docs/speed-on-one-host.md) through its test; not yet through `rheon` |

| Capability | State |
| ---- | ---- |
| Experts read from disk on demand, with rules of what to keep and guesses ahead | Built; guesses on one host or two, each model's router ranking as its route does, shown the rows each router read by what they are, and refused when the engine is built where it can't be shown them or score them; a rank that serves experts asks of its backend only what runs them |
| Two hosts: a routing rank and a serving rank, experts split by a placement | Built, over Thunderbolt, decoded rows' replies landing where the GPU reads them; more ranks through the builder, each holding any part of the experts, tested in one process on the CPU |
| The model's own guesses (an extra layer), checked in the step | Built, for GLM-5 and Qwen4; the decoder's of its own residual, fed the trunk's streams or its rows merged |
| From text to text: prompt, choosing a token, stopping | Built ([text and serving](design/text-and-serving.md)): the authors' encodings and readers for GLM-5.3-Flash, Qwen3.5 and Qwen4, greedy or sampled choosing with penalties and tool-choice limits, and a conversation runner; GLM-5.3-Flash and Qwen4 run conversations on their real checkpoints ([three turns](benchmarks/text/three-turns.md), through a program that `rheon run --conversation` has since replaced). Sampled and penalized picks chosen on the device on Metal, the host's picks (CUDA's kernel not run on a GPU yet) |
| Any model read in any format rheon has, from a folder by its authors' names or MLX's | Built, for the formats a backend's layers take ([composition](design/composition.md)). Run to log probabilities over made-up folders on the CPU: Llama, the made-up family, Qwen4 with experts and DeepSeek-V4.1 in affine against the same values plain; GLM-5 and Qwen4 unquantized, the bytes of affine with nothing quantized, on Metal too. Qwen4-35B-A3B's own `bf16` files, found as unquantized, gave the same 32 greedy tokens through `rheon` on one Apple silicon host as before they were read so. No other real checkpoint has run in a form new to its family |
| Composed models, memory budgets, a typestate builder | In part: composed decoders, and the builder (`rheon::Engine::for_model`), always built on Unix as `rheon::builder` and tested over a made-up family of its own, whose steps take what makes each part ([composition](design/composition.md#builder)); a model described in code is built and runs (`spec::build`), each declaration's weights shared by the parts that run it, which cost no time against weights of their own on Llama's made-up model ([measured](benchmarks/decoder/shared-weights.md)), and the builder builds one (`rheon::Engine::composed`), dense or with routed experts read from the tensors given, from tensors with or without a folder, alone or, with routed experts, over ranks that compare their specs, naming the first setting that differs and not tensors' names; terms on a declaration are read by every part that runs it, beside terms of a part's own, and train as one parameter ([terms](design/training.md#terms)); Llama is its spec, which it runs with, its read config apart from the running one, and gives the bytes of its hand-written loader, which is gone; the builder's loading contract for a family's dense model that is its spec is implemented once, as a dense spec composed in code loads, and Llama's family loads by it, writing no loading of its own; two kinds of mixers, gated delta, gated keys, attention whose reading an index picks, norms of heads, norms kept less one, a rotation in part, a feed scaled by a gate, gated streams, hyper-connections (`pre` carried or not, the mixes their residual reads of the description), n-grams and a join of streams have descriptions, and how a part leaves the stream by replacing is held in the design; a spec's token parts give the logits and kept states of a model made by hand, their tables in memory or rows the host gathers, and the builder builds them, reading tables as its own `tables` settings say, which Qwen4's and DeepSeek-V4.1's options no longer hold; a model with routed experts composed in code (`spec::build_with`) gives the logits and kept rows of the made-up one made by hand, its routes landing or staying on the device, its experts numbered in any order, and guesses count layers in the order a step runs them; the builder's loading contract for routed experts is implemented once, for every composed model and a family's that is its spec, which Qwen4 then shared the catalog and guessers' routers of, with no slowdown found: on its checkpoint, 46.4 ms a token and a 17.6 s prompt before and after, peak memory 3 to 20 MB larger, its holder not named, and no increase detected on `main` in a later measurement ([measured](benchmarks/decoder/routed-experts-by-spec.md), [again](benchmarks/decoder/routed-experts-by-spec.md#where-the-larger-peak-went)); Qwen3.5 is its spec, built so, and gave the logits, recurrent states and keys of its hand-written loader, which is gone: through the builder, its loading contract its spec's, it gives the logits and tokens of its `load`, alone and over two ranks; a spec's layer that guesses (`Spec::draft`) is laid out after the trunk, its declarations apart, named from the root or the prefix, its experts' records taken run or not, routed when it runs and not guessed; both Qwen4s are its spec, one function of its config, and its hand loader is gone: the logits and kept states it recorded unchanged on the CPU and Metal, terms at their addresses, a migration taking the layer that guesses' experts whatever its kind; 632 fewer lines of source in its crate, its checkpoint's scores bitwise the hand loader's, and no slowdown found beyond the spread of runs: 71.65 and 71.70 ms a token before and after, decode's interval reaching +2%, a 36.3 s prompt level, its largest peak a few MB smaller ([measured](benchmarks/decoder/qwen4-by-spec.md)); DeepSeek-V4.1 is its spec, of its config and token map, its attention and n-grams described in its crate, and its hand loader is gone: the logits and kept states it recorded unchanged on the CPU and Metal, its checkpoint's capture bitwise the loader's on Metal, and no slowdown found on it: both prompts level, decode within the spread of runs, peak memory about 36 MB smaller ([record](benchmarks/decoder/deepseek4-by-spec.md)); a crate outside the workspace composes models in code, one with a mixer of its own, one with attention's rotation of its own, one of two kinds of mixers, one with routed experts, which gives the same logits, kept rows and log probabilities alone and over two and three ranks of uneven budgets in one process, and one of the newer pieces with a layer that guesses, the scores of both heads of the model made by hand alone and over two ranks ([`examples/composed`](../examples/composed/README.md)). Missing: memory budgets |

## Latest numbers

Greedy decoding on Apple silicon: an Apple M4 Max (64 GB) and an Apple M4 Pro (48 GB), alone or linked by Thunderbolt. Each row
names its engine, workload and record. Measured again on 2026-12-20 at `a1e5fa9` (DeepSeek-V4.1's test at `a9eb09e`'s
tree) unless it says it is earlier; Qwen4 on two hosts wasn't measured again
([#132](https://github.com/cylewitruk/rheon/issues/132)).

**GLM-5.3-Flash, 4 bits** (169 GiB, larger than both hosts' memory), experts read from disk, on two hosts through `rheon run`: the
64 GB host routing, the 48 GB host serving; a 283-token prompt, 128 tokens, its preset (the model's own guesses and experts guessed
ahead), four runs an arm, alternating ([measured](benchmarks/experts/paletted-two-hosts-again.md)).

| Copies of its experts, budgets routing / serving | Decode | Prompt, cold |
| ---- | ---- | ---- |
| Paletted, 36 / 33 GiB | 85.5 to 85.9 ms a token (median 85.8, about 11.7 tokens a second), 54 of 73 guesses right; the reference's tokens | 11.6 to 12.4 s |
| Plain contiguous, 36 / 33 GiB | 98.5 to 98.7 ms a token (median 98.6) | 12.7 to 13.4 s |

Paletted copies take 13.05% less time a token than plain ones at equal budgets (12.78 to 13.32%) and 8.4% less to read the prompt.
At the routing host's earlier budget of 40 GiB its process peaked at 51.3 GB beside other applications, and both kinds decoded at
125.5 to 139.3 ms a token: not comparable with the earlier record, which kept no peak (the same record). Earlier figures, each from another
comparison and build: 109.0 ms a token for the first engine ([measured](benchmarks/two-hosts/from-the-trial.md)), 98.3 with aligned
reads ([measured](benchmarks/experts/aligned-reads.md#in-the-engine)), 83.4 with paletted copies at 40 GiB
([measured](benchmarks/experts/paletted-two-hosts.md)) and 93 through `rheon` later at that budget
([measured](benchmarks/text/rheon-against-the-examples.md)). The trial program it replaced, earlier, over 24 prompts of 26 to 2,277
tokens: 104.3 ± 6.1 ms a token with every capability on against 219.3 ± 8.4 with all off, 2.1 times
([measured](benchmarks/experts/what-each-piece-is-worth.md#24-prompts-all-on-against-all-off-with-power)).

On the 48 GB host alone, earlier, every expert from its disks, the same prompt, 128 tokens, its own guesser of tokens off: 271 to 295
ms a token guessing experts, against 315 to 321 without; the same tokens ([measured](benchmarks/experts/guesses-on-one-host.md)).

**DeepSeek-V4.1-Flash-1017** on the 48 GB host alone, through its greedy test (`rheon run` doesn't open its folder yet), as stored,
read from one disk, 64 tokens after a 15-token prompt and after a 2,192-token one, three runs an arm
([measured](../crates/rheon-arch-deepseek4/docs/speed-on-one-host.md)):

| Slots for experts | Decode, after the short prompt and the long one | Prompts | Peak memory |
| ---- | ---- | ---- | ---- |
| 16 GiB | 525.5 and 555.8 ms a token (medians) | 9.6 s cold, 234.2 s | 29.1 GB |
| 20 GiB | 455.4 and 504.2 ms a token | 9.7 s, 229.7 s | 33.5 GB |

The same ids as on the 64 GB host, whose medians at 16 GiB (another build, unpaired) are 3% lower in decode and 6% lower in the long
prompt. Guessing experts ahead ([8, 6, 4, 2]) isn't shown to pay: decode 0 to 7% slower, two of four intervals above zero. What its path lacks: a copy on a second disk or in
another layout, as `rheon migrate` doesn't know the family yet; a budget above 20 GiB; its reads.

Found while preparing these runs: `rheon migrate` refuses a paletted folder named by `migrate.experts_of`, seen writing GLM-5.3-Flash's
plain routing folder from its paletted one; naming its experts (`migrate.experts`) works around it
([#370](https://github.com/cylewitruk/rheon/issues/370)).

**Qwen4-35B-A3B** on the 48 GB host alone through `rheon run`: a 33-token prompt, 512 tokens, timed over the last 128, three runs
an arm ([measured](../crates/rheon-arch-qwen4/docs/streamed-and-held-on-one-host.md)).

| Experts | Decode | With its layer that guesses |
| ---- | ---- | ---- |
| `bf16`, read from escaped copies on two disks, 24 GiB | 49.3 ms a token (20.3 tokens a second) | 38.1 ms (26.3 tokens a second), 239 of 271 guesses right |
| 4 bits, every expert held, the route on the device | 28.0 ms (35.7 tokens a second) | 20.8 ms (48.1 tokens a second), 237 of 274 right |

Prompt speed, on a 2,266-token prompt after a one-token warm-up, guessing off, the route on the host: 150 tokens a second with
`bf16` read from disk, 266 holding 4 bits. Peak memory 32.2 to 33.1 GB with `bf16`, 27.7 to 28.2 with 4 bits.

Earlier, at builds before escaped experts and shared reads, not measured again: on the 64 GB host alone, `bf16` read from disk at
25 tokens a second, 4 bits held at 58, and 70 with its layer that guesses, and prompts of 118 and 316 tokens a second; on two hosts
holding `bf16`, 35 and 45 tokens a second and prompts of 325 ([one host and two](../crates/rheon-arch-qwen4/docs/one-host-and-two.md),
[the route on the device](../crates/rheon-arch-qwen4/docs/route-on-the-device.md)). Every arm of a precision and route gave the
same tokens on one host and on two; the route on the device first parts from the host's at token 104 for `bf16` and 219 for 4 bits
(Metal's `exp` and summing order aren't the host's). On the 64 GB host with `bf16` read from disk (38 GiB), guessing experts gained
little (41.4 against 42.1 ms a token), as the store already held 97% of what was asked for, so its tuning leaves it off. Against the authors'
code, Qwen4 cut to four layers gives transformers' greedy pick after each of the prompt's 33 tokens and the same next 10 decoded
tokens; the 11th parts where the authors' two best logits are 0.023 apart ([measured](../crates/rheon-arch-qwen4/docs/against-the-authors-code.md#a-cut-of-the-real-checkpoint)). Long contexts (8k tokens and more) haven't been measured.

Qwen4's ready-made settings take what measured best: its layer that guesses where the checkpoint has one, the experts a host runs
preloaded as many as fit, and layers on the device wherever the store holds every expert the host runs (elsewhere they land, as
before). Sampled replies don't check guesses, but every decode step still runs the layer and stops for the host's choice to feed
it, which a quick check put at 18% on one host and 15% on two; leaving the layer out of those steps means keeping its own state
whole (its cache and the row waiting for its next token), so it waits for a measurement of where those steps' time goes.

On the 64 GB host alone, earlier, `bf16` read from disk at its tuning (38 GiB), ms a token after the first eight rounds, four runs
an arm: 31.4 to 32.3 with its layer that guesses against 38.7 to 39.3 without (recorded only here). Launches of 50 µs that keep the
GPU awake, the default now, took the 48 GB host's decode at its tuning then from 46.49 to 42.43 ms a token against 500 µs, its
prompts level ([measured](benchmarks/backends/keep-awake-launch-length.md)).

Earlier: the n-gram tables' rows, read with the file cache bypassed and kept in rheon's own cache
(512 MiB a table), cost little. On the 48 GB host, its file cache purged before each of three runs, whole runs counted: the 33-token prompt and 512 tokens asked for 9,176 rows in
273 gathers, 16% already in memory, and gathers waited 9 to 48 ms for reads in all, against about 28 s; the 2,266-token prompt (after a
one-token warm-up) and 32 tokens asked for 33,848 rows and waited 0.46 s, against 20.2 s for the timed prompt alone. A table
holds far more rows than were asked, so none was dropped: every row read was the first ask for it, and a different keeping rule
wouldn't change these reads. Reading a prompt's rows sooner could hide at most the time gathers waited.

Where decode's time goes on the 48 GB host, `bf16` read from disk as above, from every command buffer's GPU times
(`host.gpu_times`), one diagnostic run each, over a window of 128 × the ms a token after the first eight, ending at the last
buffer's end ([measured](benchmarks/backends/where-decode-time-goes.md)):
with guessing on, 40.0 ms a token, 25.8 of them inside the engine's command buffers (749 launches in 24.7 buffers) and 14.2 idle
before them, 9.6 before buffers that had to wait for something not done yet (experts still being read, n-gram rows) and 4.6
before others. With guessing off: 50.9 ms, 35.2 inside buffers (1,340 launches in 44.2 buffers), 8.9 idle before buffers that
waited and 6.8 before others. Over a window of 400 tokens' time, the idle time before buffers that waited is 10.4 ms a token against an earlier 24.7
(at 53.4 ms a token), and the time inside buffers level (25.2 against 25.4). The GPU time of a command buffer of 32 × 32 `gemv`s of
one row, over their count, on that host (the ignored test `launch_cost`): 3.0 to 7.1 µs a launch when each reads the one before (10
to 1,000 launches), 0.2 to 0.4 when none does.

Earlier, sampled by the checkpoint's settings on one host, 4 bits held, 160 tokens: 23.9 to 25.6 ms a token choosing on the device, against
28.5 to 29.2 with the host choosing and 37.3 to 42.5 with the host sorting the whole row as before; the same ids
([measured](benchmarks/text/sampled-picks.md)).

## In progress and next

| | What |
| ---- | ---- |
| [Guessing ahead](design/execution.md) | Built and [measured](../crates/rheon-arch-glm5/docs/guessing-ahead.md) on GLM-5.3; next ([#159](https://github.com/cylewitruk/rheon/issues/159)): loading what the guesses name sooner; deciding on the device what a check keeps was retired, its design parked in [#177](https://github.com/cylewitruk/rheon/issues/177) |
| [Qwen4](https://github.com/cylewitruk/rheon/issues/313) | Built, and runs on its real checkpoint ([records](../crates/rheon-arch-qwen4/README.md#measured)); next: tiled products for prompt speed, a comparison with llama.cpp, and what wasn't measured (energy, landing alone, long contexts, and its index's queries left out where every block fits, built: [#166](https://github.com/cylewitruk/rheon/issues/166)) |
| [Qwen3.5 with experts](https://github.com/cylewitruk/rheon/issues/165) | Runs made-up on the CPU and Metal, and through the builder on the CPU; next: the real 35B, `rheon run` listing it, and the comparison with MLX on the same files |
| [CUDA](https://github.com/cylewitruk/rheon/issues/170) | Written and tested on the CPU's terms; its 167 device tests, 137 in its crate (one of them needs two GPUs) and 30 of the families' models, wait for a GPU, then what memory of its own changes, and a real model |
| [DeepSeek-V4.1](https://github.com/cylewitruk/rheon/issues/338) | Runs whole, made-up, on the CPU and Metal, and its real checkpoint by token ids on one host; on a cut of that, the CPU's logits are the authors' without error, with their `f32` sums taken in rheon's order and their picks followed (rheon's own differ at exact ties only; [records](../crates/rheon-arch-deepseek4/README.md#measured), [where it differs](design/numbers.md#deepseek-v41)). On CUDA it is written, and run on no device. Its model is its spec, its hand loader gone: the made-up model's logits and kept states after each step that loader recorded hold on the CPU and Metal in both profiles ([baselines](../crates/rheon-arch-deepseek4/tests/fixtures/baselines/README.md)), and its checkpoint's capture is bitwise the loader's ([record](benchmarks/decoder/deepseek4-by-spec.md)). Its speed and peak memory on the 48 GB host, through its test ([record](../crates/rheon-arch-deepseek4/docs/speed-on-one-host.md)). Next: its chat format and serving, its real folder through [today's builder](https://github.com/cylewitruk/rheon/issues/130), then [its reads and its speed through `rheon`](https://github.com/cylewitruk/rheon/issues/341), and copies on a second disk once `rheon migrate` knows the family |
| [Backward passes](https://github.com/cylewitruk/rheon/issues/322) | Built ([how it works](design/training.md), [records](benchmarks/training/README.md)): backward plans derived from forward ones; LoRA as terms on a model's products, on the CPU and Metal, and on CUDA with the CPU in the device's place; the CPU's backward of what a Llama needs; and a trainer (`rheon-train`): LoRA on a made-up Llama on the CPU, one sequence a step, its gradients and an Adam update within 10^-5 and 10^-6 of its authors' code in `torch`, every factor near numerical gradients, stopping and going on bitwise a run that never stopped, also from a save whose folder failed to sync; the gated feed's and attention's gradients in `bf16` within 2e-2 of autograd in `f32`, and Qwen3.5's backward plan over one, two and three ranks. Next: [replays and sequences longer than a step](https://github.com/cylewitruk/rheon/issues/323), then experts; and the checks that what is built left, each in its step |
| Planned | [Qwen3.8-Flash-Next](https://github.com/cylewitruk/rheon/issues/306), whose layers Qwen4 brought; [agent benchmarks](https://github.com/cylewitruk/rheon/issues/316); [several conversations, the main one first](https://github.com/cylewitruk/rheon/issues/160), after the agent benchmarks' queueing measurements; [composable KV caches](https://github.com/cylewitruk/rheon/issues/346), paging resident state, and NVMe backing only if read traces and landing costs say so; [loaded picks first](https://github.com/cylewitruk/rheon/issues/167), a parked experiment; quantizing in `rheon migrate`, which alone will quantize |

## Finished

Built, and measured where a row says so. What a plan leaves open is in the plan; what a closed one left is in the roadmap's
[remaining work](roadmap.md#remaining-work-by-area).

| | What |
| ---- | ---- |
| [The CPU's batches hold their memory](design/backends.md#cpu-backend) | Built: each command records the buffers it reads and writes, and each part of a batch, between its waits, holds them through `rheon-queue`'s grants, as a GPU queue does; the host's reads and writes wait for it. The CPU passes the whole buffer contract but a backend's own overwrite. About 0.1 µs a command: a layer's step 0.2% slower, batches of 32 tiny commands from 11 to 14 µs ([measured](benchmarks/backends/cpu-batches-hold-memory.md)) |
| [A failed read, from another source](design/experts.md#expert-streaming) | Built: a piece whose read fails at a source with an I/O error is read again whole from each other source holding the expert, until one serves it; with every source failed, the error names each one's folder and cause, or is the one source's own where only one holds the expert. Tested on the CPU backend on macOS; fault overhead and demand tails not measured |
| Every affine width | Done: MLX's affine weights at 3, 5 and 6 bits as well as 1, 2, 4 and 8, each row one stream of bits, on the CPU and Metal ([backends](design/backends.md#kernels)), and read so on CUDA, not run on a GPU. MLX's kernels give MLX's bytes on one Apple silicon GPU (MLX 0.32.4), rheon's own agree with them or the CPU as at other widths, and a made-up model's log probabilities at 3 and 6 bits are its plain values' within the limits on both. Left: [timing each width](https://github.com/cylewitruk/rheon/issues/236), and [Qwen3.8's mixed checkpoint](https://github.com/cylewitruk/rheon/issues/312) |
| The reduce round | Done: shared test support (`rheon-testing`, and `testing` features with each crate's fixtures), experiments retired after they were verified, crates folded (`rheon-layers`, core's `pass`, `rheon-transport`'s `inproc`), Llama's, GLM-5's and Qwen4's wiring moved into their crates, chat formats' call grammar and argument typing shared in `rheon-chat`, a readme for every crate, 24 plans closed and 14 cut down to what is open. Then: device tests against the CPU that Metal and CUDA repeated written once (`rheon_testing::ops`), the CPU in the buffer contract, and fixtures read through their owners' `testing` features. Left: of [the headline numbers measured again](https://github.com/cylewitruk/rheon/issues/132), measured on 2026-12-20 but Qwen4 on two hosts; [test support](https://github.com/cylewitruk/rheon/issues/133) for the families whose devices make different claims, and [merges and splits](https://github.com/cylewitruk/rheon/issues/134) weighed; of those, the queue plumbing that Metal and CUDA both wrote is in `rheon-queue`, and the argument checks the backends repeated are in the crates that own their operands |
| The plan audit | Done: nine plans closed, their contracts moved to the design (guessing ahead's pairs and decision, training's promises, a Native qualification) and their measurements to records ([guessing ahead](../crates/rheon-arch-glm5/docs/guessing-ahead.md), [loaded picks first](benchmarks/experts/loaded-picks-estimate.md)); twelve cut to what is open. What they left is in one issue each: [#156](https://github.com/cylewitruk/rheon/issues/156) to [#168](https://github.com/cylewitruk/rheon/issues/168), four of them parked ideas (helpers, saving, what may change answers, loaded picks first) |
| [Families depend up](design/crates.md#tests) | Built: the builder knows no family and is behind no feature, over a made-up family its own tests run on; every family's wiring and each backend's preparation in its own crate; the engine's suites, each family's device tests in its crate, and core's tests over a stand-in backend. Left: backends listed once, which the program needs before it offers one that lacks some model's ops ([remaining work](roadmap.md#remaining-work-by-area)) |
| [From the trial into rheon](benchmarks/two-hosts/from-the-trial.md) | Done: the builder's engines give the trial program's tokens at its speed, the small channel between hosts without copies ([measured](benchmarks/two-hosts/split-over-two-hosts.md#without-copies-against-copied)); the first step after a prompt costs one cold round (about 60 to 240 ms more than the next) |
| [Paletted scales and biases](design/experts.md#palettes) | Built: a copy whose experts keep each distinct scale and bias once, every product reading it with the plain matrix's bytes on the CPU and Metal (on every real expert of GLM-5.3, on both hosts) and on CUDA, whose tests wait for a GPU. On two hosts GLM-5.3-Flash decodes faster with it at equal budgets, the same tokens ([latest numbers](#latest-numbers)); over 24 other prompts, earlier, 12.6% and prompts 8.6% ([measured](benchmarks/experts/paletted-two-hosts.md)). Its preset migrates to it. Qwen4's 4-bit experts grow 5.6% and run 3.5% slower than from a plain copy ([measured](benchmarks/experts/paletted-qwen4.md)). Ranks of paletted and plain copies give one rank's tokens, on the CPU. |
| [Aligned reads and contiguous copies](design/experts.md#contiguous-copies) | Built and measured: the store's recording and a replay on the real store; aligned reads, 24% off the mean wait in the replay and 15% more tokens a second on two Apple silicon hosts, on there ([measured](benchmarks/experts/aligned-reads.md)) and off on Linux until [a Linux host measures them](https://github.com/cylewitruk/rheon/issues/127); composed sources (`store.sources`) and origins; the `migrate` tool (contiguous experts, optionally a whole model folder; checksums opt-in, several threads: 164 GiB in under 2 minutes). With contiguous copies on both hosts, decode was 2% faster than with the routing host's plain folder (95.3 against 97.2 ms a token, before and after; [measured](benchmarks/experts/contiguous-copies.md)), so they stay opt-in; reading whole records was slower and is off unless set. Qwen4 `bf16` on one 48 GB host: a copy decodes 6% and reads prompts 21% faster than the checkpoint, and on two disks 23% and 76%; on two hosts, preloaded, copies start 27% sooner ([measured](benchmarks/experts/copies-qwen4.md)) |
| [The builder's steps](design/composition.md#builder) | Built: models apart from their families, settings read by the part they belong to, tensors in any format rheon has held against their files, a step for what keeps experts, one for other ranks and what each of them holds, and memory that a store divides; a store reads experts from its folder's files or from the tensors it is given (`Given`), the same bytes alone and over ranks, stacked or in a folder of their own; the link over RDMA in its own crate. Left: GLM-5.3-Flash's and DeepSeek-V4.1's real folders and two hosts through it ([#130](https://github.com/cylewitruk/rheon/issues/130)) |
| [Escaped experts](design/experts.md#escaped-matrices) | Built: the codec, escaped copies a migration writes and verify checks; Metal reads escaped experts in place, decodes first for other products and for an expert's own launch of 32 rows or more, and routes dense experts on the device; CUDA decodes first (its tests wait for a CUDA device); ranks of plain and escaped experts give one plain rank's bytes. A call's dense experts in one launch made Qwen4 `bf16` decode 1.2 to 2.0% faster ([measured](benchmarks/backends/dense-experts-together.md)). Escaped copies at the budget's slots against plain, Qwen4 `bf16` ([measured](benchmarks/experts/escaped-experts.md#through-the-engine)): on the 48 GB host alone, 14.1% less time a token and 14.9% less a prompt; on the 64 GB host alone, 9.4% and 36.2% less; on two hosts at 24 GiB each, 10.6% and 9.2% less; two hosts holding every expert take 9.2% and 25% more, so they stay plain. Left: the mixed prompts, which decide the preset ([#128](https://github.com/cylewitruk/rheon/issues/128)) |
| [Victims chosen in one pass, kept by worth](design/experts.md#expert-stores) | Built and measured: a full store chooses a request's victims in one scan, the same experts in the same order as a scan for each while no slot is let go of meanwhile, where its rule can name several at once (`Keep::drops`: `Recent`, `Faded`, `Popular`); for a rule that ranks by worth (`Keep::by_worth`: `Faded`, the default), it keeps each layer's slots in order instead, so that on the CPU a call that misses cost 4 to 9 µs instead of 35 to 89 at 2,696 to 6,536 slots of 43 layers. On the CPU, in a decode-shaped run of 43 layers, store time a token fell from 1,021–1,047 to 119–123 µs at 2,696 slots and from 1,154–1,170 to 123–129 at 3,268 (medians), the same experts missed; about 1% of a token on each two-host GLM-5.3-Flash rank, estimated, not measured end to end. A pool held by one layer stays even at the median, its p95 higher (45–46 against 38 µs at 2,696 slots) ([measured](benchmarks/experts/choosing-victims.md#slots-kept-in-order-by-worth)) |
| [Table rows behind a contract](design/execution.md#step-ir) | Built: core's `TableRows`, read from disk by `rheon-experts-ssd`'s `DiskRows`; the decoder and Qwen4's model name neither a disk nor a platform. On the CPU and Metal, rows the host gathers give the same logits as tables in memory; the real checkpoint, tables on disk, gives the same token ids as before ([checked](../crates/rheon-arch-qwen4/docs/table-rows.md)) |
| [Models composed in code](design/composition.md#models-composed-in-code) | Done: a model described once in Rust is laid out, loaded and run from that, alone or over ranks, and Llama, Qwen3.5, Qwen4 and DeepSeek-V4.1 are their specs; a family's model is given its config in code ([builder](design/composition.md#builder): `with_config` holds it to its folder's file, `override_config` doesn't), run and checked once before a tensor is opened; ranks of a family's model that is its spec agree on the spec they serve, whatever its config's source, and ranks that both trust each other (`build.validation`) compare nothing of the model, its tensors still held to their shapes, on the CPU. Left, for the first model that needs each ([#268](https://github.com/cylewitruk/rheon/issues/268)): what a value is, leaving the stream by replacing, new ways to pass values, a stream of another type, latent experts, two kinds of mixers that share a state, and a composed model with text |
| [Text in, text out](design/text-and-serving.md) | Done |
| [An OpenAI-compatible server](design/text-and-serving.md#the-server) | Done: Chat Completions whole and streamed, usage, log probabilities, cancellation and back-pressure, tool calls and every tool choice over several turns, models, health, refusals and the queue; Responses whole and streamed, with held responses and sealed reasoning; on a made-up model. `rheon serve`, and Codex CLI over Responses, Pi and mini-swe-agent over Chat Completions completing tool turns on Qwen4 (served by the program `rheon serve` replaced) and GLM-5.3-Flash, on one host and two; a lost peer stops the engine and health ([recorded](benchmarks/serving/agent-harnesses.md)). Text completions, whole and streamed, of a raw prompt of text or ids, with legacy log probabilities. Telemetry: a line per request with its label, times to each generated id, settings, reuse and call counts, also when cancelled or failed |
| [From a folder, text in and out](design/text-and-serving.md#the-program) | Done: the builder (`rheon::Engine`) over a family contract (`rheon::family`), with Qwen4 (with experts and dense), GLM-5 and Llama as families: GLM-5 and Qwen4 give the ready-made engines' bytes on Metal, and made-up Llama and Qwen4 folders their engines made by hand on the CPU, alone and on ranks of uneven budgets (Llama's path on Metal is built, not shown); text through it (chat, raw and ids), GLM-5's and Qwen4's conversations their authors' ids; the `rheon` program (`run`, `serve`, `migrate`, `verify`), detecting a folder's family, on Metal the same ids, guesses and link counts as the examples it replaced, every difference's mean below zero, Qwen4's prompt on one host within ±1% and the other five intervals inconclusive ([measured](benchmarks/text/rheon-against-the-examples.md)); the `reference` and `mixed` prompt sets in `bench/prompts`, and the measuring skill's scripts over `rheon`. GLM-5 decoded at 93 ms a token there against the [paletted copies' record](benchmarks/experts/paletted-two-hosts.md)'s 83.4, as that record's own build did by then; a budget control implicated memory pressure on the routing host, and it was measured again at 36 GiB ([latest numbers](#latest-numbers)). The examples are gone but `qwen4-quantize` |
| [Shared reads](design/backends.md#which-kernel) | Built and measured: dense forward products of three rows or more read each weight once for up to 8 rows, `gemv`'s bytes; Qwen4 `bf16` prompts 9 to 25% faster (16% on the 48 GB host with the final build), decode within 1% on the 48 GB host and two hosts ([measured](benchmarks/backends/shared-reads.md#through-the-engine)) |
| [GLM-5's sparse attention by parts](design/ready-made.md#reading-the-past) | Built and measured: GLM-5 on the decoder, its latent attention composed of shared parts with every recorded byte kept, and the backends' whole latent ops removed. On Metal the parts met their bar against both forms of the whole op, no case more than 5% slower and ahead on segmented decode at long histories, four sequences and Replay's long prompts ([measured](benchmarks/backends/latent-attention-by-parts.md)), with launches that keep the GPU awake 50 µs, the default since ([measured](benchmarks/backends/keep-awake-launch-length.md)); Metal's copies after a launch stay blits, kernels there were [slower](benchmarks/backends/copies-after-a-launch.md). Left: latent keys as a `Keys` choice ([families](design/families.md#where-we-lean-towards-the-first-models)) |

## Inference follow-ups

Recorded against `8b0462a` on 2026-12-12, so that a review's findings aren't lost. None is scheduled: before a first
release, a check or a protection like these waits until a failure or a measurement asks for it.

| Area | Recorded |
| ---- | ---- |
| Expert storage | [Identity](https://github.com/cylewitruk/rheon/issues/123), so that a source standing in for a failed read is shown to hold the same bytes. Measure [memory headroom](https://github.com/cylewitruk/rheon/issues/284) before comparing [ownership](https://github.com/cylewitruk/rheon/issues/162) |
| Decode | [Predict the exposed cost](https://github.com/cylewitruk/rheon/issues/125) and check it on held-out traces: a store's replay whose clock reacts predicts a rank's time per token under another store from its recording, `rheon run` marking each token; on a made-up GLM-5 on Metal, the change in time per token between two store sizes predicted within about 6% of live either way (median errors: the increase over by 5.3%, the decrease under by 5.6%) ([measured](benchmarks/experts/reacting-replay.md)). Left: device work and exchanges, fitted service times, several ranks, real traces |
| Transport | Qualify registered memory and compare polling after stalls; larger reply slots stay parked ([#156](https://github.com/cylewitruk/rheon/issues/156)) |
| Numerics and kernels | [Long contexts on real checkpoints](https://github.com/cylewitruk/rheon/issues/271) and [CUDA device tests and profiling](https://github.com/cylewitruk/rheon/issues/170) |
| Serving | [Concurrent conversations](https://github.com/cylewitruk/rheon/issues/359) through the existing queue before changing scheduling |

## Found in the reduce round

Recorded on 2026-12-13, while the reduce round and the change of families to depend on the engine were
built, so that what was seen and left isn't lost. None is scheduled. What is a defect or a small repair is an issue; what wants a
design stays here.

| Area | Found, and left |
| ---- | ---- |
| Issues | In the [issue tracker](https://github.com/cylewitruk/rheon/issues), not listed here |
| CI | Hosted runners' GPUs fail a launch under load, and tests that reach Metal are tried again there. Failures have clustered around one heavy test, which runs alone there now, as do the tests that keep the GPU awake. If they go on, running all of them one at a time would remove the load, at longer shards |
| CUDA | No routing on the device (`MoeRouted`, `PackedRoutes`). DeepSeek-V4.1 [can't run there yet](https://github.com/cylewitruk/rheon/issues/122). Nothing has run on a device |
| Tests' support | [What shared test support has left](https://github.com/cylewitruk/rheon/issues/133): products, norms, terms, experts, recurrent layers and reads by picks are tested on Metal and CUDA by tests of their own, as each claims something else of them against the CPU (MLX's bytes, flushed subnormals, a step of `exp`) |
| The builder | Four of a host's settings are Metal's alone (`host.awake`, `host.awake_launch_us`, `host.gpu_times`, `host.escaped_decoded_from`); the CPU's and CUDA's backends ignore them. Copies in `store.sources` that complete each other don't complete the experts that the model's folder describes: with the folder of a migration of some experts and a copy of the others as sources, a rank alone is refused for experts without tensors before the second is opened, and a serving rank doesn't say that it has the second's |

## Waiting for decisions

What the main speed number is, how much quality loss is acceptable, and which tasks test it
([baseline and checks](https://github.com/cylewitruk/rheon/issues/276)). Whole-model claims beyond those above wait on them.
