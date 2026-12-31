# rheon: roadmap

What comes next, in order, and why. [Status](status.md) says what runs today; the [design](design/overview.md) says how rheon is built;
each step's plan says how it is done. Numbers like (3) point to the [ideas](#ideas) at the end.

## How the order was chosen

rheon is a general engine, for models that fit in memory and models that don't. The *first* workload it is tried on is long
interactive decoding of one conversation with a very large model, with a few short concurrent sequences now and then; the first
hardware is two unequal Apple silicon hosts linked by Thunderbolt, with a model larger than both hosts' memory. That decides the
order here, and nothing in the design. So:

1. **Nothing works without it.** A real model has to run, and be measured, before anything is made faster.
2. **Waiting that a person notices** comes first: reading a long prompt, and the time per token.
3. **Safe before risky.** What keeps results within the [limits](design/numbers.md) comes before what doesn't. The rest needs a quality
   test first, and is off unless asked for.
4. **Measured before guessed.** An idea whose gain depends on a number we don't have waits for that number. Two ideas that compete
   are compared as time saved per session.

## Order

| Step | What it settles | State | Ideas |
| ---- | ---- | ---- | ---- |
| 0 | **[Numbers and speed](https://github.com/cylewitruk/rheon/issues/270):** what is right, what is tested, what is measured | In part: the native profile and checks against public code. Open work includes [real checkpoints over long contexts](https://github.com/cylewitruk/rheon/issues/271), the scoreboard and accuracy limits; [accurate results instead of identical bytes](https://github.com/cylewitruk/rheon/issues/652), of which the documents are done | 26 |
| 1 | **[Baseline and checks](https://github.com/cylewitruk/rheon/issues/276):** the reference runs, prompts and cache states everything is compared with; how time is measured | In part: the benchmark harness and its first case. Missing: recorded runs, marks, workloads. Claims about whole models and the quality test wait for the maintainer's decisions | |
| 1b | **[Composable models](https://github.com/cylewitruk/rheon/issues/300):** a model as a list of replaceable choices, with ready-made ones | In part: experts and routing as parts; shared states; composed decoders; adapters as terms on products (LoRA, [backward passes](https://github.com/cylewitruk/rheon/issues/322)). Missing: composed kernels on Metal, the rest of the slots, hooks, several versions of an expert | |
| 2 | **[Plain engine and memory](https://github.com/cylewitruk/rheon/issues/282):** token ids to prompt, choice, end and continuation, on one host; memory sized to a budget | In part: `rheon-sched-single` with saved points and checked drafts, and the [builder](design/composition.md#builder). Missing: memory budgets, [waves](https://github.com/cylewitruk/rheon/issues/286) (a step whose experts are more than the slots fails) | 21 |
| 2b | **[A second model that fits in memory](https://github.com/cylewitruk/rheon/issues/302):** a small, common, dense family (Llama) | In part: a made-up Llama on the CPU and Metal, against the authors' code; on Metal the builder's path is built, shown by no test. Missing: that path shown, a real checkpoint | |
| 3 | **[Smallest expert parallelism](design/cluster.md):** two unequal hosts, one link, explicit ownership | Built on two hosts, the small channel without copies. Left ([#156](https://github.com/cylewitruk/rheon/issues/156)): the placement from a file, failures during a step that let every rank go, and checks of the link; memory budgets are [step 2's](https://github.com/cylewitruk/rheon/issues/283) | |
| 4 | **[Turns, shared prefixes and forks](https://github.com/cylewitruk/rheon/issues/288)** | In part: checkpoints and forks in memory; one branch with saved points. Missing: named branches, forks in the engine, budgets for points | 11, 28 |
| 5 | **[One routed layer, from router to result](https://github.com/cylewitruk/rheon/issues/293)** | In part: launches, experts found on the GPU, rows in place. Missing: what [still costs time](https://github.com/cylewitruk/rheon/issues/297), and [going on before a route is known](https://github.com/cylewitruk/rheon/issues/298); [preparing the next layer while the GPU routes](https://github.com/cylewitruk/rheon/issues/296) | 22, 23, 26, 27 |
| 6 | **[Loading experts](design/experts.md):** reads, cache rules, read-ahead, more disks | In part: built and measured but for guesses of the next token's experts and experts laid out together ([#158](https://github.com/cylewitruk/rheon/issues/158)); rules are compared by loads alone. Masks are [step 13's](https://github.com/cylewitruk/rheon/issues/163). [Linux's direct reads](https://github.com/cylewitruk/rheon/issues/127) wait for a host; [escaped experts](https://github.com/cylewitruk/rheon/issues/128) for the mixed prompts | 8, 9, 10, 12, 13, 14 |
| 7 | **[Guessing ahead, one conversation](design/execution.md)** | In part: the model's own guesses for GLM-5 and Qwen4, checked in the step; GLM-5's decision on the device was [measured](../crates/rheon-arch-glm5/docs/guessing-ahead.md) and retired ([#177](https://github.com/cylewitruk/rheon/issues/177)). Left ([#159](https://github.com/cylewitruk/rheon/issues/159)): copying from the prompt | 2, 3, 4, 24, 25 |
| 8 | **[Prompt windows](https://github.com/cylewitruk/rheon/issues/299):** chunks together so a layer's experts are read once; prompt chunks computed fast, each row as if decoded alone | In part: Native Metal reads a chunk's rows together. Missing: windows across chunks, so a layer's experts are read once for several | |
| 9 | **[Helpers](https://github.com/cylewitruk/rheon/issues/160):** small batches whose members come and go | Planned: after the [agent benchmarks'](https://github.com/cylewitruk/rheon/issues/359) queueing measurements | 16, 29 |
| 10 | **[Conversations on disk](https://github.com/cylewitruk/rheon/issues/161):** a versioned format, save and restore | Parked: a conversation kept in memory comes first | 30 |
| 11 | **[More from several hosts](https://github.com/cylewitruk/rheon/issues/162):** better shares, copies of popular experts, several links, more ranks | Not started | 15, 17, 18, 19, 20 |
| 12 | **Guessing ahead in batches ([guessing together](https://github.com/cylewitruk/rheon/issues/356)), and other guessers ([#159](https://github.com/cylewitruk/rheon/issues/159))** | Not started | 1, 5, 6, 7 |
| 13 | **[What may change answers](https://github.com/cylewitruk/rheon/issues/163):** after the quality test, one at a time, off by default | Parked: which ideas may be tried isn't decided | 31, 33, 34, 35, 37 |
| 14 | **[Training](https://github.com/cylewitruk/rheon/issues/322):** adapters, one layer alone, then more | In part: backward plans, the CPU's backwards that LoRA on a Llama needs, LoRA on CPU, Metal, CUDA and Vulkan, and a trainer for LoRA on a made-up Llama on the CPU | 40 |

**Step 2b can be built beside step 3.** **Step 8 is tried right after step 3,** beside step 4 and before 6 and 7. Steps 4 and 5 can be
built side by side. Steps 6 and 7 are tried side by side, and measurements order them again. Step 12 doesn't need step 11.

Beside the order, more models and backends:

| Plan | State |
| ---- | ---- |
| [Qwen3.5 with experts](https://github.com/cylewitruk/rheon/issues/165) | Made-up on the CPU and Metal; next a family for the builder, the real 35B, and the comparison with MLX |
| [CUDA](https://github.com/cylewitruk/rheon/issues/170) | [Single-GPU tests](status.md#gpu-correctness) cover five families. Profiling and a real checkpoint remain open. |
| [Qwen3.8-Flash-Next](https://github.com/cylewitruk/rheon/issues/306) | Planned. Its layers are Qwen4's, which are built; its checkpoint is not read yet |
| [Qwen4](https://github.com/cylewitruk/rheon/issues/313) | Runs its real checkpoint; next tiled products and a comparison with llama.cpp |
| [DeepSeek-V4.1](https://github.com/cylewitruk/rheon/issues/338) | Runs its real checkpoint by token ids on one host, its speed on that host measured through its test, and a cut of it as the authors' code does; next its chat format and serving, then its reads and speed through `rheon` |
| [Text in, text out](design/text-and-serving.md) | Done: tokenizers, chat formats, reading replies, choosing tokens, stopping |
| [An OpenAI-compatible server](design/text-and-serving.md#the-server) | Done: Chat Completions, Responses, text completions, Models and every function-tool choice, and `rheon serve` with agent harnesses on Qwen4 and GLM-5.3-Flash; telemetry to each generated token. What it left is under [remaining work](#remaining-work-by-area) |
| [From a folder, text in and out](design/text-and-serving.md#the-program) | Done: the builder, from a model folder, over a family contract; text prompts and replies by default; one program, `rheon`, in place of the model-specific examples, which are gone |
| [Agent benchmarks](https://github.com/cylewitruk/rheon/issues/316) | Planned: public agent benchmarks and trace replay |
| [Composable KV caches](https://github.com/cylewitruk/rheon/issues/346) | Planned. Page resident state for growth and rewinds. Decide on NVMe backing from read traces and landing costs |
| [Loaded picks first](https://github.com/cylewitruk/rheon/issues/167) | Parked: an experiment, off by default, its estimate to be made again on top of paletted copies |

The [inference follow-ups](status.md#inference-follow-ups) include [checkpoint identity](https://github.com/cylewitruk/rheon/issues/123),
which would show that a source standing in for a failed read holds the same bytes, and [decode cost
prediction](https://github.com/cylewitruk/rheon/issues/125) for placement.

## Remaining work by area

The numerical checks belong to [step 0](https://github.com/cylewitruk/rheon/issues/270).
The other items await plans except where noted.

| Area | Work |
| ---- | ---- |
| Engine | Plans reused per shape; observability and captures ([step 1](https://github.com/cylewitruk/rheon/issues/276)); Python bindings; a dynamic-dispatch adapter; an observer as a step of the builder; how a family's experts are routed and run as one, where each family's code fixes it today (a choice, but it changes a loader's bounds); quantizing in `rheon migrate`, for every family, in place of `qwen4-quantize` |
| Numbers | All in step 0: how far backends differ, and a versioned arithmetic contract; qualifying Native at real sizes, on compressed weights and over long runs; comparing picked blocks directly with the authors' code |
| Backends | Kernels compiled ahead of time (`.metallib`, PTX); waits on the device; a fused shared expert; byte fixtures on other GPU generations; `f16` scales; Replay's prompt-chunk recipes |
| Experts | More cache rules and predictors; hints from the routing rank to every rank (it alone sees every row of a step, so it would guess once for each route and send each serving rank its own experts with the next request; today each rank guesses from the rows it gets); mapped files against direct reads, measured; a locked slot pool; GGUF and NVFP4 formats |
| Several hosts | (Placement and routes chosen over a [cluster](design/cluster.md#hosts-and-networks) are [#484](https://github.com/cylewitruk/rheon/issues/484); placement read from a file and a group-wide failure domain are in [#156](https://github.com/cylewitruk/rheon/issues/156), placement from measured rates in [#162](https://github.com/cylewitruk/rheon/issues/162).) Data, pipeline and tensor parallelism (the last over [`Group`](design/cluster.md), with large dense products first: an exchange of an 8 KiB request and a 36 KiB reply between two Apple hosts takes 14.5 µs [without copies](benchmarks/two-hosts/an-exchange.md#messages-alone), and reading one of GLM-5.3-Flash's experts in 4 bits should take some 30 µs, an estimate from an Apple M4 Max's memory bandwidth, of which a second host could save half); gathers that land where a device reads them, as `Lands` does for replies; a rank that routes and serves; a TCP transport; a remote expert tier |
| Text | Tests of each family's call headers against its authors' encoding of a call (the same ids whatever arguments follow; names with digits, dots, underscores and dashes; a name that begins a longer one), and of every tool choice through each family's own format, whole and streamed: today only a made-up format's are tested. Constrained decoding (grammars, JSON schemas), which strict tools, JSON formats and limits on calls written as plain text wait for. Guessing tokens ahead with sampled, penalized or limited picks. Choosing on the device measured on GLM-5.3-Flash, whose preset leaves it off, and for picks under a limit. A reader for checkpoints that have only SentencePiece, with the first such family; the formats held against in [the design](design/text-and-serving.md#held-against-unlike-formats) |
| Images and audio | A request's content parts are an open set, and `Encoded` can grow the spans of a prompt where embeddings go; the engine's read, which takes ids only, has to take them. Two images can sit behind the same placeholder ids, so from then on a saved point matches a prompt only up to the first input whose identity differs, not by ids alone |
| Serving | Anthropic's Messages, in a plan of its own; until then Claude Code can be tried through LiteLLM's route to Chat Completions, tested before it is claimed. Defaults for the queue's bound, the send budget (both off) and the responses held (256), chosen from [measurements](https://github.com/cylewitruk/rheon/issues/359). Whether saving a point at each reply's end (`Engine::mark`) pays, apart from the one at the generation prefix. |
| The program | Models with experts on Linux, and a Windows build, each naming its family, command and check; a backend picked at run time (one a platform today); its backends listed once, each with the models offered on it, before it offers one that lacks some model's ops, as CUDA does Qwen4's ([crates](design/crates.md#crate-layout)); several conversations, or a prompt set, in one run (scripts loop over files today) |
| Measuring | More cases for [the harness](design/numbers.md#the-harness), which times parts on one host with made-up inputs: experts of 2 to 256 rows, of other bits and of mixed storage; a router, attention before the experts, and a chain of layers with both (measured once, by a program outside it); a long prompt; two hosts; whole workloads. Recorded picks and real weights as inputs; gaps between samples as a real run has them. A whole model's time a token after 4,000, 32,000 and 128,000 rows, and what moving the rows of a full memory costs: only one layer's was [measured](benchmarks/backends/rows-in-place.md). Beside it, counted on Metal: the launches, bytes and buffers that put a history together don't depend on its length where rows meet the backend's alignment, read as one prompt or token by token, moves apart. [Shared reads](benchmarks/backends/shared-reads.md) as kept, from three rows, through the engine: prompts and decode on a 64 GB host and prompts on two, the mixed prompts, and a dense model from a checkpoint, with the time to the first token cold and the rows each expert serves per prompt chunk. Against the build before, they stay if on every workload the upper bound of the difference's 95% interval is at most 1% of the control's time, beyond the drift between the control's runs, and prompts gain; an interval that crosses 1% is run again; one wholly above it is a regression, and then they stay only where they gain, by shape, with a workload held out to confirm it. Their byte test has 1 to 17, 24 and 33 rows, not yet those between |
| Toolchain | A minimum Rust version policy |

Open risks: the effort of Metal kernels for every attention kind, and testing on few kinds of hardware.

**Not rheon's:** trimming context (32) is the client's choice of what to send.

## Why these places

- **Two hosts early (3).** The routed experts of the first target are about 160 GiB, more than either host holds. One host is the
  control that shows the engine is right. It runs if its working set fits; what people will use is two.
- **A conversation that stays in memory (2) comes before one that is saved (10).** Most turns continue the last one. How much saving
  to disk is worth is prompts not read again per session, times what each costs, measured against tokens per session.
- **The routed layer (5) before loading (6).** In the reference prototype's profile, each host's call for experts took about 2 ms,
  overlapping with the other's, for 0.15 ms of weight traffic when nothing had to be loaded. Sending to the peer later made one
  configuration 15% slower, though it shortened local work. So the whole layer is designed at once, and judged by its last branch.
- **Guessing (7) beside loading (6), not after it.** In one profile a step went from 329 ms for one row to 722 ms for about three, so
  guessing needs more than 2.19 committed tokens a step to win. A trial decides, and it counts drafting, rejection and replay.
- **Prediction (9)** has no bound yet for guessing the next token's experts. For the *next layer's*, perfect and timely guesses would
  have saved at most about 17% of decode, on one masked trace; so prediction is pluggable, not foundational.
- **Prompt windows (8) early.** If every chunk used every expert, a cold prompt of 100,000 tokens would read them all 49 times, and 7
  times in windows of 8 chunks. How many experts chunks really share is measured first.
- **Overlapping prompts (in 8)** took 12.7% off a long prompt in the prototype, without changing its answer. Its hosts both computed
  all experts of a prompt, so this is measured again on rheon's split.
- **Splitting sequences over hosts (15)** paid off at 8 to 16 conversations at once, which isn't the main use.

## Ideas

| Ideas | State |
| ---- | ---- |
| 10 rules of what to keep; 21 no interpreter between steps; 22 experts found on the GPU; 23 fewer stops | Built |
| 26 fused kernels; 28 conversations kept in memory; 40 training | In part |
| 13 disk straight to the GPU (Metal's loading queue) | Tried, dropped: scattered reads were slower |
| 2 longer guesses, 4 adaptive guesses | Open: [#159](https://github.com/cylewitruk/rheon/issues/159) |
| 1 batched guesses; 3 copying from the prompt; 5 trees, 6 a trained guesser, 7 a draft model | Batched guesses planned (12); the rest parked: [#159](https://github.com/cylewitruk/rheon/issues/159) |
| 8 read-ahead for prompts (built: a prompt reads ahead the nearest later layer with a router); 9 a trained predictor; 12 more disks (built: two copies); 14 experts laid out together | Open: [#158](https://github.com/cylewitruk/rheon/issues/158) |
| 11 short follow-ups | Planned (4) |
| 17 copies; 18 moving work; 20 several links | Open: [#162](https://github.com/cylewitruk/rheon/issues/162) |
| 15 splitting sequences; 19 reading and writing apart | Parked: [#162](https://github.com/cylewitruk/rheon/issues/162) |
| 16 reading while writing | Planned (9) |
| 24 rows together in attention; 25 wider exact windows; 27 recorded commands | Planned (5, 8); rows together in attention [#159](https://github.com/cylewitruk/rheon/issues/159) |
| 29 reading while a tool runs; 30 conversations on disk | 29 planned (9); 30 parked: [#161](https://github.com/cylewitruk/rheon/issues/161) |
| 31 a lossy cache format; 33 deeper pruning; 34 per layer; 35 mixed bits; 37 fewer experts per token | Parked: [#163](https://github.com/cylewitruk/rheon/issues/163) |
| 36 merging similar experts; 39 skipping layers | Research ([#163](https://github.com/cylewitruk/rheon/issues/163)) |
| 38 preferring a loaded expert when routing | Not built: answers would depend on timing; a fixed set chosen beforehand is parked in [#163](https://github.com/cylewitruk/rheon/issues/163) |
| 32 trimming context | Not rheon's |
