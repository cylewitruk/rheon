# From the trial into rheon

The trial program (`examples/glm5-flash`) runs the first target on two hosts at about 110 ms a token, with guessing ahead, experts
guessed from routers, reads from two disks, and the same text in every run ([status](../status.md)). It does that with its own code
around rheon's crates: its own step loop, its own two-host split, its own guesser of experts, its own marks. This plan moves what it
proved into rheon, says where each part goes and how the parts meet, and in what order. At the end the example is a short program
that builds an engine and runs it, and the trial's own code is gone.

It cuts across steps [2](02-plain-engine.md), [3](03-expert-parallel.md), [4](04-turns-and-prefixes.md), [6](06-loading-experts.md)
and [7](07-guessing-ahead.md). Their plans keep the details; this one is the map.

## What the trial proved, and where it goes

| The trial | What it does | Goes to |
| ---- | ---- | ---- |
| `main.rs`: `run`, `step` | Reads a prompt in chunks, only the last one scored; then decodes, a token a step, holding the picked token between steps | `rheon-sched-single`: the plain engine's `prefill` and `decode` ([plan 2](02-plain-engine.md)). Its meaning, not the trial's shortcuts: `decode` returns the new picks and holds the last one, where the trial emits the token it held |
| `main.rs`: `run_step` | Makes a step's plan, lets passes rewrite it, binds the tokens, stages the sequence, encodes in segments at the architecture's cuts, submits, and finishes with the rows kept | The step driver below the engine, in `rheon-sched-single` |
| `main.rs`: `own_guesses` | A step of the held token and the model's own guess; keeps both if the model picks the guess; the host decides at a cut after the head (also when the GPU picks), or the GPU decides | The driver's checks of drafts, given or the model's own ([plan 2](02-plain-engine.md)), with `spec-mtp` as the guesser ([plan 7](07-guessing-ahead.md)). The blocks and kernels are in rheon already. Recording and replaying drafts go to `rheon-bench` |
| `Sequence`, `checkpoint`, `restore` | Used to run the last tokens again; checkpoints also replay a part of a check | Branches and saved points ([plan 4](04-turns-and-prefixes.md)): a conversation kept between requests, the longest saved point reused, looked up off the step's critical path |
| `two.rs`: `Split::rewrite` | Turns each layer's experts into `Dispatch`, `Exchange`, the shared expert, `MoeLocal` and `Combine`: blocks of rheon's IR | `rheon-parallel-expert`, a plan pass, as the design says |
| `two.rs`: `Split::lower`, `exchange`, `land`, `combine` | Splits the picks by owner; sends the serving rank its rows and its picks; replies land in registered memory that `Combine` reads in place; a thread claims replies and resolves completions; `Combine`'s batch waits for the reply (the queue commits it once the reply is in) | `rheon-parallel-expert`'s lowering. Replies are kept per step and exchange; the trial's maps by layer assume one step at a time |
| `two.rs`: `pack`, `unpack`, `MANY` and other limits | The request's format: layer, arithmetic, rows, picks, the rows' values; fragments of one route | `rheon-parallel-expert`, with ownership |
| `two.rs`: `Channels`, the arena | Two links, chosen by size; requests read where they land; replies sent from where the GPU wrote them; slots and headers; tickets | `rheon-transport` (the trait: channels, tickets, leases of registered buffers) and `rheon-transport-jaccl` (registered memory, zero copies) |
| `two.rs`: `help` | The serving rank: takes a request, loads its experts, runs them, replies; guesses its own next experts from the rows it is sent | A serving rank in `rheon-parallel-expert`. It shares the expert executor (catalog, store, arithmetic, guesser) with the routing rank, built for its role: no other layers, no conversation, no stand-in model |
| `two.rs`: `tell_own`, `Nobody` | What a host's disk holds, told at the start; the routing rank's model has no store of its own | A disk's contents say what a rank *can* serve; the placement in `rheon-topology` says what it *does* (the serving rank holds every expert and serves its share). The pass gives each rank its store |
| `ahead.rs`: `Ahead` | Runs the next layers' routers on the host, on what this layer's router saw, for each row of a step; takes guesses in turns; asks for the host's own as guesses, and holds them until the layer runs; for a step of many rows (128 or more), all of the next layer's own; never for the extra layer | `rheon-predict`: router lookahead, on both kinds of rank |
| `read.rs`: `Filled` | A catalog for a checkpoint that holds only some experts, with others standing in for sizes, found by GLM-5's tensor names | `rheon-experts`: catalogs of partial checkpoints; the architecture resolves names. Each expert keeps its own layout, from the checkpoint's headers or from the rank that owns it, never borrowed from another expert (the trial's stand-ins work only because this checkpoint lays them all out alike, and fail where a rank owns none in a layer) |
| `rheon-experts-ssd`, the store's pieces and rules | Reads past the system's cache, in pieces, from several disks; the faster-forgetting rule | Built. What is left is settings |
| `clock.rs`, `noted.rs` | Per layer: picks known, own experts asked for, loaded, request sent, reply in; GPU runs and gaps between them | `rheon-observe`: marks as hooks, nothing when off |
| The trial's flags | Today's best settings, all of them: the Native profile, the extra layer on, the GPU picking; pieces of 512 KB, a copy on the serving rank's second disk, 12 readers, every slot kept ready, freed memory kept (1 GiB); the faster-forgetting rule at 8, 32 and 0.2; guesses for the next two layers of 8 and 6 experts from every row; 40 and 33 GiB of slots; the small link's slots of 5 and 31 frames, the large one's of 33; the GPU kept awake | A ready-made setting for the first target, as data, recorded with its checkpoint, prompt, chunk size and how many rounds warm up |

## What isn't lifted

| | Why |
| ---- | ---- |
| Replaying, recording and forcing guesses and answers; running the last tokens again | Tools for measuring. If needed again, they belong in `rheon-bench`, not the engine |
| A segment per stage when timed | An option of `rheon-observe` |
| The reader benchmark | `rheon-bench` |
| Copies of requests and replies through the host | Kept: for links without registered memory (`rheon-transport-inproc`, TCP), and on the registered link when a message or a free part doesn't fit. In the best run, of 3,222 exchanges (3,180 while decoding, 42 in the prompt), 2,259 requests were read where they landed, but only 342 replies were sent from registered memory and landed in the arena |
| Whole tensors as the default piece, 256 KB pieces, wider guesses of experts | Measured slower; settings remain, defaults don't |

The GPU deciding a check stays an option, off by default, as it is in rheon now.

## Where the parts meet

These are the design decisions; each goes into its plan when its step starts.

**The engine and the passes.** A plan pass is given to the builder, like a backend: `.with_parallel(Experts::split(placement,
transport))`. The engine runs the passes on each plan it makes (`rheon-plan`'s `Pass`), then lowers with the architecture's lowerer and
the passes' (typed, as in the trial's `(Arch, Split, Picker)`). Cuts are found on the **rewritten** plan. Nothing in the driver knows
about hosts.

**Waits and landings.** A lowerer can make the batch wait on a completion (`Combine`'s batch waits for its reply), but it can't
stop and decide on the host. Host landings belong to the driver: each landing comes with the code that runs there and the values it
needs. The architecture says where its cuts are (`Glm5::cuts`); the driver adds its own. Where the host decides what a check keeps,
including when the GPU picks, the driver lands after the head, reads the picks, decides, and binds the next tokens. Only when the GPU
decides is there no landing.

**Guessing experts.** What is needed now and what is guessed stay apart: a step asks the store for what it needs first, and only then
tells the guesser what it saw, as an owned observation. The architecture says which later routes can be guessed from an earlier one,
and offers a scorer for each with what it reads (GLM-5: a sigmoid with a bias, on the router's input). A model whose routes can't be
guessed that way offers none. Nothing is read to the host for a route the GPU keeps, unless a guesser wants it.

The **routing rank guesses for everyone**, once per route, as only it sees every row: a serving rank gets only the rows its picks need,
in fragments, some twice and some not at all. It asks its own store for its own guesses, and sends each serving rank hints for that
rank's experts, with its next request or as a message of their own. A serving rank asks its store for its hints as guesses. Leases of
guesses are held until the layer runs. (The trial's serving rank guessed from the rows it was sent; this is measured against it.)

**Guessing tokens and guessing experts in one step.** A check has two rows. The expert guesser sees every row (the trial's best); the
extra layer is a layer of the catalog like the others, owned the same way, and not guessed for. A step of many rows guesses all of the
next layer's own experts.

**Ranks.** A routing rank runs the engine. A serving rank shares the expert executor with it (catalog, store, arithmetic, guesser),
built for that role: no other layers, no conversation. The placement says which experts a rank serves; the hello at the start checks
that both sides have the same model and settings, and agree on who has what. The request's format and ownership live in
`rheon-parallel-expert`; channels, tickets and leases of registered buffers in `rheon-transport`.

**Marks.** The marks the trial reads are hooks in the driver, the pass and the store, gathered by `rheon-observe`. Off, they cost a
branch. A load's marks are taken where they happen: demand issued, last piece read, lease ready, reply in; not by a thread that waits
for leases, as the trial's do.

## Order

Each step updates its own plan, then is built, then is run against the reference on the same settings.

| | Step | Done when |
| ---- | ---- | ---- |
| 0 | The reference: the trial's best run captured with all its settings (`--zero-copy yes` and its fallback counts too), its marks and its tokens, normal runs apart from runs with a segment per stage. Also the controls the later steps compare with: one host's tokens, and two hosts' tokens and times with both guessers off | Each repeats: the same tokens, and times within the usual spread |
| 1 | The plain engine and its driver, with conversations kept, saved points reused, and given drafts checked ([2](02-plain-engine.md), [4](04-turns-and-prefixes.md)). Single host, experts loaded when asked for. The marks' hooks from the start | As [plan 2](02-plain-engine.md#done-when) says: the reference's single-host tokens, and follow-ups, retries and given drafts that read only what they add |
| 2 | The split on the CPU: `rheon-parallel-expert` with ranks in one process (`rheon-transport-inproc`), replies copied | Every rank count and placement gives the single rank's tokens |
| 3 | Two hosts: `rheon-transport-jaccl`, registered memory, zero copies, a serving rank ([3](03-expert-parallel.md)) | The control's tokens and about its time a token: two hosts, both guessers off |
| 4 | The model's own guesses in the driver ([7](07-guessing-ahead.md)), and `rheon-predict`, each switched on and off by itself | Each on and off in the new engine, on one host and on two; both on: the reference's tokens and share of right guesses, at about its time a token |
| 5 | The first target's ready-made setting; the trial removed | The example is a short program; the numbers in [status](../status.md) come from the engine |

**Step 0, recorded.** The trial on the first target, 128 tokens after a prompt of 283, the serving rank's file cache flushed
before each run, normal runs. The same 128 tokens in all of them:

| Run | Settings | ms a token |
| ---- | ---- | ---- |
| One host | The serving rank's host alone, every expert from its disks (two), 30 GiB of slots, no guessing | 311.7 |
| Two hosts, the control | No guessed tokens, no guessed experts; pieces of 512 KB, the serving rank's second disk, small link 5 and 9 frames | 147.4, 148.6 |
| Two hosts, the best | The control's, with the extra layer, the GPU picking, guesses of 8 and 6 experts for the next two layers from every row | 110.5, 112.3 |

In the best runs, 2,259 of 3,222 requests were read where they landed, and 342 replies sent and landed without a copy: a reply slot of
9 frames holds the replies of up to 4 picks, and a check of two rows has more. With reply slots of 31 frames (33 don't fit the link:
32 receive slots times their frames may be at most 1,023), all requests and all replies but one went without a copy, at the same
time a token: 111.5 and 111.0 ms against 112.1 and 110.3, in turn and reversed. The copies cost microseconds next to waits for disks;
31 frames is kept, as it copies less.

Then, on the engine: an agent's session as it really runs (a long start, turns that add tool output), to see what a turn costs. That
decides what comes next: [prompt windows](08-prompt-windows.md) and short follow-ups, or more disks and better rules for the routing
rank.

**Step 1, built.** `rheon-sched-single` holds the engine; `rheon-core` has `Drive` (end tokens, scores, cuts and landings) and
`ReadBack`; GLM-5 implements `Drive`. On the CPU, against steps by hand: decoding, prompts in chunks, picks on the device and on the
host, the same prompt again, a follow-up with a tool's output, a changed held token, a given draft partly right, an end token and a
tool after it, and points dropped least recently used. On the real model, the serving rank's host alone: the reference prompt through
the engine gives the reference's 128 tokens, at 311.5 ms a token against the trial's 311.7.

**Step 2, built.** `rheon-transport`, `rheon-transport-inproc` and `rheon-parallel-expert` ([plan 3](03-expert-parallel.md#as-built-first-in-one-process-plan-23-step-2)).
On the CPU with ranks in one process: 2, 3 and 4 ranks and every kind of placement give the single rank's tokens, through prompts in
chunks and a follow-up; late replies are waited for, and a failed reply fails the read, which goes on once retried.

**Step 3, part one, built.** `rheon-transport-jaccl` on jaccl-rs 0.3.0, with a copy each way
([plan 3](03-expert-parallel.md#on-two-hosts-plan-23-step-3)). On both hosts with the control's settings: the control's 128 tokens in
every run, at 145.1 and 146.8 ms a token against the trial's 141.3 and 144.7 on the same evening.

**Step 3, part two, built:** the small channel without copies, as the trial does it but for two things: the serving rank's replies
stay copied until jaccl-rs says how a GPU may borrow registered memory, and replies of two small slots go copied on the large
channel, where the trial copied them out of the small one's slots ([plan
3](03-expert-parallel.md#measured-the-split-without-copies-on-two-hosts)). On both hosts, the same tokens at 106.7 to 108.7 ms a
token against 107.5 to 109.4 copied; every exchange that fits a slot lands. With it, the trial's parts are all in rheon.

**Step 4, the design.** Two parts, each switched on by itself.

*The model's own guesses, in the engine.* A model whose plans make a guess of the token after a step's last says so through `Drive`:

| `Drive` | What it says | GLM-5 |
| ---- | ---- | ---- |
| `draft(plan, picked)` | Where the host decides what a step keeps (a stage after the head, cut there), the value the decided tokens are bound to, and the guess's value | The extra layer's `DraftInput`, its tokens after, and the second `Best` (or `Head`) |
| `after(state, tokens, kept, next)` | The tokens that value takes: known before a prompt chunk, decided in a check or a decode | `State::successors` |

The engine then decides *in* the step: at the cut it reads the picks, keeps the rows the model agrees with, binds the tokens after
them, and the step goes on to the extra layer, whose guess the engine holds. Each round of `decode` checks the held token and the
guess; a right guess gives two picks, the first returned and the second held as `Ready`, so `decode` still returns one token a
call and `Held` keeps its meaning. `check` (given drafts) takes the same path, so a round that can't be published is replayed as
now. A guess that is an end token ends the reply as a given draft does. The GPU deciding a check stays off, as in the trial's best.

*Guessed experts: `rheon-predict`.* `Lookahead` runs later layers' routers on the host, on the rows an earlier layer's router saw: for
the next layers, as many experts as `far` says (8, then 6), from every row in turns; only the experts a rank runs (its placement);
asked of its store as guesses, and held until their layer asks for its own. A step of many rows (128 or more) asks for all of the next
layer's own instead. Never for the extra layer. It runs on a thread of its own and takes an owned copy of the rows. The scorer is
the architecture's: GLM-5 gives each layer's router weights and bias (a sigmoid plus the bias), read once; rheon-predict doesn't
depend on GLM-5. `Guesses` in `rheon-core` is what a lowering tells a guesser (`asked`, `saw`, `all`); `()` tells nothing.

Where it is told: `rheon-parallel-expert`'s `MoeLocal` (after the rank's own experts are asked for, as the trial's routing rank) and
`serve` (on the rows a request carries, as the trial's serving rank). The pass and `serve` take a guesser as a type parameter, `()`
by default. That the rank that routes guesses for everyone and sends hints, as the design says further up, comes after this: it is
measured against the trial's way, which this keeps first.

*Not in this step:* recording and replaying guesses (`rheon-bench`), marks beyond `Marks` (`rheon-observe`), and guessing experts on
one host without the pass (the trial didn't either).

*Done when*, as the table says: each on and off, on one host and on two; both on, the reference's 128 tokens and share of right
guesses, at about its 110.5 and 112.3 ms a token.

**Step 4, built.** The engine (`rheon-sched-single`) checks the model's own guess each round and decides in the step: at the cut
after the head it reads the picks, keeps what the model agrees with (one decision for given drafts and its own, end tokens
included), binds the tokens after them, and the extra layer guesses on. A right guess gives two picks; the second is held as `Ready`.
A point remembers its guess and whether the model's state pairs its held pick; such a point is gone on from only by tokens that go on
with that pick, else from where its round began. A guess of scores that aren't numbers is no guess. `Drive` has `draft`
(`Draft::Known` before a prompt chunk, `Draft::Decided` at a cut), `known_after` and `decided_after`. `rheon-predict`'s `Lookahead`
guesses experts with GLM-5's routers on the host (`routers`), told by `Guesses` (`rheon-core`) from `rheon-parallel-expert`'s
`MoeLocal` and `serve_with`; on `Error::Pinned` the guesses are let go and the request tried again. A hello (`tell`, `hear`) gives
the serving rank the placement. Reviewed in design and code by two reviewers; 605 tests.

On both hosts with the reference's settings, in turn, every run with the reference's 128 tokens:

| Run | ms a token | Guesses right | Rounds |
| ---- | ---- | ---- | ---- |
| The engine, both guessers | 109.8 | 54 of 73 | 74 |
| The trial's best | 110.0 | 54 of 73 | 74 |
| The engine, its own guesses only | 128.8 | 54 of 73 | 74 |
| The engine, guessed experts only | 119.6 | | 127 |
| The trial's best | 110.5 | 54 of 73 | 74 |
| The engine, both guessers | 110.0 | 54 of 73 | 74 |

The routing rank guessed 28,886 experts a run, 9,308 of them not yet loaded; the serving rank 24,949, 7,815 of them. Left:
guessing for everyone from the rank that routes, with hints; the guesses on one host without the pass; the GPU deciding.

**Step 5, the design.** What the trial program still does around the engine moves into rheon, and the example becomes a short
program over it. In two parts; reviewed by two reviewers.

*Part a: the assembly, the settings and the short program.*

| Piece | Where | What |
| ---- | ---- | ---- |
| The assembly | `rheon`, module `ready` (feature `ready`) | Generic over the architecture, the backend, the store and the links: `routing` (the engine with `ExpertParallel` over a map of links, the hello, the guessers), `serving` (the serving rank's loop with its guesser), `alone` (one host). Each returns a session that keeps what has to live as long (the awake guard, the marks, the counts) and stops and closes the links in order, the engine's outcome first |
| The first target | `rheon`, module `ready::glm5_flash` (feature `ready-glm5`) | A thin instance: GLM-5's model with its extra layer, its routers as gates, Metal, `Disks` and `OnDemand` with the faster-forgetting rule, the jaccl link. The caller opens the checkpoint and gives it as a `TensorSource`: mapping it is a promise that only the caller can make |
| Settings | `ready::glm5_flash::Settings`, read by `rheon-settings` | A section for each part, read by that part's own struct: `model` (profile, the extra layer), `engine` (chunk, picks on the device), `store` (pieces, readers, every slot ready, freed memory kept, the rule), `guesses` (how many experts for how many layers ahead, every row, how many rows make a prompt, late guesses kept), `link` (the large link's frames, the small one's), `host` (awake). The reference's tuning is built in as the first layer; each host's file adds its folder, its copies on other disks and its GiB of slots; the caller's changes come last. Both roles read the whole struct, so unread names are real ones. The small link's 5 and 9 frames are step 4's, against which part a is checked |
| The example | `examples/glm5-flash` (tracked from now on) | Reads `--settings`, `--role lead\|helper\|alone`, `--model`, `--tokens`, `--new` and changes; reads, decodes, prints: the tokens, the prompt's rows read and reused and its time, the rounds, the guesses checked and right, both ranks' marks and guesses of experts, the settings as read, and the time a token as step 4 counts it (after eight rounds that compute, over the tokens they made) |

Part a keeps one piece of the trial, in the example and not in rheon: the stand-ins for the experts that the routing rank's
folder lacks, which give the catalog their sizes. Part b removes it.

*Part b: the routing rank's catalog from the serving rank.* The routing rank's folder lacks the serving rank's experts. The routing
rank lists what it lacks from its shards' headers and the names the architecture expects (the extra layer's too), and sends that with
a fingerprint of the config, the quantization and the shared settings; the serving rank replies with those experts' layouts, as each
layer's distinct ones and an index per expert, framed with their length. The catalog is built from its own records and those layouts,
through a path that reads descriptors only (`QuantFormat`, `ExpertCatalog`), so no expert's layout is borrowed from another's. Then
the disks, the store, and the placement by what the disks hold, told in the hello as now. An expert that neither rank holds, or a
layout that disagrees with the config, fails the start at both ends, named.

*Part b, in today's code.* Layouts aren't sent as such: a layout is what the format makes of a matrix's tensors' descriptors, so the
serving rank sends descriptors and the routing rank's format makes the layouts, as it does from its own files.

- **Names.** The architecture says which matrices each layer's experts have, and which layers a checkpoint may lack (those that
  guess further ahead): `rheon_arch_glm5::expert_names`, as `LayerNames`, which its `catalog` uses as well.
- **What the routing rank lacks.** An expert none of whose matrices the format can read from the routing rank's own tensors. One
  that has some but not all fails the start, named, as `Disks` would.
- **The hello, in order** (`rheon-parallel-expert`, by tag; a message out of order fails the start; each wait bounded):
  1. *Agree.* The routing rank sends what both must share, as JSON: the model's settings (`config.json`), its quantization and the
     `model` section (the rounding profile, the extra layer). Not the engine's settings (the routing rank's alone), the guesses'
     (each rank's), the store or the host. The serving rank compares them as it reads them (the settings parsed, so formatting
     doesn't count) and fails the request naming the first part that differs; the routing rank fails with that reason. It
     establishes the same model and arithmetic, not the same weights. Links of other sizes don't connect at all.
  2. *Ask*, a layer at a time: the layer and the experts the routing rank lacks. The serving rank answers from its catalog and its
     tensors: for each expert, each matrix's stored name (which a format's per-matrix settings go by) and each tensor's full name and
     descriptor, as the format names them. Its reply is the answer's length; the routing rank then fetches the answer in pieces that
     fit any slot. A layer the serving rank's catalog lacks is answered as such: fine for a layer a checkpoint may lack, a named
     failure for one it must have. An expert of a layer it has but can't describe fails the request, named.
  3. *The placement.* The serving rank acknowledges it only once it is ready to serve: its guesser made, and its disks holding every
     expert the placement gives it, else it fails the request naming the first it lacks.
  Once connected, a failure on either side before the placement is acknowledged stops the link, so the other side returns too.
- **The routing rank's catalog.** Its own tensors, then the described ones (`Described`, in `rheon-core`: tensors known by their
  descriptors and their matrices' stored names, whose bytes read as zeros, for building catalogs, which read no values), as
  `Layered`; the architecture's `catalog` over that, unchanged. The model is loaded from the routing rank's own tensors only. Then
  `Disks` (which serve only experts whose files the routing rank has), the store, the placement by what the disks hold, and the
  engine.
- **The serving rank** builds its whole host from its own folder first, as now, then answers. Its folder is whole: a serving rank
  that lacks experts fails before it connects, for every architecture. Learning those from the routing rank is the same step the
  other way, not taken.
- **Removed:** `examples/glm5-flash/src/standing.rs`.
- **Tests.** Over emulated links: agreeing and not; asks answered, a reply longer than a piece fetched whole; a layer the serving
  rank lacks, optional and required; an expert neither holds, and a placement the serving rank can't serve, failing at both ends; a
  failure on the routing rank after an ask returning at both ends. Catalogs from descriptors equal the whole folder's: a made-up
  GLM-5's whose routing rank lacks some experts, all of one layer's among them; stacked experts with a per-matrix quantization
  override. That GLM-5 split over ranks gives one host's tokens. On two hosts: the short program's tokens and time as part a's.

*Removed* (part a): the trial's own step loop, split, guesser of experts, marks, its queue that notes batches, the reader benchmark,
recording and replaying guesses, and given answers. Its last build and source are kept outside the repository, for comparing.

*Done when:* the short program gives step 4's tokens, right guesses and time on two hosts with both guessers, beside the trial's
last build the same evening, and the reference's tokens on one host; [status](../status.md)'s numbers come from it.

**Step 5, part a, built.** `rheon::ready`: `routing` (the pass and the engine first, then the hello; every link stopped if it
fails), `Routing::finish` (stop, every link closed, errors in the order run, stop, close), `serving`. `rheon::ready::glm5_flash`
(macOS): `Settings` in sections, the reference's tuning built in (`crates/rheon/ready/glm5-flash.toml`), a host's file and changes
after it; `lead`, `helper` and `alone` build the whole host before they connect. The example is a short program over it (about 250
lines against the trial's 3,376), a member of the workspace; only the stand-ins for the routing rank's missing experts are left of
the trial, for part b. Reviewed by two reviewers in design and code. `Placement::by_rule` counts experts as `usize`; the jaccl
link checks every slot's size before it opens a channel.

On both hosts with the reference's settings, in turn with the trial's last build, every run with the reference's 128 tokens:

| Run | ms a token | Guesses right | Rounds |
| ---- | ---- | ---- | ---- |
| The short program | 109.5 | 54 of 73 | 74 |
| The trial | 111.4 | 54 of 73 | 74 |
| The short program | 112.4 | 54 of 73 | 74 |
| The trial | 109.7 | 54 of 73 | 74 |
| The short program, the serving rank's host alone | 311.9 | | 127 |

**Step 5, part b, built.** As designed above. In `rheon-parallel-expert`: `agree`, `ask` (an answer's length, then pieces of 16
KiB), `described` (what the routing rank lacks, asked a layer at a time), `tell`, and `hear` with `Answers` (`FromCatalog` answers
from a catalog); messages out of order fail. In `rheon-core`: `LayerNames` and `Described`. `rheon_arch_glm5::expert_names`, and
Qwen's (`expert_names_of`, `rheon_arch_qwen4::expert_names`), which their catalogs use. `rheon::ready`: `serving` acknowledges the
placement once the serving rank is ready (`metal::agreement` and `metal::check` for what both share); both ready-made engines'
routing ranks connect first, agree, learn what their folders lack, and if anything fails before routing stop the link and close it
once nothing holds it (`ready::give_up`, with `Routing::finish`'s bounded wait); their serving ranks check that their disks hold
every expert the placement gives them, by the placement's keys (`Placement::keys_of`, `metal::holds`), so also those of layers only
the routing rank has. Qwen4 describes and catalogs experts as its store reads them (the quantized folder alone, if there is one,
with only the checkpoint's embedding behind), and its hosts agree on the activations' type as each resolves it. The example program
has no stand-ins any more. Tests: the hello over in-process links (agreeing and not, an answer of several pieces, layers the serving
rank lacks, optional and not, an expert neither has, a placement the serving rank can't serve, a placement before agreeing, a fetch
before an ask or past an answer's end, a layer of 65,536 experts, stacked experts with an 8-bit override under a 4-bit default); the
agreement check, and Qwen4's on the activations' type; readiness for a layer the serving rank never had; Qwen4's expert source; a
made-up GLM-5 whose routing rank lacks every expert of one layer and one of another, which learns the whole folder's catalog, loads
its model from its own tensors only, and split over two ranks gives one host's tokens.

On both hosts with the reference's settings, the routing rank's folder holding only its own experts, in turn with part a's build (its
stand-ins in place of the hello), every run with the reference's 128 tokens, the same in all:

| Run | ms a token | Guesses right | Rounds | Routing rank ready, s |
| ---- | ---- | ---- | ---- | ---- |
| Part a | 116.4 | 54 of 73 | 74 | 11.4 |
| Part b | 109.1 | 54 of 73 | 74 | 12.1 |
| Part a | 108.7 | 54 of 73 | 74 | 4.8 |
| Part b | 109.0 | 54 of 73 | 74 | 5.7 |

The first run read from cold caches. The hello adds about 0.8 s to the routing rank's start; a token takes as long as before.

**The first step after a prompt, measured.** An earlier note said it took about 0.8 s against 0.15 s for the others. On both hosts
with part b's build and the reference's settings, the prompt of 283 tokens, two runs (the example now prints each call's time,
`calls_ms`):

| Run | Prompt, s | First round, ms | Next four, ms | Rounds after 20, median ms | ms a token after 8 |
| ---- | ---- | ---- | ---- | ---- | ---- |
| 1 | 13.7 | 305 | 250, 245, 220, 223 | 182 | 106.9 |
| 2 | 14.1 | 485 | 254, 244, 227, 221 | 182 | 106.5 |

The first token comes from the prompt; the first call only hands it over (0 ms). The first round costs about 60 to 240 ms more than
the next: a cold start, with nothing guessed or loaded before it. Building kernels isn't the cause: 33 built during the prompt took
11 to 21 ms in all. Qwen4 shows no such step. The time to the first token is the prompt's, about 14 s for 283 tokens; that is
its own item.

**Meanwhile, in the trial:** asking for the routing rank's own experts at the split instead of at their own block can save at
most what passes between the two: 0.6 ms a token, measured. Not tried.

## What it needs from outside

`rheon-transport-jaccl` needs the zero-copy calls of `jaccl-rs` 0.3 (registered memory, requests read where they land, replies sent
from where they were written). Released: `rheon-transport-jaccl` uses `jaccl-rs` 0.3.0 from crates.io.
