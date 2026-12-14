# Agent benchmarks

rheon's numbers so far come from single prompts: a fixed prompt, a fixed number of tokens, timed. Agent workloads differ: long
conversations re-sent every turn, tool calls that must parse, prompts that grow to tens of thousands of tokens, and time spent outside
the model. This plan measures models and rheon in those workloads, through public harnesses and benchmarks, over the
[server](../design/text-and-serving.md#the-server).

## What a result can show

| Kind of run | Shows | Doesn't show |
| ---- | ---- | ---- |
| A live agent run on a fixed task subset | Whether the model completes those tasks with rheon; paired comparisons between engines or settings on the same tasks | A score comparable to a published one, unless it follows that score's recipe |
| A live run that follows a published recipe | A score comparable to that published row | Anything about tasks outside the recipe |
| A replay of recorded requests | Serving speed, reuse and memory along a recorded trajectory | Task success: the model's own replies don't steer the conversation |

Each result says which kind it is.

## What is measured

Every request carries an opaque id per attempt, in the header the server's telemetry records, and the harness side keeps which task,
trial, turn and attempt each id is. A request without one is joined by a time window only when exactly one attempt matches; otherwise it
stays unattributed, and is counted as such.

| Measure | From |
| ---- | ---- |
| Task success | The benchmark's official scorer, unchanged: its numerator, denominator and treatment of every attempt |
| Native tool calls recognized, malformed, schema-valid, and executed | The server's telemetry for recognized and malformed; a full JSON Schema check of the trajectory's calls for schema-valid, as the server's own count leaves out some keywords; the harness's trajectory for execution; emulated tools (commands parsed from text) from the trajectory alone |
| Time per request: encoding, queue, prompt read, first and last generated id, first shown delta, blocked sending | The server's telemetry |
| Decode speed against the context length | Engine throughput: kept ids divided by active decode time per context bin. Each decode or checked round is timed by the scheduler's observer (`begun`, `finished` with the ids it kept) and binned by the context it started at, counted once (a checked round can give two ids at once); a rejected guess's state repair, which runs after `finished`, is added to the round that caused it, its kept ids not counted again; prompt reads apart; the benchmark collector gathers this, without changing the server. Delivered-token cadence reported apart; sample counts and the longest context reached |
| Prompt, reused and read-again tokens per turn | The server's telemetry |
| Time outside the model | Wall time minus the union of the attempt's model intervals (overlapping requests counted once), labelled as everything else: sandbox start, tools, simulator or judge, retries, grading |
| Peak memory per host, disk bytes and cache hit rates where experts are read from disk | The engine's reports |

## Benchmarks

Public ones only, each pinned (release, harness, agent configuration, LiteLLM version and route, dataset, grader, container image
digests and architecture), with task subsets chosen by a rule written down before running:

| Benchmark | Run through | Scored by | Notes |
| ---- | ---- | ---- | ---- |
| BFCL | Its native function-calling handler for Chat Completions, pointed at rheon | Its categories | Its local-model handler renders its own prompts for `/v1/completions`, a different workload; prompted tool emulation is a separate mode. Start with the AST and irrelevance categories; a schema-valid call can still be the wrong answer. Its default temperature is 0.001 |
| τ²-bench | Its runner over LiteLLM, with function-calling agents | The domain's evaluator; `pass^k` over `k` trials | Its simulated user and any judge are other models on their own endpoints, pinned, budgeted, and kept off the engine under test unless contention is what's measured |
| SWE-bench Verified | mini-swe-agent over LiteLLM, producing patches | SWE-bench's evaluator, applying each patch and running its tests (`% resolved`) | Verified has 500 tasks. Pin the mini-swe-agent release and config (text actions or tool calls are different modes), pre-stage the images |
| Terminal-Bench | Its harness with a named agent | Its verifier, under the release's resource and timeout rules | Some agents parse commands from text, so native tool-call telemetry can be empty |

**Published scores.** A comparison with a published row follows that row's recipe: task ids, scaffold and prompts, sampling and
reasoning settings, output and time budgets, trials, seeds where supported, retry policy. A row whose recipe isn't published, or used a
scaffold that can't be run here, isn't compared. Other runs report paired outcomes on their own subset, with uncertainty.

**Failures.** Every attempt is kept with what ended it. A run that fails for the infrastructure (an image pull, a sandbox, the grader)
is recorded as such and rerun; a model that runs out of the task's time or budget is the model's failure, as the official scorer counts
it. Dropping timeouts would favor the slower engine.

## Replaying traces

The server's opt-in traces record each request body in order, with its arrival time, its rendered prompt digest and resolved seed, and,
for the run, the engine's service order and any cancellation with the boundary it committed at. Replay
sends the same requests to an engine without the harness, so every engine sees the same recorded history, whatever it generates itself.
A Responses request naming a `previous_response_id` names the recording server's store, and the replaying server may answer
differently or give new call ids; one carrying `encrypted_content` names the recording server's key. So traces also record each such
request's resolved items (call and result ids, reasoning as plain `content`, no envelopes, earlier instructions left out), and replays
that hold inputs fixed send those, every prompt digest checked. Mapping recorded
response ids to new ones is a separate test of stored continuations.

- **Start:** cold, or after a named warm-up prefix that is replayed untimed; a description of another engine's cache can't be restored.
- **Schedule:** load tests replay the arrival offsets and measure the concurrency that results; reuse checks replay the recorded engine's
  service order. Timed comparisons keep the measuring rules: exclusive use of the hosts and links, the live path checked first.
- **Native generation** on the recorded requests is what checks generated ids, why each reply ended, reuse, and guessing on and off.
- **Forced-path timing,** to time the same token inputs on every engine: a benchmark-only hook binds each recorded id where the next id
  is bound, after the scoring work the declared settings ask for, with token drafting off. It lives in the benchmark driver, never in the
  runner's choosers. Across servers, a fixed output cap still allows an early end, and equal lengths can route to different experts: actual
  lengths and where outputs part are reported.
- **Not measured:** task success, and how a model's own replies change what comes next.

### Concurrent conversations

**Open after telemetry.** Measure the existing single engine queue first. Replay public request mixes at
1, 2, 4, 8, 16 and 32 concurrent conversations. Mix short and long prompts and replies, growing follow-ups,
slow stream readers and cancellations both queued and decoding. Keep arrival schedules and queue settings
for each comparison. Report offered load, actual concurrency and service order, including full-queue refusals,
cancellations and incomplete replies.

At `8b0462a`, queue delay for the first run is `started_s[0] - admitted_s`, including admission overhead.
Time from arrival to first generated token in seconds is `started_s[0] + ids_us[0][0] / 1_000_000`.
Use subsequent gaps for inter-token p50/p95/p99, keeping simultaneous ids. Report the first visible delta,
client delivery gaps and `blocked_s` separately. Count absent starts and empty replies separately and leave
their missing times unset.

Report sample counts and tails by request mix and concurrency, completed requests and kept tokens per wall
second, reuse and per-rank KV bytes over time and at peak. Measure KV allocations alongside request telemetry.
Check that cancelled work releases its resources and other requests retain their answers. If queueing or
head-of-line blocking warrants multi-user scheduling, use the same traces to compare interleaving and
batching under [plan 9](09-helpers.md).

## Comparisons

- **Engines:** rheon, mlx-lm's server and llama.cpp's server, on the same model. Each pair is qualified before timing: the model loads,
  its prompt ids match the authors' encoding, and a tool call, its result and the next reply go through. Recorded for each:
  source and converted artifact hashes, quantization scheme, template, parser, end ids, sampler, offload and hardware. Different
  quantizations (MLX affine 4 bits against GGUF Q4_K) are different numerical workloads, and are published as such. Cells that can't
  run (mlx-lm has no loader for GLM-5.3-Flash or Qwen4 at the pinned version; rheon doesn't run Qwen3.5's real checkpoint yet) stay
  visible as such.
- **Settings in rheon:** the optional second point on and off, guessing ahead on and off, one host against two, experts held against
  read from disk; paired arms alternated from the same cache state.
- **Choosing:** greedy for controlled comparisons of rheon's settings; the harness's or the published recipe's sampling for live quality
  scores. Sampled, penalized and limited requests run without token drafting, which comparisons of guessing ahead account for.

## Runs and records

Each run writes one folder, never changed afterwards: `run.json` (exact commands, dependency locks, engine, model and converted
artifact digests, harness, benchmark and grader versions, image digests, task ids, settings, hardware by class and topology), the
server's telemetry, its traces when recorded, the harness's trajectories, the official scorer's output, failure records, and
`report.md` made from them.

- **Privacy.** Public tasks can still produce private paths, credentials or tool output. Raw traces and trajectories are opt-in and
  stay private by default; published results are reviewed aggregates and manifests, named by public-safe identifiers.
- **Where things live.** rheon's telemetry, trace recorder and replayer, and their conformance tests are in this repository. Harnesses,
  their dependencies, containers and raw runs live in a benchmark workspace outside it.
- **Budget.** A pilot of two or three tasks per benchmark checks the route and the scorer, measures the overhead of the server's
  always-on per-token timing, then estimates host-hours, image storage, simulator and judge cost and the repetitions needed, before a
  subset is expanded. Token values stay in the opt-in traces only.

Results go into [`docs/benchmarks/serving/`](../benchmarks/serving/README.md) with their kind, workload, hardware and revisions;
[status](../status.md) links them.

## Tests

- **Trace replay:** a recorded run's traces join to its tasks and re-encode to the same prompt digests; replayed natively on the same
  engine and settings in the recorded service order, with the recorded seeds, they reproduce the recorded prompt digests, generated ids
  and reuse counts; a run with a cancellation is claimed exact only up to its recorded boundary. A chained Responses run whose first
answer diverges, or whose call ids are fresh, and a stateless one resending `encrypted_content` to a server with a fresh key, still
replay the recorded prompt digests. The forced-path hook
  consumes exactly the recorded inputs and leaves the state a native run with those ids leaves.
- **The same request twice,** with a seed, over HTTP: the same choices and messages, tool-call ids normalized. The server's own tests
  play scripted replies.
- **Joins:** overlapping requests and a retry, with and without attempt ids: each attributed to its attempt, or left unattributed.
- **Adapters:** each benchmark's route on two or three tasks before a subset: an infrastructure failure is recorded as such, a model
  timeout as the scorer counts it.

## Order

| | What | Shows |
| ---- | ---- | ---- |
| 1 | The run folder, the telemetry join, trace recording and replay | A trace joins, re-encodes and reproduces a known run |
| 2 | BFCL's AST and irrelevance categories on GLM-5.3-Flash and Qwen4 | Official category scores beside rheon's parse and validation counts |
| 3 | mini-swe-agent on a fixed SWE-bench Verified subset, after a pilot | `% resolved` on the subset; time per task; decode speed against context; reuse per turn |
| 4 | Replay of step 3's traces: rheon's settings, then qualified engine pairs | Serving speed on the same prompts, with fixed work |
| 5 | τ²-bench and Terminal-Bench subsets; published recipes where they can be followed | The same measures on other agent shapes; scores comparable to published rows where the recipe allows |

## Not in this plan

Private workloads; training on traces; a harness of rheon's own; several conversations in one step ([helpers](09-helpers.md)), which
these measurements will motivate or not.
