# rheon-parallel-expert

Expert parallelism: a model's experts split over ranks, each run by the rank that a `Placement` names, the routing rank asking the
others for theirs over links and combining the replies in the route's order. Use it when a model's experts don't fit on one host,
or another host's disks and GPU should share the work. Tests find the bytes of one rank alone where all ranks run the same kernels; elsewhere
each operation, on the same inputs, stays within its [limit](../../docs/design/numbers.md#promises).

## Where it fits

- **`ExpertParallel`** is a plan pass (core's `Pass`) on the routing rank. It rewrites each `Moe` block whose experts span ranks
  into this rank's part and an exchange with each peer, then a combine; a layer whose experts are all local stays one block. Model
  crates know nothing of it. A guesser on any rank is shown the rows a layer's router read, by what they are; what the others
  acknowledged of theirs (`Peers`, `ExpertParallel::told`) is checked as each plan's layers are split. A pass that is never told
  checks no other rank's guesser: its caller owns that, as the builder does through the handshake.
- **`Provides`** is what gets the experts of other targets run: `Linked` asks other ranks over links, and `()` has none. A crate with
  another way to run them implements it, and `Underway` for a share that was sent, as
  [`halves.rs`](../../examples/foreign-expert/src/halves.rs) does.
- **`serve`** (and `serve_with`, `serve_in_place`, `serve_by`) is a serving rank's loop: it answers requests with its own store.
- **`Placement`** names the routing rank and, by layer, the rank that runs each expert (`new`, or `by_rule`). The builder makes it
  with what assigns experts (`rheon::builder::placement::AssignExperts`, by default `HelperShare`; `ByUse` places the most picked
  first); to place otherwise, implement
  that, as [`choices.rs`](../rheon/tests/choices.rs)' and [`ranks.rs`](../rheon/tests/ranks.rs)' `Written` and `Fewest` do.
- **`Offer`** is what a target could run, before any expert is assigned: the experts that it holds, those that it can't run, and its slots.
  **`can_run`** holds a placement to the offers of its targets.
- **The handshake** (`agree`, `has`, `described`, `tell`, `hear`) runs before any request: ranks agree on the model,
  settings and quantization, say which experts they hold, and learn the placement, which each acknowledges with what its guesser
  observes and the layers it is placed in whose rows its guesser can't score (`Acknowledged`).
- **`Marks`** (`ExpertParallel::marks`) say where exchanges spend their time: sums by part, the routing rank's last answers one by
  one, by step, layer and peer, and how often each expert of a split layer was picked.
- **`Copied`** and **`Landing`** say how replies come back: copied into the step's rows, or landed where the device reads them.

It depends on `rheon-core`, `rheon-layers` and `rheon-transport` (any link that implements `Requests` and `Serves`); with `testing`,
on `rheon-sched-single`, `rheon-predict` and `rheon-sample` for its suites. The facade
re-exports it as `rheon::parallel_expert` and its builder puts ranks together with it.
[Cluster](../../docs/design/cluster.md#expert-parallelism) owns the subject.

## How it is used

From [`tests/weights.rs`](tests/weights.rs): serving ranks on threads, each over an in-process link, and the pass on the routing
rank.

```rust,ignore
let (requester, link) = inproc::link();
thread::spawn(move || rheon_parallel_expert::serve(&link, &backend, &queue, &catalog, &store));
// `links`: each serving rank's requester, by its number.
let placement = Placement::by_rule(0, counts, |key| key.expert % ranks);
let provider = Arc::new(Linked::new(links));
let pass = ExpertParallel::<Backend, X, _, _>::new(Arc::new(Backend::new()), placement, provider, own_store);
let passes = ((), pass);
passes.run(&mut plan)?;
```

Through the builder, `provided_by(LinkedExperts::over(links).placed_by(…))` on the routing rank, and on each other a worker that serves
`ServedExperts`.
The rest is in [the crate's documentation](src/lib.rs).

### Its suites

What the pass must do for any model with routed experts is a suite behind `testing`, which a model's tests declare over a subject
([`src/testing.rs`](src/testing.rs)):

| Macro | Subject | Tests |
| ---- | ---- | ---- |
| `ranks_suite!(s)`, or `links_suite!(s, links)` over other `Links` | `Routed`: the experts' catalog, a store, the model sharing its store with the pass, its routers as `Gate`s, `top`, and a clearance of its own if its routes round | Ranks give one rank's tokens however experts are placed, replies come late or fail; a whole prompt then decoding; one rank plans as the plain engine; each gate picks what its route picks; experts guessed ahead change nothing; a step that fails once shares are under way, or whose rows are too few, leaves the next one's bytes as they were |
| `drafting_ranks_suite!(s)` | `RoutedDrafting`: the same model guessing its next token | Both guesses, on both ranks and one; each guesser runs |
| `backward_suite!(s)` | `Trained`: any `Subject`, saying whether its plans have experts and a layer that guesses | Every trained stage of a prompt's trunk has a backward, and a layer that guesses none, on 1, 2 and 3 ranks where there are experts, with the same sums |
| `landing_suite!(s, links)` | `Routed`, over `landing::Landed` links | Replies that land give one rank's tokens, also after a step that failed while one was under way |
| `needed_suite!(s)` | `rheon-predict`'s guesser `Subject` | What a request needs takes the store's room before a guess |

```rust,ignore
impl Routed for MyModel { /* … */ }

ranks_suite!(MyModel);
```

## Frozen expert training

Use `ExpertParallel` in `Trainer::with_passes`, with a resident store and a `ProvidesBackward` provider such as
`Linked`. Start each owning peer with `serve_training` or `serve_training_by`. The routing rank keeps its landed
picks, sends each owner's part of their backward and gathers the replies in route order. The peer only needs its owned
records. `serve_requests` accepts custom handlers for both directions, including owner work whose reply only acknowledges
completion. See the [training contract](../../docs/design/training.md#distributed-backward-with-frozen-experts).

## State

Built, on any number of ranks. Tested on the CPU over `rheon-transport`'s in-process links: 2 to 4 ranks give one rank's bytes,
also with experts stored in different ways on different ranks (`tests/weights.rs`), the handshake (`tests/hello.rs`), the
backward of a split layer (`tests/backward.rs`), and stopping (`tests/stop.rs`); the builder's tests run 3 and 4 ranks of uneven
budgets. Its suites run over `rheon`'s made-up routed model (also over JACCL's links in one process, with copies and landing), GLM-5's and Qwen4's made-up models; the backward suite also over `rheon`'s dense model and
Llama's. Run on two Apple silicon
hosts over Thunderbolt for GLM-5.3-Flash and Qwen4-35B-A3B. Measured: [one
exchange](../../docs/benchmarks/two-hosts/an-exchange.md), [the split, with copies and
without](../../docs/benchmarks/two-hosts/split-over-two-hosts.md). Open: [#156](https://github.com/cylewitruk/rheon/issues/156) (placement from a file,
failures, registered ranges, stalls) and [#162](https://github.com/cylewitruk/rheon/issues/162) (shares, copies of experts, several links).

## To know

- **Its own wire format.** A request carries the layer, rows, each pick's row, expert and weight in expert order, and the rows'
  values; a serving rank sees numbers, never tokens or text.
- **No rank needs every expert.** A rank's catalog has gaps for experts its folder doesn't describe; the routing rank learns the
  tensors of those it lacks from a rank that describes them.
- **Every reply is waited for,** up to 60 s after its request; a serving rank answers what it can't compute with a failure.
- **A failure lets every rank go:** whichever fails, before or after the first request, the others end soon.
