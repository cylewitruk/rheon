# rheon

The engine's facade: rheon's pieces, re-exported, and the builder that puts an engine together for a model, of a family's crate or
composed in code, from a backend and its tensors in a format. A program that runs a model depends on this crate and a
backend feature, and on the family's crate unless it composes the model in code.

## Where it fits

- **Re-exports.** `rheon-core` at the root; the other crates as modules (`layers`, `decoder`, `experts_store`, `experts_ssd`,
  `sample`, `chat`, `tokens`, `transport`, …). A backend and a format are features.
- **The builder** (`rheon::builder`, on Unix). `Engine::for_model::<M>()` takes any `M` that implements the contracts in
  `rheon::family` (`Family`, `Model`, `LoadDense`, or `ExpertSource`, `FromFolder` and `LoadRouted`; a rank that serves experts
  asks for `Told` alone, which extends `FromFolder`, by default comparing its `config.json`; a model that is its spec, dense or routed,
  implements `Specced` in their place, its ranks agreeing on the spec they serve); text, if asked for,
  needs `rheon::builder::text`'s `HasText` (`with_text`) or `HasTokenizer` (`with_tokenizer`). A family's crate implements them and
  depends on this one: [`rheon-arch-glm5`](../rheon-arch-glm5), [`rheon-arch-qwen4`](../rheon-arch-qwen4),
  [`rheon-arch-llama`](../rheon-arch-llama), [`rheon-arch-qwen35`](../rheon-arch-qwen35). `builder::detect` tells which model of
  a list a folder is. `Engine::composed(spec)` takes a model composed in code (`rheon::decoder::spec`), dense or with routed experts
  read from the tensors given, with token parts and a layer that guesses or without, alone, over tensors with a folder or without one (`Tensors::of`). What makes each part of an engine
  (`builder::{store, guesser, link, placement}`) is a contract that a crate of one's own may implement.
- **Ranks** (`rheon::ranks`, on every target): the rank that routes and the ranks that serve experts to it, which the builder
  puts together. `rheon::migrate` (Unix) is what a migration takes, and its checks; `rheon::timed` times decoding.
- **Depends on** every engine crate, and on no family or transport over hardware. **Depended on by** the family crates,
  [`rheon-transport-jaccl`](../rheon-transport-jaccl) and [`rheon-cli`](../rheon-cli).

[Composition](../../docs/design/composition.md#builder) owns the builder, [Crates](../../docs/design/crates.md) the layout and
[Cluster](../../docs/design/cluster.md) the ranks and `rheon::cluster`, in which hosts describe themselves and what their ports lead to. The rest is in [the crate's documentation](src/lib.rs).

| Feature | Brings |
| ---- | ---- |
| `backend-cpu`, `backend-cuda` | `rheon::cpu`, `rheon::cuda`, each with its driver: `Cpu`, `Cuda` |
| `backend-metal` | `rheon::metal`, with `Metal`, on macOS |
| `quant-mlx` | `rheon::quant_mlx` (MLX's `Affine`), on each backend that is on |
| `quant-fp` | `rheon::quant_fp` (FP8 and FP4 in blocks, `BlockFloat`), on each backend that is on |
| `testing` | `rheon::testing` (Unix): a made-up family that belongs to none, for tests of what builds and runs any model |

## How it is used

From `tests/made_up.rs` and `tests/made_up_routed.rs`, over the made-up family; a family's model takes the place of `MadeUp`:

```rust,ignore
use rheon::{Dense, Engine, cluster::Host, cpu::Cpu, family::Tensors, safetensors::Checkpoint, testing::{MadeUp, picks}};

let tensors = Checkpoint::read(&dir)?;
let desk = Host::local("desk");
let cores = desk.device(Cpu).host_memory();
let mut ready = Engine::for_model::<MadeUp>()
    .with_tensors(Tensors::new(&dir, tensors).stored_as::<Dense>())
    .on(&cores)
    .with_prompt_chunk(3)
    .build()?;
let got = picks(ready.engine(), &PROMPT, NEW);
ready.finish(Ok(()))?;
```

Two ranks over a link in one process: a worker serves experts, and an engine routes to it.

```rust,ignore
let (requester, server) = inproc::link();
// On a thread of its own:
let tensors = Tensors::new(helper, helper_tensors).stored_as::<Dense>();
let experts = ServedExperts::of_model::<MadeUpRouted>(tensors).cached_in(EqualSlots::with_slots(4));
Worker::on(&desk)
    .serving(&cores, experts)
    .run_over(server)?;
// Here:
let mut ready = Engine::for_model::<MadeUpRouted>()
    .with_tensors(Tensors::new(lead, lead_tensors).stored_as::<Dense>())
    .on(&cores)
    .with_experts(|experts| {
        experts
            .cached_in(EqualSlots::with_slots(8).loaded_by(OnDemand::new().with_preload()))
            .guessed_by(Lookahead::ahead([2]))
            .provided_by(LinkedExperts::over(requester).placed_by(HelperShare::of(0.5)))
    })
    .build()?;
```

Two devices of one host, which share the experts (`tests/pool.rs`):

```rust,ignore
let desk = Host::local("desk").memory_gib(40);
let gpu = desk.device(Metal::new()).host_memory();
let cores = desk.device(Cpu).host_memory();

let mut ready = Engine::for_model::<MadeUpRouted>()
    .with_tensors(Tensors::new(&dir, tensors).stored_as::<Dense>())
    .on(&gpu)
    .with_experts(|experts| {
        let beside = LocalExperts::on(&cores).cached_in(EqualSlots::with_room(gib(8)));
        experts
            .cached_in(EqualSlots::with_room(gib(20)))
            .provided_by(ExpertPool::over(OwnDevice).and(beside).placed_by(HelperShare::of(0.3)))
    })
    .build()?;
```

Each is given only what its backend can run, and no more of a layer than its store has slots; what can't work is refused here, with the
device's name.

A device of another host, which joins the engine as it is built (`rheon-transport-jaccl`'s `tests/networks/leading.rs`):

```rust,ignore
let shelf = Host::remote("shelf");
let other = shelf.device("metal");
desk.port(Rdma::device("rdma_en5")).leads_to(&shelf);

let mut ready = Engine::for_model::<MadeUpRouted>()
    .with_tensors(Tensors::new(&dir, tensors).stored_as::<Dense>())
    .on(&gpu)
    .with_experts(|experts| {
        experts
            .cached_in(EqualSlots::with_room(gib(30)))
            .provided_by(ExpertPool::over(OwnDevice).and(&other).placed_by(HelperShare::of(0.5)))
    })
    .connecting(JacclRouted::new())
    .joined_at(Listen::tcp("0.0.0.0:7000"))
    .build()?;

// On that host:
let shelf = Host::local("shelf").memory_gib(40);
let gpu = shelf.device(Metal::new()).host_memory();
shelf.port(Rdma::device("rdma_en5")).leads_to(&Host::remote("desk"));

let worker = Worker::on(&shelf)
    .connecting(JacclRouted::new())
    .serving(&gpu, ServedExperts::of_model::<MadeUpRouted>(tensors).cached_in(EqualSlots::with_room(gib(30))))
    .start(Join::to("192.168.1.10:7000"))?;
worker.wait()?;
```

The worker goes on when that engine has ended, and serves the next one that is led there, until it is stopped
([workers](../../docs/design/cluster.md#workers)). A host with several devices serves from each: `.serving(&nvidia, …).serving(&arc, …)`, and
they [share its link](../../docs/design/cluster.md#several-services). If several cables connect the two hosts, the leader can give each device
its own: `shelf.device("cuda0").through(&left)`, where `left` is a port of the leader's host ([choosing a
port](../../docs/design/cluster.md#choosing-a-port)).

`with_text()` adds a model's chat format and `with_tokenizer()` raw text; without either the engine takes ids.

A model composed in code, over tensors in memory (`tests/composed.rs`):

```rust,ignore
let mut ready = Engine::composed(spec)
    .with_tensors(Tensors::of(file).stored_as::<Dense>())
    .on(&cores)
    .build()?;
```

## State

- **Built:** the builder's steps, with choices of store, guesser, link and placement; detection; ranks of any number, of uneven
  budgets, each holding any part of the experts, agreeing on the model they run, or trusting each other (`without_model_agreement`); a
  family's model given its config in code (`with_config`, `override_config`); a model composed in code, from tensors with or without a
  folder, alone, or with routed experts over ranks that compare their specs.
- **Tested** over the made-up family on the CPU: an engine through the builder gives the bytes of one made by hand, alone and
  on two to four ranks in one process; a store, a link over TCP, a family and a format written in tests with only what another
  crate could use are taken as the builder's own; every form a folder is read in, and what is refused; a model composed in code
  gives the logits and tokens of the same spec built by hand, its n-grams' tables in memory or read from its folder's files, as it is
  told, and Llama's spec, composed, its family's tokens up to the ends that its folder gives in place of the
  model's; a spec's router that picks by a bias gives a guesser gates that rank by it as the route does. On Metal (Apple
  silicon): the arena store on two ranks. The engine's suites (`tests/engine.rs`) run over the
  made-up models made by hand: the scheduler's, ranks over in-process links and JACCL's links in one
  process (copied and landing), backwards on ranks, and the guesser's own over a routed model of four layers. On CUDA, `tests/backends.rs` compiles each
  made-up model's builder. The [backend and family suites](../../docs/status.md#gpu-correctness) execute the kernels.
- **Real checkpoints:** of those rheon has run, only Qwen4-35B-A3B's folder has been opened by today's builder; GLM-5.3-Flash's,
  DeepSeek-V4.1's and two hosts over RDMA wait ([#130](https://github.com/cylewitruk/rheon/issues/130)).
- **Measured:** the builder's engines against the trial program they replaced
  ([from the trial](../../docs/benchmarks/two-hosts/from-the-trial.md)); the rest is indexed in
  [benchmarks](../../docs/benchmarks/README.md).
- **Open:** [#104](https://github.com/cylewitruk/rheon/issues/104),
  [#105](https://github.com/cylewitruk/rheon/issues/105) and [#107](https://github.com/cylewitruk/rheon/issues/107); memory
  budgets aren't built; a composed model with text waits for the first that needs it ([#268](https://github.com/cylewitruk/rheon/issues/268)).

## To know

- **Unix only:** `builder`, `Engine`, `family`, `migrate` and `testing`. CI checks that the rest builds on Windows.
- **No feature turns a family on,** and a family turns on no format: add the family's crate, and the format the folder is in.
- **What can't work doesn't compile:** a builder without tensors or a backend, experts or ranks for a dense model, a chat format for a model with only a tokenizer, a worker's experts of a dense model, a family's model over tensors
  without a folder. The doctests hold each as a compile-fail check.
- **Every matrix is held against the format before a value is read** (`stored_as::<Dense>()`, `Affine`, `BlockFloat`); a folder
  that contradicts itself or the call is refused, naming the matrix. A composed model's are exactly those its spec loads; other
  tensors are left alone, and of a folder only what its `config.json` says of quantization is read. It ends a reply at its spec's
  stops.
- **It reads no settings files.** The [`rheon`](../rheon-cli) program does, and its library can be used to read the same files.
- **Tables' rows** of a model whose type may have them (Qwen4 with experts, DeepSeek-V4.1, a spec of n-grams) are read from the files of its
  folder, or into memory if there is none, unless `with_tables` says otherwise.
- **A routed model's store is said,** with its room: `cached_in(EqualSlots::with_room(gib(40)))`. Without one it doesn't compile. Nothing is
  guessed unless a guesser is chosen.
- **Each part is tuned by its own methods,** in code: `Metal::new().with_keepalive(…)`, `OnDemand::new().with_readers(12)`.
- **`testing`** brings `rheon-testing`, which isn't published; it is for tests.
