# Table rows behind a contract

Qwen4's n-gram tables can stay on the host's disk, their rows gathered by the ids the device makes ([plan 28](28-qwen4.md)). Two
crates above the platform know how that is done: the shared decoder (`rheon-decoder`) holds `rheon_experts_ssd::TableRows` in
`Tables::OnDisk`, behind its `tables-on-disk` feature, and calls its `values`, `rows`, `gather` and the gather's `finish`; and
Qwen4's architecture opens the table itself (`TableRows::open`, `crates/rheon-arch-qwen4/src/model.rs`), its `Config` carrying the
folder and the disk's tuning (`TablesOnDisk { dir, reading: Reading }`, with `Reading`'s window, threads and cache budget). So an
architecture and a framework crate depend on the platform's I/O, which AGENTS.md's layering forbids: the framework (core, formats,
op families, the decoder's parts) and an architecture know no platform. This plan puts a contract between them, with every byte
unchanged.

## The contract

- **In `rheon-core`, a trait for rows the host gathers by id,** wherever they are kept:

  ```text
  trait TableRows: Send + Sync + 'static
      type Gather: GatherRows
      fn rows(&self) -> u64
      fn values(&self) -> (DType, usize)
      fn gather(&self, ids: &[u64]) -> Result<Self::Gather>

  trait GatherRows: Send
      fn finish(self, out: &mut [u8]) -> Result<()>
  ```

  Static dispatch, no `dyn`. The bytes: each gather owns its request; `finish` writes exactly one raw row per id, in order,
  repeated ids included; no ids succeed with no bytes; an id outside the table fails `gather`; a failed read, or `out` of another
  length, fails `finish`. An uninhabited type (`Infallible`) implements both, the default where a model keeps its tables in memory.
  Implementations that share state across gathers (the disk's cache) clone their own handle.
- **`rheon-experts-ssd` implements it** for its table (renamed so the trait keeps the name, e.g. `DiskRows`), as today: windows,
  reader threads, the cache, `bytes_read` and `hits` stay its own.
- **The decoder** holds `Tables<M, R: TableRows>`, `FromHost(R)`; its `tables-on-disk` feature and its dependency on
  `rheon-experts-ssd` go. The row type is a parameter of `NGrams`, its weights and its pending gather, and of Qwen4's MoE model
  (appended after its route parameter); `Qwen4Ops`, dense Qwen4 and the mixer's sequence state need none. The shared decoder is
  framework code: it knows no platform.
- **The architecture** names which tensors are tables and checks their rows against its config, but doesn't open them: its loader
  is handed an opener, `Fn(&[String]) -> Result<R>`, called once for each n-gram layer with that layer's table names (its shards
  in order, or its one `.weight`). One source of truth: giving the loader an opener is what makes the model, and the engine's
  planner, take rows from the host; `load` and `load_routed` stay as the in-memory entry points. `Config` loses `TablesOnDisk`.
- **The ready-made engine opens them:** Qwen4's preset turns its `[tables]` settings (the switch and `Reading`) and the model's
  folder (`Folder::dir`) into the opener, with `rheon-experts-ssd` as today, only where the whole model is built (the routing rank,
  or one host alone). Both paths hand the engine the loaded model's config, not the host's. `Reading` and the table's own
  counters (`bytes_read`, `hits`) stay the platform's.

Type parameters reach as far as the decoder's parts and Qwen4's model; with `R` defaulting to the no-rows type, code that keeps
tables in memory (the CPU and Metal tests, other families) names nothing new.

## Order

| | What | Shows |
| ---- | ---- | ---- |
| 1 | The traits in core, the no-rows type, and `rheon-experts-ssd`'s implementation | The table's existing tests, through the trait |
| 2 | The decoder generic in `R`; its feature and dependency removed | The n-gram tests on the CPU and Metal, in memory and through a made-up host table implementing the trait (portable, no disk): bitwise as before |
| 3 | Qwen4's architecture handed an opener; `TablesOnDisk` and its dependency on `rheon-experts-ssd` removed | `rheon-arch-qwen4` builds without `rheon-experts-ssd`; Qwen4's tests bitwise as before, and both Metal fixtures ported: tables from disk against in memory with cuts and drafts, and concurrent steps on one model (which catches pending gathers shared by mistake) |
| 4 | The ready-made Qwen4 engine supplies the opener | Its settings unchanged; the same token ids on the real checkpoint with tables on disk, where it runs |

`cargo tree` shows no `rheon-experts-ssd` under `rheon-decoder` or `rheon-arch-qwen4`.

## Where it stands

Steps 1 to 4 are built. On the real checkpoint (Qwen4-35B-A3B, `bf16` with 4-bit routed experts, one Apple silicon host with
tables on disk, a 33-token prompt and 128 new tokens), the ready-made engine gives the same 128 token ids before and after this
change. Tables in memory don't fit that host (the run peaked over 100 GB); the made-up model's fixtures compare them.

- **Core:** `TableRows` and `GatherRows` (`rheon_core::table`), implemented by `Infallible`, each with a message for a type that
  doesn't implement it and a compile-fail doctest.
- **The disk:** `DiskRows` and its `Gather` implement them; `row_bytes`, `bytes_read` and `hits` stay its own.
- **The decoder:** `NGrams<R>` (`Clone` and `Copy` whatever `R`), `NGramsWeights<M, B, R>` and `Tables<M, R>` (`InMemory`,
  `FromHost`), `R` defaulting to `Infallible`; the pending gather is `(R::Gather, usize)`.
- **Qwen4:** `Qwen4Moe<Q, H>` and `Qwen4<B, Q, S, D, R, H>`, `H` defaulting to `Infallible`. `load_with_rows` takes
  `Option<&impl Fn(&[String]) -> Result<H>>`; `load_routed` passes none. The planner sees only the settings, so the loader marks the
  settings it keeps (`Config::tables_from_host`, set only by it) as the opener was given or not: an engine plans with the loaded
  model's settings (`model.config()`), which the ready-made engine now hands it on both paths. `Config` has a private field for it,
  so code outside the crate can no longer build a `Config` as a struct literal; it reads one from `config.json`.
- **Shown:** the table's tests through the trait (no ids, no bytes added); the n-gram part on the CPU and the made-up decoder, in
  memory and through a made-up host table (one test file, which the Qwen4 and Metal tests include), bitwise the same, and rows of
  another type or width refused. Qwen4's loader asks its opener once for each layer of n-grams, for its shards in order or its one
  `.weight`, and its plans have stages of rows from the host only then, with the same logits on the CPU. On Metal, the made-up Qwen4
  with its rows from disk and from a made-up host table gives the bytes of tables in memory on the CPU and Metal, whole and in pieces,
  guessing or not; a check kept in part and a fork go on as never checked; and two steps on two threads, which meet before each binds
  its rows so that both gathers are under way, read their own rows.

## Not in this plan

- Other kinds of table, or tables of other families: the contract takes them when they come.
- Changing how rows are read: windows, threads and the cache are unchanged.
