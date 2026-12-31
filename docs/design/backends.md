# Backends

A backend implements `rheon-core`'s backend traits ([`backend.rs`](../../crates/rheon-core/src/backend.rs)) and the op-family
traits of `rheon-layers`; a weight format is behind a cargo feature (`quant-mlx`, `quant-fp`). There are three: `backend-cpu` (the
reference), `backend-metal` and `backend-cuda`. The two GPU backends share everything but encoding through `rheon-queue`, and the CPU
its worker and grants. Dispatch
is static: no `dyn` in a backend's traits, and a model that needs an op a backend lacks doesn't compile.

## What every backend provides

| Contract | Rule |
| ---- | ---- |
| `Backend::alloc`, `upload` | Zeroed memory; an upload is ready when it returns, so its source may drop |
| `Backend::alloc_unset` | Memory that holds anything, also what freed memory held. A family reads only what its own launches wrote |
| `DeviceBuffer` | Not `Clone` outside the backend (a compile-fail doctest per backend). A writer comes only from `&mut`. `in_use` is true while a writer or an unfinished command holds the memory; owners that recycle memory (expert slots) wait for it. `id` is unique, also against freed memory |
| `BufferWriter::write_with` | Fills bytes where they are if the backend can (shared memory), else through a staging copy |
| `Queue` | In order; `commit` never blocks. A failed wait or command skips the rest of its batch; work already submitted behind a failed part may still run, so its outputs aren't known. A stopped queue or a panic fails the batch rather than leaving it unresolved |
| `Batch` | Records commands; nothing runs until commit. `wait` gates later commands on a completion, `hand_over` tells work elsewhere that the commands before have finished and goes on beside it, `retain` pins a lease until the batch resolves, `atomically` takes back everything a failed recording added |
| Memory a batch uses | A batch runs in parts, split at its waits for what hasn't succeeded and its hand-overs (and on a GPU at its checks and cuts). While a part runs it holds the bytes its commands use, by buffer: what it writes alone, what it only reads beside other readers. The host's reads of bytes a part writes, and its writes of bytes a part uses, wait for it, and it for them, so a host read never sees half of a part and a write never lands inside one. A callback of `read_with` or `write_with` uses no buffer but through the slice it is given, and doesn't wait, itself or through other work, for anything that waits for what the callback holds: its bytes, or a lock of their memory. Other threads may use other bytes meanwhile |
| `Completion`, `Signal` | One producer each, resolved once; `then` tells of the outcome when there is one. A dropped `Signal` fails with `Error::Abandoned`. Both come from `rheon_core::host` on every backend |
| `keep_ready` | A residency hint, by buffer: a memory is kept ready while any of its buffers wishes it, and a wish goes with its buffer. It never changes an answer; a backend without such memory does nothing |
| `Blocks` | Memory that its user divides: `block` makes one (`largest_block` says how large it can be), which starts at a multiple of `COPY_BLOCK`, and `take` gives a part as a buffer like any other. A part starts at a multiple of `RECORD_ALIGN`, may have any length, and has its bytes up to the next such multiple until its last handle, writer or command has gone, or that of anything frozen of it or put behind it. `take` refuses bytes in use (`Error::Pinned`) and ranges that can't be (`Error::Mismatch`). Safe, as the backend counts every handle's range (`core::host::Reach`) |
| `ReadBack` | The host reads a buffer once the work that wrote it has completed: in place where it can, else a copy |

**Checks on the host.** A command that can reject values (an embedding of an unknown token) can't fail on a GPU as on the CPU. A GPU
batch holds a check that the worker runs on the host, once what comes before has succeeded: it copies the values with read access, fails
the batch if one is wrong, and the commands after it read the copy, so nothing changes a value once it has passed.

**Hand-overs.** `Batch::hand_over(work)` lets a batch have something done elsewhere, such as on another device, and go on. Once the
commands before it have finished, `work` is told how that went and given a `Signal`; the batch waits for its completion only where it
is told to.

- **The batch outlasts it.** It doesn't resolve before the signal has, whatever else fails, so what it keeps stays until then. A signal
  that fails, or is dropped, fails the batch, also if nothing waits for it.
- **Every hand-over hears how it went.** After a failure, each that is still to come is told the cause, given its signal, and waited for
  too. One that is taken back, or whose batch is dropped, is dropped, and its completion fails.
- **Failures keep the batch's order.** A hand-over has a place among the parts: its failure comes before that of a part after it,
  whichever happened first. One that fails stops the batch at its next wait or hand-over.
- **Batches behind it may run meanwhile,** also when the batch has failed. So `work` should lead to writes of
  memory that nothing else uses, and whoever records the batch should have it copy that to where it belongs, after the wait: a batch that
  has failed never gets there.
- **`work`, and what `Completion::then` tells, only pass things on.** The first runs on the queue's worker; the second on the thread that
  resolves the completion, outside its lock, or at once on the thread that asks if it is resolved already. A batch may so resolve, and drop what it keeps, on the thread that completes a signal.

**Rows in place.** A cache's rows are written once and never again: checkpoints, forks and late batches read what they were recorded
for. The backend provides the means, and `rheon-states` (`Grown`) uses them:

- `row_align`: what a row's bytes must be a multiple of to put rows behind each other (CPU: any byte; Metal and CUDA: whole words).
  `None` means a buffer per step.
- `alloc_with_room`, `alloc_after`: a buffer with room behind it, and the next buffer right behind another in the same memory, or
  nothing if a live handle reaches further. So the same bytes are never given out twice, and nobody owns the room: of two branches
  that ask for it, the first gets it and the other moves once.
- `freeze`: gives up writing a buffer for good and joins it to the frozen rows before it (`Frozen<B::Buffer>`, read-only).
- `move_rows`: copies rows into a new memory when the old one is full or shared.

A new memory has room for five quarters of the rows it needs, in steps of 256, so appending alone copies fewer than 5 rows a row.
Rows before a window keep their bytes until the memory is full; then only what is needed moves. A memory more than twice as large
as a new one would be is given up at the next step. The stage that writes the state records the move, and the old memory stays
until the step is published. Where rows can lie end to end at the backend's
alignment (`row_align`), reading the history takes as many launches, and copies as many bytes, however long it is; other rows stay
in a memory for each step, which are joined to be read.

Reason: one attention layer after 128,000 rows went from 5.55 to 1.83 ms once rows stayed where they were instead of being copied
together every step ([measured](../benchmarks/backends/rows-in-place.md)).

**Arithmetic.** `core::Profile` says where layers round where the model's code leaves a choice: *Replay* (another engine's, for
replaying its runs) or *Native* (rheon's; a row rounds by what it reads, never by the rows beside it). `WeightArithmetic` says which
weights a quantized product uses: `Stored`, `Rounded` (each weight rounded to the product's type first) or `Fused` (stored weights, in
an order the backend chooses by the matrix alone, so rows that run together share each read of the weights and get the bytes each would
get alone). A backend that can't do what is asked fails when the command is recorded, never by substituting another kernel.
[Numbers](numbers.md) gives the guarantees. [Product arithmetic](#product-arithmetic) covers fused products and Replay's rounding choices.

**How a matrix is stored** (plain, with a [palette](experts.md#palettes), escaped) is a choice of layout, not of arithmetic: every
product gives the plain matrix's bytes. A backend declares which layouts each product reads as stored (`Reads<L>`). Any other is
decoded to its plain layout first, if the backend's product reads that, and the product is refused otherwise. The decision is made
once and kept with the matrix (`checked`), so plain products pay nothing for it
([measured](../benchmarks/backends/palettes-decoded.md#plain-products)). The format's decode on the host is the reference for
every device's.

- **The CPU** decodes a matrix when it loads it, but reads an expert's plain matrices from its record
  ([below](#cpu-backend)).
- **Metal** reads palettes in place in fused products (forward, and of picks) and in embeddings. For every other product a call
  decodes each paletted matrix it reads once, however many rows pick its expert, all in one launch, into scratch that the layer's
  experts bound; a route on the device of more than 64 picks takes one launch more, which lists the experts picked. A launch mixes
  widths, not plain with paletted matrices, so a layer whose experts mix them has its picks read by the host.
- **Metal** reads [escaped matrices](experts.md#escaped-matrices) in place in dense forward products, decoding each weight in
  registers, and decodes them first for the rest (transposed, biased, turns, embeddings). An expert's own launch of many rows
  decodes first too, from as many rows as `Metal::with_escaped_decoded_from` says: 32 in the program's preset for Qwen4, where it became faster on both Apple host
  classes ([measured](../benchmarks/backends/escaped-products.md)). A layer that mixes plain and escaped experts lands.
- **CUDA** decodes before every product.

**Exact traits.** `ExactLinear`, `ExactMoe` and the like are claimed per backend and format only once tests show that a row's bytes
don't depend on the rows, picks or experts around it. `ExactGroupedLinear` claims both grouped forms: the product and, where the
backend has it (`GroupedLinearTransposed`), its transposed form.

## CPU backend

The CPU backend distinguishes incompatible operands, unsupported storage and a broken operation contract.
An unlisted expert in a device route reports the row and expert through the batch completion.
A failed allocation records the requested byte count and the allocator error when available.
These failures leave the queue usable.

`backend-cpu` is the accuracy reference for the other backends. Each queue runs its batches on `rheon-queue`'s worker, on a thread of
its own; commands are a closed `enum`. Activations are `bf16` or `f32`, rows may start at any byte, and every family that a GPU backend has, it has too.

- **Work is shared between cores.** All queues in a process share one pool of threads, which starts with the first command large enough
  to need it. A product is divided into tiles of up to 64 outputs, so a single row also uses several cores. Experts use the same function
  for their gate, up and down projections. Attention's reads, transposed products and the streams' mixes are divided by rows. One
  thread computes each output or row, so the number of cores doesn't affect the results. A worker polls for 50 µs after it finishes,
  so that the next command doesn't wait for it to wake up ([measured](../benchmarks/backends/cpu-one-row-on-several-cores.md)).
- **Experts are read where they are stored.** An expert's matrices borrow their values from its record. A tile decodes eight rows at a
  time, just before it multiplies them, so the decoded rows stay in the cache. Up to 16 rows of inputs that use the same matrix share a
  tile and its decoded rows. The command keeps the record locked for reading until its products are done. Escaped matrices, backward
  passes and matrices loaded for the whole run decode every row once, in advance. Affine matrices stay packed even then, and only their
  scales and biases are decoded in advance
  ([measured](../benchmarks/backends/cpu-expert-loading.md)).
- **The order of additions is fixed.** Each output adds its terms one after another, and the CPU's sums aren't split into partial
  sums to make them faster: its tight comparison with the authors' code depends on this order. Other backends may add in another order,
  within their limits. Some of their tests still compare the CPU's bytes. To use vector
  instructions anyway, a product computes eight outputs at a time (`rheon_core::arithmetic::dots`), and each output still adds its
  own terms in order. The results are bitwise identical to computing one output at a time, except for NaN payloads, which Rust
  doesn't specify ([measured](../benchmarks/backends/cpu-outputs-together.md)).
- **Commands say what they use.** A command takes each buffer through its `Uses`, which aliases it for the command and records its
  use: `read_by` for an input, `written_by` for what the command writes or changes in place. Nothing else aliases a buffer. In debug
  builds, a command that reaches bytes its part doesn't hold, or writes what it holds to read, panics. A routed layer's
  command reads only the records of the experts its route picks, which it learns as it runs: it records reads of every expert its
  list holds when it takes the list. Matrices are the host's,
  never written once made, and use no buffer. Inside a command, bytes are reached only through the memory's own locks, never
  through the host's reads and writes below.
- **A batch holds its memory in parts**, as a GPU queue does, through `rheon-queue`'s worker and order. The worker splits a batch at
  its waits for what hasn't succeeded; adjacent waits are waited for together, and the first known to fail fails the batch. Each part
  takes its grants (`Grant::all`) just before it runs, as its queue: one per buffer for its strongest use, buffers told apart by an
  id of their own and grouped by their memory, on that memory's `Access`. A memory's uses are taken at once, and memories in order of their ids. The part runs
  its commands in order, then ends its grants, so it never holds memory while its batch waits.
- **Readers share.** Parts on different queues that only read a buffer, such as a model's weights read by ranks in one process, run
  together; a part that writes it waits for them, and they for it. Uses are by byte range, so parts that use different bytes of one
  memory don't wait for each other here.
- **The host** takes the same `Access` for exactly the bytes it reads or writes (`read_back`, `read_with`, `to_bytes`, a writer's
  writes), as the host, for as long as it uses them. A host write waits for every part that uses those bytes, a host read for every
  part that writes them. A callback of `read_with` or `write_with` runs while its bytes are held, as the contract says.
- **Inside a part**, memory keeps its own locks, taken only while a command touches the bytes: a block's by a second `Access`, only
  where uses have bytes in common, so it is written in place; other memory behind one lock each, which commands of one memory's
  different bytes still take in turn; pinned memory by range, with no lock. No command takes a part's `Access`, and the host takes
  it before a memory's own lock, so the two can't wait for each other in a circle.
- **Failures.** A batch that is dropped, or a part that never runs, takes no grant. A command that fails ends its part's grants and
  fails the batch there: the commands and parts after it don't run. A wait that fails ends the batch before the parts after it take
  anything. A panic unwinds through its grants, ending them, and fails its batch.
- **What another device writes** is outside: a landed reply in an arena is ordered by the wait for its `Landed::done`, and kept by
  the hold the batch keeps.
- It fixes *weight arithmetic* (stored or rounded weights, as declared) and matches a GPU's *reduction* within per-op tolerance. It
  doesn't copy a GPU's order of sums or its `exp`, which aren't portable.
- GPU tests compare with the CPU within its tolerance as well as with their own fixtures, so a mistake shared with a fixture still
  shows.
- `quant-mlx` has rounded products in both directions, for matrices with `bf16` scales and `bf16` rows. `Rounded` with any other
  quantized matrix is refused at encoding.

## GPU queues (`rheon-queue`)

What a GPU queue does apart from encoding for its device is one crate, used by Metal and CUDA alike; the CPU's queues use its worker,
order and grants, and its `Access` for their memory:

- **Worker.** Splits a batch at its waits, checks and hand-overs. A wait for what has already succeeded doesn't split it, so such work runs back to
  back. The part after a wait is encoded while what it waits for runs, and committed once that has succeeded, behind earlier parts that
  may still run. Failures are reported in batch order. A queue's `Commits` send its batches to the worker, each with its share in how
  it resolves; the worker tells each part its place in the batch, which a failure of the part reports.
- **Order.** Batches resolve in commit order, each with its own first error; an earlier batch's error isn't inherited, and an empty
  batch never resolves before the work committed before it. A batch normally releases its leases just before it resolves.
- **In-order streams.** A backend supplies commands, a stream and completion events to `rheon_queue::device`. CUDA and Vulkan use
  this path. The worker sleeps on an empty queue. Before submitting any of a part it checks each kernel and every
  allocation against the stream's device, merging borrowed buffer uses by id. Both threads bind before the queue
  accepts work. Each drops its startup sender immediately after reporting, so a panic cannot strand the other.
  The worker records an event even after a command fails, since earlier commands may be running. The completer waits
  for that event. If recording fails or encoding unwinds, the worker waits for the stream before releasing the part.
  The worker publishes driver loss after releasing submission permission. Device loss while recording or
  draining preserves the original operation error and reports device loss to every queue sharing the device.
  Both waits contain panics, including during an unwind. If either fails or panics, the queue closes the device to
  further submissions before ending access claims and waking waiters. The batch still resolves in order, but the
  queue retains its pins, the affected commands and their allocations indefinitely. Even dropping an event or
  stream must leave any driver resources still in use alive.
  Dropping an idle queue closes its worker channel and joins both threads before returning. A queue with unfinished batches remains
  asynchronous on drop because its worker may be waiting for external work.
  An idle queue's drop may wait for the last batch's completion callbacks and pin drops. Callers release locks needed by those
  callbacks before dropping the queue.
- **Access and grants.** Who uses which bytes of a memory: a host write waits for every other user, a host read for every writer; uses by
  the same queue never conflict, as the device orders them. A part takes its grants just before it is committed, after its waits, once
  per allocation for its strongest use, those of a memory at once and memories in order of their ids, so queues can't deadlock. The device's completion ends them, without the
  worker. Uses are in order of their bytes, and only those around a new one are looked at: beside 15,360 of one memory (60 layers of
  256 experts, each read by a table), beginning and ending a layer's 256 took 1.6 ms when every one was, and takes 28 µs (an Apple M4
  Max (64 GB), the ignored test `uses_beside_a_large_stores_reads`).
- **Freed memory.** Kept by size up to a limit (`keep_freed`; none by default), oldest first, and handed out by `alloc_unset`.
- **Kept values.** Values another driver must not reuse stay pinned until the batch resolves, or indefinitely if a stream wait fails.
- **Panics** are contained (`contain`): nothing unwinds into a driver, and a panic stays with its batch.

**Waits are on the host.** A part is committed only once what it waits for has succeeded, which is the gate by submission that
the completion rules in [Execution](execution.md) allows. A device-side wait only orders work: a ready flag can release a kernel
after a failed producer, so device waits need a failure word that every waiter checks, and producers that resolve on failure too.
Waiting on a shared event instead of a completion handler was put off: 2 to 3%.

## Metal backend

`backend-metal` binds Metal through `objc2-metal` and compiles to nothing outside macOS. It is the workspace's only Objective-C; each
`unsafe` block says why it holds. Devices, queues, pipelines and rheon's buffer wrapper (`Send + Sync`) cross threads; command buffers and
encoders don't, and stay on the queue's worker.

A validation flag reports a typed reason through the batch completion. Building a kernel retains
the failed stage and native error. A failed command retains the buffer status and any native cause.
Device removal and access revocation in Metal's command-buffer domain fault the engine.

A routed table falls back to the host when a matrix cannot run on the device. Record lookup and
validation errors still propagate. A kernel or command failure cannot select the host route.

### Memory

- **Shared storage**, addressed by host and GPU, zeroed unless `alloc_unset`. Metal has no empty buffers and copies whole words, so an
  allocation is padded to whole words; `byte_len` is the tensor's. An allocation is a range of a memory: rows in place are parts of one
  memory, cut at whole words. `CopyRows` copies rows of whole words by blits, and rows of other whole 2-byte elements with a kernel; ops that join rows among their launches copy with that kernel, which keeps them in the compute encoder.
- **Access is by byte range** of a memory, so a queue writing one part doesn't hold readers of another.
- **Another device's memory.** `Buffer::pin` keeps a memory in place for another driver (a network card's), and `Writer::reserve` holds
  write access for a writer the host can't call back into. rheon doesn't order its work against what the other device does.
- **Residency.** `keep_ready` puts buffers in a Metal residency set (macOS 15), asked again every 500 ms. Asking again, rather than once,
  took a prompt of 1,973 tokens from 51 to 38 s on two Apple silicon hosts, as a 10 s stall went away: a set that no work has used for
  about a second isn't kept ([measured](../benchmarks/experts/memory-kept-ready.md)). Keeping all weights, or all
  memory, ready showed no gain in a model whose experts are all loaded; popular experts stay ready if that is set.
- **Reuse.** Freed memory is reused up to a limit (`with_freed_kept` of the backend's driver; unless told otherwise, 1 GiB beside a store
  of experts and none without one). With it, and next states that aren't cleared, four delta layers went from 5.80 to
  4.81 ms (5.19 without the setting; [measured](../benchmarks/backends/model-layers.md#memory-for-the-next-states)).
- **Experts as separate buffers.** In rheon's stores, each expert's record is a buffer of its own. Slots in a few large buffers were
  dropped: a table of addresses costs nothing that shows. A store that wants them, as for records of unlike sizes, divides `Blocks`;
  keeping one part ready keeps its whole block.

### Queues and submission

- Each queue is a Metal command queue and a `rheon-queue` worker. A part is one command buffer; its completion handler ends its
  access and resolves it. A timed queue reports when the GPU ran each command buffer; `Metal::with_gpu_times` names a file that gets a
  line for every command buffer of every queue (when it was committed, ran, what it waited for, its launches, and its steps: the
  launches that wait for earlier ones), with a header that joins it to a store's recording; `with_launches_apart` commits each
  launch alone, for diagnostics.
- Consecutive launches share one compute encoder over tracked resources. Where launches use parts of a memory, the encoder is concurrent,
  with a barrier only before a launch whose byte ranges conflict with one still running. Copies of whole words on their own are blits; those among an op's launches are kernels.
- Metal reports an error for a whole command buffer, and what it wrote stays written. A batch with a failed part fails, and later parts
  aren't committed.
- One layer per submission. Several layers in one submission were slower.
- Launches together, memory used again and one launch for all of a layer's experts took a layer's experts from 1.33 to 1.06 times MLX's
  time ([measured](../benchmarks/backends/launches-on-metal.md)). Batches that don't wait for what is done, and the GPU finding its
  experts by address, took 8 layers, all loaded, from 1.41 to 1.02 times MLX's time
  ([measured](../benchmarks/backends/chain-of-layers.md)). Spinning, threads of the highest class, relaxed math and untracked memory
  gave no gain, or were worse.
- **Keeping the GPU awake.** A GPU that often waits for the host lowers its clock. `Backend::keep_awake` spins one threadgroup on a
  queue of its own until finished or dropped; finishing says why a launch failed, and the builder's engines end with it, failing if one
  did. GLM-5.3-Flash on two Apple silicon hosts went from 181.5 to 155 ms a token. It costs power and one
  threadgroup's share of the GPU. A step may wait for the launch that runs, so launches are short: 50 µs
  (`Awake::LAUNCH`) was measured best, and `Metal::with_keepalive` takes any length. Against 500 µs, Qwen4 on an Apple M4 Pro (48 GB) decoded 8.6% faster, its prompts level,
  and GLM-5's latent layer by parts came level with the whole op in single-row decode at histories 2,047 and 2,049, from up to 1.46
  of its time ([measured](../benchmarks/backends/keep-awake-launch-length.md)).

### Kernels

- **Compiled at run time,** when first used, and cached for the backend's lifetime: Metal 3.2, safe math mode, precise math functions.
  Fast math gained nothing on dense expert products, plain or escaped, at 1 to 16 rows (0.998 to 1.003 times the time,
  [measured](../benchmarks/backends/shared-reads.md#before-building)), nor relaxed or fast math on quantized ones.
  Kernels need macOS 15 and SIMD groups of 32; kernels that read matrices by address need tier-2 argument buffers. Otherwise they are
  unsupported. A kernel's identity includes its template arguments and function constants.
- **Contraction is written out.** rheon's kernels say where a product and a sum join (`fma`) and turn contraction off elsewhere
  (`#pragma METAL fp contract(off)`): the compiler joins them in `f32` even in safe math. Ports of MLX's kernels (`gemv_rows`) keep
  MLX's: they are compiled after its headers, as its kernels are, to give its bytes.
- **MLX's kernels, vendored.** MLX 0.32.4 headers at a pinned commit, unmodified, checksummed (`vendor/mlx/SHA256SUMS`, checked by a
  test). They are joined in MLX's include order, and patched at load (`PATCHES` in `src/kernels.rs`) only where their code isn't
  defined: one writer per output, barriers that every thread reaches, no pointers formed past the data. No patch changes an answer. An
  update copies another release's files, updates the commit and checksums, and reruns the byte fixtures.
- **Affine widths.** A quantized row is one stream of bits, value `i` at bits `i·b` to `(i + 1)·b − 1`, low bits first; at 3, 5 and 6
  bits a value may cross a byte and a word. MLX's kernels read every width in its packs (8 values in 3 or 5 bytes, 4 in 3 at 6 bits).
  rheon's own that unpack (embeddings, the biased product, fused products) read a value from the stream: from one byte, or the next
  too where it crosses, never past its row. The experts' wrappers leave unpacking to MLX's kernels.
- **Offsets.** rheon's kernels use 64-bit offsets; MLX's 32-bit ones are checked over every row of a call, and larger sizes are
  unsupported. Where MLX multiplies an offset up before it divides it down to bytes (the quantized loader's start and stride, up to
  8 times the byte offset), a patch does it in 64 bits. Bounds that MLX's kernels read past (padding of scales and biases, whole tiles) are padded and tested directly, since
  Metal's shader validation didn't report them.
- **Shader validation.** `MTL_SHADER_VALIDATION=1 MTL_DEBUG_LAYER=1` checks every launch's memory accesses;
  `MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1` prints its reports, which otherwise go to the unified log. A pipeline's label is its
  instance and function constants, as `attend_blocks<bfloat16_t;32;32>(351=1;352=0;354=1)`; `MTL_SHADER_VALIDATION_DISABLE_PIPELINES`
  takes a comma-separated list of them. Two limits on macOS 27.2.1 (26B131), an Apple M4 Max, Metal 4:
  - It appears to miscompile that pipeline, `attend_blocks` of `bf16` with 32 channels, the sink and `Wide` (a read by head): its answers are
    wrong, the same each run, with no fault reported, and right once any one of `MTL_SHADER_VALIDATION_GLOBAL_MEMORY`,
    `_THREADGROUP_MEMORY` or `_RESOURCE_USAGE` is `0`. Without validation they are right, and no read is by head when `Wide` unless
    asked for. Skip the pipeline by its label, or run its tests (`a_wide_read_by_head_with_a_sink_is_the_cpus`,
    `reads_by_blocks_agree_with_the_cpus_definition`) with `MTL_SHADER_VALIDATION_GLOBAL_MEMORY=0`.
  - It about doubles a kernel's threadgroup memory, so kernels that use more than about 16 KiB, such as `attend_heads` over keys of 512 channels,
    abort with `threadgroupMemoryLength(…) must be <= 32768` though they fit without it.
- **Notices.** MLX's MIT notice is part of every source compiled, so it ships in binaries. Ported kernels keep their notices, checked
  per file; a modified Apache-2.0 file is marked as modified.
- **No MLX runtime.** There is no `backend-mlx`: MLX's runtime isn't wanted, only its kernels. `mlx-native` is a source of ideas, not a
  dependency; its routing, fusion and precision choices would each need qualifying.

### Which kernel

The declared arithmetic picks a kernel, never the number of rows or the GPU. The number of rows may only pick between kernels of the
same arithmetic. Most current Metal kernels give each row the same bytes across batch sizes (`Rounded` products don't). A new kernel
doesn't have to.

| Product | Kernel |
| ---- | ---- |
| Quantized, forward, `Stored` | As MLX picks for one row: `qmv_quad` at an inner width of 128, or 64 from 2 bits, for widths that are powers of two; `qmv_fast` where the inner width is a multiple of MLX's alignment for it (2,048 values at 1 bit, 512 at 2 to 5, 256 at 6 and 8); else `qmv`. Every row of a call gets its one-row bits, so MLX's `qmv_wide` for several rows isn't used |
| Quantized, forward, `Rounded` | `qmm_t_splitk` with MLX's parts for the call's size, summed by MLX's kernel; `qmm_t` for one part |
| Quantized, forward, `Fused` | rheon's kernel: one order for any number of rows, which share each read of the weights. 4-bit matrices of whole tiles (inner width a multiple of 256, outputs of 8) in tiles of 8 outputs; other widths and shapes a SIMD group an output |
| Quantized, transposed | `qvm` for stored or fused weights, `qmm_n` for rounded ones |
| Dense, forward, a matrix stored by outputs | From three rows, rheon's `gemv_rows`, a port of MLX's `gemv` with the one-row arithmetic its logical shape picks; rows share a read of the weights, in tiles of up to 8. One and two rows: `gemv` itself, a batch for each row, as fast there. One output keeps `gemv`'s arithmetic, not MLX's `dot` ([measured](../benchmarks/backends/shared-reads.md)) |
| Dense, transposed | MLX's `gemv_t`, chosen as for one row; several rows are the kernel's batch |
| Dense, by inputs (`matmul_by_inputs`) | MLX's `gemv_t` of the matrix with its rows and columns exchanged: the order of a matrix stored by inputs. Quantized matrices' are their forward products |
| Small floats in blocks (`quant-fp`), forward | rheon's, over the input packed by a pass of its own (`RoundBlocks`), in one order of additions for any number of rows: a SIMD group's lanes up to 8 rows, tiles of its 8 × 8 matrices past that ([measured](../../crates/rheon-arch-deepseek4/docs/products-on-metal.md)). Experts' are read from their records and listed in one launch a form, gate and up on one packing; so are the groups of a `GroupedLinear` |
| A matrix that is computed (attention) | MLX's selector for the measured GPU class: `gemv`, `steel_gemm_splitk` or `steel_gemm_fused` |
| Per-head maps | One launch for all heads, each with its own matrix |
| Quantized experts | One launch per matrix for all picks, which reads each record by address, so there is no stack to gather. Stored weights run MLX's `qmv_fast` or `qmv` per pick, never `qmv_quad`, which reads past a record; rounded ones its sorted gather's kernel as a stack of one |
| Dense experts | Where each takes one or two rows, one launch for all that are alike in shape and storage, gate and up together, which finds each by address; from three rows, or on a GPU that reads nothing by address, a launch each, whose rows share reads ([measured](../benchmarks/backends/dense-experts-together.md)). On a route on the device, each pick is a `gemv` of one row. The same bytes each way |

- `Fused` products of several rows took a prompt of 1,973 tokens on two Apple silicon hosts from 24.5 to 20.6 s; experts alone ran
  1.5 times as fast with 28 rows each ([measured](../benchmarks/backends/fused-products.md)).
- Per-head maps in one launch took four latent-attention layers from 7.5 to 4.9 ms after 64 rows, and from 8.6 to 6.0 ms after 2,100
  ([measured](../benchmarks/backends/model-layers.md#maps-of-heads-in-one-launch)).
- In *Native*, the rows of a prompt chunk are ranked and attended together in latent attention: the same prompt went from 34.5 to
  24.5 s ([measured](../benchmarks/backends/prompt-rows-together.md)).
- **Tiles of 8 × 8 matrices** stand in for a chain of multiply-adds in order, for products of small floats, reads of heads together and
  an index's scores. A GPU takes them only if a probe, run once a device, finds its multiply-add to be that chain. Elsewhere products
  take the lanes for every row count, with the same bytes, heads are read as below where they don't go together, and scores are added
  as the CPU adds them.
- **Products of small floats** read FP8 and FP4 weights with a scale per 32 values of a row, and round their input to E4M3 in blocks of 32.
  An FP8 matrix whose rows share scales is given them a row each when it is loaded, and can't be read from an expert's record.
  Transposed and biased products, embeddings, rounded weights and inputs that aren't rounded are refused. MLX's own products for these
  formats add otherwise than the format, so they are a diagnostic (`Form::Mlx`), never chosen.
- Attention that reads keys where they lie (`Attend`, and `AttendPicked` of one source, read `Wide`) sums leaves of 32 places, merged
  in pairs as a tree that the row's reads alone shape, so a prompt, a decoded row and any cut of the keys' buffers give a row the same
  bytes.
- **Steps from scores to weights** (`ScoreStep`: a function of each score, an offset, or a slope times distance, per head) are a list
  that attention's kernel reads and applies in the same launch, at most four; more are refused.
- **Reads by blocks.** `AttendPicked` of up to four sources reads `Blocks` (of 64 slots only), and `Wide` of more than one source, by a
  kernel that steps through a row's blocks in order (`ReadForm`). 8 heads of one key head go together where a key head has a multiple
  of 8, channels go in 8s and the GPU's threadgroup memory holds them; else `Blocks` goes a head at a time, and `Wide` by the tree. Heads together give a row the same bytes
  however its channels are split and whether its scores are made once, so only that follows the rows: scores once from 8 rows of a
  sequence, else more splits the fewer rows a call has ([measured](../../crates/rheon-arch-deepseek4/docs/read-on-metal.md)). A cache cut into
  segments is joined by a copy for each call.
- **Latent reads.** `AttendPicked` weighed `Once` reads a row's picks a threadgroup a head, after MLX's one-pass vector attention;
  `Staged` gathers a row's keys by its picks, then MLX's products and softmax at that row's count, a row at a time. A launch checks
  each row's picks once first, a block named twice found by a bitset of block ids (pairwise past it), and a staged row's length; a
  wrong row is read by nothing. Latent attention reads so: a ranked row by picks that a launch places as `ExpandBlocks` does, any other
  row its first keys where they lie. Picks in blocks of any other read are checked so too, and their order in the read by a kernel
  compiled for it; ascending picks as before.
- **Ranges.** A latent read by ranges checks and gathers nothing: its counts come from the host. `Staged` reads a row's range where it
  lies, a view of the sequence's keys, joined once, from its start. `Once` reads a sequence's consecutive rows whose ranges start alike
  in one launch, its keys viewed from that start, as latent attention reads its unranked rows. Reads by blocks take a call's ranges
  as ascending picks that the host writes, rows of the call's, checked as any picks are.
- **An index of weighted heads.** `IndexScores` adding products `Sequential` or `Blocked` gives the CPU's bytes in both profiles, with
  either head sum, unless a product or sum passes `f32`'s range or is subnormal, which a GPU may flush; keys in segments take a launch a
  run, and rows of the same count go together. `Split` adds a product in 32 lanes; `Product` is MLX's matrix product of a row's heads
  by its own count of keys, then a SIMD group a key, and is `Sequential` where a product would round what `Native` keeps. CUDA adds
  every order as the CPU does and refuses heads in lanes. `PickBest` ranks keys made from the scores' bits, so no flush changes a pick
  ([measured](../../crates/rheon-arch-deepseek4/docs/index-on-metal.md)).
- An index's best places are found by counting where there are few and by a threshold past 768 (past 1,024 for a call of
  up to 16 rows), the same picks: over a million
  rows' blocks the whole scan took 0.48 ms of GPU time with a threshold and 1.11 by counting
  ([measured](../../crates/rheon-arch-qwen4/docs/parts-on-metal.md#the-scan)). Picks best first are ranked in chunks of 1,024
  places, by the same keys, and the chunks' lists merged in pairs; latent attention ranks its blocks so.
- With GLM-5's sizes and made-up weights, a layer takes 1.4 ms with delta attention and 1.9 to 2.2 ms with latent attention, before
  what follows. Nothing to compare with yet.
- `ExactLinear<Dense>`, `ExactGroupedLinear<Dense>`, `ExactFeedForward<Dense>` and `ExactMoe` for `Dense` and `Affine` are
  claimed. `ExactLinear<Affine>` isn't: a rounded product's parts depend on the number of rows.

### Replay on Metal

*Replay* reproduces MLX's or the reference prototype's bytes, on the GPU class they were recorded on. Its rules:

- **Pin the dispatch recipe with the shaders:** MLX's commit, headers, entry point, template arguments, function constants, grid and
  threadgroup sizes, types, strides and offsets. Where the reference keeps one-row arithmetic over several rows, follow the reference,
  not MLX's selector for the physical batch.
- **Port custom kernels with their launch contract:** prepended helpers, shape and stride arguments, contiguous copies, output
  initialization, a grid measured in threads, fusion boundaries, `bf16` rounding points, precise intrinsics and `fma` behavior.
- **Match the compilation path.** MLX compiles offline without fast math; rheon compiles at run time with the settings above, and equal
  bytes are the evidence that the difference doesn't matter. A qualification records the generated source, template arguments,
  function constants, compiler, OS build and GPU family.
- **Oracle.** The reference prototype, run out of process at its pinned versions.
- **Not reproduced**, so not claimed: transposed products of fewer than 4 rows with 1,024 inputs or more (MLX sums them in rounded
  parts); MLX's `gemv_wide` for 2 to 15 heads in `bf16`; its `dot` for one output; its two-pass vector attention; and the reference's
  prompt-chunk recipes (another normalization of `q` and `k`, stacked products tiled by the stack's width, masked keys, a router scored
  in one product without sorting). Long prompt chunks are within tolerance only.

## CUDA backend

Build the runtime translation unit twice with the same NVRTC flags in a pinned ARM64 Linux
container. Compare both PTX and assembled cubins by target and retain the assembler reports.
[The offline check](../../crates/rheon-backend-cuda/README.md#compile-the-kernels-off-device)
runs on a CPU. Only device tests can establish numerical agreement and runtime behavior.

`backend-cuda` runs on a GPU with memory of its own, mainly to test which contracts hold off shared memory.

The module cache shares its first failure with each caller. NVRTC diagnostics retain the target,
options and compiler log when available. Driver errors identify the operation and native result.
An invalid launch can fail one batch. Loss of the context, or failure to prove submitted work has
retired, faults the engine and leaves its first cause available for inspection.

- **Bindings.** `cudarc` on the driver API, with a pinned CUDA binding version and dynamic loading: the crate builds and passes clippy
  on any host, macOS included, without a toolkit. `Backend::new` (or `on(ordinal)`) fails without a driver or device, and compiles
  every kernel at once, so a missing compiler fails at start.
- **Profiles.** Recurrent and once-rounded latent reads support Native. The index and block reads also cover Replay. Rounded
  weights are supported where scales and activations are `bf16`.
- **Kernels.** CUDA C in `kernels/*.cu`, compiled together by NVRTC for the device's compute capability: no fast math, no flushing to
  zero, precise division and square root, and no contraction to fused multiply-adds, so kernels compute what they say in the order they
  say it. A product's order doesn't depend on its rows, so `ExactLinear` and `ExactGroupedLinear` are claimed for every format.
  Affine values are read from their row's bit stream, as on the CPU, at every width the format reads. A single-rounding RMS
  norm takes a shared weight row or one per group. Gated delta applies SiLU or sigmoid to the output gate.
  The sigmoid router, hyper-connection gates and softmax, and default latent attention softmax evaluate exp
  in double precision and round to single precision before the next operation. Unary tanh uses the same rounding
  strategy. This costs extra arithmetic where a small error can change routing or BF16 rounding. SwiGLU,
  ordinary sigmoid and resident softmax routing keep single-precision exp. Backward reuses the forward
  sigmoid and tanh functions. Agreement with the host math library is specific to the tested inputs.
  [Offline PTX builds](../../crates/rheon-backend-cuda/README.md#compile-the-kernels-off-device) use the same sources. Clang PTX checks compilation only.
- **Memory.** Device memory, zeroed unless `alloc_unset`; the host never addresses it. `read` and `write` transfer directly between
  device memory and the caller's bytes; `write_with` fills a pinned staging buffer (`keep_staging` keeps some) and copies. `keep_ready` does nothing. Rows in place are views of
  one allocation, in whole words, as on Metal. `traffic` counts copies and host transfers, for measurements.
- **Queues.** A stream, a `rheon-queue` worker that puts each part on it with an event behind it, and a completer thread that waits for
  each event, ends the part's memory uses and resolves it. If waiting for the device fails, the device is marked broken, nothing more
  is put on it, and the part's memory is never freed or reused.
- **DeepSeek-V4.1's pieces** (products of small floats, rounding in blocks, rotations, pools, the index, hyper-connections, mapped n-gram
  ids and gates) use the original kernels by default. These aim for the CPU's bytes except where a value goes
  through the device's `exp`, `sin` or `cos`.
- **Picks are checked on the host.** `AttendPicked` records a host check after the work that writes the picks; the check fails the batch
  on a wrong one, and writes the tables that the kernels read. Wide reads use F64 accumulation.
  Block reads keep logical slots across sources, rescale the running numerator and denominator
  at each block and round only the weights used in value products. Once-rounded latent reads
  require Native. Staged reads remain unsupported.
- **Resident routing.** For a fully listed layer, finish a softmax route and run its leased
  dense or affine SwiGLU records on device. Perform the same stable ordering, weighting and
  rounding as the host route. Check one invalid-pick flag before the batch completes, and before each hand-over. Failed
  batches have unspecified outputs. A partial list falls back to the host route.
- **Experts.** A device miss is served from a cache of records in host memory (`rheon_experts::Hosted`) behind the store's reader;
  `ExpertStore` still hands out device leases. Tests put it there; the builder takes a reader given in code that does, but no setting
  chooses it.
- **Copies to the device are synchronous:** an upload or a fill has run when the call returns, so a slot's load resolves after it.

- **What is right there.** The model's public code, through the same fixtures and bounds as every backend; agreement with the CPU
  alone doesn't show it, and equal tokens can hide other logits or recurrent state, so device tests compare logits and state too.
  Some operations give the CPU's bytes, which a test shows per operation and device: kernels don't contract to fused
  multiply-adds, which doesn't settle `exp` and other functions, and where a CPU path fuses on purpose (the affine embedding's
  `mul_add`), an operation with a rounding contract of its own follows the CPU. Native products may contract wherever
  they pass their accuracy tests. A row's arithmetic doesn't depend on how many rows share a call today, as on Metal.
- **Where it runs.** Development, and everything but the device tests, anywhere. GitHub's hosted GPU runners (one Tesla T4, compute
  capability 7.5, for organizations on paid plans) have no `bf16` tensor cores, so they show correctness, not speed; a self-hosted
  runner on a rented GPU in a public repository runs only trusted pushes, never pull requests from forks. Speed is measured on a
  rented GPU of a stated public class, the same for every run of a comparison, with its driver and versions recorded.
- **Not in scope:** several GPUs on one host and a transport between them, tensor parallelism, NVFP4, Windows, other vendors' GPUs.

See [device coverage](../status.md#gpu-correctness) and [profiling work](https://github.com/cylewitruk/rheon/issues/170).

### CUDA expert experiments

With `quant-mlx`, `WarpExperts<GROUPED, FUSE>` plugs into `RunsExperts` in place of `Own`.
It takes BF16 SwiGLU rows, three `Fused` 4-bit affine matrices with BF16 pairs, plain or paletted,
and whole 256-input tiles. The default stays `Own`. A candidate rejects incompatible inputs so a
measurement never silently changes implementation. The device suite compares these variants against the scalar fused order.

- Prepare the scaled inputs and pairwise sums of each row once. Eight warps per block compute eight outputs from leased records.
  Each lane takes eight weights per tile in [the shared order](../../crates/rheon-quant-mlx/src/fused.rs)
  (`terms`, `lane_step`, `lanes_sum`, XOR strides 1, 2, 4, 8, 16). Read BF16 pairs directly in groups
  of 32, 64 or 128. Wait for each lease's load, pass its allocation as `Arg::Held` on every
  indirect read and retain the lease through completion.
- Gate and up share a launch. With `FUSE`, the block rounds, clamps, applies SiLU from a BF16-indexed
  host table and packs the eight results for down. Otherwise a separate kernel uses the same
  activation helper. Both round gate and up to BF16, clamp with the BF16 limit, look up FP32 SiLU
  by the gate's BF16 bits (all 65,536 host values), round it for `Twice`, multiply by up and then
  the activation weight, and round to BF16. The reference uses the same host SiLU.
- With `GROUPED`, each warp shares weight loads across up to four consecutive picks of one lease.
  Preserve every pick's source row, weight and destination, including partial groups. Down uses the
  same product order. Neither switch changes the bytes owed.
- Compare candidates with the fused scalar reference and with rows run alone. Time resident records
  larger in aggregate than L2 on decode and prompt shapes separately, recording clocks.
  The serial default has a different sum order and needs its
  own accuracy check. Mixing it and warp products across ranks has no byte guarantee.
  Choose variants only after device tests and paired measurements.

### CUDA projection, reduction and attention experiments

Select one family at a time on a CUDA backend. The default keeps the existing kernels.
Time only on hardware, with the same resident inputs and reuse budget. Differences in
scratch and palette decoding count toward the result. Time through queue completion.
No new arithmetic is qualified for cross-device placement.

- For BF16 `Fused` forward products of tiled 4-bit matrices, reuse the expert kernel's
  preparation, lane arithmetic and reduction. Read BF16 pairs directly from arrays or palettes.
  One projection grid covers all groups and shares each weight across up to four rows.
  Dense grouped maps in either direction share one launch and retain the original dot order.
  Choose arithmetic per matrix. In a mixed call, separate the groups and apply the same
  packed path to every eligible matrix as alone, including a final tile of one to three rows.
  Test the slices against individual calls. Apply any bias before the final rounding. Wide output is a
  separate dense-only operation. Neither choice depends on the row count.
- One warp per row reduces RMS and layer norms in a fixed tree. Greedy selection keeps
  the lowest tied token and invalidates a row with any NaN. Index scoring distributes heads
  across lanes, then adds terms in head order, keeping each dot and rounding unchanged.
- Native latent reads with checked picks can stream a running maximum, normalizer and
  normalized weighted sum in place of materialized weights. Compare one head per warp with two
  sharing each key load. A trailing head uses the same order, and empty reads give zero.
  All negative-infinite scores give NaN, as in the control. Keep the existing pick checks,
  cache segment handling and allocation tracking.
- Compare packed products with the fused scalar order, dense maps, picks and index scores
  with the existing arithmetic, and reordered reductions and attention with numerical references.
  Check invariance under row cuts. A host C++ harness simulates two-way lane shuffles in the
  kernel sources and checks them against independent references. Only device runs can qualify
  synchronization, performance and device arithmetic.

### CUDA tuning and qualification

`Cuda::with_candidate` selects one family of kernels and `Cuda::with_packed_scratch` bounds its scratch.
Without them the controls run, and scratch has no bound.
The scratch budget covers temporary F32 terms and sums in one packed call. Reuse those
buffers across stream-ordered windows without changing row order or pick positions.
One row and, for experts, one pick must fit. Allocation caches and outputs are separate.
The runner in a model's expert set stays a static choice.

Keep device checks and measurements separate. Select a single physical device, record
the driver, memory and toolchain, then run comparisons with fresh processes for the
tests that can break a context. Check the candidate kernels with Compute Sanitizer.
Measure the control against itself and compare individual changes using the same inputs
and reuse budget. Keep the untimed accuracy checks and record unsuccessful runs.

## Product arithmetic

In *Native*, a product computes each row the same way whether it runs alone or in a batch.
In *Replay*, a model can choose weight arithmetic based on the shape of a logical chunk.

### Fused 4-bit affine products

`rheon-quant-mlx::fused` defines the reference reduction order for fused 4-bit affine products.
In a whole tile, each of 32 lanes takes eight weights and nine input terms. Lanes add neighbors first.
The CPU's ordinary product keeps its existing order. The Vulkan expert tests and the CUDA warp tests
compare every output byte with the scalar fused reduction, using plain scales and biases as the reference
for both plain and paletted records.

`rheon-quant-mlx::fused::task` defines the word layout of each indirect task. It identifies the record,
its three projections, the input row, pick weight and destination.
Stored and paletted pairs can coexist. Check offsets against the lease before recording.
The scalar SwiGLU functions shared with backend tests live in `rheon-layers::ffn::scalar`.

### Weight arithmetic in Replay

Two things decide a product row's bits:

- **Weight arithmetic:** whether each weight is rounded to the product's type (after promotion: `f32` with `bf16` scales and `f32`
  activations) before it is used.
- **Reduction:** how terms are grouped and added, whether scale and bias are factored out of a group, and whether partial sums are
  rounded, as where a product is split.

rheon declares the first; the second is matched within the CPU's tolerance, so exact replay of a split product isn't promised.

- **Declared per logical product and chunk.** A logical chunk is consecutive rows of one sequence that the architecture treats as one:
  a prompt chunk, or a single decoded or verified row. The architecture resolves each distinct product of a chunk on its own (stacked
  gate and up, down, each attention projection, each per-head map, the head). Batching sequences or moving work to another rank keeps
  each chunk's choices.
- **Experts** are resolved against the intact chunk (sorted or not, picks per expert, gate, up and down apart), and each expert's rows
  keep that choice through every split.
- **Carried as values.** `Linear` takes one `WeightArithmetic` for all rows of a call; families with several products take one each
  (`SwigluWeights<WeightArithmetic>`, `LatentArithmetic`, `DeltaArithmetic`); expert blocks hold a `RecordArithmetic`, one choice per
  matrix of a record, in record order, without knowing what the matrices mean.
- **Chosen before work is split or fused.** The plan holds each block's choices; a pass that splits or fuses a block copies them, and
  `Lower::accepts` and `Architecture::accepts` refuse a plan whose choices differ from the model's before anything is encoded.

A model on the decoder gives its choices for a step's shape (`rheon_decoder::Model::arithmetic`): each feed-forward part's, each layer
of routed experts', and the join's of the layer that guesses, as stored by default. The decoder plans with them, and its `accepts`
checks them after expert parallelism's rewrites. GLM-5's replays store every product's weights, whatever the step; from how many rows
MLX rounds them instead is [a record](../benchmarks/backends/mlx-weight-switches.md).

## Vulkan expert serving

On Linux, `rheon-backend-vulkan` runs `MoeExperts<Swiglu, Affine>` for a serving rank. The routing rank
combines the per-pick results. In local inference the backend also combines picks. The backend uses the
shared affine task layout and the in-order stream queue. Its worker blocks on an empty queue.

Build with `cargo build --release -p rheon-backend-vulkan`. The build host needs Python 3,
`glslangValidator` and SPIRV-Tools with `SPV_KHR_fma` support.

- **Selection.** Count integrated and discrete GPUs from zero in Vulkan enumeration order.
  Select before testing features. A missing index or an unsupported device fails that request.
  Keep the selected GPU's index, UUID, name, type, vendor and device IDs, driver name and
  API and driver versions with the open device. Ordinals can change between runs. Report versions as raw Vulkan integers.
- **Device.** Load Vulkan at runtime. Check buffer device addresses, a compute queue, coherent host-visible
  memory and the shader's integer widths, storage, subgroup operations and size requirements. Require
  FP32 denormal and signed-zero/Inf/NaN preservation, nearest-even rounding and
  [fused multiply-add](https://docs.vulkan.org/refpages/latest/refpages/source/VK_KHR_shader_fma.html)
  (`shaderFmaFloat32`). Use `OpFmaKHR` for fused operations and prevent contraction elsewhere.
  Validate SPIR-V at build time. Create pipelines once per device.
- **Records.** Suballocate aligned slots from mapped buffers within the device’s allocation and size limits.
  Small pooled allocations occupy separate 64-byte cache lines. Prefer host-cached coherent memory for replies. Check device health after acquiring host access.
  Give the backend its own `Reads::key`. A task supplies the device address of its leased slot,
  each matrix's part offsets, group size and palette width, the input row, the pick weight
  and the output position. A single call can mix stored and paletted scales and biases. Validate each
  matrix against its layout and lease, including the extent and alignment of every shader load. Validate
  index arithmetic and scratch ranges before recording. Tile large requests to fit scratch, buffer and
  dispatch limits, keeping output positions global. Dimensions, picks and layouts come from the request and catalog.
- **Blocks.** A store may divide its own memory (`Blocks`), as for an [arena](experts.md#packed-slots). A block is one mapped buffer,
  as large as the device allows less what aligns it to 16 KiB on the host, all of it cleared by several threads when it is made, so that
  first loads don't wait for its pages, unless the system has taken them since. Shaders read parts by address, so a part costs a call nothing to bind. Memory of another coherent type
  serves where the preferred one has no room.
- **Execution.** Prepare the row terms, project gate and up, apply the activation and prepare its terms,
  then project down. One submission can run all four stages, with dependencies between stages and a final
  dependency for host reads. The result is a vector per pick in the requested order. The first path reads
  4-bit affine weights with BF16 scales, biases and rows. It follows the format's `Fused` order and the
  requested clamp, BF16 SiLU lookup and pick weighting. Changing tiles must preserve these bytes.
- **Grouped products.** Set `Vulkan::with_min_picks_per_tile` to the measured minimum average
  number of picks per eight-pick tile on its device. Omit it for the original path. Within each window,
  split each expert's picks into consecutive tiles, keeping even a partial tile within one record and one
  lease. Choose grouping when the window's pick count divided by its tile count reaches the setting and
  the narrower output stripes and scalar weight indices fit the device and shader limits. Otherwise use
  the original path. Select all four stages together because the two paths lay out row terms differently.
  For each eight-lane subgroup, store the first four terms of each lane together, then the last four.
  Each vector load then reads contiguous values across the subgroup. The 32 sums follow the 256 terms.
  A grouped projection shares the weights across picks. Four eight-lane subgroups form the same 32-lane
  reduction tree, with a workgroup barrier before the last two levels. Padded lanes never write results.
- **Submission.** Use the [shared queue](#gpu-queues-rheon-queue) for waits, grants and completion order.
  Register every indirect record read by range. Wait on loads and retain all leases in the batch.
  Share one compute queue across workers. Serialize host access and start each submission with a
  memory barrier covering prior compute writes and subsequent compute reads and writes. Repeat the
  barrier between commands and before reusing scratch across tiles. Use grants for conflicts across workers.
  `Command::encode` records into the pending part. `Stream::record` submits it with a fence. The worker
  calls `record` even after an encoding error, so mark a failed part for discard. Never carry pending
  commands over after an error or unwind.
- **Lifetime.** Keep task tables, scratch and command buffers private to outstanding work. The fence event
  takes ownership of a submission and its exclusive command pool only on success. Before calling the
  driver, the stream retains the submission as potentially live. If submit fails or unwinds, the stream
  still owns it. Synchronization discards unsubmitted recordings and drains the queue before recycling
  any potentially live submission. Quarantine all its resources and the parent device if the drain fails.
  An event with unknown completion also quarantines its resources. The shared queue fails
  device health after leaving the submission guard and retains the commands and memory. Check health
  under the host access grant before using mapped bytes. The GPU must never rely on a batch lease alone.
- **Short submissions.** A caller may request `vulkan.i915_wait=true` after measuring its device.
  Off by default. Device creation precedes settings, so enable the external memory extensions on capable
  devices even when the hint is off. Only an opted-in backend opens a render node and exports its own
  dedicated activation table, which never enters the buffer cache. A zero-timeout wait on i915 can
  encourage earlier frequency scaling between bursts. Apply it only when every input span in the submission
  has at most two rows. The [render device](https://docs.vulkan.org/refpages/latest/refpages/source/VkPhysicalDeviceDrmPropertiesEXT.html)
  must match the Vulkan GPU and support DMA-BUF export of the table. Use a private DRM file for the imported
  handle. Missing support falls back to ordinary Vulkan. Device loss during export, allocation or
  submission closes every queue sharing the device. The wait is advisory, may cost power and provides
  no synchronization guarantee. Only the Vulkan fence establishes completion. No shader or arithmetic changes.
- **Qualification.** Compare per-pick bytes with the scalar fused order for changing routes, mixed layouts, tail tiles and
  recycled slots. Exercise failed loads, in-flight reuse and separate queues. Check that recording or fence
  failures cannot cause a later part to submit discarded work or reuse live resources.

## Vulkan forward inference

The Linux serving device can also run a decoder. Forward work uses the existing
`rheon-layers` traits, weight layouts, cache rows and arithmetic profiles. The backend
has no model-specific entry points. See [the hardware checks](../status.md#gpu-correctness) for tested paths.

### Recording and execution

A command records either an expert call or a compute dispatch. Both share a queue, allocation
grants, barriers and fence. A dispatch selects a pipeline and carries its push constants,
workgroup counts and read or write access to each allocation. Retain indirect operands and
scratch through completion. A failure while recording a composite operation rolls back
the whole operation. Reject foreign devices, unsupported formats and invalid ranges before
submission. Check offsets and extents before narrowing. Divide large workloads across
dispatches within the device limits or use a strided grid. Split only between independent
outputs. Each output has one writer. Keep reduction order fixed for the shape and
require a fixed subgroup size when a reduction depends on it. The shared layout reserves
up to 128 bytes for push constants. Larger argument tables live in retained buffers.

Retain the expert device minimum initially (including eight-lane subgroups and
shader FMA). Other subgroup sizes need separately qualified expert kernels. `Backend::inference(index)` checks every forward pipeline at startup.
`Backend::on(index)` loads just the expert pipelines and prepares others on first use.
Use one mapped coherent allocation per matrix part. A part exceeding the compatible heap or buffer limit fails at load.
Begin with a separate buffer per cache step and copy rows as required by the state owner.
Query optional storage features and enable those supported at device creation. Report
missing capabilities at preparation when known, otherwise when recording the operation.
Distinguish an unsupported capability, a mismatched operand and a foreign device
(contract error). Optional forward requirements
such as 16-bit buffer storage apply only to the kernels that use them. A device that can
serve experts keeps that ability. The short-submission hint applies only to eligible
expert work. Dispatches carry a kernel identifier, never a foreign pipeline handle.
Check device identity for all buffers, including indirect reads and host checks.
Use compute copies with the existing compute barriers. Forward pipelines use at
most 128 invocations per workgroup and 16 KiB of shared memory. Create them only
when their storage features are enabled. Use 16-bit stores for individual BF16
outputs and byte stores for byte copies. Refuse a missing width before recording.
No host read of a queued result may race the writer. For an index computed on
device, check its bounds before dereferencing it and propagate invalid data as a failed
completion. Preserve the state owner's commit and discard rules.

Use the worker's existing host checks. Parameterize the shared batch and queue by
their check type, defaulting to no checks. A check splits a batch and runs only after
preceding parts finish successfully and release their grants. Check tokens on a private
snapshot and gather from that same snapshot. For device-produced picks, guard the
loads in the shader and have a check read a private error flag before consumers run.
Invalid input fails the batch and skips later commands. Driver wait failures
take the unknown-completion path. Test recovery with a subsequent valid batch.
This costs a host wait for coefficients and checked indices. Measure any change
to defer guarded checks until batch completion against that baseline.

### Arithmetic and coverage

Use Native for whole models. Index scoring also supports the staged Replay order
used by the layer fixtures. Refuse unsupported Replay arithmetic explicitly. Make no new
`Exact*` claims before device tests. Form rotation angles in f32 including long positions.
Use the CPU rule for coefficients, f64 sine and cosine rounded to f32. Use the shared BF16 SiLU
table where applicable. For f32 exponential and derived functions use explicit range
reduction, check exceptional values separately and compare with the host on held-out
inputs. Target relative error at most 2e-6 for normal exp results and absolute error
at most 2e-6 for bounded sigmoid and tanh. Keep the existing layer and family bounds. The following operations
use an FMA remainder to correct native division.

- Row RMS and layer normalization, the RMS gradient and the hyper-connection split correct the mean
  square, the square root and its reciprocal separately. Layer normalization still uses native division for the mean.
- Hyper-connection mixing corrects softmax and normalization ratios. Stream gates correct the sigmoid reciprocal.
- Block quantization corrects the scale for `Nearest` and the input codes for both scale rules. `PowerUp`
  keeps its multiplication by a reciprocal. These rounding points matter at ties.

Attention, routing and the dot product and key normalization in stream gates still use native division.
CPU agreement is specific to the tested operations and fixtures.

- Dense products accept stored weight types independently of activation precision. Keep
  accumulators wide through any bias and round at the declared output. Validate matrix shapes and record the three projections and activation
  atomically with uninitialized scratch. Reuse the layer's plain residual exit
  and atomic step. Row copies and embedding gathers preserve the requested bytes and ordering.
- Rotate and read cache rows using their logical positions, causal bounds and windows.
  Keep attention reduction order independent of the rows in the submission. The wide
  read compensates the sum of weighted values. On overflow from finite inputs, halve
  the accumulator and subsequent terms together. Bound the final mean by the largest
  finite value if undoing the scale overflows. Infinite value inputs stay infinite
  unless a product or sum yields NaN. Use the
  selected profile's score, weight and output rounding. Respect the layer's tie and
  nonfinite rules for token selection.
- Quantized products distinguish stored, rounded and fused arithmetic. Follow the shared
  fused affine reduction for the supported packed layouts. Group only compatible rows.
  Keep complete resident routes on device, retain the recorded leases and combine in the
  requested order. Keep the checks on expert record packing and arithmetic separate from general
  matrix reads. Keep a single affine expert implementation. Use the existing fast path for
  eligible fused records and general expert steps for other supported layouts.
  Choose direct reads by operation and arithmetic. Decode other supported layouts
  with the format's decoder. Replace the local combine refusal with a reduction
  over completed picks. The serving path still returns individual picks.
  The Vulkan facade already enables `quant-mlx`. Wire optional small-float formats
  through the facade's `quant-fp` feature.
- Recurrent state, latent reads, indexed selection, specialized embeddings and residuals
  follow the corresponding layer contracts. Preserve the profile's block rounding, head
  order and the states read by each sequence across cuts and forks. For long index
  rows, sort separate runs, then merge pairs up to the requested count. Apply place
  order only to the final list. Score ties use the original place throughout.

### Qualification

The [device and software checks](../../crates/rheon-backend-vulkan/README.md)
exercise the same layer fixtures. `Projection::Scalar` is the dense control. Pairing
rows reuses each weight and pairing output channels reuses each activation. Both
preserve the input reduction order and handle a final odd element separately.

Check dense products, gathers, copies, the shared norm and feed contracts and plain
residuals first. Add rotation, attention and token checks with the first dense device
fixture. Follow with layout, routing and combine comparisons, then the recurrent,
indexed and multi-stream fixtures. Keep the last comparison between control and
opt-in variants on the same inputs.

Use Native in the existing family device fixtures, including families that default
to Replay. Exercise the Rust backend directly. Standalone CLI selection is separate. Check CPU reference bounds, exact selections on
identical scores and row bytes across cuts and mixed batches. Check odd widths, tails,
empty inputs, arena reuse, invalid picks and failed batches. Numerical promises apply
only to the paths exercised on hardware. Keep alternative schedules opt-in until measured
on matched inputs with the same arithmetic.

Build the production SPIR-V twice and compare validated modules. CPU stand-ins exercise
fixtures. Software Vulkan checks dispatch and data movement in a separate build when
the driver cannot run the production shaders. Record every difference in arithmetic and
device selection. Only the isolated diagnostic source copy admits a software adapter.
Keep its patched shader build and binaries in a separate target directory. Software shaders use
`GLSL.std.450 Fma`, which can split the multiply and add. Keep `DenormPreserve` when the CPU adapter
advertises `shaderDenormPreserveFloat32`. Otherwise report the tests that require it as unsupported.
Ordinary cases retain their exact comparisons. Hardware always runs both sets.
Check the unmodified modules on the selected physical device before
claiming a driver, precision or speed result.
