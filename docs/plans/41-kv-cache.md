# Composable KV caches

Tracked in [#346](https://github.com/cylewitruk/rheon/issues/346).

Long conversations grow attention state even when a layer reads only a few old entries per token. A fork can keep a large
allocation alive for a small shared prefix. Both are reasons to change where rheon keeps the rows. The model still owns
what each row means, which rows a query reads, and the arithmetic that consumes them.

Keep resident storage as the default and reference. Build paging for growth and sharing independently of the
[decision on NVMe](#deciding-whether-to-build-file-backing). All three configurations use the same state and attention
contracts. Choose placement per tensor within a source. An index can scan resident keys while the entries it selects
live on disk.

## What a layer asks for

A **source** is a sequence of entries with stable logical positions and one or more typed tensors. Its writer supplies the
schema and advances its visible length. A position can count tokens, completed groups or another unit defined by the
writer. Two layers that share a source name the same state through the existing state uses. A checkpoint or fork identifies
which version of that state is visible. A new mixer can supply its own sources and reads without registering a family
with the cache. A recurrent-only mixer needs no KV store.

| Owner | Contract |
| ---- | ---- |
| State writer | Declares the tensors, writes the step's entries, and identifies the accepted prefix when publishing. Keeps unfinished groups and any recurrent state needed to continue. |
| Attention or index | Requests logical ranges or picks in each source. The reader defines the shape, including picks shared by heads or separate per key head. Owns causal visibility, source order, pick order, empty slots, rounding and reduction order. A backend can produce and consume picks on the device. |
| Cache | Resolves the requested entries to readable storage and retains them through the consuming batch. May deduplicate or reorder transfers. The consumer sees its original slots, including padding and repeated uses. |
| Transfer implementation | Moves byte ranges between the selected tiers. Reports readiness or failure and retains the source and destination until work finishes. A backend can order the consuming batch after readiness. |

For resident tensors, use today's `CacheRows` and fused kernels directly. For paged tensors, add a paged read operand in
`rheon-layers`' `attn` module: pool buffers, a versioned logical-page table, first visible entry, page geometry and the step's
visible tail. One source has a common row numbering. Each tensor has its own physical location, width and tier.
The kernel translates original picks or ranges through the table and splits reductions at the same **logical** slots as
resident. This avoids a per-pick remapping buffer and concatenating all pages for each read (Metal's `together` copies
disjoint views). A mixed call uses one operand form across its tensors. Resident tensors supply direct extents
(including staged rows), paged tensors supply tables, and one kernel combines all sources in the original reduction.
An entirely resident call keeps its existing path. Upload changed table entries only. A table view remains stable until all batches that use it finish.

An exact selection becomes actionable when its producer finishes. A later consumer can start its reads early.
An architecture may also supply a superset or a prediction as a hint. The cache may warm some, all or none of those
pages. Attention always resolves its actual read, including misses. The store translates logical hints to page
identities. Share hint handling with expert prefetch where the semantics agree. Today's `Hinted` is specific to
expert stores, and may go ([#138](https://github.com/cylewitruk/rheon/issues/138)). MFlashKV gives I/O a head start with a
trained selector and demonstrates batched accelerator-issued transfers. A model's lead time, selection-block size and a device's I/O
alignment are independent inputs here. [MFlashKV paper, §§5–7](https://arxiv.org/abs/2612.09588v1) · [I/O engine](https://github.com/MiniMax-AI/MFlashKV)

## Three configurations

| Configuration | Append and read | Where it pays |
| ---- | ---- | ---- |
| Resident | Keep each tensor in the current growing backend buffers. Append through the staged state and pass the same row ranges to the existing kernels. | Baseline for one growing sequence, dense scans, short windows and hot indexes. No page lookup or transfer on the read path. |
| Paged resident | Append to a writable tail and keep completed pages in a backend pool. A branch shares immutable pages and gets its own tail when it diverges. Map ranges or picks across page boundaries. | Growth and divergent appends after a rewind can retain the prefix in place. Forks and uneven sequence lengths can share or release smaller allocations. |
| Paged with NVMe backing | Use the same logical page map. Write sealed pages to extents in a local file, keep a budgeted resident set and fetch missing pages in batches. A clean backed page can be evicted immediately after its last reader finishes. | Long histories with locality between reads. For dense attention the pool must hold one query's whole visible range across its sources. Sharing capacity across histories or layers may still pay. |

### Why page a single sequence

The single-sequence scheduler keeps up to eight saved points by default at `8b0462a`. Restoring one shares its
buffers. On the next append, if a later live handle still reaches into the space needed on Metal, `alloc_after`
fails and [`Grown`](../../crates/rheon-states/src/grown.rs) moves the retained rows. Growing past the end of a slab
also needs both allocations during the copy. [Rows in place](../design/backends.md#what-every-backend-provides) describes the fast path when room is free.
Pages avoid moving the whole prefix in both cases, even without explicit forks. Measure copy bytes, peak memory and
the cost of indirection on an uninterrupted decode and on continuations from earlier points.

### Page geometry

| Unit | Chosen by |
| ---- | ---- |
| Selection block | The model's read rule |
| Logical page | The store, balancing locality, tail waste and table size per tensor |
| Backend allocation | The backend, packing many independently leased slots where needed |
| Transfer extent | The I/O path, aligning ranges and coalescing adjacent requests |

Choose layout, backing, resident budget and replacement policy independently of the model name. Start file-backed reads
with recency-based replacement of evictable pages. Derive transfer extents from row widths, page geometry and device
alignment. A picked block may cross pages, and several picks may share one page. Read a page once per outstanding miss
and map all waiters back to their own slots. A later accelerator-issued or remote transfer plugs in below that mapping.

### From the builder to the plan

The [builder](../design/composition.md#builder) resolves placement once per rank from source schemas, settings and
topology when available. Do this before the family loader constructs the first sequence in `Loaded`. Give the state constructor and
the storage pass the same store context. Give `Architecture::plan` a read-only description through `PlanCtx`, keyed by
state, row group (raw or completed where applicable) and tensor. Shared readers use the writer's keys. Direct engine
construction takes the same description, with resident storage as the default.

The description says which operands are direct, paged or require fetching, and which read forms the backend supports.
Pool handles, physical slots and momentary hit sets stay in the store. A reusable plan is specific to the description
and step shape. Changing residency alone reuses it.

- Direct reads keep the existing stage. Paged resident reads use the paged operand in one stage.
- For a fetch, the architecture exposes selection and consumption. The storage pass supplies resolution and schedules
  transfers through the [step roles and pass landings](../design/execution.md#planned-attention-stages-for-tiered-storage).
  Declare each tensor at its first reader. For example, an index scanning backed keys needs a range resolved **before**
  selection. The resulting picks determine the later fetch of entries. Reuse shared picks already produced in the step.

### Physical page ownership

A slot has one filling writer or any number of readers of a ready generation. The store reserves the slot before I/O,
keeps it private until success, and holds it through the last transfer and consuming batch. Concurrent requests for a
page being filled share its completion. On failure wake all waiters with the error and discard the partial contents.

Independent buffers suffice for a CPU prototype or coarse pages where the kernel can address them. With 4 KiB
tensor pages, 20 GiB would take 5,242,880 buffers if fully resident. Qualify packed regions before small-page device
runs and step 3. Extend the backend's allocation handles. On Metal, `alloc_with_room` and `alloc_after` already share
one memory, but [`Reach`](../../crates/rheon-core/src/host.rs) tracks ends for appends. Reusing an interior slot
requires tracking its users independently.

A region lease excludes overlapping writes and permits filling one region while another is read. An offset alone
cannot narrow an allocation-wide writer or `DeviceBuffer::in_use`. Keep the allocation alive through all leases and
recycle each region only after its last user finishes. Apply the same rule to in-flight page-table updates.

### Paying for a read

The storage pass adds no host landing for resident or paged resident reads. Resolve host-known ranges directly. For
device picks, mark a possible landing during cut preparation. Decide whether to skip it in execution order, at the
boundary before each Resolve. If the entire eligible range is resident and can be pinned under the admission rule
below, retain that range through the consumer. Otherwise land the compact list of **requested** logical page IDs.
An all-hit list can still cost a host round trip.

Compaction depends only on the selection, so eviction in flight is harmless. Under the pool lock, look up the current
mapping, reserve all missing slots and pin the hits as one operation. On insufficient capacity release the lock without
holding a partial set. Issue reads outside the lock. An independent worker signals `Backend::host_completion`.
Order the consumer with `Batch::wait` and retain leases with `Batch::keep`. Submit any prerequisite device upload
before its dependent wait or gate submission on the host. Accelerator-issued I/O can consume the compact list directly.

### Budget and admission

At build, bound the simultaneous read set across all sources from page geometry, visible ranges and the maximum
number of pages the picks can touch. Recheck the admitted mix as context and batch grow. Count shared physical
allocations once, including on unified memory. Include tables, resident indexes, writable tails, staged outputs,
outstanding segments, read scratch and dirty writeback.

Until runtime [topology](../design/overview.md) and [host budgets](02-plain-engine.md#memory) are built, supply
pool limits and any backing location explicitly per rank. Check each pool locally and report the sum. Sizing pools
against all other allocations waits for plan 2. Admitting or delaying helpers against the combined peak belongs to
helpers ([plan 50](50-shared-engine.md#memory)). Neither is needed to page a single sequence.

**Earlier consumers have first claim.** Admit reads in consumption order. A later hint can warm evictable pages.
An early fetch or range pin may use only capacity left after reserving the outstanding needs of every earlier consumer
in each affected pool. Where those needs are unknown, defer the pin. Under pressure, submit a ready segment so its
pins can retire, or wait for independent work already in flight. A checkpoint keeps the logical page alive and lets
the store evict its clean physical copy.

### Prefill in query tiles

Sparse queries in one prompt chunk can collectively touch the whole history. If their union exceeds the pool, group
consecutive queries into tiles whose distinct pages fit across all tensors and heads. Plan tile boundaries using a
conservative bound, then deduplicate the actual pages within each tile. When the bound exceeds the pool even for
one query, check that query's actual set before reporting a shortfall. Prepare state and picks once for the chunk.
Resolve and consume each tile into its original output rows, submitting between tiles when capacity must be reused.
Keep causal positions, original call shape for arithmetic selection, all source slots and each query's full reduction.
Publish the chunk once, after all tiles succeed.

The first kernels need one query's complete read set. If even one query cannot fit, report its required capacity.
Splitting a single reduction would need a separate contract for carrying partially filled reduction blocks.

## Across existing models

These are qualification cases. The cache sees source schemas and read requests in each case.

| Path | Resident reference | Paged resident | With NVMe backing |
| ---- | ---- | ---- | ---- |
| Qwen4 indexed grouped attention | Pick complete blocks from pooled keys and read the selected K/V rows by position, plus the visible tail. | Map each logical block to its K and V spans. The index's block size is independent of page size. | First capacity experiment. Back historical K/V, keep pooled keys and the tail resident. Selection and consumption share a layer, so a cold demand miss stalls attention. |
| GLM-5 sparse latent attention | Keep latent rows in their native form, with pooled index keys and the unfinished block. Its read keeps the order of its ranked picks ([ready-made](../design/ready-made.md#reading-the-past)). | Map selected latent rows to pages. Preserve the dense read within budget and the tail rule. | Keep pooled keys and the working tail hot. Same-layer misses stall here too. Backed rows are read through its [shared parts](../design/ready-made.md#reading-the-past). |
| DeepSeek-V4.1 | Read a recent window and selected source entries in one softmax. Layers can share entries, index keys and picks. Grouped sources also keep unfinished compression state. | Address window rows and source entries in their own units. Preserve both source order and empty slots, including where a reduction block straddles the sources. | Keep the window, index and unfinished group resident. Back completed entries once per shared source. Compare demand reads, reuse of earlier exact picks and candidate prefetch. |
| Dense or windowed grouped attention, including Qwen3.5's full-attention layers | Read the visible range. Delta layers keep their own recurrent state. | Use the same range across page boundaries. A bounded window can release rows once every reader and saved point is past them. | Fetch known ranges ahead. A dense query must fit its whole range. Cycling layers of one history through a pool can cost a full scan per layer per token. A resident window needs no disk read. |

The [attention choices](../design/ready-made.md), [Qwen4's index](../design/crates.md#layer-families) and
[DeepSeek-V4.1's layers](../../crates/rheon-arch-deepseek4/docs/the-checkpoint.md#its-settings) describe the family arithmetic and fixtures.
Model-defined compression is part of the stored bytes. Changing their precision belongs to the separate
work on changes to answers ([#163](https://github.com/cylewitruk/rheon/issues/163)).

### Deciding whether to build file backing

After step 1, run **2a** alongside paging. Start with Qwen4-35B-A3B for its potential memory saving. At
[its checkpoint's shapes](../../crates/rheon-arch-qwen4/docs/one-host-and-two.md#the-checkpoint), ten attention layers each keep two 256-wide
heads of both K and V in `bf16`. That is 20 KiB per token, 20 GiB at 1,048,576 tokens, excluding the 640 MiB of pooled keys scanned there.
For comparison, [plan 4](04-turns-and-prefixes.md#what-a-point-costs) estimates 1.2 GB for GLM-5.3-Flash at 100,000 tokens.
DeepSeek-V4.1's decoded entries take
[3.125 GiB](../../crates/rheon-arch-deepseek4/docs/the-checkpoint.md#what-a-row-reads-and-a-sequence-keeps) **including** index keys at
1,048,576 tokens. Compare the bytes actually eligible for eviction at matched lengths and concurrency.

A Qwen4 row reads up to 2,048 selected rows plus three tail rows per attention layer. Four rows take 4 KiB
each of K and V. If all 512 selected blocks per layer miss, the ten layers need 40 MiB of useful historical data
per token. At an illustrative 5 GiB/s that alone takes 7.8 ms without overlap, before alignment, queueing or
synchronization. These are size and time estimates. Measure reuse between tokens and the latency left after overlap.

1. Record real Qwen4 and GLM-5 runs at several lengths across prompts, warm decode and divergent continuations.
   Capture ordered per-source reads, visible lengths, writes, version lifetimes and when selections become available.
   Collect traces in diagnostic runs. Disable recording for all timing comparisons, including the landing control.
2. Replay those traces over page sizes, pool budgets and replacement rules. Count distinct pages, reuse distances,
   misses, dirty evictions, aligned bytes and repeated reads across tiles. Replay the resulting I/O on the target
   storage, alone and beside expert reads. Separate simulated occupancy and projected stalls from measured I/O.
3. Pair resident runs with and without a forced empty landing per attention layer. Count actual waits.
   The [record of the route on the device](../../crates/rheon-arch-qwen4/docs/route-on-the-device.md) has the whole resident route path without this
   control. The difference estimates
   synchronization overhead. Measure compaction, readback and split kernels separately once built.

#### Recording GLM-5 reads

Keep the resident op fused. Check the trace on CPU fixtures against the row IDs that
[`Op::choose`](../../crates/rheon-backend-cpu/src/attn.rs) passes to attention. Trace the first real checkpoint on
Metal. Copy the ranked block IDs returned by [`Layer::choose`](../../crates/rheon-backend-metal/src/attn.rs) into
dedicated trace storage in the same batch before the scratch lanes are reused. After device qualification, capture
CUDA's [`Backend::choose`](../../crates/rheon-backend-cuda/src/latent.rs) output the same way.

Record dense ranges and unfinished tails too. Check that expanding the trace reproduces the reader's exact row
order. Read device traces after batch completion without adding a host landing per layer. With recording off,
verify that tracing adds no allocations, copies or synchronization.

#### Performance targets

Apply these initial targets per workload and backend after checking bitwise equality on qualified paths.

| Comparison | Target |
| ---- | ---- |
| Resident against the engine before step 1 | ≤1% decode overhead and within run-to-run noise |
| Paged resident against resident, same context | ≤5% warm decode overhead |
| Backed against paged resident, same KV memory budget and concurrency | At least twice as many usable history tokens, including the cost of tables, staging and pinned memory in the budget |
| Backed against paged resident, same context where both fit | Warm time per token increases by ≤15% at the median and ≤25% at p95 |

Investigate and remove reproducible resident regressions before landing step 1. Paging stays opt-in even when
it meets its target. Above 5% overhead, recommend resident for that workload, report memory savings alongside the slowdown
and profile the overhead. Measure uninterrupted decode and rewinds separately. Consider automatic selection only
where qualified runs show a benefit.

Use the traces and empty landings to project the cost against resident while paging is being built. Check the
projection against step 2 before starting 2b. If backing falls short of doubling usable history, reconsider
the investment. If either latency target is missed, recommend backing only where the extra
capacity justifies the cost. Where only backing fits, report throughput and latency against the workload's needs.
Proceed to 2b–4 only if the maintainer accepts the evidence for a workload and budget, including shared-disk
contention. Otherwise ship paging independently and record what would change the decision. Verify the projections
end to end in step 3.

#### Early fetch experiment

In [DeepSeek-V4.1](../../crates/rheon-arch-deepseek4/docs/the-checkpoint.md#its-settings) at `8b0462a`, layer 20 keeps up to 2,048
blocks of eight entries. Layers 24, 28, 32 and 36 pick up to 512 entries each inside that mask. This gives
4–16 layers of lead time but up to 16,384 candidates. Compare fetching on demand, reusing exact picks and warming
candidate pages within spare capacity. Count unused bytes, displaced hits and exposed waits. Preserve the actual
selection in every arm.

## Publication, forks and I/O failure

Follow the existing [sequence lifecycle](../design/execution.md#sequence-state). A step can read its own staged rows
where causal visibility allows. Other branches see only committed versions. Publish the accepted prefix across all states
once the step succeeds. If the state requests replay, restore the pre-step point and replay the accepted tokens. A partial
accept inside a page or compression group must leave the next append with exactly the resident path's tail state.

A checkpoint retains a shared immutable root of **logical page identities** and a tail descriptor per tensor. Resolve
those identities against current residency on each read. A checkpoint cannot preserve a stale physical slot number. Taking a point costs work per
tensor, independent of history length. An append changes only the affected table chunks. A step owns identifiable writable
buffers for new rows, including a partial tail; keep committed slabs out of `State::buffers` and its buffer-ID and
`settled` checks. Bind the private tail with sealed pages for reads of this step. On seal, place its accepted bytes in an
already reserved slot (or transfer ownership of a compatible allocation). Count any copies and reserve their scratch.
Prepare candidate pages during encoding. After completion, publishing a partial acceptance selects a prepared prefix
and releases the surplus. It needs no allocation or I/O that could fail.
A fork inside a page can share the immutable prefix and copy at most the diverging tail on write. Diverging appends cannot overwrite bytes visible
to another point. Retain mappings, physical slots and file extents until their last reader or transfer finishes, including
after cancellation. A write in progress retains the authoritative resident bytes until completion. A failed or short write
leaves that copy usable; a failed or short read never marks its destination ready. If failed writeback prevents a reservation,
return the I/O error to admission; a dirty page always retains an authoritative copy. Fail the affected step before publication;
a retry starts from the same committed point. Reclaim extents after the last version and in-flight reference release them.

### Backing file lifetime

The engine creates a private temporary file on the rank's chosen storage device. Take the directory from topology
or the explicit rank setting. Generate names inside it and make the directory and file owner-only from creation,
as for saved conversations ([#161](https://github.com/cylewitruk/rheon/issues/161)). Only save/load creates restartable
conversations.

Prefer an anonymous or immediately unlinked file. The last close releases it even after a crash. For named files,
serialize creation and cleanup, hold an exclusive ownership lock for the file's lifetime, drain transfers and
remove the file on shutdown. On startup the store skips locked files and removes abandoned files in its own
directory only after acquiring their locks. Never resume from them. Report a
full disk on creation or extension. On writeback keep the authoritative copy and surface the error to blocked
admission as above.

## Code and order of work

Thread the storage type from the mixer's associated state down to the shared row leaf. Proposed `Rows<S = Resident>`
uses `Grown` for its resident implementation; `Pooled<S>` uses the same leaf for raw and completed groups. Existing
`Both`, `Either` and `Paired` compose states. GLM's standalone sequence uses the same row storage for latent and pooled
data; adapt its bounded key/gate tails with fixtures for replay and partial acceptance. Preserve the existing
`state()` constructors and resident type aliases. Training keeps the [`StateBack` implementation](../../crates/rheon-states/src/rows.rs)
for `Rows<Resident>`, including its per-tensor written gradients. Qualify backward and replay over other stores
separately under [plan 35](35-backward.md).

Give the builder a typed store choice defaulting to resident. The selected family loader constructs the matching model
and first state together. Pass the context alongside the model parameters to a store-aware sequence constructor.
Initialize the row leaves with a cloneable handle to the shared pool, budget and file. `stage` reaches them through
kept state, and `kept` only publishes reserved storage. Add an opt-in initializer for
composed states so recurrent-only and external states can use today's `State::empty`. Keep pool identity out of
`State::Params` equality and model configuration. Restore checks both model/parameter identity and the identity of the
store context that owns a paged checkpoint. Forks inherit that context. Test two stores with identical model parameters.
A resident specialization uses an empty context. A mixed installation
composes concrete stores as a typed sum, selecting a variant per tensor at construction outside the inner loops.
Declare required paged read and transfer operations as bounds on the selected implementation with diagnostics and
compile-fail doctests. A file-capable engine can choose different backing and budgets on different ranks.

This plan owns `rheon-kv-paged` for the page pool and `rheon-kv-ssd` for file backing, exposed through facade features.
Reuse batch lifetimes and completions. [Plan 35](35-backward.md) owns the shared keyed stores, replacement primitives,
range requests and direct `Reader` and `Writer`. If KV needs them first, deliver that part of plan 35 with step 3
and update both plans. KV owns page versions, admission, dirty eviction and extent lifetime. Keep expert-specific
keys and hints at the expert adapter. On a shared disk
use one bounded submission queue for both clients, with demand reads and writes needed to free slots ahead of speculative
reads and background writes. Make budgets per pool explicit and account for their sum per rank. Compare eager writeback
of sealed pages with deferred writeback under pressure, including bytes written for pages released without reuse.

| Step | Work | Evidence before moving on |
| ---- | ---- | ---- |
| 1. Resident | Factor logical reads and appends from `rheon-states` (`Rows`, `Pooled`, `Grown`), GLM-5's state and `rheon-layers`' `attn` module. Keep direct kernels. Record exact reads, including [GLM-5's fused choices](#recording-glm-5-reads), and check against fixtures. | Compare resident bytes, allocations and decode time with today's engine on qualified CPU and device paths. Check resident training gradients. |
| 2. Paged | After 1, build paging regardless of 2a. Add region ownership, builder choice and storage description in `PlanCtx`. Wire range, picked and multi-source reads into the attention families. | CPU first, then qualify devices per op. Check growth, rewinds, concurrent fills, GLM's ranked picks and DeepSeek's padded reductions. |
| 2a. Decide on NVMe | After 1, [replay reads and measure empty landings](#deciding-whether-to-build-file-backing). | Record the workload, budget, estimates, measurements and decision on 2b–4. |
| 2b. Plan and schedule a fetch | After 2 and a positive decision, implement Select, Resolve, Consume and the tile join over memory first. Validate operands and state uses. Add optional cuts and typed pass landings. Start with Qwen4. For backed GLM split pick/consume with fixed shapes and best-first order, keeping resident fused. | Whole, split and tiled calls give identical bytes on the CPU. Shared boundaries commit once. Abandonment releases pins. Actual landings stay within the reported bound. |
| 3. File-backed | With leased regions qualified, add host-issued batched I/O, bounded staging and admission in consumption order. Integrate with settings and the benchmark. Start with Qwen4 historical K/V. | Inject delayed, failed and short I/O, cancellation and repeated misses. Compare with paged resident at equal context and with equal memory budgets. |
| 4. Transfer alternatives | Try backend-specific direct or remote reads on a supported topology if measured stalls justify them. Keep policy, logical mapping and fixtures shared. | Compare with the file-backed path under the same picks, budgets and workload. Report the hardware and path actually exercised. |

## Checks and measurements

**Device baselines.** At rheon `8b0462a`, Metal reads up to four picked sources with `Wide` or supported 64-slot
`Blocks` forms. CUDA implements multi-source `Wide` and checks picks on the host inside the batch. Its device run is
pending at that revision. Qualify paged reads against the corresponding resident form on each device.
[Which kernel](../design/backends.md#which-kernel) and [CUDA](../design/backends.md#cuda-backend) have both.

- Plan the same model and shape with direct, paged and file-backed tensors. Check the stage graph, including a backed
  index before selection, shared picks and a resident-only layer in a mixed model. Vary hits without rebuilding the plan.
- In a two-slot pool, let a later read cover both resident pages while an earlier one misses. The earlier read must
  finish first and the later read must fetch any evicted page. At a shared cut, exercise both callbacks, then skip the
  storage landing and check that the model's callback still runs.
- Hold a read on one region while filling a disjoint region of the same allocation. Require progress before the read
  retires, delay an overlapping fill until it does, and check bytes after cancellation and reuse.
- Check private permissions at creation, shutdown with outstanding writes and cleanup after a crash alongside a live
  store. Fill the disk during creation, extension and writeback. Check that committed data stays readable.
- Give consecutive prompt queries disjoint picks that fit separately and overflow together. Compare with an untiled
  run in a larger pool. Fail the last tile and check that no state publishes. Also exercise one query over budget.
- Require bitwise equality of committed IDs, target logits and logical state tensor bytes against resident on qualified
  paths under the same model, mask, profile, backend and cuts. Check exact picks and slot order separately.
  Vary chunk cuts, page boundaries, partial groups, branch order, zero/partial/full acceptance and mixed sequence
  lengths. Exercise delayed completions after slot reuse is requested.
- Test an external source schema with shared readers and a recurrent-only layer. Emulate unequal budgets and different
  rank counts for placement; run local and remote transfer checks on their actual paths when available.
- Check step 2a's projections against the built path. Separate cold prefixes, warm decode, forked continuations
  and full-history scans. Report peak physical memory, backing bytes written, useful versus transferred bytes,
  page misses and time blocked after an exact selection becomes available.
  Sweep prompt chunk and tile sizes. Report distinct pages per query, tile and chunk, and repeated transfers across tiles.
  Count scheduler landings (including empty ones) separately from backend readbacks, bytes and time spent waiting for
  host validation. Count pins per token under the pool lock, time waiting for and holding it, table updates, tail
  waste, full-cache copies, dirty stalls and bytes copied on seal/fork.
  Include a long-context checkpoint on each speculative round to expose history-length work.
- Measure end to end on the same tokens, first with KV alone and then with experts reading from the same storage. Compare
  cold first-token latency, warm prompt throughput, median and p95 time per output token, and the context or concurrent
  histories that fit. Alternate repeated arms over a fixed decode window and report their spread. Record workload,
  model and rheon revisions, profile, backend, device class, cache warmth and budgets. Distinguish requested bytes
  from measured device traffic. Publish capacity gains alongside their latency cost.
