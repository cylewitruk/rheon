# Composable KV caches

Long conversations grow attention state even when a layer reads only a few old entries per token. A fork can keep a large
allocation alive for a small shared prefix. Both are reasons to change where rheon keeps the rows. The model still owns
what each row means, which rows a query reads, and the arithmetic that consumes them.

Build three configurations from the same state and attention contracts. Keep today's resident path as the default and
the reference. Qualify paging for sharing and allocation, then NVMe for capacity. Choose placement per tensor within a
source. DeepSeek, for instance, can keep the keys it scans resident while backing the entries those keys select on disk.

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
`rheon-layers-attn`: pool buffers, a versioned logical-page table, first visible entry, page geometry and the step's
visible tail. One source has a common row numbering. Each tensor has its own physical location, width and tier.
The kernel translates original picks or ranges through the table and splits reductions at the same **logical** slots as
resident. This avoids a per-pick remapping buffer and concatenating all pages for each read (Metal's `together` copies
disjoint views). A mixed call uses one operand form across its tensors. Resident tensors supply direct extents
(including staged rows), paged tensors supply tables, and one kernel combines all sources in the original reduction.
An entirely resident call keeps its existing path. Upload changed table entries only. A table view remains stable until all batches that use it finish.

An exact selection becomes actionable when its producer finishes. A later layer that already has those picks can start its
reads early. A same-layer selection may have to wait. An optional hint may warm pages, but attention always resolves its
actual read, including misses. Share the hint contract with expert prefetch where the semantics agree.
KV hints carry page identities. Today’s `Hinted` is specific to expert stores. MFlashKV gives I/O a head start with a
trained selector and demonstrates batched accelerator-issued transfers. A model's lead time, selection-block size and a device's I/O
alignment are independent inputs here. [MFlashKV paper, §§5–7](https://arxiv.org/abs/2612.09588v1) · [I/O engine](https://github.com/MiniMax-AI/MFlashKV)

## Three configurations

| Configuration | Append and read | Where it pays |
| ---- | ---- | ---- |
| Resident | Keep each tensor in the current growing backend buffers. Append through the staged state and pass the same row ranges to the existing kernels. | Baseline for one growing sequence, dense scans, short windows and hot indexes. No page lookup or transfer on the read path. |
| Paged resident | Append to a writable tail and keep completed pages in a backend pool. A branch shares immutable pages and gets its own tail when it diverges. Map ranges or picks across page boundaries. | Forks and uneven sequence lengths can share or release smaller allocations. Measure page-table traffic, partly filled pages and kernel cost against resident. |
| Paged with NVMe backing | Use the same logical page map. Write sealed pages to extents in a local file, keep a budgeted resident set and fetch missing pages in batches. A clean backed page can be evicted immediately after its last reader finishes. | Long-lived histories whose hot pages fit in memory. A dense scan that misses repeatedly can spend most of its time reading the file. Count that cost per token. |

Choose layout, backing, resident budget and replacement policy independently of the model name. Start file-backed reads
with recency-based replacement of evictable pages. Derive transfer extents from row widths, page geometry and device
alignment. A picked block may cross pages, and several picks may share one page. Read a page once per outstanding miss
and map all waiters back to their own slots. A later accelerator-issued or remote transfer plugs in below that mapping.

### From the builder to the plan

The [builder](../design/composition.md#builder) resolves placement once per rank from the source schemas, settings and
topology. Do this before the family loader constructs the first sequence in `Loaded`. Give the state constructor and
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

Start with independently owned backend buffers where the kernel can address them. To pack pages into one allocation,
require a backend capability for disjoint regions. Its leases exclude overlapping writes, track use per region and let
a fill proceed alongside a read of another region. The existing `DeviceBuffer::in_use` and writer can cover the entire
allocation. An offset alone gives no independent ownership. Keep the allocation alive through all its leases and
recycle a region only after its last user finishes. Apply the same rule to page-table updates visible to in-flight work.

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
outstanding segments, read scratch and dirty writeback. Use [plan 9's admission rules](09-helpers.md#memory) for helpers.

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
| GLM-5 sparse latent attention | Keep latent rows in their native form, with pooled index keys and the unfinished block. The latent op owns the order of its ranked reads. | Map selected latent rows to pages. Preserve the existing dense read within the selection budget and the model's tail rule. | Keep pooled keys and the working tail hot. Fetch the pages covering selected historical latent rows. First expose exact picks at the fused op boundary for this path, retaining the fused resident implementation. |
| DeepSeek-V4.1 | Read a recent window and selected source entries in one softmax. Layers can share entries, index keys and picks. Grouped sources also keep unfinished compression state. | Address window rows and source entries in their own units. Preserve both source order and empty slots, including where a reduction block straddles the sources. | Keep the window, index and unfinished group resident in the first experiment. Back completed entries once per shared source. Reuse an earlier layer's exact picks where available. |
| Qwen4 indexed grouped attention | Pick complete blocks from pooled keys and read the selected K/V rows by position, plus the visible tail. | Map each logical block to its K and V spans. The index's block size is independent of page size. | Keep pooled keys and the tail resident. Measure misses exposed between the index and attention in the same layer. |
| Dense or windowed grouped attention, including Qwen3.5's full-attention layers | Read the visible range. Delta layers keep their own recurrent state. | Use the same range across page boundaries. A bounded window can release rows once every reader and saved point is past them. | A known range can be fetched ahead. A full-history scan pays for every nonresident page per step; an already resident window needs no disk read. |

The [attention choices](../design/ready-made.md), [Qwen4 index](28-qwen4.md) and [DeepSeek-V4.1 sources](37-deepseek-v41.md)
describe the family arithmetic and fixtures. Model-defined compression is part of the stored bytes. Changing their
precision belongs to the separate [plan for changes to answers](13-may-change-answers.md).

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
The backing file belongs to the running engine. Restartable, identity-checked conversation files have their own
[save/load contract](10-saving.md).

## Code and order of work

Thread the storage type from the mixer's associated state down to the shared row leaf. Proposed `Rows<S = Resident>`
uses `Grown` for its resident implementation; `Pooled<S>` uses the same leaf for raw and completed groups. Existing
`Both`, `Either` and `Paired` compose states. GLM's standalone sequence uses the same row storage for latent and pooled
data; adapt its bounded key/gate tails with fixtures for replay and partial acceptance. Preserve the existing
`state()` constructors and resident type aliases, including training callers.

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

Use plan 9's `rheon-kv-paged` for the page pool and `rheon-kv-ssd` for file backing; expose them through facade features.
Reuse the existing batch lifetime and completion machinery. Extract shared keyed replacement and aligned positional I/O
from the expert and table stores where both callers have the same contract. Expert records are immutable; the KV tier owns
writes, dirty eviction and extent lifetime. Keep expert-specific keys and hints at the expert adapter. On a shared disk
use one bounded submission queue for both clients, with demand reads and writes needed to free slots ahead of speculative
reads and background writes. Make budgets per pool explicit and account for their sum per rank. Compare eager writeback
of sealed pages with deferred writeback under pressure, including bytes written for pages released without reuse.

| Step | Work | Evidence before moving on |
| ---- | ---- | ---- |
| 1. Resident | Factor the logical read and append boundary from `rheon-states` (`Rows`, `Pooled`, `Grown`), the GLM-5 state and `rheon-layers-attn`. Keep direct resident kernels. Record exact reads on fixtures. Expose a separate exact pick/consume boundary for tiered GLM, preserving fixed shapes and best-first order, plus Qwen’s device picks. | Resident versus today's engine on qualified CPU and device paths. Compare bytes, allocations and decode time. |
| 2. Paged | Add the paged store, region ownership, builder choice and storage description in `PlanCtx`. Wire range, picked and multi-source reads into the attention families. | CPU first, then qualify devices per op. Check concurrent fills, GLM's ranked picks and DeepSeek's padded reductions directly. |
| 2b. Plan and schedule a fetch | Implement Select, Resolve, Consume and the tile join. Validate operands and state uses. Add optional cuts and typed pass landings. Exercise resolution with an in-memory store first. | Whole, split and tiled calls give identical bytes on the CPU. Shared boundaries commit once. Abandonment releases pins. Actual landings stay within the reported bound. |
| 3. File-backed | Add host-issued batched I/O, bounded staging and admission in consumption order. Integrate with settings and the benchmark. | Inject delayed, failed and short I/O, cancellation and repeated misses. Compare with paged resident at equal context and with equal memory budgets. |
| 4. Transfer alternatives | Try backend-specific direct or remote reads on a supported topology if measured stalls justify them. Keep policy, logical mapping and fixtures shared. | Compare with the file-backed path under the same picks, budgets and workload. Report the hardware and path actually exercised. |

## Checks and measurements

**Device baselines.** At rheon `8b0462a`, Metal reads up to four picked sources with `Wide` or supported 64-slot
`Blocks` forms. CUDA implements multi-source `Wide` and checks picks on the host inside the batch. Its device run is
pending at that revision. Qualify paged reads against the corresponding resident form on each device.
[DeepSeek-V4.1, steps 6b and 7b](37-deepseek-v41.md)

- Plan the same model and shape with direct, paged and file-backed tensors. Check the stage graph, including a backed
  index before selection, shared picks and a resident-only layer in a mixed model. Vary hits without rebuilding the plan.
- In a two-slot pool, let a later read cover both resident pages while an earlier one misses. The earlier read must
  finish first and the later read must fetch any evicted page. At a shared cut, exercise both callbacks, then skip the
  storage landing and check that the model's callback still runs.
- Hold a read on one region while filling a disjoint region of the same allocation. Require progress before the read
  retires, delay an overlapping fill until it does, and check bytes after cancellation and reuse.
- Give consecutive prompt queries disjoint picks that fit separately and overflow together. Compare with an untiled
  run in a larger pool. Fail the last tile and check that no state publishes. Also exercise one query over budget.
- Require bitwise equality of committed IDs, target logits and logical state tensor bytes against resident on qualified
  paths under the same model, mask, profile, backend and cuts. Check exact picks and slot order separately.
  Vary chunk cuts, page boundaries, partial groups, branch order, zero/partial/full acceptance and mixed sequence
  lengths. Exercise delayed completions after slot reuse is requested.
- Test an external source schema with shared readers and a recurrent-only layer. Emulate unequal budgets and different
  rank counts for placement; run local and remote transfer checks on their actual paths when available.
- Replay per-source reads over several page sizes and resident budgets before adding a device-specific transport.
  Separate cold prefixes, warm decode, forked continuations and full-history scans. Report peak physical memory, backing
  bytes written, useful versus transferred bytes, page misses, and time blocked after an exact selection becomes available.
  Sweep prompt chunk and tile sizes. Report distinct pages per query, tile and chunk, and repeated transfers across tiles.
  Count scheduler landings (including empty ones) separately from backend readbacks, bytes and time spent waiting for
  host validation. Count table updates, full-cache copies, dirty stalls and bytes copied on seal/fork.
  Include a long-context checkpoint on each speculative round to expose history-length work.
- Measure end to end on the same tokens, first with KV alone and then with experts reading from the same storage. Compare
  cold first-token latency, warm prompt throughput, median and p95 time per output token, and the context or concurrent
  histories that fit. Alternate repeated arms and report their spread. Record workload, model and rheon revisions,
  backend, device class, cache warmth and budgets. Publish capacity gains alongside their latency cost.
