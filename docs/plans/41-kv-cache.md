# Composable KV caches

Long conversations grow attention state even when a layer reads only a few old entries per token. A fork can keep a large
allocation alive for a small shared prefix. Both are reasons to change where rheon keeps the rows. The model still owns
what each row means, which rows a query reads, and the arithmetic that consumes them.

Build three configurations from the same state and attention contracts. Keep today's resident path as the default and
the reference. Qualify paging for sharing and allocation, then NVMe for capacity. Choose placement per tensor within a source. DeepSeek, for instance,
can keep the keys it scans resident while backing the entries those keys select on disk.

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

### Paying for a read

Resident and paged-resident reads need no host landing. On the host-issued file path, separate selection and consumption
at plan-stage boundaries. Each participating op exposes the producer of its exact read set and the first consumer. A
storage pass inserts resolution on the I/O lane. This requires new [step roles and pass landings](../design/execution.md#planned-attention-stages-for-tiered-storage).
Expose these edges once for each kind of op, including Qwen's index inside its mixer and GLM's fused latent op. A model
with picks already in a step value can use that value directly. The ordinary fused path stays available.

For a host-known range, the store resolves pages directly. For device picks, skip the landing if the host can pin
the entire eligible range as resident through use when preparing the step’s cuts. Maintain residency counts, charge
the pin to admission, and keep it through the consumer batch. Otherwise compact the
**requested** logical page IDs on the device and land that list once per batch of independent reads. Under the pool lock
resolve hits against the current map, reserve misses and pin the full set before releasing the lock. Read only missing
pages. Compaction uses the selection alone, so eviction while that list is in flight is harmless. Even an all-hit list
can cost a host round trip. Count it. Combine a landing with an existing cut only when the dependencies allow. File I/O runs on an independent worker and signals
`Backend::host_completion`. Order the consumer with `Batch::wait`; use `Batch::keep` for pins and staging handles.
For device uploads queued behind a wait, submit the upload first or gate submission on the host. A queue must never wait
for work queued behind that wait. Accelerator-issued I/O can consume the compact list directly.

### Budget and admission

At build, calculate the capacity needed to guarantee a read for the configured shapes and kernel from page geometry, the maximum simultaneous read set
over all sources of one call, tails and transient storage. Bound a sparse set by both the candidate range and the greatest
number of distinct pages its picks can hit. Check the actual admitted mix as context or batch grows. Account once for
shared physical allocations (also on unified memory), then add tables, pinned indexes, staged outputs, outstanding
segments, file reads and dirty writeback. The first kernels require the complete read set resident for the consuming call.
Streaming a larger read would need an exact carry across pieces, including partially filled reduction blocks, and is separate work.

Use [plan 9's admission rules](09-helpers.md#memory) for helper mixes. Reserve enough slots to complete the call before
pinning a partial set. Under pressure, retire already-submitted work, reduce the number of segments ahead or submit a
ready producer before retrying. Wait only for independent work that can release capacity. Report the required bytes when
the call cannot fit. A branch or saved point keeps a logical page alive; only an active read or write pins a backed page
in memory.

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

The ready-made engine or builder owns a shared store context for each participating rank. Pass it to a store-aware sequence constructor alongside
the ordinary model parameters. Initialize the row leaves with a cloneable handle to the shared pool, budget and file;
`stage` reaches them through kept state, and `kept` only publishes reserved storage. Add an opt-in initializer for
composed states so recurrent-only and external states can use today's `State::empty`. Keep pool identity out of
`State::Params` equality and model configuration. Restore checks both model/parameter identity and the identity of the
store context that owns a paged checkpoint. Forks inherit that context. Test two stores with identical model parameters. A resident specialization uses an empty context. A mixed installation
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
| 2. Paged | Add a paged store, shared page ownership and a reference reader. Wire range, picked and multi-source reads into existing attention families, then the device backends as each is qualified. | CPU first for all three models. Qualify devices per op: Metal currently supports one picked source and wide weighting, CUDA lacks the picked op. Check GLM’s ranked picks and DeepSeek’s padded reductions directly. |
| 2b. Plan and schedule a fetch | Implement Select, Resolve and Consume in the step IR, validate their operands and state uses, and add cut preparation and typed landing handlers to plan passes. Exercise Resolve with an in-memory store first. | Split and whole stages yield identical bytes on the CPU. A model and a pass landing at one boundary commit once and both handlers run. Abandoning a step releases its prepared pin. Observed landings stay within the reported upper bound. |
| 3. File-backed | Add a backing-store crate with host-issued batched I/O and bounded staging. Use queue completion and batch retention for reads, writes and eviction. Integrate with engine settings and the benchmark. | Inject delayed, failed and short I/O, cancellation and repeated misses. Compare with paged resident at equal context and with equal memory budgets. |
| 4. Transfer alternatives | Try backend-specific direct or remote reads on a supported topology if measured stalls justify them. Keep policy, logical mapping and fixtures shared. | Compare with the file-backed path under the same picks, budgets and workload. Report the hardware and path actually exercised. |

## Checks and measurements

- Require bitwise equality of committed IDs, target logits and logical state tensor bytes against resident on qualified paths under the same model, mask, profile,
  backend and cuts. Check exact picks and slot order separately. Vary chunk cuts, page boundaries, partial groups, branch
  order, zero/partial/full acceptance, and mixed sequence lengths. Exercise delayed completions after slot reuse is requested.
- Test an external source schema with shared readers and a recurrent-only layer. Emulate unequal budgets and different
  rank counts for placement; run local and remote transfer checks on their actual paths when available.
- Replay per-source reads over several page sizes and resident budgets before adding a device-specific transport.
  Separate cold prefixes, warm decode, forked continuations and full-history scans. Report peak physical memory, backing
  bytes written, useful versus transferred bytes, page misses, and time blocked after an exact selection becomes available.
  Count host landings (including empty ones), table updates, full-cache copies, dirty stalls and bytes copied on seal/fork.
  Include a long-context checkpoint on each speculative round to expose history-length work.
- Measure end to end on the same tokens, first with KV alone and then with experts reading from the same storage. Compare
  prompt time, median and p95 time per output token, and the context or concurrent histories that fit. Alternate repeated arms and include their spread, cold first-token latency and warm prompt throughput. Record workload,
  model and rheon revisions, backend, device class, cache warmth and budgets. Publish capacity gains alongside their
  latency cost. No speed or backend qualification is claimed until it is measured.
