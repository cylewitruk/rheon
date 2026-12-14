# Experts

## Catalog and records

An expert is one record, so a lease is one buffer (`rheon_core::records`):

- **Layouts.** A format's layout describes how a matrix is stored, without data (an element type, or bits, group size and the
  scales' type), and lists its tensors. A `RecordLayout` is a list of matrices; a record holds all their tensors in order, with the
  checkpoint's bytes unchanged, each starting at a multiple of 16 bytes, its ranges computed with checked arithmetic. Core doesn't
  know what the matrices mean: the expert kind does (a SwiGLU reads gate, up and down).
- **Catalog.** An `ExpertCatalog` holds, per layer, its experts' settings and each expert's layout and tensor names. It is built from
  tensor descriptors alone, before any store or model exists, and refuses an expert whose matrices don't have the kind's shapes.
  Experts of one layer may be stored differently. One made of a folder that holds some experts only has gaps at the others' numbers.
- **One catalog.** The store's reader, the model and expert parallelism share one catalog: the model exposes it
  (`Architecture::experts`), passes receive it, and the families find each expert's layout by its lease's whole key, so a lease of
  another layer is refused.

Prediction is pluggable, not foundational: on one masked trace, perfect and timely guesses of the next layer's experts would have
saved at most about 17% of decode in the reference prototype.

## Expert slots and leases

The slot-lifetime rule, enforced by ownership (`rheon_core::experts`):

- **Slot.** Holds one expert's buffer: one it allocates (`Slot::new`), or one that nothing uses (`Slot::over`, which refuses
  any other), such as a part of a block that the store divides. So no writer to it exists outside the slot. A store
  keeps exactly one `Arc<Slot>` per slot; every fill and lease holds another. `Slot::assign` needs the store's `Arc` to
  be the only one and the buffer not to be `in_use`, so a slot is never reassigned while a load still writes it or any
  reader, including a command whose lease has since been dropped, still uses it. A late write can't land in a newer
  expert. A slot that its store drops keeps its bytes until its last user has gone.
- **Fill.** `Slot::assign` returns the in-flight load (`Fill`): the only write access to the slot. It creates the
  load's completion itself, so readers always wait on the load that writes the slot. Finishing resolves it; dropping it
  unfinished fails the load with `Error::Abandoned`.
- **In flight is not resident.** A lookup that finds a slot loading gets a lease that waits on the load; it isn't a
  hit. A slot counts as resident only once its load has succeeded (`Slot::status`: free, loading, resident, failed). A
  failed load serves no one (`Slot::serving` skips it), so the next request starts a new load, while leases already
  taken observe the failure.
- **Lease.** `ExpertStore::request` returns leases pinned from the moment of the request, so picks in one request each
  get their own slot and nothing goes stale between request and use. The buffer is exposed read-only. Backends offer
  no public way to clone buffer handles (a compile-fail doctest checks the CPU `Buffer`), and ops take outputs as
  `&mut`, so a leased buffer is never an output.
- **Retention.** Dropping an unsubmitted lease unpins the slot. Submitted work moves its leases into the batch (into an
  op, or `Batch::retain`), which drops them after its last command, before its completion resolves.
- **Failed reads.** Each lease carries its load's completion. A failed read fails every batch that waits on it, and
  those batches still release their leases.
- **Memory reuse.** The `in_use` rule binds every owner that recycles memory: expert slots and the states' memories.
  GPU backends track in-flight uses per buffer and clear them when the device has finished.

## Expert stores

The store contract is portable: a lease gives the backend a readable expert buffer, however it got there. Stores are
type parameters of the engine (`rheon-experts`), and decide where an expert lies: rheon's give each a buffer of its own, and one's
own may put experts of unlike sizes into [blocks](backends.md#what-every-backend-provides) as it likes
([an arena](../../crates/rheon/tests/arena.rs) in the tests does, alone and over ranks). `ExpertStore::kept` promises room for
any experts of a layer whatever their sizes, each in one piece:

| Store or reader | What it does |
| ---- | ---- |
| `Resident` | Every expert loaded once, and kept |
| `OnDemand<B, R, K>` | A fixed number of slots, loaded when asked for, with rule `K` for what stays |
| `Reader` | Where records come from: `SourceReader` over any `TensorSource` (which may be a mapped checkpoint), `MemoryReader` |
| `Disks` (`rheon-experts-ssd`) | Reads records from a checkpoint's files (past the system's cache on macOS, as whole blocks on Apple silicon), from one copy or several, plain or contiguous |
| `Hosted<R>` | A host-memory tier between a device store and a reader from disk, for devices with memory of their own |
| `Stacked` | Experts whose tensors are slices of stacked tensors |
| `Ways` | Every way in which a folder may keep a model's experts: each on its own or in a family's stacks, under any of its prefixes. A folder's is the one in which the most experts are whole, every part of every matrix there; a folder with parts of some and none whole is refused. Reading, writing and verifying go by it. Other weights are what isn't an expert's in any way, and a copy's own experts are those in its experts' shards |

Rules of what to keep (`Keep`) change how often experts are read, never an answer: `Recent` (least recently used),
`Faded` (uses that fade, by two half-lives) and `Popular` (keeps the most-used group, chosen anew now and then, its
memory optionally kept ready for the GPU).

The builder takes what makes a rank's store (`rheon::builder::store::MakeStore`, [composition](composition.md#builder)): by default an
`OnDemand` over `Disks` that keeps by `Faded`, its rule and its reader each replaceable (`OnDemand::keeping`, `reading`). It names what the
rank holds, makes the store for what the rank runs, and tells a report its room and what it read.

## Expert streaming

- **Records stay in the checkpoint, or in opt-in copies.** `Disks` finds each expert's tensors once from the shards' headers and
  checks them against the catalog. An opt-in tool migrates a checkpoint beside it, still safetensors: each expert's record one
  range on a 16 KiB boundary, laid out as a slot, with a manifest naming the checkpoint the weights came from; optionally with the
  model's other weights and files, making a model folder (`rheon_experts_ssd::contiguous`, `rheon migrate`, [plan
  32](../plans/32-aligned-reads.md#migrating)). Each expert's tensors are its own there, also where the checkpoint stacks them,
  and in a model folder they are beside the others, wherever the checkpoint keeps the model. Each source tells by its own tensors
  where it keeps the experts and how it stacks them, so a copy serves a checkpoint under another prefix, and the stacked folder it
  was made from. A copy may store each quantized matrix's scales and biases as a palette instead ([below](#palettes)).
- **Direct reads.** `pread` past the system's cache (`F_NOCACHE`, on macOS only; elsewhere reads go through the system's cache)
  from a pool of reader threads (`OnDemand::with_workers`), into slots. On Apple silicon each piece is read as whole blocks: straight
  into its slot when the slot, offset and length are aligned, otherwise through a buffer of the reading thread's. Linux's
  `O_DIRECT` reads are built and tested, and wait for a Linux host to measure them. On unified memory a slot is GPU-visible, so a
  refill needs no further copy to the GPU. Metal's I/O queue was dropped:
  scattered reads were slower, and errors were missed ([measured](../benchmarks/experts/metals-loading-queue.md)).
- **Mapped files or direct reads.** Direct reads for streamed experts; mapping suits start-up and models that fit in
  memory. The store knows the current picks, the guesses and what should stay; the OS knows none of that. A mapped copy
  can leave a second copy in the file cache, a page that isn't in memory stalls whoever touches it, and a failed page
  read can end the process (`SIGBUS`), while a failed direct read fails only its load.
- **Priorities.** Demand reads go before guesses (`Priority::Demand`, `Priority::Prefetch`), a request for a loading
  expert waits on that load, and `with_guessing` caps the threads that read guesses.
- **Sources, composed.** `Disks` reads from the sources added to it, each opened as what it is: a folder of safetensors files
  (`Safetensors`: the checkpoint, a plain mirror, a rank's folder) or a contiguous copy (`Contiguous`), each checked against the
  catalog, and optionally (`of`) against a reference: their origins, the checkpoints their weights came from, mustn't contradict. Each
  read goes to the source, of those holding the whole expert, with the fewest reads under way, so sources on other disks add their
  speed. The ready-made engines name them in `store.sources`.
- **Runs.** A reader says which ranges of a slot it reads a record into (`Reader::runs`): its parts, or for an expert that a copy
  holds in one range, the whole record, which the store then cuts into pieces as it does parts (`store.whole_records`, off unless set:
  measured slower, [plan 32](../plans/32-aligned-reads.md#measured-whole-records)). A piece of a whole record from a copy laid out
  otherwise reads each part it overlaps.
- **Recording and replay.** `OnDemand::with_recording` notes every call, lease release and load, by one clock
  (`rheon_experts::recording`); the ready-made engines record with `store.record`. `bench/`'s `reads` program replays a
  recording on a store built as the engine builds it, and checks every load against the checkpoint ([plan
  32](../plans/32-aligned-reads.md#the-replay)).
- **Guesses.** `rheon-predict`'s `Lookahead` runs later layers' routers on the rows an earlier layer's router saw, and
  asks the store for their experts as guesses, held until their layer asks. A lowering feeds it through `Guesses`.
  It runs on the routing rank and on serving ranks.
- **Expert masks** (from pruning) aren't built. When they are, a mask removes experts from routing and storage,
  composes with any store, and outputs are compared against a reference run with the same mask.

### Palettes

An affine matrix has a scale and a bias for every group of its weights, and few distinct pairs occur: most of GLM-5.3-Flash's
4-bit experts have at most 512. A copy written with `migrate.encoding = "paletted"` stores each matrix's distinct pairs once, and
an index into them for each group (`AffineLayout::Paletted`, `rheon_quant_mlx::palette`). The weight words stay as they are, and
every output is bitwise that of the plain matrix.

- **The layout.** The weight; the palette, `2^width` pairs of the scales' type, sorted by their bits, the last repeated to fill
  it; and the indices, `width` bits each, low bits first, with 4 bytes of padding at least. So a corrupt index reads a wrong pair,
  never outside the palette, with no check in a kernel. `width` is at most 25, what 4 bytes read from any bit offset hold; a
  matrix of more distinct pairs fails the migration, named.
- **Parts end on a block.** Where a matrix's weight is whole 16 KiB blocks, its indices are padded until the palette and indices
  end on one, so that the next matrix starts on a block and is read straight into its slot. Without it, 68% of the bytes of a
  GLM-5.3 record would go through a reading thread's buffer.
- **Rows share the palette,** so a matrix's shards can't be joined by rows. A slice of rows keeps the palette whole and the bit
  offset of its first index.
- **Copies.** The manifest has layout version 2 and lists the encodings that its records use; a reader that knows only version 1
  refuses it. Every quantized matrix of every expert taken is paletted; dense ones, and the model's other weights, stay as they
  are. A copy of a paletted copy keeps its palettes, whatever was asked. The copy's catalog comes from its own headers, and the
  writer rebuilds every pair before a record is written. Verify makes each record from the source again and compares it, padding
  included.
- **A slot is as large as the largest record that its rank holds,** not the catalog's largest: else a peer's plain experts would
  undo a paletted rank's room. `store.slots` sets the count exactly, to compare stores of equal room.
- **Ranks choose apart.** One rank may read paletted copies and another plain ones; what they agree on is the arithmetic, not how
  records are stored.
- **Products read it as stored, or decoded first** ([backends](backends.md#what-every-backend-provides)), so a family's arithmetic
  doesn't limit it, and no family knows of it.
- **Whether it pays is measured for each model, never gated.** GLM-5.3-Flash's experts shrink 7%, so the same room holds 7.7%
  more, and its preset migrates to palettes; Qwen4's 4-bit ones need palettes of 2^13 and 2^14 pairs and grow 5.6%.

Dense weights and shared experts aren't paletted: they are read once and stay in memory, and room for experts is what pays.

## Why: measured

GLM-5.3-Flash in 4 bits (169 GB) decoding on two Apple silicon hosts linked by Thunderbolt, each reading its experts
from its own SSD, greedy, in ms a token, unless noted.

| Decision | Effect |
| ---- | ---- |
| Rules that count a prompt's rows (`Keep::used_by`), with other weights | 190 to 171 after a 1,973-token prompt; about 150 to 144 after 283 |
| Uses that fade (`Faded`) | 5 to 12% fewer loads in most replayed recordings, 1% more in one |
| Guesses with the next layers' routers | 163–167 to 152–153 |
| Reads in pieces of 512 KB to 1 MB, the most urgent first (`with_pieces`) | 126 to 112–115; 256 KB is slower than whole tensors |
| A copy on a serving host's second disk, read from whichever is less busy | 115.5–116.0 to 109.6–111.8 |
| Each row of a check gets its own guesses, four layers ahead (8, 6, 4, 2 experts) | 109.4–109.5 to 106.1–108.1, the same text |
| Starting with the experts already loaded (`MoeEarly`) | 8 layers on one GPU: 24 to 27% less time, and the same with none loaded ([measured](../benchmarks/backends/chain-of-layers.md#starting-early-from-a-list-as-built)). Not with real loads, and in no ready-made engine |
| What each piece is worth, one off at a time | All on 104.4–107.1, all off 177–183. GPU kept awake +45, router guesses +21, the model's own guesses +12, second disk +8, pieces +6, each row's guesses +4 |
| Scales and biases stored as a palette, 7.7% more experts in the same room ([measured](../benchmarks/experts/paletted-two-hosts.md)) | 95.4 to 83.4 (prompts 6.9% faster), the same text; at equal room, 89.8 from smaller reads alone |
| 24 prompts of other kinds, all on against all off | 104.3 ± 6.1 against 219.3 ± 8.4 (2.12×; short prompts 2.18×), the same text in every pair; 2.71 against 2.37 J a token |

How often a later layer's router, on an earlier layer's rows, names a row's 8 experts of 288: 70.6, 61.2, 55.3 and
50.6% at 1 to 4 layers ahead after a short prompt; 67.2 down to 46.0% after a long one. That bounds how far ahead
guessing pays.

Tried and not kept:

| What | Why |
| ---- | ---- |
| A cache rule learned from how often experts came back | Little gain, and worse at first |
| Guessing the draft layer's experts; weighting particular layers more in the cache; a serving rank running a share of the routing rank's experts; reading the soonest-needed guess first (`with_soonest`, off by default) | No faster, or slower |

Not built: taking a loaded expert in place of a slightly better one that isn't, as answers would depend on timing
([prefer loaded experts](../plans/13-may-change-answers.md#prefer-loaded-experts-38)). Running loaded picks first, with the same picks
and bytes, is [plan 33](../plans/33-loaded-picks-first.md).
