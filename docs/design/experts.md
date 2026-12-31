# Experts

## Catalog and records

An expert is one record, so a lease is one buffer (`rheon_core::records`):

- **Layouts.** A format's layout describes how a matrix is stored, without data (an element type, or bits, group size and the
  scales' type), and lists its tensors. A `RecordLayout` is a list of matrices; a record holds all their tensors in order, with the
  checkpoint's bytes unchanged, each starting at a multiple of 16 bytes, its ranges computed with checked arithmetic. Core doesn't
  know what the matrices mean: the expert kind does (a SwiGLU reads gate, up and down). A tensor of a type that rheon has no
  `DType` for (FP8 and FP4 values, E8M0 scales) is read as its bytes, and the catalog keeps the type's name, which a source on
  disk must match.
- **Catalog.** An `ExpertCatalog` holds, per layer, its experts' settings and each expert's layout and tensor names. It is built from
  tensor descriptors alone, before any store or model exists, and refuses an expert whose matrices don't have the kind's shapes.
  Experts of one layer may be stored differently: backends run a layer's unlike layouts in one call, deciding once for each layout
  how its matrices are read, and the CPU's tests hold each expert to its bytes alone, by both ways of running experts and over ranks.
  One made of a folder that holds some experts only has gaps at the others' numbers.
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
  `&mut`, so a leased buffer is never an output. A store with no free slot for an expert that a request demands fails it with
  `Error::Pinned`; guesses with no room are left out.
- **Retention.** Dropping an unsubmitted lease unpins the slot. Submitted work moves its leases into the batch (into an
  op, or `Batch::retain`), which drops them after its last command, before its completion resolves.
- **Failed reads.** Each lease carries its load's completion. A failed read fails every batch that waits on it, and
  those batches still release their leases.
- **Memory reuse.** The `in_use` rule binds every owner that recycles memory: expert slots and the states' memories.
  GPU backends track in-flight uses per buffer and clear them when the device has finished.

## Storage errors

A missing expert or part is an access error. A bad layout reports the key, tensor and conflicting
descriptors. A slot without an assignment reports its index, while a store without room for a
demand reports `Pinned`. Neither publishes a new record.

Only a failed file read retries the piece on another source. If all copies fail, the completion
retains a `ReadFailure` with the expert key and each shard path, offset, byte count and I/O error in
attempt order. The first I/O error is also available through the source chain. Table reads identify
the row in `GatherError`. A lost reader worker faults the engine, while a failed read can be retried
after the outstanding work and leases release the slot.

## Expert stores

The store contract is portable: a lease gives the backend a readable expert buffer, however it got there. Stores are
type parameters of the engine (`rheon-experts`), and decide where an expert lies: rheon's give each a buffer of its own, and one's
own may put experts of unlike sizes into [blocks](backends.md#what-every-backend-provides) as it likes
([an arena](../../crates/rheon/tests/arena.rs) in the tests does, alone and over ranks). `ExpertStore::kept` promises room for
any experts of a layer whatever their sizes, each in one piece:

| Store or reader | What it does |
| ---- | ---- |
| `Resident` | Every expert loaded once, and kept |
| `OnDemand<B, R, K, P>` | Loads experts into slots when they are asked for, with rule `K` for what stays, its slots lying as `P` has them: a fixed number, each as large as the largest record (`EqualSlots`, the default), each as large as its record ([`ArenaSlots`](#packed-slots)), or of a few sizes (`SizedSlots`). It finds a loaded expert's slot by its key, without walking the slots |
| `Reader` | Where records come from: `SourceReader` over any `TensorSource` (which may be a mapped checkpoint), which has an expert if its source holds the record's tensors, and is sized by the largest of those; `MemoryReader` |
| `Disks` (`rheon-experts-ssd`) | Reads records from a checkpoint's files (past the system's cache on macOS, as whole blocks on Apple silicon), from one copy or several, plain or contiguous |
| `Hosted<R>` | A host-memory tier between a device store and a reader from disk, for devices with memory of their own |
| `Stacked` | Experts whose tensors are slices of stacked tensors |
| `Ways` | Every way in which a folder may keep a model's experts: each on its own or in a family's stacks, under any of its prefixes. A folder's is the one in which the most experts are whole, every part of every matrix there; a folder with parts of some and none whole is refused. Reading, writing and verifying go by it. Other weights are what isn't an expert's in any way, and a copy's own experts are those in its experts' shards |

Rules of what to keep (`Keep`) change how often experts are read, never which experts a row uses. A rule hears each request with the step's rows and
how many of them use each expert, and names what to drop among what nothing uses: `Recent` (least recently used), `Faded` (uses that
fade, by two half-lives) and `Popular` (keeps the most-used group, chosen anew now and then, its memory optionally kept ready for the
GPU). For a rule that doesn't rank by worth (below), a full store chooses all of a request's victims in one scan of its slots where
the rule names several at once (`Keep::drops`), in the order that naming them one after another gives, as these three do. A slot that
something uses, or that becomes resident, before its turn makes the rest be chosen again; one that something lets go of meanwhile is
seen then or by the next request. A rule that names only one at a time is asked once a victim
([measured](../benchmarks/experts/choosing-victims.md)).

A rule may say that it drops by worth (`Keep::by_worth`): what it drops is always the least `worth(key)` by `f64::total_cmp`, of equal
ones the one in the first slot, and an expert's worth changes only when its layer's `changes(layer)` count does, a count that never
comes back to an earlier value; asking either changes nothing. A rule that ranks by worth must report those changes. The store then
keeps each layer's resident slots in that order, made again only when the layer's count moved or slots joined it, and takes victims by
merging the layers' orders, passing over slots in use. On the CPU, a call that misses cost 4 to 9 µs instead of 35 to 89 at 2,696 to
6,536 slots of 43 layers ([measured](../benchmarks/experts/choosing-victims.md#slots-kept-in-order-by-worth)). Only `Faded` ranks by
worth; its count is how many times its layer's counts changed.

### Packed slots

Slots in an arena are as large as their experts' records, so experts of unlike sizes don't take the room of the largest: the
alternative to equal slots, which stay the default, for models that mix them. They are tested on made-up models on the CPU and Metal, and
[replayed](../benchmarks/experts/packed-slots.md) on the books and, for one recording, from disk: in 40 GiB, records read as if of 2 to 8
bits took 23 to 38% less decoding time than in equal slots, less was won in less room, and like ones showed no clear difference. No real
model has run on them yet, nor was one timed. They need a backend that gives out `Blocks`: the CPU, Metal and, on no device yet, CUDA and
Vulkan.

- **An arena** (`rheon_experts::arena`) keeps the books, on the host: slots are runs of 16 KiB pages in as few blocks as the backend can
  make, and holes are found by two-level segregated fit. A record starts on a page, as in a copy, so it is read straight into place.
- **Its room is bytes:** those given (`Arena::with_room`), or the whole pages of so many of the largest record (`with_slots`). How many of the largest fit at once
  depends on the backend's blocks too, as at the end of each less than one may be left over.
- **Where none fits, neighbours leave:** the run of neighbours whose experts are worth least, for their pages, looked for around the
  largest holes and the experts worth least. Room left over counts: a page of a hole that some expert fits in is worth as much as one of
  the expert worth least that is worth anything. Otherwise a small expert would push out small ones that are worth much, rather than a
  large one worth little. `Clearing::Least` instead drops those worth least, wherever they are, until it fits. Either needs a rule that
  is `Ranked`, which the compiler checks.
- **No record moves.** Clearing neighbours leaves too little to gather to pay for the copies, now and then or as room is needed, and
  dropping whole blocks would give memory back about as well, which the store can't do yet
  ([replayed](../benchmarks/experts/packed-slots.md#moving-experts)).
- **A request may be refused for where others are,** not only for how much they take. It is tried again without holding on to what only it
  uses, then with everything idle gone, the largest experts first. One that fits only in another arrangement, in the blocks or around
  slots in use, is still refused (`Error::Pinned`).
- **Slots of a few sizes** (`SizedSlots`) are the simpler alternative, for experts of few sizes: fixed, and divided among the sizes by whoever makes
  the store. In 40 GiB, five sizes divided by use in other text were [not shown to be faster](../benchmarks/experts/packed-slots.md#a-few-sizes-from-disk)
  than the arena for any mix, and 5.5% slower where records are of any size. The arena needs no division.
- **Slots of unlike sizes have no number to offer.** A pool gives each device as many of the most used experts as it has equal slots, and one
  with others needs to be told (`ByUse::with_room_on`).
- **Nothing is named by `kept`,** as idle slots of unlike sizes don't say what there is room for. `stay` holds where every expert fits in
  any order, and names none while a failed load has left a gap.

### A cache's parts

The builder takes what makes a rank's store (`rheon::builder::store::MakeStore`, [composition](composition.md#builder)). rheon's is a
`Cache` of four parts, each replaceable, named by where its slots lie, and told its room. There is no default, as nothing else knows how much
a host has left:

```rust
experts.cached_in(EqualSlots::with_room(gib(40)))
experts.cached_in(SizedSlots::of(sizes))
experts.cached_in(
    Arena::with_room(gib(40))
        .clearing(Clearing::Least)          // an arena's own
        .evicted_by(Faded::new().with_half_lives(8.0, 32.0))
        .read_by(Disks::of([internal, external]))
        .loaded_by(OnDemand::new().with_readers(12).with_preload())
        .with_experts_staying(),            // any cache's
)
```

| Part | Chosen with | Unless told otherwise | One's own |
| ---- | ---- | ---- | ---- |
| Where slots lie | The cache's name | – | Of these three, `store::MakeLayout` around one of theirs |
| What is evicted | `evicted_by` | `Faded` | `Keep`, and `Ranked` for slots of unlike sizes |
| What it is read from | `read_by` | `Disks` | `MakeReader`. `Given` reads the tensors the builder is given, through a `SourceReader` of their stacked view, in place of the folder's files |
| How it is loaded | `loaded_by` | `OnDemand` | `LoadingStrategy` |

- **By value or by name.** Each `_by` takes a part, and its `_using` makes the one named, by its `Default`.
- **A loading strategy** is given the cache, whatever its other parts, before anything is loaded, and makes the store that the engine asks: the
  cache with threads of its own, or a store around it that asks for more, and passes on all that it is asked. In what order threads read, and
  when a guess is given up, stay the cache's: another scheduler is a `MakeStore`.
- **Each part holds its values,** given by its methods, and says its defaults there alone. The cache has what is of none of its parts: whether
  slots are kept ready (`without_ready_slots`), whether experts stay (`with_experts_staying`), and where it records (`with_recording`).
- **A layout that is known only once a program runs** is a `MakeStore` over the three caches, as `rheon-cli`'s `AnyCache` is for a file's
  `store.layout`.

A cache names what the rank holds, makes the store for what the rank runs, and tells a report its room and what it read.

## Expert streaming

- **Records stay in the checkpoint, or in opt-in copies.** `Disks` finds each expert's tensors once from the shards' headers and
  checks them against the catalog. An opt-in tool migrates a checkpoint beside it, still safetensors: each expert's record one
  range on a 16 KiB boundary, laid out as a slot, with a manifest naming the checkpoint the weights came from; optionally with the
  model's other weights and files, making a model folder ([contiguous copies](#contiguous-copies)). Each expert's tensors are its
  own there, also where the checkpoint stacks them, and in a model folder they are beside the others, wherever the checkpoint
  keeps the model. Each source tells by its own tensors where it keeps the experts and how it stacks them, so a copy serves a
  checkpoint under another prefix, and the stacked folder it was made from. A copy may store its matrices in an encoding of fewer
  bytes: [palettes](#palettes), [escaped](#escaped-matrices).
- **Direct reads.** `pread` past the system's cache (`F_NOCACHE`, on macOS only; elsewhere reads go through the system's cache)
  from a pool of reader threads (`OnDemand::with_workers`), into slots. On Apple silicon each piece is read as whole blocks:
  straight into its slot when the slot, offset and length are aligned, otherwise through a buffer of the reading thread's; what a
  short read leaves is read as asked, and so is a file that refuses such reads, from then on. It took 24% off what requests wait
  ([measured](../benchmarks/experts/aligned-reads.md)). Linux's `O_DIRECT` reads are built and tested, and wait for [a Linux host
  to measure them](https://github.com/cylewitruk/rheon/issues/127). On unified memory a slot is GPU-visible, so a refill needs no further copy to
  the GPU. Metal's I/O queue was dropped: scattered reads were slower, and errors were missed
  ([measured](../benchmarks/experts/metals-loading-queue.md)).
- **Mapped files or direct reads.** Direct reads for streamed experts; mapping suits start-up and models that fit in
  memory. The store knows the current picks, the guesses and what should stay; the OS knows none of that. A mapped copy
  can leave a second copy in the file cache, a page that isn't in memory stalls whoever touches it, and a failed page
  read can end the process (`SIGBUS`), while a failed direct read fails only its load.
- **Requests.** With threads that read, a request returns at once, its leases in the order asked, repeats included; finding an
  expert, joining its load or starting one is one step under the store's lock, and reading happens outside it.
- **Priorities.** Demand reads go before guesses (`Priority::Demand`, `Priority::Prefetch`), a request for a loading expert waits
  on that load, and one that is needed while it is read as a guess goes on with what is needed, from its next piece. A guess is
  left out where there is no room, and isn't read if nobody holds it when its read would begin. `with_guessing` caps the threads
  that read guesses.
- **Sources, composed.** `Disks` reads from the sources added to it, each opened as what it is: a folder of safetensors files
  (`Safetensors`: the checkpoint, a plain mirror, a rank's folder) or a contiguous copy (`Contiguous`), each checked against the
  catalog, and optionally (`of`) against a reference: their origins, the checkpoints their weights came from, mustn't contradict. Each
  read goes to the source, of those holding the whole expert, with the fewest reads under way, so sources on other disks add their
  speed. `Disks::of` names them.
- **A failed read, from another source.** A piece whose read fails at a source with an I/O error (a device error, a file
  shorter than its header said) is read again, whole, from another source holding the expert: the least busy of those not yet
  tried, each once. Interruptions and short reads that make progress are the file reader's own and don't reach this. A
  failure of the request itself (a range outside the part, a part the record lacks) is the same at every source and isn't
  retried. The retry is the reading thread's, inside its piece: pieces fill disjoint ranges of the slot, each retry writes all
  of its piece's tensor bytes again, and the fill finishes only after its last piece returns ([slots](#expert-slots-and-leases)),
  so it needs no coordination with other pieces and the store's failure rule is unchanged. Where the sources hold the same tensor
  bytes, the same bytes land; bytes between a record's parts belong to no tensor and are unspecified. A piece already being read
  when its load is given up may still retry. With every source failed, the piece fails with its expert, range, and each source's
  folder and cause; with one source holding the expert, with that source's error; the load keeps the first failure of its pieces.
  A source may stand in once it is added: the catalog checks its layout and, if asked, `of` that its origin agrees, but neither
  its bytes; [identity](https://github.com/cylewitruk/rheon/issues/123) would. `Disks::reads_by_source` counts each
  source's failed reads.
- **Runs.** A reader says which ranges of a slot it reads a record into (`Reader::runs`): its parts, or for an expert that a copy
  holds in one range, the whole record, which the store then cuts into pieces as it does parts (`Disks::with_whole_records`, off unless set:
  [measured slower](../benchmarks/experts/whole-records.md)). A piece of a whole record from a copy laid out
  otherwise reads each part it overlaps.
- **Guesses.** `rheon-predict`'s `Lookahead` runs later layers' routers on the rows an earlier layer's router read, counting how far
  ahead a layer is in the order a step runs them (`Order`: by rising number unless a model lists them, `guesser::Routers::order`), and
  asks the store for their experts as guesses, held until their layer asks. A lowering feeds it through `Guesses`, showing it the
  router's rows by what they are ([composition](composition.md#builder)); a gate it would score on rows of another width is refused
  when the engine is built.
  - Each router (`Gate`) rounds, scores and picks as the model's route does. Its sums may be added in another order than the
    device's, so a guess can part from the route where scores are close, which costs a load and never changes the route.
  - A layer without a router, or routed by token, is passed over; those after it are still guessed. A step of so many rows
    (`Lookahead::with_all_from`) or more, a prompt's, asks for all that the rank runs of the nearest later layer with a router.
  - If guesses pin room that is needed, they are let go of, and none are asked for until the next layer asks.
  - It runs on every rank. One host alone then splits its layers into picks, experts and sum, as the routing rank does; that lands
    every route, so a host whose experts stay has no guesser. Guessing saved 6 to 15% of a token for GLM-5.3-Flash on one host,
    and next to nothing for Qwen4, whose store holds 97% of what is asked for
    ([measured](../benchmarks/experts/guesses-on-one-host.md)).
- **Expert masks** (from pruning) aren't built. When they are, a mask removes experts from routing and storage,
  composes with any store, and outputs are compared against a reference run with the same mask
  ([open](https://github.com/cylewitruk/rheon/issues/163)).

### Contiguous copies

`rheon migrate` writes one and `rheon verify` checks it (`rheon_experts_ssd::contiguous`). It costs the disk room and minutes, and
is worth it where experts' reads matter: decode 2% faster for GLM-5.3-Flash on two hosts
([measured](../benchmarks/experts/contiguous-copies.md)), and 6% for Qwen4 on one, its prompts 21%
([measured](../benchmarks/experts/copies-qwen4.md)).

- **Still safetensors.** Each record starts on a 16 KiB boundary, its tensors placed as in a slot. As the format allows no gaps,
  what lies between is `U8` padding tensors under a reserved name, which other readers see. Shards end at records, and an index
  names each tensor's shard. A matrix kept as it is keeps its tensors' names, types and shapes, also types without a `DType`
  (FP8's and FP4's), so its format reads a model folder from the copy's files alone.
- **The manifest** names the experts held, each shard's length and header hash, the encodings used, and the *origin*: the shards
  of the checkpoint the weights came from. A copy of a copy names the first one's origin. It holds checksums of every file and
  record, or none: they are off unless asked for, as they take most of the time. An unknown version, codec or encoding is refused.
- **Written beside its source, whole or not at all.** One writer at a time, by a lock file beside the destination. It writes to a
  staging folder, several shards at once, and publishes it with one rename that refuses to replace anything. The next run removes
  what a writer that died left behind, if it proves to be this tool's. The files are the same for any number of threads.
- **What is taken** is every expert, a list (`migrate.experts`) or what another folder holds (`experts_of`), less `exclude`; with
  `migrate.weights`, the model's other tensors and files too, byte for byte. A copy holds the experts its manifest names, in any
  encoding, if its shards hold their matrices; one it names that the catalog hasn't is refused.
- **Opening reads headers, not payloads:** that the shards, the index and the experts are what the manifest declares and the
  catalog lays out, each tensor of its type and shape. Between sources, a shard that two origins both name must have the same
  length, header and known checksum. That doesn't prove equal weights: a fine-tune in files of other names passes, and so does a
  file changed in place.
- **Verify reads everything:** each record as its source and encoding give it, the padding, and for a model folder its other
  tensors and files. Without checksums, the same change to both the source and the copy isn't seen, nor one to a tensor that
  wasn't copied.

### Recording and replay

`OnDemand::with_recording` notes every call with its outcome, each lease's release, and each load's issue, commitment and end, by
one clock (`rheon_experts::recording`); a cache records where `with_recording` says. A recording holds expert numbers, times, the numbers of threads and requests, marks and
what errors said, and no text or tokens; but it comes from somebody's session.

- **`bench/`'s `reads`** makes a recording's calls again, at their times, on GLM-5's store built as the engine builds it, and lets
  go of each lease when it was let go of. What goes otherwise than recorded is counted.
- **Compare arms within the replay,** alternating on the same recordings. It waits somewhat more than the live run did, and its
  repeats spread up to 10% in the mean wait, so a smaller difference isn't a result
  ([measured](../benchmarks/experts/replay-against-live.md), at recorded times). Its times are the recorded ones unless its clock
  reacts (below).
- **Decoding starts** at the engine's mark. A serving rank has none, so it is taken to start after the last request of more than
  two rows, too early if a prompt's last chunk had two or fewer.
- **`--check true`** compares every load that succeeded, part by part and in a pass that isn't timed, with the checkpoint read another
  way. **`--random SEED`**
  asks for random experts instead, one request at a time.

#### Time per token, and a clock that reacts

A replay whose clock reacts predicts a rank's time per decoded token under another store: other slots, copies, sources or reads.

- **Tokens are marked.** `rheon run` marks `token` as each decode call returns its pick, after `decoding`: one mark per token
  returned, a held pick included; a draft that a check refused counts in the time and not in the tokens. A pick left held when
  the reply ends isn't returned, so isn't counted, unlike the program's own time per token.
- **Time per token,** of any recording, live or replayed: each token's time runs from the mark before it, the last `token` or
  `decoding` (each turn marks its own); the mean is their sum over the tokens, with the median, the 90th percentile, the most,
  and the mean after the first eight, as the program leaves out its first rounds.
  It includes the end token and the work between calls. A recording without `token` marks, as a serving rank's, has none.
- **Waits.** A needed request waits from its first attempt until the later of the attempt that succeeded and the end of the last
  load its leases are bound to. A request that failed waits nothing; the recorded wait is unknown if such a load never ended. This
  is also the wait the replay's numbers count.
- **The clock** (`--react true`). Each needed request has its recorded ready time: its first attempt plus its wait, or its first
  attempt if the wait is unknown, or its last if it failed. Something recorded at `t` (a call, a release or a mark) falls due once
  every needed request ready before `t` has finished in the replay, at `t` plus the sum, over those requests, of the replay's wait
  less the recorded one (zero where either is unknown or failed). A needed request finishes once the loads of its leases end,
  or at once with no difference if it fails or gives up. Its loads are waited for apart from the thread that asked, which goes on
  to what it recorded during the wait (a guess, say), and its wait is timed, as the recorded one is, to when the store ended them
  (`Recording::ready`), not to when a thread woke. A request that finds no room is retried as its caller does from then on
  (letting go of guesses, which pause), not at its recorded attempts, up to the caller's deadline. So the recorded work between
  waits is kept, a request that waits less brings later ones sooner, and
  the replay's own lateness in making a call isn't counted. Releases go in the order of their times on this clock, which a wait
  that shrank can change; one whose time can't be told yet holds back none whose time can. What the recording let go of before a
  call is let go of by the calling thread before it makes the call, so the replay's own lateness in releasing finds no room
  lacking that the live run had.
- **The prediction** is each mark's time on that clock, `t` plus its sum, so the time per token of marks placed there; beside it,
  the replay's own recording's (which includes its lateness) and the live recording's. It is complete only if no needed request
  failed or gave up where it hadn't live, none's load went unread, and no recorded wait is unknown; each is counted. One that
  waits for room that only a later release would give, as a smaller store may, gives up at the caller's deadline.
- **The candidate** is the store `reads` builds from its settings, from the same calls, read from this host's disks: queueing and
  service as they come, not fitted. Neither preloading nor staying is predicted.
- **What it assumes.** Needed waits don't overlap: a rank's experts are asked by one chain at a time. Guesses are the recorded
  ones, at their times on the clock: which guesses the guesser makes, keeps or drops under another store, and its own cost, aren't
  predicted. Work that the engine did between a call and its wait counts as waiting, and a wait that work hid stays hidden in no
  case: so changes in waits shorter than that overlap are overstated, both ways. Device work and exchanges keep their recorded
  times: kernels and links aren't predicted, nor how a peer's wait reaches this rank.
- **Checked** on a made-up model, an emulated engine and, for 7.7% more slots, a real checkpoint: −7.4% of decoding both live and replayed
  ([measured](../benchmarks/experts/reacting-replay.md)).
- **What is left** ([#125](https://github.com/cylewitruk/rheon/issues/125)): device work and exchanges in the recording; service
  times fitted from calibration, to predict without the hardware; several ranks; checks on held-out real traces.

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
- **An even slot is as large as the largest record that its rank holds,** not the catalog's largest: else a peer's plain experts would
  undo a paletted rank's room. `with_slots` sets the count exactly, to compare stores of equal room.
- **Ranks choose apart.** One rank may read paletted copies and another plain ones; what they agree on is the arithmetic, not how
  records are stored.
- **Products read it as stored, or decoded first** ([backends](backends.md#what-every-backend-provides)), so a family's arithmetic
  doesn't limit it, and no family knows of it.
- **Whether it pays is measured for each model, never gated.** GLM-5.3-Flash's experts shrink 7%, so the same room holds 7.7%
  more, and its preset migrates to palettes; Qwen4's 4-bit ones need palettes of 2^13 and 2^14 pairs and grow 5.6%.

Dense weights and shared experts aren't paletted: they are read once and stay in memory, and room for experts is what pays.

### Escaped matrices

The exponents of `bf16` weights take few of their 256 values. A copy written with `migrate.encoding = "escaped"` stores each
weight's sign and fraction as a byte, and its exponent as a 3-bit code for one of the matrix's seven most frequent, or as an
escape whose exponent is stored apart (`rheon_core::escaped`). Every output is bitwise that of the plain matrix.

- **The layout follows from descriptors alone,** as the number of escapes is a tensor's length, so a peer that only describes an
  expert needs no data. A matrix that isn't `bf16`, or whose inputs aren't a multiple of 128, stays plain. Matrices end on a block,
  and a copy of a copy keeps them, as with [palettes](#palettes).
- **Every lookup stays inside.** A kernel clamps an escape's place, so a corrupt count reads a wrong exponent, never outside a
  tensor. The host's decode refuses codes and counts that disagree; a code changed to another common one only verify finds.
- **It is the dense format's,** so any family whose experts are `bf16` reads it with nothing in its crate changed, also where an
  affine format leaves them unquantized. Block-scaled formats refuse it. One copy may hold escaped and paletted matrices, and
  ranks choose apart.
- **It pays where it changes what a host holds** ([measured](../benchmarks/experts/escaped-experts.md)): Qwen4's experts take at
  most 4.375 MiB each for 6.0, and one host decodes 9 to 14% faster, two hosts at 24 GiB each 11%. Where every plain expert is
  held already it costs: 9% a token and 25% a prompt, as its products are slower. Qwen4's preset stays plain until [the mixed
  prompts](https://github.com/cylewitruk/rheon/issues/128) agree.

## Why: measured

GLM-5.3-Flash in 4 bits (169 GiB) decoding on two Apple silicon hosts linked by Thunderbolt, each reading its experts
from its own SSD, greedy, in ms a token, unless noted.

| Decision | Effect |
| ---- | ---- |
| Rules that count a prompt's rows (`Keep::used_by`), with other weights | 190 to 171 after a 1,973-token prompt; about 150 to 144 after 283 ([measured](../benchmarks/experts/reading.md#rules-that-count-a-prompts-rows)) |
| Uses that fade (`Faded`) | 5 to 12% fewer loads at most sizes of room in one replayed session, 1% more at one ([counted](../benchmarks/experts/rules-replayed.md)) |
| Guesses with the next layers' routers | 163–167 to 152–153 ([measured](../benchmarks/experts/reading.md#guesses-of-the-next-layers-experts)) |
| Reads in pieces of 512 KB to 1 MB, the most urgent first (`with_pieces`) | 126 to 112–115; 256 KB is slower than whole tensors ([measured](../benchmarks/experts/reading.md#pieces)) |
| A copy on a serving host's second disk, read from whichever is less busy | 115.5–116.0 to 109.6–111.8 ([measured](../benchmarks/experts/reading.md#a-second-disk)) |
| Reads of whole blocks | 112.8 to 98.3 at the medians of sixteen runs ([measured](../benchmarks/experts/aligned-reads.md#in-the-engine)) |
| Each row of a check gets its own guesses, four layers ahead (8, 6, 4, 2 experts) | 109.4–109.5 to 106.1–108.1, the same text ([measured](../benchmarks/experts/where-loading-waits.md)) |
| Starting with the experts already loaded (`MoeEarly`) | 8 layers on one GPU: 24 to 27% less time, and the same with none loaded ([measured](../benchmarks/backends/chain-of-layers.md#starting-early-from-a-list-as-built)). Not with real loads, and in no ready-made engine |
| What each piece is worth, one off at a time | All on 104.4–107.1, all off 177–183. GPU kept awake +45, router guesses +21, the model's own guesses +12, second disk +8, pieces +6, each row's guesses +4 ([measured](../benchmarks/experts/what-each-piece-is-worth.md)) |
| Scales and biases stored as a palette, 7.7% more experts in the same room ([measured](../benchmarks/experts/paletted-two-hosts.md), [again](../benchmarks/experts/paletted-two-hosts-again.md)) | 98.6 to 85.8 at equal budgets of 36 and 33 GiB (13.05% less time a token, 8.4% less prompt time), the same text; earlier 95.5 to 83.4 at 40 and 33 GiB, and 89.8 at equal slots |
| 24 prompts of other kinds, all on against all off | 104.3 ± 6.1 against 219.3 ± 8.4 (2.12×; short prompts 2.18×), the same text in every pair; 2.71 against 2.37 J a token ([measured](../benchmarks/experts/what-each-piece-is-worth.md#24-prompts-all-on-against-all-off-with-power)) |

How often a later layer's router, on an earlier layer's rows, names a row's 8 experts of 288: 70.6, 61.2, 55.3 and
50.6% at 1 to 4 layers ahead after a short prompt; 67.2 down to 46.0% after a long one
([measured](../benchmarks/experts/later-layers-routers.md)). That bounds how far ahead guessing pays.

Tried and not kept:

| What | Why |
| ---- | ---- |
| A cache rule learned from how often experts came back | Little gain, and worse at first |
| Guessing the draft layer's experts; weighting particular layers more in the cache; a serving rank running a share of the routing rank's experts; reading the soonest-needed guess first (`with_soonest`, off by default) | No faster, or slower |

Not built: taking a loaded expert in place of a slightly better one that isn't, as answers would depend on timing
([#163](https://github.com/cylewitruk/rheon/issues/163)). Running loaded picks first, with the same picks and bytes, is a
parked experiment ([#167](https://github.com/cylewitruk/rheon/issues/167)).
