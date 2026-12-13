# Paletted scales and biases

An affine expert matrix stores a scale and a bias for every group of its weights. Few distinct pairs occur: in GLM-5.3-Flash's 4-bit
experts, most projections have at most 512. This plan stores each projection's distinct (scale, bias) pairs once, as a palette, and
for each group an index into it, packed at the projection's own width; the weight codes stay as they are. For GLM-5.3-Flash's experts a record gets about 8% smaller, so
the same budget holds about 8% more of them, and the kernels read the palette directly. It changes no byte of any output:
every group's scale and bias are the checkpoint's bits. It is opt-in, through a copy that a migration writes, and on in the preset
only if two hosts decode faster with it.

## Why: measured

**What was measured.** The two-host GLM-5.3-Flash engine, 4 bits (the public MLX conversion), on two Apple silicon hosts, the
routing host's GPU about twice as fast per expert as the serving host's, each reading contiguous copies from its own disks with expert
budgets of 40 and 33 GiB. The reference workload: a 283-token prompt, 128 greedy tokens, drafts and guesses on. Main at `d3c7044`; the
diagnostic runs add step 1's command-buffer times.

**Where decode waits.** Nine runs alternating with nothing changed: 95.49 ms a token at the median (94.88–97.26), the same 128 token
ids and 54 of 73 drafts as plan 32's runs. Two diagnostic runs joined each decoded layer's GPU work on the routing rank with its store
calls and the serving rank's request for it:

| Per token over all 128 tokens: 102.2–102.7 ms of wall time with diagnostics on (97.1–97.5 over the control's window) | ms |
| ---- | ---- |
| The routing rank's GPU idle before local experts that waited for their reads (1,800 of 3,181 decoded layers) | 50.5–50.7 |
| Its GPU idle before a combine that waited for the serving rank's reply (1,690 layers) | 15.9–16.1 |
| Its GPU at work (summed command-buffer intervals) | 28.2 |

Reads, not arithmetic, set decode's pace, and mostly the routing rank's own. The control's figure leaves out the first eight decode
rounds; this table's figures don't.

**What more slots would save.** A separate model of the store's slots and its `Faded` rule (not plan 32's replay, which drives the
real store), run on those recordings at today's slot counts, reproduces their readiness to within 10–18 disagreements a run, of
78,205 decisions on the routing rank and 67,382 on the serving rank. At the counts a prototype encoding made room for (3,034 → 3,277 on
the routing rank, 2,503 → 2,704 on the serving rank; this plan's encoding gives 3,276 and at most 2,703), demand picks not ready fell 13.9% on the routing
rank, and demand reads 11.3% on the serving rank.

**What the palette costs the GPU.** The production `fused_picked` fast path, against a copy of it that reads scales and biases
through a palette (a three-byte read, a shift, a mask and a lookup): 300 recorded decode selections per rank, their experts' row
counts replayed on 48 real experts of one layer (8- and 9-bit palettes), each run as gate, up and down launches on made-up inputs.
Outputs bitwise equal in every selection. On the serving host the plain kernel took 56.5 µs an expert (the engine: 58), on the routing
host 29.5–30 (the engine: 28.5).

| | Routing host | Serving host |
| ---- | ---- | ---- |
| Whole selections | +4 to +8% | +3 to +4% |
| A selection whose experts each serve one row | 6 to 12 µs faster | 23 to 28 µs faster |
| Each further row of an expert (fitted) | +19 µs | +37 µs |

Likely, though not measured apart: a launch whose weights come from memory reads fewer bytes of metadata, so it is faster; an
expert's second row, whose weights are then cached, pays for the lookup again.

**Together.** Layer by layer on the joined runs: each rank's local work ends earlier by the waits the replay removes, and later by
the measured lookups; the combine starts at the later of the two, the reply's arrival taken from the serving GPU's end plus a delay
calibrated on layers that waited for it (its p10 to p90 within 0.09 ms). Decode would take 4.2–4.3 ms a token less (4.5–4.6 from the slots
alone). With no slack assumed where the combine didn't wait for the reply, 0.7–0.8. Left out, both in the palette's favour: records
8% smaller to read, and fewer reads in the queue. This is a prototype's estimate (its slot counts, one more than this plan's encoding allows on the routing rank and at least one more on the serving rank, and
its three-byte lookup); step 6 measures.

**What it stores.** Over all 37,152 expert projections: 79% have 9-bit indices, 21% 8-bit, a few 7, 10 or 11. Scales and biases take
19.5 GB as they are and 5.4 GB as palettes and indices; the experts 175.3 GB and 161.2 GB. A palette is exact by construction, each
projection's own distinct pairs; step 3 rebuilds every group from it.

## The layout

- **A layout of affine matrices.** `AffineLayout::Paletted { params, scales, width }` in `rheon-quant-mlx`, beside `Quantized`: the
  weight words as they are, then the palette, `2^width × 2` values of the scales' type (each entry a scale and a bias), then the
  indices, one per group, row-major, `width` bits each, low bits first, and at least 4 bytes of padding.
  - **Every index addresses an entry.** The palette always has `2^width` entries: the projection's distinct pairs, sorted by their
    bits, then the last of them repeated. So a corrupt index reads a wrong pair, never outside the palette, with no check in the
    kernel. `width` is at most 25, the most that the 4 bytes read from the byte an index starts in
    cover at any bit offset: a choice of this format's version 2, not a limit of the kernels.
  - **One encoding per copy.** A migration asked for `palette` palettes every quantized matrix of every routed expert it selects,
    after `experts` and `exclude`; one that would need more than 25 bits fails it, naming the matrix (GLM-5.3's need at most 11).
    Unquantized matrices stay dense. A copy of a paletted copy keeps its palettes and version whether or not `palette` is set. Ranks
    can still compose disjoint plain and paletted sources, so launches don't assume one encoding (below).
  - **Its parts follow from the layout.** `parts(rows, cols)` gives the weight, the palette `[2^width, 2]` and the indices
    `[⌈rows × groups × width / 8⌉ + 4]`, so the catalog checks a header's shapes exactly; the format reads a matrix as `Paletted`
    when its tensors are the weight, a `palette` and an `indices`, and the width follows from the palette's length.
    - **Parts that end on a block.** Copies start each record on a 16 KiB block, and on Apple silicon a piece is read straight into
    its slot only where its offset is block-aligned ([plan 32](32-aligned-reads.md#aligned-reads)). GLM-5.3's tensors are whole
    blocks, so every part of a plain record starts on one; a palette and its indices (about 149.5 KB) are not, which would leave
    68% of a paletted record's bytes, every matrix after the first, read through a thread's buffer and copied. So when a matrix's
    weight is whole blocks, its indices are padded until the palette and indices end on a block, and the next matrix starts on
    one: 14,320 bytes in each of GLM-5.3's first two matrices of a record, about 0.2% of it.
  - **`quantized`, not `row_wise`:** every row shares the palette, so a matrix's shards can't be joined by rows. `rows(range)` keeps
    the palette whole and carries the first index's bit offset, so any range works without a copy.
- **Lossless by construction, and checked.** The writer rebuilds every group's pair from the palette before the record is written: a
  mismatch fails the migration.
- **Records differ in size.** Experts of one layer may have different widths; the catalog already allows that. A rank's slots are as
    large as the largest record it reads (until this plan, the catalog's largest: on the routing rank that includes the serving
  rank's experts, which it never reads, so a plain record there would undo a paletted rank's room). The capacity is computed once, from the opened
  reader's largest locally held record (none held: no slots), and everything else that needs it, such as Qwen's preload and the
  run's report, takes the constructed store's count. Widths up to 11 bits cost the largest record under 1% over the median one.
- **The CPU's arithmetic** reads each group's scale and bias through the palette and is otherwise `Quantized`'s, for each
  arithmetic it supports with these scales (`Rounded` needs `bf16` scales and activations, as today).

## Copies

- **A migration writes it.** `migrate.encoding = "paletted"` writes each routed expert's quantized matrices as `Paletted`, in a contiguous
  copy laid out as plan 32's (records on 16 KiB boundaries, the manifest, staging and one publishing rename). The writer lays out
  shards before it writes records, so it first reads every expert's scales and biases and builds its palettes; the copy's record
  layouts come from them, apart from the source's. The manifest's codec stays `none`: a slot holds the copy's bytes as they are. Its
  layout version is 2, and records that experts are paletted; version 1 copies stay readable, and a reader that knows only version 1
  refuses a version 2. Other weights, shared experts included, are copied as they are.
- **Verify** regenerates the expected paletted layouts from the source's catalog and the copy's selected experts, checks the copy's
  headers against them, and compares each record with the one the writer would make from the source: canonical bytes, padding
  included. So a subset copy, which can't build a catalog of its own, verifies too. With checksums, they are over the paletted records. `of`
  compares origins as before. A copy of a paletted copy keeps its palettes; a subset copy and a whole model folder (`weights`) work as
  in plan 32.
- **One catalog per rank, from where its preset takes it today.** For GLM-5, the model folder: a rank that reads paletted experts
  has a paletted migration (with `weights`) as its model folder, and any `store.sources` are paletted copies agreeing with it (`of`
  and opening against the catalog, unchanged). Any family may run paletted experts ([palettes in every product](#palettes-in-every-product)). The routing rank's folder holds its own experts; it asks the serving
  rank to describe the rest (`described`), and never reads or runs them.
- **Ranks choose apart.** The agreement between ranks covers the model's config and the shared settings, not record layouts, so one
  rank may read paletted copies and another plain ones; step 5 tests both ways.

## The kernels

- **Metal, fused arithmetic.** `fused_tile`'s two paths take scales and biases through a source that is either the two arrays or a
  palette and indices; `fused_rows`, `fused_picked` (one lane, four for full groups of rows, and two for a paletted expert's pair of rows, which pays its lookup once for both) and `fused_routed` (one lane) all go
  through it, so prompts, drafts and decode alike: GLM-5's native profile runs its routed experts fused. Picked launches group matrices by encoding as well as by shape, so
  one launch mixes widths but not plain with paletted matrices. A paletted routed table's entries carry the palette, indices and width (three pointers, the width and padding: 32 bytes); plain
  tables keep their 24-byte entries, which `routed_qmv` reads too. `order_route`, which reads both, is given the table's stride. In a
  layer whose routed experts mix encodings, the device computes the picks and the host reads them, as for routes that can't stay on
  the device. The rest of the kernel, and the
  order of every addition, are unchanged.
- **Everywhere else,** palettes are expanded before the product ([palettes in every product](#palettes-in-every-product)).
- **Families.** The palette is a layout of affine matrices; any family whose experts are affine can read a paletted copy, whatever its arithmetic, with nothing in its crate changed; this plan
  qualifies native GLM-5 and Qwen4. Families with other formats see nothing.

## Order

| | What | Shows |
| ---- | ---- | ---- |
| 1 | Command-buffer times for diagnostics (built) | `host.gpu_times` (until [agnostic by layer](#agnostic-by-layer), `RHEON_GPU_TIMES`) names a file; every command buffer's commit time, GPU start and end, waits and launches go to it, one line each, written by a thread of its own. A recording's header notes the wall clock it began at (`began`; older headers lack it and still read), so the two join. Off unless set; with it off, nothing is noted. Plan 33's step 3 uses it too |
| 2 | `Paletted`, and the CPU's arithmetic (built, with the block padding; Metal and CUDA refuse it until theirs) | Packing and unpacking at widths 0 to 25: a palette of one, indices that straddle bytes, the last group against the padding, a corrupt index (a wrong pair, in bounds), `rows` of ranges that start mid-byte. For each arithmetic the CPU supports with the matrix's scales, a paletted matrix's outputs bitwise equal the same matrix as `Quantized`, in `f32` and `bf16`, one and several rows, through both the host-tensor and the record loaders |
| 3 | The migration and verify (built, [migrated](#migrated-glm-53s-experts)) | A paletted copy round-trips through rheon's reader and an independent safetensors reader, opens, verifies, and fails verify for a changed index, palette entry, padding or weight; a version 1 copy still opens and a version-1-only reader refuses version 2; a 26-bit matrix fails the migration, but not when its expert is excluded (a matrix of 2^25 + 1 pairs is too large for a unit test: an encoding that fails for one expert's matrices stands in, and widths are tested in step 2); a paletted copy copied without `palette` keeps its bytes and version; a subset copy, a copy of a copy, with checksums and without, and a whole model folder. On hardware: GLM-5.3's experts migrated and verified, and each rank's largest record and slot counts at its budget reported |
| 4 | Metal's fused kernels | Every path of `fused_tile` (fast and not; rows, picked with 1, 2 and 4 lanes, routed; widths 0 to 25; mixed widths in one launch; in a store and backend fixture whose catalog describes some experts plain and some paletted, both in one call, picked and routed, the routed case through picks read on the host; a nonzero expert through the full routed call, `order_route` included, with plain and with paletted tables, and a selected absent expert failing as today): bitwise equal to `Quantized`. Then every routed expert of GLM-5.3, each projection on fixed rows of one and two, plain against paletted, through production dispatch, on both hosts: bytes compared, counted and reported. A paletted expert on `Stored`, `Rounded` and CUDA fails the build of the rank that would run it |
| 5 | A made-up GLM-5 on 2 and 3 emulated ranks with uneven budgets | Paletted copies on some ranks and not others, and on all: logits bitwise equal to plain copies at every step, drafts and rejected checks included; each rank's slot size from its own records |
| 6 | Measured on two hosts ([timed](#measured-two-hosts-decode), [the mixed prompts](#measured-the-mixed-prompts)): C wins | See below |

### Migrated: GLM-5.3's experts

On the serving host, from its external plain folder to the same disk, `migrate.palette` (now `migrate.encoding = "paletted"`) and `migrate.weights` on, default threads:
12,384 experts in 38 shards with the model's other weights and files, then verified against the source in full as a model folder,
the encoding taken from its manifest. Each rank's slots count its own experts, as the store now does.

| | Plain | Paletted, first layout (`e9e28ba`) | Paletted, parts ending on blocks (`71aa080`) |
| ---- | ----: | ----: | ----: |
| Migration, verify | | 5 min 43 s, 6 min 4 s | 6 min 28 s, 6 min 6 s (peak memory about 600 MB) |
| Size on disk, with the other weights | 163 GiB, experts alone | 156 GiB | 157 GiB |
| Largest record, bytes | 14,155,776 | 13,107,236 | 13,139,968 (802 blocks) |
| Slots at 33 GiB (the serving rank) | 2,503 | 2,703 | 2,696 (+7.7%) |
| Slots at 40 GiB, of the routing rank's 6,665 experts | 3,034 | 3,276 | 3,268 (+7.7%) |
| Expert bytes in tensors that start on a 16 KiB block | 100% | 32% | 96.4% |

With the padding every weight and palette starts on a block; only the indices (3.6% of the bytes) start 2 KiB after their palette.

## Measuring


`rheon::ready::glm5_flash` on two Apple silicon hosts as above, as the [measuring skill](../../.agents/skills/bench-protocol/SKILL.md)
says. One build; three arms on both ranks:

| Arm | Experts | Slots | Compares |
| ---- | ---- | ---- | ---- |
| A | Plain contiguous copies | Today's budgets | The control |
| B | Paletted copies | Exactly A's counts (`store.slots`, below), checked in the run's report | B against A: the layout at equal room, reads included |
| C | Paletted copies | Today's budgets | C against B: the room. C against A: what a user sees |

- **An exact slot count (built).** `store.gib` takes whole GiB, which can't hit A's counts with paletted records, so `store.slots`,
  absent unless set, replaces the count `gib` gives (with `gib` still required), for measurements like this one. Each run reports
  its store's slots and their bytes (`room`).
- **Timed, plain around paletted.** The routing host can't hold its plain folder (94 GiB) and its paletted one (87 GiB) at once,
  so A doesn't alternate with B and C run by run; it brackets them, with two swaps of the routing rank's folder:
  1. A: three runs, on this plan's build.
  2. The routing rank's paletted folder in place of its plain one.
  3. B and C: six blocks of two runs, B first in three of them and C in the other three.
  4. The plain folder back.
  5. A: three runs.

  Each run with both processes restarted and the serving rank's file cache purged, as today. Ms a token after the first eight,
  prompt time, and the same token ids in every run. Many plain runs of this workload already exist (nine on main at `d3c7044`:
  95.49 ms a token at the median, 94.88–97.26); the first A set shows this build hasn't moved plain decode, and the two A sets
  together show how far the hosts drifted while B and C ran. A run beside another job is named.
- **Where it went:** a diagnostic run of each arm with step 1's times and store recordings on both ranks: the waits before local
  experts and before the reply, per token over all 128 tokens, as in the measurements above; demand misses per rank, and reads and
  bytes per disk, with how many pieces went straight into their slots and how many through a buffer.
- **What it costs the GPU:** with the experts resident, each rank's decode selections from the recordings, plain against paletted,
  with GPU times, on both hosts; one row and two.
- **Room:** each rank's slots, largest record and allocated bytes, per arm.

**Deciding.**
- **C against B** (the room), paired: the six within-block differences, their mean and 95% interval (Student's t, five degrees of
  freedom).
- **C against A** (what a user sees), and B against A, unpaired: C's six runs against A's six, the difference of their means with
  its 95% interval (Welch's t). C wins on this workload if that interval lies below zero and the difference is larger than the drift
  between the two A sets (their medians), with the same tokens, and prompt time's interval, by relative change, excludes a loss of
  more than 1%. A drift as large as the difference makes the result inconclusive, however small its interval.
- **The mixed prompts** then check a win, each prompt run plain before the swap and paletted after it, paired by prompt, the same
  rule over the set's relative changes, before the preset's copies become paletted, by a migration the preset documents.

The numbers go into [`docs/benchmarks/experts/`](../benchmarks/experts/README.md) either way; the design's
[experts](../design/experts.md#why-measured) keeps the conclusion.

### Measured: two hosts' decode

The reference workload (a 283-token prompt, 128 greedy tokens, drafts and guesses on) on the two Apple silicon hosts, the steps
above built (binary sha256 `26d0cfc5…`, the same on both). Arm A read the plain copies (the routing rank's folder, the serving
rank's two contiguous copies on its two disks); B and C the paletted ones (the routing rank's paletted folder, the serving rank's
paletted model folder and a paletted copy on each disk). The sequence as above: A three times, the routing rank's folder swapped,
six blocks of B and C, swapped back, A three times; the serving rank's file cache purged before each run; no other job ran.

| Arm | Slots, routing / serving | ms a token (after the first eight) | Prompt, s | Routing rank's bytes read, GB |
| ---- | ---- | ---- | ---- | ---- |
| A, before | 3,034 / 2,503 | 95.39, 95.56, 94.65 | 12.73–12.76 | 154.4–154.8 |
| B | 3,034 / 2,503 | 89.53–90.01 (median 89.80) | 11.72–11.85 | 143.7–144.0 |
| C | 3,268 / 2,696 | 83.16–83.70 (median 83.41) | 11.84–11.96 | 137.3–137.6 |
| A, after | 3,034 / 2,503 | 95.71, 95.09, 97.51 | 12.77–12.84 | 153.8–154.5 |

- **C against A: 12.24 ms a token less (95% interval 11.19 to 13.30), 12.8%;** the two A sets' medians 0.33 ms apart. Prompts took
  6.9% less (6.5 to 7.3%). By the rule above, C wins on this workload.
- **The room, C against B (paired): 6.40 ms less (6.14 to 6.66).** The layout at equal room, B against A: 5.84 ms less (4.79 to
  6.90): each read is about 7% smaller, which the estimate above left out, and fewer reads wait behind it.
- **The same 128 token ids and 54 of 73 drafts in all 18 runs.** Every piece went straight into its slot, in every arm.

**Where it went.** One diagnostic run of each arm (step 1's times and store recordings on both ranks; 97.4, 90.3 and 83.5 ms a
token with them on), joined layer by layer as before; per token over all 128 tokens:

| | A | B | C |
| ---- | ---- | ---- | ---- |
| The routing rank's GPU idle before local experts that waited for their reads | 51.2 ms (1,808 layers) | 44.8 ms (1,785) | 38.2 ms (1,625) |
| Its GPU idle before a combine that waited for the reply | 16.6 ms | 13.5 ms | 13.7 ms |
| GPU time per expert, decoded rows (fitted): serving / routing host | 57.9 / 28.4 µs | 52.9 / 26.0 µs | 52.8 / 26.0 µs |

Smaller records shorten each wait (B); more room makes fewer layers wait at all (C). The arithmetic didn't grow: with reads of fewer
bytes, a paletted expert's products took less GPU time, not more, in the fitted slope.

### Measured: the mixed prompts

The 24 prompts of other kinds ([status](../status.md)), each once on A before the swap and once on C after it, cold, up to 128
tokens; paired by prompt. Prompt speed is the prompt's tokens over its prompt time, from an empty store; decode speed is a token's
rate after the first eight.

| Prompts | Prompt tokens/s, A → C (median) | Decode tokens/s, A → C (median) |
| ---- | ---- | ---- |
| All 24 | 7.8 → 8.5 | 11.03 → 12.60 |
| 16 of under 100 tokens | 6.3 → 6.9 | 11.41 → 12.88 |
| 8 of 681 to 2,277 tokens | 51.1 → 57.3 | 9.73 → 10.92 |

- **Decode took 12.6% less time a token on average (95% interval 10.5 to 14.7%), from 9.6 to 13.3% for 23 prompts.** The 24th
  (`p24-docs`) went from 153.1 to 98.7 ms a token: its plain run was slower than any other long prompt's (98.6 to 119.0), one run
  each, so it says little; without it, 11.6% on average.
- **Prompts took 8.6% less time (7.97 to 9.24%), each of the 24 between 5.1 and 11.9%.**
- **The same token ids in all 24 pairs.**

By the rule above, the win holds over the set: the GLM-5 preset's copies are now paletted (`migrate.encoding = "paletted"` in its
settings, whose header gives the migration).

## Agnostic by layer

Steps 1–4 put each piece in a crate of the right layer, but some pieces know more than their layer should. Rheon's layers form a
small lattice. The framework (core, the formats, the op families' contracts in `layers-*`, the store, and the format of copies)
knows no platform, architecture or model. A platform (a backend, a transport, the disks' I/O) and an architecture (`rheon-arch-*`)
each know the framework and not each other. A model's preset knows them all. Each fix moves knowledge to the layer that owns it, the
framework first and the preset last:

| Layer | What knows too much today | Instead |
| ---- | ---- | ---- |
| Framework | The affine format hard-codes copies' 16 KiB block (`palette::BLOCK`), a second copy of `contiguous::ALIGNMENT` | One constant in core's records: the block that copies start records on, which version 2's paletted matrices whose weight is whole blocks are padded to end on. A persisted value of the copy format, not the host's page: a copy keeps its layout wherever it is read. Parts still align to 16 bytes, and record starts are still checked against the manifest's `alignment` |
| Framework | Presets choose the encoding by matching on its manifest name, crossed with whether a copy is a model folder; `migrate.palette` is an affine switch in every preset's settings | A format resolves its encodings by name, statically: `QuantFormat::Encoding` (an `Encoding<Self>`, whose value says whether it keeps every matrix) and `QuantFormat::encoding(name)`, with `"plain"` naming the one that keeps them; Dense has that one only, affine also `"paletted"`. A copy takes the name (`Writing::encoding`, `migrate.encoding`; none keeps every matrix as the source has it); typed `write_with` and `verify_with` stay for encodings a format doesn't name. The manifest still lists the encodings its written layouts use, so a copy of a paletted copy declares `paletted` with no name given, and a copy of dense experts declares none whatever was asked; its fields are as before. Verify decides each matrix from the copy itself: kept if the copy holds the source layout's tensors, otherwise the format's encoding whose layout it holds, refused if none; so a copy verifies against its parent and against the original checkpoint alike |
| Framework | The migration's settings and the copy's write and verify dispatch sit in `ready::metal`, compiled only on macOS | `rheon::migrate`, behind a `migrate` feature of its own that both presets include, on every Unix platform (the copies' disk I/O is Unix's); `ready::metal` keeps what needs Metal |
| Platform | The Metal backend reads `RHEON_GPU_TIMES` from the environment into a process-wide sink | An option of the backend, shared by its clones, its queues (plain and timed) and their callbacks still out; set from the host's settings (`host.gpu_times`, a path on that host). Only programs read the environment |
| Platform | `Backend::experts_matrix_product`, a public entry that only the bench and a test use | Kept, as a diagnostic behind the `matrix-products` feature and named so: it is the only way to compare one matrix of a record through the records' own path (picked launches, lane groups, the address tables); the host-matrix product runs other launches |
| Architecture | Each preset assembles which arithmetic its routed experts may run (GLM-5's `Choices::every_expert`, Qwen4's default) to check placed experts when a rank is built, and checks every matrix against all of it | The model's config states it: a trait of `rheon-core`, generic over the expert type, that an architecture's config implements, giving for each layer the `RecordArithmetic` profiles experts of that type may run with over every step shape it plans (one config may serve experts of three matrices and of five, some of them fixed `Stored`), independent of the backend; GLM-5 builds it from its experts' own `arithmetic` for each step profile; it needs no model, so the routing rank and a serving rank can check before building one. The ready layer checks each placed expert's matrix `i` against `profile.at(i)` of each profile, so a layer whose matrices run differently is checked as it runs. GLM-5 and Qwen4 implement it |
| Model | — | The GLM-5 preset's settings name the encoding (`migrate.encoding = "paletted"`), its header saying how to keep the source's (`--set migrate.encoding=plain`) |

Nothing measured changes: the same bytes in every slot and the same kernels.

## Palettes in every product

A paletted matrix is a choice of layout, not of arithmetic: every product that reads an affine matrix reads a paletted one, on every
backend, with outputs bitwise equal to the same matrix plain. Whether it pays is measured per model, never gated. Qwen4's 4-bit
experts, quantized by rheon, take palettes of 2^13 and 2^14 entries, so their records grow 5.56% (1,769,472 to 1,867,776 bytes, 108 to
114 blocks); GLM-5.3's shrink 8%. A family chooses its arithmetic for its numbers; a copy's layout must not narrow that choice.

Each piece lives at the highest level that owns it, in dependency order; lower levels add only primitives:

| Level | Owns |
| ---- | ---- |
| Framework: the format (`rheon-quant-mlx`) | Decoding belongs to the stored layout, not to an encoding (a writer's strategy, which may keep its input): a format capability on its matrix view gives a matrix in its plain layout, exactly `[rows, cols/group]` scales and biases, raw scalar bits copied, the weight words untouched, a slice of rows that starts mid-byte in the indices honoured. The host's decode is the reference every device decoder is tested against, and defines the CPU's products of a paletted matrix |
| Framework: experts' names (`rheon-experts`, the format's overrides) | Quantization overrides resolve in order: an override for the matrix's own name (an explicit dense one included), then for the name its stack maps it to, then the format's default; tensors are looked up as today. So a checkpoint that stacks its experts (`switch_mlp`) reads its migrated per-expert copies with its own overrides, in any family; a local expert and one a peer describes resolve alike |
| Framework: the product contract (`rheon-layers-base`, used by `rheon-layers-moe`) | The one decision, in one statically dispatched helper: given an operation (forward, transposed, biased, gathered, picked, routed, turns, embedding), its dtype, arithmetic and the matrix's layout, the backend's declaration answers direct, decode to its plain layout, or unsupported. Backends' dispatch calls it for every product; `ready::metal::reads` asks it at build. Choosing what to decode, binding scratch and scheduling launches stay with the backend that holds the operands |
| Platform: each backend | Primitives: a decode kernel (Metal, CUDA) for many matrices at once, and its products, which read plain arrays as today; Metal's fused products read palettes in place (`Looked`), MLX's vendored kernels stay as they are. A layer call decodes each distinct paletted expert projection it runs once, shared by every row that picks it: for routes picked on the device, by expert id into a table the routed kernel already indexes by id, so scratch is bounded by the layer's experts (48 MiB at most for Qwen4) rather than its picks; one launch per call is an optimization, measured. Padding rows that a kernel reads past the plain layout (`qmv_quad`) are Metal's allocation. A decode binds its scratch for writing and the product for reading, recorded together after any lease waits; paths that build their own tables (attention's turns, transposed fused, biased and embedding kernels) point at the decoded parts. Embedding may read a row's pairs directly where decoding a whole table for one token costs more, measured. Full routes' errors for absent experts, early routes' misses and the host's picks where even plain `Rounded` can't route on the device stay as they are |
| Architecture, model, preset | Nothing: `check_paletted`, its test, and the presets' notes that a family running `Stored` reads no palette go |

| | What | Shows |
| ---- | ---- | ---- |
| 7 | The format's decode, overrides through the stack mapping, and the contract's helper (built) | Decode inverts the paletted layout at widths 0 to 25, a palette of one, the last group, a mid-byte slice; the CPU's products of a paletted matrix equal the plain one's through it. A made-up model whose checkpoint stacks its experts reads a paletted migration with its overrides; conflicting exact and stack overrides, a draft expert among them, resolve as above, locally and described by a peer. The helper's three answers for each operation, with a counting decode primitive: decoded only where a backend doesn't read in place |
| 8 | Metal's decoder and every product (built, [timed](#measured-decoding-before-the-product)) | Decoded parts bitwise equal to the host's decode, mixed widths in one launch. Each product (`Stored`, `Rounded`, `Fused`; forward, transposed, biased, gathered, picked, routed with device picks, turns, embedding) of a paletted matrix bitwise equal to the plain one, `f32` and `bf16` where supported, one and several rows, partial tiles, from host tensors and records, `Rounded` whole, split and gathered, the route that ran confirmed by its trace. A recording error leaves nothing recorded; a device error fails the submitted batch, as today; scratch is released when the batch completes. The made-up Qwen4 from a paletted store gives the plain store's bytes on the CPU and on Metal, compared within each backend. Timed on identical selections: plain, decoded beforehand, and decode plus product; one row, two rows sharing an expert, prompt batches with repeated ids, routed: launches, peak scratch (on the long prompt too), GPU time and time end to end |
| 9 | CUDA's decoder (built; its tests wait for a CUDA device) | Both loaders, and each product CUDA supports, on a CUDA device (`#[ignore = "needs a CUDA device"]`); the fixtures checked once with the CPU in its place, which checks the tests, not the kernels |
| 10 | Qwen4 on its real checkpoint, through the ready engine ([measured](#measured-qwen4s-real-checkpoint)) | The same token ids from the 4-bit expert folder, a plain contiguous copy and a paletted one; slots and ms a token reported, without a claim that paletting pays for Qwen4 |

### Measured: decoding before the product

**What was measured.** `bench`'s program `decoding`, removed after this measurement (`bench/src/bin/decoding.rs` as of `0d570a5`),
on one Apple silicon host, beside desktop use (the user at work on it), the GPU kept awake and 1 GiB of freed memory kept for
reuse, as the Qwen4 preset keeps them: 256 made-up experts of Qwen4's shapes (2048 wide, 512 inside, 4 bits in groups of 64,
`bf16`), each matrix's groups drawn from 6,000 distinct (scale, bias) pairs (palettes of 13 bits) or from 12,000 (14 bits), all
held. Each selection runs through `moe_experts` (picks read on the host, stored weights) and `moe_routed` (picks the device
reads), plain and paletted alternating, nine times each; medians. Outputs bitwise equal in every run. Selections: one row of 8
picks; two rows sharing 4 experts; 4, 16 and 64 rows; a prompt of 2,048 rows, 8 random picks each. The baseline is the same
experts plain. The table holds the rows recorded then: 15 of the 24 the program gives (six selections, two paths, two palette
widths).

Columns: launches plain and paletted; the scratch the paletted call's slots take; GPU time of the call (all its command buffers), plain
and paletted; with each launch in a command buffer of its own (which adds a fixed cost to each), the products' GPU time plain and on the
decoded experts ("decoded beforehand") and the decode's own (its listing launch included); time end to end, from encoding until the
host saw the call complete, plain and paletted. µs.

| Selection, path | Launches | Scratch, MiB | GPU | Products: plain, decoded beforehand | Decode | End to end |
| ---- | ---- | ----: | ---- | ---- | ----: | ---- |
| 13 bits: one row, picked | 4 → 5 | 1.5 | 26.2 → 33.3 | 32.6, 33.5 | 8.0 | 147.8 → 160.8 |
| one row, routed | 6 → 7 | 1.5 | 32.5 → 44.8 | 51.4, 52.3 | 9.5 | 184.2 → 204.3 |
| two rows sharing 4 experts, picked | 4 → 5 | 2.2 | 48.3 → 58.4 | 48.0, 49.8 | 11.5 | 155.6 → 186.2 |
| two rows, routed | 6 → 7 | 3.0 | 57.1 → 69.6 | 69.2, 70.4 | 14.6 | 197.1 → 219.6 |
| 4 rows (29 experts), picked | 4 → 5 | 5.4 | 108.3 → 125.4 | 114.0, 103.3 | 26.1 | 256.3 → 284.7 |
| 16 rows (98 experts), picked | 4 → 5 | 18.4 | 341.6 → 401.0 | 353.9, 330.5 | 90.7 | 574.9 → 717.1 |
| 16 rows, routed | 6 → 8 | 24.0 | 392.3 → 465.2 | 422.6, 393.0 | 93.2 | 549.0 → 636.3 |
| 64 rows (218 experts), picked | 4 → 5 | 40.9 | 1,024.5 → 1,268.3 | 1,033.5, 1,270.9 | 238.3 | 1,604.5 → 1,982.6 |
| 64 rows, routed | 6 → 8 | 48.0 | 1,518.7 → 1,712.9 | 1,543.1, 1,924.3 | 241.0 | 1,724.7 → 1,917.6 |
| 2,048 rows (all 256), picked | 4 → 5 | 48.0 | 31,585 → 31,899 | 41,516, 41,457 | 302.1 | 33,107 → 33,585 |
| 2,048 rows, routed | 6 → 8 | 48.0 | 49,600 → 49,077 | 65,736, 63,745 | 321.5 | 50,282 → 49,762 |
| 14 bits: one row, picked | 4 → 5 | 1.5 | 27.2 → 36.5 | 32.3, 34.3 | 8.7 | 158.3 → 180.3 |
| one row, routed | 6 → 7 | 1.5 | 32.8 → 45.7 | 50.2, 51.2 | 10.4 | 169.2 → 186.1 |
| 64 rows, picked | 4 → 5 | 40.9 | 1,021.4 → 1,422.2 | 1,097.9, 1,095.9 | 402.8 | 1,614.5 → 2,137.8 |
| 2,048 rows, picked | 4 → 5 | 48.0 | 31,589 → 32,143 | 41,598, 41,613 | 537.4 | 33,167 → 33,867 |

- **The products on decoded experts take the plain products' time** (the apart columns vary by up to a quarter, run to run); the cost
  is the decode, one launch for a call's experts (and for routes of more than 64 picks, one more that lists the experts picked): about
  1 µs an expert for one row, and on prompts about 6 µs a MiB of scratch it writes with 13-bit palettes and 10 µs with 14-bit ones.
  Why 14 bits cost more wasn't measured apart; their palettes are twice as large.
- **Scratch is a slot for each expert a call decodes,** each expert's matrices once however many rows pick it, a slot for each pick in
  routes of up to 64: at most the layer's experts' (48 MiB here, for 256), on the long prompt too. This is the slots' size from their
  count, not a measured peak of memory.
- **Tried and not kept:** staging a palette in threadgroup memory before decoding a matrix took 155 µs instead of 228 on the 64-row
  prompt at its best, but varied up to threefold from run to run beside other GPU work, and was slower for few rows.

**Embeddings read a row's pairs from the palette.** Decoding the whole table for one token cost more than the embedding: a table of
151,936 rows, 2048 wide, 13-bit palette, one token, GPU time 51.0 µs decoded against 2.6 plain. Read in place (`embed_affine`, paletted):

| Tokens | GPU, plain → paletted | End to end, plain → paletted |
| ----: | ---- | ---- |
| 1 | 2.6 → 3.3 | 99.8 → 100.8 |
| 64 | 9.0 → 10.4 | 125.9 → 151.6 |

**Plain products cost what they did.** Whether a product reads a matrix as stored or decoded is decided once, through `reading`,
and kept: for a matrix, in the `CheckedCell` it carries, for the usage and device capabilities it is first used with, and handed
to the product as a `Checked` bound to that matrix, which only `checked` makes, with the backend type that made the matrix; for
routed tables, when they are made; for experts' records, once a call for each layout among the experts it serves, so that nothing
is asked again for each expert. `bench`'s program `dispatch`, removed after this measurement (`bench/src/bin/dispatch.rs` as of
`0d570a5`), built at `b08906e` and on this work, plain experts, a quantized matrix of 4096 by 2048 and an embedding table of
32,768 by 2048 only, on the same host while the user was at work on it: 48 pairs of runs, alternating which build went first, each
run 25 rounds of each case; per pair, each build's median. Columns: the encoding's CPU time (the call that records it) and the
GPU's, in µs, each build's median over the pairs; the mean of the pairs' differences (this work minus `b08906e`) and its 95%
interval; whether every run's outputs hashed alike. The host's clock ticks every 41.7 ns.

| Case | Encoding, base | Encoding, this | Difference | GPU, base | GPU, this | Difference | Same outputs |
| ---- | ----: | ----: | ---- | ----: | ----: | ---- | ---- |
| one row, picked | 6.46 | 6.54 | +0.02 (-0.05 to +0.10) | 26.7 | 26.7 | +0.04 (-0.03 to +0.12) | yes |
| one row, routed | 4.96 | 5.00 | +0.09 (+0.01 to +0.17) | 33.5 | 33.5 | -0.03 (-0.16 to +0.10) | yes |
| two rows, picked | 8.50 | 8.56 | +0.07 (-0.02 to +0.17) | 42.3 | 42.3 | -0.08 (-0.18 to +0.02) | yes |
| two rows, routed | 5.46 | 5.50 | +0.07 (+0.04 to +0.10) | 50.6 | 50.5 | -0.00 (-0.18 to +0.18) | yes |
| 64 rows, picked | 102.50 | 102.77 | -0.11 (-0.97 to +0.75) | 1,019.9 | 1,020.1 | -0.06 (-0.44 to +0.33) | yes |
| 64 rows, routed | 19.33 | 19.46 | +0.09 (-0.01 to +0.18) | 1,483.3 | 1,482.5 | -0.77 (-2.03 to +0.49) | yes |
| matrix, 1 row | 0.92 | 0.96 | +0.04 (+0.01 to +0.07) | 9.8 | 9.8 | +0.02 (-0.01 to +0.05) | yes |
| matrix, 9 rows | 0.75 | 0.79 | +0.03 (+0.01 to +0.04) | 47.5 | 47.5 | +0.03 (-0.00 to +0.06) | yes |
| embedding, 1 token | 0.81 | 0.83 | +0.00 (-0.03 to +0.04) | 2.6 | 2.6 | +0.00 (-0.03 to +0.03) | yes |

The same harness with the `b08906e` build in both arms, 48 pairs, finds the second arm slower by as much: encoding +0.12 (+0.04 to
+0.20) for one routed row, +0.11 (+0.06 to +0.17) for two, +0.71 (-0.02 to +1.43) for 64 picked rows, +0.03 (+0.02 to +0.04) for the
matrix of 9 rows, +0.03 (-0.00 to +0.06) for one. Every difference above lies within that control's, and every GPU interval holds zero.

### Measured: Qwen4's real checkpoint

Qwen4-35B-A3B (revision `849378c8`) with its routed experts in 4 bits, through `rheon::ready::qwen4`, built from `1e032ba`, on an Apple
silicon host with 48 GB alone, `store.gib = 6`, everything read from an external NVMe disk. Arms: F the 4-bit expert folder; P a plain
contiguous copy of it (`store.sources`); Q a paletted one, read as the rank's experts (`--experts`), whose catalog it is. Three runs
an arm, the order rotated each round, each from an empty store; 512 tokens after a 33-token prompt, timed over the last 128. Q's
products run `Stored`, decoding before each.

| Arm | ms a token (range) | Tokens a second | Slots at 6 GiB | Reads straight, through the buffer | GB read |
| ---- | ---- | ---- | ---- | ---- | ---- |
| F, the folder | 61.0 (60.6–61.4) | 16.4 | 3,640 | 0, all | 29.7 |
| P, plain copy | 57.8 (57.3–58.3) | 17.3 | 3,640 | all, 0 | 29.7 |
| Q, paletted copy | 59.9 (59.3–60.4) | 16.7 | 3,449 | all, 0 | 33.3 |

- **The same 512 token ids in all nine runs:** Qwen4 reads a paletted copy, its experts `Stored`, with nothing in its crate changed.
- **Paletting doesn't pay for Qwen4's 4-bit experts:** their records grow 5.6%, so the store holds 5.3% fewer and reads 12% more bytes,
  3.5% slower than the plain copy, as the measured sizes said. Slots are the budget over each record's size.

## Not in this plan

- **Paletted dense weights,** the shared experts' among them: they are read once and stay resident; room for experts is what pays.
- **Compression that a read has to undo,** such as a general-purpose codec: plan 32's manifest leaves room for it, unmeasured.
- **Running loaded picks first** ([plan 33](33-loaded-picks-first.md)) attacks the same waits; it is measured again on top of this
  plan's outcome.
