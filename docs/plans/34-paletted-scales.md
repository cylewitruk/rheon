# Paletted scales and biases

An affine expert matrix stores a scale and a bias for every group of its weights. Few distinct pairs occur: in GLM-5.3-Flash's 4-bit
experts, most projections have at most 512. This plan stores each projection's distinct (scale, bias) pairs once, as a palette, and
for each group an index into it, packed at the projection's own width; the weight codes stay as they are. A record gets about 8%
smaller, so the same budget holds about 8% more experts, and the kernels read the palette directly. It changes no byte of any output:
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

| Per token, of about 97 ms (diagnostics on) | ms |
| ---- | ---- |
| The routing rank's GPU waiting for its own expert reads (in 1,800 of 3,180 layers) | 50.5–50.7 |
| Its GPU waiting for the serving rank's reply (in 1,690 of 3,180 layers) | 15.9–16.1 |
| Its GPU at work | about 30 |

Reads, not arithmetic, set decode's pace, and mostly the routing rank's own.

**What more slots would save.** Plan 32's replay of the store, run on those recordings at today's slot counts, reproduces their
readiness to within 12 disagreements a run, of about 78,000 decisions. At the counts a palette makes room for (3,034 → 3,277 on the
routing rank, 2,503 → 2,704 on the serving rank, from the records' computed sizes), demand picks not ready fell 13.9% on the routing
rank, and demand reads 11.3% on the serving rank.

**What the palette costs the GPU.** The production `fused_picked` fast path, against a copy of it that reads scales and biases
through a palette (a three-byte read, a shift, a mask and a lookup), on 48 real experts and 300 recorded decode selections per rank:
outputs bitwise equal in every selection. On the serving host the plain kernel took 56.5 µs an expert (the engine: 58), on the routing
host 29.5–30 (the engine: 28.5).

| | Routing host | Serving host |
| ---- | ---- | ---- |
| Whole selections | +4 to +8% | +3 to +4% |
| A selection whose experts each serve one row | 6 to 12 µs faster | 23 to 28 µs faster |
| Each further row of an expert (its weights cached) | +19 µs | +37 µs |

A launch whose weights come from memory reads fewer bytes of metadata, so it is faster; an expert's second row, whose weights are
cached, pays for the lookup again.

**Together.** Layer by layer on the joined runs: each rank's local work ends earlier by the waits the replay removes, and later by
the measured lookups; the combine starts at the later of the two, the reply's arrival taken from the serving GPU's end plus a delay
calibrated on layers that waited for it (constant to 0.09 ms). Decode would take 4.2–4.3 ms a token less (4.5–4.6 from the slots
alone). With no slack assumed where the combine didn't wait for the reply, 0.7–0.8. Left out, both in the palette's favour: records
8% smaller to read, and fewer reads in the queue. These are estimates; step 6 measures.

**What it stores.** Over all 37,152 expert projections: 79% have 9-bit indices, 21% 8-bit, a few 7, 10 or 11. Scales and biases take
19.5 GB as they are and 5.4 GB as palettes and indices; the experts 175.3 GB and 161.2 GB. A palette is exact by construction, each
projection's own distinct pairs; step 3 rebuilds every group from it.

## The layout

- **A layout of affine matrices.** `AffineLayout::Paletted { params, scales, width }` in `rheon-quant-mlx`, beside `Quantized`: the
  weight words as they are, then the palette, `entries × 2` values of the scales' type (each entry a scale and a bias), then the
  indices, one per group, row-major, `width` bits each, low bits first. `width` is the fewest bits that index every entry, zero for a
  palette of one. The indices tensor ends with 3 bytes of padding, so that a kernel may read any index as three bytes. Its parts are
  the three tensors; `quantized` and `row_wise` hold for it as for `Quantized`, except that the palette is the whole matrix's, so
  `rows(range)` keeps it whole and slices the indices by groups, where a row's indices start on a byte (GLM-5.3's always do:
their rows have 32 or 64 groups); other ranges are refused.
- **Lossless by construction, and checked.** Writing a palette sorts the distinct pairs of a projection as bits, and the writer
  rebuilds every group's pair from it before the record is written: a mismatch fails the migration.
- **Records differ in size.** Experts of one layer may have different widths; the catalog already allows that. Slots are as large as
  the largest record, as today, so a budget holds as many slots as that record allows. Widths up to 11 bits cost the largest record
  under 1% over the median one.
- **Recognised from tensors.** The format reads a matrix as `Paletted` when its tensors are the weight, a `palette` and an
  `indices` tensor; the width follows from the palette's length, and the indices' length is checked against the shape.
- **The CPU's arithmetic** reads each group's scale and bias through the palette and is otherwise `Quantized`'s, for every arithmetic.

## Copies

- **A migration writes it.** `migrate.palette = true` writes each routed expert's quantized matrices as `Paletted`, in a contiguous
  copy laid out as plan 32's (records on 16 KiB boundaries, the manifest, staging and one publishing rename). The manifest's codec
  stays `none`: a slot holds the copy's bytes as they are. Its layout version is 2, and records that experts are paletted; a reader
  of version 1 refuses it. Other weights, shared experts included, are copied as they are.
- **Verify** compares each paletted matrix's weight bytes with the source's, and each group's rebuilt pair with the source's scale
  and bias. `of` compares origins as before.
- **Where the catalog comes from.** A rank's experts are described by where they are read from. A rank whose model folder is a
  paletted migration builds its catalog from it. A rank reading its experts from `store.sources` builds its catalog's expert layouts
  from them; the sources must describe each expert alike, checked when opened, and an expert the model folder describes otherwise is
  the sources'. The routing rank's catalog holds the serving rank's experts as that rank describes them (`described`): it never
  reads or runs them.
- **Ranks choose apart.** A rank's layouts are its own: the agreement between ranks covers the model and shared settings, not record
  layouts, so one rank may read paletted copies and another plain ones.

## The kernels

- **Metal, fused arithmetic.** `fused_tile`'s two paths take scales and biases through a source that is either the two arrays or a
  palette and indices; `fused_rows`, `fused_picked` and `fused_routed` all go through it, so prompts and decode alike. The rest of the
  kernel, and the order of every addition, are unchanged.
- **Other arithmetics** (`Stored`, `Rounded`) and backends (CUDA) refuse a paletted expert when the engine is built, naming the
  matrix and the arithmetic; a paletted copy is for engines whose experts run fused. CUDA's turn comes with its kernels and a
  device to test them on.
- **Families.** The palette is a layout of affine matrices; any family whose experts are affine can read a paletted copy, and nothing
  in a family's crate changes. Families with other formats see nothing.

## Order

| | What | Shows |
| ---- | ---- | ---- |
| 1 | Command-buffer times for diagnostics | `RHEON_GPU_TIMES` names a file; every command buffer's commit time, GPU start and end, waits and launches go to it, one line each, written by a thread of its own. A recording notes its wall clock when it begins, so the two join. Off unless set; with it off, nothing is noted. Plan 33's step 3 uses it too |
| 2 | `Paletted`, and the CPU's arithmetic | Packing and unpacking at widths 0 to 12, indices that straddle bytes and end at the padding; `rows` of any range. For every arithmetic, a paletted matrix's outputs bitwise equal the same matrix as `Quantized`, in `f32` and `bf16`, one and several rows |
| 3 | The migration, verify and catalogs from sources | A paletted copy round-trips, opens, verifies, and fails verify for a changed index, palette entry or weight; a version 1 reader refuses it; a source describing an expert unlike another source is refused; a model folder with plain experts and paletted sources reads the sources'; ranks with different layouts agree. On hardware: GLM-5.3's experts migrated, verified, and the largest record and slot counts at both budgets reported |
| 4 | Metal's fused kernels | Every path of `fused_tile` (fast and not; 1 and 4 lanes; rows, picked and routed; widths 0 to 12; matrices of mixed widths in one launch): bitwise equal to `Quantized`. Then every routed expert of GLM-5.3, each projection on fixed rows of one and two, plain against paletted, on both hosts: bytes compared, counted and reported. `Stored`, `Rounded` and CUDA refuse a paletted expert at build |
| 5 | A made-up GLM-5 on 2 and 3 emulated ranks with uneven budgets | Paletted copies on some ranks and not others: logits bitwise equal to plain copies at every step, drafts and rejected checks included |
| 6 | Measured on two hosts | See below |

## Measuring

`rheon::ready::glm5_flash` on two Apple silicon hosts as above, as the [measuring skill](../../.agents/skills/bench-protocol/SKILL.md)
says. One build; three arms on both ranks:

| Arm | Experts | Slots | Compares |
| ---- | ---- | ---- | ---- |
| A | Plain contiguous copies | Today's budgets | The control |
| B | Paletted copies | A's counts, by budgets lowered to fit them | B against A: the layout at equal room, reads included |
| C | Paletted copies | Today's budgets | C against B: the room. C against A: what a user sees |

- **Timed:** six blocks of three runs, one block in each order of the arms; each run with both processes restarted and the serving
  rank's file cache purged, as today. Ms a token after the first eight, prompt time, and the same token ids in every run. Each block's
  differences and their spread. A block that ran beside another job is named. If the spread is as large as the difference, the
  result is inconclusive.
- **Where it went:** a diagnostic run of each arm with step 1's times and store recordings on both ranks: the waits before local
  experts and before the reply, per token, as in the measurements above; reads, bytes and demand misses per rank and disk.
- **What it costs the GPU:** with the experts resident, each rank's decode selections from the recordings, plain against paletted,
  with GPU times, on both hosts; one row and two.
- **Room:** each rank's slots, largest record and allocated bytes, per arm.

If C is faster than A beyond the spread, with the same tokens, and prompts lose nothing, the preset's copies are paletted, by a
migration the preset documents. The numbers go into [experts](../design/experts.md#why-measured) either way. If C wins on this
workload, it is compared with A on the mixed prompts too before it becomes a default.

## Not in this plan

- **An expert's two rows in one lane group** of the fused kernel, which would pay the lookup once for both rows of a check. The
  rows' kernels use one lane each today, paletted or not; worth measuring after step 6.
- **Paletted dense weights,** the shared experts' among them: they are read once and stay resident; room for experts is what pays.
- **Compression that a read has to undo,** such as a general-purpose codec: plan 32's manifest leaves room for it, unmeasured.
- **Running loaded picks first** ([plan 33](33-loaded-picks-first.md)) attacks the same waits; it is measured again on top of this
  plan's outcome.
