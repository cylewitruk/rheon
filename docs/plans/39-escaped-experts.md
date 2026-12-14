# Escaped experts

A `bf16` weight's exponent carries far fewer than its 8 bits. An escaped matrix stores each weight's sign and fraction as a byte, and
its exponent as one of the matrix's seven most frequent (a 3-bit code) or an escape, whose exponent is stored apart. Qwen4's experts' payload
is about 72% of their bytes: more fit in the same room, each read is smaller, and products read them in place, decoding each weight in
registers. It is opt-in, through a copy a migration writes, as [palettes](../design/experts.md#palettes) are, and changes no byte of any output.
Once a rank holds every expert it runs, the route of its `bf16` experts can stay on the device, as affine experts' does. First, plain
and escaped alike, a call's dense experts run in one launch a projection, as affine experts' picks already do.

Prior art ([sources](../design/sources.md#prior-art-and-vendored-code)): DFloat11 ([arXiv:2504.11651](https://arxiv.org/abs/2504.11651))
entropy-codes `bf16` exponents and decompresses a transformer block's weights on the GPU before using them; ZipNN and NeuZip separate the
exponents as a low-entropy stream; patched frame of reference stores a few bits a value with exceptions apart. Here the decode happens
inside the product, and the room it makes is spent on an expert store.

## Why: measured

**Room, live.** Qwen4-35B-A3B in `bf16` (revision `849378c8`) through the ready-made engine (rheon `48eacfe`) on an Apple silicon host
with 64 GB, one host, a plain contiguous copy, its layer that guesses on. Plain records throughout: the middle arm has the slots that
escaped records would give at 24 GiB (`store.slots`, about 33 GiB of plain records), so this is the room alone, without smaller reads
or escaped products. The file cache was observed, not purged. Decode: the 33-token prompt and 512 greedy tokens, six runs an arm in
counterbalanced orders, the same 512 token ids in all 18, ms a token after the first eight rounds. Prompt: 2,266 tokens read warm, then
32 tokens, three runs an arm, the same ids in all nine.

| Store | Slots | Decode, ms a token (median, range) | Long prompt, s (median, range) | Long prompt, tokens read a second |
| ---- | ----: | ---- | ---- | ----: |
| 24 GiB | 4,096 | 49.5 (49.2–49.6) | 24.1 (23.6–24.3) | 94 |
| Escaped records' count at 24 GiB | 5,657 | 36.1 (36.0–36.2) | 17.0 (16.9–17.3) | 133 |
| 38 GiB, the host's tuning | 6,485 | 31.8 (31.2–32.2) | 15.4 (14.1–20.8) | 147 |

**Smaller reads.** A prototype outside the engine (not in this repository) read whole records, its own record-level layout of the
payload, as the store reads them (12 threads, 512 KiB pieces, demand before
guesses, aligned pieces straight into the slot), the system's cache purged before every run, three rounds in rotated order, on the
48 GB host from an external disk, and from it and the internal disk together. Burst: 1,500 random experts queued at once, wall time.
Replay: the loads the 24 GiB run made while decoding, at their recorded times, the sum of each request's wait.

| Records | One disk: burst, s | One disk: replay, s | Two disks: burst, s | Two disks: replay, s |
| ---- | ----: | ----: | ----: | ----: |
| Plain | 1.81 | 43.6 | 0.92 | 21.6 |
| Escaped, records starting on 16 KiB blocks | 1.27 | 25.5 | 0.68 | 18.6 |

Read time follows bytes. Escaped records packed on 16 bytes instead read nearly every piece through a thread's buffer, were slower
(1.64 s) and stalled twice: records keep starting on blocks.

**Products.** One layer's eight experts as the engine launches them (gate and up from each expert's own rows, a barrier, then down),
median GPU time over four processes, µs. Both columns read each weight once for a tile of rows ([plan 38](38-shared-reads.md)); the
escaped one decodes in registers. Outputs equal `gemv`'s for all 10,496 routed experts at 1, 2 and 16 rows.

| Rows an expert | 64 GB: plain | 64 GB: escaped | 48 GB: plain | 48 GB: escaped |
| ----: | ----: | ----: | ----: | ----: |
| 1 | 108 | 102 | 202 | 175 |
| 2 | 108 | 105 | 203 | 182 |
| 4 | 109 | 116 | 205 | 198 |
| 8 | 113 | 145 | 208 | 243 |
| 16 | 133 | 235 | 255 | 428 |

Escaped products gain at decode's one and two rows, more where memory is slower, and cost more from four rows on the faster host and
eight on the other: prompts pay for the room. Decoding into scratch before a plain product lost at every count (286 to 325 µs on the
64 GB host).

**Projected room.** The prototype's payload (not this plan's records, whose headers and padding step 2 measures): 71.8% of the plain
bytes on average, the largest 4,551,563 bytes, so about 5,657 slots at 24 GiB and 8,958 at 38 GiB, against 4,096 and 6,485. Replaying the
engine's store recordings through the store's rules at those counts (exact at the recorded ones): loads while decoding fall from 13,038
to 6,751 at 24 GiB and from 4,735 to 1,944 at 38 GiB. All of Qwen4's escaped experts take about 44 GiB, so a 64 GB host whose GPU may use
that much could hold every one.

## The layout

- **Parts a descriptor shows.** `DenseLayout` becomes an enum: `Plain(DType)`, today's, and `Escaped { escapes }`, for `bf16`
  matrices whose inputs are a multiple of 128. An escaped matrix of `rows × cols` is six tensors, in this order:

  | Tensor | Type, shape | Holds |
  | ---- | ---- | ---- |
  | `fractions` | `U8 [rows, cols]` | Each weight's sign and 7 fraction bits |
  | `codes` | `U8 [rows, cols × 3 / 8]` | Each weight's code, 3 bits, low bits first |
  | `blocks` | `U32 [rows, cols / 128]` | Escapes in the row before each block of 128 weights |
  | `starts` | `U32 [rows]` | Escapes before each row |
  | `escapes` | `U8 [escapes]` | The escaped exponents in order |
  | `exponents` | `U8 [8 + padding]` | The seven common exponents, then 0, then zeros |

  The layout follows from descriptors alone, both ways: `parts(rows, cols)` gives them from `escapes`, and `escapes`' length gives
  `escapes`, so catalogs, peers that only describe an expert (`Described`, whose bytes are zeros) and verify need no data. The padding
  follows from the other parts: when the matrix's plain form is whole 16 KiB blocks, the escaped one is too, so a matrix that starts on a
  block leaves the next one on a block ([plan 32](32-aligned-reads.md#aligned-reads)); the parts within it don't start on blocks.
- **Deterministic.** Common exponents by frequency, ties to the lower exponent; little-endian; padding zero. A matrix with more than
  `u32::MAX` escapes or values can't be held, and stays plain.
- **Every lookup stays inside.** Code 7 takes the escape at `starts[row] + blocks[row][block] +` the escapes before it in its block,
  summed in 64 bits, as are codes' bit offsets; a kernel clamps that index to the escapes, and a matrix without escapes reads
  `exponents[7]`, a zero. So a corrupt count or code reads a wrong exponent, never outside a tensor. The host's decode fails a matrix
  whose codes and counts disagree: every block's count against its codes, every row's start and, for a whole matrix, the total; a slice
  keeps its backing's escape count and is checked within it. A code changed to another common one leaves them agreeing; verify, which
  compares with the source, finds it.
- **Rows.** Not `row_wise`: a range of rows slices `fractions`, `codes`, `blocks` and `starts`, and keeps `exponents` and `escapes`
  whole; `starts` holds absolute positions, so slices of slices need nothing more.
- **One codec, owned by the dense format.** `Dense` and its layout live in `rheon-core`, so the codec does too: a module beside
  `DenseLayout`, safe code, no dependency. `Dense::encoding("escaped")`; the affine format's dense matrices (Qwen4's `bf16` experts are
  `AffineLayout::Dense`) take the same encoding, and `AffineLayout` delegates `row_wise`, `encoding` and `decoded` to the dense layout.
- **Plain and escaped matrices are different types.** `DenseMatrix` stays a plain view, and what `QuantFormat::unquantized` takes; an
  `EscapedMatrix` holds the six parts, and `values()` decodes. `Dense`'s host tensors are either. So block-scaled formats
  (`rheon-quant-fp`), which take `DenseMatrix`, never see an escaped matrix, and a copy that would give them one is refused when its
  matrix is read.
- **Decoding belongs to the format.** The host's decode is the reference every device decoder is tested against, and defines the CPU's
  products of an escaped matrix; `Layout::decoded` gives `Plain(BF16)`. The writer decodes every matrix it escapes and compares the
  bits with the source before the record is written.
- **Families.** Any family whose experts are `bf16` dense matrices reads an escaped copy with nothing in its crate changed: Qwen4 in
  `bf16` here; Qwen3.5's and Llama's experts once they run from checkpoints. GLM-5.3's 4-bit experts and DeepSeek's FP8 and FP4 ones have
  other formats and see nothing. The block of 128 is the format's, not a GPU's.

## Copies

- **A migration writes it.** `migrate.encoding = "escaped"` writes each routed expert's dense `bf16` matrices escaped, in a contiguous
  copy laid out as plan 32's. The manifest is version 2 and lists `escaped` among the encodings its records use; a binary that doesn't
  know the name parses it and refuses it when it resolves the encoding or opens the catalog. A copy of an escaped copy keeps its layouts;
  a copy that holds no encoded layout, as when its selected matrices are all ineligible and none was encoded before, is version 1; one copy may hold escaped dense and
  paletted affine matrices.
- **Verify** regenerates the expected layouts from the source and each record from it, padding included, and compares bytes.
- **Ranks choose apart,** as with palettes.

## The kernels

- **A call's experts in one launch.** Today each dense expert a call serves launches `gemv` (or `gemv_rows`) on its own for each of gate,
  up and down, three launches for every expert a round picks in each of Qwen4's 40 layers (8 a row; a round that checks a guess has
  two rows). In the 48 GB host's trace, guessing on, a round (1.9 tokens) ran about 2,830 launches; its command buffers averaged 64
  launches, 43 of them `gemv`. The listed form of `gemv_rows` runs a call's compatible matrices in one launch, where each takes fewer
  rows than `gemv_rows` shares reads from (3: decoding, one row a pick or two with a guess to check):
  - **Its table** has an entry a tile: the matrix's address (one part for plain; six for escaped, with that matrix's escape count for
    the clamp), the address of the tile's first row of `x`, which of the launch's outputs it writes and its first row there, and the tile's rows,
    which the tile masks itself: an expert's last tile may be short whatever the call's total. Rows keep today's packed order.
    Addresses and offsets are 64-bit, checked on the host.
  - **Its bytes.** Matrices are compatible when they share a layout kind, scalar and `Size` (inputs, outputs, together), and so the
    template `Shape::launch` picks; each tile keeps it, and the output tail's single writer (`first_row`) is each matrix's own. Each row
    gets the bytes its own launch gave.
  - **Where an expert takes 3 rows or more** (prompts), each expert keeps its own launch, whose rows share each read: on the 48 GB
    host, a call of 256 experts of 8 rows each took 6% longer listed, and a prompt chunk's skewed picks 5 to 20% longer, as a listed
    tile reads its matrix's address from the table; the launches listing saves matter there less.
  - **Outputs are bound, not reached.** Each output a launch writes (gate's and up's buffers, or down's) is a writable argument of
    the launch, bound as the rows the call writes, so its writes reach the barriers before the activation and the combine, and the
    encoder may overlap launches beside it; tables only address what is read (`reached` views are reads).
  - **Grouping.** `gathered` groups a call's dense matrices by compatibility, as it groups affine ones (`is_picked_with`), and keeps
    each entry's output range; gate and up of a swiglu expert are compatible, so a compatible group's experts take two launches (gate and
    up, then down after the activation) instead of three an expert. Every view a table reaches is registered with the launch
    (`reached`, as affine `picked` does), and the table, any decoded scratch and the experts' leases are held until the batch
    completes. Devices that don't read by address (`read_addresses`) launch each expert as today.
  - **The trace** (`host.gpu_times`) counts each command buffer's steps, the launches that wait for earlier ones (every launch where
    the encoder runs them in order; a run it may overlap counts one, plus one a barrier; each copy one), beside its launches. Step 3 is measured against plan 38's build with both; a
    dependent launch's cost in `launch_cost` doesn't multiply by the launches removed.
- **Metal reads escaped matrices in place** in [plan 38](38-shared-reads.md)'s `gemv_rows`, through a weight reader chosen by the
  layout: for a lane's four weights, their codes and fractions, the block's count, a prefix sum over the SIMD group, the clamped escapes;
  then the same multiply and sums. A SIMD group's 32 lanes read a block of 128 weights of a row in every template an escaped matrix can
  pick (`sn = 32`, `tn = 4`; inputs of 64 or fewer, the other template, can't be escaped). Where `bn = 8` spans more columns than
  the inputs, the SIMD groups past them add zeros, read no block, and still reach the barrier.
- **The reader by rows.** Slots hold escaped records in every phase; how a call reads them may differ. Where an expert of a call
  routed on the host serves more rows than a threshold, the call decodes it once into scratch released with the batch, and runs its
  plain weights in the expert's own launch for all its rows; below it, the escaped reader runs in place. Device-routed calls (below) don't know their experts'
  counts on the host and read in place. Both give `gemv`'s bytes, so the threshold is a launch's
  choice, not arithmetic, set per host class from measurements with an expert's own launch, as experts of 3 rows or more run (with the scratch's peak), and the plain path
  is taken only above it; where no crossover is measured, experts are read in place. The prototype on the 64 GB
  host, a layer's eight experts, µs: in place against decoded first, 234 against 317 at 16 rows, 419 against 406 at 32, 795 against 593
  at 64, 1,541 against 979 at 128. Prompt chunks of 512 rows give an expert about 16; larger calls would cross.
- **Dense experts routed on the device.** A step of its own, which serves resident plain experts too:
  - **Tables.** `Places` takes dense records as well as affine ones, per projection: an entry of the parts' addresses (one for plain,
    six for escaped), the escape count, its stride in `u64` words given to `order_route`, a nonzero first address for a present expert.
    Entries of one projection share a layout kind; escape counts may differ. A layer mixing plain and escaped experts lands. Building a
    table checks that the device reads by address; `Found` keeps the leases.
  - **The kernel.** `order_route`'s order is the combine's within each token, so neighbouring picks may name different experts: the
    routed form of `gemv_rows` shares the listed form's weight reader and arithmetic, but runs one pick per row of a tile, each finding its expert by address (`gemv`'s one-row arithmetic, plain or
    escaped). Gate and up read `x[pick / top]`, down reads `act[pick]` (`own`); each pick's output stays unweighted, and the existing
    weighted combine adds them.
  - **When the route stays.** As for affine experts today: a rank whose slots hold every expert it runs (`load.stay`, after preloading,
    under its placement) keeps whole layers, `Lists` holds them, and the backend takes all three projections; otherwise the layer lands.
- **Everywhere else** an escaped matrix is decoded before the product through the product contract's helper ([how
  a matrix is stored](../design/backends.md#what-every-backend-provides)): transposed, biased, turns and embeddings, by a Metal decode kernel for a call's
  distinct matrices at once, each decoded once into scratch released with the batch. CUDA decodes, then runs its products as today.

## Order

| | What | Shows |
| ---- | ---- | ---- |
| 1 | The layout, the codec and the CPU | Encode and decode: no escapes, a block whose escapes straddle lanes, every weight escaped (a decoder fixture: the encoder never makes it), bit offsets past 32 bits (computed, not allocated), zeros, subnormals, infinities and NaNs (bits kept), the last block, ties between exponents; descriptors from `parts`; `rows` of ranges, empty, nested and last; codes inconsistent with the counts, counts, starts and a truncated tensor refused by the host's decode. Through both loaders the CPU's products of an escaped matrix bitwise equal the plain one's, one and several rows; the affine format's dense matrices too; block-scaled formats refuse it |
| 2 | Copies | An escaped copy round-trips through rheon's reader and an independent safetensors reader, opens, verifies, and fails verify for a changed code, count, start, fraction, escape or padding; two matrices of one shape and one padded size with different escape counts, through a local catalog and through `Described`; a copy of a copy against its parent and the original, a subset, a whole model folder, with and without checksums; mixed escaped and paletted records; an all-ineligible selection (version 1); a version-1-only reader and an unknown encoding name refused where they resolve. Through the real reader by parts: bytes read straight and through the buffer, for escaped, plain and mixed records, and by whole records apart. On hardware: Qwen4's experts migrated and verified; each rank's largest record and its slots at each budget, from which the replay above is rerun |
| 3 | Metal: a call's experts in one launch | The listed form, for plain records: every template `Shape::launch` picks, `f32` and `bf16`; calls of experts of 0 to 2 rows, listed (gate and up in one launch to their own buffers), and of 0 to 17, launched an expert from 3 rows; an expert with no picks, incompatible matrices in one call (separate launches, each output range kept), offsets past 32 bits (computed, not allocated); bitwise equal to a launch per expert, outputs filled with a byte of their own first; a device that doesn't read by address launches per expert. Every model fixture on Metal gives its bytes; then every routed expert of Qwen4 through production dispatch at 1, 2 and 16 rows. Measured: decode and prompts on both host classes and two hosts, at each setup's tuning, against plan 38's build, with launches and steps a token from the trace |
| 4 | Metal: the escaped reader and the decoder | Every product `gemv_rows` serves, on escaped matrices, bitwise equal to plain, mixed escaped and plain experts in one call; each fallback (transposed, biased, turns, embedding) through the helper, one decode per distinct matrix, scratch released; the decoder equal to the host's; a corrupt count reads within the tensor. Then every routed expert of Qwen4 through production dispatch at 1, 2 and 16 rows |
| 4b | The reader by rows | Escaped in place against decoded-then-plain, each an expert's own launch (as experts of 3 rows or more run), at 16, 32, 64 and 128 rows an expert, on both host classes, the same selections, with the scratch's peak; the threshold set from where decoding first is faster, both paths bitwise equal to plain at every count; scratch a call takes and releases |
| 5 | Dense experts routed on the device | Plain and escaped dense experts picked on the device bitwise equal to the same picks read on the host: an id repeated across rows, different ids in one tile, both combine orders, escape counts that differ; a layer of mixed layouts lands; a full route's absent expert fails and an early route's gives zeros, as today |
| 6 | Ranks | A made-up model on 2 and 3 emulated ranks with uneven budgets, escaped records on some ranks and not others, both ways, and experts one rank only describes: logits bitwise equal to plain at every step, drafts and rejected checks included, the same token ids, and decoding goes on after a rejection |
| 7 | CUDA's decoder (its tests wait for a CUDA device) | As step 4's decoder tests; checking them once with the CPU in the device's place checks the tests, not the kernels |
| 8 | Measured | Below |

## Step 3, measured

Qwen4-35B-A3B in `bf16` through the ready-made engine at each setup's tuning, its layer that guesses on: step 3's build (`a622e5f`)
against plan 38's (`c1b0bdf`, control), alternating, a discarded warm-up run of each build first, the same ids in every pair. Decode: the 33-token prompt, 512
tokens, ms a token after the first eight rounds. Prompt: the 2,266-token prompt after a one-token warm-up, seconds. A difference is
this build's minus the control's, the mean over pairs as a share of the control's median, with its 95% interval. Launches and steps
a token are from one traced run of each, on the routing rank, over a window of 400 tokens' time (400 × the ms a token) ending at its
last command buffer.

| Setup | Decode, control | Decode, difference | Prompt, difference | Launches a token | Steps a token |
| ---- | ----: | ----: | ----: | ----: | ----: |
| 48 GB host alone, 24 GiB, copies on two disks, file cache purged each run | 54.6 ms | −1.95% (−2.39 to −1.51), 8 pairs | −0.03% (−0.56 to +0.50), 4 pairs | 1,503 → 735 | 589 → 586 |
| 64 GB host alone, 38 GiB (its file cache not purged) | 32.2 ms | −1.58% (−2.77 to −0.40), 6 pairs | −0.41% (−6.60 to +5.78), 8 pairs | 1,573 → 774 | 616 → 617 |
| Two hosts, every expert preloaded (33 and 31 GiB, split 52/48); launches and steps of the routing rank | 21.3 ms | −1.15% (−1.35 to −0.95), 8 pairs | −0.28% (−0.91 to +0.35), 4 pairs | 1,141 → 754 | 661 → 660 |

- **Decode gains everywhere.** Prompts stay within 1% on the 48 GB host and on two hosts; the 64 GB host's prompt interval is too wide
  to say. Launches a token halve on one host, and fall by a third on the routing rank of two; steps don't change, as the experts'
  launches already ran together. The two-host decode pairs were run twice: the first eight had two disturbed pairs (one arm at 39 ms a token, start
  times up to eight times their usual) and an interval of −11 to +27%; the rerun is above.
- **Why prompts launch an expert from 3 rows.** Before that rule, listing every call: prompts were 1.3% slower on the 48 GB host
  (+0.7 to +1.8, 4 pairs). The GPU time of a call of gate and up (the ignored test `listed_time_like_per_expert`, the 48 GB host):
  listed took 6% longer with 256 experts of 8 rows each, and a prompt chunk's skewed picks 5 to 20% longer.

## Step 4b, measured

The GPU time of 16 escaped experts' gate projections of Qwen4's shape (512 × 2,048, `bf16`), each an expert's own launch, read in
place against decoded first and then read plain: the ignored test `escaped_in_place_against_decoded_first`, medians of 20 rounds after 5,
from a second pass over the counts (the first warms the GPU), three runs on each host class. A difference is decoded first's time
minus in place's, as a share of in place's; the range is over the three runs.

| Rows an expert | 64 GB host: in place, µs | Decoded first, µs | Difference | 48 GB host: in place, µs | Decoded first, µs | Difference |
| ----: | ----: | ----: | ----: | ----: | ----: | ----: |
| 4 | 104 | 311 | +200% | 185 | 530 | +186% |
| 8 | 118–155 | 315 | +103 to +168% | 211 | 522 | +147% |
| 12 | 293–294 | 330–331 | +12 to +13% | 532 | 554 | +4% |
| 16 | 221 | 324 | +46% | 405 | 532 | +31% |
| 24 | 324–366 | 321 | −1 to −12% | 586 | 580 | −1% |
| 32 | 400–430 | 337 | −16 to −21% | 781 | 640 | −18% |
| 64 | 780–836 | 434 | −44 to −48% | 1,538 | 878 | −43% |
| 128 | 1,536 | 676 | −56% | 3,058 | 1,356 | −56% |

- **The threshold is 32 rows on both host classes** (`host.escaped_decoded_from` in the Qwen4 preset): decoding first is faster from
  32 rows, about even at 24 and slower below. A decoded expert's matrix is 2 MiB of scratch, held until its batch completes; in the
  engine, decoding first raised a long prompt's peak footprint by 0.35 GB on the 48 GB host ([below](#the-48-gb-host-alone)); a
  call's own scratch peak isn't measured. The test times both forms, in place first; `escaped_products_give_the_plain_ones_bytes`
  checks both against plain at 1 to 128 rows.
- **12 rows took longer in place than 16** on both hosts; not looked into, as both lie below the threshold.

## Measuring

As the [measuring skill](../../.agents/skills/bench-protocol/SKILL.md) says, with plan 38's build and step 3's launches in every arm. Qwen4-35B-A3B in `bf16`,
the ready-made tuning: the 33-token prompt with 512 tokens, the 2,266-token prompt, and the 24 mixed prompts; every run the same token
ids; each host's file cache purged before every run where the host allows it, else its cached pages reported.

| Arm | Records | Slots | Compares |
| ---- | ---- | ---- | ---- |
| A | Plain copies | The budget's | The control |
| B | Escaped copies | Exactly A's (`store.slots`) | B against A: smaller reads and escaped products, at equal room |
| C | Escaped copies | The budget's | C against B: more room, with what it changes (routing, guessing). C against A: what a user sees |

- **Where.** One host at each host class's tuning (38 GiB with 64 GB, 24 GiB with 48 GB); two hosts with every expert preloaded, where
  only products differ, then at budgets where misses return; and one 64 GB host holding every escaped expert, if the host's GPU may use
  that much (a setting of the host's, not rheon's).
- **Routing apart from compression.** Crossing into residency changes the route and may turn guessing off, so A, B and C run with
  routing as it falls for their room, reported per layer; a claim about room alone holds routing and guessing fixed across the arms it
  compares. A pair of its own isolates the route: the same escaped copy, the same slots and guessing, every expert held, landed against
  routed on the device. Each run's landings, placement, misses and peak memory are checked.
- **Reported.** Decode ms a token over a fixed window, launches and steps a token, prompt tokens a second warm, time to the first token cold, loads, bytes and
  straight reads per disk, the GPU's waits for experts, the rows each expert served per prompt chunk, peak memory, each rank's slots and
  largest record; residency and placement checked in each run's report.
- **Deciding** as for [paletted copies](../benchmarks/experts/paletted-two-hosts.md): C wins a workload if the 95% interval of its difference from A lies below zero, beyond the drift
  between A's runs, and the interval of prompts' relative change excludes a loss of more than 1%. The preset's copies become escaped for a host class, and for two hosts, only where
  C wins there.

## Step 8, measured

Qwen4-35B-A3B in `bf16` through the ready-made engine (uncommitted, on `92e527e` with steps 4b to 7, runner sha256 `ece6c65e…`) at each
setup's tuning, its layer that guesses on, greedy. The arms as above: A the plain copies, B the escaped copies at A's slots
(`store.slots`), C the escaped copies at the budget's; escaped arms decode experts of 32 rows or more in their own launch first. A
discarded warm-up run of each arm (not of D, below), then rounds of every arm, their order rotating. Decode: the 33-token prompt, 512 tokens, ms a token after the first eight
rounds. Prompt: the 2,266-token prompt after a one-token warm-up, seconds. A difference is the mean over rounds of one arm's minus the
other's, as a share of the other's median, with its 95% interval. Launches and steps a token are from one traced run of each, over the
last 400 tokens' time. Peak memory is the process's peak footprint. GB requested is what the store asked its sources for.

### The 48 GB host alone

24 GiB, the copies on two disks (each copy on both), the file cache purged before every run; 8 decode rounds and 4 prompt rounds. Arm D,
in prompt rounds only, is C reading every escaped expert in place.

| Arm | Slots × bytes | Decode, ms a token | Prompt, s | Peak memory, GB (decode / prompt) | GB requested (decode / prompt) | Launches / steps a token |
| ---- | ---- | ----: | ----: | ----: | ----: | ----: |
| A | 4,096 × 6.0 MiB | 51.31 (50.32–53.39) | 19.20 (18.70–19.68) | 32.4 / 33.1 | 119.3 / 144.1 | 740 / 590 |
| B | 4,096 × 4.375 MiB | 52.08 (51.95–52.22) | 19.81 (19.81–19.82) | 25.7 / 26.7 | 86.5 / 104.5 | 740 / 590 |
| C | 5,617 × 4.375 MiB | 44.35 (44.25–45.42) | 16.34 (16.32–16.34) | 32.7 / 33.7 | 63.1 / 79.0 | 758 / 604 |
| D | 5,617 × 4.375 MiB | | 17.50 (17.50–17.66) | – / 33.3 | – / 79.0 | |

- **C against A: decode −14.10% (−16.61 to −11.58), prompts −14.90% (−18.53 to −11.27).** A's runs spread over 3.1 ms, less than
  the 7.2 ms difference. By the rule above, C wins on this host.
- **The room, C against B: decode −14.62% (−15.22 to −14.02), prompts −17.57% (−17.64 to −17.49).**
- **The layout at equal room, B against A: decode +0.75% (−1.45 to +2.94), prompts +3.23% (−0.46 to +6.93).** B reads 27% fewer
  bytes; in one traced run of each, its command buffers kept the GPU busy 27.5 ms a token against 24.4, and the gaps between them
  took 24.9 against 28.0. The trace times whole command buffers, so it doesn't isolate the experts' products or the reads. The
  difference's interval spans zero: inconclusive.
- **Decoding first, C against D: prompts −6.91% (−7.70 to −6.12),** at 0.35 GB more peak memory.
- **Warm prompt throughput** (the 2,265 tokens read after the warm-up, over the median time): A 118, B 114, C 139, D 129 tokens a
  second.
- **The same 512 and 32 token ids in every run;** every layer landed in every arm (44 landings a decode and check), so routing didn't
  change between arms.

### The 64 GB host alone

38 GiB, each copy on the host's one disk. This host can't purge its file cache without a password, so each run logs the host's
file-backed pages first: 7.3 to 9.2 GB before timed runs. B, C and D read one copy, so pages one leaves may serve the next. 8 decode
rounds and 4 prompt rounds; D as above.

| Arm | Slots × bytes | Decode, ms a token | Prompt, s | Peak memory, GB (decode / prompt) | GB requested (decode / prompt) | Launches / steps a token |
| ---- | ---- | ----: | ----: | ----: | ----: | ----: |
| A | 6,485 × 6.0 MiB | 31.09 (30.84–31.30) | 12.11 (12.10–12.15) | 47.5 / 48.2 | 77.9 / 93.3 | 772 / 615 |
| B | 6,485 × 4.375 MiB | 33.22 (32.86–33.57) | 12.30 (12.29–12.63) | 36.6 / 37.7 | 56.5 / 67.7 | 767 / 611 |
| C | 8,894 × 4.375 MiB | 28.00 (27.59–29.28) | 7.70 (7.64–7.91) | 47.7 / 48.7 | 51.7 / 51.5 | 777 / 619 |
| D | 8,894 × 4.375 MiB | | 8.37 (8.31–8.43) | – / 48.4 | – / 51.5 | |

- **C against A: decode −9.40% (−10.91 to −7.88), prompts −36.17% (−37.87 to −34.47).** A's runs spread over 0.5 ms, less than the
  2.9 ms difference. By the rule above, C wins on this host.
- **The room, C against B: decode −15.16% (−16.97 to −13.35), prompts −37.72% (−38.48 to −36.96).**
- **The layout at equal room, B against A: decode +6.80% (+6.18 to +7.42), prompts +2.12% (−0.21 to +4.45).** Decode takes longer
  at equal room; prompts are inconclusive. The comparison is end to end and doesn't isolate the products' time.
- **Decoding first, C against D: prompts −7.55% (−9.32 to −5.79),** at 0.35 GB more peak memory.
- **Warm prompt throughput:** A 187, B 184, C 294, D 271 tokens a second.
- **The same 512 and 32 token ids in every run;** every layer landed in every arm.

### Two hosts, every expert preloaded

The 64 GB host routes, 33 GiB, its copy on its disk (escaped: a copy of the experts it runs); the 48 GB host serves, 31 GiB, its copies
on two disks; split 52/48, every expert preloaded. Every layer's experts are split between the hosts, so its picks are dispatched on
the host in every arm, and an expert of 32 rows or more decodes first. Only the serving host's file cache is purged. C would hold what B holds, so it isn't run. 8 decode rounds and 4 prompt rounds; A's warm-up failed to set up and
wasn't rerun.

| Arm | Slots × bytes, routing / serving | Decode, ms a token | Prompt, s | Peak memory, GB, routing / serving (decode) |
| ---- | ---- | ----: | ----: | ----: |
| A | 5,632 / 5,290 × 6.0 MiB | 21.01 (20.83–21.52) | 4.30 (4.29–4.36) | 42.2 / 33.5 |
| B | 5,632 / 5,290 × 4.375 MiB | 22.99 (22.80–23.21) | 5.35 (5.33–5.53) | 32.8 / 24.7 |

- **B against A: decode +9.16% (+7.87 to +10.45), prompts +24.95% (+22.48 to +27.42); the same ids in every run.** With nothing left
  to read, only the products differ, and the escaped ones are slower. Escaped copies don't win here; two hosts holding every expert
  stay plain. Without the first decode round, about +9.1%. Warm prompt throughput: A 526, B 424 tokens a second.

### Two hosts, 24 GiB each

As above, at 24 GiB on each host, preloading what the room holds; 8 decode rounds and 4 prompt rounds, all three arms. A and B hold
4,096 slots on each host, fewer than the 5,465 and 5,031 experts each runs; C's 5,617 hold every one, so it reads nothing after its
preload. Every arm's routes land, as above.

| Arm | Decode, ms a token | Prompt, s | Peak memory, GB, routing / serving (decode) | Routing host's GB requested (decode / prompt) |
| ---- | ----: | ----: | ----: | ----: |
| A | 25.75 (25.39–25.92) | 5.84 (5.82–6.12) | 32.6 / 26.0 | 38.3 / 39.3 |
| B | 27.44 (27.21–27.73) | 6.67 (6.65–6.83) | 25.7 / 19.2 | 27.7 / 28.5 |
| C | 23.04 (22.73–23.13) | 5.36 (5.36–5.38) | 32.7 / 26.2 | 24.9 / 24.9 |

- **C against A: decode −10.59% (−11.33 to −9.86), prompts −9.20% (−13.23 to −5.17); the same ids in every run.** A's runs spread
  over 0.5 ms, less than the 2.7 ms difference. C wins at this room, reading only its preload. Warm prompt throughput: A 388, B 339,
  C 422 tokens a second.
- **B against A: decode +6.64% (+6.18 to +7.10), prompts +13.72% (+8.54 to +18.90).** At equal slots, the slower products outweigh
  the smaller reads.
- **Against more room:** A at 33 and 31 GiB (above) decodes in 21.01 ms, 2.0 ms faster than C at 24 GiB each, whose budgets total
  16 GiB less.

### What it shows

Escaped records pay where their room changes what a host holds, as on either host class alone and on two hosts at 24 GiB each. Where
every plain expert is already held they cost: two hosts holding every expert took 9.2% more time a token and 25% more a prompt, as
only the products differ there. At equal room, B against A is inconclusive on the 48 GB host and 6.8% slower in decode on the 64 GB
host. Escaped copies are for a host whose room doesn't hold every plain expert (both host classes alone at their tuning); two hosts
holding every expert stay plain. The preset is unchanged until the mixed prompts check C's wins, as they did for paletted copies.

Not measured yet: one 64 GB host holding every
escaped expert, and with it the pair of every expert held, landed against routed on the device (two hosts' split layers always land);
the mixed prompts; and of what "Reported" lists, two hosts' launches and steps, loads and straight reads per disk, the GPU's waits for
experts, the rows each expert served per prompt chunk, the routing host's cached pages, and time to the first token cold.

## Not in this plan

- **Entropy-coded exponents** (Huffman): records 66.5% of plain, but each restart decodes serially, and no in-register form fits the
  product's lanes; decoding and then multiplying took 289 µs an expert on the 48 GB host, against 26 for the plain product.
- **GLM-5.3's 4-bit experts:** their codes carry 3.75 bits of 4, so Huffman makes records 5.2% smaller, but decoding one expert took
  longer than reading the bytes it saves; palettes stay its encoding.
- **Delta and frame-of-reference codings** of exponents gave larger records than escapes.
- **A product arithmetic chosen for a faster decode** (other lanes or sums): a separate decision under [numbers](../design/numbers.md).
- **Escaped non-expert weights,** read once and resident, and **two tiers** of records, which give back the room.
