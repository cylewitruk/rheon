# Packed slots, replayed

**What was measured.** What a store reads when its slots are [as large as their experts' records](../../design/experts.md#packed-slots) and
packed into one range of memory, against equal slots as large as the largest record and against a budget of bytes without places, for
records of like and unlike sizes; whether the experts it lets go of are worth little; and whether moving experts together, or out of memory
that is given back, is worth its copies; and slots of [a few sizes](#a-few-sizes-of-slots). By replay, on the books alone, where nothing is
read and no store runs; then [from disk](#from-disk), through the store, where requests' waits are timed. No model runs, and no token is
timed. The last section times memory on Metal.

**Requests.** Made from how often each of GLM-5.3-Flash's experts was used over the [24 mixed prompts](../../../bench/prompts/README.md):
43 layers of 288 experts, one row a token, eight picks a layer. Each session of tokens tilts every expert's popularity anew (by *e* to a
normal number), and 35% of picks repeat one of the layer's last four tokens. Also one recording of a real run: DeepSeek-V4.1-Flash
decoding 63 tokens after a short prompt, 40 layers, six picks a row; its requests are real, but its experts are given the sizes below too,
not their own, the least used half by the recording's own counts. An expert is in use through its request and the next. What stays goes by
the builder's default rule (`Faded`, half-lives of 8 and 32 steps, the second weighted 0.2). The first 30% of requests aren't counted (25%
of the recording's).

**Sizes of records:**

| Mix | Records |
| ---- | ---- |
| Paletted | GLM-5.3's 4 bits with [palettes](paletted-migration.md): 793 to 802 pages of 16 KiB, as often as in a rank's real copy |
| Escaped | Qwen4's [`bf16`, escaped](escaped-experts.md): 277 to 280 pages: a sweep of its real experts' payloads, and two pages for what a record as built adds |
| Plain and escaped | Qwen4's, escaped for the half of each layer used least, plain (384 pages) for the rest: no answer changes |
| 4 and 2 bits | Paletted 4 bits, and 2 for the half used least |
| 2 to 8 bits | 2, 3, 4, 6 or 8 bits at random, 480 to 1,632 pages |
| Any size | Any number of pages from 432 to 1,296 |
| 0.5 to 14 MB | 31 to 864 pages, as many between 1 and 2 MB as between 5 and 10 |
| Two models in turn | 13 MB and 0.6 MB records in alternate layers, each asked for in alternate sessions. Made up to find faults: a store belongs to one model |

The last six are made up in part: no such checkpoint was run, and fewer bits would change a model's answers.

**Hardware and revision.** An Apple M4 Max (64 GB). `bench/`'s `arena` at `e828c5e` with the change that adds this record and the moves
below, which it doesn't keep (binary sha256 `709cbcd0…`). Raw results: `expert-packing-2026-12-25`, kept outside the repository with that
source.

## What is read

GiB read, more than under a budget of the same bytes without places, which drops the experts worth least until the new one fits: a
baseline, not a bound, as another rule may read less. Mean and range of 12 replays: 12, 24, 36 and 48 GiB, three seeds each, 600 tokens in
sessions of 150. "Least first" is the same arena, dropping those worth least, wherever they are, until it fits (`Clearing::Least`). The
last column is what neighbours read next to equal slots.

| Mix | Equal slots | Least first | Neighbours, the default | Next to equal slots |
| ---- | ---- | ---- | ---- | ---- |
| Paletted | 0.4% (0.2–0.6) | 1.7% (1.2–2.4) | 0.6% (0.2–1.1) | −0.3 to +0.8% |
| Escaped | 1.8% (0.5–4.3) | 2.1% (1.3–3.4) | 0.1% (0.0–0.3) | −4.0 to −0.3% |
| Plain and escaped | 21% (7–47) | 2.9% (2.5–3.4) | 1.2% (0.6–2.0) | −31 to −5% |
| 4 and 2 bits | 13% (5–21) | 2.9% (1.9–3.7) | 0.6% (0.1–1.0) | −17 to −4% |
| 2 to 8 bits | 33% (15–47) | 2.4% (1.8–3.2) | 0.8% (0.3–1.3) | −32 to −12% |
| Any size | 27% (14–38) | 3.3% (2.6–3.7) | 1.8% (1.3–2.3) | −26 to −11% |
| 0.5 to 14 MB | 573% (111–1,469) | 6.0% (0–12.7) | 1.8% (0–3.8) | −94 to −52% |
| Two models in turn | 82% (39–142) | 1.4% (0.3–2.4) | 0.9% (0.4–1.9) | −58 to −28% |

The recording, one replay each at 8, 16 and 24 GiB: neighbours read −0.2 to +3.1% next to the budget, and next to equal slots −0.1 to
+0.4% paletted, −0.1 to 0% escaped, −3.6 to +1.1% plain and escaped, −9 to +1% 4 and 2 bits, −26 to −15% 2 to 8 bits, −21 to −12% any size
and −48 to −34% 0.5 to 14 MB.

- **Like sizes gain nothing worth having, unlike ones much.** Of the mixes that change no answer, plain and escaped gains.
- **Neighbours leave few gaps:** 0 to 3.1% of the room holds nothing where it is full (0.5 to 5.7% least first).
- **A buddy allocator** wastes what it rounds up: 17% (paletted) to 233% (escaped) more reads on average. First fit reads more than the
  smallest hole or two-level segregated fit, which read alike.

**Finding room,** µs a request that loads, its layer put in order again included, at 36 GiB, the ranges of three runs' p50 and p99, one
thread, the last 210 of 300 tokens, victims not ranked:

| Mix | Equal slots | Least first | Neighbours |
| ---- | ---- | ---- | ---- |
| Paletted | 1.9, 2.5–2.6 | 2.5, 4.5–4.6 | 6.1–6.2, 15–16 |
| 2 to 8 bits | 1.6, 2.1–2.2 | 1.9, 3.2–3.3 | 7.8–7.9, 21 |
| Any size | 1.7, 2.2–2.3 | 1.4, 4.0–4.2 | 9.4–9.5, 25–26 |
| 0.5 to 14 MB | 1.9–2.0, 2.5–2.6 | 3.0, 6.3–7.0 | 3.2–3.3, 53–55 |

## Which experts leave

Each expert that leaves, ranked by worth among those idle just before, by their pages: 0% is worth least. And the bytes that left and were
read again within ten tokens, against the budget's. The same replays, but for those of 0.5 to 14 MB at 48 GiB, where nothing leaves.

| Mix | Above half: mean, worst replay | The highest | Read again: neighbours, budget |
| ---- | ---- | ---- | ---- |
| Paletted | 0, 0 | 56% | 26.5%, 26.2% |
| Escaped | 0, 0 | 36% | 11.4%, 11.4% |
| Plain and escaped | 0, 0 | 36% | 15.0%, 14.8% |
| 4 and 2 bits | 0.01%, 0.05% | 72% | 25.0%, 24.7% |
| 2 to 8 bits | 0.17%, 0.69% | 91% | 29.9%, 29.5% |
| Any size | 0.09%, 0.38% | 80% | 28.3%, 27.6% |
| 0.5 to 14 MB | 0.04%, 0.14% | 77% | 12.9%, 12.3% |
| Two models in turn | 0.01%, 0.03% | 83% | 16.6%, 16.3% |

**Room left over has to count.** Before it did, the two models in turn read 12.6% more than the budget on average, and at 24 GiB 86% of
what left was worth more than half of what was idle: small records worth much left for small ones, as a large one worth little costs more
in all. A page left over is now worth what one of the expert worth least is, if some expert fits there. Prices from further up (what 1 to
64 of the largest records would push out) read more on average.

## Moving experts

None was kept. A copy of 13 MB takes 0.19 ms (below), a read 1.1 to 2.2 ms at the 6 to 12 GB/s of [these disks](reading.md), so a copy is
taken to cost 12% of a read. "Saved" is of the reads of neighbours alone, as if copies were free; "net" takes them off.

| Moves | Saved | Copied, of what is read | Net |
| ---- | ---- | ---- | ---- |
| Records slide to join gaps before neighbours leave, up to 4 times what is needed | −0.1 to 0.1% | 0 to 2% | −0.1 to 0.1% |
| The same before those worth least leave | −1.8 to 0.4% | 0 to 76% | −9 to 0% |
| Everything idle slides together every 250 tokens | −0.1 to 1.3% | 0 to 2.9 times | −33 to 0% |
| Every 100 tokens | −0.2 to 2.3% | 0 to 5.7 times | −64 to 0% |
| Every 10 tokens | −0.3 to 2.7% | 0 to 52 times | −604 to 0% |

The slides: six mixes at 24 and 48 GiB, 400 tokens. Together: the same mixes at 12 to 48 GiB, 750 tokens, one seed.

- **There is little to gather.** Each load clears neighbours and takes in the gaps beside them, so a full arena stays joined. To free one
  record's room, neighbours' replays would slide 5 to 1,141 times its size (each replay's median, sampled every 97 requests), where that
  was possible at all.
- **Not moving isn't free:** what is left to gain is the 0.1 to 1.8% above the budget.

## Giving memory back

A store gives 4 GiB back after 510 tokens (12 where noted); GiB read in the next 200 tokens, means of three seeds. Dropped: the blocks of
1 GiB whose experts are worth least, whole. Moved: the same, but their experts worth more than what would leave for them elsewhere, or
four times as much, move there first. Either way what is in use moves (under 0.1 GiB), as a store would wait for it instead.

| Mix, from | Budget | Equal slots | Dropped | Moved: saved, copied | Four times: saved, copied |
| ---- | ----: | ----: | ----: | ---- | ---- |
| Paletted, 40 GiB | 245.9 | 246.8 | 247.0 | 0.4, 3.5 | 0.2, 0.4 |
| Escaped, 50 GiB | 5.8 | 6.2 | 6.2 | 0.2, 3.2 | 0.2, 3.2 |
| Plain and escaped, 40 GiB | 38.4 | 46.8 | 39.7 | 0.5, 3.6 | 0.5, 2.5 |
| Plain and escaped, 40 GiB, 12 back | 59.2 | 67.3 | 61.0 | 0.9, 8.1 | 0.8, 5.4 |
| 4 and 2 bits, 40 GiB | 175.7 | 200.3 | 177.1 | 0.5, 3.5 | 0.3, 0.6 |
| 2 to 8 bits, 40 GiB | 350.0 | 508.4 | 352.4 | −0.2, 3.5 | −0.2, 0.3 |
| 0.5 to 14 MB, 24 GiB | 45.6 | 127.2 | 47.0 | 0.4, 3.2 | 0.4, 1.8 |

- **Dropping whole blocks is nearly as good as it gets:** 0.5 to 6.3% above the budget over 14 cases. As much has to go either way, and
  what a move keeps is worth little more than what it pushes out.
- **Moves save at most 0.9 GiB, once,** as means of three seeds, mostly in the first ten tokens (up to 24% of their reads).
- **Blocks of 1 GiB cost nothing that shows before that:** within 0.3% of what blocks of 4 GiB read over 100 tokens, from 24 and 40 GiB.
  The store makes the fewest blocks it can, and can't give any back yet.

## A few sizes of slots

Instead of an arena, slots of up to so many sizes: those that waste the fewest pages for the records there are, the memory divided among
them for good. A record takes the smallest slot free that holds it; if none is, the expert worth least leaves the smallest size that has
one idle. Letting the one worth least of all sizes leave read more nearly everywhere, and weighing it by its slot's pages about as much.
The memory is divided by:

- **Records:** as many of each size as there are.
- **Training:** the slots' pages for what the budget of bytes held over the last 420 of 600 other tokens, made from the uses over the 24
  mixed prompts. For the recording those are uses of other text; for the made requests, other sessions of the same popularity.
- **Hindsight:** the same, over the very requests that are counted.

However it is divided, each size first has slots enough that all experts of any two layers fit at once. Without that, slots divided by use
had no room for some requests in 8 and 12 GiB, and nor had sizes nearly alike, of which the largest few got a slot or two. All count only
the experts that are asked for in the replay (6,000 of the copy's 6,665, for the recording), which no store knows beforehand.

GiB read next to neighbours, on the books: means over 8, 12, 20 and 30 GiB of the GLM-5.3-Flash recording [below](#from-disk), and over the
made requests above (12 to 48 GiB, three seeds). Binary sha256 `79f0d8ca…`.

| Mix | Requests | One size | Three, records | Five, records | Five, training | Five, hindsight |
| ---- | ---- | ----: | ----: | ----: | ----: | ----: |
| Paletted | Recorded | −0.5% | −0.7% | −0.6% | −0.6% | −0.5% |
| | Made | −0.2% | −0.4% | −0.3% | −0.3% | −0.3% |
| Plain and escaped | Recorded | +47% | +6% | +6% | +1% | −0.8% |
| | Made | +19% | +13% | +13% | −0.8% | −0.7% |
| 4 and 2 bits | Recorded | +13% | +5% | +5% | −1.4% | −0.9% |
| | Made | +10% | +7% | +7% | −0.3% | −0.2% |
| 2 to 8 bits, by chance | Recorded | +32% | +6% | −0.7% | −0.5% | −0.8% |
| | Made | +32% | +6% | −0.4% | −0.4% | −0.4% |
| Widest for the most used | Recorded | +17% | +8% | +4% | −0.3% | −0.5% |
| | Made | +17% | +14% | +9% | +0.1% | 0.0% |
| Narrowest for the most used | Recorded | +47% | +18% | +11% | +0.3% | +0.2% |
| | Made | +50% | +21% | +14% | +0.2% | +0.4% |
| Any size | Recorded | +27% | +9% | +5% | +5% | +5% |
| | Made | +25% | +8% | +5% | +5% | +5% |

- **Where records have few sizes, a slot size for each reads as much as the arena on average, if the memory is divided by how the experts
  are used.** Uses of other text did about as well as hindsight, but not everywhere: plain and escaped, the recording at 30 GiB reads 9%
  more. Divided by the records alone, it reads 4 to 14% more where size goes by use.
- **Where sizes are many, the arena reads less:** five sizes of slots read 5% more, eight 2.5%.
- **In 40 GiB the arena's lead is larger there.** With the sizes of all of the copy's records, as a store would know them, and the recording:
  five sizes divided by training read 1.7% less to 0.6% more for the four mixes of 2 to 8 bits, 1% more for records as they are, 9% more for
  4 and 2 bits, and 15% more for any size (eight sizes, 8.5%). [From disk](#a-few-sizes-from-disk).

## From disk

`bench/`'s `reads` asking the real store on Metal, which reads the real files past the system's cache, what a recording says was asked, on a
clock that [reacts](../../design/experts.md#recording-and-replay): a request that waits longer puts off what came after it. No expert runs.

- **The recording:** GLM-5.3-Flash's routing rank of two hosts, 4 bits, live with 40 GiB of plain records' slots (3,034): a prompt, then
  3,181 needed requests of decoding, its guesses of experts among them. Its files are that rank's real [paletted
  copy](paletted-migration.md), 6,665 experts, on the host's internal disk.
- **Records** are read as if they were of the sizes below. The reads and the room are real; the bytes are no expert.

  | Mix | Records |
  | ---- | ---- |
  | Alike | As the copy has them, 793 to 802 pages |
  | 4 and 2 bits | The half of each layer's needed experts that the recording, its prompt too, uses least end after 56% of their bytes: 2,989, chosen with hindsight |
  | 2 to 8 bits | 480, 672, 864, 1,248 or 1,632 pages, by chance; the longer ones go on with the bytes of the next experts |
  | Widest for the most used | The same five sizes, as many of each in every layer, by the uses over the 24 mixed prompts and not by the recording |
  | Narrowest for the most used | The same, the other way around |

- **Settings:** the family's preset, `store.gib` as given, `host.awake` off, an Apple M4 Max (64 GB). Equal and packed ran in pairs, every
  other pair in turned order, after a run that isn't counted: those of 2 to 8 bits and four of the eight alike next to each other, the rest
  with other runs between. The rules for the 2 to 8 bits and for no worse were written down before those runs. No run counted here failed,
  parted from its recording or swapped. `e828c5e` with the change that adds this record (binaries sha256 `4f5aed25…` and `93baadb0…`).
- **The machine was in use.** Load averages were 1.2 to 4.3 for the records alike and of 4 and 2 bits, but 1.3 to 29 for those of 2 to 8
  bits, whose times spread more for it.

GB read are what the readers read, for the prompt, decoding and guesses: 0.1% more than the store asked for, as whole blocks are read.
Loads are those of decoding, guesses among them, used or not. Decoding is from its start to the last needed request. Means; "next to
equal" is the mean of the pairs' ratios with its 95% interval (Student's, of logarithms).

| Records, room | Pairs | Read, GB: equal, packed | Next to equal | Loads: equal, packed | Decoding, s: equal, packed | Next to equal |
| ---- | ----: | ---- | ---- | ---- | ---- | ---- |
| Alike, 12 GiB | 8 | 236.1, 238.2 | +0.9% (0.8 to 1.0) | 12,303, 12,467 | 26.2, 26.0 | −0.6% (−5.5 to +4.7) |
| Alike, 20 GiB | 8 | 198.5, 199.6 | +0.5% (0.4 to 0.6) | 9,428, 9,511 | 20.2, 20.0 | −1.0% (−2.5 to +0.5) |
| 4 and 2 bits, 12 GiB | 4 | 201.1, 200.9 | −0.1% (−0.3 to +0.1) | 12,566, 12,443 | 22.7, 22.6 | −0.4% (−4.0 to +3.3) |
| 4 and 2 bits, 20 GiB | 4 | 166.2, 163.3 | −1.8% (−2.0 to −1.6) | 9,775, 9,458 | 17.6, 17.0 | −3.0% (−4.9 to −1.2) |
| 2 to 8 bits, 12 GiB | 3 | 348.1, 311.1 | −10.6% (−11.8 to −9.4) | 15,872, 13,448 | 39.2, 32.9 | −14% (−44 to +30) |
| 2 to 8 bits, 20 GiB | 3 | 305.8, 262.7 | −14.1% (−15.1 to −13.1) | 13,242, 10,489 | 34.3, 30.4 | −11% (−46 to +44) |
| The same, drawn anew, 20 GiB | 3 | 304.2, 262.1 | −13.9% (−14.2 to −13.5) | 13,262, 10,540 | 38.8, 29.1 | −25% (−40 to −7) |
| Widest for the most used, 12 GiB | 3 | 382.5, 358.4 | −6.3% (−7.9 to −4.6) | 15,769, 14,493 | 44.7, 38.9 | −13% (−28 to +5) |
| Widest for the most used, 20 GiB | 3 | 330.2, 299.3 | −9.4% (−9.6 to −9.1) | 13,108, 11,492 | 37.5, 34.6 | −8% (−16 to +1) |
| Narrowest for the most used, 12 GiB | 3 | 306.7, 263.7 | −14.0% (−14.9 to −13.1) | 16,010, 12,289 | 33.0, 26.9 | −18% (−23 to −14) |
| Narrowest for the most used, 20 GiB | 3 | 274.4, 229.0 | −16.5% (−18.1 to −14.9) | 13,397, 9,546 | 29.4, 23.5 | −20% (−38 to +3) |

- **2 to 8 bits: packing reads 6 to 17% less, in every pair.** Decoding took less in 20 of 21 pairs. How much less isn't settled: only two
  of the seven cases are clear of none at 95%, with three pairs of each, equal slots first in two, on a machine in use.
- **4 and 2 bits: at 20 GiB decoding takes 3% less, at 12 GiB as long.** Small records are the seldom used ones there, so probably few of
  them are held and little room is won; what was held wasn't counted.
- **Alike, packing reads 0.5 to 0.9% more, and no slowdown shows.** The rule was a one-sided 95% bound under 1% in both rooms, over four
  pairs that had run before it was written, not next to each other and without the calls' times below, and four after. At 20 GiB it holds
  (+0.2%; the later four alone, −0.2%). At 12 GiB it doesn't (+3.6%; alone, +3.4%), so no worse isn't shown there.
- **Smaller records are faster in either kind of slots.** Records of 4 and 2 bits next to those alike, four pairs a room: decoding took 13
  to 15% less, and 15 to 18% fewer bytes were read. Most of that is the smaller reads, not the packing.
- **Prompts** differed by less than 5% as means of every case, either way.
- **Two earlier sessions agree,** on a machine more in use: alike, 0.6 to 1.0% more read in seven pairs at 12 GiB, decoding less in three; 4
  and 2 bits, 1.4 to 1.8% less in seven at 20 GiB, decoding less in all.
- **Readiness has to be asked for once.** At first each packed slot asked for its block to be [kept ready](memory-kept-ready.md) as it was
  made, so the first request waited about 350 ms for the whole block, and prompts took 2.7 to 5.2% longer in three rounds. Now each block
  is asked for as the store is made, before the replay's clock starts.
- **What was loaded is right:** in passes of their own at 12 GiB, all 9,382 loads of a packed store of 4 and 2 bits, all 8,468 of one of 2
  to 8 bits, and all 7,959 of an equal one, the widest most used, matched the files read another way. Those passes wait for their checks, so
  they gave up requests and skipped guesses that the timed runs made.

**What the caller spends in the store.** The replay's clock moves only by waits for loads, so calls that found something to do were timed
apart, in the same runs, over decoding's 3,181 needed requests and 11,377 guesses. A call is one request, of all its experts: it takes the
store's lock, finds room, queues reads and records itself. Reading, giving leases back and calls that failed aren't in it. Medians and p99,
µs, as the median of the runs; all calls of a run, ms, as a mean. "All of one size" cuts every record to 793 pages, so that only the books
differ.

| Records, room | Slots | Needed, all there | Needed, loads | A guess | All needed, ms | All guesses, ms |
| ---- | ---- | ---- | ---- | ---- | ----: | ----: |
| All of one size, 12 GiB | Equal | 3.7, 9.0 | 7.3, 44 | 5.1, 16 | 27 | 65 |
| All of one size, 12 GiB | Packed | 4.6, 12 | 9.6, 53 | 8.4, 24 | 35 | 99 |
| All of one size, 20 GiB | Equal | 3.9, 10 | 7.0, 53 | 4.8, 18 | 26 | 64 |
| All of one size, 20 GiB | Packed | 4.6, 12 | 9.0, 57 | 6.4, 25 | 33 | 92 |
| Alike, 12 GiB | Equal | 4.4, 11 | 7.9, 53 | 5.5, 16 | 30 | 70 |
| Alike, 12 GiB | Packed | 5.0, 13 | 10.9, 65 | 11.6, 46 | 45 | 147 |
| Alike, 20 GiB | Equal | 4.4, 10 | 7.6, 55 | 5.2, 18 | 27 | 68 |
| Alike, 20 GiB | Packed | 5.0, 13 | 10.2, 87 | 7.2, 67 | 47 | 163 |
| 2 to 8 bits, 20 GiB | Equal | 6.8, 35 | 11.8, 56 | 7.1, 37 | 45 | 95 |
| 2 to 8 bits, 20 GiB | Packed | 7.5, 20 | 15.4, 124 | 9.9, 95 | 65 | 193 |

- **A needed request costs under 1 µs more where all is there,** and 2 to 4 µs more where something loads, at the median. Over a run's 20 to
  26 s, records alike take 15 to 20 ms more for needed requests and 76 to 95 ms for guesses.
- **These are times of callers, not time lost:** guesses are asked beside the work they are for, so the sum bounds nothing a token would wait.

### In 40 GiB

What a live run of this rank has. The same recording, copy and mixes, four pairs a case next to each other, every other pair in turned order,
the rules written down first; load averages of 1.1 to 5.1, no run counted here swapped out. "Later" is from the 1,591st needed request on.
Loads are decoding's, guesses among them, used or not. The last column is the share of needed requests that waited for nothing.

| Records | Read, GB: equal, packed | Loads: equal, packed | Decoding, s: equal, packed | Decoding, next to equal | Later decoding | Without a wait |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| Alike | 137.3, 137.1 | 4,749, 4,738 | 11.7, 11.6 | −0.5% (−3.0 to +2.2) | −0.2% | 49%, 49% |
| 4 and 2 bits | 108.6, 101.1 | 5,183, 4,482 | 10.1, 9.3 | −8.2% (−9.1 to −7.2) | −9.9% | 52%, 60% |
| 2 to 8 bits | 242.2, 191.1 | 9,304, 6,009 | 24.0, 16.6 | −31% (−32 to −29) | −34% | 14%, 32% |
| The same, drawn anew | 241.0, 189.9 | 9,336, 6,000 | 26.0, 17.0 | −34% (−44 to −23) | −41% | 14%, 33% |
| Widest for the most used | 255.1, 214.4 | 9,216, 7,030 | 26.2, 20.1 | −23% (−32 to −14) | −24% | 14%, 25% |
| Narrowest for the most used | 224.8, 169.1 | 9,451, 4,943 | 22.5, 13.9 | −38% (−44 to −32) | −44% | 16%, 42% |

- **Packing saved more in 40 GiB than in 12 or 20.** 2 to 8 bits: 23 to 38% of decoding as means of a case, in all 16 pairs, against 8 to
  25% there. In little room nearly every request waits for some expert in either kind of slots; here packing makes whole requests ready.
- **Alike, no clear difference.** The one-sided 95% bound of decoding is +1.5%, over the 1% asked for, so no worse isn't shown here either.
- **Prompts** differed by at most 1.4% as means: from an empty store, most of what a short prompt loads it needs once.
- **Mixed isn't faster than alike as such:** 2 to 8 bits are 4.6 on average, and decode slower than 4 bits throughout, in either kind of
  slots.

**How far to trust it.** The same replay finds a gain that is known live, 7.4% of decoding for [7.7% more
slots](reacting-replay.md#on-a-real-checkpoint). The arena holds far more than that above equal slots here (on the books, 1.4 to 2.0 times
the bytes of records of 2 to 8 bits), so that is no proof for these.

### A few sizes from disk

The store has slots of a few sizes too (`SizedSlots`): made for good, a record in the smallest free that holds it, or else in the place of the
expert worth least among the smallest that hold it. Five sizes, divided by training as above over all 6,665 records, next to the arena in 40
GiB, the recording and copy as before (`reads`, sha256 `03395375…`). Any size is 432 to 1,296 pages by chance. Three pairs a case next to each
other, in turned order. Means; ratios with 95% intervals, wide for so few pairs.

| Records | Read, GB: arena, five sizes | Loads: arena, five sizes | Decoding, s: arena, five sizes | Decoding, next to the arena | Without a wait |
| ---- | ---- | ---- | ---- | ---- | ---- |
| 2 to 8 bits, by chance | 191.0, 191.4 | 6,010, 5,806 | 16.9, 17.1 | +1.1% (−7.3 to +10.2) | 32%, 33% |
| Narrowest for the most used | 168.1, 167.9 | 4,890, 4,621 | 14.8, 14.7 | −0.7% (−16.6 to +18.3) | 42%, 43% |
| 4 and 2 bits | 100.6, 104.7 | 4,433, 4,192 | 9.7, 10.0 | +2.6% (−13.5 to +21.7) | 59%, 59% |
| Any size | 155.4, 162.8 | 5,270, 5,673 | 14.8, 15.6 | +5.5% (+2.0 to +9.1) | 40%, 37% |

- **Any size: five sizes of slots decode 5.5% slower,** in all three pairs, two of them while the machine was busiest. The other three cases
  aren't settled by three pairs; no case is shown to be faster than in the arena.
- **Their books cost the caller less.** Needed requests for something still to load, begun before or not: 9 to 14 µs at the median and 57
  to 92 at p99, against 11 to 17 and 133 to 220 in the arena. The clock counts them only where they put off the end of a load.
- **What training knows favours the narrowest for the most used,** whose widths come from the same counts. It knows nothing of 4 and 2 bits,
  whose small records are those that the recording itself uses least.
- **The machine was in use:** load averages of 3 to 34, as something else compiled. Four pairs in which a run swapped out over 64 MiB don't
  count and were run again once it was quieter, rather than all in less room, as the rule written before said: take these as exploratory. With
  them in, the four cases are +0.5%, +4.9%, +2.4% and +5.5%, and still only the last is clear of none.
- **What was loaded is right:** in a pass of its own at 12 GiB, all 12,336 loads of such a store, of any size, matched the files read
  another way. The binary is older than two fixes to `stay`, which the replay leaves off.

## Memory on Metal

`bench/`'s `arena_memory` (binary sha256 `debca751…`): a record of 13.07 MB in a buffer that stays, in a part of a 2 GiB block, or in a
new buffer let go of after. The ranges of three runs' medians, µs, 200 rounds a run in turn, half of them for each way to fill; the GPU's
time is of a copy, committed alone and waited for, its first use of the memory and the next.

| Memory | To get it | Filled by one thread | By eight | GPU, first use | GPU, again |
| ---- | ---- | ---- | ---- | ---- | ---- |
| Stays | 0.0 | 187 | 157–162 | 200–203 | 194–197 |
| Part of a block | 0.7–0.8 | 185–188 | 147–156 | 199–203 | 194–196 |
| New | 14–16 | 771–781 | 815–878 | 360–392 | 192–200 |

- **A part of a block costs what a buffer that stays does.** A new buffer for each load adds about 0.8 ms: as large again as half a read.
- **Finding room on the GPU** has to beat a few µs. A launch for each question took 88 to 110 µs at the median (six runs of 500). A kernel
  that stays running, polls memory that the host writes and answers there, over 20 layouts of questions and answers in one run, took a
  median of 17 to 21 µs in the two best, where 16 and 18% of questions had no answer in 20 ms; in most others few were answered, in 6 to
  20 ms. Runs differ widely: another had none under 9 ms. Metal promises neither side sees the other's writes before the kernel ends. A
  search inside a launch that runs anyway wasn't tried.

## Not measured

Time per token, on any model. A real copy of unlike records, or any of these mixes' answers. More than one recording from disk, a long prompt
or a store warm from one. Two hosts.
