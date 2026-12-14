# Contiguous copies of GLM-5.3's experts

**What was measured.** [Contiguous copies](../../design/experts.md#contiguous-copies) of GLM-5.3-Flash's experts (4 bits) against
plain files, on the two-host engine on Apple silicon, the reference workload (a 283-token prompt, 128 tokens, guesses on),
[aligned reads](aligned-reads.md) in every arm: on one of the serving rank's disks, then on both and on the routing rank; what the
tool takes to write one. The [replays](replay-against-live.md) are of three recordings of the serving rank's store, each with
either arm, alternating in ABBA order twice, four runs of each arm per recording, the file cache purged before each; times in ms,
p50 and p90 of requests that waited, ranges over the four runs. A recording's own repeats spread up to 10% in the mean wait, so a
smaller difference there is an observation rather than a measured size.

## One copy, on the serving rank's external disk

The checkpoint stays on the internal disk, and the external one holds one of two newly written copies: a plain mirror of the
checkpoint's files (169 GiB, copied in 3 min 43 s), or a contiguous copy of all 12,384 experts written by the tool (41 shards, 164
GiB, 26 min 19 s, with checksums, reading every record back, on one thread). Both arms read the same experts from the same two
disks, each piece from the less busy one. Padding and headers add 0.017% to the experts' bytes. Builds from `c835181` with the
copies' changes uncommitted: the engine sha256 `96216bb3…`, the replay `899864df…`.

**In the replay:**

| Recording | Copy | Waited | Wait p50 | Wait p90 | Mean over all | Bytes asked of the copy |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| 1 | Plain | 40.2–40.5% | 2.34–2.35 | 4.08–4.16 | 1.072–1.098 | 35.3–35.5% |
| 1 | Contiguous | 39.1–39.5% | 1.97–2.11 | 3.80–4.32 | 0.926–1.004 | 41.8–42.0% |
| 2 | Plain | 41.0–41.7% | 2.32–2.44 | 4.11–4.47 | 1.072–1.165 | 35.2–35.7% |
| 2 | Contiguous | 40.2–40.5% | 2.18–2.23 | 3.94–4.10 | 1.013–1.035 | 37.7–38.4% |
| 3 | Plain | 40.8–41.4% | 2.31–2.36 | 4.07–4.28 | 1.064–1.127 | 35.2–35.4% |
| 3 | Contiguous | 39.9–40.6% | 2.13–2.19 | 3.94–4.33 | 1.007–1.039 | 37.9–39.6% |

- **The contiguous copy waited less:** −12.4, −9.4 and −6.0% in the mean wait at the medians. Every contiguous run waited less
  than every plain run, on all three recordings, but two of the three differences are within the 10% that a recording's repeats
  spread.
- **Its pieces went straight into their slots:** 38 to 42% of pieces, those read from the copy, against none from the plain
  mirror; the rest went through the buffer. Rounding read 0.5% more bytes than asked, against 0.9%. More of the bytes were asked
  of the contiguous copy; the counters don't time each copy's reads.
- **Every timed replay went as recorded.** A checked pass of each arm on recording 1 (untimed, so it gave up and skipped as [the
  replay's own](replay-against-live.md)) found every load it read whole (6,688 and 6,818) equal to the checkpoint's bytes.

**In the engine:** the same build on both hosts, 16 runs, arms alternating (ABBA twice, then BAAB twice), the serving rank's file
cache purged before each. A check of the routing rank's host every 15 seconds saw no other build, test or review during the runs,
and none ran a model when they started.

| Copy | Runs | ms a token | Median | Tokens a second | Prompt s | Bytes asked of the checkpoint, the copy (GB) |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| Plain | 1–8 | 97.7–98.4 | 98.2 | 10.17–10.23 | 12.8–12.9 | 102.7–103.6, 55.8–56.5 |
| Contiguous | 1–8 | 94.9–95.7 | 95.4 | 10.45–10.53 | 12.6 | 95.1–98.0, 62.6–65.3 |
| Plain | 9–16 | 96.1–98.2 | 96.5 | 10.19–10.41 | 12.6–12.7 | 102.4–103.6, 55.9–56.5 |
| Contiguous | 9–16 | 95.6–97.6 | 96.7 | 10.24–10.46 | 12.6–12.7 | 97.7–100.1, 59.8–62.8 |

- **The contiguous copy was 2% faster at the pooled median,** 95.7 against 97.9 ms a token over all sixteen runs. In the first
  eight every contiguous run was faster than every plain one; in the second eight the ranges overlap, and the contiguous median
  was 0.2 ms slower. Prompts took 12.58 against 12.75 s at the median.
- **Layout, not freshness:** both copies were newly written, so this separates the layout's effect. What freshness alone is worth
  isn't measured: the new plain mirror's 97.9 ms a token and the [98.3](aligned-reads.md#in-the-engine) with the old one come from
  other builds and sessions.
- **The same token ids** in all sixteen runs, and the same drafts as with aligned reads: 54 of 73 checked right, in 74 computing
  rounds.
- **So contiguous copies stay opt-in.** In these runs they took 6 to 12% off the replay's wait and 2% off decode time at the
  pooled median, for a second copy of the experts on disk and a write of about half an hour.

## On every disk, and on both ranks

The serving rank's model folder the external plain folder (its internal checkpoint deleted), its sources both contiguous copies,
external first, against the external plain folder and the internal contiguous copy; [whole records](whole-records.md) off on the
serving rank. The engine build sha256 `67836508…`; the replay and random loads sha256 `6ecf9350…`, from the same tree.

**The migrate tool**, writing GLM-5.3's experts (164 GiB) from the external disk to the internal one, through publishing: one
thread without checksums 1 min 56 s (peak memory 237 MB), the default threads 1 min 40 s (460 MB), the default with checksums 7
min 11 s (470 MB). The tool with checksums on one thread had taken 26 min 19 s, to the external disk. A rank's folder for the
routing rank, its 6,665 experts and the model's other weights and files (94 GiB), took 3 min 42 s and verified in full.

**In the replay;** times in ms:

| Recording | Serving rank's sources | Waited | Wait p50 | Wait p90 | Mean over all |
| ---- | ---- | ---- | ---- | ---- | ---- |
| 1 | Plain external, contiguous internal | 40.2–40.5% | 2.27–2.30 | 3.98–4.03 | 1.042–1.058 |
| 1 | Contiguous on both | 38.9–40.0% | 1.98–2.17 | 3.89–4.05 | 0.921–1.012 |
| 2 | Plain external, contiguous internal | 40.3–40.9% | 2.28–2.31 | 3.95–4.05 | 1.024–1.067 |
| 2 | Contiguous on both | 40.4–40.7% | 2.17–2.20 | 3.94–4.13 | 1.016–1.029 |
| 3 | Plain external, contiguous internal | 40.0–40.8% | 2.26–2.29 | 3.99–4.06 | 1.029–1.055 |
| 3 | Contiguous on both | 39.8–40.4% | 2.14–2.17 | 3.90–4.01 | 0.993–1.006 |

Contiguous on both waited 7.9, 2.5 and 4.5% less at the medians, the ranges apart on two recordings, within the 10% repeat spread,
so observations; every read went straight into its slot, with no bytes over those asked. **Under random loads** (twelve runs
alternating) it read 9.09–9.75 GB/s (median 9.14) against 8.87–8.89 (8.88), its mean wait 9.89 against 10.18 ms. Both disks served
expert bytes in every run, the internal 59–65% of them.

**In the engine**, two sets of 16 runs, the serving rank's arms alternating; first with the routing rank's own re-sharded folder,
then with that folder replaced by its rank's contiguous migration (a before and after, half an hour apart; whole records off for
it, which can't apply to the plain folder before); no model run on the routing rank's host when they started, and no build, test
or review seen there by a check every 15 seconds:

| Routing rank's folder | Serving rank's sources | ms a token | Median | Tokens a second |
| ---- | ---- | ---- | ---- | ---- |
| Re-sharded, plain | Plain external, contiguous internal | 96.0–98.7 | 97.2 | 10.13–10.42 |
| Re-sharded, plain | Contiguous on both | 95.8–98.3 | 97.2 | 10.18–10.43 |
| Contiguous | Plain external, contiguous internal | 95.5–98.0 | 95.8 | 10.20–10.47 |
| Contiguous | Contiguous on both | 95.0–95.7 | 95.3 | 10.44–10.52 |

- **With both ranks contiguous, decode was 2% faster than with the routing rank's plain folder,** 95.3 against 97.2 ms a token, a
  difference seen before and after, not alternating; its eight runs spread 0.7 ms. On the routing rank every piece went straight
  into its slot (none before), with no bytes over those asked (0.9% before): the counters show the change, not how much of the
  time it accounts for. Prompts took 12.74 against 13.00 s at the median.
- **The serving rank's external source made little difference:** the medians equal with the plain routing folder, 0.5 ms apart
  with the contiguous one, the ranges overlapping in both sets.
- **The same token ids** in all thirty-two runs, and the same drafts as before.

So contiguous copies stay opt-in, for the disk room and the minutes they take, and are worth it where expert reads matter.

## Not measured

What freshness alone is worth, as above; and the tool with checksums on one thread to the disk of the other three timings.
