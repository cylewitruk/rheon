# The time per token a reacting replay predicts

**What was measured.** How close [a replay whose clock reacts](../../design/experts.md#time-per-token-and-a-clock-that-reacts)
comes to a live run under another store: chiefly the change in time per token between two stores, which is what the prediction is
for, and the time per token itself. It is given a run recorded with one store and replays it on another. Two arms: room for every
expert (`store.slots=15`) and room for 3. Each arm ran live 20 times, in two series of 10, alternating, recording. Each recording was
replayed on both arms' stores, alternating. The baseline is no change: the other arm's live time taken as the prediction.

**Workload.** The made-up GLM-5 (`rheon_arch_glm5::testing::folder_of(64)`: hidden size 8, 2 layers of 5 experts, top 2, `bf16`) on
Metal through `rheon run`. A 6-id prompt (`1 5 9 13 2 7`), 128 tokens greedy. Settings: `store.gib=1`, `model.drafts=false`, the
guesser's defaults. Cold start each run (a new process), its first call's warm-up left out by the window below. All 40 live runs
gave the same ids.

**Hardware.** An Apple M4 Max (64 GB), the other work on it light (load average about 9 to 11).

**Revision.** The change that adds the reacting replay, on `8051761`.

**Columns.** Time per token is a recording's mean after its first 8 tokens, from its `token` marks, in ms. A *change* is the target
store's time per token less the source's: live, the difference of the two arms' medians; predicted, each replay's prediction less
its own recording's time. *Error* is (predicted change − live change) / |live change| for each replay, the median and the 10th to
90th percentiles of 20; *no-change error* is the same for a predicted change of zero.

| Source → target | Live change | Predicted change | Error | No-change error |
| ---- | ---- | ---- | ---- | ---- |
| 15 → 3 slots | +0.058 | +0.061 (+0.058 to +0.062) | +5.3% (+0.6 to +8.2%) | −100% |
| 3 → 15 slots | −0.058 | −0.054 (−0.056 to −0.051) | +5.6% (+2.2 to +11.5%) | +100% |

Over the 20 alternating pairs the live change itself ran from +0.038 to +0.095 ms a token (10th to 90th percentiles). In time per
token (live medians 0.921 and 0.979 ms), each prediction's median was within 1% of the target's live median, where no change was 6%
off; same-store replays were within 0.9%.

- **The median prediction of the change is within about 6%, in both directions;** 10th to 90th percentiles within 12%. Going to 3
  slots, decode reads 257 more loads, and a request waits about 27 µs on average live: the replay predicts 5% more than the arms
  differ by. Going to 15 slots, it predicts 6% less.
- **The residual is a few µs a miss,** likely a combination of what a miss costs the engine beyond its recorded wait (its thread
  waking after the store ends the load, other work around it) and the replay's reads, which wait about 10% longer than live (0.030
  against 0.027 ms).
- **One replay of a 3-slot recording was 36% off in the change,** its recording among the slowest live runs; the others were within
  14%.
- **Across stores the guesses differ.** The 3-slot store returns fewer guessed leases than the 15-slot one, counted as unmatched or
  missing. Every needed request went as recorded, every prediction was complete, and every replayed wait was timed by the store's
  recording (none by a thread's waking).

An emulated engine on the CPU, whose reads (3 ms) and work (2 ms a layer) take set times, is checked in CI
(`bench/tests/react.rs`): with room for every expert and for 4, the change each predicts from the other's recording goes the live
change's way, within half of it, a bound loose enough for a busy runner. Tokens whose requests all hit are predicted at their recorded
intervals exactly.

## On a real checkpoint

**What was measured.** Whether the replay finds what more slots were worth live, where that is known: GLM-5.3-Flash's routing rank reading
[paletted copies](paletted-two-hosts.md) with 3,034 slots (B there) and 3,268 (C). Each arm's one recording from then, a 283-token prompt
and 3,181 needed requests of decoding, was replayed in both rooms, four pairs each, every other in turned order, from the same files on an
Apple M4 Max (64 GB) otherwise idle. Decoding is from its mark to the last needed request. The rule, written before: calibrated if the
pooled 90% interval, and each recording's mean, lie within a quarter of live, −8.9 to −5.3%. Program sha256 `93baadb0…`, on `e828c5e`.

| 3,268 slots against 3,034 | Decoding | Waits, summed | Loads |
| ---- | ---- | ---- | ---- |
| Live, the two recordings | −7.4% | −14.5% | −9.8% |
| Live, 12 other runs, ms a token | −7.1% | | |
| Replays of B's recording | −6.7% | −13.3% | −9.9% |
| Replays of C's | −8.2% | −16.2% | −10.0% |
| Both | −7.4% (90%: −8.1 to −6.7) | −14.8% | −10.0% |

- **It holds, by the rule, for this change,** the two recordings 1.5 points apart. In its own room each recording is replayed within 0.4% of its live decoding and 0.7% of its waits.
- **It is a small change of one rank's room.** Live, the serving rank had 7.7% more slots too, though the wait for its reply didn't fall.
  Nothing here speaks for other models, or for changes much larger.
- **Smaller records are predicted less well:** the plain arm's recording, replayed on the paletted files with as many slots, gives −6.7%
  where live gave −9.4%, as the replay keeps the GPU's times, which paletted experts shortened.

Not measured: candidates other than slots and records' sizes (copies, sources); several ranks.
