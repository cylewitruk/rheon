# The time per token a reacting replay predicts

**What was measured.** How close [a replay whose clock reacts](../../design/experts.md#time-per-token-and-a-clock-that-reacts)
comes to a live run's time per token under another store. It is given a run recorded with one store and replays it on another. Two
arms: room for every expert (`store.slots=15`) and room for 3. Each arm ran live 12 times, in two series of 6, alternating,
recording. Each recording was replayed on both arms' stores, alternating. The baseline is no change: the other arm's live time taken
as the prediction.

**Workload.** The made-up GLM-5 (`rheon_arch_glm5::testing::folder_of(64)`: hidden size 8, 2 layers of 5 experts, top 2, `bf16`) on
Metal through `rheon run`. A 6-id prompt (`1 5 9 13 2 7`), 128 tokens greedy. Settings: `store.gib=1`, `model.drafts=false`, the
guesser's defaults. Cold start each run (a new process), its first call's warm-up left out by the window below. All 24 live runs
gave the same ids.

**Hardware.** An Apple M4 Max (64 GB), alone but for other work winding down: the first series ran as the load average fell from
about 35, the second with it near 5.

**Revision.** The change that adds the reacting replay, built on `72a19f1` before it was rebased onto `8051761`, which touches none of the crates these runs used.

**Columns.** Time per token is a recording's mean after its first 8 tokens, from its `token` marks, in ms. *Live* is the median of
the target arm's 12 live runs and their range. *Predicted* is the median and range over the 12 replays of the source arm's
recordings. *Error* is each prediction against the live median: the median of those 12, their range, and the median in the
quieter second series alone.

| Source → target | Live | Predicted | Error | Second series | No change |
| ---- | ---- | ---- | ---- | ---- | ---- |
| 15 → 3 slots | 0.970 (0.938–1.120) | 1.003 (0.944–1.108) | +3.4% (−2.7 to +14.2%) | +1.9% | −4.5% |
| 3 → 15 slots | 0.926 (0.887–1.029) | 0.930 (0.916–1.075) | +0.4% (−1.1 to +16.0%) | +1.0% | +4.8% |
| 15 → 15 slots (its own) | 0.926 | 0.942 (0.900–1.049) | +1.7% (−2.8 to +13.2%) | +1.5% | |
| 3 → 3 slots (its own) | 0.970 | 0.985 (0.975–1.137) | +1.6% (+0.5 to +17.2%) | +0.8% | |

- **The prediction moves the right way, by more than live did.** With 3 slots decode reads 257 loads it didn't with 15, each
  waiting about 25 µs: about 0.05 ms a token, against the 0.044 ms the live arms' medians differ by. Predicted from 15 slots, 3 slots
  costs 0.077 ms a token more, of which about 0.016 is the bias below; the prediction is within 3.4% of live either way, where
  assuming no change is about 5% off.
- **At a recording's own settings the predicted time per token is about 1.6% high,** a bias that a prediction of the other arm
  carries too. The replay's waits are close to the live ones in absolute terms (0.023 against 0.028 ms a wait with 3 slots); its waits end when its thread
  wakes, a little after its loads end.
- **All errors beyond 4% occurred in the busier first series,** whose live runs spread as widely.
- **Across stores the guesses differ.** The 3-slot store returns fewer guessed leases than the 15-slot one, about 510 a run,
  counted as unmatched or missing. Every needed request went as recorded, and every prediction was complete.

An emulated engine on the CPU, whose reads (3 ms) and work (2 ms a layer) take set times, is checked in CI
(`bench/tests/react.rs`): with room for every expert and for 4, each predicted from the other's recording and from its own, within
30% of the live run, a bound loose enough for a busy runner. Its arms differ by more than 40%.

Not measured: a real checkpoint, where waits are a larger share of a token; candidates other than slots (copies, sources, reads);
several ranks.
