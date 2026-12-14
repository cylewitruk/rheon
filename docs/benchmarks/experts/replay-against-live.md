# The store's replay against live recordings

**What was measured.** How closely [a replay](../../design/experts.md#recording-and-replay) of a store's recording waits as the
live run did, and what recording costs. Two-host GLM-5.3-Flash, 4 bits, the reference workload (a 283-token prompt, 128 tokens,
guesses on), recording on the serving rank, engine build sha256 `94a2ed92…`, replay build sha256 `08cc51af…`. Three recorded runs,
each replayed three times on the serving rank with its own settings, the file cache purged before each. Decoding's 3,180 requests
for experts needed now; a request waits from its first attempt to the end of the last load its leases are bound to. Times in ms;
p50 and p90 are of requests that waited; a replay's ranges are over its three repeats.

| Recording | Side | Waited | Wait p50 | Wait p90 | Mean over all | Loads issued | Abandoned |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| 1 | Live | 41.4% | 2.84 | 4.83 | 1.295 | 6,434 | 630 |
| 1 | Replay | 43.1–43.9% | 2.92–3.02 | 5.08–5.78 | 1.406–1.542 | 6,554–6,572 | 797–855 |
| 2 | Live | 43.3% | 2.85 | 4.94 | 1.344 | 6,440 | 824 |
| 2 | Replay | 44.0–44.7% | 2.85–2.90 | 5.07–5.38 | 1.386–1.453 | 6,505–6,521 | 880–949 |
| 3 | Live | 43.1% | 2.86 | 5.09 | 1.369 | 6,426 | 812 |
| 3 | Replay | 43.6–44.1% | 2.87–2.88 | 4.97–5.05 | 1.382–1.410 | 6,510–6,528 | 866–877 |

- **Live runs** spread 41.4 to 43.3% in how often a request waited, and 1.295 to 1.369 ms in the mean wait (6%).
- **The replay against its own recording,** over the nine pairs:
  - +0.5 to +2.4 points in how often a request waited;
  - +1.0 to +19.1% in the mean wait: +1.0 to +8.1% for recordings 2 and 3, +8.6 to +19.1% for recording 1, whose live run was
    the slowest (131 ms a token) and waited least;
  - +7 to +36% in guesses abandoned;
  - up to 10% between a recording's own repeats (recording 1; 5% and 2% for the others).

Two earlier series, with builds before review fixes, gave −2.6 to +5.0% and +4.2 to +11.1% in the mean wait. The replay waits
somewhat more than live, so it doesn't stand in for live waits: arms are compared within the replay, alternating on the same
recordings. A recording's own repeats spread up to 10% in the mean wait, so a smaller difference needs more repeats before it
counts.

- **Every timed replay went as recorded:** nothing retried, sooner, failed, gave up, unmatched, missing or skipped, and every load
  issued had ended before it was counted. From the first copy each read 98.2 to 101.8 GB, against 98.7 to 101.1 live; from the
  second, 58.8 to 61.0 against 58.6 to 60.0.
- **Its calls came on time:** 0.26 to 1.15 ms late at p90, 5.4 to 7.5 ms at p99, 8.1 ms at most.
- **The checking pass found every load it read whole:** 6,872, prompt included. It isn't the timed run: it keeps each load until
  checked, which leaves less room, so it gives a request up after 50 ms rather than the caller's 5 s (451 were), and skips guesses
  that come while guesses are paused (11,209 of 11,378). The live run read 11,385 loads. It is judged by what it checks, not by
  what it waits.
- **Recording showed no consistent slowdown.** Runs alternating recording off and on: 109.8, 106.8, 114.0 against 131.4, 107.1,
  110.1 ms a token, the same token ids and drafts in all six (expert counters and bytes read vary from run to run). The medians
  are within 1 ms. The 131.4 is one slow run, as was a 117 in an earlier series.
- **The serving rank's boundary** was inferred, and fell where the 3,180 decoding requests begin.
