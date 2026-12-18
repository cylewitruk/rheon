# Choosing victims in a full pool

**What was measured.** What `OnDemand` spends on a request when its pool is full, before and after it chose a request's victims in
one pass ([#119](https://github.com/cylewitruk/rheon/issues/119)). Before, each expert a request misses scanned every slot and
asked the rule for the least used of them; after, a request's misses scan once and the rule names them all, in the same order.

`bench/target/release/pool` on an Apple M4 Max (64 GB), one thread, `nice -n 20`, beside other work (load average 5 to 7). Before:
source `93fc177`; after: the change that adds this record (binary sha256 `c7d0a7f5…`). A store on the CPU backend under the
builder's default rule (`Faded`, half-lives of 8 and 32 steps, the second weighted 0.2), every slot kept ready (the builder's
default), 43 layers of experts with 16-byte records read from memory in the call, about twice as many experts as slots.
The store is filled, warmed by 2,000 requests at random, then asked 1,000 times for each
case in turn: eight experts of one layer, of which none, 1, 2, 4 or 8 aren't loaded. The time is a call's elapsed time in µs, the
whole request: what it does before taking the store's lock, choosing and assigning slots and taking leases under it, and reading
16 bytes for each miss. Five runs a build, the builds alternating (before first in runs 1, 3 and 5), the same seed for both builds
in a run, so both are asked for the same experts. Each cell gives the range over the five runs of that run's p50 or p95.

| Slots | Misses a call | Before, p50 | Before, p95 | After, p50 | After, p95 |
| ---- | ---- | ---- | ---- | ---- | ---- |
| 512 | 0 | 1.3–1.3 | 1.4–1.5 | 1.3–1.3 | 1.4–1.5 |
| 512 | 1 | 8.0–8.1 | 8.1–8.3 | 8.2–8.5 | 8.4–8.9 |
| 512 | 2 | 14.4–14.7 | 14.7–15.0 | 8.9–9.1 | 9.2–9.8 |
| 512 | 4 | 27.2–27.8 | 27.6–28.4 | 9.4–9.8 | 9.7–10.3 |
| 512 | 8 | 52.8–54.1 | 53.4–55.5 | 10.5–11.0 | 10.8–11.7 |
| 1,024 | 0 | 1.4–1.4 | 1.5–1.7 | 1.4–1.4 | 1.5–1.8 |
| 1,024 | 1 | 14.3–14.8 | 15.2–15.9 | 14.6–15.1 | 15.0–16.3 |
| 1,024 | 2 | 27.1–27.8 | 28.3–29.4 | 15.7–16.2 | 16.2–17.3 |
| 1,024 | 4 | 53.0–55.0 | 55.2–57.7 | 16.4–17.0 | 17.2–19.6 |
| 1,024 | 8 | 104.8–109.1 | 108.5–114.0 | 17.5–18.2 | 18.2–21.5 |
| 2,696 | 0 | 1.5–1.5 | 1.5–2.5 | 1.4–1.5 | 1.5–1.6 |
| 2,696 | 1 | 34.4–35.2 | 35.2–39.3 | 35.5–36.2 | 36.3–37.5 |
| 2,696 | 2 | 67.5–69.0 | 68.4–75.4 | 37.5–38.6 | 38.9–40.5 |
| 2,696 | 4 | 133.2–136.4 | 134.8–145.7 | 38.3–39.4 | 39.4–41.4 |
| 2,696 | 8 | 264.5–271.9 | 268.6–290.2 | 39.7–41.1 | 40.9–44.0 |
| 3,268 | 0 | 1.5–1.5 | 1.5–2.0 | 1.4–1.5 | 1.5–1.6 |
| 3,268 | 1 | 41.2–41.8 | 42.0–44.6 | 42.2–43.4 | 43.3–45.8 |
| 3,268 | 2 | 81.1–82.0 | 82.5–86.5 | 44.5–45.8 | 45.7–48.9 |
| 3,268 | 4 | 160.8–162.8 | 163.7–170.0 | 45.3–47.0 | 46.5–50.2 |
| 3,268 | 8 | 320.0–324.2 | 324.5–336.8 | 46.9–49.3 | 48.4–52.2 |
| 6,536 | 0 | 1.5–1.5 | 1.7–3.0 | 1.5–1.5 | 1.6–5.8 |
| 6,536 | 1 | 81.9–83.0 | 83.9–88.0 | 83.8–85.6 | 85.9–93.1 |
| 6,536 | 2 | 161.1–163.0 | 165.4–170.6 | 87.0–88.9 | 89.6–96.8 |
| 6,536 | 4 | 320.3–323.9 | 327.2–333.4 | 88.2–90.2 | 90.8–99.2 |
| 6,536 | 8 | 639.8–647.2 | 649.7–661.9 | 90.5–92.6 | 93.5–100.1 |

2,696 and 3,268 are the two-host GLM-5.3-Flash ranks' slots at their budgets
([paletted copies](paletted-two-hosts.md#the-reference-workload)); 6,536 is twice the routing rank's.

What it shows:

- **Before, each miss added about one scan of the pool:** about 12.5 to 12.8 ns a slot, 34 µs at 2,696 slots and 82 µs at 6,536, so
  a call of 8 misses took 0.26 to 0.27 and 0.64 to 0.65 ms at the median.
- **After, a call costs about one scan whatever it misses:** 8 misses at 6,536 slots in 91 to 93 µs instead of 640 to 647. A call
  that misses none costs what it did. One that misses one takes the old path, a scan for its slot, and its median is about 2%
  higher (84 to 86 µs against 82 to 83 at 6,536 slots). A build with the old scan's own code in its place was as slow, 84 to 86
  µs in three runs beside both, so the difference isn't the scan's.
- **What it was worth a token, a projection across two records, not measured:** the serving rank of two-host GLM-5.3-Flash issued
  about 50 loads a token while decoding (6,434 over 128 tokens in [the replay record](replay-against-live.md)'s first recording,
  a run of 131 ms a token), so before, at 2,696 slots, about 1.7 to 1.8 ms a token went to choosing slots, about 2% of the 83 ms a
  token of [the paletted copies' record](paletted-two-hosts.md#the-reference-workload). After, it is one scan a request that loads;
  how many such requests there are, against their loads, wasn't counted.

Order: the same experts are dropped in the same order, proven by tests rather than these runs: each rule's one-pass choice against
one call after another, ties included; the store's slots against a scan for each, with experts out of their slots' order, failed,
empty and pinned slots; and two stores, one choosing together and one one at a time, holding the same experts after each of 400
random requests, with leases held across requests. A rule that names only one at a time (`Keep::drops`' default) is asked as before.
A slot that something uses, or that becomes resident, before its turn makes the rest be chosen again from the slots as they are;
one that something lets go of meanwhile is seen at that point or by the next request, where one scan a slot would have seen it at
once.

Not measured: lock waits under several requesting threads, and a whole decode. Raw results: `pool-victims-2026-12-18`, the runs'
JSON lines, kept outside the repository.

## Slots kept in order by worth

**What was measured.** The store keeping, for a rule that drops [by worth](../../design/experts.md#expert-stores) (`Faded`), each
layer's resident slots in the order the rule drops them, made again only when that layer's counts change or slots join it, against
main at `8580f08`, which chooses a request's victims by one scan of all slots. The same experts are dropped in the same order in both;
tests show it, and every case below missed the same share in both builds.

`bench/target/release/pool` on an Apple M4 Max (64 GB), one thread, `nice -n 20`, load average about 2. Main: `8580f08` with this
change's timer copied in (binary sha256 `96749b39…`); the index: the change that adds this section (`ccfe99da…`). The store as
above: CPU backend, `Faded` at the builder's default fading, every slot kept ready, 16-byte records read in the call. Five runs a
build, the builds alternating (main first in runs 1, 3 and 5), the same seed for both builds in a run.

**Store time a token.** `--decode`: a token asks each of 43 layers in turn for eight experts, at demand priority, drawn without
replacement from the layer's own popularity, the expert ranked `r` weighing `r^-X`; two experts for each slot unless said. 1,000
tokens warm the store from empty, then 500 are timed (one layer: 20,000 and 2,000). A token's time is the sum of its calls' elapsed
times in µs: the whole of each request, as above. Each cell gives the range over the five runs of that run's p50 or p95. Missed is
the share of experts asked for that weren't loaded.

| Case | Slots | Missed | Main, p50 | Main, p95 | Index, p50 | Index, p95 |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| Decode-shaped, `X` = 1.3 | 1,024 | 16.9–17.0% | 517–533 | 579–592 | 105–106 | 114–118 |
| Decode-shaped, `X` = 1.3 | 2,696 | 12.1–12.4% | 1,021–1,047 | 1,184–1,233 | 119–123 | 133–137 |
| Decode-shaped, `X` = 1.3 | 3,268 | 11.1–11.4% | 1,154–1,170 | 1,349–1,388 | 123–129 | 137–141 |
| Decode-shaped, `X` = 1.3 | 6,536 | 8.9–9.0% | 1,907–1,938 | 2,333–2,413 | 160–165 | 174–179 |
| Few misses, `X` = 2.5 | 2,696 | 1.3% | 179–191 | 302–336 | 79–85 | 92–107 |
| Few misses, `X` = 2.5 | 6,536 | 0.4–0.5% | 85–107 | 176–189 | 47 | 53–54 |
| Never full, 0.8 experts a slot | 2,696 | 0.0% | 51–53 | 53–56 | 50–55 | 54–69 |
| Never full, 0.8 experts a slot | 6,536 | 0.0% | 49–50 | 53–56 | 49–52 | 54–62 |
| One layer holds the whole pool, `X` = 0.8 | 2,696 | 21.3–22.0% | 33–34 | 38 | 35 | 45–46 |
| One layer holds the whole pool, `X` = 0.8 | 6,536 | 20.7–21.2% | 78–80 | 87–95 | 77–80 | 101–107 |

Filling a pool that never fills, the mean token while warming took 118–123 µs on main and 55–58 with the index at 6,536 slots.

**A call.** The random-layer calls of the first section (eight experts of a random layer, 2,000 requests to warm, then 1,000 calls
of each case), µs a call, range of the runs' p50:

| Slots | Main, 1 miss | Index, 1 miss | Main, 8 misses | Index, 8 misses | Main, none | Index, none |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| 512 | 8.0–8.2 | 2.7–2.8 | 10.3–10.5 | 4.5–4.8 | 1.3 | 1.3 |
| 2,696 | 34.8–35.1 | 4.5–4.6 | 38.8–39.1 | 6.4–6.5 | 1.4 | 1.4 |
| 3,268 | 41.4–41.8 | 4.8–4.9 | 45.8–46.2 | 6.7–6.8 | 1.4–1.5 | 1.4–1.5 |
| 6,536 | 82.2–83.0 | 7.3–7.4 | 88.5–89.5 | 8.4–8.7 | 1.5 | 1.5 |

What it shows:

- **A miss costs a few µs instead of a scan,** and decode-shaped store time falls 5 to 12 times, more the larger the pool: by about
  0.9 ms a token at 2,696 slots and 1.0 ms at 3,268, the two-host GLM-5.3-Flash ranks' counts. Calls that miss nothing cost what
  they did, and a pool that never fills about what it did.
- **About 1% of a token, estimated, not measured:** that saving is store time on one thread in this synthetic, demand-only decode.
  Next to the 83 ms a token of [the paletted copies' record](paletted-two-hosts.md#the-reference-workload) it would be about 1% on
  each rank, if all of it were on the critical path; no decode was run end to end.
- **The tradeoff, one layer holding the whole pool:** each of its steps changes every worth in the pool, so the index sorts it again
  each time a request needs a victim. The median is about even (35 against 33–34 µs at 2,696 slots, the same at 6,536), the p95
  higher: 45–46 against 38 µs at 2,696 slots, 101–107 against 87–95 at 6,536. With 43 layers, each layer that changed since the
  last victim sorts its own slots, about a 43rd of the pool each in this workload. The sort is a stable one, which costs little on
  the order that a step mostly leaves.

Not measured: a whole two-host decode; guesses, which load from other threads and don't change `Faded`'s counts; lock waits under
several requesting threads. Raw results: `pool-index-2026-12-18`, the runs' JSON lines, kept outside the repository.
