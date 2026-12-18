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

Not measured: lock waits under several requesting threads, and a whole decode. An index kept beside the pool, which would make a
miss cheaper than a scan, wasn't tried. Raw results: `pool-victims-2026-12-18`, the runs' JSON lines, kept outside the repository.
