# Paletted scales: where decode waits, and what more slots would save

Measured and estimated before [paletted copies](../../design/experts.md#palettes) were built, to decide whether to.

**What was measured.** The two-host GLM-5.3-Flash engine, 4 bits (the public MLX conversion), on two Apple silicon hosts, the
routing host's GPU about twice as fast per expert as the serving host's, each reading contiguous copies from its own disks with
expert budgets of 40 and 33 GiB. The reference workload: a 283-token prompt, 128 greedy tokens, drafts and guesses on. Main at
`d3c7044`; the diagnostic runs add every command buffer's times (`host.gpu_times`).

**Where decode waits.** Nine runs alternating with nothing changed: 95.49 ms a token at the median (94.88–97.26), the same 128
token ids and 54 of 73 drafts as the runs that measured aligned reads ([experts](README.md)). Two diagnostic runs joined each
decoded layer's GPU work on the routing rank with its store calls and the serving rank's request for it:

| Per token over all 128 tokens: 102.2–102.7 ms of wall time with diagnostics on (97.1–97.5 over the control's window) | ms |
| ---- | ---- |
| The routing rank's GPU idle before local experts that waited for their reads (1,800 of 3,181 decoded layers) | 50.5–50.7 |
| Its GPU idle before a combine that waited for the serving rank's reply (1,690 layers) | 15.9–16.1 |
| Its GPU at work (summed command-buffer intervals) | 28.2 |

Reads, not arithmetic, set decode's pace, and mostly the routing rank's own. The control's figure leaves out the first eight decode
rounds; this table's figures don't.

**What more slots would save.** A separate model of the store's slots and its `Faded` rule (not `bench`'s replay, which drives the
real store), run on those recordings at today's slot counts, reproduces their readiness to within 10–18 disagreements a run, of
78,205 decisions on the routing rank and 67,382 on the serving rank. At the counts a prototype encoding made room for (3,034 →
3,277 on the routing rank, 2,503 → 2,704 on the serving rank; the encoding as first built gives 3,276 and at most 2,703), demand
picks not ready fell 13.9% on the routing rank, and demand reads 11.3% on the serving rank.

**Together.** Layer by layer on the joined runs: each rank's local work ends earlier by the waits the replay removes, and later by
the measured lookups; the combine starts at the later of the two, the reply's arrival taken from the serving GPU's end plus a
delay calibrated on layers that waited for it (its p10 to p90 within 0.09 ms). The measured lookups are [a record of their
own](../backends/palette-lookup.md). Decode would take 4.2–4.3 ms a token less (4.5–4.6 from the slots alone). With no slack
assumed where the combine didn't wait for the reply, 0.7–0.8. Left out, both in the palette's favour: records 8% smaller to read,
and fewer reads in the queue. This is a prototype's estimate (its slot counts, one more than that encoding allows on the routing
rank and at least one more on the serving rank, and its three-byte lookup); [two hosts](paletted-two-hosts.md) measured more.

**What it stores.** Over all 37,152 expert projections: 79% have 9-bit indices, 21% 8-bit, a few 7, 10 or 11. Scales and biases take
19.5 GB as they are and 5.4 GB as palettes and indices; the experts 175.3 GB and 161.2 GB. A palette is exact by construction, each
projection's own distinct pairs; the migration rebuilds every group from it.
