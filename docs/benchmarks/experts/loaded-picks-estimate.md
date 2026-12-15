# Loaded picks first: where the time goes, and what running them first would save

Measured and estimated before [paletted copies](../../design/experts.md#palettes) were built, to decide whether a layer's experts
that are loaded should run while the rest are read ([the parked experiment](https://github.com/cylewitruk/rheon/issues/167)).
Paletted copies then took decode from 95.4 to 83.4 ms a token ([measured](paletted-two-hosts.md)), so this estimate is to be made
again on top of them.

**What was measured.** The two-host GLM-5.3-Flash engine with the reference workload: a 283-token prompt, 128 greedy tokens, drafts
and guesses on. Main at `d3c7044`, with every command buffer's times (`host.gpu_times`); the same two diagnostic runs as
[the paletted estimate](paletted-estimate.md).

**What runs while a layer's reads are outstanding.** On the routing rank, the shared expert and the peers' requests; on a serving
rank, no expert product, as it commits one batch whose products wait for all of its request's leases. Running loaded picks first can
win at most the loaded group's GPU time, and only for requests that have both kinds of pick.

| | Routing rank | Serving rank |
| ---- | ---- | ---- |
| Decoded requests with both loaded and missing picks | 57% (about 14 a token) | 41% (about 10 a token) |
| Loaded experts in such a request, median | 6 | 5 |
| Their wait for the rest, median | 3.1 ms | 2.1 ms |
| GPU time of an expert (slope over whole groups) | about 28.5 µs | about 58 µs |
| A median loaded group's GPU time | about 0.17 ms | about 0.29 ms |

**The estimate.** A model of each layer: each rank's experts end earlier by at most its loaded group's time and at most its wait, and
the combine starts at the later of the local experts' end and the reply's arrival (the serving GPU's end plus a calibrated delay).
Running loaded picks first would save about 4.0 ms a token, about 4% of 95.5. Half the spread of nine unchanged runs is 1.2 ms. The
model assumes the split's launches and copies cost nothing; it is an estimate to test, not a bound.
