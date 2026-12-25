# Crossings

**What was measured.** How long rows take from a GPU to its host's cores and back
([a part of the model on another device](../../design/cluster.md#a-part-of-the-model-on-another-device)), by the ignored test
`rows_cross_and_come_back` ([`rheon-elsewhere`](../../../crates/rheon-elsewhere/tests/measure.rs)):

- **Crossing:** one batch on Metal whose rows cross to the CPU backend, which copies them once, and cross back into a buffer of the batch's.
- **Two copies on the GPU,** the baseline: one batch on Metal that copies the same rows into a second buffer, then into a third.

A row is 8,192 bytes, 4,096 values of `bf16`. Each batch is committed alone and waited for, and timed from its commit until the host has
heard that it ended; recording it isn't timed. The two kinds take turns, 200 of each untimed, then 200 timed.

Measured on an Apple M4 Max (64 GB), at `e8b79b9` with the changes that added hand-overs and crossings, a release build, six runs. The
host was on battery and not idle: another program kept one to two cores busy. The GPU wasn't kept awake. Times are µs, the lowest and
highest of the six runs' medians.

| Rows | Bytes each way | Crossing | Two copies on the GPU |
| ---- | ---- | ---- | ---- |
| 1 | 8 KiB | 205 to 220 | 103 to 112 |
| 16 | 128 KiB | 250 to 270 | 109 to 116 |
| 128 | 1 MiB | 432 to 448 | 124 to 130 |
| 512 | 4 MiB | 1,038 to 1,065 | 174 to 179 |

- **A decoded token's row** adds about 0.1 ms for each layer whose attention is on the cores, beside what that attention takes there.
- **A prompt's chunk of 512 rows** adds about 0.9 ms a layer.
- **Not measured:** a model's layers with attention on the cores, against the same on the GPU; an idle host; other GPUs; CUDA, which has run on
  no device.
