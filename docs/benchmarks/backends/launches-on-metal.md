# Launches for a layer's experts, on Metal

**What was measured.** One layer's experts for one token: 8 of 288 experts, hidden 4096, inner 2048, 4 bits, `bf16`, all of them
loaded, the picks given before the clock starts. Elapsed time of a call, for ways of launching and against MLX, back to back and
after a pause of 4.5 ms. On an Apple M4 Pro (48 GB), nothing else running, display off. 10 paired blocks; of each, samples 160 to
319, as clocks settle until then. MLX 0.32.4, called from Python. All answers were within the limit. No revision of rheon was
recorded; what won was built in [#11](https://github.com/cylewitruk/rheon/pull/11). The aim was 1.05 times MLX's time.

The tables name three changes:

| | Change |
| ---- | ---- |
| **1** | Launches that don't depend on each other run together, with a barrier only where one does |
| **2** | Freed buffers are used again |
| **3** | One launch a matrix for all picks, which finds each expert by its address, so 5 launches for 8 experts and not 27 |

| Launches for 8 experts | Before | With 3 |
| ---- | ---- | ---- |
| Copy each pick's row of inputs | 1 | 0: the product reads the row where it is |
| Gate, up | 16 | 2, at the same time |
| Activation | 1 | 1 |
| Down | 8 | 1 |
| Weighted sum | 1 | 1 |
| **All** | **27** | **5** |

## Against MLX

| µs, median of all samples | Back to back | After a pause of 4.5 ms |
| ---- | ---- | ---- |
| MLX, one graph | 609 | 2232 |
| rheon | 809 to 820 | 3050 to 3072 |
| rheon, with 1 and 2, as a trial | 657 | 2308 |
| rheon, with 1 to 3 | **647** | **2243** |

| rheon ÷ MLX, geometric mean of the pairs | Back to back | After a pause |
| ---- | ---- | ---- |
| Before | 1.326 (1.287 to 1.365) | 1.251 (1.107 to 1.415) |
| With 1 and 2 | 1.082 (1.066 to 1.099) | 1.038 (1.032 to 1.044) |
| With 1 to 3 | **1.064** (1.058 to 1.069) | **0.972** (0.896 to 1.054) |
| With 1 to 3, and the [ideas](#ideas-tried) marked + | 1.039 (1.029 to 1.050) | 0.991 (0.949 to 1.035) |

| What rheon's time is, µs, of 2 pairs | Before | With 1 and 2 | What it is |
| ---- | ---- | ---- | ---- |
| On the GPU | 568 | 455 | 27 launches. Reading 113 MB would take 415 at the memory's peak speed, by calculation |
| Recording | 63 | 16 | Eleven new buffers, zeroed twice |
| Waiting beyond the GPU, in this call alone | 160 | 160 | The worker wakes and encodes, Metal starts, its handler runs, the caller wakes |
| Finding experts | 10 | 10 | |

| Tried alone, 6 pairs, time ÷ time before | Back to back | After a pause |
| ---- | ---- | ---- |
| Launches that don't depend on each other run together | 0.864 (0.859 to 0.869) | 0.892 (0.880 to 0.903) |
| Buffers are used again | 0.984 (0.917 to 1.056): unclear | 0.837 (0.763 to 0.918) |
| The caller encodes and commits, without the worker | 1.002 (0.981 to 1.022) | 0.972 (0.925 to 1.022) |
| Threads of the highest class | 0.982 (0.928 to 1.038) | 0.980 (0.918 to 1.046) |
| Metal doesn't hold references | 1.007 (0.983 to 1.033) | 0.989 (0.899 to 1.089) |
| The caller spins for the answer | 1.180 (1.135 to 1.226) | 0.986 (0.933 to 1.041) |

The last four aren't built. Why spinning is slower isn't known.

## Where a call waits

Medians of 800 samples, with 1 to 3. Back to back, rheon's own share is small: the rest is the system's.

| Step, µs | Back to back | After a pause |
| ---- | ---- | ---- |
| Handed over, taken by the worker, encoded, committed | 13 | 86 |
| From commit to the GPU's start | 63 | 580 |
| On the GPU | 451 | 1348 (its clock is low) |
| From its end to Metal's handler | 70 | 96 |
| From the handler to the caller | 6 | 24 |

So here a stop cost about 130 µs outside rheon, and more after a pause. **Fewer stops** are likely worth more than faster ones,
which [a chain of layers](chain-of-layers.md) then showed.

Reading 113 MB takes 415 µs at the memory's peak speed, by calculation, and a layer's 8 experts took 451 µs: less takes fewer
bytes, or the same experts for several rows. The 63 µs to the GPU's start and the 70 µs to the handler are the system's. A second
queue would win 6 µs at most, where somebody waits. A product is MLX's own function, so MLX has nothing faster there: what it had
is that picks stay on the GPU, and one evaluation for all layers.

## Ideas tried

Each as a switch that was thrown away, in the same benchmark. 6 pairs each, with 1 to 3 (4 pairs for the last three).

| Tried, time ÷ time without it | Back to back | After a pause | So |
| ---- | ---- | ---- | ---- |
| A launch per expert again | 1.031 (1.011 to 1.052) | 1.024 (1.003 to 1.045) | 3 is kept |
| Nothing runs together | 1.008 (0.991 to 1.025) | 1.036 (0.933 to 1.151) | See the next row |
| The same, with rounded weights: a launch per expert | **1.776** (1.742 to 1.808) | **1.175** (1.133 to 1.221) | 1 is kept |
| Tables in buffers | 1.009 (1.002 to 1.016) | 1.020 (1.001 to 1.039) | Inline tables are kept |
| + Nothing is zeroed | 0.990 (0.962 to 1.018) | 0.983 (0.969 to 0.997) | Later, for scratch |
| + All experts in a residency set | 0.987 (0.965 to 1.010) | 0.987 (0.966 to 1.009), **p95 2.83 to 2.32 ms** | Built: `keep_ready` |
| Untracked memory | 1.002 (0.989 to 1.015) | 0.999 (0.980 to 1.018) | Dropped |
| Relaxed math; fast math | 0.994; 1.000 | 0.997; 0.986 | Dropped |
| + The caller waits for a shared event | 0.984 (0.957 to 1.011) | 0.968 (0.953 to 0.983) | Later |
| The same, and spins at the end | 1.205 (1.196 to 1.215) | 0.950 (0.940 to 0.961) | Dropped |
| Threads of the highest class | 0.989 (0.957 to 1.022) | 1.016 (0.981 to 1.051) | Dropped |
