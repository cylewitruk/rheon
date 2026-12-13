# Less waiting around kernels, on Metal

The first run of the [benchmark](17-benchmarks.md) showed that a call for experts loses time around its kernels, not in their arithmetic. This plan takes that time out.

**Done when** the call takes at most 1.05 times as long as MLX's, with the same bytes as before, and these comparisons are no worse beyond noise: one sequence and several, a short and a long prompt, loads in flight, and the peak of memory.

## What was measured

One layer's experts for one token: 8 of 288 experts, hidden 4096, inner 2048, 4 bits, `bf16`, all of them loaded. An Apple M4 Pro (48 GB), nothing else running, display off. 10 paired blocks; of each, samples 160 to 319, as clocks settle until then. MLX 0.32.4, called from Python. All answers were within the limit.

| µs, median of all samples | Back to back | After a pause of 4.5 ms |
| ---- | ---- | ---- |
| MLX, one graph | 609 | 2232 |
| rheon | 809 to 820 | 3050 to 3072 |
| rheon, with 1 and 2 below, as a trial | 657 | 2308 |
| rheon, with 1 to 3 below | **647** | **2243** |

| rheon ÷ MLX, geometric mean of the pairs | Back to back | After a pause |
| ---- | ---- | ---- |
| Before | 1.326 (1.287 to 1.365) | 1.251 (1.107 to 1.415) |
| With 1 and 2 | 1.082 (1.066 to 1.099) | 1.038 (1.032 to 1.044) |
| With 1 to 3 | **1.064** (1.058 to 1.069) | **0.972** (0.896 to 1.054) |
| With 1 to 3, and the ideas marked + below | 1.039 (1.029 to 1.050) | 0.991 (0.949 to 1.035) |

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

### Where a call waits

Medians of 800 samples, with 1 to 3 below. Back to back, rheon's own share is small: the rest is the system's.

| Step, µs | Back to back | After a pause |
| ---- | ---- | ---- |
| Handed over, taken by the worker, encoded, committed | 13 | 86 |
| From commit to the GPU's start | 63 | 580 |
| On the GPU | 451 | 1348 (its clock is low) |
| From its end to Metal's handler | 70 | 96 |
| From the handler to the caller | 6 | 24 |

So here a stop cost about 130 µs outside rheon, and more after a pause. **Fewer stops** are likely worth more than faster ones: that is [plan 5](05-routed-layer.md).

## 1. Launches that run together

Metal's serial encoder waits after every launch. A concurrent one doesn't, so it needs a *barrier* wherever a launch depends on one before it.

- **A launch depends on another** if both use the same bytes, and one of them writes. The recorder puts a barrier before the first launch that depends on any since the last barrier.
- **An argument is its whole allocation,** unless the code says which *part* its kernel stays within.
- **Only launches in a row of which some have parts** run together. Today these are experts' products. All others stay serial.
- **The contract of a launch** grows: its kernel stays within each argument's part. Every place that names one is checked for that.
- **Nothing else changes.** Order between command buffers and between encoders stays Metal's. Grants stay whole allocations: they guard against the host and other queues.
- **The same bytes.** Each kernel computes the same from the same inputs.

## 2. Buffers used again

- **A buffer that nobody uses any more is kept,** and the next one of its size comes from there. That is when its last handle and grant drop, as today when it is freed. So nothing that runs on the GPU can still have it.
- **What the contract says stays:** `alloc` gives zeros, and a new id.
- **How much is kept** is `Backend::keep_freed`, in bytes of the real buffers. Over it, the oldest go. At first it is zero, so nothing is kept. A caller can lower it under memory pressure, and what is kept can be asked for.
- **Later, each measured alone:** scratch that isn't zeroed, and fresh buffers that aren't zeroed again.

## 3. One launch for all experts of a step

MLX has three products for a call, each over all picks. rheon had 24, as each expert has a buffer of its own.

| Launches for 8 experts | Before | Now |
| ---- | ---- | ---- |
| Copy each pick's row of inputs | 1 | 0: the product reads the row where it is |
| Gate, up | 16 | 2, at the same time |
| Activation | 1 | 1 |
| Down | 8 | 1 |
| Weighted sum | 1 | 1 |
| **All** | **27** | **5** |

- **A table has an entry per pick:** where the GPU has the three parts of its expert's matrix, and which row it takes. The kernel looks its entry up, and runs MLX's function for a single row.
- **The same bytes.** It is the same function as before, on the same row. The tests against MLX's answers hold.
- **The GPU is told of every expert** that launches read by address, once per encoder. They are among a launch's uses, so grants and leases hold as before. It is for GPUs with argument buffers of tier 2, as all of Apple's since the A13 and M1 have. Others are refused.
- **Experts of unlike layouts** are a launch each kind. Unquantized ones, and products with rounded weights, stay a launch per expert.
- **Small tables** go with the launch, up to 4 KiB, as Metal allows: 128 picks. More are a buffer.

## 4. Ideas to test

Each as a switch that is thrown away, in this benchmark, before any is built. From [plan 0](00-numbers-and-speed.md#experiments-against-mlx-for-speed-and-accuracy) and the backlog. 6 pairs each, with 1 to 3 (4 pairs for the last three).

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

Not tried yet:

| Idea | What is tried | Can it change an answer? |
| ---- | ---- | ---- |
| Less zeroing | Scratch only, where its launches write all of it | No |
| Commands used again | Encoded once as indirect commands, with new tables | No |
| Finding experts on the GPU | **Built:** [plan 20](20-experts-on-the-gpu.md) | No |
| Wait on an event | A shared event wakes the caller. The handler still tells of failure, and ends grants and leases | No |
| Other layouts of packed weights (B) | Rows of an expert interleaved, so that a tile reads memory in order | Maybe |

The last comes after the others.

### Memory that is kept ready

`Backend::keep_ready` asks for a buffer's memory to stay where the device can use it. It's a hint: no answer depends on it. On Metal, it is a *residency set* that every queue knows. The buffer leaves it when it is freed. On the two hosts tried, a set that no work had used for about a second was no longer kept, so it is asked for again every half second. Seen before that: in the middle of a prompt, while the host waited for something else, wired memory fell by 35 GB in the whole system, 37 GB were compressed, and the next work took 10 s. Which experts are worth it is the store's [rule](06-loading-experts.md#what-to-keep-10-and-guesses-9).

| As built, 8 pairs, time ÷ time without it | Back to back | After a pause |
| ---- | ---- | ---- |
| All 288 experts ready | 0.997 (0.983 to 1.011) | 0.981 (0.967 to 0.995), p95 of all samples 2.92 to 2.34 ms |
| None, next to a build that has no residency set | 1.007 (1.000 to 1.015) | 1.006 (0.992 to 1.021) |

The system limits how much memory can be held like this, and what is held is missing elsewhere. So nothing is, unless it is asked for.

## Not decided

| | Choices |
| ---- | ---- |
| What `keep_freed` should be in normal use | A share of what the model may use, or a number |
| A first touch of a loaded expert on the GPU seems to cost 0.1 ms, and 0.5 ms after a pause | To measure: an expert that was just loaded into memory that is kept ready |
| Whether the system lets go of memory after a pause of seconds | To measure: asking again now and then |

## Tests

| | Shows |
| ---- | ---- |
| The barrier rule on random launches, against all pairs | No dependency without a barrier |
| A view past its allocation, a part too long, two that only touch | Ranges |
| A launch, a copy, a launch, in one batch | Order between encoders |
| Experts' answers against MLX's, byte by byte, with 1 to 300 picks, in and out of order | The same answers |
| What a call for experts records | Every expert is among its uses |
| Memory used again: zeros, another id, never while in use | Lifetimes |
| What is kept: the bound, the oldest first, lowered, and off | Memory |
| The benchmark: each alone, and all, on two kinds of hosts. Then whole models, as in *done when* | Speed, and that nothing is worse |

Planted mistakes, **on hosted CI only** and never beside anyone's work: a dependency that is overlooked, a range that is too short, memory that isn't zeroed, or comes back too early.
