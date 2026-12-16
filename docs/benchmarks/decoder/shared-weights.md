# Weights shared by `Arc`

A part of a decoder holds its mixer's or feed's weights, and those by which it enters the streams, by `Arc`, so that the parts that run
one declaration share one copy. Its baseline is the same source with each part's weights its own.

Measured on an Apple M4 Max (64 GB), source `f7ef54a` (each part's own) against `f7ef54a` with the parts' weights held by `Arc` (the
change that adds this record); arithmetic as stored. The model is Llama's fixture `plain_f32` (3 layers, 24 wide, 4 heads, 50 tokens,
`f32`), loaded by Llama's own loader on the CPU and on Metal. Each run: 50 loads timed; 50 prompts of 16 tokens, each on a new
sequence; then 200 decode steps on one sequence; a step is staged, encoded, submitted, finished and its scores read back, with its
plan made beforehand. 3 runs an arm, arms alternating, warm. Times are the range of the runs' medians (µs, p50). Allocations and
heap bytes are counted by a global allocator over one load: allocations made, and the bytes of those still held once it returns,
the model's host memory (on Metal, its weights are in the device's memory, not counted); both were the same in every run.

| Arm | Device | Load | Allocations a load | Heap bytes held | Prompt of 16 | Decode |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| Own | CPU | 17.6 to 18.8 | 691 | 70,456 | 166.0 to 166.9 | 63.1 to 65.1 |
| `Arc` | CPU | 16.4 to 18.7 | 703 | 70,160 | 161.2 to 167.7 | 62.0 to 64.0 |
| Own | Metal | 62.7 to 64.6 | 846 | 47,972 | 4,848 to 4,863 | 4,909 to 4,920 |
| `Arc` | Metal | 61.5 to 62.5 | 858 | 46,212 | 4,833 to 4,858 | 4,908 to 4,939 |

Answers: both arms gave the same scores on every step (a checksum of them, equal).

What it shows: on this model, holding weights by `Arc` shows no slowdown beyond the runs' spread, on either device; a load makes two
more allocations a part (12 for 6 parts) and holds fewer heap bytes, which wasn't traced to a cause. A Metal step here is mostly its
own queue's start, made anew each step, so it measures a step's fixed cost, not the GPU's work. An immutable collection of
declarations that parts read by index wasn't built, as nothing measured here leaves it room to improve memory or time enough to pay
for it. Not measured: a real checkpoint, and a model whose layers run twice against its copy.
