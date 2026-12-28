# One row on several cores

**What was measured.** The CPU backend used to divide work between cores by rows only, so a product of a single row ran on one core.
It now divides each product into tiles of 64 outputs, which a pool of threads computes
([design](../../design/backends.md#cpu-backend)). This record compares it with the previous build. Each output is computed by one
thread in both builds, and the results are bitwise identical.

**Setup.** An Apple M4 Pro (48 GB, 14 cores) on AC power, macOS 27.3.1, rustc 1.100.1, release builds. The previous build is
`1012052`, which already [computes eight outputs at a time](cpu-outputs-together.md). The builds ran alternately on an otherwise idle
machine. The weights are made up, activations are `bf16`, and products use `Stored` weights.

## One product

One input row through `Linear::matmul`, timed from recording the command until the host's wait returns. Each cell is the range of the
medians of three runs, in microseconds. A run timed 60 calls, or 400 for the 512 × 512 matrices. The speedup compares the middle of the
three runs. The output bytes were identical in all runs.

| Matrix, outputs × inputs | Before | After | Speedup |
| ---- | ----: | ----: | ----: |
| `f32`, 512 × 512 | 34 to 80 | 23 to 37 | 1.5× |
| `f32`, 2,048 × 4,096 | 750 to 781 | 180 to 186 | 4.3× |
| `f32`, 4,096 × 2,048 | 819 to 838 | 184 to 191 | 4.5× |
| 4-bit in groups of 64, 512 × 512 | 54 to 73 | 37 to 45 | 1.5× |
| 4-bit, 2,048 × 4,096 | 1,316 to 1,341 | 210 to 224 | 6.0× |
| 4-bit, 4,096 × 2,048 | 1,263 to 1,272 | 223 to 232 | 5.7× |
| 8-bit, 512 × 512 | 47 to 49 | 35 to 41 | 1.3× |
| 8-bit, 2,048 × 4,096 | 1,542 to 1,564 | 244 to 251 | 6.4× |
| 8-bit, 4,096 × 2,048 | 1,221 to 1,233 | 221 to 228 | 5.4× |

**It uses more CPU time in total.** One run of all nine cases took 0.62 s before and 0.19 s after. The CPU time of all threads rose
from 0.60 s to 1.20 s.

## One layer's routed experts

The `routed-experts` benchmark in `bench`, run with `engine cpu`. Each row picks 8 of 16 experts. The experts are 4,096 × 2,048, 4-bit
in groups of 64, and all loaded. The builds ran in four paired blocks, each with 10 timed calls after 3 warm-up calls. Times are
milliseconds per call. The ratio is the new time divided by the previous one, with its interval over the blocks. The last column
compares the previous build with itself, to show the noise. The benchmark keeps three outputs per case, which are bitwise identical
between the builds.

| Rows | Before | After | Ratio | Noise |
| ---- | ----: | ----: | ---- | ---- |
| 1 | 33.9 | 6.5 | 0.190 (0.189 to 0.192) | 0.998 (0.993 to 1.003) |
| 2 | 53.1 | 12.2 | 0.230 (0.229 to 0.230) | 1.002 (0.997 to 1.007) |
| 8 | 75.0 | 37.0 | 0.488 (0.471 to 0.506) | 1.001 (0.996 to 1.005) |

Loading an expert is still serial. Copying one 4-bit matrix of 2,048 × 4,096 out of its record took about 65 µs, so the three matrices
of eight experts take about 1.6 of the 6.5 ms ([#447](https://github.com/cylewitruk/rheon/issues/447)).

## How the sizes were chosen

Medians of three runs, in microseconds, with the same bytes in every case.

- **Tile size:** 64 outputs was the fastest or within 6% of the fastest for the large matrices. For the 4-bit 2,048 × 4,096 matrix, 32, 64
  and 128 outputs took 256, 222 and 263 µs.
- **Minimum work per thread:** 2^17 multiplications was the fastest or within 4% of the fastest among 2^16, 2^17, 2^18, 2^19 and 2^21.
  The exception was matrices of 128 × 1,024, where 2^16 took 18 instead of 20 µs with `f32`, and 22 instead of 34 µs with 4 bits. The
  previous minimum was 2^19. With it, a 4-bit matrix of 1,024 × 1,024
  took 118 µs instead of 64 µs.

## Not measured

- Other processors, including x86-64.
- Attention, and a whole model's time per token.
- Power use, and the effect of polling workers on other work on the same machine.
