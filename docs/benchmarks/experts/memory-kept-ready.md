# Memory that is kept ready

**What was measured.** One layer's experts on Metal for one token, 8 of 288, in the benchmark of [launches on
Metal](../backends/launches-on-metal.md): all 288 experts in a residency set (`Backend::keep_ready`) against none, 8 paired
blocks, back to back and after a pause. Elapsed time over the time without it. Neither a host nor a revision was noted beside it;
that benchmark ran on an Apple M4 Pro (48 GB), and this was built in [#12](https://github.com/cylewitruk/rheon/pull/12).

| As built, 8 pairs, time ÷ time without it | Back to back | After a pause |
| ---- | ---- | ---- |
| All 288 experts ready | 0.997 (0.983 to 1.011) | 0.981 (0.967 to 0.995), p95 of all samples 2.92 to 2.34 ms |
| None, next to a build that has no residency set | 1.007 (1.000 to 1.015) | 1.006 (0.992 to 1.021) |

## Why it is asked for again

On the two hosts tried, a set that no work had used for about a second was no longer kept, so it is asked for again every half
second. Seen before that: in the middle of a prompt, while the host waited for something else, wired memory fell by 35 GB in the
whole system, 37 GB were compressed, and the next work took 10 s.

The system limits how much memory can be held like this, and what is held is missing elsewhere. So nothing is, unless it is asked
for.

## Not measured

A first touch of a loaded expert on the GPU seemed to cost 0.1 ms, and 0.5 ms after a pause: an expert just loaded into memory
that is kept ready wasn't timed.
