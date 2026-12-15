# The index on Metal

**What was measured.** The pieces of DeepSeek-V4.1's index, each alone: scores of 32 heads of 128, weighted; each row's best by
a count or a threshold, with and without a mask; its candidate blocks, as the model builds them (the best of each block of 8
entries, the newest pinned, 2,048 blocks picked, a mask of their entries); and the gated pooling of rows 512 wide. The kind
`weighted-index` of `bench/` (`bench/src/weighted.rs`), `bf16` unless said, its inputs made up. Its checkers: picks, candidates
and masks exact; scores against their definition (`Replay`'s arithmetic, a step of the score; `Native` in `f64`); pools within a
step of their type and `2^-16` of the row's largest. Every case was right on both hosts.

Two Apple silicon hosts, the second with more GPU cores; their chips weren't noted, nor the revision: it came with
[#81](https://github.com/cylewitruk/rheon/pull/81) (`ad5a09d`). Numbers are the first host's unless said; the other agrees where
its intervals decide.

Its cases are in [`bench/index.toml`](../../../bench/index.toml), the forms kept timed, and
[`bench/index-picks.toml`](../../../bench/index-picks.toml), the picks' two forms, every engine keeping the GPU awake and 1 GiB of
freed memory. The scores' eight rows a threadgroup and the pool's pairs form are gone, so their comparisons can't be run again.

## Forms

Paired elapsed time, the second form over the first: the mean of 6 blocks of 50 samples, 24 where 6 left its 95% interval across
a bar (0.95 or `1/0.95`).

| Piece | Forms | Cases | Ratio | Kept |
| ---- | ---- | ---- | ---- | ---- |
| `IndexScores` | a threadgroup a row; eight rows | 1, 4 and 8 rows, 16,000 to 1,048,576 keys | 0.97 (contiguous prompts) to 1.16–1.19 (grown keys, 8 rows) | a row |
| `PickBest` | counting; threshold | 512 to 1,024 places, 1 to 16 rows | 1.11–1.36 unmasked; masked 1,024 not decided (0.87–1.08) | counting up to 1,024 places |
| `PickBest` | counting; threshold | 512 to 1,024 places, 32 and 64 rows | 1.18–1.25 at 512; 0.50–0.83 at 1,024 but 32 rows unmasked; 32 rows at 769 the same (1.01–1.05); 768, and 64 rows at 769, not decided | threshold past 768 |
| `PoolGated` | general; pairs | width 512, 1 to 512 rows | 0.93 (0.90–0.96, one decoded row) to 1.03 | general |

- **Picks** were run again with 24 blocks, as most intervals at 1,024 places crossed a bar after 6; the table gives those. Where
  a cutoff's places stayed undecided (masked 1,024 for few rows; 768, and 769 at 64 rows, for many) or no different (769 at 32
  rows), the side of the cutoff then in use stays. Before, every call counted up to 768 places.
- **The pairs form** of the pool (blocks fixed at two rows) was across the bar for one decoded row after 24 blocks too (0.90 to
  0.96), so the simpler stays.
- **Eight rows a threadgroup,** timed on the build before it was removed, lost on grown keys (fewer threadgroups a launch) and
  never won by 5%.

## Times

The forms kept, the median of one call; `Replay` unless said, keys contiguous unless said.

| Scores of entries | 1 row | 4 sequences | 8 rows |
| ---- | ---- | ---- | ---- |
| 16,000 | 0.16 ms | 0.25 ms | 0.31 ms |
| 524,288 | 0.92 ms | 3.32 ms | 6.49 ms |
| 1,048,576 | 1.71 ms | 6.58 ms | 12.87 ms (`Native` 11.38) |
| 1,048,576 in segments of 4,096 | 4.48 ms | – | 15.11 ms |

In `f32`, which takes another kernel: 4 sequences of 16,800 keys take 2.96 ms, against 0.24 ms in `bf16`. The other host scores
a row of 1,048,576 in 0.92 ms and 8 rows in 6.50 ms.

| Picks and candidates | 1 row | 4 rows | 64 rows |
| ---- | ---- | ---- | ---- |
| 512 of 524,288 / 1,048,576 places | 0.40 / 0.68 ms | 0.48 / 0.92 ms | – |
| 512 of 1,048,576, 16,384 eligible | 0.62 ms | 0.70 ms | – |
| 2,048 blocks of 131,072 | 0.28 ms | 0.29 ms | – |
| candidates of 16,000 / 1,048,576 entries | 0.27 / 0.34 ms | 0.27 / 0.48 ms | 0.49 ms (16,000) |

A pool of width 512 takes 0.14 ms for a decoded row completing a group, and for 512 rows. A step completing none gathers and
launches nothing.

## Launches, copies and scratch

| | Launches | Copies | Scratch |
| ---- | ---- | ---- | ---- |
| Scores | One a run of a sequence's keys: 256 for 1,048,576 in segments of 4,096 | None | None |
| A pick by counting | 1 | None | None |
| A pick by a threshold | 10 | None | 1,040 bytes a row |
| Candidates | 13 | Up to 3 a row: 184 for 64 rows | `rows · (12 · blocks + 4 · keep + 4)` bytes and the pick's: 6.3 MB for 4 rows of 1,048,576 entries |
| A mask of blocks | 2 | None | A word a block of each row |
| A pool | 1 | 2 a gathered span | |

Keys in segments, a launch each, take 2.6 times the contiguous time for a decoded row of 1,048,576. A masked pick scans every
place.
