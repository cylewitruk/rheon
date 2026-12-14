# Metal's loading queue against reads by threads

**What was measured.** One record of 14.2 MB, an expert's size in GLM-5.3-Flash at 4 bits, from a file that nothing had read,
scattered places, three runs of 60, right bytes: the time until it is loaded, and until the GPU has used it. Neither the host nor
a revision was recorded; it was recorded with [#14](https://github.com/cylewitruk/rheon/pull/14).

| | Until it's loaded, ms | Until the GPU has used it, ms |
| ---- | ---- | ---- |
| Reads of 1 MB by 8 threads, past the file cache | **2.5** | **3.1 to 3.2** |
| Metal's queue, one load | 6.4 to 6.8 | 7.0 to 7.3 |
| Metal's queue, loads of 1 MB | 3.8 to 3.9 | 4.3 to 4.4 |

Records read one after another in the file's order, three runs of 16, were the other way round: Metal's queue took 1.6 to 2.0 ms,
and reads 2.4 to 2.5. It reads ahead. Experts aren't in order. With 8 or 32 records at once, all are the same within 4%: the disk
is the limit.

It leaves a copy of all it loads in the file cache. A load past the file's end was reported as complete, without an error. One
that was cancelled hadn't signalled its event after two seconds, so work on the GPU would have waited until somebody else did.
**It isn't used.**
