# Reading experts: guesses, rows, pieces and disks

**What was measured.** GLM-5.3-Flash, 4 bits, one expert 14.2 MB, as reading its experts from disk was built up in the trial
program, step by step: reads by threads, guesses of the next layers' experts, rules that count a prompt's rows, the size of the
pieces a read is cut into, and a second disk. On two Apple silicon hosts, a routing rank and a serving rank, unless a row says
one. Room is each host's slots for experts, in GiB. No revision was recorded; the numbers came with
[#20](https://github.com/cylewitruk/rheon/pull/20). Each table is of its own runs and settings, so they don't compare with each
other.

## One expert, and memory that is kept ready

| Measured | |
| ---- | ---- |
| One expert of 14.2 MB, by one thread, by eight | 3.8 to 4.1 ms, 2.3 to 2.5 ms, on two hosts' disks |
| A prompt of 283 tokens on one host with 24 GiB of slots, whose memory isn't kept ready, and is | Over 418 s (in small chunks), and 32 s (in one). Without it, the system had compressed 25 GB of the slots |

## Guesses of the next layers' experts

32 and 33 GiB of slots, 64 tokens after a prompt of 283, one run each, the same answer every time. A guess is the next layer's own
router, on what this layer's router saw.

| Guessed, for the next layer and the one after | Per token | Reads on the routing rank per token |
| ---- | ---- | ---- |
| Nothing | 177 ms | 38 |
| 8 experts | 170 ms | 56 |
| 8, then 6 | 164 ms | 62 |
| 12 | 179 ms | 76 |

Of the experts that were guessed for the next layer, about 69% were right, among 8. But such a guess comes only about 1.5 ms
before it's needed, and a read takes 2.5 ms. With 38 GiB on the routing rank, no guesses gave 163 to 167 ms, and 8 then 6 gave 152
to 153. The disks were busy for about 75 ms of a token, so better rules of what to keep may save more than better guesses.

For prompts, the whole share of the next layer is read while this one runs: a prompt of 283 tokens took 13.9 s instead of 17.3.

## Rules that count a prompt's rows

A rule that counts uses counts a prompt's rows as if they had come one after another, each with every expert's share. Before, a
prompt chunk counted every expert that it used once, so what was loaded last stayed: the last layers, whole. The slow count then
has many more uses in it than the fast one, so its weight matters more. 38 and 33 GiB, guessing, one run each, ms a token:

| Half after, and the slow count's weight | 64 tokens after a prompt of 1,973 | 128 tokens after 283 |
| ---- | ---- | ---- |
| 32 and 1,024 steps, 1, chunks as one step | 190 ms | about 150 ms, for 64 tokens |
| 32 and 1,024, 1, rows | 177 to 179 | 150 |
| 32 and 256, 0.1, rows | 175 | 145 |
| 64 and 1,024, 0.05, rows | **171** | **144** |

The default since is half after 8 and 32 steps, the slow count's weight 0.2.

## Pieces

Between pieces a thread takes the most urgent one, so a needed expert no longer waits behind a whole guessed tensor. The GPU
picking, 128 tokens after a prompt of 283, the same text in every run, in turn and reversed:

| Pieces | ms a token | The routing rank's waits for its own experts, a token |
| ---- | ---- | ---- |
| Whole tensors | 127.2, 125.3 | 60.8, 60.2 ms |
| 2 MB | 121.3, 122.8 | 58.0, 59.5 |
| 1 MB | 113.4, 117.2, 116.7, 113.3 | 54.6 to 56.6 |
| **512 KB** | **113.8, 111.5** | **54.3, 55.0** |
| 256 KB | 136.5, 133.6 | 72.7, 72.4 |
| 1 MB on the serving rank only | 128.6, 120.0 | 70.2, 60.6 |

## A second disk

On the serving rank's host, 12 threads: the internal disk alone read 8.4 GB/s, and with a copy on an external one 11.8 GB/s (7.2
and 4.6). On two hosts, with pieces of 512 KB, the serving rank reading from one disk against two, in turn and reversed, the same
text in every run: 115.5 and 116.0 ms a token on one, 109.6 and 111.8 on two. The routing rank waited 49.6 to 49.8 ms a token for
the serving rank's answers instead of 58.5 to 59.0; it read 84 GB from the internal disk and 50 from the external one.

## `Disks` against the trial's reader

On one disk, rheon's `Disks` was slower than the trial's own reader before it in all eight pairs of runs over three sessions, by
0.7 to 6.7 ms a token (about 2 in the middle), with both hosts freshly restarted and the serving rank's file cache flushed before
each run. Alone, the two read at the same speed: 12 threads in pieces of 512 KB, 6.2 to 6.3 GB/s and about 900 µs a read each. The
runs did the same work: the same experts owned, requests answered and experts read. No cause is known. Runs later that day were
also 4 to 6 ms slower than earlier ones with either reader. This is from before [reads of whole blocks](aligned-reads.md); it
wasn't measured again.
