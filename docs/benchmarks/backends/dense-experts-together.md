# A call's dense experts in one launch

**What was measured.** A call's dense `bf16` experts of one or two rows in [one launch a
projection](../../design/backends.md#which-kernel), gate and up together, against a launch for each matrix of each expert, through
the engine; and why experts of three rows or more keep their own launches.

## Through the engine

Qwen4-35B-A3B in `bf16` through the ready-made engine at each setup's tuning, its layer that guesses on: the build with it
(`a622e5f`) against the one before, with [shared reads](shared-reads.md) (`c1b0bdf`, control), alternating, a discarded warm-up
run of each build first, the same ids in every pair. Decode: the 33-token prompt, 512 tokens, ms a token after the first eight
rounds. Prompt: the 2,266-token prompt after a one-token warm-up, seconds. A difference is this build's minus the control's, the
mean over pairs as a share of the control's median, with its 95% interval. Launches and steps a token are from one traced run of
each, on the routing rank, over a window of 400 tokens' time (400 × the ms a token) ending at its last command buffer.

| Setup | Decode, control | Decode, difference | Prompt, difference | Launches a token | Steps a token |
| ---- | ----: | ----: | ----: | ----: | ----: |
| 48 GB host alone, 24 GiB, copies on two disks, file cache purged each run | 54.6 ms | −1.95% (−2.39 to −1.51), 8 pairs | −0.03% (−0.56 to +0.50), 4 pairs | 1,503 → 735 | 589 → 586 |
| 64 GB host alone, 38 GiB (its file cache not purged) | 32.2 ms | −1.58% (−2.77 to −0.40), 6 pairs | −0.41% (−6.60 to +5.78), 8 pairs | 1,573 → 774 | 616 → 617 |
| Two hosts, every expert preloaded (33 and 31 GiB, split 52/48); launches and steps of the routing rank | 21.3 ms | −1.15% (−1.35 to −0.95), 8 pairs | −0.28% (−0.91 to +0.35), 4 pairs | 1,141 → 754 | 661 → 660 |

- **Decode gains everywhere.** Prompts stay within 1% on the 48 GB host and on two hosts; the 64 GB host's prompt interval is too
  wide to say. Launches a token halve on one host, and fall by a third on the routing rank of two; steps don't change, as the
  experts' launches already ran together. The two-host decode pairs were run twice: the first eight had two disturbed pairs (one
  arm at 39 ms a token, start times up to eight times their usual) and an interval of −11 to +27%; the rerun is above.
- **Why prompts launch an expert from 3 rows.** Before that rule, listing every call: prompts were 1.3% slower on the 48 GB host
  (+0.7 to +1.8, 4 pairs). The GPU time of a call of gate and up (the ignored test `listed_time_like_per_expert`, the 48 GB host):
  listed took 6% longer with 256 experts of 8 rows each, and a prompt chunk's skewed picks 5 to 20% longer.

## Before building

On the 48 GB host, traced with guessing on, a round (1.9 tokens) ran about 2,830 launches; its command buffers averaged 64
launches, 43 of them `gemv`: gate, up and down for every expert that a round picks in each of Qwen4's 40 layers (8 a row; a round
that checks a guess has two rows).
