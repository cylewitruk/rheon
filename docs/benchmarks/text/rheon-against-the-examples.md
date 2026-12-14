# `rheon` against the examples it replaced

Whether running a model through the `rheon` program costs anything over the program written for it: the same ids in, the same
greedy settings, through both, on Metal.

`rheon run --greedy` against the example it replaces (`examples/qwen4`, `examples/glm5-flash`), each built alone at `2c3cf4b`, the
same binaries on both hosts (sha256 `f5411850…`, `a7a4967a…`, `0865c4a7…`), as `lead` and `helper` on two. Hosts: an Apple silicon
host with 48 GB alone; on two, a 64 GB host routes (its desktop in use, its file cache not purged) and the 48 GB host serves over
Thunderbolt RDMA, its file cache purged before every run. Each setup at its tuning: Qwen4-35B-A3B `bf16`
(`Qwen/Qwen4-35B-A3B@849378c8`) alone at 24 GiB, escaped copies on both disks ([their
record](../experts/escaped-experts.md#the-48-gb-host-alone)'s C), and on two hosts at 33 and 31 GiB, plain copies, split 52/48,
every expert preloaded (its A), its layer that guesses on; GLM-5.3-Flash, 4 bits, paletted copies at 40 and 33 GiB, drafts on
([paletted copies](../experts/paletted-two-hosts.md), arm C). Each family's reference ids: Qwen4's `01-short` (33
ids, 512 tokens, no warm-up) for decode and `02-long` (2,266 ids after a one-token warm-up, 32 tokens) for the prompt; GLM-5's
283-token prompt, 128 tokens, no warm-up, both numbers from that run. A trial run of each program first, discarded; then four
pairs, the order alternating. Decode is ms a token after the first eight rounds; the prompt is its seconds. A difference is the
mean over pairs of `rheon`'s minus the example's, as a share of the example's median, with its 95% interval. The program adds
nothing if that interval lies within ±1%.

| Setup | Decode, example | Decode, `rheon` | Difference | Prompt, example | Prompt, `rheon` | Difference |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| Qwen4, one host | 44.42–45.16 ms | 44.30–44.44 ms | −0.62% (−1.98 to +0.75) | 16.33–16.35 s | 16.33–16.36 s | −0.02% (−0.18 to +0.15) |
| Qwen4, two hosts | 20.88–21.12 ms | 20.86–21.01 ms | −0.50% (−1.69 to +0.70) | 4.29–4.41 s | 4.29–4.40 s | −0.45% (−2.04 to +1.14) |
| GLM-5, two hosts | 92.68–96.15 ms | 92.73–94.27 ms | −0.39% (−3.93 to +3.16) | 11.81–11.97 s | 11.77–11.84 s | −0.53% (−1.79 to +0.74) |

- **The same ids in every run of a setup and kind, and the same guesses right** (239 of 271 for Qwen4's decode, 54 of 73 for
  GLM-5's); the same settings and room on each rank, paired peak memory within 0.04 GB; on two hosts, the same link counts (none
  lost).
- **By that rule, the program adds nothing to Qwen4's prompt on one host;** the other five intervals reach past ±1%, so they are
  inconclusive. Every mean is below zero. The widest come from one slow run of either program (45.16 ms of the example's Qwen4
  decode on one host; 96.15 and 94.27 ms in GLM-5's pairs).
- **GLM-5 decoded slower than the [paletted copies' record](../experts/paletted-two-hosts.md#the-reference-workload)** with
  the same settings, room and guesses: medians of 92.9 ms a token (the example) and 93.1 (`rheon`) against 83.4. The record's own
  build was as slow then (a median of 93.6 ms over three runs, against 93.7 for `2c3cf4b`'s, alternating): the slowdown also
  reproduces with the record's binary. A budget control implicates memory pressure on the routing host: at 40 GiB the host
  compressed roughly 10 to 13 GB of memory a run, at 36 GiB at most 15 MB. One diagnostic run of the record's build at each, with
  GPU times and store recordings joined as the record did, against the record's own (routing rank, per token):

  | Run | Decode, ms a token | GPU busy, ms | GPU idle after a commit, ms | GPU idle before local experts, ms | GPU idle before a combine that waits for the reply, ms |
  | ---- | ---- | ---- | ---- | ---- | ---- |
  | The record's, 40 GiB | 83.5 | 28.6 | 3.4 | 38.2 | 13.7 |
  | Now, 40 GiB | 101.4 | 28.5 | 31.8 | 31.9 | 24.1 |
  | Now, 36 GiB | 91.8 | 28.4 | 1.9 | 48.0 | 12.4 |

  Decode is after the first eight rounds; the other columns are over all 128 tokens. Idle after a commit is the GPU's idle time
  between a buffer's commit (or the previous buffer's end, if later) and its start, so it overlaps the two columns after it. The
  serving rank's work (28.6 against 29.2 ms a token) and the round trip between the hosts outside it (172 against 179 µs at the
  median) stayed as they were. At 36 GiB the late starts went, but with fewer slots (2,941 against 3,268) the time went to waiting
  for reads, and two plain runs took 92.0 and 92.7 ms; so a host with the record's room to spare is the likely difference, not
  shown. The 2.8% more reads (medians of 141.19 and 141.35 GB against 137.43) come with the same 23,188 expert requests, layer by
  layer.

Raw results: `p40-step4-metal`.
