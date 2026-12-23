# Every byte of four hosts' expert requests

**What it shows.** `rheon`'s `tests/hosts.rs` (`hosts_rank`, `hosts_replay`) run on four hosts: a routing rank that runs no experts asks
three serving ranks for every pick, over one routed set per host, one serving rank reached through another. Each run checks, on the
hosts:

- each serving rank was asked exactly for its picks of every route the routing rank recorded, in order (layer, rows, each pick's row
  and expert, weight bits), and for nothing where it had none, so no exchange is left out, sent elsewhere or run locally;
- both ends of every link recorded the same messages, byte for byte, every one answered.

Each serving rank's record of a set's first run was then replayed to the same model alone, on its own host and backend and, where the table
below says, on others;
the set's two later runs, with the Linux hosts' buffers mapped and with `jaccl-rs`'s ranks renumbered and the coordinator on a Linux
host, are compared with its first: every record, and the routing rank's logits, kept rows, tokens and log probabilities. Two sets: every
rank on the CPU; then the Macs on Metal and the Linux hosts on the CPU. No times were measured.

## Setup

- **Hosts, in cable order:** an x86-64 Linux host (Intel Core i7-1260P, 32 GB) — 40 Gb/s — an Apple M4 Max (64 GB) — 80 Gb/s — an
  Apple M4 Pro (48 GB) — 20 Gb/s — an x86-64 Linux host (Intel Core i7-1065G7, 32 GB). The Max routes; the other three serve, the last
  reached through the Pro. Linux reaches Thunderbolt RDMA through a kernel module of its own; coordination is over Wi-Fi.
- **Revision:** rheon 14b68ee (`test: a harness for expert requests over routed sets on four hosts`) for the CPU set, ae1acb2 (`test:
  the four-host harness runs each rank on the CPU or Metal`) for the Metal set; `jaccl-rs` 0.4.0-rc.1. One debug test binary a platform,
  the macOS one of the Metal set with `backend-metal`, the Linux one cross-built on the Max (zig as C compiler and linker, for glibc
  2.39) and run on Ubuntu, whose `ldd` reports glibc 2.43.
- **Workload:** the CPU backend on every rank, or Metal on the Macs (`RHEON_HARNESS_BACKEND=metal`). The made-up routed model of `rheon::testing` (2 layers of 6 experts, `f32`) picking 3
  experts a row, made by every rank from the same code, each rank's store starting empty. Placement by builder rank (the routing rank
  is 0): layer 0 `[1, 1, 2, 2, 3, 3]`, layer 1 `[1, 2, 1, 2, 1, 2]`. The routing rank steps tokens `[1, 70]` and then `[33]` by hand,
  then reads prompts `[70]` and `[1, 70]` and decodes 6 tokens after each, greedily. Settings: `rheon::testing`'s routed preset (a store
  of 12 slots and 2 readers), otherwise the defaults (`link.routed_frames` 17).

## Runs

Each row is one session of four ranks. *Ranks* lists `jaccl-rs`'s ranks 0–3 by role (R routes; S1, S2, S3 serve as builder ranks 1–3,
S3 the one reached through S2); rank 0 coordinates. *Asked as routed* and *ends agree* are the checks above, on every link. *Records*
and *output* compare with the set's ordinary run: every record, and the routing rank's logits, kept rows, tokens and log probabilities.

| Set | Run | Ranks | Linux buffers | Every rank passed | Asked as routed | Ends agree | Records | Output |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| CPU | Ordinary | R, S1, S2, S3 | ordinary | yes | yes | yes | — | — |
| CPU | Mapped | R, S1, S2, S3 | mapped receives and staging | yes | yes | yes | identical | identical |
| CPU | Renumbered | S1, S3, S2, R | ordinary | yes | yes | yes | identical | identical |
| Metal on the Macs | Ordinary | R, S1, S2, S3 | ordinary | yes | yes | yes | — | — |
| Metal on the Macs | Mapped | R, S1, S2, S3 | mapped receives and staging | yes | yes | yes | identical | identical |
| Metal on the Macs | Renumbered | S1, S3, S2, R | ordinary | yes | yes | yes | identical | identical |

The two sets' records and outputs differ from each other, as the routing rank's and the Pro's arithmetic does: logits, kept rows and
log probabilities differ, while every token decoded is the same. The kernel's counters on
both Linux hosts confirm the buffers in both sets: no frame sent mapped and receives unmapped in the ordinary and renumbered runs, every
frame sent mapped and receives mapped in the mapped runs, and no send pending at any close.

## What each serving rank did

Counted from its record of the CPU set's ordinary run; every other run's counts are the same. *Handshake* is the handshake's messages, the placement's included;
*requests* the expert requests after it, by layer and by rows; *picks* the experts run.

| Serving rank | Host | Handshake | Requests | Layer 0 / 1 | 1 row / 2 rows | Picks | Reply bytes |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| 1 | Linux (i7-1260P) | 4 | 21 | 11 / 10 | 17 / 4 | 33 | 2,112 |
| 2 | M4 Pro | 4 | 25 | 12 / 13 | 21 / 4 | 46 | 2,944 |
| 3, through rank 2 | Linux (i7-1065G7) | 4 | 12 | 12 / 0 | 10 / 2 | 17 | 1,088 |

## Replays

Each serving rank's record of a set's ordinary run, replayed to the model alone through `serve`. *Where it ran*: on its own host and
backend, and, for the Pro's, on the Max. *Elsewhere*: the replies replayed on another platform or backend; *replies that differ*
counts of all the record's messages, the handshake's included, and *their values* the 32-bit floats of only those replies that differ.
Requests were identical in every case.

| Set | Record | Where it ran | Elsewhere: replies that differ | Their values that differ | Largest relative difference |
| ---- | ---- | ---- | ---- | ---- | ---- |
| CPU | Rank 1 (Linux CPU) | identical | 14 of 25, on macOS's CPU | 49 of 400 | 6.6e-6 |
| CPU | Rank 2 (macOS CPU) | identical, on the Pro and the Max | 11 of 29, on Linux's CPU | 67 of 432 | 2.8e-6 |
| CPU | Rank 3 (Linux CPU) | identical | 7 of 16, on macOS's CPU | 21 of 160 | 2.2e-6 |
| Metal on the Macs | Rank 1 (Linux CPU) | identical | — | — | — |
| Metal on the Macs | Rank 2 (M4 Pro, Metal) | identical, on the Pro's GPU and the Max's | 25 of 29, on the Max's CPU | 614 of 736 | 8.9e-5 |
| Metal on the Macs | Rank 3 (Linux CPU) | identical | — | — | — |

Two findings, observed apart: the CPU backend's experts give different bits on Linux and macOS
([#430](https://github.com/cylewitruk/rheon/issues/430)), and Metal's differ from the CPU's while an M4 Pro and an M4 Max agree; and the
routing rank's output differs from one rank alone on its own backend (`alone` false in every run), while within a set it is the same in
every run. Its references here are each serving rank's replay on its own platform and backend, and a set's runs against each other.
In one process on an M4 Max, ranks all on Metal give exactly the bytes of Metal alone (`tests/hosts.rs`).

## What it doesn't show

- **Speed:** nothing was timed; debug builds.
- **A GPU on Linux:** the Linux hosts ran on the CPU.
- **A real checkpoint:** only the made-up model.
- **Paths:** the line has one path between any two ranks; that a path changes nothing is shown in one process (`tests/routed.rs`'s
  diamond).
- **A Linux record replayed on the other Linux host:** not tried.
