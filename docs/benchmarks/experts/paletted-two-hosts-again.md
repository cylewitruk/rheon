# Paletted copies on two hosts, measured again

GLM-5.3-Flash, 4 bits, on two hosts through `rheon run`, reading its experts from paletted copies against plain contiguous ones,
on `main` at `a1e5fa9`: the [earlier record](paletted-two-hosts.md)'s arms again, then both kinds at equal budgets at which the
routing host's process peaks at 47 GB. That comparison is the result; the arms at the routing host's earlier budget of 40 GiB aren't
comparable with the earlier record (below).

## What was measured

**Test.** `rheon run` at `a1e5fa9` (sha256 `95a12535…`, the same binary on both hosts) on the earlier records' reference workload:
their 283-id prompt (whose ids aren't in `bench/prompts` yet), 128 greedy tokens, cold (both processes and their stores new each
run, the serving host's file cache purged, the routing host's not), the preset `glm5-flash` (`Native`, the model's own guesses on, experts guessed ahead [8, 6, 4, 2]
for each row, 12 readers, pieces of 512 KiB, aligned reads, nothing placed on the serving rank beyond its experts, keep-awake
launches of 50 µs). The MLX conversion in 4 bits that the earlier records use (revision `d2b17f52` in its shards' metadata).

**Setup.** The routing rank on an Apple M4 Max (64 GB), its desktop in use and other applications left running, swap in use (seen
during the round; its amount isn't kept in the raw files) and 1.6 to 3.8 GB in its memory compressor before each run (`vm_stat`);
its file cache not purged; run at the lowest priority (`nice -n 20`). The serving rank on an Apple M4 Pro (48 GB),
nothing else running, its file cache purged before every run. The GPU's wired limit at the system's default on both. One
Thunderbolt link with RDMA. Both processes restarted every run, 20 s of rest before each.

**Arms.** Each rank's budget for experts (`store.gib`), routing / serving:

| Arm | Experts | Budget, GiB | Slots (each run's report) |
| ---- | ---- | ---- | ---- |
| A | Plain contiguous: the routing rank's model folder; the serving rank's model folder reading contiguous copies on its two disks | 40 / 33 | 3,034 / 2,503 |
| B | Paletted: the routing rank's paletted folder; the serving rank's paletted folder and a paletted copy on each disk | 40 / 33, slots set to A's (`store.slots`) | 3,034 / 2,503 |
| C | Paletted, as B | 40 / 33 | 3,268 / 2,696 |
| C36 | Paletted, as B | 36 / 33 | 2,941 / 2,696 |
| A36 | Plain, as A | 36 / 33 | 2,730 / 2,503 |

Order: a pilot of C, A and B; then A, B and C four times, in the orders ABC, BCA, CAB, ACB; then four pairs of C36 and C, then four
of A36 and C36, each set's order alternating.

**Gate.** Before any time is compared, every run's 128 ids must be those of the earlier records' runs (md5 of the ids' file
`b96562f7`) with 54 of 73 of the model's own guesses right. All 31 runs passed, pilots included; one more pilot failed while
opening the link, before any token, and isn't counted.

**Baseline.** The [earlier record](paletted-two-hosts.md#the-reference-workload), at budgets of 40 / 33 GiB, binary `26d0cfc5…`:
A 94.65 to 97.51 ms a token, B 89.53 to 90.01, C 83.16 to 83.70 (median 83.41), C's prompts 11.84 to 11.96 s; C 12.8% less time a token than
A. It has no column of peak memory.

**Columns.** Decode: `ms_after_8`, ms a token after the first eight (lower is better). Prompt: `prompt_s`, seconds, cold. Read: the
routing rank's bytes requested from its disks (`read_bytes`), GB; the serving rank's, summed over its two disks, are in the
summaries. Hit rates weren't
counted. Peak: each process's peak memory footprint (`/usr/bin/time -l`),
GB. Free: the routing host's free memory before the run (`memory_pressure`). A difference is paired by round: the mean over the
four rounds with its 95% interval (Student's t), then as a share of the first arm's median.

## Equal budgets at 36 GiB

Plain (A36) against paletted (C36), each rank at the same budget, the routing rank at 36 GiB so that its process peaks at 47.0 GB in
both arms. Four pairs, the order alternating (A36 C36, C36 A36, A36 C36, C36 A36).

| Run | Decode, ms a token | Prompt, s | Slots, routing / serving | Read, GB | Peak, routing / serving, GB | Free |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| A36, 1 | 98.74 | 12.94 | 2,730 / 2,503 | 160.5 | 46.99 / 36.77 | 83% |
| C36, 1 | 85.79 | 12.37 | 2,941 / 2,696 | 143.7 | 46.99 / 36.80 | 81% |
| C36, 2 | 85.54 | 11.75 | 2,941 / 2,696 | 143.6 | 46.99 / 36.79 | 80% |
| A36, 2 | 98.61 | 13.05 | 2,730 / 2,503 | 160.7 | 46.99 / 36.80 | 80% |
| A36, 3 | 98.54 | 12.70 | 2,730 / 2,503 | 160.4 | 46.97 / 36.80 | 80% |
| C36, 3 | 85.82 | 11.93 | 2,941 / 2,696 | 143.7 | 46.99 / 36.80 | 80% |
| C36, 4 | 85.87 | 11.63 | 2,941 / 2,696 | 143.5 | 46.99 / 36.80 | 81% |
| A36, 4 | 98.60 | 13.35 | 2,730 / 2,503 | 160.6 | 46.98 / 36.76 | 81% |

| Arm | Decode, ms a token (median) | Prompt, s (median) | Read, routing, GB (median) | Read, serving, GB (range) | Peak, routing / serving, GB |
| ---- | ---- | ---- | ---- | ---- | ---- |
| A36, plain | 98.60 | 13.00 | 160.5 | 161.1–161.3 | 46.97–46.99 / 36.76–36.80 |
| C36, paletted | 85.80 | 11.84 | 143.6 | 140.2–140.4 | 46.99 / 36.79–36.80 |

- **Paletted copies take 13.05% less time a token (12.78 to 13.32%): 12.87 ms less (12.60 to 13.13), from 98.60 to 85.80;** 14.9%
  more tokens a second at the medians. Prompts take 8.40% less time (2.03 to 14.78%), 1.09 s (0.26 to 1.92), from 13.00 to 11.84 s.
  The earlier record's C against A was 12.8% (95.5 to 83.4 at the medians) and 6.9%.
- In the same room, paletted copies hold 2,941 and 2,696 slots against plain's 2,730 and 2,503 (7.7% more); the routing rank reads
  10.5% fewer bytes (143.6 against 160.5 GB) and the serving rank 13.0% fewer (140.3 against 161.2, both disks).

## The earlier arms, and the routing host's room

A, B and C as in the earlier record, then C at 36 against 40 GiB on the routing host. Pilots are listed, not counted.

| Run | Decode, ms a token | Prompt, s | Slots, routing / serving | Read, GB | Peak, routing / serving, GB | Free |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| Pilot C | 133.56 | 13.09 | 3,268 / 2,696 | 151.5 | 51.28 / 36.81 | 83% |
| Pilot A | 142.00 | 13.88 | 3,034 / 2,503 | 171.4 | 51.30 / 36.80 | 80% |
| Pilot B | 84.43 | 11.87 | 3,034 / 2,503 | 141.9 | 48.21 / 34.28 | 81% |
| A, 1 | 136.81 | 12.84 | 3,034 / 2,503 | 170.8 | 51.30 / 36.81 | 81% |
| B, 1 | 84.57 | 11.82 | 3,034 / 2,503 | 141.9 | 48.21 / 34.28 | 80% |
| C, 1 | 128.18 | 11.95 | 3,268 / 2,696 | 151.4 | 51.29 / 36.80 | 80% |
| B, 2 | 84.70 | 11.83 | 3,034 / 2,503 | 141.6 | 48.21 / 34.27 | 80% |
| C, 2 | 126.91 | 11.82 | 3,268 / 2,696 | 150.9 | 51.29 / 36.80 | 81% |
| A, 2 | 139.32 | 13.17 | 3,034 / 2,503 | 171.1 | 51.30 / 36.80 | 80% |
| C, 3 | 127.89 | 11.86 | 3,268 / 2,696 | 151.4 | 51.29 / 36.81 | 81% |
| A, 3 | 136.61 | 12.94 | 3,034 / 2,503 | 170.9 | 51.29 / 36.80 | 81% |
| B, 3 | 84.45 | 12.04 | 3,034 / 2,503 | 141.8 | 48.21 / 34.26 | 81% |
| A, 4 | 136.76 | 13.00 | 3,034 / 2,503 | 170.7 | 51.29 / 36.76 | 81% |
| C, 4 | 131.66 | 11.92 | 3,268 / 2,696 | 151.8 | 51.28 / 36.81 | 81% |
| B, 4 | 85.19 | 12.21 | 3,034 / 2,503 | 142.2 | 48.21 / 34.27 | 81% |
| C36, 1 | 85.58 | 11.67 | 2,941 / 2,696 | 143.5 | 46.97 / 36.81 | 81% |
| C, 5 | 131.02 | 11.84 | 3,268 / 2,696 | 152.0 | 51.29 / 36.79 | 81% |
| C, 6 | 125.53 | 12.04 | 3,268 / 2,696 | 150.4 | 51.29 / 36.81 | 81% |
| C36, 2 | 85.66 | 11.65 | 2,941 / 2,696 | 143.4 | 46.99 / 36.81 | 82% |
| C36, 3 | 86.19 | 11.64 | 2,941 / 2,696 | 143.5 | 46.96 / 36.80 | 82% |
| C, 7 | 127.73 | 11.78 | 3,268 / 2,696 | 151.0 | 51.29 / 36.81 | 82% |
| C, 8 | 126.63 | 11.82 | 3,268 / 2,696 | 150.6 | 51.29 / 36.81 | 81% |
| C36, 4 | 86.13 | 11.91 | 2,941 / 2,696 | 143.9 | 46.99 / 36.79 | 81% |

| Arm | Runs | Decode, ms a token (median) | Prompt, s (median) | Read, serving, GB (range) | Peak, routing / serving, GB |
| ---- | ---- | ---- | ---- | ---- | ---- |
| A, plain, 40 / 33 GiB | 1–4 | 136.79 | 12.97 | 167.6–167.8 | 51.29–51.30 / 36.76–36.81 |
| B, paletted at A's slots, 40 / 33 GiB | 1–4 | 84.63 | 11.93 | 146.3–146.8 | 48.21 / 34.26–34.28 |
| C, paletted, 40 / 33 GiB | 1–4 | 128.04 | 11.89 | 145.9–146.3 | 51.28–51.29 / 36.80–36.81 |
| C, paletted, 40 / 33 GiB | 5–8 | 127.18 | 11.83 | 145.9–146.3 | 51.29 / 36.79–36.81 |
| C36, paletted, 36 / 33 GiB | 1–4 | 85.89 | 11.66 | 140.2–140.4 | 46.96–46.99 / 36.79–36.81 |

Paired, as computed: C − A −8.72 ms a token (−13.47 to −3.96), −6.4%, prompts −8.5% (−10.8 to −6.2%); B − A −52.65 (−54.80 to
−50.50), −38.5%; C − B +43.93 (+41.07 to +46.80); C36 − C (runs 5–8) −41.84 (−45.81 to −37.87), −32.9%, prompts −1.3% (−4.0 to
+1.4%).

**A, C and the comparisons with them don't measure the layout.** The two arms whose routing process peaks at about 51.3 GB (A and
C, all 3,034 or 3,268 slots of a 40 GiB budget used) decode at 125.5 to 139.3 ms a token, their medians 43 to 54% above the same
arms' in the earlier record. Every arm that peaks at 47 to 48 GB is near the earlier record's like arm: B (40 GiB, but A's 3,034
slots) at 84.6 against the earlier B's 89.8, and A36, with 10% fewer slots than A, at 98.6 against the earlier A's 95.5. Within
this round, C36 against C changes only the routing budget, and with it the slots and bytes read: 41.84 ms a token less (37.87 to
45.81) with the serving rank the same (33 GiB, a peak of 36.8 GB). So the routing host's room at 40 GiB slows it, beside other
applications open; why (memory pressure, the GPU's working set) isn't isolated. The slow arms also read more than at the same slots
before (A 171 GB and C 151 GB against the earlier 154 and 137), while B (142) and C36 (143.5) read about what the earlier B read.
The routing rank's CPU-side packing of an exchange took 9.0 to 9.6 µs in A and C and 8.3 to 8.7 in the others, against about 4.5
in an earlier run; what that adds to a token isn't known. The earlier record had no column of peak memory, so whether rheon's footprint at 40 GiB grew since
then can't be judged; an [earlier control](../text/rheon-against-the-examples.md) already found the same budget slow on that host
and 36 GiB not.

## What it shows

At equal budgets at which the routing host's process peaks at 47 GB, paletted copies take GLM-5.3-Flash 13.05% less time a token
than plain ones (85.80 against 98.60 ms) and 8.4% less time to read its prompt, the same tokens: the earlier record's gain holds. At
A's slot counts, paletted copies (B) decode at 84.6 ms a token, 5.8% below the earlier B and 1.5% above the earlier C.

Not measured yet: a control at 40 GiB with the routing host's other applications closed or its GPU's wired limit raised, the
routing host's file cache purged, and the mixed prompts again. Raw results: `remeasure-2026-12-20/glm`.
