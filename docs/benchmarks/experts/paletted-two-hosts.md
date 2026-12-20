# Paletted copies on two hosts

GLM-5.3-Flash, 4 bits, reading its experts from [paletted copies](../../design/experts.md#palettes) against plain contiguous ones:
the reference workload, then 24 prompts of other kinds. Two Apple silicon hosts, the routing host's GPU about twice as fast per
expert as the serving host's, with expert budgets of 40 and 33 GiB.

| Arm | Experts | Slots | Compares |
| ---- | ---- | ---- | ---- |
| A | Plain contiguous copies | Today's budgets | The control |
| B | Paletted copies | Exactly A's counts (`store.slots`), checked in the run's report | B against A: the layout at equal room, reads included |
| C | Paletted copies | Today's budgets | C against B: the room. C against A: what a user sees |

**Timed, plain around paletted.** The routing host can't hold its plain folder (94 GiB) and its paletted one (87 GiB) at once,
so A doesn't alternate with B and C run by run; it brackets them, with two swaps of the routing rank's folder:

1. A: three runs, on the build that has palettes.
2. The routing rank's paletted folder in place of its plain one.
3. B and C: six blocks of two runs, B first in three of them and C in the other three.
4. The plain folder back.
5. A: three runs.

Each run with both processes restarted and the serving rank's file cache purged. Ms a token after the first eight,
prompt time, and the same token ids in every run. Many plain runs of this workload already exist (nine on main at `d3c7044`:
95.49 ms a token at the median, 94.88–97.26); the first A set shows this build hasn't moved plain decode, and the two A sets
together show how far the hosts drifted while B and C ran. A run beside another job is named.

**The rule, written before the runs.**

- **C against B** (the room), paired: the six within-block differences, their mean and 95% interval (Student's t, five degrees of
  freedom).
- **C against A** (what a user sees), and B against A, unpaired: C's six runs against A's six, the difference of their means with
  its 95% interval (Welch's t). C wins on this workload if that interval lies below zero and the difference is larger than the
  drift between the two A sets (their medians), with the same tokens, and prompt time's interval, by relative change, excludes a
  loss of more than 1%. A drift as large as the difference makes the result inconclusive, however small its interval.
- **The mixed prompts** then checked the win, each prompt run plain before the swap and paletted after it, paired by prompt, by
  the same rule over the set's relative changes, before the preset's copies became paletted.

## The reference workload

The reference workload (a 283-token prompt, 128 greedy tokens, drafts and guesses on) on the two hosts, with the kernels and
copies as built (binary sha256 `26d0cfc5…`, the same on both). Arm A read the plain copies (the routing rank's folder, the serving
rank's two contiguous copies on its two disks); B and C the paletted ones (the routing rank's paletted folder, the serving rank's
paletted model folder and a paletted copy on each disk). The sequence: A three times, the routing rank's folder swapped,
six blocks of B and C, swapped back, A three times; the serving rank's file cache purged before each run; no other job ran.

| Arm | Slots, routing / serving | ms a token (after the first eight) | Prompt, s | Routing rank's bytes read, GB |
| ---- | ---- | ---- | ---- | ---- |
| A, before | 3,034 / 2,503 | 95.39, 95.56, 94.65 | 12.73–12.76 | 154.4–154.8 |
| B | 3,034 / 2,503 | 89.53–90.01 (median 89.80) | 11.72–11.85 | 143.7–144.0 |
| C | 3,268 / 2,696 | 83.16–83.70 (median 83.41) | 11.84–11.96 | 137.3–137.6 |
| A, after | 3,034 / 2,503 | 95.71, 95.09, 97.51 | 12.77–12.84 | 153.8–154.5 |

- **C against A: 12.24 ms a token less (95% interval 11.19 to 13.30), 12.8%;** the two A sets' medians 0.33 ms apart. Prompts took
  6.9% less (6.5 to 7.3%). By the rule above, C wins on this workload.
- **The room, C against B (paired): 6.40 ms less (6.14 to 6.66).** The layout at equal room, B against A: 5.84 ms less (4.79 to
  6.90): each read is about 7% smaller, which [the estimate](paletted-estimate.md) left out, and fewer reads wait behind it.
- **The same 128 token ids and 54 of 73 drafts in all 18 runs.** Every piece went straight into its slot, in every arm.

Later, with the same settings, the same build decoded at a median of 93.6 ms a token over three runs: memory pressure on the routing
host is the likely reason ([`rheon` against the examples](../text/rheon-against-the-examples.md)). Measured again at `a1e5fa9`
at equal budgets of 36 and 33 GiB, paletted copies took 13.05% less time a token than plain ones ([record](paletted-two-hosts-again.md)).

**Where it went.** One diagnostic run of each arm (`host.gpu_times` and store recordings on both ranks; 97.4, 90.3 and 83.5 ms a
token with them on), joined layer by layer as for the estimate; per token over all 128 tokens:

| | A | B | C |
| ---- | ---- | ---- | ---- |
| The routing rank's GPU idle before local experts that waited for their reads | 51.2 ms (1,808 layers) | 44.8 ms (1,785) | 38.2 ms (1,625) |
| Its GPU idle before a combine that waited for the reply | 16.6 ms | 13.5 ms | 13.7 ms |
| GPU time per expert, decoded rows (fitted): serving / routing host | 57.9 / 28.4 µs | 52.9 / 26.0 µs | 52.8 / 26.0 µs |

Smaller records shorten each wait (B); more room makes fewer layers wait at all (C). The arithmetic didn't grow: with reads of fewer
bytes, a paletted expert's products took less GPU time, not more, in the fitted slope.

## The mixed prompts

The 24 prompts of other kinds (the set `mixed` of [`bench/prompts`](../../../bench/prompts/README.md)), each once on A before the
swap and once on C after it, cold, up to 128 tokens; paired by prompt. Prompt speed is the prompt's tokens over its prompt time,
from an empty store; decode speed is a token's rate after the first eight.

| Prompts | Prompt tokens/s, A → C (median) | Decode tokens/s, A → C (median) |
| ---- | ---- | ---- |
| All 24 | 7.8 → 8.5 | 11.03 → 12.60 |
| 16 of under 100 tokens | 6.3 → 6.9 | 11.41 → 12.88 |
| 8 of 681 to 2,277 tokens | 51.1 → 57.3 | 9.73 → 10.92 |

- **Decode took 12.6% less time a token on average (95% interval 10.5 to 14.7%), from 9.6 to 13.3% for 23 prompts.** The 24th
  (`p24-docs`) went from 153.1 to 98.7 ms a token: its plain run was slower than any other long prompt's (98.6 to 119.0), one run
  each, so it says little; without it, 11.6% on average.
- **Prompts took 8.6% less time (7.97 to 9.24%), each of the 24 between 5.1 and 11.9%.**
- **The same token ids in all 24 pairs.**

By the rule above, the win holds over the set, so the GLM-5 preset's copies are paletted (`migrate.encoding = "paletted"` in its
settings, whose header gives the migration).
