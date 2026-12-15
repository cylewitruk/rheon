# The engine split over two hosts

**What was measured.** GLM-5.3-Flash, 4 bits, through rheon's engine with its experts split between a routing rank and a serving
rank, two Apple silicon hosts linked by Thunderbolt: first with each message copied once each way, against the trial program ([its
baseline](from-the-trial.md)), then with the small channel without copies, against the build before. The prompt of 283 tokens, 128
greedy tokens. No revision was recorded; the copied split came with [#20](https://github.com/cylewitruk/rheon/pull/20), the one
without copies with [#29](https://github.com/cylewitruk/rheon/pull/29).

## Copied, against the trial

The control's settings: no guessed tokens, no guessed experts, pieces of 512 KB, the serving rank's second disk, small link slots
of 5 and 9 frames. The trial's control has no copies. The serving rank's file cache was flushed before each run, in the order
below. Every run gave the control's 128 tokens; the serving rank answered 5,345 requests in each run of the engine.

| Run | ms a token | Prompt, s |
| ---- | ---- | ---- |
| rheon's engine, split | 145.1 | 14.85 |
| The trial, the control | 141.3 | 14.73 |
| The trial, the control | 144.7 | 14.74 |
| rheon's engine, split | 146.8 | 14.85 |

About 3 ms a token (2%) and 0.1 s of the prompt behind the trial on the same evening. These runs of the engine counted the 8th step
too, which the trial doesn't: one step in 120. In the baseline, on another evening, the control took 147.4 and 148.6 ms.

Again, with marks on both ends (`Marks`), in turn: rheon 142.3 and 143.4 ms a token, the trial 141.9, all with the control's
tokens. On the same window of 119 steps the trial's run is 142.06 ms: +0.2 and +1.3 ms. The earlier runs' window explains about
0.5 ms of their gap of 2.9; the rest is likely the evening's drift, which these few runs can't show.

**Where an exchange's time goes.** Means over a whole run, the prompt's 42 exchanges among the 5,345, which carry about half of all
the waiting for loads (in the trial's control, 8.46 of 15.32 s):

| Part | Time |
| ---- | ---- |
| The routing rank packs and sends | 3.4 µs |
| The call that lets a step go on | 0.9 µs |
| The serving rank, from taking a request to its work committed | 65 to 70 µs |
| The serving rank replies | 11 µs |
| In no mark: the link, the serving rank's poll, and the wake of the thread that waits for the reply | About 62 µs |
| The serving rank's loads, in all | 14.8 s; the trial's 15.3 s |

The marks have since kept decoded rows (two at most) apart from longer ones.

## Without copies, against copied

The reference's settings (both guessers on), both hosts on the same build, in turn with the build before, the serving rank's file
cache dropped before each run; the same tokens and right guesses (54 of 73) in every run:

| Build | ms a token |
| ---- | ---- |
| Copied | 109.4, 108.2, 107.5 |
| Without copies | 108.7, 106.7, 106.9 |

Each pair was 0.65 to 1.52 ms faster without copies (0.95 in the mean), within what runs vary by; each pair ran copied first. All
342 exchanges whose request and reply each fit a small slot landed, and the serving rank read all 342 requests where they landed;
none was copied for want of a credit or a part, and no part was lost. The 1,917 exchanges whose replies take two small slots
(checks of guessed tokens, which ask for more experts) went copied on the large channel instead, unlike the trial, which kept them
on the small one and copied them out of its slots: on the small channel every reply has a credit. Their time didn't change
measurably.
