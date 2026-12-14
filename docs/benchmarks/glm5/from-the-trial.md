# The trial's baseline, and the engine against it

The first two-host runs of GLM-5.3-Flash (4 bits) were a trial program's, which had its own step loop, split over two hosts and
guessers around rheon's crates. Its parts moved into rheon one by one, each measured against it: the trial is the baseline of
every table here. Two Apple silicon hosts linked by Thunderbolt, a routing rank and a serving rank, each reading experts from its
own disks, 40 and 33 GiB of slots. **The workload:** a prompt of 283 tokens, 128 greedy tokens. "Guesses right" are the model's
own guesses of tokens, "rounds" the decode steps that made the 128.

**Settings of the trial's best run:** the Native profile, the extra layer on, the GPU picking; pieces of 512 KB, a copy on the
serving rank's second disk, 12 readers, every slot kept ready, freed memory kept (1 GiB); the faster-forgetting rule at 8, 32 and
0.2; guesses for the next two layers of 8 and 6 experts from every row; the small link's slots of 5 and 9 frames (31 since, as told
below), the large one's of 33; the GPU kept awake.

## The baseline

The serving rank's file cache flushed before each run, normal runs (no segment per stage). The same 128 tokens in all of them:

| Run | Settings | ms a token |
| ---- | ---- | ---- |
| One host | The serving rank's host alone, every expert from its disks (two), 30 GiB of slots, no guessing | 311.7 |
| Two hosts, the control | No guessed tokens, no guessed experts; pieces of 512 KB, the serving rank's second disk, small link 5 and 9 frames | 147.4, 148.6 |
| Two hosts, the best | The control's, with the extra layer, the GPU picking, guesses of 8 and 6 experts for the next two layers from every row | 110.5, 112.3 |

In the best runs, 2,259 of 3,222 requests were read where they landed, and 342 replies sent and landed without a copy: a reply
slot of 9 frames holds the replies of up to 4 picks, and a check of two rows has more. With reply slots of 31 frames (33 don't fit
the link: 32 receive slots times their frames may be at most 1,023), all requests and all replies but one went without a copy, at
the same time a token: 111.5 and 111.0 ms against 112.1 and 110.3, in turn and reversed. The copies cost microseconds next to
waits for disks; 31 frames is kept, as it copies less.

In the best run, of 3,222 exchanges, 3,180 were while decoding and 42 in the prompt.

## The plain engine, on one host

The serving rank's host alone, the same prompt through `rheon-sched-single`: the baseline's 128 tokens, at 311.5 ms a token
against the trial's 311.7.

## The split over two hosts

The engine's split without guesses against the trial's control, and then the small channel without copies, are records of their own
([GLM-5](README.md)).

## Both guessers in the engine

On both hosts with the best run's settings, in turn, every run with the baseline's 128 tokens:

| Run | ms a token | Guesses right | Rounds |
| ---- | ---- | ---- | ---- |
| The engine, both guessers | 109.8 | 54 of 73 | 74 |
| The trial's best | 110.0 | 54 of 73 | 74 |
| The engine, its own guesses only | 128.8 | 54 of 73 | 74 |
| The engine, guessed experts only | 119.6 | | 127 |
| The trial's best | 110.5 | 54 of 73 | 74 |
| The engine, both guessers | 110.0 | 54 of 73 | 74 |

The routing rank guessed 28,886 experts a run, 9,308 of them not yet loaded; the serving rank 24,949, 7,815 of them.

## The builder's engine and a short program

The engine assembled by rheon from settings, with a short program around it, in turn with the trial's last build, every run with the
baseline's 128 tokens:

| Run | ms a token | Guesses right | Rounds |
| ---- | ---- | ---- | ---- |
| The short program | 109.5 | 54 of 73 | 74 |
| The trial | 111.4 | 54 of 73 | 74 |
| The short program | 112.4 | 54 of 73 | 74 |
| The trial | 109.7 | 54 of 73 | 74 |
| The short program, the serving rank's host alone | 311.9 | | 127 |

## The routing rank's catalog from the serving rank

Before ("part a"), the routing rank's folder held stand-ins for the experts it lacks; after ("part b"), it learns their layouts
from the serving rank when it connects. The routing rank's folder holding only its own experts, in turn, every run with the
baseline's 128 tokens:

| Run | ms a token | Guesses right | Rounds | Routing rank ready, s |
| ---- | ---- | ---- | ---- | ---- |
| Part a | 116.4 | 54 of 73 | 74 | 11.4 |
| Part b | 109.1 | 54 of 73 | 74 | 12.1 |
| Part a | 108.7 | 54 of 73 | 74 | 4.8 |
| Part b | 109.0 | 54 of 73 | 74 | 5.7 |

The first run read from cold caches. The hello adds about 0.8 s to the routing rank's start; a token takes as long as before.

## The first step after a prompt

With part b's build and the same settings, two runs (the program printed each call's time):

| Run | Prompt, s | First round, ms | Next four, ms | Rounds after 20, median ms | ms a token after 8 |
| ---- | ---- | ---- | ---- | ---- | ---- |
| 1 | 13.7 | 305 | 250, 245, 220, 223 | 182 | 106.9 |
| 2 | 14.1 | 485 | 254, 244, 227, 221 | 182 | 106.5 |

The first token comes from the prompt; the first call only hands it over (0 ms). The first round costs about 60 to 240 ms more than
the next: a cold start, with nothing guessed or loaded before it. Building kernels isn't the cause: 33 built during the prompt took
11 to 21 ms in all. Qwen4 shows no such step. The time to the first token is the prompt's, about 14 s for 283 tokens.

Asking for the routing rank's own experts as soon as a layer's picks are split between the ranks, instead of at their own block, can
save at most what passes between the two: 0.6 ms a token, measured in the trial. Not tried.
