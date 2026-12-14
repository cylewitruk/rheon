# Where loading still waits, with both guessers

**What was measured.** GLM-5.3-Flash, 4 bits, on two Apple silicon hosts, the reference's settings (a prompt of 283 tokens), 128
tokens, the model's own guesses and guessed experts both on. For each layer of decoded rows, both hosts count the experts asked
for, those already loaded, and those guessed but not loaded yet (`Marks::layers`), sampled just after the request. The counts vary
by 1 to 2% from run to run. Times come from runs that alternate with the reference's, and the text is the same in all of them. No
revision was recorded; from [#20](https://github.com/cylewitruk/rheon/pull/20).

- **The routing rank misses 13% of what it asks for, the serving rank 12%.** Most layers miss 8 to 14%. The first layer with
  experts misses 22 to 27%, and the extra layer 34 to 35%: nothing guesses ahead of either.
- **Early layers barely repeat their picks.** Of the experts a decoded token picks, the next token picks again:

  | Layer | Picked again by the next token |
  | ---- | ---- |
  | 3 | 6% |
  | 4 to 6 | 5 to 6% |
  | 10 | 13% |
  | 20 on | About 25 to 33% |

  The same token, read again later, picks the same experts no more often than chance at any of these layers. Early layers aren't
  routed by the token alone.
- **Most misses had no guess held when sampled:** 76% of the routing rank's and 87% of the serving rank's. A check has two rows,
  each picking 8 experts. Guesses of 8 for the next layer, shared by the rows in turns, cover each row's best 4 when the rows'
  rankings don't overlap.

## What helped

Each row gets the counts (`rows = "each"`), over four layers (`ahead = [8, 6, 4, 2]`), the default since. "Late" is the share of
misses that were guessed but not loaded yet when asked for.

| Guesses | ms a token | Routing rank's misses (late) | Serving rank's misses |
| ---- | ---- | ---- | ---- |
| In turns, [8, 6] (the reference) | 109.4, 109.5 (111.1 to 111.8 earlier) | 3,024 to 3,036 (24%) | 2,344 to 2,352 |
| Each row, [8, 6] | 108.2, 109.5 | 3,206 (51%) | 2,112 |
| Each row, [8, 6, 4] | 106.4 to 108.8, four runs | 2,955 to 2,964 (47%) | 2,023 to 2,026 |
| **Each row, [8, 6, 4, 2]** | **106.1 to 108.1, three runs** | 2,822 to 2,862 (45%) | 2,004 to 2,021 |
| Each row, [8] / [8, 8] / [10, 6] | 111.6 / 108.7 / 111.5 | | |

Twice as many experts are guessed, and a third more are read. The misses with no guess held fall by a third. Nearly half of what
is left was guessed but not loaded yet when asked for.

After a prompt of 1,973 tokens, the same: 118.0 and 119.8 against 114.9 and 116.4 ms a token, and the prompt takes 38.0 to 40.0 s
either way. Not measured: steps of 3 to 127 rows, such as short follow-ups, which guess up to 8 experts a row since.

## What didn't help

| Tried | Misses | Time |
| ---- | ---- | ---- |
| The extra layer's experts guessed with its router from layers 43 and 44 | Its misses 35 → 32% | Neutral. Removed |
| The cache counting layers 3 and 45 twice | Layer 3's halved; all misses the same | Neutral. Removed |
| 15% or 30% of the routing rank's experts run by the serving rank, from its second disk (`placement.helper_share`) | The routing rank's 2,930 → 1,373; the serving rank's 2,033 → 3,791 and 5,697 | 109.5 and 129.2 ms. Kept as a setting, at 0 |
| The next step's first layers guessed from the last layer's rows | None | Not measured: the guesses were let go of at once. Removed |
| Guesses read soonest needed first, not oldest first (`store.soonest`) | The routing rank's 2,845 to 2,887 → 3,043 to 3,092: far guesses wait too long | 106.5 to 108.3 → 106.1 to 107.7 ms. Kept as a setting, off |
| 8, 16 or 24 threads that read, or pieces of 1 MB, with the new guesses (12 and 512 KB are the default) | 24 threads: the routing rank's 2,814 to 2,870 → 2,655 | 113.0, 109.4, 117.5, 109.1 against 106.4 to 107.8 ms |
| At most 10 or 12 of 16 threads reading guesses, the others free for what is needed (`store.guess_readers`) | About the same | 105.4 to 107.7 against 104.8 to 107.6 ms for 12 threads without the cap, three runs each. Kept as a setting, off |

The store is full: misses move between layers, but their number stays the same, and a miss costs about the same in any layer.
