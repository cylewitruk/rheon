# Guesses of experts on one host

**What was measured.** One host that streams its experts, with three arms: the plain engine; its layers split into picks, experts
and sum so that a guesser can listen, guessing nothing; and guessing with the later layers' own routers. "After 8" leaves out the
first eight decoded rounds. The same tokens in every run, each model's arms in the order plain, split, guessing, guessing, split,
plain. No revision was recorded; built in [#28](https://github.com/cylewitruk/rheon/pull/28).

## GLM-5.3-Flash

A 48 GB Apple silicon host alone, every expert from its disks (room for 30 GiB of them), its own guesser of tokens off,
the reference's settings and prompt of 283 tokens, 128 tokens, the file cache dropped before each run:

| Arm | ms a token after 8 | Prompt, s | Experts loaded when asked | Read, GB |
| ---- | ---- | ---- | ---- | ---- |
| Plain | 320.9, 314.6 | 23.2, 23.6 | | 368 |
| Split, guessing nothing | 311.6, 310.7 | 22.9, 23.4 | 63.5% | 368 |
| Guessing (`ahead` 8, 6, 4, 2) | 273.5, 294.6 | 19.5, 21.4 | 69.0%, 7.1 thousand late | 413 to 415 |

Two more guessing runs, in a sequence whose other arms didn't start: 271.0 and 273.4 ms. Guessing saves 6 to 15% of a token
against plain (10.6% in the mean) and about 2 to 4 s of the prompt, for 12% more reads; splitting alone costs nothing measured.
One host keeps guessing on by default.

## Qwen4-35B-A3B

A 64 GB Apple silicon host alone, `bf16` experts streamed (room for 38 GiB), the short prompt warmed, 512 tokens:

| Arm | ms a token after 8 | Experts loaded when asked | Read, GB |
| ---- | ---- | ---- | ---- |
| Plain | 41.6, 42.6 | | 51.6 |
| Split, guessing nothing | 41.7, 41.9 | 96.7% | 51.6 |
| Guessing (`ahead` 8, 6, 4, 2) | 41.5, 41.4 | 97.4% | 110 |

Its store already holds 97% of what is asked for, so guesses double the reads (2.1 times) for little gain (41.4 against 42.1 ms in
the mean): its tuning keeps them off. Its router names a row's experts 1 to 4 layers ahead 56.9, 47.7, 46.5 and 46.3% of the time
(GLM-5's, 70.6% [one layer ahead](later-layers-routers.md)); layer 1 is the hardest, at 18%.
