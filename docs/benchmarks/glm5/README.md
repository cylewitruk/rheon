# Benchmarks: GLM-5

GLM-5.3-Flash, 4 bits, larger than both hosts' memory, on one Apple silicon host and on two linked by Thunderbolt. Each record is
where its plan has it until the plan is closed or cut down. Its experts' reads and copies are under [experts](../experts/README.md).

| Record | What was measured |
| ---- | ---- |
| [The trial's baseline, and each step against it](../../plans/23-from-the-trial.md#order) | The trial program on two hosts and on one (step 0), then the engine at each step against it: ms a token, guesses right, rounds, and the first step after a prompt |
| [Differences from the authors' code](../../plans/00-numbers-and-speed.md#differences-from-the-authors-code) | Made-up GLM-5 models on the CPU against the authors' code: each stage in `f32` and `bf16`, shortcuts, routes and picks, and latent attention's largest difference in a row |
| [A raw exchange](../../plans/03-expert-parallel.md#a-lean-exchange) | An 8 KiB request and a 36 KiB reply between the hosts: round trips with full and sized slots, copied and from registered memory, against what an exchange costs in the trial program |
| [The lean exchange on two hosts](../../plans/03-expert-parallel.md#measured-the-lean-exchange-on-two-hosts) | 128 tokens after the short prompt, sized slots for decoded rows: plain decoding and guessing with copies, then without copies and with the GPU picking the best tokens; ms a token and where an exchange's time goes |
| [Part one on two hosts](../../plans/03-expert-parallel.md#measured-part-one-on-two-hosts) | The engine's split over two hosts against the trial's control, 128 tokens after the 283-token prompt: ms a token, prompt seconds and marks of an exchange |
| [The split without copies on two hosts](../../plans/03-expert-parallel.md#measured-the-split-without-copies-on-two-hosts) | The small channel without copies against part one's build, in turn: ms a token and how many exchanges land |
| [The decision on the GPU](../../plans/07-guessing-ahead.md#step-2-as-built) | Guessed tokens on two hosts: the GPU deciding a check against the GPU picking and the host deciding, and when the routing rank asks for its experts |
| [Slow parts of the first version](../../plans/07-guessing-ahead.md#slow-parts-of-the-first-version) | What each part of the model's own guesser costs a step or a prompt: the extra layer's attention and experts, copies, the host's decision, the second head |
| [Guessing ahead: the first version](../../plans/07-guessing-ahead.md#measured-the-first-version) | Greedy, 128 tokens after each prompt, on two hosts: with the model's own guesses and without; ms a token and guesses right |
| [Guessing ahead: what a round spends](../../plans/07-guessing-ahead.md#measured-what-a-round-spends) | Recorded guesses replayed on two hosts, each pair in both orders: ms a token and experts read a token |
| [Guessing ahead: measured before building](../../plans/07-guessing-ahead.md#measured-before-building) | Two tokens a step against one, on two hosts: what checking a right guess costs |
| [Prompts with `Stored` and `Fused` products](../../plans/21-microseconds.md#products-of-several-rows-measured) | The first target on two hosts: prompts of 1,973 and 3,467 tokens with each arithmetic, and first choices against another engine's answer |
