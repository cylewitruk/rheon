# Measured: GLM-5

GLM-5.3-Flash, 4 bits, larger than both hosts' memory, on one Apple silicon host and on two linked by Thunderbolt. Its experts' reads and copies are under [experts](../../../docs/benchmarks/experts/README.md).

The family's own records are here; the others were measured on it under a [subject](../../../docs/benchmarks/README.md).

| Record | What was measured |
| ---- | ---- |
| [The trial's baseline, and each step against it](../../../docs/benchmarks/two-hosts/from-the-trial.md) | The trial program on two hosts and on one (step 0), then the engine at each step against it: ms a token, guesses right, rounds, and the first step after a prompt |
| [Differences from the authors' code](against-the-authors-code.md) | Made-up GLM-5 models on the CPU against the authors' code: each stage in `f32` and `bf16`, shortcuts, routes and picks, and latent attention's largest difference in a row; what each difference in calculating does |
| [A raw exchange](../../../docs/benchmarks/two-hosts/an-exchange.md#messages-alone) | An 8 KiB request and a 36 KiB reply between the hosts: round trips with full and sized slots, copied and from registered memory, against what an exchange costs in the trial program |
| [The lean exchange on two hosts](../../../docs/benchmarks/two-hosts/an-exchange.md#decoding) | 128 tokens after the short prompt, sized slots for decoded rows: plain decoding and guessing with copies, then without copies and with the GPU picking the best tokens; ms a token and where an exchange's time goes |
| [The split, copied, on two hosts](../../../docs/benchmarks/two-hosts/split-over-two-hosts.md#copied-against-the-trial) | The engine's split over two hosts against the trial's control, 128 tokens after the 283-token prompt: ms a token, prompt seconds and marks of an exchange |
| [The split without copies on two hosts](../../../docs/benchmarks/two-hosts/split-over-two-hosts.md#without-copies-against-copied) | The small channel without copies against the copied build, in turn: ms a token and how many exchanges land |
| [The decision on the GPU](../../../docs/plans/07-guessing-ahead.md#step-2-as-built) | Guessed tokens on two hosts: the GPU deciding a check against the GPU picking and the host deciding, and when the routing rank asks for its experts |
| [Slow parts of the first version](../../../docs/plans/07-guessing-ahead.md#slow-parts-of-the-first-version) | What each part of the model's own guesser costs a step or a prompt: the extra layer's attention and experts, copies, the host's decision, the second head |
| [Guessing ahead: the first version](../../../docs/plans/07-guessing-ahead.md#measured-the-first-version) | Greedy, 128 tokens after each prompt, on two hosts: with the model's own guesses and without; ms a token and guesses right |
| [Guessing ahead: what a round spends](../../../docs/plans/07-guessing-ahead.md#measured-what-a-round-spends) | Recorded guesses replayed on two hosts, each pair in both orders: ms a token and experts read a token |
| [Guessing ahead: measured before building](../../../docs/plans/07-guessing-ahead.md#measured-before-building) | Two tokens a step against one, on two hosts: what checking a right guess costs |
| [Prompts with `Stored` and `Fused` products](../../../docs/benchmarks/backends/fused-products.md#prompts) | The first target on two hosts: prompts of 1,973 and 3,467 tokens with each arithmetic, and first choices against another engine's answer |
| [Conversations of three turns](../../../docs/benchmarks/text/three-turns.md) | Its real checkpoint in conversation, through the chat runner |
| [Sampled picks](../../../docs/benchmarks/text/sampled-picks.md) | Choosing on the device: GLM-5.3-Flash's picks checked; the speed was measured on Qwen4 alone |
| [`rheon` against the examples it replaced](../../../docs/benchmarks/text/rheon-against-the-examples.md) | The program against the model-specific programs before it |
| [Agent harnesses](../../../docs/benchmarks/serving/agent-harnesses.md) | `rheon serve` under Codex CLI, Pi and mini-swe-agent |
