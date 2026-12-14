# Benchmarks: text

Choosing a reply's tokens, and the `rheon` program from text to text.

| Record | What was measured |
| ---- | ---- |
| [Sampled picks on the device](sampled-picks.md) | Qwen4-35B-A3B, 4-bit experts held, on a 64 GB host, sampled by the checkpoint's settings, 160 tokens: the host sorting the whole row, the host selecting the top `k`, and the device; ms a token. And the device's picks against the host's |
| [Three turns on real checkpoints](three-turns.md) | Qwen4-35B-A3B and GLM-5.3-Flash, greedy, a tool offered, three turns: each turn's prompt ids, how many were reused, and how the reply ended |
| [`rheon` against the examples it replaced](rheon-against-the-examples.md) | Qwen4 `bf16` on one host and on two, and GLM-5.3-Flash on two, through `rheon run` against the examples: ids, guesses, link counts, ms a token and prompt seconds; and GLM-5's decode against the paletted copies' record |
