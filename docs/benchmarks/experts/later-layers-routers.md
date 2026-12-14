# How often a later layer's router names its experts

**What was measured.** GLM-5.3-Flash, 4 bits, on two Apple silicon hosts. With `guesses.measure`, the routing rank scores, for
each layer of decoded steps (one or two rows), each row's 8 best experts by that layer's router, applied to the rows of a layer 1
to 4 layers earlier, against the 8 that the same row of that layer then picks. Of all 288 experts, whoever runs them; the extra
layer has no router here and isn't scored. One run each; the measuring itself slows guesses, so these runs' times don't count. No
revision was recorded; from [#20](https://github.com/cylewitruk/rheon/pull/20).

| Layers ahead | After 283 tokens | After 1,973 tokens |
| ---- | ---- | ---- |
| 1 | 70.6% | 67.2% |
| 2 | 61.2% | 57.3% |
| 3 | 55.3% | 51.0% |
| 4 | 50.6% | 46.0% |

- Over the step, without repeats, each figure is 1 to 3 points higher.
- Layers 37 to 41 are the easiest: about 80% one layer ahead. Layer 25 is the hardest, 43 to 45% even one layer ahead, and guesses
  that reach across it fall off: layers 26 to 28 at 2 to 4 layers ahead score 23 to 63%. Why isn't known yet.
- The first layers with experts score 52 to 59% one layer ahead: their picks are as hard to guess from the layers before as from
  the token before ([where loading still waits](where-loading-waits.md)).

Qwen4's routers, measured the same way, are [beside its guesses on one host](guesses-on-one-host.md#qwen4-35b-a3b).
