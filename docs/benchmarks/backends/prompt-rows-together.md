# Rows of a prompt in latent attention

**What was measured.** GLM-5.3-Flash, 4 bits, a prompt of 1,973 tokens in one chunk, on two Apple silicon hosts, *Native*: each
row reading its own keys in launches of their own, one after another, as their views didn't say which bytes of a buffer they used,
against all rows at the same time. No revision was recorded; it came with [#20](https://github.com/cylewitruk/rheon/pull/20).

| | A layer with latent attention | The prompt |
| ---- | ---- | ---- |
| Before | 1.5 s | 34.5 s |
| Rows at the same time | 0.6 s | 24.5 s |

Past the number of keys that a row may read, its blocks are also ranked, 16 rows at a time. That isn't measured yet: this prompt
is shorter than that.
