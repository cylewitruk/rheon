# Products of several rows: `Stored` and `Fused`

**What was measured.** Products with quantized matrices, reading the weights again for each row (`WeightArithmetic::Stored`)
against sharing each read between rows (`Fused`): experts alone, then prompts of the first target. One run each. No revision was
recorded; it came with [#20](https://github.com/cylewitruk/rheon/pull/20).

`Fused` isn't MLX's order: of 65,536 outputs of one layer of made-up experts, 67 differed from `Stored`'s, nearly all by one step
of `bf16`.

## Experts alone

| 133 experts of 4096 by 2048, 4 bits, made up | Stored | Fused |
| ---- | ---- | ---- |
| M4 Max (64 GB), 28 rows each | 53.6 ms | 34.9 ms |
| M4 Pro (48 GB), 28 rows each | 106.8 ms | 69.1 ms |
| M4 Max (64 GB), 1 row each | 3.9 ms | 3.8 ms |
| M4 Pro (48 GB), 1 row each | 7.4 ms | 7.5 ms |

## Prompts

GLM-5.3-Flash, 4 bits, on two Apple silicon hosts.

| The first target on two hosts | Stored | Fused |
| ---- | ---- | ---- |
| Prompt of 1,973 tokens | 24.5 s | 20.6 s |
| Prompt of 3,467 tokens | 43.1 to 46.3 s | 35.8 s |
| Same first choice as another engine's answer, 256 tokens each of two cases | 241 and 244 | 246 and 239 |

The last row says only that no difference shows in so few tokens.
