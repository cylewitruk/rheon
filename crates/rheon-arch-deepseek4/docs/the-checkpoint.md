# The checkpoint

What `deepseek-ai/DeepSeek-V4.1-Flash-1017` holds, read from its settings and its 48 shards' headers at revision
`08c8657f02291e11b6f6b63e0e16014f8e748518`, and rheon's first run of it whole. The base `DeepSeek-V4.1-Flash` at
`314113f8a7dadb388215396ba5fbee2c610a04d6` has the same inference files, settings, tokenizer and tensor names.

## Its settings

From `config.json` (`text_config`): 40 layers of 5,120; 64 query heads of 512 and one key-value head of 512, its last 64
channels turning; the query through a rank of 1,280; the output in 8 groups through a rank of 1,024 each; a window of 128 rows;
384 experts of 2,304, 6 a row, one shared; `sqrtsoftplus` scores, a bias to pick, weights divided by their sum and scaled by
1.5; SwiGLU limited at 10; RMSNorm epsilon 10^-20; 4 streams, 20 rounds of balancing, mix epsilon 10^-6; a context of 1,048,576
rows. Token ids: begin 0, end 1; the model's pad, which the n-gram hash uses, is 2 (`engram_pad_token_id`), apart from the
tokenizer configuration's padding.

| Layers (0-based) | Compression | Writes | Reads |
| ---- | ---- | ---- | ---- |
| 0, 1 | None: the window only | | |
| 2 to 19 | 2 rows to 1 | 2, 8 and 14: entries, index keys, picks | The last source's entries and keys, the last index's picks |
| 20 to 39 | 1 to 1 | 20: entries, index keys, picks, candidate blocks; 24, 28, 32 and 36: picks | Layer 20's entries, keys and candidates; the last index's picks |

Every layer also writes its own window. Rotation: theta 10^4 in window-only layers; 1.6 · 10^5 with YaRN (factor 16, 65,536
rows, `beta_fast` 32, `beta_slow` 1) in the others, the index's included. Index: 32 heads of 128, the best 512 entries; layer 20
first keeps the best 2,048 blocks of 8 entries. N-gram embeddings before layers 1 and 14: n-grams of 2 to 4 tokens, 8 heads
each, rows of 256, tables of 384,006,168 and 384,016,682 rows, a compressed vocabulary of 99,092. Optional parts the settings
turn on: 3 DSpark layers of 128 experts, 3 a row; a vision encoder of 32 layers.

## How it is stored

475.24 GiB, names without a `model.` prefix:

| Part | Stored as | Size |
| ---- | ---- | ---- |
| Routed experts of the 40 layers, `layers.{l}.ffn.experts.{e}.w{1,2,3}` | FP4 E2M1, two to a byte, low nibble first, as `I8` `[out, in / 2]`; an E8M0 scale per 32 inputs, `F8_E8M0` `[out, in / 32]`; 18,800,640 bytes an expert | 268.95 GiB |
| N-gram tables, `layers.{1,14}.engram.embed` | Values FP8 E4M3 `[rows, 256]` and scales E8M0 `[rows, 8]`, two tensors | 188.83 GiB |
| Everything else the text model uses | FP8 E4M3 with an E8M0 scale per 32 × 32 block (attention, shared experts, n-gram projections); `bf16` (embedding, head, norms, router, compressors, the index's `wk` and `weights_proj`); `f32` (hyper-connection mixes, sinks, router biases) | 9.17 GiB |
| DSpark and vision | | 8.3 GiB |

`quantization_config`: `fp8`, activations `dynamic`, weight blocks `[32, 32]`, scales `ue8m0`, experts `fp4`.

## What a row reads and a sequence keeps

Counted from the sizes above, not measured in a run:

- A decoded row reads at most 240 experts (4.51 GB when none is held) and 48 table rows of 264 bytes.
- At 1,048,576 rows the compressed entries and index keys of one sequence take 3.125 GiB decoded in `bf16`, 0.87 GiB packed.

## Run whole, observed

No reference runs the whole checkpoint here, so this shows no distance from the authors' code.

- **Every tensor the family asks for** is there, stored as the table says: the checkpoint mapped on the CPU, with 8 slots for
  experts (`every_tensor_the_family_loads_of_the_checkpoint_is_stored_as_its_form_says`, in `crates/rheon/tests/deepseek4.rs`).
- **Greedy tokens:** through the builder by ids, from its own shards, on a 48 GB Apple silicon host's GPU with 16 GiB of slots,
  64 tokens after each of two prompts (15 and 705 ids) are coherent and answer them
  (`the_checkpoints_greedy_tokens_are_printed`, same file). It takes the `rheon` program's settings over the tuning: a file, as
  `--settings`, in `DEEPSEEK_V41_SETTINGS`, then `--set`'s `path=value` changes, separated by white space, in `DEEPSEEK_V41_SET`
  (`store.gib=24 guesses.ahead=[4,4]`); a value with white space goes in the file.

It came with [#94](https://github.com/cylewitruk/rheon/pull/94) (`7cfc294`); the host's chip wasn't noted. The builder's way of
reading a folder changed since, and the checkpoint hasn't been opened through it
([#130](https://github.com/cylewitruk/rheon/issues/130)). Its speed is [measured](speed-on-one-host.md) through the same test;
its reads [aren't yet](https://github.com/cylewitruk/rheon/issues/341).
