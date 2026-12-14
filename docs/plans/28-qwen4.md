# Qwen4

Qwen4 keeps Qwen3.5's layers (gated delta attention, attention with an output gate, routed experts with a shared expert) and adds four
things: hyper-connections of a new kind, attention that reads the rows an index picks, per-layer n-gram embeddings, and a layer that
guesses the token after next. This plan adds
them, each as a capability other families can use, on [plan 24](24-qwen35.md)'s decoder.

## What is right

The authors' code: transformers' `qwen4_exp`, `qwen4_moe` and `qwen4` (5.26), and the helpers they borrow from `glm5_next`. Fixtures of
made-up models come from it, as plan 24's do. Hugging Face documents a way to run the text model on MLX; mlx-lm 0.32.2, which the
comparison uses, doesn't run Qwen4 yet.

The layer that guesses too: transformers' `MtpModel` runs it, though the model's own forward ignores its weights. llama.cpp
(`0a069810`) is a comparison for it, not its reference ([below](#the-layer-that-guesses)).

| Model type | Feed-forward | N-gram embeddings | Index |
| ---- | ---- | ---- | ---- |
| `qwen4_moe` | Experts and a shared expert, weights divided by their sum unless the settings say not (`norm_topk_prob`) | If the settings list layers | 4 query heads by default |
| `qwen4` (dense) | One SwiGLU | None | 16 query heads by default |
| `qwen4_exp` | Experts and a shared expert | If the settings list layers | Its sizes from the settings; every attention layer has one |

## The open checkpoint

Qwen4-35B-A3B is a `qwen4_moe`. From its `config.json`: 40 layers of 2,048, three delta layers then one of attention; attention of 16
query heads and 2 key heads, 256 wide, a quarter of each head turning (64 channels), theta 10^7; delta attention of 16 key heads and 32
value heads, 128 wide, a `sigmoid` output gate; 4 streams mixed at rank 256; an index of 4 query heads and 1 key head, 128 wide, a
budget of 2,048 rows in blocks of 4; 256 experts of 512, 8 a row, and a shared one of 512; n-gram embeddings in layer 2 only (1-based),
2,048 wide, n-grams of 2 and 3 tokens, 8 tables each, sizes near 10 million, in 128 shards; a context of 1,048,576 rows; one layer
that guesses. It has no `seed` or `norm_topk_prob`, so the authors' defaults hold (1234; divided).

## The model

| | Qwen4 | Qwen3.5 |
| ---- | ---- | ---- |
| Residuals | 4 streams (below) | Plain |
| Delta layers | As Qwen3.5's; the output gate is `sigmoid` or `silu`, as the settings say | `silu` |
| Attention layers | Read the rows an index picks (below); otherwise as Qwen3.5's | Every earlier row |
| Rotation | As the settings say; without a share, the whole head | A quarter by default |
| N-gram embeddings | Before some delta layers (below) | None |
| Before the head | A last mix of the streams, which norms them itself | A norm |

### Hyper-connections

Rows are 4 streams of `hidden` values; the embedding starts all four. Before each sublayer the streams are normed, each on its own (RMS,
rounded once, its own weight), and a low-rank mixer weighs each value of each stream: `w = sigmoid(up · silu(down · n / 4))`, `down`
4·hidden to the rank, `up` back. The sublayer reads the mean over streams of `w × n`, of the normed streams. Its output `y` is added to
each of the streams as they were before the norm, times `2 · sigmoid(inject_i · n / 4)`. At the end, a last mixer of its own (its
norm, `down` and `up`, no injection) gives the row that the head reads, with no norm after it.

GLM-5's `HyperConnections` balances a full mixing matrix and isn't this. So it is a residual kind of its own, `GatedStreams`, in
`rheon-layers-residual`: `start` repeats, `enter` norms and mixes and keeps the injection weights as its `Mix`, `exit` injects, `merge`
mixes. `Residual::merge` today takes one norm's weight; a kind's final weights become a type of the kind's own, as its sublayers' are.

Speed: the two low-rank matrices of a sublayer are 8 MiB in `bf16` at the checkpoint's sizes, so each sublayer's mix reads that much.
Measure two products and fused pointwise work against one launch before choosing. As built on the CPU, the mixer's matrices are `f32`
buffers, copied on each call; before Metal they become the backend's own matrices, stored as the checkpoint stores them, with the
norm's applied weight kept in `f32`.

A prompt chunk that scores its last row picks it from the streams before the last mixer, not after: the mixer then runs on one row a
sequence, not on every row.

### A part that updates the streams

N-gram embeddings add to the streams between one sublayer's exit and the next one's entry, from the step's tokens and a state of their
own. The decoder joins those two today (`ResidualStep`). It gains a part kind for this: tokens, streams and a state in, streams out,
planned between them. The state belongs to the sequence, as a mixer's does.

### Attention that reads picked rows

Each attention layer has an index: query heads and one key head of its own width. Keys are averaged over blocks of 4 rows in `f32`, the
mean rounded back to `T`, then normed and turned at the block's first place; queries are normed and turned at their own. The index turns
by the attention's own frequencies, so as many channels turn in both (64 in the checkpoint, of 256 and of 128 wide heads), not a share
of the index's width. Fixtures have heads of unlike widths. A block's score
is the sum over heads of `max(q · k, 0)`, divided by the root of the width. A row reads the best complete blocks it may see (2,048
rows), and the rows of its own unfinished block, and attends to those alone.

GLM-5's latent attention has such an index: `PooledIndex` has these settings, and it picks blocks on the GPU. The two differ in how a
block's key is made and how blocks are scored. So:

- **Qwen4's index first, with its own fixtures.** Once both kinds have fixtures, what they share moves to one place, and GLM-5's bytes
  stay as they are (step 6, below).
- **Attention over given rows.** `Attention::encode` asks `Attend` with sources fixed by place. It gains an operation that takes each
  row's picks, as indices on the device, and gathers those keys and values. The index's picks never go to the host.
- **The pooled keys** are a sequence of their own, a row per 4 rows, and the unfinished block's keys a short tail, not a tensor of
  `Rows`, which grows by every row. GLM-5's state keeps its pooled keys this way already.
- **Tests:** a check that is rejected after completing a block, then a branch; a prompt in pieces whose cut splits a block.

As built on the CPU (transformers 5.26's `Qwen4ExpTextQSAIndexer`, the fixture in `rheon-backend-cpu`): `PoolKeys` makes each
complete block's mean, bit for bit; the norm is `RmsNormOnce`, and `Rotate` turns pooled keys with a `stride` of the block's size;
`PickBlocks` writes each row's places, ascending, for `AttendPicked`. Picks are the authors' from their tensors and from ours, whole
and in steps. Scores are divided by `√dim` in `f32` as the authors divide them, since two sums may divide to one score. Of equal scores the earlier block wins, as
in the authors' deterministic option; their default `topk` leaves ties open, and scores of 0 tie often, so the fixture's seed has none
at a row's last pick; NaN is worst. When step 6 shares the pick with GLM-5, each keeps its own order of reading: Qwen4's
blocks by place, GLM-5's by score, whose bytes depend on it. The authors turn in steps of `T`, with `cos` and `sin` rounded to `T`, and `Rotate` rounds once: within one step of
`T` at each head's largest value in `bf16`, four in `f32`.

**What both share (step 6).** How a row's blocks are scored stays each family's (Qwen4: `Σ max(q · k, 0) / √dim`; GLM-5: weighted
heads, in two profiles), and so does what a row reads within its budget: GLM-5's latent attention reads every place, `PickBlocks` the
complete blocks and, with `tail`, the rest (both models have `tail`, so they read the same). Past it, both keep the best complete blocks
by one rule, `best_blocks` in `rheon-layers-attn`: of `seen` blocks the best `keep`, ranked by `rheon_core::rank` (a higher score first,
NaN last, of equal scores the earlier block; one total order, so keeping the best and sorting them is sorting all), read in a
`BlockOrder`: `ByScore` (GLM-5, whose bytes depend on it) or `ByPlace` (Qwen4). It asks for scores only if the choice or the order needs
them: not if none are kept, nor if all are and read by place. Metal's `Choice` stays GLM-5's own encoding of what a row reads; its
selection kernels change, if at all, at step 8.

As built: the CPU's GLM-5 attention and `PickBlocks` call `best_blocks`; the CPU's experts rank by `rheon_core::rank` too. `rheon-layers-attn/tests/
blocks.rs` tests the rule alone: every block kept read by score or by place (scores asked twice, or never), none kept, ties, signed
zeros, NaN, and the best of a spread of 40 against sorting all, for every count. GLM-5's tests pass unchanged on the CPU and Metal, Qwen4's
on the CPU (it has no Metal yet). A single block is kept without a score.

**The layer, as designed (step 2c).** `Attention`'s choice of which rows a row reads becomes `Reading`, in `rheon-mixers`. It says
the state it adds to the keys' state, as a type of that state (`type State<K: State<B>>: State<B>`), and reads what the heads read:
`Attention::encode` builds its norms and rotation, then hands `Reading::read` the states and a call that makes the queries (`Keys::make`)
of the keys' half. `read` makes them, reads, and `Keys::output` follows.

- **`Sources` stay as they are.** Every `S: Sources` is a `Reading` by one blanket impl: its state is the keys' own, passed through as
  it is, it keeps `window` and `read_the_step`, and it reads by `Attend<S>`. Models built so far keep their types, states and bytes.
- **`Indexed`** reads by an index. Its state is `Both<K, Pooled>`. `Both` is a new pair of states in `rheon-states`: it stages both
  halves (checked or not), lists both halves' buffers, keeps a prefix only if both can, and `Held` splits it into its two halves.
  `Pooled` is two `Rows`, which already keep prefixes, share with branches and copy what they keep: the index's raw keys, with a window
  of a block, and a pooled key for each complete block, counted in blocks. Of a step at `start` with `rows` rows, its pooled half has
  `completed(start, rows)` rows, counted from block `start / block`, and of the first `accepted`, it keeps `completed(start, accepted)`;
  a step that can complete none stages no pooled rows, and a kept prefix that completes none leaves the pooled half as it was. The raw
  half keeps at least the unfinished block's rows, and pooling takes exactly its last `start % block`. A check that completes a block and is then rejected leaves the block out, and a branch shares what
  is kept.
- **Its weights** are its own: index queries `[heads · dim, hidden]` and key `[dim, hidden]` (the authors' one matrix, split by
  `Loader::rows`), the two norms' weights as applied, and a table of frequencies, the attention's own. Its settings are
  `PooledIndex`, the channels that turn (the attention's), and the norms' epsilon.
- **A call:** the queries and the key, from `x`; the queries normed and turned at their places. The step's raw keys go into
  `Pooled`'s step. Each sequence's raw keys from its unfinished block's first place, `start - start % block`, through the step are
  pooled (`PoolKeys`), normed and turned with a `stride` of a block from that place (`Rotate`), into `Pooled`'s step; a step that
  completes no block does none of that. `PickBlocks` then picks from the kept and the step's pooled keys, and `AttendPicked` reads all
  that the keys' state holds.
- **Only a layer that writes** its state may be `Indexed`: a stage that reads another's (`ReadsStep`, `ReadsKept`) can't append its
  own row's pooled keys. Its keys' state keeps every row.

Tests: the authors' `Qwen4ExpTextAttention` (transformers 5.26) on a fixture, picks exactly and the layer within a stated tolerance
(their eager attention rounds the softmax's weights to `T` before the values; rheon doesn't); rheon whole against in pieces, byte for
byte, with a cut inside a block; decoding; past the budget; two sequences of other remainders in one call; a check whose kept prefix
ends just before, at and just after a block's end, each then decoding on as a sequence that never guessed; a branch.

As built: `rheon-mixers/tests/attention.rs` runs `Attention<GatedGrouped, Indexed, Softmax, RmsHeads, PartialRotary>` against the
authors' layer (27 rows, budget 8, blocks of 4): every row within 2 steps of `bf16` at its largest value, 8 of `f32`; in pieces,
byte for byte the whole. The decoder's made-up model (`rheon-decoder/tests/indexed.rs`) covers checks, branches and sequences.

Speed: a row's attention reads at most 2,051 rows, but its index reads every pooled key: at a million rows, 64 MiB in `bf16` per layer
and row, 640 MiB over the ten layers, beside 20 GiB of keys and values. So: no scoring while every block a row may see fits the budget;
each pooled key read once for all heads; a prompt's rows scored in tiles, never a whole matrix of rows and blocks; scoring, picking and
attending one chain on the GPU. Long contexts also need the cache budgets of [plan 2](02-plain-engine.md).
When every block a row sees fits, Qwen4's picks are every row through its own (`All`): measure leaving out the index's queries,
norm, turn and picks for such calls, while still keeping its raw and pooled keys. `Rows` add a segment for each step they keep, so also measure
how many the pooled keys are in on a long decode, apart from the bandwidth of scoring them. On the CPU the index projects its raw keys,
and turns its pooled keys, into buffers of its own and copies them into its state; a decode of one sequence could write them in place.

### N-gram embeddings

Before the delta layers that the settings list (`ple_layer_ids`, 1-based):

1. **Ids.** For n = 2 and 3, the row's last n tokens are multiplied each by its own multiplier and joined by `xor`, then taken modulo 8
   primes, a table each. The multipliers come from the seed and the layer's place among such layers; the primes from the size base and
   the table's place among all such layers' tables. Only the first end token of the settings breaks a history: a token after it sees end
   tokens before it. That gives 16 ids a row.
2. **Lookup.** The 16 tables of a layer are one padded matrix, stored in 128 shards: an id plus its table's offset is a row of it, which
   is then found in its shard. A row is `ple_embed_dim / 16` values; the 16 side by side are the row's embedding.
3. **Gate.** A key per stream and a value come from it by two products. With `d` the normed key · the normed stream / √hidden, each
   stream's gate is `sigmoid(sign(d) · sqrt(max(|d|, 10^-6)))`, zero included. The streams then gain `gated + conv`, in that order of
   sums (fusing must keep it, or `bf16` bytes change): the gated values, and a depthwise convolution of 4 taps 3 rows apart (`silu`) over
   the gated values after a norm.

The layer keeps its last 2 tokens and the convolution's last 9 rows: the `Recurrent` state of plan 24, with a slot for each row in a
check. Tests: ids, gate and convolution across an end token and a cut between chunks.

The tables are about 41 GB in `bf16`, the checkpoint's largest part, each stored in 128 shards. A row reads 16 rows of 256 bytes, which
its tokens alone decide, so a step's are known before it starts. They are read as experts are, from memory or disk: positioned reads
and leases from `rheon-experts` and `rheon-experts-ssd`, with a key wide enough for millions of rows (an expert's is `u16`), a gather of
many rows at once, and table rows resolved straight to their shards. Popular n-grams stay in memory by the same rules. Layer 2 leaves
little time to hide 16 scattered reads; measure the pages read and the time exposed before relying on it.

**As designed (step 3), from transformers 5.26** (`Qwen4ExpTextNGramEmbedding`, `Qwen4ExpTextPLELayer`). The authors' details that
decide bytes: a shifted token is the end token where the shift reaches past the sequence's first row or over an end token (an end
token itself still sees what is before it); ids are `xor`s of `token · multiplier` in `i64`, which can't overflow; the 16 tables are one
padded matrix (`make_ngram_vocab_size_divisible_by`); norms are grouped, a stream each, `1 + w`; the convolution is `T(silu(T(conv)))`,
taps 4, `ngram_size` apart; the layer adds `T(T(gated) + conv)` to the streams.

- **A part kind.** `Work` gains `Tokens(U)`: a part that adds to the streams what it makes of the step's tokens and a state of its own.
  `Model` gains `type Tokens`, a [`TokenPart<B, Q, S>`] over the model's state type `S`; `NoTokens` for models without (all so far). The
  plan puts a new block, `Block::TokenStreams { sublayer }` (streams and tokens in, streams out), between the previous part's
  `ResidualExit` and the next part's `ResidualEnter`; a model whose layout has none keeps its plan, stages and bytes.
- **`NGrams`**, in `rheon-decoder`, is the ready-made one. Its state is `Recurrent`: the last `n − 1` tokens, kept one up so that a new
  state's zeros are none, and the convolution's last `(taps − 1) · dilation` rows; a checked step writes a slot for each row. It finds
  that state in the model's as itself or as `Either`'s first kind (Qwen4's mixers are `Either<GatedDelta, Attention<…, Indexed, …>>`).
  Its settings are the hash's (multipliers, table sizes and offsets, `n`, tables an `n`, the end token), sizes, taps and dilation, and
  epsilon; deriving the multipliers and primes from the seed is the arch crate's (step 4). Its weights: the tables as one matrix, key
  `[streams · hidden, E]`, value `[hidden, E]`, three norms' weights as applied, the convolution `[streams · hidden, taps]`.
- **A call:** ids (`NGramIds`, new, in a new `rheon-layers-embed`: hashes each row's n-grams from the step's tokens and the kept ones,
  and writes the state's tokens); rows of the tables (`Embedding::embed`, one per id, side by side the row's embedding); key and value
  (`Linear`); the streams and keys normed (`RmsNormOnce`, a stream a row); the gate (`StreamGate`, new, in `rheon-layers-embed`:
  `d = Σ key · stream / √hidden` in `f32`, `T(sigmoid(sign(d) · sqrt(max(|d|, 10^-6))) · value)`); that normed; the convolution
  (`ShortConv`, new, in `rheon-layers-ssm`: depthwise, causal, dilated, over the kept rows and the step's, `T(silu(T(Σ)))`, writing
  the state's rows); `T(gated + conv)`, then the streams plus that (`Binary::Add`).
- **Not the authors' rounding** where it costs nothing to be closer: the gate is `f32` through, rounded once; their `bf16` rounds
  after each step. The tolerance is measured on the fixture, as for the attention.

Tests: a fixture of the authors' `Qwen4ExpTextPLELayer` with end tokens inside, ids exactly and the output within a stated tolerance;
rheon whole against in pieces byte for byte, with cuts on and beside an end token and inside the convolution's reach; a made-up
decoder model for checks kept in part and branches. Tables stay in memory (`Embedding`); reading them as experts are is step 9.

As built (step 3): the norms' weights are a stream each (`RmsNormOnce` takes `k` rows of weights, row `i` of
`x` taking row `i % k`); the tables are read by `Embedding::embed_written`, as the device wrote the ids; the kept tokens are as they
are, and the sequence's place says how many of them are real; a token part has its own state, written by it, and no weights of joining
the streams (`Part::shortcut` is `None` for it, and must be); its check sees the streams' type, count and width, and each norm's
weights must be a stream each. `rheon-decoder/tests/ngrams.rs` runs `NGrams` against the authors'
layer: ids exactly, the gate, from `StreamGate` itself, within 2 steps of `bf16` (8 of `f32`) at its value, every row of the streams within 2 steps of `bf16` at its
largest value (8 of `f32`), and in pieces, with cuts on and beside end tokens, byte for byte the whole. `tests/tokens.rs` is a made-up
model with token parts first, between parts, one after another and last: pieces, checks kept in part across an end token, a branch,
and sequences decoding together.

### The layer that guesses

Off unless the builder asks for it, as GLM-5's is. With it, the last row a step keeps, when a guess is asked for, also gives a guess of
the token after the next, which the next step checks; earlier chunks of a prompt only fill the draft's cache ([plan 7](07-guessing-ahead.md)).
Its weights are `mtp.*`; it shares the model's embedding and head.

**Its reference is transformers 5.26** (`MtpModel`, `MtpLayerHC`), as for the rest of Qwen4. llama.cpp (`0a069810`,
`qwen4exp.cpp`, `common/speculative.cpp`) is a comparison: it norms the trunk's streams as one row, where transformers norms each on
its own, and pairs a prompt's first token with a row of zeros, where transformers pairs it with nothing. transformers decides both.

1. **Pairs.** As [plan 7](07-guessing-ahead.md#how-a-step-runs-it) has them: pair `p` is the trunk's row `p` (its streams after the
   last layer, before the last mixer) and the token at `p + 1`. It is the draft's row `p`, turned at place `p + 1`; a sequence's first
   token is in no pair.
2. **Join.** `e = e_proj · enorm(embedding)`; each stream `s` of `hnorm(h)`, normed on its own, gives `h_proj · h_s + e`. Norms are
   `1 + w`; each product is rounded to the model's type, as the authors' are.
3. **Block.** One layer of the model's own kinds: hyper-connections of its own, attention with an index (its own cache and pooled
   keys), experts with a shared expert.
4. **Out.** Its own last mixer, then the model's head.

**The draft's index is causal.** It pools and picks over the draft's own rows as the trunk's index does over the trunk's: blocks of
pairs 0 to 3, 4 to 7, and so on, and pair `p` reads only pairs up to `p`. transformers' `MtpCache` counts the draft's rows from one,
not zero: on a prompt pair `p`'s picks then reach pair `p + 1`'s row of the cache, a later row, and a decoded pair loses one. That is a fault of
the authors' cache, not of the layer, and rheon doesn't copy it. The fixture runs `MtpModel` on a plain `DynamicCache`, which counts
from zero and is causal (checked: pair 0's output doesn't move when pair 1's token does).

**As designed (step 5).**

- **`Paired<S>`, in `rheon-states`:** GLM-5's waiting row and pair count, for any state `S` of a draft layer. It holds the waiting
  row (the streams of the trunk's last kept row, `streams · hidden`) and `S`.
  - *Staging:* `S` is staged at the pairs' span, `(start − w, rows + w)`, `w` 1 if a row waits. The span reaches the draft's mixer
    through its lowering, so its positions, turn, cache and index count pairs, not the trunk's rows.
  - *The count:* decided once a step, when its input is lowered (on the host for now), from the tokens after the rows, and recorded
    in the step with `e`, 1 if the last kept row waits (a prompt chunk's) and 0 if it has its token (a decode's or a check's).
  - *Finishing:* keeping `k > 0` rows needs the recorded pairs `+ e` to be `w + k`; `State` gains `accepts`, which `States` answers
    `SequenceState::accepts` with, so another count fails the finish before any sequence publishes. `Commit::Replay` stays for a
    right count that a state can't keep. It keeps those pairs of `S`, and as the waiting row
    row `k − 1`'s streams if `e` is 1, else none: a decode's last row is paired already. The trunk keeps its states at row `k − 1`, as
    now. Keeping none leaves `S` and the waiting row as they were. A failure after staging, or a step finished twice, keeps nothing.
  - GLM-5's own state moves onto it later; it stays as it is now.
- **A draft part, in `rheon-decoder`:** `Model` gains `type Join`, a `DraftJoin` (`NoDraft` for models without; Qwen4's
  `StreamJoin`, the join above). `Loaded` gains the draft: its join, its block (a mixer and the experts or feed after it), its last
  mixer, its states' numbers and its experts' catalog layer, apart from its place among the blocks. `Decoder::with_draft` turns it
  on; whether a plan has the draft is part of the settings its static `plan` sees.
- **Its plan**, after the trunk's last layer:
  - The trunk's streams, every row, stay for the draft, also when the trunk scores its last rows or nothing: the draft is one more
    reader of that value, beside the trunk's `LastRows`, last mixer and head. Without the draft, the plans are as now, with no copy
    and nothing kept longer.
  - A prompt chunk: `DraftInput` (the trunk's streams and the known tokens after them) and the draft's attention, to fill its cache.
    Nothing else.
  - A decode or check: the trunk's head (and `Best` if picked), a cut where the host decides and binds the tokens after the kept rows
    (`Drive::draft`, `known_after`, `decided_after`, as GLM-5's), then `DraftInput` and the draft's attention over every pair. Its
    residual step picks each sequence's last kept pair: the row of its streams, its attention's output and every buffer of its mix (the
    hyper-connections' weights), each row's width from its buffer's bytes over the step's whole room of pairs, each sequence's
    pair at its own offset in it. That one row goes on through the experts, the last mixer
    (`ResidualMerge { norm: 1 }`) and the head.
- **A row's turn:** the draft's attention turns its rows one place on (`AttentionParams::shift`, 0 elsewhere), its keys and its
  index's queries and pooled keys too.
- **Qwen4:** `with_draft` reads `mtp.fc_embedding`, `fc_hidden`, `pre_fc_norm_embedding`, `pre_fc_norm_hidden`, `layers.0.*` and
  `hyper_connection_mixer`; the draft's experts are a layer of their own in the catalog, after the trunk's.
- **Not yet:** the decision on the device (`decided: true`); the scheduler decides on the host. transformers' assisted generation
  guesses from a prompt's own last row at once; plan 7's waits a step for the first pick. The time to a first guess is reported apart.

Tests:

- A fixture of `MtpModel` on a plain cache over the made-up model with experts. It captures, for each pair: the trunk's streams before
  the last mixer, the token after, its place, the index's count of pooled blocks, its pooled keys and its picks, and the draft's logits
  (`forward_layer` and the shared head). Cases: a prompt whose pairs cross a block (pairs 3 and 4); a prompt of one token, then its
  first pick; decoding one at a time.
- rheon's draft against it: its pooled keys after the turn (blocks starting at places 1 and 5 among them, which a shift common to
  queries and keys would leave the picks and logits of), the same picks, logits within a stated tolerance, the same guesses.
- rheon in pieces (across pairs 3 and 4), decoding, a check kept in part, a rejection and then a fork past the index's budget: the
  draft's bytes those of the whole, its state and waiting row as if only the kept rows had run.
- The trunk's scores the same, bit for bit, with the layer on and off.
- At step 10, the checkpoint: how many guesses are right, against llama.cpp's for the same captured trunk rows.

As built (step 5): `rheon-states` has `Paired` (with `Decided`) and `State::accepts`; `rheon-decoder` has `DraftLayout`,
`DraftJoin` (`NoDraft`, `StreamJoin`), `LoadedDraft` and `Model::draft`; attention has `shift`; `rheon-arch-qwen4` reads `mtp.*` when
`Config::guessing` is set. Its experts are catalog layer `layers`. The fixture (`fixtures/generate.py`) feeds `MtpModel` the trunk's last
layer's output, which transformers gives only with `tie_last_hidden_states=False`, as its assisted generation asks; its weights come from a
seed whose index has no tie at its budget's edge, since the authors pick blocks with `topk`, whose order among equal scores is the
implementation's (they are common: a block whose scores are all negative scores 0). Measured: each pair's logits within 0.0098 of the
authors' (bound 5/256), the pooled keys within 0.012, the same picks where the authors' best two are further apart than both could be
off (16 of 25 pairs; at pair 3 they are one step apart). In `tests/model.rs`: these, a prompt in pieces across pairs 3 and 4 and of one
token, checks kept in part, a prompt chunk kept in part (its last kept row waits), a fork past the budget, a count other than the decided
one (nothing kept), two sequences decoding together, the trunk with the layer on and off, and the single-host scheduler reading in
chunks and checking wrong guesses: the same text, and its guesses those of decoding by hand. Picks of the index aren't compared directly:
past the budget a different pick moves a pair's logits well past the bound (0.027 at a tie, before the seed was chosen). The draft's row
copies are its join's (`DraftJoin::copy_rows`), so a model without one needs none; a draft whose only part is its first picks its pairs
at its last mix.

Speed: a prompt's rows catch up on the device. Every pair writes the draft's cache and index, but only a row that guesses needs the
draft's experts and the head. Its experts' misses and the wait they leave per token are measured, so the draft's cost is told apart
from what its right guesses save.

### Measured alone (step 7)

Three parts are timed alone, at the open checkpoint's sizes, before step 8 wires Metal and step 9 reads tables: the mixer of
hyper-connections and the index's scan on Metal, and table rows read from shards. The two Metal parts are built as the backend's own
ops, which step 8 uses. Each part is a small kind of the [benchmark harness](../design/numbers.md#the-harness) in `bench/`, the three in one
executable, each with a generator, a checker of its own (exact answers in `f64`, or the rows' bytes from their formula) and rheon's
engine; cases name sizes, not a model. Its rules hold: a result counts only once checked, runs are paired, and the device's
times per phase come from a diagnostic run of their own (a command buffer's times cover all of it). The report says what else was
running.

**The mixer on Metal.** `Residual<GatedStreams>` for Metal: `start` (the existing spread), `enter`, `exit`, `merge`.

- *Weights as stored.* The mixer's matrices (`down`, `up`, `inject`) are in the type the checkpoint stores them in, which
  `GatedWeights` says (`stored`: `bf16` or `f32`); the norm's applied weight stays `f32`. The CPU reads either, its bytes unchanged (a
  `bf16` value is exact in `f32`); Qwen4's loader keeps them as stored (`Loader::stored`). In `bf16` the two large matrices are 8 MiB,
  `inject` 64 KiB.
- *Arithmetic.* As the CPU's `GatedMix` rounds: `n = T(x · inverse RMS · w)`, `low = T(silu(T(T(down · n) / s)))`, `gated = T(T(sigmoid(
  T(up · low))) · n)`, the mean over streams added in stream order then `T(· / s)`, and `inject = T(2 · T(sigmoid(T(T(inject · n) /
  s))))`. A product's terms are split over `G` SIMD groups: lane `l` of group `g` adds inputs `8(32g + l) + 256Gj` through 8 more in
  order, by `fma` in `f32`; a group's lanes are added by a fixed butterfly (`xor` 16, 8, 4, 2, 1), then the groups' sums in order.
  `down`, `inject` and a stream's sum of squares have `G = 8`, `up` `G = 1`. A tile of up to 8 rows reads the weights once. A CPU
  oracle can reproduce it; Metal is checked against the CPU within stated steps, as GLM-5's hyper-connections are.
- *Forms,* the plan's question (two products and fused pointwise work, against one launch). Three were built, checked byte for byte
  against each other, and timed: three launches (the norm; `down` and `inject`; `up` with the gate and the mean), two (each
  threadgroup of `down` norming its rows itself), and one (a threadgroup per tile of channels computing all of `low` itself, with no
  grid-wide barrier; a tile of every channel is one threadgroup per row). Three launches were fastest in every case, so the others
  were removed: two launches took 1.10 to 1.42 times its time; one launch 1.37 to 9.5 times with a threadgroup per tile of rows, 4.0
  to 15 times with tiles of 64 channels.

**The index's scan on Metal.** `PickBlocks` for Metal.

- *Scores:* `Σ_heads max(q · k, 0) / root` in `f32`; a block's 8 lanes each add inputs `4l + 32j` through 3 more in order, by `fma`,
  then a fixed butterfly (`xor` 4, 2, 1); heads in order. A threadgroup scores 32 blocks for up to 8 rows (as many as 4,096 query
  values allow), the rows' queries in its memory, each key read once. Pooled keys are scored where they are, a launch per run of
  adjacent segments, by the sequence's block ids; each row ranks only the blocks it sees.
- *Best blocks:* `rank_blocks` and `merge_blocks`, GLM-5's, which order as `rheon_core::rank` does (`rank_blocks` now reads a chunk's
  scores into threadgroup memory once; GLM-5's bytes are unchanged); then the kept ids sorted by place (each counts the kept ids below
  it, from threadgroup memory) and the words written. Within the budget nothing is scored and every block is read.
- *Checked:* on a grid of values whose products and sums are exact in `f32`, so that any order gives the same scores, ties included,
  Metal's picks equal the CPU's byte for byte (`tests/index.rs`: four indexes, six steps, segments apart and adjacent). The benchmark
  checks against exact `f64` scores, a swap allowed only between blocks within 10^-3 of the cut.

**As built (step 7).** Diagnostics: `Backend::with_launches_apart` commits each launch as a command buffer of its own, and a timed
queue's `Ran::launches` names the kernels each buffer ran, so a diagnostic run times each launch. `bench/` has the kinds `gated-mix`,
`index-scan` and `table-rows` (`parts generate|check`, `engine mix|scan|reads`), with `mix.toml`, `scan.toml` and `table.toml`. Engines
keep the GPU awake and 1 GiB of freed memory, as a decoder may (`awake`, `kept`).

**Measured: the mixer** (an Apple silicon laptop GPU of 40 cores; `bf16`; checkpoint sizes; median of 160 after 160, 6 blocks;
revision `b1b8ddb` plus this step). Every result within 0.0065 of the exact answer, relative to its largest value.

| Rows | Elapsed | GPU, one buffer | Norm | `down`, `inject` | `up`, gate, mean | Weights a GPU µs (low + up) |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| 1 | 106.5 µs | 24.9 µs | 7.0 | 9.0 | 10.8 | 427 KB |
| 4 | 121.5 | 31.4 | 5.7 | 11.7 | 17.5 | |
| 9 | 163.5 | 68.5 | 5.4 | 28.7 | 34.4 | |
| 16 | 181.1 | 83.0 | 5.7 | 29.6 | 48.8 | |
| 512 | 2,377 | 2,220 | 28.6 | 921 | 1,280 | |

- With a different mixer each call, from 640 MiB (past the system cache), one row takes 27.8 µs on the GPU (`down` 12.0, `up` 11.8).
- Elapsed is the GPU's time plus about 80 µs of the host's: the call's buffers and recording, which recur per mixer, and committing
  and the wait, which a model's step pays once.
- Rows cost more as a tile's products grow: `up` reads its 4 MiB once per tile of 8 rows, so 512 rows read it 64 times (1.28 ms). Many
  rows want tiled matrix products (`simdgroup` matrices); step 8 measures them against these. The backend's dense path wasn't timed
  as a baseline.
- The norm's 5.4 to 7 µs is four threadgroups' latency, not bandwidth.

**Measured: the scan** (the same GPU and settings, median of 100 after 100, 6 blocks; the download of the checkpoint ran, throttled,
during part of it). Every result as the exact scores choose, no swaps.

| Rows seen | Rows | Elapsed | GPU | Scores | `rank_blocks` | `merge_blocks` | Picks placed |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| 2,048 (all) | 1 | 87.6 µs | 11.0 µs | | | | 11.0 |
| 2,052 | 1 | 180.6 | 74.2 | 7.7 | 35.3 | | 28.3 |
| 4,096 | 1 | 252.5 | 153.2 | 7.6 | 117.7 | | 28.5 |
| 32,768 | 1 | 285.3 | 173.3 | 14.6 | 117.9 | 14.2 | 28.1 |
| 131,072 | 1 | 344.3 | 230.3 | 40.4 | 133.5 | 29.6 | 28.0 |
| 1,048,576 | 1 | 1,272 | 1,113 | 282.4 | 633.9 | 146.0 | 28.4 |
| 1,048,576 | 4 | 4,160 | 3,965 | 1,063 | 2,548 | 579 | 112.6 |

- Past the budget, ranking is most of the scan: `rank_blocks` compares each block with up to 1,024 others (O(blocks · 1,024)), and
  merging takes `log2(blocks / 1,024)` passes. A selection by threshold (a radix select over the scores' bits, then the ids above it)
  is step 8's replacement; it reads the scores a few times instead.
- Scoring 64 MiB of pooled keys at the longest takes 282 µs (about 240 GB/s of pooled keys, as the kernel names them; it reads a key
  once per row and head, from the cache after the first). In segments of 64 blocks, each twice the one before, a launch each: 370 µs
  at the longest, 101 against 40 at 131,072. That is the layout of `Rows` as step 8 grows it (below); today it keeps a segment per
  step, so serial decoding would leave one per completed block.
- Rows of a check are ranked and placed one after another (4 rows, 4 times one); scoring them together isn't cheaper per row yet.
- A whole model at a context of 1,048,576 would pay about 11 ms a token for the scans of its 10 attention layers, as measured, with
  pooled keys in one segment or few.

**Table rows from shards.** Made-up shards in the checkpoint's layout: tables of 256-byte rows, one padded matrix split into 128
files, fully written, each row's bytes a function of its place and the seed; then the checkpoint's own tables, read where its
safetensors files hold them. Reads are as `rheon-experts-ssd`'s: `read_exact_at` on files read past the system's cache (`F_NOCACHE`,
read-ahead off), from a pool of threads, a row resolved to its shard by its place. Files are dropped from the system's cache before a
case, so that pages read by an earlier case or a copy aren't served from memory.

- *Sizes:* tables of 62,500, 1,000,000 and 4,000,000 rows (256 MB to 16 GB in all), then the checkpoint's 16 tables of near
  10,000,000 rows each (their sizes distinct primes, the matrix padded; 41 GB) to confirm. The shards are made once per size and kept
  across engines.
- *Samples:* a decoding row (one draw per table, 16 rows), a check of 4 rows, a prompt chunk of 512 rows (8,192 table rows); places
  drawn evenly from a seed, one trace for every engine. Even draws are a baseline of little locality, not the worst case; popular
  n-grams are step 9's.
- *Engines:* reads of the row's 256 bytes, or of the 4 and 16 KiB around it aligned to the file's offsets (two where a row crosses
  one); 1, 4 and 16 threads.
- *Reported:* p50 and p95 time until all of a sample's rows are in, table rows a second, the bytes read, and the disk bytes the
  system charges the process (`proc_pid_rusage`, `ri_diskio_bytesread`) per table row. Those are bytes the system counts, not pages or
  the drive's own reads, and are reported as such.

All 60 cases read every byte right (against a plain read of the same place). On an Apple silicon host's internal SSD, the checkpoint's
tables, p50 (p95):

| Engine | A decoding row (16) | A check (64) | A prompt chunk (8,192) | Table rows a second, chunk | Disk bytes charged a table row, chunk |
| ---- | ---- | ---- | ---- | ---- | ---- |
| 256 B, 1 thread | 1.64 ms (1.76) | 6.74 ms | 880 ms | 9,300 | 16,642 |
| 256 B, 4 threads | 0.47 ms (0.52) | 1.81 ms | 231 ms | 35,500 | 16,642 |
| 256 B, 16 threads | 0.25 ms (0.33) | 0.64 ms | 66.7 ms | 122,800 | 16,642 |
| 4 KiB, 16 threads | **0.175 ms (0.21)** | **0.45 ms** | **45.6 ms (46.7)** | **179,600** | 4,357 |
| 16 KiB, 16 threads | 0.25 ms (0.32) | 0.65 ms | 66.7 ms | 122,800 | 16,642 |

- Disk bytes are those the system charged the process, the median of six blocks. On this workload, reads of 256 bytes were charged
  16,642 bytes a table row, as many as reads of 16 KiB, and took as long. Reads of 4 KiB aligned to the file asked for 4,352 bytes a
  row and were charged 4,357; they are the fastest everywhere: 0.684× the time of 256-byte reads for a prompt chunk (0.683 to 0.685),
  and about 0.7× for a decoding row and a check.
- Threads pay until 16 (swept for 256-byte reads only): one thread is 6.5× slower than 16 for a decoding row, 13× for a chunk.
- The working set changes nothing that matters: from 256 MB of made-up tables to the checkpoint's 41 GB, times have no trend with size
  and stay within 17% of each other in every engine (4 KiB, 16 threads: 0.16 to 0.18 ms a decoding row, 45.2 to 45.9 ms a chunk).
- So step 9 starts from 4 KiB windows read by 16 threads ahead of need, the fastest measured here. A decoding row's 16 rows cost about
  0.18 ms if none is in memory, against a whole token's budget of milliseconds; a chunk of 512 prompt rows costs about 46 ms alone.
  How much of that stays visible beside the layers before the n-gram layer, and beside experts read from the same disk, is step 9's to
  measure.

### Metal (step 8)

Qwen3.5's made-up model (plan 24's step 3) first, then both of Qwen4's, on Metal. *Right* here is two things: near the CPU (the same
greedy picks, logits within GLM-5's limits on Metal, `near`: of the largest logit, 1/16 in `bf16`, 10⁻⁴ in `f32`); and on Metal
itself, every invariance the CPU shows, byte for byte: a prompt in pieces, sequences in one step, a branch, checks kept in part,
launches apart.

**What Metal lacks.** Each is its contract's, in its backend's own module, with a test against the CPU on uneven sizes:

| Op | Used by | Kernel |
| ---- | ---- | ---- |
| `Elementwise`, `RmsNormOnce` | both | One launch each: a function per value, rows scaled; a norm per row with a weight of 1 or of `k` rows, on the norm's kernels with a function constant |
| `Residual<Plain>` with norms that round once | Qwen3.5 (Qwen4's are `GatedStreams`) | Its norms call `RmsNormOnce`; norms that round twice are as they are |
| `BiasedLinear` | both's bounds (no Qwen product has a bias, so it runs only in its tests) | A kernel of its own, for each format `Linear` has: a SIMD group an output, sums in `f32`, the `f32` bias added before the one rounding. The vendored products round `T` in and out, and their added term is `T` |
| `Rotate` | both | One thread a pair; spans and the stride from the host, `rotated` channels of `dim` |
| `Attend<All>` | Qwen3.5 | Below |
| `AttendPicked`, `PoolKeys` | Qwen4 | Below |
| `GatedDelta` | both | From GLM-5's `delta`: a threadgroup a value head, its key head shared by its group, the decay one number a head, Native's and Replay's roundings; the convolution over `q, k, v` together as the CPU's: products then sums in tap order, `T(silu(T(sum)))` (GLM-5's rounds otherwise); the products as GLM-5's |
| `ShortConv`, `NGramIds`, `StreamGate` | Qwen4 | One launch each; ids as the CPU's, in unsigned 64-bit integers: wrapping products, `xor`s, then the remainder by the table's size |
| `RouteSteps` | both | Logits from an `f32` matrix, summed in `f32`, the bias added if any, rounded once to the logits' type (`bf16` on a `bf16` model), read on the host as on the CPU |

Exactly the CPU's bytes, which their tests require: `NGramIds`, `PoolKeys` (sums in the contract's order), `Elementwise`'s copies,
scales, offsets, clamps, squares, sums and products, and `Rotate`'s channels that don't turn. Kernels are built in safe math, so `+`,
`·`, `/` and `sqrt` round as the CPU's do, and sums the contract orders are in that order, a product then a sum, not `fma`. Near the
CPU: what uses `exp`, `tanh`, `sin` or `cos` (the CPU's angles are `f64`), or sums in an order its contract leaves open (`silu` and
`sigmoid`, `StreamGate`, the convolutions, turned channels, products, norms, attention, the delta rule).

**Windows.** The convolution's window after a step is one kernel, `kept_rows`, shared by `GatedDelta` and `ShortConv`: the last `reach`
rows of the window and the step's rows, after each row when `every_row`. GLM-5's `advance`, three buffers of parts, stays as it is.

**Attention.** `Attend`'s contract says now: the softmax's sum and the values' are kept in `f32` or wider, in an order fixed by the
row's places alone; the CPU keeps `f64`. The authors' code sums in `f32` too, and *right* is near it. One kernel family for
`Attend<All>` and `AttendPicked`, one way of summing for both and for prompts and decoding:

- *Leaves.* A row's reads, in place order, are cut into chunks of 32 (the last may be short). A chunk's scores are `f32`, a lane a
  place, after the score steps at the places' own positions in the sequence; its largest score `m`, `Σ exp(s − m)` by `lanes_sum`, and
  each value channel's `Σ exp(s − m) · v` by `fma` in place order.
- *The tree.* Chunks merge in pairs, (0, 1), (2, 3) and on, then pairs of those; an odd one out is carried up unchanged. A merge takes
  the larger `m` and scales each side's sums by `exp(m_side − m)`. A leaf whose scores are all `−∞` holds nothing (`m = −∞`, sums 0),
  and a merge with such a side keeps the other as it is; NaN and `+∞` scores give NaN, as the CPU's. The sink, if any, joins once, at
  the root, as a score with no value. A row that reads nothing gives zeros; one whose scores and sink are all `−∞` gives NaN, as the
  CPU's.
- *Range.* Values are summed scaled by `2^−k`, `k = ⌈log₂ reads⌉`, and scaled back after the division, so sums of values near
  `f32`'s largest don't overflow: the same bytes as unscaled wherever neither overflows nor falls below `f32`'s normal range. A weighted
  mean of finite values is within their range, so a finite sum that scales back past `f32`'s largest is that largest, with its sign.
- *Who computes it.* Decoding rows with many chunks split them over threadgroups in aligned runs of a power of two, each a subtree of
  the same tree, and a merge launch finishes the tree; prompt tiles give a threadgroup a tile of rows and a head, each row its own tree.
  The tree is a function of the number of chunks, so a row's bytes depend on its keys and its reads alone.
- *Keys.* A sequence's keys and values come as one view each (`Grown`, below), else are joined first, as `together` does; keys and
  values may be cut apart differently.
- *Picks.* `AttendPicked` checks each row's picks before any load by them: ascending, distinct, from the sequence's first key on,
  within its keys, no later than the row's own place, then `UNPICKED` to the end, also across chunks. A bad row loads no key or value:
  it sets the device-written flag that the embedding's check uses, which fails the batch.
- *Tests.* Against the CPU's `f64` at 31, 32, 33, 1,024 and 1,025 reads, a long context, many small terms, values that cancel, a chunk
  of only `−∞` scores beside finite ones and a sink, rows of only `−∞`, NaN and `+∞` scores, two equal scores whose values are `f32`'s
  largest, and scores 0 and −17 with values `f32`'s largest; byte for byte against
  itself in pieces, in other calls, and with keys in other buffers.

**Rows in place.** After attention reads `Rows` as they are, `Rows` move onto `Grown`: keys, values and the
index's pooled keys grow in place, so a sequence's keys are one view and the scan has one segment however the context came.
`State::kept` takes the backend, as `stage` does; `States` passes its own. Moves are recorded by the step that writes the state, as
[rows in place](../design/backends.md#what-every-backend-provides) are, before it is published. Tests run on both layouts: those of rows in place, and a fork after a check kept in part across a pooled block's
end, where plain rows keep the accepted rows, `Paired` the decided pairs, pooled rows the complete blocks, and windows their last
`window − 1`.

**Ranking by a threshold.** Step 7's scan spent 634 µs of 1.1 ms ranking a million rows' blocks by counting. A row that keeps fewer
blocks than it sees ranks them by a radix select over their scores' bits: `f32` mapped to ordered `u32`, `−0` as `+0`, every NaN one
key below `−∞`, as `rank` orders them. Passes of 8 bits find the key of the `keep`-th block; the blocks above it and, of those equal to
it, the lowest ids are kept, then placed. Rows that keep none, or all they see, skip it, as now. The picks are `best_blocks`'s: a test
gives both the same buffer of scores, ties within and across tiles, NaN and both zeros, and wants the same bytes. Measured as in step
7, before and after.

**Matrix products of many rows.** Step 7's mixer reads `up` once per tile of 8 rows; tiled products (`simdgroup` matrices) are measured
against it at 512 rows. They are kept only if they win and give each row the bytes it gets alone, as the mixer's invariance needs; the
test runs the same rows tiled and one at a time. A `simdgroup` matrix sums a row in another order than the one-row path, so only a
decoding path that pads its row to a tile can give the same bytes: the trial weighs that against prompt speed, which step 10 measures,
so it moves there.

**As built, so far.** Every op above, in `rheon-backend-metal` (`elementwise`, `rotate`, `steps`, `conv`, `embed`, `gated_delta`,
`attend`, `index`; `BiasedLinear` beside `Linear`; a new feature, `embed`), with a test against the CPU each: the exact ones byte for
byte (n-gram ids and kept tokens, pooled keys, kept windows, a gate's sum that cancels, the copies, scales and clamps with NaN, zeros
and infinities), the rest within 1/128 in `bf16` and 10⁻⁵ in `f32` of the largest value (the delta rule's state and windows
included, and its decay deep in the softplus's tail); attention at the listed counts of reads and edge cases, steps with values of
their own, picks read as far as their first `UNPICKED` (the same bytes at any width), places past 2³², and bad picks failing their
batch wherever they are. Each threadgroup checks its row's picks whole. Products of matrices share one kernel (`summed`, after the
mixer's `products`, now in the prelude), as do rows put next to each other (`base::together`, GLM-5's too) and windows
(`kept_rows`). `Rows` keep each tensor as `Grown` rows (`State::kept` takes the backend; `RowsStep::record` records a move), so a
sequence's keys are one memory, moved only when it is full or far too large. The made-up Qwen3.5 and both Qwen4s, the layer that
guesses on, are near the CPU with the same clear picks; on Metal, the same bytes in pieces as whole, and after a check kept in part
and a fork as if never checked, guessing or not. A step's moves are recorded before it settles (`State::recorded`), and its readers see
moved rows where they went. Ranking by a threshold is built (`radix_count`, `radix_pick`, `radix_keep`): the same picks as the CPU's
on exact ties within and across chunks, NaN and zeros, and the same as `best_blocks` on the same scores (a cut among both zeros, NaN
kept where too few numbers are). Its nine launches cost more than counting does over few blocks, so a tile
whose rows see at most 768 blocks counts, as before; both pick the same. GPU time of the scan, as step 7 measured it (all checked right):

| Context, rows | Counting (step 7) | Threshold | As built |
| ---- | ---- | ---- | ---- |
| 2,051, 1 | 75 µs | 145 µs | 76 µs |
| 4,096, 1 | 153 µs | 123 µs | 123 µs |
| 131,072, 1 | 230 µs | 159 µs | 159 µs |
| 131,072, 4 | 658 µs | 279 µs | 279 µs |
| 1,048,575, 1 | 1.11 ms | 0.48 ms | 0.48 ms |
| 1,048,575, 4 | 3.96 ms | 1.31 ms | 1.31 ms |

The 10 attention layers of a whole model then pay about 4.8 ms a token for their scans at a context of a million rows, in one segment.

**Not in this step.** Qwen's route on the device (each layer's logits are read on the host, so a layer of experts waits for the host
on Metal as `Parted` does on the CPU) is step 10's, where speed is measured; so are 4-bit weights for the checkpoint.

**Tests.** In `rheon-backend-metal/tests`, as GLM-5's `model.rs`: Qwen3.5's made-up model and Qwen4's two (with an n-gram layer, past
the index's budget, the layer that guesses on), near the CPU; a prompt in pieces, sequences in one step, a branch, a check kept in
part, each the same bytes on Metal as the whole.

### Tables read from disk (step 9)

The n-gram tables stay on disk; a step's table rows are read while the layers before the n-gram layer run. *Right* is the bytes of tables
in memory: the same logits, on each backend.

- **Ids from the device.** A row's ids depend on its tokens and the sequence's kept ones, which the device's state holds, restored by
  checkpoints and forks and kept in part by checks; so the device makes them, with `NGramIds`, in a first segment of the step of its
  own (`Block::TokenIds`, which reads the kept tokens and writes only the ids: the n-gram part still writes its state). The host reads
  them at a `Cut::Land` after that segment, a landing of its own, and starts the gather. (The host has no sequence state at a landing,
  so it couldn't make them itself; reading them costs one more wait for the device a step, which is measured.)
- **A store of table rows** (`rheon-experts-ssd`): shards resolved by row through their cumulative lengths (shards may differ; the
  fixture's last is short), with the checks step 7's benchmark wrote, moved into the crate and used by both; keys of 64 bits; and
  `gather(ids, out)`: each row read as the 4 KiB window around it, aligned to its file, from a pool of 16 threads, past the system's
  cache, as step 7 measured fastest. Rows wanted twice in a gather are read once. Popular rows stay in memory: a cache under a budget of
  bytes, least recently used out first, consulted before any read, its rows keyed by checkpoint and n-gram layer as well as row.
- **Ahead of need.** Each step owns a buffer for its table rows, which the device reads (shared memory), bound with the step. Its gather
  starts at the first landing, once the ids are in; the layers before the n-gram layer then run while the rows are read, and a second
  `Cut::Land` before the n-gram layer waits for the gather. Both landings are kinds of their own beside a route's, so a gather and a
  later router's landing in the same step each find theirs; a test has both. For a prompt, chunk `j + 1`'s ids can't be made before
  chunk `j` keeps its tokens, so chunks gather as decoding does; their reads are many, from 16 threads. `TokenStreams` gains an input of
  gathered rows, which the n-gram part reads in place of `Embedding::embed_written` when the model's tables are on disk; the loader
  then doesn't join the tables. In memory, nothing changes, and there are no such cuts.
- **Failure.** A read that fails fails the step before anything is published.
- **Tests.** A made-up Qwen4 with its tables in shards on disk (a short last shard) gives the bytes of the same tables in memory, on the
  CPU and on Metal, in pieces and decoding; a check kept in part, then a fork across an end token; a gather across shard ends and with
  repeated rows; the cache under a budget smaller than a step's rows; a failing read.
- **Measured** (step 10's host and checkpoint): the time a token and a prompt chunk wait for rows, with expert reads running beside
  them, the cache's hit rate and the disk bytes a row, against tables in memory where they fit. 4 KiB windows from 16 threads are where
  this starts, not a given.

**As built (step 9).** `TableRows` in `rheon-experts-ssd` (`Reading`: window, threads, budget; `gather` then `Gather::finish`, which
owns its table so that it can wait between landings; hits and misses counted). `Block::TokenIds` and `Block::TokenRows` in the IR;
`Model::rows_from_host` says which parts read gathered rows; the decoder plans the ids first, cuts after them and before the part, and
lands `Landing::Ids` (reads the ids, starts the gather) and `Landing::Rows` (binds the rows) beside routes; the two landings of a part
share a slot for the gather, which the step's landings own. `TokenPart` gains `ids`, `start` and `finish`; the n-gram part's tables are `Tables::InMemory` or `Tables::OnDisk`. Qwen4's
`Config::tables` asks for them on disk (not read from the settings). The made-up Qwen4 with its tables in 11 shards (the last short)
read from disk gives the bytes of tables in memory, on the CPU and on Metal, whole and in pieces, guessing or not; on Metal, a check
kept in part and a fork go on as never checked, and steps encoded at once on two threads read their own rows. Tables on disk are
the decoder's feature `tables-on-disk`, on Unix. `Safetensors` keeps tensors of other types as raw bytes (`raw`, also on
`TensorSource`), and Qwen4's loader checks the hash's buffers against its derivation where a checkpoint keeps them. The waits are
measured at step 10. The rows have since gone behind core's [`TableRows`](../design/execution.md#step-ir): `rheon-experts-ssd`'s `DiskRows`
reads them, `Tables::FromHost` holds them, and Qwen4's loader is handed their opener in place of `Config::tables`.

### The checkpoint on one host, then two (step 10)

The open checkpoint is 113.65 GB in `bf16`: the trunk's routed experts 64.43 GB and the guessing layer's 1.61 GB, the n-gram tables
40.96 GB (on disk, step 9), everything else about 6.7 GB. An expert is 6 MiB. A host of 64 GB can't hold the experts in `bf16`; two
hosts of 64 and 48 GB can, split. Budgets come from measured allocations of the rest of the model, caches and scratch, not from these
sizes alone.

- **Reading the checkpoint.** `Safetensors` refuses a file with a tensor of a type rheon has no `DType` for, and the hash's buffers
  (`layer_multipliers`, `ngram_heads_offsets`, `ngram_heads_vocab_sizes`) are `I64`. Such tensors are kept as their bytes, type, shape
  and checked byte ranges (`raw`), in parsed and mapped files alike, not as tensors. The loader derives the hash from the settings, as
  step 4 built, and checks it against those buffers: the first time the derivation meets the authors' real numbers.
- **Experts as the authors store them.** Each layer's routed experts are two tensors, `gate_up_proj` `[256, 1024, 2048]` and `down_proj`
  `[256, 2048, 512]`, the guessing layer's too: not three named matrices per expert. One resolver says, for expert `e`, where its gate,
  up and down are (expert `e`'s slice, then the gate's or the up's half of it), for the catalog's descriptors, disk ranges and
  quantizing alike. `OnDemand`, the decoder's catalog, plan 3's pass and the serving loop are used as they are after that.
- **One host, experts read from disk.** The `bf16` experts stream as GLM-5's do: the on-demand store (`rheon-experts`) keeps as
  many as its budget holds, reads the rest from the checkpoint's own files when a route picks them (`rheon-experts-ssd`), and keeps the
  recently used. A token picks 8 of 256 experts in each of 40 layers, so a token that finds none in memory reads about 2.01 GB; the hit
  rate decides the speed, and is measured with the disk bytes. Experts and table rows share the disk.
- **One host, 4-bit experts.** The routed experts are quantized once, in MLX's affine format (4 bits, groups of 64, `bf16` scales and
  biases), by `rheon-quant-mlx`'s new quantizer: compatible with MLX's format, not claimed to give MLX's quantizer's bytes; every arm
  that is 4-bit reads the same packed experts. Everything else stays `bf16`; about 25 GB in all, every expert in memory, tables on disk.
- **Two hosts.** Plan 3's expert parallelism over the link (`rheon-transport-jaccl`): the routing rank runs everything but its peer's
  experts, the serving rank the experts the placement gives it. `bf16` in memory: the routing rank holds the dense part and as many
  experts as its budget leaves, the serving rank the rest. Also `bf16` streamed on each rank, as GLM-5's runs do; and 4-bit, with a
  stated split that gives the serving rank half of each layer's experts, so the split's cost shows. The share of picks that go to the
  peer is reported.
- **The route on the device.** `Parted` reads each layer's logits on the host, so every layer waits for it. For layers whose experts are
  all in memory on the rank, a device route with `Parted<Softmax, Best, OfScores>`'s arithmetic is added to Metal: the softmax in `f32`,
  rounded as the host rounds it, then the best by those rounded scores, ties to the lower id, then the weights divided by their sum in
  the host's order. Its ids and final weights are the host's, byte for byte, on the same logits; tests with scores that underflow,
  near ties and the order of the division say so. The executor that `load` fixes to `OnHost` is exposed to choose it; layers whose
  experts stream or are split still land, as a miss or a request needs the route on the host. A run on one host with every route on the
  host is the control that isolates what the device route saves.
- **Right.** Against the authors' code (transformers 5.26) where it fits: the checkpoint cut to its first four layers and its head, in
  `bf16` on the CPU, a short prompt, logits near and the same greedy picks. Their code joins the 41 GB table; the cut checkpoint carries
  only the rows the prompt's ids read, in a small table with its ids remapped, and the remap is checked against the full table's rows.
  rheon's whole model, `bf16` and 4-bit, greedy tokens against llama.cpp's on the same checkpoint converted to GGUF (a comparison, not
  the reference), conversion and quantization pinned; the guessing layer's acceptance alongside.
- **Speed.** As plan 24's comparison measures: decoding speed when warm over a fixed 128 tokens, prompt speed, time to the first token
  when cold, peak memory and joules a token on each host, and where experts stream, the hit rate and disk bytes a token. Arms: one host
  (`bf16` streamed, 4-bit in memory with the device route, and 4-bit with every route on the host), two hosts (`bf16` in memory, `bf16`
  streamed, 4-bit split). The same prompts and settings, three runs each, alternating; llama.cpp's at its best: the same host,
  source checkpoint and token ids, with both artifacts' identities (rheon's packed experts, the GGUF) recorded.
  Guessing ahead with the layer that guesses is reported apart. The trial of tiled products (step 8) runs here, by prompt speed.
  Versions and commands are kept with the numbers.

**As built (step 10), so far.** `rheon::ready::qwen4` (feature `ready-qwen4`) puts Qwen4 together on Metal alone, as the routing
rank or as the serving rank, from the checkpoint's own folder: experts streamed as they're picked (`Disks::open_stacked` with
`qwen4::stacks()`, which reads the gate's and the up's halves of `gate_up_proj`), tables on disk, the hash checked against the
checkpoint's buffers. 4-bit experts are written once by `qwen4-quantize` (`AffineParams::quantize`, MLX's layout:
`mlp.switch_mlp.*`, one file a layer, 18.6 GB) and read from their own folder layered over the checkpoint (`Layered`), as `Affine`
overrides for exactly those matrices; everything else stays as stored. `load.preload` loads the experts a host runs before it
starts, as many as its room holds. What it shares with GLM-5's engine is in `ready::metal`; `ready::decode` timed a run
(`ready::Timed` does now); `examples/qwen4` is the program. The second host holds a copy of the checkpoint's files.

Measured on two Apple hosts of 64 and 48 GB over Thunderbolt RDMA, the larger the routing rank; a prompt of 33 tokens (a chat turn),
greedy, 512 tokens, three runs each, arms alternating; milliseconds a token over the last 128, the prompt's seconds, the peak memory
footprint. Streamed arms start with empty stores; preloaded ones hold every expert they run before they start. Guessing is off. All
24 runs (eight arms) give one of two sequences of 512 tokens, one for `bf16` and one for 4-bit, which part at the 21st: every arm of a
precision, on one host or two, the same bytes.

| Arm | Room for experts | ms a token (last 128) | tok/s | Prompt (s) | Peak (GB) |
| ---- | ---- | ---- | ---- | ---- | ---- |
| One host, `bf16` streamed | 38 GiB (of 60) | 39.0 to 40.4 | 25.1 | 3.36 | 47.1 |
| Two hosts, `bf16` streamed | 16 + 16 GiB | 41.8 to 41.9 | 23.9 | 1.87 | 23.5 + 17.3 |
| Two hosts, `bf16` split 52/48, preloaded | 33 + 31 GiB | 28.2 to 28.4 | 35.4 | | 41.8 + 33.5 |
| One host, 4-bit, every route on the host, preloaded | 20 GiB (of 17) | 24.1 to 24.8 | 41.0 | 0.17 after preloading | 27.8 |
| Two hosts, 4-bit split half and half, preloaded | 10 + 10 GiB | 24.7 | 40.4 | | 17.1 + 10.9 |

On two hosts 47.5% (`bf16`) and 49.3% (4-bit) of the picks went to the serving rank. Without preloading, the `bf16` split still
read experts as they were first picked and took 32.7 to 32.9 ms a token over the last 128; the 4-bit arms 23.9 to 25.0 (one run
29.6). A preloaded serving rank loads its experts once it hears the placement, while the routing rank reads the prompt, so those
arms' prompt times aren't given; the long prompt below reads a token first. The other prompt times are cold (empty stores, files
past the system's cache).

A prompt of 2,266 tokens (a document to summarize), its first token read before the clock starts, then 32 new tokens; three runs
each, alternating. Both precisions again give one sequence each.

| Arm | Prompt (tok/s) | ms a token after it |
| ---- | ---- | ---- |
| One host, `bf16` streamed | 118 to 119 | 45.9 to 46.6 |
| Two hosts, `bf16` streamed | 157 | 51.2 to 51.6 |
| Two hosts, `bf16` split, preloaded | 324 to 327 | 29.3 to 29.4 |
| One host, 4-bit, preloaded | 315 to 317 | 25.3 (one run 31.0) |
| Two hosts, 4-bit split, preloaded | 329 to 330 | 26.4 to 26.6 |

The prompt is slow for every arm: 512-row products are not tiled yet (the trial of tiled products is planned here).

**Against the authors' code.** transformers 5.26 on the checkpoint cut to its first four layers and its head, in `bf16` on the CPU,
the n-gram table never joined (each row read from its shard when looked up), and rheon on Metal with the same four layers (`bf16`
streamed, tables on disk), over the 33-token prompt: the greedy pick after each prompt token is the same in all 33 places; then, each
decoding on its own, the next 10 tokens are the same, and the 11th parts where the authors' two best logits are 0.023 apart, under a
step of `bf16` there.

What it shows: one 64 GB host can't hold the `bf16` experts and streams them at 25 tokens a second; two hosts that hold them all run
at 35; 4-bit experts fit on one host, where the split buys nothing at one sequence (the exchange costs what the halved experts save).
Not built yet: llama.cpp's comparison (it needs a download and a GGUF conversion of about 20 GB), energy, and the tiled products.

### The route on the device (step 10, design)

`Parted<Softmax, Best, OfScores>` lands every layer: the host reads the logits, takes the softmax with `f32::exp`, picks and weighs.
Metal's `exp` isn't the host's, even in safe math, and a softmax's scores can be subnormal, so a device route can't be held to the
host's bytes cheaply. Instead every Metal arm finishes the route on the device, so that each arm reads the same bytes by construction.

- **A packed route.** `Packed<S, P, W>`, a route of its own type: its device step writes the logits, then finishes them into the packed
  ids and weights that `RouterParams::route` describes (`[rows, 2, top]` words), which its `land` decodes. The same settings and
  weights as `Parted`. Only where every row has `top` picks: `Best` with no eligibility mask and no bias for the choice; a model with
  either keeps `Parted`.
- **The finish op.** A backend trait for `Packed<Softmax, Best, OfScores>`. The CPU's finishes with the host's arithmetic, the very
  functions `Parted::land` runs, so the CPU's bytes don't change. Metal's is a kernel of one SIMD group a row: the largest logit, each
  `exp`, the sum, the scores, then `Best` (NaN worst, ties to the lower id), then `OfScores`. It is
  near the CPU's (the same ids where the scores aren't within rounding of a tie; weights within a few ulps), qualified apart, as any
  kernel.
- **Executors.** `DeviceRoutes` for `Packed` (its router's settings by value). Qwen4's loader takes the route and the executor:
  `OnHost` lands every layer (it reads the packed route, so the bytes are the device's); `Lists` runs, on the device, the layers whose
  experts all stay, quantized (Metal finds only those). The on-demand store names a layer's experts in `stay` when told it may
  (`OnDemand::with_stay`); the caller must give it room for every expert the host runs, since those named stay pinned: without it,
  a later request fails (`Error::Pinned`). Preloading fills it. A run reports how often a decoding step lands (`Engine::landings`).
- **Tests.** Metal against the CPU on the same logits: random rows, rows spread past 88 (scores that are subnormal or zero), exact
  ties, NaN and infinite logits. On Metal, one model's tokens the same with every layer landing and with resident layers on the
  device; on the CPU, with experts split over emulated ranks. The CPU's `Packed` gives `Parted`'s bytes.
- **Measured.** One host, 4-bit, preloaded: `Packed` with every layer landing against `Packed` with resident layers on the device
  (the resident path's gain, which also changes how experts run); and against the same resident executor with a host read and wait
  forced at each layer, which isolates landing's cost. `Parted` stays the control for what a route on the host costs.

**As built.** As above; the forced-wait control isn't built. Tests: Metal's finish against the CPU's (random rows, scores that
underflow, a picked subnormal score, exact ties, NaN, `+∞`, all `-∞` but the picks, 35 experts and 33 picks, one pick never divided;
sizes that no route has fail on both); the CPU's `Packed` gives `Parted`'s bytes; a made-up Qwen4 with 4-bit experts on Metal plans 4
route landings a decoding step with every layer landing and none with its layers on the device, the same bytes whole and in pieces;
the same model split over 2 and 3 emulated ranks on the CPU gives one rank's tokens.

On the real checkpoint (as above, 512 tokens, three runs each, alternating; every Metal arm now finishes its route on the device):

| Arm | ms a token (last 128) | tok/s | Landings a decoding step |
| ---- | ---- | ---- | ---- |
| One host, `bf16` streamed | 37.3 to 40.0 | 26.1 | 42 |
| Two hosts, `bf16` split, preloaded | 28.3 to 28.6 | 35.1 | |
| One host, 4-bit, preloaded, every layer landing | 24.1 to 24.6 | 41.0 | 42 |
| One host, 4-bit, preloaded, layers on the device | 17.3 | 57.8 | 2 (the table rows) |
| Two hosts, 4-bit split half and half, preloaded | 24.9 to 25.0 | 40.0 | |

Two sequences of 512 tokens again, one a precision: landing or not, one host or two, the same. Against `Parted` (above), landing the
packed route costs no more (one host `bf16` 37.3 to 40.0 against 39.0 to 40.4; 4-bit 24.1 to 24.6 against 24.1 to 24.8), and its
tokens part from `Parted`'s (at the 104th token for `bf16`, the 219th for 4-bit), as Metal's `exp` and its order of the softmax's sum
aren't the host's. `bf16` experts don't take the device path. The gain is the whole resident path's, landing's alone isn't isolated.

**The layer that guesses, on the real model.** Milliseconds a token over the last 128 of 512 tokens. One host, 4-bit, its layers on the
device, guessing (`model.guessing`): 14.2 to 14.4 ms a token (70 tok/s, against 17.3 without), three runs, 237 of 274 guesses right
(86%), the same 512 tokens as without guessing. Two hosts, `bf16` split and preloaded, guessing: 22.1 ms a token (28.3 to 28.6
without), 239 of 271 right, the same tokens. Guessing adds the host's decision of what a step keeps to each step's landings, and the
guessing layer's route where it lands: three a step instead of two for the one-host 4-bit arm, whose guessing layer runs on the device
(`Engine::landings`).

### The arch crate, as designed (step 4)

From transformers 5.26: `qwen4_moe` and `qwen4_exp` have one text model (the conversion maps `qwen4_moe_text` to `qwen4_exp_text`);
`qwen4` has a dense MLP in place of the experts, and no n-gram layers. Against Qwen3.5 their delta layers differ only in the output
gate's activation (`output_gate_type`, else `hidden_act`), and their router only in `norm_topk_prob`.

- **`rheon-arch-qwen4`**: settings from `config.json` (alone or under `text_config`; `model_type` of the three); `layer_types` with
  `full_attention` read as indexed attention, as the authors read it. Two models, which share their loading: `Qwen4Moe` (routed
  experts and a shared one scaled by its gate, `Scaled<Gated>`) and `Qwen4Dense` (`Gated`). Both: `Either<GatedDelta, Attention<
  GatedGrouped, Indexed, Softmax, RmsHeads, PartialRotary>>`, `NGrams` before the layers the settings list, `GatedStreams`,
  `Table<Copied>`. A layer is `[Tokens], Mixer, Experts or Feed`; the state of an n-gram part is its own.
- **What Qwen3.5 reads the same way** (the delta layer, gated attention, the shared expert, the router, the experts' catalog and
  stacks, where the text model's tensors are) moves out of `rheon-arch-qwen35`'s private functions into ones it exports, which Qwen4
  calls; attention's reading weights become an argument.
- **The delta layer's output gate** becomes `GatedDeltaParams::gate` (`Silu` or `Sigmoid`), in `rheon-layers-ssm` and the CPU; Qwen3.5
  sets `Silu`, so its bytes don't change.
- **The hash** is derived as the authors derive it, in the arch crate: multipliers from `splitmix64` of the seed and the layer's place
  among n-gram layers; table sizes the primes from `ngram_vocab_size_base` on (the first at least it), numbered over all n-gram layers'
  tables; offsets from zero in each layer; each layer's matrix padded to a multiple of `make_ngram_vocab_size_divisible_by` rows.
- **The tables** are one tensor, or shards (`ngram_embedding.shard_{i}.weight`) joined by rows in the order of `i`, as many as there
  are: `Loader` gains `joined`. Reading them from disk (step 9) gathers rows and joins nothing. Multi-token-prediction tensors are left
  for step 5.
- **Norms as the authors store them**: `w`, applied as `1 + w` in `f32` by the RMS norms (streams', heads', the index's and the
  n-grams'), and as it is by the delta layer's output norm. With no activation type in the settings, the embedding's.
- **Defaults of each type**: settings left out take their own type's defaults (`indexer_n_heads` differs between them).
- **The last row**: a prompt chunk that scores only its last rows picks each sequence's from the streams, before the last mix, so the
  mix runs on one row a sequence; this holds for every residual kind.

Tests: settings of each type (the checkpoint's `config.json` among them), with settings left out, and refusals; the hash against the
authors' buffers for two n-gram layers, of a prime base; shards joined as the whole, across `shard_9` and `shard_10` and with a short
last one; a delta layer's gate on a negative `z`; a router whose picks aren't divided by their sum; a made-up model of `qwen4_moe` (read also as `qwen4_exp`) and of `qwen4`, of 3 delta layers and 1 of indexed attention,
an n-gram layer, 4 streams, past the index's budget, tables in shards, norms' weights stored far from one: against the authors' code,
every layer within a stated tolerance and the same greedy picks; a prompt in pieces with an uneven cut, decoding, a check kept in part
and a branch, the bytes of the whole; the last row's scores as those of every row.

As built (step 4): `rheon-arch-qwen4/tests/model.rs`, of `fixtures/generate.py`: each first part of the layers against the authors', the
first bit for bit, then within `layers / 256` of a logit (measured: with experts 0, 0.0059, 0.0078, 0.0072; dense 0, 0, 0, 0.0039), the
same greedy picks; in pieces, decoding, checks kept in part, a branch and the last row alone (picked before or after the last mix),
the bytes of the whole; picks not divided by their sum bit for bit; tables in 11 shards, the last short, joined as the whole. The hash is the
authors' for both n-gram layers. The authors' n-gram layers keep their hash as buffers of `i64`, which `Safetensors` refuses; the
fixture saves parameters alone. Before reading the checkpoint (step 10), check whether its files hold those buffers.

## Crates

| Crate | What changes |
| ---- | ---- |
| `rheon-layers-residual`, backends | `GatedStreams`; a kind's own final weights in `merge` |
| `rheon-decoder` | A part that updates the streams from tokens and a state; an optional part that guesses |
| `rheon-layers-attn`, backends | Qwen4's index; attention over given rows; later, what both indexes share |
| `rheon-mixers` | Grouped-key attention with an index; its pooled keys as a state of their own |
| `rheon-layers-ssm` | The delta layer's output gate as a choice; a short convolution, dilated (`ShortConv`) |
| `rheon-experts`, `rheon-experts-ssd` | Stores of table rows: wide keys, gathers, shards |
| `rheon-layers-embed` (new) | N-gram ids and the gate of a value per stream |
| `rheon-arch-qwen4` (new) | Settings, tensor names, layout; `qwen4_moe`, `qwen4` and `qwen4_exp` |

## Order

| | What | Shows |
| ---- | ---- | ---- |
| 1 | `GatedStreams` on the CPU | Equal to the authors' code |
| 2 | Qwen4's index and attention over given rows on the CPU | Equal to the authors' code; pieces, decoding, branches, past the budget |
| 3 | N-gram embeddings on the CPU, tables in memory | Equal to the authors' code across end tokens and cuts |
| 4 | A made-up Qwen4 of each type | As plan 24's step 2 |
| 5 | The layer that guesses, on the CPU, off by default | Its guesses as the fixture's; the model's tokens unchanged with it on or off |
| 6 | What both indexes share, with GLM-5 on it | GLM-5's bytes unchanged |
| 7 | Beside 4: the hyper-connections' mix and the index's scan on Metal, measured alone; table rows read from shards, measured | Where the time goes |
| 8 | Metal, after plan 24's | Near the CPU; on Metal, its invariances byte for byte |
| 9 | Tables read from disk, ahead of need | The same bytes; the reads hidden or not, measured |
| 10 | Qwen4-35B-A3B on one host, then two | Greedy tokens against the authors' code where it fits; guesses against llama.cpp's |

## Not in this plan

Images; Qwen4-Max (no weights); the comparison with MLX until mlx-lm runs Qwen4.
