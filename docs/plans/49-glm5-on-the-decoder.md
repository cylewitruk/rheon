# GLM-5 on the decoder

GLM-5 is a `Decoder`: its crate is a `Model` of its own mixers (delta attention and latent attention with its index, each one op),
the decoder's feed, hyper-connections, ends and `ConcatJoin`, and its loading. What is left is to try its sparse attention by parts.

## Steps

| | What | Done when |
| ---- | ---- | ---- |
| 4 | [Its sparse attention by parts](#4-its-sparse-attention-by-parts) | Each part's result against the whole op's, in Native, equal or its cause recorded |
| 5 | [Latent keys](#5-latent-keys), a sketch | Designed only if step 4 keeps the parts |

### 4. Its sparse attention by parts

In Native, against the whole op, each part's result and the whole:

| Part | Shared piece | What differs |
| ---- | ---- | ---- |
| Index keys | None: the LayerNorm with a bias is private to each backend | A norm with a bias in `rheon-layers` |
| Pooled keys | `PoolGated` (keys of the activations' type, offsets, from negative) | Metal's order of adding the gate's product |
| Block scores | `IndexScores` | `dim^-1/2` inside the `relu` and `heads^-1/2` on the weight, against one scale: rounds otherwise, and may pick otherwise at ties |
| Best blocks | `PickBest`, `ExpandBlocks` | The same set, in places' order where the op keeps scores' order; `ExpandBlocks` doesn't rank when every block fits |
| Reading | `AttendPicked` over the latents, one key head | Picks' order, and where the query is scaled and in what sums are kept, on each backend |
| Maps | The key map (transposed, per head), `GroupedLinear` for values, `Linear` out | None known |

- **Compared** at `k − 1`, `k`, `k + 1` and `k + block` rows (the last to drop a finished block), with a block completed over two
  steps: the caches, the scores, the picked sets and their order, and the outputs.
- **Another score and another selection** are tested against results of their own, worked independently; the whole op has none.
- **Kept** if the parts give the whole op's bytes and its speed on Metal, decode and prompts apart. Else the differences and their
  causes are recorded, and the whole op stays, as it does for Replay.

### 5. Latent keys

A sketch until step 4 keeps the parts. A `Keys` choice would carry one latent row a place for every head, each head's query into
latent space and its output out (step 4's maps). GLM-5's index needs a reading of its own: `Keys::Carried` is opaque to
`Reading::read`, and `Indexed` projects its query from `x`, averages keys, rotates and scores without weights. Positions wait for the
first model that has them.

## Not in this plan

Other families' latent attention; GLM-5's indexes beyond its own (another layer's picks, [plan 15](15-composable-models.md#order));
CUDA's device tests ([#170](https://github.com/cylewitruk/rheon/issues/170)).
