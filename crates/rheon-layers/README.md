# rheon-layers

The op families' contracts: the traits a backend implements for each kind of operation, their default compositions, and the
weight, state and shape descriptions they take, a module a family. Use it to name what a model needs from a backend, or to write a
backend.

## Where it fits

Between models and backends. Every backend implements these traits for its own type, with `Backend` as their supertrait; a model's
impl names the families it needs as bounds, so a backend that lacks one is a compile error. Composite families have defaults built
from primitive ones (`MoeBlock` is `MoeExperts` then `MoeCombine`), which a backend may override with a fused kernel. It depends
on `rheon-core` and `rheon-sample` (for choosing tokens), holds no kernels and names no model. The facade re-exports it as
`rheon::layers`. [Crates](../../docs/design/crates.md#layer-families) lists every family.

| Module | Families of |
| ---- | ---- |
| `base` | Matrices (`Linear<Q>` and its kin), embeddings, norms, elementwise steps, choosing tokens, LoRA terms, backward steps |
| `embed` | Embeddings beside a token's own: hashed n-gram ids, gates per stream |
| `attn` | Attention as steps (`Attend<S>`, `AttendPicked`), rotations, latent attention (MLA), and the pieces of indexes |
| `ssm` | Recurrent layers: delta attention, gated delta attention, a short convolution |
| `ffn` | Dense feed-forward layers (SwiGLU) |
| `moe` | Mixtures of experts: routers and ways to route (`Routes<B>`), experts, combines, what runs them (`RunsExperts`) |
| `residual` | How a sublayer joins the streams: `Plain`, `HyperConnections`, `GatedStreams` |

## How it is used

As a model's bounds, and through a family's methods on a batch:

```rust,ignore
// rheon-arch-llama/src/model.rs: what Llama asks of a backend.
pub fn load<B, Q>(backend: Arc<B>, config: Config, format: &Q, source: &impl TensorSource) -> Result<Llama<B, Q>>
where
    B: Attend<All> + Rotate + BiasedLinear<Q> + CopyRows + Embedding<Q> + FeedForward<Q>,
    Q: QuantFormat,
{ … }

// rheon-backend-cpu/tests/layers.rs: a product, recorded into a batch.
Linear::<Dense>::matmul(b, batch, t, WeightArithmetic::Stored, &m, &x, &mut out)?;
```

## State

- **Built:** the families that GLM-5, Llama, Qwen3.5, Qwen4 and DeepSeek-V4.1 need, and backward families for training. Which
  backend has which is in each backend's readme.
- **Tested** through the backends that implement it: each family's arithmetic against the model authors' public code, on the CPU,
  and each GPU backend against the CPU. Its own tests (`tests/blocks.rs`, doctests) cover shared helpers and compile-fail checks
  of invalid combinations.
- **Open:** families that new model families bring, such as a selective scan or cross attention
  ([ready-made parts](../../docs/design/ready-made.md#reading-the-past)).

## To know

- **Contracts are in [the crate's documentation](src/lib.rs).** Each family says where it rounds to the activation type `T`
  (`bf16` or `f32`) and the order of its sums; everything else is `f32`. Where *Replay* and *Native* differ, it says so
  ([numbers](../../docs/design/numbers.md)).
- **Exact markers** (`ExactLinear`, `ExactMoe`, `ExactResidual`, …) claim that a backend's family is deterministic and doesn't
  depend on the rows beside a row. A backend claims them only once tests show it, and a model's crate implements `ExactOn<B>`
  where its parts have them.
- **Layouts are a backend's to read.** A backend declares which layouts a product reads as stored (`Reads<L>`); `checked` keeps
  that decision with the matrix, and other layouts are decoded to their plain form first, or refused.
- Every family is always compiled; formats are the backends' features. Its one feature, `testing`, adds `CaptureLatent`: latent
  attention that keeps what it computes on its way, for tests that compare its parts.
