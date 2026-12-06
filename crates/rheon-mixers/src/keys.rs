use std::num::NonZeroUsize;

use rheon_core::{
    Backend, CacheRows, Error, QuantFormat, Result, TensorDesc, WeightArithmetic, ir::Effect,
};
use rheon_layers_attn::{AttendParams, KeyedRows, Span};
use rheon_layers_base::{BiasedLinear, Binary, CopyRows, Elementwise, Product, Unary};
use rheon_states::{Access, Held, RowTensor, Rows, RowsParams, State};

use crate::Which;

/// What [`Keys`] work with.
pub struct KeysCx<'a, B: Backend> {
    /// The backend.
    pub backend: &'a B,
    /// Sizes of heads.
    pub params: &'a AttendParams,
    /// Width of a row of activations.
    pub hidden: usize,
    /// Rows of the step, of all sequences.
    pub rows: usize,
    /// Each sequence's rows, at the places they are turned at.
    pub spans: &'a [Span],
    /// Places that a row is turned past its own ([`AttentionParams::shift`](crate::AttentionParams::shift)).
    pub shift: usize,
}

impl<B: Backend> KeysCx<'_, B> {
    /// Room for the rows of the step, `width` values wide.
    pub fn alloc(&self, width: usize) -> Result<B::Buffer> {
        let desc = TensorDesc::new(self.params.dtype, [self.rows, width]);
        self.backend.alloc(&desc)
    }
}

/// How queries, keys and values are made, in which order they are normed and rotated, and what is kept of them.
pub trait Keys<B: Backend, Q: QuantFormat>: 'static {
    /// What is kept.
    type State: State<B>;
    /// What a layer keeps.
    type Weights: Send + Sync;
    /// What [`make`](Self::make) gives [`output`](Self::output) besides the queries, for one call.
    type Carried;

    /// Whether a layer fits a state with settings `state`, of which it reads `window` rows at most; all, if there is none.
    fn check(
        params: &AttendParams,
        weights: &Self::Weights,
        state: &<Self::State as State<B>>::Params,
        window: Option<NonZeroUsize>,
        effect: Effect,
    ) -> Result<()>;

    /// The queries of the rows of `x`, and what the output needs of them. A layer that writes `states` also makes their keys and
    /// values. `norm` and `rotate` are the attention's own, given which heads or how many.
    fn make(
        cx: &KeysCx<'_, B>,
        batch: &mut B::Batch,
        weights: &Self::Weights,
        x: &B::Buffer,
        states: &mut [Held<'_, B, Self::State>],
        norm: impl Fn(&mut B::Batch, Which, B::Buffer) -> Result<B::Buffer>,
        rotate: impl Fn(&mut B::Batch, usize, B::Buffer) -> Result<B::Buffer>,
    ) -> Result<(B::Buffer, Self::Carried)>;

    /// What each sequence reads.
    fn keyed<'a>(states: &'a [Held<'_, B, Self::State>]) -> Result<Vec<KeyedRows<'a, B>>>;

    /// Encodes the layer's output, of what the heads read.
    fn output(
        cx: &KeysCx<'_, B>,
        batch: &mut B::Batch,
        weights: &Self::Weights,
        carried: Self::Carried,
        read: &B::Buffer,
        out: &mut B::Buffer,
    ) -> Result<()>;
}

/// Keys and values of heads, which query heads may share in groups. They are normed, then queries and keys are rotated.
#[derive(Clone, Copy, Debug)]
pub struct Grouped;

impl Grouped {
    /// What is kept for attention of sizes `p`, if what reads most reads `window` rows; all, if there is none.
    pub fn state(p: &AttendParams, window: Option<NonZeroUsize>) -> Result<RowsParams> {
        let widths = p.widths()?;
        let tensor = |width| RowTensor {
            dtype: p.dtype,
            width,
        };
        Ok(RowsParams {
            tensors: vec![tensor(widths.keys), tensor(widths.values)],
            window,
        })
    }
}

fn no_keys() -> Error {
    Error::InvalidConfig("a layer that writes keys has none".into())
}

/// Weights of [`Grouped`].
#[derive(Debug)]
pub struct GroupedWeights<M, B: Backend> {
    /// Queries, `[heads · key, hidden]`.
    pub queries: Product<M, B>,
    /// Keys, `[key heads · key, hidden]`, and values, `[key heads · value, hidden]`. A layer that only reads has none.
    pub keyed: Option<[Product<M, B>; 2]>,
    /// The output, `[hidden, heads · value]`.
    pub output: Product<M, B>,
}

impl<B, Q> Keys<B, Q> for Grouped
where
    B: BiasedLinear<Q> + CopyRows,
    Q: QuantFormat,
{
    type State = Rows;
    type Weights = GroupedWeights<B::Matrix, B>;
    type Carried = ();

    fn check(
        p: &AttendParams,
        weights: &Self::Weights,
        state: &RowsParams,
        window: Option<NonZeroUsize>,
        effect: Effect,
    ) -> Result<()> {
        let own = Self::state(p, window)?;
        if state.tensors != own.tensors {
            return Err(Error::InvalidConfig(format!(
                "a layer with {:?} and a state with {:?}",
                own.tensors, state.tensors
            )));
        }
        let kept = state.window;
        if kept.is_some_and(|kept| window.is_none_or(|reads| reads > kept)) {
            return Err(Error::InvalidConfig(format!(
                "a layer that reads {window:?} rows of {kept:?}"
            )));
        }
        if effect == Effect::Writes && weights.keyed.is_none() {
            return Err(no_keys());
        }
        Ok(())
    }

    fn make(
        cx: &KeysCx<'_, B>,
        batch: &mut B::Batch,
        weights: &Self::Weights,
        x: &B::Buffer,
        states: &mut [Held<'_, B, Rows>],
        norm: impl Fn(&mut B::Batch, Which, B::Buffer) -> Result<B::Buffer>,
        rotate: impl Fn(&mut B::Batch, usize, B::Buffer) -> Result<B::Buffer>,
    ) -> Result<(B::Buffer, ())> {
        let (b, p) = (cx.backend, cx.params);
        let made = |batch: &mut B::Batch, product: &Product<B::Matrix, B>, width, which| {
            let mut heads = cx.alloc(width)?;
            product.encode::<Q>(b, batch, p.dtype, WeightArithmetic::Stored, x, &mut heads)?;
            norm(batch, which, heads)
        };
        let queries = made(batch, &weights.queries, p.heads * p.key, Which::Queries)?;
        let queries = rotate(batch, p.heads, queries)?;
        let writes = states.iter().any(|s| matches!(s.step, Access::Write(_)));
        if !writes {
            return Ok((queries, ()));
        }
        let [keys, values] = weights.keyed.as_ref().ok_or_else(no_keys)?;
        let keys = made(batch, keys, p.key_heads * p.key, Which::Keys)?;
        let keys = rotate(batch, p.key_heads, keys)?;
        let values = made(batch, values, p.key_heads * p.value, Which::Values)?;
        let mut start = 0;
        for held in states {
            let rows = held.at.rows;
            let sizes = held.params.tensors.clone();
            let next = held.write(b, batch)?;
            for ((made, next), tensor) in [&keys, &values].into_iter().zip(next).zip(sizes) {
                let own = CacheRows {
                    buffer: made,
                    start,
                    rows,
                };
                let width = tensor.width * tensor.dtype.size_bytes();
                b.copy_rows(batch, width, &[own], next)?;
            }
            start += rows;
        }
        Ok((queries, ()))
    }

    fn keyed<'a>(states: &'a [Held<'_, B, Rows>]) -> Result<Vec<KeyedRows<'a, B>>> {
        states
            .iter()
            .map(|held| {
                Ok(KeyedRows {
                    start: held.at.start,
                    rows: held.at.rows,
                    first: held.first(),
                    keys: held.rows(0)?,
                    values: held.rows(1)?,
                })
            })
            .collect()
    }

    fn output(
        cx: &KeysCx<'_, B>,
        batch: &mut B::Batch,
        weights: &Self::Weights,
        (): (),
        read: &B::Buffer,
        out: &mut B::Buffer,
    ) -> Result<()> {
        weights.output.encode::<Q>(
            cx.backend,
            batch,
            cx.params.dtype,
            WeightArithmetic::Stored,
            read,
            out,
        )
    }
}

/// [`Grouped`], whose heads' reads are gated before the output: `T(read · T(sigmoid(gate)))`, where the gate is a projection of the
/// row, as wide as the heads' values. Qwen3.5's.
#[derive(Clone, Copy, Debug)]
pub struct GatedGrouped;

/// Weights of [`GatedGrouped`].
#[derive(Debug)]
pub struct GatedGroupedWeights<M, B: Backend> {
    /// As [`Grouped`]'s.
    pub grouped: GroupedWeights<M, B>,
    /// Gates, `[heads · value, hidden]`.
    pub gates: Product<M, B>,
}

impl<B, Q> Keys<B, Q> for GatedGrouped
where
    B: BiasedLinear<Q> + CopyRows + Elementwise,
    Q: QuantFormat,
{
    type State = Rows;
    type Weights = GatedGroupedWeights<B::Matrix, B>;
    /// The gates of the step's rows.
    type Carried = B::Buffer;

    fn check(
        p: &AttendParams,
        weights: &Self::Weights,
        state: &RowsParams,
        window: Option<NonZeroUsize>,
        effect: Effect,
    ) -> Result<()> {
        <Grouped as Keys<B, Q>>::check(p, &weights.grouped, state, window, effect)
    }

    fn make(
        cx: &KeysCx<'_, B>,
        batch: &mut B::Batch,
        weights: &Self::Weights,
        x: &B::Buffer,
        states: &mut [Held<'_, B, Rows>],
        norm: impl Fn(&mut B::Batch, Which, B::Buffer) -> Result<B::Buffer>,
        rotate: impl Fn(&mut B::Batch, usize, B::Buffer) -> Result<B::Buffer>,
    ) -> Result<(B::Buffer, B::Buffer)> {
        let (b, p) = (cx.backend, cx.params);
        let mut gates = cx.alloc(p.heads * p.value)?;
        let stored = WeightArithmetic::Stored;
        (weights.gates).encode::<Q>(b, batch, p.dtype, stored, x, &mut gates)?;
        let (queries, ()) =
            <Grouped as Keys<B, Q>>::make(cx, batch, &weights.grouped, x, states, norm, rotate)?;
        Ok((queries, gates))
    }

    fn keyed<'a>(states: &'a [Held<'_, B, Rows>]) -> Result<Vec<KeyedRows<'a, B>>> {
        <Grouped as Keys<B, Q>>::keyed(states)
    }

    fn output(
        cx: &KeysCx<'_, B>,
        batch: &mut B::Batch,
        weights: &Self::Weights,
        gates: B::Buffer,
        read: &B::Buffer,
        out: &mut B::Buffer,
    ) -> Result<()> {
        let (b, t) = (cx.backend, cx.params.dtype);
        let width = cx.params.heads * cx.params.value;
        let (mut open, mut scaled) = (cx.alloc(width)?, cx.alloc(width)?);
        b.unary(batch, t, Unary::Sigmoid, &gates, &mut open)?;
        b.binary(batch, t, Binary::Multiply, read, &open, &mut scaled)?;
        <Grouped as Keys<B, Q>>::output(cx, batch, &weights.grouped, (), &scaled, out)
    }
}
