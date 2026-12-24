use std::{cell::RefCell, num::NonZeroUsize};

use rheon_core::{
    Backend, CacheRows, Error, QuantFormat, Result, TensorDesc, WeightArithmetic, ir::Effect,
};
use rheon_layers::{
    attn::{AttendParams, KeyedRows, Span},
    base::{
        BiasedLinear, Binary, CopyRows, Elementwise, Keep, Member, Product, SlotVisit, Term,
        TermSlot, Unary, borrow_slot, encode_group, slot_use,
    },
};
use rheon_states::{Access, Held, RowTensor, Rows, RowsParams, State};

use crate::Which;

/// Key and value weights, terms and cache requirements.
#[derive(Debug, thiserror::Error)]
pub enum KeysError {
    /// A writer has no keys.
    #[error("a layer that writes keys has none")]
    Missing,
    /// A term refers to absent key or value weights.
    #[error("terms of keys or values for a layer that makes none")]
    Terms,
    /// The cache tensors differ from the projections.
    #[error("a layer with {expected:?} and a state with {actual:?}")]
    Tensors {
        /// Required value.
        expected: Vec<RowTensor>,
        /// Observed value.
        actual: Vec<RowTensor>,
    },
    /// The read window exceeds the retained rows.
    #[error("a layer that reads {window:?} rows of {kept:?}")]
    Window {
        /// Requested window.
        window: Option<NonZeroUsize>,
        /// Retained window, if bounded.
        kept: Option<NonZeroUsize>,
    },
}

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
    /// Where a forward keeps what its terms keep for their backward, each under `keys.` and its slot's name, where it wants it.
    pub keep: Option<&'a RefCell<Keep<B>>>,
    /// What the forward kept, for a backward.
    pub kept: Option<&'a Keep<B>>,
}

impl<B: Backend> KeysCx<'_, B> {
    /// Each sequence's rows of `held`, at the places they are turned at, `shift` past their own.
    pub fn spans<S: State<B>>(held: &[Held<'_, B, S>], shift: usize) -> Vec<Span> {
        held.iter()
            .map(|held| Span {
                start: held.at.start + shift,
                rows: held.at.rows,
            })
            .collect()
    }

    /// Values of a row of heads `which`.
    pub const fn width(&self, which: Which) -> usize {
        let p = self.params;
        match which {
            Which::Queries => p.heads * p.key,
            Which::Keys => p.key_heads * p.key,
            Which::Values => p.key_heads * p.value,
        }
    }

    /// The name in its part of the keys' slot `name`, as [`Keep`] names it.
    fn kept_name(name: &str) -> String {
        format!("keys.{name}")
    }

    /// Keeps `kept` where the forward keeps, all or none.
    pub fn keep_all(&self, kept: Vec<(String, B::Buffer)>) -> Result<()> {
        match self.keep {
            Some(keep) if !kept.is_empty() => keep.borrow_mut().keep_all(kept),
            _ => Ok(()),
        }
    }

    /// What the forward kept of the keys' slot `name`.
    pub fn kept(&self, name: &str) -> Option<&B::Buffer> {
        self.kept.and_then(|kept| kept.get(&Self::kept_name(name)))
    }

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
    /// Each of its products' term, if it has one, of records `R`; none by default.
    type Terms<R: Send + Sync>: Default + Send + Sync;

    /// `terms`, their records borrowed.
    fn borrow<R: Send + Sync>(terms: &Self::Terms<R>) -> Self::Terms<&R>;

    /// Fails unless each of `terms` fits a product that a layer of `weights` runs, using its state as `effect` says.
    fn check_terms<T: Term<B>>(
        backend: &B,
        weights: &Self::Weights,
        terms: &Self::Terms<T::Record>,
        effect: Effect,
    ) -> Result<()>;

    /// Whether a layer fits a state with settings `state`, of which it reads `window` rows at most; all, if there is none.
    fn check(
        params: &AttendParams,
        weights: &Self::Weights,
        state: &<Self::State as State<B>>::Params,
        window: Option<NonZeroUsize>,
        effect: Effect,
    ) -> Result<()>;

    /// The queries of the rows of `x`, and what the output needs of them, of a layer of weights and terms `layer`. A layer that
    /// writes `states` also makes their keys and values. `norm` and `rotate` are the attention's own, given which heads or how many.
    fn make<T: Term<B>>(
        cx: &KeysCx<'_, B>,
        batch: &mut B::Batch,
        layer: (&Self::Weights, &Self::Terms<&T::Record>),
        x: &B::Buffer,
        states: &mut [Held<'_, B, Self::State>],
        norm: impl Fn(&mut B::Batch, Which, B::Buffer) -> Result<B::Buffer>,
        rotate: impl Fn(&mut B::Batch, usize, B::Buffer) -> Result<B::Buffer>,
    ) -> Result<(B::Buffer, Self::Carried)>;

    /// What each sequence reads.
    fn keyed<'a>(states: &'a [Held<'_, B, Self::State>]) -> Result<Vec<KeyedRows<'a, B>>>;

    /// Encodes the output of a layer of weights and terms `layer`, of what the heads read.
    fn output<T: Term<B>>(
        cx: &KeysCx<'_, B>,
        batch: &mut B::Batch,
        layer: (&Self::Weights, &Self::Terms<&T::Record>),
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

pub fn no_keys() -> Error {
    Error::request(KeysError::Missing)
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

/// Something for each of [`Grouped`]'s products, such as its term.
#[derive(Clone, Copy, Debug, Default)]
pub struct GroupedTerms<S> {
    /// Of the queries.
    pub queries: S,
    /// Of the keys.
    pub keys: S,
    /// Of the values.
    pub values: S,
    /// Of the output.
    pub output: S,
}

impl<R> GroupedTerms<TermSlot<R>> {
    fn borrowed(&self) -> GroupedTerms<TermSlot<&R>> {
        GroupedTerms {
            queries: borrow_slot(&self.queries),
            keys: borrow_slot(&self.keys),
            values: borrow_slot(&self.values),
            output: borrow_slot(&self.output),
        }
    }
}

impl<B, Q> Keys<B, Q> for Grouped
where
    B: BiasedLinear<Q> + CopyRows,
    Q: QuantFormat,
{
    type State = Rows;
    type Weights = GroupedWeights<B::Matrix, B>;
    type Carried = ();
    type Terms<R: Send + Sync> = GroupedTerms<TermSlot<R>>;

    fn borrow<R: Send + Sync>(terms: &Self::Terms<R>) -> Self::Terms<&R> {
        terms.borrowed()
    }

    /// A layer that doesn't write its state makes no keys or values, and takes no terms of theirs.
    fn check_terms<T: Term<B>>(
        backend: &B,
        weights: &Self::Weights,
        terms: &Self::Terms<T::Record>,
        effect: Effect,
    ) -> Result<()> {
        weights
            .queries
            .check_slot::<Q, T>(backend, &terms.queries)?;
        weights.output.check_slot::<Q, T>(backend, &terms.output)?;
        match &weights.keyed {
            Some([keys, values]) if effect == Effect::Writes => {
                keys.check_slot::<Q, T>(backend, &terms.keys)?;
                values.check_slot::<Q, T>(backend, &terms.values)
            }
            _ if terms.keys.is_none() && terms.values.is_none() => Ok(()),
            _ => Err(Error::request(KeysError::Terms)),
        }
    }

    fn check(
        p: &AttendParams,
        weights: &Self::Weights,
        state: &RowsParams,
        window: Option<NonZeroUsize>,
        effect: Effect,
    ) -> Result<()> {
        let own = Self::state(p, window)?;
        if state.tensors != own.tensors {
            return Err(Error::request(KeysError::Tensors {
                expected: own.tensors,
                actual: state.tensors.clone(),
            }));
        }
        let kept = state.window;
        if kept.is_some_and(|kept| window.is_none_or(|reads| reads > kept)) {
            return Err(Error::request(KeysError::Window { window, kept }));
        }
        if effect == Effect::Writes && weights.keyed.is_none() {
            return Err(no_keys());
        }
        Ok(())
    }

    fn make<T: Term<B>>(
        cx: &KeysCx<'_, B>,
        batch: &mut B::Batch,
        (weights, terms): (&Self::Weights, &Self::Terms<&T::Record>),
        x: &B::Buffer,
        states: &mut [Held<'_, B, Rows>],
        norm: impl Fn(&mut B::Batch, Which, B::Buffer) -> Result<B::Buffer>,
        rotate: impl Fn(&mut B::Batch, usize, B::Buffer) -> Result<B::Buffer>,
    ) -> Result<(B::Buffer, ())> {
        let (b, p) = (cx.backend, cx.params);
        let stored = (p.dtype, WeightArithmetic::Stored);
        let writes = states.iter().any(|s| matches!(s.step, Access::Write(_)));
        let keyed = if writes {
            Some(weights.keyed.as_ref().ok_or_else(no_keys)?)
        } else {
            None
        };
        // Its products, in the order it runs them: the queries, then the keys and values where it writes them.
        let mut products = vec![(&weights.queries, terms.queries, Which::Queries)];
        if let Some([keys, values]) = keyed {
            products.push((keys, terms.keys, Which::Keys));
            products.push((values, terms.values, Which::Values));
        }
        let mut outs = (products.iter())
            .map(|&(.., which)| cx.alloc(cx.width(which)))
            .collect::<Result<Vec<_>>>()?;
        let mut members: Vec<Member<'_, B, T::Record>> = (products.iter())
            .zip(outs.iter_mut())
            .map(|(&(product, slot, which), out)| Member {
                name: KeysCx::<B>::kept_name(which.slot()),
                usage: slot_use::<B, Q, _>(b, stored, &product.matrix, &slot),
                slot,
                biased: product.bias.is_some(),
                out,
            })
            .collect();
        let keep = cx.keep.map(RefCell::borrow);
        let kept = encode_group::<B, T>(
            b,
            batch,
            x,
            &mut members,
            keep.as_deref(),
            |batch, i, out| {
                let (product, slot, _) = products[i];
                product.encode_slot::<Q, T>(b, batch, stored, slot, x, out)
            },
            |batch, i, out| {
                let (product, ..) = products[i];
                product.encode_slot::<Q, T>(b, batch, stored, None, x, out)
            },
        )?;
        drop(keep);
        let mut made = Vec::with_capacity(outs.len());
        for (&(.., which), heads) in products.iter().zip(outs) {
            made.push(norm(batch, which, heads)?);
        }
        let mut made = made.into_iter();
        let queries = made.next().ok_or_else(no_keys)?;
        let queries = rotate(batch, p.heads, queries)?;
        let (Some(keys), Some(values)) = (made.next(), made.next()) else {
            cx.keep_all(kept)?;
            return Ok((queries, ()));
        };
        let keys = rotate(batch, p.key_heads, keys)?;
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
        // Kept only once all of it is encoded.
        cx.keep_all(kept)?;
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

    fn output<T: Term<B>>(
        cx: &KeysCx<'_, B>,
        batch: &mut B::Batch,
        (weights, terms): (&Self::Weights, &Self::Terms<&T::Record>),
        (): (),
        read: &B::Buffer,
        out: &mut B::Buffer,
    ) -> Result<()> {
        let stored = (cx.params.dtype, WeightArithmetic::Stored);
        (weights.output).encode_slot::<Q, T>(cx.backend, batch, stored, terms.output, read, out)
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

/// Something for each of [`GatedGrouped`]'s products, such as its term.
#[derive(Clone, Copy, Debug, Default)]
pub struct GatedGroupedTerms<S> {
    /// As [`Grouped`]'s.
    pub grouped: GroupedTerms<S>,
    /// Of the gates.
    pub gates: S,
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
    type Terms<R: Send + Sync> = GatedGroupedTerms<TermSlot<R>>;

    fn borrow<R: Send + Sync>(terms: &Self::Terms<R>) -> Self::Terms<&R> {
        GatedGroupedTerms {
            grouped: terms.grouped.borrowed(),
            gates: borrow_slot(&terms.gates),
        }
    }

    fn check_terms<T: Term<B>>(
        backend: &B,
        weights: &Self::Weights,
        terms: &Self::Terms<T::Record>,
        effect: Effect,
    ) -> Result<()> {
        let grouped = (&weights.grouped, &terms.grouped);
        <Grouped as Keys<B, Q>>::check_terms::<T>(backend, grouped.0, grouped.1, effect)?;
        weights.gates.check_slot::<Q, T>(backend, &terms.gates)
    }

    fn check(
        p: &AttendParams,
        weights: &Self::Weights,
        state: &RowsParams,
        window: Option<NonZeroUsize>,
        effect: Effect,
    ) -> Result<()> {
        <Grouped as Keys<B, Q>>::check(p, &weights.grouped, state, window, effect)
    }

    fn make<T: Term<B>>(
        cx: &KeysCx<'_, B>,
        batch: &mut B::Batch,
        (weights, terms): (&Self::Weights, &Self::Terms<&T::Record>),
        x: &B::Buffer,
        states: &mut [Held<'_, B, Rows>],
        norm: impl Fn(&mut B::Batch, Which, B::Buffer) -> Result<B::Buffer>,
        rotate: impl Fn(&mut B::Batch, usize, B::Buffer) -> Result<B::Buffer>,
    ) -> Result<(B::Buffer, B::Buffer)> {
        let (b, p) = (cx.backend, cx.params);
        let mut gates = cx.alloc(p.heads * p.value)?;
        let stored = (p.dtype, WeightArithmetic::Stored);
        (weights.gates).encode_slot::<Q, T>(b, batch, stored, terms.gates, x, &mut gates)?;
        let grouped = (&weights.grouped, &terms.grouped);
        let (queries, ()) =
            <Grouped as Keys<B, Q>>::make::<T>(cx, batch, grouped, x, states, norm, rotate)?;
        Ok((queries, gates))
    }

    fn keyed<'a>(states: &'a [Held<'_, B, Rows>]) -> Result<Vec<KeyedRows<'a, B>>> {
        <Grouped as Keys<B, Q>>::keyed(states)
    }

    fn output<T: Term<B>>(
        cx: &KeysCx<'_, B>,
        batch: &mut B::Batch,
        (weights, terms): (&Self::Weights, &Self::Terms<&T::Record>),
        gates: B::Buffer,
        read: &B::Buffer,
        out: &mut B::Buffer,
    ) -> Result<()> {
        let (b, t) = (cx.backend, cx.params.dtype);
        let width = cx.params.heads * cx.params.value;
        let (mut open, mut scaled) = (cx.alloc(width)?, cx.alloc(width)?);
        b.unary(batch, t, Unary::Sigmoid, &gates, &mut open)?;
        b.binary(batch, t, Binary::Multiply, read, &open, &mut scaled)?;
        let grouped = (&weights.grouped, &terms.grouped);
        <Grouped as Keys<B, Q>>::output::<T>(cx, batch, grouped, (), &scaled, out)
    }
}

/// [`Keys`] that name their terms' slots, for term files.
pub trait KeysSlots<B: Backend, Q: QuantFormat>: Keys<B, Q> {
    /// Visits each of `terms`' slots that a layer of `weights`, using its state as `effect` says, runs a product for, by name.
    fn slots<R: Send + Sync>(
        weights: &Self::Weights,
        terms: &mut Self::Terms<R>,
        effect: Effect,
        visit: &mut impl SlotVisit<R>,
    ) -> Result<()>;
}

impl<B, Q> KeysSlots<B, Q> for Grouped
where
    B: BiasedLinear<Q> + CopyRows,
    Q: QuantFormat,
{
    /// `queries`, `keys` and `values` where the layer makes them, and `output`.
    fn slots<R: Send + Sync>(
        weights: &Self::Weights,
        terms: &mut Self::Terms<R>,
        effect: Effect,
        visit: &mut impl SlotVisit<R>,
    ) -> Result<()> {
        visit.slot(&["queries"], &mut terms.queries)?;
        if weights.keyed.is_some() && effect == Effect::Writes {
            visit.slot(&["keys"], &mut terms.keys)?;
            visit.slot(&["values"], &mut terms.values)?;
        }
        visit.slot(&["output"], &mut terms.output)
    }
}

impl<B, Q> KeysSlots<B, Q> for GatedGrouped
where
    B: BiasedLinear<Q> + CopyRows + Elementwise,
    Q: QuantFormat,
{
    /// As [`Grouped`]'s, and `gates`.
    fn slots<R: Send + Sync>(
        weights: &Self::Weights,
        terms: &mut Self::Terms<R>,
        effect: Effect,
        visit: &mut impl SlotVisit<R>,
    ) -> Result<()> {
        let grouped = (&weights.grouped, &mut terms.grouped);
        <Grouped as KeysSlots<B, Q>>::slots(grouped.0, grouped.1, effect, visit)?;
        visit.slot(&["gates"], &mut terms.gates)
    }
}
