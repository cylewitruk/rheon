//! Mixers' backwards: the gradients of a layer's input rows, of its terms, and of what its step wrote.

use std::{ops::Range, sync::Arc};

use rheon_core::{
    Backend, Batch as _, CacheRows, DType, DeviceBuffer as _, Error, QuantFormat, Result,
    TensorDesc, WeightArithmetic,
    ir::{Effect, StepShape},
};
use rheon_layers::{
    attn::{
        AttendBack, AttendGradients, AttendParams, Combine, Combining, KeyedGradients, KeyedRows,
        RotateBack, RotateParams, Sources, Span,
    },
    base::{
        AddGradient, BiasedLinear, Binary, Contribution, CopyRows, ElementwiseBack, Keep,
        LinearBack, LinearGrad, Product, ProductGrads, RmsNormOnceBack, Shares, TermBack, TermRows,
        TermSlot, TrainedSlot, Unary, record_slot, trained_slot, trains,
    },
};
use rheon_states::{Either, Held, KeptGradRows, Or, Place, Rows, StateBack};

use crate::{
    Attention, GatedGrouped, GatedGroupedTerms, Grouped, GroupedTerms, GroupedWeights, HeadNorms,
    Keys, KeysCx, NoNorms, NoRotation, PartialRotary, RmsHeads, Rotary, Rotation, Same, TokenMixer,
    Which,
    attention::{rms_heads, rms_heads_norm, rotate_params},
    keys::no_keys,
    mixed,
};

/// Saved rows and gradients required to run attention backward.
#[derive(Debug, thiserror::Error)]
pub enum AttentionBackError {
    /// A gradient refers to an inactive arm.
    #[error("a term's gradient of an arm of a layer that didn't run")]
    InactiveTerm,
    /// A normalization input is missing.
    #[error("a norm's backward without the heads it normed")]
    MissingHeads,
    /// A product was not recomputed.
    #[error("a product's backward that wasn't made again")]
    MissingProduct,
    /// The saved places do not match the sequence count.
    #[error("places for what {actual} sequences wrote, for {expected}")]
    Places {
        /// Observed value.
        actual: usize,
        /// Required value.
        expected: usize,
    },
    /// The gradients of kept rows do not match the sequence count.
    #[error("kept gradients of {actual} sequences for {expected}")]
    Kept {
        /// Observed value.
        actual: usize,
        /// Required value.
        expected: usize,
    },
    /// The gradient has the wrong tensor count.
    #[error("the gradients of {count} tensors of rows")]
    Tensors {
        /// Number of entries.
        count: usize,
    },
    /// The gradient differs from the written rows.
    #[error("a sequence's gradient of what it wrote")]
    Written,
    /// Key and value gradients are required.
    #[error("expected key and value gradients, got {count} tensors")]
    KeyValues {
        /// Joined gradient tensors.
        count: usize,
    },
    /// The step exceeds the rows read.
    #[error("a step of {step} rows of {all} read")]
    Step {
        /// Rows in this step.
        step: usize,
        /// Available query rows.
        all: usize,
    },
}

/// The places of what each sequence's step wrote ([`StateBack::Written`]), one for each sequence, empty until a contribution comes.
pub type WrittenGrads<'a, B, S> = &'a mut [Option<<S as StateBack<B>>::Written>];

/// Each sequence's gradient of what it keeps, by the chunks that wrote it, where a later chunk's backward gave one.
pub type KeptGrads<'a, B, S> = &'a mut [Option<<S as StateBack<B>>::KeptGrad>];

/// A layer's states in a backward.
pub struct StatesBack<'a, 'h, B: Backend, S: StateBack<B>> {
    /// How the layer used them.
    pub effect: Effect,
    /// Each sequence's, as the forward's step left them, unpublished: its step's part read, or none for a layer that read only
    /// kept rows.
    pub held: &'a mut [Held<'h, B, S>],
    /// The places of what each sequence's step wrote, given to a layer whose backward adds there (one that read the step's rows)
    /// or takes them (the one that wrote them).
    pub written: Option<WrittenGrads<'a, B, S>>,
    /// Each sequence's gradient of what it keeps, given to a layer whose backward adds to it: one that read kept rows, after a chunk
    /// whose parameters lie below.
    pub kept_grads: Option<KeptGrads<'a, B, S>>,
}

/// A layer's weights, its terms, and the gradients in progress of those that train.
pub type LayerBack<'a, 'r, 'g, B, Q, M, T> = (
    &'a <M as TokenMixer<B, Q>>::Weights,
    &'a <M as TokenMixer<B, Q>>::Terms<&'r <T as rheon_layers::base::Term<B>>::Record>,
    &'g mut <M as TokenMixer<B, Q>>::Terms<<T as TermBack<B>>::Grads>,
    Option<&'a Keep<B>>,
);

/// The backward of a [`TokenMixer`].
#[diagnostic::on_unimplemented(
    message = "`{Self}` has no backward on `{B}` with weights in format `{Q}`",
    label = "this doesn't implement `TokenMixerBack<{B}, {Q}>`"
)]
pub trait TokenMixerBack<B: LinearGrad, Q: QuantFormat>: TokenMixer<B, Q>
where
    Self::State: StateBack<B>,
{
    /// Encodes a layer's backward, for all sequences of a step, of its input rows and `dy`, `f32`, its output's gradient, if it
    /// has one (`operands`): the gradient of the input rows, if `dx` is given; the gradients in progress of the terms that train,
    /// each beside its term (`layer`); and, as `states` say, what it adds to the gradient of what a step wrote that it read, or
    /// takes of it. Either all of it is encoded, or, if it fails, none.
    /// The weights, terms, placements and saved rows must match a successful forward. Backward need not
    /// repeat capability checks for forward operations it does not run.
    #[expect(
        clippy::too_many_arguments,
        reason = "the operands of a layer's backward"
    )]
    fn encode_back<T: TermBack<B>>(
        backend: &B,
        batch: &mut B::Batch,
        params: &Self::Params,
        layer: LayerBack<'_, '_, '_, B, Q, Self, T>,
        shape: StepShape,
        states: StatesBack<'_, '_, B, Self::State>,
        operands: (&B::Buffer, Option<&B::Buffer>),
        dx: Option<Contribution<'_, B>>,
    ) -> Result<()>;
}

/// Its arm's.
impl<B, Q, A, C> TokenMixerBack<B, Q> for Either<A, C>
where
    B: LinearGrad,
    Q: QuantFormat,
    A: TokenMixerBack<B, Q>,
    C: TokenMixerBack<B, Q>,
    A::State: StateBack<B>,
    C::State: StateBack<B>,
{
    fn encode_back<T: TermBack<B>>(
        backend: &B,
        batch: &mut B::Batch,
        params: &Self::Params,
        (weights, terms, grads, kept): LayerBack<'_, '_, '_, B, Q, Self, T>,
        shape: StepShape,
        states: StatesBack<'_, '_, B, Self::State>,
        operands: (&B::Buffer, Option<&B::Buffer>),
        dx: Option<Contribution<'_, B>>,
    ) -> Result<()> {
        let StatesBack {
            effect,
            held,
            written,
            kept_grads,
        } = states;
        let (mut first, mut second) = (Vec::new(), Vec::new());
        for held in held.iter_mut() {
            match held.reborrow().split() {
                Or::First(own) => first.push(own),
                Or::Second(own) => second.push(own),
            }
        }
        let empty = (A::Terms::default(), C::Terms::default());
        match (params, weights) {
            (Or::First(p), Or::First(w)) if second.is_empty() => {
                let t = first_of(terms.as_ref(), &empty.0)?;
                with_first(grads, |g| {
                    with_written(written, (first_written, Or::First), |written| {
                        with_written(kept_grads, (first_written, Or::First), |kept_grads| {
                            let held = &mut first[..];
                            let states = StatesBack {
                                effect,
                                held,
                                written,
                                kept_grads,
                            };
                            A::encode_back::<T>(
                                backend,
                                batch,
                                p,
                                (w, t, g, kept),
                                shape,
                                states,
                                operands,
                                dx,
                            )
                        })
                    })
                })
            }
            (Or::Second(p), Or::Second(w)) if first.is_empty() => {
                let t = second_of(terms.as_ref(), &empty.1)?;
                with_second(grads, |g| {
                    with_written(written, (second_written, Or::Second), |written| {
                        with_written(kept_grads, (second_written, Or::Second), |kept_grads| {
                            let held = &mut second[..];
                            let states = StatesBack {
                                effect,
                                held,
                                written,
                                kept_grads,
                            };
                            C::encode_back::<T>(
                                backend,
                                batch,
                                p,
                                (w, t, g, kept),
                                shape,
                                states,
                                operands,
                                dx,
                            )
                        })
                    })
                })
            }
            _ => Err(mixed()),
        }
    }
}

/// Its arm's; the arms share their states.
impl<B, Q, A, C> TokenMixerBack<B, Q> for Same<A, C>
where
    B: LinearGrad,
    Q: QuantFormat,
    A: TokenMixerBack<B, Q>,
    C: TokenMixerBack<B, Q, State = A::State>,
    A::State: StateBack<B>,
{
    fn encode_back<T: TermBack<B>>(
        backend: &B,
        batch: &mut B::Batch,
        params: &Self::Params,
        (weights, terms, grads, kept): LayerBack<'_, '_, '_, B, Q, Self, T>,
        shape: StepShape,
        states: StatesBack<'_, '_, B, Self::State>,
        operands: (&B::Buffer, Option<&B::Buffer>),
        dx: Option<Contribution<'_, B>>,
    ) -> Result<()> {
        let empty = (A::Terms::default(), C::Terms::default());
        match (params, weights) {
            (Or::First(p), Or::First(w)) => {
                let t = first_of(terms.as_ref(), &empty.0)?;
                with_first(grads, |g| {
                    A::encode_back::<T>(
                        backend,
                        batch,
                        p,
                        (w, t, g, kept),
                        shape,
                        states,
                        operands,
                        dx,
                    )
                })
            }
            (Or::Second(p), Or::Second(w)) => {
                let t = second_of(terms.as_ref(), &empty.1)?;
                with_second(grads, |g| {
                    C::encode_back::<T>(
                        backend,
                        batch,
                        p,
                        (w, t, g, kept),
                        shape,
                        states,
                        operands,
                        dx,
                    )
                })
            }
            _ => Err(mixed()),
        }
    }
}

/// The first arm's of `terms`, or `empty` if there are none. Fails for the second's.
fn first_of<'t, F, S>(terms: Option<&'t Or<F, S>>, empty: &'t F) -> Result<&'t F> {
    match terms {
        None => Ok(empty),
        Some(Or::First(terms)) => Ok(terms),
        Some(Or::Second(_)) => Err(mixed()),
    }
}

/// The second arm's of `terms`, or `empty` if there are none. Fails for the first's.
fn second_of<'t, F, S>(terms: Option<&'t Or<F, S>>, empty: &'t S) -> Result<&'t S> {
    match terms {
        None => Ok(empty),
        Some(Or::Second(terms)) => Ok(terms),
        Some(Or::First(_)) => Err(mixed()),
    }
}

/// Runs `run` with the first arm's gradients of `grads`, empty if it holds none, and puts them back, whatever it gives. Fails,
/// before running it, if `grads` holds the second arm's.
fn with_first<F: Default, S>(
    grads: &mut Option<Or<F, S>>,
    run: impl FnOnce(&mut F) -> Result<()>,
) -> Result<()> {
    match grads {
        None => run(&mut F::default()),
        Some(Or::First(own)) => run(own),
        Some(Or::Second(_)) => Err(not_run()),
    }
}

/// Runs `run` with the second arm's gradients of `grads`, as [`with_first`] does the first's.
fn with_second<F, S: Default>(
    grads: &mut Option<Or<F, S>>,
    run: impl FnOnce(&mut S) -> Result<()>,
) -> Result<()> {
    match grads {
        None => run(&mut S::default()),
        Some(Or::Second(own)) => run(own),
        Some(Or::First(_)) => Err(not_run()),
    }
}

fn first_written<AW, CW>(written: Or<AW, CW>) -> std::result::Result<AW, Or<AW, CW>> {
    match written {
        Or::First(own) => Ok(own),
        other @ Or::Second(_) => Err(other),
    }
}

fn second_written<AW, CW>(written: Or<AW, CW>) -> std::result::Result<CW, Or<AW, CW>> {
    match written {
        Or::Second(own) => Ok(own),
        other @ Or::First(_) => Err(other),
    }
}

/// Runs `run` with the places of what the steps wrote, as their arm's (`into`), taken out of `written`, and puts them back
/// (`back`), whatever it gives. Fails, before running it, for a place that holds the other arm's.
fn with_written<AW, CW, W>(
    written: Option<&mut [Option<Or<AW, CW>>]>,
    (into, back): ArmOf<AW, CW, W>,
    run: impl FnOnce(Option<&mut [Option<W>]>) -> Result<()>,
) -> Result<()> {
    let Some(written) = written else {
        return run(None);
    };
    let mut own = Vec::with_capacity(written.len());
    let mut refused = false;
    for place in written.iter_mut() {
        match place.take().map(into) {
            None => own.push(None),
            Some(Ok(w)) => own.push(Some(w)),
            Some(Err(other)) => {
                *place = Some(other);
                refused = true;
                break;
            }
        }
    }
    let result = if refused {
        Err(mixed())
    } else {
        run(Some(&mut own))
    };
    for (place, w) in written.iter_mut().zip(own) {
        *place = w.map(back);
    }
    result
}

/// How a value of two kinds is taken as its arm's, and put back.
type ArmOf<AW, CW, W> = (
    fn(Or<AW, CW>) -> std::result::Result<W, Or<AW, CW>>,
    fn(W) -> Or<AW, CW>,
);

fn not_run() -> Error {
    Error::contract(AttentionBackError::InactiveTerm)
}

/// The backward of [`HeadNorms`].
pub trait HeadNormsBack<B: Backend>: HeadNorms<B> {
    /// Whether the norm's backward reads the heads before normalization.
    /// If true, [`normed`](Self::normed) must return the normalized heads in separate storage.
    fn needs_input(
        attend: &AttendParams,
        params: &Self::Params,
        weights: &Self::Weights,
        which: Which,
    ) -> bool;

    /// The heads `heads` normed into new memory, as [`norm`](HeadNorms::norm) norms them, or none where it leaves them as they are.
    fn normed(
        backend: &B,
        batch: &mut B::Batch,
        attend: &AttendParams,
        params: &Self::Params,
        weights: &Self::Weights,
        which: Which,
        heads: &B::Buffer,
    ) -> Result<Option<B::Buffer>>;

    /// The gradient of `which` heads before the norm from `dy`, `f32`, theirs after it: through the norm of `heads`, the heads it
    /// normed, given where [`needs_input`](Self::needs_input) says so; `dy` as it is where it leaves them as they are.
    #[expect(
        clippy::too_many_arguments,
        reason = "the operands of a norm's backward"
    )]
    fn norm_back(
        backend: &B,
        batch: &mut B::Batch,
        attend: &AttendParams,
        params: &Self::Params,
        weights: &Self::Weights,
        which: Which,
        heads: Option<&B::Buffer>,
        dy: B::Buffer,
    ) -> Result<B::Buffer>;
}

impl<B: Backend> HeadNormsBack<B> for NoNorms {
    fn needs_input(_: &AttendParams, (): &(), (): &(), _: Which) -> bool {
        false
    }

    fn normed(
        _: &B,
        _: &mut B::Batch,
        _: &AttendParams,
        (): &(),
        (): &(),
        _: Which,
        _: &B::Buffer,
    ) -> Result<Option<B::Buffer>> {
        Ok(None)
    }

    fn norm_back(
        _: &B,
        _: &mut B::Batch,
        _: &AttendParams,
        (): &(),
        (): &(),
        _: Which,
        _: Option<&B::Buffer>,
        dy: B::Buffer,
    ) -> Result<B::Buffer> {
        Ok(dy)
    }
}

/// Through [`RmsNormOnceBack`]; values as they are.
impl<B: RmsNormOnceBack> HeadNormsBack<B> for RmsHeads {
    fn needs_input(
        attend: &AttendParams,
        &eps: &f32,
        weights: &Self::Weights,
        which: Which,
    ) -> bool {
        rms_heads_norm((attend, eps), weights, which).is_some()
    }

    fn normed(
        backend: &B,
        batch: &mut B::Batch,
        attend: &AttendParams,
        &eps: &f32,
        weights: &Self::Weights,
        which: Which,
        heads: &B::Buffer,
    ) -> Result<Option<B::Buffer>> {
        rms_heads(backend, batch, (attend, eps), weights, which, heads)
    }

    fn norm_back(
        backend: &B,
        batch: &mut B::Batch,
        attend: &AttendParams,
        &eps: &f32,
        weights: &Self::Weights,
        which: Which,
        heads: Option<&B::Buffer>,
        dy: B::Buffer,
    ) -> Result<B::Buffer> {
        let Some((weight, params)) = rms_heads_norm((attend, eps), weights, which) else {
            return Ok(dy);
        };
        let heads = heads.ok_or_else(|| Error::contract(AttentionBackError::MissingHeads))?;
        let rows = TensorDesc::count_rows(DType::F32, params.width, dy.byte_len())?;
        let mut dx = backend.alloc_unset(&TensorDesc::new(DType::F32, [rows, params.width]))?;
        let written = Contribution::written(&mut dx);
        backend.rms_norm_once_back(batch, &params, Some(weight), heads, &dy, written)?;
        Ok(dx)
    }
}

/// The backward of [`Rotation`].
pub trait RotationBack<B: Backend>: Rotation<B> {
    /// The gradient of heads before the rotation from `dy`, `f32`, theirs after it, turned the opposite way; `dy` as it is where
    /// it doesn't turn them.
    fn rotate_back(
        backend: &B,
        batch: &mut B::Batch,
        sizes: &RotateParams,
        params: &Self::Params,
        weights: &Self::Weights,
        spans: &[Span],
        dy: B::Buffer,
    ) -> Result<B::Buffer>;
}

impl<B: Backend> RotationBack<B> for NoRotation {
    fn rotate_back(
        _: &B,
        _: &mut B::Batch,
        _: &RotateParams,
        (): &(),
        (): &(),
        _: &[Span],
        dy: B::Buffer,
    ) -> Result<B::Buffer> {
        Ok(dy)
    }
}

impl<B: RotateBack> RotationBack<B> for Rotary {
    fn rotate_back(
        backend: &B,
        batch: &mut B::Batch,
        sizes: &RotateParams,
        (): &(),
        table: &Arc<B::Buffer>,
        spans: &[Span],
        dy: B::Buffer,
    ) -> Result<B::Buffer> {
        turned_back(backend, batch, sizes, table, spans, &dy)
    }
}

impl<B: RotateBack> RotationBack<B> for PartialRotary {
    fn rotate_back(
        backend: &B,
        batch: &mut B::Batch,
        sizes: &RotateParams,
        _: &usize,
        table: &Arc<B::Buffer>,
        spans: &[Span],
        dy: B::Buffer,
    ) -> Result<B::Buffer> {
        turned_back(backend, batch, sizes, table, spans, &dy)
    }
}

/// `dy` turned back by `table`, in new memory, `f32`.
fn turned_back<B: RotateBack>(
    backend: &B,
    batch: &mut B::Batch,
    sizes: &RotateParams,
    table: &B::Buffer,
    spans: &[Span],
    dy: &B::Buffer,
) -> Result<B::Buffer> {
    let rows = spans.iter().map(|s| s.rows).sum();
    let desc = TensorDesc::new(DType::F32, [rows, sizes.heads * sizes.dim]);
    let mut dx = backend.alloc_unset(&desc)?;
    backend.rotate_back(
        batch,
        sizes,
        table,
        spans,
        dy,
        Contribution::written(&mut dx),
    )?;
    Ok(dx)
}

/// What [`Grouped`]'s backward keeps of each product made again.
type GroupedMade<B> = GroupedTerms<Option<Remade<B>>>;

/// What a product made again keeps for its backward.
#[derive(Debug)]
pub struct Remade<B: Backend> {
    /// Its output before normalization, where the norm's backward needs it.
    pub pre: Option<B::Buffer>,
    /// The base output its term read, if it reads one.
    pub base: Option<B::Buffer>,
}

/// The gradients, `f32`, that reach what [`Keys::make`] made. None by default.
#[derive(Debug)]
pub struct MadeGrads<B: Backend, C> {
    /// Of the queries, as the read takes them: normed and rotated.
    pub queries: Option<B::Buffer>,
    /// Of the keys and values the step wrote, of all its sequences, as it wrote them.
    pub keyed: Option<[B::Buffer; 2]>,
    /// Of what it carried.
    pub carried: Option<C>,
}

impl<B: Backend, C> Default for MadeGrads<B, C> {
    fn default() -> Self {
        Self {
            queries: None,
            keyed: None,
            carried: None,
        }
    }
}

/// Keys' weights, their terms, and the gradients in progress of those that train.
pub type KeysLayer<'a, 'r, 'g, B, Q, K, T> = (
    &'a <K as Keys<B, Q>>::Weights,
    &'a <K as Keys<B, Q>>::Terms<&'r <T as rheon_layers::base::Term<B>>::Record>,
    &'g mut <K as Keys<B, Q>>::Terms<<T as TermBack<B>>::Grads>,
);

/// The layer's head norm and the inputs its backward needs.
pub struct NormAgain<'a, B: Backend, N: HeadNormsBack<B>> {
    /// The layer's norm settings.
    pub params: &'a N::Params,
    /// The layer's norm weights.
    pub weights: &'a N::Weights,
}

impl<B: Backend, N: HeadNormsBack<B>> NormAgain<'_, B, N> {
    /// Whether to retain the projection before normalization.
    pub fn needs_input(&self, cx: &KeysCx<'_, B>, which: Which) -> bool {
        N::needs_input(cx.params, self.params, self.weights, which)
    }

    /// Normalize heads that the read needs again.
    pub fn normed(
        &self,
        cx: &KeysCx<'_, B>,
        batch: &mut B::Batch,
        which: Which,
        heads: &B::Buffer,
    ) -> Result<Option<B::Buffer>> {
        N::normed(
            cx.backend,
            batch,
            cx.params,
            self.params,
            self.weights,
            which,
            heads,
        )
    }
}

/// A norm's backward, given the heads it normed where it normed them.
pub trait NormBack<B: Backend>:
    Fn(&mut B::Batch, Which, Option<&B::Buffer>, B::Buffer) -> Result<B::Buffer>
{
}

impl<B: Backend, F> NormBack<B> for F where
    F: Fn(&mut B::Batch, Which, Option<&B::Buffer>, B::Buffer) -> Result<B::Buffer>
{
}

/// A rotation of a number of heads, or its backward.
pub trait Turn<B: Backend>: Fn(&mut B::Batch, usize, B::Buffer) -> Result<B::Buffer> {}

impl<B: Backend, F: Fn(&mut B::Batch, usize, B::Buffer) -> Result<B::Buffer>> Turn<B> for F {}

/// The backward of [`Keys`].
pub trait KeysBack<B: LinearGrad, Q: QuantFormat>: Keys<B, Q> {
    /// What [`again`](Self::again) keeps for [`make_back`](Self::make_back).
    type Made;
    /// The gradient of what [`make`](Keys::make) carries, `f32`.
    type CarriedBack;

    /// The queries of the rows of `x` and what the output needs of them, made again as [`make`](Keys::make) makes them, and what
    /// `make_back` reads of them. A layer that `writes` rebuilds only what its key and value gradients need, without writing its
    /// states. `norm` and `rotate` are the attention's own.
    fn again<T: TermBack<B>>(
        cx: &KeysCx<'_, B>,
        batch: &mut B::Batch,
        layer: (&Self::Weights, &Self::Terms<&T::Record>),
        x: &B::Buffer,
        writes: bool,
        turns: (&NormAgain<'_, B, impl HeadNormsBack<B>>, &impl Turn<B>),
    ) -> Result<(B::Buffer, Self::Carried, Self::Made)>;

    /// Fails, before anything is encoded, for a gradient of `layer` whose term's slot is empty or says another place; else
    /// whether a term of a product that [`make`](Keys::make) runs trains: of one it makes of the rows alone (the queries, the
    /// gates), and of the keys or values.
    fn check_grads<T: TermBack<B>>(
        layer: KeysLayer<'_, '_, '_, B, Q, Self, T>,
    ) -> Result<[bool; 2]>;

    /// The output's terms' gradients from `dy`, the output's; and, if `inner`, the gradient, `f32`, of what the heads read, and of
    /// what `make` carried.
    fn output_back<T: TermBack<B>>(
        cx: &KeysCx<'_, B>,
        batch: &mut B::Batch,
        layer: KeysLayer<'_, '_, '_, B, Q, Self, T>,
        carried: &Self::Carried,
        read: &B::Buffer,
        dy: (&B::Buffer, bool),
    ) -> Result<Option<(B::Buffer, Self::CarriedBack)>>;

    /// The gradients of the products [`make`](Keys::make) ran from `grads`, those of what it made: of the rows of `x`, if `dx`
    /// is given, its products' shares summed in the order it runs them and added once, and of their terms. `turns` are the
    /// attention's norm's and rotation's backwards.
    #[expect(clippy::too_many_arguments, reason = "the operands of a backward")]
    fn make_back<T: TermBack<B>>(
        cx: &KeysCx<'_, B>,
        batch: &mut B::Batch,
        layer: KeysLayer<'_, '_, '_, B, Q, Self, T>,
        x: &B::Buffer,
        made: Self::Made,
        grads: MadeGrads<B, Self::CarriedBack>,
        turns: (&impl NormBack<B>, &impl Turn<B>),
        dx: Option<Contribution<'_, B>>,
    ) -> Result<()>;
}

impl<B, Q> KeysBack<B, Q> for Grouped
where
    B: BiasedLinear<Q> + LinearBack<Q> + LinearGrad + AddGradient + CopyRows,
    Q: QuantFormat,
{
    type Made = GroupedMade<B>;
    type CarriedBack = ();

    fn again<T: TermBack<B>>(
        cx: &KeysCx<'_, B>,
        batch: &mut B::Batch,
        (weights, terms): (&Self::Weights, &Self::Terms<&T::Record>),
        x: &B::Buffer,
        writes: bool,
        (norm, rotate): (&NormAgain<'_, B, impl HeadNormsBack<B>>, &impl Turn<B>),
    ) -> Result<(B::Buffer, (), Self::Made)> {
        let p = cx.params;
        let (queries, made) =
            grouped_again::<B, Q, T>(cx, batch, weights, terms, x, (writes, norm))?;
        Ok((rotate(batch, p.heads, queries)?, (), made))
    }

    fn check_grads<T: TermBack<B>>(
        (_, terms, grads): KeysLayer<'_, '_, '_, B, Q, Self, T>,
    ) -> Result<[bool; 2]> {
        trained_slot(terms.output, &mut grads.output)?;
        let queries = trains(&trained_slot(terms.queries, &mut grads.queries)?);
        let keyed = [
            trained_slot(terms.keys, &mut grads.keys)?,
            trained_slot(terms.values, &mut grads.values)?,
        ];
        Ok([queries, keyed.iter().any(trains)])
    }

    fn output_back<T: TermBack<B>>(
        cx: &KeysCx<'_, B>,
        batch: &mut B::Batch,
        (weights, terms, grads): KeysLayer<'_, '_, '_, B, Q, Self, T>,
        (): &(),
        read: &B::Buffer,
        dy: (&B::Buffer, bool),
    ) -> Result<Option<(B::Buffer, ())>> {
        let slot = trained_slot(terms.output, &mut grads.output)?;
        let dread = input_back::<B, Q, T>(cx, batch, &weights.output, slot, read, dy)?;
        Ok(dread.map(|dread| (dread, ())))
    }

    fn make_back<T: TermBack<B>>(
        cx: &KeysCx<'_, B>,
        batch: &mut B::Batch,
        layer: KeysLayer<'_, '_, '_, B, Q, Self, T>,
        x: &B::Buffer,
        made: Self::Made,
        grads: MadeGrads<B, ()>,
        turns: (&impl NormBack<B>, &impl Turn<B>),
        dx: Option<Contribution<'_, B>>,
    ) -> Result<()> {
        let mut shares = Shares::new(cx.backend, dx, [cx.rows, cx.hidden])?;
        grouped_back::<B, Q, T>(
            cx,
            batch,
            layer,
            x,
            made,
            (grads.queries, grads.keyed),
            turns,
            &mut shares,
        )?;
        shares.finish(cx.backend, batch)
    }
}

impl<B, Q> KeysBack<B, Q> for GatedGrouped
where
    B: BiasedLinear<Q> + LinearBack<Q> + LinearGrad + AddGradient + CopyRows + ElementwiseBack,
    Q: QuantFormat,
{
    type Made = GatedGroupedTerms<Option<Remade<B>>>;
    /// The gates'.
    type CarriedBack = B::Buffer;

    fn again<T: TermBack<B>>(
        cx: &KeysCx<'_, B>,
        batch: &mut B::Batch,
        (weights, terms): (&Self::Weights, &Self::Terms<&T::Record>),
        x: &B::Buffer,
        writes: bool,
        (norm, rotate): (&NormAgain<'_, B, impl HeadNormsBack<B>>, &impl Turn<B>),
    ) -> Result<(B::Buffer, B::Buffer, Self::Made)> {
        let p = cx.params;
        let mut gates = cx.alloc(p.heads * p.value)?;
        let stored = (p.dtype, WeightArithmetic::Stored);
        let base = weights.gates.again_slot::<Q, T>(
            cx.backend,
            batch,
            stored,
            terms.gates,
            (x, None),
            &mut gates,
        )?;
        let grouped = (&weights.grouped, &terms.grouped);
        let (queries, made) =
            grouped_again::<B, Q, T>(cx, batch, grouped.0, grouped.1, x, (writes, norm))?;
        let made = GatedGroupedTerms {
            grouped: made,
            gates: Some(Remade { pre: None, base }),
        };
        Ok((rotate(batch, p.heads, queries)?, gates, made))
    }

    fn check_grads<T: TermBack<B>>(
        (weights, terms, grads): KeysLayer<'_, '_, '_, B, Q, Self, T>,
    ) -> Result<[bool; 2]> {
        let gates = trained_slot(terms.gates, &mut grads.gates)?;
        let gates = trains(&gates);
        let grouped = (&weights.grouped, &terms.grouped, &mut grads.grouped);
        let [rows, keyed] = <Grouped as KeysBack<B, Q>>::check_grads::<T>(grouped)?;
        Ok([rows || gates, keyed])
    }

    fn output_back<T: TermBack<B>>(
        cx: &KeysCx<'_, B>,
        batch: &mut B::Batch,
        (weights, terms, grads): KeysLayer<'_, '_, '_, B, Q, Self, T>,
        gates: &B::Buffer,
        read: &B::Buffer,
        dy: (&B::Buffer, bool),
    ) -> Result<Option<(B::Buffer, B::Buffer)>> {
        let (b, t) = (cx.backend, cx.params.dtype);
        let width = cx.params.heads * cx.params.value;
        let (mut open, mut scaled) = (cx.alloc(width)?, cx.alloc(width)?);
        b.unary(batch, t, Unary::Sigmoid, gates, &mut open)?;
        b.binary(batch, t, Binary::Multiply, read, &open, &mut scaled)?;
        let slot = trained_slot(terms.grouped.output, &mut grads.grouped.output)?;
        let output = &weights.grouped.output;
        let Some(dscaled) = input_back::<B, Q, T>(cx, batch, output, slot, &scaled, dy)? else {
            return Ok(None);
        };
        let desc = TensorDesc::new(DType::F32, [cx.rows, width]);
        let [mut dread, mut dopen, mut dgates] = [
            b.alloc_unset(&desc)?,
            b.alloc_unset(&desc)?,
            b.alloc_unset(&desc)?,
        ];
        let written = [
            Some(Contribution::written(&mut dread)),
            Some(Contribution::written(&mut dopen)),
        ];
        b.binary_back(batch, t, Binary::Multiply, [read, &open], &dscaled, written)?;
        let written = Contribution::written(&mut dgates);
        b.unary_back(batch, t, Unary::Sigmoid, gates, &dopen, written)?;
        Ok(Some((dread, dgates)))
    }

    /// The gates' share first, then the grouped keys', in the order the forward runs them.
    fn make_back<T: TermBack<B>>(
        cx: &KeysCx<'_, B>,
        batch: &mut B::Batch,
        (weights, terms, grads): KeysLayer<'_, '_, '_, B, Q, Self, T>,
        x: &B::Buffer,
        made: Self::Made,
        made_grads: MadeGrads<B, B::Buffer>,
        turns: (&impl NormBack<B>, &impl Turn<B>),
        dx: Option<Contribution<'_, B>>,
    ) -> Result<()> {
        let mut shares = Shares::new(cx.backend, dx, [cx.rows, cx.hidden])?;
        let slot = trained_slot(terms.gates, &mut grads.gates)?;
        let base = made.gates.and_then(|made| made.base);
        if let Some(dgates) = &made_grads.carried {
            share::<B, Q, T>(
                cx,
                batch,
                &weights.gates,
                slot,
                TermRows {
                    x,
                    base: base.as_ref(),
                    dy: dgates,
                    kept: None,
                },
                &mut shares,
            )?;
        }
        let grouped = (&weights.grouped, &terms.grouped, &mut grads.grouped);
        let keyed = (made_grads.queries, made_grads.keyed);
        grouped_back::<B, Q, T>(
            cx,
            batch,
            grouped,
            x,
            made.grouped,
            keyed,
            turns,
            &mut shares,
        )?;
        shares.finish(cx.backend, batch)
    }
}

/// Grouped queries after normalization and before rotation, and the inputs needed by backward.
fn grouped_again<B, Q, T>(
    cx: &KeysCx<'_, B>,
    batch: &mut B::Batch,
    weights: &GroupedWeights<B::Matrix, B>,
    terms: &GroupedTerms<TermSlot<&T::Record>>,
    x: &B::Buffer,
    (writes, norm): (bool, &NormAgain<'_, B, impl HeadNormsBack<B>>),
) -> Result<(B::Buffer, GroupedMade<B>)>
where
    B: BiasedLinear<Q> + LinearGrad,
    Q: QuantFormat,
    T: TermBack<B>,
{
    let p = cx.params;
    let stored = (p.dtype, WeightArithmetic::Stored);
    let project = |batch: &mut B::Batch,
                   product: &Product<B::Matrix, B>,
                   slot: TermSlot<&T::Record>,
                   which: Which| {
        let mut out = cx.alloc(cx.width(which))?;
        let kept = cx.kept(which.slot());
        let base =
            product.again_slot::<Q, T>(cx.backend, batch, stored, slot, (x, kept), &mut out)?;
        Ok::<_, Error>((out, base))
    };

    let (raw, base) = project(batch, &weights.queries, terms.queries, Which::Queries)?;
    let (queries, pre) = match norm.normed(cx, batch, Which::Queries, &raw)? {
        Some(normed) => (normed, norm.needs_input(cx, Which::Queries).then_some(raw)),
        None => (raw, None),
    };
    let mut all = GroupedTerms {
        queries: Some(Remade { pre, base }),
        keys: None,
        values: None,
        output: None,
    };

    if writes {
        let [keys, values] = weights.keyed.as_ref().ok_or_else(no_keys)?;
        // The read uses the cache. Only a norm's input or a term's base can
        // require another projection, and neither needs a second normalization.
        let mut saved = |product: &Product<B::Matrix, B>, slot: TermSlot<&T::Record>, which| {
            let pre = norm.needs_input(cx, which);
            if pre || (slot.is_some() && T::READS_BASE) {
                let (out, base) = project(batch, product, slot, which)?;
                return Ok::<_, Error>(Remade {
                    pre: pre.then_some(out),
                    base,
                });
            }

            // Even a frozen sibling can be skipped by share(). Validate its
            // operands here without allocating an output or recording a product.
            product.check_again::<Q, T>(cx.backend, stored, slot, [cx.width(which), cx.hidden])?;
            Ok(Remade {
                pre: None,
                base: None,
            })
        };
        all.keys = Some(saved(keys, terms.keys, Which::Keys)?);
        all.values = Some(saved(values, terms.values, Which::Values)?);
    }
    Ok((queries, all))
}

/// [`Grouped`]'s products' backwards from the gradients of the queries, as read, and of the keys and values the step wrote, each
/// back through its rotation and its norm (`turns`), their shares of the input's gradient going to `shares` in the order the forward
/// runs them: queries, keys, values.
#[expect(clippy::too_many_arguments, reason = "the operands of a backward")]
fn grouped_back<B, Q, T>(
    cx: &KeysCx<'_, B>,
    batch: &mut B::Batch,
    (weights, terms, grads): KeysLayer<'_, '_, '_, B, Q, Grouped, T>,
    x: &B::Buffer,
    made: GroupedMade<B>,
    (queries, keyed): (Option<B::Buffer>, Option<[B::Buffer; 2]>),
    (norm_back, rotate_back): (&impl NormBack<B>, &impl Turn<B>),
    shares: &mut Shares<'_, B>,
) -> Result<()>
where
    B: BiasedLinear<Q> + LinearBack<Q> + LinearGrad + AddGradient + CopyRows,
    Q: QuantFormat,
    T: TermBack<B>,
{
    let p = cx.params;
    let slots = GroupedTerms {
        queries: trained_slot(terms.queries, &mut grads.queries)?,
        keys: trained_slot(terms.keys, &mut grads.keys)?,
        values: trained_slot(terms.values, &mut grads.values)?,
        output: None,
    };
    let unmade = || Error::contract(AttentionBackError::MissingProduct);
    if let Some(dq) = queries {
        let remade = made.queries.ok_or_else(unmade)?;
        let dq = rotate_back(batch, p.heads, dq)?;
        let dq = norm_back(batch, Which::Queries, remade.pre.as_ref(), dq)?;
        let product = (&weights.queries, slots.queries);
        let (product, slot) = product;
        share::<B, Q, T>(
            cx,
            batch,
            product,
            slot,
            TermRows {
                x,
                base: remade.base.as_ref(),
                dy: &dq,
                kept: cx.kept("queries"),
            },
            shares,
        )?;
    }
    let Some([dk, dv]) = keyed else {
        return Ok(());
    };
    let [keys, values] = weights.keyed.as_ref().ok_or_else(no_keys)?;
    let (remade_keys, remade_values) = (
        made.keys.ok_or_else(unmade)?,
        made.values.ok_or_else(unmade)?,
    );
    let dk = rotate_back(batch, p.key_heads, dk)?;
    let dk = norm_back(batch, Which::Keys, remade_keys.pre.as_ref(), dk)?;
    share::<B, Q, T>(
        cx,
        batch,
        keys,
        slots.keys,
        TermRows {
            x,
            base: remade_keys.base.as_ref(),
            dy: &dk,
            kept: cx.kept("keys"),
        },
        shares,
    )?;
    let dv = norm_back(batch, Which::Values, remade_values.pre.as_ref(), dv)?;
    share::<B, Q, T>(
        cx,
        batch,
        values,
        slots.values,
        TermRows {
            x,
            base: remade_values.base.as_ref(),
            dy: &dv,
            kept: cx.kept("values"),
        },
        shares,
    )
}

/// A product's backward of `rows`: its share of the input's gradient, to `shares`, if it is asked for, and its term's gradients, if
/// it trains.
fn share<B, Q, T>(
    cx: &KeysCx<'_, B>,
    batch: &mut B::Batch,
    product: &Product<B::Matrix, B>,
    slot: TrainedSlot<'_, T::Record, T::Grads>,
    rows: TermRows<'_, B>,
    shares: &mut Shares<'_, B>,
) -> Result<()>
where
    B: BiasedLinear<Q> + LinearBack<Q> + LinearGrad + AddGradient,
    Q: QuantFormat,
    T: TermBack<B>,
{
    if !shares.asked() && !trains(&slot) {
        return Ok(());
    }
    let stored = (cx.params.dtype, WeightArithmetic::Stored);
    let asked = ProductGrads::input(shares.share());
    product.back_slot::<Q, T>(cx.backend, batch, stored, slot, rows, asked)
}

/// The term's gradients of `product` from `dy`, its output's, and, if `asked`, the gradient of its rows `x`, `f32`: the base output
/// its term reads made again first, where it reads one.
fn input_back<B, Q, T>(
    cx: &KeysCx<'_, B>,
    batch: &mut B::Batch,
    product: &Product<B::Matrix, B>,
    slot: TrainedSlot<'_, T::Record, T::Grads>,
    x: &B::Buffer,
    (dy, asked): (&B::Buffer, bool),
) -> Result<Option<B::Buffer>>
where
    B: BiasedLinear<Q> + LinearBack<Q> + LinearGrad + AddGradient,
    Q: QuantFormat,
    T: TermBack<B>,
{
    if !asked && !trains(&slot) {
        return Ok(None);
    }
    let b = cx.backend;
    let stored = (cx.params.dtype, WeightArithmetic::Stored);
    let base = match record_slot(&slot) {
        Some(record) if T::READS_BASE => {
            let mut out = cx.alloc(cx.hidden)?;
            product.again_slot::<Q, T>(b, batch, stored, Some(record), (x, None), &mut out)?
        }
        _ => None,
    };
    let [_, inputs] = b.shape(&product.matrix);
    let mut dx = if asked {
        Some(b.alloc_unset(&TensorDesc::new(DType::F32, [cx.rows, inputs]))?)
    } else {
        None
    };
    let rows = TermRows {
        x,
        base: base.as_ref(),
        dy,
        kept: None,
    };
    let asked = ProductGrads::input(dx.as_mut().map(Contribution::written));
    product.back_slot::<Q, T>(b, batch, stored, slot, rows, asked)?;
    Ok(dx)
}

/// Attention whose rows read by [`Sources`], and whose keys and values are kept as rows.
impl<B, Q, K, S, C, N, R> TokenMixerBack<B, Q> for Attention<K, S, C, N, R>
where
    B: AttendBack<S> + LinearGrad + AddGradient + CopyRows,
    Q: QuantFormat,
    K: KeysBack<B, Q, State = Rows>,
    S: Sources,
    C: Combine<B>,
    N: HeadNormsBack<B>,
    R: RotationBack<B>,
{
    fn encode_back<T: TermBack<B>>(
        backend: &B,
        batch: &mut B::Batch,
        params: &Self::Params,
        (weights, terms, grads, kept): LayerBack<'_, '_, '_, B, Q, Self, T>,
        _: StepShape,
        states: StatesBack<'_, '_, B, Rows>,
        (x, dy): (&B::Buffer, Option<&B::Buffer>),
        dx: Option<Contribution<'_, B>>,
    ) -> Result<()> {
        let p = &params.attend;
        let widths = p.widths()?;
        let rows = TensorDesc::count_rows(p.dtype, params.hidden, x.byte_len())?;
        let StatesBack {
            effect,
            held,
            mut written,
            mut kept_grads,
        } = states;
        let spans = KeysCx::<B>::spans(held, params.shift);
        let cx = KeysCx {
            backend,
            params: p,
            hidden: params.hidden,
            rows,
            spans: &spans,
            shift: params.shift,
            keep: None,
            kept,
        };
        let (rotation, turns) = (&params.rotation, &weights.rotation);
        let sizes = |heads| rotate_params::<B, R>(p, rotation, heads);
        let (norms, norm_weights) = (&params.norms, &weights.norms);
        let norm = NormAgain::<B, N> {
            params: norms,
            weights: norm_weights,
        };
        let rotate = |batch: &mut B::Batch, heads, buffer| {
            R::rotate(
                backend,
                batch,
                &sizes(heads),
                rotation,
                turns,
                &spans,
                buffer,
            )
        };
        let norm_back = |batch: &mut B::Batch, which, heads: Option<&B::Buffer>, dy| {
            N::norm_back(backend, batch, p, norms, norm_weights, which, heads, dy)
        };
        let rotate_back = |batch: &mut B::Batch, heads, dy| {
            R::rotate_back(backend, batch, &sizes(heads), rotation, turns, &spans, dy)
        };
        let writes = effect == Effect::Writes;
        let kv_widths = [widths.keys, widths.values];
        check_written(written.as_deref(), held, kv_widths)?;
        let trains = K::check_grads::<T>((&weights.keys, &terms.keys, &mut grads.keys))?;
        let asked = trains.map(|trains| trains || dx.is_some());
        let (inner, keyed_asked) = inside::<B>(asked, effect, written.as_deref());
        // The gradient of kept rows an earlier chunk wrote, asked apart from all else.
        let kept_asked = kept_grads.is_some();
        if dy.is_none() && !inner {
            return Ok(());
        }
        let (installs, given) = batch.atomically(|batch| {
            let keys = (&weights.keys, &terms.keys);
            let (queries, carried, made) =
                K::again::<T>(&cx, batch, keys, x, writes && keyed_asked, (&norm, &rotate))?;
            let mut made_grads = MadeGrads::default();
            let (mut own, mut given) = (None, Vec::new());
            if let Some(dy) = dy {
                let keyed = K::keyed(held)?;
                let combining = C::combining(&params.combine, &weights.combine);
                let reading = &params.reading;
                let [read, normed] =
                    read_again(backend, batch, (p, reading, &combining), &queries, &keyed)?;
                let layer = (&weights.keys, &terms.keys, &mut grads.keys);
                let asked = (dy, inner || kept_asked);
                let back = K::output_back::<T>(&cx, batch, layer, &carried, &read, asked)?;
                if let Some((dread, dcarried)) = back {
                    let reads = (p, (reading, &combining));
                    let saved = [&queries, &normed];
                    let asked = (keyed_asked, kept_grads.as_deref_mut());
                    let read = (reads, saved, &dread);
                    let held = read_held(backend, batch, read, (effect, &keyed), asked)?;
                    (own, given) = (held.own, held.given);
                    made_grads.queries = Some(held.dqueries);
                    made_grads.carried = Some(dcarried);
                }
            }
            if !inner {
                return Ok((Vec::new(), given));
            }
            let steps: Vec<usize> = held.iter().map(|held| held.at.rows).collect();
            let places = (effect, written.as_deref_mut());
            let (keyed, installs) = step_grads(backend, batch, places, own, (&steps, kv_widths))?;
            made_grads.keyed = keyed;
            let layer = (&weights.keys, &terms.keys, &mut grads.keys);
            let turns = (&norm_back, &rotate_back);
            K::make_back::<T>(&cx, batch, layer, x, made, made_grads, turns, dx)?;
            Ok((installs, given))
        })?;
        put_places::<B>(effect, written, installs);
        mark_given(kept_grads, given);
        Ok(())
    }
}

/// Whether anything below the read is asked for: what `asked` says of the products made of the rows alone and of the keys and
/// values, or the gradient of what the step wrote, which a reader given a place adds to and the writer takes if its readers gave
/// any; and whether the gradients of the keys and values the step read are, of a writer that needs its own or of such a reader.
fn inside<B: Backend>(
    [rows, keyed]: [bool; 2],
    effect: Effect,
    written: Option<&[Option<Vec<B::Buffer>>]>,
) -> (bool, bool) {
    let (writes, reads_step) = (effect == Effect::Writes, effect == Effect::ReadsStep);
    let readers_gave = written.is_some_and(|w| w.iter().any(Option::is_some));
    let placed = reads_step && written.is_some();
    let writer_keyed = writes && (keyed || readers_gave);
    (rows || writer_keyed || placed, writer_keyed || placed)
}

/// Each sequence's gradient of what its step wrote that the read gave, `own`, as `effect` says: a reader adds it to the places
/// that hold some, and gives it for those that hold none; the writer gives the whole, as [`writer_total`] makes it.
fn step_grads<B: AddGradient + CopyRows>(
    backend: &B,
    batch: &mut B::Batch,
    (effect, places): (Effect, Option<WrittenGrads<'_, B, Rows>>),
    own: Option<Steps<B>>,
    steps: (&[usize], [usize; 2]),
) -> Result<(Option<KeysAndValues<B>>, Installs<B>)> {
    match (effect, places, own) {
        (Effect::ReadsStep, Some(places), Some(own)) => {
            Ok((None, reader_adds(backend, batch, places, own)?))
        }
        (Effect::Writes, places, own) => {
            let places = places.map(|places| &*places);
            Ok((
                writer_total(backend, batch, places, own, steps)?,
                Vec::new(),
            ))
        }
        _ => Ok((None, Vec::new())),
    }
}

/// The places of what the steps wrote, once all of the backward is encoded: a reader's `installs` where none was; the writer's
/// emptied, as it took them.
fn put_places<B: Backend>(
    effect: Effect,
    written: Option<&mut [Option<Vec<B::Buffer>>]>,
    installs: Installs<B>,
) {
    let Some(places) = written else {
        return;
    };
    match effect {
        Effect::Writes => places.iter_mut().for_each(|place| *place = None),
        Effect::ReadsStep => {
            for (place, own) in places.iter_mut().zip(installs) {
                if own.is_some() {
                    *place = own;
                }
            }
        }
        Effect::ReadsKept => {}
    }
}

/// The read made again, as its forward read, and each row's and head's norms.
fn read_again<B: AttendBack<S>, S: Sources>(
    backend: &B,
    batch: &mut B::Batch,
    (p, reading, combining): (&AttendParams, &S::Params, &Combining<'_, B>),
    queries: &B::Buffer,
    keyed: &[KeyedRows<'_, B>],
) -> Result<[B::Buffer; 2]> {
    let rows = TensorDesc::count_rows(p.dtype, p.widths()?.queries, queries.byte_len())?;
    let mut read = backend.alloc_unset(&TensorDesc::new(p.dtype, [rows, p.widths()?.read]))?;
    let mut normed = backend.alloc_unset(&backend.norms(p, rows))?;
    backend.attend_normalized(
        batch,
        p,
        reading,
        combining,
        queries,
        keyed,
        &mut read,
        &mut normed,
    )?;
    Ok([read, normed])
}

/// Fails unless each place of what a sequence's step wrote holds nothing, or a key's and a value's gradient of its step's rows,
/// and there is one for each sequence.
fn check_written<B: Backend>(
    written: Option<&[Option<Vec<B::Buffer>>]>,
    held: &[Held<'_, B, Rows>],
    widths: [usize; 2],
) -> Result<()> {
    let Some(places) = written else {
        return Ok(());
    };
    if places.len() != held.len() {
        return Err(Error::contract(AttentionBackError::Places {
            actual: places.len(),
            expected: held.len(),
        }));
    }
    for (place, held) in places.iter().zip(held) {
        let Some(tensors) = place else {
            continue;
        };
        if tensors.len() != widths.len() {
            return Err(Error::mismatch(AttentionBackError::Tensors {
                count: tensors.len(),
            }));
        }
        for (tensor, width) in tensors.iter().zip(widths) {
            TensorDesc::new(DType::F32, [held.at.rows, width]).check_bytes(tensor.byte_len())?;
        }
    }
    Ok(())
}

/// `own`, each sequence's contribution to the gradient of what its step wrote, added to `places`' where one is: the first
/// written, each next added. Gives those for the places that hold none, to be put there once all is encoded.
fn reader_adds<B: AddGradient>(
    backend: &B,
    batch: &mut B::Batch,
    places: &mut [Option<Vec<B::Buffer>>],
    own: Steps<B>,
) -> Result<Installs<B>> {
    let mut installs = Vec::with_capacity(own.len());
    for (place, own) in places.iter_mut().zip(own) {
        match place {
            None => installs.push(Some(own)),
            Some(sum) => {
                for (sum, own) in sum.iter_mut().zip(&own) {
                    backend.add_gradient(batch, own, sum)?;
                }
                installs.push(None);
            }
        }
    }
    Ok(installs)
}

/// The gradients of the keys and values a step wrote, of all its sequences, `steps` rows each, joined: each sequence's readers'
/// sum in `places`, with the writer's `own` added last, in new memory; zeros where neither has any. None if no sequence has any.
fn writer_total<B: AddGradient + CopyRows>(
    backend: &B,
    batch: &mut B::Batch,
    places: Option<&[Option<Vec<B::Buffer>>]>,
    own: Option<Steps<B>>,
    (steps, widths): (&[usize], [usize; 2]),
) -> Result<Option<[B::Buffer; 2]>> {
    let count = steps.len();
    let readers = |n: usize| places.and_then(|places| places[n].as_ref());
    let own: Vec<Option<Vec<B::Buffer>>> = match own {
        Some(own) => own.into_iter().map(Some).collect(),
        None => (0..count).map(|_| None).collect(),
    };
    if (0..count).all(|n| readers(n).is_none() && own[n].is_none()) {
        return Ok(None);
    }
    let total: usize = steps.iter().sum();
    let mut joined = Vec::with_capacity(2);
    for (tensor, width) in widths.into_iter().enumerate() {
        let mut made = Vec::with_capacity(count);
        for (n, &rows) in steps.iter().enumerate() {
            let desc = TensorDesc::new(DType::F32, [rows, width]);
            made.push(match (readers(n), &own[n]) {
                (Some(sum), Some(own)) => {
                    let mut sum_and_own = backend.alloc_unset(&desc)?;
                    let from = [CacheRows {
                        buffer: &sum[tensor],
                        start: 0,
                        rows,
                    }];
                    backend.copy_rows(batch, width * 4, &from, &mut sum_and_own)?;
                    backend.add_gradient(batch, &own[tensor], &mut sum_and_own)?;
                    Some(sum_and_own)
                }
                (None, None) => Some(backend.alloc(&desc)?),
                _ => None,
            });
        }
        let mut from = Vec::with_capacity(count);
        for (n, &rows) in steps.iter().enumerate() {
            let buffer = made[n]
                .as_ref()
                .or_else(|| readers(n).map(|sum| &sum[tensor]))
                .or_else(|| own[n].as_ref().map(|own| &own[tensor]))
                .ok_or_else(|| Error::mismatch(AttentionBackError::Written))?;
            from.push(CacheRows {
                buffer,
                start: 0,
                rows,
            });
        }
        let mut out = backend.alloc_unset(&TensorDesc::new(DType::F32, [total, width]))?;
        backend.copy_rows(batch, width * 4, &from, &mut out)?;
        joined.push(out);
    }
    let [keys, values]: [B::Buffer; 2] = joined.try_into().map_err(|joined: Vec<_>| {
        Error::mismatch(AttentionBackError::KeyValues {
            count: joined.len(),
        })
    })?;
    Ok(Some([keys, values]))
}

/// Each sequence's gradient of what its step wrote.
type Steps<B> = Vec<<Rows as StateBack<B>>::Written>;

/// The gradients of a step's keys and values, of all its sequences.
type KeysAndValues<B> = [<B as Backend>::Buffer; 2];

/// Each sequence's gradient of what its step wrote, for a place that holds none.
type Installs<B> = Vec<Option<<Rows as StateBack<B>>::Written>>;

/// The rows a sequence read: those kept, then the step's.
fn held_rows<B: Backend>(sequence: &KeyedRows<'_, B>) -> usize {
    sequence.keys.iter().map(|rows| rows.rows).sum()
}

/// Of each sequence's keys' and values' gradients of the rows it read, `held`, those of its step's rows, its last, in new memory.
fn step_rows<B: CopyRows>(
    backend: &B,
    batch: &mut B::Batch,
    keyed: &[KeyedRows<'_, B>],
    held: &[[B::Buffer; 2]],
    widths: [usize; 2],
) -> Result<Steps<B>> {
    let mut steps = Vec::with_capacity(held.len());
    for (sequence, grads) in keyed.iter().zip(held) {
        let (all, step) = (held_rows(sequence), sequence.rows);
        let start = all
            .checked_sub(step)
            .ok_or_else(|| Error::mismatch(AttentionBackError::Step { step, all }))?;
        let mut own = Vec::with_capacity(2);
        for (grads, width) in grads.iter().zip(widths) {
            let mut out = backend.alloc_unset(&TensorDesc::new(DType::F32, [step, width]))?;
            let from = [CacheRows {
                buffer: grads,
                start,
                rows: step,
            }];
            backend.copy_rows(batch, width * 4, &from, &mut out)?;
            own.push(out);
        }
        steps.push(own);
    }
    Ok(steps)
}

/// Each sequence's gradients of the keys and values of every row it read.
type HeldGrads<B> = Vec<[<B as Backend>::Buffer; 2]>;

/// Marks, in each sequence's gradient of what it keeps, the chunks `given` names, once all that added to them has succeeded.
fn mark_given<B: Backend>(kept: Option<&mut [Option<KeptGradRows<B>>]>, given: Vec<Vec<Place>>) {
    let all = kept.into_iter().flat_map(|kept| kept.iter_mut());
    for (kept, given) in all.zip(given) {
        if let Some(kept) = kept {
            kept.given(&given);
        }
    }
}

/// What a read reads with: its settings, its sources' and its combining.
type Reads<'a, B, S> = (
    &'a AttendParams,
    (&'a <S as Sources>::Params, &'a Combining<'a, B>),
);

/// What the read's backward gives the rows read.
struct HeldRead<B: Backend> {
    /// The gradient of the queries.
    dqueries: B::Buffer,
    /// Each sequence's of the keys and values its step wrote, if asked.
    own: Option<Steps<B>>,
    /// The places of the chunks each sequence's gradient of what it keeps was added to.
    given: Vec<Vec<Place>>,
}

/// The read's backward, as [`read_back`], from its `saved` queries and norms and `dread`, and what it gives the rows read: the
/// gradient of the queries; each sequence's of the keys and values its step wrote, if `keyed_asked`; and those of the kept rows it
/// read, as `effect` says, added to `kept_grads`, if given.
fn read_held<B: AttendBack<S> + AddGradient + CopyRows, S: Sources>(
    backend: &B,
    batch: &mut B::Batch,
    (reads, saved, dread): (Reads<'_, B, S>, [&B::Buffer; 2], &B::Buffer),
    (effect, keyed): (Effect, &[KeyedRows<'_, B>]),
    (keyed_asked, kept_grads): (bool, Option<KeptGrads<'_, B, Rows>>),
) -> Result<HeldRead<B>> {
    let asked = keyed_asked || kept_grads.is_some();
    let (dqueries, held) = read_back(backend, batch, reads, saved, keyed, dread, asked)?;
    let mut given = Vec::new();
    if let (Some(held), Some(kept_grads)) = (&held, kept_grads) {
        let reading = (effect, reads.1.0);
        given = kept_adds::<B, S>(backend, batch, (reading, keyed), held, kept_grads)?;
    }
    let widths = reads.0.widths()?;
    let own = match (keyed_asked, held) {
        (true, Some(held)) => {
            let kv = [widths.keys, widths.values];
            Some(step_rows(backend, batch, keyed, &held, kv)?)
        }
        _ => None,
    };
    Ok(HeldRead {
        dqueries,
        own,
        given,
    })
}

/// The read's backward, of what it read (`keyed`), its `saved` queries and norms and `dread`: the gradient of the queries, and, if
/// `keyed_asked`, each sequence's of the keys and values of every row it read.
fn read_back<B: AttendBack<S> + CopyRows, S: Sources>(
    backend: &B,
    batch: &mut B::Batch,
    (p, (reading, combining)): (&AttendParams, (&S::Params, &Combining<'_, B>)),
    saved: [&B::Buffer; 2],
    keyed: &[KeyedRows<'_, B>],
    dread: &B::Buffer,
    keyed_asked: bool,
) -> Result<(B::Buffer, Option<HeldGrads<B>>)> {
    let widths = p.widths()?;
    let rows = TensorDesc::count_rows(DType::F32, widths.read, dread.byte_len())?;
    let f32s = |rows: usize, width: usize| {
        backend.alloc_unset(&TensorDesc::new(DType::F32, [rows, width]))
    };
    let mut dqueries = f32s(rows, widths.queries)?;
    let mut held = Vec::new();
    if keyed_asked {
        for sequence in keyed {
            let rows = held_rows(sequence);
            held.push([f32s(rows, widths.keys)?, f32s(rows, widths.values)?]);
        }
    }
    let sequences = if keyed_asked {
        let asked = held.iter_mut().map(|[keys, values]| KeyedGradients {
            keys: Some(Contribution::written(keys)),
            values: Some(Contribution::written(values)),
        });
        asked.collect()
    } else {
        let none = keyed.iter().map(|_| KeyedGradients {
            keys: None,
            values: None,
        });
        none.collect()
    };
    let gradients = AttendGradients {
        queries: Some(Contribution::written(&mut dqueries)),
        sequences,
    };
    backend.attend_back(batch, p, reading, combining, saved, keyed, dread, gradients)?;
    Ok((dqueries, keyed_asked.then_some(held)))
}

/// Adds each sequence's keys' and values' gradients of the kept rows it read, of `held`, every row it held, to its gradient of what
/// it keeps, if it has one, as [`kept_read`] says; gives the places of the chunks each sequence's were added to.
fn kept_adds<B: CopyRows + AddGradient, S: Sources>(
    backend: &B,
    batch: &mut B::Batch,
    ((effect, reading), keyed): ((Effect, &S::Params), &[KeyedRows<'_, B>]),
    held: &[[B::Buffer; 2]],
    kept: &mut [Option<KeptGradRows<B>>],
) -> Result<Vec<Vec<Place>>> {
    if kept.len() != keyed.len() {
        return Err(Error::contract(AttentionBackError::Kept {
            actual: kept.len(),
            expected: keyed.len(),
        }));
    }
    let mut given = Vec::with_capacity(kept.len());
    for ((sequence, [keys, values]), kept) in keyed.iter().zip(held).zip(kept) {
        let Some(kept) = kept else {
            given.push(Vec::new());
            continue;
        };
        let held = held_rows(sequence);
        let step = Place {
            start: sequence.start,
            rows: sequence.rows,
        };
        let mut added = Vec::new();
        for read in kept_read::<S>(reading, effect, (sequence.first, held), step)? {
            let (rows, offset) = ((read.start, read.len()), read.start - sequence.first);
            for place in kept.add(backend, batch, rows, (&[keys, values], offset))? {
                if !added.contains(&place) {
                    added.push(place);
                }
            }
        }
        given.push(added);
    }
    Ok(given)
}

/// The places of the kept rows that the rows of `step` read under `reading`, of `held` rows held from place `first`, in order, each
/// once: all held rows are kept rows of a layer that reads only those (`ReadsKept`), and those before the step's of one that reads
/// its step's too.
fn kept_read<S: Sources>(
    reading: &S::Params,
    effect: Effect,
    (first, held): (usize, usize),
    step: Place,
) -> Result<Vec<Range<usize>>> {
    let end = first + held;
    let kept_end = if effect == Effect::ReadsKept {
        end
    } else {
        end.checked_sub(step.rows).ok_or_else(|| {
            Error::mismatch(AttentionBackError::Step {
                step: step.rows,
                all: held,
            })
        })?
    };
    let mut reads = Vec::new();
    for row in 0..step.rows {
        S::reads(reading, step.start + row, &mut reads);
    }
    let mut kept: Vec<Range<usize>> = (reads.into_iter())
        .map(|range| range.start.max(first)..range.end.min(kept_end))
        .filter(|range| !range.is_empty())
        .collect();
    kept.sort_by_key(|range| range.start);
    let mut merged: Vec<Range<usize>> = Vec::with_capacity(kept.len());
    for range in kept {
        match merged.last_mut() {
            Some(last) if range.start <= last.end => last.end = last.end.max(range.end),
            _ => merged.push(range),
        }
    }
    Ok(merged)
}

#[cfg(test)]
mod tests {
    use rheon_backend_cpu::{Backend, Buffer};
    use rheon_core::ir::Effect;
    use std::{num::NonZeroUsize, ops::Range};

    use rheon_layers::attn::{
        Sources,
        sources::{All, Window},
    };
    use rheon_states::Place;

    use super::{inside, kept_read};

    /// The first row and each row itself.
    struct FirstAndOwn;

    impl Sources for FirstAndOwn {
        type Params = ();

        fn reads((): &(), place: usize, out: &mut Vec<Range<usize>>) {
            out.extend([0..1, place..place + 1]);
        }

        fn window((): &()) -> Option<NonZeroUsize> {
            None
        }

        fn read_the_step((): &()) -> bool {
            true
        }
    }

    #[test]
    fn the_kept_rows_read_are_those_the_steps_rows_reach() {
        // Kept rows 1 and 2, then a step of three rows from 3.
        let step = Place { start: 3, rows: 3 };
        let read =
            |window: usize| kept_read::<Window>(&window, Effect::Writes, (1, 5), step).unwrap();
        assert_eq!(read(3), [Range { start: 1, end: 3 }]);
        // Row 1 is held but no row reads it.
        assert_eq!(read(2), [Range { start: 2, end: 3 }]);
        assert_eq!(read(1), []);
        // A layer that reads only kept rows, three from 0, from rows of its step at 3 and 4.
        let step = Place { start: 3, rows: 2 };
        assert_eq!(
            kept_read::<All>(&(), Effect::ReadsKept, (0, 3), step).unwrap(),
            [Range { start: 0, end: 3 }]
        );
        assert_eq!(
            kept_read::<Window>(&2, Effect::ReadsKept, (0, 3), step).unwrap(),
            [Range { start: 2, end: 3 }]
        );
        // Rows that read the first kept row and themselves: none of the rows between.
        let step = Place { start: 6, rows: 2 };
        assert_eq!(
            kept_read::<FirstAndOwn>(&(), Effect::Writes, (0, 8), step).unwrap(),
            [Range { start: 0, end: 1 }]
        );
    }

    #[test]
    fn keys_and_values_are_asked_only_where_their_gradients_go() {
        let none: Option<&[Option<Vec<Buffer>>]> = None;
        let empty = [None];
        let given = [Some(Vec::new())];
        // A writer training its queries alone: the read's backward, no keys or values.
        assert_eq!(
            inside::<Backend>([true, false], Effect::Writes, none),
            (true, false)
        );
        assert_eq!(
            inside::<Backend>([true, false], Effect::Writes, Some(&empty)),
            (true, false)
        );
        // Its readers gave it some, or a term of its keys or values trains.
        assert_eq!(
            inside::<Backend>([false, false], Effect::Writes, Some(&given)),
            (true, true)
        );
        assert_eq!(
            inside::<Backend>([false, true], Effect::Writes, none),
            (true, true)
        );
        // A reader: keys and values only where it is given a place.
        assert_eq!(
            inside::<Backend>([true, false], Effect::ReadsStep, none),
            (true, false)
        );
        assert_eq!(
            inside::<Backend>([false, false], Effect::ReadsStep, Some(&empty)),
            (true, true)
        );
        assert_eq!(
            inside::<Backend>([false, false], Effect::ReadsKept, none),
            (false, false)
        );
    }
}
