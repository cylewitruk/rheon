use std::{cell::RefCell, fmt, marker::PhantomData, sync::Arc};

use rheon_core::{
    Backend, Batch as _, DeviceBuffer as _, Error, QuantFormat, Result, TensorDesc,
    ir::{Effect, Passing, StepShape},
};
use rheon_layers::{
    attn::{
        AttendParams, Channels, Combine, Pairs, Rotate, RotateParams, Softmax, Span, sources::All,
    },
    base::{NormParams, RmsNormOnce, SlotVisit, Term, within},
};
use rheon_states::{Held, State};

use crate::{
    Grouped, Keys, KeysCx, KeysSlots, Passed, Reading, ReadingSlots, TokenMixer, TokenMixerLayer,
    TokenMixerSlots, UsedStates, one_use, one_use_mut, passes_nothing,
};

/// Invalid attention access.
#[derive(Debug, thiserror::Error)]
pub enum AttentionError {
    /// The layer cannot access the requested rows.
    #[error("a layer that reads rows of a step that it has no access to")]
    MissingAccess,
}

/// Attention, made of choices:
///
/// | | Choice | Ready-made |
/// | ---- | ---- | ---- |
/// | `K` | [`Keys`]: how queries, keys and values are made, and what is kept | [`Grouped`] |
/// | `A` | [`Reading`]: which rows a row reads | any [`Sources`](rheon_layers::attn::Sources): [`All`], [`Window`](rheon_layers::attn::sources::Window), [`Chunk`](rheon_layers::attn::sources::Chunk); [`Indexed`](crate::Indexed) |
/// | `C` | [`Combine`]: how scores become weights | [`Softmax`], [`Sink`](rheon_layers::attn::Sink) |
/// | `N` | [`HeadNorms`]: norms of heads | [`NoNorms`] |
/// | `R` | [`Rotation`]: how places get into heads | [`Rotary`], [`NoRotation`] |
pub struct Attention<K = Grouped, A = All, C = Softmax, N = NoNorms, R = Rotary>(
    PhantomData<(K, A, C, N, R)>,
);

/// Sizes and settings of [`Attention`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AttentionParams<A, C, N, R> {
    /// Width of a row of activations.
    pub hidden: usize,
    /// Sizes of heads, and the scale of scores.
    pub attend: AttendParams,
    /// Of the reading.
    pub reading: A,
    /// Of the combine.
    pub combine: C,
    /// Of the norms.
    pub norms: N,
    /// Of the rotation.
    pub rotation: R,
    /// Places that a row is turned past its own: 0, or 1 for a layer whose row `p` stands for a pair of row `p` and the token after it.
    pub shift: usize,
}

/// Weights of [`Attention`].
#[derive(Debug)]
pub struct AttentionWeights<K, C, N, R, A = ()> {
    /// Of the keys.
    pub keys: K,
    /// Of the reading.
    pub reading: A,
    /// Of the combine.
    pub combine: C,
    /// Of the norms.
    pub norms: N,
    /// Of the rotation.
    pub rotation: R,
}

/// Something for each of [`Attention`]'s choices that has products, such as their terms.
#[derive(Clone, Copy, Debug, Default)]
pub struct AttentionTerms<K, A> {
    /// Of the keys.
    pub keys: K,
    /// Of the reading.
    pub reading: A,
}

impl<B, Q, K, A, C, N, R> TokenMixer<B, Q> for Attention<K, A, C, N, R>
where
    B: Backend,
    Q: QuantFormat,
    K: Keys<B, Q>,
    A: Reading<B, Q>,
    C: Combine<B>,
    N: HeadNorms<B>,
    R: Rotation<B>,
{
    type Params = AttentionParams<A::Params, C::Params, N::Params, R::Params>;
    type State = A::State<K::State>;
    type Weights = AttentionWeights<K::Weights, C::Weights, N::Weights, R::Weights, A::Weights>;
    type Terms<T: Send + Sync> = AttentionTerms<K::Terms<T>, A::Terms<T>>;

    fn borrow<T: Send + Sync>(terms: &Self::Terms<T>) -> Self::Terms<&T> {
        AttentionTerms {
            keys: K::borrow(&terms.keys),
            reading: A::borrow(&terms.reading),
        }
    }

    fn check_terms<T: Term<B>>(
        backend: &B,
        (_, weights): (&Self::Params, &Self::Weights),
        terms: &Self::Terms<T::Record>,
        effects: &[Effect],
    ) -> Result<()> {
        let &effect = one_use(effects)?;
        K::check_terms::<T>(backend, &weights.keys, &terms.keys, effect)?;
        A::check_terms::<T>(backend, &weights.reading, &terms.reading)
    }

    fn check(
        params: &Self::Params,
        weights: &Self::Weights,
        states: &[(&<Self::State as State<B>>::Params, Effect)],
        passing: Passing,
    ) -> Result<()> {
        let &(state, effect) = one_use(states)?;
        passes_nothing(passing)?;
        let window = A::window(&params.reading);
        params.attend.widths()?;
        if effect == Effect::ReadsKept && A::read_the_step(&params.reading) {
            return Err(Error::contract(AttentionError::MissingAccess));
        }
        A::check::<K::State>(
            &params.attend,
            &params.reading,
            &weights.reading,
            state,
            effect,
        )?;
        let keys = A::keys_state::<K::State>(state);
        K::check(&params.attend, &weights.keys, keys, window, effect)
    }

    fn encode<T: Term<B>>(
        backend: &B,
        batch: &mut B::Batch,
        params: &Self::Params,
        (weights, terms, keep): TokenMixerLayer<'_, '_, '_, B, Q, Self, T>,
        _: StepShape,
        x: &B::Buffer,
        states: UsedStates<'_, '_, B, Self::State>,
        _: &mut Passed<'_, B>,
        out: &mut B::Buffer,
    ) -> Result<()> {
        let states = one_use_mut(states)?;
        let p = &params.attend;
        let rows = TensorDesc::count_rows(p.dtype, params.hidden, x.byte_len())?;
        let spans = KeysCx::<B>::spans(states, params.shift);
        // What its keys' terms keep, staged until all of the layer is encoded.
        let staged = keep.map(|keep| RefCell::new(keep.borrow().staged()));
        let cx = KeysCx {
            backend,
            params: p,
            hidden: params.hidden,
            rows,
            spans: &spans,
            shift: params.shift,
            keep: staged.as_ref(),
            kept: None,
        };
        let norm = |batch: &mut B::Batch, which, heads: B::Buffer| {
            N::norm(
                backend,
                batch,
                p,
                &params.norms,
                &weights.norms,
                which,
                heads,
            )
        };
        let rotate = |batch: &mut B::Batch, heads, buffer: B::Buffer| {
            let sizes = rotate_params::<B, R>(p, &params.rotation, heads);
            R::rotate(
                backend,
                batch,
                &sizes,
                &params.rotation,
                &weights.rotation,
                &spans,
                buffer,
            )
        };
        let make = |batch: &mut B::Batch, states: &mut [Held<'_, B, K::State>]| {
            K::make::<T>(
                &cx,
                batch,
                (&weights.keys, &terms.keys),
                x,
                states,
                norm,
                rotate,
            )
        };
        let mut read = cx.alloc(p.widths()?.read)?;
        let combining = C::combining(&params.combine, &weights.combine);
        // All of it, its keeping included, or none.
        batch.atomically(|batch| {
            let carried = A::read::<K, T>(
                &cx,
                batch,
                &params.reading,
                (&weights.reading, &terms.reading),
                &combining,
                x,
                states,
                make,
                &mut read,
            )?;
            K::output::<T>(
                &cx,
                batch,
                (&weights.keys, &terms.keys),
                carried,
                &read,
                out,
            )?;
            match (keep, staged.as_ref()) {
                (Some(keep), Some(staged)) => {
                    let empty = staged.borrow().staged();
                    keep.borrow_mut().merge(staged.replace(empty))
                }
                _ => Ok(()),
            }
        })
    }
}

/// Heads that are normed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Which {
    /// Queries.
    Queries,
    /// Keys.
    Keys,
    /// Values.
    Values,
}

impl Which {
    /// The name of the keys' slot of their product.
    pub const fn slot(self) -> &'static str {
        match self {
            Self::Queries => "queries",
            Self::Keys => "keys",
            Self::Values => "values",
        }
    }
}

/// Norms of heads, before their rotation.
pub trait HeadNorms<B: Backend>: 'static {
    /// Settings.
    type Params: Clone + fmt::Debug + PartialEq + Send + Sync;
    /// What a layer keeps for them.
    type Weights: Send + Sync;

    /// The heads `heads`, normed. They are given back as they are if there is nothing to do.
    fn norm(
        backend: &B,
        batch: &mut B::Batch,
        attend: &AttendParams,
        params: &Self::Params,
        weights: &Self::Weights,
        which: Which,
        heads: B::Buffer,
    ) -> Result<B::Buffer>;
}

/// No norms.
#[derive(Clone, Copy, Debug)]
pub struct NoNorms;

impl<B: Backend> HeadNorms<B> for NoNorms {
    type Params = ();
    type Weights = ();

    fn norm(
        _: &B,
        _: &mut B::Batch,
        _: &AttendParams,
        (): &(),
        (): &(),
        _: Which,
        heads: B::Buffer,
    ) -> Result<B::Buffer> {
        Ok(heads)
    }
}

/// RMS norms of each query and key head, with a weight each, rounded once: `T(h / sqrt(mean(h²) + eps) · weight)`. Values aren't
/// normed. Qwen3.5's.
#[derive(Clone, Copy, Debug)]
pub struct RmsHeads;

/// Weights of [`RmsHeads`]: `f32`, one per channel of a head.
#[derive(Debug)]
pub struct RmsHeadsWeights<B: Backend> {
    /// Of query heads.
    pub queries: B::Buffer,
    /// Of key heads.
    pub keys: B::Buffer,
}

impl<B: RmsNormOnce> HeadNorms<B> for RmsHeads {
    /// The norms' epsilon.
    type Params = f32;
    type Weights = RmsHeadsWeights<B>;

    fn norm(
        backend: &B,
        batch: &mut B::Batch,
        attend: &AttendParams,
        &eps: &f32,
        weights: &Self::Weights,
        which: Which,
        heads: B::Buffer,
    ) -> Result<B::Buffer> {
        let normed = rms_heads(backend, batch, (attend, eps), weights, which, &heads)?;
        Ok(normed.unwrap_or(heads))
    }
}

/// The weight of [`RmsHeads`]' `which` heads, and the norm's sizes, if it norms them.
pub fn rms_heads_norm<'w, B: Backend>(
    (attend, eps): (&AttendParams, f32),
    weights: &'w RmsHeadsWeights<B>,
    which: Which,
) -> Option<(&'w B::Buffer, NormParams)> {
    let weight = match which {
        Which::Queries => &weights.queries,
        Which::Keys => &weights.keys,
        Which::Values => return None,
    };
    let params = NormParams {
        dtype: attend.dtype,
        width: attend.key,
        eps,
    };
    Some((weight, params))
}

/// [`RmsHeads`]' `which` heads normed into new memory, or none if it doesn't norm them.
pub fn rms_heads<B: RmsNormOnce>(
    backend: &B,
    batch: &mut B::Batch,
    norm: (&AttendParams, f32),
    weights: &RmsHeadsWeights<B>,
    which: Which,
    heads: &B::Buffer,
) -> Result<Option<B::Buffer>> {
    let Some((weight, params)) = rms_heads_norm(norm, weights, which) else {
        return Ok(None);
    };
    let rows = TensorDesc::count_rows(params.dtype, params.width, heads.byte_len())?;
    let mut out = backend.alloc(&params.rows(rows))?;
    backend.rms_norm_once(batch, &params, Some(weight), heads, &mut out)?;
    Ok(Some(out))
}

/// How the place of a row gets into its queries and keys.
pub trait Rotation<B: Backend>: 'static {
    /// Settings.
    type Params: Clone + fmt::Debug + PartialEq + Send + Sync;
    /// What a layer keeps for it.
    type Weights: Send + Sync;

    /// How many of a head's `dim` channels turn.
    fn rotated(params: &Self::Params, dim: usize) -> usize {
        let _ = params;
        dim
    }

    /// The heads `heads`, rotated. They are given back as they are if there is nothing to do.
    fn rotate(
        backend: &B,
        batch: &mut B::Batch,
        sizes: &RotateParams,
        params: &Self::Params,
        weights: &Self::Weights,
        spans: &[Span],
        heads: B::Buffer,
    ) -> Result<B::Buffer>;
}

/// [`Rotate`], with a table of frequencies that layers may share.
#[derive(Clone, Copy, Debug)]
pub struct Rotary;

impl<B: Rotate> Rotation<B> for Rotary {
    type Params = ();
    /// `f32`, one per pair of channels.
    type Weights = Arc<B::Buffer>;

    fn rotate(
        backend: &B,
        batch: &mut B::Batch,
        sizes: &RotateParams,
        (): &(),
        table: &Arc<B::Buffer>,
        spans: &[Span],
        heads: B::Buffer,
    ) -> Result<B::Buffer> {
        rotated(backend, batch, sizes, table, spans, &heads)
    }
}

/// [`Rotary`] of the first channels of each head alone: as many as the setting says. Qwen3.5's.
#[derive(Clone, Copy, Debug)]
pub struct PartialRotary;

impl<B: Rotate> Rotation<B> for PartialRotary {
    /// Channels of a head that turn.
    type Params = usize;
    /// `f32`, one per pair of the channels that turn.
    type Weights = Arc<B::Buffer>;

    fn rotated(&channels: &usize, _: usize) -> usize {
        channels
    }

    fn rotate(
        backend: &B,
        batch: &mut B::Batch,
        sizes: &RotateParams,
        _: &usize,
        table: &Arc<B::Buffer>,
        spans: &[Span],
        heads: B::Buffer,
    ) -> Result<B::Buffer> {
        rotated(backend, batch, sizes, table, spans, &heads)
    }
}

/// The sizes of a rotation of `heads` heads of attention of sizes `p`, by rotation `R` of settings `rotation`.
pub fn rotate_params<B: Backend, R: Rotation<B>>(
    p: &AttendParams,
    rotation: &R::Params,
    heads: usize,
) -> RotateParams {
    RotateParams {
        dtype: p.dtype,
        heads,
        dim: p.key,
        rotated: R::rotated(rotation, p.key),
        stride: 1,
        channels: Channels::First,
        pairs: Pairs::Halves,
    }
}

/// `heads` rotated by `table`, in new memory.
fn rotated<B: Rotate>(
    backend: &B,
    batch: &mut B::Batch,
    sizes: &RotateParams,
    table: &B::Buffer,
    spans: &[Span],
    heads: &B::Buffer,
) -> Result<B::Buffer> {
    let rows = spans.iter().map(|s| s.rows).sum();
    let desc = TensorDesc::new(sizes.dtype, [rows, sizes.heads * sizes.dim]);
    let mut out = backend.alloc(&desc)?;
    backend.rotate(batch, sizes, table, spans, heads, &mut out)?;
    Ok(out)
}

/// No rotation.
#[derive(Clone, Copy, Debug)]
pub struct NoRotation;

impl<B: Backend> Rotation<B> for NoRotation {
    type Params = ();
    type Weights = ();

    fn rotate(
        _: &B,
        _: &mut B::Batch,
        _: &RotateParams,
        (): &(),
        (): &(),
        _: &[Span],
        heads: B::Buffer,
    ) -> Result<B::Buffer> {
        Ok(heads)
    }
}

impl<B, Q, K, A, C, N, R> TokenMixerSlots<B, Q> for Attention<K, A, C, N, R>
where
    B: Backend,
    Q: QuantFormat,
    K: KeysSlots<B, Q>,
    A: ReadingSlots<B, Q>,
    C: Combine<B>,
    N: HeadNorms<B>,
    R: Rotation<B>,
{
    /// Its keys' under `keys`, its reading's under `reading`.
    fn slots<T: Send + Sync>(
        (_, weights): (&Self::Params, &Self::Weights),
        terms: &mut Self::Terms<T>,
        effects: &[Effect],
        visit: &mut impl SlotVisit<T>,
    ) -> Result<()> {
        let &effect = one_use(effects)?;
        K::slots(
            &weights.keys,
            &mut terms.keys,
            effect,
            &mut within("keys", visit),
        )?;
        A::slots(
            &weights.reading,
            &mut terms.reading,
            &mut within("reading", visit),
        )
    }
}
