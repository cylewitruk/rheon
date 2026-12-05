use std::{fmt, marker::PhantomData, sync::Arc};

use rheon_core::{
    Backend, DeviceBuffer as _, Error, QuantFormat, Result, TensorDesc,
    ir::{Effect, StepShape},
};
use rheon_layers_attn::{
    Attend, AttendParams, Combine, Rotate, RotateParams, Softmax, Sources, Span, sources::All,
};
use rheon_layers_base::{NormParams, RmsNormOnce};
use rheon_states::{Held, State};

use crate::{Grouped, Keys, KeysCx, Mixer};

/// Attention, made of choices:
///
/// | | Choice | Ready-made |
/// | ---- | ---- | ---- |
/// | `K` | [`Keys`]: how queries, keys and values are made, and what is kept | [`Grouped`] |
/// | `A` | [`Sources`]: which rows a row reads | [`All`], [`Window`](rheon_layers_attn::sources::Window), [`Chunk`](rheon_layers_attn::sources::Chunk) |
/// | `C` | [`Combine`]: how scores become weights | [`Softmax`], [`Sink`](rheon_layers_attn::Sink) |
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
    /// Of the sources.
    pub sources: A,
    /// Of the combine.
    pub combine: C,
    /// Of the norms.
    pub norms: N,
    /// Of the rotation.
    pub rotation: R,
}

/// Weights of [`Attention`].
#[derive(Debug)]
pub struct AttentionWeights<K, C, N, R> {
    /// Of the keys.
    pub keys: K,
    /// Of the combine.
    pub combine: C,
    /// Of the norms.
    pub norms: N,
    /// Of the rotation.
    pub rotation: R,
}

impl<B, Q, K, A, C, N, R> Mixer<B, Q> for Attention<K, A, C, N, R>
where
    B: Attend<A>,
    Q: QuantFormat,
    K: Keys<B, Q>,
    A: Sources,
    C: Combine<B>,
    N: HeadNorms<B>,
    R: Rotation<B>,
{
    type Params = AttentionParams<A::Params, C::Params, N::Params, R::Params>;
    type State = K::State;
    type Weights = AttentionWeights<K::Weights, C::Weights, N::Weights, R::Weights>;

    fn check(
        params: &Self::Params,
        weights: &Self::Weights,
        state: &<K::State as State<B>>::Params,
        effect: Effect,
    ) -> Result<()> {
        let window = A::window(&params.sources);
        params.attend.widths()?;
        if effect == Effect::ReadsKept && A::read_the_step(&params.sources) {
            return Err(Error::InvalidConfig(
                "a layer that reads rows of a step that it has no access to".into(),
            ));
        }
        K::check(&params.attend, &weights.keys, state, window, effect)
    }

    fn encode(
        backend: &B,
        batch: &mut B::Batch,
        params: &Self::Params,
        weights: &Self::Weights,
        _: StepShape,
        x: &B::Buffer,
        states: &mut [Held<'_, B, Self::State>],
        out: &mut B::Buffer,
    ) -> Result<()> {
        let p = &params.attend;
        let rows = TensorDesc::count_rows(p.dtype, params.hidden, x.byte_len())?;
        let spans: Vec<Span> = states
            .iter()
            .map(|held| Span {
                start: held.at.start,
                rows: held.at.rows,
            })
            .collect();
        let cx = KeysCx {
            backend,
            params: p,
            hidden: params.hidden,
            rows,
            spans: &spans,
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
            let sizes = RotateParams {
                dtype: p.dtype,
                heads,
                dim: p.key,
                rotated: R::rotated(&params.rotation, p.key),
            };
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
        let (queries, carried) = K::make(&cx, batch, &weights.keys, x, states, norm, rotate)?;
        let mut read = cx.alloc(p.widths()?.read)?;
        let combining = C::combining(&params.combine, &weights.combine);
        let keyed = K::keyed(states)?;
        backend.attend(
            batch,
            p,
            &params.sources,
            &combining,
            &queries,
            &keyed,
            &mut read,
        )?;
        K::output(&cx, batch, &weights.keys, carried, &read, out)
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
        let weight = match which {
            Which::Queries => &weights.queries,
            Which::Keys => &weights.keys,
            Which::Values => return Ok(heads),
        };
        let params = NormParams {
            dtype: attend.dtype,
            width: attend.key,
            eps,
        };
        let rows = TensorDesc::count_rows(attend.dtype, attend.key, heads.byte_len())?;
        let mut out = backend.alloc(&params.rows(rows))?;
        backend.rms_norm_once(batch, &params, Some(weight), &heads, &mut out)?;
        Ok(out)
    }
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
