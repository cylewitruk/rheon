//! A resolved spec made into a decoder: each part sharing its declaration's weights, and its routed experts, if it has them, made of
//! their catalog and their store.

use std::{borrow::Cow, marker::PhantomData, sync::Arc};

use rheon_core::{Activations, Error, QuantFormat, Result, TensorSource};
use rheon_layers::{
    base::{Linear, load::Loader},
    residual::{Residual, ResidualKind},
};
use rheon_mixers::Mixer;

use super::{
    Choices, Desc, ExpertsOn, LoadCx, LoadEnds, LoadFeed, LoadMixer, LoadShortcut,
    LoadedDeclaration, Resolved, load,
};
use crate::{
    Decoder, Ends, Feed, Layout, Loaded, Model, Never, NoDraft, NoExperts, NoTokens, Part, Work,
};

/// The model that a spec of choices `C` describes, its weights stored in format `Q`. Its settings are the resolved spec, shared with
/// whoever runs it, whose layout each step borrows.
pub struct Described<C, Q>(PhantomData<fn() -> (C, Q)>);

impl<C, Q> Model for Described<C, Q>
where
    C: Choices<Shortcut: ResidualKind>,
    Q: QuantFormat,
{
    type Config = Arc<Resolved<C>>;
    type Quant = Q;
    type Mixer = C::Mixer;
    type Feed = C::Feed;
    type Tokens = C::Tokens;
    type Shortcut = C::Shortcut;
    type Ends = C::Ends;
    type Join = C::Join;

    fn layout(config: &Arc<Resolved<C>>) -> Result<Layout> {
        Ok(config.layout().clone())
    }

    fn layout_ref(config: &Arc<Resolved<C>>) -> Result<Cow<'_, Layout>> {
        Ok(Cow::Borrowed(config.layout()))
    }

    fn ends(config: &Arc<Resolved<C>>) -> &[u32] {
        config.stops()
    }

    /// The trunk's rows, which its routers read, once their type is known: a spec is built typed.
    fn rows(config: &Arc<Resolved<C>>) -> Option<Activations> {
        config.activations().ok()
    }

    fn declared(config: &Arc<Resolved<C>>) -> &[u32] {
        config.declared()
    }
}

/// The decoder that a spec of choices `C` describes on backend `B`, its weights in format `Q`, its routed experts, if it has them, of a
/// store `S`.
pub type Built<C, B, Q, S> = Decoder<Described<C, Q>, B, PartOf<C, B, Q, S>>;

/// The decoder's part of routed experts that choices `C` make on `B` of weights in `Q` and a store `S`.
type PartOf<C, B, Q, S> = <<C as Choices>::Experts as ExpertsOn<B, Q, S>>::Part;

/// The decoder that `resolved` describes, without routed experts, on `backend`, its weights read from `source` in `format`, as
/// [`build_with`] makes it.
///
/// A model with routed experts is built of them, which this doesn't take:
///
/// ```compile_fail,E0271
/// use std::sync::Arc;
///
/// use rheon_backend_cpu::Backend;
/// use rheon_core::{Dense, Result, TensorSource};
/// use rheon_decoder::{
///     Gated, NoDraft, NoTokens, Table,
///     spec::{Composed, Resolved, RoutedExperts, build},
/// };
/// use rheon_layers::{
///     moe::{Best, OfScores, Parted, Softmax, Swiglu},
///     residual::Plain,
/// };
/// use rheon_mixers::Attention;
///
/// type Experts = RoutedExperts<Swiglu, Parted<Softmax, Best, OfScores>>;
/// type Routed = Composed<Attention, Gated, Plain, Table, NoTokens, NoDraft, Experts>;
///
/// fn built(resolved: Resolved<Routed>, source: &impl TensorSource) -> Result<()> {
///     build(resolved, Arc::new(Backend::new()), &Dense, source).map(drop)
/// }
/// ```
pub fn build<C, B, Q, T>(
    resolved: Resolved<C>,
    backend: Arc<B>,
    format: &Q,
    source: &T,
) -> Result<Decoder<Described<C, Q>, B>>
where
    C: Choices<Tokens = NoTokens, Join = NoDraft, Shortcut: ResidualKind>,
    C::Experts: ExpertsOn<B, Q, (), Input = (), Part = NoExperts>,
    B: Linear<Q> + Residual<C::Shortcut>,
    Q: QuantFormat,
    T: TensorSource,
    C::Mixer: Mixer<B, Q>,
    C::Feed: Feed<B, Q>,
    C::Ends: Ends<B, Q>,
    Desc<C::Mixer>: LoadMixer<B, Q, C::Mixer>,
    Desc<C::Feed>: LoadFeed<B, Q, C::Feed>,
    Desc<C::Shortcut>: LoadShortcut<B, Q, C::Shortcut>,
    Desc<C::Ends>: LoadEnds<B, Q, C::Ends>,
{
    build_with(resolved, backend, format, source, ())
}

/// The decoder that `resolved` describes, on `backend`, its weights read from `source` in `format`, its routed experts made of
/// `experts` as their choice says ([`ExpertsOn`]): nothing for a model without them, their catalog and store for one with them, which
/// must hold what it describes. Each
/// declaration is loaded once, and every part that runs it shares its weights and those of its entry into the streams. The decoder's
/// settings are `resolved`, its rows' type known, held once by `Arc`.
///
/// It builds a model without parts of tokens or a layer that guesses.
pub fn build_with<C, B, Q, S, T>(
    resolved: Resolved<C>,
    backend: Arc<B>,
    format: &Q,
    source: &T,
    experts: <C::Experts as ExpertsOn<B, Q, S>>::Input,
) -> Result<Built<C, B, Q, S>>
where
    C: Choices<Tokens = NoTokens, Join = NoDraft, Shortcut: ResidualKind>,
    C::Experts: ExpertsOn<B, Q, S>,
    B: Linear<Q> + Residual<C::Shortcut>,
    Q: QuantFormat,
    T: TensorSource,
    C::Mixer: Mixer<B, Q>,
    C::Feed: Feed<B, Q>,
    C::Ends: Ends<B, Q>,
    Desc<C::Mixer>: LoadMixer<B, Q, C::Mixer>,
    Desc<C::Feed>: LoadFeed<B, Q, C::Feed>,
    Desc<C::Shortcut>: LoadShortcut<B, Q, C::Shortcut>,
    Desc<C::Ends>: LoadEnds<B, Q, C::Ends>,
{
    let resolved = Arc::new(resolved.typed(format, source)?);
    build_shared(resolved, backend, format, source, experts)
}

/// The same of `resolved`, its rows' type known ([`Resolved::typed`]), shared with whoever else holds it.
pub fn build_shared<C, B, Q, S, T>(
    resolved: Arc<Resolved<C>>,
    backend: Arc<B>,
    format: &Q,
    source: &T,
    experts: <C::Experts as ExpertsOn<B, Q, S>>::Input,
) -> Result<Built<C, B, Q, S>>
where
    C: Choices<Tokens = NoTokens, Join = NoDraft, Shortcut: ResidualKind>,
    C::Experts: ExpertsOn<B, Q, S>,
    B: Linear<Q> + Residual<C::Shortcut>,
    Q: QuantFormat,
    T: TensorSource,
    C::Mixer: Mixer<B, Q>,
    C::Feed: Feed<B, Q>,
    C::Ends: Ends<B, Q>,
    Desc<C::Mixer>: LoadMixer<B, Q, C::Mixer>,
    Desc<C::Feed>: LoadFeed<B, Q, C::Feed>,
    Desc<C::Shortcut>: LoadShortcut<B, Q, C::Shortcut>,
    Desc<C::Ends>: LoadEnds<B, Q, C::Ends>,
{
    // The experts are what the spec describes before anything is uploaded.
    C::Experts::check(&resolved, &experts)?;
    let spec = load(&resolved, &*backend, format, source)?;

    // The experts' part, of the rows the rest is loaded for.
    let reads = Loader {
        backend: &*backend,
        format,
        source,
    };
    let cx = LoadCx::new(reads, spec.dtype, resolved.hidden());
    let experts = C::Experts::part(&resolved, experts, &cx)?;

    // Each declaration's weights once, and the entry's, for every part that runs it to share.
    let declarations: Vec<_> = (spec.declarations.into_iter())
        .map(|declaration| match declaration {
            LoadedDeclaration::Mixer(params, weights, entry) => (
                Work::<_, _, Never>::Mixer((params, Arc::new(weights))),
                Arc::new(entry),
            ),
            LoadedDeclaration::Feed(params, weights, entry) => {
                (Work::Feed((params, Arc::new(weights))), Arc::new(entry))
            }
            LoadedDeclaration::Experts(beside, entry) => {
                let beside = beside.map(|(params, weights)| (params, Arc::new(weights)));
                (Work::Experts(0, beside), Arc::new(entry))
            }
        })
        .collect();

    let runs = resolved.layout().iter().zip(resolved.declared());
    let mut parts = Vec::with_capacity(resolved.layout().len());
    for (at, (work, &declared)) in runs.enumerate() {
        let (declaration, entry) = &declarations[declared as usize];
        let work = match (work, declaration) {
            (Work::Mixer(uses), Work::Mixer((params, weights))) => {
                Work::Mixer((uses.clone(), params.clone(), Arc::clone(weights)))
            }
            (Work::Feed(()), Work::Feed((params, weights))) => {
                Work::Feed((params.clone(), Arc::clone(weights)))
            }
            (Work::Experts(key, _), Work::Experts(_, beside)) => {
                let beside = beside.as_ref();
                let beside = beside.map(|(params, weights)| (params.clone(), Arc::clone(weights)));
                Work::Experts(*key, beside)
            }
            _ => {
                return Err(Error::InvalidConfig(format!(
                    "part {at} of another kind than declaration {declared}"
                )));
            }
        };
        parts.push(Part {
            work,
            shortcut: Some(Arc::clone(entry)),
        });
    }

    let loaded = Loaded {
        states: spec.states,
        parts,
        shortcut: spec.shortcut,
        last: spec.last,
        ends: spec.ends,
        draft: None,
    };
    Decoder::with_experts(backend, resolved, loaded, experts)
}
