//! A resolved spec made into a decoder: each part sharing its declaration's weights, and its routed experts, if it has them, made of
//! their catalog and their store.

use std::{borrow::Cow, convert::Infallible, marker::PhantomData, sync::Arc};

use rheon_core::{Activations, Error, QuantFormat, Result, TableRows, TensorSource};
use rheon_layers::{
    base::{Linear, load::Loader},
    residual::{Residual, ResidualKind},
};
use rheon_mixers::Mixer;

use super::{
    Choices, Desc, ExpertsOn, InMemory, LoadCx, LoadEnds, LoadFeed, LoadMixer, LoadShortcut,
    LoadTokens, LoadedDeclaration, OpenTables, Resolved, SpecState, TokenPartOf, load,
};
use crate::{
    Decoder, Ends, Feed, Layout, Loaded, Model, NoDraft, NoExperts, Part, TokenPart, Work,
    part_number,
};

/// The model that a spec of choices `C` describes, its weights stored in format `Q`, its token parts' tables in memory or of rows `H`
/// that the host gathers. Its settings are the resolved spec, shared with whoever runs it, whose layout each step borrows, and what
/// loading found of it ([`Running`]).
pub struct Described<C, Q, H = Infallible>(PhantomData<Kinds<C, Q, H>>);

/// [`Described`]'s choices, format and rows, as a type.
type Kinds<C, Q, H> = fn() -> (C, Q, H);

/// The settings a model composed in code runs with: its resolved spec, and what loading found, the token parts whose tables' rows the
/// host gathers.
pub struct Running<C: Choices> {
    resolved: Arc<Resolved<C>>,
    /// Those parts, by number, in order.
    from_host: Vec<u16>,
}

impl<C: Choices> Running<C> {
    /// The resolved spec.
    pub const fn resolved(&self) -> &Arc<Resolved<C>> {
        &self.resolved
    }

    /// Whether token part `part` reads rows of its tables that the host gathers.
    pub fn rows_from_host(&self, part: u16) -> bool {
        self.from_host.binary_search(&part).is_ok()
    }
}

/// Of `resolved`, its tables read into memory.
impl<C: Choices> From<Arc<Resolved<C>>> for Running<C> {
    fn from(resolved: Arc<Resolved<C>>) -> Self {
        Self {
            resolved,
            from_host: Vec::new(),
        }
    }
}

impl<C: Choices> Clone for Running<C> {
    fn clone(&self) -> Self {
        Self {
            resolved: Arc::clone(&self.resolved),
            from_host: self.from_host.clone(),
        }
    }
}

impl<C, Q, H> Model for Described<C, Q, H>
where
    C: Choices<Shortcut: ResidualKind>,
    Q: QuantFormat,
    H: TableRows,
{
    type Config = Running<C>;
    type Quant = Q;
    type Mixer = C::Mixer;
    type Feed = C::Feed;
    type Tokens = TokenPartOf<C, H>;
    type Shortcut = C::Shortcut;
    type Ends = C::Ends;
    type Join = C::Join;

    fn layout(config: &Running<C>) -> Result<Layout> {
        Ok(config.resolved.layout().clone())
    }

    fn layout_ref(config: &Running<C>) -> Result<Cow<'_, Layout>> {
        Ok(Cow::Borrowed(config.resolved.layout()))
    }

    fn ends(config: &Running<C>) -> &[u32] {
        config.resolved.stops()
    }

    /// The trunk's rows, which its routers read, once their type is known: a spec is built typed.
    fn rows(config: &Running<C>) -> Option<Activations> {
        config.resolved.activations().ok()
    }

    fn rows_from_host(config: &Running<C>, part: u16) -> bool {
        config.rows_from_host(part)
    }

    fn declared(config: &Running<C>) -> &[u32] {
        config.resolved.declared()
    }
}

/// The decoder that a spec of choices `C` describes on backend `B`, its weights in format `Q`, its routed experts, if it has them, of a
/// store `S`, its token parts' tables in memory or of rows `H` that the host gathers.
pub type Built<C, B, Q, S, H = Infallible> = Decoder<Described<C, Q, H>, B, PartOf<C, B, Q, S>>;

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
    C: Choices<Join = NoDraft, Shortcut: ResidualKind>,
    C::Experts: ExpertsOn<B, Q, (), Input = (), Part = NoExperts>,
    B: Linear<Q> + Residual<C::Shortcut>,
    Q: QuantFormat,
    T: TensorSource,
    C::Mixer: Mixer<B, Q>,
    C::Feed: Feed<B, Q>,
    C::Ends: Ends<B, Q>,
    TokenPartOf<C, Infallible>: TokenPart<B, Q, SpecState<C, B, Q>>,
    Desc<C::Mixer>: LoadMixer<B, Q, C::Mixer>,
    Desc<C::Feed>: LoadFeed<B, Q, C::Feed>,
    Desc<C::Tokens>: LoadTokens<B, Q, SpecState<C, B, Q>, TokenPartOf<C, Infallible>, Infallible>,
    Desc<C::Shortcut>: LoadShortcut<B, Q, C::Shortcut>,
    Desc<C::Ends>: LoadEnds<B, Q, C::Ends>,
{
    build_with(resolved, backend, format, source, ())
}

/// The decoder that `resolved` describes, on `backend`, its weights read from `source` in `format`, its routed experts made of
/// `experts` as their choice says ([`ExpertsOn`]): nothing for a model without them, their catalog and store for one with them, which
/// must hold what it describes. Each
/// declaration is loaded once, and every part that runs it shares its weights and those of its entry into the streams. The decoder's
/// settings are `resolved`, its rows' type known, held once by `Arc`, and its token parts' tables are read into memory.
///
/// It builds a model without a layer that guesses.
pub fn build_with<C, B, Q, S, T>(
    resolved: Resolved<C>,
    backend: Arc<B>,
    format: &Q,
    source: &T,
    experts: <C::Experts as ExpertsOn<B, Q, S>>::Input,
) -> Result<Built<C, B, Q, S>>
where
    C: Choices<Join = NoDraft, Shortcut: ResidualKind>,
    C::Experts: ExpertsOn<B, Q, S>,
    B: Linear<Q> + Residual<C::Shortcut>,
    Q: QuantFormat,
    T: TensorSource,
    C::Mixer: Mixer<B, Q>,
    C::Feed: Feed<B, Q>,
    C::Ends: Ends<B, Q>,
    TokenPartOf<C, Infallible>: TokenPart<B, Q, SpecState<C, B, Q>>,
    Desc<C::Mixer>: LoadMixer<B, Q, C::Mixer>,
    Desc<C::Feed>: LoadFeed<B, Q, C::Feed>,
    Desc<C::Tokens>: LoadTokens<B, Q, SpecState<C, B, Q>, TokenPartOf<C, Infallible>, Infallible>,
    Desc<C::Shortcut>: LoadShortcut<B, Q, C::Shortcut>,
    Desc<C::Ends>: LoadEnds<B, Q, C::Ends>,
{
    let resolved = Arc::new(resolved.typed(format, source)?);
    build_shared(resolved, backend, format, source, experts, &InMemory)
}

/// The same of `resolved`, its rows' type known ([`Resolved::typed`]), shared with whoever else holds it; its token parts' tables'
/// rows those `open` opens, which the host gathers, else read into memory.
pub fn build_shared<C, B, Q, S, T, O>(
    resolved: Arc<Resolved<C>>,
    backend: Arc<B>,
    format: &Q,
    source: &T,
    experts: <C::Experts as ExpertsOn<B, Q, S>>::Input,
    open: &O,
) -> Result<Built<C, B, Q, S, O::Rows>>
where
    C: Choices<Join = NoDraft, Shortcut: ResidualKind>,
    C::Experts: ExpertsOn<B, Q, S>,
    B: Linear<Q> + Residual<C::Shortcut>,
    Q: QuantFormat,
    T: TensorSource,
    O: OpenTables,
    C::Mixer: Mixer<B, Q>,
    C::Feed: Feed<B, Q>,
    C::Ends: Ends<B, Q>,
    TokenPartOf<C, O::Rows>: TokenPart<B, Q, SpecState<C, B, Q>>,
    Desc<C::Mixer>: LoadMixer<B, Q, C::Mixer>,
    Desc<C::Feed>: LoadFeed<B, Q, C::Feed>,
    Desc<C::Tokens>: LoadTokens<B, Q, SpecState<C, B, Q>, TokenPartOf<C, O::Rows>, O::Rows>,
    Desc<C::Shortcut>: LoadShortcut<B, Q, C::Shortcut>,
    Desc<C::Ends>: LoadEnds<B, Q, C::Ends>,
{
    // The experts are what the spec describes before anything is uploaded.
    C::Experts::check(&resolved, &experts)?;
    let spec = load(&resolved, &*backend, format, source, open)?;

    // The experts' part, of the rows the rest is loaded for.
    let reads = Loader {
        backend: &*backend,
        format,
        source,
    };
    let cx = LoadCx::new(reads, spec.dtype, resolved.hidden());
    let experts = C::Experts::part(&resolved, experts, &cx)?;

    // Each declaration's weights once, and the entry's, for every part that runs it to share; a token part enters the streams by none.
    let declarations: Vec<_> = (spec.declarations.into_iter())
        .map(|declaration| match declaration {
            LoadedDeclaration::Mixer(params, weights, entry) => (
                Work::Mixer((params, Arc::new(weights))),
                Some(Arc::new(entry)),
            ),
            LoadedDeclaration::Feed(params, weights, entry) => (
                Work::Feed((params, Arc::new(weights))),
                Some(Arc::new(entry)),
            ),
            LoadedDeclaration::Experts(beside, entry) => {
                let beside = beside.map(|(params, weights)| (params, Arc::new(weights)));
                (Work::Experts(0, beside), Some(Arc::new(entry)))
            }
            LoadedDeclaration::Tokens((params, weights), from_host) => {
                (Work::Tokens((params, Arc::new(weights), from_host)), None)
            }
        })
        .collect();

    let runs = resolved.layout().iter().zip(resolved.declared());
    let mut parts = Vec::with_capacity(resolved.layout().len());
    let mut from_host = Vec::new();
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
            (Work::Tokens(used), Work::Tokens((params, weights, hosted))) => {
                if *hosted {
                    from_host.push(part_number(at)?);
                }
                Work::Tokens((*used, params.clone(), Arc::clone(weights)))
            }
            _ => {
                return Err(Error::InvalidConfig(format!(
                    "part {at} of another kind than declaration {declared}"
                )));
            }
        };
        parts.push(Part {
            work,
            shortcut: entry.as_ref().map(Arc::clone),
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
    let running = Running {
        resolved,
        from_host,
    };
    Decoder::with_experts(backend, running, loaded, experts)
}
