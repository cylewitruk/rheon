//! A resolved spec made into a decoder: each part sharing its declaration's weights, and its routed experts, if it has them, made of
//! their catalog and their store.

use std::{borrow::Cow, convert::Infallible, marker::PhantomData, sync::Arc};

use rheon_core::{
    Activations, Backend, DType, Error, QuantFormat, RecordArithmetic, Result, TableRows,
    TensorSource, ir::StepShape,
};
use rheon_layers::{
    base::{Linear, load::Loader},
    residual::{MixReads, Residual, ResidualKind, Streams as _},
};
use rheon_mixers::TokenMixer;

use super::{
    Choices, Declaration, Desc, DescribesEnds as _, DescribesShortcut, DraftKind,
    ExpertsChoice as _, ExpertsOn, InMemory, LoadCx, LoadEnds, LoadFeed, LoadJoin,
    LoadJoinShortcut, LoadOn, LoadShortcut, LoadTokenMixer, LoadTokens, LoadedDeclaration,
    OpenTables, Resolved, TokenPartOf, load,
};
use crate::{
    Decoder, DraftJoin, DraftLayout, Ends, Feed, Layout, Loaded, LoadedDraft, Model, NoExperts,
    Part, ProductsOf, TokenPart, Work, part_number,
};

/// Part and declaration mismatches when assembling a resolved spec.
#[derive(Debug, thiserror::Error)]
pub enum AssemblyError {
    /// A records-only declaration cannot be run.
    #[error("part {at} runs declaration {declared}, of experts' records alone")]
    Records {
        /// Part index.
        at: usize,
        /// Model declaration.
        declared: u32,
    },
    /// The part and declaration have different kinds.
    #[error("part {at} of another kind than declaration {declared}")]
    Kind {
        /// Part index.
        at: usize,
        /// Model declaration.
        declared: u32,
    },
}

/// The model that a spec of choices `C` describes, its weights stored in format `Q`, its token parts' tables in memory or of rows `H`
/// that the host gathers. Its settings are the resolved spec, shared with whoever runs it, whose layout each step borrows, and what
/// loading found of it ([`Running`]).
pub struct Described<C, Q, H = Infallible>(PhantomData<Kinds<C, Q, H>>);

/// [`Described`]'s choices, format and rows, as a type.
type Kinds<C, Q, H> = fn() -> (C, Q, H);

/// The settings a model composed in code runs with: its resolved spec; worked out once of its descriptions, which of its parts' mixes
/// its residual reads and which parts of experts take the feed beside them into their sum; and what loading found, the token parts
/// whose tables' rows the host gathers.
pub struct Running<C: Choices> {
    resolved: Arc<Resolved<C>>,
    reads: MixReads,
    /// Those parts of experts, by key, in order.
    in_sum: Vec<u16>,
    /// Those token parts, by number, in order.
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

    /// Whether the feed beside the experts numbered `key` is a term of their sum: where they weigh their own picks.
    pub fn shared_in_sum(&self, key: u16) -> bool {
        self.in_sum.binary_search(&key).is_ok()
    }
}

/// Of `resolved`, its tables read into memory.
impl<C> From<Arc<Resolved<C>>> for Running<C>
where
    C: Choices<Shortcut: ResidualKind>,
    Desc<C::Shortcut>: DescribesShortcut<C::Shortcut>,
{
    fn from(resolved: Arc<Resolved<C>>) -> Self {
        // Which mixes are read is the arithmetic's, whatever the rows' type, which a spec not yet typed doesn't know.
        let rows = resolved.rows().unwrap_or(DType::F32);
        let settings = resolved.shortcut().params(rows, resolved.hidden());

        // A feed beside experts is a term of their sum exactly where they weigh their own picks, as the decoder requires.
        let mut in_sum: Vec<u16> = (resolved.every_declaration())
            .filter_map(|declaration| match declaration {
                Declaration::Experts(declared) => Some(declared),
                _ => None,
            })
            .filter(|declared| declared.beside.is_some() && C::Experts::weighs(&declared.piece))
            .map(|declared| declared.key)
            .collect();
        in_sum.sort_unstable();

        Self {
            reads: settings.mix_reads(),
            in_sum,
            resolved,
            from_host: Vec::new(),
        }
    }
}

impl<C: Choices> Clone for Running<C> {
    fn clone(&self) -> Self {
        Self {
            resolved: Arc::clone(&self.resolved),
            reads: self.reads,
            in_sum: self.in_sum.clone(),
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
    type TokenMixer = C::TokenMixer;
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

    fn draft(config: &Running<C>) -> Result<Option<DraftLayout>> {
        Ok(config.resolved.draft().map(|draft| draft.layout().clone()))
    }

    fn draft_ref(config: &Running<C>) -> Result<Option<Cow<'_, DraftLayout>>> {
        Ok((config.resolved.draft()).map(|draft| Cow::Borrowed(draft.layout())))
    }

    fn ends(config: &Running<C>) -> &[u32] {
        config.resolved.stops()
    }

    fn mix_reads(config: &Running<C>) -> MixReads {
        config.reads
    }

    fn shared_in_sum(config: &Running<C>, layer: u16) -> bool {
        config.shared_in_sum(layer)
    }

    /// As its descriptions choose them ([`Resolved::arithmetic`]), whatever the step's shape.
    fn arithmetic(config: &Running<C>, _: StepShape, of: ProductsOf) -> RecordArithmetic {
        config.resolved.arithmetic(of)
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

/// The decoder that `resolved` describes, without routed experts, on `backend`, its weights read from `source`
/// in `format`, as [`build_with`] makes it.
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
    C: Choices<Shortcut: ResidualKind>,
    C::Experts: ExpertsOn<B, Q, (), Input = (), Part = NoExperts>,
    C::Join: DraftJoin<B, Q>,
    B: Linear<Q> + Residual<C::Shortcut> + Residual<DraftKind<C>>,
    Q: QuantFormat,
    T: TensorSource,
    C::TokenMixer: TokenMixer<B, Q>,
    C::Feed: Feed<B, Q>,
    C::Ends: Ends<B, Q>,
    TokenPartOf<C, Infallible>: TokenPart<B, Q>,
    Desc<C::TokenMixer>: LoadTokenMixer<B, Q, C::TokenMixer>,
    Desc<C::Feed>: LoadFeed<B, Q, C::Feed>,
    Desc<C::Tokens>: LoadTokens<B, Q, TokenPartOf<C, Infallible>, Infallible>,
    Desc<C::Shortcut>: LoadShortcut<B, Q, C::Shortcut>,
    Desc<C::Ends>: LoadEnds<B, Q, C::Ends>,
    Desc<C::Join>: LoadJoin<B, Q, C::Join> + LoadJoinShortcut<B, Q, C::Join, C::Shortcut>,
{
    build_with(resolved, backend, format, source, ())
}

/// The decoder that `resolved` describes, on `backend`, its weights read from `source` in `format`, its routed experts made of
/// `experts` as their choice says ([`ExpertsOn`]): nothing for a model without them, their catalog and store for one with them, which
/// must hold what it describes, and which their way of running must run ([`ExpertsOn::runs`]). Each
/// declaration is loaded once, and every part that runs it shares its weights and those of its entry into the streams. The decoder's
/// settings are `resolved`, its rows' type known, held once by `Arc`, and its token parts' tables are read into memory. Its layer that
/// guesses, if it has one, is loaded as its join says ([`LoadJoin`]), after the trunk. No other device is open for it, so a piece that
/// names one fails.
pub fn build_with<C, B, Q, S, T>(
    resolved: Resolved<C>,
    backend: Arc<B>,
    format: &Q,
    source: &T,
    experts: <C::Experts as ExpertsOn<B, Q, S>>::Input,
) -> Result<Built<C, B, Q, S>>
where
    C: Choices<Shortcut: ResidualKind>,
    C::Experts: ExpertsOn<B, Q, S>,
    C::Join: DraftJoin<B, Q>,
    B: Linear<Q> + Residual<C::Shortcut> + Residual<DraftKind<C>>,
    Q: QuantFormat,
    T: TensorSource,
    C::TokenMixer: TokenMixer<B, Q>,
    C::Feed: Feed<B, Q>,
    C::Ends: Ends<B, Q>,
    TokenPartOf<C, Infallible>: TokenPart<B, Q>,
    Desc<C::TokenMixer>: LoadTokenMixer<B, Q, C::TokenMixer>,
    Desc<C::Feed>: LoadFeed<B, Q, C::Feed>,
    Desc<C::Tokens>: LoadTokens<B, Q, TokenPartOf<C, Infallible>, Infallible>,
    Desc<C::Shortcut>: LoadShortcut<B, Q, C::Shortcut>,
    Desc<C::Ends>: LoadEnds<B, Q, C::Ends>,
    Desc<C::Join>: LoadJoin<B, Q, C::Join> + LoadJoinShortcut<B, Q, C::Join, C::Shortcut>,
{
    let resolved = Arc::new(resolved.typed(format, source)?);
    // Built alone, it runs every expert itself.
    C::Experts::runs(&resolved)?;
    build_shared(resolved, backend, format, source, experts, &InMemory)
}

/// The same of `resolved`, its rows' type known ([`Resolved::typed`]), shared with whoever else holds it, its layer that guesses too, if
/// it has one; its token parts' tables' rows those `open` opens, which the host gathers, else read into memory. Whether their way of
/// running runs its experts is the caller's to ask, of those it runs ([`ExpertsOn::runs`] for all of them). The devices that its pieces
/// [name](super::Named::devices) have to be open beside the backend that it is loaded `on`, until the decoder has gone.
pub fn build_shared<'a, C, B, Q, S, T, O>(
    resolved: Arc<Resolved<C>>,
    on: impl Into<LoadOn<'a, B>>,
    format: &Q,
    source: &T,
    experts: <C::Experts as ExpertsOn<B, Q, S>>::Input,
    open: &O,
) -> Result<Built<C, B, Q, S, O::Rows>>
where
    C: Choices<Shortcut: ResidualKind>,
    C::Experts: ExpertsOn<B, Q, S>,
    C::Join: DraftJoin<B, Q>,
    B: Linear<Q> + Residual<C::Shortcut> + Residual<DraftKind<C>>,
    Q: QuantFormat,
    T: TensorSource,
    O: OpenTables,
    C::TokenMixer: TokenMixer<B, Q>,
    C::Feed: Feed<B, Q>,
    C::Ends: Ends<B, Q>,
    TokenPartOf<C, O::Rows>: TokenPart<B, Q>,
    Desc<C::TokenMixer>: LoadTokenMixer<B, Q, C::TokenMixer>,
    Desc<C::Feed>: LoadFeed<B, Q, C::Feed>,
    Desc<C::Tokens>: LoadTokens<B, Q, TokenPartOf<C, O::Rows>, O::Rows>,
    Desc<C::Shortcut>: LoadShortcut<B, Q, C::Shortcut>,
    Desc<C::Ends>: LoadEnds<B, Q, C::Ends>,
    Desc<C::Join>: LoadJoin<B, Q, C::Join> + LoadJoinShortcut<B, Q, C::Join, C::Shortcut>,
{
    // The experts are what the spec describes before the decoder's weights are uploaded.
    C::Experts::check(&resolved, &experts, resolved.ends().vocab())?;
    let on = on.into();
    let spec = load(&resolved, &on, format, source, open)?;

    // The experts' part, of the rows the rest is loaded for.
    let reads = Loader {
        backend: &*on.backend,
        format,
        source,
    };
    let cx = LoadCx::new(reads, spec.dtype, resolved.hidden()).beside(&on);
    let experts = C::Experts::part(&resolved, experts, &cx)?;

    // Each declaration's weights once, and the entry's, for every part that runs it to share; the layer that guesses' after the trunk's.
    let mut from_host = Vec::new();
    let runs = (resolved.layout(), resolved.declared());
    let parts = parts_of(spec.declarations, runs, 0, &mut from_host)?;
    let draft = match (spec.draft, resolved.draft()) {
        (Some(loaded), Some(draft)) => {
            let runs = (&draft.layout().parts, draft.declared());
            let first = resolved.layout().len();
            Some(LoadedDraft {
                states: loaded.states,
                parts: parts_of(loaded.declarations, runs, first, &mut from_host)?,
                shortcut: loaded.shortcut,
                join: loaded.join,
                last: loaded.last,
            })
        }
        _ => None,
    };

    let loaded = Loaded {
        states: spec.states,
        parts,
        shortcut: spec.shortcut,
        last: spec.last,
        ends: spec.ends,
        draft,
    };
    let running = Running {
        from_host,
        ..Running::from(resolved)
    };
    Decoder::with_experts(on.backend, running, loaded, experts)
}

/// The parts of `layout`, numbered from `first`, each running its declaration of `declarations` as `declared` says and sharing its
/// weights and those of its entry into streams joined as `K`; the token parts whose tables' rows the host gathers are added to
/// `from_host`.
#[expect(clippy::type_complexity, reason = "the decoder's parts")]
fn parts_of<C, B, Q, H, K>(
    declarations: Vec<LoadedDeclaration<C, B, Q, H, K>>,
    (layout, declared): (&Layout, &[u32]),
    first: usize,
    from_host: &mut Vec<u16>,
) -> Result<Vec<Part<Described<C, Q, H>, B, K>>>
where
    C: Choices<Shortcut: ResidualKind>,
    B: Backend,
    Q: QuantFormat,
    H: TableRows,
    K: ResidualKind,
    C::TokenMixer: TokenMixer<B, Q>,
    C::Feed: Feed<B, Q>,
    TokenPartOf<C, H>: TokenPart<B, Q>,
{
    // A token part enters the streams by none; experts declared for their records alone keep their place, and no part runs them.
    let declarations: Vec<_> = (declarations.into_iter())
        .map(|declaration| match declaration {
            LoadedDeclaration::TokenMixer(params, weights, entry) => Some((
                Work::TokenMixer((params, Arc::new(weights))),
                Some(Arc::new(entry)),
            )),
            LoadedDeclaration::Feed(params, weights, entry) => Some((
                Work::Feed((params, Arc::new(weights))),
                Some(Arc::new(entry)),
            )),
            LoadedDeclaration::Experts(beside, entry) => {
                let beside = beside.map(|(params, weights)| (params, Arc::new(weights)));
                Some((Work::Experts(0, beside), Some(Arc::new(entry))))
            }
            LoadedDeclaration::Tokens((params, weights), from_host) => {
                Some((Work::Tokens((params, Arc::new(weights), from_host)), None))
            }
            LoadedDeclaration::Records => None,
        })
        .collect();

    let mut parts = Vec::with_capacity(layout.len());
    for (at, (work, &declared)) in layout.iter().zip(declared).enumerate() {
        let at = first + at;
        let Some((declaration, entry)) = &declarations[declared as usize] else {
            return Err(Error::contract(AssemblyError::Records { at, declared }));
        };
        let work = match (work, declaration) {
            (Work::TokenMixer(uses), Work::TokenMixer((params, weights))) => {
                Work::TokenMixer((uses.clone(), params.clone(), Arc::clone(weights)))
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
                return Err(Error::contract(AssemblyError::Kind { at, declared }));
            }
        };
        parts.push(Part {
            work,
            shortcut: entry.as_ref().map(Arc::clone),
        });
    }
    Ok(parts)
}
