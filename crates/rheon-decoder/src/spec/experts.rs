//! Routed experts in a spec: the choice of them, a part of them, how rows are routed to them, what is known of them before anything is
//! loaded, and the part of the decoder they make on a backend.

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
    marker::PhantomData,
    sync::Arc,
};

use rheon_core::{
    Activations, Backend, CombineOrder, DType, Error, Expert, ExpertArithmetic, ExpertCatalog,
    ExpertStore, Experts, LayerNames, QuantFormat, RecordArithmetic, Result, Set, TensorSource,
};
use rheon_layers::{
    base::{Add, Linear, load},
    ffn::SwigluParams,
    moe::{
        Best, Fused, MakeRouted, MoeCombine, MoeRouter, Normalize, OfScores, OfScoresParams,
        OnHost, Own, Packed, PackedRoutes, Parted, PartedParams, PartedWeights, Pick,
        ROUTER_EPSILON, RouteSteps, RouterParams, RouterWeights, Routes, RunsExperts, Score,
        Sigmoid, Swiglu, Table, Weigh, check_route_sizes, router_values,
    },
};

use super::{
    Choices, Declaration, DeclaredExperts, Desc, Describe, ExpertsDeclared, GatedSpec, LoadCx,
    Named, Resolved, joined,
};
use crate::{ExpertPart, Layout, Never, NoExperts, ProductsOf, Routed, Work};

/// Expert records, token tables and supported router settings.
#[derive(Debug, PartialEq, thiserror::Error)]
pub enum ExpertSpecError {
    /// The route accepts no selection bias.
    #[error("a bias to pick by, for a route that takes none")]
    Bias,
    /// The token table lacks whole rows of picks.
    #[error("a table of {entries} entries, for {vocab} tokens that pick {top} experts each")]
    Table {
        /// Available entries.
        entries: usize,
        /// Vocabulary size.
        vocab: usize,
        /// Picks per row.
        top: usize,
    },
    /// The table names an unknown expert.
    #[error("a table that picks expert {past} of {experts}")]
    Pick {
        /// Invalid expert index.
        past: u16,
        /// Expert count.
        experts: usize,
    },
    /// The fused route requires unrounded logits.
    #[error("the fused route with logits rounded to the rows' type")]
    RoundedLogits,
    /// The fused route requires unrounded weights.
    #[error("the fused route with weights rounded to the rows' type")]
    RoundedWeights,
    /// The fused route requires its kernel epsilon.
    #[error("the fused route with epsilon {actual}, expected {expected}")]
    Epsilon {
        /// Observed value.
        actual: f32,
        /// Required value.
        expected: f32,
    },
    /// Expert records cannot hold biases.
    #[error("experts have biased products, which an expert's record doesn't hold")]
    Biased,
    /// Stacking must be specified for the record.
    #[error("experts whose gate and up are stacked as laid out")]
    Layout,
}

/// What [`ExpertsChoice::Kind`] is for a model without routed experts.
#[derive(Debug)]
pub enum DenseKind {}

/// What [`ExpertsChoice::Kind`] is for a model with routed experts.
#[derive(Debug)]
pub enum RoutedKind {}

/// The slot of routed experts: whether a model has them, and how its rows are routed to them.
#[diagnostic::on_unimplemented(
    message = "`{Self}` isn't a choice of routed experts",
    label = "this doesn't implement `ExpertsChoice`",
    note = "`NoExperts` for a model without them, or `RoutedExperts<K, R, W, E>`: their kind, route and ways to run"
)]
pub trait ExpertsChoice: Describe {
    /// [`DenseKind`] or [`RoutedKind`].
    type Kind;
    /// How rows are routed, described by the spec ([`Spec::routes`](super::Spec::routes)); none for a model without experts.
    type Route: Describe;
    /// What each expert is: what a part's records are of; none for a model without experts.
    type Expert: Describe;

    /// The description of each expert of a part that `desc` describes.
    fn expert(desc: &Self::Description) -> &Desc<Self::Expert>;

    /// Whether experts that `desc` describes apply each pick's weight themselves, as [`Expert::weighs`] says of their settings: then a
    /// feed beside them is a term of their sum.
    fn weighs(desc: &Self::Description) -> bool;

    /// The weights that the matrices of a record of experts that `desc` describes use, as it chooses them
    /// ([`DescribesExpert::arithmetic`]): what a serving rank is told.
    fn arithmetic(desc: &Self::Description) -> RecordArithmetic;
}

impl ExpertsChoice for NoExperts {
    type Kind = DenseKind;
    type Route = Self;
    type Expert = Self;

    fn expert(desc: &Never) -> &Never {
        desc
    }

    fn weighs(desc: &Never) -> bool {
        match *desc {}
    }

    fn arithmetic(desc: &Never) -> RecordArithmetic {
        match *desc {}
    }
}

/// Routed experts of kind `K`, rows routed to them by `R`, run as `W` says where routes stay on the device, each block of them run as
/// `E` says: by the backend's own kernels ([`Own`]), or by parts for a kind of one's own ([`ByParts`](rheon_layers::moe::ByParts)).
/// One choice for the model. Experts run by parts land their routes on the host; their steps run on the backend:
///
/// ```
/// use rheon_backend_cpu::Backend;
/// use rheon_core::Dense;
/// use rheon_decoder::spec::{ExpertsOn, RoutedExperts};
/// use rheon_experts::Resident;
/// use rheon_layers::moe::{Best, ByParts, OfScores, OnHost, Parted, Softmax, Swiglu};
///
/// fn built<X: ExpertsOn<Backend, Dense, Resident<Backend>>>() {}
///
/// built::<RoutedExperts<Swiglu, Parted<Softmax, Best, OfScores>, OnHost, ByParts>>();
/// ```
///
/// What runs experts from routes that stay on the device, listed or started early, takes routes finished there, the fused one's
/// say:
///
/// ```
/// use rheon_backend_cpu::Backend;
/// use rheon_core::Dense;
/// use rheon_decoder::spec::{ExpertsOn, RoutedExperts};
/// use rheon_experts::Resident;
/// use rheon_layers::moe::{Early, Fused, Listed, Swiglu};
///
/// fn built<X: ExpertsOn<Backend, Dense, Resident<Backend>>>() {}
///
/// built::<RoutedExperts<Swiglu, Fused, Listed>>();
/// built::<RoutedExperts<Swiglu, Fused, Early>>();
/// ```
///
/// Not a route whose picks land on the host, listed:
///
/// ```compile_fail,E0277
/// use rheon_backend_cpu::Backend;
/// use rheon_core::Dense;
/// use rheon_decoder::spec::{ExpertsOn, RoutedExperts};
/// use rheon_experts::Resident;
/// use rheon_layers::moe::{Best, Listed, OfScores, Parted, Softmax, Swiglu};
///
/// fn built<X: ExpertsOn<Backend, Dense, Resident<Backend>>>() {}
///
/// built::<RoutedExperts<Swiglu, Parted<Softmax, Best, OfScores>, Listed>>();
/// ```
///
/// Or started early:
///
/// ```compile_fail,E0277
/// use rheon_backend_cpu::Backend;
/// use rheon_core::Dense;
/// use rheon_decoder::spec::{ExpertsOn, RoutedExperts};
/// use rheon_experts::Resident;
/// use rheon_layers::moe::{Best, Early, OfScores, Parted, Softmax, Swiglu};
///
/// fn built<X: ExpertsOn<Backend, Dense, Resident<Backend>>>() {}
///
/// built::<RoutedExperts<Swiglu, Parted<Softmax, Best, OfScores>, Early>>();
/// ```
///
/// And it runs the backend's own kernels, listed:
///
/// ```compile_fail,E0277
/// use rheon_backend_cpu::Backend;
/// use rheon_core::Dense;
/// use rheon_decoder::spec::{ExpertsOn, RoutedExperts};
/// use rheon_experts::Resident;
/// use rheon_layers::moe::{Best, ByParts, Listed, OfScores, Packed, Softmax, Swiglu};
///
/// fn built<X: ExpertsOn<Backend, Dense, Resident<Backend>>>() {}
///
/// built::<RoutedExperts<Swiglu, Packed<Softmax, Best, OfScores>, Listed, ByParts>>();
/// ```
///
/// Or started early:
///
/// ```compile_fail,E0277
/// use rheon_backend_cpu::Backend;
/// use rheon_core::Dense;
/// use rheon_decoder::spec::{ExpertsOn, RoutedExperts};
/// use rheon_experts::Resident;
/// use rheon_layers::moe::{ByParts, Early, Fused, Swiglu};
///
/// fn built<X: ExpertsOn<Backend, Dense, Resident<Backend>>>() {}
///
/// built::<RoutedExperts<Swiglu, Fused, Early, ByParts>>();
/// ```
pub struct RoutedExperts<K, R, W = OnHost, E = Own>(PhantomData<Picked<K, R, W, E>>);

/// [`RoutedExperts`]' choices, as a type.
type Picked<K, R, W, E> = fn() -> (K, R, W, E);

impl<K: Describe, R: Describe, W: 'static, E: 'static> Describe for RoutedExperts<K, R, W, E> {
    type Description = ExpertsSpec<Desc<K>>;
}

impl<K, R, W, E> ExpertsChoice for RoutedExperts<K, R, W, E>
where
    K: Expert + Describe,
    Desc<K>: DescribesExpert<K>,
    R: Describe,
    W: 'static,
    E: 'static,
{
    type Kind = RoutedKind;
    type Route = R;
    type Expert = K;

    fn expert(desc: &ExpertsSpec<Desc<K>>) -> &Desc<K> {
        &desc.expert
    }

    fn weighs(desc: &ExpertsSpec<Desc<K>>) -> bool {
        desc.expert.weighs()
    }

    fn arithmetic(desc: &ExpertsSpec<Desc<K>>) -> RecordArithmetic {
        desc.expert.arithmetic()
    }
}

/// A part of routed experts: each one's description, and how their records and their router are named under the part's name.
#[derive(Clone, Debug, PartialEq)]
pub struct ExpertsSpec<E> {
    /// Each expert's sizes and settings, and its matrices' names under its own.
    pub expert: E,
    /// What expert `e`'s name is under, as `{records}.{e}`.
    pub records: String,
    /// Their router.
    pub router: RouterSpec,
    /// Whether a checkpoint may lack every one of them, as a layer that guesses may.
    pub optional: bool,
}

impl<E> ExpertsSpec<E> {
    /// Experts of description `expert`, named `experts.{e}`, routed by a router named `gate` that is read as stored; required.
    pub fn new(expert: E) -> Self {
        Self {
            expert,
            records: "experts".into(),
            router: RouterSpec::default(),
            optional: false,
        }
    }
}

/// Its router's matrix: the only one that loading reads; the bias it picks by is read as it is stored, and the experts' records are the
/// catalog's.
impl<E> Named for ExpertsSpec<E> {
    fn names(&self, under: Option<&str>) -> Vec<String> {
        vec![joined(under, &self.router.name)]
    }
}

/// A part's router: its matrix's name, `[experts, hidden]`, how its weights are read, and the bias it picks by, if any.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RouterSpec {
    /// Its name, under the part's.
    pub name: String,
    /// Whether each weight is rounded to the rows' type, as a checkpoint of activations of that type holds it.
    pub rounded: bool,
    /// The name, under its own, of a bias added to the scores for the choice alone, `[experts]` in `f32`, read on the host; none for a
    /// router that picks by the scores alone.
    pub pick: Option<String>,
}

impl Default for RouterSpec {
    /// `gate`, read as stored, picking by the scores alone.
    fn default() -> Self {
        Self {
            name: "gate".into(),
            rounded: false,
            pick: None,
        }
    }
}

/// A part's router as the host reads it: its matrix, `[experts, hidden]` in `f32`, and the bias it picks by, `[experts]`, where its
/// description names one.
#[derive(Clone, Debug, PartialEq)]
pub struct HostRouter {
    /// Its matrix.
    pub matrix: Vec<f32>,
    /// The bias it picks by.
    pub pick: Option<Vec<f32>>,
}

/// How a model's rows are routed to its experts: how many experts each part has, how many a row picks, and the route's own settings.
#[derive(Clone, Debug, PartialEq)]
pub struct RoutesSpec<D> {
    /// Experts in each part.
    pub experts: usize,
    /// Experts a row picks.
    pub top: usize,
    /// The route's description.
    pub route: D,
}

/// A route apart from any backend: what it ranks experts by, its logits' type, and its settings for rows routed to `top` of `experts`,
/// which [`Routes`] takes as they are.
#[diagnostic::on_unimplemented(
    message = "`{Self}` has no settings of a spec's description",
    label = "this doesn't implement `RouteChoice`"
)]
pub trait RouteChoice: Describe {
    /// How it scores experts.
    type Score: Score;
    /// How it picks them.
    type Pick: Pick;
    /// Its settings.
    type Settings: Clone + fmt::Debug + PartialEq + Send + Sync;

    /// Whether it picks by a bias that its router names ([`RouterSpec::pick`]), besides the scores.
    const PICKS_BY_BIAS: bool;

    /// The type of its logits, as `desc` describes it, for rows of `rows`.
    fn logits(desc: &Self::Description, rows: DType) -> DType;

    /// Fails unless what its picks depend on, as `desc` describes them, picks for rows of `sizes`: asked once, before the decoder's
    /// weights are uploaded.
    fn check(desc: &Self::Description, sizes: PickSizes) -> Result<()>;

    /// What its picks depend on, as `desc` describes them and of the bias that its router names to pick by ([`RouterSpec::pick`]), if
    /// any. Fails for a bias where it takes none.
    fn pick(
        desc: &Self::Description,
        bias: Option<Vec<f32>>,
    ) -> Result<<Self::Pick as Pick>::Weights>;

    /// Its settings, as `desc` describes it, for rows `rows` routed to `top` of `experts` each.
    fn settings(
        desc: &Self::Description,
        rows: Activations,
        experts: usize,
        top: usize,
    ) -> Self::Settings;
}

/// How a route's weights are made on backend `B` of its router's matrix and what its picks depend on ([`RouteChoice::pick`]). A route
/// whose picks land on the host has them, the best by score or by a table of tokens:
///
/// ```
/// use rheon_backend_cpu::Backend;
/// use rheon_decoder::spec::RouteOn;
/// use rheon_layers::moe::{Best, OfScores, Parted, Softmax, Table};
///
/// fn weights<R: RouteOn<Backend>>() {}
///
/// weights::<Parted<Softmax, Best, OfScores>>();
/// weights::<Parted<Softmax, Table, OfScores>>();
/// ```
///
/// A packed route, finished on the device, picks the best by score alone:
///
/// ```compile_fail,E0277
/// use rheon_backend_cpu::Backend;
/// use rheon_decoder::spec::RouteOn;
/// use rheon_layers::moe::{OfScores, Packed, Softmax, Table};
///
/// fn weights<R: RouteOn<Backend>>() {}
///
/// weights::<Packed<Softmax, Table, OfScores>>();
/// ```
#[diagnostic::on_unimplemented(
    message = "`{Self}` makes no router's weights of a spec on `{B}`",
    label = "this doesn't implement `RouteOn<{B}>`",
    note = "`Parted` routes do, `Packed` routes that pick the best by score and the `Fused` one, on a backend that runs them"
)]
pub trait RouteOn<B: Backend>:
    RouteChoice + Routes<B, Params = <Self as RouteChoice>::Settings>
{
    /// The weights of a router of `matrix`, `[experts, hidden]` in `f32` on the host, picking by `pick`, for rows routed as `settings`
    /// say: uploaded to `backend` as the route keeps them. Fails where the backend does.
    fn weights(
        backend: &B,
        settings: &Self::Settings,
        matrix: &[f32],
        pick: <Self::Pick as Pick>::Weights,
    ) -> Result<Self::Weights>;
}

/// [`Parted`]'s, [`Packed`]'s and [`Fused`]'s description: where their logits round, the order in which a row's picks are added up, how
/// picks are weighed, and what they pick by besides the scores, as their kind of pick describes it.
#[derive(Clone, Debug, PartialEq)]
pub struct RouteSpec<W, P = ()> {
    /// Whether logits are rounded to the rows' type; else they are `f32`.
    pub rounded: bool,
    /// The order in which a row's picks are added up.
    pub order: CombineOrder,
    /// How picks are weighed.
    pub weigh: W,
    /// What they pick by besides the scores: nothing for the best by score, a table for one by tokens ([`TokenTable`]).
    pub pick: P,
}

impl<S: 'static, P: Describe, W: Describe> Describe for Parted<S, P, W> {
    type Description = RouteSpec<Desc<W>, Desc<P>>;
}

impl<S: 'static, P: Describe, W: Describe> Describe for Packed<S, P, W> {
    type Description = RouteSpec<Desc<W>, Desc<P>>;
}

/// The best by score pick by nothing else a description says: a bias, if any, is their router's ([`RouterSpec::pick`]).
impl Describe for Best {
    type Description = ();
}

/// A pick by a table of tokens is described by its table.
impl Describe for Table {
    type Description = TokenTable;
}

/// A table of each token's experts, `top` a token, in the order of tokens, as [`Table`] picks by it: its owner's, made as its owner
/// chooses, and shared by every part that the route routes.
#[derive(Clone, PartialEq, Eq)]
pub struct TokenTable(Arc<[u16]>);

impl TokenTable {
    /// The table of `experts`, `top` for each token, the first token's first.
    pub fn given(experts: impl Into<Arc<[u16]>>) -> Self {
        Self(experts.into())
    }

    /// Its entries, `top` for each token.
    pub fn entries(&self) -> &[u16] {
        &self.0
    }
}

/// Its length, not its entries, of which there may be millions.
impl fmt::Debug for TokenTable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "TokenTable({} entries)", self.0.len())
    }
}

/// How picks are weighed, of a description, for rows of a type.
pub trait WeighChoice: Weigh + Describe {
    /// Its settings, as `desc` describes them, for rows of `rows`.
    fn params(desc: &Self::Description, rows: DType) -> Self::Params;
}

/// [`OfScores`]' description.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OfScoresSpec {
    /// When weights are divided by their sum.
    pub normalize: Normalize,
    /// Added to the sum.
    pub epsilon: f32,
    /// Multiplies them.
    pub scale: f32,
    /// Whether they are rounded to the rows' type.
    pub rounded: bool,
}

impl Describe for OfScores {
    type Description = OfScoresSpec;
}

impl WeighChoice for OfScores {
    fn params(desc: &OfScoresSpec, rows: DType) -> OfScoresParams {
        OfScoresParams {
            normalize: desc.normalize,
            epsilon: desc.epsilon,
            scale: desc.scale,
            to: desc.rounded.then_some(rows),
        }
    }
}

/// The refusal of a bias to pick by, to a route that takes none.
fn no_bias() -> Error {
    Error::request(ExpertSpecError::Bias)
}

/// The type of the logits of a route that [`RouteSpec`] describes, for rows of `rows`: theirs if it rounds them, else `f32`.
fn logits_of<W, P>(desc: &RouteSpec<W, P>, rows: DType) -> DType {
    if desc.rounded { rows } else { DType::F32 }
}

/// The settings of a route that [`RouteSpec`] describes.
fn parted<W: WeighChoice, P>(
    desc: &RouteSpec<Desc<W>, P>,
    rows: Activations,
    [experts, top]: [usize; 2],
) -> PartedParams<W::Params> {
    PartedParams {
        dtype: rows.dtype,
        logits: logits_of(desc, rows.dtype),
        hidden: rows.width,
        experts,
        top,
        weigh: W::params(&desc.weigh, rows.dtype),
        order: desc.order,
    }
}

/// Picks as its kind of pick does: the best by score, and by a bias too where its router names one, or by a table of tokens.
impl<S: Score, P: PickChoice, W: WeighChoice> RouteChoice for Parted<S, P, W> {
    type Score = S;
    type Pick = P;
    type Settings = PartedParams<W::Params>;

    const PICKS_BY_BIAS: bool = P::BY_BIAS;

    fn logits(desc: &RouteSpec<Desc<W>, Desc<P>>, rows: DType) -> DType {
        logits_of(desc, rows)
    }

    fn check(desc: &RouteSpec<Desc<W>, Desc<P>>, sizes: PickSizes) -> Result<()> {
        P::check(&desc.pick, sizes)
    }

    fn pick(desc: &RouteSpec<Desc<W>, Desc<P>>, bias: Option<Vec<f32>>) -> Result<P::Weights> {
        P::weights(&desc.pick, bias)
    }

    fn settings(
        desc: &RouteSpec<Desc<W>, Desc<P>>,
        rows: Activations,
        experts: usize,
        top: usize,
    ) -> Self::Settings {
        parted::<W, _>(desc, rows, [experts, top])
    }
}

/// Picks by its scores alone, which a packed route can't have otherwise: a bias to pick by is refused.
impl<S: Score, P: PickChoice, W: WeighChoice> RouteChoice for Packed<S, P, W> {
    type Score = S;
    type Pick = P;
    type Settings = PartedParams<W::Params>;

    const PICKS_BY_BIAS: bool = false;

    fn logits(desc: &RouteSpec<Desc<W>, Desc<P>>, rows: DType) -> DType {
        logits_of(desc, rows)
    }

    fn check(desc: &RouteSpec<Desc<W>, Desc<P>>, sizes: PickSizes) -> Result<()> {
        P::check(&desc.pick, sizes)
    }

    fn pick(desc: &RouteSpec<Desc<W>, Desc<P>>, bias: Option<Vec<f32>>) -> Result<P::Weights> {
        match bias {
            None => P::weights(&desc.pick, None),
            Some(_) => Err(no_bias()),
        }
    }

    fn settings(
        desc: &RouteSpec<Desc<W>, Desc<P>>,
        rows: Activations,
        experts: usize,
        top: usize,
    ) -> Self::Settings {
        parted::<W, _>(desc, rows, [experts, top])
    }
}

/// What a kind of pick depends on in a spec: what its description says, and a bias its router names ([`RouterSpec::pick`]) where it
/// takes one.
pub trait PickChoice: Pick + Describe {
    /// Whether it takes a bias.
    const BY_BIAS: bool;

    /// Fails unless what `desc` says picks for rows of `sizes`: none by default.
    fn check(desc: &Self::Description, sizes: PickSizes) -> Result<()> {
        let _ = (desc, sizes);
        Ok(())
    }

    /// What its picks depend on, of `desc` and `bias`. Fails for a bias where it takes none.
    fn weights(desc: &Self::Description, bias: Option<Vec<f32>>) -> Result<Self::Weights>;
}

/// What a route's picks are asked to pick for: rows routed to `top` of `experts` each, of tokens below `vocab`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PickSizes {
    /// Experts in each part.
    pub experts: usize,
    /// Experts a row picks.
    pub top: usize,
    /// Tokens in the vocabulary.
    pub vocab: usize,
}

/// Added to the scores for the choice alone, or nothing.
impl PickChoice for Best {
    const BY_BIAS: bool = true;

    fn weights((): &(), bias: Option<Vec<f32>>) -> Result<Vec<f32>> {
        Ok(bias.unwrap_or_default())
    }
}

/// The table its description holds, shared, which no bias sets.
impl PickChoice for Table {
    const BY_BIAS: bool = false;

    /// Fails for a table not of whole tokens' picks, of fewer tokens than the vocabulary, or that names an expert past the last.
    fn check(table: &TokenTable, sizes: PickSizes) -> Result<()> {
        let PickSizes {
            experts,
            top,
            vocab,
        } = sizes;
        check_route_sizes(experts, top)?;

        let entries = table.entries();
        if !entries.len().is_multiple_of(top) || entries.len() / top < vocab {
            return Err(Error::request(ExpertSpecError::Table {
                entries: entries.len(),
                vocab,
                top,
            }));
        }
        if let Some(past) = entries.iter().find(|&&e| usize::from(e) >= experts) {
            return Err(Error::request(ExpertSpecError::Pick {
                past: *past,
                experts,
            }));
        }
        Ok(())
    }

    fn weights(table: &TokenTable, bias: Option<Vec<f32>>) -> Result<Arc<[u16]>> {
        match bias {
            None => Ok(Arc::clone(&table.0)),
            Some(_) => Err(no_bias()),
        }
    }
}

/// Every expert eligible.
impl<B, S, P, W> RouteOn<B> for Parted<S, P, W>
where
    B: RouteSteps,
    S: Score,
    P: PickChoice,
    W: WeighChoice,
{
    fn weights(
        backend: &B,
        _: &Self::Settings,
        matrix: &[f32],
        pick: P::Weights,
    ) -> Result<PartedWeights<B, P::Weights>> {
        Ok(PartedWeights {
            matrix: load::f32s(backend, matrix)?,
            bias: None,
            pick,
            eligible: Vec::new(),
        })
    }
}

/// Every expert eligible, picked by the scores alone ([`RouteChoice::pick`]).
impl<B, S, W> RouteOn<B> for Packed<S, Best, W>
where
    B: PackedRoutes<S, W>,
    S: Score,
    W: WeighChoice,
{
    fn weights(
        backend: &B,
        _: &Self::Settings,
        matrix: &[f32],
        pick: Vec<f32>,
    ) -> Result<PartedWeights<B, Vec<f32>>> {
        Ok(PartedWeights {
            matrix: load::f32s(backend, matrix)?,
            bias: None,
            pick,
            eligible: Vec::new(),
        })
    }
}

/// Described as [`Parted`]'s and [`Packed`]'s are: scores a sigmoid of its logits, picks the best by score and the bias its router names,
/// if any, weighed of their scores.
impl Describe for Fused {
    type Description = RouteSpec<OfScoresSpec>;
}

/// The backend's own router, finished on the device ([`MoeRouter`]).
impl RouteChoice for Fused {
    type Score = Sigmoid;
    type Pick = Best;
    type Settings = RouterParams;

    const PICKS_BY_BIAS: bool = true;

    fn logits(desc: &RouteSpec<OfScoresSpec>, rows: DType) -> DType {
        logits_of(desc, rows)
    }

    /// Refuses what its kernel doesn't do: logits or weights rounded to the rows' type, or an epsilon other than its own
    /// ([`ROUTER_EPSILON`]).
    fn check(desc: &RouteSpec<OfScoresSpec>, _: PickSizes) -> Result<()> {
        let weigh = &desc.weigh;
        let refused = if desc.rounded {
            ExpertSpecError::RoundedLogits
        } else if weigh.rounded {
            ExpertSpecError::RoundedWeights
        } else if weigh.epsilon.to_bits() != ROUTER_EPSILON.to_bits() {
            ExpertSpecError::Epsilon {
                actual: weigh.epsilon,
                expected: ROUTER_EPSILON,
            }
        } else {
            return Ok(());
        };
        Err(Error::capability(refused))
    }

    fn pick(desc: &RouteSpec<OfScoresSpec>, bias: Option<Vec<f32>>) -> Result<Vec<f32>> {
        Best::weights(&desc.pick, bias)
    }

    fn settings(
        desc: &RouteSpec<OfScoresSpec>,
        rows: Activations,
        experts: usize,
        top: usize,
    ) -> RouterParams {
        RouterParams {
            dtype: rows.dtype,
            hidden: rows.width,
            experts,
            top,
            normalize: desc.weigh.normalize,
            scale: desc.weigh.scale,
            order: desc.order,
        }
    }
}

/// Its matrix and bias uploaded: a bias of zeros where its router names none.
impl<B: MoeRouter> RouteOn<B> for Fused {
    fn weights(
        backend: &B,
        settings: &RouterParams,
        matrix: &[f32],
        bias: Vec<f32>,
    ) -> Result<RouterWeights<B>> {
        let bias = if bias.is_empty() {
            vec![0.0; settings.experts]
        } else {
            bias
        };
        Ok(RouterWeights {
            matrix: load::f32s(backend, matrix)?,
            bias: load::f32s(backend, &bias)?,
        })
    }
}

/// An expert's description: its settings for rows of a type and width, apart from any backend.
#[diagnostic::on_unimplemented(
    message = "`{Self}` doesn't describe experts of kind `{K}`",
    label = "this doesn't implement `DescribesExpert<{K}>`"
)]
pub trait DescribesExpert<K: Expert>: Named {
    /// Its settings, for rows `rows`. Fails for settings that an expert's record can't hold.
    fn params(&self, rows: Activations) -> Result<K::Params>;

    /// The shapes of its record's matrices, in order, for rows `hidden` wide, whatever their type: by default, those of its settings
    /// for rows of `f32`.
    fn shapes(&self, hidden: usize) -> Result<Vec<[usize; 2]>> {
        let rows = Activations {
            dtype: DType::F32,
            width: hidden,
        };
        Ok(K::shapes(&self.params(rows)?))
    }

    /// Whether its experts apply each pick's weight themselves, whatever their rows, as [`Expert::weighs`] says of its settings. By
    /// default not, as there.
    fn weighs(&self) -> bool {
        false
    }

    /// The weights that its record's matrices use, a choice for each in the record's order: its own choices, mapped to the matrices
    /// they are for, a vector stored beside them left as stored. By default, every matrix as stored.
    fn arithmetic(&self) -> RecordArithmetic {
        RecordArithmetic::default()
    }
}

/// A SwiGLU expert is described as a gated feed is.
impl Describe for Swiglu {
    type Description = GatedSpec;
}

/// Without biases, which an expert's record doesn't hold, and stacked or apart as described: experts' settings are their part's, whatever
/// each record's layout, so not as laid out.
impl DescribesExpert<Swiglu> for GatedSpec {
    fn params(&self, rows: Activations) -> Result<SwigluParams> {
        if self.biased {
            return Err(Error::capability(ExpertSpecError::Biased));
        }
        let stacked = self
            .gate_up
            .fixed()
            .ok_or_else(|| Error::capability(ExpertSpecError::Layout))?;
        Ok(SwigluParams {
            dtype: rows.dtype,
            hidden: rows.width,
            intermediate: self.intermediate,
            clamp: self.clamp,
            stacked,
            arithmetic: self.arithmetic,
        })
    }

    fn weighs(&self) -> bool {
        self.arithmetic.weighs()
    }

    /// Gate's, up's and down's, as a feed's.
    fn arithmetic(&self) -> RecordArithmetic {
        self.record()
    }
}

/// The experts of kind `K` of a part, as a catalog takes them: their records' names, and their settings.
pub type ExpertsOfPart<K> = (LayerNames, <K as Expert>::Params);

impl<C, K, R, W, E> Resolved<C>
where
    C: Choices<Experts = RoutedExperts<K, R, W, E>>,
    K: Expert + Describe,
    Desc<K>: DescribesExpert<K>,
    R: Describe,
    W: 'static,
    E: 'static,
{
    /// Each declared part of experts, by key, run or not or declared for its records alone, the layer that guesses' too: its records'
    /// names, under its name and the spec's prefix unless that is from the root, and its settings; what a catalog of them is made of.
    /// Fails for a spec whose rows' type isn't known yet ([`typed`](Self::typed)), or an expert's description that its record can't
    /// hold.
    pub fn experts(&self) -> Result<Vec<ExpertsOfPart<K>>> {
        let rows = self.activations()?;
        let experts = self.routes()?.experts;
        let mut parts = Vec::new();
        for declared in self.experts_declared() {
            let params = params_of::<K>(declared.piece, declared.key, rows)?;
            let layer = LayerNames {
                layer: declared.key,
                experts: self.records_of(declared, experts).collect(),
                shapes: K::shapes(&params),
                optional: declared.piece.optional,
            };
            parts.push((layer, params));
        }
        parts.sort_by_key(|(layer, _)| layer.layer);
        Ok(parts)
    }

    /// Each declared part's records' names and their matrices' shapes, by key, as [`experts`](Self::experts) names them: known before
    /// the rows' type is, of their width alone ([`DescribesExpert::shapes`]). Fails for a spec without its routes, or an expert's
    /// description that its record can't hold.
    pub fn layer_names(&self) -> Result<Vec<LayerNames>> {
        let experts = self.routes()?.experts;
        let mut layers = Vec::new();
        for declared in self.experts_declared() {
            let shapes = (declared.piece.expert.shapes(self.hidden()))
                .map_err(|error| error.at_layer(declared.key))?;
            layers.push(LayerNames {
                layer: declared.key,
                experts: self.records_of(declared, experts).collect(),
                shapes,
                optional: declared.piece.optional,
            });
        }
        layers.sort_by_key(|layer| layer.layer);
        Ok(layers)
    }

    /// The names of every matrix of every declared part's records, in full, as [`experts`](Self::experts) names them: known before the
    /// rows' type is. Fails for a spec without its routes.
    pub fn records(&self) -> Result<BTreeSet<String>> {
        let experts = self.routes()?.experts;
        let records = self.experts_declared();
        let records = records.flat_map(|declared| self.records_of(declared, experts));
        Ok(records.flatten().collect())
    }

    /// The router of each part of the trunk that runs, on the host, by key: its matrix and the bias it picks by, read from `source` in
    /// `format` as its description says; what a guesser reads, which the layer that guesses' isn't. Fails for a spec whose rows' type
    /// isn't known yet ([`typed`](Self::typed)).
    pub fn routers<Q: QuantFormat>(
        &self,
        format: &Q,
        source: &impl TensorSource,
    ) -> Result<BTreeMap<u16, HostRouter>> {
        let mut routers = BTreeMap::new();
        let trunk = experts_running(self.layout(), self.declared(), self.declarations());
        self.read_routers(trunk, format, source, |key, router| {
            routers.insert(key, router);
            Ok(())
        })?;
        Ok(routers)
    }

    /// Hands the router of each part that runs, the layer that guesses' too, read as [`routers`](Self::routers) reads it, to `each` with
    /// its key, one at a time, in the order they run: what loading routes by.
    pub fn each_router<Q: QuantFormat>(
        &self,
        format: &Q,
        source: &impl TensorSource,
        each: impl FnMut(u16, HostRouter) -> Result<()>,
    ) -> Result<()> {
        self.read_routers(self.experts_run(), format, source, each)
    }

    /// The declarations of experts of each part that runs, the layer that guesses' too, in the order they run.
    fn experts_run(&self) -> impl Iterator<Item = &DeclaredOf<C>> {
        let trunk = experts_running(self.layout(), self.declared(), self.declarations());
        let draft = self.draft().into_iter().flat_map(|draft| {
            experts_running(
                &draft.layout().parts,
                draft.declared(),
                draft.declarations(),
            )
        });
        trunk.chain(draft)
    }

    /// The key of each part of experts that runs, in the order in which a step runs them (`running_experts`), gathered.
    pub fn experts_order(&self) -> Vec<u16> {
        self.running_experts().collect()
    }

    /// Hands the router of each of `parts`, read as its description says, to `each` with its key.
    fn read_routers<'d, Q: QuantFormat>(
        &self,
        parts: impl Iterator<Item = &'d DeclaredOf<C>>,
        format: &Q,
        source: &impl TensorSource,
        mut each: impl FnMut(u16, HostRouter) -> Result<()>,
    ) -> Result<()>
    where
        C: 'd,
    {
        let (rows, experts) = (self.activations()?, self.routes()?.experts);
        for declared in parts {
            let read = &declared.piece.router;
            let name = joined(Some(&declared.name.full(self.within())), &read.name);
            let rounded = read.rounded.then_some(rows.dtype);
            let matrix = router_values(format, source, &name, [experts, rows.width], rounded)?;
            let pick = (read.pick.as_ref())
                .map(|pick| load::values(source, &joined(Some(&name), pick), &[experts]))
                .transpose()?;
            each(declared.key, HostRouter { matrix, pick })?;
        }
        Ok(())
    }

    /// Each declared part's experts' settings, by key, as [`experts`](Self::experts) gives them, without their records' names.
    pub fn expert_params(&self) -> Result<BTreeMap<u16, K::Params>> {
        let rows = self.activations()?;
        let mut params = BTreeMap::new();
        for declared in self.experts_declared() {
            let own = params_of::<K>(declared.piece, declared.key, rows)?;
            params.insert(declared.key, own);
        }
        Ok(params)
    }

    /// Its declarations of experts, run or not or for their records alone: the trunk's, then the layer that guesses', each in order.
    fn experts_declared(&self) -> impl Iterator<Item = ExpertsDeclared<'_, ExpertsSpec<Desc<K>>>> {
        self.every_declaration().filter_map(Declaration::experts)
    }

    /// The names of the matrices of each of the `experts` records of `declared`: `{records}.{e}` under its name, under the spec's
    /// prefix unless its name is from the root.
    fn records_of<'d>(
        &self,
        declared: ExpertsDeclared<'d, ExpertsSpec<Desc<K>>>,
        experts: usize,
    ) -> impl Iterator<Item = Vec<String>> + 'd {
        let (piece, under) = (declared.piece, declared.name.full(self.within()));
        (0..experts).map(move |expert| {
            let record = format!("{under}.{}.{expert}", piece.records);
            piece.expert.names(Some(&record))
        })
    }
}

/// Each layer's routed experts, of the spec's kind `K` however they are stored and run, use the weights their description chooses,
/// whatever the step ([`Resolved::arithmetic`]). Experts of that kind are told them:
///
/// ```
#[doc = include_str!("kind.txt")]
/// use rheon_core::{ExpertArithmetic, RecordArithmetic};
///
/// fn told(resolved: &Resolved<Of<Mine>>) -> Vec<RecordArithmetic> {
///     ExpertArithmetic::<Set<Mine, Dense, Own>>::expert_arithmetic(resolved, 0)
/// }
/// ```
///
/// Those of another kind, whose records the choices aren't laid out for, aren't:
///
/// ```compile_fail,E0271
#[doc = include_str!("kind.txt")]
/// use rheon_core::{ExpertArithmetic, RecordArithmetic};
///
/// fn told(resolved: &Resolved<Of<Mine>>) -> Vec<RecordArithmetic> {
///     ExpertArithmetic::<Set<Swiglu, Dense, Own>>::expert_arithmetic(resolved, 0)
/// }
/// ```
impl<C, K, R, W, E, X> ExpertArithmetic<X> for Resolved<C>
where
    C: Choices<Experts = RoutedExperts<K, R, W, E>>,
    K: Expert + Describe,
    Desc<K>: DescribesExpert<K>,
    R: Describe,
    W: 'static,
    E: 'static,
    X: Experts<Kind = K>,
{
    fn expert_arithmetic(&self, layer: u16) -> Vec<RecordArithmetic> {
        vec![self.arithmetic(ProductsOf::Experts(layer))]
    }
}

/// The declarations of experts that the parts of `layout` run, in order, each running its declaration of `declarations` as `declared`
/// says.
fn experts_running<'d, C: Choices>(
    layout: &'d Layout,
    declared: &'d [u32],
    declarations: &'d [Declaration<C>],
) -> impl Iterator<Item = &'d DeclaredOf<C>> {
    let runs = layout.iter().zip(declared);
    runs.filter_map(|(work, &at)| match (work, &declarations[at as usize]) {
        (Work::Experts(..), Declaration::Experts(declared)) => Some(declared),
        _ => None,
    })
}

/// A declaration of experts of a spec of choices `C`.
type DeclaredOf<C> = DeclaredExperts<Desc<<C as Choices>::Experts>, Desc<<C as Choices>::Feed>>;

/// The settings of the experts that `experts` describes, numbered `key`, for rows `rows`: refused, naming their key, if their records
/// can't hold them.
fn params_of<K>(experts: &ExpertsSpec<Desc<K>>, key: u16, rows: Activations) -> Result<K::Params>
where
    K: Expert + Describe,
    Desc<K>: DescribesExpert<K>,
{
    (experts.expert.params(rows)).map_err(|error| error.at_layer(key))
}

/// How the experts of a spec of these choices are made on backend `B`, their matrices in format `Q`, of a store `S` of them: none for a
/// model without them; else of their catalog and their store, routers read and uploaded, run as their way says. Experts run by the
/// backend's own kernels ([`Own`]) are built of a kind that the backend runs:
///
/// ```
#[doc = include_str!("kind.txt")]
/// fn built(resolved: Resolved<Of<Swiglu>>, source: &impl TensorSource, experts: Input<Swiglu>) -> Result<()> {
///     build_with(resolved, Arc::new(Backend::new()), &Dense, source, experts).map(drop)
/// }
/// ```
///
/// Nor of a kind that it doesn't run, which may run by parts if it is written in steps:
///
/// ```compile_fail,E0277
#[doc = include_str!("kind.txt")]
/// fn built(resolved: Resolved<Of<Mine>>, source: &impl TensorSource, experts: Input<Mine>) -> Result<()> {
///     build_with(resolved, Arc::new(Backend::new()), &Dense, source, experts).map(drop)
/// }
/// ```
#[diagnostic::on_unimplemented(
    message = "`{Self}` can't be the experts of a decoder on `{B}` with weights in format `{Q}`, of a store `{S}`",
    label = "this doesn't implement `ExpertsOn<{B}, {Q}, {S}>`",
    note = "a model without experts is built of no store (`()`); one with them of their catalog and their store, which the backend must run"
)]
pub trait ExpertsOn<B: Backend, Q: QuantFormat, S>: ExpertsChoice {
    /// What they are made of.
    type Input;
    /// The decoder's part they are.
    type Part: ExpertPart<B, Q>;

    /// Fails unless `input` is what `resolved` describes, for a model of `vocab` tokens: asked before the decoder's weights are
    /// uploaded.
    fn check<C: Choices<Experts = Self>>(
        resolved: &Resolved<C>,
        input: &Self::Input,
        vocab: usize,
    ) -> Result<()>;

    /// Fails unless they run as `resolved` describes them, every one here, as a model built alone runs them: asked before the
    /// decoder's weights are uploaded. Where they run over ranks, each rank asks it of those it runs.
    fn runs<C: Choices<Experts = Self>>(resolved: &Resolved<C>) -> Result<()>;

    /// The part of `resolved`'s experts, of `input`, its routers read by `cx`.
    fn part<C: Choices<Experts = Self>, T: TensorSource>(
        resolved: &Resolved<C>,
        input: Self::Input,
        cx: &LoadCx<'_, B, Q, T>,
    ) -> Result<Self::Part>;
}

impl<B: Backend, Q: QuantFormat> ExpertsOn<B, Q, ()> for NoExperts {
    type Input = ();
    type Part = Self;

    fn check<C: Choices<Experts = Self>>(_: &Resolved<C>, (): &(), _: usize) -> Result<()> {
        Ok(())
    }

    fn runs<C: Choices<Experts = Self>>(_: &Resolved<C>) -> Result<()> {
        Ok(())
    }

    fn part<C: Choices<Experts = Self>, T: TensorSource>(
        _: &Resolved<C>,
        (): (),
        _: &LoadCx<'_, B, Q, T>,
    ) -> Result<Self> {
        Ok(Self)
    }
}

impl<B, Q, S, K, R, W, E> ExpertsOn<B, Q, S> for RoutedExperts<K, R, W, E>
where
    B: Linear<Q> + MoeCombine + Add,
    Q: QuantFormat,
    S: ExpertStore<B> + Send + Sync + 'static,
    K: Expert + Describe,
    Desc<K>: DescribesExpert<K>,
    R: RouteOn<B, Params: Send + Sync, Weights: Send + Sync>,
    W: MakeRouted<B, Set<K, Q, E>, R>,
    E: RunsExperts<B, Set<K, Q, E>>,
{
    type Input = (Arc<ExpertCatalog<Set<K, Q, E>>>, S);
    type Part = Routed<B, Set<K, Q, E>, R, S, W::Runner>;

    /// Fails unless the catalog holds every expert of each part, as many as the spec routes to and of the settings it describes, unless
    /// the route picks by a bias where a part that runs names one, and unless what its picks depend on picks for its rows of tokens
    /// below `vocab` ([`RouteChoice::check`]). A part that no part runs, and that a checkpoint may lack, may be missing whole.
    fn check<C: Choices<Experts = Self>>(
        resolved: &Resolved<C>,
        (catalog, _): &Self::Input,
        vocab: usize,
    ) -> Result<()> {
        let biased = || {
            resolved
                .experts_run()
                .any(|declared| declared.piece.router.pick.is_some())
        };
        if !R::PICKS_BY_BIAS && biased() {
            return Err(no_bias());
        }
        let spec = resolved.routes()?;
        let sizes = PickSizes {
            experts: spec.experts,
            top: spec.top,
            vocab,
        };
        R::check(&spec.route, sizes)?;

        catalog.whole()?;
        let (rows, experts) = (resolved.activations()?, resolved.routes()?.experts);
        for declared in resolved.experts_declared() {
            let params = params_of::<K>(declared.piece, declared.key, rows)?;
            let dormant = declared.piece.optional && !resolved.runs_experts(declared.key);
            let layer = match catalog.layer(declared.key) {
                Ok(layer) => layer,
                Err(_) if dormant => continue,
                Err(error) => return Err(error),
            };
            if layer.count() != experts || *layer.params() != params {
                return Err(Error::request(CatalogMismatch {
                    layer: declared.key,
                    actual: layer.count(),
                    actual_params: layer.params().clone(),
                    expected: experts,
                    expected_params: params,
                }));
            }
        }
        Ok(())
    }

    /// Fails unless the way they run runs those of each part that runs ([`RunsExperts::check`]).
    fn runs<C: Choices<Experts = Self>>(resolved: &Resolved<C>) -> Result<()> {
        let rows = resolved.activations()?;
        for declared in resolved.experts_run() {
            let params = params_of::<K>(&declared.piece, declared.key, rows)?;
            E::check(&params).map_err(|error| error.at_layer(declared.key))?;
        }
        Ok(())
    }

    /// Each part's router of `[experts, hidden]` and the bias it picks by, read as its description says, by key; the route's settings
    /// for the rows `cx` loads; and what runs the experts from routes on the device, of the catalog and the store.
    fn part<C: Choices<Experts = Self>, T: TensorSource>(
        resolved: &Resolved<C>,
        (catalog, store): Self::Input,
        cx: &LoadCx<'_, B, Q, T>,
    ) -> Result<Self::Part> {
        let spec = resolved.routes()?;

        let rows = Activations {
            dtype: cx.dtype,
            width: cx.hidden,
        };
        let route = R::settings(&spec.route, rows, spec.experts, spec.top);

        let loader = &cx.loader;
        let mut gates = BTreeMap::new();
        resolved.each_router(loader.format, loader.source, |key, router| {
            let pick = R::pick(&spec.route, router.pick)?;
            let weights = R::weights(loader.backend, &route, &router.matrix, pick)?;
            gates.insert(key, weights);
            Ok(())
        })?;

        let way = W::runner(loader.backend, &catalog, &store)?;
        Ok(Routed {
            catalog,
            store,
            route,
            routers: gates,
            routed: way,
        })
    }
}

/// A supplied expert catalog disagrees with a layer's declaration.
#[derive(Debug, thiserror::Error)]
#[error(
    "layer {layer}'s experts in the catalog are {actual} of {actual_params:?}, expected {expected} of {expected_params:?}"
)]
pub struct CatalogMismatch<P: fmt::Debug> {
    /// Declaring layer.
    pub layer: u16,
    /// Number of experts in the catalog.
    pub actual: usize,
    /// Catalog parameters.
    pub actual_params: P,
    /// Declared expert count.
    pub expected: usize,
    /// Declared parameters.
    pub expected_params: P,
}
