//! An expert, a way to pick and a way to run experts that rheon doesn't have, for models that it does: GLM-5's spec with an expert and
//! a route of its own ([`Words`]), and a way to run experts that a family's model takes as one of its choices ([`Counted`]). Nothing of
//! rheon is changed for them.

#![forbid(unsafe_code)]

#[cfg(unix)]
pub mod halves;

use std::{
    marker::PhantomData,
    sync::atomic::{AtomicU64, Ordering},
};

use rheon_arch_glm5::{
    Choices, Config, ConfigError, HOME,
    spec::{Glm5Choices, spec_of},
};
use rheon_core::{
    Activations, Backend, Expert, ExpertCatalog, ExpertParams, ExpertStore, Experts, LayerExperts,
    QuantFormat, RecordArithmetic, Records, Result, Routing, WeightArithmetic,
};
use rheon_decoder::spec::{
    Desc, Describe, DescribesExpert, ExpertsSpec, Named, OfScoresSpec, RouteSpec, Spec, TokenTable,
    joined,
};
use rheon_layers::moe::{
    Binary, ByParts, ExactFormula, ExactRouted, ExpertRows, ExpertSteps, Formula, Listed,
    MakeRouted, Normalize, OfScores, OnHost, Parted, ROUTER_EPSILON, Routes, RunsRouted, Sigmoid,
    Started, Steps, Table, Unary, Values,
};

/// `down · (relu(up · x + offset)² )`: no gate, and a vector of its own.
#[derive(Debug)]
pub struct Squared;

/// Sizes of a [`Squared`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SquaredParams {
    /// The rows it reads and makes.
    pub activations: Activations,
    /// Width between its matrices.
    pub inner: usize,
}

impl Expert for Squared {
    type Params = SquaredParams;

    fn shapes(p: &SquaredParams) -> Vec<[usize; 2]> {
        let width = p.activations.width;
        vec![[p.inner, width], [p.inner, 1], [width, p.inner]]
    }

    fn activations(p: &SquaredParams) -> Activations {
        p.activations
    }
}

impl Formula for Squared {
    fn encode<B: ExpertSteps<Q>, Q: QuantFormat, R: Records<Q::Layout>>(
        steps: &mut Steps<'_, B, Q, R>,
        _: &SquaredParams,
        x: &Values<B>,
    ) -> Result<Values<B>> {
        let up = steps.product(0, x)?;
        let up = steps.plus(1, &up)?;
        let up = steps.unary(Unary::Relu, &up)?;
        let squared = steps.binary(Binary::Multiply, &up, &up)?;
        steps.product(2, &squared)
    }
}

/// Its steps are always the same five, each the backend's own, and the first that fails fails it.
impl ExactFormula for Squared {}

/// A [`Squared`] described, as a part of a spec holds it: its width inside, its matrices' names under its record's, and the weights its
/// up and down use.
#[derive(Clone, Debug, PartialEq)]
pub struct SquaredSpec {
    /// Width between its matrices.
    pub inner: usize,
    /// Up's, offset's and down's names.
    pub names: [String; 3],
    /// The weights that up and down use; the offset is read as stored.
    pub weights: WeightArithmetic,
}

impl Describe for Squared {
    type Description = SquaredSpec;
}

impl Named for SquaredSpec {
    fn names(&self, under: Option<&str>) -> Vec<String> {
        self.names.iter().map(|name| joined(under, name)).collect()
    }
}

/// Of any rows, its record up, offset and down.
impl DescribesExpert<Squared> for SquaredSpec {
    fn params(&self, rows: Activations) -> Result<SquaredParams> {
        Ok(SquaredParams {
            activations: rows,
            inner: self.inner,
        })
    }

    /// Up's and down's its own; the offset as stored.
    fn arithmetic(&self) -> RecordArithmetic {
        [self.weights, WeightArithmetic::Stored, self.weights].into()
    }
}

/// Picks by the word: a word's experts are those that follow its number ([`experts_of`]); how much each counts still comes from the
/// activations. The decoder's route by a table of tokens.
pub type ByWord = Parted<Sigmoid, Table, OfScores>;

/// GLM-5 with this crate's experts, run by parts, and picked by the word: GLM-5's spec with pieces of its own.
pub type Words = Glm5Choices<ByWord, OnHost, Squared, ByParts>;

/// The experts of `token`.
pub fn experts_of(token: usize, top: usize, experts: usize) -> impl Iterator<Item = u16> {
    (0..top).map(move |i| u16::try_from((token + i) % experts).unwrap_or(u16::MAX))
}

/// The experts of a GLM-5 of `config` of this crate's kind: `up`, `offset` and `down` under `experts.{e}`, as wide inside as its
/// experts are, where the model rounds its own experts' weights rounding up and down; routed by `gate`, which picks by nothing else.
pub fn experts(config: &Config) -> ExpertsSpec<SquaredSpec> {
    ExpertsSpec::new(SquaredSpec {
        inner: config.expert_intermediate,
        names: ["up", "offset", "down"].map(String::from),
        weights: Choices::new(config).swiglu().up,
    })
}

/// How the rows of a GLM-5 of `config` are routed by the word: logits of the rows' type, the weights of the picks divided by their sum
/// and scaled as its router says, in its order; each token's experts those after its number. Fails for settings that don't make sense
/// together ([`Config::validate`]), as experts that are none.
pub fn route(config: &Config) -> Result<Desc<ByWord>> {
    config.validate().map_err(ConfigError::into_execution)?;
    let p = &config.router;
    let table = (0..config.vocab).flat_map(|token| experts_of(token, p.top, p.experts));
    Ok(RouteSpec {
        rounded: true,
        order: p.order,
        weigh: OfScoresSpec {
            normalize: Normalize::Always,
            epsilon: ROUTER_EPSILON,
            scale: p.scale,
            rounded: false,
        },
        pick: TokenTable::given(table.collect::<Vec<_>>()),
    })
}

/// GLM-5 of `config` with this crate's experts and route ([`Words`]), its tensors named as its authors name them.
pub fn spec(config: &Config) -> Result<Spec<Words>> {
    let route = route(config)?;
    Ok(spec_of::<Squared, ByWord>(config, HOME, experts(config), route)?.chosen())
}

/// Blocks of experts that a [`Counted`] runner has run, in this process.
static BLOCKS: AtomicU64 = AtomicU64::new(0);

/// Runs experts as `W` does from routes that stay on the device, and counts the blocks it runs ([`Counted::blocks`]): a way to run
/// them of one's own, which a family's model takes as one of its choices.
pub struct Counted<W = Listed>(PhantomData<fn() -> W>);

impl Counted {
    /// The blocks run so far, by every [`Counted`] runner of this process.
    pub fn blocks() -> u64 {
        BLOCKS.load(Ordering::Relaxed)
    }
}

impl<B: Backend, X: Experts, R: Routes<B>, W: MakeRouted<B, X, R>> MakeRouted<B, X, R>
    for Counted<W>
{
    type Runner = CountedRunner<W::Runner>;

    fn runner(
        backend: &B,
        catalog: &ExpertCatalog<X>,
        store: &impl ExpertStore<B>,
    ) -> Result<Self::Runner> {
        W::runner(backend, catalog, store).map(CountedRunner)
    }
}

/// What a [`Counted`] makes: the runner it wraps.
pub struct CountedRunner<N>(N);

impl<B: Backend, X: Experts, R: Routes<B>, N: RunsRouted<B, X, R>> RunsRouted<B, X, R>
    for CountedRunner<N>
{
    type Start = N::Start;

    fn start(
        &self,
        backend: &B,
        store: &impl ExpertStore<B>,
        layer: u16,
        records: &LayerExperts<X>,
        arithmetic: &RecordArithmetic,
        route: &R::Params,
        rows: usize,
    ) -> Result<Option<N::Start>> {
        (self.0).start(backend, store, layer, records, arithmetic, route, rows)
    }

    fn early(
        &self,
        start: N::Start,
        backend: &B,
        batch: &mut B::Batch,
        params: &ExpertParams<X>,
        arithmetic: &RecordArithmetic,
        route: &R::Params,
        picks: &B::Buffer,
        x: &B::Buffer,
    ) -> Result<Started<B>> {
        (self.0).early(start, backend, batch, params, arithmetic, route, picks, x)
    }

    fn rest(
        &self,
        backend: &B,
        batch: &mut B::Batch,
        records: &LayerExperts<X>,
        arithmetic: &RecordArithmetic,
        x: &B::Buffer,
        route: &Routing,
        outputs: &B::Buffer,
        experts: Vec<ExpertRows<B>>,
        out: &mut B::Buffer,
    ) -> Result<()> {
        (self.0).rest(
            backend, batch, records, arithmetic, x, route, outputs, experts, out,
        )
    }

    fn takes(&self, backend: &B, layer: u16, arithmetic: &RecordArithmetic) -> bool {
        self.0.takes(backend, layer, arithmetic)
    }

    fn block(
        &self,
        backend: &B,
        batch: &mut B::Batch,
        layer: u16,
        params: &ExpertParams<X>,
        arithmetic: &RecordArithmetic,
        route: &R::Params,
        picks: &B::Buffer,
        x: &B::Buffer,
        out: &mut B::Buffer,
    ) -> Result<()> {
        BLOCKS.fetch_add(1, Ordering::Relaxed);
        (self.0).block(
            backend, batch, layer, params, arithmetic, route, picks, x, out,
        )
    }
}

/// As exact as the runner it wraps.
impl<B: Backend, X: Experts, R: Routes<B>, N: ExactRouted<B, X, R>> ExactRouted<B, X, R>
    for CountedRunner<N>
{
}
