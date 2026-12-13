//! An expert and a way to pick that rheon doesn't have, for a model that it does. Nothing of rheon is changed for them.

#![forbid(unsafe_code)]

use rheon_arch_glm5::{Config, GlmExperts, GlmRoute, Parts};
use rheon_core::{
    Activations, Dense, Expert, ExpertParams, Experts, QuantFormat, RecordArithmetic, Records,
    Result, Routing, TensorDesc, TensorSource, WeightArithmetic,
};
use rheon_layers::{
    ffn::SwigluWeights,
    moe::{
        Binary, ByParts, ExpertSteps, Formula, Normalize, OfScores, OfScoresParams, Parted,
        PartedParams, PartedWeights, RouteSteps, Routes, Sigmoid, Steps, Table, Unary, Values,
    },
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

/// Experts of this kind, unquantized, in whatever float type each is stored.
#[derive(Debug)]
pub struct Mine;

impl Experts for Mine {
    type Kind = Squared;
    type Quant = Dense;
    type By = ByParts;
}

impl GlmExperts for Mine {
    fn params(config: &Config, _: usize) -> Result<ExpertParams<Self>> {
        Ok(SquaredParams {
            activations: Activations {
                dtype: config.dtype,
                width: config.hidden,
            },
            inner: config.expert_intermediate,
        })
    }

    fn names(name: &str) -> Vec<String> {
        ["up", "offset", "down"]
            .map(|part| format!("{name}.{part}"))
            .into()
    }

    /// Where the model rounds its own experts' weights, this one's up and down are rounded.
    fn arithmetic(choices: SwigluWeights<WeightArithmetic>) -> RecordArithmetic {
        [choices.up, WeightArithmetic::Stored, choices.down].into()
    }
}

/// Picks by the word: a word's experts are those that follow its number. How much each counts still comes from the activations.
#[derive(Debug)]
pub struct ByWord;

type Way = Parted<Sigmoid, Table, OfScores>;

impl<B: RouteSteps> Routes<B> for ByWord {
    type Params = PartedParams<OfScoresParams>;
    type Weights = PartedWeights<B, Vec<u16>>;

    const TOKENS: bool = true;

    fn rows(params: &Self::Params) -> Activations {
        <Way as Routes<B>>::rows(params)
    }

    fn route(params: &Self::Params, n: usize) -> TensorDesc {
        <Way as Routes<B>>::route(params, n)
    }

    fn encode(
        backend: &B,
        batch: &mut B::Batch,
        params: &Self::Params,
        weights: &Self::Weights,
        x: &B::Buffer,
        tokens: Option<&B::Buffer>,
        out: &mut B::Buffer,
    ) -> Result<()> {
        Way::encode(backend, batch, params, weights, x, tokens, out)
    }

    fn land(
        backend: &B,
        params: &Self::Params,
        weights: &Self::Weights,
        route: &B::Buffer,
        tokens: Option<&B::Buffer>,
    ) -> Result<Routing> {
        Way::land(backend, params, weights, route, tokens)
    }
}

/// The experts of `token`.
pub fn experts_of(token: usize, top: usize, experts: usize) -> impl Iterator<Item = u16> {
    (0..top).map(move |i| u16::try_from((token + i) % experts).unwrap_or(u16::MAX))
}

impl<B: RouteSteps> GlmRoute<B> for ByWord {
    fn params(config: &Config) -> Result<Self::Params> {
        let p = &config.router;
        Ok(PartedParams {
            dtype: p.dtype,
            logits: p.dtype,
            hidden: p.hidden,
            experts: p.experts,
            top: p.top,
            weigh: OfScoresParams {
                normalize: Normalize::Always,
                epsilon: 1e-20,
                scale: p.scale,
                to: None,
            },
            order: p.order,
        })
    }

    fn load(
        backend: &B,
        config: &Config,
        source: &impl TensorSource,
        name: &str,
    ) -> Result<Self::Weights> {
        let p = &config.router;
        let matrix = source.require(&format!("{name}.weight"))?;
        matrix
            .desc()
            .check_bytes(p.experts * p.hidden * matrix.desc().dtype.size_bytes())?;
        let bytes: Vec<u8> = matrix
            .to_f32s()?
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let desc = TensorDesc::new(rheon_core::DType::F32, [p.experts, p.hidden]);
        let matrix = rheon_core::TensorView::new(desc, &bytes)?;
        Ok(PartedWeights {
            matrix: backend.upload(&matrix)?,
            bias: None,
            pick: (0..config.vocab)
                .flat_map(|token| experts_of(token, p.top, p.experts))
                .collect(),
            eligible: Vec::new(),
        })
    }
}

/// The model with both.
#[derive(Debug)]
pub struct MyParts;

impl Parts for MyParts {
    type Experts = Mine;
    type Route = ByWord;
}
