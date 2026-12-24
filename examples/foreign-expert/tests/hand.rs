//! The crate's model built of its spec against the same model of the pieces that GLM-5's hand loader takes, which it had before:
//! bitwise.

use std::sync::Arc;

use foreign_expert::{Squared, SquaredParams, experts_of};
use rheon_arch_glm5::{Checkpoint, Config, Glm5, GlmExperts, GlmRoute, Parts};
use rheon_backend_cpu::Backend;
use rheon_core::{
    Activations, DType, Dense, ExpertCatalog, ExpertParams, Experts, RecordArithmetic, Result,
    Routing, Sequence, TensorDesc, TensorFile, TensorSource, TensorView, WeightArithmetic,
    ir::StepShape,
};
use rheon_experts::{OnDemand, SourceReader};
use rheon_layers::{
    ffn::SwigluWeights,
    moe::{
        ByParts, Normalize, OfScores, OfScoresParams, Parted, PartedParams, PartedWeights,
        RouteSteps, Routes, Sigmoid, Table,
    },
};

use common::{SLOTS, built, checkpoint, config, run_with};

mod common;

/// Experts of this kind, unquantized, in whatever float type each is stored.
#[derive(Debug)]
struct Mine;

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
struct ByWord;

type Way = Parted<Sigmoid, Table, OfScores>;

impl<B: RouteSteps> Routes<B> for ByWord {
    type Params = PartedParams<OfScoresParams>;
    type Weights = PartedWeights<B, Arc<[u16]>>;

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
        let desc = TensorDesc::new(DType::F32, [p.experts, p.hidden]);
        let matrix = TensorView::new(desc, &bytes)?;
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
struct MyParts;

impl Parts for MyParts {
    type Experts = Mine;
    type Route = ByWord;
}

#[test]
fn the_spec_gives_the_hand_models_bytes() {
    type Store = OnDemand<Backend, SourceReader<Mine, TensorFile>>;
    let (config, weights) = (config(), checkpoint());
    let catalog: Arc<ExpertCatalog<Mine>> =
        Arc::new(rheon_arch_glm5::catalog(&config, &Dense, &weights).unwrap());
    let reader = SourceReader::new(Arc::clone(&catalog), weights.clone());
    let store = OnDemand::new(Arc::new(Backend::new()), SLOTS, reader).unwrap();
    let checkpoint = Checkpoint {
        format: &Dense,
        tensors: &weights,
    };
    let hand: Glm5<Backend, MyParts, Store> = rheon_arch_glm5::load(
        Arc::new(Backend::new()),
        config.clone(),
        checkpoint,
        (catalog, store),
    )
    .unwrap();
    let spec = built(&config, &weights);

    // A prompt, then each word, read by both: the same picks and the same bits.
    let tokens: [u32; 5] = [3, 1, 4, 1, 5];
    let (mut got, mut want) = (
        Sequence::new(spec.state().unwrap()),
        Sequence::new(hand.state().unwrap()),
    );
    let steps = [(StepShape::Prefill { tokens: 3 }, &tokens[..3])].into_iter();
    let words = (3..5).map(|at| (StepShape::Decode { sequences: 1 }, &tokens[at..=at]));
    for (shape, read) in steps.chain(words) {
        let got = run_with((&spec, spec.config()), shape, &mut [&mut got], read, None);
        let want = run_with((&hand, hand.config()), shape, &mut [&mut want], read, None);
        assert_eq!(got.0, want.0);
        let bits = |logits: &[f32]| logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&got.1), bits(&want.1));
    }
}
