//! A made-up model of one layer of routed experts alone, made by hand and composed in code, alike but for its experts and route: rows
//! of `bf16`, a tied table, norms of ones, and a router of made-up `f32` weights.

use std::sync::Arc;

use rheon_backend_cpu::{Backend, Buffer};
use rheon_core::{
    DType, Dense, Drive, Expert, ExpertCatalog, Experts, Result, TensorDesc, TensorFile,
};
use rheon_decoder::{
    Gated, Layout, Loaded, Model, NoDraft, NoTokens, Part, Table, TableParams, TableWeights, Work,
    spec::{
        Choices, Desc, Describe, DescribesExpert, ExpertsSpec, Name, PlainSpec, RoutedExperts,
        RouterSpec, RoutesSpec, Spec, TableSpec,
    },
};
use rheon_experts::{Resident, SourceReader};
use rheon_layers::{
    ffn::{SwigluArithmetic, SwigluParams},
    residual::{NormRounding, Plain, PlainParams, PlainWeights},
};
use rheon_testing::steps;

use super::{Probe, expert_tensors, matrix_of, typed, values};

/// The rows' type.
pub const T: DType = DType::BF16;
/// Their width.
pub const HIDDEN: usize = 8;
/// Experts in the layer.
pub const COUNT: usize = 4;
/// Tokens in the vocabulary.
pub const VOCAB: usize = 12;

/// The model made by hand: its layer, of experts alone.
pub struct Alone;

impl Model for Alone {
    type Config = ();
    type Quant = Dense;
    type TokenMixer = Probe;
    type Feed = Gated;
    type Tokens = NoTokens;
    type Shortcut = Plain;
    type Ends = Table;
    type Join = NoDraft;

    fn layout((): &()) -> Result<Layout> {
        Ok(vec![Work::Experts(0, None)])
    }
}

/// The router's weights, `[COUNT, HIDDEN]`.
pub fn router() -> Vec<f32> {
    values(COUNT * HIDDEN, 50)
}

/// What the model made by hand loads besides its experts.
pub fn loaded() -> Loaded<Alone, Backend> {
    let embedding = Arc::new(matrix_of(T, VOCAB, HIDDEN, 7));
    Loaded {
        states: Vec::new(),
        parts: vec![Part::experts(
            0,
            None,
            PlainWeights {
                norm: Buffer::from_f32s(&[1.0; HIDDEN]),
            },
        )],
        shortcut: PlainParams {
            dtype: T,
            hidden: HIDDEN,
            norm_eps: 1e-6,
            rounding: NormRounding::Once,
        },
        last: Buffer::from_f32s(&[1.0; HIDDEN]),
        ends: (
            TableParams {
                dtype: T,
                vocab: VOCAB,
                logits: None,
            },
            TableWeights {
                head: Arc::clone(&embedding),
                embedding,
            },
        ),
        draft: None,
    }
}

/// The model described, its experts `expert`, under `layers.0.experts`, routed as `routes` says by a router `layers.0.router` that
/// picks by `pick` besides the scores, if named.
pub fn described<C, K, R, W, E>(
    routes: RoutesSpec<Desc<R>>,
    expert: Desc<K>,
    pick: Option<&str>,
) -> Spec<C>
where
    C: Choices<Experts = RoutedExperts<K, R, W, E>, Shortcut = Plain, Ends = Table>,
    K: Expert + Describe,
    Desc<K>: DescribesExpert<K>,
    R: Describe,
    W: 'static,
    E: 'static,
{
    let experts = ExpertsSpec {
        router: RouterSpec {
            name: "router".into(),
            rounded: false,
            pick: pick.map(String::from),
        },
        ..ExpertsSpec::new(expert)
    };
    let embedding = Name::root("embed");
    Spec::new(HIDDEN)
        .routes(routes)
        .joins(PlainSpec {
            eps: 1e-6,
            rounding: NormRounding::Once,
        })
        .ends(TableSpec {
            vocab: VOCAB,
            logits: None,
            embedding: embedding.clone(),
            head: embedding,
            tied: true,
        })
        .layers(1, |layer| {
            layer.experts(experts.clone(), "").after("norm");
        })
        .last("norm")
}

/// The model's tensors besides its experts' records, as [`described`] names them: its router, norms and table.
pub fn tensors() -> TensorFile {
    let mut file = TensorFile::default();
    let mut put = |name: &str, dtype, shape: &[usize], values: &[f32]| {
        let tensor = (TensorDesc::new(dtype, shape), typed(dtype, values));
        file.tensors.insert(name.into(), tensor);
    };
    put(
        "layers.0.router.weight",
        DType::F32,
        &[COUNT, HIDDEN],
        &router(),
    );
    for norm in ["layers.0.norm.weight", "norm.weight"] {
        put(norm, DType::F32, &[HIDDEN], &[1.0; HIDDEN]);
    }
    put(
        "embed.weight",
        T,
        &[VOCAB, HIDDEN],
        &values(VOCAB * HIDDEN, 7),
    );
    file
}

/// `SwiGLU` experts `inner` wide between their products, of the default arithmetic.
pub fn swiglu(inner: usize) -> SwigluParams {
    SwigluParams {
        dtype: T,
        hidden: HIDDEN,
        intermediate: inner,
        clamp: None,
        stacked: false,
        arithmetic: SwigluArithmetic::DEFAULT,
    }
}

/// The bits of `model`'s scores after a prompt of `prompt`, then after each of `decoded`, a step each, from a state that `start`
/// makes.
pub fn scores<A: Drive<Backend>>(
    model: (&A, &A::Config),
    start: impl Fn(&A) -> A::State,
    [prompt, decoded]: [&[u32]; 2],
) -> Vec<u32> {
    let tokens: Vec<u32> = prompt.iter().chain(decoded).copied().collect();
    let cuts: Vec<usize> = [prompt.len()]
        .into_iter()
        .chain(decoded.iter().map(|_| 1))
        .collect();
    scores_cut(model, start, (&tokens, &cuts))
}

/// The bits of `model`'s scores of `tokens` read in steps of `cuts` tokens, from a state that `start` makes.
pub fn scores_cut<A: Drive<Backend>>(
    model: (&A, &A::Config),
    start: impl Fn(&A) -> A::State,
    (tokens, cuts): (&[u32], &[usize]),
) -> Vec<u32> {
    let read = steps::read(start, &Backend::new(), model, (tokens, cuts));
    read.into_iter().map(f32::to_bits).collect()
}

/// [`tensors`], and the records of [`COUNT`] made-up `SwiGLU` experts of `params` as [`described`] names them, each as
/// [`expert_tensors`] makes it.
pub fn swiglu_tensors(params: &SwigluParams) -> TensorFile {
    let mut file = tensors();
    for (name, tensor) in expert_tensors(params, COUNT).tensors {
        let record = name.strip_prefix("0.").unwrap();
        file.tensors
            .insert(format!("layers.0.experts.{record}"), tensor);
    }
    file
}

/// Every expert of `catalog`, loaded from `file`.
pub fn held<X: Experts>(catalog: &Arc<ExpertCatalog<X>>, file: &TensorFile) -> Resident<Backend> {
    let reader = SourceReader::new(Arc::clone(catalog), file);
    Resident::load(&Backend::new(), &reader, catalog.keys()).unwrap()
}
