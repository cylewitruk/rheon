//! A made-up model composed in code whose experts are of a kind of its own, with a vector beside their matrices, which no backend's
//! kernels run: run by parts, it gives the scores of the same model made by hand, prompt and decode.

use std::sync::Arc;

use rheon_backend_cpu::{Backend, Buffer, Matrix};
use rheon_core::{
    Activations, Architecture as _, CombineOrder, DType, Dense, DenseMatrix, Drive, Expert,
    ExpertCatalog, ExpertKey, QuantFormat, Records, Result, Set, TensorDesc, TensorFile,
    TensorView,
    ir::{PlanCtx, StepShape},
};
use rheon_decoder::{
    Decoder, Gated, Layout, Loaded, Model, NoDraft, NoTokens, Part, Routed, Table, TableParams,
    TableWeights, Work,
    spec::{
        self, Composed, Describe, DescribesExpert, ExpertsSpec, Name, Named, OfScoresSpec,
        PlainSpec, RouteSpec, RoutedExperts, RouterSpec, RoutesSpec, Running, Spec, TableSpec,
        build_with,
    },
};
use rheon_experts::{Resident, SourceReader};
use rheon_layers::{
    base::Linear,
    moe::{
        Best, Binary, ByParts, ExpertSteps, Formula, Normalize, OfScores, OfScoresParams, OnHost,
        Parted, PartedParams, PartedWeights, Softmax, Steps, Unary, Values,
    },
    residual::{NormRounding, Plain, PlainParams, PlainWeights},
};
use rheon_mixers::Attention;
use rheon_testing::steps;

use made::{Probe, typed, values};

mod made;

const T: DType = DType::BF16;
const HIDDEN: usize = 8;
const INNER: usize = 6;
const COUNT: usize = 4;
const TOP: usize = 2;
const VOCAB: usize = 12;
const PROMPT: [u32; 6] = [3, 1, 4, 5, 9, 2];
const DECODED: [u32; 2] = [7, 11];

/// `down · relu(up · x + shift)²`: an expert of a kind of its own, with a vector beside its matrices.
#[derive(Debug)]
struct Shifted;

/// A [`Shifted`]'s sizes.
#[derive(Clone, Copy, Debug, PartialEq)]
struct ShiftedParams {
    rows: Activations,
    inner: usize,
}

impl Expert for Shifted {
    type Params = ShiftedParams;

    fn shapes(p: &ShiftedParams) -> Vec<[usize; 2]> {
        let width = p.rows.width;
        vec![[p.inner, width], [p.inner, 1], [width, p.inner]]
    }

    fn activations(p: &ShiftedParams) -> Activations {
        p.rows
    }
}

impl Formula for Shifted {
    fn encode<B: ExpertSteps<Q>, Q: QuantFormat, R: Records<Q::Layout>>(
        steps: &mut Steps<'_, B, Q, R>,
        _: &ShiftedParams,
        x: &Values<B>,
    ) -> Result<Values<B>> {
        let up = steps.product(0, x)?;
        let up = steps.plus(1, &up)?;
        let up = steps.unary(Unary::Relu, &up)?;
        let squared = steps.binary(Binary::Multiply, &up, &up)?;
        steps.product(2, &squared)
    }
}

/// A [`Shifted`]'s description: its width between matrices, and its record's names under its own, `up`, `shift` and `down`.
#[derive(Clone, Debug, PartialEq)]
struct ShiftedSpec {
    inner: usize,
}

impl Describe for Shifted {
    type Description = ShiftedSpec;
}

impl Named for ShiftedSpec {
    fn names(&self, under: Option<&str>) -> Vec<String> {
        let under = under.map_or_else(String::new, |under| format!("{under}."));
        ["up", "shift", "down"]
            .map(|part| format!("{under}{part}"))
            .into()
    }
}

impl DescribesExpert<Shifted> for ShiftedSpec {
    fn params(&self, rows: Activations) -> Result<ShiftedParams> {
        Ok(ShiftedParams {
            rows,
            inner: self.inner,
        })
    }
}

/// The experts run by parts.
type Mine = Set<Shifted, Dense, ByParts>;

type Route = Parted<Softmax, Best, OfScores>;

/// One layer, of experts alone.
struct Block;

impl Model for Block {
    type Config = ();
    type Quant = Dense;
    type Mixer = Probe;
    type Feed = Gated;
    type Tokens = NoTokens;
    type Shortcut = Plain;
    type Ends = Table;
    type Join = NoDraft;

    fn layout((): &()) -> Result<Layout> {
        Ok(vec![Work::Experts(0, None)])
    }
}

type Toy = Decoder<Block, Backend, Routed<Backend, Mine, Route, Resident<Backend>>>;

/// The toy's model composed in code, its experts run by parts: attention is a choice it makes no part of.
type Choices = Composed<
    Attention,
    Gated,
    Plain,
    Table,
    NoTokens,
    NoDraft,
    RoutedExperts<Shifted, Route, OnHost, ByParts>,
>;
type Built = spec::Built<Choices, Backend, Dense, Resident<Backend>>;

/// Each expert's record, as `{e}.{part}.weight` under `under`.
fn records(file: &mut TensorFile, under: &str) {
    for e in 0..COUNT {
        let parts = [
            ("up", [INNER, HIDDEN]),
            ("shift", [INNER, 1]),
            ("down", [HIDDEN, INNER]),
        ];
        for (at, (part, shape)) in parts.into_iter().enumerate() {
            let seed = 40 + 3 * e + at;
            let bytes = typed(T, &values(shape[0] * shape[1], seed));
            let name = format!("{under}{e}.{part}.weight");
            file.tensors
                .insert(name, (TensorDesc::new(T, shape), bytes));
        }
    }
}

/// Every expert of `catalog`, loaded from `file`.
fn held(catalog: &Arc<ExpertCatalog<Mine>>, file: &TensorFile) -> Resident<Backend> {
    let reader = SourceReader::new(Arc::clone(catalog), file);
    Resident::load(&Backend::new(), &reader, catalog.keys()).unwrap()
}

/// The toy made by hand: its catalog of records named `0.{e}.{part}`, its route and router, its norms and its table.
fn by_hand() -> Toy {
    let mut file = TensorFile::default();
    records(&mut file, "0.");
    let names: Vec<Vec<String>> = (0..COUNT)
        .map(|e| ShiftedSpec { inner: INNER }.names(Some(&format!("0.{e}"))))
        .collect();
    let params = ShiftedParams {
        rows: Activations {
            dtype: T,
            width: HIDDEN,
        },
        inner: INNER,
    };
    let mut catalog = ExpertCatalog::default();
    catalog.add(&Dense, &file, 0, params, &names).unwrap();
    let catalog = Arc::new(catalog);
    assert_eq!(
        catalog.keys().collect::<Vec<_>>(),
        (0..COUNT)
            .map(|e| ExpertKey {
                layer: 0,
                expert: u16::try_from(e).unwrap()
            })
            .collect::<Vec<_>>()
    );

    let route = PartedParams {
        dtype: T,
        logits: T,
        hidden: HIDDEN,
        experts: COUNT,
        top: TOP,
        weigh: OfScoresParams {
            normalize: Normalize::Always,
            epsilon: 0.0,
            scale: 1.5,
            to: Some(T),
        },
        order: CombineOrder::ExpertId,
    };
    let router = PartedWeights {
        matrix: Buffer::from_f32s(&values(COUNT * HIDDEN, 50)),
        bias: None,
        pick: Vec::new(),
        eligible: Vec::new(),
    };
    let made = Routed {
        store: held(&catalog, &file),
        catalog,
        route,
        routers: [(0, router)].into(),
        routed: OnHost,
    };

    let embedding = Arc::new(matrix(VOCAB, HIDDEN, 7));
    let loaded = Loaded {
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
    };
    Decoder::with_experts(Arc::new(Backend::new()), (), loaded, made).unwrap()
}

/// A matrix of the rows' type, of made-up values seeded by `seed`.
fn matrix(rows: usize, cols: usize, seed: usize) -> Matrix {
    let bytes = typed(T, &values(rows * cols, seed));
    let view = TensorView::new(TensorDesc::new(T, [rows, cols]), &bytes).unwrap();
    Linear::<Dense>::matrix(&Backend::new(), &DenseMatrix::new(view).unwrap().into()).unwrap()
}

/// The toy described: its experts' records under `layers.0.experts`, its router `layers.0.router`.
fn described() -> Spec<Choices> {
    let experts = ExpertsSpec {
        router: RouterSpec {
            name: "router".into(),
            rounded: false,
            pick: None,
        },
        ..ExpertsSpec::new(ShiftedSpec { inner: INNER })
    };
    let route = RouteSpec {
        rounded: true,
        order: CombineOrder::ExpertId,
        weigh: OfScoresSpec {
            normalize: Normalize::Always,
            epsilon: 0.0,
            scale: 1.5,
            rounded: true,
        },
    };
    let embedding = Name::root("embed");
    Spec::new(HIDDEN)
        .routes(RoutesSpec {
            experts: COUNT,
            top: TOP,
            route,
        })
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

/// The toy's tensors as [`described`] names them.
fn tensors() -> TensorFile {
    let mut file = TensorFile::default();
    records(&mut file, "layers.0.experts.");
    let mut put = |name: &str, dtype, shape: &[usize], values: &[f32]| {
        let tensor = (TensorDesc::new(dtype, shape), typed(dtype, values));
        file.tensors.insert(name.into(), tensor);
    };
    put(
        "layers.0.router.weight",
        DType::F32,
        &[COUNT, HIDDEN],
        &values(COUNT * HIDDEN, 50),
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

/// The model that [`described`] describes, of `file`, its experts all held.
fn composed(file: &TensorFile) -> Result<Built> {
    let resolved = described().resolve()?.typed(&Dense, file)?;
    let mut catalog = ExpertCatalog::default();
    for (names, params) in resolved.experts()? {
        catalog.add_held(&Dense, file, params, &names)?;
    }
    let catalog = Arc::new(catalog);
    let store = held(&catalog, file);
    build_with(
        resolved,
        Arc::new(Backend::new()),
        &Dense,
        file,
        (catalog, store),
    )
}

/// The bits of `model`'s scores after its prompt, then after each token decoded, a step each, from a state that `start` makes.
fn scores<A: Drive<Backend>>(model: (&A, &A::Config), start: impl Fn(&A) -> A::State) -> Vec<u32> {
    let tokens: Vec<u32> = PROMPT.iter().chain(&DECODED).copied().collect();
    let cuts = [PROMPT.len(), 1, 1];
    let read = steps::read(start, &Backend::new(), model, (&tokens, &cuts));
    read.into_iter().map(f32::to_bits).collect()
}

#[test]
fn experts_of_a_kind_of_its_own_composed_in_code_run_by_parts_as_by_hand() {
    let model = composed(&tensors()).unwrap();
    let toy = by_hand();

    let ran = scores((&model, model.config()), |model| model.state().unwrap());
    assert_ne!(ran, Vec::<u32>::new());
    assert_eq!(
        ran,
        scores((&toy, toy.config()), |toy| toy.state().unwrap())
    );

    // Each record's vector counts: without it, the scores differ.
    let mut unshifted = tensors();
    for (name, (desc, bytes)) in &mut unshifted.tensors {
        if name.ends_with(".shift.weight") {
            *bytes = typed(desc.dtype, &[0.0; INNER]);
        }
    }
    let unshifted = composed(&unshifted).unwrap();
    assert_ne!(
        scores((&unshifted, unshifted.config()), |model| model
            .state()
            .unwrap()),
        ran
    );

    // A running config made alone plans as the built one does.
    let backend = Backend::new();
    let alone = Running::from(Arc::clone(model.config().resolved()));
    let shape = StepShape::Prefill {
        tokens: PROMPT.len(),
    };
    let (built, alone) = (
        Built::plan(model.config(), shape, &mut PlanCtx::new(&backend)).unwrap(),
        Built::plan(&alone, shape, &mut PlanCtx::new(&backend)).unwrap(),
    );
    assert_eq!(built.stages(), alone.stages());
}
