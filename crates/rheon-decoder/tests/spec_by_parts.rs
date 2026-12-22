//! A made-up model composed in code whose experts are of a kind of its own, with a vector beside their matrices, which no backend's
//! kernels run: run by parts, it gives the scores of the same model made by hand, prompt and decode.

use std::sync::Arc;

use rheon_backend_cpu::{Backend, Buffer};
use rheon_core::{
    Activations, Architecture as _, CombineOrder, Dense, Expert, ExpertCatalog, ExpertKey,
    QuantFormat, Records, Result, Set, TensorDesc, TensorFile,
    capability::ExactOn,
    ir::{PlanCtx, StepShape},
};
use rheon_decoder::{
    Decoder, Gated, NoDraft, NoTokens, Routed, Table,
    spec::{
        self, Composed, Describe, DescribesExpert, Named, OfScoresSpec, RouteSpec, RoutedExperts,
        RoutesSpec, Running, Spec, build_with,
    },
};
use rheon_experts::Resident;
use rheon_layers::{
    moe::{
        Best, Binary, ByParts, ExactFormula, ExpertSteps, Formula, Normalize, OfScores,
        OfScoresParams, OnHost, Parted, PartedParams, PartedWeights, Softmax, Steps, Unary, Values,
    },
    residual::Plain,
};
use rheon_mixers::Attention;

use made::{
    alone::{self, Alone, COUNT, HIDDEN, T},
    typed, values,
};

mod made;

const INNER: usize = 6;
const TOP: usize = 2;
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

/// The same steps for every call, as the cut test shows.
impl ExactFormula for Shifted {}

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

type Toy = Decoder<Alone, Backend, Routed<Backend, Mine, Route, Resident<Backend>>>;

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
        matrix: Buffer::from_f32s(&alone::router()),
        bias: None,
        pick: Vec::new(),
        eligible: Vec::new(),
    };
    let made = Routed {
        store: alone::held(&catalog, &file),
        catalog,
        route,
        routers: [(0, router)].into(),
        routed: OnHost,
    };

    Decoder::with_experts(Arc::new(Backend::new()), (), alone::loaded(), made).unwrap()
}

/// The toy described.
fn described() -> Spec<Choices> {
    let route = RouteSpec {
        rounded: true,
        order: CombineOrder::ExpertId,
        weigh: OfScoresSpec {
            normalize: Normalize::Always,
            epsilon: 0.0,
            scale: 1.5,
            rounded: true,
        },
        pick: (),
    };
    let routes = RoutesSpec {
        experts: COUNT,
        top: TOP,
        route,
    };
    alone::described(routes, ShiftedSpec { inner: INNER }, None)
}

/// The toy's tensors as [`described`] names them.
fn tensors() -> TensorFile {
    let mut file = alone::tensors();
    records(&mut file, "layers.0.experts.");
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
    let store = alone::held(&catalog, file);
    build_with(
        resolved,
        Arc::new(Backend::new()),
        &Dense,
        file,
        (catalog, store),
    )
}

#[test]
fn experts_of_a_kind_of_its_own_composed_in_code_run_by_parts_as_by_hand() {
    let model = composed(&tensors()).unwrap();
    let toy = by_hand();

    let ran = alone::scores(
        (&model, model.config()),
        |model| model.state().unwrap(),
        [&PROMPT, &DECODED],
    );
    assert_ne!(ran, Vec::<u32>::new());
    assert_eq!(
        ran,
        alone::scores(
            (&toy, toy.config()),
            |toy| toy.state().unwrap(),
            [&PROMPT, &DECODED]
        )
    );

    // Each record's vector counts: without it, the scores differ.
    let mut unshifted = tensors();
    for (name, (desc, bytes)) in &mut unshifted.tensors {
        if name.ends_with(".shift.weight") {
            *bytes = typed(desc.dtype, &[0.0; INNER]);
        }
    }
    let unshifted = composed(&unshifted).unwrap();
    let start = |model: &Built| model.state().unwrap();
    let unshifted = alone::scores((&unshifted, unshifted.config()), start, [&PROMPT, &DECODED]);
    assert_ne!(unshifted, ran);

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

#[test]
fn experts_run_by_parts_give_each_row_alone_however_a_prompt_is_cut() {
    fn exact<A: ExactOn<Backend>>(_: &A) {}
    let model = composed(&tensors()).unwrap();
    exact(&model);

    let tokens: Vec<u32> = PROMPT.iter().chain(&DECODED).copied().collect();
    let start = |model: &Built| model.state().unwrap();
    let read = |cuts: &[usize]| alone::scores_cut((&model, model.config()), start, (&tokens, cuts));

    // Whole, then decoded; in pieces; a token a step; all at once.
    let whole = read(&[6, 1, 1]);
    assert_ne!(whole, Vec::<u32>::new());
    for cuts in [&[2, 4, 1, 1][..], &[1; 8], &[8]] {
        assert_eq!(read(cuts), whole, "{cuts:?}");
    }
}
