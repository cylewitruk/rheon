//! Routers and experts of several families, made of parts, against their authors' public code. `fixtures/generate_parts.py`
//! records that.

mod common;

use std::{assert_matches, collections::HashMap, ops::Range, sync::Arc};

use common::{Case, NAMED_TYPES, bits, buffer, empty, read, round, run, values};
use rheon_backend_cpu::{Backend, Buffer};
use rheon_core::{
    Activations, Batch as _, CombineOrder, DType, Dense, Error, Expert, ExpertCatalog, Picks,
    Priority, QuantFormat, RecordArithmetic, Records, Result, RouteRow, Routing, Set, TensorDesc,
    TensorSource, TensorView,
};
use rheon_experts::{OnDemand, SourceReader};
use rheon_layers::moe::{
    Best, Binary, ByParts, Elementwise, ExpertSteps, Formula, Normalize, OfScores, OfScoresParams,
    Parted, PartedParams, PartedWeights, Pick, Raw, RoundedSoftmax, Routes, RunsExperts, Score,
    Softmax, SoftmaxOfPicks, SqrtSoftplus, Steps, Table, Unary, Values, Weigh, request,
};

const HIDDEN: usize = 12;
const INNER: usize = 10;
const EXPERTS: usize = 8;
const TOP: usize = 3;
const VOCAB: usize = 30;
fn recorded(case: &str, t: (&str, DType)) -> Case {
    common::case("reference_parts", case, t)
}

/// Failure produced by this test fixture.
#[derive(Debug, thiserror::Error)]
enum FixtureError {
    /// The remaining operations failed.
    #[error("the rest")]
    Rest,
    /// A subsequent operation failed.
    #[error("what comes after")]
    Later,
}

/// What values of a case may be apart, relative to the largest of their row.
fn limit(case: &Case) -> f32 {
    match case.dtype {
        DType::F32 => 1e-6,
        _ => 1.0 / 128.0,
    }
}

/// Routes a case's rows in parts.
fn routed<S: Score, P: Pick, W: Weigh>(
    case: &Case,
    weigh: W::Params,
    bias: Option<&str>,
    pick: P::Weights,
    eligible: Vec<bool>,
) -> Routing {
    type Way<S, P, W> = Parted<S, P, W>;
    let params = PartedParams {
        dtype: case.dtype,
        logits: case.dtype,
        hidden: HIDDEN,
        experts: EXPERTS,
        top: TOP,
        weigh,
        order: CombineOrder::ExpertId,
    };
    let weights = PartedWeights {
        matrix: Buffer::from_f32s(&case.floats("weight")),
        bias: bias.map(|name| Buffer::from_f32s(&case.floats(name))),
        pick,
        eligible,
    };
    let x = case.buffer(&Backend::new(), "x");
    let rows = case.tensor("x").desc().shape[0];
    let mut out = empty(&<Way<S, P, W> as Routes<Backend>>::route(&params, rows));
    run(|b, batch| Way::<S, P, W>::encode(b, batch, &params, &weights, &x, None, &mut out));
    let tokens = P::TOKENS.then(|| case.buffer(&Backend::new(), "tokens"));
    Way::<S, P, W>::land(&Backend::new(), &params, &weights, &out, tokens.as_ref()).unwrap()
}

/// Checks that rows pick what the authors' code picks, and weigh it nearly the same.
fn same_routes(case: &Case, got: &Routing) {
    let (ids, weights) = (case.ints("ids"), case.floats("weights"));
    assert_eq!(got.rows.len() * TOP, ids.len());
    assert!(
        got.rows
            .iter()
            .all(|r| r.ids.len() == TOP && r.weights.iter().all(|w| w.is_finite()))
    );
    let want = ids.chunks(TOP).zip(weights.chunks(TOP));
    for (row, (got, (ids, weights))) in got.rows.iter().zip(want).enumerate() {
        let sorted = |ids: &[u32], weights: &[f32]| {
            let mut pairs: Vec<_> = ids.iter().copied().zip(weights.to_vec()).collect();
            pairs.sort_by_key(|p| p.0);
            pairs
        };
        let own: Vec<u32> = got.ids.iter().map(|&id| id.into()).collect();
        let (got, want) = (sorted(&own, &got.weights), sorted(ids, weights));
        let picks = |pairs: &[(u32, f32)]| pairs.iter().map(|p| p.0).collect::<Vec<_>>();
        assert_eq!(picks(&got), picks(&want), "{} row {row}", case.key);
        for (got, want) in got.iter().zip(&want) {
            let apart = (got.1 - want.1).abs();
            assert!(
                apart <= limit(case) * want.1.abs().max(0.1),
                "{} row {row}: {got:?} {want:?}",
                case.key
            );
        }
    }
}

const SCALED: OfScoresParams = OfScoresParams {
    normalize: Normalize::Always,
    epsilon: 1e-20,
    scale: 1.5,
    to: None,
};

/// `DeepSeek-V4`: a learned choice, and one by a table of tokens whose weights come from the activations.
#[test]
fn a_choice_by_score_or_by_token_matches_the_authors_code() {
    for dtype in NAMED_TYPES {
        let case = recorded("best", dtype);
        let bias = case.floats("e_score_correction_bias");
        let got = routed::<SqrtSoftplus, Best, OfScores>(&case, SCALED, None, bias, vec![]);
        same_routes(&case, &got);

        let case = recorded("table", dtype);
        let table: Arc<[u16]> = case
            .ints("tid2eid")
            .iter()
            .map(|&e| u16::try_from(e).unwrap())
            .collect();
        let got = routed::<SqrtSoftplus, Table, OfScores>(&case, SCALED, None, table, vec![]);
        same_routes(&case, &got);
        // The table's order is kept.
        let want: Vec<u32> = case.ints("ids");
        let ids = got
            .rows
            .iter()
            .flat_map(|r| r.ids.iter().map(|&id| u32::from(id)));
        assert!(ids.eq(want));
    }
}

/// gpt-oss: a bias on the logits, and a softmax of the picks alone.
#[test]
fn a_softmax_of_the_picks_matches_the_authors_code() {
    for dtype in NAMED_TYPES {
        let case = recorded("oss", dtype);
        let got = routed::<Raw, Best, SoftmaxOfPicks>(&case, (), Some("bias"), vec![], vec![]);
        same_routes(&case, &got);
    }
}

/// `Qwen3`: a softmax of all scores in `f32`, whose weights are rounded to the rows' type at the end.
#[test]
fn a_softmax_of_all_scores_matches_the_authors_code() {
    for dtype in NAMED_TYPES {
        for (name, normalize) in [("false", Normalize::Never), ("true", Normalize::Always)] {
            let case = recorded(&format!("softmax_{name}"), dtype);
            let weigh = OfScoresParams {
                normalize,
                epsilon: 0.0,
                scale: 1.0,
                to: Some(dtype.1),
            };
            let got = routed::<Softmax, Best, OfScores>(&case, weigh, None, vec![], vec![]);
            same_routes(&case, &got);
            let weights = got.rows.iter().flat_map(|r| &r.weights);
            assert!(
                weights
                    .clone()
                    .all(|&w| round(dtype.1, w).to_bits() == w.to_bits())
            );
            assert!(got.rows.len() > 1);
        }
    }
}

/// An expert that isn't eligible is never picked, and the others' scores and weights don't change.
#[test]
fn a_mask_changes_picks_and_not_scores() {
    let case = recorded("best", NAMED_TYPES[0]);
    let bias = case.floats("e_score_correction_bias");
    let weigh = OfScoresParams {
        normalize: Normalize::Never,
        ..SCALED
    };
    let route = |eligible: Vec<bool>| {
        routed::<SqrtSoftplus, Best, OfScores>(&case, weigh, None, bias.clone(), eligible)
    };
    let all = route(vec![]);
    let hidden = all.rows[0].ids[0];
    let masked = route((0..EXPERTS).map(|e| e != usize::from(hidden)).collect());
    assert_eq!(masked.rows[0].ids[..TOP - 1], all.rows[0].ids[1..]);
    assert_eq!(masked.rows[0].weights[..TOP - 1], all.rows[0].weights[1..]);
    assert!(masked.rows.iter().all(|r| !r.ids.contains(&hidden)));
    // Nor do the scores of a softmax, which depend on every logit.
    let case = recorded("softmax_false", NAMED_TYPES[0]);
    let route =
        |eligible| routed::<Softmax, Best, OfScores>(&case, weigh, None, vec![], eligible).rows;
    let all = &route(vec![])[0];
    let masked = &route((0..EXPERTS).map(|e| e != usize::from(all.ids[0])).collect())[0];
    assert_eq!(masked.ids[..TOP - 1], all.ids[1..]);
    assert_eq!(masked.weights[..TOP - 1], all.weights[1..]);

    let case = recorded("best", NAMED_TYPES[0]);
    let route = |eligible: Vec<bool>| {
        routed::<SqrtSoftplus, Best, OfScores>(&case, weigh, None, bias.clone(), eligible)
    };
    // With fewer eligible than picks, a row has fewer.
    let one = route((0..EXPERTS).map(|e| e == 5).collect());
    assert!(one.rows.iter().all(|r| r.ids == [5]));
}

/// A pick of an expert that there isn't.
struct Beyond;

impl Pick for Beyond {
    type Weights = ();

    const TOKENS: bool = false;

    fn pick(
        (): &(),
        _: usize,
        scores: &[f32],
        _: impl Fn(usize) -> bool,
        _: Option<u32>,
    ) -> Result<Vec<usize>> {
        Ok(vec![scores.len()])
    }
}

#[test]
fn a_pick_out_of_range_is_an_error() {
    type Way = Parted<Raw, Beyond, SoftmaxOfPicks>;
    let params = PartedParams {
        dtype: DType::F32,
        logits: DType::F32,
        hidden: HIDDEN,
        experts: EXPERTS,
        top: 1,
        weigh: (),
        order: CombineOrder::ExpertId,
    };
    let weights = PartedWeights {
        matrix: empty(&TensorDesc::new(DType::F32, [EXPERTS, HIDDEN])),
        bias: None,
        pick: (),
        eligible: Vec::new(),
    };
    let route = empty(&<Way as Routes<Backend>>::route(&params, 2));
    let got = Way::land(&Backend::new(), &params, &weights, &route, None);
    assert_matches!(got, Err(Error::Mismatch(_)));
}

/// A table needs exactly the rows' tokens.
#[test]
fn tokens_of_other_rows_are_refused() {
    type Way = Parted<Raw, Table, SoftmaxOfPicks>;
    let params = PartedParams {
        dtype: DType::F32,
        logits: DType::F32,
        hidden: HIDDEN,
        experts: EXPERTS,
        top: 1,
        weigh: (),
        order: CombineOrder::ExpertId,
    };
    let weights = PartedWeights {
        matrix: empty(&TensorDesc::new(DType::F32, [EXPERTS, HIDDEN])),
        bias: None,
        pick: Arc::from([0; VOCAB]),
        eligible: Vec::new(),
    };
    let route = empty(&<Way as Routes<Backend>>::route(&params, 2));
    let land = |tokens: Option<&Buffer>| {
        Way::land(&Backend::new(), &params, &weights, &route, tokens).map(|r| r.rows.len())
    };
    let tokens = |bytes| Buffer::from_bytes(vec![0; bytes]);
    assert_eq!(land(Some(&tokens(8))).unwrap(), 2);
    for bytes in [4, 9, 12] {
        assert_matches!(
            land(Some(&tokens(bytes))),
            Err(Error::Mismatch(_)),
            "{bytes}"
        );
    }
    assert_matches!(land(None), Err(Error::Mismatch(_)));
}

type Two = fn(f32, f32) -> f32;

/// Each is computed in `f32` and rounded once. A setting isn't rounded first, except a clamp's.
#[test]
fn a_step_is_rounded_once() {
    let sigmoid = |v: f32| 1.0 / (1.0 + (-v).exp());
    // Neither is a `bf16`.
    let (by, limit) = (0.303_f32, 0.707_f32);
    for (_, t) in NAMED_TYPES {
        let (x, y) = (values(t, 60, 3), values(t, 60, 8));
        let (low, high) = (round(t, -limit), round(t, limit));
        assert_eq!(t == DType::F32, high.to_bits() == limit.to_bits());
        let ones: [(Unary, &dyn Fn(f32) -> f32); 8] = [
            (Unary::Copy, &|v| v),
            (Unary::Silu, &|v| v * sigmoid(v)),
            (Unary::Sigmoid, &sigmoid),
            (Unary::Relu, &|v| v.max(0.0)),
            (Unary::Square, &|v| v * v),
            (Unary::Scale(by), &|v| v * by),
            (Unary::Offset(by), &|v| v + by),
            (
                Unary::Clamp {
                    low: Some(-limit),
                    high: Some(limit),
                },
                &|v| v.clamp(low, high),
            ),
        ];
        let desc = TensorDesc::new(t, [60]);
        for (op, f) in ones {
            let mut out = empty(&desc);
            run(|b, batch| Elementwise::unary(b, batch, t, op, &buffer(t, &x), &mut out));
            for (got, &v) in read(t, &out).iter().zip(&x) {
                let want = round(t, f(v));
                let near = matches!(op, Unary::Silu | Unary::Sigmoid) && t == DType::F32;
                let limit = if near { 1e-6 } else { 0.0 };
                assert!((got - want).abs() <= limit, "{op:?} {t:?} of {v}");
            }
        }
        let twos: [(Binary, Two); 2] = [
            (Binary::Add, |a, b| a + b),
            (Binary::Multiply, |a, b| a * b),
        ];
        for (op, f) in twos {
            let mut out = empty(&desc);
            let (a, b) = (buffer(t, &x), buffer(t, &y));
            run(|backend, batch| Elementwise::binary(backend, batch, t, op, &a, &b, &mut out));
            let want: Vec<f32> = x.iter().zip(&y).map(|(&a, &b)| round(t, f(a, b))).collect();
            assert_eq!(bits(&read(t, &out)), bits(&want), "{op:?} {t:?}");
        }
        // NaN stays NaN in a clamp.
        let mut out = empty(&TensorDesc::new(t, [1]));
        let clamp = Unary::Clamp {
            low: Some(-1.0),
            high: Some(1.0),
        };
        let nan = buffer(t, &[f32::NAN]);
        run(|b, batch| Elementwise::unary(b, batch, t, clamp, &nan, &mut out));
        assert!(read(t, &out)[0].is_nan());

        // Each row by its own scale.
        let (x, scales) = (values(t, 6, 31), values(t, 2, 32));
        let mut out = empty(&TensorDesc::new(t, [6]));
        let (rows, by) = (buffer(t, &x), buffer(t, &scales));
        run(|b, batch| Elementwise::scale_rows(b, batch, t, 3, &by, &rows, &mut out));
        let want: Vec<f32> = (x.chunks(3).zip(&scales))
            .flat_map(|(row, s)| row.iter().map(move |v| round(t, v * s)))
            .collect();
        assert_eq!(bits(&read(t, &out)), bits(&want), "{t:?}");
    }
}

#[test]
fn a_rounded_softmax_rounds_each_score_to_the_logits_type() {
    for (_, t) in NAMED_TYPES {
        let mut scores = vec![0.3, -1.2, 2.0, 0.7];
        let mut exact = scores.clone();
        assert_eq!(RoundedSoftmax::score(t, &mut scores), t);
        assert_eq!(Softmax::score(t, &mut exact), DType::F32);
        let want: Vec<f32> = exact.iter().map(|&v| round(t, v)).collect();
        assert_eq!(bits(&scores), bits(&want));
    }
}

/// gpt-oss's expert: biases, and a gate whose sigmoid is steeper.
struct Steep;

#[derive(Clone, Copy, Debug, PartialEq)]
struct SteepParams {
    dtype: DType,
    alpha: f32,
    limit: f32,
}

impl Expert for Steep {
    type Params = SteepParams;

    fn shapes(_: &SteepParams) -> Vec<[usize; 2]> {
        let gate = [[INNER, HIDDEN], [INNER, 1]];
        [gate, gate, [[HIDDEN, INNER], [HIDDEN, 1]]].concat()
    }

    fn activations(params: &SteepParams) -> Activations {
        Activations {
            dtype: params.dtype,
            width: HIDDEN,
        }
    }
}

impl Formula for Steep {
    fn encode<B: ExpertSteps<Q>, Q: QuantFormat, R: Records<Q::Layout>>(
        steps: &mut Steps<'_, B, Q, R>,
        params: &SteepParams,
        x: &Values<B>,
    ) -> Result<Values<B>> {
        let gate = steps.product(0, x)?;
        let gate = steps.plus(1, &gate)?;
        let up = steps.product(2, x)?;
        let up = steps.plus(3, &up)?;
        let high = Some(params.limit);
        let gate = steps.unary(Unary::Clamp { low: None, high }, &gate)?;
        let low = Some(-params.limit);
        let up = steps.unary(Unary::Clamp { low, high }, &up)?;
        let steep = steps.unary(Unary::Scale(params.alpha), &gate)?;
        let steep = steps.unary(Unary::Sigmoid, &steep)?;
        let gated = steps.binary(Binary::Multiply, &gate, &steep)?;
        let up = steps.unary(Unary::Offset(1.0), &up)?;
        let act = steps.binary(Binary::Multiply, &up, &gated)?;
        let out = steps.product(4, &act)?;
        steps.plus(5, &out)
    }
}

/// A formula that fails after it has recorded a product.
struct Broken;

impl Expert for Broken {
    type Params = SteepParams;

    fn shapes(params: &SteepParams) -> Vec<[usize; 2]> {
        Steep::shapes(params)
    }

    fn activations(params: &SteepParams) -> Activations {
        Steep::activations(params)
    }
}

impl Formula for Broken {
    fn encode<B: ExpertSteps<Q>, Q: QuantFormat, R: Records<Q::Layout>>(
        steps: &mut Steps<'_, B, Q, R>,
        _: &SteepParams,
        x: &Values<B>,
    ) -> Result<Values<B>> {
        let gate = steps.product(0, x)?;
        steps.product(4, &gate)?;
        Err(Error::capability(FixtureError::Rest))
    }
}

/// What it recorded is taken back, and what was recorded before stays.
#[test]
fn a_formula_that_fails_leaves_nothing_in_the_batch() {
    type Mine = Set<Broken, Dense, ByParts>;
    let case = recorded("expert", NAMED_TYPES[0]);
    let params = SteepParams {
        dtype: case.dtype,
        alpha: 1.0,
        limit: 1.0,
    };
    let names: Vec<Vec<String>> = (0..2)
        .map(|e| PARTS.map(|part| format!("{e}.{part}")).into())
        .collect();
    let mut catalog = ExpertCatalog::<Mine>::default();
    let source = unpacked(&case);
    catalog.add(&Dense, &source, 0, params, &names).unwrap();
    let catalog = Arc::new(catalog);
    let reader = SourceReader::new(Arc::clone(&catalog), source);
    // Room for one expert, so that the next can't load while anything still uses the first.
    let store = OnDemand::new(Arc::new(Backend::new()), 1, reader).unwrap();
    let route = |expert| Routing {
        rows: vec![RouteRow {
            ids: vec![expert],
            weights: vec![1.0],
        }],
        order: CombineOrder::ExpertId,
    };
    let demand = |expert| request(&store, 0, &Picks::all(&route(expert)), Priority::Demand);
    let (x, mut before, mut after) = (
        buffer(DType::F32, &[2.0; HIDDEN]),
        empty(&TensorDesc::new(DType::F32, [HIDDEN])),
        empty(&TensorDesc::new(DType::F32, [1, HIDDEN])),
    );
    run(|b, batch| {
        Elementwise::unary(b, batch, DType::F32, Unary::Square, &x, &mut before)?;
        let records = catalog.layer(0)?;
        let got = <ByParts as RunsExperts<Backend, Mine>>::experts(
            b,
            batch,
            &params,
            records,
            &RecordArithmetic::default(),
            &x,
            demand(0)?,
            &mut after,
        );
        assert_matches!(got, Err(Error::Capability(_)));
        // Nor does it keep experts that it took, if it fails later.
        let taken = demand(1)?;
        let got: Result<()> = batch.atomically(|batch| {
            for expert in taken {
                batch.retain(expert.lease);
            }
            Err(Error::capability(FixtureError::Later))
        });
        assert_matches!(got, Err(Error::Capability(_)));
        demand(0).map(drop)
    });
    assert_eq!(read(DType::F32, &before), [4.0; HIDDEN]);
    assert_eq!(read(DType::F32, &after), [0.0; HIDDEN]);
}

/// The matrices of a checkpoint that packs gate and up channel by channel, and stores them by inputs.
struct Unpacked(HashMap<String, (TensorDesc, Vec<u8>)>);

impl TensorSource for Unpacked {
    fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        let (desc, bytes) = self.0.get(name)?;
        TensorView::new(desc.clone(), bytes).ok()
    }
}

const PARTS: [&str; 6] = ["gate", "gate_bias", "up", "up_bias", "down", "down_bias"];

fn unpacked(case: &Case) -> Unpacked {
    let mut tensors = HashMap::new();
    let mut put =
        |expert: usize, part: &str, shape: [usize; 2], at: &dyn Fn(usize, usize) -> f32| {
            let values = (0..shape[0]).flat_map(|r| (0..shape[1]).map(move |c| (r, c)));
            let bytes = values.flat_map(|(r, c)| at(r, c).to_le_bytes()).collect();
            let desc = TensorDesc::new(DType::F32, shape);
            tensors.insert(format!("{expert}.{part}.weight"), (desc, bytes));
        };
    let [gate_up, gate_up_bias, down, down_bias] = [
        "gate_up_proj",
        "gate_up_proj_bias",
        "down_proj",
        "down_proj_bias",
    ]
    .map(|name| case.floats(name));
    for e in 0..EXPERTS {
        for (first, part) in ["gate", "up"].into_iter().enumerate() {
            put(e, part, [INNER, HIDDEN], &|r, c| {
                gate_up[(e * HIDDEN + c) * 2 * INNER + 2 * r + first]
            });
            put(e, &format!("{part}_bias"), [INNER, 1], &|r, _| {
                gate_up_bias[e * 2 * INNER + 2 * r + first]
            });
        }
        put(e, "down", [HIDDEN, INNER], &|r, c| {
            down[(e * INNER + c) * HIDDEN + r]
        });
        put(e, "down_bias", [HIDDEN, 1], &|r, _| {
            down_bias[e * HIDDEN + r]
        });
    }
    Unpacked(tensors)
}

/// The case's experts, run by parts.
type Steeps = Set<Steep, Dense, ByParts>;

/// Their store.
type Held = OnDemand<Backend, SourceReader<Steeps, Unpacked>>;

/// The settings of the case's experts, their catalog, and a store of them all.
fn steep(case: &Case) -> (SteepParams, Arc<ExpertCatalog<Steeps>>, Held) {
    let settings = case.floats("settings");
    let params = SteepParams {
        dtype: case.dtype,
        alpha: settings[0],
        limit: settings[1],
    };
    let names: Vec<Vec<String>> = (0..EXPERTS)
        .map(|e| PARTS.map(|part| format!("{e}.{part}")).into())
        .collect();
    let mut catalog = ExpertCatalog::default();
    let source = unpacked(case);
    catalog.add(&Dense, &source, 0, params, &names).unwrap();

    let catalog = Arc::new(catalog);
    let reader = SourceReader::new(Arc::clone(&catalog), source);
    let store = OnDemand::new(Arc::new(Backend::new()), 8, reader).unwrap();
    (params, catalog, store)
}

#[test]
fn an_expert_with_biases_matches_the_authors_code() {
    for dtype in NAMED_TYPES {
        let case = recorded("expert", dtype);
        let (params, catalog, store) = steep(&case);
        let picks = case.ints("picks");
        let route = Routing {
            rows: picks
                .iter()
                .map(|&e| RouteRow {
                    ids: vec![u16::try_from(e).unwrap()],
                    weights: vec![1.0],
                })
                .collect(),
            order: CombineOrder::ExpertId,
        };
        let activations = Steep::activations(&params);
        let mut out = empty(&activations.rows(picks.len()));
        let x = case.buffer(&Backend::new(), "x");
        run(|b, batch| {
            let experts = request(&store, 0, &Picks::all(&route), Priority::Demand)?;
            let records = catalog.layer(0)?;
            <ByParts as RunsExperts<Backend, Steeps>>::block(
                b,
                batch,
                records.params(),
                records,
                &RecordArithmetic::default(),
                &x,
                &route,
                experts,
                &mut out,
            )
        });
        let (got, want) = (read(case.dtype, &out), case.floats("out"));
        assert_eq!(got.len(), want.len());
        assert!(got.iter().all(|v| v.is_finite()));
        let rows = got.chunks(HIDDEN).zip(want.chunks(HIDDEN));
        for (row, (got, want)) in rows.enumerate() {
            let largest = want.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
            let apart = got
                .iter()
                .zip(want)
                .fold(0.0_f32, |m, (g, w)| m.max((g - w).abs()));
            assert!(
                apart <= 2.0 * limit(&case) * largest,
                "{} row {row}",
                case.key
            );
        }
        // Rounding in other places would change many more last digits.
        let same = bits(&got)
            .iter()
            .zip(&bits(&want))
            .filter(|(g, w)| g == w)
            .count();
        if case.dtype == DType::BF16 {
            assert!(same * 100 >= want.len() * 95, "{same} of {}", want.len());
        }
    }
}

/// Experts of steps give a row the bytes they give it alone, whichever rows are beside it: rows that share experts, pick several, or
/// none.
#[test]
fn a_rows_block_by_steps_is_the_same_alone_and_among_others() {
    for dtype in NAMED_TYPES {
        let case = recorded("expert", dtype);
        let (params, catalog, store) = steep(&case);

        let rows = 7;
        let x = values(case.dtype, rows * HIDDEN, 71);
        let picked: Vec<RouteRow> = (0..rows)
            .map(|row| match row {
                2 => RouteRow::default(),
                _ => RouteRow {
                    ids: [row, row + 2]
                        .map(|e| u16::try_from(e % EXPERTS).unwrap())
                        .into(),
                    weights: vec![0.75, 0.25],
                },
            })
            .collect();
        let block = |at: Range<usize>| {
            let route = Routing {
                rows: picked[at.clone()].to_vec(),
                order: CombineOrder::ExpertId,
            };
            let x = buffer(case.dtype, &x[at.start * HIDDEN..at.end * HIDDEN]);
            let mut out = empty(&Steep::activations(&params).rows(at.len()));
            run(|b, batch| {
                let experts = request(&store, 0, &Picks::all(&route), Priority::Demand)?;
                <ByParts as RunsExperts<Backend, Steeps>>::block(
                    b,
                    batch,
                    &params,
                    catalog.layer(0)?,
                    &RecordArithmetic::default(),
                    &x,
                    &route,
                    experts,
                    &mut out,
                )
            });
            out.to_bytes()
        };

        let whole = block(0..rows);
        assert!(whole.iter().any(|&byte| byte != 0));
        let alone: Vec<u8> = (0..rows).flat_map(|row| block(row..row + 1)).collect();
        assert_eq!(alone, whole, "{}, alone", case.key);
        let cut = [0..3, 3..5, 5..rows].map(block).concat();
        assert_eq!(cut, whole, "{}, cut", case.key);
    }
}
