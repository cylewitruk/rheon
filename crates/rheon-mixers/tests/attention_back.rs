//! Attention's backward with terms, against autograd in `torch` (`fixtures/generate_attention_back.py`), in `f32` and near it in
//! `bf16`, and numerical gradients: grouped and gated keys, two sequences with kept rows, a layer that reads the step's rows that
//! another writes, and each arm of `Either` and `Same`.

use std::{
    assert_matches,
    cell::{Cell, RefCell},
    collections::HashMap,
    sync::Arc,
};

use rheon_backend_cpu::{Backend, Batch, Buffer, low_rank_counts};
use rheon_core::{
    Backend as _, Completion as _, DType, Dense, DeviceBuffer as _, Error, QuantFormat, Queue as _,
    Result, WeightArithmetic,
    ir::{Effect, StepShape},
    tensor::TensorError,
};
use rheon_layers::{
    attn::{AttendParams, Sink, Softmax, sources::All, sources::Window},
    base::{
        AddAt, Contribution, GroupTerm, Keep, Linear, LowRank, LowRankRecord, Product,
        ProductError, Stacked, Term, TermBack, TermError, TermSlot, TermUse,
    },
};
use rheon_mixers::{
    Attention, AttentionParams, AttentionTerms, AttentionWeights, Either, GatedGrouped,
    GatedGroupedTerms, GatedGroupedWeights, Grouped, GroupedTerms, GroupedWeights, KeysBack,
    KeysCx, NoNorms, NormAgain, PartialRotary, Passed, RmsHeads, RmsHeadsWeights, Rotary, Same,
    StatesBack, TokenMixer, TokenMixerBack,
};
use rheon_states::{Access, Freeze as _, Held, Or, Place, Rows, RowsParams, State, StateBack};
use rheon_testing::{
    cause, device, fixtures,
    grown::Grown,
    values::{self, bits, near, numerical, rounded},
};

/// Failure produced by this test fixture.
#[derive(Debug, thiserror::Error)]
enum FixtureError {
    /// Writing output failed.
    #[error("an output that fails")]
    Output,
}

/// Tensor `name` of fixture `file`, as `f32`s, read once a thread: numerical gradients ask for it for each value they move.
fn fixture(file: &str, name: &str) -> Vec<f32> {
    thread_local! {
        static READ: RefCell<HashMap<(String, String), Vec<f32>>> = RefCell::new(HashMap::new());
    }
    let key = (file.to_owned(), name.to_owned());
    READ.with_borrow_mut(|read| {
        (read.entry(key))
            .or_insert_with(|| fixtures!(file, name))
            .clone()
    })
}

type Plain = Attention<Grouped, All, Sink, NoNorms, Rotary>;
type Gated = Attention<GatedGrouped, All, Softmax, RmsHeads, PartialRotary>;
type Windowed = Attention<Grouped, Window, Softmax, NoNorms, Rotary>;
type Grads = <LowRank as TermBack<Backend>>::Grads;
type Kept = <Rows as State<Backend>>::Kept;
type KeptGrad = <Rows as StateBack<Backend>>::KeptGrad;
/// Each sequence's place of the gradient of what its step wrote, if given.
type Places<'a> = Option<&'a mut [Option<Vec<Buffer>>]>;
/// Each sequence's gradient of the rows it keeps, if given.
type KeptGrads<'a> = Option<&'a mut [Option<KeptGrad>]>;
/// Each tensor's values.
type Tensors = Vec<Vec<f32>>;

const FILE: &str = "reference_attention_back";
const HIDDEN: usize = 8;
const FREQUENCIES: [f32; 3] = [1.0, 0.31, 0.097];
/// Each sequence's kept rows and step's rows.
const SEQUENCES: [(usize, usize); 2] = [(2, 3), (1, 2)];

fn attend(dtype: DType) -> AttendParams {
    AttendParams {
        dtype,
        heads: 4,
        key_heads: 2,
        key: 6,
        value: 4,
        scale: 0.35,
    }
}

/// A product of the fixture, `[rows, cols]`, and its term.
fn product(
    prefix: &str,
    name: &str,
    [rows, cols]: [usize; 2],
) -> (
    Product<rheon_backend_cpu::Matrix, Backend>,
    LowRankRecord<Backend>,
) {
    let floats = |field: &str| fixture(FILE, &format!("{prefix}.{name}.{field}"));
    let record = LowRankRecord {
        a: Buffer::from_f32s(&floats("a")),
        b: Buffer::from_f32s(&floats("b")),
        rank: 2,
        scale: 0.5,
    };
    let product = Product {
        matrix: device::matrix(&Backend::new(), DType::F32, [rows, cols], &floats("w")),
        bias: None,
    };
    (product, record)
}

fn shape(name: &str) -> [usize; 2] {
    let p = attend(DType::F32);
    match name {
        "queries" => [p.heads * p.key, HIDDEN],
        "keys" => [p.key_heads * p.key, HIDDEN],
        "values" => [p.key_heads * p.value, HIDDEN],
        "output" => [HIDDEN, p.heads * p.value],
        _ => [p.heads * p.value, HIDDEN],
    }
}

/// Grouped keys of the fixture's `prefix`, and their terms; none for keys and values of a layer that only reads.
fn grouped(
    prefix: &str,
    writes: bool,
) -> (
    GroupedWeights<rheon_backend_cpu::Matrix, Backend>,
    GroupedTerms<TermSlot<LowRankRecord<Backend>>>,
) {
    let (queries, q) = product(prefix, "queries", shape("queries"));
    let (output, o) = product(prefix, "output", shape("output"));
    let slot = |record| Some((record, AddAt::Rounded));
    let (keyed, k, v) = if writes {
        let (keys, k) = product(prefix, "keys", shape("keys"));
        let (values, v) = product(prefix, "values", shape("values"));
        (Some([keys, values]), slot(k), slot(v))
    } else {
        (None, None, None)
    };
    let weights = GroupedWeights {
        queries,
        keyed,
        output,
    };
    let terms = GroupedTerms {
        queries: slot(q),
        keys: k,
        values: v,
        output: slot(o),
    };
    (weights, terms)
}

fn table(turned: usize) -> Arc<Buffer> {
    Arc::new(Buffer::from_f32s(&FREQUENCIES[..turned / 2]))
}

/// A mixer whose state is rows, with its rows' type, settings, weights and terms.
struct Layer<M: TokenMixer<Backend, Dense>> {
    dtype: DType,
    params: M::Params,
    weights: M::Weights,
    terms: M::Terms<LowRankRecord<Backend>>,
}

fn plain() -> Layer<Plain> {
    plain_in(DType::F32)
}

/// [`plain`], its rows of type `dtype`.
fn plain_in(dtype: DType) -> Layer<Plain> {
    let (keys, terms) = grouped("grouped", true);
    Layer {
        dtype,
        params: AttentionParams {
            hidden: HIDDEN,
            attend: attend(dtype),
            reading: (),
            combine: (),
            norms: (),
            rotation: (),
            shift: 0,
        },
        weights: AttentionWeights {
            keys,
            reading: (),
            combine: Buffer::from_f32s(&fixture(FILE, "grouped.sinks")),
            norms: (),
            rotation: table(6),
        },
        terms: AttentionTerms {
            keys: terms,
            reading: (),
        },
    }
}

fn gated() -> Layer<Gated> {
    gated_in(DType::F32)
}

/// [`gated`], its rows of type `dtype`.
fn gated_in(dtype: DType) -> Layer<Gated> {
    let (keys, terms) = grouped("gated", true);
    let (gates, g) = product("gated", "gates", shape("gates"));
    Layer {
        dtype,
        params: AttentionParams {
            hidden: HIDDEN,
            attend: attend(dtype),
            reading: (),
            combine: (),
            norms: 1e-6,
            rotation: 4,
            shift: 0,
        },
        weights: AttentionWeights {
            keys: GatedGroupedWeights {
                grouped: keys,
                gates,
            },
            reading: (),
            combine: (),
            norms: RmsHeadsWeights {
                queries: Buffer::from_f32s(&fixture(FILE, "gated.q_norm")),
                keys: Buffer::from_f32s(&fixture(FILE, "gated.k_norm")),
            },
            rotation: table(4),
        },
        terms: AttentionTerms {
            keys: GatedGroupedTerms {
                grouped: terms,
                gates: Some((g, AddAt::Rounded)),
            },
            reading: (),
        },
    }
}

fn windowed(prefix: &str, writes: bool) -> Layer<Windowed> {
    let (keys, terms) = grouped(prefix, writes);
    Layer {
        dtype: DType::F32,
        params: AttentionParams {
            hidden: HIDDEN,
            attend: attend(DType::F32),
            reading: 3,
            combine: (),
            norms: (),
            rotation: (),
            shift: 0,
        },
        weights: AttentionWeights {
            keys,
            reading: (),
            combine: (),
            norms: (),
            rotation: table(6),
        },
        terms: AttentionTerms {
            keys: terms,
            reading: (),
        },
    }
}

/// The gradients in progress of each of `terms`, as `slots` names them.
trait Named<S> {
    fn named(&mut self) -> Vec<(&'static str, &mut S)>;

    fn seen(&self) -> Vec<(&'static str, &S)>;
}

impl<S> Named<S> for GroupedTerms<S> {
    fn named(&mut self) -> Vec<(&'static str, &mut S)> {
        vec![
            ("queries", &mut self.queries),
            ("keys", &mut self.keys),
            ("values", &mut self.values),
            ("output", &mut self.output),
        ]
    }

    fn seen(&self) -> Vec<(&'static str, &S)> {
        vec![
            ("queries", &self.queries),
            ("keys", &self.keys),
            ("values", &self.values),
            ("output", &self.output),
        ]
    }
}

impl<S> Named<S> for GatedGroupedTerms<S> {
    fn named(&mut self) -> Vec<(&'static str, &mut S)> {
        let mut named = self.grouped.named();
        named.push(("gates", &mut self.gates));
        named
    }

    fn seen(&self) -> Vec<(&'static str, &S)> {
        let mut seen = self.grouped.seen();
        seen.push(("gates", &self.gates));
        seen
    }
}

impl<S, K: Named<S>> Named<S> for AttentionTerms<K, ()> {
    fn named(&mut self) -> Vec<(&'static str, &mut S)> {
        self.keys.named()
    }

    fn seen(&self) -> Vec<(&'static str, &S)> {
        self.keys.seen()
    }
}

/// A gradient in progress for each of `terms`' records that `trains` names.
fn grads_of<M>(layer: &Layer<M>, trains: &[&str]) -> M::Terms<Grads>
where
    M: TokenMixer<Backend, Dense>,
    M::Terms<LowRankRecord<Backend>>: Named<TermSlot<LowRankRecord<Backend>>>,
    M::Terms<Grads>: Named<TermSlot<Grads>>,
{
    let backend = Backend::new();
    let mut grads = M::Terms::<Grads>::default();
    let records = layer.terms.seen();
    for ((name, slot), (_, record)) in grads.named().into_iter().zip(records) {
        if let Some((record, at)) = record.as_ref().filter(|_| trains.contains(&name)) {
            *slot = Some((LowRank::grads(&backend, record).unwrap(), *at));
        }
    }
    grads
}

/// Each named gradient in progress, finished, `A`'s then `B`'s.
fn finished(grads: &mut impl Named<TermSlot<Grads>>) -> Vec<(&'static str, Vec<f32>)> {
    let backend = Backend::new();
    let queue = backend.new_queue().unwrap();
    let mut batch = queue.batch();
    let mut all = Vec::new();
    for (name, slot) in grads.named() {
        if let Some((grads, _)) = slot.take() {
            all.push((name, LowRank::finish(&backend, &mut batch, grads).unwrap()));
        }
    }
    queue.commit(batch).wait_host().unwrap();
    all.into_iter()
        .map(|(name, g)| (name, [g.a.to_f32s(), g.b.to_f32s()].concat()))
        .collect()
}

/// Sequences' states: their settings, each one's kept rows, and its step.
struct Steps {
    params: RowsParams,
    kept: Vec<Kept>,
    staged: Vec<<Rows as State<Backend>>::Step>,
    at: Vec<Place>,
}

/// Runs `layer` on each sequence's kept rows, and then on the steps' rows `x`, writing them; gives the steps' output and states.
fn forward<M>(
    layer: &Layer<M>,
    window: Option<usize>,
    sequences: &[(Vec<f32>, usize)],
    x: &[f32],
) -> Result<(Vec<f32>, Steps)>
where
    M: TokenMixer<Backend, Dense, State = Rows>,
{
    forward_after(layer, layer, window, sequences, x)
}

/// As [`forward`], the kept rows made by `before`: as a state an earlier chunk left, which the step's terms don't move.
fn forward_after<M>(
    before: &Layer<M>,
    layer: &Layer<M>,
    window: Option<usize>,
    sequences: &[(Vec<f32>, usize)],
    x: &[f32],
) -> Result<(Vec<f32>, Steps)>
where
    M: TokenMixer<Backend, Dense, State = Rows>,
{
    forward_as::<M, LowRank>((before, layer), window, sequences, (x, None))
}

/// As [`forward_after`], of terms `T`, the step's terms keeping in `keep`, if given.
fn forward_as<M, T>(
    (before, layer): (&Layer<M>, &Layer<M>),
    window: Option<usize>,
    sequences: &[(Vec<f32>, usize)],
    (x, keep): (&[f32], Option<&RefCell<Keep<Backend>>>),
) -> Result<(Vec<f32>, Steps)>
where
    M: TokenMixer<Backend, Dense, State = Rows>,
    T: Term<Backend, Record = LowRankRecord<Backend>>,
{
    let (b, t) = (Backend::new(), layer.dtype);
    let params = Grouped::state(&attend(t), window.and_then(std::num::NonZeroUsize::new))?;
    let encode = |layer: &Layer<M>,
                  held: Vec<Held<'_, Backend, Rows>>,
                  (x, keep): (&[f32], Option<&RefCell<Keep<Backend>>>),
                  rows: usize|
     -> Result<Vec<f32>> {
        let terms = M::borrow(&layer.terms);
        let sentinel = vec![3.5; rows * HIDDEN];
        let mut out = device::upload(&b, t, &sentinel);
        let queue = b.new_queue()?;
        let mut batch = queue.batch();
        let shape = StepShape::Prefill { tokens: rows };
        let encoded = M::encode::<T>(
            &b,
            &mut batch,
            &layer.params,
            (&layer.weights, &terms, keep),
            shape,
            &device::upload(&b, t, x),
            &mut [held],
            &mut Passed::none(),
            &mut out,
        );
        queue.commit(batch).wait_host()?;
        let out = device::read(&b, t, &out);
        // A refusal leaves its batch as it was: nothing of it written.
        if encoded.is_err() {
            assert_eq!(
                bits(&out),
                bits(&sentinel),
                "a refused layer wrote its output"
            );
        }
        encoded.map(|()| out)
    };
    let mut kept = Vec::new();
    for (prefix, _) in sequences {
        let mut state = Rows::empty(&b, &params)?;
        let rows = prefix.len() / HIDDEN;
        if rows > 0 {
            let at = Place { start: 0, rows };
            let mut step = Rows::stage(&b, &params, &state, at)?;
            let held = vec![Held {
                params: &params,
                kept: &state,
                step: Access::Write(&mut step),
                at,
            }];
            encode(before, held, (prefix, None), rows)?;
            state = Rows::kept(&b, &params, state, step, at, rows);
        }
        kept.push(state);
    }
    let at: Vec<Place> = sequences
        .iter()
        .map(|(prefix, rows)| Place {
            start: prefix.len() / HIDDEN,
            rows: *rows,
        })
        .collect();
    let mut steps = Vec::new();
    for (kept, &at) in kept.iter().zip(&at) {
        steps.push(Rows::stage(&b, &params, kept, at)?);
    }
    let held: Vec<_> = kept
        .iter()
        .zip(&mut steps)
        .zip(&at)
        .map(|((kept, step), &at)| Held {
            params: &params,
            kept,
            step: Access::Write(step),
            at,
        })
        .collect();
    let rows = at.iter().map(|at| at.rows).sum();
    let out = encode(layer, held, (x, keep), rows)?;
    Ok((
        out,
        Steps {
            params,
            kept,
            staged: steps,
            at,
        },
    ))
}

/// `layer`'s backward over `steps`, as `effect` says, from `dy`, if given: the rows' gradient, if `dx` is asked for, added to the
/// places of what the steps wrote, if given.
fn back<M>(
    layer: &Layer<M>,
    steps: &Steps,
    (effect, written): (Effect, Option<&mut [Option<Vec<Buffer>>]>),
    (x, dy): (&[f32], Option<&[f32]>),
    grads: &mut M::Terms<Grads>,
    dx: Ask<'_>,
) -> Result<Vec<f32>>
where
    M: TokenMixerBack<Backend, Dense, State = Rows>,
{
    back_kept(layer, steps, (effect, written, None), (x, dy), grads, dx)
}

/// As [`back`], adding the gradient of the rows each sequence keeps to `kept`, if given.
fn back_kept<M>(
    layer: &Layer<M>,
    steps: &Steps,
    (effect, written, kept): (Effect, Places<'_>, KeptGrads<'_>),
    (x, dy): (&[f32], Option<&[f32]>),
    grads: &mut M::Terms<Grads>,
    dx: Ask<'_>,
) -> Result<Vec<f32>>
where
    M: TokenMixerBack<Backend, Dense, State = Rows>,
{
    let b = Backend::new();
    let rows = x.len() / HIDDEN;
    let mut out = Buffer::from_f32s(&match dx {
        Ask::Added(onto) => onto.to_vec(),
        Ask::Rows(rows) => vec![7.0; rows * HIDDEN],
        Ask::No | Ask::Written => vec![7.0; rows * HIDDEN],
    });
    let mut held: Vec<_> = steps
        .kept
        .iter()
        .zip(&steps.staged)
        .zip(&steps.at)
        .map(|((kept, step), &at)| Held {
            params: &steps.params,
            kept,
            step: if effect == Effect::ReadsKept {
                Access::None
            } else {
                Access::Read(step)
            },
            at,
        })
        .collect();
    let terms = M::borrow(&layer.terms);
    let queue = b.new_queue()?;
    let mut batch = queue.batch();
    let states = StatesBack {
        effect,
        held: &mut held,
        written,
        kept_grads: kept,
    };
    let (x, dy) = (
        device::upload(&b, layer.dtype, x),
        dy.map(Buffer::from_f32s),
    );
    let shape = StepShape::Prefill { tokens: rows };
    let dx = match dx {
        Ask::No => None,
        Ask::Written | Ask::Rows(_) => Some(Contribution::written(&mut out)),
        Ask::Added(_) => Some(Contribution::added(&mut out)),
    };
    let encoded = M::encode_back::<LowRank>(
        &b,
        &mut batch,
        &layer.params,
        (&layer.weights, &terms, grads, None),
        shape,
        states,
        (&x, dy.as_ref()),
        dx,
    );
    // A refused backward's batch still runs, so that what it left encoded shows.
    queue.commit(batch).wait_host()?;
    encoded.map(|()| out.to_f32s())
}

/// What a test asks of the rows' gradient.
#[derive(Clone, Copy)]
enum Ask<'a> {
    No,
    Written,
    /// Added to these values.
    Added(&'a [f32]),
    /// Written into a buffer of this many rows.
    Rows(usize),
}

/// The fixture's sequences of `case`: each one's kept rows and step's rows, and the steps' rows joined.
fn sequences(case: &str) -> (Vec<(Vec<f32>, usize)>, Vec<f32>) {
    let mut all = Vec::new();
    let mut x = Vec::new();
    for (n, (_, rows)) in SEQUENCES.iter().enumerate() {
        all.push((fixture(FILE, &format!("{case}.kept{n}")), *rows));
        x.extend(fixture(FILE, &format!("{case}.x{n}")));
    }
    (all, x)
}

const ALL: [&str; 5] = ["queries", "keys", "values", "output", "gates"];

/// `layer`'s gradients of `case` against autograd's, each within `tolerance`: the rows' and every term's. Gives the rows'.
fn against_autograd<M>(case: &str, layer: &Layer<M>, tolerance: f32) -> Vec<f32>
where
    M: TokenMixerBack<Backend, Dense, State = Rows>,
    M::Terms<LowRankRecord<Backend>>: Named<TermSlot<LowRankRecord<Backend>>>,
    M::Terms<Grads>: Named<TermSlot<Grads>>,
{
    let (sequences, x) = sequences(case);
    let dy = fixture(FILE, &format!("{case}.dy"));
    let (_, steps) = forward(layer, None, &sequences, &x).unwrap();
    let mut grads = grads_of(layer, &ALL);
    let before = low_rank_counts().whole;
    let dx = back(
        layer,
        &steps,
        (Effect::Writes, None),
        (&x, Some(&dy)),
        &mut grads,
        Ask::Written,
    )
    .unwrap();
    // Queries are always replayed. Gated attention also needs its gates and
    // the unnormalized keys. Neither variant needs another value projection.
    let projections = if case == "grouped" { 1 } else { 3 };
    assert_eq!(low_rank_counts().whole - before, projections, "{case}");

    near(
        &dx,
        &fixture(FILE, &format!("{case}.dx")),
        tolerance,
        &format!("{case}, dx"),
    );
    let all = finished(&mut grads);
    for (name, got) in &all {
        let want = |f: &str| fixture(FILE, &format!("{case}.{name}.{f}"));
        near(
            got,
            &[want("da"), want("db")].concat(),
            tolerance,
            &format!("{case}, {name}"),
        );
    }
    assert_eq!(
        all.len(),
        ALL.len() - usize::from(case == "grouped"),
        "{case}"
    );
    // Without the rows' gradient, the terms' gradients' bytes.
    let mut without = grads_of(layer, &ALL);
    back(
        layer,
        &steps,
        (Effect::Writes, None),
        (&x, Some(&dy)),
        &mut without,
        Ask::No,
    )
    .unwrap();
    for ((name, got), (_, want)) in finished(&mut without).iter().zip(&all) {
        assert_eq!(bits(got), bits(want), "{case}, {name}");
    }
    dx
}

/// The rows' gradient of `layer` on the fixture's `case`, its kept rows and step's rows rounded to `bf16` first.
fn of_rounded_rows<M>(case: &str, layer: &Layer<M>) -> Vec<f32>
where
    M: TokenMixerBack<Backend, Dense, State = Rows>,
    M::Terms<LowRankRecord<Backend>>: Named<TermSlot<LowRankRecord<Backend>>>,
    M::Terms<Grads>: Named<TermSlot<Grads>>,
{
    let round = |v: &[f32]| rounded(DType::BF16, v);
    let (sequences, x) = sequences(case);
    let sequences: Vec<_> = (sequences.into_iter())
        .map(|(kept, rows)| (round(&kept), rows))
        .collect();
    let (x, dy) = (round(&x), fixture(FILE, &format!("{case}.dy")));
    let (_, steps) = forward(layer, None, &sequences, &x).unwrap();
    let mut grads = grads_of(layer, &[]);
    let operands = (&x[..], Some(&dy[..]));
    back(
        layer,
        &steps,
        (Effect::Writes, None),
        operands,
        &mut grads,
        Ask::Written,
    )
    .unwrap()
}

#[test]
fn grouped_attentions_gradients_are_autograds() {
    // Measured: 2.5e-7 at most.
    against_autograd("grouped", &plain(), 1e-5);
}

#[test]
fn gated_attentions_gradients_are_autograds() {
    // Measured: 4.2e-7 at most.
    against_autograd("gated", &gated(), 1e-5);
}

#[test]
fn attentions_gradients_in_bf16_are_near_autograds_in_f32() {
    // The rows, heads and reads are rounded to `bf16`, autograd's aren't. Measured: 8.6e-3 at most.
    let grouped_dx = against_autograd("grouped", &plain_in(DType::BF16), 2e-2);
    let gated_dx = against_autograd("gated", &gated_in(DType::BF16), 2e-2);

    // What is between the products is rounded too: not the bytes of the layer in `f32` given the same rounded rows.
    assert_ne!(
        bits(&grouped_dx),
        bits(&of_rounded_rows("grouped", &plain()))
    );
    assert_ne!(bits(&gated_dx), bits(&of_rounded_rows("gated", &gated())));
}

/// `layer()`'s gradients of `case` against numerical ones: the rows' and every term's.
fn against_numerical<M>(case: &str, layer: fn() -> Layer<M>)
where
    M: TokenMixerBack<Backend, Dense, State = Rows>,
    M::Terms<LowRankRecord<Backend>>: Named<TermSlot<LowRankRecord<Backend>>>,
    M::Terms<Grads>: Named<TermSlot<Grads>>,
{
    let (sequences, x) = sequences(case);
    let dy = fixture(FILE, &format!("{case}.dy"));
    let (_, steps) = forward(&layer(), None, &sequences, &x).unwrap();
    let mut grads = grads_of(&layer(), &ALL);
    let dx = back(
        &layer(),
        &steps,
        (Effect::Writes, None),
        (&x, Some(&dy)),
        &mut grads,
        Ask::Written,
    )
    .unwrap();
    let out = |x: &[f32]| forward(&layer(), None, &sequences, x).unwrap().0;
    // Measured: 2.0e-4 at most, over the terms too (gated keys' rows; 6.2e-5 grouped).
    near(
        &dx,
        &numerical(&out, &x, &dy, 1e-2),
        1e-3,
        &format!("{case}, dx"),
    );

    // Each term's `A` and `B` moved in the step alone: the kept rows are a state an earlier chunk left.
    let all = finished(&mut grads);
    for (name, got) in &all {
        let moved = |which: &str, values: &[f32]| {
            let mut moved = layer();
            for (n, slot) in moved.terms.named() {
                if n == *name {
                    let (record, _) = slot.as_mut().unwrap();
                    let buffer = Buffer::from_f32s(values);
                    if which == "a" {
                        record.a = buffer;
                    } else {
                        record.b = buffer;
                    }
                }
            }
            forward_after(&layer(), &moved, None, &sequences, &x)
                .unwrap()
                .0
        };
        let (a, b) = (
            fixture(FILE, &format!("{case}.{name}.a")),
            fixture(FILE, &format!("{case}.{name}.b")),
        );
        let want = [
            numerical(&|v| moved("a", v), &a, &dy, 1e-2),
            numerical(&|v| moved("b", v), &b, &dy, 1e-2),
        ]
        .concat();
        near(got, &want, 1e-3, &format!("{case}, {name}"));
    }
    assert_eq!(
        all.len(),
        ALL.len() - usize::from(case == "grouped"),
        "{case}"
    );
}

#[test]
fn attentions_gradients_agree_with_numerical_ones() {
    against_numerical("grouped", plain);
}

#[test]
fn gated_attentions_gradients_agree_with_numerical_ones() {
    against_numerical("gated", gated);
}

#[test]
fn a_reader_of_a_steps_rows_gives_their_writer_its_gradient() {
    let (writer, reader) = (
        windowed("shared.writer", true),
        windowed("shared.reader", false),
    );
    let kept = fixture(FILE, "shared.writer.kept");
    let (xw, xr) = (
        fixture(FILE, "shared.writer.x"),
        fixture(FILE, "shared.reader.x"),
    );
    let dy = fixture(FILE, "shared.dy");
    let sequences = [(kept, xw.len() / HIDDEN)];
    let (_, steps) = forward(&writer, Some(3), &sequences, &xw).unwrap();
    let mut reader_grads = grads_of(&reader, &["queries", "output"]);
    let mut places = vec![None];
    let dxr = back(
        &reader,
        &steps,
        (Effect::ReadsStep, Some(&mut places)),
        (&xr, Some(&dy)),
        &mut reader_grads,
        Ask::Written,
    )
    .unwrap();
    let mut writer_grads = grads_of(&writer, &["keys", "values"]);
    // The writer's output has no gradient: only its readers'.
    let dxw = back(
        &writer,
        &steps,
        (Effect::Writes, Some(&mut places)),
        (&xw, None),
        &mut writer_grads,
        Ask::Written,
    )
    .unwrap();
    assert!(places[0].is_none(), "the writer takes the sum");
    near(&dxr, &fixture(FILE, "shared.reader.dx"), 1e-5, "reader, dx");
    near(&dxw, &fixture(FILE, "shared.writer.dx"), 1e-5, "writer, dx");
    for (who, grads) in [
        ("reader", finished(&mut reader_grads)),
        ("writer", finished(&mut writer_grads)),
    ] {
        assert_eq!(grads.len(), 2, "{who}");
        for (name, got) in grads {
            let want = |f: &str| fixture(FILE, &format!("shared.{who}.{name}.{f}"));
            near(
                &got,
                &[want("da"), want("db")].concat(),
                1e-5,
                &format!("{who}, {name}"),
            );
        }
    }
    // A reader not given the place adds nothing; two whose contributions cancel leave the writer nothing to give.
    let mut grads = grads_of(&reader, &[]);
    let alone = back(
        &reader,
        &steps,
        (Effect::ReadsStep, None),
        (&xr, Some(&dy)),
        &mut grads,
        Ask::Written,
    )
    .unwrap();
    assert_eq!(bits(&alone), bits(&dxr));
    let negated: Vec<f32> = dy.iter().map(|v| -v).collect();
    let mut places = vec![None];
    for dy in [&dy, &negated] {
        back(
            &reader,
            &steps,
            (Effect::ReadsStep, Some(&mut places)),
            (&xr, Some(dy)),
            &mut grads,
            Ask::No,
        )
        .unwrap();
    }
    let sum = places[0].as_ref().unwrap();
    for tensor in sum {
        assert!(
            tensor.to_f32s().iter().all(|v| v.to_bits() == 0),
            "readers' sum"
        );
    }
    let mut writer_grads = grads_of(&writer, &["keys", "values"]);
    let dxw = back(
        &writer,
        &steps,
        (Effect::Writes, Some(&mut places)),
        (&xw, None),
        &mut writer_grads,
        Ask::Written,
    )
    .unwrap();
    assert!(dxw.iter().all(|&v| v == 0.0));
    for (_, got) in finished(&mut writer_grads) {
        assert!(got.iter().all(|&v| v == 0.0));
    }
}

/// A term reading the base still receives the original projection, without its addition.
#[test]
fn a_term_reading_the_base_keeps_each_keyed_product() {
    let b = Backend::new();
    let p = attend(DType::F32);
    let (weights, _) = grouped("grouped", true);
    let x = Buffer::from_f32s(&[1.; HIDDEN]);
    let cx = KeysCx {
        backend: &b,
        params: &p,
        hidden: HIDDEN,
        rows: 1,
        spans: &[],
        shift: 0,
        keep: None,
        kept: None,
    };
    // Keys need both the raw base and the adapted input to RMS. Values need only the base.
    let norm = NormAgain::<Backend, RmsHeads> {
        params: &1e-6,
        weights: &gated().weights.norms,
    };
    let terms = GroupedTerms {
        keys: Some((&0.5, AddAt::Rounded)),
        values: Some((&0.25, AddAt::Rounded)),
        ..GroupedTerms::default()
    };
    let (_, (), made) = device::run(&b, |batch| {
        let identity = |_: &mut Batch, _: usize, heads| Ok(heads);
        <Grouped as KeysBack<Backend, Dense>>::again::<Grown>(
            &cx,
            batch,
            (&weights, &terms),
            &x,
            true,
            (&norm, &identity),
        )
    })
    .unwrap();

    let [keys, values] = weights.keyed.unwrap();
    let key = made.keys.unwrap();
    let value = made.values.unwrap();
    let pre = key.pre.as_ref().unwrap().to_f32s();
    let base = key.base.as_ref().unwrap().to_f32s();
    let adapted: Vec<_> = base.iter().map(|v| v + 0.5 * v).collect();
    assert_eq!(bits(&pre), bits(&adapted));
    assert!(value.pre.is_none());

    for (product, saved, width) in [
        (keys, key, p.key_heads * p.key),
        (values, value, p.key_heads * p.value),
    ] {
        let mut expected = device::f32s(&b, width);
        device::run(&b, |batch| {
            product.encode::<Dense>(
                &b,
                batch,
                p.dtype,
                WeightArithmetic::Stored,
                &x,
                &mut expected,
            )
        })
        .unwrap();
        assert_eq!(saved.base.unwrap().to_bytes(), expected.to_bytes());
    }
}

/// A frozen value sibling receives no gradient, but its operands still have to be valid.
#[test]
fn skipped_values_still_check_the_matrix_bias_and_term() {
    let (prefix, x) = sequences("grouped");
    let dy = fixture(FILE, "grouped.dy");
    let mut layer = plain();
    let (_, steps) = forward(&layer, None, &prefix, &x).unwrap();
    let run = |layer: &Layer<Plain>| {
        let mut grads = grads_of(layer, &["keys"]);
        let result = back(
            layer,
            &steps,
            (Effect::Writes, None),
            (&x, Some(&dy)),
            &mut grads,
            Ask::No,
        );
        for (_, values) in finished(&mut grads) {
            assert!(values.iter().all(|&v| v == 0.0));
        }
        result
    };

    let width = shape("values")[0];
    layer.weights.keys.keyed.as_mut().unwrap()[1].bias = Some(Buffer::from_f32s(&[1.]));
    assert_matches!(
        cause::<TensorError>(&run(&layer).unwrap_err()),
        TensorError::StorageLength { .. }
    );
    layer.weights.keys.keyed.as_mut().unwrap()[1].bias = Some(Buffer::from_f32s(&vec![0.; width]));
    layer.terms.keys.values.as_mut().unwrap().1 = AddAt::Inside;
    assert_matches!(
        cause::<ProductError>(&run(&layer).unwrap_err()),
        ProductError::BiasedTerm
    );

    layer.terms.keys.values.as_mut().unwrap().1 = AddAt::Rounded;
    layer.terms.keys.values.as_mut().unwrap().0.rank = 0;
    assert_matches!(
        cause::<TermError>(&run(&layer).unwrap_err()),
        TermError::ZeroRank
    );
    layer.terms.keys.values = None;
    layer.weights.keys.keyed.as_mut().unwrap()[1].matrix =
        device::seeded_matrix(&Backend::new(), DType::F32, [width, HIDDEN + 1], 1);
    assert_matches!(
        cause::<TermError>(&run(&layer).unwrap_err()),
        TermError::Product { .. }
    );
}

#[test]
fn a_gradient_for_a_product_without_a_term_is_refused_with_nothing_encoded() {
    let (writer, reader) = (
        windowed("shared.writer", true),
        windowed("shared.reader", false),
    );
    let kept = fixture(FILE, "shared.writer.kept");
    let (xw, xr) = (
        fixture(FILE, "shared.writer.x"),
        fixture(FILE, "shared.reader.x"),
    );
    let dy = fixture(FILE, "shared.dy");
    let (_, steps) = forward(&writer, Some(3), &[(kept, xw.len() / HIDDEN)], &xw).unwrap();
    // A reader's keys have no term: a gradient for them is refused.
    let backend = Backend::new();
    let (_, record) = product("shared.writer", "keys", shape("keys"));
    let mut grads = grads_of(&reader, &["queries"]);
    grads.keys.keys = Some((LowRank::grads(&backend, &record).unwrap(), AddAt::Rounded));
    let refused = back(
        &reader,
        &steps,
        (Effect::ReadsStep, None),
        (&xr, Some(&dy)),
        &mut grads,
        Ask::Written,
    );
    assert_matches!(refused, Err(Error::Contract(_)));
    // Nothing was encoded into the queries' gradient: it finishes as zeros.
    let (name, zeros) = finished(&mut grads).remove(0);
    assert_eq!(name, "queries");
    assert!(zeros.iter().all(|&v| v.to_bits() == 0));
}

/// A layer of `M`'s backward from `dy`, reading each sequence's kept rows and what its step wrote: the rows' gradient.
fn arm_back<M>(
    (params, weights, terms): (&M::Params, &M::Weights, &M::Terms<LowRankRecord<Backend>>),
    (state, kept, staged, at): StatesOf<'_, M::State>,
    (x, dy): (&[f32], &[f32]),
    grads: &mut M::Terms<Grads>,
) -> Result<Vec<f32>>
where
    M: TokenMixerBack<Backend, Dense, State: StateBack<Backend>>,
{
    let b = Backend::new();
    let mut held: Vec<_> = (kept.iter().zip(staged).zip(at))
        .map(|((kept, step), &at)| Held {
            params: state,
            kept,
            step: Access::Read(step),
            at,
        })
        .collect();
    let states = StatesBack {
        effect: Effect::Writes,
        held: &mut held,
        written: None,
        kept_grads: None,
    };
    let terms = M::borrow(terms);
    let mut out = device::f32s(&b, x.len());
    let queue = b.new_queue()?;
    let mut batch = queue.batch();
    let shape = StepShape::Prefill {
        tokens: x.len() / HIDDEN,
    };
    let (x, dy) = (Buffer::from_f32s(x), Buffer::from_f32s(dy));
    M::encode_back::<LowRank>(
        &b,
        &mut batch,
        params,
        (weights, &terms, grads, None),
        shape,
        states,
        (&x, Some(&dy)),
        Some(Contribution::written(&mut out)),
    )?;
    queue.commit(batch).wait_host()?;
    Ok(out.to_f32s())
}

/// A state's settings, and each sequence's kept rows, step and place.
type StatesOf<'a, S> = (
    &'a <S as State<Backend>>::Params,
    &'a [<S as State<Backend>>::Kept],
    &'a [<S as State<Backend>>::Step],
    &'a [Place],
);

/// Runs `$layer()` on the fixture's `$case` as arm `$arm` of `$mixer`, its states as they are or made an arm's by `[$state]`:
/// its backward gives the bytes that the layer's alone gives, its terms' too; and gradients of the other arm (`$other` of
/// `$terms`) are refused.
macro_rules! runs_as_arm {
    ($mixer:ty, $arm:ident, $layer:ident, $case:literal, [$($state:tt)*], $other:ident($terms:ty)) => {{
        let (sequences, x) = sequences($case);
        let dy = fixture(FILE, &format!("{}.dy", $case));
        let (_, steps) = forward(&$layer(), None, &sequences, &x).unwrap();
        let mut alone = grads_of(&$layer(), &ALL);
        let operands = (&x[..], Some(&dy[..]));
        let effect = (Effect::Writes, None);
        let want = back(&$layer(), &steps, effect, operands, &mut alone, Ask::Written).unwrap();
        let want_terms = finished(&mut alone);

        let Layer { params, weights, terms, .. } = $layer();
        let (params, weights, terms) = (Or::$arm(params), Or::$arm(weights), Some(Or::$arm(terms)));
        let Steps { params: settings, kept, staged, at } = steps;
        let state = $($state)*(settings);
        let kept: Vec<_> = kept.into_iter().map(|kept| $($state)*(kept)).collect();
        let staged: Vec<_> = staged.into_iter().map(|step| $($state)*(step)).collect();
        let layer = (&params, &weights, &terms);
        let states = (&state, &kept[..], &staged[..], &at[..]);

        let mut grads = Some(Or::$arm(grads_of(&$layer(), &ALL)));
        let got = arm_back::<$mixer>(layer, states, (&x, &dy), &mut grads).unwrap();
        assert_eq!(bits(&got), bits(&want), $case);
        let Some(Or::$arm(mut grads)) = grads else {
            panic!("{}: the arm's gradients given back", $case);
        };
        let got_terms = finished(&mut grads);
        assert_eq!(got_terms.len(), want_terms.len(), $case);
        for ((name, got), (_, want)) in got_terms.iter().zip(&want_terms) {
            assert_eq!(bits(got), bits(want), "{}, {name}", $case);
        }

        let mut other = Some(Or::$other(<$terms>::default()));
        let refused = arm_back::<$mixer>(layer, states, (&x, &dy), &mut other);
        assert_matches!(refused, Err(Error::Contract(_)), $case);
    }};
}

#[test]
fn either_runs_each_arm_backward() {
    type Both = Either<Plain, Gated>;
    type PlainGrads = <Plain as TokenMixer<Backend, Dense>>::Terms<Grads>;
    type GatedGrads = <Gated as TokenMixer<Backend, Dense>>::Terms<Grads>;
    runs_as_arm!(
        Both,
        First,
        plain,
        "grouped",
        [Or::First],
        Second(GatedGrads)
    );
    runs_as_arm!(
        Both,
        Second,
        gated,
        "gated",
        [Or::Second],
        First(PlainGrads)
    );
}

#[test]
fn same_runs_each_arm_backward() {
    type Both = Same<Plain, Gated>;
    type PlainGrads = <Plain as TokenMixer<Backend, Dense>>::Terms<Grads>;
    type GatedGrads = <Gated as TokenMixer<Backend, Dense>>::Terms<Grads>;
    runs_as_arm!(Both, First, plain, "grouped", [], Second(GatedGrads));
    runs_as_arm!(Both, Second, gated, "gated", [], First(PlainGrads));
}

/// The writer and the reader of the fixture's `shared` case, the steps the writer's forward left, and the rows and `dy`.
fn shared() -> (Layer<Windowed>, Layer<Windowed>, Steps, [Vec<f32>; 3]) {
    let (writer, reader) = (
        windowed("shared.writer", true),
        windowed("shared.reader", false),
    );
    let kept = fixture(FILE, "shared.writer.kept");
    let (xw, xr) = (
        fixture(FILE, "shared.writer.x"),
        fixture(FILE, "shared.reader.x"),
    );
    let (_, steps) = forward(&writer, Some(3), &[(kept, xw.len() / HIDDEN)], &xw).unwrap();
    (writer, reader, steps, [xw, xr, fixture(FILE, "shared.dy")])
}

#[test]
fn the_writer_adds_its_own_read_last() {
    let (writer, reader, steps, [xw, xr, dy]) = shared();
    let write_back = |places: Option<&mut [Option<Vec<Buffer>>]>| {
        let mut grads = grads_of(&writer, &["keys", "values"]);
        let operands = (&xw[..], Some(&dy[..]));
        let dx = back(
            &writer,
            &steps,
            (Effect::Writes, places),
            operands,
            &mut grads,
            Ask::Written,
        );
        (dx.unwrap(), finished(&mut grads))
    };
    let (alone, alone_terms) = write_back(None);
    // Two readers whose contributions are large and cancel: their sum, then the writer's own, gives its bytes alone, which its
    // own added first would not.
    let big: Vec<f32> = dy.iter().map(|v| v * 1e6).collect();
    let negated: Vec<f32> = big.iter().map(|v| -v).collect();
    let mut places = vec![None];
    for dy in [&big, &negated] {
        let mut grads = grads_of(&reader, &[]);
        let states = (Effect::ReadsStep, Some(&mut places[..]));
        back(
            &reader,
            &steps,
            states,
            (&xr, Some(dy)),
            &mut grads,
            Ask::No,
        )
        .unwrap();
    }
    let (got, got_terms) = write_back(Some(&mut places));
    assert_eq!(bits(&got), bits(&alone));
    for ((name, got), (_, want)) in got_terms.iter().zip(&alone_terms) {
        assert_eq!(bits(got), bits(want), "{name}");
    }
}

#[test]
fn attentions_input_gradient_is_added_whole_once() {
    let layer = gated();
    let (sequences, x) = sequences("gated");
    let dy = fixture(FILE, "gated.dy");
    let (_, steps) = forward(&layer, None, &sequences, &x).unwrap();
    let operands = (&x[..], Some(&dy[..]));
    let mut grads = grads_of(&layer, &[]);
    let written = back(
        &layer,
        &steps,
        (Effect::Writes, None),
        operands,
        &mut grads,
        Ask::Written,
    )
    .unwrap();
    let before: Vec<f32> = written.iter().map(|v| -v + 0.25).collect();
    let added = back(
        &layer,
        &steps,
        (Effect::Writes, None),
        operands,
        &mut grads,
        Ask::Added(&before),
    )
    .unwrap();
    let want: Vec<f32> = before.iter().zip(&written).map(|(b, w)| b + w).collect();
    assert_eq!(bits(&added), bits(&want));
}

#[test]
fn a_late_refusal_leaves_the_places_of_what_a_step_wrote_as_they_were() {
    let (writer, reader, steps, [xw, xr, dy]) = shared();
    let read = |places: &mut [Option<Vec<Buffer>>], dx: Ask<'_>| {
        let mut grads = grads_of(&reader, &["queries"]);
        let states = (Effect::ReadsStep, Some(places));
        back(&reader, &steps, states, (&xr, Some(&dy)), &mut grads, dx)
    };
    // A rows' gradient of one row too few is refused only once the read's backward is encoded.
    let mut places = vec![None];
    assert_matches!(read(&mut places, Ask::Rows(1)), Err(Error::Mismatch(_)));
    assert!(places[0].is_none());
    read(&mut places, Ask::No).unwrap();
    let held = |places: &[Option<Vec<Buffer>>]| {
        let tensors = places[0].as_ref().unwrap();
        tensors
            .iter()
            .flat_map(|t| bits(&t.to_f32s()))
            .collect::<Vec<_>>()
    };
    let first = held(&places);
    assert_matches!(read(&mut places, Ask::Rows(1)), Err(Error::Mismatch(_)));
    assert_eq!(held(&places), first);
    let mut grads = grads_of(&writer, &["keys"]);
    let states = (Effect::Writes, Some(&mut places[..]));
    let refused = back(
        &writer,
        &steps,
        states,
        (&xw, None),
        &mut grads,
        Ask::Rows(1),
    );
    assert_matches!(refused, Err(Error::Mismatch(_)));
    assert_eq!(held(&places), first);
    let states = (Effect::Writes, Some(&mut places[..]));
    back(
        &writer,
        &steps,
        states,
        (&xw, None),
        &mut grads,
        Ask::Written,
    )
    .unwrap();
    assert!(places[0].is_none(), "the writer takes the sum");
}

#[test]
fn a_writer_training_its_queries_alone_gives_their_gradients() {
    let layer = plain();
    let (sequences, x) = sequences("grouped");
    let dy = fixture(FILE, "grouped.dy");
    let (_, steps) = forward(&layer, None, &sequences, &x).unwrap();
    let operands = (&x[..], Some(&dy[..]));
    let mut all = grads_of(&layer, &ALL);
    back(
        &layer,
        &steps,
        (Effect::Writes, None),
        operands,
        &mut all,
        Ask::Written,
    )
    .unwrap();
    let mut queries = grads_of(&layer, &["queries"]);
    back(
        &layer,
        &steps,
        (Effect::Writes, None),
        operands,
        &mut queries,
        Ask::No,
    )
    .unwrap();
    let (all, queries) = (finished(&mut all), finished(&mut queries));
    assert_eq!(queries.len(), 1);
    assert_eq!(bits(&queries[0].1), bits(&all[0].1));
}

/// `layer`'s forward with terms `T` on rows `x`, reading what `steps` wrote, without writing.
fn read_forward<M, T>(layer: &Layer<M>, steps: &Steps, x: &[f32]) -> Vec<f32>
where
    M: TokenMixer<Backend, Dense, State = Rows>,
    T: Term<Backend, Record = LowRankRecord<Backend>>,
{
    let b = Backend::new();
    let held: Vec<_> = (steps.kept.iter().zip(&steps.staged).zip(&steps.at))
        .map(|((kept, step), &at)| Held {
            params: &steps.params,
            kept,
            step: Access::Read(step),
            at,
        })
        .collect();
    let rows = steps.at.iter().map(|at| at.rows).sum();
    let terms = M::borrow(&layer.terms);
    let mut out = device::f32s(&Backend::new(), rows * HIDDEN);
    let queue = b.new_queue().unwrap();
    let mut batch = queue.batch();
    let shape = StepShape::Prefill { tokens: rows };
    let layer_of = (&layer.weights, &terms, None);
    let x = Buffer::from_f32s(x);
    M::encode::<T>(
        &b,
        &mut batch,
        &layer.params,
        layer_of,
        shape,
        &x,
        &mut [held],
        &mut Passed::none(),
        &mut out,
    )
    .unwrap();
    queue.commit(batch).wait_host().unwrap();
    out.to_f32s()
}

#[test]
fn an_attention_with_stacked_terms_is_the_one_with_its_terms_one_by_one() {
    let (prefix, x) = sequences("grouped");
    let both = |layer: &Layer<Plain>| {
        let before = low_rank_counts().down;
        let stacked =
            forward_as::<Plain, Stacked<LowRank>>((layer, layer), None, &prefix, (&x, None))
                .unwrap()
                .0;
        let one = forward_as::<Plain, LowRank>((layer, layer), None, &prefix, (&x, None))
            .unwrap()
            .0;
        assert_eq!(bits(&stacked), bits(&one), "plain");
        // Queries, keys and values together, once a forward.
        assert!(low_rank_counts().down[1] > before[1], "nothing stacked");
    };
    both(&plain());
    let gated = gated();
    let (prefix, x) = sequences("gated");
    let stacked =
        forward_as::<Gated, Stacked<LowRank>>((&gated, &gated), None, &prefix, (&x, None))
            .unwrap()
            .0;
    let one = forward_as::<Gated, LowRank>((&gated, &gated), None, &prefix, (&x, None))
        .unwrap()
        .0;
    assert_eq!(bits(&stacked), bits(&one), "gated");
    // A reader, whose keys and values another layer wrote: its queries alone.
    let (writer, reader, steps, [_, xr, _]) = shared();
    let stacked = read_forward::<Windowed, Stacked<LowRank>>(&reader, &steps, &xr);
    let one = read_forward::<Windowed, LowRank>(&reader, &steps, &xr);
    assert_eq!(bits(&stacked), bits(&one), "a reader");
    let kept = fixture(FILE, "shared.writer.kept");
    let xw = fixture(FILE, "shared.writer.x");
    let sequences = [(kept, xw.len() / HIDDEN)];
    let pair = (&writer, &writer);
    let stacked = forward_as::<Windowed, Stacked<LowRank>>(pair, Some(3), &sequences, (&xw, None))
        .unwrap()
        .0;
    let one = forward_as::<Windowed, LowRank>(pair, Some(3), &sequences, (&xw, None))
        .unwrap()
        .0;
    assert_eq!(bits(&stacked), bits(&one), "a writer");
}

thread_local! {
    /// Whether [`LateFail`]'s next output product fails.
    static FAIL: Cell<bool> = const { Cell::new(false) };
}

/// [`Stacked<LowRank>`], whose output product fails once when told to: after the keys' group kept what it keeps.
struct LateFail;

impl Term<Backend> for LateFail {
    type Record = LowRankRecord<Backend>;

    fn fits(record: &Self::Record, shape: [usize; 2]) -> Result<()> {
        <Stacked<LowRank> as Term<Backend>>::fits(record, shape)
    }

    fn scratch(record: &Self::Record, usage: TermUse, rows: usize) -> Result<usize> {
        <Stacked<LowRank> as Term<Backend>>::scratch(record, usage, rows)
    }

    fn add(
        backend: &Backend,
        batch: &mut Batch,
        usage: TermUse,
        record: &Self::Record,
        x: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        <Stacked<LowRank> as Term<Backend>>::add(backend, batch, usage, record, x, out)
    }

    fn product<Q: QuantFormat>(
        backend: &Backend,
        batch: &mut Batch,
        usage: TermUse,
        matrix: &<Backend as Linear<Q>>::Matrix,
        record: &Self::Record,
        x: &Buffer,
        out: &mut Buffer,
    ) -> Result<()>
    where
        Backend: Linear<Q>,
    {
        // The output's product reads what the heads read, not a row of the layer's input.
        if usage.inputs != HIDDEN && FAIL.replace(false) {
            return Err(Error::capability(FixtureError::Output));
        }
        <Stacked<LowRank> as Term<Backend>>::product::<Q>(
            backend, batch, usage, matrix, record, x, out,
        )
    }

    fn group(
        backend: &Backend,
        batch: &mut Batch,
        x: &Buffer,
        terms: &[GroupTerm<'_, Self::Record>],
        outs: &mut [&mut Buffer],
        bases: impl FnOnce(&mut Batch, &mut [&mut Buffer]) -> Result<()>,
    ) -> Result<Option<Vec<Option<Buffer>>>> {
        <Stacked<LowRank> as Term<Backend>>::group(backend, batch, x, terms, outs, bases)
    }
}

#[test]
fn an_attention_that_fails_after_its_keys_group_keeps_nothing_and_its_retry_keeps_all() {
    let (prefix, x) = sequences("grouped");
    let layer = plain();
    let names = ["queries", "keys", "values"].map(|n| format!("keys.{n}"));
    let keep = RefCell::new(Keep::wanting(names.clone()));
    FAIL.set(true);
    let failed = forward_as::<Plain, LateFail>((&layer, &layer), None, &prefix, (&x, Some(&keep)));
    assert_matches!(failed.map(|(out, _)| out), Err(Error::Capability(_)));
    assert!(
        names.iter().all(|n| keep.borrow().get(n).is_none()),
        "kept after a failure"
    );
    let (out, _) =
        forward_as::<Plain, LateFail>((&layer, &layer), None, &prefix, (&x, Some(&keep))).unwrap();
    assert!(
        names.iter().all(|n| keep.borrow().get(n).is_some()),
        "not kept on the retry"
    );
    let one = forward_as::<Plain, LowRank>((&layer, &layer), None, &prefix, (&x, None))
        .unwrap()
        .0;
    assert_eq!(bits(&out), bits(&one));
}

#[test]
fn an_attention_whose_keeping_is_refused_writes_nothing_and_keeps_what_was_kept() {
    let (prefix, x) = sequences("grouped");
    let layer = plain();
    let names = ["queries", "keys", "values"].map(|n| format!("keys.{n}"));
    let keep = RefCell::new(Keep::wanting(names.clone()));
    keep.borrow_mut()
        .put("keys.queries", Buffer::from_f32s(&[7.0]))
        .unwrap();
    let refused =
        forward_as::<Plain, Stacked<LowRank>>((&layer, &layer), None, &prefix, (&x, Some(&keep)));
    assert_matches!(refused.map(|(out, _)| out), Err(Error::Contract(_)));
    assert_eq!(keep.borrow().get("keys.queries").unwrap().to_f32s(), [7.0]);
    assert!(keep.borrow().get("keys.keys").is_none());
}

/// `steps` with each step frozen, as a chunk's backward reads it once its forward has published.
fn frozen(steps: Steps) -> Steps {
    let b = Backend::new();
    let queue = b.new_queue().unwrap();
    let mut batch = queue.batch();
    let staged = (steps.kept.iter().zip(&steps.staged))
        .map(|(kept, step)| Rows::freeze(&b, &mut batch, &steps.params, kept, step).unwrap())
        .collect();
    queue.commit(batch).wait_host().unwrap();
    Steps { staged, ..steps }
}

/// What `adder`'s backward as `effect` gives the first chunk's rows of `writer`'s state, under `window`, of a sequence of chunks of
/// `[first, next]` rows: as the second chunk's backward over the first's kept rows, its step frozen, none if it gives none; as one
/// chunk's backward over all the rows, the first chunk's seeds zero, each tensor's first chunk's rows; and whether the second
/// chunk's step moved the kept rows.
fn first_chunks(
    (writer, adder): (&Layer<Windowed>, &Layer<Windowed>),
    effect: Effect,
    window: Option<usize>,
    [first, next]: [usize; 2],
) -> (Option<Tensors>, Tensors, bool) {
    let all = first + next;
    let xw = values::mixed(DType::F32, all * HIDDEN, 1);
    let xa = if effect == Effect::Writes {
        xw.clone()
    } else {
        values::mixed(DType::F32, all * HIDDEN, 2)
    };
    let dy = values::mixed(DType::F32, next * HIDDEN, 3);
    let (_, one) = forward(writer, window, &[(Vec::new(), all)], &xw).unwrap();
    let mut places = [None];
    let seeds = [vec![0.0; first * HIDDEN], dy.clone()].concat();
    let mut grads = grads_of(adder, &[]);
    let states = (Effect::ReadsStep, Some(&mut places[..]));
    back(
        adder,
        &one,
        states,
        (&xa, Some(&seeds)),
        &mut grads,
        Ask::No,
    )
    .unwrap();
    let one = (places[0].take().unwrap().iter())
        .map(|tensor| {
            let rows = tensor.to_f32s();
            rows[..rows.len() / all * first].to_vec()
        })
        .collect();
    let split = first * HIDDEN;
    let prefix = [(xw[..split].to_vec(), next)];
    let (_, two) = forward(writer, window, &prefix, &xw[split..]).unwrap();
    // Where the step's readers see the kept rows: in other memory if the step moved them.
    let held = Held {
        params: &two.params,
        kept: &two.kept[0],
        step: Access::Read(&two.staged[0]),
        at: two.at[0],
    };
    let seen = held.rows(0).unwrap()[0].buffer.id();
    let before = two.kept[0].tensor(0).next().map(|rows| rows.buffer.id());
    let moved = before.is_some_and(|before| before != seen);
    let two = frozen(two);
    let b = Backend::new();
    let chunks = [
        Place {
            start: 0,
            rows: first,
        },
        Place {
            start: first,
            rows: next,
        },
    ];
    let mut kept = [Some(Rows::kept_grad(&b, &two.params, &chunks).unwrap())];
    let mut grads = grads_of(adder, &[]);
    let states = (effect, None, Some(&mut kept[..]));
    back_kept(
        adder,
        &two,
        states,
        (&xa[split..], Some(&dy)),
        &mut grads,
        Ask::No,
    )
    .unwrap();
    let given = Rows::take_kept(kept[0].as_mut().unwrap(), chunks[0]);
    let given = given.map(|tensors| tensors.iter().map(Buffer::to_f32s).collect());
    (given, one, moved)
}

#[test]
fn a_writer_under_a_window_gives_its_kept_rows_one_chunks_gradient_and_rows_past_it_none() {
    let writer = windowed("shared.writer", true);
    // A window of three, shorter than the two chunks: the second chunk's first row reads back to the first chunk's second row.
    let (given, one, _) = first_chunks((&writer, &writer), Effect::Writes, Some(3), [3, 3]);
    let given = given.unwrap();
    assert_eq!(given, one);
    for tensor in &given {
        let width = tensor.len() / 3;
        assert!(
            tensor[..width].iter().all(|&v| v == 0.0),
            "row 0: {tensor:?}"
        );
        assert!(tensor[width..].iter().any(|&v| v != 0.0), "{tensor:?}");
    }
    // A window of one reads no kept row.
    let mut writer = writer;
    writer.params.reading = 1;
    let (given, one, _) = first_chunks((&writer, &writer), Effect::Writes, Some(1), [3, 3]);
    assert!(given.is_none());
    assert!(one.iter().flatten().all(|&v| v == 0.0), "{one:?}");
}

#[test]
fn a_reader_of_another_layers_rows_in_two_chunks_gives_as_in_one() {
    let (writer, reader) = (
        windowed("shared.writer", true),
        windowed("shared.reader", false),
    );
    let (given, one, _) = first_chunks((&writer, &reader), Effect::ReadsStep, Some(3), [3, 3]);
    assert_eq!(given.unwrap(), one);
}

#[test]
fn a_cache_that_moves_between_chunks_gives_its_kept_rows_as_one_chunk() {
    let writer = windowed("shared.writer", true);
    // Rows past the room of the first chunk's memory.
    let (given, one, moved) = first_chunks((&writer, &writer), Effect::Writes, None, [200, 100]);
    assert!(moved);
    let given = given.unwrap();
    assert_eq!(given, one);
    assert!(given.iter().flatten().any(|&v| v != 0.0));
}

#[test]
fn a_frozen_reader_that_owes_only_kept_rows_gradient_gives_it_as_one_that_owes_all() {
    let (writer, reader) = (
        windowed("shared.writer", true),
        windowed("shared.reader", false),
    );
    let x = values::mixed(DType::F32, 6 * HIDDEN, 1);
    let prefix = [(x[..3 * HIDDEN].to_vec(), 3)];
    let steps = frozen(
        forward(&writer, Some(3), &prefix, &x[3 * HIDDEN..])
            .unwrap()
            .1,
    );
    let (xr, dy) = (
        values::mixed(DType::F32, 3 * HIDDEN, 2),
        values::mixed(DType::F32, 3 * HIDDEN, 3),
    );
    let chunks = [Place { start: 0, rows: 3 }, Place { start: 3, rows: 3 }];
    // Owing nothing else, and owing its rows' gradient, its terms' and the place of the step's rows too.
    let kept_of = |trains: &[&str], dx: Ask<'_>, written: bool| {
        let mut kept = [Some(
            Rows::kept_grad(&Backend::new(), &steps.params, &chunks).unwrap(),
        )];
        let mut places = [None];
        let written = written.then_some(&mut places[..]);
        let mut grads = grads_of(&reader, trains);
        let states = (Effect::ReadsStep, written, Some(&mut kept[..]));
        back_kept(&reader, &steps, states, (&xr, Some(&dy)), &mut grads, dx).unwrap();
        let given = Rows::take_kept(kept[0].as_mut().unwrap(), chunks[0]).unwrap();
        given.iter().map(|t| bits(&t.to_f32s())).collect::<Vec<_>>()
    };
    let alone = kept_of(&[], Ask::No, false);
    assert!(alone.iter().flatten().any(|&v| f32::from_bits(v) != 0.0));
    assert_eq!(alone, kept_of(&["queries", "output"], Ask::Written, true));
}

#[test]
fn a_chunks_written_rows_begin_with_later_chunks_then_its_readers_and_its_writer_adds_last() {
    let (writer, reader, steps, [xw, xr, dy]) = shared();
    let at = steps.at[0];
    let write_back = |places: Option<&mut [Option<Vec<Buffer>>]>| {
        let mut grads = grads_of(&writer, &["keys", "values"]);
        let operands = (&xw[..], Some(&dy[..]));
        let states = (Effect::Writes, places);
        let dx = back(&writer, &steps, states, operands, &mut grads, Ask::Written);
        (dx.unwrap(), finished(&mut grads))
    };
    let (alone, alone_terms) = write_back(None);
    // A reader's large contribution, and a later chunk's that cancels it, given first.
    let big: Vec<f32> = dy.iter().map(|v| v * 1e6).collect();
    let read = || {
        let mut places = vec![None];
        let mut grads = grads_of(&reader, &[]);
        let states = (Effect::ReadsStep, Some(&mut places[..]));
        back(
            &reader,
            &steps,
            states,
            (&xr, Some(&big)),
            &mut grads,
            Ask::No,
        )
        .unwrap();
        places.pop().flatten().unwrap()
    };
    let negated: Vec<Buffer> = (read().iter())
        .map(|t| Buffer::from_f32s(&t.to_f32s().iter().map(|v| -v).collect::<Vec<_>>()))
        .collect();
    let b = Backend::new();
    let mut kept = Rows::kept_grad(
        &b,
        &steps.params,
        &[
            Place {
                start: 0,
                rows: at.start,
            },
            at,
        ],
    )
    .unwrap();
    let queue = b.new_queue().unwrap();
    let mut batch = queue.batch();
    let grads: Vec<&Buffer> = negated.iter().collect();
    let added = (kept.add(&b, &mut batch, (at.start, at.rows), (&grads, 0))).unwrap();
    queue.commit(batch).wait_host().unwrap();
    kept.given(&added);
    let mut places = vec![Some(Rows::take_kept(&mut kept, at).unwrap())];
    let mut grads = grads_of(&reader, &[]);
    let states = (Effect::ReadsStep, Some(&mut places[..]));
    back(
        &reader,
        &steps,
        states,
        (&xr, Some(&big)),
        &mut grads,
        Ask::No,
    )
    .unwrap();
    // Adding the reader's and the writer's own first, then the later chunk's, would lose the writer's: so the order shows.
    let own = {
        let mut places = [None];
        let mut grads = grads_of(&writer, &[]);
        let states = (Effect::ReadsStep, Some(&mut places[..]));
        back(
            &writer,
            &steps,
            states,
            (&xw, Some(&dy)),
            &mut grads,
            Ask::No,
        )
        .unwrap();
        let [own] = places;
        own.unwrap()
    };
    let lost = (own.iter().zip(read())).any(|(own, read)| {
        let (own, read) = (own.to_f32s(), read.to_f32s());
        (own.iter().zip(&read)).any(|(&w, &r)| ((r + w) - r).to_bits() != w.to_bits())
    });
    assert!(lost);
    let (got, got_terms) = write_back(Some(&mut places));
    assert_eq!(bits(&got), bits(&alone));
    for ((name, got), (_, want)) in got_terms.iter().zip(&alone_terms) {
        assert_eq!(bits(got), bits(want), "{name}");
    }
}

#[test]
fn a_backward_refused_after_its_kept_rows_gradient_gives_none() {
    let (writer, reader) = (
        windowed("shared.writer", true),
        windowed("shared.reader", false),
    );
    let x = values::mixed(DType::F32, 6 * HIDDEN, 1);
    let prefix = [(x[..3 * HIDDEN].to_vec(), 3)];
    let steps = frozen(
        forward(&writer, Some(3), &prefix, &x[3 * HIDDEN..])
            .unwrap()
            .1,
    );
    let (xr, dy) = (
        values::mixed(DType::F32, 3 * HIDDEN, 2),
        values::mixed(DType::F32, 3 * HIDDEN, 3),
    );
    let chunks = [Place { start: 0, rows: 3 }, Place { start: 3, rows: 3 }];
    let mut kept = [Some(
        Rows::kept_grad(&Backend::new(), &steps.params, &chunks).unwrap(),
    )];
    // Its rows' gradient asked into a buffer of other rows: refused once the read's backward has added the kept rows'.
    let mut grads = grads_of(&reader, &[]);
    let states = (Effect::ReadsStep, None, Some(&mut kept[..]));
    let refused = back_kept(
        &reader,
        &steps,
        states,
        (&xr, Some(&dy)),
        &mut grads,
        Ask::Rows(2),
    );
    assert_matches!(refused, Err(_));
    assert!(Rows::take_kept(kept[0].as_mut().unwrap(), chunks[0]).is_none());
}

#[test]
fn a_reader_narrower_than_its_cache_gives_a_chunk_it_held_and_did_not_read_none() {
    let writer = windowed("shared.writer", true);
    let mut reader = windowed("shared.reader", false);
    reader.params.reading = 2;
    // Kept rows of two chunks, 0 and 1 and then 2 and 3, all held; a step of rows 4 and 5, which read back to row 3.
    let x = values::mixed(DType::F32, 6 * HIDDEN, 1);
    let prefix = [(x[..4 * HIDDEN].to_vec(), 2)];
    let steps = frozen(forward(&writer, None, &prefix, &x[4 * HIDDEN..]).unwrap().1);
    let (xr, dy) = (
        values::mixed(DType::F32, 2 * HIDDEN, 2),
        values::mixed(DType::F32, 2 * HIDDEN, 3),
    );
    let chunks = [0, 2, 4].map(|start| Place { start, rows: 2 });
    let mut kept = [Some(
        Rows::kept_grad(&Backend::new(), &steps.params, &chunks).unwrap(),
    )];
    let mut grads = grads_of(&reader, &[]);
    let states = (Effect::ReadsStep, None, Some(&mut kept[..]));
    back_kept(
        &reader,
        &steps,
        states,
        (&xr, Some(&dy)),
        &mut grads,
        Ask::No,
    )
    .unwrap();
    let kept = kept[0].as_mut().unwrap();
    assert!(Rows::take_kept(kept, chunks[0]).is_none());
    for tensor in Rows::take_kept(kept, chunks[1]).unwrap() {
        let rows = tensor.to_f32s();
        let width = rows.len() / 2;
        assert!(
            rows[..width]
                .iter()
                .all(|&v| v.to_bits() == (-0.0_f32).to_bits()),
            "row 2"
        );
        assert!(rows[width..].iter().any(|&v| v != 0.0), "row 3");
    }
}
