//! Experiment: Gemma 4's per-layer input step, `x' = x + norm(proj(gelu_tanh(gate(x)) * e_l))`, as a stateless mixer that reads a
//! value of the step. A stand-in for the token part writes `e_0` and `e_1` (a mixer, as a token part can't write values); then two
//! layers of attention, a feed and the per-layer step reading its layer's value.

use std::{cell::RefCell, marker::PhantomData, sync::Arc};

use rheon_backend_cpu::{Backend, Batch, Buffer, Matrix};
use rheon_core::{
    Architecture as _, Backend as _, Completion as _, DType, Dense, DenseMatrix, DeviceBuffer as _,
    Error, Result, Step, TensorDesc, TensorView, WeightArithmetic,
    ir::{Bindings, Bound, Effect, Passing, PlanCtx, Scored, StateUse, StepShape},
    lower::Arch,
};
use rheon_decoder::{
    Copied, Decoder, Layout, Loaded, Model, NoDraft, NoTokens, Part, Table, TableParams,
    TableWeights, Uses, Work, WorkOf,
};
use rheon_layers::{
    attn::{AttendParams, Frequencies, Scaling},
    base::{
        Binary, Elementwise as _, Keep, Linear, NormParams, Product, RmsNormOnce as _, Term, Unary,
    },
    residual::{NormRounding, Plain, PlainParams, PlainWeights},
};
use rheon_mixers::{
    Attention, AttentionParams, AttentionWeights, Grouped, GroupedWeights, Mixer, Or, Passed, Same,
    UsedStates,
};
use rheon_states::{Rows, State};

mod made;

use made::Echo;

const T: DType = DType::F32;
const HIDDEN: usize = 8;
const PER: usize = 4;
const LAYERS: usize = 2;
const VOCAB: usize = 12;
const EPS: f32 = 1e-6;

/// Writes `layers` values of the step, `e_l = W_l · x`, and adds nothing. It reads no tokens: a mixer is given none.
struct Source<S>(PhantomData<S>);

/// Gemma's per-layer step on its input `x` and the value it reads, `e`: `rms(proj(gelu_tanh(gate · x) * e)) · norm`.
struct PerLayer<S>(PhantomData<S>);

struct PerLayerWeights {
    gate: Matrix,
    proj: Matrix,
    norm: Buffer,
}

fn alloc(b: &Backend, rows: usize, width: usize) -> Result<Buffer> {
    b.alloc(&TensorDesc::new(T, [rows, width]))
}

fn rows_of(x: &Buffer, width: usize) -> Result<usize> {
    TensorDesc::count_rows(T, width, x.byte_len())
}

/// `S` is a state that the mixer never uses: `Mixer` asks for one.
impl<S: State<Backend>> Mixer<Backend, Dense> for Source<S> {
    type Params = usize;
    type State = S;
    type Weights = Vec<Matrix>;
    type Terms<R: Send + Sync> = ();

    fn borrow<R: Send + Sync>((): &()) {}

    fn check_terms<T: Term<Backend>>(
        _: &Backend,
        _: (&usize, &Vec<Matrix>),
        (): &(),
        _: &[Effect],
    ) -> Result<()> {
        Ok(())
    }

    fn check(
        &layers: &usize,
        w: &Vec<Matrix>,
        states: &[(&S::Params, Effect)],
        passing: Passing,
    ) -> Result<()> {
        let fits = states.is_empty()
            && w.len() == layers
            && passing
                == Passing {
                    reads: 0,
                    writes: layers,
                };
        fits.then_some(())
            .ok_or_else(|| Error::InvalidConfig(format!("a source given {passing:?}")))
    }

    fn encode<T: Term<Backend>>(
        b: &Backend,
        batch: &mut Batch,
        _: &usize,
        (weights, _, _): (&Vec<Matrix>, &(), Option<&RefCell<Keep<Backend>>>),
        _: StepShape,
        x: &Buffer,
        _: UsedStates<'_, '_, Backend, S>,
        passed: &mut Passed<'_, Backend>,
        out: &mut Buffer,
    ) -> Result<()> {
        let rows = rows_of(x, HIDDEN)?;
        for w in weights {
            let mut e = alloc(b, rows, PER)?;
            b.matmul(batch, T, WeightArithmetic::Stored, w, x, &mut e)?;
            passed.writes.push(e);
        }
        b.unary(batch, T, Unary::Scale(0.0), x, out)
    }
}

/// `0.5 · v · (1 + tanh(sqrt(2/π) · (v + 0.044715 · v³)))`, of existing elementwise ops: there is no `Unary` of it.
fn gelu_tanh(b: &Backend, batch: &mut Batch, v: &Buffer, rows: usize) -> Result<Buffer> {
    let fresh = || alloc(b, rows, PER);
    let (mut sq, mut cube, mut inner, mut sum, mut tanh, mut half) =
        (fresh()?, fresh()?, fresh()?, fresh()?, fresh()?, fresh()?);
    b.unary(batch, T, Unary::Square, v, &mut sq)?;
    b.binary(batch, T, Binary::Multiply, &sq, v, &mut cube)?;
    b.unary(batch, T, Unary::Scale(0.044_715), &cube, &mut inner)?;
    b.binary(batch, T, Binary::Add, v, &inner, &mut sum)?;
    let mut scaled = fresh()?;
    b.unary(
        batch,
        T,
        Unary::Scale((2.0 / std::f32::consts::PI).sqrt()),
        &sum,
        &mut scaled,
    )?;
    b.unary(batch, T, Unary::Tanh, &scaled, &mut tanh)?;
    let mut one = fresh()?;
    b.unary(batch, T, Unary::Offset(1.0), &tanh, &mut one)?;
    b.unary(batch, T, Unary::Scale(0.5), &one, &mut half)?;
    let mut out = fresh()?;
    b.binary(batch, T, Binary::Multiply, &half, v, &mut out)?;
    Ok(out)
}

impl<S: State<Backend>> Mixer<Backend, Dense> for PerLayer<S> {
    type Params = ();
    type State = S;
    type Weights = PerLayerWeights;
    type Terms<R: Send + Sync> = ();

    fn borrow<R: Send + Sync>((): &()) {}

    fn check_terms<T: Term<Backend>>(
        _: &Backend,
        _: (&(), &PerLayerWeights),
        (): &(),
        _: &[Effect],
    ) -> Result<()> {
        Ok(())
    }

    fn check(
        (): &(),
        _: &PerLayerWeights,
        states: &[(&S::Params, Effect)],
        passing: Passing,
    ) -> Result<()> {
        let fits = states.is_empty()
            && passing
                == Passing {
                    reads: 1,
                    writes: 0,
                };
        fits.then_some(())
            .ok_or_else(|| Error::InvalidConfig(format!("a per-layer step given {passing:?}")))
    }

    fn encode<T: Term<Backend>>(
        b: &Backend,
        batch: &mut Batch,
        (): &(),
        (w, _, _): (&PerLayerWeights, &(), Option<&RefCell<Keep<Backend>>>),
        _: StepShape,
        x: &Buffer,
        _: UsedStates<'_, '_, Backend, S>,
        passed: &mut Passed<'_, Backend>,
        out: &mut Buffer,
    ) -> Result<()> {
        let rows = rows_of(x, HIDDEN)?;
        let e = passed.reads[0];
        let mut gated = alloc(b, rows, PER)?;
        b.matmul(batch, T, WeightArithmetic::Stored, &w.gate, x, &mut gated)?;
        let act = gelu_tanh(b, batch, &gated, rows)?;
        let mut times = alloc(b, rows, PER)?;
        b.binary(batch, T, Binary::Multiply, &act, e, &mut times)?;
        let mut projected = alloc(b, rows, HIDDEN)?;
        b.matmul(
            batch,
            T,
            WeightArithmetic::Stored,
            &w.proj,
            &times,
            &mut projected,
        )?;
        let norm = NormParams {
            dtype: T,
            width: HIDDEN,
            eps: EPS,
        };
        b.rms_norm_once(batch, &norm, Some(&w.norm), &projected, out)
    }
}

type Mixers = Same<Attention, Same<Source<Rows>, PerLayer<Rows>>>;

struct Gemmaish;

impl Model for Gemmaish {
    type Config = ();
    type Quant = Dense;
    type Mixer = Mixers;
    type Feed = Echo;
    type Tokens = NoTokens;
    type Shortcut = Plain;
    type Ends = Table<Copied>;
    type Join = NoDraft;

    /// The source writes value `l` for layer `l`; layer `l` is attention on state `l`, a feed, and the per-layer step reading `l`.
    fn layout((): &()) -> Result<Layout> {
        let uses = |states, reads, writes| {
            Work::Mixer(Uses {
                states,
                reads,
                writes,
            })
        };
        let mut layout = vec![uses(vec![], vec![], (0..LAYERS as u16).collect())];
        for l in 0..LAYERS as u16 {
            let attention = StateUse {
                state: l,
                effect: Effect::Writes,
            };
            layout.extend([
                uses(vec![attention], vec![], vec![]),
                Work::Feed(()),
                uses(vec![], vec![l], vec![]),
            ]);
        }
        Ok(layout)
    }
}

fn values(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let v = (i * 37 + seed * 101 + i * i * 7) % 97;
            f32::from(u16::try_from(v).unwrap()) / 97.0 - 0.45
        })
        .collect()
}

fn matrix(rows: usize, cols: usize, seed: usize) -> Matrix {
    let bytes: Vec<u8> = values(rows * cols, seed)
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let view = TensorView::new(TensorDesc::new(T, [rows, cols]), &bytes).unwrap();
    Linear::<Dense>::matrix(&Backend::new(), &DenseMatrix::new(view).unwrap().into()).unwrap()
}

const ATTEND: AttendParams = AttendParams {
    dtype: T,
    heads: 2,
    key_heads: 2,
    key: 4,
    value: 4,
    scale: 0.5,
};

fn attention(state: u16, seed: usize, adds: bool) -> WorkOf<Gemmaish, Backend> {
    let product = |seed| Product {
        matrix: matrix(HIDDEN, HIDDEN, seed),
        bias: None,
    };
    let output = if adds {
        product(seed + 2)
    } else {
        Product {
            matrix: matrix_of(HIDDEN, HIDDEN, &[0.0; HIDDEN * HIDDEN]),
            bias: None,
        }
    };
    let keys = GroupedWeights {
        queries: product(seed),
        keyed: Some([product(seed + 1), product(seed + 3)]),
        output,
    };
    let table = Frequencies {
        dim: 4,
        theta: 100.0,
        scaling: Scaling::None,
    }
    .table();
    let weights = AttentionWeights {
        keys,
        reading: (),
        combine: (),
        norms: (),
        rotation: Arc::new(Buffer::from_f32s(&table)),
    };
    let params = AttentionParams {
        hidden: HIDDEN,
        attend: ATTEND,
        reading: (),
        combine: (),
        norms: (),
        rotation: (),
        shift: 0,
    };
    let used = Uses::from(StateUse {
        state,
        effect: Effect::Writes,
    });
    Work::Mixer((used, Or::First(params), Or::First(weights)))
}

fn matrix_of(rows: usize, cols: usize, v: &[f32]) -> Matrix {
    let bytes: Vec<u8> = v.iter().flat_map(|v| v.to_le_bytes()).collect();
    let view = TensorView::new(TensorDesc::new(T, [rows, cols]), &bytes).unwrap();
    Linear::<Dense>::matrix(&Backend::new(), &DenseMatrix::new(view).unwrap().into()).unwrap()
}

/// The made-up model; its attention adds to the streams if `adds`, else nothing.
fn model(adds: bool) -> Result<Decoder<Gemmaish, Backend>> {
    let ones = || Buffer::from_f32s(&[1.0; HIDDEN]);
    let source = (0..LAYERS).map(|l| matrix(PER, HIDDEN, 10 + l)).collect();
    let none = || Uses {
        states: vec![],
        reads: vec![],
        writes: vec![],
    };
    let mut works = vec![Work::Mixer((
        Uses {
            writes: vec![0, 1],
            ..none()
        },
        Or::Second(Or::First(LAYERS)),
        Or::Second(Or::First(source)),
    ))];
    for l in 0..LAYERS {
        let per = PerLayerWeights {
            gate: matrix(PER, HIDDEN, 20 + l),
            proj: matrix(HIDDEN, PER, 30 + l),
            norm: Buffer::from_f32s(&values(HIDDEN, 40 + l)),
        };
        let reads = Uses {
            reads: vec![l as u16],
            ..none()
        };
        works.extend([
            attention(l as u16, 50 + 4 * l, adds),
            Work::Feed(((), ())),
            Work::Mixer((
                reads,
                Or::Second(Or::Second(())),
                Or::Second(Or::Second(per)),
            )),
        ]);
    }
    let parts = works.into_iter().map(|work| Part {
        work,
        shortcut: Some(PlainWeights { norm: ones() }),
    });
    let embedding = Arc::new(matrix(VOCAB, HIDDEN, 7));
    let loaded = Loaded {
        states: vec![Grouped::state(&ATTEND, None)?; LAYERS],
        parts: parts.collect(),
        shortcut: PlainParams {
            dtype: T,
            hidden: HIDDEN,
            norm_eps: EPS,
            rounding: NormRounding::Once,
        },
        last: ones(),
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
    Decoder::new(Arc::new(Backend::new()), (), loaded)
}

/// Scores of every row of `tokens`, in one step or row by row.
fn scores(toy: &Decoder<Gemmaish, Backend>, tokens: &[u32], apart: bool) -> Result<Vec<f32>> {
    let mut sequence = rheon_core::Sequence::new(toy.state()?);
    let mut all = Vec::new();
    for chunk in tokens.chunks(if apart { 1 } else { tokens.len() }) {
        let backend = Backend::new();
        let shape = StepShape::Prefill {
            tokens: chunk.len(),
        };
        let plan = Decoder::<Gemmaish, Backend>::plan(
            &(),
            shape,
            &mut PlanCtx::new(&backend).scoring(Scored::Every),
        )?;
        let queue = backend.new_queue()?;
        let mut step = Step::new(&queue);
        step.stage(&mut sequence, chunk.len())?;
        let mut values = Bindings::new(&plan);
        let bytes = chunk.iter().flat_map(|t| t.to_le_bytes()).collect();
        values.bind(plan.inputs()[0], Bound::Buffer(Buffer::from_bytes(bytes)))?;
        step.encode(&plan, &Arch(toy), &mut values, &[&sequence])?;
        let done = step.submit(&queue)?;
        done.done().wait_host()?;
        done.finish(&mut [&mut sequence], &[chunk.len()])?;
        all.extend(
            values
                .buffer(plan.stages().last().unwrap().outputs[0])?
                .to_f32s(),
        );
    }
    Ok(all)
}

/// `y = M · x` of a `[rows, cols]` matrix of seed `seed`.
fn times(rows: usize, cols: usize, seed: usize, x: &[f64]) -> Vec<f64> {
    let m = values(rows * cols, seed);
    (0..rows)
        .map(|r| (0..cols).map(|c| f64::from(m[r * cols + c]) * x[c]).sum())
        .collect()
}

fn rms(x: &[f64], w: &[f64]) -> Vec<f64> {
    let scale =
        1.0 / (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64 + f64::from(EPS)).sqrt();
    x.iter().zip(w).map(|(v, w)| v * scale * w).collect()
}

/// The scores by hand, of a model whose attention adds nothing: each row on its own.
fn by_hand(tokens: &[u32]) -> Vec<f64> {
    let ones = [1.0; HIDDEN];
    let embedding = values(VOCAB * HIDDEN, 7);
    let gelu = |v: f64| {
        0.5 * v * (1.0 + ((2.0 / std::f64::consts::PI).sqrt() * (v + 0.044_715 * v.powi(3))).tanh())
    };
    let mut out = Vec::new();
    for &token in tokens {
        let row = token as usize * HIDDEN;
        let mut s: Vec<f64> = embedding[row..row + HIDDEN]
            .iter()
            .map(|&v| f64::from(v))
            .collect();
        let x0 = rms(&s, &ones);
        let e: Vec<Vec<f64>> = (0..LAYERS)
            .map(|l| times(PER, HIDDEN, 10 + l, &x0))
            .collect();
        for (l, e) in e.iter().enumerate() {
            let fed = rms(&s, &ones);
            s.iter_mut().zip(&fed).for_each(|(s, f)| *s += f);
            let x = rms(&s, &ones);
            let act: Vec<f64> = times(PER, HIDDEN, 20 + l, &x)
                .iter()
                .zip(e)
                .map(|(g, e)| gelu(*g) * e)
                .collect();
            let norm: Vec<f64> = values(HIDDEN, 40 + l)
                .iter()
                .map(|&v| f64::from(v))
                .collect();
            let step = rms(&times(HIDDEN, PER, 30 + l, &act), &norm);
            s.iter_mut().zip(&step).for_each(|(s, p)| *s += p);
        }
        let last = rms(&s, &ones);
        for v in 0..VOCAB {
            let head = &embedding[v * HIDDEN..(v + 1) * HIDDEN];
            out.push(last.iter().zip(head).map(|(a, &b)| a * f64::from(b)).sum());
        }
    }
    out
}

const TOKENS: [u32; 7] = [3, 1, 4, 1, 5, 9, 2];

#[test]
fn a_stateless_mixer_reads_its_layers_passed_value() {
    // Attention that adds nothing: the per-layer step against a computation by hand.
    let quiet = model(false).unwrap();
    let ours = scores(&quiet, &TOKENS, false).unwrap();
    let exact = by_hand(&TOKENS);
    let worst = ours
        .iter()
        .zip(&exact)
        .map(|(a, b)| (f64::from(*a) - b).abs())
        .fold(0.0, f64::max);
    println!(
        "per-layer step vs by hand, {} scores: max |diff| {worst:e}",
        ours.len()
    );
    assert!(worst < 1e-4);

    // Attention that adds: the same in one step as row by row, bit for bit.
    let loud = model(true).unwrap();
    let whole = scores(&loud, &TOKENS, false).unwrap();
    let apart = scores(&loud, &TOKENS, true).unwrap();
    let same = whole
        .iter()
        .zip(&apart)
        .all(|(a, b)| a.to_bits() == b.to_bits());
    println!(
        "with attention: whole == row by row bitwise: {same}; differs from quiet: {}",
        whole != ours
    );
    assert!(same && whole.iter().all(|v| v.is_finite()));
}
