//! Made-up parts that move rows, so that where each row came from is plain: a feed that gives its input, and a mixer that writes its
//! input into its states and values and gives what it reads. Also made-up values, and a way to run a step and look at what it wrote.

#![allow(dead_code, reason = "each test uses some of it")]

pub mod alone;

use std::{cell::RefCell, sync::Arc};

use half::bf16;

use rheon_backend_cpu::{Backend, Batch, Buffer, Matrix};
use rheon_core::{
    Architecture as _, Backend as Device, CacheRows, Commit, Completion as _, DType, Dense,
    DenseMatrix, DeviceBuffer as _, Drive, Error, ExpertCatalog, ExpertKey, RecordArithmetic,
    Result, Sequence, Set, Step, TensorDesc, TensorFile, TensorView, WeightArithmetic,
    ir::{Bindings, Block, Bound, Effect, Passing, PlanCtx, Stage, StepPlan, StepShape, ValueId},
    lower::{Arch, Lower},
    sequence::Cut,
};
use rheon_decoder::{
    Decoder, DraftJoin, Ends, ExpertPart, Feed, Gated, KeptOf, Model, NGramsParams, NoDraft,
    NoTokens, ProductsOf, StateOf, Table, TokenPart,
};
use rheon_experts::{Resident, SourceReader};
use rheon_layers::{
    base::{CopyRows, Keep, Linear, Product, Term},
    embed::NGramHash,
    ffn::SwigluParams,
    moe::{Own, Swiglu},
    ssm::{GatedDeltaParams, GatedDeltaWeights},
};
use rheon_mixers::{Attention, Passed, TokenMixer, UsedStates};
use rheon_states::{Access, KeptPaired, Paired, Rows, RowsParams, States};
use rheon_testing::values::floats;

/// Failure produced by this test fixture.
#[derive(Debug, thiserror::Error)]
pub enum FixtureError {
    /// The fixture cannot round these inputs.
    #[error("rounded")]
    Rounded,
    /// Invalid probe layout.
    #[error("a probe of {writes} values given {states} states and {passing:?}")]
    Probe {
        /// Number of writes.
        writes: usize,
        /// States.
        states: usize,
        /// Values passed to later parts.
        passing: Passing,
    },
    /// The probe has no state.
    #[error("a probe without a state")]
    State,
    /// The requested rows are unavailable.
    #[error("no rows")]
    Rows,
}

/// A feed that gives its input.
pub struct Echo;

impl Feed<Backend, Dense> for Echo {
    type Params = ();
    type Weights = ();
    type Terms<R: Send + Sync> = ();

    fn borrow<R: Send + Sync>((): &()) {}

    fn check_terms<T: Term<Backend>>(_: &Backend, (): &(), (): &(), (): &()) -> Result<()> {
        Ok(())
    }

    fn encode<T: Term<Backend>>(
        b: &Backend,
        batch: &mut Batch,
        (): &(),
        (): &(),
        (): &(),
        arithmetic: &RecordArithmetic,
        x: &Buffer,
        (out, _): (&mut Buffer, Option<&mut Keep<Backend>>),
    ) -> Result<()> {
        if arithmetic.at(0) == WeightArithmetic::Rounded {
            return Err(Error::capability(FixtureError::Rounded));
        }
        copy(b, batch, 4, x, out)
    }
}

/// All rows of `x`, `width` bytes each, into `out`.
fn copy<B: CopyRows>(
    b: &B,
    batch: &mut B::Batch,
    width: usize,
    x: &B::Buffer,
    out: &mut B::Buffer,
) -> Result<()> {
    let all = CacheRows {
        buffer: x,
        start: 0,
        rows: x.byte_len() / width,
    };
    b.copy_rows(batch, width, &[all], out)
}

/// A mixer that moves rows: it writes its input as the step's rows of each state it writes, and as each value of the step it writes, of
/// which its settings say how many. Its output is the first value it reads; else the step's rows of the first state it reads that
/// another part writes; else its input. Its states are of one tensor, as wide as its rows.
pub struct Probe;

impl TokenMixer<Backend, Dense> for Probe {
    type Params = usize;
    type State = Rows;
    type Weights = ();
    type Terms<R: Send + Sync> = ();

    fn borrow<R: Send + Sync>((): &()) {}

    fn check_terms<T: Term<Backend>>(
        _: &Backend,
        _: (&usize, &()),
        (): &(),
        _: &[Effect],
    ) -> Result<()> {
        Ok(())
    }

    fn check(
        &writes: &usize,
        (): &(),
        states: &[(&RowsParams, Effect)],
        passing: Passing,
    ) -> Result<()> {
        if states.is_empty() || passing.writes != writes {
            return Err(Error::contract(FixtureError::Probe {
                writes,
                states: states.len(),
                passing,
            }));
        }
        Ok(())
    }

    fn encode<T: Term<Backend>>(
        b: &Backend,
        batch: &mut Batch,
        &writes: &usize,
        _: (&(), &(), Option<&RefCell<Keep<Backend>>>),
        _: StepShape,
        x: &Buffer,
        states: UsedStates<'_, '_, Backend, Rows>,
        passed: &mut Passed<'_, Backend>,
        out: &mut Buffer,
    ) -> Result<()> {
        let tensor = (states.first().and_then(|state| state.first()))
            .map(|held| held.params.tensors[0])
            .ok_or_else(|| Error::contract(FixtureError::State))?;
        let width = tensor.width * tensor.dtype.size_bytes();
        for state in states.iter_mut() {
            let mut start = 0;
            for held in state {
                let rows = held.at.rows;
                if matches!(held.step, Access::Write(_)) {
                    let from = CacheRows {
                        buffer: x,
                        start,
                        rows,
                    };
                    let mut written = held.write(b, batch)?;
                    b.copy_rows(batch, width, &[from], written[0])?;
                }
                start += rows;
            }
        }
        let read = (states.iter())
            .find(|state| (state.first()).is_some_and(|held| matches!(held.step, Access::Read(_))));
        match (passed.reads.first(), read) {
            (Some(value), _) => copy(b, batch, width, value, out)?,
            (None, Some(state)) => {
                let mut from = Vec::new();
                for held in state {
                    let rows = held.rows(0)?;
                    let step = rows
                        .last()
                        .ok_or_else(|| Error::mismatch(FixtureError::Rows))?;
                    from.push(CacheRows {
                        buffer: step.buffer,
                        start: step.start,
                        rows: step.rows,
                    });
                }
                b.copy_rows(batch, width, &from, out)?;
            }
            (None, None) => copy(b, batch, width, x, out)?,
        }
        for _ in 0..writes {
            let mut value = Buffer::from_bytes(vec![0; x.byte_len()]);
            copy(b, batch, width, x, &mut value)?;
            passed.writes.push(value);
        }
        Ok(())
    }
}

/// The activations' type.
pub const T: DType = DType::F32;

/// Made-up values. A matrix called `seed` is always the same.
pub fn values(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let v = (i * 37 + seed * 101 + i * i * 7) % 97;
            f32::from(u16::try_from(v).unwrap()) / 97.0 - 0.45
        })
        .collect()
}

pub fn bytes(n: usize, seed: usize) -> Vec<u8> {
    values(n, seed)
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect()
}

pub fn matrix(rows: usize, cols: usize, seed: usize) -> Matrix {
    matrix_of(T, rows, cols, seed)
}

/// A matrix of made-up values seeded by `seed`, stored as `dtype`.
pub fn matrix_of(dtype: DType, rows: usize, cols: usize, seed: usize) -> Matrix {
    let bytes = typed(dtype, &values(rows * cols, seed));
    let view = TensorView::new(TensorDesc::new(dtype, [rows, cols]), &bytes).unwrap();
    Linear::<Dense>::matrix(&Backend::new(), &DenseMatrix::new(view).unwrap().into()).unwrap()
}

/// Made-up weights of gated delta attention of `params`, on any backend of the CPU's matrices and buffers.
pub fn delta<B: Device<Buffer = Buffer>>(
    params: &GatedDeltaParams,
    seed: usize,
) -> GatedDeltaWeights<Matrix, B> {
    let (p, hidden) = (params, params.hidden);
    let floats = |n, seed| Buffer::from_f32s(&values(n, seed));
    GatedDeltaWeights {
        qkv: matrix(p.channels(), hidden, seed),
        z: matrix(p.values(), hidden, seed + 1),
        b: matrix(p.value_heads, hidden, seed + 2),
        a: matrix(p.value_heads, hidden, seed + 3),
        o: matrix(hidden, p.values(), seed + 4),
        conv: floats(p.taps * p.channels(), seed + 5),
        decay: floats(p.value_heads, seed + 6),
        bias: floats(p.value_heads, seed + 7),
        norm: Buffer::from_f32s(&vec![1.0; p.value_dim]),
    }
}

pub fn product(rows: usize, cols: usize, seed: usize) -> Product<Matrix, Backend> {
    Product {
        matrix: matrix(rows, cols, seed),
        bias: None,
    }
}

/// N-grams of three tokens, of two tables of each length, of 7, 11, 13 and 17 rows, of `streams` streams of `hidden`; `end` fills a
/// history and stops it.
pub fn ngrams(streams: usize, hidden: usize, end: u32) -> NGramsParams {
    NGramsParams {
        hash: NGramHash {
            n: 3,
            tables: 2,
            multipliers: vec![3, 1_000_003, 12_345_679],
            sizes: vec![7, 11, 13, 17],
            offsets: vec![0, 7, 18, 31],
            fill: end,
            stop: Some(end),
        },
        dtype: T,
        streams,
        hidden,
        width: 2,
        taps: 4,
        dilation: 3,
        eps: 1e-6,
    }
}

/// A step's shape: a token of each of several sequences, or all of one, checked or not.
pub fn shape(sequences: usize, tokens: usize, checked: bool) -> StepShape {
    match (sequences, checked) {
        (1, true) => StepShape::Verify { draft: tokens - 1 },
        (1, false) => StepShape::Prefill { tokens },
        (n, _) => StepShape::Decode { sequences: n },
    }
}

/// How a step runs: checked or not; how many rows of each sequence it keeps, all if not said; where else it is cut, where it only
/// waits; the targets of a plan of statistics; and whether every value its stages write is kept to be looked at, or each is dropped
/// after its last reader as usual.
#[derive(Default)]
pub struct How<'a> {
    pub checked: bool,
    pub pinned: bool,
    pub accepted: Option<usize>,
    pub more: &'a [Cut],
    pub targets: Option<&'a [u32]>,
}

/// What a step gives: its plan, the values left of it, and how its first sequence was kept.
pub struct Ran {
    pub plan: StepPlan<Backend>,
    pub values: Bindings<Backend>,
    pub commit: Commit,
}

impl Ran {
    /// The bits of the plan's last output.
    pub fn scores(&self) -> Vec<u32> {
        let last = self.plan.stages().last().unwrap().outputs[0];
        self.bits(last)
    }

    /// Whether `value` is still bound.
    pub fn bound(&self, value: ValueId) -> bool {
        self.values.buffer(value).is_ok()
    }

    pub fn bits(&self, value: ValueId) -> Vec<u32> {
        let buffer = self.values.buffer(value).unwrap();
        buffer.to_f32s().iter().map(|v| v.to_bits()).collect()
    }

    /// The first stage whose block `block` is.
    pub fn stage(&self, block: impl Fn(&Block) -> bool) -> &Stage {
        let at = self
            .plan
            .stages()
            .iter()
            .position(|stage| block(&stage.block));
        &self.plan.stages()[at.unwrap()]
    }

    /// The stage of part `part`'s mixer.
    pub fn mixer(&self, part: u16) -> &Stage {
        self.stage(|block| matches!(block, Block::Attention { sublayer, .. } if *sublayer == part))
    }

    /// Part `part`'s mixer's input.
    pub fn input(&self, part: u16) -> Vec<u32> {
        self.bits(self.mixer(part).inputs[0])
    }

    /// Output `at` of part `part`'s mixer: its rows, then the values it writes.
    pub fn output(&self, part: u16, at: usize) -> Vec<u32> {
        self.bits(self.mixer(part).outputs[at])
    }

    /// The place of part `part`'s mixer in the plan.
    pub fn at(&self, part: u16) -> usize {
        let mixer = self.mixer(part);
        self.plan.stages().iter().position(|s| s == mixer).unwrap()
    }
}

/// Runs `tokens` of `sequences` as one step of `model`, of `plan`, lowered by `lowerers`, cut where the model cuts it, as `how` says.
pub fn run<D: Drive<Backend>>(
    model: &D,
    lowerers: &impl Lower<Backend, D::State>,
    plan: StepPlan<Backend>,
    (sequences, tokens): (&mut [&mut Sequence<D::State, Backend>], &[u32]),
    how: &How<'_>,
) -> Ran {
    let queue = Backend::new().new_queue().unwrap();
    let mut step = Step::new(&queue);
    let each = tokens.len() / sequences.len();
    for sequence in sequences.iter_mut() {
        if how.checked {
            step.stage_checked(sequence, each).unwrap();
        } else {
            step.stage(sequence, each).unwrap();
        }
    }
    let mut values = Bindings::new(&plan);
    for stage in plan.stages().iter().filter(|_| how.pinned) {
        for &value in &stage.outputs {
            values.keep(value);
        }
    }
    let ids = |tokens: &[u32]| {
        let bytes = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
        Bound::Buffer(Buffer::from_bytes(bytes))
    };
    values.bind(plan.inputs()[0], ids(tokens)).unwrap();
    if let Some(targets) = how.targets {
        let last = *plan.inputs().last().unwrap();
        values.bind(last, ids(targets)).unwrap();
    }
    let (cuts, lands) = model.cuts(&plan);
    let mut all: Vec<_> = (cuts.into_iter())
        .map(|cut| (cut, true))
        .chain(how.more.iter().map(|&cut| (cut, false)))
        .collect();
    all.sort_by_key(|(cut, _)| cut.stage());
    // At each cut where the host takes part: whether the model lands there, or the step only waits.
    let mut landed = (all.iter())
        .filter(|(cut, _)| matches!(cut, Cut::Land(_)))
        .map(|&(_, own)| own)
        .collect::<Vec<_>>()
        .into_iter();
    let cuts: Vec<_> = all.into_iter().map(|(cut, _)| cut).collect();
    let mut lands = lands.iter();
    let held: Vec<_> = sequences.iter().map(|s| &**s).collect();
    step.encode_segmented(
        &queue,
        &plan,
        lowerers,
        &mut values,
        &held,
        &cuts,
        |at, values| {
            if landed.next().unwrap() {
                model.land(at, lands.next().unwrap(), values)
            } else {
                at.wait()
            }
        },
    )
    .unwrap();
    let done = step.submit(&queue).unwrap();
    done.done().wait_host().unwrap();
    let accepted = how.accepted.unwrap_or(each);
    let commits = done.finish(sequences, &vec![accepted; sequences.len()]);
    Ran {
        plan,
        values,
        commit: commits.unwrap()[0],
    }
}

/// Made-up experts of layer 0, with their own kernels.
pub type Experts = Set<Swiglu, Dense, Own>;

/// `values` as bytes of `dtype`.
pub fn typed(dtype: DType, values: &[f32]) -> Vec<u8> {
    match dtype {
        DType::BF16 => values
            .iter()
            .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
            .collect(),
        _ => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
    }
}

/// Layer 0's `count` made-up experts of `params`, as named tensors.
pub fn expert_tensors(params: &SwigluParams, count: usize) -> TensorFile {
    let (hidden, inner) = (params.hidden, params.intermediate);
    let mut tensors = TensorFile::default();
    for e in 0..count {
        let parts = [
            ("gate", [inner, hidden]),
            ("up", [inner, hidden]),
            ("down", [hidden, inner]),
        ];
        for (at, (part, shape)) in parts.into_iter().enumerate() {
            let desc = TensorDesc::new(params.dtype, shape);
            let bytes = typed(params.dtype, &values(inner * hidden, 40 + 3 * e + at));
            let name = format!("0.{e}.{part}.weight");
            tensors.tensors.insert(name, (desc, bytes));
        }
    }
    tensors
}

/// The catalog of layer 0's `count` made-up experts of `params`.
pub fn experts(params: SwigluParams, count: usize) -> Arc<ExpertCatalog<Experts>> {
    let names: Vec<Vec<String>> = (0..count)
        .map(|e| ["gate", "up", "down"].map(|p| format!("0.{e}.{p}")).into())
        .collect();
    let source = expert_tensors(&params, count);
    let mut catalog = ExpertCatalog::default();
    catalog.add(&Dense, &source, 0, params, &names).unwrap();
    Arc::new(catalog)
}

/// Every one of `catalog`'s `count` experts, loaded.
pub fn store(catalog: &Arc<ExpertCatalog<Experts>>, count: usize) -> Resident<Backend> {
    let params = *catalog.layer(0).unwrap().params();
    let reader = SourceReader::new(Arc::clone(catalog), expert_tensors(&params, count));
    let keys = (0..count).map(|e| ExpertKey {
        layer: 0,
        expert: u16::try_from(e).unwrap(),
    });
    Resident::load(&Backend::new(), &reader, keys).unwrap()
}

/// Made-up `f32`s of `shape` under `name`, which seeds them.
pub fn put(file: &mut TensorFile, name: &str, shape: &[usize]) {
    let count: usize = shape.iter().product();
    let seed: usize = name.bytes().map(usize::from).sum();
    let bytes = (0..count)
        .flat_map(|i| {
            #[expect(clippy::cast_precision_loss, reason = "small")]
            let value = ((seed * 7 + i * 13) % 31) as f32 / 31.0 - 0.5;
            value.to_le_bytes()
        })
        .collect();
    file.tensors
        .insert(name.into(), (TensorDesc::new(DType::F32, shape), bytes));
}

/// Tensor `name` of `file`, made-up `f32`s, stored as `dtype` instead.
pub fn retype(file: &mut TensorFile, name: &str, dtype: DType) {
    let (desc, bytes) = &file.tensors[name];
    let values = floats(DType::F32, bytes);
    let tensor = (
        TensorDesc::new(dtype, desc.shape.clone()),
        typed(dtype, &values),
    );
    file.tensors.insert(name.into(), tensor);
}

/// What a sequence of a model of attention and gated feeds keeps.
pub type AttentionStates =
    States<Backend, Paired<<Attention as TokenMixer<Backend, Dense>>::State>>;

/// What a sequence keeps after a step: each state's rows of keys, then of values, with their places.
pub type Kept = Vec<[Vec<(usize, usize, Vec<u8>)>; 2]>;

/// What `sequence` keeps in each of `states` states, and that it keeps no more.
pub fn kept(sequence: &Sequence<AttentionStates, Backend>, states: usize) -> Kept {
    assert!(sequence.state().kept(states).is_none());
    (0..states)
        .map(|state| {
            let Some(KeptPaired::Plain(rows)) = sequence.state().kept(state) else {
                unreachable!("a trunk's rows")
            };
            [0, 1].map(|tensor| {
                (rows.tensor(tensor))
                    .map(|cached| (cached.start, cached.rows, cached.buffer.to_bytes()))
                    .collect()
            })
        })
        .collect()
}

/// The bits of `model`'s scores and what its sequence keeps in its `states` states, at each step of a sequence: a prompt in two
/// pieces, then decodes.
pub fn steps<M>(model: &Decoder<M, Backend>, states: usize) -> Vec<(Vec<u32>, Kept)>
where
    M: Model<
            Quant = Dense,
            TokenMixer = Attention,
            Feed = Gated,
            Tokens = NoTokens,
            Ends = Table,
            Join = NoDraft,
        >,
    Decoder<M, Backend>: Drive<Backend, State = AttentionStates, Config = M::Config>,
{
    let mut sequence = Sequence::new(model.state().unwrap());
    let prefill = |tokens| StepShape::Prefill { tokens };
    let decode = StepShape::Decode { sequences: 1 };
    let mut ran = Vec::new();
    for (tokens, shape) in [
        (&[1, 4, 7][..], prefill(3)),
        (&[2, 9], prefill(2)),
        (&[5], decode),
        (&[3], decode),
    ] {
        let backend = Backend::new();
        let mut cx = PlanCtx::new(&backend);
        let plan = Decoder::<M, Backend>::plan(model.config(), shape, &mut cx).unwrap();
        let step = run(
            model,
            &Arch(model),
            plan,
            (&mut [&mut sequence], tokens),
            &How::default(),
        );
        ran.push((step.scores(), kept(&sequence, states)));
    }
    ran
}

/// A model whose sequences start empty.
pub trait Fresh: Drive<Backend> {
    fn fresh(&self) -> Self::State;
}

impl<M: Model, E: ExpertPart<Backend, M::Quant>> Fresh for Decoder<M, Backend, E>
where
    Self: Drive<Backend, State = States<Backend, KeptOf<M, Backend>>>,
    M::TokenMixer: TokenMixer<Backend, M::Quant>,
    M::Feed: Feed<Backend, M::Quant>,
    M::Tokens: TokenPart<Backend, M::Quant, StateOf<M, Backend>>,
    M::Ends: Ends<Backend, M::Quant>,
    M::Join: DraftJoin<Backend, M::Quant>,
{
    fn fresh(&self) -> Self::State {
        self.state().unwrap()
    }
}

/// The weights each of `plan`'s stages uses that the model chooses: for a feed of a part, or experts of a layer.
pub fn weights(plan: &StepPlan<Backend>) -> Vec<(ProductsOf, RecordArithmetic)> {
    let stages = plan.stages().iter();
    let each = stages.flat_map(|stage| match &stage.block {
        Block::FeedForward {
            sublayer,
            arithmetic,
        } => vec![(ProductsOf::Feed(*sublayer), arithmetic.clone())],
        Block::Moe {
            layer, arithmetic, ..
        }
        | Block::MoeLocal {
            layer, arithmetic, ..
        }
        | Block::Exchange {
            layer, arithmetic, ..
        } => vec![(ProductsOf::Experts(*layer), arithmetic.clone())],
        _ => Vec::new(),
    });
    each.collect()
}
