//! Experiment: a Mamba-2-like model on the decoder: one recurrent mixer per layer (gated delta attention standing in for the scan),
//! plain pre-norm residuals, a tied table, and no feed, experts, token parts or layer that guesses. It runs on a backend that has only
//! the ops this model uses, delegated to the CPU backend, and must give the CPU backend's bytes.

use std::{mem, sync::Arc};

use rheon_backend_cpu as cpu;
use rheon_core::{
    Architecture as _, Backend, BatchId, Completion as _, DType, Dense, DenseMatrix, Error,
    QuantFormat, QueueId, ReadBack, RecordArithmetic, Result, Sequence, Step, TensorDesc,
    TensorView, WeightArithmetic,
    backend::{Batch, Queue},
    experts::Lease,
    ir::{Bindings, Bound, Effect, Mix, PlanCtx, StateUse, StepShape},
    lower::Arch,
};
use rheon_decoder::{
    Decoder, Feed, KeptOf, Layout, Loaded, Model, NoDraft, NoTokens, Part, Table, TableParams,
    TableWeights, Work,
};
use rheon_layers::{
    base::{Embedding, Keep, Linear, Term},
    residual::{NormRounding, Plain, PlainParams, PlainWeights, Residual},
    ssm::{
        self, DeltaState, GatedDeltaArithmetic, GatedDeltaParams, GatedDeltaWeights, OutputGate,
    },
};
use rheon_mixers::{GatedDelta, GatedDeltaLayer};
use rheon_states::States;

// ---- a feed that is never run ----

/// No feed: a model whose layout has no feed parts names this.
struct NoFeed;

impl<B: Backend, Q: QuantFormat> Feed<B, Q> for NoFeed {
    type Params = ();
    type Weights = ();
    type Terms<R: Send + Sync> = ();

    fn borrow<R: Send + Sync>((): &()) {}

    fn check_terms<T: Term<B>>(_: &B, (): &(), (): &(), (): &()) -> Result<()> {
        Ok(())
    }

    fn encode<T: Term<B>>(
        _: &B,
        _: &mut B::Batch,
        (): &(),
        (): &(),
        (): &(),
        _: &RecordArithmetic,
        _: &B::Buffer,
        _: (&mut B::Buffer, Option<&mut Keep<B>>),
    ) -> Result<()> {
        Err(Error::Unsupported("a model without feeds"))
    }
}

// ---- the model ----

/// Mamba-2-like: a recurrent mixer per layer, nothing else.
struct MambaLike;

impl Model for MambaLike {
    type Config = u16;
    type Quant = Dense;
    type Mixer = GatedDelta;
    type Feed = NoFeed;
    type Tokens = NoTokens;
    type Shortcut = Plain;
    type Ends = Table;
    type Join = NoDraft;

    fn layout(layers: &u16) -> Result<Layout> {
        let used = |state| StateUse {
            state,
            effect: Effect::Writes,
        };
        Ok((0..*layers).map(|l| Work::Mixer(used(l).into())).collect())
    }
}

// ---- a backend with only this model's ops ----

/// The CPU backend, narrowed to the ops a Mamba-like model uses.
#[derive(Clone, Copy, Debug, Default)]
struct Slim(cpu::Backend);

struct SlimQueue(Arc<cpu::Queue>);

struct SlimBatch {
    inner: cpu::Batch,
    /// Where a spare batch comes from, for `atomically`.
    queue: Arc<cpu::Queue>,
}

impl Batch<Slim> for SlimBatch {
    fn id(&self) -> BatchId {
        self.inner.id()
    }

    fn wait(&mut self, completion: &cpu::Completion) {
        self.inner.wait(completion);
    }

    /// A lease of another backend can't be retained as the CPU's: kept instead, which holds it as long.
    fn retain(&mut self, lease: Lease<Slim>) {
        self.inner.keep(lease);
    }

    fn keep(&mut self, value: impl Send + 'static) {
        self.inner.keep(value);
    }

    /// The CPU batch's, around the records made on this one: they are swapped in and out.
    fn atomically<T>(&mut self, record: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        let mut outer = mem::replace(&mut self.inner, self.queue.batch());
        let done = outer.atomically(|inner| {
            mem::swap(inner, &mut self.inner);
            let done = record(self);
            mem::swap(inner, &mut self.inner);
            done
        });
        self.inner = outer;
        done
    }
}

impl Queue<Slim> for SlimQueue {
    fn id(&self) -> QueueId {
        self.0.id()
    }

    fn batch(&self) -> SlimBatch {
        SlimBatch {
            inner: self.0.batch(),
            queue: Arc::clone(&self.0),
        }
    }

    fn commit(&self, batch: SlimBatch) -> cpu::Completion {
        self.0.commit(batch.inner)
    }
}

impl Backend for Slim {
    type Buffer = cpu::Buffer;
    type Queue = SlimQueue;
    type Batch = SlimBatch;
    type Completion = cpu::Completion;
    type Signal = cpu::Signal;

    fn alloc(&self, desc: &TensorDesc) -> Result<cpu::Buffer> {
        self.0.alloc(desc)
    }

    fn upload(&self, tensor: &TensorView<'_>) -> Result<cpu::Buffer> {
        self.0.upload(tensor)
    }

    fn new_queue(&self) -> Result<SlimQueue> {
        Ok(SlimQueue(Arc::new(self.0.new_queue()?)))
    }

    fn host_completion(&self) -> Result<(cpu::Signal, cpu::Completion)> {
        self.0.host_completion()
    }
}

impl ReadBack for Slim {
    fn read_back(&self, buffer: &cpu::Buffer) -> Result<Vec<u8>> {
        self.0.read_back(buffer)
    }
}

impl Linear<Dense> for Slim {
    type Matrix = cpu::Matrix;

    fn matrix(&self, tensors: &<Dense as QuantFormat>::Tensors<'_>) -> Result<cpu::Matrix> {
        Linear::<Dense>::matrix(&self.0, tensors)
    }

    fn shape(&self, matrix: &cpu::Matrix) -> [usize; 2] {
        Linear::<Dense>::shape(&self.0, matrix)
    }

    fn matmul(
        &self,
        batch: &mut SlimBatch,
        dtype: DType,
        arithmetic: WeightArithmetic,
        matrix: &cpu::Matrix,
        x: &cpu::Buffer,
        out: &mut cpu::Buffer,
    ) -> Result<()> {
        Linear::<Dense>::matmul(&self.0, &mut batch.inner, dtype, arithmetic, matrix, x, out)
    }

    /// Required by `Linear`; this model never asks for it.
    fn matmul_transposed(
        &self,
        _: &mut SlimBatch,
        _: DType,
        _: WeightArithmetic,
        _: &cpu::Matrix,
        _: &cpu::Buffer,
        _: &mut cpu::Buffer,
    ) -> Result<()> {
        unreachable!("a Mamba-like model has no transposed products")
    }
}

impl Embedding<Dense> for Slim {
    fn embed(
        &self,
        batch: &mut SlimBatch,
        dtype: DType,
        matrix: &cpu::Matrix,
        tokens: &cpu::Buffer,
        out: &mut cpu::Buffer,
    ) -> Result<()> {
        Embedding::<Dense>::embed(&self.0, &mut batch.inner, dtype, matrix, tokens, out)
    }
}

impl ssm::GatedDelta<Dense> for Slim {
    fn gated_delta(
        &self,
        batch: &mut SlimBatch,
        params: &GatedDeltaParams,
        weights: &GatedDeltaWeights<cpu::Matrix, Self>,
        arithmetic: &GatedDeltaArithmetic,
        x: &cpu::Buffer,
        sequences: &mut [DeltaState<'_, Self>],
        out: &mut cpu::Buffer,
    ) -> Result<()> {
        // The weights are generic over the backend, not its buffers: the CPU's need buffers of their own, copied.
        let copy = |buffer: &cpu::Buffer| cpu::Buffer::from_bytes(buffer.to_bytes());
        let weights = GatedDeltaWeights::<cpu::Matrix, cpu::Backend> {
            qkv: weights.qkv.clone(),
            z: weights.z.clone(),
            b: weights.b.clone(),
            a: weights.a.clone(),
            o: weights.o.clone(),
            conv: copy(&weights.conv),
            decay: copy(&weights.decay),
            bias: copy(&weights.bias),
            norm: copy(&weights.norm),
        };
        // The same for each sequence's part, whose fields are only borrowed.
        let mut each: Vec<DeltaState<'_, cpu::Backend>> = (sequences.iter_mut())
            .map(|s| DeltaState {
                rows: s.rows,
                window: s.window,
                state: s.state,
                slot: s.slot,
                next_window: &mut *s.next_window,
                next_state: &mut *s.next_state,
                every_row: s.every_row,
            })
            .collect();
        let inner = &mut batch.inner;
        self.0
            .gated_delta(inner, params, &weights, arithmetic, x, &mut each, out)
    }
}

/// A plain residual's mix is nothing.
fn unit<B: Backend>(mix: &Mix<Slim>) -> Result<Mix<B>> {
    match mix {
        Mix::Unit => Ok(Mix::Unit),
        Mix::Buffers(_) => Err(Error::Shape("a plain residual has no mix".into())),
    }
}

impl Residual<Plain> for Slim {
    fn start(
        &self,
        batch: &mut SlimBatch,
        params: &PlainParams,
        x: &cpu::Buffer,
        streams: &mut cpu::Buffer,
    ) -> Result<()> {
        Residual::<Plain>::start(&self.0, &mut batch.inner, params, x, streams)
    }

    fn enter(
        &self,
        batch: &mut SlimBatch,
        params: &PlainParams,
        weights: &PlainWeights<Self>,
        streams: &cpu::Buffer,
        _: Option<&Mix<Self>>,
        input: &mut cpu::Buffer,
    ) -> Result<Mix<Self>> {
        let inner = &mut batch.inner;
        Residual::<Plain>::merge(&self.0, inner, params, &weights.norm, streams, None, input)?;
        Ok(Mix::Unit)
    }

    fn exit(
        &self,
        batch: &mut SlimBatch,
        params: &PlainParams,
        streams: &cpu::Buffer,
        output: &cpu::Buffer,
        mix: &Mix<Self>,
        next: &mut cpu::Buffer,
    ) -> Result<()> {
        let mix = unit(mix)?;
        Residual::<Plain>::exit(
            &self.0,
            &mut batch.inner,
            params,
            streams,
            output,
            &mix,
            next,
        )
    }

    fn merge(
        &self,
        batch: &mut SlimBatch,
        params: &PlainParams,
        last: &cpu::Buffer,
        streams: &cpu::Buffer,
        _: Option<&Mix<Self>>,
        out: &mut cpu::Buffer,
    ) -> Result<()> {
        Residual::<Plain>::merge(&self.0, &mut batch.inner, params, last, streams, None, out)
    }
}

// ---- made-up weights, on either backend ----

const T: DType = DType::F32;
const HIDDEN: usize = 8;
const VOCAB: usize = 12;

/// The stand-in mixer: four heads of four values, one of keys, and a window of three taps.
const LAYER: GatedDeltaLayer = GatedDeltaLayer {
    params: GatedDeltaParams {
        dtype: T,
        hidden: HIDDEN,
        key_heads: 1,
        value_heads: 2,
        key_dim: 4,
        value_dim: 4,
        taps: 4,
        norm_eps: 1e-5,
        gate: OutputGate::Silu,
    },
    arithmetic: GatedDeltaArithmetic {
        profile: rheon_core::Profile::Native,
        qkv: WeightArithmetic::Stored,
        z: WeightArithmetic::Stored,
        b: WeightArithmetic::Stored,
        a: WeightArithmetic::Stored,
        o: WeightArithmetic::Stored,
    },
};

fn values(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let v = (i * 37 + seed * 101 + i * i * 7) % 97;
            f32::from(u16::try_from(v).unwrap()) / 97.0 - 0.45
        })
        .collect()
}

/// What both backends are: the CPU's buffers and matrices.
trait Runs:
    Backend<Buffer = cpu::Buffer>
    + Linear<Dense, Matrix = cpu::Matrix>
    + Embedding<Dense>
    + ssm::GatedDelta<Dense>
    + Residual<Plain>
    + ReadBack
    + Default
{
}

impl Runs for cpu::Backend {}
impl Runs for Slim {}

fn matrix<B: Runs>(rows: usize, cols: usize, seed: usize) -> cpu::Matrix {
    let bytes: Vec<u8> = (values(rows * cols, seed).iter())
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let view = TensorView::new(TensorDesc::new(T, [rows, cols]), &bytes).unwrap();
    Linear::<Dense>::matrix(&B::default(), &DenseMatrix::new(view).unwrap().into()).unwrap()
}

fn mixer<B: Runs>(seed: usize) -> GatedDeltaWeights<cpu::Matrix, B> {
    let p = &LAYER.params;
    let floats = |n, seed| cpu::Buffer::from_f32s(&values(n, seed));
    GatedDeltaWeights {
        qkv: matrix::<B>(p.channels(), HIDDEN, seed),
        z: matrix::<B>(p.values(), HIDDEN, seed + 1),
        b: matrix::<B>(p.value_heads, HIDDEN, seed + 2),
        a: matrix::<B>(p.value_heads, HIDDEN, seed + 3),
        o: matrix::<B>(HIDDEN, p.values(), seed + 4),
        conv: floats(p.taps * p.channels(), seed + 5),
        decay: floats(p.value_heads, seed + 6),
        bias: floats(p.value_heads, seed + 7),
        norm: cpu::Buffer::from_f32s(&[1.0; 4]),
    }
}

fn model<B: Runs>(layers: u16) -> Decoder<MambaLike, B> {
    let norm = |seed| {
        let weights: Vec<f32> = values(HIDDEN, seed).iter().map(|v| v + 1.0).collect();
        cpu::Buffer::from_f32s(&weights)
    };
    let parts = (0..layers).map(|l| {
        let used = StateUse {
            state: l,
            effect: Effect::Writes,
        };
        let seed = 10 * usize::from(l);
        Part {
            work: Work::Mixer((used.into(), LAYER, mixer::<B>(seed))),
            shortcut: Some(PlainWeights {
                norm: norm(seed + 9),
            }),
        }
    });
    // Tied: the head is the embedding.
    let embedding = Arc::new(matrix::<B>(VOCAB, HIDDEN, 7));
    let loaded = Loaded {
        states: (0..layers).map(|_| LAYER.state().unwrap()).collect(),
        parts: parts.collect(),
        shortcut: PlainParams {
            dtype: T,
            hidden: HIDDEN,
            norm_eps: 1e-5,
            rounding: NormRounding::Once,
        },
        last: norm(99),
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
    Decoder::new(Arc::new(B::default()), layers, loaded).unwrap()
}

type Seq<B> = Sequence<States<B, KeptOf<MambaLike, B>>, B>;

/// Runs `tokens` as one step, unchecked and kept whole, and returns the bits of its scores.
fn step<B: Runs>(model: &Decoder<MambaLike, B>, sequence: &mut Seq<B>, tokens: &[u32]) -> Vec<u32> {
    let shape = match tokens.len() {
        1 => StepShape::Decode { sequences: 1 },
        n => StepShape::Prefill { tokens: n },
    };
    let backend = B::default();
    let plan =
        Decoder::<MambaLike, B>::plan(model.config(), shape, &mut PlanCtx::new(&backend)).unwrap();
    let queue = backend.new_queue().unwrap();
    let mut step = Step::new(&queue);
    step.stage(sequence, tokens.len()).unwrap();
    let mut values = Bindings::new(&plan);
    let bytes = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
    (values.bind(
        plan.inputs()[0],
        Bound::Buffer(cpu::Buffer::from_bytes(bytes)),
    ))
    .unwrap();
    (step.encode(&plan, &Arch(model), &mut values, &[&*sequence])).unwrap();
    let done = step.submit(&queue).unwrap();
    done.done().wait_host().unwrap();
    done.finish(&mut [sequence], &[tokens.len()]).unwrap();
    let last = plan.stages().last().unwrap().outputs[0];
    let scores = values.buffer(last).unwrap().to_f32s();
    scores.iter().map(|v| v.to_bits()).collect()
}

/// A prompt, then three tokens decoded one at a time: each step's scores.
fn run<B: Runs>(layers: u16) -> Vec<Vec<u32>> {
    let model = model::<B>(layers);
    let mut sequence = Sequence::new(model.state().unwrap());
    let mut all = vec![step(&model, &mut sequence, &[3, 1, 4, 1, 5])];
    for token in [9, 2, 6] {
        all.push(step(&model, &mut sequence, &[token]));
    }
    all
}

#[test]
fn a_mamba_like_model_on_only_its_ops_is_the_cpu_backend() {
    for layers in [1, 3] {
        let cpu = run::<cpu::Backend>(layers);
        let slim = run::<Slim>(layers);
        assert_eq!(cpu.len(), 4);
        assert_eq!(cpu[0].len(), 5 * VOCAB, "every prompt row scored");
        assert!(
            cpu.iter()
                .flatten()
                .all(|&bits| f32::from_bits(bits).is_finite())
        );
        assert_eq!(slim, cpu, "{layers} layers");
    }
}
