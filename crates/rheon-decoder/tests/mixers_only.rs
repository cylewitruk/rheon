//! A model of mixers alone, as Mamba-2 is: one recurrent mixer a layer (gated delta attention standing in for a scan), plain
//! residuals, a tied table, and no feed, experts, token parts or draft. It runs on `Slim`, the CPU backend narrowed to the ops this
//! model uses, and must give the CPU backend's bytes.
//!
//! What it shows, by kind:
//!
//! - **Checked by the compiler:** a decoder model names [`NoFeed`], whose parts can't be made, and its backend implements no feed's
//!   op: `Slim` has neither `FeedForward` nor `SwigluActivation`.
//! - **Checked by running:** no step's plan has a feed stage, and a prompt and three decoded tokens on 1 and 3 layers give the CPU
//!   backend's bytes. `Linear::matmul_transposed`, which `Linear` asks for, is never called: `Slim`'s fails if it is.
//!
//! Its other ops are the CPU backend's, so that their use isn't shown either way. The decoder's `Drive` also asks for `ReadBack`, for
//! tables gathered on the host; this test runs the architecture directly, without it.

use std::{mem, sync::Arc};

use rheon_backend_cpu as cpu;
use rheon_core::{
    Architecture as _, Backend, BatchId, Completion as _, DType, Dense, Error, Profile,
    QuantFormat, QueueId, Result, Sequence, Step, TensorDesc, TensorView, WeightArithmetic,
    backend::{Batch, Queue},
    experts::Lease,
    ir::{Bindings, Block, Bound, Effect, Mix, PlanCtx, StateUse, StepShape},
    lower::Arch,
};
use rheon_decoder::{
    Decoder, KeptOf, Layout, Loaded, Model, NoDraft, NoFeed, NoTokens, Part, Table, TableParams,
    TableWeights, Work,
};
use rheon_layers::{
    base::{Embedding, Linear},
    residual::{NormRounding, Plain, PlainParams, PlainWeights, Residual},
    ssm::{
        self, DeltaState, GatedDeltaArithmetic, GatedDeltaParams, GatedDeltaWeights, OutputGate,
    },
};
use rheon_mixers::{GatedDelta, GatedDeltaLayer};
use rheon_states::States;
use rheon_testing::values;

mod made;

// ---- the model ----

/// Failure produced by this test fixture.
#[derive(Debug, thiserror::Error)]
enum FixtureError {
    /// The residual has no mix.
    #[error("a plain residual has no mix")]
    Residual,
}

/// A recurrent mixer a layer, nothing else.
struct MixersOnly;

impl Model for MixersOnly {
    type Config = u16;
    type Quant = Dense;
    type TokenMixer = GatedDelta;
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
        Ok((0..*layers)
            .map(|l| Work::TokenMixer(used(l).into()))
            .collect())
    }
}

// ---- a backend with only this model's ops ----

/// The CPU backend, narrowed to the ops a model of mixers alone uses.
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

    fn hand_over(
        &mut self,
        work: impl FnOnce(Result<()>, cpu::Signal) + Send + 'static,
    ) -> cpu::Completion {
        self.inner.hand_over(work)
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
        unreachable!("a model of mixers alone has no transposed products")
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
        let cpu = &self.0;
        ssm::GatedDelta::<Dense>::gated_delta(
            cpu, inner, params, &weights, arithmetic, x, &mut each, out,
        )
    }
}

/// A plain residual's mix is nothing.
fn unit<B: Backend>(mix: &Mix<Slim>) -> Result<Mix<B>> {
    match mix {
        Mix::Unit => Ok(Mix::Unit),
        Mix::Buffers(_) => Err(Error::mismatch(FixtureError::Residual)),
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

const HIDDEN: usize = 8;
const VOCAB: usize = 12;

/// The stand-in mixer: two heads of four values, one of keys, and four taps (three rows kept).
const LAYER: GatedDeltaLayer = GatedDeltaLayer {
    params: GatedDeltaParams {
        dtype: made::T,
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
        profile: Profile::Native,
        qkv: WeightArithmetic::Stored,
        z: WeightArithmetic::Stored,
        b: WeightArithmetic::Stored,
        a: WeightArithmetic::Stored,
        o: WeightArithmetic::Stored,
    },
};

/// What both backends are: the CPU's buffers and matrices.
trait Runs:
    Backend<Buffer = cpu::Buffer>
    + Linear<Dense, Matrix = cpu::Matrix>
    + Embedding<Dense>
    + ssm::GatedDelta<Dense>
    + Residual<Plain>
    + Default
{
}

impl Runs for cpu::Backend {}
impl Runs for Slim {}

fn model<B: Runs>(layers: u16) -> Decoder<MixersOnly, B> {
    let norm = |seed| {
        let weights: Vec<f32> = made::values(HIDDEN, seed).iter().map(|v| v + 1.0).collect();
        cpu::Buffer::from_f32s(&weights)
    };
    let parts = (0..layers).map(|l| {
        let used = StateUse {
            state: l,
            effect: Effect::Writes,
        };
        let seed = 10 * usize::from(l);
        Part::token_mixer(
            used.into(),
            LAYER,
            made::delta::<B>(&LAYER.params, seed),
            PlainWeights {
                norm: norm(seed + 9),
            },
        )
    });
    // Tied: the head is the embedding.
    let embedding = Arc::new(made::matrix(VOCAB, HIDDEN, 7));
    let loaded = Loaded {
        states: (0..layers).map(|_| LAYER.state().unwrap()).collect(),
        parts: parts.collect(),
        shortcut: PlainParams {
            dtype: made::T,
            hidden: HIDDEN,
            norm_eps: 1e-5,
            rounding: NormRounding::Once,
        },
        last: norm(99),
        ends: (
            TableParams {
                dtype: made::T,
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

type Seq<B> = Sequence<States<B, KeptOf<MixersOnly, B>>, B>;

/// Runs `tokens` as one step, unchecked and kept whole, and returns the bits of its scores.
fn step<B: Runs>(
    model: &Decoder<MixersOnly, B>,
    sequence: &mut Seq<B>,
    tokens: &[u32],
) -> Vec<u32> {
    let shape = match tokens.len() {
        1 => StepShape::Decode { sequences: 1 },
        n => StepShape::Prefill { tokens: n },
    };
    let backend = B::default();
    let plan =
        Decoder::<MixersOnly, B>::plan(model.config(), shape, &mut PlanCtx::new(&backend)).unwrap();
    let feeds =
        (plan.stages().iter()).filter(|stage| matches!(stage.block, Block::FeedForward { .. }));
    assert_eq!(feeds.count(), 0, "a model of mixers alone plans no feed");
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
    values::bits(&scores)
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
fn a_model_of_mixers_alone_on_only_its_ops_is_the_cpu_backend() {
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
