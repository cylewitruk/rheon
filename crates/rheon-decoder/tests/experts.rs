//! A made-up model of Qwen3.5's block of experts, in a layer of its own, against its authors' public code: routed experts stored stacked,
//! the authors' router, whose routes land on the host, and the shared expert scaled by its gate. `fixtures/generate_moe.py` records it.

use std::{
    assert_matches,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use half::bf16;
use rheon_backend_cpu::{Backend, Batch, Buffer, Matrix};
use rheon_core::{
    Activations, Architecture as _, Backend as _, CombineOrder, Completion as _, DType, Dense,
    DenseMatrix, Drive as _, Error, ExpertCatalog, ExpertKey, ExpertLayout, ExpertParams,
    RecordArithmetic, Records, Result, Sequence, Set, Step, TensorDesc, TensorFile,
    TensorSource as _, TensorView,
    ir::{self, Bindings, Bound, PlanCtx, StepShape},
    lower::Arch,
    sequence::Cut,
};
use rheon_decoder::{
    Decoder, ExpertError, Gated, GatedWeights, KeptOf, Layout, Loaded, Model, NoTokens, Part,
    Routed, Scaled, ScaledParams, ScaledWeights, Table, TableParams, TableWeights, Work,
};
use rheon_experts::{Resident, SourceReader, Stacked, Stacks};
use rheon_layers::{
    base::Linear,
    ffn::{SwigluArithmetic, SwigluParams, SwigluWeights},
    moe::{
        Best, ExpertRows, Normalize, OfScores, OfScoresParams, OnHost, Own, Parted, PartedParams,
        PartedWeights, RunsExperts, Softmax, Swiglu,
    },
    residual::{NormRounding, Plain, PlainParams, PlainWeights},
};
use rheon_mixers::Attention;
use rheon_states::States;
use rheon_testing::cause;
use rheon_weights_safetensors::Safetensors;

const T: DType = DType::BF16;
const HIDDEN: usize = 32;
const INNER: usize = 16;
const SHARED: usize = 24;
const EXPERTS: usize = 8;
const VOCAB: usize = 16;

/// Failure produced by this test fixture.
#[derive(Debug, thiserror::Error)]
enum FixtureError {
    /// The fixture has no plan.
    #[error("an empty plan")]
    Empty,
}

/// One layer: the block of experts and the shared expert beside it.
struct Block;

impl Model for Block {
    type Config = ();
    type Quant = Dense;
    type TokenMixer = Attention;
    type Feed = Scaled<Gated>;
    type Tokens = NoTokens;
    type Shortcut = Plain;
    type Ends = Table;
    type Join = rheon_decoder::NoDraft;

    fn layout((): &()) -> Result<Layout> {
        Ok(vec![Work::Experts(0, Some(()))])
    }
}

type Experts = Set<Swiglu, Dense, Counted>;

/// The backend's own kernels, counting each call, so that a test sees that the experts' own way runs them.
struct Counted;

static RUNS: AtomicUsize = AtomicUsize::new(0);

impl RunsExperts<Backend, Experts> for Counted {
    fn experts(
        backend: &Backend,
        batch: &mut Batch,
        params: &ExpertParams<Experts>,
        records: &impl Records<ExpertLayout<Experts>>,
        arithmetic: &RecordArithmetic,
        x: &Buffer,
        experts: Vec<ExpertRows<Backend>>,
        out: &mut Buffer,
    ) -> Result<()> {
        RUNS.fetch_add(1, Ordering::Relaxed);
        <Own as RunsExperts<Backend, Experts>>::experts(
            backend, batch, params, records, arithmetic, x, experts, out,
        )
    }
}
type Route = Parted<Softmax, Best, OfScores>;
type Toy = Decoder<Block, Backend, Routed<Backend, Experts, Route, Resident<Backend>>>;
type Seq = Sequence<States<Backend, KeptOf<Block, Backend>>, Backend>;

fn bf16s(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
        .collect()
}

struct Fixture(Safetensors<Vec<u8>>);

impl Fixture {
    fn read() -> Self {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"));
        Self(Safetensors::read(&path.join("tests/fixtures/reference_moe.safetensors")).unwrap())
    }

    fn floats(&self, name: &str) -> Vec<f32> {
        self.0.require(name).unwrap().to_f32s().unwrap()
    }

    /// A tensor, in bf16.
    fn bf16(&self, name: &str) -> (TensorDesc, Vec<u8>) {
        let desc = self.0.require(name).unwrap().desc().clone();
        (TensorDesc::new(T, desc.shape), bf16s(&self.floats(name)))
    }

    fn matrix(&self, name: &str) -> Matrix {
        let (desc, bytes) = self.bf16(name);
        let view = TensorView::new(desc, &bytes).unwrap();
        Linear::<Dense>::matrix(&Backend::new(), &DenseMatrix::new(view).unwrap().into()).unwrap()
    }

    fn f32s(&self, name: &str) -> Buffer {
        Buffer::from_f32s(&self.floats(name))
    }
}

/// The routed experts, stored stacked as MLX's checkpoints do, and loaded once.
fn routed(f: &Fixture) -> Routed<Backend, Experts, Route, Resident<Backend>> {
    routed_as(f, T, HIDDEN)
}

/// The same, as experts whose rows are `width` values of `dtype`, of the same bytes.
fn routed_as(
    f: &Fixture,
    dtype: DType,
    width: usize,
) -> Routed<Backend, Experts, Route, Resident<Backend>> {
    let parts = ["gate", "up", "down"];
    // The fixture's, or zeros of the shapes and type asked for.
    let tensor = |part: &str| {
        if (dtype, width) == (T, HIDDEN) {
            return f.bf16(part);
        }
        let shape = if part == "down" {
            [EXPERTS, width, INNER]
        } else {
            [EXPERTS, INNER, width]
        };
        let desc = TensorDesc::new(dtype, shape);
        let zeros = vec![0; desc.byte_len()];
        (desc, zeros)
    };
    let stacked = parts.map(|part| (format!("mlp.switch_mlp.{part}_proj.weight"), tensor(part)));
    let source = Arc::new(Stacked {
        source: TensorFile {
            tensors: stacked.into_iter().collect(),
            ..TensorFile::default()
        },
        stacks: Stacks::new("experts", "switch_mlp"),
    });
    let names: Vec<Vec<String>> = (0..EXPERTS)
        .map(|e| {
            parts
                .map(|part| format!("mlp.experts.{e}.{part}_proj"))
                .into()
        })
        .collect();
    let params = SwigluParams {
        dtype,
        hidden: width,
        intermediate: INNER,
        clamp: None,
        stacked: true,
        arithmetic: SwigluArithmetic::DEFAULT,
    };
    let mut catalog = ExpertCatalog::default();
    catalog.add(&Dense, &source, 0, params, &names).unwrap();
    let catalog = Arc::new(catalog);
    let reader = SourceReader::new(Arc::clone(&catalog), source);
    let keys = (0..EXPERTS).map(|e| ExpertKey {
        layer: 0,
        expert: u16::try_from(e).unwrap(),
    });
    let store = Resident::load(&Backend::new(), &reader, keys).unwrap();
    let route = PartedParams {
        dtype: T,
        logits: T,
        hidden: HIDDEN,
        experts: EXPERTS,
        top: 2,
        weigh: OfScoresParams {
            normalize: Normalize::Always,
            epsilon: 0.0,
            scale: 1.0,
            to: Some(T),
        },
        order: CombineOrder::ExpertId,
    };
    let router = PartedWeights {
        matrix: Buffer::from_f32s(&f.floats("router")),
        bias: None,
        pick: Vec::new(),
        eligible: Vec::new(),
    };
    Routed {
        catalog,
        store,
        route,
        routers: [(0, router)].into(),
        routed: OnHost,
    }
}

fn toy(f: &Fixture) -> Toy {
    toy_of(f, routed(f)).unwrap()
}

fn toy_of(f: &Fixture, experts: Routed<Backend, Experts, Route, Resident<Backend>>) -> Result<Toy> {
    let shared = ScaledWeights {
        feed: GatedWeights::Plain(SwigluWeights {
            gate: f.matrix("shared.gate"),
            up: f.matrix("shared.up"),
            down: f.matrix("shared.down"),
        }),
        gate: f.matrix("shared.scale"),
    };
    let params = ScaledParams {
        feed: SwigluParams {
            dtype: T,
            hidden: HIDDEN,
            intermediate: SHARED,
            clamp: None,
            stacked: false,
            arithmetic: SwigluArithmetic::DEFAULT,
        },
        dtype: T,
        hidden: HIDDEN,
    };
    let model = Loaded {
        states: Vec::new(),
        parts: vec![Part::experts(
            0,
            Some((params, shared)),
            PlainWeights {
                norm: f.f32s("decoder.norm"),
            },
        )],
        shortcut: PlainParams {
            dtype: T,
            hidden: HIDDEN,
            norm_eps: 1e-6,
            rounding: NormRounding::Once,
        },
        last: f.f32s("decoder.final"),
        ends: (
            TableParams {
                dtype: T,
                vocab: VOCAB,
                logits: None,
            },
            TableWeights {
                embedding: Arc::new(f.matrix("decoder.embedding")),
                head: Arc::new(f.matrix("decoder.head")),
            },
        ),
        draft: None,
    };
    Decoder::with_experts(Arc::new(Backend::new()), (), model, experts)
}

/// The scores of `tokens`, read as one step, cut after the router, whose route lands on the host.
fn step(toy: &Toy, sequence: &mut Seq, tokens: &[u32]) -> Vec<u8> {
    step_saying(toy, sequence, tokens, None).unwrap()
}

/// The same, the router said to read rows of `rows`, or nothing said.
fn step_saying(
    toy: &Toy,
    sequence: &mut Seq,
    tokens: &[u32],
    said: Option<Activations>,
) -> Result<Vec<u8>> {
    let shape = StepShape::Prefill {
        tokens: tokens.len(),
    };
    let mut plan = Toy::plan(toy.config(), shape, &mut PlanCtx::new(&Backend::new()))?;
    for stage in plan.stages_mut() {
        if let ir::Block::Router { rows, .. } = &mut stage.block {
            *rows = said;
        }
    }
    let (cuts, lands) = toy.cuts(&plan);
    assert_matches!(cuts[..], [Cut::Land(_)]);
    let queue = Backend::new().new_queue()?;
    let mut step = Step::new(&queue);
    step.stage(sequence, tokens.len())?;
    let mut values = Bindings::new(&plan);
    let bytes = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
    values.bind(plan.inputs()[0], Bound::Buffer(Buffer::from_bytes(bytes)))?;
    let mut lands = lands.iter();
    step.encode_segmented(
        &queue,
        &plan,
        &Arch(toy),
        &mut values,
        &[&*sequence],
        &cuts,
        |at, values| toy.land(at, lands.next().unwrap(), values),
    )?;
    let done = step.submit(&queue)?;
    done.done().wait_host()?;
    done.finish(&mut [sequence], &[tokens.len()])?;
    let last = plan.stages().last().map(|stage| stage.outputs[0]);
    let last = last.ok_or_else(|| Error::contract(FixtureError::Empty))?;
    Ok(values.buffer(last)?.to_bytes())
}

/// Within 1/512 of `want`, and nearly all the same: the products' sums run in other orders.
fn close(got: &[u8], want: &[f32]) {
    let got: Vec<f32> = (got.as_chunks().0.iter())
        .map(|&b| bf16::from_le_bytes(b).to_f32())
        .collect();
    assert_eq!(got.len(), want.len());
    for (g, w) in got.iter().zip(want) {
        assert!(
            (g - w).abs() <= w.abs().max(1.0) / 512.0,
            "{g} instead of {w}"
        );
    }
    let other = (got.iter().zip(want))
        .filter(|(g, w)| g.to_bits() != w.to_bits())
        .count();
    assert!(other * 50 <= want.len(), "{other} of {} differ", want.len());
}

#[test]
fn a_block_of_experts_is_the_authors() {
    let f = Fixture::read();
    let toy = toy(&f);
    let tokens = f.0.require("decoder.tokens").unwrap();
    let tokens: Vec<u32> = (tokens.bytes().as_chunks().0.iter())
        .map(|&t| u32::from_le_bytes(t))
        .collect();
    let mut whole = Sequence::new(toy.state().unwrap());
    let runs = RUNS.load(Ordering::Relaxed);
    let scores = step(&toy, &mut whole, &tokens);
    close(&scores, &f.floats("decoder.scores"));
    assert!(RUNS.load(Ordering::Relaxed) > runs);
    // In pieces, unevenly: the same bytes.
    let mut pieces = Sequence::new(toy.state().unwrap());
    let first = step(&toy, &mut pieces, &tokens[..4]);
    let rest = step(&toy, &mut pieces, &tokens[4..]);
    assert_eq!([first, rest].concat(), scores);
}

#[test]
fn a_router_said_to_read_rows_of_another_type_than_it_does_is_refused() {
    let f = Fixture::read();
    let toy = toy(&f);
    let tokens = [1, 2, 3];
    let run = |said| {
        let mut sequence = Sequence::new(toy.state().unwrap());
        step_saying(&toy, &mut sequence, &tokens, said)
    };
    let rows = |dtype| Activations {
        dtype,
        width: HIDDEN,
    };
    // Said as it reads them: the same bytes as said of none.
    assert_eq!(run(Some(rows(T))).unwrap(), run(None).unwrap());
    // Of `f16`, as many bytes as its `bf16`: refused, by their type.
    let error = run(Some(rows(DType::F16))).unwrap_err();
    assert_matches!(cause(&error), ExpertError::Declared { declared, .. } if *declared == Some(rows(DType::F16)));
}

#[test]
fn experts_whose_rows_are_others_are_refused() {
    let f = Fixture::read();
    // Rows of 16 values of f32 have as many bytes as those of 32 of bf16.
    assert!(toy_of(&f, routed_as(&f, T, HIDDEN)).is_ok());
    let other = routed_as(&f, DType::F32, HIDDEN / 2);
    assert_matches!(toy_of(&f, other).err(), Some(Error::Mismatch(_)));
    // The same of a router alone, with a matrix that fits it.
    let mut other = routed(&f);
    other.route.dtype = DType::F32;
    other.route.hidden = HIDDEN / 2;
    let matrix = Buffer::from_f32s(&vec![0.0; EXPERTS * HIDDEN / 2]);
    other.routers.get_mut(&0).unwrap().matrix = matrix;
    assert_matches!(toy_of(&f, other).err(), Some(Error::Mismatch(_)));
}
