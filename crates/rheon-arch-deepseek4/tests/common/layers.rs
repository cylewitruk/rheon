//! Each layer's attention of the made-up DeepSeek-V4.1 from its own inputs, over the authors' steps, on any backend: its states and
//! the values passed between layers kept as the decoder keeps them.

use std::collections::BTreeMap;

use half::bf16;
use rheon_arch_deepseek4::{
    Config, Sparse, SparseOps, SparseParams, SparseState, SparseWeights, attention, output, uses,
};
use rheon_core::{
    Backend, CacheRows, Completion as _, DType, Queue as _, ReadBack, TensorDesc,
    TensorSource as _, TensorView, ir::Effect,
};
use rheon_layers_attn::Weighting;
use rheon_layers_base::Linear;
use rheon_mixers::Passed;
use rheon_quant_fp::BlockFloat;
use rheon_states::{Access, Held, Or, Place, RowTensor, State};

use super::{HIDDEN, authors_cuts, bf16s, fixture, format};

/// What a backend runs a layer's attention with, and reads back.
pub trait Runs: SparseOps<BlockFloat> + ReadBack {}

impl<B: SparseOps<BlockFloat> + ReadBack> Runs for B {}

type Params<B> = <SparseState as State<B>>::Params;
type Kept<B> = <SparseState as State<B>>::Kept;
type Staged<B> = <SparseState as State<B>>::Step;
type Layer<B> = (
    SparseParams,
    SparseWeights<<B as Linear<BlockFloat>>::Matrix, B>,
);

/// Each layer's attention of `c`, its read's weights as `weighting` says.
pub fn layers<B: Runs>(b: &B, (c, weighting): (&Config, Weighting)) -> Vec<Layer<B>> {
    let f = fixture("model.safetensors");
    (0..c.layers.len())
        .map(|l| {
            let (params, weights) = attention(b, c, (&format(), &f), l).unwrap();
            (
                SparseParams {
                    weighting,
                    ..params
                },
                weights,
            )
        })
        .collect()
}

/// `values` as a buffer of `bf16`.
pub fn bf16_on<B: Backend>(b: &B, values: &[f32]) -> B::Buffer {
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
        .collect();
    let desc = TensorDesc::new(DType::BF16, [values.len()]);
    b.upload(&TensorView::new(desc, &bytes).unwrap()).unwrap()
}

/// Each layer's heads' values before the grouped output, and its outputs, over the authors' steps, each row's, from its inputs in
/// fixture `run`, on `b`, its read's weights as `weighting` says.
pub fn outputs<B: Runs>(
    b: &B,
    c: &Config,
    run: &str,
    weighting: Weighting,
) -> Vec<(Vec<f32>, Vec<f32>)> {
    run_layers(b, c, (run, &authors_cuts()), weighting).outputs
}

/// What the layers made over the authors' steps.
pub struct Ran {
    /// Each layer's heads' values before the grouped output, and its outputs.
    pub outputs: Vec<(Vec<f32>, Vec<f32>)>,
    /// The bytes of each value that layers pass on (picks, candidates), by its number, each step's after the last's.
    pub passed: BTreeMap<u16, Vec<u8>>,
    /// The bytes of each state's rows kept after each step (window rows; entries and index keys), by its number: each tensor's,
    /// oldest first, a step's after the last's.
    pub kept: BTreeMap<u16, Vec<Vec<u8>>>,
    /// The same of the raw rows a pooled state keeps of its unfinished group.
    pub raw: BTreeMap<u16, Vec<Vec<u8>>>,
}

/// [`outputs`] of steps that end at `cuts`, and what else the layers made.
pub fn run_layers<B: Runs>(
    b: &B,
    c: &Config,
    (run, cuts): (&str, &[usize]),
    weighting: Weighting,
) -> Ran {
    let layers = layers(b, (c, weighting));
    let run = fixture(run);
    let inputs: Vec<_> = (0..c.layers.len())
        .map(|l| bf16s(run.require(&format!("layers.{l}.input")).unwrap().bytes()))
        .collect();
    let mut kept: BTreeMap<u16, (Params<B>, Kept<B>)> = BTreeMap::new();
    let mut ran = Ran {
        outputs: vec![(Vec::new(), Vec::new()); c.layers.len()],
        passed: BTreeMap::new(),
        kept: BTreeMap::new(),
        raw: BTreeMap::new(),
    };
    let mut start = 0;
    for &end in cuts {
        let at = Place {
            start,
            rows: end - start,
        };
        let queue = b.new_queue().unwrap();
        let mut batch = queue.batch();
        let mut steps: BTreeMap<u16, Staged<B>> = BTreeMap::new();
        let mut values: BTreeMap<u16, B::Buffer> = BTreeMap::new();
        let mut outs = Vec::new();
        for (layer, (params, weights)) in layers.iter().enumerate() {
            let used = uses(c, layer).unwrap();
            let states = params.states().unwrap();
            for (u, (state, _)) in used.states.iter().zip(&states) {
                let (_, kept) = kept
                    .entry(u.state)
                    .or_insert_with(|| (state.clone(), SparseState::empty(b, state).unwrap()));
                steps
                    .entry(u.state)
                    .or_insert_with(|| SparseState::stage(b, state, kept, at).unwrap());
            }
            // The step's parts of its states, its window's to write and the entries' as their use says.
            let mut held: Vec<Vec<Held<'_, B, SparseState>>> = Vec::new();
            let mut mine: Vec<(u16, Staged<B>)> = used
                .states
                .iter()
                .map(|u| (u.state, steps.remove(&u.state).unwrap()))
                .collect();
            for ((number, step), u) in mine.iter_mut().zip(&used.states) {
                let (params, kept) = &kept[number];
                let step = match u.effect {
                    Effect::Writes => Access::Write(step),
                    _ => Access::Read(&*step),
                };
                held.push(vec![Held {
                    params,
                    kept,
                    step,
                    at,
                }]);
            }
            let x = bf16_on(b, &inputs[layer][start * HIDDEN..end * HIDDEN]);
            let mut out = b
                .alloc_unset(&TensorDesc::new(c.dtype, [at.rows, HIDDEN]))
                .unwrap();
            let reads = used.reads.iter().map(|v| &values[v]).collect();
            let mut passed = Passed {
                reads,
                writes: Vec::new(),
            };
            let heads = Sparse::heads::<B, BlockFloat>(
                b,
                &mut batch,
                (params, weights),
                &x,
                &mut held,
                &mut passed,
            )
            .unwrap();
            output::<B, BlockFloat>(
                b,
                &mut batch,
                &params.output,
                &weights.output,
                &heads,
                at.rows,
                &mut out,
            )
            .unwrap();
            let written: Vec<B::Buffer> = passed.writes;
            drop(held);
            for (number, step) in mine {
                steps.insert(number, step);
            }
            for (value, buffer) in used.writes.iter().zip(written) {
                values.insert(*value, buffer);
            }
            outs.push((heads, out));
        }
        queue.commit(batch).wait_host().unwrap();
        keep_steps(b, steps, &mut kept, at, &mut ran);
        ran.add_step(b, &values, &outs, at.rows);
        start = end;
    }
    ran
}

/// Keeps each state's `steps` of the rows `at`, every row, and adds what each state keeps then to `ran`.
fn keep_steps<B: Runs>(
    b: &B,
    steps: BTreeMap<u16, Staged<B>>,
    kept: &mut BTreeMap<u16, (Params<B>, Kept<B>)>,
    at: Place,
    ran: &mut Ran,
) {
    for (number, step) in steps {
        let (params, old) = kept.remove(&number).unwrap();
        let next = SparseState::kept(b, &params, old, step, at, at.rows);
        kept.insert(number, (params, next));
    }
    for (&number, (params, kept)) in kept.iter() {
        let (rows, raw) = read_state(b, params, kept);
        ran.kept.entry(number).or_default().extend(rows);
        ran.raw.entry(number).or_default().extend(raw);
    }
}

/// A layer's heads' values and its output.
type Heads<B> = (<B as Backend>::Buffer, <B as Backend>::Buffer);

impl Ran {
    /// Adds a step's passed `values`, and each layer's heads and `rows` rows of output of `outs`.
    fn add_step<B: Runs>(
        &mut self,
        b: &B,
        values: &BTreeMap<u16, B::Buffer>,
        outs: &[Heads<B>],
        rows: usize,
    ) {
        for (value, buffer) in values {
            let bytes = b.read_back(buffer).unwrap();
            self.passed.entry(*value).or_default().extend(bytes);
        }
        for (layer, (heads, out)) in outs.iter().enumerate() {
            self.outputs[layer]
                .0
                .extend(bf16s(&b.read_back(heads).unwrap()));
            let out = bf16s(&b.read_back(out).unwrap());
            self.outputs[layer].1.extend(&out[..rows * HIDDEN]);
        }
    }
}

/// A state's bytes: each tensor's kept rows, and a pooled state's raw rows.
pub type StateBytes = (Vec<Vec<u8>>, Vec<Vec<u8>>);

/// The bytes of a state's kept rows, each tensor's oldest first (window rows; entries and index keys); and, of a pooled state, those
/// of its raw rows.
pub fn read_state<B: Runs>(b: &B, params: &Params<B>, kept: &Kept<B>) -> StateBytes {
    let read = |rows: Vec<CacheRows<'_, B>>, tensor: &RowTensor| -> Vec<u8> {
        let size = tensor.width * tensor.dtype.size_bytes();
        (rows.into_iter())
            .flat_map(|r| {
                b.read_back(r.buffer).unwrap()[r.start * size..][..r.rows * size].to_vec()
            })
            .collect()
    };
    match (params, kept) {
        (Or::Second(Or::First(p)), Or::Second(Or::First(k))) => {
            let each = p.tensors.iter().enumerate();
            (
                each.map(|(at, t)| read(k.tensor(at).collect(), t))
                    .collect(),
                Vec::new(),
            )
        }
        (Or::Second(Or::Second(p)), Or::Second(Or::Second(k))) => {
            let pooled = p.pooled().iter().enumerate();
            let raw = p.raw().iter().enumerate();
            (
                pooled
                    .map(|(at, t)| read(k.pooled_of(at).collect(), t))
                    .collect(),
                raw.map(|(at, t)| read(k.raw_of(at).collect(), t)).collect(),
            )
        }
        _ => panic!("a state that isn't rows or pooled rows"),
    }
}
