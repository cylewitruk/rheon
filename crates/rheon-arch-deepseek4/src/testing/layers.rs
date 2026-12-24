//! Each layer's attention of the made-up DeepSeek-V4.1 from its own inputs, over the authors' steps, on any backend: its states and
//! the values passed between layers kept as the decoder keeps them.

use std::collections::BTreeMap;

use rheon_core::{
    Backend, Completion as _, Queue as _, ReadBack, TensorDesc, TensorSource, ir::Effect,
};
use rheon_decoder::spec::{LoadCx, LoadTokenMixer as _};
use rheon_layers::{
    attn::Weighting,
    base::{Linear, Loader},
};
use rheon_mixers::Passed;
use rheon_quant_fp::BlockFloat;
use rheon_states::{Access, Held, Place, State};
use rheon_testing::{baselines::state_bytes, device, values};

use super::{HIDDEN, T, attention_uses, authors_cuts, fixtures, format};
use crate::{
    Config, HOME, Sparse, SparseOps, SparseParams, SparseSpec, SparseState, SparseWeights, output,
    records,
};

/// What a backend runs a layer's attention with, and reads back.
pub trait Runs: SparseOps<BlockFloat> + ReadBack {}

impl<B: SparseOps<BlockFloat> + ReadBack> Runs for B {}

type Params<B> = <SparseState as State<B>>::Params;
type Kept<B> = <SparseState as State<B>>::Kept;
type Staged<B> = <SparseState as State<B>>::Step;
/// A layer's attention: its settings and weights.
pub type Layer<B> = (
    SparseParams,
    SparseWeights<<B as Linear<BlockFloat>>::Matrix, B>,
);

/// Layer `layer`'s attention of `c` on `b`, its weights in `source`, loaded by its description ([`SparseSpec`]).
pub fn layer<B: Runs>(b: &B, c: &Config, source: &impl TensorSource, layer: usize) -> Layer<B> {
    let format = format();
    let loader = Loader {
        backend: b,
        format: &format,
        source,
    };
    let mut cx = LoadCx::new(loader, c.dtype, c.hidden);
    let name = format!("layers.{layer}.attn");
    SparseSpec::of(c, layer).load(&mut cx, &name).unwrap()
}

/// Each layer's attention of `c`, its read's weights as `weighting` says.
pub fn layers<B: Runs>(b: &B, (c, weighting): (&Config, Weighting)) -> Vec<Layer<B>> {
    let f = fixtures().file("model");
    (0..c.layers.len())
        .map(|l| {
            let (params, weights) = layer(b, c, &f, l);
            let params = SparseParams {
                weighting,
                ..params
            };
            (params, weights)
        })
        .collect()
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
    /// Each layer's heads' values as its read gives them, before they are turned back.
    pub reads: Vec<Vec<f32>>,
    /// The bytes of each value that layers pass on (picks, candidates), by its number in the model's records' spec, each step's after the
    /// last's.
    pub passed: BTreeMap<u16, Vec<u8>>,
    /// The bytes of each state's rows kept after each step (window rows; entries and index keys), by its number in the model's records'
    /// spec: each tensor's, oldest first, a step's after the last's.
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
    // What each layer uses and passes, numbered as its records' spec numbers them.
    let resolved = records(c, HOME).unwrap().resolve().unwrap();
    let uses: Vec<_> = attention_uses(resolved.layout()).collect();
    let run = fixtures().file(run);
    let inputs: Vec<_> = (0..c.layers.len())
        .map(|l| run.require(&format!("layers.{l}.input")).unwrap())
        .map(|input| values::floats(T, input.bytes()))
        .collect();
    let mut kept: BTreeMap<u16, (Params<B>, Kept<B>)> = BTreeMap::new();
    let mut ran = Ran {
        outputs: vec![(Vec::new(), Vec::new()); c.layers.len()],
        reads: vec![Vec::new(); c.layers.len()],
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
        for (layer, ((params, weights), used)) in layers.iter().zip(&uses).enumerate() {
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
            let x = device::upload(b, T, &inputs[layer][start * HIDDEN..end * HIDDEN]);
            let mut out = b
                .alloc_unset(&TensorDesc::new(c.dtype, [at.rows, HIDDEN]))
                .unwrap();
            let reads = used.reads.iter().map(|v| &values[v]).collect();
            let mut passed = Passed {
                reads,
                writes: Vec::new(),
            };
            let [read, heads] = Sparse::read_and_heads::<B, BlockFloat>(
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
            outs.push((read, heads, out));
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
        let (rows, raw) = state_bytes::<B, SparseState>(b, params, kept);
        ran.kept.entry(number).or_default().extend(rows);
        ran.raw.entry(number).or_default().extend(raw);
    }
}

/// A layer's heads' values as its read gives them and turned back, and its output.
type Heads<B> = (
    <B as Backend>::Buffer,
    <B as Backend>::Buffer,
    <B as Backend>::Buffer,
);

impl Ran {
    /// Adds a step's passed `values`, and each layer's read, heads and `rows` rows of output of `outs`.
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
        for (layer, (read, heads, out)) in outs.iter().enumerate() {
            self.reads[layer].extend(device::read(b, T, read));
            self.outputs[layer].0.extend(device::read(b, T, heads));
            let out = device::read(b, T, out);
            self.outputs[layer].1.extend(&out[..rows * HIDDEN]);
        }
    }
}
