//! Each layer's attention of the made-up DeepSeek-V4.1 (`fixtures/generate.py`) from its own inputs, over the authors' steps, its
//! states and the values passed between layers kept as the decoder keeps them: against the authors' outputs.

mod common;

use std::{collections::BTreeMap, fs};

use common::{
    HIDDEN, RATIOS, authors_cuts, bf16_buffer, bf16s, fixture, fixtures, format, rows_of,
    steps_apart,
};
use rheon_arch_deepseek4::{
    Config, Sparse, SparseParams, SparseState, SparseWeights, attention, output, uses,
};
use rheon_backend_cpu::{Backend, Buffer, Matrix};
use rheon_core::{
    Backend as _, Completion as _, Queue as _, TensorDesc, TensorSource as _, ir::Effect,
};
use rheon_layers_attn::Weighting;
use rheon_mixers::Passed;
use rheon_quant_fp::BlockFloat;
use rheon_states::{Access, Held, Place, State};

type Params = <SparseState as State<Backend>>::Params;
type Kept = <SparseState as State<Backend>>::Kept;
type Staged = <SparseState as State<Backend>>::Step;

fn config() -> Config {
    serde_json::from_str(&fs::read_to_string(fixtures().join("model.json")).unwrap()).unwrap()
}

/// Each layer's attention of `c`, its read's weights as `weighting` says.
fn layers(
    (c, weighting): (&Config, Weighting),
) -> Vec<(SparseParams, SparseWeights<Matrix, Backend>)> {
    let (b, f) = (Backend::new(), fixture("model.safetensors"));
    (0..c.layers.len())
        .map(|l| {
            let (params, weights) = attention(&b, c, (&format(), &f), l).unwrap();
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

/// Each layer's heads' values before the grouped output, and its outputs, over the authors' steps, each row's, from its inputs in fixture `run`, its read's weights as `weighting` says.
fn outputs(run: &str, weighting: Weighting) -> Vec<(Vec<f32>, Vec<f32>)> {
    let (b, c) = (Backend::new(), config());
    let layers = layers((&c, weighting));
    let run = fixture(run);
    let inputs: Vec<_> = (0..c.layers.len())
        .map(|l| bf16s(run.require(&format!("layers.{l}.input")).unwrap().bytes()))
        .collect();
    let mut kept: BTreeMap<u16, (Params, Kept)> = BTreeMap::new();
    let mut outputs = vec![(Vec::new(), Vec::new()); c.layers.len()];
    let mut start = 0;
    for end in authors_cuts() {
        let at = Place {
            start,
            rows: end - start,
        };
        let queue = b.new_queue().unwrap();
        let mut batch = queue.batch();
        let mut steps: BTreeMap<u16, Staged> = BTreeMap::new();
        let mut values: BTreeMap<u16, Buffer> = BTreeMap::new();
        let mut outs = Vec::new();
        for (layer, (params, weights)) in layers.iter().enumerate() {
            let used = uses(&c, layer).unwrap();
            let states = params.states().unwrap();
            for (u, (state, _)) in used.states.iter().zip(&states) {
                let (_, kept) = kept
                    .entry(u.state)
                    .or_insert_with(|| (state.clone(), SparseState::empty(&b, state).unwrap()));
                steps
                    .entry(u.state)
                    .or_insert_with(|| SparseState::stage(&b, state, kept, at).unwrap());
            }
            // The step's parts of its states, its window's to write and the entries' as their use says.
            let mut held: Vec<Vec<Held<'_, Backend, SparseState>>> = Vec::new();
            let mut mine: Vec<(u16, Staged)> = used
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
            let x = bf16_buffer(&inputs[layer][start * HIDDEN..end * HIDDEN]);
            let mut out = b
                .alloc_unset(&TensorDesc::new(c.dtype, [at.rows, HIDDEN]))
                .unwrap();
            let reads = used.reads.iter().map(|v| &values[v]).collect();
            let mut passed = Passed {
                reads,
                writes: Vec::new(),
            };
            let heads = Sparse::heads::<Backend, BlockFloat>(
                &b,
                &mut batch,
                (params, weights),
                &x,
                &mut held,
                &mut passed,
            )
            .unwrap();
            output::<Backend, BlockFloat>(
                &b,
                &mut batch,
                &params.output,
                &weights.output,
                &heads,
                at.rows,
                &mut out,
            )
            .unwrap();
            let written: Vec<Buffer> = passed.writes;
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
        for (number, step) in steps {
            let (params, old) = kept.remove(&number).unwrap();
            let next = SparseState::kept(&b, &params, old, step, at, at.rows);
            kept.insert(number, (params, next));
        }
        for (layer, (heads, out)) in outs.iter().enumerate() {
            outputs[layer].0.extend(bf16s(&heads.to_bytes()));
            outputs[layer].1.extend(rows_of(out, 0, at.rows, HIDDEN));
        }
        start = end;
    }
    outputs
}

/// The authors' read: weights in blocks of 64 picks, rounded to `bf16`.
const BLOCKS: Weighting = Weighting::Blocks {
    slots: 64,
    rounded: rheon_core::DType::BF16,
};

/// How many values of `got` aren't `want`'s, of fixture `run`'s outputs of `layer`.
fn differ(run: &str, layer: usize, got: &[f32]) -> usize {
    let want = bf16s(
        fixture(run)
            .require(&format!("layers.{layer}.output"))
            .unwrap()
            .bytes(),
    );
    assert_eq!(got.len(), want.len());
    got.iter()
        .zip(&want)
        .filter(|(g, w)| g.to_bits() != w.to_bits())
        .count()
}

#[test]
fn each_layers_attention_is_the_authors_heads_within_a_step_and_output_to_the_bit() {
    let r = fixture("model_run.safetensors");
    for (layer, (heads, out)) in outputs("model_run.safetensors", BLOCKS).iter().enumerate() {
        // The heads' values before the grouped output rounds them, which could hide an error: each within a step of `bf16`.
        let want = bf16s(r.require(&format!("layers.{layer}.heads")).unwrap().bytes());
        assert_eq!(heads.len(), want.len());
        let far = (heads.iter().zip(&want))
            .filter(|&(g, w)| !g.is_finite() || !w.is_finite() || steps_apart(*g, *w) > 1)
            .count();
        assert_eq!(far, 0, "layer {layer}'s heads");
        assert_eq!(
            differ("model_run.safetensors", layer, out),
            0,
            "layer {layer} (ratio {})",
            RATIOS[layer]
        );
    }
}

#[test]
fn read_wide_each_layers_attention_is_the_authors_whose_kernel_keeps_its_weights_in_f32() {
    // The one rounding between the two reads: wide, rheon's read is the reference's whose kernel keeps its weights in `f32`, to the
    // bit; in blocks, it isn't.
    let (wide, blocked) = (
        outputs("model_run_f32.safetensors", Weighting::Wide),
        outputs("model_run_f32.safetensors", BLOCKS),
    );
    let mut apart = 0;
    for (layer, ((_, wide), (_, blocked))) in wide.iter().zip(&blocked).enumerate() {
        assert_eq!(
            differ("model_run_f32.safetensors", layer, wide),
            0,
            "layer {layer}"
        );
        apart += differ("model_run_f32.safetensors", layer, blocked);
    }
    assert!(apart > 0);
}
