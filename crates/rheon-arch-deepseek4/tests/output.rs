//! Each layer's grouped output of the made-up DeepSeek-V4.1 (`fixtures/generate.py`), from its heads' values as the authors' code
//! reads them.

use std::ops::Range;

use rheon_testing::values;

use crate::common::{self, HIDDEN, RATIOS, T, bf16_buffer, fixtures, format, rows_of};
use rheon_arch_deepseek4::{Groups, OutputParams, OutputWeights, output};
use rheon_backend_cpu::{Backend, Buffer};
use rheon_core::{Backend as _, Completion as _, Queue as _, TensorDesc, TensorSource as _};
use rheon_layers::base::{Loader, Product};
use rheon_quant_fp::BlockFloat;

const PARAMS: OutputParams = OutputParams {
    dtype: T,
    groups: 2,
    width: 128,
    rank: 32,
    hidden: HIDDEN,
};

/// Layer `layer`'s output weights, the inputs of `wo_a`'s products rounded as `format` says, those of `wo_b`'s as the checkpoint's;
/// each group's product with a bias of `bias`, if given.
fn weights(
    layer: usize,
    format: &BlockFloat,
    bias: Option<f32>,
) -> OutputWeights<rheon_backend_cpu::Matrix, Backend> {
    let (b, f, rounded) = (Backend::new(), fixtures().file("model"), common::format());
    let loader = |format| Loader {
        backend: &b,
        format,
        source: &f,
    };
    let (p, name) = (PARAMS, |part: &str| format!("layers.{layer}.attn.{part}"));
    let shape = [p.groups * p.rank, p.width];
    let rows = |group: usize| Range {
        start: group * p.rank,
        end: (group + 1) * p.rank,
    };
    let wo_a = (0..p.groups)
        .map(|group| Product {
            matrix: loader(format)
                .rows(&name("wo_a"), shape, &[rows(group)])
                .unwrap(),
            bias: bias.map(|bias| Buffer::from_f32s(&vec![bias; p.rank])),
        })
        .collect();
    let wo_b = loader(&rounded).product(&name("wo_b"), [p.hidden, p.groups * p.rank], false);
    OutputWeights {
        wo_a: Groups::new(wo_a),
        wo_b: wo_b.unwrap(),
    }
}

/// Layer `layer`'s output of the fixture's heads, by weights whose inputs round as `format` says.
fn output_of(layer: usize, format: &BlockFloat) -> (Vec<f32>, Vec<f32>) {
    biased_output_of(layer, format, None)
}

/// The same, each group's product with a bias of `bias`, if given.
fn biased_output_of(layer: usize, format: &BlockFloat, bias: Option<f32>) -> (Vec<f32>, Vec<f32>) {
    let r = fixtures().file("model_run");
    let b = Backend::new();
    let values = values::floats(
        T,
        r.require(&format!("layers.{layer}.heads")).unwrap().bytes(),
    );
    let want = values::floats(
        T,
        r.require(&format!("layers.{layer}.output"))
            .unwrap()
            .bytes(),
    );
    let rows = want.len() / HIDDEN;
    let queue = b.new_queue().unwrap();
    let mut batch = queue.batch();
    let weights = weights(layer, format, bias);
    let mut got = b.alloc_unset(&TensorDesc::new(T, [rows, HIDDEN])).unwrap();
    let values = bf16_buffer(&values);
    output::<Backend, BlockFloat>(&b, &mut batch, &PARAMS, &weights, &values, rows, &mut got)
        .unwrap();
    queue.commit(batch).wait_host().unwrap();
    (rows_of(&got, 0, rows, HIDDEN), want)
}

#[test]
fn each_layers_grouped_output_is_the_authors_and_rounds_each_groups_values() {
    for layer in 0..RATIOS.len() {
        let (got, want) = output_of(layer, &format());
        let differ = got
            .iter()
            .zip(&want)
            .filter(|(g, w)| g.to_bits() != w.to_bits())
            .count();
        assert_eq!(
            differ,
            0,
            "layer {layer}: {differ} of {} differ",
            want.len()
        );
        // Without the rounding of `wo_a`'s input, a fifth of it or more differs.
        let unrounded = BlockFloat {
            inputs: None,
            ..format()
        };
        let (got, _) = output_of(layer, &unrounded);
        let differ = got
            .iter()
            .zip(&want)
            .filter(|(g, w)| g.to_bits() != w.to_bits())
            .count();
        assert!(
            differ * 5 > want.len(),
            "layer {layer}: {differ} of {} differ unrounded",
            want.len()
        );
    }
}

/// Groups whose products add a bias take them one by one, as before the grouped product: a bias of zero gives the grouped output's
/// bytes, and another doesn't.
#[test]
fn groups_with_a_bias_take_their_products_one_by_one() {
    let Groups::Apart(_) = weights(2, &format(), Some(0.0)).wo_a else {
        panic!("biased groups taken together");
    };
    let Groups::Grouped(_) = weights(2, &format(), None).wo_a else {
        panic!("groups without a bias taken apart");
    };
    for layer in 0..RATIOS.len() {
        let (grouped, _) = output_of(layer, &format());
        let (zero, _) = biased_output_of(layer, &format(), Some(0.0));
        let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&zero), bits(&grouped), "layer {layer}");
        let (biased, _) = biased_output_of(layer, &format(), Some(0.25));
        assert_ne!(bits(&biased), bits(&grouped), "layer {layer}");
    }
}
