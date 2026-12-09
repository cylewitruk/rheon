//! Feeds against their authors' public code: Qwen3.5's shared expert, scaled by its gate. `fixtures/generate_moe.py` records it.

use std::path::Path;

use half::bf16;
use rheon_backend_cpu::{Backend, Buffer, Matrix};
use rheon_core::{
    Backend as _, Completion as _, DType, Dense, DenseMatrix, Queue as _, RecordArithmetic,
    TensorDesc, TensorSource as _, TensorView,
};
use rheon_decoder::{Feed, Gated, GatedWeights, Scaled, ScaledParams, ScaledWeights};
use rheon_layers_base::{Linear, NoTerm};
use rheon_layers_ffn::{SwigluArithmetic, SwigluParams, SwigluWeights};
use rheon_weights_safetensors::Safetensors;

const T: DType = DType::BF16;
const HIDDEN: usize = 32;
const SHARED: usize = 24;

fn bf16s(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
        .collect()
}

#[test]
fn a_shared_expert_scaled_by_its_gate_is_the_authors() {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/reference_moe.safetensors");
    let file = Safetensors::read(&path).unwrap();
    let floats = |name: &str| file.require(name).unwrap().to_f32s().unwrap();
    let backend = Backend::new();
    let matrix = |name: &str, rows: usize, cols: usize| -> Matrix {
        let bytes = bf16s(&floats(name));
        let view = TensorView::new(TensorDesc::new(T, [rows, cols]), &bytes).unwrap();
        Linear::<Dense>::matrix(&backend, &DenseMatrix::new(view).unwrap()).unwrap()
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
    let weights = ScaledWeights {
        feed: GatedWeights::Plain(SwigluWeights {
            gate: matrix("shared.gate", SHARED, HIDDEN),
            up: matrix("shared.up", SHARED, HIDDEN),
            down: matrix("shared.down", HIDDEN, SHARED),
        }),
        gate: matrix("shared.scale", 1, HIDDEN),
    };
    let x = Buffer::from_bytes(bf16s(&floats("x")));
    let rows = floats("x").len() / HIDDEN;
    let mut out = backend.alloc(&TensorDesc::new(T, [rows, HIDDEN])).unwrap();
    let queue = backend.new_queue().unwrap();
    let mut batch = queue.batch();
    let arithmetic = RecordArithmetic::default();
    <Scaled<Gated> as Feed<Backend, Dense>>::encode::<NoTerm>(
        &backend,
        &mut batch,
        &params,
        &weights,
        &ScaledWeights::default(),
        &arithmetic,
        &x,
        &mut out,
    )
    .unwrap();
    queue.commit(batch).wait_host().unwrap();
    assert_eq!(out.to_bytes(), bf16s(&floats("shared.out")));
}
