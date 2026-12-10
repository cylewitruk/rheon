//! Feeds against their authors' public code: Qwen3.5's shared expert, scaled by its gate. `fixtures/generate_moe.py` records it.

use std::{assert_matches, path::Path};

use half::bf16;
use rheon_backend_cpu::{Backend, Buffer, Matrix};
use rheon_core::{
    Backend as _, Completion as _, DType, Dense, DenseMatrix, Error, Queue as _, RecordArithmetic,
    TensorDesc, TensorSource as _, TensorView,
};
use rheon_decoder::{Feed, Gated, GatedWeights, Scaled, ScaledParams, ScaledWeights};
use rheon_layers_base::{AddAt, Keep, Linear, LowRank, LowRankRecord, NoTerm, Stacked};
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
        Linear::<Dense>::matrix(&backend, &DenseMatrix::new(view).unwrap().into()).unwrap()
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
        (&mut out, None),
    )
    .unwrap();
    queue.commit(batch).wait_host().unwrap();
    assert_eq!(out.to_bytes(), bf16s(&floats("shared.out")));
}

/// `v`, below 256, as a float.
fn small(v: usize) -> f32 {
    f32::from(u8::try_from(v).unwrap())
}

#[test]
fn a_scaled_feed_whose_keeping_is_refused_writes_nothing_and_its_retry_keeps_all() {
    let backend = Backend::new();
    let matrix = |rows: usize, cols: usize, seed: usize| -> Matrix {
        let values: Vec<f32> = (0..rows * cols)
            .map(|i| small((i * 7 + seed) % 11) / 11.0 - 0.5)
            .collect();
        let bytes = bf16s(&values);
        let view = TensorView::new(TensorDesc::new(T, [rows, cols]), &bytes).unwrap();
        Linear::<Dense>::matrix(&backend, &DenseMatrix::new(view).unwrap().into()).unwrap()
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
            gate: matrix(SHARED, HIDDEN, 1),
            up: matrix(SHARED, HIDDEN, 2),
            down: matrix(HIDDEN, SHARED, 3),
        }),
        gate: matrix(1, HIDDEN, 4),
    };
    let record = |seed: usize| LowRankRecord {
        a: Buffer::from_f32s(
            &(0..2 * HIDDEN)
                .map(|i| small((i + seed) % 5) / 10.0)
                .collect::<Vec<_>>(),
        ),
        b: Buffer::from_f32s(
            &(0..SHARED * 2)
                .map(|i| small((i + seed) % 3) / 10.0)
                .collect::<Vec<_>>(),
        ),
        rank: 2,
        scale: 0.5,
    };
    let records = [record(1), record(2)];
    let terms = ScaledWeights {
        feed: SwigluWeights {
            gate: Some((&records[0], AddAt::Rounded)),
            up: Some((&records[1], AddAt::Rounded)),
            down: None,
        },
        gate: None,
    };
    let x = Buffer::from_bytes(bf16s(&vec![0.25; 3 * HIDDEN]));
    let run = |keep: &mut Keep<Backend>| {
        let sentinel = bf16s(&vec![3.5; 3 * HIDDEN]);
        let mut out = Buffer::from_bytes(sentinel.clone());
        let queue = backend.new_queue().unwrap();
        let mut batch = queue.batch();
        let encoded = <Scaled<Gated> as Feed<Backend, Dense>>::encode::<Stacked<LowRank>>(
            &backend,
            &mut batch,
            &params,
            &weights,
            &terms,
            &RecordArithmetic::default(),
            &x,
            (&mut out, Some(keep)),
        );
        queue.commit(batch).wait_host().unwrap();
        if encoded.is_err() {
            assert_eq!(out.to_bytes(), sentinel, "a refused feed wrote its output");
        }
        encoded
    };
    let names = ["feed.gate".to_owned(), "feed.up".to_owned()];
    let mut keep = Keep::wanting(names.clone());
    keep.put("feed.gate", Buffer::from_f32s(&[7.0])).unwrap();
    assert_matches!(run(&mut keep), Err(Error::InvalidConfig(_)));
    assert_eq!(keep.get("feed.gate").unwrap().to_f32s(), [7.0]);
    assert!(keep.get("feed.up").is_none());
    let mut keep = Keep::wanting(names);
    run(&mut keep).unwrap();
    assert!(keep.get("feed.gate").is_some() && keep.get("feed.up").is_some());
}
