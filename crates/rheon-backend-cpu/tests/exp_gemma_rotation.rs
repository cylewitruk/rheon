//! Experiment: Gemma 4's "proportional" rotation through attention's rotations, against a numpy reference of transformers' formula.
//! The reference is read from `$EXP_GEMMA_REF` (made by the experiment's `gemma_rope_ref.py`).

mod common;

use std::sync::Arc;

use common::run;
use rheon_backend_cpu::{Backend, Buffer};
use rheon_core::DType;
use rheon_layers::attn::{Channels, Frequencies, Pairs, RotateParams, Scaling, Span};
use rheon_mixers::{PartialRotary, Rotary, Rotation};
use serde_json::Value;

struct Case {
    head_dim: usize,
    heads: usize,
    theta: f64,
    factor: f64,
    positions: Vec<usize>,
    x: Vec<f32>,
    inv_freq: Vec<f32>,
    ref32: Vec<f32>,
    ref64: Vec<f64>,
}

fn cases() -> Vec<Case> {
    let path = std::env::var("EXP_GEMMA_REF").expect("EXP_GEMMA_REF names the reference's JSON");
    let all: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let floats = |v: &Value| -> Vec<f64> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|f| f.as_f64().unwrap())
            .collect()
    };
    let f32s = |v: &Value| -> Vec<f32> { floats(v).into_iter().map(|f| f as f32).collect() };
    all.as_array()
        .unwrap()
        .iter()
        .map(|c| Case {
            head_dim: c["head_dim"].as_u64().unwrap() as usize,
            heads: c["heads"].as_u64().unwrap() as usize,
            theta: c["theta"].as_f64().unwrap(),
            factor: c["factor"].as_f64().unwrap(),
            positions: floats(&c["positions"])
                .into_iter()
                .map(|p| p as usize)
                .collect(),
            x: f32s(&c["x"]),
            inv_freq: f32s(&c["inv_freq"]),
            ref32: f32s(&c["ref32"]),
            ref64: floats(&c["ref64"]),
        })
        .collect()
}

/// Sizes as attention's `rotate_params` makes them: first channels, paired by halves, `R::rotated` of them.
fn sizes<R: Rotation<Backend>>(case: &Case, rotation: &R::Params) -> RotateParams {
    RotateParams {
        dtype: DType::F32,
        heads: case.heads,
        dim: case.head_dim,
        rotated: R::rotated(rotation, case.head_dim),
        stride: 1,
        channels: Channels::First,
        pairs: Pairs::Halves,
    }
}

fn turned<R: Rotation<Backend, Weights = Arc<Buffer>>>(
    case: &Case,
    rotation: &R::Params,
    table: &[f32],
) -> Vec<f32> {
    let sizes = sizes::<R>(case, rotation);
    let table = Arc::new(Buffer::from_f32s(table));
    let spans: Vec<Span> = case
        .positions
        .iter()
        .map(|&start| Span { start, rows: 1 })
        .collect();
    let x = Buffer::from_f32s(&case.x);
    let out = run(|b, batch| R::rotate(b, batch, &sizes, rotation, &table, &spans, x));
    out.to_f32s()
}

/// Largest difference of `ours` from `exact`, and whether every value is within `(place · 3e-7 + 3e-6) · 4` (the bound
/// `rotations_are_the_authors` uses for `f32`).
fn compare(case: &Case, ours: &[f32], exact: &[f64]) -> (f64, bool) {
    let width = case.heads * case.head_dim;
    let mut worst = 0.0_f64;
    let mut within = true;
    for (row, &place) in case.positions.iter().enumerate() {
        let bound = (place as f64 * 3e-7 + 3e-6) * 4.0;
        for (a, b) in ours[row * width..][..width]
            .iter()
            .zip(&exact[row * width..])
        {
            let d = (f64::from(*a) - b).abs();
            worst = worst.max(d);
            within &= d < bound;
        }
    }
    (worst, within)
}

#[test]
fn proportional_rotation_is_full_width_rotary_with_a_zero_padded_table() {
    for case in cases() {
        let half = case.head_dim / 2;
        let angles = (case.factor * case.head_dim as f64 / 2.0) as usize;

        // rheon's own table over the full head, its pairs past the rotated quarter set to zero.
        let mut ours_table = Frequencies {
            dim: case.head_dim,
            theta: case.theta,
            scaling: Scaling::None,
        }
        .table();
        ours_table[angles..].fill(0.0);
        let table_diff = ours_table
            .iter()
            .zip(&case.inv_freq)
            .map(|(a, b)| ((a - b) / b.max(f32::MIN_POSITIVE)).abs())
            .fold(0.0_f32, f32::max);

        let full_ref_table = turned::<Rotary>(&case, &(), &case.inv_freq);
        let full_own_table = turned::<Rotary>(&case, &(), &ours_table);
        let ref32: Vec<f64> = case.ref32.iter().map(|&v| f64::from(v)).collect();

        // PartialRotary of the quarter: its pairs are (i, i + quarter/2), with the reference's first frequencies, or a table whose
        // exponents are over the quarter (as a partial rotation's are elsewhere).
        let quarter = 2 * angles;
        let partial_ref_table = turned::<PartialRotary>(&case, &quarter, &case.inv_freq[..angles]);
        let quarter_table = Frequencies {
            dim: quarter,
            theta: case.theta,
            scaling: Scaling::None,
        }
        .table();
        let partial_quarter_table = turned::<PartialRotary>(&case, &quarter, &quarter_table);

        println!(
            "head {} (pairs i, i+{half}; {angles} turn): own table vs reference max rel diff {table_diff:e}",
            case.head_dim
        );
        for (name, out) in [
            ("Rotary, reference table", &full_ref_table),
            ("Rotary, rheon table zero-padded", &full_own_table),
            (
                "PartialRotary(quarter), reference's first freqs",
                &partial_ref_table,
            ),
            (
                "PartialRotary(quarter), table over the quarter",
                &partial_quarter_table,
            ),
        ] {
            let (vs64, ok64) = compare(&case, out, &case.ref64);
            let (vs32, ok32) = compare(&case, out, &ref32);
            println!(
                "  {name}: max |diff| vs f64 ref {vs64:e} (within {ok64}), vs f32 ref {vs32:e} (within {ok32})"
            );
        }

        assert!(compare(&case, &full_ref_table, &case.ref64).1);
        assert!(compare(&case, &full_own_table, &case.ref64).1);
        assert!(!compare(&case, &partial_ref_table, &case.ref64).1);
        assert!(!compare(&case, &partial_quarter_table, &case.ref64).1);
    }
}
