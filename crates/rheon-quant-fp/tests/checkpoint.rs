//! A checkpoint in DeepSeek-V4.1's stored form, and the roundings in blocks that its public code makes (`fixtures/generate.py`).

use std::{assert_matches, path::Path};

use half::bf16;
use rheon_core::{
    BlockEncoding, Error, HostMatrix as _, Minifloat, QuantFormat as _, ScaleRule,
    TensorSource as _,
};
use rheon_quant_fp::{BlockFloat, BlockLayout, BlockTensors, INPUT_FLOOR};
use rheon_weights_safetensors::Safetensors;

fn fixture() -> Safetensors<Vec<u8>> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    Safetensors::read(&dir.join("tests/fixtures/block_floats.safetensors")).unwrap()
}

/// The format as the fixture's settings name it.
fn format(file: &Safetensors<Vec<u8>>) -> BlockFloat {
    serde_json::from_str(&file.metadata()["quantization_config"]).unwrap()
}

fn floats(file: &Safetensors<Vec<u8>>, name: &str) -> Vec<f32> {
    file.require(name).unwrap().to_f32s().unwrap()
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

const MATRICES: [&str; 4] = [
    "layers.0.attn.wq_a",
    "layers.0.ffn.experts.0.w1",
    "layers.0.ffn.experts.0.w2",
    "layers.2.ffn.experts.2.w3",
];

#[test]
fn the_settings_say_how_inputs_round() {
    let format = format(&fixture());
    let inputs = BlockEncoding::new(
        Minifloat::E4M3,
        32,
        Minifloat::E8M0,
        INPUT_FLOOR,
        ScaleRule::PowerUp,
    );
    assert_eq!(
        format,
        BlockFloat {
            block: [32, 32],
            inputs: Some(inputs.unwrap()),
        }
    );
    for refused in [
        r#"{"quant_method":"fp8","activation_scheme":"static","weight_block_size":[32,32],"scale_fmt":"ue8m0"}"#,
        r#"{"quant_method":"fp8","activation_scheme":"dynamic","weight_block_size":[128,128]}"#,
        r#"{"quant_method":"mxfp4","activation_scheme":"dynamic","weight_block_size":[32,32],"scale_fmt":"ue8m0"}"#,
        r#"{"quant_method":"fp8","fmt":"e5m2","activation_scheme":"dynamic","weight_block_size":[32,32],"scale_fmt":"ue8m0"}"#,
    ] {
        assert!(
            serde_json::from_str::<BlockFloat>(refused).is_err(),
            "{refused}"
        );
    }
}

#[test]
fn matrices_read_as_they_are_stored() {
    let file = fixture();
    let format = format(&file);
    for name in MATRICES.iter().take(3) {
        let matrix = format.matrix(&file, name).unwrap();
        let want = floats(&file, &format!("decoded.{name}"));
        // The authors' table of E2M1 values has +0 for code 8, -0; zeros match either way.
        let zeros = |values: &[f32]| -> Vec<u32> {
            values
                .iter()
                .map(|v| if *v == 0.0 { 0 } else { v.to_bits() })
                .collect()
        };
        let got = matrix.values().unwrap();
        assert_eq!(zeros(&got), zeros(&want), "{name}");
        assert!(
            got.iter().any(|v| v.to_bits() == (-0.0_f32).to_bits()),
            "{name} has -0"
        );
        let expected = if name.contains("experts") {
            BlockLayout::Fp4 {
                block: 32,
                inputs: format.inputs,
            }
        } else {
            BlockLayout::Fp8 {
                block: [32, 32],
                offset: 0,
                inputs: format.inputs,
            }
        };
        assert_eq!(matrix.layout(), expected, "{name}");
        assert_eq!(matrix.inputs(), format.inputs);
    }
    assert_matches!(
        format.matrix(&file, "head").unwrap().layout(),
        BlockLayout::Dense(_)
    );
    assert!(format.matrix(&file, "layers.0.missing").is_err());
}

#[test]
fn rows_of_a_matrix_are_the_matrix_of_those_rows() {
    let file = fixture();
    let format = format(&file);
    for name in ["layers.0.attn.wq_a", "layers.0.ffn.experts.0.w1"] {
        let matrix = format.matrix(&file, name).unwrap();
        let [rows, cols] = matrix.shape();
        let all = matrix.values().unwrap();
        // Inside a block, across blocks and to the last row, which isn't a whole block.
        for range in [3..7, 30..rows.min(34), 31..rows, 0..rows, 5..5] {
            let part = matrix.rows(range.clone()).unwrap();
            assert_eq!(part.shape(), [range.len(), cols]);
            let want = &all[range.start * cols..range.end * cols];
            assert_eq!(
                bits(&part.values().unwrap()),
                bits(want),
                "{name} {range:?}"
            );
            // Its layout and parts are the same matrix.
            let rebuilt = BlockTensors::new(part.layout(), part.shape(), part.parts()).unwrap();
            assert_eq!(
                bits(&rebuilt.values().unwrap()),
                bits(want),
                "{name} {range:?}"
            );
            // And rows of those rows.
            if range.len() > 2 {
                let inner = part.rows(1..range.len() - 1).unwrap();
                assert_eq!(
                    bits(&inner.values().unwrap()),
                    bits(&want[cols..want.len() - cols])
                );
            }
        }
        assert_matches!(matrix.rows(0..rows + 1), Err(Error::Shape(_)));
    }
}

/// The model's three roundings in blocks.
fn encodings() -> [(&'static str, BlockEncoding); 3] {
    let new = |element, block, scale, floor, rule| {
        BlockEncoding::new(element, block, scale, floor, rule).unwrap()
    };
    [
        (
            "fp8",
            new(
                Minifloat::E4M3,
                32,
                Minifloat::E8M0,
                1e-4,
                ScaleRule::PowerUp,
            ),
        ),
        (
            "fp4",
            new(
                Minifloat::E2M1,
                32,
                Minifloat::E8M0,
                6.0 * 2_f32.powi(-126),
                ScaleRule::PowerUp,
            ),
        ),
        (
            "kv",
            new(
                Minifloat::E2M1,
                16,
                Minifloat::E4M3,
                6.0 * 2_f32.powi(-9),
                ScaleRule::Nearest,
            ),
        ),
    ]
}

#[test]
fn rows_round_as_the_reference_rounds_them() {
    let file = fixture();
    let x = floats(&file, "round.x");
    for (case, encoding) in encodings() {
        let want = floats(&file, &format!("round.{case}.decoded"));
        let mut got = x.clone();
        encoding.round(&mut got).unwrap();
        let got: Vec<f32> = got.iter().map(|&v| bf16::from_f32(v).to_f32()).collect();
        for (at, (g, w)) in got.iter().zip(&want).enumerate() {
            let same = g.to_bits() == w.to_bits() || (g.is_nan() && w.is_nan());
            assert!(same, "{case}: value {at} of {} is {g}, not {w}", x[at]);
        }
    }
}

#[test]
fn rows_pack_as_the_reference_packs_them() {
    let file = fixture();
    let x = floats(&file, "round.x");
    for (case, encoding) in encodings() {
        let values = file.require(&format!("round.{case}.values")).unwrap();
        let scales = file.require(&format!("round.{case}.scales")).unwrap();
        let (value_bytes, scale_bytes) = encoding.packed(64).unwrap();
        let rows = (values.bytes().chunks_exact(value_bytes))
            .zip(scales.bytes().chunks_exact(scale_bytes));
        for ((row, (want_values, want_scales)), x) in rows.enumerate().zip(x.as_chunks::<64>().0) {
            let (mut got_values, mut got_scales) = (vec![0; value_bytes], vec![0; scale_bytes]);
            encoding.pack(x, &mut got_values, &mut got_scales).unwrap();
            assert_eq!(
                (&got_values[..], &got_scales[..]),
                (want_values, want_scales),
                "{case} row {row}"
            );
        }
    }
}

/// Tensors in memory.
struct Tensors(Vec<(String, rheon_core::TensorDesc, Vec<u8>)>);

impl rheon_core::TensorSource for Tensors {
    fn tensor(&self, name: &str) -> Option<rheon_core::TensorView<'_>> {
        let (_, desc, bytes) = self.0.iter().find(|(n, ..)| n == name)?;
        rheon_core::TensorView::new(desc.clone(), bytes).ok()
    }
}

/// An escaped matrix is the dense format's, not this one's: it is refused when it's read.
#[test]
fn escaped_matrices_are_refused() {
    use rheon_core::{DType, Dense, DenseLayout, Layout as _, escape};
    let bytes: Vec<u8> = (0..128_u16)
        .flat_map(|i| bf16::from_f32(f32::from(i)).to_le_bytes())
        .collect();
    let view =
        rheon_core::TensorView::new(rheon_core::TensorDesc::new(DType::BF16, [1, 128]), &bytes)
            .unwrap();
    let (layout, parts) = escape(&DenseLayout::Plain(DType::BF16), [1, 128], &[view])
        .unwrap()
        .unwrap();
    let names = Dense::part_names(&layout, "m");
    let descs = layout.parts(1, 128).unwrap();
    let tensors = Tensors(
        names
            .into_iter()
            .zip(descs)
            .zip(parts)
            .map(|((n, d), b)| (n, d, b))
            .collect(),
    );
    assert!(Dense.matrix(&tensors, "m").is_ok());
    assert_matches!(
        format(&fixture()).matrix(&tensors, "m"),
        Err(Error::Unsupported(_))
    );
    // Nor is its layout one of this format's.
    let views: Vec<_> = (tensors.0.iter())
        .map(|(_, d, b)| rheon_core::TensorView::new(d.clone(), b).unwrap())
        .collect();
    assert_matches!(
        BlockTensors::new(BlockLayout::Dense(layout), [1, 128], &views),
        Err(Error::Unsupported(_))
    );
}
