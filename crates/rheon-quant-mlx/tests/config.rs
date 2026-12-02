//! A config's quantization block.

use rheon_quant_mlx::{Affine, AffineParams};

fn read(block: &str) -> Result<Affine, String> {
    serde_json::from_str(block).map_err(|e| e.to_string())
}

fn params(bits: u8, group: usize) -> AffineParams {
    AffineParams::new(bits, group).unwrap()
}

#[test]
fn a_default_and_entries_for_single_matrices() {
    let block = r#"{
        "bits": 4, "group_size": 64, "mode": "affine",
        "a.b": {"bits": 8, "group_size": 32}, "c": false, "d": true
    }"#;
    let format = read(block).unwrap();
    assert_eq!(format.default, Some(params(4, 64)));
    let overrides: Vec<_> = format.overrides.into_iter().collect();
    assert_eq!(
        overrides,
        [("a.b".into(), Some(params(8, 32))), ("c".into(), None)]
    );
}

#[test]
fn what_the_format_cannot_read_is_named() {
    for (block, name) in [
        (r#"{"bits": 4}"#, "group_size"),
        (r#"{"bits": 5, "group_size": 64}"#, "the default"),
        (r#"{"bits": 4, "group_size": 48}"#, "the default"),
        (r#"{"bits": 4, "group_size": 64, "mode": "nf4"}"#, "nf4"),
        (
            r#"{"bits": 4, "group_size": 64, "x.y": {"bits": 3, "group_size": 64}}"#,
            "x.y",
        ),
        (
            r#"{"bits": 4, "group_size": 64, "x.y": {"bits": 4, "group_size": 64, "mode": "mxfp4"}}"#,
            "x.y",
        ),
        (r#"{"bits": 4, "group_size": 64, "x.y": 7}"#, "x.y"),
    ] {
        let error = read(block).unwrap_err();
        assert!(error.contains(name), "{block}: {error}");
    }
}
