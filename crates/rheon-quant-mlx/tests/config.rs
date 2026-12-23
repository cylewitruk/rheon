//! A config's quantization block.

use std::assert_matches;

use rheon_quant_mlx::{Affine, AffineParams, ConfigError, ParamsError};
use serde_json::{Value, json};

fn params(bits: u8, group: usize) -> AffineParams {
    AffineParams::new(bits, group).unwrap()
}

#[test]
fn a_default_and_entries_for_single_matrices() {
    let block = r#"{
        "bits": 4, "group_size": 64, "mode": "affine",
        "a.b": {"bits": 8, "group_size": 32}, "c": false, "d": true
    }"#;
    let format: Affine = serde_json::from_str(block).unwrap();
    assert_eq!(format.default, Some(params(4, 64)));
    let overrides: Vec<_> = format.overrides.into_iter().collect();
    assert_eq!(
        overrides,
        [("a.b".into(), Some(params(8, 32))), ("c".into(), None)]
    );
}

#[test]
fn what_the_format_cannot_read_is_named() {
    let refused = |value: Value| Affine::try_from(&value).unwrap_err();
    assert_matches!(
        refused(json!({"bits": 4})),
        ConfigError::Missing {
            bits: Some(4),
            group: None
        }
    );

    let bad_bits = json!({"bits": 7, "group_size": 64});
    for (block, expected) in [
        (bad_bits.clone(), None),
        (json!({"x.y": bad_bits}), Some("x.y")),
    ] {
        assert_matches!(
            refused(block),
            ConfigError::Unsupported { matrix, source: ParamsError::Bits { bits: 7 }, .. }
                if matrix.as_deref() == expected
        );
    }
    assert_matches!(
        refused(json!({"bits":4, "group_size":48})),
        ConfigError::Unsupported {
            source: ParamsError::Group { group_size: 48 },
            ..
        }
    );

    let mode = refused(json!({"bits": 4, "group_size":64, "mode":"nf4"}));
    assert_matches!(mode, ConfigError::Mode {mode, ..} if mode == "nf4");
    let named = refused(json!({"x.y": {"bits":4, "group_size":64, "mode":"mxfp4"}}));
    assert_matches!(named, ConfigError::Mode {matrix: Some(name), mode} if name == "x.y" && mode == "mxfp4");
    let unknown = refused(json!({"bits":4, "group_size":64, "x.y":7}));
    assert_matches!(unknown, ConfigError::Entry {name} if name == "x.y");
}
