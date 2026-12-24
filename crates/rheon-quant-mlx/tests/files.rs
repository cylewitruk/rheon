//! The format made from a checkpoint's files, and held against its tensors: what each says, what follows from a matrix's shapes, and
//! what nothing tells.

use rheon_testing::cause;
use std::{assert_matches, collections::BTreeMap, num::ParseIntError};

use rheon_core::{
    DType, Dense, Described, Error, Files, FromFiles as _, HostMatrix as _, Layout as _, Numbers,
    QuantFormat as _, TensorDesc, TensorFile, escaped, quant::QuantError,
};
use rheon_quant_mlx::{
    Affine, AffineLayout, AffineParams, MetadataError, ParamsError, palette::Palette,
};
use serde_json::{Value, json};

fn params(bits: u8, group: usize) -> AffineParams {
    AffineParams::new(bits, group).unwrap()
}

/// What files of `config` and `metadata` say, with `said` by the call; or why they don't.
fn made(
    config: Value,
    metadata: &[BTreeMap<String, String>],
    said: Option<&Affine>,
) -> Result<Affine, Error> {
    let files = Files {
        config,
        metadata: metadata.iter().collect(),
    };
    Affine::from_files(&files, said)
}

fn numbers(bits: &str, group: &str) -> Numbers {
    Numbers::from([
        ("bits".into(), bits.into()),
        ("group_size".into(), group.into()),
    ])
}

/// Adds tensor `name` of `shape`, of zeros.
fn put(file: &mut TensorFile, name: &str, dtype: DType, shape: &[usize]) {
    let desc = TensorDesc::new(dtype, shape);
    let bytes = vec![0; desc.byte_len()];
    file.insert(name.into(), desc, bytes).unwrap();
}

/// A file of a 2 × 128 matrix `m` of `bits` in groups of `group`, and of the same paletted, `p`.
fn file(bits: usize, group: usize) -> TensorFile {
    let mut file = TensorFile::default();
    let (words, groups) = (TensorDesc::new(DType::U32, [2, 4 * bits]), 2 * 128 / group);
    for name in ["m.weight", "p.weight"] {
        put(&mut file, name, words.dtype, &words.shape);
    }
    for part in ["m.scales", "m.biases"] {
        put(&mut file, part, DType::F16, &[2, 128 / group]);
    }
    let palette = Palette::palette_desc(DType::BF16, 1);
    let indices = Palette::indices_desc(groups, 1, words.byte_len(), palette.byte_len()).unwrap();
    put(&mut file, "p.palette", palette.dtype, &palette.shape);
    put(&mut file, "p.indices", indices.dtype, &indices.shape);
    file
}

#[test]
fn every_source_that_says_numbers_must_say_the_same() {
    let block = json!({"bits": 4, "group_size": 64});
    let four = Affine::from(params(4, 64));
    let told = [numbers("4", "64")];
    for (config, metadata, said) in [
        (json!({"quantization": block}), &[][..], None),
        (json!({"quantization_config": block}), &[], None),
        (
            json!({"quantization": block, "quantization_config": block}),
            &told,
            Some(&four),
        ),
        (Value::Null, &told, None),
        (json!({"quantization": null}), &[], Some(&four)),
    ] {
        assert_eq!(made(config, metadata, said).unwrap(), four);
    }
    assert_eq!(made(Value::Null, &[], None).unwrap(), Affine::default());
    // Two that differ are named, with what each says.
    let error = made(json!({"quantization": block}), &[numbers("8", "32")], None).unwrap_err();
    assert_matches!(
        cause::<MetadataError>(&error),
        MetadataError::Conflict { previous: Some(a), incoming: Some(b), sources, from, .. }
            if *a == params(4, 64) && *b == params(8, 32)
                && sources == &["config.json's quantization"] && from == "the files' metadata"
    );

    // So are entries for one matrix.
    let one = json!({"bits": 4, "group_size": 64, "m": false});
    let other = json!({"bits": 4, "group_size": 64, "m": {"bits": 8, "group_size": 32}});
    let config = json!({"quantization": one, "quantization_config": other});
    let error = made(config, &[], None).unwrap_err();
    assert_matches!(
        cause::<MetadataError>(&error),
        MetadataError::Conflict { matrix: Some(name), previous: None, incoming: Some(b), .. }
            if name == "m" && *b == params(8, 32)
    );

    let malformed = made(Value::Null, &[numbers("four", "64")], None).unwrap_err();
    assert_matches!(
        cause::<MetadataError>(&malformed),
        MetadataError::Number { name: "bits", .. }
    );
    cause::<ParseIntError>(&malformed);

    let unsupported = made(Value::Null, &[numbers("4", "48")], None).unwrap_err();
    assert_matches!(
        cause::<MetadataError>(&unsupported),
        MetadataError::Unsupported { from, bits: 4, group: 48, source: ParamsError::Group { group_size: 48 } } if from == "the files' metadata"
    );

    let partial = Numbers::from([("bits".into(), "4".into())]);
    let missing = made(Value::Null, &[partial], None).unwrap_err();
    assert_matches!(
        cause::<MetadataError>(&missing),
        MetadataError::MissingNumbers { group: None, .. }
    );
}

#[test]
fn what_nothing_says_follows_from_a_matrixs_shapes_and_columns() {
    let unsaid = Affine::default();
    let widths = [(3, 64), (3, 128), (5, 32), (6, 32), (6, 128)];
    for (bits, group) in [(4, 64), (8, 32), (2, 128), (1, 32), (8, 128)]
        .into_iter()
        .chain(widths)
    {
        let file = file(usize::from(bits), group);
        let read = unsaid.matrix(&file, "m", Some(128)).unwrap();
        assert_eq!(read.layout().params(), Some(params(bits, group)));
        assert_eq!(read.shape(), [2, 128]);
        // Rows are read in `f32`, as `f16` scales give.
        assert_eq!(Affine::row_type(&read.layout()), DType::F32);
    }
    // Without its columns, 4 bits in groups of 64 may be 8 in groups of 32; one way alone is that way.
    let error = unsaid.matrix(&file(4, 64), "m", None).unwrap_err();
    assert_matches!(
        cause::<MetadataError>(&error),
        MetadataError::Ambiguous { name, per_group: 256, cols: None } if name == "m"
    );
    // So may 3 bits in groups of 64 be 6 in groups of 32, and 3 in groups of 128 be 6 in groups of 64.
    for ((bits, group), (other, its)) in [((3_u8, 64), (6, 32)), ((3, 128), (6, 64))] {
        let error = unsaid
            .matrix(&file(usize::from(bits), group), "m", None)
            .unwrap_err();
        assert_matches!(
            cause::<MetadataError>(&error),
            MetadataError::Ambiguous { per_group, .. } if *per_group == 3 * group
        );
        for (bits, group) in [(bits, group), (other, its)] {
            let file = file(usize::from(bits), group);
            let read = unsaid.matrix(&file, "m", Some(128)).unwrap();
            assert_eq!(read.layout().params(), Some(params(bits, group)));
        }
    }
    let widest = file(8, 128);
    let read = unsaid.matrix(&widest, "m", None).unwrap();
    assert_eq!(read.layout().params(), Some(params(8, 128)));
    // Other columns than it has fit nothing.
    assert!(unsaid.matrix(&file(4, 64), "m", Some(96)).is_err());
}

#[test]
fn a_paletted_matrixs_numbers_must_be_said() {
    let file = file(4, 64);
    let error = Affine::default().matrix(&file, "p", Some(128)).unwrap_err();
    assert_matches!(cause::<MetadataError>(&error), MetadataError::Palette {name} if name == "p");
    // By the files or the call, or by a rank that describes it.
    let said = Affine::from(params(4, 64));
    let read = said.matrix(&file, "p", Some(128)).unwrap().layout();
    assert_eq!(read.numbers(), numbers("4", "64"));
    let descs = (file.tensors.iter()).map(|(name, (desc, _))| (name.clone(), desc.clone()));
    let described = Described::new(descs).with_numbers([("p".into(), read.numbers())]);
    let got = Affine::default()
        .matrix(&described, "p", Some(128))
        .unwrap();
    assert_eq!(got.layout(), read);
}

#[test]
fn a_matrix_is_held_as_its_tensors_say() {
    let mut file = file(4, 64);
    put(&mut file, "plain.weight", DType::BF16, &[2, 4]);
    put(&mut file, "bare.weight", DType::U32, &[2, 4]);
    put(&mut file, "both.weight", DType::BF16, &[2, 4]);
    put(&mut file, "both.scales", DType::BF16, &[2, 1]);
    for (part, desc) in [
        "fractions",
        "codes",
        "blocks",
        "starts",
        "escapes",
        "exponents",
    ]
    .into_iter()
    .zip(escaped::parts(2, 128, 0).unwrap())
    {
        put(
            &mut file,
            &format!("escaped.{part}"),
            desc.dtype,
            &desc.shape,
        );
    }
    for (name, affine, dense) in [
        ("m", Some(true), None),
        ("p", Some(true), None),
        ("plain", Some(false), Some(false)),
        ("escaped", Some(false), Some(false)),
        ("bare", None, None),
        ("both", None, Some(false)),
        ("none", None, None),
    ] {
        assert_eq!(Affine::held(&file, name), affine, "{name}");
        assert_eq!(Dense::held(&file, name), dense, "{name}");
    }
    // An escaped matrix's rows are `bf16`.
    let read = Affine::default()
        .matrix(&file, "escaped", Some(128))
        .unwrap();
    assert_eq!(Affine::row_type(&read.layout()), DType::BF16);
}

#[test]
fn a_matrix_is_stored_as_the_files_say_or_both_sides_are_named() {
    let file = file(4, 64);
    let agrees = |block: Value, name: &str| {
        let format: Affine = serde_json::from_value(block).unwrap();
        format.agrees(&file, name, None)
    };
    let block = |bits, group| json!({"bits": bits, "group_size": group});
    agrees(block(4, 64), "m").unwrap();
    let error = agrees(block(4, 32), "m").unwrap_err();
    assert_matches!(
        cause::<MetadataError>(&error),
        MetadataError::Group { name, got: 256, said, of_said: 128 } if name == "m" && *said == params(4, 32)
    );
    // Its own entry counts, not the default's.
    let mut own = block(4, 32);
    own["m"] = block(4, 64);
    agrees(own, "m").unwrap();
    // A palette's padded indices don't tell.
    agrees(block(4, 32), "p").unwrap();
    // Nothing said, nothing contradicted.
    Affine::default().agrees(&file, "m", None).unwrap();
}

#[test]
fn a_matrixs_columns_tell_its_numbers_and_their_product_alone_does_not() {
    let (wide, narrow) = (file(4, 64), file(8, 32));
    let says = |bits, group| Affine::from(params(bits, group));
    for (stored, file, said) in [
        (params(4, 64), &wide, (8, 32)),
        (params(8, 32), &narrow, (4, 64)),
    ] {
        let said = says(said.0, said.1);
        // As many bits a group: without the columns, nothing tells.
        said.agrees(file, "m", None).unwrap();
        for error in [
            said.agrees(file, "m", Some(128)).unwrap_err(),
            said.matrix(file, "m", Some(128)).unwrap_err(),
        ] {
            assert_matches!(
                cause::<MetadataError>(&error),
                MetadataError::Parameters { name, stored: actual, said: declared }
                    if name == "m" && *actual == stored && Some(*declared) == said.default
            );
        }
    }
    // A paletted one's words tell its bits.
    let error = says(8, 32).matrix(&wide, "p", Some(128)).unwrap_err();
    assert_matches!(
        cause::<MetadataError>(&error),
        MetadataError::Width {name, bits: 4, said} if name == "p" && *said == params(8, 32)
    );
    says(4, 32).agrees(&wide, "p", Some(128)).unwrap();
}

#[test]
fn a_matrix_without_all_its_parts_is_refused() {
    let escapes = |file: &mut TensorFile| {
        for part in ["fractions", "codes"] {
            put(file, &format!("e.{part}"), DType::U8, &[2]);
        }
    };
    for (name, part) in [("m", "biases"), ("p", "indices"), ("e", "blocks")] {
        let mut lacking = file(4, 64);
        escapes(&mut lacking);
        lacking.tensors.remove(&format!("{name}.{part}"));
        assert!(Affine::held(&lacking, name).is_some());
        let error = Affine::from(params(4, 64))
            .agrees(&lacking, name, None)
            .unwrap_err();
        assert_matches!(
            cause::<QuantError>(&error),
            QuantError::MissingPart { name: matrix, part: missing, .. }
                if matrix == name && missing == part
        );
    }
}

#[test]
fn what_another_source_knows_of_a_matrix_must_be_as_this_says() {
    let of = |numbers: Numbers| {
        let descs = (file(4, 64).tensors.into_iter()).map(|(name, (desc, _))| (name, desc));
        Described::new(descs).with_numbers([("m".into(), numbers)])
    };
    let (same, other) = (of(numbers("4", "64")), of(numbers("8", "32")));
    let default: Affine = params(4, 64).into();
    let mut own = Affine::default();
    own.overrides.insert("m".into(), Some(params(4, 64)));
    let mut plain = Affine::default();
    plain.overrides.insert("m".into(), None);
    for says in [&default, &own] {
        says.agrees(&same, "m", None).unwrap();
        let error = says.agrees(&other, "m", None).unwrap_err();
        assert_matches!(
            cause::<MetadataError>(&error),
            MetadataError::Parameters { stored, said, .. }
                if *stored == params(8, 32) && *said == params(4, 64)
        );
    }
    let error = plain.agrees(&same, "m", None).unwrap_err();
    assert_matches!(
        cause::<MetadataError>(&error),
        MetadataError::Quantized { stored: Some(actual), .. } if *actual == params(4, 64)
    );
}

/// What a copy of matrices says of them reads back as they were.
#[test]
fn metadata_says_what_the_matrices_have() {
    let quantized = |params| AffineLayout::Quantized {
        params,
        scales: DType::BF16,
    };
    let (four, eight) = (quantized(params(4, 64)), quantized(params(8, 32)));
    let plain = AffineLayout::Dense(rheon_core::DenseLayout::Plain(DType::BF16));
    let alike = Affine::metadata([("a", &four), ("b", &plain), ("c", &four)]);
    assert_eq!(alike, numbers("4", "64"));
    assert_eq!(
        made(Value::Null, &[alike], None).unwrap(),
        params(4, 64).into()
    );
    let mixed = Affine::metadata([("a", &four), ("b", &eight), ("c", &four)]);
    let read = made(Value::Null, &[mixed], None).unwrap();
    assert_eq!(read.default, Some(params(4, 64)));
    assert_eq!(
        read.overrides,
        [("b".to_owned(), Some(params(8, 32)))].into()
    );
    assert!(Affine::metadata([("b", &plain)]).is_empty());
    assert!(Dense::metadata([]).is_empty());
}

/// Beside files that say something, a copy says of its matrices what they don't, and nothing of others.
#[test]
fn a_copy_beside_a_models_files_says_what_they_do_not() {
    let quantized = |params| AffineLayout::Quantized {
        params,
        scales: DType::BF16,
    };
    let palette = |params| AffineLayout::Paletted {
        params,
        scales: DType::BF16,
        width: 3,
    };
    let (four, eight) = (params(4, 64), params(8, 32));
    let all = [
        ("a", quantized(four)),
        ("b", palette(four)),
        ("c", palette(eight)),
        (
            "d",
            AffineLayout::Dense(rheon_core::DenseLayout::Plain(DType::BF16)),
        ),
    ];
    let none = TensorFile::default();
    let unsaid =
        |says: &Affine| says.unsaid(&none, all.iter().map(|(name, layout)| (*name, layout)));
    // Files that say nothing: of those with palettes alone, whose tensors don't tell; and no default.
    let read = made(Value::Null, &[unsaid(&Affine::default())], None).unwrap();
    assert_eq!(read.default, None);
    let entries = [("b", four), ("c", eight)];
    let entries = entries.map(|(name, params)| (name.to_owned(), Some(params)));
    assert_eq!(read.overrides, entries.into());
    // Files with a default: of those that have others; and of none if they have an entry of their own.
    let mut says = Affine::from(four);
    let read = made(Value::Null, &[unsaid(&says)], None).unwrap();
    assert_eq!(read.overrides, [("c".to_owned(), Some(eight))].into());
    says.overrides.insert("c".into(), Some(eight));
    assert!(unsaid(&says).is_empty());
    assert!(Dense.unsaid(&none, []).is_empty());
}
