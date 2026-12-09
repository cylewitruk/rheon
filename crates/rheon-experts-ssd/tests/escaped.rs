//! Contiguous copies whose experts' unquantized `bf16` matrices are escaped: written, opened, verified and copied again, beside
//! quantized matrices kept or paletted.

#![cfg(unix)]

mod common;

use std::{
    assert_matches,
    collections::BTreeMap,
    fs::{self, File, OpenOptions},
    os::unix::fs::FileExt as _,
    path::{Path, PathBuf},
    sync::Arc,
};

use common::{TempDir, key};
use rheon_core::{
    Activations, DType, DenseLayout, Described, Expert, ExpertCatalog, HostMatrix as _,
    QuantFormat as _, Result, Set, TensorDesc, TensorSource as _, TensorView, encode_record,
    escaped,
};
use rheon_experts::{Reader as _, Stacks};
use rheon_experts_ssd::{
    Disks, Safetensors,
    contiguous::{self, Writing},
};
use rheon_quant_mlx::{Affine, AffineEncoding, AffineLayout, AffineParams, Paletting};
use rheon_weights_safetensors::{Checkpoint, Places, write};

/// An unquantized `bf16` matrix of 64 rows, whole 16 KiB blocks, and a quantized one of two, 128 inputs each.
struct Pair;

impl Expert for Pair {
    type Params = ();

    fn shapes((): &()) -> Vec<[usize; 2]> {
        vec![[64, 128], [2, 128]]
    }

    fn activations((): &()) -> Activations {
        Activations {
            dtype: DType::BF16,
            width: 128,
        }
    }
}

type Experts = Set<Pair, Affine, ()>;

const GROUP: usize = 32;

/// Matrices called `*b` quantized, the rest unquantized.
fn format() -> Affine {
    let params = AffineParams::new(4, GROUP).unwrap();
    Affine {
        default: None,
        overrides: (0..3).map(|e| (format!("e{e}b"), Some(params))).collect(),
    }
}

/// Expert `e`'s unquantized matrix: `bf16` values of seven exponents, and an eighth, rare, `e + 1` times a row: the experts' matrices
/// are of one shape and padded size, with different escape counts.
fn dense(e: u8) -> (String, TensorDesc, Vec<u8>) {
    let values: Vec<u8> = (0..64 * 128_u16)
        .flat_map(|i| {
            let exponent = if (3..4 + u16::from(e)).contains(&(i % 128)) {
                40
            } else {
                120 + i % 7
            };
            (((i % 2) << 15) | (exponent << 7) | ((i + u16::from(e)) % 128)).to_le_bytes()
        })
        .collect();
    (
        format!("e{e}a.weight"),
        TensorDesc::new(DType::BF16, [64, 128]),
        values,
    )
}

/// Expert `e`'s quantized matrix.
fn quantized(e: u8) -> Vec<(String, TensorDesc, Vec<u8>)> {
    let words: Vec<u8> = (0..2 * 128 / 2)
        .map(|i| u8::try_from((i * 37 + usize::from(e) * 11) % 251).unwrap())
        .collect();
    let pairs = |base: u16| -> Vec<u8> {
        (0..2 * 128 / GROUP)
            .flat_map(|g| (base + u16::try_from((g + usize::from(e)) % 3).unwrap()).to_le_bytes())
            .collect()
    };
    vec![
        (
            format!("e{e}b.weight"),
            TensorDesc::new(DType::U32, [2, 128 / 8]),
            words,
        ),
        (
            format!("e{e}b.scales"),
            TensorDesc::new(DType::BF16, [2, 128 / GROUP]),
            pairs(0x3F80),
        ),
        (
            format!("e{e}b.biases"),
            TensorDesc::new(DType::BF16, [2, 128 / GROUP]),
            pairs(0xBF00),
        ),
    ]
}

fn names() -> Vec<Vec<String>> {
    (0..3)
        .map(|e| vec![format!("e{e}a"), format!("e{e}b")])
        .collect()
}

/// A checkpoint of experts 0, 1 and 2: its folder.
fn checkpoint(dir: &TempDir) -> PathBuf {
    let source = dir.path().join("checkpoint");
    fs::create_dir(&source).unwrap();
    let all: Vec<_> = (0..3)
        .flat_map(|e| std::iter::once(dense(e)).chain(quantized(e)))
        .collect();
    let views = all
        .iter()
        .map(|(n, d, b)| (n.as_str(), TensorView::new(d.clone(), b).unwrap()));
    fs::write(
        source.join("a.safetensors"),
        write(views, &BTreeMap::new()).unwrap(),
    )
    .unwrap();
    source
}

/// The catalog of the folder `dir`'s experts, as they are stored there.
fn catalog(dir: &Path) -> Arc<ExpertCatalog<Experts>> {
    let mut catalog = ExpertCatalog::default();
    catalog
        .add(&format(), &Checkpoint::read(dir).unwrap(), 0, (), &names())
        .unwrap();
    Arc::new(catalog)
}

/// A copy of `source` at `dir/name` in the encoding called `encoding`.
fn named(
    dir: &TempDir,
    source: &Path,
    name: &str,
    encoding: Option<&str>,
) -> Result<(PathBuf, contiguous::Manifest)> {
    let dest = dir.path().join(name);
    let writing = Writing {
        encoding: encoding.map(Into::into),
        ..Writing::default()
    };
    contiguous::write(
        &catalog(source),
        source,
        &Stacks::default(),
        &dest,
        &writing,
    )
    .map(|manifest| (dest, manifest))
}

/// Expert `e`'s record, as `catalog` lays it out, read from `dir`'s tensors.
fn record(catalog: &ExpertCatalog<Experts>, dir: &Path, e: u16) -> Vec<u8> {
    let checkpoint = Checkpoint::read(dir).unwrap();
    let parts: Vec<Vec<u8>> = (catalog.tensors(key(e)).unwrap().iter())
        .map(|name| checkpoint.get(name).unwrap().bytes().to_vec())
        .collect();
    catalog
        .layout(key(e))
        .unwrap()
        .pack(parts.iter().map(Vec::as_slice))
        .unwrap()
}

#[test]
fn an_escaped_copy_holds_each_record_as_the_encoding_gives_it_and_verifies() {
    let dir = TempDir::new("escaped-round");
    let source = checkpoint(&dir);
    let (dest, manifest) = named(&dir, &source, "copy", Some(escaped::ENCODING)).unwrap();
    assert_eq!(
        (manifest.version, manifest.encodings.as_slice()),
        (2, [escaped::ENCODING.to_owned()].as_slice())
    );

    // Its own catalog, from its headers: the unquantized matrix escaped, the quantized one kept; each record the source's, encoded.
    let (theirs, ours) = (catalog(&source), catalog(&dest));
    let checked = contiguous::check(&dest, &ours).unwrap();
    let places = Places::read(&dest).unwrap();
    for e in 0..3 {
        let layouts: Vec<_> = ours
            .layout(key(e))
            .unwrap()
            .matrices()
            .iter()
            .map(|m| m.layout)
            .collect();
        let escapes = 64 * (usize::from(e) + 1);
        assert_matches!(
            layouts[..],
            [AffineLayout::Dense(DenseLayout::Escaped { escapes: n }), AffineLayout::Quantized { .. }] if n == escapes
        );
        let source_record = record(&theirs, &source, e);
        let (layout, want) = encode_record(
            theirs.layout(key(e)).unwrap(),
            &source_record,
            &AffineEncoding::Escaped,
        )
        .unwrap()
        .unwrap();
        assert_eq!(layout, *ours.layout(key(e)).unwrap());
        // Padded to end on a block, as the plain matrix does: smaller payload, a record no larger.
        assert!(want.len() <= source_record.len());
        let escaped_matrix = &layout.matrices()[0];
        let payload: usize = escaped_matrix.parts[..5]
            .iter()
            .map(|part| part.range.len())
            .sum();
        assert!(payload < 64 * 128 * 2);
        let held = checked.records[&key(e)];
        let mut got = vec![0; want.len()];
        File::open(dest.join(&places.files()[held.file]))
            .unwrap()
            .read_exact_at(&mut got, held.start)
            .unwrap();
        assert_eq!(got, want);
    }
    let (a, b) = (
        Checkpoint::read(&source).unwrap(),
        Checkpoint::read(&dest).unwrap(),
    );
    for name in ["e0a", "e1b", "e2a"] {
        let plain = format().matrix(&a, name).unwrap().values().unwrap();
        let copied = format().matrix(&b, name).unwrap().values().unwrap();
        assert_eq!(
            copied.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            plain.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }

    // An independent reader: the same bytes.
    for shard in &manifest.shards {
        let bytes = fs::read(dest.join(&shard.name)).unwrap();
        let file = safetensors::SafeTensors::deserialize(&bytes).unwrap();
        for part in [
            "fractions",
            "codes",
            "blocks",
            "starts",
            "escapes",
            "exponents",
        ] {
            let name = format!("e0a.{part}");
            assert_eq!(
                file.tensor(&name).unwrap().data(),
                b.get(&name).unwrap().bytes(),
                "{part}"
            );
        }
    }

    contiguous::verify(&dest, &catalog(&source), &source, &Stacks::default()).unwrap();
    contiguous::verify_with(
        &dest,
        &catalog(&source),
        &source,
        &Stacks::default(),
        &AffineEncoding::Escaped,
    )
    .unwrap();
}

/// A peer that only describes the experts, whose bytes read as zeros, lays them out as the copy does.
#[test]
fn an_escaped_layout_follows_from_descriptors_alone() {
    let dir = TempDir::new("escaped-described");
    let source = checkpoint(&dir);
    let (dest, _) = named(&dir, &source, "copy", Some(escaped::ENCODING)).unwrap();
    let held = Checkpoint::read(&dest).unwrap();
    let tensors = catalog(&dest);
    let descs = (0..3)
        .flat_map(|e| tensors.tensors(key(e)).unwrap().to_vec())
        .map(|name| {
            let descriptor = held.get(&name).unwrap().desc().clone();
            (name, descriptor)
        });
    let described = Described::new(descs.collect::<Vec<_>>(), Vec::new());
    let mut from_descriptors = ExpertCatalog::<Experts>::default();
    from_descriptors
        .add(&format(), &described, 0, (), &names())
        .unwrap();
    for e in 0..3 {
        assert_eq!(
            from_descriptors.layout(key(e)).unwrap(),
            tensors.layout(key(e)).unwrap()
        );
    }
    assert!(described.tensor("e0a.escapes").is_some());
}

/// Where tensor `name` starts in the copy `dest`: its file and offset.
fn place(dest: &Path, name: &str) -> (PathBuf, u64) {
    let places = Places::read(dest).unwrap();
    let place = places.get(name).unwrap();
    (dest.join(&places.files()[place.file]), place.range.start)
}

fn flip(path: &Path, at: u64) {
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .unwrap();
    let mut byte = [0];
    file.read_exact_at(&mut byte, at).unwrap();
    file.write_all_at(&[byte[0] ^ 0x01], at).unwrap();
}

#[test]
fn verify_finds_a_changed_code_count_start_fraction_escape_or_padding() {
    let dir = TempDir::new("escaped-tampered");
    let source = checkpoint(&dir);
    for (part, at) in [
        ("codes", 0),
        ("blocks", 4),
        ("starts", 4),
        ("fractions", 9),
        ("escapes", 0),
        ("exponents", 100),
    ] {
        let name = format!("copy-{part}");
        let (dest, _) = named(&dir, &source, &name, Some(escaped::ENCODING)).unwrap();
        let held = Checkpoint::read(&dest)
            .unwrap()
            .get(&format!("e1a.{part}"))
            .unwrap()
            .bytes()
            .len();
        // Inside the tensor: the exponents' padding, for them.
        assert!(at < held, "{part}: {at} of {held}");
        let (path, offset) = place(&dest, &format!("e1a.{part}"));
        flip(&path, offset + u64::try_from(at).unwrap());
        assert_matches!(
            contiguous::verify(&dest, &catalog(&source), &source, &Stacks::default()),
            Err(_),
            "{part}"
        );
    }
}

/// Matrices that can't be escaped (not `bf16`, or rows not whole blocks) are kept; a copy of nothing encoded is version 1.
#[test]
fn a_copy_with_nothing_to_escape_is_version_1() {
    let dir = TempDir::new("escaped-none");
    let source = dir.path().join("checkpoint");
    fs::create_dir(&source).unwrap();
    let all: Vec<_> = (0..3)
        .flat_map(|e| {
            let floats = (
                format!("e{e}a.weight"),
                TensorDesc::new(DType::F32, [64, 128]),
                vec![e; 64 * 128 * 4],
            );
            std::iter::once(floats).chain(quantized(e))
        })
        .collect();
    let views = all
        .iter()
        .map(|(n, d, b)| (n.as_str(), TensorView::new(d.clone(), b).unwrap()));
    fs::write(
        source.join("a.safetensors"),
        write(views, &BTreeMap::new()).unwrap(),
    )
    .unwrap();
    let (dest, manifest) = named(&dir, &source, "copy", Some(escaped::ENCODING)).unwrap();
    assert_eq!((manifest.version, manifest.encodings.len()), (1, 0));
    contiguous::verify(&dest, &catalog(&source), &source, &Stacks::default()).unwrap();
}

/// A copy of an escaped copy keeps its layouts; paletting it gives a copy of both encodings, which verifies against the original.
#[test]
fn escaped_and_paletted_records_in_one_copy() {
    let dir = TempDir::new("escaped-mixed");
    let source = checkpoint(&dir);
    let (first, _) = named(&dir, &source, "first", Some(escaped::ENCODING)).unwrap();
    let (second, manifest) = named(&dir, &first, "second", None).unwrap();
    assert_eq!(manifest.encodings, [escaped::ENCODING.to_owned()]);
    let ours = catalog(&first);
    for e in 0..3 {
        assert_eq!(record(&ours, &second, e), record(&ours, &first, e));
    }
    contiguous::verify(&second, &catalog(&source), &source, &Stacks::default()).unwrap();
    contiguous::verify(&second, &catalog(&first), &first, &Stacks::default()).unwrap();
    let dest = dir.path().join("both");
    let mixed = contiguous::write_with(
        &catalog(&first),
        &first,
        &Stacks::default(),
        &dest,
        &Writing::default(),
        &Paletting,
    )
    .unwrap();
    assert_eq!(
        mixed.encodings,
        [escaped::ENCODING.to_owned(), "paletted".to_owned()]
    );
    let layouts: Vec<_> = catalog(&dest)
        .layout(key(0))
        .unwrap()
        .matrices()
        .iter()
        .map(|m| m.layout)
        .collect();
    assert_matches!(
        layouts[..],
        [
            AffineLayout::Dense(DenseLayout::Escaped { .. }),
            AffineLayout::Paletted { .. }
        ]
    );
    contiguous::verify(&dest, &catalog(&source), &source, &Stacks::default()).unwrap();
}

/// An encoding name the format doesn't have is refused where it resolves.
#[test]
fn an_unknown_encoding_is_refused() {
    let dir = TempDir::new("escaped-unknown");
    let source = checkpoint(&dir);
    assert!(named(&dir, &source, "copy", Some("Escaped")).is_err());
}

/// The store's reader reads an escaped copy's records part by part, whole or in pieces, as its tensors hold them.
#[test]
fn the_reader_reads_escaped_records_by_parts() {
    let dir = TempDir::new("escaped-read");
    let source = checkpoint(&dir);
    let (dest, _) = named(&dir, &source, "copy", Some(escaped::ENCODING)).unwrap();
    let ours = catalog(&dest);
    let disks = Disks::new(Arc::clone(&ours))
        .with(Safetensors::open(&dest).unwrap())
        .unwrap();
    let held = Checkpoint::read(&dest).unwrap();
    for e in 0..3 {
        let names = ours.tensors(key(e)).unwrap();
        for (part, range) in disks.parts(key(e)).unwrap().iter().enumerate() {
            let want = held.get(&names[part]).unwrap().bytes().to_vec();
            assert_eq!(range.len(), want.len());
            let mut whole = vec![0; want.len()];
            disks.read_into(key(e), part, 0, &mut whole).unwrap();
            assert_eq!(whole, want, "{}", names[part]);
            let mut pieces = vec![0; want.len()];
            for (at, piece) in pieces.chunks_mut(7).enumerate() {
                disks.read_into(key(e), part, at * 7, piece).unwrap();
            }
            assert_eq!(pieces, want, "{} in pieces", names[part]);
        }
    }
}

#[test]
fn an_escaped_copy_of_some_experts_with_checksums_verifies() {
    let dir = TempDir::new("escaped-some");
    let source = checkpoint(&dir);
    for checksums in [false, true] {
        let writing = Writing {
            experts: Some(vec![key(2), key(0)]),
            checksums,
            encoding: Some(escaped::ENCODING.into()),
            ..Writing::default()
        };
        let dest = dir.path().join(format!("copy-{checksums}"));
        contiguous::write(
            &catalog(&source),
            &source,
            &Stacks::default(),
            &dest,
            &writing,
        )
        .unwrap();
        let manifest =
            contiguous::verify(&dest, &catalog(&source), &source, &Stacks::default()).unwrap();
        assert_eq!(
            (manifest.experts.as_slice(), manifest.checksummed()),
            ([[0, 0], [0, 2]].as_slice(), checksums)
        );
    }
}

#[test]
fn an_escaped_migration_with_weights_is_a_model_folder() {
    let dir = TempDir::new("escaped-model");
    let source = checkpoint(&dir);
    let writing = Writing {
        weights: true,
        encoding: Some(escaped::ENCODING.into()),
        ..Writing::default()
    };
    let dest = dir.path().join("model");
    contiguous::write(
        &catalog(&source),
        &source,
        &Stacks::default(),
        &dest,
        &writing,
    )
    .unwrap();
    contiguous::verify_model_with(
        &dest,
        &catalog(&source),
        &source,
        &Stacks::default(),
        &AffineEncoding::Escaped,
    )
    .unwrap();
    contiguous::check(&dest, &catalog(&dest)).unwrap();
}

/// A manifest naming an encoding this binary doesn't know parses, and is refused where it resolves.
#[test]
fn a_manifest_of_an_unknown_encoding_is_refused_where_it_resolves() {
    let dir = TempDir::new("escaped-unknown-manifest");
    let source = checkpoint(&dir);
    let (dest, _) = named(&dir, &source, "copy", Some(escaped::ENCODING)).unwrap();
    let path = dest.join(contiguous::MANIFEST);
    let mut json: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    json["encodings"] = serde_json::json!(["escaped-later"]);
    fs::write(&path, serde_json::to_vec(&json).unwrap()).unwrap();
    assert!(contiguous::manifest(&dest).is_ok());
    assert!(contiguous::verify(&dest, &catalog(&source), &source, &Stacks::default()).is_err());
    assert!(contiguous::check(&dest, &catalog(&dest)).is_err());
}

/// Whole parts of escaped, plain and quantized matrices, aligned in file and memory, are read as asked; where the host reads whole
/// blocks, a record's first part, starting the record on a block and whole 4 KiB, is read straight into place.
#[test]
fn escaped_parts_are_read_straight_where_aligned() {
    let dir = TempDir::new("escaped-straight");
    let source = checkpoint(&dir);
    let (dest, _) = named(&dir, &source, "copy", Some(escaped::ENCODING)).unwrap();
    let (plain, _) = named(&dir, &source, "plain", None).unwrap();
    for folder in [&dest, &plain] {
        let ours = catalog(folder);
        let disks = Disks::new(Arc::clone(&ours))
            .with(Safetensors::open(folder).unwrap())
            .unwrap();
        let held = Checkpoint::read(folder).unwrap();
        let names = ours.tensors(key(1)).unwrap();
        let mut asked = 0;
        for (part, range) in disks.parts(key(1)).unwrap().iter().enumerate() {
            let mut memory = vec![0; range.len() + 4096];
            let start = memory.as_ptr().addr().next_multiple_of(4096) - memory.as_ptr().addr();
            let place = &mut memory[start..start + range.len()];
            disks.read_into(key(1), part, 0, place).unwrap();
            assert_eq!(*place, *held.get(&names[part]).unwrap().bytes());
            asked += range.len();
        }
        let reads = disks.reads();
        assert_eq!(reads.asked, u64::try_from(asked).unwrap());
        if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
            assert!(reads.straight >= 1, "{folder:?}: {reads:?}");
        }
    }
}
