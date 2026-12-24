//! Contiguous copies whose experts' scales and biases are palettes: written, opened and verified, alone or as a model folder, whole or
//! of some experts, and copied again.

#![cfg(unix)]

mod common;

use std::{
    assert_matches,
    collections::{BTreeMap, BTreeSet},
    fs::{self, File, OpenOptions},
    io,
    os::unix::fs::FileExt as _,
    path::{Path, PathBuf},
    sync::Arc,
};

use common::{TempDir, key};
use rheon_core::{
    Activations, DType, DenseLayout, Encoded, Encoding, Error, Expert, ExpertCatalog,
    HostMatrix as _, QuantFormat as _, Result, Set, TensorDesc, TensorView, Unchanged,
    encode_record,
};
use rheon_experts::{Home, Ways};
use rheon_experts_ssd::contiguous::{self, CopyError, VerificationError, Writing};
use rheon_quant_mlx::{Affine, AffineLayout, AffineParams, Paletting};
use rheon_testing::cause;
use rheon_weights_safetensors::{Checkpoint, Places, write};

/// Two quantized matrices, of four rows and two, 64 inputs each.
struct Pair;

impl Expert for Pair {
    type Params = ();

    fn shapes((): &()) -> Vec<[usize; 2]> {
        vec![[4, 64], [2, 64]]
    }

    fn activations((): &()) -> Activations {
        Activations {
            dtype: DType::BF16,
            width: 64,
        }
    }
}

type Experts = Set<Pair, Affine, ()>;

const GROUP: usize = 32;

fn format() -> Affine {
    Affine {
        default: Some(AffineParams::new(4, GROUP).unwrap()),
        overrides: BTreeMap::new(),
    }
}

/// Expert `e`'s matrix `m`'s tensors: weight words (the first byte `e`), and `bf16` scales and biases taking 3 pairs between them.
fn tensors(e: u8, m: usize) -> Vec<(String, TensorDesc, Vec<u8>)> {
    let rows = [4, 2][m];
    let name = format!("e{e}{}", ["a", "b"][m]);
    let words: Vec<u8> = (0..rows * 64 / 2)
        .map(|i| {
            if i == 0 {
                e
            } else {
                u8::try_from((i * 37 + usize::from(e) * 11 + m) % 251).unwrap()
            }
        })
        .collect();
    let groups = rows * 64 / GROUP;
    let pairs = |base: u16| -> Vec<u8> {
        (0..groups)
            .flat_map(|g| (base + u16::try_from((g + usize::from(e)) % 3).unwrap()).to_le_bytes())
            .collect()
    };
    vec![
        (
            format!("{name}.weight"),
            TensorDesc::new(DType::U32, [rows, 64 / 8]),
            words,
        ),
        (
            format!("{name}.scales"),
            TensorDesc::new(DType::BF16, [rows, 64 / GROUP]),
            pairs(0x3F80),
        ),
        (
            format!("{name}.biases"),
            TensorDesc::new(DType::BF16, [rows, 64 / GROUP]),
            pairs(0xBF00),
        ),
    ]
}

fn names() -> Vec<Vec<String>> {
    (0..3)
        .map(|e| vec![format!("e{e}a"), format!("e{e}b")])
        .collect()
}

/// A checkpoint of experts 0, 1 and 2 over two files, with another weight and a config: its folder.
fn checkpoint(dir: &TempDir) -> PathBuf {
    let source = dir.path().join("checkpoint");
    fs::create_dir(&source).unwrap();
    let file = |experts: &[u8], extra: bool| {
        let mut all: Vec<_> = experts
            .iter()
            .flat_map(|&e| (0..2).flat_map(move |m| tensors(e, m)))
            .collect();
        if extra {
            all.push((
                "embed.weight".into(),
                TensorDesc::new(DType::U8, [2, 4]),
                (0..8).collect(),
            ));
        }
        let views = all
            .iter()
            .map(|(n, d, b)| (n.as_str(), TensorView::new(d.clone(), b).unwrap()));
        write(views, &BTreeMap::new()).unwrap()
    };
    fs::write(source.join("a.safetensors"), file(&[0, 1], true)).unwrap();
    fs::write(source.join("b.safetensors"), file(&[2], false)).unwrap();
    fs::write(source.join("config.json"), br#"{"model": "made-up"}"#).unwrap();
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

/// A paletted copy of `source` at `dir/name`, as `writing` says.
fn paletted(dir: &TempDir, source: &Path, name: &str, writing: &Writing) -> Result<PathBuf> {
    let dest = dir.path().join(name);
    contiguous::write_with(
        &catalog(source),
        source,
        &Ways::default(),
        &dest,
        writing,
        &Paletting,
    )
    .map(|_| dest)
}

fn verify(dest: &Path, source: &Path) -> Result<contiguous::Manifest> {
    contiguous::verify_with(dest, &catalog(source), source, &Ways::default(), &Paletting)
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
fn a_paletted_copy_holds_each_record_as_the_encoding_gives_it_and_verifies() {
    let dir = TempDir::new("paletted-round");
    let source = checkpoint(&dir);
    let dest = paletted(&dir, &source, "copy", &Writing::default()).unwrap();
    let manifest = contiguous::manifest(&dest).unwrap();
    assert_eq!(
        (manifest.version, manifest.encodings.as_slice()),
        (2, ["paletted".to_owned()].as_slice())
    );

    // Its own catalog, from its headers, is paletted; each record is the source's, encoded; the matrices' values are the source's.
    let (theirs, ours) = (catalog(&source), catalog(&dest));
    let checked = contiguous::check(&dest, &ours).unwrap();
    let places = Places::read(&dest).unwrap();
    for e in 0..3 {
        for matrix in ours.layout(key(e)).unwrap().matrices() {
            assert_matches!(matrix.layout, AffineLayout::Paletted { width: 2, .. });
        }
        let (layout, want) = encode_record(
            theirs.layout(key(e)).unwrap(),
            &record(&theirs, &source, e),
            &Paletting,
        )
        .unwrap()
        .unwrap();
        assert_eq!(layout, *ours.layout(key(e)).unwrap());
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
        let plain = format().matrix(&a, name, None).unwrap();
        let paletted = format().matrix(&b, name, None).unwrap();
        let bits = |v: Vec<f32>| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(
            bits(paletted.values().unwrap()),
            bits(plain.values().unwrap()),
            "{name}"
        );
    }

    // An independent reader.
    for shard in &manifest.shards {
        let bytes = fs::read(dest.join(&shard.name)).unwrap();
        let file = safetensors::SafeTensors::deserialize(&bytes).unwrap();
        assert!(file.tensor("e0a.palette").is_ok() && file.tensor("e0a.indices").is_ok());
    }

    verify(&dest, &source).unwrap();
    // Verified with the encoding its manifest names, as no caller chose it; kept as they are, its records aren't the source's.
    contiguous::verify(&dest, &catalog(&source), &source, &Ways::default()).unwrap();
    assert_matches!(
        contiguous::verify_with(
            &dest,
            &catalog(&source),
            &source,
            &Ways::default(),
            &Unchanged
        ),
        Err(_)
    );
}

/// A copy in the encoding `name` names, of `source`, at `dir/dest`.
fn named(dir: &TempDir, source: &Path, dest: &str, name: &str) -> Result<contiguous::Manifest> {
    let writing = Writing {
        encoding: Some(name.into()),
        ..Writing::default()
    };
    let dest = dir.path().join(dest);
    contiguous::write(&catalog(source), source, &Ways::default(), &dest, &writing)
}

#[test]
fn encodings_are_named_by_the_format() {
    let dir = TempDir::new("paletted-named");
    let source = checkpoint(&dir);
    // A name the format hasn't, refused before anything is written.
    assert_matches!(named(&dir, &source, "zstd", "zstd"), Err(Error::Request(_)));
    assert!(!dir.path().join("zstd").exists());
    // "plain" keeps every matrix as the source has it.
    let plain = named(&dir, &source, "plain", "plain").unwrap();
    assert_eq!((plain.version, plain.encodings.len()), (1, 0));
    let dest = dir.path().join("plain");
    contiguous::verify(&dest, &catalog(&source), &source, &Ways::default()).unwrap();
    // "paletted" is Paletting's, and the copy verifies with no choice made.
    let paletted = named(&dir, &source, "paletted", "paletted").unwrap();
    assert_eq!(paletted.encodings, ["paletted"]);
    let dest = dir.path().join("paletted");
    contiguous::verify(&dest, &catalog(&source), &source, &Ways::default()).unwrap();
    let typed = self::paletted(&dir, &source, "typed", &Writing::default()).unwrap();
    for e in 0..3 {
        let ours = catalog(&dest);
        assert_eq!(record(&ours, &dest, e), record(&ours, &typed, e));
    }
    // Their manifests are as version 1 and 2 wrote them: a plain one has exactly a version 1 manifest's fields.
    let fields = |name: &str| -> BTreeSet<String> {
        let path = dir.path().join(name).join(contiguous::MANIFEST);
        let json: serde_json::Value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
        json.as_object().unwrap().keys().cloned().collect()
    };
    let v1: BTreeSet<String> = [
        "version",
        "alignment",
        "codec",
        "experts",
        "shards",
        "source",
    ]
    .map(Into::into)
    .into();
    assert_eq!(fields("plain"), v1);
    let mut v2 = v1.clone();
    v2.insert("encodings".into());
    assert_eq!(fields("paletted"), v2);
    // A typed encoding is used whatever name is given.
    let writing = Writing {
        encoding: Some("plain".into()),
        ..Writing::default()
    };
    let both = self::paletted(&dir, &source, "both", &writing).unwrap();
    assert_eq!(contiguous::manifest(&both).unwrap().encodings, ["paletted"]);
}

/// Palettes for the larger matrices alone: an encoding without a name.
struct LargerOnly;

impl Encoding<Affine> for LargerOnly {
    fn encode(
        &self,
        layout: &AffineLayout,
        shape: [usize; 2],
        parts: &[TensorView<'_>],
    ) -> Result<Option<Encoded<AffineLayout>>> {
        if shape[0] < 4 {
            return Ok(None);
        }
        Paletting.encode(layout, shape, parts)
    }
}

/// A source of plain and paletted matrices: kept as they are, or paletted, a copy verifies matrix by matrix as its headers show.
#[test]
fn a_copy_of_mixed_matrices_verifies_matrix_by_matrix() {
    let dir = TempDir::new("paletted-mixed");
    let source = checkpoint(&dir);
    let mixed = dir.path().join("mixed");
    let written = contiguous::write_with(
        &catalog(&source),
        &source,
        &Ways::default(),
        &mixed,
        &Writing::default(),
        &LargerOnly,
    )
    .unwrap();
    assert_eq!(written.encodings, ["paletted"]);
    let theirs = catalog(&mixed);
    for (name, encoding) in [("kept", "plain"), ("paletted", "paletted")] {
        let copy = named(&dir, &mixed, name, encoding).unwrap();
        assert_eq!(copy.encodings, ["paletted"]);
        let dest = dir.path().join(name);
        // Against its parent, and against the original checkpoint.
        contiguous::verify(&dest, &theirs, &mixed, &Ways::default()).unwrap();
        contiguous::verify(&dest, &catalog(&source), &source, &Ways::default()).unwrap();
    }
}

/// Every matrix of `shape` as zeros of `bf16`, unquantized: an encoding the format has no name for.
struct Zeroed;

impl Encoding<Affine> for Zeroed {
    fn encode(
        &self,
        _: &AffineLayout,
        [rows, cols]: [usize; 2],
        _: &[TensorView<'_>],
    ) -> Result<Option<Encoded<AffineLayout>>> {
        let layout = AffineLayout::Dense(DenseLayout::Plain(DType::BF16));
        Ok(Some((layout, vec![vec![0; rows * cols * 2]])))
    }
}

/// A matrix in an encoding the format doesn't name is refused, but by a verify given that encoding.
#[test]
fn verify_refuses_matrices_in_encodings_the_format_hasnt() {
    let dir = TempDir::new("paletted-unknown");
    let source = checkpoint(&dir);
    let dest = dir.path().join("zeroed");
    let (theirs, stacks) = (catalog(&source), Ways::default());
    contiguous::write_with(
        &theirs,
        &source,
        &stacks,
        &dest,
        &Writing::default(),
        &Zeroed,
    )
    .unwrap();
    let got = contiguous::verify(&dest, &theirs, &source, &stacks);
    assert_matches!(
        cause::<VerificationError>(&got.unwrap_err()),
        VerificationError::MatrixLayout { .. }
    );
    contiguous::verify_with(&dest, &theirs, &source, &stacks, &Zeroed).unwrap();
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
    file.write_all_at(&[byte[0] ^ 1], at).unwrap();
}

#[test]
fn verify_finds_a_changed_index_palette_entry_padding_or_weight() {
    let dir = TempDir::new("paletted-changed");
    let source = checkpoint(&dir);
    let names =
        Places::read(&paletted(&dir, &source, "names", &Writing::default()).unwrap()).unwrap();
    let padding = names
        .tensors()
        .map(|(name, _)| name)
        .find(|name| name.starts_with("__rheon_padding__."))
        .unwrap()
        .to_owned();
    for (n, name) in ["e1a.indices", "e1b.palette", padding.as_str(), "e2a.weight"]
        .into_iter()
        .enumerate()
    {
        let dest = paletted(&dir, &source, &format!("copy{n}"), &Writing::default()).unwrap();
        verify(&dest, &source).unwrap();
        let (path, at) = place(&dest, name);
        flip(&path, at);
        assert_matches!(verify(&dest, &source), Err(_), "{name}");
    }
}

#[test]
fn a_manifests_version_must_match_its_encodings() {
    let dir = TempDir::new("paletted-versions");
    let source = checkpoint(&dir);
    let plain = dir.path().join("plain");
    contiguous::write(
        &catalog(&source),
        &source,
        &Ways::default(),
        &plain,
        &Writing::default(),
    )
    .unwrap();
    assert_eq!(contiguous::manifest(&plain).unwrap().version, 1);
    contiguous::check(&plain, &catalog(&source)).unwrap();
    let dest = paletted(&dir, &source, "copy", &Writing::default()).unwrap();
    contiguous::check(&dest, &catalog(&dest)).unwrap();
    let change = |dir: &Path, change: &dyn Fn(&mut serde_json::Value)| {
        let path = dir.join(contiguous::MANIFEST);
        let mut json: serde_json::Value =
            serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        change(&mut json);
        fs::write(&path, serde_json::to_vec(&json).unwrap()).unwrap();
    };
    change(&dest, &|json| json["version"] = 3.into());
    assert_matches!(contiguous::manifest(&dest), Err(Error::Request(_)));
    change(&dest, &|json| json["version"] = 1.into());
    assert_matches!(contiguous::manifest(&dest), Err(Error::Request(_)));
    change(&plain, &|json| json["version"] = 2.into());
    assert_matches!(contiguous::manifest(&plain), Err(Error::Request(_)));
    // Encodings that aren't the records'.
    change(&plain, &|json| {
        json["version"] = 2.into();
        json["encodings"] = serde_json::json!(["paletted"]);
    });
    assert_matches!(
        contiguous::check(&plain, &catalog(&source)),
        Err(Error::Request(_))
    );
}

/// An encoding that can't store expert 1's matrices (whose weights start with 1), and keeps the others.
struct NotOne;

impl Encoding<Affine> for NotOne {
    fn encode(
        &self,
        _: &AffineLayout,
        _: [usize; 2],
        parts: &[TensorView<'_>],
    ) -> Result<Option<Encoded<AffineLayout>>> {
        if parts[0].bytes()[0] == 1 {
            return Err(Error::capability(io::Error::from(
                io::ErrorKind::Unsupported,
            )));
        }
        Ok(None)
    }
}

#[test]
fn an_expert_the_encoding_cant_store_fails_the_copy_naming_it_unless_left_out() {
    let dir = TempDir::new("paletted-fails");
    let source = checkpoint(&dir);
    let write = |name: &str, writing: &Writing| {
        contiguous::write_with(
            &catalog(&source),
            &source,
            &Ways::default(),
            &dir.path().join(name),
            writing,
            &NotOne,
        )
    };
    let failed = write("all", &Writing::default());
    assert_matches!(failed, Err(ref e) if matches!(cause::<CopyError>(e),CopyError::Encoding {key:k,..} if *k==key(1)));
    assert!(!dir.path().join("all").exists());
    let writing = Writing {
        exclude: vec![key(1)],
        ..Writing::default()
    };
    let manifest = write("some", &writing).unwrap();
    assert_eq!(
        (manifest.version, manifest.experts.as_slice()),
        (1, [[0, 0], [0, 2]].as_slice())
    );
}

#[test]
fn a_paletted_copy_of_some_experts_with_checksums_verifies() {
    let dir = TempDir::new("paletted-some");
    let source = checkpoint(&dir);
    for checksums in [false, true] {
        let writing = Writing {
            experts: Some(vec![key(2), key(0)]),
            checksums,
            ..Writing::default()
        };
        let dest = paletted(&dir, &source, &format!("copy-{checksums}"), &writing).unwrap();
        let manifest = verify(&dest, &source).unwrap();
        assert_eq!(
            (manifest.experts.as_slice(), manifest.checksummed()),
            ([[0, 0], [0, 2]].as_slice(), checksums)
        );
    }
}

#[test]
fn a_copy_of_a_paletted_copy_keeps_its_bytes_and_version_without_paletting() {
    let dir = TempDir::new("paletted-again");
    let source = checkpoint(&dir);
    let first = paletted(&dir, &source, "first", &Writing::default()).unwrap();
    let second = dir.path().join("second");
    let ours = catalog(&first);
    // No encoding named: the source's are kept, and declared.
    let manifest = contiguous::write(
        &ours,
        &first,
        &Ways::default(),
        &second,
        &Writing::default(),
    )
    .unwrap();
    assert_eq!(
        (manifest.version, manifest.encodings.as_slice()),
        (2, ["paletted".to_owned()].as_slice())
    );
    for e in 0..3 {
        assert_eq!(record(&ours, &second, e), record(&ours, &first, e));
    }
    // Against its parent, whose matrices it keeps, and against the original, whose it holds paletted: as its headers show.
    contiguous::verify(&second, &ours, &first, &Ways::default()).unwrap();
    contiguous::verify(&second, &catalog(&source), &source, &Ways::default()).unwrap();
    // Paletting a paletted copy changes nothing.
    let third = paletted(&dir, &first, "third", &Writing::default()).unwrap();
    for e in 0..3 {
        assert_eq!(record(&ours, &third, e), record(&ours, &first, e));
    }
}

#[test]
fn a_paletted_migration_with_weights_is_a_model_folder() {
    let dir = TempDir::new("paletted-model");
    let source = checkpoint(&dir);
    let writing = Writing {
        weights: true,
        ..Writing::default()
    };
    let dest = paletted(&dir, &source, "model", &writing).unwrap();
    contiguous::verify_model_with(
        &dest,
        &catalog(&source),
        &source,
        &Ways::default(),
        &Paletting,
    )
    .unwrap();
    let copy = Checkpoint::read(&dest).unwrap();
    assert_eq!(
        copy.get("embed.weight").unwrap().bytes(),
        (0..8).collect::<Vec<u8>>()
    );
    assert_eq!(
        fs::read(dest.join("config.json")).unwrap(),
        br#"{"model": "made-up"}"#
    );
    // Its own catalog comes from it alone.
    contiguous::check(&dest, &catalog(&dest)).unwrap();
}

/// A plain copy isn't one in a typed encoding: verify given it replays it exactly.
#[test]
fn a_plain_copy_fails_a_verify_given_an_encoding() {
    let dir = TempDir::new("paletted-replayed");
    let source = checkpoint(&dir);
    named(&dir, &source, "plain", "plain").unwrap();
    let dest = dir.path().join("plain");
    contiguous::verify(&dest, &catalog(&source), &source, &Ways::default()).unwrap();
    assert_matches!(verify(&dest, &source), Err(_));
}

/// Scales alone are no expert: where they are, though it is the first place, is not where the experts are.
#[test]
fn a_place_with_parts_of_every_matrix_is_not_where_the_experts_are() {
    let dir = TempDir::new("scales-alone");
    let source = checkpoint(&dir);
    let catalog = Arc::new(catalog(&source).renamed(|name| format!("one.{name}")));
    let homes = ["one.", "two."].map(|prefix| Home::new(prefix, "head"));
    let ways = Ways::new(homes[0], &homes, Vec::new());
    let both = dir.path().join("both");
    fs::create_dir(&both).unwrap();
    let all = (0..3).flat_map(|e| (0..2).flat_map(move |m| tensors(e, m)));
    let all: Vec<_> = all
        .flat_map(|(name, desc, bytes)| {
            let scales = (name.ends_with(".scales"))
                .then(|| (format!("one.{name}"), desc.clone(), bytes.clone()));
            [Some((format!("two.{name}"), desc, bytes)), scales]
        })
        .flatten()
        .collect();
    let views = (all.iter()).map(|(n, d, b)| (n.as_str(), TensorView::new(d.clone(), b).unwrap()));
    fs::write(
        both.join("a.safetensors"),
        write(views, &BTreeMap::new()).unwrap(),
    )
    .unwrap();
    let got = contiguous::experts_of(&catalog, &both, &ways).unwrap();
    assert_eq!(got.len(), 3);
}

/// The experts a paletted copy holds are those its manifest names, as a migration of a rank's share reads them.
#[test]
fn a_paletted_copy_holds_the_experts_its_manifest_names() {
    let dir = TempDir::new("paletted-experts-of");
    let source = checkpoint(&dir);
    let writing = Writing {
        exclude: vec![key(1)],
        ..Writing::default()
    };
    let dest = paletted(&dir, &source, "share", &writing).unwrap();
    let held = contiguous::experts_of(&catalog(&source), &dest, &Ways::default()).unwrap();
    assert_eq!(held, [key(0), key(2)]);

    // A manifest naming one the catalog hasn't, or others than the shards hold, is refused.
    let original = fs::read(dest.join(contiguous::MANIFEST)).unwrap();
    for (experts, outside_catalog) in [
        (vec![[0, 0], [0, 2], [0, 9]], true),
        (vec![[0, 0], [0, 1]], false),
        (vec![[0, 0]], false),
    ] {
        let mut manifest: contiguous::Manifest = serde_json::from_slice(&original).unwrap();
        manifest.experts = experts;
        let json = serde_json::to_vec(&manifest).unwrap();
        fs::write(dest.join(contiguous::MANIFEST), json).unwrap();
        let got = contiguous::experts_of(&catalog(&source), &dest, &Ways::default());
        let error = got.unwrap_err();
        let why = cause::<VerificationError>(&error);
        if outside_catalog {
            assert_matches!(why, VerificationError::Catalog);
        } else {
            assert_matches!(why, VerificationError::Experts);
        }
    }
}
