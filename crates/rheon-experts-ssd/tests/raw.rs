//! Experts' records and table rows of types without a `DType`, as DeepSeek-V4.1 stores its FP4 experts and FP8 n-gram tables, read
//! from disk as their bytes; and contiguous copies of such experts.

#![cfg(unix)]

use std::{
    assert_matches,
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    slice,
    sync::Arc,
};

use half::bf16;
use rheon_backend_cpu::{Backend, Buffer};
use rheon_core::{
    Activations, Backend as _, Completion as _, DType, DenseLayout, Encoded, Encoding, Error,
    Expert, ExpertCatalog, ExpertKey, Files, FromFiles as _, GatherRows as _, HostMatrix as _,
    QuantFormat as _, Queue as _, Result, Set, TableRows as _, TensorDesc, TensorSource as _,
    TensorView, WeightArithmetic,
};
use rheon_experts::{AccessError, Reader as _, SourceReader, Ways};
use rheon_experts_ssd::{
    DiskRows, Disks, Reading, Safetensors, Source,
    contiguous::{self, MANIFEST, VerificationError, Writing},
};
use rheon_layers::base::Linear;
use rheon_quant_fp::{BlockFloat, BlockLayout, BlockTensors, ScaledRows, testing};
use rheon_testing::cause;
use rheon_weights_safetensors::{Checkpoint, Laid, header};
use sha2::{Digest as _, Sha256};

mod common;

use common::TempDir;

/// A routed expert's three matrices, of a model of 64 wide and experts of 32.
struct Ffn;

impl Expert for Ffn {
    type Params = ();

    fn shapes((): &()) -> Vec<[usize; 2]> {
        vec![[32, 64], [64, 32], [32, 64]]
    }

    fn activations((): &()) -> Activations {
        Activations {
            dtype: DType::BF16,
            width: 64,
        }
    }
}

/// A folder holding `rheon-quant-fp`'s fixture, a checkpoint in DeepSeek-V4.1's stored types.
fn checkpoint(name: &str) -> TempDir {
    let dir = TempDir::new(name);
    let fixture = testing::fixtures().path("block_floats.safetensors");
    fs::copy(fixture, dir.path().join("model.safetensors")).unwrap();
    dir
}

#[test]
fn expert_records_of_small_floats_from_disk_are_the_resident_ones() {
    let dir = checkpoint("raw-experts");
    let resident = Checkpoint::read(dir.path()).unwrap();
    let format = BlockFloat {
        block: [32, 32],
        inputs: None,
        experts: None,
    };
    let names: Vec<Vec<String>> = (0..3)
        .map(|e| {
            ["w1", "w2", "w3"]
                .map(|m| format!("layers.0.ffn.experts.{e}.{m}"))
                .into()
        })
        .collect();
    let mut catalog = ExpertCatalog::<Set<Ffn, BlockFloat, ()>>::default();
    catalog.add(&format, &resident, 0, (), &names).unwrap();
    let catalog = Arc::new(catalog);
    // Each part is the stored bytes: the values two to a byte, then the scales.
    let layout = catalog
        .layout(ExpertKey {
            layer: 0,
            expert: 0,
        })
        .unwrap();
    let parts: Vec<_> = layout.parts().map(|part| part.desc.clone()).collect();
    let bytes = |shape: [usize; 2]| TensorDesc::new(DType::U8, shape);
    assert_eq!(
        parts,
        [
            bytes([32, 32]),
            bytes([32, 2]),
            bytes([64, 16]),
            bytes([64, 1]),
            bytes([32, 32]),
            bytes([32, 2]),
        ]
    );

    let in_memory = SourceReader::new(Arc::clone(&catalog), &resident);
    let disks = Disks::new(Arc::clone(&catalog))
        .with(Safetensors::open(dir.path()).unwrap())
        .unwrap();
    for expert in 0..3 {
        let key = ExpertKey { layer: 0, expert };
        for part in 0..parts.len() {
            let (matrix, tensor) = (part / 2, ["weight", "scale"][part % 2]);
            let name = format!("{}.{tensor}", names[usize::from(expert)][matrix]);
            let stored = resident.any(&name).unwrap();
            assert_eq!(
                *in_memory.read(key, part).unwrap(),
                *stored.bytes(),
                "{name}"
            );
            assert_eq!(*disks.read(key, part).unwrap(), *stored.bytes(), "{name}");
        }
    }
}

#[test]
fn table_rows_of_small_floats_from_disk_are_the_stored_rows() {
    let dir = checkpoint("raw-table");
    let resident = Checkpoint::read(dir.path()).unwrap();
    let reading = Reading {
        window: 4096,
        threads: 2,
        budget: 1 << 20,
    };
    for (plane, width) in [("weight", 256), ("scale", 8)] {
        let name = format!("layers.1.engram.embed.{plane}");
        let rows = DiskRows::open(dir.path(), slice::from_ref(&name), reading).unwrap();
        assert_eq!((rows.rows(), rows.values()), (10, (DType::U8, width)));
        let ids = [3, 0, 9, 3];
        let mut out = vec![0; ids.len() * width];
        rows.gather(&ids).unwrap().finish(&mut out).unwrap();
        let stored = resident.any(&name).unwrap();
        let want: Vec<u8> = ids
            .iter()
            .flat_map(|&id| {
                stored.bytes()[usize::try_from(id).unwrap() * width..][..width].to_vec()
            })
            .collect();
        assert_eq!(out, want, "{name}");
    }
}

#[test]
fn table_shards_of_different_types_of_one_byte_are_refused() {
    let dir = TempDir::new("raw-mixed");
    for (shard, dtype) in [(0, "F8_E4M3"), (1, "F8_E8M0")] {
        let laid = Laid {
            name: format!("table.{shard}"),
            dtype: dtype.into(),
            shape: vec![2, 8],
            range: 0..16,
        };
        let mut file = header([laid], &BTreeMap::new(), 8).unwrap();
        file.extend([7; 16]);
        fs::write(dir.path().join(format!("model-{shard}.safetensors")), file).unwrap();
    }
    let index =
        r#"{"weight_map":{"table.0":"model-0.safetensors","table.1":"model-1.safetensors"}}"#;
    fs::write(dir.path().join("model.safetensors.index.json"), index).unwrap();
    let reading = Reading {
        window: 0,
        threads: 1,
        budget: 0,
    };
    let one = DiskRows::open(dir.path(), &["table.0".into()], reading).unwrap();
    assert_eq!(one.values(), (DType::U8, 8));
    let mixed = DiskRows::open(dir.path(), &["table.0".into(), "table.1".into()], reading);
    assert_matches!(mixed, Err(Error::Mismatch(_)));
}

#[test]
fn a_mirror_whose_raw_types_differ_from_the_catalogs_is_refused() {
    let dir = checkpoint("raw-mirror-source");
    let resident = Checkpoint::read(dir.path()).unwrap();
    let format = BlockFloat {
        block: [32, 32],
        inputs: None,
        experts: None,
    };
    let names: Vec<Vec<String>> = vec![
        ["w1", "w2", "w3"]
            .map(|m| format!("layers.0.ffn.experts.0.{m}"))
            .into(),
    ];
    let mut catalog = ExpertCatalog::<Set<Ffn, BlockFloat, ()>>::default();
    catalog.add(&format, &resident, 0, (), &names).unwrap();
    let catalog = Arc::new(catalog);
    // The same bytes and shapes, w1's scales named E4M3.
    let mirror = TempDir::new("raw-mirror");
    let mut laid = Vec::new();
    let mut data = Vec::new();
    for name in names[0]
        .iter()
        .flat_map(|m| ["weight", "scale"].map(|p| format!("{m}.{p}")))
    {
        let raw = resident.raw(&name).unwrap();
        let (dtype, shape, bytes) = (raw.dtype, raw.shape, raw.bytes);
        let dtype = if name.ends_with("w1.scale") {
            "F8_E4M3"
        } else {
            dtype
        };
        let start = data.len() as u64;
        data.extend_from_slice(bytes);
        laid.push(Laid {
            name,
            dtype: dtype.into(),
            shape: shape.to_vec(),
            range: start..data.len() as u64,
        });
    }
    let mut file = header(laid, &BTreeMap::new(), 8).unwrap();
    file.extend(data);
    fs::write(mirror.path().join("model.safetensors"), file).unwrap();
    let added = Disks::new(Arc::clone(&catalog)).with(Safetensors::open(mirror.path()).unwrap());
    assert_matches!(cause::<AccessError>(&added.unwrap_err()), AccessError::Layout { name,.. } if name.ends_with("w1.scale"));
    // Read in memory, it is refused as well; its other parts are read.
    let in_memory = SourceReader::new(
        Arc::clone(&catalog),
        Checkpoint::read(mirror.path()).unwrap(),
    );
    let key = ExpertKey {
        layer: 0,
        expert: 0,
    };
    assert_matches!(in_memory.read(key, 1), Err(ref error) if matches!(cause::<AccessError>(error), AccessError::Layout { name,.. } if name.ends_with("w1.scale")));
    assert!(in_memory.read(key, 0).is_ok());
    // The checkpoint itself binds.
    assert!(
        Disks::new(catalog)
            .with(Safetensors::open(dir.path()).unwrap())
            .is_ok()
    );
}

#[test]
fn an_empty_table_shard_has_rows_as_wide_as_its_type_makes_them() {
    let dir = TempDir::new("raw-empty");
    for (shard, rows) in [(0, 0), (1, 1)] {
        let laid = Laid {
            name: format!("table.{shard}"),
            dtype: "I64".into(),
            shape: vec![rows, 4],
            range: 0..rows as u64 * 32,
        };
        let mut file = header([laid], &BTreeMap::new(), 8).unwrap();
        file.extend(vec![5; rows * 32]);
        fs::write(dir.path().join(format!("model-{shard}.safetensors")), file).unwrap();
    }
    let index =
        r#"{"weight_map":{"table.0":"model-0.safetensors","table.1":"model-1.safetensors"}}"#;
    fs::write(dir.path().join("model.safetensors.index.json"), index).unwrap();
    let reading = Reading {
        window: 0,
        threads: 1,
        budget: 0,
    };
    let rows = DiskRows::open(dir.path(), &["table.0".into(), "table.1".into()], reading).unwrap();
    assert_eq!((rows.rows(), rows.values()), (1, (DType::U8, 32)));
}

#[test]
fn table_rows_of_values_and_scales_from_disk_are_the_references_decoded_rows() {
    let dir = checkpoint("raw-scaled");
    let resident = Checkpoint::read(dir.path()).unwrap();
    let reading = Reading {
        window: 4096,
        threads: 2,
        budget: 1 << 20,
    };
    let plane = |name: &str| {
        DiskRows::open(
            dir.path(),
            slice::from_ref(&format!("layers.1.engram.embed.{name}")),
            reading,
        )
        .unwrap()
    };
    let table = ScaledRows::new(plane("weight"), plane("scale")).unwrap();
    assert_eq!((table.rows(), table.values()), (10, (DType::BF16, 256)));
    let ids: Vec<u64> = (resident
        .require("table.ids")
        .unwrap()
        .bytes()
        .as_chunks::<4>()
        .0
        .iter())
    .map(|&b| u64::from(u32::from_le_bytes(b)))
    .collect();
    let mut out = vec![0; ids.len() * 256 * 2];
    table.gather(&ids).unwrap().finish(&mut out).unwrap();
    let want: Vec<u8> = (resident
        .require("decoded.table.rows")
        .unwrap()
        .to_f32s()
        .unwrap()
        .iter())
    .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
    .collect();
    assert_eq!(out, want);
    // Planes of other rows aren't a table.
    let other = DiskRows::open(dir.path(), &["layers.0.attn.wq_a.scale".into()], reading).unwrap();
    assert!(ScaledRows::new(plane("weight"), other).is_err());
}

/// Experts 0 to 4 of layer 0.
type Small = ExpertCatalog<Set<Ffn, BlockFloat, ()>>;

/// The names of the matrices of the experts of [`small_floats`].
fn matrices() -> Vec<Vec<String>> {
    (0..5)
        .map(|e| {
            ["w1", "w2", "w3"]
                .map(|m| format!("layers.0.ffn.experts.{e}.{m}"))
                .into()
        })
        .collect()
}

/// A model folder in `dir`: `rheon-quant-fp`'s fixture, whose experts 0 to 2 are FP4, and beside it expert 3, all FP8, and expert 4,
/// of an FP8, an FP4 and an unquantized matrix.
fn small_floats(dir: &TempDir) -> PathBuf {
    let source = dir.path().join("checkpoint");
    fs::create_dir(&source).unwrap();
    let fixture = testing::fixtures().path("block_floats.safetensors");
    fs::copy(fixture, source.join("a.safetensors")).unwrap();
    let (mut laid, mut data) = (Vec::new(), Vec::new());
    let mut put = |name: String, dtype: &str, shape: [usize; 2], bytes: Vec<u8>| {
        let start = data.len() as u64;
        data.extend(bytes);
        laid.push(Laid {
            name,
            dtype: dtype.into(),
            shape: shape.into(),
            range: start..data.len() as u64,
        });
    };
    // Small elements either side of 0, and scales around 1.
    let codes = |len: usize| (0..len).map(|i| u8::try_from(i * 7 % 96 + i % 2 * 128).unwrap());
    let scales = |len: usize| (0..len).map(|i| u8::try_from(125 + i % 5).unwrap());
    for (e, kinds) in [(3, ["fp8"; 3]), (4, ["fp8", "fp4", "bf16"])] {
        for ((name, [rows, cols]), kind) in (matrices()[e].iter().zip(Ffn::shapes(&()))).zip(kinds)
        {
            let weight = format!("{name}.weight");
            let blocks = match kind {
                "fp8" => {
                    put(
                        weight,
                        "F8_E4M3",
                        [rows, cols],
                        codes(rows * cols).collect(),
                    );
                    [rows / 32, cols / 32]
                }
                "fp4" => {
                    let shape = [rows, cols / 2];
                    put(weight, "I8", shape, codes(rows * cols / 2).collect());
                    [rows, cols / 32]
                }
                _ => {
                    let values = codes(rows * cols).map(|v| bf16::from_f32(f32::from(v) / 64.0));
                    let bytes = values.flat_map(bf16::to_le_bytes).collect();
                    put(weight, "BF16", [rows, cols], bytes);
                    continue;
                }
            };
            let bytes = scales(blocks[0] * blocks[1]).collect();
            put(format!("{name}.scale"), "F8_E8M0", blocks, bytes);
        }
    }
    let mut file = header(laid, &BTreeMap::new(), 8).unwrap();
    file.extend(data);
    fs::write(source.join("b.safetensors"), file).unwrap();
    let config = r#"{"quantization_config": {"quant_method": "fp8", "activation_scheme": "dynamic",
        "weight_block_size": [32, 32], "scale_fmt": "ue8m0"}}"#;
    fs::write(source.join("config.json"), config).unwrap();
    source
}

/// The model folder `dir`, the format its config says, and the catalog of its experts, all from its own files.
fn opened(dir: &Path) -> (Checkpoint<Vec<u8>>, BlockFloat, Arc<Small>) {
    let tensors = Checkpoint::read(dir).unwrap();
    let files = Files {
        config: serde_json::from_slice(&fs::read(dir.join("config.json")).unwrap()).unwrap(),
        metadata: Vec::new(),
    };
    let format = BlockFloat::from_files(&files, None).unwrap();
    let mut catalog = Small::default();
    catalog.add(&format, &tensors, 0, (), &matrices()).unwrap();
    (tensors, format, Arc::new(catalog))
}

/// `matrix`'s products with three made-up rows, in `bf16`, as its bytes.
fn outputs(matrix: &BlockTensors<'_>) -> Vec<u8> {
    let [rows, cols] = matrix.shape();
    let x = (0..3 * cols).map(|i| f32::from(u8::try_from(i * 5 % 17).unwrap()) / 8.0 - 1.0);
    let x = x.map(bf16::from_f32);
    let x = Buffer::from_bytes(x.flat_map(bf16::to_le_bytes).collect());
    let backend = Backend::new();
    let matrix = Linear::<BlockFloat>::matrix(&backend, matrix).unwrap();
    let mut out = (backend.alloc(&TensorDesc::new(DType::BF16, [3, rows]))).unwrap();
    let queue = backend.new_queue().unwrap();
    let mut batch = queue.batch();
    let stored = WeightArithmetic::Stored;
    Linear::<BlockFloat>::matmul(
        &backend,
        &mut batch,
        DType::BF16,
        stored,
        &matrix,
        &x,
        &mut out,
    )
    .unwrap();
    queue.commit(batch).wait_host().unwrap();
    out.to_bytes()
}

/// Each expert tensor of the model folder `dir`: its name, its type and shape as stored, and its bytes; and each expert matrix's
/// layout and outputs.
#[expect(clippy::type_complexity, reason = "a test's comparison")]
fn contents(
    dir: &Path,
) -> (
    Vec<(String, String, Vec<usize>, Vec<u8>)>,
    Vec<(BlockLayout, Vec<u8>)>,
) {
    let (tensors, format, catalog) = opened(dir);
    let names = catalog.keys().flat_map(|key| catalog.tensors(key).unwrap());
    let stored = names.map(|name| {
        let (dtype, shape, bytes) = if let Some(raw) = tensors.raw(name) {
            (raw.dtype.to_owned(), raw.shape.to_vec(), raw.bytes)
        } else {
            let own = tensors.get(name).unwrap();
            let desc = own.desc();
            (format!("{:?}", desc.dtype), desc.shape.clone(), own.bytes())
        };
        (name.clone(), dtype, shape, bytes.to_vec())
    });
    let computed = matrices().concat().into_iter().map(|name| {
        let matrix = format.matrix(&tensors, &name, None).unwrap();
        (matrix.layout(), outputs(&matrix))
    });
    (stored.collect(), computed.collect())
}

/// Copies the experts of `source` to `dir/name`, with the model's other weights and files if `weights`.
fn copied(dir: &TempDir, source: &Path, name: &str, weights: bool) -> PathBuf {
    let dest = dir.path().join(name);
    let writing = Writing {
        weights,
        checksums: true,
        ..Writing::default()
    };
    let ways = Ways::default();
    contiguous::write(&opened(source).2, source, &ways, &dest, &writing).unwrap();
    dest
}

#[test]
fn a_copy_of_small_floats_alone_has_the_sources_types_shapes_bytes_and_outputs() {
    let dir = TempDir::new("raw-copy");
    let source = small_floats(&dir);
    let want = contents(&source);
    let copy = copied(&dir, &source, "copy", true);
    contiguous::verify_model(&copy, &opened(&source).2, &source, &Ways::default()).unwrap();
    fs::remove_dir_all(&source).unwrap();

    let (stored, computed) = contents(&copy);
    assert_eq!(stored, want.0);
    assert_eq!(computed, want.1);
    // Its own catalog binds it, and its records are its tensors.
    let (tensors, _, catalog) = opened(&copy);
    let disks = Disks::new(Arc::clone(&catalog))
        .with(Source::open(&copy).unwrap())
        .unwrap();
    for key in catalog.keys() {
        for (part, name) in catalog.tensors(key).unwrap().iter().enumerate() {
            let own = tensors.any(name).unwrap();
            assert_eq!(*disks.read(key, part).unwrap(), *own.bytes(), "{name}");
        }
    }
}

/// Replaces `from` by `to`, of as many bytes, in the header entry of tensor `name` in the copy at `copy`, and the header's hashes in its
/// manifest: as if the copy were written so.
fn change_header(copy: &Path, name: &str, from: &str, to: &str) {
    assert_eq!(from.len(), to.len());
    let mut manifest = contiguous::manifest(copy).unwrap();
    let model = manifest.model.iter_mut().flat_map(|m| &mut m.weights);
    for shard in manifest.shards.iter_mut().chain(model) {
        let path = copy.join(&shard.name);
        let mut bytes = fs::read(&path).unwrap();
        let end = 8 + usize::try_from(u64::from_le_bytes(bytes[..8].try_into().unwrap())).unwrap();
        let header = String::from_utf8(bytes[8..end].to_vec()).unwrap();
        let Some(entry) = header.find(&format!("\"{name}\":{{")) else {
            continue;
        };
        let changed = header[entry..].replacen(from, to, 1);
        assert_ne!(changed, header[entry..], "{name} has no {from}");
        bytes[8 + entry..end].copy_from_slice(changed.as_bytes());
        shard.header = format!("{:x}", Sha256::digest(&bytes[8..end]));
        if shard.sha256.is_some() {
            shard.sha256 = Some(format!("{:x}", Sha256::digest(&bytes)));
        }
        fs::write(path, bytes).unwrap();
    }
    fs::write(copy.join(MANIFEST), serde_json::to_vec(&manifest).unwrap()).unwrap();
}

#[test]
fn a_copy_of_another_type_or_shape_over_the_same_bytes_is_refused() {
    let dir = TempDir::new("raw-copy-changed");
    let source = small_floats(&dir);
    let catalog = opened(&source).2;
    let ways = Ways::default();
    let (fp4, fp8) = ("layers.0.ffn.experts.0", "layers.0.ffn.experts.3");
    let mixed = "layers.0.ffn.experts.4";
    for (at, (tensor, from, to)) in [
        // Another type without a `DType`, the bytes' own type, and another shape.
        (format!("{fp4}.w1.scale"), "\"F8_E8M0\"", "\"F8_E4M3\""),
        (format!("{fp4}.w1.weight"), "\"I8\"", "\"U8\""),
        (format!("{fp8}.w2.weight"), "\"F8_E4M3\"", "\"U8\"     "),
        (format!("{fp8}.w1.weight"), "[32,64]", "[64,32]"),
        (format!("{mixed}.w1.scale"), "\"F8_E8M0\"", "\"U8\"     "),
        (format!("{mixed}.w3.weight"), "\"BF16\"", "\"F16\" "),
    ]
    .into_iter()
    .enumerate()
    {
        let copy = copied(&dir, &source, &format!("copy-{at}"), false);
        contiguous::check(&copy, &catalog).unwrap();
        contiguous::verify(&copy, &catalog, &source, &ways).unwrap();
        change_header(&copy, &tensor, from, to);
        let checked = contiguous::check(&copy, &catalog).map(drop);
        let added = Disks::new(Arc::clone(&catalog))
            .with(Source::open(&copy).unwrap())
            .map(drop);
        let verified = contiguous::verify(&copy, &catalog, &source, &ways).map(drop);
        for (what, got) in [("check", checked), ("with", added), ("verify", verified)] {
            assert_matches!(got, Err(Error::Request(_)), "{what}: {tensor} {to}");
        }
    }
}

/// FP8 matrices as `bf16`, the others as they are.
struct Decoded;

impl Encoding<BlockFloat> for Decoded {
    fn encode(
        &self,
        layout: &BlockLayout,
        shape: [usize; 2],
        parts: &[TensorView<'_>],
    ) -> Result<Option<Encoded<BlockLayout>>> {
        if !matches!(layout, BlockLayout::Fp8 { .. }) {
            return Ok(None);
        }
        let values = BlockTensors::new(*layout, shape, parts)?.values()?;
        let bytes = (values.into_iter()).flat_map(|v| bf16::from_f32(v).to_le_bytes());
        let dense = BlockLayout::Dense(DenseLayout::Plain(DType::BF16));
        Ok(Some((dense, vec![bytes.collect()])))
    }
}

#[test]
fn matrices_that_an_encoding_keeps_keep_their_types() {
    let dir = TempDir::new("raw-copy-encoded");
    let source = small_floats(&dir);
    let (theirs, _, catalog) = opened(&source);
    let copy = dir.path().join("copy");
    let (writing, ways) = (Writing::default(), Ways::default());
    contiguous::write_with(&catalog, &source, &ways, &copy, &writing, &Decoded).unwrap();
    contiguous::verify_with(&copy, &catalog, &source, &ways, &Decoded).unwrap();
    let ours = Checkpoint::read(&copy).unwrap();
    for key in catalog.keys() {
        let matrices = catalog.matrices(key).unwrap();
        for (name, matrix) in matrices.iter().zip(catalog.layout(key).unwrap().matrices()) {
            let parts = BlockFloat::part_names(&matrix.layout, name);
            if matches!(matrix.layout, BlockLayout::Fp8 { .. }) {
                let own = ours.get(&parts[0]).unwrap();
                assert_eq!(own.desc().dtype, DType::BF16, "{name}");
                assert!(ours.any(&parts[1]).is_none(), "{name}");
            } else {
                for part in &parts {
                    assert_eq!(ours.raw(part), theirs.raw(part), "{part}");
                    assert_eq!(ours.get(part), theirs.get(part), "{part}");
                }
            }
        }
    }
    // A kept part of another type is no longer what the encoding gives.
    let kept = "layers.0.ffn.experts.4.w2.scale";
    change_header(&copy, kept, "\"F8_E8M0\"", "\"F8_E4M3\"");
    contiguous::manifest(&copy).unwrap();
    let got = contiguous::verify_with(&copy, &catalog, &source, &ways, &Decoded);
    assert_matches!(got, Err(ref e) if matches!(cause::<VerificationError>(e), VerificationError::Layout {key} if key.expert == 4));
}
