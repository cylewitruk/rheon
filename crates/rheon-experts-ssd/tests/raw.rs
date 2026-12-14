//! Experts' records and table rows of types without a `DType`, as DeepSeek-V4.1 stores its FP4 experts and FP8 n-gram tables, read
//! from disk as their bytes.

#![cfg(unix)]

use std::{assert_matches, collections::BTreeMap, fs, path::Path, slice, sync::Arc};

use rheon_core::{
    Activations, DType, Error, Expert, ExpertCatalog, ExpertKey, GatherRows as _, Set,
    TableRows as _, TensorDesc, TensorSource as _,
};
use rheon_experts::{Reader as _, SourceReader};
use rheon_experts_ssd::{DiskRows, Disks, Reading, Safetensors};
use rheon_quant_fp::{BlockFloat, ScaledRows};
use rheon_weights_safetensors::{Checkpoint, Laid, header};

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
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../rheon-quant-fp/tests/fixtures/block_floats.safetensors");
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
    assert_matches!(mixed, Err(Error::Shape(_)));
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
    assert_matches!(added, Err(Error::Shape(m)) if m.contains("w1.scale"));
    // Read in memory, it is refused as well; its other parts are read.
    let in_memory = SourceReader::new(
        Arc::clone(&catalog),
        Checkpoint::read(mirror.path()).unwrap(),
    );
    let key = ExpertKey {
        layer: 0,
        expert: 0,
    };
    assert_matches!(in_memory.read(key, 1), Err(Error::Shape(m)) if m.contains("w1.scale"));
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
    .flat_map(|&v| half::bf16::from_f32(v).to_le_bytes())
    .collect();
    assert_eq!(out, want);
    // Planes of other rows aren't a table.
    let other = DiskRows::open(dir.path(), &["layers.0.attn.wq_a.scale".into()], reading).unwrap();
    assert!(ScaledRows::new(plane("weight"), other).is_err());
}
