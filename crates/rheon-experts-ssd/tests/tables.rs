//! Rows of a table in shards, read past the system's cache.

#![cfg(unix)]

use std::{assert_matches, collections::BTreeMap, fs, io, path::PathBuf};

use rheon_core::{DType, GatherRows as _, TableRows, TensorDesc, TensorView};
use rheon_experts_ssd::{DiskRows, GatherError, Reading, TableError};
use rheon_testing::cause;
use rheon_weights_safetensors::write;

/// Bytes of a row: 64 `bf16` values.
const ROW: usize = 128;

/// A fresh folder for one test, removed when dropped.
struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("rheon-tables-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// The bytes of matrix row `row`.
fn row(row: u64) -> Vec<u8> {
    (0..ROW)
        .map(|i| u8::try_from((row * 31 + i as u64 * 7) % 251).unwrap())
        .collect()
}

/// Shards of `rows` rows each, each in a file of its own beside another tensor; their names.
fn shards(folder: &Folder, rows: &[u64]) -> Vec<String> {
    let mut first = 0;
    let mut names = Vec::new();
    for (i, &n) in rows.iter().enumerate() {
        let bytes: Vec<u8> = (first..first + n).flat_map(row).collect();
        let name = format!("table.shard_{i}.weight");
        let other = vec![9_u8; 40];
        let tensors = [
            (
                name.as_str(),
                TensorView::new(
                    TensorDesc::new(DType::BF16, [usize::try_from(n).unwrap(), ROW / 2]),
                    &bytes,
                )
                .unwrap(),
            ),
            (
                "other",
                TensorView::new(TensorDesc::new(DType::U8, [40]), &other).unwrap(),
            ),
        ];
        let mut renamed = tensors.to_vec();
        let other_name = format!("other_{i}");
        renamed[1].0 = &other_name;
        fs::write(
            folder.0.join(format!("part-{i}.safetensors")),
            write(renamed, &BTreeMap::new()).unwrap(),
        )
        .unwrap();
        names.push(name);
        first += n;
    }
    names
}

/// Rows `ids` of `table`, through the contract.
fn gathered(table: &impl TableRows, ids: &[u64]) -> Vec<u8> {
    let (dtype, width) = table.values();
    let mut out = vec![0; ids.len() * width * dtype.size_bytes()];
    table.gather(ids).unwrap().finish(&mut out).unwrap();
    out
}

fn want(ids: &[u64]) -> Vec<u8> {
    ids.iter().flat_map(|&id| row(id)).collect()
}

#[test]
fn rows_are_read_across_shards_of_any_length_with_any_window() {
    let folder = Folder::new("read");
    // The last shard is short.
    let names = shards(&folder, &[100, 100, 37]);
    let ids = [0, 99, 100, 101, 199, 200, 236, 5, 99, 5, 150];
    for (window, threads) in [(ROW, 1), (4096, 4), (16384, 16), (64, 2)] {
        let table = DiskRows::open(
            &folder.0,
            &names,
            Reading {
                window,
                threads,
                budget: 0,
            },
        )
        .unwrap();
        assert_eq!((table.rows(), table.row_bytes()), (237, ROW));
        assert!(gathered(&table, &[]).is_empty(), "no ids, no bytes");
        assert_eq!(
            gathered(&table, &ids),
            want(&ids),
            "window {window}, {threads} threads"
        );
    }
}

#[test]
fn rows_in_memory_are_not_read_again_and_a_small_budget_keeps_bytes() {
    let folder = Folder::new("cache");
    let names = shards(&folder, &[64, 64]);
    let ids: Vec<u64> = (0..40).map(|i| (i * 7) % 128).collect();
    // A budget of 10 rows, less than a gather's.
    let table = DiskRows::open(
        &folder.0,
        &names,
        Reading {
            window: 4096,
            threads: 4,
            budget: 10 * ROW,
        },
    )
    .unwrap();
    for _ in 0..3 {
        assert_eq!(gathered(&table, &ids), want(&ids));
    }
    let table = DiskRows::open(
        &folder.0,
        &names,
        Reading {
            window: ROW,
            threads: 4,
            budget: 1 << 20,
        },
    )
    .unwrap();
    assert_eq!(gathered(&table, &ids), want(&ids));
    let read = table.bytes_read();
    assert_eq!(gathered(&table, &ids), want(&ids));
    assert_eq!(table.bytes_read(), read, "all were in memory");
}

#[test]
fn rows_past_the_table_and_failing_reads_fail() {
    let folder = Folder::new("fail");
    let names = shards(&folder, &[10, 10]);
    let table = DiskRows::open(
        &folder.0,
        &names,
        Reading {
            window: 4096,
            threads: 2,
            budget: 0,
        },
    )
    .unwrap();
    assert!(table.gather(&[20]).is_err());
    let mut short = vec![0; ROW];
    assert!(
        table.gather(&[1, 2]).unwrap().finish(&mut short).is_err(),
        "too short an out"
    );
    // A shard cut short after it was opened.
    let file = fs::OpenOptions::new()
        .write(true)
        .open(folder.0.join("part-1.safetensors"))
        .unwrap();
    file.set_len(100).unwrap();
    let mut out = vec![0; ROW];
    let error = table.gather(&[15]).unwrap().finish(&mut out).unwrap_err();
    assert_matches!(
        cause::<GatherError>(&error),
        GatherError::Read { row: 15, .. }
    );
    assert_eq!(
        cause::<io::Error>(&error).kind(),
        io::ErrorKind::UnexpectedEof
    );
}

#[test]
fn shards_unlike_each_other_are_refused() {
    let folder = Folder::new("unlike");
    let names = shards(&folder, &[4, 4]);
    let bytes = vec![0_u8; 4 * 64];
    let odd = [(
        "odd",
        TensorView::new(TensorDesc::new(DType::F32, [4, 16]), &bytes).unwrap(),
    )];
    fs::write(
        folder.0.join("odd.safetensors"),
        write(odd, &BTreeMap::new()).unwrap(),
    )
    .unwrap();
    let reading = Reading {
        window: 4096,
        threads: 1,
        budget: 0,
    };
    let error = DiskRows::open(&folder.0, &[names[0].clone(), "odd".into()], reading).unwrap_err();
    assert_matches!(cause::<TableError>(&error),TableError::Incompatible{name,..} if name=="odd");
    let error = DiskRows::open(&folder.0, &["missing".into()], reading).unwrap_err();
    assert_matches!(cause::<TableError>(&error),TableError::Missing{name,path} if name=="missing" && path==&folder.0);
}

#[test]
fn the_cache_keeps_the_rows_last_asked_for() {
    let folder = Folder::new("recent");
    let names = shards(&folder, &[8]);
    let table = DiskRows::open(
        &folder.0,
        &names,
        Reading {
            window: ROW,
            threads: 2,
            budget: ROW,
        },
    )
    .unwrap();
    // Row 1 was asked for last, so it stays.
    assert_eq!(gathered(&table, &[2, 1]), want(&[2, 1]));
    assert_eq!(table.hits(), [0, 2]);
    assert_eq!(gathered(&table, &[1]), want(&[1]));
    assert_eq!(table.hits(), [1, 2]);
    assert_eq!(gathered(&table, &[2]), want(&[2]));
    assert_eq!(table.hits(), [1, 3]);
    // Row 2 is held; asked for after row 1, which is read, row 1 stays.
    assert_eq!(gathered(&table, &[2, 1]), want(&[2, 1]));
    assert_eq!(gathered(&table, &[1]), want(&[1]));
    assert_eq!(table.hits(), [3, 4]);
    // Row 1, held when a gather starts and dropped by another before it finishes, is kept again.
    let held = table.gather(&[1]).unwrap();
    assert_eq!(gathered(&table, &[2]), want(&[2]));
    let mut out = vec![0; ROW];
    held.finish(&mut out).unwrap();
    assert_eq!(out, want(&[1]));
    assert_eq!(table.hits(), [4, 5]);
    assert_eq!(gathered(&table, &[1]), want(&[1]));
    assert_eq!(table.hits(), [5, 5]);
}

#[test]
fn windows_too_large_and_rows_of_no_bytes_are_refused_and_empty_shards_kept() {
    let folder = Folder::new("sizes");
    let names = shards(&folder, &[3, 0, 2]);
    let huge = Reading {
        window: 1 << (usize::BITS - 1),
        threads: 1,
        budget: 0,
    };
    assert!(DiskRows::open(&folder.0, &names, huge).is_err());
    let table = DiskRows::open(
        &folder.0,
        &names,
        Reading {
            window: 4096,
            threads: 1,
            budget: 0,
        },
    )
    .unwrap();
    assert_eq!(gathered(&table, &[2, 3, 4]), want(&[2, 3, 4]));
    let empty = [(
        "flat",
        TensorView::new(TensorDesc::new(DType::BF16, [4, 0]), &[]).unwrap(),
    )];
    fs::write(
        folder.0.join("flat.safetensors"),
        write(empty, &BTreeMap::new()).unwrap(),
    )
    .unwrap();
    let reading = Reading {
        window: 4096,
        threads: 1,
        budget: 0,
    };
    assert!(DiskRows::open(&folder.0, &["flat".into()], reading).is_err());
}
