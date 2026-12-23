//! Contiguous copies of a checkpoint's experts: written beside it, checked and verified.

#![cfg(unix)]

use std::{
    assert_matches,
    collections::BTreeMap,
    env,
    fs::{self, File, OpenOptions},
    io,
    os::unix::fs::FileExt as _,
    path::{Path, PathBuf},
    process,
    sync::{Arc, OnceLock},
    thread,
    time::Duration,
};

use rheon_core::{DType, Dense, Error, ExpertCatalog, ExpertKey, TensorDesc, TensorView};
use rheon_experts::{Home, Stacked, Stacks, Ways};
use rheon_experts_ssd::{
    Contiguous, Safetensors, Source as Opened,
    contiguous::{
        self, ALIGNMENT, CopyError, MANIFEST, ManifestError, Progress, VerificationError,
        WeightsError, Writing,
    },
};
use rheon_testing::cause;
use rheon_weights_safetensors::{
    Checkpoint, Error as FileError, Laid, Places, PublishError, Streaming, write,
};
use sha2::{Digest as _, Sha256};

mod common;

use common::{Experts, SHAPES, Source, TempDir, catalog, key, record, tensor};

/// A copy's destination in `dir`.
fn dest(dir: &TempDir) -> PathBuf {
    dir.path().join("copy")
}

/// Experts 0 and 1, in a folder of their own beside which copies go.
fn checkpoint(name: &str) -> (TempDir, PathBuf) {
    let dir = TempDir::new(name);
    let source = dir.path().join("checkpoint");
    fs::create_dir(&source).unwrap();
    let put = TempDir(source.clone());
    put.put("a.safetensors", &[(0, 0, None), (0, 1, None), (1, 0, None)]);
    put.put("b.safetensors", &[(1, 1, None)]);
    // Not removed by `put`'s drop: the folder is `dir`'s.
    std::mem::forget(put);
    (dir, source)
}

#[test]
fn a_copy_holds_each_record_at_an_aligned_start_and_reads_back_as_safetensors() {
    let (dir, source) = checkpoint("round");
    let catalog = catalog();
    let dest = dest(&dir);
    let manifest = contiguous::write(
        &catalog,
        &source,
        &Ways::default(),
        &dest,
        &Writing::default(),
    )
    .unwrap();
    assert_eq!(manifest.experts, [[0, 0], [0, 1]]);
    assert_eq!(manifest.source.len(), 2);
    assert_eq!(staged(&dir), Vec::<String>::new());

    // rheon's reader: every expert tensor as the source's, and padding where the layout has gaps.
    let copy = Checkpoint::read(&dest).unwrap();
    for e in 0..2 {
        for m in 0..2 {
            let (name, shape, bytes) = tensor(e, m);
            let view = copy.get(&name).unwrap();
            assert_eq!((view.desc(), view.bytes()), (&shape, &bytes[..]));
        }
    }
    assert!(
        copy.names()
            .any(|name| name.starts_with("__rheon_padding__."))
    );

    // An independent reader.
    for shard in &manifest.shards {
        let bytes = fs::read(dest.join(&shard.name)).unwrap();
        let file = safetensors::SafeTensors::deserialize(&bytes).unwrap();
        for e in 0..2 {
            for m in 0..2 {
                let (name, _, own) = tensor(e, m);
                assert_eq!(file.tensor(&name).unwrap().data(), &own[..]);
            }
        }
    }

    // Each record whole, at a multiple of the alignment, its bytes the canonical record's.
    let checked = contiguous::check(&dest, &catalog).unwrap();
    let places = Places::read(&dest).unwrap();
    for e in 0..2 {
        let held = checked.records[&key(e.into())];
        assert!(held.start.is_multiple_of(ALIGNMENT));
        let want = record(&catalog, e);
        let mut got = vec![0; want.len()];
        let file = File::open(dest.join(&places.files()[held.file])).unwrap();
        file.read_exact_at(&mut got, held.start).unwrap();
        assert_eq!(got, want);
    }
    contiguous::verify(&dest, &catalog, &source, &Ways::default()).unwrap();
}

#[test]
fn records_of_a_small_shard_size_go_to_shards_of_their_own() {
    let (dir, source) = checkpoint("shards");
    let catalog = catalog();
    let writing = Writing {
        experts: Some(vec![key(1), key(0)]),
        shard_bytes: 1,
        ..Writing::default()
    };
    let dest = dest(&dir);
    let manifest = contiguous::write(&catalog, &source, &Ways::default(), &dest, &writing).unwrap();
    assert_eq!(manifest.shards.len(), 2);
    assert_eq!(manifest.experts, [[0, 0], [0, 1]]);
    contiguous::verify(&dest, &catalog, &source, &Ways::default()).unwrap();
}

/// A checkpoint in `dir/name` whose experts' tensors are slices of two stacked ones: its catalog, its folder and how it may keep them.
fn stacked(dir: &TempDir) -> (Arc<ExpertCatalog<Experts>>, PathBuf, Ways) {
    let stacks = Stacks::new("experts", "switch");
    let stacked = |m: usize| {
        let bytes: Vec<u8> = (0..3).flat_map(|e| tensor(e, m).2).collect();
        let [rows, cols] = SHAPES[m];
        let name = format!("switch.{}.weight", ["a", "b"][m]);
        (name, TensorDesc::new(DType::U8, [3, rows, cols]), bytes)
    };
    let tensors = [stacked(0), stacked(1)];
    let source = Stacked {
        source: Source(
            (tensors.iter())
                .map(|(name, desc, bytes)| (name.clone(), (desc.clone(), bytes.clone())))
                .collect(),
        ),
        stacks: stacks.clone(),
    };
    let names: Vec<Vec<String>> = (0..3)
        .map(|e| vec![format!("experts.{e}.a"), format!("experts.{e}.b")])
        .collect();
    let mut catalog = ExpertCatalog::<Experts>::default();
    catalog.add(&Dense, &source, 0, (), &names).unwrap();
    let catalog = Arc::new(catalog);

    let from = dir.path().join("checkpoint");
    fs::create_dir(&from).unwrap();
    let views = (tensors.iter())
        .map(|(name, desc, bytes)| (name.as_str(), TensorView::new(desc.clone(), bytes).unwrap()));
    fs::write(
        from.join("s.safetensors"),
        write(views, &BTreeMap::new()).unwrap(),
    )
    .unwrap();
    (catalog, from, stacks.into())
}

#[test]
fn a_stacked_checkpoint_is_copied_under_each_experts_own_names() {
    let dir = TempDir::new("copy-stacked");
    let (catalog, from, stacks) = stacked(&dir);
    let dest = dest(&dir);
    let manifest = contiguous::write(&catalog, &from, &stacks, &dest, &Writing::default()).unwrap();
    assert_eq!(manifest.experts.len(), 3);
    let copy = Checkpoint::read(&dest).unwrap();
    for e in 0..3u8 {
        for m in 0..2 {
            let name = format!("experts.{e}.{}.weight", ["a", "b"][m]);
            assert_eq!(copy.get(&name).unwrap().bytes(), &tensor(e, m).2[..]);
        }
    }
    assert!(copy.get("switch.a.weight").is_none());
    contiguous::check(&dest, &catalog).unwrap();
    // Verified through the stacks; not without them.
    contiguous::verify(&dest, &catalog, &from, &stacks).unwrap();
    assert!(contiguous::verify(&dest, &catalog, &from, &Ways::default()).is_err());
}

#[test]
fn a_tensor_named_like_padding_is_refused() {
    let names = [vec!["__rheon_padding__.e0a".to_owned(), "e0b".to_owned()]];
    let all = [
        (
            "__rheon_padding__.e0a.weight".to_owned(),
            tensor(0, 0).1,
            tensor(0, 0).2,
        ),
        tensor(0, 1),
    ];
    let source = Source(
        (all.iter())
            .map(|(name, desc, bytes)| (name.clone(), (desc.clone(), bytes.clone())))
            .collect(),
    );
    let mut catalog = ExpertCatalog::<Experts>::default();
    catalog.add(&Dense, &source, 0, (), &names).unwrap();
    let catalog = Arc::new(catalog);
    let dir = TempDir::new("copy-collide");
    let from = dir.path().join("checkpoint");
    fs::create_dir(&from).unwrap();
    let views = (all.iter())
        .map(|(name, desc, bytes)| (name.as_str(), TensorView::new(desc.clone(), bytes).unwrap()));
    fs::write(
        from.join("a.safetensors"),
        write(views, &BTreeMap::new()).unwrap(),
    )
    .unwrap();
    let got = contiguous::write(
        &catalog,
        &from,
        &Ways::default(),
        &dest(&dir),
        &Writing::default(),
    );
    assert_matches!(
        cause::<CopyError>(&got.unwrap_err()),
        CopyError::Reserved { .. }
    );
    assert!(!dest(&dir).exists());
    assert_eq!(staged(&dir), Vec::<String>::new());
}

/// Rewrites the manifest of the copy at `dest` with `change`.
fn change_manifest(dest: &Path, change: impl FnOnce(&mut serde_json::Value)) {
    let path = dest.join(MANIFEST);
    let mut json: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    change(&mut json);
    fs::write(path, serde_json::to_vec(&json).unwrap()).unwrap();
}

#[test]
fn a_manifest_unlike_its_copy_is_refused() {
    let (dir, source) = checkpoint("manifests");
    let catalog = catalog();
    let dest = dest(&dir);
    contiguous::write(
        &catalog,
        &source,
        &Ways::default(),
        &dest,
        &Writing::default(),
    )
    .unwrap();
    let saved = fs::read(dest.join(MANIFEST)).unwrap();
    let refused = || {
        let error = contiguous::check(&dest, &catalog).expect_err("invalid manifest");
        fs::write(dest.join(MANIFEST), &saved).unwrap();
        error
    };
    change_manifest(&dest, |json| json["version"] = 3.into());
    assert_matches!(
        cause::<ManifestError>(&refused()),
        ManifestError::Version { version: 3 }
    );
    change_manifest(&dest, |json| json["version"] = 2.into());
    assert_matches!(cause::<ManifestError>(&refused()),ManifestError::Encodings{version:2,encodings} if encodings.is_empty());
    change_manifest(&dest, |json| json["codec"] = "zstd".into());
    assert_matches!(cause::<ManifestError>(&refused()),ManifestError::Codec{codec} if codec=="zstd");
    // A declared expert that is missing.
    change_manifest(&dest, |json| {
        json["experts"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!([0, 2]));
        let record = serde_json::json!({"layer": 0, "expert": 2, "sha256": "00"});
        if let Some(records) = json.get_mut("records").and_then(|r| r.as_array_mut()) {
            records.push(record);
        }
    });
    assert_matches!(
        cause::<VerificationError>(&refused()),
        VerificationError::Experts
    );
    // One its shards hold, left out.
    change_manifest(&dest, |json| {
        json["experts"].as_array_mut().unwrap().pop();
        if let Some(records) = json.get_mut("records").and_then(|r| r.as_array_mut()) {
            records.pop();
        }
    });
    assert_matches!(
        cause::<VerificationError>(&refused()),
        VerificationError::Experts
    );
    change_manifest(&dest, |json| json["shards"][0]["len"] = 1.into());
    assert_matches!(
        cause::<VerificationError>(&refused()),
        VerificationError::Shard { .. }
    );
    contiguous::check(&dest, &catalog).unwrap();
}

#[test]
fn a_payload_changed_in_place_passes_check_and_fails_verify() {
    let (dir, source) = checkpoint("payload");
    let catalog = catalog();
    let dest = dest(&dir);
    contiguous::write(
        &catalog,
        &source,
        &Ways::default(),
        &dest,
        &Writing::default(),
    )
    .unwrap();
    let flip = |path: &Path, at: u64| {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(path)
            .unwrap();
        let mut byte = [0];
        file.read_exact_at(&mut byte, at).unwrap();
        file.write_all_at(&[byte[0] ^ 0xFF], at).unwrap();
    };
    // In the copy: a byte of expert 1's record.
    let checked = contiguous::check(&dest, &catalog).unwrap();
    let held = checked.records[&key(1)];
    let shard = dest.join(&Places::read(&dest).unwrap().files()[held.file]);
    flip(&shard, held.start + 1);
    contiguous::check(&dest, &catalog).unwrap();
    assert_matches!(contiguous::verify(&dest, &catalog, &source, &Ways::default()), Err(ref error) if matches!(cause::<VerificationError>(error), VerificationError::Changed {..}));
    flip(&shard, held.start + 1);
    contiguous::verify(&dest, &catalog, &source, &Ways::default()).unwrap();
    // In the source: its last byte.
    let last = source.join("b.safetensors");
    flip(&last, fs::metadata(&last).unwrap().len() - 1);
    contiguous::check(&dest, &catalog).unwrap();
    assert_matches!(contiguous::verify(&dest, &catalog, &source, &Ways::default()), Err(ref error) if matches!(cause::<VerificationError>(error), VerificationError::Changed {..}));
}

#[test]
fn an_existing_destination_is_refused_and_left_alone() {
    let (dir, source) = checkpoint("existing");
    let catalog = catalog();
    let dest = dest(&dir);
    contiguous::write(
        &catalog,
        &source,
        &Ways::default(),
        &dest,
        &Writing::default(),
    )
    .unwrap();
    let before = fs::read(dest.join(MANIFEST)).unwrap();
    // As after a run that died once it had published.
    let got = contiguous::write(
        &catalog,
        &source,
        &Ways::default(),
        &dest,
        &Writing::default(),
    );
    assert_matches!(got, Err(e) if matches!(cause::<FileError>(&e),FileError::Publish(PublishError::Exists(_))));
    assert_eq!(fs::read(dest.join(MANIFEST)).unwrap(), before);
}

#[test]
fn a_staging_folder_left_behind_is_removed_by_the_next_run() {
    let (dir, source) = checkpoint("left");
    let catalog = catalog();
    let dest = dest(&dir);
    // As a run that died before publishing leaves it: a staging folder with part of a shard, named in the lock file.
    let staging = dir.path().join(".copy.staging.1-2-3");
    fs::create_dir(&staging).unwrap();
    fs::write(staging.join(".rheon-copy"), "1-2-3").unwrap();
    fs::write(
        staging.join("experts-00001-of-00001.safetensors"),
        [1, 2, 3],
    )
    .unwrap();
    fs::write(dir.path().join(".copy.lock"), "staging 1-2-3\n").unwrap();
    assert!(!dest.exists());
    contiguous::write(
        &catalog,
        &source,
        &Ways::default(),
        &dest,
        &Writing::default(),
    )
    .unwrap();
    assert!(!staging.exists());
    assert_eq!(staged(&dir), Vec::<String>::new());
    contiguous::verify(&dest, &catalog, &source, &Ways::default()).unwrap();
}

/// The staging folders beside the copy in `dir`.
fn staged(dir: &TempDir) -> Vec<String> {
    let names = fs::read_dir(dir.path())
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap());
    names
        .filter(|name| name.starts_with(".copy.staging."))
        .collect()
}

#[test]
fn a_failed_run_removes_its_staging_folder() {
    let (dir, source) = checkpoint("failed");
    let catalog = catalog();
    let writing = Writing {
        experts: Some(vec![key(2)]),
        ..Writing::default()
    };
    let got = contiguous::write(&catalog, &source, &Ways::default(), &dest(&dir), &writing);
    assert_matches!(
        cause::<CopyError>(&got.unwrap_err()),
        CopyError::Missing { .. }
    );
    assert!(!dest(&dir).exists());
    assert_eq!(staged(&dir), Vec::<String>::new());
}

#[test]
fn a_second_run_for_one_destination_waits_for_the_first() {
    let (dir, source) = checkpoint("waits");
    let catalog = catalog();
    let dest = dest(&dir);
    // The first run's lock.
    let lock = File::create(dir.path().join(".copy.lock")).unwrap();
    lock.lock().unwrap();
    let second = {
        let (catalog, source, dest) = (Arc::clone(&catalog), source.clone(), dest.clone());
        thread::spawn(move || {
            contiguous::write(
                &catalog,
                &source,
                &Ways::default(),
                &dest,
                &Writing::default(),
            )
        })
    };
    thread::sleep(Duration::from_millis(300));
    assert!(!second.is_finished());
    assert!(!dest.exists());
    assert_eq!(staged(&dir), Vec::<String>::new());
    drop(lock);
    second.join().unwrap().unwrap();
    contiguous::verify(&dest, &catalog, &source, &Ways::default()).unwrap();
}

#[test]
fn a_copy_of_some_experts_holds_those_alone() {
    let (dir, source) = checkpoint("subset");
    let catalog = catalog();
    let writing = Writing {
        experts: Some(vec![key(1)]),
        ..Writing::default()
    };
    let dest = dest(&dir);
    let manifest = contiguous::write(&catalog, &source, &Ways::default(), &dest, &writing).unwrap();
    assert_eq!(manifest.experts, [[0, 1]]);
    let checked = contiguous::check(&dest, &catalog).unwrap();
    assert_eq!(
        checked.records.keys().copied().collect::<Vec<_>>(),
        [ExpertKey {
            layer: 0,
            expert: 1
        }]
    );
}

#[test]
fn folders_this_tool_did_not_make_are_kept() {
    let (dir, source) = checkpoint("unowned");
    let catalog = catalog();
    // Named like a staging folder, but not named in the lock file.
    let other = dir.path().join(".copy.staging.9-9");
    fs::create_dir(&other).unwrap();
    fs::write(other.join("keep"), [7]).unwrap();
    contiguous::write(
        &catalog,
        &source,
        &Ways::default(),
        &dest(&dir),
        &Writing::default(),
    )
    .unwrap();
    assert_eq!(fs::read(other.join("keep")).unwrap(), [7]);
    // A checkpoint where the lock file says a dead writer staged is refused, and kept.
    let inside = TempDir::new("unowned-source");
    let staged_source = inside.path().join(".copy.staging.1-2-3");
    fs::rename(&source, &staged_source).unwrap();
    fs::write(inside.path().join(".copy.lock"), "staging 1-2-3\n").unwrap();
    let got = contiguous::write(
        &catalog,
        &staged_source,
        &Ways::default(),
        &inside.path().join("copy"),
        &Writing::default(),
    );
    assert_matches!(got, Err(e) if matches!(cause::<FileError>(&e),FileError::Publish(PublishError::Inside(_))));
    assert!(staged_source.join("a.safetensors").exists());
}

#[test]
fn a_shard_left_out_of_the_manifest_and_index_is_refused() {
    let (dir, source) = checkpoint("omitted");
    let catalog = catalog();
    let dest = dest(&dir);
    let writing = Writing {
        shard_bytes: 1,
        ..Writing::default()
    };
    contiguous::write(&catalog, &source, &Ways::default(), &dest, &writing).unwrap();
    // The second shard, expert 1's, is dropped from both, but stays on disk.
    let dropped = contiguous::manifest(&dest).unwrap().shards[1].name.clone();
    change_manifest(&dest, |json| {
        for list in ["shards", "experts", "records"] {
            if let Some(list) = json.get_mut(list).and_then(|l| l.as_array_mut()) {
                list.pop();
            }
        }
    });
    let path = dest.join("model.safetensors.index.json");
    let mut index: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    index["weight_map"]
        .as_object_mut()
        .unwrap()
        .retain(|_, file| *file != dropped);
    fs::write(&path, serde_json::to_vec(&index).unwrap()).unwrap();
    let got = contiguous::check(&dest, &catalog);
    assert_matches!(
        cause::<VerificationError>(&got.unwrap_err()),
        VerificationError::Shards
    );
}

/// Rewrites file `name` of the copy at `dest` with `bytes`, and its manifest and index to match: as if the copy were written so.
fn rewrite_shard(
    dest: &Path,
    name: &str,
    bytes: &[u8],
    index: impl FnOnce(&mut serde_json::Value),
) {
    fs::write(dest.join(name), bytes).unwrap();
    let header_len = usize::try_from(u64::from_le_bytes(bytes[..8].try_into().unwrap())).unwrap();
    let hex = |b: &[u8]| format!("{:x}", Sha256::digest(b));
    change_manifest(dest, |json| {
        let shard = (json["shards"].as_array_mut().unwrap().iter_mut())
            .find(|s| s["name"] == name)
            .unwrap();
        shard["len"] = bytes.len().into();
        shard["header"] = hex(&bytes[8..8 + header_len]).into();
        if shard.get("sha256").is_some() {
            shard["sha256"] = hex(bytes).into();
        }
    });
    let path = dest.join("model.safetensors.index.json");
    let mut json: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    index(&mut json);
    fs::write(path, serde_json::to_vec(&json).unwrap()).unwrap();
}

#[test]
fn an_experts_tensors_out_of_their_layouts_order_are_refused_not_a_panic() {
    let (dir, source) = checkpoint("reversed");
    let catalog = catalog();
    let dest = dest(&dir);
    let writing = Writing {
        experts: Some(vec![key(0)]),
        ..Writing::default()
    };
    contiguous::write(&catalog, &source, &Ways::default(), &dest, &writing).unwrap();
    // Expert 0's second tensor first, then its first: each where the other belongs.
    let ([a, b], [ra, rb]) = ([0, 1].map(|m| tensor(0, m)), [0, 1].map(|m| tensor(0, m).2));
    let laid = [
        Laid::new(b.0.clone(), &b.1, 0..rb.len() as u64),
        Laid::new(
            a.0.clone(),
            &a.1,
            rb.len() as u64..(rb.len() + ra.len()) as u64,
        ),
    ];
    let mut file = Streaming::new(Vec::new(), &laid, &BTreeMap::new(), ALIGNMENT).unwrap();
    file.write(&rb).unwrap();
    file.write(&ra).unwrap();
    let bytes = file.finish().unwrap();
    let name = contiguous::manifest(&dest).unwrap().shards[0].name.clone();
    rewrite_shard(&dest, &name, &bytes, |json| {
        let map = serde_json::json!({ a.0.clone(): name.clone(), b.0.clone(): name.clone() });
        json["weight_map"] = map;
    });
    let got = contiguous::check(&dest, &catalog);
    assert_matches!(
        cause::<VerificationError>(&got.unwrap_err()),
        VerificationError::Layout { .. }
    );
}

/// A copy of some experts whose shard also holds, after its records, a zeroed tensor of a type rheon doesn't read, under the name of
/// an expert it left out: no record of its own claims it, so it is refused, not taken for padding.
#[test]
fn a_tensor_named_for_an_expert_left_out_is_refused() {
    let (dir, source) = checkpoint("claimed");
    let catalog = catalog();
    let dest = dest(&dir);
    let writing = Writing {
        experts: Some(vec![key(1)]),
        ..Writing::default()
    };
    contiguous::write(&catalog, &source, &Ways::default(), &dest, &writing).unwrap();
    contiguous::verify(&dest, &catalog, &source, &Ways::default()).unwrap();
    let name = contiguous::manifest(&dest).unwrap().shards[0].name.clone();
    let bytes = fs::read(dest.join(&name)).unwrap();
    let start = 8 + u64::from_le_bytes(bytes[..8].try_into().unwrap());
    let places = Places::read(&dest).unwrap();
    let mut laid: Vec<Laid> = (places.tensors())
        .map(|(tensor, _)| {
            let place = places.get(tensor).unwrap();
            Laid::new(
                tensor,
                place.desc,
                place.range.start - start..place.range.end - start,
            )
        })
        .collect();
    laid.sort_by_key(|laid| laid.range.start);
    let data = &bytes[usize::try_from(start).unwrap()..];
    let end = data.len() as u64;
    let left_out = tensor(0, 0).0;
    laid.push(Laid {
        name: left_out.clone(),
        dtype: "I64".into(),
        shape: vec![1],
        range: end..end + 8,
    });
    let mut file = Streaming::new(Vec::new(), &laid, &BTreeMap::new(), ALIGNMENT).unwrap();
    file.write(data).unwrap();
    file.write(&[0; 8]).unwrap();
    rewrite_shard(&dest, &name, &file.finish().unwrap(), |json| {
        json["weight_map"][&left_out] = name.clone().into();
    });
    contiguous::check(&dest, &catalog).unwrap();
    let got = contiguous::verify(&dest, &catalog, &source, &Ways::default());
    assert_matches!(
        cause::<VerificationError>(&got.unwrap_err()),
        VerificationError::Unclaimed { .. }
    );
}

#[test]
fn a_repeated_shard_or_an_index_unlike_the_headers_is_refused() {
    let (dir, source) = checkpoint("index");
    let catalog = catalog();
    let dest = dest(&dir);
    contiguous::write(
        &catalog,
        &source,
        &Ways::default(),
        &dest,
        &Writing::default(),
    )
    .unwrap();
    let saved = fs::read(dest.join(MANIFEST)).unwrap();
    change_manifest(&dest, |json| {
        let first = json["shards"][0].clone();
        json["shards"].as_array_mut().unwrap().push(first);
    });
    let got = contiguous::check(&dest, &catalog);
    assert_matches!(
        cause::<VerificationError>(&got.unwrap_err()),
        VerificationError::Shards
    );
    fs::write(dest.join(MANIFEST), &saved).unwrap();
    let path = dest.join("model.safetensors.index.json");
    let index = fs::read(&path).unwrap();
    let mut json: serde_json::Value = serde_json::from_slice(&index).unwrap();
    json["weight_map"]
        .as_object_mut()
        .unwrap()
        .remove("e0a.weight");
    fs::write(&path, serde_json::to_vec(&json).unwrap()).unwrap();
    let got = contiguous::check(&dest, &catalog);
    assert_matches!(
        cause::<VerificationError>(&got.unwrap_err()),
        VerificationError::Index
    );
    fs::write(&path, index).unwrap();
    contiguous::check(&dest, &catalog).unwrap();
}

/// The destination a hook makes, as if another writer published there meanwhile.
static IN_THE_WAY: OnceLock<PathBuf> = OnceLock::new();

#[test]
fn a_rename_that_fails_leaves_no_staging_folder_and_what_is_there_untouched() {
    let (dir, source) = checkpoint("rename");
    let catalog = catalog();
    let dest = dest(&dir);
    IN_THE_WAY.set(dest.clone()).unwrap();
    let writing = Writing {
        progress: Some(|at| {
            if at == Progress::Publishing {
                let dest = IN_THE_WAY.get().unwrap();
                fs::create_dir(dest).unwrap();
                fs::write(dest.join("theirs"), [9]).unwrap();
            }
        }),
        ..Writing::default()
    };
    let got = contiguous::write(&catalog, &source, &Ways::default(), &dest, &writing);
    assert_matches!(got,Err(e) if matches!(cause::<FileError>(&e),FileError::File {path,source} if path == &dest && matches!(**source, FileError::Io(_))));
    assert_eq!(staged(&dir), Vec::<String>::new());
    assert_eq!(fs::read(dest.join("theirs")).unwrap(), [9]);
}

/// The stage at which [`a_writer`] dies, if it is run as a child of a test: `staged`, `publishing` or `published`.
const DIE_AT: &str = "RHEON_COPY_DIE_AT";
/// The checkpoint and destination [`a_writer`] copies, if it is run as a child of a test.
const COPYING: &str = "RHEON_COPY_CHILD";

/// Not a test of its own: as a child process of the tests below, it writes a copy, dying where they say. Exits 3 if the
/// destination existed.
#[test]
fn a_writer() {
    let Some(copying) = env::var_os(COPYING) else {
        return;
    };
    let copying = PathBuf::from(copying);
    let (source, dest) = (copying.join("checkpoint"), copying.join("copy"));
    let progress: fn(Progress) = match env::var(DIE_AT).as_deref() {
        Ok("naming") => |at| {
            if at == Progress::Naming {
                process::abort();
            }
        },
        Ok("staged") => |at| {
            if at == Progress::Staged {
                process::abort();
            }
        },
        Ok("publishing") => |at| {
            if at == Progress::Publishing {
                process::abort();
            }
        },
        Ok("published") => |at| {
            if at == Progress::Published {
                process::abort();
            }
        },
        _ => |_| {},
    };
    let writing = Writing {
        progress: Some(progress),
        ..Writing::default()
    };
    match contiguous::write(&catalog(), &source, &Ways::default(), &dest, &writing) {
        Ok(_) => {}
        Err(e)
            if matches!(
                cause::<FileError>(&e),
                FileError::Publish(PublishError::Exists(_))
            ) =>
        {
            process::exit(3)
        }
        Err(error) => panic!("{error}"),
    }
}

/// [`a_writer`] as a child process copying the checkpoint in `dir`, dying at `die_at` if given.
fn writer(dir: &Path, die_at: Option<&str>) -> process::Child {
    let mut command = process::Command::new(env::current_exe().unwrap());
    command
        .args(["--exact", "a_writer", "--nocapture"])
        .env(COPYING, dir);
    if let Some(die_at) = die_at {
        command.env(DIE_AT, die_at);
    }
    command
        .stdout(process::Stdio::null())
        .stderr(process::Stdio::null());
    command.spawn().unwrap()
}

#[test]
fn a_writer_killed_before_publishing_leaves_no_destination_and_the_next_run_copies() {
    // Just after its staging folder is made, and once all is written.
    for die_at in ["staged", "publishing"] {
        let (dir, source) = checkpoint(&format!("killed-{die_at}"));
        let status = writer(dir.path(), Some(die_at)).wait().unwrap();
        assert!(!status.success());
        let dest = dest(&dir);
        assert!(!dest.exists());
        assert_eq!(staged(&dir).len(), 1, "{die_at}");
        let status = writer(dir.path(), None).wait().unwrap();
        assert!(status.success());
        assert_eq!(staged(&dir), Vec::<String>::new());
        contiguous::verify(&dest, &catalog(), &source, &Ways::default()).unwrap();
    }
}

#[test]
fn a_writer_killed_after_publishing_leaves_the_copy_whole_and_the_next_run_refuses_it() {
    let (dir, source) = checkpoint("killed-after");
    let status = writer(dir.path(), Some("published")).wait().unwrap();
    assert!(!status.success());
    let dest = dest(&dir);
    contiguous::verify(&dest, &catalog(), &source, &Ways::default()).unwrap();
    assert_eq!(staged(&dir), Vec::<String>::new());
    assert_eq!(writer(dir.path(), None).wait().unwrap().code(), Some(3));
}

#[test]
fn two_writers_at_once_for_one_destination_make_one_copy() {
    let (dir, source) = checkpoint("two-writers");
    let (one, other) = (writer(dir.path(), None), writer(dir.path(), None));
    let mut codes = [one, other].map(|mut child| child.wait().unwrap().code());
    codes.sort_unstable();
    assert_eq!(codes, [Some(0), Some(3)]);
    contiguous::verify(&dest(&dir), &catalog(), &source, &Ways::default()).unwrap();
}

#[test]
fn what_the_lock_file_names_is_kept_unless_this_tool_made_it() {
    let (dir, source) = checkpoint("named");
    let catalog = catalog();
    let lock = dir.path().join(".copy.lock");
    let named = dir.path().join(".copy.staging.1-2-3");
    // A published copy, its marker another run's; a file; a link to nowhere.
    let dest = dest(&dir);
    contiguous::write(
        &catalog,
        &source,
        &Ways::default(),
        &dest,
        &Writing::default(),
    )
    .unwrap();
    fs::rename(&dest, &named).unwrap();
    fs::write(&lock, "staging 1-2-3\n").unwrap();
    contiguous::write(
        &catalog,
        &source,
        &Ways::default(),
        &dest,
        &Writing::default(),
    )
    .unwrap();
    contiguous::check(&named, &catalog).unwrap();
    fs::remove_dir_all(&named).unwrap();
    fs::remove_dir_all(&dest).unwrap();
    fs::write(&named, [5]).unwrap();
    fs::write(&lock, "staging 1-2-3\n").unwrap();
    contiguous::write(
        &catalog,
        &source,
        &Ways::default(),
        &dest,
        &Writing::default(),
    )
    .unwrap();
    assert_eq!(fs::read(&named).unwrap(), [5]);
    fs::remove_file(&named).unwrap();
    fs::remove_dir_all(&dest).unwrap();
    std::os::unix::fs::symlink(dir.path().join("nowhere"), &named).unwrap();
    fs::write(&lock, "staging 1-2-3\n").unwrap();
    contiguous::write(
        &catalog,
        &source,
        &Ways::default(),
        &dest,
        &Writing::default(),
    )
    .unwrap();
    assert!(
        fs::symlink_metadata(&named)
            .unwrap()
            .file_type()
            .is_symlink()
    );
}

#[test]
fn a_lock_file_this_tool_did_not_write_is_refused_and_kept() {
    let (dir, source) = checkpoint("lockfile");
    let catalog = catalog();
    let lock = dir.path().join(".copy.lock");
    fs::write(&lock, "someone's notes").unwrap();
    let got = contiguous::write(
        &catalog,
        &source,
        &Ways::default(),
        &dest(&dir),
        &Writing::default(),
    );
    assert_matches!(got, Err(e) if matches!(cause::<FileError>(&e),FileError::Publish(PublishError::Foreign(_))));
    assert_eq!(fs::read(&lock).unwrap(), b"someone's notes");
    // Nor is one that is a link: what it links to is left whole.
    fs::remove_file(&lock).unwrap();
    let target = source.join("a.safetensors");
    let before = fs::read(&target).unwrap();
    std::os::unix::fs::symlink(&target, &lock).unwrap();
    let got = contiguous::write(
        &catalog,
        &source,
        &Ways::default(),
        &dest(&dir),
        &Writing::default(),
    );
    assert!(got.is_err());
    assert_eq!(fs::read(&target).unwrap(), before);
}

#[test]
fn a_writer_killed_once_it_named_its_folder_leaves_nothing_and_the_next_run_copies() {
    let (dir, source) = checkpoint("killed-naming");
    let status = writer(dir.path(), Some("naming")).wait().unwrap();
    assert!(!status.success());
    assert_eq!(staged(&dir), Vec::<String>::new());
    assert!(writer(dir.path(), None).wait().unwrap().success());
    contiguous::verify(&dest(&dir), &catalog(), &source, &Ways::default()).unwrap();
}

#[test]
fn checksums_are_written_only_when_asked_for_and_all_or_none() {
    let (dir, source) = checkpoint("checksums");
    let catalog = catalog();
    let (plain, summed) = (dir.path().join("plain"), dir.path().join("summed"));
    let without = contiguous::write(
        &catalog,
        &source,
        &Ways::default(),
        &plain,
        &Writing::default(),
    )
    .unwrap();
    assert!(!without.checksummed());
    assert!(
        without
            .shards
            .iter()
            .chain(&without.source)
            .all(|sum| sum.sha256.is_none())
    );
    let writing = Writing {
        checksums: true,
        ..Writing::default()
    };
    let with = contiguous::write(&catalog, &source, &Ways::default(), &summed, &writing).unwrap();
    assert!(with.checksummed());
    assert!(
        with.shards
            .iter()
            .chain(&with.source)
            .all(|sum| sum.sha256.is_some())
    );
    assert_eq!(with.records.len(), with.experts.len());
    for dest in [&plain, &summed] {
        contiguous::verify(dest, &catalog, &source, &Ways::default()).unwrap();
    }
    // A manifest holding some of them is refused.
    change_manifest(&summed, |json| {
        json.as_object_mut().unwrap().remove("records");
    });
    let got = contiguous::check(&summed, &catalog);
    assert_matches!(
        cause::<ManifestError>(&got.unwrap_err()),
        ManifestError::Checksums
    );
}

#[test]
fn verify_without_checksums_compares_records_and_padding_with_the_source() {
    let (dir, source) = checkpoint("bytes");
    let catalog = catalog();
    let dest = dest(&dir);
    // Both experts in one shard, padding between them.
    contiguous::write(
        &catalog,
        &source,
        &Ways::default(),
        &dest,
        &Writing::default(),
    )
    .unwrap();
    let held = contiguous::check(&dest, &catalog).unwrap().records[&key(0)];
    let shard = dest.join(&contiguous::manifest(&dest).unwrap().shards[held.file].name);
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(&shard)
        .unwrap();
    let flip = |at: u64| {
        let mut byte = [0];
        file.read_exact_at(&mut byte, at).unwrap();
        file.write_all_at(&[byte[0] ^ 0xFF], at).unwrap();
    };
    let verify = || contiguous::verify(&dest, &catalog, &source, &Ways::default());
    // A record's byte, a byte of the gap inside it, one of the padding after it, and the next record's last: each fails, and
    // passes once put back.
    let size = catalog.layout(key(0)).unwrap().size() as u64;
    let end = fs::metadata(&shard).unwrap().len();
    for at in [held.start, held.start + 8, held.start + size, end - 1] {
        flip(at);
        assert_matches!(
            cause::<VerificationError>(&verify().unwrap_err()),
            VerificationError::Changed { .. },
            "{at}"
        );
        flip(at);
        verify().unwrap();
    }
}

#[test]
fn without_checksums_a_change_to_a_tensor_that_was_not_copied_is_not_seen() {
    let (dir, source) = checkpoint("unseen");
    let catalog = catalog();
    let dest = dest(&dir);
    let writing = Writing {
        experts: Some(vec![key(0)]),
        ..Writing::default()
    };
    contiguous::write(&catalog, &source, &Ways::default(), &dest, &writing).unwrap();
    // Expert 1's second tensor, the only one in the second file: its last byte.
    let last = source.join("b.safetensors");
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(&last)
        .unwrap();
    let end = fs::metadata(&last).unwrap().len() - 1;
    let mut byte = [0];
    file.read_exact_at(&mut byte, end).unwrap();
    file.write_all_at(&[byte[0] ^ 0xFF], end).unwrap();
    contiguous::verify(&dest, &catalog, &source, &Ways::default()).unwrap();
}

#[test]
fn any_number_of_threads_writes_the_same_copy() {
    let (dir, source) = checkpoint("threads");
    let catalog = catalog();
    let written: Vec<_> = [
        (1, false),
        (2, false),
        (8, false),
        (1, true),
        (2, true),
        (8, true),
    ]
    .map(|(threads, checksums)| {
        let dest = dir.path().join(format!("copy-{threads}-{checksums}"));
        let writing = Writing {
            shard_bytes: 1,
            threads,
            checksums,
            ..Writing::default()
        };
        let manifest =
            contiguous::write(&catalog, &source, &Ways::default(), &dest, &writing).unwrap();
        assert_eq!(manifest.shards.len(), 2);
        let files: Vec<_> = (manifest.shards.iter().map(|shard| shard.name.clone()))
            .chain(["model.safetensors.index.json".into(), MANIFEST.into()])
            .map(|name| fs::read(dest.join(name)).unwrap())
            .collect();
        files
    })
    .into();
    // The same for any number of threads; with checksums, the shards are the same and only the manifest differs.
    let (without, with) = written.split_at(3);
    assert!(without.windows(2).all(|pair| pair[0] == pair[1]));
    assert!(with.windows(2).all(|pair| pair[0] == pair[1]));
    assert_eq!(without[0][..3], with[0][..3]);
}

/// The file `fail_later` cuts short, once a record is written.
static CUT: OnceLock<PathBuf> = OnceLock::new();

/// Cuts the file [`CUT`] names to nothing once the first record is written.
fn fail_later(at: Progress) {
    if let (Progress::Copied { records: 1, .. }, Some(path)) = (at, CUT.get()) {
        OpenOptions::new()
            .write(true)
            .open(path)
            .unwrap()
            .set_len(0)
            .unwrap();
    }
}

#[test]
fn a_failure_in_a_writing_thread_fails_the_run_and_leaves_no_staging_folder() {
    let (dir, source) = checkpoint("thread-fails");
    let catalog = catalog();
    // Expert 1's second tensor, the only one in the second file, is cut away after expert 0, in the first shard, is written.
    CUT.set(source.join("b.safetensors")).unwrap();
    let writing = Writing {
        shard_bytes: 1,
        threads: 1,
        progress: Some(fail_later),
        ..Writing::default()
    };
    let dest = dest(&dir);
    let got = contiguous::write(&catalog, &source, &Ways::default(), &dest, &writing);
    assert_matches!(got, Err(ref e) if cause::<io::Error>(e).kind()==io::ErrorKind::UnexpectedEof);
    assert!(!dest.exists());
    assert_eq!(staged(&dir), Vec::<String>::new());
}

#[test]
fn an_empty_copy_verifies_with_checksums_or_without() {
    let (dir, source) = checkpoint("empty");
    let catalog = catalog();
    for checksums in [false, true] {
        let dest = dir.path().join(format!("copy-{checksums}"));
        let writing = Writing {
            experts: Some(Vec::new()),
            checksums,
            ..Writing::default()
        };
        let manifest =
            contiguous::write(&catalog, &source, &Ways::default(), &dest, &writing).unwrap();
        assert_eq!(manifest.checksummed(), checksums);
        contiguous::verify(&dest, &catalog, &source, &Ways::default()).unwrap();
        // A copy of no experts names no encodings they are stored in.
        let path = dest.join(MANIFEST);
        let mut json: serde_json::Value =
            serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        json["version"] = 2.into();
        json["encodings"] = serde_json::json!(["bogus"]);
        fs::write(&path, serde_json::to_vec(&json).unwrap()).unwrap();
        let got = contiguous::verify(&dest, &catalog, &source, &Ways::default());
        assert_matches!(got, Err(Error::Request(_)));
    }
}

#[test]
fn a_checksummed_manifest_must_sum_each_declared_record_once_and_match_it() {
    let (dir, source) = checkpoint("record-sums");
    let catalog = catalog();
    let dest = dest(&dir);
    let writing = Writing {
        checksums: true,
        ..Writing::default()
    };
    contiguous::write(&catalog, &source, &Ways::default(), &dest, &writing).unwrap();
    // The shape a copy had before checksums became optional: every file's and record's sum, which this reads as it did.
    let json: serde_json::Value =
        serde_json::from_slice(&fs::read(dest.join(MANIFEST)).unwrap()).unwrap();
    assert_eq!(json["records"].as_array().unwrap().len(), 2);
    assert!(
        json["shards"]
            .as_array()
            .unwrap()
            .iter()
            .all(|s| s["sha256"].is_string())
    );
    assert!(
        json["source"]
            .as_array()
            .unwrap()
            .iter()
            .all(|s| s["sha256"].is_string())
    );
    contiguous::verify(&dest, &catalog, &source, &Ways::default()).unwrap();
    // Only one record's stored sum changed: verify fails.
    let saved = fs::read(dest.join(MANIFEST)).unwrap();
    change_manifest(&dest, |json| json["records"][0]["sha256"] = "00".into());
    assert_matches!(
        contiguous::verify(&dest, &catalog, &source, &Ways::default()),
        Err(ref error) if matches!(cause::<VerificationError>(error), VerificationError::Changed {..})
    );
    // One expert's sum twice, the other's left out: as many, not the same.
    change_manifest(&dest, |json| {
        json["records"][1] = json["records"][0].clone();
    });
    assert_matches!(
        contiguous::manifest(&dest),
        Err(ref error) if matches!(cause::<ManifestError>(error), ManifestError::Checksums)
    );
    fs::write(dest.join(MANIFEST), saved).unwrap();
    contiguous::verify(&dest, &catalog, &source, &Ways::default()).unwrap();
}

#[test]
fn a_manifest_declaring_an_expert_twice_is_refused() {
    let (dir, source) = checkpoint("twice");
    let catalog = catalog();
    let dest = dest(&dir);
    let writing = Writing {
        checksums: true,
        ..Writing::default()
    };
    contiguous::write(&catalog, &source, &Ways::default(), &dest, &writing).unwrap();
    change_manifest(&dest, |json| {
        json["experts"][1] = json["experts"][0].clone();
        json["records"][1] = json["records"][0].clone();
    });
    assert_matches!(contiguous::manifest(&dest), Err(ref error) if matches!(cause::<ManifestError>(error), ManifestError::DuplicateExpert));
}

#[test]
fn a_manifest_of_the_shape_written_before_checksums_were_optional_opens_and_verifies() {
    let (dir, source) = checkpoint("legacy");
    let catalog = catalog();
    let dest = dest(&dir);
    contiguous::write(
        &catalog,
        &source,
        &Ways::default(),
        &dest,
        &Writing::default(),
    )
    .unwrap();
    // Every sum filled in here, by this test's own hashing: each file's, and each record's over its canonical bytes.
    let file_sum = |path: PathBuf| format!("{:x}", Sha256::digest(fs::read(path).unwrap()));
    change_manifest(&dest, |json| {
        for shard in json["shards"].as_array_mut().unwrap() {
            shard["sha256"] = file_sum(dest.join(shard["name"].as_str().unwrap())).into();
        }
        for shard in json["source"].as_array_mut().unwrap() {
            shard["sha256"] = file_sum(source.join(shard["name"].as_str().unwrap())).into();
        }
        let records: Vec<_> = (0..2u8)
            .map(|e| {
                let sum = format!("{:x}", Sha256::digest(record(&catalog, e)));
                serde_json::json!({"layer": 0, "expert": e, "sha256": sum})
            })
            .collect();
        json["records"] = records.into();
    });
    assert!(contiguous::manifest(&dest).unwrap().checksummed());
    contiguous::verify(&dest, &catalog, &source, &Ways::default()).unwrap();
}

/// A copy of `from` in `dir/name`, of `experts` if given, with checksums or without.
fn copy_of(
    dir: &TempDir,
    from: &Path,
    name: &str,
    experts: Option<Vec<ExpertKey>>,
    checksums: bool,
) -> Result<PathBuf, Error> {
    let dest = dir.path().join(name);
    let writing = Writing {
        experts,
        checksums,
        ..Writing::default()
    };
    contiguous::write(&catalog(), from, &Ways::default(), &dest, &writing).map(|_| dest)
}

#[test]
fn a_copy_of_a_copy_names_the_first_ones_origin_and_verifies_against_either() {
    let (dir, source) = checkpoint("lineage");
    let catalog = catalog();
    for (parent_sums, child_sums) in [(false, false), (true, false), (true, true), (false, true)] {
        let first = format!("first-{parent_sums}-{child_sums}");
        let parent = copy_of(&dir, &source, &first, None, parent_sums).unwrap();
        let child = copy_of(
            &dir,
            &parent,
            &format!("second-{parent_sums}-{child_sums}"),
            Some(vec![key(0)]),
            child_sums,
        );
        // A child with checksums needs its origin's, which a parent without them can't give.
        if child_sums && !parent_sums {
            assert_matches!(
                cause::<VerificationError>(&child.unwrap_err()),
                VerificationError::OriginChecksums
            );
            continue;
        }
        let child = child.unwrap();
        let (parent_manifest, child_manifest) = (
            contiguous::manifest(&parent).unwrap(),
            contiguous::manifest(&child).unwrap(),
        );
        let names = |m: &contiguous::Manifest| {
            m.source
                .iter()
                .map(|s| (s.name.clone(), s.header.clone()))
                .collect::<Vec<_>>()
        };
        assert_eq!(
            names(&child_manifest),
            names(&parent_manifest),
            "{parent_sums} {child_sums}"
        );
        assert_eq!(
            child_manifest.source.iter().all(|s| s.sha256.is_some()),
            child_sums
        );
        let model = Safetensors::open(&source).unwrap();
        Contiguous::open(&child).unwrap().of(&model).unwrap();
        for against in [&source, &parent] {
            contiguous::verify(&child, &catalog, against, &Ways::default()).unwrap();
        }
    }
}

#[test]
fn a_copy_of_a_copy_needs_the_parent_to_hold_its_experts_and_a_sound_manifest() {
    let (dir, source) = checkpoint("parent");
    let catalog = catalog();
    let parent = copy_of(&dir, &source, "parent", Some(vec![key(0)]), false).unwrap();
    let got = copy_of(&dir, &parent, "child", Some(vec![key(1)]), false);
    assert_matches!(
        cause::<CopyError>(&got.unwrap_err()),
        CopyError::Missing { .. }
    );
    // A child of the whole verified against a parent lacking one of its experts fails.
    let whole = copy_of(&dir, &source, "whole", None, false).unwrap();
    assert!(contiguous::verify(&whole, &catalog, &parent, &Ways::default()).is_err());
    change_manifest(&parent, |json| json["codec"] = "zstd".into());
    assert!(copy_of(&dir, &parent, "after", None, false).is_err());
}

#[test]
fn verify_holds_a_checksummed_copy_to_its_origins_checksums() {
    let (dir, source) = checkpoint("claims");
    let catalog = catalog();
    let child = copy_of(&dir, &source, "child", None, true).unwrap();
    // A copy of the same checkpoint without checksums: the same headers and bytes, but it can't vouch for the child's sums.
    let plain = copy_of(&dir, &source, "plain", None, false).unwrap();
    assert_matches!(
        contiguous::verify(&child, &catalog, &plain, &Ways::default()),
        Err(ref error) if matches!(cause::<VerificationError>(error), VerificationError::Checkpoint {..})
    );
    // One that names other sums for the same headers fails too.
    let summed = copy_of(&dir, &source, "summed", None, true).unwrap();
    contiguous::verify(&child, &catalog, &summed, &Ways::default()).unwrap();
    change_manifest(&summed, |json| json["source"][0]["sha256"] = "00".into());
    assert!(contiguous::verify(&child, &catalog, &summed, &Ways::default()).is_err());
}

/// The checkpoint of [`checkpoint`] as a model folder: a shard of other weights (an `I64` one among them, with metadata), a config,
/// a nested file, a link to a file and a link to a folder.
fn model(name: &str) -> (TempDir, PathBuf) {
    let (dir, source) = checkpoint(name);
    let embed: Vec<u8> = (0..8).collect();
    let steps: Vec<u8> = (100..116).collect();
    let laid = [
        Laid::new("embed.weight", &TensorDesc::new(DType::U8, [2, 4]), 0..8),
        Laid {
            name: "steps".into(),
            dtype: "I64".into(),
            shape: vec![2],
            range: 8..24,
        },
    ];
    let metadata = BTreeMap::from([("format".to_owned(), "mlx".to_owned())]);
    let mut file = Streaming::new(Vec::new(), &laid, &metadata, 8).unwrap();
    file.write(&embed).unwrap();
    file.write(&steps).unwrap();
    fs::write(source.join("z.safetensors"), file.finish().unwrap()).unwrap();
    fs::write(source.join("config.json"), br#"{"model": "made-up"}"#).unwrap();
    fs::create_dir(source.join("assets")).unwrap();
    fs::write(source.join("assets/vocab.txt"), b"a b c").unwrap();
    fs::create_dir(source.join("assets/deep")).unwrap();
    fs::write(source.join("assets/deep/words.txt"), b"d e f").unwrap();
    // A staging folder this tool left behind, which no migration copies.
    fs::create_dir(source.join(".x.staging.1")).unwrap();
    fs::write(source.join(".x.staging.1/left.txt"), b"left").unwrap();
    std::os::unix::fs::symlink(source.join("config.json"), source.join("link.json")).unwrap();
    std::os::unix::fs::symlink(source.join("assets"), source.join("linked")).unwrap();
    (dir, source)
}

/// A migration of `source` with its other weights and files to `dir/name`.
fn migrated(dir: &TempDir, source: &Path, name: &str, checksums: bool) -> PathBuf {
    let dest = dir.path().join(name);
    let writing = Writing {
        weights: true,
        checksums,
        ..Writing::default()
    };
    contiguous::write(&catalog(), source, &Ways::default(), &dest, &writing).unwrap();
    dest
}

#[test]
fn a_migration_with_weights_is_a_model_folder() {
    let (dir, source) = model("migrate");
    let catalog = catalog();
    for checksums in [false, true] {
        let dest = migrated(&dir, &source, &format!("model-{checksums}"), checksums);
        let manifest = contiguous::manifest(&dest).unwrap();
        assert_eq!(manifest.checksummed(), checksums);
        let model = manifest.model.unwrap();
        assert_eq!(model.weights.len(), 1);
        assert_eq!(model.input.len(), 3);
        let files: Vec<_> = model.files.iter().map(|file| file.name.as_str()).collect();
        assert_eq!(
            files,
            [
                "assets/deep/words.txt",
                "assets/vocab.txt",
                "config.json",
                "link.json"
            ]
        );
        assert!(!dest.join(".x.staging.1").exists());
        assert_eq!(
            fs::read(dest.join("link.json")).unwrap(),
            fs::read(source.join("config.json")).unwrap()
        );
        assert!(!dest.join("linked").exists());
        // Every tensor, the other weights' as they were, in one index.
        let read = Checkpoint::read(&dest).unwrap();
        assert_eq!(
            read.get("embed.weight").unwrap().bytes(),
            &(0..8).collect::<Vec<u8>>()[..]
        );
        let places = Places::read(&dest).unwrap();
        assert_eq!(places.raw("steps").unwrap().dtype, "I64");
        let index: serde_json::Value =
            serde_json::from_slice(&fs::read(dest.join("model.safetensors.index.json")).unwrap())
                .unwrap();
        assert!(
            index["weight_map"]["embed.weight"]
                .as_str()
                .unwrap()
                .starts_with("weights-")
        );
        assert!(index["weight_map"]["steps"].is_string());
        // Opened as a contiguous source, it holds the experts; and it verifies against its source.
        assert_matches!(Opened::open(&dest).unwrap(), Opened::Contiguous(_));
        contiguous::verify(&dest, &catalog, &source, &Ways::default()).unwrap();
    }
}

#[test]
fn verify_finds_a_migrations_changed_or_missing_weights_and_files() {
    let (dir, source) = model("migrate-changes");
    let catalog = catalog();
    let verify = |dest: &Path| contiguous::verify(dest, &catalog, &source, &Ways::default());
    // An other weight's byte.
    let dest = migrated(&dir, &source, "tensor", false);
    let weights = dest.join(&contiguous::manifest(&dest).unwrap().model.unwrap().weights[0].name);
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(&weights)
        .unwrap();
    let end = fs::metadata(&weights).unwrap().len() - 1;
    file.write_all_at(&[0xFF], end).unwrap();
    assert_matches!(
        cause::<VerificationError>(&verify(&dest).unwrap_err()),
        VerificationError::Changed { .. }
    );
    // The config's bytes.
    let dest = migrated(&dir, &source, "config", false);
    fs::write(dest.join("config.json"), br#"{"model": "other"}"#).unwrap();
    assert_matches!(
        cause::<VerificationError>(&verify(&dest).unwrap_err()),
        VerificationError::Changed { .. }
    );
    // A nested file gone.
    let dest = migrated(&dir, &source, "nested", false);
    fs::remove_file(dest.join("assets/vocab.txt")).unwrap();
    assert_matches!(
        cause::<WeightsError>(&verify(&dest).unwrap_err()),
        WeightsError::Files
    );
    // The other weights left out of the manifest, the index and the folder.
    let dest = migrated(&dir, &source, "omitted", false);
    let manifest = contiguous::manifest(&dest).unwrap();
    fs::remove_file(dest.join(&manifest.model.unwrap().weights[0].name)).unwrap();
    change_manifest(&dest, |json| {
        json["model"]["weights"].as_array_mut().unwrap().clear();
    });
    let path = dest.join("model.safetensors.index.json");
    let mut index: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    let map = index["weight_map"].as_object_mut().unwrap();
    map.remove("embed.weight");
    map.remove("steps");
    fs::write(&path, serde_json::to_vec(&index).unwrap()).unwrap();
    contiguous::check(&dest, &catalog).unwrap();
    assert_matches!(
        cause::<WeightsError>(&verify(&dest).unwrap_err()),
        WeightsError::Weights
    );
    // The whole model section gone, and its files: an experts' copy, which verify_model refuses.
    let dest = migrated(&dir, &source, "no-model", false);
    let model = contiguous::manifest(&dest).unwrap().model.unwrap();
    for shard in &model.weights {
        fs::remove_file(dest.join(&shard.name)).unwrap();
    }
    change_manifest(&dest, |json| {
        json.as_object_mut().unwrap().remove("model");
    });
    let path = dest.join("model.safetensors.index.json");
    let mut index: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    let map = index["weight_map"].as_object_mut().unwrap();
    map.remove("embed.weight");
    map.remove("steps");
    fs::write(&path, serde_json::to_vec(&index).unwrap()).unwrap();
    verify(&dest).unwrap();
    let whole = contiguous::verify_model(&dest, &catalog, &source, &Ways::default());
    assert_matches!(
        cause::<VerificationError>(&whole.unwrap_err()),
        VerificationError::ExpertsOnly
    );
    // An expert shard relabelled as one of the model's, the index and files untouched.
    let dest = migrated(&dir, &source, "relabel", false);
    change_manifest(&dest, |json| {
        let shard = json["shards"].as_array_mut().unwrap().remove(0);
        json["model"]["weights"].as_array_mut().unwrap().push(shard);
    });
    assert_matches!(contiguous::check(&dest, &catalog), Err(Error::Request(_)));
}

#[test]
fn a_migrated_folder_migrates_again_keeping_its_own_owner_file() {
    let (dir, source) = model("remigrate");
    let catalog = catalog();
    let first = migrated(&dir, &source, "first", false);
    let second = migrated(&dir, &first, "second", false);
    assert_ne!(
        fs::read(first.join(".rheon-copy")).unwrap(),
        fs::read(second.join(".rheon-copy")).unwrap()
    );
    let manifest = contiguous::manifest(&second).unwrap();
    assert_eq!(
        manifest.source,
        contiguous::manifest(&first).unwrap().source
    );
    let files = manifest.model.unwrap().files;
    assert!(!files.iter().any(|file| file.name.contains("rheon")));
    for against in [&source, &first] {
        contiguous::verify(&second, &catalog, against, &Ways::default()).unwrap();
    }
    // As a model folder, it verifies against the folder it was migrated from, and not another.
    contiguous::verify_model(&second, &catalog, &first, &Ways::default()).unwrap();
    let other = contiguous::verify_model(&second, &catalog, &source, &Ways::default());
    assert_matches!(
        cause::<WeightsError>(&other.unwrap_err()),
        WeightsError::Migration
    );
    // Nor against its own source once its record of it is changed.
    change_manifest(&second, |json| json["model"]["input"][0]["len"] = 1.into());
    let tampered = contiguous::verify_model(&second, &catalog, &first, &Ways::default());
    assert_matches!(
        cause::<WeightsError>(&tampered.unwrap_err()),
        WeightsError::Migration
    );
}

#[test]
fn experts_are_chosen_by_list_by_another_folder_and_left_out_by_exclude() {
    let (dir, source) = checkpoint("choose");
    let catalog = catalog();
    let writing = Writing {
        exclude: vec![key(1)],
        ..Writing::default()
    };
    let dest = dir.path().join("excluded");
    let manifest = contiguous::write(&catalog, &source, &Ways::default(), &dest, &writing).unwrap();
    assert_eq!(manifest.experts, [[0, 0]]);
    // The experts a rank's folder holds: here the copy just made.
    assert_eq!(
        contiguous::experts_of(&catalog, &dest, &Ways::default()).unwrap(),
        [key(0)]
    );
    assert_eq!(
        contiguous::experts_of(&catalog, &source, &Ways::default()).unwrap(),
        [key(0), key(1)]
    );
}

/// A stacked source is migrated with its other weights, each expert's tensors its own, whichever are chosen: no stack is another weight.
#[test]
fn a_stacked_source_is_migrated_with_its_weights() {
    let dir = TempDir::new("stacked-weights");
    let (catalog, from, stacks) = stacked(&dir);
    let other = Laid::new("norm", &TensorDesc::new(DType::U8, [4]), 0..4);
    let mut file = Streaming::new(Vec::new(), &[other], &BTreeMap::new(), 8).unwrap();
    file.write(&[1, 2, 3, 4]).unwrap();
    fs::write(from.join("z.safetensors"), file.finish().unwrap()).unwrap();
    for (name, experts, held) in [("all", None, 3_u8), ("none", Some(Vec::new()), 0)] {
        let writing = Writing {
            experts,
            weights: true,
            ..Writing::default()
        };
        let to = dir.path().join(name);
        let manifest = contiguous::write(&catalog, &from, &stacks, &to, &writing).unwrap();
        assert_eq!(manifest.experts.len(), usize::from(held));
        contiguous::verify_model(&to, &catalog, &from, &stacks).unwrap();
        let copy = Checkpoint::read(&to).unwrap();
        let mut names: Vec<&str> = copy
            .names()
            .filter(|name| !name.starts_with("__"))
            .collect();
        names.sort_unstable();
        let each = (0..held).flat_map(|e| ["a", "b"].map(|m| format!("experts.{e}.{m}.weight")));
        let want: Vec<String> = each.chain(["norm".to_owned()]).collect();
        assert_eq!(names, want);
        assert_eq!(copy.get("norm").unwrap().bytes(), [1, 2, 3, 4]);
        for e in 0..held {
            for m in 0..2 {
                let (_, desc, bytes) = tensor(e, m);
                let name = format!("experts.{e}.{}.weight", ["a", "b"][m]);
                let view = copy.get(&name).unwrap();
                assert_eq!((view.desc(), view.bytes()), (&desc, &bytes[..]), "{name}");
            }
        }
    }
}

#[test]
fn a_tensor_named_like_padding_in_a_plain_source_is_refused_and_an_unheld_exclusion_too() {
    let (dir, source) = model("padding-named");
    let bytes = [1_u8; 4];
    let laid = [Laid::new(
        "__rheon_padding__.9.0",
        &TensorDesc::new(DType::U8, [4]),
        0..4,
    )];
    let mut file = Streaming::new(Vec::new(), &laid, &BTreeMap::new(), 8).unwrap();
    file.write(&bytes).unwrap();
    fs::write(source.join("y.safetensors"), file.finish().unwrap()).unwrap();
    let writing = Writing {
        weights: true,
        ..Writing::default()
    };
    let got = contiguous::write(
        &catalog(),
        &source,
        &Ways::default(),
        &dir.path().join("copy"),
        &writing,
    );
    assert_matches!(
        cause::<WeightsError>(&got.unwrap_err()),
        WeightsError::Padding { .. }
    );
    let (dir, source) = checkpoint("unheld");
    let writing = Writing {
        exclude: vec![key(2)],
        ..Writing::default()
    };
    let got = contiguous::write(
        &catalog(),
        &source,
        &Ways::default(),
        &dir.path().join("copy"),
        &writing,
    );
    assert_matches!(
        cause::<CopyError>(&got.unwrap_err()),
        CopyError::Excluded { .. }
    );
}

#[test]
fn stack_rules_alone_dont_refuse_a_migration_of_experts_named_each_their_own() {
    let (dir, source) = model("rules");
    let writing = Writing {
        weights: true,
        ..Writing::default()
    };
    let stacks = Stacks::new("experts", "switch").into();
    contiguous::write(
        &catalog(),
        &source,
        &stacks,
        &dir.path().join("copy"),
        &writing,
    )
    .unwrap();
}

#[test]
fn a_migration_keeps_its_sources_metadata_without_other_weights() {
    let (dir, source) = checkpoint("metadata");
    // The first shard rewritten with metadata, its tensors the same.
    let tensors: Vec<_> = [(0, 0), (0, 1), (1, 0)]
        .iter()
        .map(|&(e, m)| tensor(e, m))
        .collect();
    let views = (tensors.iter())
        .map(|(name, desc, bytes)| (name.as_str(), TensorView::new(desc.clone(), bytes).unwrap()));
    let metadata = BTreeMap::from([("format".to_owned(), "mlx".to_owned())]);
    fs::write(
        source.join("a.safetensors"),
        write(views, &metadata).unwrap(),
    )
    .unwrap();
    let dest = migrated(&dir, &source, "copy", false);
    let model = contiguous::manifest(&dest).unwrap().model.unwrap();
    assert_eq!(model.weights.len(), 0);
    let places = Places::read(&dest).unwrap();
    assert_eq!(places.metadata(0), Some(&metadata));
}

#[test]
fn a_copy_declaring_experts_a_catalog_doesnt_name_opens_with_those_it_does_but_doesnt_verify() {
    let (dir, source) = checkpoint("fewer");
    // A catalog of expert 0 alone, as an engine that leaves a layer off catalogs fewer.
    let all = Source(
        (0..2)
            .map(|m| tensor(0, m))
            .map(|(name, desc, bytes)| (name, (desc, bytes)))
            .collect(),
    );
    let mut fewer = ExpertCatalog::<Experts>::default();
    fewer
        .add(
            &Dense,
            &all,
            0,
            (),
            &[vec!["e0a".to_owned(), "e0b".to_owned()]],
        )
        .unwrap();
    let fewer = Arc::new(fewer);
    for checksums in [false, true] {
        let dest = copy_of(&dir, &source, &format!("copy-{checksums}"), None, checksums).unwrap();
        let checked = contiguous::check(&dest, &fewer).unwrap();
        assert_eq!(
            checked.records.keys().copied().collect::<Vec<_>>(),
            [key(0)]
        );
        contiguous::verify(&dest, &catalog(), &source, &Ways::default()).unwrap();
        // With the smaller catalog, verify can't read expert 1 the copy declares.
        assert!(contiguous::verify(&dest, &fewer, &source, &Ways::default()).is_err());
    }
    // An expert added to the declaration alone: open passes over it, verify refuses it.
    let dest = copy_of(&dir, &source, "added", None, false).unwrap();
    change_manifest(&dest, |json| {
        json["experts"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!([0, 9]));
    });
    contiguous::check(&dest, &catalog()).unwrap();
    let got = contiguous::verify(&dest, &catalog(), &source, &Ways::default());
    assert_matches!(
        cause::<VerificationError>(&got.unwrap_err()),
        VerificationError::Experts
    );
}

/// A folder `name` in `dir` of the first `slices` of [`stacked`]'s experts, its stacks' names after `prefix`.
fn stacked_at(dir: &TempDir, name: &str, held: &[(&str, u8)]) -> PathBuf {
    let from = dir.path().join(name);
    fs::create_dir(&from).unwrap();
    let mut tensors = Vec::new();
    for &(prefix, slices) in held {
        for m in 0..2 {
            let bytes: Vec<u8> = (0..slices).flat_map(|e| tensor(e, m).2).collect();
            let [rows, cols] = SHAPES[m];
            let name = format!("{prefix}switch.{}.weight", ["a", "b"][m]);
            let desc = TensorDesc::new(DType::U8, [usize::from(slices), rows, cols]);
            tensors.push((name, desc, bytes));
        }
    }
    let views = (tensors.iter())
        .map(|(name, desc, bytes)| (name.as_str(), TensorView::new(desc.clone(), bytes).unwrap()));
    let file = write(views, &BTreeMap::new()).unwrap();
    fs::write(from.join("s.safetensors"), file).unwrap();
    from
}

/// What finds a folder's experts is what leaves them out of its other weights, whichever way it was found in, and whatever experts are
/// chosen: no stack goes along as another weight.
#[test]
fn stacks_found_in_another_way_than_the_first_are_no_other_weights() {
    let dir = TempDir::new("another-way");
    let (catalog, from, _) = stacked(&dir);
    let ways = Ways::new(
        Home::new("", "head"),
        &[Home::new("", "head")],
        vec![
            Stacks::new("experts", "none"),
            Stacks::new("experts", "switch"),
        ],
    );
    for (name, experts) in [("none", Some(Vec::new())), ("all", None)] {
        let writing = Writing {
            experts,
            weights: true,
            ..Writing::default()
        };
        let to = dir.path().join(name);
        let wrote = contiguous::write(&catalog, &from, &ways, &to, &writing).unwrap();
        assert_eq!(wrote.model.unwrap().weights.len(), 0, "{name}");
        contiguous::verify_model(&to, &catalog, &from, &ways).unwrap();
    }
}

/// A folder's experts are where most of them can be read whole, and not where a stack of some has the name of one.
#[test]
fn experts_are_found_where_most_of_them_are_whole() {
    let dir = TempDir::new("most");
    let (first, ..) = stacked(&dir);
    let catalog = Arc::new(first.renamed(|name| format!("one.{name}")));
    let homes = ["one.", "two."].map(|prefix| Home::new(prefix, "head"));
    let ways = Ways::new(homes[0], &homes, vec![Stacks::new("experts", "switch")]);
    for (name, held, want) in [
        ("few-first", &[("one.", 1), ("two.", 3)][..], 3),
        ("few-last", &[("one.", 3), ("two.", 1)], 3),
        ("elsewhere", &[("two.", 2)], 2),
    ] {
        let from = stacked_at(&dir, name, held);
        let got = contiguous::experts_of(&catalog, &from, &ways).unwrap();
        assert_eq!(got.len(), want, "{name}");
    }
}

/// A folder that keeps experts in two places has none of them among its other weights, and its copy's are those in the experts' shards,
/// whichever are chosen: here one that the place with fewer, the first, doesn't hold.
#[test]
fn experts_kept_in_another_place_too_are_no_other_weights() {
    let dir = TempDir::new("two-places");
    let (first, ..) = stacked(&dir);
    let catalog = Arc::new(first.renamed(|name| format!("one.{name}")));
    let homes = ["one.", "two."].map(|prefix| Home::new(prefix, "head"));
    let ways = Ways::new(homes[0], &homes, vec![Stacks::new("experts", "switch")]);
    let from = stacked_at(&dir, "two", &[("one.", 1), ("two.", 3)]);
    let writing = Writing {
        experts: Some(vec![key(2)]),
        weights: true,
        ..Writing::default()
    };
    let to = dir.path().join("two-copy");
    let wrote = contiguous::write(&catalog, &from, &ways, &to, &writing).unwrap();
    assert_eq!(wrote.model.unwrap().weights.len(), 0);
    contiguous::verify_model(&to, &catalog, &from, &ways).unwrap();
    assert_eq!(
        contiguous::experts_of(&catalog, &to, &ways).unwrap(),
        [key(2)]
    );
}
