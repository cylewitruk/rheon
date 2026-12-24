//! A run's folder: versions current all at once, what a failed or stopped save leaves, and what reading refuses.

use std::io::ErrorKind;
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt as _;
use std::{
    assert_matches, fs,
    path::{Path, PathBuf},
};

use rheon_core::{DType, TensorDesc, TensorFile};
use rheon_layers::base::Version;
use rheon_train::{MANIFEST, Receipt, Run, RunError};
use rheon_weights_safetensors::{Error as FileError, PublishError};

fn base() -> Version {
    Version {
        name: "base".into(),
        revision: "1".into(),
    }
}

/// A run in a folder of its own.
fn run() -> (tempfile::TempDir, PathBuf, Run) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("run");
    let run = Run::create(&path, "terms", &base()).unwrap();
    (dir, path, run)
}

/// A file of one tensor of `value`.
fn file(value: u8) -> TensorFile {
    let mut file = TensorFile::default();
    file.insert("x".into(), TensorDesc::new(DType::U8, [4]), vec![value; 4])
        .unwrap();
    file
}

/// `owner`'s folder of version `generation`, of a file of `value`, published.
fn owned(run: &Run, generation: u64, owner: &str, value: u8) -> Receipt {
    let mut owning = run.stage(generation, owner).unwrap();
    owning.write("x.safetensors", &file(value)).unwrap();
    owning.publish().unwrap()
}

/// Saves version `generation` of a file of `value`, for owner `a`.
fn save(run: &mut Run, value: u8) -> u64 {
    let generation = run.next_generation().unwrap();
    let owned = owned(run, generation, "a", value);
    run.commit(generation, u32::from(value), vec![owned])
        .unwrap();
    generation
}

/// The names in `dir`, sorted, but hidden ones: lock files.
fn names(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = (fs::read_dir(dir).unwrap())
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|n| !n.starts_with('.'))
        .collect();
    names.sort();
    names
}

/// The value of the current version's file of `owner`.
fn value(run: &Run, owner: &str) -> u8 {
    run.read(owner, "x.safetensors").unwrap().tensors["x"].1[0]
}

#[test]
fn a_new_run_has_a_manifest_of_no_version_and_a_save_becomes_current() {
    let (_dir, path, mut run) = run();
    assert_eq!(run.manifest().generation, 0);
    assert_matches!(run.read("a", "x.safetensors"), Err(RunError::MissingOwner { owner }) if owner == "a");
    assert_eq!(save(&mut run, 3), 1);
    assert_eq!(value(&run, "a"), 3);
    drop(run);
    let run = Run::open(&path, &base()).unwrap();
    assert_eq!((run.manifest().generation, run.manifest().count), (1, 3));
    assert_eq!(value(&run, "a"), 3);
}

#[test]
fn a_run_is_open_for_one_writer_and_of_its_own_base() {
    let (_dir, path, run) = run();
    assert_matches!(Run::open(&path, &base()), Err(RunError::Locked { .. }));
    drop(run);
    let other = Version {
        name: "base".into(),
        revision: "2".into(),
    };
    assert_matches!(Run::open(&path, &other), Err(RunError::Base { actual, expected }) if actual == base() && expected == other);
    Run::open(&path, &base()).unwrap();
}

#[test]
fn a_save_whose_second_owner_fails_leaves_the_version_before_and_the_next_open_removes_the_rest() {
    let (_dir, path, mut run) = run();
    save(&mut run, 1);
    let generation = run.next_generation().unwrap();
    // The first owner publishes and syncs its folder; the second fails while writing.
    let _ = owned(&run, generation, "a", 2);
    let mut failing = run.stage(generation, "b").unwrap();
    failing.write("x.safetensors", &file(2)).unwrap();
    drop(failing);
    drop(run);
    let run = Run::open(&path, &base()).unwrap();
    assert_eq!(run.manifest().generation, 1);
    assert_eq!(value(&run, "a"), 1);
    assert_eq!(names(&path), ["g0000000001.a", MANIFEST]);
}

#[test]
fn a_writer_gone_before_the_manifests_rename_leaves_the_version_before_and_after_it_this_one() {
    let (_dir, path, mut run) = run();
    save(&mut run, 1);
    // Before: published, never named.
    let generation = run.next_generation().unwrap();
    let _ = owned(&run, generation, "a", 2);
    drop(run);
    let mut run = Run::open(&path, &base()).unwrap();
    assert_eq!(value(&run, "a"), 1);
    assert_eq!(names(&path), ["g0000000001.a", MANIFEST]);
    // After: named, and kept.
    let generation = save(&mut run, 2);
    drop(run);
    let run = Run::open(&path, &base()).unwrap();
    assert_eq!(
        (run.manifest().generation, value(&run, "a")),
        (generation, 2)
    );
    assert_eq!(names(&path), ["g0000000001.a", "g0000000002.a", MANIFEST]);
}

// Unix permissions keep the folder from being opened.
#[cfg(unix)]
#[test]
fn a_manifest_renamed_whose_folder_fails_to_sync_is_current_and_nothing_is_removed() {
    let (_dir, path, mut run) = run();
    save(&mut run, 1);
    let generation = run.next_generation().unwrap();
    let owned = owned(&run, generation, "a", 2);
    // A folder that can be written and searched, but not opened to be synced.
    let mode = |m: u32| fs::set_permissions(&path, fs::Permissions::from_mode(m)).unwrap();
    mode(0o300);
    if fs::File::open(&path).is_ok() {
        // Permissions don't hold this process back: nothing to test here.
        mode(0o755);
        return;
    }
    let got = run.commit(generation, 2, vec![owned]);
    mode(0o755);
    assert_matches!(
        got,
        Err(RunError::Checkpoint(FileError::Publish(
            PublishError::Sync { .. }
        )))
    );
    assert_eq!(run.manifest().generation, generation);
    drop(run);
    let run = Run::open(&path, &base()).unwrap();
    assert_eq!(value(&run, "a"), 2);
    assert_eq!(names(&path), ["g0000000001.a", "g0000000002.a", MANIFEST]);
}

#[test]
fn a_first_save_that_stops_is_removed_a_retry_succeeds_and_other_folders_are_kept() {
    let (_dir, path, run) = run();
    let _ = owned(&run, 1, "a", 1);
    drop(run);
    // Not the run's: a folder of its own, and one named as an owner's without its proof.
    fs::create_dir(path.join("notes")).unwrap();
    fs::create_dir(path.join("g0000000009.other")).unwrap();
    let mut run = Run::open(&path, &base()).unwrap();
    assert_eq!(run.manifest().generation, 0);
    assert_eq!(names(&path), ["g0000000009.other", MANIFEST, "notes"]);
    // A generation past every folder's.
    assert_eq!(save(&mut run, 4), 10);
    assert_eq!(value(&run, "a"), 4);
}

#[test]
fn a_staging_folder_a_dead_writer_left_is_removed_by_the_next_save() {
    let (_dir, path, mut run) = run();
    let token = "1-0-7";
    let left = path.join(format!(".a.staging.{token}"));
    fs::create_dir(&left).unwrap();
    fs::write(left.join(".rheon-staged"), token).unwrap();
    fs::write(left.join("x.safetensors"), [1]).unwrap();
    fs::write(path.join(".a.lock"), format!("staging {token}\n")).unwrap();
    save(&mut run, 5);
    assert!(!left.exists());
    assert_eq!(value(&run, "a"), 5);
}

#[test]
fn a_file_of_other_bytes_size_or_none_is_refused() {
    let (_dir, path, mut run) = run();
    save(&mut run, 1);
    let file = path.join("g0000000001.a/x.safetensors");
    let bytes = fs::read(&file).unwrap();
    // A data byte changed: same size, its header still valid.
    let mut changed = bytes.clone();
    *changed.last_mut().unwrap() ^= 1;
    fs::write(&file, &changed).unwrap();
    assert_matches!(run.read("a", "x.safetensors"), Err(RunError::Integrity { path }) if path == file);
    fs::write(&file, &bytes[..bytes.len() - 1]).unwrap();
    assert_matches!(run.read("a", "x.safetensors"), Err(RunError::Integrity { path }) if path == file);
    fs::remove_file(&file).unwrap();
    assert_matches!(run.read("a", "x.safetensors"), Err(RunError::File { path, source }) if path == file && source.kind() == ErrorKind::NotFound);
    fs::write(&file, &bytes).unwrap();
    assert_eq!(value(&run, "a"), 1);
}

#[test]
fn a_manifest_of_another_format_or_none_is_refused() {
    let (_dir, path, run) = run();
    drop(run);
    let manifest = path.join(MANIFEST);
    let json = fs::read_to_string(&manifest).unwrap();
    fs::write(&manifest, json.replace("\"format\": 1", "\"format\": 2")).unwrap();
    assert_matches!(
        Run::open(&path, &base()),
        Err(RunError::Format {
            actual: 2,
            expected: 1,
            ..
        })
    );
    fs::write(&manifest, "{").unwrap();
    assert_matches!(Run::open(&path, &base()), Err(RunError::Manifest { path, source }) if path == manifest && source.is_eof());
    fs::remove_file(&manifest).unwrap();
    assert_matches!(Run::open(&path, &base()), Err(RunError::File { path, source }) if path == manifest && source.kind() == ErrorKind::NotFound);
}

#[test]
fn a_run_is_never_made_over_a_folder() {
    let (_dir, path, run) = run();
    drop(run);
    assert_matches!(Run::create(&path, "terms", &base()), Err(RunError::Checkpoint(FileError::Publish(PublishError::Exists(dest)))) if dest == path);
}

#[test]
fn a_retry_on_the_same_run_removes_the_save_that_failed_first() {
    let (_dir, path, mut run) = run();
    save(&mut run, 1);
    let generation = run.next_generation().unwrap();
    let _ = owned(&run, generation, "a", 2);
    let mut failing = run.stage(generation, "b").unwrap();
    failing.write("x.safetensors", &file(2)).unwrap();
    drop(failing);
    assert_eq!(save(&mut run, 3), 2);
    assert_eq!(value(&run, "a"), 3);
    assert_eq!(names(&path), ["g0000000001.a", "g0000000002.a", MANIFEST]);
}

#[test]
fn a_commit_takes_only_its_own_versions_folders() {
    let (_dir, _path, mut run) = run();
    let generation = run.next_generation().unwrap();
    let ahead = owned(&run, generation + 1, "a", 1);
    assert_matches!(
        run.commit(generation, 1, vec![ahead]),
        Err(RunError::Receipt { .. })
    );
    let (once, twice) = (
        owned(&run, generation, "a", 1),
        owned(&run, generation, "b", 1),
    );
    let other = {
        let (_d, _p, other) = self::run();
        owned(&other, generation, "c", 1)
    };
    assert_matches!(
        run.commit(generation, 1, vec![once, other]),
        Err(RunError::Receipt { .. })
    );
    assert_eq!(run.manifest().generation, 0);
    run.commit(generation, 1, vec![twice]).unwrap();
    assert_eq!(value(&run, "b"), 1);
}

#[test]
fn an_owners_file_is_a_plain_new_name_not_the_runs_own() {
    let (_dir, _path, run) = run();
    let mut owning = run.stage(1, "a").unwrap();
    for name in ["../x", "a/b", ".rheon-run", ".rheon-staged", ""] {
        assert_matches!(
            owning.write(name, &file(1)),
            Err(RunError::Name { .. }),
            "{name}"
        );
    }
    owning.write("x", &file(1)).unwrap();
    assert_matches!(owning.write("x", &file(2)), Err(RunError::Name { .. }));
    assert_matches!(run.stage(1, "../b"), Err(RunError::Owner { .. }));
}

#[test]
fn a_manifest_naming_another_folder_or_file_is_refused() {
    let (_dir, path, mut run) = run();
    save(&mut run, 1);
    drop(run);
    let manifest = path.join(MANIFEST);
    let json = fs::read_to_string(&manifest).unwrap();
    for (from, to) in [
        ("g0000000001.a", "g0000000000.a"),
        ("\"x.safetensors\"", "\"../x\""),
    ] {
        fs::write(&manifest, json.replace(from, to)).unwrap();
        assert_matches!(
            Run::open(&path, &base()),
            Err(RunError::Folder { .. } | RunError::Entry { .. }),
            "{to}"
        );
    }
    fs::write(&manifest, &json).unwrap();
    // A folder the manifest names is never removed.
    let run = Run::open(&path, &base()).unwrap();
    assert_eq!(value(&run, "a"), 1);
}

#[test]
fn a_receipt_of_a_save_attempt_before_is_refused_and_the_manifest_kept() {
    let (_dir, path, mut run) = run();
    save(&mut run, 1);
    let generation = run.next_generation().unwrap();
    let kept = owned(&run, generation, "a", 2);
    // A new attempt removes that folder, and may reuse its generation.
    assert_eq!(run.next_generation().unwrap(), generation);
    assert_matches!(
        run.commit(generation, 2, vec![kept]),
        Err(RunError::Receipt { .. })
    );
    assert_eq!((run.manifest().generation, value(&run, "a")), (1, 1));
    // Nor after the run is opened again: a first attempt's receipt, on the next opening's first attempt.
    drop(run);
    let mut run = Run::open(&path, &base()).unwrap();
    assert_eq!(run.next_generation().unwrap(), generation);
    let kept = owned(&run, generation, "a", 2);
    drop(run);
    let mut run = Run::open(&path, &base()).unwrap();
    assert_eq!(run.next_generation().unwrap(), generation);
    assert_matches!(
        run.commit(generation, 2, vec![kept]),
        Err(RunError::Receipt { .. })
    );
    assert_eq!((run.manifest().generation, value(&run, "a")), (1, 1));
}

#[test]
fn an_owners_file_never_replaces_one_the_file_system_takes_for_it() {
    let (_dir, _path, run) = run();
    let mut owning = run.stage(1, "a").unwrap();
    owning.write("x", &file(1)).unwrap();
    // Only where names differing in case are one file.
    let staged = fs::read_dir(run.dir()).unwrap().map(|e| e.unwrap().path());
    let staging = |p: &PathBuf| {
        p.file_name()
            .unwrap()
            .to_string_lossy()
            .starts_with(".a.staging.")
    };
    let folder = staged.into_iter().find(staging).unwrap();
    if folder.join("X").exists() {
        assert_matches!(owning.write("X", &file(2)), Err(_));
        assert_matches!(owning.write(".RHEON-RUN", &file(2)), Err(_));
    }
}

#[test]
fn a_commit_whose_manifest_is_unknown_stops_the_run_until_it_is_opened_again() {
    let (_dir, path, mut run) = run();
    save(&mut run, 1);
    let manifest = path.join(MANIFEST);
    let saved = fs::read(&manifest).unwrap();
    // A folder in its place: neither replaced nor read.
    fs::remove_file(&manifest).unwrap();
    fs::create_dir(&manifest).unwrap();
    let generation = run.next_generation().unwrap();
    let owned = owned(&run, generation, "a", 2);
    assert_matches!(run.commit(generation, 2, vec![owned]), Err(_));

    assert_matches!(
        run.read("a", "x.safetensors"),
        Err(RunError::Uncertain { .. })
    );
    assert_matches!(run.next_generation(), Err(RunError::Uncertain { .. }));
    assert_matches!(run.stage(generation, "a"), Err(RunError::Uncertain { .. }));
    fs::remove_dir(&manifest).unwrap();
    fs::write(&manifest, saved).unwrap();
    drop(run);
    let run = Run::open(&path, &base()).unwrap();
    assert_eq!(value(&run, "a"), 1);
}
