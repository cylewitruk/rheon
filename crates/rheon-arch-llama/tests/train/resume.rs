//! Saving and going on: a run that stops goes on as if it hadn't, and a version that doesn't fit is refused, changing nothing.

#[cfg(unix)]
use std::error::Error as _;
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt as _;
use std::{collections::BTreeMap, fs};

use rheon_core::{Error, Result, TensorDesc, TensorFile};
use rheon_layers::base::decode;
use rheon_train::{OWNER, Run, STATE, SavesState, TERMS};
#[cfg(unix)]
use rheon_weights_safetensors::{Error as FileError, PublishError};

use super::*;

type Lora<P = Adam> = Trainer<Backend, Adapted, Queue, CrossEntropy, P>;

/// The model with each term at its identity: `B` zero.
fn identity() -> (Adapted, Running) {
    adapted(|_, a, b| (a, vec![0.0; b.len()]))
}

/// `n` updates of the fixture's.
fn updates<P: Optimizer<Backend>>(trainer: &mut Lora<P>, n: usize) {
    for _ in 0..n {
        trainer.update(&update()).unwrap();
    }
}

#[test]
fn stopping_and_going_on_is_bitwise_a_run_that_never_stopped() {
    let all = products();
    let (_dir, path, mut run) = new_run();
    let mut first = trainer(fixture_model(), &all, adam());
    updates(&mut first, 2);
    first.save(&mut run, "two").unwrap();
    updates(&mut first, 2);
    drop(run);
    let run = Run::open(&path, &version()).unwrap();
    let mut second = trainer(identity(), &all, adam());
    assert_eq!(second.go_on(&run).unwrap(), "two");
    assert_eq!(second.count(), 2);
    updates(&mut second, 2);
    assert_eq!(second.count(), first.count());
    assert_eq!(snapshot(second.model()), snapshot(first.model()));
    assert_eq!(moments(&second, &run), moments(&first, &run));
}

#[test]
fn a_save_after_an_update_with_nothing_to_learn_keeps_its_own_data_place() {
    let all = products();
    let (_dir, _path, mut run) = new_run();
    let mut first = trainer(fixture_model(), &all, adam());
    updates(&mut first, 1);
    assert_eq!(first.save(&mut run, "one").unwrap(), 1);
    let masked: Vec<Example> = (update().into_iter())
        .map(|mut e| {
            e.mask.fill(false);
            e
        })
        .collect();
    assert_eq!(first.update(&masked).unwrap(), None);
    assert_eq!(first.save(&mut run, "one, then none").unwrap(), 2);
    let mut second = trainer(identity(), &all, adam());
    assert_eq!(second.go_on(&run).unwrap(), "one, then none");
    assert_eq!(second.count(), 1);
}

#[test]
fn saved_terms_serve_as_the_trained_model() {
    let all = products();
    let (_dir, _path, mut run) = new_run();
    let mut trained = trainer(fixture_model(), &all, adam());
    updates(&mut trained, 2);
    trained.save(&mut run, "").unwrap();
    let file = run.read(OWNER, TERMS).unwrap();
    let (model, config) = base();
    let (_, records) = decode::<Backend, LowRank>(&Backend::new(), &file, &version()).unwrap();
    let served = trainer(
        (model.with_term_records(records).unwrap(), config),
        &all,
        adam(),
    );
    assert_eq!(snapshot(served.model()), snapshot(trained.model()));
    let loss = |t: &Lora| t.gradients(&update()).unwrap().unwrap().loss.to_bits();
    assert_eq!(loss(&served), loss(&trained));
}

#[test]
fn a_save_that_stops_leaves_the_version_before_to_go_on_from() {
    let all = products();
    let (_dir, path, mut run) = new_run();
    let mut first = trainer(fixture_model(), &all, adam());
    updates(&mut first, 1);
    first.save(&mut run, "one").unwrap();
    let saved = (snapshot(first.model()), moments(&first, &run));
    updates(&mut first, 1);
    // Stopped after its terms' file.
    let generation = run.next_generation().unwrap();
    let [(name, terms), _] = first.files(&run, generation, "two").unwrap();
    let mut owning = run.stage(generation, OWNER).unwrap();
    owning.write(name, &terms).unwrap();
    drop(owning);
    // Its owner published, a second simulated owner failed.
    let files = first.files(&run, generation, "two").unwrap();
    let mut owning = run.stage(generation, OWNER).unwrap();
    for (name, file) in &files {
        owning.write(name, file).unwrap();
    }
    owning.publish().unwrap();
    let mut peer = run.stage(generation, "peer").unwrap();
    peer.write(TERMS, &files[0].1).unwrap();
    drop(peer);
    drop(run);
    let run = Run::open(&path, &version()).unwrap();
    let mut second = trainer(identity(), &all, adam());
    assert_eq!(second.go_on(&run).unwrap(), "one");
    assert_eq!((snapshot(second.model()), moments(&second, &run)), saved);
    // Bitwise a run that saved there, and went on.
    let mut clean = trainer(fixture_model(), &all, adam());
    updates(&mut clean, 2);
    updates(&mut second, 1);
    assert_eq!(snapshot(second.model()), snapshot(clean.model()));
}

/// Checks that a trainer going on from the run at `path`, saved with "two" after two updates, is bitwise a trainer of four updates
/// that never stopped: its records, moments and count.
fn goes_on_as_never_stopped(path: &Path) {
    let all = products();
    let run = Run::open(path, &version()).unwrap();
    let mut second = trainer(identity(), &all, adam());
    assert_eq!(second.go_on(&run).unwrap(), "two");
    updates(&mut second, 2);
    let mut clean = trainer(fixture_model(), &all, adam());
    updates(&mut clean, 4);
    assert_eq!(second.count(), clean.count());
    assert_eq!(snapshot(second.model()), snapshot(clean.model()));
    assert_eq!(moments(&second, &run), moments(&clean, &run));
}

#[test]
fn a_trainer_goes_on_from_a_save_whose_writer_died_just_after_the_manifests_rename() {
    let (_dir, path, mut run) = new_run();
    let mut writer = trainer(fixture_model(), &products(), adam());
    updates(&mut writer, 2);
    // The manifest renamed, the writer gone: its run and trainer with it. A save does nothing after the rename but sync the
    // folder, which changes nothing a later open reads; so it leaves what a writer gone just after the rename does.
    writer.save(&mut run, "two").unwrap();
    drop((run, writer));
    goes_on_as_never_stopped(&path);
}

// Unix permissions keep the folder from being opened.
#[cfg(unix)]
#[test]
fn a_trainer_goes_on_from_a_save_whose_folder_failed_to_sync_after_the_manifests_rename() {
    let (_dir, path, mut run) = new_run();
    let mut writer = trainer(fixture_model(), &products(), adam());
    updates(&mut writer, 2);
    // The save's steps by hand: its owner's folder published, then the manifest replaced in a folder that can't be synced.
    let generation = run.next_generation().unwrap();
    let mut owning = run.stage(generation, OWNER).unwrap();
    for (name, file) in writer.files(&run, generation, "two").unwrap() {
        owning.write(name, &file).unwrap();
    }
    let owned = owning.publish().unwrap();
    let mode = |m: u32| fs::set_permissions(&path, fs::Permissions::from_mode(m)).unwrap();
    mode(0o300);
    if fs::File::open(&path).is_ok() {
        // Permissions don't hold this process back: nothing to test here.
        mode(0o755);
        eprintln!("skipped: permissions don't keep this process from opening the run's folder");
        return;
    }
    let got = run.commit(generation, writer.count(), vec![owned]);
    mode(0o755);
    assert_matches!(got, Err(Error::Operation(cause)) if matches!(cause.source().and_then(|e| e.downcast_ref()),Some(FileError::Publish(PublishError::Sync{..}))));
    assert_eq!(run.manifest().generation, generation);
    drop((run, writer));
    goes_on_as_never_stopped(&path);
}

/// Adam under another name.
struct Other;

impl Optimizer<Backend> for Other {
    type State = <Adam as Optimizer<Backend>>::State;

    fn state(&self, backend: &Backend, params: &[&Buffer]) -> Result<Self::State> {
        adam().state(backend, params)
    }

    fn step(
        &self,
        backend: &Backend,
        batch: &mut <Backend as Device>::Batch,
        numbered: (u32, &Self::State),
        params: &[&Buffer],
        gradients: &[&Buffer],
    ) -> Result<(Vec<Buffer>, Self::State)> {
        adam().step(backend, batch, numbered, params, gradients)
    }
}

impl SavesState<Backend> for Other {
    const KIND: &'static str = "other";

    fn settings(&self) -> BTreeMap<String, String> {
        SavesState::<Backend>::settings(&adam())
    }

    fn write(backend: &Backend, state: &Self::State) -> Result<Vec<(String, TensorDesc, Vec<u8>)>> {
        <Adam as SavesState<Backend>>::write(backend, state)
    }

    fn read(
        backend: &Backend,
        params: &[&Buffer],
        fields: &BTreeMap<&str, TensorView<'_>>,
    ) -> Result<Self::State> {
        <Adam as SavesState<Backend>>::read(backend, params, fields)
    }
}

/// A change to a version's terms' and state's files.
type Change = dyn FnOnce(&mut TensorFile, &mut TensorFile);

/// Saves `trainer`'s version into `run` with its files changed by `change`, made as if of a generation `ahead` of its own.
fn save_changed<P: SavesState<Backend>>(
    run: &mut Run,
    trainer: &Lora<P>,
    ahead: u64,
    change: impl FnOnce(&mut TensorFile, &mut TensorFile),
) {
    let saved = run.next_generation().unwrap();
    let [(_, mut terms), (_, mut state)] = trainer.files(run, saved + ahead, "").unwrap();
    change(&mut terms, &mut state);
    let mut owning = run.stage(saved, OWNER).unwrap();
    owning.write(TERMS, &terms).unwrap();
    owning.write(STATE, &state).unwrap();
    let owned = owning.publish().unwrap();
    run.commit(saved, trainer.count(), vec![owned]).unwrap();
}

/// That going on from `run` with `going` is refused, saying `why`, and changes nothing: its records, moments, count and identity.
fn refused<P: SavesState<Backend>>(run: &Run, mut going: Lora<P>, (case, why): (&str, &str)) {
    let before = (snapshot(going.model()), moments(&going, run), going.count());
    let old = going.model().state().unwrap();
    let got = going.go_on(run);
    assert_matches!(got, Err(e) if e.to_string().contains(why), "{case}");
    let after = (snapshot(going.model()), moments(&going, run), going.count());
    assert!(after == before, "{case}");
    run_in(going.model(), old).unwrap();
}

#[test]
fn a_version_that_isnt_this_trainers_is_refused_changing_nothing() {
    let all = products();
    let (_dir, _path, mut run) = new_run();
    let mut saver = trainer(fixture_model(), &all, adam());
    updates(&mut saver, 1);
    saver.save(&mut run, "").unwrap();
    let other_rate = Adam {
        rate: 2e-2,
        ..adam()
    };
    refused(
        &run,
        trainer(identity(), &all, other_rate),
        ("settings", "of settings"),
    );
    refused(
        &run,
        trainer(identity(), &all, Other),
        ("kind", "of optimizer adam"),
    );
    refused(
        &run,
        trainer(identity(), &all[..3], adam()),
        ("keys", "of keys"),
    );
    let cases: [(&str, &str, u64, Box<Change>); 8] = [
        (
            "a state's fields missing",
            "fields of Adam's state",
            0,
            Box::new(|_, state| {
                (state.tensors).retain(|name, _| !name.starts_with("parts.0.keys.queries."));
            }),
        ),
        (
            "a state unnamed",
            "of states of",
            0,
            Box::new(|_, state| {
                let named = state.metadata.get_mut("rheon.states").unwrap();
                *named = named.replace("\"ends.head\",", "");
            }),
        ),
        (
            "moments of other sizes",
            "Adam's m0",
            0,
            Box::new(|_, state| {
                let (desc, bytes) = state.tensors.get_mut("parts.1.gate.m0").unwrap();
                *desc = TensorDesc::new(desc.dtype, [desc.shape[0] - 1]);
                bytes.truncate(bytes.len() - 4);
            }),
        ),
        (
            "no data place",
            "without rheon.data",
            0,
            Box::new(|_, state| {
                state.metadata.remove("rheon.data");
            }),
        ),
        (
            "another base",
            "of model",
            0,
            Box::new(|terms, _| {
                (terms.metadata).insert("rheon.base.revision".into(), "other".into());
            }),
        ),
        (
            "other products",
            "none at the model's",
            0,
            Box::new(|terms, _| {
                (terms.tensors).retain(|name, _| !name.starts_with("ends.head."));
                (terms.metadata).retain(|name, _| !name.starts_with("ends.head."));
            }),
        ),
        (
            "another place",
            "added Inside",
            0,
            Box::new(|terms, _| {
                (terms.metadata).insert("ends.head.at".into(), "inside".into());
            }),
        ),
        (
            "another generation",
            "of generation",
            5,
            Box::new(|_, _| {}),
        ),
    ];
    for (case, why, ahead, change) in cases {
        save_changed(&mut run, &saver, ahead, change);
        refused(&run, trainer(identity(), &all, adam()), (case, why));
        // Also a trainer that has stepped, its moments kept.
        let mut stepped = trainer(identity(), &all, adam());
        updates(&mut stepped, 1);
        refused(&run, stepped, (case, why));
    }
}

#[test]
fn training_and_saving_leave_the_base_checkpoint_as_it_was() {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/model_plain_f32.safetensors");
    let before = fs::read(&path).unwrap();
    let (_dir, _path, mut run) = new_run();
    let mut trainer = trainer(fixture_model(), &products(), adam());
    updates(&mut trainer, 1);
    trainer.save(&mut run, "").unwrap();
    assert_eq!(fs::read(&path).unwrap(), before);
}

#[test]
fn a_trainer_goes_on_only_from_a_saved_version() {
    let (_dir, _path, run) = new_run();
    let mut trainer = trainer(identity(), &products(), adam());
    assert_matches!(trainer.go_on(&run), Err(Error::InvalidConfig(m)) if m.contains("no version"));
}

#[test]
fn a_trainer_of_the_same_keys_in_another_order_goes_on() {
    let all = products();
    let (_dir, _path, mut run) = new_run();
    let mut first = trainer(fixture_model(), &all, adam());
    updates(&mut first, 1);
    first.save(&mut run, "one").unwrap();
    let reversed: Vec<String> = all.iter().rev().cloned().collect();
    let mut second = trainer(identity(), &reversed, adam());
    assert_eq!(second.go_on(&run).unwrap(), "one");
    assert_eq!(snapshot(second.model()), snapshot(first.model()));
}
