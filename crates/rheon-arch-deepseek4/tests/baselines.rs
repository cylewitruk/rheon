//! The made-up DeepSeek-V4.1's bytes, as its hand loader recorded them, in each profile, on the CPU and on Metal: after each step, its
//! logits and what each state keeps, named by the part that writes it and the state's place among that part's uses. A prompt, three
//! decodes, a check kept in part and two decodes after it; built of its spec, its n-gram tables gathered by the host from memory and
//! read from disk alike.

// The tables read from disk need Unix.
#![cfg(unix)]

mod common;

use std::collections::BTreeSet;

use common::{disk, fixtures, whole};
use rheon_backend_cpu::Backend as Cpu;
use rheon_core::{Drive, Profile, ReadBack};
use rheon_decoder::Layout;
use rheon_states::States;
use rheon_testing::{
    baselines::{self, KeptBytes, Named, Naming, Read},
    recorded::Recorded,
};

#[cfg(target_os = "macos")]
use rheon_backend_metal::{Backend as Metal, architecture};

const PROFILES: [Profile; 2] = [Profile::Replay, Profile::Native];

/// The states the made-up model keeps: each layer's window, the entries of each of its three sources, and the history of each of its
/// two n-gram parts.
const STATES: usize = 15;

/// The steps read.
const STEPS: usize = 7;

/// The baselines, as recorded.
fn recorded() -> Recorded {
    Recorded::new(fixtures().path("baselines"))
}

/// The name of the recording of `profile` on `backend`.
fn recording(profile: Profile, backend: &str) -> String {
    format!("{profile:?}_{backend}").to_lowercase()
}

/// Each step's logits as `steps.{n}.logits`, and each state of `layout` under its writer and its place among the writer's uses.
fn naming(layout: &Layout) -> Naming {
    let writers = baselines::writers(layout, None);
    assert_eq!(writers.len(), STATES, "states written");
    Naming {
        scores: "logits",
        writers: (writers.iter())
            .map(|(&state, writer)| (state, writer.by_use()))
            .collect(),
    }
}

/// The steps of the fixture's tokens `t`: a prompt of 9 rows, ending inside a group of two rows and a candidate block; three decodes;
/// a check of three rows, its last not the fixture's (`other`), of which the first two are kept; then two decodes.
fn reads<'a>(t: &'a [u32], other: &'a [u32; 3]) -> [Read<'a>; STEPS] {
    let decode = |at: usize| Read::of(&t[at..=at]);
    let check = Read {
        tokens: other,
        next: None,
        kept: Some(2),
    };
    [
        Read::of(&t[..9]),
        decode(9),
        decode(10),
        decode(11),
        check,
        decode(14),
        decode(15),
    ]
}

/// The bytes of `model` of `layout` over the fixture's [`reads`], of a sequence that starts `empty`.
fn of<B, A, S>(b: &B, model: (&A, &A::Config), empty: States<B, S>, layout: &Layout) -> Named
where
    B: ReadBack,
    S: KeptBytes<B>,
    A: Drive<B, State = States<B, S>>,
{
    let (t, _) = whole::tokens();
    let (_, vocab) = model.0.scores();
    let other = [t[12], t[13], (t[14] + 7) % u32::try_from(vocab).unwrap()];
    assert_ne!(other[2], t[14]);
    baselines::baseline(b, model, empty, &reads(&t, &other), &naming(layout))
}

/// The bytes of the made-up model in `profile` on `b`, built of its spec: its n-gram tables gathered by the host from memory, then read
/// from disk, the same. Each name is once, and each state is there.
fn bytes<B: whole::Runs>(b: &B, profile: Profile) -> Vec<u8> {
    let c = whole::profiled(profile);

    let model = whole::model(b, &c);
    let layout = model.config().resolved().layout();
    let from_host = of(b, (&model, model.config()), model.state().unwrap(), layout);
    let from_disk = {
        let folder = disk::checkpoint();
        let model = disk::from_disk(b, &c, folder.path());
        let layout = model.config().resolved().layout();
        of(b, (&model, model.config()), model.state().unwrap(), layout)
    };
    assert!(
        from_host == from_disk,
        "{profile:?}: tables from disk give other bytes"
    );

    let names: BTreeSet<&str> = from_host.iter().map(|(name, _)| name.as_str()).collect();
    assert_eq!(names.len(), from_host.len(), "{profile:?}: a name twice");

    // Every state is kept after each step, under its writer's name.
    let writers = naming(layout).writers;
    for step in 0..STEPS {
        for writer in writers.values() {
            let under = format!("steps.{step}.{writer}.");
            let kept = names.iter().any(|name| name.starts_with(&under));
            assert!(kept, "{profile:?}: no {under}*");
        }
    }

    baselines::file(&from_host)
}

#[test]
fn the_model_keeps_its_bytes_on_the_cpu() {
    for profile in PROFILES {
        recorded().check_tensors(&recording(profile, "cpu"), &bytes(&Cpu::new(), profile));
    }
}

#[cfg(target_os = "macos")]
#[test]
fn the_model_keeps_its_bytes_on_metal() {
    let gpu = architecture().unwrap();
    for profile in PROFILES {
        let got = bytes(&Metal::new().unwrap(), profile);
        recorded().check_gpu_tensors(&gpu, &recording(profile, "metal"), &got);
    }
}
