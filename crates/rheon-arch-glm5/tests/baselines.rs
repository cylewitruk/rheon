//! The made-up GLM-5's bytes, as its hand loader recorded them, in each profile, on the CPU and on Metal: after each step, its logits
//! and what each state keeps, named by the part that writes it and the state's place among that part's uses. Its layer that guesses
//! runs: prompts whose last row waits, checks kept whole and in part, and decodes; then a fork of the sequence after its first step,
//! whose waiting row is paired with a token of its own.

use std::{collections::BTreeSet, sync::Arc};

use rheon_arch_glm5::{
    Config, Glm, Preset,
    testing::{
        fixtures,
        steps::{self as made, Engine, Format, Made, OnDemandStore, Runs},
    },
};
use rheon_backend_cpu::Backend as Cpu;
use rheon_core::{DType, Profile, Sequence};
use rheon_decoder::Model as _;
use rheon_layers::moe::OnHost;
use rheon_quant_mlx::Affine;
use rheon_testing::{
    baselines::{self, Named, Naming, Read},
    recorded::Recorded,
};

#[cfg(target_os = "macos")]
use rheon_backend_metal::{Backend as Metal, architecture};

const PROFILES: [Profile; 2] = [Profile::Replay, Profile::Native];

/// The steps read before the fork, and after it on both sequences.
const STEPS: usize = 7;

/// The baselines, as recorded.
fn recorded() -> Recorded {
    Recorded::new(fixtures().path("baselines"))
}

/// The name of the recording of `profile` on `backend`.
fn recording(profile: Profile, backend: &str) -> String {
    format!("{profile:?}_{backend}").to_lowercase()
}

/// The made-up model with its layer that guesses, four-bit in `bf16`, in `profile`.
fn config(profile: Profile) -> Config {
    made::guessing(made::drafting(DType::BF16).with_profile(profile))
}

/// Each step's logits as `steps.{n}.logits`, and each state, of the trunk and of the layer that guesses, under its writer and its
/// place among the writer's uses.
fn naming(config: &Config) -> Naming {
    let layout = Glm::<Preset<Affine>>::layout(config).unwrap();
    let draft = Glm::<Preset<Affine>>::draft(config).unwrap();
    let writers = baselines::writers(&layout, draft.as_ref());
    Naming {
        scores: "logits",
        writers: (writers.iter())
            .map(|(&state, writer)| (state, writer.by_use()))
            .collect(),
    }
}

/// The ids read, of the model's vocabulary.
fn tokens() -> Vec<u32> {
    let tokens = (0..24).map(|i: usize| (i * 7 + i * i + i / 5) % made::VOCAB);
    tokens.map(|token| u32::try_from(token).unwrap()).collect()
}

/// A step of `tokens`, of which it keeps `kept` rows, after which `next` is read, as the model reads it: with no token after its rows,
/// a prompt whose last row waits; with one, a decoded token or a check.
fn read((tokens, kept, next): (&[u32], usize, Option<u32>)) -> Read<'_> {
    Read {
        tokens,
        next,
        kept: (next.is_some() && tokens.len() > 1).then_some(kept),
    }
}

/// The steps of the recorded guesses ([`made::guessing_steps`]).
fn steps(t: &[u32]) -> [Read<'_>; STEPS] {
    made::guessing_steps(t).map(read)
}

/// The bytes of `named` that are named `name`.
fn bytes_of<'a>(named: &'a Named, name: &str) -> &'a [u8] {
    let at = named.iter().find(|(given, _)| given == name);
    at.map(|(_, bytes)| bytes.as_slice()).unwrap()
}

/// Whether `named` keeps anything of `writer`'s states after step `step`.
fn keeps(named: &Named, step: usize, writer: &str) -> bool {
    let under = format!("steps.{step}.{writer}.");
    named.iter().any(|(name, _)| name.starts_with(&under))
}

/// The bytes of the model in `profile` on `backend`: [`steps`] of one sequence, then those after its first step again, of a fork
/// made there whose waiting row is paired with other tokens, under `fork.`.
fn bytes<B: Runs>(backend: Arc<B>, profile: Profile) -> Vec<u8> {
    let config = config(profile);
    let naming = naming(&config);
    let made = Made::new(DType::BF16, Format::FourBit);
    let engine: Engine<B, OnDemandStore<B>, OnHost> = Engine::on_demand(backend, config, &made, 12);
    let model = engine.model();
    let (b, of) = (engine.backend(), (model, model.config()));
    let t = tokens();
    let steps = steps(&t);

    // The sequence, its first step, and a fork of it there; then the sequence's other steps.
    let mut first = Sequence::new(model.state().unwrap());
    let mut named = baselines::steps_of(b, of, &mut first, &steps[..1], &naming, 0);
    let mut fork = Sequence::new(model.state().unwrap());
    fork.restore(first.checkpoint()).unwrap();
    named.extend(baselines::steps_of(
        b,
        of,
        &mut first,
        &steps[1..],
        &naming,
        1,
    ));

    // The fork pairs the row that waits with other tokens, then reads what the sequence did: at step 2, the same tokens, after
    // other rows kept, give other logits.
    let mut after = steps;
    after[1] = read((&t[13..20], 7, None));
    let forked = baselines::steps_of(b, of, &mut fork, &after[1..], &naming, 1);
    let logits = "steps.2.logits";
    assert_ne!(
        bytes_of(&forked, logits),
        bytes_of(&named, logits),
        "{profile:?}: the fork read as the sequence did"
    );

    // Each state is kept after each step, but the row that waits: kept after the prompts, which leave their last row waiting, and
    // not after a decoded token or a check, which read the token after their rows.
    let waiting = "draft.waiting.use.0";
    for (step, read) in steps.iter().enumerate() {
        for writer in naming.writers.values().filter(|writer| *writer != waiting) {
            assert!(
                keeps(&named, step, writer),
                "{profile:?}: no steps.{step}.{writer}.*"
            );
        }
        assert_eq!(
            keeps(&named, step, waiting),
            read.next.is_none(),
            "{profile:?}: step {step}'s waiting row"
        );
        if step > 0 {
            let waits = after[step].next.is_none();
            assert_eq!(
                keeps(&forked, step, waiting),
                waits,
                "{profile:?}: the fork's step {step}'s waiting row"
            );
        }
    }

    named.extend(
        forked
            .into_iter()
            .map(|(name, bytes)| (format!("fork.{name}"), bytes)),
    );
    let once: BTreeSet<&str> = named.iter().map(|(name, _)| name.as_str()).collect();
    assert_eq!(once.len(), named.len(), "{profile:?}: a name twice");
    baselines::file(&named)
}

#[test]
fn the_model_keeps_its_bytes_on_the_cpu() {
    for profile in PROFILES {
        let got = bytes(Arc::new(Cpu::new()), profile);
        recorded().check_tensors(&recording(profile, "cpu"), &got);
    }
}

#[cfg(target_os = "macos")]
#[test]
fn the_model_keeps_its_bytes_on_metal() {
    let gpu = architecture().unwrap();
    for profile in PROFILES {
        let got = bytes(Arc::new(Metal::new().unwrap()), profile);
        recorded().check_gpu_tensors(&gpu, &recording(profile, "metal"), &got);
    }
}
