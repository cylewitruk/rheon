//! The ready-made engine on a made-up folder, on Metal: each pick, and its log probabilities, held to the bytes recorded before the
//! engines moved onto the builder, which builds them now. Every store's room gives the same bytes.

#![cfg(target_os = "macos")]

use rheon::{
    Dense, Engine, Result,
    family::Tensors,
    metal,
    quant_mlx::Affine,
    safetensors::Checkpoint,
    sample::{Chooser, Limit, TokenEngine},
    sched_single::{self, Held},
    settings::Layers,
};
use rheon_arch_glm5::{
    family::{Glm5, REFERENCE},
    testing::{self as glm5, ComposedFamily},
};

/// The prompt every run reads.
const PROMPT: [u32; 10] = [1, 7, 3, 2, 8, 4, 6, 1, 3, 5];
/// The prompt of runs that guess: longer than a chunk ([`CHUNK`]) whose rows a replay rounds in stages.
const LONG: [u32; 30] = [
    1, 7, 3, 2, 8, 4, 6, 1, 3, 5, 9, 2, 7, 7, 4, 1, 8, 3, 6, 2, 5, 9, 1, 4, 3, 8, 2, 6, 7, 5,
];
/// Tokens of a prompt's step, past the 16 rows that a replay rounds alone.
const CHUNK: usize = 20;
/// Tokens decoded after it, at most.
const NEW: usize = 24;
/// The most likely tokens reported with each pick.
const TOP: u8 = 4;

/// Guesses of the token after next that a run checked, and those that were right.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Guesses {
    checked: usize,
    right: usize,
}

/// The picks of a greedy run of `engine` over `prompt`, then, after a reset, those of a run reporting log probabilities: each pick's
/// token, then the second run's log probabilities, as bytes. If `guessing` says what `engine` holds and guesses, each pick of the
/// greedy run, whose chooser lets guesses be checked, is followed by the guess it had, `u32::MAX` for none; and checked guesses are
/// counted.
fn picks<E: TokenEngine>(
    engine: &mut E,
    prompt: &[u32],
    reset: impl Fn(&mut E) -> Result<()>,
    guessing: impl Fn(&E) -> Option<(Held, Option<u32>)>,
) -> (Vec<u8>, Guesses) {
    let logprobs = Chooser {
        logprobs: Some(TOP),
        ..Chooser::greedy()
    };
    let (mut bytes, mut guesses) = (Vec::new(), Guesses::default());
    for (at, chooser) in [Chooser::greedy(), logprobs].iter().enumerate() {
        if at > 0 {
            reset(engine).unwrap();
        }
        engine.read(prompt, chooser, &Limit::None).unwrap();
        for _ in 0..NEW {
            // A returned pick is read with the guess after it, which a right guess leaves held, ready to return.
            let before = guessing(engine).filter(|_| chooser.guesses());
            let pick = engine.decode(chooser, &Limit::None).unwrap();
            bytes.extend(pick.token.to_le_bytes());
            if let Some((held, guess)) = before {
                bytes.extend(guess.unwrap_or(u32::MAX).to_le_bytes());
                if matches!(held, Held::Returned(_)) && guess.is_some() {
                    guesses.checked += 1;
                    let right =
                        guessing(engine).is_some_and(|(held, _)| matches!(held, Held::Ready(_)));
                    guesses.right += usize::from(right);
                }
            }
            if let Some(logprobs) = &pick.logprobs {
                bytes.extend(logprobs.chosen.to_bits().to_le_bytes());
                for likely in &logprobs.top {
                    bytes.extend(likely.token.to_le_bytes());
                    bytes.extend(likely.logprob.to_bits().to_le_bytes());
                }
            }
            if engine.ends().contains(&pick.token) {
                break;
            }
        }
    }
    (bytes, guesses)
}

/// The picks of `$model`, a GLM-5 for the builder, over `prompt`, with the reference's tuning and each of `changes`, and its guesses if
/// `guessing`: in affine that quantizes nothing, and the same unquantized.
macro_rules! picks_of {
    ($model:ty, $prompt:expr, $changes:expr, $guessing:expr) => {{
        let (prompt, changes, guessing): (&[u32], &[&str], bool) = ($prompt, $changes, $guessing);
        let folder = glm5::guessing_folder();
        let tensors = Checkpoint::read(&folder.0).unwrap();
        // Room for every expert.
        let mut layers = Layers::new()
            .toml(REFERENCE)
            .change("store.gib=1")
            .unwrap()
            .change("store.slots=15")
            .unwrap();
        // A GPU kept awake gives the same bytes, and slows a virtual one.
        for change in ["host.awake=false"].iter().chain(changes) {
            layers = layers.change(change).unwrap();
        }
        macro_rules! alone {
            ($form:ty) => {{
                let mut ready = Engine::for_model::<$model>()
                    .with_tensors(Tensors::new(&folder.0, &tensors).stored_as::<$form>())
                    .using_backend(metal::Backend::new().unwrap())
                    .with_settings(layers.clone().settings().unwrap())
                    .build()
                    .unwrap();
                let got = picks(
                    ready.engine(),
                    prompt,
                    sched_single::Engine::reset,
                    |engine| guessing.then(|| (engine.held(), engine.guess())),
                );
                ready.finish(Ok(())).unwrap();
                got
            }};
        }
        let affine = alone!(Affine);
        assert_eq!(alone!(Dense), affine);
        affine
    }};
}

/// GLM-5 alone, with the reference's tuning, without its extra layer, and each of `changes`: in affine that quantizes nothing, and the
/// same unquantized.
fn glm5_alone(changes: &[&str]) -> Vec<u8> {
    let without = ["model.drafts=false"];
    glm5_picks(&PROMPT, &[&without, changes].concat(), false).0
}

/// The picks of GLM-5 alone over `prompt`, with the reference's tuning and each of `changes`, and its guesses if `guessing`.
fn glm5_picks(prompt: &[u32], changes: &[&str], guessing: bool) -> (Vec<u8>, Guesses) {
    picks_of!(Glm5, prompt, changes, guessing)
}

/// The same, its latent attention by parts.
fn by_parts_picks(prompt: &[u32], changes: &[&str], guessing: bool) -> (Vec<u8>, Guesses) {
    picks_of!(ComposedFamily, prompt, changes, guessing)
}

/// Checks `bytes` against those recorded on Metal as `name`.
fn recorded(name: &str, bytes: &[u8]) {
    let gpu = rheon_backend_metal::architecture().unwrap();
    rheon_testing::recorded!().check_gpu(&gpu, name, bytes);
}

/// Compares `bytes` with those recorded on Metal as `name`, never recording them: by parts, the whole op's bytes.
fn compared(name: &str, bytes: &[u8]) {
    let gpu = rheon_backend_metal::architecture().unwrap();
    rheon_testing::recorded!().compare_gpu(&gpu, name, bytes);
}

/// Every expert, and guesses of those of the next layers.
#[test]
fn glm5_alone_with_every_expert() {
    recorded("glm5_alone_metal", &glm5_alone(&[]));
}

/// Room for a few experts.
#[test]
fn glm5_alone_with_room_for_a_few() {
    recorded("glm5_alone_metal", &glm5_alone(&["store.slots=4"]));
}

/// Both, its latent attention by parts.
#[test]
fn by_parts_alone() {
    let without = ["model.drafts=false"];
    for changes in [&without[..], &[without[0], "store.slots=4"]] {
        compared(
            "glm5_alone_metal",
            &by_parts_picks(&PROMPT, changes, false).0,
        );
    }
}

/// The changes of a run that guesses in `profile`: a prompt in chunks of [`CHUNK`] tokens.
fn guessing_changes(profile: &str) -> [String; 2] {
    [
        format!("model.profile={profile}"),
        format!("engine.chunk={CHUNK}"),
    ]
}

/// With its layer that guesses and the device picking, as the reference runs, in each profile: a prompt in chunks of [`CHUNK`]
/// tokens, the first scoring no row, then checks of its guesses that the host decides.
#[test]
fn glm5_guessing() {
    for profile in ["native", "replay"] {
        let changes = guessing_changes(profile);
        let changes: Vec<&str> = changes.iter().map(String::as_str).collect();
        let (bytes, guesses) = glm5_picks(&LONG, &changes, true);

        // Guesses were made and checked. The made-up layer that guesses is wrong on this prompt, so every check keeps part of its
        // rows; checks that keep all are among the device tests' recordings.
        assert!(guesses.checked > 0, "{profile}: {guesses:?}");
        recorded(&format!("glm5_guessing_{profile}_metal"), &bytes);
    }
}

/// The same, its latent attention by parts.
#[test]
fn by_parts_guessing() {
    for profile in ["native", "replay"] {
        let changes = guessing_changes(profile);
        let changes: Vec<&str> = changes.iter().map(String::as_str).collect();
        let (bytes, guesses) = by_parts_picks(&LONG, &changes, true);
        assert!(guesses.checked > 0, "{profile}: {guesses:?}");
        compared(&format!("glm5_guessing_{profile}_metal"), &bytes);
    }
}
