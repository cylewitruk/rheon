//! The ready-made engine on a made-up folder, on Metal: each pick, and its log probabilities, held to the bytes recorded before the
//! engines moved onto the builder, which builds them now. Every store's room gives the same bytes.

#![cfg(target_os = "macos")]

use objc2_metal::{MTLCreateSystemDefaultDevice, MTLDevice as _};
use rheon::{
    Dense, Engine, Result,
    family::Tensors,
    metal,
    quant_mlx::Affine,
    safetensors::Checkpoint,
    sample::{Chooser, Limit, TokenEngine},
    sched_single,
    settings::Layers,
};
use rheon_arch_glm5::{
    family::{Glm5, REFERENCE},
    testing as glm5,
};
use rheon_testing::{fixtures, recorded::Recorded};

/// Checks `bytes`, which the GPU made, against those recorded as `name`, on the kind of GPU they were recorded on.
fn check_gpu(name: &str, bytes: &[u8]) {
    let device = MTLCreateSystemDefaultDevice().expect("a Metal device");
    let gpu = device.architecture().name().to_string();
    Recorded::new(fixtures!().path("recorded")).check_gpu(&gpu, name, bytes);
}

/// The prompt every run reads.
const PROMPT: [u32; 10] = [1, 7, 3, 2, 8, 4, 6, 1, 3, 5];
/// Tokens decoded after it, at most.
const NEW: usize = 24;
/// The most likely tokens reported with each pick.
const TOP: u8 = 4;

/// The picks of a greedy run of `engine` over [`PROMPT`], then, after a reset, those of a run reporting log probabilities: each pick's
/// token, then the second run's log probabilities, as bytes.
fn picks<E: TokenEngine>(engine: &mut E, reset: impl Fn(&mut E) -> Result<()>) -> Vec<u8> {
    let logprobs = Chooser {
        logprobs: Some(TOP),
        ..Chooser::greedy()
    };
    let mut bytes = Vec::new();
    for (at, chooser) in [Chooser::greedy(), logprobs].iter().enumerate() {
        if at > 0 {
            reset(engine).unwrap();
        }
        engine.read(&PROMPT, chooser, &Limit::None).unwrap();
        for _ in 0..NEW {
            let pick = engine.decode(chooser, &Limit::None).unwrap();
            bytes.extend(pick.token.to_le_bytes());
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
    bytes
}

/// GLM-5 alone, with the reference's tuning, without its extra layer, and each of `changes`: in affine that quantizes nothing, and the
/// same unquantized.
fn glm5_alone(changes: &[&str]) -> Vec<u8> {
    let folder = glm5::folder();
    let tensors = Checkpoint::read(&folder.0).unwrap();
    // Room for every expert.
    let mut layers = Layers::new()
        .toml(REFERENCE)
        .change("store.gib=1")
        .unwrap()
        .change("store.slots=15")
        .unwrap();
    for change in ["model.drafts=false"].iter().chain(changes) {
        layers = layers.change(change).unwrap();
    }
    macro_rules! alone {
        ($form:ty) => {{
            let mut ready = Engine::for_model::<Glm5>()
                .with_tensors(Tensors::new(&folder.0, &tensors).stored_as::<$form>())
                .using_backend(metal::Backend::new().unwrap())
                .with_settings(layers.clone().settings().unwrap())
                .build()
                .unwrap();
            let got = picks(ready.engine(), sched_single::Engine::reset);
            ready.finish(Ok(())).unwrap();
            got
        }};
    }
    let affine = alone!(Affine);
    assert_eq!(alone!(Dense), affine);
    affine
}

/// Every expert, and guesses of those of the next layers.
#[test]
fn glm5_alone_with_every_expert() {
    check_gpu("glm5_alone_metal", &glm5_alone(&[]));
}

/// Room for a few experts.
#[test]
fn glm5_alone_with_room_for_a_few() {
    let changes = ["store.slots=4"];
    check_gpu("glm5_alone_metal", &glm5_alone(&changes));
}
