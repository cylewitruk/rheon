//! The ready-made engine on a made-up folder, on Metal: each pick, and its log probabilities, held to the bytes recorded before the engines
//! moved onto the builder, which builds them now. Every store's room gives the same bytes. And every rank runs paletted experts.

#![cfg(target_os = "macos")]

use objc2_metal::{MTLCreateSystemDefaultDevice, MTLDevice as _};
use rheon::{
    DType, Engine, Result,
    builder::parts::reads,
    family::{Family as _, Folder as ModelFolder},
    metal,
    parallel_expert::Placement,
    safetensors::Checkpoint,
    sample::{Chooser, Limit, TokenEngine},
    sched_single,
    testing::paletted,
};
use rheon_arch_qwen4::{Config, family::Qwen4, testing as qwen4};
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

/// Qwen4 alone, with its tuning and each of `changes`.
fn qwen4_alone(changes: &[&str]) -> Vec<u8> {
    let folder = qwen4::folder();
    let tensors = Checkpoint::read(&folder.0).unwrap();
    // Room for every expert, its layers' and the layer that guesses'.
    let mut layers = Qwen4::layers()
        .change("store.gib=1")
        .unwrap()
        .change("store.slots=40")
        .unwrap();
    for change in changes {
        layers = layers.change(change).unwrap();
    }
    let settings = Qwen4::settings(layers).unwrap().settings;
    let mut ready = Engine::builder()
        .with_backend(metal::Backend::new().unwrap())
        .with_model::<Qwen4, _>(ModelFolder::new(&folder.0, &tensors))
        .with_settings(settings)
        .build()
        .unwrap();
    let got = picks(ready.engine(), sched_single::Engine::reset);
    ready.finish(Ok(())).unwrap();
    got
}

/// Every expert held for good, and preloaded.
#[test]
fn qwen4_alone_with_every_expert() {
    check_gpu("qwen4_alone_metal", &qwen4_alone(&[]));
}

/// Room for a few experts, which land, and guesses of those of the next layers.
#[test]
fn qwen4_alone_with_room_for_a_few() {
    let changes = ["store.slots=12", "load.stay=false", "guesses.ahead=[4, 2]"];
    check_gpu("qwen4_alone_metal", &qwen4_alone(&changes));
}

/// Qwen4's experts run stored, which reads a paletted one decoded: every rank runs them.
#[test]
fn a_rank_runs_paletted_qwen4_experts() {
    let backend = metal::Backend::new().unwrap();
    let catalog = paletted::experts(DType::BF16);
    let config: Config = serde_json::from_str(include_str!("fixtures/moe.json")).unwrap();
    let layers = || [(3, 2)];
    let all = Placement::by_rule(0, layers(), |_| 0);
    reads(&backend, &catalog, all.keys_of(0), &config).unwrap();
    let split = Placement::by_rule(0, layers(), |key| key.expert);
    for rank in [0, 1] {
        reads(&backend, &catalog, split.keys_of(rank), &config).unwrap();
    }
}
