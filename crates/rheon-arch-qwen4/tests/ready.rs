//! The ready-made engine on a made-up folder, on Metal: each pick, and its log probabilities, held to the bytes recorded before the engines
//! moved onto the builder, which builds them now. Every store's room gives the same bytes. And every rank runs paletted experts.

#![cfg(target_os = "macos")]

use rheon::{
    DType, Dense, Engine, Result,
    builder::parts::reads,
    experts_store::Home,
    family::Tensors,
    metal,
    parallel_expert::Placement,
    quant_mlx::Affine,
    safetensors::Checkpoint,
    sample::{Chooser, Limit, TokenEngine},
    sched_single,
    settings::Layers,
    testing::{device_of, paletted},
};
use rheon_arch_qwen4::{
    Config, Qwen4Choices,
    family::{DENSE, Qwen4, Qwen4Moe, TUNING},
    spec, testing as qwen4,
};

/// The prompt every run reads.
const PROMPT: [u32; 10] = [1, 7, 3, 2, 8, 4, 6, 1, 3, 5];
/// Tokens decoded after it, at most.
const NEW: usize = 24;
/// The most likely tokens reported with each pick.
const TOP: u8 = 4;
/// A GPU kept awake gives the same bytes, and slows a virtual one.
const ASLEEP: &str = "host.awake=false";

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

/// What `$model` alone, of `$folder` stored as `$form`, picks with `$settings`.
macro_rules! alone {
    ($model:ty, $form:ty, $folder:expr, $settings:expr) => {{
        let tensors = Checkpoint::read(&$folder.0).unwrap();
        let mut ready = Engine::for_model::<$model>()
            .with_tensors(Tensors::new(&$folder.0, &tensors).stored_as::<$form>())
            .on(&device_of(metal::Backend::new().unwrap()))
            .with_settings($settings)
            .build()
            .unwrap();
        let got = picks(ready.engine(), sched_single::Engine::reset);
        ready.finish(Ok(())).unwrap();
        got
    }};
}

/// Qwen4 alone, with its tuning and each of `changes`: unquantized as the checkpoint is, and the same in affine that quantizes nothing.
fn qwen4_alone(changes: &[&str]) -> Vec<u8> {
    let folder = qwen4::folder();
    // Room for every expert, its layers' and the layer that guesses'.
    let mut layers = Layers::new()
        .toml(TUNING)
        .change("store.gib=1")
        .unwrap()
        .change("store.slots=40")
        .unwrap()
        .change(ASLEEP)
        .unwrap();
    for change in changes {
        layers = layers.change(change).unwrap();
    }
    let settings = || layers.clone().settings().unwrap();
    let dense = alone!(Qwen4Moe, Dense, folder, settings());
    assert_eq!(alone!(Qwen4Moe, Affine, folder, settings()), dense);
    dense
}

/// Every expert held for good, and preloaded.
#[test]
fn qwen4_alone_with_every_expert() {
    rheon_testing::recorded!().check_gpu(
        &rheon_backend_metal::architecture().unwrap(),
        "qwen4_alone_metal",
        &qwen4_alone(&[]),
    );
}

/// Room for a few experts, which land, and guesses of those of the next layers.
#[test]
fn qwen4_alone_with_room_for_a_few() {
    let changes = ["store.slots=12", "load.stay=false", "guesses.ahead=[4, 2]"];
    rheon_testing::recorded!().check_gpu(
        &rheon_backend_metal::architecture().unwrap(),
        "qwen4_alone_metal",
        &qwen4_alone(&changes),
    );
}

/// The model without experts, unquantized, is the affine one that quantizes nothing.
#[test]
fn qwen4_without_experts_is_one_model_in_either_form() {
    let folder = qwen4::folder_of("dense", |_| false);
    let settings = || {
        Layers::new()
            .toml(DENSE)
            .change(ASLEEP)
            .unwrap()
            .settings()
            .unwrap()
    };
    let dense = alone!(Qwen4, Dense, folder, settings());
    assert!(dense.len() > 4 * 40, "{} bytes", dense.len());
    assert_eq!(alone!(Qwen4, Affine, folder, settings()), dense);
}

/// Qwen4's experts run stored, as its spec says, which reads a paletted one decoded: every rank runs them.
#[test]
fn a_rank_runs_paletted_qwen4_experts() {
    let backend = metal::Backend::new().unwrap();
    let catalog = paletted::experts(DType::BF16);
    let config: Config = serde_json::from_str(include_str!("fixtures/moe.json")).unwrap();
    let resolved = spec::<Qwen4Choices>(&config, Home::USUAL[2])
        .unwrap()
        .resolve()
        .unwrap();
    let layers = || [(3, 2)];
    let all = Placement::by_rule(0, layers(), |_| 0);
    reads(&backend, &catalog, all.keys_of(0), &resolved).unwrap();
    let split = Placement::by_rule(0, layers(), |key| key.expert);
    for rank in [0, 1] {
        reads(&backend, &catalog, split.keys_of(rank), &resolved).unwrap();
    }
}
