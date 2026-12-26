//! The made-up Qwen3.5 on each device backend: near the CPU's and its authors' public code, and the same bytes however its steps are
//! cut, beside other sequences, or after a check kept in part. Each test is written once, generic over the backend, and declared on
//! each.

use std::{fmt::Debug, sync::Arc};

use rheon_arch_qwen35::{Config, Qwen35, catalog, load, stacks};
use rheon_backend_cpu::Backend as Cpu;
use rheon_core::{
    Dense, ExpertKey, ReadBack, Sequence, TensorSource as _, best_token, ir::StepShape,
};
use rheon_experts::{Resident, SourceReader, Stacked};
use rheon_layers::{
    attn::{Attend, Rotate, sources::All},
    base::{Add, BiasedLinear, CopyRows, Elementwise, Embedding, RmsNormOnce},
    ffn::FeedForward,
    moe::{MoeBlock, RouteSteps, Swiglu},
    residual::{Plain, Residual},
    ssm::GatedDelta,
};
use rheon_testing::{
    fixtures,
    steps::{after_a_check, agree, read, step_of_each},
    values::bits,
};
use rheon_weights_safetensors::Safetensors;

/// What the model asks of a backend, which the tests read from.
trait Runs:
    Debug
    + Add
    + Attend<All>
    + BiasedLinear<Dense>
    + CopyRows
    + Elementwise
    + Embedding<Dense>
    + FeedForward<Dense>
    + GatedDelta<Dense>
    + MoeBlock<Swiglu, Dense>
    + ReadBack
    + RmsNormOnce
    + Residual<Plain>
    + Rotate
    + RouteSteps
{
}

impl<B> Runs for B where
    B: Debug
        + Add
        + Attend<All>
        + BiasedLinear<Dense>
        + CopyRows
        + Elementwise
        + Embedding<Dense>
        + FeedForward<Dense>
        + GatedDelta<Dense>
        + MoeBlock<Swiglu, Dense>
        + ReadBack
        + RmsNormOnce
        + Residual<Plain>
        + Rotate
        + RouteSteps
{
}

/// The made-up model on `B`, every expert resident.
type Model<B> = Qwen35<B, Dense, Resident<B>>;
/// Its tensors, experts stacked.
type Source = Arc<Stacked<Arc<Safetensors<Vec<u8>>>>>;

/// The fixture's tensors.
fn source() -> Source {
    let file = Safetensors::read(&fixtures!().path("made_up.safetensors")).unwrap();
    Arc::new(Stacked {
        source: Arc::new(file),
        stacks: stacks(),
    })
}

/// The fixture's settings.
fn config() -> Config {
    let document = std::fs::read_to_string(fixtures!().path("made_up.json")).unwrap();
    serde_json::from_str(&document).unwrap()
}

/// The model cut to its first `layers` layers, every expert loaded.
fn model<B: Runs>(backend: &Arc<B>, source: &Source, layers: usize) -> Model<B> {
    let mut config = config();
    config.layers.truncate(layers);
    let catalog = Arc::new(catalog(&config, &Dense, source).unwrap());
    let reader = SourceReader::new(Arc::clone(&catalog), Arc::clone(source));
    let experts = config.experts;
    let keys = (0..layers).flat_map(|layer| {
        (0..experts).map(move |expert| ExpertKey {
            layer: u16::try_from(layer).unwrap(),
            expert: u16::try_from(expert).unwrap(),
        })
    });
    let store = Resident::load(&**backend, &reader, keys).unwrap();
    load(Arc::clone(backend), &config, &Dense, source, catalog, store).unwrap()
}

/// The model with all its layers.
fn whole<B: Runs>(backend: &Arc<B>, source: &Source) -> Model<B> {
    model(backend, source, config().layers.len())
}

/// The fixture's tokens.
fn tokens(source: &Source) -> Vec<u32> {
    let tokens = source.require("tokens").unwrap();
    let tokens = tokens.bytes().as_chunks().0.iter();
    tokens.map(|&t| u32::from_le_bytes(t)).collect()
}

/// The scores of `tokens` read in steps of `cuts` tokens.
fn read_in<B: Runs>(backend: &B, model: &Model<B>, tokens: &[u32], cuts: &[usize]) -> Vec<f32> {
    let at_hand = (model, model.config());
    read(|m| m.state().unwrap(), backend, at_hand, (tokens, cuts))
}

fn the_model_is_near_the_cpus<B: Runs + Clone>(backend: &B) {
    let source = source();
    let tokens = tokens(&source);
    let (cpu, device) = (Arc::new(Cpu::new()), Arc::new(backend.clone()));
    let n = tokens.len();
    let cuts = [n - 2, 1, 1];
    let want = read_in::<Cpu>(&cpu, &whole(&cpu, &source), &tokens, &cuts);
    let got = read_in(backend, &whole(&device, &source), &tokens, &cuts);
    agree("qwen35", &got, &want, config().vocab);
}

/// Near what the fixture records of each first part of the layers: about one of `bf16`'s steps a layer, relative to the larger of a
/// value and one, and the same picks. The CPU's first layer also equals the authors' bits; on a device, whose `exp` is its own, that
/// is to be measured, not assumed.
fn each_first_part_of_the_layers_is_near_the_authors<B: Runs + Clone>(backend: &B) {
    let device = Arc::new(backend.clone());
    let source = source();
    let tokens = tokens(&source);
    for layers in 1..=config().layers.len() {
        let model = model(&device, &source, layers);
        let scores = read_in(backend, &model, &tokens, &[tokens.len()]);
        let want = source.require(&format!("logits.{layers}")).unwrap();
        let want = want.to_f32s().unwrap();
        assert_eq!(scores.len(), want.len(), "{layers}");
        assert!(
            scores.iter().chain(&want).all(|v| v.is_finite()),
            "{layers}"
        );
        let worst = (scores.iter().zip(&want))
            .map(|(g, w)| (g - w).abs() / w.abs().max(1.0))
            .fold(0.0_f32, f32::max);
        let layers_f32 = f32::from(u8::try_from(layers).unwrap());
        assert!(worst <= layers_f32 / 256.0, "{layers}: {worst}");
        let vocab = config().vocab;
        let picks = |scores: &[f32]| -> Vec<u32> {
            let best = |row: &[f32]| best_token(row.iter().copied());
            scores.chunks(vocab).map(best).collect()
        };
        assert_eq!(picks(&scores), picks(&want), "{layers}");
    }
}

fn a_prompt_in_pieces_then_decoding_is_the_whole<B: Runs + Clone>(backend: &B) {
    let source = source();
    let tokens = tokens(&source);
    let model = whole(&Arc::new(backend.clone()), &source);
    let n = tokens.len();
    let all = read_in(backend, &model, &tokens, &[n]);
    let mut pieces = vec![5, 6];
    pieces.resize(pieces.len() + n - 11, 1);
    let parts = read_in(backend, &model, &tokens, &pieces);
    assert_eq!(bits(&parts), bits(&all));
}

/// Two sequences of unlike lengths, a row of each in one step: each row as in its own run.
fn rows_beside_others_are_their_own<B: Runs + Clone>(backend: &B) {
    let source = source();
    let tokens = tokens(&source);
    let model = whole(&Arc::new(backend.clone()), &source);
    let at_hand = (&model, model.config());
    let vocab = config().vocab;
    let fresh = || Sequence::new(model.state().unwrap());
    let all = read_in(backend, &model, &tokens[..10], &[10]);
    let (mut a, mut b) = (fresh(), fresh());
    let prompt = StepShape::Prefill { tokens: 9 };
    step_of_each(backend, at_hand, &mut [&mut a], &tokens[..9], prompt);
    let prompt = StepShape::Prefill { tokens: 2 };
    step_of_each(backend, at_hand, &mut [&mut b], &tokens[..2], prompt);
    let shape = StepShape::Decode { sequences: 2 };
    let next = [tokens[9], tokens[2]];
    let got = step_of_each(backend, at_hand, &mut [&mut a, &mut b], &next, shape);
    assert_eq!(bits(&got[..vocab]), bits(&all[9 * vocab..10 * vocab]));
    assert_eq!(bits(&got[vocab..]), bits(&all[2 * vocab..3 * vocab]));
}

fn a_check_kept_in_part_then_a_fork_go_on_as_never_checked<B: Runs + Clone>(backend: &B) {
    let source = source();
    let tokens = tokens(&source);
    let model = whole(&Arc::new(backend.clone()), &source);
    let at_hand = (&model, model.config());
    after_a_check(|m| m.state().unwrap(), backend, at_hand, &tokens, (9, 3));
}

/// Declares the tests on the backend an expression gives, each with the attributes after it.
macro_rules! on_each_device {
    ($backend:expr $(, #[$attr:meta])* $(,)?) => {
        rheon_testing::tests_on! {
            [$(#[$attr])*] $backend, [super]:
            the_model_is_near_the_cpus,
            each_first_part_of_the_layers_is_near_the_authors,
            a_prompt_in_pieces_then_decoding_is_the_whole,
            rows_beside_others_are_their_own,
            a_check_kept_in_part_then_a_fork_go_on_as_never_checked,
        }
    };
}

#[cfg(target_os = "macos")]
mod metal {
    use rheon_arch_qwen35::Qwen35;
    use rheon_backend_metal::Backend;
    use rheon_core::{Dense, capability::ExactOn};
    use rheon_experts::Resident;

    on_each_device!(Backend::new().unwrap());

    /// The model claims it on Metal, as its cut tests show.
    #[test]
    fn the_model_is_exact() {
        fn exact<A: ExactOn<Backend>>() {}
        exact::<Qwen35<Backend, Dense, Resident<Backend>>>();
    }
}

mod reference {
    on_each_device!(rheon_backend_cpu::Backend::new(), #[ignore = "CPU stand-in for the device fixtures"]);
}

#[cfg(target_os = "linux")]
mod vulkan {
    on_each_device!(rheon_backend_vulkan::Backend::inference(0).unwrap(), #[ignore = "needs a Vulkan device"]);
}

mod cuda {
    on_each_device!(rheon_backend_cuda::Backend::new().unwrap(), #[ignore = "needs a CUDA device"]);
}
