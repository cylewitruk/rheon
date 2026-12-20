//! What each attention layer of the made-up GLM-5 gives, the trunk's and its layer that guesses', as its hand loader recorded it, in
//! each profile, on the CPU and on Metal, in two forms: four-bit in `bf16` and dense in `f32`. The steps are those of the recorded
//! guesses: prompts whose last row waits, checks kept whole and in part, and decodes.

use std::sync::Arc;

use rheon_arch_glm5::testing::{
    fixtures,
    steps::{self as made, Engine, Format, LAYERS, Made, OnDemandStore, Runs},
};
use rheon_backend_cpu::Backend as Cpu;
use rheon_core::{DType, Profile};
use rheon_layers::moe::OnHost;
use rheon_testing::{
    baselines::{self, Named},
    recorded::Recorded,
};

#[cfg(target_os = "macos")]
use rheon_backend_metal::{Backend as Metal, architecture};

const PROFILES: [Profile; 2] = [Profile::Replay, Profile::Native];

/// The forms the model is read in, by name: its matrices' type and how they are stored.
const FORMS: [(&str, DType, Format); 2] = [
    ("bf16_fourbit", DType::BF16, Format::FourBit),
    ("f32_dense", DType::F32, Format::Dense),
];

/// The outputs, as recorded.
fn recorded() -> Recorded {
    Recorded::new(fixtures().path("attention"))
}

/// The name of the recording of `profile` on `backend`.
fn recording(profile: Profile, backend: &str) -> String {
    format!("{profile:?}_{backend}").to_lowercase()
}

/// The name of the output of `sublayer` at step `step` of `form`: `layers.{l}` in the trunk, `draft` in the layer that guesses.
fn name(form: &str, step: usize, sublayer: u16) -> String {
    let layer = usize::from(sublayer / 2);
    let part = match layer {
        LAYERS => "draft".to_owned(),
        layer => format!("layers.{layer}"),
    };
    format!("{form}.steps.{step}.{part}.attention")
}

/// The outputs of the model in `profile` on `backend`, each form's, after each of [`made::guessing_steps`].
fn bytes<B: Runs>(backend: &Arc<B>, profile: Profile) -> Vec<u8> {
    let tokens = made::guessed_tokens();
    let steps = made::guessing_steps(&tokens);
    // Each attention layer's sublayer, the trunk's and then the one that guesses.
    let sublayers: Vec<u16> = (0..=LAYERS)
        .map(|l| u16::try_from(2 * l).unwrap())
        .collect();
    let mut named = Named::new();

    for (form, dtype, format) in FORMS {
        let config = made::guessing(made::drafting(dtype).with_profile(profile));
        let row = config.hidden * dtype.size_bytes();
        let made = Made::new(dtype, format);
        let engine: Engine<B, OnDemandStore<B>, OnHost> =
            Engine::on_demand(Arc::clone(backend), config, &made, 12);
        let mut sequence = engine.start();

        for (step, &(read, kept, next)) in steps.iter().enumerate() {
            let (_, outputs) = engine
                .guess_attending(&mut sequence, read, kept, next)
                .unwrap();
            let given: Vec<u16> = outputs.iter().map(|(sublayer, _)| *sublayer).collect();
            assert_eq!(given, sublayers, "{profile:?} {form}: step {step}'s layers");

            // The layer that guesses reads the row that waited, after a prompt, before the step's own.
            let waited = step > 0 && steps[step - 1].2.is_none();
            for (sublayer, bytes) in outputs {
                let rows = match usize::from(sublayer / 2) {
                    LAYERS => read.len() + usize::from(waited),
                    _ => read.len(),
                };
                let name = name(form, step, sublayer);
                assert_eq!(bytes.len(), rows * row, "{profile:?}: {name}'s rows");
                named.push((name, bytes));
            }
        }
    }
    baselines::file(&named)
}

#[test]
fn the_attention_outputs_keep_their_bytes_on_the_cpu() {
    let backend = Arc::new(Cpu::new());
    for profile in PROFILES {
        let got = bytes(&backend, profile);
        recorded().check_tensors(&recording(profile, "cpu"), &got);
    }
}

#[cfg(target_os = "macos")]
#[test]
fn the_attention_outputs_keep_their_bytes_on_metal() {
    let gpu = architecture().unwrap();
    let backend = Arc::new(Metal::new().unwrap());
    for profile in PROFILES {
        let got = bytes(&backend, profile);
        recorded().check_gpu_tensors(&gpu, &recording(profile, "metal"), &got);
    }
}
