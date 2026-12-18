//! The made-up Qwen4s' bytes, held to those their hand loader gave: after each step, the scores of every head and what each state
//! keeps, named by the part that writes it, on the CPU and on Metal. A prompt, then decodes; with the layer that guesses, a check
//! taken whole, one kept in part, and decodes after them; its n-gram tables in memory and gathered by the host. The dense model also
//! with a made-up layer that guesses, of weights made here.

mod common;

use std::sync::Arc;

use common::{Runs, Source, config, dense_on, moe_on, moe_with, source, tokens};
use rheon_arch_qwen4::LayerKind;
use rheon_backend_cpu::Backend as Cpu;
use rheon_core::{DType, Dense, Drive, ReadBack, TensorDesc, TensorFile};
use rheon_decoder::spec::{Choices, ResolvedDraft, Running};
use rheon_states::States;
use rheon_testing::{
    baselines::{self, KeptBytes, Naming, Read},
    fixtures,
    host::HostRows,
    recorded::Recorded,
    values,
};

#[cfg(target_os = "macos")]
use rheon_backend_metal::{Backend as MetalBackend, architecture};

/// The baselines, as recorded.
fn recorded() -> Recorded {
    Recorded::new(fixtures!().path("baselines"))
}

/// The bytes of `model` after each of `reads` of one sequence that starts `empty`, as a safetensors file: each step's scores of every
/// head, `steps.{n}.heads`, and what each state keeps, `steps.{n}.{writer}.{tensor}`, named by the part that writes it.
fn baseline<B, C, A, S>(
    backend: &B,
    model: (&A, &Running<C>),
    empty: States<B, S>,
    reads: &[Read<'_>],
) -> Vec<u8>
where
    B: ReadBack,
    C: Choices,
    S: KeptBytes<B>,
    A: Drive<B, State = States<B, S>, Config = Running<C>>,
{
    let resolved = model.1.resolved();
    let draft = resolved.draft().map(ResolvedDraft::layout);
    let writers = baselines::writers(resolved.layout(), draft);
    let naming = Naming {
        scores: "heads",
        writers: (writers.into_iter())
            .map(|(state, writer)| (state, writer.part))
            .collect(),
    };
    baselines::file(&baselines::baseline(backend, model, empty, reads, &naming))
}

/// The steps of the model with experts and its layer that guesses, of the fixture's `tokens`: a prompt and two decodes; a check of
/// three taken whole, then one of which only the first is kept; two decodes after.
fn guessed(t: &[u32]) -> [Read<'_>; 7] {
    let read = |tokens, next| Read {
        tokens,
        next: Some(next),
        kept: None,
    };
    [
        read(&t[..10], t[10]),
        read(&t[10..11], t[11]),
        read(&t[11..12], t[12]),
        Read {
            tokens: &t[12..15],
            next: Some(t[15]),
            kept: Some(3),
        },
        Read {
            tokens: &REFUSED,
            next: Some(t[16]),
            kept: Some(1),
        },
        read(&t[16..17], t[17]),
        read(&t[17..18], t[18]),
    ]
}

/// A check whose first token is the fixture's sixteenth, and whose others differ from what follows it.
const REFUSED: [u32; 3] = [9, 60, 61];

/// The bytes of the model with experts and its layer that guesses on `backend`, its tables in memory, then its tables' rows gathered by
/// the host: the same.
fn moe<B: Runs<Dense>>(backend: &Arc<B>) -> Vec<u8> {
    let source = source("moe");
    let tokens = tokens(&source);
    assert_eq!(tokens[15], REFUSED[0]);
    assert_ne!(REFUSED[1..], tokens[16..18]);
    let config = common::guessing_config();

    let in_memory = {
        let model = moe_on(backend, &config, &source);
        baseline(
            &**backend,
            (&model, model.config()),
            model.state().unwrap(),
            &guessed(&tokens),
        )
    };

    let from_host = {
        let open = |names: &[String]| HostRows::of(&*source, names);
        let model = moe_with(backend, &config, &source, &open).unwrap();
        let config = model.config();
        let mut parts = 0..u16::try_from(config.resolved().layout().len()).unwrap();
        assert!(parts.any(|part| config.rows_from_host(part)));
        baseline(
            &**backend,
            (&model, model.config()),
            model.state().unwrap(),
            &guessed(&tokens),
        )
    };
    assert!(
        in_memory == from_host,
        "tables from the host give other bytes"
    );
    in_memory
}

/// The bytes of the dense model on `backend`: a prompt of all but the fixture's last two tokens, then each of those decoded.
fn dense<B: Runs<Dense>>(backend: &Arc<B>) -> Vec<u8> {
    let source: Source = source("dense");
    let t = tokens(&source);
    let n = t.len();
    let config = config("dense");
    let model = dense_on(backend, &config, &*source).unwrap();
    let reads = [
        Read::of(&t[..n - 2]),
        Read::of(&t[n - 2..n - 1]),
        Read::of(&t[n - 1..]),
    ];
    baseline(
        &**backend,
        (&model, model.config()),
        model.state().unwrap(),
        &reads,
    )
}

/// `count` made-up values, small, of a sequence that `seed` starts.
fn made(seed: u64, count: usize) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..count)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            #[expect(clippy::cast_precision_loss, reason = "a fraction of a small number")]
            let unit = (state % 2001) as f32 / 1000.0 - 1.0;
            unit / 8.0
        })
        .collect()
}

/// The dense fixture's tensors, and a made-up layer that guesses: a layer shaped as its last, of indexed attention and a gated feed,
/// then the join and the last merge, as a checkpoint names them.
fn with_a_layer_that_guesses(source: &Source) -> TensorFile {
    let mut file = source.to_file().unwrap();

    // Each of the made-up tensors' values of a sequence of its own.
    let mut made_up = Vec::new();
    for name in source.names() {
        if let Some(rest) = name.strip_prefix("model.layers.3.") {
            let desc = source.get(name).unwrap().desc().clone();
            made_up.push((format!("mtp.layers.0.{rest}"), desc));
        }
    }
    let wide = 4 * 32;
    let joined = [
        ("fc_embedding", vec![32, 32]),
        ("fc_hidden", vec![32, 32]),
        ("pre_fc_norm_embedding", vec![32]),
        ("pre_fc_norm_hidden", vec![wide]),
        ("hyper_connection_mixer.hc_norm", vec![wide]),
        (
            "hyper_connection_mixer.input_mix_weight_down",
            vec![8, wide],
        ),
        ("hyper_connection_mixer.input_mix_weight_up", vec![wide, 8]),
    ];
    made_up.extend((joined.into_iter()).map(|(part, shape)| {
        (
            format!("mtp.{part}.weight"),
            TensorDesc::new(DType::BF16, shape),
        )
    }));
    for (seed, (name, desc)) in (1..).zip(made_up) {
        let bytes = values::bytes(desc.dtype, &made(seed, desc.shape.iter().product()));
        file.insert(name, desc, bytes).unwrap();
    }
    file
}

/// The bytes of the dense model with a made-up layer that guesses on `backend`, of the steps of the one with experts.
fn dense_guessed<B: Runs<Dense>>(backend: &Arc<B>) -> Vec<u8> {
    let source: Source = source("dense");
    let tokens = tokens(&source);
    assert_eq!(tokens[15], REFUSED[0]);
    assert_ne!(REFUSED[1..], tokens[16..18]);
    let mut config = config("dense");
    config.guesses = vec![Some(LayerKind::Indexed)];
    config.guessing = true;

    let file = with_a_layer_that_guesses(&source);
    let model = dense_on(backend, &config, &file).unwrap();
    baseline(
        &**backend,
        (&model, model.config()),
        model.state().unwrap(),
        &guessed(&tokens),
    )
}

#[test]
fn the_models_keep_their_bytes_on_the_cpu() {
    let cpu = Arc::new(Cpu::new());
    recorded().check_tensors("moe_cpu", &moe(&cpu));
    recorded().check_tensors("dense_cpu", &dense(&cpu));
}

#[test]
fn the_dense_model_with_a_layer_that_guesses_keeps_its_bytes_on_the_cpu() {
    let cpu = Arc::new(Cpu::new());
    recorded().check_tensors("dense_guessed_cpu", &dense_guessed(&cpu));
}

#[cfg(target_os = "macos")]
#[test]
fn the_models_keep_their_bytes_on_metal() {
    let metal = Arc::new(MetalBackend::new().unwrap());
    let gpu = architecture().unwrap();
    recorded().check_gpu_tensors(&gpu, "moe_metal", &moe(&metal));
    recorded().check_gpu_tensors(&gpu, "dense_metal", &dense(&metal));
}

#[cfg(target_os = "macos")]
#[test]
fn the_dense_model_with_a_layer_that_guesses_keeps_its_bytes_on_metal() {
    let metal = Arc::new(MetalBackend::new().unwrap());
    let gpu = architecture().unwrap();
    recorded().check_gpu_tensors(&gpu, "dense_guessed_metal", &dense_guessed(&metal));
}
