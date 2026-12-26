//! Qwen3.5 through the builder on the CPU: a made-up checkpoint's folder through it, its loading contract its spec's, gives the logits
//! and the tokens of the model its `load` builds, whether its experts all stay or are read as routes pick them and guessed ahead, and
//! so does one as MLX's converter writes it in 4 bits; tied ends take the head from the embedding, whatever else is stored; and two
//! ranks of it in one process, of uneven budgets, give one rank's tokens. Given its config in code, it holds to the tensors it reads.

#![cfg(unix)]

use std::{fs, path::Path, sync::Arc, thread};

use rheon::{
    Backend as _, Dense, Engine, ExpertKey, QuantFormat, Sequence,
    builder::{BuildResult, LinkedExperts, ServedExperts},
    cpu::Backend,
    experts_store::{Resident, SourceReader, Stacked},
    family::{ConfigSource, Tensors},
    layers::{
        base::{BiasedLinear, Embedding},
        ffn::FeedForward,
        moe::{MoeBlock, Swiglu},
        ssm::GatedDelta,
    },
    quant_mlx::Affine,
    safetensors::{Checkpoint, Safetensors, write},
    sample::checkpoint_ends,
    sched_single::{self, Settings as EngineSettings},
    settings::{Layers, Settings},
    testing::{
        cores,
        given::{Configs, holds_given_config, sourced, stepped},
        picks, worker,
    },
    transport::inproc,
};
use rheon_arch_qwen35::{Config, Qwen35, catalog, family, load, stacks};
use rheon_testing::{folder::Folder, steps::step};

/// The prompt every run reads.
const PROMPT: [u32; 11] = [1, 40, 33, 20, 8, 64, 6, 1, 33, 50, 12];
/// Tokens decoded after it, at most.
const NEW: usize = 10;

/// The made-up Qwen3.5 of the fixtures, as a checkpoint's folder.
fn made() -> Folder {
    made_of("made_up", |_| true, |_| {})
}

/// The fixture `name` as a checkpoint's folder, of the tensors `keep` keeps, its config as `change` changes it.
fn made_of(
    name: &str,
    keep: impl Fn(&str) -> bool,
    change: impl FnOnce(&mut serde_json::Value),
) -> Folder {
    let folder = Folder::new(name);
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let config = fs::read_to_string(fixtures.join(format!("{name}.json"))).unwrap();
    let mut config: serde_json::Value = serde_json::from_str(&config).unwrap();
    change(&mut config);
    fs::write(folder.0.join("config.json"), config.to_string()).unwrap();
    let file = Safetensors::read(&fixtures.join(format!("{name}.safetensors"))).unwrap();
    let kept = (file.names()).filter(|name| keep(name));
    let kept = kept.map(|name| (name, file.get(name).unwrap()));
    let bytes = write(kept, file.metadata()).unwrap();
    fs::write(folder.0.join("model.safetensors"), bytes).unwrap();
    folder
}

/// The config of the checkpoint in `dir`.
fn config(dir: &Path) -> Config {
    serde_json::from_str(&fs::read_to_string(dir.join("config.json")).unwrap()).unwrap()
}

/// Settings with room for every expert, and each of `changes`.
fn settings(changes: &[&str]) -> Settings {
    let room = ["store.gib=1", "store.slots=32"];
    let changes = room.iter().chain(changes);
    let layers = changes.fold(Layers::new(), |layers, change| {
        layers.change(change).unwrap()
    });
    layers.settings().unwrap()
}

/// The model of the checkpoint `tensors` in `dir`, stored in `format`, made by its `load`, every expert resident.
fn by_hand<Q: QuantFormat>(
    dir: &Path,
    tensors: &Checkpoint<Vec<u8>>,
    format: &Q,
) -> Qwen35<Backend, Q, Resident<Backend>>
where
    Backend: GatedDelta<Q> + BiasedLinear<Q> + Embedding<Q> + FeedForward<Q> + MoeBlock<Swiglu, Q>,
{
    let config = config(dir);
    let source = Stacked {
        source: tensors,
        stacks: stacks(),
    };
    let catalog = Arc::new(catalog(&config, format, &source).unwrap());
    let keys = (0..config.layers.len()).flat_map(|layer| {
        (0..config.experts).map(move |expert| ExpertKey {
            layer: u16::try_from(layer).unwrap(),
            expert: u16::try_from(expert).unwrap(),
        })
    });
    let reader = SourceReader::new(Arc::clone(&catalog), &source);
    let store = Resident::load(&Backend::new(), &reader, keys).unwrap();
    load(
        Arc::new(Backend::new()),
        &config,
        format,
        &source,
        catalog,
        store,
    )
    .unwrap()
}

/// The bits of the scores of `model` of [`PROMPT`] in two pieces, then of the tokens decoded after it.
fn scores<A: rheon::Drive<Backend>>(model: &A, config: &A::Config, state: A::State) -> Vec<u32> {
    let backend = Backend::new();
    let mut sequence = Sequence::new(state);
    let mut scores = step(&backend, (model, config), &mut sequence, &PROMPT[..5], None);
    scores.extend(step(
        &backend,
        (model, config),
        &mut sequence,
        &PROMPT[5..],
        None,
    ));
    for token in [3, 17] {
        scores.extend(step(
            &backend,
            (model, config),
            &mut sequence,
            &[token],
            None,
        ));
    }
    scores.into_iter().map(f32::to_bits).collect()
}

#[test]
fn a_qwen35_through_the_builder_is_the_one_its_load_builds() {
    let made = made();
    let tensors = Checkpoint::read(&made.0).unwrap();

    // The model made by hand, and its tokens through an engine of its own.
    let model = by_hand(&made.0, &tensors, &Dense);
    let want = scores(&model, model.config(), model.state().unwrap());
    let backend = Arc::new(Backend::new());
    let (config, state) = (model.config().clone(), model.state().unwrap());
    let engine_settings = EngineSettings {
        chunk: 512,
        picks_on_device: false,
        points: 8,
        ends: checkpoint_ends(&made.0).unwrap(),
    };
    let queue = backend.new_queue().unwrap();
    let mut engine = sched_single::Engine::new(
        backend,
        model,
        config,
        state,
        queue,
        (),
        engine_settings,
        (),
    )
    .unwrap();
    let tokens = picks(&mut engine, &PROMPT, NEW);
    assert!(tokens.len() > 4 * 40, "{} bytes", tokens.len());

    // Every expert held: its logits, stepped by hand, and its tokens.
    let built = |changes: &[&str]| {
        Engine::for_model::<family::Qwen35>()
            .with_tensors(Tensors::new(&made.0, &tensors).stored_as::<Dense>())
            .on(&cores())
            .with_settings(settings(changes))
            .build()
            .unwrap()
    };
    let mut ready = built(&[]);
    let model = ready.engine().model();
    assert_eq!(scores(model, model.config(), model.state().unwrap()), want);
    assert_eq!(picks(ready.engine(), &PROMPT, NEW), tokens);
    ready.finish(Ok(())).unwrap();

    // Room for a layer's experts and a few more, read as routes pick them and guessed ahead: its tokens.
    let mut ready = built(&["store.slots=10", "load.stay=false", "guesses.ahead=[2, 1]"]);
    assert_eq!(picks(ready.engine(), &PROMPT, NEW), tokens);
    assert!(ready.guessed().is_some_and(|[guessed, _]| guessed > 0));
    ready.finish(Ok(())).unwrap();
}

#[test]
fn two_qwen35_ranks_in_one_process_are_one() {
    let made = made();
    let tensors = Checkpoint::read(&made.0).unwrap();
    let built = || {
        Engine::for_model::<family::Qwen35>()
            .with_tensors(Tensors::new(&made.0, &tensors).stored_as::<Dense>())
            .on(&cores())
    };
    let mut ready = built().with_settings(settings(&[])).build().unwrap();
    let want = picks(ready.engine(), &PROMPT, NEW);
    ready.finish(Ok(())).unwrap();

    // Half of every layer's experts run on the serving rank, whose room holds a layer's and a few more, read as they are asked for.
    let (requester, server) = inproc::link();
    let (routing, serving) = thread::scope(|scope| {
        let serving = scope.spawn(|| {
            let helper = [
                "store.slots=10",
                "load.stay=false",
                "placement.helper_share=0.5",
            ];
            let helper = settings(&helper);
            let tensors = Tensors::new(&made.0, &tensors).stored_as::<Dense>();
            worker(&cores(), ServedExperts::of_model::<family::Qwen35>(tensors))
                .with_settings(helper)
                .run_over(server)
        });
        let routing = built()
            .with_settings(settings(&["placement.helper_share=0.5"]))
            .with_experts(|experts| experts.provided_by(LinkedExperts::over(requester)))
            .build()
            .and_then(|mut ready| {
                let got = picks(ready.engine(), &PROMPT, NEW);
                ready.finish(Ok(got)).map_err(Into::into)
            });
        (routing, serving.join().unwrap())
    });
    assert_eq!(routing.unwrap(), want);
    assert!(serving.unwrap().answered > 0);
}

/// The bits of the scores of the model of the folder `$dir` through the builder, stored in format `$format`, every expert held.
macro_rules! built {
    ($format:ty, $dir:expr) => {{
        let tensors = Checkpoint::read($dir).unwrap();
        let mut ready = Engine::for_model::<family::Qwen35>()
            .with_tensors(Tensors::new($dir, &tensors).stored_as::<$format>())
            .on(&cores())
            .with_settings(settings(&[]))
            .build()
            .unwrap();
        let model = ready.engine().model();
        let got = scores(model, model.config(), model.state().unwrap());
        ready.finish(Ok(got)).unwrap()
    }};
}

#[test]
fn a_qwen35_as_mlx_converts_it_through_the_builder_is_the_one_its_load_builds() {
    // The reference's tensors beside the model's are left alone.
    let made = made_of("converted", |_| true, |_| {});
    let tensors = Checkpoint::read(&made.0).unwrap();
    let document: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(made.0.join("config.json")).unwrap()).unwrap();
    let format: Affine = serde_json::from_value(document["quantization"].clone()).unwrap();
    let model = by_hand(&made.0, &tensors, &format);
    let want = scores(&model, model.config(), model.state().unwrap());
    assert_eq!(built!(Affine, &made.0), want);
}

#[test]
fn tied_ends_take_the_head_from_the_embedding_whatever_else_is_stored() {
    // The fixture stores a head of its own, unlike its embedding.
    let tie = |config: &mut serde_json::Value| {
        config["tie_word_embeddings"] = true.into();
        config["text_config"]["tie_word_embeddings"] = true.into();
    };
    let tied = made_of("made_up", |_| true, tie);
    let headless = made_of("made_up", |name| !name.ends_with("lm_head.weight"), tie);
    let want = built!(Dense, &tied.0);
    assert_eq!(built!(Dense, &headless.0), want);
    assert_ne!(built!(Dense, &made().0), want);
}

/// The model of `dir`, its config taken as `source` says: what it scores and keeps of a prompt, and decodes after it.
fn given(dir: &Path, source: ConfigSource<Config>) -> BuildResult<Vec<u8>> {
    let tensors = Checkpoint::read(dir)?;
    let builder = Engine::for_model::<family::Qwen35>()
        .with_tensors(Tensors::new(dir, &tensors).stored_as::<Dense>())
        .on(&cores())
        .with_settings(settings(&[]));
    let mut ready = sourced(builder, source).build()?;
    let model = ready.engine().model();
    let mut got = stepped(
        &Backend::new(),
        (model, model.config()),
        model.state()?,
        &PROMPT,
    );
    got.extend(picks(ready.engine(), &PROMPT, NEW));
    ready.finish(Ok(got)).map_err(Into::into)
}

#[test]
fn given_its_config_in_code_it_holds_to_the_tensors_it_reads() {
    let made = made();
    let read = config(&made.0);
    let configs = Configs {
        allowed: Config {
            norm_eps: 0.25,
            ..read.clone()
        },
        shape: Config {
            vocab: read.vocab + 8,
            ..read.clone()
        },
        tensor: "embed_tokens",
        read,
    };
    holds_given_config(&made.0, &configs, given);
}
