//! Llama through the builder on the CPU: a made-up folder through it gives the bytes of its engine made by hand, and its spec
//! composed in code the same tokens, ending at its own ends where the folder's replace them; a quantized one says what the same values
//! plain do, and an escaped one's bytes are the plain one's; a folder of experts is refused; and its config given in code holds to the
//! tensors its model reads.

#![cfg(unix)]

use rheon::{builder::tensors::FormatError, quant::QuantError};
use std::{assert_matches, collections::BTreeMap, fs, path::Path, sync::Arc};

use rheon::{
    Backend as _, DType, Dense, Engine, TensorDesc, TensorFile,
    builder::{BuildError, BuildResult, ModelError},
    cpu::Backend,
    decoder::spec,
    family::{ConfigSource, Tensors},
    layers::attn::Frequencies,
    quant_mlx::{Affine, AffineParams, ConfigError as AffineError, ParamsError},
    safetensors::{Checkpoint, Safetensors, write},
    sample::checkpoint_ends,
    sched_single::{self, Settings as EngineSettings},
    testing::{
        forms::{apart, copies, escaped, folder, in_groups, said},
        given::{Configs, holds_given_config, sourced, stepped},
        picks,
    },
};
use rheon_arch_llama::{self as llama, Config, family::Llama};
use rheon_testing::{cause, fixtures, folder::Folder as Made, values};
use serde_json::{Value, json};

/// The prompt every run reads.
const PROMPT: [u32; 10] = [1, 7, 3, 2, 8, 4, 6, 1, 3, 5];
/// Tokens decoded after it, at most.
const NEW: usize = 12;

/// The made-up Llama of the `plain_f32` fixture, as a checkpoint's folder.
fn llama_folder() -> Made {
    let made = Made::new("llama");
    let file = Safetensors::read(&fixtures!().path("model_plain_f32.safetensors")).unwrap();
    fs::write(made.0.join("config.json"), &file.metadata()["config"]).unwrap();
    let weights =
        (file.names()).filter_map(|name| Some((name.strip_prefix("w.")?, file.get(name).unwrap())));
    let bytes = write(weights, &BTreeMap::new()).unwrap();
    fs::write(made.0.join("model.safetensors"), bytes).unwrap();
    made
}

/// Both family conversion and quantization keep the original cause through engine construction.
#[test]
fn a_builder_refusal_preserves_the_checkpoint_field() {
    let made = llama_folder();
    let path = made.0.join("config.json");
    let document: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    let mut invalid = document.clone();
    invalid["hidden_act"] = json!("gelu");
    fs::write(&path, invalid.to_string()).unwrap();

    let error = given(&made.0, ConfigSource::Read).unwrap_err();
    assert_matches!(&error, BuildError::Model(ModelError::Family { path: source, .. }) if source == &path);
    assert_matches!(cause::<llama::ConfigError>(&error), llama::ConfigError::Activation {name} if name == "gelu");

    let tensors = Checkpoint::read(&made.0).unwrap();
    let refused = |quantization: Value| {
        let mut config = document.clone();
        config["quantization"] = quantization;
        fs::write(&path, config.to_string()).unwrap();

        Engine::for_model::<Llama>()
            .with_tensors(Tensors::new(&made.0, &tensors).stored_as::<Affine>())
            .using_backend(Backend::new())
            .build()
            .map(drop)
            .unwrap_err()
    };

    let unsupported = refused(json!({"bits":4,"group_size":32,"mode":"other"}));
    assert_matches!(cause::<AffineError>(&unsupported), AffineError::Mode {mode, ..} if mode == "other");
    let group = refused(json!({"bits":4,"group_size":48}));
    assert_matches!(
        cause::<ParamsError>(&group),
        ParamsError::Group { group_size: 48 }
    );
}

#[test]
fn a_llama_through_the_builder_is_the_llama_made_by_hand() {
    let made = llama_folder();
    let tensors = Checkpoint::read(&made.0).unwrap();
    let mut built = Engine::for_model::<Llama>()
        .with_tensors(Tensors::new(&made.0, &tensors).stored_as::<Dense>())
        .using_backend(Backend::new())
        .build()
        .unwrap();
    let config = serde_json::from_str(&fs::read_to_string(made.0.join("config.json")).unwrap());
    let backend = Arc::new(Backend::new());
    let resolved = llama::spec(&config.unwrap()).unwrap().resolve().unwrap();
    let model = spec::build(resolved, Arc::clone(&backend), &Dense, &tensors).unwrap();
    let (config, state) = (model.config().clone(), model.state().unwrap());
    let queue = backend.new_queue().unwrap();
    // The engine's settings as the builder makes them of the `engine` section's defaults, with the checkpoint's ends.
    let settings = EngineSettings {
        chunk: 512,
        picks_on_device: false,
        points: 8,
        ends: checkpoint_ends(&made.0).unwrap(),
    };
    let mut by_hand =
        sched_single::Engine::new(backend, model, config, state, queue, (), settings, ()).unwrap();
    let want = picks(&mut by_hand, &PROMPT, NEW);
    assert!(want.len() > 4 * 40, "{} bytes", want.len());
    assert_eq!(picks(built.engine(), &PROMPT, NEW), want);
    built.finish(Ok(())).unwrap();
}

#[test]
fn a_folders_generation_ends_replace_its_models_and_a_composed_one_keeps_its_stops() {
    let made = llama_folder();
    let tensors = Checkpoint::read(&made.0).unwrap();
    let folder = Tensors::new(&made.0, &tensors).stored_as::<Dense>();
    let config: Config =
        serde_json::from_str(&fs::read_to_string(made.0.join("config.json")).unwrap()).unwrap();
    let composed = || {
        let spec = llama::spec(&config).unwrap();
        let built = Engine::composed(spec).with_tensors(folder);
        built.using_backend(Backend::new()).build().unwrap()
    };

    // A pick's record is as wide as a run of one pick.
    let record = picks(composed().engine(), &PROMPT, 1).len();

    // The model's own ends, none of which it picks.
    let mut alone = composed();
    assert_eq!(alone.engine().ends(), &config.ends[..]);
    let whole = picks(alone.engine(), &PROMPT, NEW);
    let tokens: Vec<u32> = (whole.chunks(record))
        .map(|pick| u32::from_le_bytes(pick[..4].try_into().unwrap()))
        .collect();
    assert_eq!(tokens.len(), NEW);

    // The folder's generation settings end replies at the third pick, a token the model's own ends don't name.
    let end = tokens[2];
    assert!(!tokens[..2].contains(&end) && !config.ends.contains(&end));
    let generation = json!({ "eos_token_id": [end] }).to_string();
    fs::write(made.0.join("generation_config.json"), generation).unwrap();

    let mut family = Engine::for_model::<Llama>()
        .with_tensors(folder)
        .using_backend(Backend::new())
        .build()
        .unwrap();
    assert_eq!(family.engine().ends(), &[end]);
    assert_eq!(picks(family.engine(), &PROMPT, NEW), whole[..3 * record]);

    // A model composed in code reads no ends of the folder.
    let mut again = composed();
    assert_eq!(again.engine().ends(), &config.ends[..]);
    assert_eq!(picks(again.engine(), &PROMPT, NEW), whole);
}

#[test]
fn a_folder_of_experts_is_refused_by_a_family_that_reads_none() {
    let made = llama_folder();
    let tensors = Checkpoint::read(&made.0).unwrap();
    let folder = Tensors::new(&made.0, &tensors).experts_from(&made.0, &tensors);
    let got = Engine::for_model::<Llama>()
        .with_tensors(folder.stored_as::<Dense>())
        .using_backend(Backend::new())
        .build();
    assert_matches!(
        cause(&got.err().expect("refused")),
        ModelError::ExpertFolder("llama")
    );
}

/// A made-up Llama whose matrices' rows are whole groups, and an escaped one's whole blocks, of 128, and its `config.json`, which says the type of its activations if `dtype`
/// names one.
fn wide(dtype: Option<&str>) -> (TensorFile, String) {
    let mut config = json!({"hidden_size": 128, "intermediate_size": 128, "num_hidden_layers": 2, "num_attention_heads": 4,
        "num_key_value_heads": 2, "vocab_size": 60, "rms_norm_eps": 1e-5, "rope_theta": 10000.0});
    if let Some(dtype) = dtype {
        config["dtype"] = dtype.into();
    }
    let mut file = TensorFile::default();
    let mut add = |name: &str, shape: &[usize]| {
        let seed = name
            .bytes()
            .fold(7, |seed, b| (seed * 31 + usize::from(b)) % 9973);
        let made = values::around(shape.iter().product(), seed, 0.5);
        let desc = TensorDesc::new(DType::F32, shape);
        file.insert(
            format!("{name}.weight"),
            desc,
            values::bytes(DType::F32, &made),
        )
        .unwrap();
    };
    for end in ["model.embed_tokens", "lm_head"] {
        add(end, &[60, 128]);
    }
    add("model.norm", &[128]);
    for layer in 0..2 {
        let name = |part: &str| format!("model.layers.{layer}.{part}");
        for norm in ["input_layernorm", "post_attention_layernorm"] {
            add(&name(norm), &[128]);
        }
        for (part, shape) in [
            ("self_attn.q_proj", [128, 128]),
            ("self_attn.k_proj", [64, 128]),
            ("self_attn.v_proj", [64, 128]),
            ("self_attn.o_proj", [128, 128]),
            ("mlp.gate_proj", [128, 128]),
            ("mlp.up_proj", [128, 128]),
            ("mlp.down_proj", [128, 128]),
        ] {
            add(&name(part), &shape);
        }
    }
    (file, config.to_string())
}

/// What the Llama in `dir`, stored as `$form`, says.
macro_rules! says {
    ($dir:expr, $form:ty) => {{
        let tensors = Checkpoint::read($dir).unwrap();
        let mut ready = Engine::for_model::<Llama>()
            .with_tensors(Tensors::new($dir, &tensors).stored_as::<$form>())
            .using_backend(Backend::new())
            .build()
            .unwrap();
        let got = said(ready.engine(), &PROMPT, NEW);
        ready.finish(Ok(got)).unwrap()
    }};
}

/// The most a log probability may differ between a quantized model and the same values plain, in `f32`: chosen before it was run.
const LIMIT: f32 = 1e-3;

#[test]
fn a_quantized_llama_says_what_its_values_say_plain() {
    let (file, config) = wide(Some("float32"));
    let params = AffineParams::new(4, 32).unwrap();
    let [quantized, plain] = copies(&file, params, DType::F32, |name| in_groups(&file, name));
    assert!(quantized.tensors.contains_key("model.embed_tokens.scales"));
    let (quantized, plain) = (
        folder("llama-affine", &config, &quantized),
        folder("llama-plain", &config, &plain),
    );
    let far = apart(&says!(&quantized.0, Affine), &says!(&plain.0, Dense));
    eprintln!("llama in affine: {far:e} of {LIMIT:e}");
    assert!(far <= LIMIT, "{far}");
}

/// The config doesn't say the activations' type: the form does, of an embedding that has no `.weight` too.
#[test]
fn an_escaped_llamas_embedding_gives_its_activations_type() {
    let (mut file, config) = wide(None);
    for (desc, bytes) in file.tensors.values_mut() {
        let floats = values::floats(desc.dtype, bytes);
        desc.dtype = DType::BF16;
        *bytes = values::bytes(DType::BF16, &floats);
    }
    let copy = escaped(&file, |name| !name.ends_with("norm"));
    assert!(!copy.tensors.contains_key("model.embed_tokens.weight"));
    let (plain, copy) = (
        folder("llama-bf16", &config, &file),
        folder("llama-escaped", &config, &copy),
    );
    let want = says!(&plain.0, Dense);
    assert_eq!(says!(&copy.0, Dense), want);
    // So in affine, with nothing quantized.
    assert_eq!(says!(&plain.0, Affine), want);
    assert_eq!(says!(&copy.0, Affine), want);
}

/// The Llama of `dir`, its config taken as `source` says: what it scores and keeps of a prompt, and decodes after it.
fn given(dir: &Path, source: ConfigSource<Config>) -> BuildResult<Vec<u8>> {
    let tensors = Checkpoint::read(dir)?;
    let builder = Engine::for_model::<Llama>()
        .with_tensors(Tensors::new(dir, &tensors).stored_as::<Dense>())
        .using_backend(Backend::new());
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

/// Its spec of `config`, composed in code over the tensors of `dir`: the same.
fn composed(dir: &Path, config: &Config) -> Vec<u8> {
    let tensors = Checkpoint::read(dir).unwrap();
    let mut ready = Engine::composed(llama::spec(config).unwrap())
        .with_tensors(Tensors::new(dir, &tensors).stored_as::<Dense>())
        .using_backend(Backend::new())
        .build()
        .unwrap();
    let model = ready.engine().model();
    let state = model.state().unwrap();
    let mut got = stepped(&Backend::new(), (model, model.config()), state, &PROMPT);
    got.extend(picks(ready.engine(), &PROMPT, NEW));
    ready.finish(Ok(got)).unwrap()
}

#[test]
fn a_llama_given_its_config_holds_to_the_tensors_it_reads() {
    let made = llama_folder();
    let read: Config =
        serde_json::from_str(&fs::read_to_string(made.0.join("config.json")).unwrap()).unwrap();
    let configs = Configs {
        allowed: Config {
            frequencies: Frequencies {
                theta: 500.0,
                ..read.frequencies
            },
            ..read.clone()
        },
        shape: Config {
            intermediate: 48,
            ..read.clone()
        },
        tensor: "model.layers.0.mlp.gate_proj",
        read: read.clone(),
    };
    let taken = holds_given_config(&made.0, &configs, given);
    assert_eq!(taken, composed(&made.0, &configs.allowed));

    // Fewer layers are taken, the rest unread; more are refused.
    let fewer = Config {
        layers: 2,
        ..read.clone()
    };
    let got = given(&made.0, ConfigSource::Overridden(fewer.clone())).unwrap();
    assert_eq!(got, composed(&made.0, &fewer));
    let more = Config {
        layers: 4,
        ..read.clone()
    };
    let refused = given(&made.0, ConfigSource::Overridden(more)).unwrap_err();
    assert_matches!(cause(&refused), QuantError::MissingWeight { name } if name.starts_with("model.layers.3."));

    // Tied over a head of its own that differs, both are read.
    let want = given(&made.0, ConfigSource::Read).unwrap();
    let tied = Config {
        tied: true,
        ..read.clone()
    };
    assert_eq!(
        given(&made.0, ConfigSource::Overridden(tied)).unwrap(),
        want
    );

    // A tensor it never loads, under a loaded layer's name, still says how the folder is stored.
    let file = Safetensors::read(&made.0.join("model.safetensors")).unwrap();
    let mut file = file.to_file().unwrap();
    let extra = TensorDesc::new(DType::U32, [2, 2]);
    file.tensors.insert(
        "model.layers.0.mlp.extra.weight".into(),
        (extra, vec![0; 16]),
    );
    let config = fs::read_to_string(made.0.join("config.json")).unwrap();
    let odd = folder("llama-odd", &config, &file);
    let refused = given(&odd.0, ConfigSource::Overridden(read)).unwrap_err();
    assert_matches!(cause(&refused), FormatError::Matrix { name, .. } if name == "model.layers.0.mlp.extra");
}
