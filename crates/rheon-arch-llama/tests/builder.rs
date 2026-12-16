//! Llama through the builder on the CPU: a made-up folder through it gives the bytes of its engine made by hand, and so does Llama
//! described in code; a quantized one says what the same values plain do, and an escaped one's bytes are the plain one's; a folder of
//! experts is refused.

#![cfg(unix)]

use std::{collections::BTreeMap, fs, sync::Arc};

use described::spec_of;
use rheon::{
    Backend as _, DType, Dense, Engine, TensorDesc, TensorFile,
    cpu::Backend,
    family::Tensors,
    quant_mlx::{Affine, AffineParams},
    safetensors::{Checkpoint, Safetensors, write},
    sample::checkpoint_ends,
    sched_single::{self, Settings as EngineSettings},
    testing::{
        forms::{apart, copies, escaped, folder, in_groups, said},
        picks,
    },
};
use rheon_arch_llama::{Config, family::Llama, load};
use rheon_testing::{fixtures, folder::Folder as Made, values};
use serde_json::json;

#[path = "described/mod.rs"]
mod described;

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
    let model = load(Arc::clone(&backend), config.unwrap(), &Dense, &tensors).unwrap();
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
fn llama_described_in_code_through_the_builder_gives_llamas_tokens() {
    let made = llama_folder();
    let tensors = Checkpoint::read(&made.0).unwrap();
    let folder = Tensors::new(&made.0, &tensors).stored_as::<Dense>();
    let config: Config =
        serde_json::from_str(&fs::read_to_string(made.0.join("config.json")).unwrap()).unwrap();

    let mut llama = Engine::for_model::<Llama>()
        .with_tensors(folder)
        .using_backend(Backend::new())
        .build()
        .unwrap();
    let mut described = Engine::composed(spec_of(&config))
        .with_tensors(folder)
        .using_backend(Backend::new())
        .build()
        .unwrap();

    // Its stops are the end tokens that Llama's folder gives.
    assert_eq!(described.engine().ends(), llama.engine().ends());
    let want = picks(llama.engine(), &PROMPT, NEW);
    assert_eq!(picks(described.engine(), &PROMPT, NEW), want);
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
    let error = got.err().expect("refused").to_string();
    assert!(
        error.contains("llama reads no folder of experts"),
        "{error}"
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
