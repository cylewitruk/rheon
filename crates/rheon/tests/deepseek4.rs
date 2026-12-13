//! DeepSeek-V4.1 through the builder: the made-up model's folder, by ids, gives the bytes of its engine made by hand, on the CPU and on
//! Metal; and every tensor the family asks of a checkpoint is there, stored as the checkpoint's headers say it is.

#![cfg(all(unix, feature = "backend-cpu", feature = "deepseek4"))]

use std::{
    borrow::Cow,
    collections::BTreeSet,
    env, fs,
    path::Path,
    slice,
    sync::{Arc, Mutex, PoisonError},
};

#[cfg(all(target_os = "macos", feature = "backend-metal"))]
use rheon::timed;
use rheon::{
    Backend as _, BlockEncoding, DType, Engine, ExpertKey, Minifloat, Result, ScaleRule,
    TensorSource, TensorView,
    builder::{
        ReadyAlone,
        deepseek4::{DeepSeek4, Settings},
    },
    deepseek4::{self, Config},
    experts_ssd::{DiskRows, Reading},
    experts_store::{Resident, SourceReader},
    family::{Family as _, Folder},
    layers::{base::OnDevice, moe::OnHost},
    quant_fp::{BlockFloat, INPUT_FLOOR, ScaledRows},
    safetensors::Checkpoint,
    sample::{Chooser, Limit, TokenEngine},
    sched_single::{self, Settings as EngineSettings},
};
use rheon_testing::{fixtures::Fixtures, folder::Folder as Made};
use rheon_tokens::Tokens;
use serde::Deserialize as _;
use serde_json::Value;

/// The prompt every run reads: the begin token, then others of the made-up model's 277.
const PROMPT: [u32; 10] = [0, 17, 5, 230, 41, 9, 100, 3, 77, 12];
/// Tokens decoded after it, at most.
const NEW: usize = 12;
/// Tokens decoded after each prompt of the real checkpoint's, at most.
#[cfg(all(target_os = "macos", feature = "backend-metal"))]
const OBSERVED: usize = 64;
/// The most likely tokens reported with each pick.
const TOP: u8 = 4;

/// The made-up model as a checkpoint's folder: its settings, its tensors as the checkpoint stores them, and its tokenizer.
fn made_up() -> Made {
    let made = Made::new("deepseek4");
    let files = [
        ("model.json", "config.json"),
        ("model.safetensors", "model.safetensors"),
        ("tokenizer.json", "tokenizer.json"),
    ];
    let fixtures = Fixtures::of_crate("rheon-arch-deepseek4");
    for (from, to) in files {
        fs::copy(fixtures.path(from), made.0.join(to)).unwrap();
    }
    made
}

/// `config.json` of the folder `dir`.
fn document(dir: &Path) -> Value {
    serde_json::from_str(&fs::read_to_string(dir.join("config.json")).unwrap()).unwrap()
}

/// Each pick of a greedy run of `engine` over [`PROMPT`], with its log probabilities, as bytes.
fn picks(engine: &mut impl TokenEngine) -> Vec<u8> {
    let chooser = Chooser {
        logprobs: Some(TOP),
        ..Chooser::greedy()
    };
    let mut bytes = Vec::new();
    engine.read(&PROMPT, &chooser, &Limit::None).unwrap();
    for _ in 0..NEW {
        let pick = engine.decode(&chooser, &Limit::None).unwrap();
        bytes.extend(pick.token.to_le_bytes());
        let logprobs = pick.logprobs.expect("log probabilities");
        bytes.extend(logprobs.chosen.to_bits().to_le_bytes());
        for likely in &logprobs.top {
            bytes.extend(likely.token.to_le_bytes());
            bytes.extend(likely.logprob.to_bits().to_le_bytes());
        }
        if engine.ends().contains(&pick.token) {
            break;
        }
    }
    bytes
}

/// The tuning with each of `changes`.
fn settings(changes: &[&str]) -> Settings {
    let mut layers = DeepSeek4::layers().change("store.gib=1").unwrap();
    for change in changes {
        layers = layers.change(change).unwrap();
    }
    DeepSeek4::settings(layers).unwrap().settings
}

/// The made-up model in `dir` made by hand on `backend`: every expert resident, its tables read from disk, on one rank with no pass.
macro_rules! by_hand {
    ($backend:expr, $dir:expr) => {{
        let (backend, dir) = (Arc::new($backend), $dir);
        let whole = document(dir);
        let config: Config = serde_json::from_value(whole.clone()).unwrap();
        let format = BlockFloat::deserialize(&whole["quantization_config"]).unwrap();
        let tensors = Checkpoint::read(dir).unwrap();
        let catalog = Arc::new(deepseek4::catalog(&config, &format, &tensors).unwrap());
        let keys = catalog.layers().flat_map(|(layer, experts)| {
            (0..experts.count()).map(move |e| ExpertKey {
                layer,
                expert: u16::try_from(e).unwrap(),
            })
        });
        let reader = SourceReader::new(Arc::clone(&catalog), &tensors);
        let store = Resident::load(&*backend, &reader, keys).unwrap();
        let tokens = Tokens::from_tokenizer_json(dir.join("tokenizer.json")).unwrap();
        let (map, count) = deepseek4::token_map(&tokens).unwrap();
        let reading = Reading {
            window: 4096,
            threads: 2,
            budget: 1 << 20,
        };
        let plane = |name: &String| DiskRows::open(dir, slice::from_ref(name), reading);
        let open = |names: &[String]| ScaledRows::new(plane(&names[0])?, plane(&names[1])?);
        let model = deepseek4::load(
            Arc::clone(&backend),
            &config,
            (&format, &tensors),
            (catalog, store),
            |_, _, _| Ok(OnHost),
            ((&map, count), &open),
        )
        .unwrap();
        let (config, state) = (model.config().clone(), model.state().unwrap());
        let queue = backend.new_queue().unwrap();
        let settings = EngineSettings {
            chunk: 512,
            picks_on_device: false,
            points: 8,
            ends: rheon::sample::checkpoint_ends(dir).unwrap(),
        };
        let mut engine =
            sched_single::Engine::new(backend, model, config, state, queue, (), settings, ())
                .unwrap()
                .choosing(Some(OnDevice));
        picks(&mut engine)
    }};
}

/// The made-up model in `dir` through the builder alone on `backend`, by ids, with `settings`.
macro_rules! built {
    ($backend:expr, $dir:expr, $settings:expr) => {{
        let dir = $dir;
        let tensors = Checkpoint::read(dir).unwrap();
        let mut ready = Engine::builder()
            .with_backend($backend)
            .with_model::<DeepSeek4, _>(Folder::new(dir, &tensors))
            .with_settings($settings)
            .build()
            .unwrap();
        let got = picks(ready.engine());
        // Its tables were read from disk.
        assert!(ready.table_reads().gathers > 0);
        ready.finish(Ok(())).unwrap();
        got
    }};
}

/// Every expert held, then room for a few that land, guessed ahead.
const ROOMS: [&[&str]; 2] = [
    &["store.slots=40"],
    &["store.slots=12", "load.stay=false", "guesses.ahead=[2, 1]"],
];

#[test]
fn the_made_up_model_through_the_builder_is_the_model_made_by_hand_on_the_cpu() {
    let made = made_up();
    let want = by_hand!(rheon::cpu::Backend::new(), &made.0);
    assert!(want.len() > 4 * 40, "{} bytes", want.len());
    for changes in ROOMS {
        let got = built!(rheon::cpu::Backend::new(), &made.0, settings(changes));
        assert_eq!(got, want, "{changes:?}");
    }
}

#[cfg(all(target_os = "macos", feature = "backend-metal"))]
#[test]
fn the_made_up_model_through_the_builder_is_the_model_made_by_hand_on_metal() {
    let made = made_up();
    let want = by_hand!(rheon::metal::Backend::new().unwrap(), &made.0);
    assert!(want.len() > 4 * 40, "{} bytes", want.len());
    for changes in ROOMS {
        let backend = rheon::metal::Backend::new().unwrap();
        let got = built!(backend, &made.0, settings(changes));
        assert_eq!(got, want, "{changes:?}");
    }
}

/// A source that notes every name asked of it.
struct Noted<T> {
    source: T,
    asked: Mutex<BTreeSet<String>>,
}

impl<T> Noted<T> {
    fn note(&self, name: &str) {
        let mut asked = self.asked.lock().unwrap_or_else(PoisonError::into_inner);
        asked.insert(name.to_owned());
    }
}

impl<T: TensorSource> TensorSource for Noted<T> {
    fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        self.note(name);
        self.source.tensor(name)
    }

    fn stored<'n>(&self, name: &'n str) -> Cow<'n, str> {
        self.source.stored(name)
    }

    fn raw(&self, name: &str) -> Option<(&str, &[usize], &[u8])> {
        self.note(name);
        self.source.raw(name)
    }
}

/// Tensor `name` of `source` as its header has it: its type's name and its shape.
fn header(source: &impl TensorSource, name: &str) -> Option<(String, Vec<usize>)> {
    if let Some((dtype, shape, _)) = source.raw(name) {
        return Some((dtype.to_owned(), shape.to_vec()));
    }
    let desc = source.tensor(name)?.desc().clone();
    let dtype = match desc.dtype {
        DType::BF16 => "BF16",
        DType::F32 => "F32",
        other => return Some((format!("{other:?}"), desc.shape)),
    };
    Some((dtype.to_owned(), desc.shape))
}

/// The matrices stored in FP8 by blocks, by the last of their names: the attention's, the n-grams' and the shared expert's products.
const IN_BLOCKS: [&str; 10] = [
    ".attn.wq_a",
    ".attn.wq_b",
    ".attn.wkv",
    ".attn.wo_a",
    ".attn.wo_b",
    ".attn.indexer.wq_b",
    ".engram.wkv",
    ".shared_experts.w1",
    ".shared_experts.w2",
    ".shared_experts.w3",
];

/// The type that the checkpoint's form gives tensor `name` of `source`, whose matrices are stored in blocks of `block`, and its shape, a
/// scale's by its matrix's (the loader asks each other of the settings' shape): a routed expert's matrix in FP4 with a scale for each 32
/// of a row; an n-gram table in FP8 with a scale for each 32 of a row; those of [`IN_BLOCKS`] in FP8 with a scale for each block; mixes,
/// sinks and the routers' biases in `f32`; the rest in `bf16`.
fn stored_as(source: &impl TensorSource, name: &str, block: [usize; 2]) -> (String, Vec<usize>) {
    let shape_of = |name: &str| header(source, name).map(|(_, shape)| shape).unwrap();
    let (stem, part) = name.rsplit_once('.').unwrap();
    let expert = stem.contains(".ffn.experts.");
    let table = stem.ends_with(".engram.embed");
    let blocked = IN_BLOCKS.iter().any(|m| stem.ends_with(m));
    let scaled = header(source, &format!("{stem}.scale")).is_some();
    assert_eq!(scaled, expert || table || blocked, "{stem}'s scales");
    match part {
        "weight" if expert => ("I8".into(), shape_of(name)),
        "weight" if table || blocked => ("F8_E4M3".into(), shape_of(name)),
        "scale" if expert || table => {
            let weight = shape_of(&format!("{stem}.weight"));
            let values = if expert { 2 * weight[1] } else { weight[1] };
            ("F8_E8M0".into(), vec![weight[0], values / 32])
        }
        "scale" => {
            let weight = shape_of(&format!("{stem}.weight"));
            let blocks = [weight[0].div_ceil(block[0]), weight[1].div_ceil(block[1])];
            ("F8_E8M0".into(), blocks.to_vec())
        }
        _ if name.contains(".hc_")
            || name.ends_with(".attn_sink")
            || name.ends_with(".gate.bias") =>
        {
            ("F32".into(), shape_of(name))
        }
        _ => ("BF16".into(), shape_of(name)),
    }
}

/// Builds DeepSeek-V4.1 of the folder `dir` through the builder on the CPU, noting each tensor the family asks for: each that is there
/// is stored as the checkpoint's form says; with `whole`, every tensor of a layer of the text model is asked for. `quantization_config`
/// reads as `BlockFloat` with FP8 inputs in blocks of 32. Returns how many tensors were checked.
fn names_checked(dir: &Path, whole: bool) -> usize {
    let config: Config = serde_json::from_value(document(dir)).unwrap();
    let format = BlockFloat::deserialize(&document(dir)["quantization_config"]).unwrap();
    let inputs = BlockEncoding::new(
        Minifloat::E4M3,
        32,
        Minifloat::E8M0,
        INPUT_FLOOR,
        ScaleRule::PowerUp,
    )
    .unwrap();
    assert_eq!(format.inputs, Some(inputs));
    // SAFETY: nothing changes the checkpoint's files while the test runs.
    let checkpoint = unsafe { Checkpoint::map(dir) }.unwrap();
    let noted = Noted {
        source: checkpoint,
        asked: Mutex::default(),
    };
    {
        let tensors = Folder::new(dir, &noted);
        let ready: Result<ReadyAlone<rheon::cpu::Backend, DeepSeek4>> = Engine::builder()
            .with_backend(rheon::cpu::Backend::new())
            .with_model::<DeepSeek4, _>(tensors)
            .with_settings(settings(&["store.slots=8"]))
            .build();
        ready.unwrap().finish(Ok(())).unwrap();
    }
    let Noted { source, asked } = noted;
    let mut asked = asked.into_inner().unwrap_or_else(PoisonError::into_inner);
    // The tables, which are read from their files, not asked of the source.
    for &layer in config.ngrams.iter().flat_map(|n| &n.layers) {
        for part in ["weight", "scale"] {
            asked.insert(format!("layers.{layer}.engram.embed.{part}"));
        }
    }
    let held: Vec<&String> = (asked.iter())
        .filter(|name| header(&source, name).is_some())
        .collect();
    for name in &held {
        let want = stored_as(&source, name, format.block);
        assert_eq!(header(&source, name).unwrap(), want, "{name}");
    }
    if whole {
        let text = (0..config.layers.len()).map(|l| format!("layers.{l}."));
        let text: Vec<String> = text.collect();
        // The router's bias for image tokens is vision's.
        let names = (source.names())
            .filter(|n| text.iter().any(|t| n.starts_with(t)) && !n.ends_with(".gate.bias_vl"));
        let unasked: Vec<&str> = names.filter(|name| !asked.contains(*name)).collect();
        assert!(
            unasked.is_empty(),
            "tensors of the text layers not read: {unasked:?}"
        );
    }
    held.len()
}

#[test]
fn every_tensor_the_family_asks_of_the_made_up_checkpoint_is_stored_as_its_form_says() {
    let made = made_up();
    let checked = names_checked(&made.0, true);
    assert!(checked > 400, "{checked} tensors");
}

/// The real checkpoint, in the folder `DEEPSEEK_V41_CHECKPOINT` names: its index and shards' headers. Builds its text model on the CPU,
/// with its 9.17 GiB of resident weights.
#[test]
#[ignore = "needs DeepSeek-V4.1's checkpoint, in DEEPSEEK_V41_CHECKPOINT"]
fn every_tensor_the_family_asks_of_the_checkpoint_is_stored_as_its_form_says() {
    let dir = env::var_os("DEEPSEEK_V41_CHECKPOINT").expect("DEEPSEEK_V41_CHECKPOINT");
    let checked = names_checked(Path::new(&dir), true);
    eprintln!("{checked} tensors checked");
}

/// Greedy tokens of the real checkpoint, in the folder `DEEPSEEK_V41_CHECKPOINT` names, after each prompt of `DEEPSEEK_V41_PROMPTS`
/// (`.tok` files, as `PATH` lists them), on Metal with the experts' store at `DEEPSEEK_V41_STORE_GIB`: an observation, as no reference
/// runs the whole checkpoint here.
#[cfg(all(target_os = "macos", feature = "backend-metal"))]
#[test]
#[ignore = "needs DeepSeek-V4.1's checkpoint, in DEEPSEEK_V41_CHECKPOINT, and prompts, in DEEPSEEK_V41_PROMPTS"]
fn the_checkpoints_greedy_tokens_are_printed() {
    let dir = env::var_os("DEEPSEEK_V41_CHECKPOINT").expect("DEEPSEEK_V41_CHECKPOINT");
    let prompts = env::var_os("DEEPSEEK_V41_PROMPTS").expect("DEEPSEEK_V41_PROMPTS");
    let gib = env::var("DEEPSEEK_V41_STORE_GIB").expect("DEEPSEEK_V41_STORE_GIB");
    let dir = Path::new(&dir);
    // SAFETY: nothing changes the checkpoint's files while the test runs.
    let tensors = unsafe { Checkpoint::map(dir) }.unwrap();
    let mut ready = Engine::builder()
        .with_backend(rheon::metal::Backend::new().unwrap())
        .with_model::<DeepSeek4, _>(Folder::new(dir, &tensors))
        .with_settings(settings(&[&format!("store.gib={gib}")]))
        .build()
        .unwrap();
    let text = Tokens::from_tokenizer_json(dir.join("tokenizer.json")).unwrap();
    for file in env::split_paths(&prompts) {
        let prompt: Vec<u32> = (fs::read_to_string(&file).unwrap().split_whitespace())
            .map(|t| t.parse().unwrap())
            .collect();
        let engine = ready.engine();
        engine.reset().unwrap();
        let tokens = timed::decode(engine, &prompt, OBSERVED).unwrap().ids;
        let said = text.decode(&tokens);
        eprintln!(
            "{}: {} ids, then {tokens:?}\n{said:?}",
            file.display(),
            prompt.len()
        );
    }
    ready.finish(Ok(())).unwrap();
}
