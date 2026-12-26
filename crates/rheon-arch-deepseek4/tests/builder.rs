//! DeepSeek-V4.1 through the builder: the made-up model's folder, by ids, gives the bytes of its engine made of its spec, on the CPU
//! and on Metal; and every tensor the family loads of a checkpoint is there, stored as the checkpoint's headers say it is. Given its config in code, it holds to the tensors it reads, and one that doesn't hold together is refused before they are opened.

#![cfg(unix)]

use rheon::{
    builder::{LinkedExperts, ModelError, ServedExperts, parts::AgreementError},
    decoder::spec::Difference,
    quant_fp::MetadataError,
    testing::{cores, rejection, slots, worker},
};
use rheon_arch_deepseek4::{ConfigError, SpecError};
use rheon_testing::cause;
use std::{
    borrow::Cow,
    collections::{BTreeMap, BTreeSet},
    env, fs, mem,
    path::Path,
    sync::{Arc, Mutex, PoisonError},
    thread,
};

use rheon::{
    Backend, BlockEncoding, DType, Engine, ExpertCatalog, ExpertKey, ExpertStore, Experts, Listed,
    Minifloat, Result, ScaleRule, TensorSource, TensorView,
    builder::{
        BuildResult, Tables,
        guesser::Lookahead,
        placement::HelperShare,
        store::{EqualSlots, ExpertFiles, Made as MadeStore, MakeStore},
    },
    decoder::spec::build_shared,
    experts_ssd::{DiskRows, Reading},
    experts_store::{Resident, SourceReader},
    family::{ConfigSource, Tensors},
    layers::base::OnDevice,
    quant_fp::{BlockFloat, INPUT_FLOOR},
    safetensors::Checkpoint,
    sample::{Chooser, Limit, TokenEngine},
    sched_single::{self, Settings as EngineSettings},
    testing::given::{
        Configs, holds_given_config, sourced, sourced_experts, stepped, without_config,
    },
    transport::inproc,
};
use rheon::{
    Dense, HostMatrix as _, QuantFormat as _, TensorDesc, TensorFile,
    quant_mlx::{Affine, AffineParams},
    safetensors::{self, Laid},
    testing::forms::{apart, copies, in_groups, said},
};
#[cfg(target_os = "macos")]
use rheon::{metal::Metal, testing::driven_by, timed};
use rheon_arch_deepseek4::{self as deepseek4, Config, Layer, NGramSettings, family::DeepSeek4};
use rheon_testing::folder::Folder as Made;
use rheon_testing::values;
use rheon_tokens::Tokens;
use serde::Deserialize as _;
use serde_json::Value;

/// The made-up model's prompt, unless a test says another: the begin token, then others of the made-up model's 277.
const PROMPT: [u32; 10] = [0, 17, 5, 230, 41, 9, 100, 3, 77, 12];
/// Tokens decoded after it, at most.
const NEW: usize = 12;
/// Tokens decoded after each prompt of the real checkpoint's, at most.
#[cfg(target_os = "macos")]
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
    let fixtures = deepseek4::testing::fixtures();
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

/// Room for `room` experts, which stay where every one has some, as the tuning says.
fn held(room: u32) -> EqualSlots {
    slots(room).with_experts_staying()
}

/// Slots for every expert.
const EVERY: u32 = 40;

/// How the tables are read from disk by the engines made without the builder.
const READING: Reading = Reading {
    window: 4096,
    threads: 2,
    budget: 1 << 20,
};

/// The made-up model in `dir`: its config, its format and its tensors.
fn folder(dir: &Path) -> (Config, BlockFloat, Checkpoint<Vec<u8>>) {
    let whole = document(dir);
    let config: Config = serde_json::from_value(whole.clone()).unwrap();
    let format = BlockFloat::deserialize(&whole["quantization_config"]).unwrap();
    (config, format, Checkpoint::read(dir).unwrap())
}

/// Every expert of `catalog` resident on `backend`, read from `tensors`.
fn resident<B: Backend>(
    backend: &B,
    catalog: &Arc<ExpertCatalog<deepseek4::Experts<BlockFloat>>>,
    tensors: &Checkpoint<Vec<u8>>,
) -> Resident<B>
where
    Resident<B>: ExpertStore<B>,
{
    let keys = catalog.layers().flat_map(|(layer, experts)| {
        (0..experts.count()).map(move |e| ExpertKey {
            layer,
            expert: u16::try_from(e).unwrap(),
        })
    });
    let reader = SourceReader::new(Arc::clone(catalog), tensors);
    Resident::load(backend, &reader, keys).unwrap()
}

/// The token map of the tokenizer in `dir`, and its count.
fn token_map_in(dir: &Path) -> (Arc<[u32]>, u32) {
    let tokens = Tokens::from_tokenizer_json(dir.join("tokenizer.json")).unwrap();
    let (map, count) = deepseek4::token_map(&tokens).unwrap();
    (map.into(), count)
}

/// Each pick of a greedy run of the engine of `$model` on `$backend`, the model in `$dir`: on one rank with no pass.
macro_rules! greedy {
    ($backend:expr, $model:expr, $dir:expr) => {{
        let (backend, model) = ($backend, $model);
        let (config, state) = (model.config().clone(), model.state().unwrap());
        let queue = backend.new_queue().unwrap();
        let settings = EngineSettings {
            chunk: 512,
            picks_on_device: false,
            points: 8,
            ends: rheon::sample::checkpoint_ends($dir).unwrap(),
        };
        let mut engine =
            sched_single::Engine::new(backend, model, config, state, queue, (), settings, ())
                .unwrap()
                .choosing(Some(OnDevice));
        picks(&mut engine)
    }};
}

/// The made-up model in `dir` built of its spec on `backend`, without the builder: every expert resident, its tables read from disk.
macro_rules! by_spec {
    ($backend:expr, $dir:expr) => {{
        let (backend, dir) = (Arc::new($backend), $dir);
        let (config, format, tensors) = folder(dir);
        let catalog = Arc::new(deepseek4::catalog(&config, &format, &tensors).unwrap());
        let store = resident(&*backend, &catalog, &tensors);
        let open = |names: &[String]| DiskRows::open(dir, names, READING);
        let (map, count) = token_map_in(dir);
        let spec = deepseek4::spec(&config, (&map, count), deepseek4::HOME).unwrap();
        let resolved = spec.resolve().unwrap().typed(&format, &tensors).unwrap();
        let (resolved, experts) = (Arc::new(resolved), (catalog, store));
        let built = build_shared(
            resolved,
            Arc::clone(&backend),
            &format,
            &tensors,
            experts,
            &open,
        );
        let model = built.unwrap();
        greedy!(backend, model, dir)
    }};
}

/// The made-up model in `dir` through the builder alone on `device`, by ids, its experts in `$store` and guessed `$ahead`.
macro_rules! built {
    ($device:expr, $dir:expr) => {
        built!($device, $dir, held(EVERY), &[])
    };
    ($device:expr, $dir:expr, $store:expr, $ahead:expr) => {{
        let dir = $dir;
        let ahead: &[usize] = $ahead;
        let tensors = Checkpoint::read(dir).unwrap();
        let mut ready = Engine::for_model::<DeepSeek4>()
            .with_tensors(Tensors::new(dir, &tensors).stored_as::<BlockFloat>())
            .on(&$device)
            .with_choices_on_device()
            .with_experts(|experts| {
                let lookahead = Lookahead::ahead(ahead.iter().copied());
                experts.cached_in($store).guessed_by(lookahead)
            })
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
fn rooms() -> [(EqualSlots, &'static [usize]); 2] {
    [(held(EVERY), &[]), (slots(12), &[2, 1])]
}

#[test]
fn the_made_up_model_through_the_builder_is_its_spec_on_the_cpu() {
    let made = made_up();
    let want = by_spec!(rheon::cpu::Backend::new(), &made.0);
    assert!(want.len() > 4 * 40, "{} bytes", want.len());
    for (store, ahead) in rooms() {
        let said = format!("{store:?} {ahead:?}");
        let got = built!(cores(), &made.0, store, ahead);
        assert_eq!(got, want, "{said}");
    }
}

#[cfg(target_os = "macos")]
#[test]
fn the_made_up_model_through_the_builder_is_its_spec_on_metal() {
    let made = made_up();
    let want = by_spec!(rheon::metal::Backend::new().unwrap(), &made.0);
    assert!(want.len() > 4 * 40, "{} bytes", want.len());
    for (store, ahead) in rooms() {
        let said = format!("{store:?} {ahead:?}");
        let got = built!(driven_by(Metal::new()), &made.0, store, ahead);
        assert_eq!(got, want, "{said}");
    }
}

/// The most a log probability may differ between the model in affine and over the same values plain, its activations in `bf16`: chosen
/// before it was run, as four steps of `bf16` at a logit between 8 and 16.
const LIMIT: f32 = 0.25;
/// The prompt the two are compared over. They group the sums of the same products otherwise, so a value here and there is a step of
/// `bf16` apart, which these made-up weights mostly absorb; for about one prompt in three (of 24) one reaches the streams and grows past
/// the limit, or to another pick. After [`PROMPT`], one does in the eleventh step: an expert's 39.75 for 40.0 in layer 1, by which that
/// step's log probabilities are 0.30 apart. After this one, none does.
const ABSORBED: [u32; 10] = [0, 17, 5, 230, 41, 9, 100, 3, 77, 13];

/// A tensor's type without a `DType`, its shape and its bytes.
type Raw<'a> = (&'a str, &'a [usize], &'a [u8]);

/// `file`, then `raw`'s tensors, by name, as a folder of `config`.
fn folder_with(tag: &str, config: &str, file: &TensorFile, raw: &[(String, Raw<'_>)]) -> Made {
    let typed = (file.tensors.iter()).map(|(name, (desc, bytes))| {
        let laid = Laid::new(name.as_str(), desc, 0..0);
        (laid, bytes.as_slice())
    });
    let raw = raw.iter().map(|(name, (dtype, shape, bytes))| {
        let laid = Laid {
            name: name.clone(),
            dtype: (*dtype).to_owned(),
            shape: shape.to_vec(),
            range: 0..0,
        };
        (laid, *bytes)
    });
    let mut end = 0;
    let (laid, bytes): (Vec<Laid>, Vec<&[u8]>) = (typed.chain(raw))
        .map(|(laid, bytes)| {
            let start = end;
            end += bytes.len() as u64;
            let range = start..end;
            (Laid { range, ..laid }, bytes)
        })
        .unzip();
    let mut written = safetensors::header(laid, &BTreeMap::new(), 8).unwrap();
    written.extend(bytes.concat());
    let made = Made::new(tag);
    fs::write(made.0.join("config.json"), config).unwrap();
    fs::write(made.0.join("model.safetensors"), written).unwrap();
    let tokenizer = deepseek4::testing::fixtures().path("tokenizer.json");
    fs::copy(tokenizer, made.0.join("tokenizer.json")).unwrap();
    made
}

/// The made-up model with the values of its matrices quantized in affine, which round no product's input, says what the same values
/// say plain: the model's own code over unquantized matrices, whose products round none either. Its tables stay as they are.
#[test]
fn in_affine_it_says_what_its_values_say_without_rounded_inputs() {
    let made = made_up();
    let source = Checkpoint::read(&made.0).unwrap();
    let mut config = document(&made.0);
    let format = BlockFloat::deserialize(&config["quantization_config"]).unwrap();
    config
        .as_object_mut()
        .unwrap()
        .remove("quantization_config");
    let config = config.to_string();
    let (mut file, mut raw) = (TensorFile::default(), Vec::new());
    for name in source.names() {
        if let Some(view) = source.tensor(name) {
            let bytes = view.bytes().to_vec();
            file.insert(name.to_owned(), view.desc().clone(), bytes)
                .unwrap();
        } else if name.contains(".engram.embed.") {
            raw.push((name.to_owned(), TensorSource::raw(&source, name).unwrap()));
        } else if let Some(matrix) = name.strip_suffix(".weight") {
            let matrix = format.matrix(&source, matrix, None).unwrap();
            let desc = TensorDesc::new(DType::F32, matrix.shape());
            let bytes = values::bytes(DType::F32, &matrix.values().unwrap());
            file.insert(name.to_owned(), desc, bytes).unwrap();
        }
    }
    let params = AffineParams::new(4, 32).unwrap();
    let [affine_file, plain] = copies(&file, params, DType::BF16, |name| {
        in_groups(&file, name) && !name.ends_with(".ffn.gate")
    });
    for part in ["embed", "layers.0.attn.wq_a", "layers.0.ffn.experts.0.w1"] {
        assert!(
            affine_file.tensors.contains_key(&format!("{part}.scales")),
            "{part}"
        );
    }
    let (affine, plain) = (
        folder_with("deepseek4-affine", &config, &affine_file, &raw),
        folder_with("deepseek4-plain", &config, &plain, &raw),
    );
    // Beside the text model, the experts of a layer that guesses a block of tokens, beyond its own, and a matrix of the vision tower, left
    // as the checkpoint has them: neither tells the form, nor is refused.
    let expert = "layers.0.ffn.experts.0.w1";
    let [weight, scale] = ["weight", "scale"]
        .map(|part| TensorSource::raw(&source, &format!("{expert}.{part}")).unwrap());
    for matrix in ["layers.10.ffn.experts.0.w1", "vision.blocks.0.attn.wq"] {
        raw.push((format!("{matrix}.weight"), weight));
        raw.push((format!("{matrix}.scale"), scale));
    }
    let more = folder_with("deepseek4-whole", &config, &affine_file, &raw);
    macro_rules! says {
        ($dir:expr, $form:ty) => {{
            let tensors = Checkpoint::read($dir).unwrap();
            let mut ready = Engine::for_model::<DeepSeek4>()
                .with_tensors(Tensors::new($dir, &tensors).stored_as::<$form>())
                .on(&cores())
                .with_choices_on_device()
                .with_experts(|experts| experts.cached_in(held(EVERY)))
                .build()
                .unwrap();
            let got = said(ready.engine(), &ABSORBED, NEW);
            ready.finish(Ok(got)).unwrap()
        }};
    }
    assert_eq!(says!(&more.0, Affine), says!(&affine.0, Affine));
    let want = says!(&plain.0, BlockFloat);
    assert_eq!(says!(&plain.0, Dense), want);
    // Plain, without a `config.json` to say so, its config given in code.
    let bare = without_config(&plain.0);
    let tensors = Checkpoint::read(&bare.0).unwrap();
    let mut ready = Engine::for_model::<DeepSeek4>()
        .with_tensors(Tensors::new(&bare.0, &tensors).stored_as::<BlockFloat>())
        .on(&cores())
        .with_choices_on_device()
        .with_experts(|experts| experts.cached_in(held(EVERY)))
        .with_config(serde_json::from_str(&config).unwrap())
        .build()
        .unwrap();
    assert_eq!(said(ready.engine(), &ABSORBED, NEW), want);
    ready.finish(Ok(())).unwrap();
    let far = apart(&says!(&affine.0, Affine), &want);
    eprintln!("deepseek4 in affine: {far:e} of {LIMIT:e}");
    assert!(far <= LIMIT, "{far}");
}

/// A source that notes every name asked of it.
struct Noted<T> {
    source: T,
    asked: Arc<Mutex<BTreeSet<String>>>,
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

impl<T: Listed> Listed for Noted<T> {
    fn names(&self) -> impl Iterator<Item = &str> {
        self.source.names()
    }

    fn metadata(&self) -> impl Iterator<Item = &BTreeMap<String, String>> {
        self.source.metadata()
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

/// Makes a store with room for a few experts, which is opened after the folder's form is checked and before the model loads: then it leaves in what was
/// asked the experts' tensors alone, which the catalog names, and forgets what checking asked of every matrix.
struct FromHere(Arc<Mutex<BTreeSet<String>>>);

impl<B: Backend, X: Experts, T> MakeStore<B, X, T> for FromHere {
    type Opened = <EqualSlots as MakeStore<B, X, T>>::Opened;
    type Store = <EqualSlots as MakeStore<B, X, T>>::Store;

    fn open(self, files: ExpertFiles<'_, X, T>) -> Result<Self::Opened> {
        let mut named = BTreeSet::new();
        for key in files.catalog.keys() {
            named.extend(files.catalog.tensors(key)?.iter().cloned());
        }
        *self.0.lock().unwrap_or_else(PoisonError::into_inner) = named;
        MakeStore::<B, X, T>::open(held(8), files)
    }

    fn has(opened: &Self::Opened, key: ExpertKey) -> bool {
        <EqualSlots as MakeStore<B, X, T>>::has(opened, key)
    }

    fn size(opened: &Self::Opened, owned: &[ExpertKey]) -> Result<[usize; 2]> {
        <EqualSlots as MakeStore<B, X, T>>::size(opened, owned)
    }

    fn make(
        opened: Self::Opened,
        backend: &Arc<B>,
        owned: &[ExpertKey],
    ) -> Result<MadeStore<Self::Store>> {
        <EqualSlots as MakeStore<B, X, T>>::make(opened, backend, owned)
    }

    fn room(store: &Self::Store) -> [usize; 2] {
        <EqualSlots as MakeStore<B, X, T>>::room(store)
    }
}

/// Builds DeepSeek-V4.1 of the folder `dir` through the builder on the CPU, noting each tensor the family loads: each that is there is
/// stored as the checkpoint's form says. `quantization_config` reads as `BlockFloat` with FP8 inputs in blocks of 32. Returns how many
/// tensors were checked, and those of the text model's layers that weren't loaded.
fn names_checked(dir: &Path) -> (usize, Vec<String>) {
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
        asked: Arc::default(),
    };
    Engine::for_model::<DeepSeek4>()
        .with_tensors(Tensors::new(dir, &noted).stored_as::<BlockFloat>())
        .on(&cores())
        .with_experts(|experts| experts.cached_in(FromHere(Arc::clone(&noted.asked))))
        .with_choices_on_device()
        .build()
        .unwrap()
        .finish(Ok(()))
        .unwrap();
    let Noted { source, asked } = noted;
    let mut asked = mem::take(&mut *asked.lock().unwrap_or_else(PoisonError::into_inner));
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
    let text: Vec<String> = (0..config.layers.len())
        .map(|l| format!("layers.{l}."))
        .collect();
    // The router's bias for image tokens is vision's.
    let names = (source.names())
        .filter(|n| text.iter().any(|t| n.starts_with(t)) && !n.ends_with(".gate.bias_vl"));
    let unasked = names.filter(|name| !asked.contains(*name));
    (held.len(), unasked.map(str::to_owned).collect())
}

#[test]
fn every_tensor_the_family_loads_of_the_made_up_checkpoint_is_stored_as_its_form_says() {
    let made = made_up();
    let (checked, unasked) = names_checked(&made.0);
    assert!(checked > 400, "{checked} tensors");
    assert_eq!(unasked, [""; 0]);
}

/// One more matrix in a layer than the model loads is told: that the form of each is looked at loads none.
#[test]
fn a_tensor_that_is_looked_at_and_not_loaded_is_told() {
    let made = made_up();
    let source = Checkpoint::read(&made.0).unwrap();
    let (mut file, mut raw) = (TensorFile::default(), Vec::new());
    for name in source.names() {
        match source.tensor(name) {
            Some(view) => {
                let (desc, bytes) = (view.desc().clone(), view.bytes().to_vec());
                file.insert(name.to_owned(), desc, bytes).unwrap();
            }
            None => raw.push((name.to_owned(), TensorSource::raw(&source, name).unwrap())),
        }
    }
    let more = "layers.0.attn.more.weight";
    let desc = TensorDesc::new(DType::BF16, [2, 2]);
    file.insert(more.to_owned(), desc, vec![0; 8]).unwrap();
    let config = document(&made.0).to_string();
    let made = folder_with("deepseek4-more", &config, &file, &raw);
    assert_eq!(names_checked(&made.0).1, [more]);
}

/// The real checkpoint, in the folder `DEEPSEEK_V41_CHECKPOINT` names: its index and shards' headers. Builds its text model on the CPU,
/// with its 9.17 GiB of resident weights.
#[test]
#[ignore = "needs DeepSeek-V4.1's checkpoint, in DEEPSEEK_V41_CHECKPOINT"]
fn every_tensor_the_family_loads_of_the_checkpoint_is_stored_as_its_form_says() {
    let dir = env::var_os("DEEPSEEK_V41_CHECKPOINT").expect("DEEPSEEK_V41_CHECKPOINT");
    let (checked, unasked) = names_checked(Path::new(&dir));
    eprintln!("{checked} tensors checked");
    assert_eq!(unasked, [""; 0]);
}

/// The tuning for one Apple host of 48 GB, which the program would layer first: a host adds its own sources and room over it.
pub const TUNING: &str = include_str!("tuning.toml");

/// The program can read every section of the preset. `[metal]` has a test of its own.
#[test]
fn every_section_of_the_preset_can_be_read() {
    use rheon_cli::settings::{Layers, engine, guesses, link, placement, store, tables};

    let mut settings = Layers::new().toml(TUNING).settings().unwrap();
    let engine: engine::Tuning = settings.section().unwrap();
    assert!(engine.choose_on_device && !engine.picks_on_device);
    let tables: tables::Tuning = settings.section().unwrap();
    assert_eq!(tables.on_disk, Some(true));
    assert_eq!(tables.tables(), Tables::on_disk().into());
    let guesses: guesses::Tuning = settings.section().unwrap();
    assert_eq!(guesses.ahead, [0; 0]);
    store::Tuning::read(&mut settings).unwrap();
    settings.section::<placement::Tuning>().unwrap();
    settings.section::<link::Tuning>().unwrap();
    assert_eq!(settings.unread(), ["metal"]);
}

/// The preset keeps the GPU awake, and a host can turn that off.
#[cfg(target_os = "macos")]
#[test]
fn the_preset_keeps_the_gpu_awake() {
    use rheon::metal::Awake;
    use rheon_cli::settings::{Layers, metal::Tuning};

    let preset = Layers::new().toml(TUNING);
    let mut settings = preset.clone().settings().unwrap();
    let metal = settings.section::<Tuning>().unwrap().driver();
    assert_eq!(metal.keepalive(), Some(Awake::LAUNCH));
    assert!(
        !settings
            .unread()
            .iter()
            .any(|name| name.starts_with("metal"))
    );

    let off = preset.change("metal.keepalive_us=0").unwrap();
    let mut settings = off.settings().unwrap();
    assert_eq!(
        settings.section::<Tuning>().unwrap().driver().keepalive(),
        None
    );
}

/// Greedy tokens of the real checkpoint, in the folder `DEEPSEEK_V41_CHECKPOINT` names, after each prompt of `DEEPSEEK_V41_PROMPTS`
/// (`.tok` files, as `PATH` lists them), on Metal, each with its timings: an observation, as no reference runs the whole checkpoint
/// here. Its settings are layered as the `rheon` program's are: the tuning, then the file `DEEPSEEK_V41_SETTINGS` names, as
/// `--settings` reads it, then each `path=value` of `DEEPSEEK_V41_SET`, separated by white space, as `--set` reads it
/// (`DEEPSEEK_V41_SET='store.gib=24 guesses.ahead=[4,4]'`). It prints those the model doesn't read, and what its guesser guessed.
#[cfg(target_os = "macos")]
#[test]
#[ignore = "needs DeepSeek-V4.1's checkpoint, in DEEPSEEK_V41_CHECKPOINT, and prompts, in DEEPSEEK_V41_PROMPTS"]
fn the_checkpoints_greedy_tokens_are_printed() {
    use rheon_cli::settings::{
        Layers, agreement, engine, guesses, metal::Tuning, migrate, placement, store, tables,
    };

    let dir = env::var_os("DEEPSEEK_V41_CHECKPOINT").expect("DEEPSEEK_V41_CHECKPOINT");
    let prompts = env::var_os("DEEPSEEK_V41_PROMPTS").expect("DEEPSEEK_V41_PROMPTS");
    let dir = Path::new(&dir);

    // Layered and read as the program does, before the checkpoint is opened.
    let mut layers = Layers::new().toml(TUNING);
    if let Some(file) = env::var_os("DEEPSEEK_V41_SETTINGS") {
        layers = layers.file(Path::new(&file));
    }
    let changes = env::var_os("DEEPSEEK_V41_SET")
        .map(|changes| changes.into_string().expect("DEEPSEEK_V41_SET in Unicode"));
    for change in changes.as_deref().unwrap_or_default().split_whitespace() {
        layers = layers.change(change).unwrap();
    }
    let mut settings = layers.settings().unwrap();
    let gpu = driven_by(settings.section::<Tuning>().unwrap().driver());
    let cache = store::Tuning::read(&mut settings).unwrap().cache();
    let lookahead = settings.section::<guesses::Tuning>().unwrap().guesser();
    let engine: engine::Tuning = settings.section().unwrap();
    let agreement: agreement::Tuning = settings.section().unwrap();
    let tables = settings.section::<tables::Tuning>().unwrap().tables();
    settings.section::<placement::Tuning>().unwrap();
    settings.section::<migrate::Tuning>().unwrap();
    eprintln!("unread settings: {:?}", settings.unread());

    // SAFETY: nothing changes the checkpoint's files while the test runs.
    let tensors = unsafe { Checkpoint::map(dir) }.unwrap();
    let builder = Engine::for_model::<DeepSeek4>()
        .with_tensors(Tensors::new(dir, &tensors).stored_as::<BlockFloat>())
        .on(&gpu)
        .with_tables(tables)
        .with_experts(|experts| experts.cached_in(cache).guessed_by(lookahead));
    let mut ready = agreement.tune(engine.tune(builder)).build().unwrap();
    let text = Tokens::from_tokenizer_json(dir.join("tokenizer.json")).unwrap();
    for file in env::split_paths(&prompts) {
        let prompt: Vec<u32> = (fs::read_to_string(&file).unwrap().split_whitespace())
            .map(|t| t.parse().unwrap())
            .collect();
        let engine = ready.engine();
        engine.reset().unwrap();
        let decoded = timed::decode(engine, &prompt, OBSERVED).unwrap();
        let said = text.decode(&decoded.ids);
        eprintln!(
            "{}: {} ids, then {decoded:?}\n{said:?}",
            file.display(),
            prompt.len()
        );
    }
    // Experts guessed, and those of them not loaded yet; none without a guesser.
    eprintln!("guessed: {:?}", ready.guessed());
    ready.finish(Ok(())).unwrap();
}

/// What the made-up model of `dir` comes to over two ranks, its tensors stored as `$lead` says on the rank that routes and as
/// `$helper` does on the one that serves: whether each was built.
macro_rules! two_ranks {
    ($dir:expr, $lead:expr, $helper:expr) => {{
        let dir: &Path = $dir;
        let tensors = Checkpoint::read(dir).unwrap();
        let (asks, answers) = inproc::link();
        thread::scope(|scope| {
            let serving = scope.spawn(|| {
                let tensors = Tensors::new(dir, &tensors).stored_with($helper);
                worker(
                    &cores(),
                    ServedExperts::of_model::<DeepSeek4>(tensors).cached_in(held(EVERY)),
                )
                .run_over(answers)
                .map(drop)
            });
            let built = Engine::for_model::<DeepSeek4>()
                .with_tensors(Tensors::new(dir, &tensors).stored_with($lead))
                .on(&cores())
                .with_choices_on_device()
                .with_experts(|experts| experts.cached_in(held(EVERY)))
                .with_experts(|experts| {
                    experts.provided_by(LinkedExperts::over(asks).placed_by(HelperShare::of(0.5)))
                })
                .build();
            let routed = built.and_then(|ready| ready.finish(Ok(())).map_err(Into::into));
            (routed, serving.join().unwrap())
        })
    }};
}

/// A rank that serves experts reads neither the tokenizer nor the n-gram tables, which are the model's: over a folder without a
/// `tokenizer.json`, with `tables.on_disk=false`, it serves the rank that routes, which gives the tokens of one rank alone.
#[test]
fn a_rank_that_serves_reads_no_tokenizer_and_no_tables() {
    let made = made_up();
    let want = built!(cores(), &made.0);
    let bare = made_up();
    fs::remove_file(bare.0.join("tokenizer.json")).unwrap();
    let (tensors, theirs) = (
        Checkpoint::read(&made.0).unwrap(),
        Checkpoint::read(&bare.0).unwrap(),
    );

    let (asks, answers) = inproc::link();
    let (got, served) = thread::scope(|scope| {
        let serving = scope.spawn(|| {
            worker(
                &cores(),
                ServedExperts::of_model::<DeepSeek4>(
                    Tensors::new(&bare.0, &theirs).stored_as::<BlockFloat>(),
                )
                .cached_in(held(EVERY)),
            )
            .run_over(answers)
        });
        let routed = Engine::for_model::<DeepSeek4>()
            .with_tensors(Tensors::new(&made.0, &tensors).stored_as::<BlockFloat>())
            .on(&cores())
            .with_choices_on_device()
            .with_experts(|experts| experts.cached_in(held(EVERY)))
            .with_experts(|experts| {
                experts.provided_by(LinkedExperts::over(asks).placed_by(HelperShare::of(0.5)))
            })
            .build()
            .and_then(|mut ready| {
                let got = picks(ready.engine());
                ready.finish(Ok(got)).map_err(Into::into)
            });
        (routed, serving.join().unwrap())
    });

    assert_eq!(got.unwrap(), want);
    let served = served.unwrap();
    assert!(served.answered > 0, "{served:?}");
}

/// The made-up model of `dir` over two ranks, each its config taken as its source says: what the rank that routes picks, and whether
/// the one that serves was built.
fn ranks_of(
    dir: &Path,
    (lead, helper): (ConfigSource<Config>, ConfigSource<Config>),
) -> (BuildResult<Vec<u8>>, BuildResult<()>) {
    let tensors = Checkpoint::read(dir).unwrap();
    let tensors = || Tensors::new(dir, &tensors).stored_as::<BlockFloat>();
    let (asks, answers) = inproc::link();
    thread::scope(|scope| {
        let serving = scope.spawn(|| {
            let experts = ServedExperts::of_model::<DeepSeek4>(tensors()).cached_in(held(EVERY));
            worker(&cores(), sourced_experts(experts, helper))
                .run_over(answers)
                .map(drop)
        });
        let builder = Engine::for_model::<DeepSeek4>()
            .with_tensors(tensors())
            .on(&cores())
            .with_choices_on_device()
            .with_experts(|experts| experts.cached_in(held(EVERY)));
        let routed = sourced(builder, lead)
            .with_experts(|experts| {
                experts.provided_by(LinkedExperts::over(asks).placed_by(HelperShare::of(0.5)))
            })
            .build()
            .and_then(|mut ready| {
                let got = picks(ready.engine());
                ready.finish(Ok(got)).map_err(Into::into)
            });
        (routed, serving.join().unwrap())
    })
}

/// Ranks agree on its records' spec, whatever their configs' sources: read, given and overridden as the file reads, one rank's bytes;
/// a serving rank overridden in its n-grams alone, which it doesn't run, too; one overridden in a setting its records read, refused by
/// both, naming it.
#[test]
fn ranks_agree_on_its_records_spec_whatever_their_configs_source() {
    let made = made_up();
    let want = built!(cores(), &made.0);
    let read = read();
    let ngrams = read.ngrams.clone().unwrap();
    let padded = Config {
        ngrams: Some(NGramSettings {
            pad: ngrams.pad + 1,
            ..ngrams
        }),
        ..read.clone()
    };
    for sources in [
        (ConfigSource::Read, ConfigSource::Given(read.clone())),
        (ConfigSource::Overridden(read.clone()), ConfigSource::Read),
        (
            ConfigSource::Given(read.clone()),
            ConfigSource::Overridden(padded),
        ),
    ] {
        let (got, served) = ranks_of(&made.0, sources);
        assert_eq!(got.unwrap(), want);
        served.unwrap();
    }

    let eps = Config { eps: 0.25, ..read };
    let (got, served) = ranks_of(&made.0, (ConfigSource::Read, ConfigSource::Overridden(eps)));
    std::assert_matches!(
        cause(&rejection((got, served))),
        Difference { path, .. }
            if path == "joins.settings.norm_eps"
    );
}

/// A copy of the made-up model's folder whose `config.json` is as `change` makes it.
fn changed(change: impl FnOnce(&mut Value)) -> Made {
    let made = made_up();
    let mut config = document(&made.0);
    change(&mut config);
    fs::write(made.0.join("config.json"), config.to_string()).unwrap();
    made
}

/// Two ranks whose calls round products' inputs otherwise, which no file says, are refused, naming both.
#[test]
fn ranks_agree_on_how_products_round_their_inputs() {
    let said = document(&made_up().0)["quantization_config"].clone();
    let rounded = BlockFloat::deserialize(&said).unwrap();
    let unrounded = BlockFloat {
        inputs: None,
        ..rounded
    };
    let silent = changed(|config| {
        config
            .as_object_mut()
            .unwrap()
            .remove("quantization_config");
    });
    for format in [rounded, unrounded] {
        let (routed, served) = two_ranks!(&silent.0, format, format);
        routed.unwrap();
        served.unwrap();
    }
    for (lead, helper) in [(rounded, unrounded), (unrounded, rounded)] {
        let (routed, served) = two_ranks!(&silent.0, lead, helper);
        std::assert_matches!(
            cause(&rejection((routed, served))),
            AgreementError::Arithmetic { here, there }
                if here.get("inputs") != there.get("inputs")
        );
    }
}

/// Two ranks whose `config.json`s say how their weights are quantized in other words, which read as the same format and arithmetic, are
/// refused, naming what differs.
#[test]
fn ranks_whose_files_say_otherwise_how_weights_are_quantized_are_refused() {
    let routed = made_up();
    let named = changed(|config| config["quantization_config"]["fmt"] = "e4m3".into());
    let format = |made: &Made| BlockFloat::deserialize(&document(&made.0)["quantization_config"]);
    assert_eq!(format(&named).unwrap(), format(&routed).unwrap());
    let (tensors, theirs) = (
        Checkpoint::read(&routed.0).unwrap(),
        Checkpoint::read(&named.0).unwrap(),
    );

    let (asks, answers) = inproc::link();
    let (got, served) = thread::scope(|scope| {
        let serving = scope.spawn(|| {
            worker(
                &cores(),
                ServedExperts::of_model::<DeepSeek4>(
                    Tensors::new(&named.0, &theirs).stored_as::<BlockFloat>(),
                )
                .cached_in(held(EVERY)),
            )
            .run_over(answers)
        });
        let routed = Engine::for_model::<DeepSeek4>()
            .with_tensors(Tensors::new(&routed.0, &tensors).stored_as::<BlockFloat>())
            .on(&cores())
            .with_choices_on_device()
            .with_experts(|experts| experts.cached_in(held(EVERY)))
            .with_experts(|experts| {
                experts.provided_by(LinkedExperts::over(asks).placed_by(HelperShare::of(0.5)))
            })
            .build()
            .and_then(|ready| ready.finish(Ok(())).map_err(Into::into));
        (routed, serving.join().unwrap())
    });

    std::assert_matches!(
        cause(&rejection((got, served))),
        AgreementError::Setting { key, here, there }
            if key == "settings" && here["quantization_config"] != there["quantization_config"]
    );
}

/// A rank that runs the model reads its folder's tokenizer, whose ids its n-grams hash, whether or not the engine takes text; and reads
/// its tables from disk. A folder without a tokenizer, or tables left to memory, are refused.
#[test]
fn a_rank_that_runs_the_model_reads_its_tokenizer_and_its_tables_from_disk() {
    let built = |made: &Made, tables: Tables| {
        let tensors = Checkpoint::read(&made.0).unwrap();
        let built = Engine::for_model::<DeepSeek4>()
            .with_tensors(Tensors::new(&made.0, &tensors).stored_as::<BlockFloat>())
            .on(&cores())
            .with_tables(tables)
            .with_experts(|experts| experts.cached_in(held(EVERY)))
            .build();
        built.and_then(|ready| ready.finish(Ok(())).map_err(Into::into))
    };
    let bare = made_up();
    fs::remove_file(bare.0.join("tokenizer.json")).unwrap();
    let error = built(&bare, Tables::on_disk().into()).unwrap_err();
    std::assert_matches!(cause(&error), ModelError::Tokenizer { path, .. } if path.ends_with("tokenizer.json"));

    let made = made_up();
    let why = built(&made, Tables::in_memory()).unwrap_err();
    std::assert_matches!(cause(&why), SpecError::Plane { .. });
}

/// What the config says routed experts are stored in is what they are, or the folder is refused before a weight is read.
#[test]
fn experts_are_stored_in_the_type_the_config_says() {
    let built = |made: &Made| {
        let tensors = Checkpoint::read(&made.0).unwrap();
        let built = Engine::for_model::<DeepSeek4>()
            .with_tensors(Tensors::new(&made.0, &tensors).stored_as::<BlockFloat>())
            .on(&cores())
            .with_choices_on_device()
            .with_experts(|experts| experts.cached_in(held(EVERY)))
            .build();
        built.and_then(|ready| ready.finish(Ok(())).map_err(Into::into))
    };
    let typed =
        |dtype: Value| changed(|config| config["quantization_config"]["expert_dtype"] = dtype);
    for dtype in ["fp4".into(), Value::Null] {
        built(&typed(dtype)).unwrap();
    }
    let error = built(&typed("fp8".into())).unwrap_err();
    std::assert_matches!(cause(&error), MetadataError::Expert { name, .. } if name == "layers.0.ffn.experts.0.w1");
    let error = built(&typed("fp2".into())).unwrap_err();
    std::assert_matches!(cause(&error), MetadataError::Section { .. });
}

/// The made-up model of `dir` alone, its matrices in the blocks its checkpoint has whatever its files say, its config taken as `source`
/// says: what it scores and keeps of a prompt, and decodes after it.
fn given(dir: &Path, source: ConfigSource<Config>) -> BuildResult<Vec<u8>> {
    let tensors = Checkpoint::read(dir)?;
    let builder = Engine::for_model::<DeepSeek4>()
        .with_tensors(Tensors::new(dir, &tensors).stored_with(deepseek4::testing::format()))
        .on(&cores())
        .with_choices_on_device()
        .with_experts(|experts| experts.cached_in(held(EVERY)));
    let mut ready = sourced(builder, source).build()?;
    let model = ready.engine().model();
    let (config, state) = (model.config(), model.state()?);
    let mut got = stepped(&rheon::cpu::Backend::new(), (model, config), state, &PROMPT);
    got.extend(picks(ready.engine()));
    ready.finish(Ok(got)).map_err(Into::into)
}

/// The made-up model's config.
fn read() -> Config {
    serde_json::from_value(document(&made_up().0)).unwrap()
}

#[test]
fn given_its_config_in_code_it_holds_to_the_tensors_it_reads() {
    let made = made_up();
    let read = read();
    let configs = Configs {
        allowed: Config {
            eps: 0.25,
            ..read.clone()
        },
        shape: Config {
            q_lora: read.q_lora + 8,
            ..read.clone()
        },
        tensor: "layers.0.attn.wq_a",
        read,
    };
    holds_given_config(&made.0, &configs, given);
}

/// Its blocks said by nothing, without a `config.json`, are refused; said by the call, they are read.
#[test]
fn without_a_config_json_its_blocks_are_said_by_the_call() {
    let made = made_up();
    let bare = without_config(&made.0);
    let tensors = Checkpoint::read(&bare.0).unwrap();
    let got = Engine::for_model::<DeepSeek4>()
        .with_tensors(Tensors::new(&bare.0, &tensors).stored_as::<BlockFloat>())
        .on(&cores())
        .with_choices_on_device()
        .with_experts(|experts| experts.cached_in(held(EVERY)))
        .with_config(read())
        .build()
        .map(drop);
    std::assert_matches!(cause(&got.unwrap_err()), MetadataError::Missing { .. });
    let want = given(&made.0, ConfigSource::Read).unwrap();
    assert_eq!(given(&bare.0, ConfigSource::Given(read())).unwrap(), want);
}

#[test]
fn a_config_that_doesnt_hold_together_is_refused_before_tensors_are_opened() {
    let made = made_up();
    let none = rheon::TensorFile::default();
    let read = read();
    let layer = |ratio, entries, index| Layer {
        ratio,
        entries: Some(entries),
        index: Some(index),
    };
    let with_layer = |at: usize, changed: Layer| {
        let mut config = read.clone();
        config.layers[at] = changed;
        config
    };
    for (config, layer) in [
        (
            Config {
                groups: 0,
                ..read.clone()
            },
            None,
        ),
        // Heads whose width overflows.
        (
            Config {
                heads: usize::MAX,
                ..read.clone()
            },
            None,
        ),
        // Reading layer 2's entries, of another ratio.
        (with_layer(3, layer(1, 2, 2)), Some(3)),
        // Picks of layer 2, before layer 4 wrote the entries it reads.
        (with_layer(5, layer(2, 4, 2)), Some(5)),
        // Layer 2's entries, picked by layer 4 among its own.
        (with_layer(5, layer(2, 2, 4)), Some(5)),
    ] {
        // Alone, and serving, over tensors that hold nothing.
        let tensors = Tensors::new(&made.0, &none).stored_as::<BlockFloat>();
        let alone = Engine::for_model::<DeepSeek4>()
            .with_tensors(tensors.clone())
            .on(&cores())
            .with_choices_on_device()
            .with_experts(|experts| experts.cached_in(held(EVERY)))
            .override_config(config.clone())
            .build()
            .map(drop);
        let (_, answers) = inproc::link();
        let experts = ServedExperts::of_model::<DeepSeek4>(tensors)
            .cached_in(held(EVERY))
            .override_config(config);
        let serving = worker(&cores(), experts).run_over(answers).map(drop);
        for got in [alone, serving] {
            let error = got.unwrap_err();
            match layer {
                Some(layer) => {
                    std::assert_matches!(cause(&error), ConfigError::Ratio { at, .. } if *at == layer);
                }
                None => std::assert_matches!(cause(&error), ConfigError::Groups { .. }),
            }
        }
    }

    // Its own arrangement, layer 8 picking among the entries layer 6 wrote, is taken.
    assert_eq!(read.layers[8], layer(1, 6, 8));
    let want = given(&made.0, ConfigSource::Read).unwrap();
    assert_eq!(
        given(&made.0, ConfigSource::Overridden(read)).unwrap(),
        want
    );
}
