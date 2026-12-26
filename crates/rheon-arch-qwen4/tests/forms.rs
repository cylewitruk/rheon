//! Qwen4 read in other forms and under other names than its authors', on the CPU: unquantized it says the bytes that affine does with
//! nothing quantized; its tensors where MLX's converters or a model of text alone put them, its experts stacked as either stacks them,
//! change none; quantized experts in a folder of their own say what their values say plain, as do their copies, read by themselves, and
//! as they do for a rank that has none; experts read from the tensors given say what their files do.

#![cfg(unix)]

use rheon::{
    builder::{LinkedExperts, ServedExperts, parts::AgreementError},
    experts_ssd::contiguous::CopyError,
    quant_mlx::MetadataError,
    records::RecordError,
    testing::{cores, rejection, worker},
};
use rheon_testing::cause;
use std::{assert_matches, error::Error as _, fs, path::Path, sync::Arc, thread};

use rheon::{
    DType, Dense, Engine, Error, FromFiles, TensorDesc, TensorFile, TensorSource as _,
    builder::{
        BuildResult,
        store::{Faded, Given, OnDemand},
        tensors::{FormatError, VisitForm, find_form},
    },
    family::{
        Family as _, Migrate as _, Model as _, Release, Size, Sizes, Specced as _, Tensors,
        cataloged,
    },
    quant_mlx::{Affine, AffineParams},
    safetensors::{Checkpoint, Safetensors},
    settings::{Layers, Settings},
    testing::{
        forms::{Said, apart, copies, folder, in_groups, renamed, said, save, stacked},
        picks,
    },
    transport::inproc,
};
use rheon_arch_qwen4::{
    Config,
    family::{
        DENSE, Guessing, MigrateSettings, ModelSettings, Options, Qwen4, Qwen4Family, Qwen4Moe,
        TUNING,
    },
    testing::folder_of,
};
use rheon_testing::{folder::Folder, values};
use serde_json::{Value, json};

/// The prompt every run reads.
const PROMPT: [u32; 10] = [1, 7, 3, 2, 8, 4, 6, 1, 3, 5];
/// Tokens decoded after it, at most.
const NEW: usize = 12;
/// The most a log probability may differ between forms that hold the same values, with activations in `bf16`: chosen before any was
/// run, as four steps of `bf16` at a logit between 8 and 16.
const LIMIT: f32 = 0.25;

/// The tuning, with room for every expert.
fn settings() -> Settings {
    let layers = Layers::new().toml(TUNING).change("store.gib=1");
    let layers = layers.unwrap().change("store.slots=40").unwrap();
    layers.settings().unwrap()
}

/// The made-up model of `kind`, its tensors and its `config.json`.
fn made(kind: &str) -> (TensorFile, String) {
    let made = folder_of(kind, |name| {
        name.starts_with("logits") || name.starts_with("mtp.logits")
    });
    let file = Safetensors::read(&made.0.join("model.safetensors")).unwrap();
    let config = fs::read_to_string(made.0.join("config.json")).unwrap();
    (file.to_file().unwrap(), config)
}

/// An engine of the model `$model` in `$dir`, stored as `$form`, its experts read from `$experts` if given.
macro_rules! run {
    ($model:ty, $form:ty, $dir:expr, $experts:expr, $settings:expr, |$engine:ident| $with:expr) => {{
        let (dir, experts): (&Path, Option<&Path>) = ($dir, $experts);
        let tensors = Checkpoint::read(dir).unwrap();
        let apart = experts.map(|dir| Checkpoint::read(dir).unwrap());
        let opened = Tensors {
            experts: experts.zip(apart.as_ref()),
            ..Tensors::new(dir, &tensors).stored_as::<$form>()
        };
        let built = Engine::for_model::<$model>()
            .with_tensors(opened)
            .on(&cores())
            .with_settings($settings)
            .build();
        built.and_then(|mut ready| {
            let $engine = ready.engine();
            let got = $with;
            ready.finish(Ok(got)).map_err(Into::into)
        })
    }};
}

/// What the model with experts in `$dir`, stored as `$form`, of their own folder `$experts` if given, says with its experts read from the
/// tensors it is given, which it holds in an `Arc`, and not from their files.
macro_rules! given {
    ($form:ty, $dir:expr, $experts:expr) => {{
        let (dir, experts): (&Path, Option<&Path>) = ($dir, $experts);
        let tensors = Arc::new(Checkpoint::read(dir).unwrap());
        let apart = experts.map(|dir| Arc::new(Checkpoint::read(dir).unwrap()));
        let opened = Tensors {
            experts: experts.zip(apart.as_ref()),
            ..Tensors::new(dir, &tensors).stored_as::<$form>()
        };
        let mut ready = Engine::for_model::<Qwen4Moe>()
            .with_tensors(opened)
            .on(&cores())
            .with_experts(|experts| experts.cached_in(OnDemand::keeping(Faded).reading(Given)))
            .with_settings(settings())
            .build()
            .unwrap();
        let got = said(ready.engine(), &PROMPT, NEW);
        ready.finish(Ok(got)).unwrap()
    }};
}

/// What the model with experts in `$dir` picks, as bytes.
macro_rules! bytes {
    ($form:ty, $dir:expr) => {
        run!(Qwen4Moe, $form, $dir, None, settings(), |engine| picks(
            engine, &PROMPT, NEW
        ))
        .unwrap()
    };
}

/// What the program relies on: unquantized, the model with experts and the one without say the bytes that affine does.
#[test]
fn unquantized_it_is_the_affine_one_that_quantizes_nothing() {
    let (file, config) = made("moe");
    let moe = folder("qwen4-moe", &config, &file);
    let want = bytes!(Affine, &moe.0);
    assert!(want.len() > 4 * 40, "{} bytes", want.len());
    assert_eq!(bytes!(Dense, &moe.0), want);
    let (file, config) = made("dense");
    let dense = folder("qwen4-dense", &config, &file);
    let preset = || Layers::new().toml(DENSE).settings().unwrap();
    let want = run!(Qwen4, Affine, &dense.0, None, preset(), |engine| picks(
        engine, &PROMPT, NEW
    ));
    let got = run!(Qwen4, Dense, &dense.0, None, preset(), |engine| picks(
        engine, &PROMPT, NEW
    ));
    assert_eq!(got.unwrap(), want.unwrap());
}

/// The experts of `file` stacked as Qwen4's authors stack them: each gate's rows, then its up's, in one tensor, and the downs.
fn fused(file: &TensorFile) -> TensorFile {
    let mut file = stacked(file);
    let layers: Vec<String> = (file.tensors.keys())
        .filter_map(|name| {
            Some(
                name.strip_suffix(".switch_mlp.gate_proj.weight")?
                    .to_owned(),
            )
        })
        .collect();
    for layer in layers {
        let mut take = |part: &str| {
            let name = format!("{layer}.switch_mlp.{part}_proj.weight");
            file.tensors.remove(&name).unwrap()
        };
        let ((mut desc, gate), (_, up), (down_desc, down)) =
            (take("gate"), take("up"), take("down"));
        let one = gate.len() / desc.shape[0];
        let both = gate.chunks(one).zip(up.chunks(one));
        let both = both.flat_map(|(gate, up)| [gate, up].concat()).collect();
        desc.shape[1] *= 2;
        file.insert(format!("{layer}.experts.gate_up_proj"), desc, both)
            .unwrap();
        file.insert(format!("{layer}.experts.down_proj"), down_desc, down)
            .unwrap();
    }
    file
}

#[test]
fn wherever_its_tensors_are_and_however_stacked_it_is_the_same_model() {
    let (file, config) = made("moe");
    let want = bytes!(Dense, &folder("qwen4-own", &config, &file).0);
    for (prefix, head) in [
        ("model.", "lm_head"),
        ("model.language_model.", "lm_head"),
        ("language_model.model.", "language_model.lm_head"),
    ] {
        let moved = renamed(&file, |name| match name.strip_prefix("model.") {
            Some(rest) => format!("{prefix}{rest}"),
            None => name.replace("lm_head", head),
        });
        for file in [&moved, &stacked(&moved), &fused(&moved)] {
            let got = bytes!(Dense, &folder("qwen4-moved", &config, file).0);
            assert_eq!(got, want, "{prefix}");
        }
    }
    // In none of them, it is no Qwen4's.
    let lost = renamed(&file, |name| name.replace("model.", "lost."));
    let lost = folder("qwen4-lost", &config, &lost);
    let got = run!(Qwen4Moe, Dense, &lost.0, None, settings(), |_engine| ());
    assert_matches!(
        cause(&got.unwrap_err()),
        FormatError::Embedding { model: "qwen4", .. }
    );
}

/// A model whose experts' matrices all have rows of whole groups of 32: its tensors, and its `config.json`.
fn wide() -> (TensorFile, String) {
    let (mut file, config) = made("moe");
    let mut config: Value = serde_json::from_str(&config).unwrap();
    config["text_config"]["moe_intermediate_size"] = 32.into();
    for (at, (name, (desc, bytes))) in file.tensors.iter_mut().enumerate() {
        if name.contains(".experts.") {
            desc.shape = vec![32, 32];
            *bytes = values::bytes(desc.dtype, &values::around(32 * 32, at, 0.5));
        }
    }
    (file, config.to_string())
}

/// A model and two folders of its experts alone: quantized, stacked as MLX stacks them and where its converter puts them; and the same
/// values plain, each expert's on their own. The model's own folder holds other experts' values.
struct Apart {
    model: Folder,
    quantized: Folder,
    plain: Folder,
}

impl Apart {
    fn new() -> Self {
        let (file, config) = wide();
        let params = AffineParams::new(4, 32).unwrap();
        let expert = |name: &str| name.contains(".mlp.experts.");
        let [mut quantized, mut plain] = copies(&file, params, DType::BF16, expert);
        for file in [&mut quantized, &mut plain] {
            file.tensors.retain(|name, _| expert(name));
        }
        let quantized = renamed(&stacked(&quantized), |name| {
            match name.strip_prefix("model.") {
                Some(rest) => format!("language_model.model.{rest}"),
                None => name.into(),
            }
        });
        let alone = |tag: &str, file: &TensorFile| {
            let folder = Folder::new(tag);
            save(&folder.0, file);
            folder
        };
        Self {
            model: folder("qwen4-wide", &config, &file),
            quantized: alone("qwen4-experts", &quantized),
            plain: alone("qwen4-experts-plain", &plain),
        }
    }

    /// What the model says with its experts of `dir`, in affine.
    fn affine(&self, dir: &Path) -> BuildResult<Said> {
        run!(
            Qwen4Moe,
            Affine,
            &self.model.0,
            Some(dir),
            settings(),
            |engine| said(engine, &PROMPT, NEW)
        )
    }
}

#[test]
fn quantized_experts_of_their_own_folder_say_what_their_values_say_plain() {
    let made = Apart::new();
    let got = made.affine(&made.quantized.0).unwrap();
    let want = run!(
        Qwen4Moe,
        Dense,
        &made.model.0,
        Some(&made.plain.0),
        settings(),
        |engine| said(engine, &PROMPT, NEW)
    );
    let far = apart(&got, &want.unwrap());
    eprintln!("qwen4's experts in affine: {far:e} of {LIMIT:e}");
    assert!(far <= LIMIT, "{far}");
    // They are read from there, not from the model's folder, which has others.
    let own = run!(Qwen4Moe, Dense, &made.model.0, None, settings(), |engine| {
        said(engine, &PROMPT, NEW)
    });
    assert_ne!(own.unwrap(), got);
}

/// The whole model quantized, but what is no product's matrix.
#[test]
fn quantized_whole_it_says_what_its_values_say_plain() {
    let (file, config) = wide();
    let params = AffineParams::new(8, 32).unwrap();
    let [quantized, plain] = copies(&file, params, DType::BF16, |name| {
        in_groups(&file, name)
            && !name.contains("hyper_connection")
            && !name.contains(".ple_embedding.")
    });
    for part in [
        "model.embed_tokens",
        "model.layers.0.mlp.gate",
        "model.layers.0.linear_attn.in_proj_z",
    ] {
        assert!(
            quantized.tensors.contains_key(&format!("{part}.scales")),
            "{part}"
        );
    }
    let says = |form: &str, file: &TensorFile| folder(form, &config, file);
    let (quantized, plain) = (
        says("qwen4-whole", &quantized),
        says("qwen4-values", &plain),
    );
    let got = run!(Qwen4Moe, Affine, &quantized.0, None, settings(), |engine| {
        said(engine, &PROMPT, NEW)
    });
    let want = run!(Qwen4Moe, Dense, &plain.0, None, settings(), |engine| said(
        engine, &PROMPT, NEW
    ));
    let far = apart(&got.unwrap(), &want.unwrap());
    eprintln!("qwen4 whole in affine: {far:e} of {LIMIT:e}");
    assert!(far <= LIMIT, "{far}");
}

/// A copy of experts alone, paletted or not, says how they are quantized in its own metadata, and is read by itself.
#[test]
fn a_copy_of_experts_alone_is_read_by_itself() {
    let made = Apart::new();
    let want = made.affine(&made.quantized.0).unwrap();
    let (model, experts) = (
        Checkpoint::read(&made.model.0).unwrap(),
        Checkpoint::read(&made.quantized.0).unwrap(),
    );
    let tensors = Tensors::new(&made.model.0, &model)
        .experts_from(&made.quantized.0, &experts)
        .stored_as::<Affine>();
    let beside = Folder::new("qwen4-copies");
    for encoding in [None, Some("paletted")] {
        let copy = beside.0.join(encoding.unwrap_or("kept"));
        let settings = MigrateSettings {
            encoding: encoding.map(Into::into),
            ..MigrateSettings::default()
        };
        let options = Options::default();
        <Qwen4Moe>::migrate(&tensors, &options, &settings, &copy, None).unwrap();
        <Qwen4Moe>::verify(&tensors, &options, &settings, &copy).unwrap();
        let written = Checkpoint::read(&copy).unwrap();
        let palettes = written.names().any(|name| name.ends_with(".palette"));
        assert_eq!(palettes, encoding.is_some());
        assert_eq!(made.affine(&copy).unwrap(), want, "{encoding:?}");
    }
    // Without its metadata, a paletted one doesn't tell its group size: the matrix is named.
    let bare = Folder::new("qwen4-bare");
    let copy = Checkpoint::read(&beside.0.join("paletted")).unwrap();
    let mut file = TensorFile::default();
    for name in copy.names() {
        let view = copy.get(name).unwrap();
        file.insert(name.into(), view.desc().clone(), view.bytes().to_vec())
            .unwrap();
    }
    save(&bare.0, &file);
    assert_matches!(
        cause(&made.affine(&bare.0).unwrap_err()),
        MetadataError::Palette { name }
            if name.ends_with("_proj")
    );
}

/// An escaped copy of unquantized experts alone, read by itself in either form.
#[test]
fn an_escaped_copy_of_experts_alone_is_read_by_itself() {
    let (mut file, config) = made("moe");
    let mut config: Value = serde_json::from_str(&config).unwrap();
    // Rows an escaped matrix may have: whole blocks of 128.
    config["text_config"]["moe_intermediate_size"] = 128.into();
    for (at, (name, (desc, bytes))) in file.tensors.iter_mut().enumerate() {
        if name.contains(".experts.") {
            desc.shape = if name.contains("down") {
                vec![32, 128]
            } else {
                vec![128, 32]
            };
            *bytes = values::bytes(desc.dtype, &values::around(32 * 128, at, 0.5));
        }
    }
    let whole = folder("qwen4-escaped", &config.to_string(), &file);
    let want = bytes!(Dense, &whole.0);
    let read = Checkpoint::read(&whole.0).unwrap();
    let beside = Folder::new("qwen4-escaped-copy");
    let copy = beside.0.join("copy");
    let settings_of = MigrateSettings {
        encoding: Some("escaped".into()),
        ..MigrateSettings::default()
    };
    let tensors = Tensors::new(&whole.0, &read).stored_as::<Dense>();
    <Qwen4Moe>::migrate(&tensors, &Options::default(), &settings_of, &copy, None).unwrap();
    let written = Checkpoint::read(&copy).unwrap();
    assert!(written.names().any(|name| name.ends_with(".fractions")));
    let dense = run!(
        Qwen4Moe,
        Dense,
        &whole.0,
        Some(&copy),
        settings(),
        |engine| picks(engine, &PROMPT, NEW)
    );
    let affine = run!(
        Qwen4Moe,
        Affine,
        &whole.0,
        Some(&copy),
        settings(),
        |engine| picks(engine, &PROMPT, NEW)
    );
    assert_eq!([dense.unwrap(), affine.unwrap()], [want.clone(), want]);
}

#[test]
fn experts_read_from_the_tensors_given_say_what_their_files_say() {
    // Each on their own, stacked as MLX stacks them, and as the authors do, a gate's rows and its up's in one tensor.
    let (file, config) = made("moe");
    for (tag, file) in [
        ("qwen4-given", file.clone()),
        ("qwen4-given-stacked", stacked(&file)),
        ("qwen4-given-fused", fused(&file)),
    ] {
        let dir = folder(tag, &config, &file);
        let want = run!(Qwen4Moe, Dense, &dir.0, None, settings(), |engine| said(
            engine, &PROMPT, NEW
        ));
        assert_eq!(given!(Dense, &dir.0, None), want.unwrap(), "{tag}");
    }
    // Quantized, stacked and moved, in a folder of their own, while the model's folder holds other values.
    let made = Apart::new();
    let want = made.affine(&made.quantized.0).unwrap();
    assert_eq!(given!(Affine, &made.model.0, Some(&made.quantized.0)), want);
}

/// Two ranks in one process, the routing one reading its experts from `lead` and the serving one from `helper`.
fn two_ranks(model: &Path, lead: &Path, helper: &Path) -> (BuildResult<Said>, BuildResult<()>) {
    let (asks, answers) = inproc::link();
    let read = |dir: &Path| Checkpoint::read(dir).unwrap();
    let (tensors, lead_experts, helper_experts) = (read(model), read(lead), read(helper));
    let of = |dir, experts| {
        let tensors = Tensors::new(model, &tensors).experts_from(dir, experts);
        tensors.stored_as::<Affine>()
    };
    thread::scope(|scope| {
        let serving = scope.spawn(|| {
            let experts = ServedExperts::of_model::<Qwen4Moe>(of(helper, &helper_experts));
            worker(&cores(), experts)
                .with_settings(settings())
                .run_over(answers)
                .map(drop)
        });
        let routing = Engine::for_model::<Qwen4Moe>()
            .with_tensors(of(lead, &lead_experts))
            .on(&cores())
            .with_settings(settings())
            .with_experts(|experts| experts.provided_by(LinkedExperts::over(asks)))
            .build()
            .and_then(|mut ready| {
                let got = said(ready.engine(), &PROMPT, NEW);
                ready.finish(Ok(got)).map_err(Into::into)
            });
        (routing, serving.join().unwrap())
    })
}

#[test]
fn a_rank_alone_in_having_quantized_experts_runs_them_for_the_other() {
    let made = Apart::new();
    let want = made.affine(&made.quantized.0).unwrap();
    let none = Folder::new("qwen4-none");
    save(&none.0, &TensorFile::default());
    let (got, served) = two_ranks(&made.model.0, &none.0, &made.quantized.0);
    assert_eq!(got.unwrap(), want);
    served.unwrap();
    // Two that have unlike ones are refused, before descriptions are taken.
    let (got, served) = two_ranks(&made.model.0, &made.plain.0, &made.quantized.0);
    assert_matches!(cause(&rejection((got, served))), AgreementError::Expert { key, .. } if key.layer == 0);
}

/// The name of the format it visits.
struct Name;

impl<Q: FromFiles> VisitForm<Q> for Name {
    type Output = &'static str;

    fn visit(self) -> &'static str {
        Q::NAME
    }
}

#[test]
fn the_folder_its_experts_are_read_from_tells_its_form() {
    let made = Apart::new();
    let model = Checkpoint::read(&made.model.0).unwrap();
    let find = |experts: Option<&Path>, named: Option<&str>| {
        let apart = experts.map(|dir| Checkpoint::read(dir).unwrap());
        let tensors = Tensors {
            experts: experts.zip(apart.as_ref()),
            ..Tensors::new(&made.model.0, &model)
        };
        let (config, _) = tensors.config::<Qwen4Moe>().unwrap();
        find_form::<Qwen4Moe, (Dense, Affine), _, _>(
            &tensors,
            (&config, &Options::default()),
            named,
            Name,
        )
    };
    assert_eq!(find(None, None).unwrap(), "dense");
    assert_eq!(find(Some(&made.plain.0), None).unwrap(), "dense");
    assert_eq!(find(Some(&made.quantized.0), None).unwrap(), "affine");
    // One that holds none doesn't tell, and what says it is named.
    let none = Folder::new("qwen4-none");
    save(&none.0, &TensorFile::default());
    let failure = find(Some(&none.0), None).unwrap_err();
    assert_matches!(&failure,Error::Request(cause) if matches!(cause.source().and_then(|e|e.downcast_ref()),Some(FormatError::NoExpert{..})));
    let why = failure.to_string();
    for part in ["holds no routed expert", "--stored-as", "dense, affine"] {
        assert!(why.contains(part), "{why}");
    }
    assert_eq!(find(Some(&none.0), Some("affine")).unwrap(), "affine");
}

/// The n-gram tables are read as tables, in no form of the matrices': whatever is quantized, they are left out.
#[test]
fn tables_are_no_matrices_of_its_form() {
    let (mut file, config) = made("moe");
    let table = (file.tensors.keys())
        .find(|name| name.contains(".ple_embedding."))
        .cloned()
        .expect("a table");
    let matrix = table.strip_suffix(".weight").unwrap();
    let scales = file.tensors[&table].clone();
    file.insert(format!("{matrix}.scales"), scales.0, scales.1)
        .unwrap();
    let odd = folder("qwen4-tables", &config, &file);
    let read = Checkpoint::read(&odd.0).unwrap();
    let tensors = Tensors::new(&odd.0, &read);
    let (config, _) = tensors.config::<Qwen4Moe>().unwrap();
    let found = find_form::<Qwen4Moe, (Affine,), _, _>(
        &tensors,
        (&config, &Options::default()),
        None,
        Name,
    );
    assert_eq!(found.unwrap(), "affine");
}

/// The vision tower of its authors' folders, and layers that guess beyond the one it runs, in another form than the text model
/// neither tell its form nor are refused, with experts or without.
#[test]
fn what_the_text_model_never_loads_tells_nothing_of_its_form() {
    let mut more = TensorFile::default();
    for name in [
        "model.visual.blocks.0.attn.proj",
        "visual.merger.linear_fc1",
        "mtp.layers.1.mlp.experts.0.gate_proj",
    ] {
        let desc = TensorDesc::new(DType::F32, [2, 32]);
        let bytes = values::bytes(DType::F32, &values::around(64, 1, 0.5));
        more.insert(format!("{name}.weight"), desc, bytes).unwrap();
    }
    let four = AffineParams::new(4, 32).unwrap();
    let [more, _] = copies(&more, four, DType::BF16, |_| true);
    let seeing = |kind: &str| {
        let (mut file, config) = made(kind);
        let alone = folder("qwen4-text", &config, &file);
        file.tensors.extend(more.tensors.clone());
        (alone, folder("qwen4-seeing", &config, &file))
    };
    let (alone, whole) = seeing("moe");
    let tensors = Checkpoint::read(&whole.0).unwrap();
    let opened = Tensors::new(&whole.0, &tensors);
    let (config, _) = opened.config::<Qwen4Moe>().unwrap();
    let found = find_form::<Qwen4Moe, (Dense, Affine), _, _>(
        &opened,
        (&config, &Options::default()),
        None,
        Name,
    );
    assert_eq!(found.unwrap(), "dense");
    assert_eq!(bytes!(Dense, &whole.0), bytes!(Dense, &alone.0));
    let (alone, whole) = seeing("dense");
    let tensors = Checkpoint::read(&whole.0).unwrap();
    let opened = Tensors::new(&whole.0, &tensors);
    let (config, _) = opened.config::<Qwen4>().unwrap();
    let found = find_form::<Qwen4, (Dense, Affine), _, _>(
        &opened,
        (&config, &Options::default()),
        None,
        Name,
    );
    assert_eq!(found.unwrap(), "dense");
    let preset = || Layers::new().toml(DENSE).settings().unwrap();
    let [want, got] = [&alone, &whole].map(|dir| {
        let said = run!(Qwen4, Dense, &dir.0, None, preset(), |engine| picks(
            engine, &PROMPT, NEW
        ));
        said.unwrap()
    });
    assert_eq!(got, want);
}

/// What the model says over two ranks, the routing one of the folder `$lead` and the serving one of `$helper`, both stored as `$form`.
macro_rules! two_folders {
    ($form:ty, $lead:expr, $helper:expr) => {{
        let (lead, helper): (&Path, &Path) = ($lead, $helper);
        let [lead_tensors, helper_tensors] =
            [lead, helper].map(|dir| Checkpoint::read(dir).unwrap());
        let (asks, answers) = inproc::link();
        thread::scope(|scope| {
            let serving = scope.spawn(|| {
                worker(
                    &cores(),
                    ServedExperts::of_model::<Qwen4Moe>(
                        Tensors::new(helper, &helper_tensors).stored_as::<$form>(),
                    ),
                )
                .with_settings(settings())
                .run_over(answers)
            });
            let built = Engine::for_model::<Qwen4Moe>()
                .with_tensors(Tensors::new(lead, &lead_tensors).stored_as::<$form>())
                .on(&cores())
                .with_settings(settings())
                .with_experts(|experts| experts.provided_by(LinkedExperts::over(asks)))
                .build();
            let got = built.and_then(|mut ready| {
                let got = said(ready.engine(), &PROMPT, NEW);
                ready.finish(Ok(got)).map_err(Into::into)
            });
            (got, serving.join().unwrap())
        })
    }};
}

/// Two ranks of which each keeps the model under names of its own, one stacking its experts: what each describes is taken by the
/// other, whichever routes; so are numbers that only a matrix's own entry says, by the names of each rank's own config.
#[test]
fn ranks_that_name_the_model_otherwise_take_each_others_experts() {
    let (file, config) = wide();
    let config: Value = serde_json::from_str(&config).unwrap();
    let expert = |name: &str| name.contains(".mlp.experts.");
    let one = |name: &str| name.starts_with("model.layers.0.mlp.experts.");
    let [four, eight] = [4, 8].map(|bits| AffineParams::new(bits, 32).unwrap());
    let [quantized, _] = copies(&file, four, DType::BF16, |name| expert(name) && !one(name));
    let [quantized, _] = copies(&quantized, eight, DType::BF16, one);
    let experts = config["text_config"]["num_experts"].as_u64().unwrap();
    for affine in [false, true] {
        let file = if affine { &quantized } else { &file };
        let moved = renamed(file, |name| match name.strip_prefix("model.") {
            Some(rest) => format!("language_model.model.{rest}"),
            None => name.replace("lm_head", "language_model.lm_head"),
        });
        let stack = stacked(&moved);
        // As their authors stack them, unquantized alone.
        let files = if affine {
            vec![file.clone(), stack]
        } else {
            vec![file.clone(), stack, fused(file)]
        };
        let configs = files.iter().enumerate().map(|(at, _)| {
            let mut config = config.clone();
            if !affine {
                return config.to_string();
            }
            config["quantization"] = json!({"bits": 4, "group_size": 32});
            for part in ["gate", "up", "down"] {
                let names = if at == 1 {
                    vec![format!(
                        "language_model.model.layers.0.mlp.switch_mlp.{part}_proj"
                    )]
                } else {
                    let name = |e| format!("model.layers.0.mlp.experts.{e}.{part}_proj");
                    (0..experts).map(name).collect()
                };
                for name in names {
                    config["quantization"][name] = json!({"bits": 8, "group_size": 32});
                }
            }
            config.to_string()
        });
        let configs: Vec<String> = configs.collect();
        let wholes: Vec<(Folder, Said)> = (files.iter().zip(&configs))
            .map(|(file, config)| {
                let whole = folder("qwen4-named", config, file);
                let says = if affine {
                    run!(Qwen4Moe, Affine, &whole.0, None, settings(), |engine| said(
                        engine, &PROMPT, NEW
                    ))
                } else {
                    run!(Qwen4Moe, Dense, &whole.0, None, settings(), |engine| said(
                        engine, &PROMPT, NEW
                    ))
                };
                (whole, says.unwrap())
            })
            .collect();
        // Each other way to name it, for either rank.
        for (lead, helper) in [(0, 1), (1, 0), (1, 2), (2, 1)] {
            if helper.max(lead) >= files.len() {
                continue;
            }
            // The rank that routes has one layer's experts, or none, which doesn't tell how its folder would stack them.
            for has in [true, false] {
                let mut lacking = files[lead].clone();
                lacking.tensors.retain(|name, _| {
                    let held = name.contains(".mlp.experts.") || name.contains(".mlp.switch_mlp.");
                    !held || (has && name.contains("layers.1."))
                });
                let lacking = folder("qwen4-lead", &configs[lead], &lacking);
                let (whole, want) = &wholes[helper];
                let (got, served) = if affine {
                    two_folders!(Affine, &lacking.0, &whole.0)
                } else {
                    two_folders!(Dense, &lacking.0, &whole.0)
                };
                let case = format!("affine {affine}, {lead} routes, {helper} serves, {has}");
                assert_eq!(&got.expect(&case), want, "{case}");
                assert!(served.unwrap().answered > 0, "{case}");
            }
        }
    }
}

/// Experts quantized otherwise in one layer than in the others: a copy of them alone, whatever is in it, says each one's numbers.
#[test]
fn a_copy_of_experts_of_mixed_numbers_alone_is_read_by_itself() {
    let (file, config) = wide();
    let expert = |name: &str| name.contains(".mlp.experts.");
    let one = |name: &str| name.starts_with("model.layers.0.mlp.experts.");
    let [four, eight] = [4, 8].map(|bits| AffineParams::new(bits, 32).unwrap());
    let [quantized, _] = copies(&file, four, DType::BF16, |name| expert(name) && !one(name));
    let [mut quantized, _] = copies(&quantized, eight, DType::BF16, one);
    quantized.tensors.retain(|name, _| expert(name));
    let model = folder("qwen4-mixed", &config, &file);
    let read = Checkpoint::read(&model.0).unwrap();
    let whole = Folder::new("qwen4-mixed-experts");
    // Each on its own, and stacked, in another place.
    let moved = renamed(&quantized, |name| match name.strip_prefix("model.") {
        Some(rest) => format!("language_model.model.{rest}"),
        None => name.into(),
    });
    for file in [quantized, stacked(&moved)] {
        save(&whole.0, &file);
        let experts = Checkpoint::read(&whole.0).unwrap();
        let tensors = Tensors::new(&model.0, &read)
            .experts_from(&whole.0, &experts)
            .stored_as::<Affine>();
        let says = |dir: &Path| {
            run!(
                Qwen4Moe,
                Affine,
                &model.0,
                Some(dir),
                settings(),
                |engine| { said(engine, &PROMPT, NEW) }
            )
        };
        let want = says(&whole.0).unwrap();
        let beside = Folder::new("qwen4-mixed-copies");
        for encoding in ["plain", "paletted"] {
            let copy = beside.0.join(encoding);
            let settings = MigrateSettings {
                encoding: Some(encoding.into()),
                ..MigrateSettings::default()
            };
            let options = Options::default();
            <Qwen4Moe>::migrate(&tensors, &options, &settings, &copy, None).unwrap();
            <Qwen4Moe>::verify(&tensors, &options, &settings, &copy).unwrap();
            assert_eq!(says(&copy).unwrap(), want, "{encoding}");
        }
    }
}

/// Copies of the experts alone, split over two ranks by how they are quantized: what each copy says of its own experts says nothing of
/// the other's.
#[test]
fn ranks_whose_copies_hold_experts_of_other_numbers_run_them_together() {
    let (file, config) = wide();
    let expert = |name: &str| name.contains(".mlp.experts.");
    let one = |name: &str| name.starts_with("model.layers.0.mlp.experts.");
    let [four, eight] = [4, 8].map(|bits| AffineParams::new(bits, 32).unwrap());
    let [quantized, _] = copies(&file, four, DType::BF16, |name| expert(name) && !one(name));
    let [mut quantized, _] = copies(&quantized, eight, DType::BF16, one);
    quantized.tensors.retain(|name, _| expert(name));
    let model = folder("qwen4-split", &config, &file);
    let whole = Folder::new("qwen4-split-experts");
    save(&whole.0, &quantized);
    let [read, experts] = [&model, &whole].map(|dir| Checkpoint::read(&dir.0).unwrap());
    let tensors = Tensors::new(&model.0, &read)
        .experts_from(&whole.0, &experts)
        .stored_as::<Affine>();
    let want = run!(
        Qwen4Moe,
        Affine,
        &model.0,
        Some(&whole.0),
        settings(),
        |engine| said(engine, &PROMPT, NEW)
    );
    let want = want.unwrap();
    let config: Value = serde_json::from_str(&config).unwrap();
    let experts = u16::try_from(config["text_config"]["num_experts"].as_u64().unwrap()).unwrap();
    let first: Vec<[u16; 2]> = (0..experts).map(|expert| [0, expert]).collect();
    let beside = Folder::new("qwen4-split-copies");
    let copies = ["first", "others"].map(|tag| {
        let mut settings = MigrateSettings {
            encoding: Some("paletted".into()),
            ..MigrateSettings::default()
        };
        match tag {
            "first" => settings.experts = Some(first.clone()),
            _ => settings.exclude.clone_from(&first),
        }
        let copy = beside.0.join(tag);
        <Qwen4Moe>::migrate(&tensors, &Options::default(), &settings, &copy, None).unwrap();
        copy
    });
    let [first, others] = &copies;
    for (lead, helper) in [(first, others), (others, first)] {
        let (got, served) = two_ranks(&model.0, lead, helper);
        assert_eq!(got.unwrap(), want);
        served.unwrap();
    }
}

/// How a folder stacks its experts is told by those that the model reads: not by a layer's that guesses beyond the one it runs, stacked
/// as its authors stack them where the others are as MLX does.
#[test]
fn experts_that_are_never_loaded_tell_nothing_of_how_the_others_are_stacked() {
    let (file, config) = made("moe");
    let mut stack = stacked(&file);
    let want = bytes!(Dense, &folder("qwen4-stacked", &config, &stack).0);
    for part in ["gate_up_proj", "down_proj"] {
        let desc = TensorDesc::new(DType::BF16, [4, 2, 2]);
        let bytes = vec![0; desc.byte_len()];
        stack
            .insert(format!("mtp.layers.1.mlp.experts.{part}"), desc, bytes)
            .unwrap();
    }
    let got = bytes!(Dense, &folder("qwen4-more", &config, &stack).0);
    assert_eq!(got, want);
}

/// `file`'s tensors where `prefix` and the head beside it put them.
fn moved(file: &TensorFile, prefix: &str) -> TensorFile {
    let head = if prefix == "language_model.model." {
        "language_model.lm_head"
    } else {
        "lm_head"
    };
    renamed(file, |name| match name.strip_prefix("model.") {
        Some(rest) => format!("{prefix}{rest}"),
        None => name.replace("lm_head", head),
    })
}

/// Where a folder may keep the model.
const PREFIXES: [&str; 3] = ["model.", "model.language_model.", "language_model.model."];

/// Every tensor of `dir`, by name.
fn every_tensor(dir: &Path) -> TensorFile {
    let read = Checkpoint::read(dir).unwrap();
    let mut file = TensorFile::default();
    for name in read.names().filter(|name| !name.starts_with("__")) {
        if let Some(view) = read.tensor(name) {
            let bytes = view.bytes().to_vec();
            file.insert(name.into(), view.desc().clone(), bytes)
                .unwrap();
        }
    }
    file
}

/// A copy of the whole model, wherever its folder keeps it and however it stacks its experts, opens by itself as the folder does, each
/// expert's tensors its own, beside the others.
#[test]
fn a_copy_with_weights_opens_wherever_its_folder_keeps_the_model() {
    let (file, config) = made("moe");
    let want = bytes!(Dense, &folder("qwen4-own", &config, &file).0);
    for prefix in PREFIXES {
        let each = moved(&file, prefix);
        for (tag, stored) in [
            ("each", each.clone()),
            ("mlx", stacked(&each)),
            ("authors", fused(&each)),
        ] {
            let case = format!("{prefix} {tag}");
            let whole = folder("qwen4-migrated", &config, &stored);
            let tensors = Checkpoint::read(&whole.0).unwrap();
            let opened = Tensors::new(&whole.0, &tensors).stored_as::<Dense>();
            let beside = Folder::new("qwen4-with-weights");
            let copy = beside.0.join("copy");
            let settings = MigrateSettings {
                weights: true,
                ..MigrateSettings::default()
            };
            let options = Options::default();
            let wrote = <Qwen4Moe>::migrate(&opened, &options, &settings, &copy, None);
            wrote.expect(&case);
            <Qwen4Moe>::verify(&opened, &options, &settings, &copy).expect(&case);
            assert_eq!(bytes!(Dense, &copy), want, "{case}");
            assert_eq!(every_tensor(&copy).tensors, each.tensors, "{case}");
        }
    }
}

/// Another checkpoint of the same stacks that keeps the model in another place is a source of its experts as it is.
#[test]
fn a_checkpoint_kept_elsewhere_is_a_source_of_experts() {
    let (file, config) = made("moe");
    let want = bytes!(Dense, &folder("qwen4-own", &config, &file).0);
    for stack in [stacked, fused] {
        let source = folder("qwen4-source", &config, &stack(&moved(&file, PREFIXES[2])));
        fs::rename(
            source.0.join("model.safetensors"),
            source.0.join("other.safetensors"),
        )
        .unwrap();
        let model = folder("qwen4-beside", &config, &stack(&file));
        let settings = Layers::new()
            .toml(TUNING)
            .set(
                "store.sources",
                Value::Array(vec![source.0.to_str().unwrap().into()]),
            )
            .and_then(|layers| layers.change("store.gib=1"))
            .and_then(|layers| layers.change("store.slots=40"))
            .and_then(Layers::settings)
            .unwrap();
        let got = run!(Qwen4Moe, Dense, &model.0, None, settings, |engine| picks(
            engine, &PROMPT, NEW
        ));
        assert_eq!(got.unwrap(), want);
    }
}

/// A copy of experts made beside a checkpoint that keeps the model in one place serves one that keeps it in another, as a folder of
/// experts and as a source.
#[test]
fn a_copy_of_experts_serves_a_model_kept_elsewhere() {
    let (file, config) = made("moe");
    let want = bytes!(Dense, &folder("qwen4-own", &config, &file).0);
    for from in PREFIXES {
        let first = folder("qwen4-first", &config, &stacked(&moved(&file, from)));
        // Two checkpoints of one model don't share a shard's name, by which origins are told from each other.
        fs::rename(
            first.0.join("model.safetensors"),
            first.0.join("first.safetensors"),
        )
        .unwrap();
        let tensors = Checkpoint::read(&first.0).unwrap();
        let opened = Tensors::new(&first.0, &tensors).stored_as::<Dense>();
        let beside = Folder::new("qwen4-elsewhere");
        let copy = beside.0.join("copy");
        let migrate = MigrateSettings::default();
        <Qwen4Moe>::migrate(&opened, &Options::default(), &migrate, &copy, None).unwrap();
        for to in PREFIXES {
            let case = format!("{from} beside {to}");
            let model = folder("qwen4-second", &config, &moved(&file, to));
            let got = run!(
                Qwen4Moe,
                Dense,
                &model.0,
                Some(&copy),
                settings(),
                |engine| picks(engine, &PROMPT, NEW)
            );
            assert_eq!(got.expect(&case), want, "{case}");
            let sources = [copy.to_str().unwrap().into()];
            let settings = Layers::new()
                .toml(TUNING)
                .set("store.sources", Value::Array(sources.into()))
                .and_then(|layers| layers.change("store.gib=1"))
                .and_then(|layers| layers.change("store.slots=40"))
                .and_then(Layers::settings)
                .unwrap();
            let got = run!(Qwen4Moe, Dense, &model.0, None, settings, |engine| picks(
                engine, &PROMPT, NEW
            ));
            assert_eq!(got.expect(&case), want, "{case}, as a source");
        }
    }
}

/// The tuning with room for every expert, and each of `sources` to read them from.
fn reading(sources: &[&Path]) -> Settings {
    let sources: Vec<Value> = sources
        .iter()
        .map(|dir| dir.to_str().unwrap().into())
        .collect();
    let layers = Layers::new()
        .toml(TUNING)
        .set("store.sources", Value::Array(sources));
    let layers = layers.and_then(|layers| layers.change("store.gib=1"));
    let layers = layers.and_then(|layers| layers.change("store.slots=40"));
    layers.and_then(Layers::settings).unwrap()
}

/// A stacked folder and its copy, whose experts are each on their own, stand in for each other: as a source, as a folder of experts, and
/// as what names the experts of a migration.
#[test]
fn a_stacked_folder_and_its_unstacked_copy_stand_in_for_each_other() {
    let (file, config) = made("moe");
    let want = bytes!(Dense, &folder("qwen4-own", &config, &file).0);
    for (tag, stack) in [
        ("mlx", stacked as fn(&TensorFile) -> TensorFile),
        ("authors", fused),
    ] {
        let original = folder(
            "qwen4-original",
            &config,
            &stack(&moved(&file, PREFIXES[1])),
        );
        let tensors = Checkpoint::read(&original.0).unwrap();
        let opened = Tensors::new(&original.0, &tensors).stored_as::<Dense>();
        let beside = Folder::new("qwen4-beside");
        let options = Options::default();
        let with_weights = MigrateSettings {
            weights: true,
            ..MigrateSettings::default()
        };
        let copy = beside.0.join("copy");
        let wrote = <Qwen4Moe>::migrate(&opened, &options, &with_weights, &copy, None).unwrap();
        assert!(wrote.experts.len() > 1);
        for (model, other) in [(&original.0, &copy), (&copy, &original.0)] {
            let case = format!("{tag}: {} beside {}", other.display(), model.display());
            let got = run!(Qwen4Moe, Dense, model, None, reading(&[other]), |engine| {
                picks(engine, &PROMPT, NEW)
            });
            assert_eq!(got.expect(&case), want, "{case}, as a source");
            let got = run!(Qwen4Moe, Dense, model, Some(other), settings(), |engine| {
                picks(engine, &PROMPT, NEW)
            });
            assert_eq!(got.expect(&case), want, "{case}, as a folder of experts");
            let tensors = Checkpoint::read(model).unwrap();
            let opened = Tensors::new(model, &tensors).stored_as::<Dense>();
            let named = MigrateSettings {
                experts_of: Some(other.clone()),
                ..MigrateSettings::default()
            };
            let again = beside.0.join(format!("again-{}", model == &copy));
            let wrote_again = <Qwen4Moe>::migrate(&opened, &options, &named, &again, None);
            assert_eq!(wrote_again.expect(&case).experts, wrote.experts, "{case}");
        }
        // A folder that holds none of them names none.
        let none = Folder::new("qwen4-none");
        save(&none.0, &TensorFile::default());
        let named = MigrateSettings {
            experts_of: Some(none.0.clone()),
            ..MigrateSettings::default()
        };
        let empty = beside.0.join("empty");
        let got = <Qwen4Moe>::migrate(&opened, &options, &named, &empty, None);
        assert_matches!(cause(&got.unwrap_err()), CopyError::Empty { path } if path == &none.0);
        assert!(!empty.exists());
    }
}

/// The layer that guesses tells how the folder is stacked and stored only where it is loaded; a migration takes its experts anyway.
#[test]
fn a_layer_that_guesses_counts_as_read_where_it_is_loaded() {
    let (file, config) = made("moe");
    let layers = |guessing: &str| {
        let layers = Layers::new().toml(TUNING).change("store.gib=1").unwrap();
        let layers = layers.change("store.slots=40").unwrap();
        let layers = layers
            .change(&format!("model.guessing={guessing}"))
            .unwrap();
        layers.settings().unwrap()
    };
    let guess = |name: &str| name.starts_with("mtp.");
    let part = |of_guess: bool| {
        let mut part = file.clone();
        part.tensors.retain(|name, _| guess(name) == of_guess);
        part
    };
    // The others stacked as MLX stacks them, and its own as the authors do, its other matrices in another form.
    let mut mixed = stacked(&part(false));
    let four = AffineParams::new(4, 32).unwrap();
    let own = part(true);
    let [own, _] = copies(&own, four, DType::BF16, |name| {
        in_groups(&file, name) && name.ends_with("shared_expert.gate_proj")
    });
    assert!(own.tensors.keys().any(|name| name.ends_with(".scales")));
    mixed.tensors.extend(fused(&own).tensors);
    let whole = folder("qwen4-own", &config, &file);
    let picked = |dir: &Path, guessing: &str| {
        run!(Qwen4Moe, Dense, dir, None, layers(guessing), |engine| {
            picks(engine, &PROMPT, NEW)
        })
    };
    let want = picked(&whole.0, "false").unwrap();
    let mixed = folder("qwen4-mixed", &config, &mixed);
    assert_eq!(picked(&mixed.0, "false").unwrap(), want);
    assert!(picked(&mixed.0, "true").is_err());
    let tensors = Checkpoint::read(&mixed.0).unwrap();
    let opened = Tensors::new(&mixed.0, &tensors);
    let (read, _) = opened.config::<Qwen4Moe>().unwrap();
    let found = |guessing: &str| {
        let options = <Qwen4Moe>::options(&mut layers(guessing)).unwrap();
        find_form::<Qwen4Moe, (Dense,), _, _>(&opened, (&read, &options), None, Name)
    };
    assert_eq!(found("false").unwrap(), "dense");
    assert!(found("true").is_err());
    // Whether or not it guesses, a migration takes the layer's experts.
    let tensors = Checkpoint::read(&whole.0).unwrap();
    let opened = Tensors::new(&whole.0, &tensors).stored_as::<Dense>();
    let beside = Folder::new("qwen4-guesses");
    let manifests = ["true", "false"].map(|guessing| {
        let options = <Qwen4Moe>::options(&mut layers(guessing)).unwrap();
        let (to, settings) = (beside.0.join(guessing), MigrateSettings::default());
        let wrote = <Qwen4Moe>::migrate(&opened, &options, &settings, &to, None).unwrap();
        wrote.experts
    });
    assert_eq!(manifests[0], manifests[1]);
    let layers = u16::try_from(read.layers.len()).unwrap();
    assert!(manifests[0].iter().any(|[layer, _]| *layer == layers));
}

/// A migration's catalog, of the made-up folder with guessing off, takes every expert, the layer that guesses' too, named from the root
/// under `mtp.`, as its spec's records name them: also where that layer is of a kind that rheon doesn't run, which only the spec of the
/// model that runs checks.
#[test]
fn a_migrations_catalog_takes_every_expert_whatever_kind_the_layer_that_guesses_is() {
    let (file, config) = made("moe");
    let mut delta: Value = serde_json::from_str(&config).unwrap();
    delta["text_config"]["mtp_layer_types"] = json!(["linear_attention"]);
    for (tag, config) in [("indexed", config), ("delta", delta.to_string())] {
        let made = folder("qwen4-cataloged", &config, &file);
        let tensors = Checkpoint::read(&made.0).unwrap();
        let opened = Tensors::new(&made.0, &tensors).stored_as::<Dense>();
        let (read, _) = opened.config::<Qwen4Moe>().unwrap();
        let options = Options {
            model: ModelSettings {
                guessing: Guessing::Set(false),
            },
        };
        let (opened, catalog) = cataloged::<Qwen4Moe, Dense, _>(&opened, &options).unwrap();
        assert_eq!(opened.home.prefix, "model.", "{tag}");
        let layers = u16::try_from(read.layers.len()).unwrap();
        let keys: Vec<u16> = catalog.layers().map(|(layer, _)| layer).collect();
        assert_eq!(keys, (0..=layers).collect::<Vec<_>>(), "{tag}");
        let guesses = opened
            .experts
            .names
            .iter()
            .find(|names| names.layer == layers);
        let first = &guesses.unwrap().experts[0][0];
        assert!(
            first.starts_with("mtp.layers.0.mlp.experts.0."),
            "{tag}: {first}"
        );

        // Only the model that runs is checked whole: guessing, one of a kind that rheon doesn't run is refused.
        let guessing = Options {
            model: ModelSettings {
                guessing: Guessing::Set(true),
            },
        };
        let running = Qwen4Family::running(read.clone(), &guessing);
        let running = <Qwen4Moe>::spec(&running, &guessing, opened.home, None);
        assert_eq!(running.is_ok(), tag == "indexed", "{tag}");
    }
}

/// The made-up model, as released in the sizes it has.
struct MadeSizes;

impl Sizes for MadeSizes {
    type Model = Qwen4Moe;
    const NAME: &'static str = "Made-Up-Qwen4";

    fn sizes(config: &Config) -> Vec<Size> {
        vec![Size::new(
            "layers",
            config.layers.len(),
            config.layers.len(),
        )]
    }
}

/// A release migrates what its model does: the layer that guesses too, however it is stacked, where it doesn't guess.
#[test]
fn a_release_migrates_the_layer_that_guesses_as_its_model_does() {
    let (file, config) = made("moe");
    // Its own experts stacked alone.
    let mut mixed = file.clone();
    mixed.tensors.retain(|name, _| !name.starts_with("mtp."));
    let mut own = file;
    own.tensors.retain(|name, _| name.starts_with("mtp."));
    mixed.tensors.extend(stacked(&own).tensors);
    let whole = folder("qwen4-release", &config, &mixed);
    let tensors = Checkpoint::read(&whole.0).unwrap();
    let opened = Tensors::new(&whole.0, &tensors).stored_as::<Dense>();
    let beside = Folder::new("qwen4-released");
    let (options, settings) = (Options::default(), MigrateSettings::default());
    let [model, release] = ["model", "release"].map(|name| beside.0.join(name));
    let model = <Qwen4Moe>::migrate(&opened, &options, &settings, &model, None).unwrap();
    let release = Release::<MadeSizes>::migrate(&opened, &options, &settings, &release, None);
    assert_eq!(release.unwrap().experts, model.experts);
}

/// A folder with a matrix of every expert and none whole isn't one without experts: it says which it has only some of.
#[test]
fn a_folder_of_parts_of_experts_alone_is_refused() {
    let (file, config) = made("moe");
    for (tag, prefix) in [("here", PREFIXES[0]), ("elsewhere", PREFIXES[2])] {
        let mut file = stacked(&moved(&file, prefix));
        let lacks = |name: &str| name.ends_with(".switch_mlp.down_proj.weight");
        file.tensors.retain(|name, _| !lacks(name));
        let part = folder("qwen4-part", &config, &file);
        let got = run!(Qwen4Moe, Dense, &part.0, None, settings(), |_engine| ());
        assert_matches!(
            cause(&got.unwrap_err()),
            RecordError::Incomplete {
                expert: 0,
                n: 2,
                expected: 3,
                ..
            },
            "{tag}"
        );
    }
}
