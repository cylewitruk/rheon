//! One made-up model read in each form the builder reads, on the CPU: a quantized folder says what the same values plain do; and what
//! contradicts itself, the call or the format is refused, naming the matrix, as is what tells nothing.

#![cfg(unix)]

use rheon::{
    builder::{
        LinkedExperts, ServedExperts, parts::AgreementError, placement::HelperShare,
        tensors::FormatError,
    },
    quant::QuantError,
    quant_mlx::MetadataError,
    testing::{cores, device_of, rejection, worker},
};
use rheon_testing::cause;
use std::{collections::BTreeMap, path::Path, thread};

#[cfg(all(target_os = "macos", feature = "backend-metal"))]
use rheon::metal::Backend as Metal;
use rheon::{
    DType, Dense, Engine, FromFiles, TensorFile,
    builder::BuildResult,
    builder::tensors::{VisitForm, find_form},
    cpu::Backend,
    family::{ConfigSource, StoredAs, Tensors},
    quant_mlx::{Affine, AffineParams},
    safetensors::Checkpoint,
    settings::Settings,
    testing::{
        Config, DENSE, MadeUp, MadeUpRouted, Options, ROUTED,
        forms::{Said, apart, copies, folder, in_groups, paletted, said},
        given::sourced,
        slots, weights,
    },
    transport::inproc,
};
use rheon_testing::folder::Folder;
use serde_json::{Value, json};

/// The prompt every run reads.
const PROMPT: [u32; 10] = [1, 70, 33, 202, 8, 104, 6, 1, 33, 250];
/// Tokens decoded after it, at most.
const NEW: usize = 8;
/// The most a log probability of a model in `f32` may differ between forms that hold the same values: chosen before any was run, as a
/// hundred times what the sums' orders differ by in models of this width.
const LIMIT: f32 = 1e-3;

/// `config` with matrices whose rows are whole groups of 64.
fn wide(config: Config) -> Config {
    Config {
        hidden: 64,
        inner: 128,
        ..config
    }
}

/// `config`'s `config.json`, tagged `tag`, with `more` in it.
fn document(config: &Config, tag: &str, more: &Value) -> String {
    let mut document = serde_json::to_value(config).unwrap();
    document["model_type"] = tag.into();
    let more = more.as_object().unwrap();
    document.as_object_mut().unwrap().extend(more.clone());
    document.to_string()
}

fn four() -> AffineParams {
    AffineParams::new(4, 32).unwrap()
}

/// A model of `config` quantized as `params` say, every matrix but its routers; and the same values plain.
fn both(config: &Config, params: AffineParams) -> [TensorFile; 2] {
    let file = weights(config);
    copies(&file, params, DType::F32, |name| {
        in_groups(&file, name) && !name.ends_with(".router")
    })
}

/// What the model `$model` in `$dir` says alone, its tensors as `$form` makes of them, on the CPU or `$backend`, with `$settings`, or its
/// experts chosen as `$choose` says; or why it isn't built.
macro_rules! says {
    ($model:ty, $dir:expr, $form:expr, |$experts:ident| $choose:expr) => {
        says!(@$model, $dir, $form, with_experts(|$experts| $choose), Backend::new())
    };
    ($model:ty, $dir:expr, $form:expr, $settings:expr) => {
        says!($model, $dir, $form, $settings, Backend::new())
    };
    ($model:ty, $dir:expr, $form:expr, $settings:expr, $backend:expr) => {
        says!(@$model, $dir, $form, with_settings($settings), $backend)
    };
    (@$model:ty, $dir:expr, $form:expr, $step:ident($told:expr), $backend:expr) => {{
        let dir: &Path = $dir;
        let tensors = Checkpoint::read(dir).unwrap();
        let built = Engine::for_model::<$model>()
            .with_tensors($form(Tensors::new(dir, &tensors)))
            .on(&device_of($backend))
            .$step($told)
            .build();
        built.and_then(|mut ready| {
            let got = said(ready.engine(), &PROMPT, NEW);
            ready.finish(Ok(got)).map_err(Into::into)
        })
    }};
}

/// Tensors in memory, of which no form is said.
type Read<'a> = Tensors<&'a Checkpoint<Vec<u8>>>;

fn affine(tensors: Read<'_>) -> Tensors<&Checkpoint<Vec<u8>>, StoredAs<Affine>> {
    tensors.stored_as::<Affine>()
}

fn plain(tensors: Read<'_>) -> Tensors<&Checkpoint<Vec<u8>>, StoredAs<Dense>> {
    tensors.stored_as::<Dense>()
}

/// What the dense model in `dir` says in affine.
fn dense_affine(dir: &Path) -> BuildResult<Said> {
    says!(MadeUp, dir, affine, Settings::default())
}

/// A folder of the dense model of `file`'s tensors, with `more` in its config.
fn dense_folder(file: &TensorFile, more: &Value) -> Folder {
    let config = document(&wide(Config::dense()), DENSE, more);
    folder("forms", &config, file)
}

#[test]
fn a_quantized_folder_says_what_its_values_say_plain() {
    let widths = [(3, 32), (6, 64)].map(|(bits, group)| AffineParams::new(bits, group).unwrap());
    for params in [four(), AffineParams::new(8, 64).unwrap()]
        .into_iter()
        .chain(widths)
    {
        let [quantized, values] = both(&wide(Config::dense()), params);
        let want = dense_folder(&values, &json!({}));
        let want = says!(MadeUp, &want.0, plain, Settings::default()).unwrap();
        let (bits, group) = (params.bits(), params.group_size());
        // Its numbers by the config, by its twin too, by the files' metadata, by the call, or by its tensors' shapes alone.
        let block = json!({"bits": bits, "group_size": group});
        let numbers = BTreeMap::from([
            ("bits".to_owned(), bits.to_string()),
            ("group_size".to_owned(), group.to_string()),
        ]);
        let mut told = quantized.clone();
        told.metadata = numbers;
        let none = json!({});
        let folders = [
            dense_folder(&quantized, &json!({"quantization": block})),
            dense_folder(
                &quantized,
                &json!({"quantization": block, "quantization_config": block}),
            ),
            dense_folder(&told, &none),
            dense_folder(&quantized, &none),
        ];
        let first = dense_affine(&folders[0].0).unwrap();
        let far = apart(&first, &want);
        eprintln!("{params}: {far:e} of {LIMIT:e}");
        assert!(far <= LIMIT, "{far}");
        for folder in &folders[1..] {
            assert_eq!(dense_affine(&folder.0).unwrap(), first);
        }
        let dir = &folders[3].0;
        let tensors = Checkpoint::read(dir).unwrap();
        let mut ready = Engine::for_model::<MadeUp>()
            .with_tensors(Tensors::new(dir, &tensors).stored_with(Affine::from(params)))
            .on(&cores())
            .build()
            .unwrap();
        assert_eq!(said(ready.engine(), &PROMPT, NEW), first);
    }
}

/// The same on Metal, at widths whose values cross bytes and at 4 bits: against the values plain on Metal.
#[cfg(all(target_os = "macos", feature = "backend-metal"))]
#[test]
fn a_quantized_folder_says_on_metal_what_its_values_say_plain() {
    for (bits, group) in [(3, 32), (6, 64), (4, 32)] {
        let params = AffineParams::new(bits, group).unwrap();
        let [quantized, values] = both(&wide(Config::dense()), params);
        let block = json!({"bits": bits, "group_size": group});
        let quantized = dense_folder(&quantized, &json!({"quantization": block}));
        let values = dense_folder(&values, &json!({}));

        let metal = || Metal::new().unwrap();
        let got = says!(MadeUp, &quantized.0, affine, Settings::default(), metal()).unwrap();
        let want = says!(MadeUp, &values.0, plain, Settings::default(), metal()).unwrap();
        let far = apart(&got, &want);
        eprintln!("{params} on Metal: {far:e} of {LIMIT:e}");
        assert!(far <= LIMIT, "{params}: {far}");
    }
}

#[test]
fn a_folder_that_contradicts_its_form_is_refused_naming_the_matrix() {
    let [quantized, values] = both(&wide(Config::dense()), four());
    let whole = dense_folder(&quantized, &json!({}));
    // Quantized, read as if it weren't: the first matrix by name.
    let got = says!(MadeUp, &whole.0, plain, Settings::default());
    std::assert_matches!(
        cause(&got.unwrap_err()),
        FormatError::Matrix { name, expected: "dense", .. }
            if name == "embed"
    );
    // Other numbers than the tensors have: both are named.
    let eight = json!({"quantization": {"bits": 8, "group_size": 32}});
    let got = dense_affine(&dense_folder(&quantized, &eight).0);
    std::assert_matches!(
        cause(&got.unwrap_err()),
        MetadataError::Group { name, got: 128, said, .. }
            if name == "embed" && *said == AffineParams::new(8, 32).unwrap()
    );
    // Two sources that differ: the config and its twin, the config and the files, the config and the call.
    let block = json!({"bits": 4, "group_size": 32});
    let twins =
        json!({"quantization": block, "quantization_config": {"bits": 4, "group_size": 64}});
    let got = dense_affine(&dense_folder(&quantized, &twins).0);
    std::assert_matches!(
        cause(&got.map(drop).unwrap_err()),
        MetadataError::Conflict { previous: Some(a), incoming: Some(b), .. }
            if a != b
    );
    let mut told = quantized.clone();
    for (name, number) in [("bits", "4"), ("group_size", "64")] {
        told.metadata.insert(name.into(), number.into());
    }
    let folder = dense_folder(&told, &json!({"quantization": block}));
    let got = dense_affine(&folder.0);
    std::assert_matches!(
        cause(&got.map(drop).unwrap_err()),
        MetadataError::Conflict { previous: Some(a), incoming: Some(b), .. }
            if a != b
    );
    let folder = dense_folder(&quantized, &json!({"quantization": block}));
    let tensors = Checkpoint::read(&folder.0).unwrap();
    let said = Affine::from(AffineParams::new(4, 64).unwrap());
    let got = Engine::for_model::<MadeUp>()
        .with_tensors(Tensors::new(&folder.0, &tensors).stored_with(said.clone()))
        .on(&cores())
        .build();
    std::assert_matches!(
        cause(&got.map(drop).unwrap_err()),
        MetadataError::Conflict { previous: Some(a), incoming: Some(b), .. }
            if a != b
    );
    // Given its config in code, the same.
    let (read, _) = Tensors::new(&folder.0, &tensors)
        .config::<MadeUp>()
        .unwrap();
    for source in [
        ConfigSource::Given(read.clone()),
        ConfigSource::Overridden(read),
    ] {
        let builder = Engine::for_model::<MadeUp>()
            .with_tensors(Tensors::new(&folder.0, &tensors).stored_with(said.clone()))
            .on(&cores());
        let got = sourced(builder, source).build();
        std::assert_matches!(
            cause(&got.map(drop).unwrap_err()),
            MetadataError::Conflict { previous: Some(a), incoming: Some(b), .. }
                if a != b
        );
    }
    // A config that describes another quantization than the tensors are in, whatever they are read as: as one left by a conversion.
    let fp8 = json!({"quantization_config": {"quant_method": "fp8", "fmt": "e4m3"}});
    let got = says!(
        MadeUp,
        &dense_folder(&values, &fp8).0,
        plain,
        Settings::default()
    );
    std::assert_matches!(
        cause(&got.unwrap_err()),
        FormatError::Quantization { name, section, .. }
            if name == "embed" && *section == "quantization_config"
    );
    let got = dense_affine(&dense_folder(&quantized, &fp8).0);
    std::assert_matches!(cause(&got.unwrap_err()), MetadataError::Block { .. });
    let got = dense_affine(&dense_folder(&values, &json!({"quantization": block})).0);
    std::assert_matches!(
        cause(&got.unwrap_err()),
        FormatError::Quantization { name, section, .. }
            if name == "embed" && *section == "quantization"
    );
}

#[test]
fn a_matrix_left_plain_is_plain_unless_the_config_names_it() {
    let config = wide(Config::dense());
    let file = weights(&config);
    let head = |name: &str| in_groups(&file, name) && name != "head";
    let [quantized, values] = copies(&file, four(), DType::F32, head);
    let want = dense_folder(&values, &json!({}));
    let want = says!(MadeUp, &want.0, plain, Settings::default()).unwrap();
    let block = |more: Value| {
        let mut block = json!({"bits": 4, "group_size": 32});
        block
            .as_object_mut()
            .unwrap()
            .extend(more.as_object().unwrap().clone());
        json!({"quantization": block})
    };
    for more in [json!({}), json!({"head": false})] {
        let got = dense_affine(&dense_folder(&quantized, &block(more)).0).unwrap();
        assert!(apart(&got, &want) <= LIMIT);
    }
    let named = json!({"head": {"bits": 4, "group_size": 32}});
    let got = dense_affine(&dense_folder(&quantized, &block(named)).0);
    std::assert_matches!(
        cause(&got.unwrap_err()),
        MetadataError::Dense { name, params }
            if name == "head" && *params == four()
    );
    let got = dense_affine(&dense_folder(&quantized, &block(json!({"embed": false}))).0);
    std::assert_matches!(cause(&got.unwrap_err()), MetadataError::Quantized { name, .. } if name == "embed");
}

/// A matrix that lacks a part is refused before any weight is read: here the last that is read, of a folder that lacks the first too.
#[test]
fn a_quantized_matrix_without_all_its_parts_is_refused_first() {
    let [quantized, _] = both(&wide(Config::dense()), four());
    let quantized = {
        let mut file = quantized;
        file.tensors.retain(|name, _| !name.starts_with("embed."));
        file
    };
    let palettes = paletted(&quantized, four(), |_| true);
    let block = json!({"quantization": {"bits": 4, "group_size": 32}});
    for (file, first, second) in [
        (&quantized, "scales", "biases"),
        (&palettes, "palette", "indices"),
    ] {
        for part in ["weight", first, second] {
            let mut lacking = file.clone();
            lacking.tensors.remove(&format!("head.{part}")).unwrap();
            let got = dense_affine(&dense_folder(&lacking, &block).0);
            let error = got.unwrap_err();
            if part == second {
                std::assert_matches!(
                    cause(&error),
                    QuantError::MissingPart { name, part, .. }
                        if name == "head" && part == second
                );
            } else {
                std::assert_matches!(
                    cause(&error),
                    FormatError::Matrix { name, expected: "affine", .. }
                        if name == "head"
                );
            }
        }
        // With all of them, the first is missed once weights are read.
        let error = dense_affine(&dense_folder(file, &block).0).unwrap_err();
        std::assert_matches!(cause(&error), QuantError::MissingWeight { name } if name == "embed");
    }
}

/// Numbers that give as many bits a group as a matrix's, but not for its columns: an expert's are known before a weight is read, and
/// another matrix's where it is.
#[test]
fn other_numbers_of_as_many_bits_a_group_are_refused_by_a_matrixs_columns() {
    let eight = json!({"quantization": {"bits": 8, "group_size": 32}});
    let wider = AffineParams::new(4, 64).unwrap();
    let [quantized, _] = both(&wide(Config::dense()), wider);
    let got = dense_affine(&dense_folder(&quantized, &eight).0);
    std::assert_matches!(
        cause(&got.unwrap_err()),
        MetadataError::Parameters { name, stored, .. }
            if name == "layers.0.attn.q" && *stored == wider
    );
    // Only the experts are quantized, and the embedding isn't there.
    let config = wide(Config::routed());
    let file = weights(&config);
    let experts = |name: &str| name.contains(".experts.");
    let [mut quantized, _] = copies(&file, wider, DType::F32, experts);
    quantized.tensors.remove("embed.weight").unwrap();
    let dir = folder("forms", &document(&config, ROUTED, &eight), &quantized);
    let got = says!(MadeUpRouted, &dir.0, affine, |e| e.cached_in(slots(12)));
    std::assert_matches!(
        cause(&got.unwrap_err()),
        MetadataError::Parameters { name, stored, .. }
            if name == "layers.0.experts.0.gate" && *stored == wider
    );
}

/// Runs a routing rank over `lead` and a serving rank over `helper`, both in affine, in one process: what the routing rank says, or why
/// each failed.
fn two_ranks(lead: &Path, helper: &Path) -> (BuildResult<Said>, BuildResult<()>) {
    let (asks, answers) = inproc::link();
    let (lead_tensors, helper_tensors) = (
        Checkpoint::read(lead).unwrap(),
        Checkpoint::read(helper).unwrap(),
    );
    thread::scope(|scope| {
        let serving = scope.spawn(|| {
            worker(
                &cores(),
                ServedExperts::of_model::<MadeUpRouted>(affine(Tensors::new(
                    helper,
                    &helper_tensors,
                )))
                .cached_in(slots(12)),
            )
            .run_over(answers)
            .map(drop)
        });
        let routing = Engine::for_model::<MadeUpRouted>()
            .with_tensors(affine(Tensors::new(lead, &lead_tensors)))
            .on(&cores())
            .with_experts(|experts| {
                let linked = LinkedExperts::over(asks).placed_by(HelperShare::of(0.5));
                experts.cached_in(slots(12)).provided_by(linked)
            })
            .build()
            .and_then(|mut ready| {
                let got = said(ready.engine(), &PROMPT, NEW);
                ready.finish(Ok(got)).map_err(Into::into)
            });
        (routing, serving.join().unwrap())
    })
}

#[test]
fn quantized_experts_of_one_rank_run_for_another_that_has_none() {
    let config = wide(Config::routed());
    let [quantized, values] = both(&config, four());
    let of = |file: &TensorFile| folder("ranks", &document(&config, ROUTED, &json!({})), file);
    let (whole, plain_whole) = (of(&quantized), of(&values));
    let want = says!(MadeUpRouted, &whole.0, affine, |e| e.cached_in(slots(12))).unwrap();
    let same = says!(MadeUpRouted, &plain_whole.0, plain, |e| e
        .cached_in(slots(12)))
    .unwrap();
    let far = apart(&want, &same);
    eprintln!("routed: {far:e} of {LIMIT:e}");
    assert!(far <= LIMIT, "{far}");
    // The routing rank has everything but the experts, which it learns from the other.
    let mut without = quantized.clone();
    without
        .tensors
        .retain(|name, _| !name.contains(".experts."));
    let (got, served) = two_ranks(&of(&without).0, &whole.0);
    assert_eq!(got.unwrap(), want);
    served.unwrap();
    // Both have them, but not alike: refused by both, naming the layer.
    let mut unlike = quantized.clone();
    unlike.tensors.retain(|name, _| !name.contains(".experts."));
    let experts = values
        .tensors
        .iter()
        .filter(|(name, _)| name.contains(".experts."));
    unlike
        .tensors
        .extend(experts.map(|(name, held)| (name.clone(), held.clone())));
    let (got, served) = two_ranks(&of(&unlike).0, &whole.0);
    std::assert_matches!(
        cause(&rejection((got, served))),
        AgreementError::Expert { key, here, there }
            if key.layer == 0 && here != there
    );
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
fn a_folders_form_is_the_first_of_a_list_that_holds_it() {
    type DenseFirst = (Dense, Affine);
    type AffineFirst = (Affine, Dense);
    let (config, options) = (wide(Config::dense()), Options::default());
    let [quantized, values] = both(&config, four());
    let find = |file: &TensorFile, named: Option<&str>| {
        let path = Path::new("nowhere");
        let tensors = Tensors::new(path, file);
        [
            find_form::<MadeUp, DenseFirst, _, _>(&tensors, (&config, &options), named, Name),
            find_form::<MadeUp, AffineFirst, _, _>(&tensors, (&config, &options), named, Name),
        ]
    };
    assert_eq!(find(&quantized, None).map(Result::unwrap), ["affine"; 2]);
    assert_eq!(find(&values, None).map(Result::unwrap), ["dense", "affine"]);
    // A name given is taken, whatever the tensors say: opening them holds them against it.
    assert_eq!(
        find(&quantized, Some("dense")).map(Result::unwrap),
        ["dense"; 2]
    );
    for got in find(&values, Some("block-float")) {
        std::assert_matches!(
            cause(&got.map(drop).unwrap_err()),
            FormatError::Unknown { name, .. }
                if name == "block-float"
        );
    }
    // A matrix in no form of the list.
    let got = find_form::<MadeUp, (Dense,), _, _>(
        &Tensors::new(Path::new("nowhere"), &quantized),
        (&config, &options),
        None,
        Name,
    );
    std::assert_matches!(
        cause(&got.map(drop).unwrap_err()),
        FormatError::Incompatible { name, .. }
            if name == "embed"
    );
}
