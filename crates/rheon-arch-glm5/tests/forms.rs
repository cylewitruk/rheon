//! GLM-5 read in other forms and under other names than its first folder's, on the CPU: unquantized, and as MLX's converters name and
//! stack its tensors, it says the same bytes; a copy of it is read by itself.

#![cfg(unix)]

use std::{collections::BTreeMap, fs, path::Path, thread};

use rheon::{
    DType, Dense, Engine, Listed as _, TensorFile,
    builder::tensors::{VisitForm, find_form},
    cpu::Backend,
    family::{Migrate as _, Tensors},
    quant_mlx::{Affine, AffineParams},
    safetensors::{Checkpoint, Safetensors},
    settings::{Layers, Settings},
    testing::{
        forms::{copies, folder, paletted, renamed, stacked},
        picks,
    },
    transport::inproc,
};
use rheon_arch_glm5::{
    family::{Glm5, MigrateSettings, ModelSettings, REFERENCE},
    testing::{document, folder as glm5_folder, limited},
};
use rheon_testing::{folder::Folder, values};
use serde_json::{Value, json};

/// The prompt every run reads.
const PROMPT: [u32; 6] = [1, 7, 3, 2, 8, 4];

/// The reference's tuning, with room for every expert, its extra layer not guessing.
fn layers() -> Layers {
    let mut layers = Layers::new().toml(REFERENCE);
    for change in ["store.gib=1", "store.slots=20", "model.drafts=false"] {
        layers = layers.change(change).unwrap();
    }
    layers
}

fn settings() -> Settings {
    layers().settings().unwrap()
}

/// What the model in `$dir`, stored as `$form`, picks.
macro_rules! says {
    ($dir:expr, $form:ty) => {{
        let dir: &Path = $dir;
        let tensors = Checkpoint::read(dir).unwrap();
        let mut ready = Engine::for_model::<Glm5>()
            .with_tensors(Tensors::new(dir, &tensors).stored_as::<$form>())
            .using_backend(Backend::new())
            .with_settings(settings())
            .build()
            .unwrap();
        let got = picks(ready.engine(), &PROMPT, 8);
        ready.finish(Ok(got)).unwrap()
    }};
}

/// The made-up model's tensors, and its `config.json` without a quantization block.
fn made() -> (Folder, TensorFile, String) {
    let made = glm5_folder();
    let file = Safetensors::read(&made.0.join("model.safetensors")).unwrap();
    let document = fs::read_to_string(made.0.join("config.json")).unwrap();
    let mut document: Value = serde_json::from_str(&document).unwrap();
    document.as_object_mut().unwrap().remove("quantization");
    let file = file.to_file().unwrap();
    (made, file, document.to_string())
}

/// Its first other form: the bytes are to be the same, as each kernel's products read the same weights.
#[test]
fn unquantized_it_is_the_affine_one_that_quantizes_nothing() {
    let (made, file, config) = made();
    let want = says!(&made.0, Affine);
    assert!(want.len() > 4 * 40, "{} bytes", want.len());
    // With a block that says of every matrix that it isn't quantized, and without one.
    assert_eq!(says!(&made.0, Dense), want);
    let without = folder("glm5-plain", &config, &file);
    assert_eq!(says!(&without.0, Dense), want);
    assert_eq!(says!(&without.0, Affine), want);
}

/// MLX's converters move the text model and stack its experts, in `switch_mlp`; the rest keeps its names.
#[test]
fn named_and_stacked_as_mlx_does_it_is_the_same_model() {
    let (_, file, config) = made();
    let want = says!(&folder("glm5-own", &config, &file).0, Dense);
    for (prefix, head) in [
        ("model.", "lm_head"),
        ("language_model.model.", "language_model.lm_head"),
        ("model.language_model.", "lm_head"),
    ] {
        let moved = renamed(&file, |name| {
            match name.strip_prefix("model.language_model.") {
                Some(rest) => format!("{prefix}{rest}"),
                None => name.replace("lm_head", head),
            }
        });
        for file in [&moved, &stacked(&moved)] {
            let got = says!(&folder("glm5-moved", &config, file).0, Dense);
            assert_eq!(got, want, "{prefix}");
        }
    }
}

/// A stacked folder's experts copied, each its own, and read through the copy.
#[test]
fn a_stacked_folders_experts_are_copied_under_the_familys_names() {
    let (_, file, config) = made();
    let moved = renamed(&file, |name| {
        name.replace("model.language_model.", "model.")
    });
    let stacked = folder("glm5-stacked", &config, &stacked(&moved));
    let tensors = Checkpoint::read(&stacked.0).unwrap();
    let opened = Tensors::new(&stacked.0, &tensors).stored_as::<Dense>();
    let beside = Folder::new("glm5-copy");
    let (copy, options) = (beside.0.join("copy"), ModelSettings::default());
    let migrate = MigrateSettings::default();
    Glm5::migrate(&opened, &options, &migrate, &copy, None).unwrap();
    Glm5::verify(&opened, &options, &migrate, &copy).unwrap();
    let want = says!(&stacked.0, Dense);
    let sources = [copy.to_str().unwrap().into()];
    let settings = layers()
        .set("store.sources", Value::Array(sources.into()))
        .unwrap();
    let mut ready = Engine::for_model::<Glm5>()
        .with_tensors(opened)
        .using_backend(Backend::new())
        .with_settings(settings.settings().unwrap())
        .build()
        .unwrap();
    let got = picks(ready.engine(), &PROMPT, 8);
    assert!(ready.read()[0] > 0);
    ready.finish(Ok(())).unwrap();
    assert_eq!(got, want);
}

/// A serving rank's folder may hold its config, its experts and the routers that guess them alone, wherever they are.
#[test]
fn a_rank_serves_from_a_folder_of_experts_and_routers_alone() {
    let (_, file, config) = made();
    let want = says!(&folder("glm5-whole", &config, &file).0, Dense);
    let part = |experts: bool| {
        let mut part = file.clone();
        (part.tensors).retain(|name, _| {
            let expert = name.contains(".mlp.experts.");
            expert == experts || (experts && name.contains(".mlp.gate."))
        });
        part
    };
    let lead = folder("glm5-lead", &config, &part(false));
    let moved = renamed(&part(true), |name| {
        name.replace("model.language_model.", "model.")
    });
    for helper in [part(true), stacked(&moved)] {
        let helper = folder("glm5-helper", &config, &helper);
        let (asks, answers) = inproc::link();
        let of = |dir: &Path| Checkpoint::read(dir).unwrap();
        let (lead_tensors, helper_tensors) = (of(&lead.0), of(&helper.0));
        let got = thread::scope(|scope| {
            let serving = scope.spawn(|| {
                Engine::for_model::<Glm5>()
                    .with_tensors(Tensors::new(&helper.0, &helper_tensors).stored_as::<Dense>())
                    .using_backend(Backend::new())
                    .with_settings(settings())
                    .serving_over(answers)
                    .serve_experts()
            });
            let mut ready = Engine::for_model::<Glm5>()
                .with_tensors(Tensors::new(&lead.0, &lead_tensors).stored_as::<Dense>())
                .using_backend(Backend::new())
                .with_settings(settings())
                .routing_over(asks, |ranks| ranks)
                .build()
                .unwrap();
            let got = picks(ready.engine(), &PROMPT, 8);
            ready.finish(Ok(())).unwrap();
            assert!(serving.join().unwrap().unwrap().answered > 0);
            got
        });
        assert_eq!(got, want);
    }
}

/// What the model says over two ranks, the routing one of the folder `$lead` and the serving one of `$helper`, both stored as `$form`, as
/// [`says!`] does.
macro_rules! two_say {
    ($form:ty, $lead:expr, $helper:expr) => {{
        let (lead, helper): (&Path, &Path) = ($lead, $helper);
        let [lead_tensors, helper_tensors] =
            [lead, helper].map(|dir| Checkpoint::read(dir).unwrap());
        let (asks, answers) = inproc::link();
        thread::scope(|scope| {
            let serving = scope.spawn(|| {
                Engine::for_model::<Glm5>()
                    .with_tensors(Tensors::new(helper, &helper_tensors).stored_as::<$form>())
                    .using_backend(Backend::new())
                    .with_settings(settings())
                    .serving_over(answers)
                    .serve_experts()
            });
            let built = Engine::for_model::<Glm5>()
                .with_tensors(Tensors::new(lead, &lead_tensors).stored_as::<$form>())
                .using_backend(Backend::new())
                .with_settings(settings())
                .routing_over(asks, |ranks| ranks)
                .build();
            let got = built.and_then(|mut ready| {
                let got = picks(ready.engine(), &PROMPT, 8);
                ready.finish(Ok(got))
            });
            let served = serving.join().unwrap();
            (got, served)
        })
    }};
}

/// The made-up model with rows of whole groups of 32 in its experts, as text tensors where their authors put them; and its
/// `config.json`.
fn wide() -> (TensorFile, Value) {
    let (_, mut file, _) = made();
    let mut config: Value = serde_json::from_str(&document()).unwrap();
    config["text_config"]["hidden_size"] = 32.into();
    config["text_config"]["moe_intermediate_size"] = 32.into();
    for (at, (name, (desc, bytes))) in file.tensors.iter_mut().enumerate() {
        let (expert, shared) = (
            name.contains(".experts."),
            name.contains(".shared_experts."),
        );
        for dim in &mut desc.shape {
            *dim = match *dim {
                // Another 8 than the model's width.
                8 if name.contains("q_b_proj") => 8,
                8 | 16 | 24 => 4 * *dim,
                3 if expert => 32,
                6 if shared => 64,
                _ => *dim,
            };
        }
        *bytes = values::bytes(
            desc.dtype,
            &values::around(desc.shape.iter().product(), at, 0.5),
        );
    }
    (file, config)
}

/// The family's name `name` in a folder that keeps its layers after `prefix`, and its head beside them.
fn at(prefix: &str, name: &str) -> String {
    match name.strip_prefix("model.language_model.") {
        Some(rest) => format!("{prefix}{rest}"),
        None => format!("{}{name}", prefix.strip_suffix("model.").unwrap()),
    }
}

/// Two ranks of which each keeps the model under names of its own, one stacking its experts: what each describes is taken by the
/// other, whichever routes; so are numbers that only a matrix's own entry says, by the names of each rank's own config.
#[test]
fn ranks_that_name_the_model_otherwise_take_each_others_experts() {
    let (file, config) = wide();
    let expert = |name: &str| name.contains(".mlp.experts.");
    let one = |name: &str| expert(name) && name.contains(".layers.1.");
    let [four, eight] = [4, 8].map(|bits| AffineParams::new(bits, 32).unwrap());
    let [quantized, _] = copies(&file, four, DType::BF16, |name| expert(name) && !one(name));
    let [quantized, _] = copies(&quantized, eight, DType::BF16, one);
    let block = |entries: &[String]| {
        let mut config = config.clone();
        config["quantization"] = json!({"bits": 4, "group_size": 32});
        for name in entries {
            config["quantization"][name] = json!({"bits": 8, "group_size": 32});
        }
        config.to_string()
    };
    let parts = ["gate", "up", "down"];
    for affine in [false, true] {
        let file = if affine { &quantized } else { &file };
        // Each expert on its own in one home; stacked in another.
        let each = renamed(file, |name| at("model.", name));
        let stack = stacked(&renamed(file, |name| at("language_model.model.", name)));
        let named = |prefix: &str, under: &str| {
            parts.map(|part| format!("{prefix}layers.1.mlp.{under}.{part}_proj"))
        };
        let of_each: Vec<String> = (0..5)
            .flat_map(|expert| named("model.", &format!("experts.{expert}")))
            .collect();
        let of_stack = named("language_model.model.", "switch_mlp");
        let configs = if affine {
            [block(&of_each), block(&of_stack)]
        } else {
            [config.to_string(), config.to_string()]
        };
        // The rank that routes has one layer's experts, or none, which doesn't tell how its folder would stack them.
        for (lead, helper, has) in [(0, 1, true), (1, 0, true), (0, 1, false), (1, 0, false)] {
            let files = [&each, &stack];
            let mut lacking = files[lead].clone();
            lacking.tensors.retain(|name, _| {
                let held = name.contains(".mlp.experts.") || name.contains(".mlp.switch_mlp.");
                !held || (has && name.contains(".layers.2."))
            });
            let whole = folder("glm5-named", &configs[helper], files[helper]);
            let lead = folder("glm5-lead", &configs[lead], &lacking);
            let (want, (got, served)) = if affine {
                (says!(&whole.0, Affine), two_say!(Affine, &lead.0, &whole.0))
            } else {
                (says!(&whole.0, Dense), two_say!(Dense, &lead.0, &whole.0))
            };
            assert_eq!(got.unwrap(), want, "affine {affine}, {helper} serves");
            assert!(served.unwrap().answered > 0);
        }
    }
}

/// A copy of one expert and the model's other weights, whose folder's other experts another rank has: every matrix reads as it did,
/// whatever says its numbers.
#[test]
fn a_copy_with_weights_keeps_every_matrixs_numbers() {
    let (file, config) = wide();
    let own = |name: &str| name.contains(".layers.1.mlp.experts.3.");
    let [four, eight] = [4, 8].map(|bits| AffineParams::new(bits, 32).unwrap());
    let others = |name: &str| {
        !own(name) && (name.contains(".mlp.experts.") || name.contains(".shared_experts."))
    };
    let [quantized, _] = copies(&file, four, DType::BF16, others);
    let [quantized, _] = copies(&quantized, eight, DType::BF16, own);
    let mut said = config.clone();
    said["quantization"] = json!({"bits": 4, "group_size": 32});
    for part in ["gate", "up", "down"] {
        let name = format!("model.language_model.layers.1.mlp.experts.3.{part}_proj");
        said["quantization"][name] = json!({"bits": 8, "group_size": 32});
    }
    // Its numbers by its config, or by its tensors' shapes alone.
    for config in [said, config] {
        let whole = folder("glm5-mixed", &config.to_string(), &quantized);
        let want = says!(&whole.0, Affine);
        let tensors = Checkpoint::read(&whole.0).unwrap();
        let opened = Tensors::new(&whole.0, &tensors).stored_as::<Affine>();
        let beside = Folder::new("glm5-with-weights");
        for encoding in ["plain", "paletted"] {
            // One expert, the others alike among themselves, and all of them.
            for (tag, experts) in [
                ("one", Some(vec![[1, 3]])),
                ("two", Some(vec![[1, 2], [1, 3]])),
                ("all", None),
            ] {
                let copy = beside.0.join(format!("{encoding}-{tag}"));
                let migrate = MigrateSettings {
                    experts,
                    weights: true,
                    encoding: Some(encoding.into()),
                    ..MigrateSettings::default()
                };
                let options = ModelSettings::default();
                Glm5::migrate(&opened, &options, &migrate, &copy, None).unwrap();
                Glm5::verify(&opened, &options, &migrate, &copy).unwrap();
                let (got, _) = two_say!(Affine, &copy, &whole.0);
                assert_eq!(got.unwrap(), want, "{encoding}, {tag}");
                if tag == "all" {
                    assert_eq!(says!(&copy, Affine), want, "{encoding}");
                }
            }
        }
        // A paletted folder's own copy, whose tensors don't tell the numbers.
        let palettes = paletted(&quantized, four, others);
        if config["quantization"].is_object() {
            let whole = folder("glm5-palettes", &config.to_string(), &palettes);
            assert_eq!(says!(&whole.0, Affine), want);
        }
    }
}

/// The name of the format it visits.
struct Name;

impl<Q: rheon::FromFiles> VisitForm<Q> for Name {
    type Output = &'static str;

    fn visit(self) -> &'static str {
        Q::NAME
    }
}

/// A vision tower stored in another form than the text model neither tells its form nor is refused.
#[test]
fn what_the_text_model_never_loads_tells_nothing_of_its_form() {
    let (_, file, config) = made();
    let want = says!(&folder("glm5-text", &config, &file).0, Dense);
    let mut more = TensorFile::default();
    for tower in ["visual", "model.visual"] {
        let name = format!("{tower}.blocks.0.attn.proj.weight");
        let floats = values::bytes(DType::F32, &values::around(64, 1, 0.5));
        let desc = rheon::TensorDesc::new(DType::F32, [2, 32]);
        more.insert(name, desc, floats).unwrap();
    }
    let four = AffineParams::new(4, 32).unwrap();
    let [tower, _] = copies(&more, four, DType::BF16, |_| true);
    let mut seeing = file.clone();
    seeing.tensors.extend(tower.tensors);
    let seeing = folder("glm5-seeing", &config, &seeing);
    let tensors = Checkpoint::read(&seeing.0).unwrap();
    let opened = Tensors::new(&seeing.0, &tensors);
    let (config, _) = opened.config::<Glm5>().unwrap();
    let found = find_form::<Glm5, (Dense, Affine), _, _>(
        &opened,
        (&config, &ModelSettings::default()),
        None,
        Name,
    );
    assert_eq!(found.unwrap(), "dense");
    assert_eq!(says!(&seeing.0, Dense), want);
}

/// A copy of the whole model from a folder that keeps it elsewhere than the family's own names do, each expert on its own or stacked,
/// opens by itself; and a copy of its experts serves a folder that keeps the model in any other place.
#[test]
fn copies_open_wherever_their_folder_keeps_the_model() {
    let (_, file, config) = made();
    let want = says!(&folder("glm5-own", &config, &file).0, Dense);
    let prefixes = ["model.", "model.language_model.", "language_model.model."];
    let at = |prefix: &str, name: &str| match name.strip_prefix("model.language_model.") {
        Some(rest) => format!("{prefix}{rest}"),
        None if prefix.starts_with("language_model.") => format!("language_model.{name}"),
        None => name.into(),
    };
    for from in prefixes {
        let each = renamed(&file, |name| at(from, name));
        for (tag, stored) in [("each", each.clone()), ("stacked", stacked(&each))] {
            let case = format!("{from} {tag}");
            let whole = folder("glm5-migrated", &config, &stored);
            // Two checkpoints of one model don't share a shard's name, by which origins are told from each other.
            fs::rename(
                whole.0.join("model.safetensors"),
                whole.0.join("first.safetensors"),
            )
            .unwrap();
            let tensors = Checkpoint::read(&whole.0).unwrap();
            let opened = Tensors::new(&whole.0, &tensors).stored_as::<Dense>();
            let beside = Folder::new("glm5-elsewhere");
            let options = ModelSettings::default();
            let copied = |weights: bool| {
                let copy = beside.0.join(format!("copy-{weights}"));
                let migrate = MigrateSettings {
                    weights,
                    ..MigrateSettings::default()
                };
                Glm5::migrate(&opened, &options, &migrate, &copy, None).expect(&case);
                Glm5::verify(&opened, &options, &migrate, &copy).expect(&case);
                copy
            };
            assert_eq!(says!(&copied(true), Dense), want, "{case}");
            let sources = [copied(false).to_str().unwrap().into()];
            for to in prefixes {
                let model = folder("glm5-second", &config, &renamed(&file, |name| at(to, name)));
                let tensors = Checkpoint::read(&model.0).unwrap();
                let settings = layers()
                    .set("store.sources", Value::Array(sources.clone().into()))
                    .unwrap();
                let built = Engine::for_model::<Glm5>()
                    .with_tensors(Tensors::new(&model.0, &tensors).stored_as::<Dense>())
                    .using_backend(Backend::new())
                    .with_settings(settings.settings().unwrap())
                    .build();
                let mut ready = built.unwrap_or_else(|error| panic!("{case} beside {to}: {error}"));
                let got = picks(ready.engine(), &PROMPT, 8);
                assert!(ready.read()[0] > 0);
                ready.finish(Ok(())).unwrap();
                assert_eq!(got, want, "{case} beside {to}");
            }
        }
    }
}

/// A copy of a whole model whose config says by its stacks' names how they are quantized, one layer's otherwise than the others', opens by
/// that config: its metadata has nothing to add.
#[test]
fn a_copy_of_stacks_with_weights_goes_by_the_configs_entries_for_them() {
    let (file, mut config) = wide();
    let expert = |name: &str| name.contains(".mlp.experts.");
    let one = |name: &str| expert(name) && name.contains(".layers.1.");
    let [four, eight] = [4, 8].map(|bits| AffineParams::new(bits, 32).unwrap());
    let [quantized, _] = copies(&file, four, DType::BF16, |name| expert(name) && !one(name));
    let [quantized, _] = copies(&quantized, eight, DType::BF16, one);
    config["quantization"] = json!({"bits": 4, "group_size": 32});
    for part in ["gate", "up", "down"] {
        let name = format!("language_model.model.layers.1.mlp.switch_mlp.{part}_proj");
        config["quantization"][name] = json!({"bits": 8, "group_size": 32});
    }
    let stack = stacked(&renamed(&quantized, |name| {
        at("language_model.model.", name)
    }));
    let whole = folder("glm5-stacks", &config.to_string(), &stack);
    let want = says!(&whole.0, Affine);
    let tensors = Checkpoint::read(&whole.0).unwrap();
    let opened = Tensors::new(&whole.0, &tensors).stored_as::<Affine>();
    let beside = Folder::new("glm5-stacks-copied");
    for encoding in ["plain", "paletted"] {
        let copy = beside.0.join(encoding);
        let migrate = MigrateSettings {
            weights: true,
            encoding: Some(encoding.into()),
            ..MigrateSettings::default()
        };
        let options = ModelSettings::default();
        Glm5::migrate(&opened, &options, &migrate, &copy, None).unwrap();
        Glm5::verify(&opened, &options, &migrate, &copy).unwrap();
        assert_eq!(says!(&copy, Affine), want, "{encoding}");
        let written = Checkpoint::read(&copy).unwrap();
        assert!(written.metadata().all(BTreeMap::is_empty), "{encoding}");
    }
}

/// Product limits given in code over experts quantized in 4 bits, which the builder's coverage doesn't hold, are refused.
#[test]
fn product_limits_given_in_code_dont_cover_quantized_experts() {
    let (file, mut config) = wide();
    let four = AffineParams::new(4, 32).unwrap();
    let [quantized, _] = copies(&file, four, DType::BF16, |name| {
        name.contains(".mlp.experts.")
    });
    config["quantization"] = json!({"bits": 4, "group_size": 32});
    let made = folder("glm5-limited", &config.to_string(), &quantized);
    let tensors = Checkpoint::read(&made.0).unwrap();
    let (read, _) = Tensors::new(&made.0, &tensors).config::<Glm5>().unwrap();
    let replay = layers().change("model.profile=\"replay\"").unwrap();
    let got = Engine::for_model::<Glm5>()
        .with_tensors(Tensors::new(&made.0, &tensors).stored_as::<Affine>())
        .using_backend(Backend::new())
        .with_settings(replay.settings().unwrap())
        .override_config(limited(read))
        .build()
        .map(drop);
    let refused = got.unwrap_err().to_string();
    assert!(refused.contains("product limits don't cover"), "{refused}");
}

/// Options that guess, over a folder without a layer that guesses, migrate and verify its experts; a model run so is refused.
#[test]
fn options_that_guess_migrate_a_folder_without_a_layer_that_does() {
    let glm5 = glm5_folder();
    let tensors = Checkpoint::read(&glm5.0).unwrap();
    let opened = Tensors::new(&glm5.0, &tensors).stored_as::<Affine>();
    let options = ModelSettings {
        drafts: true,
        ..ModelSettings::default()
    };
    let (beside, migrate) = (Folder::new("glm5-drafted"), MigrateSettings::default());
    let copy = beside.0.join("copy");
    Glm5::migrate(&opened, &options, &migrate, &copy, None).unwrap();
    Glm5::verify(&opened, &options, &migrate, &copy).unwrap();

    let drafting = layers().change("model.drafts=true").unwrap();
    let got = Engine::for_model::<Glm5>()
        .with_tensors(opened)
        .using_backend(Backend::new())
        .with_settings(drafting.settings().unwrap())
        .build()
        .map(drop);
    let refused = got.unwrap_err().to_string();
    assert!(
        refused.contains("guessing without a layer that guesses"),
        "{refused}"
    );
}
