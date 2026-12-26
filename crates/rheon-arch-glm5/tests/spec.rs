//! GLM-5's spec on the CPU: the tensors it names and reads; its experts' keys, names, settings and weights, and catalogs of whole,
//! partial and stacked checkpoints, with or without layers that guess, guessing or not; what it refuses; and ranks compare it by what it
//! computes, not by where its tensors are.

use std::{
    assert_matches,
    borrow::Cow,
    collections::BTreeSet,
    mem,
    sync::{Arc, Mutex, PoisonError},
};

use rheon_arch_glm5::{
    AttentionKind::{self, Delta, Latent},
    Choices, Config, ConfigError,
    FeedForwardKind::{self, Dense as DenseFeed, Experts},
    HOME, LayoutError,
    spec::{self, Glm5Choices},
    testing::{
        EXPERTS, HIDDEN, add, lacks,
        loaded::{Routed, SLOTS, Store, config, drafting},
        weights,
    },
};
use rheon_backend_cpu::Backend;
use rheon_core::records::RecordError;
use rheon_core::{
    DType, Dense, ExpertArithmetic, ExpertCatalog, ExpertKey, LayerNames, Profile,
    RecordArithmetic, Result, TensorFile, TensorSource, TensorView,
};
use rheon_decoder::spec::{
    self as described, ComparedChoices as _, Difference, InMemory, Resolved, agree,
};
use rheon_experts::{Home, OnDemand, SourceReader};
use rheon_layers::ffn::SwigluParams;
use rheon_testing::cause;

/// The prefix of the text model's tensors, as [`HOME`] has it, without its last dot.
const PREFIX: &str = "model.language_model";

/// The tensors that loading reads but that no description names, as they aren't matrices or norms: delta attention's decays and their
/// biases, the index's key norm's bias and its pooling's gate and offsets, and the bias a router picks by.
const RAW: [&str; 6] = [
    ".A_log",
    ".dt_bias",
    ".k_norm.bias",
    ".index_kpool_compress_gate",
    ".index_kpool_compress_ape",
    ".e_score_correction_bias",
];

/// A source that notes every name asked of it.
struct Noted<'a> {
    source: &'a TensorFile,
    asked: Mutex<BTreeSet<String>>,
}

impl<'a> Noted<'a> {
    fn new(source: &'a TensorFile) -> Self {
        Self {
            source,
            asked: Mutex::default(),
        }
    }

    fn note(&self, name: &str) {
        let mut asked = self.asked.lock().unwrap_or_else(PoisonError::into_inner);
        asked.insert(name.to_owned());
    }

    /// What was asked of it, and nothing since.
    fn asked(&self) -> BTreeSet<String> {
        let mut asked = self.asked.lock().unwrap_or_else(PoisonError::into_inner);
        mem::take(&mut asked)
    }
}

impl TensorSource for Noted<'_> {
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

/// The made-up model's weights, with a dense layer that guesses if `config`'s is dense: a dense layer of its own under `mlp`.
fn weights_of(config: &Config) -> TensorFile {
    let mut w = weights();
    if config.drafts.first().map(|&(_, feed)| feed) == Some(DenseFeed) {
        let mlp = format!("{PREFIX}.layers.{}.mlp", config.layers.len());
        let inner = config.intermediate;
        for (proj, shape) in [
            ("gate", [inner, HIDDEN]),
            ("up", [inner, HIDDEN]),
            ("down", [HIDDEN, inner]),
        ] {
            add(&mut w, &format!("{mlp}.{proj}_proj.weight"), &shape);
        }
    }
    w
}

/// The routed experts of `weights`, a model of `config`'s, as its spec's records catalog them, and a store that loads them as they are
/// asked for.
fn experts(config: &Config, weights: &TensorFile) -> (Arc<ExpertCatalog<Routed>>, Store<Backend>) {
    let catalog = Arc::new(spec::catalog(config, &Dense, weights).unwrap());
    let reader = SourceReader::new(Arc::clone(&catalog), weights.clone());
    let store = OnDemand::new(Arc::new(Backend::new()), SLOTS, reader).unwrap();
    (catalog, store)
}

/// The model of `config`, built of its spec from `weights` on the CPU.
fn built(
    config: &Config,
    weights: &TensorFile,
) -> Result<spec::Glm5<Backend, Dense, Store<Backend>>> {
    let resolved = spec::spec(config, HOME)?.resolve()?;
    let experts = experts(config, weights);
    described::build_with(resolved, Arc::new(Backend::new()), &Dense, weights, experts)
}

/// The made-up model's configs: without layers that guess; with one, with experts or dense, guessing or not; and without shared
/// experts. Each in both profiles.
fn configs() -> Vec<(&'static str, Config)> {
    let guessing = |config: Config| Config {
        guessing: true,
        ..config
    };
    let dense_draft = Config {
        drafts: vec![(Latent, DenseFeed)],
        ..drafting(DType::F32)
    };
    let unshared = Config {
        shared_experts: 0,
        ..drafting(DType::F32)
    };
    let configs = [
        ("no draft", config(DType::F32)),
        ("draft", drafting(DType::F32)),
        ("guessing", guessing(drafting(DType::F32))),
        ("dense draft", dense_draft.clone()),
        ("dense guessing", guessing(dense_draft)),
        ("unshared guessing", guessing(unshared)),
    ];
    let profiles = [Profile::Native, Profile::Replay];
    (configs.into_iter())
        .flat_map(|(what, config)| {
            profiles.map(|profile| (what, config.clone().with_profile(profile)))
        })
        .collect()
}

/// `name` without the `.weight` of a matrix or a norm.
fn matrix(name: &str) -> &str {
    name.strip_suffix(".weight").unwrap_or(name)
}

#[test]
fn loading_reads_the_matrices_it_names_and_raw_tensors_alone() {
    for (what, config) in configs() {
        let weights = weights_of(&config);
        let resolved = spec::spec(&config, HOME).unwrap().resolve().unwrap();

        // Loading it, the routers too, reads each matrix and norm it names, and nothing else but raw tensors.
        let noted = Noted::new(&weights);
        let on = Arc::new(Backend::new()).into();
        described::load(&resolved, &on, &Dense, &noted, &InMemory).unwrap();
        resolved.each_router(&Dense, &noted, |_, _| Ok(())).unwrap();
        let (raw, matrices): (BTreeSet<String>, BTreeSet<String>) =
            (noted.asked().into_iter()).partition(|name| RAW.iter().any(|raw| name.ends_with(raw)));
        let matrices: BTreeSet<String> = (matrices.iter())
            .map(|name| matrix(name).to_owned())
            .collect();
        assert_eq!(resolved.names(), matrices, "{what}");
        assert!(!raw.is_empty(), "{what}");

        // From a home without a prefix, its names are the same from the root, the head's as it is.
        let root = Home::new("", HOME.head);
        let names = spec::spec(&config, root)
            .unwrap()
            .resolve()
            .unwrap()
            .names();
        let unprefixed: BTreeSet<String> = (matrices.iter())
            .map(|name| {
                name.strip_prefix(&format!("{PREFIX}."))
                    .unwrap_or(name)
                    .to_owned()
            })
            .collect();
        assert_eq!(names, unprefixed, "{what}");
        assert!(names.contains(HOME.head), "{what}");
    }
}

#[test]
fn a_layer_that_guesses_may_lack_its_experts_unless_it_guesses() {
    let weights = without(|name| name.contains("layers.3.mlp.experts."));

    // Not guessing, it builds without them.
    let config = drafting(DType::F32);
    built(&config, &weights).unwrap();

    // Guessing, it refuses.
    let config = Config {
        guessing: true,
        ..config
    };
    let refused = built(&config, &weights).map(drop).unwrap_err();
    assert_matches!(cause(&refused), RecordError::MissingLayer { layer: 3 });
}

/// The matrices of each layer's routed experts, as the authors name them: each layer with experts, of the trunk and the layers that
/// guess after it, numbered as the layer is, those of the layers that guess optional.
fn expert_names(config: &Config) -> Vec<LayerNames> {
    let trunk = config.layers.iter().map(|&(_, feed)| (feed, false));
    let drafts = config.drafts.iter().map(|&(_, feed)| (feed, true));
    let numbered = (0u16..).zip(trunk.chain(drafts));
    numbered
        .filter(|(_, (feed, _))| *feed == Experts)
        .map(|(layer, (_, optional))| {
            let experts = (0..EXPERTS)
                .map(|e| {
                    let name = format!("{PREFIX}.layers.{layer}.mlp.experts.{e}");
                    ["gate", "up", "down"]
                        .map(|p| format!("{name}.{p}_proj"))
                        .into()
                })
                .collect();
            let inner = config.expert_intermediate;
            LayerNames {
                layer,
                experts,
                shapes: vec![
                    [inner, config.hidden],
                    [inner, config.hidden],
                    [config.hidden, inner],
                ],
                optional,
            }
        })
        .collect()
}

/// Experts' keys, names and settings, the weights their records use, and whether they run: those of `records` whatever the model
/// guesses, and of `spec`, which runs the layer that guesses' only where it guesses.
fn same_experts(what: &str, config: &Config) {
    let records = spec::records(config, HOME).unwrap().resolve().unwrap();
    let running = spec::spec(config, HOME).unwrap().resolve().unwrap();
    let want = expert_names(config);
    let weights = [RecordArithmetic::from(Choices::new(config).swiglu())];

    for resolved in [&records, &running] {
        assert_eq!(resolved.layer_names().unwrap(), want, "{what}");
        let parts = resolved.experts().unwrap();
        for ((names, params), want) in parts.iter().zip(&want) {
            assert_eq!(names, want, "{what}");
            assert_eq!(*params, config.swiglu(config.expert_intermediate), "{what}");
            let got = ExpertArithmetic::<Routed>::expert_arithmetic(resolved, want.layer);
            assert_eq!(got, weights, "{what}");
        }
    }

    // The trunk's experts run; the layers that guess' only where the model guesses, and never in its records.
    for layer in &want {
        let trunk = usize::from(layer.layer) < config.layers.len();
        assert_eq!(
            running.runs_experts(layer.layer),
            trunk || config.guessing,
            "{what}"
        );
        assert_eq!(records.runs_experts(layer.layer), trunk, "{what}");
    }
    assert!(records.draft().is_none(), "{what}");
}

#[test]
fn its_experts_are_named_and_set_as_the_authors_have_them() {
    for (what, config) in configs() {
        same_experts(what, &config);
    }

    // Layers that guess that the model can't run, numbered as they are whatever lies between them; it runs none of them.
    let several = Config {
        drafts: vec![
            (Latent, Experts),
            (Delta, DenseFeed),
            (Latent, Experts),
            (Delta, Experts),
        ],
        ..drafting(DType::F32)
    };
    same_experts("several", &several);
    let records = spec::records(&several, HOME).unwrap().resolve().unwrap();
    let keys: Vec<u16> = (records.layer_names().unwrap().iter())
        .map(|layer| layer.layer)
        .collect();
    assert_eq!(keys, [1, 2, 3, 5, 6]);
    let delta = Config {
        drafts: vec![(Delta, Experts)],
        ..several
    };
    same_experts("delta", &delta);
}

#[test]
fn it_refuses_layers_that_guess_that_it_cannot_run() {
    let guessing = |drafts: Vec<(AttentionKind, FeedForwardKind)>| Config {
        drafts,
        guessing: true,
        ..drafting(DType::F32)
    };
    let refused = |config: &Config| spec::spec(config, HOME).map(drop).unwrap_err();

    // None, one of delta attention, and two.
    let none = guessing(vec![]);
    assert_matches!(cause(&refused(&none)), ConfigError::MissingDraft);
    let delta = guessing(vec![(Delta, Experts)]);
    assert_matches!(cause(&refused(&delta)), LayoutError::DeltaDraft);
    let two = guessing(vec![(Latent, Experts), (Latent, Experts)]);
    assert_matches!(cause(&refused(&two)), LayoutError::Multiple { count: 2 });

    for config in [none, delta, two] {
        // Its records don't guess, so whatever the layers that guess are, they are taken.
        spec::records(&config, HOME).unwrap().resolve().unwrap();
    }
}

/// The keys of the experts of layers 1 to 3 that `held` holds: all of a layer's where it names none for it, else those it names.
fn keys(held: [Option<&[u16]>; 3]) -> Vec<ExpertKey> {
    let layers = (1..).zip(held);
    let experts =
        |held: Option<&[u16]>| held.map_or_else(|| (0..EXPERTS).collect(), <[u16]>::to_vec);
    layers
        .flat_map(|(layer, held)| {
            experts(held)
                .into_iter()
                .map(move |expert| ExpertKey { layer, expert })
        })
        .collect()
}

/// The layers of a catalog, each with its count of experts, as declared, and its settings.
fn layers(catalog: &ExpertCatalog<Routed>) -> Vec<(u16, usize, SwigluParams)> {
    (catalog.layers())
        .map(|(layer, experts)| (layer, experts.count(), *experts.params()))
        .collect()
}

/// Fails unless `catalog`, of a checkpoint that holds what `held` says, has the layers of `whole`, the catalog of the whole
/// checkpoint, but layer 3 where it holds none of it, and only the experts `held` holds, each of its three matrices and laid out as in
/// `whole`.
fn holds(
    what: &str,
    catalog: &ExpertCatalog<Routed>,
    whole: &ExpertCatalog<Routed>,
    config: &Config,
    held: [Option<&[u16]>; 3],
) {
    let absent = held[2] == Some(&[][..]);
    let want: Vec<_> = (layers(whole).into_iter())
        .filter(|&(layer, ..)| !(absent && layer == 3))
        .collect();
    assert_eq!(layers(catalog), want, "{what}");

    let names = expert_names(config);
    let tensors = |key: ExpertKey| {
        let layer = names.iter().find(|names| names.layer == key.layer).unwrap();
        let matrices = &layer.experts[usize::from(key.expert)];
        (matrices.iter())
            .map(|matrix| format!("{matrix}.weight"))
            .collect::<Vec<_>>()
    };
    let keys = keys(held);
    assert_eq!(catalog.keys().collect::<Vec<_>>(), keys, "{what}");
    for key in keys {
        assert_eq!(
            catalog.tensors(key).unwrap(),
            tensors(key),
            "{what}: {key:?}"
        );
        let laid = catalog.layout(key).unwrap();
        assert!(laid == whole.layout(key).unwrap(), "{what}: {key:?}");
    }
}

/// The made-up weights without those `lacks` names.
fn without(lacks: impl Fn(&str) -> bool) -> TensorFile {
    let mut weights = weights();
    weights.tensors.retain(|name, _| !lacks(name));
    weights
}

#[test]
fn its_catalogs_hold_the_experts_of_whole_and_partial_checkpoints() {
    let config = drafting(DType::F32);
    let lacking = |layer: usize, held: &[u16]| {
        let held: Vec<usize> = held.iter().copied().map(usize::from).collect();
        move |name: &str| lacks(name, layer, &held)
    };

    // Whole, and as ranks that split the experts hold them: the layer that guesses' too, or all of it, or none, or a part of it.
    let parts: [(TensorFile, [Option<&[u16]>; 3]); 6] = [
        (without(|_| false), [None, None, None]),
        (
            without(|name| {
                lacking(1, &[0, 4])(name) || lacking(2, &[])(name) || lacking(3, &[2])(name)
            }),
            [Some(&[0, 4]), Some(&[]), Some(&[2])],
        ),
        (
            without(|name| lacking(1, &[1, 2, 3])(name) || lacking(3, &[0, 1])(name)),
            [Some(&[1, 2, 3]), None, Some(&[0, 1])],
        ),
        (
            without(|name| {
                lacking(1, &[])(name) || lacking(2, &[0, 3])(name) || lacking(3, &[3, 4])(name)
            }),
            [Some(&[]), Some(&[0, 3]), Some(&[3, 4])],
        ),
        (
            without(|name| name.contains("layers.3.") || lacking(1, &[0])(name)),
            [Some(&[0]), None, Some(&[])],
        ),
        (
            without(|name| lacking(3, &[1, 2, 4])(name)),
            [None, None, Some(&[1, 2, 4])],
        ),
    ];
    let whole = spec::catalog(&config, &Dense, &parts[0].0).unwrap();
    assert_eq!(
        layers(&whole),
        [1, 2, 3].map(|layer| {
            let params = config.swiglu(config.expert_intermediate);
            (layer, usize::from(EXPERTS), params)
        })
    );
    for (at, (source, held)) in parts.iter().enumerate() {
        for guessing in [false, true] {
            let config = Config {
                guessing,
                ..config.clone()
            };
            let catalog = spec::catalog(&config, &Dense, source).unwrap();
            holds(
                &format!("part {at}, guessing {guessing}"),
                &catalog,
                &whole,
                &config,
                *held,
            );
        }
    }

    // The layer that guesses is there, or isn't at all.
    assert!(whole.layer(3).is_ok());
    let absent = spec::catalog(&config, &Dense, &parts[4].0).unwrap();
    let lacking = absent.layer(3).map(drop).unwrap_err();
    assert_matches!(cause(&lacking), RecordError::MissingLayer { layer: 3 });

    // An expert of which a checkpoint holds only some matrices is refused, in the trunk and in the layer that guesses.
    for partial in [
        "layers.1.mlp.experts.2.down_proj",
        "layers.3.mlp.experts.1.up_proj",
    ] {
        let source = without(|name| name.ends_with(&format!("{partial}.weight")));
        let why = spec::catalog(&config, &Dense, &source)
            .map(drop)
            .unwrap_err();
        assert_matches!(
            cause(&why),
            RecordError::Incomplete {
                n: 2,
                expected: 3,
                ..
            }
        );
    }
}

#[cfg(unix)]
#[test]
fn its_catalogs_hold_the_experts_stacked_as_mlx_stacks_them() {
    use rheon::testing::forms::stacked;
    use rheon_experts::{Stacked, Stacks};

    let config = drafting(DType::F32);
    let source = Stacked {
        source: stacked(&weights()),
        stacks: Stacks::new("experts", "switch_mlp"),
    };
    let got = spec::catalog(&config, &Dense, &source).unwrap();
    let want = spec::catalog(&config, &Dense, &weights()).unwrap();
    assert_eq!(layers(&got), layers(&want));
    assert_eq!(got.layers().count(), 3);
    assert_eq!(
        got.keys().collect::<Vec<_>>(),
        want.keys().collect::<Vec<_>>()
    );
    for key in want.keys() {
        assert!(
            got.layout(key).unwrap() == want.layout(key).unwrap(),
            "{key:?}"
        );
    }
}

#[test]
fn ranks_compare_what_it_computes_not_where_its_tensors_are() {
    let compared = |config: &Config, home: Home| {
        let resolved: Resolved<Glm5Choices> = spec::spec(config, home).unwrap().resolve().unwrap();
        Glm5Choices::compared(&resolved)
    };
    let config = Config {
        guessing: true,
        ..drafting(DType::F32)
    };
    let here = compared(&config, HOME);
    agree(&here, &compared(&config, Home::new("", "lm_head"))).unwrap();

    // Another profile chooses other weights; a model that doesn't guess has its layer that guesses' experts for their records alone, after
    // its three layers' attention and what follows each.
    let native = config.clone().with_profile(Profile::Native);
    let why = agree(&here, &compared(&native, HOME)).unwrap_err();
    assert_matches!(cause(&why), Difference { path, .. } if path == "routes.route.settings.weigh.settings.normalize");
    let trunk = Config {
        guessing: false,
        ..config
    };
    let why = agree(&here, &compared(&trunk, HOME)).unwrap_err();
    assert_matches!(cause(&why), Difference { path, .. } if path == "declarations.6");
}
