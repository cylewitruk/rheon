//! GLM-5's spec held to its hand-written loader, on the CPU: the tensors it names and reads, its layout and states, its experts' keys,
//! settings and weights, and catalogs of whole, partial and stacked checkpoints are the hand loader's, with or without layers that guess,
//! guessing or not; it refuses what the hand loader refuses; and ranks compare it by what it computes, not by where its tensors are.

use std::{
    assert_matches,
    borrow::Cow,
    collections::BTreeSet,
    mem,
    sync::{Arc, Mutex, PoisonError},
};

use rheon_arch_glm5::{
    AttentionKind::{self, Delta, Latent},
    Checkpoint, Config, ConfigError,
    FeedForwardKind::{self, Dense as DenseFeed, Experts},
    Glm, HOME, LayoutError, Preset, catalog as hand_catalog, expert_names, load,
    spec::{self, Glm5Choices},
    testing::{
        HIDDEN, add, lacks,
        loaded::{Routed, SLOTS, Store, config, drafting, hand::Model as HandModel},
        weights,
    },
};
use rheon_backend_cpu::Backend;
use rheon_core::records::RecordError;
use rheon_core::{
    DType, Dense, ExpertArithmetic, ExpertCatalog, ExpertKey, Profile, Result, SequenceState as _,
    TensorFile, TensorSource, TensorView,
};
use rheon_decoder::{
    Model as _,
    spec::{self as described, ComparedChoices as _, Difference, InMemory, Resolved, agree},
};
use rheon_experts::{Home, OnDemand, SourceReader};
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

/// The routed experts of `weights`, a model of `config`'s, as the hand loader catalogs them, and a store that loads them as they are
/// asked for.
fn experts(config: &Config, weights: &TensorFile) -> (Arc<ExpertCatalog<Routed>>, Store<Backend>) {
    let catalog = Arc::new(hand_catalog(config, &Dense, weights).unwrap());
    let reader = SourceReader::new(Arc::clone(&catalog), weights.clone());
    let store = OnDemand::new(Arc::new(Backend::new()), SLOTS, reader).unwrap();
    (catalog, store)
}

/// The model of `config`, loaded by hand from `weights` on the CPU, and the names it read of them.
fn by_hand(
    config: &Config,
    weights: &TensorFile,
) -> Result<(HandModel<Backend>, BTreeSet<String>)> {
    let noted = Noted::new(weights);
    let source = Checkpoint {
        format: &Dense,
        tensors: &noted,
    };
    let experts = experts(config, weights);
    let model =
        load::<_, Preset<Dense>, _>(Arc::new(Backend::new()), config.clone(), source, experts)?;
    Ok((model, noted.asked()))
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
fn it_names_the_matrices_the_hand_loader_reads_and_reads_what_it_reads() {
    for (what, config) in configs() {
        let weights = weights_of(&config);
        let (_, asked) = by_hand(&config, &weights).unwrap();
        let resolved = spec::spec(&config, HOME).unwrap().resolve().unwrap();

        // Every matrix and norm it names, the hand loader reads; and it reads nothing else that isn't raw.
        let matrices: BTreeSet<String> = (asked.iter())
            .filter(|name| !RAW.iter().any(|raw| name.ends_with(raw)))
            .map(|name| matrix(name).to_owned())
            .collect();
        assert_eq!(resolved.names(), matrices, "{what}");

        // Loading it reads each tensor that the hand loader does, the routers' among them, and no other.
        let noted = Noted::new(&weights);
        let on = Arc::new(Backend::new()).into();
        described::load(&resolved, &on, &Dense, &noted, &InMemory).unwrap();
        resolved.each_router(&Dense, &noted, |_, _| Ok(())).unwrap();
        assert_eq!(noted.asked(), asked, "{what}");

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
fn its_layout_and_states_are_the_hand_models() {
    type Hand = Glm<Preset<Dense>>;

    for (what, config) in configs() {
        let resolved = spec::spec(&config, HOME).unwrap().resolve().unwrap();
        assert_eq!(*resolved.layout(), Hand::layout(&config).unwrap(), "{what}");
        let draft = resolved.draft().map(|draft| draft.layout().clone());
        assert_eq!(draft, Hand::draft(&config).unwrap(), "{what}");

        // Built of its spec, a sequence keeps what the hand model's does: each state's settings, the layer that guesses' and the waiting
        // row's among them, by number.
        let weights = weights_of(&config);
        let (hand, _) = by_hand(&config, &weights).unwrap();
        let built = built(&config, &weights).unwrap();
        assert_eq!(
            built.state().unwrap().model(),
            hand.state().unwrap().model(),
            "{what}"
        );
    }
}

#[test]
fn a_layer_that_guesses_may_lack_its_experts_unless_it_guesses() {
    let weights = without(|name| name.contains("layers.3.mlp.experts."));

    // Not guessing, both build without them.
    let config = drafting(DType::F32);
    by_hand(&config, &weights).unwrap();
    built(&config, &weights).unwrap();

    // Guessing, both refuse alike.
    let config = Config {
        guessing: true,
        ..config
    };
    let hand = by_hand(&config, &weights).map(drop).unwrap_err();
    let got = built(&config, &weights).map(drop).unwrap_err();
    assert_eq!(got.to_string(), hand.to_string());
    for refused in [&got, &hand] {
        assert_matches!(cause(refused), RecordError::MissingLayer { layer: 3 });
    }
}

/// Experts' keys and settings, the weights their records use, and whether they run are the hand model's: those of `records` whatever
/// the model guesses, and of `spec`, which runs the layer that guesses' only where it guesses.
fn same_experts(what: &str, config: &Config) {
    let records = spec::records(config, HOME).unwrap().resolve().unwrap();
    let running = spec::spec(config, HOME).unwrap().resolve().unwrap();
    let want = expert_names::<Routed>(config).unwrap();

    for resolved in [&records, &running] {
        assert_eq!(resolved.layer_names().unwrap(), want, "{what}");
        let parts = resolved.experts().unwrap();
        for ((names, params), want) in parts.iter().zip(&want) {
            assert_eq!(names, want, "{what}");
            assert_eq!(*params, config.swiglu(config.expert_intermediate), "{what}");
            let got = ExpertArithmetic::<Routed>::expert_arithmetic(resolved, want.layer);
            let hand = ExpertArithmetic::<Routed>::expert_arithmetic(config, want.layer);
            assert_eq!(got, hand, "{what}");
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
fn its_experts_are_the_hand_models() {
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
fn it_refuses_what_the_hand_model_refuses() {
    type Hand = Glm<Preset<Dense>>;

    let guessing = |drafts: Vec<(AttentionKind, FeedForwardKind)>| Config {
        drafts,
        guessing: true,
        ..drafting(DType::F32)
    };
    let refused = |config: &Config| {
        let hand = (config.validate().map_err(ConfigError::into_execution))
            .and_then(|()| Hand::draft(config))
            .map(drop)
            .unwrap_err();
        let got = spec::spec(config, HOME).map(drop).unwrap_err();
        assert_eq!(got.to_string(), hand.to_string());
        got
    };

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

/// Whether two catalogs have the same layers, each of the same settings, and the same experts, each laid out alike and of the same
/// tensors.
fn same(got: &ExpertCatalog<Routed>, want: &ExpertCatalog<Routed>) -> bool {
    let layers = |c: &ExpertCatalog<Routed>| {
        (c.layers())
            .map(|(layer, experts)| (layer, experts.count(), *experts.params()))
            .collect::<Vec<_>>()
    };
    let keys = |c: &ExpertCatalog<Routed>| c.keys().collect::<Vec<ExpertKey>>();
    layers(got) == layers(want)
        && keys(got) == keys(want)
        && keys(want).into_iter().all(|key| {
            got.layout(key).unwrap() == want.layout(key).unwrap()
                && got.tensors(key).unwrap() == want.tensors(key).unwrap()
        })
}

/// The spec's catalog of `source` and the hand loader's: both, or why both failed alike.
fn catalogs(config: &Config, source: &impl TensorSource) -> Result<[ExpertCatalog<Routed>; 2]> {
    let got = spec::catalog(config, &Dense, source);
    let want = hand_catalog::<Routed>(config, &Dense, source);
    match (got, want) {
        (Ok(got), Ok(want)) => Ok([got, want]),
        (Err(got), Err(want)) => {
            assert_eq!(got.to_string(), want.to_string());
            Err(got)
        }
        (got, want) => panic!("{:?} against {:?}", got.map(drop), want.map(drop)),
    }
}

/// The made-up weights without those `lacks` names.
fn without(lacks: impl Fn(&str) -> bool) -> TensorFile {
    let mut weights = weights();
    weights.tensors.retain(|name, _| !lacks(name));
    weights
}

#[test]
fn its_catalogs_are_the_hand_ones_of_whole_and_partial_checkpoints() {
    let config = drafting(DType::F32);

    // Whole, and as ranks that split the experts hold them: the layer that guesses' too, or all of it, or none, or a part of it.
    let parts = [
        without(|_| false),
        without(|name| lacks(name, 1, &[0, 4]) || lacks(name, 2, &[]) || lacks(name, 3, &[2])),
        without(|name| lacks(name, 1, &[1, 2, 3]) || lacks(name, 3, &[0, 1])),
        without(|name| lacks(name, 1, &[]) || lacks(name, 2, &[0, 3]) || lacks(name, 3, &[3, 4])),
        without(|name| name.contains("layers.3.") || lacks(name, 1, &[0])),
        without(|name| lacks(name, 3, &[1, 2, 4])),
    ];
    for (at, source) in parts.iter().enumerate() {
        for guessing in [false, true] {
            let config = Config {
                guessing,
                ..config.clone()
            };
            let [got, want] = catalogs(&config, source).unwrap();
            assert!(same(&got, &want), "part {at}, guessing {guessing}");
        }
    }
    // The layer that guesses is there whole, or isn't at all.
    let [whole, _] = catalogs(&config, &parts[0]).unwrap();
    assert!(whole.layer(3).is_ok());
    let [absent, _] = catalogs(&config, &parts[4]).unwrap();
    let lacking = absent.layer(3).map(drop).unwrap_err();
    assert_matches!(cause(&lacking), RecordError::MissingLayer { layer: 3 });

    // An expert of which a checkpoint holds only some matrices is refused, in the trunk and in the layer that guesses.
    for partial in [
        "layers.1.mlp.experts.2.down_proj",
        "layers.3.mlp.experts.1.up_proj",
    ] {
        let source = without(|name| name.ends_with(&format!("{partial}.weight")));
        let why = catalogs(&config, &source).map(drop).unwrap_err();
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
fn its_catalogs_are_the_hand_ones_of_experts_stacked_as_mlx_stacks_them() {
    use rheon::testing::forms::stacked;
    use rheon_experts::{Stacked, Stacks};

    let config = drafting(DType::F32);
    let source = Stacked {
        source: stacked(&weights()),
        stacks: Stacks::new("experts", "switch_mlp"),
    };
    let [got, want] = catalogs(&config, &source).unwrap();
    assert!(same(&got, &want));
    assert_eq!(got.layers().count(), 3);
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
