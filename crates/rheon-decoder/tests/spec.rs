//! Models described in code: their declarations, the names they give weights, and the parts they run, before anything is loaded.

use std::assert_matches;

use rheon_core::{Error, ir::Effect};
use rheon_decoder::spec::{
    AttentionSpec, Composed, Declaration, GatedSpec, GroupedSpec, HeadSizes, Layer, Name, PartKind,
    Passed, PlainSpec, Spec, TableSpec, UsedState,
};
use rheon_layers::{
    attn::{Frequencies, Scaling},
    ffn::SwigluArithmetic,
    residual::NormRounding,
};
use rheon_mixers::Attention;

/// A dense model of attention and a gated feed, as Llama is.
type Dense = Composed<Attention>;

const HIDDEN: usize = 64;

fn attention() -> AttentionSpec<GroupedSpec, (), (), (), Frequencies> {
    AttentionSpec {
        heads: HeadSizes {
            heads: 4,
            key_heads: 2,
            key: 16,
            value: 16,
            scale: 0.25,
        },
        shift: 0,
        keys: GroupedSpec::default(),
        reading: (),
        combine: (),
        norms: (),
        rotation: Frequencies {
            dim: 16,
            theta: 10_000.0,
            scaling: Scaling::None,
        },
    }
}

fn feed() -> GatedSpec {
    GatedSpec::new(128, SwigluArithmetic::DEFAULT)
}

/// Each declaration's name and its part's entry.
fn names(spec: &Spec<Dense>) -> Vec<(String, Option<String>)> {
    let each = spec
        .declarations()
        .iter()
        .map(|declaration| match declaration {
            Declaration::TokenMixer(declared) => (&declared.name, &declared.entry),
            Declaration::Feed(declared) => (&declared.name, &declared.entry),
            Declaration::Experts(declared) => (&declared.name, &declared.entry),
            Declaration::Tokens(declared) => (&declared.name, &declared.entry),
            Declaration::Records(declared) => (&declared.name, &None),
        });
    let path = |name: &Name| name.path.clone();
    each.map(|(name, entry)| (path(name), entry.as_ref().map(path)))
        .collect()
}

#[test]
fn an_ordinary_model_declares_each_layers_weights_and_runs_each_once() {
    let spec = Spec::<Dense>::new(HIDDEN)
        .joins(PlainSpec {
            eps: 1e-6,
            rounding: NormRounding::Twice,
        })
        .layers(3, |layer| {
            layer
                .token_mixer(attention(), "self_attn")
                .after("input_layernorm");
            layer.feed(feed(), "mlp").after("post_attention_layernorm");
        })
        .last("norm")
        .within("model");

    // A declaration a part, named under its layer, with its entry's norm.
    assert_eq!(spec.declarations().len(), 6);
    assert_eq!(
        names(&spec)[2..4],
        [
            (
                "layers.1.self_attn".into(),
                Some("layers.1.input_layernorm".into())
            ),
            (
                "layers.1.mlp".into(),
                Some("layers.1.post_attention_layernorm".into())
            ),
        ]
    );

    // Each runs once, in order, its states by default and passing nothing.
    let runs = spec.runs();
    assert_eq!(runs.len(), 6);
    assert!(
        runs.iter()
            .enumerate()
            .all(|(at, run)| run.part.at() as usize == at)
    );
    assert!(
        runs.iter()
            .all(|run| run.states.is_none() && run.passed == Passed::default())
    );
    assert_eq!(
        (spec.last_name(), spec.prefix()),
        (Some("norm"), Some("model"))
    );
}

#[test]
fn layers_declared_once_run_twice_share_their_weights_and_not_their_states() {
    // Ouro's shape: two layers of attention and a feed, run in two passes.
    let mut spec = Spec::<Dense>::new(HIDDEN);
    let layers = spec.declare_layers(2, |layer| {
        layer
            .token_mixer(attention(), "self_attn")
            .after("input_layernorm");
        layer.feed(feed(), "mlp").after("post_attention_layernorm");
    });
    assert!(spec.runs().is_empty(), "declared, not run");
    for _ in 0..2 {
        spec.run(&layers).unwrap();
    }

    // Four declarations, eight runs: each declaration twice, the second pass the first's again.
    assert_eq!(spec.declarations().len(), 4);
    let runs = spec.runs();
    assert_eq!(runs.len(), 8);
    let at = |run: usize| runs[run].part.at();
    assert!((0..4).all(|run| at(run) == at(run + 4)));

    // Every mixer's run has its states by default, a state of its own, pass after pass.
    let mixers = runs
        .iter()
        .filter(|run| run.part.kind() == PartKind::TokenMixer);
    assert!(mixers.clone().count() == 4 && mixers.into_iter().all(|run| run.states.is_none()));
}

#[test]
fn what_a_layer_names_its_parts_use_and_pass_is_kept_by_every_run_of_it() {
    // A layer whose mixer reads a state and writes a value, both named, and whose feed is declared plainly.
    let reads = vec![UsedState::named("keys", Effect::ReadsKept)];
    let writes = Passed {
        reads: Vec::new(),
        writes: vec!["picks".into()],
    };
    let mut spec = Spec::<Dense>::new(HIDDEN).layers(1, |layer| {
        layer
            .token_mixer(attention(), "self_attn")
            .after("input_layernorm")
            .uses(reads.clone())
            .passes(writes.clone());
        layer.feed(feed(), "mlp").after("post_attention_layernorm");
    });
    let layers = spec.declare_layers(1, |layer| {
        layer
            .token_mixer(attention(), "self_attn")
            .after("input_layernorm")
            .uses(reads.clone())
            .passes(writes.clone());
    });
    spec.run(&layers).unwrap();
    spec.run(&layers).unwrap();

    // Run by `layers` and by `run`, again and again, each mixer's run uses and passes what its layer named.
    let runs = spec.runs();
    assert_eq!(runs.len(), 4);
    for at in [0, 2, 3] {
        assert_eq!(
            (&runs[at].states, &runs[at].passed),
            (&Some(reads.clone()), &writes)
        );
    }
    assert_eq!(
        (&runs[1].states, &runs[1].passed),
        (&None, &Passed::default())
    );
    assert_eq!(layers[0].runs(), &runs[2..3]);
}

#[test]
fn declarations_of_equal_pieces_stay_apart() {
    let mut spec = Spec::<Dense>::new(HIDDEN);
    let first = spec.declare_token_mixer(attention(), "a", "a_norm");
    let second = spec.declare_token_mixer(attention(), "b", "b_norm");
    assert_ne!(first, second);

    // Equal descriptions, two declarations, each run as itself.
    let [Declaration::TokenMixer(a), Declaration::TokenMixer(b)] = spec.declarations() else {
        panic!("two mixers");
    };
    assert_eq!(a.piece, b.piece);
    spec.run_part(first, None, Passed::default()).unwrap();
    spec.run_part(second, None, Passed::default()).unwrap();
    spec.run_part(first, None, Passed::default()).unwrap();
    let at: Vec<_> = spec.runs().iter().map(|run| run.part.at()).collect();
    assert_eq!(at, [first.at(), second.at(), first.at()]);
}

#[test]
fn a_part_run_alone_keeps_the_states_and_values_it_is_given() {
    let mut spec = Spec::<Dense>::new(HIDDEN);
    let mixer = spec.declare_token_mixer(attention(), "self_attn", "input_layernorm");
    let feed = spec.declare_feed(feed(), "mlp", "post_attention_layernorm");

    // A mixer reading another part's state and writing a value; a feed reading it, as Gemma's per-layer input would be read, which
    // resolving refuses.
    let read = vec![UsedState::named("keys", Effect::ReadsKept)];
    let writes = Passed {
        reads: Vec::new(),
        writes: vec!["input".into()],
    };
    let reads = Passed {
        reads: vec!["input".into()],
        writes: Vec::new(),
    };
    spec.run_part(mixer, Some(read.clone()), writes.clone())
        .unwrap();
    spec.run_part(feed, None, reads.clone()).unwrap();
    let runs = spec.runs();
    assert_eq!((&runs[0].states, &runs[0].passed), (&Some(read), &writes));
    assert_eq!((&runs[1].states, &runs[1].passed), (&None, &reads));
}

#[test]
fn layers_declared_in_groups_are_numbered_on() {
    let ordinary = |layer: &mut Layer<'_, Dense>| {
        layer
            .token_mixer(attention(), "self_attn")
            .after("input_layernorm");
    };
    let mut spec = Spec::<Dense>::new(HIDDEN)
        .layers(1, ordinary)
        .layers(1, ordinary);
    let shared = spec.declare_layers(1, ordinary);
    spec.run(&shared).unwrap();

    let names: Vec<_> = names(&spec).into_iter().map(|(name, _)| name).collect();
    assert_eq!(
        names,
        [
            "layers.0.self_attn",
            "layers.1.self_attn",
            "layers.2.self_attn"
        ]
    );
}

#[test]
fn ends_keep_both_names_tied_or_not_and_a_head_may_be_from_the_root() {
    // Llama's: an embedding under the prefix, a head at the root, one matrix under either.
    let ends = TableSpec {
        vocab: 32,
        logits: None,
        embedding: Name::under("embed_tokens"),
        head: Name::root("lm_head"),
        tied: true,
    };
    let spec = Spec::<Dense>::new(HIDDEN)
        .ends(ends.clone())
        .within("model");
    let kept = spec.ends_of().unwrap();
    assert_eq!(kept, &ends);
    assert!(!kept.embedding.from_root && kept.head.from_root);
}

#[test]
fn a_declaration_of_another_spec_is_refused() {
    let mut own = Spec::<Dense>::new(HIDDEN);
    let mut other = Spec::<Dense>::new(HIDDEN);
    let foreign = other.declare_token_mixer(attention(), "self_attn", "input_layernorm");
    let layers = other.declare_layers(1, |layer| {
        layer.feed(feed(), "mlp");
    });

    assert_matches!(
        own.run_part(foreign, None, Passed::default()),
        Err(Error::Request(_))
    );
    assert_matches!(own.run(&layers), Err(Error::Request(_)));
    assert!(own.runs().is_empty(), "nothing run");
}
