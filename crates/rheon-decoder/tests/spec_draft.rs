//! A layer that guesses, described: laid out after the trunk, its declarations apart, the matrices it names under a name from the root,
//! and the three walks of experts: every declared part's records, run or not; the routers of every part that runs, the layer that
//! guesses' last; and the trunk's routers alone. A feed beside experts is in their sum where they weigh, by key, the layer that
//! guesses' too.

use std::{assert_matches, sync::Arc};

use rheon_core::{
    CombineOrder, DType, Dense, TensorDesc, TensorFile,
    ir::{Effect, StateUse},
};
use rheon_decoder::JoinError;
use rheon_decoder::spec::ResolveError;
use rheon_decoder::{
    DraftLayout, Gated, NGrams, NoTokens, StreamJoin, Table, Uses, Work,
    spec::{
        AttentionSpec, Composed, ExpertsSpec, GatedSpec, GatedStreamsSpec, GroupedSpec, HeadSizes,
        HostRouter, NGramsSpec, Name, OfScoresSpec, PlainSpec, RouteSpec, RoutedExperts,
        RoutesSpec, Running, Spec, StreamJoinSpec, TableSpec, UsedState,
    },
};
use rheon_layers::{
    attn::{Frequencies, Scaling},
    embed::NGramHash,
    ffn::{PickWeight, SwigluArithmetic},
    moe::{Best, Normalize, OfScores, Parted, Softmax, Swiglu},
    residual::{GatedStreams, NormRounding, Plain},
};
use rheon_mixers::Attention;
use rheon_testing::cause;
use rheon_testing::values;

/// Attention, a gated feed, gated streams, a join of streams, and SwiGLU experts.
type Guessing = Composed<
    Attention,
    Gated,
    GatedStreams,
    Table,
    NoTokens,
    StreamJoin,
    RoutedExperts<Swiglu, Parted<Softmax, Best, OfScores>>,
>;

const HIDDEN: usize = 8;
const EXPERTS: usize = 4;

/// Attention whose rows are turned `shift` places past their own.
fn attention(shift: usize) -> AttentionSpec<GroupedSpec, (), (), (), Frequencies> {
    AttentionSpec {
        heads: HeadSizes {
            heads: 2,
            key_heads: 1,
            key: 4,
            value: 4,
            scale: 0.5,
        },
        shift,
        keys: GroupedSpec::default(),
        reading: (),
        combine: (),
        norms: (),
        rotation: Frequencies {
            dim: 4,
            theta: 10_000.0,
            scaling: Scaling::None,
        },
    }
}

fn experts() -> ExpertsSpec<GatedSpec> {
    ExpertsSpec::new(GatedSpec::new(16, SwigluArithmetic::DEFAULT))
}

/// Attention, a gated feed, plain residuals, n-grams and a join of streams.
type Tokened = Composed<Attention, Gated, Plain, Table, NGrams, StreamJoin>;

fn ends() -> TableSpec {
    TableSpec {
        vocab: 16,
        logits: None,
        embedding: Name::under("embed_tokens"),
        head: Name::root("lm_head"),
        tied: false,
    }
}

/// N-grams of three tokens, of two tables of each length, of 48 rows two wide in all.
fn ngrams() -> NGramsSpec {
    let hash = NGramHash {
        n: 3,
        tables: 2,
        multipliers: vec![3, 1_000_003, 12_345_679],
        sizes: vec![7, 11, 13, 17],
        offsets: vec![0, 7, 18, 31],
        fill: 5,
        stop: Some(5),
    };
    NGramsSpec::new(hash, [48, 2], [4, 3], 1, 1e-5)
}

fn routes() -> RoutesSpec<RouteSpec<OfScoresSpec>> {
    RoutesSpec {
        experts: EXPERTS,
        top: 2,
        route: RouteSpec {
            rounded: false,
            order: CombineOrder::ExpertId,
            weigh: OfScoresSpec {
                normalize: Normalize::Always,
                epsilon: 0.0,
                scale: 1.0,
                rounded: false,
            },
            pick: (),
        },
    }
}

/// One layer of attention and experts, under `model`, nothing said of its rows' type.
fn trunk() -> Spec<Guessing> {
    Spec::new(HIDDEN)
        .routes(routes())
        .joins(GatedStreamsSpec::new(2, 2, 1e-6))
        .ends(ends())
        .layers(1, |layer| {
            layer
                .token_mixer(attention(0), "self_attn")
                .after("attn_hyper_connection");
            (layer.experts(experts(), "mlp")).after("mlp_hyper_connection");
        })
        .last("hyper_connection_mixer")
        .within("model")
}

/// [`trunk`], and a layer that guesses under `mtp` from the root: attention over pairs and experts, numbered after the trunk's.
fn guessing() -> Spec<Guessing> {
    trunk().draft(StreamJoinSpec::new(2, 1e-6), Name::root("mtp"), |draft| {
        draft.layer("layers.0", |layer| {
            layer
                .token_mixer(attention(1), "self_attn")
                .after("attn_hyper_connection");
            (layer.experts(experts(), "mlp")).after("mlp_hyper_connection");
        });
        draft.last("hyper_connection_mixer");
    })
}

/// [`trunk`], and the layer that guesses' experts declared from the root for their records alone: what a migration takes.
fn records_only() -> Spec<Guessing> {
    let mut spec = trunk();
    spec.declare_records(experts(), Name::root("mtp.layers.0.mlp"), 1);
    spec
}

/// Made-up routers, `[experts, hidden]` in `f32`, of each of `names`.
fn routers(names: &[&str]) -> TensorFile {
    let mut file = TensorFile::default();
    for name in names {
        let made = values::around(EXPERTS * HIDDEN, name.len(), 0.5);
        let desc = TensorDesc::new(DType::F32, [EXPERTS, HIDDEN]);
        let bytes = values::bytes(DType::F32, &made);
        file.insert(format!("{name}.weight"), desc, bytes).unwrap();
    }
    file
}

#[test]
fn a_layer_that_guesses_is_laid_out_after_the_trunk_its_states_after_theirs() {
    let spec = guessing();
    assert_eq!(spec.declarations().len(), 2);
    assert_eq!(spec.draft_declarations().map(<[_]>::len), Some(2));

    let resolved = spec.resolve().unwrap();
    let writes = |state| StateUse {
        state,
        effect: Effect::Writes,
    };
    let draft = resolved.draft().unwrap();
    let want = DraftLayout {
        parts: vec![
            Work::TokenMixer(Uses::from(writes(1))),
            Work::Experts(1, None),
        ],
        waiting: 2,
    };
    assert_eq!(draft.layout(), &want);
    assert_eq!(draft.declared(), [0, 1]);
    // The trunk's parts run the trunk's declarations alone.
    assert_eq!(resolved.declared(), [0, 1]);
    assert_eq!(resolved.writers(), [0]);

    // A layer that guesses without its last merge, or whose experts are numbered as the trunk's, is refused.
    let unmerged = trunk().draft(StreamJoinSpec::new(2, 1e-6), Name::root("mtp"), |draft| {
        draft.layer("layers.0", |layer| {
            layer.token_mixer(attention(1), "self_attn").after("attn");
        });
    });
    let error = unmerged.resolve().unwrap_err();
    assert_matches!(cause::<ResolveError>(&error), ResolveError::DraftMerge);
    // Nor one that reads the past other than in its first part, over pairs: one with a token part, or a second mixer, which no plan
    // of it could run.
    let tokened = Spec::<Tokened>::new(HIDDEN)
        .joins(PlainSpec {
            eps: 1e-6,
            rounding: NormRounding::Twice,
        })
        .ends(ends())
        .layers(1, |layer| {
            layer.token_mixer(attention(0), "self_attn").after("norm");
        })
        .last("norm")
        .draft(StreamJoinSpec::new(1, 1e-6), Name::root("mtp"), |draft| {
            draft.layer("layers.0", |layer| {
                layer.tokens(ngrams(), "ple");
                layer.token_mixer(attention(1), "self_attn").after("norm");
            });
            draft.last("norm");
        });
    let error = tokened.resolve().unwrap_err();
    assert_matches!(cause::<JoinError>(&error), JoinError::Past { .. });
    let mixed = trunk().draft(StreamJoinSpec::new(2, 1e-6), Name::root("mtp"), |draft| {
        draft.layer("layers.0", |layer| {
            layer.token_mixer(attention(1), "self_attn").after("attn");
            layer.token_mixer(attention(1), "again").after("again_norm");
        });
        draft.last("hyper_connection_mixer");
    });
    let error = mixed.resolve().unwrap_err();
    assert_matches!(cause::<JoinError>(&error), JoinError::Past { .. });

    let mut twice = guessing();
    twice.declare_experts(experts(), Name::under("x"), Name::under("x_norm"), 1);
    let error = twice.resolve().unwrap_err();
    assert_matches!(
        cause::<ResolveError>(&error),
        ResolveError::Duplicate { layer: 1 }
    );
    // Experts declared for their records alone are numbered apart from the layer that guesses' too.
    let mut twice = guessing();
    twice.declare_records(experts(), Name::under("x"), 1);
    let error = twice.resolve().unwrap_err();
    assert_matches!(
        cause::<ResolveError>(&error),
        ResolveError::Duplicate { layer: 1 }
    );
}

#[test]
fn a_layer_that_guesses_uses_only_states_of_its_own() {
    // The trunk's mixer names its state; the layer that guesses' mixer uses `states`.
    let guessing = |states: Vec<UsedState>| {
        let trunk = trunk().layers(1, |layer| {
            layer
                .token_mixer(attention(0), "self_attn")
                .after("attn_hyper_connection")
                .uses([UsedState::named("keys", Effect::Writes)]);
        });
        trunk.draft(StreamJoinSpec::new(2, 1e-6), Name::root("mtp"), |draft| {
            draft.layer("layers.0", |layer| {
                layer
                    .token_mixer(attention(1), "self_attn")
                    .after("attn_hyper_connection")
                    .uses(states);
            });
            draft.last("hyper_connection_mixer");
        })
    };

    // Its own, said or by default, is laid out as by default: after the trunk's two.
    let resolved = guessing(vec![UsedState::own()]).resolve().unwrap();
    let draft = resolved.draft().unwrap();
    let want = Uses::from(StateUse {
        state: 2,
        effect: Effect::Writes,
    });
    assert_eq!(draft.layout().parts, [Work::TokenMixer(want)]);
    assert_eq!(resolved.state("keys"), Some(1));

    // The trunk's, read, or one it names and writes, are refused; so is one of its own given another way, or none.
    for states in [
        vec![UsedState::named("keys", Effect::ReadsKept)],
        vec![UsedState::named("pairs", Effect::Writes)],
    ] {
        let error = guessing(states).resolve().unwrap_err();
        assert_matches!(
            cause::<ResolveError>(&error),
            ResolveError::DraftState { part: 3 }
        );
    }
    let error = guessing(Vec::new()).resolve().unwrap_err();
    assert_matches!(cause::<JoinError>(&error), JoinError::Past { .. });
}

#[test]
fn a_layer_that_guesses_names_its_matrices_from_the_root_and_its_last_merge_injects_nothing() {
    let names = guessing().resolve().unwrap().names();

    // Its layer's, its join's and its last merge's, from the root under a prefix; its router among them.
    for name in [
        "mtp.layers.0.self_attn.q_proj",
        "mtp.layers.0.attn_hyper_connection.block_inject_weight",
        "mtp.layers.0.mlp.gate",
        "mtp.layers.0.mlp_hyper_connection.hc_norm",
        "mtp.pre_fc_norm_embedding",
        "mtp.pre_fc_norm_hidden",
        "mtp.fc_embedding",
        "mtp.fc_hidden",
        "mtp.hyper_connection_mixer.input_mix_weight_down",
        "model.layers.0.mlp.gate",
    ] {
        assert!(names.contains(name), "{name}");
    }
    assert!(!names.contains("mtp.hyper_connection_mixer.block_inject_weight"));
    assert!(
        !names.iter().any(|name| name.starts_with("model.mtp")),
        "{names:?}"
    );
}

#[test]
fn every_declared_expert_is_a_record_run_or_not_and_known_before_the_rows_type() {
    let resolved = records_only().resolve().unwrap();

    // Known of their width alone: the experts' settings need the rows' type.
    assert_matches!(
        cause::<ResolveError>(&resolved.experts().unwrap_err()),
        ResolveError::Unresolved
    );
    let layers = resolved.layer_names().unwrap();
    let keys: Vec<u16> = layers.iter().map(|layer| layer.layer).collect();
    assert_eq!(keys, [0, 1]);
    assert_eq!(layers[1].shapes, [[16, HIDDEN], [16, HIDDEN], [HIDDEN, 16]]);

    // Those from the root aren't under the prefix; the trunk's are.
    let first = |layer: usize| layers[layer].experts[0][0].as_str();
    assert_eq!(first(0), "model.layers.0.mlp.experts.0.gate_proj");
    assert_eq!(first(1), "mtp.layers.0.mlp.experts.0.gate_proj");
    let records = resolved.records().unwrap();
    assert!(records.contains("mtp.layers.0.mlp.experts.3.down_proj"));
    assert!(!records.iter().any(|name| name.starts_with("model.mtp")));

    // They run nowhere: no router of theirs is read, and no step runs them.
    let typed = records_only().rows(DType::F32).resolve().unwrap();
    let source = routers(&["model.layers.0.mlp.gate"]);
    let mut routed = Vec::new();
    let each = |key, _| {
        routed.push(key);
        Ok(())
    };
    typed.each_router(&Dense, &source, each).unwrap();
    assert_eq!(routed, [0]);
    assert_eq!(typed.experts_order(), [0]);
    assert!(!typed.names().iter().any(|name| name.starts_with("mtp.")));
}

#[test]
fn loading_routes_the_layer_that_guesses_last_and_a_guesser_reads_the_trunks_routers_alone() {
    let resolved = guessing().rows(DType::F32).resolve().unwrap();
    let source = routers(&["model.layers.0.mlp.gate", "mtp.layers.0.mlp.gate"]);

    // Loading's: every part that runs, in order, its router found from the root.
    let mut routed = Vec::new();
    let each = |key, router: HostRouter| {
        routed.push((key, router.matrix.len()));
        Ok(())
    };
    resolved.each_router(&Dense, &source, each).unwrap();
    assert_eq!(routed, [(0, EXPERTS * HIDDEN), (1, EXPERTS * HIDDEN)]);
    assert_eq!(resolved.experts_order(), [0, 1]);

    // A guesser's: the trunk's.
    let routers = resolved.routers(&Dense, &source).unwrap();
    assert_eq!(routers.keys().copied().collect::<Vec<_>>(), [0]);
}

#[test]
fn a_feed_beside_experts_is_in_their_sum_by_key_where_they_weigh_the_layer_that_guesses_too() {
    let weighing = ExpertsSpec::new(GatedSpec::new(
        16,
        SwigluArithmetic {
            weight: PickWeight::Activation,
            ..SwigluArithmetic::DEFAULT
        },
    ));
    let shared = || GatedSpec::new(8, SwigluArithmetic::DEFAULT);

    // Experts that don't weigh, with a feed beside them; a layer of attention alone; experts that weigh, without a feed; and in the
    // layer that guesses, experts that weigh with one beside them, numbered 3 as its layer is though they're the third experts to run.
    let mut at = 0;
    let spec = Spec::<Guessing>::new(HIDDEN)
        .routes(routes())
        .joins(GatedStreamsSpec::new(2, 2, 1e-6))
        .ends(ends())
        .layers(3, |layer| {
            layer.token_mixer(attention(0), "self_attn").after("attn");
            match at {
                0 => {
                    (layer.experts(experts(), "mlp"))
                        .beside(shared(), "shared")
                        .after("mlp");
                }
                1 => {}
                _ => {
                    layer.experts(weighing.clone(), "mlp").after("mlp");
                }
            }
            at += 1;
        })
        .last("norm")
        .draft(StreamJoinSpec::new(2, 1e-6), Name::root("mtp"), |draft| {
            draft.layer("layers.0", |layer| {
                layer.token_mixer(attention(1), "self_attn").after("attn");
                (layer.experts(weighing.clone(), "mlp"))
                    .beside(shared(), "shared")
                    .after("mlp");
            });
            draft.last("norm");
        });
    let running = Running::from(Arc::new(spec.resolve().unwrap()));

    let keys: Vec<u16> = (0..5).filter(|&key| running.shared_in_sum(key)).collect();
    assert_eq!(keys, [3]);
}
