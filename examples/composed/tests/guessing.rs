//! A model of rheon's newer pieces, composed in code over made-up weights in memory: gated delta attention and attention whose reading an
//! index picks, gated streams, n-grams, routed experts beside a scaled feed, norms kept less one, and a layer that guesses, joined to
//! the trunk's streams, its tensors named from the root. Alone and over two ranks, the layer that guesses' experts served by the other
//! rank too, it gives the scores of both heads that the model made by hand gives, step by step, and through its engine says the same.

use std::{sync::Arc, thread};

use rheon::{
    CombineOrder, Dense, Engine, ExpertCatalog, Sequence, Set, TensorFile,
    builder::{LinkedExperts, ServedExperts, Worker},
    cpu::Backend,
    decoder::{
        Gated, NGrams, Scaled, StreamJoin, Table,
        spec::{
            self, AttentionSpec, Composed, ExpertsSpec, GatedDeltaNames, GatedDeltaSpec,
            GatedGroupedSpec, GatedSpec, GatedStreamsSpec, HeadSizes, InMemory, IndexedSpec,
            NGramsSpec, Name, NormWeight, OfScoresSpec, RmsHeadsSpec, RouteSpec, RoutedExperts,
            RoutesSpec, ScaledSpec, Spec, StreamJoinSpec, TableSpec,
        },
    },
    experts_store::{Resident, SourceReader},
    family::Tensors,
    layers::{
        attn::{Frequencies, PooledIndex, Scaling, Softmax as Combine},
        embed::NGramHash,
        ffn::SwigluArithmetic,
        moe::{Best, Normalize, OfScores, Own, Parted, Softmax, Swiglu},
        residual::GatedStreams,
        ssm::{GatedDeltaArithmetic, OutputGate},
    },
    mixers::{Attention, Either, GatedDelta, GatedGrouped, Indexed, Or, PartialRotary, RmsHeads},
    sample::{Chooser, Limit, TokenEngine},
    settings::{Layers, Settings},
    transport::inproc,
};
use rheon_testing::steps::{step, step_passed_before};

#[macro_use]
mod made;

use made::{HIDDEN, INNER, VOCAB, cores};

/// Attention whose reading an index picks: gated keys, norms of heads, heads that turn in part.
type Indexing = Attention<GatedGrouped, Indexed, Combine, RmsHeads, PartialRotary>;

/// Its choices: each of the newer pieces.
type Newer = Composed<
    Either<GatedDelta, Indexing>,
    Scaled<Gated>,
    GatedStreams,
    Table,
    NGrams,
    StreamJoin,
    RoutedExperts<Swiglu, Parted<Softmax, Best, OfScores>>,
>;

/// Streams of a row, and the rank of their mixers.
const STREAMS: usize = 2;
const RANK: usize = 2;
/// Experts in each part, and how many a row picks.
const EXPERTS: usize = 4;
const TOP: usize = 2;
/// A prompt, and tokens decoded after it.
const PROMPT: [u32; 7] = [1, 7, 3, 20, 8, 34, 3];
const NEW: usize = 6;

/// The prompt in two cuts, which the layer that guesses reads, then two tokens decoded, each with the token after it, which it guesses.
const STEPS: [(&[u32], Option<u32>); 4] = [
    (PROMPT.as_slice().split_at(4).0, None),
    (PROMPT.as_slice().split_at(4).1, None),
    (&[14], Some(7)),
    (&[7], Some(30)),
];

/// The bits of the scores of each head that a step has, the trunk's of every row and the layer that guesses' of a decoded token, after
/// each of [`STEPS`].
type Stepped = Vec<Vec<u32>>;

/// Each token decoded, and the bits of the log probability of every token of its row.
type Said = Vec<(u32, Vec<(u32, u32)>)>;

/// Gated delta attention of two key heads and four value heads, four wide.
fn delta() -> GatedDeltaSpec {
    GatedDeltaSpec {
        key_heads: 2,
        value_heads: 4,
        key_dim: 4,
        value_dim: 4,
        taps: 4,
        norm_eps: 1e-5,
        gate: OutputGate::Silu,
        arithmetic: GatedDeltaArithmetic::default(),
        names: GatedDeltaNames::default(),
    }
}

/// Attention of two heads eight wide, whose rows an index of two heads four wide picks, its rows turned `shift` places past their
/// own; its norms kept less one.
fn indexed(shift: usize) -> Desc {
    let frequencies = Frequencies {
        dim: 4,
        theta: 10_000.0,
        scaling: Scaling::None,
    };
    let index = PooledIndex {
        heads: 2,
        dim: 4,
        topk: 4,
        block: 2,
        tail: true,
    };
    Or::Second(AttentionSpec {
        heads: HeadSizes {
            heads: 2,
            key_heads: 1,
            key: 8,
            value: 8,
            scale: 0.35,
        },
        shift,
        keys: GatedGroupedSpec::default(),
        reading: IndexedSpec {
            norm: NormWeight::LessOne,
            ..IndexedSpec::new(index, frequencies, 1e-6)
        },
        combine: (),
        norms: RmsHeadsSpec {
            norm: NormWeight::LessOne,
            ..RmsHeadsSpec::new(1e-6)
        },
        rotation: frequencies,
    })
}

/// A mixer's description.
type Desc = spec::Desc<Either<GatedDelta, Indexing>>;

/// N-grams of three tokens, of two tables of each length, of 48 rows two wide in all, into both streams; their norms kept less one.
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
    NGramsSpec {
        norm: NormWeight::LessOne,
        ..NGramsSpec::new(hash, [48, 2], [4, 3], STREAMS, 1e-5)
    }
}

/// Experts, and the scaled feed beside them, under `mlp`, entering the streams by `mlp_hyper_connection`.
fn follows(layer: &mut rheon::decoder::spec::Layer<'_, Newer>) {
    let feed = ScaledSpec {
        feed: GatedSpec::new(INNER, SwigluArithmetic::DEFAULT),
        under: "shared_expert".into(),
        gate: "shared_expert_gate".into(),
    };
    let experts = ExpertsSpec::new(GatedSpec::new(INNER, SwigluArithmetic::DEFAULT));
    layer
        .experts(experts, "mlp")
        .beside(feed, "mlp")
        .after("mlp_hyper_connection");
}

/// Gated delta attention, then n-grams and indexed attention, each layer with experts; and a layer that guesses, under `mtp` from
/// the root: indexed attention over pairs and experts, numbered after the trunk's.
fn spec() -> Spec<Newer> {
    let routes = RoutesSpec {
        experts: EXPERTS,
        top: TOP,
        route: RouteSpec {
            rounded: false,
            order: CombineOrder::ExpertId,
            weigh: OfScoresSpec {
                normalize: Normalize::Always,
                epsilon: 1e-6,
                scale: 1.0,
                rounded: false,
            },
            pick: (),
        },
    };
    let streams = GatedStreamsSpec {
        norm: NormWeight::LessOne,
        ..GatedStreamsSpec::new(STREAMS, RANK, 1e-6)
    };
    let join = StreamJoinSpec {
        norm: NormWeight::LessOne,
        ..StreamJoinSpec::new(STREAMS, 1e-6)
    };
    let mut layers = 0..;
    Spec::new(HIDDEN)
        .routes(routes)
        .joins(streams)
        .ends(TableSpec {
            vocab: VOCAB,
            logits: None,
            embedding: Name::under("embed_tokens"),
            head: Name::root("lm_head"),
            tied: false,
        })
        .layers(2, |layer| {
            if layers.next() == Some(0) {
                layer.token_mixer(Or::First(delta()), "linear_attn")
            } else {
                layer.tokens(ngrams(), "ple");
                layer.token_mixer(indexed(0), "self_attn")
            }
            .after("attn_hyper_connection");
            follows(layer);
        })
        .last("hyper_connection_mixer")
        .within("model")
        .draft(join, Name::root("mtp"), |draft| {
            draft.layer("layers.0", |layer| {
                (layer.token_mixer(indexed(1), "self_attn")).after("attn_hyper_connection");
                follows(layer);
            });
            draft.last("hyper_connection_mixer");
        })
}

/// A streams' mixer named `name`: an entry's, which injects, or the last merge's.
fn mixer(file: &mut TensorFile, name: &str, injects: bool) {
    let wide = STREAMS * HIDDEN;
    made::put(file, &format!("{name}.hc_norm"), &[wide]);
    made::put(
        file,
        &format!("{name}.input_mix_weight_down"),
        &[RANK, wide],
    );
    made::put(file, &format!("{name}.input_mix_weight_up"), &[wide, RANK]);
    if injects {
        made::put(
            file,
            &format!("{name}.block_inject_weight"),
            &[STREAMS, wide],
        );
    }
}

/// The weights of layer `name`: indexed attention, or gated delta attention if `delta`; experts beside a scaled feed; and entries.
fn layer(file: &mut TensorFile, name: &str, delta: bool) {
    let put = |file: &mut TensorFile, part: &str, shape: &[usize]| {
        made::put(file, &format!("{name}.{part}"), shape);
    };
    if delta {
        let (channels, values) = (2 * 2 * 4 + 4 * 4, 4 * 4);
        for (part, shape) in [
            ("in_proj_qkv", &[channels, HIDDEN][..]),
            ("in_proj_z", &[values, HIDDEN]),
            ("in_proj_b", &[4, HIDDEN]),
            ("in_proj_a", &[4, HIDDEN]),
            ("out_proj", &[HIDDEN, values]),
            ("conv1d", &[channels, 4, 1]),
            ("norm", &[4]),
        ] {
            put(file, &format!("linear_attn.{part}"), shape);
        }
        for tensor in ["A_log", "dt_bias"] {
            made::put_tensor(file, &format!("{name}.linear_attn.{tensor}"), &[4]);
        }
    } else {
        for (part, shape) in [
            ("q_proj", &[32, HIDDEN][..]),
            ("k_proj", &[8, HIDDEN]),
            ("v_proj", &[8, HIDDEN]),
            ("o_proj", &[HIDDEN, 16]),
            ("q_norm", &[8]),
            ("k_norm", &[8]),
            ("indexer.index_qk_proj", &[12, HIDDEN]),
            ("indexer.q_layernorm", &[4]),
            ("indexer.k_layernorm", &[4]),
        ] {
            put(file, &format!("self_attn.{part}"), shape);
        }
    }

    put(file, "mlp.gate", &[EXPERTS, HIDDEN]);
    for expert in 0..EXPERTS {
        let record = format!("mlp.experts.{expert}");
        put(file, &format!("{record}.gate_proj"), &[INNER, HIDDEN]);
        put(file, &format!("{record}.up_proj"), &[INNER, HIDDEN]);
        put(file, &format!("{record}.down_proj"), &[HIDDEN, INNER]);
    }
    put(file, "mlp.shared_expert.gate_proj", &[INNER, HIDDEN]);
    put(file, "mlp.shared_expert.up_proj", &[INNER, HIDDEN]);
    put(file, "mlp.shared_expert.down_proj", &[HIDDEN, INNER]);
    put(file, "mlp.shared_expert_gate", &[1, HIDDEN]);
    for entry in ["attn_hyper_connection", "mlp_hyper_connection"] {
        mixer(file, &format!("{name}.{entry}"), true);
    }
}

/// Made-up weights of [`spec`]'s model.
fn weights() -> TensorFile {
    let mut file = TensorFile::default();
    made::put(&mut file, "model.embed_tokens", &[VOCAB, HIDDEN]);
    made::put(&mut file, "lm_head", &[VOCAB, HIDDEN]);
    mixer(&mut file, "model.hyper_connection_mixer", false);
    layer(&mut file, "model.layers.0", true);
    layer(&mut file, "model.layers.1", false);

    // The n-grams before the second layer, their table in two shards.
    let (ple, wide) = ("model.layers.1.ple", STREAMS * HIDDEN);
    for shard in 0..2 {
        let table = format!("{ple}.ple_embedding.ngram_embedding.shard_{shard}");
        made::put(&mut file, &table, &[24, 2]);
    }
    for (part, shape) in [
        ("key_proj", &[wide, 8][..]),
        ("value_proj", &[HIDDEN, 8]),
        ("norm_key", &[wide]),
        ("norm_query", &[wide]),
        ("norm_conv", &[wide]),
        ("conv1d", &[wide, 1, 4]),
    ] {
        made::put(&mut file, &format!("{ple}.{part}"), shape);
    }

    // The layer that guesses, its join and its last merge.
    layer(&mut file, "mtp.layers.0", false);
    made::put(&mut file, "mtp.pre_fc_norm_embedding", &[HIDDEN]);
    made::put(&mut file, "mtp.pre_fc_norm_hidden", &[wide]);
    made::put(&mut file, "mtp.fc_embedding", &[HIDDEN, HIDDEN]);
    made::put(&mut file, "mtp.fc_hidden", &[HIDDEN, HIDDEN]);
    mixer(&mut file, "mtp.hyper_connection_mixer", false);
    file
}

/// What `engine` says greedily after [`PROMPT`]: each of [`NEW`] tokens, and the log probability of every token of its row.
fn said(engine: &mut impl TokenEngine) -> Said {
    let chooser = Chooser {
        logprobs: Some(u8::try_from(VOCAB).unwrap()),
        ..Chooser::greedy()
    };
    engine.read(&PROMPT, &chooser, &Limit::None).unwrap();
    (0..NEW)
        .map(|_| {
            let pick = engine.decode(&chooser, &Limit::None).unwrap();
            let row = pick.logprobs.expect("log probabilities").top;
            let row = row
                .iter()
                .map(|likely| (likely.token, likely.logprob.to_bits()));
            (pick.token, row.collect())
        })
        .collect()
}

/// What `$ready`, a rank that routes or one alone, gives: by hand, each of [`STEPS`] taken by its engine's model, its experts run as the
/// engine runs them; and through its engine, [`said`].
macro_rules! gave {
    ($ready:expr) => {{
        let ready = &mut $ready;
        let engine = ready.engine();
        let (model, passes) = (engine.model(), engine.passes());
        let backend = Backend::new();
        let mut sequence = Sequence::new(model.state().unwrap());
        let stepped: Stepped = (STEPS.into_iter())
            .map(|(tokens, next)| {
                let model = (model, model.config());
                let scores =
                    step_passed_before(&backend, model, passes, &mut sequence, tokens, next);
                scores.into_iter().map(f32::to_bits).collect()
            })
            .collect();
        (stepped, said(ready.engine()))
    }};
}

/// What the model made by hand gives, of `file`: [`spec`] built of a catalog of its experts, every one held, each of [`STEPS`] taken by
/// it.
fn by_hand(file: &TensorFile) -> Stepped {
    let resolved = Arc::new(spec().resolve().unwrap().typed(&Dense, file).unwrap());
    let mut catalog = ExpertCatalog::<Set<Swiglu, Dense, Own>>::default();
    for (names, params) in resolved.experts().unwrap() {
        catalog.add_held(&Dense, file, params, &names).unwrap();
    }
    let catalog = Arc::new(catalog);
    let reader = SourceReader::new(Arc::clone(&catalog), file);
    let store = Resident::load(&Backend::new(), &reader, catalog.keys()).unwrap();

    let backend = Arc::new(Backend::new());
    let experts = (catalog, store);
    let model = spec::build_shared(
        resolved,
        Arc::clone(&backend),
        &Dense,
        file,
        experts,
        &InMemory,
    );
    let model = model.unwrap();
    let mut sequence = Sequence::new(model.state().unwrap());
    (STEPS.into_iter())
        .map(|(tokens, next)| {
            let scores = step(
                &*backend,
                (&model, model.config()),
                &mut sequence,
                tokens,
                next,
            );
            scores.into_iter().map(f32::to_bits).collect()
        })
        .collect()
}

/// Settings of a store of `slots`, and each of `more`.
fn settings(slots: usize, more: &[&str]) -> Settings {
    let slots = format!("store.slots={slots}");
    let changes = ["store.gib=1", &slots]
        .into_iter()
        .chain(more.iter().copied());
    let layers = changes.fold(Layers::new(), |layers, change| {
        layers.change(change).unwrap()
    });
    layers.settings().unwrap()
}

#[test]
fn a_model_of_every_newer_piece_composed_in_code_is_the_one_made_by_hand_alone_and_over_two_ranks()
{
    let file = weights();
    let stepped = by_hand(&file);
    // A cut is scored by the trunk's head, a decoded token by the layer that guesses' too.
    let scored: Vec<usize> = stepped.iter().map(Vec::len).collect();
    assert_eq!(scored, [4 * VOCAB, 3 * VOCAB, 2 * VOCAB, 2 * VOCAB]);

    // Alone.
    let mut ready = Engine::composed(spec())
        .with_tensors(Tensors::of(&file).stored_as::<Dense>())
        .on(&cores())
        .with_settings(settings(12, &[]))
        .build()
        .unwrap();
    let want = gave!(ready);
    ready.finish(Ok(())).unwrap();
    assert_eq!(want.0, stepped);
    let tokens: Vec<u32> = want.1.iter().map(|(token, _)| *token).collect();
    assert!(tokens.iter().any(|&token| token != tokens[0]), "{tokens:?}");

    // Over two ranks, the other serving half of every part's experts, the layer that guesses' too.
    let (ask, answer) = inproc::link();
    let (routing, served) = thread::scope(|scope| {
        let serving = scope.spawn(|| {
            let shelf = cores();
            Worker::on(&shelf.host())
                .serving(
                    &shelf,
                    ServedExperts::of_spec(spec(), Tensors::of(&file).stored_as::<Dense>()),
                )
                .with_settings(settings(8, &[]))
                .run_over(answer)
        });
        let routing = Engine::composed(spec())
            .with_tensors(Tensors::of(&file).stored_as::<Dense>())
            .on(&cores())
            .with_experts(|experts| experts.provided_by(LinkedExperts::over(vec![ask])))
            .with_settings(settings(8, &["placement.helper_share=0.5"]))
            .build()
            .and_then(|mut ready| {
                let gave = gave!(ready);
                ready.finish(Ok(gave)).map_err(Into::into)
            });
        (routing, serving.join().unwrap())
    });
    assert_eq!(routing.unwrap(), want);
    // The other rank was asked for experts of the layer that guesses, numbered after the trunk's two layers.
    let served = served.unwrap();
    let asked = |layer| (served.layers.iter()).any(|&(own, asked, ..)| own == layer && asked > 0);
    assert!(asked(2), "{served:?}");
}
