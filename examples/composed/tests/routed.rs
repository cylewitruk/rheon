//! A model with routed experts composed in code, of the crate's shift, rheon's attention and SwiGLU experts, over made-up weights in
//! memory: alone, and over two and three ranks in one process of uneven budgets, it gives the same logits of every row and keeps the same
//! rows, step by step, and through its engine the same log probabilities of every token after a prompt and each token decoded. Ranks
//! compare their specs, numbers with fractions as they are: a setting, a score or a pick that differs is refused, naming where; the same
//! model with its tensors named otherwise, or its experts optional, isn't; and a rank whose tensors hold neither end, its rows' type
//! said, agrees with one that takes it from its embedding, unless it says another.

use std::{sync::Arc, thread};

use composed::{Shift, ShiftSpec};
use rheon::{
    CombineOrder, DType, Dense, Engine, Sequence, TensorFile,
    builder::{BuildResult, LinkedExperts, Served, ServedExperts, Worker},
    cpu::Backend,
    decoder::{
        Gated, NoDraft, NoTokens, Table,
        spec::{
            AttentionSpec, Composed, Describe, ExpertsSpec, GatedSpec, GroupedSpec, HeadSizes,
            OfScoresSpec, RouteSpec, RoutedExperts, RoutesSpec, Spec, TokenTable,
        },
    },
    family::Tensors,
    layers::{
        attn::{Frequencies, Scaling, Softmax as Combine, sources::All},
        ffn::SwigluArithmetic,
        moe::{Best, Normalize, OfScores, Parted, Sigmoid, Softmax, Swiglu, Table as ByTable},
        residual::Plain,
    },
    mixers::{Attention, Either, Grouped, NoNorms, Or, Rotary},
    sample::{Chooser, Limit, TokenEngine},
    settings::{Layers, Settings},
    states::{self, KeptPaired, Paired, Rows},
    transport::inproc,
};
use rheon_testing::steps::step_passed;

#[macro_use]
mod made;

use made::{HIDDEN, INNER, LAYERS, VOCAB, cores};

/// Its attention: rheon's, of grouped keys, rotated.
type Attended = Attention<Grouped, All, Combine, NoNorms, Rotary>;

/// Its choices: a shift or attention, SwiGLU experts routed by `R`.
type Routed<R> = Composed<
    Either<Shift, Attended>,
    Gated,
    Plain,
    Table,
    NoTokens,
    NoDraft,
    RoutedExperts<Swiglu, R>,
>;

/// The best of a softmax: its route.
type Softmaxed = Parted<Softmax, Best, OfScores>;

/// The best of a sigmoid.
type Sigmoided = Parted<Sigmoid, Best, OfScores>;

/// A softmax, but picked by a table of tokens.
type Tabled = Parted<Softmax, ByTable, OfScores>;

/// A route described as [`Parted`]'s is, of its settings and what it picks by besides its scores.
trait Route: Describe {
    /// It, of `route`'s settings.
    fn described(route: RouteSpec<OfScoresSpec>) -> Self::Description;
}

/// The best by score pick by nothing else.
impl<S: 'static> Route for Parted<S, Best, OfScores> {
    fn described(route: RouteSpec<OfScoresSpec>) -> RouteSpec<OfScoresSpec> {
        route
    }
}

/// A made-up table: each token's experts those after its number.
impl<S: 'static> Route for Parted<S, ByTable, OfScores> {
    fn described(route: RouteSpec<OfScoresSpec>) -> RouteSpec<OfScoresSpec, TokenTable> {
        let entries = (0..VOCAB * TOP).map(|at| u16::try_from(at % EXPERTS).unwrap());
        RouteSpec {
            rounded: route.rounded,
            order: route.order,
            weigh: route.weigh,
            pick: TokenTable::given(entries.collect::<Vec<_>>()),
        }
    }
}

/// Experts in each layer.
const EXPERTS: usize = 6;
/// Experts a row picks.
const TOP: usize = 2;
/// A prompt.
const PROMPT: [u32; 6] = [1, 7, 3, 20, 8, 34];
/// Its first cut, which a later read of it goes on from.
const CUT: usize = 4;
/// Tokens decoded after it.
const NEW: usize = 8;
/// The prompt in two cuts.
const CUTS: (&[u32], &[u32]) = PROMPT.as_slice().split_at(CUT);
/// Steps taken by hand: the prompt in two cuts, then two tokens decoded.
const STEPS: [&[u32]; 4] = [CUTS.0, CUTS.1, &[14], &[7]];

/// Each token decoded, and the bits of the log probability of every token of its row.
type Said = Vec<(u32, Vec<(u32, u32)>)>;

/// The rows a sequence keeps, by where they start and how many they are, as bytes.
type Kept = Vec<(usize, usize, Vec<u8>)>;

/// The bits of the logits of every row, and what the sequence keeps, after each of [`STEPS`].
type Stepped = Vec<(Vec<u32>, Kept)>;

/// What a rank that routes, or one alone, gives: by hand, and through its engine.
type Gave = (Stepped, Said);

/// What its spec may differ in: the prefix of its names and its experts', the experts' limit, whether a checkpoint may lack them, and
/// its rows' type if said.
#[derive(Clone, Copy)]
struct Differs {
    within: &'static str,
    experts: &'static str,
    clamp: Option<f32>,
    optional: bool,
    rows: Option<DType>,
}

/// As [`weights`] names it, its experts limited by a number no binary fraction is, required, its rows' type its embedding's.
const SAME: Differs = Differs {
    within: "model",
    experts: "mlp",
    clamp: Some(0.11),
    optional: false,
    rows: None,
};

/// Two layers, a shift and then attention, each with experts, routed by `R`, as `differs` says.
fn spec<R: Route>(differs: Differs) -> Spec<Routed<R>> {
    let attention = AttentionSpec {
        heads: HeadSizes {
            heads: 4,
            key_heads: 2,
            key: 4,
            value: 4,
            scale: 0.4,
        },
        shift: 0,
        keys: GroupedSpec::default(),
        reading: (),
        combine: (),
        norms: (),
        rotation: Frequencies {
            dim: 4,
            theta: 10_000.0,
            scaling: Scaling::None,
        },
    };
    let experts = ExpertsSpec {
        optional: differs.optional,
        ..ExpertsSpec::new(GatedSpec {
            clamp: differs.clamp,
            ..GatedSpec::new(INNER, SwigluArithmetic::DEFAULT)
        })
    };
    let route = RouteSpec {
        rounded: false,
        order: CombineOrder::ExpertId,
        weigh: OfScoresSpec {
            normalize: Normalize::Always,
            epsilon: 1e-6,
            scale: 1.3,
            rounded: false,
        },
        pick: (),
    };
    let routes = RoutesSpec {
        experts: EXPERTS,
        top: TOP,
        route: R::described(route),
    };
    let mut layers = 0..;
    let spec = made::bare().routes(routes).within(differs.within);
    let spec = match differs.rows {
        Some(rows) => spec.rows(rows),
        None => spec,
    };
    spec.layers(LAYERS, |layer| {
        if layers.next().unwrap() == 0 {
            layer.token_mixer(Or::First(ShiftSpec::default()), "shift")
        } else {
            layer.token_mixer(Or::Second(attention.clone()), "self_attn")
        }
        .after("input_layernorm");
        layer
            .experts(experts.clone(), differs.experts)
            .after("post_attention_layernorm");
    })
}

/// Made-up weights of [`spec`]'s model as [`SAME`] names it.
fn weights() -> TensorFile {
    let mut file = made::weights(&[]);
    for layer in 0..LAYERS {
        let name = |part: &str| format!("model.layers.{layer}.{part}");
        if layer == 0 {
            made::put(&mut file, &name("shift.mix"), &[HIDDEN, 2 * HIDDEN]);
        } else {
            for (part, rows) in [("q_proj", 16), ("k_proj", 8), ("v_proj", 8)] {
                made::put(
                    &mut file,
                    &name(&format!("self_attn.{part}")),
                    &[rows, HIDDEN],
                );
            }
            made::put(&mut file, &name("self_attn.o_proj"), &[HIDDEN, 16]);
        }
        made::put(&mut file, &name("mlp.gate"), &[EXPERTS, HIDDEN]);
        for expert in 0..EXPERTS {
            let record = |product: &str| name(&format!("mlp.experts.{expert}.{product}"));
            made::put(&mut file, &record("gate_proj"), &[INNER, HIDDEN]);
            made::put(&mut file, &record("up_proj"), &[INNER, HIDDEN]);
            made::put(&mut file, &record("down_proj"), &[HIDDEN, INNER]);
        }
    }
    file
}

/// `file` with each tensor renamed by `rename`, and those it names nothing left out.
fn renamed(file: &TensorFile, rename: impl Fn(&str) -> Option<String>) -> TensorFile {
    let mut renamed = TensorFile::default();
    for (name, (desc, bytes)) in &file.tensors {
        if let Some(name) = rename(name) {
            renamed.insert(name, desc.clone(), bytes.clone()).unwrap();
        }
    }
    renamed
}

/// Settings of a store of `gib` and `slots`, and each of `more`.
fn settings(gib: usize, slots: usize, more: &[&str]) -> Settings {
    let budget = [format!("store.gib={gib}"), format!("store.slots={slots}")];
    let changes = budget
        .iter()
        .map(String::as_str)
        .chain(more.iter().copied());
    let layers = changes.fold(Layers::new(), |layers, change| {
        layers.change(change).unwrap()
    });
    layers.settings().unwrap()
}

/// What `engine` says over a greedy run that reads the first [`CUT`] tokens of [`PROMPT`], then all of it, going on from the first, and
/// decodes [`NEW`] tokens: each token, and the log probability of every token of its row.
fn said(engine: &mut impl TokenEngine) -> Said {
    let chooser = Chooser {
        logprobs: Some(u8::try_from(VOCAB).unwrap()),
        ..Chooser::greedy()
    };
    engine.read(&PROMPT[..CUT], &chooser, &Limit::None).unwrap();
    let read = engine.read(&PROMPT, &chooser, &Limit::None).unwrap();
    assert_eq!(read.reused, CUT);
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

/// What the sequence of `state` keeps of each layer: a shift's last rows, and attention's keys and values.
fn kept(state: &states::States<Backend, Paired<states::Either<Rows, Rows>>>) -> Kept {
    let mut kept = Vec::new();
    for layer in 0..LAYERS {
        let (rows, tensors) = match state.kept(layer) {
            Some(KeptPaired::Plain(Or::First(rows))) => (rows, 1),
            Some(KeptPaired::Plain(Or::Second(rows))) => (rows, 2),
            _ => unreachable!("layer {layer}'s rows"),
        };
        for tensor in 0..tensors {
            let cached = rows.tensor(tensor);
            kept.extend(cached.map(|cached| (cached.start, cached.rows, cached.buffer.to_bytes())));
        }
    }
    kept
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
        let stepped: Stepped = (STEPS.iter())
            .map(|tokens| {
                let scores = step_passed(
                    &backend,
                    (model, model.config()),
                    passes,
                    &mut sequence,
                    tokens,
                );
                let bits = scores.into_iter().map(f32::to_bits).collect();
                (bits, kept(sequence.state()))
            })
            .collect();
        (stepped, said(ready.engine()))
    }};
}

/// A rank: its spec, its tensors and its settings.
type Rank<R> = (Spec<Routed<R>>, Arc<TensorFile>, Settings);

/// What the rank that routes, `$lead`, a [`Rank`], says over a link to each of `$helpers`, ranks of one route, and what each of them did,
/// or why each failed.
macro_rules! over_ranks {
    ($lead:expr, $helpers:expr) => {{
        let ((spec, file, settings), helpers) = ($lead, $helpers);
        let (asks, answers): (Vec<_>, Vec<_>) = helpers.iter().map(|_| inproc::link()).unzip();
        thread::scope(|scope| {
            let serving: Vec<_> = (helpers.into_iter().zip(answers))
                .map(|((spec, file, settings), link): (Rank<_>, _)| {
                    scope.spawn(move || {
                        let shelf = cores();
                        Worker::on(&shelf.host())
                            .serving(
                                &shelf,
                                ServedExperts::of_spec(
                                    spec,
                                    Tensors::of(Arc::clone(&file)).stored_as::<Dense>(),
                                ),
                            )
                            .with_settings(settings)
                            .run_over(link)
                    })
                })
                .collect();
            let routing = Engine::composed(spec)
                .with_tensors(Tensors::of(Arc::clone(&file)).stored_as::<Dense>())
                .on(&cores())
                .with_experts(|experts| experts.provided_by(LinkedExperts::over(asks)))
                .with_settings(settings)
                .build()
                .and_then(|mut ready| {
                    let got = gave!(ready);
                    ready.finish(Ok(got)).map_err(Into::into)
                });
            let served = serving.into_iter().map(|rank| rank.join().unwrap());
            let served: Vec<BuildResult<Served>> = served.collect();
            (routing, served)
        })
    }};
}

/// The rank that routes, [`SAME`]'s spec over `file`, which gives the other ranks a share of its experts to run; each holds room for
/// fewer than it.
fn lead(file: &Arc<TensorFile>) -> Rank<Softmaxed> {
    let shared = ["placement.helper_share=0.5"];
    (spec(SAME), Arc::clone(file), settings(2, 12, &shared))
}

/// A rank that serves, of `spec` over `file`, its budget the `n`th's.
fn helper<R: Route>(spec: Spec<Routed<R>>, file: &TensorFile, n: usize) -> Rank<R> {
    (spec, Arc::new(file.clone()), settings(1, 8 - 2 * n, &[]))
}

/// Fails unless both ranks failed, the rank that routes naming each of `named`.
fn refused(got: (BuildResult<Gave>, Vec<BuildResult<Served>>), named: &[&str]) {
    let (routing, served) = got;
    let error = routing.expect_err("refused").to_string();
    for named in named {
        assert!(error.contains(named), "{error}");
    }
    assert!(served.iter().all(Result::is_err), "{served:?}");
}

#[test]
fn a_routed_model_composed_in_code_is_one_alone_and_over_ranks_of_uneven_budgets() {
    let file = Arc::new(weights());
    let mut ready = Engine::composed(spec::<Softmaxed>(SAME))
        .with_tensors(Tensors::of(Arc::clone(&file)).stored_as::<Dense>())
        .on(&cores())
        .with_settings(settings(1, 12, &[]))
        .build()
        .unwrap();
    let want = gave!(ready);
    ready.finish(Ok(())).unwrap();
    let tokens: Vec<u32> = want.1.iter().map(|(token, _)| *token).collect();
    assert!(tokens.iter().any(|&token| token != tokens[0]), "{tokens:?}");

    for others in [1, 2] {
        let helpers = (0..others).map(|n| helper(spec::<Softmaxed>(SAME), &file, n));
        let (got, served) = over_ranks!(lead(&file), helpers.collect::<Vec<_>>());
        assert_eq!(got.unwrap(), want, "over {} ranks", others + 1);
        for served in served {
            let served = served.unwrap();
            assert!(served.answered > 0, "{served:?}");
        }
    }
}

#[test]
fn ranks_whose_specs_differ_are_refused_naming_where() {
    let file = Arc::new(weights());

    // A setting: the experts' limit.
    let clamped = Differs {
        clamp: Some(0.5),
        ..SAME
    };
    let got = over_ranks!(
        lead(&file),
        vec![helper(spec::<Softmaxed>(clamped), &file, 0)]
    );
    refused(
        got,
        &[
            "rank 1",
            "specs differ",
            "experts.settings.expert.settings.clamp",
            "\"0.5\" here, \"0.11\" there",
        ],
    );

    // Scores of another kind, every setting the same.
    let got = over_ranks!(lead(&file), vec![helper(spec::<Sigmoided>(SAME), &file, 0)]);
    refused(
        got,
        &[
            "routes.route.settings.score",
            "\"sigmoid\" here, \"softmax\" there",
        ],
    );

    // Picks of another kind, every setting the same.
    let got = over_ranks!(lead(&file), vec![helper(spec::<Tabled>(SAME), &file, 0)]);
    refused(
        got,
        &[
            "routes.route.settings.pick",
            "\"table\" here, \"best\" there",
        ],
    );
}

#[test]
fn ranks_whose_tensors_are_named_otherwise_or_whose_experts_are_optional_agree() {
    let file = Arc::new(weights());
    let (want, _) = over_ranks!(lead(&file), vec![helper(spec::<Softmaxed>(SAME), &file, 0)]);
    let want = want.unwrap();

    // Under `net` in place of `model`, and the experts under `moe` in place of `mlp`.
    let other = renamed(&file, |name| {
        let name = name.replacen("model.", "net.", 1).replace(".mlp.", ".moe.");
        Some(name)
    });
    let names = Differs {
        within: "net",
        experts: "moe",
        ..SAME
    };
    let (got, served) = over_ranks!(
        lead(&file),
        vec![helper(spec::<Softmaxed>(names), &other, 0)]
    );
    assert_eq!(got.unwrap(), want);
    assert!(served[0].as_ref().unwrap().answered > 0, "{served:?}");

    // Its experts optional, which a checkpoint that holds them all doesn't tell.
    let optional = Differs {
        optional: true,
        ..SAME
    };
    let (got, served) = over_ranks!(
        lead(&file),
        vec![helper(spec::<Softmaxed>(optional), &file, 0)]
    );
    assert_eq!(got.unwrap(), want);
    assert!(served[0].as_ref().unwrap().answered > 0, "{served:?}");
}

#[test]
fn a_rank_without_the_ends_is_typed_by_its_spec_and_agrees_only_on_the_same_rows() {
    let file = Arc::new(weights());
    let (want, _) = over_ranks!(lead(&file), vec![helper(spec::<Softmaxed>(SAME), &file, 0)]);
    let want = want.unwrap();

    // The rank that serves holds neither the embedding nor the head: its spec says its rows' type.
    let endless = renamed(&file, |name| {
        let end = name.starts_with("model.embed_tokens") || name.starts_with("lm_head");
        (!end).then(|| name.to_owned())
    });
    let typed = |rows| Differs {
        rows: Some(rows),
        ..SAME
    };
    let (got, _) = over_ranks!(
        lead(&file),
        vec![helper(spec::<Softmaxed>(typed(DType::F32)), &endless, 0)]
    );
    assert_eq!(got.unwrap(), want);

    let got = over_ranks!(
        lead(&file),
        vec![helper(spec::<Softmaxed>(typed(DType::BF16)), &endless, 0)]
    );
    refused(
        got,
        &["the ranks' rows differ", "\"BF16\" here, \"F32\" there"],
    );
}
