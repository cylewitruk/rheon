//! Hyper-connections described: the tensors an entry names beside it, by default, by patterns of one's own, or its norm named apart,
//! and the last merge's norm; sizes refused before anything is read; their settings and the mixes their residual reads, of the
//! description; and a model composed of them, under each way of reading mixes, which gives the logits and kept rows of the same model
//! built by hand, also named as GLM-5 names it, its feeds stacked as laid out; and over them, a layer that guesses joined by two rows
//! side by side, as GLM-5's is, of a plain residual of its own, which guesses as the same model built by hand, its tensors named as
//! GLM-5's are.

use std::{assert_matches, collections::BTreeMap, sync::Arc};

use rheon_backend_cpu::Backend;
use rheon_core::{
    DType, Dense, Drive, Sequence, TensorFile, WeightArithmetic,
    ir::{Effect, StateUse},
};
use rheon_decoder::spec::Difference;
use rheon_decoder::{
    ConcatJoin, ConcatJoinParams, ConcatJoinWeights, Decoder, DraftJoin, DraftLayout, Gated,
    Layout, Loaded, LoadedDraft, Model, NoDraft, NoTokens, Part, Table, Work,
    spec::{
        self, AttentionSpec, Choices, ComparedChoices as _, Composed, ConcatJoinSpec,
        DescribesShortcut as _, GateUp, GatedSpec, GatedStreamsSpec, GroupedSpec, HeadSizes,
        HyperSpec, LoadCx, LoadEnds, LoadFeed, LoadShortcut, LoadTokenMixer, Name, NamedJoin as _,
        PlainSpec, Running, Spec, TableSpec, build, joined,
    },
};
use rheon_layers::residual::ResidualError;
use rheon_layers::{
    attn::{Frequencies, Scaling},
    base::load::Loader,
    ffn::{SwigluArithmetic, SwigluParams},
    residual::{
        HyperArithmetic, HyperConnections, HyperParams, HyperWeights, Merge, MixReads, MixesFrom,
        NormRounding, PlainParams, PlainWeights, PreFrom, Streams as _, WriteBack,
    },
};
use rheon_mixers::Attention;
use rheon_testing::cause;
use rheon_testing::steps::step;

mod made;

/// Attention and a gated feed, joined by hyper-connections.
type Hyper = Composed<Attention, Gated, HyperConnections>;

/// [`Hyper`], with a layer that guesses joined by two rows side by side.
type SideBySide = Composed<Attention, Gated, HyperConnections, Table, NoTokens, ConcatJoin>;

const HIDDEN: usize = 8;
const INNER: usize = 16;
const VOCAB: usize = 11;
const STREAMS: usize = 2;
const ROUNDS: usize = 4;
const LAYERS: u16 = 2;
/// A sublayer's mixes: `pre`, `post` and `comb`.
const MIXES: usize = (2 + STREAMS) * STREAMS;

/// GLM-5's prefix of its text model's tensors.
const WITHIN: &str = "model.language_model";
/// The layer that guesses' name, after the trunk's layers.
const DRAFT: &str = "layers.2";
/// The epsilon of the join's norms, apart from its residual's so that each is known by where it lands.
const JOIN_EPS: f32 = 1e-6;
/// The epsilon of the layer that guesses' residual.
const RESIDUAL_EPS: f32 = 1e-3;
/// The prompt that a model that guesses reads.
const PROMPT: [u32; 5] = [1, 4, 7, 2, 9];

/// DeepSeek-V4.1's arithmetic: `pre` carried from part to part and to the merge, mixes from the raw streams, rounded once.
const CARRIED: HyperArithmetic = HyperArithmetic {
    pre: PreFrom::Previous,
    mixes: MixesFrom::Raw,
    norm: NormRounding::Once,
    write_back: WriteBack::Once,
    merge: Merge::ByPre,
};

/// The arithmetics the model is run with, one for each way of reading mixes: none (the default), `pre` carried to entries alone, to
/// the merge alone, and to both.
fn arithmetics() -> [HyperArithmetic; 4] {
    let entries = HyperArithmetic {
        merge: Merge::Mean,
        ..CARRIED
    };
    let merge = HyperArithmetic {
        merge: Merge::ByPre,
        ..HyperArithmetic::DEFAULT
    };
    [HyperArithmetic::DEFAULT, entries, merge, CARRIED]
}

fn hyper(arithmetic: HyperArithmetic) -> HyperSpec {
    HyperSpec {
        arithmetic,
        ..HyperSpec::new(STREAMS, ROUNDS, 1e-6, 1e-5)
    }
}

/// The norms GLM-5 names apart, by the entry they belong to.
const GLM_NORMS: [(&str, &str); 2] = [
    ("attn", "input_layernorm"),
    ("ffn", "post_attention_layernorm"),
];

/// How a model's entries name their norms: by the pattern, as DeepSeek-V4.1's do, or apart, as GLM-5's do.
#[derive(Clone, Copy, Debug)]
enum Naming {
    Pattern,
    Apart,
}

impl Naming {
    /// The norm of entry `part`, `attn` or `ffn`.
    fn norm(self, part: &str) -> String {
        let apart = GLM_NORMS.iter().find(|(entry, _)| *entry == part);
        match (self, apart) {
            (Self::Apart, Some((_, norm))) => (*norm).into(),
            _ => format!("{part}_norm"),
        }
    }

    /// [`hyper`], its entries' norms named so.
    fn hyper(self, arithmetic: HyperArithmetic) -> HyperSpec {
        let norms = match self {
            Self::Pattern => BTreeMap::new(),
            Self::Apart => {
                BTreeMap::from(GLM_NORMS.map(|(entry, norm)| (entry.into(), norm.into())))
            }
        };
        HyperSpec {
            norms,
            ..hyper(arithmetic)
        }
    }
}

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

fn feed() -> GatedSpec {
    GatedSpec::new(INNER, SwigluArithmetic::DEFAULT)
}

fn ends() -> TableSpec {
    TableSpec {
        vocab: VOCAB,
        logits: None,
        embedding: Name::root("embed"),
        head: Name::root("head"),
        tied: false,
    }
}

/// A layer of attention and a feed, each entering the streams by its own word, as DeepSeek-V4.1's layers do.
fn spec<C>(arithmetic: HyperArithmetic) -> Spec<C>
where
    C: Choices<TokenMixer = Attention, Feed = Gated, Shortcut = HyperConnections, Ends = Table>,
{
    spec_of(hyper(arithmetic), &feed())
}

/// The same, joined by `hyper`, its feeds `feed`.
fn spec_of<C>(hyper: HyperSpec, feed: &GatedSpec) -> Spec<C>
where
    C: Choices<TokenMixer = Attention, Feed = Gated, Shortcut = HyperConnections, Ends = Table>,
{
    Spec::new(HIDDEN)
        .joins(hyper)
        .ends(ends())
        .layers(LAYERS.into(), |layer| {
            layer.token_mixer(attention(0), "attn").after("attn");
            layer.feed(feed.clone(), "ffn").after("ffn");
        })
        .last("norm")
}

/// The join of [`guessing`], its epsilons [`JOIN_EPS`] and [`RESIDUAL_EPS`].
fn join() -> ConcatJoinSpec {
    let mut join = ConcatJoinSpec::new(JOIN_EPS);
    join.residual.eps = RESIDUAL_EPS;
    join
}

/// [`spec`]'s model under GLM-5's prefix, its norms named as GLM-5's, its rows `bf16`, and after its layers, a layer that guesses joined
/// as `join` says, under its own name as GLM-5's is: attention over pairs, then a feed, each entering by its own norm, and a norm before
/// the head.
fn guessing(arithmetic: HyperArithmetic, join: ConcatJoinSpec) -> Spec<SideBySide> {
    let draft = |draft: &mut spec::Drafting<SideBySide>| {
        draft.layer("", |layer| {
            layer
                .token_mixer(attention(1), "self_attn")
                .after("input_layernorm");
            layer.feed(feed(), "mlp").after("post_attention_layernorm");
        });
        draft.last("shared_head.norm");
    };
    spec_of(Naming::Apart.hyper(arithmetic), &feed())
        .rows(DType::BF16)
        .within(WITHIN)
        .draft(join, Name::under(DRAFT), draft)
}

/// Every tensor of [`spec`]'s model, its norms named as `naming` says, under `within` but for the ends.
fn weights(within: Option<&str>, naming: Naming) -> TensorFile {
    let mut file = TensorFile::default();
    let put = made::put;
    for layer in 0..LAYERS {
        let at = joined(within, &format!("layers.{layer}"));
        for (product, shape) in [
            ("q_proj", [8, HIDDEN]),
            ("k_proj", [4, HIDDEN]),
            ("v_proj", [4, HIDDEN]),
            ("o_proj", [HIDDEN, 8]),
        ] {
            put(&mut file, &format!("{at}.attn.{product}.weight"), &shape);
        }
        for (product, shape) in [
            ("gate_proj", [INNER, HIDDEN]),
            ("up_proj", [INNER, HIDDEN]),
            ("down_proj", [HIDDEN, INNER]),
        ] {
            put(&mut file, &format!("{at}.ffn.{product}.weight"), &shape);
        }
        for part in ["attn", "ffn"] {
            let norm = naming.norm(part);
            put(&mut file, &format!("{at}.{norm}.weight"), &[HIDDEN]);
            put(
                &mut file,
                &format!("{at}.hc_{part}_fn"),
                &[MIXES, STREAMS * HIDDEN],
            );
            put(&mut file, &format!("{at}.hc_{part}_base"), &[MIXES]);
            put(&mut file, &format!("{at}.hc_{part}_scale"), &[3]);
        }
    }
    put(&mut file, &joined(within, "norm.weight"), &[HIDDEN]);
    put(&mut file, "embed.weight", &[VOCAB, HIDDEN]);
    put(&mut file, "head.weight", &[VOCAB, HIDDEN]);
    file
}

/// Every tensor of [`guessing`]'s model: [`weights`] under GLM-5's prefix, its norms named as GLM-5's, and its layer that guesses', its
/// join, residual and parts named as GLM-5 names them, its made-up attention's products not.
fn guessing_weights() -> TensorFile {
    let mut file = weights(Some(WITHIN), Naming::Apart);
    let put = made::put;
    let at = format!("{WITHIN}.{DRAFT}");
    for norm in [
        "enorm",
        "hnorm",
        "input_layernorm",
        "post_attention_layernorm",
        "shared_head.norm",
    ] {
        put(&mut file, &format!("{at}.{norm}.weight"), &[HIDDEN]);
    }
    put(
        &mut file,
        &format!("{at}.eh_proj.weight"),
        &[HIDDEN, 2 * HIDDEN],
    );
    for (product, shape) in [
        ("self_attn.q_proj", [8, HIDDEN]),
        ("self_attn.k_proj", [4, HIDDEN]),
        ("self_attn.v_proj", [4, HIDDEN]),
        ("self_attn.o_proj", [HIDDEN, 8]),
        ("mlp.gate_proj", [INNER, HIDDEN]),
        ("mlp.up_proj", [INNER, HIDDEN]),
        ("mlp.down_proj", [HIDDEN, INNER]),
    ] {
        put(&mut file, &format!("{at}.{product}.weight"), &shape);
    }
    file
}

/// [`spec`]'s model, written by hand: its settings the residual's arithmetic.
struct ByHand;

impl Model for ByHand {
    type Config = HyperArithmetic;
    type Quant = Dense;
    type TokenMixer = Attention;
    type Feed = Gated;
    type Tokens = NoTokens;
    type Shortcut = HyperConnections;
    type Ends = Table;
    type Join = NoDraft;

    /// Attention, writing a state of its own, then a feed, in each layer.
    fn layout(_: &HyperArithmetic) -> rheon_core::Result<Layout> {
        let attention = |state| {
            Work::TokenMixer(
                StateUse {
                    state,
                    effect: Effect::Writes,
                }
                .into(),
            )
        };
        Ok((0..LAYERS)
            .flat_map(|layer| [attention(layer), Work::Feed(())])
            .collect())
    }

    fn mix_reads(arithmetic: &HyperArithmetic) -> MixReads {
        settings(*arithmetic).mix_reads()
    }
}

/// The residual's settings, written out, of rows of `f32`.
const fn settings(arithmetic: HyperArithmetic) -> HyperParams {
    HyperParams {
        dtype: DType::F32,
        hidden: HIDDEN,
        streams: STREAMS,
        norm_eps: 1e-6,
        mix_eps: 1e-5,
        rounds: ROUNDS,
        arithmetic,
    }
}

/// What loads from `file` onto `backend`, rows of `f32`.
fn loading<'a>(
    backend: &'a Backend,
    file: &'a TensorFile,
) -> LoadCx<'a, Backend, Dense, TensorFile> {
    let loader = Loader {
        backend,
        format: &Dense,
        source: file,
    };
    LoadCx::new(loader, DType::F32, HIDDEN)
}

/// The trunk of [`spec`]'s model, a model `M` of its choices, its residual of `shortcut`'s settings, without a layer that guesses: its
/// attention, feeds and ends loaded from `file` by their descriptions, under `within`, each layer's feed stacked as `stacked` says, its
/// residual's weights read by their names, its norms named as `naming` says.
fn loaded<M>(
    shortcut: HyperParams,
    (within, naming): (Option<&str>, Naming),
    stacked: [bool; LAYERS as usize],
    file: &TensorFile,
) -> Loaded<M, Backend>
where
    M: Model<
            Quant = Dense,
            TokenMixer = Attention,
            Feed = Gated,
            Tokens = NoTokens,
            Shortcut = HyperConnections,
            Ends = Table,
        >,
    M::Join: DraftJoin<Backend, Dense>,
{
    let backend = Backend::new();
    let loader = Loader {
        backend: &backend,
        format: &Dense,
        source: file,
    };
    let tensor = |name: &str, shape: &[usize]| loader.tensor(name, shape).unwrap();
    let joins = |at: &str, part: &str| HyperWeights {
        norm: tensor(&format!("{at}.{}.weight", naming.norm(part)), &[HIDDEN]),
        mix: tensor(&format!("{at}.hc_{part}_fn"), &[MIXES, STREAMS * HIDDEN]),
        base: tensor(&format!("{at}.hc_{part}_base"), &[MIXES]),
        scale: tensor(&format!("{at}.hc_{part}_scale"), &[3]),
    };

    let mut cx = LoadCx::new(loader, shortcut.dtype, HIDDEN);
    let (mut states, mut parts) = (Vec::new(), Vec::new());
    for layer in 0..LAYERS {
        let at = joined(within, &format!("layers.{layer}"));
        let used = StateUse {
            state: layer,
            effect: Effect::Writes,
        };
        let attention = attention(0);
        states.extend(LoadTokenMixer::<_, _, Attention>::states(&attention, &cx, &[used]).unwrap());
        let attended =
            LoadTokenMixer::<_, _, Attention>::load(&attention, &mut cx, &format!("{at}.attn"));
        let (params, weights) = attended.unwrap();
        parts.push(Part::token_mixer(
            used.into(),
            params,
            weights,
            joins(&at, "attn"),
        ));
        let fed = LoadFeed::<_, _, Gated>::load(&feed(), &mut cx, &format!("{at}.ffn"));
        let (params, weights) = fed.unwrap();
        let params = SwigluParams {
            stacked: stacked[usize::from(layer)],
            ..params
        };
        parts.push(Part::feed(params, weights, joins(&at, "ffn")));
    }
    Loaded {
        states,
        parts,
        shortcut,
        last: tensor(&joined(within, "norm.weight"), &[HIDDEN]),
        ends: LoadEnds::<_, _, Table>::load(&ends(), &mut cx, None).unwrap(),
        draft: None,
    }
}

/// [`ByHand`] of `file`, rows of `f32`.
fn by_hand(arithmetic: HyperArithmetic, file: &TensorFile) -> Decoder<ByHand, Backend> {
    let model = loaded(
        settings(arithmetic),
        (None, Naming::Pattern),
        [false; 2],
        file,
    );
    Decoder::new(Arc::new(Backend::new()), arithmetic, model).unwrap()
}

/// [`guessing`]'s model, written by hand: [`ByHand`], and a layer that guesses joined by two rows side by side, of a plain residual
/// of its own.
struct Guessing;

impl Model for Guessing {
    type Config = HyperArithmetic;
    type Quant = Dense;
    type TokenMixer = Attention;
    type Feed = Gated;
    type Tokens = NoTokens;
    type Shortcut = HyperConnections;
    type Ends = Table;
    type Join = ConcatJoin;

    fn layout(arithmetic: &HyperArithmetic) -> rheon_core::Result<Layout> {
        ByHand::layout(arithmetic)
    }

    fn mix_reads(arithmetic: &HyperArithmetic) -> MixReads {
        ByHand::mix_reads(arithmetic)
    }

    /// Attention over pairs, writing a state after the trunk's, then a feed.
    fn draft(_: &HyperArithmetic) -> rheon_core::Result<Option<DraftLayout>> {
        Ok(Some(DraftLayout {
            parts: vec![Work::TokenMixer(pairs().into()), Work::Feed(())],
            waiting: LAYERS + 1,
        }))
    }
}

/// The state that [`Guessing`]'s attention writes, over pairs.
const fn pairs() -> StateUse {
    StateUse {
        state: LAYERS,
        effect: Effect::Writes,
    }
}

/// [`Guessing`] of `file`, rows of `bf16`: [`loaded`]'s trunk, and its layer that guesses' weights read by GLM-5's names, its
/// attention and feed loaded by their descriptions.
fn guessing_by_hand(arithmetic: HyperArithmetic, file: &TensorFile) -> Decoder<Guessing, Backend> {
    let dtype = DType::BF16;
    let shortcut = HyperParams {
        dtype,
        ..settings(arithmetic)
    };
    let trunk = loaded::<Guessing>(shortcut, (Some(WITHIN), Naming::Apart), [false; 2], file);

    let backend = Backend::new();
    let loader = Loader {
        backend: &backend,
        format: &Dense,
        source: file,
    };
    let at = |name: &str| format!("{WITHIN}.{DRAFT}.{name}");
    let norm = |name: &str| {
        loader
            .tensor(&at(&format!("{name}.weight")), &[HIDDEN])
            .unwrap()
    };
    let entry = |name: &str| PlainWeights { norm: norm(name) };
    let join = (
        ConcatJoinParams {
            dtype,
            hidden: HIDDEN,
            eps: JOIN_EPS,
        },
        ConcatJoinWeights {
            embed_norm: norm("enorm"),
            row_norm: norm("hnorm"),
            join: loader.matrix(&at("eh_proj"), HIDDEN, 2 * HIDDEN).unwrap(),
        },
    );
    let last = norm("shared_head.norm");

    let mut cx = LoadCx::new(loader, dtype, HIDDEN);
    let attention = attention(1);
    let states = LoadTokenMixer::<_, _, Attention>::states(&attention, &cx, &[pairs()]).unwrap();
    let attended = LoadTokenMixer::<_, _, Attention>::load(&attention, &mut cx, &at("self_attn"));
    let (params, weights) = attended.unwrap();
    let attended = Part::token_mixer(pairs().into(), params, weights, entry("input_layernorm"));
    let (params, weights) = LoadFeed::<_, _, Gated>::load(&feed(), &mut cx, &at("mlp")).unwrap();
    let fed = Part::feed(params, weights, entry("post_attention_layernorm"));

    let draft = LoadedDraft {
        states,
        parts: vec![attended, fed],
        shortcut: PlainParams {
            dtype,
            hidden: HIDDEN,
            norm_eps: RESIDUAL_EPS,
            rounding: NormRounding::Twice,
        },
        join,
        last,
    };
    let model = Loaded {
        draft: Some(draft),
        ..trunk
    };
    Decoder::new(Arc::new(Backend::new()), arithmetic, model).unwrap()
}

/// The bits of the scores of each head that `model`, of `config`, gives from its empty `state`: [`PROMPT`] read, then a token decoded,
/// guessed after with the next.
fn guessed<A: Drive<Backend>>(model: &A, config: &A::Config, state: A::State) -> Vec<u32> {
    let backend = Backend::new();
    let mut sequence = Sequence::new(state);
    let mut scores = step(&backend, (model, config), &mut sequence, &PROMPT, None);
    scores.extend(step(
        &backend,
        (model, config),
        &mut sequence,
        &[3],
        Some(5),
    ));
    scores.into_iter().map(f32::to_bits).collect()
}

#[test]
fn an_entry_names_its_norm_and_mixes_beside_it_and_the_last_merge_its_norm() {
    let names: Vec<String> = spec::<Hyper>(CARRIED)
        .resolve()
        .unwrap()
        .names()
        .into_iter()
        .collect();

    let mut want = vec!["embed".to_owned(), "head".into(), "norm".into()];
    for layer in 0..LAYERS {
        let at = format!("layers.{layer}");
        let products = ["q", "k", "v", "o"].map(|p| format!("{at}.attn.{p}_proj"));
        let feed = ["gate", "up", "down"].map(|p| format!("{at}.ffn.{p}_proj"));
        want.extend(products.into_iter().chain(feed));
        for part in ["attn", "ffn"] {
            let beside = [format!("{part}_norm")].into_iter();
            let mixes = ["fn", "base", "scale"].map(|m| format!("hc_{part}_{m}"));
            want.extend(beside.chain(mixes).map(|name| format!("{at}.{name}")));
        }
    }
    want.sort();
    assert_eq!(names, want);

    // An entry not under another name has its tensors at the root.
    let names = spec::Named::names(&hyper(CARRIED), Some("attn"));
    assert_eq!(
        names,
        ["attn_norm", "hc_attn_fn", "hc_attn_base", "hc_attn_scale"]
    );
}

#[test]
fn an_entry_named_by_patterns_of_ones_own_loads_by_them() {
    let own = HyperSpec {
        names: ["{}.norm", "{}.mix", "mixes.{}.base", "mixes.{}.scale"].map(String::from),
        ..hyper(CARRIED)
    };
    let names = spec::Named::names(&own, Some("layers.0.attn"));
    let want = [
        "layers.0.attn.norm",
        "layers.0.attn.mix",
        "layers.0.mixes.attn.base",
        "layers.0.mixes.attn.scale",
    ];
    assert_eq!(names, want);

    // Its tensors as the patterns name them, the norm's weight `.weight`.
    let mut file = TensorFile::default();
    made::put(&mut file, "layers.0.attn.norm.weight", &[HIDDEN]);
    made::put(&mut file, "layers.0.attn.mix", &[MIXES, STREAMS * HIDDEN]);
    made::put(&mut file, "layers.0.mixes.attn.base", &[MIXES]);
    made::put(&mut file, "layers.0.mixes.attn.scale", &[3]);
    let backend = Backend::new();
    let mut cx = loading(&backend, &file);
    let entry = LoadShortcut::<_, _, HyperConnections>::entry(&own, &mut cx, "layers.0.attn");
    let weights = entry.unwrap();
    let stored = |name: &str| &file.tensors[name].1;
    assert_eq!(
        &weights.norm.to_bytes(),
        stored("layers.0.attn.norm.weight")
    );
    assert_eq!(&weights.mix.to_bytes(), stored("layers.0.attn.mix"));
    assert_eq!(&weights.base.to_bytes(), stored("layers.0.mixes.attn.base"));
    assert_eq!(
        &weights.scale.to_bytes(),
        stored("layers.0.mixes.attn.scale")
    );
}

#[test]
fn an_entry_names_its_norm_apart_by_its_last_segment() {
    // GLM-5's: `attn` and `ffn` name their norms apart; their mixes, and an entry not listed, follow the patterns.
    let glm = Naming::Apart.hyper(CARRIED);
    let beside = |hyper: &HyperSpec, entry| spec::Named::names(hyper, Some(entry));
    let want = [
        "layers.0.input_layernorm",
        "layers.0.hc_attn_fn",
        "layers.0.hc_attn_base",
        "layers.0.hc_attn_scale",
    ];
    assert_eq!(beside(&glm, "layers.0.attn"), want);
    let ffn = beside(&glm, "layers.0.ffn");
    assert_eq!(ffn[0], "layers.0.post_attention_layernorm");
    assert_eq!(beside(&glm, "layers.0.other")[0], "layers.0.other_norm");

    // A norm named apart beside patterns of one's own, which name the rest.
    let own = HyperSpec {
        names: ["{}.norm", "{}.mix", "mixes.{}.base", "mixes.{}.scale"].map(String::from),
        norms: BTreeMap::from([("attn".into(), "attention_norm".into())]),
        ..hyper(CARRIED)
    };
    let want = [
        "layers.0.attention_norm",
        "layers.0.attn.mix",
        "layers.0.mixes.attn.base",
        "layers.0.mixes.attn.scale",
    ];
    assert_eq!(beside(&own, "layers.0.attn"), want);
    assert_eq!(beside(&own, "layers.0.ffn")[0], "layers.0.ffn.norm");

    // A spec names each layer's norms apart, and none by the pattern.
    let resolved = spec_of::<Hyper>(glm, &feed()).resolve().unwrap();
    let names = resolved.names();
    for layer in 0..LAYERS {
        for norm in ["input_layernorm", "post_attention_layernorm"] {
            assert!(
                names.contains(&format!("layers.{layer}.{norm}")),
                "{layer} {norm}"
            );
        }
    }
    assert!(
        !names.iter().any(|name| name.ends_with("_norm")),
        "{names:?}"
    );
}

#[test]
fn an_entry_of_no_streams_or_of_more_than_a_number_holds_is_refused_before_anything_is_read() {
    let (backend, file) = (Backend::new(), TensorFile::default());
    let mut cx = loading(&backend, &file);
    // None; one whose mixes' count overflows in its sum; one whose sum fits and whose product overflows.
    for streams in [0, usize::MAX, usize::MAX / 4] {
        let spec = HyperSpec::new(streams, ROUNDS, 1e-6, 1e-5);
        let entry = LoadShortcut::<_, _, HyperConnections>::entry(&spec, &mut cx, "layers.0.attn");
        assert_matches!(
            cause::<ResidualError>(&entry.map(drop).unwrap_err()),
            ResidualError::Hyper { .. },
            "{streams} streams"
        );
    }
}

#[test]
fn the_mixes_a_composed_residual_reads_are_its_descriptions() {
    for arithmetic in arithmetics() {
        let resolved = Arc::new(spec::<Hyper>(arithmetic).resolve().unwrap());
        let reads = <spec::Described<Hyper, Dense>>::mix_reads(&Running::from(resolved));
        assert_eq!(reads, settings(arithmetic).mix_reads(), "{arithmetic:?}");
    }
    assert_eq!(
        hyper(CARRIED).params(DType::BF16, HIDDEN),
        HyperParams {
            dtype: DType::BF16,
            ..settings(CARRIED)
        }
    );
}

#[test]
fn a_model_composed_of_hyper_connections_is_the_one_built_by_hand() {
    let file = weights(None, Naming::Pattern);
    let mut each = Vec::new();
    for arithmetic in arithmetics() {
        // A residual that reads mixes is built.
        let composed = build(
            spec::<Hyper>(arithmetic).resolve().unwrap(),
            Arc::new(Backend::new()),
            &Dense,
            &file,
        )
        .unwrap();

        // The same scores and kept rows at every step.
        let states = usize::from(LAYERS);
        let ran = made::steps(&composed, states);
        let by_hand = made::steps(&by_hand(arithmetic, &file), states);
        assert_eq!(ran, by_hand, "{arithmetic:?}");
        each.push(ran);
    }

    // Each arithmetic scores otherwise.
    let scores: Vec<Vec<Vec<u32>>> = (each.iter())
        .map(|ran| ran.iter().map(|(scores, _)| scores.clone()).collect())
        .collect();
    for (at, ours) in scores.iter().enumerate() {
        assert!(scores[at + 1..].iter().all(|theirs| theirs != ours), "{at}");
    }
}

#[test]
fn a_model_named_per_entry_its_feeds_stacked_as_laid_out_is_the_one_built_by_hand() {
    // Named as GLM-5 names it: layer 0's gate and up stored alike, layer 1's apart, its gate `bf16`.
    let mut file = weights(None, Naming::Apart);
    made::retype(&mut file, "layers.1.ffn.gate_proj.weight", DType::BF16);
    let laid_out = GatedSpec {
        gate_up: GateUp::AsLaidOut,
        ..feed()
    };

    for arithmetic in arithmetics() {
        let resolved = spec_of::<Hyper>(Naming::Apart.hyper(arithmetic), &laid_out)
            .resolve()
            .unwrap();
        let composed = build(resolved, Arc::new(Backend::new()), &Dense, &file).unwrap();

        // Each feed stacked as its layout says.
        let stacked: Vec<bool> = (composed.loaded().parts.iter())
            .filter_map(|part| match &part.work {
                Work::Feed((params, _)) => Some(params.stacked),
                _ => None,
            })
            .collect();
        assert_eq!(stacked, [true, false], "{arithmetic:?}");

        // The same scores and kept rows at every step as the model built by hand, of those names and flags.
        let hand = loaded(
            settings(arithmetic),
            (None, Naming::Apart),
            [true, false],
            &file,
        );
        let hand = Decoder::<ByHand, _>::new(Arc::new(Backend::new()), arithmetic, hand).unwrap();
        let states = usize::from(LAYERS);
        assert_eq!(
            made::steps(&composed, states),
            made::steps(&hand, states),
            "{arithmetic:?}"
        );
    }
}

#[test]
fn ranks_compare_a_specs_hyper_connections() {
    let [plain, entries, _, carried] =
        arithmetics().map(|arithmetic| Hyper::compared(&spec(arithmetic).resolve().unwrap()));
    assert_eq!(plain["joins"]["piece"], "hyper_connections");
    assert_eq!(
        entries["joins"]["settings"]["arithmetic"]["pre"],
        "Previous"
    );

    // Tensors' names aren't compared: a spec whose norms are named apart agrees with one named by pattern.
    let apart = Hyper::compared(
        &spec_of(Naming::Apart.hyper(CARRIED), &feed())
            .resolve()
            .unwrap(),
    );
    spec::agree(&carried, &apart).unwrap();

    // Specs alike but for how the head reads the streams.
    spec::agree(&carried, &carried.clone()).unwrap();
    let error = spec::agree(&entries, &carried).unwrap_err();
    assert_eq!(
        cause::<Difference>(&error).path,
        "joins.settings.arithmetic.merge"
    );
}

#[test]
fn a_model_composed_with_a_join_side_by_side_guesses_as_the_one_built_by_hand() {
    // A layer that guesses beside a merge that reads the last mix is refused, so the arithmetics whose merge doesn't: GLM-5's, the
    // default, and `pre` carried to entries alone.
    let file = guessing_weights();
    let arithmetics = arithmetics().into_iter();
    for arithmetic in arithmetics.filter(|arithmetic| arithmetic.merge != Merge::ByPre) {
        let built = |join| {
            let resolved = guessing(arithmetic, join).resolve().unwrap();
            build(resolved, Arc::new(Backend::new()), &Dense, &file).unwrap()
        };

        // The bits of both heads' scores, the layer that guesses scoring the decoded token.
        let composed = built(join());
        let own = guessed(&composed, composed.config(), composed.state().unwrap());
        let hand = guessing_by_hand(arithmetic, &file);
        let want = guessed(&hand, hand.config(), hand.state().unwrap());
        assert_eq!(own.len(), (PROMPT.len() + 2) * VOCAB);
        assert_eq!(own, want, "{arithmetic:?}");

        // Its residual rounding once guesses otherwise; the trunk scores as before.
        let mut once = join();
        once.residual.rounding = NormRounding::Once;
        let rounded = built(once);
        let other = guessed(&rounded, rounded.config(), rounded.state().unwrap());
        let (trunk, guess) = other.split_at(other.len() - VOCAB);
        assert_eq!(trunk, &own[..own.len() - VOCAB], "{arithmetic:?}");
        assert_ne!(guess, &own[own.len() - VOCAB..], "{arithmetic:?}");
    }
}

#[test]
fn a_join_side_by_side_is_made_with_one_epsilon_a_residual_rounding_twice_and_stored_weights() {
    let join = ConcatJoinSpec::new(JOIN_EPS);

    assert_eq!(join.eps, JOIN_EPS);
    assert_eq!(join.residual.eps, JOIN_EPS);
    assert_eq!(join.residual.rounding, NormRounding::Twice);
    assert_eq!(join.weights, WeightArithmetic::Stored);
    assert_eq!(join.names, ["enorm", "hnorm", "eh_proj"].map(String::from));
}

#[test]
fn a_join_side_by_side_loads_its_epsilon_and_its_residuals_apart() {
    let resolved = guessing(HyperArithmetic::DEFAULT, join())
        .resolve()
        .unwrap();
    let (backend, file) = (Backend::new(), guessing_weights());
    let loaded = spec::load(
        &resolved,
        &Arc::new(backend).into(),
        &Dense,
        &file,
        &spec::InMemory,
    )
    .unwrap();
    let draft = loaded.draft.unwrap();

    assert_eq!(
        draft.join.0,
        ConcatJoinParams {
            dtype: DType::BF16,
            hidden: HIDDEN,
            eps: JOIN_EPS,
        }
    );
    assert_eq!(
        draft.shortcut,
        PlainParams {
            dtype: DType::BF16,
            hidden: HIDDEN,
            norm_eps: RESIDUAL_EPS,
            rounding: NormRounding::Twice,
        }
    );
}

#[test]
fn a_join_side_by_side_names_its_tensors_under_the_layer_that_guesses_own() {
    let names: Vec<String> = guessing(HyperArithmetic::DEFAULT, join())
        .resolve()
        .unwrap()
        .names()
        .into_iter()
        .collect();

    // The trunk's under the prefix, but for the ends.
    let mut want = vec!["embed".to_owned(), "head".into(), format!("{WITHIN}.norm")];
    for layer in 0..LAYERS {
        let at = format!("{WITHIN}.layers.{layer}");
        let products = ["q", "k", "v", "o"].map(|p| format!("attn.{p}_proj"));
        let feed = ["gate", "up", "down"].map(|p| format!("ffn.{p}_proj"));
        let mut own: Vec<String> = products.into_iter().chain(feed).collect();
        for part in ["attn", "ffn"] {
            own.push(Naming::Apart.norm(part));
            own.extend(["fn", "base", "scale"].map(|m| format!("hc_{part}_{m}")));
        }
        want.extend(own.into_iter().map(|name| format!("{at}.{name}")));
    }

    // The layer that guesses', its join, residual and parts named as GLM-5 names them (its made-up attention's products not), under
    // its own name, none a level below it.
    let products = ["q", "k", "v", "o"].map(|p| format!("self_attn.{p}_proj"));
    let feed = ["gate", "up", "down"].map(|p| format!("mlp.{p}_proj"));
    let own = [
        "enorm",
        "hnorm",
        "eh_proj",
        "input_layernorm",
        "post_attention_layernorm",
        "shared_head.norm",
    ]
    .map(String::from);
    let drafted = products.into_iter().chain(feed).chain(own);
    want.extend(drafted.map(|name| format!("{WITHIN}.{DRAFT}.{name}")));
    want.sort();
    assert_eq!(names, want);

    // An entry and the last merge are its own plain norm, whatever the trunk's: not hyper-connections', nor a last merge of three
    // matrices.
    let streams = GatedStreamsSpec::new(STREAMS, 2, 1e-6);
    let hyper = hyper(CARRIED);
    assert_eq!(join().entry_names(&hyper, Some("x")), ["x"]);
    assert_eq!(join().last_names(&hyper, Some("x")), ["x"]);
    assert_eq!(join().entry_names(&streams, Some("x")), ["x"]);
    assert_eq!(join().last_names(&streams, Some("x")), ["x"]);
}

#[test]
fn a_join_side_by_side_is_compared_with_its_residual() {
    let compared =
        |join| SideBySide::compared(&guessing(HyperArithmetic::DEFAULT, join).resolve().unwrap());
    let own = compared(join());
    assert_eq!(own["draft"]["join"]["piece"], "concat_join");
    spec::agree(&own, &compared(join())).unwrap();

    // Its norms' epsilon, its residual's, and where its residual rounds, each apart.
    let residual = |change: fn(&mut PlainSpec)| {
        let mut join = join();
        change(&mut join.residual);
        join
    };
    let changed = [
        (
            ConcatJoinSpec {
                eps: RESIDUAL_EPS,
                ..join()
            },
            "eps",
        ),
        (residual(|r| r.eps = JOIN_EPS), "residual.settings.eps"),
        (
            residual(|r| r.rounding = NormRounding::Once),
            "residual.settings.rounding",
        ),
    ];
    for (join, at) in changed {
        let error = spec::agree(&own, &compared(join)).unwrap_err();
        let at = format!("draft.join.settings.{at}");
        assert_eq!(cause::<Difference>(&error).path, at);
    }
}
