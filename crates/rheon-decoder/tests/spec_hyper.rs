//! Hyper-connections described: the tensors an entry names beside it, by default or by patterns of one's own, and the last merge's
//! norm; sizes refused before anything is read; their settings and the mixes their residual reads, of the description; and a model
//! composed of them, under each way of reading mixes, which gives the logits and kept rows of the same model built by hand.

use std::{assert_matches, sync::Arc};

use rheon_backend_cpu::Backend;
use rheon_core::{
    DType, Dense, Error, TensorFile,
    ir::{Effect, StateUse},
};
use rheon_decoder::{
    Decoder, Gated, Layout, Loaded, Model, NoDraft, NoTokens, Part, Table, Work,
    spec::{
        self, AttentionSpec, ComparedChoices as _, Composed, DescribesShortcut as _, GatedSpec,
        GroupedSpec, HeadSizes, HyperSpec, LoadCx, LoadEnds, LoadFeed, LoadMixer, LoadShortcut,
        Name, Running, Spec, TableSpec, build,
    },
};
use rheon_layers::{
    attn::{Frequencies, Scaling},
    base::load::Loader,
    ffn::SwigluArithmetic,
    residual::{
        HyperArithmetic, HyperConnections, HyperParams, HyperWeights, Merge, MixReads, MixesFrom,
        NormRounding, PreFrom, Streams as _, WriteBack,
    },
};
use rheon_mixers::Attention;

mod made;

/// Attention and a gated feed, joined by hyper-connections.
type Hyper = Composed<Attention, Gated, HyperConnections>;

const HIDDEN: usize = 8;
const INNER: usize = 16;
const VOCAB: usize = 11;
const STREAMS: usize = 2;
const ROUNDS: usize = 4;
const LAYERS: u16 = 2;
/// A sublayer's mixes: `pre`, `post` and `comb`.
const MIXES: usize = (2 + STREAMS) * STREAMS;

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

fn attention() -> AttentionSpec<GroupedSpec, (), (), (), Frequencies> {
    AttentionSpec {
        heads: HeadSizes {
            heads: 2,
            key_heads: 1,
            key: 4,
            value: 4,
            scale: 0.5,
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
fn spec(arithmetic: HyperArithmetic) -> Spec<Hyper> {
    Spec::<Hyper>::new(HIDDEN)
        .joins(hyper(arithmetic))
        .ends(ends())
        .layers(LAYERS.into(), |layer| {
            layer.mixer(attention(), "attn").after("attn");
            layer.feed(feed(), "ffn").after("ffn");
        })
        .last("norm")
}

/// Every tensor of [`spec`]'s model, as DeepSeek-V4.1 names them.
fn weights() -> TensorFile {
    let mut file = TensorFile::default();
    let put = made::put;
    for layer in 0..LAYERS {
        let at = format!("layers.{layer}");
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
            put(&mut file, &format!("{at}.{part}_norm.weight"), &[HIDDEN]);
            put(
                &mut file,
                &format!("{at}.hc_{part}_fn"),
                &[MIXES, STREAMS * HIDDEN],
            );
            put(&mut file, &format!("{at}.hc_{part}_base"), &[MIXES]);
            put(&mut file, &format!("{at}.hc_{part}_scale"), &[3]);
        }
    }
    put(&mut file, "norm.weight", &[HIDDEN]);
    put(&mut file, "embed.weight", &[VOCAB, HIDDEN]);
    put(&mut file, "head.weight", &[VOCAB, HIDDEN]);
    file
}

/// [`spec`]'s model, written by hand: its settings the residual's arithmetic.
struct ByHand;

impl Model for ByHand {
    type Config = HyperArithmetic;
    type Quant = Dense;
    type Mixer = Attention;
    type Feed = Gated;
    type Tokens = NoTokens;
    type Shortcut = HyperConnections;
    type Ends = Table;
    type Join = NoDraft;

    /// Attention, writing a state of its own, then a feed, in each layer.
    fn layout(_: &HyperArithmetic) -> rheon_core::Result<Layout> {
        let attention = |state| {
            Work::Mixer(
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

/// The residual's settings, written out.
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

/// [`ByHand`] of `file`: its attention, feeds and ends loaded by their descriptions, its residual's weights read by their names.
fn by_hand(arithmetic: HyperArithmetic, file: &TensorFile) -> Decoder<ByHand, Backend> {
    let backend = Arc::new(Backend::new());
    let loader = Loader {
        backend: &*backend,
        format: &Dense,
        source: file,
    };
    let tensor = |name: &str, shape: &[usize]| loader.tensor(name, shape).unwrap();
    let joins = |at: &str, part: &str| HyperWeights {
        norm: tensor(&format!("{at}.{part}_norm.weight"), &[HIDDEN]),
        mix: tensor(&format!("{at}.hc_{part}_fn"), &[MIXES, STREAMS * HIDDEN]),
        base: tensor(&format!("{at}.hc_{part}_base"), &[MIXES]),
        scale: tensor(&format!("{at}.hc_{part}_scale"), &[3]),
    };

    let mut cx = LoadCx::new(loader, DType::F32, HIDDEN);
    let (mut states, mut parts) = (Vec::new(), Vec::new());
    for layer in 0..LAYERS {
        let at = format!("layers.{layer}");
        let used = StateUse {
            state: layer,
            effect: Effect::Writes,
        };
        let attention = attention();
        states.extend(LoadMixer::<_, _, Attention>::states(&attention, &cx, &[used]).unwrap());
        let attended =
            LoadMixer::<_, _, Attention>::load(&attention, &mut cx, &format!("{at}.attn"));
        let (params, weights) = attended.unwrap();
        parts.push(Part::mixer(
            used.into(),
            params,
            weights,
            joins(&at, "attn"),
        ));
        let fed = LoadFeed::<_, _, Gated>::load(&feed(), &mut cx, &format!("{at}.ffn"));
        let (params, weights) = fed.unwrap();
        parts.push(Part::feed(params, weights, joins(&at, "ffn")));
    }
    let model = Loaded {
        states,
        parts,
        shortcut: settings(arithmetic),
        last: tensor("norm.weight", &[HIDDEN]),
        ends: LoadEnds::<_, _, Table>::load(&ends(), &mut cx, None).unwrap(),
        draft: None,
    };
    Decoder::new(backend, arithmetic, model).unwrap()
}

#[test]
fn an_entry_names_its_norm_and_mixes_beside_it_and_the_last_merge_its_norm() {
    let names: Vec<String> = spec(CARRIED)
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
fn an_entry_of_no_streams_or_of_more_than_a_number_holds_is_refused_before_anything_is_read() {
    let (backend, file) = (Backend::new(), TensorFile::default());
    let mut cx = loading(&backend, &file);
    // None; one whose mixes' count overflows in its sum; one whose sum fits and whose product overflows.
    for streams in [0, usize::MAX, usize::MAX / 4] {
        let spec = HyperSpec::new(streams, ROUNDS, 1e-6, 1e-5);
        let entry = LoadShortcut::<_, _, HyperConnections>::entry(&spec, &mut cx, "layers.0.attn");
        assert_matches!(entry.map(|_| ()), Err(Error::Shape(m)) if m.contains("streams of"), "{streams}");
    }
}

#[test]
fn the_mixes_a_composed_residual_reads_are_its_descriptions() {
    for arithmetic in arithmetics() {
        let resolved = Arc::new(spec(arithmetic).resolve().unwrap());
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
    let file = weights();
    let mut each = Vec::new();
    for arithmetic in arithmetics() {
        // A residual that reads mixes is built.
        let composed = build(
            spec(arithmetic).resolve().unwrap(),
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
fn ranks_compare_a_specs_hyper_connections() {
    let [plain, entries, _, carried] =
        arithmetics().map(|arithmetic| Hyper::compared(&spec(arithmetic).resolve().unwrap()));
    assert_eq!(plain["joins"]["piece"], "hyper_connections");
    assert_eq!(
        entries["joins"]["settings"]["arithmetic"]["pre"],
        "Previous"
    );

    // Specs alike but for how the head reads the streams.
    spec::agree(&carried, &carried.clone()).unwrap();
    let error = spec::agree(&entries, &carried).unwrap_err();
    assert_matches!(error, Error::InvalidConfig(m) if m.contains("at `joins.settings.arithmetic.merge`: \"Mean\" here, \"ByPre\" there"));
}
