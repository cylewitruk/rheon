//! Pieces of two kinds of mixers, described: gated delta attention, whose convolution is stored channel by channel, attention whose
//! queries' matrix holds its gates, with norms of heads and a rotation of part of each, and a feed scaled by a gate; and n-grams before
//! some layers, their tables whole or in shards. A model of them loaded from its spec is the model built by hand of the same tensors,
//! its tables in memory or rows the host gathers. A gated feed's gate and up stacked as described, or as a checkpoint lays them out.

use std::{
    assert_matches,
    convert::Infallible,
    sync::{Arc, Mutex},
};

use rheon_backend_cpu::{Backend, Buffer, Matrix};
use rheon_core::{
    Architecture as _, DType, Dense, Drive, Profile, Result, Sequence, TensorDesc, TensorFile,
    TensorSource, TensorView, WeightArithmetic,
    ir::{Effect, PlanCtx, StateUse, StepPlan, StepShape},
    lower::Arch,
};
use rheon_decoder::spec::Difference;
use rheon_decoder::spec::LayerLoadError;
use rheon_decoder::spec::{LoadOn, ResolveError};
use rheon_decoder::{
    Decoder, Gated, GatedWeights, Layout, Loaded, Model, NGrams, NGramsParams, NGramsWeights,
    NoDraft, Part, Scaled, ScaledParams, ScaledWeights, Table, TableParams, TableWeights, Tables,
    Work,
    spec::{
        self, AttentionSpec, ComparedChoices as _, Composed, GateUp, GatedDeltaNames,
        GatedDeltaSpec, GatedGroupedSpec, GatedSpec, GroupedSpec, HeadSizes, InMemory, Layer,
        LoadCx, LoadFeed, LoadKeys as _, LoadTokenMixer, LoadTokens, NGramsSpec, Name, Passed,
        PlainSpec, RmsHeadsSpec, ScaledSpec, Spec, TableSpec, UsedState, build, build_shared, load,
    },
};
use rheon_layers::embed::EmbeddingError;
use rheon_layers::{
    attn::{AttendParams, Frequencies, Scaling, Softmax, sources::All},
    base::{Loader, Product},
    ffn::{SwigluArithmetic, SwigluParams, SwigluWeights},
    residual::{NormRounding, Plain, PlainParams, PlainWeights},
    ssm::{GatedDeltaArithmetic, GatedDeltaParams, GatedDeltaWeights, OutputGate},
};
use rheon_mixers::TokenMixerError;
use rheon_mixers::{
    Attention, AttentionParams, AttentionWeights, Either, GatedDelta, GatedDeltaLayer,
    GatedGrouped, GatedGroupedWeights, Grouped, GroupedWeights, Or, PartialRotary, RmsHeads,
    RmsHeadsWeights,
};
use rheon_states::{self, KeptPaired, Paired, Recurrent, Rows, State, States};
use rheon_testing::cause;
use rheon_testing::host::HostRows;

mod made;

const T: DType = DType::F32;
const HIDDEN: usize = 8;
const VOCAB: usize = 11;
const INNER: usize = 16;
const EPS: f32 = 1e-6;

/// Where these load: on a backend alone.
fn on() -> LoadOn<'static, Backend> {
    Arc::new(Backend::new()).into()
}

/// Attention over all rows, gated, its heads normed and turned in part.
type Full = Attention<GatedGrouped, All, Softmax, RmsHeads, PartialRotary>;

type TokenMixer = Either<GatedDelta, Full>;

type Feed = Scaled<Gated>;

type Choices = Composed<TokenMixer, Feed>;

type Described = Decoder<spec::Described<Choices, Dense>, Backend>;

/// The same, and n-grams.
type Tokened = Composed<TokenMixer, Feed, Plain, Table, NGrams>;

/// Gated delta attention, then attention, then gated delta attention again, each followed by a scaled feed.
const KINDS: [bool; 3] = [true, false, true];

/// The layers that n-grams come before: the first, whose tables are whole, and the last, whose tables are in [`SHARDS`].
const NGRAMS: [bool; 3] = [true, false, true];

/// Rows of the n-grams' tables, as their hash has them.
const ROWS: usize = 48;

/// Shards of the last layer's tables, of as many rows each.
const SHARDS: usize = 3;

/// The token that ends an n-gram's history.
const END: u32 = 5;

const ATTEND: AttendParams = AttendParams {
    dtype: T,
    heads: 2,
    key_heads: 1,
    key: 4,
    value: 4,
    scale: 0.5,
};

const DELTA: GatedDeltaParams = GatedDeltaParams {
    dtype: T,
    hidden: HIDDEN,
    key_heads: 1,
    value_heads: 2,
    key_dim: 4,
    value_dim: 4,
    taps: 3,
    norm_eps: EPS,
    gate: OutputGate::Silu,
};

const ARITHMETIC: GatedDeltaArithmetic = GatedDeltaArithmetic {
    profile: Profile::Native,
    qkv: WeightArithmetic::Stored,
    z: WeightArithmetic::Stored,
    b: WeightArithmetic::Stored,
    a: WeightArithmetic::Stored,
    o: WeightArithmetic::Stored,
};

/// Turns the first two of a head's four channels.
const fn frequencies() -> Frequencies {
    Frequencies {
        dim: 2,
        theta: 10_000.0,
        scaling: Scaling::None,
    }
}

fn delta() -> GatedDeltaSpec {
    GatedDeltaSpec {
        key_heads: DELTA.key_heads,
        value_heads: DELTA.value_heads,
        key_dim: DELTA.key_dim,
        value_dim: DELTA.value_dim,
        taps: DELTA.taps,
        norm_eps: DELTA.norm_eps,
        gate: DELTA.gate,
        arithmetic: ARITHMETIC,
        names: GatedDeltaNames::default(),
    }
}

fn attention() -> AttentionSpec<GatedGroupedSpec, (), (), RmsHeadsSpec, Frequencies> {
    AttentionSpec {
        heads: HeadSizes {
            heads: ATTEND.heads,
            key_heads: ATTEND.key_heads,
            key: ATTEND.key,
            value: ATTEND.value,
            scale: ATTEND.scale,
        },
        shift: 0,
        keys: GatedGroupedSpec::default(),
        reading: (),
        combine: (),
        norms: RmsHeadsSpec::new(EPS),
        rotation: frequencies(),
    }
}

fn scaled() -> ScaledSpec<GatedSpec> {
    ScaledSpec {
        feed: GatedSpec::new(INNER, SwigluArithmetic::DEFAULT),
        under: "shared_expert".into(),
        gate: "shared_expert_gate".into(),
    }
}

/// Where each kind's tensors are, under a layer's.
const fn mixer_name(delta: bool) -> &'static str {
    if delta { "linear_attn" } else { "self_attn" }
}

/// A spec of the model's settings, nothing declared yet.
fn bare<C: spec::Choices<Shortcut = Plain, Ends = Table>>() -> Spec<C> {
    Spec::<C>::new(HIDDEN)
        .joins(PlainSpec {
            eps: EPS,
            rounding: NormRounding::Once,
        })
        .ends(TableSpec {
            vocab: VOCAB,
            logits: None,
            embedding: Name::under("embed_tokens"),
            head: Name::under("embed_tokens"),
            tied: true,
        })
        .last("norm")
        .within("model")
}

fn spec() -> Spec<Choices> {
    spec_with(|_, _| {})
}

/// The n-grams' description.
fn ngrams() -> NGramsSpec {
    let p = made::ngrams(1, HIDDEN, END);
    NGramsSpec::new(p.hash, [ROWS, p.width], [p.taps, p.dilation], 1, p.eps)
}

/// The model and n-grams before the layers [`NGRAMS`] says.
fn tokened() -> Spec<Tokened> {
    spec_with(|layer, n| {
        if NGRAMS[n] {
            layer.tokens(ngrams(), "ple");
        }
    })
}

/// A spec of choices `C` of the model's mixers and feeds, each layer's other parts declared first as `before` says of it and its
/// number.
fn spec_with<C>(mut before: impl FnMut(&mut Layer<'_, C>, usize)) -> Spec<C>
where
    C: spec::Choices<TokenMixer = TokenMixer, Feed = Feed, Shortcut = Plain, Ends = Table>,
{
    let mut kinds = KINDS.into_iter().enumerate();
    bare().layers(KINDS.len(), |layer| {
        let (n, delta_layer) = kinds.next().unwrap();
        before(layer, n);
        let mixer = if delta_layer {
            Or::First(delta())
        } else {
            Or::Second(attention())
        };
        layer
            .token_mixer(mixer, mixer_name(delta_layer))
            .after("input_layernorm");
        layer
            .feed(scaled(), "mlp")
            .after("post_attention_layernorm");
    })
}

/// Made-up `f32`s of `shape` under `name`.
fn put(file: &mut TensorFile, name: &str, shape: &[usize]) {
    let count: usize = shape.iter().product();
    let seed: usize = name.bytes().map(usize::from).sum();
    let bytes = (0..count)
        .flat_map(|i| {
            #[expect(clippy::cast_precision_loss, reason = "small")]
            let value = ((seed * 7 + i * 13) % 31) as f32 / 31.0 - 0.5;
            value.to_le_bytes()
        })
        .collect();
    file.tensors
        .insert(name.into(), (TensorDesc::new(T, shape), bytes));
}

/// The model's tensors, under the names their authors give them.
fn weights() -> TensorFile {
    let mut file = TensorFile::default();
    let (p, a) = (&DELTA, &ATTEND);
    for (n, delta) in KINDS.into_iter().enumerate() {
        let layer = format!("model.layers.{n}");
        let mut part =
            |name: &str, shape: &[usize]| put(&mut file, &format!("{layer}.{name}"), shape);
        if delta {
            for (name, shape) in [
                ("in_proj_qkv.weight", &[p.channels(), HIDDEN][..]),
                ("in_proj_z.weight", &[p.values(), HIDDEN]),
                ("in_proj_b.weight", &[p.value_heads, HIDDEN]),
                ("in_proj_a.weight", &[p.value_heads, HIDDEN]),
                ("out_proj.weight", &[HIDDEN, p.values()]),
                ("conv1d.weight", &[p.channels(), p.taps, 1]),
                ("A_log", &[p.value_heads]),
                ("dt_bias", &[p.value_heads]),
                ("norm.weight", &[p.value_dim]),
            ] {
                part(&format!("linear_attn.{name}"), shape);
            }
        } else {
            for (name, shape) in [
                ("q_proj", [a.heads * (a.key + a.value), HIDDEN]),
                ("k_proj", [a.key_heads * a.key, HIDDEN]),
                ("v_proj", [a.key_heads * a.value, HIDDEN]),
                ("o_proj", [HIDDEN, a.heads * a.value]),
            ] {
                part(&format!("self_attn.{name}.weight"), &shape);
            }
            for norm in ["q_norm", "k_norm"] {
                part(&format!("self_attn.{norm}.weight"), &[a.key]);
            }
        }
        for (name, shape) in [
            ("gate_proj", [INNER, HIDDEN]),
            ("up_proj", [INNER, HIDDEN]),
            ("down_proj", [HIDDEN, INNER]),
        ] {
            part(&format!("mlp.shared_expert.{name}.weight"), &shape);
        }
        part("mlp.shared_expert_gate.weight", &[1, HIDDEN]);
        for norm in ["input_layernorm", "post_attention_layernorm"] {
            part(&format!("{norm}.weight"), &[HIDDEN]);
        }
    }
    put(&mut file, "model.norm.weight", &[HIDDEN]);
    put(&mut file, "model.embed_tokens.weight", &[VOCAB, HIDDEN]);
    file
}

/// The model's tensors and its n-grams': the first layer's tables whole, the last's in shards.
fn tokened_weights() -> TensorFile {
    let mut file = weights();
    let p = made::ngrams(1, HIDDEN, END);
    let (embedding, wide) = p.widths().unwrap();
    for (n, _) in NGRAMS.iter().enumerate().filter(|(_, ngrams)| **ngrams) {
        let ple = format!("model.layers.{n}.ple");
        for (name, shape) in table_names(n).iter().zip(table_shapes(n)) {
            put(&mut file, name, &shape);
        }
        for (name, shape) in [
            ("key_proj", &[wide, embedding][..]),
            ("value_proj", &[HIDDEN, embedding]),
            ("norm_key", &[wide]),
            ("norm_query", &[wide]),
            ("norm_conv", &[wide]),
            ("conv1d", &[wide, 1, p.taps]),
        ] {
            put(&mut file, &format!("{ple}.{name}.weight"), shape);
        }
    }
    file
}

/// The names of layer `n`'s tables' tensors: their shards, in order, for the last layer; else the one whole.
fn table_names(n: usize) -> Vec<String> {
    let table = format!("model.layers.{n}.ple.ple_embedding.ngram_embedding");
    if n + 1 == KINDS.len() {
        (0..SHARDS)
            .map(|i| format!("{table}.shard_{i}.weight"))
            .collect()
    } else {
        vec![format!("{table}.weight")]
    }
}

/// Their shapes.
fn table_shapes(n: usize) -> Vec<[usize; 2]> {
    let rows = ROWS / table_names(n).len();
    vec![[rows, 2]; table_names(n).len()]
}

/// The same choices, loaded by hand; with n-grams before the layers [`NGRAMS`] says where its settings say where their tables are:
/// in memory (`false`) or rows the host gathers (`true`). States are numbered in the order their parts run.
struct Hand;

impl Model for Hand {
    type Config = Option<bool>;
    type Quant = Dense;
    type TokenMixer = TokenMixer;
    type Feed = Feed;
    type Tokens = NGrams<HostRows>;
    type Shortcut = Plain;
    type Ends = Table;
    type Join = NoDraft;

    fn layout(ngrams: &Option<bool>) -> Result<Layout> {
        let mut states = 0..;
        let mut written = || StateUse {
            state: states.next().unwrap(),
            effect: Effect::Writes,
        };
        let mut layout = Vec::new();
        for tokened in NGRAMS {
            if ngrams.is_some() && tokened {
                layout.push(Work::Tokens(written()));
            }
            layout.extend([Work::TokenMixer(written().into()), Work::Feed(())]);
        }
        Ok(layout)
    }

    fn rows_from_host(ngrams: &Option<bool>, _: u16) -> bool {
        *ngrams == Some(true)
    }
}

type HandModel = Decoder<Hand, Backend>;

type Reads<'a> = Loader<'a, Backend, Dense, TensorFile>;

/// Gated delta attention's weights: the convolution is stored `[channels, taps, 1]`, and read tap by tap.
fn delta_by_hand(loader: &Reads<'_>, name: &str) -> GatedDeltaWeights<Matrix, Backend> {
    let p = &DELTA;
    let (channels, taps) = (p.channels(), p.taps);
    let matrix = |part: &str, rows, cols| {
        loader
            .matrix(&format!("{name}.{part}"), rows, cols)
            .unwrap()
    };
    let tensor = |part: &str, len| loader.tensor(&format!("{name}.{part}"), &[len]).unwrap();
    let conv = loader
        .values(&format!("{name}.conv1d.weight"), &[channels, taps])
        .unwrap();
    let conv: Vec<f32> = (0..taps)
        .flat_map(|tap| conv.iter().skip(tap).step_by(taps).copied())
        .collect();
    GatedDeltaWeights {
        qkv: matrix("in_proj_qkv", channels, HIDDEN),
        z: matrix("in_proj_z", p.values(), HIDDEN),
        b: matrix("in_proj_b", p.value_heads, HIDDEN),
        a: matrix("in_proj_a", p.value_heads, HIDDEN),
        o: matrix("out_proj", HIDDEN, p.values()),
        conv: Buffer::from_f32s(&conv),
        decay: tensor("A_log", p.value_heads),
        bias: tensor("dt_bias", p.value_heads),
        norm: tensor("norm.weight", p.value_dim),
    }
}

/// Attention's weights: each head's queries, then its gates, in the queries' matrix.
fn attention_by_hand(
    loader: &Reads<'_>,
    name: &str,
    table: &Arc<Buffer>,
) -> AttentionWeights<GatedGroupedWeights<Matrix, Backend>, (), RmsHeadsWeights<Backend>, Arc<Buffer>>
{
    let (heads, width) = (ATTEND.heads, ATTEND.key);
    let plain = |matrix| Product { matrix, bias: None };
    let product = |part: &str, rows, cols| {
        plain(
            loader
                .matrix(&format!("{name}.{part}_proj"), rows, cols)
                .unwrap(),
        )
    };
    let half = |half: usize| -> Vec<_> {
        (0..heads)
            .map(|h| (2 * h + half) * width..(2 * h + half + 1) * width)
            .collect()
    };
    let rows = |which| {
        let query = format!("{name}.q_proj");
        plain(
            loader
                .rows(&query, [2 * heads * width, HIDDEN], &half(which))
                .unwrap(),
        )
    };
    let norm = |which: &str| {
        loader
            .tensor(&format!("{name}.{which}_norm.weight"), &[width])
            .unwrap()
    };
    let keyed = ATTEND.key_heads * width;
    AttentionWeights {
        keys: GatedGroupedWeights {
            grouped: GroupedWeights {
                queries: rows(0),
                keyed: Some([product("k", keyed, HIDDEN), product("v", keyed, HIDDEN)]),
                output: product("o", HIDDEN, heads * width),
            },
            gates: rows(1),
        },
        reading: (),
        combine: (),
        norms: RmsHeadsWeights {
            queries: norm("q"),
            keys: norm("k"),
        },
        rotation: Arc::clone(table),
    }
}

/// The feed and its gate.
fn scaled_by_hand(
    loader: &Reads<'_>,
    name: &str,
) -> (
    ScaledParams<SwigluParams>,
    ScaledWeights<GatedWeights<Matrix, Backend>, Matrix>,
) {
    let matrix = |part: &str, rows, cols| {
        loader
            .matrix(&format!("{name}.{part}"), rows, cols)
            .unwrap()
    };
    let params = ScaledParams {
        feed: SwigluParams {
            dtype: T,
            hidden: HIDDEN,
            intermediate: INNER,
            clamp: None,
            stacked: false,
            arithmetic: SwigluArithmetic::DEFAULT,
        },
        dtype: T,
        hidden: HIDDEN,
    };
    let weights = ScaledWeights {
        feed: GatedWeights::Plain(SwigluWeights {
            gate: matrix("shared_expert.gate_proj", INNER, HIDDEN),
            up: matrix("shared_expert.up_proj", INNER, HIDDEN),
            down: matrix("shared_expert.down_proj", HIDDEN, INNER),
        }),
        gate: matrix("shared_expert_gate", 1, HIDDEN),
    };
    (params, weights)
}

/// The n-grams named `name`, of layer `n`: their tables in memory, or rows the host gathers if `from_host`.
fn ngrams_by_hand(
    loader: &Reads<'_>,
    (name, n): (&str, usize),
    from_host: bool,
) -> (NGramsParams, NGramsWeights<Matrix, Backend, HostRows>) {
    let p = made::ngrams(1, HIDDEN, END);
    let (embedding, wide) = p.widths().unwrap();
    let tables = if from_host {
        Tables::FromHost(HostRows::of(loader.source, &table_names(n)).unwrap())
    } else {
        let stored: Vec<String> = (table_names(n).iter())
            .map(|name| name.strip_suffix(".weight").unwrap().into())
            .collect();
        Tables::InMemory(loader.joined(&stored, [ROWS, p.width]).unwrap())
    };
    let product = |part: &str, rows| Product {
        matrix: loader
            .matrix(&format!("{name}.{part}"), rows, embedding)
            .unwrap(),
        bias: None,
    };
    let tensor = |part: &str| {
        loader
            .tensor(&format!("{name}.{part}.weight"), &[wide])
            .unwrap()
    };
    let conv = loader
        .tensor(&format!("{name}.conv1d.weight"), &[wide, p.taps])
        .unwrap();
    let weights = NGramsWeights {
        tables,
        key: product("key_proj", wide),
        value: product("value_proj", HIDDEN),
        key_norm: tensor("norm_key"),
        stream_norm: tensor("norm_query"),
        conv_norm: tensor("norm_conv"),
        conv,
    };
    (p, weights)
}

/// The model of `file`, with n-grams where `ngrams` says where their tables are.
fn by_hand(file: &TensorFile, ngrams: Option<bool>) -> HandModel {
    let backend = Backend::new();
    let loader = Loader {
        backend: &backend,
        format: &Dense,
        source: file,
    };
    let table = Arc::new(Buffer::from_f32s(&frequencies().table()));
    let (mut states, mut parts) = (Vec::new(), Vec::new());
    let mut numbers = 0..;
    let mut written = || StateUse {
        state: numbers.next().unwrap(),
        effect: Effect::Writes,
    };
    for (layer, delta) in KINDS.into_iter().enumerate() {
        let name = format!("model.layers.{layer}");
        if let Some(from_host) = ngrams.filter(|_| NGRAMS[layer]) {
            let ple = format!("{name}.ple");
            let (params, weights) = ngrams_by_hand(&loader, (&ple, layer), from_host);
            states.push(Or::Second(params.state().unwrap()));
            parts.push(Part::tokens(written(), params, weights));
        }
        let used = written();
        let norm = |which: &str| PlainWeights {
            norm: loader
                .tensor(&format!("{name}.{which}.weight"), &[HIDDEN])
                .unwrap(),
        };
        let mixer = format!("{name}.{}", mixer_name(delta));
        let (state, params, weights) = if delta {
            let layer = GatedDeltaLayer {
                params: DELTA,
                arithmetic: ARITHMETIC,
            };
            let weights = delta_by_hand(&loader, &mixer);
            (
                Or::First(layer.state().unwrap()),
                Or::First(layer),
                Or::First(weights),
            )
        } else {
            let params = AttentionParams {
                hidden: HIDDEN,
                attend: ATTEND,
                reading: (),
                combine: (),
                norms: EPS,
                rotation: frequencies().dim,
                shift: 0,
            };
            let weights = attention_by_hand(&loader, &mixer, &table);
            let state = Grouped::state(&ATTEND, None).unwrap();
            (Or::Second(state), Or::Second(params), Or::Second(weights))
        };
        states.push(Or::First(state));
        parts.push(Part::token_mixer(
            used.into(),
            params,
            weights,
            norm("input_layernorm"),
        ));
        let (params, weights) = scaled_by_hand(&loader, &format!("{name}.mlp"));
        parts.push(Part::feed(
            params,
            weights,
            norm("post_attention_layernorm"),
        ));
    }
    let embedding = Arc::new(loader.matrix("model.embed_tokens", VOCAB, HIDDEN).unwrap());
    let model = Loaded {
        states,
        parts,
        shortcut: PlainParams {
            dtype: T,
            hidden: HIDDEN,
            norm_eps: EPS,
            rounding: NormRounding::Once,
        },
        last: loader.tensor("model.norm.weight", &[HIDDEN]).unwrap(),
        ends: (
            TableParams {
                dtype: T,
                vocab: VOCAB,
                logits: None,
            },
            TableWeights {
                head: Arc::clone(&embedding),
                embedding,
            },
        ),
        draft: None,
    };
    Decoder::new(Arc::new(backend), ngrams, model).unwrap()
}

/// A state whose kept part is told.
trait Told: State<Backend> {
    fn told(kept: &Self::Kept) -> KeptState;
}

impl Told for Recurrent {
    fn told(kept: &Self::Kept) -> KeptState {
        let tensors = kept.tensors.iter().map(Buffer::to_bytes).collect();
        KeptState::Recurrent(kept.slot, tensors)
    }
}

impl Told for Rows {
    fn told(kept: &Self::Kept) -> KeptState {
        let tensors = [0, 1].into_iter().flat_map(|tensor| kept.tensor(tensor));
        let cached = tensors.map(|cached| (cached.start, cached.rows, cached.buffer.to_bytes()));
        KeptState::Rows(cached.collect())
    }
}

/// Its kind's: a mixer's state is told the same with token parts in the model and without.
impl<A: Told, C: Told> Told for Either<A, C> {
    fn told(kept: &Self::Kept) -> KeptState {
        match kept {
            Or::First(kept) => A::told(kept),
            Or::Second(kept) => C::told(kept),
        }
    }
}

/// What a sequence keeps in a state.
#[derive(Debug, PartialEq)]
enum KeptState {
    /// The slot a recurrent state keeps, and its tensors' bytes.
    Recurrent(usize, Vec<Vec<u8>>),
    /// Each tensor's rows of keys and values: their first place, how many, and their bytes.
    Rows(Vec<(usize, usize, Vec<u8>)>),
}

/// What a sequence keeps in each state.
type Kept = Vec<KeptState>;

/// What a sequence keeps in each of `count` states.
fn kept<S: Told>(sequence: &Sequence<States<Backend, Paired<S>>, Backend>, count: usize) -> Kept {
    assert!(sequence.state().kept(count).is_none());
    (0..count)
        .map(|state| match sequence.state().kept(state) {
            Some(KeptPaired::Plain(kept)) => S::told(kept),
            _ => unreachable!("a trunk's state"),
        })
        .collect()
}

/// The bits of a model's scores and what its sequence, `empty` at first, keeps in each state, at each step of a sequence: a prompt in
/// two pieces, then decodes. `plan` plans a step of a shape.
fn steps<D, S: Told>(
    model: &D,
    empty: States<Backend, Paired<S>>,
    plan: impl Fn(StepShape) -> StepPlan<Backend>,
) -> Vec<(Vec<u32>, Kept)>
where
    D: Drive<Backend, State = States<Backend, Paired<S>>>,
{
    let count = empty.params().len();
    let mut sequence = Sequence::new(empty);
    let decode = StepShape::Decode { sequences: 1 };
    let prefill = |tokens| StepShape::Prefill { tokens };
    let mut ran = Vec::new();
    for (tokens, shape) in [
        (&[1, 4, 7, 3][..], prefill(4)),
        (&[2, 9], prefill(2)),
        (&[5], decode),
        (&[3], decode),
    ] {
        let step = made::run(
            model,
            &Arch(model),
            plan(shape),
            (&mut [&mut sequence], tokens),
            &made::How::default(),
        );
        ran.push((step.scores(), kept(&sequence, count)));
    }
    ran
}

#[test]
fn a_model_of_two_kinds_of_mixers_and_a_scaled_feed_is_the_model_built_by_hand() {
    let file = weights();
    let resolved = spec().resolve().unwrap();
    let described: Described = build(resolved, Arc::new(Backend::new()), &Dense, &file).unwrap();
    let hand = by_hand(&file, None);

    let planner = Backend::new();
    let ours = steps(&described, described.state().unwrap(), |shape| {
        Described::plan(described.config(), shape, &mut PlanCtx::new(&planner)).unwrap()
    });
    let theirs = steps(&hand, hand.state().unwrap(), |shape| {
        HandModel::plan(hand.config(), shape, &mut PlanCtx::new(&planner)).unwrap()
    });
    every_state_kept(&ours);
    assert_eq!(ours, theirs);
}

#[test]
fn a_gated_feed_is_stacked_as_described_or_as_laid_out() {
    // A feed whose gate and up are stored alike, `f32`, then apart, its gate `bf16`.
    let mut alike = TensorFile::default();
    for (product, shape) in [
        ("gate_proj", [INNER, HIDDEN]),
        ("up_proj", [INNER, HIDDEN]),
        ("down_proj", [HIDDEN, INNER]),
    ] {
        put(&mut alike, &format!("mlp.{product}.weight"), &shape);
    }
    let mut apart = alike.clone();
    made::retype(&mut apart, "mlp.gate_proj.weight", DType::BF16);

    let backend = Backend::new();
    let stacked = |gate_up, file: &TensorFile| {
        let loader = Loader {
            backend: &backend,
            format: &Dense,
            source: file,
        };
        let mut cx = LoadCx::new(loader, T, HIDDEN);
        let feed = GatedSpec {
            gate_up,
            ..GatedSpec::new(INNER, SwigluArithmetic::DEFAULT)
        };
        let (params, _) = LoadFeed::<_, _, Gated>::load(&feed, &mut cx, "mlp").unwrap();
        params.stacked
    };

    // As described whatever the checkpoint stores; as laid out, where gate and up are stored alike.
    for (gate_up, want) in [
        (GateUp::Apart, [false, false]),
        (GateUp::Stacked, [true, true]),
        (GateUp::AsLaidOut, [true, false]),
    ] {
        let got = [&alike, &apart].map(|file| stacked(gate_up, file));
        assert_eq!(got, want, "{gate_up:?}");
    }
}

/// Fails unless every state kept something at every step, and the scores are finite.
fn every_state_kept(steps: &[(Vec<u32>, Kept)]) {
    for (scores, kept) in steps {
        assert!(scores.iter().all(|&bits| f32::from_bits(bits).is_finite()));
        let empty = |state: &KeptState| match state {
            KeptState::Recurrent(_, tensors) => tensors.is_empty(),
            KeptState::Rows(rows) => rows.is_empty(),
        };
        assert!(!kept.iter().any(empty));
    }
}

#[test]
fn a_spec_of_them_names_exactly_the_matrices_it_loads() {
    let names = spec().resolve().unwrap().names();
    let file = weights();

    // Every matrix, a norm's and the convolution's among them; the tensors of a value a head, `A_log` and `dt_bias`, aren't.
    let matrices: Vec<_> = (file.tensors.keys())
        .filter_map(|name| name.strip_suffix(".weight"))
        .collect();
    assert_eq!(
        names.iter().map(String::as_str).collect::<Vec<_>>(),
        matrices
    );
    assert!(file.tensor("model.layers.0.linear_attn.A_log").is_some());
}

/// A source whose tensors mustn't be read.
struct Untouched;

impl TensorSource for Untouched {
    fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        panic!("{name} read")
    }
}

#[test]
fn a_rotation_wider_than_keys_or_of_odd_width_is_refused_before_loading() {
    let backend = Backend::new();
    for dim in [6, 3, 0] {
        let loader = Loader {
            backend: &backend,
            format: &Dense,
            source: &Untouched,
        };
        let mut cx = LoadCx::new(loader, T, HIDDEN);
        let mut wide = attention();
        wide.rotation.dim = dim;
        let refused = LoadTokenMixer::<_, _, Full>::load(&wide, &mut cx, "self_attn");
        let error = refused.map(drop).unwrap_err();
        assert_matches!(
            cause::<LayerLoadError>(&error),
            LayerLoadError::Channels { key: 4, dim: actual }
                if *actual == dim
        );
    }
}

#[test]
fn gated_delta_that_doesnt_write_one_state_of_its_own_is_refused_before_loading() {
    let used = |name, effect| UsedState::named(name, effect);
    let refused = |runs: Vec<Vec<UsedState>>| {
        let mut spec = bare::<Choices>().rows(T);
        let delta = spec.declare_token_mixer(Or::First(delta()), "delta", "norm");
        for states in runs {
            spec.run_part(delta, Some(states), Passed::default())
                .unwrap();
        }
        let resolved = spec.resolve().unwrap();
        load(&resolved, &on(), &Dense, &Untouched, &InMemory)
            .map(drop)
            .unwrap_err()
    };

    let read = refused(vec![
        vec![used("delta", Effect::Writes)],
        vec![used("delta", Effect::ReadsKept)],
    ]);
    assert_matches!(cause::<LayerLoadError>(&read), LayerLoadError::DeltaWrite);

    let two = refused(vec![vec![UsedState::own(), used("more", Effect::Writes)]]);
    assert_matches!(
        cause::<TokenMixerError>(&two),
        TokenMixerError::States { count: 2 }
    );
}

#[test]
fn gated_keys_of_sizes_that_overflow_are_refused_before_loading() {
    let wide = usize::MAX / 4 + 1;
    let overflowing = [
        // A head's rows fit, all heads' don't.
        AttendParams {
            key: wide,
            value: wide,
            ..ATTEND
        },
        // A head's rows don't.
        AttendParams {
            heads: 1,
            key: usize::MAX,
            value: 1,
            ..ATTEND
        },
    ];
    let backend = Backend::new();
    for attend in overflowing {
        let loader = Loader {
            backend: &backend,
            format: &Dense,
            source: &Untouched,
        };
        let mut cx = LoadCx::new(loader, T, HIDDEN);
        let refused = GatedGroupedSpec::default().load(&mut cx, &attend, "attn");
        let error = refused.map(drop).unwrap_err();
        assert_matches!(
            cause::<LayerLoadError>(&error),
            LayerLoadError::Gate { attend: actual }
                if *actual == attend
        );
    }
}

#[test]
fn gated_keys_biases_are_each_heads_rows_of_the_queries_then_of_the_gates() {
    // Gates narrower than queries.
    let a = &AttendParams { value: 2, ..ATTEND };
    let rows = a.heads * (a.key + a.value);
    let mut file = TensorFile::default();
    for (name, shape) in [
        ("q_proj", [rows, HIDDEN]),
        ("k_proj", [a.key_heads * a.key, HIDDEN]),
        ("v_proj", [a.key_heads * a.value, HIDDEN]),
        ("o_proj", [HIDDEN, a.heads * a.value]),
    ] {
        put(&mut file, &format!("attn.{name}.weight"), &shape);
        put(&mut file, &format!("attn.{name}.bias"), &shape[..1]);
    }
    let backend = Backend::new();
    let loader = Loader {
        backend: &backend,
        format: &Dense,
        source: &file,
    };
    let mut cx = LoadCx::new(loader, T, HIDDEN);
    let biased = GatedGroupedSpec {
        grouped: GroupedSpec {
            biased: true,
            ..GroupedSpec::default()
        },
    };
    let keys = biased.load(&mut cx, a, "attn").unwrap();

    // Head 0's four queries, its two gates, then head 1's.
    let stored = loader.values("attn.q_proj.bias", &[rows]).unwrap();
    let bias = |product: &Product<_, Backend>| product.bias.as_ref().unwrap().to_f32s();
    let (queries, gates) = (bias(&keys.grouped.queries), bias(&keys.gates));
    assert_eq!(queries, [&stored[0..4], &stored[6..10]].concat());
    assert_eq!(gates, [&stored[4..6], &stored[10..12]].concat());
    let mut others = keys
        .grouped
        .keyed
        .iter()
        .flatten()
        .chain([&keys.grouped.output]);
    assert!(others.all(|product| product.bias.is_some()));
}

/// A model of n-grams, of tables `H` where the host gathers them.
type TokenedOf<H> = Decoder<spec::Described<Tokened, Dense, H>, Backend>;

#[test]
fn a_model_with_ngrams_is_the_model_built_by_hand_its_tables_in_memory_or_the_hosts() {
    let file = tokened_weights();
    let resolved = Arc::new(tokened().resolve().unwrap().typed(&Dense, &file).unwrap());
    let backend = Arc::new(Backend::new());
    let planner = Backend::new();

    // In memory, the last layer's shards joined.
    let memory: TokenedOf<Infallible> = build_shared(
        Arc::clone(&resolved),
        Arc::clone(&backend),
        &Dense,
        &file,
        (),
        &InMemory,
    )
    .unwrap();
    let ours = steps(&memory, memory.state().unwrap(), |shape| {
        TokenedOf::<Infallible>::plan(memory.config(), shape, &mut PlanCtx::new(&planner)).unwrap()
    });
    let hand = by_hand(&file, Some(false));
    let theirs = steps(&hand, hand.state().unwrap(), |shape| {
        HandModel::plan(hand.config(), shape, &mut PlanCtx::new(&planner)).unwrap()
    });
    every_state_kept(&ours);
    assert_eq!(ours, theirs);

    // Rows the host gathers, each layer's tables opened once, in order, by their names: whole, or the shards in order.
    let asked = Mutex::new(Vec::new());
    let open = |names: &[String]| {
        asked.lock().unwrap().push(names.to_vec());
        HostRows::of(&file, names)
    };
    let hosted: TokenedOf<HostRows> =
        build_shared(resolved, backend, &Dense, &file, (), &open).unwrap();
    assert_eq!(*asked.lock().unwrap(), [table_names(0), table_names(2)]);
    let from_host = (0..8).filter(|&part| hosted.config().rows_from_host(part));
    assert_eq!(from_host.collect::<Vec<_>>(), [0, 5]);
    let gathered = steps(&hosted, hosted.state().unwrap(), |shape| {
        TokenedOf::<HostRows>::plan(hosted.config(), shape, &mut PlanCtx::new(&planner)).unwrap()
    });
    let hand = by_hand(&file, Some(true));
    let theirs = steps(&hand, hand.state().unwrap(), |shape| {
        HandModel::plan(hand.config(), shape, &mut PlanCtx::new(&planner)).unwrap()
    });
    assert_eq!(gathered, theirs);
    assert_eq!(gathered, ours);
}

#[test]
fn a_spec_of_ngrams_names_their_matrices_and_their_tables_apart() {
    let resolved = tokened().resolve().unwrap();
    let file = tokened_weights();

    // Every matrix but the tables', which are named apart, whole, however they are stored.
    let (names, tables) = (resolved.names(), resolved.tables());
    let matrices: Vec<_> = (file.tensors.keys())
        .filter(|name| !name.contains(".ngram_embedding"))
        .filter_map(|name| name.strip_suffix(".weight"))
        .collect();
    assert_eq!(
        names.iter().map(String::as_str).collect::<Vec<_>>(),
        matrices
    );
    let table = |n| format!("model.layers.{n}.ple.ple_embedding.ngram_embedding");
    assert_eq!(tables.into_iter().collect::<Vec<_>>(), [table(0), table(2)]);

    // A part of tokens writes a state of its own, numbered in run order, and enters the streams by no weights.
    let layout = resolved.layout();
    let used = |state| StateUse {
        state,
        effect: Effect::Writes,
    };
    assert_eq!(layout[0], Work::Tokens(used(0)));
    assert_eq!(layout[1], Work::TokenMixer(used(1).into()));
    assert_eq!(layout[5], Work::Tokens(used(3)));
}

#[test]
fn a_part_of_tokens_given_states_or_passing_values_is_refused() {
    let one = |spec: &mut Spec<Tokened>| {
        let layers = spec.declare_layers(1, |layer| {
            layer.tokens(ngrams(), "ple");
        });
        layers[0].runs()[0].part
    };

    // Given states, it is refused as the spec is resolved.
    let mut spec = bare::<Tokened>();
    let part = one(&mut spec);
    spec.run_part(part, Some(Vec::new()), Passed::default())
        .unwrap();
    assert_matches!(
        cause::<ResolveError>(&spec.resolve().map(drop).unwrap_err()),
        ResolveError::Kind { at: 0, .. }
    );

    // Passing values, it is refused as the spec is resolved.
    let mut spec = bare::<Tokened>();
    let part = one(&mut spec);
    let writes = Passed {
        reads: Vec::new(),
        writes: vec!["input".into()],
    };
    spec.run_part(part, None, writes).unwrap();
    assert_matches!(
        cause::<ResolveError>(&spec.resolve().map(drop).unwrap_err()),
        ResolveError::Passing { part: 0, .. }
    );

    // Run as asked, it resolves, though it names no entry into the streams.
    let mut spec = bare::<Tokened>();
    let part = one(&mut spec);
    spec.run_part(part, None, Passed::default()).unwrap();
    spec.resolve().unwrap();
}

#[test]
fn a_layer_of_ngrams_run_twice_loads_them_once_each_run_with_a_state_of_its_own() {
    // The first layer, n-grams before its mixer, run twice.
    let mut spec = bare::<Tokened>();
    let layers = spec.declare_layers(1, |layer| {
        layer.tokens(ngrams(), "ple");
        layer
            .token_mixer(Or::First(delta()), "linear_attn")
            .after("input_layernorm");
        layer
            .feed(scaled(), "mlp")
            .after("post_attention_layernorm");
    });
    for _ in 0..2 {
        spec.run(&layers).unwrap();
    }
    let file = tokened_weights();
    let resolved = Arc::new(spec.resolve().unwrap().typed(&Dense, &file).unwrap());
    let used = |state| StateUse {
        state,
        effect: Effect::Writes,
    };
    assert_eq!(resolved.layout()[3], Work::Tokens(used(2)));

    // Their tables opened once, the rows each run reads the host's; the same as tables in memory.
    let asked = Mutex::new(Vec::new());
    let open = |names: &[String]| {
        asked.lock().unwrap().push(names.to_vec());
        HostRows::of(&file, names)
    };
    let backend = Arc::new(Backend::new());
    let hosted: TokenedOf<HostRows> = build_shared(
        Arc::clone(&resolved),
        Arc::clone(&backend),
        &Dense,
        &file,
        (),
        &open,
    )
    .unwrap();
    assert_eq!(*asked.lock().unwrap(), [table_names(0)]);
    let from_host = (0..6).filter(|&part| hosted.config().rows_from_host(part));
    assert_eq!(from_host.collect::<Vec<_>>(), [0, 3]);
    let memory: TokenedOf<Infallible> =
        build_shared(resolved, backend, &Dense, &file, (), &InMemory).unwrap();

    let planner = Backend::new();
    let gathered = steps(&hosted, hosted.state().unwrap(), |shape| {
        TokenedOf::<HostRows>::plan(hosted.config(), shape, &mut PlanCtx::new(&planner)).unwrap()
    });
    let read = steps(&memory, memory.state().unwrap(), |shape| {
        TokenedOf::<Infallible>::plan(memory.config(), shape, &mut PlanCtx::new(&planner)).unwrap()
    });
    every_state_kept(&gathered);
    assert_eq!(gathered[0].1.len(), 4);
    assert_eq!(gathered, read);
}

#[test]
fn tables_fewer_rows_than_their_hash_reads_are_refused_before_loading() {
    let backend = Backend::new();
    let loader = Loader {
        backend: &backend,
        format: &Dense,
        source: &Untouched,
    };
    let mut cx = LoadCx::new(loader, T, HIDDEN);
    let short = NGramsSpec {
        rows: ROWS - 1,
        ..ngrams()
    };
    let refused = LoadTokens::<_, _, NGrams, Infallible>::load(&short, &mut cx, "ple", &InMemory);
    assert_matches!(
        cause::<EmbeddingError>(&refused.map(drop).unwrap_err()),
        EmbeddingError::Tables { .. }
    );
}

#[test]
fn ranks_compare_ngrams_by_their_settings_not_by_their_tensors_names() {
    let compared = |spec: Spec<Tokened>| Tokened::compared(&spec.resolve().unwrap());
    let here = compared(tokened());
    assert_eq!(here["declarations"][0]["tokens"]["piece"], "ngrams");

    // Tables named otherwise are the same; a hash that differs isn't.
    let renamed = spec_with(|layer, n| {
        if NGRAMS[n] {
            let mut ngrams = ngrams();
            ngrams.names.table = "elsewhere".into();
            ngrams.names.hash = None;
            layer.tokens(ngrams, "ple");
        }
    });
    spec::agree(&here, &compared(renamed)).unwrap();
    let rehashed = spec_with(|layer, n| {
        if NGRAMS[n] {
            let mut ngrams = ngrams();
            ngrams.hash.multipliers[0] += 2;
            layer.tokens(ngrams, "ple");
        }
    });
    let error = spec::agree(&here, &compared(rehashed)).unwrap_err();
    assert_eq!(
        cause::<Difference>(&error).path,
        "declarations.0.tokens.settings.hash.multipliers.0"
    );
}
