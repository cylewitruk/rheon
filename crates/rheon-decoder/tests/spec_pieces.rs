//! Pieces of two kinds of mixers, described: gated delta attention, whose convolution is stored channel by channel, attention whose
//! queries' matrix holds its gates, with norms of heads and a rotation of part of each, and a feed scaled by a gate. A model of them
//! loaded from its spec is the model built by hand of the same tensors.

use std::{assert_matches, sync::Arc};

use rheon_backend_cpu::{Backend, Buffer, Matrix};
use rheon_core::{
    Architecture as _, DType, Dense, Drive, Error, Profile, Result, Sequence, TensorDesc,
    TensorFile, TensorSource, TensorView, WeightArithmetic,
    ir::{Effect, PlanCtx, StateUse, StepPlan, StepShape},
    lower::Arch,
};
use rheon_decoder::{
    Decoder, Gated, GatedWeights, KeptOf, Layout, Loaded, Model, NoDraft, NoTokens, Part, Scaled,
    ScaledParams, ScaledWeights, Table, TableParams, TableWeights, Work,
    spec::{
        self, AttentionSpec, Composed, GatedDeltaNames, GatedDeltaSpec, GatedGroupedSpec,
        GatedSpec, GroupedSpec, HeadSizes, LoadCx, LoadKeys as _, LoadMixer, Name, Passed,
        PlainSpec, RmsHeadsSpec, ScaledSpec, Spec, States as Uses, TableSpec, build, load,
    },
};
use rheon_layers::{
    attn::{AttendParams, Frequencies, Scaling, Softmax, sources::All},
    base::{Loader, Product},
    ffn::{SwigluArithmetic, SwigluParams, SwigluWeights},
    residual::{NormRounding, Plain, PlainParams, PlainWeights},
    ssm::{GatedDeltaArithmetic, GatedDeltaParams, GatedDeltaWeights, OutputGate},
};
use rheon_mixers::{
    Attention, AttentionParams, AttentionWeights, Either, GatedDelta, GatedDeltaLayer,
    GatedGrouped, GatedGroupedWeights, Grouped, GroupedWeights, Or, PartialRotary, RmsHeads,
    RmsHeadsWeights,
};
use rheon_states::{KeptPaired, States};

mod made;

const T: DType = DType::F32;
const HIDDEN: usize = 8;
const VOCAB: usize = 11;
const INNER: usize = 16;
const EPS: f32 = 1e-6;

/// Attention over all rows, gated, its heads normed and turned in part.
type Full = Attention<GatedGrouped, All, Softmax, RmsHeads, PartialRotary>;

type Mixer = Either<GatedDelta, Full>;

type Feed = Scaled<Gated>;

type Choices = Composed<Mixer, Feed>;

type Described = Decoder<spec::Described<Choices, Dense>, Backend>;

/// Gated delta attention, then attention, then gated delta attention again, each followed by a scaled feed.
const KINDS: [bool; 3] = [true, false, true];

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
fn bare() -> Spec<Choices> {
    Spec::<Choices>::new(HIDDEN)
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
    let mut kinds = KINDS.into_iter();
    bare().layers(KINDS.len(), |layer| {
        let delta_layer = kinds.next().unwrap();
        let mixer = if delta_layer {
            Or::First(delta())
        } else {
            Or::Second(attention())
        };
        layer
            .mixer(mixer, mixer_name(delta_layer))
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

/// The same choices, loaded by hand.
struct Hand;

impl Model for Hand {
    type Config = ();
    type Quant = Dense;
    type Mixer = Mixer;
    type Feed = Feed;
    type Tokens = NoTokens;
    type Shortcut = Plain;
    type Ends = Table;
    type Join = NoDraft;

    fn layout((): &()) -> Result<Layout> {
        let layers = (0..KINDS.len()).flat_map(|layer| {
            let used = StateUse {
                state: u16::try_from(layer).unwrap(),
                effect: Effect::Writes,
            };
            [Work::Mixer(used.into()), Work::Feed(())]
        });
        Ok(layers.collect())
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

fn by_hand(file: &TensorFile) -> HandModel {
    let backend = Backend::new();
    let loader = Loader {
        backend: &backend,
        format: &Dense,
        source: file,
    };
    let table = Arc::new(Buffer::from_f32s(&frequencies().table()));
    let (mut states, mut parts) = (Vec::new(), Vec::new());
    for (layer, delta) in KINDS.into_iter().enumerate() {
        let name = format!("model.layers.{layer}");
        let used = StateUse {
            state: u16::try_from(layer).unwrap(),
            effect: Effect::Writes,
        };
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
        states.push(state);
        parts.push(Part::mixer(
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
    Decoder::new(Arc::new(backend), (), model).unwrap()
}

/// What a sequence of either model keeps.
type KeptStates = States<Backend, KeptOf<Hand, Backend>>;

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

fn kept(sequence: &Sequence<KeptStates, Backend>) -> Kept {
    assert!(sequence.state().kept(KINDS.len()).is_none());
    (0..KINDS.len())
        .map(|state| match sequence.state().kept(state) {
            Some(KeptPaired::Plain(Or::First(recurrent))) => {
                let tensors = recurrent.tensors.iter().map(Buffer::to_bytes).collect();
                KeptState::Recurrent(recurrent.slot, tensors)
            }
            Some(KeptPaired::Plain(Or::Second(rows))) => {
                let tensors = [0, 1].into_iter().flat_map(|tensor| rows.tensor(tensor));
                let cached =
                    tensors.map(|cached| (cached.start, cached.rows, cached.buffer.to_bytes()));
                KeptState::Rows(cached.collect())
            }
            _ => unreachable!("a trunk's state"),
        })
        .collect()
}

/// The bits of a model's scores and what its sequence, `empty` at first, keeps, at each step of a sequence: a prompt in two pieces,
/// then decodes. `plan` plans a step of a shape.
fn steps<D>(
    model: &D,
    empty: KeptStates,
    plan: impl Fn(StepShape) -> StepPlan<Backend>,
) -> Vec<(Vec<u32>, Kept)>
where
    D: Drive<Backend, State = KeptStates>,
{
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
        ran.push((step.scores(), kept(&sequence)));
    }
    ran
}

#[test]
fn a_model_of_two_kinds_of_mixers_and_a_scaled_feed_is_the_model_built_by_hand() {
    let file = weights();
    let resolved = spec().resolve().unwrap();
    let described: Described = build(resolved, Arc::new(Backend::new()), &Dense, &file).unwrap();
    let hand = by_hand(&file);

    let planner = Backend::new();
    let ours = steps(&described, described.state().unwrap(), |shape| {
        Described::plan(described.config(), shape, &mut PlanCtx::new(&planner)).unwrap()
    });
    let theirs = steps(&hand, hand.state().unwrap(), |shape| {
        HandModel::plan(hand.config(), shape, &mut PlanCtx::new(&planner)).unwrap()
    });

    // Every state kept something at every step, and the scores are finite.
    for (scores, kept) in &ours {
        assert!(scores.iter().all(|&bits| f32::from_bits(bits).is_finite()));
        let empty = |state: &KeptState| match state {
            KeptState::Recurrent(_, tensors) => tensors.is_empty(),
            KeptState::Rows(rows) => rows.is_empty(),
        };
        assert!(!kept.iter().any(empty));
    }
    assert_eq!(ours, theirs);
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
        let refused = LoadMixer::<_, _, Full>::load(&wide, &mut cx, "self_attn");
        assert_matches!(
            refused.map(|_| ()),
            Err(Error::InvalidConfig(why)) if why == format!("heads of width 4 of which {dim} turn")
        );
    }
}

#[test]
fn gated_delta_that_doesnt_write_one_state_of_its_own_is_refused_before_loading() {
    let used = |state, effect| StateUse { state, effect };
    let given = [
        // A second run that reads what the first wrote.
        (
            vec![None, Some(vec![used(0, Effect::ReadsKept)])],
            "gated delta attention that doesn't write its own state",
        ),
        // A run that writes two states.
        (
            vec![Some(vec![used(0, Effect::Writes), used(1, Effect::Writes)])],
            "a layer of one state, given 2",
        ),
    ];
    for (runs, reason) in given {
        let mut spec = bare().rows(T);
        let delta = spec.declare_mixer(Or::First(delta()), "delta", "norm");
        for states in &runs {
            let states = states.clone().map(Uses::Given);
            spec.run_part(delta, states, Passed::default()).unwrap();
        }
        let resolved = spec.resolve().unwrap();
        let refused = load(&resolved, &Backend::new(), &Dense, &Untouched).map(|_| ());
        assert_matches!(refused, Err(Error::InvalidConfig(why)) if why == reason);
    }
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
        assert_matches!(
            refused.map(|_| ()),
            Err(Error::Shape(why)) if why.starts_with("gated attention"),
            "{attend:?}"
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
