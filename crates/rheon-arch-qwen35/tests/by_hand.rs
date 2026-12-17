//! Qwen3.5 built of its spec against the loader that made it by hand, kept here until the builder's tests cover Qwen3.5: on the CPU,
//! the made-up model and its 4-bit conversion give the same bits of every score, and keep the same recurrent states and keys and values,
//! after each piece of a prompt and each decoded token. A tied model takes its head from the embedding, whatever else is stored.

use std::{collections::BTreeMap, marker::PhantomData, path::Path, sync::Arc};

use rheon_arch_qwen35::{
    Config, Experts, LayerKind, Mixer, Route, catalog, delta, expert_names_of, load, names,
    route_of, router, shared, stacks,
};
use rheon_backend_cpu::{Backend, Buffer};
use rheon_core::{
    Activations, Dense, Drive, Error, ExpertCatalog, ExpertKey, ExpertStore, QuantFormat, Result,
    Sequence, TensorSource,
    ir::{Effect, StateUse},
};
use rheon_decoder::{
    Copied, Decoder, Gated, KeptOf, Layout, Loaded, Model, NoDraft, NoTokens, Part, Routed, Scaled,
    Table, TableParams, TableWeights, Work,
    spec::{AttentionSpec, GatedGroupedSpec, HeadSizes, LoadCx, LoadFeed, LoadMixer, RmsHeadsSpec},
};
use rheon_experts::{Home, Resident, SourceReader, Stacked};
use rheon_layers::{
    attn::{Attend, Frequencies, Rotate, sources::All},
    base::{Add, BiasedLinear, CopyRows, Elementwise, Embedding, Loader, RmsNormOnce},
    ffn::{FeedForward, SwigluArithmetic, SwigluParams},
    moe::{MoeBlock, Normalize, OnHost, RouteSteps, Swiglu},
    residual::{NormRounding, Plain, PlainParams, PlainWeights},
    ssm::GatedDelta,
};
use rheon_mixers::Or;
use rheon_quant_mlx::Affine;
use rheon_states::{KeptPaired, States};
use rheon_testing::steps::step;
use rheon_weights_safetensors::Safetensors;

// ---- the loader by hand, as it was ----

/// Qwen3.5's choices, with weights in format `Q`.
struct HandModel<Q>(PhantomData<fn() -> Q>);

/// The model made by hand on `B`, its experts from store `S`.
type ByHand<B, Q, S> = Decoder<HandModel<Q>, B, Routed<B, Experts<Q>, Route, S, OnHost>>;

impl<Q: QuantFormat> Model for HandModel<Q> {
    type Config = Config;
    type Quant = Q;
    type Mixer = Mixer;
    type Feed = Scaled<Gated>;
    type Tokens = NoTokens;
    type Shortcut = Plain;
    type Ends = Table<Copied>;
    type Join = NoDraft;

    fn rows(config: &Config) -> Option<Activations> {
        Some(Activations {
            dtype: config.dtype,
            width: config.hidden,
        })
    }

    fn layout(config: &Config) -> Result<Layout> {
        config.validate()?;
        let mut layout = Vec::with_capacity(2 * config.layers.len());
        for layer in 0..config.layers.len() {
            let layer = u16::try_from(layer)
                .map_err(|_| Error::InvalidConfig(format!("{} layers", config.layers.len())))?;
            let used = StateUse {
                state: layer,
                effect: Effect::Writes,
            };
            layout.push(Work::Mixer(used.into()));
            layout.push(Work::Experts(layer, Some(())));
        }
        Ok(layout)
    }

    fn ends(config: &Config) -> &[u32] {
        &config.ends
    }
}

/// The routed experts of a checkpoint, named layer by layer.
fn hand_catalog<Q: QuantFormat>(
    config: &Config,
    format: &Q,
    source: &impl TensorSource,
) -> Result<ExpertCatalog<Experts<Q>>> {
    let Home { prefix, .. } = names::<Q>(source)?;
    let params = SwigluParams {
        dtype: config.dtype,
        hidden: config.hidden,
        intermediate: config.inner,
        clamp: None,
        stacked: true,
        arithmetic: SwigluArithmetic::DEFAULT,
    };
    let mut catalog = ExpertCatalog::default();
    for layer in expert_names_of(prefix, config.layers.len(), config.experts, &params)? {
        catalog.add(format, source, layer.layer, params, &layer.experts)?;
    }
    Ok(catalog)
}

/// Attention over all rows: gated keys, norms of query and key heads, and heads that turn in part.
fn attention(c: &Config) -> AttentionSpec<GatedGroupedSpec, (), (), RmsHeadsSpec, Frequencies> {
    let a = &c.attend;
    AttentionSpec {
        heads: HeadSizes {
            heads: a.heads,
            key_heads: a.key_heads,
            key: a.key,
            value: a.value,
            scale: a.scale,
        },
        shift: 0,
        keys: GatedGroupedSpec::default(),
        reading: (),
        combine: (),
        norms: RmsHeadsSpec::new(c.norm_eps),
        rotation: c.frequencies,
    }
}

/// The model of `config`, read layer by layer in the layout's order.
fn load_by_hand<B, Q, S>(
    backend: Arc<B>,
    config: Config,
    format: &Q,
    source: &impl TensorSource,
    catalog: Arc<ExpertCatalog<Experts<Q>>>,
    store: S,
) -> Result<ByHand<B, Q, S>>
where
    B: GatedDelta<Q>
        + Attend<All>
        + Rotate
        + BiasedLinear<Q>
        + CopyRows
        + Elementwise
        + RmsNormOnce
        + Embedding<Q>
        + FeedForward<Q>
        + RouteSteps
        + MoeBlock<Swiglu, Q>
        + Add,
    Q: QuantFormat,
    S: ExpertStore<B> + Send + Sync + 'static,
{
    config.validate()?;
    let c = &config;
    let Home { prefix, head } = names::<Q>(source)?;
    let loader = Loader {
        backend: &*backend,
        format,
        source,
    };
    let mut cx = LoadCx::new(loader, c.dtype, c.hidden);
    let (recurrent, attending) = (Or::First(delta(&c.delta)), Or::Second(attention(c)));
    let shared_feed = shared(c.shared);

    let mut parts = Vec::with_capacity(2 * c.layers.len());
    let mut states = Vec::with_capacity(c.layers.len());
    let mut routers = BTreeMap::new();
    for (layer, kind) in c.layers.iter().enumerate() {
        let at =
            u16::try_from(layer).map_err(|_| Error::InvalidConfig("too many layers".into()))?;
        let name = format!("{prefix}layers.{layer}");
        let used = StateUse {
            state: at,
            effect: Effect::Writes,
        };
        let (mixer, under) = match kind {
            LayerKind::Delta => (&recurrent, "linear_attn"),
            LayerKind::Full => (&attending, "self_attn"),
        };
        states.extend(LoadMixer::<_, _, Mixer>::states(mixer, &cx, &[used])?);
        let (params, weights) =
            LoadMixer::<_, _, Mixer>::load(mixer, &mut cx, &format!("{name}.{under}"))?;
        let norm = |which: &str| loader.tensor(&format!("{name}.{which}.weight"), &[c.hidden]);
        parts.push(Part::mixer(
            used.into(),
            params,
            weights,
            PlainWeights {
                norm: norm("input_layernorm")?,
            },
        ));

        let mlp = format!("{name}.mlp");
        let gate = format!("{mlp}.gate");
        routers.insert(at, router(&loader, c.dtype, [c.experts, c.hidden], &gate)?);
        let shared = LoadFeed::<_, _, Scaled<Gated>>::load(&shared_feed, &mut cx, &mlp)?;
        parts.push(Part::experts(
            at,
            Some(shared),
            PlainWeights {
                norm: norm("post_attention_layernorm")?,
            },
        ));
    }
    let embedding = Arc::new(loader.matrix(&format!("{prefix}embed_tokens"), c.vocab, c.hidden)?);
    let head = if c.tied {
        Arc::clone(&embedding)
    } else {
        Arc::new(loader.matrix(head, c.vocab, c.hidden)?)
    };
    let model = Loaded {
        states,
        parts,
        shortcut: PlainParams {
            dtype: c.dtype,
            hidden: c.hidden,
            norm_eps: c.norm_eps,
            rounding: NormRounding::Once,
        },
        last: loader.tensor(&format!("{prefix}norm.weight"), &[c.hidden])?,
        ends: (
            TableParams {
                dtype: c.dtype,
                vocab: c.vocab,
                logits: None,
            },
            TableWeights { embedding, head },
        ),
        draft: None,
    };
    let experts = Routed {
        catalog,
        store,
        route: route_of(c.dtype, c.hidden, [c.experts, c.top], Normalize::Always),
        routers,
        routed: OnHost,
    };
    Decoder::with_experts(backend, config, model, experts)
}

// ---- the comparison ----

/// The fixture's tensors, experts stacked.
type Source = Arc<Stacked<Arc<Safetensors<Vec<u8>>>>>;

/// What a sequence of either model keeps, whatever the format of its weights.
type KeptStates = States<Backend, KeptOf<HandModel<Dense>, Backend>>;

/// What a sequence keeps in a state.
#[derive(Debug, PartialEq)]
enum KeptState {
    /// The slot a recurrent state keeps, and its tensors' bytes.
    Recurrent(usize, Vec<Vec<u8>>),
    /// Each tensor's rows of keys and values: their first place, how many, and their bytes.
    Rows(Vec<(usize, usize, Vec<u8>)>),
}

/// The bits of a step's scores, and what the sequence keeps in each state after it.
type Stepped = Vec<(Vec<u32>, Vec<KeptState>)>;

/// A prompt in two pieces, then two tokens decoded.
const STEPS: [&[u32]; 4] = [&[1, 70, 33, 20, 8], &[14, 6, 1, 33, 50, 3], &[44], &[7]];

fn source_of(name: &str) -> Source {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("tests/fixtures/{name}.safetensors"));
    Arc::new(Stacked {
        source: Arc::new(Safetensors::read(&path).unwrap()),
        stacks: stacks(),
    })
}

fn document(name: &str) -> serde_json::Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("tests/fixtures/{name}.json"));
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// What each state of `sequence` keeps: one a layer.
fn kept(sequence: &Sequence<KeptStates, Backend>, layers: usize) -> Vec<KeptState> {
    assert!(sequence.state().kept(layers).is_none());
    (0..layers)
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

/// What `model`, of `layers` layers, gives and keeps after each of [`STEPS`] from `state`, an empty one's.
fn steps<A>(model: &A, config: &A::Config, (state, layers): (KeptStates, usize)) -> Stepped
where
    A: Drive<Backend, State = KeptStates>,
{
    let backend = Backend::new();
    let mut sequence = Sequence::new(state);
    STEPS
        .iter()
        .map(|tokens| {
            let scores = step(&backend, (model, config), &mut sequence, tokens, None);
            let bits = scores.into_iter().map(f32::to_bits).collect();
            (bits, kept(&sequence, layers))
        })
        .collect()
}

/// Every expert of `catalog`, held.
fn resident<Q: QuantFormat>(
    catalog: &Arc<ExpertCatalog<Experts<Q>>>,
    source: &Source,
) -> Resident<Backend>
where
    Backend: MoeBlock<Swiglu, Q>,
{
    let reader = SourceReader::new(Arc::clone(catalog), Arc::clone(source));
    let keys: Vec<ExpertKey> = catalog.keys().collect();
    Resident::load(&Backend::new(), &reader, keys).unwrap()
}

/// What the model of `config`, in `format`, gives and keeps, built of its spec and by hand.
fn both<Q: QuantFormat>(source: &Source, config: &Config, format: &Q) -> [Stepped; 2]
where
    Backend: GatedDelta<Q> + BiasedLinear<Q> + Embedding<Q> + FeedForward<Q> + MoeBlock<Swiglu, Q>,
{
    let layers = config.layers.len();

    let catalog = Arc::new(catalog(config, format, source).unwrap());
    let store = resident(&catalog, source);
    let spec = load(
        Arc::new(Backend::new()),
        config,
        format,
        source,
        catalog,
        store,
    )
    .unwrap();
    let ours = steps(&spec, spec.config(), (spec.state().unwrap(), layers));

    let catalog = Arc::new(hand_catalog(config, format, source).unwrap());
    let store = resident(&catalog, source);
    let hand = load_by_hand(
        Arc::new(Backend::new()),
        config.clone(),
        format,
        source,
        catalog,
        store,
    )
    .unwrap();
    let theirs = steps(&hand, hand.config(), (hand.state().unwrap(), layers));

    [ours, theirs]
}

#[test]
fn the_model_of_its_spec_is_the_one_loaded_by_hand() {
    // The made-up model, unquantized.
    let source = source_of("made_up");
    let config: Config = serde_json::from_value(document("made_up")).unwrap();
    let [ours, theirs] = both(&source, &config, &Dense);
    let empty = |state: &KeptState| match state {
        KeptState::Recurrent(_, tensors) => tensors.is_empty(),
        KeptState::Rows(rows) => rows.is_empty(),
    };
    for (scores, kept) in &ours {
        assert!(scores.iter().all(|&bits| f32::from_bits(bits).is_finite()));
        assert!(!kept.iter().any(empty));
    }
    assert_eq!(ours, theirs);

    // As MLX's converter writes it, in 4 bits.
    let (source, document) = (source_of("converted"), document("converted"));
    let format: Affine = serde_json::from_value(document["quantization"].clone()).unwrap();
    let config: Config = serde_json::from_value(document).unwrap();
    let [ours, theirs] = both(&source, &config, &format);
    assert_eq!(ours, theirs);
}

#[test]
fn a_tied_model_takes_its_head_from_the_embedding_whatever_else_is_stored() {
    // The fixture stores a head of its own, unlike its embedding.
    let source = source_of("made_up");
    let untied: Config = serde_json::from_value(document("made_up")).unwrap();
    let tied = Config {
        tied: true,
        ..untied.clone()
    };

    let [ours, theirs] = both(&source, &tied, &Dense);
    assert_eq!(ours, theirs);
    let [apart, _] = both(&source, &untied, &Dense);
    assert_ne!(ours[0].0, apart[0].0);
}
