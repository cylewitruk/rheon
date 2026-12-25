//! Weights chosen in a spec: each piece's description says which weights its products use, the plan records them for each stage as
//! a model made by hand with the same choices does, the layer that guesses' shared feed and join among them, its bytes are that
//! model's, a plan altered to other weights is refused, serving ranks are told the experts' choice as their records lay it out, and
//! ranks whose descriptions choose otherwise disagree. Experts stacked as each record lays them out are refused.

use std::{assert_matches, borrow::Cow, slice, sync::Arc};

use rheon_backend_cpu::Backend;
use rheon_core::{
    Activations, Architecture, CombineOrder, DType, Dense, Error, Expert, ExpertArithmetic,
    ExpertCatalog, RecordArithmetic, Result, Sequence, Set, TensorFile,
    WeightArithmetic::{self, Fused, Stored},
    ir::{Block, PlanCtx, StepPlan, StepShape},
    lower::Arch,
};
use rheon_decoder::spec::Difference;
use rheon_decoder::spec::ExpertSpecError;
use rheon_decoder::{
    ConcatJoin, Decoder, DraftLayout, Gated, Layout, Loaded, Model, NoDraft, NoTokens, Part,
    ProductsOf, Routed, StreamJoin, Table, Work,
    spec::{
        self, AttentionSpec, ComparedChoices as _, Composed, ConcatJoinSpec, Desc, Describe,
        DescribesExpert, ExpertsOn as _, ExpertsSpec, GateUp, GatedSpec, GroupedSpec, HeadSizes,
        InMemory, JoinChoice, Layer, LoadCx, LoadedDeclaration, Name, Named, OfScoresSpec,
        PlainSpec, Resolved, RouteSpec, RoutedExperts, RoutesSpec, Running, Spec, StreamJoinSpec,
        TableSpec, build_with, load,
    },
};
use rheon_experts::{Resident, SourceReader};
use rheon_layers::{
    attn::{Frequencies, Scaling},
    base::load::Loader,
    ffn::SwigluArithmetic,
    moe::{Best, Normalize, OfScores, Own, Parted, Softmax, Swiglu},
    residual::{MixReads, NormRounding, Plain},
};
use rheon_mixers::Attention;
use rheon_testing::cause;

use made::{Experts, Fresh, How, Ran, put, run, shape, weights};

mod made;

const HIDDEN: usize = 8;
const INNER: usize = 4;
const SHARED: usize = 6;
const COUNT: usize = 4;
const VOCAB: usize = 12;
const PROMPT: [u32; 6] = [3, 1, 4, 5, 9, 2];

type Route = Parted<Softmax, Best, OfScores>;

/// Attention, gated feeds, plain residuals, a layer that guesses joined by `J`, and SwiGLU experts.
type Joined<J> =
    Composed<Attention, Gated, Plain, Table, NoTokens, J, RoutedExperts<Swiglu, Route>>;

/// Those joined by a join of streams.
type Choices = Joined<StreamJoin>;

/// The model that a spec of [`Choices`] describes.
type Described = spec::Described<Choices, Dense>;
type Built = spec::Built<Choices, Backend, Dense, Resident<Backend>>;

/// The same model made by hand: [`ByHand`], of the spec's settings and weights.
type HandMade = Decoder<ByHand, Backend, Routed<Backend, Experts, Route, Resident<Backend>>>;

/// The weights [`guessing`] chooses for the products of `of`: each feed, shared expert and part of experts chooses its own.
fn chosen(of: ProductsOf) -> RecordArithmetic {
    let fused = RecordArithmetic::from([Fused; 3]);
    match of {
        ProductsOf::Feed(0 | 3 | 5) | ProductsOf::Experts(2 | 4) => fused,
        _ => RecordArithmetic::default(),
    }
}

/// A model made by hand of a spec's settings, whose products' weights are [`chosen`]'s.
struct ByHand;

impl Model for ByHand {
    type Config = Running<Choices>;
    type Quant = Dense;
    type TokenMixer = Attention;
    type Feed = Gated;
    type Tokens = NoTokens;
    type Shortcut = Plain;
    type Ends = Table;
    type Join = StreamJoin;

    fn layout(config: &Running<Choices>) -> Result<Layout> {
        Described::layout(config)
    }

    fn layout_ref(config: &Running<Choices>) -> Result<Cow<'_, Layout>> {
        Described::layout_ref(config)
    }

    fn draft(config: &Running<Choices>) -> Result<Option<DraftLayout>> {
        Described::draft(config)
    }

    fn draft_ref(config: &Running<Choices>) -> Result<Option<Cow<'_, DraftLayout>>> {
        Described::draft_ref(config)
    }

    fn mix_reads(config: &Running<Choices>) -> MixReads {
        Described::mix_reads(config)
    }

    fn shared_in_sum(config: &Running<Choices>, layer: u16) -> bool {
        Described::shared_in_sum(config, layer)
    }

    fn rows(config: &Running<Choices>) -> Option<Activations> {
        Described::rows(config)
    }

    fn declared(config: &Running<Choices>) -> &[u32] {
        Described::declared(config)
    }

    fn arithmetic(_: &Running<Choices>, _: StepShape, of: ProductsOf) -> RecordArithmetic {
        chosen(of)
    }
}

/// A SwiGLU of width `intermediate` whose products use `weights`.
fn gated(intermediate: usize, weights: WeightArithmetic) -> GatedSpec {
    GatedSpec {
        weights,
        ..GatedSpec::new(intermediate, SwigluArithmetic::DEFAULT)
    }
}

fn routes() -> RoutesSpec<RouteSpec<OfScoresSpec>> {
    RoutesSpec {
        experts: COUNT,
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

/// Experts whose products use `weights`.
fn experts(weights: WeightArithmetic) -> ExpertsSpec<GatedSpec> {
    ExpertsSpec::new(gated(INNER, weights))
}

/// [`layers`] whose first feed is fused.
fn mixed() -> Spec<Choices> {
    layers(Fused)
}

/// Experts of `own` weights beside a shared expert of `beside` weights, named `name` under `layer`, entering by `entry`.
fn routed<J: JoinChoice>(
    layer: &mut Layer<'_, Joined<J>>,
    (own, beside): (WeightArithmetic, WeightArithmetic),
    [name, entry]: [&str; 2],
) {
    (layer.experts(experts(own), name))
        .beside(gated(SHARED, beside), "shared")
        .after(entry);
}

/// Four layers of `f32` rows: a dense feed of `first` weights, one stored, experts fused beside a stored shared expert, and experts
/// stored beside a fused one.
fn layers<J: JoinChoice>(first: WeightArithmetic) -> Spec<Joined<J>> {
    let embedding = Name::root("embed");
    let feed = |weights| {
        move |layer: &mut Layer<'_, Joined<J>>| {
            layer.feed(gated(INNER, weights), "mlp").after("norm");
        }
    };
    let experts = |own, beside| {
        move |layer: &mut Layer<'_, Joined<J>>| {
            routed(layer, (own, beside), ["", "norm"]);
        }
    };
    Spec::new(HIDDEN)
        .rows(DType::F32)
        .routes(routes())
        .joins(PlainSpec {
            eps: 1e-6,
            rounding: NormRounding::Once,
        })
        .ends(TableSpec {
            vocab: VOCAB,
            logits: None,
            embedding: embedding.clone(),
            head: embedding,
            tied: true,
        })
        .layers(1, feed(first))
        .layers(1, feed(Stored))
        .layers(1, experts(Fused, Stored))
        .layers(1, experts(Stored, Fused))
        .last("norm")
}

/// [`layers`] whose first feed is fused, and a layer that guesses, joined as `join` describes: attention over pairs, then experts
/// numbered 4, fused, beside a fused shared expert.
fn guessing<J: JoinChoice>(join: Desc<J>) -> Spec<Joined<J>> {
    let attention = AttentionSpec {
        heads: HeadSizes {
            heads: 2,
            key_heads: 1,
            key: 4,
            value: 4,
            scale: 0.5,
        },
        shift: 1,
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
    layers(Fused).draft(join, Name::root("mtp"), |draft| {
        draft.layer("layers.0", |layer| {
            layer.token_mixer(attention, "self_attn").after("attn_norm");
            routed(layer, (Fused, Fused), ["mlp", "mlp_norm"]);
        });
        draft.last("norm");
    })
}

/// [`guessing`], joined by a join of streams, whose products are stored.
fn streamed() -> Spec<Choices> {
    guessing(StreamJoinSpec::new(1, 1e-6))
}

/// The settings a model of `spec` runs with.
fn running(spec: Spec<Choices>) -> Running<Choices> {
    Running::from(Arc::new(spec.resolve().unwrap()))
}

/// The plan of a step of `shape` of model `M` of `config`.
fn plan<M: Architecture<Backend>>(config: &M::Config, shape: StepShape) -> StepPlan<Backend> {
    M::plan(config, shape, &mut PlanCtx::new(&Backend::new())).unwrap()
}

/// The shapes of a step that plan each part: a prompt, decoding, and a check of guesses, which runs the layer that guesses.
fn shapes() -> [StepShape; 3] {
    [
        shape(1, PROMPT.len(), false),
        shape(2, 2, false),
        shape(1, 3, true),
    ]
}

#[test]
fn a_plan_records_the_weights_each_description_chooses_as_a_model_made_by_hand_does() {
    let config = running(streamed());
    let all: Vec<_> = (shapes().into_iter())
        .map(|shape| (shape, plan::<Built>(&config, shape)))
        .collect();
    for (shape, own) in &all {
        // Each feed's and shared expert's own choice, by part; each part of experts', by key.
        let recorded = weights(own);
        for (of, arithmetic) in &recorded {
            assert_eq!(*arithmetic, chosen(*of), "{of:?}, {shape:?}");
        }
        let has = |of| recorded.iter().any(|(own, _)| *own == of);
        assert!((0..4).all(|part| has(ProductsOf::Feed(part))), "{shape:?}");
        assert!(has(ProductsOf::Experts(2)) && has(ProductsOf::Experts(3)));

        // The same stages as the model made by hand plans.
        let hand = plan::<HandMade>(&config, *shape);
        assert_eq!(own.stages(), hand.stages(), "{shape:?}");
    }

    // The layer that guesses' shared expert and experts, where a step runs it.
    let recorded: Vec<_> = all.iter().flat_map(|(_, own)| weights(own)).collect();
    for of in [ProductsOf::Feed(5), ProductsOf::Experts(4)] {
        assert!(recorded.iter().any(|(own, _)| *own == of), "{of:?}");
    }
}

/// A join whose two products use the weights its description chooses.
struct Weighed;

/// [`Weighed`]'s description.
#[derive(Clone, Debug, PartialEq)]
struct JoinWeights(WeightArithmetic);

impl Describe for Weighed {
    type Description = JoinWeights;
}

impl JoinChoice for Weighed {
    fn arithmetic(desc: &JoinWeights) -> RecordArithmetic {
        [desc.0; 2].into()
    }
}

#[test]
fn the_layer_that_guesses_takes_its_shared_feeds_and_its_joins_weights_from_their_descriptions() {
    let resolved = Arc::new(guessing::<Weighed>(JoinWeights(Fused)).resolve().unwrap());
    let running = Running::from(Arc::clone(&resolved));
    let (fused, stored) = (
        RecordArithmetic::from([Fused; 3]),
        RecordArithmetic::default(),
    );

    // Its attention, part 4, has no feed; its experts' shared expert, part 5, is fused; its join's two products are fused.
    let wanted = [
        (ProductsOf::Feed(4), stored),
        (ProductsOf::Feed(5), fused),
        (ProductsOf::Join, RecordArithmetic::from([Fused; 2])),
    ];
    for (of, want) in wanted {
        assert_eq!(resolved.arithmetic(of), want, "{of:?}");
        for shape in shapes() {
            let asked = spec::Described::<Joined<Weighed>, Dense>::arithmetic(&running, shape, of);
            assert_eq!(asked, want, "{of:?}, {shape:?}");
        }
    }

    // A join of streams' products are stored.
    let streams = streamed().resolve().unwrap();
    assert_eq!(
        streams.arithmetic(ProductsOf::Join),
        RecordArithmetic::default()
    );
}

#[test]
fn a_join_side_by_side_uses_the_weights_its_description_chooses() {
    let resolved = |weights| {
        let join = ConcatJoinSpec {
            weights,
            ..ConcatJoinSpec::new(1e-6)
        };
        guessing::<ConcatJoin>(join).resolve().unwrap()
    };

    // Its one product's, as stored or fused.
    for weights in [Stored, Fused] {
        let arithmetic = resolved(weights).arithmetic(ProductsOf::Join);
        assert_eq!(arithmetic, RecordArithmetic::from([weights]), "{weights:?}");
    }

    // Ranks whose joins choose otherwise disagree.
    let compared = |weights| Joined::<ConcatJoin>::compared(&resolved(weights));
    let error = spec::agree(&compared(Stored), &compared(Fused)).unwrap_err();
    assert_eq!(
        cause::<Difference>(&error).path,
        "draft.join.settings.weights"
    );
}

#[test]
fn serving_ranks_are_told_each_layers_experts_choice_the_layer_that_guesses_too() {
    let resolved = streamed().resolve().unwrap();
    for (layer, want) in [(2, [Fused; 3]), (3, [Stored; 3]), (4, [Fused; 3])] {
        let told = ExpertArithmetic::<Experts>::expert_arithmetic(&resolved, layer);
        assert_eq!(told, [RecordArithmetic::from(want)], "layer {layer}");
    }
}

/// [`mixed`]'s tensors, made up, its experts' records among them.
fn tensors(resolved: &Resolved<Choices>) -> TensorFile {
    let mut file = TensorFile::default();
    for layer in resolved.layer_names().unwrap() {
        for record in &layer.experts {
            for (name, shape) in record.iter().zip(&layer.shapes) {
                put(&mut file, &format!("{name}.weight"), shape);
            }
        }
    }
    let feeds = [
        (0, "mlp", INNER),
        (1, "mlp", INNER),
        (2, "shared", SHARED),
        (3, "shared", SHARED),
    ];
    for (layer, name, inner) in feeds {
        let products = [
            ("gate_proj", [inner, HIDDEN]),
            ("up_proj", [inner, HIDDEN]),
            ("down_proj", [HIDDEN, inner]),
        ];
        for (product, shape) in products {
            put(
                &mut file,
                &format!("layers.{layer}.{name}.{product}.weight"),
                &shape,
            );
        }
        put(&mut file, &format!("layers.{layer}.norm.weight"), &[HIDDEN]);
    }
    for layer in [2, 3] {
        put(
            &mut file,
            &format!("layers.{layer}.gate.weight"),
            &[COUNT, HIDDEN],
        );
    }
    put(&mut file, "norm.weight", &[HIDDEN]);
    put(&mut file, "embed.weight", &[VOCAB, HIDDEN]);
    file
}

/// The catalog of `resolved`'s experts, and every one of them held, of `file`.
fn held(
    resolved: &Resolved<Choices>,
    file: &TensorFile,
) -> (Arc<ExpertCatalog<Experts>>, Resident<Backend>) {
    let mut catalog = ExpertCatalog::default();
    for (names, params) in resolved.experts().unwrap() {
        catalog.add_held(&Dense, file, params, &names).unwrap();
    }
    let catalog = Arc::new(catalog);
    let reader = SourceReader::new(Arc::clone(&catalog), file);
    let store = Resident::load(&Backend::new(), &reader, catalog.keys()).unwrap();
    (catalog, store)
}

/// The model that `resolved` describes, of `file`.
fn built(resolved: Resolved<Choices>, file: &TensorFile) -> Built {
    let experts = held(&resolved, file);
    build_with(resolved, Arc::new(Backend::new()), &Dense, file, experts).unwrap()
}

/// The same model made by hand of `resolved`'s settings and its weights loaded from `file`: each of its parts, a feed or experts,
/// runs a declaration of its own.
fn by_hand(resolved: Resolved<Choices>, file: &TensorFile) -> HandMade {
    let resolved = Arc::new(resolved);
    let backend = Backend::new();
    let on = Arc::new(Backend::new()).into();
    let loaded = load(&resolved, &on, &Dense, file, &InMemory).unwrap();

    // Each part, in order, of its declaration's weights.
    let keys = resolved.layout().iter().map(|work| match work {
        Work::Experts(key, _) => *key,
        _ => 0,
    });
    let parts = (loaded.declarations.into_iter().zip(keys))
        .map(|(declaration, key)| match declaration {
            LoadedDeclaration::Feed(params, weights, entry) => Part::feed(params, weights, entry),
            LoadedDeclaration::Experts(beside, entry) => Part::experts(key, beside, entry),
            _ => unreachable!("a feed or experts"),
        })
        .collect();
    let loaded = Loaded {
        states: loaded.states,
        parts,
        shortcut: loaded.shortcut,
        last: loaded.last,
        ends: loaded.ends,
        draft: None,
    };

    // Its experts, routed by the routers the spec names.
    let reads = Loader {
        backend: &backend,
        format: &Dense,
        source: file,
    };
    let cx = LoadCx::new(reads, DType::F32, HIDDEN);
    let experts = held(&resolved, file);
    let experts = RoutedExperts::<Swiglu, Route>::part(&resolved, experts, &cx).unwrap();
    Decoder::with_experts(Arc::new(backend), Running::from(resolved), loaded, experts).unwrap()
}

/// The prompt's step of `model`, of `plan`.
fn step<A: Fresh>(model: &A, plan: StepPlan<Backend>) -> Ran {
    let mut fresh = Sequence::new(model.fresh());
    run(
        model,
        &Arch(model),
        plan,
        (&mut [&mut fresh], &PROMPT),
        &How::default(),
    )
}

#[test]
fn a_model_of_weights_chosen_in_its_spec_gives_the_bytes_of_one_made_by_hand() {
    let resolved = || mixed().resolve().unwrap();
    let file = tensors(&resolved());
    let (model, hand) = (built(resolved(), &file), by_hand(resolved(), &file));

    let prompt = shapes()[0];
    let own = step(&model, plan::<Built>(model.config(), prompt));
    let want = step(&hand, plan::<HandMade>(hand.config(), prompt));
    assert_eq!(own.scores(), want.scores());
}

/// `plan` with the weights of its `at`th stage that has a choice made otherwise: fused where they were stored, stored where fused.
fn changed(mut plan: StepPlan<Backend>, at: usize) -> StepPlan<Backend> {
    let stages = plan.stages_mut().iter_mut();
    let mut chosen = stages.filter_map(|s| match &mut s.block {
        Block::FeedForward { arithmetic, .. }
        | Block::Moe { arithmetic, .. }
        | Block::MoeLocal { arithmetic, .. }
        | Block::Exchange { arithmetic, .. } => Some(arithmetic),
        _ => None,
    });
    let arithmetic = chosen.nth(at).unwrap();
    *arithmetic = if *arithmetic == RecordArithmetic::default() {
        RecordArithmetic::from([Fused; 3])
    } else {
        RecordArithmetic::default()
    };
    plan
}

#[test]
fn a_plan_altered_to_other_weights_is_refused() {
    let resolved = mixed().resolve().unwrap();
    let file = tensors(&resolved);
    let model = built(resolved, &file);
    let own = || plan::<Built>(model.config(), shapes()[0]);
    model.accepts(&own()).unwrap();

    for at in 0..weights(&own()).len() {
        let changed = changed(own(), at);
        assert_matches!(
            model.accepts(&changed),
            Err(Error::Contract(_)),
            "stage {at}"
        );
    }
}

#[test]
fn ranks_whose_feeds_choose_other_weights_disagree() {
    let compared = |spec: Spec<Choices>| Choices::compared(&spec.resolve().unwrap());
    let own = compared(mixed());
    spec::agree(&own, &compared(mixed())).unwrap();

    // The first layer's feed, stored.
    let error = spec::agree(&own, &compared(layers(Stored))).unwrap_err();
    assert_eq!(
        cause::<Difference>(&error).path,
        "declarations.0.feed.settings.weights"
    );
}

/// An expert whose record holds an offset beside its matrices: up, the offset, down.
struct Offset;

/// An expert whose record holds a vector after each of its gate and up: gate, a vector, up, a vector, down.
struct Interleaved;

impl Expert for Offset {
    type Params = usize;

    fn shapes(&width: &usize) -> Vec<[usize; 2]> {
        vec![[width, width], [width, 1], [width, width]]
    }

    fn activations(&width: &usize) -> Activations {
        Activations {
            dtype: DType::F32,
            width,
        }
    }
}

impl Expert for Interleaved {
    type Params = usize;

    fn shapes(&width: &usize) -> Vec<[usize; 2]> {
        vec![
            [width, width],
            [width, 1],
            [width, width],
            [width, 1],
            [width, width],
        ]
    }

    fn activations(&width: &usize) -> Activations {
        Activations {
            dtype: DType::F32,
            width,
        }
    }
}

/// The weights an expert's matrices use, whatever its record holds beside them.
#[derive(Clone, Debug, PartialEq)]
struct Products(WeightArithmetic);

impl Describe for Offset {
    type Description = Products;
}

impl Describe for Interleaved {
    type Description = Products;
}

impl Named for Products {
    fn names(&self, _: Option<&str>) -> Vec<String> {
        Vec::new()
    }
}

impl DescribesExpert<Offset> for Products {
    fn params(&self, rows: Activations) -> Result<usize> {
        Ok(rows.width)
    }

    fn arithmetic(&self) -> RecordArithmetic {
        [self.0, Stored, self.0].into()
    }
}

impl DescribesExpert<Interleaved> for Products {
    fn params(&self, rows: Activations) -> Result<usize> {
        Ok(rows.width)
    }

    fn arithmetic(&self) -> RecordArithmetic {
        [self.0, Stored, self.0, Stored, self.0].into()
    }
}

/// A model whose experts are of kind `K`: their description is all that differs.
type OfKind<K> =
    Composed<Attention, Gated, Plain, Table, NoTokens, NoDraft, RoutedExperts<K, Route>>;

/// One layer of experts of kind `K`, described by `expert`.
fn experts_of<K>(expert: &Desc<K>) -> Resolved<OfKind<K>>
where
    K: Expert + Describe,
    Desc<K>: DescribesExpert<K>,
{
    let embedding = Name::root("embed");
    Spec::new(HIDDEN)
        .routes(routes())
        .joins(PlainSpec {
            eps: 1e-6,
            rounding: NormRounding::Once,
        })
        .ends(TableSpec {
            vocab: VOCAB,
            logits: None,
            embedding: embedding.clone(),
            head: embedding,
            tied: true,
        })
        .layers(1, |layer| {
            layer
                .experts(ExpertsSpec::new(expert.clone()), "")
                .after("norm");
        })
        .last("norm")
        .resolve()
        .unwrap()
}

/// What a serving rank that holds the experts numbered 0 of `resolved`, unquantized and of kind `K`, is told.
fn told<K>(resolved: &Resolved<OfKind<K>>) -> Vec<RecordArithmetic>
where
    K: Expert + Describe,
    Desc<K>: DescribesExpert<K>,
{
    ExpertArithmetic::<Set<K, Dense, Own>>::expert_arithmetic(resolved, 0)
}

#[test]
fn experts_stacked_as_laid_out_are_refused() {
    let rows = Activations {
        dtype: DType::F32,
        width: HIDDEN,
    };
    let expert = |gate_up| GatedSpec {
        gate_up,
        ..gated(INNER, Stored)
    };

    // Stacked or apart as described; not as each record lays them out.
    for (gate_up, stacked) in [(GateUp::Apart, false), (GateUp::Stacked, true)] {
        let params = DescribesExpert::<Swiglu>::params(&expert(gate_up), rows).unwrap();
        assert_eq!(params.stacked, stacked, "{gate_up:?}");
    }
    let refused = DescribesExpert::<Swiglu>::params(&expert(GateUp::AsLaidOut), rows);
    assert_matches!(
        cause::<ExpertSpecError>(&refused.unwrap_err()),
        ExpertSpecError::Layout
    );

    // A model of them, its rows' type said, is refused before the decoder reads a tensor: none is there to read.
    let spec = layers::<StreamJoin>(Stored).layers(1, |layer| {
        layer
            .experts(ExpertsSpec::new(expert(GateUp::AsLaidOut)), "")
            .after("norm");
    });
    let resolved = spec.resolve().unwrap();
    let file = TensorFile::default();
    let catalog = Arc::new(ExpertCatalog::<Experts>::default());
    let reader = SourceReader::new(Arc::clone(&catalog), &file);
    let store = Resident::load(&Backend::new(), &reader, []).unwrap();
    let built = build_with(
        resolved,
        Arc::new(Backend::new()),
        &Dense,
        &file,
        (catalog, store),
    );
    assert_matches!(
        cause::<ExpertSpecError>(&built.map(drop).unwrap_err()),
        ExpertSpecError::Layout
    );
}

#[test]
fn an_experts_choice_reaches_the_matrices_its_record_lays_out() {
    // A SwiGLU's gate, up and down.
    let swiglu = experts_of::<Swiglu>(&gated(INNER, Fused));
    assert_eq!(told(&swiglu), [RecordArithmetic::from([Fused; 3])]);

    // An offset stored beside its matrices.
    let offset = experts_of::<Offset>(&Products(Fused));
    assert_eq!(
        told(&offset),
        [RecordArithmetic::from([Fused, Stored, Fused])]
    );

    // Vectors stored between them.
    let interleaved = experts_of::<Interleaved>(&Products(Fused));
    let want = RecordArithmetic::from([Fused, Stored, Fused, Stored, Fused]);
    assert_eq!(told(&interleaved), slice::from_ref(&want));

    // As the plan asks it, whatever the step.
    let running = Running::from(Arc::new(interleaved));
    for shape in shapes() {
        let asked =
            spec::Described::<_, Dense>::arithmetic(&running, shape, ProductsOf::Experts(0));
        assert_eq!(asked, want);
    }

    // Stored where it chooses stored.
    let stored = experts_of::<Offset>(&Products(Stored));
    assert_eq!(told(&stored), [RecordArithmetic::default()]);
}
