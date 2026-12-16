//! The made-up model with routed experts, composed in code, on the CPU: whether its routes land on the host or its experts run from
//! them on the device, it gives the logits and keeps the rows of the model made by hand, step by step; its experts numbered otherwise,
//! out of order or with gaps, change nothing; a feed beside them is added to theirs; and what can't be is refused when it is resolved.

use std::{assert_matches, sync::Arc};

use rheon::{
    CombineOrder, Dense, Drive, Error, ExpertCatalog, ExpertKey, Result, Sequence, Set, TensorDesc,
    TensorFile,
    cpu::Backend,
    decoder::{
        Gated, NoDraft, NoTokens, Table, Work,
        spec::{
            AttentionSpec, Choices, Composed, Declaration, Describe, ExpertsOn, ExpertsSpec,
            GatedSpec, GroupedSpec, HeadSizes, Name, OfScoresSpec, Passed, PlainSpec, Resolved,
            RouteSpec, RoutedExperts, RouterSpec, RoutesSpec, Spec, States as RunStates, TableSpec,
            build_with,
        },
    },
    experts_store::{Resident, SourceReader},
    layers::{
        attn::{Softmax as Combine, sources::All},
        ffn::{SwigluArithmetic, SwigluParams},
        moe::{Best, Listed, Normalize, OfScores, OnHost, Own, Packed, Parted, Softmax, Swiglu},
        residual::{NormRounding, Plain},
    },
    mixers::{Attention, Grouped, NoNorms, NoRotation},
    states::{KeptPaired, Paired, Rows, States},
    testing::{self, Config, DTYPE, Lands, Stays, weights},
};
use rheon_testing::{steps::step, values};

/// The made-up model's attention: every head a query's and a key's, without places.
type Made = Attention<Grouped, All, Combine, NoNorms, NoRotation>;

/// Its choices, its experts routed by `R` and run as `W` says.
type Picked<R, W> =
    Composed<Made, Gated, Plain, Table, NoTokens, NoDraft, RoutedExperts<Swiglu, R, W>>;

/// Routes that land on the host.
type Landing = Picked<Parted<Softmax, Best, OfScores>, OnHost>;

/// Routes that stay on the device, where a layer's experts all stay.
type Staying = Picked<Packed<Softmax, Best, OfScores>, Listed>;

/// The experts of a made-up model, in `Dense`.
type Experts = Set<Swiglu, Dense, Own>;

/// The rows a sequence keeps, by where they start and how many they are, as bytes.
type Kept = Vec<(usize, usize, Vec<u8>)>;

/// What the model gives and keeps after each step.
type Stepped = Vec<(Vec<u32>, Kept)>;

/// The prompt, in two pieces, then two tokens decoded.
const STEPS: [&[u32]; 4] = [&[1, 70, 33, 202, 8], &[104, 6, 1, 33, 250], &[44], &[7]];

/// The made-up model's attention, described.
fn attention(c: &Config) -> AttentionSpec<GroupedSpec, (), (), (), ()> {
    let head = c.hidden / c.heads;
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        reason = "rounded to f32"
    )]
    let scale = (head as f64).sqrt().recip() as f32;
    AttentionSpec {
        heads: HeadSizes {
            heads: c.heads,
            key_heads: c.heads,
            key: head,
            value: head,
            scale,
        },
        shift: 0,
        keys: GroupedSpec {
            names: ["q", "k", "v", "o"].map(String::from),
            ..GroupedSpec::default()
        },
        reading: (),
        combine: (),
        norms: (),
        rotation: (),
    }
}

/// A gated feed of width `inner` between its products, named as the made-up model names them.
fn gated(c: &Config) -> GatedSpec {
    GatedSpec {
        clamp: c.clamp,
        names: ["gate", "up", "down"].map(String::from),
        ..GatedSpec::new(c.inner, SwigluArithmetic::DEFAULT)
    }
}

/// Its experts: records under `experts`, a router `router` whose weights are of the rows' type.
fn experts(c: &Config) -> ExpertsSpec<GatedSpec> {
    ExpertsSpec {
        router: RouterSpec {
            name: "router".into(),
            rounded: true,
        },
        ..ExpertsSpec::new(gated(c))
    }
}

/// Routes to `top` of `experts`, the best of a softmax of logits of the rows' type, their weights divided by their sum.
fn routes([experts, top]: [usize; 2]) -> RoutesSpec<RouteSpec<OfScoresSpec>> {
    let route = RouteSpec {
        rounded: true,
        order: CombineOrder::ExpertId,
        weigh: OfScoresSpec {
            normalize: Normalize::Always,
            epsilon: 0.0,
            scale: 1.0,
            rounded: true,
        },
    };
    RoutesSpec {
        experts,
        top,
        route,
    }
}

/// The made-up model of `c`, of choices `C` whose route `R` is described as [`Parted`]'s and [`Packed`]'s are, with nothing declared
/// yet: its routes, joins and ends.
fn bare<C, R, W>(c: &Config) -> Spec<C>
where
    C: Choices<Experts = RoutedExperts<Swiglu, R, W>, Shortcut = Plain, Ends = Table>,
    R: Describe<Description = RouteSpec<OfScoresSpec>>,
    W: 'static,
{
    Spec::new(c.hidden)
        .routes(routes([c.experts, c.top]))
        .joins(PlainSpec {
            eps: 1e-5,
            rounding: NormRounding::Twice,
        })
        .ends(TableSpec {
            vocab: c.vocab,
            logits: None,
            embedding: Name::under("embed"),
            head: Name::under("head"),
            tied: false,
        })
        .last("norm")
}

/// The made-up model of `c`, each layer's attention and then its experts, named as the layer is, numbered in the store as it is.
fn spec<C, R, W>(c: &Config) -> Spec<C>
where
    C: Choices<Mixer = Made, Experts = RoutedExperts<Swiglu, R, W>, Shortcut = Plain, Ends = Table>,
    R: Describe<Description = RouteSpec<OfScoresSpec>>,
    W: 'static,
{
    bare(c).layers(c.layers, |layer| {
        layer.mixer(attention(c), "attn").after("attn_norm");
        layer.experts(experts(c), "").after("feed_norm");
    })
}

/// The catalog of `resolved`'s experts that `source` holds, as its spec names them, of the rows of the type `source` stores.
fn catalog<C, R, W>(resolved: &Resolved<C>, source: &TensorFile) -> Arc<ExpertCatalog<Experts>>
where
    C: Choices<Experts = RoutedExperts<Swiglu, R, W>>,
    R: Describe,
    W: 'static,
{
    let mut catalog = ExpertCatalog::default();
    for (names, params) in resolved.experts().unwrap() {
        catalog.add_held(&Dense, source, params, &names).unwrap();
    }
    Arc::new(catalog)
}

/// Every expert of `catalog`, loaded from `source`, and held.
fn resident(catalog: &Arc<ExpertCatalog<Experts>>, source: &TensorFile) -> Resident<Backend> {
    let reader = SourceReader::new(Arc::clone(catalog), source);
    Resident::load(&Backend::new(), &reader, catalog.keys()).unwrap()
}

/// The bits of `model`'s scores of every row, and what its sequence keeps, after each of [`STEPS`] from `state`, an empty one's.
fn steps<A>(model: &A, config: &A::Config, state: A::State) -> Stepped
where
    A: Drive<Backend, State = States<Backend, Paired<Rows>>>,
{
    let backend = Backend::new();
    let mut sequence = Sequence::new(state);
    let mut stepped = Vec::new();
    for tokens in STEPS {
        let scores = step(&backend, (model, config), &mut sequence, tokens, None);
        let mut kept = Vec::new();
        let mut state = 0;
        while let Some(KeptPaired::Plain(rows)) = sequence.state().kept(state) {
            for tensor in [0, 1] {
                let cached = rows.tensor(tensor);
                kept.extend(
                    cached.map(|cached| (cached.start, cached.rows, cached.buffer.to_bytes())),
                );
            }
            state += 1;
        }
        stepped.push((scores.into_iter().map(f32::to_bits).collect(), kept));
    }
    stepped
}

/// What the made-up model made by hand gives and keeps, routed as `W` says.
fn by_hand<W: testing::Routing<Backend, Dense>>(source: &TensorFile) -> Stepped {
    let config = Config::routed();
    let catalog = Arc::new(testing::catalog(&config, &Dense, source).unwrap());
    let store = resident(&catalog, source);
    let backend = Arc::new(Backend::new());
    let model =
        testing::load_routed::<W, _, _, _>(backend, config, &Dense, source, (catalog, store))
            .unwrap();
    steps(&model, model.config(), model.state().unwrap())
}

/// What the model that `spec` describes gives and keeps, its experts all held.
fn composed<C, R, W>(spec: Spec<C>, source: &TensorFile) -> Result<Stepped>
where
    C: Choices<
            Mixer = Made,
            Feed = Gated,
            Tokens = NoTokens,
            Join = NoDraft,
            Experts = RoutedExperts<Swiglu, R, W>,
            Shortcut = Plain,
            Ends = Table,
        >,
    RoutedExperts<Swiglu, R, W>: ExpertsOn<
            Backend,
            Dense,
            Resident<Backend>,
            Input = (Arc<ExpertCatalog<Experts>>, Resident<Backend>),
        >,
    R: Describe,
    W: 'static,
{
    let resolved = spec.resolve()?.typed(&Dense, source)?;
    let catalog = catalog(&resolved, source);
    let store = resident(&catalog, source);
    let backend = Arc::new(Backend::new());
    let model = build_with(resolved, backend, &Dense, source, (catalog, store))?;
    let state = model.state()?;
    Ok(steps(&model, model.config(), state))
}

#[test]
fn a_model_with_routed_experts_composed_in_code_is_the_one_made_by_hand() {
    let (c, file) = (Config::routed(), weights(&Config::routed()));

    // Routes that land on the host.
    let want = by_hand::<Lands>(&file);
    assert!(
        want.iter()
            .all(|(scores, kept)| !scores.is_empty() && !kept.is_empty())
    );
    assert_eq!(composed(spec::<Landing, _, _>(&c), &file).unwrap(), want);

    // Routes that stay on the device, where every expert of a layer does.
    let want = by_hand::<Stays>(&file);
    assert_eq!(composed(spec::<Staying, _, _>(&c), &file).unwrap(), want);
}

#[test]
fn experts_numbered_out_of_order_or_with_gaps_change_nothing() {
    let (c, file) = (Config::routed(), weights(&Config::routed()));
    let want = composed(spec::<Landing, _, _>(&c), &file).unwrap();

    // Each layer's experts declared apart, the first numbered 9 and the second 2.
    for keys in [[9, 2], [4, 7]] {
        let mut spec = bare::<Landing, _, _>(&c);
        let layers = spec.declare_layers(c.layers, |layer| {
            layer.mixer(attention(&c), "attn").after("attn_norm");
        });
        for (at, (layer, key)) in layers.iter().zip(keys).enumerate() {
            let name = format!("layers.{at}");
            let experts =
                spec.declare_experts(experts(&c), &name, &format!("{name}.feed_norm"), key);
            spec.run_part(layer.parts()[0], None, Passed::default())
                .unwrap();
            spec.run_part(experts, None, Passed::default()).unwrap();
        }
        let resolved = spec.resolve().unwrap();
        let ran: Vec<_> = (resolved.layout().iter())
            .filter_map(|work| match work {
                Work::Experts(key, _) => Some(*key),
                _ => None,
            })
            .collect();
        assert_eq!(ran, keys);
        let typed = resolved.typed(&Dense, &file).unwrap();
        let named: Vec<u16> = typed
            .experts()
            .unwrap()
            .iter()
            .map(|(names, _)| names.layer)
            .collect();
        let mut sorted = keys;
        sorted.sort_unstable();
        assert_eq!(named, sorted);
        let catalog = catalog(&typed, &file);
        let store = resident(&catalog, &file);
        let model = build_with(
            typed,
            Arc::new(Backend::new()),
            &Dense,
            &file,
            (catalog, store),
        )
        .unwrap();
        assert_eq!(
            steps(&model, model.config(), model.state().unwrap()),
            want,
            "{keys:?}"
        );
        assert!(
            model
                .experts()
                .catalog
                .keys()
                .all(|key: ExpertKey| keys.contains(&key.layer))
        );
    }
}

/// `file` with a gated feed of the model's width beside each layer's experts, `shared`, its products' weights made up, its last
/// product's of zeros if `nothing`.
fn with_shared(file: &TensorFile, c: &Config, nothing: bool) -> TensorFile {
    let mut file = file.clone();
    for layer in 0..c.layers {
        for (part, shape) in [
            ("gate", [c.inner, c.hidden]),
            ("up", [c.inner, c.hidden]),
            ("down", [c.hidden, c.inner]),
        ] {
            let count = shape[0] * shape[1];
            let made = if nothing && part == "down" {
                vec![0.0; count]
            } else {
                values::around(count, layer * 7 + part.len(), 0.5)
            };
            let name = format!("layers.{layer}.shared.{part}.weight");
            file.insert(
                name,
                TensorDesc::new(DTYPE, shape),
                values::bytes(DTYPE, &made),
            )
            .unwrap();
        }
    }
    file
}

#[test]
fn a_feed_beside_experts_adds_to_theirs() {
    let (c, file) = (Config::routed(), weights(&Config::routed()));
    let alone = composed(spec::<Landing, _, _>(&c), &file).unwrap();
    let beside = |file: &TensorFile| {
        let spec = bare::<Landing, _, _>(&c).layers(c.layers, |layer| {
            layer.mixer(attention(&c), "attn").after("attn_norm");
            layer
                .experts(experts(&c), "")
                .beside(gated(&c), "shared")
                .after("feed_norm");
        });
        composed(spec, file).unwrap()
    };
    // A feed that adds nothing changes nothing; one that adds something changes the scores of every step.
    assert_eq!(beside(&with_shared(&file, &c, true)), alone);
    let added = beside(&with_shared(&file, &c, false));
    assert!(
        added
            .iter()
            .zip(&alone)
            .all(|((added, _), (alone, _))| added != alone)
    );
}

#[test]
fn what_cant_be_routed_is_refused() {
    let c = Config::routed();
    let refused = |spec: Spec<Landing>, why: &str| {
        let got = spec.resolve().map(drop);
        assert_matches!(got, Err(Error::InvalidConfig(m)) if m.contains(why), "{why}");
    };

    // Experts without routes.
    let mut unrouted = Spec::<Landing>::new(c.hidden)
        .joins(PlainSpec {
            eps: 1e-5,
            rounding: NormRounding::Twice,
        })
        .ends(TableSpec {
            vocab: c.vocab,
            logits: None,
            embedding: Name::under("embed"),
            head: Name::under("head"),
            tied: false,
        })
        .last("norm");
    unrouted = unrouted.layers(1, |layer| {
        layer.experts(experts(&c), "").after("feed_norm");
    });
    refused(unrouted, "routes of its experts");

    // Two parts numbered alike.
    let mut twice = bare::<Landing, _, _>(&c);
    for key in [3, 3] {
        let experts = twice.declare_experts(experts(&c), "layers.0", "layers.0.feed_norm", key);
        twice.run_part(experts, None, Passed::default()).unwrap();
    }
    refused(twice, "two declarations of experts numbered 3");

    // One part run twice.
    let mut again = bare::<Landing, _, _>(&c);
    let experts_once = again.declare_experts(experts(&c), "layers.0", "layers.0.feed_norm", 0);
    for _ in 0..2 {
        again
            .run_part(experts_once, None, Passed::default())
            .unwrap();
    }
    refused(again, "runs twice");

    // Routes to none of the experts, to more than there are, or to more than a `u16` numbers.
    for sizes in [[6, 0], [6, 7], [1 << 17, 2]] {
        let got = spec::<Landing, _, _>(&c)
            .routes(routes(sizes))
            .resolve()
            .map(drop);
        assert_matches!(got, Err(Error::Shape(m)) if m.contains("a route of rows to"), "{sizes:?}");
    }

    // Experts given states.
    let mut given = bare::<Landing, _, _>(&c);
    let part = given.declare_experts(experts(&c), "layers.0", "layers.0.feed_norm", 0);
    let fresh = Some(RunStates::Fresh);
    assert_matches!(
        given.run_part(part, fresh, Passed::default()),
        Err(Error::InvalidConfig(_))
    );

    // Experts of biased products, which a record doesn't hold: when what is known of them is asked.
    let biased = bare::<Landing, _, _>(&c).layers(1, |layer| {
        let mut experts = experts(&c);
        experts.expert.biased = true;
        layer.experts(experts, "").after("feed_norm");
    });
    let typed = biased
        .resolve()
        .unwrap()
        .typed(&Dense, &weights(&c))
        .unwrap();
    assert_matches!(typed.experts(), Err(Error::InvalidConfig(m)) if m.contains("biased"));
    assert!(
        typed
            .declarations()
            .iter()
            .any(|declaration| matches!(declaration, Declaration::Experts(_)))
    );
}

#[test]
fn rows_are_typed_by_either_table_or_said() {
    let c = Config::routed();
    let file = weights(&c);
    let resolved = || spec::<Landing, _, _>(&c).resolve().unwrap();

    // The embedding's type; the head's, where there is no embedding; none where neither is, unless the spec says it.
    assert_eq!(resolved().typed(&Dense, &file).unwrap().rows(), Some(DTYPE));
    let mut headless = file.clone();
    headless.tensors.remove("embed.weight");
    assert_eq!(
        resolved().typed(&Dense, &headless).unwrap().rows(),
        Some(DTYPE)
    );
    headless.tensors.remove("head.weight");
    let got = resolved().typed(&Dense, &headless).map(drop);
    assert_matches!(got, Err(Error::InvalidConfig(m)) if m.contains("`Spec::rows`"));
    let said = spec::<Landing, _, _>(&c).rows(DTYPE).resolve().unwrap();
    assert_eq!(said.typed(&Dense, &headless).unwrap().rows(), Some(DTYPE));
}

#[test]
fn a_catalog_other_than_the_spec_describes_is_refused() {
    let (c, file) = (Config::routed(), weights(&Config::routed()));
    let typed = || {
        let resolved = spec::<Landing, _, _>(&c).resolve().unwrap();
        resolved.typed(&Dense, &file).unwrap()
    };
    let built = |catalog: ExpertCatalog<Experts>| {
        let catalog = Arc::new(catalog);
        let store = resident(&catalog, &file);
        build_with(
            typed(),
            Arc::new(Backend::new()),
            &Dense,
            &file,
            (catalog, store),
        )
        .map(drop)
    };

    // Experts of a setting it doesn't describe, a limit on the activation's inputs; fewer of them than it routes to; and all of them
    // named, but one that the tensors don't hold, a gap.
    let mut lacking = file.clone();
    lacking
        .tensors
        .retain(|name, _| !name.starts_with("layers.0.experts.5."));
    let (mut clamped, mut fewer, mut gapped) = Default::default();
    for (mut names, params) in typed().experts().unwrap() {
        let limited = SwigluParams {
            clamp: Some(1.0),
            ..params
        };
        ExpertCatalog::add_held(&mut clamped, &Dense, &file, limited, &names).unwrap();
        ExpertCatalog::add_held(&mut gapped, &Dense, &lacking, params, &names).unwrap();
        names.experts.truncate(4);
        ExpertCatalog::add_held(&mut fewer, &Dense, &file, params, &names).unwrap();
    }
    for (catalog, why) in [
        (clamped, "clamp: Some(1.0), stacked: false, arithmetic"),
        (fewer, "are 4 of"),
        (gapped, "no tensors of layer 0's expert 5"),
    ] {
        let got = built(catalog);
        assert_matches!(got, Err(Error::InvalidConfig(m)) if m.contains(why), "{why}");
    }
}
