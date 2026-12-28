//! A composed decoder with an attention adapter before frozen resident experts.

use std::{
    collections::BTreeMap,
    num::NonZeroUsize,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};

use rheon_core::{
    Backend as Device, BufferWriter as _, CombineOrder, Cut, DType, Dense, DenseLayout,
    DeviceBuffer as _, Error, ExpertCatalog, ExpertKey, ExpertStore, Lease, PickId, Picks,
    Priority, ProductKey, ReadBack, RecordArithmetic, RecordLayout, Records, Result, RouteRow,
    Routing, Set, Slot, TensorDesc, TensorFile, TensorSource, TensorView, WeightArithmetic,
    capability::{ResidentStore, Trains},
    ir::{Block, PlanCtx, StepShape},
};
use rheon_decoder::{
    Gated, NoDraft, NoTokens, Table,
    spec::{
        self, AttentionSpec, Composed, ExpertsSpec, GatedSpec, GroupedSpec, HeadSizes, Name,
        OfScoresSpec, PlainSpec, RouteSpec, RoutedExperts, RouterSpec, RoutesSpec, Spec, TableSpec,
    },
};
use rheon_experts::{Resident, SourceReader};
use rheon_layers::{
    base::{AddAt, CopyRows, LowRank, LowRankRecord},
    ffn::{PickWeight, SwigluArithmetic, SwigluParams, SwigluRounding},
    moe::{
        Best, ExpertBackward, ExpertRows, FixedRouteBack, Fused, FusedRouteScores, Listed,
        MoeBlock, MoeExpertsBack, MoeRouted, Normalize, OfScores, OfScoresParams, OnHost, Own,
        Packed, PackedRouteScores, Parted, PartedParams, PartedWeights, Raw, RouteSteps,
        RouterBackward, RouterParams, RouterWeights, Routes, RoutesBack, ScoreBack as _, Softmax,
        SqrtSoftplus, Swiglu, Table as TokenTable, moe_block_back, pick_order, request,
    },
    residual::{NormRounding, Plain},
};
use rheon_mixers::Attention;
use rheon_quant_mlx::{Affine, AffineLayout, testing::experts::record};
use rheon_testing::{
    device::{read, run, upload},
    values::{near, pattern},
};
use rheon_train::{CrossEntropy, Trainer};

use super::{FILE, RANK, SCALE, Weights, adam, fixture, key, source, update};

#[path = "resident_moe/adapters.rs"]
mod adapters;
#[path = "resident_moe/adapters_local.rs"]
mod adapters_local;
#[path = "resident_moe/adapters_numerical.rs"]
mod adapters_numerical;
#[path = "resident_moe/distributed.rs"]
mod distributed;

type Choices<R, D, H = Table> =
    Composed<Attention, Gated, Plain, H, NoTokens, NoDraft, RoutedExperts<Swiglu, R, D>>;
type Experts = Set<Swiglu, Dense, Own>;
type Soft = Packed<Softmax, Best, OfScores>;
type HostScores = Parted<SqrtSoftplus, Best, OfScores>;

const COUNT: usize = 3;
const PRODUCT: &str = "parts.0.keys.output";

struct WeightsOf {
    base: Weights,
    extras: TensorFile,
}

impl TensorSource for WeightsOf {
    fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        self.extras
            .tensor(name)
            .or_else(|| self.base.tensor(name))
            .or_else(|| {
                name.strip_prefix("model.layers.1.")
                    .and_then(|tail| self.base.tensor(&format!("model.layers.0.{tail}")))
            })
    }
}

fn described<R, D>(weight: PickWeight) -> (spec::Resolved<Choices<R, D>>, WeightsOf)
where
    R: spec::Describe<Description = RouteSpec<OfScoresSpec>>,
    D: 'static,
{
    described_layers(weight, 1)
}

fn described_layers<R, D>(
    weight: PickWeight,
    layers: usize,
) -> (spec::Resolved<Choices<R, D>>, WeightsOf)
where
    R: spec::Describe<Description = RouteSpec<OfScoresSpec>>,
    D: 'static,
{
    described_with_head::<R, D, Table>(weight, layers)
}

#[expect(
    clippy::too_many_lines,
    reason = "one decoder description and its frozen weights"
)]
fn described_with_head<R, D, H>(
    weight: PickWeight,
    layers: usize,
) -> (spec::Resolved<Choices<R, D, H>>, WeightsOf)
where
    R: spec::Describe<Description = RouteSpec<OfScoresSpec>>,
    D: 'static,
    H: spec::Describe<Description = TableSpec>,
{
    let (c, base) = source();
    let attention = AttentionSpec {
        heads: HeadSizes {
            heads: c.heads,
            key_heads: c.key_heads,
            key: c.head,
            value: c.head,
            scale: f32::from(u16::try_from(c.head).unwrap()).sqrt().recip(),
        },
        shift: 0,
        keys: GroupedSpec::default(),
        reading: (),
        combine: (),
        norms: (),
        rotation: c.frequencies,
    };
    let feed = GatedSpec::new(c.intermediate, SwigluArithmetic::DEFAULT);
    let mut experts = ExpertsSpec::new(GatedSpec::new(
        c.intermediate,
        SwigluArithmetic {
            rounding: if weight == PickWeight::Activation {
                SwigluRounding::Once
            } else {
                SwigluRounding::Twice
            },
            weight,
        },
    ));
    experts.router = RouterSpec {
        name: "router".into(),
        rounded: false,
        pick: None,
    };
    let resolved = Spec::<Choices<R, D, H>>::new(c.hidden)
        .rows(DType::F32)
        .joins(PlainSpec {
            eps: c.norm_eps,
            rounding: NormRounding::Twice,
        })
        .ends(TableSpec {
            vocab: c.vocab,
            logits: None,
            embedding: Name::under("embed_tokens"),
            head: Name::root("lm_head"),
            tied: c.tied,
        })
        .routes(RoutesSpec {
            experts: COUNT,
            top: 2,
            route: RouteSpec {
                rounded: false,
                order: CombineOrder::ExpertId,
                weigh: OfScoresSpec {
                    normalize: Normalize::Always,
                    epsilon: 1e-20,
                    scale: 1.3,
                    rounded: false,
                },
                pick: (),
            },
        })
        .layers(layers, |layer| {
            layer
                .token_mixer(attention.clone(), "self_attn")
                .after("input_layernorm");
            layer
                .experts(experts.clone(), "moe")
                .beside(feed.clone(), "mlp")
                .after("post_attention_layernorm");
        })
        .last("norm")
        .within("model")
        .resolve()
        .unwrap();

    let mut extras = TensorFile::default();
    let mut write = |name: String, shape: [usize; 2], vals: Vec<f32>| {
        let desc = TensorDesc::new(DType::F32, shape);
        let bytes = vals.into_iter().flat_map(f32::to_le_bytes).collect();
        extras.tensors.insert(name, (desc, bytes));
    };
    let mut seed = 19_u32;
    let mut values = |len: usize, span| {
        (0..len)
            .map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (f32::from((seed >> 24) as u8) - 127.5) * span / 128.
            })
            .collect()
    };
    for names in resolved.layer_names().unwrap() {
        for group in &names.experts {
            for (name, &shape) in group.iter().zip(&names.shapes) {
                write(
                    format!("{name}.weight"),
                    shape,
                    values(shape[0] * shape[1], 0.23),
                );
            }
        }
    }
    for layer in 0..layers {
        write(
            format!("model.layers.{layer}.moe.router.weight"),
            [COUNT, c.hidden],
            values(COUNT * c.hidden, 0.3),
        );
    }
    (resolved, WeightsOf { base, extras })
}

fn store<B: Device>(
    backend: &B,
    weights: &WeightsOf,
    layers: Vec<(rheon_core::LayerNames, rheon_layers::ffn::SwigluParams)>,
) -> (Arc<ExpertCatalog<Experts>>, Resident<B>) {
    let catalog = expert_catalog(weights, layers);
    let reader = SourceReader::new(Arc::clone(&catalog), weights);
    let keys: Vec<_> = catalog
        .layers()
        .flat_map(|(layer, records)| records.ids().map(move |expert| ExpertKey { layer, expert }))
        .collect();
    let store = Resident::load(backend, &reader, keys).unwrap();
    (catalog, store)
}

/// The layouts of the fixture's experts, independent of which device holds their records.
fn expert_catalog(
    weights: &WeightsOf,
    layers: Vec<(rheon_core::LayerNames, SwigluParams)>,
) -> Arc<ExpertCatalog<Experts>> {
    let mut catalog = ExpertCatalog::default();
    for (names, params) in layers {
        catalog.add_held(&Dense, weights, params, &names).unwrap();
    }
    Arc::new(catalog)
}

/// One failed lease can be injected after the listed forward pinned its real records.
struct TrainingStore<B: Device> {
    backend: Arc<B>,
    resident: Resident<B>,
    reject: Arc<AtomicBool>,
    requests: Arc<AtomicUsize>,
}

impl<B: Device> ResidentStore<B> for TrainingStore<B> {}

impl<B: Device> ExpertStore<B> for TrainingStore<B> {
    fn request(&self, layer: u16, ids: &[u16], priority: Priority) -> Result<Vec<Lease<B>>> {
        self.requests.fetch_add(1, Ordering::Relaxed);
        let mut leases = self.resident.request(layer, ids, priority)?;
        if let Some(lease) = leases.first_mut()
            && self.reject.swap(false, Ordering::Relaxed)
        {
            let bytes = lease.buffer().byte_len();
            let desc = TensorDesc::new(DType::U8, [bytes]);
            let mut slot = Slot::new(&*self.backend, 0, &desc)?;
            let fill = Slot::assign(&mut slot, lease.key(), &*self.backend)?;
            fill.finish(Err(Error::Abandoned));
            *lease = Slot::lease(&slot)?;
        }
        Ok(leases)
    }

    fn stay(&self, layer: u16) -> Result<Vec<Lease<B>>> {
        self.resident.stay(layer)
    }
}

/// Ensures the model actually submits a device route without landing it on the host.
fn assert_route_plan<B: Device, A: Trains<B>>(
    backend: &B,
    model: &A,
    config: &A::Config,
    listed: bool,
    weight: PickWeight,
) {
    let shape = StepShape::Prefill { tokens: 3 };
    let plan = A::plan(config, shape, &mut PlanCtx::new(backend)).unwrap();
    let router = plan
        .stages()
        .iter()
        .position(|s| matches!(s.block, Block::Router { .. }))
        .unwrap();
    assert_eq!(
        model
            .forward_cuts(&plan)
            .iter()
            .any(|cut| { matches!(*cut, Cut::Submit(at) if at == router + 1) }),
        listed,
    );
    let shared = plan
        .stages()
        .iter()
        .any(|s| matches!(s.block, Block::Moe { shared: true, .. }));
    assert_eq!(shared, weight == PickWeight::Activation);
}

macro_rules! check {
    ($backend:expr, $route:ty, $runner:ty, $weight:expr, $retry:literal) => {{
        let backend = Arc::new($backend);
        let reject = Arc::new(AtomicBool::new(false));
        let requests = Arc::new(AtomicUsize::new(0));
        let make = |change: f32| {
            let (spec, weights) = described::<$route, $runner>($weight);
            let (catalog, resident) = store(&*backend, &weights, spec.experts().unwrap());
            let store = TrainingStore {
                backend: Arc::clone(&backend),
                resident,
                reject: Arc::clone(&reject),
                requests: Arc::clone(&requests),
            };
            let model = spec::build_with(
                spec,
                Arc::clone(&backend),
                &Dense,
                &weights,
                (catalog, store),
            )
            .unwrap();
            let config = model.config().clone();
            assert_route_plan(&*backend, &model, &config, $retry, $weight);
            let a = fixture(FILE, &format!("{PRODUCT}.a"));
            let mut b = fixture(FILE, &format!("{PRODUCT}.b"));
            b[0] += change;
            let term = LowRankRecord {
                a: upload(&*backend, DType::F32, &a),
                b: upload(&*backend, DType::F32, &b),
                rank: RANK,
                scale: SCALE,
            };
            let records =
                BTreeMap::from([(ProductKey::parse(PRODUCT).unwrap(), (term, AddAt::Rounded))]);
            let model = model.with_term_records::<LowRank>(records).unwrap();
            Trainer::new(
                (Arc::clone(&backend), backend.new_queue().unwrap()),
                (model, config),
                vec![key(PRODUCT)],
                (CrossEntropy, adam()),
            )
        };
        let examples = update();
        let mut chunked = make(0.)
            .chunks(NonZeroUsize::new(3).unwrap())
            .keeping(false);
        let mut whole = make(0.);
        let kept = make(0.).chunks(NonZeroUsize::new(3).unwrap()).keeping(true);
        let read_grads = |g: &rheon_train::Gradients<_>| {
            g.sums[&key(PRODUCT)]
                .iter()
                .flat_map(|part| read(&*backend, DType::F32, part))
                .collect::<Vec<_>>()
        };
        let uncut = whole.gradients(&examples).unwrap().unwrap();
        requests.store(0, Ordering::Relaxed);
        let cut = chunked.gradients(&examples).unwrap().unwrap();
        if $retry {
            let chunks: usize = examples
                .iter()
                .map(|example| example.tokens.len().div_ceil(3))
                .sum();
            // Every request is from a backward. The listed forward already holds all its leases.
            assert_eq!(requests.load(Ordering::Relaxed), chunks);
        }
        near(&[cut.loss], &[uncut.loss], 1e-5, "resident MoE loss");
        let g = read_grads(&cut);
        near(
            &g,
            &read_grads(&uncut),
            2e-5,
            "resident MoE adapter gradients",
        );
        assert!(g.iter().any(|x| x.abs() > 1e-6));
        let saved = kept.gradients(&examples).unwrap().unwrap();
        near(&[saved.loss], &[cut.loss], 1e-6, "kept resident MoE loss");
        near(
            &read_grads(&saved),
            &g,
            2e-6,
            "kept resident MoE adapter gradients",
        );
        {
            let delta = 0.003;
            let plus = make(delta).gradients(&examples).unwrap().unwrap().loss;
            let minus = make(-delta).gradients(&examples).unwrap().unwrap().loss;
            let b = read(&*backend, DType::F32, &cut.sums[&key(PRODUCT)][1]);
            let numerical = (plus - minus) / (2. * delta);
            near(
                &b[..1],
                &[numerical],
                2e-4,
                "finite differences through the resident MoE",
            );
        }

        macro_rules! frozen {
            ($train:expr) => {{
                let state = $train.model().experts();
                let (&layer, weights) = state.routers.iter().next().unwrap();
                let router = backend.read_back(&weights.matrix).unwrap();
                let records: Vec<_> = state
                    .store
                    .request(layer, &[0, 1, 2], Priority::Demand)
                    .unwrap()
                    .iter()
                    .map(|lease| backend.read_back(lease.buffer()).unwrap())
                    .collect();
                (router, records)
            }};
        }
        macro_rules! params {
            ($train:expr) => {{
                $train
                    .model()
                    .params(&key(PRODUCT))
                    .unwrap()
                    .into_iter()
                    .flat_map(|b| read(&*backend, DType::F32, b))
                    .collect::<Vec<_>>()
            }};
        }
        let before = frozen!(chunked);
        if $retry {
            let original = params!(chunked);
            requests.store(0, Ordering::Relaxed);
            reject.store(true, Ordering::Relaxed);
            assert!(chunked.update(&examples).is_err());
            assert_eq!(requests.load(Ordering::Relaxed), 1);
            assert!(!reject.load(Ordering::Relaxed));
            assert_eq!(chunked.count(), 0);
            assert_eq!(params!(chunked), original);
            assert_eq!(frozen!(chunked), before);
        }
        whole.update(&examples).unwrap();
        chunked.update(&examples).unwrap();
        assert_eq!(before, frozen!(chunked));
        near(
            &params!(chunked),
            &params!(whole),
            2e-5,
            "resident MoE update",
        );
    }};
}

macro_rules! families {
    ($backend:ty) => {{
        check!(
            <$backend>::new().unwrap(),
            Fused,
            OnHost,
            PickWeight::Output,
            false
        );
        check!(
            <$backend>::new().unwrap(),
            HostScores,
            OnHost,
            PickWeight::Activation,
            false
        );
        check!(
            <$backend>::new().unwrap(),
            Soft,
            Listed,
            PickWeight::Output,
            true
        );
    }};
}

#[test]
fn resident_cpu() {
    check!(
        rheon_backend_cpu::Backend::new(),
        Fused,
        OnHost,
        PickWeight::Output,
        false
    );
    check!(
        rheon_backend_cpu::Backend::new(),
        HostScores,
        OnHost,
        PickWeight::Activation,
        false
    );
    check!(
        rheon_backend_cpu::Backend::new(),
        Soft,
        Listed,
        PickWeight::Output,
        true
    );
}

#[cfg(target_os = "macos")]
#[test]
fn resident_metal() {
    families!(rheon_backend_metal::Backend);
}

#[test]
#[ignore = "needs a CUDA device"]
fn resident_cuda() {
    families!(rheon_backend_cuda::Backend);
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "needs a Vulkan device"]
fn resident_vulkan() {
    families!(rheon_backend_vulkan::Backend);
}

/// Numerical input and weight derivatives on a repeated pick of weight zero.
#[expect(
    clippy::too_many_lines,
    reason = "one fixture for finite differences and invalid picks"
)]
fn repeated<B>(backend: &B, weight: PickWeight)
where
    B: ReadBack + CopyRows + MoeBlock<Swiglu, Dense> + MoeExpertsBack<Swiglu, Dense>,
{
    let (plan, weights) = described::<Fused, OnHost>(weight);
    let (catalog, store) = store(backend, &weights, plan.experts().unwrap());
    let (layer, records) = catalog.layers().next().unwrap();
    let p = records.params();
    let width = p.hidden;
    let route = Routing {
        rows: vec![
            RouteRow {
                ids: vec![2, 0, 2],
                weights: vec![0.0, 0.4, 0.6],
            },
            RouteRow {
                ids: vec![2, 1],
                weights: vec![0.3, 0.7],
            },
        ],
        order: CombineOrder::ExpertId,
    };
    let arithmetic = RecordArithmetic::default();
    let values: Vec<_> = (0..2 * width)
        .map(|i| 0.1 + f32::from(u8::try_from(i % 9).unwrap()) * 0.07)
        .collect();
    let seed: Vec<_> = (0..2 * width)
        .map(|i| 0.2 - f32::from(u8::try_from(i % 7).unwrap()) * 0.03)
        .collect();
    let dy = upload(backend, DType::F32, &seed);
    let x = upload(backend, DType::F32, &values);
    let [mut dx, mut dw] = [
        backend
            .alloc_unset(&TensorDesc::new(DType::F32, [2, width]))
            .unwrap(),
        backend
            .alloc_unset(&TensorDesc::new(DType::F32, [5]))
            .unwrap(),
    ];
    let ask =
        |route: &Routing| request(&store, layer, &Picks::all(route), Priority::Demand).unwrap();
    run(backend, |batch| {
        let gradient = ExpertBackward {
            listed: None,
            x: &x,
            dy: &dy,
            inputs: Some(&mut dx),
            weights: Some(&mut dw),
        };
        moe_block_back::<B, Experts>(
            backend,
            batch,
            p,
            records,
            &arithmetic,
            &route,
            ask(&route),
            gradient,
        )
    })
    .unwrap();
    let input_gradient = read(backend, DType::F32, &dx);
    let pick_gradient = read(backend, DType::F32, &dw);
    assert!(
        pick_gradient[0].abs() > 1e-5,
        "zero pick still receives a weight gradient"
    );
    near(
        &pick_gradient[..1],
        &pick_gradient[2..3],
        1e-6,
        "two positions of the same expert",
    );

    let objective = |x: &[f32], route: &Routing| {
        let x = upload(backend, DType::F32, x);
        let mut y = backend.alloc_unset(&p.rows(2)).unwrap();
        run(backend, |batch| {
            backend.moe_block(
                batch,
                p,
                records,
                &arithmetic,
                &x,
                route,
                ask(route),
                &mut y,
            )
        })
        .unwrap();
        let y = read(backend, DType::F32, &y);
        seed.iter().zip(y).map(|(a, b)| a * b).sum::<f32>()
    };
    let delta = 0.01;
    for (i, &expected) in pick_gradient.iter().enumerate() {
        let (row, at) = if i < 3 { (0, i) } else { (1, i - 3) };
        let mut m = route.clone();
        m.rows[row].weights[at] += delta;
        let plus = objective(&values, &m);
        m.rows[row].weights[at] -= 2. * delta;
        let minus = objective(&values, &m);
        near(
            &[expected],
            &[(plus - minus) / (2. * delta)],
            2e-5,
            "resident expert weight cotangent",
        );
    }
    for i in [0, width.saturating_sub(1), width] {
        let mut x = values.clone();
        x[i] += delta;
        let plus = objective(&x, &route);
        x[i] -= 2. * delta;
        let minus = objective(&x, &route);
        near(
            &[input_gradient[i]],
            &[(plus - minus) / (2. * delta)],
            2e-5,
            "resident expert input cotangent",
        );
    }

    let cpu = rheon_backend_cpu::Backend::new();
    let (host_catalog, host_store) = self::store(&cpu, &weights, plan.experts().unwrap());
    let host_records = host_catalog.layer(layer).unwrap();
    for split in [0, 1, 2] {
        // Repartition by expert id, including an empty owner, and return replies out of order.
        let host = request(&host_store, layer, &Picks::all(&route), Priority::Demand).unwrap();
        let on_host = host
            .into_iter()
            .filter(|e| e.lease.key().expert < split)
            .collect();
        let on_device = ask(&route)
            .into_iter()
            .filter(|e| e.lease.key().expert >= split)
            .collect();
        let mut replies = owner_backward(backend, p, records, on_device, (&values, &seed));
        replies.extend(owner_backward(
            &cpu,
            p,
            host_records,
            on_host,
            (&values, &seed),
        ));
        replies.reverse();

        let places = route
            .locate(replies.iter().map(|reply| reply.pick))
            .unwrap();
        let assembled_weights: Vec<_> = places
            .iter()
            .flatten()
            .map(|&at| replies[at].weight)
            .collect();
        near(
            &assembled_weights,
            &pick_gradient,
            2e-5,
            "emulated owners' pick gradients",
        );
        let mut assembled_inputs = vec![0.0; values.len()];
        for (row, input) in assembled_inputs.chunks_exact_mut(width).enumerate() {
            for at in route.combine_order(row) {
                let reply = &replies[places[row][at]];
                for (value, &part) in input.iter_mut().zip(&reply.input) {
                    *value += part;
                }
            }
        }
        near(
            &assembled_inputs,
            &input_gradient,
            2e-5,
            "emulated owners' input gradients",
        );
    }

    let mut bad = ask(&route);
    bad[0].weights[0] += 0.5;
    let queue = backend.new_queue().unwrap();
    let mut batch = rheon_core::Queue::batch(&queue);
    let gradient = ExpertBackward {
        listed: None,
        x: &x,
        dy: &dy,
        inputs: Some(&mut dx),
        weights: None,
    };
    let error = moe_block_back::<B, Experts>(
        backend,
        &mut batch,
        p,
        records,
        &arithmetic,
        &route,
        bad,
        gradient,
    );
    std::assert_matches!(error, Err(Error::Mismatch(_)));

    // Direct replay must refuse a listed route of a different row count.
    let mut list = route.clone();
    list.rows.pop();
    let mut batch = rheon_core::Queue::batch(&queue);
    std::assert_matches!(
        backend.moe_experts_back(
            &mut batch,
            p,
            records,
            &arithmetic,
            ask(&route),
            ExpertBackward {
                listed: Some(&list),
                x: &x,
                dy: &dy,
                inputs: None,
                weights: Some(&mut dw),
            },
        ),
        Err(Error::Mismatch(_))
    );
}

/// One pick's reply from an emulated owner.
struct Reply {
    pick: PickId,
    input: Vec<f32>,
    weight: f32,
}

/// Differentiates a subset using only the backend's expert contract.
fn owner_backward<B: ReadBack + MoeExpertsBack<Swiglu, Dense>>(
    backend: &B,
    params: &SwigluParams,
    records: &impl Records<DenseLayout>,
    experts: Vec<ExpertRows<B>>,
    (values, seed): (&[f32], &[f32]),
) -> Vec<Reply> {
    let picks = pick_order(&experts);
    if picks.is_empty() {
        return Vec::new();
    }
    let x = upload(backend, params.dtype, values);
    let dy = upload(backend, DType::F32, seed);
    let mut dx = backend
        .alloc_unset(&TensorDesc::new(DType::F32, [picks.len(), params.hidden]))
        .unwrap();
    let mut dw = backend
        .alloc_unset(&TensorDesc::new(DType::F32, [picks.len()]))
        .unwrap();
    run(backend, |batch| {
        backend.moe_experts_back(
            batch,
            params,
            records,
            &RecordArithmetic::default(),
            experts,
            ExpertBackward {
                listed: None,
                x: &x,
                dy: &dy,
                inputs: Some(&mut dx),
                weights: Some(&mut dw),
            },
        )
    })
    .unwrap();
    let input = read(backend, DType::F32, &dx);
    let weight = read(backend, DType::F32, &dw);
    picks
        .into_iter()
        .zip(input.chunks_exact(params.hidden))
        .zip(weight)
        .map(|((pick, input), weight)| Reply {
            pick,
            input: input.to_vec(),
            weight,
        })
        .collect()
}

/// The host table's fixed choices may repeat, and a raw score can be zero.
fn fixed_table<B>(backend: &B)
where
    B: ReadBack + RouteSteps + FixedRouteBack,
{
    type Route = Parted<Raw, TokenTable, OfScores>;
    let p = PartedParams {
        dtype: DType::F32,
        logits: DType::F32,
        hidden: 3,
        experts: 3,
        top: 3,
        weigh: OfScoresParams {
            normalize: Normalize::Always,
            epsilon: 0.5,
            scale: 2.,
            to: None,
        },
        order: CombineOrder::Pick,
    };
    let matrix = upload(backend, DType::F32, &[1., 0., 0., 0., 1., 0., 0., 0., 1.]);
    let weights = PartedWeights {
        matrix,
        bias: None,
        pick: Arc::from([1, 1, 0]),
        eligible: vec![],
    };
    let tokens = backend
        .upload(&TensorView::new(TensorDesc::new(DType::U32, [1]), &0_u32.to_le_bytes()).unwrap())
        .unwrap();
    let x = upload(backend, DType::F32, &[0., 1., 2.]);
    let mut logits = backend
        .alloc_unset(&TensorDesc::new(DType::F32, [1, 3]))
        .unwrap();
    run(backend, |batch| {
        Route::encode(backend, batch, &p, &weights, &x, Some(&tokens), &mut logits)
    })
    .unwrap();
    let plain = Route::land(backend, &p, &weights, &logits, Some(&tokens)).unwrap();
    let (route, tape) =
        Route::land_training(backend, &p, &weights, &logits, Some(&tokens)).unwrap();
    assert_eq!(route, plain);
    assert_eq!(route.rows[0].ids, [1, 1, 0]);
    assert_eq!(route.rows[0].weights[2], 0.0);

    let dy = upload(backend, DType::F32, &[1., 4., 3.]);
    let mut dx = backend
        .alloc_unset(&TensorDesc::new(DType::F32, [1, 3]))
        .unwrap();
    run(backend, |batch| {
        Route::backward(
            backend,
            batch,
            &p,
            &weights,
            RouterBackward {
                route: &route,
                x: &x,
                dy: &dy,
                dx: &mut dx,
                tape: tape.as_ref(),
            },
        )
    })
    .unwrap();
    near(
        &read(backend, DType::F32, &dx),
        &[2.4 - 1.6, 4. - 3.2, 0.],
        2e-6,
        "fixed repeated router picks",
    );
}

macro_rules! fixed_experts {
    ($backend:expr) => {{
        let backend = $backend;
        fixed_table(&backend);
        fused_small_scores(&backend);
        compare_routers(&backend);
        softplus_tiny_scores(&backend);
        indexed_rows(&backend);
        repeated(&backend, PickWeight::Output);
        repeated(&backend, PickWeight::Activation);
    }};
}

#[test]
fn fixed_cpu() {
    fixed_experts!(rheon_backend_cpu::Backend::new());
}

#[cfg(target_os = "macos")]
#[test]
fn fixed_metal() {
    fixed_experts!(rheon_backend_metal::Backend::new().unwrap());
}

#[test]
#[ignore = "needs a CUDA device"]
fn fixed_cuda() {
    fixed_experts!(rheon_backend_cuda::Backend::new().unwrap());
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "needs a Vulkan device"]
fn fixed_vulkan() {
    fixed_experts!(rheon_backend_vulkan::Backend::new().unwrap());
}

/// Applies the same seed to one leased affine record on every backend.
#[expect(
    clippy::too_many_lines,
    reason = "the same affine lease is used by forward and backward"
)]
fn affine_back<B>(
    backend: &B,
    params: &SwigluParams,
    layout: &RecordLayout<AffineLayout>,
    record: &[u8],
    (arithmetic, listed): (WeightArithmetic, bool),
) -> (Vec<f32>, Vec<f32>)
where
    B: ReadBack + MoeExpertsBack<Swiglu, Affine> + MoeRouted<Swiglu, Affine>,
{
    let key = ExpertKey {
        layer: 0,
        expert: 0,
    };
    let mut slot = Slot::new(backend, 0, &TensorDesc::new(DType::U8, [record.len()])).unwrap();
    let fill = Slot::assign(&mut slot, key, backend).unwrap();
    fill.writer().write(0, record).unwrap();
    fill.finish(Ok(()));

    let x = upload(backend, params.dtype, &pattern(2 * params.hidden, 17));
    let seed = pattern(2 * params.hidden, 22);
    let dy = upload(backend, DType::F32, &seed);
    let weights = if listed { [1.0; 2] } else { [0.75, 0.0] };
    let route = Routing {
        rows: weights
            .into_iter()
            .rev()
            .map(|w| RouteRow {
                ids: vec![0],
                weights: vec![w],
            })
            .collect(),
        order: CombineOrder::Pick,
    };
    let expert = ExpertRows {
        lease: Slot::lease(&slot).unwrap(),
        picks: vec![
            PickId {
                row: 1,
                position: 0,
            },
            PickId {
                row: 0,
                position: 0,
            },
        ],
        weights: weights.to_vec(),
    };
    let mut dx = backend
        .alloc_unset(&TensorDesc::new(DType::F32, [2, params.hidden]))
        .unwrap();
    let mut dw = backend
        .alloc_unset(&TensorDesc::new(DType::F32, [2]))
        .unwrap();
    let arithmetic = RecordArithmetic::from([arithmetic; 3]);
    run(backend, |batch| {
        backend.moe_experts_back(
            batch,
            params,
            layout,
            &arithmetic,
            vec![expert],
            ExpertBackward {
                listed: listed.then_some(&route),
                x: &x,
                dy: &dy,
                inputs: Some(&mut dx),
                weights: Some(&mut dw),
            },
        )
    })
    .unwrap();

    let weights = read(backend, DType::F32, &dw);
    if listed {
        let router = RouterParams {
            dtype: params.dtype,
            hidden: params.hidden,
            experts: 1,
            top: 1,
            normalize: Normalize::Never,
            scale: 1.0,
            order: route.order,
        };
        let packed = router.encode(&route.rows).unwrap();
        let packed = backend
            .upload(&TensorView::new(router.route(2), &packed).unwrap())
            .unwrap();
        let list = Arc::new(
            backend
                .list(params, layout, 1, vec![Slot::lease(&slot).unwrap()], None)
                .unwrap(),
        );
        assert!(backend.takes(&list, &arithmetic));
        let mut y = backend.alloc_unset(&params.rows(2)).unwrap();
        run(backend, |batch| {
            backend.moe_routed(
                batch,
                params,
                &list,
                &arithmetic,
                &router,
                &packed,
                &x,
                &mut y,
            )
        })
        .unwrap();
        let y = read(backend, params.dtype, &y);
        let expected: Vec<_> = y
            .chunks_exact(params.hidden)
            .zip(seed.chunks_exact(params.hidden))
            .rev()
            .map(|(y, seed)| y.iter().zip(seed).map(|(y, seed)| y * seed).sum())
            .collect();
        near(
            &weights,
            &expected,
            1e-6,
            "affine weight gradient from the listed forward",
        );
    }
    (read(backend, DType::F32, &dx), weights)
}

/// Both weight points, three matrix arithmetic modes and independent record layouts.
fn affine<B: ReadBack + MoeExpertsBack<Swiglu, Affine> + MoeRouted<Swiglu, Affine>>(backend: &B) {
    let cpu = rheon_backend_cpu::Backend::new();
    let params = SwigluParams {
        dtype: DType::BF16,
        hidden: 256,
        intermediate: 256,
        clamp: Some(0.5),
        stacked: false,
        arithmetic: SwigluArithmetic::DEFAULT,
    };
    let (layout, record) = record(&params, 0, [(32, true, 5), (64, true, 5), (128, false, 5)]);
    for weight in [PickWeight::Output, PickWeight::Activation] {
        let mut params = params;
        params.arithmetic.weight = weight;
        for arithmetic in [
            WeightArithmetic::Stored,
            WeightArithmetic::Rounded,
            WeightArithmetic::Fused,
        ] {
            let (cpu_inputs, cpu_picks) =
                affine_back(&cpu, &params, &layout, &record, (arithmetic, false));
            let (input_gradient, pick_gradient) =
                affine_back(backend, &params, &layout, &record, (arithmetic, false));
            let case = format!("{weight:?}, {arithmetic:?}");
            assert!(cpu_inputs.iter().any(|v| v.abs() > 0.01), "{case}");
            assert!(
                cpu_picks[1].abs() > 0.01,
                "{case}: the zero-weight pick's cotangent"
            );
            near(&input_gradient, &cpu_inputs, 0.002, &case);
            near(&pick_gradient, &cpu_picks, 0.002, &case);
        }
    }

    let fused = (WeightArithmetic::Fused, true);
    let (cpu_inputs, cpu_picks) = affine_back(&cpu, &params, &layout, &record, fused);
    let (input_gradient, pick_gradient) = affine_back(backend, &params, &layout, &record, fused);
    near(
        &input_gradient,
        &cpu_inputs,
        0.002,
        "listed affine input gradient",
    );
    near(
        &pick_gradient,
        &cpu_picks,
        0.002,
        "listed affine pick gradient",
    );
}

#[cfg(target_os = "macos")]
#[test]
fn affine_metal() {
    affine(&rheon_backend_metal::Backend::new().unwrap());
}

#[test]
#[ignore = "needs a CUDA device"]
fn affine_cuda() {
    affine(&rheon_backend_cuda::Backend::new().unwrap());
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "needs a Vulkan device"]
fn affine_vulkan() {
    affine(&rheon_backend_vulkan::Backend::new().unwrap());
}

/// A tiny normalized sum must give finite gradients, even for a zero seed.
fn fused_small_scores<B: ReadBack + FusedRouteScores + FixedRouteBack>(backend: &B) {
    let params = RouterParams {
        dtype: DType::F32,
        hidden: 2,
        experts: 2,
        top: 2,
        normalize: Normalize::Always,
        scale: 1.0,
        order: CombineOrder::Pick,
    };
    let weights = RouterWeights {
        matrix: upload(backend, DType::F32, &[1.0, 0.0, 0.0, 1.0]),
        bias: upload(backend, DType::F32, &[0.0; 2]),
    };
    let x = upload(backend, DType::F32, &[-50.0; 2]);
    let mut packed = backend.alloc_unset(&params.route(1)).unwrap();
    run(backend, |batch| {
        Fused::encode(backend, batch, &params, &weights, &x, None, &mut packed)
    })
    .unwrap();
    let route = Fused::land(backend, &params, &weights, &packed, None).unwrap();
    assert_eq!(route.rows[0].ids, [0, 1]);
    for (seed, expected) in [
        ([1., 0.], [0.018_226_2, -0.000_344_886]),
        ([0.; 2], [0.; 2]),
    ] {
        let dy = upload(backend, DType::F32, &seed);
        let mut dx = backend
            .alloc_unset(&TensorDesc::new(DType::F32, [2]))
            .unwrap();
        run(backend, |batch| {
            Fused::backward(
                backend,
                batch,
                &params,
                &weights,
                RouterBackward {
                    route: &route,
                    x: &x,
                    dy: &dy,
                    dx: &mut dx,
                    tape: None,
                },
            )
        })
        .unwrap();
        near(
            &read(backend, DType::F32, &dx),
            &expected,
            1e-7,
            "tiny fused router scores",
        );
    }
}

/// Negative logits can give valid tiny scores even where a reciprocal exponential overflows.
fn softplus_tiny_scores<B: ReadBack + RouteSteps + FixedRouteBack>(backend: &B) {
    let params = PartedParams {
        dtype: DType::F32,
        logits: DType::F32,
        hidden: 2,
        experts: 2,
        top: 2,
        order: CombineOrder::Pick,
        weigh: OfScoresParams {
            normalize: Normalize::Always,
            epsilon: 1e-20,
            scale: 1.0,
            to: None,
        },
    };
    let weights = PartedWeights {
        matrix: upload(backend, DType::F32, &[1.0, 0.0, 0.0, 1.0]),
        bias: None,
        pick: Vec::new(),
        eligible: Vec::new(),
    };
    let x = upload(backend, DType::F32, &[-90., -91.]);
    let mut logits = backend
        .alloc_unset(&<HostScores as Routes<B>>::route(&params, 1))
        .unwrap();
    run(backend, |batch| {
        HostScores::encode(backend, batch, &params, &weights, &x, None, &mut logits)
    })
    .unwrap();
    let plain = HostScores::land(backend, &params, &weights, &logits, None).unwrap();
    let (route, tape) =
        HostScores::land_training(backend, &params, &weights, &logits, None).unwrap();
    assert_eq!(plain, route);
    assert_eq!(route.rows[0].ids, [0, 1]);
    let dy = upload(backend, DType::F32, &[1., 0.]);
    let mut dx = backend
        .alloc_unset(&TensorDesc::new(DType::F32, [2]))
        .unwrap();
    run(backend, |batch| {
        HostScores::backward(
            backend,
            batch,
            &params,
            &weights,
            RouterBackward {
                route: &route,
                x: &x,
                dy: &dy,
                dx: &mut dx,
                tape: tape.as_ref(),
            },
        )
    })
    .unwrap();
    near(
        &read(backend, DType::F32, &dx),
        &[0.124_94, -0.079_28],
        1e-5,
        "tiny selected sqrt-softplus scores",
    );
}

/// Exercises fused, packed and host score families through their real forwards.
fn compare_routers<B>(backend: &B)
where
    B: ReadBack + FusedRouteScores + PackedRouteScores + FixedRouteBack + RouteSteps,
{
    let logits = [0.9, -0.5, 0.1];
    let seed = [0.7, -0.2];
    let identity = &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    let fused = RouterParams {
        dtype: DType::F32,
        hidden: 3,
        experts: 3,
        top: 2,
        order: CombineOrder::ExpertId,
        normalize: Normalize::Always,
        scale: 1.5,
    };
    let weights = RouterWeights {
        matrix: upload(backend, DType::F32, identity),
        // Choose logit 1 over logit 2 while weighing each pick by its unbiased score.
        bias: upload(backend, DType::F32, &[0.0, 0.3, 0.0]),
    };
    compare_router::<B, Fused>(backend, &fused, &weights, logits, seed, [0, 1]);

    let params = PartedParams {
        dtype: DType::F32,
        logits: DType::F32,
        hidden: 3,
        experts: 3,
        top: 2,
        order: CombineOrder::ExpertId,
        weigh: OfScoresParams {
            epsilon: 0.25,
            scale: 1.5,
            normalize: Normalize::Always,
            to: None,
        },
    };
    let weights = PartedWeights {
        matrix: upload(backend, DType::F32, identity),
        bias: None,
        pick: Vec::new(),
        eligible: Vec::new(),
    };
    let packed = compare_router::<B, Soft>(backend, &params, &weights, logits, seed, [0, 2]);
    let host = compare_router::<B, Parted<Softmax, Best, OfScores>>(
        backend,
        &params,
        &weights,
        logits,
        seed,
        [0, 2],
    );
    compare_router::<B, HostScores>(backend, &params, &weights, logits, seed, [0, 2]);
    let flushed =
        compare_router::<B, HostScores>(backend, &params, &weights, [-110.0; 3], seed, [0, 1]);
    assert_eq!(flushed, [0.0; 3]);
    assert!(
        packed[1].abs() > 0.005,
        "an unselected logit gets a gradient"
    );
    near(
        &packed,
        &host,
        2e-6,
        "full score softmax followed by normalization",
    );
}

/// Differentiates the landed weights with the hard choices unchanged by the perturbation.
fn compare_router<B: ReadBack, R: RoutesBack<B>>(
    backend: &B,
    params: &R::Params,
    weights: &R::Weights,
    values: [f32; 3],
    seed: [f32; 2],
    chosen: [u16; 2],
) -> Vec<f32> {
    let encode = |values: &[f32]| {
        let x = upload(backend, DType::F32, values);
        let mut packed = backend.alloc_unset(&R::route(params, 1)).unwrap();
        run(backend, |batch| {
            R::encode(backend, batch, params, weights, &x, None, &mut packed)
        })
        .unwrap();
        (x, packed)
    };
    let (x, packed) = encode(&values);
    let plain = R::land(backend, params, weights, &packed, None).unwrap();
    let (route, tape) = R::land_training(backend, params, weights, &packed, None).unwrap();
    assert_eq!(plain, route);
    assert_eq!(route.rows[0].ids, chosen);

    let dy = upload(backend, DType::F32, &seed);
    let mut dx = backend
        .alloc_unset(&TensorDesc::new(DType::F32, [3]))
        .unwrap();
    run(backend, |batch| {
        R::backward(
            backend,
            batch,
            params,
            weights,
            RouterBackward {
                route: &route,
                x: &x,
                dy: &dy,
                dx: &mut dx,
                tape: tape.as_ref(),
            },
        )
    })
    .unwrap();
    let actual = read(backend, DType::F32, &dx);

    let objective = |values: &[f32]| {
        let (_, packed) = encode(values);
        let route = R::land(backend, params, weights, &packed, None).unwrap();
        assert_eq!(route.rows[0].ids, chosen);
        route.rows[0]
            .weights
            .iter()
            .zip(seed)
            .map(|(&w, dy)| w * dy)
            .sum::<f32>()
    };
    let expected = std::array::from_fn::<_, 3, _>(|i| {
        let delta = 0.01;
        let mut values = values;
        values[i] += delta;
        let plus = objective(&values);
        values[i] -= 2. * delta;
        (plus - objective(&values)) / (2. * delta)
    });
    near(&actual, &expected, 3e-5, "fixed route input cotangent");
    actual
}

#[test]
fn sqrt_softplus_limit() {
    for (dtype, low) in [
        (DType::F16, -18.),
        (DType::BF16, -110.),
        (DType::F32, -110.),
    ] {
        let mut logits = [low, f32::NAN];
        let mut factors = Vec::new();
        SqrtSoftplus::score_back(dtype, &mut logits, &mut factors);
        assert_eq!(logits[0], 0.0);
        assert_eq!(factors[0], 0.0);
        assert!(logits[1].is_nan() && factors[1].is_nan());
    }
}

/// Copies short and whole-word rows bit for bit, repeating one row.
fn indexed_rows<B: ReadBack + CopyRows>(backend: &B) {
    let source = [0x7f, 0xff, 0xde, 0xad, 0x80, 0x00, 0x7e, 0xff];
    let desc = TensorDesc::new(DType::U8, [source.len()]);
    let x = backend
        .upload(&TensorView::new(desc, &source).unwrap())
        .unwrap();
    for (width, indices) in [(2, [3, 0, 3]), (4, [1, 0, 1])] {
        let mut out = backend
            .alloc_unset(&TensorDesc::new(DType::U8, [3 * width]))
            .unwrap();
        run(backend, |batch| {
            backend.copy_indexed(batch, width, &x, &indices, &mut out)
        })
        .unwrap();
        let expected: Vec<_> = indices
            .iter()
            .flat_map(|&at| source[at * width..][..width].iter().copied())
            .collect();
        assert_eq!(backend.read_back(&out).unwrap(), expected);
        std::assert_matches!(
            run(backend, |batch| backend.copy_indexed(
                batch,
                width,
                &x,
                &[4, 0, 0],
                &mut out
            )),
            Err(Error::Mismatch(_))
        );
    }
}
