//! The made-up Qwen4s on each device backend: near the CPU's, and the same bytes however their steps are cut, after a check kept in
//! part, with their tables' rows gathered by the host, and with routes finished on the device. Each test is written once, generic
//! over the backend, and declared on each that has what it asks for: Metal's, for now.

#![cfg(target_os = "macos")]

mod common;

use std::{
    assert_matches,
    collections::BTreeMap,
    fmt::Debug,
    fs,
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use common::{Source, config, fixture, source, tokens};
use rheon_arch_qwen4::{
    Config, Experts, FeedKind, Qwen4, Qwen4Ops, Qwen4Plain, catalog, load, load_dense, load_routed,
    load_with_rows, mlx_stacks,
};
use rheon_backend_cpu::Backend as Cpu;
use rheon_core::{
    Backend, Cut, DType, Dense, Drive, ExpertCatalog, ExpertKey, Layered, QuantFormat, ReadBack,
    TableRows, TensorDesc, TensorView,
    ir::{PlanCtx, Scored, StepShape},
};
use rheon_experts::{Resident, SourceReader, Stacked};
use rheon_experts_ssd::{DiskRows, Reading};
use rheon_layers::{
    base::Add,
    embed::{NGramIds, StreamGate},
    moe::{
        Best, Lists, MoeBlock, MoeRouted, OfScores, OfScoresParams, OnHost, PackedRoutes,
        PartedParams, PartedWeights, RouteSteps, Routes, RunsRouted, Softmax, Swiglu,
    },
    residual::{Plain, Residual},
    ssm::ShortConv,
};
use rheon_quant_mlx::{Affine, AffineLayout, AffineParams, AffineTensors, palette::Palette};
use rheon_testing::{
    host::HostRows,
    steps::{Meet, after_a_check, agree, read, read_paced},
    values::{around as values, bits, near_largest as near},
};
use rheon_weights_safetensors::{Safetensors, write};

/// What the models ask of a backend in `Q`, which the tests read from.
trait Runs<Q: QuantFormat>:
    Debug
    + Add
    + MoeBlock<Swiglu, Q>
    + NGramIds
    + Qwen4Ops<Q>
    + ReadBack
    + Residual<Plain>
    + RouteSteps
    + ShortConv
    + StreamGate
{
}

impl<B, Q: QuantFormat> Runs<Q> for B where
    B: Debug
        + Add
        + MoeBlock<Swiglu, Q>
        + NGramIds
        + Qwen4Ops<Q>
        + ReadBack
        + Residual<Plain>
        + RouteSteps
        + ShortConv
        + StreamGate
{
}

/// The route of a Qwen4 with experts finished on the device.
type Packed = rheon_layers::moe::Packed<Softmax, Best, OfScores>;

/// The scores of `tokens` read by a model, with its settings, in steps of `cuts` tokens.
macro_rules! read_by {
    ($backend:expr, $model:expr, $tokens:expr, $cuts:expr) => {
        read(|m| m.state().unwrap(), $backend, $model, ($tokens, $cuts))
    };
}

/// Every expert of `config`, held by a store.
fn store<B: Backend>(
    backend: &B,
    config: &Config,
    source: &Source,
) -> (Arc<ExpertCatalog<Experts<Dense>>>, Resident<B>) {
    let catalog = Arc::new(catalog(config, &Dense, source).unwrap());
    let reader = SourceReader::new(Arc::clone(&catalog), Arc::clone(source));
    let FeedKind::Experts { experts, .. } = config.feed else {
        panic!("experts")
    };
    let layers = config.layers.len() + usize::from(config.guessing);
    let keys = (0..layers).flat_map(|layer| {
        (0..experts).map(move |e| ExpertKey {
            layer: u16::try_from(layer).unwrap(),
            expert: u16::try_from(e).unwrap(),
        })
    });
    let store = Resident::load(backend, &reader, keys).unwrap();
    (catalog, store)
}

/// The model with experts, routed by `R` and run from a route on the device by what `routed` makes.
fn moe_routed<B, D, R>(
    backend: Arc<B>,
    config: &Config,
    source: &Source,
    routed: impl FnOnce(&B, &ExpertCatalog<Experts<Dense>>, &Resident<B>) -> rheon_core::Result<D>,
) -> Qwen4<B, Dense, Resident<B>, D, R>
where
    B: Runs<Dense>,
    R: Routes<B, Params = PartedParams<OfScoresParams>, Weights = PartedWeights<B, Vec<f32>>>,
    D: RunsRouted<B, Experts<Dense>, R>,
{
    let held = store(&*backend, config, source);
    load_routed(backend, config, &Dense, source, held, routed).unwrap()
}

/// The model with experts, every expert resident, routed on the host.
fn moe<B: Runs<Dense>>(
    backend: Arc<B>,
    config: &Config,
    source: &Source,
) -> Qwen4<B, Dense, Resident<B>> {
    let (catalog, store) = store(&*backend, config, source);
    load(backend, config, &Dense, source, catalog, store).unwrap()
}

/// The model with experts, its tables' rows gathered by the host as `H`.
type WithRows<B, H> = Qwen4<B, Dense, Resident<B>, OnHost, rheon_arch_qwen35::Route, H>;

/// The same model, its tables' rows gathered by the host from what `open` makes of each layer's table names.
fn moe_with_rows<B: Runs<Dense>, H: TableRows>(
    backend: Arc<B>,
    config: &Config,
    source: &Source,
    open: impl Fn(&[String]) -> rheon_core::Result<H>,
) -> WithRows<B, H> {
    let held = store(&*backend, config, source);
    let routed = |_: &B, _: &ExpertCatalog<Experts<Dense>>, _: &Resident<B>| Ok(OnHost);
    load_with_rows(backend, config, &Dense, source, held, routed, Some(&open)).unwrap()
}

/// The bits of the scores of `tokens`, read in steps of `cuts` tokens by the model with experts whose tables' rows the host gathers
/// from what `open` makes.
fn rows_read<B: Runs<Dense>, H: TableRows>(
    backend: &Arc<B>,
    config: &Config,
    source: &Source,
    open: impl Fn(&[String]) -> rheon_core::Result<H>,
    (tokens, cuts): (&[u32], &[usize]),
) -> Vec<u32> {
    let model = moe_with_rows(Arc::clone(backend), config, source, open);
    bits(&read_by!(
        &**backend,
        (&model, model.config()),
        tokens,
        cuts
    ))
}

/// The dense model.
fn dense<B: Qwen4Ops<Dense>>(
    backend: Arc<B>,
    config: &Config,
    source: &Source,
) -> Qwen4Plain<B, Dense> {
    load_dense(backend, config, &Dense, source).unwrap()
}

/// The scores of each model, `moe` or `dense`, of its fixture's tokens read in steps of each of `cuts`, by one model on `backend`.
fn read_kind<B: Runs<Dense>>(
    backend: &Arc<B>,
    kind: &str,
    config: &Config,
    cuts: &[&[usize]],
) -> Vec<Vec<f32>> {
    let source = source(kind);
    let tokens = tokens(&source);
    if kind == "moe" {
        let model = moe(Arc::clone(backend), config, &source);
        let read = |cuts| read_by!(&**backend, (&model, config), &tokens, cuts);
        cuts.iter().map(|cuts| read(cuts)).collect()
    } else {
        let model = dense(Arc::clone(backend), config, &source);
        let read = |cuts| read_by!(&**backend, (&model, config), &tokens, cuts);
        cuts.iter().map(|cuts| read(cuts)).collect()
    }
}

fn the_models_are_near_the_cpus<B: Runs<Dense> + Clone>(backend: &B) {
    let (cpu, device) = (Arc::new(Cpu::new()), Arc::new(backend.clone()));
    for kind in ["moe", "dense"] {
        let config = config(kind);
        let n = tokens(&source(kind)).len();
        let cuts = [n - 2, 1, 1];
        let [want] = read_kind(&cpu, kind, &config, &[&cuts]).try_into().unwrap();
        let [got] = read_kind(&device, kind, &config, &[&cuts])
            .try_into()
            .unwrap();
        agree(&format!("qwen4 {kind}"), &got, &want, config.vocab);
    }
}

fn the_models_are_the_same_however_their_steps_are_cut<B: Runs<Dense> + Clone>(backend: &B) {
    let device = Arc::new(backend.clone());
    for kind in ["moe", "dense"] {
        let config = config(kind);
        let n = tokens(&source(kind)).len();
        let mut pieces = vec![5, 6];
        pieces.resize(pieces.len() + n - 11, 1);
        let read = read_kind(&device, kind, &config, &[&[n], &pieces]);
        let [whole, cut] = read.try_into().unwrap();
        assert_eq!(bits(&whole), bits(&cut), "{kind}: pieces");
    }
}

fn guesses_are_near_the_cpus_and_the_same_however_cut<B: Runs<Dense> + Clone>(backend: &B) {
    let mut config = config("moe");
    config.guessing = true;
    let source = source("moe");
    let tokens = tokens(&source);
    let (cpu, device) = (Arc::new(Cpu::new()), Arc::new(backend.clone()));
    let n = tokens.len();
    // The last token is the one decided after the last step.
    let cuts = [n - 4, 1, 1, 1];
    let on_cpu = moe(Arc::clone(&cpu), &config, &source);
    let want = read_by!(&*cpu, (&on_cpu, &config), &tokens, &cuts);
    let model = moe(Arc::clone(&device), &config, &source);
    let got = read_by!(backend, (&model, &config), &tokens, &cuts);
    agree("qwen4 guessing", &got, &want, config.vocab);
    let mut pieces = vec![5, 6];
    pieces.resize(pieces.len() + n - 12, 1);
    let whole = read_by!(backend, (&model, &config), &tokens, &cuts);
    let other = read_by!(backend, (&model, &config), &tokens, &pieces);
    // Each step's last guess, and the decoded rows', are the same: the prompt's rows score as the pieces' do.
    let tail = |all: &[f32]| bits(&all[all.len() - 6 * config.vocab..]);
    assert_eq!(tail(&whole), tail(&other), "the last steps");
}

fn a_check_kept_in_part_then_a_fork_go_on_as_never_checked<B: Runs<Dense> + Clone>(backend: &B) {
    let device = Arc::new(backend.clone());
    for kind in ["moe", "guessing", "dense"] {
        let file = if kind == "dense" { "dense" } else { "moe" };
        let source = source(file);
        let mut config = config(file);
        config.guessing = kind == "guessing";
        let words = tokens(&source);
        let checked = (&words[..], (9, 3));
        if kind == "dense" {
            let model = dense(Arc::clone(&device), &config, &source);
            after_a_check(
                |m| m.state().unwrap(),
                backend,
                (&model, &config),
                checked.0,
                checked.1,
            );
        } else {
            let model = moe(Arc::clone(&device), &config, &source);
            after_a_check(
                |m| m.state().unwrap(),
                backend,
                (&model, &config),
                checked.0,
                checked.1,
            );
        }
    }
}

/// The moe fixture's folder of its own, whose tables a model reads from disk.
struct OnDisk(PathBuf);

impl OnDisk {
    /// A folder of its own, with a copy of the fixture.
    fn new() -> Self {
        static MADE: AtomicUsize = AtomicUsize::new(0);
        let made = MADE.fetch_add(1, Ordering::Relaxed);
        let name = format!("rheon-qwen4-tables-{}-{made}", std::process::id());
        let dir = std::env::temp_dir().join(name);
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::copy(fixture("moe.safetensors"), dir.join("moe.safetensors")).unwrap();
        Self(dir)
    }
}

impl Drop for OnDisk {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn rows_the_host_gathers_give_the_bytes_of_tables_in_memory<B: Runs<Dense> + Clone>(backend: &B) {
    let disk = OnDisk::new();
    let source = source("moe");
    let tokens = tokens(&source);
    let n = tokens.len();
    let mut pieces = vec![5, 6];
    pieces.resize(pieces.len() + n - 12, 1);
    // A small cache, so that rows are read as well as found.
    let reading = Reading {
        window: 4096,
        threads: 4,
        budget: 8 * 1024,
    };
    let from_disk = |names: &[String]| DiskRows::open(&disk.0, names, reading);
    let made_up = |names: &[String]| HostRows::of(&*source, names);
    let cpu = Arc::new(Cpu::new());
    let device = Arc::new(backend.clone());
    for guessing in [false, true] {
        let mut config = config("moe");
        config.guessing = guessing;
        for cuts in [&[n - 1][..], &pieces] {
            let name = format!("guessing {guessing}, {} steps", cuts.len());
            let read_in = (&tokens[..], cuts);
            let memory = moe(Arc::clone(&cpu), &config, &source);
            let want = bits(&read_by!(&*cpu, (&memory, &config), &tokens, cuts));
            let got = rows_read(&cpu, &config, &source, from_disk, read_in);
            assert_eq!(got, want, "CPU, from disk, {name}");
            let got = rows_read(&cpu, &config, &source, made_up, read_in);
            assert_eq!(got, want, "CPU, made up, {name}");
            let memory = moe(Arc::clone(&device), &config, &source);
            let want = bits(&read_by!(backend, (&memory, &config), &tokens, cuts));
            let got = rows_read(&device, &config, &source, from_disk, read_in);
            assert_eq!(got, want, "device, from disk, {name}");
            let got = rows_read(&device, &config, &source, made_up, read_in);
            assert_eq!(got, want, "device, made up, {name}");
        }
        // A check kept in part, then a fork, as if never checked.
        let model = moe_with_rows(Arc::clone(&device), &config, &source, from_disk);
        let at_hand = (&model, model.config());
        after_a_check(|m| m.state().unwrap(), backend, at_hand, &tokens, (9, 3));
    }
}

fn steps_encoded_at_once_on_one_model_read_their_own_rows<B: Runs<Dense> + Clone>(backend: &B) {
    let disk = OnDisk::new();
    let source = source("moe");
    let tokens = tokens(&source);
    let reading = Reading {
        window: 4096,
        threads: 4,
        budget: 0,
    };
    let model = moe_with_rows(
        Arc::new(backend.clone()),
        &config("moe"),
        &source,
        |names: &[String]| DiskRows::open(&disk.0, names, reading),
    );
    let config = model.config();
    // Two prompts of other tokens, each read token by token, alone and then at once on two threads, which meet before each binding of
    // rows: both steps' gathers are under way then, so one that read the other's rows would differ.
    let other: Vec<u32> = tokens.iter().rev().copied().collect();
    let cuts = vec![1; tokens.len() - 1];
    let start = |m: &WithRows<B, DiskRows>| m.state().unwrap();
    let paced = |words: &[u32], before_rows: &dyn Fn()| {
        read_paced(
            start,
            backend,
            (&model, config),
            (words, &cuts[..]),
            &before_rows,
        )
    };
    let (a, b) = (paced(&tokens, &|| {}), paced(&other, &|| {}));
    let meet = Meet::default();
    let (got_a, got_b) = std::thread::scope(|scope| {
        let a = scope.spawn(|| paced(&tokens, &|| meet.meet()));
        let b = scope.spawn(|| paced(&other, &|| meet.meet()));
        (a.join().unwrap(), b.join().unwrap())
    });
    assert!(meet.met() > 0, "no rows bound");
    assert_eq!(bits(&got_a), bits(&a));
    assert_eq!(bits(&got_b), bits(&b));
}

fn routes_finished_on_the_device_give_the_same_bytes_landed_or_not<B>(backend: &B)
where
    B: Runs<Dense> + PackedRoutes<Softmax, OfScores> + Clone,
{
    let (config, source) = (config("moe"), source("moe"));
    let tokens = tokens(&source);
    let n = tokens.len();
    let (cpu, device) = (Arc::new(Cpu::new()), Arc::new(backend.clone()));
    // The CPU finishes as the host lands: `Parted`'s bytes.
    let on_cpu = moe(Arc::clone(&cpu), &config, &source);
    let parted = read_by!(&*cpu, (&on_cpu, &config), &tokens, &[n - 1]);
    let packed =
        moe_routed::<_, _, Packed>(Arc::clone(&cpu), &config, &source, |_, _, _| Ok(OnHost));
    let got = read_by!(&*cpu, (&packed, &config), &tokens, &[n - 1]);
    assert_eq!(bits(&got), bits(&parted), "the CPU's packed route");
    // On the device, every layer landing: near the CPU's.
    let landed = moe_routed::<_, _, Packed>(device, &config, &source, |_, _, _| Ok(OnHost));
    let want = read_by!(backend, (&landed, &config), &tokens, &[n - 1]);
    near("packed on the device", &want, &parted, 1.0 / 16.0);
}

/// The made-up Qwen4's tensors with quantized experts over the fixture's.
type Quantized = Layered<Stacked<Safetensors<Vec<u8>>>, Source>;

/// The made-up Qwen4 with experts of 32 inside, 4 bits in groups of 32 as MLX stacks them, over the fixture's other tensors; and the
/// format that says so.
fn quantized_qwen4() -> (Config, Arc<Quantized>, Affine) {
    let mut config = config("moe");
    let FeedKind::Experts {
        experts,
        ref mut inner,
        ..
    } = config.feed
    else {
        panic!("experts")
    };
    *inner = 32;
    let params = AffineParams::new(4, 32).unwrap();
    let mut tensors: Vec<(String, TensorDesc, Vec<u8>)> = Vec::new();
    let mut overrides = BTreeMap::new();
    for layer in 0..config.layers.len() {
        let matrices = [
            ("gate_proj", [32, config.hidden]),
            ("up_proj", [32, config.hidden]),
            ("down_proj", [config.hidden, 32]),
        ];
        for (at, (matrix, [rows, cols])) in matrices.into_iter().enumerate() {
            let (mut words, mut scales, mut biases) = (Vec::new(), Vec::new(), Vec::new());
            for e in 0..experts {
                let q = params
                    .quantize(&values(rows * cols, layer * 31 + e * 7 + at, 0.3), cols)
                    .unwrap();
                words.extend(q.weight.iter().flat_map(|w| w.to_le_bytes()));
                scales.extend(q.scales.iter().flat_map(|v| v.to_le_bytes()));
                biases.extend(q.biases.iter().flat_map(|v| v.to_le_bytes()));
            }
            let name = format!("model.layers.{layer}.mlp.switch_mlp.{matrix}");
            let groups = [experts, rows, cols / 32];
            tensors.push((
                format!("{name}.weight"),
                TensorDesc::new(DType::U32, [experts, rows, cols / 8]),
                words,
            ));
            tensors.push((
                format!("{name}.scales"),
                TensorDesc::new(DType::BF16, groups),
                scales,
            ));
            tensors.push((
                format!("{name}.biases"),
                TensorDesc::new(DType::BF16, groups),
                biases,
            ));
            overrides.insert(name, Some(params));
        }
    }
    let views = tensors
        .iter()
        .map(|(name, desc, bytes)| (name.as_str(), TensorView::new(desc.clone(), bytes).unwrap()));
    let file = Safetensors::parse(write(views, &BTreeMap::new()).unwrap()).unwrap();
    let stacked = Stacked {
        source: file,
        stacks: mlx_stacks(),
    };
    let format = Affine {
        default: None,
        overrides,
    };
    (config, Arc::new(Layered(stacked, source("moe"))), format)
}

/// How many times a decoding step of `model` waits for the host.
fn landings<B: Backend, A: Drive<B>>(backend: &B, model: &A, config: &A::Config) -> usize {
    let shape = StepShape::Decode { sequences: 1 };
    let plan = A::plan(
        config,
        shape,
        &mut PlanCtx::new(backend).scoring(Scored::Last),
    )
    .unwrap();
    let (cuts, _) = model.cuts(&plan);
    cuts.iter()
        .filter(|cut| matches!(cut, Cut::Land(_)))
        .count()
}

/// The made-up quantized Qwen4's experts migrated to a copy of each expert's own tensors, their scales and biases palettes, over the
/// fixture's other tensors: read with the checkpoint's format, whose overrides name the stacks.
fn paletted_qwen4(config: &Config, source: &Quantized, format: &Affine) -> Arc<Quantized> {
    let FeedKind::Experts { experts, .. } = config.feed else {
        panic!("experts")
    };
    let mut tensors: Vec<(String, TensorDesc, Vec<u8>)> = Vec::new();
    for layer in 0..config.layers.len() {
        for e in 0..experts {
            for matrix in ["gate_proj", "up_proj", "down_proj"] {
                let name = format!("model.layers.{layer}.mlp.experts.{e}.{matrix}");
                let AffineTensors::Quantized {
                    weight,
                    scales,
                    biases,
                    ..
                } = QuantFormat::matrix(format, source, &name, None).unwrap()
                else {
                    panic!("{name}")
                };
                let p = Palette::new(&scales, &biases, weight.bytes().len()).unwrap();
                let parts = [
                    ("weight", weight.desc().clone(), weight.bytes().to_vec()),
                    (
                        "palette",
                        Palette::palette_desc(scales.desc().dtype, p.width),
                        p.palette,
                    ),
                    (
                        "indices",
                        TensorDesc::new(DType::U8, [p.indices.len()]),
                        p.indices,
                    ),
                ];
                for (part, desc, bytes) in parts {
                    tensors.push((format!("{name}.{part}"), desc, bytes));
                }
            }
        }
    }
    let views = tensors
        .iter()
        .map(|(name, desc, bytes)| (name.as_str(), TensorView::new(desc.clone(), bytes).unwrap()));
    let file = Safetensors::parse(write(views, &BTreeMap::new()).unwrap()).unwrap();
    let stacked = Stacked {
        source: file,
        stacks: mlx_stacks(),
    };
    Arc::new(Layered(stacked, source.1.clone()))
}

/// The made-up quantized Qwen4's scores on `backend` in steps of `cuts`, its experts read from `source` with `format`, all held, routed by
/// what `routed` makes: as the bits of each.
macro_rules! quantized_logits {
    ($backend:expr, ($config:expr, $format:expr), $source:expr, $routed:expr, $cuts:expr) => {{
        let (backend, source) = ($backend, $source);
        let catalog = Arc::new(catalog($config, $format, &**source).unwrap());
        let reader = SourceReader::new(Arc::clone(&catalog), Arc::clone(source));
        let keys = catalog.layers().flat_map(|(layer, experts)| {
            (0..experts.count()).map(move |e| ExpertKey {
                layer,
                expert: u16::try_from(e).unwrap(),
            })
        });
        let store = Resident::load(&**backend, &reader, keys).unwrap();
        let model = load_routed::<_, Affine, _, _, Packed>(
            Arc::clone(backend),
            $config,
            $format,
            &**source,
            (catalog, store),
            $routed,
        )
        .unwrap();
        let tokens = tokens(&source.1);
        bits(&read_by!(&**backend, (&model, $config), &tokens, $cuts))
    }};
}

/// What a backend that finds quantized experts on the device asks for besides.
trait Finds: Runs<Affine> + MoeRouted<Swiglu, Affine> + PackedRoutes<Softmax, OfScores> {}

impl<B> Finds for B where
    B: Runs<Affine> + MoeRouted<Swiglu, Affine> + PackedRoutes<Softmax, OfScores>
{
}

fn layers_whose_quantized_experts_all_stay_route_on_the_device_with_the_bytes_of_landing<
    B: Finds + Clone,
>(
    backend: &B,
) {
    let (config, source, format) = quantized_qwen4();
    let device = Arc::new(backend.clone());
    let tokens = tokens(&source.1);
    let n = tokens.len();
    let held = || {
        let catalog = Arc::new(catalog(&config, &format, &*source).unwrap());
        let reader = SourceReader::new(Arc::clone(&catalog), Arc::clone(&source));
        let keys = catalog.layers().flat_map(|(layer, experts)| {
            (0..experts.count()).map(move |e| ExpertKey {
                layer,
                expert: u16::try_from(e).unwrap(),
            })
        });
        let store = Resident::load(backend, &reader, keys).unwrap();
        (catalog, store)
    };
    let landed = load_routed::<_, Affine, _, _, Packed>(
        Arc::clone(&device),
        &config,
        &format,
        &*source,
        held(),
        |_, _, _| Ok(OnHost),
    )
    .unwrap();
    let on_device = load_routed::<_, Affine, _, _, Packed>(
        Arc::clone(&device),
        &config,
        &format,
        &*source,
        held(),
        Lists::new,
    )
    .unwrap();
    // Every layer's route lands, or none does.
    assert_eq!(landings(backend, &landed, &config), config.layers.len());
    assert_eq!(landings(backend, &on_device, &config), 0);
    let mut pieces = vec![5, 6];
    pieces.resize(pieces.len() + n - 12, 1);
    for cuts in [vec![n - 1], pieces] {
        let want = read_by!(backend, (&landed, &config), &tokens, &cuts);
        let got = read_by!(backend, (&on_device, &config), &tokens, &cuts);
        assert_eq!(bits(&got), bits(&want), "cuts {cuts:?}");
    }
}

/// The made-up quantized Qwen4 read from a paletted copy of its experts gives the plain experts' bytes, on the CPU and on the device,
/// each against itself: on the device, with routes landed and on the device, read whole and in pieces.
fn a_paletted_copy_gives_the_plain_bytes<B: Finds + Clone>(backend: &B) {
    let (config, source, format) = quantized_qwen4();
    let paletted = paletted_qwen4(&config, &source, &format);
    let catalog = catalog(&config, &format, &*paletted).unwrap();
    let layout = catalog
        .layout(ExpertKey {
            layer: 0,
            expert: 1,
        })
        .unwrap();
    for matrix in layout.matrices() {
        assert_matches!(matrix.layout, AffineLayout::Paletted { .. });
    }
    let n = tokens(&source.1).len();
    let mut pieces = vec![5, 6];
    pieces.resize(pieces.len() + n - 12, 1);
    let cpu = Arc::new(Cpu::new());
    let [want, got] = [&source, &paletted].map(|source| {
        quantized_logits!(
            &cpu,
            (&config, &format),
            source,
            |_, _, _| Ok(OnHost),
            &[n - 1]
        )
    });
    assert!(got == want, "on the CPU");
    let device = Arc::new(backend.clone());
    for cuts in [vec![n - 1], pieces] {
        let [want, got] = [&source, &paletted].map(|source| {
            quantized_logits!(
                &device,
                (&config, &format),
                source,
                |_, _, _| Ok(OnHost),
                &cuts
            )
        });
        assert!(got == want, "landed, cuts {cuts:?}");
        let [want, got] = [&source, &paletted].map(|source| {
            quantized_logits!(&device, (&config, &format), source, Lists::new, &cuts)
        });
        assert!(got == want, "on the device, cuts {cuts:?}");
    }
}

mod metal {
    use std::sync::Arc;

    use rheon_backend_cpu::Backend as Cpu;
    use rheon_backend_metal::Backend;

    use super::{common::tokens, config, read_kind, source};

    /// The backend the tests run on.
    fn metal() -> Backend {
        Backend::new().unwrap()
    }

    rheon_testing::tests_on! {
        [] metal(), [super]:
        the_models_are_near_the_cpus,
        the_models_are_the_same_however_their_steps_are_cut,
        guesses_are_near_the_cpus_and_the_same_however_cut,
        a_check_kept_in_part_then_a_fork_go_on_as_never_checked,
        rows_the_host_gathers_give_the_bytes_of_tables_in_memory,
        steps_encoded_at_once_on_one_model_read_their_own_rows,
        routes_finished_on_the_device_give_the_same_bytes_landed_or_not,
        layers_whose_quantized_experts_all_stay_route_on_the_device_with_the_bytes_of_landing,
        a_paletted_copy_gives_the_plain_bytes,
    }

    /// Each model's scores on Metal and the CPU, a prompt then decoded tokens, as recorded.
    #[test]
    fn logits_are_those_recorded() {
        let bytes =
            |values: Vec<f32>| -> Vec<u8> { values.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let (cpu, gpu) = (Arc::new(Cpu::new()), Arc::new(metal()));
        for kind in ["moe", "dense"] {
            let config = config(kind);
            let n = tokens(&source(kind)).len();
            let cuts = [n - 2, 1, 1];
            let [on_cpu] = read_kind(&cpu, kind, &config, &[&cuts]).try_into().unwrap();
            let [on_metal] = read_kind(&gpu, kind, &config, &[&cuts]).try_into().unwrap();
            rheon_testing::recorded!().check(&format!("qwen4_{kind}_cpu"), &bytes(on_cpu));
            rheon_testing::recorded!().check_gpu(
                &rheon_backend_metal::architecture().unwrap(),
                &format!("qwen4_{kind}_metal"),
                &bytes(on_metal),
            );
        }
    }
}

// Not on CUDA: its backend lacks, of the layers of either model, `PoolKeys`, `RectifiedScores`, `ExpandBlocks` and
// `Residual<GatedStreams>`; and of the one with experts besides, `ShortConv`, `StreamGate`, `MoeRouted<Swiglu, Affine>` and
// `PackedRoutes<Softmax, OfScores>`.
