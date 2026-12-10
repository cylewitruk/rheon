//! Made-up Qwen3.5 and Qwen4 models near the CPU's; and on Metal, the same bytes however their steps are cut.

#![cfg(target_os = "macos")]

use std::{
    fs,
    path::PathBuf,
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use rheon_arch_qwen4::{FeedKind, Qwen4, Qwen4Plain};
use rheon_arch_qwen35::{Qwen35, stacks};
use rheon_backend_cpu::Backend as Cpu;
use rheon_core::{
    Backend as BackendTrait, Completion as _, Cut, DType, Dense, Draft, Drive, ExpertCatalog,
    ExpertKey, Layered, QuantFormat, Sequence, Step, TableRows, TensorDesc, TensorView,
    ir::{Bindings, Block, Bound, PlanCtx, Scored, StepPlan, StepShape},
    lower::Arch,
};
use rheon_experts::{Resident, SourceReader, Stacked};
use rheon_experts_ssd::{DiskRows, Reading};
use rheon_layers_moe::{Lists, OnHost};
use rheon_quant_mlx::{Affine, AffineParams, AffineTensors, palette::Palette};
use rheon_weights_safetensors::Safetensors;
use std::collections::BTreeMap;

use both::{Read, metal, values};
use host::HostRows;
use rows::{floats, gpu::near};

mod both;
#[path = "../../rheon-decoder/tests/host/mod.rs"]
mod host;
mod recorded;
mod rows;

type Source = Arc<Safetensors<Vec<u8>>>;

fn fixture(krate: &str, name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join(krate)
        .join("tests/fixtures")
        .join(name)
}

fn source(krate: &str, name: &str) -> Source {
    Arc::new(Safetensors::read(&fixture(krate, &format!("{name}.safetensors"))).unwrap())
}

fn document(krate: &str, name: &str) -> serde_json::Value {
    serde_json::from_str(&fs::read_to_string(fixture(krate, &format!("{name}.json"))).unwrap())
        .unwrap()
}

fn tokens(source: &Source) -> Vec<u32> {
    let tokens = rheon_core::TensorSource::require(&**source, "tokens").unwrap();
    tokens
        .bytes()
        .as_chunks()
        .0
        .iter()
        .map(|&t| u32::from_le_bytes(t))
        .collect()
}

fn words<B: BackendTrait>(backend: &B, values: &[u32]) -> B::Buffer {
    let bytes: Vec<u8> = values.iter().flat_map(|t| t.to_le_bytes()).collect();
    backend
        .upload(&TensorView::new(TensorDesc::new(DType::U32, [values.len()]), &bytes).unwrap())
        .unwrap()
}

/// The scores of every row of `tokens`, read as one step of `sequence`, cut after each router, and kept; then those of its guess, if the
/// model guesses, from the tokens known after the rows, or decided with `next` after them.
fn step<B: Read, A: Drive<B>>(
    backend: &Arc<B>,
    (model, config): (&A, &A::Config),
    sequence: &mut Sequence<A::State, B>,
    tokens: &[u32],
    next: Option<u32>,
) -> Vec<f32> {
    step_paced(
        backend,
        (model, config),
        sequence,
        tokens,
        (next, None),
        &|| {},
    )
}

/// As [`step`], or, given how many rows it keeps, a check of the tokens after the first, whose rows are staged checked.
fn step_as<B: Read, A: Drive<B>>(
    backend: &Arc<B>,
    (model, config): (&A, &A::Config),
    sequence: &mut Sequence<A::State, B>,
    tokens: &[u32],
    next: Option<u32>,
    kept: Option<usize>,
) -> Vec<f32> {
    step_paced(
        backend,
        (model, config),
        sequence,
        tokens,
        (next, kept),
        &|| {},
    )
}

/// As [`step_as`], calling `before_rows` before each landing that binds a part's gathered rows.
fn step_paced<B: Read, A: Drive<B>>(
    backend: &Arc<B>,
    (model, config): (&A, &A::Config),
    sequence: &mut Sequence<A::State, B>,
    tokens: &[u32],
    (next, kept): (Option<u32>, Option<usize>),
    before_rows: &impl Fn(),
) -> Vec<f32> {
    let shape = match (kept, tokens.len()) {
        (Some(_), n) => StepShape::Verify { draft: n - 1 },
        (None, 1) => StepShape::Decode { sequences: 1 },
        (None, n) => StepShape::Prefill { tokens: n },
    };
    let plan = A::plan(
        config,
        shape,
        &mut PlanCtx::new(&**backend).scoring(Scored::Every),
    )
    .unwrap();
    let (cuts, lands) = model.cuts(&plan);
    let queue = backend.new_queue().unwrap();
    let mut step = Step::new(&queue);
    if kept.is_some() {
        step.stage_checked(sequence, tokens.len()).unwrap();
    } else {
        step.stage(sequence, tokens.len()).unwrap();
    }
    let mut values = Bindings::new(&plan);
    values
        .bind(plan.inputs()[0], Bound::Buffer(words(&**backend, tokens)))
        .unwrap();
    let after = model.draft(&plan, false).map(|draft| match draft {
        Draft::Known { after } => (after, model.known_after(sequence.state(), tokens)),
        Draft::Decided { after, .. } => {
            let next = next.expect("the token after the rows");
            let decided =
                model.decided_after(sequence.state(), tokens, kept.unwrap_or(tokens.len()), next);
            (after, decided)
        }
    });
    if let Some((at, after)) = after {
        let after = words(&**backend, &after.unwrap());
        values.bind(at, Bound::Buffer(after)).unwrap();
    }
    let mut lands = lands.iter().zip(rows_landings(&plan, &cuts));
    step.encode_segmented(
        &queue,
        &plan,
        &Arch(model),
        &mut values,
        &[&*sequence],
        &cuts,
        |at, values| {
            let (landing, rows) = lands.next().unwrap();
            if rows {
                before_rows();
            }
            model.land(at, landing, values)
        },
    )
    .unwrap();
    let done = step.submit(&queue).unwrap();
    done.done().wait_host().unwrap();
    let commits = done
        .finish(&mut [sequence], &[kept.unwrap_or(tokens.len())])
        .unwrap();
    assert_eq!(commits, [rheon_core::Commit::Truncated]);
    let (t, _) = model.scores();
    let heads = plan.stages().iter().filter(|s| s.block == Block::Head);
    heads
        .flat_map(|head| floats(t, &B::read(values.buffer(head.outputs[0]).unwrap())))
        .collect()
}

/// Whether each landing of `cuts` binds a part's gathered rows: the last landing at a stage that reads them, after any that read ids
/// or routes there.
fn rows_landings<B: BackendTrait>(plan: &StepPlan<B>, cuts: &[Cut]) -> Vec<bool> {
    let lands: Vec<usize> = (cuts.iter())
        .filter_map(|cut| match cut {
            Cut::Land(at) => Some(*at),
            Cut::Submit(_) => None,
        })
        .collect();
    let reads_rows = |at: usize| {
        (plan.stages().get(at)).is_some_and(|stage| matches!(stage.block, Block::TokenRows { .. }))
    };
    (lands.iter().enumerate())
        .map(|(i, &at)| reads_rows(at) && lands.get(i + 1) != Some(&at))
        .collect()
}

/// The logits of `tokens` read in steps of `cuts` tokens, from a state that `start` makes.
fn read<B: Read, A: Drive<B>>(
    start: impl Fn(&A) -> A::State,
    backend: &Arc<B>,
    model: &A,
    config: &A::Config,
    tokens: &[u32],
    cuts: &[usize],
) -> Vec<f32> {
    read_paced(start, backend, (model, config), (tokens, cuts), &|| {})
}

/// As [`read`], calling `before_rows` before each landing that binds a part's gathered rows.
fn read_paced<B: Read, A: Drive<B>>(
    start: impl Fn(&A) -> A::State,
    backend: &Arc<B>,
    (model, config): (&A, &A::Config),
    (tokens, cuts): (&[u32], &[usize]),
    before_rows: &impl Fn(),
) -> Vec<f32> {
    let mut sequence = Sequence::new(start(model));
    let mut all = Vec::new();
    let mut at = 0;
    for &cut in cuts {
        let next = tokens.get(at + cut).copied();
        let piece = &tokens[at..at + cut];
        let model = (model, config);
        all.extend(step_paced(
            backend,
            model,
            &mut sequence,
            piece,
            (next, None),
            before_rows,
        ));
        at += cut;
    }
    all
}

/// Where two steps meet, each before it binds a part's gathered rows, so that both have started their gathers before either takes
/// one. A step that waits a minute for the other fails.
#[derive(Default)]
struct Meet(Mutex<usize>, Condvar);

impl Meet {
    fn meet(&self) {
        let mut arrived = self.0.lock().unwrap();
        *arrived += 1;
        let round = arrived.div_ceil(2);
        self.1.notify_all();
        let (_arrived, waited) = (self.1)
            .wait_timeout_while(arrived, Duration::from_mins(1), |n| *n < 2 * round)
            .unwrap();
        assert!(!waited.timed_out(), "the other step never came to its rows");
    }

    /// How many times steps have come to it.
    fn met(&self) -> usize {
        *self.0.lock().unwrap()
    }
}

/// Picks of each row, `vocab` wide, that are clear: where the best is more than `margin` above the next.
fn clear_picks(scores: &[f32], vocab: usize, margin: f32) -> Vec<Option<usize>> {
    scores
        .chunks_exact(vocab)
        .map(|row| {
            let mut order: Vec<usize> = (0..vocab).collect();
            order.sort_by(|a, b| row[*b].total_cmp(&row[*a]));
            (row[order[0]] - row[order[1]] > margin).then_some(order[0])
        })
        .collect()
}

/// Metal's logits near the CPU's, with the same picks where they are clear.
fn agree(name: &str, got: &[f32], want: &[f32], vocab: usize) {
    let part = 1.0 / 16.0;
    near(name, got, want, part);
    let most = want.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
    let margin = 2.0 * part * most;
    let [g, w] = [got, want].map(|s| clear_picks(s, vocab, margin));
    for (r, (g, w)) in g.iter().zip(&w).enumerate() {
        if let (Some(g), Some(w)) = (g, w) {
            assert_eq!(g, w, "{name}, row {r}");
        }
    }
}

mod qwen35 {
    use super::*;
    use rheon_arch_qwen35::{Config, catalog, load};

    pub type Model<B> = Qwen35<B, Dense, Resident<B>>;

    pub fn config() -> Config {
        serde_json::from_value(document("rheon-arch-qwen35", "made_up")).unwrap()
    }

    pub fn source() -> Arc<Stacked<Source>> {
        Arc::new(Stacked {
            source: super::source("rheon-arch-qwen35", "made_up"),
            stacks: stacks(),
        })
    }

    pub fn model<B>(backend: Arc<B>, config: Config, source: &Arc<Stacked<Source>>) -> Model<B>
    where
        B: rheon_layers_ssm::GatedDelta<Dense>
            + rheon_layers_attn::Attend<rheon_layers_attn::sources::All>
            + rheon_layers_attn::Rotate
            + rheon_layers_base::BiasedLinear<Dense>
            + rheon_layers_base::CopyRows
            + rheon_layers_base::Elementwise
            + rheon_layers_base::RmsNormOnce
            + rheon_layers_base::Embedding<Dense>
            + rheon_layers_ffn::FeedForward<Dense>
            + rheon_layers_moe::RouteSteps
            + rheon_layers_moe::MoeBlock<rheon_layers_moe::Swiglu, Dense>
            + rheon_layers_base::Add,
        Resident<B>: rheon_core::ExpertStore<B>,
    {
        let catalog = Arc::new(catalog(&config, &Dense, source).unwrap());
        let reader = SourceReader::new(Arc::clone(&catalog), Arc::clone(source));
        let layers = config.layers.len();
        let keys = (0..layers).flat_map(|layer| {
            (0..config.experts).map(move |e| ExpertKey {
                layer: u16::try_from(layer).unwrap(),
                expert: u16::try_from(e).unwrap(),
            })
        });
        let store = Resident::load(&*backend, &reader, keys).unwrap();
        load(backend, config, &Dense, source, catalog, store).unwrap()
    }
}

#[test]
fn qwen35_is_near_the_cpus() {
    let (config, source) = (qwen35::config(), qwen35::source());
    let tokens = tokens(&source.source);
    let (cpu, gpu) = (Arc::new(Cpu::new()), Arc::new(metal()));
    let n = tokens.len();
    let cuts = [n - 2, 1, 1];
    let want = read(
        |m| m.state().unwrap(),
        &cpu,
        &qwen35::model(Arc::clone(&cpu), config.clone(), &source),
        &config,
        &tokens,
        &cuts,
    );
    let got = read(
        |m| m.state().unwrap(),
        &gpu,
        &qwen35::model(Arc::clone(&gpu), config.clone(), &source),
        &config,
        &tokens,
        &cuts,
    );
    agree("qwen35", &got, &want, config.vocab);
}

#[test]
fn qwen35_on_metal_is_the_same_however_its_steps_are_cut() {
    let (config, source) = (qwen35::config(), qwen35::source());
    let tokens = tokens(&source.source);
    let gpu = Arc::new(metal());
    let model = qwen35::model(Arc::clone(&gpu), config.clone(), &source);
    let n = tokens.len();
    let whole = read(|m| m.state().unwrap(), &gpu, &model, &config, &tokens, &[n]);
    let mut pieces = vec![5, 6];
    pieces.resize(pieces.len() + n - 11, 1);
    let cut = read(
        |m| m.state().unwrap(),
        &gpu,
        &model,
        &config,
        &tokens,
        &pieces,
    );
    assert!(
        whole
            .iter()
            .map(|v| v.to_bits())
            .eq(cut.iter().map(|v| v.to_bits())),
        "pieces"
    );
}

mod qwen4 {
    use super::*;
    use rheon_arch_qwen4::{
        Config, Experts, Qwen4Ops, catalog, load, load_dense, load_routed, load_with_rows,
    };
    use rheon_layers_moe::{OfScoresParams, PartedParams, PartedWeights, Routes, RunsRouted};

    pub fn config(kind: &str) -> Config {
        serde_json::from_value(document("rheon-arch-qwen4", kind)).unwrap()
    }

    /// Every expert of `config`, held by a store.
    fn store<B>(
        backend: &B,
        config: &Config,
        source: &Source,
    ) -> (Arc<ExpertCatalog<Experts<Dense>>>, Resident<B>)
    where
        B: BackendTrait,
        Resident<B>: rheon_core::ExpertStore<B>,
    {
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

    /// The same model, routed by `R` and run from a route on the device by what `routed` makes.
    pub fn moe_routed<B, D, R>(
        backend: Arc<B>,
        config: &Config,
        source: &Source,
        routed: impl FnOnce(&B, &ExpertCatalog<Experts<Dense>>, &Resident<B>) -> rheon_core::Result<D>,
    ) -> Qwen4<B, Dense, Resident<B>, D, R>
    where
        B: Qwen4Ops<Dense>
            + rheon_layers_moe::RouteSteps
            + rheon_layers_moe::MoeBlock<rheon_layers_moe::Swiglu, Dense>
            + rheon_layers_base::Add
            + rheon_layers_embed::NGramIds
            + rheon_layers_embed::StreamGate
            + rheon_layers_ssm::ShortConv,
        Resident<B>: rheon_core::ExpertStore<B>,
        R: Routes<B, Params = PartedParams<OfScoresParams>, Weights = PartedWeights<B, Vec<f32>>>,
        D: RunsRouted<B, Experts<Dense>, R>,
    {
        let held = store(&*backend, config, source);
        load_routed(backend, config, &Dense, source, held, routed).unwrap()
    }

    pub fn moe<B>(backend: Arc<B>, config: &Config, source: &Source) -> Qwen4<B, Dense, Resident<B>>
    where
        B: Qwen4Ops<Dense>
            + rheon_layers_moe::RouteSteps
            + rheon_layers_moe::MoeBlock<rheon_layers_moe::Swiglu, Dense>
            + rheon_layers_base::Add
            + rheon_layers_embed::NGramIds
            + rheon_layers_embed::StreamGate
            + rheon_layers_ssm::ShortConv,
        Resident<B>: rheon_core::ExpertStore<B>,
    {
        let (catalog, store) = store(&*backend, config, source);
        load(backend, config, &Dense, source, catalog, store).unwrap()
    }

    /// The model with experts, its tables' rows gathered by the host as `H`.
    pub type WithRows<B, H> = Qwen4<B, Dense, Resident<B>, OnHost, rheon_arch_qwen35::Route, H>;

    /// The same model, its tables' rows gathered by the host from what `open` makes of each layer's table names.
    pub fn moe_with_rows<B, H: TableRows>(
        backend: Arc<B>,
        config: &Config,
        source: &Source,
        open: impl Fn(&[String]) -> rheon_core::Result<H>,
    ) -> WithRows<B, H>
    where
        B: Qwen4Ops<Dense>
            + rheon_layers_moe::RouteSteps
            + rheon_layers_moe::MoeBlock<rheon_layers_moe::Swiglu, Dense>
            + rheon_layers_base::Add
            + rheon_layers_embed::NGramIds
            + rheon_layers_embed::StreamGate
            + rheon_layers_ssm::ShortConv,
        Resident<B>: rheon_core::ExpertStore<B>,
    {
        let held = store(&*backend, config, source);
        let routed = |_: &B, _: &ExpertCatalog<Experts<Dense>>, _: &Resident<B>| Ok(OnHost);
        load_with_rows(backend, config, &Dense, source, held, routed, Some(&open)).unwrap()
    }

    /// The bits of the logits of `tokens`, read in steps of `cuts` tokens by the made-up Qwen4 with experts whose tables' rows the
    /// host gathers from what `open` makes.
    pub fn rows_read<B, H: TableRows>(
        backend: &Arc<B>,
        config: &Config,
        source: &Source,
        open: impl Fn(&[String]) -> rheon_core::Result<H>,
        (tokens, cuts): (&[u32], &[usize]),
    ) -> Vec<u32>
    where
        B: Read
            + rheon_core::ReadBack
            + Qwen4Ops<Dense>
            + rheon_layers_moe::RouteSteps
            + rheon_layers_moe::MoeBlock<rheon_layers_moe::Swiglu, Dense>
            + rheon_layers_base::Add
            + rheon_layers_embed::NGramIds
            + rheon_layers_embed::StreamGate
            + rheon_layers_ssm::ShortConv,
        Resident<B>: rheon_core::ExpertStore<B>,
    {
        let model = moe_with_rows(Arc::clone(backend), config, source, open);
        let read = read(
            |m| m.state().unwrap(),
            backend,
            &model,
            model.config(),
            tokens,
            cuts,
        );
        bits(&read)
    }

    pub fn dense<B: Qwen4Ops<Dense>>(
        backend: Arc<B>,
        config: &Config,
        source: &Source,
    ) -> Qwen4Plain<B, Dense> {
        load_dense(backend, config, &Dense, source).unwrap()
    }
}

#[test]
fn qwen4_is_near_the_cpus() {
    for kind in ["moe", "dense"] {
        let (config, source) = (qwen4::config(kind), source("rheon-arch-qwen4", kind));
        let tokens = tokens(&source);
        let (cpu, gpu) = (Arc::new(Cpu::new()), Arc::new(metal()));
        let n = tokens.len();
        let cuts = [n - 2, 1, 1];
        let (got, want) = if kind == "moe" {
            let want = read(
                |m| m.state().unwrap(),
                &cpu,
                &qwen4::moe(Arc::clone(&cpu), &config, &source),
                &config,
                &tokens,
                &cuts,
            );
            (
                read(
                    |m| m.state().unwrap(),
                    &gpu,
                    &qwen4::moe(Arc::clone(&gpu), &config, &source),
                    &config,
                    &tokens,
                    &cuts,
                ),
                want,
            )
        } else {
            let want = read(
                |m| m.state().unwrap(),
                &cpu,
                &qwen4::dense(Arc::clone(&cpu), &config, &source),
                &config,
                &tokens,
                &cuts,
            );
            (
                read(
                    |m| m.state().unwrap(),
                    &gpu,
                    &qwen4::dense(Arc::clone(&gpu), &config, &source),
                    &config,
                    &tokens,
                    &cuts,
                ),
                want,
            )
        };
        agree(&format!("qwen4 {kind}"), &got, &want, config.vocab);
    }
}

/// Qwen4's logits on Metal and the CPU, a prompt then decoded tokens, as recorded.
#[test]
fn qwen4_logits_are_those_recorded() {
    let bytes =
        |values: Vec<f32>| -> Vec<u8> { values.iter().flat_map(|v| v.to_le_bytes()).collect() };
    for kind in ["moe", "dense"] {
        let (config, source) = (qwen4::config(kind), source("rheon-arch-qwen4", kind));
        let tokens = tokens(&source);
        let n = tokens.len();
        let cuts = [n - 2, 1, 1];
        let (cpu, gpu) = (Arc::new(Cpu::new()), Arc::new(metal()));
        let [on_cpu, on_metal] = if kind == "moe" {
            [
                read(
                    |m| m.state().unwrap(),
                    &cpu,
                    &qwen4::moe(Arc::clone(&cpu), &config, &source),
                    &config,
                    &tokens,
                    &cuts,
                ),
                read(
                    |m| m.state().unwrap(),
                    &gpu,
                    &qwen4::moe(Arc::clone(&gpu), &config, &source),
                    &config,
                    &tokens,
                    &cuts,
                ),
            ]
        } else {
            [
                read(
                    |m| m.state().unwrap(),
                    &cpu,
                    &qwen4::dense(Arc::clone(&cpu), &config, &source),
                    &config,
                    &tokens,
                    &cuts,
                ),
                read(
                    |m| m.state().unwrap(),
                    &gpu,
                    &qwen4::dense(Arc::clone(&gpu), &config, &source),
                    &config,
                    &tokens,
                    &cuts,
                ),
            ]
        };
        recorded::check(&format!("qwen4_{kind}_cpu"), &bytes(on_cpu));
        recorded::check_gpu(&format!("qwen4_{kind}_metal"), &bytes(on_metal));
    }
}

#[test]
fn qwen4_on_metal_is_the_same_however_its_steps_are_cut() {
    for kind in ["moe", "dense"] {
        let (config, source) = (qwen4::config(kind), source("rheon-arch-qwen4", kind));
        let tokens = tokens(&source);
        let gpu = Arc::new(metal());
        let n = tokens.len();
        let mut pieces = vec![5, 6];
        pieces.resize(pieces.len() + n - 11, 1);
        let [whole, cut] = if kind == "moe" {
            let model = qwen4::moe(Arc::clone(&gpu), &config, &source);
            [
                read(|m| m.state().unwrap(), &gpu, &model, &config, &tokens, &[n]),
                read(
                    |m| m.state().unwrap(),
                    &gpu,
                    &model,
                    &config,
                    &tokens,
                    &pieces,
                ),
            ]
        } else {
            let model = qwen4::dense(Arc::clone(&gpu), &config, &source);
            [
                read(|m| m.state().unwrap(), &gpu, &model, &config, &tokens, &[n]),
                read(
                    |m| m.state().unwrap(),
                    &gpu,
                    &model,
                    &config,
                    &tokens,
                    &pieces,
                ),
            ]
        };
        assert!(
            whole
                .iter()
                .map(|v| v.to_bits())
                .eq(cut.iter().map(|v| v.to_bits())),
            "{kind}: pieces"
        );
    }
}

#[test]
fn qwen4_guesses_are_near_the_cpus_and_the_same_however_cut() {
    let mut config = qwen4::config("moe");
    config.guessing = true;
    let source = source("rheon-arch-qwen4", "moe");
    let tokens = tokens(&source);
    let (cpu, gpu) = (Arc::new(Cpu::new()), Arc::new(metal()));
    let n = tokens.len();
    // The last token is the one decided after the last step.
    let cuts = [n - 4, 1, 1, 1];
    let want = read(
        |m| m.state().unwrap(),
        &cpu,
        &qwen4::moe(Arc::clone(&cpu), &config, &source),
        &config,
        &tokens,
        &cuts,
    );
    let model = qwen4::moe(Arc::clone(&gpu), &config, &source);
    let got = read(
        |m| m.state().unwrap(),
        &gpu,
        &model,
        &config,
        &tokens,
        &cuts,
    );
    agree("qwen4 guessing", &got, &want, config.vocab);
    let mut pieces = vec![5, 6];
    pieces.resize(pieces.len() + n - 12, 1);
    let whole = read(
        |m| m.state().unwrap(),
        &gpu,
        &model,
        &config,
        &tokens,
        &cuts,
    );
    let other = read(
        |m| m.state().unwrap(),
        &gpu,
        &model,
        &config,
        &tokens,
        &pieces,
    );
    // Each step's last guess, and the decoded rows', are the same: the prompt's rows score as the pieces' do.
    let vocab = config.vocab;
    let tail = |all: &[f32]| {
        all[all.len() - 6 * vocab..]
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    };
    assert_eq!(tail(&whole), tail(&other), "the last steps");
}

/// The logits of decoding `tokens[at..]` after a prompt of `tokens[..at]`, read straight, and after a check of `extra` more tokens that
/// keeps none of them but the first, then a fork: the same bytes.
fn after_a_check<B: Read, A: Drive<B>>(
    start: impl Fn(&A) -> A::State,
    backend: &Arc<B>,
    model: &A,
    config: &A::Config,
    tokens: &[u32],
    (at, extra): (usize, usize),
) {
    let straight = read(&start, backend, model, config, tokens, &[at, 1, 1]);
    let mut sequence = Sequence::new(start(model));
    step(
        backend,
        (model, config),
        &mut sequence,
        &tokens[..at - 1],
        Some(tokens[at - 1]),
    );
    // The check reads its first token and guesses after it; only that one is kept.
    let mut guessed = vec![tokens[at - 1]];
    guessed.extend((0..extra).map(|i| tokens[(at + 7 + i) % tokens.len()]));
    step_as(
        backend,
        (model, config),
        &mut sequence,
        &guessed,
        Some(tokens[at]),
        Some(1),
    );
    let fork = sequence.checkpoint();
    let mut other = Sequence::new(start(model));
    assert!(other.restore(fork).is_ok(), "a checkpoint of the model");
    let mut after = Vec::new();
    for (i, token) in tokens[at..at + 2].iter().enumerate() {
        after.extend(step(
            backend,
            (model, config),
            &mut other,
            &[*token],
            tokens.get(at + i + 1).copied(),
        ));
    }
    let vocab = after.len() / 2;
    let tail: Vec<u32> = straight[straight.len() - 2 * vocab..]
        .iter()
        .map(|v| v.to_bits())
        .collect();
    assert_eq!(tail, after.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
}

#[test]
fn a_check_kept_in_part_then_a_fork_go_on_as_never_checked_on_metal() {
    let gpu = Arc::new(metal());
    let (config, stacked) = (qwen35::config(), qwen35::source());
    let words = tokens(&stacked.source);
    let model = qwen35::model(Arc::clone(&gpu), config.clone(), &stacked);
    after_a_check(
        |m| m.state().unwrap(),
        &gpu,
        &model,
        &config,
        &words,
        (9, 3),
    );
    for kind in ["moe", "guessing", "dense"] {
        let file = source(
            "rheon-arch-qwen4",
            if kind == "dense" { "dense" } else { "moe" },
        );
        let mut config = qwen4::config(if kind == "dense" { "dense" } else { "moe" });
        config.guessing = kind == "guessing";
        let words = tokens(&file);
        if kind == "dense" {
            let model = qwen4::dense(Arc::clone(&gpu), &config, &file);
            after_a_check(
                |m| m.state().unwrap(),
                &gpu,
                &model,
                &config,
                &words,
                (9, 3),
            );
        } else {
            let model = qwen4::moe(Arc::clone(&gpu), &config, &file);
            after_a_check(
                |m| m.state().unwrap(),
                &gpu,
                &model,
                &config,
                &words,
                (9, 3),
            );
        }
    }
}

/// The moe fixture's folder of its own, whose tables a model reads from disk.
struct OnDisk(PathBuf);

impl OnDisk {
    fn new() -> Self {
        static MADE: AtomicUsize = AtomicUsize::new(0);
        let made = MADE.fetch_add(1, Ordering::Relaxed);
        let name = format!("rheon-qwen4-tables-{}-{made}", std::process::id());
        let dir = std::env::temp_dir().join(name);
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::copy(
            fixture("rheon-arch-qwen4", "moe.safetensors"),
            dir.join("moe.safetensors"),
        )
        .unwrap();
        Self(dir)
    }
}

impl Drop for OnDisk {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

#[test]
fn qwen4_rows_the_host_gathers_give_the_bytes_of_tables_in_memory() {
    let disk = OnDisk::new();
    let source = source("rheon-arch-qwen4", "moe");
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
    let gpu = Arc::new(metal());
    for guessing in [false, true] {
        let mut config = qwen4::config("moe");
        config.guessing = guessing;
        for cuts in [&[n - 1][..], &pieces] {
            let name = format!("guessing {guessing}, {} steps", cuts.len());
            let read_by = (&tokens[..], cuts);
            let memory = qwen4::moe(Arc::clone(&cpu), &config, &source);
            let want = bits(&read(
                |m| m.state().unwrap(),
                &cpu,
                &memory,
                &config,
                &tokens,
                cuts,
            ));
            let got = qwen4::rows_read(&cpu, &config, &source, from_disk, read_by);
            assert_eq!(got, want, "CPU, from disk, {name}");
            let got = qwen4::rows_read(&cpu, &config, &source, made_up, read_by);
            assert_eq!(got, want, "CPU, made up, {name}");
            let memory = qwen4::moe(Arc::clone(&gpu), &config, &source);
            let want = bits(&read(
                |m| m.state().unwrap(),
                &gpu,
                &memory,
                &config,
                &tokens,
                cuts,
            ));
            let got = qwen4::rows_read(&gpu, &config, &source, from_disk, read_by);
            assert_eq!(got, want, "Metal, from disk, {name}");
            let got = qwen4::rows_read(&gpu, &config, &source, made_up, read_by);
            assert_eq!(got, want, "Metal, made up, {name}");
        }
        // A check kept in part, then a fork, as if never checked.
        let model = qwen4::moe_with_rows(Arc::clone(&gpu), &config, &source, from_disk);
        after_a_check(
            |m| m.state().unwrap(),
            &gpu,
            &model,
            model.config(),
            &tokens,
            (9, 3),
        );
    }
}

#[test]
fn steps_encoded_at_once_on_one_model_read_their_own_rows() {
    let disk = OnDisk::new();
    let source = source("rheon-arch-qwen4", "moe");
    let tokens = tokens(&source);
    let reading = Reading {
        window: 4096,
        threads: 4,
        budget: 0,
    };
    let gpu = Arc::new(metal());
    let model = qwen4::moe_with_rows(
        Arc::clone(&gpu),
        &qwen4::config("moe"),
        &source,
        |names: &[String]| DiskRows::open(&disk.0, names, reading),
    );
    let config = model.config();
    // Two prompts of other tokens, each read token by token, alone and then at once on two threads, which meet before each binding of
    // rows: both steps' gathers are under way then, so one that read the other's rows would differ.
    let other: Vec<u32> = tokens.iter().rev().copied().collect();
    let cuts = vec![1; tokens.len() - 1];
    let start = |m: &qwen4::WithRows<_, DiskRows>| m.state().unwrap();
    let paced = |words: &[u32], before_rows: &dyn Fn()| {
        let read_by = (words, &cuts[..]);
        read_paced(start, &gpu, (&model, config), read_by, &before_rows)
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

/// The route of a Qwen4 with experts finished on the device.
type Packed = rheon_layers_moe::Packed<
    rheon_layers_moe::Softmax,
    rheon_layers_moe::Best,
    rheon_layers_moe::OfScores,
>;

#[test]
fn qwen4_routes_finished_on_the_device_give_the_same_bytes_landed_or_not() {
    let (config, source) = (qwen4::config("moe"), source("rheon-arch-qwen4", "moe"));
    let tokens = tokens(&source);
    let n = tokens.len();
    let (cpu, gpu) = (Arc::new(Cpu::new()), Arc::new(metal()));
    // The CPU finishes as the host lands: `Parted`'s bytes.
    let parted = read(
        |m| m.state().unwrap(),
        &cpu,
        &qwen4::moe(Arc::clone(&cpu), &config, &source),
        &config,
        &tokens,
        &[n - 1],
    );
    let packed =
        qwen4::moe_routed::<_, _, Packed>(Arc::clone(&cpu), &config, &source, |_, _, _| Ok(OnHost));
    let got = read(
        |m| m.state().unwrap(),
        &cpu,
        &packed,
        &config,
        &tokens,
        &[n - 1],
    );
    assert!(
        got.iter()
            .map(|v| v.to_bits())
            .eq(parted.iter().map(|v| v.to_bits())),
        "the CPU's packed route"
    );
    // On Metal, every layer landing: near the CPU's.
    let landed =
        qwen4::moe_routed::<_, _, Packed>(Arc::clone(&gpu), &config, &source, |_, _, _| Ok(OnHost));
    let want = read(
        |m| m.state().unwrap(),
        &gpu,
        &landed,
        &config,
        &tokens,
        &[n - 1],
    );
    near("packed on Metal", &want, &parted, 1.0 / 16.0);
}

/// The made-up Qwen4's tensors with quantized experts over the fixture's.
type Quantized = Layered<Stacked<Safetensors<Vec<u8>>>, Source>;

/// Its experts and their store.
type Held = (
    Arc<ExpertCatalog<rheon_arch_qwen4::Experts<Affine>>>,
    Resident<rheon_backend_metal::Backend>,
);

/// The made-up Qwen4 with experts of 32 inside, 4 bits in groups of 32 as MLX stacks them, over the fixture's other tensors; and the
/// format that says so.
fn quantized_qwen4() -> (rheon_arch_qwen4::Config, Arc<Quantized>, Affine) {
    let mut config = qwen4::config("moe");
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
    let file =
        Safetensors::parse(rheon_weights_safetensors::write(views, &BTreeMap::new()).unwrap())
            .unwrap();
    let stacked = Stacked {
        source: file,
        stacks: rheon_arch_qwen4::mlx_stacks(),
    };
    let format = Affine {
        default: None,
        overrides,
    };
    (
        config,
        Arc::new(Layered(stacked, source("rheon-arch-qwen4", "moe"))),
        format,
    )
}

/// How many times a decoding step of `model` waits for the host.
fn landings<B: BackendTrait, A: Drive<B>>(backend: &B, model: &A, config: &A::Config) -> usize {
    let shape = StepShape::Decode { sequences: 1 };
    let plan = A::plan(
        config,
        shape,
        &mut PlanCtx::new(backend).scoring(Scored::Last),
    )
    .unwrap();
    let (cuts, _) = model.cuts(&plan);
    cuts.iter()
        .filter(|cut| matches!(cut, rheon_core::Cut::Land(_)))
        .count()
}

#[test]
fn qwen4_layers_whose_quantized_experts_all_stay_route_on_the_device_with_the_bytes_of_landing() {
    let (config, source, format) = quantized_qwen4();
    let gpu = Arc::new(metal());
    let tokens = tokens(&source.1);
    let n = tokens.len();
    let held = || -> Held {
        let catalog = Arc::new(rheon_arch_qwen4::catalog(&config, &format, &*source).unwrap());
        let reader = SourceReader::new(Arc::clone(&catalog), Arc::clone(&source));
        let keys = catalog.layers().flat_map(|(layer, experts)| {
            (0..experts.count()).map(move |e| ExpertKey {
                layer,
                expert: u16::try_from(e).unwrap(),
            })
        });
        let store = Resident::load(&*gpu, &reader, keys).unwrap();
        (catalog, store)
    };
    let load = |held| {
        rheon_arch_qwen4::load_routed::<_, Affine, _, _, Packed>(
            Arc::clone(&gpu),
            &config,
            &format,
            &*source,
            held,
            |_, _, _| Ok(OnHost),
        )
    };
    let landed = load(held()).unwrap();
    let on_device = rheon_arch_qwen4::load_routed::<_, Affine, _, _, Packed>(
        Arc::clone(&gpu),
        &config,
        &format,
        &*source,
        held(),
        Lists::new,
    )
    .unwrap();
    // Every layer's route lands, or none does.
    assert_eq!(landings(&*gpu, &landed, &config), config.layers.len());
    assert_eq!(landings(&*gpu, &on_device, &config), 0);
    let mut pieces = vec![5, 6];
    pieces.resize(pieces.len() + n - 12, 1);
    for cuts in [vec![n - 1], pieces] {
        let want = read(
            |m| m.state().unwrap(),
            &gpu,
            &landed,
            &config,
            &tokens,
            &cuts,
        );
        let got = read(
            |m| m.state().unwrap(),
            &gpu,
            &on_device,
            &config,
            &tokens,
            &cuts,
        );
        assert!(
            got.iter()
                .map(|v| v.to_bits())
                .eq(want.iter().map(|v| v.to_bits())),
            "cuts {cuts:?}"
        );
    }
}

/// The made-up quantized Qwen4's experts migrated to a copy of each expert's own tensors, their scales and biases palettes, over the
/// fixture's other tensors: read with the checkpoint's format, whose overrides name the stacks.
fn paletted_qwen4(
    config: &rheon_arch_qwen4::Config,
    source: &Quantized,
    format: &Affine,
) -> Arc<Quantized> {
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
                } = QuantFormat::matrix(format, source, &name).unwrap()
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
    let file =
        Safetensors::parse(rheon_weights_safetensors::write(views, &BTreeMap::new()).unwrap())
            .unwrap();
    let stacked = Stacked {
        source: file,
        stacks: rheon_arch_qwen4::mlx_stacks(),
    };
    Arc::new(Layered(stacked, source.1.clone()))
}

/// The made-up quantized Qwen4's logits on `backend` in steps of `cuts`, its experts read from `source` with `format`, all held, routed by
/// what `routed` makes: as the bits of each.
macro_rules! quantized_logits {
    ($backend:expr, ($config:expr, $format:expr), $source:expr, $routed:expr, $cuts:expr) => {{
        let (backend, source) = ($backend, $source);
        let catalog = Arc::new(rheon_arch_qwen4::catalog($config, $format, &**source).unwrap());
        let reader = SourceReader::new(Arc::clone(&catalog), Arc::clone(source));
        let keys = catalog.layers().flat_map(|(layer, experts)| {
            (0..experts.count()).map(move |e| ExpertKey {
                layer,
                expert: u16::try_from(e).unwrap(),
            })
        });
        let store = Resident::load(&**backend, &reader, keys).unwrap();
        let model = rheon_arch_qwen4::load_routed::<_, Affine, _, _, Packed>(
            Arc::clone(backend),
            $config,
            $format,
            &**source,
            (catalog, store),
            $routed,
        )
        .unwrap();
        let tokens = tokens(&source.1);
        let logits = read(
            |m| m.state().unwrap(),
            backend,
            &model,
            $config,
            &tokens,
            $cuts,
        );
        logits.iter().map(|v| v.to_bits()).collect::<Vec<u32>>()
    }};
}

/// The made-up quantized Qwen4 read from a paletted copy of its experts gives the plain experts' bytes, on the CPU and on Metal, each
/// against itself: on Metal, with routes landed and on the device, read whole and in pieces.
#[test]
fn qwen4_from_a_paletted_copy_gives_the_plain_bytes() {
    let (config, source, format) = quantized_qwen4();
    let paletted = paletted_qwen4(&config, &source, &format);
    let catalog = rheon_arch_qwen4::catalog(&config, &format, &*paletted).unwrap();
    let layout = catalog
        .layout(ExpertKey {
            layer: 0,
            expert: 1,
        })
        .unwrap();
    for matrix in layout.matrices() {
        assert!(matches!(
            matrix.layout,
            rheon_quant_mlx::AffineLayout::Paletted { .. }
        ));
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
    let gpu = Arc::new(metal());
    for cuts in [vec![n - 1], pieces] {
        let [want, got] = [&source, &paletted].map(|source| {
            quantized_logits!(
                &gpu,
                (&config, &format),
                source,
                |_, _, _| Ok(OnHost),
                &cuts
            )
        });
        assert!(got == want, "landed, cuts {cuts:?}");
        let [want, got] = [&source, &paletted]
            .map(|source| quantized_logits!(&gpu, (&config, &format), source, Lists::new, &cuts));
        assert!(got == want, "on the device, cuts {cuts:?}");
    }
}
