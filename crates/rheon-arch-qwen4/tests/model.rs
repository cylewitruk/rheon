//! Made-up Qwen4s against their authors' public code: `fixtures/generate.py` records the logits of each first part of their layers. One
//! with experts (`qwen4_moe`, read also as `qwen4_exp`) and n-grams before two layers, one dense (`qwen4`); each of three layers of gated
//! delta attention and one of indexed attention, past its budget.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::Path,
    sync::{Arc, Mutex},
    thread,
};

use rheon_arch_qwen4::{
    Config, Experts, FeedKind, Qwen4, Qwen4Plain, catalog, hash, load, load_dense, load_routed,
    load_with_rows, routers,
};
use rheon_backend_cpu::{Backend, Buffer};
use rheon_core::{
    Architecture as _, Backend as _, CacheRows, Commit, Completion as _, DType, Dense, Draft,
    Drive, ExpertArithmetic, ExpertCatalog, ExpertKey, Guesses, ParamUse, Queue as _,
    RecordArithmetic, Routing, Sequence, Step, TensorDesc, TensorSource, TensorView, best_token,
    ir::{Bindings, Block, Bound, PlanCtx, Scored, Seeds, StepShape, backward},
    lower::Arch,
};
use rheon_experts::{Resident, SourceReader};
use rheon_layers_base::{Embedding, Loader, OnDevice};
use rheon_layers_moe::{Best, OnHost, Pick, Raw, Score, Softmax, Table};
use rheon_parallel_expert::{ExpertParallel, Placement};
use rheon_predict::{Far, Gate, Lookahead};
use rheon_sample::{Chooser, Limit, Mode, Penalties, Sampling, TokenEngine};
use rheon_sched_single::{Engine, Settings as EngineSettings};
use rheon_states::{KeptPaired, Or};
use rheon_weights_safetensors::Safetensors;
use serde_json::Value;

use host::HostRows;

#[path = "../../rheon-decoder/tests/host/mod.rs"]
mod host;

type Moe = Qwen4<Backend, Dense, Resident<Backend>>;
/// The same, its tables' rows the host's if it was loaded so.
type WithRows =
    Qwen4<Backend, Dense, Resident<Backend>, OnHost, rheon_arch_qwen35::Route, HostRows>;
type Plain = Qwen4Plain<Backend, Dense>;
type Source = Arc<Safetensors<Vec<u8>>>;

fn fixture(name: &str) -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

fn source(kind: &str) -> Source {
    Arc::new(Safetensors::read(&fixture(&format!("{kind}.safetensors"))).unwrap())
}

fn document(kind: &str) -> Value {
    serde_json::from_str(&fs::read_to_string(fixture(&format!("{kind}.json"))).unwrap()).unwrap()
}

fn config(kind: &str) -> Config {
    serde_json::from_value(document(kind)).unwrap()
}

/// `config` cut to its first `layers` layers, and the n-grams before them.
fn cut(mut config: Config, layers: usize) -> Config {
    config.layers.truncate(layers);
    if let Some(n) = &mut config.ngrams {
        n.layers.retain(|&l| l < layers);
    }
    if config.ngrams.as_ref().is_some_and(|n| n.layers.is_empty()) {
        config.ngrams = None;
    }
    config
}

/// The model with experts of `config`, every expert loaded.
fn moe(source: &Source, config: &Config) -> Moe {
    loaded(source, config).unwrap()
}

/// The same, or why it can't load.
fn loaded(source: &Source, config: &Config) -> rheon_core::Result<Moe> {
    let (backend, catalog, store) = every_expert(source, config)?;
    load(backend, config, &Dense, source, catalog, store)
}

/// A backend, a catalog of experts, and a store that holds them.
type Held = (
    Arc<Backend>,
    Arc<ExpertCatalog<Experts<Dense>>>,
    Resident<Backend>,
);

/// A backend, and every expert of `config` in a store.
fn every_expert(source: &Source, config: &Config) -> rheon_core::Result<Held> {
    let catalog = Arc::new(catalog(config, &Dense, source)?);
    let reader = SourceReader::new(Arc::clone(&catalog), Arc::clone(source));
    let FeedKind::Experts { experts, .. } = config.feed else {
        panic!("experts")
    };
    // The layer that guesses' experts are a layer after the layers'.
    let layers = config.layers.len() + usize::from(config.guessing);
    let keys = (0..layers).flat_map(|layer| {
        (0..experts).map(move |e| ExpertKey {
            layer: u16::try_from(layer).unwrap(),
            expert: u16::try_from(e).unwrap(),
        })
    });
    let backend = Arc::new(Backend::new());
    let store = Resident::load(&*backend, &reader, keys)?;
    Ok((backend, catalog, store))
}

fn dense(source: &Source, config: &Config) -> Plain {
    load_dense(Arc::new(Backend::new()), config, &Dense, source).unwrap()
}

/// The scores of `tokens` of `sequence`, read as one step of shape `shape`, the rows `scored` says if it is a prompt chunk, cut after
/// each router; its first `accepted` rows kept.
fn run<A: Drive<Backend, Config = Config>>(
    model: (&A, &Config),
    sequence: &mut Sequence<A::State, Backend>,
    tokens: &[u32],
    step: (StepShape, Scored, usize),
) -> (Vec<f32>, Commit) {
    let ran = guessing(model, sequence, tokens, step, Asked::default());
    (ran.scores, ran.commit.unwrap())
}

/// What a step gives.
struct Ran {
    /// The scores of the rows it scores.
    scores: Vec<f32>,
    /// Those of its guess, if it guesses.
    guess: Vec<f32>,
    commit: rheon_core::Result<Commit>,
}

/// What a step of the layer that guesses is told.
#[derive(Clone, Copy, Default)]
struct Asked<'a> {
    /// Unless the step is a prompt chunk: its first `kept` rows are decided kept, after which `next` is read, `(kept, next)`.
    next: Option<(usize, u32)>,
    /// The tokens after the rows, in place of the model's.
    after: Option<&'a [u32]>,
    /// Whether its rows are staged checked, as a check's are.
    checked: bool,
}

/// As [`run`], and the guess of the token after the next, if the model guesses, as `asked` says.
fn guessing<A: Drive<Backend, Config = Config>>(
    (model, config): (&A, &Config),
    sequence: &mut Sequence<A::State, Backend>,
    tokens: &[u32],
    (shape, scored, accepted): (StepShape, Scored, usize),
    asked: Asked<'_>,
) -> Ran {
    let backend = Backend::new();
    let plan = A::plan(config, shape, &mut PlanCtx::new(&backend).scoring(scored)).unwrap();
    let after = model
        .draft(&plan, false)
        .map(|draft| match (draft, asked.after) {
            (Draft::Known { after } | Draft::Decided { after, .. }, Some(given)) => {
                (after, Ok(given.to_vec()))
            }
            (Draft::Known { after }, None) => (after, model.known_after(sequence.state(), tokens)),
            (Draft::Decided { after, .. }, None) => {
                let (kept, next) = asked.next.expect("the token after the rows kept");
                let after_rows = model.decided_after(sequence.state(), tokens, kept, next);
                (after, after_rows)
            }
        });
    let (cuts, lands) = model.cuts(&plan);
    let queue = Backend::new().new_queue().unwrap();
    let mut step = Step::new(&queue);
    if asked.checked || matches!(shape, StepShape::Verify { .. }) {
        step.stage_checked(sequence, tokens.len()).unwrap();
    } else {
        step.stage(sequence, tokens.len()).unwrap();
    }
    let mut values = Bindings::new(&plan);
    let bytes = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
    values
        .bind(plan.inputs()[0], Bound::Buffer(Buffer::from_bytes(bytes)))
        .unwrap();
    if let Some((at, after)) = after {
        let bytes = after
            .unwrap()
            .iter()
            .flat_map(|t| t.to_le_bytes())
            .collect();
        values
            .bind(at, Bound::Buffer(Buffer::from_bytes(bytes)))
            .unwrap();
    }
    let mut lands = lands.iter();
    step.encode_segmented(
        &queue,
        &plan,
        &Arch(model),
        &mut values,
        &[&*sequence],
        &cuts,
        |at, values| model.land(at, lands.next().unwrap(), values),
    )
    .unwrap();
    let done = step.submit(&queue).unwrap();
    done.done().wait_host().unwrap();
    let commit = done
        .finish(&mut [sequence], &[accepted])
        .map(|commits| commits[0]);
    let (t, _) = model.scores();
    let mut heads = (plan.stages().iter())
        .filter(|stage| stage.block == Block::Head)
        .map(|stage| {
            let bytes = values.buffer(stage.outputs[0]).unwrap().to_bytes();
            let desc = rheon_core::TensorDesc::new(t, [bytes.len() / t.size_bytes()]);
            TensorView::new(desc, &bytes).unwrap().to_f32s().unwrap()
        });
    // The trunk's head, if the step scores anything, then the guess's.
    let trunk = match (shape, scored) {
        (StepShape::Prefill { .. }, Scored::Nothing) => None,
        _ => heads.next(),
    };
    Ran {
        scores: trunk.unwrap_or_default(),
        guess: heads.next().unwrap_or_default(),
        commit,
    }
}

/// The scores of every row of `tokens`, read as one step.
fn step<A: Drive<Backend, Config = Config>>(
    model: (&A, &Config),
    sequence: &mut Sequence<A::State, Backend>,
    tokens: &[u32],
) -> Vec<f32> {
    let shape = if tokens.len() == 1 {
        StepShape::Decode { sequences: 1 }
    } else {
        StepShape::Prefill {
            tokens: tokens.len(),
        }
    };
    run(
        model,
        sequence,
        tokens,
        (shape, Scored::Every, tokens.len()),
    )
    .0
}

fn tokens(source: &Source) -> Vec<u32> {
    let tokens = source.require("tokens").unwrap();
    tokens
        .bytes()
        .as_chunks()
        .0
        .iter()
        .map(|&t| u32::from_le_bytes(t))
        .collect()
}

/// Each row's best token, as the engine picks it.
fn picks(scores: &[f32], vocab: usize) -> Vec<u32> {
    scores
        .chunks(vocab)
        .map(|row| best_token(row.iter().copied()))
        .collect()
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// How far `got` is from `want`, relative to the larger of a value and one. Both are numbers.
fn off(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    assert!(got.iter().chain(want).all(|v| v.is_finite()));
    let far = got
        .iter()
        .zip(want)
        .map(|(g, w)| (g - w).abs() / w.abs().max(1.0));
    far.fold(0.0_f32, f32::max)
}

/// Each first part of a made-up model's layers against the authors', as `scores` reads them.
fn each_first_part(kind: &str, scores: impl Fn(&Source, &Config, &[u32]) -> Vec<f32>) {
    let source = source(kind);
    let tokens = tokens(&source);
    let full = config(kind);
    for layers in 1..=full.layers.len() {
        let config = cut(full.clone(), layers);
        let ours = scores(&source, &config, &tokens);
        let want = source
            .require(&format!("logits.{layers}"))
            .unwrap()
            .to_f32s()
            .unwrap();
        assert!(
            ours.iter().chain(&want).all(|v| v.is_finite()),
            "{kind} {layers}"
        );
        if layers == 1 {
            // A layer of delta attention, its streams and what follows rounds as the authors' code does.
            assert_eq!(bits(&ours), bits(&want), "{kind}");
        }
        // Then about one of bf16's steps a layer, measured: with experts 0, 0.0059, 0.0078, 0.0072; dense 0, 0, 0, 0.0039.
        let layers_f32 = f32::from(u8::try_from(layers).unwrap());
        let far = off(&ours, &want);
        assert!(far <= layers_f32 / 256.0, "{kind} {layers}: {far}");
        assert_eq!(
            picks(&ours, config.vocab),
            picks(&want, config.vocab),
            "{kind} {layers}"
        );
    }
}

#[test]
fn each_first_part_of_the_layers_is_the_authors() {
    each_first_part("moe", |source, config, tokens| {
        let model = moe(source, config);
        step(
            (&model, model.config()),
            &mut Sequence::new(model.state().unwrap()),
            tokens,
        )
    });
    each_first_part("dense", |source, config, tokens| {
        let model = dense(source, config);
        step(
            (&model, model.config()),
            &mut Sequence::new(model.state().unwrap()),
            tokens,
        )
    });
}

#[test]
fn picks_not_divided_by_their_sum_are_the_authors() {
    let source = source("moe");
    let mut config = cut(config("moe"), 1);
    let FeedKind::Experts { normalize, .. } = &mut config.feed else {
        panic!("experts")
    };
    *normalize = false;
    let model = moe(&source, &config);
    let ours = step(
        (&model, model.config()),
        &mut Sequence::new(model.state().unwrap()),
        &tokens(&source),
    );
    let want = source.require("logits.kept.1").unwrap().to_f32s().unwrap();
    assert_eq!(bits(&ours), bits(&want));
    let divided = source.require("logits.1").unwrap().to_f32s().unwrap();
    assert_ne!(bits(&want), bits(&divided));
}

#[test]
fn a_model_with_experts_reads_also_as_qwen4_exp() {
    let mut exp = document("moe");
    exp["model_type"] = "qwen4_exp".into();
    exp["text_config"]["model_type"] = "qwen4_exp_text".into();
    let exp: Config = serde_json::from_value(exp).unwrap();
    assert_eq!(exp, config("moe"));
}

#[test]
fn a_prompt_in_pieces_then_decoding_is_the_whole() {
    let source = source("moe");
    let tokens = tokens(&source);
    let model = moe(&source, &config("moe"));
    let all = step(
        (&model, model.config()),
        &mut Sequence::new(model.state().unwrap()),
        &tokens,
    );
    let mut pieces = Sequence::new(model.state().unwrap());
    // Cuts inside blocks of the index, and on and beside end tokens (at 7, 8 and 15).
    let mut parts = step((&model, model.config()), &mut pieces, &tokens[..5]);
    parts.extend(step((&model, model.config()), &mut pieces, &tokens[5..8]));
    parts.extend(step((&model, model.config()), &mut pieces, &tokens[8..15]));
    for &token in &tokens[15..] {
        parts.extend(step((&model, model.config()), &mut pieces, &[token]));
    }
    assert_eq!(bits(&parts), bits(&all));
}

#[test]
fn a_check_kept_in_part_and_a_branch_go_on_as_never_guessed() {
    let source = source("moe");
    let tokens = tokens(&source);
    let model = moe(&source, &config("moe"));
    let vocab = model.config().vocab;
    let all = step(
        (&model, model.config()),
        &mut Sequence::new(model.state().unwrap()),
        &tokens,
    );
    for kept in 1..=5 {
        let mut sequence = Sequence::new(model.state().unwrap());
        step((&model, model.config()), &mut sequence, &tokens[..10]);
        // A check of five rows, the last two not the prompt's.
        let mut guesses = tokens[10..15].to_vec();
        guesses[3..].iter_mut().for_each(|t| *t = (*t + 1) % 64);
        let check = (StepShape::Verify { draft: 4 }, Scored::Every, kept);
        let commit = run((&model, model.config()), &mut sequence, &guesses, check).1;
        assert_eq!(commit, Commit::Truncated);
        // As a sequence that never guessed, of the same tokens.
        let next = tokens[16];
        let row = step((&model, model.config()), &mut sequence, &[next]);
        let mut serial = Sequence::new(model.state().unwrap());
        let prefix = [&tokens[..10], &guesses[..kept]].concat();
        step((&model, model.config()), &mut serial, &prefix);
        let want = step((&model, model.config()), &mut serial, &[next]);
        assert_eq!(bits(&row), bits(&want), "{kept}");
    }
    let mut trunk = Sequence::new(model.state().unwrap());
    step((&model, model.config()), &mut trunk, &tokens[..9]);
    let made = trunk.checkpoint();
    step((&model, model.config()), &mut trunk, &[1, 2, 3]);
    let mut branch = Sequence::new(model.state().unwrap());
    branch.restore(made).ok().unwrap();
    let rest = step((&model, model.config()), &mut branch, &tokens[9..]);
    assert_eq!(bits(&rest), bits(&all[9 * vocab..]));
}

#[test]
fn a_prompt_scores_its_last_row_alone_as_every_row() {
    for kind in ["moe", "dense"] {
        let source = source(kind);
        let tokens = tokens(&source);
        let config = config(kind);
        let vocab = config.vocab;
        let (all, last) = if kind == "moe" {
            let model = moe(&source, &config);
            let all = step(
                (&model, model.config()),
                &mut Sequence::new(model.state().unwrap()),
                &tokens,
            );
            let shape = (
                StepShape::Prefill {
                    tokens: tokens.len(),
                },
                Scored::Last,
                tokens.len(),
            );
            (
                all,
                run(
                    (&model, model.config()),
                    &mut Sequence::new(model.state().unwrap()),
                    &tokens,
                    shape,
                )
                .0,
            )
        } else {
            let model = dense(&source, &config);
            let all = step(
                (&model, model.config()),
                &mut Sequence::new(model.state().unwrap()),
                &tokens,
            );
            let shape = (
                StepShape::Prefill {
                    tokens: tokens.len(),
                },
                Scored::Last,
                tokens.len(),
            );
            (
                all,
                run(
                    (&model, model.config()),
                    &mut Sequence::new(model.state().unwrap()),
                    &tokens,
                    shape,
                )
                .0,
            )
        };
        assert_eq!(
            bits(&last),
            bits(&all[(tokens.len() - 1) * vocab..]),
            "{kind}"
        );
    }
}

/// Every row of `matrix`, `rows` of `width`, as `f32`.
fn every_row(
    backend: Backend,
    matrix: &rheon_backend_cpu::Matrix,
    rows: usize,
    width: usize,
) -> Vec<f32> {
    let ids: Vec<u8> = (0..u32::try_from(rows).unwrap())
        .flat_map(u32::to_le_bytes)
        .collect();
    let mut out = backend
        .alloc(&rheon_core::TensorDesc::new(DType::F32, [rows, width]))
        .unwrap();
    let queue = backend.new_queue().unwrap();
    let mut batch = queue.batch();
    Embedding::<Dense>::embed(
        &backend,
        &mut batch,
        DType::F32,
        matrix,
        &Buffer::from_bytes(ids),
        &mut out,
    )
    .unwrap();
    queue.commit(batch).wait_host().unwrap();
    out.to_f32s()
}

#[test]
fn tables_in_shards_are_the_whole() {
    let source = source("moe");
    let backend = Backend::new();
    let loader = Loader {
        backend: &backend,
        format: &Dense,
        source: &*source,
    };
    let table = "model.layers.1.ple.ple_embedding";
    let shard = |i: usize| format!("{table}.ngram_embedding.shard_{i}");
    let shards: Vec<String> = (0..11).map(shard).collect();
    let rows = |matrix| every_row(backend, &matrix, 1032, 2);
    let whole = rows(loader.matrix(&format!("{table}.whole"), 1032, 2).unwrap());
    assert_eq!(rows(loader.joined(&shards, [1032, 2]).unwrap()), whole);
    // As names sort, `shard_10` after `shard_1`: other rows. And too few aren't the matrix.
    let mut sorted = shards.clone();
    sorted.sort();
    assert_ne!(sorted, shards);
    assert_ne!(rows(loader.joined(&sorted, [1032, 2]).unwrap()), whole);
    assert!(loader.joined(&shards[..10], [1032, 2]).is_err());
}

/// The fixture's tensors, each n-gram table whole as one `.weight`, its shards hidden.
struct Whole<'a>(&'a Safetensors<Vec<u8>>);

impl TensorSource for Whole<'_> {
    fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        if name.contains(".ngram_embedding.shard_") {
            return None;
        }
        match name.strip_suffix(".ngram_embedding.weight") {
            Some(table) => TensorSource::tensor(self.0, &format!("{table}.whole.weight")),
            None => TensorSource::tensor(self.0, name),
        }
    }

    fn raw(&self, name: &str) -> Option<(&str, &[usize], &[u8])> {
        TensorSource::raw(self.0, name)
    }
}

/// The model with experts of `config`, of `tensors`, its tables' rows gathered by the host from a made-up table if `from_host`; and
/// the names its opener was asked for, in order.
fn with_rows(
    source: &Source,
    tensors: &impl TensorSource,
    config: &Config,
    from_host: bool,
) -> (WithRows, Vec<Vec<String>>) {
    let asked = Mutex::new(Vec::new());
    let open = |names: &[String]| {
        asked.lock().unwrap().push(names.to_vec());
        HostRows::of(tensors, names)
    };
    let (backend, catalog, store) = every_expert(source, config).unwrap();
    let routed = |_: &Backend, _: &ExpertCatalog<Experts<Dense>>, _: &Resident<Backend>| Ok(OnHost);
    let held = (catalog, store);
    let model = load_with_rows(
        backend,
        config,
        &Dense,
        tensors,
        held,
        routed,
        from_host.then_some(&open),
    );
    (model.unwrap(), asked.into_inner().unwrap())
}

/// Stages of a step of one row, planned with `config`, that make ids of rows for the host or bind the rows it gathered.
fn host_stages(config: &Config) -> usize {
    let shape = StepShape::Decode { sequences: 1 };
    let plan = WithRows::plan(config, shape, &mut PlanCtx::new(&Backend::new())).unwrap();
    (plan.stages().iter())
        .filter(|stage| {
            matches!(
                stage.block,
                Block::TokenIds { .. } | Block::TokenRows { .. }
            )
        })
        .count()
}

/// Loaded from `tensors` with an opener, the model asks it for `names`, one list a layer of n-grams, takes rows from the host and gives
/// `want`; without one, it asks nothing, takes none and gives the same.
fn opened_as(source: &Source, tensors: &impl TensorSource, names: &[Vec<String>], want: &[u32]) {
    let (config, tokens) = (config("moe"), tokens(source));
    let (model, asked) = with_rows(source, tensors, &config, true);
    assert_eq!(asked, names);
    assert_eq!(host_stages(model.config()), 2 * names.len());
    let mut sequence = Sequence::new(model.state().unwrap());
    assert_eq!(
        bits(&step((&model, model.config()), &mut sequence, &tokens)),
        want
    );
    let (model, asked) = with_rows(source, tensors, &config, false);
    assert_eq!(asked, Vec::<Vec<String>>::new());
    assert_eq!(host_stages(model.config()), 0);
    let mut sequence = Sequence::new(model.state().unwrap());
    assert_eq!(
        bits(&step((&model, model.config()), &mut sequence, &tokens)),
        want
    );
}

#[test]
fn an_opener_is_asked_for_each_layers_tables_in_order_and_only_then_are_rows_the_hosts() {
    let source = source("moe");
    let config = config("moe");
    let memory = moe(&source, &config);
    assert_eq!(host_stages(memory.config()), 0);
    let mut sequence = Sequence::new(memory.state().unwrap());
    let want = bits(&step(
        (&memory, memory.config()),
        &mut sequence,
        &tokens(&source),
    ));
    let (prefix, _) = rheon_arch_qwen4::names(&*source).unwrap();
    let layers = &config.ngrams.as_ref().unwrap().layers;
    assert_ne!(layers.len(), 0);
    let table = |layer: usize| format!("{prefix}layers.{layer}.ple.ple_embedding.ngram_embedding");
    // In shards, in their order, not as names sort.
    let shards: Vec<Vec<String>> = (layers.iter())
        .map(|&l| {
            (0..11)
                .map(|i| format!("{}.shard_{i}.weight", table(l)))
                .collect()
        })
        .collect();
    opened_as(&source, &*source, &shards, &want);
    // Whole.
    let whole: Vec<Vec<String>> = (layers.iter())
        .map(|&l| vec![format!("{}.weight", table(l))])
        .collect();
    opened_as(&source, &Whole(&source), &whole, &want);
}

#[test]
fn last_rows_picked_after_the_last_mix_are_the_same() {
    let source = source("moe");
    let tokens = tokens(&source);
    let model = moe(&source, &config("moe"));
    let config = model.config();
    let all = step(
        (&model, config),
        &mut Sequence::new(model.state().unwrap()),
        &tokens,
    );
    // Picked from the merged rows before the head, as a pass may place it.
    let backend = Backend::new();
    let shape = StepShape::Prefill {
        tokens: tokens.len(),
    };
    let mut plan = <Moe as rheon_core::Architecture<Backend>>::plan(
        config,
        shape,
        &mut PlanCtx::new(&backend),
    )
    .unwrap();
    let at = plan
        .stages()
        .iter()
        .position(|s| s.block == Block::Head)
        .unwrap();
    let picks = plan.value(Block::LastRows.signature().outputs[0]);
    let head = &mut plan.stages_mut()[at];
    let rows = std::mem::replace(&mut head.inputs[0], picks);
    let origin = plan.stages()[at].origin;
    let stage = rheon_core::ir::Stage::new(
        Block::LastRows,
        rheon_core::ir::Lane::Gpu,
        vec![rows],
        vec![picks],
        Vec::new(),
        origin,
    );
    plan.stages_mut().insert(at, stage);
    let (cuts, lands) = model.cuts(&plan);
    let queue = backend.new_queue().unwrap();
    let mut sequence = Sequence::new(model.state().unwrap());
    let mut step = Step::new(&queue);
    step.stage(&mut sequence, tokens.len()).unwrap();
    let mut values = Bindings::new(&plan);
    let bytes = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
    values
        .bind(plan.inputs()[0], Bound::Buffer(Buffer::from_bytes(bytes)))
        .unwrap();
    let mut lands = lands.iter();
    step.encode_segmented(
        &queue,
        &plan,
        &Arch(&model),
        &mut values,
        &[&sequence],
        &cuts,
        |at, values| model.land(at, lands.next().unwrap(), values),
    )
    .unwrap();
    let done = step.submit(&queue).unwrap();
    done.done().wait_host().unwrap();
    done.finish(&mut [&mut sequence], &[tokens.len()]).unwrap();
    let bytes = values
        .buffer(plan.stages().last().unwrap().outputs[0])
        .unwrap()
        .to_bytes();
    let (t, _) = model.scores();
    let view = TensorView::new(
        rheon_core::TensorDesc::new(t, [bytes.len() / t.size_bytes()]),
        &bytes,
    )
    .unwrap();
    let vocab = config.vocab;
    assert_eq!(
        bits(&view.to_f32s().unwrap()),
        bits(&all[(tokens.len() - 1) * vocab..])
    );
}

/// The settings with experts, its layer that guesses on.
fn guessing_config() -> Config {
    let mut config = config("moe");
    config.guessing = true;
    config
}

/// A prompt chunk of `tokens`, which scores nothing.
fn prompt(
    model: &Moe,
    sequence: &mut Sequence<<Moe as rheon_core::Architecture<Backend>>::State, Backend>,
    tokens: &[u32],
) {
    let shape = StepShape::Prefill {
        tokens: tokens.len(),
    };
    let ran = guessing(
        (model, model.config()),
        sequence,
        tokens,
        (shape, Scored::Nothing, tokens.len()),
        Asked::default(),
    );
    assert_eq!(ran.commit.unwrap(), Commit::Truncated);
}

/// Decodes `tokens` from `from` on, but the last, a token a step, each read after its step as the prompt has it: the trunk's scores and
/// the guess of each step.
fn decode(
    model: &Moe,
    sequence: &mut Sequence<<Moe as rheon_core::Architecture<Backend>>::State, Backend>,
    tokens: &[u32],
    from: usize,
) -> (Vec<f32>, Vec<f32>) {
    let (mut scores, mut guesses) = (Vec::new(), Vec::new());
    for at in from..tokens.len() - 1 {
        let ran = guessing(
            (model, model.config()),
            sequence,
            &[tokens[at]],
            (StepShape::Decode { sequences: 1 }, Scored::Every, 1),
            Asked {
                next: Some((1, tokens[at + 1])),
                ..Asked::default()
            },
        );
        assert_eq!(ran.commit.unwrap(), Commit::Truncated);
        scores.extend(ran.scores);
        guesses.extend(ran.guess);
    }
    (scores, guesses)
}

/// The keys of the complete blocks of the index of the layer that guesses, as it keeps them.
fn pooled(
    model: &Moe,
    sequence: &Sequence<<Moe as rheon_core::Architecture<Backend>>::State, Backend>,
) -> Vec<f32> {
    let c = model.config();
    let state = c.layers.len() + c.ngrams.as_ref().map_or(0, |n| n.layers.len());
    let Some(KeptPaired::Pairs {
        inner: Or::Second((_, kept)),
        ..
    }) = sequence.state().kept(state)
    else {
        panic!("the pairs' state")
    };
    let index = c.index.unwrap().index;
    let width = index.dim * DType::BF16.size_bytes();
    let bytes: Vec<u8> = kept
        .pooled()
        .flat_map(
            |CacheRows {
                 buffer,
                 start,
                 rows,
             }| buffer.to_bytes()[start * width..(start + rows) * width].to_vec(),
        )
        .collect();
    let desc = rheon_core::TensorDesc::new(DType::BF16, [bytes.len() / 2]);
    TensorView::new(desc, &bytes).unwrap().to_f32s().unwrap()
}

#[test]
fn the_layer_that_guesses_is_the_authors() {
    let source = source("moe");
    let tokens = tokens(&source);
    let model = moe(&source, &guessing_config());
    let vocab = model.config().vocab;
    let mut sequence = Sequence::new(model.state().unwrap());
    let (_, guesses) = decode(&model, &mut sequence, &tokens, 0);
    let want = source.require("mtp.logits").unwrap().to_f32s().unwrap();
    // A layer past the trunk's four, each within 1/256 of a logit.
    let bound = 5.0 / 256.0;
    let far = off(&guesses, &want);
    assert!(far <= bound, "{far}");
    // The same picks, where the authors' best two are further apart than both could be off.
    let clear: Vec<_> = (want.chunks(vocab).enumerate())
        .filter(|(_, row)| {
            let mut sorted = row.to_vec();
            sorted.sort_by(|a, b| b.total_cmp(a));
            sorted[0] - sorted[1] > 2.0 * bound * sorted[0].abs().max(1.0)
        })
        .map(|(pair, _)| pair)
        .collect();
    // Most are: this model's logits are small.
    assert!(2 * clear.len() > want.len() / vocab, "{clear:?}");
    let (ours, theirs) = (picks(&guesses, vocab), picks(&want, vocab));
    for pair in clear {
        assert_eq!(ours[pair], theirs[pair], "{pair}");
    }
    // The blocks' keys turned a place past their first pair's, those starting at places 1 and 5 among them.
    let keys = pooled(&model, &sequence);
    let want = source.require("mtp.pooled").unwrap().to_f32s().unwrap();
    let far = off(&keys, &want);
    assert!(far <= 5.0 / 256.0, "{far}");
}

#[test]
fn guesses_after_a_prompt_in_pieces_are_those_of_decoding() {
    let source = source("moe");
    let tokens = tokens(&source);
    let model = moe(&source, &guessing_config());
    let vocab = model.config().vocab;
    let mut whole = Sequence::new(model.state().unwrap());
    let (scores, guesses) = decode(&model, &mut whole, &tokens, 0);
    // Cuts across the index's blocks of pairs, 3 and 4 among them; and a prompt of one token.
    for cuts in [&[3, 5, 11][..], &[1]] {
        let mut pieces = Sequence::new(model.state().unwrap());
        let mut start = 0;
        for &end in cuts {
            prompt(&model, &mut pieces, &tokens[start..end]);
            start = end;
        }
        let (rest, after) = decode(&model, &mut pieces, &tokens, start);
        assert_eq!(bits(&rest), bits(&scores[start * vocab..]), "{cuts:?}");
        assert_eq!(bits(&after), bits(&guesses[start * vocab..]), "{cuts:?}");
        assert_eq!(
            bits(&pooled(&model, &pieces)),
            bits(&pooled(&model, &whole))
        );
    }
}

#[test]
fn a_check_kept_in_part_and_a_fork_guess_as_never_guessed() {
    let source = source("moe");
    let tokens = tokens(&source);
    let model = moe(&source, &guessing_config());
    let vocab = model.config().vocab;
    let mut whole = Sequence::new(model.state().unwrap());
    let (_, guesses) = decode(&model, &mut whole, &tokens, 0);
    for kept in 1..=4 {
        let mut sequence = Sequence::new(model.state().unwrap());
        prompt(&model, &mut sequence, &tokens[..10]);
        // A check of four rows, those after the kept ones not the prompt's.
        let mut checked = tokens[10..14].to_vec();
        checked[kept..].iter_mut().for_each(|t| *t = (*t + 1) % 64);
        let next = tokens[10 + kept];
        let ran = guessing(
            (&model, model.config()),
            &mut sequence,
            &checked,
            (StepShape::Verify { draft: 3 }, Scored::Every, kept),
            Asked {
                next: Some((kept, next)),
                ..Asked::default()
            },
        );
        assert_eq!(ran.commit.unwrap(), Commit::Truncated);
        let at = 10 + kept - 1;
        assert_eq!(
            bits(&ran.guess),
            bits(&guesses[at * vocab..(at + 1) * vocab]),
            "{kept}"
        );
        let (_, rest) = decode(&model, &mut sequence, &tokens, 10 + kept);
        assert_eq!(bits(&rest), bits(&guesses[(10 + kept) * vocab..]), "{kept}");
        assert_eq!(
            bits(&pooled(&model, &sequence)),
            bits(&pooled(&model, &whole))
        );
    }
    // A fork past the index's budget, back to before another branch.
    let mut trunk = Sequence::new(model.state().unwrap());
    prompt(&model, &mut trunk, &tokens[..9]);
    let made = trunk.checkpoint();
    prompt(&model, &mut trunk, &[1, 2, 3]);
    let mut branch = Sequence::new(model.state().unwrap());
    branch.restore(made).ok().unwrap();
    let (_, rest) = decode(&model, &mut branch, &tokens, 9);
    assert_eq!(bits(&rest), bits(&guesses[9 * vocab..]));
}

#[test]
fn a_check_kept_other_than_it_decided_keeps_nothing() {
    let source = source("moe");
    let tokens = tokens(&source);
    let model = moe(&source, &guessing_config());
    let mut sequence = Sequence::new(model.state().unwrap());
    prompt(&model, &mut sequence, &tokens[..10]);
    let before = pooled(&model, &sequence);
    let ran = guessing(
        (&model, model.config()),
        &mut sequence,
        &tokens[10..14],
        (StepShape::Verify { draft: 3 }, Scored::Every, 3),
        Asked {
            next: Some((2, tokens[12])),
            ..Asked::default()
        },
    );
    assert!(ran.commit.is_err());
    assert_eq!(sequence.position(), 10);
    assert_eq!(bits(&pooled(&model, &sequence)), bits(&before));
}

#[test]
fn the_trunk_scores_the_same_with_the_layer_that_guesses_on_and_off() {
    let source = source("moe");
    let tokens = tokens(&source);
    let off = moe(&source, &config("moe"));
    let on = moe(&source, &guessing_config());
    let mut plain = Sequence::new(off.state().unwrap());
    let mut want = step((&off, off.config()), &mut plain, &tokens[..10]);
    for &token in &tokens[10..tokens.len() - 1] {
        want.extend(step((&off, off.config()), &mut plain, &[token]));
    }
    let mut guessed = Sequence::new(on.state().unwrap());
    let shape = StepShape::Prefill { tokens: 10 };
    let first = guessing(
        (&on, on.config()),
        &mut guessed,
        &tokens[..10],
        (shape, Scored::Every, 10),
        Asked::default(),
    );
    let (rest, _) = decode(&on, &mut guessed, &tokens, 10);
    assert_eq!(bits(&[first.scores, rest].concat()), bits(&want));
}

#[test]
fn sequences_that_decode_together_guess_as_each_alone() {
    let source = source("moe");
    let tokens = tokens(&source);
    let model = moe(&source, &guessing_config());
    let config = model.config();
    let vocab = config.vocab;
    let mut whole = Sequence::new(model.state().unwrap());
    let (_, guesses) = decode(&model, &mut whole, &tokens, 0);
    // One after a prompt, its last row waiting; one decoded, none waiting.
    let mut waiting = Sequence::new(model.state().unwrap());
    prompt(&model, &mut waiting, &tokens[..6]);
    let mut decoded = Sequence::new(model.state().unwrap());
    prompt(&model, &mut decoded, &tokens[..2]);
    decode(&model, &mut decoded, &tokens[..4], 2);
    let backend = Backend::new();
    let shape = StepShape::Decode { sequences: 2 };
    let plan = <Moe as rheon_core::Architecture<Backend>>::plan(
        config,
        shape,
        &mut PlanCtx::new(&backend),
    )
    .unwrap();
    let Some(Draft::Decided { after, .. }) = model.draft(&plan, false) else {
        panic!("a guess")
    };
    let read = [(&waiting, 6), (&decoded, 3)].map(|(sequence, at)| {
        model
            .decided_after(sequence.state(), &[tokens[at]], 1, tokens[at + 1])
            .unwrap()
    });
    let queue = backend.new_queue().unwrap();
    let mut step = Step::new(&queue);
    step.stage(&mut waiting, 1).unwrap();
    step.stage(&mut decoded, 1).unwrap();
    let mut values = Bindings::new(&plan);
    let upload =
        |tokens: &[u32]| Buffer::from_bytes(tokens.iter().flat_map(|t| t.to_le_bytes()).collect());
    values
        .bind(
            plan.inputs()[0],
            Bound::Buffer(upload(&[tokens[6], tokens[3]])),
        )
        .unwrap();
    values
        .bind(after, Bound::Buffer(upload(&read.concat())))
        .unwrap();
    let (cuts, lands) = model.cuts(&plan);
    let mut lands = lands.iter();
    step.encode_segmented(
        &queue,
        &plan,
        &Arch(&model),
        &mut values,
        &[&waiting, &decoded],
        &cuts,
        |at, values| model.land(at, lands.next().unwrap(), values),
    )
    .unwrap();
    let done = step.submit(&queue).unwrap();
    done.done().wait_host().unwrap();
    done.finish(&mut [&mut waiting, &mut decoded], &[1, 1])
        .unwrap();
    let guess = plan
        .stages()
        .iter()
        .filter(|stage| stage.block == Block::Head)
        .nth(1)
        .unwrap();
    let bytes = values.buffer(guess.outputs[0]).unwrap().to_bytes();
    let (t, _) = model.scores();
    let desc = rheon_core::TensorDesc::new(t, [bytes.len() / t.size_bytes()]);
    let both = TensorView::new(desc, &bytes).unwrap().to_f32s().unwrap();
    assert_eq!(bits(&both[..vocab]), bits(&guesses[6 * vocab..7 * vocab]));
    assert_eq!(bits(&both[vocab..]), bits(&guesses[3 * vocab..4 * vocab]));
    // And each goes on as alone.
    let (_, rest) = decode(&model, &mut waiting, &tokens, 7);
    assert_eq!(bits(&rest), bits(&guesses[7 * vocab..]));
}

#[test]
fn a_prompt_chunk_kept_in_part_waits_with_its_last_kept_row() {
    let source = source("moe");
    let tokens = tokens(&source);
    let model = moe(&source, &guessing_config());
    let vocab = model.config().vocab;
    let mut whole = Sequence::new(model.state().unwrap());
    let (_, guesses) = decode(&model, &mut whole, &tokens, 0);
    // Four rows staged as a check's are, two kept, after which one pair is.
    let mut sequence = Sequence::new(model.state().unwrap());
    let ran = guessing(
        (&model, model.config()),
        &mut sequence,
        &tokens[..4],
        (StepShape::Prefill { tokens: 4 }, Scored::Nothing, 2),
        Asked {
            after: Some(&tokens[1..2]),
            checked: true,
            ..Asked::default()
        },
    );
    assert_eq!(ran.commit.unwrap(), Commit::Truncated);
    let (_, rest) = decode(&model, &mut sequence, &tokens, 2);
    assert_eq!(bits(&rest), bits(&guesses[2 * vocab..]));
}

/// An engine over the model of `config`, reading prompts in chunks of 4.
fn chunked_engine(
    config: &Config,
) -> Engine<Backend, Moe, (), <Backend as rheon_core::Backend>::Queue> {
    let source = source("moe");
    let model = moe(&source, config);
    let (config, state) = (model.config().clone(), model.state().unwrap());
    let settings = EngineSettings {
        chunk: 4,
        ..EngineSettings::default()
    };
    let queue = Backend::new().new_queue().unwrap();
    Engine::new(
        Arc::new(Backend::new()),
        model,
        config,
        state,
        queue,
        (),
        settings,
        (),
    )
    .unwrap()
}

/// Reads `prompt` with `chooser`, and decodes `n` tokens with it.
fn choose_reply(
    engine: &mut impl TokenEngine,
    prompt: &[u32],
    chooser: &Chooser,
    n: usize,
) -> Vec<u32> {
    engine.read(prompt, chooser, &Limit::None).unwrap();
    (0..n)
        .map(|_| engine.decode(chooser, &Limit::None).unwrap().token)
        .collect()
}

#[test]
fn choices_on_the_device_are_the_host_s_in_a_model_that_guesses() {
    let source = source("moe");
    let prompt = &tokens(&source)[..10];
    let sampled = Chooser {
        mode: Mode::Sampled(Sampling {
            temperature: 0.8,
            top_k: Some(8),
            top_p: 0.9,
            min_p: 0.0,
            seed: 5,
        }),
        reply_from: prompt.len(),
        ..Chooser::greedy()
    };
    let penalized = Chooser {
        penalties: Penalties {
            frequency: 0.5,
            presence: 0.5,
        },
        ..sampled.clone()
    };
    // Prompts in chunks; with the layer that guesses, rounds decide in the step.
    for config in [config("moe"), guessing_config()] {
        for chooser in [&sampled, &penalized] {
            let want = choose_reply(&mut chunked_engine(&config), prompt, chooser, 8);
            let mut device = chunked_engine(&config).choosing(OnDevice);
            assert_eq!(
                choose_reply(&mut device, prompt, chooser, 8),
                want,
                "{chooser:?}"
            );
            assert_eq!(device.device_choices(), [8, 0]);
        }
    }
}

#[test]
fn the_scheduler_guesses_through_chunks_and_a_wrong_guess_as_by_hand() {
    type Engine =
        rheon_sched_single::Engine<Backend, Moe, (), <Backend as rheon_core::Backend>::Queue>;
    let engine = |config: &Config| -> Engine {
        let source = source("moe");
        let model = moe(&source, config);
        let (config, state) = (model.config().clone(), model.state().unwrap());
        let settings = rheon_sched_single::Settings {
            chunk: 4,
            ..rheon_sched_single::Settings::default()
        };
        let queue = Backend::new().new_queue().unwrap();
        Engine::new(
            Arc::new(Backend::new()),
            model,
            config,
            state,
            queue,
            (),
            settings,
            (),
        )
        .unwrap()
    };
    let source = source("moe");
    let prompt = &tokens(&source)[..10];
    let (mut plain, mut guessing) = (engine(&config("moe")), engine(&guessing_config()));
    // Each layer's route lands; guessing adds the guessing layer's and the host's decision of what a step keeps.
    let landings = |engine: &Engine, shape| engine.landings(shape, Scored::Every).unwrap();
    for shape in [
        StepShape::Decode { sequences: 1 },
        StepShape::Verify { draft: 1 },
    ] {
        assert_eq!(landings(&plain, shape), 4, "{shape:?}");
        assert_eq!(landings(&guessing, shape), 4 + 2, "{shape:?}");
    }
    plain.read(prompt).unwrap();
    guessing.read(prompt).unwrap();
    // Each round's guess, after the tokens read before it.
    let mut rounds = Vec::new();
    let (mut wrong, mut rejected) = (false, 0);
    while guessing.tokens().len() < 20 {
        match guessing.guess() {
            // Every other guess given wrong, so that a check keeps one row.
            Some(guess) if wrong => {
                let before = guessing.tokens().len();
                guessing.check(&[(guess + 1) % 64]).unwrap();
                // Unless the wrong guess is what the model picks after all, the check keeps its held row alone.
                rejected += usize::from(guessing.tokens().len() == before + 1);
            }
            _ => {
                guessing.decode().unwrap();
            }
        }
        wrong = !wrong;
        if let Some(guess) = guessing.guess() {
            rounds.push((guessing.tokens().len(), guess));
        }
    }
    assert!(rejected > 0);
    let read = guessing.tokens().to_vec();
    while plain.tokens().len() < read.len() {
        plain.decode().unwrap();
    }
    assert_eq!(&plain.tokens()[..read.len()], &read[..]);
    // As the model guesses decoding the same tokens one by one: after `at` tokens read and the one held, the guess of pair `at - 1`.
    let held = guessing.held().token().unwrap();
    let all = [&read[..], &[held]].concat();
    let model = moe(&source, &guessing_config());
    let vocab = model.config().vocab;
    let (_, guesses) = decode(&model, &mut Sequence::new(model.state().unwrap()), &all, 0);
    assert_ne!(rounds, []);
    for (at, guess) in rounds {
        let row = &guesses[(at - 1) * vocab..at * vocab];
        assert_eq!(guess, best_token(row.iter().copied()), "{at}");
    }
}

/// The moe fixture with its first n-gram layer's hash buffers as checkpoints keep them, each of `dtype` (of 4 bytes if `I32`, else of
/// 8), with `part`'s first value raised by one if it's given, and with a leading 1 in its shape if `reshaped`.
fn with_hash(config: &Config, dtype: &str, part: Option<&str>, reshaped: bool) -> Source {
    let bytes = fs::read(fixture("moe.safetensors")).unwrap();
    let n = usize::try_from(u64::from_le_bytes(bytes[..8].try_into().unwrap())).unwrap();
    let mut header: serde_json::Map<String, Value> =
        serde_json::from_slice(&bytes[8..8 + n]).unwrap();
    let mut data = bytes[8 + n..].to_vec();
    let (hash, _) = hash(config.ngrams.as_ref().unwrap(), config.vocab, 0).unwrap();
    let parts = [
        ("layer_multipliers", hash.multipliers),
        ("ngram_heads_vocab_sizes", hash.sizes),
        ("ngram_heads_offsets", hash.offsets),
    ];
    for (name, mut values) in parts {
        if part == Some(name) {
            values[0] += 1;
        }
        let start = data.len();
        if dtype == "I32" {
            data.extend(values.iter().flat_map(|v| v.to_le_bytes()[..4].to_vec()));
        } else {
            data.extend(values.iter().flat_map(|v| v.to_le_bytes()));
        }
        let shape = if reshaped {
            vec![1, values.len()]
        } else {
            vec![values.len()]
        };
        header.insert(
            format!("model.layers.1.ple.ple_embedding.{name}"),
            serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [start, data.len()]}),
        );
    }
    let mut header = serde_json::to_vec(&header).unwrap();
    header.resize(header.len().next_multiple_of(8), b' ');
    let mut out = (header.len() as u64).to_le_bytes().to_vec();
    out.extend(header);
    out.extend(data);
    Arc::new(Safetensors::parse(out).unwrap())
}

#[test]
fn hash_buffers_kept_in_a_checkpoint_must_be_the_settings() {
    let config = config("moe");
    loaded(&with_hash(&config, "I64", None, false), &config).unwrap();
    for part in [
        "layer_multipliers",
        "ngram_heads_vocab_sizes",
        "ngram_heads_offsets",
    ] {
        let Err(error) = loaded(&with_hash(&config, "I64", Some(part), false), &config) else {
            panic!("{part} unlike the settings loads");
        };
        assert!(error.to_string().contains(part), "{error}");
    }
    // Of another type, raw or a tensor's, or of another shape.
    for (dtype, reshaped, why) in [
        ("U64", false, "not I64"),
        ("I32", false, "not I64"),
        ("I64", true, "not ["),
    ] {
        let Err(error) = loaded(&with_hash(&config, dtype, None, reshaped), &config) else {
            panic!("buffers of {dtype}, reshaped {reshaped}, load");
        };
        assert!(error.to_string().contains(why), "{error}");
    }
}

/// The route finished as the host lands it.
type Packed = rheon_layers_moe::Packed<
    rheon_layers_moe::Softmax,
    rheon_layers_moe::Best,
    rheon_layers_moe::OfScores,
>;

/// The catalog of the made-up model with experts, as `config` has it, and a store of it with every expert loaded.
fn held_store(config: &Config) -> (Arc<ExpertCatalog<Experts<Dense>>>, Resident<Backend>) {
    let source = source("moe");
    let catalog = Arc::new(catalog(config, &Dense, &source).unwrap());
    let reader = SourceReader::new(Arc::clone(&catalog), Arc::clone(&source));
    let keys = catalog.layers().flat_map(|(layer, experts)| {
        (0..experts.count()).map(move |e| ExpertKey {
            layer,
            expert: u16::try_from(e).unwrap(),
        })
    });
    let store = Resident::load(&Backend::new(), &reader, keys).unwrap();
    (catalog, store)
}

/// The made-up model with experts, routed by [`Packed`], on rank 0 of `ranks`: those of its experts that `rule` gives other ranks run
/// there, each on a thread with its own store. Its picks for the prompt, then `more` tokens decoded; and how many requests each other
/// rank answered.
fn split(ranks: u16, rule: fn(ExpertKey) -> u16, more: usize) -> (Vec<u32>, Vec<usize>) {
    split_guessing(&config("moe"), (ranks, rule), more, |_| ())
}

/// The same, of `config`, telling the guesser that `guesses` makes of rank 0's store what each layer asked for and saw.
fn split_guessing<G: Guesses + 'static>(
    config: &Config,
    (ranks, rule): (u16, fn(ExpertKey) -> u16),
    more: usize,
    guesses: impl FnOnce(Arc<Resident<Backend>>) -> G,
) -> (Vec<u32>, Vec<usize>) {
    let (config, source) = (config.clone(), source("moe"));
    let tokens = tokens(&source);
    let (catalog, store) = held_store(&config);
    let layers: Vec<(u16, usize)> = catalog
        .layers()
        .map(|(layer, experts)| (layer, experts.count()))
        .collect();
    let placement = Placement::by_rule(0, layers, rule);
    let (links, servers): (BTreeMap<_, _>, Vec<_>) = (1..ranks)
        .map(|rank| {
            let (requester, link) = rheon_transport_inproc::link();
            let (catalog, store) = held_store(&config);
            let server = thread::spawn(move || {
                let backend = Backend::new();
                let queue = backend.new_queue().unwrap();
                rheon_parallel_expert::serve(&link, &backend, &queue, &catalog, &store).unwrap()
            });
            ((rank, requester), server)
        })
        .unzip();
    let backend = Arc::new(Backend::new());
    let store = Arc::new(store);
    let routed = |_: &_, _: &_, _: &_| Ok(OnHost);
    let model = load_routed::<_, _, _, _, Packed>(
        Arc::clone(&backend),
        &config,
        &Dense,
        &source,
        (catalog, Arc::clone(&store)),
        routed,
    )
    .unwrap();
    let guesses = guesses(Arc::clone(&store));
    let pass = ExpertParallel::new(Arc::clone(&backend), placement, links, store).guessing(guesses);
    let state = model.state().unwrap();
    let queue = backend.new_queue().unwrap();
    let mut engine = Engine::new(
        backend,
        model,
        config,
        state,
        queue,
        pass,
        EngineSettings::default(),
        (),
    )
    .unwrap();
    engine.read(&tokens).unwrap();
    let picks: Vec<u32> = (0..more).map(|_| engine.decode().unwrap()).collect();
    drop(engine);
    (
        picks,
        servers.into_iter().map(|s| s.join().unwrap()).collect(),
    )
}

#[test]
fn a_route_finished_on_the_device_split_over_ranks_gives_one_ranks_tokens() {
    let (want, _) = split(1, |_| 0, 6);
    for (ranks, rule) in [
        (2, (|key: ExpertKey| key.expert % 2) as fn(ExpertKey) -> u16),
        (3, |key| key.expert % 3),
        (2, |_| 1),
    ] {
        let (got, answered) = split(ranks, rule, 6);
        assert_eq!(got, want, "{ranks} ranks");
        assert!(
            answered.iter().all(|&n| n > 0),
            "{ranks} ranks: {answered:?}"
        );
    }
}

/// Each router of the made-up model on the host, ranking as its route does.
fn gates() -> BTreeMap<u16, Gate<Softmax, Best>> {
    let (config, source) = (config("moe"), source("moe"));
    let FeedKind::Experts { experts, .. } = config.feed else {
        panic!("a model without experts");
    };
    let (dtype, routers) = routers(&config, &Dense, &source).unwrap();
    let gate = |weight| Gate::new(weight, experts, dtype, Vec::new()).unwrap();
    routers
        .into_iter()
        .map(|(layer, weight)| (layer, gate(weight)))
        .collect()
}

/// What to guess: `counts` for the next layers, every expert of the next one from `many` rows, measuring rows that pick `measure`.
const fn far(counts: Vec<usize>, many: usize, measure: Option<usize>) -> Far {
    Far {
        counts,
        per_row: false,
        every_row: true,
        many,
        keep_late: true,
        measure,
    }
}

/// A guesser for `store` with `gates`, as `far` says, of the experts `owns` names.
fn lookahead<S: Score, P: Pick>(
    store: Arc<Resident<Backend>>,
    gates: BTreeMap<u16, Gate<S, P>>,
    far: Far,
    owns: impl Fn(ExpertKey) -> bool,
) -> Arc<Lookahead<Backend, Resident<Backend>>> {
    Arc::new(Lookahead::new(store, gates, far, owns).unwrap())
}

/// The made-up model's experts a layer, and how many a row picks.
fn experts_and_top() -> (usize, usize) {
    let FeedKind::Experts { experts, top, .. } = config("moe").feed else {
        panic!("a model without experts");
    };
    (experts, top)
}

/// A store of the made-up model with every expert loaded.
fn a_store() -> Arc<Resident<Backend>> {
    Arc::new(held_store(&config("moe")).1)
}

#[test]
fn experts_guessed_on_one_rank_change_no_tokens() {
    let (want, _) = split(1, |_| 0, 6);
    let (experts, top) = experts_and_top();
    for config in [config("moe"), guessing_config()] {
        let mut ours = None;
        let guessing = |store| {
            let guesses = lookahead(store, gates(), far(vec![experts, 2], 4, Some(top)), |_| {
                true
            });
            ours = Some(Arc::clone(&guesses));
            guesses
        };
        // With the layer that guesses too: its checks go on as the trunk alone.
        let (got, _) = split_guessing(&config, (1, |_| 0), 6, guessing);
        assert_eq!(got, want, "guessing {}", config.guessing);
        assert!(ours.unwrap().counts()[0] > 0);
    }
}

#[test]
fn a_guesser_of_nothing_only_splits() {
    let (want, _) = split(1, |_| 0, 6);
    let mut ours = None;
    let hooks = |store| {
        let guesses = lookahead(store, gates(), far(vec![0; 4], usize::MAX, None), |_| true);
        ours = Some(Arc::clone(&guesses));
        guesses
    };
    let (got, _) = split_guessing(&config("moe"), (1, |_| 0), 6, hooks);
    assert_eq!(got, want);
    assert_eq!(ours.unwrap().counts(), [0, 0]);
}

/// A layer, a row its router saw, and what that row picked.
type Pair = (u16, Vec<f32>, Vec<u16>);

/// What each layer's router saw and picked, row by row, on the rank that routes: a layer's picks come before its rows.
#[derive(Default)]
struct Heard {
    picked: Mutex<BTreeMap<u16, Vec<Vec<u16>>>>,
    pairs: Mutex<Vec<Pair>>,
}

impl Guesses for Heard {
    fn saw(&self, layer: u16, x: &[u8], dtype: DType, rows: usize) {
        let picked = self.picked.lock().unwrap().remove(&layer).unwrap();
        let width = x.len() / dtype.size_bytes() / rows;
        let view = TensorView::new(TensorDesc::new(dtype, [rows, width]), x).unwrap();
        let values = view.to_f32s().unwrap();
        let rows = values.chunks_exact(width).zip(picked);
        let mut pairs = self.pairs.lock().unwrap();
        pairs.extend(rows.map(|(row, picks)| (layer, row.to_vec(), picks)));
    }

    fn picked(&self, layer: u16, route: &Routing) {
        let rows = route.rows.iter().map(|row| row.ids.clone()).collect();
        self.picked.lock().unwrap().insert(layer, rows);
    }
}

/// Whether `row`'s `top`-th best logit of `weight` is clear of the next, by more than rounding to `bf16` can move it.
fn clear(weight: &[f32], row: &[f32], top: usize) -> bool {
    let mut logits: Vec<f64> = (weight.chunks_exact(row.len()))
        .map(|w| {
            w.iter()
                .zip(row)
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum()
        })
        .collect();
    logits.sort_by(|a, b| b.total_cmp(a));
    let (last, next) = (logits[top - 1], logits[top]);
    last - next > 4.0 * last.abs().max(next.abs()) / 128.0
}

#[test]
fn each_layers_gate_picks_what_its_route_picks() {
    let (_, top) = experts_and_top();
    let heard = Arc::new(Heard::default());
    let told = Arc::clone(&heard);
    split_guessing(&config("moe"), (1, |_| 0), 6, |_| told);
    let (config, source) = (config("moe"), source("moe"));
    let (_, matrices) = routers(&config, &Dense, &source).unwrap();
    let gates = gates();
    let pairs = heard.pairs.lock().unwrap();
    let mut checked = 0;
    for (layer, row, picks) in pairs.iter() {
        if !clear(&matrices[layer], row, top) {
            continue;
        }
        let mut guessed = gates[layer].best(row, top);
        let mut picks = picks.clone();
        guessed.sort_unstable();
        picks.sort_unstable();
        assert_eq!(guessed, picks, "layer {layer}");
        checked += 1;
    }
    assert!(checked * 2 > pairs.len(), "{checked} of {}", pairs.len());
}

/// One row of the made-up model's width, as a router sees it.
fn a_row() -> Vec<u8> {
    let hidden = config("moe").hidden;
    let values = (0..u16::try_from(hidden).unwrap()).map(|i| (f32::from(i) * 0.37).sin());
    values.flat_map(f32::to_le_bytes).collect()
}

/// `rows` rows of the made-up model's width.
fn rows(rows: usize) -> Vec<u8> {
    a_row().repeat(rows)
}

#[test]
fn a_layer_that_cant_be_guessed_is_passed_over() {
    let (experts, top) = experts_and_top();
    let mut gates = gates();
    // Layer 2 can't be guessed: layer 3 still is, from layer 0.
    gates.remove(&2);
    let guesses = lookahead(
        a_store(),
        gates,
        far(vec![experts; 3], 4, Some(top)),
        |_| true,
    );
    guesses.saw(0, &a_row(), DType::F32, 1);
    // Once the guesser has dealt with everything before.
    guesses.accuracy();
    let held = |layer| guesses.holds(ExpertKey { layer, expert: 0 });
    assert_eq!([held(1), held(2), held(3)], [true, false, true]);
}

#[test]
fn a_prompt_reads_the_nearest_layer_with_a_router() {
    let mut gates = gates();
    gates.remove(&1);
    let guesses = lookahead(a_store(), gates, far(vec![1; 3], 4, None), |_| true);
    guesses.saw(0, &rows(4), DType::F32, 4);
    let (experts, _) = experts_and_top();
    let held = |expert| guesses.holds(ExpertKey { layer: 2, expert });
    assert!((0..u16::try_from(experts).unwrap()).all(held));
}

#[test]
fn routes_by_token_guess_nothing() {
    let (config, source) = (config("moe"), source("moe"));
    let (experts, top) = experts_and_top();
    let (dtype, routers) = routers(&config, &Dense, &source).unwrap();
    let table: Vec<u16> = (0..u16::try_from(experts).unwrap()).collect();
    let gates: BTreeMap<u16, Gate<Raw, Table>> = (routers.into_iter())
        .map(|(layer, weight)| {
            (
                layer,
                Gate::new(weight, experts, dtype, table.clone()).unwrap(),
            )
        })
        .collect();
    let guesses = lookahead(
        a_store(),
        gates,
        far(vec![experts; 2], 4, Some(top)),
        |_| true,
    );
    // A prompt and a decoded row.
    guesses.saw(0, &rows(4), DType::F32, 4);
    guesses.saw(0, &a_row(), DType::F32, 1);
    guesses.accuracy();
    assert_eq!(guesses.counts(), [0, 0]);
}

#[test]
fn a_nearer_guess_of_nothing_keeps_what_a_farther_one_holds() {
    let (experts, top) = experts_and_top();
    // Layer 1's row ranks this expert of layer 2 best; another rank runs it.
    let theirs = gates()[&2].best(&rows_of(&a_row()), 1)[0];
    let owns = move |key: ExpertKey| key.layer != 2 || key.expert != theirs;
    for counts in [vec![0, experts], vec![1, experts]] {
        let guesses = lookahead(a_store(), gates(), far(counts.clone(), 4, Some(top)), owns);
        // Layer 2's experts, guessed from layer 0; then, from layer 1, none of it, or only one this rank doesn't run.
        guesses.saw(0, &a_row(), DType::F32, 1);
        guesses.accuracy();
        guesses.asked(1);
        guesses.saw(1, &a_row(), DType::F32, 1);
        guesses.accuracy();
        let mine = u16::from(theirs == 0);
        assert!(
            guesses.holds(ExpertKey {
                layer: 2,
                expert: mine
            }),
            "{counts:?}"
        );
        assert!(
            guesses.holds(ExpertKey {
                layer: 3,
                expert: 0
            }),
            "{counts:?}"
        );
    }
}

/// The values of a row's bytes.
fn rows_of(x: &[u8]) -> Vec<f32> {
    let (values, _) = x.as_chunks::<4>();
    values.iter().map(|&b| f32::from_le_bytes(b)).collect()
}

/// Every layer's routed experts run as stored, whatever the step: as the decoder plans them.
#[test]
fn routed_experts_run_stored() {
    let config = config("moe");
    for layer in 0..4 {
        let all = ExpertArithmetic::<Experts<Dense>>::expert_arithmetic(&config, layer);
        assert_eq!(all, [RecordArithmetic::default()]);
    }
}

#[test]
fn every_trained_trunk_stage_of_a_prompt_has_a_backward_and_the_guessing_layer_none() {
    let backend = Backend::new();
    let config = guessing_config();
    let mut one = None;
    for ranks in [1_u16, 2, 3] {
        let shape = StepShape::Prefill { tokens: 4 };
        let mut plan = <Moe as rheon_core::Architecture<Backend>>::plan(
            &config,
            shape,
            &mut PlanCtx::new(&backend),
        )
        .unwrap();
        // Where the layer that guesses begins.
        let draft = plan
            .stages()
            .iter()
            .find(|s| matches!(s.block, Block::DraftInput { .. }))
            .map(|s| s.origin)
            .expect("a prompt's plan writes the guessing layer's states");
        let uses: Vec<_> = plan
            .stages()
            .iter()
            .enumerate()
            .filter_map(|(at, s)| match s.block {
                Block::Attention { sublayer } | Block::FeedForward { sublayer, .. } => {
                    Some((at, ParamUse::Part(sublayer)))
                }
                Block::Moe { layer, .. } => Some((at, ParamUse::Experts(layer))),
                _ => None,
            })
            .collect();
        let mut trunk = BTreeSet::new();
        for (at, used) in uses {
            plan.train(at, [used]).unwrap();
            let origin = plan.stages()[at].origin;
            if origin < draft {
                trunk.insert(origin);
            }
        }
        if ranks > 1 {
            let layers = plan.stages().iter().filter_map(|s| match s.block {
                Block::Moe { layer, .. } => Some((layer, (0..4).map(|e| e % ranks).collect())),
                _ => None,
            });
            let placement = Placement::new(0, layers.collect());
            let links = (1..ranks)
                .map(|rank| (rank, rheon_transport_inproc::link().0))
                .collect();
            let pass: ExpertParallel<
                Backend,
                Experts<Dense>,
                rheon_transport_inproc::Requester,
                (),
            > = ExpertParallel::new(Arc::new(Backend::new()), placement, links, ());
            rheon_plan::Pass::run(&pass, &mut plan).unwrap();
        }
        // The trunk's head scores; the layer that guesses has no seed here.
        let head = plan
            .stages()
            .iter()
            .find(|s| s.block == Block::Head && s.origin < draft)
            .unwrap();
        let seeds = Seeds {
            values: head.outputs.clone(),
            ..Seeds::default()
        };
        let derived = backward(&plan, &seeds).unwrap();
        let with_back: BTreeSet<_> = derived
            .plan
            .stages()
            .iter()
            .filter(|s| matches!(s.block, Block::Back(_)))
            .map(|s| s.origin)
            .collect();
        assert!(
            trunk.is_subset(&with_back),
            "{ranks} ranks: {trunk:?} not in {with_back:?}"
        );
        assert!(
            with_back.iter().all(|&o| o < draft),
            "{ranks} ranks: a backward of the guessing layer"
        );
        // Each value's gradient sums the same contributions, in the same order, on every count of ranks.
        let each = sums(&derived);
        match &one {
            None => one = Some(each),
            Some(one) => assert_eq!(&each, one, "{ranks} ranks"),
        }
    }
}
/// For each forward value with a gradient in `derived`, the places of its contributions, in the order they are added.
fn sums(
    derived: &rheon_core::ir::Backward<Backend>,
) -> BTreeMap<rheon_core::ir::ValueId, Vec<u32>> {
    let stages = derived.plan.stages();
    let made = |v| {
        stages
            .iter()
            .find(|s| s.outputs.contains(&v))
            .map_or(u32::MAX, |s| s.origin)
    };
    let sums = derived.gradients.iter().map(|&(forward, gradient)| {
        let places = match stages.iter().find(|s| s.outputs == [gradient]) {
            Some(sum) if matches!(sum.block, Block::GradSum { .. }) => {
                sum.inputs.iter().map(|&v| made(v)).collect()
            }
            _ => vec![made(gradient)],
        };
        (forward, places)
    });
    sums.collect()
}
