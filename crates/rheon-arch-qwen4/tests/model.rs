//! Made-up Qwen4s against their authors' public code: `fixtures/generate.py` records the logits of each first part of their layers. One
//! with experts (`qwen4_moe`, read also as `qwen4_exp`) and n-grams before two layers, one dense (`qwen4`); each of three layers of gated
//! delta attention and one of indexed attention, past its budget.

use std::{
    assert_matches,
    cell::Cell,
    fs, io,
    sync::{Arc, Mutex, PoisonError},
    thread,
    time::{Duration, Instant},
};

use rheon_arch_qwen4::{
    Config, Experts, FeedKind, LayerKind, Qwen4Choices, Route, hash, names, spec,
};
use rheon_arch_qwen35::Route as Parted;
use rheon_backend_cpu::{Backend, Buffer};
use rheon_core::{
    Architecture as _, Backend as _, CacheRows, Commit, Completion as _, DType, Dense, Draft,
    Drive, Error, ExpertArithmetic, GatherRows, Queue as _, RecordArithmetic, Result, Sequence,
    Step, TableRows, TensorSource, TensorView, best_token,
    capability::ExactOn,
    ir::{Bindings, Block, Bound, PlanCtx, Scored, StepShape},
    lower::Arch,
};
use rheon_decoder::{
    Work,
    spec::{ComparedChoices, Declaration, OpenTables, Running, Spec},
};
use rheon_layers::{
    base::{Embedding, Loader},
    moe::OnHost,
};
use rheon_states::{KeptPaired, Or};
use rheon_weights_safetensors::Safetensors;
use serde_json::Value;

use rheon::decoder::spec::TokenLoadError;
use rheon_testing::cause;
use rheon_testing::host::{Copied, HostRows};

/// Failure produced by this test fixture.
#[derive(Debug, thiserror::Error)]
enum FixtureError {
    /// The requested rows are unavailable.
    #[error("rows asked for while failing")]
    Rows,
}

/// The model with experts, its tables' rows the host's if it was loaded so.
type WithRows = Moe<Backend, HostRows>;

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

use crate::common::{
    self, Asked, Moe, Plain, Routing, Source, bits, config, dense_on, document, encode, fixture,
    guessing, guessing_config, loaded, moe, off, resident, resolved, routed, run, source, tokens,
};

fn dense(source: &Source, config: &Config) -> Plain {
    dense_on(&Arc::new(Backend::new()), config, &**source).unwrap()
}

/// The shape of a step of `tokens` of one sequence: a decode of one, else a prompt.
const fn shape_of(tokens: &[u32]) -> StepShape {
    if tokens.len() == 1 {
        StepShape::Decode { sequences: 1 }
    } else {
        StepShape::Prefill {
            tokens: tokens.len(),
        }
    }
}

/// The scores of every row of `tokens`, read as one step.
fn step<A: Drive<Backend>>(
    model: (&A, &A::Config),
    sequence: &mut Sequence<A::State, Backend>,
    tokens: &[u32],
) -> Vec<f32> {
    let shape = shape_of(tokens);
    run(
        model,
        sequence,
        tokens,
        (shape, Scored::Every, tokens.len()),
    )
    .0
}

/// Each row's best token, as the engine picks it.
fn picks(scores: &[f32], vocab: usize) -> Vec<u32> {
    scores
        .chunks(vocab)
        .map(|row| best_token(row.iter().copied()))
        .collect()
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
fn a_model_of_gated_delta_alone_needs_no_index() {
    let source = source("dense");
    let tokens = tokens(&source);
    let indexed = cut(config("dense"), 3);
    assert!(!indexed.layers.contains(&LayerKind::Indexed));
    let mut alone = indexed.clone();
    alone.index = None;

    let scores = |config: &Config| {
        let model = dense(&source, config);
        let mut sequence = Sequence::new(model.state().unwrap());
        step((&model, model.config()), &mut sequence, &tokens)
    };
    assert_eq!(bits(&scores(&alone)), bits(&scores(&indexed)));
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
fn routed_experts_are_stacked_and_other_feeds_apart() {
    // Every layer's part of routed experts, then the layer that guesses', each stacked as described.
    let (moe_source, guessing) = (source("moe"), guessing_config());
    let resolved = resolved::<Routing, _>(&guessing, &Dense, &*moe_source).unwrap();
    let experts = resolved.experts().unwrap();
    let keys: Vec<u16> = experts.iter().map(|(names, _)| names.layer).collect();
    let trunk = u16::try_from(guessing.layers.len()).unwrap();
    assert_eq!(keys, (0..=trunk).collect::<Vec<_>>());
    for (names, params) in &experts {
        assert!(params.stacked, "{}", names.layer);
    }

    // The shared experts beside them, and the dense model's feeds, apart.
    let model = moe(&moe_source, &config("moe"));
    let shared: Vec<bool> = (model.loaded().parts.iter())
        .filter_map(|part| match &part.work {
            Work::Experts(_, Some((params, _))) => Some(params.feed.stacked),
            _ => None,
        })
        .collect();
    let dense_model = dense(&source("dense"), &config("dense"));
    let feeds: Vec<bool> = (dense_model.loaded().parts.iter())
        .filter_map(|part| match &part.work {
            Work::Feed((params, _)) => Some(params.stacked),
            _ => None,
        })
        .collect();
    for apart in [shared, feeds] {
        assert!(!apart.is_empty() && apart.iter().all(|&stacked| !stacked));
    }
}

/// The bits of every row's scores of `tokens` read by `model` whole, and in pieces then decoded, from states that `start` makes.
fn whole_and_in_pieces<A: Drive<Backend>>(
    model: (&A, &A::Config),
    start: impl Fn(&A) -> A::State,
    tokens: &[u32],
) -> [Vec<u32>; 2] {
    let all = step(model, &mut Sequence::new(start(model.0)), tokens);
    let mut pieces = Sequence::new(start(model.0));
    // Cuts inside blocks of the index, and on and beside end tokens (at 7, 8 and 15).
    let mut parts = step(model, &mut pieces, &tokens[..5]);
    parts.extend(step(model, &mut pieces, &tokens[5..8]));
    parts.extend(step(model, &mut pieces, &tokens[8..15]));
    for &token in &tokens[15..] {
        parts.extend(step(model, &mut pieces, &[token]));
    }
    [bits(&all), bits(&parts)]
}

#[test]
fn a_prompt_in_pieces_then_decoding_is_the_whole() {
    let source = source("moe");
    let model = moe(&source, &config("moe"));
    let start = |model: &Moe| model.state().unwrap();
    let [all, parts] = whole_and_in_pieces((&model, model.config()), start, &tokens(&source));
    assert_eq!(parts, all);
}

#[test]
fn a_dense_prompt_in_pieces_then_decoding_is_the_whole() {
    fn exact<A: ExactOn<Backend>>(_: &A) {}
    let source = source("dense");
    let model = dense(&source, &config("dense"));
    exact(&model);
    let start = |model: &Plain| model.state().unwrap();
    let [all, parts] = whole_and_in_pieces((&model, model.config()), start, &tokens(&source));
    assert_eq!(parts, all);
}

#[test]
fn a_check_kept_in_part_and_a_branch_go_on_as_never_guessed() {
    let source = source("moe");
    let tokens = tokens(&source);
    let model = moe(&source, &config("moe"));
    let vocab = config("moe").vocab;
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
    let backend = Arc::new(Backend::new());
    let held = resident(&*backend, config, source).unwrap();
    let open = from_host.then_some(&open);
    let model =
        routed::<Parted, OnHost, _, _, _, _>(backend, config, (&Dense, tensors), held, &open);
    (model.unwrap(), asked.into_inner().unwrap())
}

/// Stages of a step of one row, planned with `config`, that make ids of rows for the host or bind the rows it gathered.
fn host_stages(config: &Running<Routing>) -> usize {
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

/// Where gathers of [`Failing`] rows fail.
#[derive(Clone, Copy, Debug)]
enum Fails {
    /// When asked for.
    Asked,
    /// When waited for, as a read that failed does.
    Read,
}

/// A layer's rows as the host gathers them, whose gathers fail where `fails` says, while it says.
struct Failing {
    /// The rows.
    rows: HostRows,
    /// Where gathers fail, if they do.
    fails: Arc<Mutex<Option<Fails>>>,
}

/// A gather of [`Failing`] rows.
enum FailingGather {
    /// Of rows, while gathers don't fail.
    Rows(Copied),
    /// One whose read failed.
    Fails,
}

impl TableRows for Failing {
    type Gather = FailingGather;

    fn rows(&self) -> u64 {
        self.rows.rows()
    }

    fn values(&self) -> (DType, usize) {
        self.rows.values()
    }

    fn gather(&self, ids: &[u64]) -> Result<FailingGather> {
        match *self.fails.lock().unwrap_or_else(PoisonError::into_inner) {
            Some(Fails::Asked) => Err(Error::capability(FixtureError::Rows)),
            Some(Fails::Read) => Ok(FailingGather::Fails),
            None => self.rows.gather(ids).map(FailingGather::Rows),
        }
    }
}

impl GatherRows for FailingGather {
    fn finish(self, out: &mut [u8]) -> Result<()> {
        match self {
            Self::Rows(rows) => rows.finish(out),
            Self::Fails => Err(Error::Io(io::Error::other("a read of rows failed"))),
        }
    }
}

/// Encodes a step of `tokens` after `sequence`'s, which fails; its error. The step is dropped unsubmitted, and the batches it committed
/// before it failed are waited for, a minute at most.
fn failed_step<A: Drive<Backend>>(
    model: (&A, &A::Config),
    sequence: &mut Sequence<A::State, Backend>,
    tokens: &[u32],
) -> Error {
    let shape = (shape_of(tokens), Scored::Every);
    let Err(error) = encode(model, sequence, tokens, shape, Asked::default()) else {
        panic!("a step whose rows fail encoded");
    };

    let waited = Instant::now();
    while sequence.is_busy() {
        assert!(
            waited.elapsed() < Duration::from_mins(1),
            "a failed step's batches unresolved"
        );
        thread::yield_now();
    }
    error
}

#[test]
fn a_step_whose_rows_fail_to_be_read_publishes_nothing() {
    let source = source("moe");
    let (config, tokens) = (config("moe"), tokens(&source));
    let fails = Arc::new(Mutex::new(None));
    let open = |names: &[String]| {
        let rows = HostRows::of(&*source, names)?;
        let fails = Arc::clone(&fails);
        Ok(Failing { rows, fails })
    };
    let backend = Arc::new(Backend::new());
    let held = resident(&*backend, &config, &source).unwrap();
    let tensors = (&Dense, &*source);
    let model =
        routed::<Parted, OnHost, _, _, _, _>(backend, &config, tensors, held, &open).unwrap();
    let at_hand = (&model, model.config());

    // The scores of a prompt, then of decoding a token at a time.
    let prompt = 9;
    let mut straight = Sequence::new(model.state().unwrap());
    let mut want = step(at_hand, &mut straight, &tokens[..prompt]);
    for &token in &tokens[prompt..prompt + 2] {
        want.extend(step(at_hand, &mut straight, &[token]));
    }

    // Each step fails, its rows asked for or read, once, before it runs: the sequence is where it was, and goes on as if it hadn't.
    for failing in [Fails::Asked, Fails::Read] {
        let mut sequence = Sequence::new(model.state().unwrap());
        let mut got = Vec::new();
        let mut at = 0;
        for length in [prompt, 1, 1] {
            let rows = &tokens[at..at + length];
            *fails.lock().unwrap() = Some(failing);
            let error = failed_step(at_hand, &mut sequence, rows);
            match failing {
                Fails::Asked => assert_matches!(error, Error::Capability(_), "{at}"),
                Fails::Read => assert_matches!(error, Error::Io(_), "{at}"),
            }
            assert_eq!(sequence.position(), at, "{failing:?} at {at}");
            *fails.lock().unwrap() = None;
            got.extend(step(at_hand, &mut sequence, rows));
            at += length;
        }
        assert_eq!(bits(&got), bits(&want), "{failing:?}");
    }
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
    let prefix = rheon_arch_qwen4::names::<Dense>(&*source).unwrap().prefix;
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

/// Opens the first table it is asked for as rows the host gathers of `tensors`, and reads the others into memory.
struct FirstOnly<'a, T> {
    tensors: &'a T,
    asked: Cell<usize>,
}

impl<T: TensorSource> OpenTables for FirstOnly<'_, T> {
    type Rows = HostRows;

    fn open(&self, names: &[String]) -> Result<Option<HostRows>> {
        let first = self.asked.replace(self.asked.get() + 1) == 0;
        first.then(|| HostRows::of(self.tensors, names)).transpose()
    }
}

/// The model with experts of `config` of `tensors`, its experts of `source`, the first table it asks for gathered by the host and the
/// others in memory: whether each of its n-gram parts' rows are the host's, in order, the stages that make or bind them, and its scores
/// of the fixture's tokens.
fn mixed(
    source: &Source,
    tensors: &impl TensorSource,
    config: &Config,
) -> (Vec<bool>, usize, Vec<u32>) {
    let backend = Arc::new(Backend::new());
    let held = resident(&*backend, config, source).unwrap();
    let open = FirstOnly {
        tensors,
        asked: Cell::new(0),
    };
    let model: WithRows =
        routed::<Parted, OnHost, _, _, _, _>(backend, config, (&Dense, tensors), held, &open)
            .unwrap();
    let layout = model.config().resolved().layout();
    let tokens_parts = (layout.iter().enumerate())
        .filter(|(_, work)| matches!(work, Work::Tokens(_)))
        .map(|(at, _)| model.config().rows_from_host(u16::try_from(at).unwrap()));
    let mut sequence = Sequence::new(model.state().unwrap());
    let scores = bits(&step(
        (&model, model.config()),
        &mut sequence,
        &tokens(source),
    ));
    (tokens_parts.collect(), host_stages(model.config()), scores)
}

/// The fixture's tensors, the n-grams of two layers swapped: each is read for the other's place among them, when they are listed the
/// other way round.
struct Swapped<'a>(&'a Safetensors<Vec<u8>>, [String; 2]);

impl Swapped<'_> {
    /// The fixture's name of what `name` reads.
    fn of(&self, name: &str) -> String {
        let [a, b] = &self.1;
        match (name.strip_prefix(a.as_str()), name.strip_prefix(b.as_str())) {
            (Some(rest), _) => format!("{b}{rest}"),
            (_, Some(rest)) => format!("{a}{rest}"),
            _ => name.into(),
        }
    }
}

impl TensorSource for Swapped<'_> {
    fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        TensorSource::tensor(self.0, &self.of(name))
    }

    fn raw(&self, name: &str) -> Option<(&str, &[usize], &[u8])> {
        TensorSource::raw(self.0, &self.of(name))
    }
}

#[test]
fn an_opener_may_take_one_layers_rows_from_the_host_and_read_anothers_into_memory() {
    let source = source("moe");
    let mut config = config("moe");
    let layers = config.ngrams.as_ref().unwrap().layers.clone();
    let ple = |layer: usize| format!("model.layers.{layer}.ple.");

    // The first in the model's order reads the host's rows, the second its tables in memory, whose ids and rows are planned alone; and
    // its scores are those of all its tables in memory. The same with the layers listed the other way round, each read for its place.
    let tensors = &*source;
    let swapped = Swapped(&source, [ple(layers[0]), ple(layers[1])]);
    for reversed in [false, true] {
        if reversed {
            config.ngrams.as_mut().unwrap().layers.reverse();
        }
        let (hosted, stages, scores) = if reversed {
            mixed(&source, &swapped, &config)
        } else {
            mixed(&source, tensors, &config)
        };
        let memory = if reversed {
            with_rows(&source, &swapped, &config, false).0
        } else {
            with_rows(&source, tensors, &config, false).0
        };
        let mut sequence = Sequence::new(memory.state().unwrap());
        let want = bits(&step(
            (&memory, memory.config()),
            &mut sequence,
            &tokens(&source),
        ));
        assert_eq!(
            (hosted, stages),
            (vec![true, false], 2),
            "reversed: {reversed}"
        );
        assert_eq!(scores, want, "reversed: {reversed}");
    }
}

/// `spec` as ranks compare it.
fn compared<C: ComparedChoices>(spec: Spec<C>) -> Value {
    C::compared(&spec.resolve().unwrap())
}

/// Ranks agree on Qwen4's spec as choices that run its experts otherwise make it, and not as choices that route its rows otherwise.
#[test]
fn ranks_agree_on_choices_that_run_experts_otherwise_but_not_on_another_route() {
    let config = config("moe");
    let home = names::<Dense>(&*source("moe")).unwrap();
    let preset = || spec::<Qwen4Choices>(&config, home).unwrap();

    let on_host = preset().chosen::<Qwen4Choices<Route, OnHost>>();
    assert_eq!(compared(on_host), compared(preset()));

    let parted = preset().chosen::<Routing>();
    assert_ne!(compared(parted), compared(preset()));
}

/// N-grams listed twice before one layer, as a config given in code may, declare one part there, the first's, and the layers after
/// still have theirs, each of the hash of its place in the list.
#[test]
fn n_grams_listed_twice_before_a_layer_are_declared_once() {
    let mut config = config("moe");
    let n = config.ngrams.as_mut().unwrap();
    let [first, second] = n.layers[..] else {
        panic!("n-grams before two layers")
    };
    n.layers = vec![first, first, second];
    config.validate().unwrap();

    let spec = spec::<Routing>(&config, names::<Dense>(&*source("moe")).unwrap()).unwrap();
    let hashes: Vec<_> = (spec.declarations().iter())
        .filter_map(|declaration| match declaration {
            Declaration::Tokens(declared) => Some(declared.piece.hash.clone()),
            _ => None,
        })
        .collect();
    let n = config.ngrams.as_ref().unwrap();
    let hash_at = |at| hash(n, config.vocab, at).unwrap().0;
    assert_eq!(hashes, [hash_at(0), hash_at(2)]);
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
    let picks = plan.value(Block::LastRows { mix: false }.signature().outputs[0]);
    let head = &mut plan.stages_mut()[at];
    let rows = std::mem::replace(&mut head.inputs[0], picks);
    let origin = plan.stages()[at].origin;
    let stage = rheon_core::ir::Stage::new(
        Block::LastRows { mix: false },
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
    let vocab = common::config("moe").vocab;
    assert_eq!(
        bits(&view.to_f32s().unwrap()),
        bits(&all[(tokens.len() - 1) * vocab..])
    );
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
    // The state of the pairs, which the layer that guesses' mixer writes.
    let draft = model.config().resolved().draft().unwrap().layout();
    let Work::TokenMixer(uses) = &draft.parts[0] else {
        panic!("the layer that guesses' mixer")
    };
    let state = usize::from(uses.states[0].state);
    let Some(KeptPaired::Pairs {
        inner: Or::First(Or::Second((_, kept))),
        ..
    }) = sequence.state().kept(state)
    else {
        panic!("the pairs' state")
    };
    let index = guessing_config().index.unwrap().index;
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
    let vocab = guessing_config().vocab;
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
    let vocab = guessing_config().vocab;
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
    let vocab = guessing_config().vocab;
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
    let vocab = guessing_config().vocab;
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
    // Each router reads its experts' own rows, of the type its model says: a guesser is shown them with no operand of their own,
    // so no value lives longer for it.
    for moe in (plan.stages().iter()).filter(|s| matches!(s.block, Block::Moe { .. })) {
        let router = &plan.stages()[plan.producer(moe.inputs[1]).unwrap()];
        assert_matches!(router.block, Block::Router { rows: Some(_), .. });
        assert_eq!(router.inputs[0], moe.inputs[0]);
    }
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
    let vocab = guessing_config().vocab;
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
        std::assert_matches!(cause(&error), TokenLoadError::Hash { name, .. } if name.ends_with(part));
    }
    // Of another type, raw or a tensor's, or of another shape.
    let failure = |dtype, reshaped| {
        loaded(&with_hash(&config, dtype, None, reshaped), &config)
            .map(drop)
            .unwrap_err()
    };
    std::assert_matches!(cause(&failure("U64", false)), TokenLoadError::Raw { .. });
    std::assert_matches!(
        cause(&failure("I32", false)),
        TokenLoadError::Element { .. }
    );
    std::assert_matches!(cause(&failure("I64", true)), TokenLoadError::Length { .. });
}

/// Every layer's routed experts run as stored, whatever the step: as the decoder plans them, of the spec.
#[test]
fn routed_experts_run_stored() {
    let resolved = resolved::<Routing, _>(&config("moe"), &Dense, &*source("moe")).unwrap();
    for layer in 0..4 {
        let all = ExpertArithmetic::<Experts<Dense>>::expert_arithmetic(&resolved, layer);
        assert_eq!(all, [RecordArithmetic::default()]);
    }
}
