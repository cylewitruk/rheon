//! A cut of DeepSeek-V4.1's checkpoint (`cut.py`) through the builder, against the authors' code run on the same cut
//! (`cut_reference.py`, its default run: its sums added as rheon's CPU adds them), teacher-forced, each prompt read in one
//! prefill as the engine reads it, in chunks. Three comparisons, each its own test:
//!
//! 1. rheon's CPU against the reference: every row's logits within `E` of the reference's, and each layer's candidate blocks, picks,
//!    experts and their weights within their bounds, all calibrated on a prompt apart and frozen in a file before the checked prompts
//!    are compared. `E` is a coefficient times the row's largest reference logit in magnitude, the coefficient twice what the
//!    calibrating prompt measures and at least [`TARGET`], as the weights' is at least [`WEIGHTS_ROUNDED`].
//!
//!    The read follows the reference's selections: where a row selects otherwise (blocks, entries or experts), which the score-error
//!    rule must allow (an exact tie, where its bound is 0), it goes on with the reference's, so that one tie doesn't hide what
//!    comes after it. An index attends with its own picks inside its stage, so its output at such a row is taken from the
//!    reference too, and the reference's attention, run on the same inputs with rheon's picks, must give rheon's output there
//!    (unless [`EXCEPTIONS`] names the row). It's asked in two phases: a check that needs answers it lacks writes the requests to
//!    `DEEPSEEK_V41_CUT_ATTEND/requests.json` (each row's layer, rheon's picks and its attention inputs that aren't the reference's)
//!    and fails, naming the command (`cut_attend.py`) that writes `answers.json` beside it; run again, it reads them. A row past `E`
//!    is traced to the first value or selection of a layer that departs from the reference's, and fails but for a cap in
//!    [`EXCEPTIONS`].
//! 2. Metal against rheon's CPU, stage by stage, the CPU's read following the reference's selections as above, whose bytes it must
//!    make: each stage fed the CPU's inputs, its experts and candidates compared by the score-error rule by the reference's scores
//!    before the CPU's outputs replace them; the hyper-connections' mixes, the experts' weights and the logits each within its
//!    backend's bound. Its caches are its own, made from the same inputs. Of every `bf16` output and cache, how far a value is from
//!    the CPU's, as a share of its row's largest, is bounded by the kind of stage or cache: twice what a prompt apart measures,
//!    frozen before the checked prompts are read, and at least a step of `bf16` of it, but none of the stages that only copy. Such
//!    differences start where the device's `exp` or `sigmoid` rounds another way, and grow where a stage rounds again to FP8 and
//!    multiplies. An index's picks are the best by the reference's scores among the entries whose key Metal holds as the CPU does,
//!    under a calibrated allowance; the others, few and counted, may be picked or not, and what the picks need with none set
//!    apart is printed. Where a row's choices aren't the reference's that the CPU followed, its attention's output and its experts'
//!    weights are compared with what the CPU made of its own choices, if those are the same; else they are only finite, and counted.
//! 3. Metal's chained run against the reference: rows past `E` counted and traced, and selections that differ counted at every cutoff;
//!    reported, not asserted.
//!
//! And rheon's CPU against the authors' code in torch's own order of sums (`cut_reference.py --torch-order`), reported the same way.
//!
//! In the environment:
//!
//! - `DEEPSEEK_V41_CUT`: the cut's checkpoint folder (`cut.py`'s `OUT/checkpoint`);
//! - `DEEPSEEK_V41_CUT_PROMPTS`: the prompts' `.tok` files, as `PATH` lists them, each named by its file name up to the first dot;
//! - `DEEPSEEK_V41_CUT_BOUNDS`: the bounds' file, which the calibration writes and the checks read; `DEEPSEEK_V41_CUT_METAL_BOUNDS`, the
//!   same of Metal's stages;
//! - `DEEPSEEK_V41_CUT_CALIBRATION`: the reference's run directory of the calibrating prompt, for the calibration;
//! - `DEEPSEEK_V41_CUT_RUNS`: those of the checked prompts, as `PATH` lists them, for the comparisons; together long enough that every
//!   index leaves entries out (`head -1200` of the reference set's long prompt is);
//! - `DEEPSEEK_V41_CUT_EXCLUDES`, set for a cut whose candidate blocks are few enough that both cutoffs exclude, for the first;
//! - `DEEPSEEK_V41_CUT_ATTEND`: the directory of the requests to the reference's attention and its answers, for the calibration and
//!   the first;
//! - `DEEPSEEK_V41_CUT_REPORT`: where the third writes its report, a JSON file;
//! - `DEEPSEEK_V41_CUT_TORCH_RUNS` and `DEEPSEEK_V41_CUT_TORCH_REPORT`: the runs in torch's order, and where their report is written.
//!
//! Run the calibrations first, then each comparison, one at a time and in release, as the second keeps every stage's outputs of the
//! CPU's read in the test's scratch directory before Metal reads them:
//!
//! ```text
//! cargo nextest run --release -p rheon-arch-deepseek4 --test suite --run-ignored only -j 1 \
//!     -E 'test(/^cut::/) and test(bounds_are_measured)'
//! cargo nextest run --release -p rheon-arch-deepseek4 --test suite --run-ignored only -j 1 \
//!     -E 'test(/^cut::/) and not test(bounds_are_measured)'
//! ```

#![cfg(target_os = "macos")]

use std::{
    assert_matches,
    collections::{BTreeMap, BTreeSet},
    env, fmt,
    fmt::Write as _,
    fs, mem,
    ops::Range,
    path::{Path, PathBuf},
    sync::Arc,
};

use rheon::{
    Architecture, DType, Engine, Result, Routing, TensorDesc, TensorView,
    builder::{ReadyAlone, RoutedModel, sections::EngineSettings},
    cluster::{Device, InMemory},
    decoder::spec::{Resolved, Running},
    family::{Family as _, Tensors},
    ir::{Bindings, Block, Bound, Mix, StepPlan, ValueId, ValueKind},
    layers::{
        attn::UNPICKED,
        moe::{OfScores, OfScoresParams, PartedParams, SqrtSoftplus, Table, parted_rows},
    },
    metal::{Awake, Metal},
    quant_fp::BlockFloat,
    safetensors::{Checkpoint, Mmap, Safetensors},
    settings::{Layers, Settings},
    testing::{cores, driven_by},
    tokens::Tokens,
};
use rheon_states::{Or, RowTensor};
use rheon_testing::{baselines::StateBytes, values};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::{Value as Json, json};

use rheon_arch_deepseek4::testing::{
    T,
    compare::{
        allowance_among, allowance_needed, block_scores, kept_blocks, logits_share, logits_within,
        picked_alike_by,
    },
    steps_apart,
    whole::{
        At, Model, Runs, Seq, StateParams, caches, chose_alike, picks_of, plan_of, shape_of,
        state_params_of, step_watched,
    },
};
use rheon_arch_deepseek4::{
    CANDIDATES, Config, DeepSeekChoices, HOME, entries_name,
    family::{DeepSeek4, DeepSeek4Family, TUNING},
    picks_name, spec, token_map,
};

/// Rows of a checked prompt allowed past `E`, each with its cap as a share of the row's largest logit: `(prompt, row, cap)`.
const EXCEPTIONS: [(&str, usize, f32); 0] = [];

/// The labels of the reference's runs: its sums in the order of rheon's CPU, the ones checked, and in torch's, reported beside.
const ORDERED: &str = "rheon's CPU's order of f32 sums";
const TORCH: &str = "torch's CPU order and functions";

/// Why an index's entries aren't compared where no later layer reads its picks: only its attention's output shows them.
const UNREAD: &str = "picks not passed on";

/// Bounds' multiple of what the calibrating prompt measured.
const MARGIN: f32 = 2.0;

/// The least share of a row's largest logit that `E` allows, the made-up model's on the CPU.
const TARGET: f32 = 1e-6;

/// The least that the weights' bound allows: what normalizing a row's few weights in `f32` may round by, their sum, the quotient and the
/// scale, as each side sums its own picks in its own order.
const WEIGHTS_ROUNDED: f32 = 4.0 * f32::EPSILON;

/// Metal's logits fed the CPU's inputs: within this share of the CPU row's largest, as the whole model on Metal is.
const LOGITS_ON_METAL: f32 = 1.0 / 16.0;

/// Metal's hyper-connections' mixes fed the CPU's inputs: within this share of the CPU's largest, as hyper-connections on Metal are.
const MIXES_ON_METAL: f32 = 2e-4;

/// The most a step of `bf16` of a row's largest value is, as a share of it.
const STEP: f32 = 1.0 / 128.0;

/// The stages that look up or copy what they give, so that Metal's are the CPU's bytes.
const COPIED: [&str; 2] = ["Embed", "TokenIds"];

/// Metal's experts' weights fed the CPU's inputs: within this share of the CPU's, as the whole model on Metal is.
const WEIGHTS_ON_METAL: f32 = 1e-3;

/// Each bound, or what the calibration measured of it: of the logits, as a share of each row's largest in magnitude; of each
/// cutoff, the allowance of each score as a share of the row's largest eligible score in magnitude; of the experts' weights,
/// normalized to a sum of one, the most a weight may be off by.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize)]
struct Bounds {
    logits: f32,
    blocks: f32,
    entries: f32,
    experts: f32,
    weights: f32,
}

impl Bounds {
    /// Each of `self` times `by`.
    const fn times(self, by: f32) -> Self {
        Self {
            logits: self.logits * by,
            blocks: self.blocks * by,
            entries: self.entries * by,
            experts: self.experts * by,
            weights: self.weights * by,
        }
    }
}

/// The bounds' file: what the calibrating prompt measured, and the bounds made of it.
#[derive(Debug, Deserialize, Serialize)]
struct Calibrated<T = Bounds> {
    prompt: String,
    tokens: Vec<u32>,
    /// The cut's settings, its `config.json`.
    cut: Json,
    measured: T,
    bounds: T,
}

/// The cutoffs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Cutoff {
    Blocks,
    Entries,
    Experts,
}

impl Cutoff {
    /// The reference's name of it, for its counts.
    const fn name(self) -> &'static str {
        match self {
            Self::Blocks => "blocks",
            Self::Entries => "entries",
            Self::Experts => "experts",
        }
    }

    /// Its bound of `bounds`.
    const fn of(self, bounds: &mut Bounds) -> &mut f32 {
        match self {
            Self::Blocks => &mut bounds.blocks,
            Self::Entries => &mut bounds.entries,
            Self::Experts => &mut bounds.experts,
        }
    }
}

/// A layer's value that the reference records: its attention's input, its output, and the streams after the layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Value {
    Input,
    Output,
    Streams,
}

impl Value {
    /// The reference's name of it.
    const fn name(self) -> &'static str {
        match self {
            Self::Input => "input",
            Self::Output => "output",
            Self::Streams => "streams",
        }
    }
}

/// What departs from the reference's in a layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Item {
    Value(Value),
    Cutoff(Cutoff),
    Weights,
}

impl Item {
    /// Each, in the order a layer makes them.
    const ORDER: [Self; 7] = [
        Self::Value(Value::Input),
        Self::Cutoff(Cutoff::Blocks),
        Self::Cutoff(Cutoff::Entries),
        Self::Value(Value::Output),
        Self::Cutoff(Cutoff::Experts),
        Self::Weights,
        Self::Value(Value::Streams),
    ];

    const fn name(self) -> &'static str {
        match self {
            Self::Value(Value::Input) => "attention's input",
            Self::Value(Value::Output) => "attention's output",
            Self::Value(Value::Streams) => "streams",
            Self::Cutoff(cutoff) => cutoff.name(),
            Self::Weights => "experts' weights",
        }
    }
}

/// What a value of a step's plan is to the check.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Role {
    /// A layer's picks, passed on.
    Picks(usize),
    /// The candidate source's candidates, of its layer.
    Candidates(usize),
    /// A layer's route.
    Route(usize),
    /// A layer's value that the reference records.
    Value(usize, Value),
    /// Every row's logits.
    Logits,
}

/// A model of the cut on backend `B`, built of its spec.
trait CutModel<B: Runs>:
    rheon::Drive<B, Config = Running<DeepSeekChoices>, State = <Model<B> as Architecture<B>>::State>
    + Sized
{
    /// What it runs with: its resolved spec, among it.
    fn model_config(&self) -> &Running<DeepSeekChoices>;
    /// A sequence of it, empty.
    fn fresh(&self) -> Seq<B, Self>;
    /// Its route's settings.
    fn routing(&self) -> PartedParams<OfScoresParams>;
}

macro_rules! cut_model {
    ($($backend:ty),*) => {$(
        impl CutModel<$backend> for RoutedModel<$backend, DeepSeek4, BlockFloat, Checkpoint<Mmap>> {
            fn model_config(&self) -> &Running<DeepSeekChoices> {
                self.config()
            }

            fn fresh(&self) -> Seq<$backend, Self> {
                rheon::Sequence::new(self.state().unwrap())
            }

            fn routing(&self) -> PartedParams<OfScoresParams> {
                self.experts().route
            }
        }
    )*};
}

cut_model!(rheon::cpu::Backend, rheon::metal::Backend);

/// The cut in `DEEPSEEK_V41_CUT` built by ids on `$device`, holding every expert, with the routes landing so that they are seen; `$body`
/// with the backend as `$b`, the model as `$model` and the chunk the engine reads a prompt in as `$chunk`; then let go.
macro_rules! on_cut {
    ($device:expr, |$b:ident, $model:ident, $chunk:ident| $body:expr) => {{
        let (dir, mut settings) = cut_settings();
        let $chunk = settings.section::<EngineSettings>().unwrap().chunk;
        // SAFETY: nothing changes the cut's files while the test runs.
        let tensors = unsafe { Checkpoint::map(&dir) }.unwrap();
        let mut ready: ReadyAlone<_, DeepSeek4, BlockFloat, _> = Engine::for_model::<DeepSeek4>()
            .with_tensors(Tensors::new(&dir, &tensors).stored_as::<BlockFloat>())
            .on(&$device)
            .with_settings(settings)
            .build()
            .unwrap();
        let engine = ready.engine();
        let ($b, $model) = (engine.backend(), engine.model());
        let out = $body;
        ready.finish(Ok(())).unwrap();
        out
    }};
}

/// The cut's `config.json`.
fn cut_document() -> Json {
    let file = path("DEEPSEEK_V41_CUT").join("config.json");
    serde_json::from_str(&fs::read_to_string(file).unwrap()).unwrap()
}

/// The cut's settings, as its `config.json` has them.
fn cut_config() -> Config {
    DeepSeek4Family::config(&cut_document()).unwrap()
}

/// The cut's spec of its settings `c` and its tokenizer, resolved: numbered as the model built of it is.
fn cut_spec(c: &Config) -> Resolved<DeepSeekChoices> {
    let tokenizer = path("DEEPSEEK_V41_CUT").join("tokenizer.json");
    let (map, count) = token_map(&Tokens::from_tokenizer_json(tokenizer).unwrap()).unwrap();
    let spec = spec(c, (&map.into(), count), HOME).unwrap();
    spec.resolve().unwrap()
}

/// The cut's folder, and the settings it's built with: every expert held, none staying.
fn cut_settings() -> (PathBuf, Settings) {
    let dir = path("DEEPSEEK_V41_CUT");
    let counted = cut_config();
    let experts = counted.layers.len() * counted.experts.routed;
    let changes = [
        format!("store.slots={experts}"),
        "load.stay=false".to_owned(),
    ];
    let mut layers = Layers::new().toml(TUNING);
    for change in &changes {
        layers = layers.change(change).unwrap();
    }
    (dir, layers.settings().unwrap())
}

fn cpu() -> rheon::cpu::Backend {
    rheon::cpu::Backend::new()
}

/// A GPU that is kept awake, as the preset has it.
fn awake() -> Device<Metal, InMemory> {
    driven_by(Metal::new().with_keepalive(Awake::LAUNCH))
}

/// The values that `resolved`, a spec of a model of `c`, passes, in the order of its plan, which is that of their numbers: each layer's
/// picks, by its name, and the candidates.
fn passed(c: &Config, resolved: &Resolved<DeepSeekChoices>) -> Vec<Role> {
    let role = |name: &String| {
        if name == CANDIDATES {
            return Role::Candidates(c.candidates.unwrap().0);
        }
        let picker = (0..c.layers.len()).find(|&l| picks_name(l) == *name);
        Role::Picks(picker.unwrap())
    };
    resolved.values().iter().map(role).collect()
}

/// The roles of the values of `plan`, a step of a model of `c` and of `resolved`.
fn roles<B: rheon::Backend>(
    plan: &StepPlan<B>,
    c: &Config,
    resolved: &Resolved<DeepSeekChoices>,
) -> BTreeMap<ValueId, Role> {
    let stages = plan.stages();
    let outputs = || {
        stages
            .iter()
            .flat_map(|stage| stage.outputs.iter().copied())
    };
    let of = |kind| outputs().filter(move |&value| plan.kind(value) == Some(kind));
    let mut roles: BTreeMap<ValueId, Role> =
        of(ValueKind::Passed).zip(passed(c, resolved)).collect();
    roles.extend(
        of(ValueKind::Route)
            .enumerate()
            .map(|(l, v)| (v, Role::Route(l))),
    );
    let attention = stages
        .iter()
        .filter(|stage| matches!(stage.block, Block::Attention { .. }));
    for (layer, stage) in attention.enumerate() {
        roles.insert(stage.inputs[0], Role::Value(layer, Value::Input));
        roles.insert(stage.outputs[0], Role::Value(layer, Value::Output));
    }
    for stage in stages {
        if let Block::Moe { layer, .. } = stage.block {
            let experts = stage.outputs[0];
            let back = stages.iter().find(|s| {
                matches!(
                    s.block,
                    Block::ResidualStep { .. } | Block::ResidualExit { .. }
                ) && s.inputs.contains(&experts)
            });
            let streams = back.unwrap().outputs[0];
            roles.insert(streams, Role::Value(usize::from(layer), Value::Streams));
        }
        if stage.block == Block::Head {
            roles.insert(stage.outputs[0], Role::Logits);
        }
    }
    let routes = roles
        .values()
        .filter(|r| matches!(r, Role::Route(_)))
        .count();
    assert_eq!(routes, c.layers.len(), "a route a layer");
    roles
}

/// A step of a prompt read in chunks: its plan, the roles of its values, its first row and its rows.
struct Chunk<'p, B: rheon::Backend> {
    plan: &'p StepPlan<B>,
    roles: BTreeMap<ValueId, Role>,
    start: usize,
    rows: usize,
}

impl<B: rheon::Backend> Chunk<'_, B> {
    /// Each route of the step that has landed, by its layer, but those of layers `done`.
    fn landed(
        &self,
        values: &Bindings<B>,
        done: &BTreeSet<usize>,
    ) -> Vec<(usize, ValueId, Routing)> {
        (self.roles.iter())
            .filter_map(|(&v, &role)| match role {
                Role::Route(layer) if !done.contains(&layer) => Some((layer, v)),
                _ => None,
            })
            .filter_map(|(layer, v)| Some((layer, v, values.route(v).ok()?.clone())))
            .collect()
    }
}

/// What the host does with a step's values as its stages make them.
trait Watch<B: Runs> {
    /// At `at` of step `chunk`.
    fn watch(
        &mut self,
        b: &B,
        chunk: &Chunk<'_, B>,
        at: At,
        values: &mut Bindings<B>,
    ) -> Result<()>;

    /// After a step, the prompt's first `rows` rows read into `sequence`.
    fn read(&mut self, _b: &B, _rows: usize, _sequence: &Seq<B>) {}
}

/// Every row's logits of `tokens` read by `model` on `b` in one prefill, in chunks of `chunk` rows, each step cut after every stage
/// for `watch`.
fn read<B: Runs, A: CutModel<B>>(
    b: &B,
    (model, chunk): (&A, usize),
    tokens: &[u32],
    watch: &mut impl Watch<B>,
) -> Vec<f32> {
    let (c, running) = (&cut_config(), model.model_config());
    let mut sequence = model.fresh();
    let (mut logits, mut start) = (Vec::new(), 0);
    for rows in tokens.chunks(chunk) {
        let count = rows.len();
        let plan = plan_of::<B, A>(b, running, shape_of(count));
        let step = Chunk {
            roles: roles(&plan, c, running.resolved()),
            plan: &plan,
            start,
            rows: count,
        };
        let each = |at, values: &mut Bindings<B>| watch.watch(b, &step, at, values);
        let shape = (&[count][..], false);
        let scores = step_watched(
            b,
            (model, &plan),
            &mut [&mut sequence],
            &[rows],
            shape,
            true,
            each,
        );
        assert_eq!(scores.len(), count * c.vocab);
        assert!(
            scores.iter().all(|v| v.is_finite()),
            "rows from {start}: a logit isn't finite"
        );
        logits.extend(scores);
        start += count;
        watch.read(b, start, &sequence);
    }
    logits
}

/// `bytes` as a buffer on `b`.
fn upload<B: Runs>(b: &B, bytes: &[u8]) -> Result<B::Buffer> {
    b.upload(&TensorView::new(
        TensorDesc::new(DType::U8, [bytes.len()]),
        bytes,
    )?)
}

/// `bytes`, little-endian `f32`.
fn floats(bytes: &[u8]) -> Vec<f32> {
    (bytes.as_chunks::<4>().0.iter())
        .map(|&b| f32::from_le_bytes(b))
        .collect()
}

/// The bytes of value `value`: a buffer's, or each of a mix's; none of a route or a mix of nothing.
fn bytes_of<B: Runs>(b: &B, values: &Bindings<B>, value: ValueId) -> Result<Vec<Vec<u8>>> {
    if let Ok(buffer) = values.buffer(value) {
        return Ok(vec![b.read_back(buffer)?]);
    }
    match values.mix(value) {
        Ok(Mix::Buffers(buffers)) => buffers.iter().map(|x| b.read_back(x)).collect(),
        _ => Ok(Vec::new()),
    }
}

/// Binds `parts`, the bytes of a buffer or of each of a mix's, in place of value `value`.
fn replace<B: Runs>(
    b: &B,
    values: &mut Bindings<B>,
    value: ValueId,
    parts: &[Vec<u8>],
) -> Result<()> {
    let buffers = parts.iter().map(|p| upload(b, p));
    if values.buffer(value).is_ok() {
        let [part] = parts else {
            panic!("a buffer of {} parts", parts.len())
        };
        values.bind(value, Bound::Buffer(upload(b, part)?))
    } else if values.mix(value).is_ok() {
        values.bind(
            value,
            Bound::Mix(Mix::Buffers(buffers.collect::<Result<_>>()?)),
        )
    } else {
        Ok(())
    }
}

/// What rheon read of a prompt.
struct Ran {
    /// Every row's logits.
    logits: Vec<f32>,
    /// Each layer's route, each row's experts and their weights, by expert.
    routes: Vec<Vec<Vec<(u16, f32)>>>,
    /// The picks each index passes on, by its layer: each row's places among the entries, -1 for none.
    picks: BTreeMap<usize, Vec<Vec<i64>>>,
    /// The candidate source's candidates, each row's mask of the entries it sees.
    candidates: Option<Vec<Vec<u8>>>,
    /// The rows of each layer's values that aren't the reference's bytes.
    departed: BTreeMap<(usize, Value), BTreeSet<usize>>,
    /// Each layer's attention inputs that aren't the reference's bytes, by the layer and the row.
    inputs: BTreeMap<(usize, usize), Vec<u8>>,
    /// rheon's own selections of each row where the reference's are forced, by the layer and its cutoff.
    own: BTreeMap<(usize, Cutoff), BTreeMap<usize, Vec<i64>>>,
    /// rheon's own experts and their weights of each row where the reference's are forced, by the layer and the row.
    own_weights: BTreeMap<(usize, usize), Vec<(u16, f32)>>,
    /// Of each such row of an index, whether the reference's attention on the same inputs with rheon's picks gave rheon's output.
    replays: BTreeMap<(usize, usize), bool>,
    /// rheon's attention output of each such row, of its own picks.
    outputs: BTreeMap<(usize, usize), Vec<u8>>,
    /// Such rows that the reference's attention hasn't answered.
    requests: Vec<Request>,
}

/// The entries row `row` of a sequence sees, of a layer that keeps one of each `ratio`.
const fn seen(row: usize, ratio: usize) -> usize {
    (row + 1) / ratio
}

/// What a read follows of the reference's.
#[derive(Clone, Copy)]
enum Follow<'a> {
    /// Nothing.
    Nothing,
    /// Its selections, at every row that selects otherwise, and there an index's attention output: proven, if there are answers, by the
    /// reference's attention on the same inputs with rheon's own picks giving what rheon made of them.
    Selections(Option<&'a Answers>),
}

/// The places of `picks`, -1 for none left out, in order.
fn kept_places(picks: &[i64]) -> Vec<i64> {
    let mut kept: Vec<i64> = picks.iter().copied().filter(|&p| p >= 0).collect();
    kept.sort_unstable();
    kept
}

/// A row whose index's own picks are forced, to the reference's attention: run it on rheon's inputs with rheon's picks.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
struct Request {
    /// The reference's run directory.
    run: PathBuf,
    layer: usize,
    row: usize,
    /// rheon's picks of the row, places among the entries, -1 for none.
    picks: Vec<i64>,
    /// rheon's attention inputs of the layer at rows up to `row` that aren't the reference's: each row and its values' `bf16` bits.
    inputs: Vec<(usize, Vec<u16>)>,
}

/// The reference's attention's output of a request's row, its values' `bf16` bits.
#[derive(Deserialize)]
struct Answer {
    request: Request,
    output: Vec<u16>,
}

/// What the reference's attention answered, as `cut_attend.py` writes it.
struct Answers(Vec<Answer>);

impl Answers {
    /// The answers in `DEEPSEEK_V41_CUT_ATTEND`, if any, but those older than the reference's run they're of.
    fn read() -> Self {
        let Some(file) = attend_dir().map(|dir| dir.join("answers.json")) else {
            return Self(Vec::new());
        };
        if !file.exists() {
            return Self(Vec::new());
        }
        let written = |file: &Path| fs::metadata(file).and_then(|m| m.modified()).unwrap();
        let mut answers: Vec<Answer> =
            serde_json::from_str(&fs::read_to_string(&file).unwrap()).unwrap();
        let runs: BTreeSet<PathBuf> = answers.iter().map(|a| a.request.run.clone()).collect();
        for run in runs {
            let record = run.join("run.json");
            if !record.exists() || written(&record) > written(&file) {
                answers.retain(|a| a.request.run != run);
            }
        }
        Self(answers)
    }

    /// The output that answers `request`, if one does.
    fn of(&self, request: &Request) -> Option<&[u16]> {
        let answer = self.0.iter().find(|a| a.request == *request)?;
        Some(&answer.output)
    }
}

/// The directory of the requests to the reference's attention and its answers.
fn attend_dir() -> Option<PathBuf> {
    env::var_os("DEEPSEEK_V41_CUT_ATTEND").map(PathBuf::from)
}

/// Writes `requests`, if any, for `cut_attend.py`, and fails naming the command that answers them.
fn ask(requests: &[Request]) {
    if requests.is_empty() {
        return;
    }
    let rows = requests.len();
    let dir = attend_dir().unwrap_or_else(|| {
        panic!("{rows} rows ask the reference's attention: set DEEPSEEK_V41_CUT_ATTEND to a directory for the requests")
    });
    fs::create_dir_all(&dir).unwrap();
    let file = dir.join("requests.json");
    fs::write(&file, serde_json::to_string(requests).unwrap() + "\n").unwrap();
    panic!(
        "{rows} rows ask the reference's attention with rheon's picks, written to {}; answer them with\n    \
         uv run crates/rheon-arch-deepseek4/tests/fixtures/cut_attend.py REFERENCE {}\n\
         REFERENCE `cut.py`'s `OUT/reference`, then run this again",
        file.display(),
        dir.display()
    );
}

/// `bytes` as `bf16` bits.
fn bits(bytes: &[u8]) -> Vec<u16> {
    (bytes.as_chunks::<2>().0.iter())
        .map(|&b| u16::from_le_bytes(b))
        .collect()
}

/// A row's picks, places of `u32`, as places, -1 for none.
fn places(bytes: &[u8]) -> Vec<i64> {
    (bytes.as_chunks::<4>().0.iter())
        .map(|&w| u32::from_le_bytes(w))
        .map(|p| if p == UNPICKED { -1 } else { i64::from(p) })
        .collect()
}

/// Records what a read makes against the reference's records of each layer, following what it's told of the reference's.
struct Record<'r> {
    c: &'r Config,
    reference: &'r [Recorded],
    /// The reference's run directory.
    run: &'r Path,
    route: PartedParams<OfScoresParams>,
    follow: Follow<'r>,
    ran: Ran,
    /// The logits of each layer's route of the step, where experts are forced.
    logits: BTreeMap<usize, Vec<f32>>,
    /// The step's first row, and the layers whose routes it has recorded.
    at: (usize, BTreeSet<usize>),
    /// The prompt's rows.
    rows: usize,
    /// The values compared, each by its layer and its step's first row.
    compared: BTreeSet<(usize, Value, usize)>,
}

impl<'r> Record<'r> {
    /// Nothing recorded yet of a read of `prompt` by a model of `c` whose routes are of `route`.
    fn new(
        (c, route): (&'r Config, PartedParams<OfScoresParams>),
        prompt: &'r Prompt,
        reference: &'r [Recorded],
        follow: Follow<'r>,
    ) -> Self {
        Self {
            c,
            reference,
            run: &prompt.dir,
            route,
            follow,
            ran: Ran {
                logits: Vec::new(),
                routes: vec![Vec::new(); c.layers.len()],
                picks: BTreeMap::new(),
                candidates: None,
                departed: BTreeMap::new(),
                inputs: BTreeMap::new(),
                own: BTreeMap::new(),
                own_weights: BTreeMap::new(),
                replays: BTreeMap::new(),
                outputs: BTreeMap::new(),
                requests: Vec::new(),
            },
            logits: BTreeMap::new(),
            at: (0, BTreeSet::new()),
            rows: prompt.tokens.len(),
            compared: BTreeSet::new(),
        }
    }

    /// What was read, `logits` every row's, in steps of `chunk` rows: every value of every layer compared.
    fn done(self, logits: Vec<f32>, chunk: usize) -> Ran {
        let c = self.c;
        let (mut ran, rows) = (self.ran, self.rows);
        let steps = rows.div_ceil(chunk);
        let values = [Value::Input, Value::Output, Value::Streams].len();
        assert_eq!(
            self.compared.len(),
            c.layers.len() * values * steps,
            "each layer's values of each step are compared"
        );
        for layer in (0..c.layers.len()).filter(|&l| c.picks_read(l)) {
            assert!(ran.picks.contains_key(&layer), "layer {layer}'s picks");
        }
        for (layer, route) in ran.routes.iter().enumerate() {
            assert_eq!(route.len(), rows, "layer {layer}'s route's rows");
        }
        for (layer, picks) in &ran.picks {
            assert_eq!(picks.len(), rows, "layer {layer}'s picks' rows");
        }
        ran.logits = logits;
        ran
    }

    /// The rows of a step from row `start`, of selections `own` at `cutoff` of `layer`, that are made to select as the reference.
    fn forcing(
        &self,
        (layer, cutoff): (usize, Cutoff),
        start: usize,
        own: &[Vec<i64>],
    ) -> Vec<usize> {
        match self.follow {
            Follow::Nothing => Vec::new(),
            Follow::Selections(_) => {
                let r = &self.reference[layer];
                let want = match cutoff {
                    Cutoff::Entries => r.ints("picks").unwrap(),
                    Cutoff::Experts => r.ints("experts").unwrap(),
                    Cutoff::Blocks => {
                        let (block, ratio) = (
                            self.c.candidates.unwrap().1.block,
                            self.c.layers[layer].ratio,
                        );
                        let masks = r.masks("candidates").unwrap();
                        (masks.iter().enumerate())
                            .map(|(row, mask)| kept_blocks(&mask[..seen(row, ratio)], block))
                            .collect()
                    }
                };
                (own.iter().zip(&want[start..]).enumerate())
                    .filter(|(_, (own, want))| kept_places(own) != kept_places(want))
                    .map(|(i, _)| start + i)
                    .collect()
            }
        }
    }

    /// Records each route of a step that has landed, the rows forced made the reference's.
    fn land<B: Runs>(&mut self, chunk: &Chunk<'_, B>, values: &mut Bindings<B>) -> Result<()> {
        let start = chunk.start;
        for (layer, v, route) in chunk.landed(values, &self.at.1) {
            self.at.1.insert(layer);
            let picks = picks_of(&route);
            let own: Vec<Vec<i64>> = (picks.iter())
                .map(|row| row.iter().map(|&(id, _)| i64::from(id)).collect())
                .collect();
            let forcing = self.forcing((layer, Cutoff::Experts), start, &own);
            let route = if forcing.is_empty() {
                route
            } else {
                for &row in &forcing {
                    self.own((layer, Cutoff::Experts), row, own[row - start].clone());
                    let own = picks[row - start].clone();
                    self.ran.own_weights.insert((layer, row), own);
                }
                let route = self.force_experts(&route, (layer, start, &forcing))?;
                values.bind(v, Bound::Route(route.clone()))?;
                route
            };
            self.ran.routes[layer].extend(picks_of(&route));
        }
        Ok(())
    }

    /// Keeps `picks`, rheon's own selection of row `row` at a cutoff of a layer, where the reference's is forced.
    fn own(&mut self, at: (usize, Cutoff), row: usize, picks: Vec<i64>) {
        self.ran.own.entry(at).or_default().insert(row, picks);
    }

    /// Picks `bytes` of a step from row `start`, places of `u32` a row, the rows of `rows` made the reference's `want`.
    fn force_picks(bytes: &mut [u8], (start, rows): (usize, &[usize]), want: &[Vec<i64>]) {
        for &row in rows {
            let places = want[row].iter();
            let words: Vec<u8> = places
                .flat_map(|&p| u32::try_from(p).unwrap_or(UNPICKED).to_le_bytes())
                .collect();
            bytes[(row - start) * words.len()..][..words.len()].copy_from_slice(&words);
        }
    }

    /// The route of `layer` landed as `got`, each forced row's experts the reference's, weighed as rheon weighs them.
    fn force_experts(
        &self,
        got: &Routing,
        (layer, start, rows): (usize, usize, &[usize]),
    ) -> Result<Routing> {
        let want = self.reference[layer].ints("experts").unwrap();
        let (logits, experts) = (&self.logits[&layer], self.route.experts);
        let mut route = got.clone();
        for &row in rows {
            let table: Arc<[u16]> = want[row]
                .iter()
                .map(|&e| u16::try_from(e).unwrap())
                .collect();
            let mut scores = logits[(row - start) * experts..][..experts].to_vec();
            let routed = parted_rows::<SqrtSoftplus, Table, OfScores>(
                &self.route,
                (&table, &[]),
                &mut scores,
                &[0],
            )?;
            route.rows[row - start] = routed.into_iter().next().unwrap();
        }
        Ok(route)
    }

    /// Records the rows of `got`, layer `layer`'s `value` of a step from row `start`, `size` bytes a row, that aren't the reference's
    /// `want`; and of an attention input, their bytes.
    fn depart(
        &mut self,
        (layer, value): (usize, Value),
        (start, size): (usize, usize),
        (got, want): (&[u8], &[u8]),
    ) {
        let departed: Vec<usize> = (0..got.len() / size)
            .filter(|&i| got[i * size..][..size] != want[(start + i) * size..][..size])
            .map(|i| start + i)
            .collect();
        if value == Value::Input {
            for &row in &departed {
                let ours = got[(row - start) * size..][..size].to_vec();
                self.ran.inputs.insert((layer, row), ours);
            }
        }
        let rows = self.ran.departed.entry((layer, value)).or_default();
        rows.extend(departed);
    }

    /// Takes the reference's attention output `want` of `layer` into `got`, a step's from row `start`, `size` bytes a row, at each of
    /// `rows`, whose index's own picks are forced; whether the reference's attention on the same inputs with rheon's picks gave
    /// rheon's output there, where it answered, and a request where it hasn't.
    fn replay(
        &mut self,
        (layer, start, size): (usize, usize, usize),
        rows: &[usize],
        (got, want): (&mut [u8], &[u8]),
    ) {
        for &row in rows {
            let ours = &mut got[(row - start) * size..][..size];
            if let Follow::Selections(Some(answers)) = self.follow {
                let inputs = (self.ran.inputs.range((layer, 0)..=(layer, row)))
                    .map(|(&(_, r), values)| (r, bits(values)))
                    .collect();
                let request = Request {
                    run: self.run.to_owned(),
                    layer,
                    row,
                    picks: self.ran.own[&(layer, Cutoff::Entries)][&row].clone(),
                    inputs,
                };
                if let Some(output) = answers.of(&request) {
                    let same = output == bits(ours).as_slice();
                    self.ran.replays.insert((layer, row), same);
                } else {
                    self.ran.requests.push(request);
                }
            }
            self.ran.outputs.insert((layer, row), ours.to_vec());
            ours.copy_from_slice(&want[row * size..][..size]);
        }
    }
}

impl<B: Runs> Watch<B> for Record<'_> {
    fn watch(
        &mut self,
        b: &B,
        chunk: &Chunk<'_, B>,
        at: At,
        values: &mut Bindings<B>,
    ) -> Result<()> {
        let (start, count) = (chunk.start, chunk.rows);
        if self.at.0 != start {
            self.at = (start, BTreeSet::new());
        }
        let At::Ran(stage) = at else {
            return self.land(chunk, values);
        };
        // An index's picks before its output, which is replayed with its own picks.
        let mut outputs: Vec<(ValueId, Role)> = (chunk.plan.stages()[stage].outputs.iter())
            .filter_map(|v| Some((*v, *chunk.roles.get(v)?)))
            .collect();
        outputs.sort_by_key(|&(_, role)| !matches!(role, Role::Picks(_)));
        for (v, role) in outputs {
            match role {
                Role::Picks(layer) => {
                    let mut bytes = b.read_back(values.buffer(v)?)?;
                    let size = self.c.index[2] * 4;
                    assert_eq!(bytes.len(), count * size, "layer {layer}'s picks");
                    let own: Vec<Vec<i64>> = bytes.chunks(size).map(places).collect();
                    let forcing = self.forcing((layer, Cutoff::Entries), start, &own);
                    if !forcing.is_empty() {
                        for &row in &forcing {
                            self.own((layer, Cutoff::Entries), row, own[row - start].clone());
                        }
                        let want = self.reference[layer].ints("picks").unwrap();
                        Self::force_picks(&mut bytes, (start, &forcing), &want);
                        values.bind(v, Bound::Buffer(upload(b, &bytes)?))?;
                    }
                    let picks = self.ran.picks.entry(layer).or_default();
                    picks.extend(bytes.chunks(size).map(places));
                }
                Role::Candidates(layer) => {
                    let mut bytes = b.read_back(values.buffer(v)?)?;
                    let ratio = self.c.layers[layer].ratio;
                    let width = ((start + count) / ratio).max(1);
                    assert_eq!(bytes.len(), count * width, "layer {layer}'s candidates");
                    let block = self.c.candidates.unwrap().1.block;
                    let own: Vec<Vec<i64>> = (bytes.chunks(width).enumerate())
                        .map(|(i, mask)| kept_blocks(&mask[..seen(start + i, ratio)], block))
                        .collect();
                    let forcing = self.forcing((layer, Cutoff::Blocks), start, &own);
                    if !forcing.is_empty() {
                        let want = self.reference[layer].masks("candidates").unwrap();
                        for &row in &forcing {
                            let seen = seen(row, ratio);
                            bytes[(row - start) * width..][..seen]
                                .copy_from_slice(&want[row][..seen]);
                            self.own((layer, Cutoff::Blocks), row, own[row - start].clone());
                        }
                        values.bind(v, Bound::Buffer(upload(b, &bytes)?))?;
                    }
                    let masks = self.ran.candidates.get_or_insert_with(Vec::new);
                    masks.extend(
                        (0..count).map(|i| bytes[i * width..][..seen(start + i, ratio)].to_vec()),
                    );
                }
                Role::Route(layer) => {
                    if let Follow::Selections(_) = self.follow {
                        let logits = floats(&b.read_back(values.device_route(v)?)?);
                        self.logits.insert(layer, logits);
                    }
                }
                Role::Value(layer, value) => {
                    let name = value.name();
                    let (_, shape, want) = (self.reference[layer].tensor(name))
                        .unwrap_or_else(|| panic!("layer {layer}'s {name} isn't recorded"));
                    let mut got = b.read_back(values.buffer(v)?)?;
                    let size = got.len() / count;
                    assert_eq!(shape[0], self.rows, "layer {layer}'s {name}'s rows");
                    assert_eq!(want.len(), self.rows * size, "layer {layer}'s {name}");
                    self.compared.insert((layer, value, start));
                    // An index attends with its own picks inside its stage: where they are forced, so is what it made of them.
                    let own = self.ran.own.get(&(layer, Cutoff::Entries));
                    let forcing: Vec<usize> = (own.into_iter())
                        .flat_map(|own| own.range(start..start + count).map(|(&row, _)| row))
                        .collect();
                    if value == Value::Output && !forcing.is_empty() {
                        self.replay((layer, start, size), &forcing, (&mut got, want));
                        values.bind(v, Bound::Buffer(upload(b, &got)?))?;
                    }
                    self.depart((layer, value), (start, size), (&got, want));
                }
                Role::Logits => {}
            }
        }
        Ok(())
    }
}

/// A file of the reference's run.
struct Recorded(Safetensors<Mmap>);

impl Recorded {
    fn open(path: &Path) -> Self {
        // SAFETY: nothing changes the reference's records while the test runs.
        Self(
            unsafe { Safetensors::map(path) }.unwrap_or_else(|e| panic!("{}: {e}", path.display())),
        )
    }

    /// Tensor `name`'s type, its shape and its bytes, if it has it.
    fn tensor(&self, name: &str) -> Option<(String, Vec<usize>, &[u8])> {
        if let Some(view) = self.0.get(name) {
            let desc = view.desc();
            return Some((
                format!("{:?}", desc.dtype),
                desc.shape.clone(),
                view.bytes(),
            ));
        }
        let raw = self.0.raw(name)?;
        Some((raw.dtype.to_owned(), raw.shape.to_vec(), raw.bytes))
    }

    /// `f32` tensor `name`, `[rows, width]`, by row.
    fn floats(&self, name: &str) -> Option<Vec<Vec<f32>>> {
        let view: TensorView<'_> = self.0.get(name)?;
        let width = view.desc().shape.get(1).copied().unwrap_or(1);
        let values = view.to_f32s().unwrap();
        Some(values.chunks(width).map(<[f32]>::to_vec).collect())
    }

    /// Integer tensor `name` (`I32` or `I64`), `[rows, width]`, by row.
    fn ints(&self, name: &str) -> Option<Vec<Vec<i64>>> {
        let (dtype, shape, bytes) = self.tensor(name)?;
        let values: Vec<i64> = match dtype.as_str() {
            "I32" => (bytes.as_chunks::<4>().0.iter())
                .map(|&b| i64::from(i32::from_le_bytes(b)))
                .collect(),
            "I64" => (bytes.as_chunks::<8>().0.iter())
                .map(|&b| i64::from_le_bytes(b))
                .collect(),
            other => panic!("{name}: integers of {other}"),
        };
        let width = shape.get(1).copied().unwrap_or(1);
        Some(values.chunks(width).map(<[i64]>::to_vec).collect())
    }

    /// Mask `name` (`BOOL` or `U8`), `[rows, width]`, by row.
    fn masks(&self, name: &str) -> Option<Vec<Vec<u8>>> {
        let (dtype, shape, bytes) = self.tensor(name)?;
        assert_matches!(dtype.as_str(), "BOOL" | "U8", "{name}: a mask");
        Some(bytes.chunks(shape[1]).map(<[u8]>::to_vec).collect())
    }

    /// The sum of counts `name`, one a row.
    fn total(&self, name: &str) -> Option<i64> {
        Some(self.ints(name)?.iter().flatten().sum())
    }
}

/// A prompt the reference ran: its name, its tokens and its run's directory.
struct Prompt {
    name: String,
    tokens: Vec<u32>,
    dir: PathBuf,
}

impl Prompt {
    /// The reference's records of each layer of a model of `c`.
    fn layers(&self, c: &Config) -> Vec<Recorded> {
        let file = |l: usize| self.dir.join(format!("layers.{l}.safetensors"));
        let count = c.layers.len();
        assert!(!file(count).exists(), "{} ran more layers", self.name);
        (0..count).map(|l| Recorded::open(&file(l))).collect()
    }
}

/// The paths environment variable `name` lists.
fn paths(name: &str) -> Vec<PathBuf> {
    let listed = env::var_os(name).unwrap_or_else(|| panic!("{name}"));
    env::split_paths(&listed).collect()
}

/// The path environment variable `name` names.
fn path(name: &str) -> PathBuf {
    PathBuf::from(env::var_os(name).unwrap_or_else(|| panic!("{name}")))
}

/// The prompt the reference ran in `dir`: its name from its `run.json`, its tokens from its `.tok` file among `DEEPSEEK_V41_CUT_PROMPTS`,
/// which are the tokens the reference read, in a run of `arithmetic`.
fn prompt(dir: &Path, arithmetic: &str) -> Prompt {
    let run: Json =
        serde_json::from_str(&fs::read_to_string(dir.join("run.json")).unwrap()).unwrap();
    let name = run["prompt"].as_str().unwrap().to_owned();
    assert_eq!(run["arithmetic"], arithmetic, "{name}'s run");
    let file = paths("DEEPSEEK_V41_CUT_PROMPTS")
        .into_iter()
        .find(|p| {
            p.file_name()
                .and_then(|f| f.to_str())
                .and_then(|f| f.split('.').next())
                == Some(&name)
        })
        .unwrap_or_else(|| panic!("no .tok file of prompt {name}"));
    let tokens: Vec<u32> = (fs::read_to_string(&file).unwrap().split_whitespace())
        .map(|t| t.parse().unwrap())
        .collect();
    let read = Recorded::open(&dir.join("logits.safetensors"))
        .ints("tokens")
        .unwrap();
    let read: Vec<i64> = read.into_iter().flatten().collect();
    assert!(
        read.iter()
            .copied()
            .eq(tokens.iter().map(|&t| i64::from(t))),
        "{name}: the reference read other tokens than {}",
        file.display()
    );
    assert_eq!(
        run["rows"].as_u64(),
        u64::try_from(tokens.len()).ok(),
        "{name}'s rows"
    );
    Prompt {
        name,
        tokens,
        dir: dir.to_owned(),
    }
}

/// The prompts of the runs of `arithmetic` that environment variable `name` lists, none the calibrating one.
fn prompts_of<T>(name: &str, arithmetic: &str, calibrated: &Calibrated<T>) -> Vec<Prompt> {
    let prompts: Vec<Prompt> = (paths(name).iter())
        .map(|d| prompt(d, arithmetic))
        .collect();
    assert!(
        prompts.iter().all(|p| p.tokens != calibrated.tokens),
        "a checked prompt is the calibrating one, {}",
        calibrated.prompt
    );
    prompts
}

/// The bounds that a calibration froze in the file that environment variable `name` names.
fn calibrated<T: DeserializeOwned + fmt::Debug>(name: &str) -> Calibrated<T> {
    let text = fs::read_to_string(path(name)).unwrap();
    let calibrated: Calibrated<T> = serde_json::from_str(&text).unwrap();
    assert_eq!(
        calibrated.cut,
        cut_document(),
        "the bounds are of another cut"
    );
    eprintln!(
        "calibrated on {}, {} rows: measured {:?}, bounds {:?}",
        calibrated.prompt,
        calibrated.tokens.len(),
        calibrated.measured,
        calibrated.bounds
    );
    calibrated
}

/// Freezes `bounds`, made of what `prompt` `measured`, in the file that environment variable `name` names.
fn freeze<T: Serialize + fmt::Debug>(name: &str, prompt: Prompt, measured: T, bounds: T) {
    let calibrated = Calibrated {
        prompt: prompt.name,
        tokens: prompt.tokens,
        cut: cut_document(),
        measured,
        bounds,
    };
    let file = path(name);
    let text = serde_json::to_string_pretty(&calibrated).unwrap();
    fs::write(&file, text + "\n").unwrap();
    eprintln!(
        "measured {:?}, bounds {:?}; written to {}",
        calibrated.measured,
        calibrated.bounds,
        file.display()
    );
}

/// What `model` on `b` read of `prompt` in chunks of `chunk` rows, following `follow` of the reference's.
fn recorded<B: Runs, A: CutModel<B>>(
    b: &B,
    model: (&A, usize),
    prompt: &Prompt,
    follow: Follow<'_>,
) -> Ran {
    let c = &cut_config();
    let reference = prompt.layers(c);
    let route = model.0.routing();
    let mut record = Record::new((c, route), prompt, &reference, follow);
    let logits = read(b, model, &prompt.tokens, &mut record);
    record.done(logits, model.1)
}

/// A row's selections against the reference's at a cutoff of a layer: the least share the score-error rule needs, if any does, and
/// whether it takes them under the bound.
#[derive(Clone, Copy, Debug)]
struct Selection {
    row: usize,
    /// Whether both selected the same.
    same: bool,
    needed: Option<f32>,
    within: bool,
}

/// What a layer's selections came to at a cutoff.
#[derive(Default)]
struct Selected {
    rows: Vec<Selection>,
    /// rheon's own selections where the reference's are forced, which the rule must take too, on what the rows read last.
    own: Vec<Selection>,
    /// Rows left out, and why.
    apart: BTreeMap<&'static str, usize>,
}

/// What a layer came to.
#[derive(Default)]
struct Layer {
    cutoffs: BTreeMap<Cutoff, Selected>,
    /// Each row's largest error of the experts' weights, normalized, rheon's own and the forced ones apart.
    weights: Vec<(usize, f32)>,
    /// The reference's eligible and excluded counts at each cutoff, summed over the rows.
    counts: BTreeMap<Cutoff, [i64; 2]>,
}

/// Row `row`'s selection `got` against the reference's `want`, by the reference's `scores`, its eligible scores' scale its largest in
/// magnitude, under `bound`.
fn select(
    row: usize,
    (got, want): (&[i64], &[i64]),
    scores: &[f32],
    bound: Option<f32>,
) -> Selection {
    let scale = (scores.iter())
        .filter(|s| s.is_finite())
        .fold(0f32, |m, s| m.max(s.abs()));
    let needed =
        allowance_needed(got, want, scores).map(|a| if a == 0.0 { 0.0 } else { a / scale });
    let within = bound.is_some_and(|share| picked_alike_by(got, want, scores, &|_| share * scale));
    Selection {
        row,
        same: kept_places(got) == kept_places(want),
        needed,
        within,
    }
}

/// What a layer is checked by: the model's settings, what rheon read, the reference's records of the layer and their directory, the
/// layer, and the bounds if checked.
struct Checked<'a> {
    c: &'a Config,
    ran: &'a Ran,
    r: Recorded,
    dir: &'a Path,
    layer: usize,
    bounds: Option<&'a Bounds>,
}

impl Checked<'_> {
    /// Rows of the prompt.
    const fn rows(&self) -> usize {
        self.ran.logits.len() / self.c.vocab
    }

    /// The layer's selections `got` of `rows` at `cutoff` against the reference's `want`, by its `scores`, and rheon's own where the
    /// reference's are forced.
    fn selected(
        &self,
        cutoff: Cutoff,
        (got, want): (&[Vec<i64>], &[Vec<i64>]),
        scores: &[Vec<f32>],
        rows: impl Iterator<Item = usize>,
    ) -> Selected {
        let bound = self.bounds.copied().map(|mut b| *cutoff.of(&mut b));
        let one = |row: usize, got: &[i64]| select(row, (got, &want[row]), &scores[row], bound);
        let own = self.ran.own.get(&(self.layer, cutoff));
        Selected {
            rows: rows.map(|row| one(row, &got[row])).collect(),
            own: (own.into_iter().flatten())
                .map(|(&row, picks)| one(row, picks))
                .collect(),
            apart: BTreeMap::new(),
        }
    }

    /// The candidate source's blocks, by the best score of each, the newest pinned: +∞ on both sides, out of the row's scale as any
    /// score that isn't finite.
    fn blocks(&self) -> Option<Selected> {
        let (want, got) = (self.r.masks("candidates")?, self.ran.candidates.as_ref()?);
        let (_, params) = self.c.candidates?;
        let (rows, ratio) = (self.rows(), self.c.layers[self.layer].ratio);
        let scores = self
            .r
            .floats("scores")
            .unwrap_or_else(|| panic!("candidates without scores"));
        let blocks: Vec<Vec<f32>> = (0..rows)
            .map(|row| block_scores(&scores[row][..seen(row, ratio)], params.block))
            .collect();
        let kept = |masks: &[Vec<u8>], row: usize| {
            kept_blocks(&masks[row][..seen(row, ratio)], params.block)
        };
        let want: Vec<Vec<i64>> = (0..rows).map(|row| kept(&want, row)).collect();
        let got: Vec<Vec<i64>> = (0..rows).map(|row| kept(got, row)).collect();
        Some(self.selected(Cutoff::Blocks, (&got, &want), &blocks, 0..rows))
    }

    /// The entries an index picks, by their scores, compared where its picks are passed on, and inside the candidates where both have
    /// the same.
    fn entries(&self) -> Option<Selected> {
        let want = self.r.ints("picks")?;
        let rows = self.rows();
        let Some(got) = self.ran.picks.get(&self.layer) else {
            let apart = BTreeMap::from([(UNREAD, rows)]);
            return Some(Selected {
                apart,
                ..Selected::default()
            });
        };
        let ratio = self.c.layers[self.layer].ratio;
        let scores: Vec<Vec<f32>> = (self
            .r
            .floats("scores")
            .unwrap_or_else(|| panic!("picks without scores")))
        .into_iter()
        .enumerate()
        .map(|(row, s)| s[..seen(row, ratio)].to_vec())
        .collect();
        let same: Vec<bool> = match (self.c.candidates, &self.ran.candidates) {
            (Some((source, _)), Some(masks)) if self.c.reads_candidates(self.layer) => {
                let records = format!("layers.{source}.safetensors");
                let theirs = Recorded::open(&self.dir.join(&records))
                    .masks("candidates")
                    .unwrap_or_else(|| panic!("no candidates in {records}"));
                let ratio = self.c.layers[source].ratio;
                (0..rows)
                    .map(|row| masks[row] == theirs[row][..seen(row, ratio)])
                    .collect()
            }
            _ => vec![true; rows],
        };
        let apart = same.iter().filter(|&&s| !s).count();
        let compared = (0..rows).filter(|&row| same[row]);
        let mut selected = self.selected(Cutoff::Entries, (got, &want), &scores, compared);
        if apart > 0 {
            selected.apart.insert("other candidates", apart);
        }
        Some(selected)
    }

    /// The experts, by their biased scores; and of each row, the largest error of their weights, normalized to a sum of one, and again
    /// of rheon's own where the reference's are forced.
    fn experts(&self) -> Option<(Selected, Vec<(usize, f32)>)> {
        let (want, biased) = (self.r.ints("experts")?, self.r.floats("router.biased")?);
        let (weights, scores) = (self.r.floats("weights")?, self.r.floats("router.scores")?);
        let route = &self.ran.routes[self.layer];
        let got: Vec<Vec<i64>> = (route.iter())
            .map(|row| row.iter().map(|&(id, _)| i64::from(id)).collect())
            .collect();
        let rows = self.rows();
        for row in &biased {
            assert_eq!(row.len(), self.c.experts.routed, "the reference's experts");
        }
        let selected = self.selected(Cutoff::Experts, (&got, &want), &biased, 0..rows);
        let normalized = |mut pairs: Vec<(i64, f32)>| {
            pairs.sort_by_key(|&(id, _)| id);
            let sum: f32 = pairs.iter().map(|&(_, w)| w).sum();
            assert!(
                sum > 0.0 && pairs.iter().all(|(_, w)| w.is_finite()),
                "layer {}: experts' weights {pairs:?}",
                self.layer
            );
            (pairs.into_iter())
                .map(|(id, w)| (id, w / sum))
                .collect::<Vec<_>>()
        };
        let error = |row: usize, picks: &[(u16, f32)], same: bool| {
            let ours: Vec<(i64, f32)> = picks.iter().map(|&(id, w)| (i64::from(id), w)).collect();
            // The reference's weights, or of other experts than it picked, its scores of them, which its weights would be of.
            let theirs = if same {
                (want[row].iter().copied())
                    .zip(weights[row].iter().copied())
                    .collect()
            } else {
                let score = |id: i64| scores[row][usize::try_from(id).unwrap()];
                ours.iter().map(|&(id, _)| (id, score(id))).collect()
            };
            let (ours, theirs) = (normalized(ours), normalized(theirs));
            let worst = (ours.iter().zip(&theirs))
                .map(|(&(_, g), &(_, w))| (g - w).abs())
                .fold(0f32, f32::max);
            (row, worst)
        };
        // Where the reference's experts are forced, rheon's own weights too.
        let own = selected.own.iter().map(|s| {
            let picks = &self.ran.own_weights[&(self.layer, s.row)];
            // Normalizing would hide a scale of their own: a row's weights sum to the same whatever its experts are.
            let sum = |picks: &[(u16, f32)]| picks.iter().map(|&(_, w)| w).sum::<f32>();
            let (ours, forced) = (sum(picks), sum(&route[s.row]));
            assert!(
                (ours - forced).abs() <= WEIGHTS_ROUNDED * forced.abs(),
                "layer {}, row {}: experts' weights of {ours} in all for {forced}",
                self.layer,
                s.row
            );
            error(s.row, picks, s.same)
        });
        let errors = (0..rows)
            .map(|row| error(row, &route[row], selected.rows[row].same))
            .chain(own)
            .collect();
        Some((selected, errors))
    }
}

/// Layer `layer` of `ran` against the reference's records in `dir`, under `bounds` if checked.
fn layer(c: &Config, ran: &Ran, (dir, layer): (&Path, usize), bounds: Option<&Bounds>) -> Layer {
    let r = Recorded::open(&dir.join(format!("layers.{layer}.safetensors")));
    let mut out = Layer::default();
    for cutoff in [Cutoff::Blocks, Cutoff::Entries, Cutoff::Experts] {
        let name = cutoff.name();
        if let (Some(eligible), Some(excluded)) = (
            r.total(&format!("{name}.eligible")),
            r.total(&format!("{name}.excluded")),
        ) {
            out.counts.insert(cutoff, [eligible, excluded]);
        }
    }
    let checked = Checked {
        c,
        ran,
        r,
        dir,
        layer,
        bounds,
    };
    if let Some(blocks) = checked.blocks() {
        out.cutoffs.insert(Cutoff::Blocks, blocks);
    }
    if let Some(entries) = checked.entries() {
        out.cutoffs.insert(Cutoff::Entries, entries);
    }
    if let Some((experts, weights)) = checked.experts() {
        out.cutoffs.insert(Cutoff::Experts, experts);
        out.weights = weights;
    }
    // Each layer's records hold what its kind of layer selects.
    let has = |cutoff| out.cutoffs.contains_key(&cutoff);
    assert!(has(Cutoff::Experts), "layer {layer}: no experts recorded");
    assert_eq!(
        has(Cutoff::Entries),
        c.indexes(layer),
        "layer {layer}: picks"
    );
    let blocks = c.candidates_read(layer);
    assert_eq!(has(Cutoff::Blocks), blocks, "layer {layer}: candidates");
    out
}

/// Each layer of `ran`, a read of `prompt`, against the reference's records, under `bounds` if checked.
fn layers(c: &Config, prompt: &Prompt, ran: &Ran, bounds: Option<&Bounds>) -> Vec<Layer> {
    (0..c.layers.len())
        .map(|at| layer(c, ran, (&prompt.dir, at), bounds))
        .collect()
}

/// Every row's logits of the reference's run of `prompt`.
fn reference_logits(prompt: &Prompt) -> Vec<Vec<f32>> {
    let logits = Recorded::open(&prompt.dir.join("logits.safetensors")).floats("logits");
    let logits = logits.unwrap();
    assert_eq!(logits.len(), prompt.tokens.len(), "{}'s rows", prompt.name);
    logits
}

/// Prints what each of `layers`, of prompt `name`, came to: each recorded value's rows that aren't the reference's bytes, of `departed`;
/// at each cutoff, the rows compared, those whose selections differ and the most of a row's scale the score-error rule needs, and the
/// rows left out; the experts' weights' worst error; the reference's eligible and excluded counts.
fn report(name: &str, layers: &[Layer], departed: &BTreeMap<(usize, Value), BTreeSet<usize>>) {
    let mut totals: BTreeMap<Cutoff, [i64; 2]> = BTreeMap::new();
    for (at, layer) in layers.iter().enumerate() {
        let mut line = format!("{name}, layer {at}:");
        for value in [Value::Input, Value::Output, Value::Streams] {
            if let Some(rows) = departed.get(&(at, value)).filter(|rows| !rows.is_empty()) {
                let first: Vec<_> = rows.iter().take(8).collect();
                write!(
                    line,
                    " {} departs at {} rows {first:?};",
                    value.name(),
                    rows.len()
                )
                .unwrap();
            }
        }
        for (cutoff, selected) in &layer.cutoffs {
            let differ = selected.rows.iter().filter(|r| !r.same).count();
            let needed = (selected.rows.iter())
                .map(|r| r.needed.unwrap_or(f32::INFINITY))
                .fold(0f32, f32::max);
            write!(
                line,
                " {}: {differ} of {} rows differ, needing {needed:.3e};",
                cutoff.name(),
                selected.rows.len()
            )
            .unwrap();
            if !selected.own.is_empty() {
                let differ = selected.own.iter().filter(|r| !r.same).count();
                let needed = (selected.own.iter())
                    .map(|r| r.needed.unwrap_or(f32::INFINITY))
                    .fold(0f32, f32::max);
                write!(
                    line,
                    " {} forced, {differ} of rheon's own differing, needing {needed:.3e};",
                    selected.own.len()
                )
                .unwrap();
            }
            for (why, rows) in &selected.apart {
                write!(line, " {rows} rows apart ({why});").unwrap();
            }
        }
        if !layer.weights.is_empty() {
            let worst = layer.weights.iter().fold(0f32, |m, &(_, w)| m.max(w));
            write!(
                line,
                " weights within {worst:.3e} in {} comparisons;",
                layer.weights.len()
            )
            .unwrap();
        }
        for (cutoff, [eligible, excluded]) in &layer.counts {
            write!(
                line,
                " {} {eligible} eligible, {excluded} excluded;",
                cutoff.name()
            )
            .unwrap();
            let total = totals.entry(*cutoff).or_default();
            total[0] += eligible;
            total[1] += excluded;
        }
        eprintln!("{line}");
    }
    for (cutoff, [eligible, excluded]) in totals {
        eprintln!(
            "{name}: {} {eligible} eligible, {excluded} excluded in all",
            cutoff.name()
        );
    }
}

/// The first of a layer's values and selections that departs from the reference's at a row or one before it: the layer, what
/// departs, and the rows at or before that row where it does.
struct Traced {
    layer: usize,
    item: Item,
    rows: Vec<Selection>,
}

impl fmt::Display for Traced {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "first departs at layer {}'s {}, rows",
            self.layer,
            self.item.name()
        )?;
        for r in &self.rows {
            write!(f, " {}", r.row)?;
            if let Item::Cutoff(_) = self.item {
                let within = if r.within { "within" } else { "past" };
                write!(f, " ({within} the allowance, needing {:?})", r.needed)?;
            }
        }
        Ok(())
    }
}

/// What a row's logits past `E` are traced to: of `ran`'s `layers`, the first value or selection, in the order a layer makes them,
/// that departs from the reference's at that row or one before it; the experts' weights where they are past `bounds`.
fn trace(layers: &[Layer], ran: &Ran, bounds: Option<&Bounds>, row: usize) -> Option<Traced> {
    let departing = |r: usize| Selection {
        row: r,
        same: false,
        needed: None,
        within: false,
    };
    for (at, layer) in layers.iter().enumerate() {
        for item in Item::ORDER {
            let rows: Vec<Selection> = match item {
                Item::Value(value) => (ran.departed.get(&(at, value)).into_iter())
                    .flat_map(|rows| rows.range(..=row).map(|&r| departing(r)))
                    .collect(),
                Item::Cutoff(cutoff) => (layer.cutoffs.get(&cutoff).into_iter())
                    .flat_map(|s| s.rows.iter().filter(|r| r.row <= row && !r.same).copied())
                    .collect(),
                Item::Weights => (layer.weights.iter())
                    .filter(|&&(r, worst)| r <= row && bounds.is_some_and(|b| worst > b.weights))
                    .map(|&(r, _)| departing(r))
                    .collect(),
            };
            if !rows.is_empty() {
                return Some(Traced {
                    layer: at,
                    item,
                    rows,
                });
            }
        }
    }
    None
}

/// What a trace of row `row` says, if anything departs.
fn traced(layers: &[Layer], ran: &Ran, bounds: Option<&Bounds>, row: usize) -> String {
    trace(layers, ran, bounds, row).map_or_else(
        || "no layer's recorded value or selection departs: the head's logits do".into(),
        |t| t.to_string(),
    )
}

/// A prompt read following the reference's selections: what it read, and how its layers compare.
struct Compared {
    ran: Ran,
    layers: Vec<Layer>,
}

/// `prompt` read by `model` on `b`, following the reference's selections as `answers` prove them, and compared under `bounds`, if
/// checked.
fn compared<B: Runs, A: CutModel<B>>(
    b: &B,
    model: (&A, usize),
    (prompt, answers): (&Prompt, &Answers),
    bounds: Option<&Bounds>,
) -> Compared {
    let ran = recorded(b, model, prompt, Follow::Selections(Some(answers)));
    let layers = layers(&cut_config(), prompt, &ran, bounds);
    Compared { ran, layers }
}

#[test]
#[ignore = "needs a cut of DeepSeek-V4.1 and the reference's run of a calibrating prompt: see this file's docs"]
fn the_bounds_are_measured_on_a_prompt_apart_and_frozen() {
    let calibrating = prompt(&path("DEEPSEEK_V41_CUT_CALIBRATION"), ORDERED);
    let answers = Answers::read();
    let (c, compared) = on_cut!(cores(), |b, model, chunk| {
        let how = (&calibrating, &answers);
        (cut_config(), compared(b, (model, chunk), how, None))
    });
    ask(&compared.ran.requests);
    let (ran, layers) = (&compared.ran, &compared.layers);
    report(&calibrating.name, layers, &ran.departed);
    let unproven = unproven(&calibrating.name, &compared);
    assert!(unproven.is_empty(), "{}", unproven.join("\n"));
    let want = reference_logits(&calibrating);
    let mut measured = Bounds::default();
    // A row whose own selections still differ, at a near tie the values' errors moved, is left out of E's measure: in a check, one
    // past E is traced to them.
    let apart = differing(layers);
    for (row, (got, want)) in ran.logits.chunks(c.vocab).zip(&want).enumerate() {
        assert!(
            got.iter().chain(want).all(|v| v.is_finite()),
            "row {row}: a logit isn't finite"
        );
        let share = logits_share(got, want);
        if !apart.contains(&row) && share > measured.logits {
            measured.logits = share;
            let traced = traced(layers, ran, None, row);
            eprintln!("row {row}: logits {share:e} of the largest apart; {traced}");
        }
    }
    eprintln!("rows whose selections differ, left out of E's measure: {apart:?}");
    let all = layers.iter().enumerate().flat_map(|(at, layer)| {
        (layer.cutoffs.iter()).flat_map(move |(&cutoff, s)| {
            (s.rows.iter().chain(&s.own)).map(move |r| (at, cutoff, r))
        })
    });
    for (layer, cutoff, r) in all {
        let needed = r.needed.unwrap_or_else(|| {
            panic!(
                "layer {layer}, row {}: {} no allowance takes",
                r.row,
                cutoff.name()
            )
        });
        let bound = cutoff.of(&mut measured);
        *bound = bound.max(needed);
    }
    for layer in layers {
        for &(_, worst) in &layer.weights {
            measured.weights = measured.weights.max(worst);
        }
    }
    let mut bounds = measured.times(MARGIN);
    bounds.logits = bounds.logits.max(TARGET);
    bounds.weights = bounds.weights.max(WEIGHTS_ROUNDED);
    let at = if measured.logits * MARGIN <= TARGET {
        "at"
    } else {
        "past"
    };
    eprintln!("E's coefficient {at} the target's {TARGET:e}");
    freeze("DEEPSEEK_V41_CUT_BOUNDS", calibrating, measured, bounds);
}

/// What leaves `compared` unproven: each row whose own picks were forced where the reference's attention with rheon's picks doesn't give
/// rheon's output, but the rows of `prompt` in [`EXCEPTIONS`]; and each cutoff with rows left out, but of
/// an index whose picks no later layer reads.
fn unproven(prompt: &str, compared: &Compared) -> Vec<String> {
    let excepted = |row: usize| EXCEPTIONS.iter().any(|&(n, r, _)| n == prompt && r == row);
    let replays = (compared.ran.replays.iter())
        .filter(|&(&(_, row), &same)| !same && !excepted(row))
        .map(|(&(layer, row), _)| {
            format!("{prompt}, layer {layer}, row {row}: the reference's attention with rheon's picks doesn't give rheon's output")
        });
    let apart = compared.layers.iter().enumerate().flat_map(|(at, layer)| {
        layer.cutoffs.iter().flat_map(move |(cutoff, selected)| {
            let apart = selected.apart.iter().filter(|&(&why, _)| why != UNREAD);
            apart.map(move |(why, rows)| {
                format!(
                    "{prompt}, layer {at}: {rows} rows' {} not compared ({why})",
                    cutoff.name()
                )
            })
        })
    });
    replays.chain(apart).collect()
}

/// Checks that the prompts `compared` read are together long enough that every index of a model of `c` leaves entries out.
fn long_enough(c: &Config, compared: &[Compared]) {
    for index in (0..c.layers.len()).filter(|&l| c.indexes(l)) {
        let left = (compared.iter())
            .filter_map(|s| s.layers[index].counts.get(&Cutoff::Entries))
            .any(|&[_, excluded]| excluded > 0);
        assert!(left, "no row is past the cutoff of layer {index}'s index");
    }
}

/// The rows whose own selections differ from the reference's at some cutoff of `layers`.
fn differing(layers: &[Layer]) -> BTreeSet<usize> {
    (layers.iter())
        .flat_map(|layer| layer.cutoffs.values())
        .flat_map(|selected| selected.rows.iter())
        .filter(|r| !r.same)
        .map(|r| r.row)
        .collect()
}

#[test]
#[ignore = "needs a cut of DeepSeek-V4.1, the reference's runs of the checked prompts and the calibrated bounds: see this file's docs"]
fn the_cpu_reads_each_prompt_as_the_reference_within_the_calibrated_bounds() {
    let calibrated: Calibrated = calibrated("DEEPSEEK_V41_CUT_BOUNDS");
    let bounds = calibrated.bounds;
    let prompts = prompts_of("DEEPSEEK_V41_CUT_RUNS", ORDERED, &calibrated);
    let answers = Answers::read();
    let (c, compared) = on_cut!(cores(), |b, model, chunk| {
        let all: Vec<Compared> = (prompts.iter())
            .map(|p| compared(b, (model, chunk), (p, &answers), Some(&bounds)))
            .collect();
        (cut_config(), all)
    });
    let requests: Vec<Request> = (compared.iter())
        .flat_map(|s| s.ran.requests.iter().cloned())
        .collect();
    ask(&requests);
    long_enough(&c, &compared);
    let mut failures = Vec::new();
    // Blocks and entries excluded, of the indices that pick inside the candidates.
    let mut excluded = [0i64; 2];
    for (prompt, compared) in prompts.iter().zip(&compared) {
        let (name, ran, layers) = (&prompt.name, &compared.ran, &compared.layers);
        report(name, layers, &ran.departed);
        failures.extend(unproven(name, compared));
        for (at, layer) in layers.iter().enumerate() {
            for (cutoff, selected) in &layer.cutoffs {
                for row in selected
                    .rows
                    .iter()
                    .chain(&selected.own)
                    .filter(|r| !r.within)
                {
                    let needs = row.needed;
                    failures.push(format!(
                        "{name}, layer {at}, row {}: {} past the score-error rule's allowance ({needs:?} needed)",
                        row.row,
                        cutoff.name(),
                    ));
                }
            }
            for &(row, worst) in layer.weights.iter().filter(|&&(_, w)| w > bounds.weights) {
                failures.push(format!(
                    "{name}, layer {at}, row {row}: experts' weights {worst:.3e} apart"
                ));
            }
            excluded[0] += layer.counts.get(&Cutoff::Blocks).map_or(0, |c| c[1]);
            if c.reads_candidates(at) {
                excluded[1] += layer.counts.get(&Cutoff::Entries).map_or(0, |c| c[1]);
            }
        }
        let want = reference_logits(prompt);
        let mut past = 0;
        for (row, (got, want)) in ran.logits.chunks(c.vocab).zip(&want).enumerate() {
            let Err(e) = logits_within(got, want, bounds.logits) else {
                continue;
            };
            let cap = (EXCEPTIONS.iter())
                .find(|&&(n, r, _)| n == name && r == row)
                .map(|&(_, _, cap)| cap);
            match cap {
                Some(cap) if logits_within(got, want, cap).is_ok() => {
                    eprintln!("{name}, row {row}: {e}, allowed up to {cap:e}");
                }
                _ => {
                    past += 1;
                    let traced = traced(layers, ran, Some(&bounds), row);
                    failures.push(format!("{name}, row {row}: {e}; {traced}"));
                }
            }
        }
        let share = (ran.logits.chunks(c.vocab).zip(&want))
            .map(|(got, want)| logits_share(got, want))
            .fold(0f32, f32::max);
        eprintln!(
            "{name}: {} rows, {past} past E = {:e} of each row's largest logit, the worst {share:e}; {} replays of rheon's own picks gave its output",
            want.len(),
            bounds.logits,
            ran.replays.values().filter(|&&same| same).count(),
        );
    }
    eprintln!(
        "blocks excluded {}, entries inside the candidates excluded {}",
        excluded[0], excluded[1]
    );
    if env::var_os("DEEPSEEK_V41_CUT_EXCLUDES").is_some() {
        assert!(
            excluded.iter().all(|&e| e > 0),
            "both cutoffs exclude: {excluded:?}"
        );
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Keeps every stage's outputs of a read in `dir`, and each route as it lands.
struct Keep<'s> {
    dir: PathBuf,
    /// Each step's routes, by its first row and the layer.
    routes: BTreeMap<(usize, usize), Routing>,
    /// How many parts each output has, by the step's first row, the stage and the output.
    parts: BTreeMap<(usize, usize, usize), usize>,
    /// The params of its attention's states, and what they keep after each step, by the prompt's rows read.
    states: &'s States,
    caches: BTreeMap<usize, Caches>,
    /// What the CPU itself made of the rows where it followed the reference's selections.
    own: Own,
}

/// What rheon made of its own selections, by the layer and the row.
#[derive(Default)]
struct Own {
    /// Each index's picks, and the attention output of them.
    reads: BTreeMap<(usize, usize), (Vec<i64>, Vec<u8>)>,
    /// Each router's experts and their weights.
    experts: BTreeMap<(usize, usize), Vec<(u16, f32)>>,
}

/// The params of each attention state, by its number: the same on every backend.
type States = BTreeMap<u16, StateParams<rheon::cpu::Backend>>;

/// What each attention state keeps, by its number.
type Caches = BTreeMap<u16, StateBytes>;

impl Keep<'_> {
    /// The file of part `part` of output `output` of stage `stage` of the step from row `start`.
    fn file(&self, start: usize, (stage, output, part): (usize, usize, usize)) -> PathBuf {
        self.dir
            .join(format!("{start:07}-{stage:04}-{output:02}-{part:02}.bin"))
    }

    /// The parts that `self` kept of output `output` of stage `stage` of the step from row `start`.
    fn parts(&self, start: usize, (stage, output): (usize, usize)) -> Vec<Vec<u8>> {
        let parts = self
            .parts
            .get(&(start, stage, output))
            .copied()
            .unwrap_or(0);
        (0..parts)
            .map(|part| fs::read(self.file(start, (stage, output, part))).unwrap())
            .collect()
    }
}

impl<B: Runs> Watch<B> for Keep<'_> {
    fn watch(
        &mut self,
        b: &B,
        chunk: &Chunk<'_, B>,
        at: At,
        values: &mut Bindings<B>,
    ) -> Result<()> {
        let At::Ran(stage) = at else {
            let done = (self.routes.range((chunk.start, 0)..(chunk.start + 1, 0)))
                .map(|(&(_, layer), _)| layer)
                .collect();
            for (layer, _, route) in chunk.landed(values, &done) {
                self.routes.insert((chunk.start, layer), route);
            }
            return Ok(());
        };
        fs::create_dir_all(&self.dir)?;
        for (output, &v) in chunk.plan.stages()[stage].outputs.iter().enumerate() {
            let parts = bytes_of(b, values, v)?;
            self.parts.insert((chunk.start, stage, output), parts.len());
            for (part, bytes) in parts.iter().enumerate() {
                fs::write(self.file(chunk.start, (stage, output, part)), bytes)?;
            }
        }
        Ok(())
    }
    fn read(&mut self, b: &B, rows: usize, sequence: &Seq<B>) {
        self.caches.insert(rows, caches(b, self.states, sequence));
    }
}

/// Has `keep` keep a read that follows the reference's, as `record` makes and compares it.
struct Followed<'r, 'k, 's> {
    record: Record<'r>,
    keep: &'k mut Keep<'s>,
}

impl<B: Runs> Watch<B> for Followed<'_, '_, '_> {
    fn watch(
        &mut self,
        b: &B,
        chunk: &Chunk<'_, B>,
        at: At,
        values: &mut Bindings<B>,
    ) -> Result<()> {
        self.record.watch(b, chunk, at, values)?;
        self.keep.watch(b, chunk, at, values)
    }

    fn read(&mut self, b: &B, rows: usize, sequence: &Seq<B>) {
        self.keep.read(b, rows, sequence);
    }
}

/// The cut's settings, its spec, and the params of its attention's states, numbered as the spec numbers them.
fn states() -> (Config, Resolved<DeepSeekChoices>, States) {
    let (dir, _) = cut_settings();
    let document = cut_document();
    let c = DeepSeek4Family::config(&document).unwrap();
    let resolved = cut_spec(&c);
    let format = BlockFloat::deserialize(&document["quantization_config"]).unwrap();
    // SAFETY: nothing changes the cut's files while the test runs.
    let tensors = unsafe { Checkpoint::map(&dir) }.unwrap();
    let states = state_params_of(&cpu(), (&c, resolved.layout()), (&format, &tensors));
    (c, resolved, states)
}

/// The tensors of `bf16` that an attention state of `params` keeps, each by its name and its width: not the raw rows of a group begun,
/// which the group's entry shows once made.
fn tensors_of(params: &StateParams<rheon::cpu::Backend>) -> Vec<(&'static str, usize)> {
    let tensors: &[RowTensor] = match params {
        Or::Second(Or::First(p)) => &p.tensors,
        Or::Second(Or::Second(p)) => p.pooled(),
        Or::First(_) => panic!("an attention state that isn't rows"),
    };
    let names: &[&str] = match tensors {
        [_] => &["window rows"],
        _ => &["entries", "index keys"],
    };
    assert_eq!(names.len(), tensors.len());
    assert!(tensors.iter().all(|t| t.dtype == DType::BF16));
    (names.iter().copied())
        .zip(tensors.iter().map(|t| t.width))
        .collect()
}

/// How far values are from the CPU's.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize)]
struct Apart {
    /// The most of one, as a share of its row's largest in magnitude.
    share: f32,
    /// The most steps of `bf16` of one.
    steps: u32,
    /// Values that aren't the CPU's, and all.
    values: [usize; 2],
    /// Rows with such a value, and all.
    rows: [usize; 2],
    /// Values more than [`STEP`] of their row's largest apart.
    far: usize,
}

impl Apart {
    /// `bf16` values `got` against the CPU's `want`, in rows of `width`, but rows `without`.
    fn of(got: &[u8], want: &[u8], width: usize, without: &BTreeSet<usize>) -> Self {
        let (got, want) = (values::floats(T, got), values::floats(T, want));
        let mut apart = Self::default();
        let rows = got.chunks(width).zip(want.chunks(width)).enumerate();
        for (_, (g, w)) in rows.filter(|(row, _)| !without.contains(row)) {
            let values = (g.iter().zip(w)).filter(|(g, w)| g.to_bits() != w.to_bits());
            let count = values.clone().count();
            apart.values[0] += count;
            apart.values[1] += w.len();
            apart.rows[0] += usize::from(count > 0);
            apart.rows[1] += 1;
            if count == 0 {
                continue;
            }
            let largest = w.iter().fold(0f32, |m, v| m.max(v.abs()));
            let near = |&(g, w): &(&f32, &f32)| (g - w).abs() <= STEP * largest;
            apart.far += count - values.clone().filter(near).count();
            let finite = g.iter().chain(w).all(|v| v.is_finite());
            let share = if finite {
                logits_share(g, w)
            } else {
                f32::INFINITY
            };
            apart.share = apart.share.max(share);
            let steps = values.map(|(&g, &w)| steps_apart(g, w)).max();
            apart.steps = apart.steps.max(steps.unwrap_or(0));
        }
        apart
    }

    /// `self` and `other` together.
    fn and(self, other: Self) -> Self {
        let sum = |a: [usize; 2], b: [usize; 2]| [a[0] + b[0], a[1] + b[1]];
        Self {
            share: self.share.max(other.share),
            steps: self.steps.max(other.steps),
            values: sum(self.values, other.values),
            rows: sum(self.rows, other.rows),
            far: self.far + other.far,
        }
    }
}

/// What Metal's stages came to against the CPU's, or a bound of each: of every kind of `bf16` output and cache, and of each cutoff, the
/// allowance of each score as a share of the row's largest eligible score in magnitude.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
struct Staged {
    values: BTreeMap<String, Apart>,
    blocks: f32,
    entries: f32,
    /// At least the most an expert's weight is off by.
    experts: f32,
}

impl Staged {
    /// The bounds that `self`, measured, gives: each share and allowance [`MARGIN`] times it, each share at least [`STEP`], but of
    /// [`COPIED`] stages none.
    fn bounds(&self) -> Self {
        let mut bounds = self.clone();
        for (kind, apart) in &mut bounds.values {
            apart.share = if COPIED.contains(&kind.as_str()) {
                0.0
            } else {
                (apart.share * MARGIN).max(STEP)
            };
        }
        for allowance in [&mut bounds.blocks, &mut bounds.entries, &mut bounds.experts] {
            *allowance *= MARGIN;
        }
        bounds
    }
}

/// Feeds each stage of a read the outputs that `kept` kept of the stage before, once it has compared its own with them.
struct Fed<'k> {
    c: &'k Config,
    /// The spec of the model, which numbers its states.
    resolved: &'k Resolved<DeepSeekChoices>,
    /// The reference's records of each layer, for its scores.
    reference: Vec<Recorded>,
    kept: &'k Keep<'k>,
    /// The bounds, if checked.
    bounds: Option<&'k Staged>,
    measured: Staged,
    failures: Vec<String>,
    /// Outputs compared and outputs that were the kept bytes.
    compared: [usize; 2],
    /// The worst share of the mixes, the experts' weights and the logits.
    worst: [f32; 3],
    /// The step's first row, and the layers whose routes it has compared.
    at: (usize, BTreeSet<usize>),
    /// Routes compared.
    routes: usize,
    /// Rows whose index picked otherwise: as the CPU itself did, their attention's output compared with what it made of them, and
    /// others, whose output is only finite.
    swapped: [usize; 2],
    /// Rows of other experts than the CPU's: as the CPU itself chose, their weights compared with its own, and others.
    rerouted: [usize; 2],
    /// The step's picks by each index, its rows' and how many the CPU's are, until its keys are compared.
    picks: Vec<(usize, Vec<Vec<i64>>, Vec<usize>)>,
    /// Rows picked otherwise than the CPU's with an entry among the exchanged whose key differs, and without.
    why: [usize; 2],
    /// The most that a row's picks would need were no entry set apart for its key, as a share of the row's scale: reported.
    unparted: f32,
}

impl Fed<'_> {
    /// Prints what the read of the prompt `name` came to, but its kinds.
    fn print(&self, name: &str) {
        let [compared, same] = self.compared;
        let [mixes, weights, logits] = self.worst;
        eprintln!(
            "{name}: {compared} outputs compared, {same} the CPU's bytes; the worst mix {mixes:e} of the largest (bound {MIXES_ON_METAL:e}), \
             experts' weight {weights:e} (bound {WEIGHTS_ON_METAL:e}), logits {logits:e} of the row's largest (bound {LOGITS_ON_METAL:e}); \
             blocks needing {:e} of the row's scale, entries {:e}, experts {:e}; \
             {} rows picked otherwise, {} of them as the CPU itself did, their attention compared with its own, and {} with only a finite \
             one; {} with an entry exchanged whose key differs, and {:e} needed were none set apart; of rows of other experts, {} as the \
             CPU itself chose and {} not",
            self.measured.blocks,
            self.measured.entries,
            self.measured.experts,
            self.swapped.iter().sum::<usize>(),
            self.swapped[0],
            self.swapped[1],
            self.why[0],
            self.unparted,
            self.rerouted[0],
            self.rerouted[1]
        );
    }

    /// `bf16` values `got` of kind `kind`, named `name`, against the CPU's `want`, in rows of `width`, but rows `without`.
    fn near(
        &mut self,
        (kind, name): (&str, &str),
        (got, want): (&[u8], &[u8]),
        (width, without): (usize, &BTreeSet<usize>),
    ) {
        let apart = Apart::of(got, want, width, without);
        let all = self.measured.values.entry(kind.to_owned()).or_default();
        *all = all.and(apart);
        if apart.share > STEP {
            let size = width * 2;
            let rows: Vec<(usize, f32)> = (got.chunks(size).zip(want.chunks(size)))
                .map(|(g, w)| Apart::of(g, w, width, &BTreeSet::new()).share)
                .enumerate()
                .filter(|&(row, share)| share > STEP && !without.contains(&row))
                .collect();
            eprintln!("{name}: past a step of the row's largest, (row, share) {rows:?}");
        }
        let left = (without.iter())
            .flat_map(|&row| values::floats(T, &got[row * width * 2..][..width * 2]));
        let finite = apart.share.is_finite() && left.into_iter().all(f32::is_finite);
        let within = self.bounds.is_none_or(|b| {
            let bound = b.values.get(kind).map_or(0.0, |b| b.share);
            apart.values[0] == 0 || apart.share <= bound && bound > 0.0
        });
        if !finite || !within {
            self.failures.push(format!("{name}: {apart:?}"));
        }
    }

    /// Selections `got` of the rows from `start` at `cutoff` of `layer` against the CPU's `want`, by the reference's scores.
    fn selected(
        &mut self,
        (layer, cutoff): (usize, Cutoff),
        start: usize,
        (got, want): (&[Vec<i64>], &[Vec<i64>]),
        scores: &[Vec<f32>],
    ) {
        let bound = self.bounds.map(|b| match cutoff {
            Cutoff::Blocks => b.blocks,
            Cutoff::Entries => b.entries,
            Cutoff::Experts => b.experts,
        });
        let mut most = 0f32;
        for (i, (got, want)) in got.iter().zip(want).enumerate() {
            let row = select(start + i, (got, want), &scores[i], bound);
            most = most.max(row.needed.unwrap_or(f32::INFINITY));
            if !row.same {
                let only = |of: &[i64], other: &[i64]| -> Vec<i64> {
                    of.iter().copied().filter(|p| !other.contains(p)).collect()
                };
                eprintln!(
                    "layer {layer}'s {}, row {}: {:?} for {:?}, needing {:?}",
                    cutoff.name(),
                    row.row,
                    only(got, want),
                    only(want, got),
                    row.needed
                );
            }
            if row.needed.is_none() || bound.is_some() && !row.within {
                self.failures.push(format!(
                    "layer {layer}'s {}, row {}: past the allowance, needing {:?}",
                    cutoff.name(),
                    row.row,
                    row.needed
                ));
            }
        }
        let measured = match cutoff {
            Cutoff::Blocks => &mut self.measured.blocks,
            Cutoff::Entries => &mut self.measured.entries,
            Cutoff::Experts => &mut self.measured.experts,
        };
        *measured = measured.max(most);
    }

    /// Picks `got` of the rows from `start` of `layer`'s index, as many as `counts`: the best by the reference's scores among the
    /// entries but those `apart`, whose keys aren't the CPU's.
    fn picked(
        &mut self,
        layer: usize,
        start: usize,
        (got, counts): (&[Vec<i64>], &[usize]),
        apart: &BTreeSet<usize>,
    ) {
        let want = self.reference[layer].ints("picks").unwrap();
        let scores = self.scores(layer, start..start + got.len());
        let bound = self.bounds.map(|b| b.entries);
        let same = |got: &[i64], want: &[i64]| kept_places(got) == kept_places(want);
        for (i, (got, &count)) in got.iter().zip(counts).enumerate() {
            let (row, scores) = (start + i, &scores[i]);
            let scale = (scores.iter())
                .filter(|s| s.is_finite())
                .fold(0f32, |m, s| m.max(s.abs()));
            let Some(needed) = allowance_among(got, count, scores, apart) else {
                self.failures
                    .push(format!("layer {layer}'s entries, row {row}: {got:?}"));
                continue;
            };
            let of_scale = |needed: f32| if needed == 0.0 { 0.0 } else { needed / scale };
            let share = of_scale(needed);
            self.measured.entries = self.measured.entries.max(share);
            let unparted = allowance_among(got, count, scores, &BTreeSet::new()).unwrap();
            self.unparted = self.unparted.max(of_scale(unparted));
            if !same(got, &want[row]) {
                let moved = (kept_places(got).iter().chain(&kept_places(&want[row]))).any(|&p| {
                    apart.contains(&usize::try_from(p).unwrap())
                        && got.contains(&p) != want[row].contains(&p)
                });
                self.why[usize::from(!moved)] += 1;
            }
            if bound.is_some_and(|bound| share > bound) {
                self.failures.push(format!(
                    "layer {layer}'s entries, row {row}: {share:e} of the row's scale past the cutoff"
                ));
            }
        }
    }

    /// Output `got` of a stage of kind `kind`, `name`, of the rows from `start`, against `want`, by what it is: logits and a mix's parts
    /// within their bounds; picks and candidates by the score-error rule; every other, of `bf16`, within its kind's bound.
    fn compare(
        &mut self,
        (kind, name): (&str, &str),
        (got, want): (&[Vec<u8>], &[Vec<u8>]),
        (role, mix): (Option<Role>, bool),
        (start, rows): (usize, usize),
        without: &BTreeSet<usize>,
    ) {
        self.compared[0] += 1;
        self.compared[1] += usize::from(got == want);
        let sizes = |parts: &[Vec<u8>]| parts.iter().map(Vec::len).collect::<Vec<_>>();
        if sizes(got) != sizes(want) {
            let (got, want) = (sizes(got), sizes(want));
            self.failures
                .push(format!("{name}: {got:?} bytes for {want:?}"));
            return;
        }
        for (part, (got, want)) in got.iter().zip(want).enumerate() {
            let size = got.len() / rows;
            match role {
                Some(Role::Logits) => {
                    let (g, w) = (floats(got), floats(want));
                    let vocab = g.len() / rows;
                    for (row, (g, w)) in g.chunks(vocab).zip(w.chunks(vocab)).enumerate() {
                        self.worst[2] = self.worst[2].max(logits_share(g, w));
                        if let Err(e) = logits_within(g, w, LOGITS_ON_METAL) {
                            self.failures.push(format!("{name}, row {row}: {e}"));
                        }
                    }
                }
                Some(Role::Picks(layer)) => {
                    let picks = |bytes: &[u8]| bytes.chunks(size).map(places).collect::<Vec<_>>();
                    let count = |row: &Vec<i64>| kept_places(row).len();
                    let counts = picks(want).iter().map(count).collect();
                    self.picks.push((layer, picks(got), counts));
                }
                Some(Role::Candidates(layer)) => {
                    let block = self.c.candidates.unwrap().1.block;
                    let ratio = self.c.layers[layer].ratio;
                    let blocks = |bytes: &[u8]| -> Vec<Vec<i64>> {
                        (bytes.chunks(size).enumerate())
                            .map(|(i, mask)| kept_blocks(&mask[..seen(start + i, ratio)], block))
                            .collect()
                    };
                    let scores: Vec<Vec<f32>> = (self.scores(layer, start..start + rows).iter())
                        .map(|s| block_scores(s, block))
                        .collect();
                    let of = (layer, Cutoff::Blocks);
                    self.selected(of, start, (&blocks(got), &blocks(want)), &scores);
                }
                _ if mix => {
                    let (g, w) = (floats(got), floats(want));
                    let share = logits_share(&g, &w);
                    self.worst[0] = self.worst[0].max(share);
                    let finite = g.iter().chain(&w).all(|v| v.is_finite());
                    if !finite || share > MIXES_ON_METAL {
                        self.failures.push(format!(
                            "{name}, part {part}: {share:e} of the largest apart"
                        ));
                    }
                }
                // Every other output is of `bf16`.
                _ => self.near((kind, name), (got, want), (size / 2, without)),
            }
        }
    }

    /// The experts and weights `got` of `layer`'s route of the rows from `start`, against the CPU's `want`; of other experts than the
    /// reference's that the CPU followed, against the CPU's own, where it chose them too.
    fn weighed(
        &mut self,
        (layer, start): (usize, usize),
        got: &[Vec<(u16, f32)>],
        want: &[Vec<(u16, f32)>],
    ) {
        let alike = |a: &[(u16, f32)], b: &[(u16, f32)]| {
            a.iter().map(|&(id, _)| id).eq(b.iter().map(|&(id, _)| id))
        };
        for (i, (got, want)) in got.iter().zip(want).enumerate() {
            let row = start + i;
            let want = if alike(got, want) {
                want
            } else {
                let own = self.kept.own.experts.get(&(layer, row));
                let own = own.filter(|own| alike(got, own));
                self.rerouted[usize::from(own.is_none())] += 1;
                let Some(own) = own else {
                    if !got.iter().all(|(_, w)| w.is_finite()) {
                        self.failures
                            .push(format!("layer {layer}'s route, row {row}: {got:?}"));
                    }
                    continue;
                };
                own
            };
            let worst = (got.iter().zip(want))
                .map(|(&(_, g), &(_, w))| (g - w).abs() / w.abs().max(1.0))
                .fold(0f32, f32::max);
            self.worst[1] = self.worst[1].max(worst);
            self.measured.experts = self.measured.experts.max(worst);
            if let Err(e) = chose_alike(got, want, WEIGHTS_ON_METAL) {
                self.failures
                    .push(format!("layer {layer}'s route, row {row}: {e}"));
            }
        }
    }

    /// The reference's scores of the entries that each of `rows` of `layer` sees.
    fn scores(&self, layer: usize, rows: Range<usize>) -> Vec<Vec<f32>> {
        let ratio = self.c.layers[layer].ratio;
        let scores = self.reference[layer].floats("scores").unwrap();
        rows.map(|row| scores[row][..seen(row, ratio)].to_vec())
            .collect()
    }
}

impl<B: Runs> Watch<B> for Fed<'_> {
    fn watch(
        &mut self,
        b: &B,
        chunk: &Chunk<'_, B>,
        at: At,
        values: &mut Bindings<B>,
    ) -> Result<()> {
        let start = chunk.start;
        if self.at.0 != start {
            self.at = (start, BTreeSet::new());
        }
        let At::Ran(stage) = at else {
            for (layer, v, got) in chunk.landed(values, &self.at.1) {
                self.at.1.insert(layer);
                self.routes += 1;
                let want = &self.kept.routes[&(start, layer)];
                assert_eq!(
                    got.rows.len(),
                    want.rows.len(),
                    "layer {layer}'s route's rows"
                );
                let (got, rows) = (picks_of(&got), picks_of(want));
                let ids = |picks: &[Vec<(u16, f32)>]| -> Vec<Vec<i64>> {
                    (picks.iter())
                        .map(|row| row.iter().map(|&(id, _)| i64::from(id)).collect())
                        .collect()
                };
                let (ours, theirs) = (ids(&got), ids(&rows));
                let biased = self.reference[layer].floats("router.biased").unwrap();
                let scores = &biased[start..start + chunk.rows];
                self.selected((layer, Cutoff::Experts), start, (&ours, &theirs), scores);
                self.weighed((layer, start), &got, &rows);
                values.bind(v, Bound::Route(want.clone()))?;
            }
            return Ok(());
        };
        let block = &chunk.plan.stages()[stage].block;
        // Rows whose index picks otherwise than the CPU's read: what its attention makes of them is of other entries. Where the CPU
        // itself picked the same, before it followed the reference, its output of them is the one to compare with.
        let (mut swapped, mut own) = (BTreeSet::new(), BTreeMap::new());
        for (output, &v) in chunk.plan.stages()[stage].outputs.iter().enumerate() {
            if let Some(&Role::Picks(layer)) = chunk.roles.get(&v) {
                let got = bytes_of(b, values, v)?;
                let want = self.kept.parts(start, (stage, output));
                let size = got[0].len() / chunk.rows;
                let pairs = got[0].chunks(size).zip(want[0].chunks(size)).enumerate();
                let other =
                    |(g, w): (&[u8], &[u8])| kept_places(&places(g)) != kept_places(&places(w));
                for (row, (g, _)) in pairs.filter(|&(_, pair)| other(pair)) {
                    let read = self.kept.own.reads.get(&(layer, start + row));
                    match read.filter(|(picks, _)| kept_places(picks) == kept_places(&places(g))) {
                        Some((_, output)) => {
                            own.insert(row, output);
                        }
                        None => {
                            swapped.insert(row);
                        }
                    }
                }
            }
        }
        self.swapped[0] += own.len();
        self.swapped[1] += swapped.len();
        for (output, &v) in chunk.plan.stages()[stage].outputs.iter().enumerate() {
            let got = bytes_of(b, values, v)?;
            let want = self.kept.parts(start, (stage, output));
            let name = format!("rows from {start}, stage {stage} ({block:?}), output {output}");
            if got.is_empty() && want.is_empty() {
                continue;
            }
            let kind = format!("{block:?}");
            let kind = kind.split(' ').next().unwrap();
            let role = chunk.roles.get(&v).copied();
            let what = (role, values.mix(v).is_ok());
            let mut compared = want.clone();
            if let Some(Role::Value(_, Value::Output)) = role {
                for (&row, &output) in &own {
                    compared[0][row * output.len()..][..output.len()].copy_from_slice(output);
                }
            }
            self.compare(
                (kind, &name),
                (&got, &compared),
                what,
                (start, chunk.rows),
                &swapped,
            );
            replace(b, values, v, &want)?;
        }
        Ok(())
    }

    fn read(&mut self, b: &B, rows: usize, sequence: &Seq<B>) {
        let kept = self.kept;
        let ours = caches(b, kept.states, sequence);
        for (number, params) in kept.states {
            let (got, want) = (&ours[number], &kept.caches[&rows][number]);
            let each = tensors_of(params)
                .into_iter()
                .zip(got.0.iter().zip(&want.0));
            for ((kind, width), (got, want)) in each {
                let name = format!("after {rows} rows, state {number}'s {kind}");
                assert_eq!(got.len(), want.len(), "{name}");
                self.near((kind, &name), (got, want), (width, &BTreeSet::new()));
            }
        }
        for (layer, picks, counts) in mem::take(&mut self.picks) {
            let source = self.c.layers[layer].entries.unwrap();
            let state = self.resolved.state(&entries_name(source)).unwrap();
            let (_, width) = tensors_of(&kept.states[&state])[1];
            let keys = ours[&state].0[1].chunks(width * 2);
            let theirs = kept.caches[&rows][&state].0[1].chunks(width * 2);
            let apart: BTreeSet<usize> = (keys.zip(theirs).enumerate())
                .filter(|(_, (got, want))| got != want)
                .map(|(entry, _)| entry)
                .collect();
            self.picked(layer, rows - picks.len(), (&picks, &counts), &apart);
        }
    }
}

/// Reads `prompts` on the CPU, then on Metal, each stage fed the CPU's inputs; under `bounds`, if checked. Prints what each came to, and
/// gives what they measured together and what failed.
fn fed_stage_by_stage(prompts: &[Prompt], bounds: Option<&Staged>) -> (Staged, Vec<String>) {
    let root = Path::new(env!("CARGO_TARGET_TMPDIR")).join("deepseek4-cut-stages");
    if root.exists() {
        fs::remove_dir_all(&root).unwrap();
    }
    let (c, resolved, states) = states();
    let kept: Vec<Keep<'_>> = on_cut!(cores(), |b, model, chunk| {
        (prompts.iter())
            .map(|p| {
                let mut keep = Keep {
                    dir: root.join(&p.name),
                    routes: BTreeMap::new(),
                    parts: BTreeMap::new(),
                    states: &states,
                    caches: BTreeMap::new(),
                    own: Own::default(),
                };
                let reference = p.layers(&c);
                let follow = Follow::Selections(None);
                let record = Record::new((&c, model.routing()), p, &reference, follow);
                let keep_all = &mut keep;
                let mut followed = Followed {
                    record,
                    keep: keep_all,
                };
                let logits = read(b, (model, chunk), &p.tokens, &mut followed);
                let mut ran = followed.record.done(logits, chunk);
                // Its scores are the reference's then, which Metal's picks are compared by.
                let departed: Vec<_> = (ran.departed.iter())
                    .filter(|(_, rows)| !rows.is_empty())
                    .collect();
                assert!(departed.is_empty(), "{}: {departed:?}", p.name);
                let own: Vec<_> = (ran.own.iter())
                    .map(|(&(layer, cutoff), rows)| (layer, cutoff.name(), rows.len()))
                    .collect();
                eprintln!(
                    "{}: rheon's CPU makes the reference's bytes, following its selections at (layer, cutoff, rows) {own:?}",
                    p.name
                );
                keep.own = Own {
                    reads: (mem::take(&mut ran.outputs).into_iter())
                        .map(|((layer, row), output)| {
                            let picks = ran.own[&(layer, Cutoff::Entries)][&row].clone();
                            ((layer, row), (picks, output))
                        })
                        .collect(),
                    experts: mem::take(&mut ran.own_weights),
                };
                keep
            })
            .collect()
    });
    let fed: Vec<Fed<'_>> = on_cut!(awake(), |b, model, chunk| {
        (prompts.iter().zip(&kept))
            .map(|(p, kept)| {
                let mut fed = Fed {
                    c: &c,
                    resolved: &resolved,
                    reference: p.layers(&c),
                    kept,
                    bounds,
                    measured: Staged::default(),
                    failures: Vec::new(),
                    compared: [0; 2],
                    worst: [0.0; 3],
                    at: (usize::MAX, BTreeSet::new()),
                    routes: 0,
                    swapped: [0; 2],
                    rerouted: [0; 2],
                    picks: Vec::new(),
                    why: [0; 2],
                    unparted: 0.0,
                };
                read(b, (model, chunk), &p.tokens, &mut fed);
                let steps = p.tokens.len().div_ceil(chunk);
                let routes = c.layers.len() * steps;
                assert_eq!(fed.routes, routes, "{}: routes compared", p.name);
                assert_eq!(kept.routes.len(), routes, "{}: routes kept", p.name);
                fed
            })
            .collect()
    });
    fs::remove_dir_all(&root).unwrap();
    let (mut measured, mut failures) = (Staged::default(), Vec::new());
    for (Prompt { name, .. }, fed) in prompts.iter().zip(fed) {
        fed.print(name);
        for (kind, apart) in fed.measured.values {
            let bound = bounds.map(|b| b.values.get(&kind).map_or(0.0, |b| b.share));
            eprintln!("{name}, {kind}: {apart:?} (bound {bound:?})");
            let all = measured.values.entry(kind).or_default();
            *all = all.and(apart);
        }
        measured.blocks = measured.blocks.max(fed.measured.blocks);
        measured.entries = measured.entries.max(fed.measured.entries);
        measured.experts = measured.experts.max(fed.measured.experts);
        failures.extend(fed.failures.into_iter().map(|f| format!("{name}: {f}")));
    }
    (measured, failures)
}

#[test]
#[ignore = "needs a cut of DeepSeek-V4.1 and the reference's run of a calibrating prompt: see this file's docs"]
fn metals_bounds_are_measured_on_a_prompt_apart_and_frozen() {
    let calibrating = [prompt(&path("DEEPSEEK_V41_CUT_CALIBRATION"), ORDERED)];
    let (measured, failures) = fed_stage_by_stage(&calibrating, None);
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    let bounds = measured.bounds();
    let [calibrating] = calibrating;
    let name = "DEEPSEEK_V41_CUT_METAL_BOUNDS";
    freeze(name, calibrating, measured, bounds);
}

#[test]
#[ignore = "needs a cut of DeepSeek-V4.1, the reference's runs of the checked prompts and Metal's calibrated bounds: see this file's docs"]
fn metal_fed_the_cpus_inputs_makes_the_cpus_outputs_stage_by_stage() {
    let calibrated: Calibrated<Staged> = calibrated("DEEPSEEK_V41_CUT_METAL_BOUNDS");
    let prompts = prompts_of("DEEPSEEK_V41_CUT_RUNS", ORDERED, &calibrated);
    let (_, failures) = fed_stage_by_stage(&prompts, Some(&calibrated.bounds));
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// `prompts` read by `model` on `b`, following nothing.
fn chained<B: Runs, A: CutModel<B>>(b: &B, model: (&A, usize), prompts: &[Prompt]) -> Vec<Ran> {
    (prompts.iter())
        .map(|p| recorded(b, model, p, Follow::Nothing))
        .collect()
}

/// Prints how each of `ran`, a read of each of `prompts` by a model of `c`, compares with the reference's run of it, each row past
/// `bounds` traced and the selections that differ counted, and writes it to `file`.
fn report_chained(c: &Config, prompts: &[Prompt], ran: &[Ran], bounds: &Bounds, file: &Path) {
    let mut reports = serde_json::Map::new();
    for (prompt, ran) in prompts.iter().zip(ran) {
        let name = &prompt.name;
        let layers = layers(c, prompt, ran, Some(bounds));
        report(name, &layers, &ran.departed);
        let want = reference_logits(prompt);
        let mut past = Vec::new();
        for (row, (got, want)) in ran.logits.chunks(c.vocab).zip(&want).enumerate() {
            if let Err(e) = logits_within(got, want, bounds.logits) {
                let traced = traced(&layers, ran, Some(bounds), row);
                eprintln!("{name}, row {row}: {e}; {traced}");
                past.push(json!({ "row": row, "error": e.to_string(), "traced": traced }));
            }
        }
        let differ: Vec<Json> = (layers.iter().enumerate())
            .flat_map(|(at, layer)| {
                (layer.cutoffs.iter()).map(move |(cutoff, selected)| {
                    let rows: Vec<usize> = (selected.rows.iter())
                        .filter(|r| !r.same)
                        .map(|r| r.row)
                        .collect();
                    json!({
                        "layer": at,
                        "cutoff": cutoff.name(),
                        "compared": selected.rows.len(),
                        "differ": rows,
                        "apart": selected.apart,
                    })
                })
            })
            .collect();
        let disagreements: usize = (differ.iter())
            .map(|d| d["differ"].as_array().map_or(0, Vec::len))
            .sum();
        let apart: usize = (layers.iter().flat_map(|l| l.cutoffs.values()))
            .flat_map(|s| s.apart.values())
            .sum();
        eprintln!(
            "{name}: {} rows, {} past E = {:e}; {disagreements} selections differ across the cutoffs, {apart} not compared",
            want.len(),
            past.len(),
            bounds.logits
        );
        let summary = json!({
            "rows": want.len(),
            "bound": bounds.logits,
            "past": past,
            "selections": differ,
        });
        reports.insert(name.clone(), summary);
    }
    let text = serde_json::to_string_pretty(&Json::Object(reports)).unwrap();
    fs::write(file, text + "\n").unwrap();
    eprintln!("written to {}", file.display());
}

#[test]
#[ignore = "needs a cut of DeepSeek-V4.1, the reference's runs of the checked prompts and the calibrated bounds: see this file's docs"]
fn metal_chained_against_the_reference_is_reported() {
    let calibrated: Calibrated = calibrated("DEEPSEEK_V41_CUT_BOUNDS");
    let prompts = prompts_of("DEEPSEEK_V41_CUT_RUNS", ORDERED, &calibrated);
    let (c, ran) = on_cut!(awake(), |b, model, chunk| {
        let ran = chained(b, (model, chunk), &prompts);
        (cut_config(), ran)
    });
    let file = path("DEEPSEEK_V41_CUT_REPORT");
    report_chained(&c, &prompts, &ran, &calibrated.bounds, &file);
}

#[test]
#[ignore = "needs a cut of DeepSeek-V4.1, the reference's runs in torch's order and the calibrated bounds: see this file's docs"]
fn the_cpu_against_the_reference_in_torchs_order_is_reported() {
    let calibrated: Calibrated = calibrated("DEEPSEEK_V41_CUT_BOUNDS");
    let prompts = prompts_of("DEEPSEEK_V41_CUT_TORCH_RUNS", TORCH, &calibrated);
    let (c, ran) = on_cut!(cores(), |b, model, chunk| {
        let ran = chained(b, (model, chunk), &prompts);
        (cut_config(), ran)
    });
    let file = path("DEEPSEEK_V41_CUT_TORCH_REPORT");
    report_chained(&c, &prompts, &ran, &calibrated.bounds, &file);
}
