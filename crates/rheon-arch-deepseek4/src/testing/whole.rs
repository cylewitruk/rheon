//! The made-up DeepSeek-V4.1 whole, on any backend, built of its spec: loading it, its steps, and the invariances it holds to whatever
//! the cuts, checks and sequences beside. Its hand loader's model beside it ([`by_hand`]), whose bytes its baselines hold the spec's to.

use std::{collections::BTreeMap, fs, sync::Arc};

use rheon_core::{
    Architecture, Completion as _, Cut, DType, Drive, Error, ExpertCatalog, ExpertKey, ExpertStore,
    Profile, ReadBack, Result, Routing, Sequence, Step, TableRows, TensorDesc, TensorSource,
    TensorView,
    ir::{Bindings, Block, Bound, Effect, PlanCtx, Scored, StepPlan, StepShape, ValueKind},
    lower::Arch,
};
use rheon_decoder::{
    Layout, Work,
    spec::{Built, LoadCx, LoadMixer as _, OpenTables, build_shared},
};
use rheon_experts::{Resident, SourceReader};
use rheon_layers::{
    base::Loader,
    moe::{MoeBlock, OnHost, RouteSteps, Swiglu},
};
use rheon_quant_fp::{BlockFloat, ScaledRows};
use rheon_states::{KeptPaired, Or, State};
use rheon_testing::{
    baselines::{StateBytes, state_bytes},
    host::HostRows,
    values,
};
use rheon_tokens::Tokens;
use rheon_weights_safetensors::Safetensors;

use super::{attention_uses, fixtures, ints};
use crate::{
    Config, DeepSeek, DeepSeekChoices, DeepSeekOps, Experts, HOME, SparseSpec, SparseState,
    catalog, load, spec, token_map,
};

/// What a backend runs the whole model with, and reads back.
pub trait Runs:
    DeepSeekOps<BlockFloat> + RouteSteps + MoeBlock<Swiglu, BlockFloat> + ReadBack + Clone
{
}

impl<B> Runs for B where
    B: DeepSeekOps<BlockFloat> + RouteSteps + MoeBlock<Swiglu, BlockFloat> + ReadBack + Clone
{
}

/// The made-up model built of its spec, its experts from store `S`, each plane of its n-gram tables rows `H` that the host gathers:
/// by default every expert resident and the tables in memory.
pub type Model<B, S = Resident<B>, H = HostRows> = Built<DeepSeekChoices, B, BlockFloat, S, H>;

/// The same, loaded by its hand loader.
pub type ByHand<B, S = Resident<B>, H = HostRows> =
    DeepSeek<B, BlockFloat, S, OnHost, ScaledRows<H, H>>;

/// A sequence of model `A`.
pub type Seq<B, A = Model<B>> = Sequence<<A as Architecture<B>>::State, B>;

/// The made-up model's tensors, as the checkpoint stores them.
pub type Checkpoint = Safetensors<Vec<u8>>;

/// The fixture's settings, cut to their first `layers` layers.
pub fn config(layers: usize) -> Config {
    let text = fs::read_to_string(fixtures().path("model.json")).unwrap();
    let mut config: Config = serde_json::from_str(&text).unwrap();
    config.layers.truncate(layers);
    if let Some(n) = &mut config.ngrams {
        let kept: Vec<_> = (n.layers.iter().zip(&n.rows))
            .filter(|&(&l, _)| l < layers)
            .map(|(&l, &r)| (l, r))
            .collect();
        (n.layers, n.rows) = kept.into_iter().unzip();
    }
    if config.ngrams.as_ref().is_some_and(|n| n.layers.is_empty()) {
        config.ngrams = None;
    }
    config.candidates = config.candidates.filter(|&(at, _)| at < layers);
    config
}

/// The whole fixture model in `profile`.
pub fn profiled(profile: Profile) -> Config {
    Config {
        profile,
        ..config(usize::MAX)
    }
}

/// The made-up model of `config` on `b`, every expert held.
pub fn model<B: Runs>(b: &B, config: &Config) -> Model<B> {
    loaded(b, config, |map, count| (map, count), |rows| rows).unwrap()
}

/// The made-up model of `config` on `b`, its token map and count as `map` makes them of the tokenizer's, its tables' rows as `rows`
/// makes them of the checkpoint's.
pub fn loaded<B: Runs>(
    b: &B,
    config: &Config,
    map: impl FnOnce(Vec<u32>, u32) -> (Vec<u32>, u32),
    rows: impl Fn(Vec<u8>) -> Vec<u8>,
) -> Result<Model<B>> {
    let source = Arc::new(fixtures().file("model"));
    let store = |b: &B, catalog: &Arc<_>| resident(b, catalog, &source);
    loaded_with(b, (config, &*source), map, store, &planes(&*source, rows))
}

/// The made-up model of `config` on `b` by its hand loader, every expert held, its tables in memory.
pub fn by_hand<B: Runs>(b: &B, config: &Config) -> ByHand<B> {
    let source = Arc::new(fixtures().file("model"));
    let store = |b: &B, catalog: &Arc<_>| resident(b, catalog, &source);
    let open = planes(&*source, |rows| rows);
    by_hand_with(b, (config, &*source), store, &open).unwrap()
}

/// Every expert of `catalog`, held on `b`, read from `source`.
fn resident<B: Runs>(
    b: &B,
    catalog: &Arc<ExpertCatalog<Experts<BlockFloat>>>,
    source: &Arc<Checkpoint>,
) -> Result<Resident<B>> {
    let reader = SourceReader::new(Arc::clone(catalog), Arc::clone(source));
    let keys = catalog.layers().flat_map(|(layer, experts)| {
        (0..experts.count()).map(move |e| ExpertKey {
            layer,
            expert: u16::try_from(e).unwrap(),
        })
    });
    Resident::load(b, &reader, keys)
}

/// What opens each plane of a table of `source` as rows the host gathers, of the one tensor its names name, its bytes as `rows` makes
/// them.
pub fn planes<'s>(
    source: &'s impl TensorSource,
    rows: impl Fn(Vec<u8>) -> Vec<u8> + 's,
) -> impl Fn(&[String]) -> Result<HostRows> + 's {
    move |names| {
        let view = source.require_any(&names[0])?;
        let width = view.desc().shape[1];
        Ok(HostRows::new(DType::U8, width, rows(view.bytes().to_vec())))
    }
}

/// The fixture tokenizer's token map and count, as `map` makes them.
fn token_map_of(map: impl FnOnce(Vec<u32>, u32) -> (Vec<u32>, u32)) -> Result<(Arc<[u32]>, u32)> {
    let tokens = Tokens::from_tokenizer_json(fixtures().path("tokenizer.json"))
        .map_err(|e| Error::InvalidConfig(e.to_string()))?;
    let (ids, count) = token_map(&tokens)?;
    let (ids, count) = map(ids, count);
    Ok((ids.into(), count))
}

/// The made-up model of `config` built of its spec on `b`, its weights from `source`, its token map and count as `map` makes them of
/// the tokenizer's, its experts from the store that `store` makes of their catalog, each plane of its tables' rows as `open` opens it.
pub fn loaded_with<B: Runs, S, R>(
    b: &B,
    (config, source): (&Config, &impl TensorSource),
    map: impl FnOnce(Vec<u32>, u32) -> (Vec<u32>, u32),
    store: impl FnOnce(&B, &Arc<ExpertCatalog<Experts<BlockFloat>>>) -> Result<S>,
    open: &impl OpenTables<Rows = R>,
) -> Result<Model<B, S, R>>
where
    S: ExpertStore<B> + Send + Sync + 'static,
    R: TableRows,
{
    let format = super::format();
    let (map, count) = token_map_of(map)?;
    let resolved = spec(config, (&map, count), HOME)?.resolve()?;
    let resolved = Arc::new(resolved.typed(&format, source)?);
    let catalog = Arc::new(catalog(config, &format, source)?);
    let store = store(b, &catalog)?;
    let backend = Arc::new(b.clone());
    build_shared(resolved, backend, &format, source, (catalog, store), open)
}

/// The made-up model of `config` on `b` by its hand loader, its weights from `source`, its experts from the store that `store` makes of
/// their catalog, each plane of its tables' rows as `open` opens it.
pub fn by_hand_with<B: Runs, S, R>(
    b: &B,
    (config, source): (&Config, &impl TensorSource),
    store: impl FnOnce(&B, &Arc<ExpertCatalog<Experts<BlockFloat>>>) -> Result<S>,
    open: &impl OpenTables<Rows = R>,
) -> Result<ByHand<B, S, R>>
where
    S: ExpertStore<B> + Send + Sync + 'static,
    R: TableRows,
{
    let format = super::format();
    let catalog = Arc::new(catalog(config, &format, source)?);
    let store = store(b, &catalog)?;
    let (map, count) = token_map_of(|map, count| (map, count))?;
    let routed = |_: &B, _: &ExpertCatalog<Experts<BlockFloat>>, _: &S| Ok(OnHost);
    load(
        Arc::new(b.clone()),
        config,
        (&format, source),
        (catalog, store),
        routed,
        ((&map, count), open),
    )
}

/// What a step decided on its way: each route's picks, row by row, and each value that parts passed, as the host first saw them,
/// by their order in the plan.
#[derive(Debug, Default)]
pub struct Seen {
    /// Each row's experts and their weights, by expert.
    pub routes: BTreeMap<usize, Vec<Vec<(u16, f32)>>>,
    /// The bytes of each value that parts passed, by its order in the plan.
    pub passed: BTreeMap<usize, Vec<u8>>,
    /// How many routes and passed values the plan has.
    pub planned: [usize; 2],
}

impl Seen {
    /// Checks that `self` saw every route and passed value, and made the choices `want` made: the same experts, their weights within
    /// `part` of each other, and the same bytes passed.
    pub fn chose_as(&self, want: &Self, part: f32, name: &str) {
        for seen in [self, want] {
            let counts = [seen.routes.len(), seen.passed.len()];
            assert_eq!(
                counts, seen.planned,
                "{name}: routes and passed values seen"
            );
        }
        let keys = |seen: &Self| seen.routes.keys().copied().collect::<Vec<_>>();
        assert_eq!(keys(self), keys(want), "{name}: routes");
        for ((at, got), want) in self.routes.iter().zip(want.routes.values()) {
            assert_eq!(got.len(), want.len(), "{name}: route {at}'s rows");
            for (row, (got, want)) in got.iter().zip(want).enumerate() {
                if let Err(e) = chose_alike(got, want, part) {
                    panic!("{name}: route {at}, row {row}: {e}");
                }
            }
        }
        assert_eq!(self.passed, want.passed, "{name}: passed values");
    }
}

/// Whether a row's picks `got`, its experts and their weights by expert, are `want`'s: the same experts, their weights within `part`
/// of each other. Says how they aren't, if not.
pub fn chose_alike(got: &[(u16, f32)], want: &[(u16, f32)], part: f32) -> Result<(), String> {
    let ids = |picks: &[(u16, f32)]| picks.iter().map(|&(id, _)| id).collect::<Vec<_>>();
    if ids(got) != ids(want) {
        return Err(format!("experts {:?} for {:?}", ids(got), ids(want)));
    }
    for (&(id, g), &(_, w)) in got.iter().zip(want) {
        let close = (g - w).abs() <= part * w.abs().max(1.0);
        if !close {
            return Err(format!("expert {id}: {g} for {w}"));
        }
    }
    Ok(())
}

/// Each row's experts of `route` and their weights, by expert.
pub fn picks_of(route: &Routing) -> Vec<Vec<(u16, f32)>> {
    (route.rows.iter())
        .map(|row| {
            let mut picks: Vec<_> = (row.ids.iter().copied())
                .zip(row.weights.iter().copied())
                .collect();
            picks.sort_by_key(|&(id, _)| id);
            picks
        })
        .collect()
}

/// The plan of a step of `shape` of model `A` of `config` on `b`, which scores every row.
pub fn plan_of<B: Runs, A: Drive<B>>(b: &B, config: &A::Config, shape: StepShape) -> StepPlan<B> {
    A::plan(config, shape, &mut PlanCtx::new(b).scoring(Scored::Every)).unwrap()
}

/// Where a [watched step](step_watched) is when the host looks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum At {
    /// Stage `0` of the plan has run, and nothing after it has landed: its outputs may be read and replaced.
    Ran(usize),
    /// What lands at the cut has.
    Landed,
}

/// The scores of every row of a step of `plan`, by `model`, of `sequences` on `b`, each of its `tokens`, each keeping its first
/// `accepted`; staged as a check stages its rows if `checked`. Cut where the model lands, and after every stage if `every`; at each
/// cut, `watch` is told [`At::Ran`] of the stage before it if `every`, then [`At::Landed`]; and of the last stage once the step is
/// done, if `every`.
pub fn step_watched<B: Runs, A: Drive<B>>(
    b: &B,
    (model, plan): (&A, &StepPlan<B>),
    sequences: &mut [&mut Seq<B, A>],
    tokens: &[&[u32]],
    (accepted, checked): (&[usize], bool),
    every: bool,
    mut watch: impl FnMut(At, &mut Bindings<B>) -> rheon_core::Result<()>,
) -> Vec<f32> {
    let (cuts, lands) = model.cuts(plan);
    let count = plan.stages().len();
    let landed = |cut: &Cut| match cut {
        Cut::Land(stage) => Some(*stage),
        Cut::Submit(_) => None,
    };
    let lands: Vec<(usize, &A::Landing)> = cuts.iter().filter_map(landed).zip(&lands).collect();
    // Each cut the host lands at: its stage, and what lands there.
    let (cuts, mut lands) = if every {
        assert!(lands.iter().all(|&(stage, _)| (1..count).contains(&stage)));
        let at = |stage: usize| {
            let here = lands.iter().filter(|&&(at, _)| at == stage);
            (stage, here.map(|&(_, landing)| landing).collect())
        };
        let cuts = (1..count).map(Cut::Land).collect();
        (cuts, (1..count).map(at).collect::<Vec<_>>())
    } else {
        let each = lands.iter().map(|&(stage, landing)| (stage, vec![landing]));
        (cuts, each.collect())
    };
    lands.reverse();
    let queue = b.new_queue().unwrap();
    let mut step = Step::new(&queue);
    for (sequence, tokens) in sequences.iter_mut().zip(tokens) {
        if checked {
            step.stage_checked(sequence, tokens.len()).unwrap();
        } else {
            step.stage(sequence, tokens.len()).unwrap();
        }
    }
    let mut values = Bindings::new(plan);
    let bytes: Vec<u8> = tokens
        .iter()
        .flat_map(|t| t.iter())
        .flat_map(|t| t.to_le_bytes())
        .collect();
    let desc = TensorDesc::new(DType::U32, [bytes.len() / 4]);
    let input = b.upload(&TensorView::new(desc, &bytes).unwrap()).unwrap();
    values.bind(plan.inputs()[0], Bound::Buffer(input)).unwrap();
    let staged: Vec<&Seq<B, A>> = sequences.iter().map(|s| &**s).collect();
    step.encode_segmented(
        &queue,
        plan,
        &Arch(model),
        &mut values,
        &staged,
        &cuts,
        |at, values| {
            let (stage, landings) = lands.pop().unwrap();
            if every {
                at.wait()?;
                watch(At::Ran(stage - 1), values)?;
            }
            for landing in landings {
                model.land(at, landing, values)?;
            }
            watch(At::Landed, values)
        },
    )
    .unwrap();
    let done = step.submit(&queue).unwrap();
    done.done().wait_host().unwrap();
    done.finish(sequences, accepted).unwrap();
    let (t, _) = model.scores();
    let head = (plan.stages().iter())
        .find(|stage| stage.block == Block::Head)
        .unwrap();
    let bytes = b
        .read_back(values.buffer(head.outputs[0]).unwrap())
        .unwrap();
    if every {
        watch(At::Ran(count - 1), &mut values).unwrap();
    }
    values::floats(t, &bytes)
}

/// The scores of every row of a step of `shape` of `sequences` on `b`, each of its `tokens`, each keeping its first `accepted`;
/// staged as a check stages its rows if `checked`; and what it decided on its way.
pub fn step_seen<B: Runs, A: Drive<B>>(
    b: &B,
    (model, config): (&A, &A::Config),
    sequences: &mut [&mut Seq<B, A>],
    tokens: &[&[u32]],
    (shape, accepted, checked): (StepShape, &[usize], bool),
) -> (Vec<f32>, Seen) {
    let plan = plan_of::<B, A>(b, config, shape);
    let outputs = || {
        plan.stages()
            .iter()
            .flat_map(|stage| stage.outputs.iter().copied())
    };
    let passed: Vec<_> = outputs()
        .filter(|&value| plan.kind(value) == Some(ValueKind::Passed))
        .collect();
    let routes: Vec<_> = outputs()
        .filter(|&value| plan.kind(value) == Some(ValueKind::Route))
        .collect();
    let mut seen = Seen {
        planned: [routes.len(), passed.len()],
        ..Seen::default()
    };
    let shape = (accepted, checked);
    let scores = step_watched(
        b,
        (model, &plan),
        sequences,
        tokens,
        shape,
        false,
        |_, values| {
            for (at, &value) in routes.iter().enumerate() {
                if let Ok(route) = values.route(value) {
                    seen.routes.entry(at).or_insert_with(|| picks_of(route));
                }
            }
            // Once a route has landed, what came before it has run.
            if !seen.routes.is_empty() {
                for (at, &value) in passed.iter().enumerate() {
                    if let Ok(buffer) = values.buffer(value) {
                        let bytes = b.read_back(buffer)?;
                        seen.passed.entry(at).or_insert(bytes);
                    }
                }
            }
            Ok(())
        },
    );
    (scores, seen)
}

/// The scores alone of [`step_seen`].
pub fn step_of<B: Runs, A: Drive<B>>(
    b: &B,
    model: (&A, &A::Config),
    sequences: &mut [&mut Seq<B, A>],
    tokens: &[&[u32]],
    shape: (StepShape, &[usize], bool),
) -> Vec<f32> {
    step_seen(b, model, sequences, tokens, shape).0
}

/// The shape of a step of `rows` rows of one sequence, which keeps them all: a prompt chunk, or a token decoded.
pub fn shape_of(rows: usize) -> StepShape {
    if rows == 1 {
        StepShape::Decode { sequences: 1 }
    } else {
        StepShape::Prefill { tokens: rows }
    }
}

/// The scores of every row of `tokens`, a step of `sequence`, which keeps them all.
pub fn step<B: Runs, A: Drive<B>>(
    b: &B,
    model: (&A, &A::Config),
    sequence: &mut Seq<B, A>,
    tokens: &[u32],
) -> Vec<f32> {
    let shape = (shape_of(tokens.len()), &[tokens.len()][..], false);
    step_of(b, model, &mut [sequence], &[tokens], shape)
}

/// The fixture's tokens and the rows of its prompt.
pub fn tokens() -> (Vec<u32>, usize) {
    let r = fixtures().file("model_run");
    let tokens = ints(&r, "tokens")
        .into_iter()
        .map(|t| u32::try_from(t).unwrap())
        .collect();
    (tokens, usize::try_from(ints(&r, "prompt")[0]).unwrap())
}

/// The logits of every row of `config`'s model on `b` over the fixture's tokens, a prompt then a token at a time, and what each step
/// decided.
pub fn logits_seen<B: Runs>(b: &B, config: &Config) -> (Vec<f32>, Vec<Seen>) {
    let model = model(b, config);
    let sequence = Sequence::new(model.state().unwrap());
    logits_seen_of(b, (&model, model.config()), sequence)
}

/// The logits of every row of `model` on `b` over the fixture's tokens, read by `sequence`, a prompt then a token at a time, and what
/// each step decided.
pub fn logits_seen_of<B: Runs, A: Drive<B>>(
    b: &B,
    (model, config): (&A, &A::Config),
    mut sequence: Seq<B, A>,
) -> (Vec<f32>, Vec<Seen>) {
    let (tokens, prompt) = tokens();
    let mut steps = vec![&tokens[..prompt]];
    steps.extend(tokens[prompt..].chunks(1));
    let (mut scores, mut seen) = (Vec::new(), Vec::new());
    for rows in steps {
        let shape = (shape_of(rows.len()), &[rows.len()][..], false);
        let (got, decided) = step_seen(b, (model, config), &mut [&mut sequence], &[rows], shape);
        scores.extend(got);
        seen.push(decided);
    }
    (scores, seen)
}

/// The logits alone of [`logits_seen`].
pub fn logits<B: Runs>(b: &B, config: &Config) -> Vec<f32> {
    logits_seen(b, config).0
}

/// The n-grams' history each part of `layout`, a model of `c`, keeps of `sequence`, in order.
pub fn histories<B: Runs>(
    b: &B,
    (c, layout): (&Config, &Layout),
    sequence: &Seq<B>,
) -> Vec<Vec<u8>> {
    let size = (c.ngrams.as_ref().unwrap().longest - 1) * 4;
    let tokens = layout.iter().filter_map(|work| match work {
        Work::Tokens(used) => Some(used.state),
        _ => None,
    });
    tokens
        .map(|state| match sequence.state().kept(usize::from(state)) {
            Some(KeptPaired::Plain(Or::First(kept))) => {
                b.read_back(&kept.tensors[0]).unwrap()[kept.slot * size..][..size].to_vec()
            }
            _ => panic!("no history {state}"),
        })
        .collect()
}

/// The bytes of every attention state `sequence` keeps, by its number, as [`state_bytes`] reads them.
pub fn caches<B: Runs>(
    b: &B,
    states: &BTreeMap<u16, StateParams<B>>,
    sequence: &Seq<B>,
) -> BTreeMap<u16, StateBytes> {
    (states.iter())
        .map(|(&number, state)| {
            let Some(KeptPaired::Plain(kept)) = sequence.state().kept(usize::from(number)) else {
                panic!("no state {number}");
            };
            (number, state_bytes::<B, SparseState>(b, state, kept))
        })
        .collect()
}

/// The params of each attention state of the made-up model of `c`, of `layout`, by its number.
pub fn state_params<B: Runs>(b: &B, c: &Config, layout: &Layout) -> BTreeMap<u16, StateParams<B>> {
    state_params_of(
        b,
        (c, layout),
        (&super::format(), &fixtures().file("model")),
    )
}

/// The same of a model of `c` and `layout` whose weights `source` holds in `format`.
pub fn state_params_of<B: Runs>(
    b: &B,
    (c, layout): (&Config, &Layout),
    (format, source): (&BlockFloat, &impl TensorSource),
) -> BTreeMap<u16, StateParams<B>> {
    let loader = Loader {
        backend: b,
        format,
        source,
    };
    let cx = LoadCx::new(loader, c.dtype, c.hidden);
    let mut states = BTreeMap::new();
    for (layer, used) in attention_uses(layout).enumerate() {
        // Each state as the description of the layer that writes it says.
        let made = SparseSpec::of(c, layer).states(&cx, &used.states).unwrap();
        let written = (used.states.iter()).filter(|u| u.effect == Effect::Writes);
        for (u, state) in written.zip(made) {
            states.insert(u.state, state);
        }
    }
    states
}

/// What an attention state of the model keeps.
pub type StateParams<B> = <SparseState as State<B>>::Params;

/// A prompt in pieces, cut inside a group of two rows (at 5 and 9) and inside a candidate block (at 9, of entries 8 and 9), then
/// decoding, gives the bytes of the whole.
pub fn a_prompt_in_pieces_then_decoding_is_the_whole<B: Runs>(b: &B, profile: Profile) {
    let c = profiled(profile);
    let model = model(b, &c);
    let (tokens, _) = tokens();
    let all = step(
        b,
        (&model, model.config()),
        &mut Sequence::new(model.state().unwrap()),
        &tokens,
    );
    let mut pieces = Sequence::new(model.state().unwrap());
    let mut got = Vec::new();
    let states = state_params(b, &c, model.config().resolved().layout());
    for (from, to) in [(0, 5), (5, 9), (9, 16)] {
        got.extend(step(
            b,
            (&model, model.config()),
            &mut pieces,
            &tokens[from..to],
        ));
        // Its caches are a replay's of the same rows.
        let mut replay = Sequence::new(model.state().unwrap());
        step(b, (&model, model.config()), &mut replay, &tokens[..to]);
        let same = caches(b, &states, &pieces) == caches(b, &states, &replay);
        assert!(same, "{profile:?}, caches after {to} rows");
    }
    for &token in &tokens[16..] {
        got.extend(step(b, (&model, model.config()), &mut pieces, &[token]));
    }
    assert_eq!(values::bits(&got), values::bits(&all), "{profile:?}");
}

/// A check kept in none, part or whole goes on as a replay of what it kept.
pub fn a_check_kept_in_none_part_or_whole_goes_on_as_a_replay_of_what_it_kept<B: Runs>(
    b: &B,
    profile: Profile,
) {
    let c = profiled(profile);
    let model = model(b, &c);
    let (tokens, _) = tokens();
    let states = state_params(b, &c, model.config().resolved().layout());
    for kept in [0, 1, 2, 4] {
        let mut checked = Sequence::new(model.state().unwrap());
        step(b, (&model, model.config()), &mut checked, &tokens[..9]);
        // A check of four rows from inside a group, the last two not the prompt's.
        let mut guesses = tokens[9..13].to_vec();
        guesses[2..].iter_mut().for_each(|t| *t = (*t + 7) % 277);
        let check = (StepShape::Verify { draft: 3 }, &[kept][..], true);
        step_of(
            b,
            (&model, model.config()),
            &mut [&mut checked],
            &[&guesses],
            check,
        );
        let mut replayed = Sequence::new(model.state().unwrap());
        let kept_tokens = [&tokens[..9], &guesses[..kept]].concat();
        step(b, (&model, model.config()), &mut replayed, &kept_tokens);
        let same = caches(b, &states, &checked) == caches(b, &states, &replayed);
        assert!(same, "{profile:?}, {kept} kept: caches");
        // Each goes on the same, a token at a time.
        for &token in &tokens[20..26] {
            let (got, want) = (
                step(b, (&model, model.config()), &mut checked, &[token]),
                step(b, (&model, model.config()), &mut replayed, &[token]),
            );
            assert_eq!(
                values::bits(&got),
                values::bits(&want),
                "{profile:?}, {kept} kept"
            );
        }
    }
}

/// A check kept in part keeps the n-grams' history of a replay.
pub fn a_check_kept_in_part_keeps_the_n_grams_history_of_a_replay<B: Runs>(
    b: &B,
    profile: Profile,
) {
    let c = profiled(profile);
    let model = model(b, &c);
    let layout = model.config().resolved().layout();
    let (tokens, _) = tokens();
    for kept in [0, 1, 2, 4] {
        let mut checked = Sequence::new(model.state().unwrap());
        step(b, (&model, model.config()), &mut checked, &tokens[..9]);
        let check = (StepShape::Verify { draft: 3 }, &[kept][..], true);
        step_of(
            b,
            (&model, model.config()),
            &mut [&mut checked],
            &[&tokens[9..13]],
            check,
        );
        let mut replayed = Sequence::new(model.state().unwrap());
        step(
            b,
            (&model, model.config()),
            &mut replayed,
            &tokens[..9 + kept],
        );
        assert_eq!(
            histories(b, (&c, layout), &checked),
            histories(b, (&c, layout), &replayed),
            "{profile:?}, {kept} kept"
        );
    }
}

/// Branches from inside a group go on each as a replay of its own.
pub fn branches_from_inside_a_group_go_on_each_as_a_replay_of_its_own<B: Runs>(
    b: &B,
    profile: Profile,
) {
    let c = profiled(profile);
    let model = model(b, &c);
    let layout = model.config().resolved().layout();
    let (tokens, _) = tokens();
    let mut whole = Sequence::new(model.state().unwrap());
    let all = step(b, (&model, model.config()), &mut whole, &tokens);
    let mut trunk = Sequence::new(model.state().unwrap());
    step(b, (&model, model.config()), &mut trunk, &tokens[..9]);
    let made = trunk.checkpoint();
    // The trunk goes on with other tokens; a branch from its checkpoint with the fixture's.
    let other = [5, 17, 2, 40];
    let trunk_rows = step(b, (&model, model.config()), &mut trunk, &other);
    let mut replay = Sequence::new(model.state().unwrap());
    let replayed = step(
        b,
        (&model, model.config()),
        &mut replay,
        &[&tokens[..9], &other[..]].concat(),
    );
    assert_eq!(
        values::bits(&trunk_rows),
        values::bits(&replayed[9 * c.vocab..]),
        "{profile:?}"
    );
    assert_eq!(
        histories(b, (&c, layout), &trunk),
        histories(b, (&c, layout), &replay),
        "{profile:?}"
    );
    let mut branch = Sequence::new(model.state().unwrap());
    branch.restore(made).ok().unwrap();
    let rest = step(b, (&model, model.config()), &mut branch, &tokens[9..]);
    assert_eq!(
        values::bits(&rest),
        values::bits(&all[9 * c.vocab..]),
        "{profile:?}"
    );
    assert_eq!(
        histories(b, (&c, layout), &branch),
        histories(b, (&c, layout), &whole),
        "{profile:?}"
    );
}

/// A later token changes no earlier row.
pub fn a_later_token_changes_no_earlier_row<B: Runs>(b: &B, profile: Profile) {
    let c = profiled(profile);
    let model = model(b, &c);
    let (mut tokens, _) = tokens();
    let all = step(
        b,
        (&model, model.config()),
        &mut Sequence::new(model.state().unwrap()),
        &tokens,
    );
    tokens[20] = (tokens[20] + 1) % 277;
    let changed = step(
        b,
        (&model, model.config()),
        &mut Sequence::new(model.state().unwrap()),
        &tokens,
    );
    assert_eq!(
        values::bits(&changed[..20 * c.vocab]),
        values::bits(&all[..20 * c.vocab]),
        "{profile:?}"
    );
    assert_ne!(
        values::bits(&changed[20 * c.vocab..]),
        values::bits(&all[20 * c.vocab..]),
        "{profile:?}"
    );
}

/// Sequences of 23, 11 and 4 rows, inside and at the ends of groups and blocks, then a token each: each decodes as alone.
pub fn rows_beside_rows_of_other_lengths_decode_as_each_alone<B: Runs>(b: &B, profile: Profile) {
    let c = profiled(profile);
    let model = model(b, &c);
    let (tokens, _) = tokens();
    let lengths = [23, 11, 4];
    let made = |length: usize| {
        let mut sequence = Sequence::new(model.state().unwrap());
        step(
            b,
            (&model, model.config()),
            &mut sequence,
            &tokens[..length],
        );
        sequence
    };
    let mut together: Vec<Seq<B>> = lengths.iter().map(|&l| made(l)).collect();
    let next: Vec<[u32; 1]> = lengths.iter().map(|&l| [tokens[l]]).collect();
    let rows: Vec<&[u32]> = next.iter().map(|t| &t[..]).collect();
    let shape = (
        StepShape::Decode {
            sequences: lengths.len(),
        },
        &[1, 1, 1][..],
        false,
    );
    let mut refs: Vec<&mut Seq<B>> = together.iter_mut().collect();
    let got = step_of(b, (&model, model.config()), &mut refs, &rows, shape);
    for (at, &length) in lengths.iter().enumerate() {
        let alone = step(b, (&model, model.config()), &mut made(length), &next[at]);
        assert_eq!(
            values::bits(&got[at * c.vocab..][..c.vocab]),
            values::bits(&alone),
            "{profile:?}, {length} rows"
        );
    }
}
