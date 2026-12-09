//! Parts that share states and values of a step. Part 1 reads part 0's state as part 0 wrote it in the same step, writes its own, and
//! passes a value of its input to parts 4 and 5, which write their own states. Between them: feeds, n-grams whose rows are in memory or
//! the host gathers, or experts whose route lands on the host, on one rank or split over two.

use std::{
    assert_matches,
    collections::{BTreeMap, HashMap},
    sync::Arc,
    thread,
};

use rheon_backend_cpu::{Backend, Buffer};
use rheon_core::{
    Architecture as _, Backend as _, CombineOrder, Commit, Dense, Drive as _, Error, ExpertCatalog,
    ExpertKey, Result, Sequence, Set, TensorDesc, TensorSource, TensorView,
    ir::{Block, Effect, PlanCtx, Scored, StateUse, StepPlan, StepShape},
    lower::Arch,
    sequence::Cut,
};
use rheon_decoder::{
    Decoder, DraftLayout, ExpertPart, KeptOf, Layout, Loaded, LoadedDraft, Model, NGrams,
    NGramsWeights, Part, Routed, StreamJoin, StreamJoinParams, StreamJoinWeights, Table,
    TableParams, TableWeights, Tables, Uses, Work,
};
use rheon_experts::{Resident, SourceReader};
use rheon_layers_ffn::{SwigluArithmetic, SwigluParams};
use rheon_layers_moe::{
    Best, Normalize, OfScores, OfScoresParams, OnHost, Own, Parted, PartedParams, PartedWeights,
    Softmax, Swiglu,
};
use rheon_layers_residual::{NormRounding, Plain, PlainParams, PlainWeights};
use rheon_mixers::{Either, GatedDelta, Or};
use rheon_parallel_expert::{ExpertParallel, Placement};
use rheon_plan::Pass as _;
use rheon_states::{RecurrentParams, RowTensor, RowsParams, States};

use host::HostRows;
use made::{Echo, How, Probe, Ran, T, bytes, matrix, ngrams, product, run, shape, values};

mod host;
mod made;

const HIDDEN: usize = 8;
const VOCAB: usize = 12;
const INNER: usize = 4;
const EXPERTS: usize = 4;
const END: u32 = 5;

/// What is between part 1 and part 4: feeds, n-grams of tables in memory or of rows the host gathers, or experts.
const FEEDS: u8 = 0;
const TABLES: u8 = 1;
const GATHERED: u8 = 2;
const EXPERTS_BETWEEN: u8 = 3;

/// What is between part 1 and part 4, then a change of the parts' uses: none (0), refused (1 to 7), a layer that guesses (7 and 8), or
/// a second value that part 1 writes and nobody reads (9).
type Config = [u8; 2];

/// The state of the layer that guesses' pairs, after the layers' four.
const PAIRS: u16 = 4;

struct Relay;

impl Model for Relay {
    type Config = Config;
    type Quant = Dense;
    type Mixer = Either<GatedDelta, Probe>;
    type Feed = Echo;
    type Tokens = NGrams<HostRows>;
    type Shortcut = Plain;
    type Ends = Table;
    type Join = StreamJoin;

    fn layout(&[between, change]: &Config) -> Result<Layout> {
        let writes = |state| StateUse {
            state,
            effect: Effect::Writes,
        };
        let mixer = |states, reads, writes| Uses {
            states,
            reads,
            writes,
        };
        let mut first = mixer(vec![writes(0)], vec![], vec![]);
        let read = StateUse {
            state: 0,
            effect: Effect::ReadsStep,
        };
        let mut passing = mixer(vec![writes(1), read], vec![], vec![0]);
        let mut reader = mixer(vec![writes(2)], vec![0], vec![]);
        match change {
            1 => reader.reads = vec![1],
            2 => reader.writes = vec![0],
            3 => passing.states.push(StateUse {
                state: 1,
                effect: Effect::ReadsStep,
            }),
            4 => passing.reads = vec![0],
            5 => first.reads = vec![0],
            9 => passing.writes = vec![0, 1],
            7 => first.states.push(StateUse {
                state: PAIRS,
                effect: Effect::ReadsKept,
            }),
            _ => {}
        }
        let between = match between {
            FEEDS => Work::Feed(()),
            TABLES | GATHERED => Work::Tokens(writes(4)),
            _ => Work::Experts(0, None),
        };
        let second = mixer(vec![writes(3)], vec![0], vec![]);
        Ok(vec![
            Work::Mixer(first),
            Work::Mixer(passing),
            between,
            Work::Feed(()),
            Work::Mixer(reader),
            Work::Mixer(second),
        ])
    }

    /// From change 7, a layer that guesses: a probe over pairs.
    fn draft(&[_, change]: &Config) -> Result<Option<DraftLayout>> {
        let change = if change == 9 { 0 } else { change };
        let pairs = StateUse {
            state: PAIRS,
            effect: Effect::Writes,
        };
        Ok((change >= 7).then(|| DraftLayout {
            parts: vec![Work::Mixer(pairs.into())],
            waiting: PAIRS + 1,
        }))
    }

    fn rows_from_host(&[between, _]: &Config, _: u16) -> bool {
        between == GATHERED
    }
}

type Toy = Decoder<Relay, Backend>;
type Experts = Set<Swiglu, Dense, Own>;
type Route = Parted<Softmax, Best, OfScores>;
type RoutedToy = Decoder<Relay, Backend, Routed<Backend, Experts, Route, Resident<Backend>>>;
type State = States<Backend, KeptOf<Relay, Backend>>;
type Seq = Sequence<State, Backend>;

const EMBEDDING: usize = 7;

/// The weights of the norm before the `part`th part that joins the streams, from 1; of the last, 0.
fn norm(part: usize) -> Vec<f32> {
    values(HIDDEN, 60 + part).iter().map(|v| v + 1.0).collect()
}

/// The parts of `config`'s layout, and their states.
fn loaded(config: Config) -> Loaded<Relay, Backend> {
    let layout = Relay::layout(&config).unwrap();
    let mut part = 0;
    let mut joins = || {
        part += 1;
        Some(PlainWeights {
            norm: Buffer::from_f32s(&norm(part)),
        })
    };
    let p = ngrams(1, HIDDEN, END);
    let parts = layout.iter().map(|work| match work {
        Work::Mixer(uses) => {
            // A probe that writes another number of values than its part says.
            let writes = uses.writes.len() + usize::from(config[1] == 6);
            Part {
                work: Work::Mixer((uses.clone(), Or::Second(writes), Or::Second(()))),
                shortcut: joins(),
            }
        }
        Work::Feed(()) => Part {
            work: Work::Feed(((), ())),
            shortcut: joins(),
        },
        Work::Experts(layer, _) => Part {
            work: Work::Experts(*layer, None),
            shortcut: joins(),
        },
        Work::Tokens(used) => {
            let width = p.widths().unwrap().0;
            let tables = if config[0] == GATHERED {
                Tables::FromHost(HostRows::new(T, p.width, bytes(48 * p.width, 30)))
            } else {
                Tables::InMemory(matrix(48, p.width, 30))
            };
            let weights = NGramsWeights {
                tables,
                key: product(HIDDEN, width, 31),
                value: product(HIDDEN, width, 32),
                key_norm: Buffer::from_f32s(&values(HIDDEN, 33)),
                stream_norm: Buffer::from_f32s(&values(HIDDEN, 34)),
                conv_norm: Buffer::from_f32s(&values(HIDDEN, 35)),
                conv: Buffer::from_f32s(&values(HIDDEN * p.taps, 36)),
            };
            Part {
                work: Work::Tokens((*used, p.clone(), weights)),
                shortcut: None,
            }
        }
    });
    let mut states: Vec<_> = (0..4).map(|_| rows()).collect();
    if matches!(config[0], TABLES | GATHERED) {
        states.push(Or::First(p.state().unwrap()));
    }
    let embedding = Arc::new(matrix(VOCAB, HIDDEN, EMBEDDING));
    Loaded {
        states,
        parts: parts.collect(),
        shortcut: PlainParams {
            dtype: T,
            hidden: HIDDEN,
            norm_eps: 1e-6,
            rounding: NormRounding::Once,
        },
        last: Buffer::from_f32s(&norm(0)),
        ends: (
            TableParams {
                dtype: T,
                vocab: VOCAB,
                logits: None,
            },
            TableWeights {
                head: Arc::clone(&embedding),
                embedding,
            },
        ),
        draft: guessing(config),
    }
}

/// The layer that guesses of `config`, if it has one: a probe over pairs.
fn guessing(config: Config) -> Option<LoadedDraft<Relay, Backend>> {
    let Work::Mixer(uses) = Relay::draft(&config).unwrap()?.parts.remove(0) else {
        unreachable!("a probe");
    };
    Some(LoadedDraft {
        states: vec![rows()],
        parts: vec![Part {
            work: Work::Mixer((uses, Or::Second(0), Or::Second(()))),
            shortcut: Some(PlainWeights {
                norm: Buffer::from_f32s(&norm(7)),
            }),
        }],
        join: (
            StreamJoinParams {
                dtype: T,
                hidden: HIDDEN,
                streams: 1,
                eps: 1e-6,
            },
            StreamJoinWeights {
                embed_norm: Buffer::from_f32s(&norm(8)),
                stream_norm: Buffer::from_f32s(&norm(9)),
                embed: matrix(HIDDEN, HIDDEN, 80),
                stream: matrix(HIDDEN, HIDDEN, 81),
            },
        ),
        last: Buffer::from_f32s(&norm(10)),
    })
}

/// A probe's state: rows as wide as the streams.
fn rows() -> Or<RecurrentParams, RowsParams> {
    Or::Second(RowsParams {
        tensors: vec![RowTensor {
            dtype: T,
            width: HIDDEN,
        }],
        window: None,
    })
}

fn toy(between: u8) -> Toy {
    Decoder::new(Arc::new(Backend::new()), [between, 0], loaded([between, 0])).unwrap()
}

/// Tensors in memory.
struct Source(HashMap<String, (TensorDesc, Vec<u8>)>);

impl TensorSource for Source {
    fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        let (desc, bytes) = self.0.get(name)?;
        TensorView::new(desc.clone(), bytes).ok()
    }
}

/// Layer 0's made-up experts.
fn source() -> Source {
    let mut tensors = HashMap::new();
    for e in 0..EXPERTS {
        let parts = [
            ("gate", [INNER, HIDDEN]),
            ("up", [INNER, HIDDEN]),
            ("down", [HIDDEN, INNER]),
        ];
        for (at, (part, shape)) in parts.into_iter().enumerate() {
            let desc = TensorDesc::new(T, shape);
            let bytes = bytes(INNER * HIDDEN, 40 + 3 * e + at);
            tensors.insert(format!("0.{e}.{part}.weight"), (desc, bytes));
        }
    }
    Source(tensors)
}

fn catalog() -> Arc<ExpertCatalog<Experts>> {
    let names: Vec<Vec<String>> = (0..EXPERTS)
        .map(|e| ["gate", "up", "down"].map(|p| format!("0.{e}.{p}")).into())
        .collect();
    let params = SwigluParams {
        dtype: T,
        hidden: HIDDEN,
        intermediate: INNER,
        clamp: None,
        stacked: false,
        arithmetic: SwigluArithmetic::DEFAULT,
    };
    let mut catalog = ExpertCatalog::default();
    catalog.add(&Dense, &source(), 0, params, &names).unwrap();
    Arc::new(catalog)
}

/// Every expert of `catalog`, loaded.
fn store(catalog: &Arc<ExpertCatalog<Experts>>) -> Resident<Backend> {
    let reader = SourceReader::new(Arc::clone(catalog), source());
    let keys = (0..EXPERTS).map(|e| ExpertKey {
        layer: 0,
        expert: u16::try_from(e).unwrap(),
    });
    Resident::load(&Backend::new(), &reader, keys).unwrap()
}

fn routed_toy() -> RoutedToy {
    let catalog = catalog();
    let route = PartedParams {
        dtype: T,
        logits: T,
        hidden: HIDDEN,
        experts: EXPERTS,
        top: 2,
        weigh: OfScoresParams {
            normalize: Normalize::Always,
            epsilon: 0.0,
            scale: 1.0,
            to: Some(T),
        },
        order: CombineOrder::ExpertId,
    };
    let router = PartedWeights {
        matrix: Buffer::from_f32s(&values(EXPERTS * HIDDEN, 50)),
        bias: None,
        pick: Vec::new(),
        eligible: Vec::new(),
    };
    let experts = Routed {
        store: store(&catalog),
        catalog,
        route,
        routers: [(0, router)].into(),
        routed: OnHost,
    };
    let config = [EXPERTS_BETWEEN, 0];
    Decoder::with_experts(Arc::new(Backend::new()), config, loaded(config), experts).unwrap()
}

fn plan_of(config: Config, shape: StepShape, scored: Scored) -> StepPlan<Backend> {
    let backend = Backend::new();
    Toy::plan(&config, shape, &mut PlanCtx::new(&backend).scoring(scored)).unwrap()
}

/// One step of `toy` on its own: every row scored, cut only where it cuts itself.
fn step(toy: &Toy, sequences: &mut [&mut Seq], tokens: &[u32]) -> Ran {
    let plan = plan_of(
        *toy.config(),
        shape(sequences.len(), tokens.len(), false),
        Scored::Every,
    );
    run(toy, &Arch(toy), plan, (sequences, tokens), &How::default())
}

fn fresh<E: ExpertPart<Backend, Dense>>(toy: &Decoder<Relay, Backend, E>) -> Seq {
    Sequence::new(toy.state().unwrap())
}

const PROMPT: [u32; 6] = [3, 1, 4, END, 9, 2];

/// The scores of [`PROMPT`] by hand: a probe that reads nothing gives its input, and a part's input is the norm of the streams. Or, if
/// `wrong` says so, part 1 gives its own input instead of part 0's, and parts 4 and 5 theirs instead of part 1's.
fn by_hand(wrong: [bool; 2]) -> Vec<f32> {
    let embedding = values(VOCAB * HIDDEN, EMBEDDING);
    let normed = |s: &[f64], part: usize| {
        let mean =
            s.iter().map(|v| v * v).sum::<f64>() / f64::from(u32::try_from(s.len()).unwrap());
        let scale = 1.0 / (mean + 1e-6).sqrt();
        let weights = norm(part);
        let weighed = s.iter().zip(weights).map(|(v, w)| v * scale * f64::from(w));
        weighed.collect::<Vec<f64>>()
    };
    let add = |s: &mut Vec<f64>, out: &[f64]| s.iter_mut().zip(out).for_each(|(s, o)| *s += o);
    let mut scores = Vec::new();
    for &token in &PROMPT {
        let row = usize::try_from(token).unwrap() * HIDDEN;
        let mut s: Vec<f64> = embedding[row..row + HIDDEN]
            .iter()
            .map(|&v| f64::from(v))
            .collect();
        // Part 0 gives its input; part 1, part 0's; the feeds, theirs; parts 4 and 5, part 1's.
        let x0 = normed(&s, 1);
        add(&mut s, &x0);
        let x1 = normed(&s, 2);
        add(&mut s, if wrong[0] { &x1 } else { &x0 });
        for part in 3..5 {
            let x = normed(&s, part);
            add(&mut s, &x);
        }
        for part in 5..7 {
            let own = normed(&s, part);
            add(&mut s, if wrong[1] { &own } else { &x1 });
        }
        let last = normed(&s, 0);
        for v in 0..VOCAB {
            let head = &embedding[v * HIDDEN..(v + 1) * HIDDEN];
            let score: f64 = last.iter().zip(head).map(|(a, &b)| a * f64::from(b)).sum();
            #[expect(clippy::cast_possible_truncation, reason = "compared within a bound")]
            scores.push(score as f32);
        }
    }
    scores
}

/// The value that part 1 passes: dropped once its last reader has run.
fn passed(ran: &Ran) -> rheon_core::ir::ValueId {
    ran.mixer(1).outputs[1]
}

fn floats(bits: &[u32]) -> Vec<f32> {
    bits.iter().map(|&b| f32::from_bits(b)).collect()
}

/// The largest of the gaps between `a` and `b`, of as many values, each finite.
fn largest_gap(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let gaps = a.iter().zip(b).map(|(a, b)| (a - b).abs());
    gaps.inspect(|gap| assert!(gap.is_finite()))
        .fold(0.0, f32::max)
}

#[test]
fn a_part_reads_another_parts_state_of_its_step_and_parts_three_on_read_its_value() {
    let toy = toy(FEEDS);
    let plan = plan_of(*toy.config(), shape(1, PROMPT.len(), false), Scored::Every);
    let pinned = How {
        pinned: true,
        ..How::default()
    };
    let ran = run(
        &toy,
        &Arch(&toy),
        plan,
        (&mut [&mut fresh(&toy)], &PROMPT),
        &pinned,
    );
    // Part 1 gives the rows part 0 wrote in this step: part 0's input.
    assert_eq!(ran.output(1, 0), ran.input(0));
    // Its value is its input, and parts 4 and 5 give it.
    assert_eq!(ran.output(1, 1), ran.input(1));
    assert_eq!(ran.output(4, 0), ran.input(1));
    assert_eq!(ran.output(5, 0), ran.input(1));
    assert_ne!(ran.input(1), ran.input(4));
    let got = floats(&ran.scores());
    assert!(largest_gap(&got, &by_hand([false; 2])) < 1e-4);
    // Parts giving their own inputs instead would give others.
    for wrong in [[true, false], [false, true]] {
        assert!(largest_gap(&got, &by_hand(wrong)) > 1e-2, "{wrong:?}");
    }
}

#[test]
fn a_step_cut_before_the_readers_is_the_whole_step() {
    let toy = toy(FEEDS);
    let whole = step(&toy, &mut [&mut fresh(&toy)], &PROMPT);
    let (passing, reader) = (whole.at(1), whole.at(4));
    for more in [
        vec![Cut::Submit(reader)],
        vec![Cut::Land(reader)],
        vec![
            Cut::Submit(passing + 1),
            Cut::Land(reader),
            Cut::Submit(reader + 2),
        ],
    ] {
        let plan = plan_of(*toy.config(), shape(1, PROMPT.len(), false), Scored::Every);
        let mut sequence = fresh(&toy);
        let cut = run(
            &toy,
            &Arch(&toy),
            plan,
            (&mut [&mut sequence], &PROMPT),
            &How {
                more: &more,
                ..How::default()
            },
        );
        assert_eq!(cut.scores(), whole.scores(), "{more:?}");
        assert!(!cut.bound(passed(&cut)));
    }
}

/// Two sequences of unequal lengths decode together as each alone.
fn together_as_alone(toy: &Toy) {
    let (a, b) = (&PROMPT[..2], &PROMPT[..5]);
    let alone = |prompt: &[u32], next: u32| {
        let mut sequence = fresh(toy);
        step(toy, &mut [&mut sequence], prompt);
        step(toy, &mut [&mut sequence], &[next]).scores()
    };
    let [mut first, mut second] = [fresh(toy), fresh(toy)];
    step(toy, &mut [&mut first], a);
    step(toy, &mut [&mut second], b);
    let both = step(toy, &mut [&mut first, &mut second], &[7, 8]).scores();
    assert_eq!(both, [alone(a, 7), alone(b, 8)].concat());
}

#[test]
fn sequences_of_unequal_lengths_decode_together_as_alone() {
    for between in [FEEDS, TABLES, GATHERED] {
        together_as_alone(&toy(between));
    }
}

#[test]
fn rows_the_host_gathers_between_the_writer_and_its_readers_give_the_tables_bytes() {
    let [in_memory, gathered] = [TABLES, GATHERED].map(toy);
    let memory = step(&in_memory, &mut [&mut fresh(&in_memory)], &PROMPT);
    let host = step(&gathered, &mut [&mut fresh(&gathered)], &PROMPT);
    assert_eq!(host.scores(), memory.scores());
    assert!(!host.bound(passed(&host)));
    // The step waits for the rows between the writer and its readers.
    let (cuts, _) = gathered.cuts(&host.plan);
    assert!(
        cuts.iter()
            .any(|cut| matches!(cut, Cut::Land(at) if (host.at(1)..host.at(4)).contains(at)))
    );
}

#[test]
fn experts_between_the_writer_and_its_readers_split_over_two_ranks_give_one_ranks_scores() {
    let toy = routed_toy();
    let shape = shape(1, PROMPT.len(), false);
    let backend = Backend::new();
    let plan = || RoutedToy::plan(toy.config(), shape, &mut PlanCtx::new(&backend)).unwrap();
    let single = run(
        &toy,
        &Arch(&toy),
        plan(),
        (&mut [&mut fresh(&toy)], &PROMPT),
        &How::default(),
    );
    // The route lands on the host between the writer and its readers.
    let (cuts, _) = toy.cuts(&single.plan);
    assert!(
        cuts.iter()
            .any(|cut| matches!(cut, Cut::Land(at) if (single.at(1)..single.at(4)).contains(at)))
    );
    let catalog = catalog();
    let (requester, link) = rheon_transport_inproc::link();
    let serving = {
        let catalog = Arc::clone(&catalog);
        thread::spawn(move || {
            let backend = Backend::new();
            let queue = backend.new_queue().unwrap();
            rheon_parallel_expert::serve(&link, &backend, &queue, &catalog, &store(&catalog))
                .unwrap()
        })
    };
    let placement = Placement::by_rule(0, [(0, EXPERTS)], |key| key.expert % 2);
    let pass = ExpertParallel::<Backend, Experts, _, _>::new(
        Arc::new(Backend::new()),
        placement,
        BTreeMap::from([(1, requester)]),
        store(&catalog),
    );
    let mut split = plan();
    pass.run(&mut split).unwrap();
    assert!(
        split
            .stages()
            .iter()
            .any(|s| matches!(s.block, Block::Exchange { .. }))
    );
    let lowerer = rheon_plan::lowerer::<Backend, RoutedToy, _>(&pass, &toy);
    let lowerers = (Arch(&toy), lowerer);
    let ran = run(
        &toy,
        &lowerers,
        split,
        (&mut [&mut fresh(&toy)], &PROMPT),
        &How::default(),
    );
    drop(pass);
    assert!(serving.join().unwrap() > 0);
    assert_eq!(ran.scores(), single.scores());
    assert!(!ran.bound(passed(&ran)));
}

#[test]
fn a_prompt_that_scores_nothing_keeps_its_readers_which_write_states() {
    let toy = toy(FEEDS);
    let plan = plan_of(
        *toy.config(),
        shape(1, PROMPT.len(), false),
        Scored::Nothing,
    );
    assert!(
        plan.stages()
            .iter()
            .any(|s| matches!(s.block, Block::Attention { sublayer: 5, .. }))
    );
    let mut unscored = fresh(&toy);
    run(
        &toy,
        &Arch(&toy),
        plan,
        (&mut [&mut unscored], &PROMPT),
        &How::default(),
    );
    let mut scored = fresh(&toy);
    step(&toy, &mut [&mut scored], &PROMPT);
    let next = |sequence: &mut Seq| step(&toy, &mut [sequence], &[6]).scores();
    assert_eq!(next(&mut unscored), next(&mut scored));
}

#[test]
fn a_check_kept_in_part_continues_as_a_replay_of_what_it_kept() {
    for between in [FEEDS, TABLES] {
        let toy = toy(between);
        let mut checked = fresh(&toy);
        step(&toy, &mut [&mut checked], &PROMPT[..3]);
        let plan = plan_of(*toy.config(), shape(1, 3, true), Scored::Every);
        let ran = run(
            &toy,
            &Arch(&toy),
            plan,
            (&mut [&mut checked], &PROMPT[3..]),
            &How {
                checked: true,
                accepted: Some(2),
                ..How::default()
            },
        );
        assert_eq!(ran.commit, Commit::Truncated);
        assert_eq!(checked.position(), 5);
        let mut replayed = fresh(&toy);
        step(&toy, &mut [&mut replayed], &PROMPT[..5]);
        let next = |sequence: &mut Seq| step(&toy, &mut [sequence], &[6]).scores();
        assert_eq!(next(&mut checked), next(&mut replayed), "{between}");
    }
}

#[test]
fn branches_from_one_point_continue_as_replays_of_their_own_tokens() {
    for between in [FEEDS, TABLES] {
        let toy = toy(between);
        let mut trunk = fresh(&toy);
        step(&toy, &mut [&mut trunk], &PROMPT[..4]);
        let mut branch = fresh(&toy);
        branch.restore(trunk.checkpoint()).ok().unwrap();
        let continued = |sequence: &mut Seq, tokens: &[u32]| {
            step(&toy, &mut [sequence], &tokens[..1]);
            step(&toy, &mut [sequence], &tokens[1..]).scores()
        };
        let replay = |tokens: &[u32]| {
            let mut sequence = fresh(&toy);
            step(&toy, &mut [&mut sequence], &PROMPT[..4]);
            continued(&mut sequence, tokens)
        };
        assert_eq!(continued(&mut trunk, &[9, 2]), replay(&[9, 2]), "{between}");
        assert_eq!(
            continued(&mut branch, &[7, 8]),
            replay(&[7, 8]),
            "{between}"
        );
    }
}

#[test]
fn parts_that_read_a_value_before_its_writer_write_one_twice_or_use_a_state_twice_are_refused() {
    let made = |change| {
        Decoder::new(
            Arc::new(Backend::new()),
            [FEEDS, change],
            loaded([FEEDS, change]),
        )
    };
    assert!(made(0).is_ok());
    for change in 1..=6 {
        let refused = made(change).map(|_| ());
        assert_matches!(refused, Err(Error::InvalidConfig(_)), "{change}");
    }
    // A layer that guesses, whose state of pairs a layer of the trunk reads.
    assert!(made(8).is_ok());
    let refused = made(7).map(|_| ());
    assert_matches!(refused, Err(Error::InvalidConfig(what)) if what.contains("isn't of its layers"));
}

#[test]
fn a_plan_whose_reader_reads_another_value_is_refused() {
    let config = [FEEDS, 9];
    let toy = Decoder::new(Arc::new(Backend::new()), config, loaded(config)).unwrap();
    let own = plan_of(config, shape(1, PROMPT.len(), false), Scored::Every);
    toy.accepts(&own).unwrap();
    let mixer = |plan: &StepPlan<Backend>, part: u16| {
        let found = plan.stages().iter().position(
            |stage| matches!(stage.block, Block::Attention { sublayer, .. } if sublayer == part),
        );
        found.unwrap()
    };
    // Parts 4 and 5 read value 0; value 1, which part 1 also writes, is of the same kind.
    let second = own.stages()[mixer(&own, 1)].outputs[2];
    for reader in [4, 5] {
        let mut other = plan_of(config, shape(1, PROMPT.len(), false), Scored::Every);
        let at = mixer(&other, reader);
        other.stages_mut()[at].inputs[1] = second;
        assert_matches!(
            toy.accepts(&other),
            Err(Error::InvalidConfig(_)),
            "{reader}"
        );
    }
}
