//! A made-up model of two kinds of attention, which share a state or don't, and a part of one's own.

use std::{assert_matches, cell::RefCell, marker::PhantomData, num::NonZeroUsize, sync::Arc};

use rheon_backend_cpu::{Backend, Batch, Buffer, Matrix};
use rheon_core::{
    Architecture as _, Backend as _, Completion as _, DType, Dense, DenseMatrix, Error,
    RecordArithmetic, Result, Step, TensorDesc, TensorView, WeightArithmetic,
    ir::{Bindings, Block, Bound, Effect, Passing, PlanCtx, Scored, StateUse, StepShape},
    lower::Arch,
};
use rheon_decoder::SharedError;
use rheon_decoder::{
    Copied, Decoder, DecoderTerms, Feed, FeedSlots, Layout, Loaded, Model, NoTokens, Part, Table,
    TableParams, TableWeights, Work, WorkOf,
};
use rheon_layers::{
    attn::{AttendParams, Frequencies, Scaling, Softmax, sources::Window},
    base::{
        AddAt, CopyRows as _, Keep, Linear, LowRank, LowRankRecord, Product, SlotVisit, Term,
        TermSlot,
    },
    residual::{NormRounding, Plain, PlainParams, PlainWeights},
};
use rheon_mixers::{
    Attention, AttentionParams, AttentionTerms, AttentionWeights, Grouped, GroupedTerms,
    GroupedWeights, NoNorms, NoRotation, Or, Same, TokenMixer,
};
use rheon_states::RowsParams;
use rheon_testing::cause;

mod made;

use made::Echo;

const T: DType = DType::F32;
const HIDDEN: usize = 8;
const VOCAB: usize = 12;

type First = Attention;
type Second = Attention<Grouped, Window>;
type Third = Attention<Grouped, Window, Softmax, NoNorms, NoRotation>;

struct Tiny;

/// The state that each layer has, and whether it writes it, or none.
type Config = Vec<Option<(u16, bool)>>;

impl Model for Tiny {
    type Config = Config;
    type Quant = Dense;
    type TokenMixer = Same<First, Same<Second, Third>>;
    type Feed = Echo;
    type Tokens = NoTokens;
    type Shortcut = Plain;
    type Ends = Table<Copied>;
    type Join = rheon_decoder::NoDraft;

    fn layout(config: &Config) -> Result<Layout> {
        let used = |&work: &Option<(u16, bool)>| match work {
            None => Work::Feed(()),
            Some((state, writes)) => Work::TokenMixer(used(state, writes).into()),
        };
        Ok(config.iter().map(used).collect())
    }
}

/// Made-up values. A matrix called `seed` is always the same.
fn values(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let v = (i * 37 + seed * 101 + i * i * 7) % 97;
            f32::from(u16::try_from(v).unwrap()) / 97.0 - 0.45
        })
        .collect()
}

fn matrix(rows: usize, cols: usize, values: &[f32]) -> Matrix {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let view = TensorView::new(TensorDesc::new(T, [rows, cols]), &bytes).unwrap();
    Linear::<Dense>::matrix(&Backend::new(), &DenseMatrix::new(view).unwrap().into()).unwrap()
}

fn product(seed: usize) -> Product<Matrix, Backend> {
    Product {
        matrix: matrix(HIDDEN, HIDDEN, &values(HIDDEN * HIDDEN, seed)),
        bias: None,
    }
}

const ATTEND: AttendParams = AttendParams {
    dtype: T,
    heads: 2,
    key_heads: 2,
    key: 4,
    value: 4,
    scale: 0.5,
};

fn keys(seed: usize, keyed: bool, output: Option<usize>) -> GroupedWeights<Matrix, Backend> {
    let zero = Product {
        matrix: matrix(HIDDEN, HIDDEN, &[0.0; HIDDEN * HIDDEN]),
        bias: None,
    };
    GroupedWeights {
        queries: product(seed),
        keyed: keyed.then(|| [product(50), product(51)]),
        output: output.map_or(zero, product),
    }
}

fn params<A>(reading: A) -> AttentionParams<A, (), (), ()> {
    AttentionParams {
        hidden: HIDDEN,
        attend: ATTEND,
        reading,
        combine: (),
        norms: (),
        rotation: (),
        shift: 0,
    }
}

/// The table that layers share.
fn table() -> Arc<Buffer> {
    let frequencies = Frequencies {
        dim: 4,
        theta: 100.0,
        scaling: Scaling::None,
    };
    Arc::new(Buffer::from_f32s(&frequencies.table()))
}

type Tied = WorkOf<Tiny, Backend>;

fn used(state: u16, writes: bool) -> StateUse {
    let effect = if writes {
        Effect::Writes
    } else {
        Effect::ReadsStep
    };
    StateUse { state, effect }
}

/// Full attention.
fn full(used: StateUse, keys: GroupedWeights<Matrix, Backend>) -> Tied {
    let weights = AttentionWeights {
        keys,
        reading: (),
        combine: (),
        norms: (),
        rotation: table(),
    };
    Work::TokenMixer((
        used.into(),
        Or::First(params(())),
        Arc::new(Or::First(weights)),
    ))
}

/// Attention over the last `window` rows, which rotates or doesn't.
fn sliding(
    used: StateUse,
    window: usize,
    keys: GroupedWeights<Matrix, Backend>,
    rotates: bool,
) -> Tied {
    let params = params(window);
    if rotates {
        let weights = AttentionWeights {
            keys,
            reading: (),
            combine: (),
            norms: (),
            rotation: table(),
        };
        return Work::TokenMixer((
            used.into(),
            Or::Second(Or::First(params)),
            Arc::new(Or::Second(Or::First(weights))),
        ));
    }
    let weights = AttentionWeights {
        keys,
        reading: (),
        combine: (),
        norms: (),
        rotation: (),
    };
    Work::TokenMixer((
        used.into(),
        Or::Second(Or::Second(params)),
        Arc::new(Or::Second(Or::Second(weights))),
    ))
}

type Toy = Decoder<Tiny, Backend>;

fn decoder(config: Config, states: usize, works: Vec<Tied>) -> Result<Toy> {
    with_states(config, vec![Grouped::state(&ATTEND, None)?; states], works)
}

fn with_states(config: Config, states: Vec<RowsParams>, works: Vec<Tied>) -> Result<Toy> {
    Decoder::new(Arc::new(Backend::new()), config, loaded(states, works))
}

/// Tiny's parts of `works`, with feeds of `M`'s, keeping `states`.
fn loaded<M>(states: Vec<RowsParams>, works: Vec<WorkOf<M, Backend>>) -> Loaded<M, Backend>
where
    M: Model<
            Quant = Dense,
            TokenMixer = <Tiny as Model>::TokenMixer,
            Tokens = NoTokens,
            Shortcut = Plain,
            Ends = Table<Copied>,
            Join = rheon_decoder::NoDraft,
        >,
    M::Feed: Feed<Backend, Dense>,
{
    let ones = || Buffer::from_f32s(&[1.0; HIDDEN]);
    let parts = works.into_iter().map(|work| Part {
        work,
        shortcut: Some(Arc::new(PlainWeights { norm: ones() })),
    });
    let embedding = Arc::new(matrix(VOCAB, HIDDEN, &values(VOCAB * HIDDEN, 7)));
    Loaded {
        states,
        parts: parts.collect(),
        shortcut: PlainParams {
            dtype: T,
            hidden: HIDDEN,
            norm_eps: 1e-6,
            rounding: NormRounding::Twice,
        },
        last: ones(),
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
        draft: None,
    }
}

/// The scores of `tokens`, in one step or row by row.
fn scores(toy: &Toy, tokens: &[u32], apart: bool) -> Result<Vec<f32>> {
    scored(toy, tokens, apart, Scored::Every)
}

/// The same, of the rows that `scored` says.
fn scored(toy: &Toy, tokens: &[u32], apart: bool, scored: Scored) -> Result<Vec<f32>> {
    let mut sequence = rheon_core::Sequence::new(toy.state()?);
    let chunks = tokens.chunks(if apart { 1 } else { tokens.len() });
    let mut all = Vec::new();
    for tokens in chunks {
        let shape = StepShape::Prefill {
            tokens: tokens.len(),
        };
        let backend = Backend::new();
        let plan = Toy::plan(
            toy.config(),
            shape,
            &mut PlanCtx::new(&backend).scoring(scored),
        )?;
        let queue = Backend::new().new_queue()?;
        let mut step = Step::new(&queue);
        step.stage(&mut sequence, tokens.len())?;
        let mut values = Bindings::new(&plan);
        let bytes = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
        values.bind(plan.inputs()[0], Bound::Buffer(Buffer::from_bytes(bytes)))?;
        step.encode(&plan, &Arch(toy), &mut values, &[&sequence])?;
        let done = step.submit(&queue)?;
        done.done().wait_host()?;
        done.finish(&mut [&mut sequence], &[tokens.len()])?;
        let last = plan.stages().last().unwrap().outputs[0];
        all.extend(values.buffer(last)?.to_f32s());
    }
    Ok(all)
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

const TOKENS: [u32; 9] = [3, 1, 4, 1, 5, 9, 2, 6, 5];

/// A model whose first layer writes and adds nothing, so that the second one has the same input.
fn second(work: Tied, config: Option<(u16, bool)>, states: usize) -> Toy {
    let first = full(used(0, true), keys(1, true, None));
    let config = vec![Some((0, true)), config];
    decoder(config, states, vec![first, work]).unwrap()
}

#[test]
fn a_layer_reads_what_an_earlier_one_wrote() {
    let window = 3;
    for kind in 0..3 {
        let work = |used: StateUse| {
            let keys = keys(2, used.effect == Effect::Writes, Some(3));
            match kind {
                0 => full(used, keys),
                1 => sliding(used, window, keys, true),
                _ => sliding(used, window, keys, false),
            }
        };
        let own = second(work(used(1, true)), Some((1, true)), 2);
        let shared = second(work(used(0, false)), Some((0, false)), 1);
        let [own, shared] = [own, shared].map(|toy| scores(&toy, &TOKENS, false).unwrap());
        // One that doesn't rotate asks keys that were rotated.
        assert_eq!(bits(&own) == bits(&shared), kind < 2, "{kind}");
        let toy = second(work(used(0, false)), Some((0, false)), 1);
        assert_eq!(bits(&scores(&toy, &TOKENS, true).unwrap()), bits(&shared));
    }
}

#[test]
fn a_prompt_scores_its_last_rows_or_none() {
    let first = full(used(0, true), keys(1, true, None));
    let toy = decoder(vec![Some((0, true))], 1, vec![first]).unwrap();
    let every = scores(&toy, &TOKENS, false).unwrap();
    let last = scored(&toy, &TOKENS, false, Scored::Last).unwrap();
    assert_eq!(bits(&last), bits(&every[every.len() - VOCAB..]));
    // Row by row, each is its chunk's last.
    let apart = scored(&toy, &TOKENS, true, Scored::Last).unwrap();
    assert_eq!(bits(&apart), bits(&every));
    let backend = Backend::new();
    let mut cx = PlanCtx::new(&backend).scoring(Scored::Nothing);
    let plan = Toy::plan(toy.config(), StepShape::Prefill { tokens: 3 }, &mut cx).unwrap();
    assert!(plan.stages().iter().all(|stage| stage.block != Block::Head));
}

#[test]
fn an_exit_that_names_another_part_than_the_one_it_leaves_is_refused() {
    // Two parts: the exit leaves part 1, and is made to name part 0.
    let toy = second(full(used(1, true), keys(2, true, None)), Some((1, true)), 2);
    let backend = Backend::new();
    let shape = StepShape::Prefill { tokens: 3 };
    let plan = || Toy::plan(toy.config(), shape, &mut PlanCtx::new(&backend)).unwrap();
    toy.accepts(&plan()).unwrap();

    let mut other = plan();
    for stage in other.stages_mut() {
        if let Block::ResidualExit { sublayer } = &mut stage.block {
            assert_eq!(*sublayer, 1);
            *sublayer = 0;
        }
    }
    assert_matches!(toy.accepts(&other), Err(Error::Contract(_)));
}

#[test]
fn choices_of_attention_matter() {
    let of = |work| {
        let toy = second(work, Some((1, true)), 2);
        bits(&scores(&toy, &TOKENS, false).unwrap())
    };
    let keys = || keys(2, true, Some(3));
    let own = used(1, true);
    let all = of(full(own, keys()));
    assert_eq!(of(sliding(own, 99, keys(), true)), all);
    assert_ne!(of(sliding(own, 3, keys(), true)), all);
    assert_ne!(of(sliding(own, 99, keys(), false)), all);
    // Without a first row to tell apart, nothing differs.
    let first = |work| {
        let toy = second(work, Some((1, true)), 2);
        bits(&scores(&toy, &TOKENS[..1], false).unwrap())
    };
    assert_eq!(
        first(sliding(own, 1, keys(), false)),
        first(full(own, keys()))
    );
}

#[test]
fn a_part_of_ones_own_is_run() {
    let toy = |works, config| decoder(config, 0, works).unwrap();
    let none = toy(Vec::new(), Vec::new());
    let one = toy(vec![Work::Feed(((), Arc::new(())))], vec![None]);
    let [none, one] = [none, one].map(|toy| scores(&toy, &TOKENS, false).unwrap());
    assert_ne!(bits(&none), bits(&one));
    // A stream and its norm point the same way, so what is merged does as well, up to its scale's eps.
    let close = none.iter().zip(&one).all(|(a, b)| (a - b).abs() < 1e-4);
    assert!(close, "{none:?} {one:?}");
}

#[test]
fn parts_that_arent_those_of_the_settings_are_refused() {
    let writer = || full(used(0, true), keys(1, true, None));
    let feed = || Work::Feed(((), Arc::new(())));
    let mixer = Some((0, true));
    assert!(decoder(vec![mixer, None], 1, vec![writer(), feed()]).is_ok());
    for (config, states, works) in [
        (vec![mixer], 1, vec![writer(), feed()]),
        (vec![mixer, None], 1, vec![feed(), writer()]),
        (vec![mixer, None], 1, vec![writer()]),
        (vec![Some((1, true))], 2, vec![writer()]),
        (vec![Some((0, false))], 1, vec![writer()]),
        (vec![mixer], 0, vec![writer()]),
    ] {
        let refused = decoder(config, states, works).err();
        assert_matches!(refused, Some(Error::Request(_)));
    }
}

/// Two layers of which the second one reads what the first one wrote.
fn pair(first: Tied, second: Tied, states: Vec<RowsParams>) -> Result<Toy> {
    let config = vec![Some((0, true)), Some((0, false))];
    with_states(config, states, vec![first, second])
}

#[test]
fn layers_whose_settings_weights_or_effects_dont_fit_are_refused() {
    let state = |window| Grouped::state(&ATTEND, window).unwrap();
    let writer = || full(used(0, true), keys(1, true, None));
    let reader = || full(used(0, false), keys(2, false, Some(3)));
    assert!(pair(writer(), reader(), vec![state(None)]).is_ok());
    let refused = |toy: Result<Toy>| {
        assert_matches!(toy.err(), Some(Error::Request(_) | Error::Contract(_)));
    };
    // A layer that writes without keys.
    refused(decoder(
        vec![Some((0, true))],
        1,
        vec![full(used(0, true), keys(2, false, Some(3)))],
    ));
    // Settings of one kind and weights of another.
    let Work::TokenMixer((own, _, weights)) = writer() else {
        unreachable!("a mixer");
    };
    let mixed = Work::TokenMixer((own, Or::Second(Or::First(params(3))), weights));
    refused(decoder(vec![Some((0, true))], 1, vec![mixed]));
    // A reader before its writer, two writers, and a state that nobody writes.
    refused(decoder(
        vec![Some((0, false)), Some((0, true))],
        1,
        vec![reader(), writer()],
    ));
    refused(decoder(
        vec![Some((0, true)); 2],
        1,
        vec![writer(), writer()],
    ));
    refused(decoder(vec![Some((0, true))], 2, vec![writer()]));
    // A state with rows of other widths, of as many bytes in all, of another type, and one that keeps too few.
    let other = |change: &dyn Fn(&mut RowsParams)| {
        let mut state = state(None);
        change(&mut state);
        state
    };
    for state in [
        other(&|s| s.tensors[0].width /= 2),
        other(&|s| s.tensors[1].width *= 2),
        other(&|s| s.tensors[0].dtype = DType::BF16),
        other(&|s| s.tensors.truncate(1)),
        state(NonZeroUsize::new(5)),
    ] {
        refused(pair(writer(), reader(), vec![state]));
    }
    // Sizes of heads that don't fit, and a reader of the kept rows alone that reads its own.
    let sized = |change: &dyn Fn(&mut AttendParams)| {
        let Work::TokenMixer((own, Or::First(mut params), weights)) = writer() else {
            unreachable!("full attention");
        };
        change(&mut params.attend);
        Work::TokenMixer((own, Or::First(params), weights))
    };
    for change in [
        &(|a: &mut AttendParams| a.heads = 3) as &dyn Fn(&mut AttendParams),
        &|a| a.heads = usize::MAX - 1,
        &|a| a.key_heads = 0,
        &|a| a.value = 0,
    ] {
        let toy = decoder(vec![Some((0, true))], 1, vec![sized(change)]);
        assert!(toy.is_err());
    }
    let Work::TokenMixer((_, params, weights)) = reader() else {
        unreachable!("a mixer");
    };
    let state_of = state(None);
    let check = |effect| {
        <<Tiny as Model>::TokenMixer as TokenMixer<Backend, Dense>>::check(
            &params,
            &weights,
            &[(&state_of, effect)],
            Passing::NONE,
        )
    };
    assert!(check(Effect::ReadsStep).is_ok());
    assert_matches!(check(Effect::ReadsKept), Err(Error::Contract(_)));
    let slides = |window, writes: bool| {
        let keys = keys(2, writes, Some(3));
        sliding(used(0, writes), window, keys, true)
    };
    let kept = || vec![state(NonZeroUsize::new(5))];
    assert!(pair(slides(5, true), slides(4, false), kept()).is_ok());
    refused(pair(slides(5, true), slides(6, false), kept()));
    refused(pair(slides(6, true), slides(5, false), kept()));
}

/// A layer that only reads makes no keys or values, so it takes no terms of theirs, even holding their matrices.
#[test]
fn a_layer_that_reads_takes_no_terms_of_keys_or_values() {
    let toy = || {
        let state = Grouped::state(&ATTEND, NonZeroUsize::new(4)).unwrap();
        let writer = sliding(used(0, true), 4, keys(1, true, Some(3)), true);
        let reader = sliding(used(0, false), 2, keys(2, true, Some(3)), true);
        pair(writer, reader, vec![state]).unwrap()
    };
    let lora = || {
        let record = LowRankRecord {
            a: Buffer::from_f32s(&values(2 * HIDDEN, 7)),
            b: Buffer::from_f32s(&[0.0; 2 * HIDDEN]),
            rank: 2,
            scale: 1.0,
        };
        Some((record, AddAt::Rounded))
    };
    // A term on one of the queries, keys or values (`which`) of part `part`.
    let with = |part: usize, which: usize| {
        let toy = toy();
        let mut terms = DecoderTerms::<Tiny, Backend, LowRank>::empty(toy.loaded());
        let mut keys = GroupedTerms::default();
        *[&mut keys.queries, &mut keys.keys, &mut keys.values][which] = lora();
        let attention = AttentionTerms { keys, reading: () };
        terms.parts[part] = Work::TokenMixer(Some(Or::Second(Some(Or::First(attention)))));
        toy.with_terms(terms).map(|_| ())
    };
    with(0, 1).unwrap();
    with(1, 0).unwrap();
    assert_matches!(with(1, 1), Err(Error::Request(_)));
    assert_matches!(with(1, 2), Err(Error::Request(_)));
}

/// A window of no rows reads nothing, at the first place too, and needs no rows of its step.
#[test]
fn a_layer_may_read_nothing() {
    let of = |window| {
        let state = Grouped::state(&ATTEND, NonZeroUsize::new(4)).unwrap();
        let writer = sliding(used(0, true), 4, keys(1, true, Some(3)), true);
        let reader = sliding(used(0, false), window, keys(2, false, Some(3)), true);
        let toy = pair(writer, reader, vec![state]).unwrap();
        let [whole, apart] = [false, true].map(|apart| scores(&toy, &TOKENS, apart).unwrap());
        assert_eq!(bits(&whole), bits(&apart), "{window}");
        assert!(whole.iter().all(|score| score.is_finite()));
        whole
    };
    assert_ne!(bits(&of(0)), bits(&of(4)));
    let state = Grouped::state(&ATTEND, NonZeroUsize::new(4)).unwrap();
    for (window, fits) in [(0, true), (1, false)] {
        let Work::TokenMixer((_, params, weights)) =
            sliding(used(0, false), window, keys(2, false, Some(3)), true)
        else {
            unreachable!("a mixer");
        };
        let got = <<Tiny as Model>::TokenMixer as TokenMixer<Backend, Dense>>::check(
            &params,
            &weights,
            &[(&state, Effect::ReadsKept)],
            Passing::NONE,
        );
        assert_eq!(got.is_ok(), fits, "{window}");
    }
}

#[test]
fn a_window_is_the_same_whether_the_state_keeps_more() {
    let toy = |kept: Option<usize>| {
        let kept = kept.and_then(NonZeroUsize::new);
        let state = Grouped::state(&ATTEND, kept).unwrap();
        let keys = |keyed| keys(2, keyed, Some(3));
        let writer = sliding(used(0, true), 4, keys(true), true);
        let reader = sliding(used(0, false), 2, keys(false), true);
        pair(writer, reader, vec![state]).unwrap()
    };
    let whole = scores(&toy(None), &TOKENS, false).unwrap();
    for kept in [4, 6] {
        for apart in [false, true] {
            let own = scores(&toy(Some(kept)), &TOKENS, apart).unwrap();
            assert_eq!(bits(&own), bits(&whole), "{kept}");
        }
    }
}

#[test]
fn a_plans_choice_of_weights_is_used() {
    let toy = decoder(vec![None], 0, vec![Work::Feed(((), Arc::new(())))]).unwrap();
    let shape = StepShape::Prefill { tokens: 1 };
    let mut plan = Toy::plan(toy.config(), shape, &mut PlanCtx::new(&Backend::new())).unwrap();
    for rounded in [false, true] {
        if rounded {
            let rounded = [WeightArithmetic::Rounded];
            let feed = plan.stages_mut().iter_mut();
            for stage in feed {
                if let Block::FeedForward { arithmetic, .. } = &mut stage.block {
                    *arithmetic = RecordArithmetic::from(rounded);
                }
            }
        }
        let queue = Backend::new().new_queue().unwrap();
        let mut sequence = rheon_core::Sequence::new(toy.state().unwrap());
        let mut step = Step::new(&queue);
        step.stage(&mut sequence, 1).unwrap();
        let mut values = Bindings::new(&plan);
        let tokens = Bound::Buffer(Buffer::from_bytes(vec![0; 4]));
        values.bind(plan.inputs()[0], tokens).unwrap();
        let outcome = step.encode(&plan, &Arch(&toy), &mut values, &[&sequence]);
        assert_eq!(outcome.is_err(), rounded);
    }
}

mod either {
    //! Attention, and a sum of one's own, which keeps its own.

    use rheon_mixers::{Either, Passed, UsedStates};
    use rheon_states::{Rows, RowsParams};

    use super::*;

    struct Echoes;

    impl TokenMixer<Backend, Dense> for Echoes {
        type Params = ();
        type State = Rows;
        type Weights = ();
        type Terms<R: Send + Sync> = ();

        fn borrow<R: Send + Sync>((): &()) {}

        fn check_terms<T: Term<Backend>>(
            _: &Backend,
            _: (&(), &()),
            (): &(),
            _: &[Effect],
        ) -> Result<()> {
            Ok(())
        }

        fn check((): &(), (): &(), _: &[(&RowsParams, Effect)], _: Passing) -> Result<()> {
            Ok(())
        }

        fn encode<T: Term<Backend>>(
            b: &Backend,
            batch: &mut Batch,
            (): &(),
            _: (&(), &(), Option<&RefCell<Keep<Backend>>>),
            _: StepShape,
            x: &Buffer,
            states: UsedStates<'_, '_, Backend, Rows>,
            _: &mut Passed<'_, Backend>,
            out: &mut Buffer,
        ) -> Result<()> {
            for held in states.iter_mut().flatten() {
                held.write(b, batch)?;
            }
            let arithmetic = RecordArithmetic::default();
            <Echo as Feed<Backend, Dense>>::encode::<T>(
                b,
                batch,
                &(),
                &(),
                &(),
                &arithmetic,
                x,
                (out, None),
            )
        }
    }

    struct Two;

    impl Model for Two {
        type Config = Config;
        type Quant = Dense;
        type TokenMixer = Either<Echoes, First>;
        type Feed = Echo;
        type Tokens = NoTokens;
        type Shortcut = Plain;
        type Ends = Table;
        type Join = rheon_decoder::NoDraft;

        fn layout(config: &Config) -> Result<Layout> {
            Tiny::layout(config)
        }
    }

    fn model(kinds: &[bool], states: &[bool]) -> Result<Decoder<Two, Backend>> {
        let ones = || Buffer::from_f32s(&[1.0; HIDDEN]);
        let state = || Grouped::state(&ATTEND, None).unwrap();
        let embedding = Arc::new(matrix(VOCAB, HIDDEN, &values(VOCAB * HIDDEN, 7)));
        let config = (0..kinds.len()).map(|at| Some((u16::try_from(at).unwrap(), true)));
        let config: Config = config.collect();
        let parts = kinds.iter().enumerate().map(|(at, &attends)| {
            let used = used(u16::try_from(at).unwrap(), true);
            let weights = AttentionWeights {
                keys: keys(2, true, Some(3)),
                reading: (),
                combine: (),
                norms: (),
                rotation: table(),
            };
            let shortcut = PlainWeights { norm: ones() };
            if attends {
                Part::token_mixer(
                    used.into(),
                    Or::Second(params(())),
                    Or::Second(weights),
                    shortcut,
                )
            } else {
                Part::token_mixer(used.into(), Or::First(()), Or::First(()), shortcut)
            }
        });
        let model = Loaded {
            states: states
                .iter()
                .map(|&attends| {
                    if attends {
                        Or::Second(state())
                    } else {
                        Or::First(state())
                    }
                })
                .collect(),
            parts: parts.collect(),
            shortcut: PlainParams {
                dtype: T,
                hidden: HIDDEN,
                norm_eps: 1e-6,
                rounding: NormRounding::Twice,
            },
            last: ones(),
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
            draft: None,
        };
        Decoder::new(Arc::new(Backend::new()), config, model)
    }

    #[test]
    fn unlike_mixers_are_in_one_model() {
        let score = |kinds: &[bool]| {
            let toy = model(kinds, kinds).unwrap();
            let mut sequence = rheon_core::Sequence::new(toy.state().unwrap());
            let shape = StepShape::Prefill {
                tokens: TOKENS.len(),
            };
            let backend = Backend::new();
            let mut ctx = PlanCtx::new(&backend);
            let plan = Decoder::<Two, Backend>::plan(toy.config(), shape, &mut ctx).unwrap();
            let queue = Backend::new().new_queue().unwrap();
            let mut step = Step::new(&queue);
            step.stage(&mut sequence, TOKENS.len()).unwrap();
            let mut values = Bindings::new(&plan);
            let bytes = TOKENS.iter().flat_map(|t| t.to_le_bytes()).collect();
            let tokens = Bound::Buffer(Buffer::from_bytes(bytes));
            values.bind(plan.inputs()[0], tokens).unwrap();
            step.encode(&plan, &Arch(&toy), &mut values, &[&sequence])
                .unwrap();
            let done = step.submit(&queue).unwrap();
            done.finish(&mut [&mut sequence], &[TOKENS.len()]).unwrap();
            let last = plan.stages().last().unwrap().outputs[0];
            bits(&values.buffer(last).unwrap().to_f32s())
        };
        let [both, other, echoes] =
            [&[false, true][..], &[true, false], &[false, false]].map(score);
        assert!(both != other && both != echoes && other != echoes);
    }

    #[test]
    fn a_state_of_the_other_kind_is_refused() {
        assert!(model(&[true], &[true]).is_ok());
        for (kinds, states) in [([true], [false]), ([false], [true])] {
            let refused = model(&kinds, &states).err();
            assert_matches!(refused, Some(Error::Request(_)));
        }
    }
}

type Seq = rheon_core::Sequence<
    rheon_states::States<Backend, rheon_decoder::KeptOf<Tiny, Backend>>,
    Backend,
>;

/// A step of one token for each of `sequences`, with each sequence's last row picked before the head if `picked`, as a pass may.
fn decode(toy: &Toy, sequences: &mut [&mut Seq], tokens: &[u32], picked: bool) -> Vec<u32> {
    let shape = StepShape::Decode {
        sequences: sequences.len(),
    };
    let backend = Backend::new();
    let mut plan = Toy::plan(toy.config(), shape, &mut PlanCtx::new(&backend)).unwrap();
    if picked {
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
    }
    let queue = backend.new_queue().unwrap();
    let mut step = Step::new(&queue);
    for sequence in sequences.iter_mut() {
        step.stage(sequence, 1).unwrap();
    }
    let mut values = Bindings::new(&plan);
    let bytes = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
    values
        .bind(plan.inputs()[0], Bound::Buffer(Buffer::from_bytes(bytes)))
        .unwrap();
    let held: Vec<_> = sequences.iter().map(|s| &**s).collect();
    step.encode(&plan, &Arch(toy), &mut values, &held).unwrap();
    let done = step.submit(&queue).unwrap();
    done.done().wait_host().unwrap();
    done.finish(sequences, &vec![1; tokens.len()]).unwrap();
    let last = plan.stages().last().unwrap().outputs[0];
    bits(&values.buffer(last).unwrap().to_f32s())
}

#[test]
fn each_sequence_keeps_its_last_row() {
    let first = full(used(0, true), keys(1, true, None));
    let toy = decoder(vec![Some((0, true))], 1, vec![first]).unwrap();
    let run = |picked| {
        let mut a = rheon_core::Sequence::new(toy.state().unwrap());
        let mut b = rheon_core::Sequence::new(toy.state().unwrap());
        let first = decode(&toy, &mut [&mut a, &mut b], &[3, 1], picked);
        let second = decode(&toy, &mut [&mut a, &mut b], &[4, 1], picked);
        [first, second].concat()
    };
    assert!(rheon_core::Drive::scoring(&toy).last_only);
    let (picked, every) = (run(true), run(false));
    assert_eq!(picked.len(), 4 * VOCAB);
    assert_eq!(picked, every);
}

/// Tiny's pieces with feed `F`, each part running the declaration that its settings name beside it.
struct Declared<F>(PhantomData<fn() -> F>);

impl<F: 'static> Model for Declared<F> {
    type Config = (Config, Vec<u32>);
    type Quant = Dense;
    type TokenMixer = <Tiny as Model>::TokenMixer;
    type Feed = F;
    type Tokens = NoTokens;
    type Shortcut = Plain;
    type Ends = Table<Copied>;
    type Join = rheon_decoder::NoDraft;

    fn layout((config, _): &(Config, Vec<u32>)) -> Result<Layout> {
        Tiny::layout(config)
    }

    fn declared((_, declared): &(Config, Vec<u32>)) -> &[u32] {
        declared
    }
}

/// A feed that gives its input, with terms on two products, `a` and `b`, that it walks in their order, or, if `REORDERS`, the full
/// ones first: an order that its terms decide, which a walk mustn't have.
struct Slotted<const REORDERS: bool>;

impl<const REORDERS: bool> Feed<Backend, Dense> for Slotted<REORDERS> {
    type Params = ();
    type Weights = ();
    type Terms<R: Send + Sync> = [TermSlot<R>; 2];

    fn borrow<R: Send + Sync>(terms: &[TermSlot<R>; 2]) -> [TermSlot<&R>; 2] {
        terms
            .each_ref()
            .map(|slot| slot.as_ref().map(|(r, at)| (r, *at)))
    }

    fn check_terms<T: Term<Backend>>(
        _: &Backend,
        (): &(),
        (): &(),
        _: &[TermSlot<T::Record>; 2],
    ) -> Result<()> {
        Ok(())
    }

    fn encode<T: Term<Backend>>(
        b: &Backend,
        batch: &mut Batch,
        (): &(),
        (): &(),
        _: &[TermSlot<&T::Record>; 2],
        _: &RecordArithmetic,
        x: &Buffer,
        (out, _): (&mut Buffer, Option<&mut Keep<Backend>>),
    ) -> Result<()> {
        let rows = rheon_core::CacheRows {
            buffer: x,
            start: 0,
            rows: rheon_core::DeviceBuffer::byte_len(x) / 4,
        };
        b.copy_rows(batch, 4, &[rows], out)
    }
}

impl<const REORDERS: bool> FeedSlots<Backend, Dense> for Slotted<REORDERS> {
    fn slots<R: Send + Sync>(
        _: (&(), &()),
        terms: &mut [TermSlot<R>; 2],
        visit: &mut impl SlotVisit<R>,
    ) -> Result<()> {
        let order = if REORDERS && terms[0].is_none() && terms[1].is_some() {
            [1, 0]
        } else {
            [0, 1]
        };
        for at in order {
            visit.slot(&[["a", "b"][at]], &mut terms[at])?;
        }
        Ok(())
    }
}

/// A decoder of feeds `F`, its parts running the declarations `declared` names: a writer of state 0, a feed, a writer of state 1, a
/// feed.
fn declared<F>(declared: Vec<u32>) -> Result<Decoder<Declared<F>, Backend>>
where
    F: Feed<Backend, Dense, Params = (), Weights = ()>,
{
    let config = vec![Some((0, true)), None, Some((1, true)), None];
    let state = Grouped::state(&ATTEND, None)?;
    let feed = || Work::Feed(((), Arc::new(())));
    let works = vec![
        full(used(0, true), keys(1, true, None)),
        feed(),
        full(used(1, true), keys(2, true, None)),
        feed(),
    ];
    let loaded = loaded(vec![state; 2], works);
    Decoder::new(Arc::new(Backend::new()), (config, declared), loaded)
}

#[test]
fn declarations_that_dont_fit_the_layout_are_refused() {
    assert!(declared::<Echo>(vec![0, 1, 0, 1]).is_ok());
    assert!(declared::<Echo>(Vec::new()).is_ok());

    // One for each part, and those of one declaration of one kind.
    let short = declared::<Echo>(vec![0, 1, 0]).map(drop);
    assert_matches!(
        cause::<SharedError>(&short.unwrap_err()),
        SharedError::Parts { actual: 3, .. }
    );
    let spanning = declared::<Echo>(vec![0, 0, 1, 1]).map(drop);
    assert_matches!(
        cause::<SharedError>(&spanning.unwrap_err()),
        SharedError::Kinds { .. }
    );
}

#[test]
fn a_walk_whose_order_its_terms_decide_is_refused_when_shared_terms_are_installed() {
    let record = || LowRankRecord {
        a: Buffer::from_f32s(&[0.0; 2]),
        b: Buffer::from_f32s(&[0.0; 2]),
        rank: 1,
        scale: 1.0,
    };
    let records = || {
        [("declared.1.b", record()), ("parts.1.a", record())]
            .map(|(at, record)| {
                (
                    rheon_core::ProductKey::parse(at).unwrap(),
                    (record, AddAt::Rounded),
                )
            })
            .into()
    };
    let ordered = declared::<Slotted<false>>(vec![0, 1, 2, 1]).unwrap();
    assert!(ordered.with_term_records::<LowRank>(records()).is_ok());

    // Part 1 walks its declaration's terms `b` first and its own `a` first.
    let reordering = declared::<Slotted<true>>(vec![0, 1, 2, 1]).unwrap();
    let refused = reordering.with_term_records::<LowRank>(records()).map(drop);
    assert_matches!(
        cause::<SharedError>(&refused.unwrap_err()),
        SharedError::Slots { .. }
    );
}
