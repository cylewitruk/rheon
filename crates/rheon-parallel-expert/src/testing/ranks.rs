//! Ranks in one process give the tokens of one alone, whoever runs which expert, however late their replies, and after one fails;
//! a rank alone plans as the plain engine; each layer's gate picks what its route does; and experts guessed ahead change no tokens.

use std::{
    assert_matches,
    collections::BTreeMap,
    sync::{Arc, Mutex},
};

use rheon_core::{
    DType, ExpertKey, Guesses, Need, Observing, Routing, TensorDesc, TensorView,
    ir::{Scored, StepShape},
};
use rheon_predict::{Far, Lookahead};
use rheon_sample::{Chooser, Limit, TokenEngine};
use rheon_sched_single::testing::{Subject, prompt};

use super::failing::{At, fails_at};
use super::{
    Counts as _, How, Links, Over, Routed, Split, Talk, all_of_the_next, answered, conversation,
    experts, layers, lookahead, near, one_step, placed, plain, plain_engine, plain_engine_with,
    serving, split, split_with, whole_prompt,
};
use crate::Copied;

/// The routing rank's links, kept to stop them once its engine is gone.
fn kept<L>(links: &BTreeMap<u16, Arc<L>>) -> BTreeMap<u16, Arc<L>> {
    (links.iter())
        .map(|(&rank, link)| (rank, Arc::clone(link)))
        .collect()
}

/// Experts split between ranks give the single rank's tokens: all on the routing rank, all on another, by expert, with a rank that
/// has a link but none of them, and by layer. A rank without experts is never asked; those with some are, together.
pub fn experts_split_between_ranks_give_the_single_ranks_tokens<S: Routed, K: Links<S::Backend>>(
    over: &Over<S, K>,
) {
    type Rule = fn(u16, ExpertKey) -> u16;
    let Over(subject, _) = over;
    let want = conversation(subject, &mut plain(subject));
    let cases: [(&str, Rule, &[u16]); 5] = [
        ("all here", |_, _| 0, &[2]),
        ("all on one other", |_, _| 1, &[2, 3]),
        ("by expert", |ranks, key| key.expert % ranks, &[2, 3, 4]),
        // Rank 2 has a link but none of the experts.
        ("one with none", |_, key| key.expert % 2, &[3]),
        (
            "by layer",
            |ranks, key| (key.layer + key.expert / 2) % ranks,
            &[2, 4],
        ),
    ];
    let layers = layers(&subject.catalog());
    for (name, rule, ranks) in cases {
        for &ranks in ranks {
            let placement = placed(subject, |key| rule(ranks, key));
            let how = (ranks, &placement, How::default());
            let (links, servers) = serving::<S, K, ()>(over, how, |_, _| None);
            let mut engine: Split<S, Arc<K::Link>> =
                split::<S, _, _, Copied>(subject.shared(), &placement, kept(&links), |_| ());
            assert_eq!(
                conversation(subject, &mut engine),
                want,
                "{name}, {ranks} ranks"
            );
            drop(engine);
            let owns = |rank| {
                (layers.iter()).any(|&(layer, count)| {
                    (0..u16::try_from(count).unwrap())
                        .any(|expert| rule(ranks, ExpertKey { layer, expert }) == rank)
                })
            };
            let answered = answered(&links, servers);
            for (rank, &(count, _)) in (1..).zip(&answered) {
                assert!(
                    owns(rank) || count == 0,
                    "{name}, {ranks} ranks, rank {rank}"
                );
            }
            let asked = answered.iter().map(|(count, _)| count).sum::<usize>();
            assert_eq!(asked > 0, (1..ranks).any(owns), "{name}, {ranks} ranks");
        }
    }
}

/// The subject's whole prompt, read in one step, then six tokens decoded one after another give the single rank's tokens, its
/// experts split by expert over two ranks and three, or all on another; each other rank is asked.
pub fn a_whole_prompt_then_decoding_split_over_ranks_gives_one_ranks_tokens<S, K>(over: &Over<S, K>)
where
    S: Routed,
    K: Links<S::Backend>,
{
    type Rule = fn(ExpertKey) -> u16;
    let Over(subject, _) = over;
    let want = whole_prompt(subject, &mut plain_engine_with(subject, one_step(subject)));
    let cases: [(u16, Rule); 3] = [
        (2, |key| key.expert % 2),
        (3, |key| key.expert % 3),
        (2, |_| 1),
    ];
    for (ranks, rule) in cases {
        let placement = placed(subject, rule);
        let how = (ranks, &placement, How::default());
        let (links, servers) = serving::<S, K, ()>(over, how, |_, _| None);
        let to = (&placement, kept(&links));
        let mut engine: Split<S, Arc<K::Link>> =
            split_with::<S, _, _, Copied>(subject.shared(), to, |_| (), one_step(subject));
        assert_eq!(whole_prompt(subject, &mut engine), want, "{ranks} ranks");
        drop(engine);
        let answered = answered(&links, servers);
        assert!(
            answered.iter().all(|&(n, _)| n > 0),
            "{ranks} ranks: {answered:?}"
        );
    }
}

/// Replies that come late, in reverse order, are waited for.
pub fn replies_that_come_late_are_waited_for<S: Routed, K: Links<S::Backend>>(over: &Over<S, K>) {
    let Over(subject, _) = over;
    let want = conversation(subject, &mut plain(subject));
    let placement = placed(subject, |key| key.expert % 3);
    let how = How {
        late: true,
        ..How::default()
    };
    let (links, servers) = serving::<S, K, ()>(over, (3, &placement, how), |_, _| None);
    let mut engine: Split<S, Arc<K::Link>> =
        split::<S, _, _, Copied>(subject.shared(), &placement, kept(&links), |_| ());
    assert_eq!(conversation(subject, &mut engine), want);
    drop(engine);
    assert!(answered(&links, servers).iter().all(|&(n, _)| n > 0));
}

/// A failed reply fails the read, which keeps nothing, and a retry gives the same tokens.
pub fn a_failed_reply_fails_the_read_and_a_retry_gives_the_same<S: Routed, K: Links<S::Backend>>(
    over: &Over<S, K>,
) {
    let Over(subject, _) = over;
    let want = conversation(subject, &mut plain(subject));
    let placement = placed(subject, |key| key.expert % 2);
    let how = How {
        fail_first: true,
        ..How::default()
    };
    let (links, servers) = serving::<S, K, ()>(over, (2, &placement, how), |_, _| None);
    let mut engine: Split<S, Arc<K::Link>> =
        split::<S, _, _, Copied>(subject.shared(), &placement, kept(&links), |_| ());
    let read = TokenEngine::read(
        &mut engine,
        &prompt(subject),
        &Chooser::greedy(),
        &Limit::None,
    );
    assert_matches!(read, Err(_));
    assert_eq!(engine.tokens(), [] as [u32; 0]);
    assert_eq!(conversation(subject, &mut engine), want);
    drop(engine);
    answered(&links, servers);
}

/// A step that fails once shares are under way, as another is sent, as work for this rank is recorded, as rows are received or as too few
/// are, keeps nothing and leaves nothing: the next give the single rank's bytes.
pub fn a_step_that_fails_after_sending_leaves_nothing_behind<S: Routed, K: Links<S::Backend>>(
    over: &Over<S, K>,
) {
    let stages = [At::Sending, At::Here, At::Receiving, At::Short];
    fails_at::<S, K, Copied>(over, &stages);
}

/// One rank alone, with no links and no guesser, lands its steps as the plain engine does.
pub fn one_rank_without_a_guesser_plans_as_the_plain_engine<S: Routed, K: Links<S::Backend>>(
    Over(subject, _): &Over<S, K>,
) {
    type Guesser<S> = Arc<Lookahead<<S as Subject>::Backend, <S as Routed>::Store>>;
    let plain = plain_engine(subject);
    let none = BTreeMap::<u16, Arc<K::Link>>::new();
    let alone: Split<S, Arc<K::Link>, Option<Guesser<S>>> =
        split::<S, _, _, Copied>(subject.shared(), &placed(subject, |_| 0), none, |_| None);
    for shape in [
        StepShape::Prefill { tokens: 4 },
        StepShape::Decode { sequences: 1 },
    ] {
        let want = plain.landings(shape, Scored::Every).unwrap();
        assert_eq!(
            alone.landings(shape, Scored::Every).unwrap(),
            want,
            "{shape:?}"
        );
    }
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
    fn observing(&self) -> Observing {
        Observing {
            router_input: true,
            picks: Need::Required,
        }
    }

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

/// Each layer's gate picks what its route picks, through a conversation and through the whole prompt read at once: of every row,
/// or of the rows the subject holds clear, which are most.
pub fn each_layers_gate_picks_what_its_route_picks<S: Routed, K: Links<S::Backend>>(
    Over(subject, _): &Over<S, K>,
) {
    let (gates, top, clearance) = (subject.gates(), subject.top(), subject.clearance());
    for talk in Talk::BOTH {
        let heard = Arc::new(Heard::default());
        let told = Arc::clone(&heard);
        let to = (
            &placed(subject, |_| 0),
            BTreeMap::<u16, Arc<K::Link>>::new(),
        );
        let mut engine: Split<S, Arc<K::Link>, Arc<Heard>> =
            split_with::<S, _, _, Copied>(subject.shared(), to, |_| told, talk.settings(subject));
        talk.picks(subject, &mut engine, |_| ());
        let pairs = heard.pairs.lock().unwrap();
        assert!(!pairs.is_empty(), "{talk:?}");
        let mut checked = 0;
        for (layer, row, picks) in pairs.iter() {
            if clearance.as_ref().is_some_and(|clear| !clear(*layer, row)) {
                continue;
            }
            let mut guessed = gates[layer].best(row, top);
            let mut picks = picks.clone();
            guessed.sort_unstable();
            picks.sort_unstable();
            assert_eq!(guessed, picks, "{talk:?}, layer {layer}");
            checked += 1;
        }
        assert!(
            checked * 2 > pairs.len(),
            "{talk:?}: {checked} of {}",
            pairs.len()
        );
    }
}

/// Experts guessed ahead on both ranks, each of those it runs, change no tokens; both guess.
pub fn experts_guessed_ahead_on_both_ranks_change_no_tokens<S: Routed, K: Links<S::Backend>>(
    over: &Over<S, K>,
) {
    let Over(subject, _) = over;
    let want = conversation(subject, &mut plain(subject));
    let placement = placed(subject, |key| key.expert % 2);
    let far = || all_of_the_next(experts(subject));
    let helper = |store, rank| Some(lookahead(subject, store, (&placement, rank), far()));
    let (links, servers) = serving::<S, K, _>(over, (2, &placement, How::default()), helper);
    let mut ours = None;
    let guessing = |store| {
        let guesses = lookahead(subject, store, (&placement, 0), far());
        ours = Some(Arc::clone(&guesses));
        guesses
    };
    let mut engine: Split<S, Arc<K::Link>, _> =
        split::<S, _, _, Copied>(subject.shared(), &placement, kept(&links), guessing);
    assert_eq!(conversation(subject, &mut engine), want);
    drop(engine);
    let [(_, helper)] = answered(&links, servers)[..] else {
        panic!("one helper")
    };
    let lead = ours.unwrap().counted();
    assert!(lead[0] > 0 && helper.unwrap()[0] > 0, "{lead:?} {helper:?}");
}

/// Experts guessed on one rank, alone, the next two layers' and measured, change no tokens, through a conversation and through the
/// whole prompt read at once; and some are guessed.
pub fn experts_guessed_on_one_rank_change_no_tokens<S: Routed, K: Links<S::Backend>>(
    Over(subject, _): &Over<S, K>,
) {
    let placement = placed(subject, |_| 0);
    for talk in Talk::BOTH {
        let far = near(experts(subject), subject.top());
        let mut ours = None;
        let guessing = |store| {
            let guesses = lookahead(subject, store, (&placement, 0), far);
            ours = Some(Arc::clone(&guesses));
            guesses
        };
        let to = (&placement, BTreeMap::<u16, Arc<K::Link>>::new());
        let mut engine: Split<S, Arc<K::Link>, _> =
            split_with::<S, _, _, Copied>(subject.shared(), to, guessing, talk.settings(subject));
        let got = talk.picks(subject, &mut engine, |_| ());
        assert_eq!(got, talk.plain(subject), "{talk:?}");
        assert!(ours.unwrap().counted()[0] > 0, "{talk:?}");
    }
}

/// A guesser of nothing only splits, through a conversation and through the whole prompt read at once: the same tokens, and
/// nothing guessed.
pub fn a_guesser_of_nothing_only_splits<S: Routed, K: Links<S::Backend>>(
    Over(subject, _): &Over<S, K>,
) {
    let placement = placed(subject, |_| 0);
    let layers = layers(&subject.catalog());
    let last = layers.last().map_or(0, |&(layer, _)| usize::from(layer));
    for talk in Talk::BOTH {
        // Nothing, as far ahead as any layer is.
        let far = Far {
            counts: vec![0; last + 1],
            many: usize::MAX,
            measure: None,
            ..near(0, 0)
        };
        let mut ours = None;
        let guessing = |store| {
            let guesses = lookahead(subject, store, (&placement, 0), far);
            ours = Some(Arc::clone(&guesses));
            guesses
        };
        let to = (&placement, BTreeMap::<u16, Arc<K::Link>>::new());
        let mut engine: Split<S, Arc<K::Link>, _> =
            split_with::<S, _, _, Copied>(subject.shared(), to, guessing, talk.settings(subject));
        let got = talk.picks(subject, &mut engine, |_| ());
        assert_eq!(got, talk.plain(subject), "{talk:?}");
        assert_eq!(ours.unwrap().counted(), [0, 0], "{talk:?}");
    }
}
