//! Experts guessed ahead, beside the model's own guesses of its next token, change no tokens: on both ranks, and on one alone. Both
//! guessers run.

use std::{collections::BTreeMap, sync::Arc};

use super::{
    Counts as _, How, Links, Over, RoutedDrafting, Split, Talk, all_of_the_next, answered,
    conversation, conversation_with, experts, lookahead, near, placed, plain, serving, split,
    split_with,
};
use crate::Copied;

/// Both guesses, of experts and of the next token, on both ranks, change no tokens; each rank guesses experts, and the model guesses
/// tokens.
pub fn both_guesses_on_both_ranks_change_no_tokens<S: RoutedDrafting, K: Links<S::Backend>>(
    over: &Over<S, K>,
) {
    let Over(subject, _) = over;
    let want = conversation(subject, &mut plain(subject));
    let placement = placed(subject, |key| key.expert % 2);
    let far = || all_of_the_next(experts(subject));
    let helper = |store, rank| Some(lookahead(subject, store, (&placement, rank), far()));
    let (links, servers) = serving::<S, K, _>(over, (2, &placement, How::default()), helper);
    let kept = (links.iter()).map(|(&rank, link)| (rank, Arc::clone(link)));
    let mut ours = None;
    let guessing = |store| {
        let guesses = lookahead(subject, store, (&placement, 0), far());
        ours = Some(Arc::clone(&guesses));
        guesses
    };
    let mut engine: Split<S, Arc<K::Link>, _> = split::<S, _, _, Copied>(
        subject.shared_drafting(),
        &placement,
        kept.collect(),
        guessing,
    );
    let mut tokens = 0;
    let got = conversation_with(subject, &mut engine, |e| {
        tokens += usize::from(e.guess().is_some());
    });
    assert_eq!(got, want);
    drop(engine);
    let answered = answered(&links, servers);
    assert!(answered.iter().all(|&(n, _)| n > 0), "{answered:?}");
    let lead = ours.unwrap().counted();
    let helpers: Vec<u64> = answered.iter().map(|(_, c)| c.unwrap()[0]).collect();
    assert!(lead[0] > 0, "{lead:?}");
    assert!(helpers.iter().all(|&n| n > 0), "{helpers:?}");
    assert!(tokens > 0, "no token guessed");
}

/// One host alone is one rank, with no links: guessing experts there, all of the next layer's or the next two layers' measured,
/// changes no tokens, through a conversation (prompts, decoding and checks of the model's own guesses) and through the whole
/// prompt read at once; both guess.
pub fn both_guesses_on_one_rank_change_no_tokens<S: RoutedDrafting, K: Links<S::Backend>>(
    Over(subject, _): &Over<S, K>,
) {
    let placement = placed(subject, |_| 0);
    for talk in Talk::BOTH {
        let want = talk.plain(subject);
        let fars = [
            all_of_the_next(experts(subject)),
            near(experts(subject), subject.top()),
        ];
        for far in fars {
            let what = format!("{talk:?}, {far:?}");
            let mut ours = None;
            let guessing = |store| {
                let guesses = lookahead(subject, store, (&placement, 0), far);
                ours = Some(Arc::clone(&guesses));
                guesses
            };
            let to = (&placement, BTreeMap::<u16, Arc<K::Link>>::new());
            let settings = talk.settings(subject);
            let mut engine: Split<S, Arc<K::Link>, _> =
                split_with::<S, _, _, Copied>(subject.shared_drafting(), to, guessing, settings);
            let mut tokens = 0;
            let got = talk.picks(subject, &mut engine, |e| {
                tokens += usize::from(e.guess().is_some());
            });
            assert_eq!(got, want, "{what}");
            assert!(ours.unwrap().counted()[0] > 0, "{what}");
            assert!(tokens > 0, "{what}: no token guessed");
        }
    }
}
