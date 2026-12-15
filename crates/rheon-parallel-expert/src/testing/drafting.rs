//! Experts guessed ahead, beside the model's own guesses of its next token, change no tokens: on both ranks, and on one alone.

use std::{collections::BTreeMap, sync::Arc};

use super::{
    How, Links, Over, RoutedDrafting, Split, all_of_the_next, answered, conversation, experts,
    lookahead, placed, plain, serving, split,
};
use crate::Copied;

/// Both guesses, of experts and of the next token, on both ranks, change no tokens.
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
    let guessing = |store| lookahead(subject, store, (&placement, 0), far());
    let mut engine: Split<S, Arc<K::Link>, _> = split::<S, _, _, Copied>(
        subject.shared_drafting(),
        &placement,
        kept.collect(),
        guessing,
    );
    assert_eq!(conversation(subject, &mut engine), want);
    drop(engine);
    assert!(answered(&links, servers).iter().all(|&(n, _)| n > 0));
}

/// One host alone is one rank, with no links: guessing experts there changes no tokens, through prompts, decoding and checks of the
/// model's own guesses.
pub fn both_guesses_on_one_rank_change_no_tokens<S: RoutedDrafting, K: Links<S::Backend>>(
    Over(subject, _): &Over<S, K>,
) {
    let want = conversation(subject, &mut plain(subject));
    let placement = placed(subject, |_| 0);
    let mut ours = None;
    let guessing = |store| {
        let far = all_of_the_next(experts(subject));
        let guesses = lookahead(subject, store, (&placement, 0), far);
        ours = Some(Arc::clone(&guesses));
        guesses
    };
    let none = BTreeMap::<u16, Arc<K::Link>>::new();
    let mut engine: Split<S, Arc<K::Link>, _> =
        split::<S, _, _, Copied>(subject.shared_drafting(), &placement, none, guessing);
    assert_eq!(conversation(subject, &mut engine), want);
    assert!(ours.unwrap().counts()[0] > 0);
}
