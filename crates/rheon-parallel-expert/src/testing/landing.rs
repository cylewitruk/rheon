//! Replies that land where the device reads them give the single rank's tokens; with two peers, one's replies land and the
//! other's are copied, as one lands a combine.

use std::{
    collections::BTreeMap,
    sync::{Arc, atomic::Ordering},
    thread,
};

use rheon_core::{Backend as _, ExpertKey, Pins};
use rheon_layers::moe::MoeCombinePlaced;
use rheon_transport::{Lands, Requests as _, ServesInPlace};

use super::{
    Links, Over, Routed, Split, conversation,
    failing::{At, fails_at},
    placed, plain, split,
};
use crate::Landing;

/// Links whose replies land, and whose requests are read where they landed: what they count.
pub trait Landed<B: Pins>: Links<B, Link: Lands<B>, Served: ServesInPlace<B>> {
    /// How many replies landed on `link`.
    fn landed(link: &Self::Link) -> u64;

    /// How many requests `served` read where they landed.
    fn in_place(served: &Self::Served) -> u64;
}

/// Replies that land give the single rank's tokens, of one peer and of two, and of all experts on another; each link lands some,
/// and each peer reads some requests in place.
pub fn replies_that_land_give_the_single_ranks_tokens<S, K>(over: &Over<S, K>)
where
    S: Routed<Backend: Pins + MoeCombinePlaced>,
    K: Landed<S::Backend>,
{
    type Rule = fn(ExpertKey) -> u16;
    let Over(subject, links) = over;
    let want = conversation(subject, &mut plain(subject));
    let cases: [(u16, Rule); 3] = [
        (2, |key| key.expert % 2),
        // Two peers: one's replies land, the other's are copied, as one lands a combine.
        (3, |key| key.expert % 3),
        (2, |_| 1),
    ];
    for (ranks, rule) in cases {
        let placement = placed(subject, rule);
        let (asking, servers): (BTreeMap<u16, Arc<K::Link>>, Vec<_>) = (1..ranks)
            .map(|rank| {
                let (link, answering) = links.link();
                let (backend, catalog, store) =
                    (subject.backend(), subject.catalog(), subject.store());
                let server = thread::spawn(move || {
                    let queue = backend.new_queue().unwrap();
                    let on = (&backend, &queue);
                    crate::serve_in_place(&answering, on, &catalog, &store, (None, &())).unwrap();
                    K::in_place(&answering)
                });
                ((rank, Arc::new(link)), server)
            })
            .unzip();
        let kept = (asking.iter()).map(|(&rank, link)| (rank, Arc::clone(link)));
        let mut engine: Split<S, Arc<K::Link>, (), Landing> =
            split::<S, _, _, Landing>(subject.shared(), &placement, kept.collect(), |_| ());
        assert_eq!(conversation(subject, &mut engine), want, "{ranks} ranks");
        let policy = engine.passes().provider().copied_by_policy();
        let policy = policy.load(Ordering::Relaxed);
        // Each is marked before what it lets go on, so all are once the last step has ended.
        let kept = engine.passes().marks().answers().kept;
        drop(engine);
        let landed: u64 = asking.values().map(|link| K::landed(link)).sum();
        let marked = kept.iter().filter(|answer| answer.landed).count();
        assert_eq!(marked as u64, landed, "{ranks} ranks");
        for link in asking.values() {
            link.stop(None).unwrap();
        }
        let in_place: Vec<u64> = servers.into_iter().map(|s| s.join().unwrap()).collect();
        assert!(landed > 0, "{ranks} ranks");
        assert!(
            in_place.iter().all(|&n| n > 0),
            "{ranks} ranks: {in_place:?}"
        );
        assert_eq!(policy > 0, ranks > 2, "{ranks} ranks");
    }
}

/// A step that fails once a share whose rows land is under way, also as they are combined, keeps nothing and leaves nothing: the next give
/// the single rank's tokens.
pub fn a_step_that_fails_after_sending_leaves_no_reply_that_lands_behind<S, K>(over: &Over<S, K>)
where
    S: Routed<Backend: Pins + MoeCombinePlaced>,
    K: Landed<S::Backend>,
{
    let stages = [
        At::Sending,
        At::Here,
        At::Receiving,
        At::Combining,
        At::LandingTwice,
    ];
    fails_at::<S, K, Landing>(over, &stages);
}
