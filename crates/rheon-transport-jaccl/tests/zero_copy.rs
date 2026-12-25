//! Messages without copies on the small channel, over jaccl-rs's in-process transport, in the CPU backend's pinned memory.

#![cfg(all(unix, feature = "fake"))]

use std::{
    assert_matches,
    sync::{Arc, atomic::Ordering, mpsc},
    thread,
    time::{Duration, Instant},
};

use jaccl_rs::fake::FakeLink;
use rheon_backend_cpu::Backend;
use rheon_core::{Completion as _, Error, Landed, Pins as _, TransportError};
use rheon_transport::{
    Lands as _, Lengths, Request as _, Requests as _, Serves, ServesInPlace as _,
};
use rheon_transport_jaccl::{
    Landing, Link, ReplyHold, Slots, Zero, in_process_pair, in_process_zero_copy,
};

/// Slots of a frame both ways on the small channel, of two on the large one.
const SLOTS: Slots = Slots {
    large: 2,
    small: Some([1, 1]),
};

type Asking = Link<FakeLink, Zero<Backend, FakeLink>>;
type Placed = Landed<Backend, Arc<ReplyHold<FakeLink>>>;

fn until() -> Option<Instant> {
    Instant::now().checked_add(Duration::from_secs(10))
}

/// A request of `n`, 16 bytes.
fn request(n: u8) -> Vec<u8> {
    (0..16).map(|i| n.wrapping_add(i)).collect()
}

/// Its reply: its bytes twice.
fn reply(request: &[u8]) -> Vec<u8> {
    [request, request].concat()
}

const LENGTHS: Lengths = Lengths {
    request: 16,
    reply: 32,
    value: 4,
};

/// A request of `n` sent so that its reply lands, if it can.
fn land(asks: &Asking, n: u8) -> Option<(Landing<FakeLink, Backend>, Placed)> {
    let pack = |into: &mut [u8]| {
        into.copy_from_slice(&request(n));
        Ok(())
    };
    asks.submit_landing(u64::from(n), LENGTHS, pack, until())
        .unwrap()
}

/// The reply that `placed` holds, where its place says.
fn landed(placed: &Placed) -> Vec<u8> {
    let index = u32::from_ne_bytes(placed.place().to_bytes()[..4].try_into().unwrap()) as usize;
    // SAFETY: the hold keeps the reply there, and nothing writes it, while `placed` lives.
    let there = unsafe { Backend::part(placed.arena(), index * 4..index * 4 + 32, ()) }.unwrap();
    there.to_bytes()
}

/// Answers each request with `reply` until the end that asks stops, reading each where it landed; how many were.
fn serve(serves: Asking) -> thread::JoinHandle<u64> {
    thread::spawn(move || {
        while let Some(request) = serves.next(until()).unwrap() {
            // Those copied on the large channel didn't land.
            let rows = serves.in_place(&request, 0..16);
            if let Some(rows) = &rows {
                assert_eq!(rows.to_bytes(), request.bytes());
            }
            let answer = reply(request.bytes());
            serves.reply(request, &answer).unwrap();
            // The rows stay where they landed while the buffer lives, also once the request is answered.
            assert!(rows.is_none_or(|rows| rows.to_bytes() == answer[..16]));
        }
        serves.counts().unwrap().in_place.load(Ordering::Relaxed)
    })
}

/// A rank copying both channels can exchange small messages with a peer using direct placement.
#[test]
fn copied_and_placed_peers() {
    /// The memory strategy of one end.
    enum End {
        Copied(Link<FakeLink>),
        Placed(Asking),
    }

    for asking_copies in [true, false] {
        let pins = Arc::new(Backend::new());
        let ends = in_process_pair(move |backend, config, asks| {
            if asks == asking_copies {
                Link::connect_on(backend, config, SLOTS, asks).map(End::Copied)
            } else {
                Link::connect_zero_copy_on(backend, config, (SLOTS, asks), &pins).map(End::Placed)
            }
        })
        .unwrap();

        let bytes = request(7);
        match ends {
            (End::Copied(asks), End::Placed(serves)) => {
                let serving = serve(serves);
                let ticket = asks.submit(7, &bytes, LENGTHS.reply, until()).unwrap();

                let mut into = [0; 32];
                assert_eq!(
                    asks.wait(ticket, &mut into, until()).unwrap(),
                    LENGTHS.reply
                );
                assert_eq!(into.as_slice(), reply(&bytes));
                asks.stop(until()).unwrap();
                assert_eq!(serving.join().unwrap(), 1);
            }
            (End::Placed(asks), End::Copied(serves)) => {
                let (landing, placed) = land(&asks, 7).unwrap();
                let incoming = serves.next(until()).unwrap().unwrap();
                assert_eq!(incoming.bytes(), bytes);
                serves.reply(incoming, &reply(&bytes)).unwrap();

                asks.wait_landed(landing, until(), || (), |error| error)
                    .unwrap();
                assert_eq!(landed(&placed), reply(&bytes));
                drop(placed);

                let closing = thread::spawn(move || serves.close(until()));
                asks.close(until()).unwrap();
                closing.join().unwrap().unwrap();
            }
            _ => panic!("expected one copied and one placed end"),
        }
    }
}

#[test]
fn replies_land_where_a_place_says_and_requests_are_read_where_they_landed() {
    let pins = Arc::new(Backend::new());
    let (asks, serves) =
        in_process_zero_copy(SLOTS, [Arc::clone(&pins), Arc::clone(&pins)]).unwrap();
    let serving = serve(serves);
    let mut kept = Vec::new();
    for n in [3, 40, 77] {
        let (landing, placed) = land(&asks, n).unwrap();
        // It is told of before what reads it goes on.
        let mut told = false;
        asks.wait_landed(
            landing,
            until(),
            || {
                told = placed.done().poll().is_none();
            },
            |error| error,
        )
        .unwrap();
        assert!(told, "{n}");
        assert_eq!(landed(&placed), reply(&request(n)), "{n}");
        kept.push(placed);
    }
    assert_eq!(asks.counts().unwrap().landed.load(Ordering::Relaxed), 3);
    drop(kept);
    asks.stop(None).unwrap();
    assert_eq!(serving.join().unwrap(), 3);
}

#[test]
fn a_request_without_a_free_part_or_a_fit_is_left_to_copy() {
    let pins = Arc::new(Backend::new());
    let (asks, serves) =
        in_process_zero_copy(SLOTS, [Arc::clone(&pins), Arc::clone(&pins)]).unwrap();
    let large = Lengths {
        reply: 8192,
        ..LENGTHS
    };
    // A reply that takes more than a slot doesn't land.
    assert!(!asks.fits(large));
    // Four parts of registered memory: a fifth request waits for one, so it copies.
    let landings: Vec<_> = (0..4).map(|n| land(&asks, n).unwrap()).collect();
    assert!(land(&asks, 4).is_none());
    assert_eq!(asks.counts().unwrap().no_part.load(Ordering::Relaxed), 1);
    let serving = serve(serves);
    for (landing, _) in landings {
        asks.wait_landed(landing, until(), || (), |error| error)
            .unwrap();
    }
    // The parts are free again once their replies are in.
    let (landing, _placed) = land(&asks, 5).unwrap();
    asks.wait_landed(landing, until(), || (), |error| error)
        .unwrap();
    asks.stop(None).unwrap();
    serving.join().unwrap();
}

#[test]
fn replies_held_take_every_credit_until_one_is_let_go() {
    let pins = Arc::new(Backend::new());
    let (asks, serves) =
        in_process_zero_copy(SLOTS, [Arc::clone(&pins), Arc::clone(&pins)]).unwrap();
    let serving = serve(serves);
    // Thirty replies held: the arena has no room for another, so it copies.
    let mut held = Vec::new();
    for n in 0..30 {
        let (landing, placed) = land(&asks, n).unwrap();
        asks.wait_landed(landing, until(), || (), |error| error)
            .unwrap();
        held.push(placed);
    }
    assert!(land(&asks, 30).is_none());
    assert_eq!(asks.counts().unwrap().no_credit.load(Ordering::Relaxed), 1);
    // It goes copied instead.
    let ticket = asks.submit(30, &request(30), 32, until()).unwrap();
    let mut copied = [0; 32];
    assert_eq!(asks.wait(ticket, &mut copied, until()).unwrap(), 32);
    assert_eq!(copied[..], reply(&request(30)));
    // One let go: the next lands.
    drop(held.pop());
    let (landing, placed) = land(&asks, 31).unwrap();
    asks.wait_landed(landing, until(), || (), |error| error)
        .unwrap();
    assert_eq!(landed(&placed), reply(&request(31)));
    assert!(
        held.iter()
            .zip(0..)
            .all(|(placed, n)| landed(placed) == reply(&request(n)))
    );
    drop((held, placed));
    asks.stop(None).unwrap();
    serving.join().unwrap();
}

#[test]
fn a_reply_that_fails_fails_its_landing_with_its_reason() {
    let pins = Arc::new(Backend::new());
    let (asks, serves) =
        in_process_zero_copy(SLOTS, [Arc::clone(&pins), Arc::clone(&pins)]).unwrap();
    let serving = thread::spawn(move || {
        let request = serves.next(until()).unwrap().unwrap();
        serves.fail(request, "no such expert").unwrap();
        serves
    });
    let (landing, placed) = land(&asks, 9).unwrap();
    // It isn't told of a reply that landed, and both get what it makes of the failure.
    let told = || panic!("told of a reply that failed");
    let named = |error| Error::Rank {
        rank: 3,
        operation: "land",
        source: Box::new(error),
    };
    let failed = asks.wait_landed(landing, until(), told, named).unwrap_err();
    let completion = placed.done().wait_host().unwrap_err();
    for error in [failed, completion] {
        assert!(error.fault().is_none());
        assert!(error.to_string().contains("rank 3: land"), "{error}");
        assert_matches!(error.primary(), Error::Transport(TransportError::Rejected(why)) if why == "no such expert");
    }
    drop(placed);

    let answering = serve(serving.join().unwrap());
    let (next, placed) = land(&asks, 10).unwrap();
    asks.wait_landed(next, until(), || (), |error| error)
        .unwrap();
    assert_eq!(landed(&placed), reply(&request(10)));
    drop(placed);
    asks.stop(None).unwrap();
    answering.join().unwrap();
}

#[test]
fn a_landing_nobody_claims_stops_the_link_and_its_waits() {
    let pins = Arc::new(Backend::new());
    let (asks, _serves) =
        in_process_zero_copy(SLOTS, [Arc::clone(&pins), Arc::clone(&pins)]).unwrap();
    let asks = Arc::new(asks);
    // A copied request on the large channel, waited for without a deadline.
    let ticket = asks.submit(1, &[0; 8000], 8, None).unwrap();
    let waiting = {
        let asks = Arc::clone(&asks);
        thread::spawn(move || asks.wait(ticket, &mut [0; 8], None))
    };
    let (landing, placed) = land(&asks, 1).unwrap();
    // Its reply would hold a slot nobody gives back: the link can't be trusted any more, and its reader is told so.
    drop(landing);
    let read = placed.done().wait_host();
    assert!(
        read.as_ref().is_err_and(rheon_core::Error::is_lost),
        "{read:?}"
    );
    drop(placed);
    let waited = waiting.join().unwrap();
    assert!(
        waited.as_ref().is_err_and(rheon_core::Error::is_lost),
        "{waited:?}"
    );
    let pack = |into: &mut [u8]| {
        into.fill(0);
        Ok(())
    };
    assert!(asks.submit_landing(2, LENGTHS, pack, until()).is_err());
    assert!(asks.submit(2, &[0; 8], 8, until()).is_err());
}

/// An abort at either end ends the wait for a reply that is to land, and what reads where it would have.
#[test]
fn an_abort_ends_a_reply_that_is_to_land() {
    for asking_aborts in [true, false] {
        let pins = [(); 2].map(|()| Arc::new(Backend::new()));
        let (asks, serves) = in_process_zero_copy(SLOTS, pins).unwrap();
        let (landing, placed) = land(&asks, 1).unwrap();
        let asks = Arc::new(asks);
        let waiting = {
            let (asks, (done, waited)) = (Arc::clone(&asks), mpsc::channel());
            thread::spawn(move || {
                let landed = || panic!("nothing came");
                done.send(asks.wait_landed(landing, None, landed, |error| error))
            });
            waited
        };

        let request = serves.next(until()).unwrap().unwrap();
        if asking_aborts {
            asks.abort("out of paper");
        } else {
            Serves::abort(&serves, "out of paper");
        }
        let waited = waiting.recv_timeout(Duration::from_secs(10));
        let error = waited.expect("a wait that ends").unwrap_err();
        assert!(error.is_lost(), "{error}");
        assert!(fails_soon(&placed).is_lost());
        assert!(asks.lost().is_some());
        drop((request, serves));
    }
}

/// Why what reads `placed`'s reply fails, which it has to do soon.
fn fails_soon(placed: &Placed) -> Error {
    let (done, read) = mpsc::channel();
    let landed = placed.done().clone();
    thread::spawn(move || done.send(landed.wait_host()));
    let read = read.recv_timeout(Duration::from_secs(10));
    read.expect("a reader that ends").unwrap_err()
}

/// Whoever waits for a reply that is to land, and what reads it, hear why it doesn't: here, that the peer closed first.
#[test]
fn a_reply_that_never_lands_says_why() {
    let pins = [(); 2].map(|()| Arc::new(Backend::new()));
    let (asks, serves) = in_process_zero_copy(SLOTS, pins).unwrap();
    let (landing, placed) = land(&asks, 1).unwrap();
    let closing = thread::spawn(move || serves.close(until()));

    let landed = || panic!("nothing came");
    let waited = asks.wait_landed(landing, until(), landed, |error| error);
    for error in [waited.unwrap_err(), fails_soon(&placed)] {
        assert!(error.is_lost(), "{error}");
        assert!(error.to_string().contains("closed"), "{error}");
    }
    drop(asks);
    drop(closing.join().unwrap());
}

#[test]
fn a_reply_held_past_the_links_end_is_let_go_after() {
    let pins = Arc::new(Backend::new());
    let (asks, serves) =
        in_process_zero_copy(SLOTS, [Arc::clone(&pins), Arc::clone(&pins)]).unwrap();
    let serving = thread::spawn(move || {
        while let Some(request) = serves.next(until()).unwrap() {
            let answer = reply(request.bytes());
            serves.reply(request, &answer).unwrap();
        }
        serves.close(until()).unwrap();
    });
    let (landing, placed) = land(&asks, 5).unwrap();
    asks.wait_landed(landing, until(), || (), |error| error)
        .unwrap();
    asks.stop(None).unwrap();
    serving.join().unwrap();
    asks.close(until()).unwrap();
    drop(placed);
}

#[test]
fn a_landing_whose_peer_goes_is_lost_and_tells_its_reader_so() {
    let pins = Arc::new(Backend::new());
    let (asks, serves) =
        in_process_zero_copy(SLOTS, [Arc::clone(&pins), Arc::clone(&pins)]).unwrap();
    let (landing, placed) = land(&asks, 4).unwrap();
    drop(serves);
    // Waits without a deadline, so that only the peer's going can end them; a watchdog bounds the test.
    let (done, results) = mpsc::channel();
    thread::spawn(move || {
        done.send(asks.wait_landed(landing, None, || (), |error| error))
            .unwrap();
        done.send(placed.done().wait_host()).unwrap();
        done.send(asks.submit(5, &[0; 8], 8, None).map(drop))
            .unwrap();
    });
    for what in ["the landing", "its reader", "a later request"] {
        let got = results
            .recv_timeout(Duration::from_secs(10))
            .expect("a wait that didn't end");
        assert!(
            got.as_ref().is_err_and(rheon_core::Error::is_lost),
            "{what}: {got:?}"
        );
    }
}
