//! What every link keeps to when it ends, for tests of one: [`aborting_ends_both_ends`] and [`stopping_is_no_loss`].

use std::{
    sync::{
        Arc,
        mpsc::{self, Receiver, Sender},
    },
    thread,
    time::{Duration, Instant},
};

use rheon_core::{Error, Result};

use crate::{Requests, Serves};

/// How soon everything has to end. Whatever waits here does so without a deadline of its own.
const SOON: Duration = Duration::from_secs(10);

/// How long nothing more is sent before the end that asks has no room.
const QUIET: Duration = Duration::from_millis(20);

/// More requests than any link has under way.
const MANY: usize = 64;

/// The end that aborts.
#[derive(Clone, Copy, Debug)]
enum By {
    Asking,
    Serving,
}

/// What a link is doing as it is aborted.
#[derive(Clone, Copy, Debug)]
enum While {
    /// Nothing was asked. If the end that asks aborts, the other waits for a request.
    Idle,
    /// A request was taken, and its reply is waited for. If the end that asks aborts, the other waits for one more.
    Waiting,
    /// More was asked than there may be room for, and none of it was taken.
    Asking,
}

/// Runs `work` on a thread of its own, and gives where it says what came of it.
fn on_thread<T: Send + 'static>(work: impl FnOnce() -> T + Send + 'static) -> Receiver<T> {
    let (done, result) = mpsc::channel();
    thread::spawn(move || drop(done.send(work())));
    result
}

/// Waits until `lost` says why.
#[track_caller]
fn soon_lost(lost: impl Fn() -> Option<Error>, case: &str) -> Error {
    let until = Instant::now() + SOON;
    loop {
        if let Some(error) = lost() {
            assert!(error.is_lost(), "{case}: {error}");
            return error;
        }
        assert!(Instant::now() < until, "{case}: not lost");
        thread::sleep(Duration::from_millis(1));
    }
}

/// Aborts with `abort` twice: `lost` then has the first reason.
#[track_caller]
fn aborts(abort: impl Fn(&str), lost: impl Fn() -> Option<Error>, case: &str) {
    if let Some(error) = lost() {
        panic!("{case}: lost before: {error}");
    }
    abort("the first reason");
    abort("another");
    let why = lost().unwrap_or_else(|| panic!("{case}: not lost"));
    assert!(why.is_lost(), "{case}: {why}");
    assert!(
        why.to_string().contains("the first reason"),
        "{case}: {why}"
    );
}

/// Asks for as much as `requests` says, without a deadline, then waits for each. The first thing that fails.
fn asks_all(link: &impl Requests, requests: usize, sent: &Sender<()>) -> Result<()> {
    let mut tickets = Vec::new();
    let mut outcome = Ok(());
    for tag in 0..requests as u64 {
        match link.submit(tag, &[1; 16], 16, None) {
            Ok(ticket) => tickets.push(ticket),
            Err(error) => {
                outcome = Err(error);
                break;
            }
        }
        // Nobody listens after the first.
        let _ = sent.send(());
    }
    for ticket in tickets {
        outcome = outcome.and(link.wait(ticket, &mut [0; 16], None).map(drop));
    }
    outcome
}

/// An abort at either end ends both ends of a link that `link` makes, whatever they are doing, and each says that it is lost.
///
/// # Panics
///
/// If one goes on, waits on, or keeps another reason than the first.
pub fn aborting_ends_both_ends<A, S>(link: impl Fn() -> (A, S))
where
    A: Requests + 'static,
    S: Serves + 'static,
{
    for by in [By::Asking, By::Serving] {
        for doing in [While::Idle, While::Waiting, While::Asking] {
            aborted(link(), by, doing);
        }
    }
}

fn aborted<A, S>((asks, serves): (A, S), by: By, doing: While)
where
    A: Requests + 'static,
    S: Serves + 'static,
{
    let case = format!("aborted by {by:?} while {doing:?}");
    let asks = Arc::new(asks);
    let requests = match doing {
        While::Idle => 0,
        While::Waiting => 1,
        While::Asking => MANY,
    };

    // The end that asks, on a thread of its own, until it has asked for all or has no room for more.
    let (sent, sending) = mpsc::channel();
    let asking = {
        let asks = Arc::clone(&asks);
        on_thread(move || asks_all(&*asks, requests, &sent))
    };
    if requests > 0 {
        let first = sending.recv_timeout(SOON);
        first.unwrap_or_else(|_| panic!("{case}: nothing sent"));
        while sending.recv_timeout(QUIET).is_ok() {}
    }

    // The end that serves, on another: it aborts, or waits until it is ended. It is given back, so that no end goes before both have been
    // seen to end.
    let (ready, is_ready) = mpsc::channel();
    let serving = {
        let case = case.clone();
        on_thread(move || {
            let taken = matches!(doing, While::Waiting)
                .then(|| serves.next(None).unwrap().expect("the request"));
            ready.send(()).unwrap();
            match by {
                By::Serving => aborts(|why| serves.abort(why), || serves.lost(), &case),
                By::Asking => {
                    if matches!(doing, While::Asking) {
                        soon_lost(|| serves.lost(), &case);
                    }
                    let next = serves.next(None).map(drop);
                    let error = next.expect_err("a link that was aborted");
                    assert!(error.is_lost(), "{case}: {error}");
                    soon_lost(|| serves.lost(), &case);
                }
            }
            // What it still has can't be answered.
            if let Some(request) = taken {
                assert!(serves.reply(request, &[1; 16]).is_err(), "{case}");
            }
            let next = serves.next(None).map(drop);
            assert!(next.is_err_and(|error| error.is_lost()), "{case}");
            serves
        })
    };
    let ready = is_ready.recv_timeout(SOON);
    ready.unwrap_or_else(|_| panic!("{case}: the end that serves has no request"));
    if matches!(by, By::Asking) {
        aborts(|why| asks.abort(why), || asks.lost(), &case);
    }

    let ended = serving.recv_timeout(SOON);
    let serves = ended.unwrap_or_else(|_| panic!("{case}: the end that serves waits on"));
    let outcome = asking.recv_timeout(SOON);
    let outcome = outcome.unwrap_or_else(|_| panic!("{case}: the end that asks waits on"));
    match doing {
        While::Idle => outcome.unwrap(),
        While::Waiting | While::Asking => {
            let error = outcome.expect_err("a request on a link that was aborted");
            assert!(error.is_lost(), "{case}: {error}");
        }
    }
    soon_lost(|| asks.lost(), &case);
    let late = asks.submit(1, &[1], 1, None).map(drop);
    assert!(late.is_err_and(|error| error.is_lost()), "{case}");
    drop(serves);
}

/// A link that `link` makes isn't lost for having stopped: at neither end, before what was sent has its reply or after.
///
/// # Panics
///
/// If it is.
pub fn stopping_is_no_loss<A: Requests, S: Serves>(link: impl Fn() -> (A, S)) {
    let (asks, serves) = link();
    let soon = || Some(Instant::now() + SOON);
    let none_lost = |when| {
        for (end, lost) in [("asks", asks.lost()), ("serves", serves.lost())] {
            assert!(lost.is_none(), "the end that {end}, {when}: {lost:?}");
        }
    };
    let ticket = asks.submit(1, &[1; 16], 16, soon()).unwrap();
    none_lost("while it asks");
    asks.stop(soon()).unwrap();
    none_lost("once stopped");

    let request = serves.next(soon()).unwrap().unwrap();
    serves.reply(request, &[2; 16]).unwrap();
    let mut into = [0; 16];
    assert_eq!(asks.wait(ticket, &mut into, soon()).unwrap(), 16);
    assert_eq!(into, [2; 16]);
    assert!(serves.next(soon()).unwrap().is_none());
    none_lost("once served");
}
