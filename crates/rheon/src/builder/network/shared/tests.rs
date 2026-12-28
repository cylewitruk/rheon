//! Over links in one process, and one that has room for a single request.

use std::{
    assert_matches,
    sync::{Condvar, Mutex},
};

use rheon_backend_cpu::Backend as Cpu;
use rheon_testing::cause;
use rheon_transport::inproc::{self, Incoming, Requester, Server};

use super::*;

const SOON: Duration = Duration::from_secs(20);

fn soon() -> Instant {
    Instant::now() + SOON
}

/// `asks` for the reply to `bytes`, tagged `tag`.
fn ask(asks: &impl Requests, tag: u64, bytes: &[u8]) -> Result<Vec<u8>> {
    let ticket = asks.submit(tag, bytes, 16, Some(soon()))?;
    let mut reply = [0; 16];
    let len = asks.wait(ticket, &mut reply, Some(soon()))?;
    Ok(reply[..len].to_vec())
}

/// Answers each request with `name`, its tag and its bytes, and gives how many there were.
fn answer(mine: &impl Serves, name: &str) -> Result<usize> {
    let mut answered = 0;
    while let Some(request) = mine.next(Some(soon()))? {
        let bytes = String::from_utf8_lossy(request.bytes()).into_owned();
        let reply = format!("{name}{}{bytes}", request.tag());
        mine.reply(request, reply.as_bytes())?;
        answered += 1;
    }
    Ok(answered)
}

/// What `asks` gives, which has the ends of `users` that share a link, whose other end has a service for each that is called `a`, `b` and so on;
/// what taking requests came to, and each service's.
fn between<T>(
    users: usize,
    asks: impl FnOnce(Vec<Among<Requester>>) -> T,
) -> (T, Result<()>, Vec<Result<usize>>) {
    let (requester, server) = inproc::link();
    let mut shares = Shares::over::<Cpu>(server);
    let names = ["a", "b", "c"];
    let services: Vec<_> = (names.iter().take(users))
        .map(|name| (shares.service(name), *name))
        .collect();
    thread::scope(|scope| {
        let services: Vec<_> = (services.into_iter())
            .map(|(mine, name)| scope.spawn(move || answer(&mine, name)))
            .collect();
        let taking = scope.spawn(move || {
            let taken = shares.take();
            shares.close(SOON).and(taken)
        });
        let gave = asks(Among::each(requester, users).unwrap());
        let answered = services.into_iter().map(|service| service.join().unwrap());
        (gave, taking.join().unwrap(), answered.collect())
    })
}

/// Each service gets what is for it, tagged as it was asked. The link stops once everyone has, whoever stops twice.
#[test]
fn each_is_answered_by_its_own_service() {
    let asked = |users: Vec<Among<_>>| {
        let [a, b, c] = <[_; 3]>::try_from(users).ok().unwrap();
        assert_eq!(ask(&b, 7, b"!").unwrap(), b"b7!");
        assert_eq!(ask(&a, OWN, b"").unwrap(), format!("a{OWN}").as_bytes());
        assert_eq!(ask(&c, 0, b"?").unwrap(), b"c0?");

        for _ in 0..3 {
            a.stop(Some(soon())).unwrap();
        }
        let stopped = ask(&a, 1, b"").unwrap_err();
        assert_matches!(stopped, Error::Transport(TransportError::Stopped));
        // The others go on.
        assert_eq!(ask(&b, 1, b"").unwrap(), b"b1");
        b.stop(Some(soon())).unwrap();
        assert_eq!(ask(&c, 1, b"").unwrap(), b"c1");
        c.stop(Some(soon())).unwrap();
    };
    let ((), taken, answered) = between(3, asked);
    taken.unwrap();
    let answered: Vec<_> = answered.into_iter().map(Result::unwrap).collect();
    assert_eq!(answered, [1, 2, 2]);
}

/// Before it is sent: it would be somebody else's.
#[test]
fn a_tag_that_needs_more_than_its_bits_is_refused() {
    let ((), taken, _) = between(2, |users| {
        let refused = ask(&users[0], OWN + 1, b"").unwrap_err();
        assert_eq!(cause::<LinkError>(&refused), &LinkError::Tag(OWN + 1));
        assert_eq!(ask(&users[1], 0, b"").unwrap(), b"b0");
        for user in &users {
            user.stop(None).unwrap();
        }
    });
    taken.unwrap();
}

/// The first of those that share a link has the tags of one that has it alone, and what is for nobody fails without anybody else's.
#[test]
fn a_request_for_nobody_fails_alone() {
    let (alone, server) = inproc::link();
    let mut shares = Shares::over::<Cpu>(server);
    let (first, second) = (shares.service("first"), shares.service("second"));
    thread::scope(|scope| {
        let serving = scope.spawn(move || answer(&first, "first"));
        scope.spawn(move || {
            shares.take().unwrap();
            shares.close(SOON).unwrap();
        });
        assert_eq!(ask(&alone, 3, b"").unwrap(), b"first3");
        // One that has gone, and one that never was.
        drop(second);
        for number in [1, 2, u16::MAX] {
            let failed = ask(&alone, numbered(number, 3).unwrap(), b"").unwrap_err();
            let why = LinkError::Nobody(number).to_string();
            assert!(failed.to_string().contains(&why), "{failed}");
        }
        assert_eq!(ask(&alone, 4, b"").unwrap(), b"first4");
        alone.stop(None).unwrap();
        assert_eq!(serving.join().unwrap().unwrap(), 2);
    });
}

/// Whoever ends the link, every service hears it, also one that waits for its next request, and one that has some.
#[test]
fn a_link_that_is_lost_is_lost_for_all() {
    for ends in ["one that asks", "a service", "a panic"] {
        let (requester, server) = inproc::link();
        let users = Among::each(requester, 2).unwrap();
        let mut shares = Shares::over::<Cpu>(server);
        let (one, other) = (shares.service("one"), shares.service("other"));
        let waiting = [0, 1].map(|tag| users[0].submit(tag, b"", 16, None).unwrap());
        thread::scope(|scope| {
            let taking = scope.spawn(move || {
                let taken = shares.take();
                drop(shares.close(SOON));
                taken
            });
            let idle = scope.spawn(move || other.next(None).map(|_| ()));
            // Of two requests it has taken one.
            let held = one.next(None).unwrap();
            match ends {
                "one that asks" => users[1].abort("enough"),
                "a service" => one.abort("enough"),
                _ => {
                    let panicked = scope.spawn(move || {
                        let _one = one;
                        panic!("as it was told to");
                    });
                    panicked.join().unwrap_err();
                    let lost = users[0].lost().unwrap().to_string();
                    assert!(lost.contains("one: it panicked"), "{lost}");
                    drop(held);
                    assert!(taking.join().unwrap().is_err());
                    assert!(idle.join().unwrap().unwrap_err().is_lost());
                    return;
                }
            }
            assert!(one.next(None).unwrap_err().is_lost());
            // Closing waits for every end.
            drop((one, held));
            assert!(idle.join().unwrap().unwrap_err().is_lost());
            assert!(taking.join().unwrap().unwrap_err().is_lost());
            let lost = users[0].lost().unwrap().to_string();
            assert!(lost.contains("enough"), "{lost}");
            assert_eq!(ends == "a service", lost.contains("one: "), "{lost}");
        });
        for ticket in waiting {
            assert!(users[0].wait(ticket, &mut [0; 16], Some(soon())).is_err());
        }
    }
}

/// Its thread goes on, whatever it left.
#[test]
fn services_that_nobody_takes_requests_for_end() {
    let (_requester, server) = inproc::link();
    let mut shares = Shares::over::<Cpu>(server);
    let mine = shares.service("one");
    let late = mine.next(Some(Instant::now())).map(|_| ()).unwrap_err();
    assert_matches!(late, Error::Transport(TransportError::Deadline(_)));
    thread::scope(|scope| {
        let waits = scope.spawn(move || mine.next(None).map(|_| ()));
        shares.close(SOON).unwrap();
        assert!(waits.join().unwrap().is_err());
    });
}

/// A link that is stopped and closed as often as it says.
#[derive(Debug, Default)]
struct Counted(Arc<Mutex<Vec<&'static str>>>);

impl Counted {
    fn note(&self, did: &'static str) {
        self.0.lock().unwrap().push(did);
    }
}

impl Requests for Counted {
    type Ticket = ();

    fn submit(&self, _: u64, _: &[u8], _: usize, _: Option<Instant>) -> Result<()> {
        Ok(())
    }

    fn wait(&self, (): (), _: &mut [u8], _: Option<Instant>) -> Result<usize> {
        Ok(0)
    }

    fn stop(&self, _: Option<Instant>) -> Result<()> {
        self.note("stop");
        Ok(())
    }

    fn abort(&self, _: &str) {
        self.note("abort");
    }

    fn lost(&self) -> Option<Error> {
        None
    }
}

impl Requesting<Cpu> for Counted {
    type Exchange = Copied;
    type Counts = ();

    fn counts(&self) -> Option<Arc<()>> {
        None
    }

    fn close(self, _: Option<Instant>) -> Result<()> {
        self.note("close");
        Ok(())
    }
}

/// By the last, also if another went without a word. One that nobody stopped is only closed, as one that isn't shared.
#[test]
fn a_shared_link_is_stopped_and_closed_once() {
    let users = || {
        let link = Counted::default();
        let did = Arc::clone(&link.0);
        let users = Among::each(link, 2).unwrap();
        (<[_; 2]>::try_from(users).unwrap_or_else(|_| panic!()), did)
    };
    let close = |user| Requesting::<Cpu>::close(user, None).unwrap();

    let ([one, other], did) = users();
    one.stop(None).unwrap();
    close(one);
    assert!(did.lock().unwrap().is_empty());
    other.stop(None).unwrap();
    close(other);
    assert_eq!(*did.lock().unwrap(), ["stop", "close"]);

    // However often the last says so, and whoever says it at the same time.
    let ([one, other], did) = users();
    thread::scope(|scope| {
        for user in [&one, &other, &one, &other] {
            scope.spawn(|| user.stop(None).unwrap());
        }
    });
    other.stop(None).unwrap();
    assert_eq!(*did.lock().unwrap(), ["stop"]);

    let ([one, other], did) = users();
    one.stop(None).unwrap();
    drop(other);
    close(one);
    assert_eq!(*did.lock().unwrap(), ["stop", "close"]);

    let ([one, other], did) = users();
    close(one);
    close(other);
    assert_eq!(*did.lock().unwrap(), ["close"]);
}

/// The end that asks of a link with room for one request: the next waits until the last one's reply is claimed.
struct OneAtATime {
    link: Requester,
    free: Mutex<bool>,
    freed: Condvar,
}

impl OneAtATime {
    fn takes_room(&self) {
        let free = self.free.lock().unwrap();
        let waited = self.freed.wait_timeout_while(free, SOON, |free| !*free);
        let (mut free, late) = waited.unwrap();
        assert!(!late.timed_out(), "no room comes back");
        *free = false;
    }

    fn gives_room(&self) {
        *self.free.lock().unwrap() = true;
        self.freed.notify_all();
    }
}

impl Requests for OneAtATime {
    type Ticket = inproc::Ticket;

    fn submit(
        &self,
        tag: u64,
        request: &[u8],
        reply: usize,
        until: Option<Instant>,
    ) -> Result<inproc::Ticket> {
        self.takes_room();
        self.link.submit(tag, request, reply, until)
    }

    fn wait(
        &self,
        ticket: inproc::Ticket,
        into: &mut [u8],
        until: Option<Instant>,
    ) -> Result<usize> {
        let waited = self.link.wait(ticket, into, until);
        self.gives_room();
        waited
    }

    fn stop(&self, until: Option<Instant>) -> Result<()> {
        self.link.stop(until)
    }

    fn abort(&self, why: &str) {
        self.link.abort(why);
    }

    fn lost(&self) -> Option<Error> {
        self.link.lost()
    }
}

/// As the experts of a layer are: each target's request is sent after another's, and its reply claimed by a thread of its own.
#[test]
fn a_link_with_room_for_one_request_is_enough() {
    let (link, server) = inproc::link();
    let link = OneAtATime {
        link,
        free: Mutex::new(true),
        freed: Condvar::new(),
    };
    let users: Vec<_> = Among::each(link, 3)
        .unwrap()
        .into_iter()
        .map(Arc::new)
        .collect();
    let mut shares = Shares::over::<Cpu>(server);
    let services = ["a", "b", "c"].map(|name| (shares.service(name), name));
    thread::scope(|scope| {
        for (mine, name) in services {
            scope.spawn(move || assert_eq!(answer(&mine, name).unwrap(), 50));
        }
        scope.spawn(move || {
            shares.take().unwrap();
            shares.close(SOON).unwrap();
        });

        let claims: Vec<_> = (users.iter())
            .map(|user| {
                let (tickets, claimed) = mpsc::channel::<inproc::Ticket>();
                let user = Arc::clone(user);
                scope.spawn(move || {
                    for ticket in claimed {
                        user.wait(ticket, &mut [0; 16], Some(soon())).unwrap();
                    }
                    user.stop(None).unwrap();
                });
                tickets
            })
            .collect();
        for step in 0..50 {
            for (user, claims) in users.iter().zip(&claims) {
                claims
                    .send(user.submit(step, b"", 16, None).unwrap())
                    .unwrap();
            }
        }
    });
}

/// A step that is given up after its first request, as its second is refused, leaves that under way; the next step's first waits for its reply, which
/// is claimed whatever the step does.
#[test]
fn what_a_step_left_under_way_keeps_nobody_waiting() {
    let (link, server) = inproc::link();
    let link = OneAtATime {
        link,
        free: Mutex::new(true),
        freed: Condvar::new(),
    };
    let users = Among::each(link, 2).unwrap();
    let mut shares = Shares::over::<Cpu>(server);
    let (slow, quick) = (shares.service("slow"), shares.service("quick"));
    thread::scope(|scope| {
        scope.spawn(move || {
            shares.take().unwrap();
            shares.close(SOON).unwrap();
        });
        scope.spawn(move || answer(&quick, "quick").unwrap());

        let left = users[0].submit(1, b"", 16, None).unwrap();
        users[1].submit(OWN + 1, b"", 16, None).unwrap_err();
        let held = slow.next(Some(soon())).unwrap().unwrap();
        let next = scope.spawn(|| {
            let first = ask(&users[0], 2, b"");
            first.and_then(|first| Ok((first, ask(&users[1], 2, b"")?)))
        });
        // It has no room until the one that was left is answered and claimed.
        assert!(
            slow.next(Some(Instant::now() + Duration::from_millis(50)))
                .is_err()
        );
        slow.reply(held, b"late").unwrap();
        users[0].wait(left, &mut [0; 16], Some(soon())).unwrap();

        let request = slow.next(Some(soon())).unwrap().unwrap();
        assert_eq!(request.tag(), 2);
        slow.reply(request, b"slow2").unwrap();
        let (first, second) = next.join().unwrap().unwrap();
        assert_eq!((&*first, &*second), (&b"slow2"[..], &b"quick2"[..]));
        for user in &users {
            user.stop(None).unwrap();
        }
        drop(slow);
    });
}

/// A slow service has all the requests there are, and another is answered meanwhile. Replies come in any order.
#[test]
fn a_slow_service_holds_up_nobody() {
    let (requester, server) = inproc::link();
    let users = Among::each(requester, 2).unwrap();
    let mut shares = Shares::over::<Cpu>(server);
    let (slow, quick) = (shares.service("slow"), shares.service("quick"));
    thread::scope(|scope| {
        scope.spawn(move || {
            shares.take().unwrap();
            shares.close(SOON).unwrap();
        });
        scope.spawn(move || answer(&quick, "quick").unwrap());

        let tickets = [1, 2, 3].map(|tag| users[0].submit(tag, b"", 16, None).unwrap());
        let held = [(); 3].map(|()| slow.next(Some(soon())).unwrap().unwrap());
        assert_eq!(ask(&users[1], 9, b"").unwrap(), b"quick9");

        for request in held.into_iter().rev() {
            let reply = [u8::try_from(request.tag()).unwrap()];
            slow.reply(request, &reply).unwrap();
        }
        for (tag, ticket) in (1..).zip(tickets) {
            let mut reply = [0];
            users[0].wait(ticket, &mut reply, Some(soon())).unwrap();
            assert_eq!(reply, [tag]);
        }
        for user in &users {
            user.stop(None).unwrap();
        }
        assert!(slow.next(None).unwrap().is_none());
        // Closing waits for every end.
        drop(slow);
    });
}

/// Numbers are 16 bits.
#[test]
fn a_link_has_so_many_numbers() {
    assert_eq!(
        Among::each(Counted::default(), 1 << 16).unwrap().len(),
        1 << 16
    );
    let refused = Among::each(Counted::default(), (1 << 16) + 1).unwrap_err();
    assert_matches!(cause(&refused), LinkError::Users(65_537));
}

/// What the threads of a link need of what they share.
#[test]
fn ends_go_to_other_threads() {
    fn goes<T: Send>() {}
    goes::<Mine<Server>>();
    goes::<Own<Incoming>>();
}
