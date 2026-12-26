//! The owner of a start's networks, with a kind of network made outside rheon: a TCP stream between each two hosts that talk, which uses no
//! ports. What connects first, what a host does with one that hangs, who hears of a loss, and in which order they close.

use std::{
    assert_matches,
    io::{Read as _, Write as _},
    net::{Shutdown, TcpListener, TcpStream},
    sync::{
        Arc, Barrier, Mutex, OnceLock,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant},
};

use rheon::{
    Error, Result, TransportError,
    builder::network::{
        Closed, Connected, Connecting, Connects, ConnectsOn, Control, Either, FirstFailure,
        Limited, LinkError, Linked, Member, StartError, Talk, Wiring,
    },
    cluster::{
        Forms, Host, NetworkKind, NoPort, Paths, Wires, description,
        join::{Join, JoinError, Listen, Start},
    },
    transport::{
        Request as _, Requests as _, Serves as _,
        inproc::{self, Requester, Server},
        testing::{aborting_ends_both_ends, stopping_is_no_loss},
    },
};
use rheon_backend_cpu::Backend;
use rheon_testing::cause;
use serde_json::{Value, json};

/// How soon everything has to end.
const SOON: Duration = Duration::from_secs(20);

fn soon() -> Instant {
    Instant::now() + SOON
}

/// What happened to the networks of one host, in order.
type Log = Arc<Mutex<Vec<String>>>;

/// Hosts that talk over TCP. `NAME` tells one such kind from another.
#[derive(Clone, Default)]
struct Tcp<const SECOND: bool> {
    log: Log,
    /// Connecting the network of this name never returns.
    hangs_in: Option<&'static str>,
    /// It gives none of the links that it has.
    gives_none: bool,
}

impl<const SECOND: bool> NetworkKind for Tcp<SECOND> {
    const NAME: &'static str = if SECOND { "tcp-too" } else { "tcp" };
    const FORMS: Forms = Forms::Together;
    type Interface = NoPort;

    fn paths(wires: &Wires<'_>) -> rheon::cluster::Result<Paths> {
        Ok(Paths {
            limits: rheon::cluster::Limits::default(),
            between: wires.from_each(|from| wires.straight(from)),
        })
    }
}

/// What ends one of its networks.
#[derive(Clone, Default)]
struct Ends {
    name: String,
    log: Log,
    why: Arc<OnceLock<String>>,
    streams: Arc<Mutex<Vec<TcpStream>>>,
    /// Closing it never returns.
    stuck: Arc<AtomicBool>,
    /// Closing it returns once it is aborted.
    waits: Arc<AtomicBool>,
    /// Whatever is asked of it panics.
    panics: Arc<AtomicBool>,
    /// Somebody was told that it is lost.
    seen: Arc<AtomicBool>,
}

impl Ends {
    fn may_panic(&self) {
        assert!(!self.panics.load(Ordering::Acquire), "a kind that panics");
    }

    fn keep(&self, stream: TcpStream) {
        self.streams.lock().unwrap().push(stream);
    }
}

/// Writes down in `log` what became of the network `name`.
fn note(log: &Log, name: &str, became: &str) {
    log.lock().unwrap().push(format!("{name} {became}"));
}

impl Control for Ends {
    fn abort(&self, why: &str) {
        self.may_panic();
        if self.why.set(why.to_owned()).is_ok() {
            note(&self.log, &self.name, "aborted");
        }
        for stream in self.streams.lock().unwrap().iter() {
            drop(stream.shutdown(Shutdown::Both));
        }
    }

    fn lost(&self) -> Option<Error> {
        self.may_panic();
        let why = self.why.get()?.clone();
        self.seen.store(true, Ordering::Release);
        Some(Error::link_lost(std::io::Error::other(why)))
    }

    fn close(&self, _: Instant) -> Closed {
        self.may_panic();
        note(&self.log, &self.name, "closing");
        while self.stuck.load(Ordering::Acquire) {
            thread::park();
        }
        while self.waits.load(Ordering::Acquire) && self.why.get().is_none() {
            thread::sleep(Duration::from_millis(1));
        }
        note(&self.log, &self.name, "closed");
        self.lost().map_or(Closed::InOrder, Closed::Failed)
    }
}

impl<const SECOND: bool> Connects for Tcp<SECOND> {
    type Settings = ();
    type Control = Ends;

    fn control(&self, member: &Member) -> Ends {
        note(&self.log, &member.wiring().name, "begun");
        Ends {
            name: member.wiring().name.clone(),
            log: Arc::clone(&self.log),
            ..Ends::default()
        }
    }

    fn forward(&self, _: &Member, (): &(), _: &Ends) -> Result<()> {
        Ok(())
    }
}

impl<const SECOND: bool> ConnectsOn<Backend> for Tcp<SECOND> {
    type Link = End;

    fn connect(
        &self,
        member: &Member,
        (): &(),
        control: &Ends,
        _: &Arc<Backend>,
    ) -> Result<Vec<End>> {
        let name = &control.name;
        while self.hangs_in == Some(name) {
            thread::park();
        }
        let mut links = Vec::new();
        for partner in member.partners() {
            let stream = member.stream(partner.place, "talk")?;
            let ends = stream.try_clone().map_err(Error::link_lost)?;
            control.keep(ends);
            links.push((stream, control.clone()));
        }
        note(&self.log, name, "connected");
        if self.gives_none {
            links.clear();
        }
        Ok(links)
    }
}

type Kinds = (Tcp<false>, Tcp<true>);
/// An end of a link, and what ends its network.
type End = (TcpStream, Ends);

/// Networks between the two hosts, the desk asking: each `(name, kind)`.
fn wirings(networks: &[(&str, &str)]) -> Vec<Wiring> {
    let wiring = |(name, kind): &(&str, &str)| Wiring {
        name: (*name).to_owned(),
        kind: (*kind).to_owned(),
        hosts: vec!["desk".into(), "tower".into()],
        joints: Vec::new(),
        talks: vec![Talk { asks: 0, serves: 1 }],
        largest: None,
    };
    networks.iter().map(wiring).collect()
}

/// Networks of either kind.
const NETWORKS: [(&str, &str); 3] = [("one", "tcp"), ("two", "tcp-too"), ("three", "tcp")];

/// What comes of `work` on each of two hosts that have joined, the desk's first, which leads and says to the tower which networks there are.
fn on_both<T: Send + 'static>(
    networks: &[(&str, &str)],
    work: impl Fn(Start, &description::Host, Vec<Wiring>) -> T + Send + Sync + 'static,
) -> [T; 2] {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let at = listener.local_addr().unwrap().to_string();
    let [desk, tower] = ["desk", "tower"].map(|name| Host::local(name).description().unwrap());
    let work = Arc::new(work);
    // Either may give up once both have heard which networks there are.
    let ready = Arc::new(Barrier::new(2));
    let (tower_sends, of_tower) = mpsc::channel();
    let (works, both) = (Arc::clone(&work), Arc::clone(&ready));
    thread::spawn(move || {
        let start = Join::to(at)
            .start(&tower, &Value::Null, Some(soon()))
            .unwrap();
        let wirings = serde_json::from_value(start.hear("desk", soon()).unwrap()).unwrap();
        both.wait();
        drop(tower_sends.send(works(start, &tower, wirings)));
    });

    let start = Listen::on(listener)
        .gather(desk.clone(), ["tower"], soon())
        .unwrap()
        .start;
    let wirings = wirings(networks);
    start.tell("tower", json!(wirings)).unwrap();
    let (desk_sends, of_desk) = mpsc::channel();
    thread::spawn(move || {
        ready.wait();
        drop(desk_sends.send(work(start, &desk, wirings)));
    });

    [of_desk, of_tower].map(|answers| answers.recv_timeout(2 * SOON).expect("a host doesn't end"))
}

/// Both kinds, writing what they do in `log`.
fn kinds(log: &Log) -> Kinds {
    let first = Tcp {
        log: Arc::clone(log),
        hangs_in: None,
        gives_none: false,
    };
    let second = Tcp {
        log: Arc::clone(log),
        hangs_in: None,
        gives_none: false,
    };
    (first, second)
}

fn logged(log: &Log) -> Vec<String> {
    log.lock().unwrap().clone()
}

/// Whichever kind each is of, one after another, both ways; its links are told apart by their networks.
#[test]
fn networks_are_connected_and_closed_in_one_order() {
    let logs = on_both(&NETWORKS, |start, own, wirings| {
        let log = Log::default();
        let connecting = Connecting::of(start, kinds(&log), ((), ()));
        let connected = connecting.connect(own, wirings, &Arc::new(Backend::new()), soon());
        let Connected { networks, links } = connected.unwrap();
        for linked in &links {
            let (Either::First((mut stream, _)) | Either::Second((mut stream, _))) =
                match linked.link.link() {
                    Either::First((stream, ends)) => Either::First((stream, ends)),
                    Either::Second((stream, ends)) => Either::Second((stream, ends)),
                };
            stream.write_all(linked.network.as_bytes()).unwrap();
            let mut said = vec![0; linked.network.len()];
            stream.read_exact(&mut said).unwrap();
            assert_eq!(said, linked.network.as_bytes());
            assert_eq!(linked.asks, own.name == "desk");
            assert_ne!(linked.host, own.name);
        }
        drop(links);
        networks.finish(soon()).unwrap();
        logged(&log)
    });
    for log in logs {
        assert_eq!(
            log,
            [
                "one begun",
                "one connected",
                "two begun",
                "two connected",
                "three begun",
                "three connected",
                "one closing",
                "one closed",
                "two closing",
                "two closed",
                "three closing",
                "three closed"
            ]
        );
    }
}

/// The other host is let go of soon, and the one that hangs names what it can't let go of.
#[test]
fn a_network_that_never_connects_is_left_behind_by_name() {
    let began = Instant::now();
    let [desk, tower] = on_both(&NETWORKS, |start, own, wirings| {
        let log = Log::default();
        let mut kinds = kinds(&log);
        if own.name == "tower" {
            kinds.1.hangs_in = Some("two");
        }
        let connecting = Connecting::of(start, kinds, ((), ()));
        // The one that hangs is late first.
        let given = if own.name == "tower" { 1 } else { 10 };
        let until = Instant::now() + Duration::from_secs(given);
        let connected = connecting.connect(own, wirings, &Arc::new(Backend::new()), until);
        (connected.err().expect("one hangs"), logged(&log))
    });
    assert!(began.elapsed() < SOON);

    let (StartError { why, held }, log) = tower;
    assert_matches!(why, FirstFailure::Late(network) if network == "two");
    assert_eq!(held, ["two"]);
    assert!(log.contains(&"one aborted".to_owned()), "{log:?}");
    // It hears which network it was.
    let (StartError { why, held }, log) = desk;
    assert!(why.to_string().contains("network two"), "{why}");
    assert!(held.is_empty(), "{held:?}");
    assert!(log.contains(&"one closed".to_owned()), "{log:?}");
}

/// A network that is lost loses the start with its name and why, and a start that is lost ends every network.
#[test]
fn a_loss_goes_from_a_network_to_every_other() {
    let [desk, tower] = on_both(&NETWORKS, |start, own, wirings| {
        let log = Log::default();
        let connecting = Connecting::of(start, kinds(&log), ((), ()));
        let connected = connecting.connect(own, wirings, &Arc::new(Backend::new()), soon());
        let Connected {
            networks,
            mut links,
        } = connected.unwrap();
        if own.name == "tower" {
            let Either::Second((_, ends)) = links.remove(1).link.into_link() else {
                panic!("the second network is of the second kind");
            };
            ends.abort("the cable was pulled");
        }
        let lost = networks.start().lost_by(soon()).expect("it is lost");
        drop(links);
        let ended = networks.finish(soon()).unwrap_err();
        // The host that failed knows more of it than the other.
        if own.name == "tower" {
            assert_matches!(ended.why, FirstFailure::Network { network, .. } if network == "two");
        } else {
            assert_matches!(ended.why, FirstFailure::Start(_));
        }
        let held = ended.held;
        assert!(held.is_empty(), "{held:?}");
        (lost, logged(&log))
    });
    for (lost, log) in [desk, tower] {
        assert_matches!(lost, JoinError::Failed { host, why }
            if host == "tower" && why.contains("network two") && why.contains("the cable was pulled"));
        for network in ["one", "two", "three"] {
            assert!(log.contains(&format!("{network} aborted")), "{log:?}");
        }
    }
}

/// A close that never returns holds up neither this host for good nor the other, and is named.
#[test]
fn a_network_that_never_closes_is_left_behind_by_name() {
    let [desk, tower] = on_both(&NETWORKS, |start, own, wirings| {
        let connecting = Connecting::of(start, kinds(&Log::default()), ((), ()));
        let connected = connecting.connect(own, wirings, &Arc::new(Backend::new()), soon());
        let Connected { networks, links } = connected.unwrap();
        if own.name == "tower" {
            let Either::First((_, ends)) = links[0].link.link() else {
                panic!("the first network is of the first kind");
            };
            ends.stuck.store(true, Ordering::Release);
        }
        drop(links);
        networks.finish(Instant::now() + Duration::from_secs(1))
    });
    assert_eq!(tower.unwrap_err().held, ["one"]);
    // It closed its own, and hears that the start didn't end.
    let desk = desk.unwrap_err();
    assert!(desk.held.is_empty(), "{desk:?}");
}

/// What the leader says to connect, and this host can't.
#[test]
fn a_kind_that_a_host_doesnt_connect_is_named() {
    let ended = on_both(
        &[("one", "tcp"), ("odd", "smoke-signals")],
        |start, own, wirings| {
            let connecting = Connecting::of(start, kinds(&Log::default()), ((), ()));
            let connected = connecting.connect(own, wirings, &Arc::new(Backend::new()), soon());
            connected.err().expect("it can't be connected").to_string()
        },
    );
    assert!(
        ended.iter().any(|why| why.contains("smoke-signals")),
        "{ended:?}"
    );
}

/// What ends each network of this host.
fn ends(links: &[Linked<Either<End, End>>]) -> Vec<Ends> {
    let ends = links.iter().map(|linked| match linked.link.link() {
        Either::First((_, ends)) | Either::Second((_, ends)) => ends.clone(),
    });
    ends.collect()
}

/// The first network waits for its other hosts for good as it closes, and one that would close after it is lost.
#[test]
fn a_loss_elsewhere_interrupts_a_close() {
    let ended = on_both(&NETWORKS, |start, own, wirings| {
        let log = Log::default();
        let connecting = Connecting::of(start, kinds(&log), ((), ()));
        let connected = connecting.connect(own, wirings, &Arc::new(Backend::new()), soon());
        let Connected { networks, links } = connected.unwrap();
        let ends = ends(&links);
        ends[0].waits.store(true, Ordering::Release);
        drop(links);
        if own.name == "tower" {
            thread::spawn(move || {
                let until = soon();
                while !logged(&log).contains(&"one closing".to_owned()) {
                    assert!(Instant::now() < until, "it never closes");
                    thread::sleep(Duration::from_millis(1));
                }
                ends[2].abort("the cable was pulled");
            });
        }
        networks.finish(soon()).unwrap_err()
    });
    for StartError { why, held } in ended {
        assert!(why.to_string().contains("network three"), "{why}");
        assert!(held.is_empty(), "{held:?}");
    }
}

/// It is known that a network is lost before the close of another comes too late, though that is sooner than the reason is waited for.
#[test]
fn a_loss_that_is_known_comes_before_a_close_that_is_late() {
    let ended = on_both(&NETWORKS, |start, own, wirings| {
        let connecting = Connecting::of(start, kinds(&Log::default()), ((), ()));
        let connected = connecting.connect(own, wirings, &Arc::new(Backend::new()), soon());
        let Connected { networks, links } = connected.unwrap();
        let ends = ends(&links);
        ends[0].waits.store(true, Ordering::Release);
        drop(links);
        ends[2].abort("the cable was pulled");
        let until = soon();
        while !ends[2].seen.load(Ordering::Acquire) {
            assert!(Instant::now() < until, "nobody looks");
            thread::sleep(Duration::from_millis(1));
        }
        networks
            .finish(Instant::now() + Duration::from_millis(300))
            .unwrap_err()
    });
    for StartError { why, held } in ended {
        assert!(why.to_string().contains("network three"), "{why}");
        assert!(held.is_empty(), "{held:?}");
    }
}

/// A kind that panics is named, and keeps no other network from being aborted.
#[test]
fn a_kind_that_panics_holds_up_no_other_network() {
    let [desk, tower] = on_both(&NETWORKS, |start, own, wirings| {
        let log = Log::default();
        let connecting = Connecting::of(start, kinds(&log), ((), ()));
        let connected = connecting.connect(own, wirings, &Arc::new(Backend::new()), soon());
        let Connected { networks, links } = connected.unwrap();
        if own.name == "tower" {
            ends(&links)[0].panics.store(true, Ordering::Release);
        }
        assert!(networks.start().lost_by(soon()).is_some());
        drop(links);
        (networks.finish(soon()).unwrap_err(), logged(&log))
    });
    let (StartError { why, held }, log) = tower;
    assert_matches!(why, FirstFailure::Network { network, .. } if network == "one");
    assert_eq!(held, ["one"]);
    for network in ["two", "three"] {
        assert!(log.contains(&format!("{network} aborted")), "{log:?}");
    }
    let (StartError { held, .. }, _) = desk;
    assert!(held.is_empty(), "{held:?}");
}

/// A host that has closed its networks, and waits for the other to be done, can still give up.
#[test]
fn a_handle_ends_a_start_that_is_finishing() {
    let waits = Arc::new(Barrier::new(2));
    let [desk, tower] = on_both(&NETWORKS, move |start, own, wirings| {
        let connecting = Connecting::of(start, kinds(&Log::default()), ((), ()));
        let handle = connecting.handle();
        let connected = connecting.connect(own, wirings, &Arc::new(Backend::new()), soon());
        let Connected { networks, links } = connected.unwrap();
        drop(links);
        if own.name == "tower" {
            // It hears that the desk is done, and never says so itself.
            let done = networks.start().hear("desk", soon());
            assert_matches!(done, Err(JoinError::Done(_)));
            waits.wait();
            let lost = networks.start().lost_by(soon()).expect("the desk gives up");
            return lost.to_string();
        }
        let waits = Arc::clone(&waits);
        thread::spawn(move || {
            waits.wait();
            handle.abort("enough");
        });
        networks.finish(soon()).unwrap_err().to_string()
    });
    assert!(
        desk.contains("enough") && tower.contains("enough"),
        "{desk}; {tower}"
    );
}

/// A link that a kind leaves out is missed.
#[test]
fn a_kind_gives_a_link_for_each_host_that_this_one_talks_to() {
    let ended = on_both(&NETWORKS[..1], |start, own, wirings| {
        let mut kinds = kinds(&Log::default());
        kinds.0.gives_none = true;
        let connecting = Connecting::of(start, kinds, ((), ()));
        let connected = connecting.connect(own, wirings, &Arc::new(Backend::new()), soon());
        connected.err().expect("a link is missing").to_string()
    });
    for why in ended {
        assert!(why.contains("0 links for 1 hosts"), "{why}");
    }
}

/// A host that talks isn't one that only passes on what others say.
#[test]
fn a_host_that_talks_needs_a_device() {
    let ended = on_both(&NETWORKS[..1], |start, own, wirings| {
        let connecting = Connecting::of(start, kinds(&Log::default()), ((), ()));
        let connected = connecting.forward(own, wirings, soon());
        connected.err().expect("it talks").to_string()
    });
    for why in ended {
        assert!(why.contains("which needs a device"), "{why}");
    }
}

/// Nothing is begun once the time for it is over, or the start is lost.
#[test]
fn nothing_is_connected_that_is_late_or_not_wanted() {
    for late in [true, false] {
        let logs = on_both(&NETWORKS, move |start, own, wirings| {
            let log = Log::default();
            let connecting = Connecting::of(start, kinds(&log), ((), ()));
            let until = if late { Instant::now() } else { soon() };
            if !late {
                connecting.handle().abort("enough");
            }
            let connected = connecting.connect(own, wirings, &Arc::new(Backend::new()), until);
            let StartError { why, held } = connected.err().expect("it can't be connected");
            assert!(held.is_empty(), "{why}: {held:?}");
            logged(&log)
        });
        assert_eq!(logs, [Vec::<String>::new(), Vec::new()]);
    }
}

/// An end of a link as a network of either kind gives it.
type Given<L> = Limited<Either<L, L>>;

/// A link of the second kind, or of the first, which carries `largest` bytes a message at most.
fn given(second: bool, largest: u64) -> (Given<Requester>, Given<Server>) {
    fn of<L>(second: bool, link: L) -> Either<L, L> {
        if second {
            Either::Second(link)
        } else {
            Either::First(link)
        }
    }
    let (asks, serves) = inproc::link();
    (
        Limited::new(of(second, asks), "left", Some(largest)),
        Limited::new(of(second, serves), "left", Some(largest)),
    )
}

#[test]
fn a_link_of_either_kind_ends_as_its_own_does() {
    for second in [false, true] {
        aborting_ends_both_ends(|| given(second, 1 << 10));
        stopping_is_no_loss(|| given(second, 1 << 10));
    }
}

/// A request that is too large, or asks for a reply that is, isn't sent, and the link goes on. As large as the network carries is not too large.
#[test]
fn a_link_refuses_what_is_too_large_before_it_is_sent() {
    let (asks, serves) = given(false, 8);
    for (request, reply) in [(9, 0), (0, 9)] {
        let refused = asks.submit(1, &vec![1; request], reply, Some(soon()));
        let refused = refused.expect_err("it is too large");
        let expected = LinkError::TooLarge {
            network: "left".into(),
            bytes: 9,
            largest: 8,
        };
        assert_eq!(cause::<LinkError>(&refused), &expected);
        assert!(!refused.is_lost() && asks.lost().is_none());
    }

    let ticket = asks.submit(2, &[2; 8], 8, Some(soon())).unwrap();
    let request = serves.next(Some(soon())).unwrap().unwrap();
    assert_eq!((request.tag(), request.bytes()), (2, &[2; 8][..]));
    serves.reply(request, &[3; 8]).unwrap();
    let mut reply = [0; 8];
    assert_eq!(asks.wait(ticket, &mut reply, Some(soon())).unwrap(), 8);
    assert_eq!(reply, [3; 8]);
}

/// Whoever serves may answer more than it was asked for, or fail with a long reason: whoever asked hears of either within what the network
/// carries, and the link goes on.
#[test]
fn a_link_answers_within_what_its_network_carries() {
    let (asks, serves) = given(false, 60);
    let answered = |answer: &dyn Fn(_)| {
        let ticket = asks.submit(1, b"ask", 60, Some(soon())).unwrap();
        answer(serves.next(Some(soon())).unwrap().unwrap());
        let failed = asks.wait(ticket, &mut [0; 60], Some(soon())).unwrap_err();
        assert!(!failed.is_lost() && asks.lost().is_none(), "{failed}");
        let Error::Transport(TransportError::Rejected(why)) = failed else {
            panic!("{failed}");
        };
        why
    };

    let why = answered(&|request| serves.reply(request, &[3; 61]).unwrap());
    assert!(why.contains("61 bytes") && why.len() <= 60, "{why}");

    // Cut between two characters.
    let why = answered(&|request| serves.fail(request, &"é".repeat(40)).unwrap());
    assert_eq!(why, "é".repeat(30));
    let long = format!("e{}", "é".repeat(40));
    let why = answered(&|request| serves.fail(request, &long).unwrap());
    assert_eq!(why, format!("e{}", "é".repeat(29)));
}

/// What one kind of link sent or took is no other's.
#[test]
fn a_link_takes_only_its_own_kinds_requests() {
    let [(asks, serves), (other_asks, other_serves)] =
        [false, true].map(|second| given(second, 1 << 10));
    let send = || asks.submit(1, b"ask", 8, Some(soon())).unwrap();
    let take = || serves.next(Some(soon())).unwrap().unwrap();

    let ticket = send();
    let refused = other_asks.wait(ticket, &mut [0; 8], Some(soon()));
    assert_eq!(
        cause::<LinkError>(&refused.unwrap_err()),
        &LinkError::Another
    );
    let refused = other_serves.reply(take(), b"answer");
    assert_eq!(
        cause::<LinkError>(&refused.unwrap_err()),
        &LinkError::Another
    );

    drop(send());
    let refused = other_serves.fail(take(), "why");
    assert_eq!(
        cause::<LinkError>(&refused.unwrap_err()),
        &LinkError::Another
    );
}
