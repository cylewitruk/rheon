//! Hosts on threads that join a leader over loopback: who is waited for, in every order; what they tell each other; how two meet; and every
//! way in which one fails, after which the others end soon, saying why.

use std::{
    assert_matches,
    collections::BTreeMap,
    io::{Read as _, Write as _},
    net::{IpAddr, TcpListener, TcpStream},
    sync::{
        Arc,
        mpsc::{self, TryRecvError},
    },
    thread,
    time::{Duration, Instant},
};

use rheon_cluster::{
    Host, Local, Switch, description,
    join::{Join, JoinError, Leading, Listen, Patience, Result, Start, Stopping},
    testing::Wire,
};
use serde_json::{Value, json};

/// How soon everything has to end.
const SOON: Duration = Duration::from_secs(10);

/// Quicker than hosts are otherwise, so that one that says nothing is found soon.
const PATIENCE: Patience = Patience {
    every: Duration::from_millis(50),
    silent: Duration::from_secs(2),
};

fn soon() -> Instant {
    Instant::now() + SOON
}

/// Where a leader listens: a port that the system gives, and its address.
fn door() -> (TcpListener, String) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let at = listener.local_addr().unwrap().to_string();
    (listener, at)
}

/// The host `name`, with a port to each of `leads`.
fn host(name: &str, leads: &[&str]) -> description::Host {
    let host: Host<Local> = Host::local(name);
    for (port, to) in leads.iter().enumerate() {
        let port = host.port(format!("p{port}")).offers(Wire);
        port.leads_to(&Host::remote(*to));
    }
    host.description().unwrap()
}

/// Runs `work` on a thread of its own, and gives what comes of it, which has to be soon.
struct Working<T>(mpsc::Receiver<T>);

fn on_thread<T: Send + 'static>(work: impl FnOnce() -> T + Send + 'static) -> Working<T> {
    let (done, result) = mpsc::channel();
    thread::spawn(move || drop(done.send(work())));
    Working(result)
}

impl<T> Working<T> {
    #[track_caller]
    fn soon(self) -> T {
        self.0.recv_timeout(SOON).expect("it ends")
    }
}

/// `own` joins at `at`, saying its name.
fn joins(at: &str, own: description::Host) -> Working<Result<Start>> {
    let (join, says) = (Join::to(at).patience(PATIENCE), json!({"of": own.name}));
    on_thread(move || join.start(&own, &says, Some(soon())))
}

fn listens(listener: TcpListener) -> Listen {
    Listen::on(listener).patience(PATIENCE)
}

/// Nobody but those that ports lead to.
const NOBODY: [&str; 0] = [];

/// A desk that leads, and `others` that it needs, all in one start.
fn together(others: &[&str]) -> (Leading, BTreeMap<String, Start>) {
    let (listener, at) = door();
    let joining: Vec<_> = (others.iter())
        .map(|name| ((*name).to_owned(), joins(&at, host(name, &[]))))
        .collect();
    let leading = listens(listener).gather(host("desk", others), NOBODY, soon());
    let started = joining
        .into_iter()
        .map(|(name, start)| (name, start.soon().unwrap()));
    (leading.unwrap(), started.collect())
}

#[test]
fn hosts_come_together_in_whatever_order_they_come() {
    // The shelf is the desk's to name; the tower only the shelf's; and the relay nobody's but the leader's.
    let hosts = [
        host("shelf", &["desk", "tower"]),
        host("tower", &["shelf"]),
        host("relay", &[]),
    ];
    for order in [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ] {
        let (listener, at) = door();
        let relay = Host::remote("relay");
        let leads = on_thread(move || {
            let listen = listens(listener).and_by([&relay]);
            listen.gather(host("desk", &["shelf"]), NOBODY, soon())
        });
        let joining = order.map(|which| {
            thread::sleep(Duration::from_millis(10));
            joins(&at, hosts[which].clone())
        });

        let Leading {
            start,
            topology,
            says,
        } = leads.soon().unwrap();
        let names: Vec<_> = topology.hosts.iter().map(|host| &*host.name).collect();
        assert_eq!(names, ["desk", "relay", "shelf", "tower"], "{order:?}");
        assert_eq!(topology.hosts[2], hosts[0]);
        let said = ["relay", "shelf", "tower"].map(|name| (name.to_owned(), json!({"of": name})));
        assert_eq!(says, BTreeMap::from(said));

        let started = joining.map(|start| start.soon().unwrap());
        for other in &started {
            assert_eq!(
                (other.number(), other.hosts()),
                (start.number(), start.hosts())
            );
            assert_eq!(other.leader(), "desk");
        }
        let ends = started.map(|start| on_thread(move || start.finish(soon())));
        start.finish(soon()).unwrap();
        for end in ends {
            end.soon().unwrap();
        }
    }
}

/// Behind a switch nobody is named by a port: the leader names whom it waits for, and is told where each is reached.
#[test]
fn hosts_behind_a_switch_are_the_leaders_to_name() {
    let behind = |name: &str| {
        let host = Host::local(name);
        let port = host.port("wire").offers(Wire);
        port.leads_to(&Switch::new("hub"));
        host.description().unwrap()
    };
    let (listener, at) = door();
    let joining = ["shelf", "relay"].map(|name| joins(&at, behind(name)));
    let listen = listens(listener).and_by([&Host::remote("relay")]);
    let leading = listen.gather(behind("desk"), ["shelf"], soon()).unwrap();
    assert_eq!(leading.start.hosts(), ["desk", "relay", "shelf"]);

    let [shelf, relay] = joining.map(|start| start.soon().unwrap());
    let here = Some(IpAddr::from([127, 0, 0, 1]));
    for (from, to) in [
        (&leading.start, "shelf"),
        (&shelf, "desk"),
        (&shelf, "relay"),
        (&relay, "shelf"),
    ] {
        assert_eq!(from.address(to), here);
    }
    assert_eq!([shelf.address("shelf"), shelf.address("attic")], [None; 2]);
}

/// Two starts are never taken for one another.
#[test]
fn each_start_has_a_number_of_its_own() {
    let [one, other] = [(); 2].map(|()| together(&["shelf"]).0.start.number());
    assert_ne!(one, other);
}

#[test]
fn a_host_that_nobody_needs_is_let_go_of() {
    let (listener, at) = door();
    let listen = listens(listener);
    let leads = on_thread(move || listen.gather(host("desk", &["shelf"]), NOBODY, soon()));
    let mut stray = by_hand(&at, "stray");
    is_admitted(&mut stray);
    let shelf = joins(&at, host("shelf", &[]));

    let leading = leads.soon().unwrap();
    assert_eq!(leading.start.hosts(), ["desk", "shelf"]);
    assert_eq!(leading.topology.hosts.len(), 2);
    assert!(!leading.says.contains_key("stray"));
    assert!(
        hear(&mut stray)["Refuses"]
            .as_str()
            .unwrap()
            .contains("needs")
    );
    // One that comes once a start has begun, too.
    let late = joins(&at, host("late", &[]));
    assert_matches!(late.soon(), Err(JoinError::Refused(why)) if why.contains("begun"));
    // Neither of which is anything to the others.
    let shelf = shelf.soon().unwrap();
    assert!(shelf.lost().is_none() && leading.start.lost().is_none());
}

#[test]
fn a_second_host_of_a_name_is_refused_and_the_first_stays() {
    let (listener, at) = door();
    let listen = listens(listener);
    let leads = on_thread(move || listen.gather(host("desk", &["shelf", "tower"]), NOBODY, soon()));
    let mut first = by_hand(&at, "shelf");
    is_admitted(&mut first);
    for name in ["shelf", "desk"] {
        let again = joins(&at, host(name, &[]));
        assert_matches!(again.soon(), Err(JoinError::Refused(why)) if why.contains("already"));
    }
    let tower = joins(&at, host("tower", &[]));
    let leading = leads.soon().unwrap();
    assert_eq!(leading.start.hosts(), ["desk", "shelf", "tower"]);
    assert!(hear(&mut first).get("Starts").is_some());
    drop(tower.soon().unwrap());
}

/// Whoever is missing is named, with the port that leads there. Those that came go on waiting, and the next leader has them.
#[test]
fn a_host_that_never_comes_is_named_and_the_others_wait_for_the_next_leader() {
    let (listener, at) = door();
    let shelf = joins(&at, host("shelf", &["tower"]));
    let until = Instant::now() + Duration::from_millis(300);
    let listen = listens(listener);
    let missing = listen.gather(host("desk", &["shelf"]), ["attic"], until);
    let error = missing.map(drop).unwrap_err();
    let JoinError::Missing(missing) = &error else {
        panic!("{error}");
    };
    let mut missing: Vec<_> = missing
        .iter()
        .map(|one| (&*one.host, one.by.as_deref()))
        .collect();
    missing.sort_unstable();
    assert_eq!(missing, [("attic", None), ("tower", Some("shelf.p0"))]);
    assert!(
        error.to_string().contains("tower, which shelf.p0 leads to"),
        "{error}"
    );

    let tower = joins(&at, host("tower", &[]));
    let listen = Listen::tcp(&at).patience(PATIENCE);
    let leading = listen
        .gather(host("desk", &["shelf"]), NOBODY, soon())
        .unwrap();
    assert_eq!(leading.start.hosts(), ["desk", "shelf", "tower"]);
    drop((shelf.soon().unwrap(), tower.soon().unwrap()));
}

/// Nobody listens yet; or nobody ever does.
#[test]
fn a_host_waits_for_a_leader_that_isnt_there_yet() {
    let (listener, at) = door();
    drop(listener);
    let shelf = joins(&at, host("shelf", &[]));
    thread::sleep(Duration::from_millis(250));
    let listen = Listen::tcp(&at).patience(PATIENCE);
    let leading = listen
        .gather(host("desk", &["shelf"]), NOBODY, soon())
        .unwrap();
    assert_eq!(leading.start.number(), shelf.soon().unwrap().number());
    drop(leading);

    let (listener, at) = door();
    drop(listener);
    let until = Instant::now() + Duration::from_millis(300);
    let never = Join::to(&at).start(&host("shelf", &[]), &Value::Null, Some(until));
    assert_matches!(never.map(drop), Err(JoinError::Unanswered { at: tried, .. }) if tried == at);
    // Nor can two leaders listen at one address.
    let (_taken, at) = door();
    let twice = Listen::tcp(&at).gather(host("desk", &[]), NOBODY, soon());
    assert_matches!(twice.map(drop), Err(JoinError::Listen { at: tried, .. }) if tried == at);
}

/// The host "shelf" joins at `at` for as long as it isn't stopped.
fn joins_while(at: &str, mut stopping: Stopping) -> Working<Result<Start>> {
    let join = Join::to(at).patience(PATIENCE);
    on_thread(move || {
        let own = host("shelf", &[]);
        join.start_while(&own, &Value::Null, None, &mut stopping)
    })
}

/// It waits for a leader that isn't there, for one that waits for others, or for one that says nothing.
#[test]
fn a_host_that_is_stopped_waits_no_longer() {
    let at_once = Duration::from_secs(1);
    let stops = |shelf: Working<Result<Start>>, stopping: &dyn Fn()| {
        thread::sleep(Duration::from_millis(250));
        let began = Instant::now();
        stopping();
        let stopped = shelf.soon().map(drop);
        assert_matches!(stopped, Err(JoinError::Stopped));
        assert!(began.elapsed() < at_once, "{:?}", began.elapsed());
    };

    let (listener, at) = door();
    drop(listener);
    let stopping = Stopping::new();
    let stopper = stopping.stopper();
    stops(joins_while(&at, stopping), &|| stopper.stop());

    let (listener, at) = door();
    let stopping = Stopping::new();
    let stopper = stopping.stopper();
    let desk = on_thread(move || {
        let until = Instant::now() + Duration::from_secs(1);
        listens(listener).gather(host("desk", &["shelf", "tower"]), NOBODY, until)
    });
    stops(joins_while(&at, stopping), &|| stopper.stop());
    // The leader waits for it again, too.
    let missing = desk.soon().map(drop).unwrap_err();
    assert_matches!(missing, JoinError::Missing(hosts) if hosts.len() == 2);

    let (_silent, at) = door();
    let stopping = Stopping::new();
    let stopper = stopping.stopper();
    stops(joins_while(&at, stopping), &|| stopper.stop());

    // One that was stopped before joins nobody.
    let mut stopping = Stopping::new();
    stopping.stopper().stop();
    assert!(stopping.is_stopped_within(SOON) && stopping.is_stopped());
    let join = Join::to(&at).start_while(&host("shelf", &[]), &Value::Null, None, &mut stopping);
    assert_matches!(join.map(drop), Err(JoinError::Stopped));
}

/// Whenever it is stopped, also as the start begins, it is in none that goes on; and the leader hears of it.
#[test]
fn a_host_that_is_stopped_loses_the_start_that_it_is_in() {
    for after in 0..20 {
        let (listener, at) = door();
        let stopping = Stopping::new();
        let stopper = stopping.stopper();
        let desk = on_thread(move || {
            let until = Instant::now() + Duration::from_millis(500);
            listens(listener).gather(host("desk", &["shelf"]), NOBODY, until)
        });
        let shelf = joins_while(&at, stopping);
        thread::sleep(Duration::from_micros(500 * after));
        // Twice, which is as once.
        stopper.stop();
        stopper.stop();

        let started = shelf.soon();
        match &started {
            Ok(start) => assert_eq!(failure(start), ("shelf".into(), "it was stopped".into())),
            Err(error) => assert_matches!(error, JoinError::Stopped),
        }
        if let Ok(leading) = desk.soon() {
            assert!(leading.start.lost_by(soon()).is_some(), "{after}");
        }
        // Nor does stopping one that has gone.
        drop(started);
        stopper.stop();
    }

    // In one that goes on, whose leader hears why.
    let (listener, at) = door();
    let stopping = Stopping::new();
    let stopper = stopping.stopper();
    let shelf = joins_while(&at, stopping);
    let leading = listens(listener).gather(host("desk", &["shelf"]), NOBODY, soon());
    let (leading, shelf) = (leading.unwrap(), shelf.soon().unwrap());
    assert!(shelf.lost().is_none());
    stopper.stop();
    for start in [&leading.start, &shelf] {
        assert_eq!(failure(start), ("shelf".into(), "it was stopped".into()));
    }
}

#[test]
fn what_is_told_is_heard_in_order_both_ways() {
    let (leading, others) = together(&["shelf", "tower"]);
    let large = json!("x".repeat(1 << 20));
    for (name, other) in &others {
        for what in [json!(1), large.clone(), json!({"of": name})] {
            leading.start.tell(name, what.clone()).unwrap();
            other.tell("desk", what).unwrap();
        }
    }
    for (name, other) in &others {
        for what in [json!(1), large.clone(), json!({"of": name})] {
            assert_eq!(leading.start.hear(name, soon()).unwrap(), what);
            assert_eq!(other.hear("desk", soon()).unwrap(), what);
        }
        // They talk to the leader alone, and it to them.
        for (from, to) in [(other, "tower"), (other, "shelf"), (&leading.start, "desk")] {
            assert_matches!(from.tell(to, Value::Null), Err(JoinError::Unknown(host)) if host == to);
        }
    }
    let until = Instant::now() + Duration::from_millis(20);
    assert_matches!(leading.start.hear("shelf", until), Err(JoinError::Late(_)));
    assert!(leading.start.lost().is_none());
}

/// The names of each host's failure: who failed, and why.
#[track_caller]
fn failure(start: &Start) -> (String, String) {
    match start.lost_by(soon()).expect("it is lost") {
        JoinError::Failed { host, why } => (host, why),
        other => panic!("{other}"),
    }
}

/// Whoever aborts, every host hears it, and why; what comes after changes nothing.
#[test]
fn an_abort_is_heard_everywhere_and_the_first_reason_stays() {
    for by in ["desk", "shelf"] {
        let (leading, others) = together(&["shelf", "tower"]);
        let all: Vec<_> = others.values().chain([&leading.start]).collect();
        assert!(all.iter().all(|start| start.lost().is_none()));

        let aborts = others.get(by).unwrap_or(&leading.start);
        aborts.abort("out of paper");
        aborts.abort("another reason");
        for start in all {
            assert_eq!(failure(start), (by.to_owned(), "out of paper".to_owned()));
            start.abort("one more");
            assert_eq!(failure(start).1, "out of paper");
        }
    }
}

/// Whatever a host waits for, it ends as the start is lost, long before its deadline.
#[test]
fn an_abort_ends_every_wait() {
    let (leading, mut others) = together(&["shelf", "tower"]);
    let (shelf, tower) = (
        others.remove("shelf").unwrap(),
        others.remove("tower").unwrap(),
    );
    let (at_shelf, at_tower) = (shelf.meets(), tower.meets());
    let far = Instant::now() + Duration::from_secs(600);
    // Where it is met, and where it goes to be.
    let met = on_thread(move || at_shelf.stream("net", "tower", "one", far).map(drop));
    let goes = on_thread(move || at_tower.stream("net", "shelf", "two", far).map(drop));
    let hears = on_thread(move || tower.hear("desk", far).map(drop));
    let ends = on_thread(move || shelf.finish(far));
    thread::sleep(Duration::from_millis(100));

    leading.start.abort("out of paper");
    for outcome in [met.soon(), goes.soon(), hears.soon(), ends.soon()] {
        assert_matches!(outcome, Err(JoinError::Failed { host, .. }) if host == "desk");
    }
}

/// A start that is let go of before it ended is lost to the others.
#[test]
fn a_host_that_lets_go_of_a_start_loses_it() {
    let (leading, mut others) = together(&["shelf", "tower"]);
    drop(others.remove("shelf"));
    assert_eq!(failure(&leading.start).0, "shelf");
    assert_eq!(failure(&others["tower"]).0, "shelf");
}

/// A host by hand: it joins at `at` as `name`, and does nothing else.
fn by_hand(at: &str, name: &str) -> TcpStream {
    saying(at, name, &Value::Null)
}

/// The same, which `says` something of itself.
fn saying(at: &str, name: &str, says: &Value) -> TcpStream {
    let mut stream = TcpStream::connect(at).unwrap();
    stream.write_all(b"rheon-join/1").unwrap();
    say(
        &mut stream,
        &json!({"Joins": {"host": {"name": name}, "says": says, "port": 1}}),
    );
    stream
}

/// Waits until the leader has let it join: it says that it is there from then on.
fn is_admitted(stream: &mut TcpStream) {
    assert_eq!(next(stream), "Lives");
}

fn say(stream: &mut TcpStream, message: &Value) {
    let json = message.to_string();
    let len = u32::try_from(json.len()).unwrap();
    stream.write_all(&len.to_le_bytes()).unwrap();
    stream.write_all(json.as_bytes()).unwrap();
}

/// The next message.
fn next(stream: &mut TcpStream) -> Value {
    stream.set_read_timeout(Some(SOON)).unwrap();
    let mut len = [0; 4];
    stream.read_exact(&mut len).unwrap();
    let mut json = vec![0; u32::from_le_bytes(len) as usize];
    stream.read_exact(&mut json).unwrap();
    serde_json::from_slice(&json).unwrap()
}

/// The next message that isn't a sign of life.
fn hear(stream: &mut TcpStream) -> Value {
    loop {
        let message = next(stream);
        if message != "Lives" {
            return message;
        }
    }
}

/// One host stops saying anything with its connection open; one goes. Everybody else hears which.
#[test]
fn a_host_that_says_nothing_or_goes_is_lost_to_everybody() {
    for goes in [false, true] {
        let (listener, at) = door();
        let shelf = joins(&at, host("shelf", &[]));
        let mut quiet = by_hand(&at, "quiet");
        let listen = listens(listener);
        let leading = listen.gather(host("desk", &["shelf", "quiet"]), NOBODY, soon());
        let (start, shelf) = (leading.unwrap().start, shelf.soon().unwrap());
        assert!(hear(&mut quiet).get("Starts").is_some());

        let quiet = (!goes).then_some(quiet);
        let lost = start.lost_by(soon()).expect("it is lost");
        if goes {
            assert_matches!(&lost, JoinError::Gone { host, .. } if host == "quiet");
        } else {
            let silent = matches!(&lost, JoinError::Silent { host, after } if host == "quiet" && *after == PATIENCE.silent);
            assert!(silent, "{lost}");
        }
        assert_eq!(failure(&shelf).0, "quiet");
        drop(quiet);
    }
}

/// One that goes before the start has begun is waited for again.
#[test]
fn a_host_that_goes_before_the_start_may_come_back() {
    let (listener, at) = door();
    let listen = listens(listener);
    let leads = on_thread(move || listen.gather(host("desk", &["shelf", "tower"]), NOBODY, soon()));
    let mut first = by_hand(&at, "shelf");
    is_admitted(&mut first);
    drop(first);
    // Until the leader has noticed, its name is taken.
    let until = soon();
    let mut shelf = loop {
        assert!(Instant::now() < until, "the name stays taken");
        let mut again = saying(&at, "shelf", &json!("again"));
        if next(&mut again) == "Lives" {
            break again;
        }
    };
    let tower = joins(&at, host("tower", &[]));
    let leading = leads.soon().unwrap();
    assert_eq!(leading.says["shelf"], json!("again"));
    assert!(hear(&mut shelf).get("Starts").is_some());
    drop(tower.soon().unwrap());
}

/// Whoever connects without being a host keeps nobody from joining.
#[test]
fn strangers_disturb_nobody() {
    let (listener, at) = door();
    let _silent = TcpStream::connect(&at).unwrap();
    let mut stranger = TcpStream::connect(&at).unwrap();
    stranger.write_all(b"GET / HTTP/1.1\r\n\r\n").unwrap();
    let mut other = TcpStream::connect(&at).unwrap();
    other.write_all(b"rheon-join/9").unwrap();
    let shelf = joins(&at, host("shelf", &[]));
    let leading = listens(listener)
        .gather(host("desk", &["shelf"]), NOBODY, soon())
        .unwrap();
    assert!(hear(&mut stranger).get("Refuses").is_some());
    assert!(hear(&mut other).get("Refuses").is_some());
    drop((leading, shelf.soon().unwrap()));
}

/// Sends a byte each way, at once, and checks that nothing else came. Each end is given as a stream that nobody had.
#[track_caller]
fn talk([one, other]: [&mut TcpStream; 2]) {
    for end in [&*one, &*other] {
        assert_eq!(
            [end.read_timeout().unwrap(), end.write_timeout().unwrap()],
            [None; 2]
        );
    }
    for (sent, (from, to)) in [(7, (0, 1)), (9, (1, 0))] {
        let ends = [&mut *one, &mut *other];
        ends[from].write_all(&[sent]).unwrap();
        let mut got = [0];
        ends[to].set_read_timeout(Some(SOON)).unwrap();
        ends[to].read_exact(&mut got).unwrap();
        assert_eq!(got, [sent]);
    }
}

/// Any two meet, whoever asks first, as often as they have names for it; and two others without the leader between.
#[test]
fn two_hosts_meet_by_the_names_they_both_know() {
    let (leading, others) = together(&["shelf", "tower"]);
    let meets = |name: &str| others.get(name).unwrap_or(&leading.start).meets();
    let address =
        |stream: &TcpStream| [stream.local_addr(), stream.peer_addr()].map(|at| at.unwrap());
    for (one, other) in [("desk", "shelf"), ("shelf", "tower"), ("tower", "desk")] {
        for one_first in [true, false] {
            let names = [("net", "large"), ("net", "small"), ("other", "large")];
            let ask = |from: &str, to: &str, late: bool| {
                let (meets, to) = (meets(from), to.to_owned());
                on_thread(move || {
                    if late {
                        thread::sleep(Duration::from_millis(50));
                    }
                    names.map(|(net, name)| meets.stream(net, &to, name, soon()).unwrap())
                })
            };
            let ends = [ask(one, other, !one_first), ask(other, one, one_first)];
            let [mut ours, mut theirs] = ends.map(Working::soon);
            for (one, other) in ours.iter_mut().zip(&mut theirs) {
                let [local, peer] = address(one);
                assert_eq!(address(other), [peer, local]);
                talk([one, other]);
            }
        }
    }
    // Nobody meets itself, or somebody who isn't there.
    for (host, whom) in [("desk", "desk"), ("shelf", "shelf"), ("tower", "attic")] {
        let nobody = meets(host).stream("net", whom, "large", soon()).map(drop);
        assert_matches!(nobody, Err(JoinError::Unknown(host)) if host == whom);
    }
}

/// A host that isn't asked for is refused; so is one of another start, at once, and one that comes from nowhere.
#[test]
fn whoever_isnt_expected_is_refused() {
    let (listener, at) = door();
    let shelf = joins(&at, host("shelf", &[]));
    let leading = listens(listener)
        .gather(host("desk", &["shelf"]), NOBODY, soon())
        .unwrap();
    let shelf = shelf.soon().unwrap();
    let number = leading.start.number();
    let comes = |start: u64, from: &str, to: &str| {
        let mut stream = TcpStream::connect(&at).unwrap();
        stream.write_all(b"rheon-join/1").unwrap();
        let meeting =
            json!({"start": start, "network": "net", "from": from, "to": to, "name": "large"});
        say(&mut stream, &json!({ "Meets": meeting }));
        stream
    };
    for (start, from, to) in [
        (number ^ 1, "shelf", "desk"),
        (number, "attic", "desk"),
        (number, "shelf", "tower"),
        (number, "desk", "desk"),
    ] {
        let refused = hear(&mut comes(start, from, to));
        assert!(refused.get("Refuses").is_some(), "{from} {to}: {refused}");
    }

    // One that both could mean is kept until it is asked for: a second of its name is refused. So is the first, once nobody is met any more.
    let twice = [(); 2].map(|()| {
        let meets = shelf.meets();
        on_thread(move || meets.stream("net", "desk", "large", soon()).map(drop))
    });
    let [one, other] = twice.map(|Working(outcome)| outcome);
    let until = soon();
    let (first, kept) = loop {
        assert!(Instant::now() < until, "neither is refused");
        match (one.try_recv(), other.try_recv()) {
            (Ok(refused), _) => break (refused, other),
            (_, Ok(refused)) => break (refused, one),
            (Err(TryRecvError::Empty), Err(TryRecvError::Empty)) => {
                thread::sleep(Duration::from_millis(1));
            }
            gone => panic!("{gone:?}"),
        }
    };
    assert_matches!(first, Err(JoinError::Refused(why)) if why.contains("large for net"));
    leading.start.meets().close();
    assert_matches!(kept.recv_timeout(SOON).unwrap(), Err(JoinError::Refused(why)) if why.contains("large for net"));
    // Nor does it listen any more.
    drop(TcpListener::bind(&at).unwrap());
    let closed = shelf
        .meets()
        .stream("net", "desk", "small", soon())
        .map(drop);
    assert_matches!(closed, Err(JoinError::Gone { host, .. }) if host == "desk");
    // The start goes on.
    leading.start.tell("shelf", json!(1)).unwrap();
    assert_eq!(shelf.hear("desk", soon()).unwrap(), json!(1));
}

/// One that isn't done in time loses the start; otherwise every host's end is waited for, and then everything is let go of.
#[test]
fn a_start_ends_once_every_host_is_done() {
    let (leading, mut others) = together(&["shelf", "tower"]);
    let (shelf, tower) = (
        others.remove("shelf").unwrap(),
        others.remove("tower").unwrap(),
    );
    let ends = on_thread(move || shelf.finish(soon()));
    tower.tell("desk", json!("the last")).unwrap();
    let until = Instant::now() + Duration::from_millis(200);
    assert_matches!(leading.start.finish(until), Err(JoinError::Late(what)) if what.contains("tower"));
    assert_eq!(failure(&tower).0, "desk");
    // The other had heard that the leader was done, which is all that it waits for.
    ends.soon().unwrap();

    let (listener, at) = door();
    let shelf = joins(&at, host("shelf", &[]));
    let leading = listens(listener)
        .gather(host("desk", &["shelf"]), NOBODY, soon())
        .unwrap();
    let shelf = shelf.soon().unwrap();
    let (leads, follows) = (leading.start.meets(), shelf.meets());
    shelf.tell("desk", json!("the last")).unwrap();
    let ends = on_thread(move || shelf.finish(soon()));
    // What was told before is heard; then nothing more comes.
    assert_eq!(
        leading.start.hear("shelf", soon()).unwrap(),
        json!("the last")
    );
    assert_matches!(leading.start.hear("shelf", soon()), Err(JoinError::Done(host)) if host == "shelf");
    leading.start.finish(soon()).unwrap();
    ends.soon().unwrap();
    // Everything was let go of: the next leader can listen there at once, and nobody meets for this start any more.
    drop(TcpListener::bind(&at).unwrap());
    for (meets, own, other) in [(leads, "desk", "shelf"), (follows, "shelf", "desk")] {
        let met = meets.stream("net", other, "large", soon()).map(drop);
        assert_matches!(met, Err(JoinError::Done(host)) if host == own);
    }
}

/// A host that reads nothing more keeps nobody from ending: whoever is held up telling it something ends too, and the others hear why.
#[test]
fn an_abort_isnt_held_up_by_a_host_that_reads_nothing() {
    let (listener, at) = door();
    let shelf = joins(&at, host("shelf", &[]));
    let mut stuck = by_hand(&at, "stuck");
    let patience = Patience {
        silent: Duration::from_secs(60),
        ..PATIENCE
    };
    let listen = Listen::on(listener).patience(patience);
    let leading = listen.gather(host("desk", &["shelf", "stuck"]), NOBODY, soon());
    let start = Arc::new(leading.unwrap().start);

    let (telling, large) = (Arc::clone(&start), json!("x".repeat(16 << 20)));
    let tells = on_thread(move || telling.tell("stuck", large));
    // It reads as far as the length of what is large, so that is being said.
    loop {
        let mut len = [0; 4];
        stuck.set_read_timeout(Some(SOON)).unwrap();
        stuck.read_exact(&mut len).unwrap();
        let len = u32::from_le_bytes(len) as usize;
        if len > 1 << 20 {
            break;
        }
        stuck.read_exact(&mut vec![0; len]).unwrap();
    }
    let began = Instant::now();
    start.abort("out of paper");
    assert!(
        began.elapsed() < Duration::from_secs(5),
        "{:?}",
        began.elapsed()
    );
    assert_matches!(tells.soon(), Err(JoinError::Failed { host, .. }) if host == "desk");
    assert_eq!(failure(&shelf.soon().unwrap()).1, "out of paper");
    drop(stuck);
}

/// Joining ends by its deadline, also where somebody listens who never answers.
#[test]
fn a_deadline_holds_for_a_leader_that_says_nothing() {
    let (_silent, at) = door();
    let began = Instant::now();
    let until = began + Duration::from_millis(300);
    let join = Join::to(&at).start(&host("shelf", &[]), &Value::Null, Some(until));
    assert!(join.is_err());
    assert!(
        began.elapsed() < Duration::from_secs(5),
        "{:?}",
        began.elapsed()
    );
}

/// A host that never gets to the end of what it says is heard no longer than its last may take, once the leader has let go.
#[test]
fn a_host_that_goes_on_talking_is_cut_off() {
    let (listener, at) = door();
    let mut talking = by_hand(&at, "talking");
    let leading = listens(listener).gather(host("desk", &["talking"]), NOBODY, soon());
    // A message of which little comes at a time.
    talking.write_all(&u32::MAX.to_le_bytes()).unwrap();
    drop(leading.unwrap());

    let until = Instant::now() + SOON;
    while talking.write_all(b" ").is_ok() {
        assert!(Instant::now() < until, "it is still heard");
        thread::sleep(Duration::from_millis(20));
    }
}
