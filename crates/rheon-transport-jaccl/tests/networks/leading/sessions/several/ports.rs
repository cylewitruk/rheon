//! Devices that are reached through ports of the leader's: which cable each takes, a worker that serves over several links at once, and what becomes of
//! the others if something of one fails.

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::PoisonError,
};

use rheon::builder::network::{Linked, StartError};
use rheon_cluster::{Kinds, Known, description};

use super::*;

/// Two cables between the desk and the tower, which are the desk's ports `p0` and `p1`.
fn two_cables([first, second]: [&str; 2]) -> Cluster {
    let cables = [(first, "desk", "tower"), (second, "desk", "tower")];
    Cluster::of(&["desk", "tower"], &cables)
}

impl Cluster {
    /// The device `device` of the host `host`, reached through the desk's port `port`, if one is given.
    fn reached(&self, host: &str, device: &str, port: Option<&str>) -> RemoteDevice {
        let device = Host::remote(host).device(device);
        match port {
            Some(port) => device.through(&self.host("desk").described_port(port).unwrap()),
            None => device,
        }
    }

    /// A started worker on the tower, which serves the model's experts from each of `names`.
    fn tower_with(&self, names: &[&str]) -> Started<Vec<ServiceDid>> {
        let devices: Vec<_> = (names.iter())
            .map(|name| self.device("tower", name))
            .collect();
        let services = devices
            .iter()
            .map(|device| Serves::on(device, self.experts()));
        serves!(self, "tower", |worker| worker
            .serving_each(services.collect()))
    }

    /// The desk by hand, as it describes itself, once it has said that it asks the tower for `asked`, each a device, its service and the network that this
    /// goes over: the start, and its networks.
    fn begins(&self, asked: &[(&str, &str, &str)]) -> (Start, description::Host, Vec<Wiring>) {
        let hosts = ["desk", "tower"].map(|name| {
            let host = self.host(name).description().unwrap();
            host.connecting::<Three>().unwrap()
        });
        let desk = hosts[0].clone();
        let over: BTreeSet<_> = asked.iter().map(|(.., network)| *network).collect();
        let legs: Vec<_> = over.iter().map(|name| (*name, "desk", "tower")).collect();
        let hosts = hosts.into();
        let networks = wired(&Topology { hosts }, &legs);

        let asks = asked
            .iter()
            .flat_map(|(device, service, network)| asks_the_tower(network, &[(*device, *service)]));
        let begins = Begins {
            networks,
            rows: 1,
            asks: asks.collect(),
        };
        let start = self.gathers();
        tell(&start, &begins).unwrap();
        (start, desk, begins.networks)
    }

    /// The same, once its networks are connected: what ends that, and what asks for each of `asked`, in this order.
    fn asks_over(
        &self,
        asked: &[(&str, &str, &str)],
    ) -> Result<(Networks<<Three as Connects>::Control>, Vec<Asks>), StartError> {
        let (start, desk, networks) = self.begins(asked);
        let connecting = Connecting::of(start, self.kinds());
        let connected = connecting.connect(&desk, networks, &Arc::new(Backend::new()), soon())?;
        let links = connected.links.into_iter();
        let mut each: BTreeMap<_, _> = links
            .map(|Linked { network, link, .. }| {
                let users = asked.iter().filter(|(.., over)| *over == network).count();
                (network, link.shared_by(users).unwrap().into_iter())
            })
            .collect();
        let asks = asked
            .iter()
            .map(|(.., network)| each.get_mut(*network).unwrap().next().unwrap());
        let asks = asks.collect();
        Ok((connected.networks, asks))
    }
}

/// Over two pairs, two routed sets, and one of each. Each link has only what is for its device, which reads it where it lands if a pair brings it.
#[test]
fn devices_reached_through_two_ports_have_a_link_each() {
    for networks in [["left", "right"], ["set-1", "set-2"], ["left", "set"]] {
        let cluster = two_cables(networks);
        let tower = cluster.tower_with(&["gpu", "cores"]);
        // Whichever is asked first, and with the model's own device or without.
        for (names, share) in [(["gpu", "cores"], 1.0), (["cores", "gpu"], 0.5)] {
            let there = [(names[0], "p1"), (names[1], "p0")];
            let there = there.map(|(name, port)| cluster.reached("tower", name, Some(port)));
            let pool = ExpertPool::over(OwnDevice).and(&there[0]).and(&there[1]);
            let built = leads!(cluster, pool.placed_by(HelperShare::of(share)));
            let report = says_the_same!(cluster, built);

            let did = tower.did();
            assert_eq!(did.len(), 2);
            for ServiceDid {
                name,
                report: served,
                ..
            } in &did
            {
                let network = networks[usize::from(*name == names[0])];
                let exchanged = &report["exchanges"][format!("tower.{name}")];
                assert_eq!(exchanged["network"], network);
                assert_eq!(&exchanged["served"], served);
                assert!(exchanged.get("link_shared_by").is_none(), "{exchanged}");
                assert!(served["served"].as_u64() > Some(0), "{served}");
                let in_place = served["requests_in_place"].as_u64() > Some(0);
                assert_eq!(in_place, !network.starts_with("set"), "{network}: {served}");
                // What is counted of a pair's link is this device's alone.
                if !network.starts_with("set") {
                    let replies = ["landed", "copied_by_policy"].map(|how| exchanged[how].as_u64());
                    let replies: Option<u64> = replies.into_iter().sum();
                    assert_eq!(replies, served["served"].as_u64(), "{exchanged}");
                }
            }
        }
        tower.stop().0.unwrap();
        all_let_go(&cluster.fabric);
    }
}

/// Devices without a port leave those to others that were chosen, whichever is listed first, unless there is no other cable.
#[test]
fn a_device_takes_a_cable_that_no_other_was_given() {
    type Reached<'a> = [(&'a str, Option<&'a str>); 2];
    let ways: [(Reached<'_>, [&str; 2]); 4] = [
        ([("gpu", Some("p0")), ("cores", None)], ["left", "right"]),
        ([("gpu", None), ("cores", Some("p0"))], ["right", "left"]),
        (
            [("gpu", Some("p1")), ("cores", Some("p1"))],
            ["right", "right"],
        ),
        ([("gpu", None), ("cores", None)], ["left", "left"]),
    ];
    let both = json!(["tower.gpu", "tower.cores"]);
    let says = |cluster: &Cluster, reached: Reached<'_>, over: [&str; 2]| {
        let there = reached.map(|(name, port)| cluster.reached("tower", name, port));
        let pool = ExpertPool::over(OwnDevice).and(&there[0]).and(&there[1]);
        let built = leads!(cluster, pool.placed_by(HelperShare::of(1.0)));
        let report = says_the_same!(cluster, built);
        for (name, network) in ["gpu", "cores"].into_iter().zip(over) {
            let exchanged = &report["exchanges"][format!("tower.{name}")];
            assert_eq!(exchanged["network"], network, "{reached:?}");
            let shared = exchanged.get("link_shared_by");
            assert_eq!(shared, (over[0] == over[1]).then_some(&both), "{reached:?}");
        }
    };

    let cluster = two_cables(["left", "right"]);
    let tower = cluster.tower_with(&["gpu", "cores"]);
    for (reached, over) in ways {
        says(&cluster, reached, over);
        tower.did();
    }
    tower.stop().0.unwrap();

    let cluster = pair_of();
    let tower = cluster.tower_with(&["gpu", "cores"]);
    let reached = [("gpu", Some("p0")), ("cores", None)];
    says(&cluster, reached, ["left", "left"]);
    tower.did();
    tower.stop().0.unwrap();
}

/// The tower serves over the one cable, and passes on what the desk and the shelf say over the other, over which it may serve too.
#[test]
fn a_worker_serves_over_one_network_and_passes_on_over_another() {
    let cables = [
        ("left", "desk", "tower"),
        ("set", "desk", "tower"),
        ("set", "tower", "shelf"),
    ];
    let cluster = Cluster::of(&["desk", "tower", "shelf"], &cables);
    let tower = cluster.tower_with(&["gpu", "cores", "more"]);
    let shelf = cluster.starts("shelf", cluster.experts());

    let gpu = cluster.reached("tower", "gpu", Some("p0"));
    let beyond = cluster.reached("shelf", "gpu", Some("p1"));
    let pool = || ExpertPool::over(OwnDevice).and(&gpu).and(&beyond);
    let built = leads!(cluster, pool().placed_by(HelperShare::of(1.0)));
    let report = says_the_same!(cluster, built);
    assert_eq!(report["exchanges"]["tower.gpu"]["network"], "left");
    assert_eq!(report["exchanges"]["shelf.gpu"]["network"], "set");
    assert_eq!(tower.did().len(), 1);
    assert!(shelf.served().answered > 0);

    let [cores, more] = ["cores", "more"].map(|name| cluster.reached("tower", name, Some("p1")));
    let pool = pool().and(&cores).and(&more);
    let built = leads!(cluster, pool.placed_by(HelperShare::of(1.0)));
    let report = says_the_same!(cluster, built);
    let shared = json!(["tower.cores", "tower.more"]);
    for (device, network, shared) in [
        ("tower.gpu", "left", None),
        ("shelf.gpu", "set", None),
        ("tower.cores", "set", Some(&shared)),
        ("tower.more", "set", Some(&shared)),
    ] {
        let exchanged = &report["exchanges"][device];
        assert_eq!(exchanged["network"], network);
        assert_eq!(exchanged.get("link_shared_by"), shared, "{device}");
    }
    assert_eq!(tower.did().len(), 3);
    assert!(shelf.served().answered > 0);
    tower.stop().0.unwrap();
    shelf.stop().0.unwrap();
    all_let_go(&cluster.fabric);
}

/// By the port and those that would do; every host hears why.
#[test]
fn a_port_that_does_not_lead_to_the_device_is_refused() {
    let names = ["desk", "tower", "shelf"];
    let direct = [("left", "desk", "tower"), ("right", "desk", "shelf")];
    // The routed set has a way over the shelf, and takes the shorter.
    let round = [
        ("set", "desk", "tower"),
        ("set", "desk", "shelf"),
        ("set", "shelf", "tower"),
    ];
    for cables in [&direct[..], &round[..]] {
        let cluster = Cluster::of(&names, cables);
        let tower = cluster.tower_with(&["gpu", "cores"]);
        let shelf = cluster.starts("shelf", cluster.experts());
        let there = cluster.reached("tower", "gpu", Some("p1"));
        let expected = JoinedError::Port {
            port: "desk.p1".into(),
            device: "tower.gpu".into(),
            others: vec!["desk.p0".into()],
        };
        let refused = leads!(cluster, &there).map(drop).unwrap_err();
        assert_eq!(cause::<JoinedError>(&refused), &expected);
        assert!(tower.lost().contains(&expected.to_string()));
        assert!(shelf.lost().contains(&expected.to_string()));
        tower.stop().0.unwrap();
        shelf.stop().0.unwrap();
    }

    // Before anybody is waited for.
    let cluster = pair_of();
    let port = cluster.host("tower").described_port("p0").unwrap();
    let there = of("tower").through(&port);
    let expected = JoinedError::NotOwnPort {
        device: "tower.gpu".into(),
        port: "tower.p0".into(),
    };
    let refused = leads!(cluster, &there).map(drop).unwrap_err();
    assert_eq!(cause::<JoinedError>(&refused), &expected);
}

/// Each service hears what is for it, though two of one device go over unlike links, and the worker has them in another order than the leader. One
/// link whose room is all taken doesn't hold up the other.
#[test]
fn services_over_two_links_are_told_apart() {
    let cluster = two_cables(["left", "right"]);
    let devices = ["gpu", "cores"].map(|name| cluster.device("tower", name));
    let tower = serves!(cluster, "tower", |worker| {
        let worker = worker
            .serving(&devices[1], Echo::<1>::default())
            .serving(&devices[1], Echo::<0>::default());
        worker
            .serving(&devices[0], Echo::<1>::default())
            .serving(&devices[0], Echo::<0>::default())
    });

    let asked = [
        ("gpu", "one", "left"),
        ("cores", "two", "right"),
        ("gpu", "two", "right"),
        ("cores", "one", "left"),
    ];
    let (networks, asks) = cluster.asks_over(&asked).unwrap();
    for (asks, reply) in asks.iter().zip([b"one!", b"two!", b"two!", b"one!"]) {
        assert_eq!(said(asks, b"!").unwrap(), reply);
    }

    // The left link takes no more until something that is held is let go of.
    let mut held = Vec::new();
    loop {
        let until = Instant::now() + Duration::from_millis(200);
        let Ok(ticket) = asks[0].submit(5, b"hold", 32, Some(until)) else {
            assert!(Instant::now() >= until, "it doesn't wait for room");
            break;
        };
        held.push(ticket);
        assert!(held.len() < 1000, "there is always room");
    }
    assert!(!held.is_empty(), "there never was room");
    assert!(asks[0].lost().is_none(), "the link is there");
    for _ in 0..3 {
        assert_eq!(said(&asks[1], b"?").unwrap(), b"two?");
        assert_eq!(said(&asks[2], b"?").unwrap(), b"two?");
    }
    drop((held, asks, networks));
    tower.lost();

    let (networks, asks) = cluster.asks_over(&asked).unwrap();
    assert_eq!(said(&asks[2], b"!").unwrap(), b"two!");
    assert_eq!(finishes(networks, asks), [0, 0, 1, 0].map(Value::from));
    let did = tower.did().into_iter();
    let did: Vec<_> = did.map(|did| (did.name, did.service, did.report)).collect();
    let want = [
        ("cores", "two", 0),
        ("cores", "one", 0),
        ("gpu", "two", 1),
        ("gpu", "one", 0),
    ];
    let want = want.map(|(name, service, did)| (name.to_owned(), service, did.into()));
    assert_eq!(did, want);
    tower.stop().0.unwrap();
    all_let_go(&cluster.fabric);
}

/// One that fails or panics ends the session of the one on the other link too, whose request is under way, and so does a link that is lost. Every host
/// hears the first cause.
#[test]
fn what_fails_on_one_link_ends_the_session_on_the_other() {
    let asked = [("gpu", "one", "left"), ("cores", "two", "set")];
    for (step, panics) in [
        (Step::Beginning, false),
        (Step::Beginning, true),
        (Step::Serving, false),
        (Step::Serving, true),
    ] {
        let cluster = two_cables(["left", "set"]);
        let devices = ["gpu", "cores"].map(|name| cluster.device("tower", name));
        let (tells, told) = mpsc::channel();
        let trips = Trips(Some(Trip(step, panics, Arc::new(Mutex::new(told)))));
        let tower = serves!(cluster, "tower", |worker| {
            let worker = worker.serving(&devices[0], Echo::<0>::default());
            worker.serving(&devices[1], Echo::<1>(trips))
        });

        let (networks, asks) = cluster.asks_over(&asked).unwrap();
        let held = asks[0].submit(5, b"hold", 32, Some(soon())).unwrap();
        assert_eq!(said(&asks[0], b"!").unwrap(), b"one!");
        if step == Step::Serving {
            asks[1].submit(5, b"trip", 32, Some(soon())).unwrap();
        }
        tells.send(()).unwrap();

        let how = if panics { "it panicked" } else { "no luck" };
        let why = format!("device tower.cores: two: {how}");
        let lost = networks.start().lost_by(soon()).expect("it is lost");
        assert!(lost.to_string().contains(&why), "{step:?}: {lost}");
        asks[0].wait(held, &mut [0; 32], Some(soon())).unwrap_err();
        drop((asks, networks));

        if panics {
            let waits = move || panic::catch_unwind(AssertUnwindSafe(|| tower.handle.wait()));
            let waited = on_thread(waits).recv_timeout(2 * SOON).expect("it ends");
            let panicked = waited.map(drop).unwrap_err();
            assert_eq!(panicked.downcast_ref(), Some(&"no luck"), "{step:?}");
            continue;
        }
        assert!(tower.lost().contains(&why));
        goes_on(&cluster, tower, &asked[..1]);
    }

    let cluster = two_cables(["left", "set"]);
    let tower = echoes(&cluster);
    let (networks, asks) = cluster.asks_over(&asked).unwrap();
    let held = asks[0].submit(5, b"hold", 32, Some(soon())).unwrap();
    asks[1].abort("cut");
    assert!(networks.start().lost_by(soon()).is_some());
    asks[0].wait(held, &mut [0; 32], Some(soon())).unwrap_err();
    drop((asks, networks));
    tower.lost();
    goes_on(&cluster, tower, &asked);
}

/// A started worker on the tower of `cluster`, whose GPU echoes as `one` and whose cores as `two`.
fn echoes(cluster: &Cluster) -> Started<Vec<ServiceDid>> {
    let devices = ["gpu", "cores"].map(|name| cluster.device("tower", name));
    serves!(cluster, "tower", |worker| {
        let worker = worker.serving(&devices[0], Echo::<0>::default());
        worker.serving(&devices[1], Echo::<1>::default())
    })
}

/// `tower` has another session, as if those before it hadn't been, in which `asked` is, and then stops. It let go of all of them.
#[track_caller]
fn goes_on(cluster: &Cluster, tower: Started<Vec<ServiceDid>>, asked: &[(&str, &str, &str)]) {
    let (networks, asks) = cluster.asks_over(asked).unwrap();
    for (asks, (_, service, _)) in asks.iter().zip(asked) {
        assert_eq!(
            said(asks, b"!").unwrap(),
            [service.as_bytes(), b"!"].concat()
        );
    }
    finishes(networks, asks);
    assert_eq!(tower.did().len(), asked.len());
    tower.stop().0.unwrap();
    all_let_go(&cluster.fabric);
}

/// One link fails as it closes, once those over it have stopped, while a service on the other waits for its next request.
#[test]
fn a_link_that_does_not_close_ends_the_session_on_the_other() {
    let cables = ["copied", "copied-2"].map(|name| (name, "desk", "tower"));
    let cluster = Cluster::of(&["desk", "tower"], &cables);
    let devices = ["gpu", "cores", "more"].map(|name| cluster.device("tower", name));
    let (hears, ended) = hears();
    let copied = CopiedPair::on(&cluster.fabric, JacclPairCopied::new());
    let handle = Worker::on(cluster.host("tower"))
        .connecting(Breaks(copied, How::Closes("copied")))
        .serving_each(devices.iter().map(waits).collect())
        .on_session_ended(hears)
        .start(cluster.join())
        .unwrap();
    let tower = Started { handle, ended };

    let asked = [
        ("gpu", "one", "copied"),
        ("cores", "one", "copied"),
        ("more", "one", "copied-2"),
    ];
    let (networks, asks) = cluster.asks_over(&asked).unwrap();
    for asks in &asks {
        assert_eq!(said(asks, b"!").unwrap(), b"one!");
    }
    for asks in &asks[..2] {
        asks.stop(Some(soon())).unwrap();
    }
    let lost = networks.start().lost_by(soon()).expect("it is lost");
    assert!(lost.to_string().contains("out of glue"), "{lost}");
    drop((asks, networks));
    assert!(tower.lost().contains("out of glue"));
    tower.stop().0.unwrap();
}

/// What echoes as `one` on `device`.
fn waits(device: &Device<Cpu, InMemory>) -> Serves<Cpu, Echo<0>> {
    Serves::on(device, Echo::default())
}

/// What goes wrong as a network connects.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Wrong {
    /// The transport has no room for one more.
    Refused,
    /// Its kind panics.
    Panics,
    /// The kinds panic as they are cloned for it, on the thread that connects one network after another.
    PanicsOutside,
}

/// The kinds of a cluster, of which the network called `right` goes `wrong`, as long as something is said, and each network keeps `keeps` bytes of its
/// host's memory.
struct Odd {
    kinds: Three,
    wrong: Arc<Mutex<Option<Wrong>>>,
    keeps: u64,
    /// How often they were cloned: for the session, then for each network.
    cloned: Arc<AtomicUsize>,
}

impl Odd {
    fn of(cluster: &Cluster, wrong: Option<Wrong>, keeps: u64) -> Self {
        Self {
            kinds: cluster.kinds(),
            wrong: Arc::new(Mutex::new(wrong)),
            keeps,
            cloned: Arc::default(),
        }
    }

    fn wrong(&self) -> Option<Wrong> {
        *self.wrong.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl Clone for Odd {
    fn clone(&self) -> Self {
        let clones = self.cloned.fetch_add(1, Ordering::Relaxed);
        assert!(
            self.wrong() != Some(Wrong::PanicsOutside) || clones < 2,
            "no luck"
        );
        Self {
            kinds: self.kinds.clone(),
            wrong: Arc::clone(&self.wrong),
            keeps: self.keeps,
            cloned: Arc::clone(&self.cloned),
        }
    }
}

/// What ends such a network.
#[derive(Clone)]
struct Keeping(<Three as Connects>::Control, u64);

impl Control for Keeping {
    fn abort(&self, why: &str) {
        self.0.abort(why);
    }

    fn lost(&self) -> Option<rheon::Error> {
        self.0.lost()
    }

    fn keeps(&self) -> u64 {
        self.1
    }

    fn close(&self, until: Instant) -> Closed {
        self.0.close(until)
    }
}

impl Kinds for Odd {
    fn names() -> Vec<&'static str> {
        Three::names()
    }

    fn known(kind: &str) -> Option<Known> {
        Three::known(kind)
    }

    fn paths(kind: &str, wires: &Wires<'_>) -> Option<rheon_cluster::Result<Paths>> {
        <Three as Kinds>::paths(kind, wires)
    }
}

impl Connects for Odd {
    type Control = Keeping;

    fn control(&self, member: &Member) -> Keeping {
        Keeping(self.kinds.control(member), self.keeps)
    }

    fn forward(&self, member: &Member, control: &Keeping) -> Result<()> {
        self.kinds.forward(member, &control.0)
    }
}

impl ConnectsOn<Backend> for Odd {
    type Link = Link;

    fn connect(
        &self,
        member: &Member,
        control: &Keeping,
        backend: &Arc<Backend>,
    ) -> Result<Vec<Link>> {
        if member.wiring().name == "right" {
            match self.wrong() {
                Some(Wrong::Refused) => {
                    let full = io::Error::other("no queue pair is left");
                    return Err(rheon::Error::backend(full));
                }
                Some(Wrong::Panics) => panic!("no luck"),
                Some(Wrong::PanicsOutside) | None => {}
            }
        }
        self.kinds.connect(member, &control.0, backend)
    }
}

/// The first network is connected by then, and a thread has a link over it: that is let go of, and the worker goes on.
#[test]
fn a_network_that_does_not_connect_leaves_no_other_held() {
    let asked = [("gpu", "one", "left"), ("cores", "two", "right")];
    for wrong in [Wrong::Refused, Wrong::Panics] {
        let cluster = two_cables(["left", "right"]);
        let kinds = Odd::of(&cluster, Some(wrong), 0);
        let goes = Arc::clone(&kinds.wrong);
        let devices = ["gpu", "cores"].map(|name| cluster.device("tower", name));
        let (hears, ended) = hears();
        let handle = Worker::on(cluster.host("tower"))
            .connecting(kinds)
            .serving(&devices[0], Echo::<0>::default())
            .serving(&devices[1], Echo::<1>::default())
            .on_session_ended(hears)
            .start(cluster.join())
            .unwrap();
        let tower = Started { handle, ended };

        let lost = cluster.asks_over(&asked).map(drop).unwrap_err();
        assert!(lost.held.is_empty(), "{lost}");
        let lost = lost.to_string();
        let why = match wrong {
            Wrong::Refused => "network right: backend error: no queue pair is left",
            _ => "connecting or closing network right panicked",
        };
        assert!(lost.contains(why), "{lost}");
        assert!(tower.lost().contains(why));

        *goes.lock().unwrap() = None;
        goes_on(&cluster, tower, &asked);
    }
}

/// It panics outside a kind's own thread, while the first link's service waits: that goes, every host hears of the panic, and it is whoever waits for
/// the worker's.
#[test]
fn a_panic_between_two_networks_ends_the_worker() {
    let asked = [("gpu", "one", "left"), ("cores", "two", "right")];
    let cluster = two_cables(["left", "right"]);
    let kinds = Odd::of(&cluster, Some(Wrong::PanicsOutside), 0);
    let devices = ["gpu", "cores"].map(|name| cluster.device("tower", name));
    let (hears, _ended) = hears();
    let handle = Worker::on(cluster.host("tower"))
        .connecting(kinds)
        .serving(&devices[0], Echo::<0>::default())
        .serving(&devices[1], Echo::<1>::default())
        .on_session_ended(hears)
        .start(cluster.join())
        .unwrap();

    let lost = cluster.asks_over(&asked).map(drop).unwrap_err().to_string();
    assert!(lost.contains("connecting networks panicked"), "{lost}");
    let waits = move || panic::catch_unwind(AssertUnwindSafe(|| handle.wait()));
    let waited = on_thread(waits).recv_timeout(2 * SOON).expect("it ends");
    let panicked = waited.map(drop).unwrap_err();
    assert_eq!(panicked.downcast_ref(), Some(&"no luck"));
}

/// The desk goes once the first network is connected, while the tower waits for it over the second.
#[test]
fn a_leader_that_goes_as_networks_connect_leaves_the_worker_as_it_was() {
    let asked = [("gpu", "one", "left"), ("cores", "two", "right")];
    let cluster = two_cables(["left", "right"]);
    let tower = echoes(&cluster);
    let (start, desk, networks) = cluster.begins(&asked);
    let connecting = Connecting::of(start, cluster.kinds());
    let first = networks.into_iter().next().unwrap();
    let connected = connecting.stepwise(&desk, soon(), |steps| {
        let links = steps.connect(first, &Arc::new(Backend::new())).unwrap();
        links.len()
    });
    let (networks, links) = connected.unwrap();
    assert_eq!(links, 1);
    drop(networks);
    tower.lost();
    goes_on(&cluster, tower, &asked);
}

/// What each network keeps would fit alone.
#[test]
fn networks_are_held_to_their_hosts_memory_together() {
    let cluster = two_cables(["left", "right"]);
    drop(cluster.host("tower").clone().memory_gib(1));
    let kinds = Odd::of(&cluster, None, 600 << 20);
    let devices = ["gpu", "cores"].map(|name| cluster.device("tower", name));
    let (hears, ended) = hears();
    let handle = Worker::on(cluster.host("tower"))
        .connecting(kinds)
        .serving(&devices[0], Echo::<0>::default())
        .serving(&devices[1], Echo::<1>::default())
        .on_session_ended(hears)
        .start(cluster.join())
        .unwrap();
    let tower = Started { handle, ended };

    let asked = [("gpu", "one", "left"), ("cores", "two", "right")];
    // The desk may be connected by then, or not.
    let lost = match cluster.asks_over(&asked) {
        Ok((networks, _asks)) => {
            let lost = networks.start().lost_by(soon());
            lost.expect("it is lost").to_string()
        }
        Err(lost) => lost.to_string(),
    };
    for lost in [lost, tower.lost()] {
        assert!(lost.contains("host tower may use"), "{lost}");
    }
    goes_on(&cluster, tower, &asked[..1]);
}
