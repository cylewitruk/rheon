//! Networks that hosts connect once they have joined a leader, here on threads of one process: hosts join over loopback, given one address,
//! and their networks go over `jaccl-rs`'s in-process fabric.

#![cfg(all(unix, feature = "fake"))]

mod engine;
mod leading;

use std::{
    assert_matches,
    collections::BTreeMap,
    io::{self, Read as _},
    net::TcpListener,
    sync::{Arc, Barrier, atomic::Ordering, mpsc},
    thread,
    time::{Duration, Instant},
};

use jaccl_rs::{
    ChannelBuilder, ChannelOptions, Ready, SetupContext,
    fake::{Fabric, FakeLink},
};
use rheon::builder::network::{
    Connected, Connecting, Connects, ConnectsOn, Control, Either, FirstFailure, Linked, Member,
    StartError, Wiring,
};
use rheon_backend_cpu::Backend;
use rheon_cluster::{
    Forms, Host, Leg, Local, Network, NetworkKind, Paths, Profile, Resolved, Topology, Wires,
    description,
    join::{Join, Leading, Listen, Start},
};
use rheon_core::{Error, Result};
use rheon_transport::{Lands as _, Lengths, Request as _, Requests, Serves, ServesInPlace as _};
use rheon_transport_jaccl::{
    JacclPair, JacclPairCopied, JacclRouted, Link, Over, PairControl, PeerLink, Rdma, Returned,
    Zero, builder::OnFabric,
};
use serde_json::{Value, json};

/// How soon everything has to end.
const SOON: Duration = Duration::from_secs(20);

fn soon() -> Instant {
    Instant::now() + SOON
}

/// Every kind, on the fabric.
type Kinds = (Over<JacclRouted, OnFabric>, Over<JacclPair, OnFabric>);
type PairLink = Link<FakeLink, Zero<Backend, FakeLink>, Returned<FakeLink>>;
type AnyLink = Either<PeerLink<FakeLink>, PairLink>;

fn kinds(fabric: &Arc<Fabric>) -> Kinds {
    tuned(fabric, (JacclRouted::new(), JacclPair::new()))
}

/// The same, tuned as `routed` and `pair` are.
fn tuned(fabric: &Arc<Fabric>, (routed, pair): (JacclRouted, JacclPair)) -> Kinds {
    let on = || OnFabric(Arc::clone(fabric));
    (Over::new(routed, on()), Over::new(pair, on()))
}

/// A pair whose replies are copied, as a kind of its own: one that a tuple may have beside [`JacclPair`].
#[derive(Clone)]
struct CopiedPair(Copied);

impl CopiedPair {
    fn on(fabric: &Arc<Fabric>, pair: JacclPairCopied) -> Self {
        Self(Over::new(pair, OnFabric(Arc::clone(fabric))))
    }
}

impl NetworkKind for CopiedPair {
    const NAME: &'static str = "copied-pair";
    const FORMS: Forms = JacclPairCopied::FORMS;
    type Interface = Rdma;

    /// It carries less than the others.
    fn paths(wires: &Wires<'_>) -> rheon_cluster::Result<Paths> {
        let mut paths = JacclPairCopied::paths(wires)?;
        paths.limits.largest = Some(64 << 20);
        Ok(paths)
    }
}

impl Connects for CopiedPair {
    type Control = PairControl<FakeLink>;

    fn control(&self, member: &Member) -> PairControl<FakeLink> {
        self.0.control(member)
    }

    fn forward(&self, member: &Member, control: &PairControl<FakeLink>) -> Result<()> {
        self.0.forward(member, control)
    }
}

impl ConnectsOn<Backend> for CopiedPair {
    type Link = <Copied as ConnectsOn<Backend>>::Link;

    fn connect(
        &self,
        member: &Member,
        control: &PairControl<FakeLink>,
        backend: &Arc<Backend>,
    ) -> Result<Vec<Self::Link>> {
        self.0.connect(member, control, backend)
    }
}

/// Cables between two of `names`, each for a network of its name: `(network, from, to)`. A network whose name begins with `set` is a routed
/// set, one whose name begins with `copied` a pair of [`CopiedPair`]'s, any other a pair.
fn cabled(names: &[&str], cables: &[(&str, &str, &str)]) -> Vec<description::Host> {
    let hosts = joined_up(names, cables);
    let described = hosts.iter().map(|host| host.description().unwrap());
    described
        .map(|host| {
            host.connecting::<(JacclRouted, JacclPair, CopiedPair)>()
                .unwrap()
        })
        .collect()
}

/// The hosts `names` themselves, with those cables.
fn joined_up(names: &[&str], cables: &[(&str, &str, &str)]) -> Vec<Host<Local>> {
    let hosts: Vec<_> = names
        .iter()
        .map(|name| Host::<Local>::local(*name))
        .collect();
    for (at, (network, from, to)) in cables.iter().enumerate() {
        for (own, other) in [(from, to), (to, from)] {
            let place = names.iter().position(|name| name == own).unwrap();
            let of_its_name = Network::new().named(*network);
            let of_its_name = if network.starts_with("set") {
                of_its_name.of::<JacclRouted>()
            } else if network.starts_with("copied") {
                of_its_name.of::<CopiedPair>()
            } else {
                of_its_name.of::<JacclPair>()
            };
            let port = format!("p{at}");
            let rdma = Rdma::device(format!("rdma_{own}_{at}"));
            let port = hosts[place]
                .port(port.as_str())
                .offers_for(&of_its_name, rdma);
            port.leads_to(Host::remote(*other).port(format!("p{at}")));
        }
    }
    hosts
}

/// `from` asking `to` over the network `name`.
fn leg(resolved: &Resolved, (name, from, to): (&str, &str, &str)) -> Leg {
    let network = resolved
        .networks()
        .iter()
        .position(|network| network.name == name);
    let [from, to] = [from, to].map(|host| resolved.host(host).unwrap());
    let pair = resolved
        .pairs()
        .iter()
        .position(|pair| Some(pair.network) == network && pair.across(from) == Some(to));
    let pair = pair.unwrap();
    Leg { pair, from, to }
}

/// What comes of each host's `work`, by its name, which has to be soon: `hosts` join, the first leading, and each is told the networks that
/// `asks` need: `(network, who asks, whom)`.
fn on_each<T: Send + 'static>(
    hosts: Vec<description::Host>,
    asks: &[(&str, &str, &str)],
    work: impl Fn(Start, &description::Host, Vec<Wiring>) -> T + Send + Sync + 'static,
) -> BTreeMap<String, T> {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let at = listener.local_addr().unwrap().to_string();
    let names: Vec<_> = hosts.iter().map(|host| host.name.clone()).collect();
    let (sends, answers) = mpsc::channel();
    let work = Arc::new(work);
    // Any of them may give up once all have heard which networks there are.
    let ready = Arc::new(Barrier::new(hosts.len()));

    let mut hosts = hosts.into_iter();
    let desk = hosts.next().unwrap();
    for own in hosts {
        let (at, sends, work, leader) = (
            at.clone(),
            sends.clone(),
            Arc::clone(&work),
            desk.name.clone(),
        );
        let ready = Arc::clone(&ready);
        thread::spawn(move || {
            let start = Join::to(at)
                .start(&own, &Value::Null, Some(soon()))
                .unwrap();
            let wirings = start.hear(&leader, soon()).unwrap();
            let wirings = serde_json::from_value(wirings).unwrap();
            ready.wait();
            drop(sends.send((own.name.clone(), work(start, &own, wirings))));
        });
    }

    let others = names[1..].to_vec();
    let Leading {
        start, topology, ..
    } = Listen::on(listener)
        .gather(desk.clone(), others.clone(), soon())
        .unwrap();
    let wirings = wired(&topology, asks);
    for other in &others {
        start.tell(other, json!(wirings)).unwrap();
    }
    thread::spawn(move || {
        ready.wait();
        drop(sends.send((desk.name.clone(), work(start, &desk, wirings))));
    });

    let each = names
        .iter()
        .map(|_| answers.recv_timeout(2 * SOON).expect("a host doesn't end"));
    each.collect()
}

fn wired(topology: &Topology, asks: &[(&str, &str, &str)]) -> Vec<Wiring> {
    let resolved = topology.resolve::<(JacclRouted, JacclPair, CopiedPair)>(&Profile::default());
    let resolved = resolved.unwrap();
    Wiring::of(&resolved, asks.iter().map(|&asks| leg(&resolved, asks)))
}

/// One exchange over `link`, which says who asked and who answered, this host being `own`.
fn exchange<L: Requests + Serves>(link: &L, own: &str, asks: bool) -> String {
    if asks {
        let ticket = link.submit(7, own.as_bytes(), 64, Some(soon())).unwrap();
        let mut reply = [0; 64];
        let len = link.wait(ticket, &mut reply, Some(soon())).unwrap();
        return String::from_utf8(reply[..len].to_vec()).unwrap();
    }
    let request = link.next(Some(soon())).unwrap().unwrap();
    let said = format!("{} asked {own}", String::from_utf8_lossy(request.bytes()));
    link.reply(request, said.as_bytes()).unwrap();
    said
}

/// Exchanges over every link at once, then closes them, the last first.
fn use_all(own: &str, links: Vec<Linked<AnyLink>>) -> Vec<(String, String)> {
    let said = thread::scope(|scope| {
        let each: Vec<_> = (links.iter())
            .map(|linked| {
                scope.spawn(|| {
                    let said = match linked.link.link() {
                        Either::First(link) => exchange(link, own, linked.asks),
                        Either::Second(link) => exchange(link, own, linked.asks),
                    };
                    (linked.network.clone(), said)
                })
            })
            .collect();
        each.into_iter().map(|each| each.join().unwrap()).collect()
    });
    for linked in links.into_iter().rev() {
        match linked.link.into_link() {
            Either::First(link) => link.close(Some(soon())).unwrap(),
            Either::Second(link) => link.close(Some(soon())).unwrap(),
        }
    }
    said
}

/// Waits until nothing of `fabric` is open any more.
fn all_let_go(fabric: &Fabric) {
    let until = soon();
    while fabric.live_links() > 0 {
        assert!(
            Instant::now() < until,
            "{} links are open",
            fabric.live_links()
        );
        thread::sleep(Duration::from_millis(1));
    }
}

const THREE: [&str; 3] = ["desk", "tower", "shelf"];
/// Two routed sets along a line of three hosts, and a pair at each of its cables.
const CABLES: [(&str, &str, &str); 6] = [
    ("set one", "desk", "tower"),
    ("set one", "tower", "shelf"),
    ("set two", "desk", "tower"),
    ("set two", "tower", "shelf"),
    ("left", "desk", "tower"),
    ("right", "tower", "shelf"),
];
/// The tower passes on over one set what it serves itself over the other, and meets the shelf without the desk.
const ASKS: [(&str, &str, &str); 4] = [
    ("set one", "desk", "shelf"),
    ("set two", "desk", "tower"),
    ("left", "desk", "tower"),
    ("right", "tower", "shelf"),
];

/// The first host of each network says what its hosts have to have in common, so they may be tuned apart.
#[test]
fn sets_and_pairs_are_connected_at_once_from_one_address() {
    // The first host of every set, and the others.
    for measures in [true, false] {
        connected_at_once(measures);
    }
}

/// Every set is measured if the desk, its first host, `measures`, the others being told the contrary.
fn connected_at_once(measures: bool) {
    let fabric = Arc::new(Fabric::default());
    let on = Arc::clone(&fabric);
    let said = on_each(
        cabled(&THREE, &CABLES),
        &ASKS,
        move |start, own, wirings| {
            // As much as either kind carries, which every host is told.
            assert!(
                wirings
                    .iter()
                    .all(|wiring| wiring.largest == Some(256 << 20))
            );
            let routed = if (own.name == "desk") == measures {
                JacclRouted::new().measured()
            } else {
                JacclRouted::new()
            };
            let pair = match own.name.as_str() {
                "shelf" => JacclPair::new().without_small_link(),
                _ => JacclPair::new(),
            };
            let connecting = Connecting::of(start, tuned(&on, (routed, pair)));
            let connected = connecting.connect(own, wirings, &Arc::new(Backend::new()), soon());
            let Connected { networks, links } = connected.unwrap();
            for linked in &links {
                if let Either::First(link) = linked.link.link() {
                    assert_eq!(link.measured().is_some(), measures, "{}", own.name);
                }
            }

            let said = use_all(&own.name, links);
            networks.finish(soon()).unwrap();
            said
        },
    );

    let said = |host: &str| -> Vec<_> {
        let said = said[host].iter();
        said.map(|(network, said)| (network.as_str(), said.as_str()))
            .collect()
    };
    assert_eq!(
        said("desk"),
        [
            ("set one", "desk asked shelf"),
            ("set two", "desk asked tower"),
            ("left", "desk asked tower"),
        ]
    );
    assert_eq!(
        said("tower"),
        [
            ("set two", "desk asked tower"),
            ("left", "desk asked tower"),
            ("right", "tower asked shelf"),
        ]
    );
    assert_eq!(
        said("shelf"),
        [
            ("set one", "desk asked shelf"),
            ("right", "tower asked shelf")
        ]
    );
    all_let_go(&fabric);
}

/// Each end counts its own slots, and the other's as far as it may send into them, however either end is tuned.
#[test]
fn a_host_knows_what_its_networks_keep_of_its_memory() {
    let fabric = Arc::new(Fabric::default());
    let on = Arc::clone(&fabric);
    let cables = [("set", "desk", "tower"), ("left", "desk", "tower")];
    let keeps = on_each(
        cabled(&["desk", "tower"], &cables),
        &cables,
        move |start, own, wirings| {
            let desk = own.name == "desk";
            // The pair's are the desk's, its first host.
            let kinds = if desk {
                let pair = JacclPair::new()
                    .with_large_frames(20)
                    .with_small_frames(6, 10);
                (JacclRouted::new(), pair)
            } else {
                let pair = JacclPair::new().without_small_link();
                (JacclRouted::new().frames(100), pair)
            };
            let connecting = Connecting::of(start, tuned(&on, kinds));
            let connected = connecting.connect(own, wirings, &Arc::new(Backend::new()), soon());
            let Connected { networks, links } = connected.unwrap();
            let keeps = networks.keeps();
            use_all(&own.name, links);
            networks.finish(soon()).unwrap();
            keeps
        },
    );

    // Frames that a channel may have posted one way; the pair's channel for everything, both ways.
    let (posted, large) = (1023, 2 * 31 * 20);
    let set = |own: u64| 2 * posted + own + posted;
    // The small channel receives in an arena of 32 slots; the end that asks has four parts of a request's length to send from too.
    let desk = set(32 * 17) + large + 32 * 10 + 31 * 6;
    let tower = set(10 * 100) + large + 32 * 6 + 31 * 10;
    let parts = keeps["desk"] - desk * 4096;
    assert!((4 * 5 * 4096..=4 * 7 * 4096).contains(&parts), "{parts}");
    assert_eq!(keeps["tower"], tower * 4096);
    all_let_go(&fabric);
}

/// A host in the middle of a set, which has no device.
#[test]
fn a_host_that_only_passes_on_needs_no_device() {
    let fabric = Arc::new(Fabric::default());
    let on = Arc::clone(&fabric);
    let said = on_each(
        cabled(&THREE, &CABLES[..2]),
        &ASKS[..1],
        move |start, own, wirings| {
            let connecting = Connecting::of(start, kinds(&on));
            if own.name == "tower" {
                let networks = connecting.forward(own, wirings, soon()).unwrap();
                networks.finish(soon()).unwrap();
                return Vec::new();
            }
            let connected = connecting.connect(own, wirings, &Arc::new(Backend::new()), soon());
            let Connected { networks, links } = connected.unwrap();
            let said = use_all(&own.name, links);
            networks.finish(soon()).unwrap();
            said
        },
    );
    assert_eq!(
        said["desk"],
        [("set one".into(), "desk asked shelf".into())]
    );
    assert_eq!(said["shelf"], said["desk"]);
    all_let_go(&fabric);
}

/// A pair whose end here sets up one channel, and then fails.
#[derive(Clone)]
struct OneChannel(Arc<Fabric>);

impl NetworkKind for OneChannel {
    const NAME: &'static str = JacclPair::NAME;
    const FORMS: Forms = JacclPair::FORMS;
    type Interface = Rdma;

    fn paths(wires: &Wires<'_>) -> rheon_cluster::Result<Paths> {
        JacclPair::paths(wires)
    }
}

/// The kind whose place it takes.
type Copied = Over<JacclPairCopied, OnFabric>;

impl Connects for OneChannel {
    type Control = PairControl<FakeLink>;

    fn control(&self, member: &Member) -> PairControl<FakeLink> {
        Copied::new(JacclPairCopied::new(), OnFabric(Arc::clone(&self.0))).control(member)
    }

    fn forward(&self, _: &Member, _: &PairControl<FakeLink>) -> Result<()> {
        unreachable!("both hosts of a pair talk")
    }
}

impl ConnectsOn<Backend> for OneChannel {
    type Link = ();

    fn connect(
        &self,
        member: &Member,
        _: &PairControl<FakeLink>,
        _: &Arc<Backend>,
    ) -> Result<Vec<()>> {
        let mut stream = member.stream(0, "large")?;
        // The slots, which it doesn't look at.
        stream.read_exact(&mut [0; 24]).map_err(Error::link_lost)?;
        let options = ChannelOptions {
            max_recv_payload: 1 << 20,
            recv_slot_bytes: Some(4096),
            ..ChannelOptions::default()
        };
        let channel = ChannelBuilder::new("rdma", options)
            .local_id(1)
            .expect_peer(0)
            .connect(
                &mut self.0.backend(),
                Ready(stream),
                &SetupContext::new(Some(member.until()), None),
            )
            .map_err(Error::link_lost)?;
        // As a kind has to, before the first one goes.
        channel.abort_handle().abort("no second channel");
        Err(Error::link_lost(io::Error::other("no second channel")))
    }
}

/// The other end lets go of the first channel too, soon, and hears which host failed and why.
#[test]
fn a_second_channel_that_fails_ends_the_first() {
    let fabric = Arc::new(Fabric::default());
    let on = Arc::clone(&fabric);
    let hosts = cabled(&["desk", "tower"], &[("left", "desk", "tower")]);
    let ended = on_each(
        hosts,
        &[("left", "desk", "tower")],
        move |start, own, wirings| {
            let backend = Arc::new(Backend::new());
            if own.name == "tower" {
                let connecting = Connecting::of(start, OneChannel(Arc::clone(&on)));
                return connecting.connect(own, wirings, &backend, soon()).err();
            }
            let pair = Over::new(JacclPairCopied::new(), OnFabric(Arc::clone(&on)));
            let connecting = Connecting::of(start, pair);
            connecting.connect(own, wirings, &backend, soon()).err()
        },
    );

    let ended = |host: &str| ended[host].as_ref().expect("it fails");
    assert_matches!(&ended("tower").why, FirstFailure::Network { network, source }
        if network == "left" && source.to_string().contains("no second channel"));
    let desk = ended("desk");
    assert!(
        desk.why.to_string().contains("no second channel"),
        "{desk:?}"
    );
    assert!(
        desk.held.is_empty() && ended("tower").held.is_empty(),
        "{desk:?}"
    );
    all_let_go(&fabric);
}

/// A routed set whose end here hears where the first host listens, tries to listen there too, says what `came` of it, and gives up.
#[derive(Clone)]
struct ListensThereToo {
    on: Arc<Fabric>,
    came: mpsc::Sender<io::Result<TcpListener>>,
}

/// The kind whose place it takes.
type OnFabricRouted = Over<JacclRouted, OnFabric>;

impl NetworkKind for ListensThereToo {
    const NAME: &'static str = JacclRouted::NAME;
    const FORMS: Forms = JacclRouted::FORMS;
    type Interface = Rdma;

    fn paths(wires: &Wires<'_>) -> rheon_cluster::Result<Paths> {
        JacclRouted::paths(wires)
    }
}

impl Connects for ListensThereToo {
    type Control = <OnFabricRouted as Connects>::Control;

    fn control(&self, member: &Member) -> Self::Control {
        OnFabricRouted::new(JacclRouted::new(), OnFabric(Arc::clone(&self.on))).control(member)
    }

    fn forward(&self, _: &Member, _: &Self::Control) -> Result<()> {
        unreachable!("both hosts of the set talk")
    }
}

impl ConnectsOn<Backend> for ListensThereToo {
    type Link = ();

    fn connect(&self, member: &Member, _: &Self::Control, _: &Arc<Backend>) -> Result<Vec<()>> {
        // The set's generation, the port, and whether it is measured.
        let mut stream = member.stream(0, "coordinator")?;
        let mut says = [[0; 8]; 3];
        for number in &mut says {
            stream.read_exact(number).map_err(Error::link_lost)?;
        }
        let port = u16::try_from(u64::from_le_bytes(says[1])).map_err(Error::link_lost)?;

        let at = (stream.peer_addr().map_err(Error::link_lost)?.ip(), port);
        drop(self.came.send(TcpListener::bind(at)));
        Err(Error::link_lost(io::Error::other("it only looks")))
    }
}

/// Else a program that binds the port by its number would take what the set's hosts say to the first one, and reset it.
#[test]
fn nobody_else_can_listen_where_a_set_meets() {
    let fabric = Arc::new(Fabric::default());
    let on = Arc::clone(&fabric);
    let cables = [("set", "desk", "tower")];
    let came = on_each(
        cabled(&["desk", "tower"], &cables),
        &cables,
        move |start, own, wirings| {
            let backend = Arc::new(Backend::new());
            if own.name == "desk" {
                let connecting = Connecting::of(start, kinds(&on));
                let connected = connecting.connect(own, wirings, &backend, soon());
                assert!(connected.is_err());
                return None;
            }

            let (sends, came) = mpsc::channel();
            let kind = ListensThereToo {
                on: Arc::clone(&on),
                came: sends,
            };
            let connected = Connecting::of(start, kind).connect(own, wirings, &backend, soon());
            assert!(connected.is_err());
            came.recv().ok()
        },
    );

    let came = came["tower"].as_ref().expect("it heard where");
    assert_matches!(came, Err(error) if error.kind() == io::ErrorKind::AddrInUse);
    all_let_go(&fabric);
}

/// One host gives up after longer and longer, so at every point of connecting two sets and two pairs, and once they are connected.
#[test]
fn whenever_a_host_gives_up_every_host_ends() {
    for round in 0..24 {
        let fabric = Arc::new(Fabric::default());
        let on = Arc::clone(&fabric);
        let ended = on_each(
            cabled(&THREE, &CABLES),
            &ASKS,
            move |start, own, wirings| {
                let connecting = Connecting::of(start, kinds(&on));
                let handle = connecting.handle();
                let gives_up = own.name == THREE[round % 3];
                let giving_up = thread::spawn(move || {
                    if gives_up {
                        thread::sleep(Duration::from_millis(2 * round as u64));
                        handle.abort("enough");
                    }
                });
                let connected = connecting.connect(own, wirings, &Arc::new(Backend::new()), soon());
                // One that was connected before hears of it then.
                let ended = connected.and_then(|Connected { networks, links }| {
                    assert!(networks.start().lost_by(soon()).is_some());
                    drop(links);
                    networks.finish(soon())
                });
                giving_up.join().unwrap();
                ended.expect_err("somebody gave up")
            },
        );
        for (host, StartError { why, held }) in &ended {
            assert!(held.is_empty(), "round {round}: {host} holds {held:?}");
            if host == THREE[round % 3] {
                assert!(why.to_string().contains("enough"), "round {round}: {why}");
            }
        }
        all_let_go(&fabric);
    }
}

/// A link that is still held keeps its network, whose name the host is told, until it goes.
#[test]
fn a_link_that_is_held_is_named_by_its_network() {
    let fabric = Arc::new(Fabric::default());
    let on = Arc::clone(&fabric);
    let cables = [("left", "desk", "tower"), ("set", "desk", "tower")];
    let hosts = cabled(&["desk", "tower"], &cables);
    let held = on_each(hosts, &cables, move |start, own, wirings| {
        let connecting = Connecting::of(start, kinds(&on));
        let connected = connecting.connect(own, wirings, &Arc::new(Backend::new()), soon());
        let Connected { networks, links } = connected.unwrap();
        let ended = networks.finish(Instant::now() + Duration::from_millis(200));
        drop(links);
        ended.expect_err("its links are held").held
    });
    // The order of the networks is that of the first one's ports.
    assert_eq!(held["desk"], ["left", "set"]);
    assert_eq!(held["tower"], held["desk"]);
    all_let_go(&fabric);
}

/// A request of 16 bytes, and its reply.
const LENGTHS: Lengths = Lengths {
    request: 16,
    reply: 32,
    value: 4,
};

/// Replies land in the asking host's memory, and requests are read where they landed, over a pair that its network holds; also if the other
/// end copies both.
#[test]
fn replies_land_over_a_pair_that_its_network_holds() {
    for copies in [false, true] {
        let fabric = Arc::new(Fabric::default());
        let on = Arc::clone(&fabric);
        let hosts = cabled(&["desk", "tower"], &[("left", "desk", "tower")]);
        let in_place = on_each(
            hosts,
            &[("left", "desk", "tower")],
            move |start, own, wirings| {
                let backend = Arc::new(Backend::new());
                let opens = OnFabric(Arc::clone(&on));
                if own.name == "tower" && copies {
                    let kind = Over::new(JacclPairCopied::new(), opens);
                    let connected = Connecting::of(start, kind);
                    let connected = connected.connect(own, wirings, &backend, soon()).unwrap();
                    return serve_one(connected, |_, _| false, |link| link.close(Some(soon())));
                }

                let connected = Connecting::of(start, Over::new(JacclPair::new(), opens));
                let connected = connected.connect(own, wirings, &backend, soon()).unwrap();
                if own.name == "tower" {
                    let in_place =
                        |link: &PairLink, request: &_| link.in_place(request, 0..16).is_some();
                    return serve_one(connected, in_place, |link| link.close(Some(soon())));
                }

                let Connected {
                    networks,
                    mut links,
                } = connected;
                let link = links.remove(0).link.into_link();
                let pack = |into: &mut [u8]| {
                    into.fill(3);
                    Ok(())
                };
                let sent = link.submit_landing(7, LENGTHS, pack, Some(soon())).unwrap();
                let (landing, placed) = sent.expect("there is room");
                link.wait_landed(landing, Some(soon()), || {}, |error| error)
                    .unwrap();
                let landed = link.counts().unwrap().landed.load(Ordering::Relaxed) == 1;
                drop(placed);
                link.close(Some(soon())).unwrap();
                networks.finish(soon()).unwrap();
                landed
            },
        );
        assert!(in_place["desk"], "its reply landed");
        assert_eq!(in_place["tower"], !copies);
        all_let_go(&fabric);
    }
}

/// Answers one request over the one link of `connected`, then closes that and ends the start; whether `in_place` says that it was read where
/// it landed.
fn serve_one<L: Serves, C: Control>(
    connected: Connected<L, C>,
    in_place: impl FnOnce(&L, &L::Request) -> bool,
    close: impl FnOnce(L) -> Result<()>,
) -> bool {
    let Connected {
        networks,
        mut links,
    } = connected;
    let link = links.remove(0).link.into_link();
    let request = link.next(Some(soon())).unwrap().unwrap();
    assert_eq!(request.bytes(), [3; 16]);
    let in_place = in_place(&link, &request);
    link.reply(request, &[4; 32]).unwrap();
    close(link).unwrap();
    networks.finish(soon()).unwrap();
    in_place
}
