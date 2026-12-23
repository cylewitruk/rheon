//! Hosts and what connects them, in code: what they come to in plain data, and what is refused when it is used.

use std::{
    fmt::{self, Write as _},
    sync::{Arc, mpsc},
    thread,
};

use rheon_topology::{
    Cable, Cluster, Driver, Host, Local, Map, NetworkInterface, NetworkKind, Paths, Profile,
    Result, SharedLane, Switch, Value, Wires, description, json,
    testing::{self, Direct, FewestHops, Inside, MadeUp, Wire},
};

/// `result`'s failure, in words.
fn why<T>(result: Result<T>) -> String {
    result.map(drop).unwrap_err().to_string()
}

/// A host called `name` that describes itself: a device, and a port `left`.
fn own(name: &str) -> description::Host {
    let host = Host::local(name);
    host.device("gpu").driven_by(MadeUp(0)).host_memory();
    host.port("left").offers(Wire);
    host.description().unwrap()
}

/// A desk and its port `left`, cabled to a tower's; and the cluster of both.
fn pair() -> (Host<Local>, Cluster<impl rheon_topology::Networks>) {
    let desk = Host::local("desk");
    let left = desk.port("left").offers(Wire);
    let cable = Cable::between(left, Host::remote("tower").port("left"));
    (desk, Cluster::new().network(&Direct.over([&cable])))
}

/// What drives GPUs of several makers, by its index: cards, and GPUs that are part of a host.
struct Vulkan(u32);

impl Driver for Vulkan {
    const NAME: &'static str = "vulkan";

    fn options(&self) -> Map<String, Value> {
        Map::from_iter([("index".to_owned(), self.0.into())])
    }
}

/// Whose memory a device works in is its own to say, not its driver's; in either order.
#[test]
fn one_driver_has_devices_of_both_memories() {
    let tower = Host::local("tower");
    tower.device("built-in").driven_by(Vulkan(0)).host_memory();
    tower.device("card").own_memory_gib(6).driven_by(Vulkan(1));
    tower.device("other").driven_by(Vulkan(2)).own_memory();

    let written = serde_json::to_value(tower.description().unwrap()).unwrap();
    assert_eq!(
        written["devices"],
        json!({
            "built-in": { "backend": "vulkan", "memory": "host", "index": 0 },
            "card": { "backend": "vulkan", "own_memory_gib": 6.0, "index": 1 },
            "other": { "backend": "vulkan", "memory": "own", "index": 2 },
        })
    );
}

/// A driver, and an interface, that look at the host they are said of.
#[derive(Clone)]
struct Looks {
    at: Arc<Host<Local>>,
    seen: mpsc::Sender<String>,
}

impl Looks {
    fn look(&self) -> Map<String, Value> {
        self.seen.send(why(self.at.description())).unwrap();
        Map::new()
    }
}

impl Driver for Looks {
    const NAME: &'static str = "looks";

    fn options(&self) -> Map<String, Value> {
        self.look()
    }
}

impl NetworkInterface for Looks {
    const NAME: &'static str = "looks";

    fn open(self) -> Map<String, Value> {
        self.look()
    }
}

/// What a crate brings may ask the host that it is said of, which then doesn't have it yet.
#[test]
fn what_is_said_may_ask_its_host() {
    let desk = Arc::new(Host::local("desk"));
    let gpu = desk.device("gpu").host_memory();
    let (seen, told) = mpsc::channel();
    let looks = Looks {
        at: Arc::clone(&desk),
        seen,
    };
    drop(desk.port("left").offers(looks.clone()));
    drop(gpu.driven_by(looks));

    let says = r#"host "desk": nothing says what drives device "gpu""#;
    assert_eq!(told.iter().collect::<Vec<_>>(), [says; 2]);
    assert!(desk.description().is_ok());
}

/// Where things are written may ask their host too.
#[test]
fn what_is_written_doesnt_hold_its_host() {
    struct Asks<'a>(&'a Host<Local>, String);

    impl fmt::Write for Asks<'_> {
        fn write_str(&mut self, text: &str) -> fmt::Result {
            self.0.description().map_err(|_| fmt::Error)?;
            self.1.push_str(text);
            Ok(())
        }
    }

    let desk = Host::local("desk");
    let gpu = desk.device("gpu").driven_by(MadeUp(0)).host_memory();
    let internal = desk.disk("internal").at("/");
    let left = desk.port("left");
    let mut asks = Asks(&desk, String::new());
    write!(asks, "{desk:?} {gpu:?} {internal:?} {left:?}").unwrap();
    assert_eq!(
        asks.1,
        r#"Host("desk") Device("desk.gpu") Disk("desk.internal") Port("desk.left")"#
    );
}

/// A driver whose option is called as this.
struct Says(&'static str);

impl Driver for Says {
    const NAME: &'static str = "says";

    fn options(&self) -> Map<String, Value> {
        Map::from_iter([(self.0.to_owned(), 1.into())])
    }
}

/// An interface that is called as a key of a port's is.
struct Through;

impl NetworkInterface for Through {
    const NAME: &'static str = "through";
}

/// What a crate brings is written beside a device's or a port's own keys, so it can't be called as they are.
#[test]
fn a_name_that_a_file_has_for_something_else_is_refused() {
    for name in ["backend", "memory", "own_memory_gib"] {
        let desk = Host::local("desk");
        desk.device("gpu").driven_by(Says(name)).host_memory();
        assert_eq!(
            why(desk.description()),
            format!(r#"host "desk": an option of "says" is called "{name}", as a device's own"#)
        );
    }

    let desk = Host::local("desk");
    drop(desk.port("left").offers(Through));
    assert_eq!(
        why(desk.description()),
        r#"host "desk": an interface is called "through", as a port's own"#
    );
}

/// Ports put on each other's hosts' controllers, by two threads at once, wait for neither.
#[test]
fn crossed_controllers_are_refused_and_dont_wait() {
    for _ in 0..200 {
        let (a, b) = (Host::local("a"), Host::local("b"));
        let (on_a, on_b) = (a.controller("nhi"), b.controller("nhi"));
        let (left, right) = (a.port("left"), b.port("right"));
        thread::scope(|scope| {
            scope.spawn(|| drop(left.on(&on_b)));
            scope.spawn(|| drop(right.on(&on_a)));
        });
        assert!(why(a.description()).contains("a controller of another host, b.nhi"));
        assert!(why(b.description()).contains("a controller of another host, a.nhi"));
    }
}

/// A device keeps what drives it.
#[test]
fn a_device_has_its_driver() {
    let gpu = Host::local("desk")
        .device("gpu")
        .driven_by(MadeUp(3))
        .host_memory();
    assert_eq!(gpu.driver().0, 3);
}

/// A cluster's hosts are in the order that it first names them, whatever order they describe themselves in.
#[test]
fn hosts_keep_the_clusters_order() {
    let desk = Host::local("desk");
    let hosts = ["b", "a", "c"].map(Host::remote);
    let cables: Vec<_> = hosts
        .iter()
        .zip(["x", "y", "z"])
        .map(|(host, port)| Cable::between(desk.port(port).offers(Wire), host.port("left")))
        .collect();
    let star = Cluster::new().network(&FewestHops.over(&cables));

    let described = ["a", "b", "c"].map(own);
    let mut turned = described.clone();
    turned.reverse();
    let (one, other) = (star.topology(described), star.topology(turned));
    assert_eq!(one, other);
    let names: Vec<_> = one
        .unwrap()
        .hosts
        .into_iter()
        .map(|host| host.name)
        .collect();
    assert_eq!(names, ["desk", "b", "a", "c"]);
}

/// What is said of a host after a cluster was read is in none that was read before.
#[test]
fn a_cluster_is_read_as_it_is_then() {
    let (desk, cluster) = pair();
    let before = cluster.topology([own("tower")]).unwrap();
    desk.device("late").driven_by(MadeUp(1)).host_memory();
    let after = cluster.topology([own("tower")]).unwrap();
    assert!(before.hosts[0].devices.is_empty());
    assert!(after.hosts[0].devices.contains_key("late"));
}

/// Things of one name on two hosts are each their host's.
#[test]
fn hosts_dont_share_what_has_one_name() {
    let (desk, tower) = (Host::local("desk"), Host::local("tower"));
    desk.device("gpu").driven_by(MadeUp(0)).host_memory();
    tower.device("gpu").driven_by(MadeUp(1)).own_memory();
    let devices = [desk, tower].map(|host| host.description().unwrap().devices);
    assert_ne!(devices[0]["gpu"], devices[1]["gpu"]);
}

#[test]
fn what_a_host_says_twice_or_leaves_out_is_refused() {
    let refused = |say: &dyn Fn(&Host<Local>), says: &str| {
        let desk = Host::local("desk");
        say(&desk);
        assert_eq!(why(desk.description()), format!("host \"desk\": {says}"));
    };
    let two = |of: &str, name: &str| format!("two {of} named {name:?}");

    refused(
        &|desk| {
            for number in 0..2 {
                desk.device("gpu").driven_by(MadeUp(number)).host_memory();
            }
        },
        &two("devices", "gpu"),
    );
    refused(
        &|desk| drop([desk.port("left"), desk.port("left")]),
        &two("ports", "left"),
    );
    refused(
        &|desk| drop([desk.controller("nhi"), desk.controller("nhi")]),
        &two("controllers", "nhi"),
    );
    refused(
        &|desk| {
            for place in ["/", "/x"] {
                desk.disk("internal").at(place);
            }
        },
        &two("disks", "internal"),
    );
    refused(
        &|desk| {
            let docks = [SharedLane::new("dock"), SharedLane::new("dock")];
            drop(desk.port("left").through(&docks[0]));
            drop(desk.port("right").through(&docks[1]));
        },
        &two("shared lanes", "dock"),
    );

    refused(
        &|desk| drop(desk.device("gpu").host_memory()),
        r#"nothing says what drives device "gpu""#,
    );
    refused(
        &|desk| drop(desk.device("gpu").driven_by(MadeUp(0))),
        r#"nothing says whose memory device "gpu" works in"#,
    );
    refused(
        &|desk| drop(desk.disk("internal")),
        r#"nothing says where disk "internal" is mounted"#,
    );
    refused(
        &|desk| {
            let nhi = Host::local("tower").controller("nhi");
            drop(desk.port("left").on(&nhi));
        },
        r#"port "left" is on a controller of another host, tower.nhi"#,
    );
}

#[test]
fn hosts_that_cant_be_together_are_refused() {
    let (_, cluster) = pair();
    let cases = [
        (vec![], r#"nothing describes host "tower""#),
        (
            vec![own("tower"), own("tower")],
            r#"two hosts say that they are "tower""#,
        ),
        (
            vec![own("tower"), own("shelf")],
            r#"host "shelf" isn't in the cluster"#,
        ),
    ];
    for (others, says) in cases {
        assert_eq!(why(cluster.topology(others)), says);
    }

    let (desk, tower) = (Host::local("desk"), Host::local("tower"));
    let locals = Cluster::new().host(&desk).host(&tower);
    let says = r#"two local hosts, "desk" and "tower""#;
    assert_eq!(why(locals.topology([])), says);

    // Two values are two hosts, though both have one name. One is one, however often it is named.
    let again = Host::remote("desk");
    let twice = Cluster::new().host(&desk).host(&desk);
    assert_eq!(twice.topology([]).unwrap().hosts.len(), 1);
    assert_eq!(
        why(twice.host(&again).topology([])),
        r#"two hosts named "desk""#
    );
}

/// What is named of another host is held to what that host says of itself.
#[test]
fn another_host_has_what_is_named_of_it() {
    let refused = |name: &dyn Fn(&Host<rheon_topology::Remote>)| {
        let tower = Host::remote("tower");
        name(&tower);
        why(Cluster::new().host(&tower).topology([own("tower")]))
    };
    assert_eq!(
        refused(&|tower| drop(tower.device("card"))),
        r#"host "tower": it has no device "card", only ["gpu"]"#
    );
    assert_eq!(
        refused(&|tower| drop(tower.port("right"))),
        r#"host "tower": it has no port "right", only ["left"]"#
    );
    assert_eq!(
        refused(&|tower| drop([tower.port("left"), tower.port("left")])),
        r#"host "tower": two ports named "left""#
    );
}

/// A desk with ports `first` and `second`, each cabled to a tower's `one` and `two`, by the desk's names; and what the tower says.
fn twice_cabled() -> ([Cable; 2], description::Host) {
    let desk = Host::local("desk");
    let tower = Host::remote("tower");
    let own = Host::local("tower");
    let cables = [("first", "one"), ("second", "two")].map(|(here, there)| {
        own.port(there).offers(Wire);
        let left = desk.port(here).offers(Wire);
        Cable::between(left, tower.port(there)).named(here)
    });
    (cables, own.description().unwrap())
}

/// Costs of the two cables of [`twice_cabled`], which differ each way.
const COSTS: &str = r#"
[hosts.desk.ports]
first = { gbits_s = 8, delay_us = 1 }
second = { gbits_s = 8, delay_us = 5 }

[networks]
direct-2 = [{ between = ["tower", "desk"], ports = ["two", "second"], gbits_s = [4, 2], delay_us = [7, 3] }]

[hosts.tower.ports]
one = { gbits_s = [2, 8], delay_us = 2 }
"#;

/// Two cables between two hosts are for two networks, each over its own.
#[test]
fn a_second_cable_is_for_a_second_network() {
    let ([first, second], tower) = twice_cabled();
    let cluster = Cluster::new()
        .network(&Direct.over([&first]))
        .network(&Direct.over([&second]));
    let resolved = cluster.resolve([tower.clone()], &Profile::default());
    let resolved = resolved.unwrap();
    assert_eq!(
        [0, 1].map(|network| resolved.network(network)),
        ["direct", "direct-2"]
    );

    let leaves_by = resolved.pairs().iter().map(|pair| {
        let lanes = pair.paths[0].stages[0].iter();
        let names = lanes.map(|&lane| resolved.lanes()[lane].name.as_str());
        names.collect::<Vec<_>>()
    });
    assert_eq!(
        leaves_by.collect::<Vec<_>>(),
        [
            ["desk.first: out", "tower.one: in"],
            ["desk.second: out", "tower.two: in"],
        ]
    );

    // Each has its own cable's costs, whichever end they are written from. A message of 1 KiB takes 1,024 ns at 8 Gb/s.
    let priced = cluster
        .resolve([tower.clone()], &testing::read(COSTS))
        .unwrap();
    let times = priced.pairs().iter().map(|pair| {
        let paths = pair.paths.each_ref();
        paths.map(|path| path.alone(1 << 10, priced.lanes()).unwrap())
    });
    assert_eq!(
        times.collect::<Vec<_>>(),
        [
            [1_024 + 1_000, 4_096 + 2_000],
            [4_096 + 3_000, 2_048 + 7_000]
        ]
    );

    let one = Cluster::new().network(&Direct.over([&first, &second]).named("both"));
    assert_eq!(
        why(one.resolve([tower], &Profile::default())),
        r#"network "both": it joins "desk" and "tower" twice, by ["first", "one"] and ["second", "two"]: a second cable is for another network"#
    );
}

/// Cables into one switch join each other; two switches of one name are two.
#[test]
fn a_switch_joins_its_cables() {
    let desk = Host::local("desk");
    let hosts = ["a", "b"].map(Host::remote);
    let lan = Switch::new("lan");
    let mut cables = vec![Cable::into(&lan, desk.port("left").offers(Wire))];
    cables.extend(
        hosts
            .each_ref()
            .map(|host| Cable::into(&lan, host.port("left"))),
    );

    let described = ["a", "b"].map(own);
    let cluster = Cluster::new().network(&Direct.over(&cables));
    let resolved = cluster.resolve(described.clone(), &Profile::default());
    let pairs = resolved.unwrap();
    let pairs: Vec<_> = pairs.pairs().iter().map(|pair| pair.hosts).collect();
    assert_eq!(pairs, [[0, 1], [0, 2], [1, 2]]);

    let other = Cable::into(&Switch::new("lan"), desk.port("right").offers(Wire));
    let two = cluster.network(&Direct.over([&other]));
    assert_eq!(why(two.topology(described)), r#"two switches named "lan""#);
}

#[test]
fn two_cables_or_networks_of_one_name_are_refused() {
    let ([first, second], tower) = twice_cabled();
    let same = second.named("first");
    let cables = Cluster::new()
        .network(&Direct.over([&first]))
        .network(&Direct.over([&same]));
    assert_eq!(
        why(cables.topology([tower.clone()])),
        r#"two cables named "first""#
    );

    let mesh = Direct.over([&first]).named("mesh");
    let networks = Cluster::new().network(&mesh).network(&mesh);
    assert_eq!(
        why(networks.resolve([tower], &Profile::default())),
        r#"two networks named "mesh""#
    );
}

/// A kind that uses no ports joins the hosts it is told, each to each.
#[test]
fn a_network_without_ports_is_among_hosts() {
    let desk = Host::local("desk");
    let hosts = ["a", "b"].map(Host::remote);
    let network = Inside.among(&desk).and(&hosts[1]).and(&hosts[0]);
    let resolved = Cluster::new()
        .network(&network)
        .resolve(["a", "b"].map(own), &Profile::default())
        .unwrap();
    assert_eq!(resolved.on(0), [0, 1, 2]);
    assert_eq!(resolved.topology().networks[0].among, ["desk", "b", "a"]);
    assert_eq!(resolved.pairs().len(), 3);
    assert_eq!(resolved.joints(0)[0].ports, None);
}

/// An interface and a kind of a crate of one's own.
struct Fibre;

impl NetworkInterface for Fibre {
    const NAME: &'static str = "fibre";
}

/// It has something its transport is to be told, which its network keeps.
struct Ring {
    window: usize,
}

impl NetworkKind for Ring {
    const NAME: &'static str = "ring";

    type Interface = Fibre;

    fn paths(wires: &Wires<'_>) -> Result<Paths> {
        Direct::paths(wires)
    }
}

/// A port has to offer what the network over its cable uses; on this host and on another.
#[test]
fn a_port_offers_what_a_network_uses() {
    let run = |desk: bool, tower: bool| {
        let (here, own) = (Host::local("desk"), Host::local("tower"));
        let (mut left, right) = (
            here.port("left").offers(Wire),
            own.port("left").offers(Wire),
        );
        if desk {
            left = left.offers(Fibre);
        }
        if tower {
            drop(right.offers(Fibre));
        }
        let cable = Cable::between(left, Host::remote("tower").port("left"));
        let ring = Ring { window: 4 }.over([&cable]);
        assert_eq!(ring.kind().window, 4);
        Cluster::new()
            .network(&ring)
            .resolve([own.description()?], &Profile::default())
    };
    assert_eq!(run(true, true).unwrap().pairs().len(), 1);
    for (desk, tower, host) in [(false, true, "desk"), (true, false, "tower")] {
        assert_eq!(
            why(run(desk, tower)),
            format!(
                r#"network "ring": port "left" of host "{host}" doesn't offer "fibre", which "ring" uses"#
            )
        );
    }
}

/// A folder is on the disk mounted at the longest place that it is under.
#[test]
fn a_folder_is_on_the_disk_it_is_under() {
    let desk = Host::local("desk");
    desk.disk("internal").at("/");
    desk.disk("external").at("/Volumes/external");
    desk.disk("inner").at("/Volumes/external/inner");
    let desk = desk.description().unwrap();
    let on = |path: &str| desk.disk_of(path);
    assert_eq!(on("/models/glm"), Some("internal"));
    assert_eq!(on("/Volumes/external/glm"), Some("external"));
    assert_eq!(on("/Volumes/external/inner/glm"), Some("inner"));
    // A name that only begins alike is another folder.
    assert_eq!(on("/Volumes/external-2/glm"), Some("internal"));

    let only = Host::local("shelf");
    only.disk("external").at("/Volumes/external");
    assert_eq!(only.description().unwrap().disk_of("/models"), None);
}
