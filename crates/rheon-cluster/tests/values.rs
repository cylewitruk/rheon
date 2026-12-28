//! Hosts in code: what they come to in plain data, and what is refused when one is used.

use std::{
    fmt::{self, Write as _},
    sync::{Arc, mpsc},
    thread,
};

use rheon_cluster::{
    Driver, Forms, Host, Kinds, Known, Local, Map, Network, NetworkInterface, NetworkKind, Paths,
    Profile, Remote, Result, SharedLane, Switch, Topology, Value, Wires,
    description::{self, To},
    json,
    testing::{Apart, Direct, FewestHops, Inside, MadeUp, Socket, Wire},
};

/// `result`'s failure, in words.
fn why<T>(result: Result<T>) -> String {
    result.map(drop).unwrap_err().to_string()
}

/// What drives GPUs of several makers, by its index: cards, and GPUs that are part of a host.
struct Vulkan(u32);

impl Driver for Vulkan {
    const NAME: &'static str = "vulkan";

    fn options(&self) -> Map<String, Value> {
        Map::from_iter([("index".to_owned(), self.0.into())])
    }
}

/// Whose memory a device works in is its own to say, not its driver's.
#[test]
fn one_driver_has_devices_of_both_memories() {
    let tower = Host::local("tower");
    tower.device(Vulkan(0)).named("built-in").host_memory();
    tower.device(Vulkan(1)).named("card").own_memory_gib(6);
    tower.device(Vulkan(2)).named("other").own_memory();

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
    seen: mpsc::Sender<usize>,
}

impl Looks {
    fn look(&self) -> Map<String, Value> {
        let host = self.at.description().unwrap();
        let has = host.devices.len() + host.ports.len();
        self.seen.send(has).unwrap();
        Map::new()
    }
}

impl Driver for Looks {
    const NAME: &'static str = "looks";

    fn label(&self) -> String {
        self.look();
        "driver".into()
    }

    fn options(&self) -> Map<String, Value> {
        self.look()
    }
}

impl NetworkInterface for Looks {
    const NAME: &'static str = "looks";

    fn label(&self) -> String {
        self.look();
        "interface".into()
    }

    fn open(self) -> Map<String, Value> {
        self.look()
    }
}

/// What a crate brings may ask the host that it is said of, which then doesn't have it yet.
#[test]
fn what_is_said_may_ask_its_host() {
    let desk = Arc::new(Host::local("desk"));
    let (seen, told) = mpsc::channel();
    let looks = Looks {
        at: Arc::clone(&desk),
        seen,
    };
    drop(desk.port(looks.clone()));
    desk.device(looks).host_memory();

    // The port's name and what opens it, then the device's name and its options.
    assert_eq!(told.iter().collect::<Vec<_>>(), [0, 0, 1, 1]);
    let desk = desk.description().unwrap();
    assert!(desk.ports.contains_key("interface") && desk.devices.contains_key("driver"));
}

/// So may what a name is made of.
#[test]
fn a_name_may_ask_the_host_that_it_is_for() {
    struct Asks(Host<Remote>);

    impl From<Asks> for String {
        fn from(Asks(host): Asks) -> Self {
            host.name()
        }
    }

    let tower = Host::remote("tower");
    assert_eq!(tower.device(Asks(tower.clone())).name(), "tower");
    let port = tower.port(Asks(tower.clone()));
    assert_eq!(format!("{port:?}"), r#"Port("tower.tower")"#);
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
    let gpu = desk.device(MadeUp(0)).named("gpu").host_memory();
    let internal = desk.disk("/").named("internal");
    let left = desk.port(Wire).named("left");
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

/// An interface that is opened by a key that says what it is for.
struct Opens(&'static str);

impl NetworkInterface for Opens {
    const NAME: &'static str = "opens";

    fn open(self) -> Map<String, Value> {
        Map::from_iter([(self.0.to_owned(), 1.into())])
    }
}

/// What a crate brings is written beside a device's or a port's own keys, so it can't be called as they are.
#[test]
fn a_name_that_a_file_has_for_something_else_is_refused() {
    for name in ["backend", "memory", "own_memory_gib"] {
        let desk = Host::local("desk");
        desk.device(Says(name)).named("gpu").host_memory();
        assert_eq!(
            why(desk.description()),
            format!(r#"host "desk": an option of "says" is called "{name}", as a device's own"#)
        );
    }

    let desk = Host::local("desk");
    drop(desk.port(Through).named("left"));
    assert_eq!(
        why(desk.description()),
        r#"host "desk": an interface is called "through", which isn't a name for one"#
    );

    for name in ["network", "kind"] {
        let desk = Host::local("desk");
        desk.port(Opens(name)).named("left");
        assert_eq!(
            why(desk.description()),
            format!(r#"host "desk": "opens" is opened by "{name}", which says what it is for"#)
        );
    }
}

/// Ports put on each other's hosts' controllers, by two threads at once, wait for neither.
#[test]
fn crossed_controllers_are_refused_and_dont_wait() {
    for _ in 0..200 {
        let (a, b) = (Host::local("a"), Host::local("b"));
        let (on_a, on_b) = (a.controller("nhi"), b.controller("nhi"));
        let (left, right) = (a.port(Wire), b.port(Wire));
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
        .device(MadeUp(3))
        .named("gpu")
        .host_memory();
    assert_eq!(gpu.driver().0, 3);
}

/// A port says what it leads to, before or after what else it offers; and what that is for, where it isn't left to be found.
#[test]
fn a_port_says_what_it_leads_to() {
    let desk = Host::local("desk");
    let tower = Host::remote("tower");
    desk.port(Wire).named("1").leads_to(&tower);
    desk.port(Wire)
        .named("2")
        .leads_to(tower.port("left"))
        .offers(Socket);
    desk.port(Wire).named("3").leads_to(&Switch::new("lan"));
    let fast = Network::new().named("fast");
    desk.port_for(&fast.clone().of::<Direct>(), Wire).named("4");
    desk.port_for(&fast, Wire)
        .named("5")
        .offers_for(&Network::new().of::<Apart>(), Socket);

    let written = serde_json::to_value(desk.description().unwrap()).unwrap();
    assert_eq!(
        written["ports"],
        json!({
            "1": { "to": "tower", "wire": {} },
            "2": { "to": { "host": "tower", "port": "left" }, "wire": {}, "socket": {} },
            "3": { "to": { "switch": "lan" }, "wire": {} },
            "4": { "wire": { "network": "fast", "kind": "direct" } },
            "5": { "wire": { "network": "fast" }, "socket": { "kind": "apart" } },
        })
    );
}

/// Hardware is called as its driver or its first interface says, and a disk by where it is, unless it is given a name. That is as a file that
/// has these as its keys.
#[test]
fn hardware_has_names_of_its_own() {
    let desk = Host::local("desk");
    let gpu = desk.device(MadeUp(0)).host_memory();
    let card = desk.device(MadeUp(1)).named("card").own_memory_gib(6);
    desk.device(Vulkan(1)).host_memory();
    desk.disk("/");
    desk.port(Wire).leads_to(&Host::remote("tower"));
    drop(desk.port(Socket).offers(Wire));
    assert_eq!(gpu.id().to_string(), "desk.made-up0");
    assert_eq!(card.id().to_string(), "desk.card");

    let file = json!({
        "name": "desk",
        "devices": {
            "made-up0": { "backend": "made-up", "memory": "host", "number": 0 },
            "card": { "backend": "made-up", "own_memory_gib": 6, "number": 1 },
            "vulkan": { "backend": "vulkan", "memory": "host", "index": 1 },
        },
        "disks": { "/": "/" },
        "ports": {
            "wire": { "to": "tower", "wire": {} },
            "socket": { "socket": {}, "wire": {} },
        },
    });
    let file: rheon_cluster::description::Host = serde_json::from_value(file).unwrap();
    assert_eq!(desk.description().unwrap(), file);
}

/// The port that requests to a device leave through isn't part of which device it is. A port of a file is had by its name there.
#[test]
fn a_device_is_reached_through_a_port() {
    let (desk, tower) = (Host::local("desk"), Host::remote("tower"));
    desk.device(MadeUp(0)).host_memory();
    let left = desk.port(Wire).named("left").leads_to(&tower);
    let card = tower.device("card");
    assert!(card.port().is_none());
    let reached = card.clone().through(&left);
    assert_eq!(reached, card);
    assert_eq!(reached.port().unwrap().to_string(), "desk.left");

    let read = Host::described(desk.description().unwrap());
    let same = card.through(&read.described_port("left").unwrap());
    let port = same.port().unwrap();
    assert_eq!(port.name(), "left");
    let gpu = |host: &Host<Local>| host.driven("made-up0", MadeUp(0)).unwrap().id();
    assert!(port.is_beside(&gpu(&read)) && !port.is_beside(&gpu(&desk)));
    assert_eq!(why(read.described_port("right")), "no port \"right\"");
}

/// A path starts at the sending host's port, also into a switch and through other hosts. Without ports it starts at none.
#[test]
fn a_path_has_the_port_that_it_starts_at() {
    let lan = Switch::new("lan");
    let [desk, tower, shelf] = ["desk", "tower", "shelf"].map(Host::local);
    desk.port(Wire).named("up").leads_to(&lan);
    tower.port(Wire).named("in").leads_to(&lan);
    tower
        .port(Wire)
        .named("on")
        .leads_to(&Host::remote("shelf"));
    shelf
        .port(Wire)
        .named("back")
        .leads_to(&Host::remote("tower"));
    let hosts = [desk, tower, shelf].map(|host| host.description().unwrap());

    let starts = |hosts: [description::Host; 3]| {
        let topology = Topology {
            hosts: hosts.into(),
        };
        let resolved = topology.resolve::<(FewestHops, Inside)>(&Profile::default());
        let resolved = resolved.unwrap();
        let pairs = resolved.pairs().iter();
        let ports = pairs.map(|pair| (pair.hosts, pair.paths.clone().map(|path| path.port)));
        ports.collect::<Vec<_>>()
    };
    let port = |name: &str| Some(name.to_owned());
    let forwards = hosts
        .clone()
        .map(|host| host.connecting::<FewestHops>().unwrap());
    assert_eq!(
        starts(forwards),
        [
            ([0, 1], [port("up"), port("in")]),
            ([0, 2], [port("up"), port("back")]),
            ([1, 2], [port("on"), port("back")]),
        ]
    );
    let inside = hosts.map(|mut host| {
        host.ports.clear();
        host.connecting::<Inside>().unwrap()
    });
    let inside = starts(inside);
    assert_eq!(inside.len(), 3);
    assert!(inside.iter().all(|(_, ports)| *ports == [None, None]));
}

/// One thing that is said twice has one name twice, unless it is given another.
#[test]
fn hardware_that_is_there_twice_is_refused_by_its_name() {
    let devices = Host::local("desk");
    let twice = [0; 2].map(|number| devices.device(MadeUp(number)).host_memory());
    assert_eq!(twice[0].id().name(), "made-up0");
    let ports = Host::local("desk");
    drop([Wire, Wire].map(|wire| ports.port(wire)));
    for (host, says) in [
        (&devices, r#"two devices named "made-up0""#),
        (&ports, r#"two ports named "wire""#),
    ] {
        assert_eq!(why(host.description()), format!("host \"desk\": {says}"));
    }

    let named = Host::local("desk");
    named.device(MadeUp(0)).host_memory();
    named.device(MadeUp(0)).named("other").host_memory();
    assert_eq!(named.description().unwrap().devices.len(), 2);
}

/// A host that a file describes is that host, whose devices are had by what drives them.
#[test]
fn a_described_host_is_as_it_says() {
    let desk = Host::local("desk").memory_gib(40);
    desk.device(Vulkan(0)).named("cores").host_memory();
    desk.device(MadeUp(3)).named("card").own_memory_gib(6);
    desk.disk("/").named("internal");
    desk.controller("nhi");
    let left = desk.port(Wire).named("left");
    left.through(&SharedLane::new("dock"))
        .leads_to(&Host::remote("tower"));
    let mut read = desk.description().unwrap();
    read.networks = vec!["apart".into(), "direct".into()];

    let same = Host::described(read.clone());
    assert_eq!(same.description().unwrap(), read);
    let card = same.driven("card", MadeUp(3)).unwrap();
    assert_eq!(card.id().to_string(), "desk.card");
    assert!(same.has(&card.id()));
    // Asked for again it is the same one, and nothing else is said of it.
    assert_eq!(same.driven("card", MadeUp(3)).unwrap().id(), card.id());
    assert_eq!(same.description().unwrap(), read);

    // What a file leaves to the driver is said once that is known.
    read.devices.get_mut("card").unwrap().options.clear();
    let left_out = Host::described(read.clone());
    left_out.driven("card", MadeUp(4)).unwrap();
    let card = &left_out.description().unwrap().devices["card"];
    assert_eq!(card.options["number"], 4);

    for (refused, says) in [
        (why(same.driven("gpu", MadeUp(3))), "no device \"gpu\""),
        (
            why(same.driven("card", Vulkan(3))),
            "device \"card\" is one of \"made-up\", not of \"vulkan\"",
        ),
        (
            why(same.driven("card", MadeUp(4))),
            "device \"card\" has number = 3, and what \"made-up\" drives hasn't",
        ),
    ] {
        assert_eq!(refused, says);
    }
    read.devices
        .get_mut("card")
        .unwrap()
        .options
        .insert("odrinal".into(), 0.into());
    assert_eq!(
        why(Host::described(read).driven("card", MadeUp(3))),
        "device \"card\" has odrinal = 0, and what \"made-up\" drives hasn't"
    );
}

/// The kinds of network that a host says are those that its program connects, in that order; and all that this has if it says none.
#[test]
fn a_host_says_which_kinds_it_connects() {
    type Both = (Direct, Apart);
    let kinds = |said: &[&str]| {
        let mut host = Host::local("desk").description().unwrap();
        host.networks = said.iter().map(|&kind| kind.to_owned()).collect();
        let host = host.connecting::<Both>();
        host.map(|host| host.networks)
            .map_err(|error| error.to_string())
    };

    assert_eq!(kinds(&[]).unwrap(), Both::names());
    assert_eq!(kinds(&["apart", "direct"]).unwrap(), ["apart", "direct"]);
    assert_eq!(kinds(&["apart"]).unwrap(), ["apart"]);
    assert_eq!(
        kinds(&["apart", "ring"]).unwrap_err(),
        "no kind of network \"ring\""
    );
    assert_eq!(
        kinds(&["apart", "apart"]).unwrap_err(),
        "\"apart\" is there twice"
    );
}

/// What is said of a host after it was described is in no description from before.
#[test]
fn a_host_is_described_as_it_is_then() {
    let desk = Host::local("desk");
    let before = desk.description().unwrap();
    desk.device(MadeUp(1)).named("late").host_memory();
    let after = desk.description().unwrap();
    assert!(before.devices.is_empty());
    assert!(after.devices.contains_key("late"));
}

/// Things of one name on two hosts are each their host's.
#[test]
fn hosts_dont_share_what_has_one_name() {
    let (desk, tower) = (Host::local("desk"), Host::local("tower"));
    desk.device(MadeUp(0)).named("gpu").host_memory();
    tower.device(MadeUp(1)).named("gpu").own_memory();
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
                desk.device(MadeUp(number)).named("gpu").host_memory();
            }
        },
        &two("devices", "gpu"),
    );
    refused(
        &|desk| drop([Wire, Wire].map(|wire| desk.port(wire).named("left"))),
        &two("ports", "left"),
    );
    refused(
        &|desk| {
            let fast = Network::new().named("fast");
            desk.port_for(&fast, Wire).named("left").offers(Wire);
        },
        r#"port "left" offers "wire" twice"#,
    );
    // By the name that the port ends up with.
    refused(
        &|desk| drop(desk.port(Wire).offers(Wire).named("left")),
        r#"port "left" offers "wire" twice"#,
    );
    refused(
        &|desk| drop([desk.controller("nhi"), desk.controller("nhi")]),
        &two("controllers", "nhi"),
    );
    refused(
        &|desk| {
            for place in ["/", "/x"] {
                desk.disk(place).named("internal");
            }
        },
        &two("disks", "internal"),
    );
    refused(
        &|desk| {
            let docks = [SharedLane::new("dock"), SharedLane::new("dock")];
            drop(desk.port(Wire).named("left").through(&docks[0]));
            drop(desk.port(Wire).named("right").through(&docks[1]));
        },
        &two("shared lanes", "dock"),
    );

    refused(
        &|desk| drop(desk.device(MadeUp(0)).named("gpu")),
        r#"nothing says whose memory device "gpu" works in"#,
    );
    refused(
        &|desk| {
            let nhi = Host::local("tower").controller("nhi");
            drop(desk.port(Wire).on(&nhi).named("left"));
        },
        r#"port "left" is on a controller of another host, tower.nhi"#,
    );
}

/// An interface and a kind of a crate of one's own.
struct Fibre;

impl NetworkInterface for Fibre {
    const NAME: &'static str = "fibre";
}

struct Ring;

impl NetworkKind for Ring {
    const NAME: &'static str = "ring";

    const FORMS: Forms = Forms::Together;

    type Interface = Fibre;

    fn paths(wires: &Wires<'_>) -> Result<Paths> {
        <Direct as NetworkKind>::paths(wires)
    }
}

/// Hosts put together in code, by a kind and an interface from outside; and two cables told apart by their ports.
#[test]
fn hosts_come_together_over_a_kind_of_ones_own() {
    let desk = Host::local("desk");
    let tower = Host::remote("tower");
    desk.port(Fibre).named("first").leads_to(tower.port("one"));
    desk.port(Fibre).named("second").leads_to(tower.port("two"));

    let own = Host::local("tower");
    for port in ["one", "two"] {
        own.port(Fibre).named(port).leads_to(&Host::remote("desk"));
    }
    let hosts = [desk, own].map(|host| host.description().unwrap().connecting::<Ring>().unwrap());
    assert_eq!(
        hosts[0].ports["first"].to,
        Some(To::Port {
            host: "tower".into(),
            port: "one".into()
        })
    );

    let pair = Topology {
        hosts: hosts.into(),
    };
    let resolved = pair.resolve::<Ring>(&Profile::default()).unwrap();
    let ports = resolved
        .networks()
        .iter()
        .map(|network| network.joints[0].ports.clone());
    assert_eq!(
        ports.map(Option::unwrap).collect::<Vec<_>>(),
        [["first", "one"], ["second", "two"]]
    );
}

/// A kind whose paths leave a host out.
struct Short;

impl NetworkKind for Short {
    const NAME: &'static str = "short";

    const FORMS: Forms = Forms::Together;

    type Interface = Fibre;

    fn paths(wires: &Wires<'_>) -> Result<Paths> {
        let mut paths = <Direct as NetworkKind>::paths(wires)?;
        paths.between[1].pop();
        Ok(paths)
    }
}

/// Kinds of a program that know of one more than they have paths for.
struct Silent;

impl Kinds for Silent {
    fn names() -> Vec<&'static str> {
        vec![Ring::NAME]
    }

    fn known(kind: &str) -> Option<Known> {
        Ring::known(kind)
    }

    fn paths(_: &str, _: &Wires<'_>) -> Option<Result<Paths>> {
        None
    }
}

#[test]
fn a_kind_that_leaves_paths_out_is_refused() {
    fn refused<K: Kinds>() -> String {
        let hosts = [("a", "b"), ("b", "a")].map(|(name, other)| {
            let host = Host::local(name);
            host.port(Fibre).named("x").leads_to(&Host::remote(other));
            host.description().unwrap().connecting::<K>().unwrap()
        });
        let pair = Topology {
            hosts: hosts.into(),
        };
        why(pair.resolve::<K>(&Profile::default()))
    }

    assert_eq!(
        refused::<Silent>(),
        r#"network "ring:a.x": its kind "ring" is known, but gives no paths"#
    );
    assert_eq!(
        refused::<Short>(),
        r#"network "short:a.x": its kind "short" doesn't give a path or none from each of its 2 hosts to each"#
    );
}

/// A folder is on the disk mounted at the longest place that it is under.
#[test]
fn a_folder_is_on_the_disk_it_is_under() {
    let desk = Host::local("desk");
    desk.disk("/").named("internal");
    desk.disk("/Volumes/external").named("external");
    desk.disk("/Volumes/external/inner").named("inner");
    let desk = desk.description().unwrap();
    let on = |path: &str| desk.disk_of(path);
    assert_eq!(on("/models/glm"), Some("internal"));
    assert_eq!(on("/Volumes/external/glm"), Some("external"));
    assert_eq!(on("/Volumes/external/inner/glm"), Some("inner"));
    // A name that only begins alike is another folder.
    assert_eq!(on("/Volumes/external-2/glm"), Some("internal"));

    let only = Host::local("shelf");
    only.disk("/Volumes/external").named("external");
    assert_eq!(only.description().unwrap().disk_of("/models"), None);
}
