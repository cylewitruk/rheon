//! Hosts in code: what they come to in plain data, and what is refused when one is used.

use std::{
    fmt::{self, Write as _},
    sync::{Arc, mpsc},
    thread,
};

use rheon_cluster::{
    Driver, Forms, Host, Kinds, Known, Local, Map, Network, NetworkInterface, NetworkKind, Paths,
    Profile, Result, SharedLane, Switch, Topology, Value, Wires,
    description::To,
    json,
    testing::{Apart, Direct, MadeUp, Wire},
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
        r#"host "desk": an interface is called "through", which isn't a name for one"#
    );

    for name in ["network", "kind"] {
        let desk = Host::local("desk");
        desk.port("left").offers(Opens(name));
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

/// A port says what it leads to, before or after what it offers; and what that is for, where it isn't left to be found.
#[test]
fn a_port_says_what_it_leads_to() {
    let desk = Host::local("desk");
    let tower = Host::remote("tower");
    desk.port("1").offers(Wire).leads_to(&tower);
    desk.port("2").leads_to(tower.port("left")).offers(Wire);
    desk.port("3").leads_to(&Switch::new("lan"));
    let fast = Network::new().named("fast");
    desk.port("4")
        .offers_for(&fast.clone().of::<Direct>(), Wire);
    desk.port("5").offers_for(&fast, Wire).offers_for(
        &Network::new().of::<Apart>(),
        rheon_cluster::testing::Socket,
    );

    let written = serde_json::to_value(desk.description().unwrap()).unwrap();
    assert_eq!(
        written["ports"],
        json!({
            "1": { "to": "tower", "wire": {} },
            "2": { "to": { "host": "tower", "port": "left" }, "wire": {} },
            "3": { "to": { "switch": "lan" } },
            "4": { "wire": { "network": "fast", "kind": "direct" } },
            "5": { "wire": { "network": "fast" }, "socket": { "kind": "apart" } },
        })
    );
}

/// A host that a file describes is that host, whose devices are had by what drives them.
#[test]
fn a_described_host_is_as_it_says() {
    let desk = Host::local("desk").memory_gib(40);
    desk.device("cores").driven_by(Vulkan(0)).host_memory();
    desk.device("card").driven_by(MadeUp(3)).own_memory_gib(6);
    desk.disk("internal").at("/");
    desk.controller("nhi");
    let left = desk.port("left").offers(Wire);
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
    desk.device("late").driven_by(MadeUp(1)).host_memory();
    let after = desk.description().unwrap();
    assert!(before.devices.is_empty());
    assert!(after.devices.contains_key("late"));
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
        &|desk| {
            let fast = Network::new().named("fast");
            desk.port("left").offers_for(&fast, Wire).offers(Wire);
        },
        r#"port "left" offers "wire" twice"#,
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
    desk.port("first").offers(Fibre).leads_to(tower.port("one"));
    desk.port("second")
        .offers(Fibre)
        .leads_to(tower.port("two"));

    let own = Host::local("tower");
    for port in ["one", "two"] {
        own.port(port).offers(Fibre).leads_to(&Host::remote("desk"));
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
            host.port("x").offers(Fibre).leads_to(&Host::remote(other));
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
