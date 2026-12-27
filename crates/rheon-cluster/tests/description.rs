//! Hosts in plain data: read strictly from a file, held to what they name, and priced by a profile that is held to them.

use rheon_cluster::{
    EachWay, GbitsS, Host, LaneCosts, Micros, Network, Priced, Profile, Rate, SharedLane, Switch,
    Topology,
    description::{self, Offer, Port, To},
    json,
    testing::{self, Direct, FewestHops, Inside, Kinds, MadeUp, Socket, Wire},
};
use rheon_settings::{Layers, Result};
use serde_json::Value;

/// Every key there is.
const WHOLE: &str = r#"
[[hosts]]
name = "desk"
networks = ["fewest-hops", "direct", "inside"]
memory_gib = 40
controllers = ["nhi"]

[hosts.devices.gpu]
backend = "made-up"
memory = "host"
number = 0

[hosts.ports]
left = { controller = "nhi", to = { host = "tower", port = "left" }, wire = { network = "mesh" } }
right = { through = ["uplink"], to = { switch = "lan" }, wire = { kind = "direct" }, socket = {} }

[hosts.disks]
internal = "/"
external = "/Volumes/external"

[[hosts]]
name = "tower"
networks = ["fewest-hops", "direct", "inside"]

[hosts.devices]
arc = { backend = "made-up", memory = "host", number = 0 }
ada = { backend = "made-up", own_memory_gib = 6, number = 1 }

[hosts.ports]
left = { to = "desk", wire = { network = "mesh" } }
right = { to = { switch = "lan" }, wire = { kind = "direct" } }
"#;

/// The kinds that the hosts of [`WHOLE`] can connect.
type Connects = (FewestHops, Direct, Inside);

/// [`WHOLE`], in code: what each host says in a program of its own.
fn whole() -> Topology {
    let mesh = Network::new().named("mesh");
    let straight = Network::new().of::<Direct>();
    let lan = Switch::new("lan");

    let desk = Host::local("desk").memory_gib(40);
    desk.device("gpu").driven_by(MadeUp(0)).host_memory();
    desk.disk("internal").at("/");
    desk.disk("external").at("/Volumes/external");
    let nhi = desk.controller("nhi");
    let tower = Host::remote("tower");
    desk.port("left")
        .on(&nhi)
        .offers_for(&mesh, Wire)
        .leads_to(tower.port("left"));
    desk.port("right")
        .through(&SharedLane::new("uplink"))
        .leads_to(&lan)
        .offers_for(&straight, Wire)
        .offers(Socket);

    let tower = Host::local("tower");
    tower.device("arc").driven_by(MadeUp(0)).host_memory();
    tower.device("ada").driven_by(MadeUp(1)).own_memory_gib(6);
    let desk_is = Host::remote("desk");
    tower
        .port("left")
        .offers_for(&mesh, Wire)
        .leads_to(&desk_is);
    tower
        .port("right")
        .offers_for(&straight, Wire)
        .leads_to(&lan);

    let hosts = [desk, tower].map(|host| {
        host.description()
            .unwrap()
            .connecting::<Connects>()
            .unwrap()
    });
    Topology {
        hosts: hosts.into(),
    }
}

/// [`WHOLE`] with the setting at each path changed.
fn changed(changes: &[(&str, Value)]) -> Result<Topology> {
    let whole = Layers::new().toml(WHOLE);
    let layers =
        (changes.iter()).try_fold(whole, |layers, (path, to)| layers.set(path, to.clone()))?;
    Ok(layers.read::<Topology>()?.settings)
}

/// Why `described` can't be read, or resolved.
fn refused(described: Result<Topology>) -> String {
    match described {
        Ok(topology) => {
            let resolved = topology.resolve::<Kinds>(&Profile::default());
            resolved.map(drop).unwrap_err().to_string()
        }
        Err(unread) => unread.to_string(),
    }
}

/// Holds each change of [`WHOLE`] to why it is refused.
fn refuses(cases: &[(&str, Value, &str)]) {
    for (path, to, says) in cases {
        let why = refused(changed(&[(path, to.clone())]));
        assert!(why.contains(says), "{path}: {why}");
    }
}

#[test]
fn a_file_and_code_say_the_same() {
    let whole = whole();
    assert_eq!(testing::read::<Topology>(WHOLE), whole);
    let resolved = whole.resolve::<Kinds>(&Profile::default()).unwrap();
    let networks = resolved.networks().iter();
    let networks: Vec<_> = networks
        .map(|of| (of.name.as_str(), of.kind.as_str()))
        .collect();
    assert_eq!(
        networks,
        [
            ("mesh", "fewest-hops"),
            ("direct:desk.right", "direct"),
            ("inside", "inside"),
        ]
    );

    // Written again, it reads the same.
    let written = serde_json::to_value(&whole).unwrap();
    let again = rheon_settings::strictly::<Topology>(&written).unwrap();
    assert_eq!((again.settings, again.unread), (whole, Vec::new()));
}

/// A host's part is a document of its own.
#[test]
fn a_host_has_a_file_of_its_own() {
    const TOWER: &str = r#"
name = "tower"
networks = ["jaccl-routed"]
memory_gib = 24
disks.internal = "/"

[devices.nvidia]
backend = "cuda"
ordinal = 0
own_memory_gib = 6

[devices.arc]
backend = "vulkan"
memory = "host"

[ports.left]
to = "desk"
rdma = { device = "/dev/rdma0", gid = "192.0.2.1", network = "fast" }
"#;
    let tower = testing::read::<description::Host>(TOWER);
    assert_eq!(
        tower.devices["nvidia"].options,
        *json!({ "ordinal": 0 }).as_object().unwrap()
    );
    let left = &tower.ports["left"];
    assert_eq!(left.to, Some(To::Host("desk".into())));
    let rdma = &left.offers["rdma"];
    assert_eq!(rdma.network.as_deref(), Some("fast"));
    assert_eq!(
        json!(rdma.open),
        json!({ "device": "/dev/rdma0", "gid": "192.0.2.1" })
    );
}

/// A host of several sorts of devices: its cores and its integrated GPU share its memory, and a card has its own. Of its four ports two
/// lead to the leader's, and two to hosts that only it leads to.
const STUDIO: &str = r#"
name = "studio"
networks = ["fewest-hops"]
memory_gib = 48
controllers = ["front", "back"]
disks.internal = "/"

[devices]
cores = { backend = "made-up", memory = "host", number = 0 }
arc = { backend = "made-up", memory = "host", number = 1 }
nvidia = { backend = "made-up", own_memory_gib = 7, number = 2 }

[ports]
front-left = { controller = "front", to = { host = "desk", port = "first" }, wire = {} }
front-right = { controller = "front", to = { host = "desk", port = "second" }, wire = {} }
back-left = { controller = "back", to = "shelf", wire = {} }
back-right = { controller = "back", to = "laptop", wire = {} }
"#;

#[test]
fn a_mixed_host_leads_on_to_others() {
    let desk = Host::remote("desk");
    let studio = Host::local("studio").memory_gib(48);
    studio.device("cores").driven_by(MadeUp(0)).host_memory();
    studio.device("arc").driven_by(MadeUp(1)).host_memory();
    studio
        .device("nvidia")
        .driven_by(MadeUp(2))
        .own_memory_gib(7);
    studio.disk("internal").at("/");
    let (front, back) = (studio.controller("front"), studio.controller("back"));
    for (port, there) in [("front-left", "first"), ("front-right", "second")] {
        let port = studio.port(port).on(&front).offers(Wire);
        port.leads_to(desk.port(there));
    }
    for (port, there) in [("back-left", "shelf"), ("back-right", "laptop")] {
        let port = studio.port(port).on(&back).offers(Wire);
        port.leads_to(&Host::remote(there));
    }
    let studio = studio
        .description()
        .unwrap()
        .connecting::<FewestHops>()
        .unwrap();
    assert_eq!(testing::read::<description::Host>(STUDIO), studio);

    let leading = |name: &str, ports: &[&str]| {
        let host = Host::local(name);
        for port in ports {
            let port = host.port(*port).offers(Wire);
            port.leads_to(&Host::remote("studio"));
        }
        host.description()
            .unwrap()
            .connecting::<FewestHops>()
            .unwrap()
    };
    let hosts = Topology {
        hosts: vec![
            leading("desk", &["first", "second"]),
            leading("shelf", &["left"]),
            leading("laptop", &["left"]),
            studio,
        ],
    };
    let resolved = hosts.resolve::<Kinds>(&Profile::default()).unwrap();
    let order = resolved.topology().hosts.iter();
    let order: Vec<_> = order.map(|host| host.name.as_str()).collect();
    assert_eq!(order, ["desk", "studio", "shelf", "laptop"]);

    let networks = resolved.networks().iter();
    let networks: Vec<_> = networks.map(|of| (of.name.as_str(), &*of.hosts)).collect();
    assert_eq!(
        networks,
        [
            ("fewest-hops:desk.first", &[0, 1, 2, 3][..]),
            ("fewest-hops:desk.second", &[0, 1][..]),
        ]
    );
}

/// A host's name may have dots: what a port leads to is never one text for a host and its port.
#[test]
fn a_host_may_have_dots_in_its_name() {
    let mut dotted = whole();
    dotted.hosts[1].name = "tower.left".into();
    let to = To::Port {
        host: "tower.left".into(),
        port: "left".into(),
    };
    dotted.hosts[0].ports.get_mut("left").unwrap().to = Some(to);
    let resolved = dotted.resolve::<Kinds>(&Profile::default()).unwrap();
    assert_eq!(resolved.networks()[0].hosts, [0, 1]);

    let written = serde_json::to_value(&dotted).unwrap();
    let again = rheon_settings::strictly::<Topology>(&written).unwrap();
    assert_eq!(again.settings, dotted);
}

#[test]
fn a_key_that_nothing_reads_is_listed() {
    // But for a device's options and a port's interfaces, which are for what drives it and for transports to read.
    let layers = Layers::new().toml(WHOLE).change("message_mib=1").unwrap();
    let layers = layers.change("hosts[0].cores=12").unwrap();
    let layers = layers.change("hosts[0].ports.left.to.prot=1").unwrap();
    let mut unread = layers.read::<Topology>().unwrap().unread;
    unread.sort();
    assert_eq!(
        unread,
        ["hosts.0.cores", "hosts.0.ports.left.to.prot", "message_mib"]
    );
}

#[test]
fn a_wrong_value_is_refused_by_its_path() {
    refuses(&[
        (
            "hosts[0].controllers",
            json!([1]),
            "hosts[0].controllers[0]",
        ),
        ("hosts[1].devices.arc.memory", json!("shared"), "memory"),
        (
            "hosts[1].devices.arc.memory",
            json!(null),
            "whose memory it works in",
        ),
        (
            "hosts[1].devices.arc.own_memory_gib",
            json!(8),
            "works in its host's memory has no own_memory_gib",
        ),
        (
            "hosts[1].ports.left.to",
            json!(["desk"]),
            "a host's name, { host, port } or { switch }",
        ),
        (
            "hosts[1].ports.left.to",
            json!({ "host": "desk", "port": "left", "switch": "lan" }),
            "a host's name, { host, port } or { switch }",
        ),
        (
            "hosts[1].ports.left.to",
            json!({ "host": "desk" }),
            "a host's name, { host, port } or { switch }",
        ),
        ("hosts[0].memory_gib", json!(-1), "negative"),
        // An option of a port that isn't one of its keys is an interface, which has what opens it.
        ("hosts[0].ports.left.controler", json!("nhi"), "ports.left"),
    ]);
}

#[test]
fn a_name_that_isnt_there_or_is_there_twice_is_refused() {
    refuses(&[
        (
            "hosts[0].ports.left.controller",
            json!("x"),
            r#"host "desk": port "left": no controller "x""#,
        ),
        (
            "hosts[0].networks",
            json!(["x"]),
            r#"no kind "x" among those given (direct, "#,
        ),
        ("hosts[1].name", json!("desk"), r#"two hosts named "desk""#),
        (
            "hosts[0].controllers",
            json!(["nhi", "nhi"]),
            r#"host "desk": two controllers named "nhi""#,
        ),
        (
            "hosts[0].ports.right.through",
            json!(["uplink", "uplink"]),
            r#""uplink" is there twice"#,
        ),
    ]);

    // Said by one, and what another is called for want of a name.
    let mut taken = whole();
    for host in &mut taken.hosts {
        let left = host.ports.get_mut("left").unwrap();
        left.offers.get_mut("wire").unwrap().network = Some("inside".into());
    }
    assert_eq!(refused(Ok(taken)), r#"two networks named "inside""#);

    // A port is told of as its host's, after a dot.
    let mut dotted = whole();
    dotted.hosts[1]
        .ports
        .insert("eth.0".into(), Port::default());
    let says = r#"host "tower": port "eth.0": it has a dot in its name, which parts a host from its port in tower.eth.0"#;
    assert_eq!(refused(Ok(dotted)), says);
}

/// No hosts are no mistake: nothing is connected.
#[test]
fn without_hosts_there_is_nothing() {
    let resolved = Topology::default().resolve::<Kinds>(&Profile::default());
    assert_eq!(resolved.unwrap().networks(), []);
}

/// Where its transport doesn't forward, hosts of a network that others reach need no way to each other.
#[test]
fn a_network_neednt_forward() {
    let (mut star, profile) = testing::layout("star");
    for host in &mut star.hosts {
        host.networks = vec!["direct".into()];
    }
    let resolved = star.resolve::<Kinds>(&profile).unwrap();
    assert_eq!(resolved.pairs().len(), 3);
}

/// What the ports at both ends of a cable share is once among what a message uses, and slows it once.
#[test]
fn a_lane_at_both_ends_of_a_cable_counts_once() {
    let (mut pair, mut profile) = testing::layout("pair-fast");
    for port in pair
        .hosts
        .iter_mut()
        .flat_map(|host| host.ports.values_mut())
    {
        port.through.push("dock".into());
    }
    let dock = LaneCosts {
        gbits_s: Some(GbitsS::try_from(8.0).unwrap()),
    };
    profile.lanes.insert("dock".into(), dock);

    let resolved = pair.resolve::<Kinds>(&profile).unwrap();
    let there = &resolved.pairs()[0].paths[0];
    let names = there.stages[0]
        .iter()
        .map(|&lane| resolved.lanes()[lane].name.as_str());
    assert_eq!(
        names.collect::<Vec<_>>(),
        ["dock", "a.to-b: out", "b.to-a: in"]
    );
    assert_eq!(there.alone(1 << 10, resolved.lanes()), Ok(5_024));
}

/// Two networks over one cable, by two interfaces, use the same lanes, so that what one sends slows the other.
#[test]
fn networks_over_one_cable_share_its_lanes() {
    let (mut pair, profile) = testing::layout("pair-fast");
    for host in &mut pair.hosts {
        host.networks.push("apart".into());
        for port in host.ports.values_mut() {
            port.offers.insert("socket".into(), Offer::default());
        }
    }
    let resolved = pair.resolve::<Kinds>(&profile).unwrap();
    let names = resolved.networks().iter().map(|network| &network.name);
    assert_eq!(names.collect::<Vec<_>>(), ["apart:a.to-b", "direct:a.to-b"]);
    let [first, second] = resolved.pairs() else {
        panic!("{:?}", resolved.pairs());
    };
    assert_eq!(first.paths, second.paths);
}

#[test]
fn costs_are_kept_in_whole_units() {
    let nanos = |micros: f64| Micros::try_from(micros).unwrap().nanos();
    assert_eq!(
        [0.0, 0.0004, 0.0006, 1.0, 2.5].map(nanos),
        [0, 0, 1, 1_000, 2_500]
    );
    // As an `f64`, 0.5005 is a little less.
    assert_eq!(nanos(0.5005), 500);

    let rate = |gbits: f64| GbitsS::try_from(gbits).map(GbitsS::per_second);
    assert_eq!(rate(0.000_000_008), Ok(1));
    assert!(
        rate(0.000_000_003)
            .unwrap_err()
            .to_string()
            .contains("above zero")
    );
    assert!(rate(f64::NAN).is_err() && rate(f64::INFINITY).is_err());
}

/// A profile for [`WHOLE`], with every key.
const COSTS: &str = r#"
[hosts.desk]
pack = { call_us = 2, gbytes_s = 20 }
relay = { call_us = 10, gbytes_s = 20 }
devices.gpu.compute = { call_us = 30, gbytes_s = 200, gflops = 900 }
controllers.nhi.gbits_s = 60
ports.left = { gbits_s = [20, 40], delay_us = 0.5 }
disks.internal = { gbytes_s = 5.5, delay_us = 80, at_once = 12 }

[hosts.tower.devices.ada]
copy = { call_us = 5, gbytes_s = 12 }

[switches.lan]
gbits_s = 100

[lanes.uplink]
gbits_s = 10

[networks]
mesh = [{ between = ["desk", "tower"], ports = ["left", "left"], gbits_s = 15, delay_us = [3, 4] }]
"#;

/// [`COSTS`] with the setting at `path` changed.
fn costs(path: &str, to: Value) -> Result<Profile> {
    let layers = Layers::new().toml(COSTS).set(path, to)?;
    Ok(layers.read::<Profile>()?.settings)
}

#[test]
fn a_profile_is_read_and_held_to_its_topology() {
    let profile = testing::read::<Profile>(COSTS);
    let host = &profile.hosts["desk"];
    assert_eq!(host.relay.unwrap().call_us.nanos(), 10_000);
    assert_eq!(
        host.disks["internal"].gbytes_s.unwrap().per_second(),
        5_500_000_000
    );
    let rates = host.ports["left"].gbits_s.map(EachWay::both).unwrap();
    assert_eq!(rates.map(Rate::per_second), [2_500_000_000, 5_000_000_000]);

    // Written again, it reads the same.
    let written = serde_json::to_value(&profile).unwrap();
    let again = rheon_settings::strictly::<Profile>(&written).unwrap();
    assert_eq!(
        (again.settings, again.unread),
        (profile.clone(), Vec::new())
    );

    let resolved = whole().resolve::<Kinds>(&profile).unwrap();
    assert_eq!(resolved.profile(), &profile);
    let unrated = resolved.lanes().iter().filter(|lane| lane.rate.is_none());
    let unrated: Vec<_> = unrated.map(|lane| lane.name.as_str()).collect();
    let ports = ["desk.right", "tower.left", "tower.right"];
    let lanes = ports.map(|port| [format!("{port}: out"), format!("{port}: in")]);
    assert_eq!(unrated, lanes.concat());
}

#[test]
fn a_profile_of_something_else_is_refused() {
    let link = |a: &str, b: &str| json!([{ "between": [a, b], "gbits_s": 1 }]);
    let cases = [
        (
            "hosts.x",
            json!({}),
            r#"the profile's host "x" isn't there"#,
        ),
        (
            "hosts.desk.ports.x.gbits_s",
            json!(1),
            r#"port "x" isn't there on host "desk""#,
        ),
        (
            "hosts.desk.controllers.x.gbits_s",
            json!(1),
            r#"controller "x" isn't there"#,
        ),
        (
            "hosts.desk.devices.ada",
            json!({}),
            r#"device "ada" isn't there on host "desk""#,
        ),
        (
            "hosts.desk.disks.x.at_once",
            json!(1),
            r#"disk "x" isn't there"#,
        ),
        ("switches.x.gbits_s", json!(1), r#"switch "x" isn't there"#),
        ("lanes.x.gbits_s", json!(1), r#"lane "x" isn't there"#),
        ("networks.x", json!([]), r#"network "x" isn't there"#),
        (
            "networks.mesh",
            link("desk", "shelf"),
            r#"network "mesh": the profile has a link of "desk" and "shelf", which isn't there"#,
        ),
        ("networks.mesh", link("desk", "desk"), "which isn't there"),
        (
            "networks.mesh[1]",
            json!({ "between": ["desk", "tower"], "gbits_s": 1 }),
            r#"network "mesh": the profile has the link of "desk" and "tower" twice"#,
        ),
        (
            "networks.mesh[1]",
            json!({ "between": ["tower", "desk"], "gbits_s": 1 }),
            r#"the profile has the link of "tower" and "desk" twice"#,
        ),
        (
            "networks.mesh[0].ports",
            json!(["left", "right"]),
            r#"the profile has the link of "desk" and "tower" by ports ["left", "right"], which it doesn't go through"#,
        ),
        // Wrong values, by their paths.
        (
            "hosts.desk.relay.call_us",
            json!("1"),
            "hosts.desk.relay.call_us",
        ),
        ("hosts.desk.relay.call_us", json!(-1), "negative"),
        // Too little below zero for a nanosecond.
        ("hosts.desk.ports.left.delay_us", json!(-0.0001), "negative"),
        ("hosts.desk.ports.left.gbits_s", json!(0), "above zero"),
        (
            "hosts.desk.ports.left.gbits_s",
            json!([1, 2, 3]),
            "two in a list",
        ),
        ("lanes.uplink.gbits_s", json!(1e30), "too large"),
        ("hosts.desk.disks.internal.at_once", json!(1.5), "at_once"),
    ];
    for (path, to, says) in cases {
        let why = match costs(path, to) {
            Ok(costs) => {
                let resolved = whole().resolve::<Kinds>(&costs);
                resolved.map(drop).unwrap_err().to_string()
            }
            Err(unread) => unread.to_string(),
        };
        assert!(why.contains(says), "{path}: {why}");
    }
}

#[test]
fn every_layout_resolves_with_every_cost_said() {
    for &(name, ..) in testing::LAYOUTS {
        let (topology, profile) = testing::layout(name);
        let resolved = topology.resolve::<Kinds>(&profile);
        let resolved = resolved.unwrap_or_else(|error| panic!("{name}: {error}"));
        for from in 0..topology.hosts.len() {
            assert_eq!(*resolved.ways(from, 16).priced(), Priced::ByTime, "{name}");
        }
    }
}

/// Which kinds a program knows is a type: one alone does as well. It has to have the leader's.
#[test]
fn a_program_knows_the_leaders_kinds() {
    let (mut pair, profile) = testing::layout("pair-fast");
    pair.resolve::<Direct>(&profile).unwrap();
    let why = pair.resolve::<(Inside, FewestHops)>(&profile).unwrap_err();
    assert!(
        why.to_string()
            .contains(r#"no kind "direct" among those given (inside, fewest-hops)"#)
    );

    // What only another host can connect isn't used, known or not.
    pair.hosts[1].networks.insert(0, "x".into());
    pair.resolve::<Direct>(&profile).unwrap();
}
