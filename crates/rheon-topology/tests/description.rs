//! A cluster in plain data: read strictly from a file, held to what it names, and priced by a profile that is held to it.

use rheon_settings::Layers;
use rheon_topology::{
    Cable, Cluster, EachWay, GbitsS, Host, LaneCosts, Micros, NetworkKind as _, Priced, Profile,
    Rate, Result, SharedLane, Switch, Topology,
    description::{self, Port},
    json,
    testing::{self, Direct, FewestHops, Inside, Kinds, MadeUp, Wire},
};
use serde_json::Value;

/// Every key there is.
const WHOLE: &str = r#"
switches = ["lan"]

[cables]
mesh = ["desk.left", "tower.left"]
desk-lan = ["desk.right", "lan"]
tower-lan = ["tower.right", "lan"]

[[hosts]]
name = "desk"
memory_gib = 40
controllers = ["nhi"]

[hosts.devices.gpu]
backend = "made-up"
memory = "host"
number = 0

[hosts.ports]
left = { controller = "nhi", wire = {} }
right = { through = ["uplink"], wire = {} }

[hosts.disks]
internal = "/"
external = "/Volumes/external"

[[hosts]]
name = "tower"

[hosts.devices]
arc = { backend = "made-up", memory = "host", number = 0 }
ada = { backend = "made-up", own_memory_gib = 6, number = 1 }

[hosts.ports]
left = { wire = {} }
right = { wire = {} }

[[networks]]
name = "mesh"
kind = "fewest-hops"
over = ["mesh"]

[[networks]]
kind = "direct"
over = ["desk-lan", "tower-lan"]

[[networks]]
kind = "inside"
among = ["desk", "tower"]
"#;

/// [`WHOLE`], in code.
fn whole() -> Topology {
    let desk = Host::local("desk").memory_gib(40);
    desk.device("gpu").driven_by(MadeUp(0)).host_memory();
    desk.disk("internal").at("/");
    desk.disk("external").at("/Volumes/external");
    let nhi = desk.controller("nhi");
    let left = desk.port("left").on(&nhi).offers(Wire);
    let right = desk
        .port("right")
        .through(&SharedLane::new("uplink"))
        .offers(Wire);

    let tower = Host::remote("tower");
    let lan = Switch::new("lan");
    let mesh = Cable::between(left, tower.port("left")).named("mesh");
    let into = [
        Cable::into(&lan, right).named("desk-lan"),
        Cable::into(&lan, tower.port("right")).named("tower-lan"),
    ];
    let cluster = Cluster::new()
        .network(&FewestHops.over([&mesh]).named("mesh"))
        .network(&Direct.over(&into))
        .network(&Inside.among(&desk).and(&tower));

    // What the tower says of itself.
    let own = Host::local("tower");
    own.device("arc").driven_by(MadeUp(0)).host_memory();
    own.device("ada").driven_by(MadeUp(1)).own_memory_gib(6);
    own.port("left").offers(Wire);
    own.port("right").offers(Wire);
    cluster.topology([own.description().unwrap()]).unwrap()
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
    let resolved = described.and_then(|topology| topology.resolve::<Kinds>(&Profile::default()));
    resolved.map(drop).unwrap_err().to_string()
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
    let names = [0, 1, 2].map(|network| resolved.network(network));
    assert_eq!(names, ["mesh", "direct", "inside"]);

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
rdma = { device = "/dev/rdma0", gid = "192.0.2.1" }
"#;
    let tower = testing::read::<description::Host>(TOWER);
    assert_eq!(
        tower.devices["nvidia"].options,
        *json!({ "ordinal": 0 }).as_object().unwrap()
    );
    assert_eq!(tower.ports["left"].offers["rdma"]["gid"], "192.0.2.1");
}

/// A host's name may have dots, which don't part it from its port.
#[test]
fn a_host_may_have_dots_in_its_name() {
    let changes = [
        ("hosts[1].name", json!("tower.local")),
        ("cables.mesh", json!(["desk.left", "tower.local.left"])),
        ("cables.tower-lan", json!(["tower.local.right", "lan"])),
        ("networks[2].among", json!(["desk", "tower.local"])),
    ];
    let dotted = changed(&changes).unwrap();
    dotted.resolve::<Kinds>(&Profile::default()).unwrap();
    let written = serde_json::to_value(&dotted).unwrap();
    let again = rheon_settings::strictly::<Topology>(&written).unwrap();
    assert_eq!(again.settings, dotted);
}

#[test]
fn a_key_that_nothing_reads_is_listed() {
    // But for a device's options and a port's interfaces, which are for what drives it and for transports to read.
    let layers = Layers::new().toml(WHOLE).change("message_mib=1").unwrap();
    let layers = layers.change("hosts[0].cores=12").unwrap();
    let mut unread = layers.read::<Topology>().unwrap().unread;
    unread.sort();
    assert_eq!(unread, ["hosts.0.cores", "message_mib"]);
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
        ("cables.mesh", json!(["desk.left"]), "cables.mesh"),
        ("hosts[0].memory_gib", json!(-1), "negative"),
        // An option of a port that isn't one of its keys is an interface, which has what opens it.
        ("hosts[0].ports.left.controler", json!("nhi"), "ports.left"),
    ]);
}

#[test]
fn a_name_that_isnt_there_is_refused() {
    refuses(&[
        (
            "hosts[0].ports.left.controller",
            json!("x"),
            r#"host "desk": port "left": no controller "x""#,
        ),
        (
            "cables.mesh",
            json!(["x.left", "tower.left"]),
            r#"cable "mesh": no host "x""#,
        ),
        (
            "cables.mesh",
            json!(["desk.x", "tower.left"]),
            r#"cable "mesh": host "desk" has no port "x""#,
        ),
        (
            "cables.desk-lan",
            json!(["desk.right", "x"]),
            r#"cable "desk-lan": no switch "x""#,
        ),
        (
            "networks[0].kind",
            json!("x"),
            r#"no kind "x" among those given (direct, "#,
        ),
        (
            "networks[0].over",
            json!(["x"]),
            r#"network "mesh": no cable "x""#,
        ),
        (
            "networks[2].among",
            json!(["desk", "x"]),
            r#"network "inside": no host "x""#,
        ),
    ]);
}

#[test]
fn a_name_that_is_there_twice_is_refused() {
    refuses(&[
        (
            "switches",
            json!(["lan", "lan"]),
            r#"two switches named "lan""#,
        ),
        ("hosts[1].name", json!("desk"), r#"two hosts named "desk""#),
        (
            "hosts[0].controllers",
            json!(["nhi", "nhi"]),
            r#"host "desk": two controllers named "nhi""#,
        ),
        // Said by one, and what another is called for want of a name.
        (
            "networks[0].name",
            json!("direct"),
            r#"two networks named "direct""#,
        ),
        (
            "networks[0].over",
            json!(["mesh", "mesh"]),
            r#"network "mesh": "mesh" is there twice"#,
        ),
        (
            "networks[2].among",
            json!(["desk", "tower", "desk"]),
            r#""desk" is there twice"#,
        ),
        (
            "hosts[0].ports.right.through",
            json!(["uplink", "uplink"]),
            r#""uplink" is there twice"#,
        ),
    ]);
}

#[test]
fn what_cant_be_is_refused() {
    refuses(&[
        (
            "cables.again",
            json!(["desk.left", "tower.left"]),
            r#"cable "mesh": port "desk.left" is plugged in twice"#,
        ),
        (
            "cables.mesh",
            json!(["desk.left", "desk.left"]),
            r#"port "desk.left" is plugged in twice"#,
        ),
        (
            "cables.mesh",
            json!(["desk", "tower"]),
            r#"it joins "desk" and "tower", of which neither is a port"#,
        ),
        (
            "networks[0].over",
            json!(["mesh", "desk-lan", "tower-lan"]),
            r#"it joins "desk" and "tower" twice, by ["left", "left"] and ["right", "right"]"#,
        ),
        (
            "networks[1].over",
            json!(["desk-lan"]),
            r#"network "direct": it joins no two hosts"#,
        ),
        ("networks[1].over", json!([]), "it joins no two hosts"),
        (
            "switches",
            json!(["lan", "lan.1"]),
            r#"switch "lan.1" has a dot in its name, by which a cable's end would be a host's port"#,
        ),
        (
            "networks[2].among",
            json!(["desk"]),
            "it joins no two hosts",
        ),
        (
            "networks[1].among",
            json!(["desk"]),
            r#""direct" uses ports: it is over cables, among no hosts"#,
        ),
        (
            "networks[2].over",
            json!(["mesh"]),
            r#""inside" uses no ports: it is among hosts, over no cables"#,
        ),
    ]);

    let round = [
        ("cables.round", json!(["desk.x", "desk.y"])),
        ("hosts[0].ports.x", json!({ "wire": {} })),
        ("hosts[0].ports.y", json!({ "wire": {} })),
        ("networks[0].over", json!(["round"])),
    ];
    let says = r#"network "mesh": it joins host "desk" to itself"#;
    assert_eq!(refused(changed(&round)), says);

    // A cable names a port as its host's, after a dot.
    let mut dotted = whole();
    dotted.hosts[1]
        .ports
        .insert("eth.0".into(), Port::default());
    let says = r#"host "tower": port "eth.0": it has a dot in its name, which parts a host from its port in tower.eth.0"#;
    assert_eq!(refused(Ok(dotted)), says);

    let mut unoffered = whole();
    unoffered.hosts[0]
        .ports
        .get_mut("left")
        .unwrap()
        .offers
        .clear();
    let says = r#"network "mesh": port "left" of host "desk" doesn't offer "wire", which "fewest-hops" uses"#;
    assert_eq!(refused(Ok(unoffered)), says);
}

/// Every host of a network is reached from every other over it: one whose cables fall in two is two networks.
#[test]
fn a_network_in_two_parts_is_refused() {
    let (mut line, profile) = testing::layout("line");
    line.networks[0].over.remove(1);
    let why = line.resolve::<Kinds>(&profile).unwrap_err().to_string();
    let says = r#"network "cables": nothing on it leads from "a" to "c" and back"#;
    assert_eq!(why, says);

    // Where its transport doesn't forward, hosts that others reach need no way to each other.
    let (mut star, profile) = testing::layout("star");
    star.networks[0].kind = "direct".into();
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

/// Two networks over one cable use the same lanes, so that what one sends slows the other.
#[test]
fn networks_over_one_cable_share_its_lanes() {
    let (mut pair, profile) = testing::layout("pair-fast");
    let mut second = pair.networks[0].clone();
    second.name = Some("second".into());
    pair.networks.push(second);
    let resolved = pair.resolve::<Kinds>(&profile).unwrap();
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
        let resolved = costs(path, to).and_then(|costs| whole().resolve::<Kinds>(&costs));
        let why = resolved.map(drop).unwrap_err().to_string();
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

/// Which kinds a program knows is a type: one alone does as well.
#[test]
fn one_kind_is_enough_for_a_network_of_it() {
    let (pair, profile) = testing::layout("pair-fast");
    pair.resolve::<Direct>(&profile).unwrap();
    let why = pair.resolve::<(Inside, FewestHops)>(&profile).unwrap_err();
    assert!(
        why.to_string()
            .contains(r#"no kind "direct" among those given (inside, fewest-hops)"#)
    );
}
