//! What ports lead to, matched: cables, or why there is none.

use std::assert_matches;

use rheon_topology::{
    Error, FoundNetwork, Gathered, Kinds as SomeKinds, MissingHost, Profile, Resolved, Result,
    Topology,
    description::Host,
    testing::{Direct, FewestHops, Kinds, NotTwo},
};
use serde_json::{Value, json};

/// Hosts, each with what its ports are, all with the kinds `kinds`.
fn hosts(kinds: &[&str], hosts: Value) -> Topology {
    let Value::Object(hosts) = hosts else {
        panic!("{hosts}")
    };
    let hosts = hosts.into_iter().map(|(name, ports)| {
        let host = json!({ "name": name, "networks": kinds, "ports": ports });
        serde_json::from_value::<Host>(host).unwrap()
    });
    Topology {
        hosts: hosts.collect(),
    }
}

/// Ports that offer a wire, each with what it leads to.
fn wired(ports: Value) -> Value {
    let Value::Object(ports) = ports else {
        panic!("{ports}")
    };
    let ports = ports.into_iter().map(|(name, to)| {
        let port = match to {
            Value::Null => json!({ "wire": {} }),
            to => json!({ "to": to, "wire": {} }),
        };
        (name, port)
    });
    Value::Object(ports.collect())
}

fn port(host: &str, port: &str) -> Value {
    json!({ "host": host, "port": port })
}

fn resolve<K: SomeKinds>(topology: &Topology) -> Result<Resolved> {
    topology.resolve::<K>(&Profile::default())
}

/// The links of `network`, each as `a.x-b.y`.
fn links(resolved: &Resolved, network: &FoundNetwork) -> Vec<String> {
    let joints = network.joints.iter().map(|joint| {
        let ports = joint.ports.as_ref().unwrap();
        let ends = [0, 1].map(|at| {
            let host = &resolved.topology().hosts[network.hosts[joint.hosts[at]]];
            format!("{}.{}", host.name, ports[at])
        });
        ends.join("-")
    });
    joints.collect()
}

/// Every network's name with its links.
fn networks(resolved: &Resolved) -> Vec<(&str, Vec<String>)> {
    let networks = resolved.networks().iter();
    networks
        .map(|network| (network.name.as_str(), links(resolved, network)))
        .collect()
}

/// What the hosts "a" and "b" say of their ports, and the cables that this comes to, or why it is refused.
type Case = (Value, Value, Result<Vec<&'static str>, &'static str>);

fn come_to(cases: impl IntoIterator<Item = Case>) {
    for (a, b, comes_to) in cases {
        let case = format!("{a} and {b}");
        let [a, b] = [a, b].map(wired);
        let resolved = resolve::<Direct>(&hosts(&["direct"], json!({ "a": a, "b": b })));
        let found = resolved.map(|resolved| {
            let networks = networks(&resolved).into_iter();
            networks.flat_map(|(_, links)| links).collect::<Vec<_>>()
        });
        match comes_to {
            Ok(links) => assert_eq!(found.unwrap(), links, "{case}"),
            Err(why) => assert_eq!(found.unwrap_err().to_string(), why, "{case}"),
        }
    }
}

#[test]
fn two_ends_that_agree_are_a_cable() {
    let any = |to: &str| json!(to);
    come_to([
        // Each names the other host.
        (
            json!({ "x": any("b") }),
            json!({ "y": any("a") }),
            Ok(vec!["a.x-b.y"]),
        ),
        // One names the port; the other the host, the port, or nothing.
        (
            json!({ "x": port("b", "y") }),
            json!({ "y": any("a") }),
            Ok(vec!["a.x-b.y"]),
        ),
        (
            json!({ "x": port("b", "y") }),
            json!({ "y": port("a", "x") }),
            Ok(vec!["a.x-b.y"]),
        ),
        (
            json!({ "x": port("b", "y") }),
            json!({ "y": null, "z": null }),
            Ok(vec!["a.x-b.y"]),
        ),
        // Of two cables one is said by its port, which leaves the other.
        (
            json!({ "x1": any("b"), "x2": port("b", "y1") }),
            json!({ "y1": any("a"), "y2": any("a") }),
            Ok(vec!["a.x1-b.y2", "a.x2-b.y1"]),
        ),
    ]);
}

#[test]
fn two_ends_that_disagree_or_say_too_little_are_refused() {
    let any = |to: &str| json!(to);
    come_to([
        // Several, and none says which.
        (
            json!({ "x1": any("b"), "x2": any("b") }),
            json!({ "y1": any("a"), "y2": any("a") }),
            Err(
                "several ports of a and b lead to the other: a.x1, a.x2, b.y1, b.y2: say which port each leads to",
            ),
        ),
        (
            json!({ "x1": any("b"), "x2": any("b") }),
            json!({ "y": any("a") }),
            Err(
                "several ports of a and b lead to the other: a.x1, a.x2, b.y: say which port each leads to",
            ),
        ),
        // No way back.
        (
            json!({ "x": any("b") }),
            json!({ "y": null }),
            Err("a.x leads to b, but no port of b that is left leads back"),
        ),
        (
            json!({ "x1": port("b", "y"), "x2": any("b") }),
            json!({ "y": any("a") }),
            Err("a.x2 leads to b, but no port of b that is left leads back"),
        ),
        // Not there.
        (
            json!({ "x": any("c") }),
            json!({}),
            Err("a.x leads to c, which isn't here"),
        ),
        (
            json!({ "x": port("b", "z") }),
            json!({ "y": any("a") }),
            Err("a.x leads to b.z, which b doesn't have"),
        ),
        (
            json!({ "x": any("a") }),
            json!({}),
            Err("a.x leads to its own host"),
        ),
        (
            json!({ "x": port("a", "x") }),
            json!({}),
            Err("a.x leads to its own host"),
        ),
        // They disagree.
        (
            json!({ "x1": port("b", "y"), "x2": null }),
            json!({ "y": port("a", "x2") }),
            Err("a.x1 leads to b.y, but b.y leads to a.x2"),
        ),
        (
            json!({ "x": port("b", "y") }),
            json!({ "y": { "switch": "lan" } }),
            Err("a.x leads to b.y, but b.y leads to switch lan"),
        ),
        (
            json!({ "x1": port("b", "y"), "x2": port("b", "y") }),
            json!({ "y": null }),
            Err("both a.x1 and a.x2 lead to b.y"),
        ),
    ]);

    // A third host at the port of a cable.
    let taken = json!({
        "a": wired(json!({ "x": port("b", "y") })),
        "b": wired(json!({ "y": null })),
        "c": wired(json!({ "z": port("b", "y") })),
    });
    let why = resolve::<Direct>(&hosts(&["direct"], taken)).unwrap_err();
    assert_eq!(why.to_string(), "both a.x and c.z lead to b.y");
}

/// All that lead to one switch are joined, but a host not to itself; one alone is likelier a mistake.
#[test]
fn a_switch_joins_all_that_lead_to_it() {
    let lan = || json!({ "switch": "lan" });
    let three = json!({
        "a": wired(json!({ "x": lan() })),
        "b": wired(json!({ "y": lan() })),
        "c": wired(json!({ "z1": lan(), "z2": lan() })),
    });
    let resolved = resolve::<Direct>(&hosts(&["direct"], three)).unwrap();
    let owned = |links: &[&str]| {
        links
            .iter()
            .map(|&link| link.to_owned())
            .collect::<Vec<_>>()
    };
    assert_eq!(
        networks(&resolved),
        [
            // Another port of "c" is for a second network. Both begin at the port of "a", so both ends tell them apart.
            (
                "direct:a.x-b.y",
                owned(&["a.x-b.y", "a.x-c.z1", "b.y-c.z1"])
            ),
            ("direct:a.x-c.z2", owned(&["a.x-c.z2", "b.y-c.z2"])),
        ]
    );

    let refused = |all: Value| {
        resolve::<Direct>(&hosts(&["direct"], all))
            .unwrap_err()
            .to_string()
    };
    let one = json!({ "a": wired(json!({ "x": lan() })), "b": {} });
    assert_eq!(refused(one), r#"only a.x leads to switch "lan""#);
    // What they say that they are for is told.
    let of = |name: &str| json!({ "x": says(&lan(), &json!({ "network": name })) });
    assert_eq!(
        refused(json!({ "a": of("fast"), "b": of("slow") })),
        r#"no other port at switch "lan" can be linked to a.x by one of the leader's kinds, ["direct"]; a.x says network "fast" of "wire", b.x says network "slow" of "wire""#
    );
    let own = json!({ "a": wired(json!({ "x1": lan(), "x2": lan() })), "b": {} });
    assert!(refused(own).starts_with(r#"no other port at switch "lan" can be linked to a.x1"#));
}

/// The leader's host comes first, then breadth first by ports' names, at a switch by hosts' names, then who is left by name.
#[test]
fn hosts_are_in_the_order_that_ports_lead_to_them() {
    let lan = || json!({ "switch": "lan" });
    let all = json!({
        "leader": wired(json!({ "1": "z", "2": lan() })),
        "a-far": wired(json!({ "1": "z" })),
        "b-lan": wired(json!({ "1": lan() })),
        "a-lan": wired(json!({ "1": lan() })),
        "z": wired(json!({ "1": "leader", "2": "a-far" })),
        "y-alone": {},
        "x-alone": {},
    });
    let mut topology = hosts(&["direct"], all);
    let leader = topology.hosts.iter().position(|host| host.name == "leader");
    topology.hosts.swap(0, leader.unwrap());
    let resolved = resolve::<Direct>(&topology).unwrap();
    let names = resolved
        .topology()
        .hosts
        .iter()
        .map(|host| host.name.as_str());
    assert_eq!(
        names.collect::<Vec<_>>(),
        [
            "leader", "z", "a-lan", "b-lan", "a-far", "x-alone", "y-alone"
        ]
    );
}

/// Two hosts are joined once on a network: a second cable is for a second one, and so on; those of a round that hang together are one.
#[test]
fn parallel_cables_are_for_networks_of_their_own() {
    let to = |host: &str, at: &str| port(host, at);
    let chain = json!({
        "a": wired(json!({ "1": to("b", "1"), "2": to("b", "2"), "3": to("b", "3") })),
        "b": wired(json!({ "1": null, "2": null, "3": null, "4": to("c", "4"), "5": to("c", "5") })),
        "c": wired(json!({ "4": null, "5": null, "6": to("d", "6") })),
        "d": wired(json!({ "6": null })),
    });
    let resolved = resolve::<FewestHops>(&hosts(&["fewest-hops"], chain)).unwrap();
    let owned = |links: &[&str]| {
        links
            .iter()
            .map(|&link| link.to_owned())
            .collect::<Vec<_>>()
    };
    assert_eq!(
        networks(&resolved),
        [
            ("fewest-hops:a.1", owned(&["a.1-b.1", "b.4-c.4", "c.6-d.6"])),
            ("fewest-hops:a.2", owned(&["a.2-b.2", "b.5-c.5"])),
            ("fewest-hops:a.3", owned(&["a.3-b.3"])),
        ]
    );
}

/// A port of `a`, or of another, whose wire is for what `says`.
fn says(to: &Value, says: &Value) -> Value {
    json!({ "to": to, "wire": says })
}

/// A network that ports name is of all links that say so, and is formed before the others are counted.
#[test]
fn a_named_network_is_what_its_ports_say() {
    let fast = json!({ "network": "fast" });
    let run = |second: &Value| {
        let all = json!({
            "a": { "1": says(&port("b", "1"), &fast), "2": says(&port("b", "2"), &json!({})) },
            "b": { "1": says(&json!("a"), &fast), "2": says(&json!("a"), second), "3": says(&json!("c"), &json!({})) },
            "c": { "3": says(&json!("b"), &json!({})) },
        });
        resolve::<Kinds>(&hosts(&["fewest-hops", "direct"], all))
    };

    // The cable that is left between "a" and "b" is the first of its kind, so it is one with the other.
    let resolved = run(&json!({})).unwrap();
    assert_eq!(
        networks(&resolved),
        [
            ("fast", vec!["a.1-b.1".to_owned()]),
            ("fewest-hops:a.2", vec!["a.2-b.2".into(), "b.3-c.3".into()]),
        ]
    );

    let two = json!({
        "a": { "1": says(&json!("b"), &fast) },
        "b": { "1": says(&json!("a"), &json!({ "network": "slow" })) },
    });
    let why = resolve::<Kinds>(&hosts(&["direct"], two)).unwrap_err();
    assert_eq!(
        why.to_string(),
        r#"a.1 and b.1: of "wire" one says network "fast", and the other network "slow""#
    );
    let why = run(&json!({ "network": "slow" })).unwrap_err().to_string();
    assert_eq!(
        why,
        r#"a.2 and b.2: of "wire" one says nothing, and the other network "slow""#
    );
    let why = run(&json!({ "kind": "direct" })).unwrap_err().to_string();
    assert_eq!(
        why,
        r#"a.2 and b.2: of "wire" one says nothing, and the other kind "direct""#
    );
}

/// Two networks of one kind, told apart by their names, meet at one host: neither leads on over the other.
#[test]
fn named_networks_of_one_kind_meet_at_a_host() {
    let of = |name: &str| json!({ "network": name });
    let cable = |to: &str, name: &str| says(&json!(to), &of(name));
    let all = json!({
        "a": { "1": cable("b", "x") },
        "b": { "1": cable("a", "x"), "2": cable("c", "y") },
        "c": { "1": cable("b", "y"), "2": cable("d", "y") },
        "d": { "1": cable("c", "y") },
    });
    let resolved = resolve::<FewestHops>(&hosts(&["fewest-hops"], all)).unwrap();
    assert_eq!(
        networks(&resolved),
        [
            ("x", vec!["a.1-b.1".to_owned()]),
            ("y", vec!["b.2-c.1".into(), "c.2-d.1".into()]),
        ]
    );

    let pairs = resolved.pairs().iter();
    let pairs: Vec<_> = pairs
        .map(|pair| (pair.network, pair.hosts, pair.paths[0].stages.len()))
        .collect();
    assert_eq!(
        pairs,
        [
            (0, [0, 1], 1),
            (1, [1, 2], 1),
            (1, [1, 3], 2),
            (1, [2, 3], 1)
        ]
    );
}

#[test]
fn a_named_network_that_cant_be_is_refused() {
    let pair = |of_first: Value, of_second: Value, kinds: &[&str]| {
        let all = json!({
            "a": { "1": says(&port("b", "1"), &of_first), "2": says(&port("b", "2"), &of_second) },
            "b": { "1": says(&json!("a"), &of_first), "2": says(&json!("a"), &of_second) },
        });
        resolve::<Kinds>(&hosts(kinds, all))
            .map(drop)
            .unwrap_err()
            .to_string()
    };
    let both = ["fewest-hops", "direct"];
    let fast = || json!({ "network": "fast" });

    assert_eq!(
        pair(fast(), fast(), &both),
        r#"network "fast": it joins "a" and "b" twice, by ["1", "1"] and ["2", "2"]: a second link is for another network"#
    );
    assert_eq!(
        pair(
            fast(),
            json!({ "network": "fast", "kind": "direct" }),
            &both
        ),
        r#"network "fast" would be of several kinds, ["direct", "fewest-hops"]: say which at its ports"#
    );
    // A kind that the hosts can't connect, and one that uses something else.
    for kind in ["quickest", "apart"] {
        let why = pair(json!({ "kind": kind }), json!({}), &["direct", "apart"]);
        assert_eq!(
            why,
            format!(
                r#"a.1 and b.1: of "wire" both say kind "{kind}", which the leader and both hosts have no kind to connect with"#
            )
        );
    }

    let parts = json!({
        "a": { "1": says(&json!("b"), &fast()) },
        "b": { "1": says(&json!("a"), &fast()) },
        "c": { "1": says(&json!("d"), &fast()) },
        "d": { "1": says(&json!("c"), &fast()) },
    });
    let why = resolve::<Kinds>(&hosts(&both, parts))
        .unwrap_err()
        .to_string();
    assert_eq!(
        why,
        r#"network "fast": nothing on it leads from "a" to "c" and back"#
    );
}

/// At a switch, ports that are for other networks aren't linked; and each two hosts take the first kind that both can connect.
#[test]
fn a_switch_has_networks_of_several_kinds() {
    let at = |of: Value| json!({ "1": says(&json!({ "switch": "lan" }), &of) });
    let mut topology = hosts(
        &["fewest-hops", "direct"],
        json!({ "a": at(json!({})), "b": at(json!({})), "c": at(json!({})) }),
    );
    topology.hosts[2].networks = vec!["direct".into()];
    let resolved = resolve::<Kinds>(&topology).unwrap();
    assert_eq!(
        networks(&resolved),
        [
            ("fewest-hops:a.1", vec!["a.1-b.1".to_owned()]),
            ("direct:a.1", vec!["a.1-c.1".into(), "b.1-c.1".into()]),
        ]
    );

    // Two named networks of two hosts each at one switch.
    let of = |name: &str| at(json!({ "network": name }));
    let all = json!({ "a": of("x"), "b": of("y"), "c": of("x"), "d": of("y") });
    let resolved = resolve::<Kinds>(&hosts(&["direct"], all)).unwrap();
    assert_eq!(
        networks(&resolved),
        [
            ("x", vec!["a.1-c.1".to_owned()]),
            ("y", vec!["b.1-d.1".into()]),
        ]
    );
}

/// A kind of each link makes one of each, at a switch too.
#[test]
fn a_kind_may_have_a_network_for_each_link() {
    let socket = |to: Value| json!({ "1": { "to": to, "socket": {} } });
    let lan = || socket(json!({ "switch": "lan" }));
    let all = json!({ "a": lan(), "b": lan(), "c": lan() });
    let resolved = resolve::<Kinds>(&hosts(&["apart"], all)).unwrap();
    let names = networks(&resolved).into_iter().map(|(name, _)| name);
    assert_eq!(
        names.collect::<Vec<_>>(),
        ["apart:a.1-b.1", "apart:a.1-c.1", "apart:b.1"]
    );

    // Unless their ports say that all are for one, which it can't connect.
    let of_one = json!({ "1": { "to": { "switch": "lan" }, "socket": { "network": "one" } } });
    let all = json!({ "a": of_one, "b": of_one, "c": of_one });
    let why = resolve::<Kinds>(&hosts(&["apart"], all)).unwrap_err();
    assert_eq!(why.to_string(), r#"network "one": 3 hosts, not two"#);

    // The kind's own reason is kept as it gave it.
    let Error::OfNetwork { source, .. } = why else {
        panic!("{why:?}")
    };
    assert_matches!(*source, Error::Kind(why) if why.downcast_ref() == Some(&NotTwo(3)));
}

/// A cable that no kind fits is refused: the hosts have none in common, the leader lacks it, or the ports offer different things.
#[test]
fn a_cable_that_nothing_uses_is_refused() {
    let pair = |a: Value, b: Value| {
        let ends = json!({ "a": { "x": a }, "b": { "y": b } });
        hosts(&["direct"], ends)
    };
    let to = |host: &str, interface: &str| json!({ "to": host, interface: {} });
    let says = r#"a.x and b.y have no kind of network in common that uses what both offer, of the leader's ["direct"]"#;

    let mut other = pair(to("b", "wire"), to("a", "wire"));
    other.hosts[1].networks = vec!["fewest-hops".into()];
    assert_eq!(resolve::<Kinds>(&other).unwrap_err().to_string(), says);

    let unlike = pair(to("b", "wire"), to("a", "socket"));
    assert_eq!(resolve::<Kinds>(&unlike).unwrap_err().to_string(), says);

    // What one end says a network of, the other has to offer.
    let named = pair(
        json!({ "to": "b", "wire": { "network": "fast" } }),
        to("a", "socket"),
    );
    assert_eq!(
        resolve::<Kinds>(&named).unwrap_err().to_string(),
        r#"a.x and b.y: of "wire" one says network "fast", and the other nothing"#
    );
}

/// A kind without ports is over no cable, whatever a port offers.
#[test]
fn a_kind_without_ports_uses_no_cable() {
    let offers = |to: &str| json!({ "1": { "to": to, "": {}, "wire": {} } });
    let topology = hosts(
        &["inside", "direct"],
        json!({ "a": offers("b"), "b": offers("a") }),
    );
    let resolved = resolve::<Kinds>(&topology).unwrap();
    let names = resolved.networks().iter().map(|network| &network.name);
    assert_eq!(names.collect::<Vec<_>>(), ["direct:a.1", "inside"]);
}

/// Kinds without ports join all hosts that can connect them, if there are two.
#[test]
fn a_network_without_ports_is_of_all_that_can_connect_it() {
    let mut topology = hosts(&["inside"], json!({ "a": {}, "b": {}, "c": {}, "d": {} }));
    topology.hosts[1].networks.clear();
    let resolved = resolve::<Kinds>(&topology).unwrap();
    let [inside] = resolved.networks() else {
        panic!("{:?}", resolved.networks());
    };
    assert_eq!(
        (inside.name.as_str(), &*inside.hosts),
        ("inside", &[0, 2, 3][..])
    );
    assert_eq!(resolved.pairs().len(), 3);
    assert_eq!(inside.joints[0].ports, None);

    topology.hosts.truncate(2);
    assert_eq!(resolve::<Kinds>(&topology).unwrap().networks(), []);
}

/// A leader waits for whom ports lead to, one host after another, and for whom it names; who comes unasked is told of.
#[test]
fn a_leader_waits_for_whom_ports_lead_to() {
    let all = json!({
        "desk": wired(json!({ "left": "tower", "right": { "switch": "lan" } })),
        "tower": wired(json!({ "left": "desk", "right": "shelf" })),
        "shelf": wired(json!({ "left": "tower" })),
        "relay": wired(json!({ "left": { "switch": "lan" } })),
        "stray": wired(json!({ "left": "nowhere" })),
    });
    let all = hosts(&["direct"], all).hosts;
    let of = |names: &[&str]| Topology {
        hosts: names
            .iter()
            .map(|name| all.iter().find(|host| host.name == *name).unwrap().clone())
            .collect(),
    };
    let missing = |host: &str, by: Option<&str>| MissingHost {
        host: host.into(),
        by: by.map(str::to_owned),
    };

    let gathered = |names: &[&str]| of(names).gathered(["relay"]).unwrap();
    assert_eq!(
        gathered(&["desk"]).missing,
        [missing("relay", None), missing("tower", Some("desk.left"))]
    );
    // One that came early waits: whether it is needed is known once the tower is there. A stray's own peers aren't waited for.
    assert_eq!(
        gathered(&["desk", "shelf", "stray"]),
        Gathered {
            missing: vec![missing("relay", None), missing("tower", Some("desk.left"))],
            unneeded: vec!["shelf".into(), "stray".into()],
        }
    );
    assert_eq!(
        gathered(&["desk", "relay", "tower"]).missing,
        [missing("shelf", Some("tower.right"))]
    );
    assert_eq!(
        gathered(&["desk", "tower", "stray", "relay", "shelf"]),
        Gathered {
            missing: Vec::new(),
            unneeded: vec!["stray".into()],
        }
    );
    // Behind a switch nobody leads to it.
    assert_eq!(
        of(&["desk", "tower", "relay", "shelf"])
            .gathered([])
            .unwrap()
            .unneeded,
        ["relay"]
    );

    let twice = of(&["desk", "tower", "shelf", "tower"]).gathered([]);
    assert_eq!(twice.unwrap_err().to_string(), r#"two hosts named "tower""#);
}
