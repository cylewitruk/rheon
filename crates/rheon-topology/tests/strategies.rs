//! Every way of splitting a model's work that rheon's issues propose can be described, whether or not anything runs it yet: who does
//! what, who asks whom, and how they reach each other.

use rheon_topology::{
    Device, Direct, GbitsS, Gib, Group, Host, Link, Memory, Micros, Network, Rank, Resolved, Role,
    Topology, json,
};

/// Ranks named by the letters of `ranks`, each on a host of its own with one GPU, all on one switch.
fn cluster(ranks: &str) -> Topology {
    let names: Vec<_> = ranks.chars().map(String::from).collect();
    let topology = names.iter().fold(Topology::new(), |topology, name| {
        let host = Host::new(name).device(Device::in_host_memory("gpu", "metal"));
        topology
            .host(host)
            .rank(Rank::new(name).host(name).uses(["gpu"]))
    });
    topology.network(Network::new("switch", "direct").ranks(names))
}

fn pair_of(name: &str) -> Group {
    Group::new(name, "tensor").ranks(name.chars().map(String::from))
}

/// Of a role: its endpoints by name, each with the rank that receives for it, and the ranks that ask for it.
fn role(resolved: &Resolved, name: &str) -> (Vec<(String, String)>, Vec<String>) {
    let role = resolved.role(name).unwrap();
    let rank = |place: usize| resolved.topology().ranks[place].name.clone();
    let on = resolved.endpoints(role).iter();
    let on = on.map(|&on| (resolved.name(on).to_owned(), rank(resolved.receives(on))));
    let askers = resolved.askers(role).iter().map(|&asks| rank(asks));
    (on.collect(), askers.collect())
}

/// Resolves `topology` and holds the role `name` to its endpoints, as `name` or `name>receiver`, and to its `askers`, by words. From
/// each asker a route leads, pair by pair, to each endpoint; one that it receives for itself needs no leg.
fn holds(topology: &Topology, name: &str, on: &str, askers: &str) {
    let resolved = topology.resolve(&Direct).unwrap();
    let (found, asking) = role(&resolved, name);
    let on = on
        .split_whitespace()
        .map(|on| on.split_once('>').unwrap_or((on, on)));
    let on: Vec<_> = on.map(|(on, to)| (on.to_owned(), to.to_owned())).collect();
    assert_eq!(found, on, "{name}");
    assert_eq!(
        asking,
        askers.split_whitespace().collect::<Vec<_>>(),
        "{name}"
    );

    let role = resolved.role(name).unwrap();
    let size = topology.roles[role].message_kib;
    for &asks in resolved.askers(role) {
        let ways = resolved.ways(asks, size);
        for &endpoint in resolved.endpoints(role) {
            let to = resolved.receives(endpoint);
            let route = ways.routes(to).next().unwrap();
            let come_to = route.iter().fold(asks, |at, &leg| {
                let pair = &resolved.pairs()[leg];
                pair.across(at).expect("a leg from where the last one led")
            });
            assert_eq!(come_to, to, "{name}: {route:?} from {asks}");
            assert_eq!(
                route.is_empty(),
                to == asks,
                "{name}: {route:?} from {asks}"
            );
        }
    }
}

#[test]
fn experts_on_several_ranks() {
    let topology = cluster("abcd")
        .role(Role::new("main", "model").on(["a"]))
        .role(
            Role::new("experts", "experts")
                .on(["a", "b", "c"])
                .asked_by(["main"]),
        );
    holds(&topology, "main", "a", "");
    holds(&topology, "experts", "a b c", "a");

    // "d" has no part, so it can only relay.
    let resolved = topology.resolve(&Direct).unwrap();
    let relays = (0..4).filter(|&rank| resolved.only_relays(rank));
    assert_eq!(relays.collect::<Vec<_>>(), [3]);
}

/// A pair that shares each expert's products is one endpoint, as a rank alone is, and there may be any number of them.
#[test]
fn experts_on_sub_clusters() {
    let topology = cluster("abcdef")
        .group(pair_of("cd").settings([("shares", json!([2, 1]))]))
        .group(pair_of("ef"))
        .role(Role::new("main", "model").on(["a"]))
        .role(
            Role::new("experts", "experts")
                .on(["a", "b", "cd", "ef"])
                .asked_by(["main"]),
        );
    holds(&topology, "experts", "a b cd>c ef>e", "a");

    // Each member is known, in order, with a way from any to any.
    let resolved = topology.resolve(&Direct).unwrap();
    let experts = resolved.endpoints(1);
    assert_eq!(resolved.members(&experts[2]), [2, 3]);
    assert!(!resolved.only_relays(3));
    let from_a_member = resolved.ways(3, 1024);
    assert_eq!(from_a_member.routes(2).next().unwrap().len(), 1);
    assert_eq!(from_a_member.routes(5).next().unwrap().len(), 1);
}

/// A host's GPU with memory of its own does one thing, and the one that shares the host's memory another.
#[test]
fn a_hosts_devices_with_a_role_each() -> rheon_topology::Result<()> {
    let host = Host::new("p")
        .memory_gib(Gib::try_from(64.0)?)
        .device(Device::in_host_memory("shared", "vulkan"))
        .device(
            Device::with_own_memory("own", "cuda")
                .memory_gib(Gib::try_from(8.0)?)
                .open([("ordinal", 0)]),
        );
    let topology = (Topology::new().host(host))
        .rank(Rank::new("p-own").host("p").uses(["own"]))
        .rank(Rank::new("p-shared").host("p").uses(["shared"]))
        .network(Network::new("inside", "direct").ranks(["p-own", "p-shared"]))
        .role(Role::new("main", "model").on(["p-own"]))
        .role(
            Role::new("experts", "experts")
                .on(["p-shared"])
                .asked_by(["main"]),
        );
    holds(&topology, "experts", "p-shared", "p-own");

    let resolved = topology.resolve(&Direct)?;
    assert_eq!([resolved.host(0), resolved.host(1)], [0, 0]);
    let device = |rank: usize| resolved.devices(rank).next().unwrap();
    assert_eq!(
        (device(0).memory, device(1).memory),
        (Memory::Own, Memory::Host)
    );
    assert_eq!(device(0).memory_gib.map(Gib::bytes), Some(8 << 30));
    assert_eq!(device(0).open["ordinal"], 0);
    Ok(())
}

/// Which of them runs which expert is the rank's own business: to others it is one endpoint.
#[test]
fn two_devices_behind_one_rank() {
    let mut topology = cluster("ap")
        .role(Role::new("main", "model").on(["a"]))
        .role(Role::new("experts", "experts").on(["p"]).asked_by(["main"]));
    topology.hosts[1]
        .devices
        .push(Device::with_own_memory("own", "cuda"));
    topology.ranks[1].uses.push("own".into());
    holds(&topology, "experts", "p", "a");

    let resolved = topology.resolve(&Direct).unwrap();
    let devices: Vec<_> = resolved
        .devices(1)
        .map(|device| device.name.as_str())
        .collect();
    assert_eq!(devices, ["gpu", "own"]);
}

/// The model's dense products are shared by a pair, of which one rank also runs experts by itself.
#[test]
fn products_shared_beside_experts() {
    let topology = cluster("abc")
        .group(pair_of("ab"))
        .role(Role::new("main", "model").on(["ab"]))
        .role(
            Role::new("experts", "experts")
                .on(["b", "c"])
                .asked_by(["main"]),
        );
    holds(&topology, "main", "ab>a", "");
    holds(&topology, "experts", "b c", "a");
}

/// Both the model and its draft layer, which is elsewhere, ask for the same experts.
#[test]
fn a_draft_layer_elsewhere() {
    let topology = cluster("abcd")
        .role(Role::new("main", "model").on(["a"]))
        .role(Role::new("draft", "draft").on(["d"]).asked_by(["main"]))
        .role(
            Role::new("experts", "experts")
                .on(["a", "b", "c"])
                .asked_by(["main", "draft"]),
        );
    holds(&topology, "draft", "d", "a");
    holds(&topology, "experts", "a b c", "a d");
}

#[test]
fn drafts_by_another_model() {
    let drafts = Role::new("drafts", "drafts").on(["b"]).asked_by(["main"]);
    let topology = cluster("ab")
        .role(Role::new("main", "model").on(["a"]))
        .role(drafts.settings([("model", "a-small-one")]));
    holds(&topology, "drafts", "b", "a");
    assert_eq!(topology.roles[1].settings["model"], "a-small-one");
}

#[test]
fn attention_over_parts_of_the_keys() {
    let topology = cluster("abc")
        .role(Role::new("main", "model").on(["a"]))
        .role(Role::new("keys", "keys").on(["b", "c"]).asked_by(["main"]));
    holds(&topology, "keys", "b c", "a");
}

/// Each stage may be a group, and each asks for experts itself.
#[test]
fn layers_in_stages() {
    let topology = cluster("abcdef")
        .group(pair_of("ab"))
        .group(pair_of("cd"))
        .role(Role::new("first", "model").on(["ab"]))
        .role(
            Role::new("rest", "layers")
                .on(["cd"])
                .asked_by(["first"])
                .message_kib(64),
        )
        .role(
            Role::new("experts", "experts")
                .on(["e", "f"])
                .asked_by(["first", "rest"]),
        );
    holds(&topology, "rest", "cd>c", "a");
    holds(&topology, "experts", "e f", "a c");

    // A stage's ranks may hand on their own parts, each to its opposite.
    let resolved = topology.resolve(&Direct).unwrap();
    for (from, to) in [(0, 2), (1, 3)] {
        assert_eq!(resolved.ways(from, 64).routes(to).next().unwrap().len(), 1);
    }
}

/// Copies of a pipeline keep to themselves, as each has roles of its own.
#[test]
fn copies_of_a_pipeline() {
    let mut topology = cluster("abcdefgh");
    for (copy, [first, last]) in [(1, ["ab", "cd"]), (2, ["ef", "gh"])] {
        let (model, layers) = (format!("first-{copy}"), format!("last-{copy}"));
        topology = (topology.group(pair_of(first)).group(pair_of(last)))
            .role(Role::new(&model, "model").on([first]))
            .role(Role::new(layers, "layers").on([last]).asked_by([model]));
    }
    holds(&topology, "last-1", "cd>c", "a");
    holds(&topology, "last-2", "gh>g", "e");

    // Also on networks of their own, where neither reaches the other. Pairs keep their numbers among all.
    topology.networks = vec![
        Network::new("left", "direct").ranks(["a", "b", "c", "d"]),
        Network::new("right", "direct").ranks(["e", "f", "g", "h"]),
    ];
    holds(&topology, "last-1", "cd>c", "a");
    holds(&topology, "last-2", "gh>g", "e");

    let resolved = topology.resolve(&Direct).unwrap();
    let of_second = resolved.ways(4, 16);
    assert!(!of_second.reach(0));
    let legs: Vec<_> = of_second.legs().map(|leg| leg.pair).collect();
    assert_eq!(legs, [6, 7, 8, 9, 10, 11]);
    assert_eq!(resolved.pairs()[7].ranks, [4, 6]);
    assert_eq!(of_second.routes(6).next().unwrap(), [7]);
}

/// Two ranks each lead conversations, and each has the other run some of its experts. An expert's owner has one number, whoever asks.
#[test]
fn several_leads() {
    let topology = cluster("abc")
        .role(Role::new("main", "model").on(["a", "b"]))
        .role(
            Role::new("experts", "experts")
                .on(["a", "b", "c"])
                .asked_by(["main"]),
        );
    holds(&topology, "experts", "a b c", "a b");

    // Each one's ways lead from it: so the pair between them is a leg either way.
    let resolved = topology.resolve(&Direct).unwrap();
    let between = |asks: usize| {
        let ways = resolved.ways(asks, 16);
        let mut legs = ways.legs();
        legs.find(|leg| leg.pair == 0).map(|leg| (leg.from, leg.to))
    };
    assert_eq!((between(0), between(1)), (Some((0, 1)), Some((1, 0))));
}

#[test]
fn prompts_read_apart() {
    let topology = cluster("ab")
        .role(Role::new("main", "model").on(["b"]))
        .role(Role::new("prompts", "prompts").on(["a"]).asked_by(["main"]));
    holds(&topology, "prompts", "a", "b");
}

/// Those who run experts ask a peer for records that it holds in memory.
#[test]
fn records_from_a_peer() {
    let topology = cluster("abc")
        .role(Role::new("main", "model").on(["a"]))
        .role(
            Role::new("experts", "experts")
                .on(["a", "b"])
                .asked_by(["main"]),
        )
        .role(
            Role::new("records", "records")
                .on(["c"])
                .asked_by(["experts"])
                .message_kib(1024),
        );
    holds(&topology, "records", "c", "a b");
}

/// Two cables between two ranks are two networks, and so two routes.
#[test]
fn two_cables_between_two_ranks() -> rheon_topology::Result<()> {
    let cable = |name: &str, rate: f64| {
        let link = Link::between("a", "b").gbits_s(GbitsS::try_from(rate)?);
        let network = Network::new(name, "direct").ranks(["a", "b"]).link(link);
        Ok::<_, rheon_topology::Error>(network.delay_us(Micros::try_from(4.0)?))
    };
    let mut topology = cluster("ab")
        .network(cable("first", 40.0)?)
        .network(cable("second", 80.0)?)
        .role(Role::new("main", "model").on(["a"]))
        .role(Role::new("experts", "experts").on(["b"]).asked_by(["main"]));
    topology.networks.remove(0);

    let resolved = topology.resolve(&Direct)?;
    let routes: Vec<_> = resolved.ways(0, 16).routes(1).collect();
    assert_eq!(routes, [[1], [0]]);
    Ok(())
}

/// Several endpoints may have one receiving rank: groups that share their first, and that rank itself. They stay apart.
#[test]
fn endpoints_that_share_a_rank() {
    let topology = cluster("abcd")
        .group(pair_of("ab"))
        .group(pair_of("ac"))
        .role(Role::new("main", "model").on(["d"]))
        .role(
            Role::new("experts", "experts")
                .on(["a", "ab", "ac", "d"])
                .asked_by(["main"]),
        );
    holds(&topology, "experts", "a ab>a ac>a d", "d");
}

/// A group may lie over two networks, in a model that asks nobody else for anything.
#[test]
fn a_group_over_two_networks() {
    let mut topology = cluster("abc")
        .group(Group::new("all", "tensor").ranks(["a", "b", "c"]))
        .role(Role::new("main", "model").on(["all"]));
    topology.networks = vec![
        Network::new("left", "direct").ranks(["a", "b"]),
        Network::new("right", "direct").ranks(["b", "c"]),
    ];
    let resolved = topology.resolve(&Direct).unwrap();
    assert_eq!(
        resolved
            .pairs()
            .iter()
            .map(|pair| pair.ranks)
            .collect::<Vec<_>>(),
        [[0, 1], [1, 2]]
    );
    assert_eq!(resolved.ways(0, 16).routes(2).collect::<Vec<_>>(), [[0, 1]]);

    // Without the second network its last rank is cut off.
    topology.networks.pop();
    let apart = topology.resolve(&Direct).unwrap_err().to_string();
    assert_eq!(apart, r#"group "all": no network leads from "a" to "c""#);
}
