//! A description is read strictly, says the same in a file and in code, and what it names is there.

use rheon_settings::Layers;
use rheon_topology::{
    Compute, Device, Direct, Disk, GbitsS, GbytesS, Gflops, Gib, Group, Host, Link, Micros,
    Network, Priced, Rank, Rate, Rates, Result, Role, SharedLane, Topology, Work,
    testing::{self, KINDS},
};
use serde_json::{Value, json};

/// Every key there is.
const WHOLE: &str = r#"
[[hosts]]
name = "b"
memory_gib = 64
relay = { call_us = 10, gbytes_s = 20 }
devices = [{ name = "gpu", backend = "metal", memory = "host", compute = { call_us = 30, gbytes_s = 200, gflops = 900 } }]
disks = [{ name = "internal", gbytes_s = 5.5, delay_us = 80, at_once = 12 }]

[[hosts]]
name = "p"
devices = [
  { name = "shared", backend = "vulkan", memory = "host" },
  { name = "own", backend = "cuda", memory = "own", memory_gib = 8, copy = { call_us = 5, gbytes_s = 12 }, open = { ordinal = 0 } },
]

[[ranks]]
name = "b"
host = "b"
uses = ["gpu"]
reads = ["internal"]
holds = "b-experts.json"
pack = { call_us = 2, gbytes_s = 20 }
settings = { store = { gib = 36, readers = 12 } }

[[ranks]]
name = "p-own"
host = "p"
uses = ["own"]

[[ranks]]
name = "p-shared"
host = "p"
uses = ["shared"]

[[groups]]
name = "p-both"
ranks = ["p-own", "p-shared"]
split = "tensor"
settings = { shares = [2, 1] }

[[networks]]
name = "cables"
kind = "direct"
ranks = ["b", "p-own"]
links = [{ between = ["b", "p-own"], gbits_s = [20, 40], delay_us = 0.5, through = ["controller"] }]

[[networks]]
name = "switch"
kind = "direct"
ranks = ["b", "p-own", "p-shared"]
ports = { gbits_s = 10 }
delay_us = 60
connect = { addresses = { b = "10.0.0.1:7000" } }

[[lanes]]
name = "controller"
gbits_s = 40

[[roles]]
name = "main"
runs = "model"
on = ["b"]

[[roles]]
name = "experts"
runs = "experts"
on = ["b", "p-both"]
asked_by = ["main"]
message_kib = 32
settings = { note = "text" }
"#;

/// [`WHOLE`], in code.
fn whole() -> Result<Topology> {
    let micros = |micros: f64| Micros::try_from(micros);
    let work = |call: f64, rate: f64| {
        Ok::<_, rheon_topology::Error>(Work {
            call_us: Micros::try_from(call)?,
            gbytes_s: GbytesS::try_from(rate)?,
        })
    };
    let compute = Compute {
        call_us: micros(30.0)?,
        gbytes_s: GbytesS::try_from(200.0)?,
        gflops: Gflops::try_from(900.0)?,
    };

    let b = Host::new("b")
        .memory_gib(Gib::try_from(64.0)?)
        .relay(work(10.0, 20.0)?)
        .device(Device::in_host_memory("gpu", "metal").compute(compute))
        .disk(
            Disk::new("internal")
                .gbytes_s(GbytesS::try_from(5.5)?)
                .delay_us(micros(80.0)?)
                .at_once(12_usize),
        );
    let p = Host::new("p")
        .device(Device::in_host_memory("shared", "vulkan"))
        .device(
            Device::with_own_memory("own", "cuda")
                .memory_gib(Gib::try_from(8.0)?)
                .copy(work(5.0, 12.0)?)
                .open([("ordinal", 0)]),
        );
    let cable = Link::between("b", "p-own")
        .gbits_s([GbitsS::try_from(20.0)?, GbitsS::try_from(40.0)?])
        .delay_us(micros(0.5)?)
        .through(["controller"]);

    Ok(Topology::new()
        .host(b)
        .host(p)
        .rank(
            (Rank::new("b").host("b"))
                .uses(["gpu"])
                .reads(["internal"])
                .holds("b-experts.json")
                .pack(work(2.0, 20.0)?)
                .settings([("store", json!({ "gib": 36, "readers": 12 }))]),
        )
        .rank(Rank::new("p-own").host("p").uses(["own"]))
        .rank(Rank::new("p-shared").host("p").uses(["shared"]))
        .group(
            (Group::new("p-both", "tensor").ranks(["p-own", "p-shared"]))
                .settings([("shares", json!([2, 1]))]),
        )
        .network((Network::new("cables", "direct").ranks(["b", "p-own"])).link(cable))
        .network(
            (Network::new("switch", "direct").ranks(["b", "p-own", "p-shared"]))
                .ports(GbitsS::try_from(10.0)?)
                .delay_us(micros(60.0)?)
                .connect([("addresses", json!({ "b": "10.0.0.1:7000" }))]),
        )
        .lane(SharedLane::new("controller").gbits_s(GbitsS::try_from(40.0)?))
        .role(Role::new("main", "model").on(["b"]))
        .role(
            (Role::new("experts", "experts")
                .on(["b", "p-both"])
                .asked_by(["main"]))
            .message_kib(32)
            .settings([("note", "text")]),
        ))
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
    let resolved = described.and_then(|topology| topology.resolve(&KINDS));
    resolved.map(drop).unwrap_err().to_string()
}

#[test]
fn a_file_and_code_say_the_same() {
    let read = Layers::new().toml(WHOLE).read::<Topology>().unwrap();
    assert_eq!(read.unread, [""; 0]);
    let whole = whole().unwrap();
    assert_eq!(read.settings, whole);
    whole.resolve(&Direct).unwrap();

    // Written again, it reads the same.
    let written = serde_json::to_value(&whole).unwrap();
    let again = rheon_settings::strictly::<Topology>(&written).unwrap();
    assert_eq!((again.settings, again.unread), (whole, Vec::new()));
}

#[test]
fn costs_are_kept_in_whole_units() {
    let topology = whole().unwrap();
    let host = &topology.hosts[0];
    assert_eq!(host.memory_gib.unwrap().bytes(), 64 << 30);
    assert_eq!(host.relay.unwrap().call_us.nanos(), 10_000);
    assert_eq!(host.disks[0].gbytes_s.unwrap().per_second(), 5_500_000_000);

    let link = &topology.networks[0].links[0];
    let rates = link.gbits_s.map(Rates::each).unwrap();
    assert_eq!(rates.map(Rate::per_second), [2_500_000_000, 5_000_000_000]);
    assert_eq!(link.delay_us.unwrap().nanos(), 500);

    // Rounded to the nearest. As an `f64`, 0.5005 is a little less.
    let nanos = |micros: f64| Micros::try_from(micros).unwrap().nanos();
    assert_eq!(
        [0.0, 0.0004, 0.0006, 1.0, 2.5].map(nanos),
        [0, 0, 1, 1_000, 2_500]
    );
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

/// A rank's own settings go over its model's preset, table by table, and under the command line's.
#[test]
fn a_ranks_settings_are_a_layer() {
    let topology = whole().unwrap();
    let merged = (Layers::new().toml("[store]\ngib = 40\nkeep = \"recent\"\nreaders = 4"))
        .table(topology.ranks[0].settings.clone())
        .and_then(|layers| layers.change("store.readers=2"))
        .and_then(Layers::read::<Value>);
    assert_eq!(
        merged.unwrap().settings,
        json!({ "store": { "gib": 36, "keep": "recent", "readers": 2 } })
    );
}

#[test]
fn a_key_that_nothing_reads_is_listed() {
    let layers = Layers::new().toml(WHOLE).change("message_mib=1").unwrap();
    let layers = layers.change("hosts[0].cores=12").unwrap();
    let mut unread = layers.read::<Topology>().unwrap().unread;
    unread.sort();
    assert_eq!(unread, ["hosts.0.cores", "message_mib"]);
}

#[test]
fn a_wrong_value_is_refused_by_its_path() {
    let cases = [
        ("hosts[0].memory_gib", json!("64"), "hosts[0].memory_gib"),
        ("hosts[0].relay.call_us", json!(-1), "negative"),
        // Too little below zero for a nanosecond, or a byte.
        ("networks[1].delay_us", json!(-0.0001), "negative"),
        ("hosts[0].memory_gib", json!(-1e-12), "negative"),
        ("hosts[0].disks[0].at_once", json!(1.5), "at_once"),
        ("hosts[1].devices[0].memory", json!("shared"), "memory"),
        ("networks[0].links[0].gbits_s", json!(0), "above zero"),
        (
            "networks[0].links[0].gbits_s",
            json!([1, 2, 3]),
            "two in a list",
        ),
        ("lanes[0].gbits_s", json!(1e30), "too large"),
        ("roles[1].message_kib", json!(-4), "message_kib"),
    ];
    for (path, to, says) in cases {
        let why = changed(&[(path, to)]).map(drop).unwrap_err().to_string();
        assert!(why.contains(says), "{path}: {why}");
    }
    // Whether a device has memory of its own is always said.
    let unsaid = changed(&[(
        "hosts[1].devices",
        json!([{ "name": "own", "backend": "cuda" }]),
    )]);
    assert!(refused(unsaid).contains("memory"));
}

/// Holds each change of [`WHOLE`] to why it is refused.
fn refuses(cases: &[(&str, Value, &str)]) {
    for (path, to, says) in cases {
        let why = refused(changed(&[(path, to.clone())]));
        assert!(why.contains(says), "{path}: {why}");
    }
}

#[test]
fn a_name_that_isnt_there_is_refused() {
    refuses(&[
        ("ranks[0].host", json!("x"), r#"rank "b": no host "x""#),
        (
            "ranks[0].uses",
            json!(["own"]),
            r#"rank "b": no device "own" on host "b""#,
        ),
        ("ranks[0].reads", json!(["x"]), r#"rank "b": no disk "x""#),
        (
            "groups[0].ranks",
            json!(["p-own", "x"]),
            r#"group "p-both": no rank "x""#,
        ),
        (
            "groups[0].ranks",
            json!([]),
            r#"group "p-both": it names no rank"#,
        ),
        (
            "networks[1].kind",
            json!("x"),
            r#"no kind "x" among those given (direct, "#,
        ),
        (
            "networks[1].ranks",
            json!(["x"]),
            r#"network "switch": no rank "x""#,
        ),
        (
            "networks[0].links[0].between",
            json!(["b", "p-shared"]),
            r#"a link of "p-shared""#,
        ),
        (
            "networks[0].links[0].through",
            json!(["x"]),
            r#"no lane "x""#,
        ),
        (
            "roles[1].on",
            json!(["b", "x"]),
            r#"role "experts": no rank or group "x""#,
        ),
        (
            "roles[0].on",
            json!([]),
            r#"role "main": it names no rank or group"#,
        ),
        (
            "roles[1].asked_by",
            json!(["x"]),
            r#"role "experts": no role "x""#,
        ),
    ]);
}

#[test]
fn a_name_that_is_there_twice_is_refused() {
    let twice = json!([{ "name": "d" }, { "name": "d" }]);
    refuses(&[
        (
            "ranks[0].uses",
            json!(["gpu", "gpu"]),
            r#"rank "b": "gpu" is there twice"#,
        ),
        (
            "groups[0].ranks",
            json!(["b", "b"]),
            r#"group "p-both": "b" is there twice"#,
        ),
        (
            "groups[0].name",
            json!("b"),
            r#"a rank and a group named "b""#,
        ),
        (
            "groups[1]",
            json!({ "name": "p-both", "ranks": ["b"], "split": "tensor" }),
            r#"two groups named "p-both""#,
        ),
        (
            "roles[1].on",
            json!(["b", "b"]),
            r#"role "experts": "b" is there twice"#,
        ),
        ("hosts[1].name", json!("b"), r#"two hosts named "b""#),
        ("ranks[1].name", json!("b"), r#"two ranks named "b""#),
        (
            "roles[0].name",
            json!("experts"),
            r#"two roles named "experts""#,
        ),
        (
            "networks[0].name",
            json!("switch"),
            r#"two networks named "switch""#,
        ),
        (
            "networks[1].ranks",
            json!(["b", "p-own", "b"]),
            r#"network "switch": "b" is there twice"#,
        ),
        // Also on a host that no rank is on.
        (
            "hosts[2]",
            json!({ "name": "x", "disks": twice }),
            r#"host "x": two disks named "d""#,
        ),
    ]);
}

#[test]
fn what_has_no_meaning_is_refused() {
    let link = |a: &str, b: &str| json!({ "between": [a, b] });
    let both_ways = json!([link("b", "p-own"), link("p-own", "b")]);
    refuses(&[
        ("networks[0].links", json!([link("b", "b")]), "to itself"),
        ("networks[0].links", both_ways, "two links between"),
        ("networks[0].ports", json!({}), "links and ports"),
        (
            "hosts[0].devices[0].memory_gib",
            json!(8),
            "a size for its host's memory",
        ),
        // Work that needs itself.
        (
            "roles[0].asked_by",
            json!(["experts"]),
            r#"in a ring: ["main", "experts"]"#,
        ),
        (
            "roles[1].asked_by",
            json!(["experts"]),
            r#"in a ring: ["experts"]"#,
        ),
        // Nobody who asks can reach a group, or its first the rest.
        (
            "networks[1].ranks",
            json!(["b", "p-own"]),
            r#"group "p-both": no network leads from "p-own" to "p-shared""#,
        ),
    ]);

    let apart = changed(&[
        ("networks[0].links", json!([])),
        ("networks[0].ranks", json!(["b"])),
        ("networks[1].ranks", json!(["p-own", "p-shared"])),
    ]);
    let says = r#"role "experts": no network leads from "b", which asks for it, to "p-both""#;
    assert_eq!(refused(apart), says);

    // A rank alone, beside a group that can be reached.
    let apart = changed(&[
        ("hosts[2]", json!({ "name": "c" })),
        ("ranks[3]", json!({ "name": "c", "host": "c" })),
        ("roles[1].on", json!(["p-both", "c"])),
    ]);
    let says = r#"role "experts": no network leads from "b", which asks for it, to "c""#;
    assert_eq!(refused(apart), says);
}

#[test]
fn every_layout_resolves_with_every_cost_said() {
    for &(name, file) in testing::LAYOUTS {
        let resolved = testing::read(file).resolve(&KINDS);
        let resolved = resolved.unwrap_or_else(|error| panic!("{name}: {error}"));
        let (experts, asks) = (resolved.role("experts").unwrap(), resolved.endpoints(0)[0]);
        assert_eq!(
            resolved.askers(experts),
            [resolved.receives(asks)],
            "{name}"
        );
        let ways = resolved.ways(resolved.receives(asks), 16);
        assert_eq!(*ways.priced(), Priced::ByTime, "{name}");
    }
}
