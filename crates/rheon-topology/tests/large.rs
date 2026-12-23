//! A cluster of many hosts in code.

use rheon_topology::{
    Cable, Cluster, Host, NetworkKind as _, Profile,
    description::{self, PortOf},
    testing::{FewestHops, MadeUp, Wire},
};

fn name(place: usize) -> String {
    format!("host-{place}")
}

/// The host at `place`, described as its own program would.
fn described(place: usize) -> Host<rheon_topology::Local> {
    let host = Host::local(name(place));
    host.device("gpu").driven_by(MadeUp(0)).host_memory();
    host
}

/// A ring of 32 hosts, of which each but the first describes itself.
#[test]
fn a_ring_of_32_hosts() {
    let first = described(0);
    let others: Vec<_> = (1..32).map(|place| Host::remote(name(place))).collect();

    let left = first.port("left").offers(Wire);
    let right = first.port("right").offers(Wire);
    let mut cables = vec![Cable::between(right, others[0].port("left"))];
    for pair in others.windows(2) {
        cables.push(Cable::between(pair[0].port("right"), pair[1].port("left")));
    }
    cables.push(Cable::between(others[30].port("right"), left));
    let ring = Cluster::new().network(&FewestHops.over(&cables));

    let own = |place: usize| -> description::Host {
        let host = described(place);
        host.port("left").offers(Wire);
        host.port("right").offers(Wire);
        host.description().unwrap()
    };
    let resolved = ring.resolve((1..32).map(own), &Profile::default()).unwrap();
    assert_eq!(resolved.joints(0).len(), 32);
    let far = resolved.pairs().iter().find(|pair| pair.hosts == [0, 16]);
    assert_eq!(far.unwrap().paths[0].stages.len(), 16);

    // A cable that isn't named is called by its ends.
    let last = PortOf {
        host: name(31),
        port: "right".into(),
    };
    let called = format!("{last}-host-0.left");
    assert!(resolved.topology().cables.contains_key(&called));
}
