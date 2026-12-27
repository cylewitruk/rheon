//! Many hosts in code.

use rheon_cluster::{
    Host, Profile, Topology,
    testing::{FewestHops, MadeUp, Wire},
};

fn name(place: usize) -> String {
    format!("host-{place}")
}

/// A ring of 32 hosts, each of which describes itself and says what it leads to.
#[test]
fn a_ring_of_32_hosts() {
    let hosts = (0..32).map(|place| {
        let host = Host::local(name(place));
        host.device("gpu").driven_by(MadeUp(0)).host_memory();
        for (port, to) in [("left", place + 31), ("right", place + 1)] {
            let beside = Host::remote(name(to % 32));
            host.port(port).offers(Wire).leads_to(&beside);
        }
        host.description()
            .unwrap()
            .connecting::<FewestHops>()
            .unwrap()
    });
    let ring = Topology {
        hosts: hosts.collect(),
    };

    let resolved = ring.resolve::<FewestHops>(&Profile::default()).unwrap();
    let [network] = resolved.networks() else {
        panic!("{:?}", resolved.networks());
    };
    assert_eq!(
        (network.name.as_str(), network.joints.len()),
        ("fewest-hops:host-0.left", 32)
    );

    let far = [0, resolved.host(&name(16)).unwrap()];
    let far = resolved.pairs().iter().find(|pair| pair.hosts == far);
    assert_eq!(far.unwrap().paths[0].stages.len(), 16);
}
