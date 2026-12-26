//! An engine whose experts run on other hosts, each over a network of another kind, and what it does with a message that is too large for one.

use std::{path::Path, sync::Arc};

use jaccl_rs::fake::Fabric;
use rheon::{
    Dense, Engine,
    builder::{
        LinkedExperts, Requesting, ServedExperts,
        network::{Connected, Connecting, Connects, ConnectsOn, Limited, LinkError, Wiring},
        placement::HelperShare,
    },
    family::Tensors,
    safetensors::Checkpoint,
    sample::TokenEngine,
    testing::{MadeUpRouted, cores, slots, try_picks, worker},
};
use rheon_backend_cpu::Backend;
use rheon_cluster::{description, join::Start};
use rheon_core::Result;
use rheon_testing::cause;
use rheon_transport_jaccl::{JacclPair, JacclPairCopied, JacclRouted, Over, builder::OnFabric};
use serde_json::Value;

use super::{CopiedPair, all_let_go, cabled, kinds, on_each, soon, tuned};

/// What the engine reads, and how many tokens it then decodes: the first takes no step of its own.
pub type Prompt = (Vec<u32>, usize);

pub fn short() -> Prompt {
    (vec![3, 1, 4, 1, 5], 6)
}

/// The desk asks one other host over each kind of network.
const HOSTS: [&str; 4] = ["desk", "tower", "shelf", "attic"];
const EACH_KIND: [(&str, &str, &str); 3] = [
    ("set", "desk", "tower"),
    ("left", "desk", "shelf"),
    ("copied", "desk", "attic"),
];

/// Every kind, on the fabric.
pub type Three = (
    Over<JacclRouted, OnFabric>,
    Over<JacclPair, OnFabric>,
    CopiedPair,
);
type AnyOfThree = <Three as ConnectsOn<Backend>>::Link;

pub fn three(fabric: &Arc<Fabric>) -> Three {
    let (routed, pair) = kinds(fabric);
    (routed, pair, CopiedPair::on(fabric, JacclPairCopied::new()))
}

/// A network, by its name, and the bytes a message that it is held to.
type Held = (&'static str, u64);

/// This host's networks of `wirings` and its links over them, one held to less than its kind carries if `held` says so.
fn connected(
    fabric: &Arc<Fabric>,
    (start, own): (Start, &description::Host),
    wirings: Vec<Wiring>,
    held: Option<Held>,
) -> Connected<AnyOfThree, <Three as Connects>::Control> {
    // Room for every step here to land.
    let (routed, pair) = tuned(
        fabric,
        (
            JacclRouted::new(),
            JacclPair::new().with_small_frames(9, 17),
        ),
    );
    let copied = JacclPairCopied::new().with_small_frames(9, 17);
    let kinds = (routed, pair, CopiedPair::on(fabric, copied));
    let wirings = wirings.into_iter().map(|wiring| Wiring {
        largest: (held.filter(|(network, _)| wiring.name == *network))
            .map_or(wiring.largest, |(_, largest)| Some(largest)),
        ..wiring
    });

    let backend = Arc::new(Backend::new());
    let connecting = Connecting::of(start, kinds);
    connecting.connect(own, wirings, &backend, soon()).unwrap()
}

/// What `engine` picks after each of `prompts`, one after another, or why it can't read one.
pub fn runs(engine: &mut impl TokenEngine, prompts: &[Prompt]) -> Vec<Result<Vec<u8>>> {
    let run = |(prompt, new): &Prompt| try_picks(engine, prompt, *new);
    prompts.iter().map(run).collect()
}

/// The runs of the made-up model in `dir` on one device alone.
pub fn alone(dir: &Path, prompts: &[Prompt]) -> Vec<Vec<u8>> {
    let checkpoint = Checkpoint::read(dir).unwrap();
    let mut ready = Engine::for_model::<MadeUpRouted>()
        .with_tensors(Tensors::new(dir, &checkpoint).stored_as::<Dense>())
        .on(&cores())
        .with_experts(|experts| experts.cached_in(slots(12)))
        .build()
        .unwrap();
    let ran = runs(ready.engine(), prompts);
    ready.finish(Ok(())).unwrap();
    ran.into_iter().map(Result::unwrap).collect()
}

/// What the desk's engine did.
struct Did {
    runs: Vec<Result<Vec<u8>>>,
    /// What each of its links reports.
    reports: Vec<Value>,
}

/// What the desk's engine does with every expert on one of the hosts that `asks` has it ask, over networks of which one may be `held`.
fn over(
    dir: &Arc<Path>,
    asks: &'static [(&str, &str, &str)],
    held: Option<Held>,
    prompts: &[Prompt],
) -> Did {
    let fabric = Arc::new(Fabric::default());
    let (on, dir, prompts) = (Arc::clone(&fabric), Arc::clone(dir), prompts.to_vec());
    let names: Vec<_> = (HOSTS.into_iter())
        .filter(|host| asks.iter().any(|(_, from, to)| host == from || host == to))
        .collect();

    let mut ended = on_each(cabled(&names, asks), asks, move |start, own, wirings| {
        let connected = connected(&on, (start, own), wirings, held);
        let Connected {
            networks,
            mut links,
        } = connected;
        let checkpoint = Checkpoint::read(&dir).unwrap();
        let tensors = Tensors::new(&*dir, checkpoint).stored_as::<Dense>();

        if own.name != "desk" {
            let experts = ServedExperts::of_model::<MadeUpRouted>(tensors).cached_in(slots(12));
            let served = worker(&cores(), experts)
                .run_over(links.remove(0).link)
                .unwrap();
            networks.finish(soon()).unwrap();
            assert!(served.answered > 0, "{} answered nothing", own.name);
            return None;
        }

        let links: Vec<_> = links.into_iter().map(|linked| linked.link).collect();
        let mut ready = Engine::for_model::<MadeUpRouted>()
            .with_tensors(tensors)
            .on(&cores())
            .with_experts(|experts| {
                let linked = LinkedExperts::over(links).placed_by(HelperShare::of(1.0));
                experts.cached_in(slots(12)).provided_by(linked)
            })
            .build()
            .unwrap();
        let runs = runs(ready.engine(), &prompts);
        let counts = ready.counts().ranks;
        ready.finish(Ok(())).unwrap();
        networks.finish(soon()).unwrap();

        let report = <Limited<AnyOfThree> as Requesting<Backend>>::report;
        Some(Did {
            runs,
            reports: counts.values().map(|counts| report(counts)).collect(),
        })
    });
    all_let_go(&fabric);
    ended.remove("desk").flatten().expect("the desk's runs")
}

/// Replies land over the pair, and are copied over the other two.
#[test]
fn one_engine_asks_over_networks_of_unlike_kinds() {
    let made = MadeUpRouted::folder();
    let dir = Arc::from(&*made.0);
    let prompts = [short()];
    let want = alone(&dir, &prompts);

    let Did { runs, reports } = over(&dir, &EACH_KIND, None, &prompts);

    let ran: Vec<_> = runs.into_iter().map(Result::unwrap).collect();
    assert_eq!(ran, want);
    let [set, pair, copied] = reports.try_into().unwrap();
    assert!(pair["landed"].as_u64() > Some(0), "{pair}");
    for asked in [set, copied] {
        assert!(asked["requests"].as_u64() > Some(0), "{asked}");
        assert_eq!(asked["requests"], asked["replies"], "{asked}");
        assert!(asked.get("landed").is_none(), "{asked}");
    }
}

/// A step whose rows are too many for a network fails before they are sent, and says which network it is. The next is as if it hadn't been, also
/// if other hosts had been sent theirs.
#[test]
fn a_message_too_large_for_its_network_fails_its_step_alone() {
    // More than anything that is said as the engine is built, and less than this many rows, which a pair would have land.
    const LARGEST: u64 = 16 << 10;
    // Of so many different tokens that every host is asked in both layers.
    let long = (0..270).map(|at| at * 7 % 240).collect();
    let prompts = [short(), (long, 1), short()];
    let made = MadeUpRouted::folder();
    let dir = Arc::from(&*made.0);
    let want = alone(&dir, &prompts);

    // One host is asked over each kind, then all three, the last of which can't be.
    let singly = (0..EACH_KIND.len()).map(|at| &EACH_KIND[at..=at]);
    for asks in singly.chain([&EACH_KIND[..]]) {
        let (network, ..) = asks[asks.len() - 1];
        let free = over(&dir, asks, None, &prompts);
        let ran: Vec<_> = free.runs.into_iter().map(Result::unwrap).collect();
        assert_eq!(ran, want, "{network}, held to nothing");

        let held = over(&dir, asks, Some((network, LARGEST)), &prompts);
        let [before, large, after] = held.runs.try_into().unwrap();
        assert_eq!([before.unwrap(), after.unwrap()], [&*want[0], &*want[2]]);
        let error = large.unwrap_err();
        let LinkError::TooLarge {
            network: named,
            bytes,
            largest,
        } = cause(&error)
        else {
            panic!("{error}");
        };
        assert_eq!((named.as_str(), *largest), (network, LARGEST));
        assert!(*bytes as u64 > LARGEST, "{error}");

        // Of the two layers of that step the network was sent none, and the first host of three what is its of one. A pair whose replies land
        // counts no requests.
        let requests = |report: &Value| report["requests"].as_u64();
        let missing = free.reports.iter().zip(&held.reports);
        let missing = missing.map(|(free, held)| Some(requests(free)? - requests(held)?));
        let expected: &[_] = match network {
            "left" => &[None],
            _ if asks.len() == 1 => &[Some(2)],
            _ => &[Some(1), None, Some(2)],
        };
        assert_eq!(missing.collect::<Vec<_>>(), expected, "{network}");
    }
}
