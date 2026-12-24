//! Expert requests and replies between ranks over routed sets, every byte checked, first in one process and then on hosts: a routing
//! rank asks three serving ranks, one reached through another, for experts placed only on them. Each layer's whole route is recorded on
//! the routing rank, and each serving rank must have been asked exactly for its picks of it, step by step, and nothing when it had none;
//! what each end recorded must match; the routing rank's logits, kept rows, tokens and log probabilities must be one rank's; and each
//! serving rank's record, replayed to the same model alone, must give the same bytes. Each rank runs on the CPU or, on macOS, on Metal.
//! On hosts the same ranks run from the environment (`hosts_rank`, `hosts_replay`).

#![cfg(unix)]

use std::{
    collections::BTreeSet,
    env, fs,
    path::{Path, PathBuf},
    sync::{Arc, mpsc},
    thread,
    time::Duration,
};

use jaccl_rs::fake::{Fabric, FakeLink};
use rheon::{
    Dense, Engine, Error, ExpertKey, PickId, Result, Routing, TransportError,
    builder::{
        BuildError, BuildResult, LinkedExperts, Ready, RoutedEngine, provider::LinkedTo,
        sections::LinkSettings, store::OnDemand,
    },
    cpu,
    family::Tensors,
    parallel_expert::{Placement, unpack},
    safetensors::Checkpoint,
    sample::{Chooser, Limit, TokenEngine},
    testing::{
        Config, MadeUpRouted, ROUTED, Written, device_of, folder_of,
        forms::{Said, decoded},
        recording::{self, Exchanged, Recorded, Recording, Refused, RouteRecorder},
        routed_settings as settings,
        steps::{Stepped, stepped},
    },
    transport::{Requests as _, inproc},
};
use rheon_testing::{cause, folder::Folder};
use rheon_transport_jaccl::{
    PeerLink, RdmaLink, Routed,
    builder::{Connects, OnFabric, Rdma, RoutedRdma},
    in_process_ranks,
};
use serde_json::json;

/// Prompts read, of one row and of two, each then decoding.
const PROMPTS: [&[u32]; 2] = [&[70], &[1, 70]];
/// Tokens decoded after each.
const NEW: usize = 6;
/// Steps taken by hand: a prompt of two rows, then one decoded.
const STEPS: [&[u32]; 2] = [&[1, 70], &[33]];
/// The routing rank, as `jaccl-rs` numbers ranks.
const ROUTING: usize = 0;
/// The serving ranks, in the order the builder numbers them from 1: beside the routing rank, beside it again, and reached through
/// the second.
const SERVING: [usize; 3] = [1, 2, 3];
/// The graph: the routing rank between two, the third beyond the second.
const EDGES: [(usize, usize); 3] = [(0, 1), (0, 2), (2, 3)];
/// The change that has a rank's links, on Linux, receive and stage in memory the driver maps.
const MAPPED: &str = "link.mapped=[true,true]";
/// How long a run of ranks may take, in one process, before the test gives up on it.
const WATCHDOG: Duration = Duration::from_secs(120);

/// The backend a rank runs on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum On {
    Cpu,
    #[cfg(all(feature = "backend-metal", target_os = "macos"))]
    Metal,
}

impl On {
    /// As `RHEON_HARNESS_BACKEND` says: `cpu`, the default, or `metal`.
    fn from_env() -> Self {
        match env::var("RHEON_HARNESS_BACKEND").as_deref() {
            Err(_) | Ok("cpu") => Self::Cpu,
            #[cfg(all(feature = "backend-metal", target_os = "macos"))]
            Ok("metal") => Self::Metal,
            Ok(other) => panic!("a backend {other:?}"),
        }
    }
}

/// `$body` with `$backend` a new backend of the kind `$on` names.
macro_rules! on {
    ($on:expr, $backend:ident => $body:expr) => {
        match $on {
            On::Cpu => {
                let $backend = cpu::Backend::new();
                $body
            }
            #[cfg(all(feature = "backend-metal", target_os = "macos"))]
            On::Metal => {
                let $backend = rheon::metal::Backend::new().unwrap();
                $body
            }
        }
    };
}

/// The made-up routed model picking three of its six experts a row, its weights made the same on every host.
fn model() -> Folder {
    let config = Config {
        top: 3,
        ..Config::routed()
    };
    folder_of(&config, ROUTED, |_| false)
}

/// By layer, the builder rank that runs each expert: none on the routing rank, so that every pick is asked of another; each serving
/// rank some of layer 0's, and the third none of layer 1's.
fn placed() -> Written {
    Written(vec![vec![1, 1, 2, 2, 3, 3], vec![1, 2, 1, 2, 1, 2]])
}

/// [`placed`], as the pass places it.
fn placement() -> Placement {
    let Written(owners) = placed();
    Placement::new(0, (0..).zip(owners).collect())
}

/// What a rank that routes, or one alone, gives: what it leaves at each of [`STEPS`] taken by hand, and what it says of each of
/// [`PROMPTS`].
type Gave = (Stepped, Vec<Said>);

/// An engine of the made-up routed model whose model can be stepped by hand through its passes on its backend.
trait Gives: TokenEngine {
    /// Each of [`STEPS`], taken on a sequence of its own.
    fn stepped(&mut self) -> Result<Stepped>;
}

/// Engines of the made-up routed model, alone or split, step as [`stepped`] steps.
macro_rules! gives {
    ($($engine:ty),+) => {$(
        impl Gives for $engine {
            fn stepped(&mut self) -> Result<Stepped> {
                let (model, passes) = (self.model(), self.passes());
                Ok(stepped(self.backend(), (model, model.config()), model.state()?, passes, &STEPS))
            }
        }
    )+};
}

/// The routing rank's engine on backend `B`, its links' physical ones `P`.
type Split<B, P> = RoutedEngine<
    B,
    MadeUpRouted,
    Dense,
    Checkpoint<Vec<u8>>,
    LinkedTo<B, Recorded<PeerLink<P>>>,
    OnDemand,
    RouteRecorder,
>;

/// The engine of one rank alone on backend `B`.
type Alone<B> = RoutedEngine<B, MadeUpRouted, Dense, Checkpoint<Vec<u8>>, ()>;

gives!(
    Split<cpu::Backend, FakeLink>,
    Split<cpu::Backend, RdmaLink>,
    Alone<cpu::Backend>
);
#[cfg(all(feature = "backend-metal", target_os = "macos"))]
gives!(
    Split<rheon::metal::Backend, FakeLink>,
    Split<rheon::metal::Backend, RdmaLink>,
    Alone<rheon::metal::Backend>
);

/// What `engine` gives, stepping by hand first if `steps`.
fn gave(engine: &mut impl Gives, steps: bool) -> Result<Gave> {
    let stepped = if steps {
        engine.stepped()?
    } else {
        Stepped::new()
    };
    let said = PROMPTS.iter().map(|prompt| {
        TokenEngine::read(engine, prompt, &Chooser::greedy(), &Limit::None)?;
        decoded(engine, NEW)
    });
    Ok((stepped, said.collect::<Result<_>>()?))
}

/// What the model gives alone, on the backend `on` names.
fn alone(dir: &Path, on: On) -> Gave {
    let tensors = Checkpoint::read(dir).unwrap();
    on!(on, backend => {
        let mut ready = Engine::for_model::<MadeUpRouted>()
            .with_tensors(Tensors::new(dir, &tensors).stored_as::<Dense>())
            .on(&device_of(backend))
            .with_settings(settings(&[]))
            .build()
            .unwrap();
        let gave = gave(ready.engine(), true).unwrap();
        ready.finish(Ok(())).unwrap();
        gave
    })
}

/// What a rank came to.
#[derive(Debug)]
enum Came {
    /// The routing rank: what it gave, each layer's route as it was shown them, and what each link to a serving rank recorded, by
    /// builder rank from 1.
    Routed(Gave, Vec<(u16, Routing)>, Vec<Vec<Exchanged>>),
    /// A serving rank: what its link recorded.
    Served(Vec<Exchanged>),
    Forwarded,
}

/// What a rank does.
#[derive(Clone)]
enum Role {
    /// Routes; steps by hand first if it says so (stepping by hand panics on an exchange that fails).
    Routes(bool),
    /// Serves as this builder rank, refusing what this placement doesn't give it.
    Serves(u16, Placement),
    Forwards,
}

/// Runs this rank of the graph on the backend `$on` names, as `$role` says, over the routed set `$routed` connected by `$connects`, its
/// model in `$dir`; on Linux, its links receiving and staging in memory the driver maps if `$mapped`: what it came to.
macro_rules! rank {
    ($on:expr, $routed:expr, $connects:expr, $dir:expr, $role:expr, $mapped:expr $(,)?) => {
        (|| -> BuildResult<Came> {
            let (on, routed, connects, dir, role, mapped): (On, Routed, _, &Path, Role, bool) =
                ($on, $routed, $connects, $dir, $role, $mapped);
            if let Role::Forwards = role {
                routed.forwards_only()?;
                let routed = routed.mapped(mapped, mapped);
                Connects::connect(&mut connects.clone(), routed)?.relay()?;
                return Ok(Came::Forwarded);
            }
            let tensors = Checkpoint::read(dir)?;
            let changes: &[&str] = if mapped { &[MAPPED] } else { &[] };
            on!(on, backend => {
                let builder = Engine::for_model::<MadeUpRouted>()
                    .with_tensors(Tensors::new(dir, &tensors).stored_as::<Dense>())
                    .on(&device_of(backend))
                    .with_settings(settings(changes));
                match role {
                    Role::Routes(steps) => {
                        let (links, records): (Vec<_>, Vec<_>) = RoutedRdma::peers_by(routed, connects.clone())
                            .into_iter()
                            .map(Recording::new)
                            .unzip();
                        let (placed, recorder) = (placed(), RouteRecorder::default());
                        let mut ready = builder
                            .with_experts(|experts| experts.guessed_by(recorder.clone()))
                            .with_experts(|experts| experts.provided_by(LinkedExperts::over(links).placed_by(placed)))
                            .build()?;
                        let gave = gave(ready.engine(), steps);
                        let (gave, _) = Ready::finish(ready, gave)?;
                        let records = records.iter().map(recording::exchanged).collect();
                        Ok(Came::Routed(gave, recorder.routes(), records))
                    }
                    Role::Serves(number, refusing) => {
                        let link = RoutedRdma::peers_by(routed, connects.clone()).remove(0);
                        let (link, record) = Recording::new(link);
                        let link = link.refusing(refusing, number);
                        builder.serving_over(link).serve_experts()?;
                        Ok(Came::Served(recording::exchanged(&record)))
                    }
                    Role::Forwards => unreachable!("forwarded above"),
                }
            })
        })()
    };
}

/// The role of `jaccl-rs`'s rank `rank` in the graph, and its logical peers: a serving rank refuses what `refusing` doesn't give it.
fn role_of(rank: usize, refusing: &Placement, steps: bool) -> (Role, Vec<usize>) {
    if rank == ROUTING {
        return (Role::Routes(steps), SERVING.to_vec());
    }
    let number = SERVING.iter().position(|&serving| serving == rank).unwrap();
    let number = u16::try_from(number + 1).unwrap();
    (Role::Serves(number, refusing.clone()), vec![ROUTING])
}

/// A request for experts, as compared: its layer, its route's rows, each pick's row and expert, and the bits of their weights: all a
/// request carries of its picks.
type Asked = (u16, usize, Vec<(usize, u16)>, Vec<u32>);

/// What a placement asks rank `rank` for, of each route in `routes` in order, as the pass splits a route: the rank's picks, row by row
/// and then by expert; nothing of a route in which it has none.
fn expected(routes: &[(u16, Routing)], placement: &Placement, rank: u16) -> Vec<Asked> {
    let mut asked = Vec::new();
    for (layer, route) in routes {
        let mut picks: Vec<((PickId, u16), f32)> = Vec::new();
        for (row, picked) in route.rows.iter().enumerate() {
            for (position, &expert) in picked.ids.iter().enumerate() {
                if placement.owner(ExpertKey {
                    layer: *layer,
                    expert,
                }) == rank
                {
                    picks.push(((PickId { row, position }, expert), picked.weights[position]));
                }
            }
        }
        if picks.is_empty() {
            continue;
        }
        picks.sort_by_key(|&((_, expert), _)| expert);
        let (picks, weights): (Vec<(PickId, u16)>, Vec<f32>) = picks.into_iter().unzip();
        let picks = picks
            .into_iter()
            .map(|(pick, expert)| (pick.row, expert))
            .collect();
        asked.push((
            *layer,
            route.rows.len(),
            picks,
            weights.into_iter().map(f32::to_bits).collect(),
        ));
    }
    asked
}

/// The requests for experts in `record`: every message after the handshake's last, the placement, which is its only one tagged 0.
fn requests(record: &[Exchanged]) -> Vec<Asked> {
    let placed = record
        .iter()
        .position(|one| one.tag == 0)
        .expect("the placement told");
    let asked = record[placed + 1..].iter().map(|one| {
        let asked = unpack(&one.request).expect("a request for experts");
        let weights = asked
            .picks
            .weights
            .iter()
            .map(|weight| weight.to_bits())
            .collect();
        let picks = (asked.picks.picks.iter())
            .map(|(pick, expert)| (pick.row, *expert))
            .collect();
        (asked.layer, asked.picks.rows, picks, weights)
    });
    asked.collect()
}

/// Checks what each end recorded: each serving rank's record is what the routing rank recorded of its link to it, message by message,
/// every one answered.
#[track_caller]
fn records_agree(routing: &[Vec<Exchanged>], serving: &[(u16, Vec<Exchanged>)]) {
    assert_eq!(routing.len(), serving.len());
    for (number, served) in serving {
        let asked = &routing[usize::from(*number) - 1];
        assert_eq!(asked.len(), served.len(), "rank {number}'s messages");
        for (at, (asked, served)) in asked.iter().zip(served).enumerate() {
            assert_eq!(asked, served, "rank {number}'s message {at}");
            assert!(
                served.reply.is_ok(),
                "rank {number}'s message {at}: {:?}",
                served.reply
            );
        }
    }
}

/// Replays `record` to a rank that serves alone on the backend `on` names, of the model in `dir`: the record it makes.
fn replayed(dir: &Path, record: &[Exchanged], on: On) -> Vec<Exchanged> {
    let tensors = Checkpoint::read(dir).unwrap();
    let (asks, answers) = inproc::link();
    thread::scope(|scope| {
        let serving = scope.spawn(|| {
            on!(on, backend => Engine::for_model::<MadeUpRouted>()
                .with_tensors(Tensors::new(dir, &tensors).stored_as::<Dense>())
                .on(&device_of(backend))
                .with_settings(settings(&[]))
                .serving_over(answers)
                .serve_experts()
                .map(drop))
        });
        let again = recording::replay(&asks, record).unwrap();
        asks.stop(None).unwrap();
        serving.join().unwrap().unwrap();
        again
    })
}

/// The ranks of the graph in one process, each on the backend `on` gives its rank, each serving rank refusing what `refusing` doesn't
/// give it, the routing rank stepping by hand first if `steps`; within [`WATCHDOG`].
fn in_process(
    dir: &Path,
    refusing: &Placement,
    steps: bool,
    on: fn(usize) -> On,
) -> Vec<BuildResult<Came>> {
    let (dir, refusing) = (dir.to_path_buf(), refusing.clone());
    let (came, coming) = mpsc::channel();
    thread::spawn(move || {
        let fabric = Arc::new(Fabric::default());
        let fabric_of = OnFabric(Arc::clone(&fabric));
        let ranks = in_process_ranks(&fabric, 4, &EDGES, move |config| {
            let (role, peers) = role_of(config.rank(), &refusing, steps);
            rank!(
                on(config.rank()),
                Routed::new(config, 1, peers),
                &fabric_of,
                &dir,
                role,
                false,
            )
        });
        drop(came.send(ranks.unwrap()));
    });
    let came = coming.recv_timeout(WATCHDOG);
    came.unwrap_or_else(|error| panic!("ranks that didn't end: {error}"))
}

/// Runs the graph in one process, each rank on the backend `on` gives it, and checks every exchange: each serving rank was asked
/// exactly for its picks of each route, the cases the routes held, both ends' records, and each serving rank's record replayed alone on
/// its backend. What the routing rank gave.
fn every_exchange_checked(dir: &Path, on: fn(usize) -> On) -> Gave {
    let mut serving = Vec::new();
    let mut routing = None;
    for (rank, came) in in_process(dir, &placement(), true, on)
        .into_iter()
        .enumerate()
    {
        match came.unwrap_or_else(|error| panic!("rank {rank}: {error}")) {
            Came::Routed(gave, routes, records) => routing = Some((gave, routes, records)),
            Came::Served(record) => {
                let number = SERVING.iter().position(|&serving| serving == rank).unwrap() + 1;
                serving.push((u16::try_from(number).unwrap(), record));
            }
            Came::Forwarded => unreachable!("no rank only forwards here"),
        }
    }
    let (gave, routes, records) = routing.unwrap();
    records_agree(&records, &serving);

    // Each serving rank was asked exactly for its picks of each route, and for nothing where it had none.
    let placement = placement();
    for (number, record) in &serving {
        assert_eq!(
            requests(record),
            expected(&routes, &placement, *number),
            "rank {number}"
        );
    }
    // The cases the routes held: steps of one row and of two; ranks 1 and 2 asked in both layers, rank 3 in layer 0 only; and a step
    // in which a rank that runs some of a layer's experts had none of its picks.
    let asked: Vec<Vec<Asked>> = serving
        .iter()
        .map(|(number, _)| expected(&routes, &placement, *number))
        .collect();
    let all = asked.iter().flatten();
    assert!(all.clone().any(|asked| asked.1 == 1) && all.clone().any(|asked| asked.1 == 2));
    for (number, asked) in (1..).zip(&asked) {
        let layers: Vec<u16> = asked.iter().map(|asked| asked.0).collect();
        assert!(
            layers.contains(&0) && layers.contains(&1) == (number != 3),
            "rank {number}: {layers:?}"
        );
    }
    let owners = |route: &Routing, layer| {
        let picks = route.rows.iter().flat_map(|picked| picked.ids.iter());
        let owners = picks.map(|&expert| placement.owner(ExpertKey { layer, expert }));
        owners.collect::<BTreeSet<u16>>()
    };
    let everyone = routes
        .iter()
        .any(|(layer, route)| owners(route, *layer) == BTreeSet::from([1, 2, 3]));
    assert!(everyone, "no route asked every serving rank");
    let layer_0 = routes.iter().filter(|(layer, _)| *layer == 0).count();
    let idle = asked
        .iter()
        .any(|asked| asked.iter().filter(|asked| asked.0 == 0).count() < layer_0);
    assert!(idle, "no step in which a rank had none of layer 0's picks");

    // Each serving rank's record, replayed to it alone, gives the same bytes.
    for (number, record) in &serving {
        let on = on(SERVING[usize::from(*number) - 1]);
        assert_eq!(&replayed(dir, record, on), record, "rank {number} alone");
    }
    gave
}

#[test]
fn every_byte_of_every_exchange_is_the_one_ranks_in_one_process() {
    let model = model();
    let gave = every_exchange_checked(&model.0, |_| On::Cpu);
    assert_eq!(gave, alone(&model.0, On::Cpu));
}

#[cfg(all(feature = "backend-metal", target_os = "macos"))]
#[test]
fn every_byte_of_every_exchange_is_the_one_ranks_in_one_process_on_metal() {
    let model = model();
    let gave = every_exchange_checked(&model.0, |_| On::Metal);
    assert_eq!(gave, alone(&model.0, On::Metal));
}

/// The routing rank and the second serving rank on Metal, the others on the CPU, as on hosts of both platforms: every exchange is
/// checked, and each serving rank's record replays on its own backend.
#[cfg(all(feature = "backend-metal", target_os = "macos"))]
#[test]
fn every_exchange_is_checked_with_ranks_on_metal_and_the_cpu() {
    let model = model();
    every_exchange_checked(
        &model.0,
        |rank| if rank % 2 == 0 { On::Metal } else { On::Cpu },
    );
}

#[test]
fn a_mapped_run_maps_both_ends_of_its_links() {
    let link = settings(&[MAPPED]).section::<LinkSettings>().unwrap();
    assert_eq!(link.mapped, [true, true]);
}

#[test]
fn a_rank_asked_for_an_expert_it_refuses_fails_every_rank() {
    let model = model();
    // Every serving rank believes it runs nothing: the first expert asked of one fails it, and so every rank.
    let nothing = Placement::new(0, (0..).zip([vec![0; 6], vec![0; 6]]).collect());
    let mut refused = false;
    for (rank, came) in in_process(&model.0, &nothing, false, |_| On::Cpu)
        .into_iter()
        .enumerate()
    {
        let error = came.map(drop).unwrap_err();
        // The refusal itself, on a serving rank; anywhere else, it lost its peers or was told of the refusal.
        let (BuildError::Component(cause_error) | BuildError::Rank(cause_error)) = &error else {
            panic!("rank {rank}: {error}");
        };
        if matches!(cause_error, Error::Request(_)) {
            let _ = cause::<Refused>(cause_error);
            assert_ne!(rank, ROUTING);
            refused = true;
        } else {
            assert!(
                cause_error.is_lost()
                    || matches!(
                        cause_error.primary(),
                        Error::Transport(TransportError::Rejected(_))
                    ),
                "rank {rank}: {error}"
            );
        }
    }
    assert!(refused, "no serving rank refused");
}

/// One rank of the harness on a host, as the environment says: `RHEON_HARNESS_ROLE` (`routes`, `serves` or `forwards`),
/// `RHEON_HARNESS_NUMBER` (a serving rank's number, from 1), `RHEON_HARNESS_OUT` (a folder for the records), `RHEON_HARNESS_MAPPED`
/// (Linux: `1` for receives and staging the driver maps), `RHEON_HARNESS_BACKEND` (`cpu` or, on macOS, `metal`), with `jaccl-rs`'s rank, devices and coordinator, `RHEON_ROUTED_PEERS` and
/// `RHEON_ROUTED_GENERATION`. Every rank writes what it recorded first; the routing rank then writes what it gave, and whether that is
/// what the model gives alone here, and checks that each link's requests are what its routes asked for.
#[test]
#[ignore = "needs hosts linked by Thunderbolt RDMA"]
fn hosts_rank() {
    let var = |name: &str| env::var(name).unwrap_or_else(|_| panic!("{name}"));
    let out = PathBuf::from(var("RHEON_HARNESS_OUT"));
    fs::create_dir_all(&out).unwrap();
    let model = model();
    let role = match var("RHEON_HARNESS_ROLE").as_str() {
        "routes" => Role::Routes(true),
        "serves" => Role::Serves(var("RHEON_HARNESS_NUMBER").parse().unwrap(), placement()),
        "forwards" => Role::Forwards,
        other => panic!("a role {other:?}"),
    };
    let mapped = env::var("RHEON_HARNESS_MAPPED").is_ok_and(|mapped| mapped == "1");
    let set = Routed::from_env().unwrap().setup(Duration::from_secs(600));
    let on = On::from_env();
    match rank!(on, set, &Rdma, &model.0, role, mapped).unwrap() {
        Came::Routed(gave, routes, records) => {
            for (number, record) in (1..).zip(&records) {
                recording::write(&out.join(format!("routing-{number}.rec")), record).unwrap();
            }
            let alone = alone(&model.0, on) == gave;
            let (stepped, said) = &gave;
            let on = format!("{on:?}");
            let written = json!({"said": said, "stepped": stepped, "alone": alone, "mapped": mapped, "on": on});
            fs::write(out.join("gave.json"), written.to_string()).unwrap();
            for (number, record) in (1..).zip(&records) {
                assert_eq!(
                    requests(record),
                    expected(&routes, &placement(), number),
                    "rank {number}"
                );
            }
            println!(
                "routing: {} links, each asked as its routes say; alone here: {alone}",
                records.len()
            );
        }
        Came::Served(record) => {
            let number = var("RHEON_HARNESS_NUMBER");
            recording::write(&out.join(format!("serving-{number}.rec")), &record).unwrap();
            println!(
                "serving {number}: {} messages, mapped: {mapped}, on: {on:?}",
                record.len()
            );
        }
        Came::Forwarded => println!("forwarded"),
    }
}

/// A required replay setting could not be read.
#[derive(Debug, thiserror::Error)]
#[error("reading {name}: {source}")]
struct ReplaySetting {
    /// Name of the harness variable.
    name: &'static str,
    /// Original environment error.
    source: env::VarError,
}

/// A serving rank's record (`RHEON_HARNESS_RECORD`) compared with the routing rank's of its link (`RHEON_HARNESS_ROUTING`), then
/// replayed to the same model alone on this host, on the backend `RHEON_HARNESS_BACKEND` names, and compared byte for byte.
#[test]
#[ignore = "needs records from hosts_rank"]
fn hosts_replay() -> Result<()> {
    let var =
        |name| env::var(name).map_err(|source| Error::request(ReplaySetting { name, source }));
    let record = recording::read(Path::new(&var("RHEON_HARNESS_RECORD")?))?;
    let routing = recording::read(Path::new(&var("RHEON_HARNESS_ROUTING")?))?;
    records_agree(&[routing], &[(1, record.clone())]);
    let model = model();
    let on = On::from_env();
    assert_eq!(replayed(&model.0, &record, on), record);
    println!(
        "{} messages the same at both ends, and replayed alone on {on:?}",
        record.len()
    );
    Ok(())
}
