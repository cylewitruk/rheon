//! An engine that other hosts join, each a worker on a thread of its own: what it says is what one device says, wherever its experts run, and
//! what doesn't fit, or goes, is named on every host, all of which end.

use std::{
    collections::BTreeMap,
    net::TcpListener,
    path::Path,
    sync::{
        Arc, Mutex,
        mpsc::{self, Receiver},
    },
    thread,
    time::{Duration, Instant},
};

use jaccl_rs::fake::Fabric;
use rheon::{
    Dense, Engine, ExpertCatalog, Sequence,
    builder::{
        BuildError, BuildResult, ExpertPool, LinkedExperts, Ready, Served, ServedExperts, Service,
        ServingLink, Worker,
        joined::{
            JoinedError,
            told::{Begins, Says, Serves, heard as heard_by, written},
        },
        network::{Connected, Connecting, FirstFailure},
        placement::{HelperShare, Offer, Owners, Who},
        pool::And,
        provider::{self, ExpertProvider, OwnDevice, OwnExperts, ProviderError, Targets},
        store::EqualSlots,
        worker::ServiceDevice,
    },
    cpu::Cpu,
    family::Tensors,
    parallel_expert::Placement,
    safetensors::Checkpoint,
    testing::{Config, MadeUpRouted, cores, folder_of, slots, worker},
    transport::inproc,
};
use rheon_backend_cpu::Backend;
use rheon_cluster::{
    Device, DeviceId, Host, InMemory, Local, RemoteDevice,
    join::{Join, JoinError, Listen},
};
use rheon_core::Result;
use rheon_testing::{cause, folder::Folder, steps::step_passed};

use super::{
    SOON, all_let_go,
    engine::{Three, runs, short, three},
    joined_up, soon,
};

/// Hosts that are cabled, not running yet, and the model's folder, which each has.
struct Cluster {
    fabric: Arc<Fabric>,
    hosts: Vec<Host<Local>>,
    /// Each host's, by its name, once anybody needs it.
    gpus: Arc<Mutex<BTreeMap<String, Gpu>>>,
    listener: TcpListener,
    made: Arc<Folder>,
}

/// A GPU, which is its host's cores.
type Gpu = Arc<Device<Cpu, InMemory>>;

/// What a host's thread came to.
type Ended<T> = Receiver<BuildResult<T>>;

/// What `work` came to, on a thread of its own.
fn on_thread<T: Send + 'static>(work: impl FnOnce() -> T + Send + 'static) -> Receiver<T> {
    let (sends, ended) = mpsc::channel();
    thread::spawn(move || drop(sends.send(work())));
    ended
}

/// What `host` came to, which has to be soon.
#[track_caller]
fn ended<T>(host: &Ended<T>) -> BuildResult<T> {
    let ended = host.recv_timeout(2 * SOON);
    ended.unwrap_or_else(|_| panic!("a host doesn't end"))
}

impl Cluster {
    /// `names`, the first of which leads, with `cables` as [`super::cabled`] has them.
    fn of(names: &[&str], cables: &[(&str, &str, &str)]) -> Self {
        Self {
            fabric: Arc::default(),
            hosts: joined_up(names, cables),
            gpus: Arc::default(),
            listener: TcpListener::bind("127.0.0.1:0").unwrap(),
            made: Arc::new(MadeUpRouted::folder()),
        }
    }

    fn host(&self, name: &str) -> &Host<Local> {
        let host = self.hosts.iter().find(|host| host.name() == name);
        host.expect("a host of the cluster")
    }

    /// The GPU of the host `name`.
    fn gpu(&self, name: &str) -> Gpu {
        let mut gpus = self.gpus.lock().unwrap();
        let made = || Arc::new(gpu(self.host(name)));
        Arc::clone(gpus.entry(name.to_owned()).or_insert_with(made))
    }

    fn kinds(&self) -> Three {
        three(&self.fabric)
    }

    fn join(&self) -> Join {
        Join::to(self.listener.local_addr().unwrap().to_string())
    }

    fn listen(&self) -> Listen {
        Listen::on(self.listener.try_clone().unwrap())
    }

    /// The host `name` as a worker that serves the model's experts from a GPU of its own, kept in `store`.
    fn serves(&self, name: &str, store: EqualSlots) -> Ended<Option<Served>> {
        let host = self.host(name).clone();
        let (kinds, join, made) = (self.kinds(), self.join(), Arc::clone(&self.made));
        on_thread(move || {
            let checkpoint = Checkpoint::read(&made.0).unwrap();
            let tensors = Tensors::new(&made.0, &checkpoint).stored_as::<Dense>();
            let experts = ServedExperts::of_model::<MadeUpRouted>(tensors).cached_in(store);
            Worker::on(&host)
                .connecting(kinds)
                .serving(&gpu(&host), experts)
                .run_once(join)
        })
    }

    /// The same, with room for every expert.
    fn worker(&self, name: &str) -> Ended<Option<Served>> {
        self.serves(name, slots(EVERY))
    }

    /// The host `name` as a worker without a service.
    fn passes_on(&self, name: &str) -> Ended<()> {
        let worker = Worker::on(self.host(name)).connecting(self.kinds());
        let join = self.join();
        on_thread(move || worker.run_once(join))
    }

    fn dir(&self) -> &Path {
        &self.made.0
    }
}

/// A GPU of `host`, which is its cores.
fn gpu(host: &Host<Local>) -> Device<Cpu, InMemory> {
    host.device("gpu").driven_by(Cpu).host_memory()
}

/// What the host `name` calls its GPU, for others.
fn of(name: &str) -> RemoteDevice {
    Host::remote(name).device("gpu")
}

/// Slots for every expert.
const EVERY: u32 = 12;

/// A pool of the model's device and of `there`, which runs every expert.
fn all_on(there: &RemoteDevice) -> ExpertPool<And<OwnDevice, &RemoteDevice>> {
    let pool = ExpertPool::over(OwnDevice).and(there);
    pool.placed_by(HelperShare::of(1.0))
}

/// The engine that the host "desk" of `$cluster` leads, its experts provided by `$provider`, and those of its own GPU in `$store`: with room for
/// every one, by default. Its last step is `$step`, if one is given.
macro_rules! leads {
    ($cluster:expr, $provider:expr $(, .$step:ident($($told:expr)?))?) => {
        leads!($cluster, $provider, slots(EVERY) $(, .$step($($told)?))?)
    };
    ($cluster:expr, $provider:expr, $store:expr $(, .$step:ident($($told:expr)?))?) => {{
        let cluster: &Cluster = &$cluster;
        let desk = cluster.gpu("desk");
        let checkpoint = Checkpoint::read(cluster.dir()).unwrap();
        Engine::for_model::<MadeUpRouted>()
            .with_tensors(Tensors::new(cluster.dir(), checkpoint).stored_as::<Dense>())
            .on(&desk)
            .with_experts(|experts| experts.cached_in($store).provided_by($provider))
            .connecting(cluster.kinds())
            .joined_at(cluster.listen())
            $(.$step($($told)?))?
            .build()
    }};
}

/// The bits of every logit of a step that reads the short prompt on the engine of `$ready`, and of one that decodes a token; then what it picks
/// after the prompt, with log probabilities.
macro_rules! said {
    ($ready:expr) => {{
        let engine = $ready.engine();
        let model = (engine.model(), engine.model().config());
        let mut sequence = Sequence::new(engine.model().state().unwrap());
        let logits = [&short().0[..], &[4]].map(|tokens| {
            let (backend, passes) = (engine.backend(), engine.passes());
            let logits = step_passed(backend, model, passes, &mut sequence, tokens);
            logits.iter().map(|logit| logit.to_bits()).collect()
        });
        drop(sequence);
        let logits: [Vec<u32>; 2] = logits;
        (logits, runs($ready.engine(), &[short()]).remove(0).unwrap())
    }};
}

/// What the engine `$built` says, held to be what one device says of the model of `$cluster`; and its report, once it has ended in order.
macro_rules! says_the_same {
    ($cluster:expr, $built:expr) => {{
        let mut ready = $built.unwrap();
        let said = said!(ready);
        let (said, report) = Ready::finish(ready, Ok(said)).unwrap();

        let checkpoint = Checkpoint::read($cluster.dir()).unwrap();
        let mut alone = Engine::for_model::<MadeUpRouted>()
            .with_tensors(Tensors::new($cluster.dir(), &checkpoint).stored_as::<Dense>())
            .on(&cores())
            .with_experts(|experts| experts.cached_in(slots(EVERY)))
            .build()
            .unwrap();
        let want = said!(alone);
        alone.finish(Ok(())).unwrap();
        assert_eq!(said, want);
        report
    }};
}

// After the macros that it uses.
mod sessions;

const FOUR: [&str; 4] = ["desk", "tower", "shelf", "attic"];

/// Over a pair, a routed set and a kind made outside rheon, each alone and all at once; every host calls its device the same.
#[test]
fn an_engine_uses_devices_of_the_hosts_that_joined_it() {
    let each = [
        ("left", "desk", "tower"),
        ("set", "desk", "shelf"),
        ("copied", "desk", "attic"),
    ];
    for (network, _, other) in each {
        let cluster = Cluster::of(&["desk", other], &[(network, "desk", other)]);
        let worker = cluster.worker(other);
        let there = of(other);
        let built = leads!(cluster, all_on(&there));
        let report = says_the_same!(cluster, built);

        let served = ended(&worker).unwrap().expect("it was asked");
        assert!(served.answered > 0, "{network}: {served:?}");
        let exchanged = &report["exchanges"][format!("{other}.gpu")];
        assert_eq!(exchanged["network"], network);
        assert_eq!(exchanged["served"], served.report());
        all_let_go(&cluster.fabric);
    }

    let cluster = Cluster::of(&FOUR, &each);
    let workers = each.map(|(.., other)| cluster.worker(other));
    let there = each.map(|(.., other)| of(other));
    let share = (there.iter()).fold(HelperShare::of(0.9), |share, device| {
        share.with_weight(device, 1.0)
    });
    let pool = ExpertPool::over(OwnDevice)
        .and(&there[0])
        .and(&there[1])
        .and(&there[2]);
    let built = leads!(cluster, pool.placed_by(share));
    let report = says_the_same!(cluster, built);
    for (worker, (network, _, other)) in workers.iter().zip(each) {
        let served = ended(worker).unwrap().expect("it was asked");
        assert!(served.answered > 0, "{network}: {served:?}");
        let exchanged = &report["exchanges"][format!("{other}.gpu")];
        assert_eq!(exchanged["network"], network);
        assert_eq!(exchanged["served"], served.report());
    }
    all_let_go(&cluster.fabric);
}

/// Without a pool, the model's device not in it, and beside experts that a link given by hand leads to, whose provider knows of no cluster.
#[test]
fn a_device_elsewhere_is_a_provider_like_any_other() {
    let cables = [("left", "desk", "tower")];
    let cluster = Cluster::of(&["desk", "tower"], &cables);
    let there = of("tower");
    let worker_there = cluster.worker("tower");
    let built = leads!(cluster, &there);
    says_the_same!(cluster, built);
    ended(&worker_there).unwrap().expect("it was asked");

    let cluster = Cluster::of(&["desk", "tower"], &cables);
    let worker_there = cluster.worker("tower");
    let (asks, answers) = inproc::link();
    let made = Arc::clone(&cluster.made);
    let by_hand = on_thread(move || {
        let checkpoint = Checkpoint::read(&made.0).unwrap();
        let tensors = Tensors::new(&made.0, &checkpoint).stored_as::<Dense>();
        let experts = ServedExperts::of_model::<MadeUpRouted>(tensors).cached_in(slots(EVERY));
        worker(&cores(), experts).run_over(answers)
    });
    let built = leads!(
        cluster,
        ExpertPool::over(LinkedExperts::over(asks)).and(&there)
    );
    says_the_same!(cluster, built);
    assert!(ended(&by_hand).unwrap().answered > 0);
    assert!(
        ended(&worker_there)
            .unwrap()
            .expect("it was asked")
            .answered
            > 0
    );
}

/// Hosts in the middle of a set, one without a device, and one whose experts nobody asks for.
#[test]
fn hosts_between_pass_on_what_is_asked_beyond_them() {
    let cables = [
        ("set", "desk", "tower"),
        ("set", "tower", "shelf"),
        ("set", "shelf", "attic"),
    ];
    let cluster = Cluster::of(&FOUR, &cables);
    let passes_on = cluster.passes_on("tower");
    let (unasked, asked) = (cluster.worker("shelf"), cluster.worker("attic"));
    let there = of("attic");
    let built = leads!(cluster, all_on(&there));
    says_the_same!(cluster, built);

    ended(&passes_on).unwrap();
    assert!(ended(&unasked).unwrap().is_none());
    assert!(ended(&asked).unwrap().is_some());
    all_let_go(&cluster.fabric);
}

/// What `$built` fails with, of the type `$cause`.
macro_rules! refused {
    ($built:expr, $cause:ty) => {{
        let Err(error) = $built else {
            panic!("it was built");
        };
        cause::<$cause>(&error).clone()
    }};
}

/// Before anybody is waited for.
#[test]
fn what_cannot_be_asked_is_refused_at_once() {
    let cluster = || Cluster::of(&["desk", "tower"], &[("left", "desk", "tower")]);
    let own = of("desk");
    let built = leads!(cluster(), &own);
    assert_eq!(
        refused!(built, JoinedError),
        JoinedError::Own("desk.gpu".into())
    );

    let two = ["tower"; 2].map(of);
    let built = leads!(cluster(), ExpertPool::over(&two[0]).and(&two[1]));
    assert_eq!(
        refused!(built, JoinedError),
        JoinedError::Twice {
            device: "tower.gpu".into(),
            service: "experts".into()
        }
    );
}

/// Of hosts that came: each hears why, and ends.
#[test]
fn what_the_hosts_do_not_come_to_is_named_on_each() {
    let cables = [("left", "desk", "tower"), ("right", "tower", "shelf")];
    let device = JoinedError::Device {
        host: "tower".into(),
        device: "npu".into(),
        has: vec!["gpu".into()],
    };
    let apart = JoinedError::Apart {
        from: "desk".into(),
        to: "shelf".into(),
    };
    for (host, name, expected) in [("tower", "npu", device), ("shelf", "gpu", apart)] {
        let cluster = Cluster::of(&["desk", "tower", "shelf"], &cables);
        let workers = ["tower", "shelf"].map(|name| cluster.worker(name));
        let there = Host::remote(host).device(name);
        let built = leads!(cluster, &there);
        assert_eq!(refused!(built, JoinedError), expected);
        for worker in &workers {
            let heard = heard(ended(worker));
            assert_eq!(heard, ("desk".to_owned(), expected.to_string()));
        }
    }

    // A device that gives something else.
    let cluster = Cluster::of(&["desk", "tower"], &cables[..1]);
    let host = cluster.host("tower").clone();
    let (kinds, join) = (cluster.kinds(), cluster.join());
    let other = on_thread(move || {
        let worker = Worker::on(&host).connecting(kinds);
        worker.serving(&gpu(&host), Other).run_once(join)
    });
    let there = of("tower");
    let built = leads!(cluster, &there);
    let expected = JoinedError::Service {
        device: "tower.gpu".into(),
        service: "experts".into(),
        gives: vec!["other on gpu".into()],
    };
    assert_eq!(refused!(built, JoinedError), expected);
    assert_eq!(heard(ended(&other)).1, expected.to_string());
}

/// Which host failed first, and why, as `ended` says it.
fn heard<T>(ended: BuildResult<T>) -> (String, String) {
    let Err(BuildError::Start(ended)) = ended else {
        panic!("it ended otherwise: {:?}", ended.err());
    };
    assert!(ended.held.is_empty(), "{ended}");
    let FirstFailure::Start(JoinError::Failed { host, why }) = ended.why else {
        panic!("{ended}");
    };
    (host, why)
}

/// A service that nobody asks for by its name.
struct Other;

impl Service<Backend> for Other {
    const NAME: &'static str = "other";
    type Ready = ();
    type Serving = ();
    type Did = ();

    fn prepare(self) -> BuildResult<()> {
        Ok(())
    }

    fn begin((): &(), _: &ServiceDevice<'_, Backend>) -> BuildResult<()> {
        unreachable!("nobody asks")
    }

    fn serve<L: ServingLink<Backend>>(
        (): &(),
        (): &mut (),
        _: &ServiceDevice<'_, Backend>,
        _: &L,
    ) -> BuildResult<()> {
        unreachable!("nobody asks")
    }

    fn finish((): ()) -> BuildResult<()> {
        unreachable!("nobody asked")
    }
}

/// Before a host connects anything: the longest step may need more than its network carries.
#[test]
fn a_step_too_large_for_every_network_is_refused() {
    let cluster = Cluster::of(&["desk", "tower"], &[("left", "desk", "tower")]);
    let worker = cluster.worker("tower");
    let there = of("tower");
    let built = leads!(cluster, &there, .with_prompt_chunk(3_000_000));
    let expected = JoinedError::Largest {
        host: "tower".into(),
        network: "left".into(),
        largest: 256 << 20,
        needs: 3_000_000 * 2 * 16 * 4,
        rows: 3_000_000,
    };
    assert_eq!(refused!(built, JoinedError), expected);
    assert_eq!(heard(ended(&worker)).1, expected.to_string());
}

/// On either host, and as long as anybody likes.
#[test]
fn networks_are_waited_for_as_long_as_each_host_is_told() {
    let cluster = Cluster::of(&["desk", "tower"], &[("left", "desk", "tower")]);
    let there = of("tower");
    let starts = |limit| {
        let (checkpoint, host) = (Checkpoint::read(cluster.dir()).unwrap(), "tower");
        let tensors = Tensors::new(cluster.dir(), checkpoint).stored_as::<Dense>();
        let experts = ServedExperts::of_model::<MadeUpRouted>(tensors).cached_in(slots(EVERY));
        let worker = Worker::on(cluster.host(host))
            .connecting(cluster.kinds())
            .serving(&cluster.gpu(host), experts)
            .with_connect_limit(limit);
        let join = cluster.join();
        on_thread(move || worker.run_once(join))
    };

    for (own, other) in [
        (Duration::ZERO, Duration::MAX),
        (Duration::MAX, Duration::ZERO),
    ] {
        let worker = starts(other);
        let built = leads!(cluster, &there, .with_connect_limit(own));
        assert!(built.is_err(), "{own:?} {other:?}");
        assert!(ended(&worker).is_err(), "{own:?} {other:?}");
    }

    let worker = starts(Duration::MAX);
    let built = leads!(cluster, &there, .with_connect_limit(Duration::MAX));
    says_the_same!(cluster, built);
    ended(&worker).unwrap();
}

#[test]
fn a_host_that_never_comes_is_named() {
    let cluster = Cluster::of(
        &FOUR[..3],
        &[("set", "desk", "tower"), ("set", "tower", "shelf")],
    );
    let there = of("shelf");
    let began = Instant::now();
    let built = leads!(cluster, &there, .with_join_limit(Duration::from_secs(1)));
    let Err(BuildError::Start(ended)) = built else {
        panic!("nobody came");
    };
    let why = ended.to_string();
    assert!(why.contains("tower") && why.contains("shelf"), "{why}");
    assert!(began.elapsed() < SOON);
}

/// With what goes over its links and what its networks keep, and before it makes a store. The other host hears which it was.
#[test]
fn a_host_is_held_to_its_memory() {
    // So long a step that its rows are most of what a host has, and a store that is more than the rest.
    let long = 2_000_000;
    let store = || slots(100_000);
    for small in ["desk", "tower"] {
        let cables = [("set", "desk", "tower"), ("left", "desk", "shelf")];
        let cluster = Cluster::of(&["desk", "tower", "shelf"], &cables);
        // What is said of a host is said of every value that stands for it.
        drop(cluster.host(small).clone().memory_gib(1));
        let worker = cluster.serves("tower", store());
        let third = cluster.worker("shelf");
        let there = ["tower", "shelf"].map(of);
        let stored = if small == "desk" {
            store()
        } else {
            slots(EVERY)
        };
        let pool = ExpertPool::over(OwnDevice).and(&there[0]).and(&there[1]);
        let pool = pool.placed_by(HelperShare::of(0.5));
        let built = leads!(cluster, pool, stored, .with_prompt_chunk(long));

        let leader = built.err().expect("it doesn't fit");
        let worker = ended(&worker).unwrap_err();
        let (own, other) = if small == "desk" {
            (leader, worker)
        } else {
            (worker, leader)
        };
        let ProviderError::Memory { host, has, of, .. } = cause(&own) else {
            panic!("{own}");
        };
        assert_eq!((host.as_str(), *has), (small, 1 << 30));
        assert!(of.contains("networks "), "{of}");
        assert!(other.to_string().contains(of), "{other}");
        // Also one that was loading its own experts meanwhile, which may see its link go before it is told why.
        let third = ended(&third).unwrap_err();
        assert!(matches!(third, BuildError::Start(_)), "{third:?}");
        assert!(third.to_string().contains(of), "{third}");
    }
}

/// A host that fails while the engine runs: a step fails with its reason, and every other host hears it.
#[test]
fn a_host_that_fails_ends_every_other() {
    let cables = [("left", "desk", "tower"), ("set", "desk", "shelf")];
    let cluster = Cluster::of(&["desk", "tower", "shelf"], &cables);
    let (fails, by_hand) = by_hand(&cluster, "tower");
    let other = cluster.worker("shelf");
    let there = ["tower", "shelf"].map(of);
    let pool = ExpertPool::over(OwnDevice).and(&there[0]).and(&there[1]);
    let built = leads!(cluster, pool.placed_by(HelperShare::of(1.0)));
    let mut ready = built.unwrap();
    assert!(runs(ready.engine(), &[short()])[0].is_ok());

    fails.send("enough").unwrap();
    let until = soon();
    let failed = loop {
        assert!(Instant::now() < until, "every step still runs");
        if let Err(error) = runs(ready.engine(), &[short()]).remove(0) {
            break error;
        }
    };
    assert!(failed.to_string().contains("enough"), "{failed}");
    let ended_with = ready.finish::<()>(Err(failed)).unwrap_err();
    assert!(ended_with.to_string().contains("enough"), "{ended_with}");

    let why = ended(&other).unwrap_err();
    assert!(matches!(why, BuildError::Start(_)), "{why:?}");
    assert!(why.to_string().contains("enough"), "{why}");
    by_hand.recv_timeout(SOON).expect("it ends");
    all_let_go(&cluster.fabric);
}

/// Nothing is asked of a host as it goes: the engine's end says so, though every step ran.
#[test]
fn a_host_that_fails_while_idle_is_heard_of_at_the_end() {
    let cluster = Cluster::of(&["desk", "tower"], &[("left", "desk", "tower")]);
    let (fails, by_hand) = by_hand(&cluster, "tower");
    let there = of("tower");
    let mut ready = leads!(cluster, &there).unwrap();
    let ran = runs(ready.engine(), &[short()]).remove(0);

    fails.send("enough").unwrap();
    by_hand.recv_timeout(SOON).expect("it ends");
    let ended_with = ready.finish(ran).unwrap_err();
    assert!(ended_with.to_string().contains("enough"), "{ended_with}");
    all_let_go(&cluster.fabric);
}

/// What a worker says of its store holds for the assignment, before any is made.
#[test]
fn a_device_elsewhere_is_given_only_what_it_can_run() {
    let cluster = Cluster::of(&["desk", "tower"], &[("left", "desk", "tower")]);
    let worker = cluster.serves("tower", slots(2));
    let there = of("tower");
    let built = leads!(cluster, all_on(&there));
    let ProviderError::CannotRun { target, source } = refused!(built, ProviderError) else {
        panic!("it is refused otherwise");
    };
    assert_eq!(target, "tower.gpu");
    assert!(source.to_string().contains("slots"), "{source}");
    assert_eq!(heard(ended(&worker)).0, "desk");
}

/// The first network that carries the longest step, though the one before it leads there too.
#[test]
fn a_host_is_asked_over_a_network_that_carries_the_longest_step() {
    let cables = [("copied", "desk", "tower"), ("left", "desk", "tower")];
    for (chunk, network) in [(512, "copied"), (1_000_000, "left")] {
        let cluster = Cluster::of(&["desk", "tower"], &cables);
        let worker = cluster.worker("tower");
        let there = of("tower");
        let built = leads!(cluster, &there, .with_prompt_chunk(chunk));
        let report = says_the_same!(cluster, built);
        assert_eq!(report["exchanges"]["tower.gpu"]["network"], network);
        ended(&worker).unwrap();
    }
}

/// A provider made outside rheon, which knows of no cluster: a place whose experts nobody has. It does something once the engine's build has
/// come to one of its steps, if it is one.
struct Nowhere<F>(&'static str, F);

impl<F: Fn()> Nowhere<F> {
    fn come_to(&self, step: &str) {
        if self.0 == step {
            (self.1)();
        }
    }
}

impl<B: rheon::Backend, E: OwnExperts, F: Fn()> ExpertProvider<B, E> for Nowhere<F> {
    type Started = Self;
    type Running = ();

    fn targets(&self, _: &DeviceId, _: usize) -> Targets {
        Targets {
            own: false,
            others: vec![Who::Other("nowhere".into())],
        }
    }

    fn start(self, _: &mut provider::Start<'_, B>) -> BuildResult<Self> {
        Ok(self)
    }

    fn describe(started: &mut Self, own: &E) -> BuildResult<ExpertCatalog<E::Experts>> {
        started.come_to("agree");
        Ok(own.catalog()?)
    }

    fn offers(
        started: &mut Self,
        _: &E,
        _: &Arc<ExpertCatalog<E::Experts>>,
    ) -> BuildResult<Vec<Offer>> {
        started.come_to("offer");
        Ok(vec![Offer::default()])
    }

    fn assign(_: &mut Self, _: &ExpertCatalog<E::Experts>, _: &[Offer]) -> Result<Owners> {
        unreachable!("a pool's rule does")
    }

    fn run(
        started: Self,
        _: &E,
        _: &Arc<B>,
        _: &Arc<ExpertCatalog<E::Experts>>,
        _: &Placement,
    ) -> BuildResult<()> {
        started.come_to("place");
        Ok(())
    }

    fn give_up(_: Self, _: &str) {}
}

#[test]
fn a_provider_made_outside_rheon_is_in_a_joined_engine_as_it_is() {
    let cluster = Cluster::of(&["desk", "tower"], &[("left", "desk", "tower")]);
    let worker = cluster.worker("tower");
    let there = of("tower");
    let pool = ExpertPool::over(OwnDevice)
        .and(Nowhere("", || ()))
        .and(&there);
    let built = leads!(cluster, pool.placed_by(HelperShare::of(1.0)));
    let report = says_the_same!(cluster, built);
    let runs = report["exchanges"]["tower.gpu"]["runs_layer_experts"].as_array();
    assert_eq!(
        runs.map(Vec::len),
        Some(Config::routed().layers),
        "{report}"
    );
    assert!(ended(&worker).unwrap().is_some());
}

/// The host `name`, which serves the model's experts until it is sent why it fails. It takes the steps of a worker by hand.
fn by_hand(cluster: &Cluster, name: &str) -> (mpsc::Sender<&'static str>, Receiver<()>) {
    let host = cluster.host(name).clone();
    let (kinds, join, made) = (cluster.kinds(), cluster.join(), Arc::clone(&cluster.made));
    // Which its description then has.
    drop(cluster.gpu(name));
    let (fails, why) = mpsc::channel();
    let ended = on_thread(move || {
        let own = host.description().unwrap().connecting::<Three>().unwrap();
        let service = Serves {
            device: "gpu".into(),
            service: "experts".into(),
        };
        let says = written(&Says {
            services: vec![service],
        });
        let start = join.start(&own, &says, Some(soon())).unwrap();
        let begins: Begins = heard_by(&start, Some(soon())).unwrap();
        let connecting = Connecting::of(start, kinds);
        let backend = Arc::new(Backend::new());
        let connected = connecting.connect(&own, begins.networks, &backend, soon());
        let Connected {
            networks,
            mut links,
        } = connected.unwrap();

        let link = links.remove(0).link;
        thread::scope(|scope| {
            let serving = scope.spawn(|| {
                let checkpoint = Checkpoint::read(&made.0).unwrap();
                let tensors = Tensors::new(&made.0, &checkpoint).stored_as::<Dense>();
                let experts = ServedExperts::of_model::<MadeUpRouted>(tensors);
                worker(&cores(), experts.cached_in(slots(EVERY))).run_over(link)
            });
            networks.handle().abort(why.recv().unwrap());
            assert!(serving.join().unwrap().is_err());
        });
        drop(networks);
    });
    (fails, ended)
}

/// A leader that fails once the others have come tells them why, also if it is only let go of.
#[test]
fn a_leader_that_fails_ends_every_worker() {
    let cables = [("left", "desk", "tower")];
    // Another model on the worker: its own refusal, which the leader fails with too.
    let cluster = Cluster::of(&["desk", "tower"], &cables);
    let clamped = Config {
        clamp: Some(1.0),
        ..Config::routed()
    };
    let other = Cluster {
        made: Arc::new(folder_of(&clamped, "made-up-routed", |_| false)),
        hosts: cluster.hosts.clone(),
        gpus: Arc::clone(&cluster.gpus),
        fabric: Arc::clone(&cluster.fabric),
        listener: cluster.listener.try_clone().unwrap(),
    };
    let differs = other.worker("tower");
    let there = of("tower");
    let built = leads!(cluster, &there);
    let error = built.err().expect("they run two models");
    // As the worker says it over their link, or over the start, whichever is heard first.
    let error = error.to_string();
    let names_it =
        ["device tower.gpu: agree on model", "host tower failed"].map(|by| error.starts_with(by));
    assert!(
        names_it.contains(&true) && error.contains("settings differ"),
        "{error}"
    );
    let ended_with = ended(&differs).unwrap_err();
    assert!(
        ended_with.to_string().contains("settings differ"),
        "{ended_with}"
    );

    let cluster = Cluster::of(&["desk", "tower"], &cables);
    let served = cluster.worker("tower");
    drop(leads!(cluster, &there).unwrap());
    assert_eq!(heard(ended(&served)).0, "desk");
    all_let_go(&cluster.fabric);
}

/// A recording that a worker can't save is told to the leader as it ends, though every step ran.
#[test]
fn what_a_worker_cannot_save_the_leader_hears() {
    let cluster = Cluster::of(&["desk", "tower"], &[("left", "desk", "tower")]);
    let record = cluster.dir().join("not a folder").join("recorded");
    let served = cluster.serves("tower", slots(EVERY).with_recording(record));
    let there = of("tower");
    let mut ready = leads!(cluster, &there).unwrap();
    assert!(runs(ready.engine(), &[short()])[0].is_ok());

    let ended_with = ready.finish(Ok(())).unwrap_err().to_string();
    assert!(ended_with.contains("host tower failed"), "{ended_with}");
    assert!(ended(&served).is_err());
}
