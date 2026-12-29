//! Workers that go on from one session to the next, whatever became of the last: leaders that go and come back, workers that are stopped at
//! whatever they do, and what a worker can't go on after.

use std::{
    assert_matches,
    borrow::Cow,
    io::{Read as _, Write as _},
    ops::Range,
    panic::{self, AssertUnwindSafe},
    sync::{
        Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc::{RecvTimeoutError, Sender},
    },
    time::Duration,
};

use rheon::builder::{
    Opens,
    joined::told::{Asked, Ends, tell},
    network::{Closed, Connects, ConnectsOn, Control, Member, Wiring},
    parts::trusting,
    store::{self, EqualSlots, ExpertFiles, MakeReader, OnDemand},
    worker::{HearsEnds, SessionEnded, WorkerError, WorkerHandle},
};
use rheon::{
    ExpertKey, Experts, experts_ssd::Disks, experts_store::Reader, parallel_expert as parallel,
};
use rheon_cluster::{
    Driver, Forms, NetworkKind, Paths, Topology, Wires,
    join::{Leading, Start},
};
use rheon_devices::{DevicesError, Purpose};
use rheon_transport::Requests as _;
use rheon_transport_jaccl::JacclPairCopied;

use super::{
    super::{CopiedPair, wired},
    *,
};

/// A worker that was started, and how each of its sessions ended.
struct Started<Did = Served> {
    handle: WorkerHandle,
    ended: Receiver<SessionEnded<Did>>,
}

impl<Did> Started<Did> {
    /// How its next session ended, which has to be soon.
    #[track_caller]
    fn next(&self) -> SessionEnded<Did> {
        self.ended.recv_timeout(2 * SOON).expect("a session ends")
    }

    /// What its next session was lost for.
    #[track_caller]
    fn lost(&self) -> String {
        match self.next() {
            SessionEnded::Lost(why) => why.to_string(),
            _ => panic!("it wasn't lost"),
        }
    }

    /// Stops it, which has to be soon, and gives how that went, and each session that ended before that and wasn't heard of.
    #[track_caller]
    fn stop(self) -> (BuildResult<()>, Vec<SessionEnded<Did>>) {
        let Self { handle, ended } = self;
        let stopped = on_thread(move || handle.stop());
        let stopped = super::ended(&stopped);
        (stopped, ended.try_iter().collect())
    }
}

impl Started {
    /// What it did in its next session, in which it was asked.
    #[track_caller]
    fn served(&self) -> Served {
        match self.next() {
            SessionEnded::Served(did) => did,
            SessionEnded::Refused(why) | SessionEnded::Lost(why) => panic!("{why}"),
            SessionEnded::Unasked => panic!("it was asked nothing"),
        }
    }
}

/// What hears how each session ended, and where that is said.
fn hears<Did>() -> (
    impl FnMut(SessionEnded<Did>) + Send + 'static,
    Receiver<SessionEnded<Did>>,
)
where
    Did: Send + 'static,
{
    let (sends, ended) = mpsc::channel();
    (move |how| drop(sends.send(how)), ended)
}

impl Cluster {
    /// The model's experts, as this cluster's folder has them, all of them loaded first.
    fn experts(&self) -> MadeUpExperts {
        let checkpoint = Checkpoint::read(self.dir()).unwrap();
        let tensors = Tensors::new(self.dir(), checkpoint).stored_as::<Dense>();
        ServedExperts::of_model::<MadeUpRouted>(tensors).cached_in(preloaded())
    }

    /// The host `name` started, with `service` on its GPU.
    fn starts<S>(&self, name: &str, service: S) -> Started<S::Did>
    where
        S: Service<Backend, Did: Send> + Send + 'static,
    {
        let (hears, ended) = hears();
        let handle = Worker::on(self.host(name))
            .connecting(self.kinds())
            .serving(&self.gpu(name), service)
            .on_session_ended(hears)
            .start(self.join());
        Started {
            handle: handle.unwrap(),
            ended,
        }
    }

    /// The host "desk" by hand, once the others that its ports lead to have joined it.
    fn gathers(&self) -> Start {
        let desk = self.host("desk").description().unwrap();
        let desk = desk.connecting::<Three>().unwrap();
        let Leading { start, .. } = self.listen().gather(desk, [""; 0], soon()).unwrap();
        start
    }
}

impl Cluster {
    /// The network `name` between the desk, which asks, and the tower.
    fn wired(&self, name: &str) -> Vec<Wiring> {
        let hosts = ["desk", "tower"].map(|name| {
            let host = self.host(name).description().unwrap();
            host.connecting::<Three>().unwrap()
        });
        let hosts = hosts.into();
        wired(&Topology { hosts }, &[(name, "desk", "tower")])
    }
}

type ModelFiles<M, T, F> = rheon::builder::worker::ModelFiles<M, T, F>;
type AsDense = rheon::family::StoredAs<Dense>;
type MadeUpExperts =
    ServedExperts<ModelFiles<MadeUpRouted, Checkpoint<Vec<u8>>, AsDense>, EqualSlots>;

/// Room for every expert, all loaded first.
fn preloaded() -> EqualSlots {
    slots(EVERY).loaded_by(OnDemand::new().with_readers(2).with_preload())
}

/// The tower's worker, whose cable the desk's leads to.
fn pair_of() -> Cluster {
    Cluster::of(&["desk", "tower"], &[("left", "desk", "tower")])
}

/// The engine that the desk of `$cluster` leads uses the tower's GPU for its share, and says what one device does.
macro_rules! leads_the_tower {
    ($cluster:expr, $share:expr) => {{
        let there = of("tower");
        let pool = ExpertPool::over(OwnDevice).and(&there);
        let built = leads!($cluster, pool.placed_by(HelperShare::of($share)));
        says_the_same!($cluster, built);
    }};
}

/// One worker, two leaders after another, which split the experts otherwise.
#[test]
fn a_worker_goes_from_one_session_to_the_next() {
    let cluster = pair_of();
    let worker = cluster.starts("tower", cluster.experts());
    let runs = |share: f64| {
        leads_the_tower!(cluster, share);
        worker.served()
    };
    let [all, half] = [1.0, 0.5].map(runs);
    assert!(all.answered > 0 && half.answered > 0);
    // Each session's store is its own: this one was read into anew.
    assert!(half.read[0] > 0, "{half:?}");

    let (stopped, rest) = worker.stop();
    stopped.unwrap();
    assert!(rest.is_empty(), "nothing was lost: {rest:?}");
    all_let_go(&cluster.fabric);
}

/// Whatever a leader goes at, the worker is there for the next one.
#[test]
fn a_worker_goes_on_after_each_way_that_a_leader_goes() {
    let cluster = pair_of();
    let worker = cluster.starts("tower", cluster.experts());
    let there = of("tower");

    // Before it says what is to be done.
    drop(cluster.gathers());
    assert!(worker.lost().contains("host desk failed"));

    // While its networks connect, which it never does.
    let start = cluster.gathers();
    let networks = cluster.wired("left");
    tell(
        &start,
        &Begins {
            networks,
            rows: 512,
            asks: asks_the_tower("left", &[("gpu", "experts")]),
        },
    )
    .unwrap();
    // It comes to meet the desk for the first of its channels, and waits for what that says there.
    let _met = start
        .meets()
        .stream("left", "tower", "large", soon())
        .unwrap();
    start.abort("the desk fell over");
    assert!(worker.lost().contains("the desk fell over"));
    drop(start);

    // Instead of that, that the start is over.
    let start = cluster.gathers();
    tell(&start, &Ends).unwrap();
    assert!(worker.lost().contains("isn't a rheon host"));
    drop(start);

    // Its model is another one, which it hears as they agree.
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
    assert!(leads!(other, &there).is_err());
    assert!(worker.lost().contains("settings differ"));

    // While it runs: let go of, and failing.
    drop(leads!(cluster, &there).unwrap());
    assert!(worker.lost().contains("host desk failed"));
    let ready = leads!(cluster, &there).unwrap();
    let failed = Err::<(), _>(rheon::Error::Abandoned);
    assert!(ready.finish(failed).is_err());
    assert!(worker.lost().contains("host desk failed"));

    leads_the_tower!(cluster, 1.0);
    assert!(worker.served().answered > 0);
    worker.stop().0.unwrap();
    all_let_go(&cluster.fabric);
}

/// A service that answers nothing, and counts how often it began.
struct Quiet(Arc<AtomicUsize>);

impl Service<Backend> for Quiet {
    const NAME: &'static str = "quiet";
    type Ready = Self;
    type Serving = ();
    type Did = ();

    fn prepare(self) -> BuildResult<Self> {
        Ok(self)
    }

    fn begin(ready: &Self, _: &ServiceDevice<'_, Backend>) -> BuildResult<()> {
        ready.0.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn serve<L: ServingLink<Backend>>(
        _: &Self,
        (): &mut (),
        _: &ServiceDevice<'_, Backend>,
        link: &L,
    ) -> BuildResult<()> {
        assert!(link.next(Some(soon()))?.is_none(), "it is asked something");
        Ok(())
    }

    fn finish((): ()) -> BuildResult<()> {
        Ok(())
    }
}

/// What the leader says that it asks of the tower over `network`: of each device, a service.
fn asks_the_tower(network: &str, asked: &[(&str, &str)]) -> Vec<Asked> {
    let asked = asked.iter().map(|(device, service)| Asked {
        host: "tower".into(),
        device: (*device).into(),
        service: (*service).into(),
        network: network.into(),
    });
    asked.collect()
}

impl Cluster {
    /// The desk by hand, which asks for `asked`, each a device of the tower and its service, and whose network `name` to the tower is connected.
    /// Nothing was said over that yet.
    fn connects(&self, name: &str, asked: &[(&str, &str)]) -> ByHand {
        let start = self.gathers();
        let networks = self.wired(name);
        let asks = asks_the_tower(name, asked);
        let begins = Begins {
            networks,
            rows: 1,
            asks,
        };
        tell(&start, &begins).unwrap();

        let connecting = Connecting::of(start, self.kinds());
        let desk = self.host("desk").description().unwrap();
        let desk = desk.connecting::<Three>().unwrap();
        let backend = Arc::new(Backend::new());
        let connected = connecting.connect(&desk, begins.networks, &backend, soon());
        connected.unwrap()
    }
}

type ByHand = Connected<<Three as ConnectsOn<Backend>>::Link, <Three as Connects>::Control>;

/// The leader goes once it has said that it is over, while the worker closes its network; the next session is as if that hadn't been.
#[test]
fn a_worker_goes_on_after_a_leader_that_goes_as_it_ends() {
    let cluster = Cluster::of(&["desk", "tower"], &[("copied", "desk", "tower")]);
    let begun = Arc::new(AtomicUsize::new(0));
    let (closes, closing) = mpsc::channel();
    let kind = Watched {
        closes,
        ..Watched::of(&cluster)
    };
    let (hears, ended) = hears();
    let handle = Worker::on(cluster.host("tower"))
        .connecting(kind)
        .serving(&cluster.gpu("tower"), Quiet(Arc::clone(&begun)))
        .on_session_ended(hears)
        .start(cluster.join())
        .unwrap();
    let tower = Started { handle, ended };

    for goes in [true, false] {
        let Connected {
            networks,
            mut links,
        } = cluster.connects("copied", &[("gpu", "quiet")]);
        let link = links.remove(0).link;
        link.stop(Some(soon())).unwrap();
        link.close(Some(soon())).unwrap();
        tell(networks.start(), &Ends).unwrap();
        if goes {
            closing.recv_timeout(SOON).unwrap();
            networks.start().abort("the lights went out");
            drop(networks);
            assert!(tower.lost().contains("the lights went out"));
            // As it lets go of what is lost.
            while closing.try_recv().is_ok() {}
        } else {
            networks.finish(soon()).unwrap();
            assert_matches!(tower.next(), SessionEnded::Served(()));
        }
    }
    assert_eq!(begun.load(Ordering::Relaxed), 2);
    tower.stop().0.unwrap();
    all_let_go(&cluster.fabric);
}

/// Reads as the disks do, once whoever holds it up lets it: the first read says so.
#[derive(Clone)]
struct HeldUp(Sender<()>, Arc<AtomicBool>);

struct HeldUpReader<R>(R, HeldUp);

impl<X: Experts, T> MakeReader<X, T> for HeldUp {
    type Reader = HeldUpReader<Disks<X>>;

    fn open(self, files: ExpertFiles<'_, X, T>) -> Result<Self::Reader> {
        Ok(HeldUpReader(store::Disks::default().open(files)?, self))
    }
}

impl<R: Reader> Reader for HeldUpReader<R> {
    fn size(&self) -> usize {
        self.0.size()
    }

    fn parts(&self, key: ExpertKey) -> Result<Vec<Range<usize>>> {
        self.0.parts(key)
    }

    fn read(&self, key: ExpertKey, part: usize) -> Result<Cow<'_, [u8]>> {
        let HeldUp(reads, goes_on) = &self.1;
        let until = soon();
        while !goes_on.load(Ordering::Acquire) {
            // Nobody may listen any more.
            let _ = reads.send(());
            assert!(Instant::now() < until, "it is held up for good");
            thread::sleep(Duration::from_millis(1));
        }
        self.0.read(key, part)
    }
}

/// Lets what is held up go on as this goes.
struct GoesOn(Arc<AtomicBool>);

impl Drop for GoesOn {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

/// The start is lost after the worker agreed with its leader, before it is told what it runs; and, by another worker, while its store loads.
#[test]
fn a_worker_goes_on_after_a_start_that_is_lost_before_it_runs() {
    let cables = [("left", "desk", "tower"), ("set", "desk", "shelf")];
    let cluster = Cluster::of(&["desk", "tower"], &cables[..1]);
    let tower = cluster.starts("tower", cluster.experts().without_model_agreement());
    let connected = cluster.connects("left", &[("gpu", "experts")]);
    // It has answered that, and waits to be told what it runs.
    parallel::agree(&connected.links[0].link, &trusting()).unwrap();
    connected.networks.start().abort("never mind");
    drop(connected);
    assert!(tower.lost().contains("never mind"));
    let there = of("tower");
    let pool = ExpertPool::over(OwnDevice).and(&there);
    let built = leads!(cluster, pool.placed_by(HelperShare::of(0.5)), .without_model_agreement());
    says_the_same!(cluster, built);
    assert!(tower.served().answered > 0);
    tower.stop().0.unwrap();

    let cluster = Cluster::of(&["desk", "tower", "shelf"], &cables);
    let (reads, reading) = mpsc::channel();
    let goes_on = Arc::new(AtomicBool::new(false));
    let held_up = preloaded().read_by(HeldUp(reads, Arc::clone(&goes_on)));
    let tower = cluster.starts("tower", cluster.experts().cached_in(held_up));
    // Also if this fails: it waits for the worker, and that for its store.
    let _goes_on = GoesOn(Arc::clone(&goes_on));
    let (fails, shelf) = by_hand(&cluster, "shelf");
    let fails = on_thread(move || {
        reading.recv_timeout(SOON).unwrap();
        fails.send("enough").unwrap();
    });
    let there = ["tower", "shelf"].map(of);
    let leads = || {
        let pool = ExpertPool::over(OwnDevice).and(&there[0]).and(&there[1]);
        leads!(cluster, pool.placed_by(HelperShare::of(1.0)))
    };
    let lost = leads().map(drop).unwrap_err().to_string();
    assert!(lost.contains("enough"), "{lost}");
    fails.recv_timeout(SOON).unwrap();
    shelf.recv_timeout(SOON).unwrap();
    // It is still loading, which it waits for.
    assert_matches!(tower.ended.try_recv(), Err(mpsc::TryRecvError::Empty));
    goes_on.store(true, Ordering::Release);
    assert!(tower.lost().contains("enough"));

    let shelf = cluster.starts("shelf", cluster.experts());
    says_the_same!(cluster, leads());
    for worker in [tower, shelf] {
        worker.served();
        worker.stop().0.unwrap();
    }
    all_let_go(&cluster.fabric);
}

/// A worker that goes, here as its handle does, ends every host's session, each of which hears which it was; and once it is there again, so are
/// all.
#[test]
fn a_worker_that_goes_and_comes_back_finds_the_others_there() {
    let cables = [("left", "desk", "tower"), ("set", "desk", "shelf")];
    let cluster = Cluster::of(&["desk", "tower", "shelf"], &cables);
    let shelf = cluster.starts("shelf", cluster.experts());
    let there = ["tower", "shelf"].map(of);
    let leads = || {
        let pool = ExpertPool::over(OwnDevice).and(&there[0]).and(&there[1]);
        leads!(cluster, pool.placed_by(HelperShare::of(1.0)))
    };
    let stopped = "host tower failed: it was stopped";

    let tower = cluster.starts("tower", cluster.experts());
    let mut ready = leads().unwrap();
    assert!(runs(ready.engine(), &[short()])[0].is_ok());
    let Started { handle, ended } = tower;
    drop(handle);
    assert_matches!(ended.try_recv(), Ok(SessionEnded::Lost(_)));
    let error = ready.finish(Ok(())).unwrap_err().to_string();
    assert!(error.contains(stopped), "{error}");
    assert!(shelf.lost().contains(stopped));

    let tower = cluster.starts("tower", cluster.experts());
    says_the_same!(cluster, leads());
    assert!(tower.served().answered > 0 && shelf.served().answered > 0);
    for worker in [tower, shelf] {
        worker.stop().0.unwrap();
    }
    all_let_go(&cluster.fabric);
}

/// While it waits, for a leader that isn't there or one that waits for others; and by any number of stoppers, also once it has ended.
#[test]
fn a_worker_that_waits_is_stopped_at_once() {
    let cables = [("left", "desk", "tower"), ("set", "desk", "shelf")];
    let cluster = Cluster::of(&["desk", "tower", "shelf"], &cables);
    let nobody = TcpListener::bind("127.0.0.1:0").unwrap();
    let at = nobody.local_addr().unwrap().to_string();
    drop(nobody);
    let began = Instant::now();
    let worker = Worker::on(cluster.host("tower"))
        .connecting(cluster.kinds())
        .serving(&cluster.gpu("tower"), cluster.experts())
        .start(Join::to(at))
        .unwrap();
    // Another thread waits for it meanwhile.
    let stoppers = [worker.stopper(), worker.stopper()];
    let waits = on_thread(move || worker.wait());
    thread::sleep(Duration::from_millis(50));
    assert_matches!(waits.try_recv(), Err(mpsc::TryRecvError::Empty));
    for stopper in &stoppers {
        stopper.stop();
    }
    ended(&waits).unwrap();
    stoppers[0].stop();

    // The shelf never comes.
    let tower = cluster.starts("tower", cluster.experts());
    thread::scope(|scope| {
        let leader = scope.spawn(|| {
            let desk = cluster.host("desk").description().unwrap();
            let until = Instant::now() + Duration::from_secs(1);
            let listen = cluster.listen();
            listen
                .gather(desk.connecting::<Three>().unwrap(), [""; 0], until)
                .map(drop)
        });
        thread::sleep(Duration::from_millis(200));
        let (stopped, sessions) = tower.stop();
        stopped.unwrap();
        assert!(sessions.is_empty(), "none began: {sessions:?}");
        assert!(leader.join().unwrap().is_err());
    });
    assert!(began.elapsed() < SOON, "{:?}", began.elapsed());
}

/// What a test does on the device's backend.
type OnBackend = dyn Fn(&Arc<Backend>) + Send + Sync;

/// What a test does as a service begins, and once that has let go.
struct Hooks {
    begins: Box<OnBackend>,
    finished: Box<dyn Fn() + Send + Sync>,
}

impl Hooks {
    fn begins(hook: impl Fn(&Arc<Backend>) + Send + Sync + 'static) -> Arc<Self> {
        Self::both(hook, || ())
    }

    fn both(
        begins: impl Fn(&Arc<Backend>) + Send + Sync + 'static,
        finished: impl Fn() + Send + Sync + 'static,
    ) -> Arc<Self> {
        Arc::new(Self {
            begins: Box::new(begins),
            finished: Box::new(finished),
        })
    }
}

/// The service `S`, as which it is known, beside which something is done in each session.
struct Beside<S>(S, Arc<Hooks>);

impl<S: Service<Backend>> Service<Backend> for Beside<S> {
    const NAME: &'static str = S::NAME;
    const PURPOSE: Purpose = S::PURPOSE;
    type Ready = (S::Ready, Arc<Hooks>);
    type Serving = (S::Serving, Arc<Hooks>);
    type Did = S::Did;

    fn prepare(self) -> BuildResult<Self::Ready> {
        Ok((self.0.prepare()?, self.1))
    }

    fn begin(
        (ready, hooks): &Self::Ready,
        on: &ServiceDevice<'_, Backend>,
    ) -> BuildResult<Self::Serving> {
        (hooks.begins)(on.backend);
        Ok((S::begin(ready, on)?, Arc::clone(hooks)))
    }

    fn serve<L: ServingLink<Backend>>(
        (ready, _): &Self::Ready,
        (serving, _): &mut Self::Serving,
        on: &ServiceDevice<'_, Backend>,
        link: &L,
    ) -> BuildResult<()> {
        S::serve(ready, serving, on, link)
    }

    fn finish((serving, hooks): Self::Serving) -> BuildResult<S::Did> {
        let did = S::finish(serving);
        (hooks.finished)();
        did
    }
}

/// A service that has nothing to report is left out of its leader's report, and one beside it isn't.
#[test]
fn a_service_may_have_nothing_to_report() {
    let cables = [("left", "desk", "tower"), ("copied", "desk", "shelf")];
    let cluster = Cluster::of(&["desk", "tower", "shelf"], &cables);
    let tower = cluster.starts("tower", cluster.experts());
    let silent = Beside(cluster.experts(), Hooks::begins(|_| ()));
    let shelf = cluster.starts("shelf", silent);

    let there = [of("tower"), of("shelf")];
    let pool = ExpertPool::over(OwnDevice).and(&there[0]).and(&there[1]);
    let built = leads!(cluster, pool.placed_by(HelperShare::of(1.0)));
    let report = says_the_same!(cluster, built);
    let exchanges = &report["exchanges"];
    assert_eq!(exchanges["tower.gpu"]["served"], tower.served().report());
    assert!(shelf.served().answered > 0);
    assert_eq!(exchanges["shelf.gpu"]["network"], "copied");
    assert!(exchanges["shelf.gpu"].get("served").is_none());
    for worker in [tower, shelf] {
        worker.stop().0.unwrap();
    }
    all_let_go(&cluster.fabric);
}

/// The other hosts hear at once that a worker was stopped, though it is still at something of its own, which it waits for.
#[test]
fn a_worker_that_is_stopped_ends_what_it_does_first() {
    let cluster = pair_of();
    let (begins, begun) = mpsc::channel();
    let (go_on, waits) = mpsc::channel::<()>();
    let waits = Mutex::new(waits);
    let holds_up = Hooks::begins(move |_| {
        begins.send(()).unwrap();
        waits.lock().unwrap().recv_timeout(SOON).unwrap();
    });
    let tower = cluster.starts("tower", Beside(cluster.experts(), holds_up));

    let stopper = tower.handle.stopper();
    let stops = on_thread(move || {
        begun.recv_timeout(SOON).unwrap();
        stopper.stop();
    });
    let there = of("tower");
    let refused = leads!(cluster, &there).map(drop).unwrap_err();
    let refused = refused.to_string();
    assert!(
        refused.contains("host tower failed: it was stopped"),
        "{refused}"
    );
    stops.recv_timeout(SOON).unwrap();
    let waited = tower.ended.recv_timeout(Duration::from_millis(100));
    assert_matches!(waited, Err(RecvTimeoutError::Timeout));

    go_on.send(()).unwrap();
    assert!(tower.lost().contains("it was stopped"));
    super::ended(&on_thread(move || tower.handle.wait())).unwrap();
    all_let_go(&cluster.fabric);
}

/// Something still works on its device: how the session ended is told all the same, and then why there is no other.
#[test]
fn a_worker_whose_device_is_still_used_cant_go_on() {
    // Its device is waited for five seconds in each.
    thread::scope(|scope| {
        for how in ["went well", "was lost", "was stopped as it ended"] {
            scope.spawn(move || ends_with_its_device_used(how));
        }
    });
}

fn ends_with_its_device_used(how: &str) {
    let cluster = pair_of();
    let still = Arc::new(Mutex::new(None));
    let (sends, finished) = mpsc::channel();
    let hooks = Hooks::both(
        {
            let still = Arc::clone(&still);
            move |backend| *still.lock().unwrap() = Some(Arc::clone(backend))
        },
        move || sends.send(()).unwrap(),
    );
    let tower = cluster.starts("tower", Beside(cluster.experts(), hooks));
    let (stopper, fabric) = (tower.handle.stopper(), Arc::clone(&cluster.fabric));
    let there = of("tower");
    let ready = leads!(cluster, &there).unwrap();
    match how {
        "went well" => {
            // The leader hears it from the worker, which had yet to say that it was done.
            let error = ready.finish(Ok(())).unwrap_err().to_string();
            let used = "host tower failed: device gpu is still used";
            assert!(error.contains(used), "{error}");
            assert_matches!(tower.next(), SessionEnded::Served(_));
        }
        "was lost" => {
            drop(ready);
            assert!(tower.lost().contains("host desk failed"));
        }
        _ => {
            let stops = on_thread(move || {
                finished.recv_timeout(SOON).unwrap();
                // The networks have closed, after which it waits five seconds for the device.
                all_let_go(&fabric);
                thread::sleep(Duration::from_millis(500));
                stopper.stop();
            });
            let error = ready.finish(Ok(())).unwrap_err().to_string();
            // It had yet to say what it did.
            let why = "host tower failed: it was stopped";
            assert!(error.contains(why), "{error}");
            stops.recv_timeout(SOON).unwrap();
            assert!(tower.lost().contains("it was stopped"));
        }
    }

    let Started { handle, ended } = tower;
    let error = super::ended(&on_thread(move || handle.wait())).unwrap_err();
    assert_matches!(cause(&error), DevicesError::Used(name) if name == "gpu");
    let after = ended.recv_timeout(SOON);
    assert_matches!(
        after,
        Err(RecvTimeoutError::Disconnected),
        "it took part in another"
    );
    drop(still.lock().unwrap().take());
}

/// Opens the CPU, unless it is to fail, and counts how often it did.
#[derive(Clone, Default)]
struct Counted(Arc<AtomicUsize>, bool);

impl Driver for Counted {
    const NAME: &'static str = "counted";
}

impl Opens for Counted {
    type Backend = Backend;
    type Hold = <Cpu as Opens>::Hold;

    fn open(&self, purpose: Purpose) -> Result<(Arc<Backend>, Self::Hold)> {
        if self.1 {
            return Err(rheon::Error::Abandoned);
        }
        self.0.fetch_add(1, Ordering::Relaxed);
        Cpu.open(purpose)
    }
}

/// The worker on the host that has `device`, one of `cluster`'s, started with its experts there, kept in `store`.
fn starts_on(
    cluster: &Cluster,
    device: &Device<Counted, InMemory>,
    store: EqualSlots,
    ended: impl HearsEnds<Served> + FnMut(SessionEnded<Served>) + Send + 'static,
) -> BuildResult<WorkerHandle> {
    Worker::on(&device.host())
        .connecting(cluster.kinds())
        .serving(device, cluster.experts().cached_in(store))
        .on_session_ended(ended)
        .start(cluster.join())
}

/// Whoever starts a worker hears of these at once, not whoever leads.
#[test]
fn what_is_wrong_on_its_own_host_fails_a_worker_as_it_starts() {
    let cluster = pair_of();
    let tower = cluster.host("tower");
    let device = |name: &str, fails| {
        let driver = Counted(Arc::default(), fails);
        tower.device(driver).named(name).host_memory()
    };
    let fails = |device: &Device<Counted, InMemory>, store: EqualSlots| {
        let started = starts_on(&cluster, device, store, |_| ());
        started.map(drop).unwrap_err()
    };
    let broken = fails(&device("broken", true), preloaded());
    assert_matches!(broken, BuildError::Component(rheon::Error::Abandoned));

    let device = device("gpu", false);
    let nowhere = fails(
        &device,
        preloaded().read_by(store::Disks::of(["not/a/folder"])),
    );
    assert!(nowhere.to_string().contains("not/a/folder"), "{nowhere}");

    let worker = Worker::on(cluster.host("tower")).connecting(cluster.kinds());
    let worker = worker.serving(&cluster.gpu("desk"), cluster.experts());
    let refused = worker.start(cluster.join()).map(drop).unwrap_err();
    assert_matches!(cause(&refused), WorkerError::Host { host, .. } if host == "tower");
}

/// Hosts between, one without a service and one whose service nobody asks for, whose device stays closed.
#[test]
fn a_worker_that_isnt_asked_goes_on_too() {
    let cables = [
        ("set", "desk", "tower"),
        ("set", "tower", "shelf"),
        ("set", "shelf", "attic"),
    ];
    let cluster = Cluster::of(&FOUR, &cables);
    let (hears_tower, tower) = hears();
    let passes_on = Worker::on(cluster.host("tower"))
        .connecting(cluster.kinds())
        .on_session_ended(hears_tower)
        .start(cluster.join())
        .unwrap();
    let opened = Counted::default();
    let (hears_shelf, shelf) = hears();
    let device = cluster.host("shelf").device(opened.clone()).host_memory();
    let unasked = starts_on(&cluster, &device, preloaded(), hears_shelf).unwrap();
    let attic = cluster.starts("attic", cluster.experts());
    // Once, to see that it can be.
    assert_eq!(opened.0.load(Ordering::Relaxed), 1);

    let there = of("attic");
    for _ in 0..2 {
        let pool = ExpertPool::over(OwnDevice).and(&there);
        let built = leads!(cluster, pool.placed_by(HelperShare::of(0.5)));
        says_the_same!(cluster, built);
        assert_matches!(tower.recv_timeout(SOON), Ok(SessionEnded::Unasked));
        assert_matches!(shelf.recv_timeout(SOON), Ok(SessionEnded::Unasked));
        assert!(attic.served().answered > 0);
    }
    assert_eq!(opened.0.load(Ordering::Relaxed), 1);

    attic.stop().0.unwrap();
    passes_on.stop().unwrap();
    unasked.stop().unwrap();
    all_let_go(&cluster.fabric);
}

/// What a joining host says first, and a leader's one answer to it: that it isn't wanted, for `why`.
fn refuses(listener: &TcpListener, why: &str) {
    let listener = listener.try_clone().unwrap();
    let accepted = on_thread(move || listener.accept());
    let (mut stream, _) = accepted.recv_timeout(SOON).unwrap().unwrap();
    stream.set_read_timeout(Some(SOON)).unwrap();
    let mut opening = [0; 16];
    stream.read_exact(&mut opening).unwrap();
    let len = u32::from_le_bytes(opening[12..].try_into().unwrap());
    let mut joins = vec![0; len as usize];
    stream.read_exact(&mut joins).unwrap();

    let says = serde_json::json!({ "Refuses": why }).to_string();
    let len = u32::try_from(says.len()).unwrap();
    stream.write_all(&len.to_le_bytes()).unwrap();
    stream.write_all(says.as_bytes()).unwrap();
}

/// It asks again each second, hears the same once, and is there once a leader needs it.
#[test]
fn a_worker_that_is_refused_hears_so_once() {
    let cluster = pair_of();
    let tower = cluster.starts("tower", cluster.experts());
    for why in ["not today", "not today", "nor tomorrow"] {
        refuses(&cluster.listener, why);
    }
    leads_the_tower!(cluster, 1.0);
    for why in ["not today", "nor tomorrow"] {
        let refused = tower.next();
        assert_matches!(refused, SessionEnded::Refused(said) if said.to_string().contains(why));
    }
    tower.served();
    tower.stop().0.unwrap();
}

/// A pair whose channels copy, which says as it is to close, and then lets go of all, or of all but something that stays `behind`.
#[derive(Clone)]
struct Watched {
    pair: CopiedPair,
    /// What ends the network, sent once this host has connected it: ended earlier, it may fail to connect, which this host says at once.
    controls: Sender<<CopiedPair as Connects>::Control>,
    closes: Sender<()>,
    behind: bool,
}

impl Watched {
    /// One that nobody watches yet, on the fabric of `cluster`.
    fn of(cluster: &Cluster) -> Self {
        Self {
            pair: CopiedPair::on(&cluster.fabric, JacclPairCopied::new()),
            controls: mpsc::channel().0,
            closes: mpsc::channel().0,
            behind: false,
        }
    }
}

#[derive(Clone)]
struct WatchedControl(<CopiedPair as Connects>::Control, Sender<()>, bool);

impl Control for WatchedControl {
    fn abort(&self, why: &str) {
        self.0.abort(why);
    }

    fn lost(&self) -> Option<rheon::Error> {
        self.0.lost()
    }

    fn close(&self, until: Instant) -> Closed {
        // Nobody may listen any more.
        let _ = self.1.send(());
        let closed = self.0.close(until);
        if self.2 { Closed::Held } else { closed }
    }
}

impl NetworkKind for Watched {
    const NAME: &'static str = CopiedPair::NAME;
    const FORMS: Forms = CopiedPair::FORMS;
    type Interface = <CopiedPair as NetworkKind>::Interface;

    fn paths(wires: &Wires<'_>) -> rheon_cluster::Result<Paths> {
        CopiedPair::paths(wires)
    }
}

impl Connects for Watched {
    type Control = WatchedControl;

    fn control(&self, member: &Member) -> WatchedControl {
        WatchedControl(self.pair.control(member), self.closes.clone(), self.behind)
    }

    fn forward(&self, _: &Member, _: &WatchedControl) -> Result<()> {
        unreachable!("both hosts of a pair talk")
    }
}

impl ConnectsOn<Backend> for Watched {
    type Link = <CopiedPair as ConnectsOn<Backend>>::Link;

    fn connect(
        &self,
        member: &Member,
        control: &WatchedControl,
        backend: &Arc<Backend>,
    ) -> Result<Vec<Self::Link>> {
        let links = self.pair.connect(member, &control.0, backend)?;
        // Nobody may listen.
        let _ = self.controls.send(control.0.clone());
        Ok(links)
    }
}

/// The session's own end is told, and then which network ends the worker, also one that is being stopped.
#[test]
fn a_worker_whose_network_is_held_cant_go_on() {
    for is_stopped in [false, true] {
        let cluster = Cluster::of(&["desk", "tower"], &[("copied", "desk", "tower")]);
        let (hears, ended) = hears();
        let host = cluster.host("tower");
        let tower = Worker::on(host)
            .connecting(Watched {
                behind: true,
                ..Watched::of(&cluster)
            })
            .serving(&cluster.gpu("tower"), cluster.experts())
            .on_session_ended(hears)
            .start(cluster.join())
            .unwrap();
        let there = of("tower");
        let ready = leads!(cluster, &there).unwrap();
        let ends = if is_stopped {
            on_thread(move || tower.stop())
        } else {
            on_thread(move || tower.wait())
        };
        if is_stopped {
            assert!(super::ended(&ends).is_err());
            drop(ready);
        } else {
            assert!(ready.finish(Ok(())).is_err());
            let error = super::ended(&ends).unwrap_err();
            let WorkerError::Held(held) = cause(&error) else {
                panic!("{error}");
            };
            assert_eq!(held, &["copied"]);
        }
        let Ok(SessionEnded::Lost(why)) = ended.recv() else {
            panic!("it wasn't lost");
        };
        assert_eq!(
            why.to_string().contains("it was stopped"),
            is_stopped,
            "{why}"
        );
        assert!(ended.recv().is_err(), "it took part in another");
    }
}

/// Whatever the leader is about to say to a host whose link has just gone, it waits a moment for why, and names that.
#[test]
fn a_host_that_goes_while_the_engine_is_built_is_named_with_its_cause() {
    thread::scope(|scope| {
        for step in ["agree", "offer", "place"] {
            scope.spawn(move || goes_at(step));
        }
    });
}

fn goes_at(step: &'static str) {
    let cluster = Cluster::of(&["desk", "tower"], &[("copied", "desk", "tower")]);
    let (controls, control) = mpsc::channel();
    let kind = Watched {
        controls,
        ..Watched::of(&cluster)
    };
    let tower = Worker::on(cluster.host("tower"))
        .connecting(kind)
        .serving(&cluster.gpu("tower"), cluster.experts())
        .start(cluster.join())
        .unwrap();
    let stopper = tower.stopper();
    let goes = Nowhere(step, move || {
        control
            .recv_timeout(SOON)
            .unwrap()
            .abort("the cable is cut");
        let stopper = stopper.clone();
        // Sooner than either host says itself that the network is lost.
        thread::spawn(move || {
            thread::sleep(Duration::from_millis(200));
            stopper.stop();
        });
    });
    let there = of("tower");
    let pool = ExpertPool::over(OwnDevice).and(goes).and(&there);
    let built = leads!(cluster, pool.placed_by(HelperShare::of(1.0)));
    let error = built.map(drop).unwrap_err().to_string();
    let expected = "host tower failed: it was stopped";
    assert!(error.contains(expected), "{step}: {error}");
    super::ended(&on_thread(move || tower.wait())).unwrap();
}

/// A link that is given by hand, to a host of no start or of another: no host that joined is waited for, or named, for what that failed with.
#[test]
fn a_link_by_hand_that_goes_beside_hosts_that_joined_is_named_itself() {
    let cluster = pair_of();
    let tower = cluster.starts("tower", cluster.experts());
    let elsewhere = pair_of();
    let (fails, other) = by_hand(&elsewhere, "tower");
    let Connected {
        networks,
        mut links,
    } = elsewhere.connects("left", &[("gpu", "experts")]);
    let linked = LinkedExperts::over(links.remove(0).link);
    let goes = Nowhere("place", move || {
        fails.send("enough").unwrap();
        other.recv_timeout(SOON).expect("it ends");
    });

    let there = of("tower");
    let pool = ExpertPool::over(linked).and(goes).and(&there);
    let built = leads!(cluster, pool.placed_by(HelperShare::of(1.0)));
    let error = built.map(drop).unwrap_err().to_string();
    assert!(error.starts_with("rank 1: send placement"), "{error}");
    // Which the host that joined hears of.
    assert!(tower.lost().contains("send placement"));
    tower.stop().0.unwrap();
    drop(networks);
}

/// Whoever waits for a worker hears that what it told panicked.
#[test]
fn a_panic_on_a_workers_thread_is_whoever_waits_for_its() {
    let cluster = pair_of();
    let panics = |_: SessionEnded<Served>| panic!("out of ink");
    let device = cluster.host("tower").device(Counted::default());
    let device = device.host_memory();
    let tower = starts_on(&cluster, &device, preloaded(), panics).unwrap();
    drop(cluster.gathers());
    let waited = panic::catch_unwind(AssertUnwindSafe(|| tower.wait()));
    let why = waited.unwrap_err();
    assert_eq!(why.downcast_ref::<&str>(), Some(&"out of ink"));
}

mod several;
