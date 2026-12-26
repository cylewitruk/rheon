//! A worker: which device it takes, a service made outside rheon and what becomes of its link, and what one that serves experts says of them
//! before it is told which it runs, here to a host that a test plays by hand.

use std::{
    assert_matches,
    collections::BTreeMap,
    sync::{
        Arc, Mutex,
        mpsc::{self, Receiver},
    },
    thread,
    time::{Duration, Instant},
};

use jaccl_rs::fake::FakeLink;
use rheon::{
    Dense, Engine, Error, ExpertKey, Result,
    builder::{
        BuildError, BuildResult, LinkedExperts, MakeRequesting, MakeServing, ServedExperts,
        Service, ServingLink, Worker,
        link::MakeLink,
        parts::trusting,
        placement::HelperShare,
        store::{
            Cache, EqualSlots,
            layout::{Budget, Equal, EvictedBy, MakeLayout},
        },
        worker::{ServiceDevice, WorkerError},
    },
    cluster::{DeviceId, Host, gib},
    cpu::{Backend, Cpu},
    experts_store::{Keep, OnDemand, Reader},
    family::Tensors,
    parallel_expert::{self as parallel, Offer, Placement},
    safetensors::Checkpoint,
    settings::{Section, Settings},
    testing::{Config, MadeUpRouted, cores, picks, settings, slots, worker},
    transport::{
        Request as _, Requests as _,
        inproc::{self, Requester},
    },
};
use rheon_testing::cause;
use rheon_transport_jaccl::{Link, Slots, Zero, in_process_zero_copy};
use serde::{Deserialize, Serialize};

/// How soon everything has to end.
const SOON: Duration = Duration::from_secs(20);

fn soon() -> Instant {
    Instant::now() + SOON
}

/// Another host may be called the same.
#[test]
fn a_worker_takes_its_own_hosts_devices_alone() {
    let [shelf, other] = ["shelf"; 2].map(Host::local);
    let far = other.device("gpu").driven_by(Cpu).host_memory();
    let worker = Worker::on(&shelf).serving(&far, Echo::default());
    let (_, link) = inproc::link();
    let refused = worker.run_over(link).unwrap_err();
    let expected = WorkerError::Host {
        device: "shelf.gpu".into(),
        host: "shelf".into(),
    };
    assert_eq!(cause::<WorkerError>(&refused), &expected);

    // The host that a device says it has is its own.
    assert!(far.host().has(far.reference().id()));
}

/// Answers each request with its bytes, as many times as its settings say, and fails at one that is empty.
#[derive(Clone, Default)]
struct Echo(Log);

/// What the service did, in order.
type Log = Arc<Mutex<Vec<&'static str>>>;

fn note(log: &Log, did: &'static str) {
    log.lock().unwrap().push(did);
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default)]
struct EchoSettings {
    times: usize,
}

impl Section for EchoSettings {
    const NAME: &'static str = "echo";
}

/// Its log, and how many it answered.
struct Answering(Log, usize);

impl Service<Backend> for Echo {
    const NAME: &'static str = "echo";
    type Settings = EchoSettings;
    type Ready = Log;
    type Serving = Answering;
    type Did = usize;

    fn settings(&self, settings: &mut Settings, _: &DeviceId) -> BuildResult<EchoSettings> {
        Ok(settings.section()?)
    }

    fn prepare(self, _: &EchoSettings) -> BuildResult<Log> {
        note(&self.0, "prepared");
        Ok(self.0)
    }

    fn begin(
        log: &Log,
        _: &ServiceDevice<'_, Backend>,
        settings: &EchoSettings,
    ) -> BuildResult<Answering> {
        if settings.times == 0 {
            return Err(Error::request(std::io::Error::other("nothing to repeat")).into());
        }
        note(log, "begun");
        Ok(Answering(Arc::clone(log), 0))
    }

    fn serve<L: ServingLink<Backend>>(
        _: &Log,
        serving: &mut Answering,
        _: &ServiceDevice<'_, Backend>,
        link: &L,
        settings: &EchoSettings,
    ) -> BuildResult<()> {
        while let Some(request) = link.next(Some(soon()))? {
            if request.bytes().is_empty() {
                return Err(Error::request(std::io::Error::other("nothing to say")).into());
            }
            let reply = request.bytes().repeat(settings.times);
            link.reply(request, &reply)?;
            serving.1 += 1;
        }
        Ok(())
    }

    fn finish(Answering(log, answered): Answering) -> BuildResult<usize> {
        note(&log, "finished");
        Ok(answered)
    }
}

/// `Echo` on this host's cores, so many times: what came of it, what it did, and what `asks` gives.
fn echoing<T>(
    times: usize,
    asks: impl FnOnce(Requester) -> T,
) -> (BuildResult<usize>, Vec<&'static str>, T) {
    let (requester, answers) = inproc::link();
    let settings = settings(&[&format!("echo.times={times}")]);
    let echo = Echo::default();
    let log = Arc::clone(&echo.0);
    let (served, asked) = thread::scope(|scope| {
        let serving = scope.spawn(|| {
            worker(&cores(), echo)
                .with_settings(settings)
                .run_over(answers)
        });
        let asked = asks(requester);
        (serving.join().unwrap(), asked)
    });
    let log = log.lock().unwrap().clone();
    (served, log, asked)
}

/// Through the public API alone.
#[test]
fn a_service_made_outside_rheon_is_served() {
    let (served, log, said) = echoing(3, |asks| {
        let ticket = asks.submit(1, b"ha", 16, Some(soon())).unwrap();
        let mut reply = [0; 16];
        let len = asks.wait(ticket, &mut reply, Some(soon())).unwrap();
        asks.stop(Some(soon())).unwrap();
        reply[..len].to_vec()
    });
    assert_eq!(said, b"hahaha");
    assert_eq!(served.unwrap(), 1);
    assert_eq!(log, ["prepared", "begun", "finished"]);
}

/// Whoever asks hears why at once, and the service still lets go of what it has.
#[test]
fn a_service_that_fails_lets_whoever_asks_go() {
    let began = Instant::now();
    let (served, log, why) = echoing(3, |asks| {
        // The request is dropped, and whatever comes after it finds the link lost.
        let ticket = asks.submit(1, b"", 16, Some(soon())).unwrap();
        asks.wait(ticket, &mut [0; 16], Some(soon())).unwrap_err();
        why_lost(&asks)
    });
    assert!(why.contains("nothing to say"), "{why}");
    assert!(began.elapsed() < SOON);
    assert_matches!(served, Err(BuildError::Component(Error::Request(why)))
        if why.to_string().contains("nothing to say"));
    assert_eq!(log, ["prepared", "begun", "finished"]);
}

/// Why the link of `asks` was lost, once it is.
fn why_lost(asks: &Requester) -> String {
    let until = soon();
    loop {
        if let Some(lost) = asks.lost() {
            return lost.to_string();
        }
        assert!(Instant::now() < until, "it is never let go of");
        thread::sleep(Duration::from_millis(1));
    }
}

/// Whoever asks hears why, and nothing is let go of that wasn't begun.
#[test]
fn a_service_that_cant_begin_lets_whoever_asks_go() {
    let (served, log, why) = echoing(0, |asks| why_lost(&asks));
    assert!(why.contains("nothing to repeat"), "{why}");
    assert_matches!(served, Err(BuildError::Component(Error::Request(why)))
        if why.to_string().contains("nothing to repeat"));
    assert_eq!(log, ["prepared"]);
}

/// Panics as it serves, and lets go of what it began only once whoever asks has heard that the link is lost.
struct Panics(Receiver<()>, Log);

struct LetsGo(Arc<Mutex<Receiver<()>>>, Log);

impl Drop for LetsGo {
    fn drop(&mut self) {
        let heard = self.0.lock().unwrap().recv_timeout(SOON);
        note(
            &self.1,
            if heard.is_ok() {
                "in order"
            } else {
                "too soon"
            },
        );
    }
}

impl Service<Backend> for Panics {
    const NAME: &'static str = "panics";
    type Settings = ();
    type Ready = (Arc<Mutex<Receiver<()>>>, Log);
    type Serving = LetsGo;
    type Did = ();

    fn settings(&self, _: &mut Settings, _: &DeviceId) -> BuildResult<()> {
        Ok(())
    }

    fn prepare(self, (): &()) -> BuildResult<Self::Ready> {
        Ok((Arc::new(Mutex::new(self.0)), self.1))
    }

    fn begin(
        (heard, log): &Self::Ready,
        _: &ServiceDevice<'_, Backend>,
        (): &(),
    ) -> BuildResult<LetsGo> {
        Ok(LetsGo(Arc::clone(heard), Arc::clone(log)))
    }

    fn serve<L: ServingLink<Backend>>(
        _: &Self::Ready,
        _: &mut LetsGo,
        _: &ServiceDevice<'_, Backend>,
        _: &L,
        (): &(),
    ) -> BuildResult<()> {
        panic!("out of ink")
    }

    fn finish(_: LetsGo) -> BuildResult<()> {
        unreachable!("it panicked")
    }
}

/// The link goes first, so nobody waits for a service that panicked while that lets go.
#[test]
fn a_service_that_panics_loses_its_link_before_it_lets_go() {
    let (requester, answers) = inproc::link();
    let (tells, told) = mpsc::channel();
    let log = Log::default();
    let service = Panics(told, Arc::clone(&log));
    let serving = thread::spawn(|| worker(&cores(), service).run_over(answers));
    why_lost(&requester);
    tells.send(()).unwrap();
    let panicked = serving.join().map(drop).unwrap_err();
    assert_eq!(panicked.downcast_ref::<&str>(), Some(&"out of ink"));
    assert_eq!(*log.lock().unwrap(), ["in order"]);
}

/// What the experts of the made-up model, kept in `store`, say to `asks`, the other host by hand, which then has them run
/// what `runs` says and stops.
fn asked<T>(
    store: EqualSlots,
    asks: impl FnOnce(&Requester) -> T,
    runs: impl Fn(ExpertKey) -> bool,
) -> (BuildResult<usize>, T) {
    let made = MadeUpRouted::folder();
    let tensors = Checkpoint::read(&made.0).unwrap();
    let tensors = Tensors::new(&made.0, &tensors).stored_as::<Dense>();
    let settings = settings(&["build.validation=\"trust\""]);
    let (requester, answers) = inproc::link();
    thread::scope(|scope| {
        let serving = scope.spawn(|| {
            let experts = ServedExperts::of_model::<MadeUpRouted>(tensors.clone()).cached_in(store);
            worker(&cores(), experts)
                .with_settings(settings)
                .run_over(answers)
        });
        parallel::agree(&requester, &trusting()).unwrap();
        let said = asks(&requester);
        let mut layers = BTreeMap::<u16, Vec<u16>>::new();
        for key in experts() {
            layers
                .entry(key.layer)
                .or_default()
                .push(u16::from(runs(key)));
        }
        let links = BTreeMap::from([(1, requester)]);
        parallel::tell(&links, &Placement::new(0, layers)).unwrap();
        links[&1].stop(Some(soon())).unwrap();
        let served = serving.join().unwrap();
        (served.map(|served| served.room[0]), said)
    })
}

/// Every expert of the made-up model.
fn experts() -> Vec<ExpertKey> {
    let config = Config::routed();
    let names = rheon::testing::expert_names(&config).unwrap();
    let each = names.iter().flat_map(|layer| {
        let experts = u16::try_from(layer.experts.len()).unwrap();
        (0..experts).map(|expert| ExpertKey {
            layer: layer.layer,
            expert,
        })
    });
    each.collect()
}

/// It says what it holds, and if it is asked for all that it offers, how many slots its store has.
#[test]
fn served_experts_offer_what_their_store_does() {
    let (room, (has, offered)) = asked(
        slots(7),
        |link| {
            (
                parallel::has(link).unwrap(),
                parallel::offered(link).unwrap(),
            )
        },
        |_| true,
    );
    let holds = Offer::holding(experts());
    assert_eq!(has.offer(), holds);
    let whole = Offer {
        slots: Some(7),
        ..holds
    };
    assert_eq!(offered.offer(), whole);
    assert_eq!(room.unwrap(), 7);
}

/// Slots that can't be counted.
#[derive(Clone, Copy)]
struct Uncounted(Equal);

impl<K: Keep> EvictedBy<K> for Uncounted {}

impl<B: rheon::Backend, K: Keep> MakeLayout<B, K> for Uncounted {
    type Room = <Equal as MakeLayout<B, K>>::Room;

    fn size(&self, largest: usize) -> Result<[usize; 2]> {
        MakeLayout::<B, K>::size(&self.0, largest)
    }

    fn slots(&self, _: usize) -> Result<Option<usize>> {
        Err(Error::request(std::io::Error::other("too many to count")))
    }

    fn store<R: Reader>(
        self,
        backend: &Arc<B>,
        room: [usize; 2],
        reader: R,
        rule: K,
    ) -> Result<OnDemand<B, R, K, Self::Room>> {
        self.0.store(backend, room, reader, rule)
    }
}

/// A store that nobody needs may be told anything, as long as nobody asks how many slots it has.
#[test]
fn what_a_store_has_room_for_is_said_only_if_asked() {
    let (room, has) = asked(
        EqualSlots::with_room(gib(u32::MAX)),
        |link| parallel::has(link).unwrap(),
        |_| false,
    );
    assert_eq!(has.offer(), Offer::holding(experts()));
    assert_eq!(room.unwrap(), 0);

    // They are counted for who asks alone.
    let made = MadeUpRouted::folder();
    let tensors = Checkpoint::read(&made.0).unwrap();
    let tensors = Tensors::new(&made.0, &tensors).stored_as::<Dense>();
    let (requester, answers) = inproc::link();
    thread::scope(|scope| {
        let serving = scope.spawn(|| {
            let uncounted = Cache::laid_out(Uncounted(Equal(Budget::Slots(12))));
            let experts = ServedExperts::of_model::<MadeUpRouted>(tensors.clone());
            worker(&cores(), experts.cached_in(uncounted))
                .with_settings(settings(&["build.validation=\"trust\""]))
                .run_over(answers)
        });
        parallel::agree(&requester, &trusting()).unwrap();
        parallel::has(&requester).unwrap();
        assert!(parallel::offered(&requester).is_err());
        let refused = serving.join().unwrap().unwrap_err();
        assert!(
            refused.to_string().contains("too many to count"),
            "{refused}"
        );
    });
}

/// A link that can't be made.
struct NoLink;

impl MakeLink for NoLink {}

impl MakeServing<Backend> for NoLink {
    type Link = inproc::Server;

    fn serving(self, _: &Arc<Backend>) -> rheon::Result<inproc::Server> {
        Err(Error::link_lost(std::io::Error::other("no cable")))
    }
}

#[test]
fn a_service_without_a_link_begins_nothing() {
    let echo = Echo::default();
    let log = Arc::clone(&echo.0);
    let error = worker(&cores(), echo).run_over(NoLink).unwrap_err();
    assert!(error.to_string().contains("no cable"), "{error}");
    assert_eq!(*log.lock().unwrap(), ["prepared"]);
}

/// An end of a pair without copies on its small channel, made already.
struct Made(Link<FakeLink, Zero<Backend, FakeLink>>);

impl MakeLink for Made {}

impl MakeRequesting<Backend> for Made {
    type Link = Link<FakeLink, Zero<Backend, FakeLink>>;

    fn requesting(self, _: &Arc<Backend>) -> rheon::Result<Self::Link> {
        Ok(self.0)
    }
}

impl MakeServing<Backend> for Made {
    type Link = Link<FakeLink, Zero<Backend, FakeLink>>;

    fn serving(self, _: &Arc<Backend>) -> rheon::Result<Self::Link> {
        Ok(self.0)
    }
}

/// Over a pair whose requests and replies land: one device's tokens, and requests read where they landed.
#[test]
fn a_worker_over_a_pair_reads_requests_where_they_land() {
    const PROMPT: [u32; 10] = [1, 70, 33, 202, 8, 104, 6, 1, 33, 250];
    let made = MadeUpRouted::folder();
    let tensors = Checkpoint::read(&made.0).unwrap();
    let tensors = Tensors::new(&made.0, &tensors).stored_as::<Dense>();
    let engine = || {
        Engine::for_model::<MadeUpRouted>()
            .with_tensors(tensors.clone())
            .on(&cores())
            .with_experts(|experts| experts.cached_in(slots(12)))
    };
    let mut alone = engine().build().unwrap();
    let want = picks(alone.engine(), &PROMPT, 12);
    alone.finish(Ok(())).unwrap();

    let cut = Slots {
        large: 33,
        small: Some([5, 9]),
    };
    let (asks, answers) =
        in_process_zero_copy(cut, [(); 2].map(|()| Arc::new(Backend::new()))).unwrap();
    let (got, served) = thread::scope(|scope| {
        let serving = scope.spawn(|| {
            let experts = ServedExperts::of_model::<MadeUpRouted>(tensors.clone());
            worker(&cores(), experts.cached_in(slots(12))).run_over(Made(answers))
        });
        let mut ready = engine()
            .with_experts(|experts| {
                let share = HelperShare::of(1.0);
                experts.provided_by(LinkedExperts::over(Made(asks)).placed_by(share))
            })
            .build()
            .unwrap();
        let got = picks(ready.engine(), &PROMPT, 12);
        (
            ready.finish(Ok(got)).unwrap(),
            serving.join().unwrap().unwrap(),
        )
    });
    assert_eq!(got, want);
    assert!(served.answered > 0 && served.in_place > 0, "{served:?}");
}
