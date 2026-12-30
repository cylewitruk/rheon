//! A worker with several services: devices that share their host's link say what one device says, each hears what is for it alone, and what
//! becomes of one is told of all, by its name.

use std::io;

use rheon::{
    builder::{
        GpuChoice, Hold, Requesting,
        joined::told::{Did, heard_from},
        network::{Among, Limited, Networks},
        worker::{Serves, ServiceDid},
    },
    parallel_expert::{Copied, Exchange},
};
use rheon_transport::{Lengths, Request as _, Serves as Answers};
use serde_json::{Value, json};

use super::*;

impl Cluster {
    /// The device `name` of the host `host`, which is its cores.
    fn device(&self, host: &str, name: &str) -> Device<Cpu, InMemory> {
        self.host(host).device(Cpu).named(name).host_memory()
    }
}

/// The started worker on the host `$host` of `$cluster`, and how its sessions end, once it has been given its services by `$serves`.
macro_rules! serves {
    ($cluster:expr, $host:expr, |$worker:ident| $serves:expr) => {{
        let (hears, ended) = hears();
        let $worker = Worker::on($cluster.host($host)).connecting($cluster.kinds());
        let handle = $serves.on_session_ended(hears).start($cluster.join());
        Started {
            handle: handle.unwrap(),
            ended,
        }
    }};
}

impl Started<Vec<ServiceDid>> {
    /// What each service did in the next session.
    #[track_caller]
    fn did(&self) -> Vec<ServiceDid> {
        match self.next() {
            SessionEnded::Served(did) => did,
            SessionEnded::Refused(why) | SessionEnded::Lost(why) => panic!("{why}"),
            SessionEnded::Unasked => panic!("it was asked nothing"),
        }
    }
}

/// Over each kind of network, however the experts are split, and in whichever order the devices are asked. One link has what both ask.
#[test]
fn devices_of_one_host_share_its_link() {
    for network in ["left", "set", "copied"] {
        let cluster = Cluster::of(&["desk", "tower"], &[(network, "desk", "tower")]);
        let devices = ["gpu", "cores"].map(|name| cluster.device("tower", name));
        let tower = serves!(cluster, "tower", |worker| {
            let worker = worker.serving(&devices[0], cluster.experts());
            worker.serving(&devices[1], cluster.experts())
        });

        for (asked, share) in [
            (["gpu", "cores"], 1.0),
            (["cores", "gpu"], 1.0),
            (["cores", "gpu"], 0.5),
        ] {
            let there = asked.map(|name| Host::remote("tower").device(name));
            let pool = ExpertPool::over(OwnDevice).and(&there[0]).and(&there[1]);
            let built = leads!(cluster, pool.placed_by(HelperShare::of(share)));
            let report = says_the_same!(cluster, built);

            // As they were given, whichever was asked first.
            let did = tower.did();
            let names = did.iter().map(|did| (did.name.as_str(), did.service));
            assert!(names.eq([("gpu", "experts"), ("cores", "experts")]));
            let shared = asked.map(|name| format!("tower.{name}"));
            for ServiceDid {
                name,
                report: served,
                ..
            } in &did
            {
                assert!(served["served"].as_u64() > Some(0), "{network}: {served}");
                assert_eq!(served["requests_in_place"], 0);
                let exchanged = &report["exchanges"][format!("tower.{name}")];
                assert_eq!(exchanged["network"], network);
                assert_eq!(&exchanged["served"], served);
                assert_eq!(exchanged["link_shared_by"], json!(shared));
                // Those of one of the two, over a pair.
                let landed = exchanged["landed"].as_u64();
                assert_eq!(landed > Some(0), network == "left", "{exchanged}");
            }
        }
        tower.stop().0.unwrap();
        all_let_go(&cluster.fabric);
    }
}

/// The one that is asked is as if it were alone: its requests are read where they land, and the other's device stays closed.
#[test]
fn a_service_that_alone_is_asked_has_the_link_to_itself() {
    let cluster = pair_of();
    let opened: [Arc<AtomicUsize>; 2] = Default::default();
    let devices = [("gpu", 0), ("cores", 1)].map(|(name, at)| {
        let driver = Counted(Arc::clone(&opened[at]), false);
        let device = cluster.host("tower").device(driver).named(name);
        device.host_memory()
    });
    let tower = serves!(cluster, "tower", |worker| {
        let worker = worker.serving(&devices[0], cluster.experts());
        worker.serving(&devices[1], cluster.experts())
    });
    let opened = || {
        opened
            .each_ref()
            .map(|opened| opened.load(Ordering::Relaxed))
    };
    assert_eq!(opened(), [1, 1], "as it starts, to see that they open");

    let there = Host::remote("tower").device("cores");
    let built = leads!(cluster, all_on(&there));
    let report = says_the_same!(cluster, built);
    let [did] = <[_; 1]>::try_from(tower.did()).unwrap();
    assert_eq!((did.name.as_str(), did.service), ("cores", "experts"));
    assert!(
        did.report["requests_in_place"].as_u64() > Some(0),
        "{did:?}"
    );
    assert_eq!(opened(), [1, 2]);
    let exchanged = &report["exchanges"]["tower.cores"];
    assert_eq!(exchanged["served"], did.report);
    assert!(exchanged.get("link_shared_by").is_none(), "{exchanged}");
    tower.stop().0.unwrap();
}

/// As many as a program finds, beside others, and beside hosts of one device.
#[test]
fn a_worker_may_have_a_list_of_services() {
    let cables = [("set", "desk", "tower"), ("left", "desk", "shelf")];
    let cluster = Cluster::of(&["desk", "tower", "shelf"], &cables);
    let names = ["one", "two", "three"];
    let devices = names.map(|name| cluster.device("tower", name));
    let list = |devices: &[Device<Cpu, InMemory>]| {
        let services = devices.iter();
        let services = services.map(|device| Serves::on(device, cluster.experts()));
        services.collect::<Vec<_>>()
    };
    let tower = serves!(cluster, "tower", |worker| {
        let worker = worker.serving_each(list(&devices[..2]));
        worker
            .serving_each(list(&[]))
            .serving(&devices[2], cluster.experts())
    });
    let shelf = cluster.starts("shelf", cluster.experts());

    let there = names.map(|name| Host::remote("tower").device(name));
    let other = of("shelf");
    let pool = ExpertPool::over(OwnDevice).and(&there[0]).and(&other);
    let pool = pool.and(&there[1]).and(&there[2]);
    let built = leads!(cluster, pool.placed_by(HelperShare::of(1.0)));
    says_the_same!(cluster, built);
    let did = tower.did();
    assert!(did.iter().map(|did| did.name.as_str()).eq(names));
    assert!(shelf.served().answered > 0);
    tower.stop().0.unwrap();
    shelf.stop().0.unwrap();
    all_let_go(&cluster.fabric);

    // One of none passes on what others say. Where the others join is another place, as the workers that stopped may have come there again.
    let cluster = Cluster::of(&["desk", "tower", "shelf"], &cables);
    let tower = serves!(cluster, "tower", |worker| worker.serving_each(list(&[])));
    let shelf = cluster.starts("shelf", cluster.experts());
    let built = leads!(cluster, all_on(&other));
    says_the_same!(cluster, built);
    assert_matches!(tower.next(), SessionEnded::Unasked);
    shelf.served();
    tower.stop().0.unwrap();
    shelf.stop().0.unwrap();
    all_let_go(&cluster.fabric);
}

/// Where a service trips.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Step {
    Beginning,
    Serving,
    Finishing,
    /// Only a panic is a way to trip there.
    Reporting,
}

/// How a service trips: where, whether it panics there rather than fails, and once it is told to.
#[derive(Clone)]
struct Trip(Step, bool, Arc<Mutex<Receiver<()>>>);

/// The same, if it does.
#[derive(Clone, Default)]
struct Trips(Option<Trip>);

impl Trips {
    fn come_to(&self, step: Step) -> BuildResult<()> {
        let Some(Trip(at, panics, told)) = &self.0 else {
            return Ok(());
        };
        if *at != step {
            return Ok(());
        }
        let is_told = told.lock().map(|told| told.recv_timeout(SOON).is_ok());
        assert!(is_told.unwrap_or_default(), "it is never told to");
        assert!(!panics, "no luck");
        Err(rheon::Error::request(io::Error::other("no luck")).into())
    }
}

/// Answers with its name before a request's bytes. Some it doesn't answer: `trip`, at which it may trip, `hold`, which it keeps, and `leave`, after
/// which it stops serving of itself.
#[derive(Default)]
struct Echo<const AT: usize>(Trips);

const NAMES: [&str; 2] = ["one", "two"];

impl<const AT: usize> Service<Backend> for Echo<AT> {
    const NAME: &'static str = NAMES[AT];
    type Ready = Trips;
    type Serving = (Trips, usize);
    type Did = (Trips, usize);

    fn prepare(self) -> BuildResult<Trips> {
        Ok(self.0)
    }

    fn begin(ready: &Trips, _: &ServiceDevice<'_, Backend>) -> BuildResult<Self::Serving> {
        ready.come_to(Step::Beginning)?;
        Ok((ready.clone(), 0))
    }

    fn serve<L: ServingLink<Backend>>(
        ready: &Trips,
        serving: &mut Self::Serving,
        _: &ServiceDevice<'_, Backend>,
        link: &L,
    ) -> BuildResult<()> {
        let mut held = Vec::new();
        while let Some(request) = link.next(Some(soon()))? {
            match request.bytes() {
                b"trip" => ready.come_to(Step::Serving)?,
                b"hold" => held.push(request),
                b"leave" => break,
                bytes => {
                    let reply = [NAMES[AT].as_bytes(), bytes].concat();
                    link.reply(request, &reply)?;
                    serving.1 += 1;
                }
            }
        }
        Ok(())
    }

    fn finish((trips, answered): Self::Serving) -> BuildResult<Self::Did> {
        trips.come_to(Step::Finishing)?;
        Ok((trips, answered))
    }

    fn report((trips, answered): &Self::Did) -> Value {
        trips.come_to(Step::Reporting).unwrap();
        (*answered).into()
    }
}

type Link = <Three as ConnectsOn<Backend>>::Link;
type Asks = Limited<Among<Link>>;

/// What `asks` is answered to `bytes`.
fn said(asks: &Asks, bytes: &[u8]) -> Result<Vec<u8>> {
    let ticket = asks.submit(5, bytes, 32, Some(soon()))?;
    let mut reply = [0; 32];
    let len = asks.wait(ticket, &mut reply, Some(soon()))?;
    Ok(reply[..len].to_vec())
}

/// The desk by hand, which asks for `asked` over the network `name`: what ends that, and what asks each.
fn by_hand_asks(
    cluster: &Cluster,
    name: &str,
    asked: &[(&str, &str)],
) -> (Networks<<Three as Connects>::Control>, Vec<Asks>) {
    let Connected {
        networks,
        mut links,
    } = cluster.connects(name, asked);
    (
        networks,
        links.remove(0).link.shared_by(asked.len()).unwrap(),
    )
}

/// Ends the start of `networks` in order, whose links are `asks`: what the tower says that it did.
fn finishes(networks: Networks<<Three as Connects>::Control>, asks: Vec<Asks>) -> Vec<Value> {
    for asks in &asks {
        asks.stop(Some(soon())).unwrap();
    }
    for asks in asks {
        Requesting::<Backend>::close(asks, Some(soon())).unwrap();
    }
    tell(networks.start(), &Ends).unwrap();
    let start = networks.close(soon()).unwrap();
    let Did { reports } = heard_from(&start, "tower", Some(soon())).unwrap();
    start.finish(soon()).unwrap();
    reports
}

/// Two services of one device, which is opened once, and one of another.
#[test]
fn a_device_may_give_several_services() {
    let cluster = pair_of();
    let opened = Arc::new(AtomicUsize::new(0));
    let driver = Counted(Arc::clone(&opened), false);
    let gpu = cluster.host("tower").device(driver).named("gpu");
    let (gpu, cores) = (gpu.host_memory(), cluster.device("tower", "cores"));
    let tower = serves!(cluster, "tower", |worker| {
        let worker = worker
            .serving(&gpu, Echo::<0>::default())
            .serving(&gpu, Echo::<1>::default());
        worker.serving(&cores, Echo::<0>::default())
    });

    let asked = [("cores", "one"), ("gpu", "two"), ("gpu", "one")];
    let (networks, asks) = by_hand_asks(&cluster, "left", &asked);
    for (asks, reply) in asks.iter().zip([b"one!", b"two!", b"one!"]) {
        assert_eq!(said(asks, b"!").unwrap(), reply);
    }
    assert_eq!(said(&asks[1], b"?").unwrap(), b"two?");
    // The leader hears of them as it asked, and the worker's program as it gave them.
    assert_eq!(finishes(networks, asks), [1, 2, 1].map(Value::from));
    let did = tower.did().into_iter();
    let did: Vec<_> = did.map(|did| (did.name, did.service, did.report)).collect();
    let want = [("gpu", "one", 1), ("gpu", "two", 2), ("cores", "one", 1)];
    let want = want.map(|(name, service, did)| (name.to_owned(), service, did.into()));
    assert_eq!(did, want);
    // Once as the worker started, and once since.
    assert_eq!(opened.load(Ordering::Relaxed), 2);
    tower.stop().0.unwrap();
    all_let_go(&cluster.fabric);
}

/// Wherever it does, with the other's request under way: the session is lost for all, by its name, on every host. After one that failed the next is as
/// if that hadn't been; and a panic is whoever waits for the worker's.
#[test]
fn a_service_that_fails_or_panics_ends_the_session_for_all() {
    let steps = [Step::Beginning, Step::Serving, Step::Finishing];
    let steps = steps.map(|step| [false, true].map(|panics| (step, panics)));
    let trips = [&steps.concat()[..], &[(Step::Reporting, true)]].concat();
    for network in ["left", "set", "copied"] {
        for &(step, panics) in &trips {
            let cluster = Cluster::of(&["desk", "tower"], &[(network, "desk", "tower")]);
            let devices = ["gpu", "cores"].map(|name| cluster.device("tower", name));
            let (tells, told) = mpsc::channel();
            let trips = Trips(Some(Trip(step, panics, Arc::new(Mutex::new(told)))));
            let tower = serves!(cluster, "tower", |worker| {
                let worker = worker.serving(&devices[0], Echo::<0>::default());
                worker.serving(&devices[1], Echo::<1>(trips))
            });

            let asked = [("gpu", "one"), ("cores", "two")];
            let (networks, asks) = by_hand_asks(&cluster, network, &asked);
            let held = asks[0].submit(5, b"hold", 32, Some(soon())).unwrap();
            // It has taken that once it answers the next.
            assert_eq!(said(&asks[0], b"!").unwrap(), b"one!");
            let leads_there: Option<&[u8]> = match step {
                Step::Beginning => None,
                Step::Serving => Some(b"trip"),
                Step::Finishing | Step::Reporting => Some(b"leave"),
            };
            if let Some(request) = leads_there {
                asks[1].submit(5, request, 32, Some(soon())).unwrap();
            }
            tells.send(()).unwrap();

            let told = format!("{network}, {step:?}, {panics}");
            let how = if panics { "it panicked" } else { "no luck" };
            let why = format!("device tower.cores: two: {how}");
            let lost = networks.start().lost_by(soon()).expect("it is lost");
            assert!(lost.to_string().contains(&why), "{told}: {lost}");
            let unanswered = asks[0].wait(held, &mut [0; 32], Some(soon()));
            assert!(unanswered.is_err(), "{told}");
            drop((asks, networks));

            if panics {
                let waits = move || panic::catch_unwind(AssertUnwindSafe(|| tower.handle.wait()));
                let waited = on_thread(waits).recv_timeout(2 * SOON).expect("it ends");
                let panicked = waited.map(drop).unwrap_err();
                assert_eq!(panicked.downcast_ref(), Some(&"no luck"), "{told}");
                continue;
            }
            let lost = tower.lost();
            assert!(lost.contains(&why), "{told}: {lost}");
            let (networks, asks) = by_hand_asks(&cluster, network, &asked[..1]);
            assert_eq!(said(&asks[0], b"!").unwrap(), b"one!");
            assert_eq!(finishes(networks, asks), [Value::from(1)]);
            assert_eq!(tower.did().len(), 1);
            tower.stop().0.unwrap();
            all_let_go(&cluster.fabric);
        }
    }
}

/// How the serving end of a link breaks, though the link isn't lost.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum How {
    /// It fails as it takes the request `break`.
    Fails,
    /// It panics as it takes that.
    Panics,
    /// It fails as it closes, on the network of this name.
    Closes(&'static str),
}

/// A [`CopiedPair`] whose serving end breaks.
#[derive(Clone)]
struct Breaks(CopiedPair, How);

/// The end of its link, and whether that closes.
struct Breaking(<CopiedPair as ConnectsOn<Backend>>::Link, How, bool);

impl NetworkKind for Breaks {
    const NAME: &'static str = CopiedPair::NAME;
    const FORMS: Forms = CopiedPair::FORMS;
    type Interface = <CopiedPair as NetworkKind>::Interface;

    fn paths(wires: &Wires<'_>) -> rheon_cluster::Result<Paths> {
        CopiedPair::paths(wires)
    }
}

impl Connects for Breaks {
    type Control = <CopiedPair as Connects>::Control;

    fn control(&self, member: &Member) -> Self::Control {
        self.0.control(member)
    }

    fn forward(&self, member: &Member, control: &Self::Control) -> Result<()> {
        self.0.forward(member, control)
    }
}

impl ConnectsOn<Backend> for Breaks {
    type Link = Breaking;

    fn connect(
        &self,
        member: &Member,
        control: &Self::Control,
        backend: &Arc<Backend>,
    ) -> Result<Vec<Breaking>> {
        let links = self.0.connect(member, control, backend)?.into_iter();
        let closes = !matches!(self.1, How::Closes(name) if name == member.wiring().name);
        Ok(links.map(|link| Breaking(link, self.1, closes)).collect())
    }
}

impl Answers for Breaking {
    type Request = <<CopiedPair as ConnectsOn<Backend>>::Link as Answers>::Request;

    fn next(&self, until: Option<Instant>) -> Result<Option<Self::Request>> {
        let next = self.0.next(until)?;
        if next.as_ref().is_some_and(|next| next.bytes() == b"break") {
            assert!(self.1 != How::Panics, "out of paper");
            return Err(rheon::Error::contract(io::Error::other("out of paper")));
        }
        Ok(next)
    }

    fn reply(&self, request: Self::Request, reply: &[u8]) -> Result<()> {
        self.0.reply(request, reply)
    }

    fn fail(&self, request: Self::Request, why: &str) -> Result<()> {
        self.0.fail(request, why)
    }

    fn abort(&self, why: &str) {
        Answers::abort(&self.0, why);
    }

    fn lost(&self) -> Option<rheon::Error> {
        Answers::lost(&self.0)
    }
}

impl ServingLink<Backend> for Breaking {
    type Reads = Copied;

    fn in_place(&self) -> u64 {
        0
    }

    fn close(self, until: Option<Instant>) -> Result<()> {
        ServingLink::<Backend>::close(self.0, until)?;
        if self.2 {
            return Ok(());
        }
        Err(rheon::Error::contract(io::Error::other("out of glue")))
    }
}

/// It is nobody's of the services, which wait for requests as it does and have some: every host hears what it was.
#[test]
fn a_link_that_no_more_can_be_taken_from_ends_the_session() {
    for how in [How::Fails, How::Panics] {
        let panics = how == How::Panics;
        let cluster = Cluster::of(&["desk", "tower"], &[("copied", "desk", "tower")]);
        let devices = ["gpu", "cores"].map(|name| cluster.device("tower", name));
        let (hears, ended) = hears();
        let copied = CopiedPair::on(&cluster.fabric, JacclPairCopied::new());
        let handle = Worker::on(cluster.host("tower"))
            .connecting(Breaks(copied, how))
            .serving(&devices[0], Echo::<0>::default())
            .serving(&devices[1], Echo::<1>::default())
            .on_session_ended(hears)
            .start(cluster.join())
            .unwrap();
        let tower = Started { handle, ended };

        let asked = [("gpu", "one"), ("cores", "two")];
        let (networks, asks) = by_hand_asks(&cluster, "copied", &asked);
        assert_eq!(said(&asks[1], b"!").unwrap(), b"two!");
        let held = asks[0].submit(5, b"hold", 32, Some(soon())).unwrap();
        asks[1].submit(5, b"break", 32, Some(soon())).unwrap();
        let lost = networks.start().lost_by(soon()).expect("it is lost");
        let why = if panics {
            "host tower failed: taking requests from a link panicked"
        } else {
            "host tower failed: out of paper"
        };
        assert!(lost.to_string().contains(why), "{lost}");
        asks[0].wait(held, &mut [0; 32], Some(soon())).unwrap_err();
        drop((asks, networks));

        if !panics {
            let lost = tower.lost();
            assert!(lost.contains("out of paper"), "{lost}");
            tower.stop().0.unwrap();
            continue;
        }
        let waits = move || panic::catch_unwind(AssertUnwindSafe(|| tower.handle.wait()));
        let waited = on_thread(waits).recv_timeout(2 * SOON).expect("it ends");
        let panicked = waited.map(drop).unwrap_err();
        assert_eq!(panicked.downcast_ref(), Some(&"out of paper"));
    }
}

/// Opens the CPU twice at the most, or gives something to keep that can't be let go of the second time.
#[derive(Clone)]
struct Once {
    opened: Arc<AtomicUsize>,
    opens_again: bool,
}

/// Finds no GPU.
#[derive(Clone)]
struct NoGpu;

impl Driver for NoGpu {
    const NAME: &'static str = "no-gpu";
}

impl Opens for NoGpu {
    type Backend = Backend;
    type Hold = ();

    fn open(&self, _: Purpose) -> Result<(Arc<Backend>, ())> {
        let chosen = GpuChoice::default().among(Vec::new());
        chosen.map_err(rheon::Error::request)?;
        Ok((Arc::new(Backend::new()), ()))
    }
}

/// What it keeps, which may fail as it ends.
struct Keeps(bool);

impl Hold for Keeps {
    fn finish(self) -> Result<()> {
        if self.0 {
            return Err(rheon::Error::backend(io::Error::other("stuck")));
        }
        Ok(())
    }
}

impl Driver for Once {
    const NAME: &'static str = "once";
}

impl Opens for Once {
    type Backend = Backend;
    type Hold = Keeps;

    fn open(&self, _: Purpose) -> Result<(Arc<Backend>, Keeps)> {
        let again = self.opened.fetch_add(1, Ordering::Relaxed) > 0;
        if again && !self.opens_again {
            return Err(rheon::Error::request(io::Error::other("asleep")));
        }
        Ok((Arc::new(Backend::new()), Keeps(again)))
    }
}

/// The session is lost for the device that doesn't open, and the worker can't go on for the one before it, which did and can't be let go of.
#[test]
fn a_device_that_opened_beside_one_that_did_not_is_let_go_of() {
    let cluster = pair_of();
    let devices = [("gpu", true), ("cores", false)].map(|(name, opens_again)| {
        let opened = Arc::default();
        let driver = Once {
            opened,
            opens_again,
        };
        cluster
            .host("tower")
            .device(driver)
            .named(name)
            .host_memory()
    });
    let tower = serves!(cluster, "tower", |worker| {
        let worker = worker.serving(&devices[0], Echo::<0>::default());
        worker.serving(&devices[1], Echo::<1>::default())
    });

    let start = cluster.gathers();
    let begins = Begins {
        networks: cluster.wired("left"),
        rows: 1,
        asks: asks_the_tower("left", &[("gpu", "one"), ("cores", "two")]),
    };
    tell(&start, &begins).unwrap();
    let why = "device tower.cores: two: asleep";
    let lost = start.lost_by(soon()).expect("it is lost").to_string();
    assert!(lost.contains(why), "{lost}");
    let lost = tower.lost();
    assert!(lost.contains(why), "{lost}");
    let held = ended(&on_thread(move || tower.handle.wait())).unwrap_err();
    assert!(held.to_string().contains("stuck"), "{held}");
}

/// Replies that land keep their places until they are read. Once there is no room for more, requests are copied, and nobody waits.
#[test]
fn replies_that_are_kept_hold_up_nobody() {
    type Lands = <Asks as Requesting<Backend>>::Exchange;
    let cluster = pair_of();
    let devices = ["gpu", "cores"].map(|name| cluster.device("tower", name));
    let tower = serves!(cluster, "tower", |worker| {
        let worker = worker.serving(&devices[0], Echo::<0>::default());
        worker.serving(&devices[1], Echo::<1>::default())
    });
    let (networks, asks) = by_hand_asks(&cluster, "left", &[("gpu", "one"), ("cores", "two")]);

    let lengths = Lengths {
        request: 5,
        reply: 8,
        value: 4,
    };
    let lands = |asks: &Asks| {
        let pack = |into: &mut [u8]| {
            into.copy_from_slice(b"hello");
            Ok(())
        };
        let sent = <Lands as Exchange<Backend, Asks>>::submit(asks, 5, lengths, pack, Some(soon()));
        let (landing, landed) = sent.unwrap()?;
        <Lands as Exchange<Backend, Asks>>::wait(asks, landing, Some(soon()), || (), |error| error)
            .unwrap();
        Some(landed)
    };
    let mut kept = Vec::new();
    for at in [0, 1].into_iter().cycle() {
        match lands(&asks[at]) {
            Some(landed) => kept.push(landed),
            None => break,
        }
        assert!(kept.len() < 1000, "there is always room");
    }
    assert!(!kept.is_empty(), "none landed");

    // As many as before, all kept.
    for _ in 0..2 * kept.len() {
        assert_eq!(said(&asks[0], b"!").unwrap(), b"one!");
        assert_eq!(said(&asks[1], b"!").unwrap(), b"two!");
    }
    drop(kept);
    assert!(lands(&asks[1]).is_some(), "their places come back");
    finishes(networks, asks);
    tower.did();
    tower.stop().0.unwrap();
    all_let_go(&cluster.fabric);
}

/// Its own refusal, once both have said what they could run; and the next leader finds the worker there.
#[test]
fn a_leader_that_gives_up_half_way_leaves_a_worker_as_it_was() {
    let cluster = pair_of();
    let devices = ["gpu", "cores"].map(|name| cluster.device("tower", name));
    let tower = serves!(cluster, "tower", |worker| {
        let few = || cluster.experts().cached_in(slots(2));
        worker
            .serving(&devices[0], few())
            .serving(&devices[1], few())
    });
    let there = ["gpu", "cores"].map(|name| Host::remote("tower").device(name));
    let leads = |share| {
        let pool = ExpertPool::over(OwnDevice).and(&there[0]).and(&there[1]);
        leads!(cluster, pool.placed_by(HelperShare::of(share)))
    };
    let refused = leads(1.0).map(drop).unwrap_err();
    assert_matches!(cause(&refused), ProviderError::CannotRun { .. });
    assert!(tower.lost().contains("host desk failed"));

    says_the_same!(cluster, leads(0.2));
    assert_ne!(tower.did().len(), 0);
    tower.stop().0.unwrap();
    all_let_go(&cluster.fabric);
}

/// While one of its services waits for requests, and the other has one.
#[test]
fn a_worker_of_several_services_is_stopped_at_once() {
    let cluster = pair_of();
    let devices = ["gpu", "cores"].map(|name| cluster.device("tower", name));
    let tower = serves!(cluster, "tower", |worker| {
        let worker = worker.serving(&devices[0], Echo::<0>::default());
        worker.serving(&devices[1], Echo::<1>::default())
    });
    let (networks, asks) = by_hand_asks(&cluster, "left", &[("gpu", "one"), ("cores", "two")]);
    let held = asks[0].submit(5, b"hold", 32, Some(soon())).unwrap();
    assert_eq!(said(&asks[0], b"!").unwrap(), b"one!");

    let began = Instant::now();
    let (stopped, ended) = tower.stop();
    stopped.unwrap();
    assert!(began.elapsed() < SOON);
    assert_matches!(&ended[..], [SessionEnded::Lost(why)] if why.to_string().contains("stopped"));
    asks[0].wait(held, &mut [0; 32], Some(soon())).unwrap_err();
    let lost = networks.start().lost_by(soon()).expect("it is lost");
    assert!(
        lost.to_string()
            .contains("host tower failed: it was stopped"),
        "{lost}"
    );
    drop((asks, networks));
    all_let_go(&cluster.fabric);
}

/// Neither store is too large, and both are. The leader hears whose they are.
#[test]
fn services_are_held_to_their_hosts_memory_together() {
    let large = |cluster: &Cluster| {
        let experts = cluster.experts().cached_in(slots(100_000));
        drop(cluster.host("tower").clone().memory_gib(1));
        experts
    };
    // Of so many slots as say how large one is.
    let cluster = pair_of();
    let gpu = cluster.device("tower", "gpu");
    let one = serves!(cluster, "tower", |worker| worker
        .serving(&gpu, large(&cluster)));
    let there = of("tower");
    let built = leads!(cluster, all_on(&there));
    let alone = built.map(|ready| ready.finish(Ok(())).unwrap());
    assert!(alone.is_ok(), "{:?}", alone.err());
    let room = one.served().room;
    let bytes = room[0] * room[1];
    one.stop().0.unwrap();
    // As many times as that is more than half of what there is.
    let slots_of_each = u32::try_from((1 << 29) / room[1] + 1).unwrap();
    assert!(bytes > 0);

    let cluster = pair_of();
    let devices = ["gpu", "cores"].map(|name| cluster.device("tower", name));
    let store = || cluster.experts().cached_in(slots(slots_of_each));
    drop(cluster.host("tower").clone().memory_gib(1));
    let tower = serves!(cluster, "tower", |worker| {
        let worker = worker.serving(&devices[0], store());
        worker.serving(&devices[1], store())
    });
    let there = ["gpu", "cores"].map(|name| Host::remote("tower").device(name));
    let built = leads!(cluster, all_on(&there[1]));
    built.unwrap().finish(Ok(())).unwrap();
    assert_eq!(tower.did().len(), 1, "one alone fits");

    let pool = ExpertPool::over(OwnDevice).and(&there[0]).and(&there[1]);
    let built = leads!(cluster, pool.placed_by(HelperShare::of(1.0)));
    let refused = built.map(drop).unwrap_err().to_string();
    let lost = tower.lost();
    for (name, said) in [("tower.gpu", &refused), ("tower.cores", &lost)] {
        assert!(said.contains("host tower may use"), "{said}");
        assert!(said.contains(&format!("{name} ")), "{said}");
    }
    tower.stop().0.unwrap();
    all_let_go(&cluster.fabric);
}

/// As the worker starts, and what only a leader could say wrong as the session does.
#[test]
fn services_that_cannot_be_told_apart_or_found_are_refused() {
    let cluster = pair_of();
    let gpu = cluster.device("tower", "gpu");
    let worker = || Worker::on(cluster.host("tower")).connecting(cluster.kinds());
    let twice = worker()
        .serving(&gpu, Echo::<0>::default())
        .serving(&gpu, Echo::<0>::default());
    let refused = twice.start(cluster.join()).map(drop).unwrap_err();
    let expected = WorkerError::Twice {
        device: "tower.gpu".into(),
        service: "one",
    };
    assert_eq!(cause::<WorkerError>(&refused), &expected);

    let elsewhere = cluster.device("desk", "gpu");
    let far = worker()
        .serving(&gpu, Echo::<0>::default())
        .serving(&elsewhere, Echo::<0>::default());
    let refused = far.start(cluster.join()).map(drop).unwrap_err();
    assert_matches!(cause(&refused), WorkerError::Host { device, .. } if device == "desk.gpu");

    let broken = Counted(Arc::default(), true);
    let broken = cluster.host("tower").device(broken).named("broken");
    let broken = worker()
        .serving(&gpu, Echo::<0>::default())
        .serving(&broken.host_memory(), Echo::<0>::default());
    let refused = broken
        .start(cluster.join())
        .map(drop)
        .unwrap_err()
        .to_string();
    assert!(
        refused.starts_with("device tower.broken: one: "),
        "{refused}"
    );

    // A caller can match this as it can for a worker with one service.
    let gone = cluster.host("tower").device(NoGpu).named("gone");
    let gone = worker()
        .serving(&gpu, Echo::<0>::default())
        .serving(&gone.host_memory(), Echo::<0>::default());
    let refused = gone.start(cluster.join()).map(drop);
    assert_matches!(refused, Err(BuildError::Device(DevicesError::NotFound { device, .. })) if device == "gone");

    let tower = serves!(cluster, "tower", |worker| {
        let worker = worker.serving(&gpu, Echo::<0>::default());
        worker.serving(&gpu, Echo::<1>::default())
    });
    for (asked, says) in [
        ([("gpu", "one"), ("npu", "two")], "two on device npu, which"),
        ([("gpu", "one"); 2], "one on device gpu twice"),
    ] {
        let start = cluster.gathers();
        let begins = Begins {
            networks: cluster.wired("left"),
            rows: 1,
            asks: asks_the_tower("left", &asked),
        };
        tell(&start, &begins).unwrap();
        let lost = tower.lost();
        assert!(lost.contains(says), "{lost}");
        assert!(start.lost_by(soon()).is_some());
    }
    tower.stop().0.unwrap();
}

mod ports;
