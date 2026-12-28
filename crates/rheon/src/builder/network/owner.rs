//! The one owner, on a host, of a start and its networks.

use std::{
    fmt,
    sync::{
        Arc, Mutex, MutexGuard, OnceLock, PoisonError,
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc::{self, RecvTimeoutError},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use rheon_cluster::{
    description::Host,
    join::{JoinError, Start, StartHandle},
};
use rheon_core::{Backend, Error, unwind::contain};
use rheon_devices::Works;

use rheon_transport::once_free;

use super::{Closed, Connects, ConnectsOn, Control, Limited, Member, Partner, Wiring};

/// How often a loss is looked for.
const LOOKS: Duration = Duration::from_millis(20);
/// How long a call into a transport that can't be interrupted is waited for once it should have ended.
const PATIENCE: Duration = Duration::from_secs(5);
/// How long a host waits to hear why the start is lost, once one of its networks is.
const HEARS: Duration = Duration::from_secs(1);
/// The least that each network has to let go in, whatever the others took of that.
const LEAST: Duration = Duration::from_millis(500);

/// Why a start ended on this host otherwise than in order.
#[derive(Clone, Debug, thiserror::Error)]
pub enum FirstFailure {
    /// The start was lost: another host failed, or somebody gave up.
    #[error("{0}")]
    Start(#[from] JoinError),
    /// A network of this host's failed.
    #[error("network {network}: {source}")]
    Network {
        /// The network.
        network: String,
        /// Why.
        source: Arc<Error>,
    },
    /// A network took longer than it was given.
    #[error("network {0} wasn't done in time")]
    Late(String),
    /// A network of a kind that this host can't connect.
    #[error("network {network} is of the kind {kind}, which this host doesn't connect")]
    Kind {
        /// The network.
        network: String,
        /// Its kind.
        kind: String,
    },

    /// What a kind does for a network panicked.
    #[error("connecting or closing network {0} panicked")]
    Panicked(String),
    /// A thread couldn't be started.
    #[error("starting a thread: {0}")]
    Thread(String),
}

/// A kind that did otherwise than it was asked to.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum KindError {
    /// It gave more or fewer links than this host has partners.
    #[error("{links} links for {partners} hosts that this one talks to")]
    Links {
        /// The links.
        links: usize,
        /// The partners.
        partners: usize,
    },
    /// This host was to pass on what others say alone, without a device, but talks itself.
    #[error("this host talks over it, which needs a device")]
    Talks,
    /// Looking whether a network is lost panicked.
    #[error("looking whether it is lost panicked")]
    Panicked,
}

/// A start that ended otherwise than in order: why, which is the first that this host saw or heard of, and what is left of it.
#[derive(Debug)]
pub struct StartError {
    /// Why.
    pub why: FirstFailure,
    /// The networks that couldn't be let go of, by name. A thread may still be at work in each, on this host's devices, for as long as the
    /// process lives. So a host with any can't go on to another start.
    pub held: Vec<String>,
}

impl StartError {
    /// Of a start that was lost while no network was held.
    pub fn of(why: impl Into<FirstFailure>) -> Self {
        Self {
            why: why.into(),
            held: Vec::new(),
        }
    }
}

impl fmt::Display for StartError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.why)?;
        if !self.held.is_empty() {
            write!(f, "; can't let go of {}", self.held.join(", "))?;
        }
        Ok(())
    }
}

impl std::error::Error for StartError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.why)
    }
}

/// A start's networks before they are connected, and what connects them.
pub struct Connecting<K: Connects> {
    start: Start,
    kinds: K,
    work: Arc<NetworkWork>,
}

/// What threads do on a host's networks, for the host's [`Devices`](rheon_devices::Devices::ends): none of the devices ends before the last of
/// these threads has, also one that was left behind.
#[derive(Debug, Default)]
pub struct NetworkWork(());

impl Works for NetworkWork {
    /// Whoever is at it has it.
    fn is_idle(&self) -> bool {
        true
    }

    fn end(self) -> rheon_core::Result<()> {
        Ok(())
    }
}

/// The networks of a start, connected, and this host's links over them.
pub struct Connected<L, C: Control> {
    /// The networks' owner.
    pub networks: Networks<C>,
    /// The links, network by network, in the order of each one's talks.
    pub links: Vec<Linked<L>>,
}

/// A link of this host.
#[derive(Clone, Debug)]
pub struct Linked<L> {
    /// The network that it goes over.
    pub network: String,
    /// The host that it leads to.
    pub host: String,
    /// Whether this host asks that one, rather than serves it.
    pub asks: bool,
    /// The link, held to the largest message that the network carries.
    pub link: Limited<L>,
}

/// A start on this host, and the networks that were connected for it.
///
/// Whichever is lost loses the other: once the start is, every network is aborted, and a network that fails loses the start, on every host,
/// with its name and why. It ends [in order](Self::finish), once this host's links have been closed; otherwise, also if it is dropped, all
/// of it is aborted.
pub struct Networks<C: Control> {
    owned: Arc<Owned<C>>,
    /// Watches for a loss until the end.
    watcher: Option<JoinHandle<()>>,
}

struct Owned<C> {
    start: Start,
    /// Bytes of this host's memory that the networks keep, once all are connected.
    keeps: OnceLock<u64>,
    work: Arc<NetworkWork>,
    /// What the start was lost for, if that was this host's own failure, which it knows more of than it told.
    first: Mutex<Option<FirstFailure>>,
    /// The first network that failed, while it is waited for what else the start may have been lost for. Nothing comes too late before it.
    failing: OnceLock<FirstFailure>,
    networks: Mutex<Vec<Kept<C>>>,
    /// Nothing is left to watch for.
    over: AtomicBool,
}

/// A network, from before it is connected.
#[derive(Clone)]
struct Kept<C> {
    name: String,
    control: C,
    /// Whether its loss is watched for: once it is connected, until it closes. Connecting and closing it say themselves how they went.
    watched: bool,
    /// How many threads are at work on it.
    at_work: Arc<AtomicUsize>,
}

/// A thread's work on a network, until it is dropped.
struct AtWork(
    Arc<AtomicUsize>,
    #[expect(dead_code, reason = "held")] Arc<NetworkWork>,
);

impl AtWork {
    fn on<C>(network: &Kept<C>, work: &Arc<NetworkWork>) -> Self {
        network.at_work.fetch_add(1, Ordering::AcqRel);
        Self(Arc::clone(&network.at_work), Arc::clone(work))
    }
}

impl Drop for AtWork {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

impl<C: Control> Kept<C> {
    /// Ends it for `why`. What its kind does then doesn't keep the others from being ended.
    fn abort(&self, why: &str) {
        contain(|| self.control.abort(why));
    }

    /// Why it is lost, if it is.
    fn lost(&self) -> Option<Error> {
        let panicked = || Some(Error::contract(KindError::Panicked));
        contain(|| self.control.lost()).unwrap_or_else(panicked)
    }
}

impl<K: Connects> Connecting<K> {
    /// The networks of `start`, to be connected by `kinds`, which are those that this host's description says it can connect.
    pub fn of(start: Start, kinds: K) -> Self {
        Self {
            start,
            kinds,
            work: Arc::default(),
        }
    }

    /// Has each of its threads hold `work`, which the host's devices end after.
    #[must_use]
    pub fn as_work(self, work: Arc<NetworkWork>) -> Self {
        Self { work, ..self }
    }

    /// What ends the start from another thread, while they are connected and after.
    pub fn handle(&self) -> StartHandle {
        self.start.handle()
    }

    /// Connects each of `wirings` that `own`, this host, is in, one after another by `until`, with links for the device of `backend`. Every
    /// host is given them in one order. If one fails, all are let go of, and the start is lost.
    pub fn connect<B: Backend>(
        self,
        own: &Host,
        wirings: impl IntoIterator<Item = Wiring>,
        backend: &Arc<B>,
        until: Instant,
    ) -> Result<Connected<K::Link, K::Control>, StartError>
    where
        K: ConnectsOn<B>,
    {
        let backend = Arc::clone(backend);
        self.each(own, wirings, until, move |kinds, member, control| {
            links_for(kinds, member, control, &backend)
        })
    }

    /// As [`connect`](Self::connect), for a host that talks over none of them, but passes on what others say. It needs no device.
    pub fn forward(
        self,
        own: &Host,
        wirings: impl IntoIterator<Item = Wiring>,
        until: Instant,
    ) -> Result<Networks<K::Control>, StartError> {
        let connected = self.each(own, wirings, until, forwards)?;
        Ok(connected.networks)
    }

    /// Has `over` connect the networks one at a time, by `until`, so that each may have links for another device: the networks, and what it gives.
    /// Every host connects them in one order.
    pub fn stepwise<T>(
        self,
        own: &Host,
        until: Instant,
        over: impl FnOnce(Stepwise<'_, K>) -> T,
    ) -> Result<(Networks<K::Control>, T), StartError> {
        let networks = Networks::watching(self.start, self.work)?;
        let given = over(Stepwise {
            networks: &networks,
            kinds: self.kinds,
            own: Arc::new(own.clone()),
            until,
        });
        Ok((networks, given))
    }

    /// Connects each network with `connect`, on a thread of its own.
    fn each<L: Send + 'static>(
        self,
        own: &Host,
        wirings: impl IntoIterator<Item = Wiring>,
        until: Instant,
        connect: impl Fn(&K, &Member, &K::Control) -> rheon_core::Result<Vec<L>> + Send + Sync + 'static,
    ) -> Result<Connected<L, K::Control>, StartError> {
        let connect = Arc::new(connect);
        let mut links = Vec::new();
        let (networks, connected) = self.stepwise(own, until, |steps| {
            for wiring in wirings {
                let connect = Arc::clone(&connect);
                links.extend(steps.step(wiring, move |kinds, member, control| {
                    connect(kinds, member, control)
                })?);
            }
            steps.connected()
        })?;
        match connected {
            Ok(_) => Ok(Connected { networks, links }),
            Err(why) => Err(networks.give_up(why, links)),
        }
    }
}

/// Connects the networks of a start one after another. It borrows them, so they can't be closed before it is gone.
///
/// If a step fails, the start is lost and every network is aborted, but no network is closed, as that would wait for the links of earlier steps. Drop
/// those links first, then [fail](Networks::fail) the networks.
pub struct Stepwise<'a, K: Connects> {
    networks: &'a Networks<K::Control>,
    kinds: K,
    own: Arc<Host>,
    until: Instant,
}

impl<'a, K: Connects> Stepwise<'a, K> {
    /// The networks so far.
    pub const fn networks(&self) -> &'a Networks<K::Control> {
        self.networks
    }

    /// Connects `wiring`, if this host is in it, with links for the device of `backend`.
    pub fn connect<B: Backend>(
        &self,
        wiring: Wiring,
        backend: &Arc<B>,
    ) -> Result<Vec<Linked<K::Link>>, FirstFailure>
    where
        K: ConnectsOn<B>,
    {
        let backend = Arc::clone(backend);
        self.step(wiring, move |kinds, member, control| {
            links_for(kinds, member, control, &backend)
        })
    }

    /// Connects `wiring`, if this host is in it, over which the host only passes on what others say.
    pub fn forward(&self, wiring: Wiring) -> Result<(), FirstFailure> {
        self.step(wiring, forwards).map(drop)
    }

    /// Ends the steps once every network is connected: the bytes of this host's memory that they keep. Fails if the start was lost meanwhile.
    pub fn connected(self) -> Result<u64, FirstFailure> {
        let owned = &self.networks.owned;
        let keeps = owned.ask_keeps().map_err(|why| self.failed(why))?;
        if let Some(why) = owned.lost() {
            return Err(self.failed(why));
        }
        // Every host that was to meet this one has.
        owned.start.meets().close();
        Ok(keeps)
    }

    /// Loses the start for `why`, unless it was lost before, and aborts every network: what it was lost for.
    fn failed(&self, why: FirstFailure) -> FirstFailure {
        let owned = &self.networks.owned;
        let why = owned.lose(why);
        owned.abort(&why.to_string());
        why
    }

    /// Connects `wiring` with `connect`, on a thread of its own: this host's links over it.
    fn step<L: Send + 'static>(
        &self,
        wiring: Wiring,
        connect: impl FnOnce(&K, &Member, &K::Control) -> rheon_core::Result<Vec<L>> + Send + 'static,
    ) -> Result<Vec<Linked<L>>, FirstFailure> {
        let Some(place) = wiring.hosts.iter().position(|host| *host == self.own.name) else {
            return Ok(Vec::new());
        };
        let name = wiring.name.clone();
        if K::known(&wiring.kind).is_none() {
            let (network, kind) = (name, wiring.kind);
            return Err(self.failed(FirstFailure::Kind { network, kind }));
        }

        let owned = &self.networks.owned;
        let member = Member {
            wiring: Arc::new(wiring),
            own: Arc::clone(&self.own),
            place,
            meets: owned.start.meets(),
            until: self.until,
        };
        // Nothing is begun that couldn't be done in time, or that nobody wants any more; the control may take a while itself.
        let unwanted = || owned.unwanted(&name, self.until);
        if let Some(why) = unwanted() {
            return Err(self.failed(why));
        }
        let control = contain(|| self.kinds.control(&member));
        let control = match (control, unwanted()) {
            (Some(control), None) => control,
            (_, Some(why)) => return Err(self.failed(why)),
            (None, None) => return Err(self.failed(FirstFailure::Panicked(name))),
        };

        let network = owned.keep(name.clone(), control);
        let connected = owned.bounded(&network, self.until, {
            let (kinds, member) = (self.kinds.clone(), member.clone());
            let (network, owned) = (network.clone(), Arc::downgrade(owned));
            move || {
                let connected = connect(&kinds, &member, &network.control);
                connected.map_err(|source| {
                    // Told before anything else of it goes, so that this is what others hear of first.
                    if let Some(owned) = owned.upgrade() {
                        owned.lose(network.failed(source));
                    }
                })
            }
        });
        owned.watch_for(&name);

        let connected = match (connected, owned.lost()) {
            (Some(Ok(connected)), None) => connected,
            (connected, lost) => {
                drop(connected);
                return Err(self.failed(lost.unwrap_or(FirstFailure::Panicked(name))));
            }
        };
        let to = member.partners().into_iter().zip(connected);
        let largest = member.wiring.largest;
        let links = to.map(|(Partner { place, asked }, link)| Linked {
            network: name.clone(),
            host: member.wiring.hosts[place].clone(),
            asks: asked,
            link: Limited::new(link, &name, largest),
        });
        Ok(links.collect())
    }
}

/// Connects `member` by `kinds`, with a link for the device of `backend` to each host that it talks to: none if it only passes on what others say.
fn links_for<K: ConnectsOn<B>, B: Backend>(
    kinds: &K,
    member: &Member,
    control: &K::Control,
    backend: &Arc<B>,
) -> rheon_core::Result<Vec<K::Link>> {
    let partners = member.partners().len();
    if partners == 0 {
        kinds.forward(member, control)?;
        return Ok(Vec::new());
    }
    let connected = kinds.connect(member, control, backend)?;
    let links = connected.len();
    if links != partners {
        return Err(Error::contract(KindError::Links { links, partners }));
    }
    Ok(connected)
}

/// Connects `member` by `kinds`, which only passes on what others say, and needs no device for that.
fn forwards<K: Connects>(
    kinds: &K,
    member: &Member,
    control: &K::Control,
) -> rheon_core::Result<Vec<Never>> {
    if !member.partners().is_empty() {
        return Err(Error::request(KindError::Talks));
    }
    kinds.forward(member, control)?;
    Ok(Vec::new())
}

/// What there is none of.
enum Never {}

impl<C: Control> Networks<C> {
    /// None yet, for `start`, which is watched from now on.
    fn watching(start: Start, work: Arc<NetworkWork>) -> Result<Self, StartError> {
        let owned = Arc::new(Owned {
            start,
            keeps: OnceLock::new(),
            work,
            first: Mutex::default(),
            failing: OnceLock::new(),
            networks: Mutex::default(),
            over: AtomicBool::new(false),
        });
        let watching = thread::Builder::new().name("rheon-networks".into());
        let started = watching.spawn({
            let owned = Arc::clone(&owned);
            move || owned.watch()
        });
        match started {
            Ok(watcher) => Ok(Self {
                owned,
                watcher: Some(watcher),
            }),
            Err(error) => {
                let why = owned.lose(FirstFailure::Thread(error.to_string()));
                let held = Vec::new();
                Err(StartError { why, held })
            }
        }
    }

    /// The start, by which its hosts tell each other things.
    pub fn start(&self) -> &Start {
        &self.owned.start
    }

    /// What ends the start from another thread.
    pub fn handle(&self) -> StartHandle {
        self.owned.start.handle()
    }

    /// Bytes of this host's memory that they keep, as their kinds said once all were connected.
    pub fn keeps(&self) -> u64 {
        self.owned.keeps.get().copied().unwrap_or_default()
    }

    /// [Loses](Self::lose) the start for `why`, and aborts every network, so that nobody waits for one. They are still to be let go of.
    pub fn abort(&self, why: &str) -> bool {
        let is_own = self.lose(why, false);
        self.owned.abort(why);
        is_own
    }

    /// Loses the start for `why`, on every host, unless it was lost before, and says whether this is what it was lost for. Asked before this host
    /// lets go of anything, it is what the others hear first. If what failed is a link that is lost, `of_link`, the start's own loss is waited
    /// for a moment: that is what the link was lost for.
    pub fn lose(&self, why: &str, of_link: bool) -> bool {
        // Longer than whoever watches the link's network waits, which knows its name.
        let heard = of_link.then(|| Instant::now() + 2 * HEARS);
        if heard.is_some_and(|until| self.start().lost_by(until).is_some()) {
            return false;
        }
        self.start().abort(why)
    }

    /// What the start was lost for, if it is: the first that this host saw or heard of.
    pub fn lost(&self) -> Option<FirstFailure> {
        self.owned.lost()
    }

    /// Loses the start for `why`, on every host, unless it was lost before, and lets go of every network, whose links have to have been closed
    /// or dropped: what it was lost for, and what couldn't be let go of.
    pub fn fail(self, why: &str) -> StartError {
        let host = self.start().own();
        let why = why.to_owned();
        self.give_up(JoinError::Failed { host, why }.into(), Vec::<Never>::new())
    }

    /// Ends the start in order, by `until`: [closes](Self::close) its networks, then says that this host is done.
    pub fn finish(self, until: Instant) -> Result<(), StartError> {
        let start = self.close(until)?;
        start.finish(until).map_err(StartError::of)
    }

    /// Closes the start's networks by `until`, one after another, in the order in which they were connected, and gives the start back, which
    /// is still to be [finished](Start::finish). This host's links have to have been closed before, or are about to be: a network waits for
    /// its own. If the start is lost before that, or something fails, all of it is aborted.
    pub fn close(mut self, until: Instant) -> Result<Start, StartError> {
        let networks = self.owned.lock().clone();
        for network in networks {
            self.owned.leave(&network.name);
            let control = network.control.clone();
            match (self.owned).bounded(&network, until, move || control.close(until)) {
                Some(Closed::Failed(source)) => drop(self.owned.lose(network.failed(source))),
                // Asked again once it is aborted, which may make it let go.
                Some(Closed::Held) => {
                    self.owned.lose(FirstFailure::Late(network.name));
                }
                Some(Closed::InOrder) | None => {}
            }
            if let Some(why) = self.owned.lost() {
                return Err(self.give_up(why, Vec::<Never>::new()));
            }
        }

        self.unwatched();
        let owned = Arc::clone(&self.owned);
        drop(self);
        // Nothing else has it for longer than a moment: every thread of this has ended, but for one that is about to.
        let owned = once_free(owned, None).unwrap_or_else(|_| unreachable!("waited for"));
        let Owned { start, .. } = owned;
        Ok(start)
    }

    /// Loses the start for `why`, on every host, and lets go of this host's part: `links`, then every network.
    fn give_up<L>(mut self, why: FirstFailure, links: Vec<L>) -> StartError {
        let why = self.owned.lose(why);
        self.owned.abort(&why.to_string());
        drop(links);

        let until = Instant::now() + PATIENCE;
        let networks = self.owned.lock().clone();
        let let_go = |network: &Kept<C>| {
            // A thread that is still at work was waited for already.
            if !network.is_left_alone(Instant::now() + LOOKS) {
                return false;
            }
            let until = until.max(Instant::now() + LEAST);
            let control = network.control.clone();
            let closed = (self.owned).bounded(network, until, move || control.close(until));
            matches!(closed, Some(Closed::InOrder | Closed::Failed(_)))
                && network.is_left_alone(until)
        };
        let held = networks.iter().filter(|network| !let_go(network));
        let held = held.map(|network| network.name.clone()).collect();
        self.unwatched();
        StartError { why, held }
    }

    /// Ends the watching.
    fn unwatched(&mut self) {
        self.owned.over.store(true, Ordering::Release);
        if let Some(watcher) = self.watcher.take() {
            drop(watcher.join());
        }
    }
}

impl<C: Control> Drop for Networks<C> {
    fn drop(&mut self) {
        // It ended already if nobody watches.
        if self.watcher.is_some() {
            let why = "its networks were dropped before the start ended";
            self.start().abort(why);
            self.owned.abort(why);
            self.unwatched();
        }
    }
}

impl<C: Control> Owned<C> {
    /// Asks each network's kind what it keeps, and gives that of all. Fails if one panics.
    fn ask_keeps(&self) -> Result<u64, FirstFailure> {
        let networks = self.lock().clone();
        let mut all = 0_u64;
        for network in networks {
            let keeps = contain(|| network.control.keeps());
            all = all.saturating_add(keeps.ok_or(FirstFailure::Panicked(network.name))?);
        }
        Ok(*self.keeps.get_or_init(|| all))
    }

    fn lock(&self) -> MutexGuard<'_, Vec<Kept<C>>> {
        self.networks.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Keeps the network `name`, which `control` ends: it is aborted with the others from now on.
    fn keep(&self, name: String, control: C) -> Kept<C> {
        let network = Kept {
            name,
            control,
            watched: false,
            at_work: Arc::default(),
        };
        self.lock().push(network.clone());
        // Whoever aborted the others before didn't see it.
        if let Some(lost) = self.start.lost() {
            network.abort(&lost.to_string());
        }
        network
    }

    /// Watches for the loss of the network `name`, which is connected.
    fn watch_for(&self, name: &str) {
        self.set_watched(name, true);
    }

    /// Leaves it to the network `name`, which is to close, to say whether it is lost.
    fn leave(&self, name: &str) {
        self.set_watched(name, false);
    }

    fn set_watched(&self, name: &str, watched: bool) {
        let mut networks = self.lock();
        for network in networks.iter_mut().filter(|network| network.name == name) {
            network.watched = watched;
        }
    }

    fn abort(&self, why: &str) {
        let networks = self.lock().clone();
        for network in networks {
            network.abort(why);
        }
    }

    /// Loses the start for `why`, on every host, unless it was lost before, and gives what it was lost for.
    fn lose(&self, why: FirstFailure) -> FirstFailure {
        let failing = self
            .failing
            .get()
            .filter(|_| matches!(why, FirstFailure::Late(_)));
        let why = failing.cloned().unwrap_or(why);
        // Held until it is kept, so that whoever sees that the start is lost sees this too.
        let mut first = self.first();
        if self.start.abort(&why.to_string()) {
            *first = Some(why.clone());
            return why;
        }
        drop(first);
        self.lost().unwrap_or(why)
    }

    /// Why the network `name` isn't to be connected any more, if so: the start is lost, or it is `until`, which loses it.
    fn unwanted(&self, name: &str, until: Instant) -> Option<FirstFailure> {
        if Instant::now() >= until {
            return Some(self.lose(FirstFailure::Late(name.to_owned())));
        }
        self.lost()
    }

    /// What the start was lost for, if it is.
    fn lost(&self) -> Option<FirstFailure> {
        let lost = self.start.lost()?;
        Some((self.first().clone()).unwrap_or_else(|| lost.into()))
    }

    fn first(&self) -> MutexGuard<'_, Option<FirstFailure>> {
        self.first.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Until there is nothing left to watch for: aborts the networks once the start is lost, and loses the start once one of them is.
    fn watch(&self) {
        while !self.over.load(Ordering::Acquire) {
            if let Some(lost) = self.start.lost_by(Instant::now() + LOOKS) {
                return self.abort(&lost.to_string());
            }
            let networks = self.lock().clone();
            for network in networks.iter().filter(|network| network.watched) {
                let Some(source) = network.lost() else {
                    continue;
                };
                // Another host that ended it has said why the start is lost, or is about to.
                let failed = self.failing.get_or_init(|| network.failed(source));
                if self.start.lost_by(Instant::now() + HEARS).is_none() {
                    self.lose(failed.clone());
                }
            }
        }
    }

    /// What `work` gives, which is done on a thread of its own for `network`: none if it panicked, or if it didn't end though the start
    /// was lost. The start is lost if it hasn't ended by `until`. Work that goes on after that is left behind, and what it still gives is
    /// dropped there.
    fn bounded<T: Send + 'static>(
        &self,
        network: &Kept<C>,
        until: Instant,
        work: impl FnOnce() -> T + Send + 'static,
    ) -> Option<T> {
        let (sends, answer) = mpsc::sync_channel(1);
        let at_work = AtWork::on(network, &self.work);
        let worker = thread::Builder::new().name("rheon-network".into());
        let started = worker.spawn(move || {
            drop(sends.send(contain(work)));
            drop(at_work);
        });
        if let Err(error) = started {
            self.lose(FirstFailure::Thread(error.to_string()));
            return None;
        }

        let mut patience = None;
        loop {
            let left = until.saturating_duration_since(Instant::now());
            let looks = if patience.is_some() {
                LOOKS
            } else {
                left.min(LOOKS)
            };
            let answered = answer.recv_timeout(looks);

            let now = Instant::now();
            if patience.is_none() && now >= until {
                self.lose(FirstFailure::Late(network.name.clone()));
                network.abort("it took too long");
            }
            match answered {
                Ok(Some(answer)) => return Some(answer),
                Ok(None) | Err(RecvTimeoutError::Disconnected) => {
                    self.lose(FirstFailure::Panicked(network.name.clone()));
                    return None;
                }
                Err(RecvTimeoutError::Timeout) => {}
            }

            if patience.is_none() && (now >= until || self.start.lost().is_some()) {
                patience = Some(now + PATIENCE);
            }
            if patience.is_some_and(|patience| now >= patience) {
                return None;
            }
        }
    }
}

impl<C> Kept<C> {
    /// That it failed, for `source`.
    fn failed(&self, source: Error) -> FirstFailure {
        FirstFailure::Network {
            network: self.name.clone(),
            source: Arc::new(source),
        }
    }

    /// Whether no thread is at work on it any more, by `until`.
    fn is_left_alone(&self, until: Instant) -> bool {
        while self.at_work.load(Ordering::Acquire) > 0 {
            if Instant::now() >= until {
                return false;
            }
            thread::sleep(Duration::from_millis(1));
        }
        true
    }
}
