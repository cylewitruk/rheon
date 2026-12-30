//! Several services of one host, on devices of whatever kinds. Those that a session asks each serve on a thread of their own. Those that are asked over
//! one network share its link; one that is asked alone over a network has the link to itself.

use std::{
    cell::Cell,
    collections::BTreeMap,
    iter::{self, Enumerate},
    ops::ControlFlow,
    panic, slice,
    sync::{Arc, OnceLock},
    thread::{self, Scope, ScopedJoinHandle},
    vec,
};

use rheon_cluster::{DeviceId, DeviceRef, Host, Local, join::Start};
use rheon_core::Error;
use rheon_devices::{Devices, Hold as _, Opens, Purpose};
use rheon_transport::Serves as Answers;
use serde_json::Value;

use super::{
    Beside, Fault, Held, Idle, Serves, Service, ServiceDevice, ServiceError, Tells, WorkerError,
    check_own,
    joining::{Begun, Loss},
    serve,
    sessions::{Ended, Sessions, Works, let_go, passed},
};
use crate::{
    builder::{
        BuildError, BuildResult,
        joined::told::{self, Asked, Says},
        link::ServingLink,
        network::{
            Connects, ConnectsOn, Control, KindError, Linked, Mine, NetworkWork, Shares,
            StartError, Stepwise, Wiring,
        },
        provider,
    },
    ranks::SHUTDOWN,
};

/// What one of a worker's services did in a session.
#[derive(Clone, Debug, PartialEq)]
pub struct ServiceDid {
    /// What its host calls the device that it is on.
    pub name: String,
    /// The service's [name](Service::NAME).
    pub service: &'static str,
    /// What it did, as it [reports](Service::report) that.
    pub report: Value,
}

/// A service, by where it is and its name.
pub struct Listed {
    pub device: DeviceId,
    pub service: &'static str,
    /// What its device is opened for.
    purpose: Purpose,
}

impl Listed {
    /// The service `S` on `device`.
    pub fn of<D: Opens, S: Service<D::Backend>>(device: &DeviceRef<D>) -> Self {
        Self {
            device: device.id().clone(),
            service: S::NAME,
            purpose: S::PURPOSE,
        }
    }

    /// It, as its host says it to whoever leads.
    fn said(&self) -> told::Serves {
        told::Serves {
            device: self.device.name(),
            service: self.service.to_owned(),
        }
    }

    /// `error`, which it failed with, by its name; that a link was lost is nobody's own, and a device's error has the device's name already.
    fn named(&self, error: BuildError) -> BuildError {
        if error.is_lost() || matches!(error, BuildError::Device(_)) {
            return error;
        }
        Error::request(ServiceError {
            device: self.device.to_string(),
            service: self.service,
            source: error,
        })
        .into()
    }

    /// What it did, as it reports that.
    fn did(&self, report: Value) -> ServiceDid {
        ServiceDid {
            name: self.device.name(),
            service: self.service,
            report,
        }
    }

    /// What it is called where it fails.
    fn called(&self) -> String {
        ServiceError::called(&self.device, self.service)
    }

    /// That it panicked.
    pub fn panicked(&self) -> String {
        format!("{}: it panicked", self.called())
    }
}

/// The services `listed`, as their host says them to whoever leads.
pub fn says(listed: &[Listed]) -> Says {
    Says {
        services: listed.iter().map(Listed::said).collect(),
    }
}

/// The places among `listed` of the services that are `asked`, in this order. Fails for one that isn't there, and for one that is asked twice.
pub fn places(listed: &[Listed], asked: &[Asked]) -> rheon_core::Result<Vec<usize>> {
    for (at, own) in asked.iter().enumerate() {
        // Over whichever networks.
        let is_same =
            |other: &Asked| (&other.device, &other.service) == (&own.device, &own.service);
        if asked[..at].iter().any(is_same) {
            return Err(Error::request(WorkerError::Again {
                device: own.device.clone(),
                service: own.service.clone(),
            }));
        }
    }

    let place = |asked: &Asked| {
        let mut services = listed.iter();
        let place = services
            .position(|own| own.device.name() == asked.device && own.service == asked.service);
        place.ok_or_else(|| {
            Error::request(WorkerError::Unknown {
                device: asked.device.clone(),
                service: asked.service.clone(),
            })
        })
    };
    asked.iter().map(place).collect()
}

/// For each of `listed`, what its device is opened for, if it `is_asked` by its place: for experts, if one of those asked there needs that.
fn purposes(listed: &[Listed], is_asked: impl Fn(usize) -> bool) -> Vec<Option<Purpose>> {
    let asked = |(place, own)| is_asked(place).then_some(own);
    let asked: Vec<Option<&Listed>> = listed.iter().enumerate().map(asked).collect();

    let runs_experts = |device: &DeviceId| {
        let mut there = asked.iter().flatten().filter(|own| own.device == *device);
        there.any(|own| own.purpose == Purpose::Experts)
    };
    let purpose = |own: &Listed| {
        if runs_experts(&own.device) {
            Purpose::Experts
        } else {
            own.purpose
        }
    };
    asked.iter().map(|own| own.map(purpose)).collect()
}

/// Services that a worker was given: one ([`Serves`]), a list of one type, or [both](Beside).
#[diagnostic::on_unimplemented(
    message = "`{Self}` isn't what a worker serves",
    label = "one of what this worker was given isn't a service on its device",
    note = "each `Serves<D, S>` needs `S: Service<D::Backend>`, as `ServedExperts` is for a model with routed experts on a backend that runs them"
)]
pub trait Services {
    /// They, once each has read what it needs to know of itself.
    type Ready;

    /// Adds each to `listed`, in order.
    fn list(&self, listed: &mut Vec<Listed>);

    /// Opens the device of each, for its purpose of `purposes`, among `devices`.
    fn open(&self, purposes: &mut Purposes<'_>, devices: &mut Devices) -> BuildResult<()>;

    /// [Prepares](Service::prepare) each.
    fn prepare(self) -> BuildResult<Self::Ready>;
}

/// What the device of each service is opened for, in their order: none for one that isn't asked.
type Purposes<'a> = slice::Iter<'a, Option<Purpose>>;

/// Opens `device`, of the next service, `S`, among `devices`, if that is asked.
fn open_next<D: Opens, S: Service<D::Backend>>(
    device: &DeviceRef<D>,
    purposes: &mut Purposes<'_>,
    devices: &mut Devices,
) -> BuildResult<()> {
    if let Some(&Some(purpose)) = purposes.next() {
        let opened = devices.open(device, purpose);
        opened.map_err(|error| Listed::of::<D, S>(device).named(error.into()))?;
        // A read that a store issued may still be there when its service has gone.
        devices.outlast(device.id());
    }
    Ok(())
}

impl Services for Idle {
    type Ready = Self;

    fn list(&self, _: &mut Vec<Listed>) {}

    fn open(&self, _: &mut Purposes<'_>, _: &mut Devices) -> BuildResult<()> {
        Ok(())
    }

    fn prepare(self) -> BuildResult<Self> {
        Ok(self)
    }
}

impl<D: Opens, S: Service<D::Backend>> Services for Serves<D, S> {
    type Ready = Works<D, S>;

    fn list(&self, listed: &mut Vec<Listed>) {
        listed.push(Listed::of::<D, S>(&self.device));
    }

    fn open(&self, purposes: &mut Purposes<'_>, devices: &mut Devices) -> BuildResult<()> {
        open_next::<D, S>(&self.device, purposes, devices)
    }

    fn prepare(self) -> BuildResult<Works<D, S>> {
        Ok(Works {
            ready: self.service.prepare()?,
            device: self.device,
        })
    }
}

impl<S: Services> Services for Vec<S> {
    type Ready = Vec<S::Ready>;

    fn list(&self, listed: &mut Vec<Listed>) {
        for service in self {
            service.list(listed);
        }
    }

    fn open(&self, purposes: &mut Purposes<'_>, devices: &mut Devices) -> BuildResult<()> {
        let mut services = self.iter();
        services.try_for_each(|service| service.open(purposes, devices))
    }

    fn prepare(self) -> BuildResult<Vec<S::Ready>> {
        self.into_iter().map(S::prepare).collect()
    }
}

impl<A: Services, C: Services> Services for Beside<A, C> {
    type Ready = Beside<A::Ready, C::Ready>;

    fn list(&self, listed: &mut Vec<Listed>) {
        self.0.list(listed);
        self.1.list(listed);
    }

    fn open(&self, purposes: &mut Purposes<'_>, devices: &mut Devices) -> BuildResult<()> {
        self.0.open(purposes, devices)?;
        self.1.open(purposes, devices)
    }

    fn prepare(self) -> BuildResult<Self::Ready> {
        Ok(Beside(self.0.prepare()?, self.1.prepare()?))
    }
}

/// [`Services`] that are ready, each of which can answer over a network of the kinds `K`, also beside the others.
#[diagnostic::on_unimplemented(
    message = "`{Self}` can't serve beside others over networks of the kinds `{K}`",
    label = "one of this worker's services can't",
    note = "each needs links of these kinds on its device's backend (`ConnectsOn`), as any may be the only one that is asked, and several share a link between threads: the link and `Service::Ready` have to be `Sync`"
)]
pub trait ServeOver<K: Connects> {
    /// Opens the device of each, for its purpose of `purposes`, among `devices`.
    fn open(&self, purposes: &mut Purposes<'_>, devices: &mut Devices) -> BuildResult<()>;

    /// What `then` does with the one at `place`, counted down to it; `then` back if there are fewer.
    fn with<'scope, T: WithService<'scope, K>>(
        &'scope self,
        place: &mut usize,
        then: T,
    ) -> Found<T::Output, T>;

    /// Starts a thread for each that has an end of `ends`, on which it is to serve over that.
    fn start<'scope, L, C>(
        &'scope self,
        ends: &mut Ends<'scope, L>,
        threads: &mut Threads<'scope, '_, C>,
    ) -> BuildResult<()>
    where
        L: Answers + Sync + 'scope,
        C: Control;
}

/// What came of something that was to be done with a service, or that back if there is none.
type Found<O, T> = Result<O, T>;

/// Something that is done with one service, whatever its type and its backend's. It may start threads of `'scope`.
pub trait WithService<'scope, K: Connects> {
    /// What comes of it.
    type Output;

    /// Does it with `works`.
    fn with<D, S>(self, works: &'scope Works<D, S>) -> Self::Output
    where
        D: Opens,
        S: Service<D::Backend, Ready: Sync>,
        K: ConnectsOn<D::Backend, Link: ServingLink<D::Backend> + Sync>;
}

/// For each of a worker's services in order, its end of one link, if it is asked over that, and how it is listed.
pub type Ends<'scope, L> =
    iter::Zip<vec::IntoIter<Option<Mine<L>>>, Enumerate<slice::Iter<'scope, Listed>>>;

/// The threads of a session, each of which waits until all networks are connected.
pub struct Threads<'scope, 'env, C: Control> {
    scope: &'scope Scope<'scope, 'env>,
    on: &'scope Beneath<'scope, C>,
    devices: &'scope Devices,
    /// Those on which services serve, each with its service's place.
    serving: Vec<(usize, ScopedJoinHandle<'scope, Outcome>)>,
    /// Those that take requests from links that several services share.
    taking: Vec<ScopedJoinHandle<'scope, Result<(), Failed>>>,
}

/// What a service did, or that it failed; none if the session was given up before it could serve.
type Outcome = Result<Option<ServiceDid>, Failed>;

/// What services that serve at the same time have together.
struct Beneath<'a, C: Control> {
    /// Rows of the longest step.
    rows: usize,
    /// What the host's memory has for services, once all networks are connected; or none if they can't be, for which the session is given up.
    held: OnceLock<Option<Held>>,
    loss: &'a Loss<'a, C>,
}

/// Something of a session that failed.
struct Failed {
    /// Whether it was the first, for which the session is lost.
    first: bool,
    error: BuildError,
}

impl<'scope, C: Control> Threads<'scope, '_, C> {
    /// Starts the thread on which `works`, which is `listed` at `place`, serves over `link`.
    fn serve<D, S, L>(
        &mut self,
        works: &'scope Works<D, S>,
        (place, listed): (usize, &'scope Listed),
        link: L,
    ) -> BuildResult<()>
    where
        D: Opens,
        S: Service<D::Backend, Ready: Sync>,
        L: ServingLink<D::Backend> + Send + 'scope,
    {
        let backend = self.devices.get(&works.device)?;
        let Beneath { rows, held, loss } = self.on;

        let thread = thread::Builder::new().name(format!("rheon-{}", S::NAME));
        let thread = thread.spawn_scoped(self.scope, move || {
            // If the session is given up, the link goes before its network is closed.
            let Some(held) = held.wait() else {
                return Ok(None);
            };
            let on = ServiceDevice {
                backend: &backend,
                id: works.device.id(),
                rows: Some(*rows),
                held,
            };
            // Until it has said what it did, whatever panics.
            let first = Cell::new(false);
            let mut tells = Tells(|fault: Fault<'_>| {
                let (why, of_link) = match fault {
                    Fault::Failed(error) if error.is_lost() => (error.to_string(), true),
                    Fault::Failed(error) => (format!("{}: {error}", listed.called()), false),
                    Fault::Panicked => (listed.panicked(), false),
                };
                first.set(first.get() | loss.tell(&why, of_link));
            });

            match serve::<D::Backend, S, _>(&works.ready, &on, link, &mut tells.0) {
                Ok(did) => Ok(Some(listed.did(S::report(&did)))),
                Err(error) => {
                    // It may have failed only once its link had closed.
                    (tells.0)(Fault::Failed(&error));
                    let (first, error) = (first.get(), listed.named(error));
                    Err(Failed { first, error })
                }
            }
        });
        let thread = thread.map_err(|error| listed.named(Error::from(error).into()))?;
        self.serving.push((place, thread));
        Ok(())
    }

    /// Starts the thread that takes the requests of `shares`, and closes that once its services have let go of it.
    fn take<L: Answers + Sync + 'scope>(&mut self, mut shares: Shares<L>) -> BuildResult<()> {
        let Beneath { held, loss, .. } = self.on;
        let thread = thread::Builder::new().name("rheon-requests".into());
        let thread = thread.spawn_scoped(self.scope, move || {
            if held.wait().is_none() {
                return Ok(());
            }
            // If taking panics, that is told first; then the queues go, so that nobody waits for more.
            let _tells = Tells(|_: Fault<'_>| {
                loss.tell("taking requests from a link panicked", false);
            });
            let taken = shares.take().map_err(|error| {
                let why = error.to_string();
                let first = loss.tell(&why, error.is_lost());
                shares.abort(&why);
                Failed {
                    first,
                    error: error.into(),
                }
            });
            // Services on other links would go on waiting if nobody heard of it.
            let closed = shares.close(SHUTDOWN).map_err(|error| Failed {
                first: loss.tell(&error.to_string(), error.is_lost()),
                error: error.into(),
            });
            taken.and(closed)
        });
        self.taking.push(thread.map_err(Error::from)?);
        Ok(())
    }

    /// Waits for all of them. What each service did, by its place, unless anything failed: then what failed first, as all else is what became of that.
    fn joined(self, connected: Option<Failed>) -> BuildResult<BTreeMap<usize, ServiceDid>> {
        let (mut did, mut failed) = (BTreeMap::new(), Vec::from_iter(connected));
        // Every thread is waited for before a panic goes on.
        let serving = self.serving.into_iter();
        let serving: Vec<_> = serving.map(|(place, own)| (place, own.join())).collect();
        let taking = self.taking.into_iter();
        let taking: Vec<_> = taking.map(ScopedJoinHandle::join).collect();

        for (place, ended) in serving {
            match ended {
                Ok(Ok(of_one)) => did.extend(of_one.map(|of_one| (place, of_one))),
                Ok(Err(error)) => failed.push(error),
                Err(panicked) => panic::resume_unwind(panicked),
            }
        }
        for ended in taking {
            match ended {
                Ok(taken) => failed.extend(taken.err()),
                Err(panicked) => panic::resume_unwind(panicked),
            }
        }
        match failed.into_iter().max_by_key(|failed| failed.first) {
            Some(failed) => Err(failed.error),
            None => Ok(did),
        }
    }
}

impl<K: Connects> ServeOver<K> for Idle {
    fn open(&self, _: &mut Purposes<'_>, _: &mut Devices) -> BuildResult<()> {
        Ok(())
    }

    fn with<'scope, T: WithService<'scope, K>>(
        &'scope self,
        _: &mut usize,
        then: T,
    ) -> Found<T::Output, T> {
        Err(then)
    }

    fn start<'scope, L, C>(
        &'scope self,
        _: &mut Ends<'scope, L>,
        _: &mut Threads<'scope, '_, C>,
    ) -> BuildResult<()>
    where
        L: Answers + Sync + 'scope,
        C: Control,
    {
        Ok(())
    }
}

impl<D, S, K> ServeOver<K> for Works<D, S>
where
    D: Opens,
    S: Service<D::Backend, Ready: Sync>,
    K: ConnectsOn<D::Backend, Link: ServingLink<D::Backend> + Sync>,
{
    fn open(&self, purposes: &mut Purposes<'_>, devices: &mut Devices) -> BuildResult<()> {
        open_next::<D, S>(&self.device, purposes, devices)
    }

    fn with<'scope, T: WithService<'scope, K>>(
        &'scope self,
        place: &mut usize,
        then: T,
    ) -> Found<T::Output, T> {
        if *place == 0 {
            return Ok(then.with(self));
        }
        *place -= 1;
        Err(then)
    }

    fn start<'scope, L, C>(
        &'scope self,
        ends: &mut Ends<'scope, L>,
        threads: &mut Threads<'scope, '_, C>,
    ) -> BuildResult<()>
    where
        L: Answers + Sync + 'scope,
        C: Control,
    {
        match ends.next() {
            Some((Some(end), listed)) => threads.serve(self, listed, end),
            _ => Ok(()),
        }
    }
}

impl<S: ServeOver<K>, K: Connects> ServeOver<K> for Vec<S> {
    fn open(&self, purposes: &mut Purposes<'_>, devices: &mut Devices) -> BuildResult<()> {
        let mut services = self.iter();
        services.try_for_each(|service| service.open(purposes, devices))
    }

    fn with<'scope, T: WithService<'scope, K>>(
        &'scope self,
        place: &mut usize,
        then: T,
    ) -> Found<T::Output, T> {
        let mut services = self.iter();
        let found = services.try_fold(then, |then, service| match service.with(place, then) {
            Ok(output) => ControlFlow::Break(output),
            Err(then) => ControlFlow::Continue(then),
        });
        match found {
            ControlFlow::Break(output) => Ok(output),
            ControlFlow::Continue(then) => Err(then),
        }
    }

    fn start<'scope, L, C>(
        &'scope self,
        ends: &mut Ends<'scope, L>,
        threads: &mut Threads<'scope, '_, C>,
    ) -> BuildResult<()>
    where
        L: Answers + Sync + 'scope,
        C: Control,
    {
        let mut services = self.iter();
        services.try_for_each(|service| service.start(ends, threads))
    }
}

impl<A: ServeOver<K>, B: ServeOver<K>, K: Connects> ServeOver<K> for Beside<A, B> {
    fn open(&self, purposes: &mut Purposes<'_>, devices: &mut Devices) -> BuildResult<()> {
        self.0.open(purposes, devices)?;
        self.1.open(purposes, devices)
    }

    fn with<'scope, T: WithService<'scope, K>>(
        &'scope self,
        place: &mut usize,
        then: T,
    ) -> Found<T::Output, T> {
        let then = match self.0.with(place, then) {
            Ok(output) => return Ok(output),
            Err(then) => then,
        };
        self.1.with(place, then)
    }

    fn start<'scope, L, C>(
        &'scope self,
        ends: &mut Ends<'scope, L>,
        threads: &mut Threads<'scope, '_, C>,
    ) -> BuildResult<()>
    where
        L: Answers + Sync + 'scope,
        C: Control,
    {
        self.0.start(ends, threads)?;
        self.1.start(ends, threads)
    }
}

/// Several services that are ready, `W`.
pub struct Several<W> {
    services: W,
    listed: Vec<Listed>,
}

impl<W> Several<W> {
    /// `services`, ready, once it is seen that they are of `host`, that no two of one name are on one device, and that their devices open.
    pub fn checked<S: Services<Ready = W>>(services: S, host: &Host<Local>) -> BuildResult<Self> {
        let mut listed = Vec::new();
        services.list(&mut listed);
        for (place, own) in listed.iter().enumerate() {
            check_own(host, &own.device)?;
            let mut before = listed[..place].iter();
            if before.any(|other| other.device == own.device && other.service == own.service) {
                return Err(Error::request(WorkerError::Twice {
                    device: own.device.to_string(),
                    service: own.service,
                })
                .into());
            }
        }

        let mut devices = Devices::new();
        services.open(&mut purposes(&listed, |_| true).iter(), &mut devices)?;
        devices.finish()?;
        Ok(Self {
            services: services.prepare()?,
            listed,
        })
    }
}

/// What services did, each with its place among all of the worker's, in the order in which the leader asked them.
type EachDid = Vec<(usize, ServiceDid)>;

impl<W: ServeOver<K>, K: Connects> Sessions<K> for Several<W> {
    type Did = Vec<ServiceDid>;

    fn says(&self) -> Says {
        says(&self.listed)
    }

    fn session(&self, begun: Begun<K>) -> Ended<Vec<ServiceDid>> {
        if begun.asked.is_empty() {
            return passed(begun);
        }
        let asked = match places(&self.listed, &begun.asked) {
            Ok(asked) => asked,
            Err(error) => return Ended::lost(begun.fail(error.into())),
        };
        let mut devices = Devices::new();
        let served = self.served(begun, &asked, &mut devices);
        // The leader hears of them as it asked, and this worker's program as it gave them.
        let reports = |did: &EachDid| did.iter().map(|(_, did)| did.report.clone()).collect();
        let_go(served, devices, reports).map(|mut did| {
            did.sort_unstable_by_key(|(place, _)| *place);
            did.into_iter().map(|(_, did)| did).collect()
        })
    }
}

/// A network that is to be connected, over which the services at the places `asked` of `several` are asked, in the order of their numbers.
struct OverNetwork<'a, 'scope, 'env, W, K: Connects> {
    several: &'scope Several<W>,
    steps: &'a Stepwise<'a, K>,
    wiring: Wiring,
    asked: Vec<usize>,
    threads: &'a mut Threads<'scope, 'env, K::Control>,
}

impl<'scope, W: ServeOver<K>, K: Connects> WithService<'scope, K>
    for OverNetwork<'_, 'scope, '_, W, K>
{
    type Output = BuildResult<()>;

    /// Connects the network for the device of `first`, the first that is asked over it, and starts the threads of all that are.
    fn with<D, S>(self, first: &'scope Works<D, S>) -> BuildResult<()>
    where
        D: Opens,
        S: Service<D::Backend, Ready: Sync>,
        K: ConnectsOn<D::Backend, Link: ServingLink<D::Backend> + Sync>,
    {
        let Self {
            several,
            steps,
            wiring,
            asked,
            threads,
        } = self;
        // A link's memory is of one backend, which then also closes it.
        let backend = threads.devices.get(&first.device)?;
        let links = steps.connect(wiring, &backend).map_err(StartError::of)?;
        drop(backend);
        let Ok(
            [
                Linked {
                    link, asks: false, ..
                },
            ],
        ) = <[Linked<K::Link>; 1]>::try_from(links)
        else {
            return Err(Error::contract(KindError::Talks).into());
        };

        if let &[alone] = &asked[..] {
            return threads.serve(first, (alone, &several.listed[alone]), link);
        }

        let mut shares = Shares::over::<D::Backend>(link);
        let mut ends: Vec<_> = several.listed.iter().map(|_| None).collect();
        for place in asked {
            ends[place] = Some(shares.service(several.listed[place].called()));
        }
        let mut ends = ends.into_iter().zip(several.listed.iter().enumerate());
        several.services.start(&mut ends, threads)?;
        threads.take(shares)
    }
}

impl<W> Several<W> {
    /// What the services at the places `asked` did in the start that has `begun`, and that start, whose networks are closed. Their devices are opened
    /// among `devices`, which are to be ended also if this fails.
    fn served<K>(
        &self,
        mut begun: Begun<K>,
        asked: &[usize],
        devices: &mut Devices,
    ) -> BuildResult<(Start, EachDid)>
    where
        W: ServeOver<K>,
        K: Connects,
    {
        let purposes = purposes(&self.listed, |place| asked.contains(&place));
        if let Err(error) = self.services.open(&mut purposes.iter(), devices) {
            return Err(begun.fail(error));
        }
        // Whatever works on any device ends before all of them.
        let work = Arc::<NetworkWork>::default();
        devices.ends(&self.listed[asked[0]].device, Arc::clone(&work));

        // The services over each network, in the order in which they are asked, which gives them their numbers.
        let rows = begun.rows;
        let own = begun.own().clone();
        let over: Vec<_> = begun.asked.iter().map(|own| own.network.clone()).collect();
        let over: Vec<_> = over.into_iter().zip(asked.iter().copied()).collect();
        let networks = begun.take_networks().into_iter().map(|wiring| {
            let on_it = over.iter().filter(|(network, _)| *network == wiring.name);
            let on_it: Vec<_> = on_it.map(|(_, place)| *place).collect();
            (wiring, on_it)
        });
        let networks: Vec<_> = networks.collect();
        let devices = &*devices;

        begun.over_steps(work, |steps, loss| {
            let on = Beneath {
                rows,
                held: OnceLock::new(),
                loss,
            };
            let mut did = thread::scope(|scope| {
                let mut threads = Threads {
                    scope,
                    on: &on,
                    devices,
                    serving: Vec::new(),
                    taking: Vec::new(),
                };
                // The scope waits for its threads before a panic goes on, so they are let go once that is told.
                let tells = Tells(|_: Fault<'_>| {
                    loss.abort("connecting networks panicked");
                    on.held.get_or_init(|| None);
                });
                let connected = self.connect(&steps, networks, asked.len(), &mut threads);
                let connected = connected.and_then(|()| {
                    let keeps = steps.connected().map_err(StartError::of)?;
                    provider::fit_networks(&own, keeps)?;
                    Ok(Held::beside(keeps))
                });
                let (held, failed) = match connected {
                    Ok(held) => (Some(held), None),
                    Err(error) => {
                        let first = loss.abort(&error.to_string());
                        (None, Some(Failed { first, error }))
                    }
                };
                on.held.get_or_init(|| held);
                // A service's own panic goes on from here as that.
                drop(tells);
                threads.joined(failed)
            })?;
            Ok((asked.iter())
                .filter_map(|place| did.remove_entry(place))
                .collect())
        })
    }

    /// Connects each of `networks`, in this order, and starts the threads of the services at the places that go with it, of `services` in all. Over one
    /// without any this host only passes on what others say.
    fn connect<'scope, K>(
        &'scope self,
        steps: &Stepwise<'_, K>,
        networks: Vec<(Wiring, Vec<usize>)>,
        services: usize,
        threads: &mut Threads<'scope, '_, K::Control>,
    ) -> BuildResult<()>
    where
        W: ServeOver<K>,
        K: Connects,
    {
        for (wiring, asked) in networks {
            let Some(&first) = asked.first() else {
                steps.forward(wiring).map_err(StartError::of)?;
                continue;
            };
            let over = OverNetwork {
                several: self,
                steps,
                wiring,
                asked,
                threads,
            };
            let Ok(connected) = self.services.with(&mut { first }, over) else {
                unreachable!("they are listed as they are");
            };
            connected?;
        }
        // Each is asked over a network that this host is in.
        if threads.serving.len() < services {
            return Err(Error::contract(KindError::Talks).into());
        }
        Ok(())
    }
}
