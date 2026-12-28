//! Several services of one host, on devices of whatever kinds. Those that a session asks each serve on a thread of their own, over the one link
//! that they share.

use std::{
    cell::Cell,
    collections::BTreeMap,
    iter::Enumerate,
    ops::ControlFlow,
    panic, slice,
    sync::Arc,
    thread::{self, Scope, ScopedJoinHandle},
    vec,
};

use rheon_cluster::{DeviceId, DeviceRef, Host, Local, join::Start};
use rheon_core::{Error, Result};
use rheon_devices::{Devices, Hold as _, Opens, Purpose};
use rheon_transport::Serves as Answers;
use serde_json::Value;

use super::{
    Beside, Fault, Held, Idle, Serves, Service, ServiceDevice, ServiceError, Tells, WorkerError,
    check_own,
    joining::{Begun, Loss, over_one_link},
    serve,
    sessions::{Ended, Sessions, Works, let_go, passed},
};
use crate::{
    builder::{
        BuildError, BuildResult,
        joined::told::{self, Asked, Says},
        link::ServingLink,
        network::{Connects, ConnectsOn, Control, Mine, NetworkWork, Shares},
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

    /// `error`, which it failed with, by its name; that a link was lost is nobody's own.
    fn named(&self, error: BuildError) -> BuildError {
        if error.is_lost() {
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
pub fn places(listed: &[Listed], asked: &[Asked]) -> Result<Vec<usize>> {
    for (at, own) in asked.iter().enumerate() {
        if asked[..at].contains(own) {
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
    fn with<T: WithService<K>>(&self, place: &mut usize, then: T) -> Found<T::Output, T>;

    /// Has each that is asked begin and serve, on a thread of its own.
    fn start<'scope, L, C>(
        &'scope self,
        threads: &mut Threads<'scope, '_, L, C>,
    ) -> BuildResult<()>
    where
        L: Answers + Sync + 'scope,
        C: Control;
}

/// What came of something that was to be done with a service, or that back if there is none.
type Found<O, T> = std::result::Result<O, T>;

/// Something that is done with one service, whatever its type and its backend's.
pub trait WithService<K: Connects> {
    /// What comes of it.
    type Output;

    /// Does it with `works`.
    fn with<D, S>(self, works: &Works<D, S>) -> Self::Output
    where
        D: Opens,
        S: Service<D::Backend>,
        K: ConnectsOn<D::Backend, Link: ServingLink<D::Backend> + Sync>;
}

/// The threads on which services serve, and what each has there.
pub struct Threads<'scope, 'env, L: Answers, C: Control> {
    scope: &'scope Scope<'scope, 'env>,
    /// For each service in order, if it is asked, its end of the link.
    ends: vec::IntoIter<Option<Mine<L>>>,
    listed: Enumerate<slice::Iter<'scope, Listed>>,
    on: &'scope Beneath<'scope, C>,
    devices: &'scope Devices,
    /// Each with its service's place.
    started: Vec<(usize, ScopedJoinHandle<'scope, Outcome>)>,
}

/// What a service did, or that it failed.
type Outcome = std::result::Result<ServiceDid, Failed>;

/// What services that serve at the same time have together.
struct Beneath<'a, C: Control> {
    /// Rows of the longest step.
    rows: usize,
    held: Held,
    loss: &'a Loss<'a, C>,
}

/// Something of a session that failed.
struct Failed {
    /// Whether it was the first, for which the session is lost.
    first: bool,
    error: BuildError,
}

impl<K: Connects> ServeOver<K> for Idle {
    fn open(&self, _: &mut Purposes<'_>, _: &mut Devices) -> BuildResult<()> {
        Ok(())
    }

    fn with<T: WithService<K>>(&self, _: &mut usize, then: T) -> Found<T::Output, T> {
        Err(then)
    }

    fn start<'scope, L, C>(&'scope self, _: &mut Threads<'scope, '_, L, C>) -> BuildResult<()>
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
    S: Service<D::Backend>,
    S::Ready: Sync,
    K: ConnectsOn<D::Backend, Link: ServingLink<D::Backend> + Sync>,
{
    fn open(&self, purposes: &mut Purposes<'_>, devices: &mut Devices) -> BuildResult<()> {
        open_next::<D, S>(&self.device, purposes, devices)
    }

    fn with<T: WithService<K>>(&self, place: &mut usize, then: T) -> Found<T::Output, T> {
        if *place == 0 {
            return Ok(then.with(self));
        }
        *place -= 1;
        Err(then)
    }

    fn start<'scope, L, C>(&'scope self, threads: &mut Threads<'scope, '_, L, C>) -> BuildResult<()>
    where
        L: Answers + Sync + 'scope,
        C: Control,
    {
        let next = threads.listed.next().zip(threads.ends.next());
        let Some(((place, listed), Some(end))) = next else {
            return Ok(());
        };
        let backend = threads.devices.get(&self.device)?;
        let Beneath { rows, held, loss } = threads.on;

        let thread = thread::Builder::new().name(format!("rheon-{}", S::NAME));
        let thread = thread.spawn_scoped(threads.scope, move || {
            let on = ServiceDevice {
                backend: &backend,
                id: self.device.id(),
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

            match serve::<D::Backend, S, _>(&self.ready, &on, end, &mut tells.0) {
                Ok(did) => Ok(listed.did(S::report(&did))),
                Err(error) => {
                    // It may have failed only once its link had closed.
                    (tells.0)(Fault::Failed(&error));
                    let (first, error) = (first.get(), listed.named(error));
                    Err(Failed { first, error })
                }
            }
        });
        let thread = thread.map_err(|error| listed.named(Error::from(error).into()))?;
        threads.started.push((place, thread));
        Ok(())
    }
}

impl<S: ServeOver<K>, K: Connects> ServeOver<K> for Vec<S> {
    fn open(&self, purposes: &mut Purposes<'_>, devices: &mut Devices) -> BuildResult<()> {
        let mut services = self.iter();
        services.try_for_each(|service| service.open(purposes, devices))
    }

    fn with<T: WithService<K>>(&self, place: &mut usize, then: T) -> Found<T::Output, T> {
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

    fn start<'scope, L, C>(&'scope self, threads: &mut Threads<'scope, '_, L, C>) -> BuildResult<()>
    where
        L: Answers + Sync + 'scope,
        C: Control,
    {
        let mut services = self.iter();
        services.try_for_each(|service| service.start(threads))
    }
}

impl<A: ServeOver<K>, B: ServeOver<K>, K: Connects> ServeOver<K> for Beside<A, B> {
    fn open(&self, purposes: &mut Purposes<'_>, devices: &mut Devices) -> BuildResult<()> {
        self.0.open(purposes, devices)?;
        self.1.open(purposes, devices)
    }

    fn with<T: WithService<K>>(&self, place: &mut usize, then: T) -> Found<T::Output, T> {
        let then = match self.0.with(place, then) {
            Ok(output) => return Ok(output),
            Err(then) => then,
        };
        self.1.with(place, then)
    }

    fn start<'scope, L, C>(&'scope self, threads: &mut Threads<'scope, '_, L, C>) -> BuildResult<()>
    where
        L: Answers + Sync + 'scope,
        C: Control,
    {
        self.0.start(threads)?;
        self.1.start(threads)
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

/// The part of `several` in the start that has `begun`, of which the services at the places `asked` are, whose devices are among `devices`.
struct Over<'a, W, K: Connects> {
    several: &'a Several<W>,
    begun: Begun<K>,
    asked: &'a [usize],
    devices: &'a Devices,
    work: Arc<NetworkWork>,
}

impl<W: ServeOver<K>, K: Connects> WithService<K> for Over<'_, W, K> {
    type Output = BuildResult<(Start, EachDid)>;

    /// Connects its networks for the device of `first`, the first that is asked, and has each serve over the link.
    fn with<D, S>(self, first: &Works<D, S>) -> BuildResult<(Start, EachDid)>
    where
        D: Opens,
        S: Service<D::Backend>,
        K: ConnectsOn<D::Backend, Link: ServingLink<D::Backend> + Sync>,
    {
        let Self {
            several,
            begun,
            asked,
            devices,
            work,
        } = self;
        let backend = match devices.get(&first.device) {
            Ok(backend) => backend,
            Err(error) => return Err(begun.fail(error.into())),
        };
        if let &[alone] = asked {
            let (start, did) = first.served(begun, &backend, work)?;
            let did = several.listed[alone].did(S::report(&did));
            return Ok((start, vec![(alone, did)]));
        }

        let rows = begun.rows;
        let connected = begun.connect(&backend, work)?;
        let held = Held::beside(connected.networks.keeps());
        over_one_link(connected, |link, loss| {
            let on = Beneath { rows, held, loss };
            let shares = Shares::over::<D::Backend>(link);
            several.serve(shares, asked, &on, devices)
        })
    }
}

impl<W> Several<W> {
    /// What the services at the places `asked` did in the start that has `begun`, and that start, whose networks are closed. Their devices are opened
    /// among `devices`, which are to be ended also if this fails.
    fn served<K>(
        &self,
        begun: Begun<K>,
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
        let work = Arc::<NetworkWork>::default();
        devices.ends(&self.listed[asked[0]].device, Arc::clone(&work));

        // A link's memory is of one backend, whose device then also closes it: that of the first that is asked.
        let over = Over {
            several: self,
            begun,
            asked,
            devices,
            work,
        };
        let mut first = asked[0];
        let Ok(served) = self.services.with(&mut first, over) else {
            unreachable!("they are listed as they are");
        };
        served
    }

    /// What the services at the places `asked` did, each on a thread of its own over its end of what `shares` takes, which this thread does.
    fn serve<K, L, C>(
        &self,
        mut shares: Shares<L>,
        asked: &[usize],
        on: &Beneath<'_, C>,
        devices: &Devices,
    ) -> BuildResult<EachDid>
    where
        W: ServeOver<K>,
        K: Connects,
        L: Answers + Sync,
        C: Control,
    {
        // By their numbers, which is how they were asked.
        let mut ends: Vec<_> = self.listed.iter().map(|_| None).collect();
        for &place in asked {
            ends[place] = Some(shares.service(self.listed[place].called()));
        }

        let (ended, taken, closed) = thread::scope(|scope| {
            // If taking panics, that is told first; then its queues go with it, so that nobody waits for more.
            let mut shares = shares;
            let _tells = Tells(|_: Fault<'_>| {
                on.loss.tell("taking requests from a link panicked", false);
            });
            let mut threads = Threads {
                scope,
                ends: ends.into_iter(),
                listed: self.listed.iter().enumerate(),
                on,
                devices,
                started: Vec::new(),
            };
            let started = self.services.start(&mut threads);
            let Threads {
                ends,
                started: threads,
                ..
            } = threads;
            drop(ends);

            let taken = started.and_then(|()| Ok(shares.take()?));
            let taken = taken.map_err(|error| {
                let why = error.to_string();
                let first = on.loss.tell(&why, error.is_lost());
                shares.abort(&why);
                Failed { first, error }
            });
            let closed = shares.close(SHUTDOWN);
            let ended = threads.into_iter();
            let ended: Vec<_> = ended.map(|(place, own)| (place, own.join())).collect();
            (ended, taken, closed)
        });

        let (mut did, mut failed) = (BTreeMap::new(), Vec::from_iter(taken.err()));
        for (place, ended) in ended {
            match ended {
                Ok(Ok(of_one)) => drop(did.insert(place, of_one)),
                Ok(Err(error)) => failed.push(error),
                Err(panicked) => panic::resume_unwind(panicked),
            }
        }
        // All others are what became of the first.
        if let Some(failed) = failed.into_iter().max_by_key(|failed| failed.first) {
            return Err(failed.error);
        }
        closed?;
        Ok((asked.iter())
            .filter_map(|place| did.remove_entry(place))
            .collect())
    }
}
