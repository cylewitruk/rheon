//! A worker's sessions, one after another: its part in each start of a leader's engine, and what is left of it.

use std::{
    panic,
    sync::{Arc, mpsc},
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use rheon_cluster::{
    DeviceRef,
    join::{Join, JoinError, Start, Stopper, Stopping},
};
use rheon_core::Error;
use rheon_devices::{Devices, Hold as _, Opens};
use serde_json::Value;

use super::{
    Fault, Held, Service, ServiceDevice, WorkerError,
    joining::{Begun, Part, closed, lost_before, over_one_link},
    serve,
    several::{Listed, places, says},
};
use crate::{
    builder::{
        BuildError, BuildResult,
        joined::told::{self, Did, Says},
        link::ServingLink,
        network::{Connects, ConnectsOn, NetworkWork, StartError},
        opened,
    },
    ranks::SHUTDOWN,
};

/// How long a worker waits before it asks a leader again that wanted nothing of it.
const AGAIN: Duration = Duration::from_secs(1);

/// How a session of a worker ended, whose service says that it did `Did`.
#[derive(Debug)]
pub enum SessionEnded<Did> {
    /// In order, and this is what the service did.
    Served(Did),
    /// In order, and nothing was asked of the service. The host may still have passed on what others said.
    Unasked,
    /// Before it began: the leader wants nothing of this host, or isn't one that it understands. It is asked again each second, and this told
    /// again once it says something else.
    Refused(BuildError),
    /// It was lost, for what this host saw or heard of first.
    Lost(BuildError),
}

/// What hears how each session of a worker ended: a closure, given to `on_session_ended`, or nobody.
pub trait HearsEnds<Did> {
    /// Hears it, on the worker's thread, which goes on once this returns.
    fn hear(&mut self, ended: SessionEnded<Did>);
}

/// Nobody hears how a worker's sessions end.
pub struct Unheard;

impl<Did> HearsEnds<Did> for Unheard {
    fn hear(&mut self, _: SessionEnded<Did>) {}
}

impl<Did, F: FnMut(SessionEnded<Did>)> HearsEnds<Did> for F {
    fn hear(&mut self, ended: SessionEnded<Did>) {
        self(ended);
    }
}

/// A worker that was started. It runs for as long as this is kept: as this goes, it stops the worker and waits for its thread, as
/// [`stop`](Self::stop) does, but nobody hears how that went.
#[must_use = "the worker stops as its handle goes: `wait` for it, or keep this"]
pub struct WorkerHandle {
    stopper: Stopper,
    /// Until it is waited for.
    thread: Option<JoinHandle<BuildResult<()>>>,
}

impl WorkerHandle {
    /// What stops the worker from another thread, such as one that waits for Ctrl-C.
    pub fn stopper(&self) -> Stopper {
        self.stopper.clone()
    }

    /// Waits until the worker was stopped, for as long as that takes. Fails if it can't go on, or let go of all that it had: something of a
    /// network or a device is still in use, and its program is to be started again. If its thread panicked, so does this.
    pub fn wait(mut self) -> BuildResult<()> {
        match self.thread.take().map(JoinHandle::join) {
            None | Some(Ok(Ok(()))) => Ok(()),
            Some(Ok(Err(error))) => Err(error),
            Some(Err(panicked)) => panic::resume_unwind(panicked),
        }
    }

    /// Stops the worker, and [waits](Self::wait) for it. If it is in a session, that is lost, on every host, which hear that this one was stopped.
    ///
    /// Whatever goes on between hosts ends soon. What goes on in this one is waited for without a deadline: a device that is opened, a store that
    /// loads, a step, a recording that is saved, and whoever hears how the session ended.
    pub fn stop(self) -> BuildResult<()> {
        self.stopper.stop();
        self.wait()
    }
}

impl Drop for WorkerHandle {
    fn drop(&mut self) {
        if let Some(thread) = self.thread.take() {
            self.stopper.stop();
            drop(thread.join());
        }
    }
}

/// Has the worker that `checked` gives, and what hears of its sessions, join leaders by `join` on a thread of its own, on which it is also
/// checked: all that it has stays there. Fails if that does.
pub fn started<W, K, E>(
    join: Join,
    checked: impl FnOnce() -> Checked<W, K, E> + Send + 'static,
) -> BuildResult<WorkerHandle>
where
    W: Sessions<K>,
    K: Connects,
    E: HearsEnds<W::Did>,
{
    let stopping = Stopping::new();
    let stopper = stopping.stopper();
    let (tells, told) = mpsc::sync_channel(1);
    let worker = thread::Builder::new().name("rheon-worker".into());
    let thread = worker.spawn(move || {
        let (ready, ended) = checked()?;
        // Whoever starts it waits for this, or for its failure.
        let _ = tells.send(());
        ready.go_on(&join, stopping, ended)
    });
    let handle = WorkerHandle {
        stopper,
        thread: Some(thread.map_err(Error::from)?),
    };
    if told.recv().is_ok() {
        return Ok(handle);
    }
    // It has ended already.
    handle.wait()?;
    Err(Error::WorkerLost.into())
}

/// A host whose own part is checked: how it joins, and what it does in a session.
pub struct Ready<W, K: Connects> {
    pub part: Part<K>,
    pub works: W,
}

/// A worker whose own part is checked, and what hears of its sessions, `E`; or what is wrong with it.
pub type Checked<W, K, E> = BuildResult<(Ready<W, K>, E)>;

/// What a host does in each of its sessions.
pub trait Sessions<K: Connects> {
    /// What it says that it did.
    type Did;

    /// What it says of itself as it joins.
    fn says(&self) -> Says;

    /// Takes part in the start that has `begun`, until that ends, and lets go of all of it.
    fn session(&self, begun: Begun<K>) -> Ended<Self::Did>;
}

/// How a session came out.
pub struct Ended<Did> {
    /// What was done, none if nothing was asked; or what it was lost for.
    did: BuildResult<Option<Did>>,
    /// Why the host can't have another: something of this one couldn't be let go of.
    held: Option<BuildError>,
}

impl<Did> Ended<Did> {
    /// It was lost, for what `error` says, also of networks that are still held.
    pub fn lost(error: BuildError) -> Self {
        let held = match &error {
            BuildError::Start(StartError { held, .. }) if !held.is_empty() => Some(held.clone()),
            _ => None,
        };
        Self {
            did: Err(error),
            held: held.map(|held| Error::request(WorkerError::Held(held)).into()),
        }
    }

    /// The same, with what `of` makes of what was done.
    pub fn map<T>(self, of: impl FnOnce(Did) -> T) -> Ended<T> {
        Ended {
            did: self.did.map(|did| did.map(of)),
            held: self.held,
        }
    }
}

impl<W: Sessions<K>, K: Connects> Ready<W, K> {
    /// Takes part in one session with the leader that it finds by `join`.
    pub fn once(&self, join: &Join) -> BuildResult<Option<W::Did>> {
        let start = self
            .part
            .join(join, &self.works.says(), &mut Stopping::new());
        let Ended { did, held } = self.session(start.map_err(StartError::of)?);
        let did = did?;
        held.map_or(Ok(did), Err)
    }

    /// Takes part in one session after another, which `ended` hears of, until `stopping` was stopped, or something can't be let go of.
    fn go_on(
        &self,
        join: &Join,
        mut stopping: Stopping,
        mut ended: impl HearsEnds<W::Did>,
    ) -> BuildResult<()> {
        // Why it was refused last, so that this is told once.
        let mut refused = None;
        loop {
            let start = match self.part.join(join, &self.works.says(), &mut stopping) {
                Ok(start) => start,
                Err(JoinError::Stopped) => return Ok(()),
                Err(error) => {
                    let is_refused = matches!(error, JoinError::Refused(_) | JoinError::Foreign(_));
                    let why = is_refused.then(|| error.to_string());
                    let error = StartError::of(error).into();
                    if !is_refused {
                        ended.hear(SessionEnded::Lost(error));
                    } else if refused != why {
                        ended.hear(SessionEnded::Refused(error));
                    }
                    refused = why;
                    stopping.is_stopped_within(AGAIN);
                    continue;
                }
            };
            refused = None;

            let Ended { did, held } = self.session(start);
            ended.hear(match did {
                Ok(Some(did)) => SessionEnded::Served(did),
                Ok(None) => SessionEnded::Unasked,
                Err(error) => SessionEnded::Lost(error),
            });
            if let Some(held) = held {
                return Err(held);
            }
        }
    }

    /// Its part in `start`, which it still has to hear.
    fn session(&self, start: Start) -> Ended<W::Did> {
        match self.part.begun(start) {
            Ok(begun) => self.works.session(begun),
            Err(error) => Ended::lost(error.into()),
        }
    }
}

/// Passes on what others say.
pub struct Passes;

impl<K: Connects> Sessions<K> for Passes {
    type Did = ();

    fn says(&self) -> Says {
        Says::default()
    }

    fn session(&self, begun: Begun<K>) -> Ended<()> {
        passed(begun)
    }
}

/// How a session ended in which nothing is asked of this host: it passes on what others say, without a device.
pub fn passed<K: Connects, Did>(begun: Begun<K>) -> Ended<Did> {
    let passed = || {
        // The leader says when, however long that takes.
        let start = closed(begun.forward()?, None)?;
        finish(start)
    };
    match passed() {
        Ok(()) => Ended {
            did: Ok(None),
            held: None,
        },
        Err(error) => Ended::lost(error),
    }
}

/// Says that this host is done with `start`, all of which it let go of.
fn finish(start: Start) -> BuildResult<()> {
    let ended = start.finish(Instant::now() + SHUTDOWN);
    Ok(ended.map_err(StartError::of)?)
}

/// Says what each service that was asked did, by its report among `reports`, then that this host is done with `start`, all of which it let go of.
fn reported(start: Start, reports: Vec<Value>) -> BuildResult<()> {
    told::tell_leader(&start, &Did { reports }).map_err(StartError::of)?;
    finish(start)
}

/// How a session ended in which services did what is `served`, once `devices` have ended too, however serving went: nothing of it is to be there
/// in the next. The leader hears what `reports` gives of what they did.
pub fn let_go<Did>(
    served: BuildResult<(Start, Did)>,
    devices: Devices,
    reports: impl FnOnce(&Did) -> Vec<Value>,
) -> Ended<Did> {
    match (served, devices.finish()) {
        (Ok((start, did)), Ok(())) => match reported(start, reports(&did)) {
            Ok(()) => Ended {
                did: Ok(Some(did)),
                held: None,
            },
            Err(error) => Ended::lost(error),
        },
        (Ok((start, did)), Err(error)) => {
            // The others hear of it, unless the start was lost meanwhile.
            let lost = lost_before(&start, &error.to_string());
            Ended {
                did: lost.map_or(Ok(Some(did)), |lost| Err(lost.into())),
                held: Some(error.into()),
            }
        }
        (Err(lost), devices) => {
            let ended = Ended::lost(lost);
            Ended {
                held: ended.held.or_else(|| devices.err().map(Into::into)),
                ..ended
            }
        }
    }
}

/// A service on the device that `D` drives, with what it keeps.
pub struct Works<D: Opens, S: Service<D::Backend>> {
    pub ready: S::Ready,
    pub device: DeviceRef<D>,
}

impl<D, S, K> Sessions<K> for Works<D, S>
where
    D: Opens,
    S: Service<D::Backend>,
    K: ConnectsOn<D::Backend, Link: ServingLink<D::Backend>>,
{
    type Did = S::Did;

    fn says(&self) -> Says {
        says(&[self.listed()])
    }

    fn session(&self, begun: Begun<K>) -> Ended<S::Did> {
        if begun.asked.is_empty() {
            return passed(begun);
        }
        if let Err(error) = places(&[self.listed()], &begun.asked) {
            return Ended::lost(begun.fail(error.into()));
        }
        let id = self.device.id();
        let (prepared, mut devices) = match opened(&self.device, S::PURPOSE) {
            Ok(opened) => opened,
            Err(error) => return Ended::lost(begun.fail(error.into())),
        };
        // A read that a store issued may still be there when the service has gone.
        devices.outlast(id);
        let work = Arc::<NetworkWork>::default();
        devices.ends(id, Arc::clone(&work));

        // Let go of before them, also if serving panics.
        let backend = prepared;
        let served = self.served(begun, &backend, work);
        drop(backend);
        let_go(served, devices, |did| vec![S::report(did)])
    }
}

impl<D: Opens, S: Service<D::Backend>> Works<D, S> {
    /// The service, by where it is and its name.
    fn listed(&self) -> Listed {
        Listed::of::<D, S>(&self.device)
    }

    /// What the service did on `backend` in the start that has `begun`, in which it alone is asked, and that start, whose networks are closed.
    /// Threads at those hold `work`.
    pub fn served<K>(
        &self,
        begun: Begun<K>,
        backend: &Arc<D::Backend>,
        work: Arc<NetworkWork>,
    ) -> BuildResult<(Start, S::Did)>
    where
        K: ConnectsOn<D::Backend, Link: ServingLink<D::Backend>>,
    {
        let rows = begun.rows;
        let connected = begun.connect(backend, work)?;
        let held = Held::beside(connected.networks.keeps());
        let on = ServiceDevice {
            backend,
            id: self.device.id(),
            rows: Some(rows),
            held: &held,
        };
        over_one_link(connected, |link, loss| {
            let tells = |fault: Fault<'_>| {
                let (why, of_link) = match fault {
                    Fault::Failed(error) => (error.to_string(), error.is_lost()),
                    Fault::Panicked => (self.listed().panicked(), false),
                };
                loss.tell(&why, of_link);
            };
            serve::<_, S, _>(&self.ready, &on, link, tells)
        })
    }
}
