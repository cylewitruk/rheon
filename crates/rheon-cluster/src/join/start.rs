//! A start, on each of its hosts.

use std::{
    fmt,
    net::IpAddr,
    sync::{Arc, Weak},
    time::Instant,
};

use serde_json::Value;

use super::{
    JoinError, Meets, Result, meet,
    state::{Shared, State},
    wire::Message,
};

/// A start that has begun, on one of its hosts: what its hosts tell each other, until it ends. The leader is connected to every other host, and
/// each of these to the leader alone.
///
/// Dropped before it [finished](Self::finish), it is aborted.
pub struct Start {
    shared: Arc<Shared>,
}

/// The start that `shared` is of, which has begun.
pub const fn begun(shared: Arc<Shared>) -> Start {
    Start { shared }
}

impl Start {
    /// Its number, which no other start has. It says which start something belongs to, and nothing of which came first.
    pub fn number(&self) -> u64 {
        self.shared
            .lock()
            .start
            .as_ref()
            .map_or(0, |start| start.number)
    }

    /// The names of its hosts: the leader's first, then the others' in order.
    pub fn hosts(&self) -> Vec<String> {
        let state = self.shared.lock();
        let hosts = state.start.iter().flat_map(|start| &start.hosts);
        hosts.map(|place| place.name.clone()).collect()
    }

    /// This host's name.
    pub fn own(&self) -> String {
        self.shared.own.clone()
    }

    /// The name of the host that leads it.
    pub fn leader(&self) -> String {
        self.hosts().into_iter().next().unwrap_or_default()
    }

    /// Where this host reaches `host`, whose own doing it is what listens there: none for itself, and for one that isn't in the start.
    pub fn address(&self, host: &str) -> Option<IpAddr> {
        let state = self.shared.lock();
        let mut hosts = state.start.iter().flat_map(|start| &start.hosts);
        let place = hosts.find(|place| place.name == host && host != self.shared.own)?;
        place.at.map(|at| at.ip())
    }

    /// Tells `host` something, which it [hears](Self::hear) after what it was told before.
    pub fn tell(&self, host: &str, what: Value) -> Result<()> {
        let state = self.shared.lock();
        check(&state)?;
        let peer = state.peers.get(host);
        let peer = peer.ok_or_else(|| JoinError::Unknown(host.to_owned()))?;
        let connection = Arc::clone(&peer.connection);
        drop(state);

        connection.say(&Message::Tells(what)).map_err(|source| {
            let gone = JoinError::Gone {
                host: host.to_owned(),
                source: Arc::new(source),
            };
            self.shared.fail(gone.clone(), Some(host));
            // Something may have been first.
            self.lost().unwrap_or(gone)
        })
    }

    /// What `host` told this one next, waited for until `until`, if given. Fails once the start is lost, or `host` is done with it.
    pub fn hear(&self, host: &str, until: impl Into<Option<Instant>>) -> Result<Value> {
        let until = until.into();
        let mut state = self.shared.lock();
        loop {
            check(&state)?;
            let peer = state.peers.get_mut(host);
            let peer = peer.ok_or_else(|| JoinError::Unknown(host.to_owned()))?;
            if let Some(told) = peer.told.pop_front() {
                return Ok(told);
            }
            let late = || JoinError::Late(format!("what host {host} has to tell"));
            if peer.ended {
                return Err(JoinError::Done(host.to_owned()));
            }
            state = self.shared.wait(state, until).ok_or_else(late)?;
        }
    }

    /// What ends it from any thread, for as long as it goes on.
    pub fn handle(&self) -> StartHandle {
        StartHandle(Arc::downgrade(&self.shared))
    }

    /// How two of its hosts meet, to be used from any thread.
    pub fn meets(&self) -> Meets {
        meet::among(Arc::clone(&self.shared))
    }

    /// Why the start is lost, if it is, without waiting: the first failure that this host saw or heard of.
    pub fn lost(&self) -> Option<JoinError> {
        self.shared.lock().lost.clone()
    }

    /// Waits until the start is lost, and says why, or until `until`: then none.
    pub fn lost_by(&self, until: Instant) -> Option<JoinError> {
        let mut state = self.shared.lock();
        loop {
            if state.lost.is_some() {
                return state.lost.clone();
            }
            state = self.shared.wait(state, Some(until))?;
        }
    }

    /// Loses the start for `why`, on every host: each hears it soon, whatever it waits for. Does nothing to one that is lost. Whether it is
    /// this that it was lost for.
    pub fn abort(&self, why: &str) -> bool {
        aborted(&self.shared, why)
    }

    /// Ends the start in order: says that this host is done, and waits until those that it is connected to are too, until `until`. Fails if the
    /// start is lost before, or one isn't done in time, which loses it.
    pub fn finish(self, until: Instant) -> Result<()> {
        let mut state = self.shared.lock();
        check(&state)?;
        state.ended = true;
        let peers: Vec<_> = (state.peers.iter())
            .map(|(name, peer)| (name.clone(), Arc::clone(&peer.connection)))
            .collect();
        drop(state);
        for (host, connection) in peers {
            if let Err(source) = connection.say_by(&Message::Ends, until) {
                let source = Arc::new(source);
                let gone = JoinError::Gone {
                    host: host.clone(),
                    source,
                };
                self.shared.fail(gone, Some(&host));
            }
        }

        let mut state = self.shared.lock();
        loop {
            check(&state)?;
            let still = state.peers.iter().find(|(_, peer)| !peer.ended);
            let Some((host, _)) = still else {
                drop(state);
                self.shared.end();
                return Ok(());
            };
            let late = JoinError::Late(format!("the end of host {host}"));
            let Some(woken) = self.shared.wait(state, Some(until)) else {
                self.abort(&late.to_string());
                return Err(late);
            };
            state = woken;
        }
    }
}

/// Ends a start from any thread, also one that is finishing. It keeps nothing of it.
#[derive(Clone)]
pub struct StartHandle(Weak<Shared>);

impl StartHandle {
    /// Loses the start for `why`, on every host, as [`Start::abort`] does, and says the same. Does nothing to one that has ended.
    pub fn abort(&self, why: &str) -> bool {
        (self.0.upgrade()).is_some_and(|shared| aborted(&shared, why))
    }

    /// Why the start is lost, if it is, and hasn't been let go of.
    pub fn lost(&self) -> Option<JoinError> {
        self.0.upgrade()?.lock().lost.clone()
    }
}

/// Loses the start that `shared` is of for `why`, as this host's failure. Whether it is this that it was lost for.
fn aborted(shared: &Shared, why: &str) -> bool {
    let host = shared.own.clone();
    let why = why.to_owned();
    shared.fail(JoinError::Failed { host, why }, None)
}

/// Fails if the start is lost.
fn check(state: &State) -> Result<()> {
    state.lost.clone().map_or(Ok(()), Err)
}

impl Drop for Start {
    fn drop(&mut self) {
        // Nothing, once it has finished.
        self.abort("it let go of the start before that had ended");
        self.shared.end();
    }
}

impl fmt::Debug for Start {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut start = f.debug_struct("Start");
        start
            .field("own", &self.shared.own)
            .field("number", &self.number());
        start.finish_non_exhaustive()
    }
}
