//! Ending a host's wait for a leader, or the start that came of it, from another thread.

use std::{
    io, mem,
    net::{Shutdown, TcpStream},
    sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError},
    time::Duration,
};

use super::{JoinError, Start, StartHandle};

/// What stops one host that joins leaders, one after another ([`Join::start_while`](super::Join::start_while)). It gives out what does so from
/// other threads ([`stopper`](Self::stopper)). Once stopped, it stays so.
#[derive(Default)]
pub struct Stopping(Arc<Stop>);

/// Stops the host whose [`Stopping`] gave it, from any thread.
#[derive(Clone)]
pub struct Stopper(Arc<Stop>);

#[derive(Default)]
struct Stop {
    state: Mutex<State>,
    /// It was stopped.
    changed: Condvar,
}

#[derive(Default)]
struct State {
    stopped: bool,
    at: At,
}

/// What a host is at, which stopping it ends.
#[derive(Default)]
enum At {
    /// Nothing that anybody could end.
    #[default]
    Between,
    /// Waiting for a leader over this connection.
    Waiting(TcpStream),
    /// In a start, or done with it.
    Started(StartHandle),
}

impl Stop {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Notes what the host is `at`, unless it was stopped, which it says.
    fn enter(&self, at: At) -> Result<(), JoinError> {
        let mut state = self.lock();
        if state.stopped {
            return Err(JoinError::Stopped);
        }
        state.at = at;
        Ok(())
    }
}

impl Stopping {
    /// Nothing has stopped it.
    pub fn new() -> Self {
        Self::default()
    }

    /// What stops it from another thread. Any number may.
    pub fn stopper(&self) -> Stopper {
        Stopper(Arc::clone(&self.0))
    }

    /// Whether it was stopped.
    pub fn is_stopped(&self) -> bool {
        self.0.lock().stopped
    }

    /// Waits for `long`, or until it is stopped, and says whether it was.
    pub fn is_stopped_within(&self, long: Duration) -> bool {
        let state = self.0.lock();
        let waited = self
            .0
            .changed
            .wait_timeout_while(state, long, |state| !state.stopped);
        waited.unwrap_or_else(PoisonError::into_inner).0.stopped
    }
}

/// Fails if `stopping` was stopped. Its host waits for nobody now.
pub fn check(stopping: &mut Stopping) -> Result<(), JoinError> {
    stopping.0.enter(At::Between)
}

/// The host waits for a leader over `stream`, which stopping it shuts. The outer error says that it was stopped before.
pub fn waits_over(
    stopping: &mut Stopping,
    stream: &TcpStream,
) -> Result<io::Result<()>, JoinError> {
    match stream.try_clone() {
        Ok(stream) => stopping.0.enter(At::Waiting(stream)).map(Ok),
        Err(error) => Ok(Err(error)),
    }
}

/// The host is in `start`, which stopping it loses. Loses it at once if it was stopped before.
pub fn is_in(stopping: &mut Stopping, start: &Start) -> Result<(), JoinError> {
    let entered = stopping.0.enter(At::Started(start.handle()));
    entered.inspect_err(|stopped| {
        start.abort(&stopped.to_string());
    })
}

impl Stopper {
    /// Ends what the host is at. If it waits for a leader, it waits no longer; if it is in a start, that is lost, on every host, which hear that this
    /// one was stopped. It joins no other leader. Does nothing to one that was stopped before, or has gone.
    ///
    /// It tells the start's hosts, for which it waits a moment, but not for this host to have let go of anything.
    pub fn stop(&self) {
        let mut state = self.0.lock();
        state.stopped = true;
        let at = mem::take(&mut state.at);
        drop(state);
        self.0.changed.notify_all();

        match at {
            At::Between => {}
            At::Waiting(stream) => drop(stream.shutdown(Shutdown::Both)),
            At::Started(start) => {
                start.abort(&JoinError::Stopped.to_string());
            }
        }
    }
}
