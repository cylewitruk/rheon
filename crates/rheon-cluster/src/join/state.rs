//! What a host knows of a start: who is connected, what they said, and whether something failed. Its threads and callers share it.

use std::{
    collections::{BTreeMap, HashMap, VecDeque},
    io, mem,
    net::{SocketAddr, TcpStream},
    sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError},
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use serde_json::Value;

use crate::description::Host;

use super::{
    JoinError,
    connection::Connection,
    door, error,
    wire::{self, Meeting, Message, Starts},
};

/// How often hosts say that they are there, and how long one may say nothing. Every host of a start has the same.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Patience {
    /// A host says so this often: every second unless said otherwise.
    pub every: Duration,
    /// One that has said nothing for this long is lost: ten seconds.
    pub silent: Duration,
}

impl Default for Patience {
    fn default() -> Self {
        Self {
            every: Duration::from_secs(1),
            silent: Duration::from_secs(10),
        }
    }
}

/// What this host shares with its threads.
pub struct Shared {
    /// This host's name.
    pub own: String,
    pub patience: Patience,
    state: Mutex<State>,
    /// Anything of the state did.
    changed: Condvar,
    /// The thread that has the listener, until it is waited for.
    pub door: Mutex<Option<JoinHandle<()>>>,
}

/// How far this host's start is.
#[derive(Default)]
pub struct State {
    /// The start, once it has begun.
    pub start: Option<Starts>,
    /// The hosts that this one is connected to: on the leader all of them, elsewhere the leader.
    pub peers: BTreeMap<String, Peer>,
    /// Why the start is lost, if it is.
    pub lost: Option<JoinError>,
    /// This host is done with the start.
    pub ended: bool,
    /// Nothing more is taken from anybody.
    pub over: bool,
    /// Nobody is met here any more.
    pub shut: bool,
    /// Those that came to meet this host, until they are asked for.
    pub arrived: HashMap<Meeting, TcpStream>,
}

/// A host that this one is connected to.
pub struct Peer {
    pub connection: Arc<Connection>,
    /// What it said as it joined, on the leader.
    pub joined: Option<Joined>,
    /// What it told since, and nobody has heard.
    pub told: VecDeque<Value>,
    /// It is done with the start.
    pub ended: bool,
}

/// What a host said as it joined.
pub struct Joined {
    pub host: Host,
    pub says: Value,
    /// Where others meet it.
    pub at: SocketAddr,
}

impl Peer {
    pub fn new(connection: Connection, joined: Option<Joined>) -> Self {
        Self {
            connection: Arc::new(connection),
            joined,
            told: VecDeque::new(),
            ended: false,
        }
    }
}

impl Shared {
    pub fn new(own: String, patience: Patience) -> Arc<Self> {
        Arc::new(Self {
            own,
            patience,
            state: Mutex::default(),
            changed: Condvar::new(),
            door: Mutex::default(),
        })
    }

    pub fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Wakes whoever waits for the state to change.
    pub fn changed(&self) {
        self.changed.notify_all();
    }

    /// Waits for the state to change, or for `until` to pass, if given: none if it has.
    pub fn wait<'a>(
        &self,
        state: MutexGuard<'a, State>,
        until: Option<Instant>,
    ) -> Option<MutexGuard<'a, State>> {
        let Some(until) = until else {
            let woken = self.changed.wait(state);
            return Some(woken.unwrap_or_else(PoisonError::into_inner));
        };
        let left = until.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return None;
        }
        let woken = self.changed.wait_timeout(state, left);
        Some(woken.unwrap_or_else(PoisonError::into_inner).0)
    }

    /// Loses the start for `error`, unless it was lost or over before, and tells every host that this one is connected to, but the one that it
    /// was heard from. Whether it is this that it was lost for.
    pub fn fail(&self, error: JoinError, from: Option<&str>) -> bool {
        let mut state = self.lock();
        if state.lost.is_some() || state.over {
            return false;
        }
        let (host, why) = error::told(&error, &self.own);
        state.lost = Some(error);
        state.shut = true;
        let arrived = mem::take(&mut state.arrived);
        let others = state.peers.iter();
        let others = others.filter(|(name, _)| Some(name.as_str()) != from);
        let others: Vec<_> = others
            .map(|(_, peer)| Arc::clone(&peer.connection))
            .collect();
        drop(state);
        self.changed();

        let fails = &Message::Fails { host, why };
        say_last(&others, fails);
        for stream in arrived.into_values() {
            door::dismiss(&stream, fails);
        }
        true
    }

    /// Meets nobody here any more, and gives those that came and weren't asked for. The listener is let go of.
    pub fn shut(&self) -> HashMap<Meeting, TcpStream> {
        let mut state = self.lock();
        state.shut = true;
        let arrived = mem::take(&mut state.arrived);
        drop(state);
        self.changed();

        // It waits for nothing but this. Held meanwhile, so that whoever else shuts it waits too.
        let mut door = self.door.lock().unwrap_or_else(PoisonError::into_inner);
        drop(door.take().map(JoinHandle::join));
        drop(door);
        arrived
    }

    /// Takes nothing more from anybody, and lets go of every connection.
    pub fn end(&self) {
        let mut state = self.lock();
        state.over = true;
        let peers = mem::take(&mut state.peers);
        drop(state);
        drop((peers, self.shut()));
    }

    /// Hears what `peer` says over `stream`, until it goes.
    pub fn hear(&self, peer: &str, mut stream: TcpStream) {
        // Whatever it was before.
        if let Err(error) = stream.set_read_timeout(Some(self.patience.silent)) {
            return self.gone(peer, error);
        }
        loop {
            let message = match wire::read(&mut stream) {
                Ok(message) => message,
                Err(error) => return self.gone(peer, error),
            };
            match message {
                Message::Lives => {}
                Message::Tells(told) => self.of(peer, |peer| peer.told.push_back(told)),
                Message::Ends => self.of(peer, |peer| peer.ended = true),
                Message::Fails { host, why } => {
                    self.fail(JoinError::Failed { host, why }, Some(peer));
                }
                _ => {
                    self.fail(JoinError::Foreign(peer.to_owned()), None);
                }
            }
        }
    }

    /// Does `with` the peer called `name`, if this host is still connected to it.
    fn of(&self, name: &str, with: impl FnOnce(&mut Peer)) {
        if let Some(peer) = self.lock().peers.get_mut(name) {
            with(peer);
        }
        self.changed();
    }

    /// The connection to `name` has ended with `error`. Before a start that host just isn't there any more.
    fn gone(&self, name: &str, error: io::Error) {
        let mut state = self.lock();
        let done = state.ended;
        let Some(peer) = state.peers.get(name) else {
            return;
        };
        // Nothing that is still said gets there, and the other end hears that this one has heard it out.
        peer.connection.close();
        if done && peer.ended {
            return;
        }
        if state.start.is_none() {
            let gone = state.peers.remove(name);
            drop(state);
            self.changed();
            return drop(gone);
        }
        drop(state);

        let host = name.to_owned();
        let silent = matches!(
            error.kind(),
            io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
        );
        let error = if silent {
            let after = self.patience.silent;
            JoinError::Silent { host, after }
        } else {
            let source = Arc::new(error);
            JoinError::Gone { host, source }
        };
        self.fail(error, Some(name));
    }
}

/// Says `message` over each of `connections`, and nothing more: at the same time, so that one that is held up holds up no other.
pub fn say_last(connections: &[Arc<Connection>], message: &Message) {
    thread::scope(|scope| {
        for connection in connections {
            let says = move || connection.say_last(message);
            if thread::Builder::new().spawn_scoped(scope, says).is_err() {
                connection.say_last(message);
            }
        }
    });
}
