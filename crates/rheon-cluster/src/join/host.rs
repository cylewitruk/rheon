//! Every other host's side of joining.

use std::{
    io,
    net::{TcpListener, TcpStream, ToSocketAddrs as _},
    sync::Arc,
    thread,
    time::{Duration, Instant},
};

use serde_json::Value;

use crate::description::Host;

use super::{
    JoinError, Result, Start,
    connection::Connection,
    door, start,
    state::{Patience, Peer, Shared},
    wire::{self, Joins, Message, Starts, Within},
};

/// How long it waits before it looks for a leader again.
const AGAIN: Duration = Duration::from_millis(100);

/// How long connecting may take before it tries again.
const CONNECTS: Duration = Duration::from_secs(5);

/// Where a host joins its leader.
///
/// ```no_run
/// use rheon_cluster::join::Join;
/// use rheon_cluster::Host;
///
/// let shelf = Host::local("shelf");
/// let start = Join::to("192.168.1.10:7000").start(&shelf.description()?, &"what it can do".into(), None)?;
/// println!("start {}, led by {}", start.number(), start.leader());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Debug)]
pub struct Join {
    to: String,
    patience: Patience,
}

impl Join {
    /// The leader at `address`, which it listens at.
    pub fn to(address: impl Into<String>) -> Self {
        Self {
            to: address.into(),
            patience: Patience::default(),
        }
    }

    /// With `patience`, which every host of the start has to have.
    #[must_use]
    pub const fn patience(mut self, patience: Patience) -> Self {
        self.patience = patience;
        self
    }

    /// Joins as `own`, which also `says` something of itself, and waits for the start to begin, until `until` if given. A leader that isn't
    /// there yet is waited for, and so is the next if one goes or gives up before that. Fails if the leader wants nothing of this host.
    pub fn start(&self, own: &Host, says: &Value, until: Option<Instant>) -> Result<Start> {
        loop {
            let failed = match self.connect(until) {
                Ok(stream) => match self.wait(stream, own, says, until)? {
                    Ok(start) => return Ok(start),
                    Err(error) => error,
                },
                Err(error) => error,
            };
            if until.is_some_and(|until| Instant::now() + AGAIN >= until) {
                return Err(JoinError::Unanswered {
                    at: self.to.clone(),
                    source: Arc::new(failed),
                });
            }
            thread::sleep(AGAIN);
        }
    }

    /// Connects to the first of the leader's addresses that answers, by `until`, if given.
    fn connect(&self, until: Option<Instant>) -> io::Result<TcpStream> {
        let mut failed = io::Error::new(io::ErrorKind::NotFound, "no such address");
        for at in self.to.to_socket_addrs()? {
            let left = until.map(|until| until.saturating_duration_since(Instant::now()));
            let left = left.map_or(CONNECTS, |left| left.min(CONNECTS));
            if left.is_zero() {
                break;
            }
            match TcpStream::connect_timeout(&at, left) {
                Ok(stream) => return Ok(stream),
                Err(error) => failed = error,
            }
        }
        Err(failed)
    }

    /// Joins over `stream`, and waits. What the inner error says is why this leader goes no further, so that the next is waited for.
    fn wait(
        &self,
        stream: TcpStream,
        own: &Host,
        says: &Value,
        until: Option<Instant>,
    ) -> Result<io::Result<Start>> {
        let at = match stream.peer_addr() {
            Ok(at) => at,
            Err(error) => return Ok(Err(error)),
        };
        let shared = Shared::new(own.name.clone(), self.patience);
        let by = || {
            let silent = Instant::now() + self.patience.silent;
            until.map_or(silent, |until| until.min(silent))
        };
        let joined = joins(&stream, own, says, (&shared, by()));
        let begun = joined.and_then(|connection| Ok((connection, begins(&stream, by, until)?)));
        let (connection, starts) = match begun {
            Ok((connection, Ok(starts))) => (connection, starts),
            Ok((_, Err(refused))) => {
                shared.end();
                return Err(refused);
            }
            Err(error) => {
                shared.end();
                return Ok(Err(error));
            }
        };

        let Some(leader) = starts.hosts.first().map(|place| place.name.clone()) else {
            shared.end();
            return Err(JoinError::Foreign(self.to.clone()));
        };
        let mut state = shared.lock();
        let peer = Peer::new(connection, None);
        state.peers.insert(leader.clone(), peer);
        let mut starts = starts;
        // The leader is met where it was joined.
        starts.hosts[0].at = Some(at);
        state.start = Some(starts);
        drop(state);
        shared.changed();

        let hears = Arc::clone(&shared);
        let listener = thread::Builder::new().name("rheon-join listener".into());
        let start = start::begun(shared);
        if let Err(error) = listener.spawn(move || hears.hear(&leader, stream)) {
            let failed = JoinError::Thread(Arc::new(error));
            start.abort(&failed.to_string());
            return Err(failed);
        }
        Ok(Ok(start))
    }
}

/// Says over `stream` who joins, by `until`, and listens where it does for those who are to meet it.
fn joins(
    stream: &TcpStream,
    own: &Host,
    says: &Value,
    (shared, until): (&Arc<Shared>, Instant),
) -> io::Result<Connection> {
    let mut here = stream.local_addr()?;
    here.set_port(0);
    let listener = TcpListener::bind(here)?;
    let joins = Message::Joins(Joins {
        host: own.clone(),
        says: says.clone(),
        port: listener.local_addr()?.port(),
    });
    door::keep(listener, Arc::clone(shared), false)?;
    wire::open(&mut Within { stream, until }, &joins)?;
    Connection::new(stream, shared.patience)
}

/// Waits for the start to begin, until `until` if given, each message coming by what `by` then says. The inner error is for good; the outer one
/// says that the leader goes no further.
fn begins(
    stream: &TcpStream,
    by: impl Fn() -> Instant,
    until: Option<Instant>,
) -> io::Result<Result<Starts>> {
    loop {
        let message = wire::read(&mut Within {
            stream,
            until: by(),
        });
        if until.is_some_and(|until| Instant::now() >= until) {
            return Ok(Err(JoinError::Late("the start".into())));
        }
        match message? {
            Message::Starts(starts) => return Ok(Ok(starts)),
            Message::Refuses(why) => return Ok(Err(JoinError::Refused(why))),
            Message::Fails { host, why } => {
                let failed = JoinError::Failed { host, why };
                return Err(io::Error::other(failed));
            }
            // The leader is there, and waits for others.
            Message::Lives => {}
            _ => return Ok(Err(JoinError::Foreign("the leader".into()))),
        }
    }
}
