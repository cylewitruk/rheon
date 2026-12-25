//! How two hosts of a start get a connection of their own.

use std::{
    io::{self, Read},
    net::{SocketAddr, TcpStream},
    sync::Arc,
    time::{Duration, Instant},
};

use super::{
    JoinError, Result, door,
    state::{Shared, State},
    wire::{self, Meeting, Message, Within},
};

/// How often whoever waits at the other host's door looks for an answer.
const LOOKS: Duration = Duration::from_millis(2);

/// How often one that isn't answered at all looks whether it is still wanted.
const CONNECTS: Duration = Duration::from_secs(1);

/// How hosts of a start meet: two that both ask for a stream by the same name get the ends of one connection.
#[derive(Clone)]
pub struct Meets {
    shared: Arc<Shared>,
}

/// How the hosts of the start that `shared` is of meet.
pub const fn among(shared: Arc<Shared>) -> Meets {
    Meets { shared }
}

impl Meets {
    /// A connection to `host`, for `network`, called `name`, which `host` asks for by the same names, before or after: both wait for each other
    /// until `until`. Nothing but the start's own hosts gets it, and nothing of this module's goes over it once it is given.
    ///
    /// Of two hosts, the one that comes first among the start's [hosts](super::Start::hosts) is met where it listens. So the leader is always
    /// met at its one address, and two others meet without it.
    pub fn stream(
        &self,
        network: &str,
        host: &str,
        name: &str,
        until: Instant,
    ) -> Result<TcpStream> {
        let state = self.shared.lock();
        self.check(&state)?;
        let start = state.start.as_ref();
        let start = start.ok_or_else(|| JoinError::Unknown(host.to_owned()))?;
        let place = |name: &str| start.hosts.iter().position(|place| place.name == name);
        let (own, other) = (place(&self.shared.own), place(host));
        let (Some(own), Some(other)) = (own, other.filter(|other| Some(*other) != own)) else {
            return Err(JoinError::Unknown(host.to_owned()));
        };

        let meeting = |from: &str, to: &str| Meeting {
            start: start.number,
            network: network.to_owned(),
            from: from.to_owned(),
            to: to.to_owned(),
            name: name.to_owned(),
        };
        if own < other {
            let meeting = meeting(host, &self.shared.own);
            drop(state);
            return self.receive(&meeting, until);
        }
        let meeting = meeting(&self.shared.own, host);
        let at = start.hosts[other].at;
        drop(state);
        let at = at.ok_or_else(|| JoinError::Unknown(host.to_owned()))?;
        let met = self.go(at, meeting, until);
        // A start that has ended is why, whatever came of this.
        met.map_err(|error| self.check(&self.shared.lock()).err().unwrap_or(error))
    }

    /// Fails if the start is lost, or this host is done with it.
    fn check(&self, state: &State) -> Result<()> {
        if state.over && state.lost.is_none() {
            return Err(JoinError::Done(self.shared.own.clone()));
        }
        state.lost.clone().map_or(Ok(()), Err)
    }

    /// Nobody meets here any more: it stops listening, and whoever came and wasn't asked for is refused. The start goes on.
    pub fn close(&self) {
        for (meeting, stream) in self.shared.shut() {
            door::dismiss(&stream, &Message::Refuses(unexpected(&meeting)));
        }
    }

    /// Waits for the other host to come, and lets it know that it is expected.
    fn receive(&self, meeting: &Meeting, until: Instant) -> Result<TcpStream> {
        let late = || JoinError::Late(format!("host {}, to meet here", meeting.from));
        let mut state = self.shared.lock();
        let stream = loop {
            self.check(&state)?;
            if let Some(stream) = state.arrived.remove(meeting) {
                break stream;
            }
            if state.shut {
                return Err(late());
            }
            state = self.shared.wait(state, Some(until)).ok_or_else(late)?;
        };
        drop(state);
        let stream_by = &mut Within {
            stream: &stream,
            until,
        };
        let met = wire::write(stream_by, &Message::Met).and_then(|()| handed_over(stream));
        met.map_err(|source| gone(&meeting.from, source))
    }

    /// Goes to the other host, at `at`, and waits until it is expected there.
    fn go(&self, at: SocketAddr, meeting: Meeting, until: Instant) -> Result<TcpStream> {
        let host = meeting.to.clone();
        let answered = self.connect(at, until).and_then(|stream| {
            stream.set_nodelay(true)?;
            let within = &mut Within {
                stream: &stream,
                until,
            };
            wire::open(within, &Message::Meets(meeting))?;
            // It looks up while it waits, which a deadline on the socket isn't for: one that has passed may leave it of no use.
            stream.set_nonblocking(true)?;
            let answer = wire::read(&mut Watching {
                stream: &stream,
                meets: self,
                until,
            })?;
            Ok((stream, answer))
        });
        match answered {
            Ok((stream, Message::Met)) => handed_over(stream).map_err(|source| gone(&host, source)),
            Ok((_, Message::Refuses(why))) => Err(JoinError::Refused(why)),
            Ok((_, Message::Fails { host, why })) => Err(JoinError::Failed { host, why }),
            Ok(_) => Err(JoinError::Foreign(host)),
            Err(error) if error.kind() == io::ErrorKind::TimedOut => {
                Err(JoinError::Late(format!("host {host}, to be met there")))
            }
            Err(source) => Err(gone(&host, source)),
        }
    }

    /// Connects to `at` by `until`, looking now and then whether that is still wanted.
    fn connect(&self, at: SocketAddr, until: Instant) -> io::Result<TcpStream> {
        loop {
            let left = until.saturating_duration_since(Instant::now());
            if left.is_zero() || self.check(&self.shared.lock()).is_err() {
                return Err(io::ErrorKind::TimedOut.into());
            }
            match TcpStream::connect_timeout(&at, left.min(CONNECTS)) {
                Err(error) if error.kind() == io::ErrorKind::TimedOut => {}
                connected => return connected,
            }
        }
    }
}

fn gone(host: &str, source: io::Error) -> JoinError {
    JoinError::Gone {
        host: host.to_owned(),
        source: Arc::new(source),
    }
}

fn unexpected(meeting: &Meeting) -> String {
    let Meeting { network, name, .. } = meeting;
    format!("nobody there expected {name} for {network}")
}

/// `stream` as its new owner gets it: it blocks, without a deadline.
fn handed_over(stream: TcpStream) -> io::Result<TcpStream> {
    stream.set_nonblocking(false)?;
    stream.set_nodelay(true)?;
    stream.set_read_timeout(None)?;
    stream.set_write_timeout(None)?;
    Ok(stream)
}

/// Reads a stream that doesn't block, until a deadline, or its start has ended.
struct Watching<'a> {
    stream: &'a TcpStream,
    meets: &'a Meets,
    until: Instant,
}

impl Read for Watching<'_> {
    fn read(&mut self, into: &mut [u8]) -> io::Result<usize> {
        loop {
            match self.stream.read(into) {
                Err(error) if error.kind() == io::ErrorKind::WouldBlock => {}
                read => return read,
            }
            let state = self.meets.shared.lock();
            let soon = self.until.min(Instant::now() + LOOKS);
            if Instant::now() >= self.until || self.meets.check(&state).is_err() {
                return Err(io::ErrorKind::TimedOut.into());
            }
            drop(self.meets.shared.wait(state, Some(soon)));
        }
    }
}

/// Somebody came over `stream` for `meeting`: kept until it is asked for, or refused if it isn't of this start. It may be here before this
/// host has heard that the start has begun.
pub fn arrive(meeting: Meeting, stream: TcpStream, shared: &Shared) {
    let silent = shared.patience.silent;
    let until = Instant::now() + silent;
    let mut state = shared.lock();
    while state.start.is_none() && !state.shut {
        let Some(woken) = shared.wait(state, Some(until)) else {
            return door::refuse(&stream, "no start has begun there".to_owned(), silent);
        };
        state = woken;
    }

    let start = state.start.as_ref().filter(|_| !state.shut);
    let refused = start.map_or_else(
        || Some(unexpected(&meeting)),
        |start| {
            let place = |name: &str| start.hosts.iter().position(|place| place.name == name);
            // Only one that comes after this host among the start's goes to meet it.
            let comes = place(&meeting.from).zip(place(&shared.own));
            let own = meeting.to == shared.own && comes.is_some_and(|(from, own)| from > own);
            if start.number != meeting.start {
                Some("that is another start's".to_owned())
            } else if !own || state.arrived.contains_key(&meeting) {
                Some(unexpected(&meeting))
            } else {
                None
            }
        },
    );
    if let Some(why) = refused {
        drop(state);
        return door::refuse(&stream, why, silent);
    }
    state.arrived.insert(meeting, stream);
    drop(state);
    shared.changed();
}
