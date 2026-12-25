//! What goes over a connection. Whoever connects says first what it speaks; then each message is its length, in four bytes, and that much
//! JSON.

use std::{
    io::{self, Read, Write},
    net::{SocketAddr, TcpStream},
    time::{Duration, Instant},
};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::description::Host;

/// What a connection begins with: rheon's name, and the version of what follows.
const OPENING: [u8; 12] = *b"rheon-join/1";

/// Anything that one host tells another.
#[derive(Debug, Deserialize, Serialize)]
pub enum Message {
    /// First, from a host that joins.
    Joins(Joins),
    /// To a host that joined, once everybody is there.
    Starts(Starts),
    /// First, from a host that meets another.
    Meets(Meeting),
    /// The answer to that, once it is expected there. Nothing more of this module's follows.
    Met,
    /// The other end isn't wanted, and why. The last on its connection.
    Refuses(String),
    /// Whatever a start's hosts have to tell each other.
    Tells(Value),
    /// That a host is still there.
    Lives,
    /// That a host has failed, and why. The last on its connection, also to one that came to meet another.
    Fails { host: String, why: String },
    /// That its sender is done with the start.
    Ends,
}

/// A host that joins.
#[derive(Debug, Deserialize, Serialize)]
pub struct Joins {
    pub host: Host,
    /// What else it says of itself.
    pub says: Value,
    /// The port where others meet it.
    pub port: u16,
}

/// A start, as each host is told it.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Starts {
    /// Drawn for it, and compared only for being the same.
    pub number: u64,
    /// Its hosts, the leader first.
    pub hosts: Vec<Place>,
}

/// Where a host is met.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Place {
    pub name: String,
    /// None for the leader, which is met where it was joined.
    pub at: Option<SocketAddr>,
}

/// A connection between two hosts, as both name it.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Deserialize, Serialize)]
pub struct Meeting {
    /// The start's number.
    pub start: u64,
    pub network: String,
    pub from: String,
    pub to: String,
    pub name: String,
}

/// A stream that is read, or written, until a deadline, however much of it has come or gone by then. The stream is of no more use once that
/// has passed.
pub struct Within<'a> {
    pub stream: &'a TcpStream,
    pub until: Instant,
}

impl Within<'_> {
    /// What is left, and never nothing, which a socket takes for no deadline.
    fn left(&self) -> io::Result<Option<Duration>> {
        let left = self.until.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err(io::ErrorKind::TimedOut.into());
        }
        Ok(Some(left.max(Duration::from_millis(1))))
    }
}

impl Read for Within<'_> {
    fn read(&mut self, into: &mut [u8]) -> io::Result<usize> {
        self.stream.set_read_timeout(self.left()?)?;
        self.stream.read(into).map_err(timed_out)
    }
}

impl Write for Within<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.stream.set_write_timeout(self.left()?)?;
        self.stream.write(bytes).map_err(timed_out)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// A socket's deadline that has passed is told in two ways, by the system.
fn timed_out(error: io::Error) -> io::Error {
    match error.kind() {
        io::ErrorKind::WouldBlock => io::ErrorKind::TimedOut.into(),
        _ => error,
    }
}

/// Begins a connection with `message`.
pub fn open(to: &mut impl Write, message: &Message) -> io::Result<()> {
    to.write_all(&OPENING)?;
    write(to, message)
}

/// The first message of a connection that somebody else began: none if it isn't rheon's, or speaks otherwise.
pub fn opened(from: &mut impl Read) -> io::Result<Option<Message>> {
    let mut opening = [0; OPENING.len()];
    from.read_exact(&mut opening)?;
    if opening != OPENING {
        return Ok(None);
    }
    read(from).map(Some)
}

/// Sends `message`, whole.
pub fn write(to: &mut impl Write, message: &Message) -> io::Result<()> {
    // At once, so that a small message is one packet.
    to.write_all(&framed(message)?)
}

/// `message` as it is sent, its length first.
pub fn framed(message: &Message) -> io::Result<Vec<u8>> {
    let mut framed = vec![0; 4];
    serde_json::to_writer(&mut framed, message)?;
    let len = u32::try_from(framed.len() - 4).map_err(io::Error::other)?;
    framed[..4].copy_from_slice(&len.to_le_bytes());
    Ok(framed)
}

/// The next message.
pub fn read(from: &mut impl Read) -> io::Result<Message> {
    let mut len = [0; 4];
    from.read_exact(&mut len)?;
    let len = u64::from(u32::from_le_bytes(len));

    // It takes room as it comes, not as much as its length says.
    let mut json = Vec::new();
    from.take(len).read_to_end(&mut json)?;
    if json.len() as u64 != len {
        return Err(io::ErrorKind::UnexpectedEof.into());
    }
    Ok(serde_json::from_slice(&json)?)
}
