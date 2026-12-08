//! Both ends of a link in one process, by channels, copying bytes. Dropping the serving end fails the requests that wait.

#![forbid(unsafe_code)]

use std::{
    sync::{
        Mutex, PoisonError,
        mpsc::{self, Receiver, RecvTimeoutError, Sender},
    },
    time::Instant,
};

use rheon_core::{Error, Result};

/// What a requester sends.
enum Message {
    Request(Incoming),
    Stop,
}

/// A request in one process, and where its reply goes.
#[derive(Debug)]
pub struct Incoming {
    tag: u64,
    bytes: Vec<u8>,
    reply: Sender<std::result::Result<Vec<u8>, String>>,
}

/// The requester's end.
pub struct Requester {
    to: Mutex<Sender<Message>>,
}

/// The serving end.
pub struct Server {
    from: Mutex<Receiver<Message>>,
}

/// A request that was sent: where its reply comes.
#[derive(Debug)]
pub struct Ticket(Receiver<std::result::Result<Vec<u8>, String>>);

/// A link: its requester's end, and its serving end.
pub fn link() -> (Requester, Server) {
    let (to, from) = mpsc::channel();
    (
        Requester { to: Mutex::new(to) },
        Server {
            from: Mutex::new(from),
        },
    )
}

/// A reply that won't come: the request was dropped unanswered, or the peer stopped.
fn stopped() -> Error {
    Error::Backend("the peer has stopped".into())
}

/// The peer is gone for good: no request reaches it again.
fn gone() -> Error {
    Error::Lost("the peer has stopped".into())
}

fn late() -> Error {
    Error::Backend("a link's deadline passed".into())
}

impl rheon_transport::Requests for Requester {
    type Ticket = Ticket;

    fn submit(
        &self,
        tag: u64,
        request: &[u8],
        _reply: usize,
        _until: Option<Instant>,
    ) -> Result<Ticket> {
        let (reply, ticket) = mpsc::channel();
        let message = Message::Request(Incoming {
            tag,
            bytes: request.to_vec(),
            reply,
        });
        let to = self.to.lock().unwrap_or_else(PoisonError::into_inner);
        to.send(message).map_err(|_| gone())?;
        Ok(Ticket(ticket))
    }

    fn wait(&self, ticket: Ticket, into: &mut [u8], until: Option<Instant>) -> Result<usize> {
        let reply = match until {
            Some(until) => ticket
                .0
                .recv_timeout(until.saturating_duration_since(Instant::now()))
                .map_err(|e| match e {
                    RecvTimeoutError::Timeout => late(),
                    RecvTimeoutError::Disconnected => stopped(),
                })?,
            None => ticket.0.recv().map_err(|_| stopped())?,
        };
        let reply = reply.map_err(Error::Backend)?;
        let (got, room) = (reply.len(), into.len());
        let to = (into.get_mut(..got))
            .ok_or_else(|| Error::Shape(format!("a reply of {got} bytes into {room}")))?;
        to.copy_from_slice(&reply);
        Ok(reply.len())
    }

    fn stop(&self) -> Result<()> {
        let to = self.to.lock().unwrap_or_else(PoisonError::into_inner);
        // A peer that is gone has stopped already.
        drop(to.send(Message::Stop));
        Ok(())
    }
}

impl rheon_transport::Request for Incoming {
    fn tag(&self) -> u64 {
        self.tag
    }

    fn bytes(&self) -> &[u8] {
        &self.bytes
    }
}

impl rheon_transport::Serves for Server {
    type Request = Incoming;

    fn next(&self, until: Option<Instant>) -> Result<Option<Incoming>> {
        let from = self.from.lock().unwrap_or_else(PoisonError::into_inner);
        let message = match until {
            Some(until) => {
                match from.recv_timeout(until.saturating_duration_since(Instant::now())) {
                    Ok(message) => message,
                    Err(RecvTimeoutError::Timeout) => return Err(late()),
                    Err(RecvTimeoutError::Disconnected) => return Ok(None),
                }
            }
            None => match from.recv() {
                Ok(message) => message,
                Err(_) => return Ok(None),
            },
        };
        Ok(match message {
            Message::Request(request) => Some(request),
            Message::Stop => None,
        })
    }

    // A reply that nobody waits for any more is dropped: the requester gave up on that one, not on the link.
    fn reply(&self, request: Incoming, reply: &[u8]) -> Result<()> {
        drop(request.reply.send(Ok(reply.to_vec())));
        Ok(())
    }

    fn fail(&self, request: Incoming, why: &str) -> Result<()> {
        drop(request.reply.send(Err(why.into())));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::{assert_matches, thread};

    use rheon_transport::{Request as _, Requests as _, Serves as _};

    use super::*;

    #[test]
    fn requests_get_their_replies_and_failures() {
        let (requester, server) = link();
        let serving = thread::spawn(move || {
            while let Some(request) = server.next(None).unwrap() {
                if request.tag() == 2 {
                    server.fail(request, "no").unwrap();
                } else {
                    let reply: Vec<u8> = request.bytes().iter().map(|b| b + 1).collect();
                    server.reply(request, &reply).unwrap();
                }
            }
        });
        let [a, b] = [1, 2].map(|tag| requester.submit(tag, &[1, 2], 2, None).unwrap());
        let mut into = [0; 3];
        assert_eq!(requester.wait(a, &mut into, None).unwrap(), 2);
        assert_eq!(into[..2], [2, 3]);
        assert_matches!(requester.wait(b, &mut into, None), Err(Error::Backend(why)) if why == "no");
        requester.stop().unwrap();
        serving.join().unwrap();
        // The serving end is gone: a request fails, and the link is lost.
        assert_matches!(requester.submit(3, &[], 0, None), Err(Error::Lost(_)));
    }
}
