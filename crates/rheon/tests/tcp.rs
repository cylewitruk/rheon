//! A link written from scratch, with what any crate has: over TCP, between two ranks that the builder makes, tuned by values of its own.
//! They give one rank's tokens and log probabilities; and whichever end goes away, and when, the other one ends soon, saying so.

#![cfg(unix)]

use std::{
    collections::HashMap,
    io::{self, Read as _, Write as _},
    net::{Shutdown, SocketAddr, TcpListener, TcpStream},
    path::Path,
    sync::{
        Arc, Mutex, MutexGuard, OnceLock, PoisonError,
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc::{self, Receiver, RecvTimeoutError, Sender},
    },
    thread,
    time::{Duration, Instant},
};

use rheon::{
    Backend, Dense, Engine, Error, Result,
    builder::{
        BuildError, BuildResult, LinkedExperts, MakeRequesting, MakeServing, Requesting, Served,
        ServedExperts, ServingLink,
        link::MakeLink,
        network::{Among, Shares},
        placement::HelperShare,
    },
    cpu,
    error::Cause,
    family::Tensors,
    parallel_expert::Copied,
    safetensors::Checkpoint,
    testing::{MadeUpRouted, cores, picks, slots, worker},
    transport::{Request, Requests, Serves, TransportError, testing},
};

use rheon_core::{DType, ExpertCatalog, Set, TensorDesc, TensorFile};
use rheon_layers::{
    ffn::{SwigluArithmetic, SwigluParams},
    moe::{Own, Swiglu},
};

/// A test TCP frame or connection could not be used.
#[derive(Debug, thiserror::Error)]
pub enum FrameError {
    /// Message too long.
    #[error("a message of {len} bytes, of at most {limit}")]
    Message {
        /// Requested length.
        len: usize,
        /// Upper bound.
        limit: usize,
    },
    /// Reply too long.
    #[error("a reply of {got} bytes into {room}")]
    Reply {
        /// Observed value.
        got: usize,
        /// Bytes available in the reply buffer.
        room: usize,
    },
    /// Disconnected peer.
    #[error("the other end has gone")]
    Gone,
    /// Aborted at this end.
    #[error("{0}")]
    Aborted(String),
    /// Request tag missing.
    #[error("a request without a tag")]
    Tag,
    /// Accept timeout.
    #[error("nobody connected")]
    Accept,
    /// Unexpected end of stream.
    #[error("no stop came: {source}")]
    Stop {
        /// Original failure.
        source: io::Error,
    },
    /// Invalid message type or length.
    #[error("not a message")]
    Invalid,
}

/// How an end of a link over TCP is tuned.
#[derive(Clone, Copy, Debug)]
struct Tuned {
    /// How long it waits for the other end at first.
    patience: Duration,
    /// The most bytes of a message.
    most: usize,
    /// For a test: after how many uses its connection goes away, as a host that stops would.
    dies: Option<usize>,
}

impl Default for Tuned {
    fn default() -> Self {
        Self {
            patience: Duration::from_secs(5),
            most: 1 << 20,
            dies: None,
        }
    }
}

/// What a message is. A request, with its tag before its bytes, is answered by a reply or why there is none, under its number.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Request = 0,
    Reply = 1,
    Failed = 2,
    Stop = 3,
}

/// A message: what it is, its number, and its bytes.
type Message = (Kind, u64, Vec<u8>);

/// Bytes before a message's own: its kind, its number and how many there are.
const HEAD: usize = 17;

fn lock<T>(of: &Mutex<T>) -> MutexGuard<'_, T> {
    of.lock().unwrap_or_else(PoisonError::into_inner)
}

fn lost(why: impl std::error::Error + Send + Sync + 'static) -> Error {
    Error::link_lost(why)
}

/// Why a connection is lost: this end aborted it for a reason, or the other went without a word, which has none.
type Ended = Arc<OnceLock<Option<String>>>;

/// One end's connection: whoever holds it sends whole messages. It ends with the link.
struct Connection {
    stream: Mutex<TcpStream>,
    /// The same, to end it while somebody sends.
    ends: TcpStream,
    /// Why it is lost, if it is, first.
    ended: Ended,
    most: usize,
    /// For a test: after how many uses it goes away, as a host that stops would, and how many there were.
    dies: Option<usize>,
    uses: AtomicUsize,
}

impl Connection {
    /// Makes `stream` one, and hands each message that comes to `took`, and why there are no more, on a thread of its own, which says in
    /// `ended` if that is a loss.
    fn new(
        stream: TcpStream,
        Tuned { most, dies, .. }: Tuned,
        ended: Ended,
        mut took: impl FnMut(io::Result<Message>) + Send + 'static,
    ) -> Result<Arc<Self>> {
        stream.set_nodelay(true)?;
        let (mut from, ends) = (stream.try_clone()?, stream.try_clone()?);
        thread::spawn(move || {
            loop {
                let message = receive(&mut from, most);
                let ended = message.is_err();
                took(message);
                if ended {
                    return;
                }
            }
        });
        Ok(Arc::new(Self {
            stream: Mutex::new(stream),
            ends,
            ended,
            most,
            dies,
            uses: AtomicUsize::new(0),
        }))
    }

    /// Sends a message of `bytes`, those of `parts` one after another.
    fn send(&self, kind: Kind, number: u64, parts: &[&[u8]]) -> Result<()> {
        // What is known to be lost takes nothing more, though the socket might.
        self.lost().map_or(Ok(()), Err)?;
        let len: usize = parts.iter().map(|part| part.len()).sum();
        if len > self.most {
            return Err(Error::mismatch(FrameError::Message {
                len,
                limit: self.most,
            }));
        }
        let mut message = Vec::with_capacity(HEAD + len);
        message.push(kind as u8);
        message.extend(number.to_le_bytes());
        message.extend((len as u64).to_le_bytes());
        message.extend(parts.concat());
        lock(&self.stream).write_all(&message).map_err(lost)
    }

    /// Counts a use, and goes away if it is time.
    fn used(&self) {
        if Some(self.uses.fetch_add(1, Ordering::Relaxed)) == self.dies {
            self.end();
        }
    }

    fn end(&self) {
        // It may have ended already.
        drop(self.ends.shutdown(Shutdown::Both));
    }

    /// The other end hears that it was lost, and not why.
    fn abort(&self, why: &str) {
        drop(self.ended.set(Some(why.to_owned())));
        self.end();
    }

    /// Why nothing more comes.
    fn gone(&self) -> Error {
        let why = self.ended.get().cloned().flatten();
        lost(why.map_or(FrameError::Gone, FrameError::Aborted))
    }

    fn lost(&self) -> Option<Error> {
        self.ended.get().map(|_| self.gone())
    }
}

/// The next message, of at most `most` bytes.
fn receive(from: &mut TcpStream, most: usize) -> io::Result<Message> {
    let mut head = [0; HEAD];
    from.read_exact(&mut head)?;
    let kinds = [Kind::Request, Kind::Reply, Kind::Failed, Kind::Stop];
    let word = |at: usize| u64::from_le_bytes(head[at..at + 8].try_into().unwrap());
    let len = usize::try_from(word(9)).ok().filter(|len| *len <= most);
    let (Some(kind), Some(len)) = (kinds.get(usize::from(head[0])), len) else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            FrameError::Invalid,
        ));
    };
    let mut bytes = vec![0; len];
    from.read_exact(&mut bytes)?;
    Ok((*kind, word(1), bytes))
}

/// What comes for a request: a reply, or why there is none.
type Answer = Result<Vec<u8>, String>;

/// Who waits for which number, until no more answers come.
type Waiting = Arc<Mutex<Option<HashMap<u64, Sender<Answer>>>>>;

/// The end that asks.
struct Asks {
    connection: Arc<Connection>,
    waiting: Waiting,
    next: AtomicUsize,
    /// Held by whoever sends, which may wait for the wire: whoever claims a reply doesn't need it.
    sending: Mutex<()>,
    /// Set while nothing else sends.
    stopped: Arc<AtomicBool>,
}

/// A request sent.
struct Ticket(Receiver<Answer>);

impl Requests for Asks {
    type Ticket = Ticket;

    fn submit(&self, tag: u64, request: &[u8], _: usize, _: Option<Instant>) -> Result<Ticket> {
        let number = self.next.fetch_add(1, Ordering::Relaxed) as u64;
        let (answer, ticket) = mpsc::channel();
        let _sending = lock(&self.sending);
        match lock(&self.waiting).as_mut() {
            None => return Err(self.connection.gone()),
            Some(_) if self.stopped.load(Ordering::Relaxed) => {
                return Err(TransportError::Stopped.into());
            }
            Some(waiting) => drop(waiting.insert(number, answer)),
        }
        let sent = [&tag.to_le_bytes(), request];
        if let Err(error) = self.connection.send(Kind::Request, number, &sent) {
            // Nobody waits for it.
            if let Some(waiting) = lock(&self.waiting).as_mut() {
                waiting.remove(&number);
            }
            return Err(error);
        }
        self.connection.used();
        Ok(Ticket(ticket))
    }

    fn wait(
        &self,
        Ticket(ticket): Ticket,
        into: &mut [u8],
        until: Option<Instant>,
    ) -> Result<usize> {
        let gone = || self.connection.gone();
        let answer = match until {
            None => ticket.recv().map_err(|_| gone())?,
            Some(until) => ticket
                .recv_timeout(until.saturating_duration_since(Instant::now()))
                .map_err(|error| match error {
                    RecvTimeoutError::Timeout => TransportError::Deadline(Cause::new(error)).into(),
                    RecvTimeoutError::Disconnected => gone(),
                })?,
        };
        let reply = answer.map_err(TransportError::Rejected)?;
        let (got, room) = (reply.len(), into.len());
        let to = into.get_mut(..got);
        to.ok_or_else(|| Error::mismatch(FrameError::Reply { got, room }))?
            .copy_from_slice(&reply);
        Ok(got)
    }

    fn stop(&self, _: Option<Instant>) -> Result<()> {
        let _sending = lock(&self.sending);
        if !self.stopped.swap(true, Ordering::Relaxed) {
            // One that has gone has stopped.
            drop(self.connection.send(Kind::Stop, 0, &[]));
        }
        Ok(())
    }

    fn abort(&self, why: &str) {
        self.connection.abort(why);
    }

    fn lost(&self) -> Option<Error> {
        self.connection.lost()
    }
}

impl Drop for Asks {
    fn drop(&mut self) {
        self.connection.end();
    }
}

impl<B: Backend> Requesting<B> for Asks {
    type Exchange = Copied;
    type Counts = ();

    fn counts(&self) -> Option<Arc<()>> {
        None
    }

    fn close(self, _: Option<Instant>) -> Result<()> {
        Ok(())
    }
}

/// The end that serves.
struct Answers {
    connection: Arc<Connection>,
    requests: Mutex<Receiver<io::Result<Message>>>,
}

/// A request received. Dropped unanswered, it fails at the other end.
struct Asked {
    number: u64,
    tag: u64,
    bytes: Vec<u8>,
    connection: Option<Arc<Connection>>,
}

impl Asked {
    fn answer(mut self, kind: Kind, bytes: &[u8]) -> Result<()> {
        let connection = self.connection.take();
        connection.map_or(Ok(()), |to| to.send(kind, self.number, &[bytes]))
    }
}

impl Drop for Asked {
    fn drop(&mut self) {
        if let Some(connection) = self.connection.take() {
            drop(connection.send(Kind::Failed, self.number, &[b"dropped unanswered"]));
        }
    }
}

impl Request for Asked {
    fn tag(&self) -> u64 {
        self.tag
    }

    fn bytes(&self) -> &[u8] {
        &self.bytes
    }
}

impl Serves for Answers {
    type Request = Asked;

    fn next(&self, until: Option<Instant>) -> Result<Option<Asked>> {
        let requests = lock(&self.requests);
        // What came before is of no use to an end that has gone.
        self.connection.lost().map_or(Ok(()), Err)?;
        let next = match until {
            None => requests.recv().map_err(lost)?,
            Some(until) => requests
                .recv_timeout(until.saturating_duration_since(Instant::now()))
                .map_err(|error| match error {
                    RecvTimeoutError::Timeout => {
                        Error::from(TransportError::Deadline(Cause::new(error)))
                    }
                    RecvTimeoutError::Disconnected => lost(error),
                })?,
        };
        let (kind, number, mut bytes) =
            next.map_err(|error| lost(FrameError::Stop { source: error }))?;
        if kind == Kind::Stop {
            return Ok(None);
        }
        let Some((tag, _)) = bytes.split_first_chunk::<8>() else {
            return Err(lost(FrameError::Tag));
        };
        let tag = u64::from_le_bytes(*tag);
        bytes.drain(..8);
        self.connection.used();
        Ok(Some(Asked {
            number,
            tag,
            bytes,
            connection: Some(Arc::clone(&self.connection)),
        }))
    }

    fn reply(&self, request: Asked, reply: &[u8]) -> Result<()> {
        request.answer(Kind::Reply, reply)
    }

    fn fail(&self, request: Asked, why: &str) -> Result<()> {
        request.answer(Kind::Failed, why.as_bytes())
    }

    fn abort(&self, why: &str) {
        self.connection.abort(why);
    }

    fn lost(&self) -> Option<Error> {
        self.connection.lost()
    }
}

impl Drop for Answers {
    fn drop(&mut self) {
        self.connection.end();
    }
}

impl<B: Backend> ServingLink<B> for Answers {
    type Reads = Copied;

    fn in_place(&self) -> u64 {
        0
    }

    fn close(self, _: Option<Instant>) -> Result<()> {
        Ok(())
    }
}

/// Connects to a rank that serves at an address.
struct To(SocketAddr, Tuned);

impl MakeLink for To {}

impl<B: Backend> MakeRequesting<B> for To {
    type Link = Asks;

    fn requesting(self, _: &Arc<B>) -> Result<Asks> {
        let stream = TcpStream::connect_timeout(&self.0, self.1.patience)?;
        let waiting = Waiting::new(Mutex::new(Some(HashMap::new())));
        let (stopped, ended) = (Arc::<AtomicBool>::default(), Ended::default());
        let (told, over, lost) = (
            Arc::clone(&waiting),
            Arc::clone(&stopped),
            Arc::clone(&ended),
        );
        let took = move |message: io::Result<Message>| {
            let mut waiting = lock(&told);
            let Ok((kind, number, bytes)) = message else {
                // Whoever waits hears of it as its sender goes, after why is told.
                let waited = waiting.take().unwrap_or_default();
                if !waited.is_empty() || !over.load(Ordering::Relaxed) {
                    drop(lost.set(None));
                }
                return;
            };
            let waits = waiting.as_mut().and_then(|all| all.remove(&number));
            if let Some(waits) = waits {
                let answer = match kind {
                    Kind::Reply => Ok(bytes),
                    _ => Err(String::from_utf8_lossy(&bytes).into_owned()),
                };
                // Nobody may wait any more.
                drop(waits.send(answer));
            }
        };
        Ok(Asks {
            connection: Connection::new(stream, self.1, ended, took)?,
            waiting,
            next: AtomicUsize::new(0),
            sending: Mutex::default(),
            stopped,
        })
    }
}

/// Serves who connects to a listener first.
struct At(TcpListener, Tuned);

impl MakeLink for At {}

impl<B: Backend> MakeServing<B> for At {
    type Link = Answers;

    fn serving(self, _: &Arc<B>) -> Result<Answers> {
        let until = Instant::now() + self.1.patience;
        self.0.set_nonblocking(true)?;
        let stream = loop {
            match self.0.accept() {
                Ok((stream, _)) => break stream,
                Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                    if Instant::now() > until {
                        return Err(TransportError::Deadline(Cause::new(FrameError::Accept)).into());
                    }
                    thread::sleep(Duration::from_millis(1));
                }
                Err(error) => return Err(error.into()),
            }
        };
        stream.set_nonblocking(false)?;
        let (come, requests) = mpsc::channel();
        let ended = Ended::default();
        let (lost, mut stopped) = (Arc::clone(&ended), false);
        let took = move |message: io::Result<Message>| {
            match &message {
                Ok((kind, ..)) => stopped |= *kind == Kind::Stop,
                Err(_) if stopped => {}
                Err(_) => drop(lost.set(None)),
            }
            drop(come.send(message));
        };
        Ok(Answers {
            connection: Connection::new(stream, self.1, ended, took)?,
            requests: Mutex::new(requests),
        })
    }
}

/// The prompt every run reads.
const PROMPT: [u32; 10] = [1, 70, 33, 202, 8, 104, 6, 1, 33, 250];
/// Tokens decoded after it, at most.
const NEW: usize = 12;
/// How long a rank may take to end once the other has gone: less than any waits for a message, or for a link to be let go of.
const SOON: Duration = Duration::from_secs(9);

/// Two ranks over the model in `dir`, the other running `share` of the experts, each with its end of the link tuned as `ends` says: what the
/// routing rank picks, or why it failed, and whether it then runs again; and what the serving rank did.
fn two_ranks(
    dir: &Path,
    share: f64,
    ends: [Tuned; 2],
) -> (BuildResult<Vec<u8>>, BuildResult<Served>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let tensors = Checkpoint::read(dir).unwrap();
    let tensors = Tensors::new(dir, &tensors).stored_as::<Dense>();
    thread::scope(|scope| {
        let serving = scope.spawn(|| {
            worker(
                &cores(),
                ServedExperts::of_model::<MadeUpRouted>(tensors.clone()).cached_in(slots(12)),
            )
            .run_over(At(listener, ends[1]))
        });
        let routing = Engine::for_model::<MadeUpRouted>()
            .with_tensors(tensors.clone())
            .on(&cores())
            .with_experts(|experts| {
                experts.provided_by(
                    LinkedExperts::over(To(address, ends[0])).placed_by(HelperShare::of(share)),
                )
            })
            .with_experts(|experts| experts.cached_in(slots(12)))
            .build()
            .and_then(|mut ready| {
                let engine = ready.engine();
                if ends.iter().all(|end| end.dies.is_none()) {
                    let got = picks(engine, &PROMPT, NEW);
                    return ready.finish(Ok(got)).map_err(Into::into);
                }
                let mut ran = engine.read(&PROMPT).map(drop);
                while ran.is_ok() {
                    ran = engine.decode().map(drop);
                }
                // It is gone for good: nothing new is read.
                assert!(engine.read(&PROMPT[1..]).is_err());
                ready.finish(ran.map(|()| Vec::new())).map_err(Into::into)
            });
        (routing, serving.join().unwrap())
    })
}

/// What the model in `dir` picks alone.
fn alone(dir: &Path) -> Vec<u8> {
    let tensors = Checkpoint::read(dir).unwrap();
    let mut ready = Engine::for_model::<MadeUpRouted>()
        .with_tensors(Tensors::new(dir, &tensors).stored_as::<Dense>())
        .on(&cores())
        .with_experts(|experts| experts.cached_in(slots(12)))
        .build()
        .unwrap();
    let got = picks(ready.engine(), &PROMPT, NEW);
    ready.finish(Ok(got)).unwrap()
}

#[test]
fn ranks_over_tcp_give_one_ranks_tokens() {
    let made = MadeUpRouted::folder();
    let want = alone(&made.0);
    for share in [0.5, 1.0] {
        let (got, served) = two_ranks(&made.0, share, [Tuned::default(); 2]);
        assert_eq!(got.unwrap(), want, "{share}");
        assert!(served.unwrap().answered > 0);
    }
    // Neither end is made when its messages may not be as long as what is sent.
    let short = Tuned {
        most: 40,
        ..Tuned::default()
    };
    let (got, served) = two_ranks(&made.0, 0.5, [short; 2]);
    assert!(got.is_err() && served.is_err());
}

#[test]
fn an_end_that_goes_away_ends_the_other_soon() {
    let made = MadeUpRouted::folder();
    // While the ranks agree, as the engine starts, and as it runs.
    for at in (0..12).chain([20, 30]) {
        for (dies, other) in [([Some(at), None], "serving"), ([None, Some(at)], "routing")] {
            let begun = Instant::now();
            let ends = dies.map(|dies| Tuned {
                dies,
                ..Tuned::default()
            });
            let (got, served) = two_ranks(&made.0, 1.0, ends);
            let (got, served) = (got.map(drop), served.map(drop));
            let took = begun.elapsed();
            assert!(took < SOON, "{took:?}");
            let left = if other == "serving" { served } else { got };
            let left = left.expect_err("the other end has gone");
            assert!(
                matches!(&left, BuildError::Rank(e) | BuildError::Component(e) if e.is_lost()),
                "{at}, {other}: {left}"
            );
        }
    }
}

/// Both ends of a link over loopback.
fn both_ends() -> (Asks, Answers) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let tuned = Tuned::default();
    let backend = Arc::new(cpu::Backend::new());
    let asks = To(address, tuned).requesting(&backend).unwrap();
    (asks, At(listener, tuned).serving(&backend).unwrap())
}

#[test]
fn a_link_ends_as_every_link_does() {
    testing::aborting_ends_both_ends(both_ends);
    testing::stopping_is_no_loss(both_ends);
}

/// Two that ask share a link and two services answer over it, with so much on its way in both directions that neither end can send more until
/// the other takes some: whoever claims a reply doesn't wait for whoever sends.
#[test]
fn a_link_of_ones_own_can_be_shared() {
    const LARGE: usize = 1 << 19;
    const EACH: usize = 16;
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let to = To(listener.local_addr().unwrap(), Tuned::default());
    let at = At(listener, Tuned::default());
    let backend = Arc::new(cpu::Backend::new());
    let (asks, answers) = thread::scope(|scope| {
        let answers = scope.spawn(|| MakeServing::<cpu::Backend>::serving(at, &backend));
        let asks = MakeRequesting::<cpu::Backend>::requesting(to, &backend);
        (asks.unwrap(), answers.join().unwrap().unwrap())
    });

    let mut shares = Shares::over::<cpu::Backend>(answers);
    let services = [1, 2].map(|name: u8| (name, shares.service(name)));
    let users = Among::each(asks, 2).unwrap();
    thread::scope(|scope| {
        scope.spawn(move || {
            shares.take().unwrap();
            shares.close(SOON).unwrap();
        });
        for (name, service) in services {
            scope.spawn(move || {
                while let Some(request) = service.next(None).unwrap() {
                    service.reply(request, &vec![name; LARGE]).unwrap();
                }
            });
        }

        let users = users.iter().zip([1, 2]).map(|(user, name)| {
            let (tickets, claimed) = mpsc::channel();
            scope.spawn(move || {
                for ticket in claimed {
                    let mut reply = vec![0; LARGE];
                    let len = user.wait(ticket, &mut reply, Some(Instant::now() + SOON));
                    assert_eq!(len.unwrap(), LARGE);
                    assert!(reply.iter().all(|byte| *byte == name));
                }
                user.stop(None).unwrap();
            });
            (user, tickets)
        });
        let users: Vec<_> = users.collect();
        let request = vec![0; LARGE];
        for _ in 0..EACH {
            for (user, tickets) in &users {
                let ticket = user.submit(7, &request, LARGE, None).unwrap();
                tickets.send(ticket).unwrap();
            }
        }
    });
}

/// A link that was stopped takes no request, though its other end is there.
#[test]
fn a_stopped_link_takes_no_further_request() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let tuned = Tuned::default();
    let backend = Arc::new(cpu::Backend::new());
    let asks = To(address, tuned).requesting(&backend).unwrap();
    let before = asks.submit(1, &[1], 1, None);
    asks.stop(None).unwrap();
    let late = asks.submit(2, &[2], 1, None).map(drop);
    assert!(late.is_err_and(|error| error.is_lost()));
    // What was sent before is still there to be served.
    assert!(before.is_ok());
    let (mut from, _) = listener.accept().unwrap();
    let kinds = [(); 2].map(|()| receive(&mut from, tuned.most).unwrap().0 as u8);
    assert_eq!(kinds, [Kind::Request as u8, Kind::Stop as u8]);
}

type IdentityExperts = Set<Swiglu, Dense, Own>;

/// Three identity projections stored as one expert record.
fn identity_expert() -> (Arc<ExpertCatalog<IdentityExperts>>, TensorFile) {
    let params = SwigluParams {
        hidden: 2,
        intermediate: 2,
        dtype: DType::F32,
        clamp: None,
        stacked: false,
        arithmetic: SwigluArithmetic::DEFAULT,
    };
    let mut tensors = TensorFile::default();
    let names = ["gate", "up", "down"];
    for name in names {
        tensors
            .insert(
                format!("{name}.weight"),
                TensorDesc::new(DType::F32, [2, 2]),
                [1.0_f32, 0.0, 0.0, 1.0]
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect(),
            )
            .unwrap();
    }
    let mut records = ExpertCatalog::<Set<Swiglu, Dense, Own>>::default();
    records
        .add(
            &Dense,
            &tensors,
            0,
            params,
            &[names.map(str::to_owned).into()],
        )
        .unwrap();
    (Arc::new(records), tensors)
}

/// The same framed link carries inference and optional cotangents, including the weight of a zero pick.
#[test]
fn resident_experts_differentiate_picks_over_tcp() {
    unversioned_exchanges(false);
}

/// With an empty layout the versioned service also handles ordinary frozen frames.
#[test]
fn an_empty_adapter_owner_serves_frozen_work_over_tcp() {
    unversioned_exchanges(true);
}

/// Exercises the same frozen exchanges with both owner services.
#[expect(
    clippy::too_many_lines,
    reason = "one resident record and its forward and backward exchanges"
)]
fn unversioned_exchanges(adapters: bool) {
    use std::collections::BTreeMap;

    use rheon::parallel_expert::{
        BackwardId, BackwardShare, Linked, Marks, PickGradients, Provides as _,
        ProvidesBackward as _, Share, Underway as _, serve_training,
    };
    use rheon_core::{
        Activations, CombineOrder, Completion as _, ExpertKey, Picks, Queue as _, RecordArithmetic,
        RouteRow, Routing,
    };
    use rheon_experts::{Resident, SourceReader};
    use rheon_testing::values::near;

    let (asks, answers) = both_ends();
    let backend = cpu::Backend::new();
    let keys = ExpertKey {
        layer: 0,
        expert: 0,
    };
    let (records, tensors) = identity_expert();
    let values = |floats: &[f32]| {
        floats
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>()
    };

    thread::scope(|scope| {
        let peer = cpu::Backend::new();
        let owners = Resident::load(
            &peer,
            &SourceReader::new(Arc::clone(&records), &tensors),
            [keys],
        )
        .unwrap();
        let server = scope.spawn(move || {
            let queue = peer.new_queue().unwrap();
            if adapters {
                use rheon::{train::Adam, train_experts::Owner};
                use rheon_layers::base::LowRank;
                let peer = Arc::new(peer);
                let owner = Owner::<_, _, LowRank, _, _>::new(
                    1,
                    (Arc::clone(&peer), queue),
                    records,
                    owners,
                    (BTreeMap::new(), Adam::default()),
                )
                .unwrap();
                rheon::parallel_expert::serve_updates(&answers, &*peer, &owner)
            } else {
                serve_training(&answers, (&peer, &queue), &records, &owners)
            }
        });
        let link = Linked::new(BTreeMap::from([(1, asks)]));
        let picks = Picks::all(&Routing {
            rows: vec![
                RouteRow {
                    ids: vec![0, 0],
                    weights: vec![0.0, 0.5],
                },
                RouteRow {
                    ids: vec![],
                    weights: vec![],
                },
            ],
            order: CombineOrder::ExpertId,
        });
        let arithmetic = RecordArithmetic::default();
        let activations = Activations {
            dtype: DType::F32,
            width: 2,
        };
        let x = cpu::Buffer::from_f32s(&[1.0, 2.0, 40.0, 50.0]);
        let queue = backend.new_queue().unwrap();
        let mut batch = queue.batch();
        let mut output = backend.alloc_unset(&activations.rows(2)).unwrap();
        let marks = Arc::new(Marks::default());
        let share = Share {
            id: None,
            backend: &backend,
            step: 1,
            layer: 0,
            target: 1,
            placed: 1,
            arithmetic: &arithmetic,
            picks: &picks,
            x: &x,
            activations,
            marks: &marks,
            begun: Instant::now(),
        };
        link.send(&share, &mut output)
            .unwrap()
            .receive(&backend, &mut batch, &mut output)
            .unwrap();
        queue.commit(batch).wait_host().unwrap();

        let dy_values = [0.25, -0.5, 60.0, 70.0];
        let dy = cpu::Buffer::from_f32s(&dy_values);
        let (host_x, host_dy) = (values(&x.to_f32s()), values(&dy_values));
        let read = || Ok((host_x.as_slice(), host_dy.as_slice()));
        let mut dx = backend.alloc_unset(&activations.rows(2)).unwrap();
        let mut dw = backend
            .alloc_unset(&TensorDesc::new(DType::F32, [2]))
            .unwrap();
        let mut backward = BackwardShare {
            target: 1,
            placed: 1,
            id: BackwardId {
                step: 1,
                occurrence: 2,
                layer: 0,
            },
            arithmetic: &arithmetic,
            picks: &picks,
            activations,
            x: &x,
            dy: &dy,
        };
        let out = PickGradients {
            inputs: Some(&mut dx),
            weights: Some(&mut dw),
        };
        link.send_backward(&backend, &backward, read, out)
            .unwrap()
            .wait_host()
            .unwrap();

        let sigmoid = |x: f32| 1.0 / (1.0 + (-x).exp());
        let y = |x: f32| x * x * sigmoid(x);
        near(
            &output.to_f32s(),
            &[y(1.0), y(2.0), y(1.0), y(2.0)],
            1e-6,
            "peer forward",
        );
        let deriv = |x: f32| 2.0 * x * sigmoid(x) + y(x) * (1.0 - sigmoid(x));
        near(
            &dx.to_f32s(),
            &[0.0, 0.0, 0.125 * deriv(1.0), -0.25 * deriv(2.0)],
            1e-6,
            "pick dx",
        );
        let weight = 0.25 * y(1.0) - 0.5 * y(2.0);
        near(&dw.to_f32s(), &[weight, weight], 1e-6, "pick dw");

        backward.id.occurrence += 1;
        let mut dw = cpu::Buffer::from_f32s(&[f32::NAN; 2]);
        let out = PickGradients {
            inputs: None,
            weights: Some(&mut dw),
        };
        link.send_backward(&backend, &backward, read, out)
            .unwrap()
            .wait_host()
            .unwrap();
        near(&dw.to_f32s(), &[weight, weight], 1e-6, "weight-only reply");
        link.stop(Some(Instant::now() + Duration::from_secs(2)))
            .unwrap();
        assert_eq!(server.join().unwrap().unwrap(), 3);
    });
}

/// A custom owner can carry out local work and send only the receipt for the picked backwards.
#[test]
fn an_owner_only_backward_has_a_receipt_over_tcp() {
    use std::collections::BTreeMap;

    use rheon::parallel_expert::{
        BackwardId, BackwardShare, Linked, PickGradients, Provides as _, ProvidesBackward as _,
        serve_requests,
    };
    use rheon_core::{Activations, Completion as _, DType, PickId, Picks, RecordArithmetic};

    let (asks, answers) = both_ends();
    let backend = cpu::Backend::new();
    let (x, dy) = (1.0_f32.to_le_bytes(), 2.0_f32.to_le_bytes());
    let rows = cpu::Buffer::from_f32s(&[1.0]);
    let seed = cpu::Buffer::from_f32s(&[2.0]);
    let arithmetic = RecordArithmetic::default();
    let picks = Picks {
        rows: 1,
        picks: vec![(
            PickId {
                row: 0,
                position: 0,
            },
            7,
        )],
        weights: vec![0.5],
    };
    let id = BackwardId {
        step: 12,
        occurrence: 5,
        layer: 3,
    };
    let share = BackwardShare {
        target: 1,
        placed: 1,
        id,
        arithmetic: &arithmetic,
        picks: &picks,
        activations: Activations {
            dtype: DType::F32,
            width: 1,
        },
        x: &rows,
        dy: &seed,
    };

    thread::scope(|scope| {
        let mut finished = Vec::new();
        let expected = &picks;
        let server = scope.spawn(move || {
            serve_requests::<Copied, _, _>(
                &answers,
                &backend,
                None,
                (
                    |_, _| unreachable!("fixture only sends backward"),
                    |work| {
                        std::assert_matches!(
                            work.out,
                            PickGradients {
                                inputs: None,
                                weights: None
                            }
                        );
                        assert_eq!(&work.asked.picks, expected);
                        assert_eq!(work.asked.x, x);
                        assert_eq!(work.dy, dy);
                        finished.push(work.id);
                        Ok(PickGradients {
                            inputs: None,
                            weights: None,
                        })
                    },
                ),
            )
            .map(|count| (count, finished))
        });
        let sender = cpu::Backend::new();
        let link = Linked::new(BTreeMap::from([(1, asks)]));
        link.send_backward(
            &sender,
            &share,
            || Ok((&x, &dy)),
            PickGradients {
                inputs: None,
                weights: None,
            },
        )
        .unwrap()
        .wait_host()
        .unwrap();
        link.stop(Some(Instant::now() + Duration::from_secs(2)))
            .unwrap();
        assert_eq!(server.join().unwrap().unwrap(), (1, vec![id]));
    });
}

/// Uses the same peer transport for checked version selection, private Adam and replay refusal.
#[test]
#[expect(
    clippy::too_many_lines,
    reason = "the frame session stays live through stale, duplicate and version checks"
)]
fn expert_adapter_updates_over_tcp() {
    use std::collections::BTreeMap;

    use rheon::parallel_expert::{
        BackwardId, BackwardShare, Linked, Marks, OwnerVersion, PickGradients, Provides as _,
        ProvidesBackward as _, Share, Underway as _, Update, serve_updates,
    };
    use rheon::{
        train::Adam,
        train_experts::{Owner, Product},
    };
    use rheon_core::{
        Activations, Completion as _, ExpertKey, PickId, Picks, Queue as _, RecordArithmetic,
        pass::TrainAttempt,
    };
    use rheon_experts::{Resident, SourceReader};
    use rheon_layers::{
        base::{LowRank, LowRankRecord},
        ffn::Projection,
    };
    use rheon_testing::values::near;

    let (asks, answers) = both_ends();
    let backend = Arc::new(cpu::Backend::new());
    let key = ExpertKey {
        layer: 0,
        expert: 0,
    };
    let (catalog, weights) = identity_expert();
    let resident = Resident::load(
        &*backend,
        &SourceReader::new(Arc::clone(&catalog), &weights),
        [key],
    )
    .unwrap();
    let product = Product {
        key,
        projection: Projection::Down,
    };
    let term = LowRankRecord {
        a: cpu::Buffer::from_f32s(&[1.0, 0.0]),
        b: cpu::Buffer::from_f32s(&[2.0, 0.0]),
        rank: 1,
        scale: 0.5,
    };
    let adam = Adam::default();
    let owner = Owner::<_, _, LowRank, _, _>::new(
        1,
        (Arc::clone(&backend), backend.new_queue().unwrap()),
        catalog,
        resident,
        (BTreeMap::from([(product, term)]), adam),
    )
    .unwrap();
    thread::scope(|scope| {
        let worker = scope.spawn(|| serve_updates(&answers, &*backend, &owner));
        let linked = Linked::new(BTreeMap::from([(1, asks)]));
        let layout = BTreeMap::from([(1, owner.layout().bytes().to_vec())]);
        let base = OwnerVersion::default();
        let update = Update {
            base,
            attempt: TrainAttempt { id: 1, base: 0 },
        };
        let id = BackwardId {
            step: 11,
            occurrence: 7,
            layer: 0,
        };
        let activations = Activations {
            dtype: DType::F32,
            width: 2,
        };
        let picks = Picks {
            rows: 1,
            picks: vec![
                (
                    PickId {
                        row: 0,
                        position: 0,
                    },
                    0,
                ),
                (
                    PickId {
                        row: 0,
                        position: 1,
                    },
                    0,
                ),
            ],
            weights: vec![0.0, 0.5],
        };
        let arithmetic = RecordArithmetic::default();
        let x = cpu::Buffer::from_f32s(&[1.0, 2.0]);
        let dy = cpu::Buffer::from_f32s(&[1.0, 0.0]);
        let marks = Arc::new(Marks::default());
        let queue = backend.new_queue().unwrap();
        let forward = |id| {
            let share = Share {
                backend: &*backend,
                step: 11,
                id,
                layer: 0,
                target: 1,
                placed: 1,
                arithmetic: &arithmetic,
                picks: &picks,
                x: &x,
                activations,
                marks: &marks,
                begun: Instant::now(),
            };
            let mut out = backend.alloc_unset(&activations.rows(2)).unwrap();
            let mut batch = queue.batch();
            linked
                .send(&share, &mut out)?
                .receive(&backend, &mut batch, &mut out)?;
            queue.commit(batch).wait_host()?;
            Ok::<_, Error>(out.to_f32s())
        };
        let x_bytes: Vec<_> = x.to_f32s().into_iter().flat_map(f32::to_le_bytes).collect();
        let dy_bytes: Vec<_> = dy
            .to_f32s()
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let backward = |id, picks: &Picks| {
            let work = BackwardShare {
                target: 1,
                placed: 1,
                id,
                activations,
                arithmetic: &arithmetic,
                picks,
                x: &x,
                dy: &dy,
            };
            let no_outputs = PickGradients {
                inputs: None,
                weights: None,
            };
            linked
                .send_backward(&*backend, &work, || Ok((&x_bytes, &dy_bytes)), no_outputs)?
                .wait_host()
        };

        std::assert_matches!(
            linked.begin_update(update, &BTreeMap::from([(1, vec![0])])),
            Err(_)
        );
        linked.begin_update(update, &layout).unwrap();
        let value = forward(Some(id)).unwrap();
        near(
            &value[..1],
            &[2.0 / (1.0 + (-1.0_f32).exp())],
            1e-6,
            "adapted resident forward",
        );
        std::assert_matches!(forward(Some(id)), Err(_));
        std::assert_matches!(backward(BackwardId { step: 12, ..id }, &picks), Err(_));
        backward(id, &picks).unwrap();
        std::assert_matches!(forward(Some(id)), Err(_));
        std::assert_matches!(backward(id, &picks), Err(_));

        linked.prepare_update(update).unwrap();

        // Preparing changes only the candidate. Subsequent forwards select their exact version.
        assert_eq!(forward(None).unwrap(), value);
        let version = update.candidate().unwrap();
        linked.select(version);
        assert_ne!(forward(None).unwrap(), value);
        let next = Update {
            base: version,
            attempt: TrainAttempt { id: 2, base: 1 },
        };
        std::assert_matches!(
            linked.begin_update(
                Update {
                    base: OwnerVersion { id: 40, count: 1 },
                    ..next
                },
                &layout
            ),
            Err(_)
        );
        linked.begin_update(next, &layout).unwrap();
        // A backward that mismatches its forward burns the identity too.
        let other = BackwardId { step: 13, ..id };
        let mut wrong = picks.clone();
        wrong.weights[1] = 0.25;
        forward(Some(other)).unwrap();
        std::assert_matches!(backward(other, &wrong), Err(_));
        std::assert_matches!(forward(Some(other)), Err(_));
        std::assert_matches!(backward(other, &picks), Err(_));
        std::assert_matches!(linked.prepare_update(next), Err(_));

        let retry = Update {
            attempt: TrainAttempt { id: 3, base: 1 },
            ..next
        };
        linked.begin_update(retry, &layout).unwrap();
        linked.prepare_update(retry).unwrap();
        let moments = |version| {
            owner
                .read(version, |slots| slots[&product].1[0][0].to_f32s())
                .unwrap()
        };
        let before = moments(version);
        assert!(before.iter().any(|&m| m != 0.0));
        let after = moments(retry.candidate().unwrap());
        assert_eq!(after.len(), before.len());
        for (before, after) in before.into_iter().zip(after) {
            let want = f64::from(before) * adam.betas[0];
            assert!(
                (f64::from(after) - want).abs() < 1e-7,
                "unpicked owner decays Adam moments"
            );
        }

        linked
            .stop(Some(Instant::now() + Duration::from_secs(2)))
            .unwrap();
        assert!(worker.join().unwrap().unwrap() >= 10);
    });
}
