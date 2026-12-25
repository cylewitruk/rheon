//! Both ends of a link in one process, by shared memory, copying bytes. Dropping the serving end fails the requests that wait.
//! And every end of a group in one process, copying bytes in and out.

use std::{
    collections::{HashMap, VecDeque},
    fmt, mem,
    sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError},
    time::Instant,
};

use rheon_core::{Error, Result, TransportError, error::Cause};

use crate::{Group, Request, Requests, Serves};

/// What both ends of a link share.
#[derive(Default)]
struct Between {
    messages: Mutex<Messages>,
    /// Something changed for the end that serves.
    asked: Condvar,
    /// Something changed for whoever waits for a reply.
    answered: Condvar,
}

/// What is on its way between two ends, and how they are.
#[derive(Default)]
struct Messages {
    /// Requests sent and not taken, by number.
    requests: VecDeque<(u64, u64, Vec<u8>)>,
    /// What came of each request whose ticket is still there, once it has.
    answers: HashMap<u64, Option<Answer>>,
    /// The number of the next request.
    next: u64,
    /// No more requests come: the end that asks stopped, or has gone.
    stopped: bool,
    /// The end that serves has gone.
    gone: bool,
    /// It went before it was told to, or with requests that were never answered.
    left: bool,
    /// Why the link was aborted, first.
    aborted: Option<String>,
}

/// What came of a request: its reply, or why it has none.
type Answer = std::result::Result<Vec<u8>, Unanswered>;

/// Why a request has no reply.
enum Unanswered {
    /// The end that serves said why.
    Failed(String),
    /// It was dropped there.
    Dropped,
}

impl Between {
    fn lock(&self) -> MutexGuard<'_, Messages> {
        self.messages.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Ends the link for `why`, unless something did before.
    fn abort(&self, why: &str) {
        let mut messages = self.lock();
        if messages.aborted.is_none() && !messages.left {
            messages.aborted = Some(why.to_owned());
        }
        drop(messages);
        self.asked.notify_all();
        self.answered.notify_all();
    }

    /// Has `answer` wait for whoever has the ticket of request `number`. One that nobody waits for any more is dropped: the requester gave
    /// up on that request, not on the link. Fails if the link is lost.
    fn answer(&self, number: u64, answer: Answer) -> Result<()> {
        let mut messages = self.lock();
        messages.check()?;
        if let Some(waited) = messages.answers.get_mut(&number) {
            *waited = Some(answer);
        }
        drop(messages);
        self.answered.notify_all();
        Ok(())
    }
}

impl Messages {
    /// Why the link is lost, if it is: whichever came first, as neither is recorded after the other.
    fn lost(&self) -> Option<Error> {
        let aborted = self.aborted.clone().map(ExchangeError::Aborted);
        let left = self.left.then_some(ExchangeError::Gone);
        aborted.or(left).map(Error::link_lost)
    }

    /// Fails if the link is lost.
    fn check(&self) -> Result<()> {
        self.lost().map_or(Ok(()), Err)
    }

    /// Records that the end that serves went with something left to do.
    fn leave(&mut self) {
        self.left |= self.aborted.is_none();
    }
}

/// Waits on `changed` for something of `messages` to change, until `until` if given. Fails if that has passed.
fn wait_for<'a>(
    changed: &Condvar,
    messages: MutexGuard<'a, Messages>,
    until: Option<Instant>,
) -> Result<MutexGuard<'a, Messages>> {
    let Some(until) = until else {
        let woken = changed.wait(messages);
        return Ok(woken.unwrap_or_else(PoisonError::into_inner));
    };
    let left = until.saturating_duration_since(Instant::now());
    if left.is_zero() {
        return Err(TransportError::Deadline(Cause::new(ExchangeError::Late)).into());
    }
    let woken = changed.wait_timeout(messages, left);
    Ok(woken.unwrap_or_else(PoisonError::into_inner).0)
}

/// A request in one process, and where its reply goes. Dropped unanswered, it fails at the requester.
pub struct Incoming {
    tag: u64,
    bytes: Vec<u8>,
    number: u64,
    /// Until it is answered.
    link: Option<Arc<Between>>,
}

impl Incoming {
    fn answer(mut self, answer: Answer) -> Result<()> {
        let link = self.link.take();
        link.map_or(Ok(()), |link| link.answer(self.number, answer))
    }
}

impl fmt::Debug for Incoming {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut request = f.debug_struct("Incoming");
        request
            .field("tag", &self.tag)
            .field("number", &self.number);
        request.finish_non_exhaustive()
    }
}

impl Drop for Incoming {
    fn drop(&mut self) {
        if let Some(link) = self.link.take() {
            let mut messages = link.lock();
            if messages.gone {
                messages.leave();
            }
            drop(messages);
            // Of a link that is lost, whoever waits is told that.
            if link.answer(self.number, Err(Unanswered::Dropped)).is_err() {
                link.answered.notify_all();
            }
        }
    }
}

/// The requester's end.
pub struct Requester(Arc<Between>);

/// The serving end.
pub struct Server(Arc<Between>);

/// A request that was sent: where its reply comes.
pub struct Ticket {
    number: u64,
    link: Arc<Between>,
}

impl fmt::Debug for Ticket {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Ticket").field(&self.number).finish()
    }
}

impl Drop for Ticket {
    fn drop(&mut self) {
        self.link.lock().answers.remove(&self.number);
    }
}

/// A link: its requester's end, and its serving end.
pub fn link() -> (Requester, Server) {
    let link = Arc::<Between>::default();
    (Requester(Arc::clone(&link)), Server(link))
}

/// Failures at a single in-process endpoint.
#[derive(Debug, thiserror::Error)]
pub enum ExchangeError {
    /// Nobody can receive further requests.
    #[error("the peer has stopped")]
    Gone,
    /// Either end aborted the link.
    #[error("{0}")]
    Aborted(String),
    /// A request lost its responder while the link stayed open.
    #[error("the peer dropped the request")]
    Unanswered,
    /// The deadline passed first.
    #[error("nothing came in time")]
    Late,
    /// The provided buffer is too small.
    #[error("a reply of {got} bytes into {room}")]
    ReplySize {
        /// Bytes sent.
        got: usize,
        /// Bytes available.
        room: usize,
    },
}

impl Requests for Requester {
    type Ticket = Ticket;

    fn submit(
        &self,
        tag: u64,
        request: &[u8],
        _reply: usize,
        _until: Option<Instant>,
    ) -> Result<Ticket> {
        let bytes = request.to_vec();
        let mut messages = self.0.lock();
        if messages.stopped {
            return Err(TransportError::Stopped.into());
        }
        messages.check()?;
        if messages.gone {
            return Err(Error::link_lost(ExchangeError::Gone));
        }

        let number = messages.next;
        messages.next += 1;
        messages.answers.insert(number, None);
        messages.requests.push_back((number, tag, bytes));
        drop(messages);
        self.0.asked.notify_all();
        Ok(Ticket {
            number,
            link: Arc::clone(&self.0),
        })
    }

    fn wait(&self, ticket: Ticket, into: &mut [u8], until: Option<Instant>) -> Result<usize> {
        // The ticket's own link, whichever end is asked.
        let link = &*ticket.link;
        let mut messages = link.lock();
        let answer = loop {
            // One that is there is given, also on a link that has ended since.
            let waited = messages.answers.get_mut(&ticket.number);
            if let Some(answer) = waited.and_then(Option::take) {
                break answer;
            }
            messages.check()?;
            messages = wait_for(&link.answered, messages, until)?;
        };
        drop(messages);

        let reply = answer.map_err(|why| match why {
            Unanswered::Failed(why) => TransportError::Rejected(why).into(),
            Unanswered::Dropped => Error::backend(ExchangeError::Unanswered),
        })?;
        let (got, room) = (reply.len(), into.len());
        let to = (into.get_mut(..got))
            .ok_or_else(|| Error::contract(ExchangeError::ReplySize { got, room }))?;
        to.copy_from_slice(&reply);
        Ok(got)
    }

    fn stop(&self, _: Option<Instant>) -> Result<()> {
        self.0.lock().stopped = true;
        self.0.asked.notify_all();
        Ok(())
    }

    fn abort(&self, why: &str) {
        self.0.abort(why);
    }

    fn lost(&self) -> Option<Error> {
        self.0.lock().lost()
    }
}

/// One that goes has stopped.
impl Drop for Requester {
    fn drop(&mut self) {
        self.0.lock().stopped = true;
        self.0.asked.notify_all();
    }
}

impl Request for Incoming {
    fn tag(&self) -> u64 {
        self.tag
    }

    fn bytes(&self) -> &[u8] {
        &self.bytes
    }
}

impl Serves for Server {
    type Request = Incoming;

    fn next(&self, until: Option<Instant>) -> Result<Option<Incoming>> {
        let mut messages = self.0.lock();
        loop {
            messages.check()?;
            if let Some((number, tag, bytes)) = messages.requests.pop_front() {
                return Ok(Some(Incoming {
                    tag,
                    bytes,
                    number,
                    link: Some(Arc::clone(&self.0)),
                }));
            }
            if messages.stopped {
                return Ok(None);
            }
            messages = wait_for(&self.0.asked, messages, until)?;
        }
    }

    fn reply(&self, request: Incoming, reply: &[u8]) -> Result<()> {
        request.answer(Ok(reply.to_vec()))
    }

    fn fail(&self, request: Incoming, why: &str) -> Result<()> {
        request.answer(Err(Unanswered::Failed(why.into())))
    }

    fn abort(&self, why: &str) {
        self.0.abort(why);
    }

    fn lost(&self) -> Option<Error> {
        self.0.lock().lost()
    }
}

/// The link is lost if it wasn't told to stop, or had requests that it hadn't taken. Otherwise one in hand is answered by whoever has it.
impl Drop for Server {
    fn drop(&mut self) {
        let mut messages = self.0.lock();
        messages.gone = true;
        if !messages.stopped || !messages.requests.is_empty() {
            messages.leave();
        }
        let untaken = mem::take(&mut messages.requests);
        drop(messages);
        drop(untaken);
        self.0.answered.notify_all();
    }
}

/// A rank's end of a group in one process. Dropping it leaves the group.
pub struct Member {
    rank: usize,
    ranks: usize,
    shared: Arc<Shared>,
}

/// A gather that a rank gave its part to.
#[derive(Debug)]
pub struct Gathering {
    tag: u64,
    gather: Arc<Gather>,
}

/// What a group's ranks share.
#[derive(Default)]
struct Shared {
    state: Mutex<State>,
    /// A gather has every part, or the group has ended.
    changed: Condvar,
}

#[derive(Default)]
struct State {
    /// The gathers that lack a part, by tag.
    under_way: HashMap<u64, Arc<Gather>>,
    end: Option<End>,
}

/// Why a group has ended.
enum End {
    /// A rank left: gathers that have every part can still be waited for.
    Left(Arc<GroupError>),
    /// A rank failed: none can.
    Failed(Arc<GroupError>),
}

/// The first failure shared by members of an in-process group.
#[derive(Debug, thiserror::Error)]
#[cfg_attr(test, derive(PartialEq, Eq))]
pub enum GroupError {
    /// A rank dropped its end.
    #[error("rank {0} has left the group")]
    Left(usize),
    /// A participant explicitly failed the group.
    #[error("{0}")]
    Aborted(String),
    /// A rank submitted its part too late.
    #[error("rank {rank} ran out of time to give its part to gather {tag}")]
    SubmitDeadline {
        /// Submitting rank.
        rank: usize,
        /// Gather identifier.
        tag: u64,
    },
    /// A rank waited too long for the other parts.
    #[error("rank {rank} ran out of time for gather {tag}, missing ranks {missing:?}")]
    WaitDeadline {
        /// Waiting rank.
        rank: usize,
        /// Gather identifier.
        tag: u64,
        /// Parts that have yet to arrive.
        missing: Vec<usize>,
    },
    /// Submitted lengths do not describe the part or group.
    #[error("rank {rank} of {ranks} gave gather {tag} {given} bytes and the lengths {lengths:?}")]
    Part {
        /// Submitting rank.
        rank: usize,
        /// Group size.
        ranks: usize,
        /// Gather identifier.
        tag: u64,
        /// Part length.
        given: usize,
        /// Declared lengths.
        lengths: Vec<usize>,
    },
    /// Ranks supplied different layouts.
    #[error("rank {rank} gave gather {tag} the lengths {lengths:?}, not {others:?}")]
    Layout {
        /// Submitting rank.
        rank: usize,
        /// Gather identifier.
        tag: u64,
        /// Supplied lengths.
        lengths: Vec<usize>,
        /// Layout of the gather.
        others: Vec<usize>,
    },
    /// One rank submitted twice.
    #[error("rank {rank} gave gather {tag} two parts")]
    Duplicate {
        /// Submitting rank.
        rank: usize,
        /// Gather identifier.
        tag: u64,
    },
    /// The destination cannot hold the gathered parts exactly.
    #[error("rank {rank} waits for gather {tag}'s {bytes} bytes with room for {room}")]
    Destination {
        /// Waiting rank.
        rank: usize,
        /// Gather identifier.
        tag: u64,
        /// Gather size.
        bytes: usize,
        /// Destination size.
        room: usize,
    },
}

impl GroupError {
    /// Every participant sees the same cause, including a deadline that ends the group.
    fn loss(self: &Arc<Self>) -> Error {
        match self.as_ref() {
            Self::SubmitDeadline { .. } | Self::WaitDeadline { .. } => {
                TransportError::DeadlineLost(Cause::new(Arc::clone(self))).into()
            }
            _ => Error::link_lost(Arc::clone(self)),
        }
    }
}

/// A gather: every rank's length, and the parts given so far.
#[derive(Debug)]
struct Gather {
    lengths: Vec<usize>,
    parts: Vec<OnceLock<Vec<u8>>>,
}

impl Gather {
    fn new(lengths: &[usize]) -> Self {
        Self {
            lengths: lengths.to_vec(),
            parts: lengths.iter().map(|_| OnceLock::new()).collect(),
        }
    }

    /// The ranks whose part it lacks.
    fn missing(&self) -> impl Iterator<Item = usize> {
        let parts = self.parts.iter().enumerate();
        parts.filter_map(|(rank, part)| part.get().is_none().then_some(rank))
    }

    fn is_complete(&self) -> bool {
        self.missing().next().is_none()
    }
}

/// A group of `ranks` ranks: each one's end, in their order.
pub fn group(ranks: usize) -> Vec<Member> {
    let shared = Arc::new(Shared::default());
    (0..ranks)
        .map(|rank| Member {
            rank,
            ranks,
            shared: Arc::clone(&shared),
        })
        .collect()
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Ends the group, whose `state` this is, unless it has ended in that way already.
    fn end(&self, state: &mut State, end: End) {
        match (&state.end, &end) {
            (None, _) | (Some(End::Left(_)), End::Failed(_)) => state.end = Some(end),
            _ => return,
        }
        state.under_way.clear();
        self.changed.notify_all();
    }

    /// Fails the group, whose `state` this is, and gives the error.
    fn failed(&self, state: &mut State, why: GroupError) -> Error {
        let cause = Arc::new(why);
        self.end(state, End::Failed(Arc::clone(&cause)));
        cause.loss()
    }
}

impl Group for Member {
    type Ticket = Gathering;

    fn rank(&self) -> usize {
        self.rank
    }

    fn ranks(&self) -> usize {
        self.ranks
    }

    fn submit(
        &self,
        tag: u64,
        part: &[u8],
        lengths: &[usize],
        until: Instant,
    ) -> Result<Gathering> {
        let (rank, given) = (self.rank, part.len());
        let part = part.to_vec();
        let mut state = self.shared.lock();
        if let Some(End::Left(why) | End::Failed(why)) = &state.end {
            return Err(why.loss());
        }
        if Instant::now() >= until {
            let why = GroupError::SubmitDeadline { rank, tag };
            return Err(self.shared.failed(&mut state, why));
        }
        if lengths.len() != self.ranks || lengths[rank] != given {
            let why = GroupError::Part {
                rank,
                ranks: self.ranks,
                tag,
                given,
                lengths: lengths.to_vec(),
            };
            return Err(self.shared.failed(&mut state, why));
        }
        let gather = state.under_way.entry(tag);
        let gather = Arc::clone(gather.or_insert_with(|| Arc::new(Gather::new(lengths))));
        if gather.lengths != lengths {
            let why = GroupError::Layout {
                rank,
                tag,
                lengths: lengths.to_vec(),
                others: gather.lengths.clone(),
            };
            return Err(self.shared.failed(&mut state, why));
        }
        if gather.parts[rank].set(part).is_err() {
            let why = GroupError::Duplicate { rank, tag };
            return Err(self.shared.failed(&mut state, why));
        }
        if gather.is_complete() {
            state.under_way.remove(&tag);
            self.shared.changed.notify_all();
        }
        Ok(Gathering { tag, gather })
    }

    fn wait(&self, ticket: Gathering, into: &mut [u8], until: Instant) -> Result<()> {
        let (rank, Gathering { tag, gather }) = (self.rank, ticket);
        let mut state = self.shared.lock();
        let (bytes, room) = (gather.lengths.iter().sum::<usize>(), into.len());
        if bytes != room {
            let why = GroupError::Destination {
                rank,
                tag,
                bytes,
                room,
            };
            return Err(self.shared.failed(&mut state, why));
        }
        loop {
            let left = until.saturating_duration_since(Instant::now());
            let complete = gather.is_complete();
            match &state.end {
                Some(End::Failed(why)) => return Err(why.loss()),
                Some(End::Left(why)) if !complete => return Err(why.loss()),
                _ if left.is_zero() => {
                    let missing: Vec<_> = gather.missing().collect();
                    let why = GroupError::WaitDeadline { rank, tag, missing };
                    return Err(self.shared.failed(&mut state, why));
                }
                _ if complete => break,
                _ => {}
            }
            let woken = self.shared.changed.wait_timeout(state, left);
            (state, _) = woken.unwrap_or_else(PoisonError::into_inner);
        }
        drop(state);
        let mut rest = into;
        for part in gather.parts.iter().filter_map(OnceLock::get) {
            let (to, after) = rest.split_at_mut(part.len());
            to.copy_from_slice(part);
            rest = after;
        }
        Ok(())
    }

    fn fail(&self, why: &str) {
        self.shared.end(
            &mut self.shared.lock(),
            End::Failed(Arc::new(GroupError::Aborted(why.into()))),
        );
    }
}

impl Drop for Member {
    fn drop(&mut self) {
        let left = End::Left(Arc::new(GroupError::Left(self.rank)));
        self.shared.end(&mut self.shared.lock(), left);
    }
}

#[cfg(test)]
mod tests {
    use std::{assert_matches, sync::mpsc, thread, time::Duration};

    use rheon_core::DType;

    use super::*;
    use crate::{SumType, testing};
    use rheon_testing::cause;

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
        assert_matches!(requester.wait(b, &mut into, None), Err(Error::Transport(TransportError::Rejected(why))) if why == "no");
        requester.stop(None).unwrap();
        serving.join().unwrap();
        // The serving end is gone: a request fails, and the link is lost.
        assert_matches!(
            requester.submit(3, &[], 0, None),
            Err(Error::Transport(TransportError::Stopped))
        );
    }

    #[test]
    fn a_link_ends_as_every_link_does() {
        testing::aborting_ends_both_ends(link);
        testing::stopping_is_no_loss(link);
    }

    /// An end that serves and goes is no loss once it was told to stop and has answered what it took.
    #[test]
    fn a_server_that_goes_is_lost_unless_it_was_done() {
        for answers in [true, false] {
            let (requester, server) = link();
            let ticket = requester.submit(1, &[], 1, None).unwrap();
            let request = server.next(None).unwrap().unwrap();
            requester.stop(None).unwrap();
            drop(server);
            if answers {
                request.answer(Ok(vec![1])).unwrap();
            } else {
                drop(request);
            }
            let waited = requester.wait(ticket, &mut [0], None);
            assert_eq!(waited.is_ok(), answers);
            assert_eq!(requester.lost().is_none(), answers);
        }
    }

    /// A server that goes while a request of its is in hand, and an abort, in either order: nobody waits for that request, nor for one that
    /// wasn't taken, and the first of the two is why.
    #[test]
    fn a_request_in_hand_isnt_waited_for_once_the_link_is_lost() {
        for aborts_first in [true, false] {
            let (requester, server) = link();
            let tickets = [1, 2].map(|tag| requester.submit(tag, &[], 1, None).unwrap());
            let in_hand = server.next(None).unwrap().unwrap();
            if aborts_first {
                requester.abort("out of paper");
                drop(server);
            } else {
                drop(server);
                requester.abort("out of paper");
            }

            let (done, waits) = mpsc::channel();
            thread::spawn(move || {
                let lost = requester.lost();
                let waited = tickets.map(|ticket| requester.wait(ticket, &mut [0], None).err());
                done.send([lost].into_iter().chain(waited).collect::<Vec<_>>())
            });
            let errors = waits
                .recv_timeout(Duration::from_secs(10))
                .expect("it ends");
            for error in errors {
                let error = error.expect("a lost link");
                assert!(error.is_lost());
                let aborted = matches!(cause(&error), ExchangeError::Aborted(_));
                assert_eq!(aborted, aborts_first, "{error}");
            }
            drop(in_hand);
        }
    }

    /// A reply that was there before the link was aborted is given all the same.
    #[test]
    fn a_reply_outlives_an_abort_that_comes_after_it() {
        let (requester, server) = link();
        let [first, second] = [1, 2].map(|tag| requester.submit(tag, &[], 1, None).unwrap());
        server
            .reply(server.next(None).unwrap().unwrap(), &[7])
            .unwrap();
        server.abort("out of paper");
        let mut into = [0];
        assert_eq!(requester.wait(first, &mut into, None).unwrap(), 1);
        assert_eq!(into, [7]);
        assert!(
            requester
                .wait(second, &mut into, None)
                .unwrap_err()
                .is_lost()
        );
    }

    #[test]
    fn a_late_reply_cannot_answer_another_request() {
        let (requester, server) = link();
        let submit = || requester.submit(1, &[], 1, None).unwrap();
        let receive = || server.next(None).unwrap().unwrap();
        let mut into = [0];

        let first = submit();
        let late = receive();
        let error = requester
            .wait(first, &mut into, Some(Instant::now()))
            .unwrap_err();
        assert!(error.fault().is_none());
        assert_matches!(error, Error::Transport(TransportError::Deadline(_)));

        let second = submit();
        server.reply(late, &[1]).unwrap();
        server.reply(receive(), &[2]).unwrap();
        requester.wait(second, &mut into, None).unwrap();
        assert_eq!(into, [2]);
    }

    #[test]
    fn diagnostics_do_not_decide_whether_the_peer_was_lost() {
        let (requester, server) = link();
        let submit = || requester.submit(1, &[], 1, None).unwrap();
        let wait = |ticket| requester.wait(ticket, &mut [0], None);
        let diagnostic = ExchangeError::Gone.to_string();
        let first = submit();
        server
            .fail(server.next(None).unwrap().unwrap(), &diagnostic)
            .unwrap();
        let refused = wait(first).unwrap_err();
        assert!(refused.fault().is_none());
        assert_matches!(refused, Error::Transport(TransportError::Rejected(why)) if why == diagnostic);

        let second = submit();
        server
            .reply(server.next(None).unwrap().unwrap(), &[1])
            .unwrap();
        assert_eq!(wait(second).unwrap(), 1);

        let pending = submit();
        drop(server);
        assert!(wait(pending).unwrap_err().is_lost());
        assert!(requester.submit(1, &[], 1, None).unwrap_err().is_lost());
    }

    /// A link that was stopped takes no request, though its other end is there; one sent before is served.
    #[test]
    fn a_stopped_link_takes_no_further_request() {
        let (requester, server) = link();
        let before = requester.submit(1, &[1], 1, None).unwrap();
        requester.stop(None).unwrap();
        requester.stop(None).unwrap();
        assert_matches!(
            requester.submit(2, &[2], 1, None),
            Err(Error::Transport(TransportError::Stopped))
        );
        let request = server.next(None).unwrap().unwrap();
        server.reply(request, &[3]).unwrap();
        let mut into = [0];
        requester.wait(before, &mut into, None).unwrap();
        assert_eq!(into, [3]);
        assert!(server.next(None).unwrap().is_none());
        assert!(server.next(None).unwrap().is_none());
    }

    /// A deadline that no test gets to.
    fn later() -> Instant {
        Instant::now() + Duration::from_secs(60)
    }

    /// Runs `work` for each rank of a group of `ranks`, on a thread of its own, and gives what each returned.
    fn each<V: Send>(ranks: usize, work: impl Fn(Member) -> V + Sync) -> Vec<V> {
        thread::scope(|scope| {
            let ends = group(ranks).into_iter();
            let threads: Vec<_> = ends.map(|end| scope.spawn(|| work(end))).collect();
            threads.into_iter().map(|t| t.join().unwrap()).collect()
        })
    }

    /// Checks that the original group failure survives on all outstanding tickets.
    #[track_caller]
    fn assert_lost<V>(result: Result<V>, expected: &GroupError) {
        let error = result.err().expect("the group has failed");
        assert!(error.is_lost(), "{error:?}");
        assert_eq!(cause::<Arc<GroupError>>(&error).as_ref(), expected);
    }

    #[test]
    fn a_group_gathers_parts_of_any_length() {
        for lengths in [
            vec![3],
            vec![0],
            vec![2, 0, 5],
            vec![0, 0],
            vec![1, 4, 0, 2],
        ] {
            let part = |rank: usize| vec![u8::try_from(rank + 1).unwrap(); lengths[rank]];
            let all: Vec<u8> = (0..lengths.len()).flat_map(part).collect();
            let got = each(lengths.len(), |end| {
                assert_eq!(end.ranks(), lengths.len());
                let mut given = part(end.rank());
                let ticket = end.submit(7, &given, &lengths, later()).unwrap();
                // What was given is copied already.
                given.fill(0xee);
                let mut into = vec![0xee; all.len()];
                end.wait(ticket, &mut into, later()).unwrap();
                into
            });
            assert!(got.iter().all(|got| *got == all), "{lengths:?}: {got:?}");
        }
    }

    #[test]
    fn gathers_under_way_are_kept_apart_by_their_tags() {
        let got = each(3, |end| {
            let rank = u8::try_from(end.rank()).unwrap();
            // Every rank submits and waits in an order of its own, and uses the tags again.
            (0..20).all(|round| {
                let mut tags = [0_u8, 1, 2];
                tags.rotate_left(end.rank());
                let tickets = tags.map(|tag| {
                    let part = [tag, rank, round];
                    end.submit(tag.into(), &part, &[3; 3], later()).unwrap()
                });
                (tags.into_iter().zip(tickets)).rev().all(|(tag, ticket)| {
                    let mut into = [0; 9];
                    end.wait(ticket, &mut into, later()).unwrap();
                    into == [tag, 0, round, tag, 1, round, tag, 2, round]
                })
            })
        });
        assert_eq!(got, [true; 3]);
    }

    #[test]
    fn a_rank_that_leaves_ends_the_group() {
        let [a, b, c] = <[Member; 3]>::try_from(group(3)).ok().unwrap();
        let whole = [&a, &b, &c].map(|end| end.submit(1, &[4], &[1; 3], later()).unwrap());
        let [first, second] = [&a, &b].map(|end| end.submit(2, &[5], &[1; 3], later()).unwrap());
        thread::scope(|scope| {
            let waiting = scope.spawn(|| a.wait(first, &mut [0; 3], later()));
            drop(c);
            assert_lost(waiting.join().unwrap(), &GroupError::Left(2));
        });
        assert_lost(b.wait(second, &mut [0; 3], later()), &GroupError::Left(2));
        assert_lost(b.submit(3, &[], &[0; 3], later()), &GroupError::Left(2));
        // Every part of this one was in.
        for (end, ticket) in [&a, &b].into_iter().zip(whole) {
            let mut into = [0; 3];
            end.wait(ticket, &mut into, later()).unwrap();
            assert_eq!(into, [4; 3]);
        }
    }

    #[test]
    fn a_rank_that_fails_fails_every_ticket() {
        let [a, b] = <[Member; 2]>::try_from(group(2)).ok().unwrap();
        let whole = [&a, &b].map(|end| end.submit(1, &[4], &[1; 2], later()).unwrap());
        let lacking = a.submit(2, &[4], &[1; 2], later()).unwrap();
        b.fail("out of paper");
        for ticket in whole.into_iter().chain([lacking]) {
            assert_lost(
                a.wait(ticket, &mut [0; 2], later()),
                &GroupError::Aborted("out of paper".into()),
            );
        }
        // The first reason stays.
        a.fail("another");
        drop(b);
        assert_lost(
            a.submit(3, &[], &[0; 2], later()),
            &GroupError::Aborted("out of paper".into()),
        );
    }

    #[test]
    fn a_deadline_ends_the_group() {
        let [a, b, c] = <[Member; 3]>::try_from(group(3)).ok().unwrap();
        let [first, second] = [&a, &b].map(|end| end.submit(1, &[1], &[1; 3], later()).unwrap());
        thread::scope(|scope| {
            let waiting = scope.spawn(|| b.wait(second, &mut [0; 3], later()));
            let soon = Instant::now() + Duration::from_millis(10);
            for error in [
                a.wait(first, &mut [0; 3], soon).unwrap_err(),
                waiting.join().unwrap().unwrap_err(),
                c.submit(1, &[1], &[1; 3], later()).unwrap_err(),
            ] {
                assert!(error.is_lost());
                assert_matches!(error, Error::Transport(TransportError::DeadlineLost(_)));
            }
        });
    }

    #[test]
    fn a_part_given_after_its_deadline_ends_the_group() {
        let [a, b] = <[Member; 2]>::try_from(group(2)).ok().unwrap();
        let first = a.submit(1, &[1], &[1; 2], later()).unwrap();
        // The last part, which would complete it.
        let why = &GroupError::SubmitDeadline { rank: 1, tag: 1 };
        assert_lost(b.submit(1, &[1], &[1; 2], Instant::now()), why);
        assert_lost(a.wait(first, &mut [0; 2], later()), why);
        assert_lost(a.submit(2, &[1], &[1; 2], later()), why);
    }

    #[test]
    fn a_wait_past_its_deadline_fails_though_every_part_is_in() {
        let [a, b] = <[Member; 2]>::try_from(group(2)).ok().unwrap();
        let [first, second] = [&a, &b].map(|end| end.submit(1, &[1], &[1; 2], later()).unwrap());
        let why = &GroupError::WaitDeadline {
            rank: 0,
            tag: 1,
            missing: vec![],
        };
        assert_lost(a.wait(first, &mut [0; 2], Instant::now()), why);
        assert_lost(b.wait(second, &mut [0; 2], later()), why);
    }

    #[test]
    fn lengths_that_disagree_fail_the_gather_for_all() {
        for (part, lengths, why) in [
            (
                &[1, 2][..],
                &[1, 2, 2][..],
                &GroupError::Layout {
                    rank: 1,
                    tag: 1,
                    lengths: vec![1, 2, 2],
                    others: vec![1, 2, 3],
                },
            ),
            (
                &[1],
                &[1, 2, 3],
                &GroupError::Part {
                    rank: 1,
                    ranks: 3,
                    tag: 1,
                    given: 1,
                    lengths: vec![1, 2, 3],
                },
            ),
            (
                &[1, 2],
                &[1, 2],
                &GroupError::Part {
                    rank: 1,
                    ranks: 3,
                    tag: 1,
                    given: 2,
                    lengths: vec![1, 2],
                },
            ),
        ] {
            let [a, b, c] = <[Member; 3]>::try_from(group(3)).ok().unwrap();
            let ticket = a.submit(1, &[1], &[1, 2, 3], later()).unwrap();
            assert_lost(b.submit(1, part, lengths, later()), why);
            assert_lost(a.wait(ticket, &mut [0; 6], later()), why);
            assert_lost(c.submit(1, &[1; 3], &[1, 2, 3], later()), why);
        }
    }

    #[test]
    fn a_tag_under_way_takes_one_part_of_each_rank() {
        let [a, b] = <[Member; 2]>::try_from(group(2)).ok().unwrap();
        let _first = a.submit(1, &[1], &[1; 2], later()).unwrap();
        assert_lost(
            a.submit(1, &[1], &[1; 2], later()),
            &GroupError::Duplicate { rank: 0, tag: 1 },
        );
        assert_lost(
            b.submit(1, &[1], &[1; 2], later()),
            &GroupError::Duplicate { rank: 0, tag: 1 },
        );
    }

    #[test]
    fn a_buffer_of_another_length_ends_the_group() {
        for room in [1, 3] {
            let [a, b] = <[Member; 2]>::try_from(group(2)).ok().unwrap();
            let [first, second] =
                [&a, &b].map(|end| end.submit(1, &[1], &[1; 2], later()).unwrap());
            let why = GroupError::Destination {
                rank: 0,
                tag: 1,
                bytes: 2,
                room,
            };
            assert_lost(a.wait(first, &mut vec![0; room], later()), &why);
            assert_lost(b.wait(second, &mut [0; 2], later()), &why);
        }
    }

    #[test]
    fn sums_are_added_in_the_ranks_order_and_rounded_once() {
        // In another order the first would be 1; rounded after each rank, the second would stay 1.
        let least = 2_f32.powi(-9);
        let parts = [
            [1.0, 1.0, -0.0],
            [2_f32.powi(25), least, -0.0],
            [-2_f32.powi(25), least + 2_f32.powi(-20), -0.0],
        ];
        for (dtype, second) in [
            (DType::F32, 1.0 + 2.0 * least + 2_f32.powi(-20)),
            (DType::F16, 1.0 + 2.0 * least),
            (DType::BF16, 1.0 + 2_f32.powi(-7)),
        ] {
            let want = [0.0, second, -0.0].map(f32::to_bits);
            for _ in 0..10 {
                let got = each(3, |end| {
                    let ticket = end.submit_sum(1, &parts[end.rank()], later()).unwrap();
                    let mut into = [f32::NAN; 3];
                    end.wait_sum(ticket, dtype, &mut into, later()).unwrap();
                    into.map(f32::to_bits)
                });
                assert_eq!(got, [want; 3], "{dtype:?}");
            }
        }
    }

    #[test]
    fn a_rank_alone_sums_to_its_own_part() {
        let end = group(1).remove(0);
        let ticket = end.submit_sum(1, &[0.1, -0.0], later()).unwrap();
        let mut into = [0.0; 2];
        end.wait_sum(ticket, DType::F32, &mut into, later())
            .unwrap();
        assert_eq!(into.map(f32::to_bits), [0.1, -0.0].map(f32::to_bits));
    }

    #[test]
    fn a_sum_of_whole_numbers_ends_the_group() {
        let [a, b] = <[Member; 2]>::try_from(group(2)).ok().unwrap();
        let [first, second] = [&a, &b].map(|end| end.submit_sum(1, &[1.0], later()).unwrap());
        let error = a
            .wait_sum(first, DType::U32, &mut [0.0], later())
            .unwrap_err();
        assert!(error.is_lost());
        assert_matches!(
            cause(&error),
            SumType {
                rank: 0,
                dtype: DType::U32
            }
        );
        let peer = b
            .wait_sum(second, DType::F32, &mut [0.0], later())
            .unwrap_err();
        assert!(peer.is_lost());
        assert_matches!(
            cause::<Arc<GroupError>>(&peer).as_ref(),
            GroupError::Aborted(_)
        );
    }
}
