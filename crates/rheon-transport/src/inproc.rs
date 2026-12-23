//! Both ends of a link in one process, by channels, copying bytes. Dropping the serving end fails the requests that wait.
//! And every end of a group in one process, by shared memory, copying bytes in and out.

use std::{
    collections::HashMap,
    sync::{
        Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError,
        mpsc::{self, Receiver, RecvTimeoutError, Sender},
    },
    time::Instant,
};

use rheon_core::{Error, Result};

use crate::{Group, Request, Requests, Serves};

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
    /// Until it is stopped.
    to: Mutex<Option<Sender<Message>>>,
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
        Requester {
            to: Mutex::new(Some(to)),
        },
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

/// This end was stopped: it sends nothing more.
fn ended() -> Error {
    Error::Lost("the link was stopped".into())
}

fn late() -> Error {
    Error::Backend("a link's deadline passed".into())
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
        let (reply, ticket) = mpsc::channel();
        let message = Message::Request(Incoming {
            tag,
            bytes: request.to_vec(),
            reply,
        });
        let to = self.to.lock().unwrap_or_else(PoisonError::into_inner);
        let to = to.as_ref().ok_or_else(ended)?;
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

    fn stop(&self, _: Option<Instant>) -> Result<()> {
        let to = self
            .to
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        // A peer that is gone has stopped already.
        drop(to.map(|to| to.send(Message::Stop)));
        Ok(())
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
    Left(String),
    /// A rank failed: none can.
    Failed(String),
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
    fn failed(&self, state: &mut State, why: String) -> Error {
        self.end(state, End::Failed(why.clone()));
        Error::Lost(why)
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
            return Err(Error::Lost(why.clone()));
        }
        if Instant::now() >= until {
            let why = format!("rank {rank} ran out of time to give its part to gather {tag}");
            return Err(self.shared.failed(&mut state, why));
        }
        if lengths.len() != self.ranks || lengths[rank] != given {
            let why = format!(
                "rank {rank} of {} gave gather {tag} {given} bytes and the lengths {lengths:?}",
                self.ranks
            );
            return Err(self.shared.failed(&mut state, why));
        }
        let gather = state.under_way.entry(tag);
        let gather = Arc::clone(gather.or_insert_with(|| Arc::new(Gather::new(lengths))));
        if gather.lengths != lengths {
            let others = &gather.lengths;
            let why =
                format!("rank {rank} gave gather {tag} the lengths {lengths:?}, not {others:?}");
            return Err(self.shared.failed(&mut state, why));
        }
        if gather.parts[rank].set(part).is_err() {
            let why = format!("rank {rank} gave gather {tag} two parts");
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
            let why =
                format!("rank {rank} waits for gather {tag}'s {bytes} bytes with room for {room}");
            return Err(self.shared.failed(&mut state, why));
        }
        loop {
            let left = until.saturating_duration_since(Instant::now());
            let complete = gather.is_complete();
            match &state.end {
                Some(End::Failed(why)) => return Err(Error::Lost(why.clone())),
                Some(End::Left(why)) if !complete => return Err(Error::Lost(why.clone())),
                _ if left.is_zero() => {
                    let missing: Vec<_> = gather.missing().collect();
                    let lacks = if complete {
                        String::new()
                    } else {
                        format!(", which lacks the parts of ranks {missing:?}")
                    };
                    let why = format!("rank {rank} ran out of time for gather {tag}{lacks}");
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
        self.shared
            .end(&mut self.shared.lock(), End::Failed(why.into()));
    }
}

impl Drop for Member {
    fn drop(&mut self) {
        let left = End::Left(format!("rank {} has left the group", self.rank));
        self.shared.end(&mut self.shared.lock(), left);
    }
}

#[cfg(test)]
mod tests {
    use std::{assert_matches, thread, time::Duration};

    use rheon_core::DType;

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
        requester.stop(None).unwrap();
        serving.join().unwrap();
        // The serving end is gone: a request fails, and the link is lost.
        assert_matches!(requester.submit(3, &[], 0, None), Err(Error::Lost(_)));
    }

    /// A link that was stopped takes no request, though its other end is there; one sent before is served.
    #[test]
    fn a_stopped_link_takes_no_further_request() {
        let (requester, server) = link();
        let before = requester.submit(1, &[1], 1, None).unwrap();
        requester.stop(None).unwrap();
        requester.stop(None).unwrap();
        assert_matches!(requester.submit(2, &[2], 1, None), Err(Error::Lost(_)));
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

    /// Checks that `result` failed with the group, for a reason that says `why`.
    #[track_caller]
    fn assert_lost<V>(result: Result<V>, why: &str) {
        match result {
            Err(Error::Lost(reason)) => assert!(reason.contains(why), "{reason}"),
            Err(error) => panic!("{error:?}"),
            Ok(_) => panic!("nothing failed"),
        }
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
            assert_lost(waiting.join().unwrap(), "rank 2 has left");
        });
        assert_lost(b.wait(second, &mut [0; 3], later()), "rank 2 has left");
        assert_lost(b.submit(3, &[], &[0; 3], later()), "rank 2 has left");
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
            assert_lost(a.wait(ticket, &mut [0; 2], later()), "out of paper");
        }
        // The first reason stays.
        a.fail("another");
        drop(b);
        assert_lost(a.submit(3, &[], &[0; 2], later()), "out of paper");
    }

    #[test]
    fn a_deadline_ends_the_group() {
        let [a, b, c] = <[Member; 3]>::try_from(group(3)).ok().unwrap();
        let [first, second] = [&a, &b].map(|end| end.submit(1, &[1], &[1; 3], later()).unwrap());
        thread::scope(|scope| {
            let waiting = scope.spawn(|| b.wait(second, &mut [0; 3], later()));
            let soon = Instant::now() + Duration::from_millis(10);
            let why = "rank 0 ran out of time for gather 1, which lacks the parts of ranks [2]";
            assert_lost(a.wait(first, &mut [0; 3], soon), why);
            assert_lost(waiting.join().unwrap(), why);
            assert_lost(c.submit(1, &[1], &[1; 3], later()), why);
        });
    }

    #[test]
    fn a_part_given_after_its_deadline_ends_the_group() {
        let [a, b] = <[Member; 2]>::try_from(group(2)).ok().unwrap();
        let first = a.submit(1, &[1], &[1; 2], later()).unwrap();
        // The last part, which would complete it.
        let why = "rank 1 ran out of time to give its part to gather 1";
        assert_lost(b.submit(1, &[1], &[1; 2], Instant::now()), why);
        assert_lost(a.wait(first, &mut [0; 2], later()), why);
        assert_lost(a.submit(2, &[1], &[1; 2], later()), why);
    }

    #[test]
    fn a_wait_past_its_deadline_fails_though_every_part_is_in() {
        let [a, b] = <[Member; 2]>::try_from(group(2)).ok().unwrap();
        let [first, second] = [&a, &b].map(|end| end.submit(1, &[1], &[1; 2], later()).unwrap());
        let why = "rank 0 ran out of time for gather 1";
        assert_lost(a.wait(first, &mut [0; 2], Instant::now()), why);
        assert_lost(b.wait(second, &mut [0; 2], later()), why);
    }

    #[test]
    fn lengths_that_disagree_fail_the_gather_for_all() {
        for (part, lengths, why) in [
            (
                &[1, 2][..],
                &[1, 2, 2][..],
                "the lengths [1, 2, 2], not [1, 2, 3]",
            ),
            (&[1], &[1, 2, 3], "1 bytes and the lengths [1, 2, 3]"),
            (&[1, 2], &[1, 2], "rank 1 of 3"),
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
        assert_lost(a.submit(1, &[1], &[1; 2], later()), "two parts");
        assert_lost(b.submit(1, &[1], &[1; 2], later()), "two parts");
    }

    #[test]
    fn a_buffer_of_another_length_ends_the_group() {
        for room in [1, 3] {
            let [a, b] = <[Member; 2]>::try_from(group(2)).ok().unwrap();
            let [first, second] =
                [&a, &b].map(|end| end.submit(1, &[1], &[1; 2], later()).unwrap());
            let why = format!("2 bytes with room for {room}");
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
        assert_lost(a.wait_sum(first, DType::U32, &mut [0.0], later()), "U32");
        assert_lost(b.wait_sum(second, DType::F32, &mut [0.0], later()), "U32");
    }
}
