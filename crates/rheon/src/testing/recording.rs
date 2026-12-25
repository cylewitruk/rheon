//! Links that record what they carry, at either end, around any link the builder takes: each message's tag, its request's bytes and its
//! reply's, in order. A record can be written to a file, read back, and its requests replayed against a rank that serves alone. The
//! serving end may also refuse an expert that its placement doesn't give it, once it has been told the placement. And a guesser that
//! records each layer's whole route on the rank that routes ([`RouteRecorder`]), from which the exchanges a placement asks for follow.

use std::{
    fs, io,
    path::Path,
    sync::{
        Arc, Mutex, PoisonError,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
};

use rheon_core::{
    Backend, Error, ExpertKey, ExpertStore, FromFiles, Guesses, Need, Observing, Result, Routing,
    TensorSource, TransportError,
};
use rheon_parallel_expert::{Copied, Placement, unpack};
use rheon_transport::{Request as _, Requests, Serves};
use serde_json::Value;

use crate::builder::{
    MakeRequesting, MakeServing, Requesting, ServingLink,
    family::ExpertSource,
    guesser::{GuessFor, MakeGuesser},
    link::MakeLink,
};

/// This rank was asked to serve an expert it does not own.
#[derive(Debug, thiserror::Error)]
#[error("an expert of another rank")]
pub struct Refused;

/// A peer's rejection already contains its diagnostic as wire data.
fn reason(error: &Error) -> String {
    match error.primary() {
        Error::Transport(TransportError::Rejected(why)) => why.clone(),
        _ => error.to_string(),
    }
}

/// One message a link carried: its tag, its request's bytes, and its reply's, or the failure it was answered with.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Exchanged {
    /// Its tag.
    pub tag: u64,
    /// The request's bytes.
    pub request: Vec<u8>,
    /// The reply's bytes, or why it failed.
    pub reply: std::result::Result<Vec<u8>, String>,
}

/// What a link carried, in order, shared with whoever reads it once the link has ended.
pub type Record = Arc<Mutex<Vec<Exchanged>>>;

/// What `record` holds now.
pub fn exchanged(record: &Record) -> Vec<Exchanged> {
    record
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone()
}

/// Refuses, on the serving end, an expert that the placement doesn't give this rank: the placement and the rank's number.
pub type Refusing = (Placement, u16);

/// Makes what `M` makes, recording what it carries in a record of its own.
pub struct Recording<M> {
    inner: M,
    record: Record,
    refusing: Option<Refusing>,
}

impl<M> Recording<M> {
    /// What `inner` makes, recorded; and the record.
    pub fn new(inner: M) -> (Self, Record) {
        let record = Record::default();
        let made = Self {
            inner,
            record: Arc::clone(&record),
            refusing: None,
        };
        (made, record)
    }

    /// The same, refusing on the serving end an expert that `placement` doesn't give rank `rank`, once it is told the placement.
    #[must_use]
    pub fn refusing(mut self, placement: Placement, rank: u16) -> Self {
        self.refusing = Some((placement, rank));
        self
    }
}

impl<M: MakeLink> MakeLink for Recording<M> {
    type Settings = M::Settings;
}

impl<B: Backend, M: MakeRequesting<B>> MakeRequesting<B> for Recording<M> {
    type Link = Recorded<M::Link>;

    fn requesting(self, backend: &Arc<B>, settings: &M::Settings) -> Result<Self::Link> {
        let link = self.inner.requesting(backend, settings)?;
        Ok(Recorded::new(link, self.record, self.refusing))
    }
}

impl<B: Backend, M: MakeServing<B>> MakeServing<B> for Recording<M> {
    type Link = Recorded<M::Link>;

    fn serving(self, backend: &Arc<B>, settings: &M::Settings) -> Result<Self::Link> {
        let link = self.inner.serving(backend, settings)?;
        Ok(Recorded::new(link, self.record, self.refusing))
    }
}

/// A link that records what it carries.
pub struct Recorded<L> {
    link: L,
    record: Record,
    /// Of the serving end, what it refuses once it has been told the placement.
    refusing: Option<Refusing>,
    /// Whether the placement has been told: the hello's last message, tagged 0, has been answered.
    told: AtomicBool,
}

impl<L> Recorded<L> {
    fn new(link: L, record: Record, refusing: Option<Refusing>) -> Self {
        Self {
            link,
            record,
            refusing,
            told: AtomicBool::new(false),
        }
    }

    /// Adds a message to the record, its reply yet to come; its place.
    fn sent(&self, tag: u64, request: &[u8]) -> usize {
        let mut record = self.record.lock().unwrap_or_else(PoisonError::into_inner);
        record.push(Exchanged {
            tag,
            request: request.to_vec(),
            reply: Err("no reply yet".into()),
        });
        record.len() - 1
    }

    /// The reply to the message at `at`.
    fn replied(&self, at: usize, reply: std::result::Result<Vec<u8>, String>) {
        self.record.lock().unwrap_or_else(PoisonError::into_inner)[at].reply = reply;
    }
}

impl<L: Requests> Requests for Recorded<L> {
    type Ticket = (L::Ticket, usize);

    fn submit(
        &self,
        tag: u64,
        request: &[u8],
        reply: usize,
        until: Option<Instant>,
    ) -> Result<Self::Ticket> {
        let ticket = self.link.submit(tag, request, reply, until)?;
        Ok((ticket, self.sent(tag, request)))
    }

    fn wait(
        &self,
        (ticket, at): Self::Ticket,
        into: &mut [u8],
        until: Option<Instant>,
    ) -> Result<usize> {
        let waited = self.link.wait(ticket, into, until);
        let reply = match &waited {
            Ok(got) => Ok(into[..*got].to_vec()),
            Err(error) => Err(reason(error)),
        };
        self.replied(at, reply);
        waited
    }

    fn stop(&self, until: Option<Instant>) -> Result<()> {
        self.link.stop(until)
    }

    fn abort(&self, why: &str) {
        self.link.abort(why);
    }

    fn lost(&self) -> Option<Error> {
        self.link.lost()
    }
}

impl<B: Backend, L: Requesting<B>> Requesting<B> for Recorded<L> {
    type Exchange = Copied;
    type Counts = L::Counts;

    fn counts(&self) -> Option<Arc<L::Counts>> {
        self.link.counts()
    }

    fn report(counts: &L::Counts) -> Value {
        L::report(counts)
    }

    fn close(self, until: Option<Instant>) -> Result<()> {
        self.link.close(until)
    }
}

impl<L: Serves> Serves for Recorded<L> {
    type Request = L::Request;

    fn next(&self, until: Option<Instant>) -> Result<Option<Self::Request>> {
        let Some(request) = self.link.next(until)? else {
            return Ok(None);
        };
        let Some((placement, rank)) = &self.refusing else {
            return Ok(Some(request));
        };
        if !self.told.load(Ordering::Acquire) {
            return Ok(Some(request));
        }
        let asked = unpack(request.bytes());
        let theirs = asked.is_some_and(|asked| {
            asked.picks.picks.iter().any(|&(_, expert)| {
                placement.owner(ExpertKey {
                    layer: asked.layer,
                    expert,
                }) != *rank
            })
        });
        if theirs {
            let at = self.sent(request.tag(), request.bytes());
            let why = Refused.to_string();
            self.link.fail(request, &why)?;
            self.replied(at, Err(why));
            return Err(Error::request(Refused));
        }
        Ok(Some(request))
    }

    fn reply(&self, request: Self::Request, reply: &[u8]) -> Result<()> {
        let (tag, at) = (request.tag(), self.sent(request.tag(), request.bytes()));
        self.link.reply(request, reply)?;
        self.replied(at, Ok(reply.to_vec()));
        if tag == 0 {
            self.told.store(true, Ordering::Release);
        }
        Ok(())
    }

    fn fail(&self, request: Self::Request, why: &str) -> Result<()> {
        let at = self.sent(request.tag(), request.bytes());
        self.link.fail(request, why)?;
        self.replied(at, Err(why.into()));
        Ok(())
    }

    fn abort(&self, why: &str) {
        self.link.abort(why);
    }

    fn lost(&self) -> Option<Error> {
        self.link.lost()
    }
}

impl<B: Backend, L: ServingLink<B>> ServingLink<B> for Recorded<L> {
    type Reads = Copied;

    fn in_place(&self) -> u64 {
        self.link.in_place()
    }

    fn report(&self) -> Value {
        self.link.report()
    }

    fn close(self, until: Option<Instant>) -> Result<()> {
        self.link.close(until)
    }
}

/// Writes `exchanged` to `path`: each message's tag, its request, and its reply or why it failed, as lengths and bytes.
pub fn write(path: &Path, exchanged: &[Exchanged]) -> io::Result<()> {
    let mut bytes = Vec::new();
    let mut put = |part: &[u8]| {
        bytes.extend_from_slice(&(part.len() as u64).to_le_bytes());
        bytes.extend_from_slice(part);
    };
    for one in exchanged {
        put(&one.tag.to_le_bytes());
        put(&one.request);
        match &one.reply {
            Ok(reply) => {
                put(&[0]);
                put(reply);
            }
            Err(why) => {
                put(&[1]);
                put(why.as_bytes());
            }
        }
    }
    fs::write(path, bytes)
}

/// What [`write`] wrote to `path`. A record cut short, or with a reply of no kind it writes, fails.
pub fn read(path: &Path) -> io::Result<Vec<Exchanged>> {
    let bytes = fs::read(path)?;
    let mut rest = bytes.as_slice();
    let mut exchanged = Vec::new();
    while !rest.is_empty() {
        let tag = part(&mut rest)?;
        let tag = u64::from_le_bytes(
            tag.try_into()
                .map_err(|_| broken("with a tag of another size"))?,
        );
        let request = part(&mut rest)?.to_vec();
        let kind = part(&mut rest)?;
        let reply = part(&mut rest)?.to_vec();
        let reply = match kind {
            [0] => Ok(reply),
            [1] => Err(String::from_utf8_lossy(&reply).into_owned()),
            _ => return Err(broken("with a reply of no kind")),
        };
        exchanged.push(Exchanged {
            tag,
            request,
            reply,
        });
    }
    Ok(exchanged)
}

/// The next part of a record in `rest`, its length and then as many bytes, all within `rest`; `rest` is left after it.
fn part<'a>(rest: &mut &'a [u8]) -> io::Result<&'a [u8]> {
    let (len, after) = rest
        .split_first_chunk::<8>()
        .ok_or_else(|| broken("cut short"))?;
    let len = u64::from_le_bytes(*len);
    let len = usize::try_from(len).map_err(|_| broken("cut short"))?;
    let (part, after) = after
        .split_at_checked(len)
        .ok_or_else(|| broken("cut short"))?;
    *rest = after;
    Ok(part)
}

/// A record that is broken, as `what` says.
fn broken(what: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, format!("a record {what}"))
}

/// Sends each of `exchanged`'s requests over `link` in turn, as recorded, and what each was answered: the same record, made anew.
pub fn replay(link: &impl Requests, exchanged: &[Exchanged]) -> Result<Vec<Exchanged>> {
    let mut again = Vec::with_capacity(exchanged.len());
    for one in exchanged {
        let room = one.reply.as_ref().map_or(1 << 20, Vec::len);
        let ticket = link.submit(one.tag, &one.request, room, None)?;
        let mut into = vec![0; room];
        let reply = match link.wait(ticket, &mut into, None) {
            Ok(got) => Ok(into[..got].to_vec()),
            Err(error) => Err(reason(&error)),
        };
        again.push(Exchanged {
            tag: one.tag,
            request: one.request.clone(),
            reply,
        });
    }
    Ok(again)
}

/// Makes a guesser that guesses nothing and records each layer's whole route on the rank that routes, in order.
#[derive(Clone, Debug, Default)]
pub struct RouteRecorder(pub Arc<Mutex<Vec<(u16, Routing)>>>);

impl RouteRecorder {
    /// What it has recorded: each layer's route, as the rank that routes was shown them.
    pub fn routes(&self) -> Vec<(u16, Routing)> {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

/// The guesser a [`RouteRecorder`] makes.
pub struct RecordedRoutes(Arc<Mutex<Vec<(u16, Routing)>>>);

impl Guesses for RecordedRoutes {
    fn observing(&self) -> Observing {
        Observing {
            router_input: false,
            picks: Need::Required,
        }
    }

    fn picked(&self, layer: u16, route: &Routing) {
        let mut routes = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        routes.push((layer, route.clone()));
    }
}

impl<B, S, M, Q> MakeGuesser<B, S, M, Q> for RouteRecorder
where
    B: Backend,
    S: ExpertStore<B> + 'static,
    M: ExpertSource<Q>,
    Q: FromFiles,
{
    type Settings = ();
    type Guesses = RecordedRoutes;

    fn guesser<'a, T: TensorSource + 'a>(
        self,
        _: &GuessFor<'_, S>,
        _: &M::Prepared<'a, T>,
        (): &(),
    ) -> Result<Option<RecordedRoutes>> {
        Ok(Some(RecordedRoutes(self.0)))
    }
}

#[cfg(test)]
mod tests {
    use rheon_testing::folder::Folder;

    use super::*;

    fn some() -> Vec<Exchanged> {
        vec![
            Exchanged {
                tag: 3,
                request: vec![1, 2, 3],
                reply: Ok(vec![4; 5]),
            },
            Exchanged {
                tag: 0,
                request: Vec::new(),
                reply: Err("not this one".into()),
            },
        ]
    }

    #[test]
    fn a_record_reads_back_as_written() {
        let at = Folder::new("record");
        let path = at.0.join("one.rec");
        write(&path, &some()).unwrap();
        assert_eq!(read(&path).unwrap(), some());
        write(&path, &[]).unwrap();
        assert_eq!(read(&path).unwrap(), []);
    }

    #[test]
    fn a_broken_record_fails() {
        let at = Folder::new("broken");
        let path = at.0.join("one.rec");
        write(&path, &some()).unwrap();
        let whole = fs::read(&path).unwrap();
        // Cut anywhere but between messages.
        for cut in [3, 9, whole.len() - 1] {
            fs::write(&path, &whole[..cut]).unwrap();
            assert!(read(&path).is_err(), "cut at {cut}");
        }
        // A reply of another kind than an answer or a failure: the byte of the first message's kind.
        let mut other = whole.clone();
        let kind = (8 + 8) + (8 + 3) + 8;
        other[kind] = 7;
        fs::write(&path, &other).unwrap();
        assert!(read(&path).is_err());
        // A part longer than any record holds.
        let mut long = whole;
        long[..8].copy_from_slice(&u64::MAX.to_le_bytes());
        fs::write(&path, &long).unwrap();
        assert!(read(&path).is_err());
    }
}
