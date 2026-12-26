//! Messages without copies on the small channel: the end that asks sends its requests from registered memory and its replies land in
//! an arena of the backend's pinned memory, where the device reads them; the end that serves claims its requests where they landed.
//!
//! Its `unsafe` code: memory given to jaccl-rs, parts of it cut as buffers, and a request's bytes read where they landed. Each says
//! why it holds.

use std::{
    fmt,
    ops::Range,
    sync::{
        Arc, Mutex, PoisonError,
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
    time::Instant,
};

use jaccl_rs::{
    Channel, Lease, Link as JacclLink, RegionError, Sent, ZeroCopy, channel::HEADER_BYTES,
};
use rheon_core::{
    BufferWriter as _, DType, DeviceBuffer as _, Error, Frozen, Landed, Pins, Result, Signal as _,
    TensorDesc, TransportError,
};
use rheon_transport::{Lands, Lengths, Sending, ServesInPlace, Writer};

use crate::{ANSWERED, Channels, FAILED, Holds, Link, Own, Request, Traffic};

/// Invalid or incomplete zero-copy exchange.
#[derive(Debug, thiserror::Error)]
pub enum LandingError {
    /// No slot can hold this request.
    #[error("the request fits no peer slot")]
    NoSlot,
    /// The request exceeds its reserved memory.
    #[error("a part too small for the request")]
    ShortPart,
    /// An outstanding ticket was abandoned.
    #[error("a reply to land that nobody claimed")]
    Unclaimed,
    /// This ticket was consumed.
    #[error("a reply claimed twice")]
    Claimed,
    /// A reply has the wrong length or lies outside the reserved arena.
    #[error("a reply of {bytes} bytes for {expected}, or one outside the arena")]
    InvalidReply {
        /// Reply length.
        bytes: usize,
        /// Expected length.
        expected: usize,
    },
}

/// Receive slots of a small channel whose messages land in an arena.
pub const ARENA_SLOTS: usize = 32;
/// Of those, the most that may be held at once: one is always posted.
const HELD: usize = ARENA_SLOTS - 1;
/// Replies that may be on their way to, or in, the arena at once: fewer than may be held, so that none is copied out, and one slot is
/// left for the stop.
const CREDITS: usize = HELD - 1;
/// Parts of registered memory that requests are sent from.
const SEND_PARTS: usize = 4;

/// What a link keeps for its small channel: nothing ([`Copies`]) or what messages without copies need ([`Zero`]).
pub trait Mode<L: JacclLink>: Send + Sync + 'static {
    /// Whether requests that are copied may go on the small channel.
    fn copies_on_small(&self) -> bool;
    /// Whether the small channel's messages are claimed where they landed.
    fn leases(&self) -> bool;
    /// A request whose reply takes two of the small channel's slots went on the large one, as only those whose replies land go there.
    fn moved(&self) {}
    /// The link ends.
    fn ended(&self) {}
}

/// A small channel that copies, both ways.
#[derive(Debug, Default)]
pub struct Copies;

impl<L: JacclLink> Mode<L> for Copies {
    fn copies_on_small(&self) -> bool {
        true
    }

    fn leases(&self) -> bool {
        false
    }
}

/// How many exchanges went how, as they go on.
#[derive(Debug, Default)]
pub struct Counts {
    /// Replies that landed in the arena.
    pub landed: AtomicU64,
    /// Requests copied as the arena had no room.
    pub no_credit: AtomicU64,
    /// Requests copied as no part of registered memory was free.
    pub no_part: AtomicU64,
    /// Parts of registered memory whose sends couldn't be taken back before the link ended.
    pub lost: AtomicU64,
    /// Requests read where they landed, on the end that serves.
    pub in_place: AtomicU64,
    /// Requests whose replies take two of the small channel's slots, copied on the large one: the small one carries only those
    /// whose replies land, in one.
    pub moved: AtomicU64,
}

/// A small channel without copies, with pinned memory of `B`'s; a link without a small channel has none, and copies.
pub struct Zero<B: Pins, L: JacclLink>(Option<Arc<On<B, L>>>);

impl<B: Pins, L: JacclLink> fmt::Debug for Zero<B, L> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Zero").field(&self.0).finish()
    }
}

impl<B: Pins, L: JacclLink + 'static> Zero<B, L> {
    /// What `channel`, whose messages land in `arena`, keeps; on the end that `asks`, with parts of `backend`'s pinned memory to send
    /// requests of up to `request` bytes from.
    pub fn new(
        backend: &Arc<B>,
        channel: &Channel<L>,
        arena: B::Pinned,
        (asks, request): (bool, usize),
    ) -> Result<Self> {
        On::new(backend, channel, arena, (asks, request)).map(|on| Self(Some(Arc::new(on))))
    }

    /// Without a small channel: every request copies.
    pub const fn none() -> Self {
        Self(None)
    }

    /// Bytes of its arena and of the memory that requests are sent from.
    pub fn pinned(&self) -> usize {
        self.0.as_ref().map_or(0, |on| {
            let sends = on.sends_memory.as_ref();
            on.len + sends.map_or(0, |memory| B::bytes(memory).1)
        })
    }

    /// How its exchanges went, as they go on and once the link has ended; none without a small channel.
    pub fn counts(&self) -> Option<Arc<Counts>> {
        self.0.as_ref().map(|on| Arc::clone(&on.counts))
    }
}

impl<B: Pins, L: JacclLink + 'static> Mode<L> for Zero<B, L> {
    /// On the end that asks, the small channel carries only requests whose replies land, so that every reply in the arena has a
    /// credit.
    fn copies_on_small(&self) -> bool {
        self.0.as_ref().is_none_or(|on| !on.asks)
    }

    fn leases(&self) -> bool {
        self.0.is_some()
    }

    fn moved(&self) {
        if let Some(on) = &self.0 {
            on.counts.moved.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn ended(&self) {
        if let Some(on) = &self.0 {
            on.ended();
        }
    }
}

/// What a small channel without copies keeps.
pub struct On<B: Pins, L: JacclLink> {
    /// The arena that the small channel's messages land in, and where its bytes are.
    arena: B::Pinned,
    base: usize,
    len: usize,
    /// On the end that asks: free parts of registered memory, those whose sends aren't done yet, and the credits taken.
    sends: Mutex<Vec<L::Buf>>,
    sending: Mutex<Vec<Sent<L>>>,
    credits: Arc<AtomicUsize>,
    asks: bool,
    /// How exchanges went.
    counts: Arc<Counts>,
    /// The registered memory parts are cut from, kept while the link lives.
    sends_memory: Option<B::Pinned>,
    /// What places and completions of replies that land are made of.
    backend: Arc<B>,
}

impl<B: Pins, L: JacclLink> fmt::Debug for On<B, L> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("On")
            .field("len", &self.len)
            .field("asks", &self.asks)
            .field("counts", &self.counts)
            .finish_non_exhaustive()
    }
}

/// The zero-copy mode of a small channel that receives in slots of `slot` bytes, and its arena of `backend`'s pinned memory, zeroed.
pub fn arena<B: Pins>(backend: &B, slot: usize) -> Result<(ZeroCopy, B::Pinned)> {
    let arena = backend.pinned(ARENA_SLOTS * slot)?;
    let (base, len) = B::bytes(&arena);
    // SAFETY: `Pins` keeps the memory initialised (zeroed), in place and unused by anything else while a clone of `arena` lives, and
    // the channel holds one (its owner) until it and every lease of it are gone; rheon reads the arena only through leases, and the
    // work that a reply's hold keeps until it is done.
    let mode = unsafe { ZeroCopy::new().recv_arena(base, len, arena.clone()) }.max_held(HELD);
    Ok((mode, arena))
}

impl<B: Pins, L: JacclLink + 'static> On<B, L> {
    fn new(
        backend: &Arc<B>,
        channel: &Channel<L>,
        arena: B::Pinned,
        (asks, request): (bool, usize),
    ) -> Result<Self> {
        let (base, len) = B::bytes(&arena);
        let (parts, memory) = if asks {
            let part = channel
                .region_bytes(request)
                .ok_or_else(|| Error::contract(LandingError::NoSlot))?;
            let memory = backend.pinned(SEND_PARTS * part)?;
            let (at, all) = B::bytes(&memory);
            // SAFETY: as for the arena: the memory stays initialised and in place while the owner (a clone) lives, which jaccl-rs
            // drops only once nothing of it is registered or sent; rheon writes it only through the parts it is cut into.
            let mut rest = unsafe { Channel::register(&[channel], at, all, memory.clone()) }
                .map_err(Error::backend)?;
            let mut parts = Vec::with_capacity(SEND_PARTS);
            for _ in 0..SEND_PARTS {
                let (head, tail) = L::split(rest, part);
                parts.push(head);
                rest = tail;
            }
            (parts, Some(memory))
        } else {
            (Vec::new(), None)
        };
        Ok(Self {
            arena,
            base: base.as_ptr() as usize,
            len,
            sends: Mutex::new(parts),
            sending: Mutex::default(),
            credits: Arc::default(),
            asks,
            counts: Arc::default(),
            sends_memory: memory,
            backend: Arc::clone(backend),
        })
    }

    /// A free part of registered memory, after taking back those whose sends are done.
    fn take(&self) -> Option<L::Buf> {
        self.reclaim();
        (self.sends.lock().unwrap_or_else(PoisonError::into_inner)).pop()
    }

    /// Takes back the parts whose sends are done.
    fn reclaim(&self) {
        let pending =
            std::mem::take(&mut *self.sending.lock().unwrap_or_else(PoisonError::into_inner));
        let mut still = Vec::new();
        for sent in pending {
            match sent.try_reclaim() {
                Ok(part) => self.give(part),
                Err(sent) => still.push(sent),
            }
        }
        (self.sending.lock().unwrap_or_else(PoisonError::into_inner)).extend(still);
    }

    fn give(&self, part: L::Buf) {
        (self.sends.lock().unwrap_or_else(PoisonError::into_inner)).push(part);
    }

    /// A credit of the arena, if one is left.
    fn credit(&self) -> bool {
        let taken = self
            .credits
            .try_update(Ordering::AcqRel, Ordering::Acquire, |n| {
                (n < CREDITS).then_some(n + 1)
            });
        taken.is_ok()
    }

    /// Whether `bytes` of `len` are in the arena, and where from its start.
    fn within(&self, at: usize, len: usize) -> Option<usize> {
        let offset = at.checked_sub(self.base)?;
        (offset.checked_add(len)? <= self.len).then_some(offset)
    }

    /// Counts the parts whose sends weren't taken back, as the link ends.
    fn ended(&self) {
        self.reclaim();
        let lost = (self.sending.lock().unwrap_or_else(PoisonError::into_inner)).len();
        self.counts.lost.fetch_add(lost as u64, Ordering::Relaxed);
    }
}

/// A reply in the arena, kept while a clone lives; its credit is given back once it is let go.
pub struct ReplyHold<L: JacclLink> {
    lease: Mutex<Option<Lease<L>>>,
    credits: Arc<AtomicUsize>,
}

impl<L: JacclLink> fmt::Debug for ReplyHold<L> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ReplyHold").finish_non_exhaustive()
    }
}

impl<L: JacclLink> Drop for ReplyHold<L> {
    fn drop(&mut self) {
        // The lease first: its slot is posted again.
        drop(self.lease.get_mut().map(Option::take));
        self.credits.fetch_sub(1, Ordering::AcqRel);
    }
}

/// The small channel's state without copies on the end that asks, and its slots.
type Asking<'a, B, L> = (&'a Arc<On<B, L>>, &'a crate::Small<L>);

/// A request sent from registered memory whose reply lands in the arena.
pub struct Landing<L: JacclLink + 'static, B: Pins, H: Holds<L> = Own<L>> {
    channels: Arc<Channels<L, H>>,
    zero: Arc<On<B, L>>,
    ticket: Option<jaccl_rs::Ticket>,
    sent: Option<Sent<L>>,
    lengths: Lengths,
    place: Writer<B>,
    hold: Arc<ReplyHold<L>>,
    /// Lets what reads the reply go on, or fails it; dropped unresolved, it fails it.
    landed: Option<B::Signal>,
}

impl<L: JacclLink + 'static, B: Pins, H: Holds<L>> Drop for Landing<L, B, H> {
    fn drop(&mut self) {
        if let Some(sent) = self.sent.take() {
            (self
                .zero
                .sending
                .lock()
                .unwrap_or_else(PoisonError::into_inner))
            .push(sent);
        }
        // A reply nobody claims would hold its slot for good, and no credit could say so: the link stops, and its reader is told.
        if self.ticket.take().is_some() {
            self.channels.abort(&LandingError::Unclaimed.to_string());
            if let Some(signal) = self.landed.take() {
                signal.complete(Err(Error::link_lost(LandingError::Unclaimed)));
            }
        }
    }
}

impl<L: JacclLink + 'static, B: Pins, H: Holds<L>> Link<L, Zero<B, L>, H> {
    /// The small channel's state without copies, on the end that asks, and the slots of the small channel: if both.
    fn asking(&self) -> Option<Asking<'_, B, L>> {
        let zero = self.mode.0.as_ref().filter(|on| on.asks)?;
        Some((zero, self.channels.small.as_ref()?))
    }
}

impl<L: JacclLink + 'static, B: Pins, H: Holds<L>> Lands<B> for Link<L, Zero<B, L>, H> {
    type Landing = Landing<L, B, H>;
    type Hold = Arc<ReplyHold<L>>;

    fn fits(&self, lengths: Lengths) -> bool {
        self.asking().is_some_and(|(_, small)| {
            lengths.request <= small.request
                && lengths.reply <= small.reply
                && small.channel.region_bytes(lengths.request).is_some()
                && lengths.value > 0
                && lengths.reply.is_multiple_of(lengths.value)
        })
    }

    fn submit_landing(
        &self,
        tag: u64,
        lengths: Lengths,
        pack: impl FnOnce(&mut [u8]) -> Result<()>,
        until: Option<Instant>,
    ) -> Result<Option<Sending<B, Self>>> {
        let _open = self.open()?;
        let channels = &self.channels;
        let Some((zero, small)) = self.asking() else {
            return Ok(None);
        };
        if !self.fits(lengths) {
            return Ok(None);
        }
        // Before the request goes: once it has, its reply must be claimed.
        let mut place = zero.backend.alloc(&TensorDesc::new(DType::U32, [1]))?;
        let (signal, done) = zero.backend.host_completion()?;
        if !zero.credit() {
            zero.counts.no_credit.fetch_add(1, Ordering::Relaxed);
            return Ok(None);
        }
        // The credit is the hold's from here: given back when it is let go.
        let hold = Arc::new(ReplyHold {
            lease: Mutex::default(),
            credits: Arc::clone(&zero.credits),
        });
        let Some(mut part) = zero.take() else {
            zero.counts.no_part.fetch_add(1, Ordering::Relaxed);
            return Ok(None);
        };
        let into = part.get_mut(HEADER_BYTES..HEADER_BYTES + lengths.request);
        let packed = into.map_or_else(|| Err(Error::contract(LandingError::ShortPart)), pack);
        if let Err(error) = packed {
            zero.give(part);
            return Err(error);
        }
        let writer = place.writer();
        let posted = small
            .channel
            .submit_region(tag, part, lengths.request, until);
        let (ticket, sent) = match posted {
            Ok(posted) => posted,
            Err(RegionError { error, sent }) => {
                // Taken back once its send is done.
                (zero.sending.lock().unwrap_or_else(PoisonError::into_inner)).push(sent);
                return Err(channels.fault(error));
            }
        };
        Traffic::count(&channels.traffic.requests, 1);
        Traffic::count(&channels.traffic.sent, lengths.request);
        let landing = Landing {
            channels: Arc::clone(channels),
            zero: Arc::clone(zero),
            ticket: Some(ticket),
            sent: Some(sent),
            lengths,
            place: writer,
            hold: Arc::clone(&hold),
            landed: Some(signal),
        };
        let read = (lengths.reply, lengths.value);
        // SAFETY: `place` is this link's alone: nothing else writes it. `done` succeeds only in `wait_landed`, after it wrote there the
        // index of a reply of `lengths.reply` bytes of values of `lengths.value` bytes, which it checked lies within the arena on a
        // whole value, and after it moved the reply's lease into `hold`, which keeps the slot unposted, so unwritten, while it or a
        // clone lives.
        let landed = unsafe { Landed::new(zero.arena.clone(), place, read, done, hold) };
        Ok(Some((landing, landed)))
    }

    fn wait_landed(
        &self,
        mut landing: Landing<L, B, H>,
        until: Option<Instant>,
        landed: impl FnOnce(),
        failed: impl FnOnce(Error) -> Error,
    ) -> Result<()> {
        let signal =
            (landing.landed.take()).ok_or_else(|| Error::contract(LandingError::Claimed))?;
        match land(&mut landing, until) {
            Ok(()) => {
                landed();
                signal.complete(Ok(()));
                Ok(())
            }
            Err(error) => {
                // Both the caller and the completion need the original, non-cloneable cause.
                let cause = Arc::new(failed(error));
                signal.complete(Err(Error::Upstream(Arc::clone(&cause))));
                Err(Error::Upstream(cause))
            }
        }
    }
}

/// Claims `landing`'s reply by `until` if given, checks it, keeps it in its hold and writes where it is into its place.
fn land<L: JacclLink + 'static, B: Pins, H: Holds<L>>(
    landing: &mut Landing<L, B, H>,
    until: Option<Instant>,
) -> Result<()> {
    {
        let ticket =
            (landing.ticket.take()).ok_or_else(|| Error::contract(LandingError::Claimed))?;
        let channels = Arc::clone(&landing.channels);
        let lease = match channels.get(true).wait_lease(ticket, until) {
            Ok(lease) => lease,
            Err(error) => {
                // Unclaimed for good: the slot can't be trusted any more, so the link stops, and every wait on it ends.
                return Err(channels.stopped_by(error));
            }
        };
        let traffic = &channels.traffic;
        Traffic::count(&traffic.received, lease.len());
        if lease.tag() == FAILED {
            Traffic::count(&traffic.failures, 1);
            return Err(
                TransportError::Rejected(String::from_utf8_lossy(&lease).into_owned()).into(),
            );
        }
        let Lengths { reply, value, .. } = landing.lengths;
        let at = lease.as_ptr() as usize;
        let offset = (lease.in_slot() && lease.tag() == ANSWERED && lease.len() == reply)
            .then(|| landing.zero.within(at, reply))
            .flatten()
            .filter(|offset| offset.is_multiple_of(value));
        let Some(offset) = offset else {
            return Err(Error::contract(LandingError::InvalidReply {
                bytes: lease.len(),
                expected: reply,
            }));
        };
        let index = u32::try_from(offset / value).map_err(Error::backend)?;
        *landing
            .hold
            .lease
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(lease);
        landing.place.write(0, &index.to_ne_bytes())?;
        landing.zero.counts.landed.fetch_add(1, Ordering::Relaxed);
        Traffic::count(&traffic.replies, 1);
        Ok(())
    }
}

/// A request's bytes where they landed, kept while a clone lives.
pub struct InSlot<L: JacclLink> {
    /// Kept only, behind a lock as a lease isn't `Sync`, and boxed, so that its payload stays where `at` says: it is read through
    /// `at`.
    _lease: Mutex<Box<Lease<L>>>,
    /// Where the payload is, and how long: in the lease's slot, which stays while the lease does.
    at: usize,
    len: usize,
    landed: bool,
}

impl<L: JacclLink> fmt::Debug for InSlot<L> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("InSlot")
            .field("len", &self.len)
            .finish_non_exhaustive()
    }
}

impl<L: JacclLink> InSlot<L> {
    /// The payload of `lease`, kept with it.
    pub fn new(lease: Lease<L>) -> Arc<Self> {
        // Where it stays, before its payload's place is taken: a lease whose buffer holds the payload in itself moves it with it.
        let lease = Box::new(lease);
        let (at, len, landed) = (lease.as_ptr() as usize, lease.len(), lease.in_slot());
        Arc::new(Self {
            _lease: Mutex::new(lease),
            at,
            len,
            landed,
        })
    }

    /// The payload.
    pub fn bytes(&self) -> &[u8] {
        if self.len == 0 {
            return &[];
        }
        // SAFETY: the lease, which this owns, keeps `len` bytes at `at` (its payload, as it dereferenced to) where they are and
        // unwritten until it is dropped, which is after every borrow of `self`; nothing writes them meanwhile, as rheon only reads
        // them, here and through the frozen part that `in_place` hands out, which keeps this alive and gives no way to write.
        unsafe { std::slice::from_raw_parts(self.at as *const u8, self.len) }
    }
}

impl<L: JacclLink + 'static, B: Pins, H: Holds<L>> ServesInPlace<B> for Link<L, Zero<B, L>, H> {
    fn in_place(&self, request: &Request<L, H>, range: Range<usize>) -> Option<Frozen<B::Buffer>> {
        let landed = request.landed.as_ref().filter(|landed| landed.landed)?;
        let words = range.start.is_multiple_of(4) && range.end.is_multiple_of(4);
        let within = range.start <= range.end && range.end <= landed.len && words;
        let on = self.mode.0.as_ref()?;
        let offset = within.then(|| on.within(landed.at, landed.len)).flatten()?;
        let bytes = offset + range.start..offset + range.end;
        // SAFETY: the bytes are the request's payload in its slot, which its lease keeps unposted, so unwritten, while the part keeps
        // the lease's owner, which it does as long as it or work on it lives; and the part is handed out frozen, so nothing writes it.
        let part = unsafe { B::part(&on.arena, bytes, Arc::clone(landed)) }.ok()?;
        on.counts.in_place.fetch_add(1, Ordering::Relaxed);
        Frozen::new(part).ok()
    }
}
