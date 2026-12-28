//! Versioned expert work and its update control frames.

use rheon_core::{Backend, Error, ReadBack, Result, pass::TrainAttempt};
use rheon_transport::{Request as _, Serves};

use crate::{
    Asked, AskedBackward, BACKWARD_TAG, BackwardId, PickGradients, back_request::unpack_backward,
    serve::reply_backward, unpack,
};

/// The published version of an owner's parameters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OwnerVersion {
    /// The successful attempt that produced it, or zero before any updates.
    pub id: u64,
    /// The number of published updates.
    pub count: u32,
}

/// A try that works against one published owner version.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Update {
    /// The trainer's attempt.
    pub attempt: TrainAttempt,
    /// The owner version selected by the trainer.
    pub base: OwnerVersion,
}

impl Update {
    /// The candidate prepared by this attempt.
    pub fn candidate(self) -> Result<OwnerVersion> {
        let count = self
            .base
            .count
            .checked_add(1)
            .ok_or_else(|| Error::contract(UpdateError::Version))?;
        if self.attempt.id == 0 || self.attempt.base != self.base.count {
            return Err(Error::contract(UpdateError::Version));
        }
        Ok(OwnerVersion {
            id: self.attempt.id,
            count,
        })
    }
}

/// Why an expert owner cannot participate in a training attempt.
#[derive(Debug, thiserror::Error)]
pub enum UpdateError {
    /// An unreadable frame or a reply with the wrong request identity.
    #[error("invalid expert update frame")]
    Frame,
    /// The configured owners or projection records differ.
    #[error("expert update owners or projection layout differ")]
    Layout,
    /// The selected owner version does not match.
    #[error("expert update version does not match")]
    Version,
    /// The work belongs to a stale, duplicate or inactive attempt.
    #[error("expert update attempt is stale, duplicate or inactive")]
    Attempt,
    /// The work doesn't match its forward.
    #[error("expert backward has no matching unused forward")]
    Forward,
}

/// The control and data boundary of a resident training owner.
pub trait UpdateOwner<B: Backend> {
    /// Whether to also accept the original, stateless expert frames.
    fn frozen(&self) -> bool {
        false
    }

    /// Checks the selected version and starts the attempt.
    fn begin(&self, update: Update, layout: &[u8]) -> Result<()>;

    /// Prepares owner-local parameters and optimizer state.
    fn prepare(&self, update: Update) -> Result<()>;

    /// Discards unpublished work for the attempt.
    fn discard(&self, update: Update);

    /// Computes the owner's forward picks.
    fn forward(&self, update: Update, id: BackwardId, asked: Asked<'_>) -> Result<B::Buffer>;

    /// Differentiates the owner's picks and returns only requested cotangents.
    fn backward(
        &self,
        update: Update,
        asked: AskedBackward<'_>,
    ) -> Result<PickGradients<B::Buffer>>;
}

/// The tag of a versioned begin, prepare or discard request.
pub const UPDATE_CONTROL: u64 = BACKWARD_TAG + 1;
/// The tag of a versioned forward request.
pub const UPDATE_FORWARD: u64 = BACKWARD_TAG + 2;
/// The tag of a versioned backward request.
pub const UPDATE_BACKWARD: u64 = BACKWARD_TAG + 3;

/// A control request's first byte, followed by its version.
#[derive(Clone, Copy)]
pub enum Control {
    /// Begin, with the expected owner layout after the header.
    Begin = 1,
    /// Prepare a candidate.
    Prepare = 2,
    /// Discard an unpublished attempt.
    Discard = 3,
}

/// Bytes in an update stamp.
const STAMP: usize = 20;
/// Bytes in an update frame's header.
pub const HEAD: usize = STAMP + 15;

fn stamp(bytes: &[u8]) -> Option<Update> {
    let id = u64::from_le_bytes(bytes.get(..8)?.try_into().ok()?);
    let base_id = u64::from_le_bytes(bytes.get(8..16)?.try_into().ok()?);
    let count = u32::from_le_bytes(bytes.get(16..STAMP)?.try_into().ok()?);
    Some(Update {
        attempt: TrainAttempt { id, base: count },
        base: OwnerVersion { id: base_id, count },
    })
}

fn write_stamp(update: Update, bytes: &mut [u8]) {
    bytes[..8].copy_from_slice(&update.attempt.id.to_le_bytes());
    bytes[8..16].copy_from_slice(&update.base.id.to_le_bytes());
    bytes[16..STAMP].copy_from_slice(&update.base.count.to_le_bytes());
}

/// The exact identity used for a work request and its reply.
pub fn header(update: Update, id: BackwardId, backward: bool) -> [u8; HEAD] {
    let mut bytes = [0; HEAD];
    write_stamp(update, &mut bytes);
    bytes[STAMP..STAMP + 8].copy_from_slice(&id.step.to_le_bytes());
    bytes[STAMP + 8..STAMP + 12].copy_from_slice(&id.occurrence.to_le_bytes());
    bytes[STAMP + 12..STAMP + 14].copy_from_slice(&id.layer.to_le_bytes());
    bytes[HEAD - 1] = u8::from(backward);
    bytes
}

fn work(bytes: &[u8], backward: bool) -> Option<(Update, BackwardId, &[u8])> {
    if bytes.get(HEAD - 1).copied()? != u8::from(backward) {
        return None;
    }
    let id = BackwardId {
        step: u64::from_le_bytes(bytes.get(STAMP..STAMP + 8)?.try_into().ok()?),
        occurrence: u32::from_le_bytes(bytes.get(STAMP + 8..STAMP + 12)?.try_into().ok()?),
        layer: u16::from_le_bytes(bytes.get(STAMP + 12..STAMP + 14)?.try_into().ok()?),
    };
    Some((stamp(bytes)?, id, bytes.get(HEAD..)?))
}

/// The echo expected from a control, and the ticket that must be claimed.
pub struct ControlReply<L: rheon_transport::Requests> {
    ticket: L::Ticket,
    expected: [u8; 1 + STAMP],
}

impl<L: rheon_transport::Requests> ControlReply<L> {
    /// Sends one control. The caller claims its reply even if another peer fails.
    pub fn send(
        link: &L,
        update: Update,
        command: Control,
        layout: &[u8],
        until: std::time::Instant,
    ) -> Result<Self> {
        let mut expected = [0; 1 + STAMP];
        expected[0] = command as u8;
        write_stamp(update, &mut expected[1..]);
        let mut bytes = expected.to_vec();
        bytes.extend_from_slice(layout);
        let ticket = link.submit(UPDATE_CONTROL, &bytes, expected.len(), Some(until))?;
        Ok(Self { ticket, expected })
    }

    /// Claims the exact control acknowledgement.
    pub fn wait(self, link: &L, until: std::time::Instant) -> Result<()> {
        let mut received = [0; 1 + STAMP];
        let got = link.wait(self.ticket, &mut received, Some(until))?;
        if got != received.len() || received != self.expected {
            return Err(Error::mismatch(UpdateError::Frame));
        }
        Ok(())
    }
}

/// Serves the versioned resident expert path.
pub fn serve_updates<B: Backend + ReadBack>(
    link: &impl Serves,
    backend: &B,
    owner: &impl UpdateOwner<B>,
) -> Result<usize> {
    let mut answered = 0;
    while let Some(request) = link.next(None)? {
        let reply = answer(backend, owner, request.tag(), request.bytes());
        match reply {
            Ok(reply) => link.reply(request, &reply)?,
            Err(error) => link.fail(request, &error.to_string())?,
        }
        answered += 1;
    }
    Ok(answered)
}

/// Validates the operation and sends only its reply payload.
fn answer<B: Backend + ReadBack>(
    backend: &B,
    owner: &impl UpdateOwner<B>,
    tag: u64,
    bytes: &[u8],
) -> Result<Vec<u8>> {
    let frame = || Error::mismatch(UpdateError::Frame);
    if tag == UPDATE_CONTROL {
        let (&command, rest) = bytes.split_first().ok_or_else(frame)?;
        let update = stamp(rest).ok_or_else(frame)?;
        let layout = &rest[STAMP..];
        update.candidate()?;
        match command {
            x if x == Control::Begin as u8 => owner.begin(update, layout)?,
            x if x == Control::Prepare as u8 && layout.is_empty() => owner.prepare(update)?,
            x if x == Control::Discard as u8 && layout.is_empty() => owner.discard(update),
            _ => return Err(frame()),
        }
        return Ok(bytes[..=STAMP].to_vec());
    }

    if owner.frozen() {
        let frozen = Update {
            attempt: TrainAttempt { id: 0, base: 0 },
            base: OwnerVersion::default(),
        };
        if tag == BACKWARD_TAG {
            let asked = unpack_backward(bytes).ok_or_else(frame)?;
            return reply_backward(backend, asked, |asked| owner.backward(frozen, asked));
        }
        if let Ok(layer) = u16::try_from(tag) {
            let asked = forward(bytes, layer).ok_or_else(frame)?;
            let id = BackwardId {
                step: 0,
                occurrence: 0,
                layer,
            };
            let output = owner.forward(frozen, id, asked)?;
            return backend.read_back(&output);
        }
    }

    let (update, id, body) = work(bytes, tag == UPDATE_BACKWARD).ok_or_else(frame)?;
    let mut reply = bytes[..HEAD].to_vec();
    match tag {
        UPDATE_FORWARD => {
            let asked = forward(body, id.layer).ok_or_else(frame)?;
            let output = owner.forward(update, id, asked)?;
            backend.read_with(&output, |rows| reply.extend_from_slice(rows))?;
        }
        UPDATE_BACKWARD => {
            let asked = unpack_backward(body)
                .filter(|asked| asked.id == id)
                .ok_or_else(frame)?;
            update.candidate()?;
            reply.extend(reply_backward(backend, asked, |asked| {
                owner.backward(update, asked)
            })?);
        }
        _ => return Err(frame()),
    }
    Ok(reply)
}

/// Decodes a forward whose rows and expert order match the frame.
fn forward(bytes: &[u8], layer: u16) -> Option<Asked<'_>> {
    unpack(bytes).filter(|asked| {
        asked.layer == layer
            && !asked.picks.picks.is_empty()
            && asked.picks.picks.is_sorted_by_key(|(_, expert)| *expert)
            && asked
                .picks
                .picks
                .iter()
                .all(|(pick, _)| pick.row < asked.picks.rows)
    })
}
