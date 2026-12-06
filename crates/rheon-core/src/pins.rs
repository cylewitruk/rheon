//! Memory that a backend lends to another device's driver, such as a network card's.

use std::{ops::Range, ptr::NonNull};

use crate::{Backend, Result};

/// A backend whose memory another device may use too: pinned, it stays where it is while the pin lives. Kept opaque: its bytes are
/// for the other device, parts of it are buffers only by [`part`](Self::part), and a placed combine reads it whole.
///
/// # Safety
///
/// [`bytes`](Self::bytes) says where memory is that is initialised, readable and writable, and stays there, neither freed nor used
/// for anything else, while the pinned value or a clone lives. A [`part`](Self::part) is exactly those bytes of it, and work on the
/// part reads and writes nothing else. The backend itself reads and writes the memory only through parts, and when work that reads
/// it whole runs.
pub unsafe trait Pins: Backend {
    /// Pinned memory.
    type Pinned: Clone + Send + Sync + std::fmt::Debug + 'static;

    /// `len` zeroed bytes of memory of their own, pinned.
    fn pinned(&self, len: usize) -> Result<Self::Pinned>;

    /// Where the bytes are, and how many: at least as many as asked for.
    fn bytes(pinned: &Self::Pinned) -> (NonNull<u8>, usize);

    /// Bytes `range` as a buffer of their own, which keeps `owner` as long as it, or any work recorded on it, lives: for work on what
    /// the other device wrote there, or reads from there. The range starts and ends on whole words. Work on the part is ordered like
    /// work on other buffers, but not with what the other device does. Nothing is ever allocated right behind a part.
    ///
    /// # Safety
    ///
    /// While `owner` lives, the caller owns those bytes for all work done with the part: nothing else writes them meanwhile, and
    /// nothing else reads them while the work writes them.
    unsafe fn part(
        pinned: &Self::Pinned,
        range: Range<usize>,
        owner: impl Send + Sync + 'static,
    ) -> Result<Self::Buffer>;
}

/// Values that another device put in pinned memory, and where among them: what a placed combine reads, once `done` has succeeded.
/// Only whoever owns those values makes one; every batch that reads it waits for `done` and keeps its hold, until which nothing
/// writes them.
pub struct Landed<B: Pins, H> {
    arena: B::Pinned,
    place: B::Buffer,
    len: usize,
    value: usize,
    done: B::Completion,
    hold: H,
}

impl<B: Pins, H: Clone + Send + 'static> Landed<B, H> {
    /// `len` bytes of values of `value` bytes each in `arena`, from the value whose index the first 32-bit word of `place` holds
    /// once `done` has succeeded.
    ///
    /// # Safety
    ///
    /// Once `done` has succeeded, `place`'s first word holds an index whose `len` bytes of values of `value` bytes lie within `arena`,
    /// and nothing writes those bytes, or `place`, while `hold` or a clone lives.
    pub unsafe fn new(
        arena: B::Pinned,
        place: B::Buffer,
        (len, value): (usize, usize),
        done: B::Completion,
        hold: H,
    ) -> Self {
        Self {
            arena,
            place,
            len,
            value,
            done,
            hold,
        }
    }

    /// The pinned memory.
    pub const fn arena(&self) -> &B::Pinned {
        &self.arena
    }

    /// Where the values are, in its first word, once [`done`](Self::done) has succeeded.
    pub const fn place(&self) -> &B::Buffer {
        &self.place
    }

    /// Bytes of the values.
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Whether there are none.
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Bytes of a value, which the place counts in.
    pub const fn value(&self) -> usize {
        self.value
    }

    /// Succeeds once the values are there: what reading them waits for.
    pub const fn done(&self) -> &B::Completion {
        &self.done
    }

    /// What keeps them there: kept by every batch that reads them.
    pub const fn hold(&self) -> &H {
        &self.hold
    }
}
