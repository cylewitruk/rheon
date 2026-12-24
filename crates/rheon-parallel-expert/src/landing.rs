//! How an exchange's reply comes back: copied into the rows the step reads ([`Copied`]), or landing in pinned memory where the device
//! reads it ([`Landing`]); and how a serving rank reads a request's rows: copied up, or where they landed.

use std::{ops::Range, time::Instant};

use rheon_core::{Activations, Backend, Error, Frozen, Landed, PickId, Pins, Result, Routing};
use rheon_layers::moe::{MoeCombinePlaced, PickRows, Sum};
use rheon_transport::{Lands, Lengths, Requests, Serves, ServesInPlace};

/// Nothing: what [`Copied`] never has.
#[derive(Clone, Copy, Debug)]
pub enum Never {}

/// Replies copied into the rows the step reads; requests' rows copied up on the serving rank.
#[derive(Clone, Copy, Debug, Default)]
pub struct Copied;

/// Replies that land in the link's pinned memory, read there by a combine of placed parts, each exchange that can; requests' rows
/// read where they landed on the serving rank. Exchanges that can't land are copied.
#[derive(Clone, Copy, Debug, Default)]
pub struct Landing;

/// How the rank that routes gets its replies over links `L`.
pub trait Exchange<B: Backend, L: Requests>: Send + Sync + 'static {
    /// Whether a reply may land at all.
    const LANDS: bool;
    /// A request whose reply is to land.
    type Landing: Send + 'static;
    /// Where its reply lands: what the combine reads.
    type Landed: Send + 'static;

    /// Whether a request and its reply of `lengths` could land on `link`, room aside.
    fn fits(link: &L, lengths: Lengths) -> bool;

    /// Sends a request, as [`Lands::submit_landing`] does; `None` if it doesn't land.
    fn submit(
        link: &L,
        tag: u64,
        lengths: Lengths,
        pack: impl FnOnce(&mut [u8]) -> Result<()>,
        until: Option<Instant>,
    ) -> Result<Option<(Self::Landing, Self::Landed)>>;

    /// Waits for a reply to land, as [`Lands::wait_landed`] does.
    fn wait(
        link: &L,
        landing: Self::Landing,
        until: Option<Instant>,
        landed: impl FnOnce(),
        failed: impl FnOnce(Error) -> Error,
    ) -> Result<()>;

    /// Combines `parts`, and the outputs of `picks` that `landed` holds, which the batch waits for and keeps.
    #[expect(clippy::too_many_arguments, reason = "the operands of a combine")]
    fn combine(
        backend: &B,
        batch: &mut B::Batch,
        activations: &Activations,
        route: &Routing,
        parts: &[PickRows<'_, B>],
        picks: &[PickId],
        landed: &Self::Landed,
        sum: Sum<'_, B>,
        out: &mut B::Buffer,
    ) -> Result<()>;
}

impl<B: Backend, L: Requests> Exchange<B, L> for Copied {
    const LANDS: bool = false;
    type Landing = Never;
    type Landed = Never;

    fn fits(_: &L, _: Lengths) -> bool {
        false
    }

    fn submit(
        _: &L,
        _: u64,
        _: Lengths,
        _: impl FnOnce(&mut [u8]) -> Result<()>,
        _: Option<Instant>,
    ) -> Result<Option<(Never, Never)>> {
        Ok(None)
    }

    fn wait(
        _: &L,
        landing: Never,
        _: Option<Instant>,
        _: impl FnOnce(),
        _: impl FnOnce(Error) -> Error,
    ) -> Result<()> {
        match landing {}
    }

    fn combine(
        _: &B,
        _: &mut B::Batch,
        _: &Activations,
        _: &Routing,
        _: &[PickRows<'_, B>],
        _: &[PickId],
        landed: &Never,
        _: Sum<'_, B>,
        _: &mut B::Buffer,
    ) -> Result<()> {
        match *landed {}
    }
}

impl<B: MoeCombinePlaced, L: Lands<B>> Exchange<B, L> for Landing {
    const LANDS: bool = true;
    type Landing = L::Landing;
    type Landed = Landed<B, L::Hold>;

    fn fits(link: &L, lengths: Lengths) -> bool {
        link.fits(lengths)
    }

    fn submit(
        link: &L,
        tag: u64,
        lengths: Lengths,
        pack: impl FnOnce(&mut [u8]) -> Result<()>,
        until: Option<Instant>,
    ) -> Result<Option<(L::Landing, Self::Landed)>> {
        link.submit_landing(tag, lengths, pack, until)
    }

    fn wait(
        link: &L,
        landing: L::Landing,
        until: Option<Instant>,
        landed: impl FnOnce(),
        failed: impl FnOnce(Error) -> Error,
    ) -> Result<()> {
        link.wait_landed(landing, until, landed, failed)
    }

    fn combine(
        backend: &B,
        batch: &mut B::Batch,
        activations: &Activations,
        route: &Routing,
        parts: &[PickRows<'_, B>],
        picks: &[PickId],
        landed: &Self::Landed,
        sum: Sum<'_, B>,
        out: &mut B::Buffer,
    ) -> Result<()> {
        backend.moe_combine_placed(batch, activations, route, parts, picks, landed, sum, out)
    }
}

/// How a serving rank on link `V` reads a request's rows.
pub trait Reads<B: Backend, V: Serves>: Send + Sync + 'static {
    /// Bytes `range` of `request` where they landed, as a buffer that keeps them there while it or work on it lives; `None` to copy
    /// them up.
    fn in_place(link: &V, request: &V::Request, range: Range<usize>) -> Option<Frozen<B::Buffer>>;
}

impl<B: Backend, V: Serves> Reads<B, V> for Copied {
    fn in_place(_: &V, _: &V::Request, _: Range<usize>) -> Option<Frozen<B::Buffer>> {
        None
    }
}

impl<B: Pins, V: ServesInPlace<B>> Reads<B, V> for Landing {
    fn in_place(link: &V, request: &V::Request, range: Range<usize>) -> Option<Frozen<B::Buffer>> {
        link.in_place(request, range)
    }
}
