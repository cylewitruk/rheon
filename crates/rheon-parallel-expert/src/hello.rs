//! What the rank that routes tells a serving rank first: the placement, so that both agree on who runs what.

use std::time::{Duration, Instant};

use rheon_core::{Error, Result};
use rheon_transport::{Request as _, Requests, Serves};

use crate::Placement;

/// How long the first message may take.
const PATIENCE: Duration = Duration::from_secs(300);

/// Tells the rank at the other end of `link` the placement, and waits until it has it. Before any request.
pub fn tell<L: Requests>(link: &L, placement: &Placement) -> Result<()> {
    let until = Some(Instant::now() + PATIENCE);
    let ticket = link.submit(0, &placement.to_bytes(), 0, until)?;
    link.wait(ticket, &mut [], until).map(drop)
}

/// The placement that the rank that routes tells first, on `link`; `None` if it stopped before.
pub fn hear<V: Serves>(link: &V) -> Result<Option<Placement>> {
    let Some(request) = link.next(Some(Instant::now() + PATIENCE))? else {
        return Ok(None);
    };
    let Some(placement) = Placement::from_bytes(request.bytes()) else {
        link.fail(request, "a placement that can't be read")?;
        return Err(Error::Shape("a placement that can't be read".into()));
    };
    link.reply(request, &[])?;
    Ok(Some(placement))
}
