//! Replaying a recording of a store's calls on a real store, and checking what it read ([plan
//! 32](../../../docs/plans/32-aligned-reads.md#the-replay)).
//!
//! A recording comes from a store that recorded (`rheon_experts::Recording`, the ready-made engines' `store.record`). The replay asks
//! another store the same, at the same times ([`replay`]); that store records too, in memory, so both are read by the same
//! [`stats`]. A pass of its own checks every load against the checkpoint read another way ([`check`]).

mod analysis;
mod check;
mod replay;

pub use analysis::{Boundary, Request, Stats, lateness, requests, stats};
pub use check::{Checked, check, holds, settled, verdict};
pub use replay::{Divergence, replay};
