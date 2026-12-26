//! Replaying a recording of a store's calls on a real store, and checking what it read.
//!
//! A recording comes from a store that recorded (`rheon_experts::Recording`, the ready-made engines' `store.record`). The replay asks
//! another store the same, at the same times or on a clock that reacts to its waits ([`replay`], [`Pace`]); that store records too,
//! in memory, so both are read by the same [`stats`] and [`tokens`]. A pass of its own checks every load against the checkpoint read
//! another way ([`check`]).

mod analysis;
mod check;
mod random;
mod replay;
mod resized;
mod timed;

pub use analysis::{
    Boundary, Outcome, Request, Stats, Tokens, ends, percentiles, requests, stats, tokens, wait,
};
pub use check::{CheckError, Checked, check, holds, verdict};
pub use random::{Insufficient, Random, random};
pub use replay::{Divergence, Pace, Replayed, replay};
pub use resized::{Mix, Resized, WIDTHS, least_used, uses};
pub use timed::{Calls, Timed, Took};
