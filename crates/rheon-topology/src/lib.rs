//! Hosts, the ranks on them, the networks between ranks and who does what, described once and read the same way by every rank.
//!
//! A [`Topology`] is what a user writes, in a file or in code. It has three parts: hardware ([`Host`]s with their [`Device`]s and disks,
//! and [`Network`]s), who works on it ([`Rank`]s, and [`Group`]s of ranks that act as one), and what they do ([`Role`]s, and which of
//! them ask for which). Who owns which expert, or which part of a model, isn't in it: that is a plan's, among those a role is on.
//!
//! [`Topology::resolve`] finds every name and asks each network's [`Kind`], which its transport gives, how messages cross it. What comes
//! out ([`Resolved`]) has every [`Pair`] of ranks that can talk, and each role's [`Endpoint`]s and who asks for them. From any rank it
//! gives the [`Ways`] to the others: a [`Leg`] is one rank asking another, and a route is legs one after another, the cheapest first.

#![forbid(unsafe_code)]

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;

mod description;
mod network;
mod resolved;
#[cfg(feature = "testing")]
pub mod testing;
mod units;
mod ways;

pub use description::{
    Compute, Device, Disk, Group, Host, Link, Memory, Network, Ports, Rank, Rates, Role,
    SharedLane, Topology, Work,
};
pub use network::{Direct, Hop, Kind, Kinds, Lane, Limits, Missing, Path, Paths, Wires};
pub use resolved::{Endpoint, Pair, Resolved};
pub use rheon_settings::{Error, Result};
pub use serde_json::{Value, json};
pub use units::{GbitsS, GbytesS, Gflops, Gib, Micros, Rate};
pub use ways::{Leg, Priced, Routes, Ways};
