//! A cluster: hosts and what is in them, how they are connected, and the ways between them.
//!
//! In code each is a value. A [`Host`] is the one that the program runs on, described in full, or another, of which things are named. Its
//! devices and ports are made from it; a [`Cable`] uses up two ports; a [`Network`] runs over cables, and a [`Cluster`] has networks. In
//! plain data ([`description`]) it is a [`Topology`], which a file can say too, and in which each host's own part is what that host says
//! of itself. A [`Profile`] says what any of it costs, and may be empty. None of it says what the hosts are for.
//!
//! [`Topology::resolve`] finds every name, links hosts over the hardware and asks each network's [`NetworkKind`], which its transport
//! gives, how messages cross it. What comes out ([`Resolved`]) has every [`Pair`] of hosts that can talk. From any host it gives the
//! [`Ways`] to the others: a [`Leg`] is one host asking another, and a route is legs one after another, the cheapest first.

#![forbid(unsafe_code)]

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;

pub mod description;
mod driver;
mod hardware;
mod names;
mod network;
mod profile;
mod resolved;
#[cfg(feature = "testing")]
pub mod testing;
mod units;
mod values;
mod ways;

pub use description::Topology;
pub use driver::Driver;
pub use network::{
    Hop, Joint, Kinds, Lane, Limits, Missing, NetworkInterface, NetworkKind, NoPort, Path, Paths,
    Wires,
};
pub use profile::{
    Compute, DeviceCosts, DiskCosts, EachWay, HostCosts, LaneCosts, LinkCosts, PerMessage,
    PortCosts, Profile,
};
pub use resolved::{Pair, Resolved};
pub use rheon_settings::{Error, Result};
pub use serde_json::{Map, Value, json};
pub use units::{GbitsS, GbytesS, Gflops, Gib, Micros, Rate};
pub use values::{
    Cable, Cluster, Controller, Device, Disk, Host, InMemory, Local, Network, Networks, NoDriver,
    NoMemory, Port, Remote, SharedLane, Switch, With,
};
pub use ways::{Leg, Priced, Routes, Ways};
