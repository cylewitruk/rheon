//! Hosts that say what they are and what their ports lead to, the cluster that makes, and the ways through it.
//!
//! A [`Host`] is the one that a program runs on, described in full, or another, which is only named. Its devices, disks and ports are
//! made from it, and each port [leads](Port::leads_to) to another host, a port of one, or a switch. In plain data ([`description`]) a
//! host is a document, the same in a file and in what one host tells another. Nobody describes a cluster: a [`Topology`] is hosts, the
//! leader's first. A [`Profile`] says what any of it costs, and may be empty. None of it says what the hosts are for.
//!
//! [`Topology::gathered`] says whom a leader still waits for. [`Topology::resolve`] matches the ends of cables, finds the networks that
//! the hosts come to, and asks each one's [`NetworkKind`], which its transport gives, how messages cross it. What comes out
//! ([`Resolved`]) has every [`Pair`] of hosts that can talk. From any host it gives the [`Ways`] to the others: a [`Leg`] is one host
//! asking another, and a route is legs one after another, the cheapest first.
//!
//! All of that is worked out from what hosts say, and opens nothing. In [`join`] hosts that run find each other: they join a leader over TCP,
//! each with its description.

#![forbid(unsafe_code)]

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;

mod cabling;
pub mod description;
mod driver;
mod error;
mod forming;
mod hardware;
pub mod join;
mod names;
mod network;
mod profile;
mod resolved;
#[cfg(feature = "testing")]
pub mod testing;
mod units;
mod values;
mod ways;

pub use cabling::{Gathered, MissingHost};
pub use description::Topology;
pub use driver::Driver;
pub use error::{
    CableError, DescriptionError, Error, NameError, NetworkError, ProfileError, Result, UnitError,
};
pub use network::{
    Forms, Hop, Joint, Kinds, Known, Lane, Limits, Missing, NetworkInterface, NetworkKind, NoPort,
    Path, Paths, Wires,
};
pub use profile::{
    Compute, DeviceCosts, DiskCosts, EachWay, HostCosts, LaneCosts, LinkCosts, PerMessage,
    PortCosts, Profile,
};
pub use resolved::{FoundNetwork, Pair, Resolved};
pub use serde_json::{Map, Value, json};
pub use units::{GbitsS, GbytesS, Gflops, Gib, Micros, Rate, gib};
pub use values::{
    Beyond, Controller, Device, DeviceId, DeviceRef, Disk, Free, Host, InMemory, Led, Local,
    Network, NoDriver, NoMemory, Port, Remote, RemoteDevice, SharedLane, Switch,
};
pub use ways::{Leg, Priced, Routes, Ways};
