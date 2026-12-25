//! What a backend's queues share, apart from running commands on their device: the GPU backends', and the CPU's.
//!
//! - [`worker`]: splits a batch at its waits, checks and hand-overs, prepares each part while what it waits for runs, and commits it once that has
//!   succeeded, failing in batch order; and [`Commits`](worker::Commits), which sends a queue's batches to its worker.
//! - [`device`]: submits parts to an in-order stream and retires them as their events complete.
//! - [`order`]: resolves a queue's batches in the order they were committed, whatever order they finish in.
//! - [`access`] and [`grant`]: who uses which bytes of a memory, and a queue's hold on them until its device has finished. Any
//!   backend's memory may use them, as the CPU's does.
//! - [`freed`]: memories nobody uses any more, kept to be used again.
//! - [`kept`]: what a batch keeps until it resolves.

#![forbid(unsafe_code)]

pub mod access;
pub mod batches;
pub mod device;
pub mod freed;
pub mod grant;
pub mod kept;
pub mod order;
pub mod worker;

pub use rheon_core::unwind::contain;
