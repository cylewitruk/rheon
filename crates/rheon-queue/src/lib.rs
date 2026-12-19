//! What a GPU backend's queues share, apart from encoding commands for their device.
//!
//! - [`worker`]: splits a batch at its waits and checks, prepares each part while what it waits for runs, and commits it once that has
//!   succeeded, failing in batch order; and [`Commits`](worker::Commits), which sends a queue's batches to its worker.
//! - [`order`]: resolves a queue's batches in the order they were committed, whatever order they finish in.
//! - [`access`] and [`grant`]: who uses which bytes of a memory, and a queue's hold on them until its device has finished. Any
//!   backend's memory may use the first, as the CPU's blocks do.
//! - [`freed`]: memories nobody uses any more, kept to be used again.
//! - [`kept`]: what a batch keeps until it resolves.

#![forbid(unsafe_code)]

pub mod access;
pub mod freed;
pub mod grant;
pub mod kept;
pub mod order;
mod unwind;
pub mod worker;

pub use unwind::contain;
