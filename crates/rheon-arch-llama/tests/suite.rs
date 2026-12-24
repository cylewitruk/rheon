//! The crate's tests, one binary: each builds the engine's generic code, so one for each file would build it as many times. A file
//! left out here isn't run.
//!
//! `shared_terms` and `stacked_heap` set the global allocator, and `stacked_measure` is timed by hand, so each has a binary of its
//! own.

mod backends;
mod builder;
mod config;
mod devices;
mod engine;
mod reference;
mod train;
