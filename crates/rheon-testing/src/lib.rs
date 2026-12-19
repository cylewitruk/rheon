//! What rheon's tests share that no family or model owns: values and checks, buffers of any backend, folders, recorded bytes, a
//! device backend's contract and each op family's device tests against the CPU. Nothing here is part of an engine.
//!
//! It depends on no backend, family or chat crate: what runs on a backend is generic over [`rheon_core::Backend`], and a
//! backend's tests name theirs. A family's own fixtures are behind its crate's `testing` feature.

#![forbid(unsafe_code)]
#![allow(
    clippy::missing_panics_doc,
    reason = "a helper panics where its test would"
)]

pub mod baselines;
pub mod contract;
pub mod device;
pub mod fixtures;
pub mod folder;
pub mod grown;
pub mod host;
pub mod ops;
pub mod prompts;
pub mod recorded;
pub mod steps;
pub mod values;
