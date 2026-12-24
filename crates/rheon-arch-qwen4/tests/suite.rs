//! The crate's tests, one binary: each builds the engine's generic code, so one for each file would build it as many times. A file
//! left out here isn't run.

#![recursion_limit = "256"]

mod backends;
mod baselines;
mod builder;
mod chat;
mod checkpoint;
mod common;
mod config;
mod devices;
mod engine;
mod forms;
mod hash;
mod model;
mod prompts;
mod ready;
mod terms;
mod text;
