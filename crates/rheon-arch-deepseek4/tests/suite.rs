//! The crate's tests, one binary: each builds the engine's generic code, so one for each file would build it as many times. A file
//! left out here isn't run.

mod attention;
mod backends;
mod baselines;
mod builder;
mod capture;
mod captures;
mod common;
mod cut;
mod devices;
mod disk;
mod index;
mod model;
mod ngrams;
mod output;
mod writes;
