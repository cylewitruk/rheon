//! The crate's tests, one binary: each builds the engine's generic code, so one for each file would build it as many times. A file
//! left out here isn't run.

mod attention;
mod backends;
mod baselines;
mod builder;
mod capture;
mod chat;
mod choices;
mod described;
mod devices;
mod engine;
mod forms;
mod latent;
mod mixers;
mod model;
mod oracle;
mod parts;
mod prompts;
mod ready;
mod reference;
mod spec;
mod text;
