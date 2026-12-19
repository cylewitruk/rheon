//! N-gram ids, gates keyed and per stream, and short convolutions, against the CPU's.

#![cfg(target_os = "macos")]

use both::pair;
use rheon_testing::{keyed_gate_ops, ngram_ids_ops, short_conv_ops, stream_gate_ops};

mod both;

ngram_ids_ops!(pair());
keyed_gate_ops!(pair());
stream_gate_ops!(pair());
short_conv_ops!(pair());
