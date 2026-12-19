//! N-gram ids and keyed gates, against the CPU's.

use common::pair;
use rheon_testing::{keyed_gate_ops, ngram_ids_ops};

mod common;

ngram_ids_ops!(pair(), #[ignore = "needs a CUDA device"]);
keyed_gate_ops!(pair(), #[ignore = "needs a CUDA device"]);
