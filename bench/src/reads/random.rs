//! Asking a store for random experts, one request at a time.

use std::{collections::BTreeMap, time::Instant};

use rheon_bench::stats::Draws;
use rheon_core::{Backend, Completion as _, Error, ExpertKey, ExpertStore, Priority, Result};
use serde::Serialize;

use super::analysis::percentiles;

/// No layer can supply a random request of this many experts.
#[derive(Debug, thiserror::Error)]
#[error("no layer holds {0} experts")]
pub struct Insufficient(pub usize);

/// How random requests went.
#[derive(Clone, Debug, Default, Serialize)]
pub struct Random {
    /// Requests made.
    pub requests: usize,
    /// Experts asked for.
    pub experts: usize,
    /// Of those, the ones already loaded when asked for.
    pub found: usize,
    /// Of the others, those loaded.
    pub loaded: usize,
    /// Each request's wait, from asking until its last expert was loaded, in ms: the median, the 90th and 99th percentiles, and
    /// the most.
    pub wait_ms: [f64; 4],
    /// The mean wait, in ms.
    pub mean_ms: f64,
    /// Seconds from the first request to the last one's end.
    pub seconds: f64,
}

/// Makes `count` requests of `store`, one after another: each a layer of `held`, drawn uniformly from those holding at least
/// `per_token` experts, and `per_token` distinct experts of it, drawn uniformly, asked for together at demand priority, waited for
/// together, then let go of. `kept` says whether the store holds an expert, looked at before each request: with one request at a
/// time, all its loads ended, that is whether it was found loaded.
pub fn random<B: Backend, S: ExpertStore<B>>(
    store: &S,
    kept: impl Fn(ExpertKey) -> bool,
    held: &BTreeMap<u16, Vec<u16>>,
    per_token: usize,
    draws: &mut Draws,
    count: usize,
) -> Result<Random> {
    let layers: Vec<(u16, &Vec<u16>)> = (held.iter())
        .filter(|(_, experts)| experts.len() >= per_token)
        .map(|(&layer, experts)| (layer, experts))
        .collect();
    if layers.is_empty() {
        return Err(Error::request(Insufficient(per_token)));
    }
    let (mut waits, mut found) = (Vec::with_capacity(count), 0);
    let start = Instant::now();
    for _ in 0..count {
        let (layer, experts) = layers[draws.below(layers.len())];
        let mut pool = experts.clone();
        // The first `per_token` of a partial shuffle.
        for at in 0..per_token {
            let other = at + draws.below(pool.len() - at);
            pool.swap(at, other);
        }
        let ids = &pool[..per_token];
        let kept = (ids.iter())
            .filter(|&&expert| kept(ExpertKey { layer, expert }))
            .count();
        let asked = Instant::now();
        let leases = store.request(layer, ids, Priority::Demand)?;
        for lease in &leases {
            lease.loaded().wait_host()?;
        }
        waits.push(asked.elapsed().as_secs_f64() * 1000.0);
        found += kept;
    }
    let seconds = start.elapsed().as_secs_f64();
    #[expect(clippy::cast_precision_loss, reason = "a count of requests")]
    let mean_ms = waits.iter().sum::<f64>() / waits.len().max(1) as f64;
    Ok(Random {
        requests: count,
        experts: count * per_token,
        found,
        loaded: count * per_token - found,
        wait_ms: percentiles(&waits),
        mean_ms,
        seconds,
    })
}
