//! How long a store's requests take whoever makes them, apart from their loads.

use std::{
    collections::HashMap,
    sync::{Mutex, PoisonError},
    time::Instant,
};

use rheon_core::{Backend, ExpertStore, Lease, Priority, Result};
use rheon_experts::recording::{Call, Event, Line};
use serde::Serialize;

use super::{Boundary, percentiles, requests};

/// Another store, whose requests that succeed are timed from when they are made until they return: finding the experts and room for those
/// it lacks, making others leave, handing out leases, and noting it all in a recording. Not the loads, nor letting go of leases.
#[derive(Debug)]
pub struct Timed<S> {
    store: S,
    /// The tag of each request's first lease, and how many µs it took.
    times: Mutex<Vec<(u64, f64)>>,
}

/// How long requests of one kind took.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct Took {
    /// How many there were.
    pub calls: usize,
    /// All of them, in ms.
    pub total_ms: f64,
    /// The median, the 90th and 99th percentiles, and the most, in µs.
    pub us: [f64; 4],
}

/// How long a store's requests took, by what was asked.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct Calls {
    /// Those for needed experts that were all loaded.
    pub held: Took,
    /// Those for needed experts of which some weren't loaded yet, or not asked for.
    pub loading: Took,
    /// Guesses.
    pub guessed: Took,
}

impl Took {
    fn of(times: &[f64]) -> Self {
        Self {
            calls: times.len(),
            total_ms: times.iter().sum::<f64>() / 1e3,
            us: percentiles(times),
        }
    }
}

impl<S> Timed<S> {
    /// `store`, none of whose requests are timed yet.
    pub const fn new(store: S) -> Self {
        Self {
            store,
            times: Mutex::new(Vec::new()),
        }
    }

    /// How long its requests took so far, as `lines`, which it recorded, say what they were: before decoding starts, and after.
    pub fn calls(&self, lines: &[Line]) -> [Calls; 2] {
        let times = self.times.lock().unwrap_or_else(PoisonError::into_inner);
        let times: HashMap<u64, f64> = times.iter().copied().collect();
        let boundary = Boundary::of(lines, &requests(lines));

        let mut kinds: [[Vec<f64>; 3]; 2] = Default::default();
        for line in lines {
            let Event::Call {
                call: Call::Request { demand, .. },
                leases: Some(leases),
                ..
            } = &line.event
            else {
                continue;
            };
            let Some(took) = leases.first().and_then(|lease| times.get(&lease.tag)) else {
                continue;
            };
            let kind = match demand {
                true if leases.iter().all(|lease| lease.ended) => 0,
                true => 1,
                false => 2,
            };
            kinds[usize::from(boundary.after(line.at))][kind].push(*took);
        }
        kinds.map(|[held, loading, guessed]| Calls {
            held: Took::of(&held),
            loading: Took::of(&loading),
            guessed: Took::of(&guessed),
        })
    }

    /// Times `call`.
    fn time<B: Backend>(
        &self,
        call: impl FnOnce(&S) -> Result<Vec<Lease<B>>>,
    ) -> Result<Vec<Lease<B>>> {
        let start = Instant::now();
        let leases = call(&self.store)?;
        let took = start.elapsed().as_secs_f64() * 1e6;

        if let Some(tag) = leases.first().and_then(Lease::tag) {
            let mut times = self.times.lock().unwrap_or_else(PoisonError::into_inner);
            times.push((tag, took));
        }
        Ok(leases)
    }
}

impl<B: Backend, S: ExpertStore<B>> ExpertStore<B> for Timed<S> {
    fn request(&self, layer: u16, ids: &[u16], prio: Priority) -> Result<Vec<Lease<B>>> {
        self.time(|store| store.request(layer, ids, prio))
    }

    fn request_for(
        &self,
        layer: u16,
        ids: &[u16],
        rows: usize,
        used: &[usize],
        prio: Priority,
    ) -> Result<Vec<Lease<B>>> {
        self.time(|store| store.request_for(layer, ids, rows, used, prio))
    }

    fn stay(&self, layer: u16) -> Result<Vec<Lease<B>>> {
        self.store.stay(layer)
    }

    fn kept(&self, layer: u16, need: usize) -> Result<Vec<Lease<B>>> {
        self.store.kept(layer, need)
    }
}
