//! Times requests of a full store, on the CPU: where it chooses which experts to drop.
//!
//! `pool [--calls N] [--runs R] [--seed S] SLOTS...`
//!
//! For each count of slots, `R` runs, each on a new store with the builder's default rule (`Faded`, its default fading) and every
//! slot kept ready, of 43 layers of experts with 16-byte records, about twice as many experts as slots (at least 16 a layer). The
//! store is filled and warmed with requests at random, then asked `N` times for each case in turn: eight experts of one layer, of
//! which none, 1, 2, 4 or 8 are loaded by the call. Records are read from memory in the call, on its thread: a call's elapsed time is the whole request's, most of
//! it choosing slots when it misses. Prints one JSON line a run: µs a call by case, p50, p95 and the mean.

use std::{borrow::Cow, env, error, ops::Range, sync::Arc, time::Instant};

use rheon_backend_cpu::Backend;
use rheon_bench::stats::{self, Draws};
use rheon_core::{Error, ExpertKey, ExpertStore as _, Priority, Result};
use rheon_experts::{Faded, Fading, OnDemand, Reader};

const LAYERS: u16 = 43;
const RECORD: usize = 16;
const PER_CALL: usize = 8;
const MISSES: [usize; 5] = [0, 1, 2, 4, 8];

/// Every expert of `per_layer` in each layer, of one part, all zeros.
struct Zeros {
    per_layer: u16,
}

impl Reader for Zeros {
    fn size(&self) -> usize {
        RECORD
    }

    #[expect(clippy::single_range_in_vec_init, reason = "a record of one part")]
    fn parts(&self, key: ExpertKey) -> Result<Vec<Range<usize>>> {
        if key.layer < LAYERS && key.expert < self.per_layer {
            Ok(vec![0..RECORD])
        } else {
            Err(Error::InvalidConfig(format!("no {key:?}")))
        }
    }

    fn read(&self, _key: ExpertKey, _part: usize) -> Result<Cow<'_, [u8]>> {
        Ok(Cow::Borrowed(&[0; RECORD]))
    }
}

type Store = OnDemand<Backend, Zeros, Faded>;

/// Eight experts of a layer drawn at random, `misses` of them not held. Fails if a thousand layers drawn have too few of either.
fn draw(
    store: &Store,
    per_layer: u16,
    misses: usize,
    draws: &mut Draws,
) -> Result<(u16, Vec<u16>)> {
    for _ in 0..1_000 {
        let layer = u16::try_from(draws.below(LAYERS.into())).unwrap_or(0);
        let mut experts: Vec<u16> = (0..per_layer).collect();
        draws.shuffle(&mut experts);
        let held = |expert: &&u16| {
            store.is_reserved(ExpertKey {
                layer,
                expert: **expert,
            })
        };
        let (hits, missed): (Vec<_>, Vec<_>) = experts.iter().partition(held);
        if hits.len() >= PER_CALL - misses && missed.len() >= misses {
            let mut ids: Vec<u16> = hits[..PER_CALL - misses].to_vec();
            ids.extend_from_slice(&missed[..misses]);
            return Ok((layer, ids));
        }
    }
    Err(Error::InvalidConfig(format!(
        "no layer has {misses} experts out and {} in",
        PER_CALL - misses
    )))
}

/// One run on a new store of `slots` slots, `calls` calls of each case: the store, and µs a call by case.
fn run(slots: u32, calls: usize, draws: &mut Draws) -> Result<serde_json::Value> {
    let per_layer =
        u16::try_from((2 * slots).div_ceil(u32::from(LAYERS)).max(16)).unwrap_or(u16::MAX);
    let [fast, slow, weight] = [8.0, 32.0, 0.2];
    let rule = Faded::new(Fading {
        half_lives: [fast, slow],
        weight,
    })?;
    let backend = Arc::new(Backend::new());
    let store = OnDemand::with_rule(backend, slots, Zeros { per_layer }, rule)?.with_all_ready();

    // Every slot filled, then requests at random, so that uses differ.
    let mut all: Vec<ExpertKey> = (0..LAYERS)
        .flat_map(|layer| (0..per_layer).map(move |expert| ExpertKey { layer, expert }))
        .collect();
    draws.shuffle(&mut all);
    for key in &all[..slots as usize] {
        drop(store.request(key.layer, &[key.expert], Priority::Demand)?);
    }
    for _ in 0..2_000 {
        let misses = draws.below(3);
        let (layer, ids) = draw(&store, per_layer, misses, draws)?;
        drop(store.request(layer, &ids, Priority::Demand)?);
    }

    // The cases in turn, each call timed alone.
    let mut times = vec![Vec::with_capacity(calls); MISSES.len()];
    for _ in 0..calls {
        for (case, &misses) in MISSES.iter().enumerate() {
            let (layer, ids) = draw(&store, per_layer, misses, draws)?;
            let start = Instant::now();
            let leases = store.request(layer, &ids, Priority::Demand)?;
            times[case].push(start.elapsed().as_secs_f64() * 1e6);
            drop(leases);
        }
    }

    let cases = MISSES.iter().zip(&times).map(|(misses, times)| {
        let at = |share| stats::quantile(times, share).unwrap_or(f64::NAN);
        let mean = stats::mean(times).map_or(f64::NAN, |interval| interval.estimate);
        serde_json::json!({ "misses": misses, "p50_us": at(0.5), "p95_us": at(0.95), "mean_us": mean })
    });
    Ok(serde_json::json!({
        "slots": slots,
        "experts": u32::from(per_layer) * u32::from(LAYERS),
        "ready": store.ready_slots(),
        "calls": calls,
        "cases": cases.collect::<Vec<_>>(),
    }))
}

fn main() -> std::result::Result<(), Box<dyn error::Error>> {
    let (mut calls, mut runs, mut seed, mut slots) = (1_000, 5, 1, Vec::new());
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or_else(|| format!("{arg} needs a value"));
        match arg.as_str() {
            "--calls" => calls = value()?.parse()?,
            "--runs" => runs = value()?.parse()?,
            "--seed" => seed = value()?.parse()?,
            _ => slots.push(arg.parse::<u32>()?),
        }
    }
    if slots.is_empty() {
        return Err("pool [--calls N] [--runs R] [--seed S] SLOTS...".into());
    }

    // Runs alternate between counts of slots.
    let mut draws = Draws::new(seed);
    for _ in 0..runs {
        for &count in &slots {
            println!("{}", run(count, calls, &mut draws)?);
        }
    }
    Ok(())
}
