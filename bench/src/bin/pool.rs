//! Times requests of a full store, on the CPU: where it chooses which experts to drop.
//!
//! `pool [--calls N] [--runs R] [--seed S] [--rule faded|recent|first] [--decode TOKENS [--skew X] [--spread E] [--layers L] [--warm W]] SLOTS...`
//!
//! For each count of slots, `R` runs, each on a new store with every slot kept ready, of 43 layers of experts with 16-byte records,
//! about twice as many experts as slots (at least 16 a layer). Its rule is the builder's default (`faded`: `Faded`, its default
//! fading), `recent` (`Recent`), or `first`, which drops the first experts it is shown and so costs next to nothing. The store is
//! filled and warmed with requests at random, then asked `N` times for each case in turn: eight experts of one layer, of which none,
//! 1, 2, 4 or 8 are loaded by the call. Records are read from memory in the call, on its thread: a call's elapsed time is the whole
//! request's, most of it choosing slots when it misses. Prints one JSON line a run: µs a call by case, p50, p95 and the mean.
//!
//! With `--decode`, the calls are tokens instead: each asks every layer in turn for eight experts, drawn without replacement from a
//! popularity of the layer's own, the expert ranked `r` (from 1) weighing `r^-X` (`--skew`, 1 by default), of `E` experts a slot
//! (`--spread`, 2 by default; below 1 the pool is never full), over `L` layers (`--layers`, 43 by default). `W` tokens warm the store first, from empty (`--warm`, a thousand by default). Prints µs a token
//! spent in the store's calls, p50, p95 and the mean, the mean over the warming tokens, and the share of experts asked for that
//! weren't loaded.

use std::{borrow::Cow, error, ops::Range, sync::Arc, time::Instant};

use clap::{Parser, ValueEnum};
use rheon_backend_cpu::Backend;
use rheon_bench::stats::{self, Draws};
use rheon_core::{Error, ExpertKey, ExpertStore as _, Priority, Result};
use rheon_experts::{Faded, Fading, Keep, OnDemand, Reader, Recent};

const LAYERS: u16 = 43;
const RECORD: usize = 16;
const PER_CALL: usize = 8;
const MISSES: [usize; 5] = [0, 1, 2, 4, 8];

/// The pool cannot provide the requested expert set.
#[derive(Debug, thiserror::Error)]
enum PoolError {
    /// An expert lies outside the pool.
    #[error("no {0:?}")]
    Absent(ExpertKey),
    /// No layer offers the selected mix of hits and misses.
    #[error("no layer has {0} experts out and {1} in")]
    Combination(usize, usize),
}

/// Every expert below `per_layer` of any layer, of one part, all zeros.
struct Zeros {
    per_layer: u16,
}

impl Reader for Zeros {
    fn size(&self) -> usize {
        RECORD
    }

    #[expect(clippy::single_range_in_vec_init, reason = "a record of one part")]
    fn parts(&self, key: ExpertKey) -> Result<Vec<Range<usize>>> {
        if key.expert < self.per_layer {
            Ok(vec![0..RECORD])
        } else {
            Err(Error::request(PoolError::Absent(key)))
        }
    }

    fn read(&self, _key: ExpertKey, _part: usize) -> Result<Cow<'_, [u8]>> {
        Ok(Cow::Borrowed(&[0; RECORD]))
    }
}

/// Drops the first of what it is shown.
struct First;

impl Keep for First {
    fn used(&mut self, _layer: u16, _ids: &[u16], _priority: Priority) -> bool {
        false
    }

    fn next_to_drop(&mut self, _held: &[ExpertKey]) -> usize {
        0
    }

    fn drops(&self, _held: &[ExpertKey], count: usize) -> Option<Vec<usize>> {
        Some((0..count).collect())
    }
}

/// Eight experts of a layer drawn at random, `misses` of them not held. Fails if a thousand layers drawn have too few of either.
fn draw<K: Keep>(
    store: &OnDemand<Backend, Zeros, K>,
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
    Err(Error::request(PoolError::Combination(
        misses,
        PER_CALL - misses,
    )))
}

/// Tokens of decode-shaped calls.
#[derive(Clone, Copy)]
struct Decode {
    tokens: usize,
    /// How much more popular popular experts are.
    skew: f64,
    /// Experts a slot.
    spread: f64,
    /// How many layers.
    layers: u16,
    /// Tokens that warm the store first.
    warm: usize,
}

/// Eight distinct experts of a layer whose popularity is `ranks`, by the `weights` of those ranks, drawn without replacement.
fn picks(ranks: &[u16], weights: &[f64], draws: &mut Draws) -> Vec<u16> {
    let mut taken = vec![false; ranks.len()];
    let mut ids = Vec::with_capacity(PER_CALL);
    for _ in 0..PER_CALL.min(ranks.len()) {
        let left = || {
            (weights.iter().zip(&taken)).filter_map(|(&weight, &taken)| (!taken).then_some(weight))
        };

        // 53 random bits, as a share of the weight left; rounding that passes it all, or weights too small to count, take the last
        // rank left.
        #[expect(clippy::cast_precision_loss, reason = "53 bits")]
        let mut at = (draws.next() >> 11) as f64 / (1u64 << 53) as f64 * left().sum::<f64>();
        let mut rank = taken.iter().rposition(|&taken| !taken).unwrap_or(0);
        for (place, &weight) in weights.iter().enumerate() {
            if taken[place] {
                continue;
            }
            if at < weight {
                rank = place;
                break;
            }
            at -= weight;
        }
        taken[rank] = true;
        ids.push(ranks[rank]);
    }
    ids
}

/// A run of `decode.tokens` tokens on a new store of `slots` slots under `rule`: µs a token in the store's calls, and the share of
/// experts missed.
fn decode<K: Keep + 'static>(
    rule: K,
    slots: u32,
    decode: Decode,
    draws: &mut Draws,
) -> Result<serde_json::Value> {
    let Decode {
        tokens,
        skew,
        spread,
        layers,
        warm,
    } = decode;
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "a few thousand experts a layer"
    )]
    let per_layer = (spread * f64::from(slots) / f64::from(layers))
        .ceil()
        .max(16.0) as u16;
    let backend = Arc::new(Backend::new());
    let store = OnDemand::with_rule(backend, slots, Zeros { per_layer }, rule)?.with_all_ready();

    // Each layer's own popularity: its experts in a random order, the first the most popular.
    let ranked: Vec<Vec<u16>> = (0..layers)
        .map(|_| {
            let mut ranks: Vec<u16> = (0..per_layer).collect();
            draws.shuffle(&mut ranks);
            ranks
        })
        .collect();
    let weights: Vec<f64> = (1..=per_layer)
        .map(|rank| f64::from(rank).powf(-skew))
        .collect();

    let mut token = |timed: bool| -> Result<(f64, usize)> {
        let (mut spent, mut missed) = (0.0, 0);
        for (layer, ranks) in (0..layers).zip(&ranked) {
            let ids = picks(ranks, &weights, draws);
            if timed {
                missed += ids
                    .iter()
                    .filter(|&&expert| !store.is_reserved(ExpertKey { layer, expert }))
                    .count();
            }
            let start = Instant::now();
            let leases = store.request(layer, &ids, Priority::Demand)?;
            spent += start.elapsed().as_secs_f64() * 1e6;
            drop(leases);
        }
        Ok((spent, missed))
    };
    let mut warming = 0.0;
    for _ in 0..warm {
        warming += token(false)?.0;
    }
    let (mut times, mut missed) = (Vec::with_capacity(tokens), 0);
    for _ in 0..tokens {
        let (spent, misses) = token(true)?;
        times.push(spent);
        missed += misses;
    }

    let at = |share| stats::quantile(&times, share).unwrap_or(f64::NAN);
    let mean = stats::mean(&times).map_or(f64::NAN, |interval| interval.estimate);
    #[expect(clippy::cast_precision_loss, reason = "counts of experts")]
    let missed = missed as f64 / (tokens * PER_CALL * usize::from(layers)) as f64;
    Ok(serde_json::json!({
        "slots": slots,
        "experts": u32::from(per_layer) * u32::from(layers),
        "tokens": tokens,
        "skew": skew,
        "spread": spread,
        "layers": layers,
        "warm": warm,
        "missed": missed,
        "token_us": { "p50": at(0.5), "p95": at(0.95), "mean": mean },
        "warming_us": warming / warm.max(1) as f64,
    }))
}

/// One run on a new store of `slots` slots under `rule`, `calls` calls of each case: the store, and µs a call by case.
fn run<K: Keep + 'static>(
    rule: K,
    slots: u32,
    calls: usize,
    draws: &mut Draws,
) -> Result<serde_json::Value> {
    let per_layer =
        u16::try_from((2 * slots).div_ceil(u32::from(LAYERS)).max(16)).unwrap_or(u16::MAX);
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

/// Which experts to evict when the store is full.
#[derive(Clone, Copy, Debug, ValueEnum)]
enum Rule {
    /// Use the builder's default fading.
    Faded,
    /// Favor recent requests.
    Recent,
    /// Drop the first experts presented to the rule.
    First,
}

/// Time full expert stores of one or more sizes on the CPU.
#[derive(Parser)]
#[command(name = env!("CARGO_BIN_NAME"), version)]
struct Args {
    /// Calls per case.
    #[arg(long, default_value_t = 1000)]
    calls: usize,
    /// Runs per slot count.
    #[arg(long, default_value_t = 5)]
    runs: usize,
    /// Seed for the draw sequence.
    #[arg(long, default_value_t = 1)]
    seed: u64,
    /// Eviction strategy.
    #[arg(long, value_enum, default_value = "faded")]
    rule: Rule,
    /// Time decode-shaped requests instead of individual calls.
    #[arg(long, value_name = "TOKENS")]
    decode: Option<usize>,
    /// Popularity exponent for decode.
    #[arg(long, default_value_t = 1.0, allow_negative_numbers = true)]
    skew: f64,
    /// Experts per slot for decode.
    #[arg(long, default_value_t = 2.0, allow_negative_numbers = true)]
    spread: f64,
    /// Layers per decoded token.
    #[arg(long, default_value_t = LAYERS)]
    layers: u16,
    /// Untimed tokens before decode.
    #[arg(long, default_value_t = 1000)]
    warm: usize,
    /// Store capacities, in order.
    #[arg(required = true)]
    slots: Vec<u32>,
}

fn main() -> std::result::Result<(), Box<dyn error::Error>> {
    let Args {
        calls,
        runs,
        seed,
        rule,
        decode: tokens,
        skew,
        spread,
        layers,
        warm,
        slots,
    } = Args::parse();
    let name = rule.to_possible_value().expect("every rule has a name");

    // Runs alternate between counts of slots.
    let mut draws = Draws::new(seed);
    for _ in 0..runs {
        for &count in &slots {
            let [fast, slow, weight] = [8.0, 32.0, 0.2];
            let faded = || {
                Faded::new(Fading {
                    half_lives: [fast, slow],
                    weight,
                })
            };
            let tokens = tokens.map(|tokens| Decode {
                tokens,
                skew,
                spread,
                layers,
                warm,
            });
            let line = match (rule, tokens) {
                (Rule::Faded, None) => run(faded()?, count, calls, &mut draws)?,
                (Rule::Recent, None) => run(Recent::default(), count, calls, &mut draws)?,
                (Rule::First, None) => run(First, count, calls, &mut draws)?,
                (Rule::Faded, Some(tokens)) => decode(faded()?, count, tokens, &mut draws)?,
                (Rule::Recent, Some(tokens)) => {
                    decode(Recent::default(), count, tokens, &mut draws)?
                }
                (Rule::First, Some(tokens)) => decode(First, count, tokens, &mut draws)?,
            };
            let mut line = line;
            line["rule"] = name.get_name().into();
            println!("{line}");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use clap::Parser as _;

    use super::{Args, Rule};

    #[test]
    fn slot_order_and_defaults() {
        let args = Args::try_parse_from(["pool", "42", "--decode", "5", "8"]).unwrap();
        assert_eq!(args.slots, [42, 8]);
        assert_eq!(args.decode, Some(5));
        assert_eq!((args.calls, args.runs, args.seed), (1000, 5, 1));
        std::assert_matches!(args.rule, Rule::Faded);
        assert!(Args::try_parse_from(["pool"]).is_err());
        assert!(Args::try_parse_from(["pool", "3", "--rule", "unknown"]).is_err());
    }
}
