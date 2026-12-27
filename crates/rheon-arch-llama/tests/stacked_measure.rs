//! A measurement, not a check: an update of a made-up Llama on the CPU with `LowRank` terms one by one, stacked with nothing kept,
//! and stacked with `x · Aᵀ` kept for the backward; where each one's low-rank products ran, and its time over alternating runs in
//! a rotating order. Its heap is `stacked_heap`'s. Run it alone, in release: `cargo nextest run --release -p rheon-arch-llama --test
//! stacked_measure --run-ignored only --no-capture`.

#[path = "measure/mod.rs"]
mod measure;

use std::time::{Duration, Instant};

use measure::{Arms, LAYERS, Train, update};
use rheon_backend_cpu::{Backend, low_rank_counts};
use rheon_core::capability::Trains;
use rheon_train::Example;

/// One untimed update of `trainer`: its loss, where its low-rank products ran, and what it kept and took.
fn counted<A: Trains<Backend>>(name: &str, trainer: &mut Train<A>, data: &[Example]) {
    let (before, kept) = (low_rank_counts(), trainer.captured());
    let loss = trainer.update(data).unwrap();
    let (after, now) = (low_rank_counts(), trainer.captured());
    eprintln!(
        "{name}: loss {loss:?}; x·Aᵀ whole {}, stacked {} calls of {} As, from h {}, made again in a backward {}; kept {}, taken {}",
        after.whole - before.whole,
        after.down[0] - before.down[0],
        after.down[1] - before.down[1],
        after.up - before.up,
        after.back_made - before.back_made,
        now[0] - kept[0],
        now[1] - kept[1],
    );
}

/// Rounds, each one update of every arm, the first arm a round after the last's.
const ROUNDS: usize = 9;

#[test]
#[ignore = "a measurement, in release"]
fn stacked_as_against_terms_one_by_one() {
    let data = update();
    let mut arms = Arms::new(LAYERS);
    counted(Arms::NAMES[0], &mut arms.separate, &data);
    counted(Arms::NAMES[1], &mut arms.unkept, &data);
    counted(Arms::NAMES[2], &mut arms.kept, &data);
    let mut times: [Vec<Duration>; 3] = Default::default();
    for round in 0..ROUNDS {
        for k in 0..3 {
            let n = (round + k) % 3;
            let start = Instant::now();
            let _ = arms.update(n, &data);
            times[n].push(start.elapsed());
        }
    }
    for (name, mut times) in Arms::NAMES.into_iter().zip(times) {
        times.sort();
        let ms = |d: Duration| d.as_secs_f64() * 1e3;
        eprintln!(
            "{name}: median {:.1} ms, fastest {:.1}, slowest {:.1}, over {ROUNDS} runs",
            ms(times[ROUNDS / 2]),
            ms(times[0]),
            ms(times[ROUNDS - 1]),
        );
    }
}
